"""Scoped DOL EFAST2 Form 5500 / Schedule H / Schedule C Ingestion (2009–2025).

Streams EBSA annual FOIA `Latest` ZIPs (`F_5500`, `F_SCH_H`, `F_SCH_C_PART1_ITEM2`),
filters strictly to US for-profit USAID/State/DFC prime contractors + top holding-company
anchors, deduplicates amended filings per `(spons_dfe_ein, spons_dfe_pn, plan_year)` to
the latest `ack_id`, and materializes `forprofit_erisa_annual.parquet` WITHOUT summing
participant counts across overlapping benefit plans (`MAX(tot_active_partcp_cnt)`).
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa

from common.config import PARQUET_DIR, normalize_name, normalize_zip5
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet

DOL_FOIA_BASE = "https://askebsa.dol.gov/FOIA%20Files"
_HEADERS = {
    "User-Agent": "NgoAuditsResearch/1.3b (https://github.com/kylebamboo/ngo-audits; public-records)",
}

# Verified holding-company & operating-entity stems for Top-30 Beltway/State/USAID for-profit primes.
# Ensures holding-company sponsors (e.g., CHEMONICS HOLDINGS INC, DEVELOPMENT ALTERNATIVES INC,
# CONSTELLIS HOLDINGS) never orphan major ESOP / commercial filers.
BELTWAY_PRIME_SEED_STEMS: dict[str, tuple[str, ...]] = {
    "CHEMONICS": ("CHEMONICS INTERNATIONAL", "CHEMONICS HOLDINGS", "CHEMONICS"),
    "DAI GLOBAL": ("DAI GLOBAL", "DAI ESOP", "DEVELOPMENT ALTERNATIVES"),
    "ABT GLOBAL": ("ABT GLOBAL", "ABT ASSOCIATES"),
    "TETRA TECH": ("TETRA TECH", "MANAGEMENT SYSTEMS INTERNATIONAL", "TETRA TECH ARD"),
    "ICF INTERNATIONAL": ("ICF INTERNATIONAL", "ICF CONSULTING", "ICF INCORPORATED", "ICF MACRO"),
    "CREATIVE ASSOCIATES": ("CREATIVE ASSOCIATES INTERNATIONAL",),
    "DT GLOBAL": ("DT GLOBAL", "CARDNO EMERGING MARKETS"),
    "PALLADIUM": ("PALLADIUM INTERNATIONAL", "FUTURES GROUP", "GRM INTERNATIONAL"),
    "DEXIS": ("DEXIS INTERACTIVE", "DEXIS CONSULTING"),
    "DELOITTE": ("DELOITTE CONSULTING", "DELOITTE LLP"),
    "BL HARBERT": ("B L HARBERT INTERNATIONAL", "BL HARBERT INTERNATIONAL", "HARBERT INTERNATIONAL"),
    "CADDELL CONSTRUCTION": ("CADDELL CONSTRUCTION",),
    "AMENTUM": ("AMENTUM", "DYNCORP INTERNATIONAL", "PAE GOVERNMENT", "PACIFIC ARCHITECTS AND ENGINEERS"),
    "TRIPLE CANOPY": ("TRIPLE CANOPY", "CONSTELLIS"),
    "CGI FEDERAL": ("CGI FEDERAL", "CGI TECHNOLOGIES"),
    "ACCENTURE FEDERAL": ("ACCENTURE FEDERAL SERVICES", "ACCENTURE LLP"),
    "BOOZ ALLEN": ("BOOZ ALLEN HAMILTON",),
    "MAXIMUS": ("MAXIMUS INC", "MAXIMUS FEDERAL"),
    "LEIDOS": ("LEIDOS INC", "LEIDOS HOLDINGS", "SCIENCE APPLICATIONS INTERNATIONAL"),
    "AECOM": ("AECOM TECHNICAL", "AECOM GOVERNMENT", "AECOM TECHNOLOGY", "AECOM"),
    "KBR": ("KBR SERVICES", "KELLOGG BROWN AND ROOT", "KBR INC", "KBRWYLE"),
    "PARSONS": ("PARSONS CORPORATION", "PARSONS GOVERNMENT", "PARSONS SERVICES"),
    "MANTECH": ("MANTECH INTERNATIONAL", "MANTECH ADVANCED SYSTEMS"),
    "SOC LLC": ("SOC LLC", "DAY AND ZIMMERMANN"),
    "INTER CON SECURITY": ("INTER CON SECURITY SYSTEMS", "INTERCON SECURITY"),
    "XATOR": ("XATOR CORPORATION", "XATOR LLC"),
    "GARDAWORLD FEDERAL": ("GARDAWORLD FEDERAL", "AEGIS DEFENSE SERVICES"),
    "PANAGORA": ("PANAGORA GROUP",),
    "DEVTECH": ("DEVTECH SYSTEMS",),
    "ENCOMPASS": ("ENCOMPASS LLC",),
}

# Known hard SEC/IRS EINs for flagship public primes (always included in DOL stream filter)
KNOWN_PRIME_EINS: set[str] = {
    "954148514",  # Tetra Tech Inc
    "223661438",  # ICF International Inc
    "541000588",  # Maximus Inc
    "203562868",  # Leidos Holdings Inc
    "611088522",  # AECOM
    "990622272",  # Amentum Holdings Inc
    "204536774",  # KBR Inc
    "953232481",  # Parsons Corp
    "522145827",  # Chemonics International Inc
    "332485617",  # Chemonics Holdings Inc (ESOP)
    "520904808",  # Development Alternatives Inc (DAI historical ESOP)
    "810781201",  # DAI ESOP Inc (2016+ DAI holding ESOP)
    "042347643",  # Abt Associates Inc
    "934368162",  # Abt Global Inc (ESOP)
    "521215041",  # Management Systems International Inc (Tetra Tech sub)
}

FILINGS_SCHEMA = pa.schema(
    [
        pa.field("ack_id", pa.string(), nullable=False),
        pa.field("plan_year", pa.int32(), nullable=False),
        pa.field("form_plan_year_begin_date", pa.string(), nullable=True),
        pa.field("spons_dfe_ein", pa.string(), nullable=False),
        pa.field("spons_dfe_pn", pa.string(), nullable=False),
        pa.field("sponsor_name", pa.string(), nullable=True),
        pa.field("sponsor_name_norm", pa.string(), nullable=True),
        pa.field("sponsor_state", pa.string(), nullable=True),
        pa.field("sponsor_zip5", pa.string(), nullable=True),
        pa.field("plan_name", pa.string(), nullable=True),
        pa.field("is_pension_plan", pa.bool_(), nullable=False),
        pa.field("is_esop_plan", pa.bool_(), nullable=False),
        pa.field("type_pension_bnft_code", pa.string(), nullable=True),
        pa.field("type_welfare_bnft_code", pa.string(), nullable=True),
        pa.field("tot_partcp_boy_cnt", pa.int64(), nullable=True),
        pa.field("tot_active_partcp_cnt", pa.int64(), nullable=True),
        pa.field("rtd_sep_partcp_rcvg_cnt", pa.int64(), nullable=True),
        pa.field("rtd_sep_partcp_fut_cnt", pa.int64(), nullable=True),
        pa.field("emplr_contrib_income_amt", pa.float64(), nullable=True),
        pa.field("emplr_sec_boy_amt", pa.float64(), nullable=True),
        pa.field("emplr_sec_eoy_amt", pa.float64(), nullable=True),
        pa.field("acquis_indbt_eoy_amt", pa.float64(), nullable=True),
        pa.field("tot_assets_eoy_amt", pa.float64(), nullable=True),
        pa.field("tot_liabilities_eoy_amt", pa.float64(), nullable=True),
        pa.field("tot_admin_expenses_amt", pa.float64(), nullable=True),
        pa.field("loans_in_default_ind", pa.bool_(), nullable=False),
        pa.field("loans_in_default_amt", pa.float64(), nullable=True),
        pa.field("party_in_int_not_rptd_ind", pa.bool_(), nullable=False),
        pa.field("party_in_int_not_rptd_amt", pa.float64(), nullable=True),
        pa.field("fail_transmit_contrib_ind", pa.bool_(), nullable=False),
        pa.field("loss_discv_dur_year_ind", pa.bool_(), nullable=False),
        pa.field("match_anchor", pa.string(), nullable=True),
    ]
)

SCHED_C_SCHEMA = pa.schema(
    [
        pa.field("ack_id", pa.string(), nullable=False),
        pa.field("plan_year", pa.int32(), nullable=False),
        pa.field("spons_dfe_ein", pa.string(), nullable=False),
        pa.field("spons_dfe_pn", pa.string(), nullable=False),
        pa.field("sponsor_name_norm", pa.string(), nullable=True),
        pa.field("provider_name", pa.string(), nullable=True),
        pa.field("provider_name_norm", pa.string(), nullable=True),
        pa.field("provider_ein", pa.string(), nullable=True),
        pa.field("provider_relation", pa.string(), nullable=True),
        pa.field("provider_srvc_codes", pa.string(), nullable=True),
        pa.field("direct_comp_amt", pa.float64(), nullable=True),
        pa.field("indirect_comp_ind", pa.bool_(), nullable=False),
    ]
)

ERISA_ANNUAL_SCHEMA = pa.schema(
    [
        pa.field("spons_dfe_ein", pa.string(), nullable=False),
        pa.field("plan_year", pa.int32(), nullable=False),
        pa.field("sponsor_name_norm", pa.string(), nullable=True),
        pa.field("sponsor_state", pa.string(), nullable=True),
        pa.field("sponsor_zip5", pa.string(), nullable=True),
        pa.field("match_anchor", pa.string(), nullable=True),
        pa.field("plan_count", pa.int32(), nullable=False),
        pa.field("pension_plan_count", pa.int32(), nullable=False),
        pa.field("has_esop_plan", pa.bool_(), nullable=False),
        pa.field("us_active_headcount_proxy", pa.int64(), nullable=True),
        pa.field("separated_partcp_fut_proxy", pa.int64(), nullable=True),
        pa.field("separated_partcp_yoy_delta", pa.int64(), nullable=True),
        pa.field("pension_emplr_contrib_usd", pa.float64(), nullable=True),
        pa.field("esop_emplr_sec_eoy_usd", pa.float64(), nullable=True),
        pa.field("esop_acquis_indbt_eoy_usd", pa.float64(), nullable=True),
        pa.field("pension_tot_assets_eoy_usd", pa.float64(), nullable=True),
        pa.field("pension_admin_expenses_usd", pa.float64(), nullable=True),
        pa.field("has_defaulted_loan", pa.bool_(), nullable=False),
        pa.field("loans_in_default_usd", pa.float64(), nullable=True),
        pa.field("has_party_in_interest_violation", pa.bool_(), nullable=False),
        pa.field("party_in_interest_usd", pa.float64(), nullable=True),
        pa.field("has_late_contrib_or_loss", pa.bool_(), nullable=False),
        pa.field("schedule_c_provider_count", pa.int32(), nullable=False),
        pa.field("schedule_c_direct_fees_usd", pa.float64(), nullable=True),
    ]
)


def _to_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_bool_ind(val: Any) -> bool:
    s = str(val or "").strip().upper()
    return s in ("1", "Y", "YES", "TRUE", "T")


def _clean_ein(val: Any) -> str:
    digits = re.sub(r"[^0-9]", "", str(val or ""))
    if not digits or digits == "0" * len(digits):
        return ""
    return digits.zfill(9)[:9]


def _is_pension_pn(pn: str, type_pension_code: str) -> bool:
    pn_digits = re.sub(r"[^0-9]", "", pn or "")
    if pn_digits and int(pn_digits) < 500:
        return True
    return bool((type_pension_code or "").strip())


def _is_esop_plan(type_pension_code: str, plan_name: str, emplr_sec_eoy: float | None) -> bool:
    code = (type_pension_code or "").upper()
    pname = (plan_name or "").upper()
    # EBSA Pension Benefit Feature Codes 2O = ESOP other than leveraged, 2P = Leveraged ESOP
    if "2O" in code or "2P" in code:
        return True
    if "ESOP" in pname or "EMPLOYEE STOCK OWNERSHIP" in pname:
        return True
    if emplr_sec_eoy is not None and emplr_sec_eoy > 0.0:
        return True
    return False


def load_forprofit_prime_filter(
    parquet_root: Path = PARQUET_DIR,
    *,
    min_obligated_usd: float = 10_000_000.0,
) -> tuple[set[str], set[tuple[str, str]], dict[str, str]]:
    """Build deterministic DOL Form 5500 sponsor filter from top FOR_PROFIT primes + holding-company stems.

    Returns:
      - target_eins: known hard EINs (SEC filings + FAC-linked primes)
      - target_name_zips: normalized (recipient_name_norm, zip5) for FOR_PROFIT primes >= min_obligated_usd
      - stem_to_anchor: uppercase stem -> canonical Beltway cluster anchor name
    """
    target_eins: set[str] = set(KNOWN_PRIME_EINS)
    target_name_zips: set[tuple[str, str]] = set()
    stem_to_anchor: dict[str, str] = {}
    for anchor, stems in BELTWAY_PRIME_SEED_STEMS.items():
        for st in stems:
            stem_to_anchor[normalize_name(st)] = anchor

    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    st_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    prime_glob = parquet_root / "usaspending_prime" / "**" / "*.parquet"
    sec_fin_p = parquet_root / "sec_edgar" / "sec_prime_financials.parquet"

    if cw_p.exists() and st_p.exists():
        with memory_duckdb() as conn:
            if sec_fin_p.exists():
                for (ein,) in conn.execute(
                    f"SELECT DISTINCT ein FROM read_parquet('{str(sec_fin_p).replace(chr(39), chr(39)*2)}') WHERE ein IS NOT NULL"
                ).fetchall():
                    ce = _clean_ein(ein)
                    if ce:
                        target_eins.add(ce)

            esc_cw = str(cw_p).replace("'", "''")
            esc_st = str(st_p).replace("'", "''")
            esc_ch = str(ch_p).replace("'", "''")
            ch_union = (
                f"UNION ALL SELECT recipient_uei, recipient_name_norm, CAST(net_obligated_const_2026 AS DOUBLE) AS ob FROM read_parquet('{esc_ch}')"
                if ch_p.exists()
                else ""
            )
            high_ueis = conn.execute(
                f"""
                WITH awd AS (
                    SELECT recipient_uei, recipient_name_norm, CAST(net_obligated_const_2026 AS DOUBLE) AS ob
                    FROM read_parquet('{esc_st}')
                    {ch_union}
                )
                SELECT cw.uei, cw.ein, cw.canonical_name_norm
                FROM awd a
                JOIN read_parquet('{esc_cw}') cw ON a.recipient_uei = cw.uei
                WHERE cw.entity_class IN ('FOR_PROFIT', 'UNCLASSIFIED')
                  AND cw.uei IS NOT NULL
                GROUP BY 1, 2, 3
                HAVING SUM(a.ob) >= ?
                """,
                [min_obligated_usd],
            ).fetchall()
            uei_set = set()
            for uei, ein, _nm in high_ueis:
                uei_set.add(str(uei))
                ce = _clean_ein(ein)
                if ce:
                    target_eins.add(ce)

            if uei_set and list((parquet_root / "usaspending_prime").glob("**/*.parquet")):
                esc_p = str(prime_glob).replace("'", "''")
                conn.register("_hi_ueis", pa.table({"uei": sorted(uei_set)}))
                nz_rows = conn.execute(
                    f"""
                    SELECT DISTINCT p.recipient_name_norm, p.recipient_zip5
                    FROM read_parquet('{esc_p}', union_by_name=true) p
                    SEMI JOIN _hi_ueis h ON p.recipient_uei = h.uei
                    WHERE p.recipient_name_norm IS NOT NULL
                      AND p.recipient_zip5 IS NOT NULL
                      AND length(p.recipient_zip5) = 5
                    """
                ).fetchall()
                for nm, z5 in nz_rows:
                    nn = normalize_name(nm)
                    zz = normalize_zip5(z5)
                    if nn and zz:
                        target_name_zips.add((nn, zz))

    return target_eins, target_name_zips, stem_to_anchor


def _match_sponsor(
    ein: str,
    name_norm: str,
    zip5: str,
    target_eins: set[str],
    target_name_zips: set[tuple[str, str]],
    stem_to_anchor: dict[str, str],
) -> str | None:
    if ein and ein in target_eins:
        # Also check if it corresponds to a named Beltway anchor for clearer labeling
        for st, anchor in stem_to_anchor.items():
            if name_norm == st or name_norm.startswith(st + " "):
                return anchor
        return f"EIN:{ein}"
    if name_norm:
        for st, anchor in stem_to_anchor.items():
            if name_norm == st or name_norm.startswith(st + " "):
                return anchor
        if zip5 and (name_norm, zip5) in target_name_zips:
            return f"NAME_ZIP:{name_norm[:40]}"
    return None


def _stream_dol_zip_csv(client: httpx.Client, url: str) -> list[dict[str, str]] | None:
    """Download a DOL EBSA FOIA ZIP into memory and yield CSV dicts (returns None on 404)."""
    resp = client.get(url, timeout=120.0)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    rows: list[dict[str, str]] = []
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_members:
            return rows
        with zf.open(csv_members[0]) as fh:
            text_stream = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text_stream)
            for row in reader:
                rows.append(row)
    return rows


def deduplicate_and_rollup_erisa_annual(
    raw_filings: list[dict[str, Any]],
    sched_c_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate amended filings per (spons_dfe_ein, spons_dfe_pn, plan_year) to latest ack_id,
    then compute per-(spons_dfe_ein, plan_year) ERISA annual summary WITHOUT summing headcount across plans.
    """
    # 1. Deduplicate per (ein, pn, plan_year) -> highest lexical ack_id (EBSA ack_id starts with YYYYMMDDHHMMSS)
    dedup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in raw_filings:
        key = (row["spons_dfe_ein"], row["spons_dfe_pn"], int(row["plan_year"]))
        prev = dedup.get(key)
        if prev is None or str(row["ack_id"]) > str(prev["ack_id"]):
            dedup[key] = row

    dedup_filings = sorted(
        dedup.values(),
        key=lambda r: (r["spons_dfe_ein"], int(r["plan_year"]), r["spons_dfe_pn"]),
    )
    active_ack_ids = {r["ack_id"] for r in dedup_filings}

    # Filter Schedule C to surviving deduplicated ack_ids
    sc_by_ein_yr: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for sc in sched_c_rows:
        if sc["ack_id"] not in active_ack_ids:
            continue
        sc_by_ein_yr.setdefault((sc["spons_dfe_ein"], int(sc["plan_year"])), []).append(sc)

    # 2. Aggregate per (spons_dfe_ein, plan_year)
    by_ein_yr: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for f in dedup_filings:
        by_ein_yr.setdefault((f["spons_dfe_ein"], int(f["plan_year"])), []).append(f)

    annual_rows: list[dict[str, Any]] = []
    # Sort by (ein, plan_year) so we can compute exact YoY separated-participant deltas
    prev_sep_by_ein: dict[str, int | None] = {}
    for (ein, py), plans in sorted(by_ein_yr.items()):
        active_vals = [int(p["tot_active_partcp_cnt"]) for p in plans if p["tot_active_partcp_cnt"] is not None]
        sep_vals = [int(p["rtd_sep_partcp_fut_cnt"]) for p in plans if p["rtd_sep_partcp_fut_cnt"] is not None]
        # CRITICAL: MAX across broad-based plans, NEVER SUM across overlapping 401k + medical + ESOP plan numbers!
        us_active_proxy = max(active_vals) if active_vals else None
        sep_proxy = max(sep_vals) if sep_vals else None
        prev_sep = prev_sep_by_ein.get(ein)
        sep_delta = (sep_proxy - prev_sep) if (sep_proxy is not None and prev_sep is not None) else None
        prev_sep_by_ein[ein] = sep_proxy

        pension_plans = [p for p in plans if p["is_pension_plan"]]
        esop_plans = [p for p in plans if p["is_esop_plan"]]

        def _sum_opt(items: list[dict[str, Any]], field: str) -> float | None:
            vals = [float(x[field]) for x in items if x.get(field) is not None]
            return round(sum(vals), 2) if vals else None

        sc_list = sc_by_ein_yr.get((ein, py), [])
        sc_fees = [float(x["direct_comp_amt"]) for x in sc_list if x.get("direct_comp_amt") is not None]

        # Pick best metadata from largest-active plan
        rep_plan = max(plans, key=lambda p: (p["tot_active_partcp_cnt"] or -1, p["ack_id"]))

        annual_rows.append(
            {
                "spons_dfe_ein": ein,
                "plan_year": py,
                "sponsor_name_norm": rep_plan["sponsor_name_norm"],
                "sponsor_state": rep_plan["sponsor_state"],
                "sponsor_zip5": rep_plan["sponsor_zip5"],
                "match_anchor": rep_plan["match_anchor"],
                "plan_count": len(plans),
                "pension_plan_count": len(pension_plans),
                "has_esop_plan": bool(esop_plans),
                "us_active_headcount_proxy": us_active_proxy,
                "separated_partcp_fut_proxy": sep_proxy,
                "separated_partcp_yoy_delta": sep_delta,
                "pension_emplr_contrib_usd": _sum_opt(pension_plans, "emplr_contrib_income_amt"),
                "esop_emplr_sec_eoy_usd": _sum_opt(pension_plans, "emplr_sec_eoy_amt"),
                "esop_acquis_indbt_eoy_usd": _sum_opt(pension_plans, "acquis_indbt_eoy_amt"),
                "pension_tot_assets_eoy_usd": _sum_opt(pension_plans, "tot_assets_eoy_amt"),
                "pension_admin_expenses_usd": _sum_opt(pension_plans, "tot_admin_expenses_amt"),
                "has_defaulted_loan": any(bool(p["loans_in_default_ind"]) for p in plans),
                "loans_in_default_usd": _sum_opt(plans, "loans_in_default_amt"),
                "has_party_in_interest_violation": any(bool(p["party_in_int_not_rptd_ind"]) for p in plans),
                "party_in_interest_usd": _sum_opt(plans, "party_in_int_not_rptd_amt"),
                "has_late_contrib_or_loss": any(
                    bool(p["fail_transmit_contrib_ind"]) or bool(p["loss_discv_dur_year_ind"]) for p in plans
                ),
                "schedule_c_provider_count": len(sc_list),
                "schedule_c_direct_fees_usd": round(sum(sc_fees), 2) if sc_fees else None,
            }
        )

    return dedup_filings, annual_rows


def _process_single_dol_year(
    year: int,
    target_eins: set[str],
    target_name_zips: set[tuple[str, str]],
    stem_to_anchor: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream F_5500 + F_SCH_H + F_SCH_C_PART1_ITEM2 for one plan year and return matched rows."""
    f5500_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_5500_{year}_Latest.zip"
    sch_h_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_SCH_H_{year}_Latest.zip"
    sch_c2_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_SCH_C_PART1_ITEM2_{year}_Latest.zip"

    matched_base: dict[str, dict[str, Any]] = {}
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=120.0) as client:
        # 1. Stream F_5500 core
        resp = client.get(f5500_url)
        if resp.status_code == 404:
            return [], []
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(csv_name) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""))
                for row in reader:
                    ein = _clean_ein(row.get("SPONS_DFE_EIN"))
                    sname = (row.get("SPONSOR_DFE_NAME") or "").strip()
                    sname_norm = normalize_name(sname) if sname else ""
                    z5 = normalize_zip5(row.get("SPONS_DFE_MAIL_US_ZIP") or row.get("SPONS_DFE_LOC_US_ZIP")) or ""
                    anchor = _match_sponsor(ein, sname_norm, z5, target_eins, target_name_zips, stem_to_anchor)
                    if anchor is None or not ein:
                        continue
                    ack_id = (row.get("ACK_ID") or "").strip()
                    pn = (row.get("SPONS_DFE_PN") or "001").strip().zfill(3)
                    if not ack_id:
                        continue
                    tp_code = (row.get("TYPE_PENSION_BNFT_CODE") or "").strip()
                    tw_code = (row.get("TYPE_WELFARE_BNFT_CODE") or "").strip()
                    pname = (row.get("PLAN_NAME") or "").strip()
                    matched_base[ack_id] = {
                        "ack_id": ack_id,
                        "plan_year": int(year),
                        "form_plan_year_begin_date": (row.get("FORM_PLAN_YEAR_BEGIN_DATE") or "").strip() or None,
                        "spons_dfe_ein": ein,
                        "spons_dfe_pn": pn,
                        "sponsor_name": sname or None,
                        "sponsor_name_norm": sname_norm or None,
                        "sponsor_state": (row.get("SPONS_DFE_MAIL_US_STATE") or row.get("SPONS_DFE_LOC_US_STATE") or "").strip()[:2] or None,
                        "sponsor_zip5": z5 or None,
                        "plan_name": pname or None,
                        "is_pension_plan": _is_pension_pn(pn, tp_code),
                        "is_esop_plan": _is_esop_plan(tp_code, pname, None),
                        "type_pension_bnft_code": tp_code or None,
                        "type_welfare_bnft_code": tw_code or None,
                        "tot_partcp_boy_cnt": _to_int(row.get("TOT_PARTCP_BOY_CNT")),
                        "tot_active_partcp_cnt": _to_int(row.get("TOT_ACTIVE_PARTCP_CNT")),
                        "rtd_sep_partcp_rcvg_cnt": _to_int(row.get("RTD_SEP_PARTCP_RCVG_CNT")),
                        "rtd_sep_partcp_fut_cnt": _to_int(row.get("RTD_SEP_PARTCP_FUT_CNT")),
                        "emplr_contrib_income_amt": None,
                        "emplr_sec_boy_amt": None,
                        "emplr_sec_eoy_amt": None,
                        "acquis_indbt_eoy_amt": None,
                        "tot_assets_eoy_amt": None,
                        "tot_liabilities_eoy_amt": None,
                        "tot_admin_expenses_amt": None,
                        "loans_in_default_ind": False,
                        "loans_in_default_amt": None,
                        "party_in_int_not_rptd_ind": False,
                        "party_in_int_not_rptd_amt": None,
                        "fail_transmit_contrib_ind": False,
                        "loss_discv_dur_year_ind": False,
                        "match_anchor": anchor,
                    }

        if not matched_base:
            return [], []

        # 2. Stream Schedule H and attach strictly to matched ack_ids
        resp_h = client.get(sch_h_url)
        if resp_h.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp_h.content)) as zf:
                csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                with zf.open(csv_name) as fh:
                    reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""))
                    for row in reader:
                        ack_id = (row.get("ACK_ID") or "").strip()
                        rec = matched_base.get(ack_id)
                        if rec is None:
                            continue
                        esec_eoy = _to_float(row.get("EMPLR_SEC_EOY_AMT"))
                        rec["emplr_contrib_income_amt"] = _to_float(row.get("EMPLR_CONTRIB_INCOME_AMT"))
                        rec["emplr_sec_boy_amt"] = _to_float(row.get("EMPLR_SEC_BOY_AMT"))
                        rec["emplr_sec_eoy_amt"] = esec_eoy
                        rec["acquis_indbt_eoy_amt"] = _to_float(row.get("ACQUIS_INDBT_EOY_AMT"))
                        rec["tot_assets_eoy_amt"] = _to_float(row.get("TOT_ASSETS_EOY_AMT"))
                        rec["tot_liabilities_eoy_amt"] = _to_float(row.get("TOT_LIABILITIES_EOY_AMT"))
                        rec["tot_admin_expenses_amt"] = _to_float(row.get("TOT_ADMIN_EXPENSES_AMT"))
                        rec["loans_in_default_ind"] = _to_bool_ind(row.get("LOANS_IN_DEFAULT_IND"))
                        rec["loans_in_default_amt"] = _to_float(row.get("LOANS_IN_DEFAULT_AMT"))
                        rec["party_in_int_not_rptd_ind"] = _to_bool_ind(row.get("PARTY_IN_INT_NOT_RPTD_IND"))
                        rec["party_in_int_not_rptd_amt"] = _to_float(row.get("PARTY_IN_INT_NOT_RPTD_AMT"))
                        rec["fail_transmit_contrib_ind"] = _to_bool_ind(row.get("FAIL_TRANSMIT_CONTRIB_IND"))
                        rec["loss_discv_dur_year_ind"] = _to_bool_ind(row.get("LOSS_DISCV_DUR_YEAR_IND"))
                        if esec_eoy is not None and esec_eoy > 0.0:
                            rec["is_esop_plan"] = True

        # 3. Stream Schedule C Part 1 Item 2 (direct fees >= $5,000) for matched ack_ids
        sc_rows: list[dict[str, Any]] = []
        resp_c = client.get(sch_c2_url)
        if resp_c.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(resp_c.content)) as zf:
                csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                with zf.open(csv_name) as fh:
                    reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""))
                    for row in reader:
                        ack_id = (row.get("ACK_ID") or "").strip()
                        rec = matched_base.get(ack_id)
                        if rec is None:
                            continue
                        pname = (row.get("PROVIDER_OTHER_NAME") or "").strip()
                        sc_rows.append(
                            {
                                "ack_id": ack_id,
                                "plan_year": int(year),
                                "spons_dfe_ein": rec["spons_dfe_ein"],
                                "spons_dfe_pn": rec["spons_dfe_pn"],
                                "sponsor_name_norm": rec["sponsor_name_norm"],
                                "provider_name": pname or None,
                                "provider_name_norm": normalize_name(pname) if pname else None,
                                "provider_ein": _clean_ein(row.get("PROVIDER_OTHER_EIN")) or None,
                                "provider_relation": (row.get("PROVIDER_OTHER_RELATION") or "").strip() or None,
                                "provider_srvc_codes": (row.get("PROVIDER_OTHER_SRVC_CODES") or "").strip() or None,
                                "direct_comp_amt": _to_float(row.get("PROVIDER_OTHER_DIRECT_COMP_AMT")),
                                "indirect_comp_ind": _to_bool_ind(row.get("PROV_OTHER_INDIRECT_COMP_IND")),
                            }
                        )

    return list(matched_base.values()), sc_rows


def ingest_dol_form5500(
    *,
    years: tuple[int, ...] = tuple(range(2009, 2026)),
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Stream DOL EBSA Form 5500 + Schedule H + Schedule C for scoped FOR_PROFIT primes -> ZSTD Parquet."""
    dest = out_dir or (parquet_root / "dol_form5500")
    dest.mkdir(parents=True, exist_ok=True)

    target_eins, target_name_zips, stem_to_anchor = load_forprofit_prime_filter(parquet_root)
    all_raw_filings: list[dict[str, Any]] = []
    all_sched_c: list[dict[str, Any]] = []
    years_ingested: list[int] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_process_single_dol_year, yr, target_eins, target_name_zips, stem_to_anchor): yr
            for yr in years
        }
        for fut in as_completed(futs):
            yr = futs[fut]
            filings, sc = fut.result()
            if filings:
                years_ingested.append(yr)
                all_raw_filings.extend(filings)
                all_sched_c.extend(sc)

    dedup_filings, annual_rows = deduplicate_and_rollup_erisa_annual(all_raw_filings, all_sched_c)
    active_acks = {r["ack_id"] for r in dedup_filings}
    clean_sc = [r for r in all_sched_c if r["ack_id"] in active_acks]

    f_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(dedup_filings, schema=FILINGS_SCHEMA),
        dest_path=dest / "dol_form5500_filings.parquet",
        order_by="spons_dfe_ein, plan_year, spons_dfe_pn",
    )
    c_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(clean_sc, schema=SCHED_C_SCHEMA),
        dest_path=dest / "dol_form5500_schedule_c.parquet",
        order_by="spons_dfe_ein, plan_year, direct_comp_amt DESC",
    )
    a_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(annual_rows, schema=ERISA_ANNUAL_SCHEMA),
        dest_path=dest / "forprofit_erisa_annual.parquet",
        order_by="spons_dfe_ein, plan_year",
    )

    esop_eins = sorted({r["spons_dfe_ein"] for r in annual_rows if r["has_esop_plan"]})
    anchor_counts: dict[str, int] = {}
    for r in annual_rows:
        anc = str(r.get("match_anchor") or "OTHER")
        if not anc.startswith(("EIN:", "NAME_ZIP:")):
            anchor_counts[anc] = anchor_counts.get(anc, 0) + 1

    return {
        "years_ingested": sorted(years_ingested),
        "raw_filings_matched": len(all_raw_filings),
        "dedup_filings": f_res.row_count,
        "schedule_c_rows": c_res.row_count,
        "erisa_annual_rows": a_res.row_count,
        "unique_sponsors": len({r["spons_dfe_ein"] for r in annual_rows}),
        "esop_sponsor_count": len(esop_eins),
        "beltway_anchor_year_rows": dict(sorted(anchor_counts.items())),
        "total_bytes": f_res.bytes_on_disk + c_res.bytes_on_disk + a_res.bytes_on_disk,
    }


if __name__ == "__main__":
    print(json.dumps(ingest_dol_form5500(), indent=2))
