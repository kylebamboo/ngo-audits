"""Zero-Network Two-Tier SEC EDGAR Expansion from Local Backtest Archives (`v1.4`).

Streams strictly read-only from local SEC bulk archives (zero network calls; raw JSONs never
copied into the repository):
  - Tier 1 (`sec_cik_ein_index.parquet`, <2 MB ZSTD): Extracts `(cik, ein, primary_ticker,
    entity_name, entity_name_norm, sic, sic_description, state_of_inc, fiscal_year_end)` across
    operating SEC registrants & companyfacts filers to resolve corporate primes, sub-awardees,
    and `irs990_schedules_part7b` (`>$100k`) NGO contractors out of `UNCLASSIFIED`.
  - Tier 2 (`sec_matched_vendor_financials.parquet`, <10 MB ZSTD): Streams ONLY matched
    `CIK{cik10}.json` XBRL companyfacts directly from `companyfacts.zip` for CIKs touching
    `usaspending_prime`, `usaspending_subawards`, `irs990_schedules_part7b`, or local `PTR` tickers.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa

from common.config import PARQUET_DIR, normalize_name
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from ingest.sec_edgar import (
    _BUYBACK_TAGS,
    _DIVIDEND_TAGS,
    _NETINC_TAGS,
    _OPINC_TAGS,
    _REVENUE_TAGS,
    _SGA_TAGS,
    _clean_ein,
    _extract_annual_xbrl_series,
    _extract_ecd_ceo_comp,
)

DEFAULT_LOCAL_SUBMISSIONS_PARQUET = Path("/Users/kylebamboo/reinvesty/backtest/data/sec/submissions_entities.parquet")
DEFAULT_LOCAL_COMPANYFACTS_ZIP = Path("/Users/kylebamboo/reinvesty/backtest/companyfacts.zip")

CIK_EIN_INDEX_SCHEMA = pa.schema(
    [
        pa.field("cik", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("primary_ticker", pa.string(), nullable=True),
        pa.field("entity_name", pa.string(), nullable=False),
        pa.field("entity_name_norm", pa.string(), nullable=False),
        pa.field("sic", pa.string(), nullable=True),
        pa.field("sic_description", pa.string(), nullable=True),
        pa.field("state_of_inc", pa.string(), nullable=True),
        pa.field("fiscal_year_end", pa.string(), nullable=True),
        pa.field("in_companyfacts", pa.bool_(), nullable=False),
    ]
)

MATCHED_VENDOR_FIN_SCHEMA = pa.schema(
    [
        pa.field("cik", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("primary_ticker", pa.string(), nullable=True),
        pa.field("entity_name_norm", pa.string(), nullable=False),
        pa.field("sic", pa.string(), nullable=True),
        pa.field("match_ledger_tags", pa.string(), nullable=False),
        pa.field("fiscal_year", pa.int32(), nullable=False),
        pa.field("period_end", pa.string(), nullable=True),
        pa.field("gross_revenue_usd", pa.float64(), nullable=True),
        pa.field("sga_expense_usd", pa.float64(), nullable=True),
        pa.field("operating_income_usd", pa.float64(), nullable=True),
        pa.field("net_income_usd", pa.float64(), nullable=True),
        pa.field("share_repurchases_usd", pa.float64(), nullable=True),
        pa.field("dividends_paid_usd", pa.float64(), nullable=True),
        pa.field("def14a_ceo_total_comp_usd", pa.float64(), nullable=True),
    ]
)


def ingest_local_sec_two_tier(
    *,
    submissions_parquet: Path = DEFAULT_LOCAL_SUBMISSIONS_PARQUET,
    companyfacts_zip: Path = DEFAULT_LOCAL_COMPANYFACTS_ZIP,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    min_year: int = 2015,
) -> dict[str, Any]:
    """Build Tier-1 `sec_cik_ein_index.parquet` and Tier-2 `sec_matched_vendor_financials.parquet` locally."""
    t0 = time.monotonic()
    dest = out_dir or (parquet_root / "sec_edgar")
    dest.mkdir(parents=True, exist_ok=True)

    if not companyfacts_zip.exists():
        raise FileNotFoundError(f"Local companyfacts.zip not found: {companyfacts_zip}")

    # 1. Index available CIKs in local companyfacts.zip (instant central-directory read!)
    cf_ciks: dict[str, str] = {}
    with zipfile.ZipFile(companyfacts_zip) as zf:
        for member in zf.namelist():
            m = re.match(r"CIK(\d{10})\.json$", Path(member).name)
            if m:
                cf_ciks[m.group(1)] = member

    # 2. Build Tier-1 `sec_cik_ein_index.parquet` from local submissions_entities.parquet + companyfacts fallback
    index_by_cik: dict[str, dict[str, Any]] = {}
    if submissions_parquet.exists():
        esc_sub = str(submissions_parquet).replace("'", "''")
        with memory_duckdb() as conn:
            conn.register("_cf_ciks", pa.table({"cik": sorted(cf_ciks.keys())}))
            rows = conn.execute(
                f"""
                SELECT
                    lpad(regexp_replace(COALESCE(s.cik, ''), '[^0-9]', '', 'g'), 10, '0') AS cik10,
                    s.ein,
                    upper(NULLIF(trim(COALESCE(s.primary_ticker, '')), '')) AS ticker,
                    s.entity_name,
                    s.sic,
                    s.sic_description,
                    s.state_of_incorporation,
                    s.fiscal_year_end,
                    (c.cik IS NOT NULL) AS in_cf
                FROM read_parquet('{esc_sub}') s
                LEFT JOIN _cf_ciks c
                  ON lpad(regexp_replace(COALESCE(s.cik, ''), '[^0-9]', '', 'g'), 10, '0') = c.cik
                WHERE (
                    c.cik IS NOT NULL
                    OR NULLIF(trim(COALESCE(s.primary_ticker, '')), '') IS NOT NULL
                    OR (lower(COALESCE(s.entity_type, '')) = 'operating' AND s.ein IS NOT NULL AND length(regexp_replace(s.ein, '[^0-9]', '', 'g')) = 9)
                )
                  AND s.entity_name IS NOT NULL
                """
            ).fetchall()
            for cik10, ein_raw, tkr, ename, sic, sic_desc, st_inc, fye, in_cf in rows:
                if not cik10 or cik10 == "0000000000":
                    continue
                ename_s = str(ename).strip()
                ename_norm = normalize_name(ename_s)
                if not ename_norm:
                    continue
                index_by_cik[cik10] = {
                    "cik": cik10,
                    "ein": _clean_ein(ein_raw),
                    "primary_ticker": str(tkr) if tkr else None,
                    "entity_name": ename_s,
                    "entity_name_norm": ename_norm,
                    "sic": str(sic).strip() if sic else None,
                    "sic_description": str(sic_desc).strip() if sic_desc else None,
                    "state_of_inc": str(st_inc).strip()[:10] if st_inc else None,
                    "fiscal_year_end": str(fye).strip()[:4] if fye else None,
                    "in_companyfacts": bool(in_cf),
                }

    # Add any companyfacts CIKs missing from submissions_entities by reading first 300 bytes
    missing_cf = [c for c in cf_ciks if c not in index_by_cik]
    if missing_cf:
        with zipfile.ZipFile(companyfacts_zip) as zf:
            for c10 in missing_cf:
                with zf.open(cf_ciks[c10]) as fh:
                    head = fh.read(300).decode("utf-8", errors="ignore")
                mn = re.search(r'"entityName":\s*"([^"]+)"', head)
                if not mn:
                    continue
                ename_s = mn.group(1).strip()
                ename_norm = normalize_name(ename_s)
                if not ename_norm:
                    continue
                index_by_cik[c10] = {
                    "cik": c10,
                    "ein": None,
                    "primary_ticker": None,
                    "entity_name": ename_s,
                    "entity_name_norm": ename_norm,
                    "sic": None,
                    "sic_description": None,
                    "state_of_inc": None,
                    "fiscal_year_end": None,
                    "in_companyfacts": True,
                }

    idx_rows = sorted(index_by_cik.values(), key=lambda r: r["cik"])
    idx_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(idx_rows, schema=CIK_EIN_INDEX_SCHEMA),
        dest_path=dest / "sec_cik_ein_index.parquet",
        order_by="cik",
    )

    # 3. Identify matched CIKs across prime awards, subawards, 990 Part VII-B contractors, & DOL/crosswalk
    matched_tags_by_cik: dict[str, set[str]] = {}
    esc_idx = str(dest / "sec_cik_ein_index.parquet").replace("'", "''")
    norm_dir = parquet_root / "normalized"

    with memory_duckdb() as conn:
        # 3a. Match via entity_crosswalk (hard EIN OR exact normalized name)
        cw_p = norm_dir / "entity_crosswalk.parquet"
        if cw_p.exists():
            esc_cw = str(cw_p).replace("'", "''")
            for (cik,) in conn.execute(
                f"""
                SELECT DISTINCT i.cik
                FROM read_parquet('{esc_idx}') i
                JOIN read_parquet('{esc_cw}') cw
                  ON (i.ein IS NOT NULL AND cw.ein = i.ein)
                  OR (length(i.entity_name_norm) >= 5 AND cw.canonical_name_norm = i.entity_name_norm)
                WHERE i.in_companyfacts = TRUE
                """
            ).fetchall():
                matched_tags_by_cik.setdefault(str(cik), set()).add("USASPENDING_CROSSWALK")

        # 3b. Match via unified_subawards (FSRS / FAC sub-awardees)
        sub_p = norm_dir / "unified_subawards.parquet"
        if sub_p.exists():
            esc_s = str(sub_p).replace("'", "''")
            for (cik,) in conn.execute(
                f"""
                SELECT DISTINCT i.cik
                FROM read_parquet('{esc_idx}') i
                JOIN read_parquet('{esc_s}') u
                  ON (i.ein IS NOT NULL AND u.subawardee_ein = i.ein)
                  OR (length(i.entity_name_norm) >= 5 AND u.subawardee_name_norm = i.entity_name_norm)
                WHERE i.in_companyfacts = TRUE
                """
            ).fetchall():
                matched_tags_by_cik.setdefault(str(cik), set()).add("USASPENDING_SUBAWARD")

        # 3c. Match via irs990_schedules_part7b (>$100k independent contractors paid by NGOs!)
        p7b_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
        if p7b_files:
            esc_p7b = str(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7b.parquet").replace("'", "''")
            for (cik,) in conn.execute(
                f"""
                SELECT DISTINCT i.cik
                FROM read_parquet('{esc_idx}') i
                JOIN (
                    SELECT DISTINCT contractor_name_norm
                    FROM read_parquet('{esc_p7b}', union_by_name=true)
                    WHERE length(COALESCE(contractor_name_norm, '')) >= 5
                ) p ON p.contractor_name_norm = i.entity_name_norm
                WHERE i.in_companyfacts = TRUE
                """
            ).fetchall():
                matched_tags_by_cik.setdefault(str(cik), set()).add("IRS990_PART7B_CONTRACTOR")

        # 3d. Match via DOL Form 5500 hard EIN
        dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
        if dol_p.exists():
            esc_dol = str(dol_p).replace("'", "''")
            for (cik,) in conn.execute(
                f"""
                SELECT DISTINCT i.cik
                FROM read_parquet('{esc_idx}') i
                JOIN (SELECT DISTINCT spons_dfe_ein FROM read_parquet('{esc_dol}')) d
                  ON i.ein = d.spons_dfe_ein
                WHERE i.in_companyfacts = TRUE
                """
            ).fetchall():
                matched_tags_by_cik.setdefault(str(cik), set()).add("DOL_FORM5500")

    # 4. Stream Tier-2 annual XBRL financials strictly for matched CIKs from local companyfacts.zip
    fin_rows: list[dict[str, Any]] = []
    ciks_with_facts = 0
    with zipfile.ZipFile(companyfacts_zip) as zf:
        for cik in sorted(matched_tags_by_cik):
            member = cf_ciks.get(cik)
            if not member:
                continue
            meta = index_by_cik.get(cik)
            if not meta:
                continue
            try:
                facts = json.loads(zf.read(member))
            except Exception:
                continue
            rev = _extract_annual_xbrl_series(facts, _REVENUE_TAGS, min_year=min_year)
            sga = _extract_annual_xbrl_series(facts, _SGA_TAGS, min_year=min_year)
            opi = _extract_annual_xbrl_series(facts, _OPINC_TAGS, min_year=min_year)
            net = _extract_annual_xbrl_series(facts, _NETINC_TAGS, min_year=min_year)
            buy = _extract_annual_xbrl_series(facts, _BUYBACK_TAGS, min_year=min_year)
            div = _extract_annual_xbrl_series(facts, _DIVIDEND_TAGS, min_year=min_year)
            ceo_tot, _ = _extract_ecd_ceo_comp(facts)
            yrs = sorted(set(rev) | set(sga) | set(opi) | set(net))
            if not yrs:
                continue
            ciks_with_facts += 1
            tags_s = "|".join(sorted(matched_tags_by_cik[cik]))
            for yr in yrs:
                pend = (
                    rev[yr][1]
                    if yr in rev
                    else (net[yr][1] if yr in net else (opi[yr][1] if yr in opi else None))
                )
                fin_rows.append(
                    {
                        "cik": cik,
                        "ein": meta["ein"],
                        "primary_ticker": meta["primary_ticker"],
                        "entity_name_norm": meta["entity_name_norm"],
                        "sic": meta["sic"],
                        "match_ledger_tags": tags_s,
                        "fiscal_year": int(yr),
                        "period_end": pend,
                        "gross_revenue_usd": round(rev[yr][0], 2) if yr in rev else None,
                        "sga_expense_usd": round(sga[yr][0], 2) if yr in sga else None,
                        "operating_income_usd": round(opi[yr][0], 2) if yr in opi else None,
                        "net_income_usd": round(net[yr][0], 2) if yr in net else None,
                        "share_repurchases_usd": round(buy[yr][0], 2) if yr in buy else None,
                        "dividends_paid_usd": round(div[yr][0], 2) if yr in div else None,
                        "def14a_ceo_total_comp_usd": round(ceo_tot[yr], 2) if yr in ceo_tot else None,
                    }
                )

    fin_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(fin_rows, schema=MATCHED_VENDOR_FIN_SCHEMA),
        dest_path=dest / "sec_matched_vendor_financials.parquet",
        order_by="cik, fiscal_year",
    )

    tag_counts: dict[str, int] = {}
    for tags in matched_tags_by_cik.values():
        for t in tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1

    return {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "tier1_index_rows": idx_res.row_count,
        "tier1_index_mb": round(idx_res.bytes_on_disk / (1024 * 1024), 3),
        "tier1_with_ein": sum(1 for r in idx_rows if r["ein"]),
        "tier1_with_ticker": sum(1 for r in idx_rows if r["primary_ticker"]),
        "matched_vendor_ciks": len(matched_tags_by_cik),
        "matched_vendor_ciks_with_xbrl": ciks_with_facts,
        "matched_by_ledger": dict(sorted(tag_counts.items())),
        "tier2_financial_rows": fin_res.row_count,
        "tier2_financials_mb": round(fin_res.bytes_on_disk / (1024 * 1024), 3),
    }


if __name__ == "__main__":
    print(json.dumps(ingest_local_sec_two_tier(), indent=2))
