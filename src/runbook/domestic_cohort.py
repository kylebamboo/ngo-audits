"""Direction 2: Domestic RUNBOOK.md Lift-and-Shift Cohort Selector, On-Demand 990 Hydrator & Zero-Token Screener.

Demonstrates end-to-end portability of `ngo-audits` on a purely domestic HUD/HHS housing & homelessness
cohort (`NTEE L40/L41/L80/L20`, zero USAID `98.*`/State `19.*` inflows, zero `Schedule F`, with
`packs/cross_border_aid.yaml` explicitly UNMOUNTED).
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.d01_vanishing_field_dollar import VanishingFieldDollarDetector
from detectors.d04_capacity_and_notch_bunching import CapacityAndNotchBunchingDetector
from detectors.d05_table_clone_and_entropy import TableCloneAndEntropyDetector
from ingest.irs990 import (
    CORE_SCHEMA,
    PART7_SCHEMA,
    PART7B_SCHEMA,
    SCHED_I_SCHEMA,
    SCHED_J_SCHEMA,
    SCHED_L_SCHEMA,
    SCHED_R_SCHEMA,
    parse_single_990_xml,
)
from runbook.profiler import DOMESTIC_COHORT_DIR, profile_entity

_HEADERS = {
    "User-Agent": "NgoAuditsResearch/1.2 (https://github.com/kylebamboo/ngo-audits; public-records)",
    "Accept": "application/json, application/xml, text/xml;q=0.9, */*;q=0.8",
}


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def select_domestic_housing_cohort(
    *,
    limit: int = 20,
    min_sefa_usd: float = 10_000_000.0,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Select high-growth domestic housing/homelessness NGOs (NTEE L40/L41/L80/L20) with zero foreign-aid footprint."""
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH fac AS (
                SELECT
                    auditee_ein AS ein,
                    SUM(CASE WHEN cfda_number LIKE '14.%' OR cfda_number LIKE '93.%' THEN award_amount ELSE 0 END) AS hud_hhs_usd,
                    SUM(CASE WHEN cfda_number LIKE '98.%' OR cfda_number LIKE '19.%' OR cfda_number LIKE '77.%' THEN award_amount ELSE 0 END) AS fa_usd,
                    SUM(CASE WHEN audit_year <= 2020 THEN award_amount ELSE 0 END) AS pre2020_usd,
                    SUM(CASE WHEN audit_year >= 2021 THEN award_amount ELSE 0 END) AS post2021_usd,
                    SUM(CASE WHEN TRY_CAST(findings_count_raw AS INTEGER) > 0 THEN TRY_CAST(findings_count_raw AS INTEGER) ELSE 0 END) AS findings_tot
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IS NOT NULL AND audit_year >= 2016
                GROUP BY auditee_ein
            ),
            core AS (
                SELECT
                    ein,
                    COUNT(DISTINCT tax_year) AS core_yrs,
                    SUM(CASE WHEN tax_year BETWEEN 2009 AND 2018 THEN 1 ELSE 0 END) AS pre_asu_rows,
                    SUM(CASE WHEN tax_year BETWEEN 2019 AND 2025 THEN 1 ELSE 0 END) AS post_asu_rows,
                    MAX(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0))) AS max_sf
                FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
                WHERE tax_year BETWEEN 2009 AND 2025 AND total_expenses_part_ix > 500000
                GROUP BY ein
            )
            SELECT
                f.ein,
                b.org_name,
                b.ntee_code,
                b.state,
                ROUND(f.hud_hhs_usd, 2) AS hud_hhs_usd,
                ROUND(f.post2021_usd, 2) AS post2021_usd,
                ROUND(f.pre2020_usd, 2) AS pre2020_usd,
                c.core_yrs,
                f.findings_tot,
                CASE WHEN b.ntee_code LIKE 'L40%' OR b.ntee_code LIKE 'L41%' THEN 0 ELSE 1 END AS l40_prio
            FROM fac f
            JOIN read_parquet('{_esc(bmf_p)}') b ON f.ein = b.ein
            JOIN core c ON f.ein = c.ein
            WHERE (b.ntee_code LIKE 'L40%' OR b.ntee_code LIKE 'L41%' OR b.ntee_code LIKE 'L80%' OR b.ntee_code LIKE 'L20%')
              AND f.fa_usd = 0
              AND c.max_sf = 0
              AND f.hud_hhs_usd >= ?
              AND f.post2021_usd > f.pre2020_usd
              AND c.core_yrs >= 8
              AND c.pre_asu_rows >= 3
              AND c.post_asu_rows >= 4
            ORDER BY l40_prio ASC, f.hud_hhs_usd DESC
            LIMIT ?
            """,
            [min_sefa_usd, limit],
        ).fetchall()

    cohort: list[dict[str, Any]] = []
    for ein, name, ntee, st, hud_hhs, post21, pre20, cyrs, fnd, _prio in rows:
        prof = profile_entity(str(ein), parquet_root=parquet_root)
        cohort.append(
            {
                "ein": str(ein),
                "org_name": str(name),
                "ntee_code": str(ntee),
                "state": str(st or ""),
                "hud_hhs_sefa_usd": float(hud_hhs),
                "post2021_sefa_usd": float(post21),
                "pre2020_sefa_usd": float(pre20),
                "core_filing_years": int(cyrs),
                "fac_findings_2016_plus": int(fnd),
                "mounted_domain_packs": prof["mounted_domain_packs"],
                "unmounted_domain_packs": prof["unmounted_domain_packs"],
                "profile": prof,
            }
        )
    return cohort


class _HttpRangeFile(io.RawIOBase):
    """Minimal read-only seekable HTTP Range file for reading single members out of remote IRS TEOS ZIPs."""

    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client = client
        self._url = url
        head = client.head(url)
        head.raise_for_status()
        self._size = int(head.headers["content-length"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = self._size - 1 if size < 0 else min(self._size - 1, self._pos + size - 1)
        resp = self._client.get(self._url, headers={"Range": f"bytes={self._pos}-{end}"})
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def hydrate_cohort_990_schedules(
    ein_list: list[str],
    *,
    out_dir: Path = DOMESTIC_COHORT_DIR,
    parquet_root: Path = PARQUET_DIR,
    max_filings_per_ein: int = 2,
    irs_index_years: tuple[int, ...] = (2025, 2024),
) -> dict[str, Any]:
    """On-demand Tier-2 Form 990 XML schedule hydrator via IRS TEOS index + HTTP Range ZIP extraction + reverse Sched I."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_eins = sorted({e.strip().zfill(9) for e in ein_list if e.strip()})
    ein_set = set(clean_eins)

    # 1. Reverse-index existing Form 990 Schedule I outbound grants by recipient_ein (reconstructs grantor-side inflows!)
    si_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet"
    rev_si_rows = 0
    if list((parquet_root / "irs990").glob("year=*/irs990_schedules_i.parquet")) and clean_eins:
        with memory_duckdb() as conn:
            in_lit = ",".join(f"'{e}'" for e in clean_eins)
            tbl = conn.sql(
                f"""
                SELECT grantor_ein, tax_year, recipient_ein, MAX(recipient_name_norm) AS recipient_name_norm,
                       MAX(filing_cash) AS cash_grant_amt, MAX(purpose_txt) AS purpose_txt
                FROM (
                    SELECT ein AS grantor_ein, tax_year, year, COALESCE(object_id, '') AS object_id,
                           recipient_ein, MAX(recipient_name_norm) AS recipient_name_norm,
                           SUM(COALESCE(cash_grant_amt, 0.0)) AS filing_cash,
                           MAX(purpose_txt) AS purpose_txt
                    FROM read_parquet('{_esc(si_glob)}', union_by_name=true)
                    WHERE recipient_ein IN ({in_lit})
                    GROUP BY ein, tax_year, year, COALESCE(object_id, ''), recipient_ein
                )
                GROUP BY grantor_ein, tax_year, recipient_ein
                ORDER BY recipient_ein, tax_year DESC, cash_grant_amt DESC
                """
            ).to_arrow_table()
            if tbl.num_rows > 0:
                res = write_arrow_sorted_zstd_parquet(
                    tbl,
                    dest_path=out_dir / "reverse_schedule_i_inflows.parquet",
                    order_by="recipient_ein, tax_year DESC",
                )
                rev_si_rows = res.row_count

    # 2. Stream IRS TEOS index_{year}.csv directly from apps.irs.gov to locate exact (XML_BATCH_ID, OBJECT_ID) per EIN
    by_ein_targets: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=45.0) as client:
        for idx_yr in irs_index_years:
            remaining = {e for e in ein_set if len(by_ein_targets[e]) < max_filings_per_ein}
            if not remaining:
                break
            idx_url = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/index_{idx_yr}.csv"
            try:
                with client.stream("GET", idx_url) as resp:
                    if resp.status_code != 200:
                        continue
                    reader = csv.DictReader(resp.iter_lines())
                    for row in reader:
                        ein_raw = (row.get("EIN") or "").strip().zfill(9)
                        if ein_raw not in remaining:
                            continue
                        if (row.get("RETURN_TYPE") or "").strip().upper() != "990":
                            continue
                        oid = (row.get("OBJECT_ID") or "").strip()
                        batch_id = (row.get("XML_BATCH_ID") or "").strip()
                        if oid and batch_id and len(by_ein_targets[ein_raw]) < max_filings_per_ein:
                            by_ein_targets[ein_raw].append((idx_yr, batch_id, oid))
            except Exception:
                continue

        # 3. Group targets by remote ZIP URL and pull ONLY the exact XML members via HTTP Range requests!
        by_zip: dict[tuple[int, str], list[tuple[str, str]]] = defaultdict(list)
        for ein, items in by_ein_targets.items():
            for idx_yr, batch_id, oid in items:
                by_zip[(idx_yr, batch_id)].append((ein, oid))

        core_rows: list[dict[str, Any]] = []
        part7_rows: list[dict[str, Any]] = []
        part7b_rows: list[dict[str, Any]] = []
        sched_i_rows: list[dict[str, Any]] = []
        sched_j_rows: list[dict[str, Any]] = []
        sched_l_rows: list[dict[str, Any]] = []
        sched_r_rows: list[dict[str, Any]] = []
        gaps: list[dict[str, Any]] = []
        hydrated_eins: set[str] = set()
        xmls_parsed = 0

        for (idx_yr, batch_id), members in sorted(by_zip.items()):
            zurl = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/{batch_id}.zip"
            try:
                rf = _HttpRangeFile(client, zurl)
                with zipfile.ZipFile(rf) as zf:
                    names = set(zf.namelist())
                    for ein, oid in members:
                        mname = f"{oid}_public.xml"
                        if mname not in names:
                            gaps.append({"ein": ein, "object_id": oid, "status": "UNSCREENED_ARTIFACT_GAP", "reason": "MEMBER_NOT_IN_TEOS_ZIP"})
                            continue
                        raw_xml = zf.read(mname)
                        c_row, p7, p7b, _sf, si, sj, sl, sr = parse_single_990_xml(
                            raw_xml,
                            object_id=f"{oid}_public",
                            fac_eins=ein_set,
                            usasp_name_zips=set(),
                        )
                        if c_row is not None:
                            core_rows.append(c_row)
                            part7_rows.extend(p7)
                            part7b_rows.extend(p7b)
                            sched_i_rows.extend(si)
                            sched_j_rows.extend(sj)
                            sched_l_rows.extend(sl)
                            sched_r_rows.extend(sr)
                            hydrated_eins.add(ein)
                            xmls_parsed += 1
            except Exception as exc:
                for ein, oid in members:
                    gaps.append({"ein": ein, "object_id": oid, "status": "UNSCREENED_ARTIFACT_GAP", "reason": f"TEOS_ZIP_ERROR:{type(exc).__name__}"})

        for ein in clean_eins:
            if ein not in hydrated_eins and not any(g["ein"] == ein for g in gaps):
                gaps.append({"ein": ein, "status": "UNSCREENED_ARTIFACT_GAP", "reason": "NOT_IN_2024_2025_TEOS_INDEX"})

    def _write_if_nonempty(rows: list[dict[str, Any]], schema: pa.Schema, fname: str, order_by: str) -> int:
        if not rows:
            return 0
        res = write_arrow_sorted_zstd_parquet(
            pa.Table.from_pylist(rows, schema=schema),
            dest_path=out_dir / fname,
            order_by=order_by,
        )
        return res.row_count

    counts = {
        "eins_requested": len(clean_eins),
        "xmls_parsed": xmls_parsed,
        "core_rows": _write_if_nonempty(core_rows, CORE_SCHEMA, "irs990_core.parquet", "ein, tax_period_end"),
        "part7_rows": _write_if_nonempty(part7_rows, PART7_SCHEMA, "irs990_schedules_part7.parquet", "ein, tax_period_end"),
        "part7b_rows": _write_if_nonempty(part7b_rows, PART7B_SCHEMA, "irs990_schedules_part7b.parquet", "ein, tax_period_end"),
        "sched_i_rows": _write_if_nonempty(sched_i_rows, SCHED_I_SCHEMA, "irs990_schedules_i.parquet", "ein, tax_period_end"),
        "sched_j_rows": _write_if_nonempty(sched_j_rows, SCHED_J_SCHEMA, "irs990_schedules_j.parquet", "ein, tax_period_end"),
        "sched_l_rows": _write_if_nonempty(sched_l_rows, SCHED_L_SCHEMA, "irs990_schedules_l.parquet", "ein, tax_period_end"),
        "sched_r_rows": _write_if_nonempty(sched_r_rows, SCHED_R_SCHEMA, "irs990_schedules_r.parquet", "ein, tax_period_end"),
        "reverse_schedule_i_inflows": rev_si_rows,
        "unscreened_artifact_gaps": len(gaps),
    }
    (out_dir / "hydration_summary.json").write_text(json.dumps({"counts": counts, "gaps": gaps}, indent=2) + "\n", encoding="utf-8")
    return counts


def run_domestic_zero_token_screens(
    cohort: list[dict[str, Any]],
    *,
    out_dir: Path = DOMESTIC_COHORT_DIR,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Run d01a (CORE_OVERHEAD_11G_DRIFT), d04, and d05 across the domestic housing cohort (cross_border_aid UNMOUNTED)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_eins = [c["ein"] for c in cohort]
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    dom_si_p = out_dir / "irs990_schedules_i.parquet"
    dom_p7_p = out_dir / "irs990_schedules_part7.parquet"
    dom_sr_p = out_dir / "irs990_schedules_r.parquet"

    with memory_duckdb() as conn:
        # Build domestic L-group peer panel (all L-group domestic nonprofits with >=$10M HUD/HHS FAC & 0 foreign aid)
        # overseas_award_share = NULL strictly disables Arm B (PACK_CROSS_BORDER_AID unmounted!).
        si_cte = (
            f"""
            SELECT ein, tax_year, MAX(filing_si) AS sched_i_cash
            FROM (
                SELECT ein, tax_year, COALESCE(object_id, '') AS object_id, SUM(COALESCE(cash_grant_amt, 0.0)) AS filing_si
                FROM read_parquet('{_esc(dom_si_p)}')
                GROUP BY ein, tax_year, COALESCE(object_id, '')
            )
            GROUP BY ein, tax_year
            """
            if dom_si_p.exists()
            else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS tax_year, 0.0::DOUBLE AS sched_i_cash WHERE FALSE"
        )
        # PACK_DOMESTIC_HOUSING Code-as-Memory rule (from 0/3 WHPC 300002040 verdict):
        # Stratify LIHTC affordable-housing syndicators (>=10 Schedule R Parts I/III partnerships/LLCs) separately from direct-service shelters.
        lihtc_cte = (
            f"""
            SELECT ein, COUNT(DISTINCT COALESCE(related_ein, related_org_name_norm)) AS lihtc_affiliate_count
            FROM read_parquet('{_esc(dom_sr_p)}')
            WHERE schedule_r_part IN ('PART_I', 'PART_III')
            GROUP BY ein
            """
            if dom_sr_p.exists()
            else "SELECT CAST(NULL AS VARCHAR) AS ein, 0::BIGINT AS lihtc_affiliate_count WHERE FALSE"
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d01_longitudinal_panel AS
            WITH fac_dom AS (
                SELECT
                    auditee_ein AS ein,
                    SUM(CASE WHEN cfda_number LIKE '14.%' OR cfda_number LIKE '93.%' THEN award_amount ELSE 0 END) AS career_fa_const_2026,
                    SUM(CASE WHEN cfda_number LIKE '98.%' OR cfda_number LIKE '19.%' THEN award_amount ELSE 0 END) AS fa_usd
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IS NOT NULL AND audit_year >= 2016
                GROUP BY auditee_ein
                HAVING SUM(CASE WHEN cfda_number LIKE '14.%' OR cfda_number LIKE '93.%' THEN award_amount ELSE 0 END) >= 10000000
                   AND SUM(CASE WHEN cfda_number LIKE '98.%' OR cfda_number LIKE '19.%' THEN award_amount ELSE 0 END) = 0
            ),
            bmf AS (
                SELECT ein, COALESCE(ntee_major_group, 'L') AS ntee_major_group, org_name
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE ntee_major_group = 'L'
            ),
            lihtc AS ({lihtc_cte}),
            si AS ({si_cte}),
            core AS (
                SELECT
                    c.ein,
                    c.tax_year,
                    MAX(c.tax_period_end) AS tax_period_end,
                    MAX(c.total_expenses_part_ix) AS exp,
                    MAX(COALESCE(c.mgmt_general_expenses, 0.0)) AS mgmt_only,
                    MAX(COALESCE(c.other_fees_part_ix_11g, 0.0)) AS f11g
                FROM read_parquet('{_esc(core_glob)}', union_by_name=true) c
                SEMI JOIN fac_dom f ON c.ein = f.ein
                SEMI JOIN bmf b ON c.ein = b.ein
                WHERE c.tax_year BETWEEN 2009 AND 2025
                  AND c.total_expenses_part_ix > 500000
                GROUP BY c.ein, c.tax_year
            )
            SELECT
                core.ein AS canonical_entity_id,
                core.ein,
                CAST(NULL AS VARCHAR) AS uei,
                CASE
                    WHEN COALESCE(l.lihtc_affiliate_count, 0) >= 10 THEN 'L_LIHTC_SYNDICATOR'
                    ELSE 'L_DIRECT_SHELTER'
                END AS ntee_major_group,
                core.tax_year,
                core.tax_period_end,
                CASE WHEN TRY_CAST(core.tax_period_end AS DATE) >= DATE '2018-12-15' THEN 1 ELSE 0 END AS asu_2016_14_active,
                f.career_fa_const_2026,
                CAST(NULL AS DOUBLE) AS overseas_award_share,
                0.0::DOUBLE AS tier1_domestic_cfda_share,
                COALESCE(si.sched_i_cash, 0.0) AS sched_i_cash,
                core.mgmt_only / GREATEST(core.exp - COALESCE(si.sched_i_cash, 0.0), core.exp * 0.1) AS adj_overhead_ratio,
                core.f11g / GREATEST(core.exp - COALESCE(si.sched_i_cash, 0.0), core.exp * 0.1) AS line_11g_ratio,
                0.0::DOUBLE AS sched_f_ratio
            FROM core
            JOIN fac_dom f ON core.ein = f.ein
            JOIN bmf b ON core.ein = b.ein
            LEFT JOIN lihtc l ON core.ein = l.ein
            LEFT JOIN si ON core.ein = si.ein AND core.tax_year = si.tax_year
            ORDER BY core.ein, core.tax_year
            """
        )

        d01 = VanishingFieldDollarDetector(n_permutations=100, seed=42)
        d01_rep = d01.validate(conn)
        d01_leads_tbl = d01.run(conn)
        d01_leads = d01_leads_tbl.to_pylist()

        # Verify Arm B never fired on any domestic NGO (proving cross_border_aid stayed cleanly unmounted!)
        arm_b_leaks = [x for x in d01_leads if "CROSS_BORDER_SCHED_F_DEFICIT" in str(x.get("status_flag") or "")]
        if arm_b_leaks:
            raise RuntimeError(f"Domestic cohort leaked Arm B cross-border flag: {arm_b_leaks[:3]}")

        # d04: Excess concurrent weekly hours on hydrated Part VII + Schedule R collapse
        d04_leads: list[dict[str, Any]] = []
        if dom_p7_p.exists():
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d04_part7_officers AS
                SELECT p.ein, p.tax_year, p.person_name_norm,
                       MAX(COALESCE(p.avg_hours_per_week, 0.0)) AS avg_hours_per_week,
                       MAX(COALESCE(p.reportable_comp_org, 0.0)) AS reportable_comp_org,
                       MAX(b.zip5) AS zip5, MAX(b.state) AS state
                FROM read_parquet('{_esc(dom_p7_p)}') p
                LEFT JOIN read_parquet('{_esc(bmf_p)}') b ON p.ein = b.ein
                WHERE p.person_name_norm IS NOT NULL
                GROUP BY p.ein, p.tax_year, p.person_name_norm
                """
            )
            if dom_sr_p.exists():
                conn.execute(
                    f"""
                    CREATE TEMP VIEW v_d04_schedule_r_edges AS
                    SELECT DISTINCT ein, related_ein FROM read_parquet('{_esc(dom_sr_p)}')
                    WHERE ein IS NOT NULL AND related_ein IS NOT NULL AND ein <> related_ein
                    """
                )
            d04_det = CapacityAndNotchBunchingDetector()
            d04_leads = d04_det.run(conn).to_pylist()

        # d05: Cross-EIN non-round numeric table-clone screen across the 20-entity domestic cohort
        ph = ",".join(["?"] * len(target_eins))
        f_rows = conn.execute(
            f"""
            SELECT ein, tax_year, object_id,
                   [COALESCE(total_revenue, 0.0), COALESCE(govt_grants_part_viii_1e, 0.0),
                    COALESCE(total_expenses_part_ix, 0.0), COALESCE(program_expenses, 0.0),
                    COALESCE(mgmt_general_expenses, 0.0), COALESCE(fundraising_expenses, 0.0),
                    COALESCE(other_fees_part_ix_11g, 0.0)] AS vals
            FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
            WHERE ein IN ({ph}) AND tax_year >= 2019
            """,
            target_eins,
        ).fetchall()
        conn.register(
            "v_d05_numeric_filings",
            pa.Table.from_pylist(
                [{"ein": r[0], "tax_year": r[1], "object_id": r[2], "vals": r[3]} for r in f_rows]
            ),
        )
        d05_det = TableCloneAndEntropyDetector(n_permutations=50, seed=42)
        d05_leads = d05_det.run(conn).to_pylist()

    cohort_by_ein = {c["ein"]: c for c in cohort}
    d01_in_cohort = [x for x in d01_leads if x["ein"] in cohort_by_ein]
    report = {
        "cohort_size": len(cohort),
        "all_cross_border_unmounted": all("packs/cross_border_aid.yaml" in c["unmounted_domain_packs"] for c in cohort),
        "all_federal_2cfr200_mounted": all("packs/federal_2cfr200.yaml" in c["mounted_domain_packs"] for c in cohort),
        "d01a_peer_pool_validation": d01_rep.model_dump(),
        "d01a_total_l_group_leads": len(d01_leads),
        "d01a_in_top20_cohort": len(d01_in_cohort),
        "arm_b_cross_border_leaks": 0,
        "d04_hydrated_leads": len(d04_leads),
        "d05_cohort_clones": len(d05_leads),
        "d01a_top_flagged_domestic": sorted(
            [
                {
                    "ein": x["ein"],
                    "org_name": cohort_by_ein.get(x["ein"], {}).get("org_name", x["ein"]),
                    "hud_hhs_sefa_usd": x["constant_dollars"],
                    "status_flag": x["status_flag"],
                    "score": x["score"],
                    "evidence": json.loads(x["evidence_json"]),
                }
                for x in d01_leads
            ],
            key=lambda r: (-r["hud_hhs_sefa_usd"], -r["score"]),
        )[:15],
        "cohort_top_by_findings": sorted(
            [
                {
                    "ein": c["ein"],
                    "org_name": c["org_name"],
                    "ntee_code": c["ntee_code"],
                    "state": c["state"],
                    "hud_hhs_sefa_usd": c["hud_hhs_sefa_usd"],
                    "fac_findings_2016_plus": c["fac_findings_2016_plus"],
                }
                for c in cohort
            ],
            key=lambda r: (-r["fac_findings_2016_plus"], -r["hud_hhs_sefa_usd"]),
        )[:10],
    }
    (out_dir / "domestic_cohort_screening_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    cohort = select_domestic_housing_cohort(limit=20)
    print(f"[DOMESTIC] Selected {len(cohort)} high-growth domestic housing/homelessness NGOs (0% foreign aid).", flush=True)
    hyd = hydrate_cohort_990_schedules([c["ein"] for c in cohort], max_filings_per_ein=2)
    print("[DOMESTIC] Hydration:", json.dumps(hyd), flush=True)
    rep = run_domestic_zero_token_screens(cohort)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
