"""Multi-era IRS Form 990 ingesters: NCCS Core (1987-2008) & NODC efile_v3_1 Parquet (2009-2023)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR, STAGE_1A_SEEDS_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run
from ingest.irs990 import ingest_irs990_teos_year

NCCS_CORE_URL_FMT = (
    "https://nccsdata.s3.amazonaws.com/processed_merged/core/{year}/990combined/core_{year}_990combined.parquet"
)
NODC_EFILE_BASE = "https://nccs-efile.s3.us-east-1.amazonaws.com/public/efile_v3_1"


def _norm_sql_ein(col: str) -> str:
    return (
        f"CASE WHEN length(regexp_replace(COALESCE(CAST({col} AS VARCHAR), ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9 "
        f"AND lpad(regexp_replace(COALESCE(CAST({col} AS VARCHAR), ''), '[^0-9]', '', 'g'), 9, '0') <> '000000000' "
        f"THEN lpad(regexp_replace(COALESCE(CAST({col} AS VARCHAR), ''), '[^0-9]', '', 'g'), 9, '0') ELSE NULL END"
    )


def _norm_sql_name(col: str) -> str:
    return (
        f"trim(regexp_replace(regexp_replace("
        f"replace(upper(COALESCE(CAST({col} AS VARCHAR), '')), '&', ' AND '), "
        f"'[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g'))"
    )


def ingest_nccs_legacy_core_year(
    *,
    tax_year: int,
    dest_root: Path | None = None,
    record_db: bool = True,
    force: bool = False,
) -> ParquetWriteResult | None:
    """Ingest one year of NCCS Merged Core (1987-2008) directly from public S3 Parquet."""
    ensure_data_dirs()
    out_dir = (dest_root or (PARQUET_DIR / "irs990")) / f"year={int(tax_year)}"
    out_path = out_dir / "irs990_core.parquet"
    if out_path.exists() and not force:
        return None

    url = NCCS_CORE_URL_FMT.format(year=int(tax_year))
    with memory_duckdb() as conn:
        select_sql = f"""
            SELECT
                {_norm_sql_ein('ein')} AS ein,
                'NCCS_' || CAST({int(tax_year)} AS VARCHAR) || '_' || CAST(row_number() OVER () AS VARCHAR) AS object_id,
                CAST(tax_period AS VARCHAR) AS tax_period_end,
                COALESCE(TRY_CAST(tax_year AS INTEGER), {int(tax_year)}) AS tax_year,
                CAST('' AS VARCHAR) AS name_norm,
                CAST(NULL AS VARCHAR) AS zip5,
                CAST(NULL AS VARCHAR) AS state,
                CASE WHEN COALESCE(is_501c3, FALSE) THEN '990' ELSE '990O' END AS form_type,
                TRY_CAST(total_revenue AS DOUBLE) AS total_revenue,
                TRY_CAST(total_contributions AS DOUBLE) AS govt_grants_part_viii_1e,
                TRY_CAST(total_expenses AS DOUBLE) AS total_expenses_part_ix,
                TRY_CAST(program_service_expense AS DOUBLE) AS program_expenses,
                TRY_CAST(mgmt_general_expense_estimate AS DOUBLE) AS mgmt_general_expenses,
                TRY_CAST(professional_fundraising_fees AS DOUBLE) AS fundraising_expenses,
                TRY_CAST(compensation_current_officers AS DOUBLE) AS other_fees_part_ix_11g,
                FALSE AS has_schedule_f_xml,
                FALSE AS has_schedule_i_xml,
                FALSE AS has_schedule_j_xml,
                FALSE AS has_schedule_l_xml,
                FALSE AS has_schedule_r_xml,
                CAST(NULL AS DOUBLE) AS sched_f_part1_exp,
                CAST(NULL AS DOUBLE) AS sched_f_part2_grants,
                FALSE AS tier2_matched,
                CAST('LEGACY_CORE_ONLY' AS VARCHAR) AS tier2_reason
            FROM read_parquet('{url}')
            WHERE {_norm_sql_ein('ein')} IS NOT NULL
        """
        res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=select_sql,
            dest_path=out_path,
            order_by="ein, tax_period_end",
        )

    if record_db:
        record_ingestion_run(
            stage="1B",
            dataset_name="irs990_core",
            partition_key=f"nccs_legacy_{tax_year}",
            source_url=url,
            result=res,
        )
    return res


def _try_register_remote_parquet(conn, view_name: str, url: str) -> set[str] | None:
    try:
        conn.execute(f"CREATE TEMP VIEW {view_name} AS SELECT * FROM read_parquet('{url}')")
        return {r[0] for r in conn.execute(f"DESCRIBE {view_name}").fetchall()}
    except Exception:
        return None


def _col_or_null(cols: set[str], name: str, cast: str = "VARCHAR") -> str:
    if name in cols:
        return f'TRY_CAST("{name}" AS {cast})' if cast != "VARCHAR" else f'CAST("{name}" AS VARCHAR)'
    return f"CAST(NULL AS {cast})"


def ingest_nodc_efile_year(
    *,
    tax_year: int,
    seeds_dir: Path | None = None,
    dest_root: Path | None = None,
    record_db: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest one year of NODC efile_v3_1 Parquet (2009-2023) into our canonical 8-table 990 schema."""
    ensure_data_dirs()
    out_dir = (dest_root or (PARQUET_DIR / "irs990")) / f"year={int(tax_year)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "irs990_schedules_r.parquet").exists() and not force:
        return {"year": tax_year, "skipped": True}

    s_dir = seeds_dir or STAGE_1A_SEEDS_DIR
    ein_seed = s_dir / "seed_fac_foreign_eins.parquet"
    nz_seed = s_dir / "seed_usaspending_name_zip.parquet"
    y = int(tax_year)

    with memory_duckdb() as conn:
        if ein_seed.exists():
            esc = str(ein_seed).replace("'", "''")
            conn.execute(f"CREATE TEMP VIEW _seed_eins AS SELECT DISTINCT ein FROM read_parquet('{esc}')")
        else:
            conn.execute("CREATE TEMP VIEW _seed_eins AS SELECT CAST(NULL AS VARCHAR) AS ein WHERE FALSE")

        if nz_seed.exists():
            esc = str(nz_seed).replace("'", "''")
            conn.execute(
                f"CREATE TEMP VIEW _seed_nz AS SELECT DISTINCT recipient_name_norm, zip5 FROM read_parquet('{esc}')"
            )
        else:
            conn.execute(
                "CREATE TEMP VIEW _seed_nz AS SELECT CAST(NULL AS VARCHAR) AS recipient_name_norm, CAST(NULL AS VARCHAR) AS zip5 WHERE FALSE"
            )

        h_cols = _try_register_remote_parquet(conn, "_hdr", f"{NODC_EFILE_BASE}/F9-P00-T00-HEADER-{y}.parquet")
        if h_cols is None:
            raise RuntimeError(f"Missing NODC HEADER parquet for {y}")
        rev_cols = _try_register_remote_parquet(conn, "_rev", f"{NODC_EFILE_BASE}/F9-P08-T00-REVENUE-{y}.parquet") or set()
        exp_cols = _try_register_remote_parquet(conn, "_exp", f"{NODC_EFILE_BASE}/F9-P09-T00-EXPENSES-{y}.parquet") or set()
        sf1_cols = _try_register_remote_parquet(conn, "_sf1", f"{NODC_EFILE_BASE}/SF-P01-T01-FRGN-ACTS-BY-REGION-{y}.parquet")
        sf2_cols = _try_register_remote_parquet(conn, "_sf2", f"{NODC_EFILE_BASE}/SF-P02-T01-FRGN-ORG-GRANTS-{y}.parquet")

        # Aggregate Schedule F per OBJECTID to drive Tier-2 scoping condition #2.
        if sf1_cols:
            conn.execute(
                f"""
                CREATE TEMP VIEW _sf1_agg AS
                SELECT CAST(OBJECTID AS VARCHAR) AS oid, SUM(COALESCE({_col_or_null(sf1_cols, 'SF_01_FRGN_REG_TOT_EXP', 'DOUBLE')}, 0.0)) AS p1_exp
                FROM _sf1 GROUP BY 1
                """
            )
        else:
            conn.execute("CREATE TEMP VIEW _sf1_agg AS SELECT CAST(NULL AS VARCHAR) AS oid, 0.0::DOUBLE AS p1_exp WHERE FALSE")

        if sf2_cols:
            conn.execute(
                f"""
                CREATE TEMP VIEW _sf2_agg AS
                SELECT CAST(OBJECTID AS VARCHAR) AS oid,
                       SUM(COALESCE({_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_AMT', 'DOUBLE')}, 0.0)
                         + COALESCE({_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_NC_AMT', 'DOUBLE')}, 0.0)) AS p2_grants
                FROM _sf2 GROUP BY 1
                """
            )
        else:
            conn.execute("CREATE TEMP VIEW _sf2_agg AS SELECT CAST(NULL AS VARCHAR) AS oid, 0.0::DOUBLE AS p2_grants WHERE FALSE")

        rev_join = "LEFT JOIN _rev r ON CAST(h.OBJECTID AS VARCHAR) = CAST(r.OBJECTID AS VARCHAR)" if rev_cols else ""
        exp_join = "LEFT JOIN _exp e ON CAST(h.OBJECTID AS VARCHAR) = CAST(e.OBJECTID AS VARCHAR)" if exp_cols else ""

        core_sql = f"""
            WITH base AS (
                SELECT
                    {_norm_sql_ein('h.ORG_EIN')} AS ein,
                    CAST(h.OBJECTID AS VARCHAR) AS object_id,
                    CAST(h.TAX_PERIOD_END_DATE AS VARCHAR) AS tax_period_end,
                    COALESCE(TRY_CAST(h.TAX_YEAR AS INTEGER), {y}) AS tax_year,
                    {_norm_sql_name('h.ORG_NAME_L1')} AS name_norm,
                    substr(regexp_replace(COALESCE({_col_or_null(h_cols, 'F9_00_ORG_ADDR_ZIP')}, ''), '[^0-9]', '', 'g'), 1, 5) AS zip5,
                    upper(trim(COALESCE({_col_or_null(h_cols, 'F9_00_ORG_ADDR_STATE')}, ''))) AS state,
                    CAST(h.RETURN_TYPE AS VARCHAR) AS form_type,
                    {_col_or_null(rev_cols, 'F9_08_REV_TOT_TOT', 'DOUBLE') if rev_cols else 'CAST(NULL AS DOUBLE)'} AS total_revenue,
                    {_col_or_null(rev_cols, 'F9_08_REV_CONTR_GOVT_GRANT', 'DOUBLE') if rev_cols else 'CAST(NULL AS DOUBLE)'} AS govt_grants_part_viii_1e,
                    {_col_or_null(exp_cols, 'F9_09_EXP_TOT_TOT', 'DOUBLE') if exp_cols else 'CAST(NULL AS DOUBLE)'} AS total_expenses_part_ix,
                    {_col_or_null(exp_cols, 'F9_09_EXP_TOT_PROG', 'DOUBLE') if exp_cols else 'CAST(NULL AS DOUBLE)'} AS program_expenses,
                    {_col_or_null(exp_cols, 'F9_09_EXP_TOT_MGMT', 'DOUBLE') if exp_cols else 'CAST(NULL AS DOUBLE)'} AS mgmt_general_expenses,
                    {_col_or_null(exp_cols, 'F9_09_EXP_TOT_FUNDR', 'DOUBLE') if exp_cols else 'CAST(NULL AS DOUBLE)'} AS fundraising_expenses,
                    {_col_or_null(exp_cols, 'F9_09_EXP_FEE_SVC_OTH_TOT', 'DOUBLE') if exp_cols else 'CAST(NULL AS DOUBLE)'} AS other_fees_part_ix_11g,
                    (sf1.oid IS NOT NULL OR sf2.oid IS NOT NULL) AS has_schedule_f_xml,
                    FALSE AS has_schedule_i_xml,
                    FALSE AS has_schedule_j_xml,
                    FALSE AS has_schedule_l_xml,
                    FALSE AS has_schedule_r_xml,
                    sf1.p1_exp AS sched_f_part1_exp,
                    sf2.p2_grants AS sched_f_part2_grants
                FROM _hdr h
                {rev_join}
                {exp_join}
                LEFT JOIN _sf1_agg sf1 ON CAST(h.OBJECTID AS VARCHAR) = sf1.oid
                LEFT JOIN _sf2_agg sf2 ON CAST(h.OBJECTID AS VARCHAR) = sf2.oid
                WHERE {_norm_sql_ein('h.ORG_EIN')} IS NOT NULL
            )
            SELECT
                b.*,
                (
                    se.ein IS NOT NULL
                    OR COALESCE(b.sched_f_part1_exp, 0.0) > 0.0
                    OR COALESCE(b.sched_f_part2_grants, 0.0) > 0.0
                    OR snz.recipient_name_norm IS NOT NULL
                ) AS tier2_matched,
                CASE
                    WHEN se.ein IS NOT NULL THEN 'FAC_FOREIGN_EIN'
                    WHEN COALESCE(b.sched_f_part1_exp, 0.0) > 0.0 OR COALESCE(b.sched_f_part2_grants, 0.0) > 0.0 THEN 'SCHED_F_NONZERO'
                    WHEN snz.recipient_name_norm IS NOT NULL THEN 'USASPENDING_NAME_ZIP'
                    ELSE NULL
                END AS tier2_reason
            FROM base b
            LEFT JOIN _seed_eins se ON b.ein = se.ein
            LEFT JOIN _seed_nz snz ON b.name_norm = snz.recipient_name_norm AND b.zip5 = snz.zip5
        """
        core_res = write_sorted_zstd_parquet(
            conn, core_sql, out_dir / "irs990_core.parquet", order_by="ein, tax_period_end"
        )
        esc_core = str(out_dir / "irs990_core.parquet").replace("'", "''")
        conn.execute(
            f"CREATE TEMP TABLE _t2_oids AS SELECT DISTINCT object_id, ein, tax_period_end, tax_year "
            f"FROM read_parquet('{esc_core}') WHERE tier2_matched"
        )
        t2_count = int(conn.execute("SELECT COUNT(*) FROM _t2_oids").fetchone()[0])

        # Helper for each Tier-2 schedule table (filtered strictly via SEMI JOIN on _t2_oids)
        def _write_sched(sql: str, fname: str, order_by: str) -> ParquetWriteResult:
            return write_sorted_zstd_parquet(conn, sql, out_dir / fname, order_by=order_by)

        # Part VII-A
        p7_cols = _try_register_remote_parquet(conn, "_p7", f"{NODC_EFILE_BASE}/F9-P07-T01-COMPENSATION-{y}.parquet")
        if p7_cols:
            p7_sql = f"""
                SELECT
                    t.ein, t.tax_period_end, t.tax_year, t.object_id,
                    COALESCE({_col_or_null(p7_cols, 'F9_07_COMP_DTK_NAME_PERS')}, {_col_or_null(p7_cols, 'F9_07_COMP_DTK_NAME_ORG_L1')}) AS person_name,
                    {_norm_sql_name("COALESCE(" + _col_or_null(p7_cols, 'F9_07_COMP_DTK_NAME_PERS') + ", " + _col_or_null(p7_cols, 'F9_07_COMP_DTK_NAME_ORG_L1') + ")")} AS person_name_norm,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_TITLE')} AS title,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_AVE_HOUR_WEEK', 'DOUBLE')} AS avg_hours_per_week,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_AVE_HOUR_WEEK_RL', 'DOUBLE')} AS avg_hours_related,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_COMP_ORG', 'DOUBLE')} AS reportable_comp_org,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_COMP_RLTD', 'DOUBLE')} AS reportable_comp_related,
                    {_col_or_null(p7_cols, 'F9_07_COMP_DTK_COMP_OTH', 'DOUBLE')} AS other_comp
                FROM _p7 s
                JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
            """
        else:
            p7_sql = "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end WHERE FALSE"
        p7_res = _write_sched(p7_sql, "irs990_schedules_part7.parquet", "ein, tax_period_end")

        # Part VII-B Contractors
        p7b_cols = _try_register_remote_parquet(conn, "_p7b", f"{NODC_EFILE_BASE}/F9-P07-T02-CONTRACTORS-{y}.parquet")
        if p7b_cols:
            cname_expr = f"COALESCE({_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_NAME_ORG_L1')}, {_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_NAME_PERS')})"
            p7b_sql = f"""
                SELECT
                    t.ein, t.tax_period_end, t.tax_year, t.object_id,
                    {cname_expr} AS contractor_name,
                    {_norm_sql_name(cname_expr)} AS contractor_name_norm,
                    {_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_ADDR_STATE')} AS contractor_state,
                    substr(regexp_replace(COALESCE({_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_ADDR_ZIP')}, ''), '[^0-9]', '', 'g'), 1, 5) AS contractor_zip5,
                    {_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_ADDR_CNTR')} AS contractor_country,
                    {_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_DESC_SVC')} AS services_desc,
                    {_col_or_null(p7b_cols, 'F9_07_COMP_KONTR_COMP', 'DOUBLE')} AS compensation_amt
                FROM _p7b s
                JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
            """
        else:
            p7b_sql = "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end WHERE FALSE"
        p7b_res = _write_sched(p7b_sql, "irs990_schedules_part7b.parquet", "ein, tax_period_end")

        # Schedule F
        sf_parts = []
        if sf1_cols:
            sf_parts.append(
                f"""
                SELECT t.ein, t.tax_period_end, t.tax_year, t.object_id, 'PART_I_REGION' AS part,
                       {_col_or_null(sf1_cols, 'SF_01_FRGN_REG_REGION')} AS region_or_recipient,
                       {_col_or_null(sf1_cols, 'SF_01_FRGN_REG_SVC_SPECIFIC')} AS activity_or_purpose,
                       {_col_or_null(sf1_cols, 'SF_01_FRGN_REG_TOT_EXP', 'DOUBLE')} AS amount_usd
                FROM _sf1 s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
                """
            )
        if sf2_cols:
            sf_parts.append(
                f"""
                SELECT t.ein, t.tax_period_end, t.tax_year, t.object_id, 'PART_II_FOREIGN_GRANT' AS part,
                       {_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_REGION')} AS region_or_recipient,
                       {_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_PURPOSE')} AS activity_or_purpose,
                       COALESCE({_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_AMT', 'DOUBLE')}, 0.0)
                         + COALESCE({_col_or_null(sf2_cols, 'SF_02_FRGN_ORG_GRANT_NC_AMT', 'DOUBLE')}, 0.0) AS amount_usd
                FROM _sf2 s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
                """
            )
        sf_sql = " UNION ALL ".join(sf_parts) if sf_parts else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end WHERE FALSE"
        sf_res = _write_sched(sf_sql, "irs990_schedules_f.parquet", "ein, tax_period_end")

        # Schedule I
        si_cols = _try_register_remote_parquet(conn, "_si", f"{NODC_EFILE_BASE}/SI-P02-T01-GRANTS-US-ORGS-GOVTS-{y}.parquet")
        if si_cols:
            si_sql = f"""
                SELECT
                    t.ein, t.tax_period_end, t.tax_year, t.object_id,
                    {_norm_sql_ein(_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_EIN'))} AS recipient_ein,
                    {_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_NAME_L1')} AS recipient_name,
                    {_norm_sql_name(_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_NAME_L1'))} AS recipient_name_norm,
                    {_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_ADDR_STATE')} AS recipient_state,
                    substr(regexp_replace(COALESCE({_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_ADDR_ZIP')}, ''), '[^0-9]', '', 'g'), 1, 5) AS recipient_zip5,
                    {_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_AMT_CASH', 'DOUBLE')} AS cash_grant_amt,
                    {_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_AMT_NONCASH', 'DOUBLE')} AS noncash_assist_amt,
                    {_col_or_null(si_cols, 'SI_02_GRANT_US_ORG_PURPOSE')} AS purpose_txt
                FROM _si s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
            """
        else:
            si_sql = "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end WHERE FALSE"
        si_res = _write_sched(si_sql, "irs990_schedules_i.parquet", "ein, tax_period_end")

        # Schedule J
        sj_cols = _try_register_remote_parquet(conn, "_sj", f"{NODC_EFILE_BASE}/SJ-P02-T01-COMPENSATION-DTK-{y}.parquet")
        if sj_cols:
            jname = f"COALESCE({_col_or_null(sj_cols, 'SJ_02_COMP_DTK_NAME_PERS')}, {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_NAME_ORG_L1')})"
            sj_sql = f"""
                SELECT
                    t.ein, t.tax_period_end, t.tax_year, t.object_id,
                    {jname} AS person_name,
                    {_norm_sql_name(jname)} AS person_name_norm,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_TITLE')} AS title,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_BASE_ORG', 'DOUBLE')} AS base_comp_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_BONUS_ORG', 'DOUBLE')} AS bonus_comp_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_OTH_ORG', 'DOUBLE')} AS other_comp_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_DEFERRED_ORG', 'DOUBLE')} AS deferred_comp_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_NONTAX_BEN_ORG', 'DOUBLE')} AS nontaxable_benefits_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_TOT_ORG', 'DOUBLE')} AS total_comp_org,
                    {_col_or_null(sj_cols, 'SJ_02_COMP_DTK_TOT_RLTD', 'DOUBLE')} AS total_comp_related,
                    FALSE AS first_class_travel_ind,
                    FALSE AS housing_allowance_ind,
                    FALSE AS severance_ind
                FROM _sj s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
            """
        else:
            sj_sql = "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end WHERE FALSE"
        sj_res = _write_sched(sj_sql, "irs990_schedules_j.parquet", "ein, tax_period_end")

        # Schedule L Parts I-IV
        sl_parts = []
        sl_specs = [
            ("PART_I", f"SL-P01-T01-EXCESS-BENEFIT-TRANSAC-{y}.parquet", "_sl1", "SL_01_TRANSAC_DSQ_NAME_PERS", "SL_01_TRANSAC_DSQ_NAME_ORG_L1", "SL_01_TRANSAC_RELATIONSHIP", None, None, "SL_01_TRANSAC_DESC"),
            ("PART_II", f"SL-P02-T01-LOANS-INTERESTED-PERS-{y}.parquet", "_sl2", "SL_02_LOAN_INT_NAME_PERS", "SL_02_LOAN_INT_NAME_ORG_L1", "SL_02_LOAN_RELATIONSHIP", "SL_02_LOAN_AMT_ORIGIN_PRINCIPAL", "SL_02_LOAN_BALANCE_DUE", "SL_02_LOAN_PURPOSE"),
            ("PART_III", f"SL-P03-T01-GRANTS-INTERESTED-PERS-{y}.parquet", "_sl3", "SL_03_GRANT_INT_NAME_PERS", "SL_03_GRANT_INT_NAME_ORG_L1", "SL_03_GRANT_RELATIONSHIP", "SL_03_GRANT_AMT", None, "SL_03_GRANT_PURPOSE"),
            ("PART_IV", f"SL-P04-T01-BIZ-TRANSAC-INTERESTED-PERS-{y}.parquet", "_sl4", "SL_04_BIZTRANSAC_INT_NAME_PERS", "SL_04_BIZTRANSAC_INT_NAME_ORG_L1", "SL_04_BIZTRANSAC_RELATIONSHIP", "SL_04_BIZTRANSAC_AMT", None, "SL_04_BIZTRANSAC_DESC"),
        ]
        for p_lbl, fname, vname, cp, co, crel, camt, cbal, cdesc in sl_specs:
            scols = _try_register_remote_parquet(conn, vname, f"{NODC_EFILE_BASE}/{fname}")
            if not scols:
                continue
            ip_e = f"COALESCE({_col_or_null(scols, cp)}, {_col_or_null(scols, co)})"
            amt_e = _col_or_null(scols, camt, "DOUBLE") if camt else "CAST(NULL AS DOUBLE)"
            bal_e = _col_or_null(scols, cbal, "DOUBLE") if cbal else "CAST(NULL AS DOUBLE)"
            sl_parts.append(
                f"""
                SELECT t.ein, t.tax_period_end, t.tax_year, t.object_id, '{p_lbl}' AS schedule_l_part,
                       {ip_e} AS interested_person,
                       {_norm_sql_name(ip_e)} AS interested_person_norm,
                       {_col_or_null(scols, crel)} AS relationship_desc,
                       {amt_e} AS transaction_amount,
                       {bal_e} AS balance_due_amount,
                       {_col_or_null(scols, cdesc)} AS transaction_desc
                FROM {vname} s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
                """
            )
        sl_sql = " UNION ALL ".join(sl_parts) if sl_parts else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end, CAST(NULL AS VARCHAR) AS schedule_l_part WHERE FALSE"
        sl_res = _write_sched(sl_sql, "irs990_schedules_l.parquet", "ein, tax_period_end, schedule_l_part")

        # Schedule R Parts I-V
        sr_parts = []
        sr_specs = [
            ("PART_I", f"SR-P01-T01-ID-DISREGARDED-ENTITIES-{y}.parquet", "_sr1", "SR_01_DISREG_ENTITY_EIN", "SR_01_DISREG_ENTITY_NAME_L1", "SR_01_DISREG_ENTITY_DMCL_STATE", None, "SR_01_DISREG_ENTITY_PRIMARY_ACT", "SR_01_DISREG_ENTITY_INCOME_TOT", "SR_01_DISREG_ENTITY_ASSETS_EOY"),
            ("PART_II", f"SR-P02-T01-ID-RLTD-TAX-EXEMPED-ORGS-{y}.parquet", "_sr2", "SR_02_RLTD_ORG_EIN", "SR_02_RLTD_ORG_NAME_L1", "SR_02_RLTD_ORG_DMCL_STATE", "SR_02_RLTD_ORG_EXEMPT_CODE", "SR_02_RLTD_ORG_PRIMARY_ACT", None, None),
            ("PART_III", f"SR-P03-T01-ID-RLTD-ORGS-TAXABLE-PARTNERSHIP-{y}.parquet", "_sr3", "SR_03_RLTD_ORG_PTR_EIN", "SR_03_RLTD_ORG_PTR_NAME_L1", "SR_03_RLTD_ORG_PTR_DMCL_STATE", None, "SR_03_RLTD_ORG_PTR_PRIMARY_ACT", "SR_03_RLTD_ORG_PTR_TOT_INCOME", "SR_03_RLTD_ORG_PTR_EOY_ASSETS"),
            ("PART_IV", f"SR-P04-T01-ID-RLTD-ORGS-TAXABLE-CORPORATION-{y}.parquet", "_sr4", "SR_04_RLTD_ORG_CORP_EIN", "SR_04_RLTD_ORG_CORP_NAME_L1", "SR_04_RLTD_ORG_CORP_DMCL_STATE", "SR_04_RLTD_ORG_CORP_TYPE", "SR_04_RLTD_ORG_CORP_PRIMARY_ACT", "SR_04_RLTD_ORG_CORP_TOT_INCOME", "SR_04_RLTD_ORG_CORP_EOY_ASSETS"),
            ("PART_V", f"SR-P05-T01-TRANSACTIONS-RLTD-ORGS-{y}.parquet", "_sr5", None, "SR_05_TRANSAC_NAME_L1", None, "SR_05_TRANSAC_TYPE", "SR_05_TRANSAC_METHOD_DETERMIN", "SR_05_TRANSAC_AMT_INVOLVED", None),
        ]
        for p_lbl, fname, vname, cein, cname, cdom, ctyp, cact, camt, cass in sr_specs:
            scols = _try_register_remote_parquet(conn, vname, f"{NODC_EFILE_BASE}/{fname}")
            if not scols:
                continue
            ein_e = _norm_sql_ein(_col_or_null(scols, cein)) if cein else "CAST(NULL AS VARCHAR)"
            nm_e = _col_or_null(scols, cname)
            sr_parts.append(
                f"""
                SELECT t.ein, t.tax_period_end, t.tax_year, t.object_id, '{p_lbl}' AS schedule_r_part,
                       {ein_e} AS related_ein,
                       {nm_e} AS related_org_name,
                       {_norm_sql_name(nm_e)} AS related_org_name_norm,
                       {_col_or_null(scols, cdom) if cdom else 'CAST(NULL AS VARCHAR)'} AS domicile_state_or_country,
                       {_col_or_null(scols, ctyp) if ctyp else 'CAST(NULL AS VARCHAR)'} AS entity_or_tx_type,
                       {_col_or_null(scols, cact) if cact else 'CAST(NULL AS VARCHAR)'} AS primary_activity_txt,
                       {_col_or_null(scols, camt, 'DOUBLE') if camt else 'CAST(NULL AS DOUBLE)'} AS amount_or_income_usd,
                       {_col_or_null(scols, cass, 'DOUBLE') if cass else 'CAST(NULL AS DOUBLE)'} AS eoy_assets_usd,
                       FALSE AS controlled_org_ind
                FROM {vname} s JOIN _t2_oids t ON CAST(s.OBJECTID AS VARCHAR) = t.object_id
                """
            )
        sr_sql = " UNION ALL ".join(sr_parts) if sr_parts else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS tax_period_end, CAST(NULL AS VARCHAR) AS schedule_r_part WHERE FALSE"
        sr_res = _write_sched(sr_sql, "irs990_schedules_r.parquet", "ein, tax_period_end, schedule_r_part")

    if record_db:
        for dname, res in (
            ("irs990_core", core_res),
            ("irs990_schedules_part7", p7_res),
            ("irs990_schedules_part7b", p7b_res),
            ("irs990_schedules_f", sf_res),
            ("irs990_schedules_i", si_res),
            ("irs990_schedules_j", sj_res),
            ("irs990_schedules_l", sl_res),
            ("irs990_schedules_r", sr_res),
        ):
            record_ingestion_run(
                stage="1B",
                dataset_name=dname,
                partition_key=f"nodc_{y}",
                source_url=f"{NODC_EFILE_BASE}/F9-P00-T00-HEADER-{y}.parquet",
                result=res,
            )

    return {
        "year": y,
        "core_rows": core_res.row_count,
        "tier2_matched": t2_count,
        "tier2_rate": round(t2_count / core_res.row_count, 5) if core_res.row_count else 0.0,
        "part7": p7_res.row_count,
        "part7b": p7b_res.row_count,
        "sched_f": sf_res.row_count,
        "sched_i": si_res.row_count,
        "sched_j": sj_res.row_count,
        "sched_l": sl_res.row_count,
        "sched_r": sr_res.row_count,
    }


def run_step3c_full_irs990_backfill(
    *,
    legacy_years: list[int] | None = None,
    nodc_years: list[int] | None = None,
    teos_years: list[int] | None = None,
    record_db: bool = True,
) -> dict[str, Any]:
    """Execute Step 3C: NCCS Core (1987-2008) + NODC efile_v3_1 (2009-2023) + IRS TEOS XML (2024-2026)."""
    l_years = legacy_years if legacy_years is not None else list(range(1987, 2009))
    n_years = nodc_years if nodc_years is not None else list(range(2009, 2024))
    t_years = teos_years if teos_years is not None else [2024, 2025, 2026]

    out: dict[str, Any] = {"legacy": [], "nodc": [], "teos": [], "errors": []}

    for yr in l_years:
        try:
            res = ingest_nccs_legacy_core_year(tax_year=yr, record_db=record_db)
            if res:
                print(f"  [NCCS Core {yr}] {res.row_count:,} rows ({res.bytes_on_disk/1e6:.1f} MB)", flush=True)
                out["legacy"].append({"year": yr, "rows": res.row_count, "bytes": res.bytes_on_disk})
        except Exception as exc:
            out["errors"].append({"task": f"nccs_{yr}", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [ERR NCCS {yr}] {exc}", file=sys.stderr, flush=True)

    for yr in n_years:
        try:
            summary = ingest_nodc_efile_year(tax_year=yr, record_db=record_db)
            print(f"  [NODC efile {yr}] {summary}", flush=True)
            out["nodc"].append(summary)
        except Exception as exc:
            out["errors"].append({"task": f"nodc_{yr}", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [ERR NODC {yr}] {exc}", file=sys.stderr, flush=True)

    for yr in t_years:
        try:
            # Skip if year already has the upgraded schedules_r table.
            if (PARQUET_DIR / "irs990" / f"year={yr}" / "irs990_schedules_r.parquet").exists():
                print(f"  [IRS TEOS {yr}] already upgraded; skipping.", flush=True)
                continue
            s = ingest_irs990_teos_year(filing_year=yr, record_db=record_db)
            rec = {
                "year": yr,
                "core_rows": s.total_xml_parsed,
                "tier2_matched": s.tier2_matched_count,
                "tier2_rate": round(s.tier2_match_rate, 5),
                "part7b": s.part7b_result.row_count,
                "sched_l": s.sched_l_result.row_count,
                "sched_r": s.sched_r_result.row_count,
            }
            print(f"  [IRS TEOS {yr}] {rec}", flush=True)
            out["teos"].append(rec)
        except Exception as exc:
            out["errors"].append({"task": f"teos_{yr}", "error": f"{type(exc).__name__}: {exc}"})
            print(f"  [ERR TEOS {yr}] {exc}", file=sys.stderr, flush=True)

    return out


if __name__ == "__main__":
    print(json.dumps(run_step3c_full_irs990_backfill(), indent=2), flush=True)
