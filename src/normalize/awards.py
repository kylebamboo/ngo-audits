"""Phase 2.2: Non-overlapping IDV/child/standalone award rollups, outlay_status, deflators, and DOGE bridge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import psycopg

from common.config import DATABASE_URL, PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet


@dataclass(frozen=True)
class AwardNormalizationSummary:
    """Summary and cent-level control-sum verification for Phase 2 award rollups."""

    idv_parent_count: int
    child_order_count: int
    standalone_count: int
    raw_net_obligated: float
    rollup_net_obligated: float
    control_sum_diff_usd: float
    pre_2019_unknown_outlay_pct: float
    doge_unique_matches: int
    doge_ambiguous_matches: int
    doge_unmatched: int


def build_award_rollups_and_doge_bridge(
    *,
    parquet_root: Path | None = None,
    out_dir: Path | None = None,
    write_postgres: bool = False,
    database_url: str = DATABASE_URL,
) -> AwardNormalizationSummary:
    """Materialize deflators, IDV/child/standalone rollups, v_idv_family_rollup, and bridge_doge_to_usaspending."""
    p_root = parquet_root or PARQUET_DIR
    norm_dir = out_dir or (p_root / "normalized")
    norm_dir.mkdir(parents=True, exist_ok=True)

    fa_path = p_root / "foreign_assistance.parquet"
    prime_glob = p_root / "usaspending_prime" / "**" / "*.parquet"
    doge_path = p_root / "doge_receipts.parquet"

    prime_files = list((p_root / "usaspending_prime").rglob("*.parquet"))
    if not prime_files:
        raise RuntimeError(f"No usaspending_prime Parquet files found under {p_root / 'usaspending_prime'}")

    esc_prime = str(prime_glob).replace("'", "''")

    with memory_duckdb() as conn:
        # 1. Constant-dollar deflators from ForeignAssistance.gov (rebased to latest available year = 1.0).
        if fa_path.exists():
            esc_fa = str(fa_path).replace("'", "''")
            deflator_sql = f"""
                WITH raw_def AS (
                    SELECT
                        fiscal_year,
                        SUM(constant_dollar_amount) / NULLIF(SUM(current_dollar_amount), 0) AS raw_ratio
                    FROM read_parquet('{esc_fa}')
                    WHERE fiscal_year IS NOT NULL
                      AND current_dollar_amount > 0
                      AND constant_dollar_amount > 0
                    GROUP BY fiscal_year
                ),
                base AS (
                    SELECT raw_ratio AS base_ratio
                    FROM raw_def
                    ORDER BY fiscal_year DESC
                    LIMIT 1
                )
                SELECT
                    r.fiscal_year,
                    r.raw_ratio / NULLIF(b.base_ratio, 0) AS deflator_to_const_2026
                FROM raw_def r
                CROSS JOIN base b
            """
        else:
            deflator_sql = "SELECT 2024 AS fiscal_year, 1.0::DOUBLE AS deflator_to_const_2026"

        deflator_out = norm_dir / "deflators_2026.parquet"
        write_sorted_zstd_parquet(conn, deflator_sql, deflator_out, order_by="fiscal_year")
        esc_def = str(deflator_out).replace("'", "''")

        # 2. Canonical per-award lifecycle rollup keyed strictly on generated_unique_award_id.
        conn.execute(
            f"""
            CREATE TEMP VIEW _prime_with_def AS
            SELECT
                p.*,
                COALESCE(d.deflator_to_const_2026, 1.0) AS deflator_to_const_2026
            FROM read_parquet('{esc_prime}', union_by_name=true) p
            LEFT JOIN read_parquet('{esc_def}') d ON p.fiscal_year = d.fiscal_year
            """
        )

        raw_net_obligated = conn.execute(
            "SELECT COALESCE(SUM(CAST(ROUND(COALESCE(federal_action_obligation, 0.0), 2) AS DECIMAL(18, 2))), CAST(0.00 AS DECIMAL(18, 2))) FROM _prime_with_def"
        ).fetchone()[0]

        prime_cols = {r[0] for r in conn.execute("DESCRIBE _prime_with_def").fetchall()}
        naics_expr = "arg_max(naics_code, action_date)" if "naics_code" in prime_cols else "CAST(NULL AS VARCHAR)"
        comp_expr = (
            "arg_max(extent_competed_code, action_date)"
            if "extent_competed_code" in prime_cols
            else "CAST(NULL AS VARCHAR)"
        )
        office_code_expr = (
            "arg_max(awarding_office_code, action_date)"
            if "awarding_office_code" in prime_cols
            else "CAST(NULL AS VARCHAR)"
        )
        office_name_expr = (
            "arg_max(awarding_office_name, action_date)"
            if "awarding_office_name" in prime_cols
            else "CAST(NULL AS VARCHAR)"
        )
        parent_uei_expr = (
            "arg_max(recipient_parent_uei, action_date)"
            if "recipient_parent_uei" in prime_cols
            else "CAST(NULL AS VARCHAR)"
        )
        officer_parts = [
            f"NULLIF(trim(COALESCE(arg_max(highly_compensated_officer_{i}_name, action_date), '')), '')"
            for i in range(1, 6)
            if f"highly_compensated_officer_{i}_name" in prime_cols
        ]
        officers_expr = f"concat_ws('|', {', '.join(officer_parts)})" if officer_parts else "''"

        # Optional 4-tier pre-DATA-Act outlay recovery lookup tables (ForeignAssistance disbursements + FAC SEFA)
        if fa_path.exists():
            esc_fa = str(fa_path).replace("'", "''")
            fa_disb_cte = f"""
                SELECT
                    upper(regexp_replace(COALESCE(activity_project_number, ''), '[^A-Za-z0-9]', '', 'g')) AS norm_proj_code,
                    CAST(ROUND(SUM(COALESCE(current_dollar_amount, 0.0)), 2) AS DECIMAL(18, 2)) AS fa_disbursed_usd
                FROM read_parquet('{esc_fa}')
                WHERE lower(COALESCE(transaction_type_name, '')) = 'disbursements'
                  AND activity_project_number IS NOT NULL
                  AND length(regexp_replace(COALESCE(activity_project_number, ''), '[^A-Za-z0-9]', '', 'g')) >= 6
                GROUP BY 1
            """
        else:
            fa_disb_cte = "SELECT CAST(NULL AS VARCHAR) AS norm_proj_code, CAST(0.00 AS DECIMAL(18, 2)) AS fa_disbursed_usd WHERE FALSE"

        fac_aud_p = p_root / "fac" / "fac_single_audits.parquet"
        cw_norm_p = norm_dir / "entity_crosswalk.parquet"
        if fac_aud_p.exists() and cw_norm_p.exists():
            esc_fac_aud = str(fac_aud_p).replace("'", "''")
            esc_cw_norm = str(cw_norm_p).replace("'", "''")
            fac_sefa_cte = f"""
                SELECT
                    cw.uei AS recipient_uei,
                    TRIM(COALESCE(f.cfda_number, '')) AS cfda_number,
                    CAST(ROUND(SUM(COALESCE(f.award_amount, 0.0)), 2) AS DECIMAL(18, 2)) AS fac_sefa_expended_usd
                FROM read_parquet('{esc_fac_aud}') f
                JOIN read_parquet('{esc_cw_norm}') cw ON f.auditee_ein = cw.ein
                WHERE cw.uei IS NOT NULL AND f.cfda_number IS NOT NULL AND f.audit_year <= 2018
                GROUP BY 1, 2
            """
        else:
            fac_sefa_cte = (
                "SELECT CAST(NULL AS VARCHAR) AS recipient_uei, CAST(NULL AS VARCHAR) AS cfda_number, "
                "CAST(0.00 AS DECIMAL(18, 2)) AS fac_sefa_expended_usd WHERE FALSE"
            )

        conn.execute(
            f"""
            CREATE TEMP VIEW _award_lifecycle AS
            WITH fa_disb AS ({fa_disb_cte}),
            fac_sefa AS ({fac_sefa_cte}),
            agg AS (
                SELECT
                    generated_unique_award_id,
                    CASE
                        WHEN generated_unique_award_id LIKE 'CONT_IDV_%' THEN 'IDV_PARENT'
                        WHEN parent_award_piid IS NOT NULL AND trim(parent_award_piid) <> '' THEN 'CHILD_ORDER'
                        ELSE 'STANDALONE'
                    END AS award_bucket,
                    arg_max(award_kind, action_date) AS award_kind,
                    arg_max(awarding_agency_code, action_date) AS awarding_agency_code,
                    arg_max(awarding_sub_agency_code, action_date) AS awarding_sub_agency_code,
                    {office_code_expr} AS awarding_office_code,
                    {office_name_expr} AS awarding_office_name,
                    arg_max(funding_agency_code, action_date) AS funding_agency_code,
                    arg_max(award_id_piid, action_date) AS award_id_piid,
                    arg_max(award_id_fain, action_date) AS award_id_fain,
                    arg_max(parent_award_piid, action_date) AS parent_award_piid,
                    arg_max(parent_generated_unique_award_id, action_date) AS parent_generated_unique_award_id,
                    arg_max(award_type_code, action_date) AS award_type_code,
                    arg_max(idv_type_code, action_date) AS idv_type_code,
                    arg_max(cfda_number, action_date) AS cfda_number,
                    arg_max(product_or_service_code, action_date) AS product_or_service_code,
                    {naics_expr} AS naics_code,
                    {comp_expr} AS extent_competed_code,
                    arg_max(recipient_uei, action_date) AS recipient_uei,
                    {parent_uei_expr} AS recipient_parent_uei,
                    arg_max(recipient_duns, action_date) AS recipient_duns,
                    arg_max(recipient_name_norm, action_date) AS recipient_name_norm,
                    arg_max(recipient_country_code, action_date) AS recipient_country_code,
                    arg_max(pop_country_code, action_date) AS pop_country_code,
                    arg_max(award_description, action_date) AS award_description,
                    {officers_expr} AS officers_csv,
                    COUNT(*) AS txn_count,
                    MIN(fiscal_year) AS min_fiscal_year,
                    MAX(fiscal_year) AS max_fiscal_year,
                    MIN(action_date) AS first_action_date,
                    MAX(action_date) AS latest_action_date,
                    arg_max(action_type_code, action_date) AS latest_action_type_code,
                    MIN(period_of_performance_start_date) AS period_of_performance_start_date,
                    MAX(period_of_performance_current_end_date) AS period_of_performance_current_end_date,
                    SUM(CAST(ROUND(COALESCE(federal_action_obligation, 0.0), 2) AS DECIMAL(18, 2))) AS net_obligated,
                    CAST(ROUND(SUM(COALESCE(federal_action_obligation, 0.0) * deflator_to_const_2026), 2) AS DECIMAL(18, 2)) AS net_obligated_const_2026,
                    CASE
                        WHEN COUNT(base_and_all_options_value) > 0
                        THEN SUM(CAST(ROUND(COALESCE(base_and_all_options_value, 0.0), 2) AS DECIMAL(18, 2)))
                        ELSE CAST(NULL AS DECIMAL(18, 2))
                    END AS max_ceiling_value,
                    MAX(CAST(ROUND(total_outlayed_amount, 2) AS DECIMAL(18, 2))) AS cumulative_outlays
                FROM _prime_with_def
                GROUP BY generated_unique_award_id,
                    CASE
                        WHEN generated_unique_award_id LIKE 'CONT_IDV_%' THEN 'IDV_PARENT'
                        WHEN parent_award_piid IS NOT NULL AND trim(parent_award_piid) <> '' THEN 'CHILD_ORDER'
                        ELSE 'STANDALONE'
                    END
            ),
            enriched AS (
                SELECT
                    a.*,
                    upper(regexp_replace(COALESCE(a.award_id_piid, a.award_id_fain, ''), '[^A-Za-z0-9]', '', 'g')) AS norm_award_code,
                    upper(regexp_replace(COALESCE(a.parent_award_piid, ''), '[^A-Za-z0-9]', '', 'g')) AS norm_parent_piid,
                    fd.fa_disbursed_usd,
                    fs.fac_sefa_expended_usd
                FROM agg a
                LEFT JOIN fa_disb fd
                    ON upper(regexp_replace(COALESCE(a.award_id_piid, a.award_id_fain, ''), '[^A-Za-z0-9]', '', 'g')) = fd.norm_proj_code
                LEFT JOIN fac_sefa fs
                    ON a.recipient_uei = fs.recipient_uei
                   AND TRIM(COALESCE(a.cfda_number, '')) = fs.cfda_number
                   AND TRIM(COALESCE(a.cfda_number, '')) <> ''
            )
            SELECT
                generated_unique_award_id, award_bucket, award_kind, awarding_agency_code, awarding_sub_agency_code,
                awarding_office_code, awarding_office_name, funding_agency_code, award_id_piid, award_id_fain,
                parent_award_piid, parent_generated_unique_award_id, award_type_code, idv_type_code, cfda_number,
                product_or_service_code, naics_code, extent_competed_code, recipient_uei, recipient_parent_uei,
                recipient_duns, recipient_name_norm, recipient_country_code, pop_country_code, award_description,
                officers_csv, txn_count, min_fiscal_year, max_fiscal_year, first_action_date, latest_action_date,
                latest_action_type_code, period_of_performance_start_date, period_of_performance_current_end_date,
                net_obligated, net_obligated_const_2026, max_ceiling_value, cumulative_outlays,
                CASE
                    WHEN cumulative_outlays IS NOT NULL AND cumulative_outlays <> 0 THEN 'REPORTED_NONZERO'
                    WHEN cumulative_outlays = 0 AND max_fiscal_year >= 2019 THEN 'REPORTED_ZERO'
                    ELSE 'UNKNOWN_PRE_FILE_C'
                END AS outlay_status,
                CASE
                    WHEN cumulative_outlays IS NOT NULL AND (cumulative_outlays <> 0 OR max_fiscal_year >= 2019) THEN cumulative_outlays
                    WHEN fa_disbursed_usd IS NOT NULL AND fa_disbursed_usd > 0 THEN LEAST(GREATEST(net_obligated, CAST(0.00 AS DECIMAL(18, 2))), fa_disbursed_usd)
                    WHEN fac_sefa_expended_usd IS NOT NULL AND fac_sefa_expended_usd > 0 AND max_fiscal_year <= 2018 THEN LEAST(GREATEST(net_obligated, CAST(0.00 AS DECIMAL(18, 2))), fac_sefa_expended_usd)
                    WHEN max_fiscal_year <= 2019 AND net_obligated > 0 AND TRY_CAST(period_of_performance_current_end_date AS DATE) <= DATE '2020-09-30' THEN net_obligated
                    ELSE NULL
                END AS effective_outlay_usd,
                CASE
                    WHEN cumulative_outlays IS NOT NULL AND (cumulative_outlays <> 0 OR max_fiscal_year >= 2019) THEN 'REPORTED_FILE_C'
                    WHEN fa_disbursed_usd IS NOT NULL AND fa_disbursed_usd > 0 THEN 'IMPUTED_FA_DISBURSEMENT'
                    WHEN fac_sefa_expended_usd IS NOT NULL AND fac_sefa_expended_usd > 0 AND max_fiscal_year <= 2018 THEN 'IMPUTED_FAC_SEFA'
                    WHEN max_fiscal_year <= 2019 AND net_obligated > 0 AND TRY_CAST(period_of_performance_current_end_date AS DATE) <= DATE '2020-09-30' THEN 'CONVERGED_31USC1552_CLOSED'
                    WHEN max_fiscal_year >= 2024 THEN 'PENDING_RECENT_FILE_C'
                    ELSE 'UNOBSERVED_LEGACY'
                END AS outlay_source,
                CASE
                    WHEN max_ceiling_value IS NOT NULL THEN max_ceiling_value - net_obligated
                    ELSE NULL
                END AS unexercised_ceiling,
                norm_award_code,
                norm_parent_piid
            FROM enriched
            """
        )

        # Materialize the 3 strictly non-overlapping award tables.
        idv_out = norm_dir / "awards_idv_parents.parquet"
        child_out = norm_dir / "awards_child_orders.parquet"
        standalone_out = norm_dir / "awards_standalone.parquet"

        idv_res = write_sorted_zstd_parquet(
            conn,
            "SELECT * FROM _award_lifecycle WHERE award_bucket = 'IDV_PARENT'",
            idv_out,
            order_by="generated_unique_award_id",
        )
        child_res = write_sorted_zstd_parquet(
            conn,
            "SELECT * FROM _award_lifecycle WHERE award_bucket = 'CHILD_ORDER'",
            child_out,
            order_by="generated_unique_award_id",
        )
        standalone_res = write_sorted_zstd_parquet(
            conn,
            "SELECT * FROM _award_lifecycle WHERE award_bucket = 'STANDALONE'",
            standalone_out,
            order_by="generated_unique_award_id",
        )

        esc_idv = str(idv_out).replace("'", "''")
        esc_child = str(child_out).replace("'", "''")
        esc_standalone = str(standalone_out).replace("'", "''")

        # 3. Verify exact cent-level DECIMAL(18,2) control sum across the 3 non-overlapping tables.
        rollup_net_obligated = conn.execute(
            f"""
            SELECT
                (SELECT COALESCE(SUM(net_obligated), CAST(0.00 AS DECIMAL(18, 2))) FROM read_parquet('{esc_idv}'))
              + (SELECT COALESCE(SUM(net_obligated), CAST(0.00 AS DECIMAL(18, 2))) FROM read_parquet('{esc_child}'))
              + (SELECT COALESCE(SUM(net_obligated), CAST(0.00 AS DECIMAL(18, 2))) FROM read_parquet('{esc_standalone}'))
            """
        ).fetchone()[0]

        # 4. Materialize v_idv_family_rollup with bounded WITH RECURSIVE (max_depth = 4, cycle-guarded)
        #    for 3-tier Master IDV -> Child BPA/IDV -> Grandchild Orders + zero-download MATOC shared-ceiling pool cap.
        idv_family_out = norm_dir / "v_idv_family_rollup.parquet"
        write_sorted_zstd_parquet(
            conn,
            f"""
            WITH RECURSIVE idv_index AS (
                SELECT
                    generated_unique_award_id,
                    awarding_agency_code,
                    norm_award_code,
                    parent_generated_unique_award_id,
                    norm_parent_piid
                FROM read_parquet('{esc_idv}')
            ),
            idv_parent_edges AS (
                -- Map each IDV to its direct parent IDV (strictly cycle-guarded: child <> parent)
                SELECT
                    c.generated_unique_award_id AS child_key,
                    MIN(p.generated_unique_award_id) AS parent_key
                FROM idv_index c
                JOIN idv_index p
                    ON p.generated_unique_award_id <> c.generated_unique_award_id
                   AND (
                        (c.parent_generated_unique_award_id IS NOT NULL
                         AND trim(c.parent_generated_unique_award_id) <> ''
                         AND p.generated_unique_award_id = c.parent_generated_unique_award_id)
                        OR (
                            (c.parent_generated_unique_award_id IS NULL OR trim(c.parent_generated_unique_award_id) = '')
                            AND c.norm_parent_piid <> ''
                            AND c.norm_parent_piid <> c.norm_award_code
                            AND p.awarding_agency_code = c.awarding_agency_code
                            AND p.norm_award_code = c.norm_parent_piid
                        )
                   )
                GROUP BY c.generated_unique_award_id
            ),
            idv_ancestors AS (
                SELECT
                    i.generated_unique_award_id AS leaf_idv_key,
                    i.generated_unique_award_id AS current_key,
                    0 AS depth,
                    [i.generated_unique_award_id] AS visited_keys
                FROM idv_index i
                UNION ALL
                SELECT
                    a.leaf_idv_key,
                    e.parent_key AS current_key,
                    a.depth + 1 AS depth,
                    list_append(a.visited_keys, e.parent_key) AS visited_keys
                FROM idv_ancestors a
                JOIN idv_parent_edges e ON a.current_key = e.child_key
                WHERE a.depth < 4
                  AND e.parent_key IS NOT NULL
                  AND NOT list_contains(a.visited_keys, e.parent_key)
            ),
            idv_to_root AS (
                SELECT
                    leaf_idv_key,
                    arg_max(current_key, depth) AS root_idv_unique_key,
                    MAX(depth) AS idv_depth
                FROM idv_ancestors
                GROUP BY leaf_idv_key
            ),
            child_resolved AS (
                -- Map each child/grandchild order to its immediate IDV, then walk up to root_idv_unique_key
                SELECT
                    c.generated_unique_award_id AS order_key,
                    COALESCE(r.root_idv_unique_key, direct_p.generated_unique_award_id) AS root_idv_unique_key,
                    COALESCE(r.idv_depth, 0) + 1 AS order_depth,
                    c.net_obligated,
                    c.net_obligated_const_2026,
                    COALESCE(c.cumulative_outlays, CAST(0.00 AS DECIMAL(18, 2))) AS known_outlays
                FROM read_parquet('{esc_child}') c
                LEFT JOIN (
                    SELECT awarding_agency_code, norm_award_code, MIN(generated_unique_award_id) AS generated_unique_award_id
                    FROM idv_index
                    GROUP BY awarding_agency_code, norm_award_code
                ) direct_p
                    ON (
                        (c.parent_generated_unique_award_id IS NOT NULL
                         AND trim(c.parent_generated_unique_award_id) <> ''
                         AND direct_p.generated_unique_award_id = c.parent_generated_unique_award_id)
                        OR (
                            c.awarding_agency_code = direct_p.awarding_agency_code
                            AND c.norm_parent_piid <> ''
                            AND c.norm_parent_piid = direct_p.norm_award_code
                        )
                    )
                LEFT JOIN idv_to_root r ON direct_p.generated_unique_award_id = r.leaf_idv_key
            ),
            child_agg AS (
                SELECT
                    root_idv_unique_key,
                    COUNT(*) AS child_order_count,
                    MAX(order_depth) AS max_tree_depth,
                    SUM(net_obligated) AS children_net_obligated,
                    SUM(net_obligated_const_2026) AS children_net_obligated_const_2026,
                    SUM(known_outlays) AS children_known_outlays
                FROM child_resolved
                WHERE root_idv_unique_key IS NOT NULL
                GROUP BY root_idv_unique_key
            ),
            base_idv AS (
                SELECT
                    p.generated_unique_award_id AS idv_unique_award_id,
                    COALESCE(r.root_idv_unique_key, p.generated_unique_award_id) AS root_idv_unique_key,
                    COALESCE(r.idv_depth, 0) AS idv_hierarchy_depth,
                    p.awarding_agency_code,
                    p.awarding_sub_agency_code,
                    p.awarding_office_code,
                    p.naics_code,
                    p.award_id_piid AS idv_piid,
                    p.norm_award_code AS norm_idv_piid,
                    p.recipient_uei,
                    p.recipient_name_norm,
                    p.first_action_date,
                    p.max_ceiling_value AS idv_ceiling_value,
                    p.net_obligated AS idv_direct_obligated,
                    COALESCE(c.child_order_count, 0) AS child_order_count,
                    COALESCE(c.max_tree_depth, 0) AS max_tree_depth,
                    COALESCE(c.children_net_obligated, CAST(0.00 AS DECIMAL(18, 2))) AS children_net_obligated,
                    COALESCE(c.children_known_outlays, CAST(0.00 AS DECIMAL(18, 2))) AS children_known_outlays,
                    p.outlay_status,
                    p.outlay_source,
                    CASE
                        WHEN COALESCE(r.idv_depth, 0) = 0
                         AND p.max_ceiling_value >= CAST(25000000.00 AS DECIMAL(18, 2))
                         AND p.naics_code IS NOT NULL AND trim(p.naics_code) <> ''
                         AND p.first_action_date IS NOT NULL
                        THEN concat_ws(
                            '|',
                            COALESCE(p.awarding_sub_agency_code, p.awarding_agency_code, ''),
                            COALESCE(p.awarding_office_code, ''),
                            trim(p.naics_code),
                            CAST(p.max_ceiling_value AS VARCHAR),
                            strftime(date_trunc('month', TRY_CAST(p.first_action_date AS DATE)), '%Y-%m'),
                            substr(p.norm_award_code, 1, 8)
                        )
                        ELSE NULL
                    END AS _matoc_candidate_key
                FROM read_parquet('{esc_idv}') p
                LEFT JOIN idv_to_root r ON p.generated_unique_award_id = r.leaf_idv_key
                LEFT JOIN child_agg c ON p.generated_unique_award_id = c.root_idv_unique_key
            ),
            matoc_pools AS (
                SELECT
                    _matoc_candidate_key,
                    COUNT(DISTINCT COALESCE(recipient_uei, recipient_name_norm)) AS pool_holder_count,
                    SUM(children_net_obligated + idv_direct_obligated) AS pool_total_obligated
                FROM base_idv
                WHERE _matoc_candidate_key IS NOT NULL
                GROUP BY _matoc_candidate_key
                HAVING COUNT(DISTINCT COALESCE(recipient_uei, recipient_name_norm)) >= 2
            )
            SELECT
                b.idv_unique_award_id,
                b.root_idv_unique_key,
                b.idv_hierarchy_depth,
                b.awarding_agency_code,
                b.idv_piid,
                b.norm_idv_piid,
                b.recipient_uei,
                b.recipient_name_norm,
                b.idv_ceiling_value,
                b.idv_direct_obligated,
                b.child_order_count,
                b.max_tree_depth,
                b.children_net_obligated,
                b.children_known_outlays,
                CASE
                    WHEN b.idv_ceiling_value IS NOT NULL
                    THEN b.idv_ceiling_value - b.children_net_obligated - b.idv_direct_obligated
                    ELSE NULL
                END AS idv_unexercised_ceiling,
                CASE WHEN mp._matoc_candidate_key IS NOT NULL THEN 'MATOC:' || mp._matoc_candidate_key ELSE NULL END AS shared_matoc_pool_id,
                COALESCE(mp.pool_holder_count, 1) AS matoc_pool_holder_count,
                CASE
                    WHEN mp._matoc_candidate_key IS NOT NULL AND b.idv_ceiling_value IS NOT NULL
                    THEN b.idv_ceiling_value - mp.pool_total_obligated
                    WHEN b.idv_ceiling_value IS NOT NULL
                    THEN b.idv_ceiling_value - b.children_net_obligated - b.idv_direct_obligated
                    ELSE NULL
                END AS matoc_pool_unexercised_ceiling,
                b.outlay_status,
                b.outlay_source
            FROM base_idv b
            LEFT JOIN matoc_pools mp ON b._matoc_candidate_key = mp._matoc_candidate_key
            """,
            idv_family_out,
            order_by="idv_unique_award_id",
        )

        # Check pre-FY2019 UNKNOWN_PRE_FILE_C tagging rate.
        pre2019_stats = conn.execute(
            """
            SELECT
                COUNT(*) AS tot,
                SUM(CASE WHEN outlay_status = 'UNKNOWN_PRE_FILE_C' THEN 1 ELSE 0 END) AS unk
            FROM _award_lifecycle
            WHERE max_fiscal_year < 2019
            """
        ).fetchone()
        pre2019_tot, pre2019_unk = int(pre2019_stats[0] or 0), int(pre2019_stats[1] or 0)
        pre2019_pct = (100.0 * pre2019_unk / pre2019_tot) if pre2019_tot else 100.0

        # 5. Build two-step bridge_doge_to_usaspending (Pass 1: PIID/FAIN regex; Pass 2: cardinality-1 grant heuristic).
        bridge_out = norm_dir / "bridge_doge_to_usaspending.parquet"
        if doge_path.exists():
            esc_doge = str(doge_path).replace("'", "''")
            doge_cols = {
                r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{esc_doge}')").fetchall()
            }
            d_recip = "recipient_or_vendor" if "recipient_or_vendor" in doge_cols else "CAST(NULL AS VARCHAR)"
            d_desc = "description" if "description" in doge_cols else "CAST(NULL AS VARCHAR)"
            d_link = "fpds_link" if "fpds_link" in doge_cols else "CAST(NULL AS VARCHAR)"
            bridge_sql = f"""
                WITH doge_raw AS (
                    SELECT
                        row_number() OVER () AS doge_row_id,
                        kind,
                        agency,
                        award_identifier,
                        fpds_agency_id,
                        fpds_piid,
                        fpds_ref_idv_piid,
                        {d_recip} AS recipient_or_vendor,
                        {d_desc} AS description,
                        {d_link} AS fpds_link,
                        deleted_date,
                        CAST(ROUND(COALESCE(claimed_value, 0.0), 2) AS DECIMAL(18, 2)) AS claimed_value_dec,
                        claimed_value,
                        claimed_savings,
                        CASE
                            WHEN fpds_agency_id = '7200' OR lower(COALESCE(agency, '')) LIKE '%usaid%'
                                 OR lower(COALESCE(agency, '')) LIKE '%international development%' THEN '072'
                            WHEN fpds_agency_id = '1900' OR lower(COALESCE(agency, '')) LIKE '%department of state%'
                                 OR lower(COALESCE(agency, '')) = 'state' THEN '019'
                            WHEN fpds_agency_id = '7700' OR lower(COALESCE(agency, '')) LIKE '%development finance%' THEN '077'
                            ELSE NULL
                        END AS inferred_agency_code,
                        trim(regexp_replace(regexp_replace(
                            replace(upper(COALESCE({d_recip}, '')), '&', ' AND '),
                            '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS doge_recip_norm,
                        COALESCE(
                            NULLIF(upper(regexp_replace(COALESCE(fpds_piid, ''), '[^A-Za-z0-9]', '', 'g')), ''),
                            NULLIF(upper(regexp_replace(COALESCE(award_identifier, ''), '[^A-Za-z0-9]', '', 'g')), ''),
                            NULLIF(upper(regexp_replace(
                                regexp_extract(
                                    COALESCE({d_link}, '') || ' ' || COALESCE({d_desc}, ''),
                                    '(720[0-9A-Za-z]{{8,}}|AID-[0-9A-Za-z-]+|19AQMM[0-9A-Za-z]+|S[A-Z0-9]{{10,}})',
                                    1
                                ), '[^A-Za-z0-9]', '', 'g')), '')
                        ) AS norm_code,
                        upper(regexp_replace(COALESCE(fpds_ref_idv_piid, ''), '[^A-Za-z0-9]', '', 'g')) AS norm_ref_idv
                    FROM read_parquet('{esc_doge}')
                    WHERE kind IN ('contracts', 'grants')
                ),
                doge_norm AS (
                    SELECT * FROM doge_raw WHERE inferred_agency_code IN ('072', '019', '077')
                ),
                all_awards AS (
                    SELECT generated_unique_award_id, award_bucket, award_kind, awarding_agency_code, awarding_sub_agency_code,
                           norm_award_code, norm_parent_piid, recipient_name_norm, net_obligated, max_ceiling_value,
                           cumulative_outlays, outlay_status, period_of_performance_current_end_date
                    FROM read_parquet('{esc_idv}')
                    UNION ALL
                    SELECT generated_unique_award_id, award_bucket, award_kind, awarding_agency_code, awarding_sub_agency_code,
                           norm_award_code, norm_parent_piid, recipient_name_norm, net_obligated, max_ceiling_value,
                           cumulative_outlays, outlay_status, period_of_performance_current_end_date
                    FROM read_parquet('{esc_child}')
                    UNION ALL
                    SELECT generated_unique_award_id, award_bucket, award_kind, awarding_agency_code, awarding_sub_agency_code,
                           norm_award_code, norm_parent_piid, recipient_name_norm, net_obligated, max_ceiling_value,
                           cumulative_outlays, outlay_status, period_of_performance_current_end_date
                    FROM read_parquet('{esc_standalone}')
                ),
                -- Pass 1: exact PIID/FAIN key match
                p1_raw AS (
                    SELECT
                        d.doge_row_id,
                        a.generated_unique_award_id,
                        a.award_bucket,
                        a.net_obligated,
                        a.cumulative_outlays,
                        a.outlay_status,
                        a.period_of_performance_current_end_date
                    FROM doge_norm d
                    JOIN all_awards a
                        ON d.norm_code IS NOT NULL AND d.norm_code <> ''
                       AND d.norm_code = a.norm_award_code
                       AND d.inferred_agency_code = a.awarding_agency_code
                       AND (d.norm_ref_idv = '' OR d.norm_ref_idv = a.norm_parent_piid)
                ),
                p1_counts AS (
                    SELECT doge_row_id, COUNT(*) AS match_count FROM p1_raw GROUP BY doge_row_id
                ),
                -- Pass 2: cardinality-1 heuristic grant match on (agency, recipient_name_norm, exact_value_cents)
                p2_raw AS (
                    SELECT
                        d.doge_row_id,
                        a.generated_unique_award_id,
                        a.award_bucket,
                        a.net_obligated,
                        a.cumulative_outlays,
                        a.outlay_status,
                        a.period_of_performance_current_end_date
                    FROM doge_norm d
                    LEFT JOIN p1_counts p1 ON d.doge_row_id = p1.doge_row_id
                    JOIN all_awards a
                        ON p1.doge_row_id IS NULL
                       AND d.kind = 'grants'
                       AND a.award_kind = 'assistance'
                       AND d.inferred_agency_code = a.awarding_agency_code
                       AND length(d.doge_recip_norm) >= 4
                       AND d.doge_recip_norm = a.recipient_name_norm
                       AND d.claimed_value_dec > CAST(0.00 AS DECIMAL(18, 2))
                       AND (
                           d.claimed_value_dec = a.net_obligated
                           OR (a.max_ceiling_value IS NOT NULL AND d.claimed_value_dec = a.max_ceiling_value)
                       )
                ),
                p2_counts AS (
                    SELECT doge_row_id, COUNT(*) AS match_count FROM p2_raw GROUP BY doge_row_id
                ),
                p1_pick AS (
                    SELECT * FROM p1_raw QUALIFY row_number() OVER (PARTITION BY doge_row_id ORDER BY generated_unique_award_id) = 1
                ),
                p2_pick AS (
                    SELECT * FROM p2_raw QUALIFY row_number() OVER (PARTITION BY doge_row_id ORDER BY generated_unique_award_id) = 1
                )
                SELECT
                    d.doge_row_id,
                    d.kind,
                    d.agency,
                    d.award_identifier,
                    d.fpds_agency_id,
                    d.norm_code,
                    d.norm_ref_idv,
                    d.deleted_date,
                    d.claimed_value,
                    d.claimed_savings,
                    COALESCE(p1c.match_count, p2c.match_count, 0) AS match_count,
                    CASE
                        WHEN p1c.match_count = 1 THEN 'UNIQUE_MATCH'
                        WHEN p1c.match_count > 1 THEN 'AMBIGUOUS_AWARD_KEY'
                        WHEN p2c.match_count = 1 THEN 'UNIQUE_HEURISTIC_GRANT_MATCH'
                        WHEN p2c.match_count > 1 THEN 'AMBIGUOUS_AWARD_KEY'
                        ELSE 'UNMATCHED'
                    END AS join_status,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.generated_unique_award_id
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.generated_unique_award_id
                        ELSE NULL
                    END AS generated_unique_award_id,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.award_bucket
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.award_bucket
                        ELSE NULL
                    END AS award_bucket,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.net_obligated
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.net_obligated
                        ELSE NULL
                    END AS net_obligated,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.cumulative_outlays
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.cumulative_outlays
                        ELSE NULL
                    END AS cumulative_outlays,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.outlay_status
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.outlay_status
                        ELSE NULL
                    END AS outlay_status,
                    CASE
                        WHEN p1c.match_count = 1 THEN p1p.period_of_performance_current_end_date
                        WHEN p1c.match_count IS NULL AND p2c.match_count = 1 THEN p2p.period_of_performance_current_end_date
                        ELSE NULL
                    END AS period_of_performance_current_end_date
                FROM doge_norm d
                LEFT JOIN p1_counts p1c ON d.doge_row_id = p1c.doge_row_id
                LEFT JOIN p1_pick p1p ON d.doge_row_id = p1p.doge_row_id
                LEFT JOIN p2_counts p2c ON d.doge_row_id = p2c.doge_row_id
                LEFT JOIN p2_pick p2p ON d.doge_row_id = p2p.doge_row_id
            """
        else:
            bridge_sql = (
                "SELECT CAST(NULL AS BIGINT) AS doge_row_id, CAST(NULL AS VARCHAR) AS join_status, "
                "CAST(NULL AS VARCHAR) AS award_identifier, CAST(NULL AS VARCHAR) AS agency, "
                "CAST(0 AS BIGINT) AS match_count WHERE FALSE"
            )

        write_sorted_zstd_parquet(conn, bridge_sql, bridge_out, order_by="doge_row_id")
        esc_bridge = str(bridge_out).replace("'", "''")
        b_counts = dict(
            conn.execute(
                f"SELECT join_status, COUNT(*) FROM read_parquet('{esc_bridge}') GROUP BY join_status"
            ).fetchall()
        )
        ambiguous_rows = conn.execute(
            f"""
            SELECT award_identifier, agency, match_count
            FROM read_parquet('{esc_bridge}')
            WHERE join_status = 'AMBIGUOUS_AWARD_KEY'
            """
        ).fetchall()

    if write_postgres and database_url and ambiguous_rows:
        with psycopg.connect(database_url, autocommit=True) as pg:
            with pg.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO entity_id_conflicts (
                        conflict_type, anchor_id_type, anchor_id_value,
                        conflicting_ids, source_tables, notes
                    ) VALUES ('AMBIGUOUS_AWARD_KEY', 'DOGE_AWARD_ID', %s, %s::jsonb, %s, %s)
                    ON CONFLICT (conflict_type, anchor_id_type, anchor_id_value) DO UPDATE SET
                        conflicting_ids = EXCLUDED.conflicting_ids,
                        notes = EXCLUDED.notes
                    """,
                    [
                        (
                            str(awd_id),
                            json.dumps({"agency": ag, "match_count": int(cnt)}),
                            ["doge_receipts", "usaspending_prime"],
                            f"DOGE award identifier matched {cnt} USAspending awards; excluded from summation.",
                        )
                        for awd_id, ag, cnt in ambiguous_rows
                        if awd_id
                    ],
                )

    return AwardNormalizationSummary(
        idv_parent_count=idv_res.row_count,
        child_order_count=child_res.row_count,
        standalone_count=standalone_res.row_count,
        raw_net_obligated=float(raw_net_obligated),
        rollup_net_obligated=float(rollup_net_obligated),
        control_sum_diff_usd=float(abs(raw_net_obligated - rollup_net_obligated)),
        pre_2019_unknown_outlay_pct=round(pre2019_pct, 2),
        doge_unique_matches=int(b_counts.get("UNIQUE_MATCH", 0)) + int(b_counts.get("UNIQUE_HEURISTIC_GRANT_MATCH", 0)),
        doge_ambiguous_matches=int(b_counts.get("AMBIGUOUS_AWARD_KEY", 0)),
        doge_unmatched=int(b_counts.get("UNMATCHED", 0)),
    )
