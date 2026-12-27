"""Live full-archive Phase 3 zero-token detector tournament runner (`usaid-detect`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors import (
    AwardReincarnationDetector,
    CapacityAndNotchBunchingDetector,
    ForProfitRetentionAndInsiderDetector,
    RedactionShareDriftDetector,
    TableCloneAndEntropyDetector,
    TerminationLedgerMismatchDetector,
    VanishingFieldDollarDetector,
)


def run_live_m3_tournament(
    *,
    parquet_root: Path | None = None,
    write_leads: bool = True,
) -> dict[str, Any]:
    """Wire live Parquet views in ephemeral :memory: DuckDB and run d01-d05 + validation gates."""
    p_root = parquet_root or PARQUET_DIR
    norm_dir = p_root / "normalized"
    leads_dir = p_root / "detector_leads"
    if write_leads:
        leads_dir.mkdir(parents=True, exist_ok=True)

    esc_norm = str(norm_dir).replace("'", "''")
    esc_prime = str(p_root / "usaspending_prime" / "**" / "*.parquet").replace("'", "''")
    esc_fac = str(p_root / "fac" / "fac_single_audits.parquet").replace("'", "''")
    esc_990_core = str(p_root / "irs990" / "**" / "irs990_core.parquet").replace("'", "''")
    esc_990_p7 = str(p_root / "irs990" / "**" / "irs990_schedules_part7.parquet").replace("'", "''")
    esc_990_sl = str(p_root / "irs990" / "**" / "irs990_schedules_l.parquet").replace("'", "''")
    esc_990_si = str(p_root / "irs990" / "**" / "irs990_schedules_i.parquet").replace("'", "''")
    esc_990_sr = str(p_root / "irs990" / "**" / "irs990_schedules_r.parquet").replace("'", "''")
    bmf_path = p_root / "irs_eo_bmf.parquet"
    esc_bmf = str(bmf_path).replace("'", "''")

    has_sl = bool(list((p_root / "irs990").rglob("irs990_schedules_l.parquet")))
    has_si = bool(list((p_root / "irs990").rglob("irs990_schedules_i.parquet")))
    has_sr = bool(list((p_root / "irs990").rglob("irs990_schedules_r.parquet")))
    has_p7 = bool(list((p_root / "irs990").rglob("irs990_schedules_part7.parquet")))
    has_bmf = bmf_path.exists()

    reports: dict[str, Any] = {}

    with memory_duckdb() as conn:
        # ---- Shared normalized views ----
        conn.execute(f"CREATE TEMP VIEW v_cw AS SELECT * FROM read_parquet('{esc_norm}/entity_crosswalk.parquet')")
        conn.execute(f"CREATE TEMP VIEW v_bridge_doge AS SELECT * FROM read_parquet('{esc_norm}/bridge_doge_to_usaspending.parquet')")
        conn.execute(f"CREATE TEMP VIEW v_idv_family AS SELECT * FROM read_parquet('{esc_norm}/v_idv_family_rollup.parquet')")
        conn.execute(f"CREATE TEMP VIEW v_def AS SELECT * FROM read_parquet('{esc_norm}/deflators_2026.parquet')")
        conn.execute(
            f"""
            CREATE TEMP VIEW v_prime_txns AS
            SELECT generated_unique_award_id, action_date, federal_action_obligation, base_and_all_options_value,
                   modification_number, action_type_code, parent_award_piid, parent_generated_unique_award_id
            FROM read_parquet('{esc_prime}', union_by_name=true)
            """
        )

        # ---- d01 view: US_501C3 NGO panel stratified by IRS EO BMF NTEE + PSC R&D/commodity exclusion ----
        bmf_cte = (
            f"SELECT ein, ntee_major_group, ntee_code FROM read_parquet('{esc_bmf}')"
            if has_bmf
            else "SELECT CAST(NULL AS VARCHAR) AS ein, 'UNKNOWN' AS ntee_major_group, '' AS ntee_code WHERE FALSE"
        )
        sl_cte = (
            f"""
            SELECT ein, tax_year, MAX(filing_sl_amt) AS sl_amt
            FROM (
                SELECT ein, tax_year, year, COALESCE(object_id, '') AS object_id,
                       SUM(COALESCE(transaction_amount, 0.0)) AS filing_sl_amt
                FROM read_parquet('{esc_990_sl}', union_by_name=true)
                GROUP BY ein, tax_year, year, COALESCE(object_id, '')
            )
            GROUP BY ein, tax_year
            """
            if has_sl
            else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS tax_year, 0.0::DOUBLE AS sl_amt WHERE FALSE"
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d01_ngo_panel AS
            WITH bmf AS ({bmf_cte}),
            fac_fa AS (
                SELECT
                    auditee_ein AS ein,
                    audit_year AS tax_year,
                    SUM(COALESCE(award_amount, 0.0) * COALESCE(d.deflator_to_const_2026, 1.0)) AS fac_fa_const
                FROM read_parquet('{esc_fac}') f
                LEFT JOIN v_def d ON f.audit_year = d.fiscal_year
                WHERE auditee_ein IS NOT NULL
                  AND (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%' OR cfda_number LIKE '77.%')
                GROUP BY auditee_ein, audit_year
            ),
            psc_flags AS (
                SELECT
                    cw.ein,
                    MAX(CASE WHEN upper(COALESCE(p.product_or_service_code, '')) LIKE 'A%'
                              OR upper(COALESCE(p.product_or_service_code, '')) LIKE '89%'
                              OR upper(COALESCE(p.product_or_service_code, '')) LIKE '65%'
                              OR upper(COALESCE(p.product_or_service_code, '')) LIKE 'U0%'
                             THEN 1 ELSE 0 END) = 1 AS is_rd_or_commodity
                FROM read_parquet('{esc_prime}', union_by_name=true) p
                JOIN v_cw cw ON p.recipient_uei = cw.uei
                WHERE cw.ein IS NOT NULL
                GROUP BY cw.ein
            ),
            sl_agg AS ({sl_cte}),
            core_dedup AS (
                SELECT
                    ein,
                    tax_year,
                    MAX(total_revenue) AS total_revenue,
                    MAX(total_expenses_part_ix) AS total_expenses,
                    MAX(COALESCE(sched_f_part1_exp, 0.0)) AS sched_f_part1_exp,
                    MAX(COALESCE(sched_f_part2_grants, 0.0)) AS sched_f_part2_grants,
                    MAX(COALESCE(mgmt_general_expenses, 0.0)) AS mgmt_general_expenses,
                    MAX(COALESCE(other_fees_part_ix_11g, 0.0)) AS other_fees_part_ix_11g
                FROM read_parquet('{esc_990_core}', union_by_name=true)
                WHERE tax_year >= 2009 AND tier2_matched = TRUE
                GROUP BY ein, tax_year
            )
            SELECT
                cw.canonical_entity_id,
                c.ein,
                cw.uei,
                cw.entity_class,
                c.tax_year,
                COALESCE(b.ntee_major_group, 'UNKNOWN') AS ntee_major_group,
                (
                    COALESCE(pf.is_rd_or_commodity, FALSE)
                    OR COALESCE(b.ntee_major_group, '') IN ('B', 'E', 'H', 'U', 'V')
                ) AS is_commodity_or_training,
                c.total_revenue,
                c.total_expenses,
                COALESCE(f.fac_fa_const, 0.0) AS fa_inflow_const_2026,
                c.sched_f_part1_exp,
                c.sched_f_part2_grants,
                c.mgmt_general_expenses,
                c.other_fees_part_ix_11g,
                COALESCE(sl.sl_amt, 0.0) AS sched_l_related_party
            FROM core_dedup c
            JOIN v_cw cw ON c.ein = cw.ein
            LEFT JOIN bmf b ON c.ein = b.ein
            LEFT JOIN fac_fa f ON c.ein = f.ein AND c.tax_year = f.tax_year
            LEFT JOIN psc_flags pf ON c.ein = pf.ein
            LEFT JOIN sl_agg sl ON c.ein = sl.ein AND c.tax_year = sl.tax_year
            WHERE cw.entity_class = 'US_501C3'
            """
        )
        # ---- d01_v4 longitudinal two-arm capture-curve view (2009-2025 XML era, deduplicated Schedule I per object_id) ----
        si_cte = (
            f"""
            SELECT ein, tax_year, MAX(filing_sched_i_cash) AS sched_i_cash
            FROM (
                SELECT ein, tax_year, year, COALESCE(object_id, '') AS object_id,
                       SUM(COALESCE(cash_grant_amt, 0.0)) AS filing_sched_i_cash
                FROM read_parquet('{esc_990_si}', union_by_name=true)
                WHERE tax_year >= 2009
                GROUP BY ein, tax_year, year, COALESCE(object_id, '')
            )
            GROUP BY ein, tax_year
            """
            if has_si
            else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS tax_year, 0.0::DOUBLE AS sched_i_cash WHERE FALSE"
        )
        asu_ov_path = norm_dir / "asu_2016_14_adoption_overrides.parquet"
        asu_ov_cte = (
            f"SELECT ein, first_two_class_tax_year FROM read_parquet('{str(asu_ov_path).replace(chr(39), chr(39)*2)}')"
            if asu_ov_path.exists()
            else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS first_two_class_tax_year WHERE FALSE"
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d01_longitudinal_panel AS
            WITH asu_ov AS ({asu_ov_cte}),
            fa AS (
                SELECT
                    cw.ein,
                    MAX(cw.canonical_entity_id) AS canonical_entity_id,
                    MAX(cw.uei) AS uei,
                    SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) AS career_fa_const_2026,
                    SUM(CASE
                        WHEN a.net_obligated_const_2026 <= 0 THEN 0.0
                        WHEN TRIM(COALESCE(a.cfda_number, '')) IN ('19.510', '19.009', '19.400', '19.401') THEN 0.0
                        WHEN regexp_matches(upper(trim(COALESCE(a.pop_country_code, ''))), '^[A-Z]{{3}}$')
                         AND upper(trim(COALESCE(a.pop_country_code, ''))) <> 'USA'
                        THEN CAST(a.net_obligated_const_2026 AS DOUBLE)
                        ELSE 0.0
                    END) / NULLIF(SUM(CASE
                        WHEN a.net_obligated_const_2026 <= 0 THEN 0.0
                        WHEN TRIM(COALESCE(a.cfda_number, '')) IN ('19.510', '19.009', '19.400', '19.401')
                          OR regexp_matches(upper(trim(COALESCE(a.pop_country_code, ''))), '^(USA|[A-Z]{{2}}(-[0-9]{{2}})?|[A-Z]{{3}})$')
                        THEN CAST(a.net_obligated_const_2026 AS DOUBLE)
                        ELSE 0.0
                    END), 0.0) AS overseas_award_share,
                    SUM(CASE
                        WHEN a.net_obligated_const_2026 > 0
                         AND TRIM(COALESCE(a.cfda_number, '')) IN ('19.510', '19.009', '19.400', '19.401')
                        THEN CAST(a.net_obligated_const_2026 AS DOUBLE) ELSE 0.0
                    END) / NULLIF(SUM(CASE WHEN a.net_obligated_const_2026 > 0 THEN CAST(a.net_obligated_const_2026 AS DOUBLE) ELSE 0.0 END), 0.0)
                        AS tier1_domestic_cfda_share
                FROM (
                    SELECT recipient_uei, awarding_agency_code, cfda_number, pop_country_code, net_obligated_const_2026
                    FROM read_parquet('{esc_norm}/awards_standalone.parquet')
                    UNION ALL
                    SELECT recipient_uei, awarding_agency_code, cfda_number, pop_country_code, net_obligated_const_2026
                    FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                ) a
                JOIN v_cw cw ON a.recipient_uei = cw.uei
                WHERE a.awarding_agency_code IN ('072', '019', '077')
                  AND cw.entity_class = 'US_501C3'
                  AND cw.ein IS NOT NULL
                GROUP BY cw.ein
                HAVING SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) >= 10000000.0
            ),
            sched_i AS ({si_cte}),
            bmf AS ({bmf_cte}),
            core AS (
                SELECT
                    c.ein,
                    c.tax_year,
                    MAX(c.tax_period_end) AS tax_period_end,
                    MAX(c.total_expenses_part_ix) AS exp,
                    MAX(COALESCE(c.mgmt_general_expenses, 0.0)) AS mgmt_only,
                    MAX(COALESCE(c.other_fees_part_ix_11g, 0.0)) AS f11g,
                    GREATEST(MAX(COALESCE(c.sched_f_part1_exp, 0.0)), MAX(COALESCE(c.sched_f_part2_grants, 0.0))) AS sf_max
                FROM read_parquet('{esc_990_core}', union_by_name=true) c
                SEMI JOIN fa ON c.ein = fa.ein
                WHERE c.tax_year BETWEEN 2009 AND 2025
                  AND c.total_expenses_part_ix > 500000.0
                GROUP BY c.ein, c.tax_year
            )
            SELECT
                fa.canonical_entity_id,
                core.ein,
                fa.uei,
                COALESCE(b.ntee_major_group, 'UNKNOWN') AS ntee_major_group,
                core.tax_year,
                core.tax_period_end,
                CASE
                    WHEN ao.first_two_class_tax_year IS NOT NULL THEN
                        CASE WHEN core.tax_year >= ao.first_two_class_tax_year THEN 1 ELSE 0 END
                    WHEN TRY_CAST(core.tax_period_end AS DATE) >= DATE '2018-12-15' THEN 1
                    ELSE 0
                END AS asu_2016_14_active,
                fa.career_fa_const_2026,
                fa.overseas_award_share AS overseas_award_share,
                COALESCE(fa.tier1_domestic_cfda_share, 0.0) AS tier1_domestic_cfda_share,
                COALESCE(si.sched_i_cash, 0.0) AS sched_i_cash,
                core.mgmt_only / GREATEST(core.exp - COALESCE(si.sched_i_cash, 0.0), core.exp * 0.1) AS adj_overhead_ratio,
                core.f11g / GREATEST(core.exp - COALESCE(si.sched_i_cash, 0.0), core.exp * 0.1) AS line_11g_ratio,
                core.sf_max / GREATEST(core.exp - COALESCE(si.sched_i_cash, 0.0), core.exp * 0.1) AS sched_f_ratio
            FROM core
            JOIN fa ON core.ein = fa.ein
            LEFT JOIN bmf b ON core.ein = b.ein
            LEFT JOIN sched_i si ON core.ein = si.ein AND core.tax_year = si.tax_year
            LEFT JOIN asu_ov ao ON core.ein = ao.ein
            ORDER BY core.ein, core.tax_year
            """
        )

        # ---- d03 views: Terminated/de-obligated FY2025 USAID vs. New FY2025-2026 State/DFC with officers + parent UEI ----
        p7_off_cte = (
            f"""
            SELECT cw.uei, string_agg(DISTINCT p.person_name_norm, '|') AS p7_officers
            FROM read_parquet('{esc_990_p7}', union_by_name=true) p
            JOIN v_cw cw ON p.ein = cw.ein
            WHERE cw.uei IS NOT NULL AND p.tax_year >= 2022 AND p.person_name_norm IS NOT NULL
            GROUP BY cw.uei
            """
            if has_p7
            else "SELECT CAST(NULL AS VARCHAR) AS uei, '' AS p7_officers WHERE FALSE"
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d03_terminated_usaid AS
            WITH term_ids AS (
                SELECT DISTINCT generated_unique_award_id
                FROM v_bridge_doge
                WHERE join_status IN ('UNIQUE_MATCH', 'UNIQUE_HEURISTIC_GRANT_MATCH')
                  AND (lower(COALESCE(agency, '')) LIKE '%usaid%' OR fpds_agency_id = '7200')
                UNION
                SELECT DISTINCT generated_unique_award_id
                FROM read_parquet('{esc_prime}', union_by_name=true)
                WHERE awarding_agency_code = '072'
                  AND fiscal_year >= 2025
                  AND upper(COALESCE(action_type_code, '')) IN ('E', 'F', 'K', 'N', 'X')
                UNION
                SELECT generated_unique_award_id
                FROM read_parquet('{esc_prime}', union_by_name=true)
                WHERE awarding_agency_code = '072'
                  AND action_date >= '2025-01-20'
                GROUP BY generated_unique_award_id
                HAVING SUM(COALESCE(federal_action_obligation, 0.0)) < -100000.0
            ),
            p7_off AS ({p7_off_cte}),
            all_awd AS (
                SELECT * FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                UNION ALL
                SELECT * FROM read_parquet('{esc_norm}/awards_standalone.parquet')
            )
            SELECT
                a.generated_unique_award_id,
                a.recipient_uei,
                COALESCE(a.recipient_parent_uei, '') AS recipient_parent_uei,
                a.recipient_name_norm,
                a.pop_country_code,
                COALESCE(a.product_or_service_code, '') AS product_or_service_code,
                a.cfda_number,
                CAST(a.net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
                a.award_description,
                concat_ws('|', NULLIF(COALESCE(a.officers_csv, ''), ''), NULLIF(COALESCE(po.p7_officers, ''), '')) AS officers_csv
            FROM all_awd a
            SEMI JOIN term_ids t ON a.generated_unique_award_id = t.generated_unique_award_id
            LEFT JOIN p7_off po ON a.recipient_uei = po.uei
            WHERE a.awarding_agency_code = '072'
            """
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d03_new_state_dfc AS
            WITH p7_off AS ({p7_off_cte}),
            all_awd AS (
                SELECT * FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                UNION ALL
                SELECT * FROM read_parquet('{esc_norm}/awards_standalone.parquet')
            )
            SELECT
                a.generated_unique_award_id,
                a.awarding_agency_code,
                a.recipient_uei,
                COALESCE(a.recipient_parent_uei, '') AS recipient_parent_uei,
                a.recipient_name_norm,
                a.pop_country_code,
                COALESCE(a.product_or_service_code, '') AS product_or_service_code,
                a.cfda_number,
                CAST(a.net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
                a.award_description,
                concat_ws('|', NULLIF(COALESCE(a.officers_csv, ''), ''), NULLIF(COALESCE(po.p7_officers, ''), '')) AS officers_csv
            FROM all_awd a
            LEFT JOIN p7_off po ON a.recipient_uei = po.uei
            WHERE a.awarding_agency_code IN ('019', '077')
              AND a.first_action_date >= '2025-01-20'
              AND CAST(a.net_obligated AS DOUBLE) > 100000.0
            """
        )

        # ---- d04 views: Annualized assistance outlays / 3-yr rolling avg obligations (<=2024), FAC filers, scoped 1e, Part VII, Sched R ----
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d04_federal_outlays AS
            WITH award_outlays AS (
                SELECT
                    recipient_uei AS uei,
                    max_fiscal_year AS fiscal_year,
                    -- Annualize multi-year cumulative outlays across active award span (prevents dumping 5yr lifetime outlays into final FY!)
                    SUM(
                        CAST(cumulative_outlays AS DOUBLE) /
                        GREATEST(1.0, CAST(COALESCE(max_fiscal_year, 2024) - COALESCE(min_fiscal_year, max_fiscal_year, 2024) + 1 AS DOUBLE))
                    ) AS reported_outlays
                FROM (
                    SELECT generated_unique_award_id, recipient_uei, min_fiscal_year, max_fiscal_year, cumulative_outlays, outlay_status
                    FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei, min_fiscal_year, max_fiscal_year, cumulative_outlays, outlay_status
                    FROM read_parquet('{esc_norm}/awards_standalone.parquet')
                )
                WHERE outlay_status = 'REPORTED_NONZERO'
                  AND generated_unique_award_id LIKE 'ASST_%'
                  AND max_fiscal_year BETWEEN 2019 AND 2024
                  AND recipient_uei IS NOT NULL
                GROUP BY recipient_uei, max_fiscal_year
            ),
            annual_ob AS (
                SELECT
                    recipient_uei AS uei,
                    fiscal_year,
                    SUM(COALESCE(federal_action_obligation, 0.0)) AS yr_ob
                FROM read_parquet('{esc_prime}', union_by_name=true)
                WHERE fiscal_year BETWEEN 2017 AND 2024
                  AND generated_unique_award_id LIKE 'ASST_%'
                  AND recipient_uei IS NOT NULL
                GROUP BY recipient_uei, fiscal_year
            ),
            rolling_ob AS (
                SELECT
                    uei,
                    fiscal_year,
                    AVG(yr_ob) OVER (
                        PARTITION BY uei
                        ORDER BY fiscal_year
                        RANGE BETWEEN 2 PRECEDING AND CURRENT ROW
                    ) AS rolling_3yr_avg_ob
                FROM annual_ob
            )
            SELECT
                cw.canonical_entity_id,
                cw.ein,
                r.uei,
                cw.entity_class,
                r.fiscal_year,
                COALESCE(o.reported_outlays, r.rolling_3yr_avg_ob) AS federal_outlays,
                CASE WHEN o.reported_outlays IS NOT NULL THEN 'REPORTED_NONZERO_OUTLAY' ELSE 'ROLLING_3YR_AVG_OBLIGATION' END AS outlay_basis
            FROM rolling_ob r
            JOIN v_cw cw ON r.uei = cw.uei
            LEFT JOIN award_outlays o ON r.uei = o.uei AND r.fiscal_year = o.fiscal_year
            WHERE r.fiscal_year BETWEEN 2019 AND 2024
              AND COALESCE(o.reported_outlays, r.rolling_3yr_avg_ob) > 0
            """
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d04_fac_filers AS
            SELECT DISTINCT auditee_ein, audit_year
            FROM read_parquet('{esc_fac}')
            WHERE auditee_ein IS NOT NULL AND audit_year IS NOT NULL
            """
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d04_expenditures AS
            SELECT
                tax_year AS audit_year,
                govt_grants_part_viii_1e AS total_expended
            FROM read_parquet('{esc_990_core}', union_by_name=true)
            WHERE tier2_matched = TRUE
              AND govt_grants_part_viii_1e > 0
              AND tax_year BETWEEN 2009 AND 2024
            """
        )
        if has_p7:
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d04_part7_officers AS
                SELECT
                    p.ein,
                    p.tax_year,
                    p.person_name_norm,
                    p.title,
                    p.avg_hours_per_week,
                    p.reportable_comp_org,
                    c.zip5,
                    c.state
                FROM read_parquet('{esc_990_p7}', union_by_name=true) p
                LEFT JOIN (
                    SELECT DISTINCT ein, tax_year, zip5, state
                    FROM read_parquet('{esc_990_core}', union_by_name=true)
                    WHERE tier2_matched = TRUE
                ) c ON p.ein = c.ein AND p.tax_year = c.tax_year
                WHERE p.tax_year >= 2022
                """
            )
        if has_sr:
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d04_schedule_r_edges AS
                SELECT DISTINCT ein, related_ein
                FROM read_parquet('{esc_990_sr}', union_by_name=true)
                WHERE ein IS NOT NULL AND related_ein IS NOT NULL
                """
            )

        # ---- d05 view: Full deterministic Tier-2 cohort (NO LIMIT; explicit ORDER BY!) + O(1) Schedule R / Group Exemption exclusions ----
        if has_sr:
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d05_related_ein_pairs AS
                SELECT DISTINCT ein AS ein_a, related_ein AS ein_b
                FROM read_parquet('{esc_990_sr}', union_by_name=true)
                WHERE ein IS NOT NULL AND related_ein IS NOT NULL AND ein <> related_ein
                """
            )
        if has_bmf:
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d05_ein_group_exemption AS
                SELECT DISTINCT b.ein, b.group_exemption_num
                FROM read_parquet('{esc_bmf}') b
                SEMI JOIN (
                    SELECT DISTINCT ein
                    FROM read_parquet('{esc_990_core}', union_by_name=true)
                    WHERE tier2_matched = TRUE
                ) t2 ON b.ein = t2.ein
                WHERE b.group_exemption_num IS NOT NULL
                  AND b.group_exemption_num NOT IN ('', '0000')
                """
            )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d05_numeric_filings AS
            SELECT
                ein,
                tax_year,
                object_id,
                [
                    COALESCE(total_revenue, 0.0),
                    COALESCE(govt_grants_part_viii_1e, 0.0),
                    COALESCE(total_expenses_part_ix, 0.0),
                    COALESCE(program_expenses, 0.0),
                    COALESCE(mgmt_general_expenses, 0.0),
                    COALESCE(fundraising_expenses, 0.0),
                    COALESCE(other_fees_part_ix_11g, 0.0),
                    COALESCE(sched_f_part1_exp, 0.0),
                    COALESCE(sched_f_part2_grants, 0.0)
                ] AS vals
            FROM read_parquet('{esc_990_core}', union_by_name=true)
            WHERE tier2_matched = TRUE
              AND tax_year BETWEEN 2009 AND 2026
            ORDER BY ein, tax_period_end, object_id
            """
        )

        # ---- d08 view: Within-cell (awarding_office, pop_country_code) REDACTED_AGGREGATE_BUCKET obligation drift ----
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d08_redaction_panel AS
            SELECT
                COALESCE(NULLIF(trim(p.awarding_office_code), ''), p.awarding_agency_code) AS awarding_office_code,
                MAX(COALESCE(p.awarding_office_name, p.awarding_agency_code)) AS awarding_office_name,
                COALESCE(NULLIF(upper(trim(p.pop_country_code)), ''), 'UNK') AS pop_country_code,
                p.fiscal_year,
                SUM(GREATEST(COALESCE(p.federal_action_obligation, 0.0), 0.0) * COALESCE(d.deflator_to_const_2026, 1.0))
                    AS total_obligated_const_2026,
                SUM(CASE
                    WHEN p.recipient_uei IN ('LN9PU5M2YZN5', 'KA5HQCLKUVW1')
                      OR cw.entity_class = 'REDACTED_AGGREGATE_BUCKET'
                      OR regexp_matches(
                            upper(COALESCE(p.recipient_name_norm, '')),
                            '^(MISCELLANEOUS FOREIGN|DOMESTIC AWARDEES UNDISCLOSED|MULTIPLE RECIPIENTS|REDACTED|PII\\b|FOREIGN AWARDEES \\(UNDISCLOSED\\))'
                         )
                    THEN GREATEST(COALESCE(p.federal_action_obligation, 0.0), 0.0) * COALESCE(d.deflator_to_const_2026, 1.0)
                    ELSE 0.0
                END) AS redacted_obligated_const_2026
            FROM read_parquet('{esc_prime}', union_by_name=true) p
            LEFT JOIN v_def d ON p.fiscal_year = d.fiscal_year
            LEFT JOIN v_cw cw ON p.recipient_uei = cw.uei
            WHERE p.awarding_agency_code IN ('072', '019', '077')
              AND p.fiscal_year BETWEEN 2005 AND 2026
            GROUP BY 1, 3, 4
            HAVING SUM(GREATEST(COALESCE(p.federal_action_obligation, 0.0), 0.0)) > 0
            """
        )

        # ---- d09 views: Beltway FOR_PROFIT prime retention/ESOP drift (d09a) & pre-termination Form 4 cluster (d09b) ----
        dol_erisa_p = p_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
        sec_fin_p = p_root / "sec_edgar" / "sec_prime_financials.parquet"
        sec_ex21_p = p_root / "sec_edgar" / "sec_exhibit21_subsidiaries.parquet"
        sec_f4_p = p_root / "sec_edgar" / "sec_form4_insider_trades.parquet"
        sec_ent_p = p_root / "sec_edgar" / "sec_prime_entities.parquet"
        unif_sub_p = norm_dir / "unified_subawards.parquet"

        if dol_erisa_p.exists() or sec_fin_p.exists():
            esc_dol = str(dol_erisa_p).replace("'", "''")
            esc_sfin = str(sec_fin_p).replace("'", "''")
            esc_sub = str(unif_sub_p).replace("'", "''")
            dol_cte = (
                f"""
                SELECT
                    spons_dfe_ein AS ein,
                    plan_year AS fiscal_year,
                    MAX(sponsor_name_norm) AS sponsor_name_norm,
                    MAX(CASE WHEN has_party_in_interest_violation OR has_defaulted_loan THEN 1 ELSE 0 END) = 1 AS esop_compliance_flag,
                    MAX(esop_emplr_sec_eoy_usd) AS esop_emplr_sec_eoy_usd
                FROM read_parquet('{esc_dol}')
                GROUP BY 1, 2
                """
                if dol_erisa_p.exists()
                else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS fiscal_year, '' AS sponsor_name_norm, FALSE AS esop_compliance_flag, CAST(NULL AS DOUBLE) AS esop_emplr_sec_eoy_usd WHERE FALSE"
            )
            sfin_cte = (
                f"""
                SELECT
                    ein,
                    fiscal_year,
                    CASE WHEN gross_revenue_usd > 0 AND sga_expense_usd IS NOT NULL THEN sga_expense_usd / gross_revenue_usd ELSE NULL END AS sga_ratio
                FROM read_parquet('{esc_sfin}')
                WHERE ein IS NOT NULL
                """
                if sec_fin_p.exists()
                else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS fiscal_year, CAST(NULL AS DOUBLE) AS sga_ratio WHERE FALSE"
            )
            sub_cte = (
                f"""
                SELECT prime_award_unique_key, CAST(fiscal_year AS INTEGER) AS fiscal_year,
                       SUM(CAST(COALESCE(subaward_amount_nominal, 0.0) AS DOUBLE)) AS sub_usd
                FROM read_parquet('{esc_sub}')
                WHERE prime_award_unique_key IS NOT NULL AND fiscal_year IS NOT NULL
                GROUP BY 1, 2
                """
                if unif_sub_p.exists()
                else "SELECT CAST(NULL AS VARCHAR) AS prime_award_unique_key, CAST(NULL AS INTEGER) AS fiscal_year, 0.0 AS sub_usd WHERE FALSE"
            )
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d09a_forprofit_panel AS
                WITH all_a AS (
                    SELECT generated_unique_award_id, recipient_uei, recipient_parent_uei, max_fiscal_year AS fiscal_year,
                           CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                           CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_outlay
                    FROM read_parquet('{esc_norm}/awards_standalone.parquet')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei, recipient_parent_uei, max_fiscal_year AS fiscal_year,
                           CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                           CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_outlay
                    FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                ),
                sub_by_awd AS ({sub_cte}),
                fp_yr AS (
                    SELECT
                        COALESCE(NULLIF(trim(a.recipient_parent_uei), ''), cw.ein, cw.uei) AS entity_key,
                        MAX(cw.canonical_entity_id) AS canonical_entity_id,
                        MAX(cw.ein) AS ein,
                        MAX(cw.uei) AS uei,
                        MAX(cw.canonical_name_norm) AS entity_name_norm,
                        CAST(a.fiscal_year AS INTEGER) AS fiscal_year,
                        SUM(a.oblig_2026) AS yr_oblig_2026,
                        SUM(a.eff_outlay) AS effective_outlay_usd,
                        SUM(COALESCE(s.sub_usd, 0.0)) AS subawards_issued_usd
                    FROM all_a a
                    JOIN v_cw cw ON a.recipient_uei = cw.uei
                    LEFT JOIN sub_by_awd s ON a.generated_unique_award_id = s.prime_award_unique_key AND a.fiscal_year = s.fiscal_year
                    WHERE cw.entity_class = 'FOR_PROFIT'
                      AND a.fiscal_year BETWEEN 2012 AND 2026
                    GROUP BY 1, 6
                ),
                fp_career AS (
                    SELECT entity_key, SUM(yr_oblig_2026) AS career_inflow_usd
                    FROM fp_yr
                    GROUP BY 1
                ),
                dol_yr AS ({dol_cte}),
                sec_yr AS ({sfin_cte})
                SELECT
                    f.entity_key,
                    f.canonical_entity_id,
                    f.ein,
                    f.uei,
                    f.entity_name_norm,
                    f.fiscal_year,
                    c.career_inflow_usd,
                    f.effective_outlay_usd,
                    f.subawards_issued_usd,
                    s.sga_ratio,
                    COALESCE(d.esop_compliance_flag, FALSE) AS esop_compliance_flag,
                    d.esop_emplr_sec_eoy_usd
                FROM fp_yr f
                JOIN fp_career c ON f.entity_key = c.entity_key
                LEFT JOIN dol_yr d ON f.ein = d.ein AND f.fiscal_year = d.fiscal_year
                LEFT JOIN sec_yr s ON f.ein = s.ein AND f.fiscal_year = s.fiscal_year
                """
            )

        if sec_f4_p.exists() and sec_ent_p.exists():
            esc_f4 = str(sec_f4_p).replace("'", "''")
            esc_sent = str(sec_ent_p).replace("'", "''")
            esc_ex21 = str(sec_ex21_p).replace("'", "''")
            ex21_union = (
                f"""
                UNION
                SELECT parent_cik AS cik, parent_ticker AS ticker, parent_ein AS ein, subsidiary_name_norm AS match_name
                FROM read_parquet('{esc_ex21}')
                WHERE length(COALESCE(subsidiary_name_norm, '')) >= 5
                """
                if sec_ex21_p.exists()
                else ""
            )
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d09b_form4_sales AS
                SELECT * FROM read_parquet('{esc_f4}')
                WHERE transaction_code = 'S' AND is_open_market_sale = TRUE
                """
            )
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d09b_termination_events AS
                WITH sec_names AS (
                    SELECT cik, ticker, ein, entity_name_norm AS match_name
                    FROM read_parquet('{esc_sent}')
                    {ex21_union}
                ),
                usasp_deob AS (
                    SELECT
                        sn.cik,
                        sn.ticker,
                        sn.ein,
                        p.action_date AS event_date,
                        p.federal_action_obligation AS event_amount_usd,
                        'USASPENDING_DEOB_OR_TERM' AS event_source,
                        p.generated_unique_award_id AS award_id
                    FROM read_parquet('{esc_prime}', union_by_name=true) p
                    JOIN sec_names sn ON p.recipient_name_norm = sn.match_name
                    WHERE p.action_date >= '2021-01-01'
                      AND (
                          p.federal_action_obligation <= -5000000.0
                          OR (upper(COALESCE(p.action_type_code, '')) IN ('E', 'F', 'K', 'X') AND ABS(COALESCE(p.federal_action_obligation, 0.0)) >= 5000000.0)
                      )
                ),
                doge_term AS (
                    SELECT
                        sn.cik,
                        sn.ticker,
                        sn.ein,
                        COALESCE(NULLIF(substr(CAST(b.deleted_date AS VARCHAR), 1, 10), ''), '2025-02-15') AS event_date,
                        CAST(COALESCE(b.claimed_savings, 0.0) AS DOUBLE) AS event_amount_usd,
                        'DOGE_RECEIPT_TERMINATION' AS event_source,
                        COALESCE(b.generated_unique_award_id, b.award_identifier) AS award_id
                    FROM v_bridge_doge b
                    JOIN (
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{esc_norm}/awards_standalone.parquet')
                        UNION ALL
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                        UNION ALL
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{esc_norm}/awards_idv_parents.parquet')
                    ) a ON b.generated_unique_award_id = a.generated_unique_award_id
                    JOIN sec_names sn ON a.recipient_name_norm = sn.match_name
                    WHERE b.join_status IN ('UNIQUE_MATCH', 'UNIQUE_HEURISTIC_GRANT_MATCH')
                      AND COALESCE(b.claimed_savings, 0.0) >= 5000000.0
                )
                combined_events AS (
                    SELECT * FROM usasp_deob
                    UNION ALL
                    SELECT * FROM doge_term
                )
                SELECT
                    cik,
                    MAX(ticker) AS ticker,
                    MAX(ein) AS ein,
                    MIN(event_date) AS event_date,
                    MAX(ABS(event_amount_usd)) AS event_amount_usd,
                    string_agg(DISTINCT event_source, '+') AS event_source,
                    award_id
                FROM combined_events
                GROUP BY cik, award_id
                """
            )

        detectors = [
            VanishingFieldDollarDetector(n_permutations=200),
            TerminationLedgerMismatchDetector(),
            AwardReincarnationDetector(n_permutations=200),
            CapacityAndNotchBunchingDetector(),
            TableCloneAndEntropyDetector(n_permutations=50),
            RedactionShareDriftDetector(n_permutations=200),
            ForProfitRetentionAndInsiderDetector(n_permutations=200),
        ]
        for det in detectors:
            leads = det.run(conn)
            rep = det.validate(conn)
            if write_leads and rep.passed:
                write_arrow_sorted_zstd_parquet(
                    leads,
                    dest_path=leads_dir / f"{det.detector_id}_leads.parquet",
                    order_by="score DESC",
                )
            elif write_leads:
                # Fail-closed: remove stale unvalidated lead parquet if detector did not pass gate.
                stale = leads_dir / f"{det.detector_id}_leads.parquet"
                if stale.exists():
                    stale.unlink()
            reports[det.detector_id] = {
                "lead_count": leads.num_rows,
                "gate_promoted": rep.passed,
                "validation": rep.model_dump(),
            }

    if write_leads:
        summary_payload = {
            "detectors": [
                {
                    "detector_id": det_id,
                    "passed": bool(entry["gate_promoted"]),
                    "lead_count": int(entry["lead_count"]),
                    "validation": entry["validation"],
                }
                for det_id, entry in reports.items()
            ]
        }
        (leads_dir / "validation_summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )

    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-detect", description="Run live Phase 3 detector tournament")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    out = run_live_m3_tournament(write_leads=not args.no_write)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
