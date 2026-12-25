"""Phase 2.4: True cross-ledger macro reconciliation summary (ForeignAssistance vs USAspending vs FAC vs 990 Sched F vs DOGE)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet


@dataclass(frozen=True)
class CrossLedgerReconciliationSummary:
    """Macro cross-ledger totals and multi-decade inter-system divergence metrics (2001-2026)."""

    years_covered: int
    fa_usaid_obligations_usd: float
    fa_usaid_disbursements_usd: float
    usaspending_usaid_obligations_usd: float
    usaspending_usaid_reported_outlays_usd: float
    fac_usaid_98_expended_usd: float
    irs990_sched_f_foreign_spend_usd: float
    doge_usaid_state_claimed_savings_usd: float
    fa_vs_usasp_obligations_gap_usd: float
    fa_disb_vs_usasp_outlays_gap_usd: float
    usasp_vs_fac_98_gap_usd: float
    recent_years_snapshot: list[dict[str, Any]]


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def build_cross_ledger_reconciliation_summary(
    *,
    parquet_root: Path | None = None,
    out_dir: Path | None = None,
) -> CrossLedgerReconciliationSummary:
    """Compare independent federal & nonprofit ledgers by fiscal year (2001-2026) and persist ZSTD Parquet."""
    p_root = parquet_root or PARQUET_DIR
    norm_dir = out_dir or (p_root / "normalized")
    norm_dir.mkdir(parents=True, exist_ok=True)

    fa_path = p_root / "foreign_assistance.parquet"
    prime_glob = p_root / "usaspending_prime" / "**" / "*.parquet"
    fac_path = p_root / "fac" / "fac_single_audits.parquet"
    sf_files = list((p_root / "irs990").glob("year=*/irs990_schedules_f.parquet")) if (p_root / "irs990").exists() else []
    doge_path = p_root / "doge_receipts.parquet"

    with memory_duckdb() as conn:
        fa_cte = (
            f"""
            fa_by_fy AS (
                SELECT
                    fiscal_year,
                    SUM(CASE WHEN transaction_type_name = 'Obligations' THEN CAST(ROUND(COALESCE(current_dollar_amount, 0.0), 2) AS DECIMAL(18, 2)) ELSE CAST(0.00 AS DECIMAL(18, 2)) END) AS fa_usaid_obligations_usd,
                    SUM(CASE WHEN transaction_type_name = 'Disbursements' THEN CAST(ROUND(COALESCE(current_dollar_amount, 0.0), 2) AS DECIMAL(18, 2)) ELSE CAST(0.00 AS DECIMAL(18, 2)) END) AS fa_usaid_disbursements_usd,
                    SUM(CASE WHEN transaction_type_name = 'Disbursements' THEN CAST(ROUND(COALESCE(constant_dollar_amount, 0.0), 2) AS DECIMAL(18, 2)) ELSE CAST(0.00 AS DECIMAL(18, 2)) END) AS fa_usaid_disbursements_const_usd
                FROM read_parquet('{_esc(fa_path)}')
                WHERE fiscal_year BETWEEN 2001 AND 2026
                  AND (upper(COALESCE(managing_agency_acronym, '')) = 'USAID'
                       OR upper(COALESCE(funding_agency_acronym, '')) = 'USAID')
                GROUP BY fiscal_year
            )
            """
            if fa_path.exists()
            else """
            fa_by_fy AS (
                SELECT CAST(NULL AS INTEGER) AS fiscal_year,
                       CAST(0.00 AS DECIMAL(18, 2)) AS fa_usaid_obligations_usd,
                       CAST(0.00 AS DECIMAL(18, 2)) AS fa_usaid_disbursements_usd,
                       CAST(0.00 AS DECIMAL(18, 2)) AS fa_usaid_disbursements_const_usd
                WHERE FALSE
            )
            """
        )

        # USAspending annual obligations (from transactions) + cumulative award outlays attributed to award's latest FY (no double count).
        usasp_cte = f"""
            usasp_oblig_by_fy AS (
                SELECT
                    fiscal_year,
                    SUM(CAST(ROUND(COALESCE(federal_action_obligation, 0.0), 2) AS DECIMAL(18, 2))) AS usasp_usaid_obligations_usd
                FROM read_parquet('{_esc(prime_glob)}', union_by_name=true)
                WHERE fiscal_year BETWEEN 2001 AND 2026
                  AND (awarding_agency_code = '072' OR funding_agency_code = '072')
                GROUP BY fiscal_year
            ),
            usasp_outlay_dedup AS (
                SELECT
                    generated_unique_award_id,
                    MAX(fiscal_year) AS latest_fy,
                    MAX(CAST(ROUND(COALESCE(total_outlayed_amount, 0.0), 2) AS DECIMAL(18, 2))) AS award_outlay_usd
                FROM read_parquet('{_esc(prime_glob)}', union_by_name=true)
                WHERE awarding_agency_code = '072' OR funding_agency_code = '072'
                GROUP BY generated_unique_award_id
            ),
            usasp_outlay_by_fy AS (
                SELECT
                    latest_fy AS fiscal_year,
                    SUM(award_outlay_usd) AS usasp_usaid_reported_outlays_usd
                FROM usasp_outlay_dedup
                WHERE latest_fy BETWEEN 2001 AND 2026
                GROUP BY latest_fy
            )
        """

        fac_cte = (
            f"""
            fac_by_fy AS (
                SELECT
                    audit_year AS fiscal_year,
                    SUM(CAST(ROUND(COALESCE(award_amount, 0.0), 2) AS DECIMAL(18, 2))) AS fac_usaid_98_expended_usd
                FROM read_parquet('{_esc(fac_path)}')
                WHERE audit_year BETWEEN 2001 AND 2026
                  AND cfda_number LIKE '98.%'
                GROUP BY audit_year
            )
            """
            if fac_path.exists()
            else """
            fac_by_fy AS (
                SELECT CAST(NULL AS INTEGER) AS fiscal_year,
                       CAST(0.00 AS DECIMAL(18, 2)) AS fac_usaid_98_expended_usd
                WHERE FALSE
            )
            """
        )

        if sf_files:
            sf_glob = _esc(p_root / "irs990" / "year=*" / "irs990_schedules_f.parquet")
            sf_cte = f"""
            sf_by_fy AS (
                SELECT
                    tax_year AS fiscal_year,
                    SUM(CAST(ROUND(COALESCE(amount_usd, 0.0), 2) AS DECIMAL(18, 2))) AS irs990_sched_f_foreign_spend_usd
                FROM read_parquet('{sf_glob}', union_by_name=true)
                WHERE tax_year BETWEEN 2001 AND 2026
                  AND amount_usd > 0
                GROUP BY tax_year
            )
            """
        else:
            sf_cte = """
            sf_by_fy AS (
                SELECT CAST(NULL AS INTEGER) AS fiscal_year,
                       CAST(0.00 AS DECIMAL(18, 2)) AS irs990_sched_f_foreign_spend_usd
                WHERE FALSE
            )
            """

        doge_cte = (
            f"""
            doge_by_fy AS (
                SELECT
                    COALESCE(TRY_CAST(substr(deleted_date, 1, 4) AS INTEGER), 2025) AS fiscal_year,
                    SUM(CAST(ROUND(COALESCE(claimed_value, 0.0), 2) AS DECIMAL(18, 2))) AS doge_usaid_state_claimed_value_usd,
                    SUM(CAST(ROUND(COALESCE(claimed_savings, 0.0), 2) AS DECIMAL(18, 2))) AS doge_usaid_state_claimed_savings_usd
                FROM read_parquet('{_esc(doge_path)}')
                WHERE kind IN ('contracts', 'grants')
                  AND (
                      fpds_agency_id IN ('7200', '1900', '7700')
                      OR lower(COALESCE(agency, '')) LIKE '%usaid%'
                      OR lower(COALESCE(agency, '')) LIKE '%international development%'
                      OR lower(COALESCE(agency, '')) LIKE '%department of state%'
                      OR lower(COALESCE(agency, '')) = 'state'
                      OR lower(COALESCE(agency, '')) LIKE '%development finance%'
                  )
                GROUP BY 1
            )
            """
            if doge_path.exists()
            else """
            doge_by_fy AS (
                SELECT CAST(NULL AS INTEGER) AS fiscal_year,
                       CAST(0.00 AS DECIMAL(18, 2)) AS doge_usaid_state_claimed_value_usd,
                       CAST(0.00 AS DECIMAL(18, 2)) AS doge_usaid_state_claimed_savings_usd
                WHERE FALSE
            )
            """
        )

        reconcile_sql = f"""
            WITH years AS (
                SELECT unnest(range(2001, 2027)) AS fiscal_year
            ),
            {fa_cte},
            {usasp_cte},
            {fac_cte},
            {sf_cte},
            {doge_cte}
            SELECT
                y.fiscal_year,
                COALESCE(fa.fa_usaid_obligations_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fa_usaid_obligations_usd,
                COALESCE(fa.fa_usaid_disbursements_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fa_usaid_disbursements_usd,
                COALESCE(fa.fa_usaid_disbursements_const_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fa_usaid_disbursements_const_usd,
                COALESCE(uo.usasp_usaid_obligations_usd, CAST(0.00 AS DECIMAL(18, 2))) AS usasp_usaid_obligations_usd,
                COALESCE(ul.usasp_usaid_reported_outlays_usd, CAST(0.00 AS DECIMAL(18, 2))) AS usasp_usaid_reported_outlays_usd,
                COALESCE(fc.fac_usaid_98_expended_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fac_usaid_98_expended_usd,
                COALESCE(sf.irs990_sched_f_foreign_spend_usd, CAST(0.00 AS DECIMAL(18, 2))) AS irs990_sched_f_foreign_spend_usd,
                COALESCE(dg.doge_usaid_state_claimed_value_usd, CAST(0.00 AS DECIMAL(18, 2))) AS doge_usaid_state_claimed_value_usd,
                COALESCE(dg.doge_usaid_state_claimed_savings_usd, CAST(0.00 AS DECIMAL(18, 2))) AS doge_usaid_state_claimed_savings_usd,
                COALESCE(fa.fa_usaid_obligations_usd, CAST(0.00 AS DECIMAL(18, 2)))
                    - COALESCE(uo.usasp_usaid_obligations_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fa_vs_usasp_obligations_gap_usd,
                COALESCE(fa.fa_usaid_disbursements_usd, CAST(0.00 AS DECIMAL(18, 2)))
                    - COALESCE(ul.usasp_usaid_reported_outlays_usd, CAST(0.00 AS DECIMAL(18, 2))) AS fa_disb_vs_usasp_outlays_gap_usd,
                COALESCE(uo.usasp_usaid_obligations_usd, CAST(0.00 AS DECIMAL(18, 2)))
                    - COALESCE(fc.fac_usaid_98_expended_usd, CAST(0.00 AS DECIMAL(18, 2))) AS usasp_vs_fac_98_gap_usd
            FROM years y
            LEFT JOIN fa_by_fy fa ON y.fiscal_year = fa.fiscal_year
            LEFT JOIN usasp_oblig_by_fy uo ON y.fiscal_year = uo.fiscal_year
            LEFT JOIN usasp_outlay_by_fy ul ON y.fiscal_year = ul.fiscal_year
            LEFT JOIN fac_by_fy fc ON y.fiscal_year = fc.fiscal_year
            LEFT JOIN sf_by_fy sf ON y.fiscal_year = sf.fiscal_year
            LEFT JOIN doge_by_fy dg ON y.fiscal_year = dg.fiscal_year
        """

        out_path = norm_dir / "cross_ledger_reconciliation_summary.parquet"
        write_sorted_zstd_parquet(conn, reconcile_sql, out_path, order_by="fiscal_year")
        esc_out = _esc(out_path)

        totals = conn.execute(
            f"""
            SELECT
                COUNT(*) AS yrs,
                CAST(SUM(fa_usaid_obligations_usd) AS DOUBLE),
                CAST(SUM(fa_usaid_disbursements_usd) AS DOUBLE),
                CAST(SUM(usasp_usaid_obligations_usd) AS DOUBLE),
                CAST(SUM(usasp_usaid_reported_outlays_usd) AS DOUBLE),
                CAST(SUM(fac_usaid_98_expended_usd) AS DOUBLE),
                CAST(SUM(irs990_sched_f_foreign_spend_usd) AS DOUBLE),
                CAST(SUM(doge_usaid_state_claimed_savings_usd) AS DOUBLE),
                CAST(SUM(fa_vs_usasp_obligations_gap_usd) AS DOUBLE),
                CAST(SUM(fa_disb_vs_usasp_outlays_gap_usd) AS DOUBLE),
                CAST(SUM(usasp_vs_fac_98_gap_usd) AS DOUBLE)
            FROM read_parquet('{esc_out}')
            """
        ).fetchone()

        recent = conn.execute(
            f"""
            SELECT
                fiscal_year,
                ROUND(CAST(fa_usaid_disbursements_usd AS DOUBLE) / 1e9, 3) AS fa_disb_bn,
                ROUND(CAST(usasp_usaid_obligations_usd AS DOUBLE) / 1e9, 3) AS usasp_oblig_bn,
                ROUND(CAST(usasp_usaid_reported_outlays_usd AS DOUBLE) / 1e9, 3) AS usasp_outlay_bn,
                ROUND(CAST(fac_usaid_98_expended_usd AS DOUBLE) / 1e9, 3) AS fac_98_bn,
                ROUND(CAST(irs990_sched_f_foreign_spend_usd AS DOUBLE) / 1e9, 3) AS sched_f_bn,
                ROUND(CAST(doge_usaid_state_claimed_savings_usd AS DOUBLE) / 1e9, 3) AS doge_savings_bn,
                ROUND(CAST(fa_vs_usasp_obligations_gap_usd AS DOUBLE) / 1e9, 3) AS fa_minus_usasp_oblig_bn
            FROM read_parquet('{esc_out}')
            WHERE fiscal_year >= 2020
            ORDER BY fiscal_year
            """
        ).fetchall()
        r_cols = [
            "fiscal_year",
            "fa_disb_bn",
            "usasp_oblig_bn",
            "usasp_outlay_bn",
            "fac_98_bn",
            "sched_f_bn",
            "doge_savings_bn",
            "fa_minus_usasp_oblig_bn",
        ]
        recent_list = [dict(zip(r_cols, row, strict=True)) for row in recent]

    return CrossLedgerReconciliationSummary(
        years_covered=int(totals[0]),
        fa_usaid_obligations_usd=round(float(totals[1] or 0.0), 2),
        fa_usaid_disbursements_usd=round(float(totals[2] or 0.0), 2),
        usaspending_usaid_obligations_usd=round(float(totals[3] or 0.0), 2),
        usaspending_usaid_reported_outlays_usd=round(float(totals[4] or 0.0), 2),
        fac_usaid_98_expended_usd=round(float(totals[5] or 0.0), 2),
        irs990_sched_f_foreign_spend_usd=round(float(totals[6] or 0.0), 2),
        doge_usaid_state_claimed_savings_usd=round(float(totals[7] or 0.0), 2),
        fa_vs_usasp_obligations_gap_usd=round(float(totals[8] or 0.0), 2),
        fa_disb_vs_usasp_outlays_gap_usd=round(float(totals[9] or 0.0), 2),
        usasp_vs_fac_98_gap_usd=round(float(totals[10] or 0.0), 2),
        recent_years_snapshot=recent_list,
    )
