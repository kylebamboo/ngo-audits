"""Phase 2.3: Pre-2011 sub-award backfill (FAC 1998-2010) unioned with FSRS (2011-2026) + constant-2026 deflation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet


@dataclass(frozen=True)
class UnifiedSubawardsSummary:
    """Counts and constant-dollar totals for unified_subawards.parquet."""

    total_rows: int
    fac_backfill_rows: int
    fsrs_rows: int
    bytes_on_disk: int


def build_unified_subawards(
    *,
    parquet_root: Path | None = None,
    out_dir: Path | None = None,
) -> UnifiedSubawardsSummary:
    """Union 1998-2010 FAC pass-through backfill with 2011-2026 FSRS sub-awards in constant 2026 dollars."""
    p_root = parquet_root or PARQUET_DIR
    norm_dir = out_dir or (p_root / "normalized")
    norm_dir.mkdir(parents=True, exist_ok=True)

    fac_aud = p_root / "fac" / "fac_single_audits.parquet"
    sub_dir = p_root / "usaspending_subawards"
    sub_files = list(sub_dir.rglob("*.parquet")) if sub_dir.exists() else []
    def_path = norm_dir / "deflators_2026.parquet"
    out_path = norm_dir / "unified_subawards.parquet"

    with memory_duckdb() as conn:
        if def_path.exists():
            esc_def = str(def_path).replace("'", "''")
            conn.execute(f"CREATE TEMP VIEW _def AS SELECT * FROM read_parquet('{esc_def}')")
        else:
            conn.execute("CREATE TEMP VIEW _def AS SELECT 2024 AS fiscal_year, 1.0::DOUBLE AS deflator_to_const_2026")

        unions: list[str] = []
        if fac_aud.exists():
            esc_fac = str(fac_aud).replace("'", "''")
            unions.append(
                f"""
                SELECT
                    'FAC_BACKFILL' AS source_ledger,
                    audit_year AS fiscal_year,
                    CAST(NULL AS VARCHAR) AS prime_award_unique_key,
                    COALESCE(passthrough_id, report_id) AS prime_award_or_ref,
                    passthrough_name AS prime_or_passthrough_name,
                    auditee_ein AS subawardee_ein,
                    COALESCE(auditee_uei, auditee_duns) AS subawardee_uei_or_duns,
                    auditee_name_norm AS subawardee_name_norm,
                    'USA' AS subawardee_country_code,
                    auditee_state AS subawardee_state_code,
                    auditee_zip5 AS subawardee_zip5,
                    cfda_number,
                    CAST(ROUND(award_amount, 2) AS DECIMAL(18, 2)) AS subaward_amount_nominal,
                    CAST(ROUND(award_amount * COALESCE(d.deflator_to_const_2026, 1.0), 2) AS DECIMAL(18, 2)) AS subaward_amount_const_2026,
                    CAST(audit_year AS VARCHAR) || '-09-30' AS action_date
                FROM read_parquet('{esc_fac}') f
                LEFT JOIN _def d ON f.audit_year = d.fiscal_year
                WHERE f.audit_year BETWEEN 1998 AND 2010
                  AND (f.cfda_number LIKE '98.%' OR f.cfda_number LIKE '19.%' OR f.cfda_number LIKE '77.%')
                  AND (NOT f.is_direct OR f.passthrough_name IS NOT NULL)
                """
            )

        if sub_files:
            esc_sub = str(sub_dir / "**" / "*.parquet").replace("'", "''")
            unions.append(
                f"""
                SELECT
                    'FSRS' AS source_ledger,
                    s.fiscal_year,
                    s.prime_award_unique_key,
                    s.prime_award_id AS prime_award_or_ref,
                    s.prime_awardee_name AS prime_or_passthrough_name,
                    CAST(NULL AS VARCHAR) AS subawardee_ein,
                    s.subawardee_uei_or_duns,
                    s.subawardee_name_norm,
                    s.subawardee_country_code,
                    s.subawardee_state_code,
                    s.subawardee_zip5,
                    CAST(NULL AS VARCHAR) AS cfda_number,
                    CAST(ROUND(s.subaward_amount, 2) AS DECIMAL(18, 2)) AS subaward_amount_nominal,
                    CAST(ROUND(s.subaward_amount * COALESCE(d.deflator_to_const_2026, 1.0), 2) AS DECIMAL(18, 2)) AS subaward_amount_const_2026,
                    s.subaward_action_date AS action_date
                FROM read_parquet('{esc_sub}', union_by_name=true) s
                LEFT JOIN _def d ON s.fiscal_year = d.fiscal_year
                """
            )

        if not unions:
            select_sql = (
                "SELECT CAST(NULL AS VARCHAR) AS source_ledger, CAST(NULL AS INTEGER) AS fiscal_year, "
                "CAST(NULL AS VARCHAR) AS subawardee_name_norm WHERE FALSE"
            )
            order_by = "fiscal_year"
        else:
            select_sql = " UNION ALL ".join(unions)
            order_by = "fiscal_year, source_ledger, subawardee_name_norm"

        res = write_sorted_zstd_parquet(conn, select_sql, out_path, order_by=order_by)
        esc_out = str(out_path).replace("'", "''")
        counts = dict(
            conn.execute(
                f"SELECT source_ledger, COUNT(*) FROM read_parquet('{esc_out}') GROUP BY source_ledger"
            ).fetchall()
        )

    return UnifiedSubawardsSummary(
        total_rows=res.row_count,
        fac_backfill_rows=int(counts.get("FAC_BACKFILL", 0)),
        fsrs_rows=int(counts.get("FSRS", 0)),
        bytes_on_disk=res.bytes_on_disk,
    )
