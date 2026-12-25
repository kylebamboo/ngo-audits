"""Stage 1A completion hook: materialize Stage 1B seed filter Parquet artifacts."""

from __future__ import annotations

from pathlib import Path

from common.config import PARQUET_DIR, STAGE_1A_SEEDS_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run


def build_stage1a_seeds(
    *,
    parquet_root: Path | None = None,
    seeds_dir: Path | None = None,
    record_db: bool = True,
) -> tuple[ParquetWriteResult, ParquetWriteResult]:
    """Build seed_fac_foreign_eins.parquet and seed_usaspending_name_zip.parquet from Stage 1A."""
    ensure_data_dirs()
    p_root = parquet_root or PARQUET_DIR
    s_dir = seeds_dir or STAGE_1A_SEEDS_DIR
    s_dir.mkdir(parents=True, exist_ok=True)

    fac_path = p_root / "fac" / "fac_single_audits.parquet"
    prime_glob = p_root / "usaspending_prime" / "**" / "*.parquet"
    sub_dir = p_root / "usaspending_subawards"
    sub_glob = sub_dir / "**" / "*.parquet"
    sub_single = p_root / "usaspending_subawards.parquet"

    ein_seed_out = s_dir / "seed_fac_foreign_eins.parquet"
    name_zip_seed_out = s_dir / "seed_usaspending_name_zip.parquet"

    with memory_duckdb() as conn:
        # 1. Distinct auditee EINs from FAC with 98.*, 19.*, or 77.* CFDA prefixes.
        if fac_path.exists():
            esc_fac = str(fac_path).replace("'", "''")
            ein_sql = f"""
                SELECT DISTINCT auditee_ein AS ein
                FROM read_parquet('{esc_fac}')
                WHERE auditee_ein IS NOT NULL
                  AND (
                      cfda_number LIKE '98.%'
                      OR cfda_number LIKE '19.%'
                      OR cfda_number LIKE '77.%'
                  )
            """
        else:
            ein_sql = "SELECT CAST(NULL AS VARCHAR) AS ein WHERE FALSE"

        ein_result = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=ein_sql,
            dest_path=ein_seed_out,
            order_by="ein",
        )

        # 2. Distinct (recipient_name_norm, zip5) for U.S.-addressed recipients in usaspending_*.
        nz_parts: list[str] = []
        prime_files = list((p_root / "usaspending_prime").rglob("*.parquet"))
        if prime_files:
            esc_prime = str(prime_glob).replace("'", "''")
            nz_parts.append(
                f"""
                SELECT DISTINCT
                    recipient_name_norm,
                    recipient_zip5 AS zip5
                FROM read_parquet('{esc_prime}', union_by_name=true)
                WHERE recipient_name_norm IS NOT NULL
                  AND length(recipient_name_norm) >= 3
                  AND recipient_zip5 IS NOT NULL
                  AND length(recipient_zip5) = 5
                  AND (recipient_country_code IN ('USA', 'US', '') OR recipient_country_code IS NULL)
                """
            )
        sub_files = list(sub_dir.rglob("*.parquet")) if sub_dir.exists() else []
        if sub_files or sub_single.exists():
            sub_target = str(sub_glob if sub_files else sub_single).replace("'", "''")
            nz_parts.append(
                f"""
                SELECT DISTINCT
                    subawardee_name_norm AS recipient_name_norm,
                    subawardee_zip5 AS zip5
                FROM read_parquet('{sub_target}', union_by_name=true)
                WHERE subawardee_name_norm IS NOT NULL
                  AND length(subawardee_name_norm) >= 3
                  AND subawardee_zip5 IS NOT NULL
                  AND length(subawardee_zip5) = 5
                  AND (subawardee_country_code IN ('USA', 'US', '') OR subawardee_country_code IS NULL)
                """
            )

        if nz_parts:
            nz_sql = f"SELECT DISTINCT recipient_name_norm, zip5 FROM ({' UNION ALL '.join(nz_parts)})"
        else:
            nz_sql = (
                "SELECT CAST(NULL AS VARCHAR) AS recipient_name_norm, "
                "CAST(NULL AS VARCHAR) AS zip5 WHERE FALSE"
            )

        nz_result = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=nz_sql,
            dest_path=name_zip_seed_out,
            order_by="recipient_name_norm, zip5",
        )

    if record_db:
        record_ingestion_run(
            stage="SEED",
            dataset_name="seed_fac_foreign_eins",
            partition_key="latest",
            source_url=str(fac_path),
            result=ein_result,
        )
        record_ingestion_run(
            stage="SEED",
            dataset_name="seed_usaspending_name_zip",
            partition_key="latest",
            source_url=str(p_root / "usaspending_prime"),
            result=nz_result,
        )
    return ein_result, nz_result
