"""Stage 1A ingester: ForeignAssistance.gov Complete Dataset (1946-2026)."""

from __future__ import annotations

import re
from pathlib import Path

from common.config import PARQUET_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run, stream_download_tempfile

FA_COMPLETE_CSV_URL = "https://foreignassistance.gov/static/us_foreign_aid_complete.csv"


def _to_snake(col: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", col.strip()).strip("_").lower()
    return s


def ingest_foreign_assistance(
    *,
    dest_path: Path | None = None,
    url: str = FA_COMPLETE_CSV_URL,
    record_db: bool = True,
) -> ParquetWriteResult:
    """Stream ForeignAssistance.gov Complete CSV -> sorted ZSTD Parquet."""
    ensure_data_dirs()
    out_path = dest_path or (PARQUET_DIR / "foreign_assistance.parquet")

    with stream_download_tempfile(url, suffix=".csv", timeout=300.0) as csv_path:
        escaped_csv = str(csv_path).replace("'", "''")
        with memory_duckdb() as conn:
            conn.execute(
                f"""
                CREATE VIEW raw_fa AS
                SELECT * FROM read_csv_auto(
                    '{escaped_csv}',
                    header=true,
                    all_varchar=true,
                    ignore_errors=true,
                    sample_size=50000
                )
                """
            )
            raw_cols = [r[0] for r in conn.execute("DESCRIBE raw_fa").fetchall()]
            col_map = {orig: _to_snake(orig) for orig in raw_cols}

            select_exprs: list[str] = []
            for orig, snake in col_map.items():
                q_orig = f'"{orig.replace(chr(34), chr(34) * 2)}"'
                if snake == "fiscal_year":
                    # Handle "1976tq" transition quarter by stripping non-digits for integer FY,
                    # while preserving raw string in fiscal_year_raw.
                    select_exprs.append(f"{q_orig} AS fiscal_year_raw")
                    select_exprs.append(
                        f"TRY_CAST(regexp_extract({q_orig}, '([0-9]{{4}})', 1) AS INTEGER) "
                        "AS fiscal_year"
                    )
                elif snake in ("current_dollar_amount", "constant_dollar_amount"):
                    select_exprs.append(f"TRY_CAST({q_orig} AS DOUBLE) AS {snake}")
                else:
                    select_exprs.append(f"{q_orig} AS {snake}")

            select_sql = f"SELECT {', '.join(select_exprs)} FROM raw_fa"
            sort_cols = [
                c
                for c in ("fiscal_year", "managing_agency_id", "country_code")
                if c in set(col_map.values())
            ]
            order_by = ", ".join(sort_cols) if sort_cols else "1"
            result = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=select_sql,
                dest_path=out_path,
                order_by=order_by,
            )

    if record_db:
        record_ingestion_run(
            stage="1A",
            dataset_name="foreign_assistance",
            partition_key="1946_2026",
            source_url=url,
            result=result,
        )
    return result
