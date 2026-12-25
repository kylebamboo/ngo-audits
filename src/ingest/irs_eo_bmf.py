"""Stage 1B support ingester: IRS Exempt Organizations Business Master File (EO BMF) for NTEE & group exemptions."""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.config import PARQUET_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run, stream_download_tempfile

EO_BMF_BASE = "https://www.irs.gov/pub/irs-soi"
EO_BMF_FILES: tuple[str, ...] = ("eo1.csv", "eo2.csv", "eo3.csv", "eo4.csv", "eo_xx.csv")


def ingest_irs_eo_bmf(
    *,
    dest_path: Path | None = None,
    record_db: bool = True,
) -> ParquetWriteResult:
    """Download IRS EO BMF regional CSVs and write sorted ZSTD data/parquet/irs_eo_bmf.parquet."""
    ensure_data_dirs()
    out_path = dest_path or (PARQUET_DIR / "irs_eo_bmf.parquet")

    work_dir = Path(tempfile.mkdtemp(prefix="usaid_audit_eobmf_"))
    try:
        def _dl(fname: str) -> Path:
            url = f"{EO_BMF_BASE}/{fname}"
            with stream_download_tempfile(url, suffix=f"_{fname}", timeout=180.0) as tmp:
                dst = work_dir / fname
                shutil.copy2(tmp, dst)
                return dst

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(_dl, EO_BMF_FILES))

        escaped_glob = str(work_dir / "*.csv").replace("'", "''")
        with memory_duckdb() as conn:
            select_sql = f"""
                WITH raw_bmf AS (
                    SELECT * FROM read_csv_auto(
                        '{escaped_glob}',
                        header=true,
                        all_varchar=true,
                        ignore_errors=true,
                        strict_mode=false,
                        null_padding=true,
                        parallel=false,
                        sample_size=20000
                    )
                )
                SELECT
                    lpad(regexp_replace(COALESCE(EIN, ''), '[^0-9]', '', 'g'), 9, '0') AS ein,
                    NAME AS org_name,
                    trim(regexp_replace(regexp_replace(
                        replace(upper(COALESCE(NAME, '')), '&', ' AND '),
                        '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS name_norm,
                    upper(trim(COALESCE(STATE, ''))) AS state,
                    substr(regexp_replace(COALESCE(ZIP, ''), '[^0-9]', '', 'g'), 1, 5) AS zip5,
                    trim(COALESCE("GROUP", '')) AS group_exemption_num,
                    trim(COALESCE(SUBSECTION, '')) AS subsection_code,
                    trim(COALESCE(AFFILIATION, '')) AS affiliation_code,
                    trim(COALESCE(CLASSIFICATION, '')) AS classification_code,
                    trim(COALESCE(RULING, '')) AS ruling_yyyymm,
                    trim(COALESCE(DEDUCTIBILITY, '')) AS deductibility_code,
                    trim(COALESCE(FOUNDATION, '')) AS foundation_code,
                    upper(trim(COALESCE(NTEE_CD, ''))) AS ntee_code,
                    CASE
                        WHEN length(trim(COALESCE(NTEE_CD, ''))) >= 1
                        THEN upper(left(trim(NTEE_CD), 1))
                        ELSE 'UNKNOWN'
                    END AS ntee_major_group,
                    TRY_CAST(ASSET_AMT AS DOUBLE) AS bmf_asset_amt,
                    TRY_CAST(INCOME_AMT AS DOUBLE) AS bmf_income_amt,
                    TRY_CAST(REVENUE_AMT AS DOUBLE) AS bmf_revenue_amt
                FROM raw_bmf
                WHERE length(regexp_replace(COALESCE(EIN, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9
                  AND lpad(regexp_replace(COALESCE(EIN, ''), '[^0-9]', '', 'g'), 9, '0') <> '000000000'
                QUALIFY row_number() OVER (
                    PARTITION BY lpad(regexp_replace(COALESCE(EIN, ''), '[^0-9]', '', 'g'), 9, '0')
                    ORDER BY length(COALESCE(NTEE_CD, '')) DESC
                ) = 1
            """
            result = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=select_sql,
                dest_path=out_path,
                order_by="ein",
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if record_db:
        record_ingestion_run(
            stage="1B",
            dataset_name="irs_eo_bmf",
            partition_key="latest",
            source_url=EO_BMF_BASE,
            result=result,
        )
    return result
