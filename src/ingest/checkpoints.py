"""PostgreSQL ingestion run ledger and resilient streaming HTTP download helpers."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import psycopg

from common.config import DATABASE_URL
from common.parquet_io import ParquetWriteResult


def record_ingestion_run(
    *,
    stage: str,
    dataset_name: str,
    partition_key: str,
    source_url: str | None,
    result: ParquetWriteResult | None = None,
    status: str = "COMPLETED",
    error_detail: str | None = None,
    database_url: str | None = DATABASE_URL,
) -> None:
    """Upsert an ingestion checkpoint into PostgreSQL ingestion_runs (best-effort if DB disabled)."""
    if not database_url:
        return
    output_path = str(result.path) if result else ""
    row_count = result.row_count if result else 0
    bytes_on_disk = result.bytes_on_disk if result else 0
    compression = result.compression if result else "ZSTD"
    sort_key = result.sort_key if result else ""

    sql = """
        INSERT INTO ingestion_runs (
            stage, dataset_name, partition_key, source_url, output_path,
            row_count, bytes_on_disk, compression, sort_key, status,
            error_detail, finished_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
        ON CONFLICT (dataset_name, partition_key) DO UPDATE SET
            source_url = EXCLUDED.source_url,
            output_path = EXCLUDED.output_path,
            row_count = EXCLUDED.row_count,
            bytes_on_disk = EXCLUDED.bytes_on_disk,
            compression = EXCLUDED.compression,
            sort_key = EXCLUDED.sort_key,
            status = EXCLUDED.status,
            error_detail = EXCLUDED.error_detail,
            finished_at = now();
    """
    with psycopg.connect(database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    stage,
                    dataset_name,
                    partition_key,
                    source_url,
                    output_path,
                    row_count,
                    bytes_on_disk,
                    compression,
                    sort_key,
                    status,
                    error_detail,
                ),
            )


@contextmanager
def stream_download_tempfile(
    url: str,
    *,
    suffix: str = ".tmp",
    timeout: float = 120.0,
    max_retries: int = 6,
    chunk_size: int = 1024 * 1024,
) -> Iterator[Path]:
    """Stream a remote file via httpx into an auto-cleaned temp file with HTTP Range resume."""
    base_headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}
    tmp_file = tempfile.NamedTemporaryFile(prefix="usaid_audit_", suffix=suffix, delete=False)
    tmp_path = Path(tmp_file.name)
    tmp_file.close()
    try:
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                existing = tmp_path.stat().st_size if tmp_path.exists() else 0
                headers = dict(base_headers)
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"
                with httpx.Client(
                    follow_redirects=True,
                    timeout=httpx.Timeout(timeout, connect=30.0),
                    headers=headers,
                ) as client:
                    with client.stream("GET", url) as resp:
                        if existing > 0 and resp.status_code == 416:
                            last_err = None
                            break
                        resp.raise_for_status()
                        mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                        with tmp_path.open(mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=chunk_size):
                                if chunk:
                                    fh.write(chunk)
                last_err = None
                break
            except (httpx.HTTPError, OSError) as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(min(10.0, 2.0 * attempt))
        if last_err is not None:
            raise last_err
        yield tmp_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
