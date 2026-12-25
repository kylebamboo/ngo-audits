"""Lock-free in-memory DuckDB and sorted ZSTD Parquet I/O utilities."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow as pa


@dataclass(frozen=True)
class ParquetWriteResult:
    """Metadata returned after writing an immutable sorted ZSTD Parquet file."""

    path: Path
    row_count: int
    bytes_on_disk: int
    compression: str
    sort_key: str


@contextmanager
def memory_duckdb(threads: int | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open an ephemeral in-memory DuckDB connection (never creates .duckdb files)."""
    conn = duckdb.connect(":memory:")
    try:
        if threads is not None:
            conn.execute(f"SET threads = {int(threads)}")
        conn.execute("SET preserve_insertion_order = false")
        yield conn
    finally:
        conn.close()


def write_sorted_zstd_parquet(
    conn: duckdb.DuckDBPyConnection,
    select_sql: str,
    dest_path: Path,
    order_by: str,
    row_group_size: int = 122_880,
) -> ParquetWriteResult:
    """Execute a DuckDB query, sort by join keys, and atomically write ZSTD Parquet."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    escaped_tmp = str(tmp_path).replace("'", "''")
    copy_sql = (
        f"COPY (SELECT * FROM ({select_sql}) ORDER BY {order_by}) "
        f"TO '{escaped_tmp}' "
        f"(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {int(row_group_size)})"
    )
    conn.execute(copy_sql)
    os.replace(tmp_path, dest_path)

    escaped_dest = str(dest_path).replace("'", "''")
    row_count = int(
        conn.execute(f"SELECT COUNT(*) FROM read_parquet('{escaped_dest}')").fetchone()[0]
    )
    compressions = {
        str(r[0]).upper()
        for r in conn.execute(
            f"SELECT DISTINCT compression FROM parquet_metadata('{escaped_dest}')"
        ).fetchall()
    }
    compression = ",".join(sorted(compressions)) if compressions else "ZSTD"
    bytes_on_disk = dest_path.stat().st_size
    return ParquetWriteResult(
        path=dest_path,
        row_count=row_count,
        bytes_on_disk=bytes_on_disk,
        compression=compression,
        sort_key=order_by,
    )


def write_arrow_sorted_zstd_parquet(
    table: pa.Table,
    dest_path: Path,
    order_by: str,
    row_group_size: int = 122_880,
) -> ParquetWriteResult:
    """Sort a PyArrow table in ephemeral DuckDB and write ZSTD Parquet atomically."""
    with memory_duckdb() as conn:
        conn.register("_arrow_input", table)
        return write_sorted_zstd_parquet(
            conn=conn,
            select_sql="SELECT * FROM _arrow_input",
            dest_path=dest_path,
            order_by=order_by,
            row_group_size=row_group_size,
        )


def audit_parquet_lake(parquet_root: Path) -> list[dict[str, object]]:
    """Verify ZSTD compression, row counts, and disk bytes across all Parquet files."""
    files = sorted(parquet_root.rglob("*.parquet"))
    report: list[dict[str, object]] = []
    if not files:
        return report

    with memory_duckdb() as conn:
        for path in files:
            escaped = str(path).replace("'", "''")
            rows = int(
                conn.execute(f"SELECT COUNT(*) FROM read_parquet('{escaped}')").fetchone()[0]
            )
            meta_rows = conn.execute(
                f"SELECT DISTINCT compression, COUNT(DISTINCT row_group_id) "
                f"FROM parquet_metadata('{escaped}') GROUP BY compression"
            ).fetchall()
            compressions = sorted({str(r[0]).upper() for r in meta_rows})
            row_groups = sum(int(r[1]) for r in meta_rows) if meta_rows else 0
            report.append(
                {
                    "relative_path": str(path.relative_to(parquet_root)),
                    "rows": rows,
                    "bytes": path.stat().st_size,
                    "mb": round(path.stat().st_size / (1024 * 1024), 3),
                    "compressions": compressions,
                    "is_zstd_only": all(c == "ZSTD" for c in compressions) if compressions else True,
                    "row_groups": row_groups,
                }
            )
    return report
