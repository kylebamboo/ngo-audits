"""Step 3A resilient parallel backfill runner for USAspending Prime (FY2001-2026) and Sub-Awards (FY2011-2026)."""

from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb
from ingest.usaspending import (
    AwardKind,
    ingest_usaspending_prime_year,
    ingest_usaspending_subawards_year,
)

# Check if an existing partition already has the upgraded pre-backfill columns.
_UPGRADED_PRIME_COL = "highly_compensated_officer_1_name"
_UPGRADED_SUB_COL = "subawardee_parent_uei"


def _has_column(path: Path, col_name: str) -> bool:
    if not path.exists():
        return False
    try:
        esc = str(path).replace("'", "''")
        with memory_duckdb() as conn:
            cols = {r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{esc}')").fetchall()}
            return col_name in cols
    except Exception:
        return False


def _agencies_for_year(fy: int) -> tuple[str, ...]:
    # DFC (077) was established in late 2019 (FY2020+).
    return ("072", "019", "077") if fy >= 2020 else ("072", "019")


def run_step3a_usaspending_backfill(
    *,
    prime_years: list[int] | None = None,
    subaward_years: list[int] | None = None,
    prime_workers: int = 1,
    api_workers: int = 2,
    record_db: bool = True,
) -> dict[str, Any]:
    """Execute Step 3A: full FY2001-2026 prime + FY2011-2026 sub-awards with atomic writes."""
    p_years = prime_years if prime_years is not None else list(range(2001, 2027))
    s_years = subaward_years if subaward_years is not None else list(range(2011, 2027))

    archive_years = [y for y in p_years if y >= 2007]
    pre2007_years = [y for y in p_years if y < 2007]

    written_prime: list[dict[str, Any]] = []
    written_sub: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def _run_prime_task(fy: int, agency: str, kind: AwardKind) -> list[dict[str, Any]]:
        decade = f"{(fy // 10) * 10}s"
        dest = PARQUET_DIR / "usaspending_prime" / f"decade={decade}" / f"fy={fy}" / f"agency={agency}_{kind}.parquet"
        if _has_column(dest, _UPGRADED_PRIME_COL):
            return []
        time.sleep(1.5)
        res = ingest_usaspending_prime_year(
            fiscal_year=fy,
            agency_codes=(agency,),
            award_kinds=(kind,),
            record_db=record_db,
            force=True,
        )
        return [r.__dict__ for r in res]

    def _run_sub_task(fy: int, agency: str) -> list[dict[str, Any]]:
        dest = PARQUET_DIR / "usaspending_subawards" / f"fy={fy}" / f"agency={agency}_subawards.parquet"
        if _has_column(dest, _UPGRADED_SUB_COL):
            return []
        time.sleep(2.0)
        res = ingest_usaspending_subawards_year(
            fiscal_year=fy,
            agency_codes=(agency,),
            record_db=record_db,
            force=True,
        )
        return [r.__dict__ for r in res]

    # 1. Fast pre-built archive ZIPs: FY2007-FY2026
    archive_tasks: list[tuple[int, str, AwardKind]] = [
        (fy, ag, kind)
        for fy in sorted(archive_years, reverse=True)
        for ag in _agencies_for_year(fy)
        for kind in ("contracts", "assistance")
    ]
    print(f"[Step 3A] Starting FY2007-2026 prime archive tasks: {len(archive_tasks)}", flush=True)
    with ThreadPoolExecutor(max_workers=prime_workers) as pool:
        futs = {pool.submit(_run_prime_task, fy, ag, k): (fy, ag, k) for fy, ag, k in archive_tasks}
        for fut in as_completed(futs):
            fy, ag, k = futs[fut]
            try:
                out = fut.result()
                written_prime.extend(out)
                if out:
                    print(f"  [prime archive] FY{fy} {ag} {k}: {out[0]['row_count']:,} rows", flush=True)
            except Exception as exc:
                errors.append({"task": f"prime_fy{fy}_{ag}_{k}", "error": f"{type(exc).__name__}: {exc}"})
                print(f"  [ERR prime archive] FY{fy} {ag} {k}: {exc}", file=sys.stderr, flush=True)

    # 2. Pre-2007 API-chunked prime awards (FY2001-FY2006) + FY2011-2026 sub-awards (batched async API)
    api_prime_tasks: list[tuple[int, str, AwardKind]] = [
        (fy, ag, kind)
        for fy in sorted(pre2007_years, reverse=True)
        for ag in _agencies_for_year(fy)
        for kind in ("contracts", "assistance")
    ]
    print(f"[Step 3A] Starting FY2001-2006 API-chunked prime tasks: {len(api_prime_tasks)}", flush=True)
    with ThreadPoolExecutor(max_workers=api_workers) as pool:
        futs = {pool.submit(_run_prime_task, fy, ag, k): (fy, ag, k) for fy, ag, k in api_prime_tasks}
        for fut in as_completed(futs):
            fy, ag, k = futs[fut]
            try:
                out = fut.result()
                written_prime.extend(out)
                if out:
                    print(f"  [prime api] FY{fy} {ag} {k}: {out[0]['row_count']:,} rows", flush=True)
            except Exception as exc:
                errors.append({"task": f"prime_api_fy{fy}_{ag}_{k}", "error": f"{type(exc).__name__}: {exc}"})
                print(f"  [ERR prime api] FY{fy} {ag} {k}: {exc}", file=sys.stderr, flush=True)

    sub_tasks: list[tuple[int, str]] = [
        (fy, ag) for fy in sorted(s_years, reverse=True) for ag in _agencies_for_year(fy)
    ]
    print(f"[Step 3A] Starting FY2011-2026 sub-award tasks: {len(sub_tasks)}", flush=True)
    with ThreadPoolExecutor(max_workers=api_workers) as pool:
        futs = {pool.submit(_run_sub_task, fy, ag): (fy, ag) for fy, ag in sub_tasks}
        for fut in as_completed(futs):
            fy, ag = futs[fut]
            try:
                out = fut.result()
                written_sub.extend(out)
                if out:
                    print(f"  [subaward] FY{fy} {ag}: {out[0]['row_count']:,} rows", flush=True)
            except Exception as exc:
                errors.append({"task": f"subaward_fy{fy}_{ag}", "error": f"{type(exc).__name__}: {exc}"})
                print(f"  [ERR subaward] FY{fy} {ag}: {exc}\n{traceback.format_exc(limit=2)}", file=sys.stderr, flush=True)

    return {
        "written_prime_count": len(written_prime),
        "written_subaward_count": len(written_sub),
        "error_count": len(errors),
        "errors": errors,
    }


if __name__ == "__main__":
    summary = run_step3a_usaspending_backfill()
    print(json.dumps(summary, default=str, indent=2), flush=True)
