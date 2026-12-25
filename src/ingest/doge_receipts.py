"""Stage 1A ingester: api.doge.gov receipts (contracts, grants, leases, payments)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pyarrow as pa

from common.config import PARQUET_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, write_arrow_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run

DOGE_API_BASE = "https://api.doge.gov"
DOGE_ENDPOINTS: tuple[tuple[str, str, str], ...] = (
    ("contracts", "/savings/contracts", "contracts"),
    ("grants", "/savings/grants", "grants"),
    ("leases", "/savings/leases", "leases"),
    ("payments", "/payments", "payments"),
)

DOGE_SCHEMA = pa.schema(
    [
        pa.field("kind", pa.string(), nullable=False),
        pa.field("agency", pa.string(), nullable=True),
        pa.field("award_identifier", pa.string(), nullable=True),
        pa.field("fpds_agency_id", pa.string(), nullable=True),
        pa.field("fpds_piid", pa.string(), nullable=True),
        pa.field("fpds_mod_number", pa.string(), nullable=True),
        pa.field("fpds_ref_idv_piid", pa.string(), nullable=True),
        pa.field("recipient_or_vendor", pa.string(), nullable=True),
        pa.field("description", pa.string(), nullable=True),
        pa.field("fpds_status", pa.string(), nullable=True),
        pa.field("fpds_link", pa.string(), nullable=True),
        pa.field("deleted_date", pa.string(), nullable=True),
        pa.field("claimed_value", pa.float64(), nullable=True),
        pa.field("claimed_savings", pa.float64(), nullable=True),
        pa.field("ingested_at", pa.string(), nullable=False),
        pa.field("raw_json", pa.string(), nullable=False),
    ]
)


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_fpds_params(link: str | None) -> tuple[str | None, str | None, str | None, str | None]:
    if not link:
        return None, None, None, None
    qs = parse_qs(urlparse(link).query)
    agency_id = (qs.get("agencyID") or qs.get("agencyId") or [None])[0]
    piid = (qs.get("PIID") or qs.get("piid") or [None])[0]
    mod_num = (qs.get("modNumber") or [None])[0]
    ref_idv = (qs.get("refIDVPIID") or qs.get("referencedIDVPIID") or [None])[0]
    return agency_id, piid, mod_num, ref_idv


def _normalize_doge_row(kind: str, item: dict[str, Any], ingested_at: str) -> dict[str, Any]:
    fpds_link = item.get("fpds_link") or item.get("link")
    fpds_agency_id, fpds_piid, fpds_mod, fpds_ref_idv = _extract_fpds_params(fpds_link)
    award_id = (
        item.get("piid")
        or item.get("fain")
        or fpds_piid
        or item.get("location")
        or item.get("payment_id")
        or item.get("id")
    )
    recipient = (
        item.get("vendor")
        or item.get("recipient")
        or item.get("org_name")
        or item.get("recipient_name")
    )
    return {
        "kind": kind,
        "agency": str(item.get("agency")) if item.get("agency") is not None else None,
        "award_identifier": str(award_id).strip() if award_id is not None else None,
        "fpds_agency_id": fpds_agency_id,
        "fpds_piid": fpds_piid,
        "fpds_mod_number": fpds_mod,
        "fpds_ref_idv_piid": fpds_ref_idv,
        "recipient_or_vendor": str(recipient) if recipient is not None else None,
        "description": str(item.get("description")) if item.get("description") is not None else None,
        "fpds_status": str(item.get("fpds_status")) if item.get("fpds_status") is not None else None,
        "fpds_link": str(fpds_link) if fpds_link is not None else None,
        "deleted_date": (
            str(item.get("deleted_date") or item.get("date"))
            if (item.get("deleted_date") or item.get("date")) is not None
            else None
        ),
        "claimed_value": _parse_float(item.get("value") if "value" in item else item.get("amount")),
        "claimed_savings": _parse_float(item.get("savings")),
        "ingested_at": ingested_at,
        "raw_json": json.dumps(item, separators=(",", ":"), ensure_ascii=True),
    }


def ingest_doge_receipts(
    *,
    dest_path: Path | None = None,
    kinds: tuple[str, ...] = ("contracts", "grants", "leases", "payments"),
    per_page: int = 500,
    max_pages_per_kind: int | None = None,
    record_db: bool = True,
) -> ParquetWriteResult:
    """Paginate api.doge.gov endpoints and write sorted ZSTD doge_receipts.parquet."""
    ensure_data_dirs()
    out_path = dest_path or (PARQUET_DIR / "doge_receipts.parquet")
    ingested_at = datetime.now(UTC).isoformat()

    rows: list[dict[str, Any]] = []
    headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}

    with httpx.Client(
        base_url=DOGE_API_BASE,
        timeout=httpx.Timeout(45.0, connect=15.0),
        headers=headers,
    ) as client:
        for kind, endpoint, result_key in DOGE_ENDPOINTS:
            if kind not in kinds:
                continue
            page = 1
            total_pages: int | None = None
            while True:
                if max_pages_per_kind is not None and page > max_pages_per_kind:
                    break
                if total_pages is not None and page > total_pages:
                    break

                payload: dict[str, Any] | None = None
                for attempt in range(1, 5):
                    try:
                        resp = client.get(endpoint, params={"page": page, "per_page": per_page})
                        if resp.status_code == 429:
                            time.sleep(2.0 * attempt)
                            continue
                        resp.raise_for_status()
                        payload = resp.json()
                        break
                    except httpx.HTTPError:
                        if attempt == 4:
                            raise
                        time.sleep(1.5 * attempt)

                if not payload:
                    break
                meta = payload.get("meta") or {}
                if total_pages is None and meta.get("pages"):
                    total_pages = int(meta["pages"])

                items = (payload.get("result") or {}).get(result_key) or []
                if not items:
                    break
                for item in items:
                    rows.append(_normalize_doge_row(kind, item, ingested_at))
                page += 1

    table = pa.Table.from_pylist(rows, schema=DOGE_SCHEMA)
    result = write_arrow_sorted_zstd_parquet(
        table=table,
        dest_path=out_path,
        order_by="kind, agency, award_identifier",
    )

    if record_db:
        record_ingestion_run(
            stage="1A",
            dataset_name="doge_receipts",
            partition_key="2025_2026",
            source_url=DOGE_API_BASE,
            result=result,
        )
    return result
