"""Ingest public federal & multilateral debarment / exclusion registries into `data/parquet/exclusions/`.

Sources (100% public, zero API keys required):
  1. GSA SAM.gov Exclusions (public mirror via `us_sam_exclusions/entities.ftm.json` — carries UEI, CAGE,
     sanction start/end dates, excluding agency/authority, and exclusion reason; internal mirror IDs stripped).
  2. HHS-OIG LEIE (`https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv` — US Public Domain).
  3. World Bank Ineligible Firms & Individuals (`worldbank_debarred/entities.ftm.json` — public debarment list).
  4. US Treasury OFAC SDN (`https://www.treasury.gov/ofac/downloads/sdn.csv` — US Public Domain).
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import write_arrow_sorted_zstd_parquet

EXCLUSIONS_DIR = PARQUET_DIR / "exclusions"

SAM_FTM_URL = "https://data.opensanctions.org/datasets/latest/us_sam_exclusions/entities.ftm.json"
WB_FTM_URL = "https://data.opensanctions.org/datasets/latest/worldbank_debarred/entities.ftm.json"
HHS_LEIE_URL = "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"
OFAC_SDN_URL = "https://www.treasury.gov/ofac/downloads/sdn.csv"

_USER_AGENT = "vetto-public-audit/1.0 (+https://vetto.org)"
_SUFFIX_RE = re.compile(
    r"\b(INCORPORATED|CORPORATION|COMPANY|LIMITED|INC|CORP|LLC|L\.L\.C\.|LTD|LP|LLP|PLLC|PC|CO)\b"
)
_STATE_ZIP_RE = re.compile(r"\b([A-Z]{2})\s+(\d{5})(?:-\d{4})?\b")
_US_STATES: frozenset[str] = frozenset(
    {
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
        "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
        "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "PR", "RI", "SC", "SD", "TN", "TX",
        "UT", "VT", "VA", "VI", "WA", "WV", "WI", "WY",
    }
)


def norm_exclusion_name(raw: str | None) -> str:
    """Normalize an entity/person name for exact and Tier-2 matching."""
    if not raw:
        return ""
    s = re.sub(r"[^A-Z0-9 ]+", " ", str(raw).upper())
    s = _SUFFIX_RE.sub(" ", s)
    return " ".join(s.split())


def _extract_state_zip(addr: str | None) -> tuple[str | None, str | None]:
    if not addr:
        return None, None
    up = str(addr).upper()
    m = _STATE_ZIP_RE.search(up)
    if m and m.group(1) in _US_STATES:
        return m.group(1), m.group(2)
    return None, None


def _clean_date(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s or s in ("00000000", "Indefinite", "INDEFINITE"):
        return None
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _is_active_date(end_date: str | None, today_iso: str) -> bool:
    if not end_date:
        return True
    return end_date >= today_iso


def _ingest_ftm_exclusions(url: str, source_tag: str, out_path: Path) -> int:
    """Stream FollowTheMoney JSONL (entities + linked Sanction objects) into a clean Parquet table."""
    today_iso = datetime.now(UTC).strftime("%Y-%m-%d")
    entities: dict[str, dict[str, Any]] = {}
    sanctions_by_ent: dict[str, list[dict[str, Any]]] = defaultdict(list)

    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            schema = str(obj.get("schema") or "")
            props = obj.get("properties") or {}
            if schema == "Sanction":
                ent_ids = props.get("entity") or []
                sanc_rec = {
                    "authority": "; ".join(props.get("authority") or [])[:160] or None,
                    "program": "; ".join(props.get("program") or [])[:160] or None,
                    "reason": "; ".join(props.get("reason") or props.get("provisions") or [])[:240] or None,
                    "start_date": _clean_date((props.get("startDate") or props.get("listingDate") or [None])[0]),
                    "end_date": _clean_date((props.get("endDate") or [None])[0]),
                }
                for eid in ent_ids:
                    sanctions_by_ent[str(eid)].append(sanc_rec)
            elif schema in ("LegalEntity", "Company", "Organization", "Person", "PublicBody"):
                eid = str(obj.get("id") or "")
                names = props.get("name") or []
                primary_name = str(obj.get("caption") or (names[0] if names else "")).strip()
                ueis = [str(u).strip().upper() for u in (props.get("uniqueEntityId") or []) if str(u).strip()]
                cages = [
                    str(c).strip().upper()
                    for c in (props.get("cageCode") or props.get("registrationNumber") or [])
                    if str(c).strip()
                ]
                addrs = props.get("address") or []
                addr_str = str(addrs[0])[:240] if addrs else None
                state, zip5 = _extract_state_zip(addr_str)
                countries = [str(c).upper() for c in (props.get("country") or []) if str(c).strip()]
                entities[eid] = {
                    "source": source_tag,
                    "entity_schema": schema,
                    "name": primary_name[:240],
                    "name_norm": norm_exclusion_name(primary_name),
                    "aliases_csv": " | ".join(str(a) for a in (props.get("alias") or [])[:5])[:240] or None,
                    "uei": ueis[0] if ueis else None,
                    "cage_code": cages[0][:16] if cages else None,
                    "country": countries[0][:8] if countries else None,
                    "address": addr_str,
                    "state": state,
                    "zip5": zip5,
                    "notes": "; ".join(str(n) for n in (props.get("notes") or [])[:2])[:240] or None,
                }

    rows: list[dict[str, Any]] = []
    for eid, ent in entities.items():
        sancs = sanctions_by_ent.get(eid) or [
            {"authority": None, "program": None, "reason": None, "start_date": None, "end_date": None}
        ]
        for s in sancs:
            rows.append(
                {
                    **ent,
                    "authority": s["authority"],
                    "program": s["program"],
                    "reason": s["reason"],
                    "start_date": s["start_date"],
                    "end_date": s["end_date"],
                    "is_active": _is_active_date(s["end_date"], today_iso),
                }
            )

    table = pa.Table.from_pylist(rows)
    write_arrow_sorted_zstd_parquet(table, out_path, order_by="name_norm")
    return len(rows)


def ingest_hhs_leie(out_path: Path = EXCLUSIONS_DIR / "hhs_leie_exclusions.parquet") -> int:
    """Download and materialize US Public Domain HHS-OIG LEIE (`UPDATED.csv`)."""
    req = urllib.request.Request(HHS_LEIE_URL, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        bus = (r.get("BUSNAME") or "").strip()
        if bus:
            name = bus
            is_bus = True
        else:
            name = " ".join(p for p in ((r.get("FIRSTNAME") or "").strip(), (r.get("MIDNAME") or "").strip(), (r.get("LASTNAME") or "").strip()) if p)
            is_bus = False
        if not name:
            continue
        excl_date = _clean_date(r.get("EXCLDATE"))
        rein_date = _clean_date(r.get("REINDATE"))
        zip_raw = re.sub(r"[^0-9]", "", str(r.get("ZIP") or ""))
        rows.append(
            {
                "source": "HHS_OIG_LEIE",
                "is_business": is_bus,
                "name": name[:240],
                "name_norm": norm_exclusion_name(name),
                "general_category": (r.get("GENERAL") or "").strip()[:80] or None,
                "specialty": (r.get("SPECIALTY") or "").strip()[:80] or None,
                "npi": (r.get("NPI") or "").strip() if (r.get("NPI") or "").strip() not in ("", "0000000000") else None,
                "address": (r.get("ADDRESS") or "").strip()[:200] or None,
                "city": (r.get("CITY") or "").strip().upper()[:80] or None,
                "state": (r.get("STATE") or "").strip().upper()[:4] or None,
                "zip5": zip_raw[:5] if len(zip_raw) >= 5 else None,
                "excl_type": (r.get("EXCLTYPE") or "").strip()[:32] or None,
                "start_date": excl_date,
                "end_date": rein_date,
                "is_active": rein_date is None,
            }
        )
    table = pa.Table.from_pylist(rows)
    write_arrow_sorted_zstd_parquet(table, out_path, order_by="name_norm")
    return len(rows)


def ingest_ofac_sdn(out_path: Path = EXCLUSIONS_DIR / "ofac_sdn.parquet") -> int:
    """Download and materialize US Treasury OFAC SDN list (`sdn.csv`)."""
    req = urllib.request.Request(OFAC_SDN_URL, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    rows: list[dict[str, Any]] = []
    for rec in csv.reader(io.StringIO(text)):
        if len(rec) < 4:
            continue
        ent_num = rec[0].strip()
        name = rec[1].strip()
        if not name or name == "-0-":
            continue
        sdn_type = rec[2].strip() if rec[2].strip() != "-0-" else "entity"
        program = rec[3].strip() if rec[3].strip() != "-0-" else None
        remarks = rec[11].strip()[:240] if len(rec) > 11 and rec[11].strip() != "-0-" else None
        rows.append(
            {
                "source": "OFAC_SDN",
                "ent_num": ent_num,
                "name": name[:240],
                "name_norm": norm_exclusion_name(name),
                "sdn_type": sdn_type[:40],
                "program": program[:120] if program else None,
                "remarks": remarks,
                "is_active": True,
            }
        )
    table = pa.Table.from_pylist(rows)
    write_arrow_sorted_zstd_parquet(table, out_path, order_by="name_norm")
    return len(rows)


def ingest_all_exclusions(out_dir: Path = EXCLUSIONS_DIR) -> dict[str, int]:
    """Ingest all four public exclusion / debarment registries into `data/parquet/exclusions/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "sam_exclusions": _ingest_ftm_exclusions(SAM_FTM_URL, "SAM_EXCLUSIONS", out_dir / "sam_exclusions.parquet"),
        "worldbank_debarred": _ingest_ftm_exclusions(
            WB_FTM_URL, "WORLDBANK_DEBARRED", out_dir / "worldbank_debarred.parquet"
        ),
        "hhs_leie_exclusions": ingest_hhs_leie(out_dir / "hhs_leie_exclusions.parquet"),
        "ofac_sdn": ingest_ofac_sdn(out_dir / "ofac_sdn.parquet"),
    }
    return counts


if __name__ == "__main__":
    summary = ingest_all_exclusions()
    print("Ingested public exclusion/debarment registries:", json.dumps(summary, indent=2))
