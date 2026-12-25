"""Zero-CAPTCHA State Corporate Registry & FEI/EIN Traceability Ingester (Fenced Local).

Ingests official, keyless state corporate entity & officer records from:
  1. Florida Sunbiz Public SFTP (`sftp.floridados.gov`, 1,440-byte fixed-width quarterly
     `cordata.zip` via `bsdtar`/`unzip` Deflate64, containing self-reported federal `FEI/EIN`,
     registered agent, and up to 6 officers). If Florida DOS VShell reports `No Virtual Roots`
     or SFTP unavailability, logs `UNSCREENED_ARTIFACT_GAP` rather than scraping Cloudflare-403
     `sunbiz.org`.
  2. Six verified zero-CAPTCHA Socrata (`SODA`) Open Data APIs:
     - `PA` (`data.pa.gov/resource/xvd7-5r2c.json`) — Public Domain; entity + officers/parties
     - `NY` (`data.ny.gov/resource/n9v6-gdp6.json`) — Active entities + DOS process name/address
     - `CO` (`data.colorado.gov/resource/4ykn-tg5h.json`) — Public Domain; entity master
     - `CT` (`data.ct.gov/resource/n7gp-d28j.json` + `ka36-64k6.json`) — Master + Principals
     - `OR` (`data.oregon.gov/resource/tckn-sxa6.json`) — Entities + associated names/roles
     - `TX` (`data.texas.gov/resource/9cir-efmm.json`) — Comptroller active franchise taxpayers

All outputs live strictly under `data/parquet/state_registries/` and are fenced out of
public Hugging Face exports (`export_hf.py`) because several state portals omit explicit
redistribution licenses (`NY`, `CT`, `OR`, `TX`, `FL`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet
from ingest.sam_public_v2 import normalize_org_name_py

STATE_REGISTRIES_DIR = PARQUET_DIR / "state_registries"

# Official Florida DOS public SFTP credentials (published by FL Division of Corporations)
FL_SFTP_HOST = "sftp.floridados.gov"
FL_SFTP_PORT = 22
FL_SFTP_USER = "Public"
FL_SFTP_PASS = "PubAccess1845!"
FL_CORDATA_CANDIDATE_PATHS = (
    "/Public/doc/quarterly/cor/cordata.zip",
    "doc/quarterly/cor/cordata.zip",
    "/Public/doc/Quarterly/Cor/cordata.zip",
    "doc/Quarterly/Cor/cordata.zip",
)
FL_HTTPS_BASE = "https://sftp.floridados.gov"
FL_EXPECTED_SHARDS = tuple(f"cordata{i}.txt" for i in range(10))

SOCRATA_ENDPOINTS: dict[str, dict[str, str]] = {
    "PA": {
        "url": "https://data.pa.gov/resource/xvd7-5r2c.json",
        "name_col": "business_name",
        "license": "PUBLIC_DOMAIN_PA",
        "source": "data.pa.gov/xvd7-5r2c",
    },
    "NY": {
        "url": "https://data.ny.gov/resource/n9v6-gdp6.json",
        "name_col": "current_entity_name",
        "license": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
        "source": "data.ny.gov/n9v6-gdp6",
    },
    "CO": {
        "url": "https://data.colorado.gov/resource/4ykn-tg5h.json",
        "name_col": "entityname",
        "license": "PUBLIC_DOMAIN_CO",
        "source": "data.colorado.gov/4ykn-tg5h",
    },
    "CT_MASTER": {
        "url": "https://data.ct.gov/resource/n7gp-d28j.json",
        "name_col": "name",
        "license": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
        "source": "data.ct.gov/n7gp-d28j",
    },
    "CT_PRINCIPALS": {
        "url": "https://data.ct.gov/resource/ka36-64k6.json",
        "name_col": "business_id",
        "license": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
        "source": "data.ct.gov/ka36-64k6",
    },
    "OR": {
        "url": "https://data.oregon.gov/resource/tckn-sxa6.json",
        "name_col": "business_name",
        "license": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
        "source": "data.oregon.gov/tckn-sxa6",
    },
    "TX": {
        "url": "https://data.texas.gov/resource/9cir-efmm.json",
        "name_col": "taxpayer_name",
        "license": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
        "source": "data.texas.gov/9cir-efmm",
    },
}

STATE_ENTITY_SCHEMA = pa.schema(
    [
        ("state", pa.string()),
        ("entity_id", pa.string()),
        ("entity_name", pa.string()),
        ("entity_name_norm", pa.string()),
        ("status", pa.string()),
        ("is_active", pa.bool_()),
        ("entity_type", pa.string()),
        ("formed_date", pa.string()),
        ("status_date", pa.string()),
        ("fei_ein", pa.string()),
        ("jurisdiction", pa.string()),
        ("phy_address_1", pa.string()),
        ("phy_city", pa.string()),
        ("phy_state", pa.string()),
        ("phy_zip5", pa.string()),
        ("phy_addr_norm", pa.string()),
        ("mail_address", pa.string()),
        ("registered_agent_name", pa.string()),
        ("registered_agent_name_norm", pa.string()),
        ("registered_agent_addr_norm", pa.string()),
        ("license_tag", pa.string()),
        ("source_dataset", pa.string()),
        ("fetched_at", pa.string()),
    ]
)

STATE_OFFICER_SCHEMA = pa.schema(
    [
        ("state", pa.string()),
        ("entity_id", pa.string()),
        ("entity_name", pa.string()),
        ("entity_name_norm", pa.string()),
        ("role", pa.string()),
        ("person_or_agent_name", pa.string()),
        ("person_or_agent_name_norm", pa.string()),
        ("address_line1", pa.string()),
        ("city", pa.string()),
        ("state_addr", pa.string()),
        ("zip5", pa.string()),
        ("addr_norm", pa.string()),
        ("source_dataset", pa.string()),
        ("fetched_at", pa.string()),
    ]
)


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _clean_zip5(val: Any) -> str | None:
    if not val:
        return None
    digits = re.sub(r"[^0-9]", "", str(val))
    return digits[:5] if len(digits) >= 5 else (digits or None)


def _clean_ein(val: Any) -> str | None:
    if not val:
        return None
    digits = re.sub(r"[^0-9]", "", str(val))
    if len(digits) == 9 and digits != "000000000":
        return digits
    return None


def _norm_person(val: str | None) -> str | None:
    if not val:
        return None
    cleaned = re.sub(r"[^A-Z0-9 ]", " ", val.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def _norm_addr(line1: str | None, city: str | None, state: str | None, zip5: str | None) -> str | None:
    if not line1 or not line1.strip():
        return None
    l1 = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", line1.upper())).strip()
    c = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", (city or "").upper())).strip()
    st = (state or "").strip().upper()[:2]
    z = _clean_zip5(zip5) or ""
    return f"{l1}|{c}|{st}|{z}"


def _parse_mmddyyyy(raw: str | None) -> str | None:
    s = _clean_str(raw)
    if not s or len(s) != 8 or not s.isdigit():
        return None
    mm, dd, yyyy = s[0:2], s[2:4], s[4:8]
    if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31 and 1800 <= int(yyyy) <= 2100:
        return f"{yyyy}-{mm}-{dd}"
    return None


# ---------------------------------------------------------------------------
# 1. Florida Sunbiz 1,440-byte fixed-width parser (verified 1-based offsets)
# ---------------------------------------------------------------------------

def parse_fl_cordata_line(
    line: str,
    *,
    fetched_at: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse one 1,440-character Florida Division of Corporations quarterly `cordata` line.

    1-based verified byte offsets (Latin-1):
      - 1–12:    Document number (`entity_id`)
      - 13–204:  Corporate name
      - 205:     Status (`A` or `I`)
      - 206–220: Filing type (`DOMP`, `DOMNP`, `FLAL`, `FORP`, ...)
      - 221–262: Principal address line 1
      - 305–332: Principal city
      - 333–334: Principal state
      - 335–344: Principal ZIP
      - 347–472: Mailing address block
      - 473–480: File date (`MMDDYYYY`)
      - 481–494: Federal Employer Identification Number (`FEI/EIN`)
      - 496–503: Last transaction date (`MMDDYYYY`)
      - 504–505: State/country of origin
      - 545–586: Registered agent name
      - 588–629: Registered agent address
      - 630–657: Registered agent city
      - 658–659: Registered agent state
      - 660–668: Registered agent ZIP
      - 669–1436: 6 Officer blocks × 128 bytes each:
          +0..4 title, +4..5 type, +5..47 name, +47..89 addr, +89..117 city, +117..119 st, +119..128 zip
    """
    raw = line.rstrip("\r\n")
    if len(raw) != 1440:
        raise ValueError(f"Expected 1,440-byte Florida cordata line, got {len(raw)} bytes")

    ts = fetched_at or datetime.now(UTC).isoformat()
    doc_num = _clean_str(raw[0:12]) or ""
    name = _clean_str(raw[12:204]) or ""
    name_norm = normalize_org_name_py(name)
    status = _clean_str(raw[204:205]) or ""
    entity_type = _clean_str(raw[205:220])
    phy_addr1 = _clean_str(raw[220:262])
    phy_city = _clean_str(raw[304:332])
    phy_state = _clean_str(raw[332:334])
    phy_zip5 = _clean_zip5(raw[334:344])
    mail_addr = _clean_str(raw[346:472])
    formed_date = _parse_mmddyyyy(raw[472:480])
    fei_ein = _clean_ein(raw[480:494])
    status_date = _parse_mmddyyyy(raw[495:503])
    jurisdiction = _clean_str(raw[503:505])

    ra_name = _clean_str(raw[544:586])
    ra_addr1 = _clean_str(raw[587:629])
    ra_city = _clean_str(raw[629:657])
    ra_state = _clean_str(raw[657:659])
    ra_zip5 = _clean_zip5(raw[659:668])
    ra_addr_norm = _norm_addr(ra_addr1, ra_city, ra_state, ra_zip5)

    entity_row = {
        "state": "FL",
        "entity_id": doc_num,
        "entity_name": name,
        "entity_name_norm": name_norm,
        "status": status,
        "is_active": status.upper() == "A",
        "entity_type": entity_type,
        "formed_date": formed_date,
        "status_date": status_date,
        "fei_ein": fei_ein,
        "jurisdiction": jurisdiction,
        "phy_address_1": phy_addr1,
        "phy_city": phy_city,
        "phy_state": phy_state,
        "phy_zip5": phy_zip5,
        "phy_addr_norm": _norm_addr(phy_addr1, phy_city, phy_state, phy_zip5),
        "mail_address": mail_addr,
        "registered_agent_name": ra_name,
        "registered_agent_name_norm": _norm_person(ra_name),
        "registered_agent_addr_norm": ra_addr_norm,
        "license_tag": "FL_SUNBIZ_PUBLIC_AS_IS",
        "source_dataset": "sftp.floridados.gov/cordata.zip",
        "fetched_at": ts,
    }

    officers: list[dict[str, Any]] = []
    if ra_name:
        officers.append(
            {
                "state": "FL",
                "entity_id": doc_num,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "role": "REGISTERED_AGENT",
                "person_or_agent_name": ra_name,
                "person_or_agent_name_norm": _norm_person(ra_name),
                "address_line1": ra_addr1,
                "city": ra_city,
                "state_addr": ra_state,
                "zip5": ra_zip5,
                "addr_norm": ra_addr_norm,
                "source_dataset": "sftp.floridados.gov/cordata.zip",
                "fetched_at": ts,
            }
        )

    for idx in range(6):
        base = 668 + idx * 128
        block = raw[base : base + 128]
        title = _clean_str(block[0:4])
        off_name = _clean_str(block[5:47])
        if not off_name:
            continue
        off_addr1 = _clean_str(block[47:89])
        off_city = _clean_str(block[89:117])
        off_state = _clean_str(block[117:119])
        off_zip5 = _clean_zip5(block[119:128])
        officers.append(
            {
                "state": "FL",
                "entity_id": doc_num,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "role": title or f"OFFICER_{idx + 1}",
                "person_or_agent_name": off_name,
                "person_or_agent_name_norm": _norm_person(off_name),
                "address_line1": off_addr1,
                "city": off_city,
                "state_addr": off_state,
                "zip5": off_zip5,
                "addr_norm": _norm_addr(off_addr1, off_city, off_state, off_zip5),
                "source_dataset": "sftp.floridados.gov/cordata.zip",
                "fetched_at": ts,
            }
        )

    return entity_row, officers


def stream_parse_fl_cordata_zip(
    zip_path: Path,
    *,
    target_eins: set[str] | None = None,
    target_names_norm: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream-filter a Florida `cordata.zip` (supports Deflate64 via `bsdtar -xOf`)."""
    entities: list[dict[str, Any]] = []
    officers: list[dict[str, Any]] = []
    ts = datetime.now(UTC).isoformat()

    bsdtar = shutil.which("bsdtar")
    unzip_bin = shutil.which("unzip")
    if bsdtar:
        cmd = [bsdtar, "-xOf", str(zip_path)]
    elif unzip_bin:
        cmd = [unzip_bin, "-p", str(zip_path)]
    else:
        raise RuntimeError("Neither bsdtar nor unzip found for Deflate64 Florida cordata.zip extraction")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        for raw_bytes in proc.stdout:
            line = raw_bytes.decode("latin-1").rstrip("\r\n")
            if len(line) != 1440:
                continue
            if target_eins or target_names_norm:
                ein_cand = _clean_ein(line[480:494])
                name_cand = normalize_org_name_py(line[12:204])
                hit_ein = bool(target_eins and ein_cand and ein_cand in target_eins)
                hit_name = bool(target_names_norm and name_cand and name_cand in target_names_norm)
                if not (hit_ein or hit_name):
                    continue
            ent, offs = parse_fl_cordata_line(line, fetched_at=ts)
            entities.append(ent)
            officers.extend(offs)
    finally:
        proc.stdout.close()
        proc.wait()
    return entities, officers


def probe_fl_sunbiz_sftp(timeout_sec: int = 12) -> dict[str, Any]:
    """Check whether Florida DOS SFTP (`Public` virtual root) or VShell HTTPS portal is mounted.

    Tries lowercase and mixed-case chroot paths (`/Public/doc/quarterly/cor/cordata.zip`,
    `doc/quarterly/cor/cordata.zip`, etc.), plus VShell HTTPS Data Access Portal fallback
    (`https://sftp.floridados.gov`), logging `UNSCREENED_ARTIFACT_GAP (FL_SFTP_NO_VIRTUAL_ROOTS)`
    cleanly whenever the backend SMB share is offline.
    """
    sftp_detail = ""
    try:
        import paramiko

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(
            FL_SFTP_HOST,
            FL_SFTP_PORT,
            username=FL_SFTP_USER,
            password=FL_SFTP_PASS,
            timeout=timeout_sec,
            look_for_keys=False,
            allow_agent=False,
        )
        try:
            sftp = client.open_sftp()
            for cand in FL_CORDATA_CANDIDATE_PATHS:
                try:
                    stat = sftp.stat(cand)
                    sftp.close()
                    client.close()
                    return {
                        "state": "FL",
                        "status": "AVAILABLE",
                        "transport": "sftp",
                        "remote_path": cand,
                        "expected_shards": list(FL_EXPECTED_SHARDS),
                        "size_bytes": int(stat.st_size or 0),
                    }
                except OSError:
                    continue
            sftp.close()
            client.close()
            sftp_detail = "SFTP connected but cordata.zip not found in candidate quarterly paths"
        except Exception as exc:
            client.close()
            sftp_detail = str(exc)[:200]
    except Exception as exc:
        sftp_detail = str(exc)[:200]

    # Secondary fallback: VanDyke VShell HTTPS Data Access Portal (same official Public credentials)
    https_detail = ""
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as hclient:
            for cand in FL_CORDATA_CANDIDATE_PATHS:
                url = f"{FL_HTTPS_BASE}/{cand.lstrip('/')}"
                resp = hclient.head(url, auth=(FL_SFTP_USER, FL_SFTP_PASS))
                if resp.status_code == 200:
                    return {
                        "state": "FL",
                        "status": "AVAILABLE",
                        "transport": "https_vshell",
                        "remote_path": cand,
                        "url": url,
                        "expected_shards": list(FL_EXPECTED_SHARDS),
                        "size_bytes": int(resp.headers.get("content-length") or 0),
                    }
                if resp.status_code == 550 or "No Virtual Roots" in resp.text:
                    https_detail = "VShell HTTPS 550 No Virtual Roots (SMB share temporarily unmounted)"
                    break
                https_detail = f"VShell HTTPS HTTP {resp.status_code}"
    except httpx.HTTPError as exc:
        https_detail = f"HTTPS fallback error: {type(exc).__name__}"

    return {
        "state": "FL",
        "status": "UNSCREENED_ARTIFACT_GAP",
        "reason": "FL_SFTP_NO_VIRTUAL_ROOTS",
        "sftp_detail": sftp_detail,
        "https_detail": https_detail,
        "daily_delta_template": "doc/cor/YYYYMMDDc.txt",
        "expected_shards": list(FL_EXPECTED_SHARDS),
    }


def build_fl_daily_delta_path(yyyymmdd: str) -> str:
    """Return the official Florida DOS daily delta file path (`doc/cor/YYYYMMDDc.txt`)."""
    digits = re.sub(r"[^0-9]", "", yyyymmdd)
    if len(digits) != 8:
        raise ValueError(f"Expected YYYYMMDD date, got {yyyymmdd!r}")
    return f"doc/cor/{digits}c.txt"


# ---------------------------------------------------------------------------
# 2. Zero-CAPTCHA Socrata (`SODA`) Adapters (PA, NY, CO, CT, OR, TX)
# ---------------------------------------------------------------------------

def _socrata_escape(val: str) -> str:
    return val.replace("'", "''")


def fetch_socrata_paginated(
    client: httpx.Client,
    url: str,
    *,
    where_clause: str | None = None,
    page_size: int = 50000,
    max_rows: int = 50000,
    pause_sec: float = 0.25,
) -> list[dict[str, Any]]:
    """Paginate any Socrata SODA 2.1 endpoint safely via `$limit`, `$offset`, `$order=:id`."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        limit = min(page_size, max_rows - len(rows))
        params: dict[str, Any] = {"$limit": limit, "$offset": offset, "$order": ":id"}
        if where_clause:
            params["$where"] = where_clause
        resp = client.get(url, params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"Socrata HTTP {resp.status_code} on {url}: {resp.text[:250]}")
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < limit:
            break
        offset += len(batch)
        if pause_sec > 0:
            time.sleep(pause_sec)
    return rows


def normalize_socrata_rows(
    state: str,
    raw_rows: list[dict[str, Any]],
    *,
    ct_principals_rows: list[dict[str, Any]] | None = None,
    fetched_at: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize raw Socrata JSON rows for `PA`, `NY`, `CO`, `CT`, `OR`, `TX` into unified tables."""
    ts = fetched_at or datetime.now(UTC).isoformat()
    entities_by_id: dict[str, dict[str, Any]] = {}
    officers: list[dict[str, Any]] = []
    st = state.upper()

    if st == "PA":
        meta = SOCRATA_ENDPOINTS["PA"]
        for r in raw_rows:
            eid = _clean_str(r.get("filing_number")) or ""
            name = _clean_str(r.get("business_name")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            addr1 = _clean_str(r.get("address_line1"))
            city = _clean_str(r.get("city"))
            st_addr = _clean_str(r.get("state"))
            zip5 = _clean_zip5(r.get("zip"))
            addr_norm = _norm_addr(addr1, city, st_addr, zip5)
            if eid not in entities_by_id:
                entities_by_id[eid] = {
                    "state": "PA",
                    "entity_id": eid,
                    "entity_name": name,
                    "entity_name_norm": name_norm,
                    "status": "ACTIVE_OR_FILED",
                    "is_active": True,
                    "entity_type": _clean_str(r.get("typeofbusinessregistration")),
                    "formed_date": _clean_str(r.get("creationdate")),
                    "status_date": None,
                    "fei_ein": None,
                    "jurisdiction": "PA",
                    "phy_address_1": addr1,
                    "phy_city": city,
                    "phy_state": st_addr,
                    "phy_zip5": zip5,
                    "phy_addr_norm": addr_norm,
                    "mail_address": None,
                    "registered_agent_name": None,
                    "registered_agent_name_norm": None,
                    "registered_agent_addr_norm": None,
                    "license_tag": meta["license"],
                    "source_dataset": meta["source"],
                    "fetched_at": ts,
                }
            fn = _clean_str(r.get("first_name")) or ""
            ln = _clean_str(r.get("last_name")) or ""
            person = f"{fn} {ln}".strip()
            role = _clean_str(r.get("party_type")) or "PARTY"
            if person:
                officers.append(
                    {
                        "state": "PA",
                        "entity_id": eid,
                        "entity_name": name,
                        "entity_name_norm": name_norm,
                        "role": role,
                        "person_or_agent_name": person,
                        "person_or_agent_name_norm": _norm_person(person),
                        "address_line1": addr1,
                        "city": city,
                        "state_addr": st_addr,
                        "zip5": zip5,
                        "addr_norm": addr_norm,
                        "source_dataset": meta["source"],
                        "fetched_at": ts,
                    }
                )
                if "AGENT" in role.upper() or "OFFICE" in role.upper():
                    entities_by_id[eid]["registered_agent_name"] = person
                    entities_by_id[eid]["registered_agent_name_norm"] = _norm_person(person)
                    entities_by_id[eid]["registered_agent_addr_norm"] = addr_norm

    elif st == "NY":
        meta = SOCRATA_ENDPOINTS["NY"]
        for r in raw_rows:
            eid = _clean_str(r.get("dos_id")) or ""
            name = _clean_str(r.get("current_entity_name")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            p_name = _clean_str(r.get("dos_process_name"))
            p_addr1 = _clean_str(r.get("dos_process_address_1"))
            p_city = _clean_str(r.get("dos_process_city"))
            p_state = _clean_str(r.get("dos_process_state"))
            p_zip5 = _clean_zip5(r.get("dos_process_zip"))
            p_addr_norm = _norm_addr(p_addr1, p_city, p_state, p_zip5)

            ra_name = _clean_str(r.get("registered_agent_name")) or p_name
            ceo_name = _clean_str(r.get("ceo_name"))

            entities_by_id[eid] = {
                "state": "NY",
                "entity_id": eid,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "status": "ACTIVE",
                "is_active": True,
                "entity_type": _clean_str(r.get("entity_type")),
                "formed_date": _clean_str(r.get("initial_dos_filing_date")),
                "status_date": None,
                "fei_ein": None,
                "jurisdiction": _clean_str(r.get("jurisdiction")),
                "phy_address_1": p_addr1,
                "phy_city": p_city,
                "phy_state": p_state,
                "phy_zip5": p_zip5,
                "phy_addr_norm": p_addr_norm,
                "mail_address": None,
                "registered_agent_name": ra_name,
                "registered_agent_name_norm": _norm_person(ra_name),
                "registered_agent_addr_norm": p_addr_norm,
                "license_tag": meta["license"],
                "source_dataset": meta["source"],
                "fetched_at": ts,
            }
            if p_name:
                officers.append(
                    {
                        "state": "NY",
                        "entity_id": eid,
                        "entity_name": name,
                        "entity_name_norm": name_norm,
                        "role": "DOS_PROCESS_AGENT",
                        "person_or_agent_name": p_name,
                        "person_or_agent_name_norm": _norm_person(p_name),
                        "address_line1": p_addr1,
                        "city": p_city,
                        "state_addr": p_state,
                        "zip5": p_zip5,
                        "addr_norm": p_addr_norm,
                        "source_dataset": meta["source"],
                        "fetched_at": ts,
                    }
                )
            if ceo_name:
                officers.append(
                    {
                        "state": "NY",
                        "entity_id": eid,
                        "entity_name": name,
                        "entity_name_norm": name_norm,
                        "role": "CEO",
                        "person_or_agent_name": ceo_name,
                        "person_or_agent_name_norm": _norm_person(ceo_name),
                        "address_line1": _clean_str(r.get("ceo_address_1")),
                        "city": _clean_str(r.get("ceo_city")),
                        "state_addr": _clean_str(r.get("ceo_state")),
                        "zip5": _clean_zip5(r.get("ceo_zip")),
                        "addr_norm": _norm_addr(
                            _clean_str(r.get("ceo_address_1")),
                            _clean_str(r.get("ceo_city")),
                            _clean_str(r.get("ceo_state")),
                            _clean_zip5(r.get("ceo_zip")),
                        ),
                        "source_dataset": meta["source"],
                        "fetched_at": ts,
                    }
                )

    elif st == "CO":
        meta = SOCRATA_ENDPOINTS["CO"]
        for r in raw_rows:
            eid = _clean_str(r.get("entityid")) or ""
            name = _clean_str(r.get("entityname")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            status = _clean_str(r.get("entitystatus")) or ""
            addr1 = _clean_str(r.get("principaladdress1"))
            city = _clean_str(r.get("principalcity"))
            st_addr = _clean_str(r.get("principalstate"))
            zip5 = _clean_zip5(r.get("principalzipcode"))
            ra_first = _clean_str(r.get("agentfirstname")) or ""
            ra_last = _clean_str(r.get("agentlastname")) or ""
            ra_org = _clean_str(r.get("agentorganizationname")) or ""
            ra_name = ra_org or f"{ra_first} {ra_last}".strip() or None
            ra_addr_norm = _norm_addr(
                _clean_str(r.get("agentprincipaladdress1")),
                _clean_str(r.get("agentprincipalcity")),
                _clean_str(r.get("agentprincipalstate")),
                _clean_zip5(r.get("agentprincipalzipcode")),
            )
            entities_by_id[eid] = {
                "state": "CO",
                "entity_id": eid,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "status": status,
                "is_active": "GOOD STANDING" in status.upper() or "ACTIVE" in status.upper(),
                "entity_type": _clean_str(r.get("entitytype")),
                "formed_date": _clean_str(r.get("entityformdate")),
                "status_date": None,
                "fei_ein": None,
                "jurisdiction": _clean_str(r.get("jurisdictonofformation")),
                "phy_address_1": addr1,
                "phy_city": city,
                "phy_state": st_addr,
                "phy_zip5": zip5,
                "phy_addr_norm": _norm_addr(addr1, city, st_addr, zip5),
                "mail_address": _clean_str(r.get("mailingaddress1")),
                "registered_agent_name": ra_name,
                "registered_agent_name_norm": _norm_person(ra_name),
                "registered_agent_addr_norm": ra_addr_norm,
                "license_tag": meta["license"],
                "source_dataset": meta["source"],
                "fetched_at": ts,
            }
            if ra_name:
                officers.append(
                    {
                        "state": "CO",
                        "entity_id": eid,
                        "entity_name": name,
                        "entity_name_norm": name_norm,
                        "role": "REGISTERED_AGENT",
                        "person_or_agent_name": ra_name,
                        "person_or_agent_name_norm": _norm_person(ra_name),
                        "address_line1": _clean_str(r.get("agentprincipaladdress1")),
                        "city": _clean_str(r.get("agentprincipalcity")),
                        "state_addr": _clean_str(r.get("agentprincipalstate")),
                        "zip5": _clean_zip5(r.get("agentprincipalzipcode")),
                        "addr_norm": ra_addr_norm,
                        "source_dataset": meta["source"],
                        "fetched_at": ts,
                    }
                )

    elif st == "CT":
        meta_m = SOCRATA_ENDPOINTS["CT_MASTER"]
        meta_p = SOCRATA_ENDPOINTS["CT_PRINCIPALS"]
        for r in raw_rows:
            eid = _clean_str(r.get("id")) or _clean_str(r.get("accountnumber")) or ""
            name = _clean_str(r.get("name")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            status = _clean_str(r.get("status")) or ""
            entities_by_id[eid] = {
                "state": "CT",
                "entity_id": eid,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "status": status,
                "is_active": "ACTIVE" in status.upper(),
                "entity_type": None,
                "formed_date": _clean_str(r.get("date_registration")),
                "status_date": None,
                "fei_ein": None,
                "jurisdiction": "CT",
                "phy_address_1": _clean_str(r.get("billingstreet")),
                "phy_city": _clean_str(r.get("billingcity")),
                "phy_state": _clean_str(r.get("billingstate")),
                "phy_zip5": _clean_zip5(r.get("billingpostalcode")),
                "phy_addr_norm": _norm_addr(
                    _clean_str(r.get("billingstreet")),
                    _clean_str(r.get("billingcity")),
                    _clean_str(r.get("billingstate")),
                    _clean_zip5(r.get("billingpostalcode")),
                ),
                "mail_address": _clean_str(r.get("mailing_address")),
                "registered_agent_name": None,
                "registered_agent_name_norm": None,
                "registered_agent_addr_norm": None,
                "license_tag": meta_m["license"],
                "source_dataset": meta_m["source"],
                "fetched_at": ts,
            }
        for pr in ct_principals_rows or []:
            bid = _clean_str(pr.get("business_id")) or ""
            ent = entities_by_id.get(bid)
            if not ent:
                continue
            person = _clean_str(pr.get("name__c")) or (
                f"{_clean_str(pr.get('firstname')) or ''} {_clean_str(pr.get('lastname')) or ''}".strip()
            )
            if not person:
                continue
            addr1 = _clean_str(pr.get("business_street_address_1")) or _clean_str(pr.get("residence_street_address_1"))
            city = _clean_str(pr.get("business_city")) or _clean_str(pr.get("residence_city"))
            st_addr = _clean_str(pr.get("business_state")) or _clean_str(pr.get("residence_state"))
            zip5 = _clean_zip5(pr.get("business_zip_code") or pr.get("residence_zip_code"))
            officers.append(
                {
                    "state": "CT",
                    "entity_id": bid,
                    "entity_name": ent["entity_name"],
                    "entity_name_norm": ent["entity_name_norm"],
                    "role": _clean_str(pr.get("designation")) or "PRINCIPAL",
                    "person_or_agent_name": person,
                    "person_or_agent_name_norm": _norm_person(person),
                    "address_line1": addr1,
                    "city": city,
                    "state_addr": st_addr,
                    "zip5": zip5,
                    "addr_norm": _norm_addr(addr1, city, st_addr, zip5),
                    "source_dataset": meta_p["source"],
                    "fetched_at": ts,
                }
            )

    elif st == "OR":
        meta = SOCRATA_ENDPOINTS["OR"]
        for r in raw_rows:
            eid = _clean_str(r.get("registry_number")) or ""
            name = _clean_str(r.get("business_name")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            addr1 = _clean_str(r.get("address"))
            city = _clean_str(r.get("city"))
            st_addr = _clean_str(r.get("state"))
            zip5 = _clean_zip5(r.get("zip"))
            addr_norm = _norm_addr(addr1, city, st_addr, zip5)
            assoc_type = _clean_str(r.get("associated_name_type")) or ""
            if eid not in entities_by_id:
                entities_by_id[eid] = {
                    "state": "OR",
                    "entity_id": eid,
                    "entity_name": name,
                    "entity_name_norm": name_norm,
                    "status": "ACTIVE",
                    "is_active": True,
                    "entity_type": _clean_str(r.get("entity_type")),
                    "formed_date": _clean_str(r.get("registry_date")),
                    "status_date": None,
                    "fei_ein": None,
                    "jurisdiction": _clean_str(r.get("jurisdiction")),
                    "phy_address_1": addr1,
                    "phy_city": city,
                    "phy_state": st_addr,
                    "phy_zip5": zip5,
                    "phy_addr_norm": addr_norm,
                    "mail_address": None,
                    "registered_agent_name": None,
                    "registered_agent_name_norm": None,
                    "registered_agent_addr_norm": None,
                    "license_tag": meta["license"],
                    "source_dataset": meta["source"],
                    "fetched_at": ts,
                }
            person = _clean_str(r.get("entity_of_record_name")) or (
                f"{_clean_str(r.get('first_name')) or ''} {_clean_str(r.get('last_name')) or ''}".strip()
            )
            if person:
                officers.append(
                    {
                        "state": "OR",
                        "entity_id": eid,
                        "entity_name": name,
                        "entity_name_norm": name_norm,
                        "role": assoc_type or "ASSOCIATED_PARTY",
                        "person_or_agent_name": person,
                        "person_or_agent_name_norm": _norm_person(person),
                        "address_line1": addr1,
                        "city": city,
                        "state_addr": st_addr,
                        "zip5": zip5,
                        "addr_norm": addr_norm,
                        "source_dataset": meta["source"],
                        "fetched_at": ts,
                    }
                )
                if "REGISTERED AGENT" in assoc_type.upper():
                    entities_by_id[eid]["registered_agent_name"] = person
                    entities_by_id[eid]["registered_agent_name_norm"] = _norm_person(person)
                    entities_by_id[eid]["registered_agent_addr_norm"] = addr_norm

    elif st == "TX":
        meta = SOCRATA_ENDPOINTS["TX"]
        for r in raw_rows:
            eid = _clean_str(r.get("taxpayer_number")) or _clean_str(
                r.get("secretary_of_state_sos_or_coa_file_number")
            ) or ""
            name = _clean_str(r.get("taxpayer_name")) or ""
            if not eid or not name:
                continue
            name_norm = normalize_org_name_py(name)
            addr1 = _clean_str(r.get("taxpayer_address"))
            city = _clean_str(r.get("taxpayer_city"))
            st_addr = _clean_str(r.get("taxpayer_state"))
            zip5 = _clean_zip5(r.get("taxpayer_zip"))
            rtb = _clean_str(r.get("right_to_transact_business_code")) or ""
            entities_by_id[eid] = {
                "state": "TX",
                "entity_id": eid,
                "entity_name": name,
                "entity_name_norm": name_norm,
                "status": f"RTB:{rtb}" if rtb else "ACTIVE",
                "is_active": rtb.upper() in ("A", "ACTIVE", ""),
                "entity_type": _clean_str(r.get("taxpayer_organizational_type")),
                "formed_date": _clean_str(r.get("sos_charter_date"))
                or _clean_str(r.get("responsibility_beginning_date")),
                "status_date": _clean_str(r.get("sos_status_date")),
                "fei_ein": None,
                "jurisdiction": "TX",
                "phy_address_1": addr1,
                "phy_city": city,
                "phy_state": st_addr,
                "phy_zip5": zip5,
                "phy_addr_norm": _norm_addr(addr1, city, st_addr, zip5),
                "mail_address": None,
                "registered_agent_name": None,
                "registered_agent_name_norm": None,
                "registered_agent_addr_norm": None,
                "license_tag": meta["license"],
                "source_dataset": meta["source"],
                "fetched_at": ts,
            }

    return list(entities_by_id.values()), officers


def _dedupe_officers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = (
            str(r.get("state") or ""),
            str(r.get("entity_id") or ""),
            str(r.get("role") or ""),
            str(r.get("person_or_agent_name_norm") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def fetch_targeted_state_entities(
    targets_by_state: dict[str, list[str]],
    *,
    timeout_sec: float = 30.0,
    max_rows_per_query: int = 200,
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Query Socrata states (`PA`, `NY`, `CO`, `CT`, `OR`, `TX`) for targeted entity names via SoQL."""
    all_entities: list[dict[str, Any]] = []
    all_officers: list[dict[str, Any]] = []
    status_by_state: dict[str, Any] = {}
    ts = datetime.now(UTC).isoformat()

    with httpx.Client(
        timeout=timeout_sec,
        follow_redirects=True,
        headers={"User-Agent": "NgoAuditsResearch kylebamboo@ngoaudits.org"},
    ) as client:
        for state, raw_names in sorted(targets_by_state.items()):
            st = state.upper()
            if st == "FL":
                status_by_state["FL"] = probe_fl_sunbiz_sftp()
                continue
            key = "CT_MASTER" if st == "CT" else st
            if key not in SOCRATA_ENDPOINTS:
                status_by_state[st] = {"status": "UNSUPPORTED_STATE"}
                continue
            meta = SOCRATA_ENDPOINTS[key]
            name_col = meta["name_col"]

            # Clean unique normalized prefixes for targeted SoQL lookup
            clean_prefixes: list[str] = []
            seen_p: set[str] = set()
            for n in raw_names:
                norm = normalize_org_name_py(n)
                if len(norm) < 4:
                    continue
                # Use first 3 meaningful tokens (max 32 chars) to catch LLC/INC/punctuation variants
                prefix = " ".join(norm.split()[:3])[:32].strip()
                if len(prefix) >= 4 and prefix not in seen_p:
                    seen_p.add(prefix)
                    clean_prefixes.append(prefix)
                # Also emit space-collapsed particle variant (e.g., "MC GILLIAN" -> "MCGILLIAN", "O BRIEN" -> "OBRIEN")
                collapsed = re.sub(r"\b(MC|MAC|O|DE|LA|VAN|VON)\s+([A-Z])", r"\1\2", norm)
                # Also emit wildcard-joined 2-token pattern when original name had punctuation (&, -, /)
                if any(ch in n for ch in "&-/"):
                    toks = collapsed.split()
                    if len(toks) >= 2 and len(toks[0]) >= 3 and len(toks[1]) >= 3:
                        w_pat = f"{toks[0]}%{toks[1]}"[:32]
                        if w_pat not in seen_p:
                            seen_p.add(w_pat)
                            clean_prefixes.append(w_pat)

            state_raw: list[dict[str, Any]] = []
            errors: list[str] = []
            for i in range(0, len(clean_prefixes), batch_size):
                chunk = clean_prefixes[i : i + batch_size]
                clauses = [f"upper({name_col}) like '{_socrata_escape(p)}%'" for p in chunk]
                where_sql = " OR ".join(clauses)
                try:
                    batch = fetch_socrata_paginated(
                        client,
                        meta["url"],
                        where_clause=where_sql,
                        page_size=min(1000, max_rows_per_query * len(chunk)),
                        max_rows=max_rows_per_query * len(chunk),
                        pause_sec=0.15,
                    )
                    state_raw.extend(batch)
                except Exception as exc:
                    errors.append(str(exc)[:200])

            ct_princs: list[dict[str, Any]] = []
            if st == "CT" and state_raw:
                biz_ids = sorted({_clean_str(r.get("id")) for r in state_raw if _clean_str(r.get("id"))})
                for j in range(0, len(biz_ids), 25):
                    id_chunk = biz_ids[j : j + 25]
                    in_list = ",".join(f"'{_socrata_escape(x)}'" for x in id_chunk)
                    try:
                        ct_princs.extend(
                            fetch_socrata_paginated(
                                client,
                                SOCRATA_ENDPOINTS["CT_PRINCIPALS"]["url"],
                                where_clause=f"business_id in ({in_list})",
                                page_size=2000,
                                max_rows=5000,
                                pause_sec=0.15,
                            )
                        )
                    except Exception as exc:
                        errors.append(f"CT_PRINCIPALS: {str(exc)[:160]}")

            ents, offs = normalize_socrata_rows(st, state_raw, ct_principals_rows=ct_princs, fetched_at=ts)
            offs = _dedupe_officers(offs)
            all_entities.extend(ents)
            all_officers.extend(offs)
            status_by_state[st] = {
                "status": "OK" if not errors else "PARTIAL_ERROR",
                "queried_prefixes": len(clean_prefixes),
                "raw_rows": len(state_raw),
                "entities_normalized": len(ents),
                "officers_normalized": len(offs),
                "license_tag": meta["license"],
                "errors": errors[:5],
            }

    return all_entities, _dedupe_officers(all_officers), status_by_state


def write_state_registry_parquets(
    entities: list[dict[str, Any]],
    officers: list[dict[str, Any]],
    *,
    out_dir: Path = STATE_REGISTRIES_DIR,
) -> dict[str, Any]:
    """Write normalized `state_entities.parquet` & `state_entity_officers.parquet` (sorted ZSTD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ent_tmp = out_dir / "_entities_raw.parquet"
    off_tmp = out_dir / "_officers_raw.parquet"
    ent_dst = out_dir / "state_entities.parquet"
    off_dst = out_dir / "state_entity_officers.parquet"

    ent_table = pa.Table.from_pylist(entities, schema=STATE_ENTITY_SCHEMA)
    off_table = pa.Table.from_pylist(officers, schema=STATE_OFFICER_SCHEMA)
    pq.write_table(ent_table, ent_tmp, compression="zstd")
    pq.write_table(off_table, off_tmp, compression="zstd")

    with memory_duckdb() as conn:
        ent_res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=f"""
                SELECT DISTINCT ON (state, entity_id) *
                FROM read_parquet('{str(ent_tmp).replace("'", "''")}')
                ORDER BY state, entity_id, is_active DESC
            """,
            dest_path=ent_dst,
            order_by="state, entity_id",
        )
        off_res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=f"""
                SELECT DISTINCT *
                FROM read_parquet('{str(off_tmp).replace("'", "''")}')
            """,
            dest_path=off_dst,
            order_by="state, person_or_agent_name_norm, entity_id",
        )

    ent_tmp.unlink(missing_ok=True)
    off_tmp.unlink(missing_ok=True)
    return {
        "state_entities_rows": ent_res.row_count,
        "state_entity_officers_rows": off_res.row_count,
        "entities_path": str(ent_dst),
        "officers_path": str(off_dst),
    }


def collect_cohort_targets_by_state(
    *,
    parquet_root: Path = PARQUET_DIR,
    top_n_per_state: int = 35,
) -> dict[str, list[str]]:
    """Collect high-value `Part VII-B` (`>$100k`) contractors and top `FOR_PROFIT` primes in 7 target states."""
    target_states = ("PA", "NY", "CO", "CT", "OR", "TX", "FL")
    targets: dict[str, list[str]] = {st: [] for st in target_states}
    seen: dict[str, set[str]] = {st: set() for st in target_states}

    p7b_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
    dom_p7b = parquet_root / "domestic_cohort" / "irs990_schedules_part7b.parquet"
    if dom_p7b.exists():
        p7b_files.append(dom_p7b)

    sam_path = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"

    with memory_duckdb() as conn:
        # 1. Always include ALL PHDC (231664406) PA contractors first!
        if dom_p7b.exists():
            phdc_rows = conn.execute(
                f"""
                SELECT DISTINCT UPPER(TRIM(COALESCE(contractor_state, 'PA'))) AS st, contractor_name
                FROM read_parquet('{str(dom_p7b).replace("'", "''")}')
                WHERE ein = '231664406' AND contractor_name IS NOT NULL
                """
            ).fetchall()
            for st, cname in phdc_rows:
                st_u = st if st in targets else "PA"
                if cname not in seen[st_u]:
                    seen[st_u].add(cname)
                    targets[st_u].append(cname)

        # 2. Top Part VII-B contractors by dollar volume per target state
        if p7b_files:
            paths_sql = ", ".join(f"'{str(p).replace(chr(39), chr(39)*2)}'" for p in p7b_files)
            rows = conn.execute(
                f"""
                SELECT
                    UPPER(TRIM(contractor_state)) AS st,
                    contractor_name,
                    SUM(COALESCE(compensation_amt, 0.0)) AS tot_comp
                FROM read_parquet([{paths_sql}], union_by_name=true)
                WHERE UPPER(TRIM(COALESCE(contractor_state, ''))) IN ('PA', 'NY', 'CO', 'CT', 'OR', 'TX', 'FL')
                  AND contractor_name IS NOT NULL AND TRIM(contractor_name) <> ''
                GROUP BY 1, 2
                ORDER BY 1, 3 DESC
                """
            ).fetchall()
            for st, cname, _ in rows:
                if len(targets[st]) >= top_n_per_state:
                    continue
                if cname not in seen[st]:
                    seen[st].add(cname)
                    targets[st].append(cname)

        # 3. Top FOR_PROFIT federal primes located in the 7 states via SAM.gov physical state
        if sam_path.exists():
            sam_rows = conn.execute(
                f"""
                SELECT UPPER(TRIM(phy_state)) AS st, legal_name
                FROM read_parquet('{str(sam_path).replace("'", "''")}')
                WHERE UPPER(TRIM(COALESCE(phy_state, ''))) IN ('PA', 'NY', 'CO', 'CT', 'OR', 'TX', 'FL')
                  AND entity_class = 'FOR_PROFIT'
                  AND legal_name IS NOT NULL AND TRIM(legal_name) <> ''
                LIMIT 250
                """
            ).fetchall()
            for st, lname in sam_rows:
                if len(targets[st]) >= top_n_per_state + 15:
                    continue
                if lname not in seen[st]:
                    seen[st].add(lname)
                    targets[st].append(lname)

    return targets


def run_state_registry_traceability_audit(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    top_n_per_state: int = 35,
) -> dict[str, Any]:
    """Run live targeted 7-state registry ingestion + officer/address cross-check against Part VII-B & Part VII-A."""
    target_dir = out_dir or (parquet_root / "state_registries")
    targets = collect_cohort_targets_by_state(parquet_root=parquet_root, top_n_per_state=top_n_per_state)
    entities, officers, status_by_state = fetch_targeted_state_entities(targets)
    write_stats = write_state_registry_parquets(entities, officers, out_dir=target_dir)

    ent_p = target_dir / "state_entities.parquet"
    off_p = target_dir / "state_entity_officers.parquet"
    dom_p7b = parquet_root / "domestic_cohort" / "irs990_schedules_part7b.parquet"
    dom_p7 = parquet_root / "domestic_cohort" / "irs990_schedules_part7.parquet"
    irs_p7b_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
    irs_p7_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
    if dom_p7b.exists():
        irs_p7b_files.append(dom_p7b)
    if dom_p7.exists():
        irs_p7_files.append(dom_p7)

    cross_checks: dict[str, Any] = {
        "phdc_pa_contractors_matched": [],
        "part7b_to_state_entity_matches": 0,
        "shared_state_officer_clusters": [],
        "part7a_to_state_contractor_officer_overlaps": [],
    }

    with memory_duckdb() as conn:
        ent_esc = str(ent_p).replace("'", "''")
        off_esc = str(off_p).replace("'", "''")

        if irs_p7b_files:
            p7b_sql = ", ".join(f"'{str(p).replace(chr(39), chr(39)*2)}'" for p in irs_p7b_files)
            # Match Part VII-B contractors to normalized state entities on exact entity_name_norm
            cross_checks["part7b_to_state_entity_matches"] = int(
                conn.execute(
                    f"""
                    WITH p7b AS (
                        SELECT DISTINCT
                            ein,
                            contractor_name,
                            TRIM(REGEXP_REPLACE(
                                REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                                '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                            )) AS cname_norm,
                            UPPER(TRIM(COALESCE(contractor_state, ''))) AS cstate
                        FROM read_parquet([{p7b_sql}], union_by_name=true)
                    )
                    SELECT COUNT(DISTINCT p.ein || '|' || p.cname_norm)
                    FROM p7b p
                    INNER JOIN read_parquet('{ent_esc}') s
                      ON REGEXP_REPLACE(p.cname_norm, '\\s+', ' ', 'g') = s.entity_name_norm
                     AND (p.cstate = '' OR p.cstate = s.state)
                    """
                ).fetchone()[0]
            )

        if dom_p7b.exists():
            phdc_rows = conn.execute(
                f"""
                WITH phdc AS (
                    SELECT
                        contractor_name,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                            REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                            '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                        )), '\\s+', ' ', 'g') AS cname_norm,
                        SUM(COALESCE(compensation_amt, 0.0)) AS total_paid_usd,
                        COUNT(DISTINCT tax_year) AS yrs
                    FROM read_parquet('{str(dom_p7b).replace("'", "''")}')
                    WHERE ein = '231664406'
                    GROUP BY 1, 2
                )
                SELECT
                    p.contractor_name,
                    ROUND(p.total_paid_usd, 2) AS total_paid_usd,
                    p.yrs,
                    s.entity_id,
                    s.entity_name,
                    s.entity_type,
                    s.formed_date,
                    s.phy_addr_norm,
                    STRING_AGG(DISTINCT o.role || ':' || o.person_or_agent_name, ' ; ') AS pa_officers
                FROM phdc p
                INNER JOIN read_parquet('{ent_esc}') s
                  ON (
                      p.cname_norm = s.entity_name_norm
                      OR REPLACE(p.cname_norm, ' ', '') = REPLACE(s.entity_name_norm, ' ', '')
                  )
                  AND s.state = 'PA'
                LEFT JOIN read_parquet('{off_esc}') o
                  ON s.state = o.state AND s.entity_id = o.entity_id
                GROUP BY 1, 2, 3, 4, 5, 6, 7, 8
                ORDER BY 2 DESC
                LIMIT 25
                """
            ).fetchall()
            cross_checks["phdc_pa_contractors_matched"] = [
                {
                    "contractor_name": r[0],
                    "total_paid_usd": float(r[1] or 0.0),
                    "years_paid": int(r[2] or 0),
                    "pa_filing_number": r[3],
                    "pa_entity_name": r[4],
                    "pa_entity_type": r[5],
                    "formed_date": r[6],
                    "phy_addr_norm": r[7],
                    "pa_officers": r[8],
                }
                for r in phdc_rows
            ]

        # Shared officers / registered agents across >= 2 distinct state entities in our targeted cohort
        shared_offs = conn.execute(
            f"""
            SELECT
                state,
                person_or_agent_name_norm,
                COUNT(DISTINCT entity_id) AS entity_count,
                STRING_AGG(DISTINCT entity_name, ' ; ' ORDER BY entity_name) AS entities
            FROM read_parquet('{off_esc}')
            WHERE person_or_agent_name_norm IS NOT NULL
              AND LENGTH(person_or_agent_name_norm) >= 5
              AND NOT REGEXP_MATCHES(person_or_agent_name_norm, '(CORPORATION SERVICE|C ?T CORPORATION|REGISTERED AGENTS|COGENCY|INCORP SERVICES|NORTHWEST REGISTERED|UNITED AGENT|CAPITOL CORPORATE|CORPORATE CREATIONS|NATIONAL REGISTERED)')
            GROUP BY 1, 2
            HAVING COUNT(DISTINCT entity_id) >= 2
            ORDER BY 3 DESC, 1, 2
            LIMIT 25
            """
        ).fetchall()
        cross_checks["shared_state_officer_clusters"] = [
            {
                "state": r[0],
                "person_or_agent_name_norm": r[1],
                "distinct_entities": int(r[2]),
                "entities": r[3],
            }
            for r in shared_offs
        ]

        # Direct overlap between NGO Part VII-A officers and state corporate officers of that SAME NGO's Part VII-B contractors!
        if irs_p7b_files and irs_p7_files:
            p7b_sql = ", ".join(f"'{str(p).replace(chr(39), chr(39)*2)}'" for p in irs_p7b_files)
            p7_sql = ", ".join(f"'{str(p).replace(chr(39), chr(39)*2)}'" for p in irs_p7_files)
            overlaps = conn.execute(
                f"""
                WITH p7b AS (
                    SELECT DISTINCT
                        ein,
                        contractor_name,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                            REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                            '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                        )), '\\s+', ' ', 'g') AS cname_norm,
                        SUM(COALESCE(compensation_amt, 0.0)) AS total_paid_usd
                    FROM read_parquet([{p7b_sql}], union_by_name=true)
                    GROUP BY 1, 2, 3
                ),
                p7a AS (
                    SELECT DISTINCT
                        ein,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(UPPER(COALESCE(person_name, '')), '[^A-Z0-9 ]', ' ', 'g')), '\\s+', ' ', 'g') AS officer_norm,
                        ANY_VALUE(person_name) AS ngo_officer_name,
                        ANY_VALUE(title) AS ngo_title
                    FROM read_parquet([{p7_sql}], union_by_name=true)
                    WHERE person_name IS NOT NULL AND LENGTH(TRIM(person_name)) >= 5
                    GROUP BY 1, 2
                )
                SELECT
                    p.ein,
                    p.contractor_name,
                    ROUND(p.total_paid_usd, 2) AS total_paid_usd,
                    o.state,
                    o.entity_id,
                    o.role,
                    o.person_or_agent_name,
                    a.ngo_officer_name,
                    a.ngo_title
                FROM p7b p
                INNER JOIN read_parquet('{off_esc}') o
                  ON p.cname_norm = o.entity_name_norm
                INNER JOIN p7a a
                  ON p.ein = a.ein
                 AND o.person_or_agent_name_norm = a.officer_norm
                ORDER BY 3 DESC
                LIMIT 25
                """
            ).fetchall()
            cross_checks["part7a_to_state_contractor_officer_overlaps"] = [
                {
                    "ngo_ein": r[0],
                    "contractor_name": r[1],
                    "total_paid_usd": float(r[2] or 0.0),
                    "state": r[3],
                    "state_entity_id": r[4],
                    "state_role": r[5],
                    "state_officer_name": r[6],
                    "ngo_officer_name": r[7],
                    "ngo_title": r[8],
                }
                for r in overlaps
            ]

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "fenced_local_only": True,
        "status_by_state": status_by_state,
        "parquet_stats": write_stats,
        "cross_checks": cross_checks,
    }
    (target_dir / "state_registry_ingest_status.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_state_registry_traceability_audit(), indent=2))
