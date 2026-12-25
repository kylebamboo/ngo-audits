"""Step 5: Stage 1C expansion — electronic House Clerk PTR PDFs (d07), FEC Schedule A family/employer stream (d06), and live d06/d07 runs.

Strictly local under data/parquet/stage1c/ (NEVER exported to Hugging Face per 5 U.S.C. § 13107(c)).
Zero handwriting OCR: scanned/image-only PTR PDFs are logged explicitly as UNSCREENED_ARTIFACT_GAP.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pyarrow as pa
from lxml import html as lhtml

from common.config import PARQUET_DIR, normalize_name
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.d06_kinship_appropriations_cycle import KinshipAppropriationsCycleDetector
from detectors.d07_equity_procurement_cycle import (
    EquityProcurementCycleDetector,
    is_direct_single_issuer_asset,
)
from ingest.checkpoints import stream_download_tempfile
from ingest.stage1c import STAGE1C_DIR

_HEADERS = {"User-Agent": "UsaidAuditResearch contact@usaid-audit.org"}

_TXN_LINE_RE = re.compile(
    r"^(?P<left>.+?)\s+(?P<ttype>P|S(?:\s*\(partial\))?|E)\s+"
    r"(?P<tdate>\d{2}/\d{2}/\d{4})\s+(?P<ndate>\d{2}/\d{2}/\d{4})\s+"
    r"(?P<amt>\$[\d,]+\s*-\s*\$[\d,]+|Over\s+\$[\d,]+)",
    re.IGNORECASE,
)
_TICKER_RE = re.compile(r"\(([A-Z]{1,5}(?:\.[A-Z])?)\)")
_ASSET_CODE_RE = re.compile(r"\[([A-Z]{2,3})\]")
_EIF_CODES = {"EF", "MF", "OT", "GS", "IH", "BA", "CT", "SA"}  # ETF, Mutual Fund, Govt Sec, Bank, etc.


def _mmddyyyy_to_iso(raw: str) -> str:
    try:
        return datetime.strptime(raw.strip(), "%m/%d/%Y").strftime("%Y-%m-%d")
    except ValueError:
        return raw


def parse_ptr_text(text: str) -> list[dict[str, Any]]:
    """Parse structured transaction rows from `pdftotext -layout` output of a House Clerk electronic PTR."""
    lines = text.splitlines()
    txns: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _TXN_LINE_RE.match(line)
        if not m:
            i += 1
            continue
        # Accumulate continuation asset lines right below (stopping before F S: / S O: / next txn / blank).
        asset_parts = [m.group("left").strip()]
        j = i + 1
        while j < min(len(lines), i + 5):
            nxt = lines[j].strip()
            if not nxt or nxt.startswith(("F ", "S ", "D ", "L ", "* ", "ID ")) or _TXN_LINE_RE.match(lines[j]):
                break
            if len(nxt) < 95:
                asset_parts.append(nxt)
            j += 1
        full_asset = re.sub(r"\s+", " ", " ".join(asset_parts)).strip()
        # Strip leading owner code (SP, JT, DC, SP/JT)
        full_asset = re.sub(r"^(?:SP|JT|DC)\s+", "", full_asset)
        tk_m = _TICKER_RE.search(full_asset)
        code_m = _ASSET_CODE_RE.search(full_asset)
        ticker = tk_m.group(1).upper() if tk_m else ""
        asset_code = code_m.group(1).upper() if code_m else ""
        is_eif = (asset_code in _EIF_CODES) or (not is_direct_single_issuer_asset(full_asset, is_eif=False))
        ttype_raw = m.group("ttype").upper()
        ttype = "PURCHASE" if ttype_raw.startswith("P") else ("SALE" if ttype_raw.startswith("S") else "EXCHANGE")
        txns.append(
            {
                "asset_description": full_asset[:240],
                "ticker": ticker,
                "asset_code": asset_code,
                "is_eif": is_eif,
                "transaction_type": ttype,
                "transaction_date": _mmddyyyy_to_iso(m.group("tdate")),
                "notification_date": _mmddyyyy_to_iso(m.group("ndate")),
                "valuation_bracket": re.sub(r"\s+", " ", m.group("amt")).strip(),
            }
        )
        i = j
    return txns


def ingest_house_hsfa_hsap_ptrs(
    *,
    min_year: int = 2024,
    max_workers: int = 6,
    out_dir: Path = STAGE1C_DIR,
) -> dict[str, Any]:
    """Download & parse electronic text-layer 2024-2026 HSFA/HSAP PTR PDFs; log scans as UNSCREENED_ARTIFACT_GAP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with memory_duckdb() as conn:
        ptrs = conn.execute(
            f"""
            SELECT DISTINCT
                cc.bioguide_id, cc.full_name_norm, cc.oversight_committees_csv,
                fd.filing_year, fd.doc_id, fd.pdf_url
            FROM read_parquet('{out_dir / "house_fd_index.parquet"}') fd
            JOIN read_parquet('{out_dir / "congress_committees.parquet"}') cc
              ON upper(fd.last_name) = upper(cc.last_name) AND upper(fd.state) = upper(cc.state)
            WHERE fd.filing_type = 'P'
              AND fd.filing_year >= ?
              AND cc.chamber = 'HOUSE'
              AND cc.is_current_usaid_oversight = TRUE
            ORDER BY fd.filing_year DESC, fd.doc_id DESC
            """,
            [min_year],
        ).fetchall()
        issuer_by_ticker = {
            str(tk): str(nm)
            for tk, nm in conn.execute(
                f"SELECT ticker, issuer_name_norm FROM read_parquet('{out_dir / 'sec_edgar_issuers.parquet'}')"
            ).fetchall()
            if tk
        }

    def _fetch_one(row: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        bio, lname, comms, yr, doc_id, url = row
        try:
            with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=25.0) as client:
                resp = client.get(url)
                if resp.status_code != 200 or len(resp.content) < 200:
                    return [], {
                        "bioguide_id": bio, "doc_id": doc_id, "filing_year": yr, "pdf_url": url,
                        "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": f"HTTP_{resp.status_code}",
                    }
            with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
                f.write(resp.content)
                f.flush()
                txt = subprocess.check_output(["pdftotext", "-layout", f.name, "-"], text=True, timeout=15)
        except Exception as exc:
            return [], {
                "bioguide_id": bio, "doc_id": doc_id, "filing_year": yr, "pdf_url": url,
                "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": f"PARSE_ERROR:{type(exc).__name__}",
            }

        if len(txt.strip()) < 80:
            return [], {
                "bioguide_id": bio, "doc_id": doc_id, "filing_year": yr, "pdf_url": url,
                "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "SCANNED_HANDWRITTEN_PDF",
            }

        parsed = parse_ptr_text(txt)
        out_rows = []
        for p in parsed:
            tk = p["ticker"]
            issuer_norm = issuer_by_ticker.get(tk) or normalize_name(re.sub(r"\([^)]*\)|\[[^\]]*\]", "", p["asset_description"]))
            out_rows.append(
                {
                    "bioguide_id": str(bio),
                    "legislator_name_norm": str(lname),
                    "oversight_committees_csv": str(comms),
                    "filing_year": int(yr),
                    "doc_id": str(doc_id),
                    "pdf_url": str(url),
                    "ticker": tk,
                    "issuer_name_norm": issuer_norm,
                    "asset_code": p["asset_code"],
                    "asset_description": p["asset_description"],
                    "is_eif": bool(p["is_eif"]),
                    "transaction_type": p["transaction_type"],
                    "transaction_date": p["transaction_date"],
                    "notification_date": p["notification_date"],
                    "valuation_bracket": p["valuation_bracket"],
                }
            )
        return out_rows, None

    all_txns: list[dict[str, Any]] = []
    all_gaps: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for txns, gap in pool.map(_fetch_one, ptrs):
            all_txns.extend(txns)
            if gap:
                all_gaps.append(gap)

    t_schema = pa.schema(
        [
            ("bioguide_id", pa.string()),
            ("legislator_name_norm", pa.string()),
            ("oversight_committees_csv", pa.string()),
            ("filing_year", pa.int64()),
            ("doc_id", pa.string()),
            ("pdf_url", pa.string()),
            ("ticker", pa.string()),
            ("issuer_name_norm", pa.string()),
            ("asset_code", pa.string()),
            ("asset_description", pa.string()),
            ("is_eif", pa.bool_()),
            ("transaction_type", pa.string()),
            ("transaction_date", pa.string()),
            ("notification_date", pa.string()),
            ("valuation_bracket", pa.string()),
        ]
    )
    g_schema = pa.schema(
        [
            ("bioguide_id", pa.string()),
            ("doc_id", pa.string()),
            ("filing_year", pa.int64()),
            ("pdf_url", pa.string()),
            ("status", pa.string()),
            ("gap_reason", pa.string()),
        ]
    )
    t_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(all_txns, schema=t_schema),
        dest_path=out_dir / "house_ptr_transactions.parquet",
        order_by="filing_year, bioguide_id, transaction_date",
    )
    g_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(all_gaps, schema=g_schema),
        dest_path=out_dir / "house_ptr_gaps.parquet",
        order_by="filing_year, doc_id",
    )
    direct_cnt = sum(1 for r in all_txns if not r["is_eif"])
    return {
        "ptrs_scanned": len(ptrs),
        "transactions_extracted": t_res.row_count,
        "direct_single_issuer_txns": direct_cnt,
        "unscreened_gaps": g_res.row_count,
        "scanned_handwritten_pdfs": sum(1 for g in all_gaps if g["gap_reason"] == "SCANNED_HANDWRITTEN_PDF"),
        "txns_path": str(t_res.path),
    }


def ingest_fec_scoped_indiv26(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Stream-filter FEC 2025-2026 Schedule A (`indiv26.zip`) strictly in memory for USAID/State/prime employers & oversight family clusters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Load oversight legislator FEC candidate IDs & surnames, plus FEC committee master cm26.zip -> principal committee IDs.
    with memory_duckdb() as conn:
        ov_rows = conn.execute(
            f"""
            SELECT DISTINCT bioguide_id, full_name_norm, last_name, state, oversight_committees_csv, fec_ids_csv
            FROM read_parquet('{out_dir / "congress_committees.parquet"}')
            WHERE is_current_usaid_oversight = TRUE
            """
        ).fetchall()

    cand_to_leg: dict[str, tuple[str, str, str, str, str]] = {}
    for bio, fname, lname, st, comms, fec_csv in ov_rows:
        for cid in str(fec_csv or "").split("|"):
            if cid.strip():
                cand_to_leg[cid.strip().upper()] = (str(bio), str(fname), str(lname).upper(), str(st).upper(), str(comms))

    cmte_to_leg: dict[str, tuple[str, str, str, str, str]] = {}
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        cm_resp = client.get("https://www.fec.gov/files/bulk-downloads/2026/cm26.zip")
        if cm_resp.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(cm_resp.content)) as zf:
                for line in zf.read(zf.namelist()[0]).decode("latin-1", errors="ignore").splitlines():
                    parts = line.split("|")
                    if len(parts) >= 15:
                        cmte_id = parts[0].strip().upper()
                        cand_id = parts[14].strip().upper()
                        if cand_id in cand_to_leg:
                            cmte_to_leg[cmte_id] = cand_to_leg[cand_id]

    fa_emp_re = re.compile(
        r"\b(USAID|U\.?S\.?\s*AGENCY FOR INT|DEPARTMENT OF STATE|DEPT OF STATE|CHEMONICS|DAI GLOBAL|"
        r"TETRA TECH|FHI\s*360|FAMILY HEALTH INT|RTI INTERNATIONAL|RESEARCH TRIANGLE INST|"
        r"JSI RESEARCH|MERCY CORPS|PACT INC|ACDI[\s/]VOCA|PATHFINDER|INTRAHEALTH|"
        r"SAVE THE CHILDREN|INTERNATIONAL RESCUE|CHILDFUND|WINROCK|CEPPS|"
        r"NATIONAL DEMOCRATIC INST|INTERNATIONAL REPUBLICAN INST|IFES|ATLANTIC COUNCIL)\b",
        re.IGNORECASE,
    )

    matched_rows: list[dict[str, Any]] = []
    scanned = 0
    url = "https://www.fec.gov/files/bulk-downloads/2026/indiv26.zip"
    with stream_download_tempfile(url, suffix=".zip", timeout=600.0) as ztmp:
        with zipfile.ZipFile(ztmp) as zf:
            target_member = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
            with zf.open(target_member, "r") as fh:
                for raw_line in fh:
                    scanned += 1
                    line = raw_line.decode("latin-1", errors="ignore")
                    parts = line.split("|")
                    if len(parts) < 15:
                        continue
                    cmte_id = parts[0].strip().upper()
                    donor_name = parts[7].strip()
                    city = parts[8].strip().upper()
                    state = parts[9].strip().upper()
                    zip5 = re.sub(r"[^0-9]", "", parts[10])[:5]
                    employer = parts[11].strip()
                    occupation = parts[12].strip()
                    txn_dt = parts[13].strip()
                    amt_raw = parts[14].strip()

                    is_fa_emp = bool(employer and fa_emp_re.search(employer))
                    leg_hit = cmte_to_leg.get(cmte_id)
                    is_family_cluster = False
                    if leg_hit and donor_name:
                        # FEC donor names are formatted "LAST, FIRST MIDDLE"
                        donor_last = donor_name.split(",", 1)[0].strip().upper()
                        if donor_last and donor_last == leg_hit[2] and len(donor_last) >= 4:
                            is_family_cluster = True

                    if not (is_fa_emp or is_family_cluster):
                        continue

                    # Reformat "LAST, FIRST MIDDLE" -> "FIRST MIDDLE LAST"
                    if "," in donor_name:
                        dl, df = [x.strip() for x in donor_name.split(",", 1)]
                        norm_person = normalize_name(f"{df} {dl}")
                    else:
                        norm_person = normalize_name(donor_name)

                    try:
                        amt_usd = float(amt_raw)
                    except ValueError:
                        amt_usd = 0.0

                    matched_rows.append(
                        {
                            "cycle_year": 2026,
                            "cmte_id": cmte_id,
                            "recipient_bioguide_id": leg_hit[0] if leg_hit else None,
                            "recipient_legislator_name": leg_hit[1] if leg_hit else None,
                            "recipient_committees_csv": leg_hit[4] if leg_hit else None,
                            "match_kind": "OVERSIGHT_FAMILY_AND_FA_EMP" if (is_family_cluster and is_fa_emp) else (
                                "OVERSIGHT_FAMILY_DONOR" if is_family_cluster else "FA_EMPLOYER_DONOR"
                            ),
                            "donor_name_raw": donor_name,
                            "donor_name_norm": norm_person,
                            "city": city,
                            "state": state,
                            "zip5": zip5,
                            "employer_raw": employer,
                            "employer_norm": normalize_name(employer),
                            "occupation": occupation,
                            "transaction_date": txn_dt,
                            "amount_usd": amt_usd,
                        }
                    )

    schema = pa.schema(
        [
            ("cycle_year", pa.int64()),
            ("cmte_id", pa.string()),
            ("recipient_bioguide_id", pa.string()),
            ("recipient_legislator_name", pa.string()),
            ("recipient_committees_csv", pa.string()),
            ("match_kind", pa.string()),
            ("donor_name_raw", pa.string()),
            ("donor_name_norm", pa.string()),
            ("city", pa.string()),
            ("state", pa.string()),
            ("zip5", pa.string()),
            ("employer_raw", pa.string()),
            ("employer_norm", pa.string()),
            ("occupation", pa.string()),
            ("transaction_date", pa.string()),
            ("amount_usd", pa.float64()),
        ]
    )
    res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(matched_rows, schema=schema),
        dest_path=out_dir / "fec_fa_family_donors.parquet",
        order_by="cycle_year, match_kind, donor_name_norm",
    )
    return {
        "fec_rows_scanned": scanned,
        "oversight_committees_mapped": len(cmte_to_leg),
        "matched_rows": res.row_count,
        "family_donor_rows": sum(1 for r in matched_rows if "FAMILY" in r["match_kind"]),
        "fa_employer_rows": sum(1 for r in matched_rows if "FA_EMP" in r["match_kind"]),
        "path": str(res.path),
    }


_COMMON_US_SURNAMES = {
    "SMITH", "JOHNSON", "WILLIAMS", "BROWN", "JONES", "GARCIA", "MILLER", "DAVIS", "RODRIGUEZ", "MARTINEZ",
    "HERNANDEZ", "LOPEZ", "GONZALEZ", "WILSON", "ANDERSON", "THOMAS", "TAYLOR", "MOORE", "JACKSON", "MARTIN",
    "LEE", "PEREZ", "THOMPSON", "WHITE", "HARRIS", "SANCHEZ", "CLARK", "RAMIREZ", "LEWIS", "ROBINSON",
    "WALKER", "YOUNG", "ALLEN", "KING", "WRIGHT", "SCOTT", "TORRES", "NGUYEN", "HILL", "FLORES",
    "GREEN", "ADAMS", "NELSON", "BAKER", "HALL", "RIVERA", "CAMPBELL", "MITCHELL", "CARTER", "ROBERTS",
    "PAUL", "COLLINS", "STEWART", "MORRIS", "ROGERS", "REED", "COOK", "MORGAN", "BELL", "MURPHY",
    "BAILEY", "COOPER", "RICHARDSON", "COX", "HOWARD", "WARD", "PETERSON", "GRAY", "JAMES", "WATSON",
    "BROOKS", "KELLY", "SANDERS", "PRICE", "BENNETT", "WOOD", "BARNES", "ROSS", "HENDERSON", "COLEMAN",
    "JENKINS", "PERRY", "POWELL", "LONG", "PATTERSON", "HUGHES", "WASHINGTON", "BUTLER", "SIMMONS", "FOSTER",
    "BRYANT", "ALEXANDER", "RUSSELL", "GRIFFIN", "HAYES", "MYERS", "FORD", "HAMILTON", "GRAHAM", "SULLIVAN",
    "WALLACE", "WOODS", "COLE", "WEST", "JORDAN", "OWENS", "REYNOLDS", "FISHER", "ELLIS", "HARRISON",
    "GIBSON", "MCDONALD", "CRUZ", "MARSHALL", "ORTIZ", "GOMEZ", "MURRAY", "FREEMAN", "WELLS", "WEBB",
    "SIMPSON", "STEVENS", "TUCKER", "PORTER", "HUNTER", "HICKS", "CRAWFORD", "HENRY", "BOYD", "MASON",
    "MORALES", "KENNEDY", "WARREN", "DIXON", "RAMOS", "REYES", "BURNS", "GORDON", "SHAW", "HOLMES",
    "RICE", "ROBERTSON", "HUNT", "BLACK", "DANIELS", "PALMER", "MILLS", "NICHOLS", "GRANT", "KNIGHT",
    "FERGUSON", "ROSE", "STONE", "HAWKINS", "DUNN", "PERKINS", "HUDSON", "SPENCER", "GARDNER", "STEPHENS",
    "PAYNE", "PIERCE", "BERRY", "MATTHEWS", "ARNOLD", "WAGNER", "WILLIS", "RAY", "WATKINS", "OLSON",
    "CARROLL", "DUNCAN", "SNYDER", "HART", "CUNNINGHAM", "BRADLEY", "LANE", "ANDREWS", "RUIZ", "HARPER",
    "FOX", "RILEY", "ARMSTRONG", "CARPENTER", "WEAVER", "GREENE", "LAWRENCE", "ELLIOTT", "CHAVEZ", "SIMS",
    "AUSTIN", "PETERS", "KELLEY", "FRANKLIN", "LAWSON",
}


def _parse_plum_year(raw: str, default_yr: int) -> int:
    s = (raw or "").strip()
    m = re.search(r"((?:19|20)\d{2})", s)
    return int(m.group(1)) if m else default_yr


def ingest_opm_plum_book(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Ingest official OPM PLUM Book archive CSV filtered to USAID/State/DFC/MCC/Peace Corps appointees."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.opm.gov/about-us/open-government/plum-reporting/plum-archive/plum-archive-biden-administration.csv"
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=45.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig", errors="replace")

    fa_agency_re = re.compile(
        r"INTERNATIONAL DEVELOPMENT|DEPARTMENT OF STATE|DEVELOPMENT FINANCE|MILLENNIUM CHALLENGE|PEACE CORPS",
        re.IGNORECASE,
    )
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        agency = (r.get("AgencyName") or "").strip()
        if not fa_agency_re.search(agency):
            continue
        first = (r.get("IncumbentFirstName") or "").strip()
        last = (r.get("IncumbentLastName") or "").strip()
        if not (first and last):
            continue
        loc = (r.get("Location") or "").strip()
        st_m = re.search(r",\s*([A-Z]{2})\b", loc)
        st = st_m.group(1) if st_m else ("DC" if "WASHINGTON" in loc.upper() else "")
        rows.append(
            {
                "person_name_raw": f"{first} {last}",
                "person_name_norm": normalize_name(f"{first} {last}"),
                "agency_name": agency,
                "organization_name": (r.get("OrganizationName") or "").strip(),
                "position_title": (r.get("PositionTitle") or "").strip(),
                "appointment_type": (r.get("AppointmentTypeDescription") or "").strip(),
                "location": loc,
                "state": st,
                "start_year": _parse_plum_year(r.get("IncumbentBeginDate") or "", 2021),
                "end_year": _parse_plum_year(r.get("IncumbentVacateDate") or "", 2025),
            }
        )

    schema = pa.schema(
        [
            ("person_name_raw", pa.string()),
            ("person_name_norm", pa.string()),
            ("agency_name", pa.string()),
            ("organization_name", pa.string()),
            ("position_title", pa.string()),
            ("appointment_type", pa.string()),
            ("location", pa.string()),
            ("state", pa.string()),
            ("start_year", pa.int64()),
            ("end_year", pa.int64()),
        ]
    )
    res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(rows, schema=schema),
        dest_path=out_dir / "opm_plum_book.parquet",
        order_by="agency_name, person_name_norm",
    )
    return {"path": str(res.path), "filled_fa_appointees": res.row_count, "bytes": res.bytes_on_disk}


def ingest_senate_efd_ptrs(*, min_year: int = 2024, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Pull structured SSFR/SSAP Senator PTR HTML tables via pure httpx (zero CAPTCHA, zero Browser-Use; 5 U.S.C. § 13107(c) fenced)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with memory_duckdb() as conn:
        senators = conn.execute(
            f"""
            SELECT DISTINCT bioguide_id, full_name_norm, first_name, last_name, oversight_committees_csv
            FROM read_parquet('{out_dir / "congress_committees.parquet"}')
            WHERE chamber = 'SENATE' AND is_current_usaid_oversight = TRUE
            ORDER BY last_name, first_name
            """
        ).fetchall()
        issuer_by_ticker = {
            str(tk): str(nm)
            for tk, nm in conn.execute(
                f"SELECT ticker, issuer_name_norm FROM read_parquet('{out_dir / 'sec_edgar_issuers.parquet'}')"
            ).fetchall()
            if tk
        }

    all_txns: list[dict[str, Any]] = []
    all_gaps: list[dict[str, Any]] = []
    reports_scanned = 0

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=25.0) as client:
        g = client.get("https://efdsearch.senate.gov/search/home/")
        tok_m = re.search(r'name=["\']csrfmiddlewaretoken["\']\s+value=["\']([^"\']+)["\']', g.text)
        if not tok_m:
            all_gaps.append(
                {
                    "bioguide_id": "ALL_SENATE",
                    "doc_id": "EFD_HOME",
                    "filing_year": min_year,
                    "pdf_url": "https://efdsearch.senate.gov/search/home/",
                    "status": "UNSCREENED_ARTIFACT_GAP",
                    "gap_reason": "EFD_CSRF_UNAVAILABLE",
                }
            )
        else:
            client.post(
                "https://efdsearch.senate.gov/search/home/",
                data={"prohibition_agreement": "1", "csrfmiddlewaretoken": tok_m.group(1)},
                headers={"Referer": "https://efdsearch.senate.gov/search/home/"},
            )
            csrftoken = client.cookies.get("csrftoken", "")
            for bio, fname, first, last, comms in senators:
                q = client.post(
                    "https://efdsearch.senate.gov/search/report/data/",
                    data={
                        "draw": "1",
                        "start": "0",
                        "length": "100",
                        "report_types": "[11]",
                        "filer_types": "[1]",
                        "submitted_start_date": f"01/01/{min_year} 00:00:00",
                        "submitted_end_date": "",
                        "candidate_state": "",
                        "senator_state": "",
                        "office_id": "",
                        "first_name": first[:3],
                        "last_name": last,
                    },
                    headers={
                        "X-CSRFToken": csrftoken,
                        "Referer": "https://efdsearch.senate.gov/search/",
                        "X-Requested-With": "XMLHttpRequest",
                    },
                )
                if q.status_code != 200:
                    continue
                payload = q.json()
                for row in payload.get("data") or []:
                    if len(row) < 5:
                        continue
                    link_html = str(row[3])
                    filed_str = str(row[4])
                    href_m = re.search(r'href="([^"]+)"', link_html)
                    if not href_m:
                        continue
                    href = href_m.group(1)
                    full_url = f"https://efdsearch.senate.gov{href}" if href.startswith("/") else href
                    doc_id = href.rstrip("/").rsplit("/", 1)[-1]
                    fyr = _parse_plum_year(filed_str, min_year)
                    reports_scanned += 1

                    if "/view/paper/" in href:
                        all_gaps.append(
                            {
                                "bioguide_id": str(bio),
                                "doc_id": doc_id,
                                "filing_year": fyr,
                                "pdf_url": full_url,
                                "status": "UNSCREENED_ARTIFACT_GAP",
                                "gap_reason": "SENATE_PAPER_PTR",
                            }
                        )
                        continue

                    try:
                        pr = client.get(full_url)
                        if pr.status_code != 200:
                            continue
                        doc = lhtml.fromstring(pr.text)
                        for tr in doc.xpath("//table//tbody/tr"):
                            cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./td")]
                            if len(cells) < 8:
                                continue
                            tdate = _mmddyyyy_to_iso(cells[1])
                            ticker_raw = cells[3].strip().upper()
                            ticker = "" if ticker_raw in {"--", "N/A", ""} else re.sub(r"[^A-Z0-9.]", "", ticker_raw)[:8]
                            asset_name = cells[4]
                            asset_type = cells[5]
                            ttype_raw = cells[6].upper()
                            amt = cells[7]
                            ttype = "PURCHASE" if "PURCHASE" in ttype_raw else ("SALE" if "SALE" in ttype_raw else "EXCHANGE")
                            is_eif = (
                                asset_type.upper() not in {"STOCK", "CORPORATE SECURITIES", "OTHER SECURITIES"}
                                or not is_direct_single_issuer_asset(asset_name, is_eif=False)
                            )
                            issuer_norm = issuer_by_ticker.get(ticker) or normalize_name(asset_name)
                            all_txns.append(
                                {
                                    "bioguide_id": str(bio),
                                    "legislator_name_norm": str(fname),
                                    "oversight_committees_csv": str(comms),
                                    "filing_year": fyr,
                                    "doc_id": doc_id,
                                    "pdf_url": full_url,
                                    "ticker": ticker,
                                    "issuer_name_norm": issuer_norm,
                                    "asset_code": asset_type[:16].upper(),
                                    "asset_description": asset_name[:240],
                                    "is_eif": bool(is_eif),
                                    "transaction_type": ttype,
                                    "transaction_date": tdate,
                                    "notification_date": _mmddyyyy_to_iso(filed_str),
                                    "valuation_bracket": amt,
                                }
                            )
                    except Exception as exc:
                        all_gaps.append(
                            {
                                "bioguide_id": str(bio),
                                "doc_id": doc_id,
                                "filing_year": fyr,
                                "pdf_url": full_url,
                                "status": "UNSCREENED_ARTIFACT_GAP",
                                "gap_reason": f"SENATE_PARSE_ERROR:{type(exc).__name__}",
                            }
                        )

    t_schema = pa.schema(
        [
            ("bioguide_id", pa.string()),
            ("legislator_name_norm", pa.string()),
            ("oversight_committees_csv", pa.string()),
            ("filing_year", pa.int64()),
            ("doc_id", pa.string()),
            ("pdf_url", pa.string()),
            ("ticker", pa.string()),
            ("issuer_name_norm", pa.string()),
            ("asset_code", pa.string()),
            ("asset_description", pa.string()),
            ("is_eif", pa.bool_()),
            ("transaction_type", pa.string()),
            ("transaction_date", pa.string()),
            ("notification_date", pa.string()),
            ("valuation_bracket", pa.string()),
        ]
    )
    g_schema = pa.schema(
        [
            ("bioguide_id", pa.string()),
            ("doc_id", pa.string()),
            ("filing_year", pa.int64()),
            ("pdf_url", pa.string()),
            ("status", pa.string()),
            ("gap_reason", pa.string()),
        ]
    )
    t_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(all_txns, schema=t_schema),
        dest_path=out_dir / "senate_efd_ptr_transactions.parquet",
        order_by="filing_year, bioguide_id, transaction_date",
    )
    g_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(all_gaps, schema=g_schema),
        dest_path=out_dir / "senate_efd_ptr_gaps.parquet",
        order_by="filing_year, doc_id",
    )
    return {
        "senators_queried": len(senators),
        "reports_scanned": reports_scanned,
        "transactions_extracted": t_res.row_count,
        "direct_single_issuer_txns": sum(1 for r in all_txns if not r["is_eif"]),
        "unscreened_gaps": g_res.row_count,
        "txns_path": str(t_res.path),
    }


def ingest_congress_fs_nominations(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Check Congress.gov /v3/nomination for USAID Foreign Service lists; log explicit gap if CONGRESS_API_KEY unset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.getenv("CONGRESS_API_KEY", "").strip()
    if not api_key:
        gap = [
            {
                "source": "CONGRESS_GOV_V3_NOMINATION",
                "status": "UNSCREENED_ARTIFACT_GAP",
                "gap_reason": "MISSING_CONGRESS_API_KEY",
            }
        ]
        write_arrow_sorted_zstd_parquet(
            pa.Table.from_pylist(gap),
            dest_path=out_dir / "congress_fs_nominations_gaps.parquet",
            order_by="source",
        )
        return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "MISSING_CONGRESS_API_KEY", "rows": 0}
    return {"status": "KEY_PRESENT_READY", "rows": 0}


def run_live_d06_and_d07(*, out_dir: Path = STAGE1C_DIR, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Run live Stage 1C d06 (Wikidata + tightened FEC family/employer + OPM PLUM Book) and d07 (House+Senate PTRs -> Prime/Sub/Part VII-B)."""
    norm_dir = parquet_root / "normalized"
    report: dict[str, Any] = {}

    with duckdb.connect(":memory:") as conn:
        # ---- LIVE d07 (House + Senate eFD PTRs -> Prime + Subawards + 990 Part VII-B) ----
        ptr_union: list[str] = []
        for fn in ("house_ptr_transactions.parquet", "senate_efd_ptr_transactions.parquet"):
            p = out_dir / fn
            if p.exists():
                ptr_union.append(
                    f"""
                    SELECT
                        bioguide_id, legislator_name_norm, oversight_committees_csv,
                        ticker, issuer_name_norm, asset_description, is_eif,
                        transaction_type, transaction_date, valuation_bracket,
                        '' AS psc_sector
                    FROM read_parquet('{p}')
                    WHERE is_eif = FALSE
                    """
                )
        if ptr_union:
            conn.execute(f"CREATE TEMP VIEW v_d07_legislator_holdings AS {' UNION ALL '.join(ptr_union)}")
            conn.execute(
                f"""
                CREATE TEMP VIEW v_d07_vendor_awards AS
                SELECT
                    generated_unique_award_id, awarding_agency_code, action_date,
                    recipient_uei, recipient_parent_uei, recipient_name_norm,
                    COALESCE(recipient_parent_name_norm, '') AS recipient_parent_name_norm,
                    COALESCE(product_or_service_code, '') AS product_or_service_code,
                    COALESCE(naics_code, '') AS naics_code,
                    CAST(COALESCE(federal_action_obligation, 0.0) AS DOUBLE) AS award_amount_const_2026,
                    'USASPENDING_PRIME' AS source_ledger
                FROM read_parquet('{parquet_root / "usaspending_prime" / "**" / "*.parquet"}', union_by_name=true)
                WHERE fiscal_year >= 2023 AND (federal_action_obligation > 50000 OR federal_action_obligation <= -250000)
                UNION ALL
                SELECT
                    prime_award_unique_key || ':SUB:' || COALESCE(subaward_number, 'NA') AS generated_unique_award_id,
                    COALESCE(prime_awarding_agency_code, '072') AS awarding_agency_code,
                    CAST(subaward_action_date AS VARCHAR) AS action_date,
                    subawardee_uei_or_duns AS recipient_uei,
                    COALESCE(subawardee_parent_uei, '') AS recipient_parent_uei,
                    subawardee_name_norm AS recipient_name_norm,
                    COALESCE(subawardee_parent_name_norm, '') AS recipient_parent_name_norm,
                    '' AS product_or_service_code,
                    '' AS naics_code,
                    CAST(COALESCE(subaward_amount, 0.0) AS DOUBLE) AS award_amount_const_2026,
                    'USASPENDING_SUBAWARD' AS source_ledger
                FROM read_parquet('{parquet_root / "usaspending_subawards" / "**" / "*.parquet"}', union_by_name=true)
                WHERE fiscal_year >= 2023 AND subaward_amount > 30000
                """
            )
            d07 = EquityProcurementCycleDetector(n_permutations=100, seed=42)
            l07 = d07.run(conn)
            r07 = d07.validate(conn)
            if l07.num_rows > 0:
                write_arrow_sorted_zstd_parquet(l07, out_dir / "d07_live_leads.parquet", order_by="score DESC")
            report["d07"] = {
                "lead_count": l07.num_rows,
                "validation": r07.model_dump(),
                "sample_leads": l07.to_pylist()[:10],
            }

        # ---- LIVE d06 (Wikidata + Tightened FEC family clusters -> Part VII + OPM PLUM Book + FEC FA employers) ----
        fec_path = out_dir / "fec_fa_family_donors.parquet"
        plum_path = out_dir / "opm_plum_book.parquet"
        common_sql = ",".join(f"'{s}'" for s in sorted(_COMMON_US_SURNAMES))

        kin_parts = [
            f"""
            SELECT
                cc.bioguide_id AS subject_bioguide_id, cc.full_name_norm AS legislator_name_norm,
                cc.state AS legislator_state, cc.oversight_committees_csv,
                MIN(TRY_CAST(substr(cc.term_start, 1, 4) AS INTEGER)) AS term_start_year,
                MAX(TRY_CAST(substr(cc.term_end, 1, 4) AS INTEGER)) AS term_end_year,
                wk.relation_type, wk.relative_name_norm, wk.relative_wikidata_qid, wk.relative_birth_year,
                '' AS relative_state, '' AS relative_occupation, '' AS relative_employer
            FROM read_parquet('{out_dir / "congress_committees.parquet"}') cc
            JOIN read_parquet('{out_dir / "wikidata_kinship_public.parquet"}') wk ON cc.bioguide_id = wk.subject_bioguide_id
            WHERE cc.is_current_usaid_oversight = TRUE
            GROUP BY 1,2,3,4,7,8,9,10
            """
        ]
        if fec_path.exists():
            # Anti-homonym tightening: exclude top-200 ultra-common US surnames from loose FEC_FAMILY_DONOR
            # and pass donor's exact FEC state/occupation/employer for Hop-1 <-> Hop-2 consistency gating in d06_v2.
            kin_parts.append(
                f"""
                SELECT DISTINCT
                    f.recipient_bioguide_id AS subject_bioguide_id,
                    f.recipient_legislator_name AS legislator_name_norm,
                    cc.state AS legislator_state,
                    f.recipient_committees_csv AS oversight_committees_csv,
                    2023 AS term_start_year,
                    2026 AS term_end_year,
                    'FEC_FAMILY_DONOR' AS relation_type,
                    f.donor_name_norm AS relative_name_norm,
                    CAST(NULL AS VARCHAR) AS relative_wikidata_qid,
                    CAST(NULL AS BIGINT) AS relative_birth_year,
                    COALESCE(f.state, '') AS relative_state,
                    COALESCE(f.occupation, '') AS relative_occupation,
                    COALESCE(f.employer_raw, '') AS relative_employer
                FROM read_parquet('{fec_path}') f
                JOIN (SELECT DISTINCT bioguide_id, last_name, state FROM read_parquet('{out_dir / "congress_committees.parquet"}')) cc
                  ON f.recipient_bioguide_id = cc.bioguide_id
                WHERE f.match_kind LIKE '%FAMILY%'
                  AND f.recipient_bioguide_id IS NOT NULL
                  AND f.donor_name_norm <> f.recipient_legislator_name
                  AND (
                      f.match_kind = 'OVERSIGHT_FAMILY_AND_FA_EMP'
                      OR (upper(cc.last_name) NOT IN ({common_sql}) AND upper(f.state) = upper(cc.state))
                  )
                """
            )
        conn.execute(f"CREATE TEMP VIEW v_d06_oversight_kinship AS {' UNION ALL '.join(kin_parts)}")

        emp_parts = [
            f"""
            SELECT
                p.person_name_norm, COALESCE(cw.canonical_name_norm, b.name_norm, p.ein) AS employer_name_norm,
                p.ein AS employer_ein, cw.uei AS employer_uei, b.state AS employer_state,
                MIN(p.tax_year) AS start_year, MAX(p.tax_year) AS end_year,
                MAX(COALESCE(b.bmf_revenue_amt, 0.0)) AS federal_exposure_usd,
                'IRS990_PART7_USAID_LINKED' AS source_ledger, CAST(NULL AS VARCHAR) AS person_wikidata_qid,
                MAX(COALESCE(p.reportable_comp_org, 0.0) + COALESCE(p.reportable_comp_related, 0.0) + COALESCE(p.other_comp, 0.0)) AS part7_compensation_usd
            FROM read_parquet('{parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet"}', union_by_name=true) p
            JOIN read_parquet('{norm_dir / "entity_crosswalk.parquet"}') cw ON p.ein = cw.ein
            LEFT JOIN read_parquet('{parquet_root / "irs_eo_bmf.parquet"}') b ON p.ein = b.ein
            WHERE p.person_name_norm IS NOT NULL AND length(p.person_name_norm) >= 5
            GROUP BY 1,2,3,4,5,9,10
            """
        ]
        if plum_path.exists():
            emp_parts.append(
                f"""
                SELECT
                    person_name_norm,
                    agency_name || ' / ' || position_title AS employer_name_norm,
                    CAST(NULL AS VARCHAR) AS employer_ein,
                    CAST(NULL AS VARCHAR) AS employer_uei,
                    state AS employer_state,
                    MIN(start_year) AS start_year,
                    MAX(end_year) AS end_year,
                    0.0 AS federal_exposure_usd,
                    'OPM_PLUM_BOOK_USAID_STATE' AS source_ledger,
                    CAST(NULL AS VARCHAR) AS person_wikidata_qid,
                    0.0 AS part7_compensation_usd
                FROM read_parquet('{plum_path}')
                WHERE length(person_name_norm) >= 5
                GROUP BY 1,2,3,4,5,8,9,10,11
                """
            )
        if fec_path.exists():
            emp_parts.append(
                f"""
                SELECT
                    donor_name_norm AS person_name_norm,
                    employer_norm AS employer_name_norm,
                    CAST(NULL AS VARCHAR) AS employer_ein,
                    CAST(NULL AS VARCHAR) AS employer_uei,
                    state AS employer_state,
                    2025 AS start_year,
                    2026 AS end_year,
                    SUM(amount_usd) AS federal_exposure_usd,
                    'FEC_2026_FA_EMPLOYER' AS source_ledger,
                    CAST(NULL AS VARCHAR) AS person_wikidata_qid,
                    0.0 AS part7_compensation_usd
                FROM read_parquet('{fec_path}')
                WHERE match_kind LIKE '%FA_EMP%' AND length(donor_name_norm) >= 5
                GROUP BY 1,2,3,4,5,6,7,9,10,11
                """
            )
        conn.execute(f"CREATE TEMP VIEW v_d06_personnel_spans AS {' UNION ALL '.join(emp_parts)}")

        d06 = KinshipAppropriationsCycleDetector(n_permutations=100, seed=42)
        l06 = d06.run(conn)
        r06 = d06.validate(conn)
        if l06.num_rows > 0:
            write_arrow_sorted_zstd_parquet(l06, out_dir / "d06_live_leads.parquet", order_by="score DESC")
        report["d06"] = {
            "lead_count": l06.num_rows,
            "validation": r06.model_dump(),
            "sample_leads": l06.to_pylist()[:10],
        }

    (out_dir / "stage1c_live_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    res = {
        "opm_plum_book": ingest_opm_plum_book(),
        "senate_efd_ptrs": ingest_senate_efd_ptrs(),
        "congress_fs_nominations": ingest_congress_fs_nominations(),
        "live_d06_d07": run_live_d06_and_d07(),
    }
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
