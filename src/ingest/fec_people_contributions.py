"""Historical FEC Political Contributions, PAC & Super PAC Harvester (1980–2026, Local Stage 1C).

Streams official keyless FEC bulk downloads directly over HTTPS without storing raw multi-GB ZIPs
on disk:
  - Committee Master (`cm{YY}.zip`) -> classifies SUPER_PAC (O/U), LEADERSHIP_PAC (D), PAC (Q/N),
    CANDIDATE (H/S/P), PARTY (X/Y/Z), and CONDUIT (ActBlue/WinRed V/W)
  - Candidate Master (`cn{YY}.zip`) -> resolves exact party affiliation (DEM/REP/IND) for candidate committees
  - Schedule A Individual Contributions (`indiv{YY}.zip` -> `itcont.txt`) -> matches against:
      1. Employer-verified USAID NGOs & Beltway contractors (100% employer precision back to 1980)
      2. Clean Board, C-Suite & Power Connectors (`people_org_roles.parquet`) with strict middle-initial,
         metro-state / org-token, and common-surname homonym guards.

Prevents FEC double-counting by excluding `MEMO_CD = 'X'` joint-fundraising transfer memos and
ActBlue/WinRed conduit pass-through rows (`C00401224`, `C00694323`, `CMTE_TP IN ('V','W')`) while
keeping the recipient candidate/PAC/Super PAC earmarked rows intact.

Outputs (strictly fenced inside `data/parquet/stage1c/` — never exported to Hugging Face):
  - `data/parquet/stage1c/fec_cycles/cycle={YYYY}.parquet`
  - `data/parquet/stage1c/fec_person_highlights.parquet`
  - `data/parquet/stage1c/fec_people_summary.json`
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet

_HEADERS = {"User-Agent": "USAID-Public-Audit/1.0 (public-records-research)"}

# Conduit committees whose pass-through rows duplicate the recipient candidate/PAC 15E row
_CONDUIT_CMTE_IDS = {"C00401224", "C00694323"}  # ActBlue, WinRed

_METRO_STATE_CLUSTERS: dict[str, set[str]] = {
    "DC": {"DC", "MD", "VA"},
    "MD": {"DC", "MD", "VA"},
    "VA": {"DC", "MD", "VA"},
    "NY": {"NY", "NJ", "CT"},
    "NJ": {"NY", "NJ", "CT", "PA"},
    "CT": {"NY", "NJ", "CT", "MA"},
    "MA": {"MA", "NH", "RI", "CT"},
    "CA": {"CA"},
    "IL": {"IL", "IN", "WI"},
    "PA": {"PA", "NJ", "DE"},
}

_COMMON_SURNAMES = {
    "SMITH", "JOHNSON", "WILLIAMS", "BROWN", "JONES", "GARCIA", "MILLER", "DAVIS", "RODRIGUEZ", "MARTINEZ",
    "HERNANDEZ", "LOPEZ", "GONZALEZ", "WILSON", "ANDERSON", "THOMAS", "TAYLOR", "MOORE", "JACKSON", "MARTIN",
    "LEE", "PEREZ", "THOMPSON", "WHITE", "HARRIS", "SANCHEZ", "CLARK", "RAMIREZ", "LEWIS", "ROBINSON",
    "WALKER", "YOUNG", "ALLEN", "KING", "WRIGHT", "SCOTT", "TORRES", "NGUYEN", "HILL", "FLORES",
    "GREEN", "ADAMS", "NELSON", "BAKER", "HALL", "RIVERA", "CAMPBELL", "MITCHELL", "CARTER", "ROBERTS",
    "PHILLIPS", "EVANS", "TURNER", "DIAZ", "PARKER", "CRUZ", "EDWARDS", "COLLINS", "REYES", "STEWART",
    "MORRIS", "MORALES", "MURPHY", "COOK", "ROGERS", "GUTIERREZ", "ORTIZ", "MORGAN", "COOPER", "PETERSON",
    "BAILEY", "REED", "KELLY", "HOWARD", "RAMOS", "KIM", "COX", "WARD", "RICHARDSON", "WATSON",
    "BROOKS", "CHAVEZ", "WOOD", "JAMES", "BENNETT", "GRAY", "MENDOZA", "RUIZ", "HUGHES", "PRICE",
    "ALVAREZ", "CASTILLO", "SANDERS", "PATEL", "MYERS", "LONG", "ROSS", "FOSTER", "JIMENEZ",
}

_FA_EMPLOYER_RE = re.compile(
    r"\b("
    r"USAID|U\.?S\.?\s*AGENCY\s+FOR\s+INT|PROJECT\s+HOPE|MERCY[-\s]?USA|"
    r"JSI\s+RESEARCH|JOHN\s+SNOW|WORLD\s+EDUCATION|"
    r"CHEMONICS|DAI\s+GLOBAL|DEVELOPMENT\s+ALTERNATIVES|TETRA\s+TECH|"
    r"ABT\s+ASSOCIATES|ABT\s+GLOBAL|FHI\s*360|FAMILY\s+HEALTH\s+INT|"
    r"CARE\s+USA|CATHOLIC\s+RELIEF\s+SERVICES|SAVE\s+THE\s+CHILDREN|WORLD\s+VISION|"
    r"INTERNATIONAL\s+RESCUE\s+COMM|MERCY\s+CORPS|CHURCH\s+WORLD\s+SERVICE|"
    r"PACT\s+INC|WINROCK\s+INT|COUNTERPART\s+INT|CREATIVE\s+ASSOCIATES|"
    r"ASIA\s+FOUNDATION|MANAGEMENT\s+SCIENCES\s+FOR\s+HEALTH|RTI\s+INT|RESEARCH\s+TRIANGLE\s+INST|"
    r"PATHFINDER\s+INT|INTRAHEALTH|GLOBAL\s+COMMUNITIES|CHF\s+INT|"
    r"POPULATION\s+SERVICES\s+INT|POPULATION\s+COUNCIL|ACDI[\s/]VOCA|"
    r"BANCROFT\s+GLOBAL|INTERACTION|CEPPS|"
    r"NATIONAL\s+DEMOCRATIC\s+INST|INTERNATIONAL\s+REPUBLICAN\s+INST|IFES|"
    r"FREEDOM\s+HOUSE|OXFAM\s+AMERICA|HIAS|ELIZABETH\s+GLASER|AMREF|ENGENDERHEALTH|"
    r"FINCA\s+INT|HEARTLAND\s+ALLIANCE|EDUCATION\s+DEVELOPMENT\s+CENTER|"
    r"ICF\s+INT|DYNCORP|PALLADIUM\s+INT|DT\s+GLOBAL|PANAGORA|BANYAN\s+GLOBAL|"
    r"UNIVERSITY\s+RESEARCH\s+CO|AMERICARES|DIRECT\s+RELIEF|PARTNERS\s+IN\s+HEALTH|"
    r"GLOBAL\s+FUND|GAVI\s+ALLIANCE|OPEN\s+SOCIETY\s+FOUNDATION|BILL\s*&\s*MELINDA\s+GATES\s+FOUNDATION"
    r")\b",
    re.IGNORECASE,
)

_HONORIFIC_RE = re.compile(
    r"^(MR|MS|MRS|MISS|DR|HON|AMB|AMBASSADOR|GEN|GENERAL|COL|REV|PROF|SEN|REP|GOV|SIR|LADY)\s+"
)
_SUFFIX_RE = re.compile(
    r"\s+(PHD|MD|JD|CPA|ESQ|MBA|RN|MPH|MPA|DDS|DO|DVM|CFA|CFP|JR|SR|II|III|IV|V|RET)$"
)
_ORG_STOPWORDS = {
    "THE", "AND", "FOR", "INC", "CORP", "CORPORATION", "LLC", "LLP", "LTD", "FOUNDATION",
    "INTERNATIONAL", "NATIONAL", "GLOBAL", "AMERICAN", "AMERICA", "UNITED", "STATES",
    "CENTER", "INSTITUTE", "COUNCIL", "ASSOCIATION", "FUND", "GROUP", "PROJECT", "PROGRAM",
    "HEALTH", "WORLD", "DEVELOPMENT", "SERVICES", "RESEARCH", "TRAINING", "EDUCATION",
    "RELIEF", "PARTNERS", "SOCIETY", "COMMITTEE", "COMMUNITY", "ALLIANCE", "NETWORK",
}

_CYCLE_SCHEMA = pa.schema(
    [
        ("cycle_year", pa.int32()),
        ("fl_key", pa.string()),
        ("middle_initial", pa.string()),
        ("donor_name_raw", pa.string()),
        ("donor_state", pa.string()),
        ("donor_city", pa.string()),
        ("donor_zip5", pa.string()),
        ("donor_employer", pa.string()),
        ("donor_occupation", pa.string()),
        ("match_basis", pa.string()),
        ("cmte_id", pa.string()),
        ("cmte_name", pa.string()),
        ("cmte_category", pa.string()),
        ("cmte_party", pa.string()),
        ("connected_org", pa.string()),
        ("txn_date", pa.string()),
        ("amount_usd", pa.float64()),
    ]
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def parse_fec_donor_name(raw: str) -> tuple[str, str | None, str]:
    """Parse FEC 'LAST, FIRST MIDDLE' into (fl_key, middle_initial, last_name)."""
    s = (raw or "").upper().strip()
    if not s:
        return "", None, ""
    s = re.sub(r"\([^)]*\)|\"[^\"]*\"", " ", s)
    s = re.sub(r"\b([OD])['’]([A-Z])", r"\1\2", s)
    if "," in s:
        last_part, first_part = s.split(",", 1)
        s = f"{first_part.strip()} {last_part.strip()}"
    s = re.sub(r"[^A-Z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for _ in range(2):
        s = _HONORIFIC_RE.sub("", s).strip()
        s = _SUFFIX_RE.sub("", s).strip()
    toks = s.split()
    if len(toks) < 2 or len(toks[0]) < 2 or len(toks[-1]) < 2:
        return "", None, ""
    first, last = toks[0], toks[-1]
    mi = toks[1][0] if len(toks) >= 3 else None
    return f"{first} {last}", mi, last


def _extract_org_tokens(org_names: list[str]) -> set[str]:
    toks: set[str] = set()
    for nm in org_names:
        for t in re.findall(r"[A-Z]{5,}", (nm or "").upper()):
            if t not in _ORG_STOPWORDS:
                toks.add(t)
    return toks


def load_target_people_index(
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Load clean Board, C-Suite, Gov, Lobbyist & Power Connector target index for O(1) FEC matching."""
    roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
    conn_p = parquet_root / "stage1c" / "people_power_connectors.parquet"
    lda_p = parquet_root / "stage1c" / "senate_lda_foreign_aid_lobbyists_1999_2026.parquet"
    wiki_p = parquet_root / "stage1c" / "wikidata_historical_leadership_1946_2026.parquet"

    targets: dict[str, dict[str, Any]] = {}
    last_names: set[str] = set()

    def _add_target(
        fl_key: str,
        mi: str | None,
        states: set[str],
        zips: set[str],
        org_toks: set[str],
        priority: bool,
    ) -> None:
        if not fl_key or " " not in fl_key:
            return
        last = fl_key.rsplit(" ", 1)[1]
        last_names.add(last)
        rec = targets.get(fl_key)
        if rec is None:
            rec = {"mis": set(), "states": set(), "zips": set(), "org_toks": set(), "priority": priority, "last": last}
            targets[fl_key] = rec
        if mi:
            rec["mis"].add(mi)
        for st in states:
            if st:
                rec["states"].update(_METRO_STATE_CLUSTERS.get(st, {st}))
        for z in zips:
            if z and len(z) == 5:
                rec["zips"].add(z)
        rec["org_toks"].update(org_toks)
        if priority:
            rec["priority"] = True

    with memory_duckdb() as conn:
        bmf_p = parquet_root / "irs_eo_bmf.parquet"
        bmf_zip_sql = (
            f"SELECT ein, MAX(LEFT(REGEXP_REPLACE(COALESCE(zip5, ''), '[^0-9]', '', 'g'), 5)) AS org_zip5 FROM read_parquet('{_esc(bmf_p)}') GROUP BY ein"
            if bmf_p.exists()
            else "SELECT NULL::VARCHAR AS ein, NULL::VARCHAR AS org_zip5 WHERE FALSE"
        )
        if roles_p.exists():
            # Include all Power Connectors + all clean USAID-funded NGO Board/C-Suite + Gov/FFATA/SEC/SchedL
            conn_fls_sql = (
                f"SELECT DISTINCT fl_key FROM read_parquet('{_esc(conn_p)}')"
                if conn_p.exists()
                else "SELECT NULL::VARCHAR AS fl_key WHERE FALSE"
            )
            rows = conn.execute(
                f"""
                WITH bare_cnt AS (
                    SELECT fl_key, COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' THEN org_id END) AS ngo_cnt
                    FROM read_parquet('{_esc(roles_p)}')
                    GROUP BY fl_key
                ),
                conns AS ({conn_fls_sql}),
                bmf_z AS ({bmf_zip_sql}),
                eligible AS (
                    SELECT r.fl_key, r.middle_initial, r.org_state, bz.org_zip5, r.org_name,
                           (c.fl_key IS NOT NULL) AS is_conn
                    FROM read_parquet('{_esc(roles_p)}') r
                    JOIN bare_cnt b USING (fl_key)
                    LEFT JOIN conns c USING (fl_key)
                    LEFT JOIN bmf_z bz ON r.org_id = bz.ein
                    WHERE b.ngo_cnt <= 15
                      AND (
                          c.fl_key IS NOT NULL
                          OR (r.org_usaid_usd_2026 >= 1000000 AND r.role_tier IN ('C_SUITE', 'BOARD'))
                          OR r.source_ledger IN ('OPM_PLUM_BOOK', 'CONGRESS_COMMITTEE', 'SEC_FORM4_INSIDER', 'USASPENDING_FFATA', 'IRS_990_SCHED_L')
                      )
                )
                SELECT fl_key,
                       LIST(DISTINCT middle_initial) FILTER (WHERE middle_initial IS NOT NULL) AS mis,
                       LIST(DISTINCT UPPER(org_state)) FILTER (WHERE org_state IS NOT NULL AND LENGTH(org_state) = 2) AS sts,
                       LIST(DISTINCT org_zip5) FILTER (WHERE org_zip5 IS NOT NULL AND LENGTH(org_zip5) = 5) AS zips,
                       LIST(DISTINCT org_name) AS orgs,
                       BOOL_OR(is_conn) AS is_conn
                FROM eligible
                GROUP BY fl_key
                """
            ).fetchall()
            for fl_k, mis, sts, zips, orgs, is_conn in rows:
                toks = _extract_org_tokens([str(o) for o in (orgs or [])[:25]])
                st_set = {str(s).upper() for s in (sts or []) if s}
                zip_set = {str(z) for z in (zips or []) if z}
                mi_list = [str(m) for m in (mis or []) if m]
                if not mi_list:
                    _add_target(str(fl_k), None, st_set, zip_set, toks, bool(is_conn))
                else:
                    for m in mi_list:
                        _add_target(str(fl_k), m, st_set, zip_set, toks, bool(is_conn))

        # Add Senate LDA foreign-aid lobbyists (1999–2026) — DC/MD/VA metro default
        if lda_p.exists():
            for (lname, clients) in conn.execute(
                f"SELECT lobbyist_name, LIST(DISTINCT client_name) FROM read_parquet('{_esc(lda_p)}') GROUP BY 1"
            ).fetchall():
                fl_k, mi, _ = parse_fec_donor_name(str(lname))
                if fl_k:
                    _add_target(fl_k, mi, {"DC", "MD", "VA"}, set(), _extract_org_tokens([str(c) for c in (clients or [])]), True)

        # Add Wikidata historical leaders (1946–2026)
        if wiki_p.exists():
            for (pname, org) in conn.execute(
                f"SELECT person_name, org_or_office FROM read_parquet('{_esc(wiki_p)}')"
            ).fetchall():
                fl_k, mi, _ = parse_fec_donor_name(str(pname))
                if fl_k:
                    _add_target(fl_k, mi, {"DC", "MD", "VA", "NY"}, set(), _extract_org_tokens([str(org)]), True)

    return targets, last_names


def _classify_committee(cmte_id: str, cmte_tp: str, cmte_dsgn: str, cmte_nm: str) -> str:
    if cmte_id in _CONDUIT_CMTE_IDS or cmte_tp in ("V", "W"):
        return "CONDUIT"
    if cmte_tp in ("O", "U"):
        return "SUPER_PAC"
    if cmte_dsgn == "D":
        return "LEADERSHIP_PAC"
    if cmte_tp in ("H", "S", "P"):
        return "CANDIDATE"
    if cmte_tp in ("X", "Y", "Z"):
        return "PARTY"
    if cmte_tp in ("Q", "N"):
        # Catch early-era independent-expenditure committees labeled PAC
        if "SUPER PAC" in cmte_nm.upper():
            return "SUPER_PAC"
        return "PAC"
    return "OTHER"


def _normalize_party(raw: str) -> str:
    p = (raw or "").strip().upper()
    if p in ("DEM", "DFL", "DEMOCRATIC"):
        return "DEM"
    if p in ("REP", "GOP", "REPUBLICAN"):
        return "REP"
    if p in ("IND", "IDP", "LIB", "GRE", "CON", "NNE", "NON", "OTH"):
        return p[:3]
    return ""


def fetch_cycle_committees(cycle_year: int) -> dict[str, tuple[str, str, str, str]]:
    """Fetch `cn{YY}.zip` + `cm{YY}.zip` (<1.2 MB total) and return cmte_id -> (name, category, party, connected_org)."""
    yy = str(cycle_year)[-2:]
    cand_party: dict[str, str] = {}
    cmtes: dict[str, tuple[str, str, str, str]] = {}

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        # 1. Candidate master cn{YY}.zip -> resolves party for House/Senate/Presidential committees
        try:
            r_cn = client.get(f"https://www.fec.gov/files/bulk-downloads/{cycle_year}/cn{yy}.zip")
            if r_cn.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r_cn.content)) as zf:
                    txt_name = next((n for n in zf.namelist() if n.lower().endswith(".txt")), zf.namelist()[0])
                    for line in zf.read(txt_name).decode("latin-1", errors="ignore").splitlines():
                        parts = line.split("|")
                        if len(parts) >= 3:
                            cid = parts[0].strip().upper()
                            pty = _normalize_party(parts[2])
                            if cid and pty:
                                cand_party[cid] = pty
        except Exception:
            pass

        # 2. Committee master cm{YY}.zip
        r_cm = client.get(f"https://www.fec.gov/files/bulk-downloads/{cycle_year}/cm{yy}.zip")
        if r_cm.status_code != 200:
            return cmtes
        with zipfile.ZipFile(io.BytesIO(r_cm.content)) as zf:
            txt_name = next((n for n in zf.namelist() if n.lower().endswith(".txt")), zf.namelist()[0])
            for line in zf.read(txt_name).decode("latin-1", errors="ignore").splitlines():
                parts = line.split("|")
                if len(parts) < 11:
                    continue
                cmte_id = parts[0].strip().upper()
                cmte_nm = parts[1].strip()
                cmte_dsgn = parts[8].strip().upper() if len(parts) > 8 else ""
                cmte_tp = parts[9].strip().upper() if len(parts) > 9 else ""
                pty = _normalize_party(parts[10]) if len(parts) > 10 else ""
                conn_org = parts[13].strip() if len(parts) > 13 else ""
                cand_id = parts[14].strip().upper() if len(parts) > 14 else ""
                if not pty and cand_id:
                    pty = cand_party.get(cand_id, "")
                # Infer party from well-known national committee names if blank
                if not pty:
                    u = cmte_nm.upper()
                    if any(k in u for k in ("DEMOCRAT", "DCCC", "DSCC", "DNC ", "ACTBLUE", "PRIORITIES USA", "FUTURE FORWARD", "HOUSE MAJORITY PAC", "SENATE MAJORITY PAC", "EMILY'S LIST", "EMILYS LIST")):
                        pty = "DEM"
                    elif any(k in u for k in ("REPUBLICAN", "NRCC", "NRSC", "RNC ", "WINRED", "MAGA INC", "CONGRESSIONAL LEADERSHIP FUND", "SENATE LEADERSHIP FUND", "CLUB FOR GROWTH")):
                        pty = "REP"
                cat = _classify_committee(cmte_id, cmte_tp, cmte_dsgn, cmte_nm)
                cmtes[cmte_id] = (cmte_nm[:140], cat, pty, conn_org[:100])
    return cmtes


def ingest_fec_cycle(
    cycle_year: int,
    *,
    targets: dict[str, dict[str, Any]],
    last_names: set[str],
    cycles_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream-filter one FEC biennial cycle (`indiv{YY}.zip` -> `itcont.txt`) directly via curl|bsdtar."""
    cycles_dir.mkdir(parents=True, exist_ok=True)
    out_p = cycles_dir / f"cycle={cycle_year}.parquet"
    if out_p.exists() and not overwrite:
        cnt = pq.read_metadata(out_p).num_rows
        return {"cycle": cycle_year, "status": "cached", "matched_rows": cnt, "path": str(out_p)}

    yy = str(cycle_year)[-2:]
    cmtes = fetch_cycle_committees(cycle_year)
    url = f"https://www.fec.gov/files/bulk-downloads/{cycle_year}/indiv{yy}.zip"

    # Zero-disk streaming pipeline: curl -sSL <url> | bsdtar -q -xOf - 'itcont.txt'
    # `-q` (--fast-read) stops the instant `itcont.txt` ends without streaming duplicate `by_date/*.txt` members!
    curl_proc = subprocess.Popen(
        ["curl", "-sSL", "--fail", "--retry", "2", "-A", _HEADERS["User-Agent"], url],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    tar_proc = subprocess.Popen(
        ["bsdtar", "-q", "-xOf", "-", "itcont.txt"],
        stdin=curl_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert curl_proc.stdout is not None
    curl_proc.stdout.close()

    matched: list[dict[str, Any]] = []
    scanned = 0
    fa_emp_re = _FA_EMPLOYER_RE
    conduit_ids = _CONDUIT_CMTE_IDS

    assert tar_proc.stdout is not None
    for raw_bytes in tar_proc.stdout:
        scanned += 1
        line = raw_bytes.decode("latin-1", errors="ignore")
        parts = line.split("|")
        if len(parts) < 16:
            continue

        # 1. Skip JFC memo duplicates, conduit pass-throughs, and 24T conduit earmarks (duplicates recipient 15E)
        if len(parts) > 18 and parts[18] == "X":
            continue
        txn_tp = parts[5].strip().upper()
        if txn_tp == "24T":
            continue
        cmte_id = parts[0].strip().upper()
        if cmte_id in conduit_ids:
            continue
        ent_tp = parts[6].strip().upper()
        if ent_tp and ent_tp != "IND":
            continue

        donor_raw = parts[7].strip()
        if not donor_raw:
            continue
        employer = parts[11].strip()

        # 2. Fast pre-filter before regex / full name parsing: check surname OR employer
        is_emp_hit = bool(employer and fa_emp_re.search(employer))
        if not is_emp_hit:
            # Extract quick surname token (FEC format is "LAST, FIRST")
            comma = donor_raw.find(",")
            if comma > 1:
                quick_last = donor_raw[:comma].strip().upper()
                if " " in quick_last:
                    quick_last = quick_last.rsplit(" ", 1)[-1]
                if quick_last not in last_names:
                    continue
            else:
                quick_last = donor_raw.rsplit(" ", 1)[-1].upper()
                if quick_last not in last_names:
                    continue

        fl_key, donor_mi, last_nm = parse_fec_donor_name(donor_raw)
        if not fl_key:
            continue

        state = parts[9].strip().upper()[:2]
        zip5 = re.sub(r"[^0-9]", "", parts[10])[:5]
        match_basis: str | None = None

        if is_emp_hit:
            match_basis = "EMPLOYER_VERIFIED"
        else:
            trec = targets.get(fl_key)
            if trec is None:
                continue
            # Middle-initial compatibility check: reject explicit MI conflict
            t_mis: set[str] = trec["mis"]
            if donor_mi and t_mis and (donor_mi not in t_mis):
                continue

            # High-precision corroboration: employer org token OR (exact middle_initial + ZIP5)
            emp_up = employer.upper()
            org_tok_hit = bool(emp_up and any(tok in emp_up for tok in trec["org_toks"]))
            zip5_hit = bool(zip5 and len(zip5) == 5 and zip5 in trec["zips"])
            mi_exact = bool(donor_mi and donor_mi in t_mis)

            if org_tok_hit:
                match_basis = "EMPLOYER_ORG_TOKEN"
            elif zip5_hit and mi_exact:
                match_basis = "ZIP5_MI_VERIFIED"
            else:
                # Reject bare (first, last, state) collisions without employer/org-token or MI+ZIP5 corroboration
                continue

        cmte_info = cmtes.get(cmte_id)
        if cmte_info is not None:
            cmte_nm, cmte_cat, cmte_pty, conn_org = cmte_info
            if cmte_cat == "CONDUIT":
                continue
        else:
            cmte_nm, cmte_cat, cmte_pty, conn_org = cmte_id, "OTHER", "", ""

        try:
            amt = float(parts[14].strip())
        except ValueError:
            continue
        # Preserve negative refund offsets (e.g. 22Y refunds / adjustments); skip exact $0 rows
        if amt == 0.0:
            continue

        matched.append(
            {
                "cycle_year": cycle_year,
                "fl_key": fl_key,
                "middle_initial": donor_mi,
                "donor_name_raw": donor_raw[:100],
                "donor_state": state,
                "donor_city": parts[8].strip().upper()[:50],
                "donor_zip5": zip5,
                "donor_employer": employer[:100],
                "donor_occupation": parts[12].strip()[:80],
                "match_basis": match_basis,
                "cmte_id": cmte_id,
                "cmte_name": cmte_nm,
                "cmte_category": cmte_cat,
                "cmte_party": cmte_pty,
                "connected_org": conn_org,
                "txn_date": parts[13].strip()[:10],
                "amount_usd": amt,
            }
        )

    tar_proc.wait()
    if curl_proc.poll() is None:
        curl_proc.terminate()
    try:
        curl_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        curl_proc.kill()

    tbl = pa.Table.from_pylist(matched, schema=_CYCLE_SCHEMA)
    pq.write_table(tbl, out_p, compression="zstd")
    return {
        "cycle": cycle_year,
        "status": "ingested",
        "rows_scanned": scanned,
        "matched_rows": len(matched),
        "super_pac_rows": sum(1 for r in matched if r["cmte_category"] == "SUPER_PAC"),
        "pac_rows": sum(1 for r in matched if r["cmte_category"] in ("PAC", "LEADERSHIP_PAC")),
        "path": str(out_p),
    }


def _fmt_usd_short(val: float) -> str:
    if val >= 1_000_000:
        return f"${val / 1e6:.2f}M"
    if val >= 1_000:
        return f"${val / 1e3:.1f}K"
    return f"${val:,.0f}"


def build_fec_person_highlights(parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Aggregate all ingested cycle partitions into per-person political & PAC/Super PAC highlights."""
    stage1c_dir = parquet_root / "stage1c"
    cycles_dir = stage1c_dir / "fec_cycles"
    part_files = sorted(cycles_dir.glob("cycle=*.parquet"))
    highlights_out = stage1c_dir / "fec_person_highlights.parquet"
    summary_out = stage1c_dir / "fec_people_summary.json"

    if not part_files:
        return {"rows": 0, "cycles": []}

    glob_p = _esc(cycles_dir / "cycle=*.parquet")
    # Strict high-precision corroboration fence:
    # Keep ONLY FEC rows backed by:
    #   1. EMPLOYER_VERIFIED (direct USAID NGO / Beltway contractor employer match), OR
    #   2. EMPLOYER_ORG_TOKEN (FEC employer shares distinctive org token with person's NGO/company), OR
    #   3. ZIP5_MI_VERIFIED (exact middle initial + exact org ZIP5).
    # NEVER surface bare (first, last, state) collisions!
    with memory_duckdb() as conn:
        # Roll up per (fl_key, middle_initial_group) + compute top PACs, Super PACs & candidates
        agg_sql = f"""
        WITH raw AS (
            SELECT
                *,
                match_basis AS verified_basis
            FROM read_parquet('{glob_p}', union_by_name=true)
            WHERE match_basis IN ('EMPLOYER_VERIFIED', 'EMPLOYER_ORG_TOKEN', 'ZIP5_MI_VERIFIED')
        ),
        mi_cnt AS (
            SELECT fl_key, COUNT(DISTINCT middle_initial) FILTER (WHERE middle_initial IS NOT NULL) AS distinct_mis
            FROM raw
            GROUP BY fl_key
        ),
        norm AS (
            SELECT
                r.*,
                CASE
                    WHEN m.distinct_mis > 1 THEN r.fl_key || '|' || COALESCE(r.middle_initial, '?')
                    ELSE r.fl_key
                END AS person_key
            FROM raw r
            JOIN mi_cnt m USING (fl_key)
        ),
        per_cmte AS (
            SELECT
                person_key,
                cmte_name,
                cmte_category,
                MAX(cmte_party) AS cmte_party,
                SUM(amount_usd) AS cmte_usd
            FROM norm
            GROUP BY 1, 2, 3
        ),
        top_sp AS (
            SELECT person_key,
                   STRING_AGG(cmte_name || ' ($' || CAST(ROUND(cmte_usd) AS BIGINT) || ')', ' | ' ORDER BY cmte_usd DESC) AS sp_list
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY person_key ORDER BY cmte_usd DESC) AS rn
                FROM per_cmte
                WHERE cmte_category = 'SUPER_PAC'
            )
            WHERE rn <= 4
            GROUP BY person_key
        ),
        top_pac AS (
            SELECT person_key,
                   STRING_AGG(cmte_name || ' ($' || CAST(ROUND(cmte_usd) AS BIGINT) || ')', ' | ' ORDER BY cmte_usd DESC) AS pac_list
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY person_key ORDER BY cmte_usd DESC) AS rn
                FROM per_cmte
                WHERE cmte_category IN ('PAC', 'LEADERSHIP_PAC')
            )
            WHERE rn <= 4
            GROUP BY person_key
        ),
        top_rec AS (
            SELECT person_key,
                   STRING_AGG(
                       cmte_name ||
                       CASE WHEN cmte_category = 'SUPER_PAC' THEN ' [Super PAC]'
                            WHEN cmte_category = 'LEADERSHIP_PAC' THEN ' [Leadership PAC]'
                            WHEN cmte_category = 'PAC' THEN ' [PAC]'
                            WHEN cmte_category = 'PARTY' THEN ' [Party]'
                            ELSE '' END,
                       '; ' ORDER BY cmte_usd DESC
                   ) AS rec_list
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY person_key ORDER BY cmte_usd DESC) AS rn
                FROM per_cmte
            )
            WHERE rn <= 4
            GROUP BY person_key
        ),
        base AS (
            SELECT
                person_key,
                MAX(fl_key) AS fl_key,
                CASE WHEN COUNT(DISTINCT middle_initial) FILTER (WHERE middle_initial IS NOT NULL) = 1
                     THEN MAX(middle_initial) ELSE NULL END AS middle_initial,
                MIN(CASE verified_basis
                    WHEN 'EMPLOYER_VERIFIED' THEN '1_EMPLOYER_VERIFIED'
                    WHEN 'EMPLOYER_ORG_TOKEN' THEN '2_EMPLOYER_ORG_TOKEN'
                    WHEN 'ZIP5_MI_VERIFIED' THEN '3_ZIP5_MI_VERIFIED'
                    ELSE '4_CITY_STATE_MI_VERIFIED' END) AS best_match_rank,
                MIN(cycle_year) AS min_cycle,
                MAX(cycle_year) AS max_cycle,
                COUNT(DISTINCT cycle_year) AS cycles_active,
                COUNT(*) AS contribution_count,
                SUM(amount_usd) AS total_given_usd,
                SUM(CASE WHEN cmte_party = 'DEM' THEN amount_usd ELSE 0.0 END) AS dem_usd,
                SUM(CASE WHEN cmte_party = 'REP' THEN amount_usd ELSE 0.0 END) AS rep_usd,
                SUM(CASE WHEN cmte_party NOT IN ('DEM', 'REP') THEN amount_usd ELSE 0.0 END) AS other_party_usd,
                SUM(CASE WHEN cmte_category = 'SUPER_PAC' THEN amount_usd ELSE 0.0 END) AS super_pac_usd,
                COUNT(DISTINCT CASE WHEN cmte_category = 'SUPER_PAC' THEN cmte_id END) AS super_pac_count,
                SUM(CASE WHEN cmte_category IN ('PAC', 'LEADERSHIP_PAC') THEN amount_usd ELSE 0.0 END) AS pac_usd,
                COUNT(DISTINCT CASE WHEN cmte_category IN ('PAC', 'LEADERSHIP_PAC') THEN cmte_id END) AS pac_count,
                SUM(CASE WHEN cmte_category = 'CANDIDATE' THEN amount_usd ELSE 0.0 END) AS candidate_usd,
                SUM(CASE WHEN cmte_category = 'PARTY' THEN amount_usd ELSE 0.0 END) AS party_cmte_usd,
                LEFT(STRING_AGG(DISTINCT NULLIF(donor_employer, ''), ' | '), 200) AS employers_seen
            FROM norm
            GROUP BY person_key
        )
        SELECT
            b.person_key,
            b.fl_key,
            b.middle_initial,
            SUBSTR(b.best_match_rank, 3) AS match_confidence,
            b.min_cycle,
            b.max_cycle,
            b.cycles_active,
            b.contribution_count,
            ROUND(b.total_given_usd, 2) AS total_given_usd,
            ROUND(b.dem_usd, 2) AS dem_usd,
            ROUND(b.rep_usd, 2) AS rep_usd,
            ROUND(b.other_party_usd, 2) AS other_party_usd,
            CASE
                WHEN b.total_given_usd <= 0 THEN 'NONPARTY_PAC'
                WHEN b.other_party_usd / NULLIF(b.total_given_usd, 0) >= 0.60 THEN 'NONPARTY_PAC'
                WHEN b.dem_usd / NULLIF(b.total_given_usd, 0) >= 0.65 THEN 'DEM'
                WHEN b.rep_usd / NULLIF(b.total_given_usd, 0) >= 0.65 THEN 'REP'
                WHEN (b.dem_usd + b.rep_usd) > 0 THEN 'BIPARTISAN'
                ELSE 'NONPARTY_PAC'
            END AS party_lean,
            ROUND(b.super_pac_usd, 2) AS super_pac_usd,
            b.super_pac_count,
            ROUND(b.pac_usd, 2) AS pac_usd,
            b.pac_count,
            ROUND(b.candidate_usd, 2) AS candidate_usd,
            ROUND(b.party_cmte_usd, 2) AS party_cmte_usd,
            LEFT(COALESCE(sp.sp_list, ''), 280) AS super_pac_names,
            LEFT(COALESCE(pc.pac_list, ''), 280) AS top_pacs_summary,
            LEFT(COALESCE(rc.rec_list, ''), 320) AS top_recipients_summary,
            b.employers_seen
        FROM base b
        LEFT JOIN top_sp sp USING (person_key)
        LEFT JOIN top_pac pc USING (person_key)
        LEFT JOIN top_rec rc USING (person_key)
        WHERE b.total_given_usd >= 200.0
        """
        write_sorted_zstd_parquet(
            conn,
            agg_sql,
            highlights_out,
            order_by="total_given_usd DESC, fl_key",
        )

        stats = conn.execute(
            f"""
            SELECT
                COUNT(*) AS people,
                SUM(contribution_count) AS txns,
                SUM(total_given_usd) AS tot_usd,
                SUM(dem_usd) AS dem_usd,
                SUM(rep_usd) AS rep_usd,
                SUM(super_pac_usd) AS sp_usd,
                SUM(CASE WHEN super_pac_count > 0 THEN 1 ELSE 0 END) AS people_with_super_pac,
                SUM(CASE WHEN pac_count > 0 THEN 1 ELSE 0 END) AS people_with_pac,
                MIN(min_cycle) AS min_c,
                MAX(max_cycle) AS max_c
            FROM read_parquet('{_esc(highlights_out)}')
            """
        ).fetchone()

        top_donors = [
            {
                "fl_key": r[0],
                "middle_initial": r[1],
                "match_confidence": r[2],
                "cycles": f"{r[3]}–{r[4]}",
                "total_given_usd": float(r[5] or 0.0),
                "party_lean": r[6],
                "super_pac_usd": float(r[7] or 0.0),
                "pac_usd": float(r[8] or 0.0),
                "super_pac_names": r[9],
                "top_recipients_summary": r[10],
                "employers_seen": r[11],
            }
            for r in conn.execute(
                f"""
                SELECT fl_key, middle_initial, match_confidence, min_cycle, max_cycle,
                       total_given_usd, party_lean, super_pac_usd, pac_usd,
                       super_pac_names, top_recipients_summary, employers_seen
                FROM read_parquet('{_esc(highlights_out)}')
                ORDER BY total_given_usd DESC
                LIMIT 25
                """
            ).fetchall()
        ]

    summary = {
        "cycles_ingested": [int(p.stem.split("=")[1]) for p in part_files],
        "unique_donors": int(stats[0] or 0),
        "total_contributions": int(stats[1] or 0),
        "total_given_usd": round(float(stats[2] or 0.0), 2),
        "dem_usd": round(float(stats[3] or 0.0), 2),
        "rep_usd": round(float(stats[4] or 0.0), 2),
        "super_pac_usd": round(float(stats[5] or 0.0), 2),
        "people_with_super_pac": int(stats[6] or 0),
        "people_with_pac": int(stats[7] or 0),
        "min_cycle": int(stats[8]) if stats[8] else None,
        "max_cycle": int(stats[9]) if stats[9] else None,
        "top_donors": top_donors,
        "highlights_parquet": str(highlights_out),
    }
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_cycles_arg(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(1980, 2027, 2))
    out: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            lo, hi = int(a), int(b)
            for yr in range(lo, hi + 1, 2):
                if yr % 2 == 0 and 1980 <= yr <= 2026:
                    out.add(yr)
        else:
            yr = int(p)
            if yr % 2 == 0 and 1980 <= yr <= 2026:
                out.add(yr)
    return sorted(out)


_WORKER_TARGETS: dict[str, dict[str, Any]] = {}
_WORKER_LAST_NAMES: set[str] = set()


def _init_fec_worker(parquet_root_str: str) -> None:
    global _WORKER_TARGETS, _WORKER_LAST_NAMES
    _WORKER_TARGETS, _WORKER_LAST_NAMES = load_target_people_index(Path(parquet_root_str))


def _run_fec_cycle_worker(cycle_year: int, cycles_dir_str: str, overwrite: bool) -> dict[str, Any]:
    return ingest_fec_cycle(
        cycle_year,
        targets=_WORKER_TARGETS,
        last_names=_WORKER_LAST_NAMES,
        cycles_dir=Path(cycles_dir_str),
        overwrite=overwrite,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-filter FEC 1980–2026 contributions & PAC/Super PAC ties.")
    ap.add_argument("--cycles", default="1980-2016,2024,2026", help="Even cycle years, e.g. '1980-2014,2024,2026' or 'all'")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent cycle stream workers")
    ap.add_argument("--overwrite", action="store_true", help="Re-stream cycles even if cached")
    ap.add_argument("--rebuild-only", action="store_true", help="Only rebuild fec_person_highlights.parquet from cached cycles")
    args = ap.parse_args()

    stage1c_dir = PARQUET_DIR / "stage1c"
    cycles_dir = stage1c_dir / "fec_cycles"

    if not args.rebuild_only:
        cycles = _parse_cycles_arg(args.cycles)
        pending = [cy for cy in cycles if args.overwrite or not (cycles_dir / f"cycle={cy}.parquet").exists()]
        cached = [cy for cy in cycles if cy not in pending]
        if cached:
            print(f"Skipping {len(cached)} cached FEC cycles: {cached}", flush=True)
        if pending:
            print(f"Streaming {len(pending)} FEC cycles across {max(1, min(args.workers, len(pending)))} processes: {pending}", flush=True)
            with ProcessPoolExecutor(
                max_workers=max(1, min(args.workers, len(pending))),
                initializer=_init_fec_worker,
                initargs=(str(PARQUET_DIR),),
            ) as ex:
                futs = {
                    ex.submit(_run_fec_cycle_worker, cy, str(cycles_dir), args.overwrite): cy
                    for cy in pending
                }
                for fut in as_completed(futs):
                    cy = futs[fut]
                    try:
                        res = fut.result()
                        print(f"  [FEC {cy}] {json.dumps(res)}", flush=True)
                    except Exception as exc:
                        print(f"  [FEC {cy}] ERROR: {exc}", file=sys.stderr, flush=True)

    print("Building fec_person_highlights.parquet...", flush=True)
    summary = build_fec_person_highlights(PARQUET_DIR)
    print(
        f"=== FEC Highlights ({summary.get('min_cycle')}–{summary.get('max_cycle')}) ===\n"
        f"  Unique Donors: {summary.get('unique_donors', 0):,} | "
        f"Contributions: {summary.get('total_contributions', 0):,} | "
        f"Total: {_fmt_usd_short(summary.get('total_given_usd', 0.0))} "
        f"(Dem: {_fmt_usd_short(summary.get('dem_usd', 0.0))}, Rep: {_fmt_usd_short(summary.get('rep_usd', 0.0))}) | "
        f"Super PACs: {summary.get('people_with_super_pac', 0):,} people ({_fmt_usd_short(summary.get('super_pac_usd', 0.0))}) | "
        f"PACs: {summary.get('people_with_pac', 0):,} people",
        flush=True,
    )


if __name__ == "__main__":
    main()
