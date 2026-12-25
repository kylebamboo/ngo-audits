"""Stage 1C / Phase 6 bulk public ledger ingesters (strictly local under data/parquet/stage1c/; 5 U.S.C. § 13107(c) fenced).

IMPORTANT: Nothing under `data/parquet/stage1c/` is ever exported to public CC0 Hugging Face repositories
(`src/ingest/export_hf.py`), respecting statutory restrictions on Congressional Financial Disclosures.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
from lxml import etree

from common.config import PARQUET_DIR, normalize_name
from common.parquet_io import write_arrow_sorted_zstd_parquet

STAGE1C_DIR = PARQUET_DIR / "stage1c"
OVERSIGHT_COMMITTEES = {"SSFR", "HSFA", "SSAP", "HSAP"}

_LEGISLATORS_URLS = {
    "current": "https://unitedstates.github.io/congress-legislators/legislators-current.json",
    "historical": "https://unitedstates.github.io/congress-legislators/legislators-historical.json",
    "committees_current": "https://unitedstates.github.io/congress-legislators/committees-current.json",
    "committee_membership": "https://unitedstates.github.io/congress-legislators/committee-membership-current.json",
}

_HEADERS = {"User-Agent": "UsaidAuditResearch contact@usaid-audit.org", "Accept": "application/json"}


def ingest_congress_committees(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Ingest unitedstates/congress-legislators (1947-2026) & USAID oversight committee rosters (SSFR/HSFA/SSAP/HSAP)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        leg_cur = client.get(_LEGISLATORS_URLS["current"]).json()
        leg_hist = client.get(_LEGISLATORS_URLS["historical"]).json()
        comm_mem = client.get(_LEGISLATORS_URLS["committee_membership"]).json()

    # Map bioguide_id -> list of current committee codes (including subcommittees like SSAP20, HSAP04).
    bio_to_comms: dict[str, list[str]] = {}
    for code, members in comm_mem.items():
        for m in members or []:
            bio = m.get("bioguide")
            if bio:
                bio_to_comms.setdefault(str(bio), []).append(str(code))

    rows: list[dict[str, Any]] = []
    for leg in leg_cur + leg_hist:
        ids = leg.get("id") or {}
        bio = ids.get("bioguide")
        if not bio:
            continue
        name = leg.get("name") or {}
        first = str(name.get("first") or "").strip()
        middle = str(name.get("middle") or "").strip()
        last = str(name.get("last") or "").strip()
        full = str(name.get("official_full") or f"{first} {middle} {last}").strip()
        full_norm = normalize_name(full)
        birth_year = None
        bday = (leg.get("bio") or {}).get("birthday")
        if bday and len(str(bday)) >= 4 and str(bday)[:4].isdigit():
            birth_year = int(str(bday)[:4])

        terms = leg.get("terms") or []
        if not terms:
            continue
        # Keep legislators serving from 1980 onward (covering our 1982-2026 990 + 1998-2026 FAC + 2001-2026 USAspending lake).
        max_end = max(str(t.get("end") or "0000") for t in terms)
        if max_end < "1980-01-01":
            continue

        cur_comms = sorted(set(bio_to_comms.get(str(bio), [])))
        oversight_comms = sorted({c[:4] for c in cur_comms if c[:4] in OVERSIGHT_COMMITTEES})

        for t in terms:
            t_start = str(t.get("start") or "")
            t_end = str(t.get("end") or "")
            if t_end < "1980-01-01":
                continue
            rows.append(
                {
                    "bioguide_id": str(bio),
                    "wikidata_qid": str(ids.get("wikidata") or ""),
                    "fec_ids_csv": "|".join(ids.get("fec") or []),
                    "first_name": first.upper(),
                    "middle_name": middle.upper(),
                    "last_name": last.upper(),
                    "full_name_norm": full_norm,
                    "birth_year": birth_year,
                    "chamber": "SENATE" if t.get("type") == "sen" else "HOUSE",
                    "state": str(t.get("state") or "").upper(),
                    "party": str(t.get("party") or ""),
                    "term_start": t_start,
                    "term_end": t_end,
                    "current_committees_csv": "|".join(cur_comms),
                    "is_current_usaid_oversight": bool(oversight_comms),
                    "oversight_committees_csv": "|".join(oversight_comms),
                }
            )

    tbl = pa.Table.from_pylist(rows)
    res = write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=out_dir / "congress_committees.parquet",
        order_by="bioguide_id, term_start",
    )
    return {
        "path": str(res.path),
        "rows": res.row_count,
        "bytes": res.bytes_on_disk,
        "unique_bioguides": len({r["bioguide_id"] for r in rows}),
        "current_oversight_bioguides": len({r["bioguide_id"] for r in rows if r["is_current_usaid_oversight"]}),
    }


def ingest_wikidata_kinship(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Pull CC0 public-domain family relations (P22/P25/P26/P40/P3373) for USAID oversight legislators via Wikidata SPARQL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cc_path = out_dir / "congress_committees.parquet"
    if not cc_path.exists():
        raise FileNotFoundError(f"Run ingest_congress_committees first; missing {cc_path}")

    import duckdb

    with duckdb.connect(":memory:") as conn:
        bios = [
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT bioguide_id FROM read_parquet('{cc_path}') WHERE is_current_usaid_oversight = TRUE ORDER BY 1"
            ).fetchall()
        ]

    # Query in batches of 80 bioguide IDs to keep SPARQL lightweight and polite.
    rel_map = {
        "P22": "FATHER",
        "P25": "MOTHER",
        "P26": "SPOUSE",
        "P40": "CHILD",
        "P3373": "SIBLING",
    }
    rows: list[dict[str, Any]] = []
    endpoint = "https://query.wikidata.org/sparql"

    with httpx.Client(headers={**_HEADERS, "Accept": "application/sparql-results+json"}, timeout=60.0) as client:
        for i in range(0, len(bios), 80):
            batch = bios[i : i + 80]
            vals = " ".join(f'"{b}"' for b in batch)
            sparql = f"""
            SELECT ?bioguide ?subject ?relProp ?relative ?relativeLabel ?relBirth WHERE {{
              VALUES ?bioguide {{ {vals} }}
              ?subject wdt:P1157 ?bioguide .
              VALUES ?relProp {{ wdt:P22 wdt:P25 wdt:P26 wdt:P40 wdt:P3373 }}
              ?subject ?relProp ?relative .
              OPTIONAL {{ ?relative wdt:P569 ?relBirth . }}
              SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
            }}
            """
            resp = client.get(endpoint, params={"query": sparql, "format": "json"})
            if resp.status_code != 200:
                continue
            data = resp.json()
            for b in data.get("results", {}).get("bindings", []):
                bio = b["bioguide"]["value"]
                subj_qid = b["subject"]["value"].rsplit("/", 1)[-1]
                prop = b["relProp"]["value"].rsplit("/", 1)[-1]
                rel_qid = b["relative"]["value"].rsplit("/", 1)[-1]
                rel_label = b.get("relativeLabel", {}).get("value", "")
                if not rel_label or rel_label == rel_qid:
                    continue
                bdate = b.get("relBirth", {}).get("value", "")
                byear = int(bdate[:4]) if len(bdate) >= 4 and bdate[:4].isdigit() else None
                rows.append(
                    {
                        "subject_bioguide_id": bio,
                        "subject_wikidata_qid": subj_qid,
                        "relation_type": rel_map.get(prop, prop),
                        "relative_wikidata_qid": rel_qid,
                        "relative_name_raw": rel_label,
                        "relative_name_norm": normalize_name(rel_label),
                        "relative_birth_year": byear,
                    }
                )

    schema = pa.schema(
        [
            ("subject_bioguide_id", pa.string()),
            ("subject_wikidata_qid", pa.string()),
            ("relation_type", pa.string()),
            ("relative_wikidata_qid", pa.string()),
            ("relative_name_raw", pa.string()),
            ("relative_name_norm", pa.string()),
            ("relative_birth_year", pa.int64()),
        ]
    )
    tbl = pa.Table.from_pylist(rows, schema=schema) if rows else pa.Table.from_pylist([], schema=schema)
    res = write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=out_dir / "wikidata_kinship_public.parquet",
        order_by="subject_bioguide_id, relation_type, relative_name_norm",
    )
    return {"path": str(res.path), "rows": res.row_count, "bytes": res.bytes_on_disk, "oversight_queried": len(bios)}


def ingest_house_fd_index(
    *,
    years: list[int] | None = None,
    out_dir: Path = STAGE1C_DIR,
) -> dict[str, Any]:
    """Stream House Clerk bulk FD/PTR XML indices (2018-2026). Strictly local per 5 U.S.C. § 13107(c)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target_years = years or list(range(2018, 2027))
    rows: list[dict[str, Any]] = []
    years_ok: list[int] = []

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        for yr in target_years:
            url = f"https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{yr}FD.zip"
            resp = client.get(url)
            if resp.status_code != 200:
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
                    if not xml_names:
                        continue
                    root = etree.fromstring(zf.read(xml_names[0]))
                    years_ok.append(yr)
                    for member in root.findall(".//Member"):
                        last = (member.findtext("Last") or "").strip()
                        first = (member.findtext("First") or "").strip()
                        ftype = (member.findtext("FilingType") or "").strip()
                        state_dst = (member.findtext("StateDst") or "").strip()
                        fdate = (member.findtext("FilingDate") or "").strip()
                        doc_id = (member.findtext("DocID") or "").strip()
                        if not doc_id:
                            continue
                        sub_dir = "ptr-pdfs" if ftype.upper() == "P" else "financial-pdfs"
                        rows.append(
                            {
                                "filing_year": yr,
                                "doc_id": doc_id,
                                "filing_type": ftype.upper(),
                                "first_name": first.upper(),
                                "last_name": last.upper(),
                                "full_name_norm": normalize_name(f"{first} {last}"),
                                "state_dst": state_dst.upper(),
                                "state": state_dst[:2].upper() if len(state_dst) >= 2 else "",
                                "filing_date": fdate,
                                "pdf_url": f"https://disclosures-clerk.house.gov/public_disc/{sub_dir}/{yr}/{doc_id}.pdf",
                            }
                        )
            except (zipfile.BadZipFile, etree.XMLSyntaxError):
                continue

    schema = pa.schema(
        [
            ("filing_year", pa.int64()),
            ("doc_id", pa.string()),
            ("filing_type", pa.string()),
            ("first_name", pa.string()),
            ("last_name", pa.string()),
            ("full_name_norm", pa.string()),
            ("state_dst", pa.string()),
            ("state", pa.string()),
            ("filing_date", pa.string()),
            ("pdf_url", pa.string()),
        ]
    )
    tbl = pa.Table.from_pylist(rows, schema=schema) if rows else pa.Table.from_pylist([], schema=schema)
    res = write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=out_dir / "house_fd_index.parquet",
        order_by="filing_year, filing_type, doc_id",
    )
    return {"path": str(res.path), "rows": res.row_count, "bytes": res.bytes_on_disk, "years_ok": years_ok}


def ingest_sec_edgar_issuers(*, out_dir: Path = STAGE1C_DIR) -> dict[str, Any]:
    """Fetch SEC EDGAR public company_tickers.json mapping CIK <-> Ticker <-> normalized issuer name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://www.sec.gov/files/company_tickers.json"
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()

    rows = []
    for entry in data.values():
        cik = str(entry.get("cik_str", "")).zfill(10)
        ticker = str(entry.get("ticker", "")).strip().upper()
        title = str(entry.get("title", "")).strip()
        if not title:
            continue
        rows.append(
            {
                "cik": cik,
                "ticker": ticker,
                "issuer_name_raw": title,
                "issuer_name_norm": normalize_name(title),
            }
        )

    tbl = pa.Table.from_pylist(rows)
    res = write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=out_dir / "sec_edgar_issuers.parquet",
        order_by="cik, ticker",
    )
    return {"path": str(res.path), "rows": res.row_count, "bytes": res.bytes_on_disk}


def run_all_stage1c() -> dict[str, Any]:
    """Execute all Tier-A Stage 1C ingesters (strictly local under data/parquet/stage1c/)."""
    return {
        "congress_committees": ingest_congress_committees(),
        "wikidata_kinship": ingest_wikidata_kinship(),
        "house_fd_index": ingest_house_fd_index(),
        "sec_edgar_issuers": ingest_sec_edgar_issuers(),
    }


if __name__ == "__main__":
    print(json.dumps(run_all_stage1c(), indent=2))
