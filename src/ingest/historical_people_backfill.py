"""Multi-decade Historical People Backfill (1946–2026, Local Stage 1C).

Extends the Board & C-Suite People Cross-Section beyond the 2009–2025 IRS XML e-file era
back to 1946 using two free, keyless, zero-CAPTCHA public archives:
  1. U.S. Senate Lobbying Disclosure Act API (`https://lda.gov/api/v1/filings/`, 1999–2026):
     Captures every registered lobbyist, their exact former federal `covered_position`,
     client NGO/contractor, registrant firm, and dollar amount across 27 years.
  2. Wikidata SPARQL (`https://query.wikidata.org/sparql`, 1946–2026, `wdt:P31 wd:Q5` humans only):
     Captures 80 years of USAID Administrators, State Dept. senior leadership, Peace Corps /
     MCC / DFC heads, and historical CEOs, Chairs, Founders, and Board Directors of major
     foreign-aid NGOs, foundations, and multilateral organizations.

Outputs (strictly fenced inside `data/parquet/stage1c/`):
  - `data/parquet/stage1c/senate_lda_foreign_aid_lobbyists_1999_2026.parquet`
  - `data/parquet/stage1c/wikidata_historical_leadership_1946_2026.parquet`
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import PARQUET_DIR

LDA_API_URL = "https://lda.gov/api/v1/filings/"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

# Target major USAID NGOs, foundations, and Beltway primes for 1999–2026 Senate LDA lookup
TARGET_LDA_CLIENTS = [
    "Chemonics",
    "Development Alternatives",
    "DAI Global",
    "Tetra Tech",
    "Abt Associates",
    "Family Health International",
    "FHI 360",
    "John Snow",
    "CARE USA",
    "Catholic Relief Services",
    "Save the Children",
    "World Vision",
    "International Rescue Committee",
    "Mercy Corps",
    "Project HOPE",
    "Mercy-USA",
    "Church World Service",
    "InterAction",
    "Management Sciences for Health",
    "RTI International",
    "Research Triangle Institute",
    "Pact",
    "Winrock International",
    "Counterpart International",
    "Creative Associates",
    "Asia Foundation",
    "PATH",
    "Global Communities",
    "Population Services International",
    "International Republican Institute",
    "National Democratic Institute",
    "International Foundation for Electoral Systems",
    "Freedom House",
    "Oxfam America",
    "HIAS",
    "ACDI/VOCA",
    "Education Development Center",
    "DynCorp",
    "ICF International",
    "Gavi",
]

# Real human senior U.S. foreign-aid & diplomatic offices (1946–2026)
WIKIDATA_OFFICE_QIDS = {
    "Q4683563": "Administrator of USAID",
    "Q5261057": "Deputy Administrator of USAID",
    "Q14213": "U.S. Secretary of State",
    "Q1204207": "U.S. Deputy Secretary of State",
    "Q16147272": "U.S. Ambassador to the United Nations",
    "Q5280477": "Director of the Peace Corps",
    "Q7892412": "Under Secretary of State for Political Affairs",
    "Q19868323": "U.S. Global AIDS Coordinator (PEPFAR)",
}

# Major foreign-aid NGOs, foundations & multilaterals (1946–2026)
WIKIDATA_ORG_QIDS = [
    "Q217072",    # USAID
    "Q1022871",   # CARE
    "Q7249129",   # Project HOPE
    "Q1666779",   # International Rescue Committee
    "Q1052950",   # Catholic Relief Services
    "Q215934",    # Save the Children
    "Q749996",    # World Vision International
    "Q1921549",   # Mercy Corps
    "Q178652",    # Oxfam
    "Q3520025",   # The Asia Foundation
    "Q646421",    # Freedom House
    "Q1666782",   # International Republican Institute
    "Q1967070",   # National Democratic Institute
    "Q1139850",   # Atlantic Council
    "Q1053839",   # CSIS
    "Q663355",    # Brookings Institution
    "Q1043528",   # Carter Center
    "Q7164",      # World Bank
    "Q740308",    # UNICEF
    "Q132551",    # UNHCR
    "Q179875",    # World Food Programme
    "Q7817",      # World Health Organization
    "Q2629699",   # Gavi Alliance
    "Q1139045",   # Global Fund
    "Q169925",    # Gates Foundation
    "Q652069",    # Rockefeller Foundation
    "Q926164",    # Ford Foundation
    "Q786194",    # Open Society Foundations
    "Q5018890",   # Chemonics
    "Q5204286",   # DAI Global
    "Q7318805",   # RTI International
    "Q7706150",   # Tetra Tech
    "Q4670075",   # Abt Associates
    "Q5425777",   # FHI 360
]


def _extract_lda_rows(filings: list[dict[str, Any]], query_tag: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in filings:
        fy = f.get("filing_year")
        client = (f.get("client") or {}).get("name") or ""
        reg = (f.get("registrant") or {}).get("name") or ""
        filing_uuid = str(f.get("filing_uuid") or "")
        income = float(f.get("income") or 0.0) if f.get("income") not in (None, "") else 0.0
        expenses = float(f.get("expenses") or 0.0) if f.get("expenses") not in (None, "") else 0.0
        acts = f.get("lobbying_activities") or []
        for act in acts:
            issue = str(act.get("general_issue_code") or "")
            spec = str(act.get("description") or "")[:240]
            for lb in act.get("lobbyists") or []:
                lob = lb.get("lobbyist") or {}
                first = str(lob.get("first_name") or "").strip()
                last = str(lob.get("last_name") or "").strip()
                mid = str(lob.get("middle_name") or "").strip()
                full = " ".join(x for x in (first, mid, last) if x).strip()
                if len(full) < 4:
                    continue
                cov = str(lb.get("covered_position") or "").strip()
                if cov.upper() in ("N/A", "NONE", "NOT APPLICABLE", "-"):
                    cov = ""
                rows.append(
                    {
                        "filing_uuid": filing_uuid,
                        "filing_year": int(fy) if fy else None,
                        "client_name": client.strip(),
                        "registrant_name": reg.strip(),
                        "lobbyist_name": full,
                        "covered_position": cov[:220],
                        "issue_code": issue,
                        "specific_issues": spec,
                        "income_usd": income,
                        "expenses_usd": expenses,
                        "query_tag": query_tag,
                    }
                )
    return rows


def ingest_senate_lda_historical(
    *,
    parquet_root: Path = PARQUET_DIR,
    max_usaid_pages: int = 12,
    max_client_pages: int = 2,
) -> dict[str, Any]:
    """Ingest 1999–2026 Senate LDA foreign-aid & NGO/contractor lobbying filings."""
    out_p = parquet_root / "stage1c" / "senate_lda_foreign_aid_lobbyists_1999_2026.parquet"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    api_calls = 0

    def _add(batch: list[dict[str, Any]]) -> None:
        for r in batch:
            k = (r["filing_uuid"], r["lobbyist_name"].upper(), r["client_name"].upper(), r["issue_code"])
            if k not in seen_keys:
                seen_keys.add(k)
                all_rows.append(r)

    with httpx.Client(headers={"User-Agent": "USAID-Public-Audit/1.0"}, timeout=20.0) as client:
        # 1. Broad USAID lobbying issue sweep (1999–2026)
        next_url: str | None = LDA_API_URL
        params: dict[str, Any] | None = {"filing_specific_lobbying_issues": "USAID", "page_size": 25}
        for _ in range(max_usaid_pages):
            if not next_url:
                break
            try:
                resp = client.get(next_url, params=params)
                api_calls += 1
                params = None  # next_url already carries query params
                if resp.status_code == 429:
                    time.sleep(2.0)
                    continue
                if resp.status_code != 200:
                    break
                j = resp.json()
                _add(_extract_lda_rows(j.get("results") or [], "ISSUE:USAID"))
                next_url = j.get("next")
                time.sleep(0.25)
            except Exception:
                break

        # 2. Targeted client sweep for top foreign-aid NGOs & Beltway contractors (1999–2026)
        for cname in TARGET_LDA_CLIENTS:
            next_url = LDA_API_URL
            params = {"client_name": cname, "page_size": 25}
            for _ in range(max_client_pages):
                if not next_url:
                    break
                try:
                    resp = client.get(next_url, params=params)
                    api_calls += 1
                    params = None
                    if resp.status_code == 429:
                        time.sleep(2.5)
                        break
                    if resp.status_code != 200:
                        break
                    j = resp.json()
                    _add(_extract_lda_rows(j.get("results") or [], f"CLIENT:{cname}"))
                    next_url = j.get("next")
                    time.sleep(0.2)
                except Exception:
                    break

    if all_rows:
        tbl = pa.Table.from_pylist(all_rows)
        pq.write_table(tbl, out_p, compression="zstd")

    years = [r["filing_year"] for r in all_rows if r.get("filing_year")]
    cov_cnt = sum(1 for r in all_rows if r.get("covered_position"))
    return {
        "rows": len(all_rows),
        "unique_lobbyists": len({r["lobbyist_name"].upper() for r in all_rows}),
        "unique_clients": len({r["client_name"].upper() for r in all_rows}),
        "rows_with_covered_gov_position": cov_cnt,
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
        "api_calls": api_calls,
        "output_parquet": str(out_p),
    }


def ingest_wikidata_historical_leadership(*, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Ingest 1946–2026 real-human U.S. foreign-aid officials and historical NGO executives from Wikidata."""
    out_p = parquet_root / "stage1c" / "wikidata_historical_leadership_1946_2026.parquet"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _yr(val: dict[str, Any] | None) -> int | None:
        if not val or not val.get("value"):
            return None
        s = str(val["value"])[:4]
        return int(s) if s.isdigit() else None

    headers = {"User-Agent": "USAID-Public-Audit/1.0 (public-records-research)", "Accept": "application/sparql-results+json"}

    with httpx.Client(headers=headers, timeout=30.0) as client:
        # Query 1: Senior U.S. foreign-aid & diplomatic officeholders (1945–2026, strictly wdt:P31 wd:Q5 humans)
        vals_off = " ".join(f"wd:{q}" for q in WIKIDATA_OFFICE_QIDS)
        q_off = f"""
        SELECT ?person ?personLabel ?pos ?posLabel ?start ?end ?birth ?death WHERE {{
          VALUES ?pos {{ {vals_off} }}
          ?person wdt:P31 wd:Q5 .
          ?person p:P39 ?st .
          ?st ps:P39 ?pos .
          OPTIONAL {{ ?st pq:P580 ?start }}
          OPTIONAL {{ ?st pq:P582 ?end }}
          OPTIONAL {{ ?person wdt:P569 ?birth }}
          OPTIONAL {{ ?person wdt:P570 ?death }}
          FILTER(!BOUND(?start) || YEAR(?start) >= 1945)
          FILTER(!BOUND(?end) || YEAR(?end) >= 1945)
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 800
        """
        try:
            r1 = client.get(WIKIDATA_SPARQL_URL, params={"format": "json", "query": q_off})
            if r1.status_code == 200:
                for b in r1.json().get("results", {}).get("bindings", []):
                    qid = str(b["person"]["value"]).rsplit("/", 1)[-1]
                    pname = str(b["personLabel"]["value"])
                    pos_qid = str(b["pos"]["value"]).rsplit("/", 1)[-1]
                    pos_lbl = WIKIDATA_OFFICE_QIDS.get(pos_qid, str(b["posLabel"]["value"]))
                    sy, ey = _yr(b.get("start")), _yr(b.get("end"))
                    by, dy = _yr(b.get("birth")), _yr(b.get("death"))
                    if by and by < 1870:
                        continue
                    k = (qid, pos_lbl, "GOV_OFFICE")
                    if k not in seen and not pname.startswith("Q"):
                        seen.add(k)
                        rows.append(
                            {
                                "person_qid": qid,
                                "person_name": pname,
                                "org_or_office": pos_lbl,
                                "role_type": "GOV_OFFICE",
                                "start_year": sy,
                                "end_year": ey,
                                "birth_year": by,
                                "death_year": dy,
                            }
                        )
        except Exception:
            pass

        time.sleep(0.5)

        # Query 2: Historical CEOs, Chairs, Founders, Directors & Board Members of major aid NGOs/foundations (1945–2026)
        vals_org = " ".join(f"wd:{q}" for q in WIKIDATA_ORG_QIDS)
        q_org = f"""
        SELECT ?person ?personLabel ?orgLabel ?prop ?start ?end ?birth ?death WHERE {{
          VALUES ?org {{ {vals_org} }}
          {{
            ?org p:P488 ?st . ?st ps:P488 ?person . BIND("Chairperson" AS ?prop)
          }} UNION {{
            ?org p:P169 ?st . ?st ps:P169 ?person . BIND("CEO" AS ?prop)
          }} UNION {{
            ?org p:P1037 ?st . ?st ps:P1037 ?person . BIND("Director / Manager" AS ?prop)
          }} UNION {{
            ?org p:P112 ?st . ?st ps:P112 ?person . BIND("Founder" AS ?prop)
          }} UNION {{
            ?org p:P3320 ?st . ?st ps:P3320 ?person . BIND("Board Member" AS ?prop)
          }}
          ?person wdt:P31 wd:Q5 .
          OPTIONAL {{ ?st pq:P580 ?start }}
          OPTIONAL {{ ?st pq:P582 ?end }}
          OPTIONAL {{ ?person wdt:P569 ?birth }}
          OPTIONAL {{ ?person wdt:P570 ?death }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 1500
        """
        try:
            r2 = client.get(WIKIDATA_SPARQL_URL, params={"format": "json", "query": q_org})
            if r2.status_code == 200:
                for b in r2.json().get("results", {}).get("bindings", []):
                    qid = str(b["person"]["value"]).rsplit("/", 1)[-1]
                    pname = str(b["personLabel"]["value"])
                    org_lbl = str(b["orgLabel"]["value"])
                    role = str(b["prop"]["value"])
                    sy, ey = _yr(b.get("start")), _yr(b.get("end"))
                    by, dy = _yr(b.get("birth")), _yr(b.get("death"))
                    k = (qid, org_lbl, role)
                    if k not in seen and not pname.startswith("Q"):
                        seen.add(k)
                        rows.append(
                            {
                                "person_qid": qid,
                                "person_name": pname,
                                "org_or_office": org_lbl,
                                "role_type": role,
                                "start_year": sy,
                                "end_year": ey,
                                "birth_year": by,
                                "death_year": dy,
                            }
                        )
        except Exception:
            pass

    if rows:
        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, out_p, compression="zstd")

    years = [y for r in rows for y in (r.get("start_year"), r.get("end_year")) if y and y >= 1945]
    return {
        "rows": len(rows),
        "unique_people": len({r["person_qid"] for r in rows}),
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
        "output_parquet": str(out_p),
    }


def main() -> None:
    print("Running 1946–2026 Historical People Backfill (Senate LDA 1999–2026 + Wikidata 1946–2026)...")
    wiki_res = ingest_wikidata_historical_leadership()
    print("Wikidata Historical Leadership:", json.dumps(wiki_res))
    lda_res = ingest_senate_lda_historical()
    print("Senate LDA Foreign-Aid Lobbyists:", json.dumps(lda_res))
    meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "wikidata_historical_leadership": wiki_res,
        "senate_lda_lobbyists": lda_res,
    }
    (PARQUET_DIR / "stage1c" / "historical_people_backfill_summary.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
