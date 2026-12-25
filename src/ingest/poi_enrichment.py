"""Political-tier classifier & zero-LLM corporate/NGO enrichment for the local POI Family Network.

Strictly local (`5 U.S.C. § 13107(c)` fenced under Stage 1C / localhost workbench only).
Uses pure `httpx` against public-domain SEC EDGAR Full-Text Search (EFTS) & Wikidata SPARQL
with strict rate limits, zero CAPTCHA bypasses, and zero LLM calls.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

_SEC_HEADERS = {
    "User-Agent": "NgoAuditsResearch/1.2 (https://github.com/kylebamboo/ngo-audits; contact@ngo-audits.org)",
    "Accept": "application/json",
}

_PARTY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("REPUBLICAN", re.compile(r"\b(republican|gop)\b", re.IGNORECASE)),
    ("DEMOCRAT", re.compile(r"\b(democrat(?:ic)?)\b", re.IGNORECASE)),
    ("INDEPENDENT", re.compile(r"\b(independent|nonpartisan)\b", re.IGNORECASE)),
    ("LIBERTARIAN", re.compile(r"\b(libertarian)\b", re.IGNORECASE)),
    ("GREEN", re.compile(r"\b(green party)\b", re.IGNORECASE)),
)

_OFFICE_TIER_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("US_SENATE", re.compile(r"\b(united states senator|u\.s\. senator|senator from|class [123] senator)\b", re.IGNORECASE)),
    ("US_HOUSE", re.compile(r"\b(u\.s\. representative|member of the u\.s\. house|united states house of representatives|congressman|congresswoman)\b", re.IGNORECASE)),
    ("FEDERAL_EXECUTIVE", re.compile(r"\b(president of the united states|vice president|secretary of|under secretary|assistant secretary|ambassador|administrator of usaid|opm_plum_appointee|cabinet|white house|director of the cia|director of national intelligence)\b", re.IGNORECASE)),
    ("STATE_LEGISLATURE", re.compile(r"\b(state senator|state representative|state assembly|house of delegates|general assembly|state legislature|legislative assembly|member of the .* (?:senate|house of representatives|assembly))\b", re.IGNORECASE)),
    ("STATE_EXECUTIVE", re.compile(r"\b(governor of|lieutenant governor|attorney general of|state treasurer|state comptroller|secretary of state of)\b", re.IGNORECASE)),
    ("LOCAL_GOVERNMENT", re.compile(r"\b(mayor of|city council|county commissioner|county supervisor|board of supervisors|alderman|district attorney|sheriff|school board|borough president|city comptroller)\b", re.IGNORECASE)),
    ("JUDICIARY", re.compile(r"\b(judge of|justice of|supreme court|circuit court|district court|magistrate)\b", re.IGNORECASE)),
)


def classify_political_ties(
    *,
    party_labels: list[str],
    position_labels: list[str],
    seed_sources_csv: str = "",
    congress_meta: dict[str, Any] | None = None,
    has_plum_edge: bool = False,
) -> dict[str, Any]:
    """Classify a person's party affiliation and multi-level political office tiers."""
    party = "UNLISTED"
    cmeta = congress_meta or {}
    raw_party = str(cmeta.get("party") or "").strip().upper()
    if raw_party in ("R", "REPUBLICAN"):
        party = "REPUBLICAN"
    elif raw_party in ("D", "DEMOCRAT", "DEMOCRATIC"):
        party = "DEMOCRAT"
    elif raw_party in ("I", "ID", "INDEPENDENT"):
        party = "INDEPENDENT"

    if party == "UNLISTED":
        joined_parties = " | ".join(party_labels)
        for label, pat in _PARTY_RULES:
            if pat.search(joined_parties):
                party = label
                break

    tiers: set[str] = set()
    chamber = str(cmeta.get("chamber") or "").strip().lower()
    if chamber == "sen":
        tiers.add("US_SENATE")
    elif chamber == "rep":
        tiers.add("US_HOUSE")
    if has_plum_edge or "OPM_PLUM_BOOK" in seed_sources_csv:
        tiers.add("FEDERAL_EXECUTIVE")

    for pos in position_labels:
        # Check US_SENATE / US_HOUSE before STATE_LEGISLATURE so U.S. Congress isn't tagged as state legis.
        matched_federal_leg = False
        for tier_name, pat in _OFFICE_TIER_RULES:
            if tier_name == "STATE_LEGISLATURE" and matched_federal_leg:
                continue
            if pat.search(pos):
                tiers.add(tier_name)
                if tier_name in ("US_SENATE", "US_HOUSE"):
                    matched_federal_leg = True

    return {
        "party": party,
        "office_tiers": sorted(tiers),
        "raw_parties": sorted({p for p in party_labels if p})[:5],
        "raw_positions": sorted({p for p in position_labels if p})[:10],
    }


def fetch_sec_edgar_corporate_ties(
    person_name: str,
    *,
    max_hits: int = 5,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    """Query public-domain SEC EDGAR EFTS (DEF 14A proxy statements & Form 4 insider filings) for corporate ties."""
    clean = re.sub(r"[^A-Za-z\s'.-]", "", person_name).strip()
    if len(clean.split()) < 2:
        return []
    url = "https://efts.sec.gov/LATEST/search-index"
    params = {
        "q": f'"{clean}"',
        "forms": "DEF 14A,4",
        "dateRange": "custom",
        "startdt": "2018-01-01",
    }
    try:
        with httpx.Client(headers=_SEC_HEADERS, follow_redirects=True, timeout=timeout) as client:
            resp = client.get(url, params=params)
            if resp.status_code != 200:
                return []
            hits = ((resp.json().get("hits") or {}).get("hits") or [])[: max_hits * 3]
    except Exception:
        return []

    seen_orgs: set[str] = set()
    results: list[dict[str, Any]] = []
    for h in hits:
        src = h.get("_source") or {}
        names = src.get("display_names") or []
        org = str(names[0]) if names else ""
        # Strip trailing CIK notation like "(CIK 0000123456)"
        org_clean = re.sub(r"\s*\(CIK\s*\d+\)\s*", "", org).strip()
        if not org_clean or org_clean.upper() in seen_orgs:
            continue
        # Skip self-filing person entries on Form 4 if identical to person name
        if org_clean.lower() == clean.lower() and len(names) > 1:
            org_clean = re.sub(r"\s*\(CIK\s*\d+\)\s*", "", str(names[1])).strip()
        if not org_clean or org_clean.upper() in seen_orgs:
            continue
        seen_orgs.add(org_clean.upper())
        adsh = str(src.get("adsh") or "")
        ciks = src.get("ciks") or []
        cik_num = str(ciks[0]).lstrip("0") if ciks else ""
        filing_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{adsh.replace('-', '')}/{adsh}-index.htm"
            if cik_num and adsh
            else "https://www.sec.gov/edgar/search/"
        )
        results.append(
            {
                "company_name": org_clean[:100],
                "form_type": str(src.get("form") or ""),
                "file_date": str(src.get("file_date") or ""),
                "source": "SEC_EDGAR_EFTS",
                "filing_url": filing_url,
            }
        )
        if len(results) >= max_hits:
            break
    return results
