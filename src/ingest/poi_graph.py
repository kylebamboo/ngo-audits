"""Full Wikipedia + Wikidata Person-of-Interest (POI) Multi-Hop Forensic Graph Builder.

Strictly local under `data/parquet/stage1c/` (NEVER exported to public Hugging Face datasets per 5 U.S.C. § 13107(c)).
Zero LLM tokens; 100% pure `httpx` batch queries against Wikidata SPARQL + English Wikipedia MediaWiki API
with immutable `oldid` revision locking, strict `P31=Q5` human verification, and biographical-lock cross-ledger fusion
against `congress_committees`, `opm_plum_book`, `irs990_schedules_part7`, and `usaspending`.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pyarrow as pa

from common.config import PARQUET_DIR, normalize_name
from common.parquet_io import write_arrow_sorted_zstd_parquet
from detectors.d06_kinship_appropriations_cycle import _name_tokens
from ingest.stage1c import STAGE1C_DIR

_HEADERS = {
    "User-Agent": "UsaidAuditResearch/1.1 (https://github.com/kylebamboo/ngo-audits; contact@usaid-audit.org)",
    "Accept": "application/json",
}

_KINSHIP_PROPS = {
    "P22": "FATHER",
    "P25": "MOTHER",
    "P26": "SPOUSE",
    "P40": "CHILD",
    "P3373": "SIBLING",
    "P1038": "RELATIVE",
}

_CAREER_PROPS = {
    "P108": "EMPLOYER",
    "P463": "MEMBER_OF",
    "P39": "POSITION_HELD",
    "P69": "EDUCATED_AT",
    "P102": "POLITICAL_PARTY",
}

_ALL_PROPS = {**_KINSHIP_PROPS, **_CAREER_PROPS}

_FA_WIKI_MENTION_RE = re.compile(
    r"\b(USAID|U\.S\. Agency for International Development|Department of State|Chemonics|DAI Global|"
    r"Tetra Tech|FHI 360|Family Health International|RTI International|Research Triangle Institute|"
    r"Pact Inc|ACDI/VOCA|CARE USA|Mercy Corps|Winrock International|International Rescue Committee|"
    r"ChildFund|Save the Children|Atlantic Council|National Democratic Institute|"
    r"International Republican Institute|IFES|CEPPS|Church World Service|Public Health Institute)\b",
    re.IGNORECASE,
)

_INFOBOX_FIELD_RE = re.compile(
    r"^\s*\|\s*(spouse|children|relatives|alma_mater|education|occupation|organization|boards|office)\s*=\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)


_QID_RE = re.compile(r"^Q\d+$")
_SURNAME_PARTICLES = frozenset(
    {"O", "MC", "MAC", "DE", "LA", "LE", "DU", "DA", "DI", "VAN", "VON", "ST", "SAN", "DEL", "DOS"}
)
_MARRIAGE_TMPL_RE = re.compile(r"\{\{\s*marriage\s*\|\s*(?:\[\[([^|\]]+\|)?([^\]]+)\]\]|([^|}]+))[^}]*\}\}", re.IGNORECASE)
_PLAUSIBLE_MODERN_ROLE_RE = re.compile(
    r"\b(american|united states|u\.s\.|diplomat|politician|official|attorney|lawyer|executive|ceo|president|"
    r"economist|professor|usaid|state|foundation|nonprofit|humanitarian|development|director|administrator|"
    r"ambassador|secretary|senator|representative|adviser|advisor|government|policy|philanthrop|scholar|judge|"
    r"civil servant|foreign service|congress|cabinet|deputy|counsel|chief of staff|agency|banker|finance)\b",
    re.IGNORECASE,
)
_EXCLUDED_NON_POLICY_RE = re.compile(
    r"\b(1[0-9]th-century|medieval|nobility|monarch|princess|prince|baron|earl|duke|countess|knight|"
    r"scottish|irish peer|canadian politician|british politician|australian|new zealand|footballer|soccer|"
    r"cricketer|baseball|basketball|ice hockey|rugby|boxer|wrestler|actor|actress|singer|musician|rapper|"
    r"painter|sculptor|composer|novelist|poet|playwright|film director)\b",
    re.IGNORECASE,
)


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def parse_wiki_infobox_signals(wikitext: str) -> dict[str, Any]:
    """Extract lightweight structured biographical mentions and foreign-aid org references from Wikipedia wikitext."""
    fields: dict[str, str] = {}
    for m in _INFOBOX_FIELD_RE.finditer(wikitext[:12_000]):
        key = m.group(1).lower()
        raw_val = _MARRIAGE_TMPL_RE.sub(lambda mm: (mm.group(2) or mm.group(3) or "").strip(), m.group(2))
        val = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", raw_val)
        val = re.sub(r"\{\{[^}]+\}\}|<ref[^>]*>.*?</ref>|<ref[^/]*/>|<[^>]+>", " ", val)
        val = re.sub(r"\s+", " ", val).strip()
        if val and key not in fields:
            fields[key] = val[:240]
    fa_mentions = sorted({m.group(0).strip() for m in _FA_WIKI_MENTION_RE.finditer(wikitext[:30_000])})
    return {"infobox": fields, "fa_mentions": fa_mentions[:15]}


def _title_case_person(norm_name: str) -> str:
    """Convert normalized uppercase name ('SAMANTHA POWER', 'JAMES O BRIEN') to Wikipedia Title Case."""
    parts = [p for p in norm_name.strip().split() if p not in {"JR", "SR", "II", "III", "IV", "MD", "PHD", "DR"}]
    if len(parts) < 2:
        return ""
    if len(parts) >= 3 and parts[-2] == "O":
        first = parts[0].capitalize()
        last = "O'" + parts[-1].capitalize()
        return f"{first} {last}"
    if len(parts) >= 3 and parts[-2] in _SURNAME_PARTICLES:
        first = parts[0].capitalize()
        p_tok = parts[-2].capitalize()
        last = parts[-1].capitalize()
        return f"{first} {p_tok} {last}"
    # Drop single-char middle initial only when it is NOT a surname particle
    if len(parts) >= 3 and len(parts[1]) == 1 and parts[1] not in _SURNAME_PARTICLES:
        parts = [parts[0], parts[-1]]
    return " ".join(p.capitalize() if not p.startswith("MC") else ("Mc" + p[2:].capitalize()) for p in parts)


def is_plausible_seed_match(
    nd: dict[str, Any],
    seed_meta: dict[str, Any],
    *,
    is_congress_authoritative: bool = False,
) -> bool:
    """Reject historical or off-domain homonyms on bare-name Wikipedia PLUM/NGO lookups."""
    if is_congress_authoritative:
        return True
    byr = nd.get("birth_year")
    dyr = nd.get("death_year")
    syr = int(seed_meta.get("start_year") or 2018)
    if byr is not None and (byr < 1925 or byr > syr - 18):
        return False
    if dyr is not None and dyr < max(1980, syr):
        return False
    desc = str(nd.get("description") or "")
    if _EXCLUDED_NON_POLICY_RE.search(desc):
        return False
    if desc and not _PLAUSIBLE_MODERN_ROLE_RE.search(desc):
        return False
    return True


def _wiki_get_json(client: httpx.Client, params: dict[str, str], *, retries: int = 3, timeout: float = 35.0) -> dict[str, Any]:
    api_url = "https://en.wikipedia.org/w/api.php"
    for attempt in range(retries):
        try:
            resp = client.get(api_url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return dict(resp.json())
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return {}
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return {}


def _sparql_query(client: httpx.Client, sparql: str, *, retries: int = 3) -> list[dict[str, Any]]:
    endpoint = "https://query.wikidata.org/sparql"
    for attempt in range(retries):
        try:
            resp = client.post(
                endpoint,
                data={"query": sparql, "format": "json"},
                headers={**_HEADERS, "Accept": "application/sparql-results+json"},
                timeout=60.0,
            )
            if resp.status_code == 200:
                return list(resp.json().get("results", {}).get("bindings", []))
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(2.5 * (attempt + 1))
                continue
            return []
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return []


def _resolve_titles_via_wikipedia(
    client: httpx.Client,
    title_to_meta: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Batch-resolve candidate person titles (50/call) via English Wikipedia API -> QID, canonical title, revid."""
    titles = sorted(t for t in title_to_meta if t)
    resolved: dict[str, dict[str, Any]] = {}

    for i in range(0, len(titles), 50):
        batch = titles[i : i + 50]
        base_params = {
            "action": "query",
            "format": "json",
            "redirects": "1",
            "prop": "pageprops|info",
            "ppprop": "wikibase_item|disambiguation",
            "titles": "|".join(batch),
        }
        cont: dict[str, str] = {}
        for _ in range(5):
            payload = _wiki_get_json(client, {**base_params, **cont}, timeout=30.0)
            data = payload.get("query", {})
            norm_map = {n["to"]: n["from"] for n in data.get("normalized", [])}
            redir_map = {r["to"]: r["from"] for r in data.get("redirects", [])}
            for page in (data.get("pages") or {}).values():
                if "missing" in page:
                    continue
                pp = page.get("pageprops") or {}
                if "disambiguation" in pp:
                    continue
                qid = str(pp.get("wikibase_item") or "")
                if not _QID_RE.fullmatch(qid):
                    continue
                canonical_title = str(page.get("title") or "")
                revid = page.get("lastrevid")
                orig = redir_map.get(canonical_title, canonical_title)
                orig = norm_map.get(orig, orig)
                meta = title_to_meta.get(orig) or title_to_meta.get(canonical_title) or {}
                resolved[qid] = {
                    "qid": qid,
                    "wikipedia_title": canonical_title,
                    "wikipedia_revid": int(revid) if revid else None,
                    "seed_meta": meta,
                }
            if "continue" in payload:
                cont = {k: str(v) for k, v in payload["continue"].items()}
            else:
                break
        time.sleep(0.12)
    return resolved


def _fetch_wikidata_batch(
    client: httpx.Client,
    qids: list[str],
    props: dict[str, str],
    *,
    require_human: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Fetch node profiles (human verified, birth/death, description, enwiki) + edges for valid QIDs in 80-QID batches."""
    node_info: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    safe_qids = [q for q in qids if _QID_RE.fullmatch(str(q))]
    prop_vals = " ".join(f"wdt:{p}" for p in props)
    human_clause = "?s wdt:P31 wd:Q5 ." if require_human else ""

    for i in range(0, len(safe_qids), 80):
        batch = safe_qids[i : i + 80]
        vals = " ".join(f"wd:{q}" for q in batch)

        # 1. Node metadata + English description + enwiki sitelink
        q_meta = f"""
        SELECT ?s ?sLabel ?sDescription ?birth ?death ?article WHERE {{
          VALUES ?s {{ {vals} }}
          {human_clause}
          OPTIONAL {{ ?s wdt:P569 ?birth . }}
          OPTIONAL {{ ?s wdt:P570 ?death . }}
          OPTIONAL {{
            ?article schema:about ?s ;
                     schema:isPartOf <https://en.wikipedia.org/> .
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        """
        for b in _sparql_query(client, q_meta):
            sqid = b["s"]["value"].rsplit("/", 1)[-1]
            if not _QID_RE.fullmatch(sqid):
                continue
            label = b.get("sLabel", {}).get("value", "")
            if not label or label == sqid:
                continue
            desc = b.get("sDescription", {}).get("value", "")
            b_raw = b.get("birth", {}).get("value", "")
            d_raw = b.get("death", {}).get("value", "")
            byr = int(b_raw[:4]) if len(b_raw) >= 4 and b_raw[:4].isdigit() else None
            dyr = int(d_raw[:4]) if len(d_raw) >= 4 and d_raw[:4].isdigit() else None
            art_url = b.get("article", {}).get("value", "")
            wiki_title = ""
            if "/wiki/" in art_url:
                import urllib.parse

                wiki_title = urllib.parse.unquote(art_url.split("/wiki/", 1)[1]).replace("_", " ")
            existing = node_info.get(sqid)
            if existing is None:
                node_info[sqid] = {
                    "qid": sqid,
                    "label": label,
                    "description": desc,
                    "birth_year": byr,
                    "death_year": dyr,
                    "wikipedia_title": wiki_title,
                }
            else:
                if byr and not existing["birth_year"]:
                    existing["birth_year"] = byr
                if dyr and not existing["death_year"]:
                    existing["death_year"] = dyr
                if desc and not existing["description"]:
                    existing["description"] = desc
                if wiki_title and not existing["wikipedia_title"]:
                    existing["wikipedia_title"] = wiki_title

        # 2. Edges for verified humans (or all batch QIDs)
        valid_qids = [q for q in batch if q in node_info] if require_human else batch
        if not valid_qids:
            continue
        vals_e = " ".join(f"wd:{q}" for q in valid_qids)
        q_edges = f"""
        SELECT ?s ?p ?o ?oLabel ?oBirth ?oDeath ?oArticle WHERE {{
          VALUES ?s {{ {vals_e} }}
          VALUES ?p {{ {prop_vals} }}
          ?s ?p ?o .
          OPTIONAL {{ ?o wdt:P569 ?oBirth . }}
          OPTIONAL {{ ?o wdt:P570 ?oDeath . }}
          OPTIONAL {{
            ?oArticle schema:about ?o ;
                      schema:isPartOf <https://en.wikipedia.org/> .
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        """
        for b in _sparql_query(client, q_edges):
            sqid = b["s"]["value"].rsplit("/", 1)[-1]
            pcode = b["p"]["value"].rsplit("/", 1)[-1]
            oqid = b["o"]["value"].rsplit("/", 1)[-1]
            olabel = b.get("oLabel", {}).get("value", "")
            if not olabel or olabel == oqid or not _QID_RE.fullmatch(oqid):
                continue
            ob_raw = b.get("oBirth", {}).get("value", "")
            od_raw = b.get("oDeath", {}).get("value", "")
            obyr = int(ob_raw[:4]) if len(ob_raw) >= 4 and ob_raw[:4].isdigit() else None
            odyr = int(od_raw[:4]) if len(od_raw) >= 4 and od_raw[:4].isdigit() else None
            oart = b.get("oArticle", {}).get("value", "")
            owiki = ""
            if "/wiki/" in oart:
                import urllib.parse

                owiki = urllib.parse.unquote(oart.split("/wiki/", 1)[1]).replace("_", " ")
            edges.append(
                {
                    "src_qid": sqid,
                    "dst_qid": oqid,
                    "prop": pcode,
                    "relation_type": props.get(pcode, pcode),
                    "dst_label": olabel,
                    "dst_birth_year": obyr,
                    "dst_death_year": odyr,
                    "dst_wikipedia_title": owiki,
                }
            )
        time.sleep(0.25)

    return node_info, edges


def _batch_fetch_wiki_revids_and_signals(
    client: httpx.Client,
    titles: list[str],
    *,
    fetch_wikitext_for: set[str],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    """Fetch immutable Wikipedia `oldid` revision IDs (50/call) and infobox signals (10/call with continuation)."""
    revids: dict[str, int] = {}
    signals: dict[str, dict[str, Any]] = {}

    uniq = sorted({t for t in titles if t})
    for i in range(0, len(uniq), 50):
        batch = uniq[i : i + 50]
        payload = _wiki_get_json(
            client,
            {"action": "query", "format": "json", "prop": "info", "titles": "|".join(batch)},
            timeout=30.0,
        )
        for page in (payload.get("query", {}).get("pages") or {}).values():
            t = str(page.get("title") or "")
            rid = page.get("lastrevid")
            if t and rid:
                revids[t] = int(rid)
        time.sleep(0.08)

    # Fetch wikitext infoboxes in smaller batches of 10 with MediaWiki continue support so large articles aren't truncated
    prio = sorted({t for t in fetch_wikitext_for if t})
    for i in range(0, len(prio), 10):
        batch = prio[i : i + 10]
        base_params = {
            "action": "query",
            "format": "json",
            "prop": "revisions",
            "rvprop": "ids|content",
            "rvslots": "main",
            "titles": "|".join(batch),
        }
        cont: dict[str, str] = {}
        for _ in range(5):
            payload = _wiki_get_json(client, {**base_params, **cont}, timeout=35.0)
            for page in (payload.get("query", {}).get("pages") or {}).values():
                t = str(page.get("title") or "")
                revs = page.get("revisions") or []
                if not (t and revs):
                    continue
                rid = revs[0].get("revid")
                if rid:
                    revids[t] = int(rid)
                content = ((revs[0].get("slots") or {}).get("main") or {}).get("*") or ""
                if content:
                    signals[t] = parse_wiki_infobox_signals(content)
            if "continue" in payload:
                cont = {k: str(v) for k, v in payload["continue"].items()}
            else:
                break
        time.sleep(0.1)

    return revids, signals


def build_wikipedia_poi_graph(
    *,
    out_dir: Path = STAGE1C_DIR,
    parquet_root: Path = PARQUET_DIR,
    max_congress_seeds: int = 2500,
) -> dict[str, Any]:
    """Build the complete local 2-hop Wikipedia + Wikidata + Federal/990 Person-of-Interest Graph."""
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = parquet_root / "normalized"

    # ---- Step 1: Collect 3 Seed Tiers from local Parquet lake ----
    with duckdb.connect(":memory:") as conn:
        congress_rows = conn.execute(
            f"""
            SELECT
                wikidata_qid,
                bioguide_id,
                full_name_norm,
                state,
                party,
                chamber,
                MAX(CASE WHEN is_current_usaid_oversight THEN 1 ELSE 0 END) = 1 AS is_oversight,
                MAX(oversight_committees_csv) AS oversight_comms,
                MIN(TRY_CAST(substr(term_start, 1, 4) AS INTEGER)) AS start_yr,
                MAX(TRY_CAST(substr(term_end, 1, 4) AS INTEGER)) AS end_yr
            FROM read_parquet('{_esc(out_dir / "congress_committees.parquet")}')
            WHERE wikidata_qid IS NOT NULL AND wikidata_qid <> ''
            GROUP BY 1,2,3,4,5,6
            ORDER BY is_oversight DESC, end_yr DESC
            LIMIT ?
            """,
            [max_congress_seeds],
        ).fetchall()

        plum_rows = conn.execute(
            f"""
            SELECT person_name_norm, MAX(agency_name) AS agency, MAX(position_title) AS title,
                   MAX(appointment_type) AS appt, MAX(state) AS state,
                   MIN(start_year) AS s_yr, MAX(end_year) AS e_yr
            FROM read_parquet('{_esc(out_dir / "opm_plum_book.parquet")}')
            GROUP BY person_name_norm
            """
        ).fetchall()

        ngo_exec_rows = conn.execute(
            f"""
            WITH top50 AS (
                SELECT cw.ein, MAX(COALESCE(b.org_name, cw.canonical_name_norm)) AS org_name,
                       SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) AS usaid_const
                FROM (
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    UNION ALL
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                ) a
                JOIN read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}') cw ON a.recipient_uei = cw.uei
                LEFT JOIN read_parquet('{_esc(parquet_root / "irs_eo_bmf.parquet")}') b ON cw.ein = b.ein
                WHERE a.awarding_agency_code IN ('072', '019') AND cw.entity_class = 'US_501C3' AND cw.ein IS NOT NULL
                GROUP BY cw.ein ORDER BY usaid_const DESC LIMIT 60
            )
            SELECT p.person_name_norm, p.ein, t.org_name, MAX(p.title) AS title,
                   MAX(COALESCE(p.reportable_comp_org, 0.0)) AS max_comp,
                   MIN(p.tax_year) AS s_yr, MAX(p.tax_year) AS e_yr, t.usaid_const
            FROM read_parquet('{_esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")}', union_by_name=true) p
            JOIN top50 t ON p.ein = t.ein
            WHERE p.tax_year >= 2018
              AND (p.reportable_comp_org >= 250000
                   OR upper(COALESCE(p.title, '')) LIKE '%CEO%'
                   OR upper(COALESCE(p.title, '')) LIKE '%PRESIDENT%'
                   OR upper(COALESCE(p.title, '')) LIKE '%CHAIR%')
            GROUP BY 1,2,3,8
            """
        ).fetchall()

        # Load all USAID-funded entity crosswalk orgs (for institutional bridge matching)
        usaid_orgs_raw = conn.execute(
            f"""
            SELECT cw.ein, cw.uei, COALESCE(b.org_name, cw.normalize_name_key) AS org_name,
                   cw.normalize_name_key, cw.usaid_const
            FROM (
                SELECT cw.ein, MAX(cw.uei) AS uei, MAX(cw.canonical_name_norm) AS normalize_name_key,
                       SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) AS usaid_const
                FROM (
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    UNION ALL
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                ) a
                JOIN read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}') cw ON a.recipient_uei = cw.uei
                WHERE a.awarding_agency_code IN ('072', '019', '077') AND cw.canonical_name_norm IS NOT NULL
                GROUP BY cw.ein, cw.canonical_name_norm
                HAVING SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) >= 1000000
            ) cw
            LEFT JOIN read_parquet('{_esc(parquet_root / "irs_eo_bmf.parquet")}') b ON cw.ein = b.ein
            """
        ).fetchall()

        # Load Part VII officer index across USAID-linked EINs (for cross-ledger fusion)
        part7_all = conn.execute(
            f"""
            SELECT p.person_name_norm, p.ein, COALESCE(cw.canonical_name_norm, b.name_norm, p.ein) AS org_name,
                   b.state AS org_state, MAX(p.title) AS title,
                   MIN(p.tax_year) AS s_yr, MAX(p.tax_year) AS e_yr,
                   MAX(COALESCE(p.reportable_comp_org,0) + COALESCE(p.reportable_comp_related,0) + COALESCE(p.other_comp,0)) AS comp_usd
            FROM read_parquet('{_esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")}', union_by_name=true) p
            JOIN read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}') cw ON p.ein = cw.ein
            LEFT JOIN read_parquet('{_esc(parquet_root / "irs_eo_bmf.parquet")}') b ON p.ein = b.ein
            WHERE p.person_name_norm IS NOT NULL AND length(p.person_name_norm) >= 5
            GROUP BY 1,2,3,4
            """
        ).fetchall()

    print(f"[POI] Seeds loaded: Congress={len(congress_rows)}, PLUM={len(plum_rows)}, Top60 NGO Execs={len(ngo_exec_rows)}", flush=True)

    # Index USAID-funded orgs by normalized name (also stripping common suffixes for Wikidata org label matching)
    def _org_key(raw: str) -> str:
        s = normalize_name(raw)
        s = re.sub(r"\b(INC|INCORPORATED|CORP|CORPORATION|LLC|LTD|THE|USA|OF AMERICA|OF THE UNITED STATES)\b", "", s)
        return re.sub(r"\s+", " ", s).strip()

    usaid_org_by_key: dict[str, dict[str, Any]] = {}
    usaid_const_by_ein: dict[str, float] = {}
    for ein, uei, org_name, norm_k, usaid_c in usaid_orgs_raw:
        if ein:
            usaid_const_by_ein[str(ein)] = max(usaid_const_by_ein.get(str(ein), 0.0), float(usaid_c or 0.0))
        for candidate in (norm_k, org_name):
            k = _org_key(str(candidate or ""))
            if len(k) >= 5:
                prev = usaid_org_by_key.get(k)
                if prev is None or float(usaid_c or 0.0) > prev["usaid_const"]:
                    usaid_org_by_key[k] = {
                        "ein": str(ein) if ein else None,
                        "uei": str(uei) if uei else None,
                        "org_name": str(org_name or norm_k),
                        "usaid_const": float(usaid_c or 0.0),
                    }

    # ---- Step 2: Resolve PLUM & NGO Exec titles -> Wikipedia/Wikidata QIDs ----
    congress_by_qid: dict[str, dict[str, Any]] = {}
    for qid, bio, fname, st, party, ch, is_ov, comms, syr, eyr in congress_rows:
        congress_by_qid[str(qid)] = {
            "bioguide_id": str(bio),
            "name_norm": str(fname),
            "state": str(st or ""),
            "party": str(party or ""),
            "chamber": str(ch or ""),
            "is_oversight": bool(is_ov),
            "oversight_comms": str(comms or ""),
            "start_year": int(syr or 1980),
            "end_year": int(eyr or 2026),
        }

    plum_titles: dict[str, dict[str, Any]] = {}
    for pname, agency, title, _appt, st, syr, eyr in plum_rows:
        tc = _title_case_person(str(pname))
        if tc:
            plum_titles[tc] = {"seed_type": "OPM_PLUM", "person_name_norm": str(pname), "agency": str(agency), "title": str(title), "state": str(st or "DC"), "start_year": int(syr or 2021), "end_year": int(eyr or 2025)}

    ngo_titles: dict[str, dict[str, Any]] = {}
    for pname, ein, oname, title, comp, syr, eyr, _uconst in ngo_exec_rows:
        tc = _title_case_person(str(pname))
        if tc and tc not in plum_titles:
            ngo_titles[tc] = {"seed_type": "NGO_EXEC", "person_name_norm": str(pname), "ein": str(ein), "org_name": str(oname), "title": str(title or ""), "comp": float(comp or 0.0), "start_year": int(syr or 2018), "end_year": int(eyr or 2025)}

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=45.0) as client:
        plum_resolved = _resolve_titles_via_wikipedia(client, plum_titles)
        ngo_resolved = _resolve_titles_via_wikipedia(client, ngo_titles)
        print(f"[POI] Wikipedia QID resolution: PLUM={len(plum_resolved)}, NGO Execs={len(ngo_resolved)}", flush=True)

        # ---- Step 3: Hop-1 Wikidata SPARQL Expansion across all human Seed QIDs ----
        all_seed_qids = sorted(set(congress_by_qid) | set(plum_resolved) | set(ngo_resolved))
        hop1_nodes_raw, hop1_edges_raw = _fetch_wikidata_batch(client, all_seed_qids, _ALL_PROPS, require_human=True)

        # Reject historical / off-domain homonyms on bare-name PLUM/NGO Wikipedia lookups before Hop-2 & fusion!
        rejected_qids: set[str] = set()
        for qid, nd in list(hop1_nodes_raw.items()):
            if qid in congress_by_qid:
                continue
            smeta = (plum_resolved.get(qid) or ngo_resolved.get(qid) or {}).get("seed_meta") or {}
            if not is_plausible_seed_match(nd, smeta, is_congress_authoritative=False):
                rejected_qids.add(qid)
                plum_resolved.pop(qid, None)
                ngo_resolved.pop(qid, None)

        hop1_nodes = {q: nd for q, nd in hop1_nodes_raw.items() if q not in rejected_qids}
        hop1_edges = [e for e in hop1_edges_raw if e["src_qid"] not in rejected_qids]
        print(
            f"[POI] Hop-1 Wikidata complete: verified_human_nodes={len(hop1_nodes)}, "
            f"rejected_historical_homonyms={len(rejected_qids)}, raw_edges={len(hop1_edges)}",
            flush=True,
        )

        # ---- Step 4: Hop-2 Wikidata SPARQL Expansion on newly discovered Kinship Relatives ----
        hop1_relative_qids = sorted(
            {
                e["dst_qid"]
                for e in hop1_edges
                if e["prop"] in _KINSHIP_PROPS and e["dst_qid"] not in hop1_nodes
            }
        )
        hop2_nodes, hop2_edges = _fetch_wikidata_batch(
            client,
            hop1_relative_qids,
            {**_CAREER_PROPS, "P26": "SPOUSE"},
            require_human=True,
        )
        print(f"[POI] Hop-2 Relative expansion complete: relative_nodes={len(hop2_nodes)}, relative_edges={len(hop2_edges)}", flush=True)

        # ---- Step 5: Wikipedia `oldid` revision locking & infobox signal extraction ----
        all_wiki_titles: set[str] = set()
        priority_wiki_titles: set[str] = set()
        for qid, nd in {**hop1_nodes, **hop2_nodes}.items():
            wt = nd.get("wikipedia_title") or ""
            if wt:
                all_wiki_titles.add(wt)
                if (
                    (qid in congress_by_qid and congress_by_qid[qid]["is_oversight"])
                    or qid in plum_resolved
                    or qid in hop2_nodes
                ):
                    priority_wiki_titles.add(wt)
        for e in hop1_edges + hop2_edges:
            if e.get("dst_wikipedia_title"):
                all_wiki_titles.add(e["dst_wikipedia_title"])

        revids, wiki_signals = _batch_fetch_wiki_revids_and_signals(
            client, list(all_wiki_titles), fetch_wikitext_for=priority_wiki_titles
        )
        print(f"[POI] Wikipedia revision lock complete: revids={len(revids)}, infobox_parsed={len(wiki_signals)}", flush=True)

    # ---- Step 6: Assemble Unified Nodes & Edges Tables ----
    nodes: dict[str, dict[str, Any]] = {}
    edges_out: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str, str]] = set()

    def _add_node(
        node_id: str,
        node_type: str,
        name_raw: str,
        *,
        wikidata_qid: str | None = None,
        birth_year: int | None = None,
        death_year: int | None = None,
        wiki_title: str = "",
        seed_source: str = "",
        usaid_exposure: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        existing = nodes.get(node_id)
        rid = revids.get(wiki_title) if wiki_title else None
        wurl = f"https://en.wikipedia.org/w/index.php?oldid={rid}" if rid else (
            f"https://en.wikipedia.org/wiki/{wiki_title.replace(' ', '_')}" if wiki_title else ""
        )
        if existing is None:
            nodes[node_id] = {
                "node_id": node_id,
                "node_type": node_type,
                "wikidata_qid": wikidata_qid,
                "name_raw": name_raw,
                "name_norm": normalize_name(name_raw),
                "birth_year": birth_year,
                "death_year": death_year,
                "wikipedia_title": wiki_title,
                "wikipedia_revid": rid,
                "wikipedia_url": wurl,
                "seed_sources": {seed_source} if seed_source else set(),
                "usaid_exposure_const_2026": float(usaid_exposure),
                "meta": dict(meta or {}),
            }
        else:
            if seed_source:
                existing["seed_sources"].add(seed_source)
            if birth_year and not existing["birth_year"]:
                existing["birth_year"] = birth_year
            if death_year and not existing["death_year"]:
                existing["death_year"] = death_year
            if wiki_title and not existing["wikipedia_title"]:
                existing["wikipedia_title"] = wiki_title
                existing["wikipedia_revid"] = rid
                existing["wikipedia_url"] = wurl
            if usaid_exposure > existing["usaid_exposure_const_2026"]:
                existing["usaid_exposure_const_2026"] = float(usaid_exposure)
            if meta:
                existing["meta"].update(meta)

    def _add_edge(
        src_id: str,
        dst_id: str,
        relation_type: str,
        source_ledger: str,
        *,
        start_year: int | None = None,
        end_year: int | None = None,
        compensation_usd: float = 0.0,
        provenance_url: str = "",
        wiki_revid: int | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        key = (src_id, dst_id, relation_type, source_ledger)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges_out.append(
            {
                "edge_id": f"{src_id}:{relation_type}:{dst_id}:{source_ledger}",
                "src_id": src_id,
                "dst_id": dst_id,
                "relation_type": relation_type,
                "start_year": start_year,
                "end_year": end_year,
                "source_ledger": source_ledger,
                "compensation_usd": float(compensation_usd),
                "provenance_url": provenance_url,
                "wikipedia_revid": wiki_revid,
                "evidence_json": json.dumps(evidence or {}),
            }
        )

    # Register all verified Wikidata human nodes (Hop 1 + Hop 2)
    for qid, nd in {**hop1_nodes, **hop2_nodes}.items():
        wt = nd.get("wikipedia_title") or ""
        sources = []
        meta: dict[str, Any] = {}
        if qid in congress_by_qid:
            sources.append("CONGRESS_OVERSIGHT" if congress_by_qid[qid]["is_oversight"] else "CONGRESS_1980_2026")
            meta["congress"] = congress_by_qid[qid]
        if qid in plum_resolved:
            sources.append("OPM_PLUM_BOOK")
            meta["plum"] = plum_resolved[qid]["seed_meta"]
        if qid in ngo_resolved:
            sources.append("TOP60_USAID_NGO_EXEC")
            meta["ngo_exec"] = ngo_resolved[qid]["seed_meta"]
        if qid in hop2_nodes and not sources:
            sources.append("WIKIDATA_HOP2_RELATIVE")
        if wt in wiki_signals:
            meta["wikipedia_signals"] = wiki_signals[wt]
        _add_node(
            f"WD:{qid}",
            "PERSON",
            nd["label"],
            wikidata_qid=qid,
            birth_year=nd.get("birth_year"),
            death_year=nd.get("death_year"),
            wiki_title=wt,
            seed_source="|".join(sources),
            meta=meta,
        )

    # Add Wikidata Hop-1 & Hop-2 edges + target nodes (Org / University / Committee / Person)
    for e in hop1_edges + hop2_edges:
        src_id = f"WD:{e['src_qid']}"
        if src_id not in nodes:
            continue
        dst_qid = e["dst_qid"]
        dst_id = f"WD:{dst_qid}"
        rel = e["relation_type"]
        if e["prop"] in _KINSHIP_PROPS:
            dst_type = "PERSON"
        elif e["prop"] == "P69":
            dst_type = "UNIVERSITY"
        elif e["prop"] == "P102":
            dst_type = "POLITICAL_PARTY"
        elif e["prop"] == "P39":
            dst_type = "POSITION"
        else:
            dst_type = "ORG"

        matched_org = usaid_org_by_key.get(_org_key(e["dst_label"])) if dst_type == "ORG" else None
        _add_node(
            dst_id,
            dst_type,
            e["dst_label"],
            wikidata_qid=dst_qid,
            birth_year=e.get("dst_birth_year"),
            death_year=e.get("dst_death_year"),
            wiki_title=e.get("dst_wikipedia_title") or "",
            seed_source="USAID_MATCHED_WIKIDATA_ORG" if matched_org else "",
            usaid_exposure=matched_org["usaid_const"] if matched_org else 0.0,
            meta={"usaid_org_match": matched_org} if matched_org else None,
        )
        src_rid = nodes[src_id].get("wikipedia_revid")
        _add_edge(
            src_id,
            dst_id,
            rel,
            "WIKIDATA_SPARQL",
            provenance_url=f"https://www.wikidata.org/wiki/{e['src_qid']}#{e['prop']}",
            wiki_revid=src_rid,
            evidence={"wikidata_prop": e["prop"], "dst_label": e["dst_label"], "usaid_org_match": matched_org},
        )

    # Add Congress oversight committee edges
    for qid, cmeta in congress_by_qid.items():
        src_id = f"WD:{qid}"
        if src_id not in nodes:
            continue
        for comm in [x for x in cmeta["oversight_comms"].split("|") if x]:
            cid = f"COMM:{comm}"
            _add_node(cid, "COMMITTEE", f"US Congress Committee {comm}", seed_source="CONGRESS_COMMITTEES")
            _add_edge(
                src_id,
                cid,
                "OVERSIGHT_MEMBER_OF",
                "CONGRESS_COMMITTEES",
                start_year=cmeta["start_year"],
                end_year=cmeta["end_year"],
                provenance_url="https://unitedstates.github.io/congress-legislators/",
                evidence={"bioguide_id": cmeta["bioguide_id"], "chamber": cmeta["chamber"], "state": cmeta["state"]},
            )

    # ---- Step 7: Cross-Ledger Biographical-Lock Fusion (Form 990 Part VII + OPM PLUM Book) ----
    p7_by_fl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pname, ein, oname, ostate, title, syr, eyr, comp_usd in part7_all:
        f, m, l_tok = _name_tokens(str(pname))
        if f and l_tok:
            p7_by_fl[(f, l_tok)].append(
                {
                    "person_name_norm": str(pname),
                    "mid": m,
                    "ein": str(ein),
                    "org_name": str(oname),
                    "org_state": str(ostate or "").upper(),
                    "title": str(title or ""),
                    "start_year": int(syr or 2009),
                    "end_year": int(eyr or 2025),
                    "comp_usd": float(comp_usd or 0.0),
                    "usaid_const": usaid_const_by_ein.get(str(ein), 0.0),
                }
            )

    plum_by_fl: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pname, agency, title, appt, st, syr, eyr in plum_rows:
        f, m, l_tok = _name_tokens(str(pname))
        if f and l_tok:
            plum_by_fl[(f, l_tok)].append(
                {
                    "person_name_norm": str(pname),
                    "mid": m,
                    "agency": str(agency),
                    "title": str(title),
                    "appt": str(appt),
                    "state": str(st or "DC").upper(),
                    "start_year": int(syr or 2021),
                    "end_year": int(eyr or 2025),
                }
            )

    # Match every PERSON node in the Wikipedia/Wikidata graph against Part VII & PLUM Book with Strict Lifespan & Geo Lock
    person_ids = [nid for nid, nd in nodes.items() if nd["node_type"] == "PERSON"]
    for nid in person_ids:
        nd = nodes[nid]
        pf, pm, pl = _name_tokens(nd["name_norm"])
        if not (pf and pl):
            continue
        byr = nd.get("birth_year")
        dyr = nd.get("death_year")
        if byr is not None and byr < 1925:
            continue
        meta = nd.get("meta") or {}
        cinfo = meta.get("congress") or {}
        pstate = str(cinfo.get("state") or (meta.get("plum") or {}).get("state") or "").upper()
        is_direct_seed = bool(meta.get("plum") or meta.get("ngo_exec"))

        # Join against IRS Form 990 Part VII (USAID-linked NGOs)
        for rec in p7_by_fl.get((pf, pl), []):
            if dyr is not None and dyr < rec["start_year"]:
                continue
            if byr is not None and byr > rec["end_year"] - 18:
                continue
            if pm and rec["mid"] and pm != rec["mid"]:
                continue
            anchors = []
            if pm and rec["mid"] and pm == rec["mid"]:
                anchors.append(f"MIDDLE_INITIAL:{pm}")
            if pstate and rec["org_state"] and (
                rec["org_state"] == pstate
                or (pstate in {"DC", "MD", "VA"} and rec["org_state"] in {"DC", "MD", "VA"})
            ):
                anchors.append(f"GEO_CONTINUITY:{pstate}->{rec['org_state']}")
            if (meta.get("ngo_exec") or {}).get("ein") == rec["ein"]:
                anchors.append("DIRECT_NGO_EXEC_SEED")
            if not anchors:
                continue
            org_nid = f"EIN:{rec['ein']}"
            _add_node(
                org_nid,
                "ORG",
                rec["org_name"],
                seed_source="IRS990_USAID_LINKED_ORG",
                usaid_exposure=rec["usaid_const"],
                meta={"ein": rec["ein"], "state": rec["org_state"]},
            )
            role_tier = "PAID_COMPENSATION" if rec["comp_usd"] > 0 else "BOARD_TRUSTEE_UNPAID"
            _add_edge(
                nid,
                org_nid,
                f"IRS990_PART7:{role_tier}",
                "IRS990_SCHEDULES_PART7",
                start_year=rec["start_year"],
                end_year=rec["end_year"],
                compensation_usd=rec["comp_usd"],
                provenance_url=nd["wikipedia_url"],
                wiki_revid=nd["wikipedia_revid"],
                evidence={"ein": rec["ein"], "title": rec["title"], "anchors": anchors, "usaid_const_2026": rec["usaid_const"]},
            )

        # Join against OPM PLUM Book (USAID / State / DFC / MCC / Peace Corps appointees)
        for prec in plum_by_fl.get((pf, pl), []):
            if dyr is not None and dyr < prec["start_year"]:
                continue
            if byr is not None and byr > prec["end_year"] - 18:
                continue
            if pm and prec["mid"] and pm != prec["mid"]:
                continue
            if not (is_direct_seed or (pm and prec["mid"] == pm) or (pstate in {"DC", "MD", "VA"})):
                continue
            ag_nid = f"AGENCY:{normalize_name(prec['agency']).replace(' ', '_')[:48]}"
            _add_node(ag_nid, "AGENCY", prec["agency"], seed_source="OPM_PLUM_BOOK")
            _add_edge(
                nid,
                ag_nid,
                "OPM_PLUM_APPOINTEE",
                "OPM_PLUM_BOOK",
                start_year=prec["start_year"],
                end_year=prec["end_year"],
                provenance_url="https://www.opm.gov/about-us/open-government/plum-reporting/plum-archive/",
                wiki_revid=nd["wikipedia_revid"],
                evidence={"position_title": prec["title"], "appointment_type": prec["appt"]},
            )

    # ---- Step 8: Materialize Multi-Hop Revolving-Door & Kinship Paths ----
    out_edges_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ed in edges_out:
        out_edges_by_src[ed["src_id"]].append(ed)

    paths: list[dict[str, Any]] = []
    seen_paths: set[tuple[str, str, str, str]] = set()

    for nid, nd in nodes.items():
        if nd["node_type"] != "PERSON":
            continue
        ed_list = out_edges_by_src.get(nid, [])
        is_congress = any(s.startswith("CONGRESS") for s in nd["seed_sources"])
        is_plum = any(e["relation_type"] == "OPM_PLUM_APPOINTEE" for e in ed_list) or ("OPM_PLUM_BOOK" in nd["seed_sources"])

        # A. 1-hop Revolving Door: Congress or OPM PLUM -> USAID-funded NGO (via Part VII or Wikidata P108/P463)
        for e in ed_list:
            dst = nodes.get(e["dst_id"])
            if not dst or dst["node_type"] != "ORG" or dst["usaid_exposure_const_2026"] < 1_000_000:
                continue
            if is_congress:
                ptype = "CONGRESS_TO_USAID_NGO"
            elif is_plum:
                ptype = "PLUM_AGENCY_TO_USAID_NGO"
            else:
                continue
            pkey = (ptype, nid, nid, e["dst_id"])
            if pkey in seen_paths:
                continue
            seen_paths.add(pkey)
            paths.append(
                {
                    "path_id": f"{ptype}:{nid}->{e['dst_id']}",
                    "path_type": ptype,
                    "hop_count": 1,
                    "person_a_id": nid,
                    "person_a_name": nd["name_raw"],
                    "person_b_id": nid,
                    "person_b_name": nd["name_raw"],
                    "relation_chain": e["relation_type"],
                    "org_id": e["dst_id"],
                    "org_name": dst["name_raw"],
                    "ein": (dst.get("meta") or {}).get("ein") or ((dst.get("meta") or {}).get("usaid_org_match") or {}).get("ein"),
                    "usaid_exposure_const_2026": dst["usaid_exposure_const_2026"],
                    "compensation_usd": e["compensation_usd"],
                    "provenance_json": json.dumps(
                        {
                            "person_a_wikipedia": nd["wikipedia_url"],
                            "edge_source": e["source_ledger"],
                            "edge_years": [e["start_year"], e["end_year"]],
                            "evidence": json.loads(e["evidence_json"]),
                        }
                    ),
                }
            )

        # B. 2-hop Kinship Loops: Congress/PLUM Person A -> Kinship Relative B -> USAID-funded NGO or Agency
        if not (is_congress or is_plum):
            continue
        for k_edge in ed_list:
            if k_edge["relation_type"] not in _KINSHIP_PROPS.values():
                continue
            rel_id = k_edge["dst_id"]
            rel_node = nodes.get(rel_id)
            if not rel_node:
                continue
            for r_edge in out_edges_by_src.get(rel_id, []):
                dst = nodes.get(r_edge["dst_id"])
                if not dst:
                    continue
                is_usaid_org = dst["node_type"] == "ORG" and dst["usaid_exposure_const_2026"] >= 1_000_000
                is_fa_agency = dst["node_type"] == "AGENCY"
                if not (is_usaid_org or is_fa_agency):
                    continue
                ptype = "KINSHIP_TO_USAID_NGO" if is_usaid_org else "KINSHIP_TO_FA_AGENCY"
                pkey = (ptype, nid, rel_id, r_edge["dst_id"])
                if pkey in seen_paths:
                    continue
                seen_paths.add(pkey)
                paths.append(
                    {
                        "path_id": f"{ptype}:{nid}->{rel_id}->{r_edge['dst_id']}",
                        "path_type": ptype,
                        "hop_count": 2,
                        "person_a_id": nid,
                        "person_a_name": nd["name_raw"],
                        "person_b_id": rel_id,
                        "person_b_name": rel_node["name_raw"],
                        "relation_chain": f"{k_edge['relation_type']}->{r_edge['relation_type']}",
                        "org_id": r_edge["dst_id"],
                        "org_name": dst["name_raw"],
                        "ein": (dst.get("meta") or {}).get("ein") or ((dst.get("meta") or {}).get("usaid_org_match") or {}).get("ein"),
                        "usaid_exposure_const_2026": dst["usaid_exposure_const_2026"],
                        "compensation_usd": r_edge["compensation_usd"],
                        "provenance_json": json.dumps(
                            {
                                "person_a_wikipedia": nd["wikipedia_url"],
                                "person_b_wikipedia": rel_node["wikipedia_url"],
                                "kinship_provenance": k_edge["provenance_url"],
                                "role_source": r_edge["source_ledger"],
                                "role_years": [r_edge["start_year"], r_edge["end_year"]],
                            }
                        ),
                    }
                )

    # ---- Step 9: Write Immutable Sorted ZSTD Parquet Tables under data/parquet/stage1c/ ----
    nodes_rows = [
        {
            "node_id": nd["node_id"],
            "node_type": nd["node_type"],
            "wikidata_qid": nd["wikidata_qid"],
            "name_raw": nd["name_raw"],
            "name_norm": nd["name_norm"],
            "birth_year": nd["birth_year"],
            "death_year": nd["death_year"],
            "wikipedia_title": nd["wikipedia_title"],
            "wikipedia_revid": nd["wikipedia_revid"],
            "wikipedia_url": nd["wikipedia_url"],
            "seed_sources_csv": "|".join(sorted(nd["seed_sources"])),
            "usaid_exposure_const_2026": nd["usaid_exposure_const_2026"],
            "metadata_json": json.dumps(nd["meta"], default=str),
        }
        for nd in nodes.values()
    ]

    n_schema = pa.schema(
        [
            ("node_id", pa.string()),
            ("node_type", pa.string()),
            ("wikidata_qid", pa.string()),
            ("name_raw", pa.string()),
            ("name_norm", pa.string()),
            ("birth_year", pa.int64()),
            ("death_year", pa.int64()),
            ("wikipedia_title", pa.string()),
            ("wikipedia_revid", pa.int64()),
            ("wikipedia_url", pa.string()),
            ("seed_sources_csv", pa.string()),
            ("usaid_exposure_const_2026", pa.float64()),
            ("metadata_json", pa.string()),
        ]
    )
    e_schema = pa.schema(
        [
            ("edge_id", pa.string()),
            ("src_id", pa.string()),
            ("dst_id", pa.string()),
            ("relation_type", pa.string()),
            ("start_year", pa.int64()),
            ("end_year", pa.int64()),
            ("source_ledger", pa.string()),
            ("compensation_usd", pa.float64()),
            ("provenance_url", pa.string()),
            ("wikipedia_revid", pa.int64()),
            ("evidence_json", pa.string()),
        ]
    )
    p_schema = pa.schema(
        [
            ("path_id", pa.string()),
            ("path_type", pa.string()),
            ("hop_count", pa.int64()),
            ("person_a_id", pa.string()),
            ("person_a_name", pa.string()),
            ("person_b_id", pa.string()),
            ("person_b_name", pa.string()),
            ("relation_chain", pa.string()),
            ("org_id", pa.string()),
            ("org_name", pa.string()),
            ("ein", pa.string()),
            ("usaid_exposure_const_2026", pa.float64()),
            ("compensation_usd", pa.float64()),
            ("provenance_json", pa.string()),
        ]
    )

    n_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(nodes_rows, schema=n_schema),
        dest_path=out_dir / "poi_nodes.parquet",
        order_by="node_type, name_norm, node_id",
    )
    e_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(edges_out, schema=e_schema),
        dest_path=out_dir / "poi_edges.parquet",
        order_by="relation_type, src_id, dst_id",
    )
    p_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(paths, schema=p_schema),
        dest_path=out_dir / "poi_revolving_door_paths.parquet",
        order_by="usaid_exposure_const_2026 DESC, path_type, person_a_name",
    )

    type_counts: dict[str, int] = defaultdict(int)
    for r in nodes_rows:
        type_counts[r["node_type"]] += 1
    rel_counts: dict[str, int] = defaultdict(int)
    for e in edges_out:
        rel_counts[e["relation_type"]] += 1
    path_counts: dict[str, int] = defaultdict(int)
    for p in paths:
        path_counts[p["path_type"]] += 1

    summary = {
        "nodes_total": n_res.row_count,
        "nodes_by_type": dict(sorted(type_counts.items())),
        "edges_total": e_res.row_count,
        "edges_by_relation": dict(sorted(rel_counts.items())),
        "paths_total": p_res.row_count,
        "paths_by_type": dict(sorted(path_counts.items())),
        "wikipedia_revids_locked": len(revids),
        "infoboxes_parsed": len(wiki_signals),
        "rejected_historical_homonyms": len(rejected_qids),
        "top_paths_sample": sorted(paths, key=lambda x: (-x["usaid_exposure_const_2026"], x["path_type"]))[:20],
        "files": {
            "nodes": "data/parquet/stage1c/poi_nodes.parquet",
            "edges": "data/parquet/stage1c/poi_edges.parquet",
            "paths": "data/parquet/stage1c/poi_revolving_door_paths.parquet",
        },
    }
    (out_dir / "poi_graph_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_wikipedia_poi_graph(), indent=2, default=str))
