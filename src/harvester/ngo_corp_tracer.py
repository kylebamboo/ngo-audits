"""Surgical NGO-Linked Corporate Tracer (`usaid-harvest trace-ngo --ein <EIN>`).

Instead of blanket-crawling 50 state registries, starts strictly from the small set
of corporations linked *inside* a single target NGO:
  - Form 990 `Part VII-B` (`>$100k` independent contractors)
  - Form 990 `Schedule R` (related disregarded LLCs, partnerships, taxable corporations)
  - Form 990 `Schedule L` (Part IV related-party business counterparties)

Resolves each linked corporation through a strict zero-LLM, cost-minimizing cascade:
  Tier 1 ($0.00 local Parquet):
    - `sam_public_v2` (UEI, CAGE, physical street, `entity_url`, `AuthoritativeEin`)
    - `sec_edgar/sec_cik_ein_index.parquet` (`CIK <-> EIN`, ticker)
    - `dol_form5500/forprofit_erisa_annual.parquet` (ERISA/ESOP sponsor EIN)
    - `state_registries/state_entities.parquet` (already-cached state filings)
  Tier 2 ($0.00 live keyless public APIs via `httpx`):
    - 6 zero-CAPTCHA Socrata states (`PA`, `NY`, `CO`, `CT`, `OR`, `TX`)
    - CC0 GLEIF LEI REST API (`api.gleif.org/api/v1/lei-records`: state/country
      registration authority ID, legal address, and parent-child LEI ownership)
  Tier 3 (Surgical Zero-LLM Browser-Use Cloud v4 Warm-CDP Pass — opt-in only):
    - Single warm Browser-Use Cloud v4 Chromium session (`proxyCountryCode=None`,
      `solveCaptchas=False`, zero LLM endpoints) ONLY for:
      (a) Open zero-CAPTCHA state search portals (`GA` eCorp, `MN` MBLS) for
          this NGO's linked corporations domiciled in those states, and
      (b) Corporate `entity_url` pages where `httpx` fails or hits an empty JS SPA shell.
    - Strictly refuses to bypass CAPTCHA/Turnstile/Incapsula-gated state portals
      (`CA`, `VA`, `MD`, `WI`, `NC`, `WA`, `MO`, `UT`, `IA`, `ME`, `MA`, `FL`),
      recording `STATE_PORTAL_CAPTCHA_GAP` cleanly instead.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR
from common.parquet_io import memory_duckdb
from harvester.budget import PostgresHarvesterBudget
from harvester.transport import (
    BrowserUseBaaSClient,
    HarvesterBudgetState,
    _has_captcha_gate,
    fetch_httpx_first,
    fetch_via_cdp_browser,
    save_content_addressed,
)
from ingest.sam_public_v2 import normalize_org_name_py
from ingest.state_registries import SOCRATA_ENDPOINTS, fetch_targeted_state_entities

CORP_TRACES_DIR = ARTIFACTS_DIR / "corp_traces"
GLEIF_API_URL = "https://api.gleif.org/api/v1/lei-records"

# Verified state portal accessibility classes (never bypass CAPTCHA/Incapsula gates)
SOCRATA_OPEN_STATES = frozenset({"PA", "NY", "CO", "CT", "OR", "TX"})
OPEN_CDP_PORTAL_STATES = frozenset({"GA", "MN"})
CAPTCHA_OR_WAF_GATED_STATES = frozenset({"CA", "FL", "IA", "MA", "MD", "ME", "MO", "MT", "NC", "UT", "VA", "WA", "WI"})


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def _clean_ein(ein: str) -> str:
    d = re.sub(r"[^0-9]", "", ein).zfill(9)
    if len(d) != 9 or d == "000000000":
        raise ValueError(f"Invalid EIN: {ein!r}")
    return d


def extract_ngo_linked_corporations(
    ein: str,
    *,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Extract all unique corporations linked inside one NGO (`Part VII-B`, `Schedule R`, `Schedule L`)."""
    clean_ein = _clean_ein(ein)
    by_norm: dict[str, dict[str, Any]] = {}

    def _upsert(
        *,
        raw_name: str,
        source: str,
        state_hint: str | None = None,
        zip5_hint: str | None = None,
        disclosed_ein: str | None = None,
        dollar_exposure: float = 0.0,
        detail: str | None = None,
    ) -> None:
        norm = normalize_org_name_py(raw_name)
        if len(norm) < 3:
            return
        st = (state_hint or "").strip().upper()
        if len(st) != 2 or not st.isalpha():
            st = ""
        z5 = re.sub(r"[^0-9]", "", zip5_hint or "")[:5]
        ein_d = re.sub(r"[^0-9]", "", disclosed_ein or "")
        ein_clean = ein_d.zfill(9) if len(ein_d) == 9 and ein_d != "000000000" else None

        rec = by_norm.get(norm)
        if rec is None:
            by_norm[norm] = {
                "corp_name": raw_name.strip(),
                "corp_name_norm": norm,
                "sources": [source],
                "state_hint": st or None,
                "zip5_hint": z5 or None,
                "disclosed_ein": ein_clean,
                "dollar_exposure_usd": round(float(dollar_exposure or 0.0), 2),
                "details": [detail] if detail else [],
            }
        else:
            if source not in rec["sources"]:
                rec["sources"].append(source)
            if not rec["state_hint"] and st:
                rec["state_hint"] = st
            if not rec["zip5_hint"] and z5:
                rec["zip5_hint"] = z5
            if not rec["disclosed_ein"] and ein_clean:
                rec["disclosed_ein"] = ein_clean
            rec["dollar_exposure_usd"] = round(rec["dollar_exposure_usd"] + float(dollar_exposure or 0.0), 2)
            if detail and detail not in rec["details"] and len(rec["details"]) < 5:
                rec["details"].append(detail)

    p7b_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
    dom_p7b = parquet_root / "domestic_cohort" / "irs990_schedules_part7b.parquet"
    if dom_p7b.exists():
        p7b_files.append(dom_p7b)

    sr_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
    dom_sr = parquet_root / "domestic_cohort" / "irs990_schedules_r.parquet"
    if dom_sr.exists():
        sr_files.append(dom_sr)

    sl_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_l.parquet"))
    dom_sl = parquet_root / "domestic_cohort" / "irs990_schedules_l.parquet"
    if dom_sl.exists():
        sl_files.append(dom_sl)

    with memory_duckdb() as conn:
        if p7b_files:
            paths = ", ".join(f"'{_esc(p)}'" for p in p7b_files)
            rows = conn.execute(
                f"""
                SELECT
                    contractor_name,
                    ANY_VALUE(contractor_state) AS st,
                    ANY_VALUE(contractor_zip5) AS z5,
                    SUM(COALESCE(compensation_amt, 0.0)) AS tot_usd,
                    ANY_VALUE(services_desc) AS svc
                FROM read_parquet([{paths}], union_by_name=true)
                WHERE ein = ? AND contractor_name IS NOT NULL AND TRIM(contractor_name) <> ''
                GROUP BY contractor_name
                ORDER BY tot_usd DESC
                """,
                [clean_ein],
            ).fetchall()
            for cname, st, z5, tot, svc in rows:
                _upsert(
                    raw_name=str(cname),
                    source="PART7B_CONTRACTOR",
                    state_hint=st,
                    zip5_hint=z5,
                    dollar_exposure=float(tot or 0.0),
                    detail=f"Part VII-B: {svc}" if svc else "Part VII-B >$100k contractor",
                )

        if sr_files:
            paths = ", ".join(f"'{_esc(p)}'" for p in sr_files)
            rows = conn.execute(
                f"""
                SELECT
                    related_org_name,
                    ANY_VALUE(related_ein) AS rein,
                    ANY_VALUE(domicile_state_or_country) AS dom,
                    ANY_VALUE(schedule_r_part) AS part_no,
                    MAX(COALESCE(amount_or_income_usd, 0.0)) AS amt
                FROM read_parquet([{paths}], union_by_name=true)
                WHERE ein = ?
                  AND related_org_name IS NOT NULL AND TRIM(related_org_name) <> ''
                  AND COALESCE(related_ein, '') <> ?
                GROUP BY related_org_name
                """,
                [clean_ein, clean_ein],
            ).fetchall()
            for rname, rein, dom, part_no, amt in rows:
                _upsert(
                    raw_name=str(rname),
                    source=f"SCHEDULE_R_PART{part_no}" if part_no else "SCHEDULE_R",
                    state_hint=dom,
                    disclosed_ein=rein,
                    dollar_exposure=float(amt or 0.0),
                    detail=f"Schedule R Part {part_no} affiliate",
                )

        if sl_files:
            paths = ", ".join(f"'{_esc(p)}'" for p in sl_files)
            rows = conn.execute(
                f"""
                SELECT
                    interested_person,
                    ANY_VALUE(relationship_desc) AS rel,
                    SUM(COALESCE(transaction_amount, balance_due_amount, 0.0)) AS tot_usd
                FROM read_parquet([{paths}], union_by_name=true)
                WHERE ein = ?
                  AND interested_person IS NOT NULL AND TRIM(interested_person) <> ''
                  AND REGEXP_MATCHES(UPPER(interested_person), '\\b(INC|LLC|LLP|LP|CORP|LTD|CO|GROUP|PARTNERS|ASSOCIATES|SOLUTIONS|SERVICES|HOLDINGS)\\b')
                GROUP BY interested_person
                """,
                [clean_ein],
            ).fetchall()
            for pname, rel, tot in rows:
                _upsert(
                    raw_name=str(pname),
                    source="SCHEDULE_L_ENTITY",
                    dollar_exposure=float(tot or 0.0),
                    detail=f"Schedule L: {rel}" if rel else "Schedule L related entity",
                )

    return sorted(by_norm.values(), key=lambda x: (-float(x["dollar_exposure_usd"]), x["corp_name_norm"]))


def lookup_gleif_lei(
    client: httpx.Client,
    corp_name: str,
    corp_name_norm: str,
) -> dict[str, Any] | None:
    """Query free CC0 GLEIF LEI REST API and accept only exact normalized-name matches."""
    try:
        resp = client.get(
            GLEIF_API_URL,
            params={"filter[fulltext]": corp_name[:80], "page[size]": 5},
        )
        if resp.status_code != 200:
            return None
        items = resp.json().get("data", [])
    except (httpx.HTTPError, ValueError):
        return None

    for item in items:
        attrs = item.get("attributes") or {}
        ent = attrs.get("entity") or {}
        legal = (ent.get("legalName") or {}).get("name") or ""
        if normalize_org_name_py(legal) != corp_name_norm:
            continue
        addr = ent.get("legalAddress") or {}
        lines = addr.get("addressLines") or []
        return {
            "lei": item.get("id"),
            "legal_name": legal,
            "jurisdiction": ent.get("jurisdiction"),
            "registered_as": ent.get("registeredAs"),
            "status": ent.get("status"),
            "legal_address": ", ".join(
                [p for p in [lines[0] if lines else None, addr.get("city"), addr.get("region"), addr.get("postalCode"), addr.get("country")] if p]
            ),
            "source": "api.gleif.org/v1/lei-records (CC0-1.0)",
        }
    return None


def _lookup_open_state_portal_via_cdp(
    browser: Any,
    state: str,
    corp_name: str,
    corp_name_norm: str,
    *,
    timeout_seconds: float = 25.0,
) -> dict[str, Any]:
    """Query an open, zero-CAPTCHA state portal (`GA` eCorp or `MN` MBLS) over an already-warm CDP browser."""
    st = state.upper()
    context = browser.contexts[0] if browser.contexts else browser.new_context()
    page = context.new_page()
    try:
        if st == "MN":
            url = "https://mblsportal.sos.mn.gov/Business/Search"
            page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
            html = page.content().encode("utf-8")
            if _has_captcha_gate(html):
                return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "CAPTCHA_BLOCKED", "state": st, "url": url}
            inp = page.locator("input#BusinessName, input[name='BusinessName']").first
            inp.fill(corp_name[:60])
            page.locator("button[type='submit'], input[type='submit']").first.click()
            page.wait_for_load_state("networkidle", timeout=15_000)
            res_html = page.content().encode("utf-8")
            if _has_captcha_gate(res_html):
                return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "CAPTCHA_BLOCKED", "state": st, "url": page.url}
            sha, path = save_content_addressed(res_html, ".html")
            rows_txt = page.locator("table tbody tr").all_inner_texts()[:10]
            matched_rows = [r.strip() for r in rows_txt if corp_name_norm.split()[0] in normalize_org_name_py(r)]
            return {
                "status": "MATCHED" if matched_rows else "NO_MATCH",
                "state": st,
                "url": page.url,
                "artifact_sha256": sha,
                "artifact_path": str(path),
                "matched_rows": matched_rows[:5],
                "transport_used": "browser_use_cdp",
            }

        if st == "GA":
            url = "https://ecorp.sos.ga.gov/BusinessSearch"
            page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
            html = page.content().encode("utf-8")
            if _has_captcha_gate(html):
                return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "CAPTCHA_BLOCKED", "state": st, "url": url}
            inp = page.locator("input#txtBusinessName, input[name='txtBusinessName']").first
            inp.fill(corp_name[:60])
            page.locator("input#btnSearch, button#btnSearch").first.click()
            page.wait_for_load_state("networkidle", timeout=15_000)
            res_html = page.content().encode("utf-8")
            if _has_captcha_gate(res_html):
                return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "CAPTCHA_BLOCKED", "state": st, "url": page.url}
            sha, path = save_content_addressed(res_html, ".html")
            rows_txt = page.locator("table#grid_businessList tbody tr").all_inner_texts()[:10]
            matched_rows = [r.strip() for r in rows_txt if corp_name_norm.split()[0] in normalize_org_name_py(r)]
            return {
                "status": "MATCHED" if matched_rows else "NO_MATCH",
                "state": st,
                "url": page.url,
                "artifact_sha256": sha,
                "artifact_path": str(path),
                "matched_rows": matched_rows[:5],
                "transport_used": "browser_use_cdp",
            }

        return {"status": "UNSUPPORTED_PORTAL", "state": st}
    except Exception as exc:
        return {"status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "CDP_LOOKUP_ERROR", "state": st, "error": str(exc)[:220]}
    finally:
        try:
            page.close()
        except Exception:
            pass


def trace_ngo_linked_corporations(
    ein: str,
    *,
    parquet_root: Path = PARQUET_DIR,
    allow_cdp_fallback: bool = False,
    max_corps: int = 35,
    max_gleif_lookups: int = 20,
    max_cdp_targets: int = 10,
    record_pg: bool = True,
    database_url: str = DATABASE_URL,
) -> dict[str, Any]:
    """Run the surgical Tier-1 -> Tier-2 -> Tier-3 corporate trace for one target NGO EIN."""
    clean_ein = _clean_ein(ein)
    corps = extract_ngo_linked_corporations(clean_ein, parquet_root=parquet_root)[:max_corps]
    if not corps:
        return {
            "ein": clean_ein,
            "linked_corporations_count": 0,
            "corporations": [],
            "summary": {"resolved_any": 0, "cdp_session_opened": False},
        }

    # --- Tier 1: $0.00 Local Parquet Enrichment ---
    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    ein_p = parquet_root / "sam_public_v2" / "authoritative_ein_matches.parquet"
    sec_p = parquet_root / "sec_edgar" / "sec_cik_ein_index.parquet"
    dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
    st_ent_p = parquet_root / "state_registries" / "state_entities.parquet"
    st_off_p = parquet_root / "state_registries" / "state_entity_officers.parquet"

    norms = [c["corp_name_norm"] for c in corps]
    sam_by_norm: dict[str, dict[str, Any]] = {}
    auth_ein_by_norm: dict[str, dict[str, Any]] = {}
    sec_by_norm: dict[str, dict[str, Any]] = {}
    dol_by_norm: dict[str, dict[str, Any]] = {}
    state_by_norm: dict[str, list[dict[str, Any]]] = {}

    with memory_duckdb() as conn:
        if sam_p.exists():
            for r in conn.execute(
                f"""
                SELECT legal_name_norm, uei, cage, phy_line1, phy_city, phy_state, phy_zip5, entity_url, primary_naics
                FROM read_parquet('{_esc(sam_p)}')
                WHERE legal_name_norm IN ({', '.join(['?'] * len(norms))})
                """,
                norms,
            ).fetchall():
                sam_by_norm[str(r[0])] = {
                    "uei": r[1],
                    "cage": r[2],
                    "phy_line1": r[3],
                    "phy_city": r[4],
                    "phy_state": r[5],
                    "phy_zip5": r[6],
                    "entity_url": r[7],
                    "primary_naics": r[8],
                }
        if ein_p.exists():
            for r in conn.execute(
                f"""
                SELECT name_norm, matched_ein, match_status, top_ein_count
                FROM read_parquet('{_esc(ein_p)}')
                WHERE name_norm IN ({', '.join(['?'] * len(norms))})
                  AND matched_ein IS NOT NULL
                """,
                norms,
            ).fetchall():
                auth_ein_by_norm[str(r[0])] = {
                    "ein": r[1],
                    "match_status": r[2],
                    "evidence_count": int(r[3] or 0),
                }
        if sec_p.exists():
            for r in conn.execute(
                f"""
                SELECT entity_name_norm, cik, ein, primary_ticker, sic_description, state_of_inc
                FROM read_parquet('{_esc(sec_p)}')
                WHERE entity_name_norm IN ({', '.join(['?'] * len(norms))})
                """,
                norms,
            ).fetchall():
                sec_by_norm[str(r[0])] = {
                    "cik": r[1],
                    "ein": r[2],
                    "ticker": r[3],
                    "sic_description": r[4],
                    "state_of_inc": r[5],
                }
        if dol_p.exists():
            for r in conn.execute(
                f"""
                SELECT sponsor_name_norm, spons_dfe_ein, MAX(us_active_headcount_proxy), MAX(CASE WHEN has_esop_plan THEN 1 ELSE 0 END)
                FROM read_parquet('{_esc(dol_p)}')
                WHERE sponsor_name_norm IN ({', '.join(['?'] * len(norms))})
                GROUP BY 1, 2
                """,
                norms,
            ).fetchall():
                dol_by_norm[str(r[0])] = {
                    "spons_dfe_ein": r[1],
                    "peak_us_active_headcount": int(r[2]) if r[2] is not None else None,
                    "has_esop": bool(r[3]),
                }
        if st_ent_p.exists():
            for r in conn.execute(
                f"""
                SELECT entity_name_norm, state, entity_id, entity_name, status, entity_type, formed_date, fei_ein, phy_addr_norm, registered_agent_name
                FROM read_parquet('{_esc(st_ent_p)}')
                WHERE entity_name_norm IN ({', '.join(['?'] * len(norms))})
                """,
                norms,
            ).fetchall():
                offs: list[dict[str, Any]] = []
                if st_off_p.exists():
                    orows = conn.execute(
                        f"SELECT role, person_or_agent_name FROM read_parquet('{_esc(st_off_p)}') WHERE state = ? AND entity_id = ? LIMIT 8",
                        [r[1], r[2]],
                    ).fetchall()
                    offs = [{"role": o[0], "name": o[1]} for o in orows]
                state_by_norm.setdefault(str(r[0]), []).append(
                    {
                        "state": r[1],
                        "entity_id": r[2],
                        "entity_name": r[3],
                        "status": r[4],
                        "entity_type": r[5],
                        "formed_date": r[6],
                        "fei_ein": r[7],
                        "phy_addr_norm": r[8],
                        "registered_agent_name": r[9],
                        "officers": offs,
                        "source": "local_state_registries_cache",
                    }
                )

    # --- Tier 2A: Live $0.00 Socrata SoQL for uncached corporations in PA/NY/CO/CT/OR/TX ---
    socrata_targets: dict[str, list[str]] = {}
    for c in corps:
        st = (c.get("state_hint") or (sam_by_norm.get(c["corp_name_norm"], {}).get("phy_state")) or "").upper()
        if st in SOCRATA_OPEN_STATES and c["corp_name_norm"] not in state_by_norm:
            socrata_targets.setdefault(st, []).append(c["corp_name"])

    if socrata_targets:
        ents, offs, _ = fetch_targeted_state_entities(socrata_targets, max_rows_per_query=40)
        offs_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for o in offs:
            offs_by_key.setdefault((str(o["state"]), str(o["entity_id"])), []).append(
                {"role": o["role"], "name": o["person_or_agent_name"]}
            )
        for e in ents:
            enorm = str(e["entity_name_norm"])
            if enorm in set(norms):
                state_by_norm.setdefault(enorm, []).append(
                    {
                        "state": e["state"],
                        "entity_id": e["entity_id"],
                        "entity_name": e["entity_name"],
                        "status": e["status"],
                        "entity_type": e["entity_type"],
                        "formed_date": e["formed_date"],
                        "fei_ein": e["fei_ein"],
                        "phy_addr_norm": e["phy_addr_norm"],
                        "registered_agent_name": e["registered_agent_name"],
                        "officers": offs_by_key.get((str(e["state"]), str(e["entity_id"])), [])[:8],
                        "source": SOCRATA_ENDPOINTS.get("CT_MASTER" if e["state"] == "CT" else e["state"], {}).get("source", "socrata"),
                    }
                )

    # --- Tier 2B: Live $0.00 CC0 GLEIF LEI lookups for corporations missing state reg ID ---
    gleif_by_norm: dict[str, dict[str, Any]] = {}
    gleif_queries = 0
    with httpx.Client(timeout=15.0, headers={"User-Agent": "usaid-audit/0.1 (public-record research)"}) as http_client:
        for c in corps:
            if gleif_queries >= max_gleif_lookups:
                break
            norm = c["corp_name_norm"]
            if norm in state_by_norm:
                continue
            gleif_queries += 1
            hit = lookup_gleif_lei(http_client, c["corp_name"], norm)
            if hit:
                gleif_by_norm[norm] = hit

    # --- Tier 2C: httpx-first corporate `entity_url` checks (collect JS-SPA/failed URLs for Tier 3) ---
    web_results_by_norm: dict[str, dict[str, Any]] = {}
    cdp_url_queue: list[tuple[str, str]] = []
    cdp_portal_queue: list[tuple[str, str, str]] = []

    for c in corps:
        norm = c["corp_name_norm"]
        sam = sam_by_norm.get(norm)
        st = (c.get("state_hint") or (sam.get("phy_state") if sam else None) or "").upper()

        # Queue open non-CAPTCHA state portals (GA, MN) if not yet matched
        if st in OPEN_CDP_PORTAL_STATES and norm not in state_by_norm and len(cdp_portal_queue) < max_cdp_targets:
            cdp_portal_queue.append((norm, st, c["corp_name"]))

        # Try corporate entity_url over direct httpx ($0.00) first
        raw_url = (sam or {}).get("entity_url")
        if raw_url:
            clean_url = raw_url.strip()
            if not clean_url.startswith(("http://", "https://")):
                clean_url = f"https://{clean_url}"
            hres = fetch_httpx_first(clean_url, allow_cdp_fallback=False, timeout_seconds=12.0)
            if hres.status == "COMPLETED":
                web_results_by_norm[norm] = {
                    "url": hres.final_url,
                    "status": "COMPLETED",
                    "transport_used": "httpx",
                    "sha256": hres.sha256,
                    "byte_size": hres.byte_size,
                }
            elif hres.gap_reason in ("CAPTCHA_BLOCKED", "HTTP_NOT_FOUND"):
                web_results_by_norm[norm] = {
                    "url": clean_url,
                    "status": "UNSCREENED_ARTIFACT_GAP",
                    "transport_used": "httpx",
                    "gap_reason": hres.gap_reason,
                }
            elif allow_cdp_fallback and len(cdp_url_queue) < max_cdp_targets:
                cdp_url_queue.append((norm, clean_url))
            else:
                web_results_by_norm[norm] = {
                    "url": clean_url,
                    "status": "UNSCREENED_ARTIFACT_GAP",
                    "transport_used": "httpx",
                    "gap_reason": hres.gap_reason,
                }

    # --- Tier 3: Single Warm Zero-LLM Browser-Use Cloud v4 CDP Session (ONLY if needed & opted in!) ---
    cdp_session_telemetry: dict[str, Any] = {}
    cdp_portal_results: dict[str, dict[str, Any]] = {}
    cdp_opened = False

    if allow_cdp_fallback and (cdp_portal_queue or cdp_url_queue):
        run_id = str(uuid.uuid4())
        mem_budget = HarvesterBudgetState()
        pg_budget = PostgresHarvesterBudget(run_id=run_id, database_url=database_url) if record_pg else None
        if pg_budget:
            pg_budget.assert_within_budget()

        from playwright.sync_api import sync_playwright

        baas = BrowserUseBaaSClient(budget=mem_budget)
        cdp_opened = True
        with baas.open_browser(
            proxy_country_code=None,
            timeout_minutes=5,
            metadata={"purpose": "ngo-linked-corp-trace", "ngo_ein": clean_ein, "llm": "disabled"},
        ) as session:
            cdp_session_telemetry = session["_telemetry"]
            cdp_url = session.get("cdpUrl")
            if cdp_url:
                with sync_playwright() as pw:
                    browser = pw.chromium.connect_over_cdp(cdp_url)
                    try:
                        for norm, st, cname in cdp_portal_queue:
                            cdp_portal_results[norm] = _lookup_open_state_portal_via_cdp(
                                browser, st, cname, norm
                            )
                        for norm, target_url in cdp_url_queue:
                            cres = fetch_via_cdp_browser(
                                browser,
                                target_url,
                                timeout_seconds=20.0,
                                session_id=str(session.get("id") or ""),
                            )
                            web_results_by_norm[norm] = {
                                "url": cres.final_url,
                                "status": cres.status,
                                "transport_used": cres.transport_used,
                                "sha256": cres.sha256,
                                "byte_size": cres.byte_size,
                                "gap_reason": cres.gap_reason,
                            }
                    finally:
                        browser.close()

        if pg_budget and cdp_session_telemetry:
            valid_sid: str | None = None
            if cdp_session_telemetry.get("session_id"):
                try:
                    valid_sid = str(uuid.UUID(str(cdp_session_telemetry["session_id"])))
                except ValueError:
                    valid_sid = None
            pg_budget.record_usage(
                transport="browser_use_cdp",
                proxy_used_mb=float(cdp_session_telemetry.get("proxy_used_mb") or 0.0),
                browser_minutes=float(cdp_session_telemetry.get("browser_minutes") or 0.0),
                proxy_cost_usd=float(cdp_session_telemetry.get("proxy_cost_usd") or 0.0),
                browser_cost_usd=float(cdp_session_telemetry.get("browser_cost_usd") or 0.0),
                proxy_mode=str(cdp_session_telemetry.get("proxy_mode") or "direct"),
                browser_session_id=valid_sid,
            )

    # Assemble per-corporation traceability dossier
    enriched_corps: list[dict[str, Any]] = []
    counts = {
        "with_ein": 0,
        "with_sam_street": 0,
        "with_sec_or_dol": 0,
        "with_state_registry": 0,
        "with_gleif_lei": 0,
        "with_cdp_portal_hit": 0,
        "with_web_snapshot": 0,
        "state_portal_captcha_gaps": 0,
    }

    for c in corps:
        norm = c["corp_name_norm"]
        sam = sam_by_norm.get(norm)
        aein = auth_ein_by_norm.get(norm)
        sec = sec_by_norm.get(norm)
        dol = dol_by_norm.get(norm)
        st_hits = state_by_norm.get(norm, [])
        gleif = gleif_by_norm.get(norm)
        cdp_st = cdp_portal_results.get(norm)
        web = web_results_by_norm.get(norm)

        resolved_ein = (
            c.get("disclosed_ein")
            or (sec or {}).get("ein")
            or (dol or {}).get("spons_dfe_ein")
            or (aein or {}).get("ein")
            or next((h["fei_ein"] for h in st_hits if h.get("fei_ein")), None)
        )

        st = (c.get("state_hint") or (sam.get("phy_state") if sam else None) or "").upper()
        state_gap: str | None = None
        if not st_hits and not (cdp_st and cdp_st.get("status") == "MATCHED"):
            if st in CAPTCHA_OR_WAF_GATED_STATES:
                state_gap = f"STATE_PORTAL_CAPTCHA_GAP ({st})"
                counts["state_portal_captcha_gaps"] += 1

        if resolved_ein:
            counts["with_ein"] += 1
        if sam:
            counts["with_sam_street"] += 1
        if sec or dol:
            counts["with_sec_or_dol"] += 1
        if st_hits:
            counts["with_state_registry"] += 1
        if gleif:
            counts["with_gleif_lei"] += 1
        if cdp_st and cdp_st.get("status") == "MATCHED":
            counts["with_cdp_portal_hit"] += 1
        if web and web.get("status") == "COMPLETED":
            counts["with_web_snapshot"] += 1

        enriched_corps.append(
            {
                **c,
                "resolved_ein": resolved_ein,
                "sam_public_v2": sam,
                "authoritative_ein": aein,
                "sec_edgar": sec,
                "dol_form5500": dol,
                "state_registry_hits": st_hits,
                "gleif_lei": gleif,
                "cdp_state_portal": cdp_st,
                "corporate_web_snapshot": web,
                "state_gap_status": state_gap,
            }
        )

    out = {
        "ngo_ein": clean_ein,
        "generated_at": datetime.now(UTC).isoformat(),
        "linked_corporations_count": len(enriched_corps),
        "allow_cdp_fallback": allow_cdp_fallback,
        "cdp_session_opened": cdp_opened,
        "cdp_targets_attempted": {
            "open_state_portals": len(cdp_portal_queue),
            "corporate_urls_after_httpx_fail": len(cdp_url_queue),
        },
        "cdp_session_telemetry": cdp_session_telemetry,
        "coverage_summary": counts,
        "corporations": enriched_corps,
    }
    CORP_TRACES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CORP_TRACES_DIR / f"ngo_corp_trace_{clean_ein}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    out["report_path"] = str(out_path)
    return out
