"""Surgical httpx-first + Zero-LLM Browser-Use Cloud v4 CDP Explorer for Redacted Foreign Aid.

Investigates the highest-dollar remaining still-redacted awards (`>=$10M`, non-SBOIOA)
using strictly public, sanctioned government & multilateral endpoints:
  1. USAspending v2 live Award Detail API (`$0.00` httpx) — recovers full un-truncated
     award descriptions & parent metadata dropped from bulk transaction CSVs.
  2. d-portal IATI Registry JSON (`$0.00` httpx) — detects statutory FATAA 2016
     redaction flags (`Foreign Aid Transparency and Accountability Act of 2016`),
     recovers true country slugs, and checks non-USAID IATI co-reporters.
  3. Single warm zero-LLM Browser-Use Cloud v4 CDP session (`proxyCountryCode=None`,
     `solveCaptchas=False`, strictly zero LLM endpoints, guaranteed `stop()` + exact
     billing telemetry):
       - `SAM.gov` Contract Opportunities & Contract Data SPA (`sam.gov/search/...`)
       - `Oversight.gov` IG Audit Reports (`oversight.gov/reports?...`)
       - `USAID OIG` Search (`oig.usaid.gov/search/node?...`)
     Zero CAPTCHA/WAF bypass: any challenged portal logs `UNSCREENED_ARTIFACT_GAP`.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb
from harvester.transport import (
    BrowserUseBaaSClient,
    HarvesterBudgetState,
    _has_captcha_gate,
    save_content_addressed,
)

EXPLORER_REPORT_DIR = ARTIFACTS_DIR / "reports"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.I | re.S)

# Strict high-precision institutional entity matchers for official descriptions / SAM notices
_EXPLICIT_ENTITY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"AFGHANISTAN INFRASTRUCTURE TRUST FUND|\bAITF\b", re.I), "ASIAN DEVELOPMENT BANK (AITF)"),
    (re.compile(r"AFGHANISTAN RECONSTRUCTION TRUST FUND|\bARTF\b|\bWORLD BANK\b", re.I), "WORLD BANK (IBRD / ARTF)"),
    (re.compile(r"WORLD FOOD PROGRAM|COUNTRY STRATEGIC PLAN.{0,80}FOOD ASSISTANCE|FOOD ASSISTANCE.{0,80}COUNTRY STRATEGIC PLAN", re.I), "UNITED NATIONS WORLD FOOD PROGRAMME"),
    (re.compile(r"\bUNICEF\b|UNITED NATIONS CHILDREN'?S FUND", re.I), "UNICEF"),
    (re.compile(r"\bUNHCR\b|UNITED NATIONS HIGH COMMISSIONER FOR REFUGEES", re.I), "UN REFUGEE AGENCY (UNHCR)"),
    (re.compile(r"\bWORLD HEALTH ORGANIZATION\b", re.I), "WORLD HEALTH ORGANIZATION"),
    (re.compile(r"INTERNATIONAL ORGANIZATION FOR MIGRATION|\bIOM\b", re.I), "INTERNATIONAL ORGANIZATION FOR MIGRATION"),
    (re.compile(r"INTERNATIONAL COMMITTEE OF THE RED CROSS|\bICRC\b", re.I), "INTERNATIONAL COMMITTEE OF THE RED CROSS (ICRC)"),
    (re.compile(r"\bGLOBAL FUND\b", re.I), "THE GLOBAL FUND (AIDS, TB & MALARIA)"),
    (re.compile(r"\bGAVI\b", re.I), "GAVI ALLIANCE"),
    (re.compile(r"\bDYNCORP\b", re.I), "DYNCORP INTERNATIONAL LLC"),
    (re.compile(r"\bCHEMONICS\b", re.I), "CHEMONICS INTERNATIONAL INC"),
    (re.compile(r"\bTETRA TECH\b", re.I), "TETRA TECH INC"),
    (re.compile(r"\bDAI GLOBAL\b|DEVELOPMENT ALTERNATIVES,?\s+INC", re.I), "DAI GLOBAL LLC"),
    (re.compile(r"\bBLACK\s*&\s*VEATCH\b", re.I), "BLACK & VEATCH SPECIAL PROJECTS CORP"),
    (re.compile(r"\bLOUIS BERGER\b|\bBERGER GROUP\b", re.I), "LOUIS BERGER GROUP"),
    (re.compile(r"\bFLUOR\b", re.I), "FLUOR INTERCONTINENTAL INC"),
    (re.compile(r"\bPAE\b|PACIFIC ARCHITECTS AND ENGINEERS", re.I), "PAE GOVERNMENT SERVICES INC"),
    (re.compile(r"\bGARDAWORLD\b|\bAEGIS DEFENSE\b", re.I), "GARDAWORLD / AEGIS"),
    (re.compile(r"\bTRIPLE CANOPY\b|\bCONSTELLIS\b", re.I), "CONSTELLIS / TRIPLE CANOPY"),
    (re.compile(r"\bACADEMI\b|\bBLACKWATER\b", re.I), "ACADEMI TRAINING CENTER LLC"),
    (re.compile(r"\bTHE ASIA FOUNDATION\b", re.I), "THE ASIA FOUNDATION"),
    (re.compile(r"\bMERCY CORPS\b", re.I), "MERCY CORPS"),
    (re.compile(r"\bSAVE THE CHILDREN\b", re.I), "SAVE THE CHILDREN FEDERATION"),
    (re.compile(r"\bINTERNATIONAL RESCUE COMMITTEE\b", re.I), "INTERNATIONAL RESCUE COMMITTEE"),
    (re.compile(r"\bCATHOLIC RELIEF SERVICES\b", re.I), "CATHOLIC RELIEF SERVICES"),
    (re.compile(r"\bCARE\s+USA\b|COOPERATIVE FOR ASSISTANCE AND RELIEF EVERYWHERE", re.I), "CARE USA"),
]


def _plain_text(raw_html: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", html.unescape(cleaned)).strip()


def _match_explicit_entity(text: str) -> str | None:
    if not text:
        return None
    for pat, name in _EXPLICIT_ENTITY_PATTERNS:
        if pat.search(text):
            return name
    return None


def _hyphenate_usaid_code(norm_code: str) -> list[str]:
    """Generate exact search variants (compact + standard hyphenated USAID/State format)."""
    variants = [norm_code]
    # e.g. AID306I090600517 -> AID-306-I-09-06-00517, AID-306-A-00-09-00511
    m = re.fullmatch(r"AID(\d{3})([A-Z]{1,2})(\d{2})(\d{2})(\d{5})", norm_code)
    if m:
        variants.append(f"AID-{m.group(1)}-{m.group(2)}-{m.group(3)}-{m.group(4)}-{m.group(5)}")
    m2 = re.fullmatch(r"AID([A-Z]{3})([A-Z])(\d{2})(\d{2})(\d{5})", norm_code)
    if m2:
        variants.append(f"AID-{m2.group(1)}-{m2.group(2)}-{m2.group(3)}-{m2.group(4)}-{m2.group(5)}")
    return variants


def load_top_still_redacted_targets(
    *,
    limit: int = 15,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Return top remaining still-redacted non-SBOIOA awards >=$10M."""
    norm_dir = parquet_root / "normalized"
    sa_p = str(norm_dir / "awards_standalone.parquet").replace("'", "''")
    ch_p = str(norm_dir / "awards_child_orders.parquet").replace("'", "''")
    unm_p = str(norm_dir / "redacted_award_unmasking.parquet").replace("'", "''")
    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH masked AS (
                SELECT generated_unique_award_id, norm_award_code, awarding_agency_code,
                       recipient_name_norm AS redacted_bucket, pop_country_code,
                       min_fiscal_year, max_fiscal_year,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS ob26,
                       award_description
                FROM (
                    SELECT generated_unique_award_id, norm_award_code, awarding_agency_code,
                           recipient_name_norm, pop_country_code, min_fiscal_year, max_fiscal_year,
                           net_obligated_const_2026, award_description
                    FROM read_parquet('{sa_p}')
                    UNION ALL
                    SELECT generated_unique_award_id, norm_award_code, awarding_agency_code,
                           recipient_name_norm, pop_country_code, min_fiscal_year, max_fiscal_year,
                           net_obligated_const_2026, award_description
                    FROM read_parquet('{ch_p}')
                )
                WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
            )
            SELECT m.generated_unique_award_id, m.norm_award_code, m.awarding_agency_code,
                   m.redacted_bucket, m.pop_country_code, m.min_fiscal_year, m.max_fiscal_year,
                   m.ob26, COALESCE(m.award_description, '')
            FROM masked m
            LEFT JOIN read_parquet('{unm_p}') u
              ON m.generated_unique_award_id = u.generated_unique_award_id
             AND u.unmask_method <> 'STILL_REDACTED'
            WHERE u.generated_unique_award_id IS NULL
              AND m.norm_award_code IS NOT NULL AND m.norm_award_code <> ''
              AND m.norm_award_code NOT LIKE 'SBOIOA%'
            ORDER BY m.ob26 DESC
            LIMIT ?
            """,
            [limit],
        ).fetchall()
    return [
        {
            "generated_unique_award_id": str(r[0]),
            "norm_award_code": str(r[1]),
            "awarding_agency_code": str(r[2]),
            "redacted_bucket": str(r[3]),
            "pop_country_code": str(r[4] or ""),
            "min_fiscal_year": int(r[5]) if r[5] else None,
            "max_fiscal_year": int(r[6]) if r[6] else None,
            "net_obligated_const_2026": float(r[7] or 0.0),
            "bulk_description": str(r[8] or ""),
        }
        for r in rows
    ]


def _probe_usaspending_v2(client: httpx.Client, award_id: str) -> dict[str, Any]:
    try:
        r = client.get(f"https://api.usaspending.gov/api/v2/awards/{award_id}/", timeout=15.0)
        if r.status_code != 200:
            return {"status": f"HTTP_{r.status_code}"}
        j = r.json()
        rec = j.get("recipient") or {}
        parent = j.get("parent_award") or {}
        return {
            "status": "OK",
            "recipient_name": rec.get("recipient_name"),
            "parent_recipient_name": rec.get("parent_recipient_name"),
            "description": str(j.get("description") or "").strip(),
            "parent_piid": parent.get("piid"),
            "subaward_count": int(j.get("subaward_count") or 0),
            "total_obligation": float(j.get("total_obligation") or 0.0),
        }
    except Exception as exc:
        return {"status": f"ERR:{type(exc).__name__}"}


def _probe_dportal_iati(client: httpx.Client, norm_code: str) -> dict[str, Any]:
    for variant in _hyphenate_usaid_code(norm_code):
        try:
            r = client.get(
                "https://d-portal.org/q.json",
                params={"from": "act", "aid_like": f"%{variant}%", "limit": 5},
                timeout=15.0,
            )
            if r.status_code != 200:
                continue
            rows = r.json().get("rows") or []
            if not rows:
                continue
            first = rows[0]
            title = str(first.get("title") or "")
            fataa = "foreign aid transparency and accountability act" in title.lower()
            non_us_reporters = [
                str(x.get("reporting") or "")
                for x in rows
                if str(x.get("reporting_ref") or "") != "US-GOV-1" and x.get("reporting")
            ]
            return {
                "status": "OK",
                "matched_variant": variant,
                "aid": first.get("aid"),
                "slug": first.get("slug"),
                "title": title[:220],
                "fataa_2016_redacted": fataa,
                "non_us_reporters": non_us_reporters,
            }
        except Exception:
            continue
    return {"status": "NO_MATCH"}


def _search_cdp_portal(
    browser: Any,
    *,
    portal: str,
    url: str,
    search_token: str,
    wait_ms: int = 4500,
) -> dict[str, Any]:
    """Visit one public portal URL over an existing warm Browser-Use Cloud CDP browser (zero LLM, zero CAPTCHA bypass)."""
    context = browser.contexts[0] if browser.contexts else browser.new_context()
    page = context.new_page()
    try:
        resp = page.goto(url, wait_until="domcontentloaded", timeout=25_000)
        try:
            page.wait_for_load_state("networkidle", timeout=wait_ms)
        except Exception:
            page.wait_for_timeout(min(wait_ms, 2500))
        html_bytes = page.content().encode("utf-8")
        final_url = page.url
        status_code = resp.status if resp else 0
    except Exception as exc:
        return {
            "portal": portal,
            "url": url,
            "status": "UNSCREENED_ARTIFACT_GAP",
            "gap_reason": f"NAV_ERR:{type(exc).__name__}",
        }
    finally:
        try:
            page.close()
        except Exception:
            pass

    if _has_captcha_gate(html_bytes):
        return {
            "portal": portal,
            "url": final_url,
            "status": "UNSCREENED_ARTIFACT_GAP",
            "gap_reason": "CAPTCHA_BLOCKED",
        }
    if status_code >= 400:
        return {
            "portal": portal,
            "url": final_url,
            "status": "UNSCREENED_ARTIFACT_GAP",
            "gap_reason": f"HTTP_{status_code}",
        }

    sha, path = save_content_addressed(html_bytes, ".html")
    text = _plain_text(html_bytes.decode("utf-8", errors="ignore"))

    # Find occurrences of the award code in rendered text and extract surrounding context
    code_hits: list[str] = []
    for m in re.finditer(re.escape(search_token), text, re.I):
        start = max(0, m.start() - 120)
        end = min(len(text), m.end() + 260)
        snip = text[start:end].strip()
        if snip and snip not in code_hits:
            code_hits.append(snip)
        if len(code_hits) >= 3:
            break

    matched_entity = None
    for snip in code_hits:
        ent = _match_explicit_entity(snip)
        if ent:
            matched_entity = ent
            break

    # Detect explicit "0 results" / "no results" banners on SAM.gov / Oversight.gov / OIG
    low_t = text.lower()
    no_results = any(
        phrase in low_t
        for phrase in (
            "no matches found",
            "0 results",
            "no results found",
            "your search yielded no results",
            "showing 0 of 0",
        )
    )

    return {
        "portal": portal,
        "url": final_url,
        "status": "COMPLETED",
        "http_status": status_code,
        "sha256": sha,
        "local_path": str(path),
        "text_len": len(text),
        "no_results": no_results,
        "code_hit_count": len(code_hits),
        "snippets": code_hits,
        "matched_entity": matched_entity,
    }


def run_redacted_award_explorer(
    *,
    limit: int = 12,
    use_browser_use: bool = True,
    max_cdp_targets: int = 8,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Run httpx-first + surgical zero-LLM Browser-Use Cloud v4 CDP pass over top redacted awards."""
    targets = load_top_still_redacted_targets(limit=limit, parquet_root=parquet_root)
    results: list[dict[str, Any]] = []
    browser_telemetry: dict[str, Any] = {
        "used": False,
        "session_id": None,
        "browser_minutes": 0.0,
        "proxy_used_mb": 0.0,
        "proxy_cost_usd": 0.0,
        "browser_cost_usd": 0.0,
        "llm_cost_usd": 0.0,
    }

    # Pass 1: $0.00 httpx live API probes (USAspending v2 + d-portal IATI)
    with httpx.Client(headers={"User-Agent": "USAID-Public-Audit/1.0"}, follow_redirects=True) as client:
        for t in targets:
            usa_api = _probe_usaspending_v2(client, t["generated_unique_award_id"])
            iati = _probe_dportal_iati(client, t["norm_award_code"])

            api_desc = str(usa_api.get("description") or "")
            resolved_name = _match_explicit_entity(api_desc)
            source_method = "USASPENDING_API_EXPLICIT" if resolved_name else None
            evidence_summary = api_desc[:220] if api_desc else t["bulk_description"][:220]

            if not resolved_name and iati.get("non_us_reporters"):
                resolved_name = str(iati["non_us_reporters"][0]).upper()
                source_method = "IATI_DPORTAL_EXACT"
                evidence_summary = str(iati.get("title") or "")[:220]

            results.append(
                {
                    **t,
                    "usaspending_api": usa_api,
                    "dportal_iati": iati,
                    "cdp_probes": [],
                    "resolved_recipient_name": resolved_name,
                    "source_method": source_method,
                    "evidence_summary": evidence_summary,
                }
            )

    # Pass 2: Single warm zero-LLM Browser-Use Cloud v4 CDP session for still-unresolved contracts/grants
    unresolved = [r for r in results if not r["resolved_recipient_name"]][:max_cdp_targets]
    if use_browser_use and unresolved:
        from playwright.sync_api import sync_playwright

        budget = HarvesterBudgetState(max_browser_minutes=8.0, max_usd=2.00)
        bu_client = BrowserUseBaaSClient(budget=budget)
        with bu_client.open_browser(
            proxy_country_code=None,  # Direct connection ($0 proxy)
            timeout_minutes=5,
            metadata={"job": "redacted_award_explorer", "llm_mode": "zero_llm_cdp"},
        ) as session:
            cdp_url = str(session["cdpUrl"])
            with sync_playwright() as pw:
                browser = pw.chromium.connect_over_cdp(cdp_url, timeout=30_000)
                try:
                    for rec in unresolved:
                        code = rec["norm_award_code"]
                        variants = _hyphenate_usaid_code(code)
                        primary_q = variants[-1] if len(variants) > 1 else code
                        portal_urls = [
                            (
                                "SAM_OPP",
                                f"https://sam.gov/search/?index=opp&page=1&pageSize=10&sort=-modifiedDate&sfm%5Bstatus%5D%5Bis_active%5D=false&q={quote_plus(code)}",
                                code,
                            ),
                            (
                                "OVERSIGHT_GOV",
                                f"https://www.oversight.gov/reports?search_api_fulltext={quote_plus(primary_q)}",
                                primary_q,
                            ),
                            (
                                "USAID_OIG",
                                f"https://oig.usaid.gov/search/node?keys={quote_plus(primary_q)}",
                                primary_q,
                            ),
                        ]
                        for portal_name, p_url, tok in portal_urls:
                            probe = _search_cdp_portal(
                                browser,
                                portal=portal_name,
                                url=p_url,
                                search_token=tok,
                                wait_ms=4500,
                            )
                            rec["cdp_probes"].append(probe)
                            if probe.get("matched_entity") and not rec["resolved_recipient_name"]:
                                rec["resolved_recipient_name"] = probe["matched_entity"]
                                rec["source_method"] = f"{portal_name}_CDP"
                                rec["evidence_summary"] = (probe.get("snippets") or [""])[0][:220]
                                break
                            time.sleep(0.25)
                finally:
                    try:
                        browser.close()
                    except Exception:
                        pass
            browser_telemetry = {"used": True, **dict(session.get("_telemetry") or {})}
        # Capture final post-stop billing telemetry populated in finally:
        browser_telemetry = {"used": True, **dict(session.get("_telemetry") or {})}

    # Persist structured Parquet of all probed leads (both resolved and verified gaps)
    out_pq = parquet_root / "normalized" / "redacted_award_browser_leads.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [
            {
                "generated_unique_award_id": r["generated_unique_award_id"],
                "norm_award_code": r["norm_award_code"],
                "awarding_agency_code": r["awarding_agency_code"],
                "redacted_bucket": r["redacted_bucket"],
                "net_obligated_const_2026": float(r["net_obligated_const_2026"]),
                "resolved_recipient_name": r["resolved_recipient_name"],
                "source_method": r["source_method"],
                "evidence_summary": r["evidence_summary"],
                "fataa_2016_redacted": bool((r.get("dportal_iati") or {}).get("fataa_2016_redacted", False)),
                "iati_country_slug": (r.get("dportal_iati") or {}).get("slug"),
                "cdp_portals_checked": ",".join(p.get("portal", "") for p in r.get("cdp_probes", [])),
                "cdp_hit_count": sum(int(p.get("code_hit_count") or 0) for p in r.get("cdp_probes", [])),
                "cdp_gap_reasons": ",".join(
                    f"{p.get('portal')}:{p.get('gap_reason')}"
                    for p in r.get("cdp_probes", [])
                    if p.get("gap_reason")
                ),
            }
            for r in results
        ]
    )
    pq.write_table(table, out_pq, compression="zstd")

    resolved_rows = [r for r in results if r["resolved_recipient_name"]]
    fataa_rows = [r for r in results if (r.get("dportal_iati") or {}).get("fataa_2016_redacted")]

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "targets_probed": len(results),
        "targets_total_const_2026_usd": round(sum(r["net_obligated_const_2026"] for r in results), 2),
        "resolved_count": len(resolved_rows),
        "resolved_const_2026_usd": round(sum(r["net_obligated_const_2026"] for r in resolved_rows), 2),
        "fataa_2016_statutorily_redacted_count": len(fataa_rows),
        "browser_use_telemetry": browser_telemetry,
        "results": results,
    }

    EXPLORER_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rep_json = EXPLORER_REPORT_DIR / "redacted_award_explorer_report.json"
    rep_md = EXPLORER_REPORT_DIR / "redacted_award_explorer_report.md"
    rep_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Redacted Foreign-Aid Explorer Report (httpx + Zero-LLM Browser-Use Cloud CDP)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Major Redacted Awards Probed:** `{report['targets_probed']}` (`${report['targets_total_const_2026_usd'] / 1e9:.2f}B` in 2026 dollars)",
        f"- **Newly Resolved Recipients:** `{report['resolved_count']}` (`${report['resolved_const_2026_usd'] / 1e9:.2f}B`)",
        f"- **Confirmed FATAA 2016 Statutory Redactions (IATI):** `{report['fataa_2016_statutorily_redacted_count']}`",
        f"- **Browser-Use Cloud Telemetry:** `minutes={browser_telemetry.get('browser_minutes', 0)}`, `browser_cost=${browser_telemetry.get('browser_cost_usd', 0):.4f}`, `proxy_cost=${browser_telemetry.get('proxy_cost_usd', 0):.4f}`, `llm_cost=$0.0000`",
        "",
        "| Award Code | Agency | Country | 2026 USD | Resolved Recipient | Method | Notes / IATI / CDP |",
        "| :--- | :---: | :---: | ---: | :--- | :--- | :--- |",
    ]
    for r in results:
        iati_note = "FATAA-2016 Redacted" if (r.get("dportal_iati") or {}).get("fataa_2016_redacted") else ""
        cdp_notes = ", ".join(
            f"{p['portal']}={p['status']}" + (f"({p['gap_reason']})" if p.get("gap_reason") else f"(hits={p.get('code_hit_count', 0)})")
            for p in r.get("cdp_probes", [])
        )
        note = " | ".join(x for x in [iati_note, cdp_notes, (r.get("evidence_summary") or "")[:90]] if x)
        md_lines.append(
            f"| `{r['norm_award_code']}` | `{r['awarding_agency_code']}` | `{r['pop_country_code'] or '—'}` | "
            f"${r['net_obligated_const_2026'] / 1e6:,.1f}M | {r['resolved_recipient_name'] or 'Still Redacted'} | "
            f"`{r['source_method'] or 'NONE'}` | {note} |"
        )
    rep_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Explore remaining redacted foreign-aid awards via httpx + zero-LLM Browser-Use CDP.")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--max-cdp-targets", type=int, default=8)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    rep = run_redacted_award_explorer(
        limit=args.limit,
        use_browser_use=not args.no_browser,
        max_cdp_targets=args.max_cdp_targets,
    )
    print(
        f"Probed {rep['targets_probed']} major redacted awards (${rep['targets_total_const_2026_usd']/1e9:.2f}B): "
        f"resolved {rep['resolved_count']} (${rep['resolved_const_2026_usd']/1e9:.2f}B), "
        f"FATAA-2016 statutory redactions={rep['fataa_2016_statutorily_redacted_count']}, "
        f"Browser-Use telemetry={rep['browser_use_telemetry']}"
    )


if __name__ == "__main__":
    main()
