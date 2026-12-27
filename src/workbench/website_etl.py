"""Deterministic ETL from post-lock 3-lab blind dossiers into the public website layer.

Scans `data/dossiers/*.md` (strictly EXCLUDING `data/dossiers/local_fenced/` and any
State-SoS / Stage-1C fenced items) plus `data/artifacts/reports/always_on_daemon_state.json`
and materializes a clean, reader-ready feed at:
  `data/artifacts/reports/website_verified_feed.json`

Every record carries:
  - Clean human-readable organization/program name (resolving raw UEIs/award IDs via
    `entity_crosswalk.parquet`, normalized awards, and `redacted_award_unmasking.parquet`)
  - Exact 3-lab blind tally (`3/3`, `2/3`, `1/3`, `0/3`), status (`PROMOTED_DOSSIER`, etc.)
  - Rounded human USD (`$378.0 Million`), verified discrepancy delta (`$304.1 Million`)
  - Concise investigative-journalism summary free of raw `INDEX_100` / `AWARD_MOD_xx` /
    `scrutiny_index` / `sha256` jargon (ready for `translator.py`)
  - Direct drilldown key (`ein` / `uei` / `award_id`) + `USAspending.gov` verification URL
"""

from __future__ import annotations

import json
import math
import re
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from workbench.queries import _clean_org_display, _is_uei_like, format_human_usd

DOSSIERS_DIR = REPO_ROOT / "data" / "dossiers"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
FEED_JSON_PATH = REPORTS_DIR / "website_verified_feed.json"
DAEMON_STATE_PATH = REPORTS_DIR / "always_on_daemon_state.json"
SWEEP_LOG_JSONL = REPORTS_DIR / "always_on_sweep_feed.jsonl"

_AWARD_ID_RE = re.compile(r"\b((?:ASST_NON|CONT_AWD|CONT_IDV)_[A-Za-z0-9_.-]+)\b")
_EIN_RE = re.compile(r"\b(\d{9}|\d{2}-\d{7})\b")
_UEI_RE = re.compile(r"\b([A-Z0-9]{12})\b")

# Comma-shifted CSV fragments & detector status tokens that must never appear as organization names.
_JUNK_ORG_TOKENS: frozenset[str] = frozenset(
    {
        "AID DIRECT",
        "AND CONTRIBUTIONS",
        "EURASIA AND CENTRAL ASIA DIRECT",
        "OVERCLAIM_UNFUNDED_OR_OUTLAYED",
        "OUTLAYED_FUNDS_OVERCLAIM",
        "POST_TERMINATION_POSITIVE_MOD",
        "EXPIRED_PRE_2025",
        "UNKNOWN",
    }
)

_HOUSEHOLD_ORG_PATTERNS: tuple[tuple[str, str, int], ...] = (
    (r"\b(gavi|world bank|unicef|world food|iom|international organization for migration|unops|united nations|who\b|world health)", "UN / Global Clearinghouse", 24),
    (r"\b(ecohealth|vernonburg|internews|national endowment for democracy|international republican institute|national democratic institute|freedom house|consortium for elections|cepps)", "High-Profile News & Policy", 26),
    (r"\b(care\b|cooperative for assistance and relief|save the children|mercy corps|catholic relief|world vision|project hope|mercy-usa|plan international|oxfam|international rescue committee|direct relief)", "Household Charity", 22),
    (r"\b(chemonics|dai global|development alternatives|fhi 360|family health international|abt |research triangle institute|rti |palladium|tetratech|tetra tech|creative associates|john snow|jsi )", "Major Beltway Contractor", 18),
    (r"\b(university|college|tufts|johns hopkins|harvard|stanford|columbia|georgetown|american university|cornell|duke|michigan state|purdue)", "Major University", 21),
    (r"\b(wildlife conservation|world wildlife|nature conservancy|winrock|pact\b|population services|management sciences for health|counterpart|global communities|acdi voca|engenderhealth|education development center|right to play)", "Global Aid Network", 17),
)


def _is_junk_org_label(val: str | None) -> bool:
    if not val:
        return True
    up = " ".join(str(val).upper().split())
    if up in _JUNK_ORG_TOKENS:
        return True
    if up.startswith(("EURASIA AND CENTRAL ASIA DIRECT", "AID DIRECT", "AND CONTRIBUTIONS")):
        return True
    if any(k in up for k in ("OVERCLAIM_", "TERMINATION_POSITIVE", "EXPIRED_PRE_")):
        return True
    return False


def _load_cross_audit_entities(reports_dir: Path) -> tuple[set[str], set[str]]:
    """Collect EINs and UEIs appearing in any non-d02 v2.2 investigative vein for cross-audit intrigue scoring."""
    eins: set[str] = set()
    ueis: set[str] = set()
    specs = (
        ("v22_sub15m_pol_queue.json", "queue"),
        ("v22_fac_repeat_queue.json", "pilot_queue"),
        ("v22_cascade_and_d11_queue.json", "cascade_queue"),
        ("v22_forprofit_esop_queue.json", "queue"),
        ("v22_d01_d04_queue.json", "d01_queue"),
        ("v22_d01_d04_queue.json", "d04_queue"),
        ("v22_d13_debarment_queue.json", "pilot_queue"),
    )
    for fname, key in specs:
        p = reports_dir / fname
        if not p.exists():
            continue
        try:
            rows = json.loads(p.read_text(encoding="utf-8")).get(key) or []
            for r in rows:
                e = str(r.get("ein") or r.get("primary_ein") or "").strip()
                if len(e) == 9 and e.isdigit():
                    eins.add(e)
                for u in ([r.get("uei")] + list(r.get("cluster_ueis") or [])):
                    us = str(u or "").strip().upper()
                    if len(us) == 12:
                        ueis.add(us)
        except Exception:
            continue
    return eins, ueis


def _score_and_curate_phantom_savings(items: list[dict[str, Any]], reports_dir: Path) -> dict[str, Any]:
    """Score Phantom Savings cases by intrigue, novelty, cross-audit overlap & recognition; pick diverse Top 50 + median."""
    ps_items = [x for x in items if x.get("desk") == "phantom-savings"]
    if not ps_items:
        return {}

    cross_eins, cross_ueis = _load_cross_audit_entities(reports_dir)

    for it in ps_items:
        name = str(it.get("display_name") or "")
        name_l = name.lower()
        slug_l = str(it.get("item_id") or "").lower()
        det_l = str(it.get("detector_id") or "").lower()
        title_l = str(it.get("title") or "").lower()
        blob = f"{name_l} {slug_l} {det_l} {title_l}"
        amt = float(it.get("constant_dollars") or 0.0)
        delta = abs(float(it.get("delta_usd") or 0.0))
        is_3of3 = it.get("final_status") == "PROMOTED_DOSSIER" or int(it.get("confirmed_count") or 0) == 3

        score = 0.0
        reasons: list[tuple[int, str]] = []

        # 1. Novel accounting / clerical mechanics (highest novelty!)
        if "decimal" in blob or "vernonburg" in blob or "19aqmm23f1355" in blob or "beyond_ceiling" in blob:
            score += 34.0
            reasons.append((34, "10x-100x Ledger Break"))
        elif it.get("pocket") == "d02_descope" or "descope" in blob or "option_ceiling" in blob:
            score += 27.0
            reasons.append((27, "Unused Credit-Cap Illusion"))
        elif "post_termination_positive" in blob or "expired_pre_2025" in blob:
            score += 25.0
            reasons.append((25, "Zombie / Post-Cut Paradox"))

        # 2. Secrecy / Redacted recipient intrigue
        if "redacted" in name_l or "miscellaneous foreign" in name_l or str(it.get("uei") or "").upper() in ("LN9PU5M2YZN5", "KA5HQCLKUVW1"):
            score += 26.0
            reasons.append((26, "Hidden / Redacted Recipient"))

        # 3. Cross-audit overlap (org also flagged in another investigative desk!)
        ein_s = str(it.get("ein") or "").strip()
        uei_s = str(it.get("uei") or "").strip().upper()
        if (ein_s and ein_s in cross_eins) or (uei_s and uei_s in cross_ueis):
            score += 24.0
            reasons.append((24, "Multi-Audit Overlap"))

        # 4. Public recognition / popularity / institutional salience
        for pat, lbl, pts in _HOUSEHOLD_ORG_PATTERNS:
            if re.search(pat, name_l):
                score += float(pts)
                reasons.append((pts, lbl))
                break

        # 5. Severe overclaim ratio + balanced log-scale materiality (prevents pure dollar dominance)
        if amt > 0 and delta / amt >= 0.85:
            score += 8.0
            if not reasons:
                reasons.append((8, "Near-100% Overstated Cut"))
        if amt >= 100_000:
            score += min(14.0, max(0.0, (math.log10(amt) - 5.0) * 3.5))

        # Penalize unresolved placeholder labels so real named stories surface first
        if name_l.startswith(("usaid grant recipient", "federal aid recipient")) or _is_junk_org_label(name):
            score -= 18.0

        if is_3of3:
            score += 10.0

        reasons.sort(key=lambda r: r[0], reverse=True)
        it["intrigue_score"] = round(score, 2)
        it["notable_reason"] = reasons[0][1] if reasons else ("Verified Spending Gap" if is_3of3 else "Reviewed Claim")
        it["curated_top50"] = False
        it["curated_rank"] = None

    # Build diversity-capped Top 50 (3/3 verified preferred; Pass 1 max 1/org, Pass 2 max 2/org)
    ranked_pool = sorted(
        ps_items,
        key=lambda x: (
            1 if (x.get("final_status") == "PROMOTED_DOSSIER" or int(x.get("confirmed_count") or 0) == 3) else 0,
            float(x.get("intrigue_score") or 0.0),
            float(x.get("constant_dollars") or 0.0),
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    org_counts: dict[str, int] = {}

    for cap in (1, 2):
        for it in ranked_pool:
            if len(selected) >= 50:
                break
            sid = str(it.get("item_id") or "")
            if sid in selected_ids:
                continue
            org_k = str(it.get("display_name") or sid).strip().lower()
            if org_counts.get(org_k, 0) >= cap:
                continue
            org_counts[org_k] = org_counts.get(org_k, 0) + 1
            selected_ids.add(sid)
            selected.append(it)

    for rank_i, it in enumerate(selected, 1):
        it["curated_top50"] = True
        it["curated_rank"] = rank_i

    top_amts = [float(x.get("constant_dollars") or 0.0) for x in selected if float(x.get("constant_dollars") or 0.0) > 0]
    top_deltas = [abs(float(x.get("delta_usd") or 0.0)) for x in selected if abs(float(x.get("delta_usd") or 0.0)) > 0]
    med_amt = float(statistics.median(top_amts)) if top_amts else 0.0
    med_delta = float(statistics.median(top_deltas)) if top_deltas else 0.0
    return {
        "curated_count": len(selected),
        "top50_unique_orgs": len(org_counts),
        "top50_median_usd": round(med_amt, 2),
        "top50_median_label": format_human_usd(med_amt) if med_amt >= 1000 else "",
        "top50_median_delta_usd": round(med_delta, 2),
        "top50_median_delta_label": format_human_usd(med_delta) if med_delta >= 1000 else "",
    }

DESK_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "slug": "phantom-savings",
        "icon": "✂️",
        "title": "Phantom Savings & Ledger Math",
        "hook": "Where reported 2025 cuts counted cash already paid out, or unused credit limits never funded.",
        "what_we_checked": (
            "We matched 2025 termination claims line by line against Treasury outlays, multi-year ceilings, "
            "and modification histories to separate real unspent balances from unfunded caps."
        ),
        "watchlist_key": "d02_termination_ledger_mismatch",
        "watchlist_label": "Open Canceled Contracts Ledger",
        "pockets": ("d02_descope", "d02_outlay", "d02_other"),
    },
    {
        "slug": "insiders-boards",
        "icon": "🏛️",
        "title": "Insiders, Boards & Shared Roofs",
        "hook": "Smaller aid groups, charities sharing an office with for-profit firms, and overlapping boards.",
        "what_we_checked": (
            "We cross-checked charity tax returns, physical street addresses, lobbying disclosures, and board "
            "rosters to flag shared-office charity/for-profit hubs and overlapping officer networks."
        ),
        "watchlist_key": "d10_co_located_hybrids_and_vendor_self_dealing",
        "watchlist_label": "Open Shared-Office Watchlist",
        "pockets": ("sub15m_pol", "d10_hybrid", "m3_mature"),
    },
    {
        "slug": "middlemen-hidden",
        "icon": "🌍",
        "title": "Middlemen & Hidden Recipients",
        "hook": "How aid hops through World Bank accounts, UN agencies, and Beltway primes into contested zones.",
        "what_we_checked": (
            "We traced prime grants into sub-award filings, international aid ledgers, and public cross-records "
            "to track pass-through layers and identify recipients hidden behind redacted labels."
        ),
        "watchlist_key": "WORLD_BANK_BUCKETS",
        "watchlist_label": "Open World Bank & Hidden Aid Tables",
        "pockets": ("v22_cascade", "v22_d11"),
    },
    {
        "slug": "audit-warnings",
        "icon": "📋",
        "title": "Ignored Audit Warnings & Overhead",
        "hook": "Groups winning new awards after repeat CPA warnings, hugging the $750K audit line, or spiking HQ overhead.",
        "what_we_checked": (
            "We linked federal Single Audit findings and corrective action plans against post-warning grant awards, "
            "$750K audit-threshold patterns, and multi-year charity overhead ratios."
        ),
        "watchlist_key": "d04_capacity_and_notch_bunching",
        "watchlist_label": "Open Missing Audits & Overhead Watchlist",
        "pockets": ("fac_repeat", "d01_overhead", "d04_notch", "d05_clone"),
    },
    {
        "slug": "private-contractors",
        "icon": "🏢",
        "title": "Private Contractors & Stock Plans",
        "hook": "Billion-dollar for-profit aid contractors tracked via Labor Department employee retirement filings.",
        "what_we_checked": (
            "Because private contractors do not file public Form 990 charity returns, we paired federal contract "
            "outlays with Department of Labor Form 5500 employee-stock and benefit-plan disclosures."
        ),
        "watchlist_key": "TOP_RECIPIENTS",
        "watchlist_label": "Open Top Contractors & Recipients",
        "pockets": ("forprofit_esop",),
    },
    {
        "slug": "bans-exclusions",
        "icon": "🚫",
        "title": "Bans, Suspensions & Watchdog Flags",
        "hook": "Checking federal debarment lists, health exclusions, and World Bank bans against aid recipients.",
        "what_we_checked": (
            "We joined 248,900+ public SAM.gov, HHS-OIG, World Bank, and Treasury sanction records by exact entity ID "
            "against prime awards and sub-awards, separating lawful closeouts from active exposure."
        ),
        "watchlist_key": "BLIND_VERIFIED",
        "watchlist_label": "Open Full Blind Audit Feed",
        "pockets": ("v22_d13", "blind_audit"),
    },
)

_POCKET_TO_DESK: dict[str, str] = {
    pocket: desk["slug"]
    for desk in DESK_CATALOG
    for pocket in desk["pockets"]
}


def enrich_feed_with_desks(data: dict[str, Any], *, reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Ensure every feed item carries its 6-Desk slug and attach the live `desks` directory summary."""
    items = data.get("items") or []
    for it in items:
        if not it.get("desk"):
            pocket = str(it.get("pocket") or "")
            if not pocket:
                pocket, _ = _classify_pocket(
                    str(it.get("detector_id") or ""),
                    str(it.get("item_id") or ""),
                    str(it.get("title") or ""),
                )
            it["desk"] = _POCKET_TO_DESK.get(pocket, "bans-exclusions")

    queued_by_desk = _count_queued_by_desk(reports_dir)
    ps_curated_stats = _score_and_curate_phantom_savings(items, reports_dir)
    desks_summary: list[dict[str, Any]] = []
    for spec in DESK_CATALOG:
        slug = spec["slug"]
        d_items = [x for x in items if x.get("desk") == slug]
        d_prom = [
            x
            for x in d_items
            if x.get("final_status") == "PROMOTED_DOSSIER" or int(x.get("confirmed_count") or 0) == 3
        ]
        d_usd = sum(float(x.get("constant_dollars") or 0.0) for x in d_items)
        entry: dict[str, Any] = {
            "slug": slug,
            "icon": spec["icon"],
            "title": spec["title"],
            "hook": spec["hook"],
            "what_we_checked": spec["what_we_checked"],
            "watchlist_key": spec["watchlist_key"],
            "watchlist_label": spec["watchlist_label"],
            "verified_3of3_count": len(d_prom),
            "total_count": len(d_items),
            "queued_count": int(queued_by_desk.get(slug, 0)),
            "total_exposure_usd": round(d_usd, 2),
            "exposure_label": format_human_usd(d_usd) if d_usd >= 1000 else "",
            "top_headline": d_items[0]["title"] if d_items else "",
        }
        if slug == "phantom-savings" and ps_curated_stats:
            entry.update(ps_curated_stats)
            top1 = next((x for x in d_items if x.get("curated_rank") == 1), None)
            if top1:
                entry["top_headline"] = top1["title"]
        desks_summary.append(entry)
    data["desks"] = desks_summary
    return data


def _count_queued_by_desk(reports_dir: Path) -> dict[str, int]:
    """Count materialized candidate rows per desk across v2.2 queue JSON reports."""
    counts: dict[str, int] = {d["slug"]: 0 for d in DESK_CATALOG}
    spec_files: list[tuple[str, str, str]] = [
        ("v22_sub15m_pol_queue.json", "queue", "insiders-boards"),
        ("v22_fac_repeat_queue.json", "pilot_queue", "audit-warnings"),
        ("v22_cascade_and_d11_queue.json", "cascade_queue", "middlemen-hidden"),
        ("v22_cascade_and_d11_queue.json", "d11_queue", "middlemen-hidden"),
        ("v22_forprofit_esop_queue.json", "queue", "private-contractors"),
        ("v22_d01_d04_queue.json", "d01_queue", "audit-warnings"),
        ("v22_d01_d04_queue.json", "d04_queue", "audit-warnings"),
        ("v22_d13_debarment_queue.json", "pilot_queue", "bans-exclusions"),
    ]
    cache: dict[str, dict[str, Any]] = {}
    for fname, key, slug in spec_files:
        p = reports_dir / fname
        if not p.exists():
            continue
        if fname not in cache:
            try:
                cache[fname] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                cache[fname] = {}
        rows = cache[fname].get(key) or []
        counts[slug] = counts.get(slug, 0) + len(rows)
    return counts


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _classify_pocket(detector_id: str, slug: str, title: str) -> tuple[str, str]:
    """Return (pocket_key, short_tag) for a blind dossier."""
    blob = f"{detector_id} {slug} {title}".lower()
    if "d13" in blob or "debarment" in blob or "exclusion overlap" in blob:
        return ("v22_d13", "Bans & Exclusions")
    if "v22_cascade" in blob or "subaward_localization" in blob:
        return ("v22_cascade", "Pass-Through Chain")
    if "v22_d11" in blob or "multilateral_pio" in blob:
        return ("v22_d11", "Multilateral Pass-Through")
    if "fac_repeat" in blob or "d12_" in blob or "repeat single audit" in blob:
        return ("fac_repeat", "Repeat Audit Warnings")
    if "sub15m_pol" in blob or "sub-$15m" in blob:
        return ("sub15m_pol", "Small-NGO Governance")
    if "descope" in blob or "option_ceiling" in blob:
        return ("d02_descope", "Unspent Cap")
    if "outlay" in blob:
        return ("d02_outlay", "Already Spent")
    if "d02" in blob or "decimal" in blob:
        return ("d02_other", "Overstated Cut")
    if "m3" in blob or "triangle" in blob or "dual_pay" in blob:
        return ("m3_mature", "Dual-Pay Triangle")
    if "twin_shell" in blob or "farnsworth" in blob or "edgemoor" in blob or "prospect" in blob or "d10" in blob:
        return ("d10_hybrid", "Shared HQ")
    if "forprofit" in blob or "esop" in blob or "erisa" in blob:
        return ("forprofit_esop", "Contractor ESOP")
    if "d04" in blob or "notch" in blob or "single-audit threshold" in blob:
        return ("d04_notch", "Audit Threshold")
    if "d01" in blob or "overhead" in blob or "field-spend" in blob:
        return ("d01_overhead", "Overhead Spike")
    if "d05" in blob or "clone" in blob:
        return ("d05_clone", "Copied Return")
    return ("blind_audit", "Blind Audit")


def _build_reader_summary(
    *,
    org_name: str,
    pocket: str,
    award_id: str | None,
    anchor_usd: float,
    delta_usd: float,
    conf_cnt: int,
    final_status: str,
    agency_lbl: str,
    topic: str,
) -> tuple[str, str]:
    """Return (investigative_headline, investigative_summary) free of raw INDEX_100/GAGAS boilerplate."""
    anc_s = format_human_usd(anchor_usd) if anchor_usd > 0 else "federal funds"
    del_s = format_human_usd(abs(delta_usd)) if abs(delta_usd) >= 1000 else ""
    for_txt = f" for {topic}" if topic else ""

    if pocket == "d02_descope":
        headline = (
            f"{org_name}: {del_s or anc_s} in Claimed Savings Came From Trimming an Unused Spending Cap"
            if conf_cnt == 3
            else f"{org_name}: {anc_s} Contract Ceiling Cut Reviewed Blind"
        )
        summary = (
            f"All three blind review panels confirmed that cancellation savings reported on {agency_lbl} contract "
            f"{award_id or 'records'} ({org_name}{for_txt}) largely came from lowering an unfunded maximum spending cap "
            f"rather than canceling already-funded obligations"
            + (f", leaving an unsupported gap of {del_s} against a {anc_s} baseline." if del_s else ".")
        )
        return headline, summary

    if pocket in ("d02_outlay", "d02_other"):
        if conf_cnt == 3:
            headline = f"{org_name}: {del_s or anc_s} in Reported Savings Exceeded Unspent Funds on Federal Books"
            summary = (
                f"All three blind review panels verified a ledger gap on {agency_lbl} award "
                f"{award_id or 'records'} to {org_name}{for_txt}: reported cancellation savings exceeded "
                f"verifiable unspent obligations by {del_s or anc_s} against a {anc_s} award baseline."
            )
        else:
            headline = f"{org_name}: {anc_s} Termination Savings Check ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Blind cross-check of {agency_lbl} award {award_id or 'records'} ({org_name}{for_txt}, {anc_s} baseline) "
                f"finished with {conf_cnt}/3 panels confirming a discrepancy ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "m3_mature":
        if conf_cnt == 3:
            headline = f"{org_name}: Shared-Officer Charity Grant Pair Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels confirmed governance and reporting discrepancies between paired nonprofits "
                f"({org_name}) sharing officers across IRS Form 990 filings ({anc_s} annual scale)."
            )
        else:
            headline = f"{org_name}: Shared-Officer Grant Pair Held Out of Escalation ({conf_cnt}/3)"
            summary = (
                f"Stripped of names and dollar size, our three blind panels reviewed the shared-officer grant pair "
                f"({org_name}, {anc_s} scale) and held it out of unanimous escalation ({conf_cnt}/3; {final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "d10_hybrid":
        if conf_cnt == 3:
            headline = f"{org_name}: Shared-Address Charity & For-Profit Links Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels verified cross-boundary reporting and payment gaps between co-located "
                f"tax-exempt charity and for-profit entities ({org_name}, {anc_s} combined scale)."
            )
        else:
            headline = f"{org_name}: Co-Located Nonprofit & For-Profit Review ({conf_cnt}/3)"
            summary = (
                f"Blind cross-check of co-located charity and for-profit filings ({org_name}, {anc_s} scale) "
                f"concluded with {conf_cnt}/3 panels confirming a discrepancy ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "v22_d13":
        if conf_cnt == 3:
            headline = f"{org_name}: Debarment & Federal Award Timeline Flag Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels verified debarment-ring timing, pre-ban disbursement exposure, "
                f"or exclusion compliance issues for {org_name} ({anc_s} cumulative exposure)."
            )
        else:
            headline = f"{org_name}: Federal Debarment & Award Timing Check ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Stripped of names and dollar size, our three blind panels checked federal award and sub-award "
                f"dates against official debarment records for {org_name} ({anc_s} exposure), concluding at "
                f"{conf_cnt}/3 ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "v22_cascade":
        if conf_cnt == 3:
            headline = f"{org_name}: Sub-Award Pass-Through & Reporting Gap Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels verified sub-award concentration, geographic pass-through, or "
                f"federal sub-award reporting discrepancies for {org_name} ({anc_s} scale)."
            )
        else:
            headline = f"{org_name}: Sub-Award Pass-Through & Localization Review ({conf_cnt}/3)"
            summary = (
                f"Stripped of names and dollar size, our three blind panels audited sub-award chains and "
                f"IRS 990 grant filings for {org_name} ({anc_s} scale), concluding at {conf_cnt}/3 "
                f"({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "v22_d11":
        if conf_cnt == 3:
            headline = f"{org_name}: Multilateral Pass-Through & Opacity Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels verified multi-hop agency pass-through, unattributed outflows, "
                f"or unlinked parked cash balances for {org_name} ({anc_s} scale)."
            )
        else:
            headline = f"{org_name}: Multilateral Transparency & Pass-Through Review ({conf_cnt}/3)"
            summary = (
                f"Stripped of agency names and raw scale, our three blind panels audited international aid "
                f"ledger flows for {org_name} ({anc_s} scale), concluding at {conf_cnt}/3 "
                f"({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "fac_repeat":
        if conf_cnt == 3:
            headline = f"{org_name}: Continued Federal Awards After Repeated Independent CPA Warnings ({anc_s}/yr)"
            summary = (
                f"All three blind review panels verified repeated Single Audit control findings alongside "
                f"continued federal grant funding for {org_name} ({anc_s} average annual scale)."
            )
        else:
            headline = f"{org_name}: Repeat Single Audit vs. Funding Review ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Stripped of entity names and raw dollar size, our three blind panels audited multi-year "
                f"Single Audit records and post-warning awards for {org_name} ({anc_s} annual scale), "
                f"concluding at {conf_cnt}/3 ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "sub15m_pol":
        if conf_cnt == 3:
            headline = f"{org_name}: Sub-$15M Nonprofit Audit & Governance Discrepancy Confirmed Blind ({anc_s})"
            summary = (
                f"All three blind review panels verified accounting, Single Audit, or insider-transaction "
                f"discrepancies at {org_name} ({anc_s} annual scale) strictly from anonymized public filings."
            )
        else:
            headline = f"{org_name}: Sub-$15M Governance & Audit Review ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Stripped of names, party ties, and dollar scale, our three blind panels audited public "
                f"tax, Single Audit, and award filings for {org_name} ({anc_s} scale), concluding at "
                f"{conf_cnt}/3 ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "forprofit_esop":
        headline = f"{org_name}: Private Contractor Retirement Stock & Contract Audit ({anc_s})"
        summary = (
            f"Cross-check of federal contract records and Department of Labor Form 5500 employee retirement stock filings "
            f"for {org_name} ({anc_s} exposure) concluded at {conf_cnt}/3 ({final_status.replace('_', ' ').lower()})."
        )
        return headline, summary

    if pocket == "d04_notch":
        if conf_cnt == 3:
            headline = f"{org_name}: Missing Single Audit or $750K Audit-Cliff Pattern Confirmed Blind"
            summary = (
                f"All three blind review panels verified a federal Single Audit gap, multi-year $750K threshold "
                f"bunching, or rapid capacity shock at {org_name} strictly from anonymized public filings."
            )
        else:
            headline = f"{org_name}: Single-Audit Threshold & Capacity Review ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Stripped of names, our three blind panels checked federal grant vs. contract status and annual "
                f"Single Audit thresholds for {org_name}, concluding at {conf_cnt}/3 ({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    if pocket == "d01_overhead":
        if conf_cnt == 3:
            headline = f"{org_name}: Rising Headquarters Overhead vs. Field Spend Confirmed Blind ({anc_s}/yr)"
            summary = (
                f"All three blind review panels verified a sustained post-2019 rise in headquarters overhead or "
                f"outside consulting fees relative to direct fieldwork at {org_name} ({anc_s} annual scale)."
            )
        else:
            headline = f"{org_name}: Overhead vs. Field-Spend Trajectory Review ({conf_cnt}/3 Blind Panel)"
            summary = (
                f"Stripped of names and dollar size, our three blind panels audited multi-year Form 990 overhead "
                f"ratios and foreign fieldwork filings for {org_name} ({anc_s} scale), concluding at {conf_cnt}/3 "
                f"({final_status.replace('_', ' ').lower()})."
            )
        return headline, summary

    headline = f"{org_name}: Blind 3-Lab Public-Record Audit ({anc_s})"
    summary = (
        f"Three independent blind review panels audited public federal and tax records for {org_name} "
        f"({anc_s} baseline), concluding with {conf_cnt}/3 confirming a discrepancy ({final_status.replace('_', ' ').lower()})."
    )
    return headline, summary


def _parse_blind_dossier_md(path: Path) -> dict[str, Any] | None:
    """Parse structured header & median rehydrated delta from a post-lock blind dossier Markdown file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception:
        return None
    # Strictly skip anything marked LOCAL_ONLY (state_registries SoS / Stage 1C fenced)
    if "LOCAL_ONLY" in raw[:1200] or "state_registries" in raw[:1200]:
        return None

    lines = raw.splitlines()
    title_raw = lines[0].lstrip("# ").strip() if lines else path.stem
    m_pid = re.search(r"\*\*Packet ID:\*\*\s*`([^`]+)`", raw)
    m_det = re.search(r"\*\*Detector:\*\*\s*`([^`]+)`", raw)
    m_anc = re.search(r"\*\*Index Anchor[^:]*:\*\*\s*`\$([0-9,.\-]+)`", raw)
    if not m_anc:
        m_anc = re.search(r"\*\*Constant 2026 USD Exposure:\*\*\s*`\$([0-9,.\-]+)`", raw)
    m_tally = re.search(r"\*\*(?:Final\s+)?Tally:\*\*\s*`?(\d)/3`?", raw[:1200])
    if not m_tally:
        m_tally = re.search(r"\b(\d)/3\b", raw[:1000])
    m_stat = re.search(r"\*\*(?:Final\s+(?:EQCR\s+)?)?Status:\*\*\s*`([^`]+)`", raw[:1400])
    if not m_stat:
        m_stat = re.search(r"\*\*(?:3-Lab\s+)?Routing\s+Outcome:\*\*\s*`([^`]+)`", raw[:1400])
    if not m_anc:
        m_anc = re.search(r"\$([0-9]{1,3}(?:,[0-9]{3})+(?:\.\d{2})?)", raw[:1200])

    # Extract unmasked USD deltas reported by labs in Round 1/2 headers
    deltas = [
        float(m.group(1).replace(",", ""))
        for m in re.finditer(r"/\s*\$(-?[0-9,]+\.\d{2})`", raw)
    ]
    delta_usd = max(deltas, key=lambda x: abs(x)) if deltas else 0.0

    packet_id = m_pid.group(1) if m_pid else path.stem
    detector_id = m_det.group(1) if m_det else "blind_sweep"
    anchor_usd = float(m_anc.group(1).replace(",", "")) if m_anc else 0.0
    conf_cnt = int(m_tally.group(1)) if m_tally else 0
    final_status = m_stat.group(1) if m_stat else ("PROMOTED_DOSSIER" if conf_cnt == 3 else "CROSS_EXAM")
    if final_status == "PROMOTED_DOSSIER" and conf_cnt == 0:
        conf_cnt = 3

    m_awd = _AWARD_ID_RE.search(title_raw) or _AWARD_ID_RE.search(raw[:1600])
    award_id = m_awd.group(1) if m_awd else None

    eins = [re.sub(r"[^0-9]", "", m.group(1)) for m in _EIN_RE.finditer(title_raw)]
    ein = eins[0] if eins else None

    # Extract candidate org name from parenthetical in title, e.g. "(FEDERAL RESOURCES CORPORATION)"
    org_hint = ""
    m_paren = re.search(r"\(([^()]{3,80})\)\s*$", title_raw)
    if m_paren:
        cand = m_paren.group(1).strip()
        if not re.fullmatch(r"\d{9}", cand):
            org_hint = cand
    if not org_hint and "->" in title_raw:
        # M3 triangle title: `Grantor` (EIN1) -> `Grantee` (EIN2)
        parts_bt = re.findall(r"`([^`]+)`", title_raw)
        clean_parts = [p for p in parts_bt if p.lower() not in ("m3", "d02", "d10a") and not p.startswith(("ASST_", "CONT_"))]
        if len(clean_parts) >= 2:
            org_hint = f"{_clean_org_display(clean_parts[0])} -> {_clean_org_display(clean_parts[1])}"
    if not org_hint:
        # Clean title fallback
        cleaned = re.sub(r"^v\d+\.\d+[a-z]?\s+`?[^:`]+`?\s*:\s*", "", title_raw, flags=re.I)
        cleaned = cleaned.replace("`", "").strip()
        org_hint = cleaned[:80]

    uei_hint = org_hint if _is_uei_like(org_hint) else None
    if not uei_hint:
        m_u = _UEI_RE.search(raw[:2200])
        if m_u and _is_uei_like(m_u.group(1)):
            uei_hint = m_u.group(1)

    mtime_iso = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat()
    return {
        "slug": path.stem,
        "packet_id": packet_id,
        "detector_id": detector_id,
        "title_raw": title_raw,
        "org_hint": org_hint,
        "award_id": award_id,
        "ein": ein,
        "uei": uei_hint,
        "anchor_usd": anchor_usd,
        "delta_usd": delta_usd,
        "confirmed_count": conf_cnt,
        "final_status": final_status,
        "updated_at": mtime_iso,
    }


def run_website_etl(
    *,
    dossiers_dir: Path = DOSSIERS_DIR,
    parquet_root: Path = PARQUET_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Scan all public post-lock blind dossiers, enrich names/awards from DuckDB, and write website JSON feed."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    parsed: list[dict[str, Any]] = []
    if dossiers_dir.exists():
        # Strictly top-level `data/dossiers/*.md` ONLY — NEVER descend into `local_fenced/`!
        for md in sorted(dossiers_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            item = _parse_blind_dossier_md(md)
            if item is not None:
                parsed.append(item)

    # Batch-resolve award_ids, UEIs, and EINs against normalized awards + entity_crosswalk + unmasking
    awd_ids = sorted({p["award_id"] for p in parsed if p.get("award_id")})
    ueis = sorted({p["uei"].upper() for p in parsed if p.get("uei")})
    eins = sorted({p["ein"] for p in parsed if p.get("ein")})

    awd_info: dict[str, tuple[str | None, str | None, str | None, str | None]] = {}
    cw_by_uei: dict[str, tuple[str, str | None]] = {}
    cw_by_ein: dict[str, str] = {}
    norm_dir = parquet_root / "normalized"

    if parsed and norm_dir.exists():
        try:
            with memory_duckdb() as conn:
                if awd_ids and (norm_dir / "awards_standalone.parquet").exists():
                    ph = ",".join(["?"] * len(awd_ids))
                    parts = []
                    for fn in ("awards_standalone.parquet", "awards_child_orders.parquet", "awards_idv_parents.parquet"):
                        pa = norm_dir / fn
                        if pa.exists():
                            parts.append(
                                f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_agency_code, award_description FROM read_parquet('{_esc(pa)}')"
                            )
                    if parts:
                        sql = f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_agency_code, award_description FROM ({' UNION ALL '.join(parts)}) WHERE generated_unique_award_id IN ({ph})"
                        for aid, ruei, rnm, agc, desc in conn.execute(sql, awd_ids).fetchall():
                            awd_info[str(aid)] = (
                                str(ruei).upper() if ruei else None,
                                str(rnm) if rnm else None,
                                str(agc) if agc else None,
                                str(desc) if desc else None,
                            )
                            if ruei:
                                ueis.append(str(ruei).upper())

                unm_p = norm_dir / "redacted_award_unmasking.parquet"
                if awd_ids and unm_p.exists():
                    ph = ",".join(["?"] * len(awd_ids))
                    for aid, rnm, ruei in conn.execute(
                        f"SELECT generated_unique_award_id, resolved_recipient_name, resolved_uei FROM read_parquet('{_esc(unm_p)}') WHERE generated_unique_award_id IN ({ph}) AND resolved_recipient_name IS NOT NULL",
                        awd_ids,
                    ).fetchall():
                        prev = awd_info.get(str(aid), (None, None, None, None))
                        if not prev[1] or _is_uei_like(prev[1]) or "MISCELLANEOUS" in str(prev[1]).upper():
                            awd_info[str(aid)] = (str(ruei).upper() if ruei else prev[0], str(rnm), prev[2], prev[3])

                cw_p = norm_dir / "entity_crosswalk.parquet"
                if cw_p.exists():
                    uniq_u = sorted(set(ueis))
                    if uniq_u:
                        ph = ",".join(["?"] * len(uniq_u))
                        for u, nm, e in conn.execute(
                            f"SELECT upper(uei), MAX(canonical_name_norm), MAX(ein) FROM read_parquet('{_esc(cw_p)}') WHERE upper(uei) IN ({ph}) GROUP BY 1",
                            uniq_u,
                        ).fetchall():
                            if nm and not _is_uei_like(nm):
                                cw_by_uei[str(u)] = (str(nm), str(e) if e else None)
                    if eins:
                        ph = ",".join(["?"] * len(eins))
                        for e, nm in conn.execute(
                            f"SELECT ein, MAX(canonical_name_norm) FROM read_parquet('{_esc(cw_p)}') WHERE ein IN ({ph}) GROUP BY 1",
                            eins,
                        ).fetchall():
                            if nm:
                                cw_by_ein[str(e)] = str(nm)
        except Exception:
            pass

    ag_map = {"072": "USAID", "019": "U.S. State Dept.", "077": "U.S. Development Finance Corp."}
    items: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    for p in parsed:
        if p["slug"] in seen_slugs:
            continue
        seen_slugs.add(p["slug"])
        aid = p["award_id"]
        uei = p["uei"]
        ein = p["ein"]
        agc = None
        topic = ""
        resolved_name = ""

        if aid and aid in awd_info:
            a_uei, a_nm, a_agc, a_desc = awd_info[aid]
            if a_uei and not uei:
                uei = a_uei
            if a_agc:
                agc = a_agc
            if a_nm and not _is_uei_like(a_nm) and not re.match(r"^\d{3,4}\s+", a_nm) and not _is_junk_org_label(a_nm):
                resolved_name = a_nm
            if a_desc:
                cleaned_desc = re.sub(r"\s+", " ", a_desc).strip(' "')
                if 10 <= len(cleaned_desc) <= 72 and "COOPERATIVE AGREEMENT" not in cleaned_desc.upper():
                    topic = cleaned_desc.lower() if cleaned_desc == cleaned_desc.upper() else cleaned_desc

        if uei and uei.upper() in cw_by_uei:
            cw_nm, cw_ein = cw_by_uei[uei.upper()]
            if (not resolved_name or _is_uei_like(resolved_name) or _is_junk_org_label(resolved_name)) and not _is_junk_org_label(cw_nm):
                resolved_name = cw_nm
            if cw_ein and not ein:
                ein = cw_ein

        if ein and ein in cw_by_ein and (not resolved_name or _is_junk_org_label(resolved_name)) and "->" not in p["org_hint"]:
            resolved_name = cw_by_ein[ein]

        raw_hint = str(p["org_hint"] or "")
        org_hint_clean = "" if (re.match(r"^\d{3,4}\s+", raw_hint) or _is_junk_org_label(raw_hint)) else raw_hint
        if uei and uei.upper() in ("LN9PU5M2YZN5", "KA5HQCLKUVW1") and (not resolved_name or "MISCELLANEOUS" in resolved_name.upper()):
            org_disp = "Redacted Foreign Aid Recipient"
        elif resolved_name:
            org_disp = _clean_org_display(resolved_name)
        elif org_hint_clean and not _is_uei_like(org_hint_clean):
            org_disp = _clean_org_display(org_hint_clean)
        else:
            org_disp = f"USAID Grant Recipient ({aid})" if aid else f"Federal Aid Recipient ({raw_hint})"
        pocket, short_tag = _classify_pocket(p["detector_id"], p["slug"], p["title_raw"])
        agency_lbl = ag_map.get(str(agc or ""), "U.S. State Dept." if str(aid or "").endswith("_1900") else "USAID" if str(aid or "").endswith("_072") else "federal")

        headline, summary = _build_reader_summary(
            org_name=org_disp,
            pocket=pocket,
            award_id=aid,
            anchor_usd=p["anchor_usd"],
            delta_usd=p["delta_usd"],
            conf_cnt=p["confirmed_count"],
            final_status=p["final_status"],
            agency_lbl=agency_lbl,
            topic=topic,
        )
        amt_lbl = format_human_usd(p["anchor_usd"]) if p["anchor_usd"] > 0 else ""
        delta_lbl = format_human_usd(abs(p["delta_usd"])) if abs(p["delta_usd"]) >= 1000 else ""
        outcome_badge = (
            "Verified 3/3 Blind"
            if p["final_status"] == "PROMOTED_DOSSIER" or p["confirmed_count"] == 3
            else "Follow-Up Needed"
            if p["final_status"] == "CROSS_EXAM"
            else "Held Out (Insufficient Public Proof)"
            if p["final_status"] == "CLOSED_GAP"
            else "Reviewed & Cleared"
        )
        usasp_url = f"https://www.usaspending.gov/award/{aid}" if aid and re.match(r"^(ASST_NON_|CONT_AWD_|CONT_IDV_)", aid) else None

        items.append(
            {
                "kind": "blind_dossier",
                "item_id": p["slug"],
                "packet_id": p["packet_id"],
                "detector_id": p["detector_id"],
                "pocket": pocket,
                "desk": _POCKET_TO_DESK.get(pocket, "bans-exclusions"),
                "display_name": org_disp,
                "title": headline,
                "select_label": f"{org_disp} ({amt_lbl}) • {outcome_badge}" if amt_lbl else f"{org_disp} • {outcome_badge}",
                "short_tag": short_tag,
                "outcome_badge": outcome_badge,
                "confirmed_count": p["confirmed_count"],
                "final_status": p["final_status"],
                "constant_dollars": float(p["anchor_usd"]),
                "delta_usd": float(p["delta_usd"]),
                "amount_label": amt_lbl,
                "delta_label": delta_lbl,
                "plain_summary": summary,
                "tldr": summary,
                "ein": ein,
                "uei": uei,
                "explore_ein": ein,
                "award_identifier": aid or p["packet_id"],
                "usaspending_url": usasp_url,
                "updated_at": p["updated_at"],
            }
        )

    # Sort newest-promoted 3/3 first, then by dollar anchor
    items.sort(
        key=lambda x: (
            0 if x["final_status"] == "PROMOTED_DOSSIER" else 1,
            x["updated_at"],
            x["constant_dollars"],
        ),
        reverse=False,
    )
    # Keep 3/3 promoted first, newest-first within each group
    promoted = sorted(
        [x for x in items if x["final_status"] == "PROMOTED_DOSSIER"],
        key=lambda x: (x["updated_at"], x["constant_dollars"]),
        reverse=True,
    )
    others = sorted(
        [x for x in items if x["final_status"] != "PROMOTED_DOSSIER"],
        key=lambda x: (x["updated_at"], x["constant_dollars"]),
        reverse=True,
    )
    ordered = promoted + others

    daemon_state: dict[str, Any] = {"running": False, "status": "IDLE"}
    state_p = reports_dir / "always_on_daemon_state.json"
    if state_p.exists():
        try:
            daemon_state = json.loads(state_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    payload = enrich_feed_with_desks(
        {
            "updated_at": datetime.now(UTC).isoformat(),
            "total_public_blind_dossiers": len(ordered),
            "promoted_3of3_count": len(promoted),
            "daemon": daemon_state,
            "items": ordered,
        },
        reports_dir=reports_dir,
    )
    feed_p = reports_dir / "website_verified_feed.json"
    tmp_p = reports_dir / ".website_verified_feed.json.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_p.replace(feed_p)
    return payload


if __name__ == "__main__":
    out = run_website_etl()
    print(
        json.dumps(
            {
                "updated_at": out["updated_at"],
                "total_public_blind_dossiers": out["total_public_blind_dossiers"],
                "promoted_3of3_count": out["promoted_3of3_count"],
                "feed_path": str(FEED_JSON_PATH),
            },
            indent=2,
        )
    )
