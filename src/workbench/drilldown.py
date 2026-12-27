"""Investigative-Journalism Drilldown Engine for the USAID Public Audit Workbench.

Powers `GET /api/drilldown?kind=<org|year|zone|wb_bucket|person|kpi>&id=<value>` so any
data point on the page opens a newspaper-style investigative brief grounded in live Parquet
ledgers (Nominal Obligated, Actual Disbursed Outlays via File C, 2026 CPI-Adjusted USD,
top countries, top individual awards with USAspending.gov verification links, IRS 990
overhead/overseas ratios, and loopback-gated leadership / Senate LDA / corroborated FEC
individual giving).
"""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb
from workbench.queries import (
    _clean_org_display,
    _format_fec_highlight,
    format_human_usd,
    get_crisis_zone_aid,
    get_org_people_cross_section,
    get_person_payment_aggregate,
    get_world_bank_buckets,
)

_AGENCY_NAMES = {
    "072": "USAID (072)",
    "019": "State Dept. (019)",
    "077": "DFC / OPIC (077)",
}

_ISO3_NAMES = {
    "AFG": "Afghanistan", "AGO": "Angola", "ARG": "Argentina", "BFA": "Burkina Faso",
    "BGD": "Bangladesh", "BLR": "Belarus", "CHE": "Switzerland (Global HQ)", "CHN": "China",
    "COD": "DR Congo", "COL": "Colombia", "CUB": "Cuba", "EGY": "Egypt", "ETH": "Ethiopia",
    "GHA": "Ghana", "GTM": "Guatemala", "HND": "Honduras", "HTI": "Haiti", "IDN": "Indonesia",
    "IND": "India", "IRQ": "Iraq", "JOR": "Jordan", "KEN": "Kenya", "LBN": "Lebanon",
    "LBR": "Liberia", "LKA": "Sri Lanka", "MLI": "Mali", "MMR": "Myanmar", "MOZ": "Mozambique",
    "MWI": "Malawi", "NER": "Niger", "NGA": "Nigeria", "NIC": "Nicaragua", "NPL": "Nepal",
    "PAK": "Pakistan", "PER": "Peru", "PHL": "Philippines", "PSE": "West Bank & Gaza",
    "RUS": "Russia", "RWA": "Rwanda", "SDN": "Sudan", "SEN": "Senegal", "SOM": "Somalia",
    "SSD": "South Sudan", "SYR": "Syria", "TZA": "Tanzania", "UGA": "Uganda", "UKR": "Ukraine",
    "USA": "United States", "VEN": "Venezuela", "VNM": "Vietnam", "XWB": "West Bank & Gaza",
    "YEM": "Yemen", "ZAF": "South Africa", "ZMB": "Zambia", "ZWE": "Zimbabwe",
}


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _country_label(code: str | None) -> str:
    c = str(code or "").strip().upper()
    if not c or c in ("UNSPEC", "UNSPECIFIED"):
        return "Unspecified / Multi-Country"
    return _ISO3_NAMES.get(c, c)


def _usaspending_url(award_id: str | None) -> str | None:
    aid = str(award_id or "").strip()
    if re.match(r"^(ASST_NON_|CONT_AWD_|CONT_IDV_)[A-Za-z0-9_.-]+$", aid):
        return f"https://www.usaspending.gov/award/{aid}"
    return None


def _clean_award_title(desc: str | None, fallback: str) -> str:
    raw = re.sub(r"\s+", " ", str(desc or "")).strip()
    if not raw or raw.upper() in ("ADMINISTRATIVE MODIFICATION", "CLOSEOUT", "ADD FUND", 'OR INDIRECT FINANCIAL ASSISTANCE"'):
        return fallback
    raw = raw.strip('" ')
    if len(raw) > 130:
        raw = raw[:127].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    # Normalize ALL CAPS to readable sentence case while preserving key acronyms
    if raw == raw.upper():
        raw = raw.capitalize()
        for acr in ("USAID", "WFP", "UNHCR", "UNICEF", "IOM", "PEACE", "ARTF", "CGIAR", "HIV", "AIDS", "TB", "GAVI", "GHSC", "COVID", "PEPFAR", "WASH", "UN"):
            raw = re.sub(rf"\b{acr.lower()}\b", acr, raw, flags=re.IGNORECASE)
    return raw


def _drill_org(
    target_id: str,
    *,
    include_stage1c: bool,
    parquet_root: Path,
) -> dict[str, Any]:
    """Build an investigative dossier for any organization (by 9-digit EIN or 12-char UEI)."""
    raw_id = str(target_id or "").strip().upper()
    digits = re.sub(r"[^0-9]", "", raw_id)
    is_ein = len(digits) == 9 and re.fullmatch(r"\d{2}-?\d{7}", raw_id) is not None
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    erisa_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"

    with memory_duckdb() as conn:
        ein: str | None = digits if is_ein else None
        ueis: list[str] = []
        canon_name = raw_id
        entity_class = "Aid Recipient"

        if cw_p.exists():
            if is_ein:
                cw_rows = conn.execute(
                    f"SELECT DISTINCT uei, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE ein = ?",
                    [digits],
                ).fetchall()
            else:
                cw_rows = conn.execute(
                    f"SELECT DISTINCT ein, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE UPPER(uei) = ?",
                    [raw_id],
                ).fetchall()
            if cw_rows:
                canon_name = str(cw_rows[0][1] or raw_id)
                entity_class = str(cw_rows[0][2] or entity_class)
                if is_ein:
                    ueis = sorted({str(r[0]).upper() for r in cw_rows if r[0]})
                else:
                    ueis = [raw_id]
                    eins = [str(r[0]) for r in cw_rows if r[0] and re.fullmatch(r"\d{9}", str(r[0]))]
                    if eins:
                        ein = eins[0]
            elif not is_ein and len(raw_id) >= 6:
                ueis = [raw_id]

        if ein and bmf_p.exists() and canon_name == raw_id:
            b = conn.execute(
                f"SELECT MAX(org_name) FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ?",
                [ein],
            ).fetchone()
            if b and b[0]:
                canon_name = str(b[0])

        org_disp = _clean_org_display(canon_name) or raw_id

        # If this is World Bank UEI, route to the rich World Bank clearinghouse story
        if "LJ47VMQX7KM4" in ueis or "INTERNATIONAL BANK FOR RECONSTRUCTION" in canon_name.upper():
            return _drill_wb_overview(parquet_root=parquet_root)

        # Pull exact Nominal Obligated, Actual File C Outlays, 2026 USD, Agency split, Top Countries & Top Awards
        nom_usd = out_usd = c26_usd = 0.0
        awd_cnt = ctry_cnt = 0
        y0 = y1 = None
        agency_bars: list[dict[str, Any]] = []
        country_bars: list[dict[str, Any]] = []
        top_awards: list[dict[str, Any]] = []

        if ueis and sa_p.exists() and ch_p.exists():
            ph = ",".join(["?"] * len(ueis))
            base_cte = f"""
                WITH awds AS (
                    SELECT generated_unique_award_id, awarding_agency_code, pop_country_code,
                           min_fiscal_year, max_fiscal_year, net_obligated, cumulative_outlays,
                           effective_outlay_usd, net_obligated_const_2026, award_description
                    FROM read_parquet('{_esc(sa_p)}')
                    WHERE UPPER(recipient_uei) IN ({ph})
                    UNION ALL
                    SELECT generated_unique_award_id, awarding_agency_code, pop_country_code,
                           min_fiscal_year, max_fiscal_year, net_obligated, cumulative_outlays,
                           effective_outlay_usd, net_obligated_const_2026, award_description
                    FROM read_parquet('{_esc(ch_p)}')
                    WHERE UPPER(recipient_uei) IN ({ph})
                )
            """
            tot = conn.execute(
                base_cte
                + """
                SELECT COUNT(*), COUNT(DISTINCT NULLIF(pop_country_code, '')),
                       MIN(min_fiscal_year), MAX(max_fiscal_year),
                       SUM(COALESCE(net_obligated, 0.0)),
                       SUM(COALESCE(cumulative_outlays, 0.0)),
                       SUM(COALESCE(net_obligated_const_2026, 0.0))
                FROM awds
                """,
                [*ueis, *ueis],
            ).fetchone()
            if tot and tot[0]:
                awd_cnt = int(tot[0] or 0)
                ctry_cnt = int(tot[1] or 0)
                y0, y1 = tot[2], tot[3]
                nom_usd = float(tot[4] or 0.0)
                out_usd = float(tot[5] or 0.0)
                c26_usd = float(tot[6] or 0.0)

                ag_rows = conn.execute(
                    base_cte
                    + """
                    SELECT awarding_agency_code, COUNT(*), SUM(COALESCE(net_obligated, 0.0)), SUM(COALESCE(cumulative_outlays, 0.0))
                    FROM awds GROUP BY 1 ORDER BY 3 DESC
                    """,
                    [*ueis, *ueis],
                ).fetchall()
                max_ag = max((float(r[2] or 0.0) for r in ag_rows), default=1.0) or 1.0
                for agc, n, nu, ou in ag_rows:
                    if float(nu or 0.0) <= 0:
                        continue
                    agency_bars.append(
                        {
                            "label": _AGENCY_NAMES.get(str(agc), f"Agency {agc}"),
                            "value_usd": float(nu or 0.0),
                            "value_label": format_human_usd(nu),
                            "pct": max(4, min(100, round(100.0 * float(nu or 0.0) / max_ag))),
                            "sub": f"{int(n):,} awards • Outlays: {format_human_usd(ou)}",
                        }
                    )

                ct_rows = conn.execute(
                    base_cte
                    + """
                    SELECT COALESCE(NULLIF(pop_country_code, ''), 'UNSPEC') AS ctry,
                           COUNT(*), SUM(COALESCE(net_obligated, 0.0)), SUM(COALESCE(cumulative_outlays, 0.0))
                    FROM awds GROUP BY 1 ORDER BY 3 DESC LIMIT 6
                    """,
                    [*ueis, *ueis],
                ).fetchall()
                max_ct = max((float(r[2] or 0.0) for r in ct_rows), default=1.0) or 1.0
                for ccode, n, nu, ou in ct_rows:
                    if float(nu or 0.0) <= 0:
                        continue
                    country_bars.append(
                        {
                            "label": _country_label(ccode),
                            "value_usd": float(nu or 0.0),
                            "value_label": format_human_usd(nu),
                            "pct": max(4, min(100, round(100.0 * float(nu or 0.0) / max_ct))),
                            "sub": f"{int(n):,} awards • Outlays: {format_human_usd(ou)}",
                        }
                    )

                aw_rows = conn.execute(
                    base_cte
                    + """
                    SELECT generated_unique_award_id, awarding_agency_code, pop_country_code,
                           min_fiscal_year, max_fiscal_year, net_obligated, cumulative_outlays,
                           award_description
                    FROM awds ORDER BY net_obligated DESC NULLS LAST LIMIT 6
                    """,
                    [*ueis, *ueis],
                ).fetchall()
                for aid, agc, ccode, ay0, ay1, nu, ou, desc in aw_rows:
                    top_awards.append(
                        {
                            "award_id": str(aid),
                            "title": _clean_award_title(desc, f"{_country_label(ccode)} Program Award"),
                            "agency": _AGENCY_NAMES.get(str(agc), str(agc or "")),
                            "country": _country_label(ccode),
                            "years": f"FY{int(ay0)}-{int(ay1)}" if ay0 and ay1 else "",
                            "nominal_label": format_human_usd(nu),
                            "outlay_label": format_human_usd(ou) if float(ou or 0.0) > 0 else "Pre-2017 / Pending",
                            "usaspending_url": _usaspending_url(aid),
                        }
                    )

        # Pull IRS Form 990 latest snapshot if EIN exists
        irs_note = ""
        irs_metrics: list[dict[str, Any]] = []
        core_files = list((parquet_root / "irs990").glob("year=*/irs990_core.parquet"))
        if ein and core_files:
            core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
            r990 = conn.execute(
                f"""
                SELECT tax_year, total_expenses_part_ix, mgmt_general_expenses,
                       COALESCE(sched_f_part1_exp, 0.0) + COALESCE(sched_f_part2_grants, 0.0) AS sched_f_tot,
                       other_fees_part_ix_11g, govt_grants_part_viii_1e, has_schedule_r_xml
                FROM read_parquet('{core_glob}', union_by_name=true)
                WHERE ein = ?
                ORDER BY tax_year DESC, total_expenses_part_ix DESC NULLS LAST
                LIMIT 1
                """,
                [ein],
            ).fetchone()
            if r990 and float(r990[1] or 0.0) > 0:
                ty, tot_e, mgmt_e, sf_e, fees_11g, _gov_1e, has_sr = r990
                ov_pct = round(100.0 * float(mgmt_e or 0.0) / float(tot_e))
                for_pct = round(100.0 * float(sf_e or 0.0) / float(tot_e))
                fee_pct = round(100.0 * float(fees_11g or 0.0) / float(tot_e))
                sr_txt = "Yes (related entities filed)" if has_sr in (True, 1, "1", "true", "True") else "None filed"
                irs_note = (
                    f"In its FY{int(ty)} IRS Form 990, {org_disp} reported {format_human_usd(tot_e)} in total spending: "
                    f"{for_pct}% overseas (Schedule F), {ov_pct}% in headquarters management and general overhead, "
                    f"and {fee_pct}% in outside contractor fees (Line 11g). Schedule R affiliate filings: {sr_txt}."
                )
                irs_metrics.append(
                    {
                        "label": f"IRS FY{int(ty)} Spending",
                        "value": format_human_usd(tot_e),
                        "sub": f"{for_pct}% overseas • {ov_pct}% HQ overhead",
                    }
                )

        # Pull ERISA / ESOP summary if for-profit contractor
        erisa_note = ""
        if erisa_p.exists() and (ein or canon_name):
            er_rows = conn.execute(
                f"""
                SELECT plan_year, sponsor_name_norm, us_active_headcount_proxy, esop_emplr_sec_eoy_usd
                FROM read_parquet('{_esc(erisa_p)}')
                WHERE (spons_dfe_ein = ? OR UPPER(sponsor_name_norm) LIKE ?)
                  AND COALESCE(esop_emplr_sec_eoy_usd, 0) > 0
                ORDER BY plan_year DESC LIMIT 3
                """,
                [ein or "", f"%{canon_name.upper()[:18]}%"],
            ).fetchall()
            if er_rows:
                latest_er = er_rows[0]
                oldest_er = er_rows[-1]
                erisa_note = (
                    f"Department of Labor Form 5500 filings show employee-owned ESOP stock valued at "
                    f"{format_human_usd(latest_er[3])} in PY{int(latest_er[0])} ({int(latest_er[2] or 0):,} active members)"
                )
                if len(er_rows) >= 2 and float(oldest_er[3] or 0.0) > 0:
                    chg = round(100.0 * (float(latest_er[3] or 0.0) - float(oldest_er[3])) / float(oldest_er[3]))
                    erisa_note += f", a {chg:+d}% shift from {format_human_usd(oldest_er[3])} in PY{int(oldest_er[0])}."
                else:
                    erisa_note += "."

        # Pull detector red flags touching this org (mapped to clear everyday audit labels)
        _DET_LABELS = {
            "d01_vanishing_field_dollar": "Overhead vs. Overseas Aid Check",
            "d02_termination_ledger_mismatch": "Canceled Award vs. Cash Paid Check",
            "d03_award_reincarnation": "Canceled Program Reappearance Check",
            "d04_capacity_and_notch_bunching": "Independent Audit & Hours Check",
            "d05_table_clone_and_entropy": "Copied Tax Return Check",
            "d10_co_located_hybrids_and_vendor_self_dealing": "Shared-Address Charity & For-Profit Check",
        }
        _FLAG_LABELS = {
            "D10B_SAME_ROOF_FSRS_SUBAWARD_LOOP": "sub-grant stayed under the same roof",
            "UNDISCLOSED_C3_FORPROFIT_TWIN_SHELL": "charity and for-profit share one office without listing each other",
            "DISCLOSED_C3_FORPROFIT_HYBRID": "disclosed charity and for-profit sharing one office",
            "FPDS_OPTION_CEILING_DESCOPE": "unused spending cap counted as savings",
            "OUTLAYED_FUNDS_OVERCLAIM": "claimed savings exceeded unspent money",
            "OVERCLAIM_UNFUNDED_OR_OUTLAYED": "claimed savings exceeded unspent money",
            "DECIMAL_SHIFT_OVERCLAIM": "10x decimal-point overstatement",
            "POST_TERMINATION_POSITIVE_MOD": "new funding added after cancellation",
            "EXPIRED_PRE_2025": "award already ended before 2025",
            "MISSING_SINGLE_AUDIT": "no independent federal CPA audit found",
            "CROSS_YEAR_TABLE_CLONE": "exact same tax numbers filed two years straight",
        }
        flag_notes: list[str] = []
        leads_dir = parquet_root / "detector_leads"
        if leads_dir.exists() and (ein or ueis):
            for fp in sorted(leads_dir.glob("*.parquet")):
                try:
                    hits = conn.execute(
                        f"""
                        SELECT detector_id, status_flag, COUNT(*), SUM(COALESCE(constant_dollars, 0.0))
                        FROM read_parquet('{_esc(fp)}')
                        WHERE (ein IS NOT NULL AND ein = ?)
                           OR (uei IS NOT NULL AND UPPER(uei) IN ({','.join(['?']*len(ueis)) if ueis else "''"}))
                        GROUP BY 1, 2 LIMIT 3
                        """,
                        [ein or "", *(ueis if ueis else [])],
                    ).fetchall()
                    for det_id, st_flag, cnt, amt in hits:
                        det_lbl = _DET_LABELS.get(str(det_id), "Automated Public-Record Check")
                        raw_f = str(st_flag or "").upper()
                        matched_flags = [lbl for key_f, lbl in _FLAG_LABELS.items() if key_f in raw_f]
                        flag_lbl = "; ".join(matched_flags[:2]) if matched_flags else "public-record mismatch"
                        flag_notes.append(
                            f"{det_lbl}: {int(cnt)} flagged record{'s' if int(cnt) != 1 else ''} "
                            f"({flag_lbl}, {format_human_usd(amt)} in today's dollars)."
                        )
                except Exception:
                    continue

    # Pull leadership & cross-sector ties (strictly loopback-gated)
    people_items: list[dict[str, Any]] = []
    if include_stage1c and ein:
        roster = get_org_people_cross_section(ein, limit=12, parquet_root=parquet_root)
        for p in (roster.get("people") or [])[:8]:
            ties_bits: list[str] = []
            if p.get("other_ngo_count", 0) > 0:
                ties_bits.append(f"{p['other_ngo_count']} other NGO board{'s' if p['other_ngo_count'] != 1 else ''}")
            if p.get("company_ties"):
                ties_bits.append(f"Company: {p['company_ties'][0]}")
            if p.get("lobby_ties"):
                ties_bits.append(f"Lobbying: {p['lobby_ties'][0]}")
            if p.get("gov_ties"):
                ties_bits.append(f"Gov/Hist: {p['gov_ties'][0]}")
            pg = p.get("political_giving")
            fec_txt = pg["headline"] + (f" • {pg['pac_line']}" if pg.get("pac_line") else "") if pg else ""
            # Reconstruct fl_key cleanly from normalized name for person-level drilldown
            toks = re.findall(r"[A-Z]+", str(p["name"] or "").upper())
            fl_k = f"{toks[0]} {toks[-1]}" if len(toks) >= 2 else ""
            people_items.append(
                {
                    "name": p["name"],
                    "role": p["role_title"] or p["role_tier"],
                    "years": f"{p['min_year']}-{p['max_year']}" if p.get("min_year") and p.get("max_year") else "",
                    "pay": format_human_usd(p["max_comp_org"]) if p.get("max_comp_org", 0) > 0 else "Unpaid / Board",
                    "ties": " • ".join(ties_bits) if ties_bits else "No outside links matched",
                    "fec": fec_txt,
                    "drill": {"kind": "person", "id": fl_k} if fl_k else None,
                }
            )

    cls_label = {
        "US_501C3": "U.S. Nonprofit Charity",
        "FOR_PROFIT": "For-Profit Federal Contractor",
        "FOREIGN_OR_MULTILATERAL": "UN / Multilateral Organization",
        "UNIVERSITY_OR_GOV": "University / Government Entity",
    }.get(entity_class, "Foreign-Aid Recipient")

    yr_span = f"FY{int(y0)}-{int(y1)}" if y0 and y1 else "FY2001-2026"
    if nom_usd > 0:
        headline = f"{org_disp}: {format_human_usd(nom_usd)} Nominal ({format_human_usd(c26_usd)} in 2026 USD) Across {ctry_cnt or 1} Countr{'ies' if ctry_cnt != 1 else 'y'}"
        top_c_txt = f", led by {country_bars[0]['label']} ({country_bars[0]['value_label']})" if country_bars else ""
        lede = (
            f"Federal award ledgers record {awd_cnt:,} grants and contracts to {org_disp} ({yr_span}), "
            f"totaling {format_human_usd(nom_usd)} nominal obligated and {format_human_usd(out_usd)} in recorded Treasury File C outlays{top_c_txt}."
        )
    else:
        headline = f"{org_disp}: Tax-Exempt Profile & Leadership Connections"
        lede = f"No direct prime USAspending foreign-aid obligations found under {raw_id}; showing IRS Form 990 and cross-sector leadership records."

    metrics = [
        {"label": "Nominal Obligated", "value": format_human_usd(nom_usd), "sub": f"{awd_cnt:,} awards ({yr_span})"},
        {"label": "Actual Outlays (File C)", "value": format_human_usd(out_usd) if out_usd > 0 else "Pre-2017 / $0", "sub": "Treasury disbursed cash"},
        {"label": "2026 CPI-Adjusted", "value": format_human_usd(c26_usd), "sub": f"{ctry_cnt:,} countries"},
    ]
    if irs_metrics:
        metrics.append(irs_metrics[0])

    sections: list[dict[str, Any]] = []
    if agency_bars:
        sections.append({"title": "Funding Agency Split (Nominal Obligated)", "kind": "bars", "items": agency_bars})
    if country_bars:
        sections.append({"title": "Where the Money Went (Top Countries, Nominal)", "kind": "bars", "items": country_bars})
    if top_awards:
        sections.append({"title": "Largest Individual Grants & Contracts (Verify on USAspending.gov)", "kind": "awards", "items": top_awards})
    if people_items:
        sections.append(
            {
                "title": "Board & C-Suite Leadership (Click Any Person to Follow Their Network)",
                "kind": "people",
                "note": "Individual FEC donations require employer or ZIP5+middle-initial corroboration; 501(c)(3) charities cannot operate PACs.",
                "items": people_items,
            }
        )

    notes: list[dict[str, str]] = []
    if irs_note:
        notes.append({"heading": "IRS Form 990 Financial Footprint", "body": irs_note})
    if erisa_note:
        notes.append({"heading": "Employee Retirement & Workforce Signal (DOL Form 5500)", "body": erisa_note})
    if flag_notes:
        notes.append({"heading": "Automated Audit Signals", "body": " ".join(flag_notes[:4])})
    else:
        notes.append(
            {
                "heading": "Oversight Context",
                "body": "Always compare Nominal Obligated against Treasury File C Actual Outlays: pre-2017 awards predate DATA Act File C reporting, and 2025 terminated awards may retain historical obligations above disbursed cash.",
            }
        )

    actions: list[dict[str, Any]] = []
    if ein or ueis:
        actions.append({"label": "Open Connections Breakout ↓", "action": "graph", "id": ein or ueis[0]})
    if ein:
        actions.append({"label": "Open IRS Spending & Overhead Chart", "action": "chart", "id": ein})

    return {
        "kind": "org",
        "id": raw_id,
        "kicker": f"{cls_label} • Live Ledger Drilldown",
        "headline": headline,
        "lede": lede,
        "metrics": metrics,
        "sections": sections,
        "journalist_notes": notes,
        "actions": actions,
    }


def _drill_wb_overview(*, parquet_root: Path) -> dict[str, Any]:
    buckets = get_world_bank_buckets(parquet_root=parquet_root)
    tot_nom = sum(float(b.get("nominal_obligated_usd") or 0.0) for b in buckets if b["award_identifier"] != "ASST_NON_AID306IO1200001_072")
    tot_c26 = sum(float(b.get("const_2026_usd") or 0.0) for b in buckets if b["award_identifier"] != "ASST_NON_AID306IO1200001_072")
    tot_out = sum(float(b.get("actual_outlays_usd") or 0.0) for b in buckets if b["award_identifier"] != "ASST_NON_AID306IO1200001_072")
    max_b = max((float(b.get("nominal_obligated_usd") or 0.0) for b in buckets), default=1.0) or 1.0

    bars = []
    for b in buckets:
        key_map = {
            "ASST_NON_7200EE22IO00002_072": "UKRAINE_PEACE",
            "ASST_NON_AIDGHHG000200002_072": "GLOBAL_FUND",
            "ASST_NON_AID306IO1200001_072": "AFG_ARTF_UNMASKED",
            "ASST_NON_AIDBFSG1100002_072": "CGIAR",
            "ASST_NON_SAQMIP23GR0027_019": "GREEN_CLIMATE",
            "ASST_NON_AIDEGEEIO1300003_072": "GPE",
            "ASST_NON_SAQMIP22GR0380_019": "PANDEMIC_FUND",
        }
        bkey = key_map.get(str(b["award_identifier"]), "OTHER_WB_FUNDS")
        bars.append(
            {
                "label": b["display_name"],
                "value_usd": float(b["nominal_obligated_usd"]),
                "value_label": f"{format_human_usd(b['nominal_obligated_usd'])} nom",
                "pct": max(4, min(100, round(100.0 * float(b["nominal_obligated_usd"]) / max_b))),
                "sub": f"{b['short_tag']} • Outlays: {format_human_usd(b['actual_outlays_usd'])} • 2026 USD: {format_human_usd(b['const_2026_usd'])}",
                "drill": {"kind": "wb_bucket", "id": bkey},
            }
        )

    return {
        "kind": "wb_bucket",
        "id": "ALL",
        "kicker": "World Bank Clearinghouse • USAID (072) + State (019)",
        "headline": f"{format_human_usd(tot_nom)} Nominal ({format_human_usd(tot_c26)} in 2026 USD) Routed Through the World Bank Went Mostly to Two Accounts",
        "lede": (
            "USAspending summarizes U.S. transfers to the World Bank as '$51.2 Billion across 43 countries.' "
            "In reality, 86% went to two pass-through accounts: Ukraine's PEACE budget-support fund ($27.5B nominal, 100% disbursed under USAID 072) "
            "and The Global Fund FIF trustee account ($10.2B nominal, USAID 072), plus $1.5B from State Dept. (019) for the Green Climate Fund "
            "and $3.8B nominal ($5.4B in 2026 USD) for Afghanistan's ARTF (FY2002-2019; $0 after Aug 2021) recovered from Redacted labels."
        ),
        "metrics": [
            {"label": "Visible WB Nominal", "value": format_human_usd(tot_nom), "sub": "USAID (072) + State (019)"},
            {"label": "Actual / Eff. Outlays", "value": format_human_usd(tot_out), "sub": "PEACE 100% disbursed"},
            {"label": "Unmasked AFG ARTF", "value": "$3.8 Billion", "sub": "FY2002-2019 ($0 post-Aug 2021)"},
        ],
        "sections": [
            {
                "title": "Click Any Trust Fund Bucket to Inspect Exact Wires & USAspending Links",
                "kind": "bars",
                "items": bars,
            }
        ],
        "journalist_notes": [
            {
                "heading": "Why Public Tracking Goes Dark",
                "body": "On Ukraine PEACE (7200EE22IO00002), a raw USAspending CSV comma-shift blanked out UKR on $25B+ of tranches. Meanwhile, Financial Intermediary Funds (Global Fund, Green Climate Fund, Pandemic Fund) use the World Bank as a cost-recovery financial trustee (distinct from 6.5%-13% UN implementing fees), yet single clearinghouse lines still erase public line-item visibility.",
            },
            {
                "heading": "Documented GAO & SIGAR Findings",
                "body": "GAO found USAID did not regularly verify all available data overseeing PEACE budget-support reimbursements, and SIGAR found ~$57.6M in residual funds potentially accessible to the Taliban after the Aug 2021 Afghan government collapse.",
            },
        ],
        "actions": [{"label": "View All 8 Buckets in Table", "action": "detector", "id": "WORLD_BANK_BUCKETS"}],
    }


def _drill_wb_bucket(bucket_key: str, *, parquet_root: Path) -> dict[str, Any]:
    key = str(bucket_key or "").strip().upper()
    if key in ("", "ALL", "LJ47VMQX7KM4"):
        return _drill_wb_overview(parquet_root=parquet_root)

    fain_map = {
        "UKRAINE_PEACE": ("7200EE22IO00002", "Ukraine Direct Budget Support (World Bank PEACE)", "USAID (072)"),
        "GLOBAL_FUND": ("AIDGHHG000200002", "The Global Fund (HIV, TB & Malaria FIF Trustee)", "USAID (072)"),
        "AFG_ARTF_UNMASKED": ("AID306IO1200001", "Afghanistan Reconstruction Trust Fund (ARTF, Unmasked)", "USAID (072)"),
        "CGIAR": ("AIDBFSG1100002", "CGIAR Global Agricultural Research Trust Fund", "USAID (072)"),
        "GREEN_CLIMATE": ("SAQMIP23GR0027", "Green Climate Fund Trust Fund", "State Dept. (019)"),
        "GPE": ("AIDEGEEIO1300003", "Global Partnership for Education (GPE)", "USAID (072)"),
        "PANDEMIC_FUND": ("SAQMIP22GR0380", "Pandemic Preparedness & Response FIF", "State Dept. (019)"),
    }
    if key not in fain_map:
        return _drill_wb_overview(parquet_root=parquet_root)

    fain, title, ag_lbl = fain_map[key]
    fains = ["AID306IO1200001", "AIDEEEG000200025"] if key == "AFG_ARTF_UNMASKED" else (
        ["SAQMIP23GR0027", "SLMAQM16GR1027"] if key == "GREEN_CLIMATE" else [fain]
    )
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    ph = ",".join(["?"] * len(fains))
    with memory_duckdb() as conn:
        yr_rows = conn.execute(
            f"""
            SELECT EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE))::INTEGER AS yr,
                   COUNT(*), SUM(CAST(federal_action_obligation AS DOUBLE)),
                   MIN(generated_unique_award_id)
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE award_id_fain IN ({ph})
            GROUP BY 1 ORDER BY 1 DESC
            """,
            fains,
        ).fetchall()

    tot_nom = sum(float(r[2] or 0.0) for r in yr_rows)
    max_yr = max((abs(float(r[2] or 0.0)) for r in yr_rows), default=1.0) or 1.0
    awd_uid = str(yr_rows[0][3]) if yr_rows and yr_rows[0][3] else None

    bars = [
        {
            "label": f"Calendar Year {int(yr)}",
            "value_usd": float(amt or 0.0),
            "value_label": format_human_usd(amt),
            "pct": max(4, min(100, round(100.0 * abs(float(amt or 0.0)) / max_yr))),
            "sub": f"{int(cnt)} federal ledger action{'s' if int(cnt) != 1 else ''}",
            "drill": {"kind": "year", "id": str(int(yr))},
        }
        for yr, cnt, amt, _ in yr_rows[:12]
        if yr
    ]

    extra_note = (
        "All $3.83B nominal was obligated between July 2002 and August 2019 for on-budget Afghan ministries; the single Dec 2023 modification carried $0.00 in new funds."
        if key == "AFG_ARTF_UNMASKED"
        else (
            "Individual $2.5B-$4.5B tranches reimbursed Ukrainian public-sector salaries, teachers, first responders, and state pensions after expenditure verification. A raw CSV comma-shift erased UKR from the country column on $25B+ of tranches."
            if key == "UKRAINE_PEACE"
            else "The World Bank acts as cost-recovery financial trustee (distinct from 6.5%-13% UN implementing agency overhead)."
        )
    )

    awards_list = []
    if awd_uid:
        awards_list.append(
            {
                "award_id": awd_uid,
                "title": title,
                "agency": ag_lbl,
                "country": "Ukraine" if key == "UKRAINE_PEACE" else ("Afghanistan" if key == "AFG_ARTF_UNMASKED" else "Multilateral"),
                "years": f"{int(yr_rows[-1][0])}-{int(yr_rows[0][0])}" if yr_rows else "",
                "nominal_label": format_human_usd(tot_nom),
                "outlay_label": format_human_usd(tot_nom) if key in ("UKRAINE_PEACE", "GREEN_CLIMATE", "PANDEMIC_FUND") else "See File C",
                "usaspending_url": _usaspending_url(awd_uid),
            }
        )

    return {
        "kind": "wb_bucket",
        "id": key,
        "kicker": f"{ag_lbl} • World Bank Trust Fund Drilldown",
        "headline": f"{title}: {format_human_usd(tot_nom)} Nominal Across {len(yr_rows)} Years",
        "lede": extra_note,
        "metrics": [
            {"label": "Nominal Obligated", "value": format_human_usd(tot_nom), "sub": f"FAIN: {', '.join(fains)}"},
            {"label": "Funding Agency", "value": ag_lbl, "sub": "Verified agency code"},
            {"label": "Ledger Years", "value": f"{int(yr_rows[-1][0])}-{int(yr_rows[0][0])}" if yr_rows else "—", "sub": f"{sum(int(r[1]) for r in yr_rows)} transactions"},
        ],
        "sections": [
            {"title": "Year-by-Year Tranche History (Click Any Year for Full Annual Breakdown)", "kind": "bars", "items": bars},
            {"title": "Direct Official Verification Link", "kind": "awards", "items": awards_list},
        ],
        "journalist_notes": [{"heading": "Ledger Verification Note", "body": extra_note}],
        "actions": [{"label": "← Back to All World Bank Buckets", "action": "drill", "drill": {"kind": "wb_bucket", "id": "ALL"}}],
    }


def _drill_year(year_str: str, *, parquet_root: Path) -> dict[str, Any]:
    """Build an investigative 'Year in Review' drilldown when clicking any year bar on the macro chart."""
    yr = int(re.sub(r"[^0-9]", "", str(year_str or "2024"))[:4] or "2024")
    yr = max(2001, min(2026, yr))
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    with memory_duckdb() as conn:
        tot = conn.execute(
            f"""
            SELECT COUNT(*),
                   SUM(CAST(federal_action_obligation AS DOUBLE)),
                   SUM(CASE WHEN awarding_agency_code = '072' THEN CAST(federal_action_obligation AS DOUBLE) ELSE 0 END),
                   SUM(CASE WHEN awarding_agency_code = '019' THEN CAST(federal_action_obligation AS DOUBLE) ELSE 0 END),
                   SUM(CASE WHEN UPPER(COALESCE(recipient_name_norm,'')) LIKE '%MISCELLANEOUS%'
                             OR UPPER(COALESCE(recipient_name_norm,'')) LIKE '%UNDISCLOSED%'
                            THEN CAST(federal_action_obligation AS DOUBLE) ELSE 0 END)
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)) = ?
            """,
            [yr],
        ).fetchone()
        top_recs = conn.execute(
            f"""
            SELECT COALESCE(NULLIF(recipient_name_norm,''), 'UNSPECIFIED') AS rec,
                   MAX(recipient_uei) AS uei,
                   COUNT(*),
                   SUM(CAST(federal_action_obligation AS DOUBLE)) AS tot
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)) = ?
            GROUP BY 1 ORDER BY 4 DESC LIMIT 6
            """,
            [yr],
        ).fetchall()
        top_ctrys = conn.execute(
            f"""
            SELECT COALESCE(NULLIF(pop_country_code,''), 'UNSPEC') AS ctry,
                   COUNT(*),
                   SUM(CAST(federal_action_obligation AS DOUBLE)) AS tot
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)) = ?
            GROUP BY 1 ORDER BY 3 DESC LIMIT 6
            """,
            [yr],
        ).fetchall()
        top_awds = conn.execute(
            f"""
            SELECT generated_unique_award_id, awarding_agency_code, recipient_name_norm, pop_country_code,
                   SUM(CAST(federal_action_obligation AS DOUBLE)) AS tot,
                   ARG_MAX(award_description, CAST(federal_action_obligation AS DOUBLE))
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)) = ?
            GROUP BY 1, 2, 3, 4 ORDER BY 5 DESC LIMIT 5
            """,
            [yr],
        ).fetchall()

    tot_nom = float(tot[1] or 0.0) if tot else 0.0
    usaid_nom = float(tot[2] or 0.0) if tot else 0.0
    state_nom = float(tot[3] or 0.0) if tot else 0.0
    red_nom = float(tot[4] or 0.0) if tot else 0.0
    red_pct = round(100.0 * red_nom / tot_nom, 1) if tot_nom > 0 else 0.0

    max_r = max((float(r[3] or 0.0) for r in top_recs), default=1.0) or 1.0
    rec_bars = [
        {
            "label": _clean_org_display(r[0]),
            "value_usd": float(r[3] or 0.0),
            "value_label": format_human_usd(r[3]),
            "pct": max(4, min(100, round(100.0 * float(r[3] or 0.0) / max_r))),
            "sub": f"{int(r[2]):,} actions in {yr}",
            "drill": {"kind": "org", "id": str(r[1])} if r[1] and "MISCELLANEOUS" not in str(r[0]).upper() and "UNDISCLOSED" not in str(r[0]).upper() else None,
        }
        for r in top_recs
        if float(r[3] or 0.0) > 0
    ]

    max_c = max((float(r[2] or 0.0) for r in top_ctrys), default=1.0) or 1.0
    ctry_bars = [
        {
            "label": _country_label(r[0]),
            "value_usd": float(r[2] or 0.0),
            "value_label": format_human_usd(r[2]),
            "pct": max(4, min(100, round(100.0 * float(r[2] or 0.0) / max_c))),
            "sub": f"{int(r[1]):,} actions in {yr}",
        }
        for r in top_ctrys
        if float(r[2] or 0.0) > 0
    ]

    awards = [
        {
            "award_id": str(aid),
            "title": f"{_clean_org_display(rec)}: {_clean_award_title(desc, _country_label(cc))}",
            "agency": _AGENCY_NAMES.get(str(agc), str(agc or "")),
            "country": _country_label(cc),
            "years": str(yr),
            "nominal_label": format_human_usd(amt),
            "outlay_label": "See award page",
            "usaspending_url": _usaspending_url(aid),
        }
        for aid, agc, rec, cc, amt, desc in top_awds
    ]

    return {
        "kind": "year",
        "id": str(yr),
        "kicker": f"Annual Ledger Breakdown • Calendar Year {yr}",
        "headline": f"In {yr}, U.S. Foreign-Aid Agencies Obligated {format_human_usd(tot_nom)} Nominal ({red_pct:.1f}% Redacted)",
        "lede": (
            f"USAID (072) accounted for {format_human_usd(usaid_nom)} and the State Department (019) accounted for {format_human_usd(state_nom)} "
            f"across {int(tot[0] or 0):,} federal award actions in {yr}. "
            + (f"The largest single recipient was {rec_bars[0]['label']} ({rec_bars[0]['value_label']})." if rec_bars else "")
        ),
        "metrics": [
            {"label": f"{yr} Total Nominal", "value": format_human_usd(tot_nom), "sub": f"{int(tot[0] or 0):,} ledger actions"},
            {"label": "USAID (072) Share", "value": format_human_usd(usaid_nom), "sub": f"State (019): {format_human_usd(state_nom)}"},
            {"label": "Redacted Share", "value": f"{red_pct:.1f}%", "sub": f"{format_human_usd(red_nom)} masked in {yr}"},
        ],
        "sections": [
            {"title": f"Top Recipients in {yr} (Click Any Named Org to Drill Deeper)", "kind": "bars", "items": rec_bars},
            {"title": f"Top Countries in {yr}", "kind": "bars", "items": ctry_bars},
            {"title": f"Largest Individual Awards in {yr}", "kind": "awards", "items": awards},
        ],
        "journalist_notes": [
            {
                "heading": "Reading Annual Obligations",
                "body": f"Figures above reflect net nominal obligations logged in calendar year {yr} across USAspending prime awards. Negative closeout modifications in later years can reduce lifetime award totals.",
            }
        ],
        "actions": [],
    }


def _drill_zone(zone_id: str, *, parquet_root: Path) -> dict[str, Any]:
    """Build an investigative drilldown for any USAID (072) post-coup, sanctioned, or civil-society window."""
    zones = get_crisis_zone_aid(parquet_root=parquet_root)
    z_up = str(zone_id or "").strip().upper()
    target = next((z for z in zones if z["award_identifier"] == zone_id), None)
    if target is None and z_up:
        target = next(
            (
                z
                for z in zones
                if str((z.get("evidence") or {}).get("country_iso3") or "").upper() == z_up
                or z_up in str(z.get("display_name") or "").upper()
            ),
            None,
        )
    if target is None:
        return {"kind": "zone", "id": zone_id, "kicker": "Not Found", "headline": "Zone record not found", "lede": "", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}

    ev = target["evidence"]
    iso = ev["country_iso3"]
    d0, d1 = ev["window_start"], ev["window_end"]
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    with memory_duckdb() as conn:
        recs = conn.execute(
            f"""
            SELECT COALESCE(NULLIF(recipient_name_norm,''), 'UNSPECIFIED') AS rec,
                   MAX(recipient_uei) AS uei,
                   COUNT(DISTINCT generated_unique_award_id) AS awds,
                   SUM(CAST(federal_action_obligation AS DOUBLE)) AS tot
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE awarding_agency_code = '072' AND pop_country_code = ?
              AND TRY_CAST(action_date AS DATE) BETWEEN DATE '{d0}' AND DATE '{d1}'
            GROUP BY 1 ORDER BY 4 DESC LIMIT 7
            """,
            [iso],
        ).fetchall()
        awds = conn.execute(
            f"""
            SELECT generated_unique_award_id, recipient_name_norm,
                   MIN(EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)))::INTEGER,
                   MAX(EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE)))::INTEGER,
                   SUM(CAST(federal_action_obligation AS DOUBLE)) AS tot,
                   ARG_MAX(award_description, CAST(federal_action_obligation AS DOUBLE))
            FROM read_parquet('{prime_glob}', union_by_name=true)
            WHERE awarding_agency_code = '072' AND pop_country_code = ?
              AND TRY_CAST(action_date AS DATE) BETWEEN DATE '{d0}' AND DATE '{d1}'
            GROUP BY 1, 2 ORDER BY 5 DESC LIMIT 6
            """,
            [iso],
        ).fetchall()

    max_r = max((float(r[3] or 0.0) for r in recs), default=1.0) or 1.0
    rec_bars = [
        {
            "label": _clean_org_display(r[0]),
            "value_usd": float(r[3] or 0.0),
            "value_label": format_human_usd(r[3]),
            "pct": max(4, min(100, round(100.0 * float(r[3] or 0.0) / max_r))),
            "sub": f"{int(r[2]):,} awards (USAID 072 only)",
            "drill": {"kind": "org", "id": str(r[1])} if r[1] and "MISCELLANEOUS" not in str(r[0]).upper() and "UNDISCLOSED" not in str(r[0]).upper() else None,
        }
        for r in recs
        if float(r[3] or 0.0) > 0
    ]

    award_items = [
        {
            "award_id": str(aid),
            "title": f"{_clean_org_display(rec)}: {_clean_award_title(desc, target['display_name'])}",
            "agency": "USAID (072)",
            "country": _country_label(iso),
            "years": f"{int(ay0)}-{int(ay1)}" if ay0 and ay1 else "",
            "nominal_label": format_human_usd(amt),
            "outlay_label": "See award page",
            "usaspending_url": _usaspending_url(aid),
        }
        for aid, rec, ay0, ay1, amt, desc in awds
    ]

    statute_note = (
        "Section 7008 bars direct assistance 'to the government of' a country whose elected leader is deposed by a military coup, while exempting democracy aid and 'notwithstanding' humanitarian accounts. Key audit questions center on delayed executive coup certifications, checkpoint or FX diversion risk, and non-emergency carve-outs."
        if ev["regime_tag"] == "SEC_7008_COUP_JUNTA"
        else (
            "These grants fund independent civil-society, media, or community-resilience groups rather than the host government. State Department (019) embassy security and construction contracts are excluded from this total."
            if ev["regime_tag"] == "CIVIL_SOCIETY_IN_AUTOCRACIES"
            else "High redaction rates in sanctioned or unrecognized territories protect aid workers from hostile authorities while simultaneously limiting public contractor visibility on USAspending.gov."
        )
    )

    return {
        "kind": "zone",
        "id": zone_id,
        "kicker": f"{target['short_tag']} • USAID (072) Only",
        "headline": f"{target['display_name']}: {format_human_usd(target['nominal_obligated_usd'])} Obligated, {format_human_usd(target['actual_outlays_usd'])} Actual Outlays",
        "lede": target["tldr"],
        "metrics": [
            {"label": "USAID (072) Obligated", "value": format_human_usd(target["nominal_obligated_usd"]), "sub": f"{ev['award_count']} awards ({d0} to {d1})"},
            {"label": "Actual Outlays (File C)", "value": format_human_usd(target["actual_outlays_usd"]), "sub": "Treasury disbursed cash"},
            {"label": "Redacted Share", "value": f"{ev['redacted_pct']:.1f}%", "sub": "Masked in USAspending"},
        ],
        "sections": [
            {"title": "Who Received the USAID (072) Dollars (Named vs. Redacted)", "kind": "bars", "items": rec_bars},
            {"title": "Largest USAID (072) Awards in This Window", "kind": "awards", "items": award_items},
        ],
        "journalist_notes": [{"heading": "Statutory & Oversight Context", "body": statute_note}],
        "actions": [{"label": "← View All 13 Crisis & Regime Windows", "action": "detector", "id": "REGIME_ZONES"}],
    }


def _drill_person(fl_key: str, *, parquet_root: Path) -> dict[str, Any]:
    """Build a loopback-only investigative profile for any Board/C-Suite person across all 9 ledgers + FEC."""
    clean_fl = re.sub(r"\s+", " ", str(fl_key or "").upper()).strip()
    roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
    fec_p = parquet_root / "stage1c" / "fec_person_highlights.parquet"
    if not roles_p.exists() or not clean_fl:
        return {"kind": "person", "id": clean_fl, "kicker": "Local Stage 1C", "headline": "Person not found", "lede": "", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT canonical_name, middle_initial, source_ledger, sector, org_id, org_name,
                   role_title, role_tier, min_year, max_year, max_comp_org,
                   org_usaid_usd_2026, related_deal_usd
            FROM read_parquet('{_esc(roles_p)}')
            WHERE fl_key = ?
            ORDER BY org_usaid_usd_2026 DESC NULLS LAST, max_comp_org DESC NULLS LAST
            LIMIT 40
            """,
            [clean_fl],
        ).fetchall()

        fec_rows = []
        if fec_p.exists():
            fec_rows = conn.execute(
                f"""
                SELECT middle_initial, match_confidence, min_cycle, max_cycle,
                       total_given_usd, dem_usd, rep_usd, party_lean,
                       super_pac_usd, super_pac_count, pac_usd, pac_count,
                       super_pac_names, top_recipients_summary, employers_seen
                FROM read_parquet('{_esc(fec_p)}')
                WHERE fl_key = ?
                ORDER BY total_given_usd DESC LIMIT 3
                """,
                [clean_fl],
            ).fetchall()

    if not rows:
        return {"kind": "person", "id": clean_fl, "kicker": "Local Stage 1C", "headline": _clean_org_display(clean_fl), "lede": "No leadership records found.", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}

    disp_name = _clean_org_display(rows[0][0])
    ngos = [r for r in rows if r[2] == "IRS_990_PART7"]
    companies = [r for r in rows if r[2] in ("USASPENDING_FFATA", "STATE_CORP_OFFICER", "SEC_FORM4_INSIDER")]
    lobbying = [r for r in rows if r[2] == "SENATE_LDA_LOBBYIST"]
    govs = [r for r in rows if r[2] in ("OPM_PLUM_BOOK", "CONGRESS_COMMITTEE", "WIKI_POI", "WIKIDATA_HIST_1946")]
    sched_l = [r for r in rows if r[2] == "IRS_990_SCHED_L"]

    linked_aid = sum(float(r[11] or 0.0) for r in ngos)
    max_pay = max((float(r[10] or 0.0) for r in rows), default=0.0)
    yrs = [int(y) for r in rows for y in (r[8], r[9]) if y]
    yr_span = f"{min(yrs)}-{max(yrs)}" if yrs else "Active filings"

    # Compute deduplicated multi-year aggregate payments across all IRS Form 990 Part VII filings
    cand_eins = sorted({str(r[4]) for r in ngos if re.fullmatch(r"\d{9}", str(r[4] or ""))})
    pay_agg = get_person_payment_aggregate(
        clean_fl,
        middle_initial=str(rows[0][1]) if rows[0][1] else None,
        candidate_eins=cand_eins or None,
        parquet_root=parquet_root,
    )
    pay_by_ein = {o["ein"]: o for o in pay_agg.get("by_org", [])}
    agg_pay_total = float(pay_agg.get("total_reported_pay_usd") or 0.0)
    agg_direct = float(pay_agg.get("direct_org_pay_usd") or 0.0)
    agg_related = float(pay_agg.get("related_org_pay_usd") or 0.0)
    agg_other = float(pay_agg.get("other_benefits_usd") or 0.0)

    fec_hl = None
    fec_basis = ""
    if fec_rows:
        f = fec_rows[0]
        fec_basis = str(f[1] or "")
        fec_hl = _format_fec_highlight(
            total_usd=float(f[4] or 0.0),
            dem_usd=float(f[5] or 0.0),
            rep_usd=float(f[6] or 0.0),
            party_lean=f[7],
            super_pac_usd=float(f[8] or 0.0),
            super_pac_count=int(f[9] or 0),
            pac_usd=float(f[10] or 0.0),
            pac_count=int(f[11] or 0),
            min_cycle=f[2],
            max_cycle=f[3],
            super_pac_names=f[12],
            top_recipients=f[13],
        )

    ngo_bars = []
    max_aid = max((float(r[11] or 0.0) for r in ngos), default=1.0) or 1.0
    for r in ngos[:10]:
        ein_val = str(r[4]) if re.fullmatch(r"\d{9}", str(r[4] or "")) else None
        aid_v = float(r[11] or 0.0)
        p_info = pay_by_ein.get(ein_val or "")
        if p_info and p_info["org_reported_total_usd"] > 0:
            if p_info["direct_pay_usd"] > 0:
                pay_txt = f"Aggregate pay: {format_human_usd(p_info['org_reported_total_usd'])} ({p_info['years_count']} yrs)"
            else:
                pay_txt = f"$0 direct • {format_human_usd(p_info['related_pay_usd'] + p_info['other_comp_usd'])} via related org ({p_info['years_count']} yrs)"
        else:
            pay_txt = f"Pay: {format_human_usd(r[10])}" if float(r[10] or 0) > 0 else "Unpaid / Board"
        ngo_bars.append(
            {
                "label": _clean_org_display(r[5]),
                "value_usd": aid_v,
                "value_label": f"{format_human_usd(aid_v)} aid" if aid_v > 0 else "Non-USAID NGO",
                "pct": max(6, min(100, round(100.0 * aid_v / max_aid))) if aid_v > 0 else 8,
                "sub": f"{_clean_org_display(r[6]) or r[7]} ({r[8] or '?'}-{r[9] or '?'}) • {pay_txt}",
                "drill": {"kind": "org", "id": ein_val} if ein_val else None,
            }
        )

    sections: list[dict[str, Any]] = []
    if ngo_bars:
        sections.append({"title": "Connected Nonprofit Boards & C-Suite Roles (Click Any NGO to Inspect)", "kind": "bars", "items": ngo_bars})

    # Add year-by-year aggregate payment bars when compensation > 0
    paid_yr_rows = [y for y in pay_agg.get("by_year", []) if y["total_usd"] > 0]
    if paid_yr_rows:
        max_yp = max((y["total_usd"] for y in paid_yr_rows), default=1.0) or 1.0
        pay_bars = [
            {
                "label": f"Tax Year {y['tax_year']}",
                "value_usd": y["total_usd"],
                "value_label": y["total_label"],
                "pct": max(6, min(100, round(100.0 * y["total_usd"] / max_yp))),
                "sub": ", ".join(y["paying_orgs"]) or "IRS Form 990 Part VII",
            }
            for y in paid_yr_rows[:10]
        ]
        dedup_n = int(pay_agg.get("deduped_sister_filings_total") or 0)
        dedup_note = (
            f"Deduplicated across {dedup_n} overlapping sister-charity filings so related-org pay is counted once per year."
            if dedup_n > 0
            else "Sum of deduplicated annual direct pay, related-org pay, and other compensation reported on IRS Form 990 Part VII."
        )
        sections.append(
            {
                "title": f"Aggregate Reported Payments by Year ({format_human_usd(agg_pay_total)} Total)",
                "kind": "bars",
                "note": dedup_note,
                "items": pay_bars,
            }
        )

    other_items: list[dict[str, Any]] = []
    for r in companies[:6]:
        other_items.append({"name": _clean_org_display(r[5]), "role": f"Company ({r[2]}): {r[6]}", "years": f"{r[8] or ''}-{r[9] or ''}".strip("-"), "pay": format_human_usd(r[10]) if float(r[10] or 0) > 0 else "", "ties": "", "fec": ""})
    for r in lobbying[:6]:
        other_items.append({"name": _clean_org_display(r[5]), "role": f"Senate LDA Lobbying: {r[6]}", "years": f"{r[8] or ''}-{r[9] or ''}".strip("-"), "pay": format_human_usd(r[12]) if float(r[12] or 0) > 0 else "", "ties": "", "fec": ""})
    for r in govs[:6]:
        other_items.append({"name": _clean_org_display(r[5]), "role": f"Government / Historical: {r[6]}", "years": f"{r[8] or ''}-{r[9] or ''}".strip("-"), "pay": "", "ties": "", "fec": ""})
    for r in sched_l[:4]:
        other_items.append({"name": _clean_org_display(r[5]), "role": f"IRS Schedule L Insider Deal: {r[6]}", "years": f"{r[8] or ''}-{r[9] or ''}".strip("-"), "pay": format_human_usd(r[12]) if float(r[12] or 0) > 0 else "", "ties": "", "fec": ""})
    if other_items:
        sections.append({"title": "Company, Lobbying, Government & Insider-Deal Ties", "kind": "people", "items": other_items})

    notes: list[dict[str, str]] = []
    if fec_hl:
        fec_body = f"Individual FEC giving ({fec_basis.replace('_', ' ').lower()}): {fec_hl['headline']}."
        if fec_hl.get("pac_line"):
            fec_body += f" {fec_hl['pac_line']}."
        if fec_hl.get("top_recipients"):
            fec_body += f" Top recipients: {fec_hl['top_recipients']}."
        fec_body += " Note: these are individual personal contributions; 501(c)(3) charities cannot legally operate PACs."
        notes.append({"heading": "Corroborated Individual Political Giving (FEC 1980-2026)", "body": fec_body})

    notes.append(
        {
            "heading": "Reading Linked-Organization Totals",
            "body": f"The {format_human_usd(linked_aid)} figure represents the cumulative multi-decade federal aid received by all organizations where {disp_name} appeared in tax filings ({yr_span}), not personal compensation or single-term volume.",
        }
    )

    pay_sub_parts = []
    if agg_direct > 0:
        pay_sub_parts.append(f"{format_human_usd(agg_direct)} direct")
    if agg_related > 0:
        pay_sub_parts.append(f"{format_human_usd(agg_related)} related")
    if agg_other > 0:
        pay_sub_parts.append(f"{format_human_usd(agg_other)} benefits")
    pay_sub = " + ".join(pay_sub_parts) if pay_sub_parts else "IRS Part VII"

    metrics = [
        {"label": "Aggregate Reported Pay", "value": format_human_usd(agg_pay_total) if agg_pay_total > 0 else (format_human_usd(max_pay) if max_pay > 0 else "Unpaid / Board"), "sub": f"{pay_sub} ({pay_agg.get('paid_years_count', 0)} paid yrs)" if agg_pay_total > 0 else "IRS Part VII / FFATA"},
        {"label": "Connected NGOs", "value": str(len(ngos)), "sub": f"Active {yr_span}"},
        {"label": "Linked Orgs' Cumulative Aid", "value": format_human_usd(linked_aid), "sub": "Multi-decade org total"},
    ]
    if fec_hl:
        metrics.append({"label": "Individual FEC Giving", "value": format_human_usd(fec_hl["total_usd"]), "sub": fec_hl["party_label"]})

    return {
        "kind": "person",
        "id": clean_fl,
        "kicker": "Local Leadership Profile • 9 Public Ledgers + FEC",
        "headline": f"{disp_name}: {len(ngos)} Nonprofit Role{'s' if len(ngos) != 1 else ''}, {len(companies)} Company, {len(lobbying)} Lobbying & {len(govs)} Gov Tie{'s' if len(govs) != 1 else ''}",
        "lede": f"Cross-sectioning IRS Form 990 rosters, federal FFATA filings, state corporate registries, Senate LDA lobbying disclosures, government appointments, and corroborated individual FEC records for {disp_name}.",
        "metrics": metrics,
        "sections": sections,
        "journalist_notes": notes,
        "actions": [
            {"label": "Open Top-Down Breakout (Ground Zero) ↓", "action": "person_breakout", "id": clean_fl},
        ],
    }


def _drill_kpi(kpi_id: str, *, parquet_root: Path) -> dict[str, Any]:
    """Open an investigative breakdown behind any of the 4 top headline KPI cards."""
    key = str(kpi_id or "").strip().lower()
    norm_dir = parquet_root / "normalized"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    unm_p = norm_dir / "redacted_award_unmasking.parquet"

    with memory_duckdb() as conn:
        if key == "unmasked" and unm_p.exists():
            all_rows = conn.execute(
                f"""
                SELECT unmask_method, COUNT(*), SUM(net_obligated_const_2026)
                FROM read_parquet('{_esc(unm_p)}')
                WHERE unmask_method <> 'STILL_REDACTED'
                GROUP BY 1 ORDER BY 3 DESC
                """
            ).fetchall()
            tot_u = sum(float(r[2] or 0.0) for r in all_rows)
            tot_awds = sum(int(r[1] or 0) for r in all_rows)
            rows = all_rows[:8]
            max_u = max((float(r[2] or 0.0) for r in rows), default=1.0) or 1.0
            _UNMASK_LABELS = {
                "SAME_AWARD_UNMASKED_MOD": "Earlier Unmasked Filing for the Same Award",
                "FOREIGN_ASSISTANCE_EXACT_CODE": "ForeignAssistance.gov Official Match",
                "IATI_PARTICIPATING_ORG_EXACT": "International Aid Registry (IATI)",
                "IATI_REVERSE_PROVIDER_ACT_ID": "International Aid Co-Reporter",
                "PARENT_IDV_UNAMBIGUOUS": "Parent Umbrella Contract Match",
                "FA_IATI_PARENT_IDV_UNAMBIGUOUS": "Parent Umbrella Contract (Cross-Registry)",
                "SIBLING_ORDER_PARENT_IDV_UNAMBIGUOUS": "Sister Order Under Same Umbrella Contract",
                "FSRS_SUBAWARD_PRIME": "Federal Sub-Grant Ledger Match",
                "FAC_PASSTHROUGH_EXACT_CODE": "Independent Federal Grant Audit Match",
                "STATE_IO_ASSESSED_CONTRIBUTION": "State Dept. UN Membership Dues Record",
                "ALL_MOD_DESCRIPTION_EXPLICIT": "Named Inside Official Award Text",
                "AWARD_DESCRIPTION_EXPLICIT": "Named Inside Official Award Text",
                "USASPENDING_API_EXPLICIT": "Official Federal Award Record",
                "OCHA_FTS_TXN_1TO1": "UN Humanitarian Aid Tracker Match",
                "FA_EXACT_DOLLAR_1TO1": "ForeignAssistance.gov Exact Dollar Match",
            }
            bars = [
                {
                    "label": _UNMASK_LABELS.get(str(r[0]), "Official Public Cross-Check"),
                    "value_usd": float(r[2] or 0.0),
                    "value_label": format_human_usd(r[2]),
                    "pct": max(4, min(100, round(100.0 * float(r[2] or 0.0) / max_u))),
                    "sub": f"{int(r[1]):,} previously masked awards",
                }
                for r in rows
            ]
            return {
                "kind": "kpi",
                "id": "unmasked",
                "kicker": "Deterministic Cross-Record Unmasking",
                "headline": f"How Public Cross-Records Unmasked {format_human_usd(tot_u)} Hidden Behind 'Redacted' Labels",
                "lede": "Over $84 Billion in USAspending awards list 'Miscellaneous Foreign Awardees' or 'Undisclosed U.S. Recipients.' Exact award-code joins against State IO assessments, ForeignAssistance.gov, Federal Single Audits, IATI, and parent contracts recover 60.6% without a single FOIA request.",
                "metrics": [
                    {"label": "Unmasked (2026 USD)", "value": format_human_usd(tot_u), "sub": "60.6% of redacted dollars"},
                    {"label": "Unmasked Awards", "value": f"{tot_awds:,}", "sub": "Deterministic exact joins"},
                    {"label": "FOIA Queue ($10M+)", "value": "261 awards", "sub": "$14.3B still unattributed"},
                ],
                "sections": [{"title": "Recovery Breakdown by Official Source Ledger", "kind": "bars", "items": bars}],
                "journalist_notes": [
                    {"heading": "Why Awards Appear Redacted", "body": "Many large awards were masked only on routine administrative closeout mods while remaining publicly named in sibling federal Single Audits, UN OCHA FTS, or ForeignAssistance.gov."}
                ],
                "actions": [{"label": "Browse All Unmasked Recipients", "action": "detector", "id": "UNMASKED_REDACTED"}],
            }

        # Default KPI drilldown: total foreign-aid lake breakdown by entity class & agency
        if sa_p.exists() and ch_p.exists() and cw_p.exists():
            cls_rows = conn.execute(
                f"""
                WITH awds AS (
                    SELECT UPPER(recipient_uei) AS uei, awarding_agency_code, recipient_name_norm,
                           net_obligated, cumulative_outlays, net_obligated_const_2026
                    FROM read_parquet('{_esc(sa_p)}')
                    UNION ALL
                    SELECT UPPER(recipient_uei) AS uei, awarding_agency_code, recipient_name_norm,
                           net_obligated, cumulative_outlays, net_obligated_const_2026
                    FROM read_parquet('{_esc(ch_p)}')
                ),
                cw AS (SELECT UPPER(uei) AS uei, MAX(entity_class) AS ecls FROM read_parquet('{_esc(cw_p)}') WHERE uei IS NOT NULL GROUP BY 1)
                SELECT CASE
                         WHEN UPPER(COALESCE(a.recipient_name_norm,'')) LIKE '%MISCELLANEOUS%' OR UPPER(COALESCE(a.recipient_name_norm,'')) LIKE '%UNDISCLOSED%' THEN 'Redacted / Undisclosed Buckets'
                         WHEN cw.ecls = 'FOREIGN_OR_MULTILATERAL' THEN 'UN, World Bank & Multilaterals'
                         WHEN cw.ecls = 'US_501C3' THEN 'U.S. Nonprofit Charities (501c3)'
                         WHEN cw.ecls = 'FOR_PROFIT' THEN 'For-Profit Contractors'
                         WHEN cw.ecls = 'UNIVERSITY_OR_GOV' THEN 'Universities & Government'
                         ELSE 'Other / Unclassified Recipients'
                       END AS grp,
                       COUNT(*), SUM(COALESCE(a.net_obligated, 0.0)), SUM(COALESCE(a.net_obligated_const_2026, 0.0))
                FROM awds a LEFT JOIN cw USING (uei)
                GROUP BY 1 ORDER BY 4 DESC
                """
            ).fetchall()
            max_v = max((float(r[3] or 0.0) for r in cls_rows), default=1.0) or 1.0
            bars = [
                {
                    "label": str(r[0]),
                    "value_usd": float(r[3] or 0.0),
                    "value_label": f"{format_human_usd(r[3])} (2026)",
                    "pct": max(4, min(100, round(100.0 * float(r[3] or 0.0) / max_v))),
                    "sub": f"Nominal: {format_human_usd(r[2])} • {int(r[1]):,} awards",
                }
                for r in cls_rows
            ]
            tot_nom = sum(float(r[2] or 0.0) for r in cls_rows)
            tot_26 = sum(float(r[3] or 0.0) for r in cls_rows)
            return {
                "kind": "kpi",
                "id": key or "total_aid",
                "kicker": "25-Year Archive Breakdown • FY2001-2026",
                "headline": f"Where {format_human_usd(tot_nom)} Nominal ({format_human_usd(tot_26)} in 2026 USD) Went by Recipient Type",
                "lede": "Cracking open a quarter-century of USAID (072), State Department (019), and DFC (077) prime awards shows how spending splits across multilateral banks/UN agencies, for-profit Beltway contractors, U.S. charities, and redacted buckets.",
                "metrics": [
                    {"label": "Total Nominal", "value": format_human_usd(tot_nom), "sub": "Exact USAspending dollars"},
                    {"label": "2026 CPI-Adjusted", "value": format_human_usd(tot_26), "sub": "Constant 2026 USD"},
                    {"label": "Total Awards", "value": f"{sum(int(r[1]) for r in cls_rows):,}", "sub": "Standalone + child orders"},
                ],
                "sections": [{"title": "Spending by Recipient Sector", "kind": "bars", "items": bars}],
                "journalist_notes": [
                    {"heading": "Anti-Double-Counting Safeguard", "body": "Parent IDV master contracts (MATOCs) are separated from exercised child task orders, removing $534.5 Billion in duplicate shared-ceiling totals before any chart or sum is computed."}
                ],
                "actions": [
                    {"label": "Inspect World Bank Split", "action": "drill", "drill": {"kind": "wb_bucket", "id": "ALL"}},
                    {"label": "Inspect Post-Coup & Sanctioned Zones", "action": "detector", "id": "REGIME_ZONES"},
                ],
            }

    return {"kind": "kpi", "id": key, "kicker": "Archive Summary", "headline": "Summary unavailable", "lede": "", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}


def _drill_address(addr_query: str, *, parquet_root: Path) -> dict[str, Any]:
    """Build a Wikipedia-style drilldown for a shared physical headquarters address (e.g. 44 Farnsworth St)."""
    q_up = re.sub(r"\s+", " ", str(addr_query or "").strip().upper())
    d10_p = parquet_root / "detector_leads" / "d10_co_located_hybrids_and_vendor_self_dealing_leads.parquet"
    norm_dir = parquet_root / "normalized"
    if not q_up or not d10_p.exists():
        return {
            "kind": "address",
            "id": addr_query,
            "kicker": "Shared Address Lookup",
            "headline": addr_query or "Address not found",
            "lede": "No co-located charity/for-profit cluster matched this street address.",
            "metrics": [],
            "sections": [],
            "journalist_notes": [],
            "actions": [],
        }

    # Normalize common street suffixes so "44 Farnsworth Street" matches "44 FARNSWORTH ST"
    q_stem = re.sub(r"\b(STREET|AVENUE|BOULEVARD|ROAD|DRIVE|SUITE)\b", lambda m: {
        "STREET": "ST", "AVENUE": "AVE", "BOULEVARD": "BLVD", "ROAD": "RD", "DRIVE": "DR", "SUITE": "STE"
    }[m.group(1)], q_up)

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT award_identifier, constant_dollars, status_flag, evidence_json
            FROM read_parquet('{_esc(d10_p)}')
            WHERE UPPER(award_identifier) LIKE ? OR UPPER(evidence_json) LIKE ?
            ORDER BY (award_identifier LIKE 'D10A_%') DESC, constant_dollars DESC NULLS LAST
            LIMIT 12
            """,
            [f"%{q_stem}%", f"%{q_stem}%"],
        ).fetchall()

        if not rows:
            return {
                "kind": "address",
                "id": addr_query,
                "kicker": "Shared Address Lookup",
                "headline": addr_query,
                "lede": "No co-located headquarters record matched this street address in our public filings.",
                "metrics": [],
                "sections": [],
                "journalist_notes": [],
                "actions": [],
            }

        primary_ev: dict[str, Any] = {}
        primary_usd = 0.0
        same_roof_loops: list[dict[str, Any]] = []
        for aid, usd, _sflag, ev_raw in rows:
            try:
                ev = json.loads(ev_raw) if ev_raw else {}
            except Exception:
                ev = {}
            if str(aid).startswith("D10A_") and not primary_ev:
                primary_ev = ev
                primary_usd = float(usd or 0.0)
            elif str(aid).startswith("D10B_"):
                same_roof_loops.append(ev)

        if not primary_ev:
            primary_ev = json.loads(rows[0][3]) if rows[0][3] else {}
            primary_usd = float(rows[0][1] or 0.0)

        phy_norm = str(primary_ev.get("phy_addr_norm") or addr_query)
        addr_pretty = ", ".join(p.strip().title() if len(p.strip()) > 2 else p.strip().upper() for p in phy_norm.split("|") if p.strip())
        c3_eins = [str(e) for e in (primary_ev.get("c3_eins") or []) if e]
        c3_ueis = [str(u).upper() for u in (primary_ev.get("c3_ueis") or []) if u]
        fp_ueis = [str(u).upper() for u in (primary_ev.get("forprofit_ueis") or []) if u]
        all_ueis = sorted(set(c3_ueis + fp_ueis))

        # Resolve per-resident federal obligations and EINs
        resident_bars: list[dict[str, Any]] = []
        if all_ueis and (norm_dir / "awards_standalone.parquet").exists():
            uph = ", ".join("?" for _ in all_ueis)
            awd_by_u = dict(
                conn.execute(
                    f"""
                    WITH a AS (
                        SELECT UPPER(TRIM(recipient_uei)) AS u, COALESCE(net_obligated_const_2026, net_obligated, 0.0) AS ob
                        FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                        UNION ALL
                        SELECT UPPER(TRIM(recipient_uei)) AS u, COALESCE(net_obligated_const_2026, net_obligated, 0.0) AS ob
                        FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                    )
                    SELECT u, SUM(ob) FROM a GROUP BY 1
                    """,
                    all_ueis + all_ueis,
                ).fetchall()
            )
            cw_by_u = {
                str(u): (str(nm or u), str(e) if e else None, str(ec or ""))
                for u, nm, e, ec in conn.execute(
                    f"""
                    SELECT UPPER(TRIM(uei)), MAX(canonical_name_norm), MAX(ein), MAX(entity_class)
                    FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
                    WHERE UPPER(TRIM(uei)) IN ({uph})
                    GROUP BY 1
                    """,
                    all_ueis,
                ).fetchall()
            }
            max_u = max([float(v or 0.0) for v in awd_by_u.values()] + [1.0])
            for u in all_ueis:
                nm, ein_u, ecls = cw_by_u.get(u, (u, None, "FOR_PROFIT" if u in fp_ueis else "US_501C3"))
                ob_u = float(awd_by_u.get(u, 0.0) or 0.0)
                role_lbl = "For-Profit Company" if (u in fp_ueis or ecls == "FOR_PROFIT") else "Tax-Exempt Charity (501(c)(3))"
                resident_bars.append(
                    {
                        "label": _clean_org_display(nm),
                        "value_label": format_human_usd(ob_u) if ob_u >= 1000 else "Registered Co-Tenant",
                        "pct": round(100.0 * ob_u / max_u, 1) if ob_u > 0 else 12.0,
                        "sub": f"{role_lbl} · Click to inspect filings & awards",
                        "drill": {"kind": "org", "id": ein_u or u},
                    }
                )
            resident_bars.sort(key=lambda x: x["pct"], reverse=True)

    p7b_usd = float(primary_ev.get("cross_boundary_part7b_usd") or 0.0)
    sl_usd = float(primary_ev.get("cross_boundary_schedule_l_usd") or 0.0)
    sched_r = bool(primary_ev.get("schedule_r_disclosed_twin"))
    n_ents = int(primary_ev.get("distinct_uei_count") or len(resident_bars))

    metrics = [
        {"label": "Combined Federal Aid", "value": format_human_usd(primary_usd), "sub": "2026 USD across co-located entities"},
        {"label": "Entities Under One Roof", "value": str(n_ents), "sub": f"{len(c3_eins)} charity EINs + {len(fp_ueis)} for-profit UEIs"},
        {"label": "Cross-Boundary Contractor Pay", "value": format_human_usd(p7b_usd) if p7b_usd > 0 else "$0", "sub": "Form 990 Part VII-B payments"},
        {"label": "Disclosed Insider Deals", "value": format_human_usd(sl_usd) if sl_usd > 0 else "$0", "sub": f"Schedule L ({'Schedule R linked' if sched_r else 'No Schedule R link'})"},
    ]

    sections: list[dict[str, Any]] = []
    if resident_bars:
        sections.append(
            {
                "kind": "bars",
                "title": "Organizations Registered at This Street Address",
                "note": "Click any resident charity or for-profit company to open its full federal awards, tax filings, and leadership profile.",
                "items": resident_bars,
            }
        )
    if same_roof_loops:
        loop_bars = [
            {
                "label": f"{_clean_org_display(str(lp.get('prime_name') or ''))} → {_clean_org_display(str(lp.get('subawardee_name') or ''))}",
                "value_label": format_human_usd(float(lp.get("same_roof_subaward_const_2026_usd") or lp.get("same_roof_subaward_usd") or 0.0)),
                "pct": 100.0,
                "sub": f"{int(lp.get('same_roof_txns') or 0)} same-address sub-awards reported in FSRS",
                "drill": {"kind": "org", "id": str(lp.get("prime_uei") or "")},
            }
            for lp in same_roof_loops[:5]
        ]
        sections.append(
            {
                "kind": "bars",
                "title": "Same-Roof Sub-Awards Between Neighbors",
                "note": "Federal sub-awards routed from one entity at this address to another entity registered under the exact same roof.",
                "items": loop_bars,
            }
        )

    maps_q = urllib.parse.quote_plus(addr_pretty)
    return {
        "kind": "address",
        "id": phy_norm,
        "kicker": "Shared Headquarters Investigation",
        "headline": addr_pretty,
        "lede": (
            f"Public SAM.gov and IRS filings place {n_ents} distinct organizations at {addr_pretty}, spanning both "
            f"tax-exempt charities and private for-profit firms with {format_human_usd(primary_usd)} in combined federal awards."
        ),
        "metrics": metrics,
        "sections": sections,
        "journalist_notes": [
            {
                "heading": "Related-Entity Disclosure",
                "body": f"Schedule R related-entity disclosure across this roof: {'Yes (disclosed as affiliated)' if sched_r else 'Not disclosed on Schedule R'}.",
            },
            {
                "heading": "What to Check Next",
                "body": "Click any resident organization above to compare federal grant inflows against Part VII-B contractor payments and Schedule L insider transactions.",
            },
        ],
        "actions": [
            {"label": "Inspect Building on Google Maps ↗", "url": f"https://www.google.com/maps/search/?api=1&query={maps_q}"},
        ],
    }


def _drill_award(award_id: str, *, parquet_root: Path) -> dict[str, Any]:
    """Build a Wikipedia-style drilldown for any specific federal grant or contract ID."""
    aid = str(award_id or "").strip()
    norm_dir = parquet_root / "normalized"
    if not aid or not (norm_dir / "awards_standalone.parquet").exists():
        return {"kind": "award", "id": aid, "kicker": "Federal Award", "headline": aid, "lede": "Award record not found.", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}

    with memory_duckdb() as conn:
        row = conn.execute(
            f"""
            WITH all_a AS (
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_agency_code,
                       pop_country_code, first_action_date, latest_action_date,
                       COALESCE(net_obligated, 0.0) AS ob_nom,
                       COALESCE(net_obligated_const_2026, 0.0) AS ob_2026,
                       COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl,
                       COALESCE(max_ceiling_value, 0.0) AS ceil_usd,
                       award_description
                FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                WHERE generated_unique_award_id = ?
                UNION ALL
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_agency_code,
                       pop_country_code, first_action_date, latest_action_date,
                       COALESCE(net_obligated, 0.0) AS ob_nom,
                       COALESCE(net_obligated_const_2026, 0.0) AS ob_2026,
                       COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl,
                       COALESCE(max_ceiling_value, 0.0) AS ceil_usd,
                       award_description
                FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                WHERE generated_unique_award_id = ?
            )
            SELECT * FROM all_a LIMIT 1
            """,
            [aid, aid],
        ).fetchone()
        doge_r = None
        doge_p = norm_dir / "bridge_doge_to_usaspending.parquet"
        if doge_p.exists():
            doge_r = conn.execute(
                f"SELECT COALESCE(claimed_savings, 0.0) FROM read_parquet('{_esc(doge_p)}') WHERE generated_unique_award_id = ? LIMIT 1",
                [aid],
            ).fetchone()
        cw_ein = None
        if row and row[1]:
            er = conn.execute(
                f"SELECT MAX(ein), MAX(canonical_name_norm) FROM read_parquet('{_esc(norm_dir / 'entity_crosswalk.parquet')}') WHERE UPPER(TRIM(uei)) = UPPER(TRIM(?))",
                [str(row[1])],
            ).fetchone()
            if er:
                cw_ein = er[0]

    if not row:
        return {
            "kind": "award",
            "id": aid,
            "kicker": "Federal Award Lookup",
            "headline": aid,
            "lede": "This award ID was not found in our normalized USAID/State/DFC table, but you can verify it directly on USAspending.gov.",
            "metrics": [],
            "sections": [],
            "journalist_notes": [],
            "actions": [{"label": f"Verify {aid} on USAspending.gov ↗", "url": f"https://www.usaspending.gov/award/{aid}"}],
        }

    _id, uei, rnm, agc, ctry, fdt, ldt, ob_nom, ob_2026, outl, ceil_usd, desc = row
    ag_map = {"072": "USAID", "019": "U.S. State Dept.", "077": "U.S. Development Finance Corp."}
    ag_name = ag_map.get(str(agc or ""), f"Agency {agc}")
    rec_clean = _clean_org_display(str(rnm or uei or "Recipient"))
    claimed = float(doge_r[0]) if doge_r and doge_r[0] else 0.0
    unspent = max(0.0, float(ob_nom) - float(outl))

    metrics = [
        {"label": "Promised (Signed)", "value": format_human_usd(float(ob_nom)), "sub": f"{format_human_usd(float(ob_2026))} in 2026 USD"},
        {"label": "Cash Paid Out", "value": format_human_usd(float(outl)), "sub": f"Unspent balance: {format_human_usd(unspent)}"},
        {"label": "Maximum Credit Limit", "value": format_human_usd(float(ceil_usd)) if float(ceil_usd) > 0 else "Grant (No Cap)", "sub": f"Active {str(fdt or '')[:10]} to {str(ldt or '')[:10]}"},
    ]
    if claimed > 0:
        metrics.append({"label": "2025 Reported Cut", "value": format_human_usd(claimed), "sub": "Compare against Unspent Balance above"})

    sections: list[dict[str, Any]] = [
        {
            "kind": "bars",
            "title": "Recipient Organization",
            "note": "Click the recipient below to explore all of its federal awards, tax filings, and related entities.",
            "items": [
                {
                    "label": rec_clean,
                    "value_label": format_human_usd(float(ob_nom)),
                    "pct": 100.0,
                    "sub": f"{ag_name} · Performance country: {ctry or 'Not listed'}",
                    "drill": {"kind": "org", "id": str(cw_ein or uei or rec_clean)},
                }
            ],
        }
    ]

    return {
        "kind": "award",
        "id": aid,
        "kicker": f"{ag_name} Federal Award Record",
        "headline": f"{rec_clean}: {aid}",
        "lede": str(desc or f"{ag_name} award to {rec_clean} active from {fdt or 'N/A'} through {ldt or 'N/A'}.").strip(),
        "metrics": metrics,
        "sections": sections,
        "journalist_notes": [
            {
                "heading": "How to Verify Savings Claims",
                "body": "Compare Cash Paid Out against Promised (Signed) and Maximum Credit Limit to verify whether any reported cancellation saved real cash or trimmed an unused spending cap.",
            }
        ],
        "actions": [{"label": f"Verify {aid} on USAspending.gov ↗", "url": f"https://www.usaspending.gov/award/{aid}"}],
    }


def get_investigative_drilldown(
    kind: str,
    target_id: str,
    *,
    include_stage1c: bool = False,
    parquet_root: Path = PARQUET_DIR,
    artifacts_root: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Dispatch any UI click to a live, investigative-journalism drilldown payload."""
    _ = artifacts_root  # reserved for future dossier deep links
    k = str(kind or "").strip().lower()
    if k == "org":
        return _drill_org(target_id, include_stage1c=include_stage1c, parquet_root=parquet_root)
    if k == "address":
        return _drill_address(target_id, parquet_root=parquet_root)
    if k == "award":
        return _drill_award(target_id, parquet_root=parquet_root)
    if k == "wb_bucket":
        return _drill_wb_bucket(target_id, parquet_root=parquet_root)
    if k == "year":
        return _drill_year(target_id, parquet_root=parquet_root)
    if k == "zone":
        return _drill_zone(target_id, parquet_root=parquet_root)
    if k == "person":
        if not include_stage1c:
            return {"error": "forbidden", "headline": "Loopback required"}
        return _drill_person(target_id, parquet_root=parquet_root)
    if k == "kpi":
        return _drill_kpi(target_id, parquet_root=parquet_root)
    return {"kind": k, "id": target_id, "kicker": "Unknown", "headline": "Unsupported drilldown type", "lede": "", "metrics": [], "sections": [], "journalist_notes": [], "actions": []}
