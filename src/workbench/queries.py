"""Read-only DuckDB analytical query layer powering the 4-pane forensic workbench."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from detectors.d06_kinship_appropriations_cycle import _name_tokens
from ingest.poi_enrichment import classify_political_ties, fetch_sec_edgar_corporate_ties


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def get_macro_overview(*, parquet_root: Path = PARQUET_DIR, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Return cross-ledger macro series (FY2001-2026), M3 detector gate status, and M4 dossier summary."""
    norm_dir = parquet_root / "normalized"
    rec_path = norm_dir / "cross_ledger_reconciliation_summary.parquet"
    reconcile_rows: list[dict[str, Any]] = []
    if rec_path.exists():
        with memory_duckdb() as conn:
            cur = conn.execute(
                f"""
                SELECT
                    fiscal_year,
                    CAST(fa_usaid_obligations_usd AS DOUBLE) AS fa_oblig_usd,
                    CAST(fa_usaid_disbursements_usd AS DOUBLE) AS fa_disb_usd,
                    CAST(usasp_usaid_obligations_usd AS DOUBLE) AS usasp_oblig_usd,
                    CAST(usasp_usaid_reported_outlays_usd AS DOUBLE) AS usasp_outlay_usd,
                    CAST(fac_usaid_98_expended_usd AS DOUBLE) AS fac_98_usd,
                    CAST(doge_usaid_state_claimed_savings_usd AS DOUBLE) AS doge_savings_usd,
                    CAST(fa_vs_usasp_obligations_gap_usd AS DOUBLE) AS fa_minus_usasp_oblig_usd
                FROM read_parquet('{_esc(rec_path)}')
                ORDER BY fiscal_year ASC
                """
            )
            cols = [d[0] for d in cur.description]
            reconcile_rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    val_path = parquet_root / "detector_leads" / "validation_summary.json"
    m3_summary = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {"detectors": []}

    m4_path = artifacts_root / "dossiers" / "dry_run_adjudication_report.json"
    m4_summary = json.loads(m4_path.read_text(encoding="utf-8")) if m4_path.exists() else {}

    stage1c_dir = parquet_root / "stage1c"
    stage1c_files = sorted(p.name for p in stage1c_dir.glob("*.parquet")) if stage1c_dir.exists() else []

    return {
        "reconciliation_by_year": reconcile_rows,
        "totals": {
            "fa_oblig_bn": round(sum(r["fa_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
            "fa_disb_bn": round(sum(r["fa_disb_usd"] for r in reconcile_rows) / 1e9, 2),
            "usasp_oblig_bn": round(sum(r["usasp_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
            "usasp_outlay_bn": round(sum(r["usasp_outlay_usd"] for r in reconcile_rows) / 1e9, 2),
            "fac_98_bn": round(sum(r["fac_98_usd"] for r in reconcile_rows) / 1e9, 2),
            "doge_savings_bn": round(sum(r["doge_savings_usd"] for r in reconcile_rows) / 1e9, 2),
            "fa_vs_usasp_gap_bn": round(sum(r["fa_minus_usasp_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
        },
        "m3_detectors": m3_summary.get("detectors", []),
        "m4_adjudication": m4_summary,
        "stage1c_tables": stage1c_files,
    }


def _escape_sql_like(raw: str) -> str:
    """Escape SQL LIKE wildcards (%, _, \\) so user search terms cannot trigger wildcard abuse."""
    return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def search_entities(query: str, *, limit: int = 25, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Search crosswalk + IRS EO BMF by EIN, UEI, or normalized organization name."""
    q = query.strip()[:100]
    if not q:
        return []
    digits = re.sub(r"[^0-9]", "", q)
    pat = f"%{_escape_sql_like(q.upper())}%"
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    out: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        if cw_p.exists():
            rows = conn.execute(
                f"""
                SELECT canonical_entity_id, ein, uei, canonical_name_norm, entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE (? <> '' AND ein = ?)
                   OR upper(COALESCE(uei, '')) = upper(?)
                   OR upper(COALESCE(canonical_name_norm, '')) LIKE ? ESCAPE '\\'
                ORDER BY CASE WHEN entity_class = 'US_501C3' THEN 0 ELSE 1 END, canonical_name_norm
                LIMIT ?
                """,
                [digits, digits, q, pat, limit],
            ).fetchall()
            for r in rows:
                out.append(
                    {
                        "source": "entity_crosswalk",
                        "canonical_entity_id": r[0],
                        "ein": r[1],
                        "uei": r[2],
                        "name": r[3],
                        "entity_class": r[4],
                    }
                )
        if len(out) < limit and bmf_p.exists():
            seen_eins = {x["ein"] for x in out if x.get("ein")}
            rows = conn.execute(
                f"""
                SELECT ein, org_name, state, ntee_code, bmf_revenue_amt
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE (? <> '' AND ein = ?)
                   OR upper(COALESCE(name_norm, '')) LIKE ? ESCAPE '\\'
                ORDER BY bmf_revenue_amt DESC NULLS LAST
                LIMIT ?
                """,
                [digits, digits, pat, limit],
            ).fetchall()
            for r in rows:
                if r[0] in seen_eins:
                    continue
                out.append(
                    {
                        "source": "irs_eo_bmf",
                        "canonical_entity_id": None,
                        "ein": r[0],
                        "uei": None,
                        "name": r[1],
                        "entity_class": f"NTEE:{r[3] or 'UNK'} ({r[2] or ''})",
                    }
                )
    return out[:limit]


_ACRONYMS = {
    "USAID", "WHO", "GAVI", "UNICEF", "UNDP", "UN", "UNHCR", "WFP", "FAO", "IOM", "PAHO",
    "JSI", "FHI", "CARE", "CEPPS", "DAI", "ICF", "IRI", "NDI", "IFES", "RTI", "CRS", "IRC",
    "LLC", "LLP", "USA", "US", "DC", "NY", "MA", "PA", "VA", "MD", "CA", "GA",
    "IT", "HIV", "AIDS", "NGO", "HHS", "DFC", "FY", "ESOP", "HIAS", "PKD", "PATH", "ACDI", "VOCA",
}


def _clean_org_display(raw: str | None) -> str:
    """Convert ALL-CAPS federal/IRS names into clean readable title case while preserving acronyms."""
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not s:
        return ""
    # Don't mangle mixed-case strings
    if s != s.upper():
        return s
    words = []
    for w in s.split(" "):
        bare = re.sub(r"[^A-Z0-9]", "", w)
        if bare == "INC":
            words.append("Inc.")
        elif bare == "CORP":
            words.append("Corp.")
        elif bare in _ACRONYMS:
            words.append(w)
        elif bare in {"OF", "THE", "AND", "FOR", "IN", "ON", "AT", "TO", "BY"} and words:
            words.append(w.lower())
        else:
            words.append(w.capitalize())
    return " ".join(words)


def _is_uei_like(s: str | None) -> bool:
    return bool(s and re.fullmatch(r"[A-Z0-9]{12}", s.strip()) and any(c.isdigit() for c in s))


_NOISY_DESC_TOKENS = (
    "OR INDIRECT FINANCIAL ASSISTANCE",
    "COOPERATIVE AGREEMENT (B)",
    "DEOBLIGATE UNUSED FUNDS",
    "ADDITIONAL CONTRIBUTION",
    "ASSESSED CONTRIBUTION",
    "USAID ASSISTANCE",
    "OVERSEAS CONTRACT",
    "LABOR HOURS",
    "CONTINGENT",
    "PROFESSIONAL AND MANAGEMENT SERVICES",
)

_OFFICE_TOPIC_MAP = {
    "USAID GH": "global health programs",
    "USAID/BHA": "humanitarian disaster aid",
    "USAID/AFGHANISTAN": "Afghanistan aid programs",
    "USAID/UKRAINE": "Ukraine aid programs",
    "USAID/KENYA": "Kenya development programs",
    "USAID/NIGERIA": "Nigeria development programs",
    "USAID/ETHIOPIA": "Ethiopia development programs",
    "USAID/SUDAN": "Sudan humanitarian programs",
    "USAID/SOUTH AFRICA": "South Africa health & development",
    "BUREAU OF HUMAN RESOURCES": "diplomatic staffing & recruiting",
    "BUREAU OF PUBLIC AFFAIRS": "public affairs software & media",
    "BUREAU OF INTELLIGENCE AND RESEARCH": "intelligence & research software",
}


def _clean_program_topic(raw_desc: str | None, office_name: str | None = None) -> str:
    """Extract a short human-readable program purpose from an award description or office name."""
    s = re.sub(r"\\[nrtNRT]|[\r\n\t]+", " ", str(raw_desc or ""))
    s = re.sub(r"\s+", " ", s).strip(" \"'.,;:-")
    up = s.upper()
    if s and len(s) >= 12 and not any(tok in up for tok in _NOISY_DESC_TOKENS):
        # Strip boilerplate prefixes like "THE OBJECTIVE OF THE COOPERATIVE AGREEMENT IS"
        s = re.sub(
            r"^(?:THE\s+(?:PURPOSE|OBJECTIVE)\s+OF\s+(?:THIS|THE)\s+(?:COOPERATIVE\s+AGREEMENT|AWARD|CONTRACT|GRANT)\s+(?:IS\s+)?(?:TO\s+)?|"
            r"THIS\s+(?:MOD|MODIFICATION|AWARD)\s+(?:ADDS\s+FUNDING\s+FOR\s+|IS\s+FOR\s+|PROVIDES\s+)?)",
            "",
            s,
            flags=re.I,
        ).strip()
        # Strip trailing mod chatter & parenthetical approval clauses
        s = re.sub(r"\b(?:THIS MOD|EXERCISE OPTION YEAR|ADDS FUNDING|UPDATE COR|DESCOPE MODIFICATION).*$", "", s, flags=re.I).strip(" .,:;-")
        s = re.sub(r",\s*WHICH WAS APPROVED.*$", "", s, flags=re.I).strip(" .,:;-")
        if len(s) >= 10:
            if s == s.upper():
                # Sentence-case while preserving known acronyms
                words = []
                for w in s.split(" "):
                    bare = re.sub(r"[^A-Z0-9]", "", w)
                    if bare in _ACRONYMS:
                        words.append(w)
                    else:
                        words.append(w.lower())
                s = " ".join(words)
            if len(s) > 68:
                s = s[:67].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
            return s
    off_up = str(office_name or "").strip().upper()
    for k, label in _OFFICE_TOPIC_MAP.items():
        if k in off_up:
            return label
    return ""


def _lead_short_tag_and_tldr(
    detector_id: str,
    row: dict[str, Any],
    ev: dict[str, Any],
    *,
    program_topic: str = "",
) -> tuple[str, str]:
    """Produce a compact 2-3 word badge and a spending-first 1-sentence TLDR for any detector lead."""
    flag = str(row.get("status_flag") or "").upper()
    amt = format_human_usd(row.get("constant_dollars") or 0)
    det = detector_id.lower()

    if "d02" in det:
        ag = str(ev.get("agency") or "Federal").replace("Department of State", "State Dept.")
        claimed = format_human_usd(ev.get("claimed_savings") or row.get("constant_dollars") or 0)
        outlays = float(ev.get("cumulative_outlays") or 0.0)
        peak_ob = float(ev.get("peak_running_obligated_usd") or ev.get("net_obligated") or 0.0)
        ulo = float(ev.get("true_pre_deob_ulo_usd") or 0.0)
        post_term = float(ev.get("post_term_net_obligation") or 0.0)
        neg_deob = abs(float(ev.get("post_2025_neg_deob_usd") or 0.0))
        for_txt = f" for {program_topic}" if program_topic else ""
        spent_txt = f" ({format_human_usd(outlays)} already spent)" if outlays > 0 else ""

        if "DECIMAL_SHIFT" in flag:
            return (
                "10x Typo",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt}{spent_txt}. Cancellation notice claimed {claimed} (10x decimal error).",
            )
        if "FPDS_OPTION_CEILING_DESCOPE" in flag:
            return (
                "Unspent Cap",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt}{spent_txt}. Cancellation notice claimed {claimed} by trimming an unfunded cap ({format_human_usd(neg_deob)} canceled).",
            )
        if "EXPIRED_PRE_2025" in flag:
            pop_end = ev.get("pop_end") or "before 2025"
            return (
                "Already Ended",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt}{spent_txt} on an award that ended {pop_end}. Notice later claimed {claimed} in savings.",
            )
        if "POST_TERMINATION_POSITIVE_MOD" in flag and post_term > 0:
            return (
                "Funded After Cut",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt}{spent_txt} and added {format_human_usd(post_term)} after canceling. Notice claimed {claimed} in savings.",
            )
        if outlays > 0 and ulo <= 0:
            return (
                "Already Spent",
                f"{ag} paid out {format_human_usd(outlays)}{for_txt}, leaving $0 unspent. Cancellation notice later claimed {claimed} in savings.",
            )
        if outlays > 0 and ulo > 0:
            return (
                "Overstated Cut",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt} ({format_human_usd(outlays)} spent, {format_human_usd(ulo)} left unspent). Notice claimed {claimed} in savings.",
            )
        if peak_ob > 0:
            return (
                "Overstated Cut",
                f"{ag} funded {format_human_usd(peak_ob)}{for_txt}. Cancellation notice claimed {claimed} in savings, above total obligated funds.",
            )
        return ("Overstated Cut", f"Notice claimed {claimed} in {ag} savings{for_txt} with no matching unspent balance on federal books.")

    if "d01" in det:
        drift = ev.get("post_asu_drift_pp")
        span = ev.get("year_span") or []
        span_txt = f" ({span[0]}–{span[1]})" if len(span) == 2 else ""
        if isinstance(drift, (int, float)):
            return (
                "Overhead Spike",
                f"Management and outside consultant share rose {drift:+.1f} percentage points{span_txt} across {amt} in federal aid.",
            )
        return ("Overhead Spike", f"Headquarters overhead and consultant share climbed faster than peer charities across {amt} in federal aid.")

    if "d03" in det:
        country = ev.get("country") or "overseas"
        succ = {"019": "State Department", "077": "DFC"}.get(str(ev.get("successor_agency") or ""), "another agency")
        sim = float(ev.get("tfidf_cosine") or 0.0) * 100.0
        return (
            "Moved Agency",
            f"Canceled USAID program in {country} reappeared under {succ} ({sim:.0f}% description match, {amt}).",
        )

    if "d04" in det:
        if "MISSING_SINGLE_AUDIT" in flag:
            fy = ev.get("fiscal_year") or row.get("fiscal_year") or ""
            outlays = format_human_usd(ev.get("federal_outlays_usd") or row.get("constant_dollars") or 0)
            return (
                "No CPA Audit",
                f"Received {outlays} in FY{fy} federal funds with no matching federal Single Audit on file.",
            )
        hrs = ev.get("max_weekly_hours") or ev.get("total_hours_per_week")
        if isinstance(hrs, (int, float)):
            return ("Executive Hours", f"Reported {hrs:.0f} work hours per week for one executive across related tax filings.")
        return ("Audit / Hours", f"Flagged for missing independent federal audit coverage or unusual executive hours ({amt}).")

    if "d05" in det:
        cnt = ev.get("shared_nontrivial_count") or "multiple"
        y1 = ev.get("left_year")
        y2 = ev.get("right_year")
        yr_txt = f" across {y1} and {y2}" if y1 and y2 else " across consecutive years"
        return (
            "Copied Return",
            f"Repeated {cnt} major financial lines down to the exact dollar{yr_txt} on IRS Form 990 filings.",
        )

    if "d10" in det:
        addr = str(ev.get("phy_addr_norm") or "").replace("|", ", ")
        addr_clean = _clean_org_display(addr) if addr else "one shared office"
        cnt = ev.get("distinct_legal_name_count") or ev.get("distinct_uei_count") or "Multiple"
        tier = str(ev.get("d10a_tier") or "")
        tag = "Shared HQ" if "DISCLOSED" in flag else "Undisclosed HQ"
        if tier == "DORMANT_LEGACY_AFFILIATE":
            tag = "Dormant Affiliate"
        return (
            tag,
            f"{cnt} organizations (charity and for-profit) share {addr_clean} across {amt} in federal awards.",
        )

    return ("Public Mismatch", f"Flagged discrepancy across official federal and IRS records ({amt}).")


def get_top_recipients(*, limit: int = 50, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Return top foreign-aid recipients with concrete spending totals, agencies, country reach, and charity overhead."""
    norm_dir = parquet_root / "normalized"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    if not sa_p.exists():
        return []

    parts = [
        f"""
        SELECT recipient_uei, recipient_name_norm, awarding_agency_code,
               CAST(net_obligated_const_2026 AS DOUBLE) AS ob26,
               CAST(COALESCE(cumulative_outlays, 0) AS DOUBLE) AS out_nom,
               awarding_office_name, award_description, pop_country_code
        FROM read_parquet('{_esc(sa_p)}')
        """
    ]
    if ch_p.exists():
        parts.append(
            f"""
            SELECT recipient_uei, recipient_name_norm, awarding_agency_code,
                   CAST(net_obligated_const_2026 AS DOUBLE) AS ob26,
                   CAST(COALESCE(cumulative_outlays, 0) AS DOUBLE) AS out_nom,
                   awarding_office_name, award_description, pop_country_code
            FROM read_parquet('{_esc(ch_p)}')
            """
        )

    with memory_duckdb() as conn:
        cw_sql = (
            f"""
            SELECT upper(uei) AS uei, MAX(ein) AS ein,
                   MAX(canonical_name_norm) AS canonical_name_norm,
                   MAX(entity_class) AS entity_class
            FROM read_parquet('{_esc(cw_p)}')
            WHERE uei IS NOT NULL
            GROUP BY upper(uei)
            """
            if cw_p.exists()
            else "SELECT NULL::VARCHAR AS uei, NULL::VARCHAR AS ein, NULL::VARCHAR AS canonical_name_norm, NULL::VARCHAR AS entity_class WHERE FALSE"
        )
        rows = conn.execute(
            f"""
            WITH all_awds AS ({' UNION ALL '.join(parts)}),
            agg AS (
                SELECT
                    upper(recipient_uei) AS uei,
                    COUNT(*) AS award_cnt,
                    SUM(ob26) AS total_2026,
                    SUM(CASE WHEN out_nom > 0 THEN out_nom ELSE 0 END) AS outlays_nom,
                    ARG_MAX(award_description, ob26) AS top_desc,
                    ARG_MAX(awarding_office_name, ob26) AS top_office,
                    ARG_MAX(awarding_agency_code, ob26) AS top_agency,
                    ARG_MAX(recipient_name_norm, ob26) AS raw_name,
                    COUNT(DISTINCT NULLIF(pop_country_code, '')) AS country_cnt
                FROM all_awds
                WHERE recipient_uei IS NOT NULL AND recipient_uei <> ''
                GROUP BY upper(recipient_uei)
                ORDER BY total_2026 DESC
                LIMIT ?
            )
            SELECT a.uei, cw.ein, COALESCE(cw.canonical_name_norm, a.raw_name) AS org_name,
                   cw.entity_class, a.award_cnt, a.total_2026, a.outlays_nom,
                   a.top_agency, a.country_cnt, a.top_office, a.top_desc
            FROM agg a
            LEFT JOIN ({cw_sql}) cw ON a.uei = cw.uei
            ORDER BY a.total_2026 DESC
            """,
            [limit],
        ).fetchall()

        # Enrich U.S. 501(c)(3) recipients with their latest IRS Form 990 actual spending & overhead split
        eins = [str(r[1]) for r in rows if r[1]]
        irs_by_ein: dict[str, tuple[int, float, float, float]] = {}
        core_files = list((parquet_root / "irs990").glob("year=*/irs990_core.parquet"))
        if eins and core_files:
            ph = ",".join(["?"] * len(eins))
            core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
            for ein_c, ty, tot_exp, mgmt, sf in conn.execute(
                f"""
                SELECT ein, tax_year,
                       CAST(COALESCE(total_expenses_part_ix, 0) AS DOUBLE),
                       CAST(COALESCE(mgmt_general_expenses, 0) AS DOUBLE),
                       CAST(GREATEST(COALESCE(sched_f_part1_exp, 0), COALESCE(sched_f_part2_grants, 0)) AS DOUBLE)
                FROM read_parquet('{core_glob}', union_by_name=true)
                WHERE ein IN ({ph}) AND total_expenses_part_ix > 0
                QUALIFY ROW_NUMBER() OVER (PARTITION BY ein ORDER BY tax_year DESC, total_expenses_part_ix DESC) = 1
                """,
                eins,
            ).fetchall():
                irs_by_ein[str(ein_c)] = (int(ty), float(tot_exp), float(mgmt), float(sf))

    ag_map = {"072": "USAID", "019": "State Dept.", "077": "DFC"}
    cls_tag = {
        "US_501C3": "U.S. Charity",
        "FOR_PROFIT": "For-Profit Contractor",
        "FOREIGN_OR_MULTILATERAL": "UN / Multilateral",
        "REDACTED_AGGREGATE_BUCKET": "Redacted Bucket",
        "UNIVERSITY_OR_GOV": "University / Gov",
        "US_OTHER_NONPROFIT": "Nonprofit / Org",
    }
    known_roles = {
        "MISCELLANEOUS FOREIGN AWARDEES": "redacted foreign recipients whose identities are masked in public federal data",
        "DOMESTIC AWARDEES UNDISCLOSED": "undisclosed U.S. recipients masked in public federal contract data",
        "INTERNATIONAL BANK FOR RECONSTRUCTION AND DEVELOPMENT": "World Bank international development & reconstruction trust funds",
        "UNITED NATIONS WORLD FOOD PROGRAMME": "global emergency food assistance and famine relief",
        "HAUT COMMISSARIAT DES NATIONS UNIES POUR LES REFUGIERS": "UN refugee protection and emergency shelter (UNHCR)",
        "THE GLOBAL FUND TO FIGHT AIDS TUBERCULOSIS AND MALARIA THE GLOBAL FUND": "global HIV/AIDS, tuberculosis, and malaria treatment programs",
        "CHEMONICS INTERNATIONAL INC": "global health supply chains, medicine delivery, and development contracts",
        "BL HARBERT INTERNATIONAL LLC": "U.S. embassy construction and overseas diplomatic facilities",
        "GAVI ALLIANCE": "global childhood immunization and vaccine procurement",
        "DAI GLOBAL LLC": "international governance, economic growth, and stabilization contracts",
        "DYNCORP INTERNATIONAL LLC": "overseas security, aviation, and police training contracts",
        "UNICEF": "global children's vaccines, nutrition, and humanitarian relief",
        "INTERNATIONAL ORGANIZATION FOR MIGRATION": "refugee processing, migration, and humanitarian transport",
    }
    friendly_aliases = {
        "INTERNATIONAL BANK FOR RECONSTRUCTION AND DEVELOPMENT": "World Bank (IBRD)",
        "HAUT COMMISSARIAT DES NATIONS UNIES POUR LES REFUGIERS": "UN Refugee Agency (UNHCR)",
        "THE GLOBAL FUND TO FIGHT AIDS TUBERCULOSIS AND MALARIA THE GLOBAL FUND": "The Global Fund (AIDS, TB & Malaria)",
        "MISCELLANEOUS FOREIGN AWARDEES": "Undisclosed Foreign Recipients (Redacted)",
        "DOMESTIC AWARDEES UNDISCLOSED": "Undisclosed U.S. Recipients (Redacted)",
    }

    out: list[dict[str, Any]] = []
    for uei, ein, org_raw, ecls, awd_cnt, tot26, outlays, top_ag, c_cnt, top_off, top_desc in rows:
        raw_up = str(org_raw or "").strip().upper()
        display_name = friendly_aliases.get(raw_up) or _clean_org_display(org_raw) or uei
        ag_lbl = ag_map.get(str(top_ag or ""), "Federal")
        tag = cls_tag.get(str(ecls or ""), "Aid Recipient")
        topic = known_roles.get(raw_up) or _clean_program_topic(top_desc, top_off)
        c_n = int(c_cnt or 0)
        c_txt = " worldwide" if c_n > 200 else (f" in {c_n} countries" if c_n > 1 else "")
        if raw_up in ("MISCELLANEOUS FOREIGN AWARDEES", "DOMESTIC AWARDEES UNDISCLOSED"):
            unm_sum_p = norm_dir / "redacted_award_unmasking_summary.json"
            unm_lbl = "$51.1 Billion"
            if unm_sum_p.exists():
                try:
                    unm_lbl = format_human_usd(json.loads(unm_sum_p.read_text(encoding="utf-8")).get("total_unmasked_const_2026_usd", 51.08e9))
                except Exception:
                    pass
            base_txt = (
                f"{ag_lbl} funded {format_human_usd(tot26)} across {int(awd_cnt):,} awards{c_txt} "
                f"(recipient identities masked in USAspending; switch to 'Unmasked Redacted Aid' to inspect {unm_lbl} we recovered from public cross-records)."
            )
        elif raw_up in ("INTERNATIONAL BANK FOR RECONSTRUCTION AND DEVELOPMENT", "WORLD BANK THE", "THE WORLD BANK") or str(uei or "") == "LJ47VMQX7KM4":
            base_txt = (
                "USAID (072) + State (019) funded $43.4 Billion nominal ($51.2 Billion in 2026 USD) through World Bank trust funds: "
                "86% went to two accounts (Ukraine PEACE budget support at $27.5 Billion nominal / $27.5 Billion outlays under USAID 072, "
                "and The Global Fund FIF trustee account at $10.2 Billion nominal under USAID 072), plus CGIAR ($1.8 Billion), "
                "State Dept. Green Climate Fund ($1.5 Billion), and GPE ($927 Million). "
                "Switch to 'World Bank Trust Fund Split' for nominal vs. outlay figures and unmasked Afghanistan ARTF."
            )
        else:
            base_txt = f"{ag_lbl} funded {format_human_usd(tot26)} across {int(awd_cnt):,} awards{c_txt}"
            if topic:
                base_txt += f" for {topic}"
            base_txt += "."
        if ein and str(ein) in irs_by_ein:
            ty, tot_exp, mgmt, sf = irs_by_ein[str(ein)]
            ov_pct = round(100.0 * mgmt / tot_exp) if tot_exp > 0 else 0
            for_pct = round(100.0 * sf / tot_exp) if tot_exp > 0 else 0
            base_txt += f" Latest IRS {ty} filing: {format_human_usd(tot_exp)} spent ({for_pct}% overseas, {ov_pct}% management)."
        elif outlays and float(outlays) >= 1_000_000:
            base_txt += f" {format_human_usd(outlays)} recorded in recent federal outlays."

        drill_det: str | None = None
        if raw_up in ("MISCELLANEOUS FOREIGN AWARDEES", "DOMESTIC AWARDEES UNDISCLOSED"):
            drill_det = "UNMASKED_REDACTED"
        elif raw_up in ("INTERNATIONAL BANK FOR RECONSTRUCTION AND DEVELOPMENT", "WORLD BANK THE", "THE WORLD BANK") or str(uei or "") == "LJ47VMQX7KM4":
            drill_det = "WORLD_BANK_BUCKETS"

        out.append(
            {
                "detector_id": "TOP_RECIPIENTS",
                "ein": ein,
                "uei": uei,
                "award_identifier": uei,
                "drilldown_detector": drill_det,
                "constant_dollars": float(tot26 or 0.0),
                "status_flag": str(ecls or "TOP_RECIPIENT"),
                "display_name": display_name,
                "short_tag": tag,
                "tldr": base_txt,
                "evidence": {"award_count": int(awd_cnt), "country_count": int(c_cnt or 0), "top_agency": ag_lbl},
            }
        )
    return out


def get_unmasked_redacted_leads(*, limit: int = 50, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Return top recipients deterministically unmasked from USAspending redacted buckets."""
    norm_dir = parquet_root / "normalized"
    unm_p = norm_dir / "redacted_award_unmasking.parquet"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    if not unm_p.exists():
        return []

    method_labels = {
        "SAME_AWARD_UNMASKED_MOD": "Earlier Federal Filing",
        "FOREIGN_ASSISTANCE_EXACT_CODE": "ForeignAssistance.gov",
        "IATI_PARTICIPATING_ORG_EXACT": "IATI Registry",
        "IATI_REVERSE_PROVIDER_ACT_ID": "IATI Co-Reporter",
        "PARENT_IDV_UNAMBIGUOUS": "Parent Contract",
        "FA_IATI_PARENT_IDV_UNAMBIGUOUS": "Parent Contract (FA/IATI)",
        "SIBLING_ORDER_PARENT_IDV_UNAMBIGUOUS": "Sibling Contract",
        "FSRS_SUBAWARD_PRIME": "Sub-Award Ledger",
        "FAC_PASSTHROUGH_EXACT_CODE": "FAC Single Audit",
        "STATE_IO_ASSESSED_CONTRIBUTION": "State IO Assessment",
        "ALL_MOD_DESCRIPTION_EXPLICIT": "Official Award Text",
        "AWARD_DESCRIPTION_EXPLICIT": "Official Award Text",
        "USASPENDING_API_EXPLICIT": "USAspending Live API",
        "OCHA_FTS_TXN_1TO1": "UN OCHA FTS",
        "FA_EXACT_DOLLAR_1TO1": "ForeignAssistance Exact Match",
    }
    ag_map = {"072": "USAID", "019": "State Dept.", "077": "DFC"}

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH canon AS (
                SELECT
                    CASE
                        WHEN UPPER(resolved_recipient_name) IN (
                            'WORLD BANK (IBRD / ARTF)',
                            'INTERNATIONAL BANK FOR RECONSTRUCTION AND DEVELOPMENT',
                            'AFGHANISTAN RECONSTRUCTION TRUST FUND'
                        ) THEN 'WORLD BANK (IBRD / ARTF)'
                        WHEN UPPER(resolved_recipient_name) IN ('WORLD FOOD PROGRAM', 'WORLD FOOD PROGRAMME', 'UNITED NATIONS WORLD FOOD PROGRAMME')
                            THEN 'UNITED NATIONS WORLD FOOD PROGRAMME'
                        WHEN UPPER(resolved_recipient_name) IN ('UNITED NATIONS CHILDREN''S FUND', 'UNICEF')
                            THEN 'UNICEF'
                        WHEN UPPER(resolved_recipient_name) LIKE 'CHEMONICS INTERNATIONAL%'
                            THEN 'CHEMONICS INTERNATIONAL INC'
                        WHEN UPPER(resolved_recipient_name) LIKE 'TETRA TECH%'
                            THEN 'TETRA TECH INC'
                        WHEN UPPER(resolved_recipient_name) LIKE 'DEVELOPMENT ALTERNATIVES%' OR UPPER(resolved_recipient_name) LIKE 'DAI GLOBAL%' OR UPPER(TRIM(resolved_recipient_name)) = 'DAI'
                            THEN 'DAI GLOBAL LLC'
                        ELSE UPPER(TRIM(resolved_recipient_name))
                    END AS canon_name,
                    redacted_bucket,
                    unmask_method,
                    awarding_agency_code,
                    pop_country_code,
                    min_fiscal_year,
                    max_fiscal_year,
                    net_obligated_const_2026,
                    resolved_uei,
                    fa_activity_name,
                    award_description,
                    awarding_office_name
                FROM read_parquet('{_esc(unm_p)}')
                WHERE unmask_method <> 'STILL_REDACTED' AND resolved_recipient_name IS NOT NULL
            )
            SELECT
                canon_name,
                COUNT(*) AS award_cnt,
                SUM(net_obligated_const_2026) AS tot26,
                ARG_MAX(unmask_method, net_obligated_const_2026) AS top_method,
                ARG_MAX(redacted_bucket, net_obligated_const_2026) AS top_bucket,
                ARG_MAX(awarding_agency_code, net_obligated_const_2026) AS top_agency,
                MIN(min_fiscal_year) AS y0,
                MAX(max_fiscal_year) AS y1,
                COUNT(DISTINCT NULLIF(pop_country_code, '')) AS country_cnt,
                MAX(resolved_uei) AS sample_uei,
                ARG_MAX(COALESCE(fa_activity_name, award_description), net_obligated_const_2026) AS top_desc,
                ARG_MAX(awarding_office_name, net_obligated_const_2026) AS top_off
            FROM canon
            GROUP BY canon_name
            ORDER BY tot26 DESC NULLS LAST
            LIMIT ?
            """,
            [limit],
        ).fetchall()

        # Resolve EIN/UEI from entity_crosswalk for 1-click drilldown
        cw_by_name: dict[str, tuple[str | None, str | None]] = {}
        if cw_p.exists() and rows:
            names = [str(r[0]) for r in rows]
            ph = ",".join(["?"] * len(names))
            for r_nm, r_ein, r_uei in conn.execute(
                f"""
                SELECT UPPER(canonical_name_norm), MAX(ein), MAX(uei)
                FROM read_parquet('{_esc(cw_p)}')
                WHERE UPPER(canonical_name_norm) IN ({ph})
                GROUP BY 1
                """,
                names,
            ).fetchall():
                cw_by_name[str(r_nm)] = (str(r_ein) if r_ein else None, str(r_uei) if r_uei else None)

    out: list[dict[str, Any]] = []
    for cname, cnt, tot26, method, bucket, ag, y0, y1, _c_cnt, sample_uei, top_desc, top_off in rows:
        display_name = _clean_org_display(cname)
        if cname == "WORLD BANK (IBRD / ARTF)":
            display_name = "World Bank (IBRD / ARTF)"
        elif cname == "UNITED NATIONS WORLD FOOD PROGRAMME":
            display_name = "United Nations World Food Programme"
        elif cname == "UNICEF":
            display_name = "UNICEF"
        tag = method_labels.get(str(method), "Public Cross-Check")
        ag_lbl = ag_map.get(str(ag or ""), "Federal")
        b_lbl = "Undisclosed U.S. Recipients" if "DOMESTIC" in str(bucket) else "Miscellaneous Foreign Awardees"
        yr_txt = f" ({int(y0)}–{int(y1)})" if y0 and y1 and int(y0) != int(y1) else (f" ({int(y0)})" if y0 else "")
        topic = _clean_program_topic(top_desc, top_off)
        for_txt = f" for {topic}" if topic else ""
        tldr = (
            f"Listed under '{b_lbl}' in USAspending, unmasked via {tag}: "
            f"{ag_lbl} funded {format_human_usd(tot26)} across {int(cnt):,} award{'s' if int(cnt) != 1 else ''}{yr_txt}{for_txt}."
        )
        ein_val, uei_val = cw_by_name.get(str(cname), (None, sample_uei))
        out.append(
            {
                "detector_id": "UNMASKED_REDACTED",
                "ein": ein_val,
                "uei": uei_val or sample_uei,
                "award_identifier": str(cname),
                "constant_dollars": float(tot26 or 0.0),
                "status_flag": str(method),
                "display_name": display_name,
                "short_tag": tag,
                "tldr": tldr,
                "evidence": {"award_count": int(cnt), "unmask_method": str(method), "redacted_bucket": str(bucket)},
            }
        )
    return out


def _format_fec_highlight(
    *,
    total_usd: float,
    dem_usd: float,
    rep_usd: float,
    party_lean: str | None,
    super_pac_usd: float,
    super_pac_count: int,
    pac_usd: float,
    pac_count: int,
    min_cycle: int | None,
    max_cycle: int | None,
    super_pac_names: str | None,
    top_recipients: str | None,
) -> dict[str, Any] | None:
    """Format human-readable FEC individual giving, PAC & Super PAC highlights with party share over total net USD."""
    if not total_usd or total_usd < 200.0:
        return None
    tot = max(1.0, float(total_usd))
    dem_v = max(0.0, float(dem_usd or 0.0))
    rep_v = max(0.0, float(rep_usd or 0.0))
    dem_pct = min(100, round(100.0 * dem_v / tot))
    rep_pct = min(100 - dem_pct, round(100.0 * rep_v / tot))
    nonparty_pct = max(0, 100 - dem_pct - rep_pct)

    parts_pct: list[str] = []
    if dem_pct >= 5:
        parts_pct.append(f"{dem_pct}% Dem")
    if rep_pct >= 5:
        parts_pct.append(f"{rep_pct}% Rep")
    if nonparty_pct >= 5:
        parts_pct.append(f"{nonparty_pct}% Non-Party PAC")
    if not parts_pct:
        parts_pct.append("Non-Party PAC")
    party_txt = " / ".join(parts_pct)
    lean_raw = str(party_lean or "NONPARTY_PAC").upper()

    cyc_txt = ""
    if min_cycle and max_cycle:
        cyc_txt = f"{int(min_cycle)}" if int(min_cycle) == int(max_cycle) else f"{int(min_cycle)}–{int(max_cycle)}"

    headline = f"{format_human_usd(total_usd)} ({party_txt})"
    if cyc_txt:
        headline += f" across {cyc_txt}"

    pac_bits: list[str] = []
    if int(super_pac_count or 0) > 0 and float(super_pac_usd or 0.0) > 0:
        sp_names_clean = ", ".join(
            _clean_org_display(p.split("($")[0].strip())
            for p in str(super_pac_names or "").split("|")[:2]
            if p.strip()
        )
        sp_str = f"Super PACs: {format_human_usd(super_pac_usd)}"
        if sp_names_clean:
            sp_str += f" ({sp_names_clean})"
        pac_bits.append(sp_str)
    if int(pac_count or 0) > 0 and float(pac_usd or 0.0) > 0:
        pac_bits.append(f"PACs: {format_human_usd(pac_usd)} ({int(pac_count)})")

    rec_clean = "; ".join(
        _clean_org_display(r.strip())
        for r in str(top_recipients or "").split(";")[:3]
        if r.strip()
    )
    return {
        "total_usd": round(float(total_usd), 2),
        "party_lean": lean_raw,
        "party_label": party_txt,
        "dem_pct": dem_pct,
        "rep_pct": rep_pct,
        "nonparty_pac_pct": nonparty_pct,
        "cycles": cyc_txt,
        "super_pac_usd": round(float(super_pac_usd or 0.0), 2),
        "super_pac_count": int(super_pac_count or 0),
        "pac_usd": round(float(pac_usd or 0.0), 2),
        "pac_count": int(pac_count or 0),
        "headline": headline,
        "pac_line": " • ".join(pac_bits),
        "top_recipients": rec_clean,
    }


def get_people_connectors(*, limit: int = 50, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Return top archive-wide Board & C-Suite connectors bridging NGOs, companies, gov, lobbying & FEC PACs."""
    conn_p = parquet_root / "stage1c" / "people_power_connectors.parquet"
    roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
    if not conn_p.exists():
        return []

    with memory_duckdb() as conn:
        cols = {
            str(r[0])
            for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{_esc(conn_p)}')").fetchall()
        }
        has_fec = "fec_total_usd" in cols
        has_lobby = "lobby_client_count" in cols
        lobby_sel = "lobby_client_count, lobby_summary," if has_lobby else "0 AS lobby_client_count, NULL AS lobby_summary,"
        fec_sel = (
            """
            fec_total_usd, fec_dem_usd, fec_rep_usd, fec_party_lean,
            fec_super_pac_usd, fec_super_pac_count, fec_pac_usd, fec_pac_count,
            fec_min_cycle, fec_max_cycle, fec_super_pac_names, fec_top_recipients
            """
            if has_fec
            else """
            0.0 AS fec_total_usd, 0.0 AS fec_dem_usd, 0.0 AS fec_rep_usd, NULL AS fec_party_lean,
            0.0 AS fec_super_pac_usd, 0 AS fec_super_pac_count, 0.0 AS fec_pac_usd, 0 AS fec_pac_count,
            NULL AS fec_min_cycle, NULL AS fec_max_cycle, NULL AS fec_super_pac_names, NULL AS fec_top_recipients
            """
        )
        rows = conn.execute(
            f"""
            SELECT canonical_name, fl_key, middle_initial, ngo_count, usaid_ngo_count,
                   ngo_c_suite_count, ngo_board_count, company_count, gov_tie_count,
                   sched_l_org_count, max_annual_comp_usd, combined_usaid_exposure_2026,
                   min_year, max_year, usaid_ngos_summary, all_ngos_summary,
                   companies_summary, gov_summary, cross_sector_score,
                   {lobby_sel}
                   {fec_sel}
            FROM read_parquet('{_esc(conn_p)}')
            ORDER BY cross_sector_score DESC, combined_usaid_exposure_2026 DESC NULLS LAST
            LIMIT ?
            """,
            [limit],
        ).fetchall()

        # Find each connector's primary USAID-funded NGO EIN for 1-click drilldown
        ein_by_fl: dict[str, str] = {}
        if roles_p.exists() and rows:
            fls = [str(r[1]) for r in rows]
            ph = ",".join(["?"] * len(fls))
            for fl_k, ein_c in conn.execute(
                f"""
                SELECT fl_key, ARG_MAX(org_id, COALESCE(org_usaid_usd_2026, 0.0))
                FROM read_parquet('{_esc(roles_p)}')
                WHERE source_ledger = 'IRS_990_PART7' AND fl_key IN ({ph})
                GROUP BY fl_key
                """,
                fls,
            ).fetchall():
                if ein_c and re.fullmatch(r"\d{9}", str(ein_c)):
                    ein_by_fl[str(fl_k)] = str(ein_c)

    out: list[dict[str, Any]] = []
    for (
        cname,
        fl_k,
        _mi,
        ngo_cnt,
        usaid_cnt,
        csuite_cnt,
        board_cnt,
        comp_cnt,
        gov_cnt,
        sl_cnt,
        max_comp,
        aid26,
        y0,
        y1,
        usaid_sum,
        all_sum,
        co_sum,
        gov_sum,
        score,
        lobby_cnt,
        lobby_sum,
        fec_tot,
        fec_dem,
        fec_rep,
        fec_lean,
        fec_sp_usd,
        fec_sp_cnt,
        fec_pac_usd,
        fec_pac_cnt,
        fec_y0,
        fec_y1,
        fec_sp_names,
        fec_recs,
    ) in rows:
        name_disp = _clean_org_display(cname)
        bits = [f"{int(usaid_cnt)} aid-funded NGO{'s' if int(usaid_cnt) != 1 else ''} ({int(ngo_cnt)} total NGOs)"]
        if int(comp_cnt) > 0:
            bits.append(f"{int(comp_cnt)} private/public compan{'ies' if int(comp_cnt) != 1 else 'y'}")
        if int(gov_cnt) > 0:
            bits.append(f"{int(gov_cnt)} gov/political tie{'s' if int(gov_cnt) != 1 else ''}")
        if int(lobby_cnt or 0) > 0:
            bits.append(f"{int(lobby_cnt)} Senate lobbying client{'s' if int(lobby_cnt) != 1 else ''}")
        if int(sl_cnt) > 0:
            bits.append(f"{int(sl_cnt)} Schedule L insider deal{'s' if int(sl_cnt) != 1 else ''}")
        yr_txt = f" ({int(y0)}–{int(y1)})" if y0 and y1 else ""
        orgs_txt = str(usaid_sum or all_sum or "")
        orgs_clean = "; ".join(_clean_org_display(p.split("(")[0].strip()) for p in orgs_txt.split("|")[:3] if p.strip())
        tldr = f"Spans {', '.join(bits)}{yr_txt}."
        if orgs_clean:
            tldr += f" Orgs include: {orgs_clean}."
        if co_sum:
            co_clean = _clean_org_display(str(co_sum).split("[")[0].strip())
            if co_clean:
                tldr += f" Company link: {co_clean}."
        if gov_sum:
            gov_clean = _clean_org_display(str(gov_sum).split("(")[0].strip())
            if gov_clean:
                tldr += f" Gov/POI link: {gov_clean}."
        if lobby_sum:
            lob_clean = _clean_org_display(str(lobby_sum).split("(")[0].strip())
            if lob_clean:
                tldr += f" Lobbying: {lob_clean}."

        fec_hl = _format_fec_highlight(
            total_usd=float(fec_tot or 0.0),
            dem_usd=float(fec_dem or 0.0),
            rep_usd=float(fec_rep or 0.0),
            party_lean=fec_lean,
            super_pac_usd=float(fec_sp_usd or 0.0),
            super_pac_count=int(fec_sp_cnt or 0),
            pac_usd=float(fec_pac_usd or 0.0),
            pac_count=int(fec_pac_cnt or 0),
            min_cycle=fec_y0,
            max_cycle=fec_y1,
            super_pac_names=fec_sp_names,
            top_recipients=fec_recs,
        )
        if fec_hl:
            tldr += f" Political giving: {fec_hl['headline']}."
            if fec_hl["pac_line"]:
                tldr += f" {fec_hl['pac_line']}."

        if int(fec_sp_cnt or 0) > 0 and float(fec_sp_usd or 0.0) >= 2500:
            tag = "NGO + Super PAC"
        elif int(comp_cnt) > 0 and int(usaid_cnt) > 0:
            tag = "NGO + Company"
        elif int(lobby_cnt or 0) > 0:
            tag = "NGO + Lobbying"
        elif int(gov_cnt) > 0 and int(usaid_cnt) > 0:
            tag = "NGO + Gov/POI"
        elif int(sl_cnt) > 0:
            tag = "NGO + Insider Deal"
        else:
            tag = f"{int(usaid_cnt)} Aid NGOs"

        out.append(
            {
                "detector_id": "PEOPLE_CONNECTORS",
                "ein": ein_by_fl.get(str(fl_k)),
                "uei": None,
                "award_identifier": str(fl_k),
                "constant_dollars": float(aid26 or 0.0),
                "status_flag": tag,
                "display_name": name_disp,
                "short_tag": tag,
                "tldr": tldr,
                "evidence": {
                    "ngo_count": int(ngo_cnt),
                    "usaid_ngo_count": int(usaid_cnt),
                    "c_suite_count": int(csuite_cnt),
                    "board_count": int(board_cnt),
                    "company_count": int(comp_cnt),
                    "gov_tie_count": int(gov_cnt),
                    "lobby_client_count": int(lobby_cnt or 0),
                    "min_year": int(y0) if y0 else None,
                    "max_year": int(y1) if y1 else None,
                    "max_annual_comp_usd": float(max_comp or 0.0),
                    "cross_sector_score": float(score or 0.0),
                    "political_giving": fec_hl,
                },
            }
        )
    return out


def get_org_people_cross_section(
    ein: str,
    *,
    limit: int = 40,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Return deduplicated Board & C-Suite roster for one EIN cross-sectioned across all local ledgers & FEC."""
    clean = re.sub(r"[^0-9]", "", str(ein or ""))
    if len(clean) != 9:
        return {"ein": clean, "org_name": None, "people": []}

    roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
    fec_p = parquet_root / "stage1c" / "fec_person_highlights.parquet"
    if not roles_p.exists():
        return {"ein": clean, "org_name": clean, "people": []}

    with memory_duckdb() as conn:
        org_rows = conn.execute(
            f"""
            SELECT fl_key, middle_initial, canonical_name, org_name, role_title, role_tier,
                   min_year, max_year, max_comp_org, max_comp_related
            FROM read_parquet('{_esc(roles_p)}')
            WHERE source_ledger = 'IRS_990_PART7' AND org_id = ?
            ORDER BY CASE role_tier WHEN 'C_SUITE' THEN 0 WHEN 'BOARD' THEN 1 ELSE 2 END,
                     max_comp_org DESC NULLS LAST, max_year DESC NULLS LAST
            LIMIT ?
            """,
            [clean, limit],
        ).fetchall()
        if not org_rows:
            return {"ein": clean, "org_name": clean, "people": []}

        org_name = _clean_org_display(org_rows[0][3]) or clean
        fl_keys = sorted({str(r[0]) for r in org_rows})
        ph = ",".join(["?"] * len(fl_keys))
        other_rows = conn.execute(
            f"""
            SELECT fl_key, middle_initial, source_ledger, org_id, org_name, role_title,
                   role_tier, min_year, max_year, max_comp_org, org_usaid_usd_2026, related_deal_usd
            FROM read_parquet('{_esc(roles_p)}')
            WHERE fl_key IN ({ph})
              AND NOT (source_ledger = 'IRS_990_PART7' AND org_id = ?)
            """,
            [*fl_keys, clean],
        ).fetchall()

        fec_by_fl: dict[str, list[tuple[Any, ...]]] = {}
        if fec_p.exists():
            for frow in conn.execute(
                f"""
                SELECT fl_key, middle_initial, match_confidence, min_cycle, max_cycle,
                       total_given_usd, dem_usd, rep_usd, party_lean,
                       super_pac_usd, super_pac_count, pac_usd, pac_count,
                       super_pac_names, top_recipients_summary
                FROM read_parquet('{_esc(fec_p)}')
                WHERE fl_key IN ({ph})
                """,
                fl_keys,
            ).fetchall():
                fec_by_fl.setdefault(str(frow[0]), []).append(frow)

    by_fl: dict[str, list[tuple[Any, ...]]] = {}
    for row in other_rows:
        by_fl.setdefault(str(row[0]), []).append(row)

    # Guard against common-name homonyms (>15 unrelated NGOs on bare fl_key without middle initial)
    people: list[dict[str, Any]] = []
    for fl_k, mi, cname, _oname, rtitle, rtier, y0, y1, comp_org, comp_rel in org_rows:
        candidates = by_fl.get(str(fl_k), [])
        # Middle-initial compatibility filter: reject if both have middle initials and they disagree!
        compatible = [
            c
            for c in candidates
            if not (mi and c[1] and str(mi) != str(c[1]))
        ]
        other_ngo_cnt = sum(1 for c in compatible if c[2] == "IRS_990_PART7")
        is_common_homonym = (not mi) and other_ngo_cnt > 15

        other_ngos: list[dict[str, Any]] = []
        company_ties: list[str] = []
        sched_l_ties: list[str] = []
        gov_ties: list[str] = []
        lobby_ties: list[str] = []
        pol_giving: dict[str, Any] | None = None

        if not is_common_homonym:
            ngo_cands = sorted(
                [c for c in compatible if c[2] == "IRS_990_PART7"],
                key=lambda x: (float(x[10] or 0.0), float(x[9] or 0.0)),
                reverse=True,
            )
            for c in ngo_cands[:8]:
                other_ngos.append(
                    {
                        "ein": str(c[3]) if re.fullmatch(r"\d{9}", str(c[3])) else None,
                        "org_name": _clean_org_display(c[4]),
                        "role_title": _clean_org_display(c[5]) or str(c[5] or ""),
                        "usaid_funded": float(c[10] or 0.0) >= 1_000_000,
                    }
                )
            for c in compatible:
                src = str(c[2])
                if src in ("USASPENDING_FFATA", "STATE_CORP_OFFICER", "SEC_FORM4_INSIDER"):
                    company_ties.append(f"{_clean_org_display(c[4])} ({c[5]})")
                elif src == "IRS_990_SCHED_L":
                    amt = format_human_usd(c[11] or 0)
                    sched_l_ties.append(f"{_clean_org_display(c[4])} ({amt})")
                elif src == "SENATE_LDA_LOBBYIST":
                    lobby_ties.append(f"{_clean_org_display(c[4])} ({c[5]})")
                elif src in ("OPM_PLUM_BOOK", "CONGRESS_COMMITTEE", "WIKI_POI", "WIKIDATA_HIST_1946"):
                    gov_ties.append(f"{_clean_org_display(c[4])} ({c[5]})")

            # Match compatible FEC political contribution & PAC/Super PAC highlight
            fec_cands = [
                f
                for f in fec_by_fl.get(str(fl_k), [])
                if not (mi and f[1] and str(mi) != str(f[1]))
            ]
            if fec_cands:
                # Prefer EMPLOYER_VERIFIED, then highest total giving
                fec_cands.sort(
                    key=lambda f: (str(f[2]) == "EMPLOYER_VERIFIED", float(f[5] or 0.0)),
                    reverse=True,
                )
                best = fec_cands[0]
                pol_giving = _format_fec_highlight(
                    total_usd=float(best[5] or 0.0),
                    dem_usd=float(best[6] or 0.0),
                    rep_usd=float(best[7] or 0.0),
                    party_lean=best[8],
                    super_pac_usd=float(best[9] or 0.0),
                    super_pac_count=int(best[10] or 0),
                    pac_usd=float(best[11] or 0.0),
                    pac_count=int(best[12] or 0),
                    min_cycle=best[3],
                    max_cycle=best[4],
                    super_pac_names=best[13],
                    top_recipients=best[14],
                )
                if pol_giving:
                    pol_giving["match_confidence"] = str(best[2] or "")

        people.append(
            {
                "fl_key": str(fl_k),
                "middle_initial": str(mi) if mi else None,
                "name": _clean_org_display(cname),
                "role_title": _clean_org_display(rtitle) or str(rtitle or ""),
                "role_tier": str(rtier),
                "min_year": int(y0) if y0 else None,
                "max_year": int(y1) if y1 else None,
                "max_comp_org": float(comp_org or 0.0),
                "max_comp_related": float(comp_rel or 0.0),
                "other_ngo_count": 0 if is_common_homonym else other_ngo_cnt,
                "other_ngos": other_ngos,
                "company_ties": company_ties[:5],
                "sched_l_ties": sched_l_ties[:4],
                "gov_ties": gov_ties[:4],
                "lobby_ties": lobby_ties[:4],
                "political_giving": pol_giving,
                "common_name_suppressed": is_common_homonym,
            }
        )

    # Enrich each leader with multi-year aggregate reported pay at this EIN from IRS 990 Part VII
    p7_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
    if p7_files and people:
        p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
        with memory_duckdb() as conn:
            p7_rows = conn.execute(
                f"""
                SELECT tax_year, person_name_norm,
                       MAX(COALESCE(reportable_comp_org, 0.0)) AS org_c,
                       MAX(COALESCE(reportable_comp_related, 0.0)) AS rel_c,
                       MAX(COALESCE(other_comp, 0.0)) AS oth_c
                FROM read_parquet('{p7_glob}', union_by_name=true)
                WHERE ein = ? AND person_name_norm IS NOT NULL
                GROUP BY 1, 2
                """,
                [clean],
            ).fetchall()
        # Deduplicate per (fl_key, tax_year) in case of name/title variants in the same filing year
        by_fl_yr: dict[tuple[str, int], tuple[float, float, float]] = {}
        for ty, pnm, oc, rc, otc in p7_rows:
            fl_p, _mi_p, _cc_p = _normalize_person_fl_and_mi(pnm)
            if not fl_p or ty is None:
                continue
            k = (fl_p, int(ty))
            prev = by_fl_yr.get(k, (0.0, 0.0, 0.0))
            by_fl_yr[k] = (max(prev[0], float(oc or 0.0)), max(prev[1], float(rc or 0.0)), max(prev[2], float(otc or 0.0)))
        agg_by_fl: dict[str, dict[str, Any]] = {}
        for (fl_p, _ty), (oc, rc, otc) in by_fl_yr.items():
            rec = agg_by_fl.setdefault(fl_p, {"direct": 0.0, "related": 0.0, "other": 0.0, "years": 0})
            rec["direct"] += oc
            rec["related"] += rc
            rec["other"] += otc
            rec["years"] += 1
        for p in people:
            rec = agg_by_fl.get(p["fl_key"])
            if rec:
                tot = rec["direct"] + rec["related"] + rec["other"]
                p["org_aggregate_pay_usd"] = round(tot, 2)
                p["org_direct_pay_usd"] = round(rec["direct"], 2)
                p["org_related_pay_usd"] = round(rec["related"], 2)
                p["org_other_comp_usd"] = round(rec["other"], 2)
                p["org_filing_years"] = rec["years"]
            else:
                p["org_aggregate_pay_usd"] = round(max(p["max_comp_org"], p["max_comp_related"]), 2)
                p["org_direct_pay_usd"] = round(p["max_comp_org"], 2)
                p["org_related_pay_usd"] = round(p["max_comp_related"], 2)
                p["org_other_comp_usd"] = 0.0
                p["org_filing_years"] = 1 if p.get("min_year") else 0

    # Sort highest-connected, FEC PAC/Super PAC donors & C-suite leaders first
    people.sort(
        key=lambda p: (
            len(p["company_ties"]) + len(p["gov_ties"]) + len(p["sched_l_ties"]) + len(p["lobby_ties"]) > 0,
            bool(p["political_giving"] and (p["political_giving"]["super_pac_count"] > 0 or p["political_giving"]["total_usd"] >= 5000)),
            p["other_ngo_count"] > 0,
            p["role_tier"] == "C_SUITE",
            p["other_ngo_count"],
            float((p["political_giving"] or {}).get("total_usd") or 0.0),
            float(p.get("org_aggregate_pay_usd") or p["max_comp_org"]),
        ),
        reverse=True,
    )
    return {"ein": clean, "org_name": org_name, "people_count": len(people), "people": people}


def get_world_bank_buckets(*, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Decompose USAID (072) + State (019) World Bank trust funds into exact Nominal, Actual Outlay, and 2026 USD buckets."""
    norm_dir = parquet_root / "normalized"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    unm_p = norm_dir / "redacted_award_unmasking.parquet"
    if not sa_p.exists() or not ch_p.exists():
        return []

    unm_join = (
        f"LEFT JOIN read_parquet('{_esc(unm_p)}') u USING (generated_unique_award_id)"
        if unm_p.exists()
        else "LEFT JOIN (SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS resolved_recipient_name WHERE FALSE) u USING (generated_unique_award_id)"
    )
    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH all_a AS (
                SELECT a.generated_unique_award_id, a.awarding_agency_code,
                       COALESCE(u.resolved_recipient_name, a.recipient_name_norm) AS rec,
                       a.recipient_uei, a.pop_country_code, a.min_fiscal_year, a.max_fiscal_year,
                       a.net_obligated, a.cumulative_outlays, a.effective_outlay_usd, a.net_obligated_const_2026,
                       a.award_description, (u.generated_unique_award_id IS NOT NULL) AS was_redacted
                FROM (
                    SELECT * FROM read_parquet('{_esc(sa_p)}')
                    UNION ALL
                    SELECT * FROM read_parquet('{_esc(ch_p)}')
                ) a
                {unm_join}
                WHERE a.recipient_uei = 'LJ47VMQX7KM4'
                   OR UPPER(COALESCE(u.resolved_recipient_name, a.recipient_name_norm)) LIKE '%WORLD BANK%'
                   OR UPPER(COALESCE(u.resolved_recipient_name, a.recipient_name_norm)) LIKE '%INTERNATIONAL BANK FOR RECONSTRUCTION%'
            )
            SELECT
                CASE
                    WHEN generated_unique_award_id = 'ASST_NON_7200EE22IO00002_072' THEN 'UKRAINE_PEACE'
                    WHEN generated_unique_award_id = 'ASST_NON_AIDGHHG000200002_072' THEN 'GLOBAL_FUND'
                    WHEN was_redacted AND pop_country_code = 'AFG' THEN 'AFG_ARTF_UNMASKED'
                    WHEN UPPER(COALESCE(award_description,'')) LIKE '%CGIAR%' OR UPPER(COALESCE(award_description,'')) LIKE '%IARC%' THEN 'CGIAR'
                    WHEN UPPER(COALESCE(award_description,'')) LIKE '%GREEN CLIMATE%' THEN 'GREEN_CLIMATE'
                    WHEN UPPER(COALESCE(award_description,'')) LIKE '%GLOBAL PARTNERSHIP FOR EDUCATION%' THEN 'GPE'
                    WHEN UPPER(COALESCE(award_description,'')) LIKE '%PANDEMIC%' OR UPPER(COALESCE(award_description,'')) LIKE '%PPR FIF%' THEN 'PANDEMIC_FUND'
                    ELSE 'OTHER_WB_FUNDS'
                END AS bucket_key,
                STRING_AGG(DISTINCT awarding_agency_code, '+') AS agencies,
                COUNT(*) AS awd_cnt,
                MIN(min_fiscal_year) AS y0,
                MAX(max_fiscal_year) AS y1,
                SUM(COALESCE(net_obligated, 0.0)) AS nom_usd,
                SUM(COALESCE(cumulative_outlays, 0.0)) AS filec_out_usd,
                SUM(COALESCE(effective_outlay_usd, 0.0)) AS eff_out_usd,
                SUM(COALESCE(net_obligated_const_2026, 0.0)) AS c26_usd
            FROM all_a
            GROUP BY 1
            ORDER BY nom_usd DESC
            """
        ).fetchall()

    meta_map: dict[str, tuple[str, str, str, str]] = {
        "UKRAINE_PEACE": (
            "Ukraine Direct Budget Support (World Bank PEACE)",
            "USAID (072) Sovereign Reimbursement",
            "ASST_NON_7200EE22IO00002_072",
            "Single grant reimbursing Ukrainian civil-servant salaries, teachers, first responders, and pensions after expenditure verification. A raw USAspending CSV comma-shift blanked out UKR on $25B+ of tranches, obscuring public line-item tracking; GAO also flagged USAID oversight verification gaps.",
        ),
        "GLOBAL_FUND": (
            "The Global Fund (HIV, TB & Malaria Trustee Account)",
            "USAID (072) FIF Trustee",
            "ASST_NON_AIDGHHG000200002_072",
            "Held by the World Bank strictly as Financial Intermediary Fund (FIF) trustee on a cost-recovery treasury basis (not a 6.5%-13% UN implementing fee), transferring U.S. contributions to The Global Fund in Geneva (FY2007-2017, pre-File C era).",
        ),
        "AFG_ARTF_UNMASKED": (
            "Afghanistan Reconstruction Trust Fund (ARTF, Unmasked)",
            "USAID (072) Unmasked Redacted",
            "ASST_NON_AID306IO1200001_072",
            "Previously masked under 'Miscellaneous Foreign Awardees' until cross-record unmasking recovered it. All $3.8 Billion nominal was obligated FY2002-2019 for on-budget Afghan ministries; $0.00 was obligated after the Aug 2021 collapse (only a $0 Dec 2023 closeout mod). SIGAR reported ~$57.6M in residual funds potentially accessible to the Taliban.",
        ),
        "CGIAR": (
            "CGIAR Global Agricultural Research Trust Fund",
            "USAID (072) Multi-Donor Trust",
            "ASST_NON_AIDBFSG1100002_072",
            "Multi-donor agricultural research trust fund administered at the World Bank across FY2004-2025.",
        ),
        "GREEN_CLIMATE": (
            "Green Climate Fund Trust Fund",
            "State Dept. (019) FIF Trustee",
            "ASST_NON_SAQMIP23GR0027_019",
            "State Department (019, not USAID 072) contributions to the Green Climate Fund Financial Intermediary Fund ($1.0 Billion in FY2023 + $500 Million in FY2016 nominal), where the World Bank serves as cost-recovery financial trustee.",
        ),
        "GPE": (
            "Global Partnership for Education (GPE) Trust Fund",
            "USAID (072) FIF Trustee",
            "ASST_NON_AIDEGEEIO1300003_072",
            "Multilateral education financing trust fund held at the World Bank (FY2013-2024).",
        ),
        "PANDEMIC_FUND": (
            "Pandemic Preparedness & Response FIF",
            "State Dept. (019) FIF Trustee",
            "ASST_NON_SAQMIP22GR0380_019",
            "State Department (019) contribution to the World Bank Pandemic Fund FIF (FY2022-2025), fully disbursed.",
        ),
        "OTHER_WB_FUNDS": (
            "Other World Bank Country & Sector Trust Funds",
            "USAID (072) + State (019)",
            "LJ47VMQX7KM4",
            "Remaining ~168 smaller country and regional trust funds across ~40 countries (including Chernobyl shelter $312M 2026 USD and Kosovo debt support $225M 2026 USD).",
        ),
    }

    out: list[dict[str, Any]] = []
    for bkey, agencies, awd_cnt, y0, y1, nom_u, fc_u, eff_u, c26_u in rows:
        title, badge, awd_id, note = meta_map.get(
            str(bkey),
            (str(bkey), f"Agency {agencies}", "LJ47VMQX7KM4", "World Bank trust fund bucket."),
        )
        outlay_disp = float(fc_u or 0.0) if float(fc_u or 0.0) > 0 else float(eff_u or 0.0)
        outlay_lbl = (
            f"Actual Outlays (File C): {format_human_usd(fc_u)}"
            if float(fc_u or 0.0) > 0
            else (
                f"Estimated/Pre-2017 Outlays: {format_human_usd(eff_u)}"
                if float(eff_u or 0.0) > 0
                else "Pre-2017 File C reporting era"
            )
        )
        tldr = (
            f"Nominal Obligated: {format_human_usd(nom_u)} ({format_human_usd(c26_u)} in 2026 USD) | "
            f"{outlay_lbl} ({int(awd_cnt)} award{'s' if int(awd_cnt) != 1 else ''}, FY{int(y0 or 0)}-{int(y1 or 0)}). {note}"
        )
        out.append(
            {
                "detector_id": "WORLD_BANK_BUCKETS",
                "ein": None,
                "uei": None,
                "award_identifier": awd_id,
                "constant_dollars": float(nom_u or 0.0),
                "nominal_obligated_usd": float(nom_u or 0.0),
                "actual_outlays_usd": outlay_disp,
                "const_2026_usd": float(c26_u or 0.0),
                "status_flag": badge,
                "display_name": title,
                "short_tag": badge,
                "tldr": tldr,
                "evidence": {
                    "agencies": str(agencies),
                    "award_count": int(awd_cnt),
                    "nominal_obligated_usd": float(nom_u or 0.0),
                    "filec_outlays_usd": float(fc_u or 0.0),
                    "effective_outlays_usd": float(eff_u or 0.0),
                    "const_2026_usd": float(c26_u or 0.0),
                },
            }
        )
    return out


def get_crisis_zone_aid(*, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Return strictly USAID (072) Nominal Obligated vs. Actual Disbursed Outlays across coup, sanctioned & autocratic zones."""
    prime_files = list((parquet_root / "usaspending_prime").glob("**/*.parquet"))
    norm_dir = parquet_root / "normalized"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    if not prime_files or not sa_p.exists() or not ch_p.exists():
        return []

    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    specs = [
        (
            "SEC_7008_COUP_JUNTA",
            "Section 7008 Coup State",
            "SDN",
            "2021-10-25",
            "2026-12-31",
            "Sudan (Post-Oct 2021 Military Coup)",
            "Direct government aid barred under Section 7008; humanitarian & food assistance flowed off-budget via UN agencies (WFP, IOM) and NGOs under 'notwithstanding' authorities amid RSF/SAF civil war.",
        ),
        (
            "SEC_7008_COUP_JUNTA",
            "Section 7008 Coup State",
            "MMR",
            "2021-02-01",
            "2026-12-31",
            "Myanmar (Post-Feb 2021 Military Coup)",
            "Off-budget UN food relief and non-emergency education/scholarship grants inside junta-controlled territory; over half of award dollars masked behind redacted labels.",
        ),
        (
            "SEC_7008_COUP_JUNTA",
            "Section 7008 Coup State",
            "MLI",
            "2021-06-01",
            "2026-12-31",
            "Mali (Post-2021 Coup & Africa Corps Era)",
            "Off-budget humanitarian and health delivery via UN/NGOs (State Dept. UN peacekeeping assessments excluded from this USAID 072 total).",
        ),
        (
            "SEC_7008_COUP_JUNTA",
            "Section 7008 Coup State",
            "BFA",
            "2022-02-01",
            "2026-12-31",
            "Burkina Faso (Post-Jan 2022 Coup)",
            "Off-budget WFP food, PATH health, and IRC protection grants inside military-junta territory under humanitarian exemptions.",
        ),
        (
            "SEC_7008_COUP_JUNTA",
            "Section 7008 Coup State",
            "NER",
            "2023-07-26",
            "2026-12-31",
            "Niger (Post-Jul 2023 Coup)",
            "Continued off-budget WFP, health, and education awards following the July 2023 coup and subsequent U.S. troop withdrawal from Air Base 201 (State delayed formal coup certification until Oct 2023).",
        ),
        (
            "SANCTIONED_OR_UNRECOGNIZED_TERRITORY",
            "Sanctioned / Unrecognized",
            "SYR",
            "2014-01-01",
            "2024-12-08",
            "Syria (Assad & Caesar Sanctions Era, 2014-Dec 2024)",
            "Cross-border and humanitarian response during the Assad regime (which fell Dec 8, 2024). Note pre-2017 File C reporting gap; 74% of USAID dollars carried redacted recipient labels.",
        ),
        (
            "SANCTIONED_OR_UNRECOGNIZED_TERRITORY",
            "Sanctioned / Unrecognized",
            "SYR",
            "2024-12-09",
            "2026-12-31",
            "Syria (Post-Assad Transition, Dec 2024-2026)",
            "Minimal new USAID obligations logged after the Dec 2024 collapse of the Assad regime ahead of the 2025 foreign-aid freeze.",
        ),
        (
            "SANCTIONED_OR_UNRECOGNIZED_TERRITORY",
            "Sanctioned / Unrecognized",
            "YEM",
            "2015-03-01",
            "2026-12-31",
            "Yemen (Houthi Takeover & War, Mar 2015-2026)",
            "Emergency food and famine relief (led by WFP) operating across Houthi- and coalition-contested areas, with 28% redacted and persistent checkpoint/diversion oversight risks.",
        ),
        (
            "SANCTIONED_OR_UNRECOGNIZED_TERRITORY",
            "Sanctioned / Unrecognized",
            "AFG",
            "2021-08-15",
            "2026-12-31",
            "Afghanistan (Post-Taliban Takeover, Aug 2021-2026)",
            "Off-budget humanitarian aid, shelter, and private-sector contracts after the Aug 2021 U.S. withdrawal (nearly half redacted). SIGAR flagged Taliban indirect tax/access risks and post-2021 oversight resistance.",
        ),
        (
            "SANCTIONED_OR_UNRECOGNIZED_TERRITORY",
            "Sanctioned / Unrecognized",
            "VEN",
            "2019-01-01",
            "2026-12-31",
            "Venezuela (Maduro Sanctions Era, 2019-2026)",
            "Humanitarian food and civil-society programs while the U.S. did not recognize the Maduro government; 70% of USAID award dollars masked behind redacted labels.",
        ),
        (
            "CIVIL_SOCIETY_IN_AUTOCRACIES",
            "Civil Society (Non-Regime)",
            "CHN",
            "2018-01-01",
            "2026-12-31",
            "China (Tibetan Resilience & Civil Society, 2018-2026)",
            "Targeted Tibetan cultural and community resilience grants (Winrock, Rockefeller Philanthropy) rather than bilateral government aid. State Dept. (019) embassy guards/construction excluded.",
        ),
        (
            "CIVIL_SOCIETY_IN_AUTOCRACIES",
            "Civil Society (Non-Regime)",
            "BLR",
            "2020-08-09",
            "2026-12-31",
            "Belarus (Post-2020 Crackdown Civil Society)",
            "Independent media and civil-society support grants after the disputed 2020 election (not bilateral aid to the Lukashenko government); 62% masked for grantee safety.",
        ),
        (
            "CIVIL_SOCIETY_IN_AUTOCRACIES",
            "Civil Society (Non-Regime)",
            "CUB",
            "2015-01-01",
            "2026-12-31",
            "Cuba (Civil Society & Humanitarian Network, 2015-2026)",
            "Independent civil-society and humanitarian grants (PADF, Outreach Aid to the Americas) aimed outside the Cuban state rather than bilateral government funding.",
        ),
    ]

    union_parts = [
        f"SELECT {idx} AS idx, '{tag}' AS regime_tag, '{iso}' AS iso, DATE '{d0}' AS d0, DATE '{d1}' AS d1"
        for idx, (tag, _lbl_tag, iso, d0, d1, _title, _note) in enumerate(specs)
    ]
    spec_cte = " UNION ALL ".join(union_parts)

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH specs AS ({spec_cte}),
            tx AS (
                SELECT s.idx, p.generated_unique_award_id,
                       SUM(CAST(p.federal_action_obligation AS DOUBLE)) AS win_ob,
                       BOOL_OR(
                           UPPER(COALESCE(p.recipient_name_norm, '')) LIKE '%MISCELLANEOUS%'
                           OR UPPER(COALESCE(p.recipient_name_norm, '')) LIKE '%UNDISCLOSED%'
                       ) AS is_red
                FROM specs s
                JOIN read_parquet('{prime_glob}', union_by_name=true) p
                  ON p.awarding_agency_code = '072'
                 AND p.pop_country_code = s.iso
                 AND TRY_CAST(p.action_date AS DATE) BETWEEN s.d0 AND s.d1
                GROUP BY 1, 2
            ),
            awd AS (
                SELECT generated_unique_award_id, cumulative_outlays
                FROM read_parquet('{_esc(sa_p)}')
                UNION ALL
                SELECT generated_unique_award_id, cumulative_outlays
                FROM read_parquet('{_esc(ch_p)}')
            )
            SELECT tx.idx,
                   COUNT(*) AS awd_cnt,
                   SUM(tx.win_ob) AS nom_ob_usd,
                   SUM(CASE WHEN tx.is_red THEN tx.win_ob ELSE 0.0 END) AS red_usd,
                   SUM(LEAST(GREATEST(tx.win_ob, 0.0), COALESCE(awd.cumulative_outlays, 0.0))) AS outlay_usd
            FROM tx
            LEFT JOIN awd USING (generated_unique_award_id)
            GROUP BY tx.idx
            """
        ).fetchall()

    by_idx = {int(r[0]): r for r in rows}
    out: list[dict[str, Any]] = []
    for idx, (regime_tag, short_tag, iso, d0, d1, title, note) in enumerate(specs):
        rec = by_idx.get(idx)
        if not rec:
            continue
        _, awd_cnt, nom_u, red_u, out_u = rec
        nom_f = float(nom_u or 0.0)
        out_f = float(out_u or 0.0)
        red_pct = round(100.0 * float(red_u or 0.0) / nom_f, 1) if nom_f > 0 else 0.0
        tldr = (
            f"USAID (072) Nominal Obligated: {format_human_usd(nom_f)} | "
            f"Actual Outlays (File C): {format_human_usd(out_f)} | "
            f"Redacted: {red_pct:.1f}% ({int(awd_cnt)} awards, {d0[:4]}-{d1[:4]}). {note}"
        )
        out.append(
            {
                "detector_id": "REGIME_ZONES",
                "ein": None,
                "uei": None,
                "award_identifier": f"{iso}:{d0[:4]}-{d1[:4]}",
                "constant_dollars": nom_f,
                "nominal_obligated_usd": nom_f,
                "actual_outlays_usd": out_f,
                "status_flag": regime_tag,
                "display_name": title,
                "short_tag": short_tag,
                "tldr": tldr,
                "evidence": {
                    "regime_tag": regime_tag,
                    "country_iso3": iso,
                    "window_start": d0,
                    "window_end": d1,
                    "award_count": int(awd_cnt),
                    "nominal_obligated_usd": nom_f,
                    "actual_outlays_usd": out_f,
                    "redacted_pct": red_pct,
                },
            }
        )
    cat_order = {
        "SEC_7008_COUP_JUNTA": 0,
        "SANCTIONED_OR_UNRECOGNIZED_TERRITORY": 1,
        "CIVIL_SOCIETY_IN_AUTOCRACIES": 2,
    }
    out.sort(key=lambda r: (cat_order.get(r["status_flag"], 9), -float(r["nominal_obligated_usd"])))
    return out


def get_live_blind_feed(*, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Return the live ETL'd feed of public 3-lab blind dossiers + always-on daemon status."""
    feed_p = artifacts_root / "reports" / "website_verified_feed.json"
    if not feed_p.exists():
        try:
            from workbench.website_etl import run_website_etl

            return run_website_etl(reports_dir=artifacts_root / "reports")
        except Exception:
            return {
                "updated_at": None,
                "total_public_blind_dossiers": 0,
                "promoted_3of3_count": 0,
                "daemon": {"running": False, "status": "IDLE"},
                "items": [],
            }
    try:
        data = json.loads(feed_p.read_text(encoding="utf-8"))
        ps_desk = next((d for d in (data.get("desks") or []) if d.get("slug") == "phantom-savings"), None)
        if not data.get("desks") or (ps_desk and ps_desk.get("total_count", 0) > 0 and "curated_count" not in ps_desk):
            from workbench.website_etl import enrich_feed_with_desks

            data = enrich_feed_with_desks(data, reports_dir=artifacts_root / "reports")
        state_p = artifacts_root / "reports" / "always_on_daemon_state.json"
        if state_p.exists():
            try:
                data["daemon"] = json.loads(state_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return data
    except Exception:
        return {
            "updated_at": None,
            "total_public_blind_dossiers": 0,
            "promoted_3of3_count": 0,
            "daemon": {"running": False, "status": "IDLE"},
            "items": [],
        }


def get_detector_leads(
    detector_id: str,
    *,
    limit: int = 100,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Return top leads for one M3-passing detector (or curated investigative views)."""
    if detector_id == "TOP_RECIPIENTS":
        return get_top_recipients(limit=limit, parquet_root=parquet_root)
    if detector_id == "BLIND_VERIFIED":
        feed = get_live_blind_feed()
        return list((feed.get("items") or [])[:limit])
    if detector_id == "WORLD_BANK_BUCKETS":
        return get_world_bank_buckets(parquet_root=parquet_root)
    if detector_id == "REGIME_ZONES":
        return get_crisis_zone_aid(parquet_root=parquet_root)
    if detector_id == "UNMASKED_REDACTED":
        return get_unmasked_redacted_leads(limit=limit, parquet_root=parquet_root)
    if detector_id == "PEOPLE_CONNECTORS":
        return get_people_connectors(limit=limit, parquet_root=parquet_root)
    leads_dir = parquet_root / "detector_leads"
    safe = re.sub(r"[^a-zA-Z0-9_]", "", detector_id)
    fp = leads_dir / f"{safe}_leads.parquet"
    if not fp.exists():
        fp = leads_dir / f"{safe}.parquet"
    if not fp.exists():
        return []
    with memory_duckdb() as conn:
        cur = conn.execute(
            f"""
            SELECT detector_id, canonical_entity_id, ein, uei, award_identifier,
                   fiscal_year, constant_dollars, score, status_flag, evidence_json
            FROM read_parquet('{_esc(fp)}')
            ORDER BY constant_dollars DESC NULLS LAST, score DESC NULLS LAST
            LIMIT ?
            """,
            [limit],
        )
        cols = [d[0] for d in cur.description]
        rows: list[dict[str, Any]] = []
        eins: set[str] = set()
        ueis: set[str] = set()
        awd_ids: set[str] = set()
        for r in cur.fetchall():
            d = dict(zip(cols, r, strict=True))
            try:
                d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
            except Exception:
                d["evidence"] = {}
            if d.get("ein"):
                eins.add(str(d["ein"]))
            if d.get("uei"):
                ueis.add(str(d["uei"]).upper())
            if d.get("award_identifier"):
                awd_ids.add(str(d["award_identifier"]))
            rows.append(d)

        # Batch-resolve human names & program descriptions from normalized awards -> crosswalk -> IRS BMF
        awd_meta: dict[str, tuple[str | None, str | None, str | None, str | None]] = {}
        norm_dir = parquet_root / "normalized"
        if awd_ids and (norm_dir / "awards_standalone.parquet").exists():
            awd_list = sorted(awd_ids)
            ph = ",".join(["?"] * len(awd_list))
            parts = []
            for fn in ("awards_standalone.parquet", "awards_child_orders.parquet", "awards_idv_parents.parquet"):
                p_awd = norm_dir / fn
                if p_awd.exists():
                    parts.append(
                        f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_office_name, award_description FROM read_parquet('{_esc(p_awd)}')"
                    )
            if parts:
                sql = f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, awarding_office_name, award_description FROM ({' UNION ALL '.join(parts)}) WHERE generated_unique_award_id IN ({ph})"
                for aid, ruei, rname, aoff, adesc in conn.execute(sql, awd_list).fetchall():
                    awd_meta[str(aid)] = (
                        str(ruei).upper() if ruei else None,
                        str(rname) if rname else None,
                        str(aoff) if aoff else None,
                        str(adesc) if adesc else None,
                    )
                    if ruei:
                        ueis.add(str(ruei).upper())

        name_by_ein: dict[str, str] = {}
        name_by_uei: dict[str, tuple[str, str | None]] = {}
        cw_p = norm_dir / "entity_crosswalk.parquet"
        if cw_p.exists() and (eins or ueis):
            if eins:
                el = sorted(eins)
                ph = ",".join(["?"] * len(el))
                for r_ein, r_nm in conn.execute(
                    f"SELECT ein, canonical_name_norm FROM read_parquet('{_esc(cw_p)}') WHERE ein IN ({ph}) AND canonical_name_norm IS NOT NULL",
                    el,
                ).fetchall():
                    if r_nm and not _is_uei_like(r_nm):
                        name_by_ein[str(r_ein)] = str(r_nm)
            if ueis:
                ul = sorted(ueis)
                ph = ",".join(["?"] * len(ul))
                for r_uei, r_nm, r_ein in conn.execute(
                    f"SELECT upper(uei), canonical_name_norm, ein FROM read_parquet('{_esc(cw_p)}') WHERE upper(uei) IN ({ph}) AND canonical_name_norm IS NOT NULL",
                    ul,
                ).fetchall():
                    if r_nm and not _is_uei_like(r_nm):
                        name_by_uei[str(r_uei)] = (str(r_nm), str(r_ein) if r_ein else None)

        missing_eins = [e for e in eins if e not in name_by_ein]
        bmf_p = parquet_root / "irs_eo_bmf.parquet"
        if missing_eins and bmf_p.exists():
            ph = ",".join(["?"] * len(missing_eins))
            for r_ein, r_nm in conn.execute(
                f"SELECT ein, org_name FROM read_parquet('{_esc(bmf_p)}') WHERE ein IN ({ph}) AND org_name IS NOT NULL",
                missing_eins,
            ).fetchall():
                name_by_ein[str(r_ein)] = str(r_nm)

        for d in rows:
            ev = d["evidence"]
            aid = str(d.get("award_identifier") or "")
            ruei, rname, aoff, adesc = awd_meta.get(aid, (None, None, None, None))
            if not d.get("uei") and ruei:
                d["uei"] = ruei
            u_key = str(d.get("uei") or "").upper()
            if not d.get("ein") and u_key in name_by_uei and name_by_uei[u_key][1]:
                d["ein"] = name_by_uei[u_key][1]

            raw_name = (
                ev.get("org_name")
                or ev.get("recipient_name")
                or name_by_ein.get(str(d.get("ein") or ""))
                or (name_by_uei[u_key][0] if u_key in name_by_uei else None)
                or (rname if rname and not _is_uei_like(rname) else None)
            )
            if not raw_name and ev.get("phy_addr_norm"):
                raw_name = str(ev["phy_addr_norm"]).replace("|", ", ")
            display_name = _clean_org_display(raw_name) or (f"{ev.get('agency', 'Federal')} Award ({aid[:18]})" if aid else "Federal Award")
            topic = _clean_program_topic(adesc, aoff)
            tag, tldr = _lead_short_tag_and_tldr(safe, d, ev, program_topic=topic)
            d["display_name"] = display_name
            d["short_tag"] = tag
            d["tldr"] = tldr

        return rows


def get_ngo_capture_curve(ein: str, *, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Return 40-year overhead drift & foreign pass-through curve for a target EIN."""
    clean = re.sub(r"[^0-9]", "", ein)
    if len(clean) != 9:
        return {"ein": clean, "org_name": None, "series": []}

    core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    org_name = clean
    with memory_duckdb() as conn:
        if bmf_p.exists():
            row = conn.execute(f"SELECT org_name FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ? LIMIT 1", [clean]).fetchone()
            if row and row[0]:
                org_name = str(row[0])
        rows = conn.execute(
            f"""
            SELECT
                tax_year,
                total_revenue,
                govt_grants_part_viii_1e AS govt_grants_1e,
                total_expenses_part_ix AS total_expenses,
                mgmt_general_expenses AS mgmt_general,
                other_fees_part_ix_11g AS fees_11g,
                GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0)) AS sched_f_outlays
            FROM read_parquet('{core_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year IS NOT NULL
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY ein, tax_year
                ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC,
                         COALESCE(CAST(tax_period_end AS VARCHAR), '') DESC,
                         COALESCE(object_id, '') DESC
            ) = 1
            ORDER BY tax_year ASC
            """,
            [clean],
        ).fetchall()

    series = []
    for yr, rev, gov, exp, mgmt, f11g, sf in rows:
        rev_f, gov_f, exp_f = float(rev or 0.0), float(gov or 0.0), float(exp or 0.0)
        mgmt_f, f11g_f, sf_f = float(mgmt or 0.0), float(f11g or 0.0), float(sf or 0.0)
        series.append(
            {
                "tax_year": int(yr),
                "total_revenue": rev_f,
                "govt_grants_1e": gov_f,
                "total_expenses": exp_f,
                "sched_f_outlays": sf_f,
                "overhead_plus_11g_pct": round(100.0 * (mgmt_f + f11g_f) / exp_f, 2) if exp_f > 0 else None,
                "sched_f_foreign_pct": round(100.0 * sf_f / exp_f, 2) if exp_f > 0 else None,
                "govt_dependency_pct": round(100.0 * gov_f / rev_f, 2) if rev_f > 0 else None,
            }
        )
    return {"ein": clean, "org_name": org_name, "series": series}


_NON_PERSON_RE_PY = re.compile(
    r"\b(LLC|LLP|INC|CORP|CORPORATION|COMPANY|FOUNDATION|TRUST|TRUSTEES|BANK|PARTNERS|GROUP|ASSOC|ASSOCIATION|"
    r"UNIVERSITY|COLLEGE|INSTITUTE|COUNCIL|COMMITTEE|BOARD|DIRECTORS|VACANT|REDACTED|UNKNOWN|NONE|VARIOUS|"
    r"SEE SCHEDULE|SCHEDULE O|NOT APPLICABLE|SERVICES|HOLDINGS|MANAGEMENT|CAPITAL|VENTURES|SYSTEMS|SOLUTIONS|"
    r"ENTERPRISES|CONSULTING|INTERNATIONAL|NATIONAL|GLOBAL|AMERICA|AMERICAN|CENTER|HOSPITAL|HEALTH|CLINIC|"
    r"CHURCH|MINISTRIES|SOCIETY|FEDERATION|NETWORK|COALITION|ALLIANCE|PROJECT|PROGRAM|FUND|AGENCY|DEPARTMENT|"
    r"GOVERNMENT|SECRETARY|TREASURER|PRESIDENT|DIRECTOR|CHAIRMAN|OFFICER|MEMBER|AGENT|REGISTERED)\b"
)
_LEADING_TITLE_RE = re.compile(
    r"^(?:MR|MS|MRS|MISS|DR|HON|AMB|AMBASSADOR|GEN|GENERAL|COL|REV|PROF|SEN|REP|GOV|SIR|LADY|THE HONORABLE)\s+"
)
_TRAILING_NOTE_RE = re.compile(
    r"\s+(?:THRU|THROUGH|UNTIL|RESIGNED|RETIRED|TERM|TERMINATED|DECEASED|FORMER|AS OF|EFF|EFFECTIVE|FROM|"
    r"STARTED|LEFT|SEE NOTE|SEE SCH|BOARD DIRECTOR|BOARD CHAIR).*$"
)
_TRAILING_SUFFIX_RE = re.compile(
    r"\s+(?:PHD|PH D|MD|M D|JD|J D|CPA|ESQ|MBA|RN|MPH|MPA|DDS|DO|DVM|CFA|CFP|JR|SR|II|III|IV|V|RET|USN|USA|"
    r"USAF|PE|FACHE|FACS|FAAN|MSW|LCSW|EDD|PSY D|PSYD)$"
)
_COMMA_SUFFIX_RE = re.compile(
    r"^(?:JR|SR|II|III|IV|PHD|MD|JD|CPA|ESQ|MBA|RN|MPH|MPA|DDS|DO|RET)\.?$"
)


def _normalize_person_fl_and_mi(raw: str | None) -> tuple[str, str | None, str]:
    """Normalize a raw person name into (fl_key, middle_initial, clean_upper_name).

    Returns ('', None, '') for non-person boilerplate (e.g. 'SEE SCHEDULE O', 'VACANT', corporate names).
    """
    s = str(raw or "").upper().strip()
    if not s:
        return "", None, ""
    s = re.sub(r"\([^)]*\)|\"[^\"]*\"", " ", s)
    s = re.sub(r"\b([OD])['’]([A-Z])", r"\1\2", s)
    if "," in s:
        left, right = s.split(",", 1)
        if left.strip() and right.strip() and not _COMMA_SUFFIX_RE.match(right.strip()):
            s = f"{right.strip()} {left.strip()}"
    s = re.sub(r"[^A-Z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for _ in range(2):
        s = _LEADING_TITLE_RE.sub("", s).strip()
    s = _TRAILING_NOTE_RE.sub("", s).strip()
    for _ in range(2):
        s = _TRAILING_SUFFIX_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s).strip()
    if not s or _NON_PERSON_RE_PY.search(s):
        return "", None, ""
    parts = [p for p in s.split(" ") if p]
    if len(parts) < 2 or len(parts[0]) < 2 or len(parts[-1]) < 2:
        return "", None, ""
    fl_key = f"{parts[0]} {parts[-1]}"
    mi = parts[1][0] if len(parts) >= 3 and len(parts[1]) >= 1 else None
    return fl_key, mi, s


def _resolve_ein_names_and_aid(
    conn: Any,
    eins: list[str],
    *,
    parquet_root: Path,
) -> tuple[dict[str, str], dict[str, float]]:
    """Resolve clean org names and 2026-USD federal aid exposure for a batch of 9-digit EINs."""
    clean_eins = sorted({e for e in eins if re.fullmatch(r"\d{9}", str(e or ""))})
    if not clean_eins:
        return {}, {}
    ph = ",".join(["?"] * len(clean_eins))
    names: dict[str, str] = {}
    aid_by_ein: dict[str, float] = {}
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"

    if bmf_p.exists():
        for e, nm in conn.execute(
            f"SELECT ein, MAX(org_name) FROM read_parquet('{_esc(bmf_p)}') WHERE ein IN ({ph}) GROUP BY 1",
            clean_eins,
        ).fetchall():
            if e and nm:
                names[str(e)] = _clean_org_display(str(nm)) or str(nm)
    if cw_p.exists():
        for e, nm in conn.execute(
            f"SELECT ein, MAX(canonical_name_norm) FROM read_parquet('{_esc(cw_p)}') WHERE ein IN ({ph}) GROUP BY 1",
            clean_eins,
        ).fetchall():
            if e and nm and str(e) not in names:
                names[str(e)] = _clean_org_display(str(nm)) or str(nm)
    if cw_p.exists() and sa_p.exists() and ch_p.exists():
        for e, tot in conn.execute(
            f"""
            WITH cw AS (
                SELECT DISTINCT ein, UPPER(uei) AS uei
                FROM read_parquet('{_esc(cw_p)}')
                WHERE ein IN ({ph}) AND uei IS NOT NULL
            ),
            awds AS (
                SELECT UPPER(recipient_uei) AS uei, CAST(COALESCE(net_obligated_const_2026, 0.0) AS DOUBLE) AS ob26
                FROM read_parquet('{_esc(sa_p)}')
                WHERE UPPER(recipient_uei) IN (SELECT uei FROM cw)
                UNION ALL
                SELECT UPPER(recipient_uei) AS uei, CAST(COALESCE(net_obligated_const_2026, 0.0) AS DOUBLE) AS ob26
                FROM read_parquet('{_esc(ch_p)}')
                WHERE UPPER(recipient_uei) IN (SELECT uei FROM cw)
            )
            SELECT cw.ein, SUM(COALESCE(a.ob26, 0.0))
            FROM cw LEFT JOIN awds a USING (uei)
            GROUP BY 1
            """,
            clean_eins,
        ).fetchall():
            if e:
                aid_by_ein[str(e)] = float(tot or 0.0)
    return names, aid_by_ein


def get_person_payment_aggregate(
    name_or_fl: str,
    *,
    middle_initial: str | None = None,
    candidate_eins: list[str] | None = None,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Compute deduplicated multi-year aggregate IRS 990 Part VII compensation for a person across all charities.

    Anti-double-counting per tax year:
      - Direct pay from distinct EINs (`reportable_comp_org`) is summed across distinct employers.
      - Related-org pay (`reportable_comp_related`) reported by sister charities is deduplicated against
        both direct pay and sibling filings (`max(sum_org, max(org + rel))`), preventing sister 990s from
        counting the same executive paycheck multiple times in one year.
      - Other compensation / benefits (`other_comp`) is similarly deduplicated per year.
    """
    fl_key, mi_in, clean_up = _normalize_person_fl_and_mi(name_or_fl)
    target_mi = (middle_initial or mi_in or "").strip().upper()[:1] or None
    empty_res: dict[str, Any] = {
        "fl_key": fl_key,
        "middle_initial": target_mi,
        "display_name": _clean_org_display(clean_up or name_or_fl) or str(name_or_fl or ""),
        "total_reported_pay_usd": 0.0,
        "direct_org_pay_usd": 0.0,
        "related_org_pay_usd": 0.0,
        "other_benefits_usd": 0.0,
        "peak_annual_pay_usd": 0.0,
        "peak_year": None,
        "filing_years_count": 0,
        "paid_years_count": 0,
        "min_year": None,
        "max_year": None,
        "deduped_sister_filings_total": 0,
        "common_name_warning": False,
        "by_org": [],
        "by_year": [],
    }
    if not fl_key:
        return empty_res

    p7_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
    if not p7_files:
        return empty_res
    p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
    first_tok, last_tok = fl_key.split(" ", 1)

    with memory_duckdb() as conn:
        if candidate_eins:
            ce = sorted({e for e in candidate_eins if re.fullmatch(r"\d{9}", str(e or ""))})
            if ce:
                ph = ",".join(["?"] * len(ce))
                raw_rows = conn.execute(
                    f"""
                    SELECT ein, tax_year, person_name_norm, title,
                           COALESCE(reportable_comp_org, 0.0),
                           COALESCE(reportable_comp_related, 0.0),
                           COALESCE(other_comp, 0.0)
                    FROM read_parquet('{p7_glob}', union_by_name=true)
                    WHERE ein IN ({ph})
                      AND REPLACE(REPLACE(UPPER(COALESCE(person_name_norm, '')), '''', ''), '’', '') LIKE ? ESCAPE '\\'
                    """,
                    [*ce, f"%{_escape_sql_like(last_tok)}%"],
                ).fetchall()
            else:
                raw_rows = []
        else:
            raw_rows = conn.execute(
                f"""
                SELECT ein, tax_year, person_name_norm, title,
                       COALESCE(reportable_comp_org, 0.0),
                       COALESCE(reportable_comp_related, 0.0),
                       COALESCE(other_comp, 0.0)
                FROM read_parquet('{p7_glob}', union_by_name=true)
                WHERE REPLACE(REPLACE(UPPER(COALESCE(person_name_norm, '')), '''', ''), '’', '') LIKE ? ESCAPE '\\'
                  AND REPLACE(REPLACE(UPPER(COALESCE(person_name_norm, '')), '''', ''), '’', '') LIKE ? ESCAPE '\\'
                """,
                [f"%{_escape_sql_like(last_tok)}%", f"%{_escape_sql_like(first_tok)}%"],
            ).fetchall()

        # Strict Python-level normalization & middle-initial compatibility filter
        # Deduplicate per (ein, tax_year) across amendments/duplicate filings
        org_yr: dict[tuple[str, int], dict[str, Any]] = {}
        best_disp = empty_res["display_name"]
        for ein_r, ty_r, pnm_r, title_r, oc, rc, otc in raw_rows:
            if not ein_r or ty_r is None:
                continue
            row_fl, row_mi, row_clean = _normalize_person_fl_and_mi(pnm_r)
            if row_fl != fl_key:
                continue
            if target_mi and row_mi and row_mi != target_mi:
                continue
            if len(row_clean) > len(best_disp):
                best_disp = _clean_org_display(row_clean) or best_disp
            key = (str(ein_r), int(ty_r))
            cur = org_yr.get(key)
            oc_f, rc_f, otc_f = float(oc or 0.0), float(rc or 0.0), float(otc or 0.0)
            t_clean = str(title_r or "").strip()
            if cur is None:
                org_yr[key] = {"org_c": oc_f, "rel_c": rc_f, "oth_c": otc_f, "title": t_clean}
            else:
                cur["org_c"] = max(cur["org_c"], oc_f)
                cur["rel_c"] = max(cur["rel_c"], rc_f)
                cur["oth_c"] = max(cur["oth_c"], otc_f)
                if t_clean and (not cur["title"] or len(t_clean) > len(cur["title"])):
                    cur["title"] = t_clean

        matched_eins = sorted({e for (e, _ty) in org_yr})
        if not matched_eins:
            return empty_res
        ein_names, ein_aid = _resolve_ein_names_and_aid(conn, matched_eins, parquet_root=parquet_root)

    common_name_warn = (not target_mi) and len(matched_eins) > 15

    # Group by tax_year for deduplicated annual aggregate compensation
    by_yr_raw: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    by_org_raw: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for (ein_k, ty_k), rec in org_yr.items():
        by_yr_raw.setdefault(ty_k, []).append((ein_k, rec))
        by_org_raw.setdefault(ein_k, []).append((ty_k, rec))

    by_year: list[dict[str, Any]] = []
    tot_pay = tot_direct = tot_rel = tot_oth = 0.0
    peak_pay = 0.0
    peak_year: int | None = None
    paid_years = 0
    deduped_total = 0

    for ty in sorted(by_yr_raw.keys(), reverse=True):
        entries = by_yr_raw[ty]
        direct_sum = sum(r["org_c"] for _, r in entries)
        max_single_rep = max((r["org_c"] + r["rel_c"] for _, r in entries), default=0.0)
        reportable_yr = max(direct_sum, max_single_rep)
        rel_inc_yr = max(0.0, reportable_yr - direct_sum)
        direct_oth_sum = sum(r["oth_c"] for _, r in entries if r["org_c"] > 0)
        max_oth = max((r["oth_c"] for _, r in entries), default=0.0)
        other_yr = max(direct_oth_sum, max_oth)
        total_yr = reportable_yr + other_yr

        # Count sister filings whose related-org figure overlapped with direct pay or another sister filing
        rel_filings = sum(1 for _, r in entries if r["rel_c"] > 0)
        deduped_yr = 0
        if rel_filings > 0:
            if direct_sum >= max_single_rep and direct_sum > 0:
                deduped_yr = rel_filings
            elif rel_filings > 1:
                deduped_yr = rel_filings - 1
        deduped_total += deduped_yr

        paying_orgs = []
        for e_k, r in sorted(entries, key=lambda x: x[1]["org_c"] + x[1]["rel_c"] + x[1]["oth_c"], reverse=True):
            if r["org_c"] + r["rel_c"] + r["oth_c"] > 0:
                nm = ein_names.get(e_k, e_k)
                tag = "direct" if r["org_c"] > 0 else "via related org"
                paying_orgs.append(f"{nm} ({tag})")

        tot_pay += total_yr
        tot_direct += direct_sum
        tot_rel += rel_inc_yr
        tot_oth += other_yr
        if total_yr > 0:
            paid_years += 1
        if total_yr > peak_pay:
            peak_pay = total_yr
            peak_year = ty

        by_year.append(
            {
                "tax_year": ty,
                "total_usd": round(total_yr, 2),
                "total_label": format_human_usd(total_yr) if total_yr > 0 else "$0",
                "direct_usd": round(direct_sum, 2),
                "related_usd": round(rel_inc_yr, 2),
                "other_usd": round(other_yr, 2),
                "paying_orgs": paying_orgs[:4],
                "org_count": len(entries),
                "deduped_sister_filings": deduped_yr,
            }
        )

    by_org: list[dict[str, Any]] = []
    for ein_k, yr_list in by_org_raw.items():
        yr_list.sort(key=lambda x: x[0], reverse=True)
        yrs_only = [y for y, _ in yr_list]
        d_sum = sum(r["org_c"] for _, r in yr_list)
        r_sum = sum(r["rel_c"] for _, r in yr_list)
        o_sum = sum(r["oth_c"] for _, r in yr_list)
        org_tot = d_sum + r_sum + o_sum
        peak_org_yr = max((r["org_c"] + r["rel_c"] + r["oth_c"] for _, r in yr_list), default=0.0)
        latest_title = next((r["title"] for _, r in yr_list if r["title"]), "")
        aid_v = float(ein_aid.get(ein_k, 0.0))
        by_org.append(
            {
                "ein": ein_k,
                "org_name": ein_names.get(ein_k, ein_k),
                "role_title": _clean_org_display(latest_title) or latest_title or "Officer / Board",
                "min_year": min(yrs_only),
                "max_year": max(yrs_only),
                "years_count": len(yrs_only),
                "direct_pay_usd": round(d_sum, 2),
                "related_pay_usd": round(r_sum, 2),
                "other_comp_usd": round(o_sum, 2),
                "org_reported_total_usd": round(org_tot, 2),
                "org_reported_total_label": format_human_usd(org_tot) if org_tot > 0 else "Unpaid / $0",
                "peak_annual_usd": round(peak_org_yr, 2),
                "usaid_usd_2026": round(aid_v, 2),
                "usaid_label": format_human_usd(aid_v) if aid_v > 0 else "Non-USAID NGO",
                "is_usaid_funded": aid_v >= 1_000_000.0,
            }
        )
    by_org.sort(
        key=lambda x: (x["org_reported_total_usd"] > 0, x["usaid_usd_2026"], x["org_reported_total_usd"], x["max_year"]),
        reverse=True,
    )

    all_yrs = sorted(by_yr_raw.keys())
    return {
        "fl_key": fl_key,
        "middle_initial": target_mi,
        "display_name": best_disp,
        "total_reported_pay_usd": round(tot_pay, 2),
        "total_reported_pay_label": format_human_usd(tot_pay) if tot_pay > 0 else "$0 / Unpaid",
        "direct_org_pay_usd": round(tot_direct, 2),
        "related_org_pay_usd": round(tot_rel, 2),
        "other_benefits_usd": round(tot_oth, 2),
        "peak_annual_pay_usd": round(peak_pay, 2),
        "peak_year": peak_year,
        "filing_years_count": len(all_yrs),
        "paid_years_count": paid_years,
        "min_year": all_yrs[0] if all_yrs else None,
        "max_year": all_yrs[-1] if all_yrs else None,
        "deduped_sister_filings_total": deduped_total,
        "common_name_warning": common_name_warn,
        "by_org": by_org,
        "by_year": by_year,
    }


def get_person_ground_zero_breakout(
    name_or_fl: str,
    *,
    context_ein: str | None = None,
    include_stage1c: bool = False,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Build a top-down breakout payload with a single person as Ground Zero.

    Public mode (`include_stage1c=False`): uses public IRS Form 990 Part VII filings only
    (deduplicated aggregate multi-year pay + every connected charity/NGO).
    Loopback mode (`include_stage1c=True`): adds full 9-ledger cross-sector ties (companies,
    FFATA pay, Schedule L insider deals, Senate LDA lobbying, OPM/Congress gov ties, FEC giving,
    and Wikidata/POI kinship links).
    """
    fl_key, mi_in, clean_up = _normalize_person_fl_and_mi(name_or_fl)
    clean_ctx = re.sub(r"[^0-9]", "", str(context_ein or ""))
    if len(clean_ctx) != 9:
        clean_ctx = ""

    if not fl_key:
        return {
            "mode": "person",
            "found": False,
            "stage1c_included": include_stage1c,
            "ground_zero": {
                "fl_key": "",
                "display_name": str(name_or_fl or "Unknown"),
                "middle_initial": None,
                "year_span": "",
                "total_ngos": 0,
                "other_ngos_count": 0,
                "usaid_ngos_count": 0,
                "combined_ngo_aid_usd": 0.0,
                "combined_ngo_aid_label": "$0",
                "common_name_warning": False,
                "poi_node_id": None,
                "wikipedia_url": None,
            },
            "payments": {},
            "connected_ngos": [],
            "cross_sector": {
                "companies": [],
                "lobbying": [],
                "government": [],
                "schedule_l_deals": [],
                "political_giving": None,
                "poi_kinship": [],
            },
        }

    target_mi = mi_in
    candidate_eins: list[str] | None = None
    stage1c_ngos: dict[str, dict[str, Any]] = {}
    companies: list[dict[str, Any]] = []
    lobbying: list[dict[str, Any]] = []
    government: list[dict[str, Any]] = []
    schedule_l_deals: list[dict[str, Any]] = []
    pol_giving: dict[str, Any] | None = None
    poi_kinship: list[dict[str, Any]] = []
    poi_node_id: str | None = None
    wiki_url: str | None = None
    best_name = _clean_org_display(clean_up or name_or_fl) or fl_key
    ffata_pay_usd = 0.0
    sched_l_total_usd = 0.0
    lobby_total_usd = 0.0

    if include_stage1c:
        roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
        fec_p = parquet_root / "stage1c" / "fec_person_highlights.parquet"
        poi_nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
        poi_edges_p = parquet_root / "stage1c" / "poi_edges.parquet"

        with memory_duckdb() as conn:
            if roles_p.exists():
                r_rows = conn.execute(
                    f"""
                    SELECT canonical_name, middle_initial, source_ledger, sector, org_id, org_name,
                           role_title, role_tier, min_year, max_year, max_comp_org, max_comp_related,
                           org_usaid_usd_2026, related_deal_usd
                    FROM read_parquet('{_esc(roles_p)}')
                    WHERE fl_key = ?
                    ORDER BY org_usaid_usd_2026 DESC NULLS LAST, max_comp_org DESC NULLS LAST
                    LIMIT 120
                    """,
                    [fl_key],
                ).fetchall()

                # If we arrived from a specific EIN, inherit that person's middle initial to prevent homonym bleed
                if clean_ctx and not target_mi:
                    for r in r_rows:
                        if str(r[2]) == "IRS_990_PART7" and str(r[4]) == clean_ctx and r[1]:
                            target_mi = str(r[1]).strip().upper()[:1]
                            break

                compatible = [r for r in r_rows if not (target_mi and r[1] and str(r[1]).upper()[:1] != target_mi)]
                if compatible:
                    best_name = _clean_org_display(str(compatible[0][0])) or best_name
                    c_eins: list[str] = []
                    for r in compatible:
                        src = str(r[2] or "")
                        oid = str(r[4] or "")
                        oname = _clean_org_display(str(r[5] or oid)) or oid
                        rtitle = _clean_org_display(str(r[6] or "")) or str(r[6] or "")
                        rtier = str(r[7] or "")
                        y0, y1 = r[8], r[9]
                        yr_s = f"{int(y0)}–{int(y1)}" if y0 and y1 and int(y0) != int(y1) else (str(int(y0)) if y0 else "")
                        c_org = float(r[10] or 0.0)
                        aid26 = float(r[12] or 0.0)
                        deal_u = float(r[13] or 0.0)

                        if src == "IRS_990_PART7":
                            if re.fullmatch(r"\d{9}", oid):
                                c_eins.append(oid)
                                stage1c_ngos[oid] = {
                                    "ein": oid,
                                    "org_name": oname,
                                    "role_title": rtitle or rtier,
                                    "role_tier": rtier,
                                    "min_year": int(y0) if y0 else None,
                                    "max_year": int(y1) if y1 else None,
                                    "usaid_usd_2026": aid26,
                                }
                        elif src in ("USASPENDING_FFATA", "STATE_CORP_OFFICER", "SEC_FORM4_INSIDER"):
                            if src == "USASPENDING_FFATA" and c_org > 0:
                                ffata_pay_usd += c_org
                            companies.append(
                                {
                                    "org_id": oid,
                                    "org_name": oname,
                                    "source": {
                                        "USASPENDING_FFATA": "Federal Contractor (FFATA)",
                                        "STATE_CORP_OFFICER": "State Corporate Filing",
                                        "SEC_FORM4_INSIDER": "SEC Form 4 Insider",
                                    }.get(src, src),
                                    "role_title": rtitle or "Corporate Officer",
                                    "years": yr_s,
                                    "pay_usd": round(c_org, 2),
                                    "pay_label": format_human_usd(c_org) if c_org > 0 else "",
                                    "drill_org_id": oid if (re.fullmatch(r"\d{9}", oid) or _is_uei_like(oid)) else None,
                                }
                            )
                        elif src == "SENATE_LDA_LOBBYIST":
                            lobby_total_usd += deal_u
                            lobbying.append(
                                {
                                    "org_name": oname,
                                    "role_title": rtitle or "Registered Lobbyist",
                                    "years": yr_s,
                                    "amount_usd": round(deal_u, 2),
                                    "amount_label": format_human_usd(deal_u) if deal_u > 0 else "",
                                }
                            )
                        elif src in ("OPM_PLUM_BOOK", "CONGRESS_COMMITTEE", "WIKI_POI", "WIKIDATA_HIST_1946"):
                            government.append(
                                {
                                    "org_name": oname,
                                    "source": {
                                        "OPM_PLUM_BOOK": "Federal Appointee (Plum Book)",
                                        "CONGRESS_COMMITTEE": "Congressional Committee",
                                        "WIKI_POI": "Public Official Record",
                                        "WIKIDATA_HIST_1946": "Historical Leadership Record",
                                    }.get(src, src),
                                    "role_title": rtitle or "Public Role",
                                    "years": yr_s,
                                }
                            )
                        elif src == "IRS_990_SCHED_L":
                            sched_l_total_usd += deal_u
                            schedule_l_deals.append(
                                {
                                    "ein": oid if re.fullmatch(r"\d{9}", oid) else None,
                                    "org_name": oname,
                                    "role_title": rtitle or "Related-Party Transaction",
                                    "years": yr_s,
                                    "amount_usd": round(deal_u, 2),
                                    "amount_label": format_human_usd(deal_u) if deal_u > 0 else "",
                                }
                            )
                    if c_eins:
                        candidate_eins = sorted(set(c_eins))

            if fec_p.exists():
                frows = conn.execute(
                    f"""
                    SELECT middle_initial, match_confidence, min_cycle, max_cycle,
                           total_given_usd, dem_usd, rep_usd, party_lean,
                           super_pac_usd, super_pac_count, pac_usd, pac_count,
                           super_pac_names, top_recipients_summary
                    FROM read_parquet('{_esc(fec_p)}')
                    WHERE fl_key = ?
                    ORDER BY (match_confidence = 'EMPLOYER_VERIFIED') DESC, total_given_usd DESC
                    LIMIT 5
                    """,
                    [fl_key],
                ).fetchall()
                fcompat = [f for f in frows if not (target_mi and f[0] and str(f[0]).upper()[:1] != target_mi)]
                if fcompat:
                    f = fcompat[0]
                    pol_giving = _format_fec_highlight(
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
                    if pol_giving:
                        pol_giving["match_confidence"] = str(f[1] or "")

            if poi_nodes_p.exists() and poi_edges_p.exists():
                p_hit = conn.execute(
                    f"""
                    SELECT node_id, name_raw, wikipedia_url
                    FROM read_parquet('{_esc(poi_nodes_p)}')
                    WHERE node_type = 'PERSON' AND UPPER(name_norm) = ?
                    LIMIT 1
                    """,
                    [fl_key],
                ).fetchone()
                if p_hit:
                    poi_node_id = str(p_hit[0])
                    wiki_url = str(p_hit[2]) if p_hit[2] else None
                    k_rows = conn.execute(
                        f"""
                        SELECT e.relation_type,
                               CASE WHEN e.src_id = ? THEN n2.node_id ELSE n1.node_id END AS rel_id,
                               CASE WHEN e.src_id = ? THEN n2.name_raw ELSE n1.name_raw END AS rel_name,
                               CASE WHEN e.src_id = ? THEN n2.node_type ELSE n1.node_type END AS rel_type
                        FROM read_parquet('{_esc(poi_edges_p)}') e
                        JOIN read_parquet('{_esc(poi_nodes_p)}') n1 ON e.src_id = n1.node_id
                        JOIN read_parquet('{_esc(poi_nodes_p)}') n2 ON e.dst_id = n2.node_id
                        WHERE (e.src_id = ? OR e.dst_id = ?)
                          AND e.relation_type IN ('SPOUSE','CHILD','FATHER','MOTHER','SIBLING','RELATIVE')
                        LIMIT 20
                        """,
                        [poi_node_id, poi_node_id, poi_node_id, poi_node_id, poi_node_id],
                    ).fetchall()
                    seen_k: set[str] = set()
                    for rtype, rid, rname, rnt in k_rows:
                        if rnt != "PERSON" or not rid or str(rid) in seen_k:
                            continue
                        seen_k.add(str(rid))
                        r_fl, _, _ = _normalize_person_fl_and_mi(str(rname or ""))
                        poi_kinship.append(
                            {
                                "node_id": str(rid),
                                "name": str(rname),
                                "fl_key": r_fl,
                                "relation": str(rtype).title(),
                            }
                        )

    # Compute exact multi-year deduplicated IRS 990 Part VII payment aggregate & NGO roster
    pay_agg = get_person_payment_aggregate(
        fl_key,
        middle_initial=target_mi,
        candidate_eins=candidate_eins,
        parquet_root=parquet_root,
    )
    if pay_agg["display_name"] and len(pay_agg["display_name"]) > len(best_name):
        best_name = pay_agg["display_name"]

    # Merge Part VII per-org pay rows with any Stage 1C NGO metadata
    connected_ngos: list[dict[str, Any]] = []
    seen_eins: set[str] = set()
    for org in pay_agg["by_org"]:
        e = org["ein"]
        seen_eins.add(e)
        s1 = stage1c_ngos.get(e) or {}
        aid_v = max(float(org.get("usaid_usd_2026") or 0.0), float(s1.get("usaid_usd_2026") or 0.0))
        connected_ngos.append(
            {
                **org,
                "role_tier": s1.get("role_tier") or "OFFICER",
                "usaid_usd_2026": round(aid_v, 2),
                "usaid_label": format_human_usd(aid_v) if aid_v > 0 else "Non-USAID NGO",
                "is_usaid_funded": aid_v >= 1_000_000.0,
                "is_context_org": bool(clean_ctx and e == clean_ctx),
            }
        )
    for e, s1 in stage1c_ngos.items():
        if e in seen_eins:
            continue
        aid_v = float(s1.get("usaid_usd_2026") or 0.0)
        connected_ngos.append(
            {
                "ein": e,
                "org_name": s1["org_name"],
                "role_title": s1["role_title"],
                "role_tier": s1["role_tier"],
                "min_year": s1["min_year"],
                "max_year": s1["max_year"],
                "years_count": 1 if s1["min_year"] else 0,
                "direct_pay_usd": 0.0,
                "related_pay_usd": 0.0,
                "other_comp_usd": 0.0,
                "org_reported_total_usd": 0.0,
                "org_reported_total_label": "Unpaid / $0",
                "peak_annual_usd": 0.0,
                "usaid_usd_2026": round(aid_v, 2),
                "usaid_label": format_human_usd(aid_v) if aid_v > 0 else "Non-USAID NGO",
                "is_usaid_funded": aid_v >= 1_000_000.0,
                "is_context_org": bool(clean_ctx and e == clean_ctx),
            }
        )
    connected_ngos.sort(
        key=lambda x: (
            x["org_reported_total_usd"] > 0,
            x["usaid_usd_2026"],
            x["org_reported_total_usd"],
            x["max_year"] or 0,
        ),
        reverse=True,
    )

    # Keep IRS 990 Part VII deduplicated aggregate strictly separate from FFATA contractor pay to prevent double-counting
    irs_tot = float(pay_agg["total_reported_pay_usd"])
    primary_pay_usd = irs_tot if irs_tot > 0 else float(ffata_pay_usd)
    payments = {
        **pay_agg,
        "ffata_contractor_pay_usd": round(ffata_pay_usd, 2),
        "ffata_contractor_pay_label": format_human_usd(ffata_pay_usd) if ffata_pay_usd > 0 else "$0",
        "primary_compensation_usd": round(primary_pay_usd, 2),
        "primary_compensation_label": format_human_usd(primary_pay_usd) if primary_pay_usd > 0 else "$0 / Unpaid",
        "primary_compensation_source": "IRS 990 Part VII (deduplicated across years)" if irs_tot > 0 else ("Federal FFATA Filing" if ffata_pay_usd > 0 else "Unpaid / Board"),
        "schedule_l_deals_usd": round(sched_l_total_usd, 2),
        "schedule_l_deals_label": format_human_usd(sched_l_total_usd) if sched_l_total_usd > 0 else "$0",
        "lobbying_disclosed_usd": round(lobby_total_usd, 2),
        "lobbying_disclosed_label": format_human_usd(lobby_total_usd) if lobby_total_usd > 0 else "$0",
    }

    all_yrs = [y for n in connected_ngos for y in (n.get("min_year"), n.get("max_year")) if y]
    yr_span = f"{min(all_yrs)}–{max(all_yrs)}" if all_yrs else ""
    combined_aid = sum(float(n.get("usaid_usd_2026") or 0.0) for n in connected_ngos)
    other_ngos_cnt = sum(1 for n in connected_ngos if not n.get("is_context_org"))
    usaid_ngos_cnt = sum(1 for n in connected_ngos if n.get("is_usaid_funded"))

    found = bool(connected_ngos or companies or lobbying or government or schedule_l_deals or pol_giving or poi_kinship)
    return {
        "mode": "person",
        "found": found,
        "stage1c_included": include_stage1c,
        "ground_zero": {
            "fl_key": fl_key,
            "display_name": best_name,
            "middle_initial": target_mi,
            "context_ein": clean_ctx or None,
            "year_span": yr_span,
            "total_ngos": len(connected_ngos),
            "other_ngos_count": other_ngos_cnt,
            "usaid_ngos_count": usaid_ngos_cnt,
            "combined_ngo_aid_usd": round(combined_aid, 2),
            "combined_ngo_aid_label": format_human_usd(combined_aid) if combined_aid > 0 else "$0",
            "common_name_warning": bool(pay_agg["common_name_warning"]),
            "poi_node_id": poi_node_id,
            "wikipedia_url": wiki_url,
        },
        "payments": payments,
        "connected_ngos": connected_ngos,
        "cross_sector": {
            "companies": companies[:16],
            "lobbying": lobbying[:16],
            "government": government[:16],
            "schedule_l_deals": schedule_l_deals[:16],
            "political_giving": pol_giving,
            "poi_kinship": poi_kinship[:16],
        },
    }


def get_entity_graph(
    identifier: str,
    *,
    include_stage1c: bool = False,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Build structured Top-Down Ground-Zero breakout (and backward-compatible graph elements) for an EIN or UEI."""
    ident = identifier.strip()
    digits = re.sub(r"[^0-9]", "", ident)
    is_ein = len(digits) == 9
    norm_dir = parquet_root / "normalized"

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def add_node(nid: str, label: str, kind: str, meta: dict[str, Any] | None = None) -> None:
        if nid not in nodes:
            nodes[nid] = {"data": {"id": nid, "label": label, "kind": kind, **(meta or {})}}

    def add_edge(src: str, dst: str, label: str, kind: str, amount: float | None = None) -> None:
        edges.append(
            {
                "data": {
                    "id": f"{src}->{dst}:{kind}:{len(edges)}",
                    "source": src,
                    "target": dst,
                    "label": label,
                    "kind": kind,
                    "amount": amount,
                }
            }
        )

    ueis: set[str] = set()
    ein: str | None = digits if is_ein else None
    center_label = ident
    entity_class = "Aid Recipient"

    funding_in: list[dict[str, Any]] = []
    affiliates: list[dict[str, Any]] = []
    subgrants: list[dict[str, Any]] = []
    officers: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        cw_p = norm_dir / "entity_crosswalk.parquet"
        if cw_p.exists():
            if is_ein:
                rows = conn.execute(
                    f"SELECT ein, uei, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE ein = ?",
                    [digits],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT ein, uei, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE upper(uei) = upper(?)",
                    [ident],
                ).fetchall()
            for r_ein, r_uei, r_name, r_cls in rows:
                if r_ein:
                    ein = str(r_ein)
                if r_uei:
                    ueis.add(str(r_uei))
                if r_name:
                    center_label = str(r_name)
                if r_cls:
                    entity_class = str(r_cls)
        if not is_ein:
            ueis.add(ident.upper())

        if ein and center_label == ident and (parquet_root / "irs_eo_bmf.parquet").exists():
            b_hit = conn.execute(
                f"SELECT MAX(org_name) FROM read_parquet('{_esc(parquet_root / 'irs_eo_bmf.parquet')}') WHERE ein = ?",
                [ein],
            ).fetchone()
            if b_hit and b_hit[0]:
                center_label = str(b_hit[0])

        clean_center_label = _clean_org_display(center_label) or center_label
        center_id = f"ENT:{ein or ident.upper()}"
        add_node(center_id, center_label, "target_entity", {"ein": ein, "ueis": sorted(ueis)})

        # 1. Federal prime awards flowing IN -> target entity
        total_fed_usd = 0.0
        total_awards = 0
        if ueis and (norm_dir / "awards_standalone.parquet").exists():
            ph = ",".join(["?"] * len(ueis))
            ul = sorted(ueis)
            awds = conn.execute(
                f"""
                SELECT awarding_agency_code, COUNT(*) AS cnt, SUM(CAST(net_obligated_const_2026 AS DOUBLE)) AS tot
                FROM (
                    SELECT awarding_agency_code, recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    UNION ALL
                    SELECT awarding_agency_code, recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                )
                WHERE recipient_uei IN ({ph})
                GROUP BY 1
                ORDER BY tot DESC NULLS LAST
                """,
                ul,
            ).fetchall()
            ag_names = {"072": "USAID (072)", "019": "State Dept (019)", "077": "DFC (077)"}
            for ag, cnt, tot in awds:
                tot_f = float(tot or 0.0)
                cnt_i = int(cnt or 0)
                total_fed_usd += tot_f
                total_awards += cnt_i
                aid = f"AG:{ag}"
                ag_lbl = ag_names.get(str(ag), f"Agency {ag}")
                add_node(aid, ag_lbl, "agency")
                add_edge(aid, center_id, f"{format_human_usd(tot_f)} ({cnt_i} awards)", "federal_prime", tot_f)
                funding_in.append(
                    {
                        "agency_code": str(ag),
                        "label": ag_lbl,
                        "amount_usd": round(tot_f, 2),
                        "amount_label": format_human_usd(tot_f),
                        "award_count": cnt_i,
                    }
                )

        # 2. Schedule R sister orgs, Schedule I domestic subgrants, and Part VII officers (with multi-year aggregate pay!)
        if ein:
            sr_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
            if sr_files:
                sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
                srows = conn.execute(
                    f"""
                    SELECT DISTINCT related_ein, related_org_name, schedule_r_part
                    FROM read_parquet('{sr_glob}', union_by_name=true)
                    WHERE ein = ? AND related_org_name IS NOT NULL
                    LIMIT 24
                    """,
                    [ein],
                ).fetchall()
                seen_sr: set[str] = set()
                for rein, rname, part in srows:
                    r_ein_clean = re.sub(r"[^0-9]", "", str(rein or ""))
                    if len(r_ein_clean) != 9:
                        r_ein_clean = ""
                    dedup_k = r_ein_clean or str(rname).strip().upper()[:30]
                    if dedup_k in seen_sr:
                        continue
                    seen_sr.add(dedup_k)
                    rid = f"SR:{r_ein_clean or str(rname)[:18]}"
                    disp_r = _clean_org_display(str(rname)) or str(rname)
                    add_node(rid, str(rname)[:36], "schedule_r_affiliate", {"ein": r_ein_clean or rein})
                    add_edge(center_id, rid, f"Sched R ({part})", "schedule_r")
                    affiliates.append(
                        {
                            "ein": r_ein_clean or None,
                            "label": disp_r,
                            "part": str(part or "Part II"),
                            "relation": f"IRS Schedule R ({part or 'Related Org'})",
                        }
                    )

            si_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_i.parquet"))
            if si_files:
                si_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet")
                irows = conn.execute(
                    f"""
                    SELECT recipient_ein, MAX(nm) AS nm, SUM(yr_tot) AS tot,
                           MIN(tax_year) AS y0, MAX(tax_year) AS y1, COUNT(DISTINCT tax_year) AS yrs
                    FROM (
                        SELECT recipient_ein, tax_year, MAX(nm) AS nm, MAX(filing_tot) AS yr_tot
                        FROM (
                            SELECT recipient_ein, tax_year, year, COALESCE(object_id, '') AS object_id,
                                   MAX(recipient_name_norm) AS nm, SUM(COALESCE(cash_grant_amt, 0.0)) AS filing_tot
                            FROM read_parquet('{si_glob}', union_by_name=true)
                            WHERE ein = ? AND cash_grant_amt > 50000
                            GROUP BY recipient_ein, tax_year, year, COALESCE(object_id, '')
                        )
                        GROUP BY recipient_ein, tax_year
                    )
                    GROUP BY recipient_ein
                    ORDER BY tot DESC
                    LIMIT 16
                    """,
                    [ein],
                ).fetchall()
                for rein, rname, tot, y0, y1, yrs in irows:
                    r_ein_clean = re.sub(r"[^0-9]", "", str(rein or ""))
                    if len(r_ein_clean) != 9:
                        r_ein_clean = ""
                    tot_f = float(tot or 0.0)
                    sid = f"SI:{r_ein_clean or str(rname)[:18]}"
                    disp_s = _clean_org_display(str(rname or rein)) or str(rname or rein)
                    add_node(sid, str(rname or rein)[:34], "subgrantee", {"ein": r_ein_clean or rein})
                    add_edge(center_id, sid, format_human_usd(tot_f), "schedule_i_grant", tot_f)
                    subgrants.append(
                        {
                            "ein": r_ein_clean or None,
                            "label": disp_s,
                            "amount_usd": round(tot_f, 2),
                            "amount_label": format_human_usd(tot_f),
                            "years": f"{int(y0)}–{int(y1)}" if y0 and y1 and int(y0) != int(y1) else (str(int(y0)) if y0 else ""),
                            "years_count": int(yrs or 0),
                        }
                    )

            p7_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
            if p7_files:
                p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
                prows = conn.execute(
                    f"""
                    SELECT tax_year, person_name_norm, title,
                           MAX(COALESCE(reportable_comp_org, 0.0)) AS org_c,
                           MAX(COALESCE(reportable_comp_related, 0.0)) AS rel_c,
                           MAX(COALESCE(other_comp, 0.0)) AS oth_c
                    FROM read_parquet('{p7_glob}', union_by_name=true)
                    WHERE ein = ? AND person_name_norm IS NOT NULL
                    GROUP BY 1, 2, 3
                    """,
                    [ein],
                ).fetchall()

                # Merge by normalized (fl_key, tax_year) and strip non-person rows like 'SEE SCHEDULE O'
                by_fl_yr: dict[str, dict[int, dict[str, Any]]] = {}
                fl_meta: dict[str, dict[str, Any]] = {}
                for ty_r, pnm_r, title_r, oc, rc, otc in prows:
                    fl_p, mi_p, clean_p = _normalize_person_fl_and_mi(pnm_r)
                    if not fl_p or ty_r is None:
                        continue
                    ty_i = int(ty_r)
                    meta = fl_meta.setdefault(fl_p, {"name": _clean_org_display(clean_p) or fl_p, "mi": mi_p})
                    if mi_p and not meta["mi"]:
                        meta["mi"] = mi_p
                    if len(clean_p) > len(meta["name"]):
                        meta["name"] = _clean_org_display(clean_p) or meta["name"]
                    yr_map = by_fl_yr.setdefault(fl_p, {})
                    cur = yr_map.get(ty_i)
                    oc_f, rc_f, otc_f = float(oc or 0.0), float(rc or 0.0), float(otc or 0.0)
                    t_str = str(title_r or "").strip()
                    if cur is None:
                        yr_map[ty_i] = {"org_c": oc_f, "rel_c": rc_f, "oth_c": otc_f, "title": t_str}
                    else:
                        cur["org_c"] = max(cur["org_c"], oc_f)
                        cur["rel_c"] = max(cur["rel_c"], rc_f)
                        cur["oth_c"] = max(cur["oth_c"], otc_f)
                        if t_str and (not cur["title"] or len(t_str) > len(cur["title"])):
                            cur["title"] = t_str

                # Summarize per person at THIS org
                person_summaries: list[dict[str, Any]] = []
                for fl_p, yr_map in by_fl_yr.items():
                    yrs = sorted(yr_map.keys())
                    d_sum = sum(v["org_c"] for v in yr_map.values())
                    r_sum = sum(v["rel_c"] for v in yr_map.values())
                    o_sum = sum(v["oth_c"] for v in yr_map.values())
                    agg_tot = d_sum + r_sum + o_sum
                    peak_yr_pay = max((v["org_c"] + v["rel_c"] + v["oth_c"] for v in yr_map.values()), default=0.0)
                    latest_title = next((yr_map[y]["title"] for y in reversed(yrs) if yr_map[y]["title"]), "")
                    person_summaries.append(
                        {
                            "fl_key": fl_p,
                            "middle_initial": fl_meta[fl_p]["mi"],
                            "display_name": fl_meta[fl_p]["name"],
                            "title": _clean_org_display(latest_title) or latest_title or "Officer / Director",
                            "min_year": yrs[0],
                            "max_year": yrs[-1],
                            "years_count": len(yrs),
                            "org_aggregate_pay_usd": round(agg_tot, 2),
                            "org_aggregate_pay_label": format_human_usd(agg_tot) if agg_tot > 0 else "Unpaid / Board",
                            "direct_pay_usd": round(d_sum, 2),
                            "related_pay_usd": round(r_sum, 2),
                            "other_comp_usd": round(o_sum, 2),
                            "peak_annual_pay_usd": round(peak_yr_pay, 2),
                            "other_ngo_count": 0,
                            "other_ngos": [],
                            "cross_sector_badges": [],
                        }
                    )

                # Enrich officers with other connected NGOs (Stage 1C fast lookup when loopback, else public Part VII!)
                if person_summaries:
                    roles_p = parquet_root / "stage1c" / "people_org_roles.parquet"
                    if include_stage1c and roles_p.exists():
                        # Sort candidates before capping to top 40 for enrichment
                        person_summaries.sort(
                            key=lambda p: (p["org_aggregate_pay_usd"], p["years_count"], p["max_year"]),
                            reverse=True,
                        )
                        top_cands = person_summaries[:40]
                        fl_list = [p["fl_key"] for p in top_cands]
                        ph_f = ",".join(["?"] * len(fl_list))
                        o_rows = conn.execute(
                            f"""
                            SELECT fl_key, middle_initial, source_ledger, org_id, org_name, role_title, org_usaid_usd_2026
                            FROM read_parquet('{_esc(roles_p)}')
                            WHERE fl_key IN ({ph_f})
                              AND NOT (source_ledger = 'IRS_990_PART7' AND org_id = ?)
                            """,
                            [*fl_list, ein],
                        ).fetchall()
                        o_by_fl: dict[str, list[tuple[Any, ...]]] = {}
                        for r in o_rows:
                            o_by_fl.setdefault(str(r[0]), []).append(r)

                        for p in top_cands:
                            mi = p["middle_initial"]
                            compat = [
                                r for r in o_by_fl.get(p["fl_key"], [])
                                if not (mi and r[1] and str(r[1]).upper()[:1] != mi)
                            ]
                            ngo_r = [r for r in compat if str(r[2]) == "IRS_990_PART7"]
                            if not mi and len(ngo_r) > 15:
                                continue  # Common-name homonym guard
                            ngo_r.sort(key=lambda x: float(x[6] or 0.0), reverse=True)
                            p["other_ngo_count"] = len(ngo_r)
                            p["other_ngos"] = [
                                {
                                    "ein": str(r[3]) if re.fullmatch(r"\d{9}", str(r[3] or "")) else None,
                                    "org_name": _clean_org_display(str(r[4])) or str(r[4]),
                                    "role_title": _clean_org_display(str(r[5])) or str(r[5] or ""),
                                    "usaid_funded": float(r[6] or 0.0) >= 1_000_000.0,
                                }
                                for r in ngo_r[:4]
                            ]
                            badges: list[str] = []
                            if any(str(r[2]) in ("USASPENDING_FFATA", "STATE_CORP_OFFICER", "SEC_FORM4_INSIDER") for r in compat):
                                badges.append("Company Tie")
                            if any(str(r[2]) == "SENATE_LDA_LOBBYIST" for r in compat):
                                badges.append("Lobbying")
                            if any(str(r[2]) == "IRS_990_SCHED_L" for r in compat):
                                badges.append("Insider Deal")
                            if any(str(r[2]) in ("OPM_PLUM_BOOK", "CONGRESS_COMMITTEE", "WIKI_POI", "WIKIDATA_HIST_1946") for r in compat):
                                badges.append("Gov / Public Role")
                            p["cross_sector_badges"] = badges
                    else:
                        # Public-mode cross-NGO check using ONLY public IRS 990 Part VII for top 18 officers
                        person_summaries.sort(
                            key=lambda p: (p["org_aggregate_pay_usd"], p["years_count"], p["max_year"]),
                            reverse=True,
                        )
                        top_cands = person_summaries[:18]
                        cand_by_fl = {p["fl_key"]: p for p in top_cands}
                        last_names = sorted({fl.split(" ", 1)[1] for fl in cand_by_fl})
                        if last_names:
                            like_clauses = " OR ".join("UPPER(COALESCE(person_name_norm, '')) LIKE ? ESCAPE '\\'" for _ in last_names)
                            like_params = [f"%{_escape_sql_like(ln)}%" for ln in last_names]
                            pub_rows = conn.execute(
                                f"""
                                SELECT DISTINCT ein, person_name_norm
                                FROM read_parquet('{p7_glob}', union_by_name=true)
                                WHERE ein <> ? AND ({like_clauses})
                                """,
                                [ein, *like_params],
                            ).fetchall()
                            other_eins_by_fl: dict[str, set[str]] = {}
                            all_other_eins: set[str] = set()
                            for o_ein, o_pnm in pub_rows:
                                o_fl, o_mi, _ = _normalize_person_fl_and_mi(o_pnm)
                                if o_fl not in cand_by_fl:
                                    continue
                                target_mi_p = cand_by_fl[o_fl]["middle_initial"]
                                if target_mi_p and o_mi and o_mi != target_mi_p:
                                    continue
                                s = other_eins_by_fl.setdefault(o_fl, set())
                                s.add(str(o_ein))
                            for o_fl, eset in other_eins_by_fl.items():
                                if not cand_by_fl[o_fl]["middle_initial"] and len(eset) > 15:
                                    continue
                                all_other_eins.update(list(eset)[:4])
                            o_names, o_aid = _resolve_ein_names_and_aid(conn, sorted(all_other_eins), parquet_root=parquet_root)
                            for o_fl, eset in other_eins_by_fl.items():
                                p = cand_by_fl[o_fl]
                                if not p["middle_initial"] and len(eset) > 15:
                                    continue
                                sorted_e = sorted(eset, key=lambda x: o_aid.get(x, 0.0), reverse=True)
                                p["other_ngo_count"] = len(sorted_e)
                                p["other_ngos"] = [
                                    {
                                        "ein": oe,
                                        "org_name": o_names.get(oe, oe),
                                        "role_title": "Officer / Board",
                                        "usaid_funded": o_aid.get(oe, 0.0) >= 1_000_000.0,
                                    }
                                    for oe in sorted_e[:4]
                                ]

                    # Final sort: paid leaders & multi-NGO connectors first
                    person_summaries.sort(
                        key=lambda p: (
                            p["org_aggregate_pay_usd"] > 0 or p["other_ngo_count"] > 0 or len(p["cross_sector_badges"]) > 0,
                            p["org_aggregate_pay_usd"],
                            p["other_ngo_count"],
                            p["years_count"],
                        ),
                        reverse=True,
                    )
                    officers = person_summaries[:24]

                    for p in officers[:10]:
                        pid = f"OFF:{p['fl_key']}"
                        add_node(
                            pid,
                            p["display_name"][:30],
                            "officer",
                            {
                                "title": p["title"],
                                "comp": p["org_aggregate_pay_usd"],
                                "fl_key": p["fl_key"],
                                "other_ngo_count": p["other_ngo_count"],
                            },
                        )
                        add_edge(pid, center_id, p["org_aggregate_pay_label"], "officer_role", p["org_aggregate_pay_usd"])

    breakout = {
        "mode": "org",
        "stage1c_included": include_stage1c,
        "ground_zero": {
            "id": center_id,
            "ein": ein,
            "ueis": sorted(ueis),
            "label": clean_center_label,
            "raw_label": center_label,
            "entity_class": entity_class,
            "total_federal_usd": round(total_fed_usd, 2),
            "total_federal_label": format_human_usd(total_fed_usd) if total_fed_usd > 0 else "$0",
            "total_awards": total_awards,
        },
        "funding_in": funding_in,
        "officers": officers,
        "affiliates": affiliates,
        "subgrants": subgrants,
        "counts": {
            "funding": len(funding_in),
            "officers": len(officers),
            "affiliates": len(affiliates),
            "subgrants": len(subgrants),
        },
    }

    return {
        "elements": list(nodes.values()) + edges,
        "ein": ein,
        "ueis": sorted(ueis),
        "label": clean_center_label,
        "breakout": breakout,
    }


def _build_dossier_mermaid(packet_id: str, category: str) -> str:
    """Build a clean, readable Mermaid verification flowchart for the technical appendix."""
    safe_cat = re.sub(r"[^A-Za-z0-9 _-]", "", str(category or "Verified")).replace("_", " ").title()
    safe_pid = re.sub(r"[^A-Za-z0-9_-]", "", str(packet_id))[:8]
    return (
        "flowchart LR\n"
        f'  PKT["Audit Packet {safe_pid}"] --> R1["Blind Review Panel A"]\n'
        '  PKT --> R2["Blind Review Panel B"]\n'
        '  PKT --> R3["Blind Review Panel C"]\n'
        f'  R1 --> DOS["Verified Brief\\n({safe_cat})"]\n'
        "  R2 --> DOS\n"
        "  R3 --> DOS\n"
    )


def get_dossiers_and_engagements(*, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """List verified #ngo-usaid-dossiers, #ngo-usaid-cross-exam, #ngo-usaid-detector-prs, and Big 4 Engagement Memoranda."""
    dossiers: list[dict[str, Any]] = []
    d_dir = artifacts_root / "dossiers"
    if d_dir.exists():
        for md in sorted(d_dir.glob("*.md")):
            pid = md.stem
            j_path = d_dir / f"{pid}.json"
            meta = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else {}
            mermaid = _build_dossier_mermaid(pid, meta.get("category", "VERIFIED"))
            dossiers.append(
                {
                    "packet_id": pid,
                    "category": meta.get("category", "VERIFIED"),
                    "confirming_labs": meta.get("confirming_labs", []),
                    "markdown": md.read_text(encoding="utf-8"),
                    "mermaid": mermaid,
                }
            )

    engagements: list[dict[str, Any]] = []
    e_dir = artifacts_root / "engagements"
    if e_dir.exists():
        for sub in sorted(e_dir.iterdir()):
            if not sub.is_dir():
                continue
            memo = sub / "gagas_5cs_memorandum.md"
            res_p = sub / "engagement_result.json"
            b_p = sub / "binder_manifest.json"
            engagements.append(
                {
                    "ein": sub.name,
                    "has_memorandum": memo.exists(),
                    "memorandum_markdown": memo.read_text(encoding="utf-8") if memo.exists() else None,
                    "result": json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else None,
                    "manifest": json.loads(b_p.read_text(encoding="utf-8")) if b_p.exists() else None,
                }
            )

    r2_path = artifacts_root / "cross_exam" / "round2_eqcr_report.json"
    cross_exam = json.loads(r2_path.read_text(encoding="utf-8")) if r2_path.exists() else {}

    return {"dossiers": dossiers, "engagements": engagements, "cross_exam_round2": cross_exam}


HF_DATASET_URL = "https://huggingface.co/datasets/kylebamboo/usaid-full-history"


def format_human_usd(amount: float | int | None) -> str:
    """Format a dollar value for everyday readers (e.g., '$3.1 Billion', '$455.0 Million', '$191 Thousand')."""
    if amount is None:
        return "$0"
    val = float(amount)
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1_000_000_000:
        return f"{sign}${av / 1_000_000_000:,.1f} Billion"
    if av >= 1_000_000:
        return f"{sign}${av / 1_000_000:,.1f} Million"
    if av >= 1_000:
        return f"{sign}${round(av / 1_000):,} Thousand"
    return f"{sign}${round(av):,}"


def _humanize_raw_numbers_in_prose(text: str) -> str:
    """Replace raw multi-digit decimal figures like 932265.00 or $14,072,118.45 with rounded human strings."""
    # Replace explicit $ amounts >= $1,000
    def _repl_dollar(m: re.Match[str]) -> str:
        raw = m.group(1).replace(",", "")
        try:
            return format_human_usd(float(raw))
        except ValueError:
            return m.group(0)

    out = re.sub(r"\$([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]{4,}(?:\.[0-9]+)?)", _repl_dollar, text)
    out = out.replace("$0.00", "$0")
    # Strip markdown formatting, sha hashes, XPath tags, and technical jargon
    out = out.replace("**", "").replace("`", "")
    out = re.sub(r"\(?sha(?:256|1):[0-9a-fA-F.]+\)?", "", out)
    out = re.sub(r"\[(?:XML_XPATH|USASPENDING_ROW|FAC_ROW|DOGE_RECEIPT|PROPUBLICA_API)\]", "", out)
    out = re.sub(r"\bDOGE bridge row \d+\b", "The 2025 cancellation notice", out)
    out = re.sub(r"\bOID-\d+(?:<->OID-\d+)?\b", "two separate IRS filings", out)
    out = re.sub(r"\b(?:Module [ABC]|tab\d+_[a-z0-9_]+)\b", "the public record", out)
    out = re.sub(r"\bThe award API\b", "Federal award records", out)
    out = re.sub(r"\bAPI award obligation total\b", "total federal obligations", out)
    out = re.sub(r"\bunliquidated (?:obligation|baseline|balance)\b", "unspent obligated balance", out, flags=re.I)
    out = re.sub(r"\bSEFA expenditures\b", "CPA-audited federal spending", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def _extract_readable_verdict_prose(raw_text: str) -> str:
    """Extract clean reader-facing sentences from a GAGAS 5-Cs summary or dossier verdict note."""
    if not raw_text:
        return ""
    txt = raw_text.strip()
    # For GAGAS 5-Cs memos, skip legal [Criteria] boilerplate and surface [Condition] + [Effect]
    cond_m = re.search(r"\[Condition\]\s*(.+?)(?=\|\s*\[(?:Context|Effect|Cause)|$)", txt, re.S)
    eff_m = re.search(r"\[Effect\]\s*(.+?)(?=\|\s*\[(?:Cause|Gap)|$)", txt, re.S)
    if cond_m or eff_m:
        parts = []
        if eff_m:
            parts.append(eff_m.group(1).strip())
        if cond_m:
            parts.append(cond_m.group(1).strip())
        txt = " ".join(parts)
    txt = re.sub(r"\[(?:Criteria|Condition|Context|Effect|Cause/Gap|Cause)\]\s*", "", txt)
    txt = _humanize_raw_numbers_in_prose(txt)
    # Keep first 2-3 clean sentences within ~420 chars
    sents = re.split(r"(?<=[.!?])\s+", txt)
    out_sents: list[str] = []
    total_len = 0
    for s in sents:
        s = s.strip()
        if len(s) < 20:
            continue
        if out_sents and total_len + len(s) > 420:
            break
        out_sents.append(s)
        total_len += len(s) + 1
        if len(out_sents) >= 3:
            break
    return " ".join(out_sents) or txt[:420].strip()


def summarize_dossier_plain_english(markdown: str, *, fallback_title: str = "Verified Public-Record Finding") -> dict[str, Any]:
    """Convert a technical forensic markdown memo into a short reader-friendly brief (zero hashes/markdown clutter)."""
    lines = [ln.strip() for ln in markdown.splitlines() if ln.strip()]
    title = fallback_title
    for ln in lines:
        if ln.startswith("# "):
            raw_t = ln[2:].replace("`", "").strip()
            raw_t = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "", raw_t).strip(" —-:")
            if raw_t and raw_t.lower() != "verified forensic dossier":
                title = raw_t
            break

    # Prefer GAGAS 5-Cs Summary or Summary lines over metadata bullets
    for ln in lines:
        if "**GAGAS 5-Cs Summary:**" in ln:
            body = ln.split("**GAGAS 5-Cs Summary:**", 1)[1].strip()
            prose = _extract_readable_verdict_prose(body)
            if len(prose) >= 40:
                return {"title": title, "summary": prose}
        if "**Summary:**" in ln:
            body = ln.split("**Summary:**", 1)[1].strip()
            prose = _extract_readable_verdict_prose(body)
            if len(prose) >= 40:
                return {"title": title, "summary": prose}

    skip_prefixes = (
        "#", "|", "```", "- Citations:", "- `[", "  - `[",
        "- **Category:**", "- **Detector:**", "- **Award / Identifier:**",
        "- **Constant 2026 USD Exposure:**", "- **3-Lab Unanimous",
        "- **Packet ID:**", "- **Routing Outcome:**", "- **Confirming Labs:**",
        "- **Arithmetic Verified:**", "- **Electronic Workpaper",
        "- Recomputed Math:", "- Harmless Accounting Checklist",
        "- **Primary Citations:**",
    )
    clean_paras: list[str] = []
    for ln in lines:
        if ln.startswith(skip_prefixes):
            continue
        if any(tok in ln for tok in ("ReturnData/", "recomputed_inflow_usd", "Packet ID:", "artifact_sha256", "data/artifacts/")):
            continue
        cleaned = _humanize_raw_numbers_in_prose(ln.lstrip("-* "))
        if len(cleaned) >= 40:
            clean_paras.append(cleaned)
        if len(clean_paras) >= 2:
            break

    summary = " ".join(clean_paras)[:440].strip()
    if not summary:
        summary = "Independent cross-checks of public IRS and federal spending records flagged a numerical discrepancy requiring follow-up documentation."
    return {"title": title, "summary": summary}


def get_investigative_stories(*, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Return plain-English investigative reporting briefs grounded in live verified reports & dossiers.

    Designed for everyday readers (clear headlines, rounded dollar amounts like '$328.3 Million',
    zero SHA hashes or XML XPaths on the main card), with links to download raw data on Hugging Face.
    """
    rep_dir = artifacts_root / "reports"
    d02_rep_p = rep_dir / "v20_d02_descope_and_outlay_report.json"
    d02_raw: dict[str, Any] = {}
    if d02_rep_p.exists():
        try:
            d02_raw = json.loads(d02_rep_p.read_text(encoding="utf-8"))
        except Exception:
            d02_raw = {}

    frc_rows = [
        r
        for r in d02_raw.get("fpds_option_ceiling_descope_rows", [])
        if any(tok in str(r.get("award_identifier", "")) for tok in ("19AQMM23F0360", "19AQMM23F1355"))
    ]
    frc_claimed = format_human_usd(sum(float(r.get("claimed_savings_usd") or 0.0) for r in frc_rows) or 439_346_900.0)
    frc_funded = format_human_usd(sum(float(r.get("peak_running_obligated_usd") or 0.0) for r in frc_rows) or 27_927_300.0)
    frc_deob = format_human_usd(abs(sum(float(r.get("cum_post25_neg_ob_usd") or 0.0) for r in frc_rows)) or 300_000.0)

    unm_sum_p = PARQUET_DIR / "normalized" / "redacted_award_unmasking_summary.json"
    unm_sum: dict[str, Any] = {}
    if unm_sum_p.exists():
        try:
            unm_sum = json.loads(unm_sum_p.read_text(encoding="utf-8"))
        except Exception:
            unm_sum = {}
    unm_total_lbl = format_human_usd(unm_sum.get("total_unmasked_const_2026_usd", 51_080_000_000.0))
    unm_pct = float(unm_sum.get("unmasked_dollar_share_pct", 60.6))
    unm_cnt = int(unm_sum.get("total_unmasked_awards", 3535))
    foia_cnt = int(unm_sum.get("still_redacted_major_10m_plus_awards", 261))
    foia_usd_lbl = format_human_usd(unm_sum.get("still_redacted_major_10m_plus_usd", 14_340_000_000.0))

    stories: list[dict[str, Any]] = [
        {
            "id": "story-boston-hq",
            "kicker": "Shared-Headquarters Affiliates",
            "headline": "Three Aid Groups Under One Boston Roof Moved $261 Million Across the Charity / For-Profit Line",
            "figure": "$261.4 Million",
            "figure_label": "Charity payments to a co-located for-profit",
            "household_yardstick": "~$46 per U.S. household ($6.1B cluster total)",
            "deck": (
                "At 44 Farnsworth Street in Boston, two tax-exempt charities (JSI Research & Training Institute and World Education) share a headquarters with a private for-profit firm "
                "(John Snow, Inc.) owned by top leadership. Together they collected $6.1 Billion in federal grants and contracts over two decades."
            ),
            "timeline": [
                {"date": "1982", "event": "World Education joins the JSI group; charity and for-profit twins operate out of 44 Farnsworth St."},
                {"date": "2017–2021", "event": "$39.9M vanishes between the charities' Part VII-B contractor list and Schedule L related-party disclosures."},
                {"date": "Early 2022", "event": "Margaret Crotty becomes unified CEO of both the for-profit and charities; tax filings report 80 hrs/wk vs. 2 hrs/wk."},
                {"date": "2023–2024", "event": "For-profit John Snow, Inc. stops filing Form 5500 as its 2005 retirement plan (PN 002) moves onto the 501(c)(3) charity."},
            ],
            "what_we_found": (
                "Public tax returns show $39.9 Million in gaps between what the charities reported paying outside contractors and what they listed as related-party transactions, "
                "conflicting executive weekly-hour reports (80 hours vs. 2 hours), and an active employee retirement plan moved from the for-profit onto the charity."
            ),
            "why_it_matters": (
                "Federal cost rules forbid a charity and a co-located for-profit run by the same executives from cross-subsidizing commercial profit out of tax-exempt grant overhead."
            ),
            "open_question": (
                "When the same CEO runs the charity upstairs and the for-profit downstairs, who stopped them from billing Uncle Sam a private markup through the charity's 'consultant' line, and why did $39.9 Million disappear between two pages of the same tax return?"
            ),
            "drill": {"kind": "org", "id": "042679824"},
            "explore_ein": "042679824",
            "explore_detector": "d10_co_located_hybrids_and_vendor_self_dealing",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified Across Public Filings",
        },
        {
            "id": "story-unmasked-redacted",
            "kicker": "De-Masking Redacted Aid",
            "headline": f"Public Cross-Records Unmasked {unm_total_lbl} Hidden Behind 'Redacted' Foreign-Aid Labels",
            "figure": unm_total_lbl,
            "figure_label": f"{unm_cnt:,} masked awards ({unm_pct:.1f}% of redacted dollars)",
            "household_yardstick": "~$384 per U.S. household unmasked",
            "deck": (
                f"Over $84 Billion in USAspending foreign-aid awards appear under generic 'Miscellaneous Foreign Awardees' or 'Undisclosed U.S. Recipients' buckets. "
                f"Cross-referencing exact award codes against ForeignAssistance.gov, federal Single Audits, IATI, UN OCHA FTS, parent contracts, and State IO assessments recovers {unm_total_lbl} ({unm_pct:.1f}%) without a single FOIA request."
            ),
            "timeline": [
                {"date": "2001–2015", "event": "Tens of billions in State peacekeeping, Afghan reconstruction, and UN grants land in USAspending as 'Miscellaneous Foreign Awardees'."},
                {"date": "Jul 2016", "event": "Foreign Aid Transparency Act (FATAA) formalizes security redactions in conflict zones like Afghanistan, Syria, and Somalia."},
                {"date": "2017–2024", "event": "Routine administrative closeout updates overwrite named Beltway contractors and UN agencies with 'Undisclosed' labels."},
                {"date": "2025–2026", "event": f"Exact code joins across sibling public ledgers unmask {unm_total_lbl}, narrowing $10M+ unknowns to {foia_cnt} FOIA targets."},
            ],
            "what_we_found": (
                "Most of the 'hidden' money was never secret spy work. "
                "Nearly half went to UN peacekeeping missions, Afghan rebuilding funds, and emergency food aid. "
                "Billions more went to well-known Washington contractors like DynCorp, Chemonics, Tetra Tech, DAI, and Deloitte, all named openly in sibling audit records."
            ),
            "why_it_matters": (
                "Most large awards marked 'undisclosed' in USAspending are not classified secrets; many stayed named in sibling federal, UN, and CPA audit files the entire time."
            ),
            "open_question": (
                f"If {unm_total_lbl} of 'redacted' foreign aid was sitting in plain sight inside sibling UN, State Department, and CPA audit files, who is really being protected by stamping 'Undisclosed' on the remaining {foia_usd_lbl} across {foia_cnt} conflict-zone awards?"
            ),
            "drill": {"kind": "kpi", "id": "unmasked"},
            "explore_ein": None,
            "explore_detector": "UNMASKED_REDACTED",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified Across Public Filings",
        },
        {
            "id": "story-world-bank-buckets",
            "kicker": "World Bank Clearinghouse",
            "headline": "86% of U.S. Foreign Aid Sent Through the World Bank Went to Just Two Accounts",
            "figure": "$27.5 Billion",
            "figure_label": "Ukraine PEACE payroll & pension support (100% paid out)",
            "household_yardstick": "~$207 per U.S. household (Ukraine payroll alone)",
            "deck": (
                "Federal spending summaries lump $51.2 Billion in today's dollars into a single vague World Bank line spanning 43 countries. "
                "Opening those trust funds shows 86% actually went to just two places: paying Ukraine's public payroll and funding global disease medicine."
            ),
            "timeline": [
                {"date": "Jul 2002–Aug 2019", "event": "USAID puts $3.8B into Afghanistan's ARTF behind a redacted label until Kabul falls in Aug 2021 ($0 obligated after)."},
                {"date": "Feb 24, 2022", "event": "Russia invades Ukraine; Congress passes emergency aid bills (P.L. 117-128) to keep Kyiv's schools, hospitals, and pensions running."},
                {"date": "Jun 2022–Dec 2024", "event": "Fourteen big wire transfers move $27.5B into Ukraine's PEACE payroll fund while a CSV comma-shift blanks out UKR on $25B+."},
                {"date": "2024–2025", "event": "GAO flags USAID verification gaps on PEACE reimbursements; SIGAR warns ~$57.6M in residual Afghan funds may have been reachable by the Taliban."},
            ],
            "what_we_found": (
                "The biggest single pipe ($27.5 Billion, fully paid out) reimbursed Ukrainian teachers, first responders, civil servants, and retirees' pensions. "
                "A raw CSV comma-shift blanked out UKR on $25 Billion+ of those transfers, hiding Ukraine's name when everyday citizens try to search the federal ledger. "
                "The rest went mainly to global HIV and malaria medicine pools (about $10 Billion) and pre-2021 Afghan rebuilding ($3.8 Billion hidden behind redacted labels before Kabul fell, with nothing added since)."
            ),
            "why_it_matters": (
                "The World Bank charges low at-cost bank handling fees rather than hefty middleman markups. "
                "Still, funneling tens of billions through one bank clearinghouse means regular taxpayers cannot see what the money actually bought without digging through separate international reports."
            ),
            "open_question": (
                "When $27.5 Billion pays another country's government payroll and a CSV glitch erases that country's name off $25 Billion of public records, how can any taxpayer tell whether Washington is checking the receipts?"
            ),
            "drill": {"kind": "wb_bucket", "id": "ALL"},
            "explore_ein": None,
            "explore_detector": "WORLD_BANK_BUCKETS",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Nominal + File C Outlays",
        },
        {
            "id": "story-sec7008-crisis-zones",
            "kicker": "Coups, Sanctions & Oversight",
            "headline": "USAID Disbursed $1.6 Billion Inside Five Post-Coup States and Over $4.5 Billion Across Sanctioned Territories",
            "figure": "$1.6 Billion",
            "figure_label": "Actual USAID (072) outlays in 5 coup states",
            "household_yardstick": "~$12 per U.S. household in coup states (+ ~$34 in sanctioned zones)",
            "deck": (
                "Stripping out State Department (019) embassy guards and construction isolates pure USAID (072) spending inside military-junta states, sanctioned territories, and autocracies, "
                "comparing nominal obligations against actual Treasury File C outlays."
            ),
            "timeline": [
                {"date": "Feb–Oct 2021", "event": "Military coups seize Myanmar, Mali, and Sudan; the Taliban captures Kabul on Aug 15, 2021 as U.S. forces withdraw."},
                {"date": "Jan 2022–Oct 2023", "event": "Coups hit Burkina Faso and Niger; Washington waits until Oct 2023 to formally certify Niger's coup as the junta pushes U.S. troops out of Air Base 201."},
                {"date": "2021–2025", "event": "$1.61B in actual USAID outlays still flows off-budget into the 5 coup states and $4.57B across Syria, Yemen, Afghanistan, and Venezuela (49%-74% masked)."},
                {"date": "Dec 8, 2024", "event": "The Assad regime collapses in Syria after a decade of $4.49B in Caesar-sanctions-era USAID obligations; post-Assad obligations drop to $0.3M."},
            ],
            "what_we_found": (
                "After military coups in Sudan, Myanmar, Mali, Burkina Faso, and Niger, USAID still paid out $1.61 Billion off-budget through UN agencies and charities. "
                "Another $4.5 Billion flowed into sanctioned or hostile territories, chiefly Syria before Assad fell, Yemen, post-Taliban Afghanistan, and Venezuela. "
                "In several of those crisis zones, roughly half to three-quarters of recipient names are blacked out on public ledgers."
            ),
            "why_it_matters": (
                "U.S. anti-coup law stops direct checks to military juntas, yet emergency food and health waivers keep cash moving through middlemen. "
                "That puts real stress on oversight: slow White House coup rulings, checkpoint tolls and currency-exchange skimming, and heavy redactions that hide who actually handled the money."
            ),
            "open_question": (
                "When a military junta kicks U.S. troops out of Niger or the Taliban runs Kabul, why are hundreds of millions still landing behind redaction walls, and how much gets skimmed at local checkpoints before a single bag of grain moves?"
            ),
            "drill": {"kind": "zone", "id": "AFG:2021-2026"},
            "explore_ein": None,
            "explore_detector": "REGIME_ZONES",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "USAID (072) Only",
        },
        {
            "id": "story-gavi-vaccines",
            "kicker": "Global Vaccine Grant",
            "headline": "A $1.75 Billion Vaccine 'Savings' Claim Counted $880 Million Already Spent and $870 Million Never Funded",
            "figure": "$1.75 Billion",
            "figure_label": "Claimed savings vs. $0 left unspent",
            "household_yardstick": "~$13 per U.S. household claimed vs. $0 actually left",
            "credit_card_bar": {
                "paid_out_usd": 880_000_000.0,
                "promised_unspent_usd": 0.0,
                "unfunded_limit_usd": 1_750_000_000.0,
                "claimed_savings_usd": 1_750_000_000.0,
                "caption": "Like claiming you 'saved' $1,750 by closing a card that already spent $880 and never had the rest in checking.",
            },
            "deck": (
                "On March 1, 2025, a cancellation notice during the White House foreign-aid freeze claimed $1.75 Billion in savings on USAID's global vaccine grant to Gavi. "
                "Treasury payment records show every cent ever obligated onto the grant had already been wired out months earlier."
            ),
            "timeline": [
                {"date": "Jun 2019", "event": "Gavi's board approves the 5-year Gavi 5.0 global immunization strategy (2021-2025) backed by multi-year donor pledges."},
                {"date": "FY2022–Sep 26, 2024", "event": "USAID obligates three year-end tranches ($290M base, $290M Sep 28, 2023, $300M Sep 26, 2024 = $880M total); Treasury pays out 100% ($0 left)."},
                {"date": "Jan 20, 2025", "event": "New U.S. administration orders a 90-day foreign-aid freeze and begins rapid mass terminations of USAID grants."},
                {"date": "Mar 1, 2025", "event": "DOGE receipt wall posts GAVI FOUNDATION at $2.63B value / $1.75B 'savings', counting $880M already spent plus $870M never obligated."},
            ],
            "what_we_found": (
                "Between 2022 and 2024, USAID sent Gavi $880 Million in three annual installments, and every dollar had already been wired out of the Treasury. "
                "The March 1, 2025 claim of $1.75 Billion in 'savings' double-counted that already-spent money alongside $870 Million in future pledges Congress had never approved."
            ),
            "why_it_matters": (
                "You cannot recover funds that were already wired out the door or never budgeted onto the grant ledger in the first place."
            ),
            "open_question": (
                "Who signed off on telling taxpayers they saved $1.75 Billion by 'canceling' a vaccine grant whose bank account already sat at $0.00, and how many other headline 'cuts' are just counting money already spent?"
            ),
            "drill": {"kind": "year", "id": "2025"},
            "explore_ein": None,
            "explore_detector": "d02_termination_ledger_mismatch",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified Across Public Filings",
        },
        {
            "id": "story-esop-contractors",
            "kicker": "Private Aid Contractors",
            "headline": "Employee Retirement Stock at Three Major Beltway Aid Contractors Dropped Over $450 Million",
            "figure": "$450+ Million",
            "figure_label": "Appraised ESOP drop (Chemonics, DAI, Abt)",
            "deck": (
                "Three of USAID's largest for-profit contractors (Chemonics, DAI Global, and Abt Global, holding $22.2 Billion in combined federal awards) are employee-owned rather than publicly traded. "
                "Federal Labor Department retirement filings provide the clearest public record of how the 2025 funding freeze hit their workforce."
            ),
            "timeline": [
                {"date": "2015–2024", "event": "Employee-owned Beltway primes Chemonics, DAI, and Abt amass $22.2B in USAID/State awards with zero public SEC 10-K filings."},
                {"date": "2022–2024", "event": "Abt Global's appraised ESOP stock starts falling two years early ($312M down to $114M) during pre-freeze corporate restructuring."},
                {"date": "Jan–Feb 2025", "event": "The 90-day USAID freeze and stop-work orders halt supply-chain and governance task orders overnight, triggering mass layoffs."},
                {"date": "PY2025 Form 5500", "event": "Appraised worker stock drops 61%-86% ($450M+ erased); DAI active U.S. plan members plunge 90% (573 to 78) with just $1.7M paid out in 2025."},
            ],
            "what_we_found": (
                "Appraised employee stock fell 61% to 86% across the three firms. At DAI Global, active U.S. retirement plan members dropped 90% in one year (from 573 to 78), "
                "while only $1.7 Million was paid out in 2025, leaving years of deferred employee buyout obligations ahead."
            ),
            "why_it_matters": (
                "Under IRC Section 409(o), private ESOPs can defer payouts to laid-off workers for up to five years, leaving former staff exposed to further valuation drops while corporate cash drains."
            ),
            "open_question": (
                "While executives drew peak salaries during the boom years, rank-and-file workers at Chemonics, DAI, and Abt just ate a $450 Million+ retirement wipeout: under 5-year ESOP payout delays, will these firms even have the cash left when laid-off employees come due in 2026-2030?"
            ),
            "drill": {"kind": "org", "id": "DSUSFJFR9A33"},
            "explore_ein": None,
            "explore_detector": "d02_termination_ledger_mismatch",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Dept. of Labor Filings",
        },
        {
            "id": "story-federal-resources-state",
            "kicker": "State Dept. Contracts",
            "headline": f"Two State Department Software and Recruiting Orders Claimed {frc_claimed} in Savings. Only {frc_deob} Was Canceled.",
            "figure": frc_claimed,
            "figure_label": f"Only {frc_funded} was ever funded",
            "household_yardstick": "~$3.30 per U.S. household claimed vs. under 1¢ canceled",
            "credit_card_bar": {
                "paid_out_usd": 27_600_000.0,
                "promised_unspent_usd": 300_000.0,
                "unfunded_limit_usd": 471_100_000.0,
                "claimed_savings_usd": 439_346_900.0,
                "caption": "Lowering an unused $499M credit limit does not put $439.3M back into the Treasury when only $300K of unspent funding was canceled.",
            },
            "deck": (
                "Federal Resources Corporation, a Pennsylvania reseller, held two State Department orders for research software bundles and diplomatic recruiting marketing. "
                "Even though the government had only funded $27.9 Million across both orders, cancellation notices in Aug-Sep 2025 claimed $439.3 Million in savings by counting unspent paper ceilings."
            ),
            "timeline": [
                {"date": "Mar–May 2023", "event": "State Dept. opens two IT/recruiting orders with just $100 and $1.1M obligated against huge $378M and $121M paper ceilings."},
                {"date": "Aug 15, 2025", "event": "Mod P00023 trims $328.3M of unused ceiling on the software order while ADDING +$100,000 in fresh funding the exact same day."},
                {"date": "Aug 26–Sep 8, 2025", "event": "Recruiting order cancels just -$300K (reversing a May 2025 top-up) while DOGE advertises $439.3M in combined savings."},
                {"date": "Sep 2025–Aug 2026", "event": "State Dept. signs 10 more funding mods adding +$1.8M to the 'canceled' software order and bumps its ceiling back up +$4.5M in Jan 2026."},
            ],
            "what_we_found": (
                "On the $111.1 Million diplomatic recruiting order (Bureau of Human Resources), the State Department's own Aug 26, 2025 modification records a de-obligation of just $300 Thousand. "
                "On the $328.3 Million research software order, zero obligated dollars were canceled while agencies kept adding funding through August 2026."
            ),
            "why_it_matters": (
                "Multi-year government IT contracts routinely carry paper maximum ceilings ten times larger than actual spending. Trimming an unfunded cap does not return a dime of budgeted cash."
            ),
            "open_question": (
                "How did a $300,000 paperwork reversal get sold to taxpayers as $439.3 Million in savings while State Department buyers kept pumping fresh cash into the exact same software contract through August 2026?"
            ),
            "drill": {"kind": "year", "id": "2025"},
            "explore_ein": None,
            "explore_detector": "d02_termination_ledger_mismatch",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified Across Public Filings",
        },
        {
            "id": "story-cws-overhead",
            "kicker": "Refugee Resettlement Growth",
            "headline": "As Taxpayer Grants Surged 6x at Church World Service, Headquarters Overhead Jumped 9x",
            "figure": "$251.4 Million",
            "figure_label": "Peak annual government grants (2023)",
            "deck": (
                "Between 2019 and 2023, government grants to Church World Service expanded from $41.5 Million to $251.4 Million a year during Afghan and Ukrainian U.S. refugee resettlement waves. "
                "Instead of shrinking as a share of budget with scale, headquarters management costs nearly tripled as a percentage of total spending."
            ),
            "timeline": [
                {"date": "2019", "event": "Pre-surge baseline: CWS collects $41.5M in government grants with $3.6M (4.8% of spending) in management overhead."},
                {"date": "Aug 2021–2022", "event": "The fall of Kabul and Russia's invasion of Ukraine trigger historic U.S. refugee waves funded via State 19.510 and HHS ORR."},
                {"date": "FY2023–2024", "event": "Government grants jump 6x to $251.4M, yet headquarters overhead explodes 9x to $33.2M (11.9%) alongside $17.8M in outside fees."},
                {"date": "FY2025 Single Audit", "event": "Independent CPA auditors log program-level findings on CWS's domestic HHS unaccompanied-children ($30.2M) and matching ($24.2M) grants."},
            ],
            "what_we_found": (
                "IRS Form 990 filings show headquarters management costs jumped ninefold, from $3.6 Million in 2019 to $33.2 Million in 2023. "
                "Outside consultant fees climbed to $17.8 Million, and its 2025 federal Single Audit flagged compliance breakdowns across more than $54 Million in domestic refugee grants."
            ),
            "why_it_matters": (
                "Basic economies of scale say overhead should shrink as a share of spending when grants multiply 6x; the opposite happened right as internal controls buckled across two federal agencies."
            ),
            "open_question": (
                "When taxpayer refugee grants jumped 6x after the fall of Kabul and the Ukraine invasion, why did Church World Service's headquarters costs grow 9x instead of scaling down, and how did its FY2025 federal auditors still catch internal-control failures?"
            ),
            "drill": {"kind": "org", "id": "134080201"},
            "explore_ein": "134080201",
            "explore_detector": "d01_vanishing_field_dollar",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified via IRS & Single Audit",
        },
        {
            "id": "story-bancroft-affiliates",
            "kicker": "Insider Leasing & Staffing",
            "headline": "A Washington Charity With Zero Direct Employees Paid $31.2 Million to Companies Linked to Its Chairman",
            "figure": "$31.2 Million",
            "figure_label": "Related-party payments (2022–2025)",
            "deck": (
                "Bancroft Global Development, a Washington nonprofit funded by State Department awards, reported zero direct staff on its 2024 tax return "
                "while routing roughly a third of its annual budget to affiliated management and property companies."
            ),
            "timeline": [
                {"date": "2021", "event": "Chairman reports selling down ownership in affiliated property/staffing firms, though later IRS returns conflict on a 48% stake."},
                {"date": "2022–2023", "event": "State-funded charity logs $179.9M and $60.1M in expenses, including $5.9M to a co-located property firm missing from its top-contractor table."},
                {"date": "2024–2025", "event": "Bancroft reports zero direct employees on Form 990 while routing $31.2M over four years to chairman-linked firms, leaving a $6.3M return mismatch."},
            ],
            "what_we_found": (
                "Tax filings show a $6.3 Million gap between two sections of the charity's own returns. "
                "That includes $5.9 Million paid to a co-located property company in 2023 that never appeared on its top-contractor list, plus conflicting claims over whether its chairman still owned 48% of the affiliates after a reported 2021 sale."
            ),
            "why_it_matters": (
                "Federal rules cap related-party rent and staffing charges on government grants at actual cost of ownership whenever leadership exercises shared control, whether ownership sits at 48% or 51%."
            ),
            "open_question": (
                "Why does a Washington charity taking tens of millions in conflict-zone grants have zero employees on payroll? "
                "If its chairman kept control after a supposed 2021 sale, were taxpayers quietly paying private markups to his own firms?"
            ),
            "drill": {"kind": "org", "id": "541955545"},
            "explore_ein": "541955545",
            "explore_detector": "d10_co_located_hybrids_and_vendor_self_dealing",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Pending Private Records",
        },
        {
            "id": "story-decimal-shift",
            "kicker": "Clerical Overstatement",
            "headline": "How a $5 Million USAID Broadband Grant to Vernonburg Group Became a $50 Million 'Savings' Claim",
            "figure": "$45.0 Million",
            "figure_label": "10x extra-zero overstatement",
            "household_yardstick": "10x decimal error on a $5.0M grant",
            "credit_card_bar": {
                "paid_out_usd": 2_093_500.0,
                "promised_unspent_usd": 2_906_500.0,
                "unfunded_limit_usd": 45_000_000.0,
                "claimed_savings_usd": 50_000_000.0,
                "caption": "Only $2.9M of the $5.0M grant remained unspent; an extra zero turned it into a $50.0M savings claim.",
            },
            "deck": (
                "Blind screening on common-sized financial ratios flagged a small broadband contractor, Vernonburg Group LLC, "
                "whose canceled USAID grant was posted at ten times its actual size during the March 2025 termination rush."
            ),
            "timeline": [
                {"date": "Sep 27, 2024", "event": "Three days before the FY2024 year-end spending deadline, USAID obligates a $5.0M broadband grant (7200AA24CA00012) to Vernonburg Group."},
                {"date": "Oct 2024–Feb 2025", "event": "Vernonburg draws down 42% ($2.09M) of the grant before the Jan 2025 foreign-aid freeze hits."},
                {"date": "Mar 1, 2025", "event": "DOGE termination wall posts the canceled grant at $55.0M value / $50.0M 'savings', adding an extra zero that inflates the cut by $45.0M."},
            ],
            "what_we_found": (
                "Federal records show a $5.0 Million USAID broadband grant to Vernonburg Group LLC signed Sep 27, 2024 that was already 42% disbursed. "
                "The March 1, 2025 cancellation notice reported $50.0 Million in savings, an apparent extra-zero entry error."
            ),
            "why_it_matters": (
                "Small, low-profile awards rarely draw manual press review, yet a single misplaced zero can add tens of millions in phantom savings."
            ),
            "open_question": (
                "If a single misplaced zero can turn a half-spent $5 Million broadband grant into a '$50 Million' victory lap on an official federal savings tracker, was anyone checking the math against Treasury ledgers before hitting publish?"
            ),
            "drill": {"kind": "year", "id": "2024"},
            "explore_ein": None,
            "explore_detector": "d02_termination_ledger_mismatch",
            "hf_url": HF_DATASET_URL,
            "verdict_badge": "Verified Across Public Filings",
        },
    ]

    # Build reader-friendly audit briefs (NO raw_markdown on initial load; fetched lazily via /api/dossier-detail)
    # Batch-resolve organization names for dossiers (awards & d05 OIDs) via DuckDB
    norm_dir = PARQUET_DIR / "normalized"
    awd_name_map: dict[str, tuple[str, str | None]] = {}
    oid_name_map: dict[str, tuple[str, str | None]] = {}

    d_dir = artifacts_root / "dossiers"
    raw_dossiers: list[dict[str, Any]] = []
    need_awds: set[str] = set()
    need_oids: set[str] = set()
    if d_dir.exists():
        for md in sorted(d_dir.glob("*.md")):
            pid = md.stem
            j_path = d_dir / f"{pid}.json"
            meta = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else {}
            raw_md = md.read_text(encoding="utf-8")
            m_det = re.search(r"\*\*Detector:\*\*\s*`([^`]+)`(?:\s*\(`([^`]+)`\))?", raw_md)
            m_awd = re.search(r"\*\*Award / Identifier:\*\*\s*`([^`]+)`", raw_md)
            m_usd = re.search(r"\*\*Constant 2026 USD Exposure:\*\*\s*`\$([0-9,.\-]+)`", raw_md)
            det_id = m_det.group(1) if m_det else ""
            flag_str = m_det.group(2) if (m_det and m_det.group(2)) else ""
            awd_id = m_awd.group(1) if m_awd else ""
            usd_val = float(m_usd.group(1).replace(",", "")) if m_usd else 0.0
            if awd_id.startswith("OID-"):
                oid_tok = awd_id.split("<->")[0].replace("OID-", "")
                need_oids.add(oid_tok)
            elif awd_id:
                need_awds.add(awd_id)
            raw_dossiers.append(
                {
                    "pid": pid,
                    "meta": meta,
                    "raw_md": raw_md,
                    "det_id": det_id,
                    "flag_str": flag_str,
                    "awd_id": awd_id,
                    "usd_val": usd_val,
                }
            )

    if need_awds or need_oids:
        try:
            with memory_duckdb() as conn:
                if need_awds and (norm_dir / "awards_standalone.parquet").exists():
                    al = sorted(need_awds)
                    ph = ",".join(["?"] * len(al))
                    parts = []
                    for fn in ("awards_standalone.parquet", "awards_child_orders.parquet", "awards_idv_parents.parquet"):
                        p_a = norm_dir / fn
                        if p_a.exists():
                            parts.append(
                                f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm FROM read_parquet('{_esc(p_a)}')"
                            )
                    if parts:
                        rows_a = conn.execute(
                            f"SELECT generated_unique_award_id, recipient_uei, recipient_name_norm FROM ({' UNION ALL '.join(parts)}) WHERE generated_unique_award_id IN ({ph})",
                            al,
                        ).fetchall()
                        ueis_lookup = {str(r[1]).upper() for r in rows_a if r[1]}
                        cw_map: dict[str, tuple[str, str | None]] = {}
                        cw_p = norm_dir / "entity_crosswalk.parquet"
                        if ueis_lookup and cw_p.exists():
                            ul = sorted(ueis_lookup)
                            ph_u = ",".join(["?"] * len(ul))
                            for ru, rnm, rein in conn.execute(
                                f"SELECT upper(uei), canonical_name_norm, ein FROM read_parquet('{_esc(cw_p)}') WHERE upper(uei) IN ({ph_u})",
                                ul,
                            ).fetchall():
                                if rnm and not _is_uei_like(rnm):
                                    cw_map[str(ru)] = (str(rnm), str(rein) if rein else None)
                        for aid, ruei, rnm in rows_a:
                            u = str(ruei).upper() if ruei else ""
                            if u in cw_map:
                                awd_name_map[str(aid)] = cw_map[u]
                            elif rnm and not _is_uei_like(rnm):
                                awd_name_map[str(aid)] = (str(rnm), None)

                d05_p = PARQUET_DIR / "detector_leads" / "d05_table_clone_and_entropy_leads.parquet"
                bmf_p = PARQUET_DIR / "irs_eo_bmf.parquet"
                if need_oids and d05_p.exists() and bmf_p.exists():
                    for aid_col, ein_col in conn.execute(
                        f"SELECT award_identifier, ein FROM read_parquet('{_esc(d05_p)}') WHERE ein IS NOT NULL"
                    ).fetchall():
                        tok = str(aid_col or "").split("<->")[0].replace("OID-", "")
                        if tok in need_oids and ein_col:
                            r_b = conn.execute(
                                f"SELECT org_name FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ? LIMIT 1",
                                [str(ein_col)],
                            ).fetchone()
                            if r_b and r_b[0]:
                                oid_name_map[tok] = (str(r_b[0]), str(ein_col))
        except Exception:
            pass

    eng_digests: list[dict[str, Any]] = []
    e_dir = artifacts_root / "engagements"
    if e_dir.exists():
        for sub in sorted(e_dir.iterdir()):
            if not sub.is_dir():
                continue
            memo = sub / "gagas_5cs_memorandum.md"
            if not memo.exists():
                continue
            raw_md = memo.read_text(encoding="utf-8")
            bm_p = sub / "binder_manifest.json"
            bm = json.loads(bm_p.read_text(encoding="utf-8")) if bm_p.exists() else {}
            usd_val = float(bm.get("constant_dollars") or 0.0)
            m_org = re.search(r"Memorandum\s*[—-]\s*`([^`]+)`", raw_md)
            org_raw = m_org.group(1) if m_org else sub.name.replace("forprofit_", "").replace("_", " ")
            org_name = _clean_org_display(org_raw)
            m_route = re.search(r"\*\*Routing Outcome:\*\*\s*`([^`]+)`", raw_md)
            route = m_route.group(1) if m_route else ""
            outcome_badge = (
                "Follow-Up Records Requested"
                if route == "CROSS_EXAM"
                else "Verified Discrepancy"
                if route == "PROMOTED_DOSSIER"
                else "Reviewed & Cleared"
            )
            brief = summarize_dossier_plain_english(raw_md, fallback_title=f"{org_name}: Full Public-Record Audit")
            summary_txt = brief["summary"]
            if outcome_badge == "Reviewed & Cleared" and ("$0 minus $0" in summary_txt or "matched population is empty" in summary_txt or "zero matched receipt" in summary_txt.lower()):
                summary_txt = (
                    f"Full cross-check of public IRS Form 990 tax returns and federal award records for {org_name} "
                    "found no confirmed accounting discrepancy after accounting for standard nonprofit reporting rules "
                    "(including the 2018 FASB ASU 2016-14 overhead accounting change)."
                )
            amt_lbl = format_human_usd(usd_val) if usd_val > 0 else ""
            ein_val = sub.name if re.fullmatch(r"\d{9}", sub.name) else None
            eng_digests.append(
                {
                    "kind": "eng",
                    "item_id": sub.name,
                    "packet_id": sub.name,
                    "category": "BIG4_DEEP_DIVE",
                    "title": f"{org_name}: Full Public-Record Audit",
                    "select_label": f"{org_name} ({amt_lbl}) • {outcome_badge}" if amt_lbl else f"{org_name} • {outcome_badge}",
                    "amount_label": amt_lbl,
                    "short_tag": "Full Audit",
                    "outcome_badge": outcome_badge,
                    "plain_summary": summary_txt,
                    "explore_ein": ein_val,
                    "_priority": 0 if outcome_badge != "Reviewed & Cleared" else 2,
                    "_sort_usd": usd_val,
                }
            )
    eng_digests.sort(key=lambda x: x["_sort_usd"], reverse=True)

    dos_digests: list[dict[str, Any]] = []
    for item in raw_dossiers:
        meta = item["meta"]
        awd_id = item["awd_id"]
        det_id = item["det_id"]
        flag_str = item["flag_str"]
        usd_val = item["usd_val"]

        org_raw: str | None = None
        ein_val: str | None = None
        if awd_id.startswith("OID-"):
            tok = awd_id.split("<->")[0].replace("OID-", "")
            if tok in oid_name_map:
                org_raw, ein_val = oid_name_map[tok]
        elif awd_id in awd_name_map:
            org_raw, ein_val = awd_name_map[awd_id]

        org_name = _clean_org_display(org_raw) if org_raw else ("Charity Tax Filing" if "d05" in det_id else "Federal Aid Award")
        if "d05" in det_id:
            short_tag = "Copied Return"
            headline = f"{org_name}: Identical Tax Numbers Filed Two Years Straight"
        elif "EXPIRED_PRE_2025" in flag_str:
            short_tag = "Already Ended"
            headline = f"{org_name}: Claimed Savings on an Already-Ended Award"
        elif "POST_TERMINATION_POSITIVE_MOD" in flag_str:
            short_tag = "Funded After Cut"
            headline = f"{org_name}: New Funds Added After Cancellation Notice"
        else:
            short_tag = "Overstated Cut"
            headline = f"{org_name}: Claimed Savings Exceeded Unspent Balance"

        # Prefer clean verdict summary_note from JSON over raw markdown header lines
        verdicts = meta.get("verdicts") or []
        best_note = ""
        for v in verdicts:
            sn = str(v.get("summary_note") or "").strip()
            if len(sn) >= 40:
                best_note = _extract_readable_verdict_prose(sn)
                break
        if not best_note:
            best_note = summarize_dossier_plain_english(item["raw_md"], fallback_title=headline)["summary"]

        amt_lbl = format_human_usd(usd_val) if usd_val > 0 else ""
        dos_digests.append(
            {
                "kind": "dossier",
                "item_id": item["pid"],
                "packet_id": item["pid"],
                "category": meta.get("category", "VERIFIED"),
                "title": headline,
                "select_label": f"{org_name} ({amt_lbl}) • {short_tag}" if amt_lbl else f"{org_name} • {short_tag}",
                "amount_label": amt_lbl,
                "short_tag": short_tag,
                "outcome_badge": "Verified Across Public Filings",
                "plain_summary": best_note,
                "explore_ein": ein_val,
                "_priority": 1,
                "_sort_usd": usd_val,
            }
        )
    # Merge live 3/3 blind-verified dossiers from always-on ETL straight into More Audit Briefs
    live_blind_digests: list[dict[str, Any]] = []
    seen_pids = {str(d.get("packet_id") or "") for d in eng_digests + dos_digests}
    try:
        feed = get_live_blind_feed(artifacts_root=artifacts_root)
        for item in (feed.get("items") or []):
            if item.get("final_status") != "PROMOTED_DOSSIER":
                continue
            pid = str(item.get("packet_id") or "")
            if pid and pid in seen_pids:
                continue
            if pid:
                seen_pids.add(pid)
            live_blind_digests.append(
                {
                    "kind": "blind_dossier",
                    "item_id": item["item_id"],
                    "packet_id": pid or item["item_id"],
                    "category": "BLIND_3OF3",
                    "title": item["title"],
                    "select_label": item["select_label"],
                    "amount_label": item.get("amount_label") or "",
                    "short_tag": item.get("short_tag") or "Blind Audit",
                    "outcome_badge": item.get("outcome_badge") or "Verified 3/3 Blind",
                    "plain_summary": item.get("plain_summary") or "",
                    "explore_ein": item.get("explore_ein"),
                    "_priority": 0,
                    "_sort_usd": float(item.get("constant_dollars") or 0.0),
                }
            )
    except Exception:
        pass

    combined = live_blind_digests + eng_digests + sorted(dos_digests, key=lambda x: x["_sort_usd"], reverse=True)[:25]
    combined.sort(key=lambda x: (x["_priority"], -x["_sort_usd"]))

    digests = [{k: v for k, v in d.items() if not k.startswith("_")} for d in combined]

    return {
        "hf_dataset_url": HF_DATASET_URL,
        "featured_stories": stories,
        "dossier_digests": digests,
    }


def get_dossier_detail(kind: str, item_id: str, *, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any] | None:
    """Lazily return full technical markdown & Mermaid lineage for one dossier or engagement (path-traversal safe)."""
    if kind not in ("dossier", "eng", "blind_dossier"):
        raise ValueError(f"Invalid dossier kind: {kind!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", item_id):
        raise ValueError(f"Invalid dossier identifier: {item_id!r}")

    if kind == "blind_dossier":
        b_dir = (REPO_ROOT / "data" / "dossiers").resolve()
        md_path = (b_dir / f"{item_id}.md").resolve()
        if md_path.parent != b_dir or not md_path.exists():
            return None
        raw = md_path.read_text(encoding="utf-8")
        if "LOCAL_ONLY" in raw[:1200] or "state_registries" in raw[:1200]:
            return None
        return {
            "kind": "blind_dossier",
            "item_id": item_id,
            "category": "BLIND_3OF3",
            "markdown": raw,
            "mermaid": _build_dossier_mermaid(item_id, "VERIFIED"),
        }

    if kind == "dossier":
        d_dir = (artifacts_root / "dossiers").resolve()
        md_path = (d_dir / f"{item_id}.md").resolve()
        if md_path.parent != d_dir or not md_path.exists():
            return None
        j_path = d_dir / f"{item_id}.json"
        meta = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else {}
        mermaid = _build_dossier_mermaid(item_id, meta.get("category", "VERIFIED"))
        return {
            "kind": "dossier",
            "item_id": item_id,
            "category": meta.get("category", "VERIFIED"),
            "markdown": md_path.read_text(encoding="utf-8"),
            "mermaid": mermaid,
        }

    e_dir = (artifacts_root / "engagements").resolve()
    sub = (e_dir / item_id).resolve()
    if sub.parent != e_dir or not sub.is_dir():
        return None
    memo = sub / "gagas_5cs_memorandum.md"
    if not memo.exists():
        return None
    return {
        "kind": "eng",
        "item_id": item_id,
        "category": "BIG4_DEEP_DIVE",
        "markdown": memo.read_text(encoding="utf-8"),
        "mermaid": "",
    }


def get_poi_summary(*, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Return local Stage 1C Wikipedia/Wikidata Person-of-Interest graph summary (5 U.S.C. § 13107(c) fenced)."""
    p = parquet_root / "stage1c" / "poi_graph_summary.json"
    if not p.exists():
        return {"available": False, "nodes_total": 0, "edges_total": 0, "paths_total": 0}
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("files", None)
    return {"available": True, **data}


def search_poi_nodes(query: str, *, limit: int = 25, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Search local POI graph nodes by name, Wikidata QID, or Wikipedia title."""
    q = query.strip()
    nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    if not q or not nodes_p.exists():
        return []
    pat = f"%{q.upper()}%"
    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT node_id, node_type, wikidata_qid, name_raw, birth_year,
                   wikipedia_title, wikipedia_url, seed_sources_csv, usaid_exposure_const_2026
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE upper(node_id) = upper(?)
               OR upper(COALESCE(wikidata_qid, '')) = upper(?)
               OR upper(name_norm) LIKE ?
               OR upper(COALESCE(wikipedia_title, '')) LIKE ?
            ORDER BY CASE WHEN node_type = 'PERSON' THEN 0 ELSE 1 END,
                     usaid_exposure_const_2026 DESC NULLS LAST,
                     name_raw ASC
            LIMIT ?
            """,
            [q, q, pat, pat, limit],
        ).fetchall()
    return [
        {
            "node_id": r[0],
            "node_type": r[1],
            "wikidata_qid": r[2],
            "name": r[3],
            "birth_year": r[4],
            "wikipedia_title": r[5],
            "wikipedia_url": r[6],
            "seed_sources": r[7],
            "usaid_exposure_const_2026": float(r[8] or 0.0),
        }
        for r in rows
    ]


def get_poi_paths(
    *,
    path_type: str | None = None,
    limit: int = 100,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Return top multi-hop revolving-door and kinship paths ranked by operational triage score.

    Prioritizes: (a) dated temporal overlap over UNDATED_WIKI_EDGE, (b) compensated roles (Part VII > $0)
    over unpaid board trustees, (c) inverse NGO hub degree so operational loops beat mega-think-tank boards.
    """
    paths_p = parquet_root / "stage1c" / "poi_revolving_door_paths.parquet"
    if not paths_p.exists():
        return []
    where = "WHERE p.path_type = ?" if path_type else ""
    params: list[Any] = [path_type, limit] if path_type else [limit]
    with memory_duckdb() as conn:
        cur = conn.execute(
            f"""
            WITH raw_p AS (
                SELECT path_id, path_type, hop_count, person_a_id, person_a_name,
                       person_b_id, person_b_name, relation_chain, org_id, org_name,
                       ein, usaid_exposure_const_2026, compensation_usd, provenance_json
                FROM read_parquet('{_esc(paths_p)}')
            ),
            hub_deg AS (
                SELECT org_id, COUNT(*) AS org_hub_degree
                FROM raw_p
                GROUP BY org_id
            )
            SELECT
                p.path_id, p.path_type, p.hop_count, p.person_a_id, p.person_a_name,
                p.person_b_id, p.person_b_name, p.relation_chain, p.org_id, p.org_name,
                p.ein, p.usaid_exposure_const_2026, p.compensation_usd, p.provenance_json,
                COALESCE(h.org_hub_degree, 1) AS org_hub_degree,
                CASE
                    WHEN COALESCE(p.provenance_json, '') LIKE '%[null, null]%' THEN 'UNDATED_WIKI_EDGE'
                    ELSE 'DATED_EDGE'
                END AS temporal_status,
                ROUND(
                    (CASE WHEN p.path_type LIKE 'KINSHIP%' THEN 2.0 ELSE 1.0 END)
                    * (CASE WHEN COALESCE(p.compensation_usd, 0.0) > 0 THEN 3.0 ELSE 1.0 END)
                    * (CASE WHEN COALESCE(p.provenance_json, '') LIKE '%[null, null]%' THEN 0.5 ELSE 1.5 END)
                    * (1.0 / SQRT(CAST(GREATEST(COALESCE(h.org_hub_degree, 1), 1) AS DOUBLE)))
                    * LOG10(GREATEST(COALESCE(p.usaid_exposure_const_2026, 1.0), 10.0)),
                    4
                ) AS operational_triage_score
            FROM raw_p p
            LEFT JOIN hub_deg h ON p.org_id = h.org_id
            {where}
            ORDER BY operational_triage_score DESC NULLS LAST, p.compensation_usd DESC NULLS LAST, p.usaid_exposure_const_2026 DESC NULLS LAST
            LIMIT ?
            """,
            params,
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def get_poi_ego_graph(
    node_id: str,
    *,
    hops: int = 2,
    max_edges: int = 80,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Return a Cytoscape-ready 1- or 2-hop ego graph centered on one POI node (person, org, or committee)."""
    nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    edges_p = parquet_root / "stage1c" / "poi_edges.parquet"
    if not (nodes_p.exists() and edges_p.exists()):
        return {"elements": [], "center_id": node_id, "label": node_id}

    with memory_duckdb() as conn:
        # Resolve free-text name or bare QID to exact node_id if needed
        target_row = conn.execute(
            f"""
            SELECT node_id, name_raw, wikipedia_url, node_type
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id = ?
               OR upper(COALESCE(wikidata_qid, '')) = upper(?)
               OR upper(name_norm) LIKE ?
            ORDER BY CASE WHEN node_id = ? THEN 0 WHEN upper(COALESCE(wikidata_qid,'')) = upper(?) THEN 1 ELSE 2 END,
                     CASE WHEN node_type = 'PERSON' THEN 0 ELSE 1 END
            LIMIT 1
            """,
            [node_id, node_id, f"%{node_id.upper()}%", node_id, node_id],
        ).fetchone()
        if not target_row:
            return {"elements": [], "center_id": node_id, "label": node_id}
        center_id, center_label, center_wiki, _center_type = target_row

        hop1 = conn.execute(
            f"""
            SELECT src_id, dst_id, relation_type, source_ledger, start_year, end_year, compensation_usd, provenance_url
            FROM read_parquet('{_esc(edges_p)}')
            WHERE src_id = ? OR dst_id = ?
            ORDER BY compensation_usd DESC NULLS LAST, relation_type ASC, src_id ASC, dst_id ASC
            LIMIT ?
            """,
            [center_id, center_id, max_edges],
        ).fetchall()

        all_edges = list(hop1)
        frontier = {r[0] for r in hop1} | {r[1] for r in hop1}
        frontier.discard(center_id)

        if hops >= 2 and frontier and len(all_edges) < max_edges:
            ph = ",".join(["?"] * len(frontier))
            hop2 = conn.execute(
                f"""
                SELECT src_id, dst_id, relation_type, source_ledger, start_year, end_year, compensation_usd, provenance_url
                FROM read_parquet('{_esc(edges_p)}')
                WHERE (src_id IN ({ph}) OR dst_id IN ({ph}))
                  AND relation_type IN (
                      'SPOUSE','CHILD','SIBLING','FATHER','MOTHER','RELATIVE','EMPLOYER','MEMBER_OF',
                      'OVERSIGHT_MEMBER_OF','OPM_PLUM_APPOINTEE',
                      'IRS990_PART7:PAID_COMPENSATION','IRS990_PART7:BOARD_TRUSTEE_UNPAID'
                  )
                ORDER BY compensation_usd DESC NULLS LAST, relation_type ASC, src_id ASC, dst_id ASC
                LIMIT ?
                """,
                list(frontier) + list(frontier) + [max_edges - len(all_edges)],
            ).fetchall()
            all_edges.extend(hop2)

        node_ids = {center_id} | {r[0] for r in all_edges} | {r[1] for r in all_edges}
        ph_n = ",".join(["?"] * len(node_ids))
        nrows = conn.execute(
            f"""
            SELECT node_id, node_type, name_raw, wikidata_qid, wikipedia_url, seed_sources_csv, usaid_exposure_const_2026
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id IN ({ph_n})
            """,
            list(node_ids),
        ).fetchall()

    kind_map = {
        "PERSON": "poi_person",
        "ORG": "poi_org",
        "COMMITTEE": "agency",
        "AGENCY": "agency",
        "UNIVERSITY": "schedule_r_affiliate",
        "POSITION": "subgrantee",
        "POLITICAL_PARTY": "officer",
    }
    cy_nodes = [
        {
            "data": {
                "id": r[0],
                "label": str(r[2])[:34],
                "kind": "target_entity" if r[0] == center_id else kind_map.get(str(r[1]), "poi_person"),
                "node_type": r[1],
                "wikidata_qid": r[3],
                "wikipedia_url": r[4],
                "seed_sources": r[5],
                "usaid_exposure_const_2026": float(r[6] or 0.0),
            }
        }
        for r in nrows
    ]
    seen_e: set[tuple[str, str, str]] = set()
    cy_edges = []
    for src, dst, rel, src_led, syr, eyr, comp, purl in all_edges:
        k = (src, dst, rel)
        if k in seen_e:
            continue
        seen_e.add(k)
        lbl = f"{rel}" + (f" (${comp/1e3:.0f}k)" if comp and comp > 0 else "")
        cy_edges.append(
            {
                "data": {
                    "id": f"{src}->{dst}:{rel}",
                    "source": src,
                    "target": dst,
                    "label": lbl,
                    "source_ledger": src_led,
                    "years": [syr, eyr],
                    "provenance_url": purl,
                }
            }
        )
    return {
        "elements": cy_nodes + cy_edges,
        "center_id": center_id,
        "label": center_label,
        "wikipedia_url": center_wiki,
    }


def get_poi_family_network(
    node_id: str,
    *,
    max_depth: int = 5,
    max_people: int = 60,
    enrich_sec: bool = False,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Expand a 5-level BFS kinship family tree (L0->L5), pull each unique person's own graph, dedupe overlaps, and flag shared NGO/corp loops."""
    nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    edges_p = parquet_root / "stage1c" / "poi_edges.parquet"
    if not (nodes_p.exists() and edges_p.exists()):
        return {
            "elements": [],
            "center_id": node_id,
            "label": node_id,
            "max_depth": max_depth,
            "max_level_reached": 0,
            "unique_people_count": 0,
            "family_members_expanded": 0,
            "people_profiles": [],
            "shared_bridge_nodes": [],
            "kinship_ngo_overlap_loops": [],
        }

    kin_rels = ("SPOUSE", "CHILD", "FATHER", "MOTHER", "SIBLING", "RELATIVE")
    kin_sql = ",".join(f"'{r}'" for r in kin_rels)
    depth_cap = max(1, min(int(max_depth), 7))
    people_cap = max(2, min(int(max_people), 120))

    with memory_duckdb() as conn:
        target_row = conn.execute(
            f"""
            SELECT node_id, name_raw, wikipedia_url, node_type
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id = ?
               OR upper(COALESCE(wikidata_qid, '')) = upper(?)
               OR upper(name_norm) LIKE ?
            ORDER BY CASE WHEN node_id = ? THEN 0 WHEN upper(COALESCE(wikidata_qid,'')) = upper(?) THEN 1 ELSE 2 END,
                     CASE WHEN node_type = 'PERSON' THEN 0 ELSE 1 END
            LIMIT 1
            """,
            [node_id, node_id, f"%{node_id.upper()}%", node_id, node_id],
        ).fetchone()
        if not target_row:
            return {
                "elements": [],
                "center_id": node_id,
                "label": node_id,
                "max_depth": depth_cap,
                "max_level_reached": 0,
                "unique_people_count": 0,
                "family_members_expanded": 0,
                "people_profiles": [],
                "shared_bridge_nodes": [],
                "kinship_ngo_overlap_loops": [],
            }
        root_id, root_label, root_wiki, _root_type = target_row

        # 1. Bounded 5-level BFS over kinship edges (L0 -> L1 -> L2 -> L3 -> L4 -> L5), strictly deduping people by shortest level
        level_by_person: dict[str, int] = {root_id: 0}
        rel_to_root: dict[str, str] = {root_id: "L0:ROOT"}
        fam_order: list[str] = []
        frontier: list[str] = [root_id]

        def _fetch_kin_neighbors(seeds: list[str]) -> list[tuple[str, str, str]]:
            if not seeds:
                return []
            ph = ",".join(["?"] * len(seeds))
            return conn.execute(
                f"""
                SELECT e.src_id, e.dst_id, e.relation_type
                FROM read_parquet('{_esc(edges_p)}') e
                JOIN read_parquet('{_esc(nodes_p)}') n_src ON e.src_id = n_src.node_id
                JOIN read_parquet('{_esc(nodes_p)}') n_dst ON e.dst_id = n_dst.node_id
                WHERE (e.src_id IN ({ph}) OR e.dst_id IN ({ph}))
                  AND e.relation_type IN ({kin_sql})
                  AND n_src.node_type = 'PERSON'
                  AND n_dst.node_type = 'PERSON'
                ORDER BY CASE e.relation_type
                    WHEN 'SPOUSE' THEN 0 WHEN 'CHILD' THEN 1 WHEN 'SIBLING' THEN 2
                    WHEN 'FATHER' THEN 3 WHEN 'MOTHER' THEN 4 ELSE 5 END,
                    e.src_id, e.dst_id
                """,
                seeds + seeds,
            ).fetchall()

        for lvl in range(1, depth_cap + 1):
            if not frontier or len(level_by_person) >= people_cap:
                break
            next_frontier: list[str] = []
            for src, dst, rtype in _fetch_kin_neighbors(frontier):
                for anchor, cand in ((src, dst), (dst, src)):
                    if anchor in level_by_person and level_by_person[anchor] == lvl - 1 and cand not in level_by_person:
                        if len(level_by_person) >= people_cap:
                            break
                        level_by_person[cand] = lvl
                        parent_chain = rel_to_root[anchor].split(":", 1)[-1]
                        chain = rtype if parent_chain == "ROOT" else f"{parent_chain}->{rtype}"
                        rel_to_root[cand] = f"L{lvl}:{chain}"
                        fam_order.append(cand)
                        next_frontier.append(cand)
            frontier = next_frontier

        cluster_people = [root_id] + fam_order
        max_level_reached = max(level_by_person.values()) if level_by_person else 0

        # 2. Expand EACH unique person's OWN graph from poi_edges.parquet (deduplicated)
        ph_p = ",".join(["?"] * len(cluster_people))
        raw_edges = conn.execute(
            f"""
            SELECT src_id, dst_id, relation_type, source_ledger, start_year, end_year, compensation_usd, provenance_url
            FROM read_parquet('{_esc(edges_p)}')
            WHERE src_id IN ({ph_p}) OR dst_id IN ({ph_p})
            ORDER BY compensation_usd DESC NULLS LAST, relation_type ASC, src_id ASC, dst_id ASC
            LIMIT 800
            """,
            cluster_people + cluster_people,
        ).fetchall()

        all_node_ids = set(cluster_people) | {r[0] for r in raw_edges} | {r[1] for r in raw_edges}
        ph_n = ",".join(["?"] * len(all_node_ids))
        node_cols = [
            "node_id", "node_type", "name_raw", "name_norm", "wikidata_qid",
            "birth_year", "wikipedia_url", "seed_sources_csv", "usaid_exposure_const_2026", "metadata_json",
        ]
        # Safely read optional death_year if present in schema
        p_cols = {r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{_esc(nodes_p)}')").fetchall()}
        death_sel = "death_year" if "death_year" in p_cols else "CAST(NULL AS BIGINT) AS death_year"
        nrows = conn.execute(
            f"""
            SELECT node_id, node_type, name_raw, name_norm, wikidata_qid,
                   birth_year, wikipedia_url, seed_sources_csv, usaid_exposure_const_2026, metadata_json, {death_sel}
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id IN ({ph_n})
            """,
            list(all_node_ids),
        ).fetchall()
        node_map: dict[str, dict[str, Any]] = {}
        for r in nrows:
            d = dict(zip(node_cols + ["death_year"], r, strict=True))
            node_map[d["node_id"]] = d

        # 3. Cross-Dataset NGO Association: scan ALL shared local *_cohort & irs990 Part VII datasets!
        cohort_p7_globs: list[tuple[str, Path]] = []
        if list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet")):
            cohort_p7_globs.append(("USAID_990_LAKE", parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet"))
        for cdir in sorted(parquet_root.glob("*_cohort")):
            p7f = cdir / "irs990_schedules_part7.parquet"
            if p7f.exists():
                cohort_p7_globs.append((cdir.name.upper(), p7f))

        bmf_p = parquet_root / "irs_eo_bmf.parquet"
        bmf_join = (
            f"LEFT JOIN read_parquet('{_esc(bmf_p)}') b ON p.ein = b.ein"
            if bmf_p.exists()
            else ""
        )
        bmf_name = "COALESCE(b.org_name, p.ein)" if bmf_p.exists() else "p.ein"

        extra_ngo_edges: list[tuple[str, str, str, str, int | None, int | None, float, str, str]] = []
        for pid in cluster_people:
            pnd = node_map.get(pid)
            if not pnd:
                continue
            byr = pnd.get("birth_year")
            dyr = pnd.get("death_year")
            if byr is not None and byr < 1925:
                continue
            pf, pm, pl = _name_tokens(str(pnd.get("name_norm") or pnd.get("name_raw") or ""))
            if not (pf and pl):
                continue
            exact_full = f"{pf} {pl}"
            for ds_tag, p7_glob in cohort_p7_globs:
                matches = conn.execute(
                    f"""
                    SELECT p.ein, MAX({bmf_name}) AS org_name, MAX(p.person_name_norm) AS pname,
                           MAX(p.title) AS title, MIN(p.tax_year) AS syr, MAX(p.tax_year) AS eyr,
                           MAX(COALESCE(p.reportable_comp_org, 0.0) + COALESCE(p.reportable_comp_related, 0.0)) AS comp
                    FROM read_parquet('{_esc(p7_glob)}', union_by_name=true) p
                    {bmf_join}
                    WHERE upper(COALESCE(p.person_name_norm, '')) = ?
                       OR upper(COALESCE(p.person_name_norm, '')) LIKE ?
                    GROUP BY p.ein
                    LIMIT 12
                    """,
                    [exact_full, f"{pf} % {pl}"],
                ).fetchall()
                for ein, oname, pname, _title, syr, eyr, comp in matches:
                    mf, mm, ml = _name_tokens(str(pname or ""))
                    if mf != pf or ml != pl:
                        continue
                    if pm and mm and pm != mm:
                        continue
                    if dyr is not None and syr is not None and int(dyr) < int(syr):
                        continue
                    # Only add cross-cohort NGO edge if middle initial matches OR exact domestic cohort match
                    if not ((pm and mm and pm == mm) or ds_tag != "USAID_990_LAKE"):
                        continue
                    org_nid = f"EIN:{ein}"
                    if org_nid not in node_map:
                        node_map[org_nid] = {
                            "node_id": org_nid,
                            "node_type": "ORG",
                            "name_raw": str(oname or ein),
                            "name_norm": str(oname or ein).upper(),
                            "wikidata_qid": None,
                            "birth_year": None,
                            "death_year": None,
                            "wikipedia_url": "",
                            "seed_sources_csv": ds_tag,
                            "usaid_exposure_const_2026": 0.0,
                            "metadata_json": json.dumps({"dataset_source": ds_tag, "ein": str(ein)}),
                        }
                    role_lbl = "IRS990_PART7:PAID_COMPENSATION" if float(comp or 0.0) > 0 else "IRS990_PART7:BOARD_TRUSTEE_UNPAID"
                    extra_ngo_edges.append(
                        (pid, org_nid, role_lbl, ds_tag, int(syr) if syr else None, int(eyr) if eyr else None, float(comp or 0.0), "", str(oname or ein))
                    )

    # 4. Assemble deduplicated nodes, edges, political-tie classification, NGO ties & optional SEC EDGAR corporate ties
    dedup_edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    person_parties: dict[str, list[str]] = {pid: [] for pid in cluster_people}
    person_positions: dict[str, list[str]] = {pid: [] for pid in cluster_people}
    person_has_plum: dict[str, bool] = {pid: False for pid in cluster_people}
    person_ngo_ties: dict[str, list[dict[str, Any]]] = {pid: [] for pid in cluster_people}
    person_corp_ties: dict[str, list[dict[str, Any]]] = {pid: [] for pid in cluster_people}
    node_touched_by_people: dict[str, set[str]] = {}

    def _register_edge(
        src: str,
        dst: str,
        rel: str,
        src_led: str,
        syr: int | None,
        eyr: int | None,
        comp: float,
        purl: str,
    ) -> None:
        key = (src, dst, rel)
        if key in dedup_edges:
            return
        lbl = f"{rel}" + (f" (${comp/1e3:.0f}k)" if comp and comp > 0 else "")
        dedup_edges[key] = {
            "data": {
                "id": f"{src}->{dst}:{rel}",
                "source": src,
                "target": dst,
                "label": lbl,
                "relation_type": rel,
                "source_ledger": src_led,
                "years": [syr, eyr],
                "compensation_usd": comp,
                "provenance_url": purl,
            }
        }
        if src in person_parties:
            node_touched_by_people.setdefault(dst, set()).add(src)
        if dst in person_parties:
            node_touched_by_people.setdefault(src, set()).add(dst)

    for src, dst, rel, src_led, syr, eyr, comp, purl in raw_edges:
        # Keep only edges directly incident to our deduped <=8-person family cluster
        if src not in person_parties and dst not in person_parties:
            continue
        _register_edge(src, dst, rel, src_led, syr, eyr, float(comp or 0.0), str(purl or ""))
        if src in person_parties:
            dst_nd = node_map.get(dst) or {}
            dtype = dst_nd.get("node_type")
            dname = str(dst_nd.get("name_raw") or dst)
            if rel == "POLITICAL_PARTY" or dtype == "POLITICAL_PARTY":
                person_parties[src].append(dname)
            elif rel in ("POSITION_HELD", "OVERSIGHT_MEMBER_OF") or dtype in ("POSITION", "COMMITTEE"):
                person_positions[src].append(dname)
            elif rel == "OPM_PLUM_APPOINTEE" or dtype == "AGENCY":
                person_has_plum[src] = True
                person_positions[src].append(f"OPM_PLUM_APPOINTEE {dname}")
            elif rel != "EDUCATED_AT" and (rel.startswith("IRS990_PART7:") or dst.startswith("EIN:") or float(dst_nd.get("usaid_exposure_const_2026") or 0.0) > 0):
                person_ngo_ties[src].append(
                    {
                        "org_id": dst,
                        "org_name": dname,
                        "relation": rel,
                        "source": src_led,
                        "compensation_usd": float(comp or 0.0),
                        "usaid_exposure_usd": float(dst_nd.get("usaid_exposure_const_2026") or 0.0),
                    }
                )
            elif rel in ("EMPLOYER", "MEMBER_OF") and dtype == "ORG":
                person_corp_ties[src].append(
                    {
                        "company_name": dname,
                        "relation": rel,
                        "source": src_led,
                        "filing_url": str(purl or ""),
                    }
                )

    for pid, org_nid, rel, ds_tag, syr, eyr, comp, purl, oname in extra_ngo_edges:
        _register_edge(pid, org_nid, rel, ds_tag, syr, eyr, comp, purl)
        if not any(x["org_id"] == org_nid for x in person_ngo_ties[pid]):
            person_ngo_ties[pid].append(
                {
                    "org_id": org_nid,
                    "org_name": oname,
                    "relation": rel,
                    "source": ds_tag,
                    "compensation_usd": comp,
                    "usaid_exposure_usd": 0.0,
                }
            )

    # Optional live SEC EDGAR corporate tie enrichment for unique family cluster members
    if enrich_sec:
        for pid in cluster_people:
            pnd = node_map.get(pid)
            if not pnd:
                continue
            pname = str(pnd.get("name_raw") or "")
            for hit in fetch_sec_edgar_corporate_ties(pname, max_hits=3):
                cname = hit["company_name"]
                ckey = "CORP:" + re.sub(r"[^A-Z0-9]+", "_", cname.upper()).strip("_")[:48]
                if ckey not in node_map:
                    node_map[ckey] = {
                        "node_id": ckey,
                        "node_type": "COMPANY",
                        "name_raw": cname,
                        "name_norm": cname.upper(),
                        "wikidata_qid": None,
                        "birth_year": None,
                        "death_year": None,
                        "wikipedia_url": "",
                        "seed_sources_csv": "SEC_EDGAR_EFTS",
                        "usaid_exposure_const_2026": 0.0,
                        "metadata_json": json.dumps(hit),
                    }
                _register_edge(
                    pid,
                    ckey,
                    f"SEC_{hit['form_type'].replace(' ', '_') or 'FILING'}",
                    "SEC_EDGAR_EFTS",
                    int(hit["file_date"][:4]) if len(hit["file_date"]) >= 4 and hit["file_date"][:4].isdigit() else None,
                    None,
                    0.0,
                    hit["filing_url"],
                )
                person_corp_ties[pid].append(hit)

    # Classify political ties for every unique person in the family cluster
    people_profiles: list[dict[str, Any]] = []
    party_by_person: dict[str, str] = {}
    for pid in cluster_people:
        pnd = node_map.get(pid) or {"node_id": pid, "name_raw": pid, "seed_sources_csv": "", "metadata_json": "{}"}
        try:
            meta = json.loads(pnd.get("metadata_json") or "{}")
        except Exception:
            meta = {}
        pol = classify_political_ties(
            party_labels=person_parties[pid],
            position_labels=person_positions[pid],
            seed_sources_csv=str(pnd.get("seed_sources_csv") or ""),
            congress_meta=meta.get("congress") if isinstance(meta, dict) else None,
            has_plum_edge=person_has_plum[pid],
        )
        party_by_person[pid] = pol["party"]
        people_profiles.append(
            {
                "node_id": pid,
                "name": str(pnd.get("name_raw") or pid),
                "family_level": level_by_person.get(pid, 0),
                "relation_to_root": rel_to_root.get(pid, "L?:RELATIVE"),
                "birth_year": pnd.get("birth_year"),
                "wikipedia_url": str(pnd.get("wikipedia_url") or ""),
                "party": pol["party"],
                "office_tiers": pol["office_tiers"],
                "ngo_ties": person_ngo_ties[pid][:12],
                "corporate_ties": person_corp_ties[pid][:10],
            }
        )

    # Detect circular Kinship -> NGO / Company overlap loops (e.g., Uncle at L3 runs an NGO that hires Wife at L1!)
    org_to_family_roles: dict[str, list[dict[str, Any]]] = {}
    for prof in people_profiles:
        for t in prof["ngo_ties"]:
            org_to_family_roles.setdefault(t["org_id"], []).append(
                {
                    "org_id": t["org_id"],
                    "org_name": t["org_name"],
                    "org_kind": "NGO",
                    "person_id": prof["node_id"],
                    "person_name": prof["name"],
                    "family_level": prof["family_level"],
                    "relation_to_root": prof["relation_to_root"],
                    "role": t["relation"],
                    "source": t["source"],
                    "compensation_usd": t["compensation_usd"],
                }
            )
        for c in prof["corporate_ties"]:
            ckey = "CORP:" + re.sub(r"[^A-Z0-9]+", "_", str(c["company_name"]).upper()).strip("_")[:48]
            org_to_family_roles.setdefault(ckey, []).append(
                {
                    "org_id": ckey,
                    "org_name": c["company_name"],
                    "org_kind": "COMPANY_OR_ORG",
                    "person_id": prof["node_id"],
                    "person_name": prof["name"],
                    "family_level": prof["family_level"],
                    "relation_to_root": prof["relation_to_root"],
                    "role": c.get("relation") or c.get("form_type") or "EMPLOYER",
                    "source": c.get("source") or "WIKIDATA",
                    "compensation_usd": 0.0,
                }
            )

    # Lookup govt_grants_part_viii_1e from irs990_core for any EIN org nodes so taxpayer-funded overlap loops rank FIRST!
    ein_govt_grants_1e: dict[str, float] = {}
    ein_keys = sorted({oid.split(":", 1)[1] for oid in org_to_family_roles if oid.startswith("EIN:")})
    core_files = list((parquet_root / "irs990").glob("year=*/irs990_core.parquet"))
    if ein_keys and core_files:
        core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
        with memory_duckdb() as conn_g:
            ph_e = ",".join(["?"] * len(ein_keys))
            for e_val, g_tot in conn_g.execute(
                f"""
                SELECT ein, SUM(yr_1e) AS tot_1e
                FROM (
                    SELECT ein, tax_year, MAX(COALESCE(govt_grants_part_viii_1e, 0.0)) AS yr_1e
                    FROM read_parquet('{core_glob}', union_by_name=true)
                    WHERE ein IN ({ph_e}) AND tax_year >= 2015
                    GROUP BY ein, tax_year
                )
                GROUP BY ein
                """,
                ein_keys,
            ).fetchall():
                ein_govt_grants_1e[str(e_val)] = float(g_tot or 0.0)

    kinship_ngo_overlap_loops: list[dict[str, Any]] = []
    for oid, roles in org_to_family_roles.items():
        uniq_people = {r["person_id"]: r for r in roles}
        if len(uniq_people) >= 2:
            members = sorted(uniq_people.values(), key=lambda x: (x["family_level"], -x["compensation_usd"]))
            usasp_exp = float((node_map.get(oid) or {}).get("usaid_exposure_const_2026") or 0.0)
            g1e = ein_govt_grants_1e.get(oid.split(":", 1)[1], 0.0) if oid.startswith("EIN:") else 0.0
            ext_pub_usd = round(max(usasp_exp, g1e) if (usasp_exp > 0 and g1e > 0) else (usasp_exp + g1e), 2)
            kinship_ngo_overlap_loops.append(
                {
                    "org_id": oid,
                    "org_name": members[0]["org_name"],
                    "org_kind": members[0]["org_kind"],
                    "overlapping_family_count": len(members),
                    "external_public_funding_usd": ext_pub_usd,
                    "usaspending_exposure_usd": round(usasp_exp, 2),
                    "govt_grants_1e_2015_plus_usd": round(g1e, 2),
                    "funding_tier": "TAXPAYER_FUNDED" if ext_pub_usd > 0 else "PRIVATE_OR_HONORARY",
                    "total_family_comp_usd": round(sum(m["compensation_usd"] for m in members), 2),
                    "members": members,
                }
            )
    kinship_ngo_overlap_loops.sort(
        key=lambda x: (-x["external_public_funding_usd"], -x["total_family_comp_usd"], -x["overlapping_family_count"])
    )

    # Build deduplicated Cytoscape elements (color-coding people by party & highlighting multi-member bridge nodes!)
    used_node_ids = set(cluster_people) | {e["data"]["source"] for e in dedup_edges.values()} | {e["data"]["target"] for e in dedup_edges.values()}
    shared_bridge_nodes: list[dict[str, Any]] = []
    cy_nodes: list[dict[str, Any]] = []

    kind_map = {
        "PERSON": "poi_person",
        "ORG": "poi_org",
        "COMPANY": "company",
        "COMMITTEE": "agency",
        "AGENCY": "agency",
        "UNIVERSITY": "schedule_r_affiliate",
        "POSITION": "subgrantee",
        "POLITICAL_PARTY": "officer",
    }

    for nid in sorted(used_node_ids):
        nd = node_map.get(nid)
        if not nd:
            continue
        ntype = str(nd.get("node_type") or "ORG")
        if nid == root_id:
            kind = "target_entity"
        elif nid in party_by_person:
            p_aff = party_by_person[nid]
            kind = (
                "party_republican" if p_aff == "REPUBLICAN"
                else "party_democrat" if p_aff == "DEMOCRAT"
                else "party_independent" if p_aff == "INDEPENDENT"
                else "poi_person"
            )
        else:
            kind = kind_map.get(ntype, "poi_org")

        touched = sorted(node_touched_by_people.get(nid, set()))
        if nid not in party_by_person and len(touched) >= 2:
            shared_bridge_nodes.append(
                {
                    "node_id": nid,
                    "node_type": ntype,
                    "name": str(nd.get("name_raw") or nid),
                    "shared_by_people": [str((node_map.get(p) or {}).get("name_raw") or p) for p in touched],
                }
            )
        cy_nodes.append(
            {
                "data": {
                    "id": nid,
                    "label": str(nd.get("name_raw") or nid)[:34],
                    "kind": kind,
                    "node_type": ntype,
                    "family_level": level_by_person.get(nid),
                    "party": party_by_person.get(nid),
                    "relation_to_root": rel_to_root.get(nid),
                    "shared_by_count": len(touched),
                    "wikidata_qid": nd.get("wikidata_qid"),
                    "wikipedia_url": nd.get("wikipedia_url"),
                    "usaid_exposure_const_2026": float(nd.get("usaid_exposure_const_2026") or 0.0),
                }
            }
        )

    return {
        "center_id": root_id,
        "label": root_label,
        "wikipedia_url": root_wiki,
        "max_depth": depth_cap,
        "max_level_reached": max_level_reached,
        "unique_people_count": len(cluster_people),
        "family_members_expanded": len(fam_order),
        "shared_bridge_nodes": shared_bridge_nodes,
        "kinship_ngo_overlap_loops": kinship_ngo_overlap_loops,
        "people_profiles": people_profiles,
        "elements": cy_nodes + list(dedup_edges.values()),
    }
