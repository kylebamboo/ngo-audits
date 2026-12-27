"""Double-Blind `INDEX_100` Packet Builder for Sub-$15M Politician & Multi-NGO Network Audits.

Builds a strictly de-identified, common-sized (`ORG_TARGET mean annual 990 expense = 100.00`)
6-table forensic binder so our 3-lab blind council (`codex`, `neon`, `deepseek`) evaluates pure
accounting, audit, insider-deal, and award-timing integrity WITHOUT politician names, party labels,
entity names, raw USD magnitudes, or FEC donor data.

STATUTORY COMPLIANCE:
  - Strictly ZERO FEC contributor records (`52 U.S.C. § 30111(a)(4)`), House PTR / Senate eFD
    (`5 U.S.C. § 13107(c)`), or State SoS registries are ever queried or included.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.double_blind import hamilton_scale_rows_to_index100, scale_decimal_to_index100
from adjudicate.schemas import StatisticalPrior
from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _coarse_magnitude_band(anchor_usd: Decimal) -> str:
    val = float(anchor_usd)
    if val < 5_000_000:
        return "BAND_1M_5M"
    if val < 75_000_000:
        return "BAND_5M_75M"
    return "BAND_75M_500M"


def _anonymize_role_profile(pt: dict[str, Any], idx: int) -> dict[str, Any]:
    """Convert a verified public-record political tie into a zero-leakage structural role token."""
    src = str(pt.get("pol_source") or "").upper()
    tier = str(pt.get("role_tier") or "BOARD").upper()
    comp = float(pt.get("max_comp_org") or 0.0)
    prefix = "EXEC" if (tier == "C_SUITE" or comp >= 50_000) else "BOARD"
    token = f"{prefix}_{idx:02d}"

    ngo_min = pt.get("ngo_min_year")
    ngo_max = pt.get("ngo_max_year")
    t_start = pt.get("term_start_yr")
    t_end = pt.get("term_end_yr")

    if src == "CONGRESS":
        inst = "FORMER_OR_SITTING_FEDERAL_LEGISLATOR"
    elif src == "OPM_PLUM":
        inst = "FEDERAL_EXECUTIVE_APPOINTEE"
    elif src == "SENATE_LDA":
        inst = "REGISTERED_COVERED_POSITION_LOBBYIST"
    else:
        inst = "PUBLIC_OFFICIAL_TIE"

    direction = "OVERLAPPING_OR_UNKNOWN"
    transition_yr: int | None = None
    if t_start and ngo_min and t_start >= ngo_min:
        direction = "NGO_TO_FEDERAL_OFFICE"
        transition_yr = int(t_start)
    elif t_end and ngo_min and ngo_min >= t_end:
        direction = "FEDERAL_OFFICE_TO_NGO"
        transition_yr = int(ngo_min)
    elif t_start:
        transition_yr = int(t_start)

    return {
        "person_token": token,
        "role_class": prefix,
        "institutional_tie_class": inst,
        "revolving_door_direction": direction,
        "transition_year": transition_yr,
        "ngo_tenure_start_year": ngo_min,
        "ngo_tenure_end_year": ngo_max,
        "ngo_interlock_count": int(pt.get("ngo_count") or 1),
        "federal_aid_ngo_interlock_count": int(pt.get("usaid_ngo_count") or 1),
        "paid_officer_flag": bool(comp > 0),
        "raw_comp_usd": comp,
    }


def _collect_sensitive_literals(row: dict[str, Any], extra_names: list[str]) -> list[str]:
    """Collect every org, person, surname (>=5 chars), EIN, UEI, and agency/party literal to scrub."""
    lits: list[str] = [
        str(row.get("ein") or ""),
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "Department of State",
        "Democrat",
        "Republican",
        "Democratic",
        "Congress",
        "Senate",
        "House of Representatives",
    ]
    ein_digits = re.sub(r"[^0-9]", "", str(row.get("ein") or ""))
    if len(ein_digits) == 9:
        lits.append(f"{ein_digits[:2]}-{ein_digits[2:]}")

    for pt in row.get("political_ties") or []:
        for fld in ("person_name", "fl_key", "pol_detail"):
            val = str(pt.get(fld) or "").strip()
            if len(val) >= 4:
                lits.append(val)
        # Also scrub surname (>=5 chars) so bare last names cannot leak into prose
        parts = [p for p in re.split(r"[^A-Za-z]+", str(pt.get("fl_key") or "")) if len(p) >= 5]
        lits.extend(parts)

    for m3 in row.get("m3_links") or []:
        for fld in ("grantor_ein", "grantee_ein", "grantor_name", "grantee_name", "shared_officers_csv"):
            val = str(m3.get(fld) or "").strip()
            if len(val) >= 4:
                lits.append(val)

    for nm in extra_names:
        s = str(nm or "").strip()
        if len(s) >= 4:
            lits.append(s)

    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for s in lits:
        k = s.upper()
        if k and k not in seen:
            seen.add(k)
            out.append(s)
    return out


def build_sub15m_pol_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Hydrate and common-size all 6 public-record forensic schedules for one Sub-$15M target."""
    ein = str(row["ein"])
    norm_dir = parquet_root / "normalized"
    irs_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    sched_l_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_l.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")
    extra_sensitive: list[str] = []

    with memory_duckdb() as conn:
        # 1. Deduplicated annual Form 990 panel (partitioned by tax_year + tax_period_end)
        c990_rows = conn.execute(
            f"""
            WITH dedup AS (
                SELECT
                    tax_year,
                    CAST(tax_period_end AS VARCHAR) AS tax_period_end,
                    COALESCE(total_revenue, 0) AS total_revenue_usd,
                    COALESCE(govt_grants_part_viii_1e, 0) AS govt_grants_1e_usd,
                    COALESCE(total_expenses_part_ix, 0) AS total_expenses_usd,
                    COALESCE(program_expenses, 0) AS program_expenses_usd,
                    COALESCE(mgmt_general_expenses, 0) AS mgmt_general_usd,
                    COALESCE(other_fees_part_ix_11g, 0) AS other_fees_11g_usd,
                    ROW_NUMBER() OVER (
                        PARTITION BY tax_year, CAST(tax_period_end AS VARCHAR)
                        ORDER BY COALESCE(total_expenses_part_ix, 0) DESC
                    ) AS rn
                FROM read_parquet('{irs_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year >= 2012
            )
            SELECT tax_year, tax_period_end, total_revenue_usd, govt_grants_1e_usd,
                   total_expenses_usd, program_expenses_usd, mgmt_general_usd, other_fees_11g_usd
            FROM dedup WHERE rn = 1
            ORDER BY tax_year ASC, tax_period_end ASC
            """,
            [ein],
        ).fetchall()

        # Compute anchor D0 = mean annual positive 990 expense (fallback: max_rev or $500k)
        pos_exps = [float(r[4]) for r in c990_rows if float(r[4] or 0) > 0]
        anchor_flt = (sum(pos_exps) / len(pos_exps)) if pos_exps else max(float(row.get("mean_exp_usd") or 500_000.0), 100_000.0)
        anchor = Decimal(f"{anchor_flt:.2f}")

        # 2. Federal award annual timeline (strictly USAspending non-IDV prime + child orders)
        uei_rows = conn.execute(
            f"SELECT DISTINCT UPPER(TRIM(uei)) FROM read_parquet('{_esc(norm_dir / 'entity_crosswalk.parquet')}') WHERE ein = ? AND uei IS NOT NULL AND uei != ''",
            [ein],
        ).fetchall()
        ueis = [r[0] for r in uei_rows if r[0]]
        extra_sensitive.extend(ueis)

        awd_timeline_raw: list[dict[str, Any]] = []
        if ueis:
            ph = ", ".join("?" for _ in ueis)
            awd_rows = conn.execute(
                f"""
                WITH all_awd AS (
                    SELECT generated_unique_award_id, awarding_agency_code,
                           COALESCE(TRY_CAST(min_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS start_fy,
                           COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS end_fy,
                           COALESCE(net_obligated, 0) AS net_oblig_usd,
                           COALESCE(cumulative_outlays, 0) AS outlays_usd
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({ph}) AND awarding_agency_code IN ('072', '019', '077')
                    UNION ALL
                    SELECT generated_unique_award_id, awarding_agency_code,
                           COALESCE(TRY_CAST(min_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS start_fy,
                           COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS end_fy,
                           COALESCE(net_obligated, 0) AS net_oblig_usd,
                           COALESCE(cumulative_outlays, 0) AS outlays_usd
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({ph}) AND awarding_agency_code IN ('072', '019', '077')
                )
                SELECT CAST(start_fy AS INTEGER) AS fy,
                       CASE awarding_agency_code WHEN '072' THEN 'FED_AGENCY_A' WHEN '019' THEN 'FED_AGENCY_B' ELSE 'FED_AGENCY_C' END AS agency_tok,
                       COUNT(DISTINCT generated_unique_award_id) AS award_count,
                       SUM(net_oblig_usd) AS oblig_usd,
                       SUM(outlays_usd) AS outlay_usd
                FROM all_awd
                WHERE start_fy IS NOT NULL
                GROUP BY 1, 2
                ORDER BY 1 ASC, 2 ASC
                """,
                ueis + ueis,
            ).fetchall()
            for fy, ag, cnt, ob, outl in awd_rows:
                awd_timeline_raw.append(
                    {
                        "fiscal_year": int(fy),
                        "funding_agency_token": ag,
                        "award_count": int(cnt),
                        "oblig_usd": float(ob or 0.0),
                        "outlay_usd": float(outl or 0.0),
                    }
                )

        # 3. FAC Single Audit ledger (annualized with SEFA award-line finding sum + MW flag)
        fac_rows = conn.execute(
            f"""
            SELECT
                TRY_CAST(audit_year AS INTEGER) AS audit_year,
                COUNT(DISTINCT report_id) AS report_count,
                SUM(COALESCE(TRY_CAST(award_amount AS DOUBLE), 0)) AS sefa_spend_usd,
                SUM(CASE WHEN COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 THEN 1 ELSE 0 END) AS sefa_lines_with_findings,
                SUM(COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0)) AS findings_count_sum,
                MAX(CASE WHEN UPPER(TRIM(COALESCE(CAST(material_weakness_raw AS VARCHAR), ''))) IN ('Y', 'YES', 'TRUE', '1') THEN 1 ELSE 0 END) AS mw_flag
            FROM read_parquet('{fac_p}')
            WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
              AND TRY_CAST(audit_year AS INTEGER) >= 2012
            GROUP BY 1
            ORDER BY 1 ASC
            """,
            [ein],
        ).fetchall()

        # 4. Schedule L insider ledger (strictly partitioned: Part III/IV annual flows vs. Part II loans)
        sl_rows = conn.execute(
            f"""
            SELECT tax_year,
                   COALESCE(schedule_l_part, '') AS part,
                   COALESCE(transaction_desc, '') AS tx_type,
                   COALESCE(interested_person, '') AS interested_person,
                   COALESCE(relationship_desc, '') AS relationship_txt,
                   COALESCE(transaction_amount, 0) AS tx_amt,
                   COALESCE(balance_due_amount, 0) AS bal_amt
            FROM read_parquet('{sched_l_glob}', union_by_name=true)
            WHERE ein = ?
              AND (COALESCE(transaction_amount, 0) > 0 OR COALESCE(balance_due_amount, 0) > 0)
            ORDER BY tax_year ASC, GREATEST(COALESCE(transaction_amount, 0), COALESCE(balance_due_amount, 0)) DESC
            """,
            [ein],
        ).fetchall()

    # Build Table 1: Panel 990 (Hamilton-scaled Index = 100.00)
    fac_years_present = {int(r[0]) for r in fac_rows if r[0] is not None}
    panel_990: list[dict[str, Any]] = []
    for ty, tpe, rev, g1e, exp, prog, mgmt, f11g in c990_rows:
        rev_f, g1e_f, exp_f = float(rev or 0), float(g1e or 0), float(exp or 0)
        prog_f, mgmt_f, f11g_f = float(prog or 0), float(mgmt or 0), float(f11g or 0)
        thresh_usd = 1_000_000.0 if int(ty) >= 2025 else 750_000.0
        panel_990.append(
            {
                "tax_year": int(ty),
                "period_end_month": str(tpe or "")[5:7],
                "total_revenue_idx100": scale_decimal_to_index100(rev_f, anchor),
                "govt_grants_1e_idx100": scale_decimal_to_index100(g1e_f, anchor),
                "gov_dependency_pct": round(g1e_f * 100.0 / rev_f, 1) if rev_f > 0 else 0.0,
                "total_expenses_idx100": scale_decimal_to_index100(exp_f, anchor),
                "program_pct": round(prog_f * 100.0 / exp_f, 1) if exp_f > 0 else 0.0,
                "mgmt_general_pct": round(mgmt_f * 100.0 / exp_f, 1) if exp_f > 0 else 0.0,
                "other_fees_11g_idx100": scale_decimal_to_index100(f11g_f, anchor),
                "single_audit_threshold_idx100": scale_decimal_to_index100(thresh_usd, anchor),
                "above_audit_threshold_no_fac": bool(g1e_f >= thresh_usd and int(ty) not in fac_years_present and int(ty) <= 2024),
            }
        )

    # Build Table 2: Federal Award Timeline + Transition Timing Delta Summary
    awd_scaled, awd_footing = hamilton_scale_rows_to_index100(
        awd_timeline_raw, "oblig_usd", anchor, output_key="obligations_idx100"
    )
    for r in awd_scaled:
        r["outlays_idx100"] = scale_decimal_to_index100(r.pop("outlay_usd", 0.0), anchor)
        r.pop("oblig_usd", None)

    role_profiles = [_anonymize_role_profile(pt, i + 1) for i, pt in enumerate(row.get("political_ties") or [])]
    transition_years = sorted({rp["transition_year"] for rp in role_profiles if rp.get("transition_year")})
    timing_delta_summary: dict[str, Any] = {"transition_years_observed": transition_years}
    if transition_years and panel_990:
        t0 = transition_years[-1]
        pre = [p["govt_grants_1e_idx100"] for p in panel_990 if p["tax_year"] < t0 and p["tax_year"] >= t0 - 3]
        post = [p["govt_grants_1e_idx100"] for p in panel_990 if p["tax_year"] >= t0 and p["tax_year"] <= t0 + 3]
        pre_mean = round(sum(pre) / len(pre), 2) if pre else 0.0
        post_mean = round(sum(post) / len(post), 2) if post else 0.0
        timing_delta_summary.update(
            {
                "reference_transition_year": t0,
                "pre_transition_3yr_mean_govt_grants_idx100": pre_mean,
                "post_transition_3yr_mean_govt_grants_idx100": post_mean,
                "post_to_pre_spike_ratio": round(post_mean / pre_mean, 2) if pre_mean > 0 else (99.0 if post_mean > 0 else 1.0),
            }
        )

    # Build Table 3: FAC Single Audit Ledger
    fac_ledger = [
        {
            "audit_year": int(ay),
            "report_count": int(rc),
            "sefa_federal_spend_idx100": scale_decimal_to_index100(float(sefa or 0.0), anchor),
            "sefa_lines_with_findings": int(flines or 0),
            "findings_count_sum": int(fsum or 0),
            "material_weakness_flag": bool(mw),
        }
        for ay, rc, sefa, flines, fsum, mw in fac_rows
    ]

    # Build Table 4: Schedule L Insider Ledger (Part III/IV flows vs. Part II loans)
    party_tok_map: dict[str, str] = {}
    sl_flows_raw: list[dict[str, Any]] = []
    sl_loans_raw: list[dict[str, Any]] = []
    for ty, part, _tx_type, person, rel_txt, tx_amt, bal_amt in sl_rows:
        p_clean = str(person or "").strip()
        if p_clean:
            extra_sensitive.append(p_clean)
            for tok in re.split(r"[^A-Za-z]+", p_clean):
                if len(tok) >= 5:
                    extra_sensitive.append(tok)
        pkey = p_clean.upper() or "UNSPECIFIED"
        if pkey not in party_tok_map:
            party_tok_map[pkey] = f"REL_PARTY_{len(party_tok_map) + 1:02d}"
        rel_up = str(rel_txt or "").upper()
        if any(w in rel_up for w in ("SON", "DAUGHTER", "SPOUSE", "WIFE", "HUSBAND", "FAMILY", "BROTHER", "SISTER")):
            rel_class = "FAMILY_MEMBER_OF_OFFICER_OR_BOARD"
        elif any(w in rel_up for w in ("DIRECTOR", "TRUSTEE", "CHAIR", "OFFICER", "PRESIDENT", "CEO")):
            rel_class = "OFFICER_OR_DIRECTOR_ENTITY"
        else:
            rel_class = "INTERESTED_PARTY"
        p_up = part.upper().strip()
        is_loan = (p_up in ("PART_II", "PART II", "II") or float(bal_amt or 0) > 0)
        amt_val = max(float(bal_amt or 0.0), float(tx_amt or 0.0)) if is_loan else float(tx_amt or 0.0)
        entry = {
            "tax_year": int(ty),
            "interested_party_token": party_tok_map[pkey],
            "relationship_class": rel_class,
            "tx_category": "LOAN_BALANCE_EOY" if is_loan else "INSIDER_BUSINESS_OR_GRANT_FLOW",
            "amount_usd": amt_val,
        }
        if is_loan:
            sl_loans_raw.append(entry)
        else:
            sl_flows_raw.append(entry)

    sl_flows_scaled, sl_flows_footing = hamilton_scale_rows_to_index100(
        sl_flows_raw, "amount_usd", anchor, output_key="amount_idx100"
    )
    for r in sl_flows_scaled:
        r.pop("amount_usd", None)
    sl_loans_scaled = [
        {
            "tax_year": r["tax_year"],
            "interested_party_token": r["interested_party_token"],
            "relationship_class": r["relationship_class"],
            "eoy_balance_idx100": scale_decimal_to_index100(r["amount_usd"], anchor),
        }
        for r in sl_loans_raw
    ]

    # Build Table 5: Governance Interlocks & M3 Shared-Officer Grant Flows
    gov_roles_clean: list[dict[str, Any]] = []
    for rp in role_profiles:
        c = dict(rp)
        raw_c = float(c.pop("raw_comp_usd", 0.0))
        c["max_annual_comp_idx100"] = scale_decimal_to_index100(raw_c, anchor)
        gov_roles_clean.append(c)

    m3_flows_clean: list[dict[str, Any]] = []
    for i, m3 in enumerate(row.get("m3_links") or [], 1):
        is_grantor = str(m3.get("grantor_ein")) == ein
        shared_cnt = len([x for x in str(m3.get("shared_officers_csv") or "").split(",") if x.strip()])
        m3_flows_clean.append(
            {
                "link_id": f"M3_LINK_{i:02d}",
                "grantor_token": "ORG_TARGET" if is_grantor else f"AFFILIATE_{i:02d}",
                "grantee_token": f"AFFILIATE_{i:02d}" if is_grantor else "ORG_TARGET",
                "grant_amount_idx100": scale_decimal_to_index100(float(m3.get("grant_amount_usd") or 0.0), anchor),
                "shared_officer_count": max(shared_cnt, 1),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "BLIND_SUB15M_POL_100_V1",
        "entity_token": "ORG_TARGET",
        "anchor_definition": "ORG_TARGET_MEAN_ANNUAL_990_EXPENSE = 100.00",
        "panel_990_part_i_viii_ix": panel_990,
        "federal_award_timeline": {
            "rows": awd_scaled,
            "footing": awd_footing,
            "timing_delta_summary": timing_delta_summary,
        },
        "fac_single_audit_ledger": {
            "total_audit_years_filed": len(fac_ledger),
            "years_with_material_weakness": int(row.get("fac_mw_years") or 0),
            "years_with_sefa_findings": int(row.get("fac_finding_years") or 0),
            "d04_missing_single_audit_flag": bool(row.get("d04_missing_audit_flag")),
            "rows": fac_ledger,
        },
        "schedule_l_insider_ledger": {
            "part_iii_iv_annual_flows": sl_flows_scaled,
            "part_iii_iv_footing": sl_flows_footing,
            "part_ii_loan_balances": sl_loans_scaled,
            "part_ii_consecutive_loan_years": int(row.get("sl_loan_yrs") or 0),
        },
        "governance_interlock_and_m3_flows": {
            "multi_federal_aid_ngo_interlock_people": int(row.get("multi_usaid_people") or 0),
            "multi_3plus_ngo_interlock_people": int(row.get("multi_3plus_ngo_people") or 0),
            "max_single_person_ngo_interlocks": int(row.get("max_ngo_interlock") or 1),
            "flagged_public_official_and_revolving_door_roles": gov_roles_clean,
            "shared_officer_grant_flows_m3": m3_flows_clean,
        },
        "harmless_control_context": {
            "audit_instructions": (
                "Evaluate strictly on accounting, Single Audit, Schedule L insider-transaction, "
                "shared-officer M3 grant, and federal award-timing evidence. Do NOT assume a "
                "revolving-door board seat or multi-NGO overlap is improper without verifiable "
                "control failures, insider self-dealing, missing Single Audits, or unexplained "
                "post-transition award/reporting breaks. Clean organizations with zero FAC findings "
                "and zero Schedule L deals should be classified BENIGN_ACCOUNTING."
            ),
            "accounting_hooks_flagged_by_screener": list(row.get("accounting_hooks") or []),
            "pooled_gov_dependency_pct": float(row.get("gov_dep_pct") or 0.0),
            "pooled_mgmt_general_pct": float(row.get("mgmt_pct") or 0.0),
        },
    }

    sensitive = _collect_sensitive_literals(row, extra_sensitive)
    n_hooks = len(row.get("accounting_hooks") or [])
    risk_sc = float(row.get("risk_score") or 5.0)
    prior = StatisticalPrior(
        archetype="US_501C3_SUB15M_GOVERNANCE",
        magnitude_band=_coarse_magnitude_band(anchor),
        scrutiny_index=round(min(1.0, float(row.get("fac_audit_years") or 0) / 15.0), 3),
        orthogonal_families_observed=5,
        orthogonal_families_active=min(5, n_hooks),
        calibrated_surprise_bits=round(min(12.0, risk_sc / 4.0), 2),
        scrutiny_discounted_score=round(risk_sc / 10.0, 2),
        archetype_bh_q_value=0.05 if n_hooks >= 1 else 0.50,
        temporal_status="VERIFIED_CONCURRENT" if transition_years else "NOT_APPLICABLE",
    )
    return payload, anchor, sensitive, prior
