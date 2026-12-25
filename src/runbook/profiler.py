"""Step 0 Auto-Scoping Entity Capability Profiler (`entity_profile.json`).

Inspects local `irs_eo_bmf`, `irs990_core`, `fac_single_audits` (all federal agencies), and
optional hydrated `irs990_schedules_r` to emit a self-configuring `entity_profile.json`
manifest that binds the 5 universal NGO conservation slots and mounts only applicable
Domain Packs (`packs/federal_2cfr200.yaml`, `packs/cross_border_aid.yaml`, etc.).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common.config import DATA_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

DOMESTIC_COHORT_DIR = DATA_DIR / "parquet" / "domestic_cohort"


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def profile_entity(
    ein: str,
    *,
    parquet_root: Path = PARQUET_DIR,
    domestic_dir: Path = DOMESTIC_COHORT_DIR,
) -> dict[str, Any]:
    """Emit a zero-token `entity_profile.json` capability manifest for any U.S. nonprofit EIN."""
    clean_ein = re.sub(r"[^0-9]", "", ein).zfill(9)
    if len(clean_ein) != 9 or clean_ein == "000000000":
        raise ValueError(f"Invalid EIN: {ein!r}")

    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"
    sr_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet"
    dom_sr_p = domestic_dir / "irs990_schedules_r.parquet"
    sec_ent_p = parquet_root / "sec_edgar" / "sec_prime_entities.parquet"
    dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
    cw_p = parquet_root / "normalized" / "entity_crosswalk.parquet"

    # Auto-detect FOR_PROFIT commercial / SEC / ERISA prime EINs and mount packs/for_profit_prime.yaml!
    with memory_duckdb() as _chk:
        is_fp = False
        if sec_ent_p.exists():
            if _chk.execute(
                f"SELECT 1 FROM read_parquet('{_esc(sec_ent_p)}') WHERE ein = ? LIMIT 1", [clean_ein]
            ).fetchone():
                is_fp = True
        if not is_fp and cw_p.exists():
            crow = _chk.execute(
                f"SELECT entity_class FROM read_parquet('{_esc(cw_p)}') WHERE ein = ? LIMIT 1", [clean_ein]
            ).fetchone()
            if crow and crow[0] == "FOR_PROFIT":
                is_fp = True
        if not is_fp and dol_p.exists() and bmf_p.exists():
            in_bmf = _chk.execute(
                f"SELECT 1 FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ? LIMIT 1", [clean_ein]
            ).fetchone()
            in_dol = _chk.execute(
                f"SELECT 1 FROM read_parquet('{_esc(dol_p)}') WHERE spons_dfe_ein = ? LIMIT 1", [clean_ein]
            ).fetchone()
            if in_dol and not in_bmf:
                is_fp = True
        if is_fp:
            return profile_forprofit_prime(clean_ein, parquet_root=parquet_root)

    bmf_info: dict[str, Any] = {}
    core_stats: dict[str, Any] = {"filing_years": 0, "tier2_hydrated": False, "max_sched_f": 0.0, "max_expenses": 0.0}
    fac_by_prefix: dict[str, dict[str, Any]] = {}
    fac_total_usd = 0.0
    fac_findings_total = 0
    fa_cfda_usd = 0.0
    sched_r_related_eins: set[str] = set()

    with memory_duckdb() as conn:
        if bmf_p.exists():
            row = conn.execute(
                f"""
                SELECT org_name, state, zip5, subsection_code, ntee_code, ntee_major_group, group_exemption_num
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE ein = ?
                LIMIT 1
                """,
                [clean_ein],
            ).fetchone()
            if row:
                bmf_info = {
                    "org_name": row[0],
                    "state": row[1],
                    "zip5": row[2],
                    "subsection_code": str(row[3] or ""),
                    "ntee_code": str(row[4] or ""),
                    "ntee_major_group": str(row[5] or "UNKNOWN"),
                    "group_exemption_num": str(row[6] or ""),
                }

        if list((parquet_root / "irs990").glob("year=*/irs990_core.parquet")):
            crow = conn.execute(
                f"""
                SELECT
                    COUNT(DISTINCT tax_year) AS yr_cnt,
                    MIN(tax_year) AS min_yr,
                    MAX(tax_year) AS max_yr,
                    MAX(CASE WHEN tier2_matched THEN 1 ELSE 0 END) = 1 AS t2,
                    MAX(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0))) AS max_sf,
                    MAX(COALESCE(total_expenses_part_ix, 0.0)) AS max_exp,
                    MAX(COALESCE(govt_grants_part_viii_1e, 0.0)) AS max_1e,
                    MAX(CASE WHEN has_schedule_r_xml THEN 1 ELSE 0 END) = 1 AS has_sr
                FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
                WHERE ein = ? AND tax_year IS NOT NULL
                """,
                [clean_ein],
            ).fetchone()
            if crow and crow[0]:
                core_stats = {
                    "filing_years": int(crow[0]),
                    "year_span": [int(crow[1]), int(crow[2])],
                    "tier2_hydrated": bool(crow[3]),
                    "max_sched_f": float(crow[4] or 0.0),
                    "max_expenses": float(crow[5] or 0.0),
                    "max_govt_grants_1e": float(crow[6] or 0.0),
                    "has_schedule_r_flag": bool(crow[7]),
                }

        if fac_p.exists():
            frows = conn.execute(
                f"""
                SELECT
                    split_part(COALESCE(cfda_number, ''), '.', 1) AS prefix,
                    COUNT(DISTINCT audit_year) AS audit_years,
                    MIN(audit_year) AS min_yr,
                    MAX(audit_year) AS max_yr,
                    SUM(COALESCE(award_amount, 0.0)) AS tot_usd,
                    SUM(CASE WHEN TRY_CAST(findings_count_raw AS INTEGER) > 0 THEN TRY_CAST(findings_count_raw AS INTEGER) ELSE 0 END) AS findings
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein = ? AND audit_year >= 2016
                GROUP BY 1
                ORDER BY tot_usd DESC
                """,
                [clean_ein],
            ).fetchall()
            for pref, ayrs, min_y, max_y, tot, fnd in frows:
                p_str = str(pref or "UNK")
                tot_f = float(tot or 0.0)
                fnd_i = int(fnd or 0)
                fac_total_usd += tot_f
                fac_findings_total += fnd_i
                if p_str in ("98", "19", "77"):
                    fa_cfda_usd += tot_f
                fac_by_prefix[p_str] = {
                    "audit_years": int(ayrs or 0),
                    "year_span": [int(min_y), int(max_y)] if min_y and max_y else None,
                    "sefa_expended_usd": round(tot_f, 2),
                    "findings_count": fnd_i,
                }

        # Check Schedule R cluster in either main Stage 1B lake or hydrated domestic cohort dir
        for sr_target in (sr_glob if list((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet")) else None, dom_sr_p if dom_sr_p.exists() else None):
            if sr_target is None:
                continue
            srows = conn.execute(
                f"""
                SELECT DISTINCT related_ein
                FROM read_parquet('{_esc(sr_target)}', union_by_name=true)
                WHERE ein = ? AND related_ein IS NOT NULL AND related_ein <> ?
                """,
                [clean_ein, clean_ein],
            ).fetchall()
            for (rein,) in srows:
                if rein:
                    sched_r_related_eins.add(str(rein))

    subsec = bmf_info.get("subsection_code", "")
    grp_ex = bmf_info.get("group_exemption_num", "")
    if core_stats["filing_years"] == 0 and (grp_ex or bmf_info.get("ntee_major_group") == "X"):
        tax_archetype = "CHURCH_OR_GROUP_EXEMPT"
    elif subsec == "04":
        tax_archetype = "501C4_ADVOCACY"
    elif subsec in ("03", "3", ""):
        tax_archetype = "501C3_CHARITY"
    else:
        tax_archetype = f"501C{subsec}_EXEMPT"

    inflow_regimes: list[str] = []
    if fac_total_usd > 0 or core_stats.get("max_govt_grants_1e", 0.0) > 0:
        inflow_regimes.append("FEDERAL_ASSISTANCE" if fac_total_usd > 0 else "GOVT_GRANTS_990_1E")
    if not inflow_regimes:
        inflow_regimes.append("INSTITUTIONAL_PHILANTHROPY_OR_FEE_FOR_SERVICE")

    is_cross_border = (core_stats["max_sched_f"] > 0.0) or (fa_cfda_usd > 0.0)
    delivery_topology = "CROSS_BORDER" if is_cross_border else "DOMESTIC_DIRECT_OR_PASS_THROUGH"
    boundary_topology = (
        "MULTI_ENTITY_CLUSTER"
        if (sched_r_related_eins or core_stats.get("has_schedule_r_flag"))
        else "STANDALONE_EIN"
    )

    mounted_core = [
        "core/wp_01_entity_cluster_scope.yaml",
        "core/wp_02_governance_and_loe.yaml",
        "core/wp_03_overhead_and_11g_drift.yaml",
        "core/wp_04_insider_transactions.yaml",
        "core/wp_05_table_integrity.yaml",
    ]
    mounted_packs: list[str] = []
    unmounted_packs: list[str] = []

    if fac_total_usd > 0:
        mounted_packs.append("packs/federal_2cfr200.yaml")
    else:
        unmounted_packs.append("packs/federal_2cfr200.yaml")

    if is_cross_border:
        mounted_packs.append("packs/cross_border_aid.yaml")
    else:
        unmounted_packs.append("packs/cross_border_aid.yaml")

    if tax_archetype == "501C4_ADVOCACY" or boundary_topology == "MULTI_ENTITY_CLUSTER":
        mounted_packs.append("packs/c3_c4_advocacy_boundary.yaml")
    else:
        unmounted_packs.append("packs/c3_c4_advocacy_boundary.yaml")

    if not is_cross_border:
        mounted_packs.append("packs/state_local_procurement.yaml")
    else:
        unmounted_packs.append("packs/state_local_procurement.yaml")

    slot_bindings = {
        "External_Inflow_Ledger": (
            "usaspending_prime + unified_subawards + fac_single_audits"
            if is_cross_border
            else "fac_single_audits (all federal agencies) + reverse_schedule_i_inflows"
        ),
        "Mission_Outflow_Channel": (
            "Schedule F (GREATEST(part1, part2)) net of Schedule I"
            if is_cross_border
            else "Schedule I domestic sub-grants + Part IX direct program payroll/services"
        ),
        "Friction_And_Leakage_Pool": "d01a CORE_OVERHEAD_11G_DRIFT (Part IX Col C M&G + separate Line 11g, ASU 2016-14 controlled)",
        "Insider_Counterparty_Graph": "Part VII-A + Part VII-B + Schedule L + Schedule R",
        "Harmless_Accounting_Checklist": (
            ["NICRA", "MULTI_YEAR_FORWARD_FUNDING", "IN_KIND_COMMODITIES", "GROUP_EXEMPTION", "ASU_2016_14"]
            if is_cross_border
            else ["ASU_2016_14", "HUD_HHS_COST_ALLOCATION", "ENDOWMENT_RESTRICTIONS", "FISCAL_SPONSOR_PASS_THROUGH"]
        ),
    }

    dom_hydrated = (domestic_dir / "irs990_schedules_part7.parquet").exists()
    needs_hydration = (not core_stats["tier2_hydrated"]) and (not dom_hydrated) and (tax_archetype != "CHURCH_OR_GROUP_EXEMPT")

    # v1.5: Attach CC0 SAM.gov Public V2 street/CAGE & fenced local state_registries context if available
    registry_trace: dict[str, Any] = _lookup_sam_and_state_traceability(
        parquet_root=parquet_root,
        ein=clean_ein,
        uei=None,
        org_name=bmf_info.get("org_name"),
    )

    return {
        "ein": clean_ein,
        "org_name": bmf_info.get("org_name") or clean_ein,
        "bmf": bmf_info,
        "tax_archetype": tax_archetype,
        "inflow_regimes": inflow_regimes,
        "delivery_topology": delivery_topology,
        "boundary_topology": boundary_topology,
        "schedule_r_related_eins": sorted(sched_r_related_eins),
        "irs990_core_summary": core_stats,
        "fac_sefa_summary": {
            "total_expended_usd_2016_plus": round(fac_total_usd, 2),
            "foreign_assistance_cfda_usd": round(fa_cfda_usd, 2),
            "total_findings_2016_plus": fac_findings_total,
            "by_cfda_prefix": fac_by_prefix,
        },
        "registry_traceability": registry_trace,
        "mounted_core_workpapers": mounted_core,
        "mounted_domain_packs": mounted_packs,
        "unmounted_domain_packs": unmounted_packs,
        "slot_bindings": slot_bindings,
        "needs_schedule_hydration": needs_hydration,
    }


def _lookup_sam_and_state_traceability(
    *,
    parquet_root: Path,
    ein: str | None,
    uei: str | None,
    org_name: str | None,
) -> dict[str, Any]:
    """Zero-token lookup into CC0 `sam_public_v2/` and fenced local `state_registries/`."""
    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    cl_p = parquet_root / "sam_public_v2" / "sam_shared_address_clusters.parquet"
    st_ent_p = parquet_root / "state_registries" / "state_entities.parquet"
    st_off_p = parquet_root / "state_registries" / "state_entity_officers.parquet"

    out: dict[str, Any] = {
        "sam_public_v2": None,
        "sam_shared_address_cluster": None,
        "state_registry_matches": [],
    }
    if not (sam_p.exists() or st_ent_p.exists()):
        return out

    with memory_duckdb() as conn:
        if sam_p.exists() and (uei or ein):
            srow = conn.execute(
                f"""
                SELECT uei, cage, legal_name, phy_line1, phy_city, phy_state, phy_zip5, phy_country, phy_addr_norm, business_types, primary_naics
                FROM read_parquet('{_esc(sam_p)}')
                WHERE (? IS NOT NULL AND uei = ?)
                   OR (? IS NOT NULL AND crosswalk_ein = ?)
                LIMIT 1
                """,
                [uei, uei, ein, ein],
            ).fetchone()
            if srow:
                out["sam_public_v2"] = {
                    "uei": srow[0],
                    "cage": srow[1],
                    "legal_name": srow[2],
                    "phy_line1": srow[3],
                    "phy_city": srow[4],
                    "phy_state": srow[5],
                    "phy_zip5": srow[6],
                    "phy_country": srow[7],
                    "phy_addr_norm": srow[8],
                    "business_types": srow[9],
                    "primary_naics": srow[10],
                }
                if srow[8] and cl_p.exists():
                    crow = conn.execute(
                        f"""
                        SELECT distinct_uei_count, distinct_legal_name_count, cluster_total_oblig_usd, entity_classes, LEFT(member_ueis_and_names, 240)
                        FROM read_parquet('{_esc(cl_p)}')
                        WHERE phy_addr_norm = ?
                        LIMIT 1
                        """,
                        [srow[8]],
                    ).fetchone()
                    if crow:
                        out["sam_shared_address_cluster"] = {
                            "phy_addr_norm": srow[8],
                            "distinct_uei_count": int(crow[0]),
                            "distinct_legal_name_count": int(crow[1]),
                            "cluster_total_oblig_usd": float(crow[2] or 0.0),
                            "entity_classes": crow[3],
                            "members_preview": crow[4],
                        }

        if st_ent_p.exists() and (ein or org_name):
            norm_nm = re.sub(
                r"\s+",
                " ",
                re.sub(
                    r"\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\b",
                    "",
                    re.sub(r"[^A-Z0-9 ]", " ", (org_name or "").upper()),
                ),
            ).strip()
            st_rows = conn.execute(
                f"""
                SELECT state, entity_id, entity_name, status, entity_type, formed_date, fei_ein, phy_addr_norm, registered_agent_name
                FROM read_parquet('{_esc(st_ent_p)}')
                WHERE (? IS NOT NULL AND fei_ein = ?)
                   OR (? <> '' AND entity_name_norm = ?)
                LIMIT 5
                """,
                [ein, ein, norm_nm, norm_nm],
            ).fetchall()
            for r in st_rows:
                officers: list[dict[str, Any]] = []
                if st_off_p.exists():
                    orows = conn.execute(
                        f"""
                        SELECT role, person_or_agent_name, addr_norm
                        FROM read_parquet('{_esc(st_off_p)}')
                        WHERE state = ? AND entity_id = ?
                        LIMIT 10
                        """,
                        [r[0], r[1]],
                    ).fetchall()
                    officers = [{"role": o[0], "name": o[1], "addr_norm": o[2]} for o in orows]
                out["state_registry_matches"].append(
                    {
                        "state": r[0],
                        "entity_id": r[1],
                        "entity_name": r[2],
                        "status": r[3],
                        "entity_type": r[4],
                        "formed_date": r[5],
                        "fei_ein": r[6],
                        "phy_addr_norm": r[7],
                        "registered_agent_name": r[8],
                        "officers": officers,
                    }
                )
    return out


def profile_forprofit_prime(
    identifier: str,
    *,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Emit a zero-token `entity_profile.json` capability manifest for any FOR_PROFIT prime (UEI, EIN, CIK, or ticker).

    Automatically mounts `packs/for_profit_prime.yaml`, classifies `PUBLIC_SEC_FILER` vs `PRIVATE_ERISA_ESOP_FILER`,
    and binds the 4-item For-Profit Harmless Accounting Checklist.
    """
    raw_id = identifier.strip().upper()
    digits_id = re.sub(r"[^0-9]", "", raw_id)
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
    sec_ent_p = parquet_root / "sec_edgar" / "sec_prime_entities.parquet"
    sec_fin_p = parquet_root / "sec_edgar" / "sec_prime_financials.parquet"

    cw_info: dict[str, Any] = {}
    sec_info: dict[str, Any] = {}
    dol_info: dict[str, Any] = {}

    with memory_duckdb() as conn:
        if sec_ent_p.exists():
            srow = conn.execute(
                f"""
                SELECT cik, ein, ticker, entity_name, entity_name_norm, sic, sic_description, latest_10k_date
                FROM read_parquet('{_esc(sec_ent_p)}')
                WHERE upper(COALESCE(ticker, '')) = ?
                   OR cik = ?
                   OR ein = ?
                LIMIT 1
                """,
                [raw_id, digits_id.zfill(10) if digits_id else "", digits_id.zfill(9) if digits_id else ""],
            ).fetchone()
            if srow:
                sec_info = {
                    "cik": srow[0],
                    "ein": srow[1],
                    "ticker": srow[2],
                    "entity_name": srow[3],
                    "entity_name_norm": srow[4],
                    "sic": srow[5],
                    "sic_description": srow[6],
                    "latest_10k_date": srow[7],
                }
                if sec_fin_p.exists():
                    frow = conn.execute(
                        f"""
                        SELECT MAX(fiscal_year), MAX(gross_revenue_usd), MAX(federal_fa_revenue_share)
                        FROM read_parquet('{_esc(sec_fin_p)}')
                        WHERE cik = ?
                        """,
                        [srow[0]],
                    ).fetchone()
                    if frow and frow[0]:
                        sec_info["latest_fy"] = int(frow[0])
                        sec_info["max_gross_revenue_usd"] = float(frow[1] or 0.0)
                        sec_info["max_federal_fa_revenue_share"] = float(frow[2] or 0.0)

        if cw_p.exists():
            crow = conn.execute(
                f"""
                SELECT canonical_entity_id, ein, duns, uei, canonical_name_norm, entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE upper(COALESCE(uei, '')) = ?
                   OR ein = ?
                   OR canonical_name_norm LIKE ?
                ORDER BY (entity_class = 'FOR_PROFIT') DESC
                LIMIT 1
                """,
                [
                    raw_id,
                    (sec_info.get("ein") or (digits_id.zfill(9) if len(digits_id) == 9 else "")),
                    f"%{raw_id}%" if len(raw_id) >= 4 else "__NO_MATCH__",
                ],
            ).fetchone()
            if crow:
                cw_info = {
                    "canonical_entity_id": crow[0],
                    "ein": crow[1],
                    "duns": crow[2],
                    "uei": crow[3],
                    "canonical_name_norm": crow[4],
                    "entity_class": crow[5],
                }

        lookup_ein = sec_info.get("ein") or cw_info.get("ein") or (digits_id.zfill(9) if len(digits_id) == 9 else None)
        if dol_p.exists():
            drow = conn.execute(
                f"""
                SELECT
                    spons_dfe_ein,
                    MAX(sponsor_name_norm) AS nm,
                    COUNT(DISTINCT plan_year) AS yrs,
                    MAX(plan_year) AS max_yr,
                    MAX(CASE WHEN has_esop_plan THEN 1 ELSE 0 END) = 1 AS is_esop,
                    MAX(us_active_headcount_proxy) AS peak_hc,
                    MAX(esop_emplr_sec_eoy_usd) AS peak_esop_sec,
                    MAX(CASE WHEN has_party_in_interest_violation OR has_defaulted_loan THEN 1 ELSE 0 END) = 1 AS comp_flag
                FROM read_parquet('{_esc(dol_p)}')
                WHERE spons_dfe_ein = ?
                   OR upper(COALESCE(match_anchor, '')) = ?
                   OR sponsor_name_norm LIKE ?
                GROUP BY spons_dfe_ein
                ORDER BY peak_hc DESC NULLS LAST
                LIMIT 1
                """,
                [
                    lookup_ein or "",
                    raw_id,
                    f"%{cw_info.get('canonical_name_norm', raw_id)[:18]}%" if len(raw_id) >= 4 else "__NO_MATCH__",
                ],
            ).fetchone()
            if drow:
                dol_info = {
                    "spons_dfe_ein": drow[0],
                    "sponsor_name_norm": drow[1],
                    "plan_years": int(drow[2] or 0),
                    "latest_plan_year": int(drow[3]) if drow[3] else None,
                    "has_esop_plan": bool(drow[4]),
                    "peak_us_active_headcount_proxy": int(drow[5]) if drow[5] is not None else None,
                    "peak_esop_emplr_sec_usd": float(drow[6]) if drow[6] is not None else None,
                    "has_erisa_compliance_flag": bool(drow[7]),
                }

    is_public = bool(sec_info)
    forprofit_archetype = (
        "PUBLIC_SEC_FILER"
        if is_public
        else ("PRIVATE_ERISA_ESOP_FILER" if dol_info.get("has_esop_plan") else "PRIVATE_COMMERCIAL_PRIME")
    )
    registry_trace = _lookup_sam_and_state_traceability(
        parquet_root=parquet_root,
        ein=sec_info.get("ein") or cw_info.get("ein") or dol_info.get("spons_dfe_ein"),
        uei=cw_info.get("uei"),
        org_name=sec_info.get("entity_name") or cw_info.get("canonical_name_norm") or dol_info.get("sponsor_name_norm"),
    )
    return {
        "identifier": raw_id,
        "entity_class": "FOR_PROFIT",
        "org_name": sec_info.get("entity_name") or cw_info.get("canonical_name_norm") or dol_info.get("sponsor_name_norm") or raw_id,
        "tax_archetype": forprofit_archetype,
        "inflow_regimes": ["FEDERAL_CONTRACTS_AND_IDVS"],
        "delivery_topology": "COMMERCIAL_PRIME_AND_SUBAWARDS",
        "boundary_topology": "SEC_EXHIBIT21_CORPORATE_GROUP" if is_public else "ERISA_SPONSOR_HOLDING_GROUP",
        "crosswalk": cw_info,
        "sec_edgar_summary": sec_info,
        "dol_erisa_summary": dol_info,
        "registry_traceability": registry_trace,
        "mounted_core_workpapers": [
            "core/wp_01_entity_cluster_scope.yaml",
            "core/wp_02_governance_and_loe.yaml",
        ],
        "mounted_domain_packs": ["packs/for_profit_prime.yaml"],
        "unmounted_domain_packs": [
            "packs/federal_2cfr200.yaml",
            "packs/cross_border_aid.yaml",
            "packs/c3_c4_advocacy_boundary.yaml",
            "packs/state_local_procurement.yaml",
        ],
        "slot_bindings": {
            "External_Inflow_Ledger": "usaspending_prime + v_idv_family_rollup (MATOC shared-pool capped)",
            "Mission_Outflow_Channel": "unified_subawards (FSRS sub-award pass-through ratio)",
            "Friction_And_Leakage_Pool": (
                "SEC 10-K XBRL SG&A + buybacks + DEF 14A CEO comp + DOL Form 5500 ERISA"
                if is_public
                else "DOL Form 5500 Schedule H/C admin & ESOP equity + FFATA officers 1..5"
            ),
            "Insider_Counterparty_Graph": (
                "SEC Form 4 (Code 'S' vs 'F', aff10b5One) + Exhibit 21 + FFATA officers"
                if is_public
                else "DOL Schedule H Part IV party-in-interest + Schedule C providers + FFATA officers"
            ),
            "Harmless_Accounting_Checklist": [
                "FAR_CONTRACT_TYPE_MIX",
                "NON_US_LOCAL_NATIONAL_ERISA_EXCLUSION",
                "PORTFOLIO_DIVERSIFICATION_FA_SHARE",
                "RULE_10B5_1_AND_ESOP_DIVERSIFICATION",
            ],
        },
        "needs_schedule_hydration": False,
    }


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m runbook.profiler <EIN>")
    print(json.dumps(profile_entity(sys.argv[1]), indent=2))


if __name__ == "__main__":
    main()
