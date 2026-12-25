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
        "mounted_core_workpapers": mounted_core,
        "mounted_domain_packs": mounted_packs,
        "unmounted_domain_packs": unmounted_packs,
        "slot_bindings": slot_bindings,
        "needs_schedule_hydration": needs_hydration,
    }


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m runbook.profiler <EIN>")
    print(json.dumps(profile_entity(sys.argv[1]), indent=2))


if __name__ == "__main__":
    main()
