"""Joint Twin-Shell 3-Lab Big 4 Engagement (`44 FARNSWORTH ST`, $6.14B Hybrid HQ).

Consolidates ALL co-located entities sharing a `PHYSICAL_HQ_CLUSTER` (e.g.,
`44 FARNSWORTH ST|BOSTON|MA|02210`: `John Snow, Inc.` [FOR_PROFIT] +
`JSI Research & Training Institute, Inc.` [US_501C3, EIN 04-2679824] +
`World Education, Inc.` [US_501C3, EIN 13-1804349]) into a single Big 4
Electronic Workpaper Binder auditing:
  - Tab 1: Physical HQ cluster roster (`SAM.gov` CAGE/UEI/NAICS + `entity_crosswalk`)
  - Tab 2: Federal award routing across the tax boundary (`ASST_NON` grants vs `CONT_AWD`
           FAR contracts across all co-located UEIs, 2001–2026)
  - Tab 3: Cross-boundary financial flows (`Part VII-B` payments, `Schedule L` related-party
           transactions, `Schedule R` Parts II/IV/V disclosures, and same-roof `FSRS` sub-awards)
  - Tab 4: Shared executive compensation & combined `>40–90 hr/wk` LOE across co-located 990s
           + `John Snow, Inc.` DOL Form 5500 (`EIN 04-2578580`) ERISA headcount & FFATA officers
  - Tab 5: Consolidated `FAC` Single Audits & multi-year Form 990 overhead curves

Dispatches strictly blind Round-1 review to our non-Claude 3-Lab Fleet
(`#ngo-usaid-codex` `gpt-6.2-sol high`, `#ngo-usaid-neon` `gemini-4-neon-high`,
`#ngo-usaid-deepseek` `deepseek-flash`), auto-triggers Round-2 EQCR if split,
persists to PostgreSQL (`suspect_packets` + `model_verdicts`), and renders a
GAGAS 5-Cs dossier under `data/dossiers/`.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from adjudicate.acp_client import (
    ACPLabSpec,
    default_three_lab_specs,
    run_blind_packet_review,
    run_eqcr_cross_exam_round2,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import LabChannel, VerdictJSON
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import save_content_addressed

DOSSIERS_DIR = REPO_ROOT / "data" / "dossiers"
ENGAGEMENTS_DIR = ARTIFACTS_DIR / "engagements"

FARNSWORTH_ADDR = "44 FARNSWORTH ST|BOSTON|MA|02210"
FARNSWORTH_DOL_EINS = ["042578580"]


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def build_twin_shell_workpaper_binder(
    phy_addr_norm: str = FARNSWORTH_ADDR,
    *,
    extra_dol_eins: list[str] | None = None,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Build a cent-exact consolidated Big 4 workpaper binder for a co-located 501(c)(3) + FOR_PROFIT HQ."""
    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    as_p = parquet_root / "normalized" / "awards_standalone.parquet"
    ac_p = parquet_root / "normalized" / "awards_child_orders.parquet"
    idv_p = parquet_root / "normalized" / "v_idv_family_rollup.parquet"
    sub_p = parquet_root / "normalized" / "unified_subawards.parquet"
    cw_p = parquet_root / "normalized" / "entity_crosswalk.parquet"
    dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"
    p7_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet"
    p7b_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_part7b.parquet"
    sl_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_l.parquet"
    sr_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet"

    with memory_duckdb() as conn:
        members = conn.execute(
            f"""
            SELECT uei, canonical_entity_id, crosswalk_name, entity_class, crosswalk_ein, cage, legal_name, primary_naics, business_types
            FROM read_parquet('{_esc(sam_p)}')
            WHERE phy_addr_norm = ?
            ORDER BY entity_class, legal_name
            """,
            [phy_addr_norm],
        ).fetchall()
        if not members:
            raise ValueError(f"No SAM.gov members found at {phy_addr_norm!r}")

        ueis = [str(m[0]) for m in members]
        c3_eins = sorted({str(m[4]) for m in members if m[4]})
        dol_eins = sorted(set(c3_eins) | set(extra_dol_eins or []))

        uei_ph = ", ".join(["?"] * len(ueis))
        ein_ph = ", ".join(["?"] * len(c3_eins)) if c3_eins else "''"

        # Tab 2: Federal award routing across tax boundary (ASST_NON vs CONT_AWD vs IDV)
        routing_rows = conn.execute(
            f"""
            WITH all_awd AS (
                SELECT UPPER(TRIM(recipient_uei)) AS uei, award_kind, awarding_agency_code,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                       min_fiscal_year, max_fiscal_year, officers_csv
                FROM read_parquet('{_esc(as_p)}')
                WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
                UNION ALL
                SELECT UPPER(TRIM(recipient_uei)) AS uei, award_kind, awarding_agency_code,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                       min_fiscal_year, max_fiscal_year, officers_csv
                FROM read_parquet('{_esc(ac_p)}')
                WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
            )
            SELECT
                uei,
                award_kind,
                awarding_agency_code,
                COUNT(*) AS awards,
                MIN(min_fiscal_year) AS min_fy,
                MAX(max_fiscal_year) AS max_fy,
                ROUND(SUM(oblig_nom), 2) AS oblig_nom_usd,
                ROUND(SUM(oblig_2026), 2) AS oblig_const_2026_usd
            FROM all_awd
            GROUP BY 1, 2, 3
            ORDER BY 8 DESC
            """,
            [*ueis, *ueis],
        ).fetchall()

        total_cluster_nom = round(sum(float(r[6] or 0.0) for r in routing_rows), 2)
        total_cluster_2026 = round(sum(float(r[7] or 0.0) for r in routing_rows), 2)

        # FFATA officers disclosed on FOR_PROFIT prime awards
        ffata_rows = conn.execute(
            f"""
            SELECT DISTINCT UPPER(TRIM(recipient_uei)) AS uei, officers_csv
            FROM read_parquet('{_esc(ac_p)}')
            WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
              AND officers_csv IS NOT NULL AND TRIM(officers_csv) <> ''
            LIMIT 10
            """,
            ueis,
        ).fetchall()

        # Tab 3A: Same-roof FSRS sub-awards between co-located UEIs
        same_roof_fsrs = conn.execute(
            f"""
            WITH prime_ueis AS (
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(as_p)}')
                WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
                UNION ALL
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(ac_p)}')
                WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
            ),
            duns_to_uei AS (
                SELECT DISTINCT LPAD(REGEXP_REPLACE(duns, '[^0-9]', '', 'g'), 9, '0') AS duns9, UPPER(TRIM(uei)) AS uei
                FROM read_parquet('{_esc(cw_p)}')
                WHERE duns IS NOT NULL AND UPPER(TRIM(uei)) IN ({uei_ph})
            ),
            fsrs AS (
                SELECT
                    p.prime_uei,
                    COALESCE(
                        CASE WHEN LENGTH(TRIM(u.subawardee_uei_or_duns)) = 12 THEN UPPER(TRIM(u.subawardee_uei_or_duns)) END,
                        d.uei
                    ) AS sub_uei,
                    u.fiscal_year,
                    CAST(u.subaward_amount_nominal AS DOUBLE) AS amt_nom,
                    CAST(u.subaward_amount_const_2026 AS DOUBLE) AS amt_2026
                FROM read_parquet('{_esc(sub_p)}') u
                INNER JOIN prime_ueis p ON u.prime_award_unique_key = p.generated_unique_award_id
                LEFT JOIN duns_to_uei d ON LPAD(REGEXP_REPLACE(COALESCE(u.subawardee_uei_or_duns, ''), '[^0-9]', '', 'g'), 9, '0') = d.duns9
                WHERE u.source_ledger = 'FSRS'
            )
            SELECT prime_uei, sub_uei, COUNT(*) AS txns, MIN(fiscal_year) AS min_fy, MAX(fiscal_year) AS max_fy,
                   ROUND(SUM(amt_nom), 2) AS nom_usd, ROUND(SUM(amt_2026), 2) AS const_2026_usd
            FROM fsrs
            WHERE sub_uei IN ({uei_ph})
            GROUP BY 1, 2
            ORDER BY 6 DESC
            """,
            [*ueis, *ueis, *ueis, *ueis],
        ).fetchall()

        # Tab 3B: Cross-boundary Part VII-B, Schedule L, Schedule R disclosures for co-located 501(c)(3)s
        cross_p7b: list[dict[str, Any]] = []
        cross_sl: list[dict[str, Any]] = []
        sched_r_summary: list[dict[str, Any]] = []
        shared_officers: list[dict[str, Any]] = []
        financial_curves: list[dict[str, Any]] = []
        fac_summary: list[dict[str, Any]] = []

        if c3_eins:
            # Dynamically match co-located member name stems across Part VII-B contractors (never hardcode one HQ!)
            member_stems: list[str] = []
            for m in members:
                for raw_nm in (m[6], m[2]):
                    if not raw_nm:
                        continue
                    cleaned = str(raw_nm).upper()
                    for stop in (" INC.", " INC", " LLC", " L.L.C.", " CORP", " FOUNDATION", " (THE)", ",", "."):
                        cleaned = cleaned.replace(stop, " ")
                    cleaned = " ".join(cleaned.split())
                    if len(cleaned) >= 5:
                        member_stems.append(cleaned)
                        # First 2 significant words as prefix stem (e.g. "JOHN SNOW", "WORLD EDUCATION", "DALBERG CONSULTING")
                        words = [w for w in cleaned.split() if len(w) >= 3 and w not in ("THE", "FOR", "AND", "OF", "USA", "INC", "LLC")]
                        if len(words) >= 2:
                            member_stems.append(" ".join(words[:2]))
            member_stems = list(dict.fromkeys(member_stems))

            p7b_all_rows = conn.execute(
                f"""
                SELECT ein, tax_year, contractor_name, services_desc, ROUND(SUM(compensation_amt), 2) AS amt
                FROM read_parquet('{_esc(p7b_glob)}', union_by_name=true)
                WHERE ein IN ({ein_ph}) AND tax_year >= 2019
                GROUP BY 1, 2, 3, 4
                ORDER BY 2 DESC, 5 DESC
                LIMIT 200
                """,
                c3_eins,
            ).fetchall()
            matched_p7b = []
            other_p7b = []
            for r in p7b_all_rows:
                cn_up = str(r[2] or "").upper()
                is_coloc = any(st in cn_up for st in member_stems) or ("JSI" in cn_up and any("JOHN SNOW" in s for s in member_stems))
                entry = {
                    "paying_ein": r[0],
                    "tax_year": int(r[1]),
                    "contractor_name": r[2],
                    "services": r[3],
                    "amount_usd": float(r[4]),
                    "matches_colocated_member": bool(is_coloc),
                }
                if is_coloc:
                    matched_p7b.append(entry)
                elif len(other_p7b) < 8:
                    other_p7b.append(entry)
            cross_p7b = matched_p7b[:20] + other_p7b[:8]

            for r in conn.execute(
                f"""
                SELECT ein, tax_year, schedule_l_part, interested_person, relationship_desc, transaction_desc,
                       ROUND(SUM(COALESCE(transaction_amount, balance_due_amount, 0.0)), 2) AS amt
                FROM read_parquet('{_esc(sl_glob)}', union_by_name=true)
                WHERE ein IN ({ein_ph})
                GROUP BY 1, 2, 3, 4, 5, 6
                ORDER BY 2 DESC, 7 DESC
                LIMIT 20
                """,
                c3_eins,
            ).fetchall():
                cross_sl.append(
                    {
                        "ein": r[0],
                        "tax_year": int(r[1]) if r[1] else None,
                        "part": r[2],
                        "interested_person": r[3],
                        "relationship": r[4],
                        "description": r[5],
                        "amount_usd": float(r[6] or 0.0),
                    }
                )

            for r in conn.execute(
                f"""
                SELECT ein, schedule_r_part, related_ein, related_org_name, entity_or_tx_type,
                       COUNT(DISTINCT tax_year) AS yrs, ROUND(SUM(COALESCE(amount_or_income_usd, 0.0)), 2) AS tot_usd
                FROM read_parquet('{_esc(sr_glob)}', union_by_name=true)
                WHERE ein IN ({ein_ph})
                GROUP BY 1, 2, 3, 4, 5
                ORDER BY 7 DESC, 6 DESC
                LIMIT 20
                """,
                c3_eins,
            ).fetchall():
                sched_r_summary.append(
                    {
                        "ein": r[0],
                        "part": r[1],
                        "related_ein": r[2],
                        "related_org_name": r[3],
                        "tx_type": r[4],
                        "years_reported": int(r[5]),
                        "total_amount_usd": float(r[6] or 0.0),
                    }
                )

            # Tab 4: Shared executives & combined weekly hours across the co-located 501(c)(3)s
            for r in conn.execute(
                f"""
                WITH p7 AS (
                    SELECT
                        ein,
                        tax_year,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(UPPER(COALESCE(person_name, '')), '[^A-Z0-9 ]', ' ', 'g')), '\\s+', ' ', 'g') AS pnorm,
                        ANY_VALUE(person_name) AS pname,
                        ANY_VALUE(title) AS title,
                        MAX(COALESCE(avg_hours_per_week, 0.0)) AS hrs_this_org,
                        MAX(COALESCE(avg_hours_related, 0.0)) AS hrs_rltd_org,
                        MAX(COALESCE(reportable_comp_org, 0.0)) AS comp_org,
                        MAX(COALESCE(reportable_comp_related, 0.0)) AS comp_rltd,
                        MAX(COALESCE(other_comp, 0.0)) AS other_comp
                    FROM read_parquet('{_esc(p7_glob)}', union_by_name=true)
                    WHERE ein IN ({ein_ph}) AND tax_year >= 2021
                    GROUP BY 1, 2, 3
                )
                SELECT
                    pnorm,
                    ANY_VALUE(pname) AS person_name,
                    tax_year,
                    COUNT(DISTINCT ein) AS co_located_eins_filing,
                    STRING_AGG(DISTINCT ein || ':' || COALESCE(title, ''), ' ; ') AS roles,
                    ROUND(SUM(hrs_this_org), 1) AS sum_hrs_this_org,
                    ROUND(MAX(hrs_rltd_org), 1) AS max_hrs_rltd_reported,
                    ROUND(SUM(comp_org), 2) AS sum_comp_org_usd,
                    ROUND(MAX(comp_rltd), 2) AS max_comp_rltd_usd,
                    ROUND(MAX(other_comp), 2) AS max_other_comp_usd
                FROM p7
                GROUP BY 1, 3
                HAVING COUNT(DISTINCT ein) >= 2 OR MAX(comp_rltd) > 100000 OR SUM(hrs_this_org) + MAX(hrs_rltd_org) >= 50
                ORDER BY 3 DESC, 9 DESC, 8 DESC
                LIMIT 20
                """,
                c3_eins,
            ).fetchall():
                shared_officers.append(
                    {
                        "person_name": r[1],
                        "tax_year": int(r[2]),
                        "co_located_eins_filing": int(r[3]),
                        "roles": r[4],
                        "sum_hrs_this_org": float(r[5] or 0.0),
                        "max_hrs_rltd_reported": float(r[6] or 0.0),
                        "sum_comp_org_usd": float(r[7] or 0.0),
                        "max_comp_rltd_usd": float(r[8] or 0.0),
                        "max_other_comp_usd": float(r[9] or 0.0),
                    }
                )

            # Tab 5: Multi-year 990 overhead & Line 11g curve for co-located 501(c)(3)s (single-filing consistent!)
            for r in conn.execute(
                f"""
                SELECT
                    ein,
                    tax_year,
                    ROUND(COALESCE(total_revenue, 0.0), 2) AS rev,
                    ROUND(COALESCE(govt_grants_part_viii_1e, 0.0), 2) AS govt_1e,
                    ROUND(COALESCE(total_expenses_part_ix, 0.0), 2) AS exp,
                    ROUND(COALESCE(mgmt_general_expenses, 0.0), 2) AS mgmt,
                    ROUND(COALESCE(other_fees_part_ix_11g, 0.0), 2) AS f11g,
                    ROUND(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0)), 2) AS sched_f
                FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
                WHERE ein IN ({ein_ph}) AND tax_year >= 2016
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY ein, tax_year, COALESCE(CAST(tax_period_end AS VARCHAR), '')
                    ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC, COALESCE(object_id, '') DESC
                ) = 1
                ORDER BY ein, tax_year DESC, tax_period_end DESC NULLS LAST
                """,
                c3_eins,
            ).fetchall():
                exp = float(r[4] or 0.0)
                financial_curves.append(
                    {
                        "ein": r[0],
                        "tax_year": int(r[1]),
                        "total_revenue": float(r[2] or 0.0),
                        "govt_grants_1e": float(r[3] or 0.0),
                        "total_expenses": exp,
                        "mgmt_general_usd": float(r[5] or 0.0),
                        "mgmt_pct": round(100.0 * float(r[5] or 0.0) / exp, 2) if exp > 0 else 0.0,
                        "line_11g_usd": float(r[6] or 0.0),
                        "line_11g_pct": round(100.0 * float(r[6] or 0.0) / exp, 2) if exp > 0 else 0.0,
                        "sched_f_usd": float(r[7] or 0.0),
                    }
                )

            if fac_p.exists():
                for r in conn.execute(
                    f"""
                    SELECT auditee_ein, audit_year, COUNT(*) AS awards,
                           ROUND(SUM(COALESCE(award_amount, 0.0)), 2) AS sefa_usd,
                           SUM(CASE WHEN TRY_CAST(findings_count_raw AS INTEGER) > 0 THEN TRY_CAST(findings_count_raw AS INTEGER) ELSE 0 END) AS findings
                    FROM read_parquet('{_esc(fac_p)}')
                    WHERE auditee_ein IN ({ein_ph}) AND audit_year >= 2018
                    GROUP BY 1, 2
                    ORDER BY 1, 2 DESC
                    """,
                    c3_eins,
                ).fetchall():
                    fac_summary.append(
                        {
                            "ein": r[0],
                            "audit_year": int(r[1]),
                            "sefa_award_rows": int(r[2]),
                            "sefa_expended_usd": float(r[3] or 0.0),
                            "findings": int(r[4] or 0),
                        }
                    )

        # DOL Form 5500 for co-located FOR_PROFIT twin (John Snow Inc 04-2578580)
        dol_history: list[dict[str, Any]] = []
        if dol_p.exists() and dol_eins:
            dol_ph = ", ".join(["?"] * len(dol_eins))
            for r in conn.execute(
                f"""
                SELECT spons_dfe_ein, sponsor_name_norm, plan_year, us_active_headcount_proxy,
                       pension_tot_assets_eoy_usd, has_esop_plan, schedule_c_direct_fees_usd,
                       has_party_in_interest_violation, has_defaulted_loan
                FROM read_parquet('{_esc(dol_p)}')
                WHERE spons_dfe_ein IN ({dol_ph})
                ORDER BY spons_dfe_ein, plan_year DESC
                """,
                dol_eins,
            ).fetchall():
                dol_history.append(
                    {
                        "spons_dfe_ein": r[0],
                        "sponsor_name_norm": r[1],
                        "plan_year": int(r[2]),
                        "us_active_headcount_proxy": int(r[3]) if r[3] is not None else None,
                        "tot_plan_assets_eoy_usd": float(r[4] or 0.0),
                        "has_esop_plan": bool(r[5]),
                        "sched_c_fees_usd": float(r[6] or 0.0),
                        "party_in_interest_flag": bool(r[7]),
                        "defaulted_loan_flag": bool(r[8]),
                    }
                )

        idv_rows = conn.execute(
            f"""
            SELECT root_idv_unique_key, recipient_name_norm, recipient_uei,
                   ROUND(CAST(idv_ceiling_value AS DOUBLE), 2) AS ceil_usd,
                   ROUND(CAST(children_net_obligated AS DOUBLE), 2) AS child_usd,
                   shared_matoc_pool_id
            FROM read_parquet('{_esc(idv_p)}')
            WHERE UPPER(TRIM(recipient_uei)) IN ({uei_ph})
            ORDER BY 5 DESC NULLS LAST
            LIMIT 10
            """,
            ueis,
        ).fetchall()

    binder = {
        "engagement_type": "JOINT_TWIN_SHELL_PHYSICAL_HQ_AUDIT",
        "phy_addr_norm": phy_addr_norm,
        "total_cluster_usaspending_nominal_usd": total_cluster_nom,
        "total_cluster_usaspending_const_2026_usd": total_cluster_2026,
        "tab1_co_located_hq_members": [
            {
                "uei": m[0],
                "canonical_entity_id": m[1],
                "crosswalk_name": m[2],
                "entity_class": m[3],
                "ein": m[4],
                "cage": m[5],
                "sam_legal_name": m[6],
                "primary_naics": m[7],
                "business_types": m[8],
            }
            for m in members
        ],
        "tab2_tax_boundary_award_routing": [
            {
                "uei": r[0],
                "award_kind": r[1],
                "agency": r[2],
                "award_count": int(r[3]),
                "fy_span": [int(r[4]), int(r[5])],
                "oblig_nominal_usd": float(r[6] or 0.0),
                "oblig_const_2026_usd": float(r[7] or 0.0),
            }
            for r in routing_rows
        ],
        "tab2b_top_idv_families": [
            {
                "root_idv": r[0],
                "recipient": r[1],
                "uei": r[2],
                "ceiling_usd": float(r[3] or 0.0),
                "child_obligations_usd": float(r[4] or 0.0),
                "shared_matoc_pool_id": r[5],
            }
            for r in idv_rows
        ],
        "tab3_cross_boundary_flows": {
            "same_roof_fsrs_subawards": [
                {
                    "prime_uei": r[0],
                    "subawardee_uei": r[1],
                    "txns": int(r[2]),
                    "fy_span": [int(r[3]), int(r[4])],
                    "nominal_usd": float(r[5] or 0.0),
                    "const_2026_usd": float(r[6] or 0.0),
                }
                for r in same_roof_fsrs
            ],
            "part7b_payments_to_co_located_twin": cross_p7b,
            "schedule_l_related_party_disclosures": cross_sl,
            "schedule_r_affiliate_disclosures": sched_r_summary,
        },
        "tab4_shared_executives_and_erisa": {
            "shared_part7_executives": shared_officers,
            "ffata_forprofit_officers": [{"uei": r[0], "officers_csv": r[1]} for r in ffata_rows],
            "dol_form5500_erisa_history": dol_history,
        },
        "tab5_nonprofit_990_and_fac_audits": {
            "form990_curves_2016_plus": financial_curves,
            "fac_single_audits_2018_plus": fac_summary,
        },
        "audit_questions_for_3_labs": [
            f"1. Tax-Boundary Award Routing ({phy_addr_norm}): Does the cluster systematically route FAR contracts (CONT_AWD) into for-profit co-tenants while routing cooperative agreements/grants (ASST_NON) into 501(c)(3) co-tenants, and how do Part VII-B payments and Schedule L transactions reconcile across Schedule R?",
            f"2. Same-Roof Pass-Through Inflation ({phy_addr_norm}): Verify whether any FSRS sub-awards between co-located UEIs at this exact street address are properly disclosed as Schedule R affiliates or represent unrelated consortium partners, and assess the impact on field pass-through ratios.",
            "3. Shared Executive Compensation, ERISA Plan Continuity & Combined LOE: Do executives paid across multiple co-located entities report plausible combined weekly hours and consistent related-org compensation under Form 990 Part VII / IRC § 4958, and do DOL Form 5500 filings show clean plan-transfer or final-filing trails?",
            "4. Harmless Accounting Checklist: Explicitly evaluate NICRA / 2 CFR § 200.414 shared-service cost allocation, FASB ASU 2016-14, Schedule R transparency, and standard nonprofit/consortium co-location structures before reaching DISCREPANCY_CONFIRMED vs BENIGN_ACCOUNTING vs INSUFFICIENT_EVIDENCE.",
        ],
    }
    return binder


def run_farnsworth_twin_shell_3lab_engagement(
    *,
    timeout_sec: int = 240,
    run_eqcr_if_split: bool = True,
) -> dict[str, Any]:
    """Run full blind 3-lab Big 4 audit + auto-EQCR Round 2 on 44 Farnsworth St ($6.14B)."""
    t0 = time.monotonic()
    binder = build_twin_shell_workpaper_binder(FARNSWORTH_ADDR, extra_dol_eins=FARNSWORTH_DOL_EINS)
    b_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
    b_sha, b_path = save_content_addressed(b_bytes, ".json")

    sql_repro = (
        "-- Reproducible DuckDB verification for 44 FARNSWORTH ST ($6.14B) Twin-Shell HQ\n"
        "SELECT uei, entity_class, crosswalk_ein, legal_name, cage\n"
        "FROM read_parquet('data/parquet/sam_public_v2/sam_crosswalk_entities.parquet')\n"
        "WHERE phy_addr_norm = '44 FARNSWORTH ST|BOSTON|MA|02210';\n"
    )
    s_sha, s_path = save_content_addressed(sql_repro.encode("utf-8"), ".sql")

    packet_id = str(uuid.uuid4())
    exposure_usd = float(binder["total_cluster_usaspending_const_2026_usd"])
    manifest = compile_suspect_packet(
        detector_id="d10_co_located_hybrids_and_vendor_self_dealing",
        ledger_slice={
            "phy_addr_norm": FARNSWORTH_ADDR,
            "co_located_members": binder["tab1_co_located_hq_members"],
            "total_cluster_usaspending_nominal_usd": binder["total_cluster_usaspending_nominal_usd"],
            "total_cluster_usaspending_const_2026_usd": exposure_usd,
            "same_roof_fsrs_subawards_count": len(binder["tab3_cross_boundary_flows"]["same_roof_fsrs_subawards"]),
            "part7b_cross_boundary_rows": len(binder["tab3_cross_boundary_flows"]["part7b_payments_to_co_located_twin"]),
            "schedule_l_rows": len(binder["tab3_cross_boundary_flows"]["schedule_l_related_party_disclosures"]),
            "shared_executives_rows": len(binder["tab4_shared_executives_and_erisa"]["shared_part7_executives"]),
        },
        artifact_specs=[
            (b_path, "application/json", "twin_shell_big4_workpaper_binder"),
            (s_path, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=Decimal(str(round(exposure_usd, 2))),
        award_identifier=f"D10A_HYBRID:{FARNSWORTH_ADDR}",
        packet_id=packet_id,
        base_dir=REPO_ROOT,
    )

    eng_dir = ENGAGEMENTS_DIR / f"twin_shell_44_farnsworth_{packet_id[:8]}"
    eng_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = eng_dir / "binder_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (eng_dir / "binder_data.json").write_text(json.dumps(binder, indent=2, default=str) + "\n", encoding="utf-8")

    # Round 1: Strictly blind 3-lab non-Claude council
    lab_specs: list[ACPLabSpec] = default_three_lab_specs()
    r1_verdicts: list[VerdictJSON] = []
    r1_errors: dict[str, str] = {}

    def _run_lab(spec: ACPLabSpec) -> tuple[str, VerdictJSON | None, str | None]:
        try:
            v, _meta = run_blind_packet_review(
                spec=spec,
                packet_path=manifest_path,
                timeout_seconds=float(timeout_sec),
            )
            return spec.lab_channel, v, None
        except Exception as exc:
            return spec.lab_channel, None, str(exc)[:300]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for ch, v, err in pool.map(_run_lab, lab_specs):
            if v is not None:
                r1_verdicts.append(v)
            elif err:
                r1_errors[ch] = err

    (eng_dir / "r1_verdicts.json").write_text(
        json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n",
        encoding="utf-8",
    )

    route_r1 = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None

    # Auto-EQCR Round 2 if split (1/3 or 2/3)
    final_verdicts = list(r1_verdicts)
    r2_verdicts: list[VerdictJSON] = []
    route_final = route_r1
    if run_eqcr_if_split and route_r1 and route_r1.status == "CROSS_EXAM":
        confirming = [v for v in r1_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
        dissenting = [v for v in r1_verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
        spec_by_ch = {s.lab_channel: s for s in lab_specs}
        updated: dict[LabChannel, VerdictJSON] = {v.lab_channel: v for v in r1_verdicts}
        cross_exam_payload = {
            "packet_id": packet_id,
            "round1_confirming_verdicts": [
                {
                    "lab_channel": cv.lab_channel,
                    "verdict_label": cv.verdict_label,
                    "entity_identity_confidence": cv.entity_identity_confidence,
                    "recomputed_inflow_usd": str(cv.recomputed_inflow_usd),
                    "recomputed_outflow_usd": str(cv.recomputed_outflow_usd),
                    "recomputed_delta_usd": str(cv.recomputed_delta_usd),
                    "citations": [c.model_dump() for c in cv.citations],
                    "summary_note": cv.summary_note,
                }
                for cv in confirming
            ],
        }
        for dv in dissenting:
            sp = spec_by_ch.get(dv.lab_channel)
            if not sp:
                continue
            try:
                rv, _meta2 = run_eqcr_cross_exam_round2(
                    spec=sp,
                    packet_path=manifest_path,
                    cross_exam_payload={
                        **cross_exam_payload,
                        "your_round1_verdict": dv.verdict_label,
                        "your_round1_summary": dv.summary_note,
                    },
                    timeout_seconds=float(timeout_sec),
                )
                r2_verdicts.append(rv)
                updated[dv.lab_channel] = rv
            except Exception as exc:
                r1_errors[f"{dv.lab_channel}_r2"] = str(exc)[:300]
        (eng_dir / "r2_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n",
            encoding="utf-8",
        )
        final_verdicts = list(updated.values())
        if len(final_verdicts) == 3:
            route_final = route_three_lab_verdicts(final_verdicts)

    # Persist packet & verdicts to PostgreSQL
    return _persist_and_render_twin_shell(
        packet_id=packet_id,
        binder=binder,
        manifest=manifest,
        b_sha=b_sha,
        s_sha=s_sha,
        exposure_usd=exposure_usd,
        r1_verdicts=r1_verdicts,
        r2_verdicts=r2_verdicts,
        route_r1=route_r1,
        route_final=route_final,
        final_verdicts=final_verdicts,
        elapsed_sec=round(time.monotonic() - t0, 1),
        errors=r1_errors,
    )


def _persist_and_render_twin_shell(
    *,
    packet_id: str,
    binder: dict[str, Any],
    manifest: Any,
    b_sha: str,
    s_sha: str,
    exposure_usd: float,
    r1_verdicts: list[VerdictJSON],
    r2_verdicts: list[VerdictJSON],
    route_r1: Any,
    route_final: Any,
    final_verdicts: list[VerdictJSON],
    elapsed_sec: float,
    errors: dict[str, str],
) -> dict[str, Any]:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO suspect_packets (
                    packet_id, detector_id, award_identifier, constant_dollars,
                    manifest_json, artifact_sha256s, status
                ) VALUES (%s::uuid, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (packet_id) DO UPDATE SET status = EXCLUDED.status, updated_at = now()
                """,
                (
                    packet_id,
                    "d10_co_located_hybrids_and_vendor_self_dealing",
                    f"D10A_HYBRID:{FARNSWORTH_ADDR}",
                    Decimal(str(round(exposure_usd, 2))),
                    manifest.model_dump_json() if hasattr(manifest, "model_dump_json") else json.dumps(manifest),
                    [b_sha, s_sha],
                    route_final.status if route_final else "INCOMPLETE",
                ),
            )
            for rnd, vlist in ((1, r1_verdicts), (2, r2_verdicts)):
                for v in vlist:
                    recomputed_math = {
                        "recomputed_inflow_usd": str(v.recomputed_inflow_usd),
                        "recomputed_outflow_usd": str(v.recomputed_outflow_usd),
                        "recomputed_delta_usd": str(v.recomputed_delta_usd),
                        "entity_identity_confidence": float(v.entity_identity_confidence),
                        "summary_note": v.summary_note,
                    }
                    cur.execute(
                        """
                        INSERT INTO model_verdicts (
                            verdict_id, packet_id, lab_channel, round_number, verdict_label,
                            recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                        ) VALUES (%s::uuid, %s::uuid, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                        """,
                        (
                            str(uuid.uuid4()),
                            packet_id,
                            v.lab_channel,
                            rnd,
                            v.verdict_label,
                            json.dumps(recomputed_math),
                            json.dumps([c.model_dump() for c in v.citations]),
                            v.harmless_checklist.model_dump_json(),
                        ),
                    )

    # Render GAGAS 5-Cs dossier markdown
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    dossier_path = DOSSIERS_DIR / f"twin_shell_44_farnsworth_{packet_id[:8]}.md"
    lines = [
        "# Joint Twin-Shell Forensic Audit Memo: 44 Farnsworth St, Boston, MA (`$6.14B` Hybrid HQ)",
        "",
        f"- **Packet ID:** `{packet_id}`",
        f"- **Physical HQ Address:** `{FARNSWORTH_ADDR}`",
        "- **Co-Located Entities:** `John Snow, Incorporated` (`FOR_PROFIT`, UEI `UJEKQ1HZQCW5`, DOL EIN `04-2578580`) + `JSI Research & Training Institute, Inc.` (`US_501C3`, EIN `04-2679824`, UEI `LKTNULLR6FL6`) + `World Education, Inc.` (`US_501C3`, EIN `13-1804349`, UEI `FHJYG4BAAZ36`)",
        f"- **Total Cluster Federal Obligations:** `${binder['total_cluster_usaspending_nominal_usd']:,.2f}` nominal / `${exposure_usd:,.2f}` constant 2026 USD",
        f"- **Workpaper Binder SHA-256:** `{b_sha}`",
        f"- **Round-1 Routing:** `{route_r1.status if route_r1 else 'INCOMPLETE'}` (`{len(route_r1.confirming_labs) if route_r1 else 0}/3` confirmed)",
        f"- **Final Routing:** `{route_final.status if route_final else 'INCOMPLETE'}` (`{len(route_final.confirming_labs) if route_final else 0}/3` confirmed)",
        "",
        "## 3-Lab Verdicts",
        "",
    ]
    for v in final_verdicts:
        lines.append(
            f"### `{v.lab_channel}` (Round `{v.round_number}`) — `{v.verdict_label}` (identity confidence `{v.entity_identity_confidence:.2f}`)"
        )
        lines.append("")
        lines.append(v.summary_note)
        lines.append("")
    dossier_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "packet_id": packet_id,
        "phy_addr_norm": FARNSWORTH_ADDR,
        "binder_sha256": b_sha,
        "dossier_path": str(dossier_path),
        "elapsed_sec": elapsed_sec,
        "round1_verdicts": {
            v.lab_channel: {"verdict": v.verdict_label, "confidence": v.entity_identity_confidence}
            for v in r1_verdicts
        },
        "round2_verdicts": {
            v.lab_channel: {"verdict": v.verdict_label, "confidence": v.entity_identity_confidence}
            for v in r2_verdicts
        },
        "final_status": route_final.status if route_final else "INCOMPLETE",
        "final_target_channel": route_final.target_channel if route_final else None,
        "final_confirmed_count": len(route_final.confirming_labs) if route_final else 0,
        "errors": errors,
    }


def persist_saved_engagement_dir(eng_dir: Path) -> dict[str, Any]:
    """Persist an already-completed Round-1/Round-2 engagement folder to Postgres and render its dossier."""
    manifest = json.loads((eng_dir / "binder_manifest.json").read_text(encoding="utf-8"))
    binder = json.loads((eng_dir / "binder_data.json").read_text(encoding="utf-8"))
    r1 = [VerdictJSON.model_validate(x) for x in json.loads((eng_dir / "r1_verdicts.json").read_text(encoding="utf-8"))]
    r2_p = eng_dir / "r2_verdicts.json"
    r2 = [VerdictJSON.model_validate(x) for x in json.loads(r2_p.read_text(encoding="utf-8"))] if r2_p.exists() else []
    updated: dict[LabChannel, VerdictJSON] = {v.lab_channel: v for v in r1}
    for v in r2:
        updated[v.lab_channel] = v
    final_v = list(updated.values())
    route_r1 = route_three_lab_verdicts(r1) if len(r1) == 3 else None
    route_final = route_three_lab_verdicts(final_v) if len(final_v) == 3 else route_r1
    arts = manifest.get("artifacts", [])
    b_sha = arts[0]["sha256"] if len(arts) > 0 else ""
    s_sha = arts[1]["sha256"] if len(arts) > 1 else ""
    return _persist_and_render_twin_shell(
        packet_id=str(manifest["packet_id"]),
        binder=binder,
        manifest=manifest,
        b_sha=b_sha,
        s_sha=s_sha,
        exposure_usd=float(binder["total_cluster_usaspending_const_2026_usd"]),
        r1_verdicts=r1,
        r2_verdicts=r2,
        route_r1=route_r1,
        route_final=route_final,
        final_verdicts=final_v,
        elapsed_sec=0.0,
        errors={},
    )


if __name__ == "__main__":
    print(json.dumps(run_farnsworth_twin_shell_3lab_engagement(), indent=2))
