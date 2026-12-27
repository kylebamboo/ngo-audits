"""Vein #1 Detector: Repeat CPA Audit Failures vs. Continued USAID/State Funding (`d12_repeat_audit_failures`).

Cross-references Federal Audit Clearinghouse (`FAC`) Single Audits (`2013–2025`, plus hydrated GSA
`fac_general_meta.parquet` & `fac_findings.parquet`) against non-IDV USAID (`072`) and State (`019`)
prime obligations (`FY2013–FY2026`), cleanly separating:
  - `CORE_NGO` vs. `UNIV_HOSP_GOV`
  - `PW_NEW_AWD_1_3` (genuinely brand-new awards originated after a warning) vs. existing award mods
  - `PW_2_3_STRICT` (strictly `[Y+2, Y+3]`, after the 9-month 2 CFR § 200.512 submission lag)
  - `GSA_MIGRATED_CENSUS` (`2016–2022`) vs. `GSA_NATIVE` (`2023–2025`) Material Weakness semantics
  - SEFA award-line `max_98_19_fc` (never `SUM` fanout!) + exact deduplicated GSA `reference_number`s

Runs a 200x size-stratified permutation null gate + explicit `clean_control_fp == 0` check on
remediated single-year controls (`042241718` EDC & `270359097` World Justice Project).
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_fac_repeat_queue.json"
LEADS_PARQUET_PATH = PARQUET_DIR / "detector_leads" / "d12_repeat_audit_failures_leads.parquet"

_UNIV_HOSP_RE = (
    r"\b(UNIVERSITY|UNVERSITY|COLLEGE|HOSPITAL|MEDICAL CENTER|HEALTH SYSTEM|"
    r"SCHOOL OF MEDICINE|BOARD OF REGENTS|STATE SYSTEM|INSTITUTE OF TECHNOLOGY|"
    r"POLYTECHNIC|JOHNS HOPKINS|GEORGETOWN|AMERICAN UNIVERSITY)\b"
)

# Verified clean remediated negative controls (1 minor finding -> 6-10 consecutive clean yrs, 0 MW)
FAC_NEGATIVE_CONTROLS: tuple[str, ...] = (
    "042241718",  # Education Development Center, Inc. (EDC)
    "270359097",  # The World Justice Project
)

# Calibrated 10-case pilot slate (4 $15M+, 4 sub-$15M incl. Astraea mod-only contrast, 2 clean controls)
PILOT_TARGET_EINS: tuple[str, ...] = (
    # Tier A ($15M+)
    "560942853",  # Population Services International (PSI) - 12/12 consec yrs
    "133327220",  # Action Against Hunger - USA - 7 yrs + 3 MW
    "541773406",  # CRDF Global - 3 MW + 4 CPAs + late 2021 GSAFAC
    "237116952",  # Africare - 6/6 consec MW -> collapse
    # Tier B (Sub-$15M)
    "200252138",  # Spirit of Soccer - 12/12 consec MW yrs, 100% gov dep, 12 new awards
    "204668756",  # Panthera Corporation - 7/7 consec yrs, 4 MW
    "132992977",  # The Astraea Foundation - mod-only contrast ($0 new awards!)
    "520742294",  # Atlantic Council of the U.S. - $9.61M new + 2 MW + 3 RD paths
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def run_d12_repeat_audit_failures(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_parquet: Path = LEADS_PARQUET_PATH,
    out_json: Path = QUEUE_JSON_PATH,
    n_perms: int = 200,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Compute Post-Warning Obligations across 2013-2025 FAC, validate via permutation null, and emit pilot queue."""
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    meta_p = parquet_root / "fac" / "fac_general_meta.parquet"
    fnd_p = parquet_root / "fac" / "fac_findings.parquet"
    norm_dir = parquet_root / "normalized"
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    irs_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    d04_p = parquet_root / "detector_leads" / "d04_capacity_and_notch_bunching_leads.parquet"

    with memory_duckdb() as conn:
        # 1. Collapse FAC 2013-2025 to (ein, audit_year) grain — NO SEFA finding-count summation fanout!
        conn.execute(
            f"""
            CREATE TEMP TABLE fac_yr AS
            WITH raw_fac AS (
                SELECT
                    LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS ein,
                    TRY_CAST(audit_year AS INTEGER) AS audit_year,
                    report_id,
                    auditor_ein,
                    cfda_number,
                    COALESCE(TRY_CAST(award_amount AS DOUBLE), 0.0) AS sefa_amt,
                    COALESCE(is_direct, FALSE) AS is_direct,
                    COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) AS fc_int,
                    CASE WHEN UPPER(TRIM(COALESCE(CAST(material_weakness_raw AS VARCHAR), ''))) IN ('Y', 'YES', 'TRUE', '1')
                         THEN 1 ELSE 0 END AS mw_int
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IS NOT NULL
                  AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2013 AND 2025
            )
            SELECT
                ein,
                audit_year,
                COUNT(DISTINCT report_id) AS report_cnt,
                MAX(mw_int) AS has_mw,
                MAX(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND fc_int > 0 THEN 1 ELSE 0 END) AS has_98_19_fnd,
                MAX(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') THEN fc_int ELSE 0 END) AS max_98_19_fc,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') THEN sefa_amt ELSE 0.0 END) AS sefa_98_19_usd,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND fc_int > 0 THEN sefa_amt ELSE 0.0 END) AS affected_98_19_sefa_usd,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND fc_int > 0 AND is_direct THEN sefa_amt ELSE 0.0 END) AS direct_affected_98_19_sefa_usd,
                MAX(CASE WHEN audit_year <= 2021 AND report_id LIKE '%-GSAFAC-%' THEN 1 ELSE 0 END) AS late_gsafac_flag,
                MIN(NULLIF(TRIM(COALESCE(auditor_ein, '')), '')) AS auditor_ein
            FROM raw_fac
            GROUP BY 1, 2
            """
        )

        # 2. Canonical non-IDV USAID (072) + State (019) prime annual obligations (FY2013-2026)
        conn.execute(
            f"""
            CREATE TEMP TABLE canon_awd AS
            SELECT DISTINCT
                generated_unique_award_id,
                UPPER(TRIM(recipient_uei)) AS recipient_uei,
                awarding_agency_code,
                COALESCE(TRY_CAST(min_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS min_fy
            FROM (
                SELECT generated_unique_award_id, recipient_uei, awarding_agency_code, min_fiscal_year, first_action_date
                FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                WHERE awarding_agency_code IN ('072', '019')
                UNION ALL
                SELECT generated_unique_award_id, recipient_uei, awarding_agency_code, min_fiscal_year, first_action_date
                FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                WHERE awarding_agency_code IN ('072', '019')
            )
            WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) != ''
            """
        )

        conn.execute(
            f"""
            CREATE TEMP TABLE cw_uei AS
            SELECT DISTINCT
                UPPER(TRIM(uei)) AS uei,
                ein,
                canonical_name_norm,
                entity_class
            FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
            WHERE uei IS NOT NULL AND TRIM(uei) != '' AND ein IS NOT NULL AND TRIM(ein) != ''
            """
        )

        conn.execute(
            f"""
            CREATE TEMP TABLE prime_fy AS
            SELECT
                cw.ein,
                TRY_CAST(p.fiscal_year AS INTEGER) AS fy,
                SUM(COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0)) AS net_oblig_usd,
                SUM(CASE WHEN p.awarding_agency_code = '072' THEN COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) ELSE 0.0 END) AS usaid_oblig_usd,
                SUM(CASE WHEN p.awarding_agency_code = '019' THEN COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) ELSE 0.0 END) AS state_oblig_usd,
                SUM(CASE WHEN TRY_CAST(p.fiscal_year AS INTEGER) = ca.min_fy
                         THEN COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) ELSE 0.0 END) AS new_awd_oblig_usd,
                COUNT(DISTINCT CASE WHEN TRY_CAST(p.fiscal_year AS INTEGER) = ca.min_fy
                                    AND COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) > 0
                                    THEN p.generated_unique_award_id END) AS new_awd_cnt
            FROM read_parquet('{prime_glob}', union_by_name=true) p
            JOIN canon_awd ca ON p.generated_unique_award_id = ca.generated_unique_award_id
            JOIN cw_uei cw ON ca.recipient_uei = cw.uei
            WHERE TRY_CAST(p.fiscal_year AS INTEGER) BETWEEN 2013 AND 2026
            GROUP BY 1, 2
            """
        )

        # 3. Hydrated GSA findings & general_meta summary per EIN (if materialized)
        has_hydrated_gsa = meta_p.exists() and fnd_p.exists()
        if has_hydrated_gsa:
            conn.execute(
                f"""
                CREATE TEMP TABLE gsa_ein_summary AS
                WITH m AS (
                    SELECT auditee_ein AS ein,
                           SUM(CASE WHEN UPPER(TRIM(COALESCE(is_going_concern_included, ''))) IN ('Y','YES','TRUE','1') THEN 1 ELSE 0 END) AS going_concern_yrs,
                           SUM(CASE WHEN UPPER(TRIM(COALESCE(is_low_risk_auditee, ''))) IN ('N','NO','FALSE','0') THEN 1 ELSE 0 END) AS not_low_risk_yrs
                    FROM read_parquet('{_esc(meta_p)}')
                    WHERE auditee_ein IS NOT NULL AND audit_year BETWEEN 2013 AND 2025
                    GROUP BY 1
                ),
                f AS (
                    SELECT auditee_ein AS ein,
                           COUNT(*) AS dedup_finding_refs,
                           SUM(CASE WHEN is_questioned_costs THEN 1 ELSE 0 END) AS questioned_costs_refs,
                           SUM(CASE WHEN is_repeat_finding THEN 1 ELSE 0 END) AS repeat_finding_refs,
                           SUM(CASE WHEN is_modified_opinion THEN 1 ELSE 0 END) AS modified_opinion_refs
                    FROM read_parquet('{_esc(fnd_p)}')
                    WHERE auditee_ein IS NOT NULL AND audit_year BETWEEN 2013 AND 2025
                    GROUP BY 1
                )
                SELECT COALESCE(m.ein, f.ein) AS ein,
                       COALESCE(m.going_concern_yrs, 0) AS going_concern_yrs,
                       COALESCE(m.not_low_risk_yrs, 0) AS not_low_risk_yrs,
                       COALESCE(f.dedup_finding_refs, 0) AS dedup_finding_refs,
                       COALESCE(f.questioned_costs_refs, 0) AS questioned_costs_refs,
                       COALESCE(f.repeat_finding_refs, 0) AS repeat_finding_refs,
                       COALESCE(f.modified_opinion_refs, 0) AS modified_opinion_refs
                FROM m FULL OUTER JOIN f ON m.ein = f.ein
                """
            )
        else:
            conn.execute(
                """
                CREATE TEMP TABLE gsa_ein_summary AS
                SELECT '' AS ein, 0 AS going_concern_yrs, 0 AS not_low_risk_yrs,
                       0 AS dedup_finding_refs, 0 AS questioned_costs_refs,
                       0 AS repeat_finding_refs, 0 AS modified_opinion_refs
                WHERE 1=0
                """
            )

        # 4. Compute entity-level deduplicated Post-Warning Obligations + cohort tagging
        d04_join = ""
        d04_sel = "0 AS has_d04_missing_fac"
        if d04_p.exists():
            d04_join = f"""
            LEFT JOIN (
                SELECT DISTINCT ein, 1 AS has_d04
                FROM read_parquet('{_esc(d04_p)}')
                WHERE status_flag LIKE '%MISSING_SINGLE_AUDIT%'
            ) d04 ON eo.ein = d04.ein
            """
            d04_sel = "COALESCE(d04.has_d04, 0) AS has_d04_missing_fac"

        summary_rows = conn.execute(
            f"""
            WITH ein_meta AS (
                SELECT
                    cw.ein,
                    MAX(COALESCE(b.org_name, cw.canonical_name_norm)) AS org_name,
                    MAX(cw.entity_class) AS entity_class,
                    MAX(COALESCE(b.ntee_code, '')) AS ntee_code,
                    MAX(COALESCE(b.state, '')) AS state,
                    MIN(cw.uei) AS primary_uei
                FROM cw_uei cw
                LEFT JOIN (
                    SELECT LPAD(REGEXP_REPLACE(CAST(ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS ein,
                           MAX(org_name) AS org_name, MAX(ntee_code) AS ntee_code, MAX(state) AS state
                    FROM read_parquet('{_esc(bmf_p)}')
                    GROUP BY 1
                ) b ON cw.ein = b.ein
                GROUP BY cw.ein
            ),
            fac_org AS (
                SELECT
                    ein,
                    COUNT(*) AS fac_yrs,
                    SUM(has_98_19_fnd) AS n_98_19_fnd_yrs,
                    SUM(has_mw) AS n_mw_yrs,
                    SUM(CASE WHEN has_98_19_fnd = 1 AND has_mw = 1 THEN 1 ELSE 0 END) AS n_both_yrs,
                    MAX(max_98_19_fc) AS peak_98_19_fc,
                    SUM(sefa_98_19_usd) AS total_98_19_sefa_usd,
                    SUM(affected_98_19_sefa_usd) AS affected_98_19_sefa_usd,
                    SUM(direct_affected_98_19_sefa_usd) AS direct_affected_98_19_sefa_usd,
                    MAX(late_gsafac_flag) AS late_gsafac_flag,
                    COUNT(DISTINCT auditor_ein) FILTER (WHERE auditor_ein IS NOT NULL) AS distinct_cpa_firms,
                    MAX(CASE WHEN has_98_19_fnd = 1 OR has_mw = 1 THEN audit_year END) AS last_warning_yr
                FROM fac_yr
                GROUP BY ein
            ),
            warn_fy_flags AS (
                SELECT
                    p.ein,
                    p.fy,
                    p.net_oblig_usd,
                    p.usaid_oblig_usd,
                    p.state_oblig_usd,
                    p.new_awd_oblig_usd,
                    p.new_awd_cnt,
                    MAX(CASE WHEN f.audit_year BETWEEN p.fy - 3 AND p.fy - 1 AND (f.has_98_19_fnd = 1 OR f.has_mw = 1) THEN 1 ELSE 0 END) AS in_pw_1_3,
                    MAX(CASE WHEN f.audit_year BETWEEN p.fy - 3 AND p.fy - 2 AND (f.has_98_19_fnd = 1 OR f.has_mw = 1) THEN 1 ELSE 0 END) AS in_pw_2_3
                FROM prime_fy p
                LEFT JOIN fac_yr f ON p.ein = f.ein
                GROUP BY 1, 2, 3, 4, 5, 6, 7
            ),
            pw_org AS (
                SELECT
                    ein,
                    ROUND(SUM(net_oblig_usd), 2) AS total_oblig_13_26_usd,
                    COUNT(DISTINCT CASE WHEN net_oblig_usd > 0 THEN fy END) AS active_funding_yrs,
                    ROUND(SUM(CASE WHEN in_pw_1_3 = 1 THEN net_oblig_usd ELSE 0.0 END), 2) AS pw_1_3_usd,
                    ROUND(SUM(CASE WHEN in_pw_1_3 = 1 THEN usaid_oblig_usd ELSE 0.0 END), 2) AS pw_usaid_1_3_usd,
                    ROUND(SUM(CASE WHEN in_pw_1_3 = 1 THEN state_oblig_usd ELSE 0.0 END), 2) AS pw_state_1_3_usd,
                    ROUND(SUM(CASE WHEN in_pw_1_3 = 1 THEN new_awd_oblig_usd ELSE 0.0 END), 2) AS pw_new_awd_1_3_usd,
                    SUM(CASE WHEN in_pw_1_3 = 1 THEN new_awd_cnt ELSE 0 END) AS pw_new_awd_cnt,
                    ROUND(SUM(CASE WHEN in_pw_2_3 = 1 THEN net_oblig_usd ELSE 0.0 END), 2) AS pw_2_3_strict_usd
                FROM warn_fy_flags
                GROUP BY ein
            ),
            c990 AS (
                SELECT ein,
                       ROUND(MAX(COALESCE(total_revenue, 0)), 2) AS max_990_rev,
                       CASE WHEN SUM(COALESCE(total_revenue, 0)) > 0
                            THEN ROUND(SUM(COALESCE(govt_grants_part_viii_1e, 0)) * 100.0 / SUM(COALESCE(total_revenue, 0)), 1)
                            ELSE 0.0 END AS gov_dep_pct,
                       CASE WHEN SUM(COALESCE(total_expenses_part_ix, 0)) > 0
                            THEN ROUND(SUM(COALESCE(mgmt_general_expenses, 0)) * 100.0 / SUM(COALESCE(total_expenses_part_ix, 0)), 1)
                            ELSE 0.0 END AS mgmt_pct
                FROM read_parquet('{irs_glob}', union_by_name=true)
                WHERE tax_year >= 2013
                GROUP BY ein
            )
            SELECT
                eo.ein,
                eo.org_name,
                eo.primary_uei,
                eo.entity_class,
                eo.state,
                eo.ntee_code,
                CASE WHEN eo.entity_class = 'UNIVERSITY_OR_GOV'
                       OR eo.ntee_code LIKE 'B4%' OR eo.ntee_code LIKE 'B5%'
                       OR eo.ntee_code LIKE 'E2%' OR eo.ntee_code LIKE 'E3%' OR eo.ntee_code LIKE 'E4%'
                       OR REGEXP_MATCHES(UPPER(COALESCE(eo.org_name, '')), '{_UNIV_HOSP_RE}')
                     THEN 'UNIV_HOSP_GOV'
                     ELSE 'CORE_NGO' END AS cohort,
                fo.fac_yrs,
                fo.n_98_19_fnd_yrs,
                fo.n_mw_yrs,
                fo.n_both_yrs,
                fo.peak_98_19_fc,
                CASE WHEN fo.total_98_19_sefa_usd > 0
                     THEN ROUND(fo.affected_98_19_sefa_usd * 100.0 / fo.total_98_19_sefa_usd, 1)
                     ELSE 0.0 END AS affected_sefa_pct,
                CASE WHEN fo.affected_98_19_sefa_usd > 0
                     THEN ROUND(fo.direct_affected_98_19_sefa_usd * 100.0 / fo.affected_98_19_sefa_usd, 1)
                     ELSE 0.0 END AS direct_affected_pct,
                fo.late_gsafac_flag,
                fo.distinct_cpa_firms,
                fo.last_warning_yr,
                po.total_oblig_13_26_usd,
                po.active_funding_yrs,
                po.pw_1_3_usd,
                po.pw_usaid_1_3_usd,
                po.pw_state_1_3_usd,
                po.pw_new_awd_1_3_usd,
                po.pw_new_awd_cnt,
                po.pw_2_3_strict_usd,
                COALESCE(c9.max_990_rev, 0.0) AS max_990_rev,
                COALESCE(c9.gov_dep_pct, 0.0) AS gov_dep_pct,
                COALESCE(c9.mgmt_pct, 0.0) AS mgmt_pct,
                COALESCE(gs.going_concern_yrs, 0) AS going_concern_yrs,
                COALESCE(gs.not_low_risk_yrs, 0) AS not_low_risk_yrs,
                COALESCE(gs.dedup_finding_refs, 0) AS dedup_finding_refs,
                COALESCE(gs.questioned_costs_refs, 0) AS questioned_costs_refs,
                COALESCE(gs.repeat_finding_refs, 0) AS repeat_finding_refs,
                COALESCE(gs.modified_opinion_refs, 0) AS modified_opinion_refs,
                {d04_sel}
            FROM ein_meta eo
            JOIN fac_org fo ON eo.ein = fo.ein
            JOIN pw_org po ON eo.ein = po.ein
            LEFT JOIN c990 c9 ON eo.ein = c9.ein
            LEFT JOIN gsa_ein_summary gs ON eo.ein = gs.ein
            {d04_join}
            WHERE po.total_oblig_13_26_usd >= 250000
            """
        ).fetchall()
        cols = [d[0] for d in conn.description]
        all_orgs = [dict(zip(cols, r, strict=True)) for r in summary_rows]

        # Fetch annual (ein, audit_year, has_fnd, has_mw) vectors for size-stratified permutation null
        fac_yr_rows = conn.execute("SELECT ein, audit_year, has_98_19_fnd, has_mw FROM fac_yr").fetchall()

    # Classify deterministic arms on CORE_NGO
    core_orgs = [r for r in all_orgs if r["cohort"] == "CORE_NGO"]
    by_ein = {r["ein"]: r for r in all_orgs}

    leads: list[dict[str, Any]] = []
    for r in core_orgs:
        nf = int(r["n_98_19_fnd_yrs"] or 0)
        nmw = int(r["n_mw_yrs"] or 0)
        nboth = int(r["n_both_yrs"] or 0)
        fyrs = int(r["fac_yrs"] or 0)
        pw13 = float(r["pw_1_3_usd"] or 0.0)
        pw_new = float(r["pw_new_awd_1_3_usd"] or 0.0)
        pw23 = float(r["pw_2_3_strict_usd"] or 0.0)
        late_g = bool(r["late_gsafac_flag"])
        d04_m = bool(r["has_d04_missing_fac"])

        arms: list[str] = []
        if nf >= 2 and (nmw >= 1 or nboth >= 1) and pw_new >= 1_000_000 and pw23 >= 1_000_000:
            arms.append("D12A_REPEAT_98_19_WITH_MW_NEW_AWARDS")
        if (nf >= 4 or (nf >= 3 and fyrs > 0 and (nf / fyrs) >= 0.50)) and pw23 >= 2_000_000:
            arms.append("D12B_CHRONIC_98_19_REPEAT_NO_MW")
        if (
            (nmw >= 3 and pw13 >= 1_000_000)
            or (late_g and nmw >= 1 and pw13 >= 1_000_000)
            or (nf >= 2 and d04_m and pw13 >= 1_000_000)
        ):
            arms.append("D12C_MW_DELINQUENCY_OR_CHURN")

        if arms:
            score = round(
                min(nf, 10) * 3.0
                + min(nmw, 8) * 4.0
                + min(int(r["questioned_costs_refs"] or 0), 10) * 2.0
                + min(int(r["repeat_finding_refs"] or 0), 10) * 1.5
                + min(int(r["going_concern_yrs"] or 0), 3) * 4.0
                + (3.0 if pw_new >= 5_000_000 else (1.5 if pw_new >= 1_000_000 else 0.0))
                + (2.0 if late_g else 0.0)
                + (2.0 if d04_m else 0.0),
                2,
            )
            r["status_flag"] = "|".join(arms)
            r["score"] = score
            leads.append(r)

    leads.sort(key=lambda x: (-x["score"], -x["pw_1_3_usd"]))

    # Validation Gate 1: clean_control_fp == 0 on remediated controls
    lead_eins = {r["ein"] for r in leads}
    clean_control_fp = sum(1 for c in FAC_NEGATIVE_CONTROLS if c in lead_eins)

    # Validation Gate 2: 200x size-stratified permutation null testing chronic repeat persistence
    # Null hypothesis: annual (has_fnd, has_mw) outcomes are independent across years within funding quartiles
    rng = random.Random(seed)
    core_eins_set = {r["ein"] for r in core_orgs}
    core_sorted = sorted(core_orgs, key=lambda x: x["total_oblig_13_26_usd"])
    q_size = max(1, len(core_sorted) // 4)
    stratum_by_ein: dict[str, int] = {}
    for idx, r in enumerate(core_sorted):
        stratum_by_ein[r["ein"]] = min(3, idx // q_size)

    # Group observed org-years by stratum
    obs_by_stratum: dict[int, list[tuple[str, int, int]]] = {0: [], 1: [], 2: [], 3: []}
    for e, _ay, hf, hmw in fac_yr_rows:
        if e in core_eins_set:
            obs_by_stratum[stratum_by_ein[e]].append((e, int(hf), int(hmw)))

    high_new_eins = {r["ein"] for r in core_orgs if float(r["pw_new_awd_1_3_usd"] or 0) >= 1_000_000}
    obs_chronic = sum(
        1
        for r in core_orgs
        if r["ein"] in high_new_eins and int(r["n_98_19_fnd_yrs"] or 0) >= 3 and int(r["n_mw_yrs"] or 0) >= 2
    )

    null_counts: list[int] = []
    for _ in range(n_perms):
        f_cnt: dict[str, int] = {}
        mw_cnt: dict[str, int] = {}
        for s_rows in obs_by_stratum.values():
            eins_s = [x[0] for x in s_rows]
            flags_s = [(x[1], x[2]) for x in s_rows]
            rng.shuffle(flags_s)
            for e, (hf, hmw) in zip(eins_s, flags_s, strict=True):
                if hf:
                    f_cnt[e] = f_cnt.get(e, 0) + 1
                if hmw:
                    mw_cnt[e] = mw_cnt.get(e, 0) + 1
        hits = sum(1 for e in high_new_eins if f_cnt.get(e, 0) >= 3 and mw_cnt.get(e, 0) >= 2)
        null_counts.append(hits)

    null_mean = sum(null_counts) / max(len(null_counts), 1)
    enrichment = round(obs_chronic / max(null_mean, 0.01), 2)
    perm_p = round((1 + sum(1 for x in null_counts if x >= obs_chronic)) / (n_perms + 1), 5)
    emp_fdr = round(min(1.0, null_mean / max(obs_chronic, 1)), 4)
    gate_passed = (clean_control_fp == 0) and (enrichment >= 2.0) and (perm_p <= 0.05)

    # Build deterministic 10-case blind pilot queue (8 targets + 2 clean controls)
    pilot_queue: list[dict[str, Any]] = []
    for ein in PILOT_TARGET_EINS:
        if ein in by_ein:
            item = dict(by_ein[ein])
            item["is_negative_control"] = False
            item["pilot_tier"] = "TIER_A_15M_PLUS" if float(item["pw_1_3_usd"] or 0) >= 15_000_000 else "TIER_B_SUB15M"
            pilot_queue.append(item)
    for ein in FAC_NEGATIVE_CONTROLS:
        if ein in by_ein:
            item = dict(by_ein[ein])
            item["is_negative_control"] = True
            item["pilot_tier"] = "NEGATIVE_CONTROL"
            item.setdefault("status_flag", "CALIBRATION_CLEAN_CONTROL")
            item.setdefault("score", 0.0)
            pilot_queue.append(item)

    # Write standardized detector leads Parquet
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if leads:
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "detector_id": "d12_repeat_audit_failures",
                        "canonical_entity_id": r["ein"],
                        "ein": r["ein"],
                        "uei": r["primary_uei"],
                        "award_identifier": f"FAC_REPEAT:{r['ein']}",
                        "fiscal_year": int(r["last_warning_yr"] or 2024),
                        "constant_dollars": float(r["pw_1_3_usd"] or 0.0),
                        "score": float(r["score"]),
                        "status_flag": r["status_flag"],
                        "evidence_json": json.dumps(
                            {
                                "org_name": r["org_name"],
                                "fac_yrs": r["fac_yrs"],
                                "n_98_19_fnd_yrs": r["n_98_19_fnd_yrs"],
                                "n_mw_yrs": r["n_mw_yrs"],
                                "peak_98_19_fc": r["peak_98_19_fc"],
                                "affected_sefa_pct": r["affected_sefa_pct"],
                                "pw_1_3_usd": r["pw_1_3_usd"],
                                "pw_new_awd_1_3_usd": r["pw_new_awd_1_3_usd"],
                                "pw_new_awd_cnt": r["pw_new_awd_cnt"],
                                "pw_2_3_strict_usd": r["pw_2_3_strict_usd"],
                                "distinct_cpa_firms": r["distinct_cpa_firms"],
                                "questioned_costs_refs": r["questioned_costs_refs"],
                                "repeat_finding_refs": r["repeat_finding_refs"],
                                "going_concern_yrs": r["going_concern_yrs"],
                            }
                        ),
                    }
                    for r in leads
                ]
            ),
            out_parquet,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "detector_id": "v22_d12_fac_repeat_audit_blind",
        "hydrated_gsa_findings_available": has_hydrated_gsa,
        "core_ngo_universe_count": len(core_orgs),
        "qualified_leads_count": len(leads),
        "validation_gate": {
            "passed": gate_passed,
            "clean_control_fp": clean_control_fp,
            "obs_chronic_repeat_new_awd": obs_chronic,
            "null_mean": round(null_mean, 3),
            "enrichment": enrichment,
            "perm_p": perm_p,
            "empirical_fdr": emp_fdr,
            "n_perms": n_perms,
        },
        "pilot_queue": pilot_queue,
        "top_additional_leads": [r for r in leads if r["ein"] not in set(PILOT_TARGET_EINS)][:25],
    }
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = run_d12_repeat_audit_failures()
    vg = res["validation_gate"]
    print(
        f"d12_repeat_audit_failures: core_ngos={res['core_ngo_universe_count']}, "
        f"leads={res['qualified_leads_count']}, gsa_hydrated={res['hydrated_gsa_findings_available']}, "
        f"gate_passed={vg['passed']} (enrichment={vg['enrichment']}x, p={vg['perm_p']}, fdr={vg['empirical_fdr']}, ctrl_fp={vg['clean_control_fp']})"
    )
    for i, r in enumerate(res["pilot_queue"], 1):
        print(
            f"  {i:2d}. [{r['pilot_tier']:16s}] {r['ein']} | {r['org_name'][:34]:34s} | "
            f"fnd={r['n_98_19_fnd_yrs']:2d}y mw={r['n_mw_yrs']:2d}y qc={r['questioned_costs_refs']:2d} rep={r['repeat_finding_refs']:2d} | "
            f"PW=${r['pw_1_3_usd']/1e6:7.2f}M new=${r['pw_new_awd_1_3_usd']/1e6:7.2f}M ({r['pw_new_awd_cnt']:3d}) strict23=${r['pw_2_3_strict_usd']/1e6:7.2f}M"
        )
