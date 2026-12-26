"""Deterministic cross-ledger unmasking of USAspending redacted recipient buckets.

Recovers real recipient identities behind 'MISCELLANEOUS FOREIGN AWARDEES' and
'DOMESTIC AWARDEES UNDISCLOSED' using strictly verifiable, guardrailed public-record
joins already inside the local Parquet lake plus optional Browser-Use / live-API leads:

  HIGH-CONFIDENCE DETERMINISTIC TIERS:
    T1  (SAME_AWARD_UNMASKED_MOD):
        Another modification on the exact same `generated_unique_award_id` in
        `usaspending_prime` carries a valid, non-redacted recipient name.
    T2  (FOREIGN_ASSISTANCE_EXACT_CODE):
        Exact normalized award-code match (or `^AID`-stripped match) against
        `foreign_assistance_1946_2026.parquet` (`implementing_partner_name`).
    T2b (IATI_PARTICIPATING_ORG_EXACT):
        Exact `norm_award_code` match in `iati_activities` + `iati_participating_orgs`
        (`role_code='4'`, single unambiguous implementing organization).
    T2c (IATI_REVERSE_PROVIDER_ACT_ID):
        Non-U.S. IATI publisher (UN/multilateral) explicitly citing `US-GOV-*-<award_code>`
        in `iati_transactions.provider_activity_id`.
    T3  (PARENT_IDV_UNAMBIGUOUS):
        Unambiguous single-vendor parent IDV (`COUNT(DISTINCT recipient_name_norm) = 1`)
        in `awards_idv_parents.parquet`.
    T3b (FA_IATI_PARENT_IDV_UNAMBIGUOUS):
        Unambiguous single-vendor parent IDV (`norm_parent_piid`) resolved via
        `foreign_assistance` or `iati_participating_orgs` (guarded by `<=1` known
        USAspending vendor on that parent IDV).
    T3c (SIBLING_ORDER_PARENT_IDV_UNAMBIGUOUS):
        Unambiguous single-vendor parent IDV propagated strictly from named USAspending
        sibling task orders or T1/T2/T3/T4 resolved siblings (never from description guesses).
    T4  (FSRS_SUBAWARD_PRIME):
        Exact match on `prime_award_unique_key` in `unified_subawards.parquet`
        with an unredacted `prime_or_passthrough_name`.
    T4b (FAC_PASSTHROUGH_EXACT_CODE):
        Federal Single Audit (`fac_foreign_assistance_1998_2026.parquet`) subrecipient
        filings disclosing the exact redacted prime award code in `passthrough_id`
        alongside the unredacted prime name in `passthrough_name` (unanimous or >=60% consensus).
    T6  (STATE_IO_ASSESSED_CONTRIBUTION):
        State Dept. Bureau of International Organization Affairs (`SBOIOA*`) UN/IO
        assessed peacekeeping & regular-budget contributions mapped by mission/country.

  MEDIUM-HIGH CONFIDENCE CORROBORATED TIERS:
    T5  (ALL_MOD_DESCRIPTION_EXPLICIT):
        Unambiguous institutional or prime-contractor name explicitly written across
        historical modifications' `award_description` in `usaspending_prime` (fixes
        closeout-mod overwrite).
    T7  (USASPENDING_API_EXPLICIT / PUBLIC_PORTAL_EXPLORER):
        Live USAspending v2 Award Detail API / zero-LLM Browser-Use Cloud CDP findings
        persisted in `redacted_award_browser_leads.parquet`.
    T8a (OCHA_FTS_TXN_1TO1):
        Strict bidirectional 1:1 UN OCHA FTS flow match (<=0.2% amount, |Δdate|<=7d,
        instrument-type compatible, parked & daily-sum aware, 0 competing USAID awards).
    T8b (FA_EXACT_DOLLAR_1TO1):
        Strict bidirectional 1:1 ForeignAssistance.gov `(agency, iso3, fy, obligation within $5)`
        match excluding `'redacted id'` placeholders and conflicting award codes, requiring
        non-round `$1k` amounts or >=2 matching fiscal years.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet

REDACTED_NAMES = ("MISCELLANEOUS FOREIGN AWARDEES", "DOMESTIC AWARDEES UNDISCLOSED")

_BAD_NAME_SQL = """
    ({col} IS NOT NULL AND TRIM({col}) <> ''
     AND UPPER(TRIM({col})) NOT IN (
         'MISCELLANEOUS FOREIGN AWARDEES',
         'DOMESTIC AWARDEES UNDISCLOSED',
         'FOREIGN AWARDEES UNDISCLOSED',
         'REDACTED DUE TO PII',
         'MULTIPLE RECIPIENTS',
         'MULTIPLE FOREIGN RECIPIENTS',
         'UNKNOWN',
         'NOT APPLICABLE',
         'N/A',
         'NONE',
         'NAN',
         'NULL',
         'VARIOUS',
         'VARIOUS RECIPIENTS',
         'USAID',
         'U.S. AGENCY FOR INTERNATIONAL DEVELOPMENT',
         'US AGENCY FOR INTERNATIONAL DEVELOPMENT',
         'U.S. DEPARTMENT OF STATE',
         'US DEPARTMENT OF STATE',
         'UNITED STATES DEPARTMENT OF STATE',
         'DEPARTMENT OF STATE',
         'UNITED NATIONS - OTHER'
     )
     AND UPPER({col}) NOT LIKE '%MISCELLANEOUS%'
     AND UPPER({col}) NOT LIKE '%UNDISCLOSED%'
     AND UPPER({col}) NOT LIKE '%REDACTED%'
     AND UPPER({col}) NOT LIKE '%UNKNOWN%'
     AND UPPER({col}) NOT LIKE '%ENTERPRISE FUNDS%'
     AND UPPER({col}) NOT LIKE '%NOT APPLICABLE%'
     AND UPPER({col}) NOT LIKE 'U.S. GOVERNMENT%'
     AND UPPER({col}) NOT LIKE 'US GOVERNMENT%'
     AND UPPER({col}) NOT LIKE 'ENTERPRISE - %'
     AND UPPER({col}) NOT LIKE 'NGO - %'
     AND UPPER({col}) NOT LIKE 'MULTILATERAL - %'
     AND UPPER({col}) NOT LIKE '% - UNITED STATES OTHER%'
     AND UPPER({col}) NOT LIKE '% - NON UNITED STATES OTHER%'
     AND NOT REGEXP_MATCHES(UPPER(TRIM({col})), '^[0-9\\-]+$')
     AND NOT REGEXP_MATCHES(UPPER(TRIM({col})), '^[A-Z0-9]{{12}}$'))
"""


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_foreign_assistance_parquet(parquet_root: Path) -> Path | None:
    return _find_first_existing(
        [
            parquet_root / "foreign_assistance" / "foreign_assistance_1946_2026.parquet",
            parquet_root / "foreign_assistance_1946_2026.parquet",
            REPO_ROOT / "usaid" / "data" / "foreign_assistance" / "foreign_assistance_1946_2026.parquet",
        ]
    )


def _find_iati_parquets(parquet_root: Path) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    act = _find_first_existing(
        [
            parquet_root / "iati" / "iati_activities.parquet",
            REPO_ROOT / "usaid" / "data" / "iati_activities" / "iati_activities.parquet",
        ]
    )
    org = _find_first_existing(
        [
            parquet_root / "iati" / "iati_participating_orgs.parquet",
            REPO_ROOT / "usaid" / "data" / "iati_participating_orgs" / "iati_participating_orgs.parquet",
        ]
    )
    txn = _find_first_existing(
        [
            parquet_root / "iati" / "iati_transactions.parquet",
            REPO_ROOT / "usaid" / "data" / "iati_transactions" / "iati_transactions.parquet",
        ]
    )
    fts = _find_first_existing(
        [
            parquet_root / "iati" / "ocha_fts_flows.parquet",
            REPO_ROOT / "usaid" / "data" / "iati_ocha_fts_flows" / "ocha_fts_flows.parquet",
        ]
    )
    return act, org, txn, fts


def _find_fac_fa_parquet(parquet_root: Path) -> Path | None:
    return _find_first_existing(
        [
            parquet_root / "fac_single_audits" / "fac_foreign_assistance_1998_2026.parquet",
            parquet_root / "fac" / "fac_foreign_assistance_1998_2026.parquet",
            REPO_ROOT / "usaid" / "data" / "fac_single_audits" / "fac_foreign_assistance_1998_2026.parquet",
        ]
    )


def build_redacted_award_unmasking(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build `redacted_award_unmasking.parquet`, summary JSON, and FOIA priority CSV."""
    norm_dir = parquet_root / "normalized"
    target_dir = out_dir or norm_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    idv_p = norm_dir / "awards_idv_parents.parquet"
    sub_p = norm_dir / "unified_subawards.parquet"
    fa_p = _find_foreign_assistance_parquet(parquet_root)
    iati_act_p, iati_org_p, iati_txn_p, ocha_fts_p = _find_iati_parquets(parquet_root)
    fac_fa_p = _find_fac_fa_parquet(parquet_root)
    prime_files = list((parquet_root / "usaspending_prime").glob("**/*.parquet"))

    if not sa_p.exists():
        raise FileNotFoundError(f"Missing normalized awards file: {sa_p}")

    out_parquet = target_dir / "redacted_award_unmasking.parquet"
    out_summary = target_dir / "redacted_award_unmasking_summary.json"

    awd_parts = [
        f"""
        SELECT generated_unique_award_id, norm_award_code, norm_parent_piid,
               parent_generated_unique_award_id, award_bucket, awarding_agency_code,
               awarding_office_name, recipient_name_norm AS redacted_bucket,
               pop_country_code, min_fiscal_year, max_fiscal_year,
               CAST(net_obligated AS DOUBLE) AS net_obligated_nominal,
               CAST(net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
               CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS cumulative_outlays_nominal,
               award_description
        FROM read_parquet('{_esc(sa_p)}')
        WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
        """
    ]
    if ch_p.exists():
        awd_parts.append(
            f"""
            SELECT generated_unique_award_id, norm_award_code, norm_parent_piid,
                   parent_generated_unique_award_id, award_bucket, awarding_agency_code,
                   awarding_office_name, recipient_name_norm AS redacted_bucket,
                   pop_country_code, min_fiscal_year, max_fiscal_year,
                   CAST(net_obligated AS DOUBLE) AS net_obligated_nominal,
                   CAST(net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
                   CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS cumulative_outlays_nominal,
                   award_description
            FROM read_parquet('{_esc(ch_p)}')
            WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
            """
        )

    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    tier1_sql = (
        f"""
        SELECT generated_unique_award_id,
               ARG_MAX(recipient_name_norm, action_date) AS t1_name,
               ARG_MAX(NULLIF(recipient_uei, ''), action_date) AS t1_uei
        FROM read_parquet('{prime_glob}', union_by_name=true)
        WHERE {_BAD_NAME_SQL.format(col='recipient_name_norm')}
        GROUP BY generated_unique_award_id
        """
        if prime_files
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t1_name, NULL::VARCHAR AS t1_uei WHERE FALSE"
    )

    tier2_sql = (
        f"""
        SELECT UPPER(REGEXP_REPLACE(activity_project_number, '[^A-Za-z0-9]', '', 'g')) AS norm_code,
               ARG_MAX(implementing_partner_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_name,
               ARG_MAX(activity_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_activity_name,
               ARG_MAX(implementing_partner_category_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_partner_cat
        FROM read_parquet('{_esc(fa_p)}')
        WHERE activity_project_number IS NOT NULL AND TRIM(activity_project_number) <> ''
          AND {_BAD_NAME_SQL.format(col='implementing_partner_name')}
        GROUP BY 1
        """
        if fa_p and fa_p.exists()
        else "SELECT NULL::VARCHAR AS norm_code, NULL::VARCHAR AS t2_name, NULL::VARCHAR AS t2_activity_name, NULL::VARCHAR AS t2_partner_cat WHERE FALSE"
    )

    tier2_no_aid_sql = (
        f"""
        SELECT REGEXP_REPLACE(UPPER(REGEXP_REPLACE(activity_project_number, '[^A-Za-z0-9]', '', 'g')), '^AID', '') AS code_no_aid,
               MIN(implementing_partner_name) AS fa_name,
               ARG_MAX(activity_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS fa_act
        FROM read_parquet('{_esc(fa_p)}')
        WHERE activity_project_number IS NOT NULL AND TRIM(activity_project_number) <> ''
          AND {_BAD_NAME_SQL.format(col='implementing_partner_name')}
        GROUP BY 1
        HAVING LENGTH(REGEXP_REPLACE(UPPER(REGEXP_REPLACE(activity_project_number, '[^A-Za-z0-9]', '', 'g')), '^AID', '')) >= 10
           AND COUNT(DISTINCT UPPER(TRIM(implementing_partner_name))) = 1
        """
        if fa_p and fa_p.exists()
        else "SELECT NULL::VARCHAR AS code_no_aid, NULL::VARCHAR AS fa_name, NULL::VARCHAR AS fa_act WHERE FALSE"
    )

    tier2b_iati_r4_sql = (
        f"""
        SELECT a.norm_award_code AS norm_code,
               MIN(p.org_name) AS iati_r4_name,
               MIN(a.iati_identifier) AS iati_r4_id
        FROM read_parquet('{_esc(iati_act_p)}') a
        JOIN read_parquet('{_esc(iati_org_p)}') p
          ON a.iati_identifier = p.iati_identifier AND a.publisher_slug = p.publisher_slug
        WHERE a.norm_award_code IS NOT NULL AND a.norm_award_code <> ''
          AND p.role_code = '4'
          AND {_BAD_NAME_SQL.format(col='p.org_name')}
        GROUP BY 1
        HAVING COUNT(DISTINCT UPPER(TRIM(p.org_name))) = 1
        """
        if iati_act_p and iati_org_p
        else "SELECT NULL::VARCHAR AS norm_code, NULL::VARCHAR AS iati_r4_name, NULL::VARCHAR AS iati_r4_id WHERE FALSE"
    )

    tier2c_iati_rev_sql = (
        f"""
        SELECT prov_code AS norm_code,
               MIN(org_name) AS iati_rev_name,
               MIN(publisher_slug || ':' || provider_activity_id) AS iati_rev_evid
        FROM (
            SELECT t.publisher_slug,
                   COALESCE(a.reporting_org_name, t.publisher_slug) AS org_name,
                   t.provider_activity_id,
                   UPPER(REGEXP_REPLACE(
                       REGEXP_REPLACE(TRIM(t.provider_activity_id), '^US-GOV-[0-9]+-([A-Z0-9]{{2,3}}-)?', ''),
                       '[^A-Za-z0-9]', '', 'g'
                   )) AS prov_code
            FROM read_parquet('{_esc(iati_txn_p)}') t
            LEFT JOIN read_parquet('{_esc(iati_act_p)}') a
              ON t.iati_identifier = a.iati_identifier AND t.publisher_slug = a.publisher_slug
            WHERE t.provider_activity_id IS NOT NULL AND TRIM(t.provider_activity_id) <> ''
              AND t.publisher_slug NOT IN ('usaid', 'state')
        )
        WHERE LENGTH(prov_code) >= 8 AND {_BAD_NAME_SQL.format(col='org_name')}
        GROUP BY 1
        HAVING COUNT(DISTINCT publisher_slug) = 1
        """
        if iati_txn_p and iati_act_p
        else "SELECT NULL::VARCHAR AS norm_code, NULL::VARCHAR AS iati_rev_name, NULL::VARCHAR AS iati_rev_evid WHERE FALSE"
    )

    tier3_sql = (
        f"""
        SELECT norm_parent_piid,
               MAX(recipient_name_norm) AS t3_name,
               MAX(NULLIF(recipient_uei, '')) AS t3_uei
        FROM (
            SELECT norm_award_code AS norm_parent_piid, recipient_name_norm, recipient_uei
            FROM read_parquet('{_esc(idv_p)}')
            WHERE norm_award_code IS NOT NULL AND norm_award_code <> ''
              AND {_BAD_NAME_SQL.format(col='recipient_name_norm')}
        )
        GROUP BY norm_parent_piid
        HAVING COUNT(DISTINCT recipient_name_norm) = 1
        """
        if idv_p.exists()
        else "SELECT NULL::VARCHAR AS norm_parent_piid, NULL::VARCHAR AS t3_name, NULL::VARCHAR AS t3_uei WHERE FALSE"
    )

    parent_vendor_guard_parts = []
    if ch_p.exists():
        parent_vendor_guard_parts.append(
            f"SELECT norm_parent_piid, recipient_name_norm FROM read_parquet('{_esc(ch_p)}') "
            f"WHERE norm_parent_piid IS NOT NULL AND norm_parent_piid <> '' AND {_BAD_NAME_SQL.format(col='recipient_name_norm')}"
        )
    if idv_p.exists():
        parent_vendor_guard_parts.append(
            f"SELECT norm_award_code AS norm_parent_piid, recipient_name_norm FROM read_parquet('{_esc(idv_p)}') "
            f"WHERE norm_award_code IS NOT NULL AND norm_award_code <> '' AND {_BAD_NAME_SQL.format(col='recipient_name_norm')}"
        )
    parent_vendor_guard_sql = (
        f"SELECT norm_parent_piid, COUNT(DISTINCT UPPER(REGEXP_REPLACE(recipient_name_norm, '[^A-Za-z0-9]', '', 'g'))) AS n_known_vendors "
        f"FROM ({' UNION ALL '.join(parent_vendor_guard_parts)}) GROUP BY 1"
        if parent_vendor_guard_parts
        else "SELECT NULL::VARCHAR AS norm_parent_piid, 0::BIGINT AS n_known_vendors WHERE FALSE"
    )

    tier4_sql = (
        f"""
        SELECT prime_award_unique_key AS generated_unique_award_id,
               MAX(CASE WHEN {_BAD_NAME_SQL.format(col='prime_or_passthrough_name')} THEN prime_or_passthrough_name END) AS t4_prime_name,
               COUNT(*) AS subaward_count,
               SUM(CAST(COALESCE(subaward_amount_const_2026, 0.0) AS DOUBLE)) AS subaward_total_const_2026,
               STRING_AGG(DISTINCT subawardee_name_norm, '; ' ORDER BY subawardee_name_norm) AS subawardees_csv
        FROM read_parquet('{_esc(sub_p)}')
        WHERE prime_award_unique_key IS NOT NULL
        GROUP BY prime_award_unique_key
        """
        if sub_p.exists()
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t4_prime_name, 0::BIGINT AS subaward_count, 0.0::DOUBLE AS subaward_total_const_2026, NULL::VARCHAR AS subawardees_csv WHERE FALSE"
    )

    # Tier 3c: Unambiguous single-vendor Parent IDV propagated from named USAspending sibling orders or T1/T2/T3/T4
    tier3c_sib_sql = (
        f"""
        SELECT norm_parent_piid, MAX(sib_name) AS t3c_name
        FROM (
            SELECT norm_parent_piid, recipient_name_norm AS sib_name
            FROM read_parquet('{_esc(ch_p)}')
            WHERE norm_parent_piid IS NOT NULL AND norm_parent_piid <> ''
              AND {_BAD_NAME_SQL.format(col='recipient_name_norm')}
            UNION ALL
            SELECT c.norm_parent_piid, COALESCE(t1.t1_name, t2.t2_name, t3.t3_name, t4.t4_prime_name) AS sib_name
            FROM read_parquet('{_esc(ch_p)}') c
            LEFT JOIN t1 ON c.generated_unique_award_id = t1.generated_unique_award_id
            LEFT JOIN t2 ON c.norm_award_code = t2.norm_code
            LEFT JOIN t3 ON c.norm_parent_piid = t3.norm_parent_piid
            LEFT JOIN t4 ON c.generated_unique_award_id = t4.generated_unique_award_id
            WHERE c.norm_parent_piid IS NOT NULL AND c.norm_parent_piid <> ''
              AND {_BAD_NAME_SQL.format(col="COALESCE(t1.t1_name, t2.t2_name, t3.t3_name, t4.t4_prime_name)")}
        )
        GROUP BY 1
        HAVING COUNT(DISTINCT UPPER(REGEXP_REPLACE(sib_name, '[^A-Za-z0-9]', '', 'g'))) = 1
        """
        if ch_p.exists()
        else "SELECT NULL::VARCHAR AS norm_parent_piid, NULL::VARCHAR AS t3c_name WHERE FALSE"
    )

    # Tier 4b: FAC Single Audit subrecipients disclosing exact prime award code + prime name in passthrough_id/name
    tier4b_fac_sql = (
        f"""
        SELECT short_code,
               ARG_MAX(best_name, row_cnt) AS t4b_name
        FROM (
            SELECT short_code,
                   LEFT(UPPER(REGEXP_REPLACE(pt_name, '[^A-Za-z0-9]', '', 'g')), 14) AS norm_pref,
                   ARG_MAX(pt_name, LENGTH(pt_name)) AS best_name,
                   COUNT(*) AS row_cnt
            FROM (
                SELECT short_raw AS short_code, pt_name
                FROM (
                    SELECT TRIM(REGEXP_REPLACE(REGEXP_REPLACE(passthrough_name, '[\\r\\n]+', ' ', 'g'), '/USAID$', '', 'i')) AS pt_name,
                           REGEXP_REPLACE(UPPER(REGEXP_REPLACE(tok, '[^A-Za-z0-9]', '', 'g')), '^(US)?AID', '') AS short_raw
                    FROM (
                        SELECT passthrough_name,
                               UNNEST(STRING_SPLIT(REGEXP_REPLACE(passthrough_id, '[,;/\\n]+', '|', 'g'), '|')) AS tok
                        FROM read_parquet('{_esc(fac_fa_p)}')
                        WHERE is_direct = FALSE
                          AND passthrough_id IS NOT NULL AND LENGTH(TRIM(passthrough_id)) >= 9
                          AND {_BAD_NAME_SQL.format(col='passthrough_name')}
                    )
                )
                WHERE LENGTH(short_raw) >= 9
                UNION ALL
                SELECT REGEXP_REPLACE(short_raw, '00$', '') AS short_code, pt_name
                FROM (
                    SELECT TRIM(REGEXP_REPLACE(REGEXP_REPLACE(passthrough_name, '[\\r\\n]+', ' ', 'g'), '/USAID$', '', 'i')) AS pt_name,
                           REGEXP_REPLACE(UPPER(REGEXP_REPLACE(tok, '[^A-Za-z0-9]', '', 'g')), '^(US)?AID', '') AS short_raw
                    FROM (
                        SELECT passthrough_name,
                               UNNEST(STRING_SPLIT(REGEXP_REPLACE(passthrough_id, '[,;/\\n]+', '|', 'g'), '|')) AS tok
                        FROM read_parquet('{_esc(fac_fa_p)}')
                        WHERE is_direct = FALSE
                          AND passthrough_id IS NOT NULL AND LENGTH(TRIM(passthrough_id)) >= 9
                          AND {_BAD_NAME_SQL.format(col='passthrough_name')}
                    )
                )
                WHERE short_raw LIKE '%00' AND LENGTH(short_raw) >= 11
            )
            WHERE LENGTH(TRIM(pt_name)) >= 4 AND {_BAD_NAME_SQL.format(col='pt_name')}
            GROUP BY 1, 2
        )
        GROUP BY 1
        HAVING COUNT(*) = 1
            OR (MAX(row_cnt) * 1.0 / SUM(row_cnt) >= 0.60 AND MAX(LENGTH(best_name)) >= 5)
        """
        if fac_fa_p and fac_fa_p.exists()
        else "SELECT NULL::VARCHAR AS short_code, NULL::VARCHAR AS t4b_name WHERE FALSE"
    )

    # Tier 5 (upgraded): Scan ALL prime modifications' award_description (fixes closeout-mod overwrite)
    all_desc_sql = (
        f"""
        SELECT generated_unique_award_id,
               STRING_AGG(DISTINCT UPPER(TRIM(award_description)), ' || ') AS full_desc
        FROM read_parquet('{prime_glob}', union_by_name=true)
        WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
          AND award_description IS NOT NULL AND TRIM(award_description) <> ''
        GROUP BY 1
        """
        if prime_files
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS full_desc WHERE FALSE"
    )

    desc_expr = "COALESCE(ad.full_desc, UPPER(COALESCE(m.award_description, '')))"
    t5_case = f"""
        CASE
            WHEN {desc_expr} LIKE '%WORLD BANK%' OR {desc_expr} LIKE '%ADMINISTERS THE ARTF%'
                THEN 'WORLD BANK (IBRD / ARTF)'
            WHEN {desc_expr} LIKE '%AFGHANISTAN INFRASTRUCTURE TRUST FUND%' OR {desc_expr} LIKE '%(AITF)%'
                THEN 'ASIAN DEVELOPMENT BANK (AITF)'
            WHEN {desc_expr} LIKE '%WORLD FOOD PROGRAM%'
                 OR {desc_expr} LIKE '%SUPPORT TO WFP%'
                 OR {desc_expr} LIKE '% TO WFP %'
                 OR ({desc_expr} LIKE '%FOOD ASSISTANCE%' AND {desc_expr} LIKE '%COUNTRY STRATEGIC PLAN%')
                THEN 'UNITED NATIONS WORLD FOOD PROGRAMME'
            WHEN {desc_expr} LIKE '%UNICEF%'
                THEN 'UNICEF'
            WHEN {desc_expr} LIKE '%UNHCR%'
                THEN 'UN REFUGEE AGENCY (UNHCR)'
            WHEN {desc_expr} LIKE '%WORLD HEALTH ORGANIZATION%'
                THEN 'WORLD HEALTH ORGANIZATION'
            WHEN {desc_expr} LIKE '%INTERNATIONAL ORGANIZATION FOR MIGRATION%'
                THEN 'INTERNATIONAL ORGANIZATION FOR MIGRATION'
            WHEN {desc_expr} LIKE '%INTERNATIONAL ATOMIC ENERGY AGENCY%' OR {desc_expr} LIKE '%TO THE IAEA%' OR {desc_expr} LIKE '% IAEA %'
                THEN 'INTERNATIONAL ATOMIC ENERGY AGENCY (IAEA)'
            WHEN {desc_expr} LIKE '%AMERICAN UNIVERSITY OF AFGHANISTAN%' OR {desc_expr} LIKE '%(AUAF)%'
                THEN 'AMERICAN UNIVERSITY OF AFGHANISTAN (AUAF)'
            WHEN {desc_expr} LIKE '%INTERNATIONAL COMMITTEE OF THE RED CROSS%'
                THEN 'INTERNATIONAL COMMITTEE OF THE RED CROSS (ICRC)'
            WHEN {desc_expr} LIKE '%GLOBAL FUND%'
                THEN 'THE GLOBAL FUND (AIDS, TB & MALARIA)'
            WHEN {desc_expr} LIKE '%GAVI%'
                THEN 'GAVI ALLIANCE'
            WHEN {desc_expr} LIKE '%CHEMONICS%'
                THEN 'CHEMONICS INTERNATIONAL INC'
            WHEN {desc_expr} LIKE '%TETRA TECH%'
                THEN 'TETRA TECH INC'
            WHEN {desc_expr} LIKE '%DELOITTE%'
                THEN 'DELOITTE'
            WHEN {desc_expr} LIKE '%DEVELOPMENT ALTERNATIVES%'
                THEN 'DEVELOPMENT ALTERNATIVES, INC.'
            WHEN {desc_expr} LIKE '%SOCIAL IMPACT%'
                THEN 'SOCIAL IMPACT, INC.'
            ELSE NULL
        END
    """

    # Tier 6: State Dept. Bureau of International Organization Affairs (SBOIOA) UN/IO Assessed Contributions
    t6_case = """
        CASE
            WHEN m.norm_award_code LIKE 'SBOIOA%' THEN
                CASE
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%MINUSMA%' OR m.pop_country_code = 'MLI'
                        THEN 'UN PEACEKEEPING MISSION IN MALI (MINUSMA)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%UNMISS%' OR m.pop_country_code = 'SSD'
                        THEN 'UN PEACEKEEPING MISSION IN SOUTH SUDAN (UNMISS)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%MONUSCO%' OR m.pop_country_code = 'COD'
                        THEN 'UN PEACEKEEPING MISSION IN DR CONGO (MONUSCO)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%MINUSCA%' OR m.pop_country_code = 'CAF'
                        THEN 'UN PEACEKEEPING MISSION IN CENTRAL AFRICAN REPUBLIC (MINUSCA)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%UNIFIL%' OR m.pop_country_code = 'LBN'
                        THEN 'UN PEACEKEEPING FORCE IN LEBANON (UNIFIL)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%UNISFA%' OR m.pop_country_code = 'SDN'
                        THEN 'UN INTERIM SECURITY FORCE FOR ABYEI (UNISFA)'
                    WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%PEACEKEEPING%'
                        THEN 'UNITED NATIONS PEACEKEEPING OPERATIONS (STATE IO)'
                    ELSE 'UN REGULAR BUDGET & INTERNATIONAL ORGANIZATIONS (STATE IO)'
                END
            ELSE NULL
        END
    """

    browser_leads_p = target_dir / "redacted_award_browser_leads.parquet"
    tier7_sql = (
        f"""
        SELECT generated_unique_award_id,
               resolved_recipient_name AS t7_name,
               source_method AS t7_method,
               evidence_summary AS t7_summary
        FROM read_parquet('{_esc(browser_leads_p)}')
        WHERE resolved_recipient_name IS NOT NULL AND TRIM(resolved_recipient_name) <> ''
        """
        if browser_leads_p.exists()
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t7_name, NULL::VARCHAR AS t7_method, NULL::VARCHAR AS t7_summary WHERE FALSE"
    )

    # Tier 8a: Strict bidirectional 1:1 UN OCHA FTS flow match (parked + daily sums, <=0.2%, <=7d, instrument-type match, 0 competitors)
    tier8a_ocha_sql = (
        f"""
        SELECT generated_unique_award_id,
               MIN(dest_org_name) AS t8a_name,
               MIN(flow_evid) AS t8a_evid
        FROM (
            WITH fa_ctry AS (
                SELECT DISTINCT UPPER(TRIM(country_name)) AS cname, UPPER(TRIM(country_code)) AS iso3
                FROM read_parquet('{_esc(fa_p)}')
                WHERE country_name IS NOT NULL AND country_code IS NOT NULL AND LENGTH(TRIM(country_code)) = 3
            ),
            us_fts_raw AS (
                SELECT CAST(f.flow_id AS VARCHAR) AS fid,
                       COALESCE(
                           CASE UPPER(TRIM(COALESCE(f.dest_country_iso3, '')))
                               WHEN 'SYRIAN ARAB REPUBLIC' THEN 'SYR'
                               WHEN 'OCCUPIED PALESTINIAN TERRITORY' THEN 'XWB'
                               WHEN 'DEMOCRATIC REPUBLIC OF THE CONGO' THEN 'COD'
                               WHEN 'VENEZUELA, BOLIVARIAN REPUBLIC OF' THEN 'VEN'
                               WHEN 'VENEZUELA' THEN 'VEN'
                               WHEN 'MYANMAR' THEN 'MMR'
                               WHEN 'TURKIYE' THEN 'TUR'
                               WHEN 'TURKEY' THEN 'TUR'
                               ELSE NULL
                           END,
                           c.iso3,
                           CASE WHEN LENGTH(TRIM(COALESCE(f.dest_country_iso3, ''))) = 3 THEN UPPER(TRIM(f.dest_country_iso3)) END
                       ) AS iso3,
                       TRY_CAST(f.date_iso AS DATE) AS fdate,
                       TRIM(f.dest_org_names) AS org_name,
                       UPPER(COALESCE(f.dest_org_types, '')) AS org_type,
                       GREATEST(COALESCE(CAST(f.amount_usd AS DOUBLE), 0.0), COALESCE(CAST(f.full_parked_amount_usd AS DOUBLE), 0.0)) AS fts_usd,
                       COALESCE(f.flow_type, '') AS ftype
                FROM read_parquet('{_esc(ocha_fts_p)}') f
                LEFT JOIN fa_ctry c ON UPPER(TRIM(COALESCE(f.dest_country_iso3, ''))) = c.cname
                WHERE UPPER(COALESCE(f.source_org_names, '')) LIKE '%UNITED STATES%'
                  AND f.dest_org_names IS NOT NULL AND TRIM(f.dest_org_names) <> ''
                  AND f.dest_org_names NOT LIKE '%;%'
                  AND UPPER(f.dest_org_names) NOT LIKE '%CONFIDENTIAL%'
                  AND UPPER(f.dest_org_names) NOT LIKE '%INTERNATIONAL NGOS%'
                  AND UPPER(f.dest_org_names) NOT LIKE '%NATIONAL NGOS%'
                  AND UPPER(f.dest_org_names) NOT LIKE '%UNSPECIFIED%'
                  AND TRY_CAST(f.date_iso AS DATE) IS NOT NULL
            ),
            us_fts_pool AS (
                SELECT 'FLOW:' || fid AS flow_key, iso3, fdate, org_name, org_type, fts_usd
                FROM us_fts_raw WHERE iso3 IS NOT NULL AND fts_usd >= 500000
                UNION ALL
                SELECT 'DAYSUM:' || iso3 || ':' || CAST(fdate AS VARCHAR) || ':' || org_name AS flow_key,
                       iso3, fdate, org_name, MAX(org_type) AS org_type, SUM(fts_usd) AS fts_usd
                FROM us_fts_raw
                WHERE iso3 IS NOT NULL AND LOWER(ftype) <> 'parked' AND fts_usd > 0
                GROUP BY iso3, fdate, org_name
                HAVING COUNT(*) >= 2 AND SUM(fts_usd) >= 500000
            ),
            usaid_all_txns AS (
                SELECT generated_unique_award_id,
                       UPPER(TRIM(COALESCE(pop_country_code, ''))) AS pop_iso3,
                       TRY_CAST(action_date AS DATE) AS act_date,
                       CAST(federal_action_obligation AS DOUBLE) AS ob_usd,
                       recipient_name_norm
                FROM read_parquet('{prime_glob}', union_by_name=true)
                WHERE awarding_agency_code = '072'
                  AND CAST(federal_action_obligation AS DOUBLE) >= 500000
                  AND TRY_CAST(action_date AS DATE) >= DATE '2016-01-01'
                  AND (generated_unique_award_id LIKE 'ASST_NON_720BHA%'
                       OR generated_unique_award_id LIKE 'ASST_NON_720FDA%'
                       OR generated_unique_award_id LIKE 'ASST_NON_72DFFP%'
                       OR generated_unique_award_id LIKE 'ASST_NON_AIDFFP%')
            ),
            true_pop AS (
                SELECT generated_unique_award_id,
                       ARG_MAX(pop_iso3, ob_usd) AS field_iso3
                FROM usaid_all_txns
                WHERE LENGTH(pop_iso3) = 3 AND pop_iso3 NOT IN ('USA', 'ITA', 'CHE')
                GROUP BY 1
            ),
            txns_enriched AS (
                SELECT t.generated_unique_award_id,
                       COALESCE(NULLIF(NULLIF(NULLIF(t.pop_iso3, 'USA'), 'ITA'), 'CHE'), tp.field_iso3) AS iso3,
                       t.act_date,
                       t.ob_usd,
                       t.recipient_name_norm
                FROM usaid_all_txns t
                LEFT JOIN true_pop tp USING (generated_unique_award_id)
                WHERE COALESCE(NULLIF(NULLIF(NULLIF(t.pop_iso3, 'USA'), 'ITA'), 'CHE'), tp.field_iso3) IS NOT NULL
            ),
            cand_pairs AS (
                SELECT tx.generated_unique_award_id, tx.recipient_name_norm, f.flow_key, f.org_name, f.org_type,
                       ABS(tx.ob_usd - f.fts_usd) AS diff_usd
                FROM txns_enriched tx
                JOIN us_fts_pool f
                  ON tx.iso3 = f.iso3
                 AND ABS(DATE_DIFF('day', tx.act_date, f.fdate)) <= 7
                 AND ABS(tx.ob_usd - f.fts_usd) <= GREATEST(1000.0, 0.002 * tx.ob_usd)
                WHERE (
                    (tx.generated_unique_award_id LIKE '%IO%' AND (f.org_type LIKE '%MULTILATERAL%' OR f.org_type LIKE '%UN%' OR f.org_type LIKE '%INTER-GOVERNMENTAL%' OR f.org_type LIKE '%RED CROSS%' OR f.org_type LIKE '%POOLED%' OR UPPER(f.org_name) LIKE '%WORLD FOOD%' OR UPPER(f.org_name) LIKE '%UNICEF%' OR UPPER(f.org_name) LIKE '%UNHCR%' OR UPPER(f.org_name) LIKE '%IOM%'))
                    OR
                    (tx.generated_unique_award_id NOT LIKE '%IO%' AND (f.org_type LIKE '%NGO%' OR f.org_type LIKE '%PRIVATE%' OR f.org_type LIKE '%ACADEMIC%' OR f.org_type LIKE '%FOUNDATION%'))
                )
            ),
            flow_competitors AS (
                SELECT flow_key, COUNT(DISTINCT generated_unique_award_id) AS n_awards
                FROM cand_pairs GROUP BY 1
            ),
            clean_hits AS (
                SELECT c.generated_unique_award_id, c.org_name AS dest_org_name, c.flow_key AS flow_evid
                FROM cand_pairs c
                JOIN flow_competitors fc USING (flow_key)
                WHERE fc.n_awards = 1
                  AND c.recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
            )
            SELECT generated_unique_award_id, dest_org_name, flow_evid FROM clean_hits
        )
        GROUP BY generated_unique_award_id
        HAVING COUNT(DISTINCT UPPER(TRIM(dest_org_name))) = 1
        """
        if ocha_fts_p and fa_p and fa_p.exists() and prime_files
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t8a_name, NULL::VARCHAR AS t8a_evid WHERE FALSE"
    )

    # Tier 8b: Strict bidirectional 1:1 ForeignAssistance.gov (agency, iso3, fy, exact obligation within $5)
    tier8b_fa_exact_sql = (
        f"""
        SELECT generated_unique_award_id,
               MIN(partner_name) AS t8b_name,
               MIN(fa_act) AS t8b_evid
        FROM (
            WITH fa_fy AS (
                SELECT
                    CASE
                        WHEN UPPER(COALESCE(managing_agency_acronym, '')) = 'USAID' THEN '072'
                        WHEN UPPER(COALESCE(managing_agency_acronym, '')) = 'STATE' THEN '019'
                        ELSE NULL
                    END AS ag_code,
                    UPPER(TRIM(country_code)) AS iso3,
                    CAST(fiscal_year AS INTEGER) AS fy,
                    ROUND(SUM(CAST(current_dollar_amount AS DOUBLE))) AS fa_usd,
                    implementing_partner_name AS partner_name,
                    MAX(activity_name) AS fa_act,
                    MAX(COALESCE(activity_project_number, '')) AS proj_num
                FROM read_parquet('{_esc(fa_p)}')
                WHERE transaction_type_name = 'Obligations'
                  AND country_code IS NOT NULL AND LENGTH(TRIM(country_code)) = 3
                  AND fiscal_year IS NOT NULL
                  AND LOWER(TRIM(COALESCE(activity_project_number, ''))) <> 'redacted id'
                  AND NOT REGEXP_MATCHES(UPPER(REGEXP_REPLACE(COALESCE(activity_project_number, ''), '[^A-Za-z0-9]', '', 'g')), '^(AID|720|72D)[A-Z0-9]{{8,}}$')
                  AND {_BAD_NAME_SQL.format(col='implementing_partner_name')}
                GROUP BY 1, 2, 3, 5
                HAVING ROUND(SUM(CAST(current_dollar_amount AS DOUBLE))) >= 500000
            ),
            fa_uniq AS (
                SELECT ag_code, iso3, fy, fa_usd,
                       MIN(partner_name) AS partner_name,
                       MIN(fa_act) AS fa_act
                FROM fa_fy
                WHERE ag_code IS NOT NULL
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(DISTINCT UPPER(TRIM(partner_name))) = 1
            ),
            usa_fy AS (
                SELECT generated_unique_award_id,
                       awarding_agency_code AS ag_code,
                       UPPER(TRIM(pop_country_code)) AS iso3,
                       CAST(
                           EXTRACT(YEAR FROM TRY_CAST(action_date AS DATE))
                           + CASE WHEN EXTRACT(MONTH FROM TRY_CAST(action_date AS DATE)) >= 10 THEN 1 ELSE 0 END
                           AS INTEGER
                       ) AS fy,
                       ROUND(SUM(CAST(federal_action_obligation AS DOUBLE))) AS usa_usd,
                       BOOL_OR(recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')) AS is_masked
                FROM read_parquet('{prime_glob}', union_by_name=true)
                WHERE awarding_agency_code IN ('072', '019')
                  AND pop_country_code IS NOT NULL AND LENGTH(TRIM(pop_country_code)) = 3
                  AND TRY_CAST(action_date AS DATE) IS NOT NULL
                GROUP BY 1, 2, 3, 4
                HAVING ROUND(SUM(CAST(federal_action_obligation AS DOUBLE))) >= 500000
            ),
            usa_uniq AS (
                SELECT ag_code, iso3, fy, usa_usd,
                       MIN(generated_unique_award_id) AS generated_unique_award_id,
                       BOOL_OR(is_masked) AS is_masked
                FROM usa_fy
                GROUP BY 1, 2, 3, 4
                HAVING COUNT(DISTINCT generated_unique_award_id) = 1
            ),
            matched AS (
                SELECT u.generated_unique_award_id, u.fy, u.usa_usd, f.partner_name, f.fa_act
                FROM usa_uniq u
                JOIN fa_uniq f
                  ON u.ag_code = f.ag_code
                 AND u.iso3 = f.iso3
                 AND u.fy = f.fy
                 AND ABS(u.usa_usd - f.fa_usd) <= 5
                WHERE u.is_masked
            ),
            awd_qual AS (
                SELECT generated_unique_award_id,
                       COUNT(DISTINCT fy) AS n_fys,
                       BOOL_OR(CAST(usa_usd AS BIGINT) % 1000 <> 0) AS has_non_round
                FROM matched GROUP BY 1
            )
            SELECT m.generated_unique_award_id, m.partner_name, m.fa_act
            FROM matched m
            JOIN awd_qual q USING (generated_unique_award_id)
            WHERE q.has_non_round OR q.n_fys >= 2
        )
        GROUP BY generated_unique_award_id
        HAVING COUNT(DISTINCT UPPER(TRIM(partner_name))) = 1
        """
        if fa_p and fa_p.exists() and prime_files
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t8b_name, NULL::VARCHAR AS t8b_evid WHERE FALSE"
    )

    full_sql = f"""
    WITH masked AS ({' UNION ALL '.join(awd_parts)}),
    t1 AS ({tier1_sql}),
    t2 AS ({tier2_sql}),
    t2_na AS ({tier2_no_aid_sql}),
    t2b AS ({tier2b_iati_r4_sql}),
    t2b_na AS (
        SELECT REGEXP_REPLACE(norm_code, '^AID', '') AS code_no_aid,
               MIN(iati_r4_name) AS iati_name
        FROM t2b
        WHERE LENGTH(REGEXP_REPLACE(norm_code, '^AID', '')) >= 10
        GROUP BY 1
        HAVING COUNT(DISTINCT UPPER(TRIM(iati_r4_name))) = 1
    ),
    t2c AS ({tier2c_iati_rev_sql}),
    t3 AS ({tier3_sql}),
    pvg AS ({parent_vendor_guard_sql}),
    t4 AS ({tier4_sql}),
    t3c AS ({tier3c_sib_sql}),
    t4b AS ({tier4b_fac_sql}),
    ad AS ({all_desc_sql}),
    t7 AS ({tier7_sql}),
    t8a AS ({tier8a_ocha_sql}),
    t8b AS ({tier8b_fa_exact_sql}),
    joined AS (
        SELECT
            m.generated_unique_award_id,
            m.norm_award_code,
            m.award_bucket,
            m.awarding_agency_code,
            m.awarding_office_name,
            m.redacted_bucket,
            m.pop_country_code,
            m.min_fiscal_year,
            m.max_fiscal_year,
            m.net_obligated_nominal,
            m.net_obligated_const_2026,
            m.cumulative_outlays_nominal,
            m.award_description,
            COALESCE(
                t1.t1_name,
                t2.t2_name,
                t2_na_awd.fa_name,
                t2b.iati_r4_name,
                t2c.iati_rev_name,
                t3.t3_name,
                CASE WHEN COALESCE(pvg.n_known_vendors, 0) <= 1 THEN COALESCE(t2_na_par.fa_name, t2b_na_par.iati_name) END,
                t3c.t3c_name,
                t4.t4_prime_name,
                COALESCE(t4b_a.t4b_name, t4b_p.t4b_name),
                {t6_case},
                {t5_case},
                t7.t7_name,
                t8a.t8a_name,
                t8b.t8b_name
            ) AS resolved_recipient_name,
            COALESCE(t1.t1_uei, t3.t3_uei) AS resolved_uei,
            CASE
                WHEN t1.t1_name IS NOT NULL THEN 'SAME_AWARD_UNMASKED_MOD'
                WHEN t2.t2_name IS NOT NULL OR t2_na_awd.fa_name IS NOT NULL THEN 'FOREIGN_ASSISTANCE_EXACT_CODE'
                WHEN t2b.iati_r4_name IS NOT NULL THEN 'IATI_PARTICIPATING_ORG_EXACT'
                WHEN t2c.iati_rev_name IS NOT NULL THEN 'IATI_REVERSE_PROVIDER_ACT_ID'
                WHEN t3.t3_name IS NOT NULL THEN 'PARENT_IDV_UNAMBIGUOUS'
                WHEN COALESCE(pvg.n_known_vendors, 0) <= 1 AND COALESCE(t2_na_par.fa_name, t2b_na_par.iati_name) IS NOT NULL THEN 'FA_IATI_PARENT_IDV_UNAMBIGUOUS'
                WHEN t3c.t3c_name IS NOT NULL THEN 'SIBLING_ORDER_PARENT_IDV_UNAMBIGUOUS'
                WHEN t4.t4_prime_name IS NOT NULL THEN 'FSRS_SUBAWARD_PRIME'
                WHEN COALESCE(t4b_a.t4b_name, t4b_p.t4b_name) IS NOT NULL THEN 'FAC_PASSTHROUGH_EXACT_CODE'
                WHEN ({t6_case}) IS NOT NULL THEN 'STATE_IO_ASSESSED_CONTRIBUTION'
                WHEN ({t5_case}) IS NOT NULL THEN 'ALL_MOD_DESCRIPTION_EXPLICIT'
                WHEN t7.t7_name IS NOT NULL THEN COALESCE(t7.t7_method, 'PUBLIC_PORTAL_EXPLORER')
                WHEN t8a.t8a_name IS NOT NULL THEN 'OCHA_FTS_TXN_1TO1'
                WHEN t8b.t8b_name IS NOT NULL THEN 'FA_EXACT_DOLLAR_1TO1'
                ELSE 'STILL_REDACTED'
            END AS unmask_method,
            CASE
                WHEN t1.t1_name IS NOT NULL
                  OR t2.t2_name IS NOT NULL OR t2_na_awd.fa_name IS NOT NULL
                  OR t2b.iati_r4_name IS NOT NULL
                  OR t2c.iati_rev_name IS NOT NULL
                  OR t3.t3_name IS NOT NULL
                  OR (COALESCE(pvg.n_known_vendors, 0) <= 1 AND COALESCE(t2_na_par.fa_name, t2b_na_par.iati_name) IS NOT NULL)
                  OR t3c.t3c_name IS NOT NULL
                  OR t4.t4_prime_name IS NOT NULL
                  OR COALESCE(t4b_a.t4b_name, t4b_p.t4b_name) IS NOT NULL
                  OR ({t6_case}) IS NOT NULL
                    THEN 'HIGH'
                WHEN ({t5_case}) IS NOT NULL
                  OR t7.t7_name IS NOT NULL
                  OR t8a.t8a_name IS NOT NULL
                  OR t8b.t8b_name IS NOT NULL
                    THEN 'MEDIUM_HIGH'
                ELSE 'NONE'
            END AS unmask_confidence,
            COALESCE(t2.t2_activity_name, t2_na_awd.fa_act, t2_na_par.fa_act, t7.t7_summary, t8b.t8b_evid, t8a.t8a_evid, t2c.iati_rev_evid) AS fa_activity_name,
            t2.t2_partner_cat AS fa_partner_category,
            COALESCE(t4.subaward_count, 0) AS fsrs_subaward_count,
            COALESCE(t4.subaward_total_const_2026, 0.0) AS fsrs_subaward_const_2026,
            LEFT(COALESCE(t4.subawardees_csv, ''), 240) AS fsrs_named_subawardees
        FROM masked m
        LEFT JOIN t1 ON m.generated_unique_award_id = t1.generated_unique_award_id
        LEFT JOIN t2 ON m.norm_award_code = t2.norm_code
        LEFT JOIN t2_na t2_na_awd ON REGEXP_REPLACE(m.norm_award_code, '^AID', '') = t2_na_awd.code_no_aid AND LENGTH(REGEXP_REPLACE(m.norm_award_code, '^AID', '')) >= 10
        LEFT JOIN t2b ON m.norm_award_code = t2b.norm_code
        LEFT JOIN t2c ON m.norm_award_code = t2c.norm_code
        LEFT JOIN t3 ON m.norm_parent_piid = t3.norm_parent_piid
        LEFT JOIN pvg ON m.norm_parent_piid = pvg.norm_parent_piid
        LEFT JOIN t2_na t2_na_par ON REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '') = t2_na_par.code_no_aid AND LENGTH(REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '')) >= 10
        LEFT JOIN t2b_na t2b_na_par ON REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '') = t2b_na_par.code_no_aid AND LENGTH(REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '')) >= 10
        LEFT JOIN t3c ON m.norm_parent_piid = t3c.norm_parent_piid
        LEFT JOIN t4 ON m.generated_unique_award_id = t4.generated_unique_award_id
        LEFT JOIN t4b t4b_a ON REGEXP_REPLACE(m.norm_award_code, '^AID', '') = t4b_a.short_code AND LENGTH(REGEXP_REPLACE(m.norm_award_code, '^AID', '')) >= 9
        LEFT JOIN t4b t4b_p ON REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '') = t4b_p.short_code AND LENGTH(REGEXP_REPLACE(COALESCE(m.norm_parent_piid, ''), '^AID', '')) >= 9
        LEFT JOIN ad ON m.generated_unique_award_id = ad.generated_unique_award_id
        LEFT JOIN t7 ON m.generated_unique_award_id = t7.generated_unique_award_id
        LEFT JOIN t8a ON m.generated_unique_award_id = t8a.generated_unique_award_id
        LEFT JOIN t8b ON m.generated_unique_award_id = t8b.generated_unique_award_id
    )
    SELECT *
    FROM joined
    WHERE unmask_method <> 'STILL_REDACTED' OR fsrs_subaward_count > 0
    """

    with memory_duckdb() as conn:
        write_sorted_zstd_parquet(
            conn,
            full_sql,
            out_parquet,
            order_by="net_obligated_const_2026 DESC NULLS LAST",
        )

        stats_sql = f"""
        WITH masked AS ({' UNION ALL '.join(awd_parts)}),
        unm AS (SELECT * FROM read_parquet('{_esc(out_parquet)}'))
        SELECT
            m.redacted_bucket,
            COALESCE(u.unmask_method, 'STILL_REDACTED') AS method,
            COUNT(*) AS award_count,
            ROUND(SUM(m.net_obligated_const_2026), 2) AS total_const_2026
        FROM masked m
        LEFT JOIN unm u USING (generated_unique_award_id)
        GROUP BY 1, 2
        ORDER BY 1, 4 DESC
        """
        breakdown = [
            {
                "redacted_bucket": str(r[0]),
                "method": str(r[1]),
                "award_count": int(r[2]),
                "total_const_2026": float(r[3] or 0.0),
            }
            for r in conn.execute(stats_sql).fetchall()
        ]

        top_partners = [
            {
                "resolved_recipient_name": str(r[0]),
                "award_count": int(r[1]),
                "total_const_2026": float(r[2] or 0.0),
                "methods": str(r[3]),
            }
            for r in conn.execute(
                f"""
                SELECT resolved_recipient_name,
                       COUNT(*) AS cnt,
                       ROUND(SUM(net_obligated_const_2026), 2) AS tot26,
                       STRING_AGG(DISTINCT unmask_method, ', ' ORDER BY unmask_method) AS methods
                FROM read_parquet('{_esc(out_parquet)}')
                WHERE unmask_method <> 'STILL_REDACTED' AND resolved_recipient_name IS NOT NULL
                GROUP BY 1
                ORDER BY 3 DESC
                LIMIT 25
                """
            ).fetchall()
        ]

        foia_rows = conn.execute(
            f"""
            WITH masked AS ({' UNION ALL '.join(awd_parts)}),
            unm AS (SELECT generated_unique_award_id, unmask_method FROM read_parquet('{_esc(out_parquet)}'))
            SELECT m.generated_unique_award_id, m.norm_award_code, m.awarding_agency_code,
                   m.redacted_bucket, m.pop_country_code, m.min_fiscal_year, m.max_fiscal_year,
                   ROUND(m.net_obligated_const_2026, 2) AS net_obligated_const_2026,
                   LEFT(COALESCE(m.award_description, ''), 180) AS award_description
            FROM masked m
            LEFT JOIN unm u USING (generated_unique_award_id)
            WHERE COALESCE(u.unmask_method, 'STILL_REDACTED') = 'STILL_REDACTED'
              AND m.net_obligated_const_2026 >= 10000000
            ORDER BY m.net_obligated_const_2026 DESC
            """
        ).fetchall()

    foia_csv = ARTIFACTS_DIR / "reports" / "foia_priority_redacted_10m.csv"
    foia_csv.parent.mkdir(parents=True, exist_ok=True)
    with foia_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "generated_unique_award_id",
                "norm_award_code",
                "awarding_agency_code",
                "redacted_bucket",
                "pop_country_code",
                "min_fiscal_year",
                "max_fiscal_year",
                "net_obligated_const_2026",
                "award_description",
            ]
        )
        w.writerows(foia_rows)

    foia_remaining = (len(foia_rows), round(sum(float(r[7] or 0.0) for r in foia_rows), 2))
    total_unmasked_awards = sum(b["award_count"] for b in breakdown if b["method"] != "STILL_REDACTED")
    total_unmasked_usd = round(sum(b["total_const_2026"] for b in breakdown if b["method"] != "STILL_REDACTED"), 2)
    total_redacted_awards = sum(b["award_count"] for b in breakdown)
    total_redacted_usd = round(sum(b["total_const_2026"] for b in breakdown), 2)

    summary = {
        "total_redacted_awards": total_redacted_awards,
        "total_redacted_const_2026_usd": total_redacted_usd,
        "total_unmasked_awards": total_unmasked_awards,
        "total_unmasked_const_2026_usd": total_unmasked_usd,
        "unmasked_dollar_share_pct": round(100.0 * total_unmasked_usd / total_redacted_usd, 2) if total_redacted_usd > 0 else 0.0,
        "still_redacted_major_10m_plus_awards": int(foia_remaining[0] or 0),
        "still_redacted_major_10m_plus_usd": float(foia_remaining[1] or 0.0),
        "by_bucket_and_method": breakdown,
        "top_unmasked_recipients": top_partners,
        "output_parquet": str(out_parquet),
        "foia_priority_csv": str(foia_csv),
    }
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    res = build_redacted_award_unmasking()
    print(
        f"Unmasked {res['total_unmasked_awards']:,} of {res['total_redacted_awards']:,} redacted awards "
        f"(${res['total_unmasked_const_2026_usd'] / 1e9:.2f}B / ${res['total_redacted_const_2026_usd'] / 1e9:.2f}B = "
        f"{res['unmasked_dollar_share_pct']:.1f}%) | Remaining >=$10M FOIA queue: "
        f"{res['still_redacted_major_10m_plus_awards']} awards (${res['still_redacted_major_10m_plus_usd'] / 1e9:.2f}B)"
    )
    for row in res["by_bucket_and_method"]:
        print(f"  {row['redacted_bucket']:32s} | {row['method']:36s} | {row['award_count']:7,d} | ${row['total_const_2026'] / 1e9:6.2f}B")
    print("\nTop 20 Unmasked Recipients:")
    for tp in res["top_unmasked_recipients"][:20]:
        print(f"  ${tp['total_const_2026'] / 1e9:6.2f}B ({tp['award_count']:4d} awards) | {tp['resolved_recipient_name']} [{tp['methods']}]")


if __name__ == "__main__":
    main()
