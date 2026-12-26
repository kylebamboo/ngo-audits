"""Archive-wide Board & C-Suite People Cross-Section Engine (Stage 1C Local-Fenced).

Extracts every Board Member, Trustee, C-Suite Executive, and Corporate Officer across
all 7 local ledgers:
  1. IRS Form 990 Part VII-A (`irs990_schedules_part7.parquet` — 4.05M rows, 31.6K NGOs)
  2. IRS Form 990 Schedule L (`irs990_schedules_l.parquet` — related-party deals)
  3. USAspending FFATA Top-5 Contractor Officers (`usaspending_prime`, officers 1..5)
  4. State Corporate Registry Officers (`state_registries/state_entity_officers.parquet`)
  5. SEC Form 4 Corporate Insiders (`sec_edgar/sec_form4_insider_trades.parquet`)
  6. OPM Plum Book Political Appointees (`stage1c/opm_plum_book.parquet`)
  7. Congress & Wikipedia/Wikidata POIs (`stage1c/poi_nodes.parquet`, `congress_committees.parquet`)

Enforces strict name normalization + middle-initial homonym guarding and writes
exclusively inside `data/parquet/stage1c/` (protected by the 4-way HF export fence):
  - `data/parquet/stage1c/people_org_roles.parquet`
  - `data/parquet/stage1c/people_power_connectors.parquet`
  - `data/parquet/stage1c/people_cross_section_summary.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _clean_name_sql(col: str) -> str:
    """Normalize a raw person name into clean uppercase alpha tokens (stripping honorifics/credentials/nicknames)."""
    s = f"UPPER(COALESCE(CAST({col} AS VARCHAR), ''))"
    # Strip parenthetical or quoted nicknames like 'JEFFREY (JEFF) A MILLER'
    s = f"REGEXP_REPLACE({s}, '\\([^)]*\\)|\"[^\"]*\"', ' ', 'g')"
    # Preserve O'Connor / D'Angelo as single surname tokens before stripping punctuation
    s = f"REGEXP_REPLACE({s}, '\\b([OD])[''’]([A-Z])', '\\1\\2', 'g')"
    # Handle 'LAST, FIRST' inversion if comma appears before a non-suffix token
    s = (
        f"CASE WHEN INSTR({s}, ',') > 1 "
        f"AND NOT REGEXP_MATCHES(TRIM(SPLIT_PART({s}, ',', 2)), '^(JR|SR|II|III|IV|PHD|MD|JD|CPA|ESQ|MBA|RN|MPH|MPA|DDS|DO|RET)\\.?$') "
        f"THEN TRIM(SPLIT_PART({s}, ',', 2)) || ' ' || TRIM(SPLIT_PART({s}, ',', 1)) "
        f"ELSE {s} END"
    )
    s = f"REGEXP_REPLACE({s}, '[^A-Z ]', ' ', 'g')"
    s = f"TRIM(REGEXP_REPLACE({s}, '\\s+', ' ', 'g'))"
    # Strip up to two leading titles/honorifics
    titles = r"^(MR|MS|MRS|MISS|DR|HON|AMB|AMBASSADOR|GEN|GENERAL|COL|REV|PROF|SEN|REP|GOV|SIR|LADY|THE HONORABLE)\s+"
    s = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE({s}, '{titles}', ''), '{titles}', ''))"
    # Strip trailing date/tenure annotations that 990 preparers sometimes append to PersonNm
    # (e.g., 'MARGARET CROTTY THRU 06/2023', 'JOHN DOE RESIGNED 12/21', 'JANE SMITH AS OF 1/20')
    s = f"REGEXP_REPLACE({s}, '\\s+(THRU|THROUGH|UNTIL|RESIGNED|RETIRED|TERM|TERMINATED|DECEASED|FORMER|AS OF|EFF|EFFECTIVE|FROM|STARTED|LEFT|SEE NOTE|SEE SCH).*$', '', 'g')"
    # Strip up to two trailing credentials/suffixes
    suffixes = r"\s+(PHD|PH D|MD|M D|JD|J D|CPA|ESQ|MBA|RN|MPH|MPA|DDS|DO|DVM|CFA|CFP|JR|SR|II|III|IV|V|RET|USN|USA|USAF|PE|FACHE|FACS|FAAN|MSW|LCSW|EDD|PSY D|PSYD)$"
    s = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE({s}, '{suffixes}', ''), '{suffixes}', ''))"
    return f"TRIM(REGEXP_REPLACE({s}, '\\s+', ' ', 'g'))"


_NON_PERSON_RE = (
    r"\b(LLC|LLP|INC|CORP|CORPORATION|COMPANY|FOUNDATION|TRUST|TRUSTEES|BANK|PARTNERS|GROUP|ASSOC|ASSOCIATION|"
    r"UNIVERSITY|COLLEGE|INSTITUTE|COUNCIL|COMMITTEE|BOARD|DIRECTORS|VACANT|REDACTED|UNKNOWN|NONE|VARIOUS|"
    r"SEE SCHEDULE|SCHEDULE O|NOT APPLICABLE|SERVICES|HOLDINGS|MANAGEMENT|CAPITAL|VENTURES|SYSTEMS|SOLUTIONS|"
    r"ENTERPRISES|CONSULTING|INTERNATIONAL|NATIONAL|GLOBAL|AMERICA|AMERICAN|CENTER|HOSPITAL|HEALTH|CLINIC|"
    r"CHURCH|MINISTRIES|SOCIETY|FEDERATION|NETWORK|COALITION|ALLIANCE|PROJECT|PROGRAM|FUND|AGENCY|DEPARTMENT|"
    r"GOVERNMENT|SECRETARY|TREASURER|PRESIDENT|DIRECTOR|CHAIRMAN|OFFICER|MEMBER|AGENT|REGISTERED)\b"
)


def _role_tier_sql(title_col: str) -> str:
    u = f"UPPER(COALESCE({title_col}, ''))"
    return (
        f"CASE "
        f"WHEN REGEXP_MATCHES({u}, '\\b(CEO|CHIEF|PRESIDENT|PRES|CFO|COO|CTO|CIO|CDO|CPO|EVP|SVP|VP|VICE PRES|EXECUTIVE DIR|EXEC DIR|MANAGING DIR|GENERAL COUNSEL|COMPTROLLER|CONTROLLER)\\b') "
        f"     AND NOT REGEXP_MATCHES({u}, '\\b(PAST|FORMER|EMERITUS)\\b') THEN 'C_SUITE' "
        f"WHEN REGEXP_MATCHES({u}, '\\b(CHAIR|BOARD|DIRECTOR|TRUSTEE|SECRETARY|TREASURER|GOVERNOR|MEMBER|REGENT|FELLOW|PAST|FORMER|EMERITUS)\\b') THEN 'BOARD' "
        f"ELSE 'KEY_STAFF' END"
    )


def build_people_cross_section(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build archive-wide Board & C-Suite roles and cross-sector connector tables inside stage1c/."""
    stage1c_dir = out_dir or (parquet_root / "stage1c")
    stage1c_dir.mkdir(parents=True, exist_ok=True)

    roles_out = stage1c_dir / "people_org_roles.parquet"
    connectors_out = stage1c_dir / "people_power_connectors.parquet"
    summary_out = stage1c_dir / "people_cross_section_summary.json"

    p7_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
    sl_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_l.parquet"))
    prime_files = list((parquet_root / "usaspending_prime").glob("**/*.parquet"))
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    state_off_p = parquet_root / "state_registries" / "state_entity_officers.parquet"
    sec_f4_p = parquet_root / "sec_edgar" / "sec_form4_insider_trades.parquet"
    plum_p = parquet_root / "stage1c" / "opm_plum_book.parquet"
    poi_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    cong_p = parquet_root / "stage1c" / "congress_committees.parquet"
    lda_p = parquet_root / "stage1c" / "senate_lda_foreign_aid_lobbyists_1999_2026.parquet"
    wiki_hist_p = parquet_root / "stage1c" / "wikidata_historical_leadership_1946_2026.parquet"
    fec_hl_p = parquet_root / "stage1c" / "fec_person_highlights.parquet"

    if not p7_files:
        raise FileNotFoundError("No irs990_schedules_part7.parquet files found.")

    p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
    sl_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_l.parquet")
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")

    # Compute federal USAID/State/DFC exposure per EIN so we know which NGOs are aid-funded
    ein_aid_sql = (
        f"""
        WITH awds AS (
            SELECT upper(recipient_uei) AS uei, CAST(net_obligated_const_2026 AS DOUBLE) AS ob26
            FROM read_parquet('{_esc(sa_p)}')
            WHERE recipient_uei IS NOT NULL AND recipient_uei <> ''
            UNION ALL
            SELECT upper(recipient_uei) AS uei, CAST(net_obligated_const_2026 AS DOUBLE) AS ob26
            FROM read_parquet('{_esc(ch_p)}')
            WHERE recipient_uei IS NOT NULL AND recipient_uei <> ''
        ),
        uei_tot AS (
            SELECT uei, SUM(ob26) AS tot26 FROM awds GROUP BY 1
        )
        SELECT cw.ein, SUM(COALESCE(u.tot26, 0.0)) AS usaid_usd_2026
        FROM (SELECT DISTINCT ein, upper(uei) AS uei FROM read_parquet('{_esc(cw_p)}') WHERE ein IS NOT NULL AND uei IS NOT NULL) cw
        LEFT JOIN uei_tot u USING (uei)
        GROUP BY cw.ein
        """
        if cw_p.exists() and sa_p.exists() and ch_p.exists()
        else "SELECT NULL::VARCHAR AS ein, 0.0::DOUBLE AS usaid_usd_2026 WHERE FALSE"
    )

    bmf_sql = (
        f"""
        SELECT ein, MAX(org_name) AS org_name, MAX(org_state) AS org_state
        FROM (
            SELECT ein, org_name, state AS org_state FROM read_parquet('{_esc(bmf_p)}') WHERE ein IS NOT NULL
            UNION ALL
            SELECT ein, canonical_name_norm AS org_name, NULL::VARCHAR AS org_state
            FROM read_parquet('{_esc(cw_p)}') WHERE ein IS NOT NULL AND canonical_name_norm IS NOT NULL
        )
        GROUP BY ein
        """
        if bmf_p.exists() and cw_p.exists()
        else (
            f"SELECT ein, MAX(org_name) AS org_name, MAX(state) AS org_state FROM read_parquet('{_esc(bmf_p)}') GROUP BY ein"
            if bmf_p.exists()
            else "SELECT NULL::VARCHAR AS ein, NULL::VARCHAR AS org_name, NULL::VARCHAR AS org_state WHERE FALSE"
        )
    )

    # Source 1: IRS Form 990 Part VII-A (4.05M rows -> deduplicated per person x EIN)
    part7_sql = f"""
        SELECT
            'IRS_990_PART7' AS source_ledger,
            'NGO' AS sector,
            {_clean_name_sql('COALESCE(p.person_name_norm, p.person_name)')} AS clean_name,
            p.ein AS org_id,
            COALESCE(b.org_name, p.ein) AS org_name,
            b.org_state AS org_state,
            ARG_MAX(COALESCE(p.title, ''), p.tax_year) AS role_title,
            {_role_tier_sql("ARG_MAX(COALESCE(p.title, ''), p.tax_year)")} AS role_tier,
            MIN(CAST(p.tax_year AS INTEGER)) AS min_year,
            MAX(CAST(p.tax_year AS INTEGER)) AS max_year,
            MAX(CAST(COALESCE(p.reportable_comp_org, 0.0) AS DOUBLE)) AS max_comp_org,
            MAX(CAST(COALESCE(p.reportable_comp_related, 0.0) AS DOUBLE)) AS max_comp_related,
            MAX(CAST(COALESCE(p.avg_hours_per_week, 0.0) AS DOUBLE)) AS max_hours,
            MAX(COALESCE(ea.usaid_usd_2026, 0.0)) AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM read_parquet('{p7_glob}', union_by_name=true) p
        LEFT JOIN bmf b USING (ein)
        LEFT JOIN ein_aid ea USING (ein)
        WHERE COALESCE(p.person_name_norm, p.person_name) IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6
    """

    # Source 2: IRS Form 990 Schedule L (related-party interested persons)
    sched_l_sql = (
        f"""
        SELECT
            'IRS_990_SCHED_L' AS source_ledger,
            'INSIDER_DEAL' AS sector,
            {_clean_name_sql('COALESCE(s.interested_person_norm, s.interested_person)')} AS clean_name,
            s.ein AS org_id,
            COALESCE(b.org_name, s.ein) AS org_name,
            b.org_state AS org_state,
            'Schedule L ' || COALESCE(s.schedule_l_part, '') || ': ' || LEFT(COALESCE(s.relationship_desc, 'Interested Person'), 55) AS role_title,
            'INSIDER' AS role_tier,
            MIN(CAST(s.tax_year AS INTEGER)) AS min_year,
            MAX(CAST(s.tax_year AS INTEGER)) AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            MAX(COALESCE(ea.usaid_usd_2026, 0.0)) AS org_usaid_usd_2026,
            SUM(CAST(COALESCE(s.transaction_amount, 0.0) AS DOUBLE)) AS related_deal_usd
        FROM read_parquet('{sl_glob}', union_by_name=true) s
        LEFT JOIN bmf b USING (ein)
        LEFT JOIN ein_aid ea USING (ein)
        WHERE COALESCE(s.interested_person_norm, s.interested_person) IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6, 7
        """
        if sl_files
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 3: USAspending FFATA Top-5 For-Profit/Contractor Officers (officers 1..5)
    ffata_unions = [
        f"""
        SELECT recipient_uei, recipient_name_norm, recipient_state_code,
               highly_compensated_officer_{i}_name AS off_name,
               CAST(COALESCE(highly_compensated_officer_{i}_amount, 0.0) AS DOUBLE) AS off_amt,
               TRY_CAST(action_date AS DATE) AS act_date
        FROM read_parquet('{prime_glob}', union_by_name=true)
        WHERE highly_compensated_officer_{i}_name IS NOT NULL
          AND LENGTH(TRIM(highly_compensated_officer_{i}_name)) >= 5
          AND REGEXP_MATCHES(TRIM(highly_compensated_officer_{i}_name), '^[A-Za-z .,'']+$')
        """
        for i in range(1, 6)
    ]
    ffata_sql = (
        f"""
        SELECT
            'USASPENDING_FFATA' AS source_ledger,
            'CONTRACTOR' AS sector,
            {_clean_name_sql('f.off_name')} AS clean_name,
            COALESCE(NULLIF(f.recipient_uei, ''), f.recipient_name_norm) AS org_id,
            f.recipient_name_norm AS org_name,
            MAX(f.recipient_state_code) AS org_state,
            'FFATA Top-5 Executive' AS role_title,
            'C_SUITE' AS role_tier,
            MIN(CAST(EXTRACT(YEAR FROM f.act_date) AS INTEGER)) AS min_year,
            MAX(CAST(EXTRACT(YEAR FROM f.act_date) AS INTEGER)) AS max_year,
            MAX(f.off_amt) AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM ({' UNION ALL '.join(ffata_unions)}) f
        WHERE f.recipient_name_norm IS NOT NULL AND f.recipient_name_norm <> ''
        GROUP BY 1, 2, 3, 4, 5
        """
        if prime_files
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 4: State Corporate Registry Officers (local-fenced)
    state_sql = (
        f"""
        SELECT
            'STATE_CORP_OFFICER' AS source_ledger,
            'COMPANY' AS sector,
            {_clean_name_sql('COALESCE(person_or_agent_name_norm, person_or_agent_name)')} AS clean_name,
            state || ':' || COALESCE(entity_id, entity_name_norm) AS org_id,
            COALESCE(entity_name, entity_name_norm) AS org_name,
            state AS org_state,
            COALESCE(role, 'Corporate Officer / Agent') AS role_title,
            'CORP_OFFICER' AS role_tier,
            NULL::INTEGER AS min_year,
            NULL::INTEGER AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM read_parquet('{_esc(state_off_p)}')
        WHERE COALESCE(person_or_agent_name_norm, person_or_agent_name) IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6, 7
        """
        if state_off_p.exists()
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 5: SEC Form 4 Corporate Insiders
    sec_sql = (
        f"""
        SELECT
            'SEC_FORM4_INSIDER' AS source_ledger,
            'PUBLIC_COMPANY' AS sector,
            {_clean_name_sql('COALESCE(insider_name_norm, insider_name)')} AS clean_name,
            COALESCE(ticker, cik) AS org_id,
            COALESCE(ticker, cik) || ' (SEC CIK ' || cik || ')' AS org_name,
            NULL::VARCHAR AS org_state,
            'SEC Form 4 Insider' AS role_title,
            'C_SUITE' AS role_tier,
            MIN(CAST(EXTRACT(YEAR FROM TRY_CAST(filing_date AS DATE)) AS INTEGER)) AS min_year,
            MAX(CAST(EXTRACT(YEAR FROM TRY_CAST(filing_date AS DATE)) AS INTEGER)) AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM read_parquet('{_esc(sec_f4_p)}')
        WHERE COALESCE(insider_name_norm, insider_name) IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5
        """
        if sec_f4_p.exists()
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 6: OPM Plum Book Political Appointees (local-fenced Stage 1C)
    plum_sql = (
        f"""
        SELECT
            'OPM_PLUM_BOOK' AS source_ledger,
            'GOVERNMENT' AS sector,
            {_clean_name_sql('COALESCE(person_name_norm, person_name_raw)')} AS clean_name,
            COALESCE(agency_name, 'FEDERAL_GOV') AS org_id,
            COALESCE(agency_name, 'U.S. Government') || COALESCE(' — ' || NULLIF(organization_name, ''), '') AS org_name,
            state AS org_state,
            COALESCE(position_title, 'Political Appointee') AS role_title,
            'GOV_APPOINTEE' AS role_tier,
            NULL::INTEGER AS min_year,
            NULL::INTEGER AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM read_parquet('{_esc(plum_p)}')
        WHERE COALESCE(person_name_norm, person_name_raw) IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6, 7
        """
        if plum_p.exists()
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 7: Congress & Wikipedia/Wikidata POIs (local-fenced Stage 1C)
    poi_parts = []
    if cong_p.exists():
        poi_parts.append(
            f"""
            SELECT
                'CONGRESS_COMMITTEE' AS source_ledger,
                'GOVERNMENT' AS sector,
                {_clean_name_sql('full_name_norm')} AS clean_name,
                bioguide_id AS org_id,
                'U.S. Congress' AS org_name,
                NULL::VARCHAR AS org_state,
                'Member of Congress' AS role_title,
                'POLITICAL_OFFICIAL' AS role_tier,
                NULL::INTEGER AS min_year,
                NULL::INTEGER AS max_year,
                0.0::DOUBLE AS max_comp_org,
                0.0::DOUBLE AS max_comp_related,
                0.0::DOUBLE AS max_hours,
                0.0::DOUBLE AS org_usaid_usd_2026,
                0.0::DOUBLE AS related_deal_usd
            FROM read_parquet('{_esc(cong_p)}')
            WHERE full_name_norm IS NOT NULL
            GROUP BY 1, 2, 3, 4
            """
        )
    if poi_p.exists():
        poi_parts.append(
            f"""
            SELECT
                'WIKI_POI' AS source_ledger,
                'POLITICAL_POI' AS sector,
                {_clean_name_sql('COALESCE(name_norm, name_raw)')} AS clean_name,
                node_id AS org_id,
                COALESCE(wikipedia_title, name_raw) AS org_name,
                NULL::VARCHAR AS org_state,
                'Public Figure / Wikipedia POI' AS role_title,
                'POLITICAL_OFFICIAL' AS role_tier,
                NULL::INTEGER AS min_year,
                NULL::INTEGER AS max_year,
                0.0::DOUBLE AS max_comp_org,
                0.0::DOUBLE AS max_comp_related,
                0.0::DOUBLE AS max_hours,
                0.0::DOUBLE AS org_usaid_usd_2026,
                0.0::DOUBLE AS related_deal_usd
            FROM read_parquet('{_esc(poi_p)}')
            WHERE node_type = 'PERSON' AND COALESCE(name_norm, name_raw) IS NOT NULL
            GROUP BY 1, 2, 3, 4, 5
            """
        )
    poi_sql = (
        " UNION ALL ".join(poi_parts)
        if poi_parts
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 8: Senate LDA Foreign-Aid & NGO Lobbyists (1999–2026, including former federal covered positions)
    lda_sql = (
        f"""
        SELECT
            'SENATE_LDA_LOBBYIST' AS source_ledger,
            'LOBBYING' AS sector,
            {_clean_name_sql('lobbyist_name')} AS clean_name,
            'LDA:' || UPPER(LEFT(client_name, 48)) AS org_id,
            client_name AS org_name,
            'DC' AS org_state,
            CASE
                WHEN MAX(NULLIF(covered_position, '')) IS NOT NULL
                THEN 'Registered Lobbyist (Ex-Gov: ' || LEFT(MAX(NULLIF(covered_position, '')), 55) || ')'
                ELSE 'Registered Lobbyist (' || LEFT(MAX(registrant_name), 45) || ')'
            END AS role_title,
            'LOBBYIST' AS role_tier,
            MIN(CAST(filing_year AS INTEGER)) AS min_year,
            MAX(CAST(filing_year AS INTEGER)) AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            SUM(CAST(COALESCE(income_usd, 0.0) + COALESCE(expenses_usd, 0.0) AS DOUBLE)) AS related_deal_usd
        FROM read_parquet('{_esc(lda_p)}')
        WHERE lobbyist_name IS NOT NULL AND client_name IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5
        """
        if lda_p.exists()
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    # Source 9: Wikidata Historical Leadership (1946–2026, real humans only)
    wiki_hist_sql = (
        f"""
        SELECT
            'WIKIDATA_HIST_1946' AS source_ledger,
            CASE WHEN role_type = 'GOV_OFFICE' THEN 'GOVERNMENT' ELSE 'NGO_HISTORICAL' END AS sector,
            {_clean_name_sql('person_name')} AS clean_name,
            'WD:' || person_qid || ':' || LEFT(UPPER(org_or_office), 28) AS org_id,
            org_or_office AS org_name,
            NULL::VARCHAR AS org_state,
            CASE WHEN role_type = 'GOV_OFFICE' THEN org_or_office ELSE role_type END AS role_title,
            CASE WHEN role_type = 'GOV_OFFICE' THEN 'POLITICAL_OFFICIAL' ELSE 'C_SUITE' END AS role_tier,
            MIN(CAST(start_year AS INTEGER)) AS min_year,
            MAX(CAST(COALESCE(end_year, start_year) AS INTEGER)) AS max_year,
            0.0::DOUBLE AS max_comp_org,
            0.0::DOUBLE AS max_comp_related,
            0.0::DOUBLE AS max_hours,
            0.0::DOUBLE AS org_usaid_usd_2026,
            0.0::DOUBLE AS related_deal_usd
        FROM read_parquet('{_esc(wiki_hist_p)}')
        WHERE person_name IS NOT NULL AND org_or_office IS NOT NULL
        GROUP BY 1, 2, 3, 4, 5, 6, 7, 8
        """
        if wiki_hist_p.exists()
        else "SELECT NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::INTEGER, NULL::INTEGER, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE, 0.0::DOUBLE WHERE FALSE"
    )

    roles_sql = f"""
    WITH bmf AS ({bmf_sql}),
    ein_aid AS ({ein_aid_sql}),
    raw_roles AS (
        {part7_sql}
        UNION ALL
        {sched_l_sql}
        UNION ALL
        {ffata_sql}
        UNION ALL
        {state_sql}
        UNION ALL
        {sec_sql}
        UNION ALL
        {plum_sql}
        UNION ALL
        {poi_sql}
        UNION ALL
        {lda_sql}
        UNION ALL
        {wiki_hist_sql}
    ),
    tokenized AS (
        SELECT *,
               STRING_SPLIT(clean_name, ' ') AS toks
        FROM raw_roles
        WHERE clean_name IS NOT NULL
          AND LENGTH(clean_name) >= 5
          AND NOT REGEXP_MATCHES(clean_name, '{_NON_PERSON_RE}')
    ),
    parsed AS (
        SELECT
            source_ledger,
            sector,
            clean_name,
            toks[1] AS first_name,
            toks[ARRAY_LENGTH(toks)] AS last_name,
            CASE WHEN ARRAY_LENGTH(toks) >= 3 THEN LEFT(toks[2], 1) ELSE NULL END AS middle_initial,
            toks[1] || ' ' || toks[ARRAY_LENGTH(toks)] AS fl_key,
            org_id,
            org_name,
            org_state,
            role_title,
            role_tier,
            min_year,
            max_year,
            max_comp_org,
            max_comp_related,
            max_hours,
            org_usaid_usd_2026,
            related_deal_usd
        FROM tokenized
        WHERE ARRAY_LENGTH(toks) >= 2
          AND LENGTH(toks[1]) >= 2
          AND LENGTH(toks[ARRAY_LENGTH(toks)]) >= 2
    ),
    -- Collapse same person x same org x same source when one row had a middle initial and another did not
    merged_org AS (
        SELECT
            fl_key,
            -- Keep middle initial only when consistent within this org
            CASE WHEN COUNT(DISTINCT middle_initial) = 1 THEN MAX(middle_initial) ELSE NULL END AS middle_initial,
            ARG_MAX(clean_name, LENGTH(clean_name)) AS canonical_name,
            source_ledger,
            sector,
            org_id,
            MAX(org_name) AS org_name,
            MAX(org_state) AS org_state,
            ARG_MAX(role_title, COALESCE(max_year, 0)) AS role_title,
            ARG_MAX(role_tier, CASE role_tier WHEN 'C_SUITE' THEN 3 WHEN 'BOARD' THEN 2 ELSE 1 END) AS role_tier,
            MIN(min_year) AS min_year,
            MAX(max_year) AS max_year,
            MAX(max_comp_org) AS max_comp_org,
            MAX(max_comp_related) AS max_comp_related,
            MAX(max_hours) AS max_hours,
            MAX(org_usaid_usd_2026) AS org_usaid_usd_2026,
            SUM(related_deal_usd) AS related_deal_usd
        FROM parsed
        GROUP BY fl_key, source_ledger, sector, org_id
    )
    SELECT * FROM merged_org
    """

    with memory_duckdb() as conn:
        write_sorted_zstd_parquet(
            conn,
            roles_sql,
            roles_out,
            order_by="fl_key, source_ledger, org_id",
        )

        # Build connected-the-dots rollup: 1 row per disambiguated (fl_key, resolved_mi)
        # Strict Homonym Guard:
        #   - Group by (fl_key, COALESCE(middle_initial, '')) when multiple distinct middle initials exist
        #     under the same fl_key (so ROBERT M DAVIS and ROBERT W DAVIS NEVER merge!).
        #   - Flag common names (>15 distinct NGOs on bare fl_key without middle initial).
        connectors_sql = f"""
        WITH roles AS (SELECT * FROM read_parquet('{_esc(roles_out)}')),
        fl_mi_cnt AS (
            SELECT fl_key,
                   COUNT(DISTINCT middle_initial) AS distinct_mis,
                   COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' THEN org_id END) AS bare_ngo_cnt
            FROM roles
            GROUP BY fl_key
        ),
        keyed AS (
            SELECT
                r.*,
                CASE
                    WHEN f.distinct_mis > 1 THEN r.fl_key || '|' || COALESCE(r.middle_initial, '?')
                    ELSE r.fl_key
                END AS person_key,
                (f.bare_ngo_cnt > 15 AND r.middle_initial IS NULL) AS is_common_name_risk
            FROM roles r
            JOIN fl_mi_cnt f USING (fl_key)
        ),
        rolled AS (
            SELECT
                person_key,
                MAX(fl_key) AS fl_key,
                MAX(middle_initial) AS middle_initial,
                ARG_MAX(canonical_name, LENGTH(canonical_name)) AS canonical_name,
                BOOL_OR(is_common_name_risk) AS is_common_name_risk,
                COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' THEN org_id END) AS ngo_count,
                COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' AND org_usaid_usd_2026 >= 1000000 THEN org_id END) AS usaid_ngo_count,
                COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' AND role_tier = 'C_SUITE' THEN org_id END) AS ngo_c_suite_count,
                COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' AND role_tier = 'BOARD' THEN org_id END) AS ngo_board_count,
                SUM(CASE WHEN source_ledger = 'IRS_990_PART7' THEN org_usaid_usd_2026 ELSE 0.0 END) AS combined_usaid_exposure_2026,
                MAX(max_comp_org) AS max_annual_comp_usd,
                MIN(min_year) AS min_year,
                MAX(max_year) AS max_year,
                COUNT(DISTINCT CASE WHEN source_ledger IN ('USASPENDING_FFATA', 'STATE_CORP_OFFICER', 'SEC_FORM4_INSIDER') THEN org_id END) AS company_count,
                COUNT(DISTINCT CASE WHEN source_ledger = 'IRS_990_SCHED_L' THEN org_id END) AS sched_l_org_count,
                SUM(related_deal_usd) AS sched_l_total_usd,
                COUNT(DISTINCT CASE WHEN source_ledger IN ('OPM_PLUM_BOOK', 'CONGRESS_COMMITTEE', 'WIKI_POI', 'WIKIDATA_HIST_1946') THEN source_ledger || ':' || org_id END) AS gov_tie_count,
                COUNT(DISTINCT CASE WHEN source_ledger = 'SENATE_LDA_LOBBYIST' THEN org_id END) AS lobby_client_count,
                COUNT(DISTINCT source_ledger) AS distinct_ledger_count,
                LEFT(STRING_AGG(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' AND org_usaid_usd_2026 >= 1000000 THEN org_name || ' (' || role_title || ')' END, ' | '), 320) AS usaid_ngos_summary,
                LEFT(STRING_AGG(DISTINCT CASE WHEN source_ledger = 'IRS_990_PART7' THEN org_name END, ' | '), 320) AS all_ngos_summary,
                LEFT(STRING_AGG(DISTINCT CASE WHEN source_ledger IN ('USASPENDING_FFATA', 'STATE_CORP_OFFICER', 'SEC_FORM4_INSIDER') THEN org_name || ' [' || source_ledger || ']' END, ' | '), 260) AS companies_summary,
                LEFT(STRING_AGG(DISTINCT CASE WHEN source_ledger IN ('OPM_PLUM_BOOK', 'CONGRESS_COMMITTEE', 'WIKI_POI', 'WIKIDATA_HIST_1946') THEN org_name || ' (' || role_title || ')' END, ' | '), 260) AS gov_summary,
                LEFT(STRING_AGG(DISTINCT CASE WHEN source_ledger = 'SENATE_LDA_LOBBYIST' THEN org_name || ' (' || role_title || ')' END, ' | '), 260) AS lobby_summary
            FROM keyed
            GROUP BY person_key
        ),
        fec_hl AS (
            """ + (
            f"""
            SELECT
                fl_key,
                middle_initial AS fec_mi,
                match_confidence AS fec_match_confidence,
                min_cycle AS fec_min_cycle,
                max_cycle AS fec_max_cycle,
                total_given_usd AS fec_total_usd,
                dem_usd AS fec_dem_usd,
                rep_usd AS fec_rep_usd,
                party_lean AS fec_party_lean,
                super_pac_usd AS fec_super_pac_usd,
                super_pac_count AS fec_super_pac_count,
                pac_usd AS fec_pac_usd,
                pac_count AS fec_pac_count,
                super_pac_names AS fec_super_pac_names,
                top_pacs_summary AS fec_top_pacs,
                top_recipients_summary AS fec_top_recipients
            FROM read_parquet('{_esc(fec_hl_p)}')
            """
            if fec_hl_p.exists()
            else """
            SELECT NULL::VARCHAR AS fl_key, NULL::VARCHAR AS fec_mi, NULL::VARCHAR AS fec_match_confidence,
                   NULL::INTEGER AS fec_min_cycle, NULL::INTEGER AS fec_max_cycle, 0.0::DOUBLE AS fec_total_usd,
                   0.0::DOUBLE AS fec_dem_usd, 0.0::DOUBLE AS fec_rep_usd, NULL::VARCHAR AS fec_party_lean,
                   0.0::DOUBLE AS fec_super_pac_usd, 0::BIGINT AS fec_super_pac_count,
                   0.0::DOUBLE AS fec_pac_usd, 0::BIGINT AS fec_pac_count,
                   NULL::VARCHAR AS fec_super_pac_names, NULL::VARCHAR AS fec_top_pacs,
                   NULL::VARCHAR AS fec_top_recipients
            WHERE FALSE
            """
        ) + """
        ),
        fec_best AS (
            -- Match each disambiguated connector to the compatible FEC highlight row (rejecting conflicting middle initials)
            SELECT
                r.person_key,
                ARG_MAX(f.fec_match_confidence, COALESCE(f.fec_total_usd, 0.0)) AS fec_match_confidence,
                MIN(f.fec_min_cycle) AS fec_min_cycle,
                MAX(f.fec_max_cycle) AS fec_max_cycle,
                MAX(f.fec_total_usd) AS fec_total_usd,
                MAX(f.fec_dem_usd) AS fec_dem_usd,
                MAX(f.fec_rep_usd) AS fec_rep_usd,
                ARG_MAX(f.fec_party_lean, COALESCE(f.fec_total_usd, 0.0)) AS fec_party_lean,
                MAX(f.fec_super_pac_usd) AS fec_super_pac_usd,
                MAX(f.fec_super_pac_count) AS fec_super_pac_count,
                MAX(f.fec_pac_usd) AS fec_pac_usd,
                MAX(f.fec_pac_count) AS fec_pac_count,
                ARG_MAX(f.fec_super_pac_names, COALESCE(f.fec_super_pac_usd, 0.0)) AS fec_super_pac_names,
                ARG_MAX(f.fec_top_pacs, COALESCE(f.fec_pac_usd, 0.0)) AS fec_top_pacs,
                ARG_MAX(f.fec_top_recipients, COALESCE(f.fec_total_usd, 0.0)) AS fec_top_recipients
            FROM rolled r
            JOIN fec_hl f
              ON r.fl_key = f.fl_key
             AND NOT (r.middle_initial IS NOT NULL AND f.fec_mi IS NOT NULL AND r.middle_initial <> f.fec_mi)
            GROUP BY r.person_key
        )
        SELECT
               r.*,
               fb.fec_match_confidence,
               fb.fec_min_cycle,
               fb.fec_max_cycle,
               COALESCE(fb.fec_total_usd, 0.0) AS fec_total_usd,
               COALESCE(fb.fec_dem_usd, 0.0) AS fec_dem_usd,
               COALESCE(fb.fec_rep_usd, 0.0) AS fec_rep_usd,
               fb.fec_party_lean,
               COALESCE(fb.fec_super_pac_usd, 0.0) AS fec_super_pac_usd,
               COALESCE(fb.fec_super_pac_count, 0) AS fec_super_pac_count,
               COALESCE(fb.fec_pac_usd, 0.0) AS fec_pac_usd,
               COALESCE(fb.fec_pac_count, 0) AS fec_pac_count,
               fb.fec_super_pac_names,
               fb.fec_top_pacs,
               fb.fec_top_recipients,
               (
                   (r.usaid_ngo_count * 12.0)
                   + (LEAST(r.ngo_count, 10) * 1.5)
                   + (CASE WHEN r.usaid_ngo_count >= 1 AND r.company_count >= 1 THEN 20.0 ELSE 0.0 END)
                   + (CASE WHEN r.usaid_ngo_count >= 1 AND r.gov_tie_count >= 1 THEN 18.0 ELSE 0.0 END)
                   + (CASE WHEN r.usaid_ngo_count >= 1 AND r.lobby_client_count >= 1 THEN 18.0 ELSE 0.0 END)
                   + (CASE WHEN r.usaid_ngo_count >= 1 AND r.sched_l_org_count >= 1 THEN 16.0 ELSE 0.0 END)
                   + (CASE WHEN r.ngo_c_suite_count >= 2 THEN 10.0 ELSE 0.0 END)
                   + (CASE WHEN r.max_annual_comp_usd >= 200000 THEN 5.0 ELSE 0.0 END)
                   + (CASE WHEN COALESCE(fb.fec_super_pac_usd, 0.0) >= 5000 THEN 8.0 WHEN COALESCE(fb.fec_total_usd, 0.0) >= 10000 THEN 4.0 ELSE 0.0 END)
               ) AS cross_sector_score
        FROM rolled r
        LEFT JOIN fec_best fb USING (person_key)
        WHERE NOT r.is_common_name_risk
          AND (
              r.usaid_ngo_count >= 2
              OR (r.usaid_ngo_count >= 1 AND (r.company_count >= 1 OR r.gov_tie_count >= 1 OR r.sched_l_org_count >= 1 OR r.lobby_client_count >= 1))
              OR (r.ngo_count >= 3 AND r.company_count >= 1)
              OR (r.ngo_count >= 2 AND (r.gov_tie_count >= 1 OR r.lobby_client_count >= 1))
              OR (r.lobby_client_count >= 1 AND (r.gov_tie_count >= 1 OR r.company_count >= 1))
          )
        """
        write_sorted_zstd_parquet(
            conn,
            connectors_sql,
            connectors_out,
            order_by="cross_sector_score DESC, combined_usaid_exposure_2026 DESC NULLS LAST",
        )

        # Gather summary stats
        role_stats = conn.execute(
            f"""
            SELECT source_ledger, COUNT(*) AS role_rows, COUNT(DISTINCT fl_key) AS unique_people, COUNT(DISTINCT org_id) AS unique_orgs
            FROM read_parquet('{_esc(roles_out)}')
            GROUP BY 1 ORDER BY 2 DESC
            """
        ).fetchall()

        conn_stats = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_connectors,
                SUM(CASE WHEN usaid_ngo_count >= 2 THEN 1 ELSE 0 END) AS multi_usaid_ngo_people,
                SUM(CASE WHEN usaid_ngo_count >= 1 AND company_count >= 1 THEN 1 ELSE 0 END) AS usaid_to_company_bridges,
                SUM(CASE WHEN usaid_ngo_count >= 1 AND gov_tie_count >= 1 THEN 1 ELSE 0 END) AS usaid_to_gov_bridges,
                SUM(CASE WHEN usaid_ngo_count >= 1 AND sched_l_org_count >= 1 THEN 1 ELSE 0 END) AS usaid_with_sched_l
            FROM read_parquet('{_esc(connectors_out)}')
            """
        ).fetchone()

        top_connectors = [
            {
                "canonical_name": str(r[0]),
                "usaid_ngo_count": int(r[1]),
                "ngo_count": int(r[2]),
                "company_count": int(r[3]),
                "gov_tie_count": int(r[4]),
                "sched_l_org_count": int(r[5]),
                "max_annual_comp_usd": float(r[6] or 0.0),
                "combined_usaid_exposure_2026": float(r[7] or 0.0),
                "cross_sector_score": round(float(r[8] or 0.0), 1),
                "usaid_ngos_summary": r[9],
                "companies_summary": r[10],
                "gov_summary": r[11],
            }
            for r in conn.execute(
                f"""
                SELECT canonical_name, usaid_ngo_count, ngo_count, company_count, gov_tie_count,
                       sched_l_org_count, max_annual_comp_usd, combined_usaid_exposure_2026,
                       cross_sector_score, usaid_ngos_summary, companies_summary, gov_summary
                FROM read_parquet('{_esc(connectors_out)}')
                ORDER BY cross_sector_score DESC, combined_usaid_exposure_2026 DESC
                LIMIT 25
                """
            ).fetchall()
        ]

    summary = {
        "by_source_ledger": [
            {"source_ledger": str(r[0]), "role_rows": int(r[1]), "unique_people": int(r[2]), "unique_orgs": int(r[3])}
            for r in role_stats
        ],
        "connectors_total": int(conn_stats[0] or 0),
        "multi_usaid_ngo_people": int(conn_stats[1] or 0),
        "usaid_to_company_bridges": int(conn_stats[2] or 0),
        "usaid_to_gov_bridges": int(conn_stats[3] or 0),
        "usaid_with_sched_l": int(conn_stats[4] or 0),
        "top_connectors": top_connectors,
        "roles_parquet": str(roles_out),
        "connectors_parquet": str(connectors_out),
    }
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    res = build_people_cross_section()
    print("=== People Cross-Section Cut (Local Stage 1C) ===")
    for row in res["by_source_ledger"]:
        print(f"  {row['source_ledger']:22s} | {row['role_rows']:9,d} roles | {row['unique_people']:8,d} people | {row['unique_orgs']:6,d} orgs")
    print(
        f"\nConnected-the-Dots Connectors: {res['connectors_total']:,} | "
        f"Multi-USAID NGO={res['multi_usaid_ngo_people']:,} | "
        f"USAID<->Company={res['usaid_to_company_bridges']:,} | "
        f"USAID<->Gov/POI={res['usaid_to_gov_bridges']:,} | "
        f"USAID+SchedL={res['usaid_with_sched_l']:,}"
    )
    print("\nTop 15 Cross-Sector Board & C-Suite Connectors:")
    for tc in res["top_connectors"][:15]:
        print(
            f"  [{tc['cross_sector_score']:5.1f}] {tc['canonical_name']:26s} | "
            f"USAID_NGOs={tc['usaid_ngo_count']} AllNGOs={tc['ngo_count']} Co={tc['company_count']} Gov={tc['gov_tie_count']} SL={tc['sched_l_org_count']} "
            f"| Aid=${tc['combined_usaid_exposure_2026']/1e9:.2f}B | {str(tc['usaid_ngos_summary'] or '')[:80]}"
        )


if __name__ == "__main__":
    main()
