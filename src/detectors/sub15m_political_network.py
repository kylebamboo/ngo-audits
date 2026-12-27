"""Sub-$15M Politically Connected & Multi-NGO Interlock Detector (`sub15m_political_network`).

Surfaces small and mid-sized U.S. nonprofits (`$250K <= aid_2026 <= $15M`, `max_990_rev <= $25M`,
excluding universities and hospitals) that combine:
  1. Verified public-record political / revolving-door roles (Congress Bio/Committees, OPM Plum Book,
     Senate LDA foreign-aid lobbyists, Wikidata historical leadership) OR dense multi-NGO board/C-suite
     interlocks (`>= 3` NGOs), AND
  2. Concrete accounting or governance hooks (FAC Single Audit findings / Material Weaknesses,
     dual-metric Schedule L Part III/IV insider flows or Part II multi-year loans, M3 shared-officer
     grant loops, >70% government grant dependency, or post-transition federal award spikes).

Applies 7 deterministic homonym & accounting guards (strict middle-initial check, generational/nickname
preservation, biological age & mortality window, concurrent full-time federal/sitting-member conflict
gate, bare common-name anchor gate, Schedule L stock-vs-flow separation, and SEFA award-line FAC
granularity).

STATUTORY COMPLIANCE FENCE (`52 U.S.C. § 30111(a)(4)` & `5 U.S.C. § 13107(c)`):
  - Strictly ZERO individual FEC contributor fields, House PTR, Senate eFD, or State SoS records are
    written into `v22_sub15m_pol_queue.json` or passed into blind trio packets / public dossiers.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_sub15m_pol_queue.json"
STAGE1C_PARQUET_PATH = PARQUET_DIR / "stage1c" / "sub15m_political_leads.parquet"

_UNIV_HOSP_RE = (
    r"\b(UNIVERSITY|UNVERSITY|COLLEGE|HOSPITAL|MEDICAL CENTER|HEALTH SYSTEM|"
    r"SCHOOL OF MEDICINE|BOARD OF REGENTS|RESEARCH FOUNDATION OF|"
    r"RESEARCH AND SERVICE FOUNDATION|POLYTECHNIC|LAU HEALTH FOUNDATION)\b"
)

_COMMON_SURNAMES: tuple[str, ...] = (
    "SMITH", "JOHNSON", "WILLIAMS", "BROWN", "JONES", "GARCIA", "MILLER", "DAVIS",
    "RODRIGUEZ", "MARTINEZ", "HERNANDEZ", "LOPEZ", "GONZALEZ", "WILSON", "ANDERSON",
    "THOMAS", "TAYLOR", "MOORE", "JACKSON", "MARTIN", "LEE", "PEREZ", "THOMPSON",
    "WHITE", "HARRIS", "SANCHEZ", "CLARK", "RAMIREZ", "LEWIS", "ROBINSON", "WALKER",
    "YOUNG", "ALLEN", "KING", "WRIGHT", "SCOTT", "TORRES", "NGUYEN", "HILL", "FLORES",
    "GREEN", "ADAMS", "NELSON", "BAKER", "HALL", "RIVERA", "CAMPBELL", "MITCHELL",
    "CARTER", "ROBERTS", "KENNEDY", "RYAN", "DONNELLY", "FOLEY", "EARLY", "ROE",
    "FORD", "LLOYD", "KIM", "KERRY",
)

# Verified clean calibration negative controls (famous political boards + spotless 0-finding FAC & $0 Sched L)
CALIBRATION_NEGATIVE_CONTROLS: tuple[str, ...] = (
    "521081455",  # International Center for Research on Women (ICRW)
    "520859021",  # Sister Cities International
)

# Verified real-world homonyms disambiguated out of political match joins
_KNOWN_HOMONYM_EXCLUSIONS: tuple[tuple[str, str], ...] = (
    ("366144537", "JOSEPH BIDEN"),      # Delaware AG Beau Biden != VP Joe Biden
    ("366144537", "JOSEPH EARLY"),      # Worcester DA Joseph Early Jr. != deceased father Rep. Joseph D. Early
    ("730707328", "BARBARA LEE"),       # Local OK Asst Secretary != Rep. Barbara Lee (D-CA)
    ("042104327", "BARBARA LEE"),       # Barbara F. Lee philanthropist != Rep. Barbara Lee
    ("455015494", "BARBARA LEE"),       # Instiglio NY board != Rep. Barbara Lee
    ("133782233", "DANIEL ROSENBLUM"),  # Paid full-time iEARN ED != career State Amb. Daniel N. Rosenblum
    ("521706852", "DAVID ROE"),         # Pyxera Chair 2013-21 != sitting Rep. David P. Roe (R-TN)
    ("521474553", "JOHN KERRY"),        # NASEO Regional Rep 2009 != sitting Sen. John F. Kerry
    ("710762618", "CHARLES KENNEDY"),   # Academic homonym != DC State official
    ("710762618", "MATTHEW NELSON"),    # Academic homonym != DC lobbyist
    ("541853311", "WILLIAM THOMAS"),    # Unverified common-name homonym
    ("223630133", "JOHN RYAN"),         # Unverified common-name homonym
    ("562189635", "JUAN GONZALEZ"),     # $39K Fin/Admin staffer != NSC/State Juan Gonzalez
    ("411000424", "SANDRA CLARK"),      # MN Arts Midwest != State official
    ("341941212", "JOSEPH DONNELLY"),   # OH unverified bare name != Sen. Joe Donnelly
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _extract_gen_or_nick(name: str) -> str:
    up = re.sub(r"[^A-Z0-9\s]", " ", (name or "").upper())
    toks = up.split()
    hits = [t for t in toks if t in ("JR", "SR", "II", "III", "IV", "BEAU")]
    return "|".join(sorted(set(hits)))


def materialize_v22_sub15m_pol_queue(
    *,
    top_n: int = 15,
    parquet_root: Path = PARQUET_DIR,
    out_json: Path = QUEUE_JSON_PATH,
    out_parquet: Path = STAGE1C_PARQUET_PATH,
) -> dict[str, Any]:
    """Run all 7 homonym/accounting guards and materialize the Sub-$15M Politician + Multi-NGO queue."""
    norm_dir = parquet_root / "normalized"
    s1c_dir = parquet_root / "stage1c"
    irs_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    sched_l_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_l.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")
    bmf_p = _esc(parquet_root / "irs_eo_bmf.parquet")
    d04_p = parquet_root / "detector_leads" / "d04_capacity_and_notch_bunching_leads.parquet"
    m3_p = parquet_root / "detector_leads" / "closed_flow_triangles.parquet"

    common_sql = ", ".join(f"'{s}'" for s in _COMMON_SURNAMES)
    homonym_sql = ", ".join(f"('{ein}', '{fl}')" for ein, fl in _KNOWN_HOMONYM_EXCLUSIONS)

    with memory_duckdb() as conn:
        # Step 1: Strict Sub-$15M non-university / non-hospital US NGO universe ($250K-$15M aid_2026, <=$25M max rev)
        universe_sql = f"""
        WITH all_awd AS (
            SELECT recipient_uei, recipient_duns, recipient_name_norm, generated_unique_award_id,
                   awarding_agency_code, COALESCE(net_obligated_const_2026, 0) AS ob26,
                   COALESCE(net_obligated, 0) AS ob_nom,
                   CAST(latest_action_date AS VARCHAR) AS last_act
            FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
            WHERE awarding_agency_code IN ('072', '019', '077')
            UNION ALL
            SELECT recipient_uei, recipient_duns, recipient_name_norm, generated_unique_award_id,
                   awarding_agency_code, COALESCE(net_obligated_const_2026, 0) AS ob26,
                   COALESCE(net_obligated, 0) AS ob_nom,
                   CAST(latest_action_date AS VARCHAR) AS last_act
            FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
            WHERE awarding_agency_code IN ('072', '019', '077')
        ),
        cw AS (
            SELECT ein, UPPER(TRIM(uei)) AS uei, TRIM(duns) AS duns,
                   UPPER(TRIM(canonical_name_norm)) AS cname, entity_class
            FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
            WHERE ein IS NOT NULL AND TRIM(ein) != ''
        ),
        cw_unique_name AS (
            SELECT cname, MIN(ein) AS ein, MIN(entity_class) AS entity_class
            FROM cw
            WHERE cname IS NOT NULL AND LENGTH(cname) >= 6
            GROUP BY cname
            HAVING COUNT(DISTINCT ein) = 1
        ),
        awd_matched AS (
            SELECT
                COALESCE(c1.ein, c2.ein, c3.ein) AS ein,
                COALESCE(c1.cname, c2.cname, c3.cname, UPPER(TRIM(a.recipient_name_norm))) AS org_name,
                COALESCE(c1.entity_class, c2.entity_class, c3.entity_class, 'US_501C3') AS entity_class,
                a.generated_unique_award_id,
                a.awarding_agency_code,
                a.ob26,
                a.ob_nom,
                a.last_act
            FROM all_awd a
            LEFT JOIN (SELECT DISTINCT uei, ein, cname, entity_class FROM cw WHERE uei IS NOT NULL AND uei != '') c1
              ON UPPER(TRIM(a.recipient_uei)) = c1.uei
            LEFT JOIN (SELECT DISTINCT duns, ein, cname, entity_class FROM cw WHERE duns IS NOT NULL AND duns != '' AND duns != '000010001') c2
              ON c1.ein IS NULL AND TRIM(a.recipient_duns) = c2.duns
            LEFT JOIN cw_unique_name c3
              ON c1.ein IS NULL AND c2.ein IS NULL AND UPPER(TRIM(a.recipient_name_norm)) = c3.cname
            WHERE COALESCE(c1.ein, c2.ein, c3.ein) IS NOT NULL
        ),
        bmf AS (
            SELECT LPAD(REGEXP_REPLACE(CAST(ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS ein,
                   MAX(org_name) AS bmf_name,
                   MAX(state) AS state,
                   MAX(ntee_code) AS ntee_code
            FROM read_parquet('{bmf_p}')
            GROUP BY 1
        ),
        c990 AS (
            SELECT ein,
                   COUNT(DISTINCT tax_year) AS n_990_yrs,
                   MAX(COALESCE(total_revenue, 0)) AS max_rev_usd,
                   AVG(COALESCE(total_revenue, 0)) AS avg_rev_usd,
                   AVG(CASE WHEN COALESCE(total_expenses_part_ix, 0) > 0 THEN total_expenses_part_ix END) AS mean_exp_usd,
                   CASE WHEN SUM(COALESCE(total_revenue, 0)) > 0
                        THEN ROUND(SUM(COALESCE(govt_grants_part_viii_1e, 0)) * 100.0 / SUM(COALESCE(total_revenue, 0)), 1)
                        ELSE 0.0 END AS gov_dep_pct,
                   CASE WHEN SUM(COALESCE(total_expenses_part_ix, 0)) > 0
                        THEN ROUND(SUM(COALESCE(mgmt_general_expenses, 0)) * 100.0 / SUM(COALESCE(total_expenses_part_ix, 0)), 1)
                        ELSE 0.0 END AS mgmt_pct
            FROM read_parquet('{irs_glob}', union_by_name=true)
            WHERE tax_year >= 2009
            GROUP BY ein
        )
        SELECT
            am.ein,
            COALESCE(MAX(b.bmf_name), MAX(am.org_name)) AS org_name,
            COALESCE(MAX(b.state), '') AS org_state,
            COALESCE(MAX(b.ntee_code), '') AS ntee_code,
            MAX(am.entity_class) AS entity_class,
            COUNT(DISTINCT am.generated_unique_award_id) AS award_count,
            ROUND(SUM(am.ob26), 2) AS aid_2026_usd,
            ROUND(SUM(am.ob_nom), 2) AS aid_nominal_usd,
            MAX(SUBSTRING(am.last_act, 1, 4)) AS last_award_year,
            c9.n_990_yrs,
            ROUND(c9.max_rev_usd, 2) AS max_rev_usd,
            ROUND(c9.avg_rev_usd, 2) AS avg_rev_usd,
            ROUND(COALESCE(c9.mean_exp_usd, c9.avg_rev_usd), 2) AS mean_exp_usd,
            c9.gov_dep_pct,
            c9.mgmt_pct
        FROM awd_matched am
        JOIN c990 c9 ON am.ein = c9.ein
        LEFT JOIN bmf b ON am.ein = b.ein
        WHERE COALESCE(am.entity_class, '') IN ('US_501C3', 'US_OTHER_NONPROFIT')
          AND NOT REGEXP_MATCHES(UPPER(COALESCE(b.bmf_name, am.org_name, '')), '{_UNIV_HOSP_RE}')
          AND COALESCE(b.ntee_code, '') NOT LIKE 'B4%'
          AND COALESCE(b.ntee_code, '') NOT LIKE 'B5%'
          AND COALESCE(b.ntee_code, '') NOT LIKE 'E2%'
          AND COALESCE(b.ntee_code, '') NOT LIKE 'E3%'
          AND COALESCE(b.ntee_code, '') NOT LIKE 'E4%'
          AND c9.max_rev_usd BETWEEN 50000 AND 25000000
        GROUP BY am.ein, c9.n_990_yrs, c9.max_rev_usd, c9.avg_rev_usd, c9.mean_exp_usd, c9.gov_dep_pct, c9.mgmt_pct
        HAVING SUM(am.ob26) BETWEEN 250000 AND 15000000
           AND MAX(SUBSTRING(am.last_act, 1, 4)) >= '2015'
        """
        univ_rows = conn.execute(universe_sql).fetchall()
        univ_cols = [d[0] for d in conn.description]
        orgs: dict[str, dict[str, Any]] = {r[0]: dict(zip(univ_cols, r, strict=True)) for r in univ_rows}
        if not orgs:
            return {"universe_count": 0, "queue": [], "controls": []}

        ein_list_sql = ", ".join(f"'{e}'" for e in orgs)

        # Step 2: FAC Single Audit metrics (distinct finding years, MW years, SEFA line finding sum)
        fac_rows = conn.execute(
            f"""
            WITH per_yr AS (
                SELECT
                    LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS ein,
                    TRY_CAST(audit_year AS INTEGER) AS audit_year,
                    MAX(CASE WHEN UPPER(TRIM(COALESCE(CAST(material_weakness_raw AS VARCHAR), ''))) IN ('Y', 'YES', 'TRUE', '1') THEN 1 ELSE 0 END) AS has_mw,
                    MAX(CASE WHEN COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 THEN 1 ELSE 0 END) AS has_fnd,
                    SUM(COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0)) AS line_fnd_sum
                FROM read_parquet('{fac_p}')
                WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') IN ({ein_list_sql})
                  AND TRY_CAST(audit_year AS INTEGER) >= 2000
                GROUP BY 1, 2
            )
            SELECT ein,
                   COUNT(*) AS fac_audit_years,
                   SUM(has_fnd) AS fac_finding_years,
                   SUM(has_mw) AS fac_mw_years,
                   SUM(line_fnd_sum) AS fac_line_findings_sum
            FROM per_yr
            GROUP BY ein
            """
        ).fetchall()
        for ein, ay, fy, mwy, fsum in fac_rows:
            orgs[ein]["fac_audit_years"] = int(ay or 0)
            orgs[ein]["fac_finding_years"] = int(fy or 0)
            orgs[ein]["fac_mw_years"] = int(mwy or 0)
            orgs[ein]["fac_line_findings_sum"] = int(fsum or 0)

        # Step 3: Dual-metric Schedule L (Part III+IV cumulative flows vs. Part II peak loan balance)
        sl_rows = conn.execute(
            f"""
            WITH per_yr AS (
                SELECT ein, tax_year,
                       SUM(CASE WHEN UPPER(COALESCE(schedule_l_part, '')) NOT LIKE '%II%'
                                  OR UPPER(COALESCE(schedule_l_part, '')) LIKE '%III%'
                                THEN COALESCE(transaction_amount, 0) ELSE 0 END) AS flow_yr,
                       SUM(CASE WHEN UPPER(COALESCE(schedule_l_part, '')) IN ('PART_II', 'II', 'PART II')
                                  OR COALESCE(balance_due_amount, 0) > 0
                                THEN GREATEST(COALESCE(balance_due_amount, 0), COALESCE(transaction_amount, 0))
                                ELSE 0 END) AS loan_yr
                FROM read_parquet('{sched_l_glob}', union_by_name=true)
                WHERE ein IN ({ein_list_sql})
                  AND (COALESCE(transaction_amount, 0) > 0 OR COALESCE(balance_due_amount, 0) > 0)
                GROUP BY 1, 2
            )
            SELECT ein,
                   ROUND(SUM(flow_yr), 2) AS sl_flow_usd,
                   ROUND(MAX(loan_yr), 2) AS sl_loan_peak_usd,
                   SUM(CASE WHEN loan_yr > 0 THEN 1 ELSE 0 END) AS sl_loan_yrs
            FROM per_yr
            GROUP BY ein
            """
        ).fetchall()
        for ein, flw, lpk, lyrs in sl_rows:
            orgs[ein]["sl_flow_usd"] = float(flw or 0.0)
            orgs[ein]["sl_loan_peak_usd"] = float(lpk or 0.0)
            orgs[ein]["sl_loan_yrs"] = int(lyrs or 0)

        # Step 4: d04 Missing Single Audit & M3 Shared-Officer Grant Overlaps
        if d04_p.exists():
            d04_rows = conn.execute(
                f"""
                SELECT ein, MAX(status_flag), MAX(constant_dollars)
                FROM read_parquet('{_esc(d04_p)}')
                WHERE ein IN ({ein_list_sql}) AND status_flag LIKE '%MISSING_SINGLE_AUDIT%'
                GROUP BY ein
                """
            ).fetchall()
            for ein, sf, usd in d04_rows:
                orgs[ein]["d04_missing_audit_flag"] = str(sf)
                orgs[ein]["d04_missing_audit_usd"] = float(usd or 0.0)

        if m3_p.exists():
            m3_rows = conn.execute(
                f"""
                WITH m3_norm AS (
                    SELECT
                        LPAD(REGEXP_REPLACE(CAST(source_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS grantor_ein,
                        LPAD(REGEXP_REPLACE(CAST(target_id AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') AS grantee_ein,
                        source_name AS grantor_name,
                        target_name AS grantee_name,
                        COALESCE(flow_usd, 0) AS grant_amount_usd,
                        COALESCE(bridge_node, '') AS bridge_node
                    FROM read_parquet('{_esc(m3_p)}')
                    WHERE motif_type LIKE 'M3%'
                )
                SELECT grantor_ein, grantee_ein, MAX(grantor_name), MAX(grantee_name),
                       ROUND(MAX(grant_amount_usd), 2) AS amt,
                       STRING_AGG(DISTINCT bridge_node, ', ') AS shared_officers_csv
                FROM m3_norm
                WHERE grantor_ein IN ({ein_list_sql}) OR grantee_ein IN ({ein_list_sql})
                GROUP BY 1, 2
                """
            ).fetchall()
            for ge, re_ein, gn, rn, amt, offs in m3_rows:
                for target_e in (ge, re_ein):
                    if target_e in orgs:
                        orgs[target_e].setdefault("m3_links", []).append(
                            {
                                "grantor_ein": ge,
                                "grantee_ein": re_ein,
                                "grantor_name": gn,
                                "grantee_name": rn,
                                "grant_amount_usd": float(amt or 0.0),
                                "shared_officers_csv": str(offs or ""),
                            }
                        )

        # Step 5: Homonym-Guarded Politician, Revolving-Door (Plum/Congress/LDA/Wikidata) & Multi-NGO Interlocks
        # STRICTLY ZERO FEC/PTR/SoS tables joined here!
        pol_sql = f"""
        WITH ngo_roles AS (
            SELECT
                org_id AS ein,
                fl_key,
                NULLIF(TRIM(COALESCE(middle_initial, '')), '') AS ngo_mi,
                canonical_name AS ngo_person_name,
                role_title,
                role_tier,
                min_year AS ngo_min_year,
                max_year AS ngo_max_year,
                COALESCE(max_comp_org, 0) AS max_comp_org,
                COALESCE(max_hours, 0) AS max_hours,
                COALESCE(org_state, '') AS ngo_state
            FROM read_parquet('{_esc(s1c_dir / "people_org_roles.parquet")}')
            WHERE source_ledger = 'IRS_990_PART7'
              AND org_id IN ({ein_list_sql})
        ),
        bare_freq AS (
            SELECT fl_key, COUNT(DISTINCT org_id) AS bare_ngo_cnt
            FROM read_parquet('{_esc(s1c_dir / "people_org_roles.parquet")}')
            WHERE source_ledger = 'IRS_990_PART7'
            GROUP BY fl_key
        ),
        pol_ledger AS (
            -- Congress members & committees (with birth_year & term windows)
            SELECT
                UPPER(TRIM(first_name)) || ' ' || UPPER(TRIM(last_name)) AS fl_key,
                NULLIF(SUBSTRING(UPPER(TRIM(COALESCE(middle_name, ''))), 1, 1), '') AS pol_mi,
                UPPER(TRIM(full_name_norm)) AS pol_name,
                'CONGRESS' AS pol_source,
                COALESCE(chamber, 'Congress') || ' (' || COALESCE(state, '') || ')' AS pol_detail,
                COALESCE(state, '') AS pol_state,
                TRY_CAST(birth_year AS INTEGER) AS birth_year,
                CAST(NULL AS INTEGER) AS death_year,
                TRY_CAST(SUBSTRING(CAST(term_start AS VARCHAR), 1, 4) AS INTEGER) AS term_start_yr,
                TRY_CAST(SUBSTRING(CAST(term_end AS VARCHAR), 1, 4) AS INTEGER) AS term_end_yr
            FROM read_parquet('{_esc(s1c_dir / "congress_committees.parquet")}')
            WHERE first_name IS NOT NULL AND last_name IS NOT NULL
            UNION ALL
            -- OPM Plum Book presidential/federal appointees
            SELECT
                REGEXP_EXTRACT(UPPER(TRIM(person_name_norm)), '^([A-Z]+)\\b', 1) || ' ' ||
                REGEXP_EXTRACT(UPPER(TRIM(person_name_norm)), '([A-Z]+)$', 1) AS fl_key,
                CASE WHEN ARRAY_LENGTH(STRING_SPLIT(UPPER(TRIM(person_name_norm)), ' ')) >= 3
                     THEN SUBSTRING(STRING_SPLIT(UPPER(TRIM(person_name_norm)), ' ')[2], 1, 1)
                     ELSE NULL END AS pol_mi,
                UPPER(TRIM(person_name_norm)) AS pol_name,
                'OPM_PLUM' AS pol_source,
                COALESCE(agency_name, '') || ': ' || COALESCE(position_title, '') AS pol_detail,
                COALESCE(state, 'DC') AS pol_state,
                CAST(NULL AS INTEGER) AS birth_year,
                CAST(NULL AS INTEGER) AS death_year,
                TRY_CAST(start_year AS INTEGER) AS term_start_yr,
                TRY_CAST(end_year AS INTEGER) AS term_end_yr
            FROM read_parquet('{_esc(s1c_dir / "opm_plum_book.parquet")}')
            WHERE person_name_norm IS NOT NULL AND ARRAY_LENGTH(STRING_SPLIT(TRIM(person_name_norm), ' ')) >= 2
            UNION ALL
            -- Senate LDA revolving-door covered-position lobbyists
            SELECT
                REGEXP_EXTRACT(UPPER(TRIM(lobbyist_name)), '^([A-Z]+)\\b', 1) || ' ' ||
                REGEXP_EXTRACT(UPPER(TRIM(lobbyist_name)), '([A-Z]+)$', 1) AS fl_key,
                CASE WHEN ARRAY_LENGTH(STRING_SPLIT(UPPER(TRIM(REGEXP_REPLACE(lobbyist_name, '[^A-Za-z\\s]', ' ', 'g'))), ' ')) >= 3
                     THEN SUBSTRING(STRING_SPLIT(UPPER(TRIM(REGEXP_REPLACE(lobbyist_name, '[^A-Za-z\\s]', ' ', 'g'))), ' ')[2], 1, 1)
                     ELSE NULL END AS pol_mi,
                UPPER(TRIM(lobbyist_name)) AS pol_name,
                'SENATE_LDA' AS pol_source,
                'Covered Position: ' || COALESCE(covered_position, '') || ' | Client: ' || COALESCE(client_name, '') AS pol_detail,
                'DC' AS pol_state,
                CAST(NULL AS INTEGER) AS birth_year,
                CAST(NULL AS INTEGER) AS death_year,
                TRY_CAST(filing_year AS INTEGER) AS term_start_yr,
                TRY_CAST(filing_year AS INTEGER) AS term_end_yr
            FROM read_parquet('{_esc(s1c_dir / "senate_lda_foreign_aid_lobbyists_1999_2026.parquet")}')
            WHERE lobbyist_name IS NOT NULL AND covered_position IS NOT NULL AND TRIM(covered_position) != ''
        ),
        wiki_poi AS (
            SELECT DISTINCT fl_key
            FROM read_parquet('{_esc(s1c_dir / "people_org_roles.parquet")}')
            WHERE source_ledger IN ('WIKI_POI', 'WIKIDATA_HIST_1946')
        ),
        ppc AS (
            SELECT fl_key, COALESCE(middle_initial, '') AS mi,
                   MAX(ngo_count) AS ngo_count,
                   MAX(usaid_ngo_count) AS usaid_ngo_count
            FROM read_parquet('{_esc(s1c_dir / "people_power_connectors.parquet")}')
            WHERE NOT COALESCE(is_common_name_risk, FALSE)
            GROUP BY 1, 2
        ),
        pol_grouped AS (
            SELECT fl_key, pol_mi, pol_source,
                   MAX(pol_name) AS pol_name,
                   MAX(pol_detail) AS pol_detail,
                   MAX(pol_state) AS pol_state,
                   MIN(birth_year) AS birth_year,
                   MAX(death_year) AS death_year,
                   MIN(term_start_yr) AS term_start_yr,
                   MAX(term_end_yr) AS term_end_yr
            FROM pol_ledger
            WHERE fl_key IS NOT NULL AND LENGTH(fl_key) >= 5
            GROUP BY 1, 2, 3
        )
        SELECT
            nr.ein,
            nr.fl_key,
            nr.ngo_person_name,
            nr.ngo_mi,
            nr.role_title,
            nr.role_tier,
            nr.ngo_min_year,
            nr.ngo_max_year,
            nr.max_comp_org,
            nr.max_hours,
            nr.ngo_state,
            pg.pol_source,
            pg.pol_mi,
            pg.pol_name,
            pg.pol_detail,
            pg.pol_state,
            pg.birth_year,
            pg.term_start_yr,
            pg.term_end_yr,
            COALESCE(bf.bare_ngo_cnt, 1) AS bare_ngo_cnt,
            CASE WHEN wp.fl_key IS NOT NULL THEN 1 ELSE 0 END AS has_wiki_poi,
            COALESCE(p.ngo_count, 1) AS ngo_count,
            COALESCE(p.usaid_ngo_count, 1) AS usaid_ngo_count
        FROM ngo_roles nr
        JOIN pol_grouped pg ON nr.fl_key = pg.fl_key
        LEFT JOIN bare_freq bf ON nr.fl_key = bf.fl_key
        LEFT JOIN wiki_poi wp ON nr.fl_key = wp.fl_key
        LEFT JOIN ppc p ON nr.fl_key = p.fl_key AND COALESCE(nr.ngo_mi, '') = p.mi
        WHERE (nr.ein, nr.fl_key) NOT IN ({homonym_sql})
          -- Guard 1: Strict Middle-Initial preservation
          AND NOT (nr.ngo_mi IS NOT NULL AND pg.pol_mi IS NOT NULL AND nr.ngo_mi <> pg.pol_mi)
          -- Guard 2: Biological age window (reject >95 yrs old during NGO tenure)
          AND NOT (pg.birth_year IS NOT NULL AND nr.ngo_min_year IS NOT NULL AND (nr.ngo_min_year - pg.birth_year) > 95)
          -- Guard 3: Concurrent full-time paid NGO C-suite impossible during active Congress term
          AND NOT (
              pg.pol_source = 'CONGRESS'
              AND (nr.max_comp_org >= 25000 OR nr.max_hours >= 20)
              AND pg.term_start_yr IS NOT NULL AND pg.term_end_yr IS NOT NULL
              AND nr.ngo_min_year IS NOT NULL AND nr.ngo_max_year IS NOT NULL
              AND nr.ngo_min_year <= pg.term_end_yr AND nr.ngo_max_year >= pg.term_start_yr
          )
          -- Guard 4: Bare common-name anchor gate
          AND NOT (
              (nr.ngo_mi IS NULL OR pg.pol_mi IS NULL)
              AND (
                  COALESCE(bf.bare_ngo_cnt, 1) > 5
                  OR SPLIT_PART(nr.fl_key, ' ', 2) IN ({common_sql})
              )
              AND wp.fl_key IS NULL
              AND NOT (nr.ngo_state IN ('DC', 'MD', 'VA') OR (pg.pol_state != '' AND nr.ngo_state = pg.pol_state))
          )
        """
        pol_matches = conn.execute(pol_sql).fetchall()
        pol_cols = [d[0] for d in conn.description]
        for row in pol_matches:
            rec = dict(zip(pol_cols, row, strict=True))
            # Guard 1b: Generational / nickname collision check (e.g., BEAU vs senior)
            g_ngo = _extract_gen_or_nick(rec["ngo_person_name"])
            g_pol = _extract_gen_or_nick(rec["pol_name"])
            if g_ngo and g_pol and g_ngo != g_pol:
                continue
            if "BEAU" in g_ngo and "BEAU" not in g_pol:
                continue
            ein = rec["ein"]
            orgs[ein].setdefault("political_ties", []).append(rec)

        # Step 6: Multi-NGO board/C-suite interlock counts per org (public IRS 990 Part VII only)
        interlock_rows = conn.execute(
            f"""
            SELECT r.org_id AS ein,
                   COUNT(DISTINCT CASE WHEN p.usaid_ngo_count >= 2 THEN r.fl_key END) AS multi_usaid_people,
                   COUNT(DISTINCT CASE WHEN p.ngo_count >= 3 THEN r.fl_key END) AS multi_3plus_ngo_people,
                   MAX(COALESCE(p.ngo_count, 1)) AS max_ngo_interlock
            FROM read_parquet('{_esc(s1c_dir / "people_org_roles.parquet")}') r
            JOIN read_parquet('{_esc(s1c_dir / "people_power_connectors.parquet")}') p
              ON r.fl_key = p.fl_key AND COALESCE(r.middle_initial, '') = COALESCE(p.middle_initial, '')
            WHERE r.source_ledger = 'IRS_990_PART7'
              AND r.org_id IN ({ein_list_sql})
              AND NOT COALESCE(p.is_common_name_risk, FALSE)
            GROUP BY r.org_id
            """
        ).fetchall()
        for ein, mu, m3, mx in interlock_rows:
            orgs[ein]["multi_usaid_people"] = int(mu or 0)
            orgs[ein]["multi_3plus_ngo_people"] = int(m3 or 0)
            orgs[ein]["max_ngo_interlock"] = int(mx or 1)

        # Step 6b: Annual Form 990 Part VIII 1e series for post-transition award-spike detection
        g1e_rows = conn.execute(
            f"""
            SELECT ein, tax_year, MAX(COALESCE(govt_grants_part_viii_1e, 0)) AS g1e
            FROM read_parquet('{irs_glob}', union_by_name=true)
            WHERE ein IN ({ein_list_sql}) AND tax_year >= 2012
            GROUP BY 1, 2
            """
        ).fetchall()
        g1e_by_ein: dict[str, dict[int, float]] = {}
        for e, ty, g1e_v in g1e_rows:
            g1e_by_ein.setdefault(e, {})[int(ty)] = float(g1e_v or 0.0)

    # Step 7: Score targets (strictly requiring accounting/governance hook + verified political/interlock signal)
    scored_targets: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    for ein, rec in orgs.items():
        # Deduplicate political ties by (fl_key, pol_source)
        dedup_pol: dict[tuple[str, str], dict[str, Any]] = {}
        for pt in rec.get("political_ties") or []:
            k = (pt["fl_key"], pt["pol_source"])
            if k not in dedup_pol:
                dedup_pol[k] = pt
        pol_list = list(dedup_pol.values())
        pol_people = {pt["fl_key"] for pt in pol_list}

        fac_fnd_yrs = int(rec.get("fac_finding_years") or 0)
        fac_mw_yrs = int(rec.get("fac_mw_years") or 0)
        fac_line_sum = int(rec.get("fac_line_findings_sum") or 0)
        sl_flow = float(rec.get("sl_flow_usd") or 0.0)
        sl_loan_pk = float(rec.get("sl_loan_peak_usd") or 0.0)
        sl_loan_yrs = int(rec.get("sl_loan_yrs") or 0)
        d04_flag = str(rec.get("d04_missing_audit_flag") or "")
        m3_links = rec.get("m3_links") or []
        gov_dep = float(rec.get("gov_dep_pct") or 0.0)
        multi_usaid = int(rec.get("multi_usaid_people") or 0)
        multi_3plus = int(rec.get("multi_3plus_ngo_people") or 0)

        # Post-transition federal grant spike check (e.g., NGO ED -> federal grantmaking appointee)
        spike_ratio = 1.0
        g_map = g1e_by_ein.get(ein) or {}
        for pt in pol_list:
            t_yr = pt.get("term_start_yr")
            if t_yr and 2015 <= int(t_yr) <= 2025:
                pre_v = [g_map[y] for y in range(int(t_yr) - 3, int(t_yr)) if y in g_map]
                post_v = [g_map[y] for y in range(int(t_yr), int(t_yr) + 4) if y in g_map]
                if pre_v and post_v:
                    pre_m = sum(pre_v) / len(pre_v)
                    post_m = sum(post_v) / len(post_v)
                    if post_m >= 500_000 and pre_m >= 50_000:
                        spike_ratio = max(spike_ratio, round(post_m / pre_m, 2))
                    elif post_m >= 1_000_000 and pre_m < 50_000:
                        spike_ratio = max(spike_ratio, 10.0)

        # Accounting hook count (keeps clean bipartisan boards out of targets!)
        hooks: list[str] = []
        if fac_mw_yrs >= 1:
            hooks.append(f"FAC_MW_{fac_mw_yrs}Y")
        if fac_fnd_yrs >= 2 or fac_line_sum >= 5:
            hooks.append(f"FAC_FINDINGS_{fac_fnd_yrs}Y_{fac_line_sum}L")
        if sl_flow >= 10000:
            hooks.append("SCHED_L_INSIDER_FLOW")
        if sl_loan_pk >= 25000 and sl_loan_yrs >= 2:
            hooks.append(f"SCHED_L_LOANS_{sl_loan_yrs}Y")
        if d04_flag:
            hooks.append("D04_MISSING_SINGLE_AUDIT")
        if m3_links:
            hooks.append(f"M3_SHARED_OFFICER_{len(m3_links)}")
        if spike_ratio >= 2.5:
            hooks.append(f"POST_TRANSITION_SPIKE_{spike_ratio:.1f}X")
        if gov_dep >= 70.0:
            hooks.append("HIGH_GOV_DEPENDENCY")

        # Composite risk score balancing verified political/revolving-door + multi-NGO + accounting hooks
        pol_pts = min(len(pol_people), 5) * 4.0
        if any(pt["pol_source"] == "OPM_PLUM" for pt in pol_list):
            pol_pts += 3.0
        if any(pt["pol_source"] == "SENATE_LDA" for pt in pol_list):
            pol_pts += 2.5
        if any(pt.get("max_comp_org", 0) >= 50000 for pt in pol_list):
            pol_pts += 3.0  # Paid executive revolving-door carries higher weight than honorary trustee

        acct_pts = (
            min(fac_mw_yrs, 5) * 3.5
            + min(fac_fnd_yrs, 6) * 2.0
            + (4.0 if sl_flow >= 50000 else (2.0 if sl_flow >= 10000 else 0.0))
            + (3.5 if sl_loan_pk >= 50000 and sl_loan_yrs >= 3 else (1.5 if sl_loan_pk >= 25000 else 0.0))
            + (4.0 if d04_flag else 0.0)
            + (4.0 if m3_links else 0.0)
            + (5.0 if spike_ratio >= 3.0 else (3.5 if spike_ratio >= 2.5 else 0.0))
            + (2.5 if gov_dep >= 75.0 else (1.0 if gov_dep >= 50.0 else 0.0))
        )
        interlock_pts = min(multi_usaid, 10) * 0.4 + min(multi_3plus, 10) * 0.3

        entry = {
            "ein": ein,
            "org_name": rec["org_name"],
            "org_state": rec["org_state"],
            "ntee_code": rec["ntee_code"],
            "award_count": int(rec["award_count"]),
            "aid_2026_usd": float(rec["aid_2026_usd"]),
            "aid_nominal_usd": float(rec["aid_nominal_usd"]),
            "last_award_year": rec["last_award_year"],
            "n_990_yrs": int(rec["n_990_yrs"]),
            "max_rev_usd": float(rec["max_rev_usd"]),
            "avg_rev_usd": float(rec["avg_rev_usd"]),
            "mean_exp_usd": float(rec["mean_exp_usd"]),
            "gov_dep_pct": gov_dep,
            "mgmt_pct": float(rec.get("mgmt_pct") or 0.0),
            "fac_audit_years": int(rec.get("fac_audit_years") or 0),
            "fac_finding_years": fac_fnd_yrs,
            "fac_mw_years": fac_mw_yrs,
            "fac_line_findings_sum": fac_line_sum,
            "sl_flow_usd": sl_flow,
            "sl_loan_peak_usd": sl_loan_pk,
            "sl_loan_yrs": sl_loan_yrs,
            "d04_missing_audit_flag": d04_flag,
            "m3_links": m3_links,
            "multi_usaid_people": multi_usaid,
            "multi_3plus_ngo_people": multi_3plus,
            "max_ngo_interlock": int(rec.get("max_ngo_interlock") or 1),
            "verified_political_people_count": len(pol_people),
            "political_ties": [
                {
                    "fl_key": pt["fl_key"],
                    "person_name": pt["ngo_person_name"],
                    "role_title": pt["role_title"],
                    "role_tier": pt["role_tier"],
                    "ngo_min_year": pt["ngo_min_year"],
                    "ngo_max_year": pt["ngo_max_year"],
                    "max_comp_org": float(pt["max_comp_org"] or 0.0),
                    "pol_source": pt["pol_source"],
                    "pol_detail": pt["pol_detail"],
                    "term_start_yr": pt["term_start_yr"],
                    "term_end_yr": pt["term_end_yr"],
                    "ngo_count": int(pt["ngo_count"] or 1),
                    "usaid_ngo_count": int(pt["usaid_ngo_count"] or 1),
                }
                for pt in pol_list
            ],
            "accounting_hooks": hooks,
            "risk_score": round(pol_pts + acct_pts + interlock_pts, 2),
            "is_negative_control": ein in CALIBRATION_NEGATIVE_CONTROLS,
        }

        if ein in CALIBRATION_NEGATIVE_CONTROLS:
            controls.append(entry)
        elif len(pol_people) >= 1 and (len(hooks) >= 1 and acct_pts >= 3.0):
            scored_targets.append(entry)

    scored_targets.sort(key=lambda x: (-x["risk_score"], -x["aid_2026_usd"]))
    top_targets = scored_targets[:top_n]
    queue = top_targets + controls

    # Write Parquet (Stage 1C analytical summary — strictly zero FEC columns)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if scored_targets or controls:
        import pyarrow as pa
        import pyarrow.parquet as pq

        all_rows = scored_targets + controls
        tbl = pa.Table.from_pylist(
            [
                {
                    "ein": r["ein"],
                    "org_name": r["org_name"],
                    "org_state": r["org_state"],
                    "aid_2026_usd": r["aid_2026_usd"],
                    "max_rev_usd": r["max_rev_usd"],
                    "gov_dep_pct": r["gov_dep_pct"],
                    "fac_finding_years": r["fac_finding_years"],
                    "fac_mw_years": r["fac_mw_years"],
                    "sl_flow_usd": r["sl_flow_usd"],
                    "sl_loan_peak_usd": r["sl_loan_peak_usd"],
                    "multi_usaid_people": r["multi_usaid_people"],
                    "multi_3plus_ngo_people": r["multi_3plus_ngo_people"],
                    "verified_political_people_count": r["verified_political_people_count"],
                    "accounting_hooks_csv": "|".join(r["accounting_hooks"]),
                    "risk_score": r["risk_score"],
                    "is_negative_control": r["is_negative_control"],
                }
                for r in all_rows
            ]
        )
        pq.write_table(tbl, out_parquet)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "detector_id": "v22_sub15m_pol_network_blind",
        "universe_count": len(orgs),
        "qualified_targets_count": len(scored_targets),
        "queue_targets_count": len(top_targets),
        "calibration_controls_count": len(controls),
        "compliance_boundary": "STRICTLY_PUBLIC_RECORDS_ONLY_ZERO_FEC_ZERO_PTR_ZERO_SOS",
        "queue": queue,
    }
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = materialize_v22_sub15m_pol_queue()
    print(
        f"Sub-$15M Politician + Multi-NGO Queue materialized: "
        f"universe={res['universe_count']}, qualified={res['qualified_targets_count']}, "
        f"queue={len(res['queue'])} ({res['queue_targets_count']} targets + {res['calibration_controls_count']} controls)"
    )
    for i, r in enumerate(res["queue"], 1):
        tag = " [CONTROL]" if r["is_negative_control"] else ""
        print(
            f"  {i:2d}. {r['ein']} | {r['org_name'][:38]:38s} | aid=${r['aid_2026_usd']/1e6:5.2f}M | "
            f"rev=${r['max_rev_usd']/1e6:5.2f}M | gov={r['gov_dep_pct']:4.1f}% | "
            f"pol={r['verified_political_people_count']} | score={r['risk_score']:5.1f} | "
            f"hooks={','.join(r['accounting_hooks'])}{tag}"
        )
