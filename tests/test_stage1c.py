"""Unit tests for Stage 1C (d06 kinship, d07 equity-procurement, PTR parser, and 5 U.S.C. § 13107(c) fence)."""

from __future__ import annotations

import duckdb

from detectors.d06_kinship_appropriations_cycle import KinshipAppropriationsCycleDetector
from detectors.d07_equity_procurement_cycle import (
    EquityProcurementCycleDetector,
    is_direct_single_issuer_asset,
)
from ingest.stage1c_expand import parse_ptr_text


def test_d06_biographical_lock_rejects_homonym_and_accepts_anchored_match() -> None:
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TEMP VIEW v_d06_oversight_kinship AS
        SELECT 'K000384' AS subject_bioguide_id, 'TIM KAINE' AS legislator_name_norm, 'VA' AS legislator_state,
               'SSFR' AS oversight_committees_csv, 2013 AS term_start_year, 2026 AS term_end_year,
               'SPOUSE' AS relation_type, 'ANNE HOLTON' AS relative_name_norm, 'Q4768452' AS relative_wikidata_qid,
               1958 AS relative_birth_year
        UNION ALL
        SELECT 'X000001', 'JANE DOE', 'TX', 'HSFA', 2021, 2026,
               'CHILD', 'JOHN A DOE', NULL, NULL
        """
    )
    conn.execute(
        """
        CREATE TEMP VIEW v_d06_personnel_spans AS
        -- True anchored match (VA geo continuity + overlapping years)
        SELECT 'ANNE HOLTON' AS person_name_norm, 'CHILDFUND INTERNATIONAL' AS employer_name_norm,
               '540536100' AS employer_ein, 'UEI1' AS employer_uei, 'VA' AS employer_state,
               2022 AS start_year, 2024 AS end_year, 210000000.0 AS federal_exposure_usd,
               'IRS990_PART7_USAID_LINKED' AS source_ledger, NULL AS person_wikidata_qid
        UNION ALL
        -- Conflicting middle initial (JOHN B DOE vs JOHN A DOE) -> MUST BE REJECTED
        SELECT 'JOHN B DOE', 'SOME NGO', '111111111', 'UEI2', 'TX',
               2022, 2024, 5000000.0, 'IRS990_PART7_USAID_LINKED', NULL
        UNION ALL
        -- Unanchored out-of-state homonym (CA vs TX, no middle initial) -> MUST BE REJECTED
        SELECT 'JOHN DOE', 'OTHER NGO', '222222222', 'UEI3', 'CA',
               2022, 2024, 5000000.0, 'IRS990_PART7_USAID_LINKED', NULL
        """
    )
    det = KinshipAppropriationsCycleDetector(n_permutations=20, seed=7)
    leads = det.run(conn).to_pylist()
    assert len(leads) == 1
    assert leads[0]["ein"] == "540536100"
    assert leads[0]["status_flag"] == "KINSHIP_OVERSIGHT_OVERLAP:BOARD_TRUSTEE_UNPAID"


def test_d06_v2_rejects_cross_generational_fec_hop1_hop2_mismatch() -> None:
    """d06_v2 must reject FEC Hop-1 (CA / Retired) matched onto an active DC OPM Plum Book official."""
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TEMP VIEW v_d06_oversight_kinship AS
        SELECT 'L000593' AS subject_bioguide_id, 'MIKE LEVIN' AS legislator_name_norm, 'CA' AS legislator_state,
               'HSAP' AS oversight_committees_csv, 2023 AS term_start_year, 2026 AS term_end_year,
               'FEC_FAMILY_DONOR' AS relation_type, 'HENRIETTA B LEVIN' AS relative_name_norm,
               NULL AS relative_wikidata_qid, NULL AS relative_birth_year,
               'CA' AS relative_state, 'RETIRED' AS relative_occupation, 'NOT EMPLOYED' AS relative_employer
        """
    )
    conn.execute(
        """
        CREATE TEMP VIEW v_d06_personnel_spans AS
        SELECT 'HENRIETTA LEVIN' AS person_name_norm, 'DEPARTMENT OF STATE / DEPUTY COORDINATOR' AS employer_name_norm,
               NULL AS employer_ein, NULL AS employer_uei, 'DC' AS employer_state,
               2024 AS start_year, 2025 AS end_year, 0.0 AS federal_exposure_usd,
               'OPM_PLUM_BOOK_USAID_STATE' AS source_ledger, NULL AS person_wikidata_qid,
               0.0 AS part7_compensation_usd
        """
    )
    det = KinshipAppropriationsCycleDetector(n_permutations=10, seed=7)
    assert det.run(conn).num_rows == 0


def test_d07_excludes_eifs_and_matches_direct_single_issuer_window() -> None:
    assert is_direct_single_issuer_asset("Vanguard S&P 500 ETF (VOO)", is_eif=False) is False
    assert is_direct_single_issuer_asset("Accenture PLC (ACN) [ST]", is_eif=True) is False
    assert is_direct_single_issuer_asset("Acme Sanitation Manufacturing Corp (ACSM) [ST]", is_eif=False) is True

    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TEMP VIEW v_d07_legislator_holdings AS
        SELECT 'S000001' AS bioguide_id, 'SEN TEST' AS legislator_name_norm, 'SSFR' AS oversight_committees_csv,
               'ACSM' AS ticker, 'ACME SANITATION MANUFACTURING' AS issuer_name_norm,
               'Acme Sanitation Manufacturing (ACSM) [ST]' AS asset_description, FALSE AS is_eif,
               'PURCHASE' AS transaction_type, '2024-06-01' AS transaction_date,
               '$50,001 - $100,000' AS valuation_bracket, '4510' AS psc_sector
        UNION ALL
        SELECT 'S000001', 'SEN TEST', 'SSFR', 'VOO', 'VANGUARD',
               'Vanguard S&P 500 Index Fund ETF (VOO)', TRUE, 'PURCHASE', '2024-06-01',
               '$50,001 - $100,000', ''
        """
    )
    conn.execute(
        """
        CREATE TEMP VIEW v_d07_vendor_awards AS
        SELECT 'CONT_AWD_7200AA24C0001' AS generated_unique_award_id, '072' AS awarding_agency_code,
               '2024-07-15' AS action_date, 'UEIACME12345' AS recipient_uei, '' AS recipient_parent_uei,
               'ACME SANITATION MANUFACTURING' AS recipient_name_norm, '' AS recipient_parent_name_norm,
               '4510' AS product_or_service_code, '332913' AS naics_code,
               1250000.0 AS award_amount_const_2026, 'USASPENDING_SUBAWARD' AS source_ledger
        """
    )
    det = EquityProcurementCycleDetector(n_permutations=20, seed=7)
    leads = det.run(conn).to_pylist()
    assert len(leads) == 1
    assert leads[0]["status_flag"] == "EQUITY_PROCUREMENT_TIMING_MATCH"
    assert leads[0]["constant_dollars"] == 1250000.0


def test_house_ptr_parser_extracts_ticker_and_flags_etf() -> None:
    sample = """
    ID    Owner   Asset                                                Transaction  Date        Notification  Amount
          SP      Accenture plc Class A (ACN) [ST]                     P            08/02/2024  08/15/2024    $1,001 - $15,000
                  F S: New
          JT      Vanguard Total Stock Market ETF (VTI) [EF]           P            08/03/2024  08/15/2024    $15,001 - $50,000
    """
    txns = parse_ptr_text(sample)
    assert len(txns) == 2
    assert txns[0]["ticker"] == "ACN"
    assert txns[0]["is_eif"] is False
    assert txns[0]["transaction_date"] == "2024-08-02"
    assert txns[1]["ticker"] == "VTI"
    assert txns[1]["is_eif"] is True
