"""Milestone 2 acceptance tests: hard-edge crosswalk, IDV/child split, outlay states, DOGE bridge, and sub-award backfill."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from normalize.awards import build_award_rollups_and_doge_bridge
from normalize.crosswalk import build_entity_crosswalk
from normalize.subawards import build_unified_subawards


def test_crosswalk_quarantines_multi_ein_and_multi_uei_conflicts(tmp_path: Path) -> None:
    fac_dir = tmp_path / "fac"
    prime_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    irs_dir = tmp_path / "irs990" / "year=2024"

    # 1. FAC audits with 98.001 CFDA across pre-2022 and post-2022
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"auditee_ein": "111111111", "audit_year": 2019, "cfda_number": "98.001"},
                {"auditee_ein": "111111111", "audit_year": 2024, "cfda_number": "98.001"},
                {"auditee_ein": "222222222", "audit_year": 2023, "cfda_number": "98.001"},
                {"auditee_ein": "333333333", "audit_year": 2023, "cfda_number": "98.001"},
                {"auditee_ein": "444444444", "audit_year": 2023, "cfda_number": "98.001"},
                {"auditee_ein": "555555555", "audit_year": 2023, "cfda_number": "98.001"},
            ]
        ),
        fac_dir / "fac_single_audits.parquet",
        order_by="auditee_ein",
    )

    # 2. FAC identifiers:
    # - 111111111: clean NGO bridging DUNS -> UEI
    # - 222222222: EIN linked to 4 UEIs -> must quarantine as EIN_MULTI_UEI
    # - 333333333 & 444444444: share UEI SHAREDUEI001 -> must quarantine as UEI_MULTI_EIN
    # - 555555555: identical name to 111111111 -> must NOT transitively merge on name!
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"auditee_ein": "111111111", "auditee_duns": "012345678", "auditee_uei": None, "auditee_name_norm": "CLEAN AID ORG", "auditee_state": "DC", "auditee_zip5": "20001", "source_era": "CENSUS_HEADER"},
                {"auditee_ein": "111111111", "auditee_duns": None, "auditee_uei": "GSAMIGRATION", "auditee_name_norm": "CLEAN AID ORG", "auditee_state": "DC", "auditee_zip5": "20001", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "111111111", "auditee_duns": None, "auditee_uei": "CLEANUEI0001", "auditee_name_norm": "CLEAN AID ORG", "auditee_state": "DC", "auditee_zip5": "20001", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "222222222", "auditee_duns": None, "auditee_uei": "UMBRELLA0001", "auditee_name_norm": "STATE UNIV", "auditee_state": "CA", "auditee_zip5": "94720", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "222222222", "auditee_duns": None, "auditee_uei": "UMBRELLA0002", "auditee_name_norm": "STATE UNIV", "auditee_state": "CA", "auditee_zip5": "94720", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "222222222", "auditee_duns": None, "auditee_uei": "UMBRELLA0003", "auditee_name_norm": "STATE UNIV", "auditee_state": "CA", "auditee_zip5": "94720", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "222222222", "auditee_duns": None, "auditee_uei": "UMBRELLA0004", "auditee_name_norm": "STATE UNIV", "auditee_state": "CA", "auditee_zip5": "94720", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "333333333", "auditee_duns": None, "auditee_uei": "SHAREDUEI001", "auditee_name_norm": "ORG A", "auditee_state": "VA", "auditee_zip5": "22209", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "444444444", "auditee_duns": None, "auditee_uei": "SHAREDUEI001", "auditee_name_norm": "ORG B", "auditee_state": "VA", "auditee_zip5": "22209", "source_era": "GSA_GENERAL"},
                {"auditee_ein": "555555555", "auditee_duns": None, "auditee_uei": "HOMONYMUEI01", "auditee_name_norm": "CLEAN AID ORG", "auditee_state": "NY", "auditee_zip5": "10001", "source_era": "GSA_GENERAL"},
            ]
        ),
        fac_dir / "fac_entity_identifiers.parquet",
        order_by="auditee_ein",
    )

    # 3. USAspending recipient with redacted placeholder + one fuzzy-matchable UEI (no hard FAC link)
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"recipient_uei": "LN9PU5M2YZN5", "recipient_duns": None, "recipient_name_norm": "MISCELLANEOUS FOREIGN AWARDEES", "recipient_country_code": "USA", "recipient_state_code": "DC", "recipient_zip5": "20523"},
                {"recipient_uei": "FUZZYUEI0001", "recipient_duns": None, "recipient_name_norm": "SMALL BELTWAY NGO", "recipient_country_code": "USA", "recipient_state_code": "DC", "recipient_zip5": "20036"},
            ]
        ),
        prime_dir / "agency=072_contracts.parquet",
        order_by="recipient_uei",
    )

    # 4. IRS 990 core for fuzzy match + form_type classification
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"ein": "111111111", "name_norm": "CLEAN AID ORG", "zip5": "20001", "state": "DC", "form_type": "990"},
                {"ein": "666666666", "name_norm": "SMALL BELTWAY NGO", "zip5": "20036", "state": "DC", "form_type": "990"},
            ]
        ),
        irs_dir / "irs990_core.parquet",
        order_by="ein",
    )

    summary = build_entity_crosswalk(parquet_root=tmp_path, write_postgres=False)
    assert summary.us_501c3_duns_to_uei_continuity == 1.0
    assert summary.conflict_count == 2  # EIN_MULTI_UEI + UEI_MULTI_EIN
    assert summary.fuzzy_link_count == 1

    with memory_duckdb() as conn:
        cw = conn.execute(
            f"SELECT ein, duns, uei, entity_class FROM read_parquet('{tmp_path}/normalized/entity_crosswalk.parquet')"
        ).fetchall()
        # Clean NGO bridged DUNS -> UEI cleanly; homonym 555555555 stayed separate; placeholder quarantined as singleton.
        by_ein = {r[0]: r for r in cw if r[0]}
        assert by_ein["111111111"] == ("111111111", "012345678", "CLEANUEI0001", "US_501C3")
        assert by_ein["555555555"][2] == "HOMONYMUEI01"
        redacted_rows = [r for r in cw if r[2] == "LN9PU5M2YZN5"]
        assert len(redacted_rows) == 1
        assert redacted_rows[0][0] is None and redacted_rows[0][3] == "REDACTED_AGGREGATE_BUCKET"

        conf_types = {
            r[0]
            for r in conn.execute(
                f"SELECT conflict_type FROM read_parquet('{tmp_path}/normalized/entity_id_conflicts.parquet')"
            ).fetchall()
        }
        assert conf_types == {"EIN_MULTI_UEI", "UEI_MULTI_EIN"}

        fuzzy = conn.execute(
            f"SELECT left_id_value, right_ein, confidence_score, is_transitive "
            f"FROM read_parquet('{tmp_path}/normalized/entity_fuzzy_links.parquet')"
        ).fetchall()
        assert fuzzy == [("FUZZYUEI0001", "666666666", 0.95, False)]


def test_crosswalk_strips_dummy_duns_csv_shifts_and_preserves_multi_ein_ueis(tmp_path: Path) -> None:
    """Verify v1.7a crosswalk hardening:
    - Dummy DUNS (000010001 / 000000001) never merge unrelated UEIs or trigger fake EIN_MULTI_UEI.
    - CSV-shifted country ('INC.,CHEMONICS INTERNATIONAL INC') & 'NAN' never misclassify U.S. firms as foreign.
    - UEI/DUNS garbage names never overwrite real Prime names (like WFP).
    - NN2NGPDNCK23 / FOREIGN AWARDEES UNDISCLOSED quarantines as REDACTED_AGGREGATE_BUCKET.
    """
    prime_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                # Two unrelated primes sharing dummy DUNS 000010001
                {"recipient_uei": "CHEM00000001", "recipient_duns": "000010001", "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA", "recipient_state_code": "DC", "recipient_zip5": "20004"},
                {"recipient_uei": "CHEM00000001", "recipient_duns": "119560824", "recipient_name_norm": "867714768", "recipient_country_code": "INC.,CHEMONICS INTERNATIONAL INC", "recipient_state_code": "DC", "recipient_zip5": "20004"},
                {"recipient_uei": "WFP000000001", "recipient_duns": "000010001", "recipient_name_norm": "UNITED NATIONS WORLD FOOD PROGRAMME", "recipient_country_code": "USA", "recipient_state_code": None, "recipient_zip5": None},
                {"recipient_uei": "WFP000000001", "recipient_duns": "071550813", "recipient_name_norm": "RC7USPUUVJK3", "recipient_country_code": "NAN", "recipient_state_code": None, "recipient_zip5": None},
                {"recipient_uei": "USCO00000001", "recipient_duns": None, "recipient_name_norm": "ACME CONSULTING LLC", "recipient_country_code": "NAN", "recipient_state_code": "VA", "recipient_zip5": "22209"},
                {"recipient_uei": "NN2NGPDNCK23", "recipient_duns": None, "recipient_name_norm": "FOREIGN AWARDEES UNDISCLOSED", "recipient_country_code": "USA", "recipient_state_code": None, "recipient_zip5": None},
            ]
        ),
        prime_dir / "agency=072_contracts.parquet",
        order_by="recipient_uei",
    )
    summary = build_entity_crosswalk(parquet_root=tmp_path, write_postgres=False)
    assert summary.conflict_count == 0
    with memory_duckdb() as conn:
        rows = {
            r[0]: (r[1], r[2])
            for r in conn.execute(
                f"SELECT uei, canonical_name_norm, entity_class FROM read_parquet('{tmp_path}/normalized/entity_crosswalk.parquet')"
            ).fetchall()
        }
        assert rows["CHEM00000001"] == ("CHEMONICS INTERNATIONAL INC", "FOR_PROFIT")
        assert rows["WFP000000001"] == ("UNITED NATIONS WORLD FOOD PROGRAMME", "FOREIGN_OR_MULTILATERAL")
        assert rows["USCO00000001"] == ("ACME CONSULTING LLC", "FOR_PROFIT")
        assert rows["NN2NGPDNCK23"][1] == "REDACTED_AGGREGATE_BUCKET"


def test_award_rollups_no_double_counting_outlay_status_and_doge_bridge(tmp_path: Path) -> None:
    prime_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                # Master IDV parent ($100M ceiling, $0 direct obligation)
                {
                    "award_kind": "contracts",
                    "generated_unique_award_id": "CONT_IDV_AID_OAA_I_24_0001_7200",
                    "parent_generated_unique_award_id": None,
                    "award_id_piid": "7200AA24D00001",
                    "parent_award_piid": None,
                    "award_id_fain": None,
                    "award_id_uri": None,
                    "modification_number": "0",
                    "action_date": "2024-01-15",
                    "fiscal_year": 2024,
                    "awarding_agency_code": "072",
                    "awarding_sub_agency_code": "7200",
                    "funding_agency_code": "072",
                    "cfda_number": "",
                    "award_type_code": None,
                    "idv_type_code": "B",
                    "action_type_code": None,
                    "federal_action_obligation": 0.0,
                    "base_and_all_options_value": 100_000_000.0,
                    "total_outlayed_amount": None,
                    "period_of_performance_start_date": "2024-01-15",
                    "period_of_performance_current_end_date": "2029-01-14",
                    "recipient_uei": "CHEMONICS001",
                    "recipient_duns": None,
                    "recipient_name": "CHEMONICS",
                    "recipient_name_norm": "CHEMONICS",
                    "recipient_country_code": "USA",
                    "recipient_state_code": "DC",
                    "recipient_zip5": "20004",
                    "pop_country_code": "KEN",
                    "product_or_service_code": "R499",
                    "award_description": "MASTER IDIQ",
                },
                # Child task order #1 ($30M obligated, $25M outlayed -> REPORTED_NONZERO)
                {
                    "award_kind": "contracts",
                    "generated_unique_award_id": "CONT_AWD_TO1_7200_7200AA24D00001",
                    "parent_generated_unique_award_id": "CONT_IDV_AID_OAA_I_24_0001_7200",
                    "award_id_piid": "7200AA24F00010",
                    "parent_award_piid": "7200AA24D00001",
                    "award_id_fain": None,
                    "award_id_uri": None,
                    "modification_number": "0",
                    "action_date": "2024-03-01",
                    "fiscal_year": 2024,
                    "awarding_agency_code": "072",
                    "awarding_sub_agency_code": "7200",
                    "funding_agency_code": "072",
                    "cfda_number": "",
                    "award_type_code": "C",
                    "idv_type_code": None,
                    "action_type_code": None,
                    "federal_action_obligation": 30_000_000.0,
                    "base_and_all_options_value": 30_000_000.0,
                    "total_outlayed_amount": 25_000_000.0,
                    "period_of_performance_start_date": "2024-03-01",
                    "period_of_performance_current_end_date": "2026-03-01",
                    "recipient_uei": "CHEMONICS001",
                    "recipient_duns": None,
                    "recipient_name": "CHEMONICS",
                    "recipient_name_norm": "CHEMONICS",
                    "recipient_country_code": "USA",
                    "recipient_state_code": "DC",
                    "recipient_zip5": "20004",
                    "pop_country_code": "KEN",
                    "product_or_service_code": "R499",
                    "award_description": "TASK ORDER 1",
                },
                # Child task order #2 ($20M obligated, $0 outlayed in FY2024 -> REPORTED_ZERO)
                {
                    "award_kind": "contracts",
                    "generated_unique_award_id": "CONT_AWD_TO2_7200_7200AA24D00001",
                    "parent_generated_unique_award_id": "CONT_IDV_AID_OAA_I_24_0001_7200",
                    "award_id_piid": "DUPPIID999",
                    "parent_award_piid": "7200AA24D00001",
                    "award_id_fain": None,
                    "award_id_uri": None,
                    "modification_number": "0",
                    "action_date": "2024-06-01",
                    "fiscal_year": 2024,
                    "awarding_agency_code": "072",
                    "awarding_sub_agency_code": "7200",
                    "funding_agency_code": "072",
                    "cfda_number": "",
                    "award_type_code": "C",
                    "idv_type_code": None,
                    "action_type_code": None,
                    "federal_action_obligation": 20_000_000.0,
                    "base_and_all_options_value": 20_000_000.0,
                    "total_outlayed_amount": 0.0,
                    "period_of_performance_start_date": "2024-06-01",
                    "period_of_performance_current_end_date": "2026-06-01",
                    "recipient_uei": "CHEMONICS001",
                    "recipient_duns": None,
                    "recipient_name": "CHEMONICS",
                    "recipient_name_norm": "CHEMONICS",
                    "recipient_country_code": "USA",
                    "recipient_state_code": "DC",
                    "recipient_zip5": "20004",
                    "pop_country_code": "KEN",
                    "product_or_service_code": "R499",
                    "award_description": "TASK ORDER 2",
                },
                # Standalone FY2005 award sharing raw PIID DUPPIID999 ($10M, NULL outlay -> UNKNOWN_PRE_FILE_C)
                {
                    "award_kind": "contracts",
                    "generated_unique_award_id": "CONT_AWD_LEGACY_DUPPIID999_7200",
                    "parent_generated_unique_award_id": None,
                    "award_id_piid": "DUPPIID999",
                    "parent_award_piid": None,
                    "award_id_fain": None,
                    "award_id_uri": None,
                    "modification_number": "0",
                    "action_date": "2005-04-01",
                    "fiscal_year": 2005,
                    "awarding_agency_code": "072",
                    "awarding_sub_agency_code": "7200",
                    "funding_agency_code": "072",
                    "cfda_number": "",
                    "award_type_code": "A",
                    "idv_type_code": None,
                    "action_type_code": None,
                    "federal_action_obligation": 10_000_000.0,
                    "base_and_all_options_value": 10_000_000.0,
                    "total_outlayed_amount": None,
                    "period_of_performance_start_date": "2005-04-01",
                    "period_of_performance_current_end_date": "2007-04-01",
                    "recipient_uei": "LEGACY000001",
                    "recipient_duns": "123456789",
                    "recipient_name": "LEGACY CO",
                    "recipient_name_norm": "LEGACY CO",
                    "recipient_country_code": "USA",
                    "recipient_state_code": "DC",
                    "recipient_zip5": "20001",
                    "pop_country_code": "IRQ",
                    "product_or_service_code": "R499",
                    "award_description": "LEGACY CONTRACT",
                },
            ]
        ),
        prime_dir / "agency=072_contracts.parquet",
        order_by="generated_unique_award_id",
    )

    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"kind": "contracts", "agency": "USAID", "award_identifier": "7200AA24F00010", "fpds_agency_id": "7200", "fpds_piid": "7200AA24F00010", "fpds_ref_idv_piid": "7200AA24D00001", "deleted_date": "2025-02-20", "claimed_value": 30_000_000.0, "claimed_savings": 5_000_000.0},
                {"kind": "contracts", "agency": "USAID", "award_identifier": "DUPPIID999", "fpds_agency_id": "7200", "fpds_piid": "DUPPIID999", "fpds_ref_idv_piid": None, "deleted_date": "2025-02-20", "claimed_value": 20_000_000.0, "claimed_savings": 15_000_000.0},
                {"kind": "contracts", "agency": "USAID", "award_identifier": "NONEXISTENT99", "fpds_agency_id": "7200", "fpds_piid": "NONEXISTENT99", "fpds_ref_idv_piid": None, "deleted_date": "2025-02-20", "claimed_value": 1_000_000.0, "claimed_savings": 1_000_000.0},
            ]
        ),
        tmp_path / "doge_receipts.parquet",
        order_by="award_identifier",
    )

    summary = build_award_rollups_and_doge_bridge(parquet_root=tmp_path)
    assert summary.idv_parent_count == 1
    assert summary.child_order_count == 2
    assert summary.standalone_count == 1
    assert summary.control_sum_diff_usd == 0.0
    assert summary.rollup_net_obligated == 60_000_000.0
    assert summary.pre_2019_unknown_outlay_pct == 100.0
    assert summary.doge_unique_matches == 1
    assert summary.doge_ambiguous_matches == 1
    assert summary.doge_unmatched == 1

    with memory_duckdb() as conn:
        fam = conn.execute(
            f"SELECT idv_ceiling_value, children_net_obligated, idv_unexercised_ceiling "
            f"FROM read_parquet('{tmp_path}/normalized/v_idv_family_rollup.parquet')"
        ).fetchone()
        assert fam == (100_000_000.0, 50_000_000.0, 50_000_000.0)


def test_doge_two_step_grant_bridge_fain_regex_and_heuristic_cardinality(tmp_path: Path) -> None:
    """Verify Pass 1 FAIN regex extraction and Pass 2 cardinality-1 grant heuristic + ambiguity quarantine."""
    prime_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    base_grant = {
        "award_kind": "assistance",
        "parent_generated_unique_award_id": None,
        "award_id_piid": None,
        "parent_award_piid": None,
        "award_id_uri": None,
        "modification_number": "0",
        "action_date": "2024-05-01",
        "fiscal_year": 2024,
        "awarding_agency_code": "072",
        "awarding_sub_agency_code": "7200",
        "funding_agency_code": "072",
        "cfda_number": "98.001",
        "award_type_code": "04",
        "idv_type_code": None,
        "action_type_code": None,
        "total_outlayed_amount": 500_000.0,
        "period_of_performance_start_date": "2024-05-01",
        "period_of_performance_current_end_date": "2027-05-01",
        "recipient_duns": None,
        "recipient_country_code": "USA",
        "recipient_state_code": "DC",
        "recipient_zip5": "20004",
        "pop_country_code": "KEN",
        "product_or_service_code": None,
        "award_description": "GRANT",
    }
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {**base_grant, "generated_unique_award_id": "ASST_NON_7200AA24CA00099_7200", "award_id_fain": "7200AA24CA00099", "federal_action_obligation": 4_000_000.0, "base_and_all_options_value": 4_000_000.0, "recipient_uei": "UEIGRANT0001", "recipient_name": "ALPHA AID", "recipient_name_norm": "ALPHA AID"},
                {**base_grant, "generated_unique_award_id": "ASST_NON_HEURISTIC1_7200", "award_id_fain": "7200AA24GR00011", "federal_action_obligation": 3_123_456.78, "base_and_all_options_value": 3_123_456.78, "recipient_uei": "UEIGRANT0002", "recipient_name": "UNIQUE HEALTH NGO", "recipient_name_norm": "UNIQUE HEALTH NGO"},
                {**base_grant, "generated_unique_award_id": "ASST_NON_AMBIG1_7200", "award_id_fain": "7200AA24GR00021", "federal_action_obligation": 2_000_000.0, "base_and_all_options_value": 2_000_000.0, "recipient_uei": "UEIGRANT0003", "recipient_name": "TWIN GRANT NGO", "recipient_name_norm": "TWIN GRANT NGO"},
                {**base_grant, "generated_unique_award_id": "ASST_NON_AMBIG2_7200", "award_id_fain": "7200AA24GR00022", "federal_action_obligation": 2_000_000.0, "base_and_all_options_value": 2_000_000.0, "recipient_uei": "UEIGRANT0003", "recipient_name": "TWIN GRANT NGO", "recipient_name_norm": "TWIN GRANT NGO"},
            ]
        ),
        prime_dir / "agency=072_assistance.parquet",
        order_by="generated_unique_award_id",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                # Pass 1 regex FAIN from description
                {"kind": "grants", "agency": "USAID", "award_identifier": None, "fpds_agency_id": None, "fpds_piid": None, "fpds_ref_idv_piid": None, "recipient_or_vendor": "Alpha Aid", "description": "Termination of 7200AA24CA00099 water program", "fpds_link": None, "deleted_date": "2025-02-20", "claimed_value": 4_000_000.0, "claimed_savings": 3_500_000.0},
                # Pass 2 cardinality-1 heuristic grant match
                {"kind": "grants", "agency": "USAID", "award_identifier": None, "fpds_agency_id": None, "fpds_piid": None, "fpds_ref_idv_piid": None, "recipient_or_vendor": "Unique Health NGO", "description": "No FAIN listed", "fpds_link": None, "deleted_date": "2025-02-20", "claimed_value": 3_123_456.78, "claimed_savings": 2_000_000.0},
                # Pass 2 cardinality-2 collision -> AMBIGUOUS_AWARD_KEY
                {"kind": "grants", "agency": "USAID", "award_identifier": None, "fpds_agency_id": None, "fpds_piid": None, "fpds_ref_idv_piid": None, "recipient_or_vendor": "Twin Grant NGO", "description": "Ambiguous duplicate value", "fpds_link": None, "deleted_date": "2025-02-20", "claimed_value": 2_000_000.0, "claimed_savings": 1_000_000.0},
            ]
        ),
        tmp_path / "doge_receipts.parquet",
        order_by="claimed_value",
    )

    summary = build_award_rollups_and_doge_bridge(parquet_root=tmp_path)
    assert summary.doge_unique_matches == 2
    assert summary.doge_ambiguous_matches == 1
    assert summary.doge_unmatched == 0

    with memory_duckdb() as conn:
        statuses = dict(
            conn.execute(
                f"SELECT join_status, COUNT(*) FROM read_parquet('{tmp_path}/normalized/bridge_doge_to_usaspending.parquet') GROUP BY join_status"
            ).fetchall()
        )
        assert statuses == {"UNIQUE_MATCH": 1, "UNIQUE_HEURISTIC_GRANT_MATCH": 1, "AMBIGUOUS_AWARD_KEY": 1}


def test_unified_subawards_combines_fac_backfill_and_fsrs(tmp_path: Path) -> None:
    fac_dir = tmp_path / "fac"
    sub_dir = tmp_path / "usaspending_subawards" / "fy=2024"
    norm_dir = tmp_path / "normalized"

    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"fiscal_year": 2005, "deflator_to_const_2026": 1.6},
                {"fiscal_year": 2024, "deflator_to_const_2026": 1.0},
            ]
        ),
        norm_dir / "deflators_2026.parquet",
        order_by="fiscal_year",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"report_id": "2005-1", "audit_year": 2005, "auditee_ein": "123456789", "auditee_uei": None, "auditee_duns": "012345678", "auditee_name_norm": "SUB NGO 2005", "auditee_state": "DC", "auditee_zip5": "20001", "cfda_number": "98.001", "award_amount": 1_000_000.0, "is_direct": False, "passthrough_name": "PRIME NGO", "passthrough_id": "SUB-05"},
            ]
        ),
        fac_dir / "fac_single_audits.parquet",
        order_by="audit_year",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"prime_award_unique_key": "ASST_NON_1", "prime_award_id": "7200AA24CA001", "prime_awardee_name": "PRIME 2024", "fiscal_year": 2024, "subawardee_uei_or_duns": "SUBUEI000001", "subawardee_name_norm": "SUB NGO 2024", "subawardee_country_code": "USA", "subawardee_state_code": "VA", "subawardee_zip5": "22209", "subaward_amount": 500_000.0, "subaward_action_date": "2024-05-01"},
            ]
        ),
        sub_dir / "agency=072_subawards.parquet",
        order_by="prime_award_unique_key",
    )

    res = build_unified_subawards(parquet_root=tmp_path)
    assert res.fac_backfill_rows == 1
    assert res.fsrs_rows == 1
    assert res.total_rows == 2

    with memory_duckdb() as conn:
        vals = dict(
            conn.execute(
                f"SELECT source_ledger, subaward_amount_const_2026 "
                f"FROM read_parquet('{tmp_path}/normalized/unified_subawards.parquet')"
            ).fetchall()
        )
        assert vals["FAC_BACKFILL"] == 1_600_000.0
        assert vals["FSRS"] == 500_000.0
