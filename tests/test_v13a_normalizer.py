"""Unit tests for Track 1 (v1.3a) Zero-Download Normalizer Upgrades & Domestic Distillations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.d08_redaction_share_drift import RedactionShareDriftDetector
from ingest.irs990 import parse_single_990_xml
from normalize.awards import build_award_rollups_and_doge_bridge
from normalize.crosswalk import build_entity_crosswalk
from normalize.part_x_asu_scan import classify_part_x_xml_bytes


def test_recursive_3tier_idv_cycle_guard_matoc_pool_and_4tier_outlays(tmp_path: Path) -> None:
    """Verify WITH RECURSIVE (depth 4) rolls grandchild calls onto Master IDV, stops self-loops, caps MATOC pools, and populates outlay_source."""
    p_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    p_dir.mkdir(parents=True)
    norm_dir = tmp_path / "normalized"

    rows = [
        # 1. Master IDV #1 (MATOC Holder A, $50M shared ceiling)
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_7200AA20D00001_072",
            "parent_generated_unique_award_id": None, "award_id_piid": "7200AA20D00001", "parent_award_piid": None,
            "award_id_fain": None, "awarding_agency_code": "072", "awarding_sub_agency_code": "7200",
            "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "A", "idv_type_code": "B", "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "CHEMONICSUE1", "recipient_parent_uei": None, "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20036", "pop_country_code": "KEN",
            "award_description": "GLOBAL HEALTH MATOC", "fiscal_year": 2020, "action_date": "2020-05-10",
            "action_type_code": None, "period_of_performance_start_date": "2020-05-10",
            "period_of_performance_current_end_date": "2025-05-10", "federal_action_obligation": 0.0,
            "base_and_all_options_value": 50_000_000.0, "total_outlayed_amount": None,
        },
        # 2. Master IDV #2 (MATOC Holder B, same office/NAICS/month/PIID stem/$50M shared ceiling)
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_7200AA20D00002_072",
            "parent_generated_unique_award_id": None, "award_id_piid": "7200AA20D00002", "parent_award_piid": None,
            "award_id_fain": None, "awarding_agency_code": "072", "awarding_sub_agency_code": "7200",
            "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "A", "idv_type_code": "B", "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "DAIGLOBALUE2", "recipient_parent_uei": None, "recipient_duns": "222222222",
            "recipient_name_norm": "DAI GLOBAL LLC", "recipient_country_code": "USA",
            "recipient_state_code": "MD", "recipient_zip5": "20814", "pop_country_code": "KEN",
            "award_description": "GLOBAL HEALTH MATOC", "fiscal_year": 2020, "action_date": "2020-05-18",
            "action_type_code": None, "period_of_performance_start_date": "2020-05-18",
            "period_of_performance_current_end_date": "2025-05-18", "federal_action_obligation": 0.0,
            "base_and_all_options_value": 50_000_000.0, "total_outlayed_amount": None,
        },
        # 3. Tier-2 Child BPA IDV under Master IDV #1
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_7200AA21A00010_072",
            "parent_generated_unique_award_id": "CONT_IDV_7200AA20D00001_072", "award_id_piid": "7200AA21A00010",
            "parent_award_piid": "7200AA20D00001", "award_id_fain": None, "awarding_agency_code": "072",
            "awarding_sub_agency_code": "7200", "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "A", "idv_type_code": "E", "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "CHEMONICSUE1", "recipient_parent_uei": None, "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20036", "pop_country_code": "KEN",
            "award_description": "CHILD BPA", "fiscal_year": 2021, "action_date": "2021-03-01",
            "action_type_code": None, "period_of_performance_start_date": "2021-03-01",
            "period_of_performance_current_end_date": "2025-03-01", "federal_action_obligation": 0.0,
            "base_and_all_options_value": 20_000_000.0, "total_outlayed_amount": None,
        },
        # 4. Tier-3 Grandchild Call Order ($12M) under Child BPA -> must roll up to Master IDV #1!
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_AWD_7200AA22F00099_072",
            "parent_generated_unique_award_id": "CONT_IDV_7200AA21A00010_072", "award_id_piid": "7200AA22F00099",
            "parent_award_piid": "7200AA21A00010", "award_id_fain": None, "awarding_agency_code": "072",
            "awarding_sub_agency_code": "7200", "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "C", "idv_type_code": None, "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "CHEMONICSUE1", "recipient_parent_uei": None, "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20036", "pop_country_code": "KEN",
            "award_description": "GRANDCHILD CALL", "fiscal_year": 2022, "action_date": "2022-06-01",
            "action_type_code": None, "period_of_performance_start_date": "2022-06-01",
            "period_of_performance_current_end_date": "2024-06-01", "federal_action_obligation": 12_000_000.0,
            "base_and_all_options_value": 12_000_000.0, "total_outlayed_amount": 10_000_000.0,
        },
        # 5. Direct Child Order ($18M) under MATOC Holder B -> combined pool obligated = $30M, pool unexercised = $20M!
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_AWD_7200AA22F00100_072",
            "parent_generated_unique_award_id": "CONT_IDV_7200AA20D00002_072", "award_id_piid": "7200AA22F00100",
            "parent_award_piid": "7200AA20D00002", "award_id_fain": None, "awarding_agency_code": "072",
            "awarding_sub_agency_code": "7200", "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "C", "idv_type_code": None, "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "DAIGLOBALUE2", "recipient_parent_uei": None, "recipient_duns": "222222222",
            "recipient_name_norm": "DAI GLOBAL LLC", "recipient_country_code": "USA",
            "recipient_state_code": "MD", "recipient_zip5": "20814", "pop_country_code": "KEN",
            "award_description": "DIRECT CHILD ORDER", "fiscal_year": 2022, "action_date": "2022-07-01",
            "action_type_code": None, "period_of_performance_start_date": "2022-07-01",
            "period_of_performance_current_end_date": "2024-07-01", "federal_action_obligation": 18_000_000.0,
            "base_and_all_options_value": 18_000_000.0, "total_outlayed_amount": 15_000_000.0,
        },
        # 6. Legacy self-referencing IDV (parent_award_piid == award_id_piid) -> cycle guard must terminate cleanly!
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_SELF_LOOP_072",
            "parent_generated_unique_award_id": "CONT_IDV_SELF_LOOP_072", "award_id_piid": "SELFLOOP01",
            "parent_award_piid": "SELFLOOP01", "award_id_fain": None, "awarding_agency_code": "072",
            "awarding_sub_agency_code": "7200", "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "A", "idv_type_code": "B", "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541990", "extent_competed_code": "A",
            "recipient_uei": "SELFUEI00001", "recipient_parent_uei": None, "recipient_duns": "333333333",
            "recipient_name_norm": "LEGACY SELF LOOP CORP", "recipient_country_code": "USA",
            "recipient_state_code": "VA", "recipient_zip5": "22201", "pop_country_code": "UGA",
            "award_description": "SELF LOOP", "fiscal_year": 2008, "action_date": "2008-05-01",
            "action_type_code": None, "period_of_performance_start_date": "2008-05-01",
            "period_of_performance_current_end_date": "2012-05-01", "federal_action_obligation": 5_000_000.0,
            "base_and_all_options_value": 5_000_000.0, "total_outlayed_amount": None,
        },
        # 7. Legacy pre-2017 closed standalone award -> CONVERGED_31USC1552_CLOSED
        {
            "award_kind": "grant", "generated_unique_award_id": "ASST_NON_OLD_2012_072",
            "parent_generated_unique_award_id": None, "award_id_piid": None, "parent_award_piid": None,
            "award_id_fain": "AID-OAA-A-12-00001", "awarding_agency_code": "072", "awarding_sub_agency_code": "7200",
            "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "05", "idv_type_code": None, "cfda_number": "98.001",
            "product_or_service_code": None, "naics_code": None, "extent_competed_code": None,
            "recipient_uei": "OLDNGOUEI001", "recipient_parent_uei": None, "recipient_duns": "444444444",
            "recipient_name_norm": "LEGACY HEALTH NGO", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20005", "pop_country_code": "GHA",
            "award_description": "CLOSED LEGACY", "fiscal_year": 2012, "action_date": "2012-06-01",
            "action_type_code": None, "period_of_performance_start_date": "2012-06-01",
            "period_of_performance_current_end_date": "2016-09-30", "federal_action_obligation": 4_000_000.0,
            "base_and_all_options_value": None, "total_outlayed_amount": None,
        },
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(rows), p_dir / "agency=072_contracts.parquet", order_by="generated_unique_award_id")

    summary = build_award_rollups_and_doge_bridge(parquet_root=tmp_path, out_dir=norm_dir, write_postgres=False)
    assert summary.control_sum_diff_usd == 0.0

    with memory_duckdb() as conn:
        fam = dict(
            conn.execute(
                f"SELECT idv_unique_award_id, (children_net_obligated, max_tree_depth, shared_matoc_pool_id, matoc_pool_holder_count, matoc_pool_unexercised_ceiling) "
                f"FROM read_parquet('{norm_dir / 'v_idv_family_rollup.parquet'}')"
            ).fetchall()
        )
        # Master IDV #1 received $12M from Tier-3 grandchild call (max_tree_depth=2), and shares MATOC pool with Holder B ($50M - $30M = $20M)!
        m1 = fam["CONT_IDV_7200AA20D00001_072"]
        assert float(m1[0]) == 12_000_000.0
        assert int(m1[1]) == 2
        assert m1[2] is not None and str(m1[2]).startswith("MATOC:")
        assert int(m1[3]) == 2
        assert float(m1[4]) == 20_000_000.0

        # Self-loop IDV terminated cleanly at depth 0
        sl = fam["CONT_IDV_SELF_LOOP_072"]
        assert float(sl[0]) == 0.0

        # 4-tier outlay cascade populated CONVERGED_31USC1552_CLOSED while keeping raw cumulative_outlays NULL!
        st_row = conn.execute(
            f"SELECT cumulative_outlays, outlay_status, effective_outlay_usd, outlay_source "
            f"FROM read_parquet('{norm_dir / 'awards_standalone.parquet'}') WHERE generated_unique_award_id = 'ASST_NON_OLD_2012_072'"
        ).fetchone()
        assert st_row[0] is None
        assert st_row[1] == "UNKNOWN_PRE_FILE_C"
        assert float(st_row[2]) == 4_000_000.0
        assert st_row[3] == "CONVERGED_31USC1552_CLOSED"


def test_non_fac_duns_uei_2022_award_span_and_redacted_quarantine(tmp_path: Path) -> None:
    """Verify multi-year 2022-04-04 span bridges FOR_PROFIT DUNS->UEI without FAC and quarantines LN9PU5M2YZN5."""
    p_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2022"
    p_dir.mkdir(parents=True)
    rows = [
        # Pre-April-2022 mod has ONLY DUNS
        {
            "generated_unique_award_id": "CONT_AWD_CHEM_SPAN_1", "action_date": "2021-05-01", "fiscal_year": 2021,
            "action_type_code": None, "recipient_uei": None, "recipient_duns": "072647493",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20036",
        },
        # Post-April-2022 mod on SAME award has ONLY UEI -> must bridge DUNS<->UEI!
        {
            "generated_unique_award_id": "CONT_AWD_CHEM_SPAN_1", "action_date": "2023-05-01", "fiscal_year": 2023,
            "action_type_code": None, "recipient_uei": "CHEMUEI12345", "recipient_duns": None,
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20036",
        },
        # Redacted placeholder -> must appear as quarantined REDACTED_AGGREGATE_BUCKET singleton!
        {
            "generated_unique_award_id": "ASST_NON_RED_1", "action_date": "2024-01-01", "fiscal_year": 2024,
            "action_type_code": None, "recipient_uei": "LN9PU5M2YZN5", "recipient_duns": None,
            "recipient_name_norm": "MISCELLANEOUS FOREIGN AWARDEES", "recipient_country_code": "SYR",
            "recipient_state_code": None, "recipient_zip5": None,
        },
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(rows), p_dir / "agency=072_contracts.parquet", order_by="generated_unique_award_id")

    cw_sum = build_entity_crosswalk(parquet_root=tmp_path, out_dir=tmp_path / "normalized", write_postgres=False)
    assert cw_sum.award_2022_span_edges == 1
    assert cw_sum.for_profit_duns_to_uei_continuity == 1.0
    assert cw_sum.redacted_bucket_count == 1
    assert cw_sum.entity_class_counts["REDACTED_AGGREGATE_BUCKET"] == 1


def test_d08_redaction_share_drift_flags_sudden_surge_and_ignores_standing_conflict_zone() -> None:
    """Verify d08 catches +50pp/$30M within-cell step surges and ignores standing 90% conflict-zone masking."""
    rng = np.random.default_rng(77)
    rows = []
    # 120 clean cells (including standing 90% conflict-zone masking with zero step jump)
    for i in range(120):
        base = 0.90 if i < 20 else float(rng.uniform(0.0, 0.10))
        for fy in range(2016, 2025):
            tot = 40_000_000.0
            sh = float(np.clip(base + rng.normal(0.0, 0.02), 0.0, 1.0))
            rows.append(
                {
                    "awarding_office_code": f"OFF{i:03d}",
                    "awarding_office_name": f"Office {i}",
                    "pop_country_code": "SYR" if i < 20 else "KEN",
                    "fiscal_year": fy,
                    "total_obligated_const_2026": tot,
                    "redacted_obligated_const_2026": tot * sh,
                }
            )
    # 6 planted sustained masking regime shifts (+57pp / +$34M/yr across FY2023-FY2024 after 7 years at ~5%)
    for j in range(6):
        for fy in range(2016, 2025):
            sh = 0.62 if fy >= 2023 else 0.05
            tot = 60_000_000.0
            rows.append(
                {
                    "awarding_office_code": f"SURGE{j}",
                    "awarding_office_name": f"Surge Bureau {j}",
                    "pop_country_code": "COL",
                    "fiscal_year": fy,
                    "total_obligated_const_2026": tot,
                    "redacted_obligated_const_2026": tot * sh,
                }
            )

    with memory_duckdb() as conn:
        conn.register("v_d08_redaction_panel", pa.Table.from_pylist(rows))
        det = RedactionShareDriftDetector(n_permutations=200, seed=42)
        leads = det.run(conn)
        rep = det.validate(conn)

    assert leads.num_rows == 6
    assert all(a.startswith("REDACTION_DRIFT:SURGE") for a in leads.column("award_identifier").to_pylist())
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.05


def test_part_x_asu_typo_assests_and_line_11g_col_b_vs_col_c_split() -> None:
    """Verify IRS MeF XSD typo `NoDonorRstrNetAssestsEOYAmt` and Part IX Line 11g Col B vs Col C parsing."""
    xml_typo = b"""<?xml version="1.0" encoding="utf-8"?>
    <Return xmlns="http://www.irs.gov/efile">
      <ReturnHeader>
        <TaxPeriodEndDt>2018-06-30</TaxPeriodEndDt>
        <TaxYr>2017</TaxYr>
        <ReturnTypeCd>990</ReturnTypeCd>
        <Filer><EIN>231664406</EIN><BusinessName><BusinessNameLine1Txt>PHDC TEST</BusinessNameLine1Txt></BusinessName></Filer>
      </ReturnHeader>
      <ReturnData>
        <IRS990>
          <CYTotalRevenueAmt>50000000</CYTotalRevenueAmt>
          <CYTotalExpensesAmt>48000000</CYTotalExpensesAmt>
          <TotalFunctionalExpensesGrp>
            <TotalAmt>48000000</TotalAmt>
            <ProgramServicesAmt>43000000</ProgramServicesAmt>
            <ManagementAndGeneralAmt>5000000</ManagementAndGeneralAmt>
            <FundraisingAmt>0</FundraisingAmt>
          </TotalFunctionalExpensesGrp>
          <FeesForServicesOtherGrp>
            <TotalAmt>24000000</TotalAmt>
            <ProgramServicesAmt>22500000</ProgramServicesAmt>
            <ManagementAndGeneralAmt>1500000</ManagementAndGeneralAmt>
          </FeesForServicesOtherGrp>
          <NoDonorRstrNetAssestsEOYAmt>12000000</NoDonorRstrNetAssestsEOYAmt>
        </IRS990>
      </ReturnData>
    </Return>"""

    is_two, tag = classify_part_x_xml_bytes(xml_typo)
    assert is_two is True and tag == "NoDonorRstrNetAssestsEOYAmt"

    core, *_ = parse_single_990_xml(xml_typo, object_id="test_phdc", fac_eins={"231664406"}, usasp_name_zips=set())
    assert core is not None
    assert core["other_fees_part_ix_11g"] == 24_000_000.0
    assert core["other_fees_11g_prog"] == 22_500_000.0
    assert core["other_fees_11g_mgmt"] == 1_500_000.0
    assert core["asu_2016_14_part_x_two_class"] is True

    # Legacy 3-class Part X XML must return False
    is_two_legacy, leg_tag = classify_part_x_xml_bytes(b"<IRS990><UnrestrictedNetAssetsEOYAmt>100</UnrestrictedNetAssetsEOYAmt></IRS990>")
    assert is_two_legacy is False and leg_tag == "UnrestrictedNetAssetsEOYAmt"
