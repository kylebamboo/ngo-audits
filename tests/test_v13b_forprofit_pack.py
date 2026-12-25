"""Unit tests for Track 2 (v1.3b): Beltway For-Profit Prime Pack (DOL Form 5500, SEC EDGAR, d09, profiler)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa

from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.d09_forprofit_retention_and_insider import ForProfitRetentionAndInsiderDetector
from ingest.dol_form5500 import deduplicate_and_rollup_erisa_annual
from ingest.sec_edgar import parse_exhibit21_html, parse_form4_xml
from runbook.profiler import profile_entity, profile_forprofit_prime


def test_dol_form5500_dedup_latest_ack_and_max_headcount_never_sum() -> None:
    """Verify amended filings deduplicate to latest ack_id and headcount uses MAX across plans, NEVER SUM."""
    raw = [
        # Amended 401(k) PN 001: older ack_id must be dropped!
        {
            "ack_id": "20240701090000P001", "plan_year": 2023, "form_plan_year_begin_date": "2023-01-01",
            "spons_dfe_ein": "521052391", "spons_dfe_pn": "001", "sponsor_name": "CHEMONICS INTERNATIONAL INC",
            "sponsor_name_norm": "CHEMONICS INTERNATIONAL INC", "sponsor_state": "DC", "sponsor_zip5": "20003",
            "plan_name": "401K PLAN", "is_pension_plan": True, "is_esop_plan": False,
            "type_pension_bnft_code": "2J", "type_welfare_bnft_code": None,
            "tot_partcp_boy_cnt": 1500, "tot_active_partcp_cnt": 1400, "rtd_sep_partcp_rcvg_cnt": 10,
            "rtd_sep_partcp_fut_cnt": 300, "emplr_contrib_income_amt": 5_000_000.0,
            "emplr_sec_boy_amt": None, "emplr_sec_eoy_amt": None, "acquis_indbt_eoy_amt": None,
            "tot_assets_eoy_amt": 200_000_000.0, "tot_liabilities_eoy_amt": 0.0, "tot_admin_expenses_amt": 100_000.0,
            "loans_in_default_ind": False, "loans_in_default_amt": None,
            "party_in_int_not_rptd_ind": False, "party_in_int_not_rptd_amt": None,
            "fail_transmit_contrib_ind": False, "loss_discv_dur_year_ind": False, "match_anchor": "CHEMONICS",
        },
        # Latest amended 401(k) PN 001: 1,600 active
        {
            "ack_id": "20241015120000P001", "plan_year": 2023, "form_plan_year_begin_date": "2023-01-01",
            "spons_dfe_ein": "521052391", "spons_dfe_pn": "001", "sponsor_name": "CHEMONICS INTERNATIONAL INC",
            "sponsor_name_norm": "CHEMONICS INTERNATIONAL INC", "sponsor_state": "DC", "sponsor_zip5": "20003",
            "plan_name": "401K PLAN", "is_pension_plan": True, "is_esop_plan": False,
            "type_pension_bnft_code": "2J", "type_welfare_bnft_code": None,
            "tot_partcp_boy_cnt": 1550, "tot_active_partcp_cnt": 1600, "rtd_sep_partcp_rcvg_cnt": 12,
            "rtd_sep_partcp_fut_cnt": 350, "emplr_contrib_income_amt": 8_000_000.0,
            "emplr_sec_boy_amt": None, "emplr_sec_eoy_amt": None, "acquis_indbt_eoy_amt": None,
            "tot_assets_eoy_amt": 220_000_000.0, "tot_liabilities_eoy_amt": 0.0, "tot_admin_expenses_amt": 150_000.0,
            "loans_in_default_ind": False, "loans_in_default_amt": None,
            "party_in_int_not_rptd_ind": False, "party_in_int_not_rptd_amt": None,
            "fail_transmit_contrib_ind": False, "loss_discv_dur_year_ind": False, "match_anchor": "CHEMONICS",
        },
        # ESOP PN 002: 1,500 active + $450M employer securities + $120M leveraged ESOP debt
        {
            "ack_id": "20241015120500P002", "plan_year": 2023, "form_plan_year_begin_date": "2023-01-01",
            "spons_dfe_ein": "521052391", "spons_dfe_pn": "002", "sponsor_name": "CHEMONICS INTERNATIONAL INC",
            "sponsor_name_norm": "CHEMONICS INTERNATIONAL INC", "sponsor_state": "DC", "sponsor_zip5": "20003",
            "plan_name": "CHEMONICS ESOP", "is_pension_plan": True, "is_esop_plan": True,
            "type_pension_bnft_code": "2P", "type_welfare_bnft_code": None,
            "tot_partcp_boy_cnt": 1480, "tot_active_partcp_cnt": 1500, "rtd_sep_partcp_rcvg_cnt": 5,
            "rtd_sep_partcp_fut_cnt": 420, "emplr_contrib_income_amt": 12_000_000.0,
            "emplr_sec_boy_amt": 410_000_000.0, "emplr_sec_eoy_amt": 450_000_000.0, "acquis_indbt_eoy_amt": 120_000_000.0,
            "tot_assets_eoy_amt": 470_000_000.0, "tot_liabilities_eoy_amt": 120_000_000.0, "tot_admin_expenses_amt": 250_000.0,
            "loans_in_default_ind": False, "loans_in_default_amt": None,
            "party_in_int_not_rptd_ind": True, "party_in_int_not_rptd_amt": 75_000.0,
            "fail_transmit_contrib_ind": False, "loss_discv_dur_year_ind": False, "match_anchor": "CHEMONICS",
        },
        # Medical welfare plan PN 501: 1,550 active (must NOT add to headcount or pension contributions!)
        {
            "ack_id": "20241015121000P501", "plan_year": 2023, "form_plan_year_begin_date": "2023-01-01",
            "spons_dfe_ein": "521052391", "spons_dfe_pn": "501", "sponsor_name": "CHEMONICS INTERNATIONAL INC",
            "sponsor_name_norm": "CHEMONICS INTERNATIONAL INC", "sponsor_state": "DC", "sponsor_zip5": "20003",
            "plan_name": "MEDICAL WELFARE PLAN", "is_pension_plan": False, "is_esop_plan": False,
            "type_pension_bnft_code": None, "type_welfare_bnft_code": "4A",
            "tot_partcp_boy_cnt": 1500, "tot_active_partcp_cnt": 1550, "rtd_sep_partcp_rcvg_cnt": 0,
            "rtd_sep_partcp_fut_cnt": 20, "emplr_contrib_income_amt": 30_000_000.0,
            "emplr_sec_boy_amt": None, "emplr_sec_eoy_amt": None, "acquis_indbt_eoy_amt": None,
            "tot_assets_eoy_amt": None, "tot_liabilities_eoy_amt": None, "tot_admin_expenses_amt": None,
            "loans_in_default_ind": False, "loans_in_default_amt": None,
            "party_in_int_not_rptd_ind": False, "party_in_int_not_rptd_amt": None,
            "fail_transmit_contrib_ind": False, "loss_discv_dur_year_ind": False, "match_anchor": "CHEMONICS",
        },
    ]
    sched_c = [
        {"ack_id": "20240701090000P001", "plan_year": 2023, "spons_dfe_ein": "521052391", "spons_dfe_pn": "001", "direct_comp_amt": 999_999.0},  # superseded!
        {"ack_id": "20241015120500P002", "plan_year": 2023, "spons_dfe_ein": "521052391", "spons_dfe_pn": "002", "direct_comp_amt": 185_000.0},
    ]
    dedup, annual = deduplicate_and_rollup_erisa_annual(raw, sched_c)
    assert len(dedup) == 3  # PN 001 amended deduplicated!
    assert len(annual) == 1
    row = annual[0]
    assert row["us_active_headcount_proxy"] == 1600  # MAX(1600, 1500, 1550), NOT 4,650!
    assert row["separated_partcp_fut_proxy"] == 420
    assert row["pension_emplr_contrib_usd"] == 20_000_000.0  # 8M + 12M (excludes $30M welfare PN 501!)
    assert row["esop_emplr_sec_eoy_usd"] == 450_000_000.0
    assert row["esop_acquis_indbt_eoy_usd"] == 120_000_000.0
    assert row["has_esop_plan"] is True
    assert row["has_party_in_interest_violation"] is True
    assert row["schedule_c_direct_fees_usd"] == 185_000.0  # superseded ack_id excluded!


def test_sec_exhibit21_and_form4_open_sale_vs_code_f_and_10b5_1() -> None:
    """Verify Exhibit 21 HTML parsing and Form 4 Code 'S' open-market vs Code 'F' tax withholding & aff10b5One."""
    ex21_html = b"""
    <html><body><table>
      <tr><th>Name of Subsidiary</th><th>Jurisdiction of Incorporation</th></tr>
      <tr><td>Management Systems International, Inc.</td><td>District of Columbia</td></tr>
      <tr><td>Tetra Tech ES, Inc.</td><td>Delaware</td></tr>
    </table></body></html>
    """
    subs = parse_exhibit21_html(ex21_html)
    assert len(subs) == 2
    assert subs[0] == ("Management Systems International, Inc.", "District of Columbia")

    f4_xml = b"""<?xml version="1.0"?>
    <ownershipDocument>
      <aff10b5One>0</aff10b5One>
      <reportingOwner>
        <reportingOwnerId><rptOwnerName>DOE JANE</rptOwnerName></reportingOwnerId>
        <reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
      </reportingOwner>
      <nonDerivativeTable>
        <nonDerivativeTransaction>
          <transactionDate><value>2025-01-10</value></transactionDate>
          <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>10000</value></transactionShares>
            <transactionPricePerShare><value>50.00</value></transactionPricePerShare>
            <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
          </transactionAmounts>
        </nonDerivativeTransaction>
        <nonDerivativeTransaction>
          <transactionDate><value>2025-01-11</value></transactionDate>
          <transactionCoding><transactionCode>F</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>5000</value></transactionShares>
            <transactionPricePerShare><value>50.00</value></transactionPricePerShare>
            <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
          </transactionAmounts>
        </nonDerivativeTransaction>
      </nonDerivativeTable>
    </ownershipDocument>
    """
    txs = parse_form4_xml(f4_xml, cik="0000831641", ein="954148514", ticker="TTEK", accession_number="0001", filing_date="2025-01-12")
    assert len(txs) == 2
    assert txs[0]["transaction_code"] == "S" and txs[0]["is_open_market_sale"] is True and txs[0]["aff_10b5_1"] is False
    assert txs[0]["transaction_value_usd"] == 500_000.0
    assert txs[1]["transaction_code"] == "F" and txs[1]["is_open_market_sale"] is False


def test_profiler_auto_mounts_for_profit_prime_pack(tmp_path: Path) -> None:
    """Verify Step 0 profiler auto-mounts packs/for_profit_prime.yaml and 4-item checklist on FOR_PROFIT primes."""
    sec_dir = tmp_path / "sec_edgar"
    dol_dir = tmp_path / "dol_form5500"
    norm_dir = tmp_path / "normalized"
    sec_dir.mkdir()
    dol_dir.mkdir()
    norm_dir.mkdir()

    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([
            {"cik": "0001362004", "ein": "223661438", "ticker": "ICFI", "entity_name": "ICF International, Inc.", "entity_name_norm": "ICF INTERNATIONAL INC", "sic": "8742", "sic_description": "MANAGEMENT CONSULTING", "state_of_inc": "DE", "fiscal_year_end": "1231", "latest_10k_date": "2026-02-27", "latest_def14a_date": "2026-04-15"}
        ]),
        sec_dir / "sec_prime_entities.parquet",
        order_by="cik",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([
            {"spons_dfe_ein": "521052391", "plan_year": 2024, "sponsor_name_norm": "CHEMONICS INTERNATIONAL INC", "match_anchor": "CHEMONICS", "has_esop_plan": True, "us_active_headcount_proxy": 1800, "esop_emplr_sec_eoy_usd": 500_000_000.0, "has_party_in_interest_violation": False, "has_defaulted_loan": False}
        ]),
        dol_dir / "forprofit_erisa_annual.parquet",
        order_by="spons_dfe_ein",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([
            {"canonical_entity_id": "id-1", "ein": "223661438", "duns": "072648579", "uei": "K76NME5D2UK8", "canonical_name_norm": "ICF INTERNATIONAL INC", "entity_class": "FOR_PROFIT"}
        ]),
        norm_dir / "entity_crosswalk.parquet",
        order_by="canonical_entity_id",
    )

    p_pub = profile_entity("22-3661438", parquet_root=tmp_path)
    assert p_pub["entity_class"] == "FOR_PROFIT"
    assert p_pub["tax_archetype"] == "PUBLIC_SEC_FILER"
    assert "packs/for_profit_prime.yaml" in p_pub["mounted_domain_packs"]
    assert "FAR_CONTRACT_TYPE_MIX" in p_pub["slot_bindings"]["Harmless_Accounting_Checklist"]

    p_esop = profile_forprofit_prime("CHEMONICS", parquet_root=tmp_path)
    assert p_esop["tax_archetype"] == "PRIVATE_ERISA_ESOP_FILER"
    assert p_esop["dol_erisa_summary"]["has_esop_plan"] is True


def test_d09_two_arm_forprofit_detector_permutation_gate() -> None:
    """Verify d09 flags planted pass-through compression + pre-termination Form 4 clusters while ignoring 10b5-1 & stable primes."""
    rng = np.random.default_rng(101)
    # 1. Arm A panel: 30 clean primes + 4 planted compression/SG&A-surge primes
    d09a_rows = []
    for i in range(30):
        for fy in range(2017, 2025):
            d09a_rows.append({
                "entity_key": f"CLEAN_{i:02d}", "canonical_entity_id": f"cid-{i}", "ein": f"100000{i:03d}", "uei": f"UEICLEAN{i:04d}",
                "entity_name_norm": f"CLEAN PRIME {i}", "fiscal_year": fy, "career_inflow_usd": 120_000_000.0,
                "effective_outlay_usd": 15_000_000.0, "subawards_issued_usd": float(15_000_000.0 * rng.uniform(0.35, 0.45)),
                "sga_ratio": float(rng.uniform(0.14, 0.16)), "esop_compliance_flag": False, "esop_emplr_sec_eoy_usd": None,
            })
    for j in range(4):
        for fy in range(2017, 2025):
            is_late = fy >= 2021
            d09a_rows.append({
                "entity_key": f"COMP_{j}", "canonical_entity_id": f"cid-c{j}", "ein": f"900000{j:03d}", "uei": f"UEICOMP{j:05d}",
                "entity_name_norm": f"COMPRESSED PRIME {j}", "fiscal_year": fy, "career_inflow_usd": 200_000_000.0,
                "effective_outlay_usd": 25_000_000.0,
                "subawards_issued_usd": 2_000_000.0 if is_late else 12_500_000.0,  # 50% -> 8% (-42pp!)
                "sga_ratio": 0.24 if is_late else 0.14,  # +10pp SG&A drift
                "esop_compliance_flag": False, "esop_emplr_sec_eoy_usd": None,
            })

    # 2. Arm B Form 4 sales + termination events: 4 planted discretionary pre-termination clusters + 1 benign 10b5-1 issuer
    sales_rows = []
    event_rows = []
    start_d = date(2021, 1, 15)
    for j in range(4):
        cik = f"000900000{j}"
        ev_d = date(2025, 2, 15)
        event_rows.append({"cik": cik, "ticker": f"PRM{j}", "ein": f"80000000{j}", "event_date": ev_d.isoformat(), "event_amount_usd": -25_000_000.0, "event_source": "DOGE", "award_id": f"AWD_{j}"})
        # Light routine sales across 2021-2024 (~$50k/quarter)
        for q in range(14):
            td = start_d + timedelta(days=q * 95)
            sales_rows.append({"cik": cik, "ticker": f"PRM{j}", "ein": f"80000000{j}", "transaction_date": td.isoformat(), "insider_name_norm": "EXEC A", "insider_title": "VP", "transaction_code": "S", "is_open_market_sale": True, "aff_10b5_1": False, "transaction_value_usd": 40_000.0, "accession_number": f"acc-{j}-{q}"})
        # Sharp discretionary selling cluster from 3 executives 20 days before termination ($1.8M total!)
        for k_ins, nm in enumerate(["CEO ALPHA", "CFO BETA", "COO GAMMA"]):
            td = ev_d - timedelta(days=15 + k_ins * 7)
            sales_rows.append({"cik": cik, "ticker": f"PRM{j}", "ein": f"80000000{j}", "transaction_date": td.isoformat(), "insider_name_norm": nm, "insider_title": "EXEC", "transaction_code": "S", "is_open_market_sale": True, "aff_10b5_1": False, "transaction_value_usd": 600_000.0, "accession_number": f"acc-surge-{j}-{k_ins}"})

    # Benign issuer whose ONLY pre-termination sales were pre-scheduled Rule 10b5-1 -> MUST NOT TRIGGER!
    ev_d = date(2025, 2, 15)
    event_rows.append({"cik": "0008888888", "ticker": "SAFE1", "ein": "777777777", "event_date": ev_d.isoformat(), "event_amount_usd": -30_000_000.0, "event_source": "DOGE", "award_id": "AWD_SAFE"})
    for k_ins, nm in enumerate(["CEO SAFE", "CFO SAFE"]):
        td = ev_d - timedelta(days=10 + k_ins * 5)
        sales_rows.append({"cik": "0008888888", "ticker": "SAFE1", "ein": "777777777", "transaction_date": td.isoformat(), "insider_name_norm": nm, "insider_title": "EXEC", "transaction_code": "S", "is_open_market_sale": True, "aff_10b5_1": True, "transaction_value_usd": 1_500_000.0, "accession_number": f"acc-safe-{k_ins}"})

    with memory_duckdb() as conn:
        conn.register("v_d09a_forprofit_panel", pa.Table.from_pylist(d09a_rows))
        conn.register("v_d09b_form4_sales", pa.Table.from_pylist(sales_rows))
        conn.register("v_d09b_termination_events", pa.Table.from_pylist(event_rows))
        det = ForProfitRetentionAndInsiderDetector(n_permutations=200, seed=42)
        leads = det.run(conn)
        rep = det.validate(conn)

    ids = set(leads.column("award_identifier").to_pylist())
    # Assert 100% seeded recall across both arms (4/4 d09a + 4/4 d09b) and 0% false positives on 10b5-1 SAFE1!
    assert {f"D09A_RETENTION:COMP_{j}" for j in range(4)}.issubset(ids)
    assert {f"D09B_FORM4:PRM{j}:2025-02-15" for j in range(4)}.issubset(ids)
    assert leads.num_rows == 8
    assert not any("SAFE1" in x for x in ids)
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.05


def test_fpds_idv_ceiling_sums_modification_deltas_not_max(tmp_path: Path) -> None:
    """Regression test distilled from Chemonics GHSC-PSM: FPDS base_and_all_options_value is a per-mod delta."""
    from normalize.awards import build_award_rollups_and_doge_bridge

    p_dir = tmp_path / "usaspending_prime" / "decade=2020s" / "fy=2024"
    p_dir.mkdir(parents=True)
    rows = [
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_AIDOAAI1500004_7200",
            "parent_generated_unique_award_id": None, "award_id_piid": "AIDOAAI1500004", "parent_award_piid": None,
            "award_id_fain": None, "awarding_agency_code": "072", "awarding_sub_agency_code": "7200",
            "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA", "funding_agency_code": "072",
            "award_type_code": "A", "idv_type_code": "B", "cfda_number": None, "product_or_service_code": "R499",
            "naics_code": "541614", "extent_competed_code": "A", "recipient_uei": "CHEMUEI12345",
            "recipient_parent_uei": "CHEMUEI12345", "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20003", "pop_country_code": "KEN",
            "award_description": "GHSC-PSM MOD 0", "fiscal_year": 2015, "action_date": "2015-04-15",
            "action_type_code": None, "period_of_performance_start_date": "2015-04-15",
            "period_of_performance_current_end_date": "2023-11-20", "federal_action_obligation": 0.0,
            "base_and_all_options_value": 9_500_000_000.0, "total_outlayed_amount": None,
        },
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_IDV_AIDOAAI1500004_7200",
            "parent_generated_unique_award_id": None, "award_id_piid": "AIDOAAI1500004", "parent_award_piid": None,
            "award_id_fain": None, "awarding_agency_code": "072", "awarding_sub_agency_code": "7200",
            "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA", "funding_agency_code": "072",
            "award_type_code": "A", "idv_type_code": "B", "cfda_number": None, "product_or_service_code": "R499",
            "naics_code": "541614", "extent_competed_code": "A", "recipient_uei": "CHEMUEI12345",
            "recipient_parent_uei": "CHEMUEI12345", "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20003", "pop_country_code": "KEN",
            "award_description": "GHSC-PSM MOD 13 BRIDGE RAISE", "fiscal_year": 2024, "action_date": "2024-06-11",
            "action_type_code": "W", "period_of_performance_start_date": "2015-04-15",
            "period_of_performance_current_end_date": "2026-11-20", "federal_action_obligation": 0.0,
            "base_and_all_options_value": 3_212_740_000.0, "total_outlayed_amount": None,
        },
        {
            "award_kind": "contract", "generated_unique_award_id": "CONT_AWD_GHSC_TO1_7200",
            "parent_generated_unique_award_id": "CONT_IDV_AIDOAAI1500004_7200", "award_id_piid": "TO0001",
            "parent_award_piid": "AIDOAAI1500004", "award_id_fain": None, "awarding_agency_code": "072",
            "awarding_sub_agency_code": "7200", "awarding_office_code": "7200AA", "awarding_office_name": "USAID M/OAA",
            "funding_agency_code": "072", "award_type_code": "C", "idv_type_code": None, "cfda_number": None,
            "product_or_service_code": "R499", "naics_code": "541614", "extent_competed_code": "A",
            "recipient_uei": "CHEMUEI12345", "recipient_parent_uei": "CHEMUEI12345", "recipient_duns": "111111111",
            "recipient_name_norm": "CHEMONICS INTERNATIONAL INC", "recipient_country_code": "USA",
            "recipient_state_code": "DC", "recipient_zip5": "20003", "pop_country_code": "KEN",
            "award_description": "GHSC TASK ORDER", "fiscal_year": 2024, "action_date": "2024-07-01",
            "action_type_code": None, "period_of_performance_start_date": "2024-07-01",
            "period_of_performance_current_end_date": "2026-07-01", "federal_action_obligation": 10_789_953_740.84,
            "base_and_all_options_value": 10_789_953_740.84, "total_outlayed_amount": 5_000_000_000.0,
        },
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(rows), p_dir / "agency=072_contracts.parquet", order_by="generated_unique_award_id")
    norm_dir = tmp_path / "normalized"
    summary = build_award_rollups_and_doge_bridge(parquet_root=tmp_path, out_dir=norm_dir, write_postgres=False)
    assert summary.control_sum_diff_usd == 0.0
    with memory_duckdb() as conn:
        row = conn.execute(
            f"SELECT CAST(idv_ceiling_value AS DOUBLE), CAST(children_net_obligated AS DOUBLE), CAST(matoc_pool_unexercised_ceiling AS DOUBLE) "
            f"FROM read_parquet('{norm_dir / 'v_idv_family_rollup.parquet'}') WHERE idv_unique_award_id = 'CONT_IDV_AIDOAAI1500004_7200'"
        ).fetchone()
        assert row[0] == 12_712_740_000.0  # SUM($9.5B + $3.21274B), NOT MAX($9.5B)!
        assert round(row[2], 2) == round(12_712_740_000.0 - 10_789_953_740.84, 2)  # +$1.92B unexercised!


def test_local_sec_two_tier_expansion_from_synthetic_companyfacts_zip(tmp_path: Path) -> None:
    """Verify zero-network two-tier SEC extraction writes compact Tier-1 index + Tier-2 matched vendor XBRL."""
    import json
    import zipfile

    from ingest.sec_local_bulk import ingest_local_sec_two_tier

    sub_p = tmp_path / "submissions_entities.parquet"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([
            {
                "cik": "0000831641", "entity_name": "TETRA TECH INC", "entity_type": "operating",
                "sic": "8711", "sic_description": "ENGINEERING SERVICES", "ein": "954148514",
                "fiscal_year_end": "0930", "state_of_incorporation": "DE", "primary_ticker": "TTEK",
            },
            {
                "cik": "0009999999", "entity_name": "UNMATCHED RETAIL CORP", "entity_type": "operating",
                "sic": "5311", "sic_description": "RETAIL", "ein": "111222333",
                "fiscal_year_end": "1231", "state_of_incorporation": "DE", "primary_ticker": "UNMT",
            },
        ]),
        sub_p,
        order_by="cik",
    )

    cf_zip = tmp_path / "companyfacts.zip"
    ttek_facts = {
        "cik": 831641,
        "entityName": "TETRA TECH INC",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {"form": "10-K", "start": "2024-10-01", "end": "2025-09-30", "filed": "2025-11-18", "val": 5_440_000_000.0}
                        ]
                    }
                }
            }
        },
    }
    with zipfile.ZipFile(cf_zip, "w") as zf:
        zf.writestr("CIK0000831641.json", json.dumps(ttek_facts))
        zf.writestr("CIK0009999999.json", json.dumps({"cik": 9999999, "entityName": "UNMATCHED RETAIL CORP", "facts": {}}))

    # Create synthetic crosswalk matching ONLY Tetra Tech (by EIN)
    norm_dir = tmp_path / "normalized"
    norm_dir.mkdir()
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([
            {"canonical_entity_id": "id-ttek", "ein": "954148514", "canonical_name_norm": "TETRA TECH INC", "entity_class": "FOR_PROFIT"}
        ]),
        norm_dir / "entity_crosswalk.parquet",
        order_by="canonical_entity_id",
    )

    res = ingest_local_sec_two_tier(
        submissions_parquet=sub_p,
        companyfacts_zip=cf_zip,
        parquet_root=tmp_path,
        out_dir=tmp_path / "sec_edgar",
    )
    assert res["tier1_index_rows"] == 2
    assert res["matched_vendor_ciks"] == 1  # Strictly scoped — UNMATCHED RETAIL excluded from Tier-2!
    assert res["tier2_financial_rows"] == 1


def test_d09c_nationwide_size_matched_esop_peer_gate_and_line2l_exclusion() -> None:
    """Verify d09c flags IRC 409(o) cliffs against size-matched U.S. ESOP peers while excluding Line 2l transfers."""
    from detectors.d09c_esop_peer_stress import EsopPeerStressDetector

    rows = []
    # 200 healthy U.S. ESOP peers across decile (9, 9)
    for i in range(200):
        for py in (2022, 2023, 2024, 2025):
            rows.append({
                "spons_dfe_ein": f"500000{i:03d}", "spons_dfe_pn": "002", "plan_year": py,
                "sponsor_name_norm": f"US PEER ESOP {i}", "asset_decile": 9, "participant_decile": 9,
                "is_foreign_aid_contractor": False, "fa_anchor_label": None,
                "tot_active_partcp_cnt": 500, "rtd_sep_partcp_fut_cnt": 80,
                "emplr_sec_eoy_amt": 80_000_000.0, "net_income_amt": 5_000_000.0,
                "tot_distrib_bnft_amt": 6_000_000.0, "tot_transfers_to_amt": 0.0, "tot_transfers_from_amt": 0.0,
                "schedule_c_direct_fees_usd": 100_000.0,
            })
    # 5 planted foreign-aid ESOP IRC 409(o) cliffs (-75% equity, -65% active, 2% payout, $0 transfer)
    for j in range(5):
        for py in (2022, 2023, 2024, 2025):
            shock = py == 2025
            rows.append({
                "spons_dfe_ein": f"81000000{j}", "spons_dfe_pn": "004", "plan_year": py,
                "sponsor_name_norm": f"FA ESOP CLIFF {j}", "asset_decile": 9, "participant_decile": 9,
                "is_foreign_aid_contractor": True, "fa_anchor_label": f"FA_CLIFF_{j}",
                "tot_active_partcp_cnt": 150 if shock else 600, "rtd_sep_partcp_fut_cnt": 450 if shock else 50,
                "emplr_sec_eoy_amt": 15_000_000.0 if shock else 80_000_000.0,
                "net_income_amt": -60_000_000.0 if shock else 4_000_000.0,
                "tot_distrib_bnft_amt": 1_500_000.0, "tot_transfers_to_amt": 0.0, "tot_transfers_from_amt": 0.0,
                "schedule_c_direct_fees_usd": 250_000.0 if shock else 100_000.0,
            })
    # 1 benign foreign-aid ESOP whose -75% drop is explained by a $65M Line 2l plan spin-off transfer -> MUST NOT TRIGGER!
    for py in (2022, 2023, 2024, 2025):
        shock = py == 2025
        rows.append({
            "spons_dfe_ein": "899999999", "spons_dfe_pn": "004", "plan_year": py,
            "sponsor_name_norm": "FA SPINOFF SAFE", "asset_decile": 9, "participant_decile": 9,
            "is_foreign_aid_contractor": True, "fa_anchor_label": "FA_SPINOFF_SAFE",
            "tot_active_partcp_cnt": 150 if shock else 600, "rtd_sep_partcp_fut_cnt": 50,
            "emplr_sec_eoy_amt": 15_000_000.0 if shock else 80_000_000.0,
            "net_income_amt": 0.0, "tot_distrib_bnft_amt": 0.0,
            "tot_transfers_to_amt": 0.0, "tot_transfers_from_amt": 65_000_000.0 if shock else 0.0,
            "schedule_c_direct_fees_usd": 100_000.0,
        })

    with memory_duckdb() as conn:
        conn.register("v_d09c_us_esop_universe", pa.Table.from_pylist(rows))
        det = EsopPeerStressDetector(n_permutations=200, seed=42)
        leads = det.run(conn)
        rep = det.validate(conn)

    ids = set(leads.column("award_identifier").to_pylist())
    assert leads.num_rows == 5
    assert not any("SPINOFF" in x for x in ids)
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.05


def test_forensic_ngo_v2_benchmark_anti_goodhart_gates(tmp_path: Path) -> None:
    """Verify forensic_ngo_v2 exports 72 balanced 2x2 twins across 9 statutory rules passing all anti-Goodhart gates."""
    from adjudicate.benchmark_v2 import export_forensic_benchmark_v2

    manifest = export_forensic_benchmark_v2(output_dir=tmp_path, include_postgres=False)
    tw = manifest["claim_state_flip_2x2"]
    assert manifest["benchmark_version"] == "forensic_ngo_v2"
    assert manifest["stage1c_leaks"] == 0
    assert tw["total_items"] == 72
    assert tw["rule_family_count"] == 9
    assert tw["positive_count"] == 36 and tw["non_positive_count"] == 36
    assert tw["blind_canary_stamped"] is True
    assert tw["anti_goodhart_gates_passed"] is True
    assert 0.35 <= tw["surface_length_only_roc_auc"] <= 0.65
    assert tw["max_single_field_stump"]["accuracy"] <= 0.72


