"""Unit tests for v1.7b: IATI Bulk XML parser, license fencing, UN-OCHA FTS residual parked math, and d11 F7."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.d11_pio_transparency import run_d11_pio_transparency
from ingest.iati import (
    IATI_TRANSACTIONS_SCHEMA,
    OCHA_FTS_SCHEMA,
    canonicalize_iati_org_ref,
    compute_ocha_fts_residual_parked_rows,
    is_public_hf_license,
    parse_iati_xml_bytes,
)


def test_iati_parser_handles_namespaces_aliases_and_license_gate() -> None:
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <iati-activities version="2.03" xmlns:usg="https://explorer.usaid.gov">
      <iati-activity default-currency="USD">
        <iati-identifier>US-GOV-1-7200AA24CA00099</iati-identifier>
        <reporting-org ref="US-1" type="10"><narrative>USAID</narrative></reporting-org>
        <title><narrative>Global Health Commodity Supply</narrative></title>
        <activity-status code="2"/>
        <activity-date type="2" iso-date="2024-01-15"/>
        <recipient-country code="KE"/>
        <participating-org role="1" ref="US-1" type="10"><narrative>USAID</narrative></participating-org>
        <participating-org role="4" ref="47045" type="30"><narrative>Global Fund</narrative></participating-org>
        <budget type="1"><value>25000000</value></budget>
        <transaction humanitarian="1">
          <transaction-type code="3"/>
          <transaction-date iso-date="2024-03-01"/>
          <value currency="USD">12500000</value>
          <provider-org ref="US-1" provider-activity-id="US-GOV-1-7200AA24CA00099"><narrative>USAID</narrative></provider-org>
          <receiver-org ref="47045" type="30"><narrative>Global Fund</narrative></receiver-org>
        </transaction>
        <result type="1"><title><narrative>Bednets distributed</narrative></title></result>
      </iati-activity>
    </iati-activities>
    """
    acts, orgs, txns = parse_iati_xml_bytes(xml, publisher_slug="usaid", source_license="cc-zero")
    assert len(acts) == 1
    assert acts[0]["reporting_org_canon_ref"] == "US-GOV-1"
    assert acts[0]["norm_award_code"] == "7200AA24CA00099"
    assert acts[0]["has_results_indicators"] is True
    assert len(orgs) == 2
    assert orgs[1]["org_canon_ref"] == "XM-DAC-47045"
    assert len(txns) == 1
    assert txns[0]["provider_org_canon_ref"] == "US-GOV-1"
    assert txns[0]["receiver_org_canon_ref"] == "XM-DAC-47045"
    assert txns[0]["provider_activity_id"] == "US-GOV-1-7200AA24CA00099"
    assert txns[0]["humanitarian"] is True

    # Alias canonicalization & strict license fence checks
    assert canonicalize_iati_org_ref("41AAA") == "XM-DAC-41128"
    assert canonicalize_iati_org_ref("44000") == "XM-DAC-44000"
    assert is_public_hf_license("cc-zero") is True
    assert is_public_hf_license("cc-by") is True
    assert is_public_hf_license("odc-by") is True
    assert is_public_hf_license("other-at") is False
    assert is_public_hf_license("cc-by-nc") is False


def test_ocha_fts_residual_parked_deducts_child_flows() -> None:
    raw = [
        # Parent flow: $10M fullParkedAmountUSD, with 2 children totaling $8.5M -> residual must be $1.5M!
        {
            "id": "1001",
            "amountUSD": 0,
            "fullParkedAmountUSD": 10_000_000,
            "childFlowIds": [1002, 1003],
            "flowType": "Parked",
            "date": "2024-02-01T00:00:00Z",
            "_query_year": 2024,
            "sourceObjects": [{"type": "Organization", "name": "USAID"}],
            "destinationObjects": [{"type": "Organization", "name": "World Food Programme"}],
        },
        {"id": "1002", "amountUSD": 6_000_000, "fullParkedAmountUSD": 0, "childFlowIds": [], "_query_year": 2024},
        {"id": "1003", "amountUSD": 2_500_000, "fullParkedAmountUSD": 0, "childFlowIds": [], "_query_year": 2024},
        # Fully disbursed parent flow: $5M parked, child disbursed $5M -> residual must be $0.00!
        {
            "id": "2001",
            "amountUSD": 0,
            "fullParkedAmountUSD": 5_000_000,
            "childFlowIds": [2002],
            "flowType": "Parked",
            "_query_year": 2024,
        },
        {"id": "2002", "amountUSD": 5_000_000, "fullParkedAmountUSD": 0, "childFlowIds": [], "_query_year": 2024},
    ]
    rows = {r["flow_id"]: r for r in compute_ocha_fts_residual_parked_rows(raw)}
    assert rows[1001]["child_flow_sum_usd"] == 8_500_000.0
    assert rows[1001]["residual_parked_usd"] == 1_500_000.0
    assert rows[2001]["residual_parked_usd"] == 0.0


def test_d11_dedups_dual_iati_and_keeps_non_reporters_observable_in_f7(tmp_path: Path) -> None:
    norm_dir = tmp_path / "normalized"
    iati_dir = tmp_path / "iati"

    # Crosswalk with 1 IATI-reporting PIO (WFP) + 1 $30M non-reporting Foreign NGO + 1 $20M sole-source Foreign Firm
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"canonical_entity_id": "e1", "ein": None, "duns": None, "uei": "WFP000000001", "canonical_name_norm": "WORLD FOOD PROGRAMME", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "ITA"})},
                {"canonical_entity_id": "e2", "ein": None, "duns": None, "uei": "NONREP000001", "canonical_name_norm": "SILENT FOREIGN FOUNDATION", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "KEN"})},
                {"canonical_entity_id": "e3", "ein": None, "duns": None, "uei": "SOLESRC00001", "canonical_name_norm": "OVERSEAS LOGISTICS LTD", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "GBR"})},
                {"canonical_entity_id": "e4", "ein": None, "duns": None, "uei": "ICRC00000001", "canonical_name_norm": "INTERNATIONAL COMMITTEE OF THE RED CROSS", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "CHE"})},
                {"canonical_entity_id": "e5", "ein": None, "duns": None, "uei": "OLDJV0000001", "canonical_name_norm": "SSANGYONG HUTAMA JOINT ASSOCIATION", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "IDN"})},
            ]
        ),
        norm_dir / "entity_crosswalk.parquet",
        order_by="uei",
    )
    awards = [
        {"generated_unique_award_id": "A1", "recipient_uei": "WFP000000001", "recipient_name_norm": "WORLD FOOD PROGRAMME", "award_kind": "assistance", "max_fiscal_year": 2024, "net_obligated": 100_000_000.0, "net_obligated_const_2026": 100_000_000.0, "effective_outlay_usd": 100_000_000.0, "extent_competed_code": "", "naics_code": ""},
        {"generated_unique_award_id": "A2", "recipient_uei": "NONREP000001", "recipient_name_norm": "SILENT FOREIGN FOUNDATION", "award_kind": "assistance", "max_fiscal_year": 2023, "net_obligated": 30_000_000.0, "net_obligated_const_2026": 30_000_000.0, "effective_outlay_usd": 30_000_000.0, "extent_competed_code": "", "naics_code": ""},
        {"generated_unique_award_id": "A3", "recipient_uei": "SOLESRC00001", "recipient_name_norm": "OVERSEAS LOGISTICS LTD", "award_kind": "contracts", "max_fiscal_year": 2022, "net_obligated": 20_000_000.0, "net_obligated_const_2026": 20_000_000.0, "effective_outlay_usd": 20_000_000.0, "extent_competed_code": "C", "naics_code": "484110"},
        {"generated_unique_award_id": "A4", "recipient_uei": "ICRC00000001", "recipient_name_norm": "INTERNATIONAL COMMITTEE OF THE RED CROSS", "award_kind": "assistance", "max_fiscal_year": 2023, "net_obligated": 11_200_000.0, "net_obligated_const_2026": 11_200_000.0, "effective_outlay_usd": 11_200_000.0, "extent_competed_code": "", "naics_code": ""},
        {"generated_unique_award_id": "A5", "recipient_uei": "OLDJV0000001", "recipient_name_norm": "SSANGYONG HUTAMA JOINT ASSOCIATION", "award_kind": "contracts", "max_fiscal_year": 2011, "net_obligated": 170_000_000.0, "net_obligated_const_2026": 170_000_000.0, "effective_outlay_usd": 170_000_000.0, "extent_competed_code": "A", "naics_code": "237310"},
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(awards), norm_dir / "awards_standalone.parquet", order_by="recipient_uei")
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist([], schema=pa.Table.from_pylist(awards).schema),
        norm_dir / "awards_child_orders.parquet",
        order_by="recipient_uei",
    )

    # Dual-side IATI transactions referencing the SAME provider_activity_id ("US-GOV-1-ACT99"):
    # Must deduplicate to $80M (NOT $160M!), plus CHF non-USD transaction for ICRC converted at 1.12!
    iati_txns = [
        {"iati_identifier": "US-GOV-1-ACT99", "publisher_slug": "usaid", "reporting_org_canon_ref": "US-GOV-1", "txn_type_code": "3", "txn_date": "2023-06-01", "txn_year": 2023, "value_amount": 80_000_000.0, "currency": "USD", "provider_org_ref": "US-GOV-1", "provider_org_canon_ref": "US-GOV-1", "provider_org_name": "USAID", "provider_activity_id": "US-GOV-1-ACT99", "receiver_org_ref": "XM-DAC-41140", "receiver_org_canon_ref": "XM-DAC-41140", "receiver_org_name": "WFP", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": True, "source_license": "cc-zero"},
        {"iati_identifier": "WFP-PROJ-1", "publisher_slug": "wfp", "reporting_org_canon_ref": "XM-DAC-41140", "txn_type_code": "1", "txn_date": "2023-06-05", "txn_year": 2023, "value_amount": 80_000_000.0, "currency": "USD", "provider_org_ref": "US-GOV-1", "provider_org_canon_ref": "US-GOV-1", "provider_org_name": "USAID", "provider_activity_id": "US-GOV-1-ACT99", "receiver_org_ref": "XM-DAC-41140", "receiver_org_canon_ref": "XM-DAC-41140", "receiver_org_name": "WFP", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": True, "source_license": "cc-by"},
        # Onion hop: WFP disburses $25M out of $100M to UNICEF (25% PIO-to-PIO)
        {"iati_identifier": "WFP-PROJ-1", "publisher_slug": "wfp", "reporting_org_canon_ref": "XM-DAC-41140", "txn_type_code": "3", "txn_date": "2023-09-01", "txn_year": 2023, "value_amount": 25_000_000.0, "currency": "USD", "provider_org_ref": "XM-DAC-41140", "provider_org_canon_ref": "XM-DAC-41140", "provider_org_name": "WFP", "provider_activity_id": None, "receiver_org_ref": "XM-DAC-41122", "receiver_org_canon_ref": "XM-DAC-41122", "receiver_org_name": "UNICEF", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": True, "source_license": "cc-by"},
        {"iati_identifier": "WFP-PROJ-1", "publisher_slug": "wfp", "reporting_org_canon_ref": "XM-DAC-41140", "txn_type_code": "4", "txn_date": "2023-10-01", "txn_year": 2023, "value_amount": 75_000_000.0, "currency": "USD", "provider_org_ref": "XM-DAC-41140", "provider_org_canon_ref": "XM-DAC-41140", "provider_org_name": "WFP", "provider_activity_id": None, "receiver_org_ref": None, "receiver_org_canon_ref": None, "receiver_org_name": None, "receiver_activity_id": None, "receiver_org_type_code": None, "humanitarian": True, "source_license": "cc-by"},
        # CHF transaction for ICRC (must convert via FX table, NOT drop!)
        {"iati_identifier": "ICRC-CHF-1", "publisher_slug": "icrc", "reporting_org_canon_ref": "XM-DAC-21016", "txn_type_code": "1", "txn_date": "2023-07-01", "txn_year": 2023, "value_amount": 10_000_000.0, "currency": "CHF", "provider_org_ref": "US-GOV-11", "provider_org_canon_ref": "US-GOV-11", "provider_org_name": "State", "provider_activity_id": None, "receiver_org_ref": "XM-DAC-21016", "receiver_org_canon_ref": "XM-DAC-21016", "receiver_org_name": "ICRC", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": True, "source_license": "cc-by"},
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(iati_txns, schema=IATI_TRANSACTIONS_SCHEMA), iati_dir / "iati_transactions.parquet", order_by="iati_identifier")
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist([], schema=OCHA_FTS_SCHEMA), iati_dir / "ocha_fts_flows.parquet", order_by="flow_id")

    res = run_d11_pio_transparency(parquet_root=tmp_path, permutations=20)
    assert res.f7_entities_scored == 5
    assert res.pio_iati_matched == 2
    with memory_duckdb() as conn:
        f7 = {
            r[0]: r[1:]
            for r in conn.execute(
                f"SELECT uei, f7_observable, has_iati, non_reporter_flag, onion_share, reporting_gap_ratio "
                f"FROM read_parquet('{res.f7_metrics_path}')"
            ).fetchall()
        }
        # WFP deduped to $80M vs $100M -> 20% reporting gap (NOT 0% from double-counted $160M!) and 25% onion share
        assert f7["WFP000000001"] == (True, True, False, 0.25, 0.2)
        # ICRC 10M CHF * 1.12 = $11.2M matches $11.2M US award -> 0.0 reporting gap (proves non-USD FX conversion!)
        assert f7["ICRC00000001"] == (True, True, False, 0.0, 0.0)
        # Non-reporter $30M post-2016 foreign NGO MUST remain observable in F7 (anti-selection-bias!)
        assert f7["NONREP000001"][0] is True
        assert f7["NONREP000001"][1] is False
        assert f7["NONREP000001"][2] is True
        assert f7["NONREP000001"][4] == 1.0
        # Pre-2016 construction JV ($170M, max_fy=2011) MUST NOT be penalized as an F7 dark non-reporter!
        assert f7["OLDJV0000001"][0] is False
        assert f7["OLDJV0000001"][2] is False


def test_d11a_pooled_procurement_division_carveout(tmp_path: Path) -> None:
    """v1.8 Code-as-Memory: UNICEF Supply Division / PAHO Revolving Fund bulk procurement splits out of onion_share."""
    norm_dir = tmp_path / "normalized"
    iati_dir = tmp_path / "iati"
    norm_dir.mkdir(parents=True)
    iati_dir.mkdir(parents=True)

    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"canonical_entity_id": "g1", "ein": "980593375", "duns": None, "uei": "GAVI00000001", "canonical_name_norm": "GAVI ALLIANCE", "entity_class": "FOREIGN_OR_MULTILATERAL", "source_evidence_json": json.dumps({"country": "CHE"})},
            ]
        ),
        norm_dir / "entity_crosswalk.parquet",
        order_by="uei",
    )
    awards = [
        {"generated_unique_award_id": "G1", "recipient_uei": "GAVI00000001", "recipient_name_norm": "GAVI ALLIANCE", "award_kind": "assistance", "max_fiscal_year": 2024, "net_obligated": 500_000_000.0, "net_obligated_const_2026": 500_000_000.0, "effective_outlay_usd": 500_000_000.0, "extent_competed_code": "", "naics_code": ""},
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(awards), norm_dir / "awards_standalone.parquet", order_by="recipient_uei")
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist([], schema=pa.Table.from_pylist(awards).schema), norm_dir / "awards_child_orders.parquet", order_by="recipient_uei")

    iati_txns = [
        # $60M to UNICEF Supply Division (pooled vaccine procurement) + $20M to WHO (general PIO) + $20M to host ministry
        {"iati_identifier": "GAVI-1", "publisher_slug": "gavi", "reporting_org_canon_ref": "XM-DAC-47122", "txn_type_code": "3", "txn_date": "2023-05-01", "txn_year": 2023, "value_amount": 60_000_000.0, "currency": "USD", "provider_org_ref": "XM-DAC-47122", "provider_org_canon_ref": "XM-DAC-47122", "provider_org_name": "GAVI", "provider_activity_id": None, "receiver_org_ref": "XM-DAC-41122", "receiver_org_canon_ref": "XM-DAC-41122", "receiver_org_name": "UNICEF Supply Division", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": False, "source_license": "cc-by"},
        {"iati_identifier": "GAVI-2", "publisher_slug": "gavi", "reporting_org_canon_ref": "XM-DAC-47122", "txn_type_code": "3", "txn_date": "2023-05-02", "txn_year": 2023, "value_amount": 20_000_000.0, "currency": "USD", "provider_org_ref": "XM-DAC-47122", "provider_org_canon_ref": "XM-DAC-47122", "provider_org_name": "GAVI", "provider_activity_id": None, "receiver_org_ref": "XM-DAC-928", "receiver_org_canon_ref": "XM-DAC-928", "receiver_org_name": "World Health Organisation (WHO)", "receiver_activity_id": None, "receiver_org_type_code": "40", "humanitarian": False, "source_license": "cc-by"},
        {"iati_identifier": "GAVI-3", "publisher_slug": "gavi", "reporting_org_canon_ref": "XM-DAC-47122", "txn_type_code": "3", "txn_date": "2023-05-03", "txn_year": 2023, "value_amount": 20_000_000.0, "currency": "USD", "provider_org_ref": "XM-DAC-47122", "provider_org_canon_ref": "XM-DAC-47122", "provider_org_name": "GAVI", "provider_activity_id": None, "receiver_org_ref": None, "receiver_org_canon_ref": None, "receiver_org_name": "Ministry of Health, Kenya", "receiver_activity_id": None, "receiver_org_type_code": "10", "humanitarian": False, "source_license": "cc-by"},
    ]
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist(iati_txns, schema=IATI_TRANSACTIONS_SCHEMA), iati_dir / "iati_transactions.parquet", order_by="iati_identifier")
    write_arrow_sorted_zstd_parquet(pa.Table.from_pylist([], schema=OCHA_FTS_SCHEMA), iati_dir / "ocha_fts_flows.parquet", order_by="flow_id")

    res = run_d11_pio_transparency(parquet_root=tmp_path, permutations=10)
    with memory_duckdb() as conn:
        raw_o, proc_o, net_o = conn.execute(
            f"SELECT raw_onion_share, pooled_proc_share, onion_share FROM read_parquet('{res.f7_metrics_path}') WHERE uei = 'GAVI00000001'"
        ).fetchone()
        assert raw_o == 0.8
        assert proc_o == 0.6
        assert net_o == 0.2
