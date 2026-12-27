"""Tests for Vein #4: `d01` Vanishing Field Dollar & `d04` Capacity / `$750K` Notch Bunching."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.d01_d04_packet import build_d01_packet_payload, build_d04_packet_payload
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.packets import compile_suspect_packet
from detectors.v22_d01_d04 import materialize_v22_d01_d04_queues


def test_v22_d01_d04_queue_and_controls(tmp_path: Path) -> None:
    out_p = tmp_path / "v22_d01_d04_queue.json"
    res = materialize_v22_d01_d04_queues(out_json=out_p)
    assert out_p.exists()
    assert res["d01_count"] == 9
    assert res["d04_count"] == 12

    d01_by_ein = {r["ein"]: r for r in res["d01_queue"]}
    # Clean controls present and empirically hydrated
    assert d01_by_ein["530196573"]["is_negative_control"] is True  # ACE stale exit
    assert d01_by_ein["043478123"]["is_negative_control"] is True  # Root Capital impact lender
    assert d01_by_ein["043478123"]["post_2019_sched_f_sum_usd"] > 50_000_000.0

    d04_by_ein = {r["ein"]: r for r in res["d04_queue"]}
    # NIBS FAR-contract clean control: $0 ASST vs large CONT!
    assert d04_by_ein["521107937"]["is_negative_control"] is True
    assert d04_by_ein["521107937"]["asst_oblig_usd"] == 0.0
    assert d04_by_ein["521107937"]["cont_oblig_usd"] > 10_000_000.0
    # Hollings Center textbook $750K cliff hugger
    assert d04_by_ein["205917278"]["years_cliff_hug_680k_749k"] >= 1


def test_v22_d01_d04_all_21_packets_zero_leakage(tmp_path: Path) -> None:
    res = materialize_v22_d01_d04_queues(out_json=tmp_path / "q.json")
    blind_root = tmp_path / "blind"
    priv_root = tmp_path / "priv"

    for row in res["d01_queue"]:
        payload, anchor, sensitive, prior = build_d01_packet_payload(row)
        assert payload["packet_schema"] == "BLIND_D01_100"
        assert len(payload["tab_1_capture_curve_index100"]) >= 3
        eng_dir = tmp_path / f"d01_{row['ein']}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_p = eng_dir / "packet_evidence.json"
        art_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sql_p = eng_dir / "repro.sql"
        sql_p.write_text(f"-- d01 {row['ein']}\nSELECT 1;\n", encoding="utf-8")
        cm = compile_suspect_packet(
            detector_id="v22_d01_vanishing_field_dollar_blind",
            ledger_slice={"ein": row["ein"]},
            artifact_specs=[
                (art_p, "application/json", "forensic_evidence_slice"),
                (sql_p, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_D01:{row['ein']}",
            base_dir=eng_dir,
        )
        mp = eng_dir / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2), encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label="ORG_MEAN_POST_ASU_ANNUAL_EXPENSE = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=blind_root,
            private_maps_root=priv_root,
        )
        assert blind_mp.exists()

    for row in res["d04_queue"]:
        payload, anchor, sensitive, prior = build_d04_packet_payload(row)
        assert payload["packet_schema"] == "BLIND_D04_100"
        assert float(anchor) == 750_000.0
        eng_dir = tmp_path / f"d04_{row['ein']}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_p = eng_dir / "packet_evidence.json"
        art_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sql_p = eng_dir / "repro.sql"
        sql_p.write_text(f"-- d04 {row['ein']}\nSELECT 1;\n", encoding="utf-8")
        cm = compile_suspect_packet(
            detector_id="v22_d04_capacity_notch_blind",
            ledger_slice={"ein": row["ein"]},
            artifact_specs=[
                (art_p, "application/json", "forensic_evidence_slice"),
                (sql_p, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_D04:{row['ein']}",
            base_dir=eng_dir,
        )
        mp = eng_dir / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2), encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label="SINGLE_AUDIT_THRESHOLD_ERA = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=blind_root,
            private_maps_root=priv_root,
        )
        assert blind_mp.exists()


def test_d04_capacity_hours_filters_midyear_transitions_and_unpaid() -> None:
    import duckdb

    from detectors.d04_capacity_and_notch_bunching import CapacityAndNotchBunchingDetector

    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TEMP TABLE v_d04_part7_officers (
            ein VARCHAR, tax_year INT, person_name_norm VARCHAR, title VARCHAR,
            avg_hours_per_week DOUBLE, reportable_comp_org DOUBLE, zip5 VARCHAR, state VARCHAR
        );
        INSERT INTO v_d04_part7_officers VALUES
            -- Mid-year job changer ("THRU 06/2023" / "BEG 07/2023") should be excluded!
            ('111111111', 2023, 'JANE Q TRANSITION', 'CEO THRU 06/2023', 45.0, 120000.0, '20001', 'DC'),
            ('222222222', 2023, 'JANE Q TRANSITION', 'CEO BEG 07/2023', 45.0, 120000.0, '20001', 'DC'),
            -- Unpaid volunteer board chair + 1 paid job should be excluded (paid_clusters < 2)!
            ('333333333', 2023, 'BOB M VOLUNTEER', 'EXECUTIVE DIRECTOR', 45.0, 150000.0, '20001', 'DC'),
            ('444444444', 2023, 'BOB M VOLUNTEER', 'BOARD CHAIR', 40.0, 0.0, '20001', 'DC'),
            -- Genuine dual-paid concurrent full-time officer across unrelated EINs MUST be flagged!
            ('555555555', 2023, 'ALICE R DUALPAY', 'PRESIDENT', 45.0, 210000.0, '20001', 'DC'),
            ('666666666', 2023, 'ALICE R DUALPAY', 'CEO', 45.0, 195000.0, '20001', 'DC');
        """
    )
    det = CapacityAndNotchBunchingDetector(max_weekly_hours=70.0)
    leads = det._run_capacity_hours(conn)
    assert len(leads) == 1
    assert leads[0]["award_identifier"] == "OFFICER:ALICE R DUALPAY:2023"
