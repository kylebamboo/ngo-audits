"""End-to-end tests for Vein #1: Repeat CPA Audit Failures (`d12_repeat_audit_failures` + `BLIND_FAC_REPEAT_100`)."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.always_on_daemon import build_interleaved_candidate_queue
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.fac_repeat_packet import build_fac_repeat_packet_payload
from adjudicate.packets import compile_suspect_packet
from detectors.d12_repeat_audit_failures import (
    FAC_NEGATIVE_CONTROLS,
    run_d12_repeat_audit_failures,
)


def test_d12_repeat_audit_gate_and_clean_controls(tmp_path: Path) -> None:
    """Verify d12 passes size-stratified permutation null and holds 0 false positives on clean controls."""
    res = run_d12_repeat_audit_failures(
        out_parquet=tmp_path / "d12_leads.parquet",
        out_json=tmp_path / "d12_queue.json",
        n_perms=200,
    )
    vg = res["validation_gate"]
    assert res["core_ngo_universe_count"] >= 400
    assert res["qualified_leads_count"] >= 40
    assert vg["clean_control_fp"] == 0, f"Clean remediated control falsely flagged: {vg}"
    assert vg["passed"] is True, f"d12 permutation null gate failed: {vg}"
    assert len(res["pilot_queue"]) == 10

    pilot_eins = {r["ein"] for r in res["pilot_queue"]}
    for ctrl in FAC_NEGATIVE_CONTROLS:
        assert ctrl in pilot_eins


def test_fac_repeat_blind_packets_zero_leakage_all_10(tmp_path: Path) -> None:
    """Verify all 10 BLIND_FAC_REPEAT_100 pilot packets pass Hamilton scaling + assert_zero_leakage()."""
    res = run_d12_repeat_audit_failures(
        out_parquet=tmp_path / "d12_leads.parquet",
        out_json=tmp_path / "d12_queue.json",
        n_perms=50,
    )
    for idx, row in enumerate(res["pilot_queue"]):
        payload, anchor, sensitive, prior = build_fac_repeat_packet_payload(row)
        assert anchor > 0
        assert payload["schema_version"] == "BLIND_FAC_REPEAT_100_V1"
        assert "exhibit_1_annual_audit_vs_funding_idx100" in payload
        assert "exhibit_2_post_warning_rollup_and_peer_benchmark" in payload

        eng_dir = tmp_path / f"fac_{idx:02d}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_p = eng_dir / "packet_evidence.json"
        art_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql_p = eng_dir / "repro.sql"
        sql_p.write_text(f"-- V22_FAC_REPEAT:{row['ein']}\nSELECT 1;\n", encoding="utf-8")

        cm = compile_suspect_packet(
            detector_id="v22_d12_fac_repeat_audit_blind",
            ledger_slice={"ein": row["ein"], "anchor_usd": float(anchor)},
            artifact_specs=[
                (art_p, "application/json", "forensic_evidence_slice"),
                (sql_p, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_FAC_REPEAT:{row['ein']}",
            base_dir=eng_dir,
        )
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")

        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="ORG_TARGET_MEAN_ANNUAL_FEDERAL_AID_OBLIGATION = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=tmp_path / "blind_stage",
            private_maps_root=tmp_path / "private_maps",
        )
        assert blind_mp.exists() and tmap_p.exists()
        blind_blob = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8").lower()
        assert row["ein"] not in blind_blob


def test_daemon_queues_fac_repeat_pocket() -> None:
    """Confirm always_on_daemon loads the 10-case fac_repeat pocket cleanly."""
    q = build_interleaved_candidate_queue(set(), overflow_limit=0, allowed_pockets={"fac_repeat"})
    assert len(q) == 10
    assert all(item["pocket"] == "fac_repeat" for item in q)
    assert all(item["fenced_local"] is False for item in q)
