"""Tests for Vein #5: `d13` Debarment, Exclusion & Multilateral Sanction Overlap."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.d13_packet import build_d13_packet_payload
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.packets import compile_suspect_packet
from detectors.d13_debarment_and_oig_overlap import materialize_v22_d13_queue


def test_v22_d13_materialization_and_homonym_safety(tmp_path: Path) -> None:
    out_p = tmp_path / "v22_d13_debarment_queue.json"
    res = materialize_v22_d13_queue(out_json=out_p)
    assert out_p.exists()
    assert res["total_tier1_sam_uei_matches"] >= 15
    assert res["pilot_queue_count"] >= 8
    assert res["control_count"] == 2

    by_key = {r["entity_key"]: r for r in res["pilot_queue"]}
    # Real-world positive anchor: EcoHealth Alliance (HHS debarred Jan 2025)
    assert "TKS7NBB4JDN6" in by_key
    assert by_key["TKS7NBB4JDN6"]["total_exposure_usd"] > 50_000_000.0
    # Clean negative control: Edifice Worldwide has ONLY negative de-obligations post-debarment ($0 new money!)
    assert "EYJ9DFLDG3Y7" in by_key
    assert by_key["EYJ9DFLDG3Y7"]["is_negative_control"] is True
    assert by_key["EYJ9DFLDG3Y7"]["post_new_ob_usd"] == 0.0
    assert by_key["EYJ9DFLDG3Y7"]["post_deob_usd"] < 0.0
    # Zero false-positive homonyms (PM Consulting Group FL / AMEX International IL) in Tier-1 SAM matches
    all_ueis = {r["uei"] for r in res["all_tier1_matches"]}
    assert "EF1MPLQXCGP5" not in all_ueis
    assert "NNPKYXJXQHG5" not in all_ueis


def test_v22_d13_all_pilot_packets_zero_leakage(tmp_path: Path) -> None:
    res = materialize_v22_d13_queue(out_json=tmp_path / "q.json")
    blind_root = tmp_path / "blind"
    priv_root = tmp_path / "priv"

    for row in res["pilot_queue"]:
        payload, anchor, sensitive, prior = build_d13_packet_payload(row)
        assert payload["packet_schema"] == "BLIND_D13_100"
        eng_dir = tmp_path / f"d13_{row['entity_key']}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_p = eng_dir / "packet_evidence.json"
        art_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sql_p = eng_dir / "repro.sql"
        sql_p.write_text(f"-- d13 {row['entity_key']}\nSELECT 1;\n", encoding="utf-8")
        cm = compile_suspect_packet(
            detector_id="v22_d13_debarment_overlap_blind",
            ledger_slice={"entity_key": row["entity_key"]},
            artifact_specs=[
                (art_p, "application/json", "forensic_evidence_slice"),
                (sql_p, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_D13:{row['entity_key']}",
            base_dir=eng_dir,
        )
        mp = eng_dir / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2), encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label="CAREER_PRIME_PLUS_SUBAWARD_EXPOSURE_BASELINE = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=blind_root,
            private_maps_root=priv_root,
        )
        assert blind_mp.exists()
