"""End-to-end tests for the Sub-$15M Politician & Multi-NGO Network detector and blind packetizer."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.always_on_daemon import build_interleaved_candidate_queue
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.packets import compile_suspect_packet
from adjudicate.sub15m_pol_packet import build_sub15m_pol_packet_payload
from detectors.sub15m_political_network import (
    CALIBRATION_NEGATIVE_CONTROLS,
    materialize_v22_sub15m_pol_queue,
)


def test_sub15m_pol_queue_homonym_guards_and_zero_fec(tmp_path: Path) -> None:
    """Verify homonym disqualifications, calibration controls, and zero-FEC statutory compliance."""
    out_json = tmp_path / "v22_sub15m_pol_queue.json"
    out_pq = tmp_path / "sub15m_political_leads.parquet"
    bundle = materialize_v22_sub15m_pol_queue(top_n=15, out_json=out_json, out_parquet=out_pq)

    assert bundle["universe_count"] >= 150
    assert bundle["queue_targets_count"] == 15
    assert bundle["calibration_controls_count"] == 2
    assert out_json.exists() and out_pq.exists()

    raw_text = out_json.read_text(encoding="utf-8").lower()
    # Hard statutory fence: zero FEC / Super PAC / party / PTR leakage in queue JSON
    for forbidden in ("fec_total", "super_pac", "party_lean", "actblue", "winred", "house_ptr", "senate_efd"):
        assert forbidden not in raw_text, f"Forbidden statutory token leaked into queue: {forbidden}"

    queue = bundle["queue"]
    eins = {r["ein"] for r in queue}
    for ctrl in CALIBRATION_NEGATIVE_CONTROLS:
        assert ctrl in eins, f"Missing calibration control {ctrl}"

    # Verify purged homonyms NEVER appear on any queued org
    for r in queue:
        fls = {pt["fl_key"] for pt in r.get("political_ties") or []}
        assert not (r["ein"] == "730707328" and "BARBARA LEE" in fls)
        assert not (r["ein"] == "133782233" and "DANIEL ROSENBLUM" in fls)
        assert not (r["ein"] == "366144537" and ("JOSEPH BIDEN" in fls or "JOSEPH EARLY" in fls))
        assert not (r["ein"] == "521706852" and "DAVID ROE" in fls)


def test_sub15m_pol_blind_packets_zero_leakage_all_17(tmp_path: Path) -> None:
    """Verify all 17 queued Sub-$15M packets pass Hamilton scaling + hard assert_zero_leakage()."""
    bundle = materialize_v22_sub15m_pol_queue(
        top_n=15,
        out_json=tmp_path / "q.json",
        out_parquet=tmp_path / "q.parquet",
    )
    assert len(bundle["queue"]) == 17

    for idx, row in enumerate(bundle["queue"]):
        payload, anchor, sensitive, prior = build_sub15m_pol_packet_payload(row)
        assert anchor > 0
        assert payload["schema_version"] == "BLIND_SUB15M_POL_100_V1"
        assert "panel_990_part_i_viii_ix" in payload
        assert "schedule_l_insider_ledger" in payload
        assert "fac_single_audit_ledger" in payload

        eng_dir = tmp_path / f"eng_{idx:02d}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_p = eng_dir / "packet_evidence.json"
        art_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql_p = eng_dir / "repro.sql"
        sql_p.write_text(f"-- V22_SUB15M_POL:{row['ein']}\nSELECT 1;\n", encoding="utf-8")

        cm = compile_suspect_packet(
            detector_id="v22_sub15m_pol_network_blind",
            ledger_slice={"ein": row["ein"], "anchor_usd": float(anchor)},
            artifact_specs=[
                (art_p, "application/json", "forensic_evidence_slice"),
                (sql_p, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_SUB15M_POL:{row['ein']}",
            base_dir=eng_dir,
        )
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")

        # blind_suspect_packet() runs hard assert_zero_leakage() including FEC + politician surnames!
        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="TARGET_NGO_MEAN_ANNUAL_990_EXPENSE = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=tmp_path / "blind_stage",
            private_maps_root=tmp_path / "private_maps",
        )
        assert blind_mp.exists() and tmap_p.exists()
        blind_blob = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8").lower()
        assert row["ein"] not in blind_blob
        for pt in row.get("political_ties") or []:
            assert pt["fl_key"].lower() not in blind_blob


def test_daemon_prioritizes_sub15m_pol_and_disables_d02_overflow() -> None:
    """Confirm always_on_daemon puts sub15m_pol first and skips repetitive d02 overflow when overflow_limit=0."""
    q = build_interleaved_candidate_queue(set(), overflow_limit=0, allowed_pockets={"sub15m_pol"})
    assert len(q) == 17
    assert all(item["pocket"] == "sub15m_pol" for item in q)
    assert all(item["fenced_local"] is False for item in q)
