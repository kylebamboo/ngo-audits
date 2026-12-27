"""End-to-end tests for Vein #2 (Sub-Award Localization) + Vein #4 (d11 Non-GAVI PIO Cascades)."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.always_on_daemon import build_interleaved_candidate_queue
from adjudicate.cascade_d11_packet import build_cascade_packet_payload, build_d11_packet_payload
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.packets import compile_suspect_packet
from detectors.v22_cascade_and_d11 import materialize_v22_cascade_and_d11_queues


def test_v22_cascade_and_d11_metrics_and_fencing(tmp_path: Path) -> None:
    """Verify clean subaward gates (CSV-shift purged, dedup MAX) and iati_local fencing."""
    res = materialize_v22_cascade_and_d11_queues(out_json=tmp_path / "cd.json")
    assert res["cascade_count"] == 8
    assert res["d11_count"] == 7

    casc_by_uei = {r["uei"]: r for r in res["cascade_queue"]}
    # CEPPS must show ~100% Beltway DC & 0% local; FHI 360 control must show >50% in-country local
    assert casc_by_uei["E3U6WMW4XSK7"]["beltway_pct"] >= 95.0
    assert casc_by_uei["E3U6WMW4XSK7"]["in_country_local_pct"] <= 1.0
    assert casc_by_uei["VRAASTY11EA3"]["is_negative_control"] is True
    assert casc_by_uei["VRAASTY11EA3"]["in_country_local_pct"] >= 50.0
    # NED & PFSCM: $0 FSRS despite massive Schedule I / F
    assert casc_by_uei["KH6TMX6EA148"]["fsrs_dedup_usd"] == 0.0
    assert casc_by_uei["KH6TMX6EA148"]["sched_i_post15_usd"] > 500_000_000.0
    assert casc_by_uei["NNJ7FAUKAGD3"]["fsrs_dedup_usd"] == 0.0
    assert casc_by_uei["NNJ7FAUKAGD3"]["sched_f_post15_usd"] > 1_000_000_000.0

    d11_by_ref = {r["iati_org_ref"]: r for r in res["d11_queue"]}
    assert d11_by_ref["XM-DAC-44000"]["fenced_local"] is True
    assert d11_by_ref["XM-DAC-47045"]["fenced_local"] is False
    assert d11_by_ref["XM-DAC-47045"]["admin_pio_cascade_pct_of_t3"] >= 10.0
    assert d11_by_ref["XM-OCHA-CBPF"]["admin_pio_cascade_pct_of_t3"] >= 20.0
    assert d11_by_ref["XM-DAC-41122"]["is_negative_control"] is True
    assert d11_by_ref["XM-DAC-41122"]["admin_pio_cascade_pct_of_t3"] <= 1.0


def test_v22_cascade_and_d11_blind_packets_zero_leakage_all_15(tmp_path: Path) -> None:
    """Verify all 15 blind packets (8 BLIND_CASCADE_100 + 7 BLIND_D11_100) pass assert_zero_leakage()."""
    res = materialize_v22_cascade_and_d11_queues(out_json=tmp_path / "cd.json")

    for idx, row in enumerate(res["cascade_queue"]):
        payload, anchor, sensitive, prior = build_cascade_packet_payload(row)
        assert anchor > 0 and payload["schema_version"] == "BLIND_CASCADE_100_V1"
        eng = tmp_path / f"casc_{idx:02d}"
        eng.mkdir(parents=True, exist_ok=True)
        art = eng / "packet_evidence.json"
        art.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql = eng / "repro.sql"
        sql.write_text(f"-- V22_CASCADE:{row['uei']}\nSELECT 1;\n", encoding="utf-8")
        cm = compile_suspect_packet(
            detector_id="v22_subaward_localization_cascade_blind",
            ledger_slice={"uei": row["uei"], "anchor_usd": float(anchor)},
            artifact_specs=[(art, "application/json", "forensic_evidence_slice"), (sql, "text/plain", "reproducible_duckdb_query")],
            constant_dollars=anchor,
            award_identifier=f"V22_CASCADE:{row['uei']}",
            base_dir=eng,
        )
        mp = eng / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label=payload["anchor_definition"],
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=tmp_path / "blind_stage",
            private_maps_root=tmp_path / "private_maps",
        )
        blob = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8").lower()
        assert row["uei"].lower() not in blob

    for idx, row in enumerate(res["d11_queue"]):
        payload, anchor, sensitive, prior = build_d11_packet_payload(row)
        assert anchor > 0 and payload["schema_version"] == "BLIND_D11_100_V1"
        eng = tmp_path / f"d11_{idx:02d}"
        eng.mkdir(parents=True, exist_ok=True)
        art = eng / "packet_evidence.json"
        art.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql = eng / "repro.sql"
        sql.write_text(f"-- V22_D11:{row['iati_org_ref']}\nSELECT 1;\n", encoding="utf-8")
        cm = compile_suspect_packet(
            detector_id="v22_d11_multilateral_pio_cascade_blind",
            ledger_slice={"iati_org_ref": row["iati_org_ref"], "anchor_usd": float(anchor)},
            artifact_specs=[(art, "application/json", "forensic_evidence_slice"), (sql, "text/plain", "reproducible_duckdb_query")],
            constant_dollars=anchor,
            award_identifier=f"V22_D11:{row['iati_org_ref']}",
            base_dir=eng,
        )
        mp = eng / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label=payload["anchor_definition"],
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=tmp_path / "blind_stage",
            private_maps_root=tmp_path / "private_maps",
        )
        blob = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8").lower()
        assert row["iati_org_ref"].lower() not in blob


def test_daemon_queues_cascade_and_d11_pockets() -> None:
    """Confirm always_on_daemon loads 8 v22_cascade + 7 v22_d11 items cleanly with World Bank fenced."""
    q = build_interleaved_candidate_queue(set(), overflow_limit=0, allowed_pockets={"v22_cascade", "v22_d11"})
    assert len(q) == 15
    fenced_ids = [i["award_id"] for i in q if i["fenced_local"]]
    assert fenced_ids == ["V22_D11:XM-DAC-44000"]
