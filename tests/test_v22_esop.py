"""End-to-end tests for Vein #3: For-Profit Beltway Contractor & ESOP Black Box (`BLIND_ESOP_V2_100`)."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.always_on_daemon import build_interleaved_candidate_queue
from adjudicate.double_blind import blind_suspect_packet
from adjudicate.esop_v2_packet import build_esop_v2_packet_payload
from adjudicate.packets import compile_suspect_packet
from detectors.v22_forprofit_esop import materialize_v22_esop_queue


def test_v22_esop_queue_cluster_consolidation_and_wipeouts(tmp_path: Path) -> None:
    """Verify full SAM parent clustering (CDM Smith), 100% wipeout (Highlight), and net-new Environmental Incentives."""
    res = materialize_v22_esop_queue(out_json=tmp_path / "esop.json")
    assert res["queue_count"] == 14
    by_slug = {r["slug"]: r for r in res["queue"]}

    # Highlight Technologies: 100% ESOP equity wipeout while leveraged debt remains > $15M
    hl = by_slug["highlight_tech"]
    assert hl["esop_stock_drop_pct"] >= 99.0
    assert hl["esop_underwater_debt_flag"] is True

    # Environmental Incentives: net-new PY24->PY25 >90% ESOP crash + >80% workforce collapse
    ei = by_slug["environmental_incentives"]
    assert ei["esop_stock_drop_pct"] >= 90.0
    assert ei["erisa_active_drop_pct"] >= 80.0

    # CDM Smith clean control: full SAM parent-UEI cluster must capture > $400M (not legacy $43M!) & 0% stock drop
    cdm = by_slug["cdm_smith_ctrl"]
    assert cdm["is_negative_control"] is True
    assert cdm["career_ob_26_usd"] >= 400_000_000.0
    assert cdm["esop_stock_drop_pct"] <= 5.0
    assert cdm["esop_underwater_debt_flag"] is False

    # American Systems clean control: healthy growing ESOP
    am = by_slug["american_systems_ctrl"]
    assert am["is_negative_control"] is True
    assert am["esop_stock_drop_pct"] <= 5.0
    assert am["esop_underwater_debt_flag"] is False


def test_v22_esop_blind_packets_zero_leakage_all_14(tmp_path: Path) -> None:
    """Verify all 14 BLIND_ESOP_V2_100 packets pass Hamilton scaling + hard assert_zero_leakage()."""
    res = materialize_v22_esop_queue(out_json=tmp_path / "esop.json")
    assert len(res["queue"]) == 14

    for idx, row in enumerate(res["queue"]):
        payload, anchor, sensitive, prior = build_esop_v2_packet_payload(row)
        assert anchor > 0
        assert payload["schema_version"] == "BLIND_ESOP_V2_100"
        assert payload["S1_ENTITY_CLUSTER_AND_LINKAGE"]["sec_10k_and_form4_applicable"] is False

        eng = tmp_path / f"esop_{idx:02d}"
        eng.mkdir(parents=True, exist_ok=True)
        art = eng / "packet_evidence.json"
        art.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql = eng / "repro.sql"
        sql.write_text(f"-- V22_ESOP:{row['slug']}\nSELECT 1;\n", encoding="utf-8")

        cm = compile_suspect_packet(
            detector_id="v22_forprofit_esop_blind_v2",
            ledger_slice={"slug": row["slug"], "anchor_usd": float(anchor)},
            artifact_specs=[
                (art, "application/json", "forensic_evidence_slice"),
                (sql, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V22_ESOP:{row['slug']}",
            base_dir=eng,
        )
        mp = eng / "canon_manifest.json"
        mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")
        blind_mp, _ = blind_suspect_packet(
            mp,
            anchor_usd=anchor,
            anchor_label="MAX(PEAK_ESOP_STOCK, FY20_26_FEDERAL_OUTLAYS) = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
            blind_stage_root=tmp_path / "blind_stage",
            private_maps_root=tmp_path / "private_maps",
        )
        blob = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8").lower()
        assert row["primary_ein"] not in blob


def test_daemon_queues_v22_esop_pocket() -> None:
    """Confirm always_on_daemon loads all 14 v22_esop packets cleanly as public-safe."""
    q = build_interleaved_candidate_queue(set(), overflow_limit=0, allowed_pockets={"v22_esop"})
    assert len(q) == 14
    assert all(i["pocket"] == "v22_esop" and i["fenced_local"] is False for i in q)
