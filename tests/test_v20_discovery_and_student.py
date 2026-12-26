"""Unit & regression tests for v2.0a-discovery (`double_blind` SoS scrubbing, `d02` multi-mod/truncation
report invariants, `M1` generational-suffix stripping) and `v2.0b-student` (entity-disjoint SFT/DPO
compiler & anti-Goodhart paired `2x2` twin-flip evaluator)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from adjudicate.double_blind import (
    BlindingLeakageError,
    assert_zero_leakage,
    blind_suspect_packet,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.schemas import StatisticalPrior
from adjudicate.v20b_student import build_v20b_student_datasets, evaluate_student_predictions


def test_double_blind_scrubs_sos_charter_ids_and_registered_agent_addresses(tmp_path: Path) -> None:
    """v2.0a Guardrail #3: State SoS charter/DOS IDs and registered-agent addresses must never survive blinding."""
    art = tmp_path / "m1_vendor.json"
    art.write_text(
        json.dumps(
            {
                "audit_motif": "M1_STATE_SOS_OFFICER_OWNED_VENDOR_LOOP",
                "nonprofit_filer": {"org_name": "MERIDIAN HEALTH GROUP", "ein": "208295721"},
                "tab2_state_sos_vendor_registry": {
                    "entity_id": "0002786529",
                    "dos_filing_id": "001t000000Wmk4VAAR",
                    "entity_name": "MERIDIAN DIAGNOSTICS VENTURE LLC",
                    "phy_addr_norm": "1200 LIBERTY AVE|PITTSBURGH|PA|15222",
                    "registered_agent_name": "JARED WEINER",
                    "registered_agent_addr_norm": "400 MARKET ST|HARRISBURG|PA|17101",
                    "note": "Filing 0002786529 and CT charter 001t000000Wmk4VAAR link JARED WEINER.",
                },
                "tab3_part7b_vendor_payments": [
                    {"contractor_name": "MERIDIAN DIAGNOSTICS VENTURE LLC", "compensation_amt_usd": 25_000_000.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT 1;\n", encoding="utf-8")

    cm = compile_suspect_packet(
        detector_id="v20a_m1_state_sos_vendor_blind",
        ledger_slice={"ein": "208295721"},
        artifact_specs=[(art, "application/json", "m1_evidence"), (sql, "text/plain", "reproducible_duckdb_query")],
        constant_dollars=Decimal("100000000.00"),
        award_identifier="V20A_M1:TEST",
        base_dir=tmp_path,
    )
    cmp = tmp_path / "canon.json"
    cmp.write_text(cm.model_dump_json(), encoding="utf-8")

    prior = StatisticalPrior(
        archetype="M1_STATE_SOS_VENDOR_SELF_DEALING",
        magnitude_band="BAND_75M_500M",
        scrutiny_index=2.0,
        orthogonal_families_observed=3,
        orthogonal_families_active=3,
        calibrated_surprise_bits=10.5,
        scrutiny_discounted_score=5.25,
        archetype_bh_q_value=0.01,
    )
    bmp, _ = blind_suspect_packet(
        cmp,
        anchor_usd=Decimal("100000000.00"),
        anchor_label="ANCHOR=100",
        statistical_prior=prior,
        sensitive_literals=["0002786529", "001t000000Wmk4VAAR", "JARED WEINER", "1200 LIBERTY AVE"],
        blind_stage_root=tmp_path / "bs",
        private_maps_root=tmp_path / "pm",
    )
    btxt = (bmp.parent / "artifact_01.json").read_text(encoding="utf-8")
    for forbidden in ("0002786529", "001t000000Wmk4VAAR", "JARED WEINER", "1200 LIBERTY AVE", "400 MARKET ST"):
        assert forbidden not in btxt

    # Leakage guard MUST trip if a raw SoS charter ID is injected later
    (bmp.parent / "injected.txt").write_text("Leaked PA charter 0000840317", encoding="utf-8")
    with pytest.raises(BlindingLeakageError):
        assert_zero_leakage(bmp.parent, [])


def test_v20b_student_entity_disjoint_compiler_and_anti_goodhart_twin_flip_gate(tmp_path: Path) -> None:
    """Verify entity-disjoint SFT/DPO split, zero meta/canary leaks, and paired twin-flip gate."""
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()

    # Synthetic 4-group preference dataset
    prefs = [
        {
            "trajectory_id": f"V20A_TEST:{g}",
            "trajectory_kind": "CROSS_LAB_SPLIT_VERDICT",
            "detector_id": "v20a_m1_state_sos_vendor_blind",
            "rule_family": "M1_STATE_SOS_OFFICER_VENDOR_SELF_DEALING",
            "prompt_context": '{"audit_motif": "M1", "p7b_idx": 25.0}',
            "chosen": repr({"verdict_label": "DISCREPANCY_CONFIRMED", "summary_note": "Round 1 verified 25.00 - 0.00 = 25.00."}),
            "rejected": repr({"verdict_label": "BENIGN_ACCOUNTING", "summary_note": "#ngo-usaid-codex missed Schedule L."}),
        }
        for g in ("aaaa1111", "bbbb2222", "cccc3333", "dddd4444", "eeee5555", "ffff6666")
    ]
    (bench_dir / "preference_trajectories.jsonl").write_text(
        "\n".join(json.dumps(p) for p in prefs) + "\n", encoding="utf-8"
    )

    flips = [
        {"item_id": "S1_Q0", "pair_id": "S1", "rule_family": "ASU_2016_14", "is_positive": "0", "__blind_canary_do_not_train__": "True"},
        {"item_id": "S1_Q1", "pair_id": "S1", "rule_family": "ASU_2016_14", "is_positive": "1", "__blind_canary_do_not_train__": "True"},
        {"item_id": "S2_Q0", "pair_id": "S2", "rule_family": "D02_DESCOPE", "is_positive": "0", "__blind_canary_do_not_train__": "True"},
        {"item_id": "S2_Q1", "pair_id": "S2", "rule_family": "D02_DESCOPE", "is_positive": "1", "__blind_canary_do_not_train__": "True"},
    ]
    (bench_dir / "claim_state_flip_2x2.jsonl").write_text(
        "\n".join(json.dumps(f) for f in flips) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "student_out"
    man = build_v20b_student_datasets(bench_dir=bench_dir, out_dir=out_dir)
    assert man["train_valid_group_overlap"] == 0
    assert man["meta_round_leaks"] == 0
    assert man["stage1c_leaks"] == 0
    assert man["canary_leaks_in_train"] == 0
    assert man["train_dpo_count"] + man["valid_dpo_count"] == 6

    # Always-confirming model gets 50% item accuracy but 0.00 paired twin-flip consistency (defeats Goodharting!)
    always_pos = {
        f["item_id"]: {
            "verdict_label": "DISCREPANCY_CONFIRMED",
            "recomputed_inflow_usd": "100.00",
            "recomputed_outflow_usd": "0.00",
            "recomputed_delta_usd": "100.00",
        }
        for f in flips
    }
    res_goodhart = evaluate_student_predictions(
        eval_2x2_items=flips,
        predictions_by_item_id=always_pos,
        negative_control_preds={"M1_CTRL_01": "DISCREPANCY_CONFIRMED"},
    )
    assert res_goodhart["item_accuracy"] == 0.5
    assert res_goodhart["paired_twin_flip_consistency"] == 0.0
    assert res_goodhart["negative_control_false_escalations"] == 1
    assert res_goodhart["promotion_gate_passed"] is False

    # Calibrated model flips all pairs cleanly, foots <= 0.01, and has 0 false escalations on negative controls
    calibrated = {
        "S1_Q0": {"verdict_label": "BENIGN_ACCOUNTING", "recomputed_inflow_usd": "100.00", "recomputed_outflow_usd": "100.00", "recomputed_delta_usd": "0.00"},
        "S1_Q1": {"verdict_label": "DISCREPANCY_CONFIRMED", "recomputed_inflow_usd": "100.00", "recomputed_outflow_usd": "80.00", "recomputed_delta_usd": "20.00"},
        "S2_Q0": {"verdict_label": "BENIGN_ACCOUNTING", "recomputed_inflow_usd": "50.00", "recomputed_outflow_usd": "50.00", "recomputed_delta_usd": "0.00"},
        "S2_Q1": {"verdict_label": "DISCREPANCY_CONFIRMED", "recomputed_inflow_usd": "100.00", "recomputed_outflow_usd": "0.00", "recomputed_delta_usd": "100.00"},
    }
    res_cal = evaluate_student_predictions(
        eval_2x2_items=flips,
        predictions_by_item_id=calibrated,
        negative_control_preds={"M1_CTRL_01": "BENIGN_ACCOUNTING", "ECOHEALTH": "INSUFFICIENT_EVIDENCE"},
    )
    assert res_cal["paired_twin_flip_consistency"] == 1.0
    assert res_cal["equation_footing_rate"] == 1.0
    assert res_cal["negative_control_false_escalations"] == 0
    assert res_cal["promotion_gate_passed"] is True
