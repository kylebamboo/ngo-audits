"""Tests for Anti-Goodhart 2x2 forensic NGO benchmark & trajectory exporter (Direction 3)."""

from __future__ import annotations

import json
from pathlib import Path

from adjudicate.benchmark_export import (
    build_claim_state_flip_2x2,
    compute_roc_auc,
    export_forensic_benchmark_suite,
)


def test_claim_state_flip_2x2_balance_and_anti_goodhart_length_parity(tmp_path: Path) -> None:
    """Verify 40 balanced 2x2 counterfactual twins across 5 statutory rules with chance-level surface-length AUC."""
    twins = build_claim_state_flip_2x2()
    assert len(twins) == 40

    # Exact 5 rule families x 8 items (2 scenarios x 4 quadrants)
    by_rule: dict[str, list[dict]] = {}
    for rec in twins:
        by_rule.setdefault(rec["rule_family"], []).append(rec)
    assert len(by_rule) == 5
    for rule, items in by_rule.items():
        assert len(items) == 8, f"Expected 8 items for {rule}, got {len(items)}"
        pos = sum(i["is_positive"] for i in items)
        assert pos == 4, f"Expected exact 4 positive / 4 non-positive for {rule}, got {pos}"

    # Verify NICRA PBC boundary tier is represented cleanly
    labels = {r["expected_label"] for r in twins}
    assert labels == {"DISCREPANCY_CONFIRMED", "BENIGN_ACCOUNTING", "VERIFIED_DRIFT_PENDING_PBC"}

    # Verify strict Anti-Goodhart length parity, no single-field shortcut, and zero stage1c leaks on disk export
    manifest = export_forensic_benchmark_suite(output_dir=tmp_path, include_postgres=False)
    stats = manifest["claim_state_flip_2x2"]
    assert manifest["stage1c_leaks"] == 0
    assert stats["anti_goodhart_gates_passed"] is True
    assert stats["blind_canary_stamped"] is True
    assert manifest["train_eval_entity_overlap"] == 0
    assert stats["relative_length_diff"] <= 0.05
    assert 0.35 <= stats["surface_length_only_roc_auc"] <= 0.65
    assert stats["max_single_field_stump"]["accuracy"] <= 0.72
    assert not manifest["files"]["claim_state_flip_2x2"].startswith("/")

    # Verify JSONL files round-trip cleanly and every blind twin carries the sentinel flag
    lines = (tmp_path / "claim_state_flip_2x2.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 40
    parsed = [json.loads(line) for line in lines]
    assert all(p.get("__blind_canary_do_not_train__") is True for p in parsed)
    assert all("prompt" in p and "reference_verdict" in p for p in parsed)


def test_compute_roc_auc_exact_ranks() -> None:
    """Sanity check tie-handling and perfect vs random rank-based ROC-AUC."""
    assert compute_roc_auc([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]) == 1.0
    assert compute_roc_auc([4.0, 3.0, 2.0, 1.0], [0, 0, 1, 1]) == 0.0
    assert compute_roc_auc([10.0, 10.0, 10.0, 10.0], [0, 1, 0, 1]) == 0.5
