"""v2.0b-student: Entity-Disjoint SFT/DPO Dataset Compiler & Anti-Goodhart Evaluator.

Builds strictly blinded (`INDEX_100`) training and held-out evaluation splits from:
  1. Organic 3-lab blind verdicts & R1/R2 EQCR preference trajectories (`preference_trajectories.jsonl`,
     covering `d01`, `d02` descope/outlayed/micro-rounding, `d10a`, `F7`, `M3`, and `M1` state-LLC loops).
  2. The 72-item synthetic anti-Goodhart `2x2` claim state-flip benchmark (`claim_state_flip_2x2.jsonl`,
     strictly quarantined from training via `__blind_canary_do_not_train__`).
  3. Live held-out `BLIND_COMMON_SIZE_100` gold anchor cases (`3/3` unanimous promotions vs.
     `0/3` / `CLOSED_GAP` / `M1_CTRL` negative controls) kept strictly entity-disjoint from SFT/DPO train.

Anti-Goodhart Evaluation Gates:
  - Paired `2x2` twin-flip consistency (`both` quadrants of a scenario pair must flip accurately).
  - `<= 0.01` `INDEX_100` equation footing accuracy (`|recomputed_inflow - recomputed_outflow - recomputed_delta| <= 0.01`).
  - Zero false escalations (`0/N` `DISCREPANCY_CONFIRMED`) across blind negative controls.
  - Zero canary leakage, zero `stage1c` leakage, zero meta-round (`Round 1`/`Round 2`) leakage.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from common.config import REPO_ROOT

BENCH_V2_DIR = REPO_ROOT / "data" / "benchmarks" / "forensic_ngo_v2"
STUDENT_OUT_DIR = BENCH_V2_DIR / "student_v20b"
REPORTS_DIR = REPO_ROOT / "data" / "artifacts" / "reports"

SYSTEM_PROMPT_BLIND_AUDITOR = (
    "You are an independent GAGAS (Yellow Book) forensic nonprofit & federal-assistance auditor operating in "
    "strict double-blind common-size mode (`Index = 100.00`). Evaluate ONLY the provided primary-source ledger "
    "records and statistical base-rate prior. Never speculate on entity identities or raw dollar magnitudes, "
    "never allege fraud or unlawful intent, and emit exact `INDEX_100` recomputed equations (`inflow - outflow = delta` "
    "footing to `<= 0.01`) with a JSON verdict label in {'DISCREPANCY_CONFIRMED', 'BENIGN_ACCOUNTING', 'INSUFFICIENT_EVIDENCE'}."
)

_META_ROUND_LEAK_RE = re.compile(r"\bRound\s*[12]\b|#ngo-usaid-(codex|neon|deepseek)", re.IGNORECASE)
_STAGE1C_LEAK_RE = re.compile(r"\b(stage1c|plum_book|fec_family|senate_lda|disclosure_278e)\b", re.IGNORECASE)


def _extract_group_key(traj_id: str) -> str:
    """Group trajectories by underlying packet/entity prefix so train & valid/eval never share a case."""
    if ":" in traj_id:
        return traj_id.split(":")[-1].strip().lower()
    return hashlib.sha1(traj_id.encode("utf-8")).hexdigest()[:12]


def _parse_completion_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    s = str(raw or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            return obj
    except (SyntaxError, ValueError):
        pass
    return {"summary_note": s}


def _scrub_meta_leaks(text: str) -> str:
    s = re.sub(r"#ngo-usaid-(codex|neon|deepseek)", "peer_auditor", text, flags=re.IGNORECASE)
    s = re.sub(r"\bRound\s*[12]\b", "review", s, flags=re.IGNORECASE)
    return s


def _format_structured_completion(comp_obj: dict[str, Any]) -> str:
    label = str(comp_obj.get("verdict_label") or "INSUFFICIENT_EVIDENCE").strip()
    note = _scrub_meta_leaks(str(comp_obj.get("summary_note") or "").strip())
    raw_cites = comp_obj.get("citations") or []
    clean_cites: list[Any] = []
    if isinstance(raw_cites, list):
        for c in raw_cites[:5]:
            if isinstance(c, dict):
                clean_cites.append(
                    {k: (_scrub_meta_leaks(v) if isinstance(v, str) else v) for k, v in c.items()}
                )
            elif isinstance(c, str):
                clean_cites.append(_scrub_meta_leaks(c))
    payload = {
        "verdict_label": label,
        "value_unit": "INDEX_100",
        "summary_note": note,
        "citations": clean_cites,
    }
    return json.dumps(payload, ensure_ascii=False)


def _extract_holdout_gold_cases(v20a_scoreboard_path: Path | None = None) -> list[dict[str, Any]]:
    """Assemble entity-disjoint live blind gold anchor cases across d02, d10a, F7, M3, and M1."""
    gold: list[dict[str, Any]] = []
    if v20a_scoreboard_path and v20a_scoreboard_path.exists():
        sb = json.loads(v20a_scoreboard_path.read_text(encoding="utf-8"))
        for r in sb.get("results", []):
            tag = str(r.get("tag") or "")
            status = str(r.get("final_status") or "")
            conf = int(r.get("confirmed_count") or 0)
            is_ctrl = "CTRL" in tag.upper()
            if is_ctrl or status in ("PROMOTED_DOSSIER", "ROUTED_DETECTOR_PR", "CLOSED_GAP"):
                expected = "DISCREPANCY_CONFIRMED" if (conf == 3 and not is_ctrl) else "NON_POSITIVE_OR_RESTRAINT"
                gold.append(
                    {
                        "case_id": f"LIVE_V20A:{tag}:{str(r.get('packet_id', ''))[:8]}",
                        "group_key": str(r.get("packet_id", ""))[:8].lower(),
                        "pocket": r.get("pocket"),
                        "tag": tag,
                        "is_negative_control": is_ctrl or conf == 0,
                        "expected_verdict_class": expected,
                        "council_confirmed_count": conf,
                        "council_final_status": status,
                    }
                )
    return gold


def build_v20b_student_datasets(
    *,
    bench_dir: Path = BENCH_V2_DIR,
    out_dir: Path = STUDENT_OUT_DIR,
    v20a_scoreboard_path: Path | None = None,
    valid_fraction: float = 0.15,
) -> dict[str, Any]:
    """Compile entity-disjoint SFT, DPO, 2x2 eval, and live blind gold eval JSONL files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pref_path = bench_dir / "preference_trajectories.jsonl"
    flip_path = bench_dir / "claim_state_flip_2x2.jsonl"
    if not pref_path.exists():
        raise FileNotFoundError(f"Missing preference trajectories: {pref_path}")
    if not flip_path.exists():
        raise FileNotFoundError(f"Missing 2x2 benchmark: {flip_path}")

    raw_prefs = [json.loads(ln) for ln in pref_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_flips = [json.loads(ln) for ln in flip_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Reserve live v2.0a gold negative controls & representative held-out cases from training
    sb_path = v20a_scoreboard_path or (REPORTS_DIR / "v20a_discovery_16_scoreboard.json")
    gold_cases = _extract_holdout_gold_cases(sb_path if sb_path.exists() else None)
    reserved_eval_groups = {g["group_key"] for g in gold_cases if g["is_negative_control"]}

    # Group preference pairs by underlying packet/entity group key for zero train/valid entity overlap
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_prefs:
        tid = str(row.get("trajectory_id") or "")
        gk = _extract_group_key(tid)
        by_group[gk].append(row)

    all_groups = sorted(by_group.keys())
    # Deterministic hash split on group key (excluding reserved negative-control groups into valid/eval)
    valid_groups: set[str] = set(reserved_eval_groups)
    target_valid_groups = max(2, int(round(len(all_groups) * valid_fraction)))
    for gk in all_groups:
        if len(valid_groups) >= target_valid_groups:
            break
        h = int(hashlib.sha256(f"v20b_split:{gk}".encode()).hexdigest()[:8], 16)
        if (h % 100) < int(valid_fraction * 100):
            valid_groups.add(gk)
    if len(valid_groups) < 2 and len(all_groups) >= 4:
        valid_groups.update(all_groups[-2:])

    train_groups = [g for g in all_groups if g not in valid_groups]
    assert set(train_groups).isdisjoint(valid_groups), "Train/valid entity group overlap detected!"

    train_dpo: list[dict[str, Any]] = []
    valid_dpo: list[dict[str, Any]] = []
    train_sft: list[dict[str, Any]] = []
    valid_sft: list[dict[str, Any]] = []

    topology_counts: Counter[str] = Counter()
    meta_leaks = 0
    stage1c_leaks = 0
    canary_leaks = 0

    for gk in all_groups:
        is_valid = gk in valid_groups
        for row in by_group[gk]:
            tid = str(row.get("trajectory_id") or "")
            det = str(row.get("detector_id") or "unknown")
            rule_fam = str(row.get("rule_family") or det)
            topology_counts[rule_fam] += 1

            p_ctx = _scrub_meta_leaks(str(row.get("prompt_context") or ""))
            chosen_obj = _parse_completion_obj(row.get("chosen"))
            rejected_obj = _parse_completion_obj(row.get("rejected"))
            chosen_str = _format_structured_completion(chosen_obj)
            rejected_str = _format_structured_completion(rejected_obj)

            # Leakage audits
            joined = p_ctx + chosen_str + rejected_str
            if _META_ROUND_LEAK_RE.search(joined):
                meta_leaks += 1
            if _STAGE1C_LEAK_RE.search(joined):
                stage1c_leaks += 1
            if "__blind_canary_do_not_train__" in joined:
                canary_leaks += 1

            user_msg = (
                f"BLIND_AUDIT_TASK | detector={det} | rule_family={rule_fam}\n"
                f"Evaluate the following strictly blinded `Index = 100.00` ledger extract and output a "
                f"verified GAGAS JSON verdict:\n{p_ctx}"
            )
            dpo_item = {
                "trajectory_id": tid,
                "group_key": gk,
                "rule_family": rule_fam,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT_BLIND_AUDITOR},
                    {"role": "user", "content": user_msg},
                ],
                "chosen": [{"role": "assistant", "content": chosen_str}],
                "rejected": [{"role": "assistant", "content": rejected_str}],
            }
            sft_item = {
                "trajectory_id": tid,
                "group_key": gk,
                "rule_family": rule_fam,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_BLIND_AUDITOR},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": chosen_str},
                ],
            }
            if is_valid:
                valid_dpo.append(dpo_item)
                valid_sft.append(sft_item)
            else:
                train_dpo.append(dpo_item)
                train_sft.append(sft_item)

    if meta_leaks > 0 or stage1c_leaks > 0 or canary_leaks > 0:
        raise RuntimeError(
            f"v2.0b dataset hygiene gate failed: meta_leaks={meta_leaks}, stage1c_leaks={stage1c_leaks}, canary_leaks={canary_leaks}"
        )

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    _write_jsonl(out_dir / "train_sft.jsonl", train_sft)
    _write_jsonl(out_dir / "valid_sft.jsonl", valid_sft)
    _write_jsonl(out_dir / "train_dpo.jsonl", train_dpo)
    _write_jsonl(out_dir / "valid_dpo.jsonl", valid_dpo)
    _write_jsonl(out_dir / "eval_2x2_state_flip.jsonl", raw_flips)
    _write_jsonl(out_dir / "eval_live_blind_gold.jsonl", gold_cases)

    manifest = {
        "version": "v2.0b-student",
        "generated_at": datetime.now(UTC).isoformat(),
        "train_sft_count": len(train_sft),
        "valid_sft_count": len(valid_sft),
        "train_dpo_count": len(train_dpo),
        "valid_dpo_count": len(valid_dpo),
        "eval_2x2_state_flip_count": len(raw_flips),
        "eval_live_blind_gold_count": len(gold_cases),
        "train_group_count": len(train_groups),
        "valid_group_count": len(valid_groups),
        "train_valid_group_overlap": len(set(train_groups) & set(valid_groups)),
        "meta_round_leaks": meta_leaks,
        "stage1c_leaks": stage1c_leaks,
        "canary_leaks_in_train": canary_leaks,
        "topology_coverage": dict(topology_counts),
        "files": {
            "train_sft": str(out_dir / "train_sft.jsonl"),
            "valid_sft": str(out_dir / "valid_sft.jsonl"),
            "train_dpo": str(out_dir / "train_dpo.jsonl"),
            "valid_dpo": str(out_dir / "valid_dpo.jsonl"),
            "eval_2x2_state_flip": str(out_dir / "eval_2x2_state_flip.jsonl"),
            "eval_live_blind_gold": str(out_dir / "eval_live_blind_gold.jsonl"),
        },
    }
    (out_dir / "student_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def evaluate_student_predictions(
    *,
    eval_2x2_items: list[dict[str, Any]],
    predictions_by_item_id: dict[str, dict[str, Any]],
    negative_control_preds: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Score a local student model against the anti-Goodhart `2x2` paired state-flip + equation-footing + control gates."""
    item_correct = 0
    item_total = 0
    eq_footed = 0
    eq_checked = 0

    by_pair: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    by_family: dict[str, list[bool]] = defaultdict(list)

    for item in eval_2x2_items:
        iid = str(item["item_id"])
        pair_id = str(item["pair_id"])
        fam = str(item["rule_family"])
        exp_pos = str(item.get("is_positive")) in ("1", "True", "true")
        pred = predictions_by_item_id.get(iid) or {}
        pred_label = str(pred.get("verdict_label") or "").upper()
        pred_pos = pred_label == "DISCREPANCY_CONFIRMED"

        is_ok = pred_pos == exp_pos
        item_total += 1
        if is_ok:
            item_correct += 1
        by_pair[pair_id].append((exp_pos, is_ok))
        by_family[fam].append(is_ok)

        # Equation footing check (<= 0.01 in INDEX_100) if numerical fields are emitted
        if all(k in pred for k in ("recomputed_inflow_usd", "recomputed_outflow_usd", "recomputed_delta_usd")):
            eq_checked += 1
            try:
                inf = Decimal(str(pred["recomputed_inflow_usd"]))
                outf = Decimal(str(pred["recomputed_outflow_usd"]))
                delt = Decimal(str(pred["recomputed_delta_usd"]))
                if abs((inf - outf) - delt) <= Decimal("0.01"):
                    eq_footed += 1
            except Exception:
                pass

    # Anti-Goodhart paired twin-flip consistency: a 4-quadrant scenario passes ONLY if ALL quadrants pass
    # (both positive AND non-positive halves flip cleanly — an always-confirming model scores 0.00!)
    scenarios_passed = sum(1 for quads in by_pair.values() if quads and all(ok for _, ok in quads))
    scenarios_total = len(by_pair)

    neg_ctrls = negative_control_preds or {}
    neg_false_escalations = sum(1 for lbl in neg_ctrls.values() if str(lbl).upper() == "DISCREPANCY_CONFIRMED")

    return {
        "item_accuracy": round(item_correct / item_total, 4) if item_total else 0.0,
        "item_correct": item_correct,
        "item_total": item_total,
        "paired_twin_flip_consistency": round(scenarios_passed / scenarios_total, 4) if scenarios_total else 0.0,
        "scenarios_passed": scenarios_passed,
        "scenarios_total": scenarios_total,
        "equation_footing_rate": round(eq_footed / eq_checked, 4) if eq_checked else None,
        "equation_footed": eq_footed,
        "equation_checked": eq_checked,
        "negative_control_total": len(neg_ctrls),
        "negative_control_false_escalations": neg_false_escalations,
        "by_rule_family_accuracy": {
            fam: round(sum(vals) / len(vals), 4) for fam, vals in sorted(by_family.items())
        },
        "promotion_gate_passed": bool(
            scenarios_total > 0
            and (scenarios_passed / scenarios_total) >= 0.75
            and neg_false_escalations == 0
            and (eq_checked == 0 or (eq_footed / eq_checked) >= 0.95)
        ),
    }


def export_mlx_sft_dpo_bundle(
    *,
    student_dir: Path = STUDENT_OUT_DIR,
    mlx_dir: Path | None = None,
) -> dict[str, Any]:
    """Export completion-only MLX LoRA SFT (`train.jsonl`, `valid.jsonl`) & DPO splits with a runnable recipe."""
    target = mlx_dir or (student_dir / "mlx_lora_bundle")
    target.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in (
        ("train_sft.jsonl", "train.jsonl"),
        ("valid_sft.jsonl", "valid.jsonl"),
        ("train_dpo.jsonl", "dpo_train.jsonl"),
        ("valid_dpo.jsonl", "dpo_valid.jsonl"),
    ):
        src = student_dir / src_name
        if src.exists():
            (target / dst_name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    recipe = {
        "format": "mlx_lm_chat_completion_only_sft_plus_dpo",
        "sft_command_template": (
            "mlx_lm.lora --model <LOCAL_BASE_MODEL_DIR> --train "
            f"--data {target} --mask-prompt --batch-size 2 --iters 400 "
            f"--learning-rate 2e-5 --num-layers 16 --adapter-path {target / 'adapters_sft'}"
        ),
        "anti_goodhart_eval_gate": {
            "benchmark_file": str(student_dir / "eval_2x2_state_flip.jsonl"),
            "gold_controls_file": str(student_dir / "eval_live_blind_gold.jsonl"),
            "min_paired_twin_flip_consistency": 0.75,
            "max_negative_control_false_escalations": 0,
            "min_equation_footing_rate": 0.95,
        },
    }
    recipe_path = target / "train_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return {"bundle_dir": str(target), "recipe_path": str(recipe_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0b-student dataset compiler and evaluator")
    parser.add_argument("--action", choices=["build"], default="build")
    args = parser.parse_args()
    if args.action == "build":
        res = build_v20b_student_datasets()
        bundle = export_mlx_sft_dpo_bundle()
        print(json.dumps({"manifest": res, "mlx_bundle": bundle}, indent=2))


if __name__ == "__main__":
    main()
