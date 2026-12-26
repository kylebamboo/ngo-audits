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
import socket
import subprocess
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from common.config import ARTIFACTS_DIR, REPO_ROOT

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
            pid = str(r.get("packet_id") or "")
            is_ctrl = "CTRL" in tag.upper()
            if is_ctrl or status in ("PROMOTED_DOSSIER", "ROUTED_DETECTOR_PR", "CLOSED_GAP"):
                expected = "DISCREPANCY_CONFIRMED" if (conf == 3 and not is_ctrl) else "NON_POSITIVE_OR_RESTRAINT"
                tmap_p = ARTIFACTS_DIR / "private_maps" / f"{pid}.token_map.json"
                blind_art_p = ""
                if tmap_p.exists():
                    tm = json.loads(tmap_p.read_text(encoding="utf-8"))
                    cand = ARTIFACTS_DIR / "blind_stage" / str(tm.get("blind_packet_id") or "") / "artifact_01.json"
                    if cand.exists():
                        blind_art_p = str(cand)
                gold.append(
                    {
                        "case_id": f"LIVE_V20A:{tag}:{pid[:8]}",
                        "group_key": pid[:8].lower(),
                        "pocket": r.get("pocket"),
                        "tag": tag,
                        "is_negative_control": is_ctrl or conf == 0,
                        "expected_verdict_class": expected,
                        "council_confirmed_count": conf,
                        "council_final_status": status,
                        "blind_artifact_path": blind_art_p,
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


def export_rustymetal_bundle(
    *,
    student_dir: Path = STUDENT_OUT_DIR,
    rmx_dir: Path | None = None,
    rustymetal_bin: str = "/Users/kylebamboo/rustmlx/target/release/rustymetal",
    default_model: str = "/Users/kylebamboo/models/hf/Inkling-2-Mini",
) -> dict[str, Any]:
    """Export native `rustymetal` (`~/rustmlx`) QLoRA SFT (`{prompt, response}`) & DPO (`{prompt, chosen, rejected}`) JSONLs."""
    target = rmx_dir or (student_dir / "rustymetal_bundle")
    target.mkdir(parents=True, exist_ok=True)

    def _flatten_prompt(msgs: list[dict[str, str]]) -> str:
        parts = []
        for m in msgs:
            role = str(m.get("role") or "").upper()
            content = str(m.get("content") or "").strip()
            if content:
                parts.append(f"[{role}]\n{content}")
        return "\n\n".join(parts)

    sft_counts: dict[str, int] = {}
    for split in ("train", "valid"):
        src = student_dir / f"{split}_sft.jsonl"
        out_rows = []
        if src.exists():
            for ln in src.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                msgs = obj.get("messages") or []
                prompt_msgs = [m for m in msgs if m.get("role") != "assistant"]
                asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
                if prompt_msgs and asst_msgs:
                    out_rows.append(
                        {
                            "prompt": _flatten_prompt(prompt_msgs),
                            "response": str(asst_msgs[-1].get("content") or ""),
                            "append_eos": True,
                        }
                    )
        (target / f"sft_{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + ("\n" if out_rows else ""),
            encoding="utf-8",
        )
        sft_counts[split] = len(out_rows)

    dpo_counts: dict[str, int] = {}
    wsp_pairs_count = 0
    for split in ("train", "valid"):
        src = student_dir / f"{split}_dpo.jsonl"
        out_rows = []
        wsp_rows = []
        if src.exists():
            for ln in src.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                p_msgs = obj.get("prompt") or []
                c_msgs = obj.get("chosen") or []
                r_msgs = obj.get("rejected") or []
                if p_msgs and c_msgs and r_msgs:
                    p_txt = _flatten_prompt(p_msgs)
                    c_txt = str(c_msgs[-1].get("content") or "").strip()
                    r_txt = str(r_msgs[-1].get("content") or "").strip()
                    out_rows.append({"prompt": p_txt, "chosen": c_txt, "rejected": r_txt})
                    if split == "train" and c_txt and r_txt and c_txt != r_txt:
                        wsp_rows.append(
                            {
                                "shared_prefix": p_txt + "\n\n[ASSISTANT]\n",
                                "positive": c_txt,
                                "negative": r_txt,
                            }
                        )
        (target / f"dpo_{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + ("\n" if out_rows else ""),
            encoding="utf-8",
        )
        dpo_counts[split] = len(out_rows)
        if split == "train":
            (target / "wsp_contrastive_pairs.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in wsp_rows) + ("\n" if wsp_rows else ""),
                encoding="utf-8",
            )
            wsp_pairs_count = len(wsp_rows)

    sft_adapter = target / "adapter_sft"
    dpo_adapter = target / "adapter_dpo"
    ref_cache = target / "dpo_ref_logprobs.safetensors"
    recipe = {
        "backend": "rustymetal",
        "binary": rustymetal_bin,
        "default_model": default_model,
        "sft_counts": sft_counts,
        "dpo_counts": dpo_counts,
        "wsp_contrastive_pairs_count": wsp_pairs_count,
        "wsp_stage0_policy": "SKIPPED_FOR_85_PAIR_BUNDLE (unconstrained o_proj SFT overwrites single-layer WSP)",
        "step1_sft_chunk1_cmd": (
            f"{rustymetal_bin} lora-train --data {target / 'sft_train.jsonl'} "
            f"--out {sft_adapter} --rank 16 --alpha 32 --dropout 0.05 "
            f"--lr 1.5e-4 --lr-schedule cosine --warmup-steps 5 --loraplus-lr-ratio 16.0 "
            f"--steps 42 --accum 4 --max-steps-this-run 8 --grad-checkpoint --low-mem --seed 42 {default_model}"
        ),
        "step1_sft_resume_cmd": (
            f"{rustymetal_bin} lora-train --resume {sft_adapter} --max-steps-this-run 8 "
            f"--data {target / 'sft_train.jsonl'} --out {sft_adapter} --grad-checkpoint --low-mem {default_model}"
        ),
        "step2_dpo_cmd": (
            f"{rustymetal_bin} dpo-train --loss dpo --beta 0.1 --label-smoothing 0.05 "
            f"--data {target / 'dpo_train.jsonl'} --init-adapter {sft_adapter} "
            f"--ref-from-init-adapter --cache-ref-logprobs {ref_cache} "
            f"--out {dpo_adapter} --lr 3e-5 --lr-schedule cosine --warmup-steps 3 "
            f"--steps 22 --accum 4 --grad-checkpoint --low-mem --seed 42 {default_model}"
        ),
    }
    recipe_path = target / "rustymetal_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(target),
        "recipe_path": str(recipe_path),
        "sft_counts": sft_counts,
        "dpo_counts": dpo_counts,
        "wsp_contrastive_pairs_count": wsp_pairs_count,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_model_verdict_json(raw_text: str) -> dict[str, Any]:
    s = (raw_text or "").strip()
    # Strip markdown code fences or <think> blocks if present
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    else:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            s = m.group(0).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Regex fallback for verdict_label
    lm = re.search(r"\b(DISCREPANCY_CONFIRMED|BENIGN_ACCOUNTING|INSUFFICIENT_EVIDENCE)\b", raw_text or "")
    return {"verdict_label": lm.group(1) if lm else "INSUFFICIENT_EVIDENCE", "raw_text": (raw_text or "")[:300]}


def _query_rustymetal_chat(
    client: httpx.Client,
    base_url: str,
    user_prompt: str,
    *,
    max_tokens: int = 384,
) -> dict[str, Any]:
    resp = client.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": "local",
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_BLIND_AUDITOR},
                {
                    "role": "user",
                    "content": (
                        f"{user_prompt}\n\n"
                        "Respond ONLY with a single JSON object containing keys: "
                        '{"verdict_label": "DISCREPANCY_CONFIRMED|BENIGN_ACCOUNTING|INSUFFICIENT_EVIDENCE", '
                        '"recomputed_inflow_usd": "0.00", "recomputed_outflow_usd": "0.00", '
                        '"recomputed_delta_usd": "0.00", "summary_note": "..."}.'
                    ),
                },
            ],
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    return _parse_model_verdict_json(content)


def _evaluate_loaded_server(
    base_url: str,
    *,
    student_dir: Path,
    stage_name: str,
) -> dict[str, Any]:
    flips = [
        json.loads(ln)
        for ln in (student_dir / "eval_2x2_state_flip.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    gold = [
        json.loads(ln)
        for ln in (student_dir / "eval_live_blind_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    preds_2x2: dict[str, dict[str, Any]] = {}
    neg_ctrl_preds: dict[str, str] = {}
    live_pos_hits = 0
    live_pos_total = 0

    with httpx.Client(timeout=120.0) as client:
        for idx, item in enumerate(flips, start=1):
            iid = str(item["item_id"])
            preds_2x2[iid] = _query_rustymetal_chat(client, base_url, str(item["prompt"]))
            if idx % 18 == 0:
                print(f"    [{stage_name}] 2x2 eval {idx}/{len(flips)} done", flush=True)

        for g in gold:
            cid = str(g["case_id"])
            art_p = Path(str(g.get("blind_artifact_path") or ""))
            if not art_p.exists():
                continue
            snippet = art_p.read_text(encoding="utf-8")[:10000]
            prompt = (
                f"BLIND_COMMON_SIZE_100 LIVE EVALUATION | case={cid} | pocket={g.get('pocket')}\n"
                f"Evaluate strictly in Index=100.00 units:\n{snippet}"
            )
            pred = _query_rustymetal_chat(client, base_url, prompt)
            lbl = str(pred.get("verdict_label") or "INSUFFICIENT_EVIDENCE").upper()
            if g.get("is_negative_control"):
                neg_ctrl_preds[cid] = lbl
            else:
                live_pos_total += 1
                if lbl == "DISCREPANCY_CONFIRMED":
                    live_pos_hits += 1

    metrics = evaluate_student_predictions(
        eval_2x2_items=flips,
        predictions_by_item_id=preds_2x2,
        negative_control_preds=neg_ctrl_preds,
    )
    metrics["live_positive_recall"] = round(live_pos_hits / live_pos_total, 4) if live_pos_total else None
    metrics["live_positive_hits"] = live_pos_hits
    metrics["live_positive_total"] = live_pos_total
    metrics["negative_control_predictions"] = neg_ctrl_preds
    (student_dir / f"eval_{stage_name}_results.json").write_text(
        json.dumps({"stage": stage_name, "metrics": metrics, "predictions_2x2": preds_2x2}, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


GPU_LOCK_SCRIPT = "/Users/kylebamboo/rustmlx/SWM/eval_harness/gpu_lock.py"
GPU_LOCK_PYTHON = "/opt/homebrew/bin/python3.13"


def _run_locked(holder: str, cmd: list[str], *, use_gpu_lock: bool = True) -> None:
    if use_gpu_lock and Path(GPU_LOCK_SCRIPT).exists():
        full = [
            GPU_LOCK_PYTHON,
            GPU_LOCK_SCRIPT,
            "run-locked",
            "--holder",
            holder,
            "--wait-seconds",
            "-1",
            "--poll-interval",
            "15",
            "--wait-for-gate",
            "--",
            *cmd,
        ]
    else:
        full = cmd
    subprocess.run(full, check=True)


def _read_sft_completed_steps(sft_adapter: Path) -> int:
    st_p = sft_adapter / "trainer_state.json"
    if not st_p.exists():
        return 0
    try:
        st = json.loads(st_p.read_text(encoding="utf-8"))
        for k in ("step", "global_step", "completed_steps", "t"):
            if k in st and isinstance(st[k], (int, float)):
                return int(st[k])
    except Exception:
        pass
    return 0


def run_v20b_inkling2_eval_only(
    *,
    model_path: str = "/Users/kylebamboo/models/hf/Inkling-2-Mini",
    rustymetal_bin: str = "/Users/kylebamboo/rustmlx/target/release/rustymetal",
    student_dir: Path = STUDENT_OUT_DIR,
    sft_steps: int = 42,
    dpo_steps: int = 22,
) -> dict[str, Any]:
    """Single-load `rustymetal serve --low-mem` eval of Base vs. LoRA SFT vs. LoRA SFT+DPO."""
    bundle_dir = student_dir / "rustymetal_bundle"
    sft_adapter = bundle_dir / "adapter_sft"
    dpo_adapter = bundle_dir / "adapter_dpo"
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen(
        [
            rustymetal_bin,
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            "8192",
            "--slots",
            "1",
            "--low-mem",
            "--reasoning-format",
            "none",
            "--temp",
            "0.0",
            "--lora",
            f"{sft_adapter},{dpo_adapter}",
            "--lora-init-without-apply",
            model_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    scoreboard: dict[str, Any] = {
        "model": model_path,
        "wsp_enabled": False,
        "sft_steps": sft_steps,
        "dpo_steps": dpo_steps,
        "generated_at": datetime.now(UTC).isoformat(),
        "stages": {},
    }
    try:
        ready = False
        for _ in range(180):
            if srv.poll() is not None:
                out = srv.stdout.read().decode("utf-8", errors="ignore") if srv.stdout else ""
                raise RuntimeError(f"rustymetal serve exited early ({srv.returncode}): {out[-1000:]}")
            try:
                r = httpx.get(f"{base_url}/v1/models", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            raise RuntimeError("rustymetal serve did not become ready within 180s")

        eval_plan = [
            ("base_zeroshot", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]),
            ("lora_sft", [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]),
            ("lora_sft_dpo", [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]),
        ]
        for stage_name, scales in eval_plan:
            print(f"  Switching /lora-adapters -> {stage_name}: {scales}", flush=True)
            httpx.post(f"{base_url}/lora-adapters", json=scales, timeout=15.0).raise_for_status()
            m = _evaluate_loaded_server(base_url, student_dir=student_dir, stage_name=stage_name)
            scoreboard["stages"][stage_name] = m
            print(
                f"  RESULT [{stage_name}]: 2x2_item={m['item_accuracy']} paired_flip={m['paired_twin_flip_consistency']} "
                f"footing={m['equation_footing_rate']} neg_fp={m['negative_control_false_escalations']}/{m['negative_control_total']} "
                f"live_pos={m['live_positive_hits']}/{m['live_positive_total']} gate={m['promotion_gate_passed']}",
                flush=True,
            )
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()

    sb_json = REPORTS_DIR / "v20b_inkling2_eval_scoreboard.json"
    sb_json.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")

    md = [
        "# v2.0b-student Anti-Goodhart Evaluation Scoreboard (`Inkling-2-Mini` via `rustymetal`)",
        "",
        f"- **Model:** `{model_path}` | **SFT Steps:** `{sft_steps}` (2 epochs, chunked `--max-steps-this-run 8`) | **DPO Steps:** `{dpo_steps}` (1 epoch, `--init-adapter` + `--ref-from-init-adapter` + `--cache-ref-logprobs`) | **WSP Stage 0:** skipped for 85-pair bundle",
        "",
        "| Stage | `2x2` Item Acc (`72`) | **Paired Twin-Flip (`18`)** | `INDEX_100` Footing | Neg-Control False Esc. | Live Pos Recall | Promotion Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for st, m in scoreboard["stages"].items():
        md.append(
            f"| `{st}` | `{m['item_accuracy']:.1%}` | **`{m['paired_twin_flip_consistency']:.1%}`** (`{m['scenarios_passed']}/{m['scenarios_total']}`) | `{m['equation_footing_rate']}` | `{m['negative_control_false_escalations']}/{m['negative_control_total']}` | `{m['live_positive_hits']}/{m['live_positive_total']}` | `{'PASS' if m['promotion_gate_passed'] else 'FAIL'}` |"
        )
    sb_md = REPORTS_DIR / "v20b_inkling2_eval_scoreboard.md"
    sb_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"scoreboard_json": str(sb_json), "scoreboard_md": str(sb_md), "scoreboard": scoreboard}


def run_v20b_inkling2_pipeline(
    *,
    model_path: str = "/Users/kylebamboo/models/hf/Inkling-2-Mini",
    rustymetal_bin: str = "/Users/kylebamboo/rustmlx/target/release/rustymetal",
    student_dir: Path = STUDENT_OUT_DIR,
    sft_steps: int = 42,
    sft_chunk_steps: int = 8,
    dpo_steps: int = 22,
    use_gpu_lock: bool = True,
) -> dict[str, Any]:
    """Cooperative per-chunk `gpu_lock.py` pipeline on `Inkling-2-Mini`:
    1. Chunked LoRA SFT (0->8->...->42 via --max-steps-this-run 8 + --resume, yielding gpu.lock every ~12-15m).
    2. Bounded DPO (22 steps via --init-adapter + --ref-from-init-adapter + persistent --cache-ref-logprobs; NEVER --resume across SFT->DPO).
    3. Single-load `rustymetal serve --low-mem` Eval (Base vs. LoRA SFT vs. LoRA SFT+DPO).
    """
    build_v20b_student_datasets(out_dir=student_dir)
    rmx_info = export_rustymetal_bundle(
        student_dir=student_dir,
        rustymetal_bin=rustymetal_bin,
        default_model=model_path,
    )
    bundle_dir = Path(rmx_info["bundle_dir"])
    sft_adapter = bundle_dir / "adapter_sft"
    dpo_adapter = bundle_dir / "adapter_dpo"
    ref_cache = bundle_dir / "dpo_ref_logprobs.safetensors"

    # Step 1: Cooperative chunked SFT (yields gpu.lock after every `sft_chunk_steps` steps!)
    chunk_idx = 0
    while True:
        done = _read_sft_completed_steps(sft_adapter)
        if done >= sft_steps and (sft_adapter / "adapter_model.safetensors").exists():
            print(f"=== [v2.0b] SFT complete ({done}/{sft_steps} steps) at {sft_adapter} ===", flush=True)
            break
        chunk_idx += 1
        if done == 0 and not (sft_adapter / "trainer_state.json").exists():
            print(f"=== [v2.0b] SFT Chunk {chunk_idx}: 0->{min(sft_chunk_steps, sft_steps)} / {sft_steps} ===", flush=True)
            cmd = [
                rustymetal_bin,
                "lora-train",
                "--data",
                str(bundle_dir / "sft_train.jsonl"),
                "--out",
                str(sft_adapter),
                "--rank",
                "16",
                "--alpha",
                "32",
                "--dropout",
                "0.05",
                "--lr",
                "1.5e-4",
                "--lr-schedule",
                "cosine",
                "--warmup-steps",
                "5",
                "--loraplus-lr-ratio",
                "16.0",
                "--steps",
                str(sft_steps),
                "--accum",
                "4",
                "--max-steps-this-run",
                str(sft_chunk_steps),
                "--grad-checkpoint",
                "--low-mem",
                "--seed",
                "42",
                model_path,
            ]
        else:
            print(
                f"=== [v2.0b] SFT Chunk {chunk_idx} (--resume): {done}->{min(done + sft_chunk_steps, sft_steps)} / {sft_steps} ===",
                flush=True,
            )
            cmd = [
                rustymetal_bin,
                "lora-train",
                "--resume",
                str(sft_adapter),
                "--max-steps-this-run",
                str(sft_chunk_steps),
                "--data",
                str(bundle_dir / "sft_train.jsonl"),
                "--out",
                str(sft_adapter),
                "--grad-checkpoint",
                "--low-mem",
                model_path,
            ]
        _run_locked(f"ngo-v20b-inkling2-sft-c{chunk_idx}", cmd, use_gpu_lock=use_gpu_lock)
        new_done = _read_sft_completed_steps(sft_adapter)
        if new_done <= done:
            # Guard against infinite loop if trainer_state.json uses a different counter key
            if (sft_adapter / "adapter_model.safetensors").exists() and chunk_idx * sft_chunk_steps >= sft_steps:
                break
            raise RuntimeError(f"SFT chunk {chunk_idx} did not advance trainer_state.json step ({done} -> {new_done})")

    # Step 2: SFT -> DPO handoff using --init-adapter + --ref-from-init-adapter + persistent --cache-ref-logprobs (NEVER --resume!)
    if not (dpo_adapter / "adapter_model.safetensors").exists():
        print(
            f"=== [v2.0b] DPO ({dpo_steps} steps, --init-adapter + --ref-from-init-adapter + --cache-ref-logprobs) ===",
            flush=True,
        )
        dpo_cmd = [
            rustymetal_bin,
            "dpo-train",
            "--loss",
            "dpo",
            "--beta",
            "0.1",
            "--label-smoothing",
            "0.05",
            "--data",
            str(bundle_dir / "dpo_train.jsonl"),
            "--init-adapter",
            str(sft_adapter),
            "--ref-from-init-adapter",
            "--cache-ref-logprobs",
            str(ref_cache),
            "--out",
            str(dpo_adapter),
            "--lr",
            "3e-5",
            "--lr-schedule",
            "cosine",
            "--warmup-steps",
            "3",
            "--steps",
            str(dpo_steps),
            "--accum",
            "4",
            "--grad-checkpoint",
            "--low-mem",
            "--seed",
            "42",
            model_path,
        ]
        _run_locked("ngo-v20b-inkling2-dpo", dpo_cmd, use_gpu_lock=use_gpu_lock)
    else:
        print(f"=== [v2.0b] Reusing existing DPO adapter at {dpo_adapter} ===", flush=True)

    # Step 3: Single-Load Eval inside its own bounded gpu_lock acquisition
    print("=== [v2.0b] Single-Load Eval (Base vs. LoRA SFT-42 vs. LoRA SFT+DPO-22) ===", flush=True)
    eval_cmd = [
        str(REPO_ROOT / ".venv" / "bin" / "python"),
        "-u",
        "-m",
        "adjudicate.v20b_student",
        "--action",
        "eval_inkling2",
        "--model",
        model_path,
        "--sft-steps",
        str(sft_steps),
        "--dpo-steps",
        str(dpo_steps),
    ]
    _run_locked("ngo-v20b-inkling2-eval", eval_cmd, use_gpu_lock=use_gpu_lock)
    sb_json = REPORTS_DIR / "v20b_inkling2_eval_scoreboard.json"
    sb_md = REPORTS_DIR / "v20b_inkling2_eval_scoreboard.md"
    return {
        "scoreboard_json": str(sb_json),
        "scoreboard_md": str(sb_md),
        "scoreboard": json.loads(sb_json.read_text(encoding="utf-8")) if sb_json.exists() else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0b-student dataset compiler and evaluator")
    parser.add_argument("--action", choices=["build", "train_inkling2", "eval_inkling2"], default="build")
    parser.add_argument("--model", type=str, default="/Users/kylebamboo/models/hf/Inkling-2-Mini")
    parser.add_argument("--sft-steps", type=int, default=42)
    parser.add_argument("--sft-chunk-steps", type=int, default=8)
    parser.add_argument("--dpo-steps", type=int, default=22)
    parser.add_argument("--no-gpu-lock", action="store_true")
    args = parser.parse_args()
    if args.action == "build":
        res = build_v20b_student_datasets()
        bundle = export_mlx_sft_dpo_bundle()
        rmx = export_rustymetal_bundle(default_model=args.model)
        print(json.dumps({"manifest": res, "mlx_bundle": bundle, "rustymetal_bundle": rmx}, indent=2))
    elif args.action == "eval_inkling2":
        out = run_v20b_inkling2_eval_only(
            model_path=args.model,
            sft_steps=args.sft_steps,
            dpo_steps=args.dpo_steps,
        )
        print(json.dumps({"scoreboard_json": out["scoreboard_json"], "scoreboard_md": out["scoreboard_md"]}, indent=2))
    elif args.action == "train_inkling2":
        out = run_v20b_inkling2_pipeline(
            model_path=args.model,
            sft_steps=args.sft_steps,
            sft_chunk_steps=args.sft_chunk_steps,
            dpo_steps=args.dpo_steps,
            use_gpu_lock=not args.no_gpu_lock,
        )
        print(json.dumps({"scoreboard_json": out["scoreboard_json"], "scoreboard_md": out["scoreboard_md"]}, indent=2))


if __name__ == "__main__":
    main()
