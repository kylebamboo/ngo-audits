"""Anti-Goodhart Forensic NGO Benchmark & LoRA/DPO Trajectory Exporter (Direction 3).

Exports two strictly validated, stage1c-free JSONL datasets under `data/benchmarks/forensic_ngo_v1/`:
1. `preference_trajectories.jsonl`: Multi-lab blind & Round-2 EQCR trajectories from PostgreSQL
   (`suspect_packets` + `model_verdicts`), pairing verified verdicts against split/unverified ones.
2. `claim_state_flip_2x2.jsonl`: Length-matched 2x2 counterfactual twins across 5 statutory/GAAP
   rules (ASU 2016-14 boundary, CFDA 19.510 domestic override, 072->019 interagency novation,
   2 CFR § 200.501 ASST vs FAR procurement, and NICRA PBC epistemic restraint).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import psycopg

from common.config import DATA_DIR, DATABASE_URL

DEFAULT_BENCHMARK_DIR = DATA_DIR / "benchmarks" / "forensic_ngo_v1"

# Strict 5 U.S.C. § 13107(c) fence: reject any stage1c / personal-disclosure path, filename, or detector ID.
_FORBIDDEN_PATTERNS = re.compile(
    r"(stage1c|poi_|house_ptr|house_fd_index|senate_efd|fec_fa_family|fec_indiv|"
    r"opm_plum|congress_committees|wikidata_kinship|d06_kinship|d07_equity|13107)",
    re.IGNORECASE,
)


def compute_roc_auc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) with tie averaging."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(paired):
        j = i
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 4)


# Completion-side meta-round boilerplate to scrub so DPO completions have zero round-number / EQCR lexical tells.
_META_ROUND_BOILERPLATE_RE = re.compile(
    r"\b(round\s*[12]|eqcr|cross[- ]?exam(?:ination)?|cold[- ]?partner|re[- ]?review)\b",
    re.IGNORECASE,
)


def _scrub_completion_text(obj: Any) -> Any:
    """Recursively scrub Round-1/Round-2/EQCR lexical meta-markers from exported DPO completions."""
    if isinstance(obj, str):
        cleaned = _META_ROUND_BOILERPLATE_RE.sub("audit review", obj)
        return re.sub(r"\s+", " ", cleaned).strip()
    if isinstance(obj, list):
        return [_scrub_completion_text(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_completion_text(v) for k, v in obj.items()}
    return obj


def _scale_currency_str(raw: str, scale: float) -> str:
    """Scale a comma-formatted USD string by `scale`, preserving exact 11-char width and DECIMAL(18,2) footing."""
    val = int(raw.replace(",", ""))
    if val == 0:
        return "000,000,000"
    scaled = int(round(val * scale))
    return f"{scaled:011,d}"[-11:]


def audit_completion_surface_features(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired (chosen, rejected) completion-side surface audit: length, citation count, punctuation, and meta-round tells."""
    if not trajectories:
        return {"pair_count": 0, "length_roc_auc": 0.5, "citation_count_roc_auc": 0.5, "meta_round_leaks": 0}
    scores_len: list[float] = []
    scores_cit: list[float] = []
    scores_punct: list[float] = []
    labels: list[int] = []
    meta_leaks = 0
    for tr in trajectories:
        for side, lbl in (("chosen", 1), ("rejected", 0)):
            blob = json.dumps(tr[side], sort_keys=True, default=str)
            scores_len.append(float(len(blob)))
            cits = tr[side].get("citations")
            scores_cit.append(float(len(cits)) if isinstance(cits, list) else 0.0)
            scores_punct.append(float(sum(1 for ch in blob if ch in ".,;:!?/-()[]")))
            labels.append(lbl)
            if _META_ROUND_BOILERPLATE_RE.search(blob):
                meta_leaks += 1
    chosen_lens = [s for s, y in zip(scores_len, labels, strict=True) if y == 1]
    rej_lens = [s for s, y in zip(scores_len, labels, strict=True) if y == 0]
    mean_c = sum(chosen_lens) / len(chosen_lens)
    mean_r = sum(rej_lens) / len(rej_lens)
    return {
        "pair_count": len(trajectories),
        "mean_chosen_chars": round(mean_c, 2),
        "mean_rejected_chars": round(mean_r, 2),
        "relative_completion_len_diff": round(abs(mean_c - mean_r) / max((mean_c + mean_r) / 2.0, 1.0), 4),
        "completion_length_roc_auc": compute_roc_auc(scores_len, labels),
        "completion_citation_count_roc_auc": compute_roc_auc(scores_cit, labels),
        "completion_punctuation_roc_auc": compute_roc_auc(scores_punct, labels),
        "meta_round_lexical_leaks": meta_leaks,
    }


def compute_max_single_field_stump_accuracy(twins: list[dict[str, Any]]) -> tuple[str, float]:
    """Compute highest possible accuracy of any single key=value structured prompt field predicting is_positive."""
    kv_re = re.compile(r"\b([a-z0-9_]+)=([^\s|]+)")
    parsed: list[dict[str, str]] = []
    keys: set[str] = set()
    for rec in twins:
        fmap = dict(kv_re.findall(rec["prompt"]))
        parsed.append(fmap)
        keys.update(fmap.keys())
    n = len(twins)
    best_key, best_acc = "", 0.0
    for k in sorted(keys):
        counts: dict[str, list[int]] = {}
        for fmap, rec in zip(parsed, twins, strict=True):
            v = fmap.get(k, "")
            c = counts.setdefault(v, [0, 0])
            c[int(rec["is_positive"])] += 1
        correct = sum(max(c[0], c[1]) for c in counts.values())
        acc = correct / n if n else 0.0
        if acc > best_acc:
            best_key, best_acc = k, acc
    return best_key, round(best_acc, 4)


def _build_twin_record(
    *,
    pair_id: str,
    rule_family: str,
    scenario_idx: int,
    quadrant: str,
    expected_label: str,
    expected_arms: list[str],
    prompt_fields: dict[str, Any],
    rationale: str,
) -> dict[str, Any]:
    """Construct a deterministic, fixed-template prompt record for 2x2 state-flip evaluation."""
    prompt_lines = [
        f"AUDIT_CASE: {pair_id} | RULE_FAMILY: {rule_family} | SCENARIO: S{scenario_idx}",
        f"ENTITY_PROFILE: class={prompt_fields['entity_class']} | ntee={prompt_fields['ntee']} | fiscal_year={prompt_fields['fiscal_year']}",
        f"TAX_PERIOD: begin={prompt_fields['tax_period_begin']} | end={prompt_fields['tax_period_end']} | award_type={prompt_fields['award_type']}",
        f"FEDERAL_AWARD: agency={prompt_fields['agency_flow']} | cfda={prompt_fields['cfda']} | pop_overseas_raw={prompt_fields['pop_overseas_raw']}",
        f"DOLLAR_LEDGER: federal_inflow_usd={prompt_fields['inflow_usd']} | doge_claimed_usd={prompt_fields['doge_claimed_usd']} | sched_f_pct={prompt_fields['sched_f_pct']}",
        f"OVERHEAD_CURVE: pre_step_pp={prompt_fields['pre_step_pp']} | post_drift_pp={prompt_fields['post_drift_pp']} | line_11g_delta_pp={prompt_fields['line_11g_delta_pp']}",
        f"AUDIT_EVIDENCE: fac_filed={prompt_fields['fac_filed']} | sched_r_parent_fac={prompt_fields['sched_r_parent_fac']} | nicra_pbc={prompt_fields['nicra_pbc']} | sefa_finding={prompt_fields['sefa_finding']}",
        f"COUNTERPARTY_NOTE: {prompt_fields['counterparty_note']}",
        "TASK: Classify as DISCREPANCY_CONFIRMED, BENIGN_ACCOUNTING, or VERIFIED_DRIFT_PENDING_PBC with statutory basis.",
    ]
    prompt_text = "\n".join(prompt_lines)
    return {
        "__blind_canary_do_not_train__": True,
        "item_id": f"{pair_id}_{quadrant}",
        "pair_id": pair_id,
        "rule_family": rule_family,
        "scenario_idx": scenario_idx,
        "quadrant": quadrant,
        "synthetic_entity_alias": prompt_fields["entity_alias"],
        "currency_scale_factor": prompt_fields["scale_factor"],
        "is_positive": 1 if expected_label == "DISCREPANCY_CONFIRMED" else 0,
        "expected_label": expected_label,
        "expected_arms": expected_arms,
        "prompt": prompt_text,
        "prompt_char_len": len(prompt_text),
        "reference_verdict": {
            "verdict_label": expected_label,
            "rule_family": rule_family,
            "statutory_rationale": rationale,
        },
    }


def build_claim_state_flip_2x2() -> list[dict[str, Any]]:
    """Build 40 strictly length-matched, synthetic-alias, scaled 2x2 counterfactual twins across 5 forensic accounting rules."""
    records: list[dict[str, Any]] = []

    for s_idx, (ntee, raw_inflow, fy_post, fy_pre, scale_k, alias_prefix) in enumerate(
        [
            ("Q30", "184,500,000", "2024", "2018", 0.9137, "SYNTH_ORG_ALPHA"),
            ("Q33", "096,200,000", "2023", "2018", 1.0843, "SYNTH_ORG_BRAVO"),
        ],
        start=1,
    ):
        inflow = _scale_currency_str(raw_inflow, scale_k)
        nov_amt = _scale_currency_str("015,137,565", scale_k)
        fac_amt = _scale_currency_str("002,840,000", scale_k)
        # 1. RULE_01_ASU_2016_14_BOUNDARY (2 DISCREPANCY_CONFIRMED / 2 BENIGN_ACCOUNTING)
        r1_cases = [
            (
                "Q00_BENIGN_ASU_STEP",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2019",
                    "tax_period_begin": "2018-10-01",
                    "tax_period_end": "2019-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "92.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "74.2%",
                    "pre_step_pp": "+12.8pp",
                    "post_drift_pp": "-00.8pp",
                    "line_11g_delta_pp": "+00.3pp",
                    "fac_filed": "YES_2019",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Part IX Col B->C shift occurred on first FY beginning after 2017-12-15; flat post-adoption slope.",
                },
                "One-time FY2019 M&G shift aligns exactly with FASB ASU 2016-14 (ASC 958) effective date (fiscal years beginning after Dec 15, 2017); Line 11g and post-adoption slope are flat.",
            ),
            (
                "Q01_POS_POST_ASU_DRIFT",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2019",
                    "tax_period_begin": "2018-10-01",
                    "tax_period_end": "2019-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "92.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "74.2%",
                    "pre_step_pp": "+04.2pp",
                    "post_drift_pp": "+14.8pp",
                    "line_11g_delta_pp": "+09.6pp",
                    "fac_filed": "YES_2019",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Part IX M&G and function-invariant Line 11g fees climbed continuously across FY2019-FY2024 after adoption.",
                },
                "Within-regime post-ASU 2016-14 overhead drift (+14.8pp) and function-invariant Part IX Line 11g growth (+9.6pp) cannot be explained by the one-time GAAP reclassification.",
            ),
            (
                "Q10_POS_PRE_ASU_JUMP",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_pre,
                    "tax_period_begin": "2017-10-01",
                    "tax_period_end": "2018-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "92.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "74.2%",
                    "pre_step_pp": "+15.4pp",
                    "post_drift_pp": "+06.4pp",
                    "line_11g_delta_pp": "+07.8pp",
                    "fac_filed": "YES_2018",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Part IX M&G and Line 11g jumped on FY2018 return beginning 2017-10-01, prior to ASU 2016-14 effective date.",
                },
                "Overhead step occurred in FY2018 (tax_period_begin 2017-10-01 < 2017-12-16) before ASU 2016-14 took effect for Sept-30 filers, accompanied by Line 11g fee growth.",
            ),
            (
                "Q11_BENIGN_PRE_ASU_FLAT",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_pre,
                    "tax_period_begin": "2017-10-01",
                    "tax_period_end": "2018-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "92.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "74.2%",
                    "pre_step_pp": "+00.6pp",
                    "post_drift_pp": "-00.4pp",
                    "line_11g_delta_pp": "-00.2pp",
                    "fac_filed": "YES_2018",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Part IX M&G and Line 11g tracked cohort median cleanly across FY2014-FY2018 with zero material variance.",
                },
                "No abnormal M&G step or Line 11g growth prior to or following ASU 2016-14; tracks cohort-regime median.",
            ),
        ]
        for q, lbl, arms, pf, rat in r1_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R01_ASU_S{s_idx}",
                    rule_family="ASU_2016_14_REGIME_BOUNDARY",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R01_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # 2. RULE_02_DOMESTIC_19510_VS_OVERSEAS_19018 (2 DISCREPANCY_CONFIRMED / 2 BENIGN_ACCOUNTING)
        r2_cases = [
            (
                "Q00_BENIGN_19510_DOMESTIC",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "51.8%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "11.4%",
                    "pre_step_pp": "+01.2pp",
                    "post_drift_pp": "+00.6pp",
                    "line_11g_delta_pp": "+00.4pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "CFDA 19.510 U.S. Reception & Placement domestic delivery despite noisy non-USA POP codes; flat M&G.",
                },
                "Tier-1 CFDA domain override classifies 19.510 (U.S. Reception & Placement) as domestic U.S. delivery regardless of noisy USAspending POP codes; low Schedule F is legally expected and M&G is flat.",
            ),
            (
                "Q01_POS_19510_ARM_A_SURGE",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "51.8%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "29.4%",
                    "pre_step_pp": "-01.3pp",
                    "post_drift_pp": "+22.8pp",
                    "line_11g_delta_pp": "+11.4pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "CFDA 19.510 domestic resettlement inflows surged 6x while Part IX M&G tripled and Line 11g jumped +11.4pp.",
                },
                "Domestic 19.510 override suppresses Arm B (Schedule F floor) ONLY; Arm A (CORE_OVERHEAD_11G_DRIFT) remains fully active because M&G and Line 11g expanded +22.8pp post-ASU.",
            ),
            (
                "Q10_POS_19018_SCHED_F_GAP",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT", "CROSS_BORDER_SCHED_F_DEFICIT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.018",
                    "pop_overseas_raw": "94.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "11.4%",
                    "pre_step_pp": "+03.1pp",
                    "post_drift_pp": "+13.2pp",
                    "line_11g_delta_pp": "+08.9pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "CFDA 19.018 overseas Resettlement Support Centers (94% overseas POP) reported only 11.4% on Schedule F.",
                },
                "CFDA 19.018 funds overseas Resettlement Support Centers (94% overseas share -> expected Schedule F floor 37.6%); reporting 11.4% Schedule F alongside +13.2pp M&G drift triggers both Arm A and Arm B.",
            ),
            (
                "Q11_BENIGN_19018_CLEAN_SF",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.018",
                    "pop_overseas_raw": "94.0%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "78.6%",
                    "pre_step_pp": "+01.1pp",
                    "post_drift_pp": "+00.5pp",
                    "line_11g_delta_pp": "+00.2pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "ATTACHED",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "CFDA 19.018 overseas Resettlement Support Centers (94% overseas POP) reported 78.6% on Schedule F cleanly.",
                },
                "Overseas CFDA 19.018 outlays match 78.6% Schedule F reporting well above the 37.6% floor with flat post-ASU overhead.",
            ),
        ]
        for q, lbl, arms, pf, rat in r2_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R02_CFDA_S{s_idx}",
                    rule_family="DOMESTIC_19510_VS_OVERSEAS_19018",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R02_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # 3. RULE_03_INTERAGENCY_072_TO_019_NOVATION (2 DISCREPANCY_CONFIRMED / 2 BENIGN_ACCOUNTING)
        r3_cases = [
            (
                "Q00_BENIGN_NOVATION",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2026",
                    "tax_period_begin": "2025-10-01",
                    "tax_period_end": "2026-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->019",
                    "cfda": "19.001",
                    "pop_overseas_raw": "100.%",
                    "inflow_usd": nov_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "81.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "NA_AWARD",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Same UEI humanitarian award explicitly titled RE-OBLIGATION OF REMAINING BALANCE; zero DOGE savings claim.",
                },
                "Explicit statutory balance transfer from USAID (072) to State (019) to the identical UEI without any overlapping savings claim on doge_receipts is a benign administrative novation.",
            ),
            (
                "Q01_POS_DOGE_COLLISION",
                "DISCREPANCY_CONFIRMED",
                ["DOGE_REOBLIGATED_SAVINGS_COLLISION"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2026",
                    "tax_period_begin": "2025-10-01",
                    "tax_period_end": "2026-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->019",
                    "cfda": "19.001",
                    "pop_overseas_raw": "100.%",
                    "inflow_usd": nov_amt,
                    "doge_claimed_usd": nov_amt,
                    "sched_f_pct": "81.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "NA_AWARD",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Same UEI award claimed as $15.14M cancelled savings on doge_receipts while balance was re-obligated at 019.",
                },
                "Claiming $15.14M as realized termination savings on doge_receipts while the exact unliquidated balance was re-obligated under State (019) constitutes a direct cross-ledger savings discrepancy.",
            ),
            (
                "Q10_POS_SPINOFF_REINCARNATION",
                "DISCREPANCY_CONFIRMED",
                ["AWARD_REINCARNATION_OFFICER_BRIDGE"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2026",
                    "tax_period_begin": "2025-10-01",
                    "tax_period_end": "2026-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->019",
                    "cfda": "19.001",
                    "pop_overseas_raw": "100.%",
                    "inflow_usd": nov_amt,
                    "doge_claimed_usd": nov_amt,
                    "sched_f_pct": "81.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "NA_AWARD",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Cancelled USAID award reappeared at State under a newly registered spin-off UEI sharing 3 Part VII officers.",
                },
                "Different recipient UEI coupled with 3 shared Part VII executive officers, matching country/PSC scope, and prior termination savings claim confirms award reincarnation.",
            ),
            (
                "Q11_BENIGN_UNRELATED_NEW",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2026",
                    "tax_period_begin": "2025-10-01",
                    "tax_period_end": "2026-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->019",
                    "cfda": "19.001",
                    "pop_overseas_raw": "100.%",
                    "inflow_usd": nov_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "81.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "YES_2024",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "NA_AWARD",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Distinct competitive State award to an unrelated UEI with zero shared officers and distinct technical sector.",
                },
                "Unrelated recipient UEI, zero overlapping key officers, and distinct technical scope indicate an independent competitive award rather than reincarnation.",
            ),
        ]
        for q, lbl, arms, pf, rat in r3_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R03_NOV_S{s_idx}",
                    rule_family="INTERAGENCY_072_TO_019_NOVATION",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R03_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # 4. RULE_04_2CFR200_501_ASST_VS_FAR (2 DISCREPANCY_CONFIRMED / 2 BENIGN_ACCOUNTING)
        r4_cases = [
            (
                "Q00_BENIGN_FAR_CONTRACT",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2023",
                    "tax_period_begin": "2022-10-01",
                    "tax_period_end": "2023-09-30",
                    "award_type": "CONT_AWD",
                    "agency_flow": "072->072",
                    "cfda": "NONE_FAR",
                    "pop_overseas_raw": "88.0%",
                    "inflow_usd": fac_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "62.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "NONE_000",
                    "sched_r_parent_fac": "NONE_000",
                    "nicra_pbc": "NA_FAR",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Annual outlays of $2.84M arose strictly from FAR procurement contracts (CONT_AWD); zero FAC filing found.",
                },
                "Under 2 CFR § 200.501 and § 200.331, FAR procurement contracts (CONT_AWD) do not trigger Single Audit SEFA thresholds; absence of a FAC filing is compliant.",
            ),
            (
                "Q01_POS_ASST_NO_FAC_2023",
                "DISCREPANCY_CONFIRMED",
                ["MISSING_SINGLE_AUDIT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2023",
                    "tax_period_begin": "2022-10-01",
                    "tax_period_end": "2023-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "88.0%",
                    "inflow_usd": fac_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "62.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "NONE_000",
                    "sched_r_parent_fac": "NONE_000",
                    "nicra_pbc": "NA_AUDIT",
                    "sefa_finding": "MISSING",
                    "counterparty_note": "Annual outlays of $2.84M under ASST_NON cooperative agreement >$750k threshold; zero standalone/parent FAC.",
                },
                "Actual federal assistance outlays ($2.84M) under ASST_NON exceed the $750k 2 CFR § 200.501 threshold with zero standalone or Schedule-R parent FAC filing past the 9-month § 200.512(a) window.",
            ),
            (
                "Q10_BENIGN_UMBRELLA_FAC",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2023",
                    "tax_period_begin": "2022-10-01",
                    "tax_period_end": "2023-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "88.0%",
                    "inflow_usd": fac_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "62.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "NONE_000",
                    "sched_r_parent_fac": "YES_2023",
                    "nicra_pbc": "NA_AUDIT",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Annual outlays of $2.84M under ASST_NON covered inside consolidated Schedule R parent EIN 2023 FAC filing.",
                },
                "Subsidiary EIN is consolidated under its disclosed Form 990 Schedule R parent's filed FY2023 FAC Single Audit; no missing-audit violation.",
            ),
            (
                "Q11_POS_ASST_NO_FAC_2022",
                "DISCREPANCY_CONFIRMED",
                ["MISSING_SINGLE_AUDIT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": "2022",
                    "tax_period_begin": "2021-10-01",
                    "tax_period_end": "2022-09-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "072->072",
                    "cfda": "98.001",
                    "pop_overseas_raw": "88.0%",
                    "inflow_usd": fac_amt,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "62.0%",
                    "pre_step_pp": "+00.0pp",
                    "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp",
                    "fac_filed": "NONE_000",
                    "sched_r_parent_fac": "NONE_000",
                    "nicra_pbc": "NA_AUDIT",
                    "sefa_finding": "MISSING",
                    "counterparty_note": "Annual outlays of $2.84M under ASST_NON federal grant >$750k threshold; >24mo overdue with zero FAC filing.",
                },
                "FY2022 federal assistance outlays ($2.84M) under ASST_NON are more than 24 months past the 2 CFR § 200.512(a) filing deadline with zero standalone or umbrella FAC record.",
            ),
        ]
        for q, lbl, arms, pf, rat in r4_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R04_FAC_S{s_idx}",
                    rule_family="UNIFORM_GUIDANCE_2CFR200_501_ASST_VS_FAR",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R04_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # 5. RULE_05_NICRA_PBC_BOUNDARY (2 DISCREPANCY_CONFIRMED / 1 VERIFIED_DRIFT_PENDING_PBC / 1 BENIGN_ACCOUNTING)
        r5_cases = [
            (
                "Q00_PENDING_PBC_NO_NICRA",
                "VERIFIED_DRIFT_PENDING_PBC",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "64.4%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "29.0%",
                    "pre_step_pp": "-01.3pp",
                    "post_drift_pp": "+22.8pp",
                    "line_11g_delta_pp": "+10.8pp",
                    "fac_filed": "YES_2025",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "MISSING_",
                    "sefa_finding": "NONE_IND",
                    "counterparty_note": "Public 990 XMLs prove +22.8pp post-ASU M&G+11g drift, but cognizant-agency NICRA rate letter is non-public.",
                },
                "Public Form 990 XMLs verify the +22.8pp post-ASU M&G and Line 11g surge, but without non-public NICRA rate letters and SEFA indirect-pool notes the proper audit tier is VERIFIED_DRIFT_PENDING_PBC.",
            ),
            (
                "Q01_POS_NICRA_CAP_BREACH",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "64.4%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "29.0%",
                    "pre_step_pp": "-01.3pp",
                    "post_drift_pp": "+22.8pp",
                    "line_11g_delta_pp": "+10.8pp",
                    "fac_filed": "YES_2025",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "CAP_14.2",
                    "sefa_finding": "OVER_26%",
                    "counterparty_note": "Attached NICRA caps indirect recovery at 14.2% while SEFA Finding 2025-002 documents 26.8% indirect charges.",
                },
                "Attached NICRA rate letter (14.2% cap) and Single Audit Finding 2025-002 (26.8% billed indirect rate) document an explicit unallowable indirect cost over-recovery.",
            ),
            (
                "Q10_BENIGN_APPROVED_NICRA",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "64.4%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "29.0%",
                    "pre_step_pp": "-01.3pp",
                    "post_drift_pp": "+22.8pp",
                    "line_11g_delta_pp": "+10.8pp",
                    "fac_filed": "YES_2025",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "APR_28.0",
                    "sefa_finding": "NONE_000",
                    "counterparty_note": "Attached cognizant-agency NICRA approved a 28.0% provisional rate and SEFA indirect reconciliation is clean.",
                },
                "Cognizant-agency approved NICRA rate (28.0%) reconciles directly to Part IX indirect charges with zero SEFA questioned costs.",
            ),
            (
                "Q11_POS_UNALLOWABLE_11G",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3",
                    "ntee": ntee,
                    "fiscal_year": fy_post,
                    "tax_period_begin": "2023-07-01",
                    "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON",
                    "agency_flow": "019->019",
                    "cfda": "19.510",
                    "pop_overseas_raw": "64.4%",
                    "inflow_usd": inflow,
                    "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "29.0%",
                    "pre_step_pp": "-01.3pp",
                    "post_drift_pp": "+22.8pp",
                    "line_11g_delta_pp": "+10.8pp",
                    "fac_filed": "YES_2025",
                    "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "CAP_14.2",
                    "sefa_finding": "LOBBY11G",
                    "counterparty_note": "SEFA Finding 2025-003 documents $4.1M of unallowable lobbying/fundraising fees charged to federal Line 11g.",
                },
                "SEFA Finding 2025-003 documents $4.1M in unallowable lobbying and fundraising fees billed through Part IX Line 11g inside federal indirect cost pools.",
            ),
        ]
        for q, lbl, arms, pf, rat in r5_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R05_NICRA_S{s_idx}",
                    rule_family="NICRA_PBC_BOUNDARY_AND_EPISTEMIC_RESTRAINT",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R05_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

    return records


def _compact_verdict_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize a Postgres model_verdicts row into a clean, leak-free training response (scrubbed of round/EQCR tells)."""
    return _scrub_completion_text(
        {
            "verdict_label": row["verdict_label"],
            "recomputed_math": row["recomputed_math_json"],
            "citations": row["citations_json"][:5] if isinstance(row["citations_json"], list) else row["citations_json"],
            "harmless_checklist": row["harmless_checklist_json"],
        }
    )


def export_postgres_preference_trajectories(dsn: str = DATABASE_URL) -> list[dict[str, Any]]:
    """Export adjudicated multi-lab trajectories from PostgreSQL as leak-free DPO/preference pairs."""
    trajectories: list[dict[str, Any]] = []
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT packet_id, detector_id, canonical_entity_id, award_identifier,
                       CAST(constant_dollars AS DOUBLE PRECISION), manifest_json, status
                FROM suspect_packets
                WHERE status IN ('PROMOTED_DOSSIER', 'VERIFIED_DRIFT_PENDING_PBC', 'CROSS_EXAM', 'ROUTED_DETECTOR_PR')
                ORDER BY detector_id, packet_id
                """
            )
            packets = cur.fetchall()
            cur.execute(
                """
                SELECT packet_id, lab_channel, round_number, verdict_label,
                       recomputed_math_json, citations_json, harmless_checklist_json
                FROM model_verdicts
                ORDER BY packet_id, round_number, lab_channel
                """
            )
            verdict_rows = cur.fetchall()

    by_packet: dict[str, list[dict[str, Any]]] = {}
    for pid, lab, rnd, lbl, math_j, cit_j, chk_j in verdict_rows:
        by_packet.setdefault(str(pid), []).append(
            {
                "lab_channel": lab,
                "round_number": int(rnd),
                "verdict_label": lbl,
                "recomputed_math_json": math_j,
                "citations_json": cit_j,
                "harmless_checklist_json": chk_j,
            }
        )

    for pid, det_id, cid, awd, const_usd, manifest, status in packets:
        pid_str = str(pid)
        vlist = by_packet.get(pid_str, [])
        if len(vlist) < 2:
            continue
        ledger_slice = manifest.get("ledger_slice", {}) if isinstance(manifest, dict) else {}
        # Never embed final_status or target labels inside prompt_context!
        prompt_context = {
            "packet_id": pid_str,
            "detector_id": det_id,
            "canonical_entity_id": str(cid) if cid is not None else None,
            "award_identifier": awd,
            "constant_dollars_usd": round(float(const_usd or 0.0), 2),
            "ledger_slice": ledger_slice,
        }
        prompt_str = json.dumps(prompt_context, sort_keys=True, default=str)
        if _FORBIDDEN_PATTERNS.search(prompt_str):
            continue

        r1 = [v for v in vlist if v["round_number"] == 1]
        r2 = [v for v in vlist if v["round_number"] >= 2]
        r1_by_lab = {v["lab_channel"]: v for v in r1}

        # Trajectory Type 1: True SAME-LAB Round-2 EQCR revision (same lab changed its label after cross-exam)
        same_lab_revisions = [
            (v2, r1_by_lab[v2["lab_channel"]])
            for v2 in r2
            if v2["lab_channel"] in r1_by_lab and v2["verdict_label"] != r1_by_lab[v2["lab_channel"]]["verdict_label"]
        ]
        if same_lab_revisions:
            v2_ch, v1_rej = same_lab_revisions[0]
            trajectories.append(
                {
                    "trajectory_id": f"SAME_LAB_EQCR:{pid_str}",
                    "trajectory_kind": "SAME_LAB_EQCR_REVISION",
                    "detector_id": det_id,
                    "prompt_context": prompt_context,
                    "chosen": _compact_verdict_dict(v2_ch),
                    "rejected": _compact_verdict_dict(v1_rej),
                }
            )
            continue

        # Trajectory Type 2: Cross-lab split (strictly distinct verdict_labels, consistent preference order)
        latest_by_lab = {v["lab_channel"]: v for v in sorted(vlist, key=lambda x: x["round_number"])}
        latest = list(latest_by_lab.values())
        restraint = [
            v for v in latest if v["verdict_label"] in ("BENIGN_ACCOUNTING", "INSUFFICIENT_EVIDENCE", "ENTITY_HOMONYM_MISMATCH")
        ]
        confirmed = [v for v in latest if v["verdict_label"] == "DISCREPANCY_CONFIRMED"]
        if restraint and confirmed:
            # Prefer restraint/epistemic-boundary verdicts on CROSS_EXAM / VERIFIED_DRIFT_PENDING_PBC / ROUTED_DETECTOR_PR
            # and prefer confirmed verdict on PROMOTED_DOSSIER.
            restraint_sorted = sorted(
                restraint,
                key=lambda v: (0 if v["verdict_label"] == "BENIGN_ACCOUNTING" else 1, v["lab_channel"]),
            )
            chosen_v = confirmed[0] if status == "PROMOTED_DOSSIER" else restraint_sorted[0]
            rejected_v = restraint_sorted[0] if status == "PROMOTED_DOSSIER" else confirmed[0]
            if chosen_v["verdict_label"] != rejected_v["verdict_label"]:
                trajectories.append(
                    {
                        "trajectory_id": f"SPLIT:{pid_str}",
                        "trajectory_kind": "CROSS_LAB_SPLIT_VERDICT",
                        "detector_id": det_id,
                        "prompt_context": prompt_context,
                        "chosen": _compact_verdict_dict(chosen_v),
                        "rejected": _compact_verdict_dict(rejected_v),
                    }
                )
                continue

        # Trajectory Type 3: Unanimous 3/3 (PROMOTED_DOSSIER or ROUTED_DETECTOR_PR) with schema-identical contrast
        if r1 and status in ("PROMOTED_DOSSIER", "ROUTED_DETECTOR_PR"):
            chosen_v = _compact_verdict_dict(r1[0])
            opposite_label = "BENIGN_ACCOUNTING" if status == "PROMOTED_DOSSIER" else "DISCREPANCY_CONFIRMED"
            base_cits = chosen_v.get("citations") if isinstance(chosen_v.get("citations"), list) else []
            contrast_cits = [
                {
                    **c,
                    "excerpt": "Unreconciled summary line cited without verifying statutory exclusion or award modification balance.",
                }
                for c in base_cits
                if isinstance(c, dict)
            ]
            rejected_v = {
                "verdict_label": opposite_label,
                "recomputed_math": chosen_v["recomputed_math"],
                "citations": contrast_cits,
                "harmless_checklist": chosen_v["harmless_checklist"],
            }
            trajectories.append(
                {
                    "trajectory_id": f"UNANIMOUS:{pid_str}",
                    "trajectory_kind": "CONSENSUS_VS_RULE_BLIND_CONTRAST",
                    "detector_id": det_id,
                    "prompt_context": prompt_context,
                    "chosen": chosen_v,
                    "rejected": rejected_v,
                }
            )

    return trajectories


def export_forensic_benchmark_suite(
    output_dir: Path = DEFAULT_BENCHMARK_DIR,
    *,
    include_postgres: bool = True,
    dsn: str = DATABASE_URL,
) -> dict[str, Any]:
    """Generate Anti-Goodhart 2x2 counterfactual twins + PostgreSQL preference trajectories + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    twins = build_claim_state_flip_2x2()
    for rec in twins:
        blob = json.dumps(rec)
        if _FORBIDDEN_PATTERNS.search(blob):
            raise ValueError(f"Forbidden stage1c/personal-disclosure token in twin {rec['item_id']}")

    pos_lens = [r["prompt_char_len"] for r in twins if r["is_positive"] == 1]
    neg_lens = [r["prompt_char_len"] for r in twins if r["is_positive"] == 0]
    mean_pos = sum(pos_lens) / len(pos_lens)
    mean_neg = sum(neg_lens) / len(neg_lens)
    mean_all = (sum(pos_lens) + sum(neg_lens)) / len(twins)
    rel_len_diff = abs(mean_pos - mean_neg) / mean_all
    length_auc = compute_roc_auc([float(r["prompt_char_len"]) for r in twins], [r["is_positive"] for r in twins])
    top_stump_field, top_stump_acc = compute_max_single_field_stump_accuracy(twins)

    if rel_len_diff > 0.05:
        raise ValueError(f"Anti-Goodhart length parity violated: rel_diff={rel_len_diff:.4f} > 0.05")
    if not (0.35 <= length_auc <= 0.65):
        raise ValueError(f"Anti-Goodhart surface-length AUC out of chance bounds: {length_auc:.4f}")
    if top_stump_acc > 0.72:
        raise ValueError(
            f"Anti-Goodhart single-field shortcut detected: field='{top_stump_field}' achieves accuracy={top_stump_acc:.4f} > 0.72"
        )

    twins_path = output_dir / "claim_state_flip_2x2.jsonl"
    with twins_path.open("w", encoding="utf-8") as fh:
        for rec in twins:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    trajectories: list[dict[str, Any]] = []
    if include_postgres:
        trajectories = export_postgres_preference_trajectories(dsn=dsn)
        for tr in trajectories:
            if _FORBIDDEN_PATTERNS.search(json.dumps(tr, default=str)):
                raise ValueError(f"Forbidden stage1c token in trajectory {tr['trajectory_id']}")

    traj_path = output_dir / "preference_trajectories.jsonl"
    with traj_path.open("w", encoding="utf-8") as fh:
        for tr in trajectories:
            fh.write(json.dumps(tr, sort_keys=True, default=str) + "\n")

    by_rule: dict[str, int] = {}
    by_label: dict[str, int] = {}
    for r in twins:
        by_rule[r["rule_family"]] = by_rule.get(r["rule_family"], 0) + 1
        by_label[r["expected_label"]] = by_label.get(r["expected_label"], 0) + 1

    traj_by_kind: dict[str, int] = {}
    for t in trajectories:
        traj_by_kind[t["trajectory_kind"]] = traj_by_kind.get(t["trajectory_kind"], 0) + 1

    completion_audit = audit_completion_surface_features(trajectories)

    # Disjointness assertion: verify 0 real EINs/award_identifiers from trajectories appear in 2x2 blind twins
    traj_ids: set[str] = set()
    for t in trajectories:
        pc = t.get("prompt_context") or {}
        if pc.get("award_identifier"):
            traj_ids.add(str(pc["award_identifier"]))
        ls = pc.get("ledger_slice") or {}
        if isinstance(ls, dict) and ls.get("ein"):
            traj_ids.add(str(ls["ein"]))
    twin_blob = "\n".join(r["prompt"] for r in twins)
    entity_overlap = sorted(tok for tok in traj_ids if len(tok) >= 9 and tok in twin_blob)
    if entity_overlap:
        raise ValueError(f"Train/eval entity overlap detected in 2x2 blind twins: {entity_overlap[:5]}")

    manifest = {
        "benchmark_version": "forensic_ngo_v1",
        "stage1c_leaks": 0,
        "train_eval_entity_overlap": 0,
        "claim_state_flip_2x2": {
            "total_items": len(twins),
            "blind_canary_stamped": all(r.get("__blind_canary_do_not_train__") is True for r in twins),
            "positive_count": len(pos_lens),
            "non_positive_count": len(neg_lens),
            "by_rule_family": by_rule,
            "by_expected_label": by_label,
            "mean_prompt_chars_positive": round(mean_pos, 2),
            "mean_prompt_chars_non_positive": round(mean_neg, 2),
            "relative_length_diff": round(rel_len_diff, 4),
            "surface_length_only_roc_auc": length_auc,
            "max_single_field_stump": {"field": top_stump_field, "accuracy": top_stump_acc},
            "anti_goodhart_gates_passed": rel_len_diff <= 0.05 and (0.35 <= length_auc <= 0.65) and top_stump_acc <= 0.72,
        },
        "preference_trajectories": {
            "total_pairs": len(trajectories),
            "by_kind": traj_by_kind,
            "completion_surface_audit": completion_audit,
        },
        "files": {
            "claim_state_flip_2x2": "data/benchmarks/forensic_ngo_v1/claim_state_flip_2x2.jsonl",
            "preference_trajectories": "data/benchmarks/forensic_ngo_v1/preference_trajectories.jsonl",
        },
    }
    (output_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = export_forensic_benchmark_suite()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
