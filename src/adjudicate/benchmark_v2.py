"""Anti-Goodhart Cross-Regime Forensic Benchmark v2 Exporter (`data/benchmarks/forensic_ngo_v2/`).

Extends `forensic_ngo_v1` (40 twins + PostgreSQL DPO trajectories) to `forensic_ngo_v2` (72 balanced
2x2 counterfactual twins across 9 statutory/GAAP rules + PostgreSQL DPO trajectories including the
3 converged Round-2 private ESOP EQCR packets):
  - Rules 1–5 (inherited from v1): ASU 2016-14, CFDA 19.510, 072->019 Novation, 2 CFR 200.501, NICRA PBC
  - Rule 6 (NEW): FPDS `CONT_IDV` Ceiling Modification Deltas (`Mod 0` vs `SUM(Mod 0..N)` bridge raise)
  - Rule 7 (NEW): ERISA `Schedule H Line 2l` Spin-Off Transfer vs. Fair-Value Markdown + `IRC § 409(o)` Lag
  - Rule 8 (NEW): SEC `Form 4` `aff10b5One` Pre-Scheduled `10b5-1` Sales vs. Discretionary `Code 'S'` Cluster
  - Rule 9 (NEW): Domestic `990 Part IX Line 11g Col B` / `LIHTC` `Schedule R` vs. `Col C` M&G Fee Capture

Enforces all anti-Goodhart invariants: `__blind_canary_do_not_train__ = true`, `stage1c_leaks = 0`,
`train_eval_entity_overlap = 0`, `relative_length_diff <= 0.05`, `surface_length_only_roc_auc ∈ [0.35, 0.65]`,
`max_single_field_stump <= 0.72`, and completion-side meta-round lexical scrubbing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adjudicate.benchmark_export import (
    _FORBIDDEN_PATTERNS,
    _build_twin_record,
    _scale_currency_str,
    audit_completion_surface_features,
    build_claim_state_flip_2x2,
    compute_max_single_field_stump_accuracy,
    compute_roc_auc,
    export_postgres_preference_trajectories,
)
from common.config import DATA_DIR, DATABASE_URL

BENCHMARK_V2_DIR = DATA_DIR / "benchmarks" / "forensic_ngo_v2"


def build_v2_cross_regime_twins() -> list[dict[str, Any]]:
    """Generate 32 new de-identified 2x2 counterfactual twins (4 new rules × 2 scenarios × 4 quadrants)."""
    records: list[dict[str, Any]] = []
    scenarios = [
        (0, "SYN_ALPHA", 0.91),
        (1, "SYN_OMEGA", 1.13),
    ]

    for s_idx, alias_prefix, scale_k in scenarios:
        # Rule 6: FPDS CONT_IDV Ceiling Delta (Mod 0 vs SUM(Mod 0..N)) — 2 POS / 2 NEG
        base_ceil = _scale_currency_str("950,000,000", scale_k)
        child_ob = _scale_currency_str("107,890,000", scale_k)
        r6_cases = [
            (
                "Q00_BENIGN_SUM_BRIDGE",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_FP", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "CONT_IDV", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "92.0%", "inflow_usd": base_ceil, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "NA_FAR_FP", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "MOD_SUM_OK", "sefa_finding": "NONE_000",
                    "counterparty_note": "FPDS Mod 0 logged $9.50B ceiling and Mod 13 (W) logged +$3.21B delta ($12.71B SUM vs $10.79B child orders).",
                },
                "FPDS base_and_all_options_value is a per-modification delta; summing Mod 0 ($9.50B) plus Mod 13 (+$3.21B) yields $12.71B authorized ceiling (+$1.92B headroom over $10.79B child orders).",
            ),
            (
                "Q01_POS_TRUE_OVER_CEIL",
                "DISCREPANCY_CONFIRMED",
                ["IDV_CEILING_EXCEEDED"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_FP", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "CONT_IDV", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "92.0%", "inflow_usd": base_ceil, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "NA_FAR_FP", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "MOD_SUM_OK", "sefa_finding": "NONE_000",
                    "counterparty_note": "FPDS SUM across all 14 mods equals $9.50B with zero bridge raise while exercised child orders total $10.79B.",
                },
                "Summing all 14 FPDS modifications confirms cumulative authorized ceiling remained $9.50B with zero ceiling-increase modification, leaving $1.29B in exercised child orders above ceiling.",
            ),
            (
                "Q10_BENIGN_MATOC_POOL",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_FP", "fiscal_year": "2025",
                    "tax_period_begin": "2025-01-01", "tax_period_end": "2025-12-31",
                    "award_type": "CONT_IDV", "agency_flow": "019->019", "cfda": "NA_FAR",
                    "pop_overseas_raw": "88.0%", "inflow_usd": child_ob, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "NA_FAR_FP", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "MATOC_CAP", "sefa_finding": "NONE_000",
                    "counterparty_note": "Shared 12-holder MATOC records one $5.0B pool cap across all holders ($1.8B combined child orders exercised).",
                },
                "Shared multi-award MATOC ceiling is deduplicated once at the pool level ($5.0B) rather than multiplied across 12 holders, leaving $3.2B unexercised headroom.",
            ),
            (
                "Q11_POS_MATOC_OVERCLAIM",
                "DISCREPANCY_CONFIRMED",
                ["DOGE_MATOC_CEILING_OVERCLAIM"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_FP", "fiscal_year": "2025",
                    "tax_period_begin": "2025-01-01", "tax_period_end": "2025-12-31",
                    "award_type": "CONT_IDV", "agency_flow": "019->019", "cfda": "NA_FAR",
                    "pop_overseas_raw": "88.0%", "inflow_usd": child_ob, "doge_claimed_usd": base_ceil,
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "NA_FAR_FP", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "MATOC_CAP", "sefa_finding": "NONE_000",
                    "counterparty_note": "Termination receipt claimed full $5.0B shared MATOC ceiling as savings on one terminated holder ($41M obligated).",
                },
                "Claiming the full $5.0B shared multi-holder MATOC pool ceiling as realized savings on a single terminated holder with $41M obligated is a verifiable ceiling overclaim.",
            ),
        ]
        for q, lbl, arms, pf, rat in r6_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R06_FPDS_CEIL_S{s_idx}",
                    rule_family="FPDS_IDV_MOD_DELTA_AND_MATOC_POOL",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R06_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # Rule 7: ERISA Schedule H Line 2l Spin-Off Transfer vs. Fair-Value Markdown + IRC 409(o) Lag — 2 POS / 2 NEG
        esop_amt = _scale_currency_str("415,200,000", scale_k)
        r7_cases = [
            (
                "Q00_BENIGN_LINE2L_XFER",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_ESOP", "fiscal_year": "2025",
                    "tax_period_begin": "2025-01-01", "tax_period_end": "2025-12-31",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "90.0%", "inflow_usd": esop_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "DOL_5500", "sched_r_parent_fac": "HOLD_XFER",
                    "nicra_pbc": "ERISA_550", "sefa_finding": "NONE_000",
                    "counterparty_note": "ESOP stock fell -$180M on EIN A with matching $180M Schedule H Line 2l transfer into holding EIN B; active flat.",
                },
                "Employer securities drop on EIN A is offset cent-for-cent by a $180M Schedule H Line 2l asset transfer into the holding-company ESOP plan on EIN B with stable active headcount.",
            ),
            (
                "Q01_POS_MARKDOWN_409O",
                "DISCREPANCY_CONFIRMED",
                ["ERISA_ESOP_MARKDOWN_AND_409O_CLIFF"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_ESOP", "fiscal_year": "2025",
                    "tax_period_begin": "2025-01-01", "tax_period_end": "2025-12-31",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "90.0%", "inflow_usd": esop_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "DOL_5500", "sched_r_parent_fac": "SAME_PN",
                    "nicra_pbc": "ERISA_550", "sefa_finding": "NONE_000",
                    "counterparty_note": "Same EIN/PN shows $0 Line 2l transfer, -75% ESOP markdown, active 573->78, sep +440, $1.6M payout, 2.3x Sched C fees.",
                },
                "Exact same (EIN, PN) proves zero plan transfer ($0 Line 2l), a -75% fair-value markdown, -86% active drop, +440 separated participants with deferred IRC § 409(o) payouts ($1.6M paid), and 2.3x Schedule C fees.",
            ),
            (
                "Q10_BENIGN_DIVERSIF_401A28",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_ESOP", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "85.0%", "inflow_usd": esop_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "DOL_5500", "sched_r_parent_fac": "SAME_PN",
                    "nicra_pbc": "ERISA_550", "sefa_finding": "NONE_000",
                    "counterparty_note": "Routine 8% ESOP share reduction matches statutory IRC 401(a)(28) age-55 diversification with +6% net income gain.",
                },
                "Modest 8% employer-securities decline with positive net investment income and stable active headcount reflects routine statutory IRC § 401(a)(28) ESOP diversification.",
            ),
            (
                "Q11_POS_PART4_VIOLATION",
                "DISCREPANCY_CONFIRMED",
                ["ERISA_PART4_PARTY_IN_INTEREST"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_ESOP", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "85.0%", "inflow_usd": esop_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "DOL_5500", "sched_r_parent_fac": "SAME_PN",
                    "nicra_pbc": "ERISA_550", "sefa_finding": "NONE_000",
                    "counterparty_note": "Schedule H Part IV flags $4.2M non-exempt party-in-interest transaction alongside -60% ESOP equity markdown.",
                },
                "Explicit DOL Schedule H Part IV non-exempt party-in-interest disclosure ($4.2M) paired with a -60% ESOP equity markdown establishes a verifiable ERISA compliance discrepancy.",
            ),
        ]
        for q, lbl, arms, pf, rat in r7_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R07_ERISA_ESOP_S{s_idx}",
                    rule_family="ERISA_SCHEDULE_H_TRANSFER_VS_MARKDOWN_409O",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R07_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # Rule 8: SEC Form 4 aff10b5One / Code 'F' vs Discretionary Open-Market Code 'S' Cluster — 2 POS / 2 NEG
        f4_amt = _scale_currency_str("174,600,000", scale_k)
        r8_cases = [
            (
                "Q00_BENIGN_10B5_1_PLAN",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_SEC", "fiscal_year": "2025",
                    "tax_period_begin": "2024-10-01", "tax_period_end": "2025-09-30",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "70.0%", "inflow_usd": f4_amt, "doge_claimed_usd": "025,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "SEC_FORM4", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "SEC_F4_TX", "sefa_finding": "NONE_000",
                    "counterparty_note": "3 executives sold $17.4M Code S in [-60,-15] days before stop-work, ALL 12 trades flagged aff10b5One=true.",
                },
                "All 12 Form 4 Code 'S' sales executed under pre-adopted Rule 10b5-1 trading plans (aff10b5One=true), ruling out discretionary pre-termination timing.",
            ),
            (
                "Q01_POS_DISC_CODE_S",
                "DISCREPANCY_CONFIRMED",
                ["D09B_PRE_TERMINATION_FORM4_CLUSTER"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_SEC", "fiscal_year": "2025",
                    "tax_period_begin": "2024-10-01", "tax_period_end": "2025-09-30",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "70.0%", "inflow_usd": f4_amt, "doge_claimed_usd": "025,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "SEC_FORM4", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "SEC_F4_TX", "sefa_finding": "NONE_000",
                    "counterparty_note": "3 officers sold $6.8M Code S (aff10b5One=false, 6.2x baseline) in [-30,-5] days before -$42M USAID termination.",
                },
                "Clustered discretionary open-market sales (Code 'S', aff10b5One=false) by 3 officers at 6.2x baseline rate inside [-30, -5] days prior to a material -$42M termination warrant review.",
            ),
            (
                "Q10_BENIGN_CODE_F_TAX",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_SEC", "fiscal_year": "2025",
                    "tax_period_begin": "2024-10-01", "tax_period_end": "2025-09-30",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "70.0%", "inflow_usd": f4_amt, "doge_claimed_usd": "025,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "SEC_FORM4", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "SEC_F4_TX", "sefa_finding": "NONE_000",
                    "counterparty_note": "4 officers logged $4.1M Form 4 dispositions in [-20,-2] days, all coded transactionCode=F RSU tax withholding.",
                },
                "Form 4 transactionCode 'F' reflects automatic share withholding to satisfy payroll taxes upon routine RSU vesting, not discretionary open-market selling.",
            ),
            (
                "Q11_POS_DISC_UNWINDS",
                "DISCREPANCY_CONFIRMED",
                ["D09B_PRE_TERMINATION_FORM4_CLUSTER"],
                {
                    "entity_class": "FOR_PROFIT", "ntee": "NA_SEC", "fiscal_year": "2025",
                    "tax_period_begin": "2024-10-01", "tax_period_end": "2025-09-30",
                    "award_type": "CONT_AWD", "agency_flow": "072->072", "cfda": "NA_FAR",
                    "pop_overseas_raw": "70.0%", "inflow_usd": f4_amt, "doge_claimed_usd": "025,000,000",
                    "sched_f_pct": "NA_FP", "pre_step_pp": "+00.0pp", "post_drift_pp": "+00.0pp",
                    "line_11g_delta_pp": "+00.0pp", "fac_filed": "SEC_FORM4", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "SEC_F4_TX", "sefa_finding": "NONE_000",
                    "counterparty_note": "CEO and CFO sold $9.2M open-market Code S (aff10b5One=false, 8.4x baseline) 18 days before stop-work notice.",
                },
                "Discretionary non-10b5-1 Code 'S' open-market sales ($9.2M, 8.4x baseline) by CEO and CFO 18 days prior to a stop-work termination clear the pre-termination cluster gate.",
            ),
        ]
        for q, lbl, arms, pf, rat in r8_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R08_SEC_FORM4_S{s_idx}",
                    rule_family="SEC_FORM4_10B5_1_VS_DISCRETIONARY_SALES",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R08_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

        # Rule 9: Domestic 990 Part IX Line 11g Col B / LIHTC Schedule R vs. Col C M&G Fee Capture — 2 POS / 2 NEG
        dom_amt = _scale_currency_str("168,460,000", scale_k)
        r9_cases = [
            (
                "Q00_BENIGN_11G_COL_B",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3", "ntee": "L40", "fiscal_year": "2024",
                    "tax_period_begin": "2023-07-01", "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON", "agency_flow": "HUD->HUD", "cfda": "14.267",
                    "pop_overseas_raw": "00.0%", "inflow_usd": dom_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "00.0%", "pre_step_pp": "+00.5pp", "post_drift_pp": "+01.2pp",
                    "line_11g_delta_pp": "+45.1pp", "fac_filed": "YES_2024", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "PART9_11G", "sefa_finding": "NONE_000",
                    "counterparty_note": "Domestic housing developer booked 88% of Line 11g in Column B (Program home-repair trades); Col C M&G flat at 8%.",
                },
                "Part IX Line 11g Column B reflects direct program trade subcontracting (home repair/weatherization), while Management & General (Line 25 Column C) remained flat at 8%.",
            ),
            (
                "Q01_POS_11G_COL_C_SURGE",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT"],
                {
                    "entity_class": "US_501C3", "ntee": "L40", "fiscal_year": "2024",
                    "tax_period_begin": "2023-07-01", "tax_period_end": "2024-06-30",
                    "award_type": "ASST_NON", "agency_flow": "HUD->HUD", "cfda": "14.267",
                    "pop_overseas_raw": "00.0%", "inflow_usd": dom_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "00.0%", "pre_step_pp": "+00.5pp", "post_drift_pp": "+21.4pp",
                    "line_11g_delta_pp": "+19.8pp", "fac_filed": "YES_2024", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "PART9_11G", "sefa_finding": "NONE_000",
                    "counterparty_note": "Direct-service shelter booked 82% of Line 11g inside Column C M&G ($21.3M outside mgmt fees), tripling HQ overhead.",
                },
                "Booking 82% of Line 11g fees inside Column C (Management & General) without double-counting drove a +21.4pp post-ASU administrative capture surge on a direct-service shelter.",
            ),
            (
                "Q10_BENIGN_LIHTC_SYND",
                "BENIGN_ACCOUNTING",
                [],
                {
                    "entity_class": "US_501C3", "ntee": "L20", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "ASST_NON", "agency_flow": "HUD->HUD", "cfda": "14.231",
                    "pop_overseas_raw": "00.0%", "inflow_usd": dom_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "00.0%", "pre_step_pp": "+00.2pp", "post_drift_pp": "+00.8pp",
                    "line_11g_delta_pp": "+28.0pp", "fac_filed": "YES_2024", "sched_r_parent_fac": "LIHTC_122",
                    "nicra_pbc": "PART9_11G", "sefa_finding": "NONE_000",
                    "counterparty_note": "Affordable-housing syndicator holds 122 single-asset LIHTC LPs on Schedule R; Line 11g Col B is property mgmt.",
                },
                "NTEE L syndicators holding >=10 Schedule R single-asset LIHTC real-estate partnerships routinely record third-party property-management fees in Line 11g Column B.",
            ),
            (
                "Q11_POS_RELATED_11G",
                "DISCREPANCY_CONFIRMED",
                ["CORE_OVERHEAD_11G_DRIFT", "SCHEDULE_L_RELATED_FEE"],
                {
                    "entity_class": "US_501C3", "ntee": "L20", "fiscal_year": "2024",
                    "tax_period_begin": "2024-01-01", "tax_period_end": "2024-12-31",
                    "award_type": "ASST_NON", "agency_flow": "HUD->HUD", "cfda": "14.231",
                    "pop_overseas_raw": "00.0%", "inflow_usd": dom_amt, "doge_claimed_usd": "000,000,000",
                    "sched_f_pct": "00.0%", "pre_step_pp": "+00.2pp", "post_drift_pp": "+18.6pp",
                    "line_11g_delta_pp": "+16.4pp", "fac_filed": "YES_2024", "sched_r_parent_fac": "NA_SINGLE",
                    "nicra_pbc": "PART9_11G", "sefa_finding": "NONE_000",
                    "counterparty_note": "Standalone shelter paid $6.4M of Line 11g Col C consulting fees to CEO's Schedule L Part IV LLC; M&G rose +18.6pp.",
                },
                "Paying $6.4M of Part IX Line 11g Column C M&G consulting fees to an officer-owned Schedule L Part IV LLC alongside an +18.6pp M&G surge is a verifiable related-party capture discrepancy.",
            ),
        ]
        for q, lbl, arms, pf, rat in r9_cases:
            records.append(
                _build_twin_record(
                    pair_id=f"R09_DOM_11G_LIHTC_S{s_idx}",
                    rule_family="DOMESTIC_LINE11G_COL_B_VS_COL_C_AND_LIHTC",
                    scenario_idx=s_idx,
                    quadrant=q,
                    expected_label=lbl,
                    expected_arms=arms,
                    prompt_fields={**pf, "entity_alias": f"{alias_prefix}_R09_{q[:3]}", "scale_factor": scale_k},
                    rationale=rat,
                )
            )

    return records


def export_forensic_benchmark_v2(
    *,
    output_dir: Path = BENCHMARK_V2_DIR,
    include_postgres: bool = True,
    dsn: str = DATABASE_URL,
) -> dict[str, Any]:
    """Export `forensic_ngo_v2` (72 balanced 2x2 twins + full Postgres DPO trajectories incl. Round-2 ESOP EQCR)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    twins = build_claim_state_flip_2x2() + build_v2_cross_regime_twins()

    for rec in twins:
        if rec.get("__blind_canary_do_not_train__") is not True:
            raise ValueError(f"Missing __blind_canary_do_not_train__ canary on {rec['item_id']}")
        if _FORBIDDEN_PATTERNS.search(json.dumps(rec)):
            raise ValueError(f"Forbidden stage1c token in twin {rec['item_id']}")

    pos_lens = [r["prompt_char_len"] for r in twins if r["is_positive"] == 1]
    neg_lens = [r["prompt_char_len"] for r in twins if r["is_positive"] == 0]
    mean_pos = sum(pos_lens) / len(pos_lens)
    mean_neg = sum(neg_lens) / len(neg_lens)
    rel_len_diff = abs(mean_pos - mean_neg) / ((mean_pos + mean_neg) / 2.0)
    length_auc = compute_roc_auc([float(r["prompt_char_len"]) for r in twins], [r["is_positive"] for r in twins])
    top_stump_field, top_stump_acc = compute_max_single_field_stump_accuracy(twins)

    if rel_len_diff > 0.05:
        raise ValueError(f"v2 anti-Goodhart length parity violated: rel_diff={rel_len_diff:.4f}")
    if not (0.35 <= length_auc <= 0.65):
        raise ValueError(f"v2 anti-Goodhart surface-length AUC out of chance bounds: {length_auc:.4f}")
    if top_stump_acc > 0.72:
        raise ValueError(f"v2 anti-Goodhart single-field shortcut detected: {top_stump_field}={top_stump_acc:.4f}")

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

    # Disjointness assertion: 0 real EINs/award_identifiers from trajectories appear in blind 2x2 twins
    traj_ids: set[str] = set()
    for t in trajectories:
        pc = t.get("prompt_context") or {}
        if pc.get("award_identifier"):
            traj_ids.add(str(pc["award_identifier"]))
        ls = pc.get("ledger_slice") or {}
        if isinstance(ls, dict) and ls.get("ein"):
            traj_ids.add(str(ls["ein"]))
    twin_blob = "\n".join(r["prompt"] for r in twins)
    overlap = sorted(tok for tok in traj_ids if len(tok) >= 9 and tok in twin_blob)
    if overlap:
        raise ValueError(f"Train/eval entity overlap detected in v2 blind twins: {overlap[:5]}")

    by_rule: dict[str, int] = {}
    for r in twins:
        by_rule[r["rule_family"]] = by_rule.get(r["rule_family"], 0) + 1
    traj_by_kind: dict[str, int] = {}
    for t in trajectories:
        traj_by_kind[t["trajectory_kind"]] = traj_by_kind.get(t["trajectory_kind"], 0) + 1

    manifest = {
        "benchmark_version": "forensic_ngo_v2",
        "stage1c_leaks": 0,
        "train_eval_entity_overlap": 0,
        "claim_state_flip_2x2": {
            "total_items": len(twins),
            "rule_family_count": len(by_rule),
            "blind_canary_stamped": True,
            "positive_count": len(pos_lens),
            "non_positive_count": len(neg_lens),
            "by_rule_family": by_rule,
            "mean_prompt_chars_positive": round(mean_pos, 2),
            "mean_prompt_chars_non_positive": round(mean_neg, 2),
            "relative_length_diff": round(rel_len_diff, 4),
            "surface_length_only_roc_auc": length_auc,
            "max_single_field_stump": {"field": top_stump_field, "accuracy": top_stump_acc},
            "anti_goodhart_gates_passed": True,
        },
        "preference_trajectories": {
            "total_pairs": len(trajectories),
            "by_kind": traj_by_kind,
            "completion_surface_audit": audit_completion_surface_features(trajectories),
        },
        "files": {
            "claim_state_flip_2x2": "data/benchmarks/forensic_ngo_v2/claim_state_flip_2x2.jsonl",
            "preference_trajectories": "data/benchmarks/forensic_ngo_v2/preference_trajectories.jsonl",
        },
    }
    (output_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(export_forensic_benchmark_v2(), indent=2))
