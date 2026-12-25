"""Deterministic 3-lab blind verdict comparator and #cross-exam router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from adjudicate.schemas import DocumentCitation, LabChannel, VerdictJSON

RouteTarget = Literal["#ngo-usaid-dossiers", "#ngo-usaid-cross-exam", "#ngo-usaid-detector-prs"]


@dataclass(frozen=True)
class CrossExamRoutingDecision:
    """Deterministic routing outcome for 3 blind model verdicts."""

    packet_id: str
    target_channel: RouteTarget
    status: Literal["PROMOTED_DOSSIER", "VERIFIED_DRIFT_PENDING_PBC", "CROSS_EXAM", "ROUTED_DETECTOR_PR", "CLOSED_GAP"]
    confirming_labs: list[LabChannel]
    dissenting_labs: list[LabChannel]
    arithmetic_verified: bool
    cross_exam_payload: dict[str, Any] | None = None
    detector_pr_payload: dict[str, Any] | None = None
    pbc_request_schedule: list[str] | None = None


def route_three_lab_verdicts(verdicts: list[VerdictJSON]) -> CrossExamRoutingDecision:
    """Compare 3 independent lab verdicts from #ngo-usaid-codex (gpt-6.2-sol high), #ngo-usaid-neon (gemini-4-neon-high), and #ngo-usaid-deepseek (deepseek-flash)."""
    if len(verdicts) != 3:
        raise ValueError(f"Exactly 3 lab verdicts required for blind routing, got {len(verdicts)}.")

    packet_ids = {v.packet_id for v in verdicts}
    if len(packet_ids) != 1:
        raise ValueError(f"Mismatched packet_ids in verdict batch: {sorted(packet_ids)}")
    packet_id = next(iter(packet_ids))

    labs = {v.lab_channel for v in verdicts}
    if len(labs) != 3:
        raise ValueError("All 3 verdicts must come from distinct lab channels.")

    confirming = [v for v in verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
    dissenting = [v for v in verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
    confirming_labs = sorted(v.lab_channel for v in confirming)
    dissenting_labs = sorted(v.lab_channel for v in dissenting)

    # Case 1: 3-of-3 unanimous confirmation -> deterministic arithmetic verification -> #verified-dossiers.
    if len(confirming) == 3:
        math_ok = all(v.arithmetic_is_consistent() for v in confirming)
        if not math_ok:
            # Arithmetic inconsistency demotes to #cross-exam rather than publishing a bad dossier.
            return CrossExamRoutingDecision(
                packet_id=packet_id,
                target_channel="#ngo-usaid-cross-exam",
                status="CROSS_EXAM",
                confirming_labs=confirming_labs,
                dissenting_labs=[],
                arithmetic_verified=False,
                cross_exam_payload={
                    "reason": "ARITHMETIC_MISMATCH_IN_UNANIMOUS_VERDICT",
                    "labs": [
                        {
                            "lab": v.lab_channel,
                            "inflow": str(v.recomputed_inflow_usd),
                            "outflow": str(v.recomputed_outflow_usd),
                            "delta": str(v.recomputed_delta_usd),
                        }
                        for v in confirming
                    ],
                },
            )
        return CrossExamRoutingDecision(
            packet_id=packet_id,
            target_channel="#ngo-usaid-dossiers",
            status="PROMOTED_DOSSIER",
            confirming_labs=confirming_labs,
            dissenting_labs=[],
            arithmetic_verified=True,
        )

    # Case 2: 1-of-3 or 2-of-3 split -> Round-2 EQCR first; if the dissenting lab completed Round-2 EQCR,
    # 2/3 confirm with verified math, and the dissenter holds INSUFFICIENT_EVIDENCE strictly on unverified NICRA
    # (having ruled out forward funding, commodities, and group exemptions), promote as VERIFIED_DRIFT_PENDING_PBC.
    if len(confirming) in (1, 2):
        if (
            len(confirming) == 2
            and len(dissenting) == 1
            and dissenting[0].round_number >= 2
            and dissenting[0].verdict_label == "INSUFFICIENT_EVIDENCE"
            and not dissenting[0].harmless_checklist.nicra_ruled_out
            and dissenting[0].harmless_checklist.forward_funding_ruled_out
            and dissenting[0].harmless_checklist.commodities_in_kind_ruled_out
            and dissenting[0].harmless_checklist.group_exemption_or_fiscal_sponsor_ruled_out
            and all(v.arithmetic_is_consistent() for v in confirming)
        ):
            pbc_schedule = [
                "Negotiated Indirect Cost Rate Agreement (NICRA) rate letters covering pre- and post-drift fiscal years (or 2 CFR § 200.414(f) 10% de minimis election).",
                "Audited Schedule of Expenditures of Federal Awards (SEFA) notes & FAC Single Audit PDF indirect-cost pool reconciliation.",
                "Form 990 Part IX Line 11g outside-services sub-ledger broken out by federal award ID (FAIN/PIID) and domestic vs. overseas delivery.",
                "Functional-expense allocation methodology workpapers documenting any FASB ASU 2016-14 (ASC 958) cost-pool reclassifications.",
            ]
            return CrossExamRoutingDecision(
                packet_id=packet_id,
                target_channel="#ngo-usaid-dossiers",
                status="VERIFIED_DRIFT_PENDING_PBC",
                confirming_labs=confirming_labs,
                dissenting_labs=dissenting_labs,
                arithmetic_verified=True,
                pbc_request_schedule=pbc_schedule,
            )

        # Case 2b (v1.8 Code-as-Memory): Terminal Post-EQCR PBC_HOLD_LOW_FLOW routing.
        # When Round-2 EQCR finishes with 2/3 labs converged on INSUFFICIENT_EVIDENCE and only 1 lab
        # dissenting on $0.00 documented cross-entity outflow, close cleanly into terminal CLOSED_GAP
        # preserving the PBC request schedule instead of leaving it stuck in an open CROSS_EXAM queue.
        if (
            len(confirming) == 1
            and len(dissenting) == 2
            and all(v.round_number >= 2 and v.verdict_label == "INSUFFICIENT_EVIDENCE" for v in dissenting)
            and float(confirming[0].recomputed_outflow_usd) == 0.0
        ):
            return CrossExamRoutingDecision(
                packet_id=packet_id,
                target_channel="#ngo-usaid-cross-exam",
                status="CLOSED_GAP",
                confirming_labs=confirming_labs,
                dissenting_labs=dissenting_labs,
                arithmetic_verified=True,
                cross_exam_payload={
                    "reason": "POST_EQCR_PBC_HOLD_LOW_FLOW",
                    "converged_insuff_labs": dissenting_labs,
                    "lone_confirming_lab": confirming_labs,
                },
                pbc_request_schedule=[
                    "Non-public plan adoption agreements, participating-employer census/rosters, and IRC § 414(b)/(c) controlled-group documentation.",
                    "Intercompany shared-services, lease, and FAR Part 31 / 2 CFR § 200.414 cost-allocation workpapers.",
                    "Complete unredacted Form 990 Schedule R Part IV/V XML and raw EFAST2 Form 5500 Schedule C/H filings.",
                ],
            )

        flagged_spans: list[dict[str, Any]] = []
        for v in confirming:
            cits: list[DocumentCitation] = v.citations
            flagged_spans.append(
                {
                    "flagging_lab": v.lab_channel,
                    "recomputed_delta_usd": str(v.recomputed_delta_usd),
                    "citations": [c.model_dump() for c in cits],
                }
            )
        return CrossExamRoutingDecision(
            packet_id=packet_id,
            target_channel="#ngo-usaid-cross-exam",
            status="CROSS_EXAM",
            confirming_labs=confirming_labs,
            dissenting_labs=dissenting_labs,
            arithmetic_verified=all(v.arithmetic_is_consistent() for v in confirming),
            cross_exam_payload={
                "reason": "SPLIT_VERDICT_TARGETED_SPAN_CROSS_EXAM",
                "target_dissenters": dissenting_labs,
                "flagged_document_spans": flagged_spans,
            },
        )

    # Case 3: 0-of-3 -> confirmed benign explanation -> route to #detector-prs for Code-as-Memory distillation.
    benign_factors = sorted(
        {f for v in verdicts for f in v.harmless_checklist.confirmed_benign_factors()}
    )
    return CrossExamRoutingDecision(
        packet_id=packet_id,
        target_channel="#ngo-usaid-detector-prs",
        status="ROUTED_DETECTOR_PR",
        confirming_labs=[],
        dissenting_labs=dissenting_labs,
        arithmetic_verified=all(v.arithmetic_is_consistent() for v in verdicts),
        detector_pr_payload={
            "packet_id": packet_id,
            "verdict_labels": {v.lab_channel: v.verdict_label for v in verdicts},
            "confirmed_benign_factors": benign_factors,
            "action": "Compile recurring benign accounting pattern into SQL/Python exclusion + regression test.",
        },
    )
