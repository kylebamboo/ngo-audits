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
    status: Literal["PROMOTED_DOSSIER", "CROSS_EXAM", "ROUTED_DETECTOR_PR"]
    confirming_labs: list[LabChannel]
    dissenting_labs: list[LabChannel]
    arithmetic_verified: bool
    cross_exam_payload: dict[str, Any] | None = None
    detector_pr_payload: dict[str, Any] | None = None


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

    # Case 2: 1-of-3 or 2-of-3 split -> send ONLY flagging model's exact citations to dissenters.
    if len(confirming) in (1, 2):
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
