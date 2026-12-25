"""Unit & regression tests for v1.7: XML narrative parser, wide-net surprise ranker, closed triangles & double-blind Index=100."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from adjudicate.acp_client import ACPLabSpec, _isolate_spec_for_sandbox, build_blind_review_prompt
from adjudicate.double_blind import (
    BlindingLeakageError,
    assert_zero_leakage,
    blind_suspect_packet,
    hamilton_common_size_100,
    rehydrate_locked_verdicts,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import (
    DocumentCitation,
    HarmlessAccountingChecklist,
    StatisticalPrior,
    VerdictJSON,
)
from common.config import REPO_ROOT
from detectors.wide_net_ranker import (
    benjamini_hochberg_q,
    cauchy_combine_pvalues,
    compute_typed_chung_lu_surprise,
    effective_dof_fisher,
)
from ingest.xml_narratives import parse_990_supplemental_narratives


def test_parse_990_supplemental_narratives_extracts_filer_not_preparer() -> None:
    """Verify Schedule L Part V, Schedule R Part VII, Schedule O, TotalEmployeeCnt, and <Filer> name."""
    sample_xml = b"""<?xml version="1.0" encoding="utf-8"?>
    <Return xmlns="http://www.irs.gov/efile">
      <ReturnHeader>
        <TaxPeriodEndDt>2023-09-30</TaxPeriodEndDt>
        <TaxYr>2022</TaxYr>
        <PreparerFirmGrp><PreparerFirmName><BusinessNameLine1Txt>BIG FOUR TAX FIRM LLP</BusinessNameLine1Txt></PreparerFirmName></PreparerFirmGrp>
        <Filer>
          <EIN>042679824</EIN>
          <BusinessName><BusinessNameLine1Txt>JSI RESEARCH AND TRAINING INSTITUTE</BusinessNameLine1Txt></BusinessName>
        </Filer>
      </ReturnHeader>
      <ReturnData>
        <IRS990>
          <TotalEmployeeCnt>939</TotalEmployeeCnt>
          <CYTotalRevenueAmt>364944954</CYTotalRevenueAmt>
          <CYTotalExpensesAmt>358173032</CYTotalExpensesAmt>
        </IRS990>
        <IRS990ScheduleL>
          <SupplementalInformationDetail>
            <FormAndLineReferenceDesc>SCHEDULE L, PART IV</FormAndLineReferenceDesc>
            <ExplanationTxt>Shared services reimbursed at cost under written intercompany agreement.</ExplanationTxt>
          </SupplementalInformationDetail>
        </IRS990ScheduleL>
        <IRS990ScheduleR>
          <SupplementalInformationDetail>
            <FormAndLineReferenceDesc>SCHEDULE R, PART V</FormAndLineReferenceDesc>
            <ExplanationTxt>Co-located affiliate shares Boston office lease at cost allocation.</ExplanationTxt>
          </SupplementalInformationDetail>
        </IRS990ScheduleR>
        <IRS990ScheduleO>
          <SupplementalInformationDetail>
            <FormAndLineReferenceDesc>FORM 990, PART VI, LINE 12C</FormAndLineReferenceDesc>
            <ExplanationTxt>Annual conflict of interest disclosure required from all officers.</ExplanationTxt>
          </SupplementalInformationDetail>
        </IRS990ScheduleO>
      </ReturnData>
    </Return>"""
    parsed = parse_990_supplemental_narratives(sample_xml)
    assert parsed["ein"] == "042679824"
    assert parsed["filer_name"] == "JSI RESEARCH AND TRAINING INSTITUTE"
    assert parsed["total_employee_cnt"] == 939
    assert len(parsed["schedule_l_part_v_narratives"]) == 1
    assert "at cost" in parsed["schedule_l_part_v_narratives"][0]["explanation"]
    assert len(parsed["schedule_r_part_vii_narratives"]) == 1
    assert len(parsed["schedule_o_relevant_narratives"]) == 1


def test_orthogonal_surprise_math_and_typed_chung_lu() -> None:
    """Verify CCT winsorization (no 0.9995 cancellation), decoupled uncapped Fisher BH vs capped S(i), and typed Chung-Lu."""
    # Cauchy winsorization prevents ultra-quiet p=0.9995 from cancelling active p=0.001 alert!
    p_cct_anti_cancel = cauchy_combine_pvalues([0.001, 0.9995])
    assert p_cct_anti_cancel < 0.01

    # Decoupled Fisher: uncapped p_comb clears tight BH thresholds (< 1e-5) for m_i=2, while capped bits stay bounded
    p_uncap, b_uncap, b_cap, act2 = effective_dof_fisher([1e-4, 1e-4], b_max=6.0)
    assert act2 == 2
    assert p_uncap < 1e-6  # Uncapped clears BH q<0.05 across 47,559 entities!
    assert b_uncap > b_cap  # Capped leaderboard bits stay diversity-bounded!

    # Effective-DOF Fisher stays uniform-calibrated across m_i=3 vs m_i=5
    p3, b3, _, a3 = effective_dof_fisher([0.01, 0.02, 0.50], b_max=6.0)
    p5, b5, _, a5 = effective_dof_fisher([0.01, 0.02, 0.50, 0.50, 0.50], b_max=6.0)
    assert a3 == 2 and a5 == 2
    assert p3 < p5
    assert b3 > b5 > 0.0

    # BH q-values monotonic and bounded [0, 1]
    q = benjamini_hochberg_q(np.array([0.001, 0.01, 0.50, 0.90]))
    assert q[0] <= q[1] <= q[2] <= q[3] <= 1.0

    # Typed multipartite Chung-Lu strongly penalizes high-degree hub v
    mu_low, bits_low = compute_typed_chung_lu_surprise(
        edge_count_1=100_000, deg_u_1=10, deg_v_1=2, edge_count_2=10_000, deg_v_2=2, deg_w_2=3
    )
    mu_hub, bits_hub = compute_typed_chung_lu_surprise(
        edge_count_1=100_000, deg_u_1=10, deg_v_1=150, edge_count_2=10_000, deg_v_2=150, deg_w_2=3
    )
    assert bits_low > bits_hub + 10.0
    assert mu_low < mu_hub


def test_double_blind_packetizer_zero_leakage_footing_and_rehydration(tmp_path: Path) -> None:
    """Verify Hamilton Index=100 footing, zero-leakage guard, isolated ACP sandbox, and post-lock USD rehydration."""
    # Hamilton rounding guarantees additive exactness to 0.01
    vals = [Decimal("3333333.33"), Decimal("3333333.33"), Decimal("3333333.34")]
    scaled = hamilton_common_size_100(vals, Decimal("10000000.00"))
    assert sum(scaled, Decimal("0")) == Decimal("100.00")

    # Build a realistic canonical packet with sensitive identifiers & raw .sql
    art1 = tmp_path / "binder.json"
    art1.write_text(
        json.dumps(
            {
                "org_name": "SENSITIVE ALPHA FOUNDATION",
                "ein": "123456789",
                "uei": "ABCDEF123456",
                "phy_addr_norm": "44 FARNSWORTH ST|BOSTON|MA|02210",
                "total_revenue": 20_000_000.0,
                "mgmt_general_usd": 5_000_000.0,
                "nested_doge_json_str": json.dumps({"claimed_savings": 50_000_000.0, "net_obligated": 5_000_000.0}),
                "note": "Paid $2,500,000 under ASST_NON_7200AA22CA00009_072 at https://example.org/secret",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    art2 = tmp_path / "query.sql"
    art2.write_text("SELECT * FROM t WHERE ein = '123456789';", encoding="utf-8")

    canon_manifest = compile_suspect_packet(
        detector_id="d01_vanishing_field_dollar",
        ledger_slice={"org_name": "SENSITIVE ALPHA FOUNDATION", "ein": "123456789", "oblig_usd": 20_000_000.0},
        artifact_specs=[
            (art1, "application/json", "workpaper_binder"),
            (art2, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=Decimal("20000000.00"),
        award_identifier="ENGAGEMENT:EIN:123456789",
        base_dir=tmp_path,
    )
    canon_path = tmp_path / "canon_manifest.json"
    canon_path.write_text(canon_manifest.model_dump_json(indent=2), encoding="utf-8")

    prior = StatisticalPrior(
        archetype="US_501C3",
        magnitude_band="BAND_5M_75M",
        scrutiny_index=3.2,
        orthogonal_families_observed=5,
        orthogonal_families_active=2,
        calibrated_surprise_bits=7.4,
        scrutiny_discounted_score=3.8,
        archetype_bh_q_value=0.032,
        triangle_motif_type="M2_SAME_ROOF_FSRS_LOOP",
        expected_random_overlaps=0.0004,
        chung_lu_surprise_bits=11.2,
        reverse_exclusivity=0.62,
        temporal_status="VERIFIED_CONCURRENT",
    )

    blind_manifest_p, token_map_p = blind_suspect_packet(
        canon_path,
        anchor_usd=Decimal("20000000.00"),
        anchor_label="TOTAL_REVENUE = 100.00",
        statistical_prior=prior,
        sensitive_literals=["SENSITIVE ALPHA FOUNDATION", "123456789", "ABCDEF123456", "44 FARNSWORTH ST"],
        blind_stage_root=tmp_path / "blind_stage",
        private_maps_root=tmp_path / "private_maps",
    )

    blind_manifest = json.loads(blind_manifest_p.read_text(encoding="utf-8"))
    assert blind_manifest["packet_mode"] == "BLIND_COMMON_SIZE_100"
    assert blind_manifest["constant_dollars"] == "100.00"
    assert all(a["role"] != "reproducible_duckdb_query" for a in blind_manifest["artifacts"])

    # Verify prompt renders blinding protocol + base rate prior and zero leaks
    prompt = build_blind_review_prompt(blind_manifest_p, "#ngo-usaid-codex")
    assert "COMMON-SIZE BLINDING PROTOCOL" in prompt
    assert "STATISTICAL BASE-RATE PRIOR" in prompt
    assert "SENSITIVE ALPHA FOUNDATION" not in prompt
    assert "123456789" not in prompt
    assert "7200AA22CA00009" not in prompt

    # Verify ACP sandbox isolation strips REPO_ROOT mount!
    raw_spec = ACPLabSpec(
        lab_channel="#ngo-usaid-neon",
        slug="test_neon",
        command=["agy", "acp", "--sandbox", "--add-dir", str(REPO_ROOT)],
        model_candidates=("gemini-4-neon-high",),
    )
    iso = _isolate_spec_for_sandbox(raw_spec, blind_manifest_p.parent)
    assert str(REPO_ROOT) not in " ".join(iso.command)
    assert str(blind_manifest_p.parent) in iso.command

    # Verify leakage guard catches an injected leak
    (blind_manifest_p.parent / "leaked.txt").write_text("Leaked SENSITIVE ALPHA FOUNDATION", encoding="utf-8")
    with pytest.raises(BlindingLeakageError):
        assert_zero_leakage(blind_manifest_p.parent, ["SENSITIVE ALPHA FOUNDATION"])
    (blind_manifest_p.parent / "leaked.txt").unlink()

    # Round-trip locked INDEX_100 verdicts -> route_three_lab_verdicts -> rehydrate USD & canonical SHA
    b_sha = blind_manifest["artifacts"][0]["sha256"]
    chk = HarmlessAccountingChecklist(
        nicra_ruled_out=True,
        nicra_rationale="Ruled out on Index=100 basis.",
        forward_funding_ruled_out=True,
        forward_funding_rationale="Ruled out over multi-year window.",
        commodities_in_kind_ruled_out=True,
        commodities_in_kind_rationale="No commodity pass-through.",
        group_exemption_or_fiscal_sponsor_ruled_out=True,
        group_exemption_rationale="Standalone filer.",
    )
    blind_verdicts = [
        VerdictJSON(
            packet_id=blind_manifest["packet_id"],
            lab_channel=ch,
            round_number=1,
            verdict_label="DISCREPANCY_CONFIRMED",
            value_unit="INDEX_100",
            recomputed_inflow_usd=Decimal("100.00"),
            recomputed_outflow_usd=Decimal("75.00"),
            recomputed_delta_usd=Decimal("25.00"),
            entity_identity_confidence=0.95,
            citations=[DocumentCitation(source_type="XML_XPATH", locator="ENTITY_01/PartIX", artifact_sha256=b_sha, excerpt="ENTITY_01 mgmt=25.00")],
            harmless_checklist=chk,
            summary_note="ENTITY_01 shows 25.00 index delta on anchor 100.00.",
        )
        for ch in ("#ngo-usaid-codex", "#ngo-usaid-neon", "#ngo-usaid-deepseek")
    ]
    decision = route_three_lab_verdicts(blind_verdicts)
    assert decision.status == "PROMOTED_DOSSIER"
    assert decision.arithmetic_verified is True

    rehydrated = rehydrate_locked_verdicts(blind_verdicts, token_map_p)
    assert len(rehydrated) == 3
    assert rehydrated[0]["rehydrated_usd_math"]["inflow_usd"] == "20000000.00"
    assert rehydrated[0]["rehydrated_usd_math"]["delta_usd"] == "5000000.00"
    assert "SENSITIVE ALPHA FOUNDATION" in rehydrated[0]["summary_note_unmasked"]
    assert rehydrated[0]["citations"][0]["artifact_sha256"] == canon_manifest.artifacts[0].sha256


def test_double_blind_nested_json_and_prose_magnitude_scrubber(tmp_path: Path) -> None:
    """v1.8 Guard: nested JSON strings, claimed_value, and prose '$50 million'/'$5.2B' must never leak."""
    art = tmp_path / "doge_evidence.json"
    art.write_text(
        json.dumps(
            {
                "org_name": "ALPHA TELECOM LLC",
                "award_identifier": "ASST_NON_7200AA24CA00012_072",
                "receipt_detail": {
                    "claimed_savings": 50_000_000.0,
                    "claimed_value": 5_000_000.0,
                    "net_obligated": 5_000_000.0,
                },
                "legacy_evidence_json": json.dumps({"claimed_savings": 50_000_000.0, "net_obligated": 5_000_000.0}),
                "prose_note": "Claimed $50 million savings ($50M) against $5.0 million obligation.",
            }
        ),
        encoding="utf-8",
    )
    sql_art = tmp_path / "verify.sql"
    sql_art.write_text("SELECT 1;\n", encoding="utf-8")
    canon_manifest = compile_suspect_packet(
        detector_id="d02_termination_ledger_mismatch",
        ledger_slice={"org_name": "ALPHA TELECOM LLC", "oblig_2026_usd": 5_000_000.0},
        artifact_specs=[
            (art, "application/json", "doge_evidence"),
            (sql_art, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=Decimal("5000000.00"),
        award_identifier="TEST_BLIND_PROSE",
        base_dir=tmp_path,
    )
    canon_mp = tmp_path / "canon_manifest.json"
    canon_mp.write_text(canon_manifest.model_dump_json(indent=2), encoding="utf-8")

    blind_mp, _ = blind_suspect_packet(
        canon_mp,
        anchor_usd=Decimal("5000000.00"),
        anchor_label="TOTAL_OBLIG = 100.00",
        statistical_prior=StatisticalPrior(
            archetype="FOR_PROFIT",
            magnitude_band="BAND_5M_75M",
            scrutiny_index=0.5,
            orthogonal_families_observed=2,
            orthogonal_families_active=1,
            calibrated_surprise_bits=7.0,
            scrutiny_discounted_score=3.2,
            archetype_bh_q_value=0.05,
        ),
        sensitive_literals=["ALPHA TELECOM LLC"],
        blind_stage_root=tmp_path / "blind_stage",
        private_maps_root=tmp_path / "private_maps",
    )
    blind_art = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8")
    parsed = json.loads(blind_art)
    assert parsed["receipt_detail"]["claimed_savings"] == 1000.0
    assert parsed["receipt_detail"]["claimed_value"] == 100.0
    assert parsed["legacy_evidence_json"]["claimed_savings"] == 1000.0
    assert "50000000" not in blind_art
    assert "million" not in blind_art.lower()
    assert "$50M" not in blind_art


def test_router_terminal_post_eqcr_pbc_hold_low_flow() -> None:
    """v1.8 Code-as-Memory: 2/3 INSUFFICIENT_EVIDENCE post-R2 on $0.00 cross-flow routes to terminal CLOSED_GAP."""
    chk = HarmlessAccountingChecklist(
        nicra_ruled_out=False,
        nicra_rationale="Requires non-public PBC workpapers.",
        forward_funding_ruled_out=True,
        forward_funding_rationale="Checked.",
        commodities_in_kind_ruled_out=True,
        commodities_in_kind_rationale="Checked.",
        group_exemption_or_fiscal_sponsor_ruled_out=True,
        group_exemption_rationale="Checked.",
    )
    cit = DocumentCitation(source_type="FAC_ROW", locator="PN_509", artifact_sha256="a" * 64, excerpt="0.00 cross flow")
    verdicts = [
        VerdictJSON(
            packet_id="pkt-lowflow",
            lab_channel="#ngo-usaid-codex",
            round_number=2,
            verdict_label="INSUFFICIENT_EVIDENCE",
            value_unit="USD",
            recomputed_inflow_usd=Decimal("0.00"),
            recomputed_outflow_usd=Decimal("0.00"),
            recomputed_delta_usd=Decimal("0.00"),
            entity_identity_confidence=0.99,
            citations=[cit],
            harmless_checklist=chk,
            summary_note="Converged on PBC hold.",
        ),
        VerdictJSON(
            packet_id="pkt-lowflow",
            lab_channel="#ngo-usaid-neon",
            round_number=2,
            verdict_label="INSUFFICIENT_EVIDENCE",
            value_unit="USD",
            recomputed_inflow_usd=Decimal("0.00"),
            recomputed_outflow_usd=Decimal("0.00"),
            recomputed_delta_usd=Decimal("0.00"),
            entity_identity_confidence=0.92,
            citations=[cit],
            harmless_checklist=chk,
            summary_note="Converged on PBC hold.",
        ),
        VerdictJSON(
            packet_id="pkt-lowflow",
            lab_channel="#ngo-usaid-deepseek",
            round_number=1,
            verdict_label="DISCREPANCY_CONFIRMED",
            value_unit="USD",
            recomputed_inflow_usd=Decimal("100.00"),
            recomputed_outflow_usd=Decimal("0.00"),
            recomputed_delta_usd=Decimal("100.00"),
            entity_identity_confidence=0.80,
            citations=[cit],
            harmless_checklist=chk,
            summary_note="Confirmed governance gap despite $0 documented outflow.",
        ),
    ]
    decision = route_three_lab_verdicts(verdicts)
    assert decision.status == "CLOSED_GAP"
    assert decision.pbc_request_schedule is not None and len(decision.pbc_request_schedule) >= 1
