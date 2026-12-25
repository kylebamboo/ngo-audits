"""Unit & regression tests for v1.9a:
1. Hardened `d02_termination_ledger_mismatch` guardrails (`peak_running_obligated_usd`,
   `peak_running_ceiling_usd`, `fabs_left_truncated_risk`, `receipt_sibling_award_cnt`).
2. Multi-entity `BLIND_CLUSTER_100` shared-scalar packetizer (`ORG_C3_01..k`, `ORG_FP_01..m`,
   `PLAN_5500_01..p`, `OFFICER_01..n`), Hamilton rounding <= 0.01, zero-leakage gate,
   ACP sandbox isolation, and post-lock USD rehydration.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest

from adjudicate.acp_client import ACPLabSpec, _isolate_spec_for_sandbox, build_blind_review_prompt
from adjudicate.double_blind import (
    BlindingLeakageError,
    assert_zero_leakage,
    blind_cluster_packet,
    blind_suspect_packet,
    hamilton_scale_rows_to_index100,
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
from common.parquet_io import memory_duckdb
from detectors.d02_termination_ledger_mismatch import TerminationLedgerMismatchDetector


def test_d02_peak_running_obligated_filters_post2025_deob_trap() -> None:
    """Post-2025-01-01 FABS de-obligation down to 1% must NOT trigger DECIMAL_SHIFT_OVERCLAIM,
    while a genuine 10x over-peak claim MUST still trigger DECIMAL_SHIFT_OVERCLAIM."""
    bridge_rows = [
        # Case 1: Post-2025 de-obligation trap ($90k peak -> -$89k mod -> $1k net; claimed $90k looked like 90x->100x!)
        {
            "doge_row_id": "d-deob-100x",
            "kind": "grant",
            "agency": "State",
            "award_identifier": "SSF75024CA0004",
            "generated_unique_award_id": "ASST_NON_SSF75024CA0004_019",
            "award_bucket": "STANDALONE",
            "deleted_date": "2025-02-27",
            "claimed_value": 90_000.0,
            "claimed_savings": 90_000.0,
            "net_obligated": 1_000.0,
            "cumulative_outlays": 0.0,
            "outlay_status": "UNKNOWN_PRE_FILE_C",
            "period_of_performance_current_end_date": "2026-03-01",
            "join_status": "UNIQUE_HEURISTIC_GRANT_MATCH",
        },
        # Case 2: Genuine 10x unobligated overclaim ($5M peak, $0 deob, $50M claimed savings)
        {
            "doge_row_id": "d-true-10x",
            "kind": "grant",
            "agency": "USAID",
            "award_identifier": "7200AA24CA00012",
            "generated_unique_award_id": "ASST_NON_7200AA24CA00012_072",
            "award_bucket": "STANDALONE",
            "deleted_date": "2025-03-01",
            "claimed_value": 55_000_000.0,
            "claimed_savings": 50_000_000.0,
            "net_obligated": 5_000_000.0,
            "cumulative_outlays": 0.0,
            "outlay_status": "UNKNOWN_PRE_FILE_C",
            "period_of_performance_current_end_date": "2028-09-30",
            "join_status": "UNIQUE_HEURISTIC_GRANT_MATCH",
        },
        # Case 3: CONT_AWD ceiling reduction with sibling IDIQ orders
        {
            "doge_row_id": "d-cont-ceil",
            "kind": "contract",
            "agency": "State",
            "award_identifier": "19AQMM23F1355",
            "generated_unique_award_id": "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000",
            "award_bucket": "CHILD_ORDER",
            "deleted_date": "2025-09-08",
            "claimed_value": 121_000_000.0,
            "claimed_savings": 111_061_800.0,
            "net_obligated": 3_038_200.0,
            "cumulative_outlays": 0.0,
            "outlay_status": "UNKNOWN_PRE_FILE_C",
            "period_of_performance_current_end_date": "2028-05-10",
            "join_status": "UNIQUE_MATCH",
        },
    ]
    idv_rows = [
        {
            "idv_unique_award_id": "DUMMY_IDV",
            "children_net_obligated": 0.0,
            "children_known_outlays": 0.0,
            "idv_unexercised_ceiling": 0.0,
        }
    ]
    prime_txns = [
        # Case 1: $90k initial then -$89k post-2025 de-ob
        {
            "generated_unique_award_id": "ASST_NON_SSF75024CA0004_019",
            "action_date": "2024-03-19",
            "modification_number": "0",
            "action_type_code": "A1",
            "federal_action_obligation": 90_000.0,
            "base_and_all_options_value": 0.0,
            "parent_award_piid": None,
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "ASST_NON_SSF75024CA0004_019",
            "action_date": "2025-07-07",
            "modification_number": "2",
            "action_type_code": "OTHER",
            "federal_action_obligation": -89_000.0,
            "base_and_all_options_value": 0.0,
            "parent_award_piid": None,
            "parent_generated_unique_award_id": None,
        },
        # Case 2: $5M base, no de-ob
        {
            "generated_unique_award_id": "ASST_NON_7200AA24CA00012_072",
            "action_date": "2024-09-27",
            "modification_number": "0000",
            "action_type_code": "A1",
            "federal_action_obligation": 5_000_000.0,
            "base_and_all_options_value": 0.0,
            "parent_award_piid": None,
            "parent_generated_unique_award_id": None,
        },
        # Case 3: $3.34M peak ob, $121M initial ceiling slashed by -$111.06M, plus 1 sibling order under NNG15SC61B
        {
            "generated_unique_award_id": "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000",
            "action_date": "2023-05-11",
            "modification_number": "0",
            "action_type_code": "A",
            "federal_action_obligation": 3_338_200.0,
            "base_and_all_options_value": 121_000_000.0,
            "parent_award_piid": "NNG15SC61B",
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000",
            "action_date": "2025-08-26",
            "modification_number": "P00011",
            "action_type_code": "B",
            "federal_action_obligation": -300_000.0,
            "base_and_all_options_value": -111_061_800.0,
            "parent_award_piid": "NNG15SC61B",
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "CONT_AWD_19AQMM23F9999_1900_NNG15SC61B_8000",
            "action_date": "2024-01-05",
            "modification_number": "0",
            "action_type_code": "A",
            "federal_action_obligation": 1_000_000.0,
            "base_and_all_options_value": 5_000_000.0,
            "parent_award_piid": "NNG15SC61B",
            "parent_generated_unique_award_id": None,
        },
    ]

    with memory_duckdb() as conn:
        conn.register("v_bridge_doge", pa.Table.from_pylist(bridge_rows))
        conn.register("v_idv_family", pa.Table.from_pylist(idv_rows))
        conn.register("v_prime_txns", pa.Table.from_pylist(prime_txns))
        leads = TerminationLedgerMismatchDetector().run(conn).to_pylist()

    by_id = {row["award_identifier"]: row for row in leads}

    # Case 1: $1k post-deob residual ($90k claimed vs -$89k de-ob) is cleanly suppressed by the v1.9.1
    # GAGAS clearly-trivial materiality floor (max($10k, 2% * peak) = $10,000) — zero false lead emitted!
    assert "ASST_NON_SSF75024CA0004_019" not in by_id

    # Case 2: Survives peak_running_obligated_usd as 10x DECIMAL_SHIFT_OVERCLAIM!
    ev2 = json.loads(by_id["ASST_NON_7200AA24CA00012_072"]["evidence_json"])
    assert "DECIMAL_SHIFT_OVERCLAIM" in by_id["ASST_NON_7200AA24CA00012_072"]["status_flag"]
    assert ev2["decimal_shift_power10"] == 10
    assert ev2["peak_running_obligated_usd"] == 5_000_000.0
    assert ev2["fabs_left_truncated_risk"] is False

    # Case 3: Captures sibling IDIQ fan-out (2 sibling orders), ceiling_reduction_explains_claim=True,
    # AND v1.9.1 ratio-independent FPDS_OPTION_CEILING_DESCOPE!
    ev3 = json.loads(by_id["CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000"]["evidence_json"])
    assert "FPDS_OPTION_CEILING_DESCOPE" in by_id["CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000"]["status_flag"]
    assert ev3["fpds_option_ceiling_descope"] is True
    assert ev3["peak_running_ceiling_usd"] == 121_000_000.0
    assert ev3["post_2025_ceiling_reduction_usd"] == -111_061_800.0
    assert ev3["ceiling_reduction_explains_claim"] is True
    assert ev3["receipt_sibling_award_cnt"] == 2


def test_blind_cluster_100_shared_scalar_reconciliation_zero_leakage_and_rehydration(tmp_path: Path) -> None:
    """Verify multi-entity BLIND_CLUSTER_100 divides all co-located entities by ONE shared cluster scalar,
    preserves <= 0.01 cross-tab reconciliation, blocks all raw USD/entity leaks, and rehydrates cleanly."""
    cluster_anchor = Decimal("50000000.00")
    members = [
        {
            "entity_class": "US_501C3",
            "sam_legal_name": "MERIDIAN GLOBAL HEALTH INSTITUTE, INC.",
            "crosswalk_name": "MERIDIAN GLOBAL HEALTH INSTITUTE",
            "ein": "541955545",
            "uei": "GBNLAMSU9CN3",
        },
        {
            "entity_class": "FOR_PROFIT",
            "sam_legal_name": "MERIDIAN REALTY HOLDINGS LLC",
            "crosswalk_name": "MERIDIAN REALTY HOLDINGS LLC",
            "ein": None,
            "uei": "R61SXY8MG7J5",
        },
    ]

    p7b_rows = [
        {"paying_ein": "541955545", "contractor_name": "MERIDIAN REALTY HOLDINGS LLC", "amount_usd": 4_500_000.0},
        {"paying_ein": "541955545", "contractor_name": "EXTERNAL LAW LLP", "amount_usd": 500_000.0},
    ]
    p7b_ham, p7b_foot = hamilton_scale_rows_to_index100(p7b_rows, "amount_usd", cluster_anchor, output_key="amount_index_100")
    assert p7b_foot["footing_diff"] <= 0.01
    assert p7b_ham[0]["amount_index_100"] == 9.0  # $4.5M / $50M * 100 == 9.00!

    binder = {
        "phy_addr_norm": "3508 PROSPECT ST NW|WASHINGTON|DC|20007",
        "tab1_co_located_hq_members": members,
        "tab2_hydrated_990_xml_narratives_and_erisa_5500": {
            "xml_narratives": [
                {
                    "ein": "541955545",
                    "filer_name": "MERIDIAN GLOBAL HEALTH INSTITUTE",
                    "business_relationship_ind": True,
                    "schedule_l_note": "MERIDIAN GLOBAL HEALTH INSTITUTE leased offices from MERIDIAN REALTY HOLDINGS for $4,500,000.",
                }
            ],
            "dol_5500": [
                {
                    "spons_dfe_ein": "541955545",
                    "sponsor_name": "MERIDIAN GLOBAL HEALTH INSTITUTE, INC.",
                    "plan_name": "MERIDIAN GROUP 401K SAVINGS PLAN",
                    "part_i_box_a_type_plan_entity_cd": "2",
                    "sched_h_tot_assets_eoy_usd": 12_500_000.0,
                }
            ],
        },
        "tab3_cross_boundary_flows": {
            "part7b_payments": p7b_ham,
            "schedule_l_txns": [
                {
                    "ein": "541955545",
                    "interested_person": "JANE EXECUTIVE",
                    "description": "Office lease paid to MERIDIAN REALTY HOLDINGS LLC",
                    "amount_usd": 4_500_000.0,
                }
            ],
        },
    }

    art1 = tmp_path / "cluster_binder.json"
    art1.write_text(json.dumps(binder, indent=2), encoding="utf-8")
    art2 = tmp_path / "verify.sql"
    art2.write_text("SELECT '541955545';", encoding="utf-8")

    canon_manifest = compile_suspect_packet(
        detector_id="v19_d10a_blind_cluster_100",
        ledger_slice={"phy_addr_norm": "3508 PROSPECT ST NW|WASHINGTON|DC|20007", "total_usd": 50_000_000.0},
        artifact_specs=[
            (art1, "application/json", "hydrated_d10a_cluster_workpaper_binder"),
            (art2, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=cluster_anchor,
        award_identifier="V19_D10A_CLUSTER:3508 PROSPECT ST NW|WASHINGTON|DC|20007",
        base_dir=tmp_path,
    )
    canon_mp = tmp_path / "canon_manifest.json"
    canon_mp.write_text(canon_manifest.model_dump_json(indent=2), encoding="utf-8")

    prior = StatisticalPrior(
        archetype="D10A_ACTIVE_HYBRID_BRIDGE",
        magnitude_band="BAND_5M_75M",
        scrutiny_index=2.0,
        orthogonal_families_observed=4,
        orthogonal_families_active=2,
        calibrated_surprise_bits=9.5,
        scrutiny_discounted_score=4.2,
        archetype_bh_q_value=0.01375,
        temporal_status="VERIFIED_CONCURRENT",
    )

    blind_mp, tmap_p = blind_cluster_packet(
        canon_mp,
        cluster_anchor_usd=cluster_anchor,
        cluster_members=members,
        statistical_prior=prior,
        plan_5500_names=["MERIDIAN GROUP 401K SAVINGS PLAN"],
        officer_names=["JANE EXECUTIVE"],
        sensitive_literals=["3508 PROSPECT ST NW|WASHINGTON|DC|20007", "3508 PROSPECT ST NW"],
        blind_stage_root=tmp_path / "blind_stage",
        private_maps_root=tmp_path / "private_maps",
    )

    blind_manifest = json.loads(blind_mp.read_text(encoding="utf-8"))
    assert blind_manifest["packet_mode"] == "BLIND_CLUSTER_100"
    assert blind_manifest["constant_dollars"] == "100.00"

    blind_art_txt = (blind_mp.parent / "artifact_01.json").read_text(encoding="utf-8")
    blind_art = json.loads(blind_art_txt)

    # Zero leakage of real names, EINs, UEIs, officer names, plan names, street addresses, or raw USD!
    for forbidden in (
        "MERIDIAN GLOBAL HEALTH",
        "MERIDIAN REALTY",
        "541955545",
        "GBNLAMSU9CN3",
        "R61SXY8MG7J5",
        "JANE EXECUTIVE",
        "3508 PROSPECT",
        "4,500,000",
        "12500000",
    ):
        assert forbidden.lower() not in blind_art_txt.lower()

    # Cross-tab reconciliation under ONE shared cluster scalar: Part VII-B == Schedule L == 9.00!
    p7b_val = blind_art["tab3_cross_boundary_flows"]["part7b_payments"][0]["amount_usd"]
    sl_val = blind_art["tab3_cross_boundary_flows"]["schedule_l_txns"][0]["amount_usd"]
    assert p7b_val == 9.0
    assert sl_val == 9.0
    assert abs(p7b_val - sl_val) <= 0.01
    # Typed cluster tokens present across tabs!
    assert blind_art["tab3_cross_boundary_flows"]["part7b_payments"][0]["contractor_name"] == "ORG_FP_01"
    assert blind_art["tab2_hydrated_990_xml_narratives_and_erisa_5500"]["dol_5500"][0]["plan_name"] == "PLAN_5500_01"
    assert blind_art["tab3_cross_boundary_flows"]["schedule_l_txns"][0]["interested_person"] == "OFFICER_01"

    # Prompt includes multi-entity BLIND_CLUSTER_100 protocol and strips REPO_ROOT from sandbox
    prompt = build_blind_review_prompt(blind_mp, "#ngo-usaid-codex")
    assert "BLIND_CLUSTER_100" in prompt
    assert "ORG_C3_01" in prompt
    assert "MERIDIAN" not in prompt

    raw_spec = ACPLabSpec(
        lab_channel="#ngo-usaid-neon",
        slug="test_neon",
        command=["agy", "acp", "--sandbox", "--add-dir", str(REPO_ROOT)],
        model_candidates=("gemini-4-neon-high",),
    )
    iso = _isolate_spec_for_sandbox(raw_spec, blind_mp.parent)
    assert str(REPO_ROOT) not in " ".join(iso.command)

    # Leakage guard refuses any injected real name
    (blind_mp.parent / "leak.txt").write_text("Leaked MERIDIAN REALTY HOLDINGS", encoding="utf-8")
    with pytest.raises(BlindingLeakageError):
        assert_zero_leakage(blind_mp.parent, ["MERIDIAN REALTY HOLDINGS"])
    (blind_mp.parent / "leak.txt").unlink()

    # Post-lock rehydration recovers exact $4,500,000.00 USD and canonical names!
    b_sha = blind_manifest["artifacts"][0]["sha256"]
    chk = HarmlessAccountingChecklist(
        nicra_ruled_out=True,
        nicra_rationale="Ruled out on cluster Index=100 basis.",
        forward_funding_ruled_out=True,
        forward_funding_rationale="Checked across multi-year panel.",
        commodities_in_kind_ruled_out=True,
        commodities_in_kind_rationale="Lease payments are cash fees.",
        group_exemption_or_fiscal_sponsor_ruled_out=True,
        group_exemption_rationale="For-profit LLC is not a 501(c)(3) fiscal sponsor.",
    )
    blind_verdicts = [
        VerdictJSON(
            packet_id=blind_manifest["packet_id"],
            lab_channel=ch,
            round_number=1,
            verdict_label="DISCREPANCY_CONFIRMED",
            value_unit="INDEX_100",
            recomputed_inflow_usd=Decimal("9.00"),
            recomputed_outflow_usd=Decimal("0.00"),
            recomputed_delta_usd=Decimal("9.00"),
            entity_identity_confidence=0.96,
            citations=[
                DocumentCitation(
                    source_type="XML_XPATH",
                    locator="PART7B_01/ORG_C3_01->ORG_FP_01",
                    artifact_sha256=b_sha,
                    excerpt="ORG_C3_01 paid 9.00 to ORG_FP_01 via OFFICER_01",
                )
            ],
            harmless_checklist=chk,
            summary_note="ORG_C3_01 paid 9.00 index units to co-located ORG_FP_01 under PLAN_5500_01.",
        )
        for ch in ("#ngo-usaid-codex", "#ngo-usaid-neon", "#ngo-usaid-deepseek")
    ]
    decision = route_three_lab_verdicts(blind_verdicts)
    assert decision.status == "PROMOTED_DOSSIER"
    rehydrated = rehydrate_locked_verdicts(blind_verdicts, tmap_p)
    assert rehydrated[0]["rehydrated_usd_math"]["inflow_usd"] == "4500000.00"
    assert "MERIDIAN GLOBAL HEALTH INSTITUTE, INC." in rehydrated[0]["summary_note_unmasked"]
    assert "MERIDIAN REALTY HOLDINGS LLC" in rehydrated[0]["summary_note_unmasked"]
    assert "MERIDIAN GROUP 401K SAVINGS PLAN" in rehydrated[0]["summary_note_unmasked"]


def test_compute_cluster_shared_anchor_reads_nested_twin_shell_keys() -> None:
    """v1.9 Regression: `_compute_cluster_shared_anchor` must read nested build_twin_shell_workpaper_binder() keys."""
    from adjudicate.v19_sweeps import _compute_cluster_shared_anchor

    nested_binder = {
        "total_cluster_usaspending_const_2026_usd": 42_000_000.0,
        "tab1_co_located_hq_members": [
            {"uei": "U1", "ein": "541955545", "entity_class": "US_501C3"},
            {"uei": "U2", "ein": None, "entity_class": "FOR_PROFIT"},
        ],
        "tab2_tax_boundary_award_routing": [
            {"uei": "U1", "fy_span": [2020, 2024], "oblig_const_2026_usd": 30_000_000.0},
            {"uei": "U2", "fy_span": [2021, 2024], "oblig_const_2026_usd": 12_000_000.0},
        ],
        "tab5_nonprofit_990_and_fac_audits": {
            "form990_curves_2016_plus": [
                {"ein": "541955545", "tax_year": 2023, "total_expenses": 40_000_000.0},
                {"ein": "541955545", "tax_year": 2024, "total_expenses": 44_000_000.0},
            ]
        },
    }
    anchor, meta = _compute_cluster_shared_anchor(nested_binder)
    # 501(c)(3) mean annual = $42.0M + FOR_PROFIT $12.0M / 4 yrs ($3.0M) = $45.0M exact!
    assert anchor == Decimal("45000000.0")
    assert meta["c3_mean_annual_990_expense_usd"] == 42_000_000.0
    assert meta["non990_mean_annual_federal_outlay_usd"] == 3_000_000.0


def test_double_blind_dict_key_ein_and_pass2_order_independent_scrub(tmp_path: Path) -> None:
    """v1.9 Regression: raw 9-digit EIN dict keys and later-tab org names must be scrubbed in Pass-2."""
    art = tmp_path / "cluster_nested.json"
    art.write_text(
        json.dumps(
            {
                "tab2_narratives": {
                    "541955545": [
                        {"note": "Affiliate SOLARIS MARINE HOLDINGS provided logistics."}
                    ]
                },
                "tab3_schedule_r": [
                    {"related_org_name": "SOLARIS MARINE HOLDINGS", "related_ein": "998877665"}
                ],
            }
        ),
        encoding="utf-8",
    )
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT 1;\n", encoding="utf-8")
    cm = compile_suspect_packet(
        detector_id="v19_d10a_blind_cluster_100",
        ledger_slice={"c3_eins": ["541955545"]},
        artifact_specs=[(art, "application/json", "binder"), (sql, "text/plain", "reproducible_duckdb_query")],
        constant_dollars=Decimal("10000000.00"),
        award_identifier="TEST_PASS2",
        base_dir=tmp_path,
    )
    cmp = tmp_path / "canon.json"
    cmp.write_text(cm.model_dump_json(), encoding="utf-8")
    bmp, _ = blind_cluster_packet(
        cmp,
        cluster_anchor_usd=Decimal("10000000.00"),
        cluster_members=[{"uei": "U1", "ein": "541955545", "entity_class": "US_501C3", "sam_legal_name": "ALPHA AID"}],
        anchor_label="ANCHOR=100",
        statistical_prior=StatisticalPrior(
            archetype="D10A_ACTIVE_HYBRID_BRIDGE",
            magnitude_band="BAND_5M_75M",
            scrutiny_index=2.0,
            orthogonal_families_observed=4,
            orthogonal_families_active=2,
            calibrated_surprise_bits=8.0,
            scrutiny_discounted_score=4.0,
            archetype_bh_q_value=0.01,
        ),
        blind_stage_root=tmp_path / "bs",
        private_maps_root=tmp_path / "pm",
    )
    btxt = (bmp.parent / "artifact_01.json").read_text(encoding="utf-8")
    assert "541955545" not in btxt
    assert "SOLARIS MARINE HOLDINGS" not in btxt
    assert "998877665" not in btxt


def test_d02_v191_ratio_independent_descope_and_outlayed_funds_overclaim() -> None:
    """v1.9.1 Regression:
    1. Ratio-independent FPDS_OPTION_CEILING_DESCOPE fires even when claimed_savings / ceiling != 10x (e.g. $328.29M on $350M).
    2. OUTLAYED_FUNDS_OVERCLAIM fires when post-2025 de-ob occurred yet claimed_savings exceeds true_pre_deob_ulo_usd.
    """
    bridge_rows = [
        {
            "doge_row_id": "d-descope-non10x",
            "kind": "contract",
            "agency": "State",
            "award_identifier": "19AQMM23F0360",
            "generated_unique_award_id": "CONT_AWD_19AQMM23F0360_1900_NNG15SC61B_8000",
            "award_bucket": "CHILD_ORDER",
            "deleted_date": "2025-08-26",
            "claimed_value": 350_000_000.0,
            "claimed_savings": 328_290_000.0,
            "net_obligated": 10_000_000.0,
            "cumulative_outlays": 5_000_000.0,
            "outlay_status": "FILE_C_KNOWN",
            "period_of_performance_current_end_date": "2028-05-10",
            "join_status": "UNIQUE_MATCH",
        },
        {
            "doge_row_id": "d-bucket-a-outlay-excess",
            "kind": "grant",
            "agency": "USAID",
            "award_identifier": "72052023CA00006",
            "generated_unique_award_id": "ASST_NON_72052023CA00006_072",
            "award_bucket": "STANDALONE",
            "deleted_date": "2025-03-01",
            "claimed_value": 15_800_000.0,
            "claimed_savings": 15_800_000.0,
            "net_obligated": 3_620_000.0,
            "cumulative_outlays": 3_620_000.0,
            "outlay_status": "FILE_C_KNOWN",
            "period_of_performance_current_end_date": "2028-03-01",
            "join_status": "UNIQUE_HEURISTIC_GRANT_MATCH",
        },
    ]
    idv_rows = [
        {
            "idv_unique_award_id": "DUMMY_IDV",
            "children_net_obligated": 0.0,
            "children_known_outlays": 0.0,
            "idv_unexercised_ceiling": 0.0,
        }
    ]
    prime_txns = [
        {
            "generated_unique_award_id": "CONT_AWD_19AQMM23F0360_1900_NNG15SC61B_8000",
            "action_date": "2023-05-11",
            "modification_number": "0",
            "action_type_code": "A",
            "federal_action_obligation": 10_000_000.0,
            "base_and_all_options_value": 350_000_000.0,
            "parent_award_piid": "NNG15SC61B",
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "CONT_AWD_19AQMM23F0360_1900_NNG15SC61B_8000",
            "action_date": "2025-08-26",
            "modification_number": "P00005",
            "action_type_code": "B",
            "federal_action_obligation": 0.0,
            "base_and_all_options_value": -328_290_000.0,
            "parent_award_piid": "NNG15SC61B",
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "ASST_NON_72052023CA00006_072",
            "action_date": "2023-06-01",
            "modification_number": "0",
            "action_type_code": "A1",
            "federal_action_obligation": 7_350_000.0,
            "base_and_all_options_value": 0.0,
            "parent_award_piid": None,
            "parent_generated_unique_award_id": None,
        },
        {
            "generated_unique_award_id": "ASST_NON_72052023CA00006_072",
            "action_date": "2025-06-15",
            "modification_number": "4",
            "action_type_code": "OTHER",
            "federal_action_obligation": -3_730_000.0,
            "base_and_all_options_value": 0.0,
            "parent_award_piid": None,
            "parent_generated_unique_award_id": None,
        },
    ]

    with memory_duckdb() as conn:
        conn.register("v_bridge_doge", pa.Table.from_pylist(bridge_rows))
        conn.register("v_idv_family", pa.Table.from_pylist(idv_rows))
        conn.register("v_prime_txns", pa.Table.from_pylist(prime_txns))
        leads = TerminationLedgerMismatchDetector().run(conn).to_pylist()

    by_id = {row["award_identifier"]: row for row in leads}
    row_c = by_id["CONT_AWD_19AQMM23F0360_1900_NNG15SC61B_8000"]
    ev_c = json.loads(row_c["evidence_json"])
    assert "FPDS_OPTION_CEILING_DESCOPE" in row_c["status_flag"]
    assert "DECIMAL_SHIFT_OVERCLAIM" not in row_c["status_flag"]
    assert ev_c["fpds_option_ceiling_descope"] is True

    row_g = by_id["ASST_NON_72052023CA00006_072"]
    ev_g = json.loads(row_g["evidence_json"])
    assert "OUTLAYED_FUNDS_OVERCLAIM" in row_g["status_flag"]
    assert ev_g["outlayed_funds_overclaim"] is True
    assert ev_g["true_pre_deob_ulo_usd"] == 3_730_000.0


def test_double_blind_populates_rounding_1k_in_index_units_for_small_anchors(tmp_path: Path) -> None:
    """v1.9.1 Regression: anchors < $5M must auto-populate StatisticalPrior.rounding_1k_in_index_units."""
    art = tmp_path / "award.json"
    art.write_text(json.dumps({"award_id": "A1", "claimed_savings_usd": 90_000.0}), encoding="utf-8")
    sql = tmp_path / "q.sql"
    sql.write_text("SELECT 1;\n", encoding="utf-8")
    cm = compile_suspect_packet(
        detector_id="v19_d02_decimal_shift_blind3",
        ledger_slice={"claimed_savings_usd": 90_000.0},
        artifact_specs=[(art, "application/json", "d02_slice"), (sql, "text/plain", "reproducible_duckdb_query")],
        constant_dollars=Decimal("90000.00"),
        award_identifier="TEST_MICRO_ANCHOR",
        base_dir=tmp_path,
    )
    cmp = tmp_path / "canon.json"
    cmp.write_text(cm.model_dump_json(), encoding="utf-8")
    prior = StatisticalPrior(
        archetype="ASST_NON",
        magnitude_band="BAND_1M_5M",
        scrutiny_index=1.0,
        orthogonal_families_observed=2,
        orthogonal_families_active=1,
        calibrated_surprise_bits=8.0,
        scrutiny_discounted_score=3.5,
        archetype_bh_q_value=0.01,
    )
    bmp_small, _ = blind_suspect_packet(
        cmp,
        anchor_usd=Decimal("90000.00"),
        anchor_label="ANCHOR=100",
        statistical_prior=prior,
        blind_stage_root=tmp_path / "bs1",
        private_maps_root=tmp_path / "pm1",
    )
    m_small = json.loads(bmp_small.read_text(encoding="utf-8"))
    assert m_small["statistical_prior"]["rounding_1k_in_index_units"] == pytest.approx(1.1111, abs=1e-4)

    bmp_large, _ = blind_suspect_packet(
        cmp,
        anchor_usd=Decimal("50000000.00"),
        anchor_label="ANCHOR=100",
        statistical_prior=prior,
        blind_stage_root=tmp_path / "bs2",
        private_maps_root=tmp_path / "pm2",
    )
    m_large = json.loads(bmp_large.read_text(encoding="utf-8"))
    assert m_large["statistical_prior"]["rounding_1k_in_index_units"] is None

    bmp_cl, _ = blind_cluster_packet(
        cmp,
        cluster_anchor_usd=Decimal("2000000.00"),
        cluster_members=[{"uei": "U1", "ein": "541955545", "entity_class": "US_501C3", "sam_legal_name": "ALPHA AID"}],
        anchor_label="ANCHOR=100",
        statistical_prior=prior,
        blind_stage_root=tmp_path / "bs3",
        private_maps_root=tmp_path / "pm3",
    )
    m_cl = json.loads(bmp_cl.read_text(encoding="utf-8"))
    assert m_cl["statistical_prior"]["rounding_1k_in_index_units"] == pytest.approx(0.05, abs=1e-4)
