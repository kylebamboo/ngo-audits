"""Milestone 3 per-detector validation gate tests (d01-d05) on fixtures + live 28-year FAC."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb
from detectors import (
    AwardReincarnationDetector,
    CapacityAndNotchBunchingDetector,
    TableCloneAndEntropyDetector,
    TerminationLedgerMismatchDetector,
    VanishingFieldDollarDetector,
)
from detectors.d05_table_clone_and_entropy import is_nontrivial_number

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_d01_vanishing_field_dollar_permutation_gate() -> None:
    """Verify d01 catches high-dependency domestic-retention NGOs and clears 5x enrichment / <0.05 FDR."""
    rng = np.random.default_rng(7)
    rows = []
    # 800 clean peer NGOs across FA dependency [0.40, 0.90] (high Schedule F 55-85%, normal overhead ~14%)
    for i in range(800):
        rev = float(rng.uniform(8_000_000, 40_000_000))
        exp = rev * 0.96
        fa = rev * float(rng.uniform(0.40, 0.90))
        sf = exp * float(rng.uniform(0.55, 0.85))
        ov = exp * float(np.clip(rng.normal(0.14, 0.015), 0.08, 0.20))
        rows.append(
            {
                "canonical_entity_id": f"clean-{i}",
                "ein": f"{100000000 + i}",
                "uei": f"CLEANUEI{i:04d}",
                "entity_class": "US_501C3",
                "tax_year": 2024,
                "ntee_major_group": "Q",
                "is_commodity_or_training": False,
                "total_revenue": rev,
                "total_expenses": exp,
                "fa_inflow_const_2026": fa,
                "sched_f_part1_exp": sf * 0.7,
                "sched_f_part2_grants": sf * 0.3,
                "mgmt_general_expenses": ov * 0.7,
                "other_fees_part_ix_11g": ov * 0.3,
                "sched_l_related_party": 0.0,
            }
        )
    # 12 low-dependency mega-NGOs (<35% FA dependency) -> must NOT be flagged
    for i in range(12):
        rows.append(
            {
                "canonical_entity_id": f"mega-{i}",
                "ein": f"{200000000 + i}",
                "uei": f"MEGAUEI{i:05d}",
                "entity_class": "US_501C3",
                "tax_year": 2024,
                "ntee_major_group": "Q",
                "is_commodity_or_training": False,
                "total_revenue": 200_000_000.0,
                "total_expenses": 190_000_000.0,
                "fa_inflow_const_2026": 15_000_000.0,  # 7.5% dependency
                "sched_f_part1_exp": 10_000_000.0,
                "sched_f_part2_grants": 5_000_000.0,
                "mgmt_general_expenses": 50_000_000.0,
                "other_fees_part_ix_11g": 20_000_000.0,
                "sched_l_related_party": 0.0,
            }
        )
    # 12 planted capture-curve anomalies spread across FA dependency [0.45, 0.85]
    for i in range(12):
        dep = 0.48 + (i % 4) * 0.11
        rows.append(
            {
                "canonical_entity_id": f"capture-{i}",
                "ein": f"{300000000 + i}",
                "uei": f"CAPUEI{i:06d}",
                "entity_class": "US_501C3",
                "tax_year": 2024,
                "ntee_major_group": "Q",
                "is_commodity_or_training": False,
                "total_revenue": 20_000_000.0,
                "total_expenses": 19_500_000.0,
                "fa_inflow_const_2026": 20_000_000.0 * dep,
                "sched_f_part1_exp": 1_500_000.0,
                "sched_f_part2_grants": 500_000.0,
                "mgmt_general_expenses": 6_000_000.0,
                "other_fees_part_ix_11g": 3_000_000.0,
                "sched_l_related_party": 500_000.0 if i % 2 == 0 else 0.0,
            }
        )

    with memory_duckdb() as conn:
        conn.register("v_d01_ngo_panel", pa.Table.from_pylist(rows))
        det = VanishingFieldDollarDetector(n_permutations=200, seed=123)
        leads = det.run(conn)
        rep = det.validate(conn)

    assert leads.num_rows == 12
    assert all(eid.startswith("capture-") for eid in leads.column("canonical_entity_id").to_pylist())
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.05
    assert rep.enrichment_ratio is not None and rep.enrichment_ratio >= 5.0


def test_d02_termination_ledger_mismatch_gao_26_108615_gate() -> None:
    """Verify 100% recall on seeded GAO-26-108615 fixtures and 0 FPs on clean controls."""
    fx = json.loads((FIXTURES_DIR / "gao_26_108615_fixtures.json").read_text(encoding="utf-8"))
    with memory_duckdb() as conn:
        conn.register("v_bridge_doge", pa.Table.from_pylist(fx["bridge_rows"]))
        conn.register("v_idv_family", pa.Table.from_pylist(fx["idv_family_rows"]))
        conn.register("v_prime_txns", pa.Table.from_pylist(fx["prime_txn_rows"]))

        det = TerminationLedgerMismatchDetector()
        rep = det.validate(
            conn,
            expected_positive_ids=set(fx["expected_positive_ids"]),
            clean_control_ids=set(fx["clean_control_ids"]),
        )
        leads = det.run(conn)

    assert rep.passed is True
    assert rep.seeded_recall == 1.0
    assert rep.clean_control_fp == 0
    assert leads.num_rows == 5


def test_d03_award_reincarnation_stratum_null_gate() -> None:
    """Verify d03 detects terminated USAID -> State successor with officer/UEI link above 99th-pct null."""
    term_rows = [
        {
            "generated_unique_award_id": "USAID_TERM_1",
            "recipient_uei": "IMPLUEI00001",
            "recipient_name_norm": "SAHEL HEALTH INITIATIVE",
            "pop_country_code": "KEN",
            "product_or_service_code": "R499",
            "cfda_number": "98.001",
            "net_obligated_const_2026": 18_000_000.0,
            "award_description": "KENYA MATERNAL MALARIA CLINIC SUPPLY CHAIN TECHNICAL ASSISTANCE PHASE TWO",
            "officers_csv": "ALICE CARTER|BOB JONES",
        }
    ]
    new_rows = [
        {
            "generated_unique_award_id": "STATE_NEW_1",
            "awarding_agency_code": "019",
            "recipient_uei": "SPINOFFUEI99",
            "recipient_name_norm": "EAST AFRICA CLINIC PARTNERS",
            "pop_country_code": "KEN",
            "product_or_service_code": "R499",
            "cfda_number": "19.001",
            "net_obligated_const_2026": 19_500_000.0,
            "award_description": "KENYA MATERNAL MALARIA CLINIC SUPPLY CHAIN TECHNICAL ASSISTANCE CONTINUITY",
            "officers_csv": "ALICE CARTER|DAVE LEE",
        }
    ]
    # Add 25 unrelated Kenya R499 awards to establish a real stratum null background.
    topics = [
        "SOLAR MICROGRID RURAL ELECTRIFICATION ENGINEERING DESIGN",
        "JUDICIAL COURT DIGITAL CASE MANAGEMENT TRAINING WORKSHOP",
        "PORT CUSTOMS BORDER SECURITY RADAR MODERNIZATION",
        "AGRICULTURAL DROUGHT IRRIGATION SEED DISTRIBUTION",
        "PRIMARY SCHOOL LITERACY CURRICULUM TEXTBOOK PRINTING",
    ]
    for i in range(25):
        t = topics[i % len(topics)]
        term_rows.append(
            {
                "generated_unique_award_id": f"USAID_BG_{i}",
                "recipient_uei": f"BGUEIT{i:06d}",
                "recipient_name_norm": f"BG TERM ORG {i}",
                "pop_country_code": "KEN",
                "product_or_service_code": "R499",
                "cfda_number": "98.001",
                "net_obligated_const_2026": 2_000_000.0,
                "award_description": f"KENYA {t} PROJECT COHORT {i}",
                "officers_csv": f"PERSON T{i}",
            }
        )
        new_rows.append(
            {
                "generated_unique_award_id": f"STATE_BG_{i}",
                "awarding_agency_code": "019",
                "recipient_uei": f"BGUEIN{i:06d}",
                "recipient_name_norm": f"BG NEW ORG {i}",
                "pop_country_code": "KEN",
                "product_or_service_code": "R499",
                "cfda_number": "19.001",
                "net_obligated_const_2026": 2_000_000.0,
                "award_description": f"KENYA {topics[(i + 2) % len(topics)]} SUPPORT {i}",
                "officers_csv": f"PERSON N{i}",
            }
        )

    with memory_duckdb() as conn:
        conn.register("v_d03_terminated_usaid", pa.Table.from_pylist(term_rows))
        conn.register("v_d03_new_state_dfc", pa.Table.from_pylist(new_rows))
        det = AwardReincarnationDetector(n_permutations=200, seed=7)
        leads = det.run(conn)
        rep = det.validate(conn)

    assert leads.num_rows == 1
    assert leads.column("award_identifier").to_pylist() == ["USAID_TERM_1->STATE_NEW_1"]
    assert rep.passed is True


def test_d04_notch_bunching_and_excess_hours_gate() -> None:
    """Verify d04 detects real $750k cliff bunching, rejects $600k/$850k placebos, and flags >90 hr/wk."""
    rng = np.random.default_rng(99)
    # Smooth uniform expenditures from $500k to $950k PLUS sharp bunching right below $750k.
    smooth = rng.uniform(500_000.0, 950_000.0, size=2000)
    bunched = rng.uniform(715_000.0, 749_500.0, size=180)
    all_vals = np.concatenate([smooth, bunched])
    exp_rows = [{"audit_year": 2022, "total_expended": float(v)} for v in all_vals]

    part7_rows = [
        {"ein": "111111111", "tax_year": 2024, "person_name_norm": "OVERBOOKED EXEC", "avg_hours_per_week": 50.0, "reportable_comp_org": 250_000.0},
        {"ein": "222222222", "tax_year": 2024, "person_name_norm": "OVERBOOKED EXEC", "avg_hours_per_week": 45.0, "reportable_comp_org": 220_000.0},
        {"ein": "333333333", "tax_year": 2024, "person_name_norm": "NORMAL EXEC", "avg_hours_per_week": 40.0, "reportable_comp_org": 180_000.0},
    ]

    with memory_duckdb() as conn:
        conn.register("v_d04_expenditures", pa.Table.from_pylist(exp_rows))
        conn.register("v_d04_part7_officers", pa.Table.from_pylist(part7_rows))
        det = CapacityAndNotchBunchingDetector()
        rep = det.validate(conn)
        leads = det.run(conn)

    assert rep.passed is True
    assert rep.clean_control_fp == 0
    flags = set(leads.column("status_flag").to_pylist())
    assert "REGULATORY_NOTCH_BUNCHING" in flags
    assert "EXCESS_CONCURRENT_WEEKLY_HOURS" in flags


def test_d05_table_clone_and_entropy_excludes_round_numbers_and_catches_clones() -> None:
    """Verify d05 ignores round numbers / $0 and catches >=5 nontrivial cloned cells at <1% FDR."""
    assert is_nontrivial_number(0) is False
    assert is_nontrivial_number(50_000) is False
    assert is_nontrivial_number(75) is False
    assert is_nontrivial_number(418_293) is True

    rng = np.random.default_rng(11)
    filings = []
    # 60 clean filers with unique random nontrivial numbers + shared round numbers ($50k, $100k)
    for i in range(60):
        vals = [0.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0] + [
            float(rng.integers(101_111, 9_999_999)) for _ in range(8)
        ]
        filings.append({"ein": f"{500000000 + i}", "tax_year": 2023, "object_id": f"clean_{i}", "vals": vals})

    # 2 cloned filings across different EINs sharing 6 exact non-round numbers
    cloned_block = [418_293.0, 1_293_847.0, 774_129.0, 2_019_483.0, 883_417.0, 619_204.0, 0.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0, 912_345.0, 345_678.0]
    filings.append({"ein": "900000001", "tax_year": 2023, "object_id": "clone_a", "vals": cloned_block})
    filings.append({"ein": "900000002", "tax_year": 2024, "object_id": "clone_b", "vals": cloned_block})

    with memory_duckdb() as conn:
        conn.register("v_d05_numeric_filings", pa.Table.from_pylist(filings))
        det = TableCloneAndEntropyDetector(n_permutations=200, seed=11)
        leads = det.run(conn)
        rep = det.validate(conn)

    assert leads.num_rows == 1
    assert leads.column("status_flag").to_pylist() == ["CROSS_EIN_TABLE_CLONE"]
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.01

    # Code-as-Memory regression: disclosed Schedule R / group-exemption pair must be excluded.
    with memory_duckdb() as conn:
        conn.register("v_d05_numeric_filings", pa.Table.from_pylist(filings))
        conn.register(
            "v_d05_related_ein_pairs",
            pa.Table.from_pylist([{"ein_a": "900000001", "ein_b": "900000002"}]),
        )
        leads_excl = det.run(conn)
    assert leads_excl.num_rows == 0


def test_d03_code_as_memory_rejects_csv_shifted_fragments_and_redacted_ueis() -> None:
    """Code-as-Memory regression from 3-lab blind review: reject blank country, shifted desc, and action-code officers."""
    bad_term = [
        {
            "generated_unique_award_id": "ASST_NON_BAD1_072",
            "recipient_uei": "R83NBN53FNK5",
            "recipient_name_norm": "R83NBN53FNK5",
            "pop_country_code": "",
            "product_or_service_code": "",
            "cfda_number": "98.001",
            "net_obligated_const_2026": 10_000_000.0,
            "award_description": ' OR INDIRECT FINANCIAL ASSISTANCE"',
            "officers_csv": 'CORRECT AN EXISTING RECORD|"Other Action|2',
        }
    ]
    bad_new = [
        {
            "generated_unique_award_id": "ASST_NON_BAD2_019",
            "awarding_agency_code": "019",
            "recipient_uei": "LN9PU5M2YZN5",
            "recipient_name_norm": "LN9PU5M2YZN5",
            "pop_country_code": "",
            "product_or_service_code": "",
            "cfda_number": "19.001",
            "net_obligated_const_2026": 35_000_000.0,
            "award_description": ' OR INDIRECT FINANCIAL ASSISTANCE"',
            "officers_csv": '"Other Action|2',
        }
    ]
    with memory_duckdb() as conn:
        conn.register("v_d03_terminated_usaid", pa.Table.from_pylist(bad_term))
        conn.register("v_d03_new_state_dfc", pa.Table.from_pylist(bad_new))
        det = AwardReincarnationDetector(n_permutations=50, seed=7)
        leads = det.run(conn)
    assert leads.num_rows == 0


def test_d04_live_smoke_on_full_fac_and_2024_part7() -> None:
    """Smoke-test d04 against the full live 1998-2026 FAC archive & 2024 Part VII if present."""
    fac_path = PARQUET_DIR / "fac" / "fac_single_audits.parquet"
    p7_path = PARQUET_DIR / "irs990" / "year=2024" / "irs990_schedules_part7.parquet"
    if not (fac_path.exists() and p7_path.exists()):
        return

    with memory_duckdb() as conn:
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d04_expenditures AS
            SELECT
                report_id,
                audit_year,
                SUM(COALESCE(award_amount, 0.0)) AS total_expended
            FROM read_parquet('{fac_path}')
            WHERE audit_year BETWEEN 2004 AND 2024
            GROUP BY report_id, audit_year
            """
        )
        conn.execute(
            f"""
            CREATE TEMP VIEW v_d04_part7_officers AS
            SELECT ein, tax_year, person_name_norm, avg_hours_per_week, reportable_comp_org
            FROM read_parquet('{p7_path}')
            """
        )
        det = CapacityAndNotchBunchingDetector()
        leads = det.run(conn)
        assert leads.schema.names[0] == "detector_id"


def test_code_as_memory_round2_pr_regressions() -> None:
    """Round-2 sweep50 Code-as-Memory regressions: d05 OID/_public dedup, d04 O'Brien particle lock, d03 transfer filter."""
    # 1. d05 must canonicalize OID-* vs *_public so the same filing never produces duplicate clone pairs.
    cloned_block = [418_293.0, 1_293_847.0, 774_129.0, 2_019_483.0, 883_417.0, 619_204.0]
    filings = [
        {"ein": "900000001", "tax_year": 2023, "object_id": "202432289349303613_public", "vals": cloned_block},
        {"ein": "900000001", "tax_year": 2023, "object_id": "OID-202432289349303613", "vals": cloned_block},
        {"ein": "900000001", "tax_year": 2024, "object_id": "202522279349303737_public", "vals": cloned_block},
        {"ein": "900000001", "tax_year": 2024, "object_id": "OID-202522279349303737", "vals": cloned_block},
    ]
    with memory_duckdb() as conn:
        conn.register("v_d05_numeric_filings", pa.Table.from_pylist(filings))
        leads = TableCloneAndEntropyDetector(n_permutations=20, seed=7).run(conn)
    assert leads.num_rows == 1
    assert leads.column("award_identifier").to_pylist() == ["202432289349303613<->202522279349303737"]

    # 2. d04 must NOT treat surname particle "O" in "KELLY O BRIEN" as a middle initial across disjoint ZIP3s.
    p7 = [
        {"ein": "111111111", "tax_year": 2023, "person_name_norm": "KELLY O BRIEN", "avg_hours_per_week": 50.0, "reportable_comp_org": 200_000.0, "zip5": "10001", "state": "NY"},
        {"ein": "222222222", "tax_year": 2023, "person_name_norm": "KELLY O BRIEN", "avg_hours_per_week": 45.0, "reportable_comp_org": 180_000.0, "zip5": "60601", "state": "IL"},
    ]
    with memory_duckdb() as conn:
        conn.register("v_d04_part7_officers", pa.Table.from_pylist(p7))
        leads_d04 = CapacityAndNotchBunchingDetector().run(conn)
    assert leads_d04.num_rows == 0

    # 3. d03 must exclude explicit statutory interagency balance re-obligations to the exact same UEI.
    term = [
        {
            "generated_unique_award_id": "ASST_NON_720BHA23GR00248_072",
            "recipient_uei": "RC7USPUUVJK3",
            "recipient_name_norm": "SUDAN AID PARTNER",
            "pop_country_code": "SDN",
            "product_or_service_code": "",
            "cfda_number": "98.001",
            "net_obligated_const_2026": 33_400_000.0,
            "award_description": "EMERGENCY HUMANITARIAN HEALTH AND WASH ASSISTANCE IN SUDAN",
            "officers_csv": "",
        }
    ]
    new = [
        {
            "generated_unique_award_id": "ASST_NON_SFEXFA26GR0182_019",
            "awarding_agency_code": "019",
            "recipient_uei": "RC7USPUUVJK3",
            "recipient_name_norm": "SUDAN AID PARTNER",
            "pop_country_code": "SDN",
            "product_or_service_code": "",
            "cfda_number": "19.001",
            "net_obligated_const_2026": 15_137_565.0,
            "award_description": "RE-OBLIGATION OF REMAINING BALANCE EMERGENCY HUMANITARIAN HEALTH AND WASH ASSISTANCE IN SUDAN",
            "officers_csv": "",
        }
    ]
    with memory_duckdb() as conn:
        conn.register("v_d03_terminated_usaid", pa.Table.from_pylist(term))
        conn.register("v_d03_new_state_dfc", pa.Table.from_pylist(new))
        leads_d03 = AwardReincarnationDetector(n_permutations=20, seed=7).run(conn)
    assert leads_d03.num_rows == 0


def test_d01_v3_drops_asu_2016_14_reclassifications_and_flags_true_capture_drift() -> None:
    """d01_v3 regression: reject pure ASU 2016-14 step-changes (FHI 360 / JSI / Counterpart / Pop Council profiles) and flag true capture."""
    rows: list[dict[str, object]] = []
    # 20 baseline Q peers with a normal +6pp ASU 2016-14 step-change in 2019 (flat within regimes).
    for idx in range(20):
        ein = f"100000{idx:03d}"
        for yr in range(2009, 2025):
            asu = 1 if yr >= 2019 else 0
            ov = 0.14 + (0.06 * asu) + ((idx % 3) - 1) * 0.005
            rows.append(
                {
                    "canonical_entity_id": f"peer-{idx}",
                    "ein": ein,
                    "uei": f"PEERUEI{idx:04d}",
                    "ntee_major_group": "Q",
                    "tax_year": yr,
                    "asu_2016_14_active": asu,
                    "career_fa_const_2026": 50_000_000.0,
                    "sched_i_cash": 0.0,
                    "adj_overhead_ratio": ov,
                    "line_11g_ratio": 0.05,
                    "sched_f_ratio": 0.75,
                }
            )
    # 4 confirmed ASU 2016-14 benign controls (FHI 360 / JSI / Counterpart / Population Council profiles):
    # - 237413005 (FHI 360): tracks cohort median step (+6pp), zero excess jump
    # - 042679824 (JSI): big one-time ASU step (+17pp), then declines post-adoption (-4pp)
    # - 136183605 (Counterpart): big one-time ASU step (+15pp), then declines post-adoption (-8pp)
    # - 131687001 (Population Council): small cohort excess (+2pp), rising Schedule F
    for yr in range(2009, 2025):
        asu = 1 if yr >= 2019 else 0
        post_idx = max(0, yr - 2019)
        rows.append({"canonical_entity_id": "fp-fhi", "ein": "237413005", "uei": "FHIUEI", "ntee_major_group": "Q", "tax_year": yr, "asu_2016_14_active": asu, "career_fa_const_2026": 9_800_000_000.0, "sched_i_cash": 0.0, "adj_overhead_ratio": 0.21 + 0.06 * asu, "line_11g_ratio": 0.06, "sched_f_ratio": 0.90})
        rows.append({"canonical_entity_id": "fp-jsi", "ein": "042679824", "uei": "JSIUEI", "ntee_major_group": "Q", "tax_year": yr, "asu_2016_14_active": asu, "career_fa_const_2026": 2_900_000_000.0, "sched_i_cash": 0.0, "adj_overhead_ratio": 0.09 + (0.18 - 0.008 * post_idx) * asu, "line_11g_ratio": 0.04, "sched_f_ratio": 0.45})
        rows.append({"canonical_entity_id": "fp-cnt", "ein": "136183605", "uei": "CNTUEI", "ntee_major_group": "Q", "tax_year": yr, "asu_2016_14_active": asu, "career_fa_const_2026": 636_000_000.0, "sched_i_cash": 0.0, "adj_overhead_ratio": 0.11 + (0.18 - 0.015 * post_idx) * asu, "line_11g_ratio": 0.03, "sched_f_ratio": 0.55})
        rows.append({"canonical_entity_id": "fp-pop", "ein": "131687001", "uei": "POPUEI", "ntee_major_group": "Q", "tax_year": yr, "asu_2016_14_active": asu, "career_fa_const_2026": 556_000_000.0, "sched_i_cash": 0.0, "adj_overhead_ratio": 0.25 + 0.075 * asu, "line_11g_ratio": 0.06, "sched_f_ratio": 0.50 + 0.15 * asu})
    # 2 genuine capture-curve positives (PHI / Pact style: continuous climb + post-ASU growth + Line 11g surge)
    for pos_idx, ein in enumerate(("941646278", "132702768")):
        for yr in range(2009, 2025):
            asu = 1 if yr >= 2019 else 0
            t = yr - 2009
            rows.append(
                {
                    "canonical_entity_id": f"pos-{pos_idx}",
                    "ein": ein,
                    "uei": f"POSUEI{pos_idx}",
                    "ntee_major_group": "Q",
                    "tax_year": yr,
                    "asu_2016_14_active": asu,
                    "career_fa_const_2026": 1_500_000_000.0,
                    "sched_i_cash": 0.0,
                    "adj_overhead_ratio": 0.15 + 0.022 * t,
                    "line_11g_ratio": 0.05 + 0.012 * t,
                    "sched_f_ratio": 0.70 - 0.008 * t,
                }
            )

    with memory_duckdb() as conn:
        conn.register("v_d01_longitudinal_panel", pa.Table.from_pylist(rows))
        det = VanishingFieldDollarDetector(n_permutations=100, seed=42)
        leads = det.run(conn)
        rep = det.validate(conn)

    flagged_eins = set(leads.column("ein").to_pylist())
    assert flagged_eins == {"941646278", "132702768"}
    assert not (flagged_eins & {"237413005", "042679824", "136183605", "131687001"})
    assert rep.passed is True
    assert rep.empirical_fdr is not None and rep.empirical_fdr < 0.05


def test_d01_v4_two_arm_decoupling_preserves_cws_overhead_and_suppresses_domestic_sched_f() -> None:
    """d01_v4 regression: Arm B (Schedule F floor) is suppressed when domestic CFDA/POP dominates, while Arm A stays live on real post-ASU M&G+11g surges."""
    rows: list[dict[str, object]] = []
    # 12 baseline Q peers with standard +5pp ASU step
    for idx in range(12):
        ein = f"700000{idx:03d}"
        for yr in range(2009, 2025):
            asu = 1 if yr >= 2019 else 0
            rows.append(
                {
                    "canonical_entity_id": f"v4-peer-{idx}",
                    "ein": ein,
                    "uei": f"V4PEER{idx:04d}",
                    "ntee_major_group": "Q",
                    "tax_year": yr,
                    "asu_2016_14_active": asu,
                    "career_fa_const_2026": 50_000_000.0,
                    "sched_i_cash": 0.0,
                    "adj_overhead_ratio": 0.14 + 0.05 * asu,
                    "line_11g_ratio": 0.04,
                    "sched_f_ratio": 0.70,
                    "overseas_award_share": 0.90,
                    "tier1_domestic_cfda_share": 0.0,
                }
            )

    # Case 1 (Domestic-heavy fellowship NGO like PHI/ACE: overseas_award_share=0.25, flat post-ASU drift, low Schedule F):
    # Arm A must NOT fire (flat post-ASU drift), AND Arm B must NOT fire (overseas_award_share < 0.50).
    for yr in range(2009, 2025):
        asu = 1 if yr >= 2019 else 0
        t = yr - 2009
        rows.append(
            {
                "canonical_entity_id": "v4-domestic-fellowship",
                "ein": "941646278",
                "uei": "PHIDOMUEI",
                "ntee_major_group": "Q",
                "tax_year": yr,
                "asu_2016_14_active": asu,
                "career_fa_const_2026": 633_000_000.0,
                "sched_i_cash": 0.0,
                "adj_overhead_ratio": 0.14 + 0.012 * min(t, 10) + 0.01 * asu,
                "line_11g_ratio": 0.06,
                "sched_f_ratio": 0.08,
                "overseas_award_share": 0.248,
                "tier1_domestic_cfda_share": 0.0,
            }
        )

    # Case 2 (CWS-like 19.510 refugee resettlement NGO: tier1_domestic_cfda_share=0.55 -> overseas_award_share=0.45,
    # rising Schedule F, BUT steep post-ASU M&G + Line 11g surge):
    # Arm A (CORE_OVERHEAD_11G_DRIFT) MUST fire, Arm B (CROSS_BORDER_SCHED_F_DEFICIT) MUST NOT fire!
    for yr in range(2009, 2025):
        asu = 1 if yr >= 2019 else 0
        t = yr - 2009
        post_t = max(0, yr - 2019)
        rows.append(
            {
                "canonical_entity_id": "v4-cws-19510",
                "ein": "134080201",
                "uei": "CWSUEI19510",
                "ntee_major_group": "Q",
                "tax_year": yr,
                "asu_2016_14_active": asu,
                "career_fa_const_2026": 1_190_000_000.0,
                "sched_i_cash": 0.0,
                "adj_overhead_ratio": 0.12 + 0.010 * t + 0.025 * post_t,
                "line_11g_ratio": 0.03 + 0.015 * post_t,
                "sched_f_ratio": 0.25 + 0.02 * post_t,
                "overseas_award_share": 0.45,
                "tier1_domestic_cfda_share": 0.55,
            }
        )

    # Case 3 (Pure cross-border NGO with 95% overseas share, rising M&G and collapsing Schedule F below floor):
    # BOTH Arm A and Arm B must fire!
    for yr in range(2009, 2025):
        asu = 1 if yr >= 2019 else 0
        t = yr - 2009
        rows.append(
            {
                "canonical_entity_id": "v4-both-arms",
                "ein": "132702768",
                "uei": "PACTUEI95",
                "ntee_major_group": "Q",
                "tax_year": yr,
                "asu_2016_14_active": asu,
                "career_fa_const_2026": 1_500_000_000.0,
                "sched_i_cash": 0.0,
                "adj_overhead_ratio": 0.15 + 0.022 * t,
                "line_11g_ratio": 0.05 + 0.012 * t,
                "sched_f_ratio": 0.55 - 0.025 * t,
                "overseas_award_share": 0.95,
                "tier1_domestic_cfda_share": 0.0,
            }
        )

    with memory_duckdb() as conn:
        conn.register("v_d01_longitudinal_panel", pa.Table.from_pylist(rows))
        det = VanishingFieldDollarDetector(n_permutations=50, seed=42)
        leads = det.run(conn)

    flags_by_ein = dict(zip(leads.column("ein").to_pylist(), leads.column("status_flag").to_pylist(), strict=True))
    assert "941646278" not in flags_by_ein
    assert flags_by_ein["134080201"] == "CORE_OVERHEAD_11G_DRIFT"
    assert flags_by_ein["132702768"] == "CORE_OVERHEAD_11G_DRIFT|CROSS_BORDER_SCHED_F_DEFICIT"
