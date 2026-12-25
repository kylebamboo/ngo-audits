"""Unit tests for Direction 2 Step 0 Entity Capability Profiler & Domestic RUNBOOK.md Lift-and-Shift."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from common.parquet_io import write_arrow_sorted_zstd_parquet
from runbook.profiler import profile_entity


def test_step0_profiler_mounts_domestic_vs_cross_border_packs(tmp_path: Path) -> None:
    """Verify domestic HUD/HHS housing NGO unmounts cross_border_aid, while USAID NGO mounts it and church affiliate detects group exemption."""
    (tmp_path / "fac").mkdir(parents=True)
    (tmp_path / "irs990" / "year=2024").mkdir(parents=True)
    dom_dir = tmp_path / "domestic_cohort"

    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"ein": "111111111", "org_name": "METRO HOUSING CORP", "state": "CA", "zip5": "94105", "subsection_code": "03", "ntee_code": "L410", "ntee_major_group": "L", "group_exemption_num": ""},
                {"ein": "222222222", "org_name": "GLOBAL RELIEF INC", "state": "DC", "zip5": "20036", "subsection_code": "03", "ntee_code": "Q33", "ntee_major_group": "Q", "group_exemption_num": ""},
                {"ein": "333333333", "org_name": "DIOCESAN CHARITIES", "state": "MD", "zip5": "21201", "subsection_code": "03", "ntee_code": "X20", "ntee_major_group": "X", "group_exemption_num": "0928"},
            ]
        ),
        dest_path=tmp_path / "irs_eo_bmf.parquet",
        order_by="ein",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"ein": "111111111", "tax_year": 2024, "tier2_matched": False, "sched_f_part1_exp": 0.0, "sched_f_part2_grants": 0.0, "total_expenses_part_ix": 45_000_000.0, "govt_grants_part_viii_1e": 38_000_000.0, "has_schedule_r_xml": True},
                {"ein": "222222222", "tax_year": 2024, "tier2_matched": True, "sched_f_part1_exp": 80_000_000.0, "sched_f_part2_grants": 40_000_000.0, "total_expenses_part_ix": 110_000_000.0, "govt_grants_part_viii_1e": 95_000_000.0, "has_schedule_r_xml": False},
            ]
        ),
        dest_path=tmp_path / "irs990" / "year=2024" / "irs990_core.parquet",
        order_by="ein",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {"auditee_ein": "111111111", "audit_year": 2024, "cfda_number": "14.267", "award_amount": 32_000_000.0, "findings_count_raw": "2"},
                {"auditee_ein": "222222222", "audit_year": 2024, "cfda_number": "98.001", "award_amount": 90_000_000.0, "findings_count_raw": "0"},
                {"auditee_ein": "333333333", "audit_year": 2024, "cfda_number": "98.001", "award_amount": 120_000_000.0, "findings_count_raw": "0"},
            ]
        ),
        dest_path=tmp_path / "fac" / "fac_single_audits.parquet",
        order_by="auditee_ein",
    )

    p_dom = profile_entity("111111111", parquet_root=tmp_path, domestic_dir=dom_dir)
    assert p_dom["tax_archetype"] == "501C3_CHARITY"
    assert "packs/federal_2cfr200.yaml" in p_dom["mounted_domain_packs"]
    assert "packs/cross_border_aid.yaml" in p_dom["unmounted_domain_packs"]
    assert p_dom["needs_schedule_hydration"] is True
    assert p_dom["fac_sefa_summary"]["by_cfda_prefix"]["14"]["findings_count"] == 2

    p_aid = profile_entity("222222222", parquet_root=tmp_path, domestic_dir=dom_dir)
    assert "packs/cross_border_aid.yaml" in p_aid["mounted_domain_packs"]
    assert p_aid["needs_schedule_hydration"] is False

    p_church = profile_entity("333333333", parquet_root=tmp_path, domestic_dir=dom_dir)
    assert p_church["tax_archetype"] == "CHURCH_OR_GROUP_EXEMPT"
    assert p_church["needs_schedule_hydration"] is False
