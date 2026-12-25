"""Regression & fixture tests for v1.6: d10 co-located hybrids, ZIP5 disambiguation, FL retry, 44 Farnsworth binder."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adjudicate.twin_shell_engagement import (
    FARNSWORTH_ADDR,
    FARNSWORTH_DOL_EINS,
    build_twin_shell_workpaper_binder,
)
from common.parquet_io import memory_duckdb
from detectors.d10_co_located_hybrids import CoLocatedHybridsAndVendorDetector
from ingest.sam_public_v2 import ingest_sam_public_v2_and_ein_bridge
from ingest.state_registries import (
    FL_CORDATA_CANDIDATE_PATHS,
    FL_EXPECTED_SHARDS,
    build_fl_daily_delta_path,
)


def test_zip5_disambiguation_and_commercial_ra_tagging(tmp_path: Path) -> None:
    """Verify ZIP5 resolves multi-state EIN homonyms & commercial RAs are tagged COMMERCIAL_RA_OR_COWORKING."""
    norm_dir = tmp_path / "normalized"
    norm_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "canonical_entity_id": "CE-RA1",
                    "ein": None,
                    "duns": None,
                    "uei": "UEIRA0000001",
                    "canonical_name_norm": "SHELL ALPHA",
                    "entity_class": "FOR_PROFIT",
                    "source_evidence_json": "{}",
                },
                {
                    "canonical_entity_id": "CE-RA2",
                    "ein": None,
                    "duns": None,
                    "uei": "UEIRA0000002",
                    "canonical_name_norm": "SHELL BETA",
                    "entity_class": "FOR_PROFIT",
                    "source_evidence_json": "{}",
                },
            ]
        ),
        norm_dir / "entity_crosswalk.parquet",
    )

    # Two homonym orgs in BMF in different ZIP5s
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"ein": "111111111", "org_name": "SUMMIT HEALTH PARTNERS", "state": "PA", "zip5": "19103"},
                {"ein": "222222222", "org_name": "SUMMIT HEALTH PARTNERS", "state": "TX", "zip5": "75201"},
            ]
        ),
        tmp_path / "irs_eo_bmf.parquet",
    )

    p7b_dir = tmp_path / "irs990" / "year=2024"
    p7b_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "ein": "999999999",
                    "contractor_name": "SUMMIT HEALTH PARTNERS LLC",
                    "contractor_state": "PA",
                    "contractor_zip5": "19103",
                    "compensation_amt": 250000.0,
                }
            ]
        ),
        p7b_dir / "irs990_schedules_part7b.parquet",
    )

    sam_src = tmp_path / "sam.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "1",
                    "uei": "UEIRA0000001",
                    "cage": "1AAA1",
                    "purpose": "Z2",
                    "registration_date": None,
                    "expiration_date": None,
                    "last_update_date": None,
                    "activation_date": None,
                    "legal_name": "SHELL ALPHA LLC",
                    "dba_name": None,
                    "phy_line1": "251 LITTLE FALLS DR",
                    "phy_line2": None,
                    "phy_city": "WILMINGTON",
                    "phy_state": "DE",
                    "phy_zip": "19808",
                    "phy_country": "USA",
                    "mail_line1": None,
                    "mail_city": None,
                    "mail_state": None,
                    "mail_zip": None,
                    "mail_country": None,
                    "entity_url": None,
                    "business_types": "2X",
                    "primary_naics": "541611",
                },
                {
                    "id": "2",
                    "uei": "UEIRA0000002",
                    "cage": "2BBB2",
                    "purpose": "Z2",
                    "registration_date": None,
                    "expiration_date": None,
                    "last_update_date": None,
                    "activation_date": None,
                    "legal_name": "SHELL BETA INC",
                    "dba_name": None,
                    "phy_line1": "251 LITTLE FALLS DR",
                    "phy_line2": None,
                    "phy_city": "WILMINGTON",
                    "phy_state": "DE",
                    "phy_zip": "19808",
                    "phy_country": "USA",
                    "mail_line1": None,
                    "mail_city": None,
                    "mail_state": None,
                    "mail_zip": None,
                    "mail_country": None,
                    "entity_url": None,
                    "business_types": "2X",
                    "primary_naics": "541611",
                },
            ]
        ),
        sam_src,
    )

    ein_src = tmp_path / "ein.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"name": "SUMMIT HEALTH PARTNERS LLC", "colocator": "NULL", "loose_colocator": "NULL", "ein": "111111111", "count": 5},
                {"name": "SUMMIT HEALTH PARTNERS LLC", "colocator": "NULL", "loose_colocator": "NULL", "ein": "222222222", "count": 4},
            ]
        ),
        ein_src,
    )

    ingest_sam_public_v2_and_ein_bridge(parquet_root=tmp_path, sam_source=str(sam_src), ein_source=str(ein_src))

    with memory_duckdb() as conn:
        ctype = conn.execute(
            f"SELECT cluster_address_type FROM read_parquet('{tmp_path}/sam_public_v2/sam_shared_address_clusters.parquet')"
        ).fetchone()[0]
        assert ctype == "COMMERCIAL_RA_OR_COWORKING"

        row = conn.execute(
            f"SELECT match_status, matched_ein FROM read_parquet('{tmp_path}/sam_public_v2/authoritative_ein_matches.parquet') WHERE target_source = 'PART7B_CONTRACTOR'"
        ).fetchone()
        assert row == ("ZIP5_DISAMBIGUATED_EIN", "111111111")


def test_d10c_catches_captive_new_llc_and_undisclosed_officer_while_filtering_benign(tmp_path: Path) -> None:
    """Seeded d10c test: catches undisclosed officer + rapid captive LLC, rejects university trustee & foreign qual."""
    st_dir = tmp_path / "state_registries"
    st_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                # Positive 1: Captive domestic PA LLC formed 90 days before payout with officer overlap
                {
                    "state": "PA",
                    "entity_id": "PA-SHELL-1",
                    "entity_name": "SHADOW CONSULTING GROUP LLC",
                    "entity_name_norm": "SHADOW CONSULTING GROUP",
                    "status": "ACTIVE",
                    "is_active": True,
                    "entity_type": "Domestic Limited Liability Company",
                    "formed_date": "2024-09-01",
                    "jurisdiction": "PA",
                },
                # Benign 1: 501(c)(3) university board interlock (must be filtered out)
                {
                    "state": "PA",
                    "entity_id": "PA-UNIV-1",
                    "entity_name": "STATE MEDICAL UNIVERSITY",
                    "entity_name_norm": "STATE MEDICAL UNIVERSITY",
                    "status": "ACTIVE",
                    "is_active": True,
                    "entity_type": "Domestic Nonprofit Corporation",
                    "formed_date": "1901-01-01",
                    "jurisdiction": "PA",
                },
                # Benign 2: Foreign qualification of national vendor (must be filtered out)
                {
                    "state": "NY",
                    "entity_id": "NY-FOR-1",
                    "entity_name": "MEGA CLOUD SERVICES INC",
                    "entity_name_norm": "MEGA CLOUD SERVICES",
                    "status": "ACTIVE",
                    "is_active": True,
                    "entity_type": "FOREIGN BUSINESS CORPORATION",
                    "formed_date": "2024-10-01",
                    "jurisdiction": "DELAWARE",
                },
            ]
        ),
        st_dir / "state_entities.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "state": "PA",
                    "entity_id": "PA-SHELL-1",
                    "entity_name": "SHADOW CONSULTING GROUP LLC",
                    "entity_name_norm": "SHADOW CONSULTING GROUP",
                    "role": "Member",
                    "person_or_agent_name": "ALEX MERCER",
                    "person_or_agent_name_norm": "ALEX MERCER",
                },
                {
                    "state": "PA",
                    "entity_id": "PA-UNIV-1",
                    "entity_name": "STATE MEDICAL UNIVERSITY",
                    "entity_name_norm": "STATE MEDICAL UNIVERSITY",
                    "role": "Governor",
                    "person_or_agent_name": "JORDAN TRUSTEE",
                    "person_or_agent_name_norm": "JORDAN TRUSTEE",
                },
            ]
        ),
        st_dir / "state_entity_officers.parquet",
    )

    pq.write_table(
        pa.Table.from_pylist([{"ein": "555555555", "org_name": "STATE MEDICAL UNIVERSITY"}]),
        tmp_path / "irs_eo_bmf.parquet",
    )

    y24 = tmp_path / "irs990" / "year=2024"
    y24.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "ein": "123456789",
                    "tax_year": 2024,
                    "tax_period_end": "2024-12-31",
                    "contractor_name": "SHADOW CONSULTING GROUP LLC",
                    "contractor_state": "PA",
                    "compensation_amt": 275000.0,
                },
                {
                    "ein": "123456789",
                    "tax_year": 2024,
                    "tax_period_end": "2024-12-31",
                    "contractor_name": "STATE MEDICAL UNIVERSITY",
                    "contractor_state": "PA",
                    "compensation_amt": 500000.0,
                },
                {
                    "ein": "123456789",
                    "tax_year": 2024,
                    "tax_period_end": "2024-12-31",
                    "contractor_name": "MEGA CLOUD SERVICES INC",
                    "contractor_state": "NY",
                    "compensation_amt": 400000.0,
                },
            ]
        ),
        y24 / "irs990_schedules_part7b.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"ein": "123456789", "person_name": "ALEX MERCER", "title": "CHIEF OPERATING OFFICER"},
                {"ein": "123456789", "person_name": "JORDAN TRUSTEE", "title": "TRUSTEE"},
            ]
        ),
        y24 / "irs990_schedules_part7.parquet",
    )

    det = CoLocatedHybridsAndVendorDetector(parquet_root=tmp_path)
    with memory_duckdb() as conn:
        rows = det.run(conn).to_pylist()
    flags = {r["status_flag"] for r in rows}
    assert "D10C_UNDISCLOSED_FORPROFIT_VENDOR_OFFICER" in flags
    assert "D10C_NEW_FORPROFIT_LLC_RAPID_100K_PAYOUT" in flags
    assert len(rows) == 2  # Both benign controls excluded!


def test_fl_retry_helpers_and_farnsworth_binder_live() -> None:
    """Verify FL lowercase/shard retry helpers and live 44 Farnsworth St consolidated binder."""
    assert any("doc/quarterly/cor/cordata.zip" in p for p in FL_CORDATA_CANDIDATE_PATHS)
    assert len(FL_EXPECTED_SHARDS) == 10
    assert build_fl_daily_delta_path("2026-12-26") == "doc/cor/20261226c.txt"
    with pytest.raises(ValueError):
        build_fl_daily_delta_path("bad")

    binder = build_twin_shell_workpaper_binder(FARNSWORTH_ADDR, extra_dol_eins=FARNSWORTH_DOL_EINS)
    assert len(binder["tab1_co_located_hq_members"]) == 3
    assert binder["total_cluster_usaspending_nominal_usd"] > 5_000_000_000.0
    assert len(binder["tab3_cross_boundary_flows"]["same_roof_fsrs_subawards"]) >= 1
    assert len(binder["tab4_shared_executives_and_erisa"]["dol_form5500_erisa_history"]) >= 1
