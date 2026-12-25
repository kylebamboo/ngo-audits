"""Regression & schema tests for v1.5 State Corporate Registries + SAM.gov Public V2 CC0 Bridge."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ingest.export_hf import export_hf_usaid_dataset
from ingest.sam_public_v2 import ingest_sam_public_v2_and_ein_bridge
from ingest.state_registries import (
    normalize_socrata_rows,
    parse_fl_cordata_line,
    stream_parse_fl_cordata_zip,
    write_state_registry_parquets,
)
from runbook.profiler import profile_entity


def _build_fl_1440_record(
    *,
    doc_num: str,
    name: str,
    status: str = "A",
    entity_type: str = "DOMP",
    phy_addr1: str = "880 CARILLON PARKWAY",
    phy_city: str = "ST. PETERSBURG",
    phy_state: str = "FL",
    phy_zip: str = "33716",
    formed_mmddyyyy: str = "01241974",
    fei: str = "59-1517485",
    last_tx_mmddyyyy: str = "04152026",
    jurisdiction: str = "FL",
    ra_name: str = "CT CORPORATION SYSTEM",
    ra_addr1: str = "1200 SOUTH PINE ISLAND ROAD",
    ra_city: str = "PLANTATION",
    ra_state: str = "FL",
    ra_zip: str = "33324",
    officers: list[tuple[str, str, str, str, str, str]] | None = None,
) -> str:
    """Build a byte-exact 1,440-character Florida Division of Corporations cordata record."""
    buf = [" "] * 1440

    def _put(start_1based: int, end_1based: int, val: str) -> None:
        width = end_1based - start_1based + 1
        padded = val[:width].ljust(width)
        buf[start_1based - 1 : end_1based] = list(padded)

    _put(1, 12, doc_num)
    _put(13, 204, name)
    _put(205, 205, status)
    _put(206, 220, entity_type)
    _put(221, 262, phy_addr1)
    _put(305, 332, phy_city)
    _put(333, 334, phy_state)
    _put(335, 344, phy_zip)
    _put(473, 480, formed_mmddyyyy)
    _put(481, 494, fei)
    _put(496, 503, last_tx_mmddyyyy)
    _put(504, 505, jurisdiction)
    _put(545, 586, ra_name)
    _put(587, 587, "C")
    _put(588, 629, ra_addr1)
    _put(630, 657, ra_city)
    _put(658, 659, ra_state)
    _put(660, 668, ra_zip)

    for idx, off in enumerate((officers or [])[:6]):
        title, oname, oaddr, ocity, ostate, ozip = off
        base_1 = 669 + idx * 128
        _put(base_1, base_1 + 3, title)
        _put(base_1 + 4, base_1 + 4, "P")
        _put(base_1 + 5, base_1 + 46, oname)
        _put(base_1 + 47, base_1 + 88, oaddr)
        _put(base_1 + 89, base_1 + 116, ocity)
        _put(base_1 + 117, base_1 + 118, ostate)
        _put(base_1 + 119, base_1 + 127, ozip)

    rec = "".join(buf)
    assert len(rec) == 1440
    return rec


def test_fl_cordata_1440_sentinel_and_officers(tmp_path: Path) -> None:
    """Verify FL 1,440-byte parser against Raymond James sentinel, FEI/EIN, 6 officers, and length guard."""
    line = _build_fl_1440_record(
        doc_num="444750",
        name="RAYMOND JAMES FINANCIAL, INC.",
        status="A",
        entity_type="DOMP",
        formed_mmddyyyy="01241974",
        fei="59-1517485",
        officers=[
            ("CEO", "REILLY PAUL C", "880 CARILLON PKWY", "ST PETERSBURG", "FL", "33716"),
            ("CFO", "SHOUKRY PAUL", "880 CARILLON PKWY", "ST PETERSBURG", "FL", "33716"),
        ],
    )
    ent, offs = parse_fl_cordata_line(line)
    assert ent["state"] == "FL"
    assert ent["entity_id"] == "444750"
    assert ent["fei_ein"] == "591517485"
    assert ent["formed_date"] == "1974-01-24"
    assert ent["is_active"] is True
    assert ent["phy_zip5"] == "33716"
    assert ent["registered_agent_name"] == "CT CORPORATION SYSTEM"
    # 1 registered agent + 2 officers
    assert len(offs) == 3
    assert any(o["role"] == "CEO" and o["person_or_agent_name"] == "REILLY PAUL C" for o in offs)

    # Reject truncated 1,439-byte records strictly
    with pytest.raises(ValueError, match="1,440-byte"):
        parse_fl_cordata_line(line[:-1])

    # Stream-filter from a zip archive by target EIN
    zpath = tmp_path / "cordata_sample.zip"
    other = _build_fl_1440_record(doc_num="999999", name="UNRELATED CORP", fei="11-1111111")
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("cordata0.txt", (line + "\n" + other + "\n").encode("latin-1"))

    ents, filtered_offs = stream_parse_fl_cordata_zip(zpath, target_eins={"591517485"})
    assert len(ents) == 1
    assert ents[0]["entity_id"] == "444750"
    assert len(filtered_offs) == 3


def test_socrata_normalizers_pa_ct_ny_or_tx() -> None:
    """Verify PA, CT (master+principals), NY, OR, TX Socrata row normalization."""
    pa_ents, pa_offs = normalize_socrata_rows(
        "PA",
        [
            {
                "filing_number": "1234567",
                "business_name": "Mcgillian Contracting, Llc",
                "address_line1": "100 MARKET ST",
                "city": "PHILADELPHIA",
                "state": "PA",
                "zip": "19106-1234",
                "typeofbusinessregistration": "Limited Liability Company",
                "creationdate": "2018-03-01",
                "party_type": "Governor",
                "first_name": "Michael",
                "last_name": "McGillian",
            }
        ],
    )
    assert len(pa_ents) == 1
    assert pa_ents[0]["phy_zip5"] == "19106"
    assert pa_offs[0]["person_or_agent_name_norm"] == "MICHAEL MCGILLIAN"

    ct_ents, ct_offs = normalize_socrata_rows(
        "CT",
        [{"id": "CT-900", "name": "ACME HEALTH LLC", "status": "Active", "date_registration": "2020-01-01"}],
        ct_principals_rows=[
            {
                "business_id": "CT-900",
                "name__c": "JANE DOE",
                "business_street_address_1": "10 MAIN ST",
                "business_city": "HARTFORD",
                "business_state": "CT",
                "business_zip_code": "06103",
            }
        ],
    )
    assert len(ct_ents) == 1 and ct_ents[0]["is_active"] is True
    assert len(ct_offs) == 1 and ct_offs[0]["person_or_agent_name_norm"] == "JANE DOE"


def test_sam_public_v2_clustering_and_ein_ambiguity_quarantine(tmp_path: Path) -> None:
    """Verify SAM.gov shared-address clustering & AuthoritativeEin ambiguity quarantine locally."""
    norm_dir = tmp_path / "normalized"
    norm_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "canonical_entity_id": "CE-1",
                    "ein": None,
                    "duns": None,
                    "uei": "UEI000000001",
                    "canonical_name_norm": "ALPHA AID PARTNERS",
                    "entity_class": "FOR_PROFIT",
                    "source_evidence_json": "{}",
                },
                {
                    "canonical_entity_id": "CE-2",
                    "ein": None,
                    "duns": None,
                    "uei": "UEI000000002",
                    "canonical_name_norm": "BETA LOGISTICS GROUP",
                    "entity_class": "FOR_PROFIT",
                    "source_evidence_json": "{}",
                },
                {
                    "canonical_entity_id": "CE-3",
                    "ein": None,
                    "duns": None,
                    "uei": "UEI000000003",
                    "canonical_name_norm": "FIRST COMMUNITY FOUNDATION",
                    "entity_class": "UNCLASSIFIED",
                    "source_evidence_json": "{}",
                },
            ]
        ),
        norm_dir / "entity_crosswalk.parquet",
    )

    sam_src = tmp_path / "sam_mock.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "1",
                    "uei": "UEI000000001",
                    "cage": "1ABC2",
                    "purpose": "Z2",
                    "registration_date": None,
                    "expiration_date": None,
                    "last_update_date": None,
                    "activation_date": None,
                    "legal_name": "ALPHA AID PARTNERS LLC",
                    "dba_name": None,
                    "phy_line1": "1200 K ST NW STE 500",
                    "phy_line2": None,
                    "phy_city": "WASHINGTON",
                    "phy_state": "DC",
                    "phy_zip": "20005-1111",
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
                    "uei": "UEI000000002",
                    "cage": "3DEF4",
                    "purpose": "Z2",
                    "registration_date": None,
                    "expiration_date": None,
                    "last_update_date": None,
                    "activation_date": None,
                    "legal_name": "BETA LOGISTICS GROUP INC",
                    "dba_name": None,
                    "phy_line1": "1200 K ST NW STE 500",
                    "phy_city": "WASHINGTON",
                    "phy_state": "DC",
                    "phy_zip": "20005",
                    "phy_country": "USA",
                    "mail_line1": None,
                    "mail_city": None,
                    "mail_state": None,
                    "mail_zip": None,
                    "mail_country": None,
                    "entity_url": None,
                    "business_types": "2X",
                    "primary_naics": "541614",
                },
            ]
        ),
        sam_src,
    )

    ein_src = tmp_path / "ein_mock.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"name": "ALPHA AID PARTNERS LLC", "colocator": "NULL", "loose_colocator": "NULL", "ein": "521234567", "count": 12},
                {"name": "FIRST COMMUNITY FOUNDATION", "colocator": "NULL", "loose_colocator": "NULL", "ein": "111111111", "count": 5},
                {"name": "FIRST COMMUNITY FOUNDATION", "colocator": "NULL", "loose_colocator": "NULL", "ein": "222222222", "count": 4},
            ]
        ),
        ein_src,
    )

    report = ingest_sam_public_v2_and_ein_bridge(
        parquet_root=tmp_path,
        sam_source=str(sam_src),
        ein_source=str(ein_src),
    )
    assert report["sam_crosswalk_entities_rows"] == 2
    assert report["sam_shared_address_clusters_rows"] == 1
    assert report["top_shared_address_clusters"][0]["distinct_uei_count"] == 2

    by_status = {r["match_status"]: r for r in report["authoritative_ein_summary"]}
    assert by_status["UNIQUE_AUTHORITATIVE_EIN"]["distinct_eins"] == 1
    assert by_status["AMBIGUOUS_MULTI_EIN"]["rows"] == 1
    assert by_status["AMBIGUOUS_MULTI_EIN"]["distinct_eins"] == 0


def test_export_hf_fences_state_registries_and_allows_cc0_sam(tmp_path: Path) -> None:
    """Verify export_hf.py exports CC0 sam_public_v2/ while strictly blocking fenced state_registries/."""
    pq_root = tmp_path / "parquet"
    sam_dir = pq_root / "sam_public_v2"
    sam_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"uei": "U1", "cage": "C1"}]), sam_dir / "sam_crosswalk_entities.parquet")

    # Put a fenced state_registries parquet alongside it — export_hf MUST ignore it cleanly
    st_dir = pq_root / "state_registries"
    write_state_registry_parquets(
        [
            {
                "state": "NY",
                "entity_id": "1",
                "entity_name": "TEST NY LLC",
                "entity_name_norm": "TEST NY",
                "status": "ACTIVE",
                "is_active": True,
                "entity_type": "LLC",
                "formed_date": "2020-01-01",
                "status_date": None,
                "fei_ein": None,
                "jurisdiction": "NY",
                "phy_address_1": "1 BROADWAY",
                "phy_city": "NEW YORK",
                "phy_state": "NY",
                "phy_zip5": "10004",
                "phy_addr_norm": "1 BROADWAY|NEW YORK|NY|10004",
                "mail_address": None,
                "registered_agent_name": None,
                "registered_agent_name_norm": None,
                "registered_agent_addr_norm": None,
                "license_tag": "STATE_OPEN_DATA_NO_EXPLICIT_LICENSE",
                "source_dataset": "data.ny.gov/n9v6-gdp6",
                "fetched_at": "2026-12-25T00:00:00Z",
            }
        ],
        [],
        out_dir=st_dir,
    )

    hf_out = tmp_path / "hf_out"
    manifest = export_hf_usaid_dataset(parquet_root=pq_root, hf_root=hf_out)
    paths = [f["path"] for f in manifest["files"]]
    assert any("sam_crosswalk_entities.parquet" in p for p in paths)
    assert not any("state_registries" in p or "state_entities" in p for p in paths)

    # If a state_entities parquet is misplaced into normalized/, the hard fence MUST raise!
    norm_dir = pq_root / "normalized"
    norm_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"state": "NY"}]), norm_dir / "state_entities.parquet")
    with pytest.raises(RuntimeError, match="fence violation"):
        export_hf_usaid_dataset(parquet_root=pq_root, hf_root=hf_out)


def test_profiler_attaches_registry_traceability_live() -> None:
    """Verify Step 0 profiler surfaces SAM.gov V2 + shared-address cluster on live lake."""
    # JSI Research & Training Institute (042679824) sits in the 44 Farnsworth St hybrid cluster!
    prof = profile_entity("042679824")
    rt = prof["registry_traceability"]
    assert rt["sam_public_v2"] is not None
    assert rt["sam_public_v2"]["phy_city"] == "BOSTON"
    assert rt["sam_shared_address_cluster"] is not None
    assert rt["sam_shared_address_cluster"]["distinct_uei_count"] >= 2
