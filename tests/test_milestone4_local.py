"""Unit tests for sharpened d04 (uncensored federal outlays, missing Single Audits, Schedule-R hours) & zero-spend Milestone 4 modules."""

from __future__ import annotations

import io
import uuid
import zipfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import DocumentCitation, HarmlessAccountingChecklist, VerdictJSON
from common.parquet_io import memory_duckdb
from detectors import CapacityAndNotchBunchingDetector
from harvester.budget import PostgresHarvesterBudget, map_http_or_gate_to_gap_reason
from harvester.transport import BudgetCircuitOpen
from harvester.unpacker import store_artifact_bytes, unpack_pptx_bytes


def _make_sample_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Budget Line</t></si><si><t>HQ Indirect</t></si></sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>"
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>2024</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>4250000</v></c></row>'
            "</sheetData></worksheet>",
        )
    return buf.getvalue()


def _make_sample_pptx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>USAID WASH Quarterly Brief</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
        )
        zf.writestr(
            "ppt/notesSlides/notesSlide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Internal note: reallocate 40% to DC overhead</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>",
        )
        zf.writestr("ppt/embeddings/Microsoft_Excel_Worksheet1.xlsx", _make_sample_xlsx_bytes())
    return buf.getvalue()


def test_d04_sharpened_federal_bunching_missing_audit_and_schedule_r_hours() -> None:
    rng = np.random.default_rng(1234)
    # Uncensored federal outlays across $550k-$950k with sharp bunching right below $750k
    smooth = rng.uniform(550_000.0, 950_000.0, size=1800)
    bunched = rng.uniform(715_000.0, 749_000.0, size=160)
    fed_rows = [
        {
            "canonical_entity_id": f"e-{i}",
            "ein": f"{400000000 + i}",
            "uei": f"FEDUEI{i:06d}",
            "entity_class": "US_501C3",
            "fiscal_year": 2023,
            "federal_outlays": float(v),
        }
        for i, v in enumerate(np.concatenate([smooth, bunched]))
    ]
    # Add 1 US_501C3 with $2.5M federal outlays and NO FAC audit -> must flag MISSING_SINGLE_AUDIT
    fed_rows.append(
        {
            "canonical_entity_id": "missing-audit-1",
            "ein": "999888777",
            "uei": "NOFACUEI0001",
            "entity_class": "US_501C3",
            "fiscal_year": 2023,
            "federal_outlays": 2_500_000.0,
        }
    )
    # Add 1 US_501C3 with $2.5M federal outlays WITH a FAC audit -> must NOT flag
    fed_rows.append(
        {
            "canonical_entity_id": "audited-ok-1",
            "ein": "111222333",
            "uei": "HASFACUEI001",
            "entity_class": "US_501C3",
            "fiscal_year": 2023,
            "federal_outlays": 2_500_000.0,
        }
    )
    # Add 1 US_501C3 subsidiary ($2.5M) covered by its Schedule R parent EIN 100000001 -> must NOT flag
    fed_rows.append(
        {
            "canonical_entity_id": "sched-r-sub-1",
            "ein": "100000002",
            "uei": "SCHEDRUEI002",
            "entity_class": "US_501C3",
            "fiscal_year": 2023,
            "federal_outlays": 2_500_000.0,
        }
    )
    # Add 1 FY2025 US_501C3 ($2.5M) within 9-month filing window -> must NOT flag
    fed_rows.append(
        {
            "canonical_entity_id": "fy2025-grace-1",
            "ein": "888777666",
            "uei": "GRACEUEI2025",
            "entity_class": "US_501C3",
            "fiscal_year": 2025,
            "federal_outlays": 2_500_000.0,
        }
    )

    # Background entities above $750k filed FAC audits, plus 111222333 and Schedule R parent 100000001.
    fac_filers = [
        {"auditee_ein": "111222333", "audit_year": 2023},
        {"auditee_ein": "100000001", "audit_year": 2023},
    ] + [
        {"auditee_ein": r["ein"], "audit_year": 2023}
        for r in fed_rows
        if r["ein"].startswith("4000") and r["federal_outlays"] > 750_000.0
    ]
    # Schedule R sister group: EIN 100000001 <-> 100000002 -> must collapse (NOT sum 50+50=100!)
    sched_r_edges = [{"ein": "100000001", "related_ein": "100000002"}]
    part7 = [
        # Sister-org exec (50 + 50 across RELATED EINs -> collapses to 50 -> NOT flagged!)
        {"ein": "100000001", "tax_year": 2024, "person_name_norm": "SISTER EXEC", "avg_hours_per_week": 50.0, "reportable_comp_org": 200_000.0, "zip5": "20036", "state": "DC"},
        {"ein": "100000002", "tax_year": 2024, "person_name_norm": "SISTER EXEC", "avg_hours_per_week": 50.0, "reportable_comp_org": 0.0, "zip5": "20036", "state": "DC"},
        # True unrelated overbooked exec in same ZIP3 (50 + 48 = 98 hrs -> FLAGGED!)
        {"ein": "200000001", "tax_year": 2024, "person_name_norm": "REAL DOUBLE DIPPER", "avg_hours_per_week": 50.0, "reportable_comp_org": 300_000.0, "zip5": "20036", "state": "DC"},
        {"ein": "300000001", "tax_year": 2024, "person_name_norm": "REAL DOUBLE DIPPER", "avg_hours_per_week": 48.0, "reportable_comp_org": 280_000.0, "zip5": "20005", "state": "DC"},
        # Common-name homonym across different states (no middle initial, DC vs CA -> suppressed!)
        {"ein": "400000001", "tax_year": 2024, "person_name_norm": "JOHN SMITH", "avg_hours_per_week": 50.0, "reportable_comp_org": 150_000.0, "zip5": "20036", "state": "DC"},
        {"ein": "500000001", "tax_year": 2024, "person_name_norm": "JOHN SMITH", "avg_hours_per_week": 50.0, "reportable_comp_org": 150_000.0, "zip5": "94105", "state": "CA"},
    ]

    with memory_duckdb() as conn:
        conn.register("v_d04_federal_outlays", pa.Table.from_pylist(fed_rows))
        conn.register("v_d04_fac_filers", pa.Table.from_pylist(fac_filers))
        conn.register("v_d04_schedule_r_edges", pa.Table.from_pylist(sched_r_edges))
        conn.register("v_d04_part7_officers", pa.Table.from_pylist(part7))

        det = CapacityAndNotchBunchingDetector()
        rep = det.validate(conn)
        leads = det.run(conn)

    assert rep.passed is True
    assert rep.clean_control_fp == 0
    by_flag = {}
    for flag, awd in zip(
        leads.column("status_flag").to_pylist(),
        leads.column("award_identifier").to_pylist(),
        strict=True,
    ):
        by_flag.setdefault(flag, []).append(awd)

    assert by_flag["MISSING_SINGLE_AUDIT"] == ["MISSING_FAC:999888777:2023"]
    assert by_flag["EXCESS_CONCURRENT_WEEKLY_HOURS"] == ["OFFICER:REAL DOUBLE DIPPER:2024"]
    assert "FED_OUTLAY_750K_2019_2024" in by_flag["REGULATORY_NOTCH_BUNCHING"]


def test_postgres_harvester_budget_circuit_breaker_and_gap_mapping() -> None:
    run_id = str(uuid.uuid4())
    budget = PostgresHarvesterBudget(run_id=run_id, max_proxy_mb=50.0, max_browser_minutes=10.0, max_usd=2.0)
    budget.assert_within_budget()

    budget.record_usage(
        transport="browser_use_cdp",
        proxy_used_mb=55.0,
        browser_minutes=2.0,
        proxy_cost_usd=0.25,
        browser_cost_usd=0.10,
        proxy_mode="managed",
    )
    with pytest.raises(BudgetCircuitOpen):
        budget.assert_within_budget()

    assert map_http_or_gate_to_gap_reason(403, captcha_detected=True) == "CAPTCHA_BLOCKED"
    assert map_http_or_gate_to_gap_reason(429, captcha_detected=False) == "WAF_OR_403_BLOCKED"
    assert map_http_or_gate_to_gap_reason(404, captcha_detected=False) == "HTTP_NOT_FOUND"


def test_content_addressed_store_and_pptx_xlsx_unpacker(tmp_path: Path) -> None:
    pptx_bytes = _make_sample_pptx_bytes()
    stored = store_artifact_bytes(pptx_bytes, extension=".pptx", artifacts_root=tmp_path)
    assert stored.local_path.exists()
    assert len(stored.sha256) == 64

    unpacked = unpack_pptx_bytes(stored.local_path.read_bytes())
    assert unpacked["slides"]["slide1"] == ["USAID WASH Quarterly Brief"]
    assert unpacked["notes_slides"]["notesSlide1"] == ["Internal note: reallocate 40% to DC overhead"]
    sheet = unpacked["embedded_workbooks"]["Microsoft_Excel_Worksheet1.xlsx"]["sheet1"]
    assert sheet == [["Budget Line", "2024"], ["HQ Indirect", "4250000"]]


def test_suspect_packet_and_three_lab_cross_exam_router(tmp_path: Path) -> None:
    a1 = store_artifact_bytes(b"xml-return-2024", extension=".xml", artifacts_root=tmp_path)
    a2 = store_artifact_bytes(b"pdf-single-audit-2024", extension=".pdf", artifacts_root=tmp_path)

    # Enforces 2-8 artifact bounds
    with pytest.raises(ValueError):
        compile_suspect_packet(
            detector_id="d01_vanishing_field_dollar",
            ledger_slice={"ein": "123456789"},
            artifact_specs=[(a1.local_path, "application/xml", "irs990")],
            constant_dollars=Decimal("10000000.00"),
        )

    packet = compile_suspect_packet(
        detector_id="d02_termination_ledger_mismatch",
        ledger_slice={"award": "7200AA24F00010"},
        artifact_specs=[
            (a1.local_path, "application/xml", "irs990"),
            (a2.local_path, "application/pdf", "single_audit"),
        ],
        constant_dollars=Decimal("5000000.00"),
        base_dir=tmp_path,
    )
    assert len(packet.artifacts) == 2

    def _mk_verdict(
        lab: str,
        label: str,
        *,
        nicra_out: bool = True,
        forward_out: bool = True,
        delta: str = "5000000.00",
        round_number: int = 1,
    ) -> VerdictJSON:
        return VerdictJSON(
            packet_id=packet.packet_id,
            lab_channel=lab,  # type: ignore[arg-type]
            round_number=round_number,
            verdict_label=label,  # type: ignore[arg-type]
            recomputed_inflow_usd=Decimal("20000000.00"),
            recomputed_outflow_usd=Decimal("15000000.00"),
            recomputed_delta_usd=Decimal(delta),
            entity_identity_confidence=0.98,
            citations=[
                DocumentCitation(
                    source_type="USASPENDING_MOD",
                    locator="CONT_AWD_7200AA24F00010#mod=P00004",
                    artifact_sha256=a1.sha256,
                    excerpt="Claimed $12M savings against $5M unliquidated balance.",
                )
            ],
            harmless_checklist=HarmlessAccountingChecklist(
                nicra_ruled_out=nicra_out,
                nicra_rationale="Checked approved NICRA rate on SEFA note 4.",
                forward_funding_ruled_out=forward_out,
                forward_funding_rationale="Award period ended prior to modification.",
                commodities_in_kind_ruled_out=True,
                commodities_in_kind_rationale="Service PSC R499, no commodity line items.",
                group_exemption_or_fiscal_sponsor_ruled_out=True,
                group_exemption_rationale="Standalone EIN verified on BMF.",
            ),
            summary_note="Verified numerical discrepancy across primary ledgers.",
        )

    # Branch 1: 3-of-3 match -> #ngo-usaid-dossiers
    d_unanimous = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "DISCREPANCY_CONFIRMED"),
            _mk_verdict("#ngo-usaid-neon", "DISCREPANCY_CONFIRMED"),
            _mk_verdict("#ngo-usaid-deepseek", "DISCREPANCY_CONFIRMED"),
        ]
    )
    assert d_unanimous.target_channel == "#ngo-usaid-dossiers"
    assert d_unanimous.arithmetic_verified is True

    # Branch 2: 1-of-3 split -> #ngo-usaid-cross-exam with ONLY flagging lab's citations
    d_split = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "DISCREPANCY_CONFIRMED"),
            _mk_verdict("#ngo-usaid-neon", "BENIGN_ACCOUNTING", nicra_out=False),
            _mk_verdict("#ngo-usaid-deepseek", "BENIGN_ACCOUNTING", nicra_out=False),
        ]
    )
    assert d_split.target_channel == "#ngo-usaid-cross-exam"
    assert d_split.cross_exam_payload is not None
    assert d_split.cross_exam_payload["target_dissenters"] == ["#ngo-usaid-deepseek", "#ngo-usaid-neon"]
    assert len(d_split.cross_exam_payload["flagged_document_spans"]) == 1

    # Branch 3: 0-of-3 benign consensus -> #ngo-usaid-detector-prs
    d_benign = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "BENIGN_ACCOUNTING", nicra_out=False),
            _mk_verdict("#ngo-usaid-neon", "BENIGN_ACCOUNTING", nicra_out=False),
            _mk_verdict("#ngo-usaid-deepseek", "BENIGN_ACCOUNTING", nicra_out=False),
        ]
    )
    assert d_benign.target_channel == "#ngo-usaid-detector-prs"
    assert d_benign.detector_pr_payload is not None
    assert "NICRA_INDIRECT_RECOVERY" in d_benign.detector_pr_payload["confirmed_benign_factors"]

    # Branch 4: Post-EQCR (round 2) 2/3 confirm + 1/3 INSUFFICIENT_EVIDENCE on unverified NICRA -> VERIFIED_DRIFT_PENDING_PBC
    d_pbc = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "INSUFFICIENT_EVIDENCE", nicra_out=False, round_number=2),
            _mk_verdict("#ngo-usaid-neon", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
            _mk_verdict("#ngo-usaid-deepseek", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
        ]
    )
    assert d_pbc.status == "VERIFIED_DRIFT_PENDING_PBC"
    assert d_pbc.target_channel == "#ngo-usaid-dossiers"
    assert d_pbc.pbc_request_schedule is not None and len(d_pbc.pbc_request_schedule) >= 3

    # Mixed-round bypass guard: dissenter still in Round 1 must NOT auto-promote to VERIFIED_DRIFT_PENDING_PBC
    d_mixed = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "INSUFFICIENT_EVIDENCE", nicra_out=False, round_number=1),
            _mk_verdict("#ngo-usaid-neon", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
            _mk_verdict("#ngo-usaid-deepseek", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
        ]
    )
    assert d_mixed.status == "CROSS_EXAM"

    # Non-NICRA guard: dissenter also unsure about forward funding must stay CROSS_EXAM
    d_non_nicra = route_three_lab_verdicts(
        [
            _mk_verdict("#ngo-usaid-codex", "INSUFFICIENT_EVIDENCE", nicra_out=False, forward_out=False, round_number=2),
            _mk_verdict("#ngo-usaid-neon", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
            _mk_verdict("#ngo-usaid-deepseek", "DISCREPANCY_CONFIRMED", nicra_out=True, round_number=2),
        ]
    )
    assert d_non_nicra.status == "CROSS_EXAM"


def test_dry_run_select_diverse_leads_enforces_fail_closed(tmp_path: Path) -> None:
    """Verify M4 packet selector strictly excludes detectors that failed M3 validation."""
    import json

    from adjudicate.dry_run import select_diverse_passing_leads
    from common.parquet_io import write_arrow_sorted_zstd_parquet

    leads_dir = tmp_path / "detector_leads"
    leads_dir.mkdir(parents=True, exist_ok=True)
    (leads_dir / "validation_summary.json").write_text(
        json.dumps(
            {
                "detectors": [
                    {"detector_id": "d02_termination_ledger_mismatch", "passed": True, "lead_count": 2},
                    {"detector_id": "d01_vanishing_field_dollar", "passed": False, "lead_count": 5},
                ]
            }
        ),
        encoding="utf-8",
    )
    row_base = {
        "canonical_entity_id": None,
        "ein": None,
        "uei": "UEI001",
        "fiscal_year": 2025,
        "score": 9.0,
        "evidence_json": "{}",
    }
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {**row_base, "detector_id": "d02_termination_ledger_mismatch", "award_identifier": "AWD_1", "constant_dollars": 10e6, "status_flag": "CEILING_CLAIMED_AS_SAVINGS"},
                {**row_base, "detector_id": "d02_termination_ledger_mismatch", "award_identifier": "AWD_2", "constant_dollars": 8e6, "status_flag": "EXPIRED_BEFORE_CUTOFF"},
            ]
        ),
        leads_dir / "d02_termination_ledger_mismatch.parquet",
        order_by="award_identifier",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(
            [
                {**row_base, "detector_id": "d01_vanishing_field_dollar", "award_identifier": "BAD_1", "constant_dollars": 99e6, "status_flag": "HIGH_DOMESTIC_RETENTION"},
            ]
        ),
        leads_dir / "d01_vanishing_field_dollar.parquet",
        order_by="award_identifier",
    )
    picked = select_diverse_passing_leads(parquet_root=tmp_path, target_count=10)
    assert len(picked) == 2
    assert {p["detector_id"] for p in picked} == {"d02_termination_ledger_mismatch"}
