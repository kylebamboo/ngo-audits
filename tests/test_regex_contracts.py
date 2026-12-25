"""Regex, RE2, Python<->DuckDB parity, idempotence, and golden classification contracts."""

from __future__ import annotations

import pytest

from common.parquet_io import memory_duckdb
from common.patterns import (
    HomographSafeRedactor,
    assert_all_re2_safe,
    classify_org_name_fallback,
    is_valid_duns,
    is_valid_ein,
    is_valid_sam_uei,
    norm_award_alnum,
    norm_org_name,
    norm_person_key,
    norm_street_base,
    register_pattern_macros,
    split_usps_address,
)


def test_all_spec_patterns_compile_natively_in_duckdb_re2() -> None:
    """Contract 1: Reject backtracking lookarounds/backreferences and compile in DuckDB Google RE2."""
    with memory_duckdb() as conn:
        assert_all_re2_safe(conn)
        with pytest.raises(ValueError, match="non-RE2"):
            assert_all_re2_safe(conn, {"BAD_LOOKAHEAD": r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{12}$"})


@pytest.mark.parametrize(
    ("raw_name", "expected_class"),
    [
        ("UNIVERSITY RESEARCH CO., LLC", "FOR_PROFIT"),
        ("CAMBRIDGE ASSOCIATES, LLC", "FOR_PROFIT"),
        ("STANFORD RESEARCH SYSTEMS, INC.", "FOR_PROFIT"),
        ("ACADEMY MORTGAGE CORPORATION", "FOR_PROFIT"),
        ("SAS INSTITUTE INC.", "FOR_PROFIT"),
        ("COLLEGE BOUND, CO.", "FOR_PROFIT"),
        ("EMBRY-RIDDLE AERONAUTICAL UNIVERSITY, INC.", "UNIVERSITY_OR_GOV"),
        ("THE CORPORATION OF MERCER UNIVERSITY", "UNIVERSITY_OR_GOV"),
        ("PRESIDENT AND FELLOWS OF HARVARD COLLEGE", "UNIVERSITY_OR_GOV"),
        ("MASSACHUSETTS INSTITUTE OF TECHNOLOGY", "UNIVERSITY_OR_GOV"),
        ("UNIVERSITY OF CALIFORNIA", "UNIVERSITY_OR_GOV"),
        ("ICF INCORPORATED L. L. C. (DE)", "FOR_PROFIT"),
    ],
)
def test_four_tier_academic_vs_commercial_golden_matrix(raw_name: str, expected_class: str) -> None:
    """Contract 4a: 4-tier RE2 precedence separates commercial academic modifiers from chartered universities."""
    assert classify_org_name_fallback(raw_name) == expected_class


def test_python_duckdb_macro_byte_parity_and_idempotence() -> None:
    """Contract 2 & 3: Byte-for-byte Python <-> DuckDB SQL macro parity + f(f(x)) == f(x) idempotence."""
    org_samples = [
        "ICF INCORPORATED L L C",
        "MC GILLIAN & DONNELLY LLP",
        "Mcgillian & Donnelly, Llc",
        "Solidarités International",
        "THE COMPANY, INC.",
        "N/A",
        "NONE",
        "VARIOUS",
        "SEE ATTACHED",
        "John Snow, Inc.",
        "O'BRIEN & ASSOCIATES, P.C.",
        "U.S.A. Logistics Corp.",
    ]
    person_samples = [
        "KELLY O'BRIEN",
        "Kelly O\u2019Brien",
        "Dr. Jean-Luc De La Cruz Jr.",
        "MC GILLIAN, PATRICK",
        "ST. CLAIR, MARY",
        "N/A",
        "BOARD",
    ]
    addr_samples = [
        "125 BROAD STREET 9TH FLOOR",
        "125 BROAD ST FL 9",
        "44 FARNSWORTH STREET SUITE 400",
        "4885 EDGEMOOR LANE APT 606",
        "NONE",
    ]
    award_samples = ["AID-OAA-I-15-00004", "7200AA24CA00099", "S-AQMIP-24-GR-5340"]

    with memory_duckdb() as conn:
        register_pattern_macros(conn)

        for s in org_samples:
            py_v = norm_org_name(s)
            sql_v = conn.execute("SELECT norm_org_name(?)", [s]).fetchone()[0]
            assert py_v == sql_v, f"org parity mismatch on {s!r}: py={py_v!r} sql={sql_v!r}"
            assert norm_org_name(py_v) == py_v, f"org idempotence failed on {s!r}"

        for s in person_samples:
            py_v = norm_person_key(s)
            sql_v = conn.execute("SELECT norm_person_key(?)", [s]).fetchone()[0]
            assert py_v == sql_v, f"person parity mismatch on {s!r}: py={py_v!r} sql={sql_v!r}"
            assert norm_person_key(py_v) == py_v, f"person idempotence failed on {s!r}"

        for s in addr_samples:
            py_v = norm_street_base(s)
            sql_v = conn.execute("SELECT norm_street_base(?)", [s]).fetchone()[0]
            assert py_v == sql_v, f"street parity mismatch on {s!r}: py={py_v!r} sql={sql_v!r}"
            assert norm_street_base(py_v) == py_v

        for s in award_samples:
            py_v = norm_award_alnum(s)
            sql_v = conn.execute("SELECT norm_award_alnum(?)", [s]).fetchone()[0]
            assert py_v == sql_v
            assert norm_award_alnum(py_v) == py_v

        # Golden regression assertions
        assert norm_person_key("KELLY O'BRIEN") == "KELLY OBRIEN"
        assert norm_org_name("MC GILLIAN & DONNELLY LLP") == norm_org_name("Mcgillian & Donnelly, Llc")
        assert norm_org_name("ICF INCORPORATED L L C") == "ICF"
        assert norm_org_name("THE COMPANY, INC.") == "THE COMPANY INC"  # non-empty rollback (would otherwise strip to bare 'THE')
        assert norm_org_name("N/A") == ""
        assert split_usps_address("125 BROAD STREET 9TH FLOOR") == ("125 BROAD ST", "FL 9")
        assert split_usps_address("125 BROAD ST FL 9") == ("125 BROAD ST", "FL 9")


def test_lexical_grammar_firewalls_uei_ein_duns_parity() -> None:
    """Contract 4b: True GSA UEI alphabet (no 0-start, no I/O) + IRS EIN prefix firewall."""
    uei_cases = [
        ("DSUSFJFR9A33", True),
        ("EBJMGSYM9C77", True),
        ("RC7USPUUVJK3", True),  # WFP CSV-shifted UEI-in-name
        ("ORGANIZATION", False),  # 12 letters, contains O/I and 0 digits
        ("CONSTRUCTION", False),
        ("0ABC12345678", False),  # Leading 0 invalid per GSA spec
        ("IABC12345678", False),  # Contains 'I'
        ("OABC12345678", False),  # Contains 'O'
    ]
    ein_cases = [
        ("04-2679824", True),
        ("52-2145827", True),
        ("00-0010001", False),  # Unallocated 00 + dummy
        ("12-3456789", False),  # Dummy sequence
        ("07-1234567", False),  # Unallocated IRS prefix 07
        ("99-9999999", False),  # Unallocated 99 + repeated digits
    ]
    with memory_duckdb() as conn:
        register_pattern_macros(conn)
        for val, exp in uei_cases:
            assert is_valid_sam_uei(val) is exp
            assert bool(conn.execute("SELECT is_valid_sam_uei(?)", [val]).fetchone()[0]) is exp
        for val, exp in ein_cases:
            assert is_valid_ein(val) is exp
            assert bool(conn.execute("SELECT is_valid_ein(?)", [val]).fetchone()[0]) is exp
    assert is_valid_duns("000010001") is False
    assert is_valid_duns("000000001") is False
    assert is_valid_duns("119560824") is True


def test_homograph_safe_redactor_preserves_prose_while_redacting_uppercase_ngos() -> None:
    """Contract 4c: Exact-uppercase homograph gate stops PATH/CARE/PLAN/ACT from corrupting prose."""
    redactor = HomographSafeRedactor(
        {
            "PATH": "ORG_01",
            "CARE": "ORG_02",
            "PLAN": "ORG_03",
            "ACT": "ORG_04",
            "John Snow, Inc.": "ORG_05",
        }
    )
    sample = (
        "PATH received $10M under the Foreign Assistance Act to execute its audit plan with duty of care "
        "along a critical path documented via XPath, while CARE and John Snow, Inc. coordinated."
    )
    scrubbed = redactor.scrub(sample)
    assert "ORG_01 received" in scrubbed
    assert "Foreign Assistance Act" in scrubbed
    assert "audit plan" in scrubbed
    assert "duty of care" in scrubbed
    assert "critical path" in scrubbed
    assert "XPath" in scrubbed
    assert "ORG_02 and ORG_05 coordinated." in scrubbed


def test_live_lake_parity_and_sam_uei_grammar_if_present() -> None:
    """Contract 4d: Verify 0 Python<->DuckDB mismatches across 1,000 live crosswalk rows & 100% SAM UEI validity."""
    from common.config import PARQUET_DIR

    cw_p = PARQUET_DIR / "normalized" / "entity_crosswalk.parquet"
    sam_p = PARQUET_DIR / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    if not cw_p.exists():
        pytest.skip("Local entity_crosswalk.parquet not present")
    with memory_duckdb() as conn:
        register_pattern_macros(conn)
        rows = conn.execute(
            f"SELECT canonical_name_norm, norm_org_name(canonical_name_norm), uei, is_valid_sam_uei(uei) "
            f"FROM read_parquet('{str(cw_p).replace(chr(39), chr(39)*2)}') USING SAMPLE 1000 ROWS (reservoir, 42)"
        ).fetchall()
        for raw_nm, sql_nm, uei, sql_u in rows:
            assert norm_org_name(raw_nm) == sql_nm
            if uei is not None:
                assert is_valid_sam_uei(uei) is bool(sql_u)
        if sam_p.exists():
            bad_cnt = conn.execute(
                f"SELECT COUNT(*) FROM read_parquet('{str(sam_p).replace(chr(39), chr(39)*2)}') WHERE NOT is_valid_sam_uei(uei)"
            ).fetchone()[0]
            assert bad_cnt == 0
