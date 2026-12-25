"""Stage 1B ingester: Scoped two-tier IRS Form 990 TEOS XML stream parser (Parts VII + Schedules F, I, J, L)."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
from lxml import etree

from common.config import (
    PARQUET_DIR,
    STAGE_1A_SEEDS_DIR,
    ensure_data_dirs,
    normalize_ein,
    normalize_name,
    normalize_zip5,
)
from common.parquet_io import (
    ParquetWriteResult,
    memory_duckdb,
    write_arrow_sorted_zstd_parquet,
)
from ingest.checkpoints import record_ingestion_run, stream_download_tempfile

IRS_TEOS_DOWNLOADS_PAGE = "https://www.irs.gov/charities-non-profits/form-990-series-downloads"

CORE_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("name_norm", pa.string(), nullable=False),
        pa.field("zip5", pa.string(), nullable=True),
        pa.field("state", pa.string(), nullable=True),
        pa.field("form_type", pa.string(), nullable=True),
        pa.field("total_revenue", pa.float64(), nullable=True),
        pa.field("govt_grants_part_viii_1e", pa.float64(), nullable=True),
        pa.field("total_expenses_part_ix", pa.float64(), nullable=True),
        pa.field("program_expenses", pa.float64(), nullable=True),
        pa.field("mgmt_general_expenses", pa.float64(), nullable=True),
        pa.field("fundraising_expenses", pa.float64(), nullable=True),
        pa.field("other_fees_part_ix_11g", pa.float64(), nullable=True),
        pa.field("other_fees_11g_prog", pa.float64(), nullable=True),
        pa.field("other_fees_11g_mgmt", pa.float64(), nullable=True),
        pa.field("asu_2016_14_part_x_two_class", pa.bool_(), nullable=True),
        pa.field("has_schedule_f_xml", pa.bool_(), nullable=False),
        pa.field("has_schedule_i_xml", pa.bool_(), nullable=False),
        pa.field("has_schedule_j_xml", pa.bool_(), nullable=False),
        pa.field("has_schedule_l_xml", pa.bool_(), nullable=False),
        pa.field("has_schedule_r_xml", pa.bool_(), nullable=False),
        pa.field("sched_f_part1_exp", pa.float64(), nullable=True),
        pa.field("sched_f_part2_grants", pa.float64(), nullable=True),
        pa.field("tier2_matched", pa.bool_(), nullable=False),
        pa.field("tier2_reason", pa.string(), nullable=True),
    ]
)

PART7_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("person_name", pa.string(), nullable=True),
        pa.field("person_name_norm", pa.string(), nullable=True),
        pa.field("title", pa.string(), nullable=True),
        pa.field("avg_hours_per_week", pa.float64(), nullable=True),
        pa.field("avg_hours_related", pa.float64(), nullable=True),
        pa.field("reportable_comp_org", pa.float64(), nullable=True),
        pa.field("reportable_comp_related", pa.float64(), nullable=True),
        pa.field("other_comp", pa.float64(), nullable=True),
    ]
)

SCHED_F_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("part", pa.string(), nullable=False),
        pa.field("region_or_recipient", pa.string(), nullable=True),
        pa.field("activity_or_purpose", pa.string(), nullable=True),
        pa.field("amount_usd", pa.float64(), nullable=True),
    ]
)

SCHED_I_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("recipient_ein", pa.string(), nullable=True),
        pa.field("recipient_name", pa.string(), nullable=True),
        pa.field("recipient_name_norm", pa.string(), nullable=True),
        pa.field("recipient_state", pa.string(), nullable=True),
        pa.field("recipient_zip5", pa.string(), nullable=True),
        pa.field("cash_grant_amt", pa.float64(), nullable=True),
        pa.field("noncash_assist_amt", pa.float64(), nullable=True),
        pa.field("purpose_txt", pa.string(), nullable=True),
    ]
)

SCHED_J_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("person_name", pa.string(), nullable=True),
        pa.field("person_name_norm", pa.string(), nullable=True),
        pa.field("title", pa.string(), nullable=True),
        pa.field("base_comp_org", pa.float64(), nullable=True),
        pa.field("bonus_comp_org", pa.float64(), nullable=True),
        pa.field("other_comp_org", pa.float64(), nullable=True),
        pa.field("deferred_comp_org", pa.float64(), nullable=True),
        pa.field("nontaxable_benefits_org", pa.float64(), nullable=True),
        pa.field("total_comp_org", pa.float64(), nullable=True),
        pa.field("total_comp_related", pa.float64(), nullable=True),
        pa.field("first_class_travel_ind", pa.bool_(), nullable=False),
        pa.field("housing_allowance_ind", pa.bool_(), nullable=False),
        pa.field("severance_ind", pa.bool_(), nullable=False),
    ]
)

SCHED_L_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("schedule_l_part", pa.string(), nullable=False),
        pa.field("interested_person", pa.string(), nullable=True),
        pa.field("interested_person_norm", pa.string(), nullable=True),
        pa.field("relationship_desc", pa.string(), nullable=True),
        pa.field("transaction_amount", pa.float64(), nullable=True),
        pa.field("balance_due_amount", pa.float64(), nullable=True),
        pa.field("transaction_desc", pa.string(), nullable=True),
    ]
)

PART7B_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("contractor_name", pa.string(), nullable=True),
        pa.field("contractor_name_norm", pa.string(), nullable=True),
        pa.field("contractor_state", pa.string(), nullable=True),
        pa.field("contractor_zip5", pa.string(), nullable=True),
        pa.field("contractor_country", pa.string(), nullable=True),
        pa.field("services_desc", pa.string(), nullable=True),
        pa.field("compensation_amt", pa.float64(), nullable=True),
    ]
)

SCHED_R_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("tax_period_end", pa.string(), nullable=True),
        pa.field("tax_year", pa.int32(), nullable=True),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("schedule_r_part", pa.string(), nullable=False),
        pa.field("related_ein", pa.string(), nullable=True),
        pa.field("related_org_name", pa.string(), nullable=True),
        pa.field("related_org_name_norm", pa.string(), nullable=True),
        pa.field("domicile_state_or_country", pa.string(), nullable=True),
        pa.field("entity_or_tx_type", pa.string(), nullable=True),
        pa.field("primary_activity_txt", pa.string(), nullable=True),
        pa.field("amount_or_income_usd", pa.float64(), nullable=True),
        pa.field("eoy_assets_usd", pa.float64(), nullable=True),
        pa.field("controlled_org_ind", pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True)
class Irs990IngestSummary:
    """Output summary and M1 gate telemetry for a single IRS 990 TEOS year."""

    filing_year: int
    total_xml_parsed: int
    tier2_matched_count: int
    tier2_match_rate: float
    core_result: ParquetWriteResult
    part7_result: ParquetWriteResult
    part7b_result: ParquetWriteResult
    sched_f_result: ParquetWriteResult
    sched_i_result: ParquetWriteResult
    sched_j_result: ParquetWriteResult
    sched_l_result: ParquetWriteResult
    sched_r_result: ParquetWriteResult


def _local(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_text(elem: etree._Element | None, *local_names: str) -> str | None:
    if elem is None:
        return None
    for name in local_names:
        for child in elem:
            if _local(child.tag) == name and child.text:
                val = child.text.strip()
                if val:
                    return val
    return None


def _find_child(elem: etree._Element | None, *local_names: str) -> etree._Element | None:
    if elem is None:
        return None
    for name in local_names:
        for child in elem:
            if _local(child.tag) == name:
                return child
    return None


def _extract_person_or_business_name(elem: etree._Element | None) -> str | None:
    """Extract a person or business name across modern (2013+) and pre-2013 MeF XML layouts."""
    if elem is None:
        return None
    direct = _find_text(
        elem,
        "PersonNm",
        "NamePerson",
        "BusinessNameLine1Txt",
        "BusinessNameLine1",
        "NameOfInterestedPerson",
        "NameOfDisqualifiedPerson",
    )
    if direct:
        return direct
    for wrapper_tag in (
        "NameOfInterested",
        "NameOfInterestedPerson",
        "NameOfDisqualifiedPerson",
        "DisqualifiedPersonName",
        "BusinessName",
        "NameBusiness",
        "RecipientBusinessName",
        "RecipientNameBusiness",
        "PersonName",
        "ContractorName",
        "NameOfContractor",
        "DisregardedEntityName",
        "RelatedOrganizationName",
        "OtherOrganizationName",
        "NameOfDisregardedEntity",
        "NameOfRelatedOrg",
        "NameOfOtherOrganization",
    ):
        wrapper = _find_child(elem, wrapper_tag)
        if wrapper is not None:
            if wrapper.text and wrapper.text.strip():
                return wrapper.text.strip()
            nested = _extract_person_or_business_name(wrapper)
            if nested:
                return nested
    return None


def _to_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_int(val: str | None) -> int | None:
    if not val:
        return None
    try:
        return int(val[:4])
    except ValueError:
        return None


def _to_bool_ind(val: str | None) -> bool:
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "x", "yes", "y")


def discover_teos_zip_urls(filing_year: int) -> list[str]:
    """Fetch official IRS Form 990 TEOS monthly ZIP URLs for a given filing year."""
    headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}
    with httpx.Client(follow_redirects=True, timeout=30.0, headers=headers) as client:
        resp = client.get(IRS_TEOS_DOWNLOADS_PAGE)
        resp.raise_for_status()
        pattern = rf"https://apps\.irs\.gov/pub/epostcard/990/xml/{int(filing_year)}/[^\s\"'<>]+\.zip"
        return sorted(set(re.findall(pattern, resp.text, flags=re.IGNORECASE)))


def load_stage1a_seed_sets(
    seeds_dir: Path | None = None,
) -> tuple[set[str], set[tuple[str, str]]]:
    """Load Stage 1A foreign-assistance EIN and (name_norm, zip5) seed filters into memory."""
    s_dir = seeds_dir or STAGE_1A_SEEDS_DIR
    ein_path = s_dir / "seed_fac_foreign_eins.parquet"
    nz_path = s_dir / "seed_usaspending_name_zip.parquet"

    fac_eins: set[str] = set()
    usasp_nz: set[tuple[str, str]] = set()
    with memory_duckdb() as conn:
        if ein_path.exists():
            esc = str(ein_path).replace("'", "''")
            fac_eins = {
                str(r[0])
                for r in conn.execute(f"SELECT ein FROM read_parquet('{esc}')").fetchall()
                if r[0]
            }
        if nz_path.exists():
            esc = str(nz_path).replace("'", "''")
            usasp_nz = {
                (str(r[0]), str(r[1]))
                for r in conn.execute(
                    f"SELECT recipient_name_norm, zip5 FROM read_parquet('{esc}')"
                ).fetchall()
                if r[0] and r[1]
            }
    return fac_eins, usasp_nz


def _parse_schedule_l(
    sched_l_el: etree._Element,
    *,
    ein: str,
    tax_period_end: str | None,
    tax_year: int | None,
    object_id: str,
) -> list[dict[str, Any]]:
    """Extract all 4 parts of IRS990ScheduleL across 2009-2012 and 2013+ MeF tag schemas."""
    rows: list[dict[str, Any]] = []
    for child in sched_l_el:
        tag = _local(child.tag)
        if tag in ("DisqualifiedPersonExBnftTrGrp", "Form990ScheduleLPartI", "ExcessBenefitTransactionGrp"):
            ip = _extract_person_or_business_name(child)
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "schedule_l_part": "PART_I",
                    "interested_person": ip,
                    "interested_person_norm": normalize_name(ip) if ip else None,
                    "relationship_desc": _find_text(
                        child, "RelationshipDescriptionTxt", "RelationshipWithOrgTxt", "Relationship"
                    ),
                    "transaction_amount": _to_float(
                        _find_text(child, "TransactionAmt", "AmountOfTransaction")
                    ),
                    "balance_due_amount": None,
                    "transaction_desc": _find_text(
                        child, "TransactionDesc", "DescriptionOfTransaction", "TransactionCorrectedInd"
                    ),
                }
            )
        elif tag in ("LoansBtwnOrgInterestedPrsnGrp", "Form990ScheduleLPartII", "LoanTable"):
            ip = _extract_person_or_business_name(child)
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "schedule_l_part": "PART_II",
                    "interested_person": ip,
                    "interested_person_norm": normalize_name(ip) if ip else None,
                    "relationship_desc": _find_text(
                        child, "RelationshipWithOrgTxt", "RelationshipDescriptionTxt", "Relationship"
                    ),
                    "transaction_amount": _to_float(
                        _find_text(child, "OriginalPrincipalAmt", "OriginalPrincipalAmount")
                    ),
                    "balance_due_amount": _to_float(
                        _find_text(child, "BalanceDueAmt", "BalanceDue")
                    ),
                    "transaction_desc": _find_text(child, "LoanPurposeTxt", "LoanPurpose"),
                }
            )
        elif tag in ("GrntAsstBnftInterestedPrsnGrp", "Form990ScheduleLPartIII"):
            ip = _extract_person_or_business_name(child)
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "schedule_l_part": "PART_III",
                    "interested_person": ip,
                    "interested_person_norm": normalize_name(ip) if ip else None,
                    "relationship_desc": _find_text(
                        child, "RelationshipWithOrgTxt", "RelationshipDescriptionTxt", "Relationship"
                    ),
                    "transaction_amount": _to_float(
                        _find_text(child, "CashGrantAmt", "AmountOfAssistance", "AmountOfGrant")
                    ),
                    "balance_due_amount": None,
                    "transaction_desc": _find_text(
                        child, "AssistancePurposeTxt", "TypeOfAssistanceTxt", "TypeOfAssistance"
                    ),
                }
            )
        elif tag in (
            "BusTrInvolveInterestedPrsnGrp",
            "BusTrInvolvingInterestedPrsnGrp",
            "Form990ScheduleLPartIV",
        ):
            ip = _extract_person_or_business_name(child)
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "schedule_l_part": "PART_IV",
                    "interested_person": ip,
                    "interested_person_norm": normalize_name(ip) if ip else None,
                    "relationship_desc": _find_text(
                        child, "RelationshipDescriptionTxt", "Relationship"
                    ),
                    "transaction_amount": _to_float(
                        _find_text(child, "TransactionAmt", "AmountOfTransaction")
                    ),
                    "balance_due_amount": None,
                    "transaction_desc": _find_text(
                        child, "TransactionDesc", "DescriptionOfTransaction"
                    ),
                }
            )
    return rows


def _parse_schedule_i(
    sched_i_el: etree._Element,
    *,
    ein: str,
    tax_period_end: str | None,
    tax_year: int | None,
    object_id: str,
) -> list[dict[str, Any]]:
    """Extract domestic organizational pass-through grants from IRS990ScheduleI."""
    rows: list[dict[str, Any]] = []
    for child in sched_i_el:
        if _local(child.tag) == "RecipientTable":
            rname = _extract_person_or_business_name(child)
            rein = normalize_ein(_find_text(child, "RecipientEIN", "EINOfRecipient"))
            addr = _find_child(child, "USAddress", "AddressUS")
            rstate = _find_text(addr, "StateAbbreviationCd", "State")
            rzip = normalize_zip5(_find_text(addr, "ZIPCd", "ZIPCode"))
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "recipient_ein": rein,
                    "recipient_name": rname,
                    "recipient_name_norm": normalize_name(rname) if rname else None,
                    "recipient_state": rstate,
                    "recipient_zip5": rzip,
                    "cash_grant_amt": _to_float(
                        _find_text(child, "CashGrantAmt", "AmountOfCashGrant")
                    ),
                    "noncash_assist_amt": _to_float(
                        _find_text(child, "NonCashAssistanceAmt", "AmountOfNonCashAssistance")
                    ),
                    "purpose_txt": _find_text(child, "PurposeOfGrantTxt", "PurposeOfGrant"),
                }
            )
    return rows


def _parse_schedule_j(
    sched_j_el: etree._Element,
    *,
    ein: str,
    tax_period_end: str | None,
    tax_year: int | None,
    object_id: str,
) -> list[dict[str, Any]]:
    """Extract executive compensation breakdown and perk indicators from IRS990ScheduleJ."""
    first_class = _to_bool_ind(
        _find_text(sched_j_el, "FirstClassOrCharterTravelInd", "FirstClassOrCharterTravel")
    )
    housing = _to_bool_ind(
        _find_text(sched_j_el, "HousingAllowanceOrResidenceInd", "HousingAllowanceOrResidence")
    )
    severance = _to_bool_ind(_find_text(sched_j_el, "SeverancePaymentInd", "SeverancePayment"))

    rows: list[dict[str, Any]] = []
    for child in sched_j_el:
        if _local(child.tag) in ("RltdOrgOfficerTrstKeyEmplGrp", "Form990ScheduleJPartII"):
            pname = _extract_person_or_business_name(child)
            rows.append(
                {
                    "ein": ein,
                    "tax_period_end": tax_period_end,
                    "tax_year": tax_year,
                    "object_id": object_id,
                    "person_name": pname,
                    "person_name_norm": normalize_name(pname) if pname else None,
                    "title": _find_text(child, "TitleTxt", "Title"),
                    "base_comp_org": _to_float(
                        _find_text(child, "BaseCompensationFilingOrgAmt", "BaseCompensationFilingOrg")
                    ),
                    "bonus_comp_org": _to_float(
                        _find_text(child, "BonusFilingOrgAmount", "BonusFilingOrgAmt", "CompBasedOnRelatedOrgs")
                    ),
                    "other_comp_org": _to_float(
                        _find_text(child, "OtherCompensationFilingOrgAmt", "OtherCompensationFilingOrg")
                    ),
                    "deferred_comp_org": _to_float(
                        _find_text(child, "DeferredCompFilingOrgAmt", "DeferredCompFilingOrg")
                    ),
                    "nontaxable_benefits_org": _to_float(
                        _find_text(child, "NontaxableBenefitsFilingOrgAmt", "NontaxableBenefitsFilingOrg")
                    ),
                    "total_comp_org": _to_float(
                        _find_text(child, "TotalCompensationFilingOrgAmt", "TotalCompensationFilingOrg")
                    ),
                    "total_comp_related": _to_float(
                        _find_text(child, "TotalCompensationRltdOrgsAmt", "TotalCompensationRelatedOrgs")
                    ),
                    "first_class_travel_ind": first_class,
                    "housing_allowance_ind": housing,
                    "severance_ind": severance,
                }
            )
    return rows


def _parse_part7b(
    form990: etree._Element,
    *,
    ein: str,
    tax_period_end: str | None,
    tax_year: int | None,
    object_id: str,
) -> list[dict[str, Any]]:
    """Extract Form 990 Part VII Section B (top-5 independent contractors >$100k) across 2009-2026 MeF."""
    rows: list[dict[str, Any]] = []
    targets: list[etree._Element] = []
    for child in form990:
        lt = _local(child.tag)
        if lt in ("ContractorCompensationGrp", "ContractorCompensation"):
            targets.append(child)
        elif lt == "Form990PartVIISectionB":
            nested = [g for g in child if _local(g.tag) in ("ContractorCompensation", "ContractorCompensationGrp")]
            targets.extend(nested if nested else [child])

    for grp in targets:
        cname = _extract_person_or_business_name(grp)
        addr_wrap = _find_child(grp, "ContractorAddress")
        addr_parent = addr_wrap if addr_wrap is not None else grp
        us_addr = _find_child(addr_parent, "USAddress", "AddressUS")
        for_addr = _find_child(addr_parent, "ForeignAddress", "AddressForeign")
        cstate = _find_text(us_addr, "StateAbbreviationCd", "State")
        czip = normalize_zip5(_find_text(us_addr, "ZIPCd", "ZIPCode"))
        ccountry = "USA" if us_addr is not None else _find_text(for_addr, "CountryCd", "Country")
        amt = _to_float(_find_text(grp, "CompensationAmt", "Compensation"))
        if not cname and amt is None:
            continue
        rows.append(
            {
                "ein": ein,
                "tax_period_end": tax_period_end,
                "tax_year": tax_year,
                "object_id": object_id,
                "contractor_name": cname,
                "contractor_name_norm": normalize_name(cname) if cname else None,
                "contractor_state": cstate,
                "contractor_zip5": czip,
                "contractor_country": ccountry,
                "services_desc": _find_text(grp, "ServicesDesc", "DescriptionOfServices"),
                "compensation_amt": amt,
            }
        )
    return rows


def _parse_schedule_r(
    sched_r_el: etree._Element,
    *,
    ein: str,
    tax_period_end: str | None,
    tax_year: int | None,
    object_id: str,
) -> list[dict[str, Any]]:
    """Extract all 5 parts of IRS990ScheduleR across 2009-2012 and 2013+ MeF tag schemas."""
    part_map = {
        "IdDisregardedEntitiesGrp": "PART_I",
        "Form990ScheduleRPartI": "PART_I",
        "IdRelatedTaxExemptOrgGrp": "PART_II",
        "Form990ScheduleRPartII": "PART_II",
        "IdRelatedOrgTxblPartnershipGrp": "PART_III",
        "Form990ScheduleRPartIII": "PART_III",
        "IdRelatedOrgTxblCorpTrGrp": "PART_IV",
        "Form990ScheduleRPartIV": "PART_IV",
        "TransactionsRelatedOrgGrp": "PART_V",
        "TransactionsRelatedOrgTable": "PART_V",
        "Form990ScheduleRPartV": "PART_V",
    }
    rows: list[dict[str, Any]] = []
    for child in sched_r_el:
        part = part_map.get(_local(child.tag))
        if not part:
            continue
        rname = _extract_person_or_business_name(child)
        rein = normalize_ein(_find_text(child, "EIN"))
        domicile = _find_text(
            child,
            "LegalDomicileStateCd",
            "LegalDomicileForeignCountryCd",
            "LegalDomicileState",
            "LegalDomicileForeignCountry",
        )
        etype = _find_text(
            child,
            "ExemptCodeSectionTxt",
            "ExemptCodeSection",
            "EntityTypeTxt",
            "EntityType",
            "TransactionTypeTxt",
            "TransactionType",
        )
        activity = _find_text(child, "PrimaryActivitiesTxt", "PrimaryActivities", "MethodOfAmountDeterminationTxt")
        amt = _to_float(
            _find_text(
                child,
                "InvolvedAmt",
                "AmountInvolved",
                "TotalIncomeAmt",
                "TotalIncome",
                "ShareOfTotalIncomeAmt",
                "ShareOfTotalIncome",
            )
        )
        assets = _to_float(
            _find_text(
                child,
                "EndOfYearAssetsAmt",
                "EndOfYearAssets",
                "ShareOfEOYAssetsAmt",
                "ShareOfEOYAssets",
            )
        )
        controlled = _to_bool_ind(_find_text(child, "ControlledOrganizationInd", "ControlledOrg"))
        rows.append(
            {
                "ein": ein,
                "tax_period_end": tax_period_end,
                "tax_year": tax_year,
                "object_id": object_id,
                "schedule_r_part": part,
                "related_ein": rein,
                "related_org_name": rname,
                "related_org_name_norm": normalize_name(rname) if rname else None,
                "domicile_state_or_country": domicile,
                "entity_or_tx_type": etype,
                "primary_activity_txt": activity,
                "amount_or_income_usd": amt,
                "eoy_assets_usd": assets,
                "controlled_org_ind": controlled,
            }
        )
    return rows


def parse_single_990_xml(
    raw_bytes: bytes,
    object_id: str,
    fac_eins: set[str],
    usasp_name_zips: set[tuple[str, str]],
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Parse one IRS 990 XML return into Tier 1 core + scoped Tier 2 (Part VII-A/B, F, I, J, L, R)."""
    has_sched_f_hint = b"IRS990ScheduleF" in raw_bytes
    has_sched_i_hint = b"IRS990ScheduleI" in raw_bytes
    has_sched_j_hint = b"IRS990ScheduleJ" in raw_bytes
    has_sched_l_hint = b"IRS990ScheduleL" in raw_bytes
    has_sched_r_hint = b"IRS990ScheduleR" in raw_bytes

    try:
        root = etree.fromstring(raw_bytes)
    except etree.XMLSyntaxError:
        return None, [], [], [], [], [], [], []

    header = _find_child(root, "ReturnHeader")
    rdata = _find_child(root, "ReturnData")
    if header is None or rdata is None:
        return None, [], [], [], [], [], [], []

    filer = _find_child(header, "Filer")
    ein = normalize_ein(_find_text(filer, "EIN"))
    if not ein:
        return None, [], [], [], [], [], [], []

    tax_period_end = _find_text(header, "TaxPeriodEndDt", "TaxPeriodEndDate")
    tax_year = _to_int(_find_text(header, "TaxYr", "TaxYear")) or _to_int(tax_period_end)
    form_type = _find_text(header, "ReturnTypeCd", "ReturnType")

    biz_name_el = _find_child(filer, "BusinessName", "Name")
    raw_name = _find_text(biz_name_el, "BusinessNameLine1Txt", "BusinessNameLine1")
    name_norm = normalize_name(raw_name)

    us_addr = _find_child(filer, "USAddress")
    zip5 = normalize_zip5(_find_text(us_addr, "ZIPCd", "ZIPCode"))
    state = _find_text(us_addr, "StateAbbreviationCd", "State")

    form990 = _find_child(rdata, "IRS990")
    form990ez = _find_child(rdata, "IRS990EZ")
    form990pf = _find_child(rdata, "IRS990PF")

    total_rev: float | None = None
    govt_grants_1e: float | None = None
    total_exp: float | None = None
    prog_exp: float | None = None
    mgmt_exp: float | None = None
    fund_exp: float | None = None
    other_fees_11g: float | None = None
    other_fees_11g_prog: float | None = None
    other_fees_11g_mgmt: float | None = None
    asu_part_x_two_class: bool | None = None

    if form990 is not None:
        total_rev = _to_float(_find_text(form990, "CYTotalRevenueAmt", "TotalRevenueCurrentYear"))
        govt_grants_1e = _to_float(_find_text(form990, "GovernmentGrantsAmt", "GovernmentGrants"))
        total_exp = _to_float(_find_text(form990, "CYTotalExpensesAmt", "TotalExpensesCurrentYear"))
        func_tot = _find_child(form990, "TotalFunctionalExpensesGrp", "TotalFunctionalExpenses")
        if func_tot is not None:
            prog_exp = _to_float(_find_text(func_tot, "ProgramServicesAmt", "ProgramServices"))
            mgmt_exp = _to_float(
                _find_text(func_tot, "ManagementAndGeneralAmt", "ManagementAndGeneral")
            )
            fund_exp = _to_float(_find_text(func_tot, "FundraisingAmt", "Fundraising"))
            if total_exp is None:
                total_exp = _to_float(_find_text(func_tot, "TotalAmt", "Total"))
        fees_other = _find_child(form990, "FeesForServicesOtherGrp", "FeesForServicesOther")
        if fees_other is not None:
            other_fees_11g = _to_float(_find_text(fees_other, "TotalAmt", "Total"))
            other_fees_11g_prog = _to_float(_find_text(fees_other, "ProgramServicesAmt", "ProgramServices"))
            other_fees_11g_mgmt = _to_float(
                _find_text(fees_other, "ManagementAndGeneralAmt", "ManagementAndGeneral")
            )
        # Detect exact per-EIN FASB ASU 2016-14 (ASC 958) Part X two-class net assets adoption
        # (matching BOTH IRS MeF XSD typo `Assests` and corrected `Assets` spellings vs legacy 3-class tags).
        has_two_class = (
            _find_child(
                form990,
                "NetAssetsOrFundBalancesGrp",
                "NoDonorRestrictionNetAssetsGrp",
                "DonorRestrictionNetAssetsGrp",
                "NoDonorRstrNetAssestsEOYAmt",
                "NoDonorRstrNetAssetsEOYAmt",
                "DonorRstrNetAssestsEOYAmt",
                "DonorRstrNetAssetsEOYAmt",
            )
            is not None
        )
        # Check inside nested balance-sheet elements too
        if not has_two_class:
            for desc_el in form990.iter():
                ltag = _local(desc_el.tag)
                if ltag in (
                    "NoDonorRestrictionNetAssetsGrp",
                    "DonorRestrictionNetAssetsGrp",
                    "NoDonorRstrNetAssestsEOYAmt",
                    "NoDonorRstrNetAssetsEOYAmt",
                    "DonorRstrNetAssestsEOYAmt",
                    "DonorRstrNetAssetsEOYAmt",
                    "NetAssetsWithoutDonorRestrictionsGrp",
                    "NetAssetsWithDonorRestrictionsGrp",
                ):
                    has_two_class = True
                    break
        if has_two_class:
            asu_part_x_two_class = True
        else:
            for desc_el in form990.iter():
                ltag = _local(desc_el.tag)
                if ltag in (
                    "UnrestrictedNetAssetsEOYAmt",
                    "UnrestrictedNetAssetsGrp",
                    "TemporarilyRstrNetAssetsGrp",
                    "PermanentlyRstrNetAssetsGrp",
                    "TemporarilyRestrictedNetAssetsEOYAmt",
                    "TemporarilyRestrictedNetAssetsGrp",
                    "UnrestrictedNetAssets",
                ):
                    asu_part_x_two_class = False
                    break
    elif form990ez is not None:
        total_rev = _to_float(_find_text(form990ez, "TotalRevenueAmt", "TotalRevenue"))
        total_exp = _to_float(_find_text(form990ez, "TotalExpensesAmt", "TotalExpenses"))
    elif form990pf is not None:
        rev_grp = _find_child(form990pf, "AnalysisOfRevenueAndExpenses", "RevenueAndExpensesPerBooks")
        total_rev = _to_float(_find_text(rev_grp, "TotalRevAndExpnssAmt", "TotalRevenueAndExpenses"))
        total_exp = _to_float(_find_text(rev_grp, "TotalExpensesRevAndExpnssAmt"))

    sched_f_el = _find_child(rdata, "IRS990ScheduleF") if has_sched_f_hint else None
    sched_i_el = _find_child(rdata, "IRS990ScheduleI") if has_sched_i_hint else None
    sched_j_el = _find_child(rdata, "IRS990ScheduleJ") if has_sched_j_hint else None
    sched_l_el = _find_child(rdata, "IRS990ScheduleL") if has_sched_l_hint else None
    sched_r_el = _find_child(rdata, "IRS990ScheduleR") if has_sched_r_hint else None

    sched_f_p1_total = 0.0
    sched_f_p2_total = 0.0
    sched_f_rows: list[dict[str, Any]] = []
    if sched_f_el is not None:
        for child in sched_f_el:
            tag = _local(child.tag)
            if tag in ("AccountActivitiesOutsideUSGrp", "AcctsActvsOutUSTable"):
                amt = _to_float(_find_text(child, "RegionTotalExpendituresAmt", "TotalExpenditures")) or 0.0
                sched_f_p1_total += amt
                sched_f_rows.append(
                    {
                        "ein": ein,
                        "tax_period_end": tax_period_end,
                        "tax_year": tax_year,
                        "object_id": object_id,
                        "part": "PART_I_REGION",
                        "region_or_recipient": _find_text(child, "RegionTxt", "Region"),
                        "activity_or_purpose": _find_text(
                            child, "SpecificServicesProvidedTxt", "TypeOfActivitiesConductedTxt"
                        ),
                        "amount_usd": amt,
                    }
                )
            elif tag in ("GrantsToOrgOutsideUSGrp", "GrantsToOrgsOutsideUS"):
                cash = _to_float(_find_text(child, "CashGrantAmt", "AmountOfCashGrant")) or 0.0
                noncash = (
                    _to_float(_find_text(child, "NonCashAssistanceAmt", "AmountOfNonCashAssistance"))
                    or 0.0
                )
                amt = cash + noncash
                sched_f_p2_total += amt
                sched_f_rows.append(
                    {
                        "ein": ein,
                        "tax_period_end": tax_period_end,
                        "tax_year": tax_year,
                        "object_id": object_id,
                        "part": "PART_II_FOREIGN_GRANT",
                        "region_or_recipient": _find_text(child, "RegionTxt", "Region"),
                        "activity_or_purpose": _find_text(child, "PurposeOfGrantTxt", "PurposeOfGrant"),
                        "amount_usd": amt,
                    }
                )
        if sched_f_p1_total == 0.0:
            summary_exp = _to_float(_find_text(sched_f_el, "TotalSpentAmt", "TotalAmountSpent"))
            if summary_exp:
                sched_f_p1_total = summary_exp

    sched_f_nonzero = (sched_f_p1_total > 0.0) or (sched_f_p2_total > 0.0)

    reasons: list[str] = []
    if ein in fac_eins:
        reasons.append("FAC_FOREIGN_EIN")
    if sched_f_nonzero:
        reasons.append("SCHED_F_NONZERO")
    if zip5 and name_norm and (name_norm, zip5) in usasp_name_zips:
        reasons.append("USASPENDING_NAME_ZIP")

    tier2_matched = bool(reasons)
    core_row: dict[str, Any] = {
        "ein": ein,
        "object_id": object_id,
        "tax_period_end": tax_period_end,
        "tax_year": tax_year,
        "name_norm": name_norm,
        "zip5": zip5,
        "state": state,
        "form_type": form_type,
        "total_revenue": total_rev,
        "govt_grants_part_viii_1e": govt_grants_1e,
        "total_expenses_part_ix": total_exp,
        "program_expenses": prog_exp,
        "mgmt_general_expenses": mgmt_exp,
        "fundraising_expenses": fund_exp,
        "other_fees_part_ix_11g": other_fees_11g,
        "other_fees_11g_prog": other_fees_11g_prog,
        "other_fees_11g_mgmt": other_fees_11g_mgmt,
        "asu_2016_14_part_x_two_class": asu_part_x_two_class,
        "has_schedule_f_xml": sched_f_el is not None,
        "has_schedule_i_xml": sched_i_el is not None,
        "has_schedule_j_xml": sched_j_el is not None,
        "has_schedule_l_xml": sched_l_el is not None,
        "has_schedule_r_xml": sched_r_el is not None,
        "sched_f_part1_exp": sched_f_p1_total if sched_f_el is not None else None,
        "sched_f_part2_grants": sched_f_p2_total if sched_f_el is not None else None,
        "tier2_matched": tier2_matched,
        "tier2_reason": "|".join(reasons) if reasons else None,
    }

    if not tier2_matched:
        return core_row, [], [], [], [], [], [], []

    part7_rows: list[dict[str, Any]] = []
    if form990 is not None:
        for child in form990:
            if _local(child.tag) in ("Form990PartVIISectionAGrp", "Form990PartVIISectionA"):
                pname = _extract_person_or_business_name(child)
                part7_rows.append(
                    {
                        "ein": ein,
                        "tax_period_end": tax_period_end,
                        "tax_year": tax_year,
                        "object_id": object_id,
                        "person_name": pname,
                        "person_name_norm": normalize_name(pname) if pname else None,
                        "title": _find_text(child, "TitleTxt", "Title"),
                        "avg_hours_per_week": _to_float(
                            _find_text(child, "AverageHoursPerWeekRt", "AverageHoursPerWeek")
                        ),
                        "avg_hours_related": _to_float(
                            _find_text(child, "AverageHoursPerWeekRltdOrgRt", "AverageHoursPerWeekRelated")
                        ),
                        "reportable_comp_org": _to_float(
                            _find_text(child, "ReportableCompFromOrgAmt", "ReportableCompFromOrganization")
                        ),
                        "reportable_comp_related": _to_float(
                            _find_text(child, "ReportableCompFromRltdOrgAmt", "ReportableCompFromRelatedOrgs")
                        ),
                        "other_comp": _to_float(
                            _find_text(child, "OtherCompensationAmt", "OtherCompensation")
                        ),
                    }
                )

    part7b_rows = (
        _parse_part7b(
            form990, ein=ein, tax_period_end=tax_period_end, tax_year=tax_year, object_id=object_id
        )
        if form990 is not None
        else []
    )
    sched_i_rows = (
        _parse_schedule_i(
            sched_i_el, ein=ein, tax_period_end=tax_period_end, tax_year=tax_year, object_id=object_id
        )
        if sched_i_el is not None
        else []
    )
    sched_j_rows = (
        _parse_schedule_j(
            sched_j_el, ein=ein, tax_period_end=tax_period_end, tax_year=tax_year, object_id=object_id
        )
        if sched_j_el is not None
        else []
    )
    sched_l_rows = (
        _parse_schedule_l(
            sched_l_el, ein=ein, tax_period_end=tax_period_end, tax_year=tax_year, object_id=object_id
        )
        if sched_l_el is not None
        else []
    )
    sched_r_rows = (
        _parse_schedule_r(
            sched_r_el, ein=ein, tax_period_end=tax_period_end, tax_year=tax_year, object_id=object_id
        )
        if sched_r_el is not None
        else []
    )

    return core_row, part7_rows, part7b_rows, sched_f_rows, sched_i_rows, sched_j_rows, sched_l_rows, sched_r_rows


def ingest_irs990_teos_year(
    *,
    filing_year: int,
    max_zips: int | None = None,
    max_xmls_per_zip: int | None = None,
    seeds_dir: Path | None = None,
    dest_root: Path | None = None,
    record_db: bool = True,
) -> Irs990IngestSummary:
    """Stream IRS TEOS XML ZIPs for one filing year -> Tier 1 core + scoped Tier 2 (Part VII, F, I, J, L)."""
    ensure_data_dirs()
    out_dir = (dest_root or (PARQUET_DIR / "irs990")) / f"year={int(filing_year)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    fac_eins, usasp_nz = load_stage1a_seed_sets(seeds_dir)
    zip_urls = discover_teos_zip_urls(filing_year)
    if max_zips is not None:
        zip_urls = zip_urls[:max_zips]
    if not zip_urls:
        raise RuntimeError(f"No IRS TEOS ZIP URLs found for filing year {filing_year}")

    def _process_zip(
        zurl: str,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        int,
    ]:
        z_core: list[dict[str, Any]] = []
        z_p7: list[dict[str, Any]] = []
        z_p7b: list[dict[str, Any]] = []
        z_sf: list[dict[str, Any]] = []
        z_si: list[dict[str, Any]] = []
        z_sj: list[dict[str, Any]] = []
        z_sl: list[dict[str, Any]] = []
        z_sr: list[dict[str, Any]] = []
        z_matched = 0
        with stream_download_tempfile(zurl, suffix=".zip", timeout=300.0) as ztmp:
            use_external = False
            try:
                with zipfile.ZipFile(ztmp) as zf:
                    parsed_in_zip = 0
                    for member in zf.namelist():
                        if not member.lower().endswith(".xml") or member.endswith("/"):
                            continue
                        if max_xmls_per_zip is not None and parsed_in_zip >= max_xmls_per_zip:
                            break
                        object_id = Path(member).stem
                        raw_bytes = zf.read(member)
                        core, p7, p7b, sf, si, sj, sl, sr = parse_single_990_xml(
                            raw_bytes, object_id, fac_eins, usasp_nz
                        )
                        if core is None:
                            continue
                        parsed_in_zip += 1
                        z_core.append(core)
                        if core["tier2_matched"]:
                            z_matched += 1
                            z_p7.extend(p7)
                            z_p7b.extend(p7b)
                            z_sf.extend(sf)
                            z_si.extend(si)
                            z_sj.extend(sj)
                            z_sl.extend(sl)
                            z_sr.extend(sr)
            except NotImplementedError:
                # 2025-2026 IRS TEOS ZIPs (>65k entries) use ZIP64 + Deflate64 (method 9); extract via 7zz or unzip.
                use_external = True

            if use_external:
                z_core.clear()
                z_p7.clear()
                z_p7b.clear()
                z_sf.clear()
                z_si.clear()
                z_sj.clear()
                z_sl.clear()
                z_sr.clear()
                z_matched = 0
                scratch = Path(tempfile.mkdtemp(prefix="usaid_audit_teos_"))
                try:
                    seven_zip = shutil.which("7zz") or shutil.which("7z")
                    if seven_zip:
                        subprocess.run(
                            [seven_zip, "x", "-y", f"-o{scratch}", str(ztmp)],
                            check=True,
                            capture_output=True,
                        )
                    else:
                        # Info-ZIP unzip returns 0 (ok) or 1/3 (non-fatal ZIP64 extra-byte warning) while still extracting.
                        res = subprocess.run(
                            ["unzip", "-q", "-o", str(ztmp), "-d", str(scratch)],
                            capture_output=True,
                        )
                        if res.returncode not in (0, 1, 2, 3):
                            res.check_returncode()
                    parsed_in_zip = 0
                    for xml_path in sorted(scratch.rglob("*.xml")):
                        if max_xmls_per_zip is not None and parsed_in_zip >= max_xmls_per_zip:
                            break
                        raw_bytes = xml_path.read_bytes()
                        core, p7, p7b, sf, si, sj, sl, sr = parse_single_990_xml(
                            raw_bytes, xml_path.stem, fac_eins, usasp_nz
                        )
                        if core is None:
                            continue
                        parsed_in_zip += 1
                        z_core.append(core)
                        if core["tier2_matched"]:
                            z_matched += 1
                            z_p7.extend(p7)
                            z_p7b.extend(p7b)
                            z_sf.extend(sf)
                            z_si.extend(si)
                            z_sj.extend(sj)
                            z_sl.extend(sl)
                            z_sr.extend(sr)
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
        return z_core, z_p7, z_p7b, z_sf, z_si, z_sj, z_sl, z_sr, z_matched

    core_rows: list[dict[str, Any]] = []
    part7_rows: list[dict[str, Any]] = []
    part7b_rows: list[dict[str, Any]] = []
    sched_f_rows: list[dict[str, Any]] = []
    sched_i_rows: list[dict[str, Any]] = []
    sched_j_rows: list[dict[str, Any]] = []
    sched_l_rows: list[dict[str, Any]] = []
    sched_r_rows: list[dict[str, Any]] = []
    tier2_matched = 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        for z_core, z_p7, z_p7b, z_sf, z_si, z_sj, z_sl, z_sr, z_matched in pool.map(_process_zip, zip_urls):
            core_rows.extend(z_core)
            part7_rows.extend(z_p7)
            part7b_rows.extend(z_p7b)
            sched_f_rows.extend(z_sf)
            sched_i_rows.extend(z_si)
            sched_j_rows.extend(z_sj)
            sched_l_rows.extend(z_sl)
            sched_r_rows.extend(z_sr)
            tier2_matched += z_matched

    core_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(core_rows, schema=CORE_SCHEMA),
        dest_path=out_dir / "irs990_core.parquet",
        order_by="ein, tax_period_end",
    )
    part7_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(part7_rows, schema=PART7_SCHEMA),
        dest_path=out_dir / "irs990_schedules_part7.parquet",
        order_by="ein, tax_period_end",
    )
    part7b_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(part7b_rows, schema=PART7B_SCHEMA),
        dest_path=out_dir / "irs990_schedules_part7b.parquet",
        order_by="ein, tax_period_end",
    )
    sched_f_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(sched_f_rows, schema=SCHED_F_SCHEMA),
        dest_path=out_dir / "irs990_schedules_f.parquet",
        order_by="ein, tax_period_end",
    )
    sched_i_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(sched_i_rows, schema=SCHED_I_SCHEMA),
        dest_path=out_dir / "irs990_schedules_i.parquet",
        order_by="ein, tax_period_end",
    )
    sched_j_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(sched_j_rows, schema=SCHED_J_SCHEMA),
        dest_path=out_dir / "irs990_schedules_j.parquet",
        order_by="ein, tax_period_end",
    )
    sched_l_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(sched_l_rows, schema=SCHED_L_SCHEMA),
        dest_path=out_dir / "irs990_schedules_l.parquet",
        order_by="ein, tax_period_end, schedule_l_part",
    )
    sched_r_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(sched_r_rows, schema=SCHED_R_SCHEMA),
        dest_path=out_dir / "irs990_schedules_r.parquet",
        order_by="ein, tax_period_end, schedule_r_part",
    )

    total = len(core_rows)
    rate = (tier2_matched / total) if total else 0.0
    if record_db:
        for dname, res in (
            ("irs990_core", core_res),
            ("irs990_schedules_part7", part7_res),
            ("irs990_schedules_part7b", part7b_res),
            ("irs990_schedules_f", sched_f_res),
            ("irs990_schedules_i", sched_i_res),
            ("irs990_schedules_j", sched_j_res),
            ("irs990_schedules_l", sched_l_res),
            ("irs990_schedules_r", sched_r_res),
        ):
            record_ingestion_run(
                stage="1B",
                dataset_name=dname,
                partition_key=f"year_{filing_year}",
                source_url=zip_urls[0],
                result=res,
            )

    return Irs990IngestSummary(
        filing_year=filing_year,
        total_xml_parsed=total,
        tier2_matched_count=tier2_matched,
        tier2_match_rate=rate,
        core_result=core_res,
        part7_result=part7_res,
        part7b_result=part7b_res,
        sched_f_result=sched_f_res,
        sched_i_result=sched_i_res,
        sched_j_result=sched_j_res,
        sched_l_result=sched_l_res,
        sched_r_result=sched_r_res,
    )
