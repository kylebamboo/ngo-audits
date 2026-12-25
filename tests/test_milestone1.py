"""Unit tests for M1 interfaces, ZSTD Parquet gate, Stage 1B 990 scoping (Parts VII, F, I, J, L), and harvester guardrails."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

from common.parquet_io import audit_parquet_lake, write_arrow_sorted_zstd_parquet
from detectors.base import DETECTOR_LEAD_SCHEMA, ValidationReport, empty_leads_table
from harvester.transport import BudgetCircuitOpen, HarvesterBudgetState, _has_captcha_gate
from ingest.irs990 import parse_single_990_xml
from ingest.usaspending import select_full_archive_url

_DOMESTIC_990_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<Return xmlns="http://www.irs.gov/efile">
  <ReturnHeader>
    <TaxPeriodEndDt>2024-12-31</TaxPeriodEndDt>
    <TaxYr>2024</TaxYr>
    <ReturnTypeCd>990</ReturnTypeCd>
    <Filer>
      <EIN>111111111</EIN>
      <BusinessName><BusinessNameLine1Txt>LOCAL FOOD BANK INC</BusinessNameLine1Txt></BusinessName>
      <USAddress><StateAbbreviationCd>OH</StateAbbreviationCd><ZIPCd>43215</ZIPCd></USAddress>
    </Filer>
  </ReturnHeader>
  <ReturnData>
    <IRS990>
      <CYTotalRevenueAmt>5000000</CYTotalRevenueAmt>
      <GovernmentGrantsAmt>4200000</GovernmentGrantsAmt>
      <CYTotalExpensesAmt>4800000</CYTotalExpensesAmt>
      <Form990PartVIISectionAGrp>
        <PersonNm>JANE DOE</PersonNm>
        <TitleTxt>CEO</TitleTxt>
        <AverageHoursPerWeekRt>40.0</AverageHoursPerWeekRt>
        <ReportableCompFromOrgAmt>150000</ReportableCompFromOrgAmt>
      </Form990PartVIISectionAGrp>
    </IRS990>
  </ReturnData>
</Return>
"""

_FOREIGN_990_XML_2024 = b"""<?xml version="1.0" encoding="utf-8"?>
<Return xmlns="http://www.irs.gov/efile">
  <ReturnHeader>
    <TaxPeriodEndDt>2024-09-30</TaxPeriodEndDt>
    <TaxYr>2024</TaxYr>
    <ReturnTypeCd>990</ReturnTypeCd>
    <Filer>
      <EIN>222222222</EIN>
      <BusinessName><BusinessNameLine1Txt>GLOBAL HEALTH PARTNERS</BusinessNameLine1Txt></BusinessName>
      <USAddress><StateAbbreviationCd>DC</StateAbbreviationCd><ZIPCd>20036</ZIPCd></USAddress>
    </Filer>
  </ReturnHeader>
  <ReturnData>
    <IRS990>
      <CYTotalRevenueAmt>25000000</CYTotalRevenueAmt>
      <GovernmentGrantsAmt>20000000</GovernmentGrantsAmt>
      <CYTotalExpensesAmt>24000000</CYTotalExpensesAmt>
      <TotalFunctionalExpensesGrp>
        <ProgramServicesAmt>18000000</ProgramServicesAmt>
        <ManagementAndGeneralAmt>5500000</ManagementAndGeneralAmt>
        <FundraisingAmt>500000</FundraisingAmt>
      </TotalFunctionalExpensesGrp>
      <FeesForServicesOtherGrp><TotalAmt>3200000</TotalAmt></FeesForServicesOtherGrp>
      <Form990PartVIISectionAGrp>
        <PersonNm>JOHN SMITH</PersonNm>
        <TitleTxt>PRESIDENT</TitleTxt>
        <AverageHoursPerWeekRt>50.0</AverageHoursPerWeekRt>
        <ReportableCompFromOrgAmt>420000</ReportableCompFromOrgAmt>
      </Form990PartVIISectionAGrp>
      <ContractorCompensationGrp>
        <ContractorName><BusinessName><BusinessNameLine1Txt>BELTWAY HARDWARE SUPPLY LLC</BusinessNameLine1Txt></BusinessName></ContractorName>
        <ContractorAddress><USAddress><StateAbbreviationCd>VA</StateAbbreviationCd><ZIPCd>22201</ZIPCd></USAddress></ContractorAddress>
        <ServicesDesc>SANITATION LOGISTICS</ServicesDesc>
        <CompensationAmt>1250000</CompensationAmt>
      </ContractorCompensationGrp>
    </IRS990>
    <IRS990ScheduleF>
      <AccountActivitiesOutsideUSGrp>
        <RegionTxt>Sub-Saharan Africa</RegionTxt>
        <RegionTotalExpendituresAmt>4500000</RegionTotalExpendituresAmt>
      </AccountActivitiesOutsideUSGrp>
      <GrantsToOrgOutsideUSGrp>
        <RegionTxt>Sub-Saharan Africa</RegionTxt>
        <PurposeOfGrantTxt>CLINIC OPERATIONS</PurposeOfGrantTxt>
        <CashGrantAmt>1200000</CashGrantAmt>
      </GrantsToOrgOutsideUSGrp>
    </IRS990ScheduleF>
    <IRS990ScheduleI>
      <RecipientTable>
        <RecipientBusinessName><BusinessNameLine1Txt>BELTWAY SUBGRANTEE ORG</BusinessNameLine1Txt></RecipientBusinessName>
        <USAddress><StateAbbreviationCd>VA</StateAbbreviationCd><ZIPCd>22209</ZIPCd></USAddress>
        <RecipientEIN>333333333</RecipientEIN>
        <CashGrantAmt>850000</CashGrantAmt>
        <PurposeOfGrantTxt>PROGRAM SUPPORT</PurposeOfGrantTxt>
      </RecipientTable>
    </IRS990ScheduleI>
    <IRS990ScheduleJ>
      <FirstClassOrCharterTravelInd>1</FirstClassOrCharterTravelInd>
      <HousingAllowanceOrResidenceInd>0</HousingAllowanceOrResidenceInd>
      <SeverancePaymentInd>1</SeverancePaymentInd>
      <RltdOrgOfficerTrstKeyEmplGrp>
        <PersonNm>JOHN SMITH</PersonNm>
        <TitleTxt>PRESIDENT</TitleTxt>
        <BaseCompensationFilingOrgAmt>380000</BaseCompensationFilingOrgAmt>
        <BonusFilingOrgAmount>40000</BonusFilingOrgAmount>
        <TotalCompensationFilingOrgAmt>420000</TotalCompensationFilingOrgAmt>
      </RltdOrgOfficerTrstKeyEmplGrp>
    </IRS990ScheduleJ>
    <IRS990ScheduleL>
      <DisqualifiedPersonExBnftTrGrp>
        <PersonNm>ALEX EXEC</PersonNm>
        <TransactionDesc>EXCESS BENEFIT</TransactionDesc>
        <TransactionAmt>15000</TransactionAmt>
      </DisqualifiedPersonExBnftTrGrp>
      <LoansBtwnOrgInterestedPrsnGrp>
        <PersonNm>BOARD MEMBER A</PersonNm>
        <RelationshipWithOrgTxt>DIRECTOR</RelationshipWithOrgTxt>
        <LoanPurposeTxt>BRIDGE LOAN</LoanPurposeTxt>
        <OriginalPrincipalAmt>200000</OriginalPrincipalAmt>
        <BalanceDueAmt>125000</BalanceDueAmt>
      </LoansBtwnOrgInterestedPrsnGrp>
      <GrntAsstBnftInterestedPrsnGrp>
        <NameOfInterested><PersonNm>FAMILY TRUST</PersonNm></NameOfInterested>
        <CashGrantAmt>50000</CashGrantAmt>
        <AssistancePurposeTxt>FELLOWSHIP</AssistancePurposeTxt>
      </GrntAsstBnftInterestedPrsnGrp>
      <BusTrInvolveInterestedPrsnGrp>
        <NameOfInterested><BusinessName><BusinessNameLine1Txt>RELATED CONSULTING LLC</BusinessNameLine1Txt></BusinessName></NameOfInterested>
        <RelationshipDescriptionTxt>OWNED BY OFFICER</RelationshipDescriptionTxt>
        <TransactionAmt>650000</TransactionAmt>
        <TransactionDesc>ADVISORY FEES</TransactionDesc>
      </BusTrInvolveInterestedPrsnGrp>
    </IRS990ScheduleL>
    <IRS990ScheduleR>
      <IdDisregardedEntitiesGrp>
        <DisregardedEntityName><BusinessNameLine1Txt>FIELD OPS LLC</BusinessNameLine1Txt></DisregardedEntityName>
        <EIN>777777777</EIN>
        <LegalDomicileStateCd>DE</LegalDomicileStateCd>
        <TotalIncomeAmt>900000</TotalIncomeAmt>
      </IdDisregardedEntitiesGrp>
      <IdRelatedTaxExemptOrgGrp>
        <DisregardedEntityName><BusinessNameLine1Txt>SISTER FOUNDATION INC</BusinessNameLine1Txt></DisregardedEntityName>
        <EIN>888888888</EIN>
        <ExemptCodeSectionTxt>501(c)(3)</ExemptCodeSectionTxt>
        <ControlledOrganizationInd>1</ControlledOrganizationInd>
      </IdRelatedTaxExemptOrgGrp>
      <TransactionsRelatedOrgGrp>
        <OtherOrganizationName><BusinessNameLine1Txt>SISTER FOUNDATION INC</BusinessNameLine1Txt></OtherOrganizationName>
        <TransactionTypeTxt>C</TransactionTypeTxt>
        <InvolvedAmt>2400000</InvolvedAmt>
      </TransactionsRelatedOrgGrp>
    </IRS990ScheduleR>
  </ReturnData>
</Return>
"""

_PRE2013_SCHED_L_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<Return xmlns="http://www.irs.gov/efile">
  <ReturnHeader>
    <TaxPeriodEndDate>2011-12-31</TaxPeriodEndDate>
    <TaxYear>2011</TaxYear>
    <ReturnType>990</ReturnType>
    <Filer>
      <EIN>444444444</EIN>
      <Name><BusinessNameLine1>LEGACY AID CORP</BusinessNameLine1></Name>
      <USAddress><State>DC</State><ZIPCode>20005</ZIPCode></USAddress>
    </Filer>
  </ReturnHeader>
  <ReturnData>
    <IRS990>
      <TotalRevenueCurrentYear>10000000</TotalRevenueCurrentYear>
      <Form990PartVIISectionA>
        <NamePerson>LEGACY DIRECTOR</NamePerson>
        <Title>CEO</Title>
        <AverageHoursPerWeek>40</AverageHoursPerWeek>
        <ReportableCompFromOrganization>210000</ReportableCompFromOrganization>
      </Form990PartVIISectionA>
      <ContractorCompensation>
        <NameOfContractor><NameBusiness><BusinessNameLine1>OLD CONTRACTOR CORP</BusinessNameLine1></NameBusiness></NameOfContractor>
        <AddressUS><State>MD</State><ZIPCode>20814</ZIPCode></AddressUS>
        <DescriptionOfServices>FIELD AUDIT</DescriptionOfServices>
        <Compensation>450000</Compensation>
      </ContractorCompensation>
    </IRS990>
    <IRS990ScheduleF>
      <AcctsActvsOutUSTable>
        <Region>South Asia</Region>
        <TotalExpenditures>2500000</TotalExpenditures>
      </AcctsActvsOutUSTable>
    </IRS990ScheduleF>
    <IRS990ScheduleI>
      <RecipientTable>
        <RecipientNameBusiness><BusinessNameLine1>LEGACY SUBGRANTEE</BusinessNameLine1></RecipientNameBusiness>
        <EINOfRecipient>555555555</EINOfRecipient>
        <AmountOfCashGrant>400000</AmountOfCashGrant>
        <PurposeOfGrant>TRAINING</PurposeOfGrant>
      </RecipientTable>
    </IRS990ScheduleI>
    <IRS990ScheduleJ>
      <FirstClassOrCharterTravel>true</FirstClassOrCharterTravel>
      <Form990ScheduleJPartII>
        <NamePerson>LEGACY DIRECTOR</NamePerson>
        <BaseCompensationFilingOrg>190000</BaseCompensationFilingOrg>
        <TotalCompensationFilingOrg>210000</TotalCompensationFilingOrg>
      </Form990ScheduleJPartII>
    </IRS990ScheduleJ>
    <IRS990ScheduleL>
      <Form990ScheduleLPartII>
        <NamePerson>OLD DIRECTOR</NamePerson>
        <OriginalPrincipalAmount>90000</OriginalPrincipalAmount>
        <BalanceDue>45000</BalanceDue>
        <LoanPurpose>WORKING CAPITAL</LoanPurpose>
      </Form990ScheduleLPartII>
      <Form990ScheduleLPartIV>
        <NameOfInterestedPerson><NameBusiness><BusinessNameLine1>LEGACY VENDOR INC</BusinessNameLine1></NameBusiness></NameOfInterestedPerson>
        <Relationship>SPOUSE OWNED</Relationship>
        <AmountOfTransaction>300000</AmountOfTransaction>
        <DescriptionOfTransaction>IT SERVICES</DescriptionOfTransaction>
      </Form990ScheduleLPartIV>
    </IRS990ScheduleL>
    <IRS990ScheduleR>
      <Form990ScheduleRPartII>
        <NameOfDisregardedEntity><BusinessNameLine1>LEGACY SISTER ORG</BusinessNameLine1></NameOfDisregardedEntity>
        <EIN>999999991</EIN>
        <ExemptCodeSection>501(c)(3)</ExemptCodeSection>
      </Form990ScheduleRPartII>
    </IRS990ScheduleR>
  </ReturnData>
</Return>
"""


def test_irs990_stage1b_scoping_excludes_domestic_govt_grants() -> None:
    """Domestic NGOs with Part VIII Line 1e > 0 must NOT trigger Tier 2 schedule extraction."""
    core, p7, p7b, sf, si, sj, sl, sr = parse_single_990_xml(
        _DOMESTIC_990_XML,
        object_id="obj_domestic",
        fac_eins={"999999999"},
        usasp_name_zips={("SOME OTHER ORG", "20001")},
    )
    assert core is not None
    assert core["govt_grants_part_viii_1e"] == 4_200_000.0
    assert core["tier2_matched"] is False
    assert p7 == [] and p7b == [] and sf == [] and si == [] and sj == [] and sl == [] and sr == []


def test_irs990_stage1b_extracts_part7_and_schedules_f_i_j_l_r_all_parts() -> None:
    core, p7, p7b, sf, si, sj, sl, sr = parse_single_990_xml(
        _FOREIGN_990_XML_2024,
        object_id="obj_foreign",
        fac_eins={"222222222"},
        usasp_name_zips={("GLOBAL HEALTH PARTNERS", "20036")},
    )
    assert core is not None
    assert core["tier2_matched"] is True
    assert core["has_schedule_i_xml"] is True
    assert core["has_schedule_j_xml"] is True
    assert core["has_schedule_l_xml"] is True
    assert core["has_schedule_r_xml"] is True
    assert len(p7) == 1 and p7[0]["person_name"] == "JOHN SMITH"
    assert len(p7b) == 1 and p7b[0]["contractor_name"] == "BELTWAY HARDWARE SUPPLY LLC" and p7b[0]["compensation_amt"] == 1_250_000.0
    assert len(sf) == 2
    assert len(si) == 1 and si[0]["recipient_ein"] == "333333333" and si[0]["cash_grant_amt"] == 850_000.0
    assert len(sj) == 1 and sj[0]["first_class_travel_ind"] is True and sj[0]["total_comp_org"] == 420_000.0
    assert len(sl) == 4
    assert {r["schedule_l_part"] for r in sl} == {"PART_I", "PART_II", "PART_III", "PART_IV"}
    p4 = next(r for r in sl if r["schedule_l_part"] == "PART_IV")
    assert p4["interested_person"] == "RELATED CONSULTING LLC"
    assert p4["transaction_amount"] == 650_000.0
    assert len(sr) == 3
    assert {r["schedule_r_part"] for r in sr} == {"PART_I", "PART_II", "PART_V"}
    sr2 = next(r for r in sr if r["schedule_r_part"] == "PART_II")
    assert sr2["related_ein"] == "888888888" and sr2["related_org_name"] == "SISTER FOUNDATION INC"


def test_irs990_pre2013_mef_tags_all_schedules() -> None:
    core, p7, p7b, sf, si, sj, sl, sr = parse_single_990_xml(
        _PRE2013_SCHED_L_XML,
        object_id="obj_2011",
        fac_eins={"444444444"},
        usasp_name_zips=set(),
    )
    assert core is not None and core["tier2_matched"] is True
    assert len(p7) == 1 and p7[0]["person_name"] == "LEGACY DIRECTOR"
    assert len(p7b) == 1 and p7b[0]["contractor_name"] == "OLD CONTRACTOR CORP" and p7b[0]["compensation_amt"] == 450_000.0
    assert len(sf) == 1 and sf[0]["amount_usd"] == 2_500_000.0
    assert len(si) == 1 and si[0]["recipient_ein"] == "555555555"
    assert len(sj) == 1 and sj[0]["first_class_travel_ind"] is True and sj[0]["total_comp_org"] == 210_000.0
    assert len(sl) == 2 and {r["schedule_l_part"] for r in sl} == {"PART_II", "PART_IV"}
    assert len(sr) == 1 and sr[0]["related_ein"] == "999999991" and sr[0]["related_org_name"] == "LEGACY SISTER ORG"


def test_zstd_parquet_writer_and_gate_audit(tmp_path: Path) -> None:
    tbl = pa.table({"k": ["b", "a", "c"], "v": [2, 1, 3]})
    out = tmp_path / "sample.parquet"
    res = write_arrow_sorted_zstd_parquet(tbl, out, order_by="k")
    assert res.row_count == 3
    assert res.compression == "ZSTD"
    report = audit_parquet_lake(tmp_path)
    assert len(report) == 1
    assert report[0]["is_zstd_only"] is True


def test_harvester_budget_circuit_breakers_and_captcha_detection() -> None:
    budget = HarvesterBudgetState(max_proxy_mb=10.0, max_browser_minutes=5.0, max_usd=2.0)
    budget.check_before_browser_call()

    budget.record_session_usage(
        proxy_used_mb=12.0, browser_minutes=1.0, proxy_cost_usd=0.5, browser_cost_usd=0.1
    )
    with pytest.raises(BudgetCircuitOpen):
        budget.check_before_browser_call()

    llm_budget = HarvesterBudgetState()
    llm_budget.llm_usd = 0.01
    with pytest.raises(BudgetCircuitOpen):
        budget.check_before_browser_call()

    assert _has_captcha_gate(b"<html><div class='cf-turnstile'>Verify you are human</div></html>")
    assert not _has_captcha_gate(b"<html><body>Annual 990 Report</body></html>")


def test_detector_base_schema_and_validation_report() -> None:
    empty = empty_leads_table()
    assert empty.schema == DETECTOR_LEAD_SCHEMA
    rep = ValidationReport(
        detector_id="d02_termination_ledger_mismatch",
        gate_type="DETERMINISTIC_RECONCILIATION",
        passed=True,
        live_hit_count=42,
        seeded_recall=1.0,
        clean_control_fp=0,
    )
    assert rep.passed is True


def test_usaspending_rejects_delta_and_mismatched_fy_archives() -> None:
    files = [
        {"fiscal_year": None, "file_name": "FY(All)_072_Contracts_Delta_20261206.zip", "url": "https://x/delta.zip"},
        {"fiscal_year": 2024, "file_name": "FY2024_072_Contracts_Full_20261206.zip", "url": "https://x/2024.zip"},
    ]
    assert select_full_archive_url(files, 2005) is None
    assert select_full_archive_url(files, 2024) == "https://x/2024.zip"
