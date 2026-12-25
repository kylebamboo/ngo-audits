"""Targeted IRS Form 990 XML Supplemental Narrative Hydrator (`Schedules L, R, O` + `TotalEmployeeCnt`)
& DOL Form 5500 `FINAL_FILING_IND` / `Schedule H Line 2l` Plan-Migration Checker.

Uses zero-CAPTCHA HTTP Range reads directly against official `apps.irs.gov/pub/epostcard/990/xml/`
ZIP archives (never touches Cloudflare-gated ProPublica XML endpoints) and official EBSA DOL
Form 5500 FOIA ZIPs (`askebsa.dol.gov`) to close public documentary gaps raised during 3-lab EQCR.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from lxml import etree

from common.config import ARTIFACTS_DIR
from harvester.transport import save_content_addressed
from runbook.domestic_cohort import _HttpRangeFile

NARRATIVES_DIR = ARTIFACTS_DIR / "xml_narratives"

_HEADERS = {
    "User-Agent": "NgoAuditsResearch/1.7 (https://github.com/kylebamboo/ngo-audits; public-records)",
    "Accept": "application/xml, text/csv, */*;q=0.8",
}

_SCHED_O_RELEVANT_RE = re.compile(
    r"(related|affiliat|subsidiar|cost.?alloc|shared.?service|management.?fee|lease|rent|"
    r"schedule\s+[lr]|part\s+(vi|vii|ix)|contractor|consultant|john\s+snow|jsi|world\s+education|"
    r"university\s+research|center\s+for\s+human|avac|iavi|indirect|overhead|nicra|officer|president|ceo|owner|shareholder|compensation|conflict)",
    re.IGNORECASE,
)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _child_text(el: etree._Element, *names: str) -> str | None:
    wanted = set(names)
    for ch in el:
        if _local(ch.tag) in wanted and ch.text:
            val = ch.text.strip()
            if val:
                return val
    return None


def parse_990_supplemental_narratives(raw_xml: bytes) -> dict[str, Any]:
    """Extract Part I TotalEmployeeCnt and Schedule L/R/O `<SupplementalInformationDetail>` from Form 990 XML."""
    root = etree.fromstring(raw_xml)
    return_data = next((el for el in root.iter() if _local(el.tag) == "ReturnData"), root)
    return_header = next((el for el in root.iter() if _local(el.tag) == "ReturnHeader"), None)

    tax_period_end: str | None = None
    tax_yr: str | None = None
    filer_ein: str | None = None
    filer_name: str | None = None
    if return_header is not None:
        tax_period_end = _child_text(return_header, "TaxPeriodEndDt", "TaxPeriodEndDate")
        tax_yr = _child_text(return_header, "TaxYr", "TaxYear")
        filer_el = next((ch for ch in return_header if _local(ch.tag) == "Filer"), return_header)
        for el in filer_el.iter():
            ln = _local(el.tag)
            if ln == "EIN" and el.text and not filer_ein:
                filer_ein = el.text.strip().zfill(9)
            elif ln in ("BusinessNameLine1Txt", "BusinessNameLine1") and el.text and not filer_name:
                filer_name = el.text.strip()

    total_employees: int | None = None
    total_revenue: float | None = None
    total_expenses: float | None = None
    business_relationship_ind: bool | None = None
    family_relationship_ind: bool | None = None

    sched_l_part_v: list[dict[str, str]] = []
    sched_r_part_vii: list[dict[str, str]] = []
    sched_o_relevant: list[dict[str, str]] = []
    sched_o_total_count = 0

    for sec in return_data:
        lname = _local(sec.tag)
        if lname == "IRS990":
            emp_raw = _child_text(sec, "TotalEmployeeCnt", "TotalNbrEmployees")
            if emp_raw and emp_raw.lstrip("-").isdigit():
                total_employees = int(emp_raw)
            biz_rel_raw = _child_text(sec, "BusinessRelationshipInd", "FamilyOrBusinessRln", "FamilyOrBusinessRlnInd")
            fam_rel_raw = _child_text(sec, "FamilyRelationshipInd")
            if biz_rel_raw is not None:
                business_relationship_ind = biz_rel_raw.strip().lower() in ("1", "true", "x", "yes")
            if fam_rel_raw is not None:
                family_relationship_ind = fam_rel_raw.strip().lower() in ("1", "true", "x", "yes")
            rev_raw = _child_text(sec, "CYTotalRevenueAmt", "TotalRevenueCurrentYear")
            exp_raw = _child_text(sec, "CYTotalExpensesAmt", "TotalExpensesCurrentYear")
            if rev_raw:
                try:
                    total_revenue = float(rev_raw)
                except ValueError:
                    pass
            if exp_raw:
                try:
                    total_expenses = float(exp_raw)
                except ValueError:
                    pass

        elif lname == "IRS990ScheduleL":
            for el in sec.iter():
                if _local(el.tag) in ("SupplementalInformationDetail", "Form990ScheduleLPartV"):
                    ref = _child_text(el, "FormAndLineReferenceDesc", "Identifier", "ReturnReference") or ""
                    txt = _child_text(el, "ExplanationTxt", "Explanation") or ""
                    if txt:
                        sched_l_part_v.append({"ref": ref, "explanation": txt[:3000]})

        elif lname == "IRS990ScheduleR":
            for el in sec.iter():
                if _local(el.tag) in ("SupplementalInformationDetail", "Form990ScheduleRPartVII"):
                    ref = _child_text(el, "FormAndLineReferenceDesc", "Identifier", "ReturnReference") or ""
                    txt = _child_text(el, "ExplanationTxt", "Explanation") or ""
                    if txt:
                        sched_r_part_vii.append({"ref": ref, "explanation": txt[:3000]})

        elif lname == "IRS990ScheduleO":
            for el in sec.iter():
                if _local(el.tag) in ("SupplementalInformationDetail", "GeneralExplanation"):
                    ref = _child_text(el, "FormAndLineReferenceDesc", "Identifier", "ReturnReference") or ""
                    txt = _child_text(el, "ExplanationTxt", "Explanation") or ""
                    if not txt:
                        continue
                    sched_o_total_count += 1
                    if _SCHED_O_RELEVANT_RE.search(f"{ref} {txt}") and len(sched_o_relevant) < 15:
                        sched_o_relevant.append({"ref": ref, "explanation": txt[:2000]})

    return {
        "ein": filer_ein,
        "filer_name": filer_name,
        "tax_year": int(tax_yr) if tax_yr and tax_yr.isdigit() else None,
        "tax_period_end": tax_period_end,
        "total_employee_cnt": total_employees,
        "total_revenue": total_revenue,
        "total_expenses": total_expenses,
        "business_relationship_ind": business_relationship_ind,
        "family_relationship_ind": family_relationship_ind,
        "schedule_l_part_v_narratives": sched_l_part_v,
        "schedule_r_part_vii_narratives": sched_r_part_vii,
        "schedule_o_total_entries": sched_o_total_count,
        "schedule_o_relevant_narratives": sched_o_relevant,
    }


def _extract_member_with_deflate64_fallback(client: httpx.Client, zurl: str, member_names: set[str]) -> dict[str, bytes]:
    """Try HTTP Range ZIP read first; if IRS ZIP uses Deflate64 (2025/2026), stream via bsdtar."""
    extracted: dict[str, bytes] = {}
    try:
        rf = _HttpRangeFile(client, zurl)
        with zipfile.ZipFile(rf) as zf:
            znames = set(zf.namelist())
            for m in member_names:
                if m in znames:
                    extracted[m] = zf.read(m)
        return extracted
    except NotImplementedError:
        # Deflate64 fallback via bsdtar
        bsdtar = shutil.which("bsdtar")
        if not bsdtar:
            return extracted
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "batch.zip"
            with client.stream("GET", zurl) as resp:
                if resp.status_code != 200:
                    return extracted
                with zpath.open("wb") as fh:
                    for chunk in resp.iter_bytes(256 * 1024):
                        fh.write(chunk)
            for m in member_names:
                proc = subprocess.run([bsdtar, "-xOf", str(zpath), m], capture_output=True)
                if proc.returncode == 0 and proc.stdout:
                    extracted[m] = proc.stdout
        return extracted
    except Exception:
        return extracted


def hydrate_990_narratives_for_eins(
    target_eins: list[str],
    *,
    irs_index_years: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    max_filings_per_ein: int = 4,
) -> dict[str, Any]:
    """Range-extract Form 990 XMLs directly from `apps.irs.gov` for specific EINs and parse Schedules L/R/O + employee counts."""
    ein_set = {re.sub(r"[^0-9]", "", e).zfill(9) for e in target_eins if e.strip()}
    by_zip: dict[tuple[int, str], list[tuple[str, str, str]]] = defaultdict(list)

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=60.0) as client:
        for idx_yr in irs_index_years:
            idx_url = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/index_{idx_yr}.csv"
            try:
                with client.stream("GET", idx_url) as resp:
                    if resp.status_code != 200:
                        continue
                    for row in csv.DictReader(resp.iter_lines()):
                        ein_raw = (row.get("EIN") or "").strip().zfill(9)
                        if ein_raw not in ein_set:
                            continue
                        rtype = (row.get("RETURN_TYPE") or "").strip().upper()
                        if rtype not in ("990", "990EO"):
                            continue
                        oid = (row.get("OBJECT_ID") or "").strip()
                        batch_id = (row.get("XML_BATCH_ID") or "").strip()
                        tp = (row.get("TAX_PERIOD") or "").strip()
                        if oid and batch_id:
                            by_zip[(idx_yr, batch_id)].append((ein_raw, tp, oid))
            except Exception:
                continue

        # Keep latest N filings per EIN
        per_ein_plan: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
        for (idx_yr, batch_id), rows in by_zip.items():
            for ein_raw, tp, oid in rows:
                per_ein_plan[ein_raw].append((idx_yr, batch_id, tp, oid))

        needed_by_zip: dict[tuple[int, str], list[tuple[str, str, str]]] = defaultdict(list)
        for ein_raw, entries in per_ein_plan.items():
            entries.sort(key=lambda x: (x[2], x[0], x[3]), reverse=True)
            seen_tp: set[str] = set()
            kept = 0
            for idx_yr, batch_id, tp, oid in entries:
                if tp in seen_tp:
                    continue
                seen_tp.add(tp)
                needed_by_zip[(idx_yr, batch_id)].append((ein_raw, tp, oid))
                kept += 1
                if kept >= max_filings_per_ein:
                    break

        results_by_ein: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (idx_yr, batch_id), members in sorted(needed_by_zip.items()):
            zurl = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/{batch_id}.zip"
            member_map = {f"{oid}_public.xml": (ein_raw, tp, oid) for ein_raw, tp, oid in members}
            raw_blobs = _extract_member_with_deflate64_fallback(client, zurl, set(member_map.keys()))
            for mname, raw_xml in raw_blobs.items():
                ein_raw, tp, oid = member_map[mname]
                sha, local_p = save_content_addressed(raw_xml, ".xml")
                parsed = parse_990_supplemental_narratives(raw_xml)
                parsed["object_id"] = oid
                parsed["irs_index_year"] = idx_yr
                parsed["xml_batch_id"] = batch_id
                parsed["xml_sha256"] = sha
                parsed["xml_local_path"] = str(local_p)
                results_by_ein[ein_raw].append(parsed)

    for ein_raw in results_by_ein:
        results_by_ein[ein_raw].sort(key=lambda x: str(x.get("tax_period_end") or ""), reverse=True)

    NARRATIVES_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "hydrated_at": datetime.now(UTC).isoformat(),
        "target_eins": sorted(ein_set),
        "by_ein": dict(results_by_ein),
    }
    return out


def check_dol_erisa_plan_migration(
    target_eins: list[str],
    *,
    plan_years: tuple[int, ...] = (2022, 2023, 2024),
) -> dict[str, Any]:
    """Stream official EBSA DOL Form 5500 + Schedule H FOIA ZIPs for `FINAL_FILING_IND` & `Line 2l` transfers."""
    ein_set = {re.sub(r"[^0-9]", "", e).zfill(9) for e in target_eins if e.strip()}
    filings: list[dict[str, Any]] = []

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=120.0) as client:
        for yr in plan_years:
            f_url = f"https://askebsa.dol.gov/FOIA%20Files/{yr}/Latest/F_5500_{yr}_Latest.zip"
            h_url = f"https://askebsa.dol.gov/FOIA%20Files/{yr}/Latest/F_SCH_H_{yr}_Latest.zip"

            matched_acks: dict[str, dict[str, Any]] = {}
            try:
                resp = client.get(f_url)
                if resp.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                        csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                        if csv_name:
                            with zf.open(csv_name) as fh:
                                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", errors="replace"))
                                for row in reader:
                                    ein_raw = re.sub(r"[^0-9]", "", row.get("SPONS_DFE_EIN") or "").zfill(9)
                                    if ein_raw not in ein_set:
                                        continue
                                    ack = (row.get("ACK_ID") or "").strip()
                                    matched_acks[ack] = {
                                        "plan_year": yr,
                                        "ack_id": ack,
                                        "spons_dfe_ein": ein_raw,
                                        "spons_dfe_pn": (row.get("SPONS_DFE_PN") or "").strip(),
                                        "sponsor_name": (row.get("SPONSOR_DFE_NAME") or "").strip(),
                                        "plan_name": (row.get("PLAN_NAME") or "").strip(),
                                        "type_plan_entity_cd": (row.get("TYPE_PLAN_ENTITY_CD") or "").strip(),
                                        "final_filing_ind": (row.get("FINAL_FILING_IND") or "").strip(),
                                        "tot_active_partcp_cnt": row.get("TOT_ACTIVE_PARTCP_CNT"),
                                        "tot_partcp_boy_cnt": row.get("TOT_PARTCP_BOY_CNT"),
                                        "plan_eff_date": (row.get("PLAN_EFF_DATE") or "").strip(),
                                        "sched_h_transfers_to_amt": None,
                                        "sched_h_transfers_from_amt": None,
                                        "sched_h_tot_assets_eoy_amt": None,
                                        "sched_h_res_term_plan_adpt_ind": None,
                                    }
            except Exception:
                continue

            if matched_acks:
                try:
                    hresp = client.get(h_url)
                    if hresp.status_code == 200:
                        with zipfile.ZipFile(io.BytesIO(hresp.content)) as zf:
                            csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                            if csv_name:
                                with zf.open(csv_name) as fh:
                                    reader = csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", errors="replace"))
                                    for row in reader:
                                        ack = (row.get("ACK_ID") or "").strip()
                                        if ack in matched_acks:
                                            matched_acks[ack]["sched_h_transfers_to_amt"] = row.get("TOT_TRANSFERS_TO_AMT")
                                            matched_acks[ack]["sched_h_transfers_from_amt"] = row.get("TOT_TRANSFERS_FROM_AMT")
                                            matched_acks[ack]["sched_h_tot_assets_eoy_amt"] = row.get("TOT_ASSETS_EOY_AMT")
                                            matched_acks[ack]["sched_h_res_term_plan_adpt_ind"] = row.get("RES_TERM_PLAN_ADPT_IND")
                except Exception:
                    pass
                filings.extend(matched_acks.values())

    filings.sort(key=lambda x: (x["spons_dfe_ein"], -x["plan_year"], x["spons_dfe_pn"]))
    return {"checked_eins": sorted(ein_set), "plan_years": list(plan_years), "filings": filings}


def hydrate_v17_priority_clusters() -> dict[str, Any]:
    """Hydrate 44 Farnsworth St, 4885 Edgemoor Ln Apt 606, and 125 Broad St Fl 9 narratives + ERISA checks."""
    eins = ["042679824", "131804349", "520887367", "943240841", "133870223"]
    narr = hydrate_990_narratives_for_eins(eins, irs_index_years=(2022, 2023, 2024, 2025, 2026), max_filings_per_ein=4)
    erisa = check_dol_erisa_plan_migration(["042578580", "042679824", "131804349"], plan_years=(2022, 2023, 2024))
    out = {"narratives": narr, "erisa_migration": erisa}
    NARRATIVES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = NARRATIVES_DIR / "v17_priority_clusters_hydrated.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    out["output_path"] = str(out_p)
    return out


if __name__ == "__main__":
    res = hydrate_v17_priority_clusters()
    summary = {
        "output_path": res["output_path"],
        "narratives_by_ein": {
            ein: [
                {
                    "tax_year": f["tax_year"],
                    "tpe": f["tax_period_end"],
                    "employees": f["total_employee_cnt"],
                    "sched_l_v_cnt": len(f["schedule_l_part_v_narratives"]),
                    "sched_r_vii_cnt": len(f["schedule_r_part_vii_narratives"]),
                    "sched_o_rel_cnt": len(f["schedule_o_relevant_narratives"]),
                }
                for f in flist
            ]
            for ein, flist in res["narratives"]["by_ein"].items()
        },
        "erisa_migration_filings": res["erisa_migration"]["filings"],
    }
    print(json.dumps(summary, indent=2))
