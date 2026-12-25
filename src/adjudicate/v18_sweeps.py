"""v1.8 Live 3-Lab Execution Harness:
1. `--mode edgemoor`: Hydrated 3-Lab Big 4 Audit (+ Round-2 EQCR if split) on
   `4885 EDGEMOOR LN APT 606|BETHESDA|MD|20814` (`URC LLC 52-0939806` + `IBI LLC` + `CHS 52-0887367`),
   hydrated with recovered EBSA DOL Form 5500 `PN 509` (`UNIVERSITY RESEARCH CO., LLC-CENTER FOR HUMAN SERVICES`)
   and `PN 001` (2019–2024 active headcount, Schedule H/C fees, and `Part I Box A` `TYPE_PLAN_ENTITY_CD`
   Single-Employer `IRC § 414(b)/(c)` election vs CHS's `TotalEmployeeCnt = 0` & Schedule R omission).

2. `--mode blind10`: 10-Packet Stratified Atomic `40 KB` `BLIND_COMMON_SIZE_100` 3-Lab Sweep:
   - Foreign / PIO (3): `KEMSA`, `Access to Health Zambia`, `GAVI Alliance` (`83.2%` PIO-onion)
   - Mid-Tier US_501C3 & FOR_PROFIT (4): `PartnersGlobal`, `EcoHealth Alliance`, `Vernonburg Group LLC`, `Summit Consulting LLC`
   - M3 Dual-Pay Triangles (3):
       * `930792021 -> 882563446` (Sea Shepherd -> Marine Protection Alliance, high M&G)
       * `581493949 -> 472747065` (NCF DAF -> Christian Love in Action, DAF officer-to-captive-grantee)
       * `770555413 -> 882116913` (Benetech -> Technology Matters, explicit blind fiscal-sponsor spin-off control!)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from adjudicate.acp_client import (
    ACPLabSpec,
    default_three_lab_specs,
    run_blind_packet_review,
    run_eqcr_cross_exam_round2,
)
from adjudicate.double_blind import blind_suspect_packet, rehydrate_locked_verdicts
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import StatisticalPrior, VerdictJSON
from adjudicate.twin_shell_engagement import (
    DOSSIERS_DIR,
    ENGAGEMENTS_DIR,
    build_twin_shell_workpaper_binder,
)
from adjudicate.v17_sweeps import (
    HYDRATED_NARRATIVES_PATH,
    _compact_narratives,
    _persist_packet_and_verdicts,
)
from common.config import ARTIFACTS_DIR, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import save_content_addressed

EDGEMOOR_ADDR = "4885 EDGEMOOR LN APT 606|BETHESDA|MD|20814"
URC_EIN = "520939806"
CHS_EIN = "520887367"

_PLAN_ENTITY_LABELS = {
    "1": "MULTIEMPLOYER_PLAN",
    "2": "SINGLE_EMPLOYER_PLAN_IRC_414_CONTROLLED_GROUP",
    "3": "MULTIPLE_EMPLOYER_PLAN",
    "4": "DFE_DIRECT_FILING_ENTITY",
}
_ATOMIC_CITE_RE = re.compile(
    r"(AWARD_\d+|TY_?\d+|20[0-2]\d|TRIANGLE|SCHED_I|PART7|PART_VII|LINE_11G|PN_?\d+|RECEIVER_\d+|GRANT_\d+)",
    re.IGNORECASE,
)

BLIND10_ENTITY_TARGETS: list[tuple[str, str, str]] = [
    # (category, uei, label)
    ("FOREIGN_PIO", "MS1RCBH6ETR1", "KENYA MEDICAL SUPPLIES AUTHORITY"),
    ("FOREIGN_PIO", "ZJWECNLJF6H3", "ACCESS TO HEALTH ZAMBIA"),
    ("FOREIGN_PIO", "YWKQZ1GB26W1", "GAVI ALLIANCE"),
    ("MIDTIER_C3_FP", "T6RDLXQHB951", "PARTNERSGLOBAL"),
    ("MIDTIER_C3_FP", "TKS7NBB4JDN6", "ECOHEALTH ALLIANCE INC"),
    ("MIDTIER_C3_FP", "DWBMDHP3K721", "VERNONBURG GROUP LLC"),
    ("MIDTIER_C3_FP", "FNYSF7X4ELS5", "SUMMIT CONSULTING LLC"),
]

BLIND10_M3_TARGETS: list[tuple[str, str, str, str]] = [
    # (tag, grantor_ein, grantee_ein, label)
    ("M3_HIGH_MG_SISTER", "930792021", "882563446", "SEA SHEPHERD -> MARINE PROTECTION ALLIANCE"),
    ("M3_DAF_CAPTIVE", "581493949", "472747065", "NCF DAF -> CHRISTIAN LOVE IN ACTION FOUNDATION"),
    ("M3_SPINOFF_CONTROL", "770555413", "882116913", "BENETECH -> TECHNOLOGY MATTERS (SPINOFF CONTROL)"),
]


def _run_three_labs(packet_path: Path, *, timeout_sec: float = 240.0) -> tuple[list[VerdictJSON], dict[str, str]]:
    specs: list[ACPLabSpec] = default_three_lab_specs()
    verdicts: list[VerdictJSON] = []
    errors: dict[str, str] = {}

    def _one(sp: ACPLabSpec) -> tuple[str, VerdictJSON | None, str | None]:
        try:
            v, _meta = run_blind_packet_review(sp, packet_path, timeout_seconds=timeout_sec)
            return sp.lab_channel, v, None
        except Exception as exc:
            return sp.lab_channel, None, str(exc)[:300]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for ch, v, err in pool.map(_one, specs):
            if v is not None:
                verdicts.append(v)
            elif err:
                errors[ch] = err
    return verdicts, errors


def hydrate_urc_dol_form5500(
    target_eins: tuple[str, ...] = (URC_EIN, CHS_EIN),
    plan_years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024),
) -> list[dict[str, Any]]:
    """Stream official EBSA Form 5500 + Schedule H + Schedule C for URC LLC (52-0939806) & CHS (52-0887367)."""
    cache_p = ARTIFACTS_DIR / "xml_narratives" / "v18_urc_erisa_520939806.json"
    if cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if cached.get("filings"):
            return list(cached["filings"])

    ein_set = set(target_eins)
    headers = {"User-Agent": "NgoAuditsResearch/1.8 (https://github.com/kylebamboo/ngo-audits; public-records)"}

    def _fetch_year(yr: int) -> list[dict[str, Any]]:
        matched: dict[str, dict[str, Any]] = {}
        with httpx.Client(headers=headers, follow_redirects=True, timeout=90.0) as client:
            f_url = f"https://askebsa.dol.gov/FOIA%20Files/{yr}/Latest/F_5500_{yr}_Latest.zip"
            resp = client.get(f_url)
            if resp.status_code != 200:
                return []
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                cname = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                if not cname:
                    return []
                with zf.open(cname) as fh:
                    for row in csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", errors="replace")):
                        ein = re.sub(r"[^0-9]", "", row.get("SPONS_DFE_EIN") or "").zfill(9)
                        if ein not in ein_set:
                            continue
                        ack = (row.get("ACK_ID") or "").strip()
                        tcode = (row.get("TYPE_PLAN_ENTITY_CD") or "").strip()
                        matched[ack] = {
                            "plan_year": yr,
                            "ack_id": ack,
                            "spons_dfe_ein": ein,
                            "spons_dfe_pn": (row.get("SPONS_DFE_PN") or "").strip(),
                            "sponsor_name": (row.get("SPONSOR_DFE_NAME") or "").strip(),
                            "plan_name": (row.get("PLAN_NAME") or "").strip(),
                            "part_i_box_a_type_plan_entity_cd": tcode,
                            "part_i_box_a_label": _PLAN_ENTITY_LABELS.get(tcode, f"CODE_{tcode}"),
                            "final_filing_ind": (row.get("FINAL_FILING_IND") or "").strip(),
                            "plan_eff_date": (row.get("PLAN_EFF_DATE") or "").strip(),
                            "tot_active_partcp_cnt": int(float(row.get("TOT_ACTIVE_PARTCP_CNT") or 0)),
                            "tot_partcp_boy_cnt": int(float(row.get("TOT_PARTCP_BOY_CNT") or 0)),
                            "sched_h_tot_assets_eoy_usd": None,
                            "sched_h_emplr_contrib_usd": None,
                            "sched_h_admin_exp_usd": None,
                            "sched_h_transfers_to_usd": None,
                            "sched_c_direct_fees_usd": 0.0,
                            "sched_c_providers": [],
                        }
            if not matched:
                return []

            # Schedule H
            h_url = f"https://askebsa.dol.gov/FOIA%20Files/{yr}/Latest/F_SCH_H_{yr}_Latest.zip"
            hr = client.get(h_url)
            if hr.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(hr.content)) as zf:
                    cname = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                    if cname:
                        with zf.open(cname) as fh:
                            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", errors="replace")):
                                ack = (row.get("ACK_ID") or "").strip()
                                if ack in matched:
                                    matched[ack]["sched_h_tot_assets_eoy_usd"] = float(row.get("TOT_ASSETS_EOY_AMT") or 0.0)
                                    matched[ack]["sched_h_emplr_contrib_usd"] = float(row.get("EMPLR_CONTRIB_INCOME_AMT") or 0.0)
                                    matched[ack]["sched_h_admin_exp_usd"] = float(row.get("TOT_ADMIN_EXPENSES_AMT") or 0.0)
                                    matched[ack]["sched_h_transfers_to_usd"] = float(row.get("TOT_TRANSFERS_TO_AMT") or 0.0)

            # Schedule C Part 1 Item 2 (direct compensation service providers)
            c_url = f"https://askebsa.dol.gov/FOIA%20Files/{yr}/Latest/F_SCH_C_PART1_ITEM2_{yr}_Latest.zip"
            cr = client.get(c_url)
            if cr.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(cr.content)) as zf:
                    cname = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                    if cname:
                        with zf.open(cname) as fh:
                            for row in csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1", errors="replace")):
                                ack = (row.get("ACK_ID") or "").strip()
                                if ack in matched:
                                    fee = float(row.get("PROVIDER_OTHER_DIRECT_COMP_AMT") or 0.0)
                                    nm = (row.get("PROVIDER_OTHER_NAME") or "").strip()
                                    matched[ack]["sched_c_direct_fees_usd"] = round(matched[ack]["sched_c_direct_fees_usd"] + fee, 2)
                                    if nm and fee != 0.0 and len(matched[ack]["sched_c_providers"]) < 8:
                                        matched[ack]["sched_c_providers"].append({"provider": nm, "direct_fee_usd": round(fee, 2)})
        return list(matched.values())

    filings: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for batch in pool.map(_fetch_year, plan_years):
            filings.extend(batch)

    filings.sort(key=lambda r: (r["spons_dfe_ein"], r["spons_dfe_pn"], -r["plan_year"]))
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps({"target_eins": list(target_eins), "filings": filings}, indent=2) + "\n", encoding="utf-8")
    return filings


def run_edgemoor_urc_pn509_engagement(*, timeout_sec: float = 240.0) -> dict[str, Any]:
    """Hydrated 3-Lab Big 4 Audit + auto-EQCR Round 2 on 4885 Edgemoor Ln Apt 606 (URC PN 509 + PN 001)."""
    t0 = time.monotonic()
    urc_dol = hydrate_urc_dol_form5500()
    hydrated = json.loads(HYDRATED_NARRATIVES_PATH.read_text(encoding="utf-8")) if HYDRATED_NARRATIVES_PATH.exists() else {}
    narr_by_ein = (hydrated.get("narratives") or {}).get("by_ein") or {}

    raw_binder = build_twin_shell_workpaper_binder(EDGEMOOR_ADDR, extra_dol_eins=[URC_EIN, CHS_EIN])
    c3_eins = [m["ein"] for m in raw_binder["tab1_co_located_hq_members"] if m.get("ein")]
    # Tag URC LLC's EIN explicitly from CHS Schedule R Part IV + recovered EBSA Form 5500
    for m in raw_binder["tab1_co_located_hq_members"]:
        if m.get("uei") == "V6AUVN1WLN98":
            m["ein"] = URC_EIN
            m["entity_class"] = "FOR_PROFIT"
            m["ein_provenance"] = "CHS_FORM990_SCHEDULE_R_PART_IV_AND_EBSA_FORM5500"

    tab6_payload = {
        "erisa_pn509_controlled_group_test": {
            "statutory_test": (
                "EBSA Form 5500 Part I Box A TYPE_PLAN_ENTITY_CD='2' (Single-Employer Plan) asserts IRC § 414(b)/(c) "
                "common control (>=80%) across participating employers; covering an unrelated entity requires Box A='3' "
                "(Multiple-Employer Plan) with participating-employer EIN schedules. Compare against CHS (52-0887367) "
                "Form 990 reporting TotalEmployeeCnt=0, Part VI Line 2 BusinessRelationshipInd=True ('THE DIRECTORS "
                "ACTIVELY PARTICIPATE IN OTHER BUSINESSES'), and blank Schedule R Part V transaction amounts."
            ),
            "urc_dol_form5500_filings_2019_2024": urc_dol,
        },
        "chs_hydrated_990_xml_narratives": {e: _compact_narratives(narr_by_ein.get(e, [])) for e in c3_eins},
    }
    binder: dict[str, Any] = {}
    for k, v in raw_binder.items():
        binder[k] = v
        if k == "tab1_co_located_hq_members":
            binder["tab6_hydrated_urc_erisa_pn509_and_990_narratives"] = tab6_payload

    b_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
    b_sha, b_path = save_content_addressed(b_bytes, ".json")
    s_bytes = (
        f"-- Reproducible DuckDB verification for {EDGEMOOR_ADDR}\n"
        f"SELECT uei, entity_class, crosswalk_ein, legal_name FROM read_parquet('data/parquet/sam_public_v2/sam_crosswalk_entities.parquet') "
        f"WHERE phy_addr_norm = '{EDGEMOOR_ADDR}';\n"
    ).encode()
    s_sha, s_path = save_content_addressed(s_bytes, ".sql")

    packet_id = str(uuid.uuid4())
    exposure = float(binder["total_cluster_usaspending_const_2026_usd"])
    manifest = compile_suspect_packet(
        detector_id="d10_co_located_hybrids_and_vendor_self_dealing",
        ledger_slice={
            "cluster_slug": "4885_edgemoor_urc_pn509_v18",
            "phy_addr_norm": EDGEMOOR_ADDR,
            "members": [m["sam_legal_name"] for m in binder["tab1_co_located_hq_members"]],
            "total_cluster_nominal_usd": binder["total_cluster_usaspending_nominal_usd"],
            "total_cluster_const_2026_usd": exposure,
            "urc_dol_5500_filings_hydrated": len(urc_dol),
            "pn509_plan_name": "UNIVERSITY RESEARCH CO., LLC-CENTER FOR HUMAN SERVICES",
            "pn509_box_a_election": "SINGLE_EMPLOYER_PLAN_IRC_414_CONTROLLED_GROUP (CODE 2)",
        },
        artifact_specs=[
            (b_path, "application/json", "hydrated_edgemoor_urc_pn509_binder"),
            (s_path, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=Decimal(str(round(exposure, 2))),
        award_identifier=f"D10_V18_URC_PN509:{EDGEMOOR_ADDR}",
        packet_id=packet_id,
        base_dir=REPO_ROOT,
    )

    eng_dir = ENGAGEMENTS_DIR / f"v18_4885_edgemoor_urc_pn509_{packet_id[:8]}"
    eng_dir.mkdir(parents=True, exist_ok=True)
    mp = eng_dir / "binder_manifest.json"
    mp.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (eng_dir / "binder_data.json").write_text(json.dumps(binder, indent=2, default=str) + "\n", encoding="utf-8")

    r1_verdicts, r1_errors = _run_three_labs(mp, timeout_sec=timeout_sec)
    (eng_dir / "r1_verdicts.json").write_text(
        json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
    )
    decision = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None
    final_verdicts = list(r1_verdicts)
    r2_verdicts: list[VerdictJSON] = []

    # Auto-EQCR Round 2 if split (1/3 or 2/3)
    if decision and decision.status == "CROSS_EXAM":
        confirming = [v for v in r1_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
        dissenting = [v for v in r1_verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
        specs_by_ch = {s.lab_channel: s for s in default_three_lab_specs()}
        ce_payload = {
            "round1_status": "CROSS_EXAM",
            "confirming_labs": [
                {
                    "lab": v.lab_channel,
                    "verdict": v.verdict_label,
                    "inflow": str(v.recomputed_inflow_usd),
                    "outflow": str(v.recomputed_outflow_usd),
                    "delta": str(v.recomputed_delta_usd),
                    "summary": v.summary_note[:1000],
                    "citations": [c.model_dump() for c in v.citations[:4]],
                }
                for v in confirming
            ],
            "specific_eqcr_questions": [
                "Reconcile URC LLC (52-0939806) EBSA Form 5500 PN 509 ('UNIVERSITY RESEARCH CO., LLC-CENTER FOR HUMAN SERVICES') filed as Part I Box A Code '2' (Single-Employer Plan = IRC § 414(b)/(c) common control) across 2019-2024 against Center for Human Services (52-0887367) Form 990 reporting TotalEmployeeCnt=0 and $0 Schedule R Part V transactions.",
                "State whether the documentary record establishes a verifiable reporting/classification discrepancy (DISCREPANCY_CONFIRMED), a confirmed benign structure (BENIGN_ACCOUNTING), or strictly requires non-public PBC schedules (INSUFFICIENT_EVIDENCE).",
            ],
        }

        def _r2(v_dis: VerdictJSON) -> VerdictJSON | None:
            try:
                v2, _ = run_eqcr_cross_exam_round2(specs_by_ch[v_dis.lab_channel], mp, ce_payload, timeout_seconds=timeout_sec)
                return v2
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=len(dissenting) or 1) as pool:
            for v2 in pool.map(_r2, dissenting):
                if v2 is not None:
                    r2_verdicts.append(v2)
        (eng_dir / "r2_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        by_ch = {v.lab_channel: v for v in r1_verdicts}
        for v2 in r2_verdicts:
            by_ch[v2.lab_channel] = v2
        final_verdicts = list(by_ch.values())
        decision = route_three_lab_verdicts(final_verdicts) if len(final_verdicts) == 3 else decision

    status = decision.status if decision else "IN_BLIND_REVIEW"
    _persist_packet_and_verdicts(
        packet_id=packet_id,
        detector_id="d10_co_located_hybrids_and_vendor_self_dealing",
        award_identifier=f"D10_V18_URC_PN509:{EDGEMOOR_ADDR}",
        constant_dollars=Decimal(str(round(exposure, 2))),
        manifest_json=manifest.model_dump_json(),
        artifact_sha256s=[b_sha, s_sha],
        status=status,
        verdicts=r1_verdicts + r2_verdicts,
    )

    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    dpath = DOSSIERS_DIR / f"v18_4885_edgemoor_urc_pn509_{packet_id[:8]}.md"
    md = [
        "# v1.8 Hydrated ERISA PN 509 Audit: `4885 EDGEMOOR LN APT 606` (`URC LLC 52-0939806` + `CHS 52-0887367`)",
        "",
        f"- **Packet ID:** `{packet_id}` | **Exposure (2026 USD):** `${exposure:,.2f}` | **Final Status:** `{status}` (`{len(decision.confirming_labs) if decision else 0}/3` confirmed)",
        f"- **Recovered EBSA Form 5500 Filings (`52-0939806`, PY2019–2024):** `{len(urc_dol)}` rows (`PN 509`: `UNIVERSITY RESEARCH CO., LLC-CENTER FOR HUMAN SERVICES`, `Part I Box A = 2` Single-Employer Plan)",
        "",
        "## Round 1 Verdicts",
    ]
    for v in r1_verdicts:
        md.extend([f"### `{v.lab_channel}` — `{v.verdict_label}` (conf `{v.entity_identity_confidence:.2f}`)", "", v.summary_note, ""])
    if r2_verdicts:
        md.append("## Round 2 EQCR Cross-Examination Verdicts")
        for v in r2_verdicts:
            md.extend([f"### `{v.lab_channel}` (R2) — `{v.verdict_label}` (conf `{v.entity_identity_confidence:.2f}`)", "", v.summary_note, ""])
    dpath.write_text("\n".join(md), encoding="utf-8")

    return {
        "packet_id": packet_id,
        "status": status,
        "urc_dol_filings_count": len(urc_dol),
        "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
        "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
        "final_verdicts": {v.lab_channel: v.verdict_label for v in final_verdicts},
        "dossier_path": str(dpath),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "errors": r1_errors,
    }


def _check_atomic_citation(v: VerdictJSON) -> bool:
    blob = " ".join([c.locator + " " + c.excerpt for c in v.citations] + [v.summary_note])
    return bool(_ATOMIC_CITE_RE.search(blob))


def _build_m3_triangle_blind_evidence(
    grantor_ein: str,
    grantee_ein: str,
    label: str,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Assemble atomic 40 KB M3 grantor/grantee 990 Part IX + Schedule I + Part VII-A panel."""
    core_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_core.parquet"
    si_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_schedules_i.parquet"
    p7a_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_schedules_part7.parquet"
    sr_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_schedules_r.parquet"
    tri_p = PARQUET_DIR / "detector_leads" / "closed_flow_triangles.parquet"

    with memory_duckdb() as conn:
        def _core_panel(ein: str) -> tuple[str, list[dict[str, Any]]]:
            rows = conn.execute(
                f"""
                SELECT tax_year, tax_period_begin, tax_period_end, name_norm,
                       ROUND(COALESCE(total_revenue, 0.0), 2),
                       ROUND(COALESCE(total_expenses_part_ix, 0.0), 2),
                       ROUND(COALESCE(program_expenses, 0.0), 2),
                       ROUND(COALESCE(mgmt_general_expenses, 0.0), 2),
                       ROUND(COALESCE(fundraising_expenses, 0.0), 2),
                       ROUND(COALESCE(other_fees_part_ix_11g, 0.0), 2),
                       CASE WHEN has_schedule_r_xml THEN 1 ELSE 0 END,
                       CASE WHEN TRY_CAST(tax_period_begin AS DATE) IS NOT NULL AND TRY_CAST(tax_period_end AS DATE) IS NOT NULL
                            THEN GREATEST(1, CAST(ROUND(DATEDIFF('day', TRY_CAST(tax_period_begin AS DATE), TRY_CAST(tax_period_end AS DATE)) / 30.4375) AS INTEGER))
                            ELSE NULL END AS period_months
                FROM read_parquet('{str(core_glob).replace("'", "''")}', union_by_name=true)
                WHERE ein = ? AND tax_year >= 2018
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY tax_year, COALESCE(CAST(tax_period_end AS VARCHAR), '')
                    ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC, COALESCE(object_id, '') DESC
                ) = 1
                ORDER BY tax_year DESC, tax_period_end DESC NULLS LAST
                LIMIT 10
                """,
                [ein],
            ).fetchall()
            nm = str(rows[0][3]) if rows and rows[0][3] else ein
            yr_counts: dict[int, int] = {}
            for r in rows:
                yr_counts[int(r[0])] = yr_counts.get(int(r[0]), 0) + 1
            panel = []
            for idx_r, r in enumerate(rows, start=1):
                ty = int(r[0])
                tpe = str(r[2] or "")
                rid = f"TY_{ty}_{tpe.replace('-', '')}" if (yr_counts.get(ty, 0) > 1 and tpe) else (f"TY_{ty}_{idx_r}" if yr_counts.get(ty, 0) > 1 else f"TY_{ty}")
                exp_v = float(r[5])
                pm = int(r[11]) if r[11] is not None else None
                panel.append(
                    {
                        "row_id": rid,
                        "tax_year": ty,
                        "tax_period_end": tpe,
                        "period_months": pm,
                        "is_short_period_return": bool(pm is not None and pm < 10),
                        "revenue_usd": float(r[4]),
                        "expenses_usd": exp_v,
                        "program_expenses_usd": float(r[6]),
                        "mgmt_general_usd": float(r[7]),
                        "fundraising_usd": float(r[8]),
                        "line_11g_usd": float(r[9]),
                        "mg_ratio_pct": round((float(r[7]) / exp_v * 100.0) if exp_v > 0 else 0.0, 2),
                        "has_schedule_r_xml": bool(r[10]),
                    }
                )
            return nm, panel

        grantor_name, grantor_panel = _core_panel(grantor_ein)
        grantee_name, grantee_panel = _core_panel(grantee_ein)

        sched_i_rows = conn.execute(
            f"""
            SELECT tax_year, ROUND(SUM(COALESCE(cash_grant_amt, 0.0)), 2),
                   ROUND(SUM(COALESCE(noncash_assist_amt, 0.0)), 2),
                   ANY_VALUE(purpose_txt)
            FROM read_parquet('{str(si_glob).replace("'", "''")}', union_by_name=true)
            WHERE ein = ? AND LPAD(REGEXP_REPLACE(COALESCE(recipient_ein, ''), '[^0-9]', '', 'g'), 9, '0') = ?
            GROUP BY 1 ORDER BY 1 DESC
            """,
            [grantor_ein, grantee_ein],
        ).fetchall()

        shared_p7a = conn.execute(
            f"""
            WITH g1 AS (
                SELECT person_name_norm, tax_year, ANY_VALUE(title) AS title,
                       MAX(COALESCE(reportable_comp_org, 0.0)) AS comp_org,
                       MAX(COALESCE(reportable_comp_related, 0.0)) AS comp_rltd,
                       MAX(COALESCE(avg_hours_per_week, 0.0)) AS hrs
                FROM read_parquet('{str(p7a_glob).replace("'", "''")}', union_by_name=true)
                WHERE ein = ? AND person_name_norm IS NOT NULL
                GROUP BY 1, 2
            ),
            g2 AS (
                SELECT person_name_norm, tax_year, ANY_VALUE(title) AS title,
                       MAX(COALESCE(reportable_comp_org, 0.0)) AS comp_org,
                       MAX(COALESCE(reportable_comp_related, 0.0)) AS comp_rltd,
                       MAX(COALESCE(avg_hours_per_week, 0.0)) AS hrs
                FROM read_parquet('{str(p7a_glob).replace("'", "''")}', union_by_name=true)
                WHERE ein = ? AND person_name_norm IS NOT NULL
                GROUP BY 1, 2
            ),
            shared_names AS (
                SELECT DISTINCT g1.person_name_norm FROM g1 INNER JOIN g2 ON g1.person_name_norm = g2.person_name_norm
            )
            SELECT 'GRANTOR' AS side, g1.person_name_norm, g1.tax_year, g1.title, g1.comp_org, g1.comp_rltd, g1.hrs
            FROM g1 INNER JOIN shared_names s ON g1.person_name_norm = s.person_name_norm
            UNION ALL
            SELECT 'GRANTEE' AS side, g2.person_name_norm, g2.tax_year, g2.title, g2.comp_org, g2.comp_rltd, g2.hrs
            FROM g2 INNER JOIN shared_names s ON g2.person_name_norm = s.person_name_norm
            ORDER BY 2, 3 DESC, 1
            LIMIT 40
            """,
            [grantor_ein, grantee_ein],
        ).fetchall()

        sr_cnt = int(
            conn.execute(
                f"""
                SELECT COUNT(*) FROM read_parquet('{str(sr_glob).replace("'", "''")}', union_by_name=true)
                WHERE (ein = ? AND related_ein = ?) OR (ein = ? AND related_ein = ?)
                """,
                [grantor_ein, grantee_ein, grantee_ein, grantor_ein],
            ).fetchone()[0]
        )

        tri = conn.execute(
            f"""
            SELECT expected_random_overlaps, chung_lu_surprise_bits, rev_exclusivity,
                   grantee_funding_dependency, grantee_mg_share, fiscal_sponsor_spinoff_likely
            FROM read_parquet('{str(tri_p).replace("'", "''")}')
            WHERE source_ein = ? AND target_id = ?
            ORDER BY triangle_weight DESC LIMIT 1
            """,
            [grantor_ein, grantee_ein],
        ).fetchone()

    total_grants = sum(float(r[1] or 0.0) + float(r[2] or 0.0) for r in sched_i_rows)
    full_yr_exp_vals = [
        float(p["expenses_usd"])
        for p in grantee_panel
        if float(p["expenses_usd"]) > 0 and not p.get("is_short_period_return")
    ]
    grantee_exp_vals = full_yr_exp_vals or [float(p["expenses_usd"]) for p in grantee_panel if float(p["expenses_usd"]) > 0]
    anchor_val = (sum(grantee_exp_vals) / len(grantee_exp_vals)) if grantee_exp_vals else max(total_grants, 1.0)
    anchor = Decimal(str(round(max(anchor_val, 1.0), 2)))

    evidence = {
        "audit_motif": "M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE",
        "grantor": {"org_name": grantor_name, "ein": grantor_ein, "annual_990_part_ix_panel": grantor_panel},
        "grantee": {"org_name": grantee_name, "ein": grantee_ein, "annual_990_part_ix_panel": grantee_panel},
        "schedule_r_mutual_disclosure_rows": sr_cnt,
        "atomic_schedule_i_grants_grantor_to_grantee": [
            {
                "row_id": f"GRANT_{idx+1:02d}_TY{int(r[0])}",
                "tax_year": int(r[0]),
                "cash_grant_usd": float(r[1] or 0.0),
                "noncash_assist_usd": float(r[2] or 0.0),
                "total_grant_usd": round(float(r[1] or 0.0) + float(r[2] or 0.0), 2),
                "purpose_txt": str(r[3] or "")[:240],
            }
            for idx, r in enumerate(sched_i_rows)
        ],
        "atomic_shared_officer_part7a_trajectories": [
            {
                "row_id": f"PART7_{idx+1:02d}_TY{int(r[2])}",
                "entity_side": r[0],
                "person_name": r[1],
                "tax_year": int(r[2]),
                "title": str(r[3] or "")[:80],
                "reportable_comp_org_usd": float(r[4] or 0.0),
                "reportable_comp_related_col_e_usd": float(r[5] or 0.0),
                "avg_hours_per_week": float(r[6] or 0.0),
            }
            for idx, r in enumerate(shared_p7a)
        ],
    }

    sensitive = [grantor_name, grantee_name, grantor_ein, grantee_ein] + sorted({str(r[1]) for r in shared_p7a if r[1]})
    prior = StatisticalPrior(
        archetype="US_501C3",
        magnitude_band="BAND_5M_75M" if anchor_val >= 5_000_000 else "BAND_1M_5M",
        scrutiny_index=2.0,
        orthogonal_families_observed=3,
        orthogonal_families_active=2,
        calibrated_surprise_bits=float(tri[1]) if tri else 10.0,
        scrutiny_discounted_score=3.5,
        archetype_bh_q_value=0.05,
        triangle_motif_type="M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE",
        expected_random_overlaps=float(tri[0]) if tri else 0.0001,
        chung_lu_surprise_bits=float(tri[1]) if tri else 10.0,
        reverse_exclusivity=float(tri[2]) if tri else 0.75,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return evidence, anchor, sensitive, prior


def run_v18_atomic_blind10_sweep(*, timeout_sec: float = 240.0) -> dict[str, Any]:
    """Run the 10-packet stratified atomic 40 KB `BLIND_COMMON_SIZE_100` 3-lab sweep."""
    rank_p = PARQUET_DIR / "detector_leads" / "entity_surprise_rankings.parquet"
    tri_p = PARQUET_DIR / "detector_leads" / "closed_flow_triangles.parquet"
    as_p = PARQUET_DIR / "normalized" / "awards_standalone.parquet"
    ac_p = PARQUET_DIR / "normalized" / "awards_child_orders.parquet"
    core_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_core.parquet"
    d02_p = PARQUET_DIR / "detector_leads" / "d02_termination_ledger_mismatch_leads.parquet"
    br_p = PARQUET_DIR / "normalized" / "bridge_doge_to_usaspending.parquet"
    iati_p = PARQUET_DIR / "iati" / "iati_transactions.parquet"
    f7_p = PARQUET_DIR / "detector_leads" / "d11_f7_entity_metrics.parquet"

    results: list[dict[str, Any]] = []
    import psycopg

    from common.config import DATABASE_URL

    completed_keys: set[str] = set()
    with psycopg.connect(DATABASE_URL) as _pg:
        for (aid,) in _pg.execute(
            """
            SELECT p.award_identifier
            FROM suspect_packets p
            JOIN model_verdicts v ON p.packet_id = v.packet_id
            WHERE p.detector_id IN ('v18_atomic_blind_surprise', 'v18_atomic_blind_m3_triangle')
            GROUP BY 1 HAVING COUNT(*) >= 3
            """
        ).fetchall():
            completed_keys.add(str(aid))

    # Part A: 7 Entity Leads (3 Foreign/PIO + 4 Mid-Tier US_501C3/FOR_PROFIT)
    for cat, uei, label in BLIND10_ENTITY_TARGETS:
        if f"V18_BLIND:{uei}" in completed_keys:
            continue
        t0 = time.monotonic()
        with memory_duckdb() as conn:
            rec_row = conn.execute(
                f"""
                SELECT uei, ein, display_name, entity_class, magnitude_band,
                       oblig_const_2026_usd, enterprise_scale_usd, scrutiny_index,
                       orthogonal_families_observed, orthogonal_families_active,
                       calibrated_surprise_bits, s_score, archetype_bh_q_value, family_pvalues_json
                FROM read_parquet('{str(rank_p).replace("'", "''")}')
                WHERE uei = ? LIMIT 1
                """,
                [uei],
            ).fetchone()
            if not rec_row:
                continue
            (
                _, ein, name, eclass, band, oblig_26, ent_scale, scrutiny,
                f_obs, f_act, bits, s_score, bh_q, fp_json,
            ) = rec_row

            awd_rows = conn.execute(
                f"""
                SELECT award_kind, awarding_agency_code, COUNT(*) AS cnt,
                       ROUND(SUM(CAST(net_obligated_const_2026 AS DOUBLE)), 2) AS oblig_2026,
                       ROUND(SUM(CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE)), 2) AS outlay_usd
                FROM (
                    SELECT recipient_uei, award_kind, awarding_agency_code, net_obligated_const_2026, effective_outlay_usd
                    FROM read_parquet('{str(as_p).replace("'", "''")}') WHERE UPPER(TRIM(recipient_uei)) = ?
                    UNION ALL
                    SELECT recipient_uei, award_kind, awarding_agency_code, net_obligated_const_2026, effective_outlay_usd
                    FROM read_parquet('{str(ac_p).replace("'", "''")}') WHERE UPPER(TRIM(recipient_uei)) = ?
                )
                GROUP BY 1, 2 ORDER BY 4 DESC
                """,
                [uei, uei],
            ).fetchall()

            atomic_awds = conn.execute(
                f"""
                SELECT generated_unique_award_id, award_kind, awarding_agency_code,
                       first_action_date, latest_action_date, extent_competed_code, outlay_status,
                       ROUND(CAST(net_obligated_const_2026 AS DOUBLE), 2) AS oblig_2026,
                       ROUND(CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE), 2) AS outlay_usd
                FROM (
                    SELECT generated_unique_award_id, recipient_uei, award_kind, awarding_agency_code,
                           first_action_date, latest_action_date, extent_competed_code, outlay_status,
                           net_obligated_const_2026, effective_outlay_usd
                    FROM read_parquet('{str(as_p).replace("'", "''")}') WHERE UPPER(TRIM(recipient_uei)) = ?
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei, award_kind, awarding_agency_code,
                           first_action_date, latest_action_date, extent_competed_code, outlay_status,
                           net_obligated_const_2026, effective_outlay_usd
                    FROM read_parquet('{str(ac_p).replace("'", "''")}') WHERE UPPER(TRIM(recipient_uei)) = ?
                )
                ORDER BY ABS(oblig_2026) DESC LIMIT 20
                """,
                [uei, uei],
            ).fetchall()

            d02_atomic = conn.execute(
                f"""
                SELECT l.award_identifier, l.status_flag, l.fiscal_year,
                       ROUND(CAST(l.constant_dollars AS DOUBLE), 2) AS var_usd,
                       l.evidence_json
                FROM read_parquet('{str(d02_p).replace("'", "''")}') l
                INNER JOIN read_parquet('{str(br_p).replace("'", "''")}') b ON l.award_identifier = b.generated_unique_award_id
                INNER JOIN (
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{str(as_p).replace("'", "''")}')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{str(ac_p).replace("'", "''")}')
                ) a ON b.generated_unique_award_id = a.generated_unique_award_id
                WHERE UPPER(TRIM(a.recipient_uei)) = ?
                ORDER BY ABS(var_usd) DESC LIMIT 15
                """,
                [uei],
            ).fetchall()

            irs_rows = (
                conn.execute(
                    f"""
                    SELECT tax_year, ROUND(MAX(total_revenue), 2), ROUND(MAX(total_expenses_part_ix), 2),
                           ROUND(MAX(mgmt_general_expenses), 2), ROUND(MAX(other_fees_part_ix_11g), 2),
                           ROUND(MAX(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0))), 2)
                    FROM read_parquet('{str(core_glob).replace("'", "''")}', union_by_name=true)
                    WHERE ein = ? AND tax_year >= 2016
                    GROUP BY 1 ORDER BY 1 DESC LIMIT 10
                    """,
                    [ein],
                ).fetchall()
                if ein
                else []
            )

            f7_row = conn.execute(
                f"SELECT iati_org_ref, raw_onion_share, pooled_proc_share, onion_share, ocha_residual_parked_usd, reporting_gap_ratio, non_reporter_flag FROM read_parquet('{str(f7_p).replace(chr(39), chr(39)*2)}') WHERE uei = ?",
                [uei],
            ).fetchone() if f7_p.exists() else None

            iati_peer_panel: list[dict[str, Any]] = []
            if f7_row and f7_row[0] and iati_p.exists():
                for idx_r, ir in enumerate(
                    conn.execute(
                        f"""
                        SELECT COALESCE(receiver_org_canon_ref, 'UNATTRIBUTED') AS recv,
                               txn_type_code, COUNT(*) AS cnt, ROUND(SUM(GREATEST(value_amount, 0)), 2) AS amt
                        FROM read_parquet('{str(iati_p).replace("'", "''")}')
                        WHERE reporting_org_canon_ref = ? AND txn_type_code IN ('3', '4') AND COALESCE(txn_year, 2020) BETWEEN 2016 AND 2025
                        GROUP BY 1, 2 ORDER BY 4 DESC LIMIT 12
                        """,
                        [str(f7_row[0])],
                    ).fetchall()
                ):
                    iati_peer_panel.append(
                        {
                            "row_id": f"RECEIVER_{idx_r+1:02d}",
                            "org_name": str(ir[0]),
                            "txn_type_code": str(ir[1]),
                            "txn_count": int(ir[2]),
                            "disbursed_amount_usd": float(ir[3] or 0.0),
                        }
                    )

            tri_rows = conn.execute(
                f"""
                SELECT motif_type, bridge_node, target_name, flow_usd, expected_random_overlaps,
                       chung_lu_surprise_bits, rev_exclusivity, temporal_status
                FROM read_parquet('{str(tri_p).replace("'", "''")}')
                WHERE source_id = ? OR (? IS NOT NULL AND source_ein = ?)
                ORDER BY triangle_weight DESC LIMIT 5
                """,
                [uei, ein, ein],
            ).fetchall()

        tot_oblig = sum(float(r[3] or 0.0) for r in awd_rows)
        tot_outlay = sum(float(r[4] or 0.0) for r in awd_rows)
        rem_oblig = round(tot_oblig - sum(float(r[7] or 0.0) for r in atomic_awds), 2)
        rem_outlay = round(tot_outlay - sum(float(r[8] or 0.0) for r in atomic_awds), 2)
        atomic_awards_list = [
            {
                "row_id": f"AWARD_{i+1:02d}",
                "generated_unique_award_id": r[0],
                "kind": r[1],
                "agency": r[2],
                "first_action_date": str(r[3] or ""),
                "latest_action_date": str(r[4] or ""),
                "extent_competed_code": str(r[5] or ""),
                "outlay_status": str(r[6] or ""),
                "oblig_2026_usd": float(r[7] or 0.0),
                "outlay_usd": float(r[8] or 0.0),
            }
            for i, r in enumerate(atomic_awds)
        ]
        if abs(rem_oblig) > 0.01 or abs(rem_outlay) > 0.01:
            atomic_awards_list.append(
                {
                    "row_id": "OTHER_AGGREGATE_REMAINDER",
                    "generated_unique_award_id": None,
                    "kind": "remainder",
                    "agency": "ALL",
                    "first_action_date": "",
                    "latest_action_date": "",
                    "extent_competed_code": "",
                    "outlay_status": "AGGREGATED",
                    "oblig_2026_usd": rem_oblig,
                    "outlay_usd": rem_outlay,
                }
            )

        anchor = Decimal(str(round(max(float(oblig_26), 1.0), 2)))
        evidence = {
            "category": cat,
            "org_name": name,
            "uei": uei,
            "ein": ein,
            "entity_class": eclass,
            "oblig_const_2026_usd": float(oblig_26),
            "award_summary": [
                {"kind": r[0], "agency": r[1], "count": int(r[2]), "oblig_2026_usd": float(r[3] or 0.0), "outlay_usd": float(r[4] or 0.0)}
                for r in awd_rows
            ],
            "atomic_awards_top20_with_remainder": atomic_awards_list,
            "atomic_doge_receipts": [
                {
                    "row_id": f"DOGE_{i+1:02d}",
                    "award_identifier": r[0],
                    "flag": r[1],
                    "fiscal_year": int(r[2]) if r[2] else None,
                    "variance_usd": float(r[3] or 0.0),
                    "receipt_detail": (
                        {
                            k: v
                            for k, v in json.loads(r[4]).items()
                            if k
                            in (
                                "claimed_savings",
                                "claimed_value",
                                "net_obligated",
                                "cumulative_outlays",
                                "unliquidated_usd",
                                "deleted_date",
                                "latest_action_date",
                                "pop_end_date",
                            )
                        }
                        if r[4] and str(r[4]).strip().startswith("{")
                        else {}
                    ),
                }
                for i, r in enumerate(d02_atomic)
            ],
            "irs990_annual_panel": [
                {"row_id": f"TY_{int(r[0])}", "tax_year": int(r[0]), "revenue_usd": float(r[1] or 0.0), "expenses_usd": float(r[2] or 0.0), "mgmt_usd": float(r[3] or 0.0), "line_11g_usd": float(r[4] or 0.0), "sched_f_usd": float(r[5] or 0.0)}
                for r in irs_rows
            ],
            "iati_pio_onion_panel": iati_peer_panel,
            "f7_iati_summary": (
                {
                    "raw_onion_share": float(f7_row[1]),
                    "pooled_proc_share": float(f7_row[2]),
                    "net_onion_share": float(f7_row[3]),
                    "ocha_residual_parked_usd": float(f7_row[4]),
                    "reporting_gap_ratio": float(f7_row[5]),
                    "non_reporter_flag": bool(f7_row[6]),
                }
                if f7_row
                else None
            ),
            "closed_flow_triangles": [
                {"row_id": f"TRIANGLE_{i+1:02d}", "motif_type": r[0], "person_name": r[1], "org_name": r[2], "flow_usd": float(r[3] or 0.0), "expected_random_overlaps": float(r[4] or 0.0), "chung_lu_surprise_bits": float(r[5] or 0.0), "temporal_status": r[7]}
                for i, r in enumerate(tri_rows)
            ],
            "family_pvalues": json.loads(fp_json),
        }

        e_sha, e_path = save_content_addressed((json.dumps(evidence, indent=2) + "\n").encode("utf-8"), ".json")
        s_sha, s_path = save_content_addressed(f"-- Reproducible DuckDB verification for {uei}\nSELECT '{uei}';\n".encode(), ".sql")
        packet_id = str(uuid.uuid4())
        canon_manifest = compile_suspect_packet(
            detector_id="v18_atomic_blind_surprise",
            ledger_slice={"category": cat, "org_name": name, "uei": uei, "ein": ein, "oblig_2026_usd": float(oblig_26)},
            artifact_specs=[
                (e_path, "application/json", "atomic_entity_evidence"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V18_BLIND:{uei}",
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v18_blind_{uei}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

        prior = StatisticalPrior(
            archetype=str(eclass),
            magnitude_band=band,
            scrutiny_index=float(scrutiny),
            orthogonal_families_observed=int(f_obs),
            orthogonal_families_active=int(f_act),
            calibrated_surprise_bits=float(bits),
            scrutiny_discounted_score=float(s_score),
            archetype_bh_q_value=float(bh_q),
            triangle_motif_type=str(tri_rows[0][0]) if tri_rows else None,
            expected_random_overlaps=float(tri_rows[0][4]) if tri_rows else None,
            chung_lu_surprise_bits=float(tri_rows[0][5]) if tri_rows else None,
            reverse_exclusivity=float(tri_rows[0][6]) if tri_rows else None,
            temporal_status=tri_rows[0][7] if tri_rows else "NOT_APPLICABLE",
        )
        sensitive = [name, label, uei] + ([str(ein)] if ein else [])
        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="TOTAL_CAREER_OBLIGATIONS_CONST_2026 = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
        )

        verdicts, errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(json.dumps([v.model_dump(mode="json") for v in verdicts], indent=2) + "\n", encoding="utf-8")
        decision = route_three_lab_verdicts(verdicts) if len(verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        rehydrated = rehydrate_locked_verdicts(verdicts, tmap_p) if verdicts else []
        rh_by_lab = {r["lab_channel"]: r for r in rehydrated}
        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v18_atomic_blind_surprise",
            award_identifier=f"V18_BLIND:{uei}",
            constant_dollars=anchor,
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[e_sha, s_sha],
            status=status,
            verdicts=verdicts,
            rehydrated_by_lab=rh_by_lab,
        )
        results.append(
            {
                "category": cat,
                "label": label,
                "key": uei,
                "oblig_2026_m": round(float(oblig_26) / 1e6, 2),
                "status": status,
                "verdicts": {v.lab_channel: v.verdict_label for v in verdicts},
                "value_units": {v.lab_channel: v.value_unit for v in verdicts},
                "atomic_citations_ok": {v.lab_channel: _check_atomic_citation(v) for v in verdicts},
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": errors,
            }
        )

    # Part B: 3 M3 Dual-Pay Triangles (including Benetech -> Technology Matters spin-off control!)
    for tag, g_ein, r_ein, label in BLIND10_M3_TARGETS:
        if f"V18_M3:{g_ein}->{r_ein}" in completed_keys:
            continue
        t0 = time.monotonic()
        evidence, anchor, sensitive, prior = _build_m3_triangle_blind_evidence(g_ein, r_ein, label)
        e_sha, e_path = save_content_addressed((json.dumps(evidence, indent=2) + "\n").encode("utf-8"), ".json")
        s_sha, s_path = save_content_addressed(f"-- Reproducible DuckDB verification for M3 {g_ein}->{r_ein}\nSELECT '{g_ein}', '{r_ein}';\n".encode(), ".sql")
        packet_id = str(uuid.uuid4())
        canon_manifest = compile_suspect_packet(
            detector_id="v18_atomic_blind_m3_triangle",
            ledger_slice={"tag": tag, "grantor_ein": g_ein, "grantee_ein": r_ein, "label": label},
            artifact_specs=[
                (e_path, "application/json", "atomic_m3_triangle_evidence"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=f"V18_M3:{g_ein}->{r_ein}",
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v18_blind_m3_{g_ein}_{r_ein}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="GRANTEE_MEAN_ANNUAL_EXPENSE = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
        )
        verdicts, errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(json.dumps([v.model_dump(mode="json") for v in verdicts], indent=2) + "\n", encoding="utf-8")
        decision = route_three_lab_verdicts(verdicts) if len(verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        rehydrated = rehydrate_locked_verdicts(verdicts, tmap_p) if verdicts else []
        rh_by_lab = {r["lab_channel"]: r for r in rehydrated}
        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v18_atomic_blind_m3_triangle",
            award_identifier=f"V18_M3:{g_ein}->{r_ein}",
            constant_dollars=anchor,
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[e_sha, s_sha],
            status=status,
            verdicts=verdicts,
            rehydrated_by_lab=rh_by_lab,
        )
        results.append(
            {
                "category": tag,
                "label": label,
                "key": f"{g_ein}->{r_ein}",
                "anchor_m": round(float(anchor) / 1e6, 2),
                "status": status,
                "verdicts": {v.lab_channel: v.verdict_label for v in verdicts},
                "value_units": {v.lab_channel: v.value_unit for v in verdicts},
                "atomic_citations_ok": {v.lab_channel: _check_atomic_citation(v) for v in verdicts},
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": errors,
            }
        )

    out_p = ENGAGEMENTS_DIR / "v18_atomic_blind10_sweep.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return {"packets_run": len(results), "report_path": str(out_p), "results": results}


def run_blind_eqcr_round2_for_splits(*, timeout_sec: float = 300.0) -> list[dict[str, Any]]:
    """Run Round-2 EQCR strictly INSIDE the BLIND_COMMON_SIZE_100 sandbox BEFORE unmasking.

    Finds every v1.8 blind packet whose Round-1 verdicts split (`1/3` or `2/3`), keeps `token_map.json`
    locked outside the worker sandbox, passes ONLY blinded `INDEX_100` flagged spans to dissenting labs,
    and re-hydrates to exact USD only AFTER Round-2 locks!
    """
    import psycopg

    from adjudicate.double_blind import BLIND_STAGE_DIR, PRIVATE_MAPS_DIR
    from common.config import DATABASE_URL

    specs_by_ch = {s.lab_channel: s for s in default_three_lab_specs()}
    r2_outcomes: list[dict[str, Any]] = []

    with psycopg.connect(DATABASE_URL) as conn:
        split_rows = conn.execute(
            """
            SELECT packet_id::text, detector_id, award_identifier, constant_dollars, status
            FROM suspect_packets
            WHERE detector_id IN ('v18_atomic_blind_surprise', 'v18_atomic_blind_m3_triangle')
              AND status = 'CROSS_EXAM'
            ORDER BY created_at ASC
            """
        ).fetchall()

    for pid, det_id, award_id, const_usd, _st in split_rows:
        tmap_p = PRIVATE_MAPS_DIR / f"{pid}.token_map.json"
        if not tmap_p.exists():
            continue
        tmap = json.loads(tmap_p.read_text(encoding="utf-8"))
        blind_pid = str(tmap["blind_packet_id"])
        blind_mp = BLIND_STAGE_DIR / blind_pid / "blind_manifest.json"
        if not blind_mp.exists():
            continue

        # Locate saved Round-1 blind verdicts (strictly INDEX_100, un-rehydrated!)
        eng_matches = list(ENGAGEMENTS_DIR.glob(f"v18_blind_*_{pid[:8]}"))
        if not eng_matches or not (eng_matches[0] / "r1_verdicts.json").exists():
            continue
        eng_dir = eng_matches[0]
        r1_raw = json.loads((eng_dir / "r1_verdicts.json").read_text(encoding="utf-8"))
        r1_verdicts = [VerdictJSON.model_validate(x) for x in r1_raw]
        if len(r1_verdicts) != 3:
            continue

        confirming = [v for v in r1_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
        dissenting = [v for v in r1_verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
        if not confirming or not dissenting:
            continue

        ce_payload = {
            "packet_mode": "BLIND_COMMON_SIZE_100",
            "strict_blinding_notice": (
                "Remain strictly in BLIND_COMMON_SIZE_100 mode (value_unit='INDEX_100'). Do NOT guess entity names "
                "or convert to USD; evaluate strictly on the common-sized atomic rows and flagged spans below."
            ),
            "round1_status": "CROSS_EXAM",
            "confirming_labs": [
                {
                    "lab": v.lab_channel,
                    "verdict": v.verdict_label,
                    "value_unit": v.value_unit,
                    "inflow_idx": str(v.recomputed_inflow_usd),
                    "outflow_idx": str(v.recomputed_outflow_usd),
                    "delta_idx": str(v.recomputed_delta_usd),
                    "summary": v.summary_note[:900],
                    "citations": [c.model_dump() for c in v.citations[:4]],
                }
                for v in confirming
            ],
        }

        def _one_r2(
            v_dis: VerdictJSON,
            _mp: Path = blind_mp,
            _ce: dict[str, Any] = ce_payload,
        ) -> tuple[str, VerdictJSON | None, str | None]:
            try:
                v2, _ = run_eqcr_cross_exam_round2(
                    specs_by_ch[v_dis.lab_channel],
                    _mp,
                    _ce,
                    timeout_seconds=timeout_sec,
                )
                return v_dis.lab_channel, v2, None
            except Exception as exc:
                return v_dis.lab_channel, None, f"{type(exc).__name__}: {exc}"

        r2_verdicts: list[VerdictJSON] = []
        r2_errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=len(dissenting)) as pool:
            for ch, v2, err in pool.map(_one_r2, dissenting):
                if v2 is not None:
                    r2_verdicts.append(v2)
                elif err:
                    r2_errors[ch] = err

        if not r2_verdicts:
            continue
        (eng_dir / "r2_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        by_ch = {v.lab_channel: v for v in r1_verdicts}
        for v2 in r2_verdicts:
            by_ch[v2.lab_channel] = v2
        final_verdicts = list(by_ch.values())
        decision = route_three_lab_verdicts(final_verdicts)
        rehydrated = rehydrate_locked_verdicts(r2_verdicts, tmap_p)
        rh_by_lab = {r["lab_channel"]: r for r in rehydrated}

        _persist_packet_and_verdicts(
            packet_id=pid,
            detector_id=det_id,
            award_identifier=award_id,
            constant_dollars=Decimal(str(const_usd)),
            manifest_json=(eng_dir / "canon_manifest.json").read_text(encoding="utf-8"),
            artifact_sha256s=[],
            status=decision.status,
            verdicts=r2_verdicts,
            rehydrated_by_lab=rh_by_lab,
        )
        r2_outcomes.append(
            {
                "award_identifier": award_id,
                "packet_id": pid,
                "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
                "final_status": decision.status,
                "final_verdicts": {v.lab_channel: v.verdict_label for v in final_verdicts},
                "r2_errors": r2_errors,
            }
        )
    out_p = ENGAGEMENTS_DIR / "v18_blind_eqcr_r2_results.json"
    out_p.write_text(json.dumps(r2_outcomes, indent=2) + "\n", encoding="utf-8")
    return r2_outcomes


PRE_PATCH_LEAK_UEIS = (
    "ZJWECNLJF6H3",  # ACCESS TO HEALTH ZAMBIA
    "YWKQZ1GB26W1",  # GAVI ALLIANCE
    "T6RDLXQHB951",  # PARTNERSGLOBAL (also Neon timeout)
    "DWBMDHP3K721",  # VERNONBURG GROUP LLC
    "FNYSF7X4ELS5",  # SUMMIT CONSULTING LLC
)


def repair_prepatch_and_finish_neon(*, timeout_sec: float = 240.0) -> dict[str, Any]:
    """Delete pre-patch unscaled-DOGE-excerpt blind packets, re-run cleanly post-patch, and complete Neon on NCF M3."""
    import psycopg

    from adjudicate.double_blind import BLIND_STAGE_DIR, PRIVATE_MAPS_DIR
    from common.config import DATABASE_URL

    # 1) Complete #ngo-usaid-neon on clean M3 packet V18_M3:581493949->472747065 (NCF -> CLIA) if still missing Neon
    ncf_note: dict[str, Any] = {"status": "already_complete"}
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            """
            SELECT sp.packet_id::text, sp.constant_dollars
            FROM suspect_packets sp
            WHERE sp.detector_id = 'v18_atomic_blind_m3_triangle'
              AND sp.award_identifier = 'V18_M3:581493949->472747065'
            ORDER BY sp.created_at DESC LIMIT 1
            """
        ).fetchone()
    if row:
        ncf_pid, ncf_usd = row
        tmap_p = PRIVATE_MAPS_DIR / f"{ncf_pid}.token_map.json"
        eng_matches = list(ENGAGEMENTS_DIR.glob(f"v18_blind_m3_581493949_472747065_{ncf_pid[:8]}"))
        if tmap_p.exists() and eng_matches:
            eng_dir = eng_matches[0]
            r1_p = eng_dir / "r1_verdicts.json"
            r1_verdicts = [VerdictJSON.model_validate(x) for x in json.loads(r1_p.read_text(encoding="utf-8"))]
            have_labs = {v.lab_channel for v in r1_verdicts}
            if "#ngo-usaid-neon" not in have_labs:
                tmap = json.loads(tmap_p.read_text(encoding="utf-8"))
                blind_mp = BLIND_STAGE_DIR / str(tmap["blind_packet_id"]) / "blind_manifest.json"
                neon_spec = next(s for s in default_three_lab_specs() if s.lab_channel == "#ngo-usaid-neon")
                v_neon, _ = run_blind_packet_review(neon_spec, blind_mp, timeout_seconds=timeout_sec)
                r1_verdicts.append(v_neon)
                r1_p.write_text(json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8")
                decision = route_three_lab_verdicts(r1_verdicts)
                rh_neon = rehydrate_locked_verdicts([v_neon], tmap_p)
                _persist_packet_and_verdicts(
                    packet_id=ncf_pid,
                    detector_id="v18_atomic_blind_m3_triangle",
                    award_identifier="V18_M3:581493949->472747065",
                    constant_dollars=Decimal(str(ncf_usd)),
                    manifest_json=(eng_dir / "canon_manifest.json").read_text(encoding="utf-8"),
                    artifact_sha256s=[],
                    status=decision.status,
                    verdicts=[v_neon],
                    rehydrated_by_lab={r["lab_channel"]: r for r in rh_neon},
                )
                ncf_note = {
                    "packet_id": ncf_pid,
                    "neon_verdict": v_neon.verdict_label,
                    "final_status": decision.status,
                    "verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                }

    # 2) Purge pre-patch unscaled-excerpt rows for the 5 affected UEIs so sweep re-runs them cleanly post-patch
    purge_aids = [f"V18_BLIND:{u}" for u in PRE_PATCH_LEAK_UEIS]
    with psycopg.connect(DATABASE_URL) as conn:
        old_pids = [
            r[0]
            for r in conn.execute(
                """
                SELECT packet_id::text FROM suspect_packets
                WHERE detector_id = 'v18_atomic_blind_surprise'
                  AND award_identifier = ANY(%s)
                """,
                (purge_aids,),
            ).fetchall()
        ]
        if old_pids:
            conn.execute("DELETE FROM model_verdicts WHERE packet_id::text = ANY(%s)", (old_pids,))
            conn.execute("DELETE FROM suspect_packets WHERE packet_id::text = ANY(%s)", (old_pids,))
            conn.commit()

    rerun = run_v18_atomic_blind10_sweep(timeout_sec=timeout_sec)
    return {"ncf_neon_completion": ncf_note, "purged_prepatch_packets": len(old_pids), "post_patch_rerun": rerun}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="v18-sweeps")
    parser.add_argument(
        "--mode",
        choices=("edgemoor", "blind10", "repair_clean", "blind_eqcr", "all"),
        default="all",
    )
    args = parser.parse_args(argv)
    out: dict[str, Any] = {}
    if args.mode in ("edgemoor", "all"):
        out["edgemoor_urc_pn509"] = run_edgemoor_urc_pn509_engagement()
    if args.mode in ("blind10", "all"):
        out["blind10"] = run_v18_atomic_blind10_sweep()
    if args.mode == "repair_clean":
        out["repair_clean"] = repair_prepatch_and_finish_neon()
    if args.mode == "blind_eqcr":
        out["blind_eqcr_r2"] = run_blind_eqcr_round2_for_splits()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
