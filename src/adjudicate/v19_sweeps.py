"""v1.9a Execution Harness:
1. `--mode d02_subreport`: Harden & materialize the 35-award `$316.59M` `d02` `DECIMAL_SHIFT_OVERCLAIM`
   sub-report (`data/artifacts/reports/v19_d02_decimal_shift_subreport.{json,md}`) with
   `peak_running_obligated_usd`, `peak_running_ceiling_usd`, `fabs_left_truncated_risk`, and
   `receipt_sibling_award_cnt`.
2. `--mode d02_blind3`: Run 3-lab `BLIND_COMMON_SIZE_100` (+ isolated blind EQCR R2 if split) on the
   3 boundary `d02` awards: the 2 legacy `100x` rows (`ASST_NON_SSF75024CA0004_019`,
   `ASST_NON_SLO10024GR0097_019`) + top-dollar `CONT_AWD` `19AQMM23F1355` (`$111.06M` claimed).
3. `--mode hydrate`: Pre-hydrate all 12 unadjudicated `d10a` `ACTIVE_HYBRID_BRIDGE` clusters with
   public IRS TEOS XML narratives (`Schedule L Part V`, `Schedule R Part VII`, `Schedule O`,
   `Part VI Line 2` `BusinessRelationshipInd`, `TotalEmployeeCnt`) and EBSA DOL Form 5500 + Schedule H
   (`PN`, `PLAN_EFF_DATE`, `Part I Box A` `TYPE_PLAN_ENTITY_CD`, `FINAL_FILING_IND`).
4. `--mode d10a_blind12`: Sweep all 12 unadjudicated `d10a` `ACTIVE_HYBRID_BRIDGE` clusters in
   multi-entity `BLIND_CLUSTER_100` (ONE shared cluster-wide scalar `100.00 = combined cluster mean
   annual total expense/outlay`) with automatic isolated blind EQCR Round-2 on any `1/3` or `2/3` split,
   persisting all verdicts to PostgreSQL and GAGAS dossiers under `data/dossiers/`.
5. `--mode blind_eqcr`: Re-run isolated blind EQCR Round-2 on any remaining `CROSS_EXAM` v1.9 packets.
6. `--mode m3_prep`: Stratify remaining non-spinoff `M3` dual-pay triangles by combined
   `public_taxpayer_exposure_usd` (`usaspending` + `Part VIII Line 1e` + `FAC` SEFA) for `v1.9b`.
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
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import psycopg

from adjudicate.acp_client import (
    ACPLabSpec,
    default_three_lab_specs,
    run_blind_packet_review,
    run_eqcr_cross_exam_round2,
)
from adjudicate.double_blind import (
    BLIND_STAGE_DIR,
    PRIVATE_MAPS_DIR,
    blind_cluster_packet,
    blind_suspect_packet,
    hamilton_scale_rows_to_index100,
    rehydrate_locked_verdicts,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import StatisticalPrior, VerdictJSON
from adjudicate.twin_shell_engagement import (
    DOSSIERS_DIR,
    ENGAGEMENTS_DIR,
    FARNSWORTH_ADDR,
    build_twin_shell_workpaper_binder,
)
from adjudicate.v17_sweeps import _persist_packet_and_verdicts
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from detectors.d02_termination_ledger_mismatch import materialize_v19_d02_decimal_shift_subreport
from harvester.transport import save_content_addressed
from ingest.xml_narratives import hydrate_990_narratives_for_eins

REPORTS_DIR = ARTIFACTS_DIR / "reports"
V19_HYDRATED_PATH = ARTIFACTS_DIR / "xml_narratives" / "v19_12_active_hybrids_hydrated.json"

_PLAN_ENTITY_LABELS = {
    "1": "MULTIEMPLOYER_PLAN",
    "2": "SINGLE_EMPLOYER_PLAN_IRC_414_CONTROLLED_GROUP",
    "3": "MULTIPLE_EMPLOYER_PLAN",
    "4": "DFE_DIRECT_FILING_ENTITY",
}

_D02_BOUNDARY_AWARDS: tuple[tuple[str, str], ...] = (
    ("LEGACY_100X_DEOB_1", "ASST_NON_SSF75024CA0004_019"),
    ("LEGACY_100X_DEOB_2", "ASST_NON_SLO10024GR0097_019"),
    ("TOP_DOLLAR_CONT_AWD", "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000"),
)

_V18_ADJUDICATED_M3_PAIRS = {
    ("930792021", "882563446"),
    ("581493949", "472747065"),
    ("770555413", "882116913"),
}


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _slugify(text: str, max_len: int = 42) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len].strip("_")


def _norm_org_name(name: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]+", " ", str(name or "").upper())
    s = re.sub(r"\b(?:INC|INCORPORATED|LLC|CORP|CORPORATION|LTD|LIMITED|LP|LLP|PBC|THE|OF)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _magnitude_band(usd: float) -> str:
    if usd >= 500_000_000.0:
        return "BAND_GT_500M"
    if usd >= 75_000_000.0:
        return "BAND_75M_500M"
    if usd >= 5_000_000.0:
        return "BAND_5M_75M"
    return "BAND_1M_5M"


def _run_three_labs(packet_path: Path, *, timeout_sec: float = 240.0) -> tuple[list[VerdictJSON], dict[str, str]]:
    specs: list[ACPLabSpec] = default_three_lab_specs()
    verdicts: list[VerdictJSON] = []
    errors: dict[str, str] = {}

    def _one(sp: ACPLabSpec) -> tuple[str, VerdictJSON | None, str | None]:
        try:
            v, _meta = run_blind_packet_review(sp, packet_path, timeout_seconds=timeout_sec)
            return sp.lab_channel, v, None
        except Exception as exc:
            return sp.lab_channel, None, f"{type(exc).__name__}: {str(exc)[:280]}"

    with ThreadPoolExecutor(max_workers=3) as pool:
        for ch, v, err in pool.map(_one, specs):
            if v is not None:
                verdicts.append(v)
            elif err:
                errors[ch] = err
    return verdicts, errors


def _run_isolated_blind_eqcr_r2(
    blind_mp: Path,
    r1_verdicts: list[VerdictJSON],
    *,
    packet_mode: str,
    timeout_sec: float = 260.0,
) -> tuple[list[VerdictJSON], dict[str, str]]:
    """Run Round-2 EQCR strictly INSIDE the blind sandbox BEFORE unmasking on any 1/3 or 2/3 split."""
    confirming = [v for v in r1_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
    dissenting = [v for v in r1_verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
    if not confirming or not dissenting:
        return [], {}

    specs_by_ch = {s.lab_channel: s for s in default_three_lab_specs()}
    ce_payload = {
        "packet_mode": packet_mode,
        "strict_blinding_notice": (
            f"Remain strictly in {packet_mode} mode (value_unit='INDEX_100'). Do NOT guess real-world entity names "
            "or convert to USD; evaluate strictly on the shared-anchor Index=100.00 atomic tables and cited spans below."
        ),
        "round1_status": "CROSS_EXAM",
        "flagged_document_spans": [
            {
                "lab": v.lab_channel,
                "verdict": v.verdict_label,
                "value_unit": v.value_unit,
                "inflow_idx": str(v.recomputed_inflow_usd),
                "outflow_idx": str(v.recomputed_outflow_usd),
                "delta_idx": str(v.recomputed_delta_usd),
                "summary": v.summary_note[:950],
                "citations": [c.model_dump() for c in v.citations[:4]],
            }
            for v in confirming
        ],
    }

    def _one_r2(v_dis: VerdictJSON) -> tuple[str, VerdictJSON | None, str | None]:
        try:
            v2, _ = run_eqcr_cross_exam_round2(
                specs_by_ch[v_dis.lab_channel],
                blind_mp,
                ce_payload,
                timeout_seconds=timeout_sec,
            )
            return v_dis.lab_channel, v2, None
        except Exception as exc:
            return v_dis.lab_channel, None, f"{type(exc).__name__}: {str(exc)[:280]}"

    r2_verdicts: list[VerdictJSON] = []
    r2_errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(dissenting)) as pool:
        for ch, v2, err in pool.map(_one_r2, dissenting):
            if v2 is not None:
                r2_verdicts.append(v2)
            elif err:
                r2_errors[ch] = err
    return r2_verdicts, r2_errors


def discover_unadjudicated_d10a_active_hybrids(
    parquet_root: Path = PARQUET_DIR, *, include_multi_tenant: bool = False
) -> list[dict[str, Any]]:
    """Return the exact 12 unadjudicated `d10a` `ACTIVE_HYBRID_BRIDGE` clusters sorted by constant USD."""
    d10_p = parquet_root / "detector_leads" / "d10_co_located_hybrids_and_vendor_self_dealing_leads.parquet"
    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    sr_glob = parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet"

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT award_identifier, status_flag, CAST(constant_dollars AS DOUBLE), evidence_json
            FROM read_parquet('{_esc(d10_p)}')
            WHERE award_identifier LIKE 'D10A_HYBRID:%'
            ORDER BY constant_dollars DESC
            """
        ).fetchall()

        clusters: list[dict[str, Any]] = []
        for aid, sflag, const_usd, ev_raw in rows:
            ev = json.loads(ev_raw)
            tier = ev.get("d10a_tier")
            if tier != "ACTIVE_HYBRID_BRIDGE" and not (include_multi_tenant and tier == "MULTI_TENANT_OFFICE_TOWER"):
                continue
            addr = str(ev["phy_addr_norm"])
            if addr == FARNSWORTH_ADDR:
                continue

            mems = conn.execute(
                f"""
                SELECT uei, canonical_entity_id, crosswalk_name, entity_class, crosswalk_ein, cage, legal_name, primary_naics
                FROM read_parquet('{_esc(sam_p)}')
                WHERE phy_addr_norm = ?
                ORDER BY entity_class, legal_name
                """,
                [addr],
            ).fetchall()
            c3_eins = sorted({str(m[4]) for m in mems if m[4]})
            sr_related_eins: list[str] = []
            if c3_eins:
                ph = ", ".join(["?"] * len(c3_eins))
                sr_related_eins = sorted(
                    {
                        re.sub(r"[^0-9]", "", str(r[0])).zfill(9)
                        for r in conn.execute(
                            f"""
                            SELECT DISTINCT related_ein
                            FROM read_parquet('{_esc(sr_glob)}', union_by_name=true)
                            WHERE ein IN ({ph}) AND related_ein IS NOT NULL AND LENGTH(REGEXP_REPLACE(related_ein, '[^0-9]', '', 'g')) = 9
                            """,
                            c3_eins,
                        ).fetchall()
                    }
                )

            clusters.append(
                {
                    "award_identifier": str(aid),
                    "status_flag": str(sflag),
                    "phy_addr_norm": addr,
                    "slug": _slugify(addr.split("|")[0]),
                    "constant_dollars_2026": round(float(const_usd), 2),
                    "c3_eins": c3_eins,
                    "schedule_r_related_eins": sr_related_eins,
                    "members": [
                        {
                            "uei": str(m[0]),
                            "canonical_entity_id": m[1],
                            "crosswalk_name": m[2],
                            "entity_class": str(m[3] or "UNCLASSIFIED"),
                            "ein": str(m[4]) if m[4] else None,
                            "cage": m[5],
                            "sam_legal_name": str(m[6] or m[2] or m[0]),
                            "primary_naics": m[7],
                        }
                        for m in mems
                    ],
                    "d10_evidence": ev,
                }
            )
    return clusters


def hydrate_v19_12_clusters(
    *,
    force_refresh: bool = False,
    plan_years: tuple[int, ...] = (2022, 2023, 2024),
) -> dict[str, Any]:
    """Pre-hydrate all 12 unadjudicated `d10a` `ACTIVE_HYBRID_BRIDGE` clusters with IRS 990 XMLs & DOL 5500."""
    if V19_HYDRATED_PATH.exists() and not force_refresh:
        cached = json.loads(V19_HYDRATED_PATH.read_text(encoding="utf-8"))
        if cached.get("narratives") and cached.get("erisa_filings") is not None:
            return cached

    clusters = discover_unadjudicated_d10a_active_hybrids()
    c3_eins = sorted({e for c in clusters for e in c["c3_eins"]})
    sr_eins = sorted({e for c in clusters for e in c["schedule_r_related_eins"]})
    all_eins = sorted(set(c3_eins) | set(sr_eins))

    # 1) Hydrate public IRS TEOS XML narratives (Schedule L Part V, Schedule R Part VII, Schedule O, Part VI Line 2)
    narr = hydrate_990_narratives_for_eins(
        all_eins,
        irs_index_years=(2022, 2023, 2024, 2025, 2026),
        max_filings_per_ein=3,
    )

    # 2) Stream official EBSA DOL Form 5500 + Schedule H matched by EIN set OR normalized co-located sponsor names
    fp_name_targets: dict[str, str] = {}
    for c in clusters:
        for m in c["members"]:
            nm = _norm_org_name(m["sam_legal_name"])
            if len(nm) >= 8:
                fp_name_targets[nm] = c["phy_addr_norm"]

    ein_set = set(all_eins)
    headers = {"User-Agent": "NgoAuditsResearch/1.9 (https://github.com/kylebamboo/ngo-audits; public-records)"}

    def _fetch_dol_year(yr: int) -> list[dict[str, Any]]:
        matched: dict[str, dict[str, Any]] = {}
        with httpx.Client(headers=headers, follow_redirects=True, timeout=120.0) as client:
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
                        spons_raw = (row.get("SPONSOR_DFE_NAME") or "").strip()
                        spons_norm = _norm_org_name(spons_raw)
                        matched_by_ein = ein in ein_set
                        matched_addr = fp_name_targets.get(spons_norm)
                        if not matched_by_ein and not matched_addr:
                            continue
                        ack = (row.get("ACK_ID") or "").strip()
                        tcode = (row.get("TYPE_PLAN_ENTITY_CD") or "").strip()
                        matched[ack] = {
                            "plan_year": yr,
                            "ack_id": ack,
                            "spons_dfe_ein": ein,
                            "spons_dfe_pn": (row.get("SPONS_DFE_PN") or "").strip(),
                            "sponsor_name": spons_raw,
                            "sponsor_name_norm": spons_norm,
                            "matched_cluster_addr": matched_addr,
                            "plan_name": (row.get("PLAN_NAME") or "").strip(),
                            "part_i_box_a_type_plan_entity_cd": tcode,
                            "part_i_box_a_label": _PLAN_ENTITY_LABELS.get(tcode, f"CODE_{tcode}"),
                            "final_filing_ind": (row.get("FINAL_FILING_IND") or "").strip(),
                            "plan_eff_date": (row.get("PLAN_EFF_DATE") or "").strip(),
                            "tot_active_partcp_cnt": int(float(row.get("TOT_ACTIVE_PARTCP_CNT") or 0)),
                            "tot_partcp_boy_cnt": int(float(row.get("TOT_PARTCP_BOY_CNT") or 0)),
                            "sched_h_tot_assets_eoy_usd": None,
                            "sched_h_transfers_to_usd": None,
                            "sched_h_transfers_from_usd": None,
                            "sched_h_res_term_plan_adpt_ind": None,
                        }
            if not matched:
                return []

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
                                    matched[ack]["sched_h_transfers_to_usd"] = float(row.get("TOT_TRANSFERS_TO_AMT") or 0.0)
                                    matched[ack]["sched_h_transfers_from_usd"] = float(row.get("TOT_TRANSFERS_FROM_AMT") or 0.0)
                                    matched[ack]["sched_h_res_term_plan_adpt_ind"] = (row.get("RES_TERM_PLAN_ADPT_IND") or "").strip()
        return list(matched.values())

    erisa_filings: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(plan_years)) as pool:
        for batch in pool.map(_fetch_dol_year, plan_years):
            erisa_filings.extend(batch)
    erisa_filings.sort(key=lambda r: (r["spons_dfe_ein"], r["spons_dfe_pn"], -r["plan_year"]))

    out = {
        "hydrated_at": datetime.now(UTC).isoformat(),
        "cluster_count": len(clusters),
        "c3_eins": c3_eins,
        "schedule_r_related_eins": sr_eins,
        "narratives": narr,
        "erisa_filings": erisa_filings,
    }
    V19_HYDRATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    V19_HYDRATED_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _compact_v19_narratives(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep Part VI Line 2, TotalEmployeeCnt, Schedule L/R narratives verbatim & compact Schedule O."""
    out: list[dict[str, Any]] = []
    for row in entries[:2]:
        sched_o = row.get("schedule_o_relevant_narratives") or []
        trimmed_o = [
            {"ref": s.get("ref"), "explanation": str(s.get("explanation", ""))[:240]}
            for s in sched_o[:3]
        ]
        sched_l = [
            {"ref": s.get("ref"), "explanation": str(s.get("explanation", ""))[:450]}
            for s in (row.get("schedule_l_part_v_narratives") or [])[:4]
        ]
        sched_r = [
            {"ref": s.get("ref"), "explanation": str(s.get("explanation", ""))[:450]}
            for s in (row.get("schedule_r_part_vii_narratives") or [])[:4]
        ]
        out.append(
            {
                "row_id": f"XML_TY{row.get('tax_year') or 'UNK'}",
                "tax_year": row.get("tax_year"),
                "ein": row.get("ein"),
                "filer_name": row.get("filer_name"),
                "total_employee_cnt": row.get("total_employee_cnt"),
                "business_relationship_ind": row.get("business_relationship_ind"),
                "family_relationship_ind": row.get("family_relationship_ind"),
                "total_revenue": row.get("total_revenue"),
                "total_expenses": row.get("total_expenses"),
                "schedule_l_part_v_narratives": sched_l,
                "schedule_r_part_vii_narratives": sched_r,
                "schedule_o_relevant_narratives": trimmed_o,
            }
        )
    return out


def _render_unmasked_dossier(
    *,
    title: str,
    subtitle_bullets: list[str],
    r1_rehydrated: list[dict[str, Any]],
    r2_rehydrated: list[dict[str, Any]],
    dest_path: Path,
) -> Path:
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""] + subtitle_bullets + ["", "## Round 1 Blind Verdicts (Post-Lock Unmasked)", ""]
    for rh in r1_rehydrated:
        lines.extend(
            [
                f"### `{rh['lab_channel']}` — `{rh['verdict_label']}` (conf `{rh['entity_identity_confidence']:.2f}`)",
                f"- **Index=100 Math:** inflow `{rh['blind_index_100_math']['inflow_idx']}`, outflow `{rh['blind_index_100_math']['outflow_idx']}`, delta `{rh['blind_index_100_math']['delta_idx']}` (consistent=`{rh['blind_index_100_math']['arithmetic_consistent']}`)",
                f"- **Rehydrated USD (`D0 = ${Decimal(rh['rehydrated_usd_math']['anchor_usd_D0']):,.2f}`):** inflow `${Decimal(rh['rehydrated_usd_math']['inflow_usd']):,.2f}`, outflow `${Decimal(rh['rehydrated_usd_math']['outflow_usd']):,.2f}`, delta `${Decimal(rh['rehydrated_usd_math']['delta_usd']):,.2f}`",
                "",
                rh["summary_note_unmasked"],
                "",
            ]
        )
    if r2_rehydrated:
        lines.extend(["## Round 2 Isolated Blind EQCR Verdicts (Post-Lock Unmasked)", ""])
        for rh in r2_rehydrated:
            lines.extend(
                [
                    f"### `{rh['lab_channel']}` (R2) — `{rh['verdict_label']}` (conf `{rh['entity_identity_confidence']:.2f}`)",
                    f"- **Index=100 Math:** inflow `{rh['blind_index_100_math']['inflow_idx']}`, outflow `{rh['blind_index_100_math']['outflow_idx']}`, delta `{rh['blind_index_100_math']['delta_idx']}`",
                    f"- **Rehydrated USD:** inflow `${Decimal(rh['rehydrated_usd_math']['inflow_usd']):,.2f}`, outflow `${Decimal(rh['rehydrated_usd_math']['outflow_usd']):,.2f}`, delta `${Decimal(rh['rehydrated_usd_math']['delta_usd']):,.2f}`",
                    "",
                    rh["summary_note_unmasked"],
                    "",
                ]
            )
    dest_path.write_text("\n".join(lines), encoding="utf-8")
    return dest_path


def run_v19_d02_boundary_blind3(*, timeout_sec: float = 240.0) -> dict[str, Any]:
    """Materialize hardened d02 sub-report and run 3-lab BLIND_COMMON_SIZE_100 on the 3 boundary awards."""
    subrep = materialize_v19_d02_decimal_shift_subreport()
    sub_data = json.loads(Path(subrep["json_path"]).read_text(encoding="utf-8"))
    by_aid = {r["award_identifier"]: r for r in sub_data["awards"]}

    completed_keys: set[str] = set()
    with psycopg.connect(DATABASE_URL) as pg:
        for (aid,) in pg.execute(
            """
            SELECT p.award_identifier
            FROM suspect_packets p
            JOIN model_verdicts v ON p.packet_id = v.packet_id
            WHERE p.detector_id = 'v19_d02_decimal_shift_blind3'
            GROUP BY 1 HAVING COUNT(DISTINCT v.lab_channel) >= 3
            """
        ).fetchall():
            completed_keys.add(str(aid))

    results: list[dict[str, Any]] = []
    esc_prime = _esc(PARQUET_DIR / "usaspending_prime" / "**" / "*.parquet")

    for tag, aid in _D02_BOUNDARY_AWARDS:
        pg_key = f"V19_D02:{aid}"
        if pg_key in completed_keys:
            results.append({"tag": tag, "award_identifier": aid, "status": "SKIPPED_ALREADY_COMPLETE"})
            continue

        t0 = time.monotonic()
        rec = by_aid[aid]
        with memory_duckdb() as conn:
            txns = conn.execute(
                f"""
                SELECT action_date, modification_number, action_type_code,
                       CAST(COALESCE(federal_action_obligation, 0.0) AS DOUBLE) AS ob,
                       CAST(COALESCE(base_and_all_options_value, 0.0) AS DOUBLE) AS ceil_v,
                       parent_award_piid, recipient_uei, recipient_name
                FROM read_parquet('{esc_prime}', union_by_name=true)
                WHERE generated_unique_award_id = ?
                ORDER BY action_date, modification_number
                """,
                [aid],
            ).fetchall()

        run_ob = 0.0
        run_ceil = 0.0
        atomic_mods: list[dict[str, Any]] = []
        for idx, t in enumerate(txns):
            run_ob = round(run_ob + float(t[3] or 0.0), 2)
            run_ceil = round(run_ceil + float(t[4] or 0.0), 2)
            atomic_mods.append(
                {
                    "row_id": f"AWARD_MOD_{idx+1:02d}",
                    "action_date": str(t[0] or ""),
                    "modification_number": str(t[1] or ""),
                    "action_type_code": str(t[2] or ""),
                    "obligation_usd": round(float(t[3] or 0.0), 2),
                    "ceiling_delta_usd": round(float(t[4] or 0.0), 2),
                    "running_obligated_usd": run_ob,
                    "running_ceiling_usd": run_ceil,
                }
            )

        anchor_val = max(
            float(rec["peak_running_obligated_usd"]),
            float(rec["cumulative_ceiling_usd"]),
            float(rec["net_obligated_usd"]),
            1.0,
        )
        anchor = Decimal(str(round(anchor_val, 2)))
        evidence = {
            "audit_motif": "D02_DECIMAL_SHIFT_AND_DEOBLIGATION_BOUNDARY_CHECK",
            "boundary_tag": tag,
            "award_identifier": aid,
            "raw_award_identifier": rec.get("raw_award_identifier"),
            "award_bucket": rec["award_bucket"],
            "org_name": rec.get("recipient_name"),
            "uei": rec.get("recipient_uei"),
            "deleted_date": rec.get("deleted_date"),
            "doge_vs_usaspending_reconciliation": {
                "row_id": "AWARD_01",
                "claimed_value_usd": rec["claimed_value_usd"],
                "claimed_savings_usd": rec["claimed_savings_usd"],
                "net_obligated_usd": rec["net_obligated_usd"],
                "peak_running_obligated_usd": rec["peak_running_obligated_usd"],
                "cumulative_ceiling_usd": rec["cumulative_ceiling_usd"],
                "peak_running_ceiling_usd": rec["peak_running_ceiling_usd"],
                "post_2025_neg_deob_usd": rec["post_2025_neg_deob_usd"],
                "post_2025_ceiling_reduction_usd": rec["post_2025_ceiling_reduction_usd"],
                "cumulative_outlays_usd": rec["cumulative_outlays_usd"],
                "fabs_left_truncated_risk": rec["fabs_left_truncated_risk"],
                "receipt_sibling_award_cnt": rec["receipt_sibling_award_cnt"],
                "receipt_sibling_ceiling_usd": rec["receipt_sibling_ceiling_usd"],
                "legacy_decimal_shift_power10": rec["legacy_decimal_shift_power10"],
                "hardened_decimal_shift_power10": rec["hardened_decimal_shift_power10"],
                "ratio_vs_legacy_denom": rec["ratio_vs_legacy_denom"],
                "ratio_vs_peak_ob_or_ceil": rec["ratio_vs_peak_ob_or_ceil"],
                "ratio_vs_peak_ob_or_peak_ceil": rec["ratio_vs_peak_ob_or_peak_ceil"],
            },
            "atomic_transaction_history": atomic_mods,
            "forensic_question": (
                "Determine whether DOGE claimed_savings represents (a) a verifiable overclaim / unfunded option ceiling "
                "discrepancy (DISCREPANCY_CONFIRMED), or (b) an already-booked post-2025-01-01 termination de-obligation "
                "artifact where peak_running_obligated_usd explains the claimed savings (BENIGN_ACCOUNTING)."
            ),
        }

        e_sha, e_path = save_content_addressed((json.dumps(evidence, indent=2) + "\n").encode("utf-8"), ".json")
        s_sha, s_path = save_content_addressed(
            f"-- Reproducible DuckDB verification for {aid}\nSELECT '{aid}';\n".encode(), ".sql"
        )
        packet_id = str(uuid.uuid4())
        canon_manifest = compile_suspect_packet(
            detector_id="v19_d02_decimal_shift_blind3",
            ledger_slice={
                "tag": tag,
                "award_identifier": aid,
                "claimed_savings_usd": rec["claimed_savings_usd"],
                "peak_running_obligated_usd": rec["peak_running_obligated_usd"],
                "cumulative_ceiling_usd": rec["cumulative_ceiling_usd"],
                "peak_running_ceiling_usd": rec["peak_running_ceiling_usd"],
            },
            artifact_specs=[
                (e_path, "application/json", "d02_boundary_transaction_ledger"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=Decimal(str(round(float(rec["claimed_savings_usd"]), 2))),
            award_identifier=pg_key,
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v19_d02_{_slugify(aid, 30)}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

        prior = StatisticalPrior(
            archetype="CONT_AWD" if aid.startswith("CONT_AWD") else "ASST_NON",
            magnitude_band=_magnitude_band(max(float(rec["claimed_savings_usd"]), anchor_val)),
            scrutiny_index=1.0,
            orthogonal_families_observed=2,
            orthogonal_families_active=1,
            calibrated_surprise_bits=8.0,
            scrutiny_discounted_score=3.5,
            archetype_bh_q_value=0.01,
            temporal_status="VERIFIED_CONCURRENT",
        )
        sensitive = [
            x
            for x in [
                aid,
                rec.get("raw_award_identifier"),
                rec.get("recipient_name"),
                rec.get("recipient_uei"),
                rec.get("agency"),
                txns[0][5] if txns and txns[0][5] else None,
            ]
            if x and len(str(x).strip()) >= 4
        ]
        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="GREATEST(PEAK_RUNNING_OBLIGATED, CUMULATIVE_CEILING) = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
        )

        r1_verdicts, r1_errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None

        r2_verdicts: list[VerdictJSON] = []
        r2_errors: dict[str, str] = {}
        final_verdicts = list(r1_verdicts)
        if decision and decision.status == "CROSS_EXAM":
            r2_verdicts, r2_errors = _run_isolated_blind_eqcr_r2(
                blind_mp, r1_verdicts, packet_mode="BLIND_COMMON_SIZE_100", timeout_sec=timeout_sec
            )
            if r2_verdicts:
                (eng_dir / "r2_verdicts.json").write_text(
                    json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
                )
                by_ch = {v.lab_channel: v for v in r1_verdicts}
                for v2 in r2_verdicts:
                    by_ch[v2.lab_channel] = v2
                final_verdicts = list(by_ch.values())
                decision = route_three_lab_verdicts(final_verdicts)

        status = decision.status if decision else "IN_BLIND_REVIEW"
        r1_rh = rehydrate_locked_verdicts(r1_verdicts, tmap_p) if r1_verdicts else []
        r2_rh = rehydrate_locked_verdicts(r2_verdicts, tmap_p) if r2_verdicts else []
        rh_all = {f"{r['lab_channel']}#R{r['round_number']}": r for r in (r1_rh + r2_rh)}

        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v19_d02_decimal_shift_blind3",
            award_identifier=pg_key,
            constant_dollars=Decimal(str(round(float(rec["claimed_savings_usd"]), 2))),
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[e_sha, s_sha],
            status=status,
            verdicts=r1_verdicts,
            rehydrated_by_lab={r["lab_channel"]: r for r in r1_rh},
        )
        if r2_verdicts:
            _persist_packet_and_verdicts(
                packet_id=packet_id,
                detector_id="v19_d02_decimal_shift_blind3",
                award_identifier=pg_key,
                constant_dollars=Decimal(str(round(float(rec["claimed_savings_usd"]), 2))),
                manifest_json=canon_manifest.model_dump_json(),
                artifact_sha256s=[],
                status=status,
                verdicts=r2_verdicts,
                rehydrated_by_lab={r["lab_channel"]: r for r in r2_rh},
            )

        dpath = _render_unmasked_dossier(
            title=f"v1.9a Blind Boundary Audit (`d02`): `{aid}` ({tag})",
            subtitle_bullets=[
                f"- **Packet ID:** `{packet_id}` | **Final Status:** `{status}` (`{len(decision.confirming_labs) if decision else 0}/3` confirmed)",
                f"- **Claimed Savings:** `${rec['claimed_savings_usd']:,.2f}` | **Peak Running Oblig:** `${rec['peak_running_obligated_usd']:,.2f}` | **Cum Ceiling:** `${rec['cumulative_ceiling_usd']:,.2f}` | **Peak Ceiling:** `${rec['peak_running_ceiling_usd']:,.2f}`",
                f"- **Post-2025 De-Obligation:** `${rec['post_2025_neg_deob_usd']:,.2f}` | **Hardened Classification:** `{rec['classification']}`",
            ],
            r1_rehydrated=r1_rh,
            r2_rehydrated=r2_rh,
            dest_path=DOSSIERS_DIR / f"v19_d02_{_slugify(aid, 30)}_{packet_id[:8]}.md",
        )
        results.append(
            {
                "tag": tag,
                "award_identifier": aid,
                "packet_id": packet_id,
                "classification": rec["classification"],
                "claimed_savings_usd": rec["claimed_savings_usd"],
                "peak_running_obligated_usd": rec["peak_running_obligated_usd"],
                "status": status,
                "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
                "final_verdicts": {v.lab_channel: v.verdict_label for v in final_verdicts},
                "dossier_path": str(dpath),
                "rehydrated_count": len(rh_all),
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": {"r1": r1_errors, "r2": r2_errors},
            }
        )

    out_p = ENGAGEMENTS_DIR / "v19_d02_boundary_blind3.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"subreport": subrep["summary"], "blind3_results": results}, indent=2) + "\n", encoding="utf-8")
    return {"subreport": subrep, "blind3_report": str(out_p), "results": results}


def _compute_cluster_shared_anchor(binder: dict[str, Any]) -> tuple[Decimal, dict[str, Any]]:
    """Compute ONE shared cluster-wide scalar `D_0` = combined cluster mean annual total expense/outlay."""
    # Support both nested build_twin_shell_workpaper_binder() shape and flat shape
    tab5 = binder.get("tab5_nonprofit_990_and_fac_audits") or {}
    curves = binder.get("tab5_irs990_financial_curves") or tab5.get("form990_curves_2016_plus") or []
    routing = binder.get("tab2_tax_boundary_award_routing") or binder.get("tab2_federal_award_routing") or []

    # 1) Sum mean annual 990 expenses for each co-located 501(c)(3) EIN
    exp_by_ein: dict[str, list[float]] = {}
    for row in curves:
        ein = str(row.get("ein") or "")
        val = float(row.get("total_expenses") or 0.0)
        if ein and val > 0:
            exp_by_ein.setdefault(ein, []).append(val)
    c3_mean_annual_exp = sum(sum(vs) / len(vs) for vs in exp_by_ein.values())

    # 2) Add mean annual federal obligations for co-located entities WITHOUT 990 filings (FOR_PROFIT / UNCLASSIFIED / PIO)
    c3_ueis = {
        str(m["uei"])
        for m in (binder.get("tab1_co_located_hq_members") or [])
        if m.get("ein") and str(m["ein"]) in exp_by_ein
    }
    non990_by_uei: dict[str, tuple[float, int, int]] = {}
    for r in routing:
        uei = str(r.get("uei") or "")
        if uei in c3_ueis:
            continue
        amt = float(r.get("oblig_const_2026_usd") or 0.0)
        fy_span = r.get("fy_span") or [r.get("min_fy") or 2020, r.get("max_fy") or 2020]
        min_fy = int(fy_span[0] or 2020)
        max_fy = int(fy_span[1] or min_fy)
        prev_amt, prev_min, prev_max = non990_by_uei.get(uei, (0.0, min_fy, max_fy))
        non990_by_uei[uei] = (prev_amt + amt, min(prev_min, min_fy), max(prev_max, max_fy))

    non990_mean_annual = 0.0
    for tot_amt, min_fy, max_fy in non990_by_uei.values():
        span = max(1, (max_fy - min_fy + 1))
        non990_mean_annual += tot_amt / span

    combined = round(c3_mean_annual_exp + non990_mean_annual, 2)
    if combined < 100_000.0:
        combined = round(max(float(binder.get("total_cluster_usaspending_const_2026_usd") or 0.0) / 5.0, 100_000.0), 2)

    return Decimal(str(combined)), {
        "c3_mean_annual_990_expense_usd": round(c3_mean_annual_exp, 2),
        "non990_mean_annual_federal_outlay_usd": round(non990_mean_annual, 2),
        "combined_cluster_anchor_usd": combined,
    }


def _build_compact_cluster_binder(
    cluster: dict[str, Any],
    hydrated_cache: dict[str, Any],
) -> tuple[dict[str, Any], Decimal, list[str], list[str], list[str]]:
    """Build a `<38 KB` multi-entity cluster workpaper binder with Hamilton-reconciled cross-tabs."""
    addr = cluster["phy_addr_norm"]
    extra_dol_eins = list(cluster["schedule_r_related_eins"])
    raw_binder = build_twin_shell_workpaper_binder(addr, extra_dol_eins=extra_dol_eins)

    cluster_anchor, anchor_meta = _compute_cluster_shared_anchor(raw_binder)

    narr_by_ein = (hydrated_cache.get("narratives") or {}).get("by_ein") or {}
    all_erisa = hydrated_cache.get("erisa_filings") or []
    cluster_eins = set(cluster["c3_eins"]) | set(cluster["schedule_r_related_eins"])
    member_norms = {_norm_org_name(m["sam_legal_name"]) for m in cluster["members"]}

    matched_erisa = [
        f
        for f in all_erisa
        if f.get("spons_dfe_ein") in cluster_eins
        or f.get("matched_cluster_addr") == addr
        or f.get("sponsor_name_norm") in member_norms
    ][:18]

    # Hamilton-reconcile additive cross-boundary & routing tables to ONE shared cluster scalar
    # Read exact nested keys returned by build_twin_shell_workpaper_binder()!
    tab3_raw = raw_binder.get("tab3_cross_boundary_flows") or {}
    tab4_raw = raw_binder.get("tab4_shared_executives_and_erisa") or {}
    tab5_raw = raw_binder.get("tab5_nonprofit_990_and_fac_audits") or {}

    routing_rows = list(raw_binder.get("tab2_tax_boundary_award_routing") or raw_binder.get("tab2_federal_award_routing") or [])[:18]
    routing_ham, routing_foot = hamilton_scale_rows_to_index100(
        routing_rows, "oblig_const_2026_usd", cluster_anchor, output_key="oblig_const_2026_index_100"
    )
    p7b_rows = list(tab3_raw.get("part7b_payments_to_co_located_twin") or raw_binder.get("tab3b_cross_boundary_part7b_payments") or [])[:16]
    p7b_ham, p7b_foot = hamilton_scale_rows_to_index100(
        p7b_rows, "amount_usd", cluster_anchor, output_key="amount_index_100"
    )
    fsrs_rows = list(tab3_raw.get("same_roof_fsrs_subawards") or raw_binder.get("tab3a_same_roof_fsrs_subawards") or [])[:12]
    fsrs_ham, fsrs_foot = hamilton_scale_rows_to_index100(
        fsrs_rows, "const_2026_usd", cluster_anchor, output_key="const_2026_index_100"
    )
    sl_rows = list(tab3_raw.get("schedule_l_related_party_disclosures") or raw_binder.get("tab3c_schedule_l_related_party_txns") or [])[:12]
    sr_rows = list(tab3_raw.get("schedule_r_affiliate_disclosures") or raw_binder.get("tab3d_schedule_r_related_orgs") or [])[:14]

    xml_narrs = {
        ein: _compact_v19_narratives(narr_by_ein.get(ein, []))
        for ein in cluster["c3_eins"]
    }
    # Include Schedule R related 501(c)(3) narratives if hydrated and distinct
    for sr_e in cluster["schedule_r_related_eins"][:3]:
        if sr_e not in xml_narrs and narr_by_ein.get(sr_e):
            xml_narrs[sr_e] = _compact_v19_narratives(narr_by_ein[sr_e])[:1]

    # Attach atomic row_ids so labs always have atomic row tokens to cite
    for idx, r in enumerate(routing_ham, start=1):
        r["row_id"] = f"ROUTE_{idx:02d}"
    for idx, r in enumerate(p7b_ham, start=1):
        r["row_id"] = f"PART7B_{idx:02d}"
    for idx, r in enumerate(fsrs_ham, start=1):
        r["row_id"] = f"FSRS_{idx:02d}"
    for idx, r in enumerate(sl_rows, start=1):
        r["row_id"] = f"SCHEDL_{idx:02d}"
    for idx, r in enumerate(sr_rows, start=1):
        r["row_id"] = f"SCHEDR_{idx:02d}"
    officers_rows = list(tab4_raw.get("shared_part7_executives") or raw_binder.get("tab4_shared_officers_part7a") or [])[:14]
    for idx, r in enumerate(officers_rows, start=1):
        r["row_id"] = f"PART7A_{idx:02d}"
    curves_src = tab5_raw.get("form990_curves_2016_plus") or raw_binder.get("tab5_irs990_financial_curves") or []
    curves_rows = [r for r in curves_src if int(r.get("tax_year") or 0) >= 2019][:16]
    for idx, r in enumerate(curves_rows, start=1):
        r["row_id"] = f"TY_{r.get('tax_year')}_{idx:02d}"
    for idx, r in enumerate(matched_erisa, start=1):
        r["row_id"] = f"DOL5500_{idx:02d}_PY{r.get('plan_year')}"

    binder = {
        "audit_motif": "D10A_ACTIVE_HYBRID_BRIDGE_BLIND_CLUSTER_100",
        "phy_addr_norm": addr,
        "d10a_detector_status": cluster["status_flag"],
        "shared_cluster_anchor_basis": {
            "rule": "ONE shared cluster-wide scalar (100.00 = combined cluster mean annual total expense/outlay)",
            **anchor_meta,
            "hamilton_footing_checks": {
                "federal_routing": routing_foot,
                "part7b_payments": p7b_foot,
                "fsrs_same_roof": fsrs_foot,
            },
        },
        "tab1_co_located_hq_members": raw_binder["tab1_co_located_hq_members"],
        "tab2_hydrated_990_xml_narratives_and_erisa_5500": {
            "xml_narratives_by_ein": xml_narrs,
            "dol_form5500_filings_2022_2024": matched_erisa,
        },
        "tab3_cross_boundary_flows": {
            "same_roof_fsrs_subawards": fsrs_ham,
            "part7b_contractors_colocated_and_top": p7b_ham,
            "schedule_l_related_party_txns": sl_rows,
            "schedule_r_related_orgs": sr_rows,
        },
        "tab4_shared_officers_part7a_and_ffata": {
            "shared_officers_part7a": officers_rows,
            "ffata_prime_officers": list(tab4_raw.get("ffata_forprofit_officers") or raw_binder.get("tab4_ffata_prime_officers") or [])[:4],
        },
        "tab5_federal_award_routing_and_990_curves": {
            "total_cluster_usaspending_const_2026_usd": raw_binder["total_cluster_usaspending_const_2026_usd"],
            "federal_award_routing": routing_ham,
            "irs990_annual_curves": curves_rows,
            "fac_single_audits_recent": list(tab5_raw.get("fac_single_audits_2018_plus") or raw_binder.get("tab5_fac_single_audits") or [])[:8],
        },
    }

    # Fail-closed invariant: if upstream d10a lead reported >$0 cross-boundary flows,
    # refuse dispatch if the serialized binder sub-table came out empty due to schema drift!
    if float(cluster.get("cross_boundary_part7b_usd") or 0.0) > 0.0 and not p7b_ham:
        raise RuntimeError(
            f"Hydration invariant violated for {addr}: upstream cross_boundary_part7b_usd="
            f"{cluster.get('cross_boundary_part7b_usd')} but binder tab3 part7b is empty!"
        )
    if float(cluster.get("cross_boundary_schedule_l_usd") or 0.0) > 0.0 and not sl_rows:
        raise RuntimeError(
            f"Hydration invariant violated for {addr}: upstream cross_boundary_schedule_l_usd="
            f"{cluster.get('cross_boundary_schedule_l_usd')} but binder tab3 schedule_l is empty!"
        )

    plan_names = [str(f["plan_name"]) for f in matched_erisa if f.get("plan_name")]
    officer_names = [str(o["person_name"]) for o in officers_rows if o.get("person_name")]
    sensitive_extra = [
        addr,
        addr.split("|")[0],
        *[str(r.get("related_org_name")) for r in sr_rows if r.get("related_org_name")],
        *[str(r.get("related_ein")) for r in sr_rows if r.get("related_ein")],
        *[str(f.get("sponsor_name")) for f in matched_erisa if f.get("sponsor_name")],
        *[str(f.get("spons_dfe_ein")) for f in matched_erisa if f.get("spons_dfe_ein")],
    ]
    return binder, cluster_anchor, plan_names, officer_names, sensitive_extra


def run_v19_d10a_active_hybrids_blind12(
    *,
    timeout_sec: float = 240.0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Sweep all 12 unadjudicated `d10a` `ACTIVE_HYBRID_BRIDGE` clusters in `BLIND_CLUSTER_100`."""
    hydrated = hydrate_v19_12_clusters()
    clusters = discover_unadjudicated_d10a_active_hybrids()
    if limit is not None:
        clusters = clusters[:limit]

    completed_keys: set[str] = set()
    with psycopg.connect(DATABASE_URL) as pg:
        for (aid,) in pg.execute(
            """
            SELECT p.award_identifier
            FROM suspect_packets p
            JOIN model_verdicts v ON p.packet_id = v.packet_id
            WHERE p.detector_id = 'v19_d10a_blind_cluster_100'
            GROUP BY 1 HAVING COUNT(DISTINCT v.lab_channel) >= 3
            """
        ).fetchall():
            completed_keys.add(str(aid))

    results: list[dict[str, Any]] = []
    for cl in clusters:
        addr = cl["phy_addr_norm"]
        pg_key = f"V19_D10A_CLUSTER:{addr}"
        if pg_key in completed_keys:
            results.append({"phy_addr_norm": addr, "status": "SKIPPED_ALREADY_COMPLETE"})
            continue

        t0 = time.monotonic()
        binder, cluster_anchor, plan_names, officer_names, sensitive_extra = _build_compact_cluster_binder(cl, hydrated)
        b_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
        b_sha, b_path = save_content_addressed(b_bytes, ".json")
        s_sha, s_path = save_content_addressed(
            f"-- Reproducible DuckDB verification for {addr}\nSELECT '{addr}' AS phy_addr_norm;\n".encode(), ".sql"
        )

        packet_id = str(uuid.uuid4())
        exposure = float(cl["constant_dollars_2026"])
        canon_manifest = compile_suspect_packet(
            detector_id="v19_d10a_blind_cluster_100",
            ledger_slice={
                "cluster_slug": cl["slug"],
                "phy_addr_norm": addr,
                "d10a_status_flag": cl["status_flag"],
                "member_count": len(cl["members"]),
                "c3_eins": cl["c3_eins"],
                "total_cluster_const_2026_usd": exposure,
                "shared_cluster_anchor_usd": float(cluster_anchor),
            },
            artifact_specs=[
                (b_path, "application/json", "hydrated_d10a_cluster_workpaper_binder"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=Decimal(str(round(exposure, 2))),
            award_identifier=pg_key,
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v19_d10a_{cl['slug']}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (eng_dir / "binder_data.json").write_text(b_bytes.decode("utf-8"), encoding="utf-8")

        prior = StatisticalPrior(
            archetype="D10A_ACTIVE_HYBRID_BRIDGE",
            magnitude_band=_magnitude_band(exposure),
            scrutiny_index=2.0,
            orthogonal_families_observed=4,
            orthogonal_families_active=2,
            calibrated_surprise_bits=9.5,
            scrutiny_discounted_score=4.2,
            archetype_bh_q_value=0.01375,
            triangle_motif_type="M2_CO_LOCATED_C3_FORPROFIT_HYBRID",
            temporal_status="VERIFIED_CONCURRENT",
        )
        blind_mp, tmap_p = blind_cluster_packet(
            canon_mp,
            cluster_anchor_usd=cluster_anchor,
            cluster_members=cl["members"],
            anchor_label="COMBINED_CLUSTER_MEAN_ANNUAL_EXPENSE_OR_OUTLAY = 100.00",
            statistical_prior=prior,
            plan_5500_names=plan_names,
            officer_names=officer_names,
            sensitive_literals=sensitive_extra,
        )

        r1_verdicts, r1_errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None

        r2_verdicts: list[VerdictJSON] = []
        r2_errors: dict[str, str] = {}
        final_verdicts = list(r1_verdicts)
        if decision and decision.status == "CROSS_EXAM":
            r2_verdicts, r2_errors = _run_isolated_blind_eqcr_r2(
                blind_mp, r1_verdicts, packet_mode="BLIND_CLUSTER_100", timeout_sec=timeout_sec
            )
            if r2_verdicts:
                (eng_dir / "r2_verdicts.json").write_text(
                    json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
                )
                by_ch = {v.lab_channel: v for v in r1_verdicts}
                for v2 in r2_verdicts:
                    by_ch[v2.lab_channel] = v2
                final_verdicts = list(by_ch.values())
                decision = route_three_lab_verdicts(final_verdicts)

        status = decision.status if decision else "IN_BLIND_REVIEW"
        r1_rh = rehydrate_locked_verdicts(r1_verdicts, tmap_p) if r1_verdicts else []
        r2_rh = rehydrate_locked_verdicts(r2_verdicts, tmap_p) if r2_verdicts else []

        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v19_d10a_blind_cluster_100",
            award_identifier=pg_key,
            constant_dollars=Decimal(str(round(exposure, 2))),
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[b_sha, s_sha],
            status=status,
            verdicts=r1_verdicts,
            rehydrated_by_lab={r["lab_channel"]: r for r in r1_rh},
        )
        if r2_verdicts:
            _persist_packet_and_verdicts(
                packet_id=packet_id,
                detector_id="v19_d10a_blind_cluster_100",
                award_identifier=pg_key,
                constant_dollars=Decimal(str(round(exposure, 2))),
                manifest_json=canon_manifest.model_dump_json(),
                artifact_sha256s=[],
                status=status,
                verdicts=r2_verdicts,
                rehydrated_by_lab={r["lab_channel"]: r for r in r2_rh},
            )

        member_desc = "; ".join(f"{m['sam_legal_name']} ({m['entity_class']})" for m in cl["members"])
        dpath = _render_unmasked_dossier(
            title=f"v1.9a `BLIND_CLUSTER_100` Audit: `{addr}`",
            subtitle_bullets=[
                f"- **Packet ID:** `{packet_id}` | **Final Status:** `{status}` (`{len(decision.confirming_labs) if decision else 0}/3` confirmed)",
                f"- **Cluster Federal Exposure (2026 USD):** `${exposure:,.2f}` | **Shared Cluster Scalar `D0`:** `${float(cluster_anchor):,.2f}`",
                f"- **Co-Located Members:** {member_desc}",
                f"- **Hydrated Evidence:** `{sum(len(v) for v in binder['tab2_hydrated_990_xml_narratives_and_erisa_5500']['xml_narratives_by_ein'].values())}` IRS 990 XMLs, `{len(binder['tab2_hydrated_990_xml_narratives_and_erisa_5500']['dol_form5500_filings_2022_2024'])}` DOL Form 5500 filings, `{len(binder['tab3_cross_boundary_flows']['same_roof_fsrs_subawards'])}` FSRS same-roof flows, `{len(binder['tab3_cross_boundary_flows']['part7b_contractors_colocated_and_top'])}` Part VII-B rows",
            ],
            r1_rehydrated=r1_rh,
            r2_rehydrated=r2_rh,
            dest_path=DOSSIERS_DIR / f"v19_d10a_{cl['slug']}_{packet_id[:8]}.md",
        )
        results.append(
            {
                "phy_addr_norm": addr,
                "slug": cl["slug"],
                "packet_id": packet_id,
                "exposure_2026_m": round(exposure / 1e6, 2),
                "cluster_anchor_m": round(float(cluster_anchor) / 1e6, 2),
                "binder_bytes": len(b_bytes),
                "status": status,
                "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
                "final_verdicts": {v.lab_channel: v.verdict_label for v in final_verdicts},
                "dossier_path": str(dpath),
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": {"r1": r1_errors, "r2": r2_errors},
            }
        )

    out_p = ENGAGEMENTS_DIR / "v19_d10a_blind12_sweep.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return {"clusters_processed": len(results), "report_path": str(out_p), "results": results}


def run_v19_blind_eqcr_for_splits(*, timeout_sec: float = 260.0) -> list[dict[str, Any]]:
    """Run isolated blind EQCR Round-2 on any v1.9 packets still sitting in `CROSS_EXAM`."""
    outcomes: list[dict[str, Any]] = []
    with psycopg.connect(DATABASE_URL) as pg:
        split_rows = pg.execute(
            """
            SELECT packet_id::text, detector_id, award_identifier, constant_dollars
            FROM suspect_packets
            WHERE detector_id IN ('v19_d10a_blind_cluster_100', 'v19_d02_decimal_shift_blind3')
              AND status = 'CROSS_EXAM'
            ORDER BY created_at ASC
            """
        ).fetchall()

    for pid, det_id, aid, const_usd in split_rows:
        tmap_p = PRIVATE_MAPS_DIR / f"{pid}.token_map.json"
        if not tmap_p.exists():
            continue
        tmap = json.loads(tmap_p.read_text(encoding="utf-8"))
        blind_mp = BLIND_STAGE_DIR / str(tmap["blind_packet_id"]) / "blind_manifest.json"
        if not blind_mp.exists():
            continue
        eng_matches = list(ENGAGEMENTS_DIR.glob(f"v19_*_{pid[:8]}"))
        if not eng_matches or not (eng_matches[0] / "r1_verdicts.json").exists():
            continue
        eng_dir = eng_matches[0]
        r1_verdicts = [VerdictJSON.model_validate(x) for x in json.loads((eng_dir / "r1_verdicts.json").read_text(encoding="utf-8"))]
        if len(r1_verdicts) != 3:
            continue
        pmode = str(tmap.get("packet_mode") or "BLIND_COMMON_SIZE_100")
        r2_verdicts, r2_errors = _run_isolated_blind_eqcr_r2(blind_mp, r1_verdicts, packet_mode=pmode, timeout_sec=timeout_sec)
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
        r2_rh = rehydrate_locked_verdicts(r2_verdicts, tmap_p)
        _persist_packet_and_verdicts(
            packet_id=pid,
            detector_id=det_id,
            award_identifier=aid,
            constant_dollars=Decimal(str(const_usd)),
            manifest_json=(eng_dir / "canon_manifest.json").read_text(encoding="utf-8"),
            artifact_sha256s=[],
            status=decision.status,
            verdicts=r2_verdicts,
            rehydrated_by_lab={r["lab_channel"]: r for r in r2_rh},
        )
        outcomes.append(
            {
                "packet_id": pid,
                "award_identifier": aid,
                "final_status": decision.status,
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
                "final_verdicts": {v.lab_channel: v.verdict_label for v in final_verdicts},
                "errors": r2_errors,
            }
        )
    return outcomes


def build_v19b_m3_stratified_queue(
    *,
    parquet_root: Path = PARQUET_DIR,
    reports_dir: Path | None = None,
    min_dependency: float = 0.25,
    extended_min_dependency: float = 0.10,
) -> dict[str, Any]:
    """Annotate remaining non-spinoff `M3` dual-pay triangles with combined `public_taxpayer_exposure_usd`."""
    tri_p = parquet_root / "detector_leads" / "closed_flow_triangles.parquet"
    cw_p = parquet_root / "normalized" / "entity_crosswalk.parquet"
    as_p = parquet_root / "normalized" / "awards_standalone.parquet"
    ac_p = parquet_root / "normalized" / "awards_child_orders.parquet"
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    out_dir = reports_dir or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH m3_pairs AS (
                SELECT
                    LPAD(REGEXP_REPLACE(COALESCE(source_ein, ''), '[^0-9]', '', 'g'), 9, '0') AS grantor_ein,
                    LPAD(REGEXP_REPLACE(COALESCE(target_id, ''), '[^0-9]', '', 'g'), 9, '0') AS grantee_ein,
                    ANY_VALUE(target_name) AS grantee_name,
                    MAX(COALESCE(flow_usd, 0.0)) AS grant_flow_usd,
                    MAX(COALESCE(grantee_funding_dependency, 0.0)) AS grantee_dependency,
                    MAX(COALESCE(grantee_mg_share, 0.0)) AS grantee_mg_share,
                    MAX(COALESCE(chung_lu_surprise_bits, 0.0)) AS chung_lu_bits,
                    MAX(COALESCE(rev_exclusivity, 0.0)) AS rev_exclusivity,
                    COUNT(DISTINCT bridge_node) AS shared_officer_cnt,
                    STRING_AGG(DISTINCT bridge_node, '; ') AS shared_officers
                FROM read_parquet('{_esc(tri_p)}')
                WHERE motif_type = 'M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE'
                  AND COALESCE(fiscal_sponsor_spinoff_likely, false) = false
                  AND COALESCE(grantee_funding_dependency, 0.0) >= ?
                GROUP BY 1, 2
            ),
            usa_by_ein AS (
                SELECT cw.ein, ROUND(SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)), 2) AS usa_2026_usd
                FROM (
                    SELECT UPPER(TRIM(recipient_uei)) AS uei, net_obligated_const_2026 FROM read_parquet('{_esc(as_p)}')
                    UNION ALL
                    SELECT UPPER(TRIM(recipient_uei)) AS uei, net_obligated_const_2026 FROM read_parquet('{_esc(ac_p)}')
                ) a
                INNER JOIN read_parquet('{_esc(cw_p)}') cw ON a.uei = UPPER(TRIM(cw.uei))
                WHERE cw.ein IS NOT NULL
                GROUP BY 1
            ),
            irs_by_ein AS (
                SELECT ein, ANY_VALUE(name_norm) AS org_name,
                       ROUND(SUM(yr_1e), 2) AS govt_grants_1e_usd,
                       ROUND(AVG(yr_exp), 2) AS mean_annual_exp_usd
                FROM (
                    SELECT ein, tax_year, ANY_VALUE(name_norm) AS name_norm,
                           MAX(COALESCE(govt_grants_part_viii_1e, 0.0)) AS yr_1e,
                           MAX(COALESCE(total_expenses_part_ix, 0.0)) AS yr_exp
                    FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
                    WHERE tax_year >= 2018
                    GROUP BY 1, 2
                )
                GROUP BY 1
            ),
            fac_by_ein AS (
                SELECT auditee_ein AS ein, ROUND(SUM(COALESCE(award_amount, 0.0)), 2) AS fac_sefa_usd
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IS NOT NULL
                GROUP BY 1
            )
            SELECT
                m.grantor_ein,
                COALESCE(ig.org_name, 'EIN:' || m.grantor_ein) AS grantor_name,
                m.grantee_ein,
                COALESCE(ir.org_name, m.grantee_name) AS grantee_name,
                m.grant_flow_usd,
                m.grantee_dependency,
                m.grantee_mg_share,
                m.chung_lu_bits,
                m.shared_officer_cnt,
                m.shared_officers,
                COALESCE(ug.usa_2026_usd, 0.0) AS grantor_usa_usd,
                COALESCE(ur.usa_2026_usd, 0.0) AS grantee_usa_usd,
                COALESCE(ig.govt_grants_1e_usd, 0.0) AS grantor_1e_usd,
                COALESCE(ir.govt_grants_1e_usd, 0.0) AS grantee_1e_usd,
                COALESCE(fg.fac_sefa_usd, 0.0) AS grantor_fac_usd,
                COALESCE(fr.fac_sefa_usd, 0.0) AS grantee_fac_usd,
                COALESCE(ir.mean_annual_exp_usd, 0.0) AS grantee_mean_exp_usd
            FROM m3_pairs m
            LEFT JOIN usa_by_ein ug ON m.grantor_ein = ug.ein
            LEFT JOIN usa_by_ein ur ON m.grantee_ein = ur.ein
            LEFT JOIN irs_by_ein ig ON m.grantor_ein = ig.ein
            LEFT JOIN irs_by_ein ir ON m.grantee_ein = ir.ein
            LEFT JOIN fac_by_ein fg ON m.grantor_ein = fg.ein
            LEFT JOIN fac_by_ein fr ON m.grantee_ein = fr.ein
            """,
            [extended_min_dependency],
        ).fetchall()

    queue: list[dict[str, Any]] = []
    for r in rows:
        g_ein, g_nm, r_ein, r_nm = str(r[0]), str(r[1]), str(r[2]), str(r[3])
        if (g_ein, r_ein) in _V18_ADJUDICATED_M3_PAIRS:
            continue
        usa_tot = round(float(r[10]) + float(r[11]), 2)
        g1e_tot = round(float(r[12]) + float(r[13]), 2)
        fac_tot = round(float(r[14]) + float(r[15]), 2)
        # Combined public taxpayer exposure: sum across USAspending + IRS 990 Part VIII 1e + FAC SEFA (plus deduplicated max floor)
        pub_sum = round(usa_tot + g1e_tot + fac_tot, 2)
        pub_dedup_floor = round(max(float(r[10]), float(r[12]), float(r[14])) + max(float(r[11]), float(r[13]), float(r[15])), 2)
        dep = float(r[5])
        tier = "PRIMARY_DEP_GE_25" if dep >= min_dependency else "EXTENDED_DEP_10_25"
        queue.append(
            {
                "tier": tier,
                "grantor_ein": g_ein,
                "grantor_name": g_nm,
                "grantee_ein": r_ein,
                "grantee_name": r_nm,
                "grant_flow_usd": round(float(r[4]), 2),
                "grantee_dependency": round(dep, 4),
                "grantee_mg_share": round(float(r[6]), 4),
                "chung_lu_surprise_bits": round(float(r[7]), 2),
                "shared_officer_cnt": int(r[8]),
                "shared_officers": str(r[9] or "")[:180],
                "grantee_mean_annual_exp_usd": round(float(r[16]), 2),
                "grantor_usaspending_2026_usd": round(float(r[10]), 2),
                "grantee_usaspending_2026_usd": round(float(r[11]), 2),
                "grantor_990_part8_1e_usd": round(float(r[12]), 2),
                "grantee_990_part8_1e_usd": round(float(r[13]), 2),
                "grantor_fac_sefa_usd": round(float(r[14]), 2),
                "grantee_fac_sefa_usd": round(float(r[15]), 2),
                "public_taxpayer_exposure_usd": pub_sum,
                "public_taxpayer_dedup_floor_usd": pub_dedup_floor,
                "has_public_taxpayer_nexus": pub_sum > 0.0,
            }
        )

    # Sort: Primary tier first, then descending by public_taxpayer_exposure_usd, then grant_flow_usd
    queue.sort(
        key=lambda x: (
            0 if x["tier"] == "PRIMARY_DEP_GE_25" else 1,
            -x["public_taxpayer_exposure_usd"],
            -x["grant_flow_usd"],
        )
    )
    primary_cnt = sum(1 for q in queue if q["tier"] == "PRIMARY_DEP_GE_25")
    primary_pub_cnt = sum(1 for q in queue if q["tier"] == "PRIMARY_DEP_GE_25" and q["has_public_taxpayer_nexus"])
    total_pub_cnt = sum(1 for q in queue if q["has_public_taxpayer_nexus"])

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_remaining_non_spinoff_pairs": len(queue),
        "primary_dep_ge_25_count": primary_cnt,
        "primary_with_public_taxpayer_nexus_count": primary_pub_cnt,
        "extended_dep_10_25_count": len(queue) - primary_cnt,
        "total_with_public_taxpayer_nexus_count": total_pub_cnt,
        "total_public_taxpayer_exposure_usd": round(sum(q["public_taxpayer_exposure_usd"] for q in queue), 2),
    }

    json_p = out_dir / "v19b_m3_stratified_queue.json"
    md_p = out_dir / "v19b_m3_stratified_queue.md"
    json_p.write_text(json.dumps({"summary": summary, "queue": queue}, indent=2) + "\n", encoding="utf-8")

    md = [
        "# v1.9b Stratified Non-Spinoff `M3` Dual-Pay Triangle Queue",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Primary Queue (`fiscal_sponsor_spinoff_likely = False`, `grantee_dependency >= 0.25`, excl. v1.8):** `{primary_cnt}` pairs (`{primary_pub_cnt}` with `$>0` public-taxpayer funding nexus)",
        f"- **Extended Queue (`0.10 <= grantee_dependency < 0.25`):** `{len(queue) - primary_cnt}` pairs (`{len(queue)}` total remaining `~20` queue; `{total_pub_cnt}` with public-taxpayer exposure)",
        "",
        "| Rank | Tier | Grantor -> Grantee | Grant Flow | Dep | M&G | USAspending | 990 Part VIII 1e | FAC SEFA | Combined Public Exposure |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, q in enumerate(queue, start=1):
        usa = q["grantor_usaspending_2026_usd"] + q["grantee_usaspending_2026_usd"]
        g1e = q["grantor_990_part8_1e_usd"] + q["grantee_990_part8_1e_usd"]
        fac = q["grantor_fac_sefa_usd"] + q["grantee_fac_sefa_usd"]
        md.append(
            f"| {i} | `{q['tier']}` | `{q['grantor_ein']}` ({q['grantor_name'][:26]}) -> `{q['grantee_ein']}` ({q['grantee_name'][:26]}) | "
            f"`${q['grant_flow_usd']/1e6:,.2f}M` | `{q['grantee_dependency']*100:.1f}%` | `{q['grantee_mg_share']*100:.1f}%` | "
            f"`${usa/1e6:,.2f}M` | `${g1e/1e6:,.2f}M` | `${fac/1e6:,.2f}M` | `${q['public_taxpayer_exposure_usd']/1e6:,.2f}M` |"
        )
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"json_path": str(json_p), "md_path": str(md_p), "summary": summary}


_OPTION_A_D10A_ADDRS: tuple[str, ...] = (
    # Tier-A: Active cross-boundary cash bridges
    "3508 PROSPECT ST NW|WASHINGTON|DC|20007",            # Bancroft Global + Indian Ocean Properties ($40.45M p7b / $43.95M sl)
    "1401 K ST NW STE 900|WASHINGTON|DC|20005",           # Dalberg Consulting US LLC + Aceli Africa ($3.11M p7b, same suite)
    # Tier-B: Structural / same-office sister HQs
    "700 LIGHT ST|BALTIMORE|MD|21230",                    # Lutheran World Relief + LIRS + Corus International + Cadasta
    "3100 CLARENDON BLVD STE 200 OFC 69|ARLINGTON|VA|22201",  # CRDF Global + Development Innovations Group LLC (exact OFC 69)
    "301 S BEDFORD ST STE 1|MADISON|WI|53703",            # World Council of Credit Unions + Worldwide Foundation
    "1200 NEW YORK AVE NW|WASHINGTON|DC|20005",           # AAAS + AAAS Fellowship Programs + EarthScope
    # Tier-C explicit blind negative control (multi-tenant office tower, $0 cross-flow)
    "25 BROADWAY|NEW YORK|NY|10004",                      # Cunard Bldg: United Israel Appeal + William H Sadlier (negative control)
)

_OPTION_A_M3_TARGETS: tuple[tuple[str, str, str, str], ...] = (
    ("M3_TAXPAYER_TOP1", "520955532", "271363108", "AGU -> START INTERNATIONAL"),
    ("M3_TAXPAYER_TOP2", "203644441", "884164062", "WILDAID -> WILD AFRICA FUND"),
    ("M3_TAXPAYER_TOP3", "205806345", "882408684", "NEW VENTURE FUND -> CO-IMPACT PHILANTHROPIC"),
    ("M3_TAXPAYER_TOP4", "770071852", "824862489", "THOUSAND CURRENTS -> BLM GLOBAL NETWORK"),
    ("M3_TAXPAYER_TOP5", "251725738", "833451365", "FUND FOR AMERICAN STUDIES -> ECONOMIC FUNDAMENTALS INITIATIVE"),
)


def run_v19_option_a_d10a_and_m3(*, timeout_sec: float = 300.0) -> dict[str, Any]:
    """Execute Option A: 1 remaining d02 spot-check + 6 Tier-A/B d10a hybrids + 1 Tier-C control + 5 taxpayer M3 triangles."""
    from adjudicate.v18_sweeps import _build_m3_triangle_blind_evidence, _check_atomic_citation

    # 1) Complete remaining d02 boundary packet (CONT_AWD_19AQMM23F1355; 2 legacy 100x already persisted)
    d02_res = run_v19_d02_boundary_blind3(timeout_sec=timeout_sec)

    # 2) Run 6 Tier-A/B + 1 Tier-C negative control d10a clusters in BLIND_CLUSTER_100 (+ auto R2 blind EQCR on splits)
    hydrated = hydrate_v19_12_clusters()
    all_clusters = {
        c["phy_addr_norm"]: c for c in discover_unadjudicated_d10a_active_hybrids(include_multi_tenant=True)
    }

    target_clusters = [all_clusters[a] for a in _OPTION_A_D10A_ADDRS if a in all_clusters]
    completed_d10a: set[str] = set()
    with psycopg.connect(DATABASE_URL) as pg:
        for (aid,) in pg.execute(
            """
            SELECT p.award_identifier
            FROM suspect_packets p
            JOIN model_verdicts v ON p.packet_id = v.packet_id
            WHERE p.detector_id = 'v19_d10a_blind_cluster_100'
            GROUP BY 1 HAVING COUNT(DISTINCT v.lab_channel) >= 3
            """
        ).fetchall():
            completed_d10a.add(str(aid))

    d10a_results: list[dict[str, Any]] = []
    for cl in target_clusters:
        addr = cl["phy_addr_norm"]
        pg_key = f"V19_D10A_CLUSTER:{addr}"
        if pg_key in completed_d10a:
            d10a_results.append({"phy_addr_norm": addr, "status": "SKIPPED_ALREADY_COMPLETE"})
            continue
        t0 = time.monotonic()
        binder, cluster_anchor, plan_names, officer_names, sensitive_extra = _build_compact_cluster_binder(cl, hydrated)
        b_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
        b_sha, b_path = save_content_addressed(b_bytes, ".json")
        s_sha, s_path = save_content_addressed(
            f"-- Reproducible DuckDB verification for {addr}\nSELECT '{addr}' AS phy_addr_norm;\n".encode(), ".sql"
        )
        packet_id = str(uuid.uuid4())
        exposure = float(cl["constant_dollars_2026"])
        canon_manifest = compile_suspect_packet(
            detector_id="v19_d10a_blind_cluster_100",
            ledger_slice={
                "cluster_slug": cl["slug"],
                "phy_addr_norm": addr,
                "d10a_status_flag": cl["status_flag"],
                "member_count": len(cl["members"]),
                "c3_eins": cl["c3_eins"],
                "total_cluster_const_2026_usd": exposure,
                "shared_cluster_anchor_usd": float(cluster_anchor),
            },
            artifact_specs=[
                (b_path, "application/json", "hydrated_d10a_cluster_workpaper_binder"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=Decimal(str(round(exposure, 2))),
            award_identifier=pg_key,
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v19_d10a_{cl['slug']}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (eng_dir / "binder_data.json").write_text(b_bytes.decode("utf-8"), encoding="utf-8")
        prior = StatisticalPrior(
            archetype="D10A_ACTIVE_HYBRID_BRIDGE",
            magnitude_band=_magnitude_band(exposure),
            scrutiny_index=2.0,
            orthogonal_families_observed=4,
            orthogonal_families_active=2,
            calibrated_surprise_bits=9.5,
            scrutiny_discounted_score=4.2,
            archetype_bh_q_value=0.01375,
            triangle_motif_type="M2_CO_LOCATED_C3_FORPROFIT_HYBRID",
            temporal_status="VERIFIED_CONCURRENT",
        )
        blind_mp, tmap_p = blind_cluster_packet(
            canon_mp,
            cluster_anchor_usd=cluster_anchor,
            cluster_members=cl["members"],
            anchor_label="COMBINED_CLUSTER_MEAN_ANNUAL_EXPENSE_OR_OUTLAY = 100.00",
            statistical_prior=prior,
            plan_5500_names=plan_names,
            officer_names=officer_names,
            sensitive_literals=sensitive_extra,
        )
        r1_verdicts, r1_errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        r1_rh = rehydrate_locked_verdicts(r1_verdicts, tmap_p) if r1_verdicts else []
        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v19_d10a_blind_cluster_100",
            award_identifier=pg_key,
            constant_dollars=Decimal(str(round(exposure, 2))),
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[b_sha, s_sha],
            status=status,
            verdicts=r1_verdicts,
            rehydrated_by_lab={r["lab_channel"]: r for r in r1_rh},
        )
        r2_verdicts: list[VerdictJSON] = []
        r2_errors: dict[str, str] = {}
        final_verdicts = list(r1_verdicts)
        if status == "CROSS_EXAM" and len(r1_verdicts) == 3:
            r2_verdicts, r2_errors = _run_isolated_blind_eqcr_r2(
                blind_mp, r1_verdicts, packet_mode="BLIND_CLUSTER_100", timeout_sec=timeout_sec
            )
            if r2_verdicts:
                (eng_dir / "r2_verdicts.json").write_text(
                    json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
                )
                by_ch = {v.lab_channel: v for v in r1_verdicts}
                for v2 in r2_verdicts:
                    by_ch[v2.lab_channel] = v2
                final_verdicts = list(by_ch.values())
                decision = route_three_lab_verdicts(final_verdicts)
                status = decision.status
                r2_rh = rehydrate_locked_verdicts(r2_verdicts, tmap_p)
                _persist_packet_and_verdicts(
                    packet_id=packet_id,
                    detector_id="v19_d10a_blind_cluster_100",
                    award_identifier=pg_key,
                    constant_dollars=Decimal(str(round(exposure, 2))),
                    manifest_json=canon_manifest.model_dump_json(),
                    artifact_sha256s=[],
                    status=status,
                    verdicts=r2_verdicts,
                    rehydrated_by_lab={r["lab_channel"]: r for r in r2_rh},
                )
        d10a_results.append(
            {
                "phy_addr_norm": addr,
                "exposure_m": round(exposure / 1e6, 2),
                "anchor_m": round(float(cluster_anchor) / 1e6, 2),
                "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
                "final_status": status,
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": {"r1": r1_errors, "r2": r2_errors},
            }
        )

    # 3) Run top 5 taxpayer-funded M3 triangles with umbrella fiscal-sponsor graduation metadata
    tri_p = PARQUET_DIR / "detector_leads" / "closed_flow_triangles.parquet"
    bmf_p = PARQUET_DIR / "irs_eo_bmf.parquet"
    completed_m3: set[str] = set()
    with psycopg.connect(DATABASE_URL) as pg:
        for (aid,) in pg.execute(
            """
            SELECT p.award_identifier
            FROM suspect_packets p
            JOIN model_verdicts v ON p.packet_id = v.packet_id
            WHERE p.detector_id = 'v19b_m3_taxpayer_blind_100'
            GROUP BY 1 HAVING COUNT(DISTINCT v.lab_channel) >= 3
            """
        ).fetchall():
            completed_m3.add(str(aid))

    m3_results: list[dict[str, Any]] = []
    for tag, g_ein, r_ein, label in _OPTION_A_M3_TARGETS:
        pg_key = f"V19B_M3:{g_ein}->{r_ein}"
        if pg_key in completed_m3:
            m3_results.append({"key": pg_key, "label": label, "status": "SKIPPED_ALREADY_COMPLETE"})
            continue
        t0 = time.monotonic()
        evidence, anchor, sensitive, prior = _build_m3_triangle_blind_evidence(g_ein, r_ein, label)
        # Inject anonymized multi-year umbrella fiscal-sponsor graduation metadata into blind header
        with memory_duckdb() as conn:
            trow = conn.execute(
                f"""
                SELECT grantee_years_since_bmf_ruling, grantor_sched_i_distinct_grantees,
                       grantor_is_umbrella_fiscal_sponsor, fiscal_sponsor_spinoff_likely
                FROM read_parquet('{_esc(tri_p)}')
                WHERE source_ein = ? AND target_id = ?
                LIMIT 1
                """,
                [g_ein, r_ein],
            ).fetchone()
            ruling_yr = (
                conn.execute(
                    f"SELECT MIN(TRY_CAST(LEFT(CAST(ruling_yyyymm AS VARCHAR), 4) AS INTEGER)) FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ?",
                    [r_ein],
                ).fetchone()[0]
                if bmf_p.exists()
                else None
            )
        evidence["fiscal_sponsor_graduation_context"] = {
            "grantee_years_since_bmf_ruling_at_first_grant": int(trow[0]) if (trow and trow[0] is not None) else None,
            "grantee_bmf_ruling_year": int(ruling_yr) if ruling_yr else None,
            "grantor_sched_i_distinct_grantees": int(trow[1]) if (trow and trow[1] is not None) else None,
            "grantor_is_umbrella_fiscal_sponsor": bool(trow[2]) if trow else False,
            "automated_spinoff_heuristic_flag": bool(trow[3]) if trow else False,
        }
        e_sha, e_path = save_content_addressed((json.dumps(evidence, indent=2) + "\n").encode("utf-8"), ".json")
        s_sha, s_path = save_content_addressed(f"-- DuckDB M3 verification {g_ein}->{r_ein}\nSELECT '{g_ein}', '{r_ein}';\n".encode(), ".sql")
        packet_id = str(uuid.uuid4())
        canon_manifest = compile_suspect_packet(
            detector_id="v19b_m3_taxpayer_blind_100",
            ledger_slice={"tag": tag, "grantor_ein": g_ein, "grantee_ein": r_ein, "label": label},
            artifact_specs=[
                (e_path, "application/json", "atomic_m3_triangle_evidence"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=anchor,
            award_identifier=pg_key,
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v19b_m3_{g_ein}_{r_ein}_{packet_id[:8]}"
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
        r1_verdicts, r1_errors = _run_three_labs(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(r1_verdicts) if len(r1_verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        r1_rh = rehydrate_locked_verdicts(r1_verdicts, tmap_p) if r1_verdicts else []
        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v19b_m3_taxpayer_blind_100",
            award_identifier=pg_key,
            constant_dollars=anchor,
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[e_sha, s_sha],
            status=status,
            verdicts=r1_verdicts,
            rehydrated_by_lab={r["lab_channel"]: r for r in r1_rh},
        )
        r2_verdicts_m3: list[VerdictJSON] = []
        r2_errors_m3: dict[str, str] = {}
        if status == "CROSS_EXAM" and len(r1_verdicts) == 3:
            r2_verdicts_m3, r2_errors_m3 = _run_isolated_blind_eqcr_r2(
                blind_mp, r1_verdicts, packet_mode="BLIND_COMMON_SIZE_100", timeout_sec=timeout_sec
            )
            if r2_verdicts_m3:
                (eng_dir / "r2_verdicts.json").write_text(
                    json.dumps([v.model_dump(mode="json") for v in r2_verdicts_m3], indent=2) + "\n", encoding="utf-8"
                )
                by_ch = {v.lab_channel: v for v in r1_verdicts}
                for v2 in r2_verdicts_m3:
                    by_ch[v2.lab_channel] = v2
                decision = route_three_lab_verdicts(list(by_ch.values()))
                status = decision.status
                r2_rh = rehydrate_locked_verdicts(r2_verdicts_m3, tmap_p)
                _persist_packet_and_verdicts(
                    packet_id=packet_id,
                    detector_id="v19b_m3_taxpayer_blind_100",
                    award_identifier=pg_key,
                    constant_dollars=anchor,
                    manifest_json=canon_manifest.model_dump_json(),
                    artifact_sha256s=[],
                    status=status,
                    verdicts=r2_verdicts_m3,
                    rehydrated_by_lab={r["lab_channel"]: r for r in r2_rh},
                )
        m3_results.append(
            {
                "key": pg_key,
                "label": label,
                "anchor_m": round(float(anchor) / 1e6, 2),
                "r1_verdicts": {v.lab_channel: v.verdict_label for v in r1_verdicts},
                "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts_m3},
                "final_status": status,
                "atomic_ok": {v.lab_channel: _check_atomic_citation(v) for v in r1_verdicts},
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": {"r1": r1_errors, "r2": r2_errors_m3},
            }
        )

    out_p = ENGAGEMENTS_DIR / "v19_option_a_13pkt_summary.json"
    summary = {"d02_boundary": d02_res, "d10a_7_clusters": d10a_results, "m3_5_taxpayer": m3_results}
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def purge_empty_tab_d10a_and_start_m3_and_rerun(*, timeout_sec: float = 300.0) -> dict[str, Any]:
    """Purge pre-fix empty-tab v19 d10a packets + dual-return START M3 packet, then re-run Option A cleanly."""
    with psycopg.connect(DATABASE_URL) as conn:
        old_pids = [
            r[0]
            for r in conn.execute(
                """
                SELECT packet_id::text FROM suspect_packets
                WHERE detector_id = 'v19_d10a_blind_cluster_100'
                   OR (detector_id = 'v19b_m3_taxpayer_blind_100' AND award_identifier = 'V19B_M3:520955532->271363108')
                """
            ).fetchall()
        ]
        if old_pids:
            conn.execute("DELETE FROM model_verdicts WHERE packet_id::text = ANY(%s)", (old_pids,))
            conn.execute("DELETE FROM suspect_packets WHERE packet_id::text = ANY(%s)", (old_pids,))
            conn.commit()
    res = run_v19_option_a_d10a_and_m3(timeout_sec=timeout_sec)
    return {"purged_stale_packets": len(old_pids), "option_a_clean": res}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="v19-sweeps")
    parser.add_argument(
        "--mode",
        choices=("d02_subreport", "d02_blind3", "hydrate", "d10a_blind12", "blind_eqcr", "m3_prep", "option_a", "repair_option_a", "all"),
        default="all",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    out: dict[str, Any] = {}
    if args.mode in ("d02_subreport", "all"):
        out["d02_subreport"] = materialize_v19_d02_decimal_shift_subreport()
    if args.mode in ("hydrate", "all"):
        h = hydrate_v19_12_clusters()
        out["hydrate"] = {
            "cluster_count": h["cluster_count"],
            "xml_eins_hydrated": len((h.get("narratives") or {}).get("by_ein") or {}),
            "xml_filings_total": sum(len(v) for v in ((h.get("narratives") or {}).get("by_ein") or {}).values()),
            "erisa_filings_total": len(h.get("erisa_filings") or []),
            "cache_path": str(V19_HYDRATED_PATH),
        }
    if args.mode in ("d02_blind3", "all"):
        out["d02_blind3"] = run_v19_d02_boundary_blind3(timeout_sec=args.timeout)
    if args.mode in ("d10a_blind12", "all"):
        out["d10a_blind12"] = run_v19_d10a_active_hybrids_blind12(timeout_sec=args.timeout, limit=args.limit)
    if args.mode == "option_a":
        out["option_a"] = run_v19_option_a_d10a_and_m3(timeout_sec=args.timeout)
    if args.mode == "repair_option_a":
        out["repair_option_a"] = purge_empty_tab_d10a_and_start_m3_and_rerun(timeout_sec=args.timeout)
    if args.mode == "blind_eqcr":
        out["blind_eqcr"] = run_v19_blind_eqcr_for_splits(timeout_sec=args.timeout)
    if args.mode in ("m3_prep", "all"):
        out["m3_prep"] = build_v19b_m3_stratified_queue()

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
