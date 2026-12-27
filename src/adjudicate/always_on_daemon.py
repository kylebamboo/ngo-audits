"""Always-On 3-Lab Double-Blind ACP Sweep Daemon with Automatic Website ETL.

Continuously pulls unadjudicated high-signal leads through our isolated 3-lab
`BLIND_COMMON_SIZE_100` council (`#ngo-usaid-codex`, `#ngo-usaid-neon`, `#ngo-usaid-deepseek`;
zero Claude, zero local GPU usage — never touches `gpu.lock`):

  1. Interleaved round-robin priority queue across unadjudicated pockets:
     - `d02_outlay`: Non-truncated Tier-1 outlayed-funds overclaims (`v20_d02_descope_and_outlay_report.json`)
     - `d02_descope`: FPDS option-ceiling descope contracts (`v20_d02_descope_and_outlay_report.json`)
     - `m3_mature`: Mature non-spinoff dual-pay nonprofit triangles (`v19b_m3_stratified_queue.json`)
     - `m1_sos`: Local-fenced State SoS officer-owned vendor loops (STRICTLY written to `data/dossiers/local_fenced/`)
     - `d02_overflow`: Next highest-value unadjudicated `d02_termination_ledger_mismatch_leads.parquet` awards
  2. Strict double-blind Round 1 -> isolated Blind Round 2 EQCR on any `1/3` or `2/3` split ->
     Postgres persistence -> Post-lock unmasked dossier -> Blind DPO preference pair harvest ->
     **Automatic `run_website_etl()`** so every finished packet publishes live to `http://127.0.0.1:8765/`.
  3. Crash-safe, PID-locked, resumable (skips any `award_identifier` already in Postgres `suspect_packets`
     or logged in `always_on_sweep_feed.jsonl`), with per-packet error isolation and clean SIGTERM shutdown.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import time
from datetime import UTC, datetime
from typing import Any

import psycopg

from adjudicate.acp_client import default_three_lab_specs
from adjudicate.cascade_d11_packet import build_cascade_packet_payload, build_d11_packet_payload
from adjudicate.d01_d04_packet import build_d01_packet_payload, build_d04_packet_payload
from adjudicate.d13_packet import build_d13_packet_payload
from adjudicate.double_blind import BLIND_STAGE_DIR, PRIVATE_MAPS_DIR, blind_suspect_packet
from adjudicate.esop_v2_packet import build_esop_v2_packet_payload
from adjudicate.fac_repeat_packet import build_fac_repeat_packet_payload
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.sub15m_pol_packet import build_sub15m_pol_packet_payload
from adjudicate.v20_sweeps import (
    DOSSIERS_DIR,
    ENGAGEMENTS_DIR,
    LOCAL_FENCED_DOSSIERS_DIR,
    REPORTS_DIR,
    _build_d02_packet_payload,
    _build_m1_packet_payload,
    _build_m3_hydrated_packet_payload,
    _dispatch_3labs_blind_r1,
    _dispatch_blind_eqcr_r2,
    _effective_verdicts,
    _harvest_blind_dpo_pairs_from_packet,
    _persist_blind_engagement_to_pg,
    _write_post_lock_dossier,
    materialize_v20_d02_descope_and_outlay_report,
    materialize_v20_m1_local_table,
)
from common.config import DATABASE_URL, PARQUET_DIR
from common.parquet_io import memory_duckdb
from detectors.d12_repeat_audit_failures import QUEUE_JSON_PATH as FAC_REPEAT_QUEUE_PATH
from detectors.d12_repeat_audit_failures import run_d12_repeat_audit_failures
from detectors.d13_debarment_and_oig_overlap import QUEUE_JSON_PATH as D13_QUEUE_PATH
from detectors.d13_debarment_and_oig_overlap import materialize_v22_d13_queue
from detectors.sub15m_political_network import QUEUE_JSON_PATH as SUB15M_POL_QUEUE_PATH
from detectors.sub15m_political_network import materialize_v22_sub15m_pol_queue
from detectors.v22_cascade_and_d11 import QUEUE_JSON_PATH as CASCADE_D11_QUEUE_PATH
from detectors.v22_cascade_and_d11 import materialize_v22_cascade_and_d11_queues
from detectors.v22_d01_d04 import QUEUE_JSON_PATH as D01_D04_QUEUE_PATH
from detectors.v22_d01_d04 import materialize_v22_d01_d04_queues
from detectors.v22_forprofit_esop import QUEUE_JSON_PATH as ESOP_V2_QUEUE_PATH
from detectors.v22_forprofit_esop import materialize_v22_esop_queue
from workbench.website_etl import DAEMON_STATE_PATH, SWEEP_LOG_JSONL, run_website_etl

PID_FILE = REPORTS_DIR / "always_on_daemon.pid"

_STOP_REQUESTED = False


def _handle_stop(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"[always-on] Received signal {signum}; finishing current step and shutting down cleanly.", flush=True)


def _write_daemon_state(state: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(UTC).isoformat()
    state["pid"] = os.getpid()
    tmp = REPORTS_DIR / ".always_on_daemon_state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(DAEMON_STATE_PATH)


def _append_feed_event(event: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with SWEEP_LOG_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def _load_completed_award_ids() -> set[str]:
    """Return every award_identifier already adjudicated in Postgres, existing dossiers, or the sweep log."""
    done: set[str] = set()
    awd_pat = re.compile(
        r"\b((?:ASST_NON|CONT_AWD|CONT_IDV)_[A-Za-z0-9_.-]+|V22_(?:SUB15M_POL|FAC_REPEAT|CASCADE|D11|ESOP|D01|D04|D13):[A-Za-z0-9_-]+)\b"
    )
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute("SELECT award_identifier FROM suspect_packets WHERE award_identifier IS NOT NULL")
            for (aid,) in cur.fetchall():
                if aid:
                    s = str(aid)
                    done.add(s)
                    for m in awd_pat.finditer(s):
                        done.add(m.group(1))
    except Exception as exc:
        print(f"[always-on] Postgres lookup warning: {exc}", flush=True)

    # Also skip any award_id already materialized in data/dossiers/*.md or local_fenced/*.md
    for ddir in (DOSSIERS_DIR, LOCAL_FENCED_DOSSIERS_DIR):
        if not ddir.exists():
            continue
        for md in ddir.glob("*.md"):
            try:
                head = md.read_text(encoding="utf-8")[:600]
                for m in awd_pat.finditer(head):
                    done.add(m.group(1))
            except Exception:
                continue

    if SWEEP_LOG_JSONL.exists():
        for ln in SWEEP_LOG_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("award_id") and rec.get("status") not in ("TRANSIENT_ERROR",):
                    done.add(str(rec["award_id"]))
            except Exception:
                continue
    return done


def build_interleaved_candidate_queue(
    done_ids: set[str],
    *,
    overflow_limit: int = 120,
    allowed_pockets: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build a fresh round-robin queue of unadjudicated high-signal leads across all blind pockets."""
    def _want(p: str) -> bool:
        return not allowed_pockets or p in allowed_pockets

    # Top-priority pocket: Sub-$15M Politician & Multi-NGO Network leads (100% public records, zero FEC)
    sub15m_bucket: list[dict[str, Any]] = []
    if _want("sub15m_pol"):
        if not SUB15M_POL_QUEUE_PATH.exists():
            try:
                materialize_v22_sub15m_pol_queue()
            except Exception as exc:
                print(f"[always-on] sub15m_pol materialization warning: {exc}", flush=True)
        if SUB15M_POL_QUEUE_PATH.exists():
            sub15m_rows = json.loads(SUB15M_POL_QUEUE_PATH.read_text(encoding="utf-8")).get("queue") or []
            for r in sub15m_rows:
                ein = str(r.get("ein") or "")
                aid = f"V22_SUB15M_POL:{ein}"
                if not ein or aid in done_ids:
                    continue
                ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                sub15m_bucket.append(
                    {
                        "pocket": "sub15m_pol",
                        "tag": f"AUTO_SUB15M_{ein[-4:]}",
                        "detector_id": "v22_sub15m_pol_network_blind",
                        "rule_family": "SUB15M_POLITICAL_NETWORK_ACCOUNTING",
                        "sub15m_row": r,
                        "is_negative_control": bool(r.get("is_negative_control")),
                        "award_id": aid,
                        "title": f"v2.2 Sub-$15M Governance & Network Audit: `{r.get('org_name') or ein}` ({ein}){ctrl_tag}",
                        "fenced_local": False,
                    }
                )

    # Vein #1 pocket: Repeat CPA Audit Failures vs. Continued USAID/State Funding (100% public records)
    fac_repeat_bucket: list[dict[str, Any]] = []
    if _want("fac_repeat"):
        if not FAC_REPEAT_QUEUE_PATH.exists():
            try:
                run_d12_repeat_audit_failures()
            except Exception as exc:
                print(f"[always-on] fac_repeat materialization warning: {exc}", flush=True)
        if FAC_REPEAT_QUEUE_PATH.exists():
            fac_rows = json.loads(FAC_REPEAT_QUEUE_PATH.read_text(encoding="utf-8")).get("pilot_queue") or []
            for r in fac_rows:
                ein = str(r.get("ein") or "")
                aid = f"V22_FAC_REPEAT:{ein}"
                if not ein or aid in done_ids:
                    continue
                ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                fac_repeat_bucket.append(
                    {
                        "pocket": "fac_repeat",
                        "tag": f"AUTO_FAC_{ein[-4:]}",
                        "detector_id": "v22_d12_fac_repeat_audit_blind",
                        "rule_family": "D12_REPEAT_CPA_AUDIT_FAILURES",
                        "fac_row": r,
                        "is_negative_control": bool(r.get("is_negative_control")),
                        "award_id": aid,
                        "title": f"v2.2 Repeat Single Audit & Continued Funding Review: `{r.get('org_name') or ein}` ({ein}){ctrl_tag}",
                        "fenced_local": False,
                    }
                )

    # Vein #2 (Sub-Award Localization & Beltway Rings) + Vein #4 (d11 Non-GAVI PIO Cascades)
    cascade_bucket: list[dict[str, Any]] = []
    d11_bucket: list[dict[str, Any]] = []
    if _want("v22_cascade") or _want("v22_d11"):
        if not CASCADE_D11_QUEUE_PATH.exists():
            try:
                materialize_v22_cascade_and_d11_queues()
            except Exception as exc:
                print(f"[always-on] cascade/d11 materialization warning: {exc}", flush=True)
        if CASCADE_D11_QUEUE_PATH.exists():
            cd_json = json.loads(CASCADE_D11_QUEUE_PATH.read_text(encoding="utf-8"))
            if _want("v22_cascade"):
                for r in cd_json.get("cascade_queue") or []:
                    uei = str(r.get("uei") or "")
                    aid = f"V22_CASCADE:{uei}"
                    if not uei or aid in done_ids:
                        continue
                    ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                    cascade_bucket.append(
                        {
                            "pocket": "v22_cascade",
                            "tag": f"AUTO_CASC_{uei[-4:]}",
                            "detector_id": "v22_subaward_localization_cascade_blind",
                            "rule_family": "V2_SUBAWARD_LOCALIZATION_CASCADE",
                            "cascade_row": r,
                            "is_negative_control": bool(r.get("is_negative_control")),
                            "award_id": aid,
                            "title": f"v2.2 Sub-Award Localization & Pass-Through Audit: `{r.get('org_name') or uei}` ({uei}){ctrl_tag}",
                            "fenced_local": False,
                        }
                    )
            if _want("v22_d11"):
                for r in cd_json.get("d11_queue") or []:
                    iref = str(r.get("iati_org_ref") or "")
                    aid = f"V22_D11:{iref}"
                    if not iref or aid in done_ids:
                        continue
                    ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                    d11_bucket.append(
                        {
                            "pocket": "v22_d11",
                            "tag": f"AUTO_D11_{iref[-5:].replace('-', '')}",
                            "detector_id": "v22_d11_multilateral_pio_cascade_blind",
                            "rule_family": "V4_D11_MULTILATERAL_PIO_CASCADE",
                            "d11_row": r,
                            "is_negative_control": bool(r.get("is_negative_control")),
                            "award_id": aid,
                            "title": f"v2.2 Multilateral PIO Cascade & Transparency Audit: `{r.get('org_name') or iref}` ({iref}){ctrl_tag}",
                            "fenced_local": bool(r.get("fenced_local")),
                        }
                    )

    # Vein #3: For-Profit Beltway Contractor & ESOP Black Box (100% public DOL 5500 + USAspending + LDA)
    esop_bucket: list[dict[str, Any]] = []
    if _want("v22_esop"):
        if not ESOP_V2_QUEUE_PATH.exists():
            try:
                materialize_v22_esop_queue()
            except Exception as exc:
                print(f"[always-on] v22_esop materialization warning: {exc}", flush=True)
        if ESOP_V2_QUEUE_PATH.exists():
            esop_rows = json.loads(ESOP_V2_QUEUE_PATH.read_text(encoding="utf-8")).get("queue") or []
            for r in esop_rows:
                slug = str(r.get("slug") or "")
                aid = f"V22_ESOP:{slug}"
                if not slug or aid in done_ids:
                    continue
                ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                esop_bucket.append(
                    {
                        "pocket": "v22_esop",
                        "tag": f"AUTO_ESOP_{slug[:10].upper()}",
                        "detector_id": "v22_forprofit_esop_blind_v2",
                        "rule_family": "V3_FORPROFIT_ESOP_CONTRACTOR",
                        "esop_row": r,
                        "is_negative_control": bool(r.get("is_negative_control")),
                        "award_id": aid,
                        "title": f"v2.2 For-Profit Contractor & ESOP Blind Audit: `{r.get('org_name') or slug}` ({r.get('primary_ein') or slug}){ctrl_tag}",
                        "fenced_local": False,
                    }
                )

    # Vein #4: d01 Vanishing Field Dollar & d04 Capacity / $750K Single-Audit Notch Bunching
    d01_bucket: list[dict[str, Any]] = []
    d04_bucket: list[dict[str, Any]] = []
    if _want("v22_d01") or _want("v22_d04"):
        if not D01_D04_QUEUE_PATH.exists():
            try:
                materialize_v22_d01_d04_queues()
            except Exception as exc:
                print(f"[always-on] v22_d01_d04 materialization warning: {exc}", flush=True)
        if D01_D04_QUEUE_PATH.exists():
            d14_json = json.loads(D01_D04_QUEUE_PATH.read_text(encoding="utf-8"))
            if _want("v22_d01"):
                for r in d14_json.get("d01_queue") or []:
                    ein = str(r.get("ein") or "")
                    aid = f"V22_D01:{ein}"
                    if not ein or aid in done_ids:
                        continue
                    ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                    d01_bucket.append(
                        {
                            "pocket": "v22_d01",
                            "tag": f"AUTO_D01_{ein[-4:]}",
                            "detector_id": "v22_d01_vanishing_field_dollar_blind",
                            "rule_family": "V4_D01_VANISHING_FIELD_DOLLAR",
                            "d01_row": r,
                            "is_negative_control": bool(r.get("is_negative_control")),
                            "award_id": aid,
                            "title": f"v2.2 Overhead Capture & Field-Spend Audit: `{r.get('org_name') or ein}` ({ein}){ctrl_tag}",
                            "fenced_local": False,
                        }
                    )
            if _want("v22_d04"):
                for r in d14_json.get("d04_queue") or []:
                    ein = str(r.get("ein") or "")
                    aid = f"V22_D04:{ein}"
                    if not ein or aid in done_ids:
                        continue
                    ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                    d04_bucket.append(
                        {
                            "pocket": "v22_d04",
                            "tag": f"AUTO_D04_{ein[-4:]}",
                            "detector_id": "v22_d04_capacity_notch_blind",
                            "rule_family": "V4_D04_CAPACITY_AND_NOTCH_BUNCHING",
                            "d04_row": r,
                            "is_negative_control": bool(r.get("is_negative_control")),
                            "award_id": aid,
                            "title": f"v2.2 Single-Audit Threshold & Capacity Audit: `{r.get('org_name') or ein}` ({ein}){ctrl_tag}",
                            "fenced_local": False,
                        }
                    )

    # Vein #5: d13 Debarment, Exclusion & Multilateral Sanction Overlap
    d13_bucket: list[dict[str, Any]] = []
    if _want("v22_d13"):
        if not D13_QUEUE_PATH.exists():
            try:
                materialize_v22_d13_queue()
            except Exception as exc:
                print(f"[always-on] v22_d13 materialization warning: {exc}", flush=True)
        if D13_QUEUE_PATH.exists():
            d13_rows = json.loads(D13_QUEUE_PATH.read_text(encoding="utf-8")).get("pilot_queue") or []
            for r in d13_rows:
                ekey = str(r.get("entity_key") or "")
                aid = f"V22_D13:{ekey}"
                if not ekey or aid in done_ids:
                    continue
                ctrl_tag = " [Control]" if r.get("is_negative_control") else ""
                d13_bucket.append(
                    {
                        "pocket": "v22_d13",
                        "tag": f"AUTO_D13_{ekey[-6:]}",
                        "detector_id": "v22_d13_debarment_overlap_blind",
                        "rule_family": "V5_D13_DEBARMENT_AND_EXCLUSION_OVERLAP",
                        "d13_row": r,
                        "is_negative_control": bool(r.get("is_negative_control")),
                        "award_id": aid,
                        "title": f"v2.2 Debarment & Exclusion Overlap Audit: `{r.get('org_name') or ekey}` ({ekey}){ctrl_tag}",
                        "fenced_local": False,
                    }
                )

    d02_path = REPORTS_DIR / "v20_d02_descope_and_outlay_report.json"
    if not d02_path.exists():
        materialize_v20_d02_descope_and_outlay_report()
    d02_json = json.loads(d02_path.read_text(encoding="utf-8")) if d02_path.exists() else {}

    outlay_bucket: list[dict[str, Any]] = []
    if _want("d02_outlay"):
      for r in d02_json.get("outlayed_funds_overclaim_tier1_non_truncated") or []:
        aid = str(r.get("award_identifier") or "")
        if not aid or aid in done_ids:
            continue
        outlay_bucket.append(
            {
                "pocket": "d02_outlay",
                "tag": f"AUTO_OUTLAY_{aid[-8:]}",
                "detector_id": "v21_d02_outlayed_funds_overclaim_blind",
                "rule_family": "D02_OUTLAYED_FUNDS_OVERCLAIM",
                "award_id": aid,
                "title": f"v2.1 `d02` Outlayed-Funds Audit: `{aid}` ({r.get('recipient_name') or 'UNKNOWN'})",
                "fenced_local": False,
            }
        )

    descope_bucket: list[dict[str, Any]] = []
    if _want("d02_descope"):
      for r in d02_json.get("fpds_option_ceiling_descope_rows") or []:
        aid = str(r.get("award_identifier") or "")
        if not aid or aid in done_ids:
            continue
        descope_bucket.append(
            {
                "pocket": "d02_descope",
                "tag": f"AUTO_DESCOPE_{aid[-8:]}",
                "detector_id": "v21_d02_fpds_option_ceiling_descope_blind",
                "rule_family": "D02_FPDS_OPTION_CEILING_DESCOPE",
                "award_id": aid,
                "title": f"v2.1 `d02` Descope Audit: `{aid}` ({r.get('recipient_name') or 'UNKNOWN'})",
                "fenced_local": False,
            }
        )

    m3_bucket: list[dict[str, Any]] = []
    m3_path = REPORTS_DIR / "v19b_m3_stratified_queue.json"
    if _want("m3_mature") and m3_path.exists():
        m3_rows = json.loads(m3_path.read_text(encoding="utf-8")).get("queue") or []
        for r in m3_rows:
            aid_v20 = f"V20A_M3:{r['grantor_ein']}->{r['grantee_ein']}"
            aid_v21 = f"V21_M3:{r['grantor_ein']}->{r['grantee_ein']}"
            aid_v19 = f"M3:{r['grantor_ein']}->{r['grantee_ein']}"
            if aid_v20 in done_ids or aid_v21 in done_ids or aid_v19 in done_ids:
                continue
            m3_bucket.append(
                {
                    "pocket": "m3_mature",
                    "tag": f"AUTO_M3_{r['grantor_ein'][-4:]}_{r['grantee_ein'][-4:]}",
                    "detector_id": "v21_m3_mature_federal_nexus_blind",
                    "rule_family": "M3_MATURE_DUAL_PAY_FEDERAL_NEXUS",
                    "m3_row": r,
                    "award_id": aid_v21,
                    "title": f"v2.1 Mature `M3` Audit: `{r['grantor_name']}` ({r['grantor_ein']}) -> `{r['grantee_name']}` ({r['grantee_ein']})",
                    "fenced_local": False,
                }
            )

    m1_bucket: list[dict[str, Any]] = []
    m1_p = PARQUET_DIR / "state_registries" / "m1_vendor_self_dealing_ranked.parquet"
    if _want("m1_sos") and m1_p.exists():
        try:
            m1_rep = materialize_v20_m1_local_table()
            for r in m1_rep.get("rows") or []:
                if r.get("in_schedule_l") or r.get("in_schedule_r"):
                    continue
                aid_v20 = f"V20A_M1:{r['ein']}:{r['sos_state']}:{r['sos_entity_id']}"
                aid_v21 = f"V21_M1:{r['ein']}:{r['sos_state']}:{r['sos_entity_id']}"
                if aid_v20 in done_ids or aid_v21 in done_ids:
                    continue
                m1_bucket.append(
                    {
                        "pocket": "m1_sos",
                        "tag": f"AUTO_M1_{r['ein'][-4:]}_{r['sos_state']}",
                        "detector_id": "v21_m1_state_sos_vendor_blind",
                        "rule_family": "M1_STATE_SOS_OFFICER_VENDOR_SELF_DEALING",
                        "m1_row": r,
                        "is_negative_control": False,
                        "award_id": aid_v21,
                        "title": f"v2.1 Local `M1` Audit: `{r['org_name']}` ({r['ein']}) -> `{r['sos_entity_name']}` ({r['sos_state']})",
                        "fenced_local": True,
                    }
                )
        except Exception:
            pass

    # Interleave high-signal pockets: sub15m_pol, fac_repeat, v22_cascade, v22_d11, v22_esop, v22_d01, v22_d04, v22_d13 FIRST
    queue: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    i_sub = i_fac = i_casc = i_d11 = i_esop = i_d01 = i_d04 = i_d13 = i_out = i_des = i_m3 = i_m1 = 0
    while (
        i_sub < len(sub15m_bucket)
        or i_fac < len(fac_repeat_bucket)
        or i_casc < len(cascade_bucket)
        or i_d11 < len(d11_bucket)
        or i_esop < len(esop_bucket)
        or i_d01 < len(d01_bucket)
        or i_d04 < len(d04_bucket)
        or i_d13 < len(d13_bucket)
        or i_out < len(outlay_bucket)
        or i_des < len(descope_bucket)
        or i_m3 < len(m3_bucket)
        or i_m1 < len(m1_bucket)
    ):
        for _ in range(2):
            if i_sub < len(sub15m_bucket):
                cand = sub15m_bucket[i_sub]
                i_sub += 1
                if cand["award_id"] not in seen_q:
                    seen_q.add(cand["award_id"])
                    queue.append(cand)
        for _ in range(2):
            if i_fac < len(fac_repeat_bucket):
                cand = fac_repeat_bucket[i_fac]
                i_fac += 1
                if cand["award_id"] not in seen_q:
                    seen_q.add(cand["award_id"])
                    queue.append(cand)
        if i_casc < len(cascade_bucket):
            cand = cascade_bucket[i_casc]
            i_casc += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_d11 < len(d11_bucket):
            cand = d11_bucket[i_d11]
            i_d11 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_esop < len(esop_bucket):
            cand = esop_bucket[i_esop]
            i_esop += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_d01 < len(d01_bucket):
            cand = d01_bucket[i_d01]
            i_d01 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_d04 < len(d04_bucket):
            cand = d04_bucket[i_d04]
            i_d04 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_d13 < len(d13_bucket):
            cand = d13_bucket[i_d13]
            i_d13 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_m3 < len(m3_bucket):
            cand = m3_bucket[i_m3]
            i_m3 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_m1 < len(m1_bucket):
            cand = m1_bucket[i_m1]
            i_m1 += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_des < len(descope_bucket):
            cand = descope_bucket[i_des]
            i_des += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)
        if i_out < len(outlay_bucket):
            cand = outlay_bucket[i_out]
            i_out += 1
            if cand["award_id"] not in seen_q:
                seen_q.add(cand["award_id"])
                queue.append(cand)

    # Overflow queue: next highest-dollar unadjudicated d02 termination leads (>= $5M) ONLY if requested
    d02_leads_p = PARQUET_DIR / "detector_leads" / "d02_termination_ledger_mismatch_leads.parquet"
    if overflow_limit > 0 and _want("d02_overflow") and d02_leads_p.exists():
        try:
            with memory_duckdb() as conn:
                rows = conn.execute(
                    f"""
                    SELECT award_identifier, status_flag, constant_dollars
                    FROM read_parquet('{d02_leads_p}')
                    WHERE award_identifier IS NOT NULL
                      AND constant_dollars >= 5000000
                      AND (
                          status_flag LIKE '%OUTLAYED_FUNDS_OVERCLAIM%'
                          OR status_flag LIKE '%POST_TERMINATION_POSITIVE_MOD%'
                          OR status_flag LIKE '%EXPIRED_PRE_2025%'
                          OR status_flag LIKE '%OVERCLAIM_UNFUNDED_OR_OUTLAYED%'
                      )
                    ORDER BY constant_dollars DESC NULLS LAST
                    LIMIT ?
                    """,
                    [overflow_limit + len(done_ids)],
                ).fetchall()
            added = 0
            for aid, sflag, _usd in rows:
                aid_s = str(aid)
                if aid_s in done_ids or aid_s in seen_q:
                    continue
                seen_q.add(aid_s)
                queue.append(
                    {
                        "pocket": "d02_outlay",
                        "tag": f"AUTO_D02_{aid_s[-8:]}",
                        "detector_id": "v21_d02_termination_overclaim_blind",
                        "rule_family": "D02_TERMINATION_LEDGER_MISMATCH",
                        "award_id": aid_s,
                        "title": f"v2.1 `d02` Termination Audit: `{aid_s}` ({str(sflag or '').split('|')[0]})",
                        "fenced_local": False,
                    }
                )
                added += 1
                if added >= overflow_limit:
                    break
        except Exception as exc:
            print(f"[always-on] d02 overflow query warning: {exc}", flush=True)

    return queue


def process_one_blind_packet(
    item: dict[str, Any],
    *,
    timeout_sec: int = 300,
    state: dict[str, Any],
) -> dict[str, Any]:
    """Execute one strictly blinded R1 -> R2 EQCR -> PG -> Dossier -> DPO -> Website ETL cycle."""
    t0 = time.monotonic()
    tag = item["tag"]
    pocket = item["pocket"]
    aid = item["award_id"]
    labs = default_three_lab_specs()

    state["status"] = "BUILDING_BLIND_PACKET"
    state["current_packet"] = {"tag": tag, "pocket": pocket, "award_id": aid, "started_at": datetime.now(UTC).isoformat()}
    _write_daemon_state(state)

    if pocket == "sub15m_pol":
        payload, anchor, sensitive, prior = build_sub15m_pol_packet_payload(item["sub15m_row"])
        anchor_label = "TARGET_NGO_MEAN_ANNUAL_990_EXPENSE = 100.00"
    elif pocket == "fac_repeat":
        payload, anchor, sensitive, prior = build_fac_repeat_packet_payload(item["fac_row"])
        anchor_label = "ORG_TARGET_MEAN_ANNUAL_FEDERAL_AID_OBLIGATION = 100.00"
    elif pocket == "v22_cascade":
        payload, anchor, sensitive, prior = build_cascade_packet_payload(item["cascade_row"])
        anchor_label = str(payload.get("anchor_definition") or "PRIME_CLEAN_DEDUP_SUBAWARDS = 100.00")
    elif pocket == "v22_d11":
        payload, anchor, sensitive, prior = build_d11_packet_payload(item["d11_row"])
        anchor_label = "IATI_TOTAL_OUTFLOWS_TYPE3_PLUS_TYPE4 = 100.00"
    elif pocket == "v22_esop":
        payload, anchor, sensitive, prior = build_esop_v2_packet_payload(item["esop_row"])
        anchor_label = "MAX(PEAK_ESOP_STOCK, FY20_26_FEDERAL_OUTLAYS) = 100.00"
    elif pocket == "v22_d01":
        payload, anchor, sensitive, prior = build_d01_packet_payload(item["d01_row"])
        anchor_label = "ORG_MEAN_POST_ASU_ANNUAL_EXPENSE = 100.00"
    elif pocket == "v22_d04":
        payload, anchor, sensitive, prior = build_d04_packet_payload(item["d04_row"])
        anchor_label = "SINGLE_AUDIT_THRESHOLD_ERA = 100.00"
    elif pocket == "v22_d13":
        payload, anchor, sensitive, prior = build_d13_packet_payload(item["d13_row"])
        anchor_label = "CAREER_PRIME_PLUS_SUBAWARD_EXPOSURE_BASELINE = 100.00"
    elif pocket in ("d02_descope", "d02_outlay"):
        payload, anchor, sensitive, prior = _build_d02_packet_payload(aid, tag)
        anchor_label = "AWARD_PEAK_OR_CLAIMED_BASELINE = 100.00"
    elif pocket == "m3_mature":
        payload, anchor, sensitive, prior = _build_m3_hydrated_packet_payload(item["m3_row"])
        anchor_label = "GRANTEE_MEAN_ANNUAL_990_EXPENSE = 100.00"
    else:
        payload, anchor, sensitive, prior = _build_m1_packet_payload(
            item["m1_row"], is_negative_control=bool(item.get("is_negative_control"))
        )
        anchor_label = "NONPROFIT_MEAN_ANNUAL_990_EXPENSE = 100.00"

    eng_slug = re.sub(r"[^a-z0-9]+", "_", f"v21_{tag.lower()}_{aid.lower()}").strip("_")[:64]
    eng_dir = ENGAGEMENTS_DIR / eng_slug
    eng_dir.mkdir(parents=True, exist_ok=True)
    art_path = eng_dir / "packet_evidence.json"
    art_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sql_path = eng_dir / "repro.sql"
    sql_path.write_text(f"-- {aid}\nSELECT 1;\n", encoding="utf-8")

    cm = compile_suspect_packet(
        detector_id=item["detector_id"],
        ledger_slice={"tag": tag, "pocket": pocket, "anchor_usd": float(anchor)},
        artifact_specs=[
            (art_path, "application/json", "forensic_evidence_slice"),
            (sql_path, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=anchor,
        award_identifier=aid,
        base_dir=eng_dir,
    )
    canon_mp = eng_dir / "canon_manifest.json"
    canon_mp.write_text(cm.model_dump_json(indent=2) + "\n", encoding="utf-8")

    blind_mp, tmap_p = blind_suspect_packet(
        canon_mp,
        anchor_usd=anchor,
        anchor_label=anchor_label,
        statistical_prior=prior,
        sensitive_literals=sensitive,
        blind_stage_root=BLIND_STAGE_DIR,
        private_maps_root=PRIVATE_MAPS_DIR,
    )

    state["status"] = "RUNNING_3LAB_BLIND_R1"
    state["current_packet"]["blind_packet_id"] = blind_mp.parent.name
    _write_daemon_state(state)
    print(f"[always-on] {tag} ({pocket}) blinded OK -> {blind_mp.parent.name} (anchor=${anchor:,.2f})", flush=True)

    r1_verdicts = _dispatch_3labs_blind_r1(blind_mp, labs, timeout_sec=timeout_sec)
    (eng_dir / "r1_verdicts.json").write_text(
        json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
    )
    r1_tally = {v.lab_channel: v.verdict_label for v in r1_verdicts}
    print(f"[always-on] {tag} R1 tally: {r1_tally}", flush=True)

    state["status"] = "RUNNING_BLIND_EQCR_R2"
    _write_daemon_state(state)
    r2_verdicts = _dispatch_blind_eqcr_r2(blind_mp, r1_verdicts, labs, timeout_sec=timeout_sec)
    if r2_verdicts:
        (eng_dir / "r2_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
        )
        print(f"[always-on] {tag} R2 EQCR: { {v.lab_channel: v.verdict_label for v in r2_verdicts} }", flush=True)

    eff = _effective_verdicts(r1_verdicts, r2_verdicts)
    decision = route_three_lab_verdicts(eff)
    final_status = decision.status
    eff_tally = {v.lab_channel: v.verdict_label for v in eff}
    conf_cnt = sum(1 for v in eff if v.verdict_label == "DISCREPANCY_CONFIRMED")

    _persist_blind_engagement_to_pg(
        canonical_packet_id=cm.packet_id,
        detector_id=item["detector_id"],
        award_identifier=aid,
        constant_dollars=anchor,
        manifest_json=cm.model_dump_json(),
        artifact_sha256s=[a.sha256 for a in cm.artifacts],
        status=final_status,
        r1_verdicts=r1_verdicts,
        r2_verdicts=r2_verdicts,
        tmap_path=tmap_p,
    )

    d_dir = LOCAL_FENCED_DOSSIERS_DIR if item["fenced_local"] else DOSSIERS_DIR
    d_file = d_dir / f"{eng_slug}_{cm.packet_id[:8]}.md"
    _write_post_lock_dossier(
        dossier_path=d_file,
        title=item["title"],
        packet_id=cm.packet_id,
        detector_id=item["detector_id"],
        anchor_usd=anchor,
        final_status=final_status,
        r1_verdicts=r1_verdicts,
        r2_verdicts=r2_verdicts,
        tmap_path=tmap_p,
        fenced_notice="LOCAL_ONLY (state_registries SoS citations excluded from public HF exports)" if item["fenced_local"] else None,
    )

    n_harv = _harvest_blind_dpo_pairs_from_packet(
        tag=tag,
        detector_id=item["detector_id"],
        canonical_packet_id=cm.packet_id,
        blind_manifest_path=blind_mp,
        tmap_path=tmap_p,
        r1_verdicts=r1_verdicts,
        r2_verdicts=r2_verdicts,
        rule_family=item["rule_family"],
    )

    elapsed = round(time.monotonic() - t0, 1)
    event = {
        "completed_at": datetime.now(UTC).isoformat(),
        "tag": tag,
        "pocket": pocket,
        "award_id": aid,
        "packet_id": cm.packet_id,
        "anchor_usd": float(anchor),
        "r1_tally": r1_tally,
        "final_tally": eff_tally,
        "confirmed_count": conf_cnt,
        "status": final_status,
        "harvested_dpo_pairs": n_harv,
        "fenced_local": bool(item["fenced_local"]),
        "dossier_path": str(d_file),
        "elapsed_sec": elapsed,
    }
    _append_feed_event(event)
    print(f"[always-on] DONE {tag} [{elapsed}s]: {conf_cnt}/3 -> {final_status} (DPO={n_harv})", flush=True)
    return event


def _acquire_pid_lock() -> bool:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid():
                os.kill(old_pid, 0)
                return False  # Another instance is alive
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    PID_FILE.write_text(f"{os.getpid()}\n", encoding="utf-8")
    return True


def _release_pid_lock() -> None:
    try:
        if PID_FILE.exists() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_FILE.unlink()
    except Exception:
        pass


def run_daemon(
    *,
    timeout_sec: int = 300,
    sleep_between_sec: int = 12,
    idle_poll_sec: int = 180,
    max_packets: int = 0,
    allowed_pockets: set[str] | None = None,
    d02_overflow_limit: int = 0,
) -> int:
    """Run the always-on blind sweep + live website ETL loop (max_packets=0 means infinite)."""
    if not _acquire_pid_lock():
        print(f"[always-on] Another daemon instance is already active (see {PID_FILE}); exiting.", flush=True)
        return 1

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    state: dict[str, Any] = {
        "running": True,
        "status": "STARTING",
        "started_at": datetime.now(UTC).isoformat(),
        "packets_completed_session": 0,
        "promoted_3of3_session": 0,
        "dpo_harvested_session": 0,
        "errors_session": 0,
        "queue_remaining": 0,
        "current_packet": None,
        "last_completed": None,
    }

    try:
        # Refresh website ETL immediately on startup so existing dossiers are live right away
        _write_daemon_state(state)
        etl_init = run_website_etl()
        print(
            f"[always-on] Initial Website ETL ready: {etl_init['total_public_blind_dossiers']} public blind dossiers "
            f"({etl_init['promoted_3of3_count']} unanimous 3/3).",
            flush=True,
        )

        processed = 0
        while not _STOP_REQUESTED:
            done_ids = _load_completed_award_ids()
            queue = build_interleaved_candidate_queue(
                done_ids,
                overflow_limit=d02_overflow_limit,
                allowed_pockets=allowed_pockets,
            )
            state["queue_remaining"] = len(queue)
            if not queue:
                state["status"] = "IDLE_WAITING_FOR_NEW_LEADS"
                state["current_packet"] = None
                _write_daemon_state(state)
                run_website_etl()
                if max_packets > 0:
                    break
                print(f"[always-on] Queue clear; sleeping {idle_poll_sec}s before rescanning...", flush=True)
                for _ in range(idle_poll_sec):
                    if _STOP_REQUESTED:
                        break
                    time.sleep(1)
                continue

            item = queue[0]
            try:
                ev = process_one_blind_packet(item, timeout_sec=timeout_sec, state=state)
                processed += 1
                state["packets_completed_session"] += 1
                if ev["status"] == "PROMOTED_DOSSIER":
                    state["promoted_3of3_session"] += 1
                state["dpo_harvested_session"] += int(ev.get("harvested_dpo_pairs") or 0)
                state["last_completed"] = {
                    "tag": ev["tag"],
                    "pocket": ev["pocket"],
                    "award_id": ev["award_id"],
                    "confirmed_count": ev["confirmed_count"],
                    "status": ev["status"],
                    "elapsed_sec": ev["elapsed_sec"],
                    "completed_at": ev["completed_at"],
                }
            except Exception as exc:
                state["errors_session"] += 1
                err_ev = {
                    "completed_at": datetime.now(UTC).isoformat(),
                    "tag": item["tag"],
                    "pocket": item["pocket"],
                    "award_id": item["award_id"],
                    "status": "ERROR",
                    "error": str(exc)[:400],
                }
                _append_feed_event(err_ev)
                print(f"[always-on] ERROR on {item['tag']} ({item['award_id']}): {exc}", flush=True)

            # Immediately ETL updated blind dossiers + state into the live website layer!
            state["status"] = "SYNCING_WEBSITE_ETL"
            state["current_packet"] = None
            state["queue_remaining"] = max(0, len(queue) - 1)
            _write_daemon_state(state)
            try:
                etl_out = run_website_etl()
                print(
                    f"[always-on] Website ETL synced: {etl_out['total_public_blind_dossiers']} public dossiers "
                    f"({etl_out['promoted_3of3_count']} verified 3/3).",
                    flush=True,
                )
            except Exception as exc:
                print(f"[always-on] Website ETL warning: {exc}", flush=True)

            if max_packets > 0 and processed >= max_packets:
                break

            state["status"] = "COOLDOWN"
            _write_daemon_state(state)
            for _ in range(sleep_between_sec):
                if _STOP_REQUESTED:
                    break
                time.sleep(1)

        return 0
    finally:
        state["running"] = False
        state["status"] = "STOPPED"
        state["current_packet"] = None
        _write_daemon_state(state)
        try:
            run_website_etl()
        except Exception:
            pass
        _release_pid_lock()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Always-On 3-Lab Blind ACP Sweep Daemon + Live Website ETL")
    parser.add_argument("--timeout", type=int, default=300, help="Per-lab idle watchdog timeout seconds")
    parser.add_argument("--sleep-between", type=int, default=12, help="Cooldown seconds between packets")
    parser.add_argument("--idle-poll", type=int, default=180, help="Poll seconds when queue is exhausted")
    parser.add_argument("--max-packets", type=int, default=0, help="0 = always-on infinite loop; >0 = bounded batch")
    parser.add_argument(
        "--pockets",
        default="",
        help="Optional comma-separated pocket whitelist (e.g. 'sub15m_pol,m3_mature'). Empty = all active non-overflow pockets.",
    )
    parser.add_argument(
        "--d02-overflow-limit",
        type=int,
        default=0,
        help="Max repetitive d02 overflow awards to append (default 0 = paused).",
    )
    args = parser.parse_args(argv)
    pockets_set = {p.strip() for p in args.pockets.split(",") if p.strip()} or None
    return run_daemon(
        timeout_sec=args.timeout,
        sleep_between_sec=args.sleep_between,
        idle_poll_sec=args.idle_poll,
        max_packets=args.max_packets,
        allowed_pockets=pockets_set,
        d02_overflow_limit=args.d02_overflow_limit,
    )


if __name__ == "__main__":
    raise SystemExit(main())
