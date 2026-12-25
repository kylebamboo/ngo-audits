"""Step 2: Stratified 50-packet 3-lab blind ACP sweep + auto-EQCR Round 2 + Buzz #ngo-usaid-dossiers publisher."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from adjudicate.acp_client import (
    default_three_lab_specs,
    run_blind_packet_review,
    run_eqcr_cross_exam_round2,
)
from adjudicate.dry_run import (
    CROSS_EXAM_DIR,
    DETECTOR_PRS_DIR,
    DOSSIERS_DIR,
    PACKETS_DIR,
    VERDICTS_DIR,
    _build_local_evidence_slice,
    _classify_dossier_category,
    _record_artifact_pg,
    _render_dossier_markdown,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import SuspectPacketManifest, VerdictJSON
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.budget import PostgresHarvesterBudget, map_http_or_gate_to_gap_reason
from harvester.transport import (
    BudgetCircuitOpen,
    HarvesterBudgetState,
    fetch_httpx_first,
    save_content_addressed,
)

SWEEP50_DIR = ARTIFACTS_DIR / "sweep50"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def select_stratified_50_leads(
    *,
    parquet_root: Path = PARQUET_DIR,
    database_url: str = DATABASE_URL,
) -> list[dict[str, Any]]:
    """Select 50 previously unadjudicated M3-passing leads across exact stratified quotas:
    - 24 d02: 8 POST_TERMINATION_POSITIVE_MOD + 8 EXPIRED_PRE_2025_01_20 + 8 OVERCLAIM_UNFUNDED_OR_OUTLAYED
    -  1 d03: the $15.14M USAID BHA -> State Sudan transfer
    - 15 d04: 10 MISSING_SINGLE_AUDIT + 5 EXCESS_CONCURRENT_WEEKLY_HOURS
    - 10 d05: 10 multi-field table clones
    """
    already_seen: set[tuple[str, str]] = set()
    try:
        with psycopg.connect(database_url) as pg:
            with pg.cursor() as cur:
                cur.execute(
                    "SELECT detector_id, award_identifier FROM suspect_packets "
                    "WHERE award_identifier IS NOT NULL AND status IN ('PROMOTED_DOSSIER','CROSS_EXAM','ROUTED_DETECTOR_PR')"
                )
                for det_id, awd in cur.fetchall():
                    already_seen.add((str(det_id), str(awd)))
    except Exception:
        pass

    leads_dir = parquet_root / "detector_leads"
    selected: list[dict[str, Any]] = []
    chosen_keys: set[tuple[str, str]] = set(already_seen)

    cols = [
        "detector_id", "canonical_entity_id", "ein", "uei", "award_identifier",
        "fiscal_year", "constant_dollars", "score", "status_flag", "evidence_json",
    ]

    def _pull(det_id: str, where_sql: str, quota: int, stratum_label: str) -> int:
        fp = leads_dir / f"{det_id}_leads.parquet"
        if not fp.exists():
            return 0
        added = 0
        with memory_duckdb() as conn:
            rows = conn.execute(
                f"""
                SELECT detector_id, canonical_entity_id, ein, uei, award_identifier,
                       fiscal_year, constant_dollars, score, status_flag, evidence_json
                FROM read_parquet('{_esc(fp)}')
                WHERE {where_sql}
                ORDER BY constant_dollars DESC NULLS LAST, score DESC NULLS LAST, award_identifier ASC
                """
            ).fetchall()
        for r in rows:
            if added >= quota:
                break
            item = dict(zip(cols, r, strict=True))
            key = (det_id, str(item["award_identifier"] or item["ein"] or ""))
            if key in chosen_keys:
                continue
            chosen_keys.add(key)
            item["stratum"] = stratum_label
            selected.append(item)
            added += 1
        return added

    # 1. d02 (8 + 8 + 8 = 24)
    _pull("d02_termination_ledger_mismatch", "status_flag LIKE '%POST_TERMINATION_POSITIVE_MOD%'", 8, "d02_post_term_mod")
    _pull("d02_termination_ledger_mismatch", "status_flag LIKE '%EXPIRED_PRE_2025_01_20%'", 8, "d02_expired_pre_cutoff")
    _pull("d02_termination_ledger_mismatch", "status_flag LIKE '%OVERCLAIM_UNFUNDED_OR_OUTLAYED%'", 8, "d02_ceiling_overclaim")

    # 2. d03 (1 — the $15.14M USAID BHA -> State Sudan transfer)
    _pull("d03_award_reincarnation", "TRUE", 1, "d03_sudan_reincarnation")

    # 3. d04 (10 + 5 = 15)
    _pull("d04_capacity_and_notch_bunching", "status_flag = 'MISSING_SINGLE_AUDIT'", 10, "d04_missing_single_audit")
    _pull("d04_capacity_and_notch_bunching", "status_flag = 'EXCESS_CONCURRENT_WEEKLY_HOURS'", 5, "d04_excess_weekly_hours")

    # 4. d05 (10 multi-field clones)
    _pull("d05_table_clone_and_entropy", "TRUE", 10, "d05_table_clone")

    return selected


def prepare_sweep50_packets(
    *,
    parquet_root: Path = PARQUET_DIR,
    database_url: str = DATABASE_URL,
) -> dict[str, Any]:
    """Harvest primary artifacts httpx-first and compile stratified 50 Suspect Packets (resumable)."""
    SWEEP50_DIR.mkdir(parents=True, exist_ok=True)
    PACKETS_DIR.mkdir(parents=True, exist_ok=True)
    idx_path = SWEEP50_DIR / "sweep50_index.json"
    if idx_path.exists():
        existing = json.loads(idx_path.read_text(encoding="utf-8"))
        if existing.get("packet_count", 0) >= 40:
            return existing

    run_id = str(uuid.uuid4())
    pg_budget = PostgresHarvesterBudget(run_id=run_id, database_url=database_url)
    mem_budget = HarvesterBudgetState()
    leads = select_stratified_50_leads(parquet_root=parquet_root, database_url=database_url)
    packet_summaries: list[dict[str, Any]] = []

    with psycopg.connect(database_url, autocommit=True) as pg:
        with pg.cursor() as cur:
            for lead in leads:
                t0 = time.monotonic()
                packet_id = str(uuid.uuid4())
                det_id = str(lead["detector_id"])
                awd = lead.get("award_identifier")
                const_usd = Decimal(str(round(float(lead.get("constant_dollars") or 0.0), 2)))

                canon_id = lead.get("canonical_entity_id")
                valid_canon_id: str | None = None
                if canon_id:
                    cur.execute(
                        "SELECT canonical_entity_id::text FROM entity_crosswalk WHERE canonical_entity_id::text = %s",
                        (str(canon_id),),
                    )
                    row = cur.fetchone()
                    if row:
                        valid_canon_id = row[0]

                context, repro_sql, urls_to_fetch = _build_local_evidence_slice(lead, parquet_root=parquet_root)
                ev_bytes = (json.dumps(context, indent=2, default=str) + "\n").encode("utf-8")
                ev_sha, ev_path = save_content_addressed(ev_bytes, ".json")
                _record_artifact_pg(
                    cur,
                    sha256=ev_sha,
                    source_url=f"local://parquet/{det_id}/{packet_id}",
                    final_url=None,
                    media_type="application/json",
                    byte_size=len(ev_bytes),
                    local_path=ev_path,
                    transport_used="httpx",
                    extracted_meta={"role": "primary_ledger_slice", "stratum": lead.get("stratum")},
                )
                sql_bytes = repro_sql.encode("utf-8")
                sql_sha, sql_path = save_content_addressed(sql_bytes, ".sql")
                _record_artifact_pg(
                    cur,
                    sha256=sql_sha,
                    source_url=f"local://sql/{det_id}/{packet_id}",
                    final_url=None,
                    media_type="text/plain",
                    byte_size=len(sql_bytes),
                    local_path=sql_path,
                    transport_used="httpx",
                    extracted_meta={"role": "reproducible_duckdb_query"},
                )

                artifact_specs: list[tuple[Path, str, str]] = [
                    (ev_path, "application/json", "primary_ledger_slice"),
                    (sql_path, "text/plain", "reproducible_duckdb_query"),
                ]
                harvest_records: list[dict[str, Any]] = []
                packet_proxy_mb = 0.0

                for url, role in urls_to_fetch[:1]:
                    domain = urllib.parse.urlparse(url).netloc or "unknown"
                    cur.execute(
                        """
                        INSERT INTO dark_edge_queue (
                            detector_id, canonical_entity_id, target_url, target_domain,
                            artifact_kind, expected_value_score, constant_dollar_exposure, status, attempts
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'IN_PROGRESS', 1)
                        RETURNING task_id::text
                        """,
                        (det_id, valid_canon_id, url, domain, role, float(lead.get("score") or 0.0), const_usd),
                    )
                    task_id = cur.fetchone()[0]
                    try:
                        pg_budget.assert_within_budget()
                        allow_cdp = os.environ.get("USAID_ENABLE_CDP_FALLBACK", "").strip().lower() in ("1", "true", "yes")
                        res = fetch_httpx_first(
                            url,
                            allow_cdp_fallback=allow_cdp,
                            budget=mem_budget,
                            timeout_seconds=20.0,
                        )
                        tel = res.telemetry or {}
                        valid_sid = None
                        if tel.get("session_id"):
                            try:
                                valid_sid = str(uuid.UUID(str(tel["session_id"])))
                            except ValueError:
                                valid_sid = None
                        pg_budget.record_usage(
                            transport=res.transport_used,
                            task_id=task_id,
                            proxy_used_mb=float(tel.get("proxy_used_mb") or 0.0),
                            browser_minutes=float(tel.get("browser_minutes") or 0.0),
                            proxy_cost_usd=float(tel.get("proxy_cost_usd") or 0.0),
                            browser_cost_usd=float(tel.get("browser_cost_usd") or 0.0),
                            proxy_mode=str(tel.get("proxy_mode") or "direct"),
                            browser_session_id=valid_sid,
                        )
                        if res.status == "COMPLETED" and res.local_path and res.sha256:
                            _record_artifact_pg(
                                cur,
                                sha256=res.sha256,
                                source_url=url,
                                final_url=res.final_url,
                                media_type=res.media_type or "application/json",
                                byte_size=res.byte_size,
                                local_path=res.local_path,
                                transport_used=res.transport_used,
                                extracted_meta={"role": role},
                            )
                            cur.execute(
                                "UPDATE dark_edge_queue SET status='COMPLETED', artifact_sha256=%s, updated_at=now() WHERE task_id=%s::uuid",
                                (res.sha256, task_id),
                            )
                            if res.sha256 not in {hashlib.sha256(p.read_bytes()).hexdigest() for p, _, _ in artifact_specs}:
                                artifact_specs.append((res.local_path, res.media_type or "application/json", role))
                            harvest_records.append(
                                {"url": url, "status": "COMPLETED", "transport": res.transport_used, "sha256": res.sha256}
                            )
                        else:
                            gap = map_http_or_gate_to_gap_reason(
                                status_code=None,
                                captcha_detected=(res.gap_reason == "CAPTCHA_BLOCKED"),
                            )
                            cur.execute(
                                "UPDATE dark_edge_queue SET status='UNSCREENED_ARTIFACT_GAP', gap_reason=%s, updated_at=now() WHERE task_id=%s::uuid",
                                (gap, task_id),
                            )
                            harvest_records.append({"url": url, "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": gap})
                    except BudgetCircuitOpen:
                        harvest_records.append({"url": url, "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "BUDGET_CIRCUIT_OPEN"})

                manifest = compile_suspect_packet(
                    detector_id=det_id,
                    ledger_slice={
                        "stratum": lead.get("stratum"),
                        "status_flag": lead["status_flag"],
                        "score": float(lead.get("score") or 0.0),
                        "fiscal_year": lead.get("fiscal_year"),
                        "ein": lead.get("ein"),
                        "uei": lead.get("uei"),
                        "evidence": json.loads(lead["evidence_json"]) if lead.get("evidence_json") else {},
                        "harvest_log": harvest_records,
                    },
                    artifact_specs=artifact_specs[:8],
                    constant_dollars=const_usd,
                    canonical_entity_id=valid_canon_id,
                    award_identifier=str(awd) if awd else None,
                    packet_id=packet_id,
                    base_dir=REPO_ROOT,
                )
                packet_path = PACKETS_DIR / f"{packet_id}.json"
                packet_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

                cur.execute(
                    """
                    INSERT INTO suspect_packets (
                        packet_id, detector_id, canonical_entity_id, award_identifier,
                        constant_dollars, manifest_json, artifact_sha256s, status
                    ) VALUES (%s::uuid, %s, %s, %s, %s, %s::jsonb, %s, 'QUEUED')
                    ON CONFLICT (packet_id) DO NOTHING
                    """,
                    (
                        packet_id, det_id, valid_canon_id, manifest.award_identifier,
                        const_usd, manifest.model_dump_json(), [a.sha256 for a in manifest.artifacts],
                    ),
                )
                packet_summaries.append(
                    {
                        "packet_id": packet_id,
                        "packet_path": str(packet_path),
                        "stratum": lead.get("stratum"),
                        "detector_id": det_id,
                        "status_flag": lead["status_flag"],
                        "award_identifier": manifest.award_identifier,
                        "ein": lead.get("ein"),
                        "constant_dollars": float(const_usd),
                        "artifact_count": len(manifest.artifacts),
                        "proxy_used_mb": packet_proxy_mb,
                        "wall_clock_seconds": round(time.monotonic() - t0, 3),
                    }
                )

    strata_counts: dict[str, int] = {}
    for p in packet_summaries:
        s = str(p["stratum"])
        strata_counts[s] = strata_counts.get(s, 0) + 1

    index = {
        "run_id": run_id,
        "packet_count": len(packet_summaries),
        "strata_counts": strata_counts,
        "total_proxy_mb": 0.0,
        "total_harvester_usd": 0.0,
        "packets": packet_summaries,
    }
    idx_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def _publish_to_buzz(channel_id: str, content: str) -> None:
    if not channel_id:
        return
    try:
        subprocess.run(
            ["buzz", "messages", "send", "--channel", channel_id, "--content", content[:3500]],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception:
        pass


def run_stratified_sweep50(
    *,
    timeout_seconds: float = 240.0,
    packet_workers: int = 2,
    publish_buzz: bool = True,
    database_url: str = DATABASE_URL,
) -> dict[str, Any]:
    """Execute full stratified 50-packet 3-lab blind ACP review + automatic Round-2 EQCR + Buzz dossier publish."""
    index = prepare_sweep50_packets(database_url=database_url)
    VERDICTS_DIR.mkdir(parents=True, exist_ok=True)
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    CROSS_EXAM_DIR.mkdir(parents=True, exist_ok=True)
    DETECTOR_PRS_DIR.mkdir(parents=True, exist_ok=True)

    specs = default_three_lab_specs()
    specs_by_ch = {s.lab_channel: s for s in specs}
    dossiers_ch = os.environ.get("BUZZ_NGO_USAID_DOSSIERS_CHANNEL_ID", "")

    def _process_one_packet(arg: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx_i, pkt = arg
        pid = str(pkt["packet_id"])
        ppath = Path(pkt["packet_path"])
        manifest = SuspectPacketManifest.model_validate_json(ppath.read_text(encoding="utf-8"))
        t0 = time.monotonic()
        print(
            f"[SWEEP50 {idx_i}/{index['packet_count']}] {pkt['stratum']} | {pkt['award_identifier']} (${pkt['constant_dollars']/1e6:.2f}M)...",
            flush=True,
        )

        def _run_lab(spec: Any) -> tuple[VerdictJSON, dict[str, Any]]:
            out_path = VERDICTS_DIR / f"{pid}_{spec.slug}.json"
            if out_path.exists():
                return VerdictJSON.model_validate_json(out_path.read_text(encoding="utf-8")), {"cached": True}
            v, meta = run_blind_packet_review(spec, ppath, timeout_seconds=timeout_seconds)
            out_path.write_text(v.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return v, meta

        verdicts: list[VerdictJSON] = []
        lab_meta: dict[str, Any] = {}
        try:
            with ThreadPoolExecutor(max_workers=3) as lab_pool:
                for v, meta in lab_pool.map(_run_lab, specs):
                    verdicts.append(v)
                    lab_meta[v.lab_channel] = meta
        except Exception as exc:
            print(f"[SWEEP50 ERR] {pid}: {exc}", flush=True)
            return {"packet_id": pid, "stratum": pkt["stratum"], "error": str(exc)}

        # Persist Round 1 verdicts & route
        dec = route_three_lab_verdicts(verdicts)
        r2_triggered = False
        r2_labels: dict[str, str] | None = None

        with psycopg.connect(database_url, autocommit=True) as pg:
            with pg.cursor() as cur:
                for v in verdicts:
                    cur.execute(
                        """
                        INSERT INTO model_verdicts (
                            packet_id, lab_channel, round_number, verdict_label,
                            recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                        ) VALUES (%s::uuid, %s, 1, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                        ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET verdict_label = EXCLUDED.verdict_label
                        """,
                        (
                            pid, v.lab_channel, v.verdict_label,
                            json.dumps({"inflow": str(v.recomputed_inflow_usd), "outflow": str(v.recomputed_outflow_usd), "delta": str(v.recomputed_delta_usd)}),
                            json.dumps([c.model_dump() for c in v.citations]),
                            v.harmless_checklist.model_dump_json(),
                        ),
                    )

                # Automatic Round-2 EQCR on any 1/3 or 2/3 split!
                if dec.status == "CROSS_EXAM" and dec.cross_exam_payload:
                    r2_triggered = True
                    ce_path = CROSS_EXAM_DIR / f"{pid}_cross_exam.json"
                    ce_path.write_text(json.dumps(dec.cross_exam_payload, indent=2) + "\n", encoding="utf-8")
                    v_by_ch = {v.lab_channel: v for v in verdicts}
                    for d_ch in dec.cross_exam_payload.get("target_dissenters", []):
                        try:
                            d_spec = specs_by_ch[d_ch]
                            r2_file = VERDICTS_DIR / f"{pid}_{d_spec.slug}_r2.json"
                            if r2_file.exists():
                                v2 = VerdictJSON.model_validate_json(r2_file.read_text(encoding="utf-8"))
                            else:
                                v2, _ = run_eqcr_cross_exam_round2(d_spec, ppath, dec.cross_exam_payload, timeout_seconds=timeout_seconds)
                                r2_file.write_text(v2.model_dump_json(indent=2) + "\n", encoding="utf-8")
                            v_by_ch[d_ch] = v2
                            cur.execute(
                                """
                                INSERT INTO model_verdicts (
                                    packet_id, lab_channel, round_number, verdict_label,
                                    recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                                ) VALUES (%s::uuid, %s, 2, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                                ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET verdict_label = EXCLUDED.verdict_label
                                """,
                                (
                                    pid, v2.lab_channel, v2.verdict_label,
                                    json.dumps({"inflow": str(v2.recomputed_inflow_usd), "outflow": str(v2.recomputed_outflow_usd), "delta": str(v2.recomputed_delta_usd)}),
                                    json.dumps([c.model_dump() for c in v2.citations]),
                                    v2.harmless_checklist.model_dump_json(),
                                ),
                            )
                        except Exception as exc:
                            print(f"[SWEEP50 R2 ERR] {pid} {d_ch}: {exc}", flush=True)
                    verdicts = list(v_by_ch.values())
                    dec = route_three_lab_verdicts(verdicts)
                    r2_labels = {v.lab_channel: v.verdict_label for v in verdicts}

                if dec.status == "PROMOTED_DOSSIER":
                    cat = _classify_dossier_category(manifest, dec)
                elif dec.status == "VERIFIED_DRIFT_PENDING_PBC":
                    cat = "VERIFIED_DRIFT_PENDING_PBC"
                else:
                    cat = None
                cur.execute(
                    "UPDATE suspect_packets SET status=%s, dossier_category=%s, updated_at=now() WHERE packet_id=%s::uuid",
                    (dec.status, cat, pid),
                )

        if dec.status in ("PROMOTED_DOSSIER", "VERIFIED_DRIFT_PENDING_PBC") and cat is not None:
            md = _render_dossier_markdown(manifest, verdicts, dec, cat)
            if dec.pbc_request_schedule:
                md += "\n\n## Required FOIA / Prepared-by-Client (PBC) Schedule\n" + "\n".join(
                    f"- {item}" for item in dec.pbc_request_schedule
                ) + "\n"
            (DOSSIERS_DIR / f"{pid}.md").write_text(md, encoding="utf-8")
            (DOSSIERS_DIR / f"{pid}.json").write_text(
                json.dumps(
                    {
                        "packet_id": pid,
                        "stratum": pkt["stratum"],
                        "category": cat,
                        "status": dec.status,
                        "confirming_labs": dec.confirming_labs,
                        "arithmetic_verified": dec.arithmetic_verified,
                        "round2_eqcr_triggered": r2_triggered,
                        "pbc_request_schedule": dec.pbc_request_schedule,
                        "verdicts": [v.model_dump(mode="json") for v in verdicts],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if publish_buzz:
                _publish_to_buzz(dossiers_ch, md)
        elif dec.status == "ROUTED_DETECTOR_PR" and dec.detector_pr_payload:
            (DETECTOR_PRS_DIR / f"{pid}_detector_pr.json").write_text(
                json.dumps({**dec.detector_pr_payload, "stratum": pkt["stratum"], "award_identifier": pkt["award_identifier"]}, indent=2) + "\n",
                encoding="utf-8",
            )

        out = {
            "packet_id": pid,
            "stratum": pkt["stratum"],
            "detector_id": pkt["detector_id"],
            "status_flag": pkt["status_flag"],
            "award_identifier": pkt["award_identifier"],
            "constant_dollars": pkt["constant_dollars"],
            "final_status": dec.status,
            "round2_eqcr_triggered": r2_triggered,
            "labels": r2_labels or {v.lab_channel: v.verdict_label for v in verdicts},
            "wall_clock_seconds": round(time.monotonic() - t0, 2),
        }
        print(f"  -> DONE {pkt['stratum']} | {pkt['award_identifier']} => {dec.status} (r2={r2_triggered}, {out['wall_clock_seconds']}s)", flush=True)
        return out

    outcomes: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=packet_workers) as pkt_pool:
        for res in pkt_pool.map(_process_one_packet, enumerate(index["packets"], start=1)):
            outcomes.append(res)

    summary = {
        "packet_count": len(outcomes),
        "strata_counts": index["strata_counts"],
        "promoted_dossiers": sum(1 for o in outcomes if o.get("final_status") == "PROMOTED_DOSSIER"),
        "verified_drift_pending_pbc": sum(1 for o in outcomes if o.get("final_status") == "VERIFIED_DRIFT_PENDING_PBC"),
        "cross_exam_remaining": sum(1 for o in outcomes if o.get("final_status") == "CROSS_EXAM"),
        "routed_detector_prs": sum(1 for o in outcomes if o.get("final_status") == "ROUTED_DETECTOR_PR"),
        "errors": sum(1 for o in outcomes if "error" in o),
        "round2_eqcr_runs": sum(1 for o in outcomes if o.get("round2_eqcr_triggered")),
        "outcomes": outcomes,
    }
    (SWEEP50_DIR / "sweep50_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified 50-packet 3-lab blind ACP sweep + Round-2 EQCR.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--no-buzz", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare_sweep50_packets(), indent=2))
    else:
        print(json.dumps(run_stratified_sweep50(timeout_seconds=args.timeout, packet_workers=args.workers, publish_buzz=not args.no_buzz), indent=2))


if __name__ == "__main__":
    main()
