"""Milestone 4 end-to-end 10-packet dry-run orchestrator (httpx-first harvest -> packets -> 3-lab routing -> dossiers)."""

from __future__ import annotations

import argparse
import hashlib
import json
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
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import CrossExamRoutingDecision, route_three_lab_verdicts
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

PACKETS_DIR = ARTIFACTS_DIR / "packets"
VERDICTS_DIR = ARTIFACTS_DIR / "verdicts"
DOSSIERS_DIR = ARTIFACTS_DIR / "dossiers"
CROSS_EXAM_DIR = ARTIFACTS_DIR / "cross_exam"
DETECTOR_PRS_DIR = ARTIFACTS_DIR / "detector_prs"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _record_artifact_pg(
    cur: psycopg.Cursor[Any],
    *,
    sha256: str,
    source_url: str,
    final_url: str | None,
    media_type: str,
    byte_size: int,
    local_path: Path,
    transport_used: str,
    extracted_meta: dict[str, Any] | None = None,
) -> None:
    rel = str(local_path.relative_to(REPO_ROOT)) if local_path.is_relative_to(REPO_ROOT) else str(local_path)
    cur.execute(
        """
        INSERT INTO artifact_store (
            sha256, source_url, final_url, media_type, byte_size,
            local_rel_path, transport_used, extracted_meta
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (sha256) DO NOTHING
        """,
        (
            sha256,
            source_url,
            final_url or source_url,
            media_type,
            byte_size,
            rel,
            transport_used,
            json.dumps(extracted_meta or {}),
        ),
    )


def select_diverse_passing_leads(
    *,
    parquet_root: Path = PARQUET_DIR,
    target_count: int = 10,
) -> list[dict[str, Any]]:
    """Select up to `target_count` diverse top-ranked leads strictly from M3-passing detectors (fail-closed)."""
    leads_dir = parquet_root / "detector_leads"
    summary_path = leads_dir / "validation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing M3 validation_summary.json at {summary_path}; run usaid-detect first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    passing_detectors = [d for d in summary.get("detectors", []) if d.get("passed") is True and int(d.get("lead_count", 0)) > 0]
    if not passing_detectors:
        raise RuntimeError("No M3-passing detectors with leads available (fail-closed).")

    # Interleave by detector_id FIRST so every passing detector (d02, d03, d04, d05) is represented evenly.
    det_queues: list[tuple[str, list[dict[str, Any]]]] = []
    with memory_duckdb() as conn:
        for det in passing_detectors:
            det_id = str(det["detector_id"])
            lead_file = leads_dir / f"{det_id}_leads.parquet"
            if not lead_file.exists():
                lead_file = leads_dir / f"{det_id}.parquet"
            if not lead_file.exists():
                continue
            rows = conn.execute(
                f"""
                SELECT
                    detector_id, canonical_entity_id, ein, uei, award_identifier,
                    fiscal_year, constant_dollars, score, status_flag, evidence_json
                FROM read_parquet('{_esc(lead_file)}')
                WHERE status_flag <> 'REGULATORY_NOTCH_BUNCHING'
                ORDER BY constant_dollars DESC NULLS LAST, score DESC NULLS LAST, award_identifier ASC
                """
            ).fetchall()
            cols = [
                "detector_id",
                "canonical_entity_id",
                "ein",
                "uei",
                "award_identifier",
                "fiscal_year",
                "constant_dollars",
                "score",
                "status_flag",
                "evidence_json",
            ]
            by_flag: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                item = dict(zip(cols, r, strict=True))
                by_flag.setdefault(str(item["status_flag"]), []).append(item)
            # Round-robin across flags within this detector (prioritizing highest-exposure flags first).
            flag_lists = sorted(by_flag.values(), key=lambda lst: float(lst[0].get("constant_dollars") or 0.0), reverse=True)
            interleaved: list[dict[str, Any]] = []
            max_len = max((len(lst) for lst in flag_lists), default=0)
            for i in range(max_len):
                for lst in flag_lists:
                    if i < len(lst):
                        interleaved.append(lst[i])
            if interleaved:
                det_queues.append((det_id, interleaved))

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    cursors = [0] * len(det_queues)
    while len(selected) < target_count and det_queues:
        progressed = False
        for qi, (det_id, items) in enumerate(det_queues):
            if len(selected) >= target_count:
                break
            while cursors[qi] < len(items):
                cand = items[cursors[qi]]
                cursors[qi] += 1
                key = (det_id, str(cand.get("award_identifier") or cand.get("ein") or ""))
                if key not in seen_keys:
                    seen_keys.add(key)
                    selected.append(cand)
                    progressed = True
                    break
        if not progressed:
            break
    return selected[:target_count]


def _build_local_evidence_slice(
    lead: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], str, list[tuple[str, str]]]:
    """Assemble primary Parquet context, reproducible DuckDB SQL, and optional public primary URLs to harvest."""
    det_id = str(lead["detector_id"])
    ev = json.loads(lead["evidence_json"]) if lead.get("evidence_json") else {}
    awd = str(lead.get("award_identifier") or "")
    ein = str(lead.get("ein") or "")
    norm_dir = parquet_root / "normalized"

    context: dict[str, Any] = {
        "lead": {k: (v if k != "evidence_json" else ev) for k, v in lead.items()},
        "primary_records": {},
    }
    urls_to_fetch: list[tuple[str, str]] = []
    sql_lines: list[str] = [
        f"-- Reproducible DuckDB verification query for {det_id} ({awd or ein})",
        "-- Run with: duckdb :memory: < this_file.sql",
    ]

    with memory_duckdb() as conn:
        if det_id == "d02_termination_ledger_mismatch" and awd:
            # Fetch exact USAspending prime transaction history + DOGE bridge row.
            prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
            bridge_p = _esc(norm_dir / "bridge_doge_to_usaspending.parquet")
            txns = conn.execute(
                f"""
                SELECT fiscal_year, action_date, modification_number, action_type_code,
                       CAST(federal_action_obligation AS DOUBLE) AS obligation,
                       CAST(base_and_all_options_value AS DOUBLE) AS ceiling_val,
                       CAST(total_outlayed_amount AS DOUBLE) AS outlays,
                       awarding_agency_code, award_id_piid, award_id_fain, recipient_name_norm, recipient_uei
                FROM read_parquet('{prime_glob}', union_by_name=true)
                WHERE generated_unique_award_id = ?
                ORDER BY action_date, modification_number
                LIMIT 25
                """,
                [awd],
            ).fetchall()
            t_cols = [
                "fiscal_year", "action_date", "modification_number", "action_type_code",
                "obligation", "ceiling_val", "outlays", "awarding_agency_code",
                "award_id_piid", "award_id_fain", "recipient_name_norm", "recipient_uei",
            ]
            context["primary_records"]["usaspending_transactions"] = [dict(zip(t_cols, r, strict=True)) for r in txns]
            bridge_rows = conn.execute(
                f"""
                SELECT doge_row_id, kind, agency, award_identifier, deleted_date,
                       claimed_value, claimed_savings, join_status, award_bucket,
                       CAST(net_obligated AS DOUBLE) AS net_obligated,
                       CAST(cumulative_outlays AS DOUBLE) AS cumulative_outlays,
                       outlay_status, period_of_performance_current_end_date
                FROM read_parquet('{bridge_p}')
                WHERE generated_unique_award_id = ?
                LIMIT 5
                """,
                [awd],
            ).fetchall()
            b_cols = [
                "doge_row_id", "kind", "agency", "award_identifier", "deleted_date",
                "claimed_value", "claimed_savings", "join_status", "award_bucket",
                "net_obligated", "cumulative_outlays", "outlay_status", "period_of_performance_current_end_date",
            ]
            context["primary_records"]["doge_bridge_rows"] = [dict(zip(b_cols, r, strict=True)) for r in bridge_rows]
            sql_lines.append(
                f"SELECT generated_unique_award_id, COUNT(*) AS txns, "
                f"SUM(CAST(ROUND(COALESCE(federal_action_obligation,0),2) AS DECIMAL(18,2))) AS net_obligated, "
                f"MAX(CAST(ROUND(total_outlayed_amount,2) AS DECIMAL(18,2))) AS cumulative_outlays "
                f"FROM read_parquet('{prime_glob}', union_by_name=true) "
                f"WHERE generated_unique_award_id = '{awd}' GROUP BY 1;"
            )
            urls_to_fetch.append((f"https://api.usaspending.gov/api/v2/awards/{awd}/", "usaspending_award_api_json"))

        elif det_id == "d03_award_reincarnation" and "->" in awd:
            term_id, succ_id = awd.split("->", 1)
            prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
            for side_key, target_id in (("terminated_usaid_award", term_id), ("new_successor_award", succ_id)):
                txns = conn.execute(
                    f"""
                    SELECT generated_unique_award_id, awarding_agency_code, fiscal_year, action_date,
                           modification_number, action_type_code,
                           CAST(federal_action_obligation AS DOUBLE) AS obligation,
                           recipient_uei, recipient_parent_uei, recipient_name_norm, pop_country_code,
                           award_description,
                           highly_compensated_officer_1_name, highly_compensated_officer_2_name
                    FROM read_parquet('{prime_glob}', union_by_name=true)
                    WHERE generated_unique_award_id = ?
                    ORDER BY action_date, modification_number
                    LIMIT 15
                    """,
                    [target_id],
                ).fetchall()
                t_cols = [
                    "generated_unique_award_id", "awarding_agency_code", "fiscal_year", "action_date",
                    "modification_number", "action_type_code", "obligation", "recipient_uei",
                    "recipient_parent_uei", "recipient_name_norm", "pop_country_code", "award_description",
                    "officer_1", "officer_2",
                ]
                context["primary_records"][side_key] = [dict(zip(t_cols, r, strict=True)) for r in txns]
            sql_lines.append(
                f"SELECT generated_unique_award_id, awarding_agency_code, recipient_uei, recipient_name_norm, "
                f"SUM(CAST(ROUND(COALESCE(federal_action_obligation,0),2) AS DECIMAL(18,2))) AS net_obligated "
                f"FROM read_parquet('{prime_glob}', union_by_name=true) "
                f"WHERE generated_unique_award_id IN ('{term_id}', '{succ_id}') GROUP BY 1,2,3,4;"
            )
            urls_to_fetch.append((f"https://api.usaspending.gov/api/v2/awards/{succ_id}/", "usaspending_successor_award_api_json"))

        elif ein:
            # Pull IRS EO BMF + IRS 990 core + Schedule R + FAC Single Audit rows for this EIN (and right_ein if d05 clone).
            target_eins = [ein]
            if ev.get("right_ein") and str(ev["right_ein"]) != ein:
                target_eins.append(str(ev["right_ein"]))
            placeholders = ",".join(["?"] * len(target_eins))
            bmf_p = parquet_root / "irs_eo_bmf.parquet"
            if bmf_p.exists():
                bmf_rows = conn.execute(
                    f"SELECT ein, org_name, state, zip5, ntee_code, ntee_major_group, subsection_code, group_exemption_num, ruling_yyyymm "
                    f"FROM read_parquet('{_esc(bmf_p)}') WHERE ein IN ({placeholders})",
                    target_eins,
                ).fetchall()
                context["primary_records"]["irs_eo_bmf"] = [
                    dict(zip(["ein", "org_name", "state", "zip5", "ntee_code", "ntee_major_group", "subsection_code", "group_exemption_num", "ruling_yyyymm"], r, strict=True))
                    for r in bmf_rows
                ]
            core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
            core_rows = conn.execute(
                f"""
                SELECT ein, tax_year, tax_period_end, form_type, name_norm, state, zip5,
                       total_revenue, govt_grants_part_viii_1e, total_expenses_part_ix,
                       program_expenses, mgmt_general_expenses, other_fees_part_ix_11g,
                       has_schedule_f_xml, has_schedule_l_xml
                FROM read_parquet('{core_glob}', union_by_name=true)
                WHERE ein IN ({placeholders})
                ORDER BY ein, tax_year DESC
                LIMIT 16
                """,
                target_eins,
            ).fetchall()
            c_cols = [
                "ein", "tax_year", "tax_period_end", "form_type", "name_norm", "state", "zip5",
                "total_revenue", "govt_grants_part_viii_1e", "total_expenses_part_ix",
                "program_expenses", "mgmt_general_expenses", "other_fees_part_ix_11g",
                "has_schedule_f_xml", "has_schedule_l_xml",
            ]
            context["primary_records"]["irs990_core_history"] = [dict(zip(c_cols, r, strict=True)) for r in core_rows]
            sr_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
            if sr_files:
                sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
                sr_rows = conn.execute(
                    f"""
                    SELECT DISTINCT ein, tax_year, schedule_r_part, related_org_name, related_ein
                    FROM read_parquet('{sr_glob}', union_by_name=true)
                    WHERE ein IN ({placeholders}) OR related_ein IN ({placeholders})
                    ORDER BY tax_year DESC
                    LIMIT 15
                    """,
                    target_eins + target_eins,
                ).fetchall()
                context["primary_records"]["irs990_schedule_r_links"] = [
                    dict(zip(["ein", "tax_year", "schedule_r_part", "related_org_name", "related_ein"], r, strict=True))
                    for r in sr_rows
                ]
            fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
            if fac_p.exists():
                fac_rows = conn.execute(
                    f"""
                    SELECT auditee_ein, audit_year, cfda_number, COUNT(*) AS rows, SUM(award_amount) AS fac_expended
                    FROM read_parquet('{_esc(fac_p)}')
                    WHERE auditee_ein IN ({placeholders})
                    GROUP BY 1, 2, 3
                    ORDER BY 2 DESC, 5 DESC
                    LIMIT 15
                    """,
                    target_eins,
                ).fetchall()
                context["primary_records"]["fac_single_audit_history"] = [
                    dict(zip(["auditee_ein", "audit_year", "cfda_number", "rows", "fac_expended"], r, strict=True))
                    for r in fac_rows
                ]
            sql_lines.append(
                f"SELECT ein, tax_year, total_revenue, govt_grants_part_viii_1e, total_expenses_part_ix, "
                f"mgmt_general_expenses, other_fees_part_ix_11g FROM read_parquet('{core_glob}', union_by_name=true) "
                f"WHERE ein IN ({', '.join(repr(e) for e in target_eins)}) ORDER BY ein, tax_year DESC;"
            )
            urls_to_fetch.append(
                (f"https://projects.propublica.org/nonprofits/api/v2/organizations/{ein}.json", "propublica_nonprofit_api_json")
            )
        else:
            # Officer hours / multi-EIN lead (d04 EXCESS_CONCURRENT_WEEKLY_HOURS)
            eins_list = ev.get("eins", [])[:6]
            if eins_list:
                bmf_p = parquet_root / "irs_eo_bmf.parquet"
                if bmf_p.exists():
                    placeholders = ",".join(["?"] * len(eins_list))
                    bmf_rows = conn.execute(
                        f"SELECT ein, org_name, state, zip5, ntee_code, group_exemption_num FROM read_parquet('{_esc(bmf_p)}') WHERE ein IN ({placeholders})",
                        eins_list,
                    ).fetchall()
                    context["primary_records"]["related_eins_bmf"] = [
                        dict(zip(["ein", "org_name", "state", "zip5", "ntee_code", "group_exemption_num"], r, strict=True))
                        for r in bmf_rows
                    ]
                urls_to_fetch.append(
                    (f"https://projects.propublica.org/nonprofits/api/v2/organizations/{eins_list[0]}.json", "propublica_nonprofit_api_json")
                )
            sql_lines.append(f"-- Officer lead evidence: {json.dumps(ev)}")

    return context, "\n".join(sql_lines) + "\n", urls_to_fetch


def prepare_dry_run_packets(
    *,
    count: int = 10,
    parquet_root: Path = PARQUET_DIR,
    database_url: str = DATABASE_URL,
    allow_cdp_fallback: bool = True,
) -> dict[str, Any]:
    """Build 10 diverse Suspect Packets, harvest primary web records httpx-first, and persist to PostgreSQL."""
    PACKETS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    pg_budget = PostgresHarvesterBudget(run_id=run_id, database_url=database_url)
    mem_budget = HarvesterBudgetState()

    leads = select_diverse_passing_leads(parquet_root=parquet_root, target_count=count)
    packet_summaries: list[dict[str, Any]] = []

    with psycopg.connect(database_url, autocommit=True) as pg:
        with pg.cursor() as cur:
            for lead in leads:
                t0 = time.monotonic()
                packet_id = str(uuid.uuid4())
                det_id = str(lead["detector_id"])
                awd = lead.get("award_identifier")
                const_usd = Decimal(str(round(float(lead.get("constant_dollars") or 0.0), 2)))

                # Validate canonical_entity_id exists in entity_crosswalk before setting FK.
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

                # Save Artifact 1: primary ledger evidence slice JSON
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
                    extracted_meta={"role": "primary_ledger_slice", "detector_id": det_id},
                )

                # Save Artifact 2: reproducible DuckDB verification SQL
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
                    extracted_meta={"role": "reproducible_duckdb_query", "detector_id": det_id},
                )

                artifact_specs: list[tuple[Path, str, str]] = [
                    (ev_path, "application/json", "primary_ledger_slice"),
                    (sql_path, "text/plain", "reproducible_duckdb_query"),
                ]

                harvest_records: list[dict[str, Any]] = []
                packet_proxy_mb = 0.0
                packet_browser_min = 0.0
                packet_harvester_usd = 0.0

                for url, role in urls_to_fetch[:2]:
                    domain = urllib.parse.urlparse(url).netloc or "unknown"
                    cur.execute(
                        """
                        INSERT INTO dark_edge_queue (
                            detector_id, canonical_entity_id, target_url, target_domain,
                            artifact_kind, expected_value_score, constant_dollar_exposure, status, attempts
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'IN_PROGRESS', 1)
                        RETURNING task_id::text
                        """,
                        (
                            det_id,
                            valid_canon_id,
                            url,
                            domain,
                            role,
                            float(lead.get("score") or 0.0),
                            const_usd,
                        ),
                    )
                    task_id = cur.fetchone()[0]

                    try:
                        pg_budget.assert_within_budget()
                        res = fetch_httpx_first(
                            url,
                            allow_cdp_fallback=allow_cdp_fallback,
                            budget=mem_budget,
                            timeout_seconds=25.0,
                        )
                        proxy_mb = float(res.telemetry.get("proxy_used_mb", 0.0) or 0.0)
                        b_min = float(res.telemetry.get("browser_minutes", 0.0) or 0.0)
                        p_cost = float(res.telemetry.get("proxy_cost_usd", 0.0) or 0.0)
                        b_cost = float(res.telemetry.get("browser_cost_usd", 0.0) or 0.0)
                        packet_proxy_mb += proxy_mb
                        packet_browser_min += b_min
                        packet_harvester_usd += p_cost + b_cost

                        pg_budget.record_usage(
                            transport=res.transport_used,
                            task_id=task_id,
                            proxy_used_mb=proxy_mb,
                            browser_minutes=b_min,
                            proxy_cost_usd=p_cost,
                            browser_cost_usd=b_cost,
                            proxy_mode="direct",
                        )

                        if res.status == "COMPLETED" and res.local_path and res.sha256:
                            _record_artifact_pg(
                                cur,
                                sha256=res.sha256,
                                source_url=url,
                                final_url=res.final_url,
                                media_type=res.media_type or "application/octet-stream",
                                byte_size=res.byte_size,
                                local_path=res.local_path,
                                transport_used=res.transport_used,
                                extracted_meta={"role": role, "telemetry": res.telemetry},
                            )
                            cur.execute(
                                """
                                UPDATE dark_edge_queue
                                SET status = 'COMPLETED', artifact_sha256 = %s, updated_at = now()
                                WHERE task_id = %s::uuid
                                """,
                                (res.sha256, task_id),
                            )
                            # Avoid duplicate SHA-256 in the same packet.
                            if res.sha256 not in {hashlib.sha256(p.read_bytes()).hexdigest() for p, _, _ in artifact_specs}:
                                artifact_specs.append((res.local_path, res.media_type or "application/json", role))
                            harvest_records.append(
                                {
                                    "url": url,
                                    "status": "COMPLETED",
                                    "transport": res.transport_used,
                                    "sha256": res.sha256,
                                    "bytes": res.byte_size,
                                    "proxy_mb": proxy_mb,
                                }
                            )
                        else:
                            gap = map_http_or_gate_to_gap_reason(
                                status_code=None,
                                captcha_blocked=(res.gap_reason == "CAPTCHA_BLOCKED"),
                            )
                            if res.gap_reason in ("CAPTCHA_BLOCKED", "WAF_OR_403_BLOCKED", "HTTP_NOT_FOUND", "UNMAPPED_DOM"):
                                gap = res.gap_reason
                            cur.execute(
                                """
                                UPDATE dark_edge_queue
                                SET status = 'UNSCREENED_ARTIFACT_GAP', gap_reason = %s,
                                    last_error = %s, updated_at = now()
                                WHERE task_id = %s::uuid
                                """,
                                (gap, res.gap_reason, task_id),
                            )
                            harvest_records.append(
                                {
                                    "url": url,
                                    "status": "UNSCREENED_ARTIFACT_GAP",
                                    "transport": res.transport_used,
                                    "gap_reason": gap,
                                    "proxy_mb": proxy_mb,
                                }
                            )
                    except BudgetCircuitOpen as exc:
                        cur.execute(
                            """
                            UPDATE dark_edge_queue
                            SET status = 'UNSCREENED_ARTIFACT_GAP', gap_reason = 'BUDGET_CIRCUIT_OPEN',
                                last_error = %s, updated_at = now()
                            WHERE task_id = %s::uuid
                            """,
                            (str(exc), task_id),
                        )
                        harvest_records.append(
                            {"url": url, "status": "UNSCREENED_ARTIFACT_GAP", "gap_reason": "BUDGET_CIRCUIT_OPEN"}
                        )

                manifest = compile_suspect_packet(
                    detector_id=det_id,
                    ledger_slice={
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
                    ON CONFLICT (packet_id) DO UPDATE SET
                        manifest_json = EXCLUDED.manifest_json,
                        artifact_sha256s = EXCLUDED.artifact_sha256s,
                        updated_at = now()
                    """,
                    (
                        packet_id,
                        det_id,
                        valid_canon_id,
                        manifest.award_identifier,
                        const_usd,
                        manifest.model_dump_json(),
                        [a.sha256 for a in manifest.artifacts],
                    ),
                )

                elapsed_s = round(time.monotonic() - t0, 3)
                packet_summaries.append(
                    {
                        "packet_id": packet_id,
                        "packet_path": str(packet_path),
                        "detector_id": det_id,
                        "status_flag": lead["status_flag"],
                        "award_identifier": manifest.award_identifier,
                        "ein": lead.get("ein"),
                        "constant_dollars": float(const_usd),
                        "artifact_count": len(manifest.artifacts),
                        "harvest_records": harvest_records,
                        "proxy_used_mb": round(packet_proxy_mb, 4),
                        "browser_minutes": round(packet_browser_min, 4),
                        "harvester_usd": round(packet_harvester_usd, 4),
                        "wall_clock_seconds": elapsed_s,
                    }
                )

    index = {
        "run_id": run_id,
        "packet_count": len(packet_summaries),
        "total_proxy_mb": round(sum(p["proxy_used_mb"] for p in packet_summaries), 4),
        "total_browser_minutes": round(sum(p["browser_minutes"] for p in packet_summaries), 4),
        "total_harvester_usd": round(sum(p["harvester_usd"] for p in packet_summaries), 4),
        "total_wall_clock_seconds": round(sum(p["wall_clock_seconds"] for p in packet_summaries), 3),
        "packets": packet_summaries,
    }
    (PACKETS_DIR / "dry_run_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def _classify_dossier_category(manifest: SuspectPacketManifest, decision: CrossExamRoutingDecision) -> str:
    if decision.status != "PROMOTED_DOSSIER":
        return "UNSCREENED_ARTIFACT_GAP"
    flag = str(manifest.ledger_slice.get("status_flag", ""))
    if flag in ("CEILING_CLAIMED_AS_SAVINGS", "EXPIRED_BEFORE_CUTOFF", "POST_TERMINATION_OBLIGATION"):
        return "CLAIM_BEARING_DISCREPANCY"
    if flag in ("EXCESS_CONCURRENT_WEEKLY_HOURS", "MISSING_SINGLE_AUDIT"):
        return "UNDISCLOSED_PASS_THROUGH_OVERLAP"
    return "MINOR_LEDGER_MISMATCH"


def _render_dossier_markdown(
    manifest: SuspectPacketManifest,
    verdicts: list[VerdictJSON],
    decision: CrossExamRoutingDecision,
    category: str,
) -> str:
    lines = [
        f"# Verified Forensic Dossier — `{manifest.packet_id}`",
        "",
        f"- **Category:** `{category}`",
        f"- **Detector:** `{manifest.detector_id}` (`{manifest.ledger_slice.get('status_flag', '')}`)",
        f"- **Award / Identifier:** `{manifest.award_identifier or 'N/A'}`",
        f"- **Constant 2026 USD Exposure:** `${manifest.constant_dollars:,.2f}`",
        f"- **3-Lab Unanimous Agreement:** {', '.join(decision.confirming_labs)} (Deterministic arithmetic verified: `{decision.arithmetic_verified}`)",
        "",
        "## Primary Artifacts (SHA-256 Content-Addressed)",
    ]
    for art in manifest.artifacts:
        lines.append(f"- `{art.role}` (`{art.media_type}`): `{art.relative_path}` — `sha256:{art.sha256}`")
    lines.append("")
    lines.append("## Blind 3-Lab Recomputed Math & Checklist")
    for v in sorted(verdicts, key=lambda x: x.lab_channel):
        lines.extend(
            [
                f"### {v.lab_channel} (`{v.verdict_label}`)",
                f"- Inflow: `${v.recomputed_inflow_usd:,.2f}` | Outflow: `${v.recomputed_outflow_usd:,.2f}` | Delta: `${v.recomputed_delta_usd:,.2f}` | Identity confidence: `{v.entity_identity_confidence:.2f}`",
                f"- Harmless Accounting Checklist ruled out: NICRA=`{v.harmless_checklist.nicra_ruled_out}`, ForwardFunding=`{v.harmless_checklist.forward_funding_ruled_out}`, CommoditiesInKind=`{v.harmless_checklist.commodities_in_kind_ruled_out}`, GroupExemption=`{v.harmless_checklist.group_exemption_or_fiscal_sponsor_ruled_out}`",
                f"- Summary: {v.summary_note}",
                "- Citations:",
            ]
        )
        for c in v.citations:
            lines.append(f"  - `[{c.source_type}]` `{c.locator}` (`sha256:{c.artifact_sha256[:12]}...`): {c.excerpt}")
        lines.append("")
    return "\n".join(lines) + "\n"


def route_verdict_directory(
    *,
    verdicts_dir: Path = VERDICTS_DIR,
    packets_dir: Path = PACKETS_DIR,
    database_url: str = DATABASE_URL,
) -> dict[str, Any]:
    """Validate all 3-lab VerdictJSON files, persist to Postgres, route #cross-exam / #detector-prs / #verified-dossiers."""
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    CROSS_EXAM_DIR.mkdir(parents=True, exist_ok=True)
    DETECTOR_PRS_DIR.mkdir(parents=True, exist_ok=True)

    index_path = packets_dir / "dry_run_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    outcomes: list[dict[str, Any]] = []

    with psycopg.connect(database_url, autocommit=True) as pg:
        with pg.cursor() as cur:
            for pkt_meta in index["packets"]:
                pid = str(pkt_meta["packet_id"])
                manifest = SuspectPacketManifest.model_validate_json(
                    Path(pkt_meta["packet_path"]).read_text(encoding="utf-8")
                )
                verdicts: list[VerdictJSON] = []
                for lab_slug in ("ngo_usaid_codex", "ngo_usaid_neon", "ngo_usaid_deepseek"):
                    vp = verdicts_dir / f"{pid}_{lab_slug}.json"
                    if not vp.exists():
                        raise FileNotFoundError(f"Missing blind verdict file: {vp}")
                    verdicts.append(VerdictJSON.model_validate_json(vp.read_text(encoding="utf-8")))

                for v in verdicts:
                    cur.execute(
                        """
                        INSERT INTO model_verdicts (
                            packet_id, lab_channel, round_number, verdict_label,
                            recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                        ) VALUES (%s::uuid, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)
                        ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                            verdict_label = EXCLUDED.verdict_label,
                            recomputed_math_json = EXCLUDED.recomputed_math_json,
                            citations_json = EXCLUDED.citations_json,
                            harmless_checklist_json = EXCLUDED.harmless_checklist_json
                        """,
                        (
                            pid,
                            v.lab_channel,
                            v.round_number,
                            v.verdict_label,
                            json.dumps(
                                {
                                    "inflow_usd": str(v.recomputed_inflow_usd),
                                    "outflow_usd": str(v.recomputed_outflow_usd),
                                    "delta_usd": str(v.recomputed_delta_usd),
                                    "identity_confidence": v.entity_identity_confidence,
                                }
                            ),
                            json.dumps([c.model_dump() for c in v.citations]),
                            v.harmless_checklist.model_dump_json(),
                            Decimal("0.0000"),
                        ),
                    )

                decision = route_three_lab_verdicts(verdicts)
                category = _classify_dossier_category(manifest, decision) if decision.status == "PROMOTED_DOSSIER" else None
                cur.execute(
                    """
                    UPDATE suspect_packets
                    SET status = %s, dossier_category = %s, updated_at = now()
                    WHERE packet_id = %s::uuid
                    """,
                    (decision.status, category, pid),
                )

                output_artifact: str | None = None
                if decision.status == "PROMOTED_DOSSIER" and category is not None:
                    md_path = DOSSIERS_DIR / f"{pid}.md"
                    md_path.write_text(_render_dossier_markdown(manifest, verdicts, decision, category), encoding="utf-8")
                    (DOSSIERS_DIR / f"{pid}.json").write_text(
                        json.dumps(
                            {
                                "packet_id": pid,
                                "category": category,
                                "confirming_labs": decision.confirming_labs,
                                "arithmetic_verified": decision.arithmetic_verified,
                                "verdicts": [v.model_dump(mode="json") for v in verdicts],
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    output_artifact = str(md_path)
                elif decision.status == "CROSS_EXAM":
                    ce_path = CROSS_EXAM_DIR / f"{pid}_cross_exam.json"
                    ce_path.write_text(json.dumps(decision.cross_exam_payload, indent=2) + "\n", encoding="utf-8")
                    output_artifact = str(ce_path)
                elif decision.status == "ROUTED_DETECTOR_PR":
                    pr_path = DETECTOR_PRS_DIR / f"{pid}_detector_pr.json"
                    pr_path.write_text(json.dumps(decision.detector_pr_payload, indent=2) + "\n", encoding="utf-8")
                    output_artifact = str(pr_path)

                outcomes.append(
                    {
                        "packet_id": pid,
                        "detector_id": manifest.detector_id,
                        "status_flag": manifest.ledger_slice.get("status_flag"),
                        "award_identifier": manifest.award_identifier,
                        "route_status": decision.status,
                        "target_channel": decision.target_channel,
                        "dossier_category": category,
                        "confirming_labs": decision.confirming_labs,
                        "dissenting_labs": decision.dissenting_labs,
                        "arithmetic_verified": decision.arithmetic_verified,
                        "output_artifact": output_artifact,
                    }
                )

    report = {
        "packet_count": len(outcomes),
        "promoted_dossiers": sum(1 for o in outcomes if o["route_status"] == "PROMOTED_DOSSIER"),
        "cross_exam_splits": sum(1 for o in outcomes if o["route_status"] == "CROSS_EXAM"),
        "routed_detector_prs": sum(1 for o in outcomes if o["route_status"] == "ROUTED_DETECTOR_PR"),
        "outcomes": outcomes,
    }
    (DOSSIERS_DIR / "dry_run_adjudication_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def adjudicate_dry_run_packets(
    *,
    packets_dir: Path = PACKETS_DIR,
    verdicts_dir: Path = VERDICTS_DIR,
    database_url: str = DATABASE_URL,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """Execute 3-lab blind ACP adjudication in parallel per packet (#ngo-usaid-codex, #ngo-usaid-neon, #ngo-usaid-deepseek) and route."""
    verdicts_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((packets_dir / "dry_run_index.json").read_text(encoding="utf-8"))
    specs = default_three_lab_specs()
    telemetry_by_packet: list[dict[str, Any]] = []

    for idx_i, pkt_meta in enumerate(index["packets"], start=1):
        pid = str(pkt_meta["packet_id"])
        ppath = Path(pkt_meta["packet_path"])
        t0 = time.monotonic()
        print(
            f"[M4 {idx_i}/{len(index['packets'])}] Blind 3-lab ACP review for {pid} "
            f"({pkt_meta['detector_id']} / {pkt_meta['status_flag']})...",
            flush=True,
        )

        def _run_one(spec: Any, _ppath: Path = ppath, _pid: str = pid) -> tuple[str, dict[str, Any]]:
            out_path = verdicts_dir / f"{_pid}_{spec.slug}.json"
            if out_path.exists():
                VerdictJSON.model_validate_json(out_path.read_text(encoding="utf-8"))
                return spec.lab_channel, {"lab_channel": spec.lab_channel, "cached": True, "wall_clock_seconds": 0.0}
            verdict, meta = run_blind_packet_review(spec, _ppath, timeout_seconds=timeout_seconds)
            out_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return spec.lab_channel, meta

        lab_meta: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for ch, meta in pool.map(_run_one, specs):
                lab_meta[ch] = meta

        telemetry_by_packet.append(
            {
                "packet_id": pid,
                "detector_id": pkt_meta["detector_id"],
                "status_flag": pkt_meta["status_flag"],
                "wall_clock_seconds": round(time.monotonic() - t0, 2),
                "labs": lab_meta,
            }
        )

    routed = route_verdict_directory(verdicts_dir=verdicts_dir, packets_dir=packets_dir, database_url=database_url)
    combined = {
        "acp_labs": [
            {"lab_channel": s.lab_channel, "command": s.command[0], "models": list(s.model_candidates), "effort": s.effort_level}
            for s in specs
        ],
        "adjudication_telemetry": telemetry_by_packet,
        "routing_report": routed,
    }
    (DOSSIERS_DIR / "dry_run_full_summary.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return combined


def run_cross_exam_splits(
    *,
    packets_dir: Path = PACKETS_DIR,
    verdicts_dir: Path = VERDICTS_DIR,
    database_url: str = DATABASE_URL,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """Execute Round 2 adversarial EQCR cross-examination on all CROSS_EXAM split packets."""
    report = json.loads((DOSSIERS_DIR / "dry_run_adjudication_report.json").read_text(encoding="utf-8"))
    index = {p["packet_id"]: p for p in json.loads((packets_dir / "dry_run_index.json").read_text(encoding="utf-8"))["packets"]}
    specs_by_ch = {s.lab_channel: s for s in default_three_lab_specs()}
    r2_outcomes: list[dict[str, Any]] = []

    with psycopg.connect(database_url, autocommit=True) as pg:
        with pg.cursor() as cur:
            for o in report.get("outcomes", []):
                if o["route_status"] != "CROSS_EXAM":
                    continue
                pid = str(o["packet_id"])
                ppath = Path(index[pid]["packet_path"])
                manifest = SuspectPacketManifest.model_validate_json(ppath.read_text(encoding="utf-8"))
                ce_payload = json.loads((CROSS_EXAM_DIR / f"{pid}_cross_exam.json").read_text(encoding="utf-8"))
                dissenters = ce_payload.get("target_dissenters", [])

                # Load Round 1 verdicts and replace dissenting labs with Round 2 EQCR verdicts.
                verdicts_by_ch: dict[str, VerdictJSON] = {}
                for slug, ch in (
                    ("ngo_usaid_codex", "#ngo-usaid-codex"),
                    ("ngo_usaid_neon", "#ngo-usaid-neon"),
                    ("ngo_usaid_deepseek", "#ngo-usaid-deepseek"),
                ):
                    verdicts_by_ch[ch] = VerdictJSON.model_validate_json(
                        (verdicts_dir / f"{pid}_{slug}.json").read_text(encoding="utf-8")
                    )

                r2_meta: dict[str, Any] = {}
                for d_ch in dissenters:
                    spec = specs_by_ch[d_ch]
                    v2, meta = run_eqcr_cross_exam_round2(spec, ppath, ce_payload, timeout_seconds=timeout_seconds)
                    verdicts_by_ch[d_ch] = v2
                    r2_meta[d_ch] = meta
                    (verdicts_dir / f"{pid}_{spec.slug}_r2.json").write_text(v2.model_dump_json(indent=2) + "\n", encoding="utf-8")
                    cur.execute(
                        """
                        INSERT INTO model_verdicts (
                            packet_id, lab_channel, round_number, verdict_label,
                            recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                        ) VALUES (%s::uuid, %s, 2, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                        ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                            verdict_label = EXCLUDED.verdict_label,
                            recomputed_math_json = EXCLUDED.recomputed_math_json,
                            citations_json = EXCLUDED.citations_json,
                            harmless_checklist_json = EXCLUDED.harmless_checklist_json
                        """,
                        (
                            pid,
                            v2.lab_channel,
                            v2.verdict_label,
                            json.dumps(
                                {
                                    "inflow_usd": str(v2.recomputed_inflow_usd),
                                    "outflow_usd": str(v2.recomputed_outflow_usd),
                                    "delta_usd": str(v2.recomputed_delta_usd),
                                    "identity_confidence": v2.entity_identity_confidence,
                                }
                            ),
                            json.dumps([c.model_dump() for c in v2.citations]),
                            v2.harmless_checklist.model_dump_json(),
                        ),
                    )

                new_verdicts = list(verdicts_by_ch.values())
                new_dec = route_three_lab_verdicts(new_verdicts)
                if new_dec.status == "PROMOTED_DOSSIER":
                    category = _classify_dossier_category(manifest, new_dec)
                elif new_dec.status == "VERIFIED_DRIFT_PENDING_PBC":
                    category = "VERIFIED_DRIFT_PENDING_PBC"
                else:
                    category = None
                cur.execute(
                    "UPDATE suspect_packets SET status = %s, dossier_category = %s, updated_at = now() WHERE packet_id = %s::uuid",
                    (new_dec.status, category, pid),
                )
                if new_dec.status in ("PROMOTED_DOSSIER", "VERIFIED_DRIFT_PENDING_PBC") and category is not None:
                    md_path = DOSSIERS_DIR / f"{pid}.md"
                    md_txt = _render_dossier_markdown(manifest, new_verdicts, new_dec, category)
                    if new_dec.pbc_request_schedule:
                        md_txt += "\n\n## Required FOIA / Prepared-by-Client (PBC) Schedule\n" + "\n".join(
                            f"- {item}" for item in new_dec.pbc_request_schedule
                        ) + "\n"
                    md_path.write_text(md_txt, encoding="utf-8")

                r2_outcomes.append(
                    {
                        "packet_id": pid,
                        "award_identifier": manifest.award_identifier,
                        "dissenters_reexamined": dissenters,
                        "round2_status": new_dec.status,
                        "round2_target_channel": new_dec.target_channel,
                        "round2_labels": {ch: v.verdict_label for ch, v in sorted(verdicts_by_ch.items())},
                        "round2_meta": r2_meta,
                    }
                )

    out = {"cross_examined_count": len(r2_outcomes), "outcomes": r2_outcomes}
    (CROSS_EXAM_DIR / "round2_eqcr_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 4 10-packet dry-run harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare", help="Select 10 diverse passing leads, harvest primary docs, and compile packets.")
    p_prep.add_argument("--count", type=int, default=10)
    p_prep.add_argument("--no-cdp-fallback", action="store_true")

    p_adj = sub.add_parser("adjudicate", help="Run 3 blind ACP labs (#ngo-usaid-codex, #ngo-usaid-neon, #ngo-usaid-deepseek) and route.")
    p_adj.add_argument("--timeout", type=float, default=240.0)

    p_ce = sub.add_parser("cross-exam", help="Run Round 2 adversarial EQCR cross-examination on CROSS_EXAM splits.")
    p_ce.add_argument("--timeout", type=float, default=240.0)

    p_route = sub.add_parser("route", help="Validate 3-lab VerdictJSONs, persist to Postgres, and route dossiers.")
    p_route.add_argument("--verdicts-dir", type=Path, default=VERDICTS_DIR)

    args = parser.parse_args()
    if args.cmd == "prepare":
        res = prepare_dry_run_packets(count=args.count, allow_cdp_fallback=not args.no_cdp_fallback)
        print(json.dumps(res, indent=2))
    elif args.cmd == "adjudicate":
        res = adjudicate_dry_run_packets(timeout_seconds=args.timeout)
        print(json.dumps(res, indent=2))
    elif args.cmd == "cross-exam":
        res = run_cross_exam_splits(timeout_seconds=args.timeout)
        print(json.dumps(res, indent=2))
    elif args.cmd == "route":
        res = route_verdict_directory(verdicts_dir=args.verdicts_dir)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
