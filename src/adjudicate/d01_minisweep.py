"""10-packet 3-lab blind ACP mini-sweep on top d01_v2 longitudinal overhead-drift leads + auto-EQCR + Buzz publish."""

from __future__ import annotations

import argparse
import json
import os
import time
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
    _record_artifact_pg,
    _render_dossier_markdown,
)
from adjudicate.packets import cap_schedule_rows, compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import SuspectPacketManifest, VerdictJSON
from adjudicate.sweep50 import _publish_to_buzz
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import save_content_addressed

D01_SWEEP_DIR = ARTIFACTS_DIR / "d01_minisweep"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _build_d01_v2_evidence_slice(ein: str, lead: dict[str, Any], parquet_root: Path) -> tuple[dict[str, Any], str]:
    """Assemble full 2009-2025 annual Form 990 overhead + Schedule I/F/L/Part VII-B context for one d01_v2 lead."""
    core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    si_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet")
    p7b_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7b.parquet")
    bmf_p = _esc(parquet_root / "irs_eo_bmf.parquet")

    repro_sql = f"""
SELECT c.ein, c.tax_year, MAX(c.total_revenue) AS rev, MAX(c.total_expenses_part_ix) AS exp,
       MAX(c.mgmt_general_expenses) AS mgmt, MAX(c.other_fees_part_ix_11g) AS line_11g,
       MAX(COALESCE(c.sched_f_part1_exp,0)+COALESCE(c.sched_f_part2_grants,0)) AS sched_f
FROM read_parquet('{core_glob}', union_by_name=true) c
WHERE c.ein = '{ein}' AND c.tax_year BETWEEN 2009 AND 2025
GROUP BY 1, 2 ORDER BY 2;
""".strip()

    with memory_duckdb() as conn:
        bmf = conn.execute(
            f"SELECT org_name, ntee_code, state, zip5 FROM read_parquet('{bmf_p}') WHERE ein = ? LIMIT 1",
            [ein],
        ).fetchone()
        annual = conn.execute(
            f"""
            WITH si AS (
                SELECT tax_year, SUM(COALESCE(cash_grant_amt, 0.0)) AS sched_i_cash
                FROM read_parquet('{si_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year BETWEEN 2009 AND 2025
                GROUP BY 1
            ),
            core AS (
                SELECT
                    tax_year,
                    MAX(tax_period_end) AS tax_period_end,
                    MAX(object_id) AS object_id,
                    MAX(total_revenue) AS rev,
                    MAX(govt_grants_part_viii_1e) AS govt_1e,
                    MAX(total_expenses_part_ix) AS exp,
                    MAX(COALESCE(mgmt_general_expenses, 0.0)) AS mgmt,
                    MAX(COALESCE(other_fees_part_ix_11g, 0.0)) AS line_11g,
                    GREATEST(MAX(COALESCE(sched_f_part1_exp, 0.0)), MAX(COALESCE(sched_f_part2_grants, 0.0))) AS sched_f
                FROM read_parquet('{core_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year BETWEEN 2009 AND 2025
                GROUP BY 1
            )
            SELECT c.tax_year, c.tax_period_end,
                   CASE WHEN TRY_CAST(c.tax_period_end AS DATE) >= DATE '2018-12-15' THEN 1 ELSE 0 END AS asu_active,
                   c.object_id, c.rev, c.govt_1e, c.exp, c.mgmt, c.line_11g, c.sched_f,
                   COALESCE(si.sched_i_cash, 0.0) AS sched_i_cash,
                   ROUND(100.0 * (c.mgmt + c.line_11g) / GREATEST(c.exp - COALESCE(si.sched_i_cash, 0.0), c.exp * 0.1), 2) AS adj_ov_pct
            FROM core c LEFT JOIN si ON c.tax_year = si.tax_year
            ORDER BY c.tax_year
            """,
            [ein, ein],
        ).fetchall()
        top_contractors = conn.execute(
            f"""
            SELECT contractor_name_norm, MAX(services_desc) AS services_desc,
                   COUNT(DISTINCT tax_year) AS yrs, ROUND(SUM(compensation_amt), 2) AS total_comp_usd
            FROM read_parquet('{p7b_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year >= 2018
            GROUP BY 1 ORDER BY total_comp_usd DESC LIMIT 10
            """,
            [ein],
        ).fetchall()

    ctx = cap_schedule_rows(
        {
            "detector_id": "d01_vanishing_field_dollar",
            "mode": "d01_v3_asu_2016_14_controlled",
            "ein": ein,
            "org_name": bmf[0] if bmf else ein,
            "ntee_code": bmf[1] if bmf else "",
            "location": f"{bmf[3]}, {bmf[2]}" if bmf else "",
            "lead_evidence": json.loads(lead["evidence_json"]) if lead.get("evidence_json") else {},
            "annual_990_capture_curve_2009_2025": [
                {
                    "tax_year": int(r[0]),
                    "tax_period_end": str(r[1]),
                    "asu_2016_14_active": bool(r[2]),
                    "object_id": str(r[3]),
                    "total_revenue": round(float(r[4] or 0.0), 2),
                    "govt_grants_1e": round(float(r[5] or 0.0), 2),
                    "total_expenses": round(float(r[6] or 0.0), 2),
                    "mgmt_general": round(float(r[7] or 0.0), 2),
                    "line_11g_fees": round(float(r[8] or 0.0), 2),
                    "sched_f_foreign": round(float(r[9] or 0.0), 2),
                    "sched_i_domestic": round(float(r[10] or 0.0), 2),
                    "adj_overhead_11g_pct": float(r[11] or 0.0),
                }
                for r in annual
            ],
            "top_part7b_contractors_2018_plus": [
                {"contractor": str(r[0]), "services": str(r[1] or "")[:80], "years": int(r[2]), "total_comp_usd": float(r[3] or 0.0)}
                for r in top_contractors
            ],
        },
        max_rows=15,
    )
    return ctx, repro_sql


def run_d01_v2_minisweep(
    *,
    limit: int = 10,
    workers: int = 2,
    timeout_seconds: float = 300.0,
    publish_buzz: bool = True,
    skip_eins: set[str] | None = None,
    parquet_root: Path = PARQUET_DIR,
    database_url: str = DATABASE_URL,
) -> dict[str, Any]:
    """Run a 3-lab blind ACP review on unadjudicated top d01_v3 overhead-drift primes + auto-EQCR."""
    D01_SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    PACKETS_DIR.mkdir(parents=True, exist_ok=True)
    VERDICTS_DIR.mkdir(parents=True, exist_ok=True)
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    CROSS_EXAM_DIR.mkdir(parents=True, exist_ok=True)
    DETECTOR_PRS_DIR.mkdir(parents=True, exist_ok=True)

    fp = parquet_root / "detector_leads" / "d01_vanishing_field_dollar_leads.parquet"
    cols = [
        "detector_id", "canonical_entity_id", "ein", "uei", "award_identifier",
        "fiscal_year", "constant_dollars", "score", "status_flag", "evidence_json",
    ]
    skip = skip_eins or set()
    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT detector_id, canonical_entity_id, ein, uei, award_identifier,
                   fiscal_year, constant_dollars, score, status_flag, evidence_json
            FROM read_parquet('{_esc(fp)}')
            ORDER BY constant_dollars DESC NULLS LAST, score DESC NULLS LAST
            """
        ).fetchall()
    leads = [dict(zip(cols, r, strict=True)) for r in rows if str(r[2]) not in skip][:limit]

    packets: list[dict[str, Any]] = []
    with psycopg.connect(database_url, autocommit=True) as pg:
        with pg.cursor() as cur:
            for lead in leads:
                packet_id = str(uuid.uuid4())
                ein = str(lead["ein"])
                awd = str(lead["award_identifier"])
                const_usd = Decimal(str(round(float(lead["constant_dollars"] or 0.0), 2)))

                valid_canon_id: str | None = None
                if lead.get("canonical_entity_id"):
                    cur.execute(
                        "SELECT canonical_entity_id::text FROM entity_crosswalk WHERE canonical_entity_id::text = %s",
                        (str(lead["canonical_entity_id"]),),
                    )
                    r = cur.fetchone()
                    if r:
                        valid_canon_id = r[0]

                ctx, repro_sql = _build_d01_v2_evidence_slice(ein, lead, parquet_root)
                ev_bytes = (json.dumps(ctx, indent=2, default=str) + "\n").encode("utf-8")
                ev_sha, ev_path = save_content_addressed(ev_bytes, ".json")
                _record_artifact_pg(
                    cur, sha256=ev_sha, source_url=f"local://parquet/d01_v2/{ein}",
                    final_url=None, media_type="application/json", byte_size=len(ev_bytes),
                    local_path=ev_path, transport_used="httpx", extracted_meta={"role": "d01_v2_capture_curve"},
                )
                sql_bytes = repro_sql.encode("utf-8")
                sql_sha, sql_path = save_content_addressed(sql_bytes, ".sql")
                _record_artifact_pg(
                    cur, sha256=sql_sha, source_url=f"local://sql/d01_v2/{ein}",
                    final_url=None, media_type="text/plain", byte_size=len(sql_bytes),
                    local_path=sql_path, transport_used="httpx", extracted_meta={"role": "reproducible_duckdb_query"},
                )

                manifest = compile_suspect_packet(
                    detector_id="d01_vanishing_field_dollar",
                    ledger_slice={
                        "stratum": "d01_v2_longitudinal_capture_drift",
                        "org_name": ctx["org_name"],
                        "ein": ein,
                        "status_flag": lead["status_flag"],
                        "score": float(lead["score"] or 0.0),
                        "evidence": ctx["lead_evidence"],
                    },
                    artifact_specs=[
                        (ev_path, "application/json", "d01_v2_capture_curve"),
                        (sql_path, "text/plain", "reproducible_duckdb_query"),
                    ],
                    constant_dollars=const_usd,
                    canonical_entity_id=valid_canon_id,
                    award_identifier=awd,
                    packet_id=packet_id,
                    base_dir=REPO_ROOT,
                )
                p_path = PACKETS_DIR / f"{packet_id}.json"
                p_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
                cur.execute(
                    """
                    INSERT INTO suspect_packets (
                        packet_id, detector_id, canonical_entity_id, award_identifier,
                        constant_dollars, manifest_json, artifact_sha256s, status
                    ) VALUES (%s::uuid, %s, %s, %s, %s, %s::jsonb, %s, 'QUEUED')
                    ON CONFLICT (packet_id) DO NOTHING
                    """,
                    (packet_id, "d01_vanishing_field_dollar", valid_canon_id, awd, const_usd, manifest.model_dump_json(), [a.sha256 for a in manifest.artifacts]),
                )
                packets.append(
                    {
                        "packet_id": packet_id,
                        "packet_path": str(p_path),
                        "ein": ein,
                        "org_name": ctx["org_name"],
                        "award_identifier": awd,
                        "constant_dollars": float(const_usd),
                    }
                )

    specs = default_three_lab_specs()
    specs_by_ch = {s.lab_channel: s for s in specs}
    dossiers_ch = os.environ.get("BUZZ_NGO_USAID_DOSSIERS_CHANNEL_ID", "")

    def _adjudicate_one(arg: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx_i, pmeta = arg
        pid = pmeta["packet_id"]
        ppath = Path(pmeta["packet_path"])
        t0 = time.monotonic()
        print(f"[D01_V2 {idx_i}/{len(packets)}] {pmeta['org_name']} ({pmeta['award_identifier']}, ${pmeta['constant_dollars']/1e9:.2f}B)...", flush=True)
        try:
            manifest = SuspectPacketManifest.model_validate_json(ppath.read_text(encoding="utf-8"))

            def _run_lab(spec: Any) -> VerdictJSON:
                out_path = VERDICTS_DIR / f"{pid}_{spec.slug}.json"
                if out_path.exists():
                    return VerdictJSON.model_validate_json(out_path.read_text(encoding="utf-8"))
                v, _ = run_blind_packet_review(spec, ppath, timeout_seconds=timeout_seconds)
                out_path.write_text(v.model_dump_json(indent=2) + "\n", encoding="utf-8")
                return v

            with ThreadPoolExecutor(max_workers=3) as lab_pool:
                verdicts: list[VerdictJSON] = list(lab_pool.map(_run_lab, specs))

            dec = route_three_lab_verdicts(verdicts)
            r2_ran = False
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

                    if dec.status == "CROSS_EXAM" and dec.cross_exam_payload:
                        r2_ran = True
                        (CROSS_EXAM_DIR / f"{pid}_cross_exam.json").write_text(
                            json.dumps(dec.cross_exam_payload, indent=2) + "\n", encoding="utf-8"
                        )
                        v_by_ch = {v.lab_channel: v for v in verdicts}
                        for d_ch in dec.cross_exam_payload.get("target_dissenters", []):
                            if d_ch not in specs_by_ch:
                                continue
                            d_spec = specs_by_ch[d_ch]
                            r2_file = VERDICTS_DIR / f"{pid}_{d_spec.slug}_r2.json"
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
                        verdicts = list(v_by_ch.values())
                        dec = route_three_lab_verdicts(verdicts)

                    if dec.status == "PROMOTED_DOSSIER":
                        cat = "CLAIM_BEARING_DISCREPANCY"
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
                            "stratum": "d01_v4_longitudinal_capture_drift",
                            "category": cat,
                            "status": dec.status,
                            "confirming_labs": dec.confirming_labs,
                            "arithmetic_verified": dec.arithmetic_verified,
                            "round2_eqcr_triggered": r2_ran,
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
                    json.dumps(dec.detector_pr_payload, indent=2) + "\n", encoding="utf-8"
                )

            out = {
                **pmeta,
                "final_status": dec.status,
                "round2_eqcr_triggered": r2_ran,
                "labels": {v.lab_channel: v.verdict_label for v in verdicts},
                "wall_clock_seconds": round(time.monotonic() - t0, 2),
            }
            print(f"  -> DONE d01_v2 | {pmeta['org_name']} => {dec.status} (r2={r2_ran}, {out['wall_clock_seconds']}s)", flush=True)
            return out
        except Exception as exc:
            print(f"  -> ERR d01_v2 | {pmeta['org_name']}: {exc}", flush=True)
            return {**pmeta, "final_status": "ERROR", "error": str(exc)}

    outcomes: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_adjudicate_one, enumerate(packets, start=1)):
            outcomes.append(res)

    summary = {
        "packet_count": len(outcomes),
        "promoted_dossiers": sum(1 for o in outcomes if o["final_status"] == "PROMOTED_DOSSIER"),
        "cross_exam_remaining": sum(1 for o in outcomes if o["final_status"] == "CROSS_EXAM"),
        "routed_detector_prs": sum(1 for o in outcomes if o["final_status"] == "ROUTED_DETECTOR_PR"),
        "errors": sum(1 for o in outcomes if o["final_status"] == "ERROR"),
        "outcomes": outcomes,
    }
    (D01_SWEEP_DIR / "d01_v3_minisweep_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="3-lab blind mini-sweep on top d01_v3 ASU-2016-14 controlled leads.")
    parser.add_argument("--limit", type=int, default=7)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--skip-eins", type=str, default="")
    parser.add_argument("--no-buzz", action="store_true")
    args = parser.parse_args()
    skip = {e.strip() for e in args.skip_eins.split(",") if e.strip()}
    print(
        json.dumps(
            run_d01_v2_minisweep(
                limit=args.limit,
                workers=args.workers,
                timeout_seconds=args.timeout,
                publish_buzz=not args.no_buzz,
                skip_eins=skip,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
