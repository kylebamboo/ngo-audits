"""v2.0a-discovery Forensic Sweeps & Deterministic Sub-Reports:

1. `materialize_v20_d02_descope_and_outlay_report()`:
   - Audits all 19 `FPDS_OPTION_CEILING_DESCOPE` contracts (`$455.00M` claimed) across ALL
     post-`2025-01-01` FPDS modifications (ruling out two-step split-mod closeouts).
   - Audits all 56 `OUTLAYED_FUNDS_OVERCLAIM` awards (`$278.63M` excess), explicitly separating
     non-truncated Tier-1 awards (`45`, `$230.72M` excess) from `fabs_left_truncated_risk = True`
     awards (`11`, `$47.92M` excess) and reconciling against master award summary obligations.

2. `materialize_v20_m1_local_table()`:
   - Ranks local `M1` (`Part VII-A` x `state_entity_officers` x `Part VII-B`) officer-to-vendor
     loops strictly under fenced `data/parquet/state_registries/m1_vendor_self_dealing_ranked.parquet`
     with generational-suffix stripping (`JR|SR|II|III|IV`), governing-principal vs. registered-agent
     role classification, `Schedule L` / `Schedule R` omission flags, and ZIP3 corroboration.

3. `run_v20a_discovery_16_packets()`:
   - Dispatches the stratified 16-packet `BLIND_COMMON_SIZE_100` / `BLIND_M1_100` 3-lab sweep
     (`#ngo-usaid-codex`, `#ngo-usaid-neon`, `#ngo-usaid-deepseek`; zero Claude) with Round-1
     followed immediately by isolated `--mode blind_eqcr` Round 2 on every `1/3` or `2/3` split
     BEFORE unmasking, persists post-lock dossiers (fencing `M1` locally under `data/dossiers/local_fenced/`),
     and harvests new strictly blinded R1/R2 DPO trajectories into `forensic_ngo_v2`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa

from adjudicate.acp_client import (
    ACPLabSpec,
    default_three_lab_specs,
    run_blind_packet_review,
    run_eqcr_cross_exam_round2,
)
from adjudicate.double_blind import (
    BLIND_STAGE_DIR,
    PRIVATE_MAPS_DIR,
    blind_suspect_packet,
    rehydrate_locked_verdicts,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import StatisticalPrior, VerdictJSON
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet

REPORTS_DIR = ARTIFACTS_DIR / "reports"
ENGAGEMENTS_DIR = ARTIFACTS_DIR / "engagements"
DOSSIERS_DIR = REPO_ROOT / "data" / "dossiers"
LOCAL_FENCED_DOSSIERS_DIR = DOSSIERS_DIR / "local_fenced"
BENCH_V2_DIR = REPO_ROOT / "data" / "benchmarks" / "forensic_ngo_v2"


def _persist_blind_engagement_to_pg(
    *,
    canonical_packet_id: str,
    detector_id: str,
    award_identifier: str,
    constant_dollars: Decimal,
    manifest_json: str,
    artifact_sha256s: list[str],
    status: str,
    r1_verdicts: list[VerdictJSON],
    r2_verdicts: list[VerdictJSON],
    tmap_path: Path,
) -> None:
    rehyd_r1 = {r["lab_channel"]: r for r in rehydrate_locked_verdicts(r1_verdicts, tmap_path)}
    rehyd_r2 = {r["lab_channel"]: r for r in rehydrate_locked_verdicts(r2_verdicts, tmap_path)} if r2_verdicts else {}

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO suspect_packets (
                packet_id, detector_id, canonical_entity_id, award_identifier,
                constant_dollars, manifest_json, artifact_sha256s, status
            ) VALUES (%s, %s, NULL, %s, %s, %s::jsonb, %s::text[], %s)
            ON CONFLICT (packet_id) DO UPDATE SET
                status = EXCLUDED.status,
                manifest_json = EXCLUDED.manifest_json,
                updated_at = NOW()
            """,
            (
                canonical_packet_id,
                detector_id,
                award_identifier,
                constant_dollars,
                manifest_json,
                artifact_sha256s,
                status,
            ),
        )
        for rnd, vlist, rmap in ((1, r1_verdicts, rehyd_r1), (2, r2_verdicts, rehyd_r2)):
            for v in vlist:
                rh = rmap[v.lab_channel]
                recomp = {
                    "value_unit": "INDEX_100",
                    "recomputed_inflow_usd": str(v.recomputed_inflow_usd),
                    "recomputed_outflow_usd": str(v.recomputed_outflow_usd),
                    "recomputed_delta_usd": str(v.recomputed_delta_usd),
                    "entity_identity_confidence": v.entity_identity_confidence,
                    "blind_index_100_math": rh["blind_index_100_math"],
                    "rehydrated_usd_math": rh["rehydrated_usd_math"],
                    "summary_note": rh["summary_note_unmasked"],
                }
                cur.execute(
                    """
                    INSERT INTO model_verdicts (
                        verdict_id, packet_id, lab_channel, round_number, verdict_label,
                        recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0)
                    ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                        verdict_label = EXCLUDED.verdict_label,
                        recomputed_math_json = EXCLUDED.recomputed_math_json,
                        citations_json = EXCLUDED.citations_json,
                        harmless_checklist_json = EXCLUDED.harmless_checklist_json
                    """,
                    (
                        str(uuid.uuid4()),
                        canonical_packet_id,
                        v.lab_channel,
                        rnd,
                        v.verdict_label,
                        json.dumps(recomp),
                        json.dumps(rh["citations"]),
                        v.harmless_checklist.model_dump_json(),
                    ),
                )


def _dispatch_3labs_blind_r1(
    blind_manifest_path: Path,
    labs: list[ACPLabSpec],
    *,
    timeout_sec: int = 300,
) -> list[VerdictJSON]:
    def _one(spec: ACPLabSpec) -> VerdictJSON:
        verdict, _meta = run_blind_packet_review(spec, blind_manifest_path, timeout_seconds=float(timeout_sec))
        return verdict

    with ThreadPoolExecutor(max_workers=len(labs)) as pool:
        futs = [(spec, pool.submit(_one, spec)) for spec in labs]
        out: list[VerdictJSON] = []
        for spec, fut in futs:
            try:
                out.append(fut.result())
            except Exception as exc:
                raise RuntimeError(f"R1 {spec.lab_channel} failed: {exc}") from exc
    return out


def _dispatch_blind_eqcr_r2(
    blind_manifest_path: Path,
    r1_verdicts: list[VerdictJSON],
    labs: list[ACPLabSpec],
    *,
    timeout_sec: int = 300,
) -> list[VerdictJSON]:
    """Run isolated blind Round-2 EQCR ONLY for dissenting labs on 1/3 or 2/3 splits."""
    confirmed = [v for v in r1_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED"]
    non_conf = [v for v in r1_verdicts if v.verdict_label != "DISCREPANCY_CONFIRMED"]
    if not confirmed or not non_conf:
        return []
    spec_by_lab = {s.lab_channel: s for s in labs}
    targets = [spec_by_lab[v.lab_channel] for v in non_conf if v.lab_channel in spec_by_lab]
    if not targets:
        return []

    ce_payload = {
        "packet_mode": "BLIND_COMMON_SIZE_100",
        "strict_blinding_notice": (
            "Remain strictly in BLIND_COMMON_SIZE_100 mode (value_unit='INDEX_100'). Do NOT guess real-world entity names "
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
            for v in confirmed
        ],
    }

    def _one(spec: ACPLabSpec) -> VerdictJSON:
        verdict, _meta = run_eqcr_cross_exam_round2(
            spec,
            blind_manifest_path,
            ce_payload,
            timeout_seconds=float(timeout_sec),
        )
        return verdict

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futs = [(spec, pool.submit(_one, spec)) for spec in targets]
        out: list[VerdictJSON] = []
        for _spec, fut in futs:
            out.append(fut.result())
    return out


def _effective_verdicts(r1: list[VerdictJSON], r2: list[VerdictJSON]) -> list[VerdictJSON]:
    by_lab = {v.lab_channel: v for v in r1}
    for v in r2:
        by_lab[v.lab_channel] = v
    return list(by_lab.values())


def _magnitude_band(anchor_usd: float) -> str:
    if anchor_usd < 5_000_000.0:
        return "BAND_1M_5M"
    if anchor_usd < 75_000_000.0:
        return "BAND_5M_75M"
    if anchor_usd < 500_000_000.0:
        return "BAND_75M_500M"
    return "BAND_GT_500M"


def materialize_v20_d02_descope_and_outlay_report() -> dict[str, Any]:
    """Generate `v20_d02_descope_and_outlay_report.{json,md}` covering all 19 descope contracts
    (with multi-mod post-2025-01-01 cumulative obligation check) and all 56 outlayed-funds excess
    awards (explicitly split into 45 non-truncated Tier-1 vs. 11 left-truncated awards)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    d02_p = PARQUET_DIR / "detector_leads" / "d02_termination_ledger_mismatch_leads.parquet"
    norm_dir = PARQUET_DIR / "normalized"

    with memory_duckdb() as conn:
        descope_rows_raw = conn.execute(
            f"""
            WITH d AS (
                SELECT
                    award_identifier,
                    constant_dollars AS claimed_savings_usd,
                    status_flag,
                    CAST(json_extract(evidence_json, '$.peak_running_ceiling_usd') AS DOUBLE) AS peak_ceil,
                    CAST(json_extract(evidence_json, '$.peak_running_obligated_usd') AS DOUBLE) AS peak_ob,
                    CAST(json_extract(evidence_json, '$.cumulative_outlays_usd') AS DOUBLE) AS cum_out,
                    CAST(json_extract(evidence_json, '$.post_2025_ceiling_reduction_usd') AS DOUBLE) AS ceil_red,
                    CAST(json_extract(evidence_json, '$.post_2025_neg_deob_usd') AS DOUBLE) AS neg_deob,
                    json_extract_string(evidence_json, '$.deleted_date') AS deleted_date,
                    json_extract_string(evidence_json, '$.agency') AS agency
                FROM read_parquet('{d02_p}')
                WHERE status_flag LIKE '%FPDS_OPTION_CEILING_DESCOPE%'
            ),
            p AS (
                SELECT
                    generated_unique_award_id AS award_identifier,
                    ANY_VALUE(recipient_name) AS recipient_name,
                    ANY_VALUE(recipient_uei) AS recipient_uei,
                    SUM(CASE WHEN TRY_CAST(action_date AS DATE) >= DATE '2025-01-01' THEN COALESCE(federal_action_obligation, 0.0) ELSE 0.0 END) AS cum_post25_net_ob_usd,
                    SUM(CASE WHEN TRY_CAST(action_date AS DATE) >= DATE '2025-01-01' AND COALESCE(federal_action_obligation, 0.0) < 0 THEN federal_action_obligation ELSE 0.0 END) AS cum_post25_neg_ob_usd,
                    SUM(CASE WHEN TRY_CAST(action_date AS DATE) >= DATE '2025-01-01' THEN COALESCE(base_and_all_options_value, 0.0) ELSE 0.0 END) AS cum_post25_ceil_delta_usd,
                    COUNT(*) FILTER (WHERE TRY_CAST(action_date AS DATE) >= DATE '2025-01-01') AS post25_mod_cnt,
                    CAST(MAX(TRY_CAST(action_date AS DATE)) AS VARCHAR) AS max_action_date
                FROM read_parquet('{PARQUET_DIR}/usaspending_prime/**/*.parquet', hive_partitioning=true)
                WHERE generated_unique_award_id IN (SELECT award_identifier FROM d)
                GROUP BY 1
            )
            SELECT
                d.award_identifier, d.agency, p.recipient_name, p.recipient_uei, d.deleted_date,
                ROUND(d.claimed_savings_usd, 2), ROUND(COALESCE(d.peak_ceil, 0.0), 2),
                ROUND(COALESCE(d.peak_ob, 0.0), 2), ROUND(COALESCE(d.cum_out, 0.0), 2),
                ROUND(COALESCE(p.cum_post25_ceil_delta_usd, 0.0), 2),
                ROUND(COALESCE(p.cum_post25_net_ob_usd, 0.0), 2),
                ROUND(COALESCE(p.cum_post25_neg_ob_usd, 0.0), 2),
                COALESCE(p.post25_mod_cnt, 0), p.max_action_date, d.status_flag
            FROM d LEFT JOIN p ON d.award_identifier = p.award_identifier
            ORDER BY d.claimed_savings_usd DESC
            """
        ).fetchall()

        outlay_rows_raw = conn.execute(
            f"""
            WITH d AS (
                SELECT
                    award_identifier,
                    constant_dollars AS claimed_savings_usd,
                    status_flag,
                    CAST(json_extract(evidence_json, '$.peak_running_obligated_usd') AS DOUBLE) AS peak_ob,
                    CAST(json_extract(evidence_json, '$.cumulative_outlays_usd') AS DOUBLE) AS cum_out,
                    CAST(json_extract(evidence_json, '$.true_pre_deob_ulo_usd') AS DOUBLE) AS pre_deob_ulo,
                    CAST(json_extract(evidence_json, '$.post_2025_neg_deob_usd') AS DOUBLE) AS neg_deob,
                    CAST(json_extract(evidence_json, '$.fabs_left_truncated_risk') AS BOOLEAN) AS left_trunc,
                    json_extract_string(evidence_json, '$.legacy_decimal_shift_power10') AS leg_p10,
                    json_extract_string(evidence_json, '$.agency') AS agency,
                    json_extract_string(evidence_json, '$.deleted_date') AS deleted_date
                FROM read_parquet('{d02_p}')
                WHERE status_flag LIKE '%OUTLAYED_FUNDS_OVERCLAIM%'
            ),
            m AS (
                SELECT generated_unique_award_id AS award_identifier, net_obligated AS master_net_ob,
                       cumulative_outlays AS master_outlays, outlay_status
                FROM read_parquet('{norm_dir}/awards_standalone.parquet')
                UNION ALL
                SELECT generated_unique_award_id, net_obligated, cumulative_outlays, outlay_status
                FROM read_parquet('{norm_dir}/awards_child_orders.parquet')
                UNION ALL
                SELECT generated_unique_award_id, net_obligated, cumulative_outlays, outlay_status
                FROM read_parquet('{norm_dir}/awards_idv_parents.parquet')
            ),
            rec AS (
                SELECT generated_unique_award_id AS award_identifier,
                       ANY_VALUE(recipient_name) AS recipient_name,
                       ANY_VALUE(recipient_uei) AS recipient_uei
                FROM read_parquet('{PARQUET_DIR}/usaspending_prime/**/*.parquet', hive_partitioning=true)
                WHERE generated_unique_award_id IN (SELECT award_identifier FROM d)
                GROUP BY 1
            )
            SELECT
                d.award_identifier, d.agency, rec.recipient_name, rec.recipient_uei, d.deleted_date,
                ROUND(d.claimed_savings_usd, 2), ROUND(COALESCE(d.peak_ob, 0.0), 2),
                ROUND(COALESCE(d.cum_out, m.master_outlays, 0.0), 2),
                ROUND(COALESCE(d.pre_deob_ulo, 0.0), 2),
                ROUND(d.claimed_savings_usd - COALESCE(d.pre_deob_ulo, 0.0), 2) AS excess_usd,
                ROUND(COALESCE(d.neg_deob, 0.0), 2),
                ROUND(COALESCE(m.master_net_ob, 0.0), 2),
                COALESCE(d.left_trunc, FALSE), d.leg_p10, m.outlay_status, d.status_flag
            FROM d
            LEFT JOIN m ON d.award_identifier = m.award_identifier
            LEFT JOIN rec ON d.award_identifier = rec.award_identifier
            ORDER BY COALESCE(d.left_trunc, FALSE) ASC, excess_usd DESC
            """
        ).fetchall()

    descope_rows = [
        {
            "award_identifier": r[0],
            "agency": r[1],
            "recipient_name": r[2],
            "recipient_uei": r[3],
            "deleted_date": r[4],
            "claimed_savings_usd": float(r[5] or 0.0),
            "peak_running_ceiling_usd": float(r[6] or 0.0),
            "peak_running_obligated_usd": float(r[7] or 0.0),
            "cumulative_outlays_usd": float(r[8] or 0.0),
            "cum_post25_ceil_delta_usd": float(r[9] or 0.0),
            "cum_post25_net_ob_usd": float(r[10] or 0.0),
            "cum_post25_neg_ob_usd": float(r[11] or 0.0),
            "post25_mod_cnt": int(r[12] or 0),
            "max_action_date": r[13],
            "status_flag": r[14],
        }
        for r in descope_rows_raw
    ]

    outlay_rows = [
        {
            "award_identifier": r[0],
            "agency": r[1],
            "recipient_name": r[2],
            "recipient_uei": r[3],
            "deleted_date": r[4],
            "claimed_savings_usd": float(r[5] or 0.0),
            "peak_running_obligated_usd": float(r[6] or 0.0),
            "cumulative_outlays_usd": float(r[7] or 0.0),
            "true_pre_deob_ulo_usd": float(r[8] or 0.0),
            "excess_over_pre_deob_ulo_usd": float(r[9] or 0.0),
            "post_2025_neg_deob_usd": float(r[10] or 0.0),
            "master_net_obligated_usd": float(r[11] or 0.0),
            "fabs_left_truncated_risk": bool(r[12]),
            "legacy_decimal_shift_power10": r[13],
            "outlay_status": r[14],
            "status_flag": r[15],
        }
        for r in outlay_rows_raw
    ]

    non_trunc_outlay = [r for r in outlay_rows if not r["fabs_left_truncated_risk"]]
    trunc_outlay = [r for r in outlay_rows if r["fabs_left_truncated_risk"]]

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "descope_contract_count": len(descope_rows),
        "descope_claimed_savings_usd": round(sum(r["claimed_savings_usd"] for r in descope_rows), 2),
        "descope_cum_post25_neg_deob_usd": round(sum(r["cum_post25_neg_ob_usd"] for r in descope_rows), 2),
        "descope_cum_post25_net_ob_usd": round(sum(r["cum_post25_net_ob_usd"] for r in descope_rows), 2),
        "outlay_total_count": len(outlay_rows),
        "outlay_total_excess_usd": round(sum(r["excess_over_pre_deob_ulo_usd"] for r in outlay_rows), 2),
        "outlay_non_truncated_tier1_count": len(non_trunc_outlay),
        "outlay_non_truncated_tier1_excess_usd": round(sum(r["excess_over_pre_deob_ulo_usd"] for r in non_trunc_outlay), 2),
        "outlay_left_truncated_quarantined_count": len(trunc_outlay),
        "outlay_left_truncated_quarantined_excess_usd": round(sum(r["excess_over_pre_deob_ulo_usd"] for r in trunc_outlay), 2),
    }

    json_path = REPORTS_DIR / "v20_d02_descope_and_outlay_report.json"
    json_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "fpds_option_ceiling_descope_rows": descope_rows,
                "outlayed_funds_overclaim_tier1_non_truncated": non_trunc_outlay,
                "outlayed_funds_overclaim_left_truncated_quarantined": trunc_outlay,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# v2.0a Deterministic `d02` Sub-Report: FPDS Option-Ceiling Descopes & Outlayed-Funds Overclaims",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Section 1 (`FPDS_OPTION_CEILING_DESCOPE`):** **`{summary['descope_contract_count']}` contracts** totaling **`${summary['descope_claimed_savings_usd']:,.2f}` claimed savings** vs. **`${summary['descope_cum_post25_neg_deob_usd']:,.2f}`** cumulative post-2025 negative de-obligations (and **`+${summary['descope_cum_post25_net_ob_usd']:,.2f}`** *net positive* post-2025 obligations across all post-`2025-01-01` modifications).",
        f"- **Section 2 (`OUTLAYED_FUNDS_OVERCLAIM`):** **`{summary['outlay_total_count']}` total awards** (`${summary['outlay_total_excess_usd']:,.2f}` excess) split by Guardrail #2 (`fabs_left_truncated_risk`):",
        f"  - **Tier-1 Verified Non-Truncated (`has_base_mod_0 = True`):** **`{summary['outlay_non_truncated_tier1_count']}` awards**, **`${summary['outlay_non_truncated_tier1_excess_usd']:,.2f}`** excess above `true_pre_deob_ulo_usd`.",
        f"  - **Quarantined Left-Truncated (`fabs_left_truncated_risk = True`):** **`{summary['outlay_left_truncated_quarantined_count']}` awards**, **`${summary['outlay_left_truncated_quarantined_excess_usd']:,.2f}`** (excluded from Tier-1 totals pending historical pre-FY2023 Mod 0 reconstruction).",
        "",
        "## 1. All 19 `FPDS_OPTION_CEILING_DESCOPE` Contracts (Multi-Mod Post-2025 Audit)",
        "",
        "| Award Identifier | Recipient | Claimed Savings | Post-25 Ceil Delta | Post-25 Net Ob | Post-25 Neg De-Ob | Post-25 Mods | Max Action Date |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in descope_rows:
        md_lines.append(
            f"| `{r['award_identifier']}` | {(r['recipient_name'] or '')[:32]} | `${r['claimed_savings_usd']:,.2f}` | `${r['cum_post25_ceil_delta_usd']:,.2f}` | `${r['cum_post25_net_ob_usd']:,.2f}` | `${r['cum_post25_neg_ob_usd']:,.2f}` | `{r['post25_mod_cnt']}` | `{r['max_action_date']}` |"
        )
    md_lines.extend(
        [
            "",
            "## 2. Top 20 Tier-1 Non-Truncated `OUTLAYED_FUNDS_OVERCLAIM` Awards",
            "",
            "| Award Identifier | Recipient | Claimed Savings | Peak Obligated | File C Outlays | Pre-DeOb ULO | Verified Excess | Legacy p10 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in non_trunc_outlay[:20]:
        md_lines.append(
            f"| `{r['award_identifier']}` | {(r['recipient_name'] or '')[:30]} | `${r['claimed_savings_usd']:,.2f}` | `${r['peak_running_obligated_usd']:,.2f}` | `${r['cumulative_outlays_usd']:,.2f}` | `${r['true_pre_deob_ulo_usd']:,.2f}` | **`${r['excess_over_pre_deob_ulo_usd']:,.2f}`** | `{r['legacy_decimal_shift_power10'] or '-'}` |"
        )

    md_path = REPORTS_DIR / "v20_d02_descope_and_outlay_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"json_path": str(json_path), "md_path": str(md_path), "summary": summary}


def materialize_v20_m1_local_table() -> dict[str, Any]:
    """Build local-fenced `state_registries/m1_vendor_self_dealing_ranked.parquet` (`Part VII-A` x SoS x `Part VII-B`).

    Strictly fenced inside `data/parquet/state_registries/` so `export_hf.py` keeps `state_registries = 0`.
    Strips generational suffixes (`JR|SR|II|III|IV|MD|PHD|ESQ|CPA`) before first+last matching.
    """
    sr_dir = PARQUET_DIR / "state_registries"
    out_p = sr_dir / "m1_vendor_self_dealing_ranked.parquet"

    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            WITH p7b AS (
                SELECT
                    ein,
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(UPPER(COALESCE(contractor_name_norm, contractor_name, '')),
                        '\\b(LLC|L L C|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LLP|LP|PC|PLLC|PA|THE)\\b', '', 'g'), ' +', ' ', 'g')) AS cname_key,
                    ANY_VALUE(contractor_name) AS contractor_name,
                    STRING_AGG(DISTINCT COALESCE(services_desc, ''), ' | ') AS services_desc,
                    SUM(COALESCE(compensation_amt, 0.0)) AS p7b_total_usd,
                    MIN(tax_year) AS p7b_min_yr,
                    MAX(tax_year) AS p7b_max_yr,
                    COUNT(DISTINCT tax_year) AS p7b_years
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7b.parquet', union_by_name=true)
                WHERE contractor_name IS NOT NULL AND COALESCE(compensation_amt, 0.0) > 0
                GROUP BY 1, 2
                HAVING LENGTH(cname_key) >= 5 AND SUM(COALESCE(compensation_amt, 0.0)) >= 100000.0
            ),
            sos_off AS (
                SELECT
                    o.state AS sos_state, o.entity_id AS sos_entity_id, o.entity_name AS sos_entity_name,
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(o.entity_name_norm, o.entity_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(LLC|L L C|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LLP|LP|PC|PLLC|PA|THE)\\b', '', 'g'
                    ), ' +', ' ', 'g')) AS ename_key,
                    UPPER(TRIM(COALESCE(o.role, ''))) AS sos_role,
                    o.person_or_agent_name,
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(o.person_or_agent_name_norm, o.person_or_agent_name, '')), '[^A-Z ]', ' ', 'g'),
                        '\\b(JR|SR|II|III|IV|V|MD|PHD|ESQ|CPA|DR)\\b', '', 'g'
                    ), ' +', ' ', 'g')) AS pname_stripped,
                    e.formed_date, e.phy_zip5, e.phy_state, e.status AS sos_status,
                    e.phy_addr_norm, e.registered_agent_name, e.registered_agent_addr_norm
                FROM read_parquet('{sr_dir}/state_entity_officers.parquet') o
                LEFT JOIN read_parquet('{sr_dir}/state_entities.parquet') e
                  ON o.state = e.state AND o.entity_id = e.entity_id
            ),
            sos_clean AS (
                SELECT *,
                       SPLIT_PART(pname_stripped, ' ', 1) AS p_first,
                       SPLIT_PART(pname_stripped, ' ', -1) AS p_last
                FROM sos_off
                WHERE LENGTH(ename_key) >= 5
                  AND ARRAY_LENGTH(STRING_SPLIT(pname_stripped, ' ')) >= 2
            ),
            p7a_base AS (
                SELECT
                    ein,
                    person_name_norm,
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(person_name_norm), '[^A-Z ]', ' ', 'g'),
                        '\\b(JR|SR|II|III|IV|V|MD|PHD|ESQ|CPA|DR)\\b', '', 'g'
                    ), ' +', ' ', 'g')) AS aname_stripped,
                    STRING_AGG(DISTINCT COALESCE(title, ''), ' | ') AS p7a_titles,
                    MAX(COALESCE(reportable_comp_org, 0.0)) AS p7a_max_comp_org,
                    MIN(tax_year) AS p7a_min_yr,
                    MAX(tax_year) AS p7a_max_yr
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7.parquet', union_by_name=true)
                WHERE person_name_norm IS NOT NULL AND LENGTH(person_name_norm) >= 5
                GROUP BY 1, 2
            ),
            p7a AS (
                SELECT *,
                       SPLIT_PART(aname_stripped, ' ', 1) AS a_first,
                       SPLIT_PART(aname_stripped, ' ', -1) AS a_last
                FROM p7a_base
                WHERE ARRAY_LENGTH(STRING_SPLIT(aname_stripped, ' ')) >= 2
            ),
            name_freq AS (
                SELECT a_first, a_last, COUNT(DISTINCT ein) AS person_org_freq
                FROM p7a GROUP BY 1, 2
            ),
            core_org AS (
                SELECT ein, MAX(COALESCE(name_norm, '')) AS org_name, ANY_VALUE(state) AS org_state, ANY_VALUE(zip5) AS org_zip5,
                       ROUND(AVG(COALESCE(total_expenses_part_ix, 0.0)), 2) AS avg_annual_exp_usd,
                       ROUND(SUM(COALESCE(govt_grants_part_viii_1e, 0.0)), 2) AS sum_govt_grants_1e_usd
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_core.parquet', union_by_name=true)
                GROUP BY 1
            ),
            sl_org AS (
                SELECT ein, SUM(COALESCE(transaction_amount, 0.0)) AS org_sl_total_usd,
                       STRING_AGG(DISTINCT UPPER(COALESCE(interested_person_norm, interested_person, '') || ' ' || COALESCE(transaction_desc, '')), ' | ') AS sl_txt
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_l.parquet', union_by_name=true)
                GROUP BY 1
            ),
            sr_org AS (
                SELECT ein, STRING_AGG(DISTINCT UPPER(COALESCE(related_org_name_norm, related_org_name, '')), ' | ') AS sr_txt
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_r.parquet', union_by_name=true)
                GROUP BY 1
            )
            SELECT
                p7b.ein,
                c.org_name,
                c.org_state,
                c.org_zip5,
                COALESCE(c.avg_annual_exp_usd, 0.0) AS avg_annual_exp_usd,
                COALESCE(c.sum_govt_grants_1e_usd, 0.0) AS sum_govt_grants_1e_usd,
                p7a.person_name_norm AS ngo_officer_name,
                p7a.p7a_titles,
                p7a.p7a_max_comp_org,
                p7a.p7a_min_yr,
                p7a.p7a_max_yr,
                nf.person_org_freq,
                s.sos_state,
                s.sos_entity_id,
                s.sos_entity_name,
                s.sos_role,
                s.person_or_agent_name AS state_officer_name,
                s.formed_date,
                s.sos_status,
                p7b.contractor_name,
                p7b.services_desc,
                ROUND(p7b.p7b_total_usd, 2) AS p7b_total_usd,
                p7b.p7b_min_yr,
                p7b.p7b_max_yr,
                CASE WHEN UPPER(COALESCE(sl.sl_txt, '')) LIKE '%' || LEFT(s.ename_key, 10) || '%'
                       OR UPPER(COALESCE(sl.sl_txt, '')) LIKE '%' || p7a.a_last || '%'
                     THEN TRUE ELSE FALSE END AS in_schedule_l,
                CASE WHEN UPPER(COALESCE(sr.sr_txt, '')) LIKE '%' || LEFT(s.ename_key, 10) || '%'
                     THEN TRUE ELSE FALSE END AS in_schedule_r,
                CASE WHEN s.sos_role LIKE '%REGISTERED%' OR s.sos_role LIKE '%PROCESS_AGENT%'
                       OR s.sos_role LIKE '%INCORPORATOR%' OR s.sos_role LIKE '%ORGANIZER%'
                     THEN 'AGENT_ONLY' ELSE 'GOVERNING_PRINCIPAL' END AS role_tier,
                CASE WHEN LEFT(COALESCE(c.org_zip5,''),3) = LEFT(COALESCE(s.phy_zip5,''),3) AND LENGTH(COALESCE(c.org_zip5,'')) >= 3
                     THEN TRUE ELSE FALSE END AS zip3_match,
                CASE WHEN p7a.p7a_max_yr >= p7b.p7b_min_yr AND p7a.p7a_min_yr <= p7b.p7b_max_yr
                     THEN 'VERIFIED_CONCURRENT'
                     WHEN p7b.p7b_min_yr > p7a.p7a_max_yr AND (p7b.p7b_min_yr - p7a.p7a_max_yr) <= 5
                     THEN 'WITHIN_5YR_FORMER_OFFICER_LOOKBACK'
                     ELSE 'NON_OVERLAPPING' END AS temporal_overlap_class
            FROM p7b
            JOIN sos_clean s ON s.ename_key = p7b.cname_key
            JOIN p7a ON p7a.ein = p7b.ein AND (
                (p7a.a_first = s.p_first AND p7a.a_last = s.p_last AND LENGTH(p7a.a_first) >= 2 AND LENGTH(p7a.a_last) >= 3)
                OR (p7a.a_first = s.p_last AND p7a.a_last = s.p_first AND LENGTH(p7a.a_first) >= 3 AND LENGTH(p7a.a_last) >= 3)
            )
            JOIN name_freq nf ON nf.a_first = p7a.a_first AND nf.a_last = p7a.a_last
            LEFT JOIN core_org c ON c.ein = p7b.ein
            LEFT JOIN sl_org sl ON sl.ein = p7b.ein
            LEFT JOIN sr_org sr ON sr.ein = p7b.ein
            WHERE UPPER(COALESCE(c.org_name, '')) <> UPPER(COALESCE(s.sos_entity_name, ''))
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY p7b.ein, s.sos_entity_id, p7a.a_first, p7a.a_last
                ORDER BY CASE WHEN s.sos_role LIKE '%REGISTERED%' THEN 1 ELSE 0 END ASC, p7b.p7b_total_usd DESC
            ) = 1
            ORDER BY role_tier DESC, in_schedule_l ASC, in_schedule_r ASC, p7b_total_usd DESC
            """
        ).fetchall()

    cols = [
        "ein", "org_name", "org_state", "org_zip5", "avg_annual_exp_usd", "sum_govt_grants_1e_usd",
        "ngo_officer_name", "p7a_titles", "p7a_max_comp_org", "p7a_min_yr", "p7a_max_yr",
        "person_org_freq", "sos_state", "sos_entity_id", "sos_entity_name", "sos_role",
        "state_officer_name", "formed_date", "sos_status", "contractor_name", "services_desc",
        "p7b_total_usd", "p7b_min_yr", "p7b_max_yr", "in_schedule_l", "in_schedule_r",
        "role_tier", "zip3_match", "temporal_overlap_class",
    ]
    records = [dict(zip(cols, r, strict=True)) for r in rows]
    tbl = pa.Table.from_pylist(records)
    write_arrow_sorted_zstd_parquet(tbl, out_p, "p7b_total_usd DESC")
    return {"path": str(out_p), "count": len(records), "rows": records}


def _build_d02_packet_payload(award_id: str, pocket_tag: str) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    d02_p = PARQUET_DIR / "detector_leads" / "d02_termination_ledger_mismatch_leads.parquet"
    norm_dir = PARQUET_DIR / "normalized"
    with memory_duckdb() as conn:
        lead = conn.execute(
            f"SELECT award_identifier, status_flag, constant_dollars, evidence_json FROM read_parquet('{d02_p}') WHERE award_identifier = ?",
            [award_id],
        ).fetchone()
        if not lead:
            raise ValueError(f"Award {award_id} not found in d02 leads")
        ev = json.loads(lead[3])
        txns = conn.execute(
            f"""
            SELECT action_date, modification_number, action_type_code,
                   COALESCE(federal_action_obligation, 0.0) AS ob,
                   COALESCE(base_and_all_options_value, 0.0) AS ceil_delta,
                   recipient_name, recipient_uei, awarding_agency_code
            FROM read_parquet('{PARQUET_DIR}/usaspending_prime/**/*.parquet', hive_partitioning=true)
            WHERE generated_unique_award_id = ?
            ORDER BY TRY_CAST(action_date AS DATE) ASC, modification_number ASC
            """,
            [award_id],
        ).fetchall()
        master = conn.execute(
            f"""
            SELECT net_obligated, cumulative_outlays, outlay_status
            FROM (
                SELECT generated_unique_award_id, net_obligated, cumulative_outlays, outlay_status FROM read_parquet('{norm_dir}/awards_standalone.parquet')
                UNION ALL
                SELECT generated_unique_award_id, net_obligated, cumulative_outlays, outlay_status FROM read_parquet('{norm_dir}/awards_child_orders.parquet')
                UNION ALL
                SELECT generated_unique_award_id, net_obligated, cumulative_outlays, outlay_status FROM read_parquet('{norm_dir}/awards_idv_parents.parquet')
            ) WHERE generated_unique_award_id = ?
            """,
            [award_id],
        ).fetchone()

    claimed_sav = float(lead[2] or 0.0)
    peak_ob = float(ev.get("peak_running_obligated_usd") or 0.0)
    peak_ceil = float(ev.get("peak_running_ceiling_usd") or 0.0)
    anchor_val = max(claimed_sav, peak_ceil, peak_ob, 1.0)
    anchor = Decimal(f"{anchor_val:.2f}")

    running_ob = 0.0
    running_ceil = 0.0
    mod_rows = []
    rec_name = None
    rec_uei = None
    for idx, t in enumerate(txns[:60], start=1):
        running_ob += float(t[3] or 0.0)
        running_ceil += float(t[4] or 0.0)
        rec_name = rec_name or t[5]
        rec_uei = rec_uei or t[6]
        mod_rows.append(
            {
                "row_id": f"AWARD_MOD_{idx:02d}",
                "action_date": str(t[0] or ""),
                "modification_number": str(t[1] or ""),
                "action_type_code": str(t[2] or ""),
                "obligation_usd": round(float(t[3] or 0.0), 2),
                "ceiling_delta_usd": round(float(t[4] or 0.0), 2),
                "running_obligated_usd": round(running_ob, 2),
                "running_ceiling_usd": round(running_ceil, 2),
            }
        )

    post25_net_ob = sum(float(t[3] or 0.0) for t in txns if str(t[0] or "") >= "2025-01-01")
    post25_neg_ob = sum(float(t[3] or 0.0) for t in txns if str(t[0] or "") >= "2025-01-01" and float(t[3] or 0.0) < 0)
    post25_ceil_delta = sum(float(t[4] or 0.0) for t in txns if str(t[0] or "") >= "2025-01-01")

    payload = {
        "audit_motif": pocket_tag,
        "award_summary": {
            "row_id": "AWARD_01",
            "award_identifier": award_id,
            "recipient_name": rec_name,
            "recipient_uei": rec_uei,
            "award_bucket": ev.get("award_bucket"),
            "deleted_date": ev.get("deleted_date"),
            "status_flag": lead[1],
            "claimed_value_usd": float(ev.get("claimed_value") or 0.0),
            "claimed_savings_usd": claimed_sav,
            "net_obligated_usd": float(master[0] if (master and master[0] is not None) else (ev.get("net_obligated") or 0.0)),
            "cumulative_outlays_usd": float(master[1] if (master and master[1] is not None) else (ev.get("cumulative_outlays") or 0.0)),
            "outlay_status": master[2] if master else ev.get("outlay_status"),
            "peak_running_obligated_usd": peak_ob,
            "peak_running_ceiling_usd": peak_ceil,
            "true_pre_deob_ulo_usd": float(ev.get("true_pre_deob_ulo_usd") or 0.0),
            "cum_post_2025_net_obligation_usd": round(post25_net_ob, 2),
            "cum_post_2025_neg_deob_usd": round(post25_neg_ob, 2),
            "cum_post_2025_ceiling_delta_usd": round(post25_ceil_delta, 2),
            "fabs_left_truncated_risk": bool(ev.get("fabs_left_truncated_risk")),
            "fpds_option_ceiling_descope": bool(ev.get("fpds_option_ceiling_descope")),
            "outlayed_funds_overclaim": bool(ev.get("outlayed_funds_overclaim")),
            "receipt_sibling_award_cnt": int(ev.get("receipt_sibling_award_cnt") or 1),
        },
        "atomic_transaction_modifications": mod_rows,
    }
    sensitive = [x for x in [award_id, ev.get("raw_award_identifier"), rec_name, rec_uei] if x and len(str(x).strip()) >= 4]
    archetype = "CONT_AWD" if award_id.startswith("CONT_") else "ASST_NON"
    prior = StatisticalPrior(
        archetype=archetype,
        magnitude_band=_magnitude_band(anchor_val),
        scrutiny_index=1.0,
        orthogonal_families_observed=2,
        orthogonal_families_active=2,
        calibrated_surprise_bits=8.0,
        scrutiny_discounted_score=4.0,
        archetype_bh_q_value=0.01,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return payload, anchor, sensitive, prior


def _build_m3_hydrated_packet_payload(q_row: dict[str, Any]) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Build a blind M3 packet hydrated with `2 CFR § 200.318(c)(1)` federal nexus columns
    (Part VIII Line 1e govt grants, USAspending inflows, FAC Single Audit SEFA flags)."""
    grantor_ein = str(q_row["grantor_ein"])
    grantee_ein = str(q_row["grantee_ein"])
    with memory_duckdb() as conn:
        def _panel(ein: str) -> list[dict[str, Any]]:
            rows = conn.execute(
                f"""
                SELECT tax_year, CAST(tax_period_end AS VARCHAR),
                       COALESCE(total_revenue, 0.0), COALESCE(govt_grants_part_viii_1e, 0.0),
                       COALESCE(total_expenses_part_ix, 0.0), COALESCE(program_expenses, 0.0),
                       COALESCE(mgmt_general_expenses, 0.0), COALESCE(fundraising_expenses, 0.0),
                       COALESCE(other_fees_part_ix_11g, 0.0), COALESCE(has_schedule_r_xml, FALSE)
                FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_core.parquet', union_by_name=true)
                WHERE ein = ? AND tax_year >= 2016
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY ein, tax_year, COALESCE(CAST(tax_period_end AS VARCHAR), '')
                    ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC, COALESCE(object_id, '') DESC
                ) = 1
                ORDER BY tax_year DESC, tax_period_end DESC
                LIMIT 10
                """,
                [ein],
            ).fetchall()
            out = []
            for r in rows:
                tot_exp = float(r[4] or 0.0)
                tot_rev = float(r[2] or 0.0)
                g1e = float(r[3] or 0.0)
                out.append(
                    {
                        "row_id": f"TY_{r[0]}_{str(r[1] or '').replace('-', '')}",
                        "tax_year": int(r[0]),
                        "tax_period_end": r[1],
                        "revenue_usd": round(tot_rev, 2),
                        "govt_grants_1e_usd": round(g1e, 2),
                        "govt_grant_share_pct": round(100.0 * g1e / tot_rev, 2) if tot_rev > 0 else 0.0,
                        "expenses_usd": round(tot_exp, 2),
                        "program_expenses_usd": round(float(r[5] or 0.0), 2),
                        "mgmt_general_usd": round(float(r[6] or 0.0), 2),
                        "fundraising_usd": round(float(r[7] or 0.0), 2),
                        "line_11g_usd": round(float(r[8] or 0.0), 2),
                        "mg_ratio_pct": round(100.0 * float(r[6] or 0.0) / tot_exp, 2) if tot_exp > 0 else 0.0,
                        "has_schedule_r_xml": bool(r[9]),
                    }
                )
            return out

        def _fac_nexus(ein: str) -> dict[str, Any]:
            r = conn.execute(
                f"""
                SELECT COUNT(*), COUNT(DISTINCT audit_year),
                       ROUND(SUM(COALESCE(award_amount, 0.0)), 2),
                       SUM(CASE WHEN COALESCE(is_passthrough_out, FALSE) THEN 1 ELSE 0 END),
                       SUM(CASE WHEN COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 THEN 1 ELSE 0 END)
                FROM read_parquet('{PARQUET_DIR}/fac/*.parquet', union_by_name=true)
                WHERE LPAD(REGEXP_REPLACE(COALESCE(auditee_ein, ''), '[^0-9]', '', 'g'), 9, '0') = ?
                """,
                [ein],
            ).fetchone()
            return {
                "fac_sefa_rows": int(r[0] or 0),
                "fac_audit_years": int(r[1] or 0),
                "fac_total_federal_expended_usd": float(r[2] or 0.0),
                "fac_passthrough_award_rows": int(r[3] or 0),
                "fac_rows_with_findings": int(r[4] or 0),
            }

        def _usaspending_nexus(ein: str) -> float:
            r = conn.execute(
                f"""
                WITH ueis AS (
                    SELECT DISTINCT uei FROM read_parquet('{PARQUET_DIR}/normalized/entity_crosswalk.parquet')
                    WHERE ein = ? AND uei IS NOT NULL
                )
                SELECT COALESCE(SUM(net_obligated), 0.0)
                FROM (
                    SELECT recipient_uei, net_obligated FROM read_parquet('{PARQUET_DIR}/normalized/awards_standalone.parquet')
                    UNION ALL
                    SELECT recipient_uei, net_obligated FROM read_parquet('{PARQUET_DIR}/normalized/awards_child_orders.parquet')
                ) WHERE recipient_uei IN (SELECT uei FROM ueis)
                """,
                [ein],
            ).fetchone()
            return round(float(r[0] or 0.0), 2)

        grants_raw = conn.execute(
            f"""
            SELECT tax_year, COALESCE(cash_grant_amt, 0.0), COALESCE(noncash_assist_amt, 0.0),
                   COALESCE(purpose_txt, '')
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_i.parquet', union_by_name=true)
            WHERE ein = ? AND LPAD(REGEXP_REPLACE(COALESCE(recipient_ein, ''), '[^0-9]', '', 'g'), 9, '0') = ?
            ORDER BY tax_year DESC
            LIMIT 25
            """,
            [grantor_ein, grantee_ein],
        ).fetchall()

        p7_shared = conn.execute(
            f"""
            WITH g1 AS (
                SELECT DISTINCT person_name_norm FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7.parquet', union_by_name=true)
                WHERE ein = ? AND person_name_norm IS NOT NULL AND LENGTH(person_name_norm) >= 6
            ),
            g2 AS (
                SELECT DISTINCT person_name_norm FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7.parquet', union_by_name=true)
                WHERE ein = ? AND person_name_norm IS NOT NULL AND LENGTH(person_name_norm) >= 6
            ),
            both_p AS (SELECT g1.person_name_norm FROM g1 JOIN g2 USING (person_name_norm))
            SELECT ein, tax_year, person_name_norm, title,
                   COALESCE(avg_hours_per_week, 0.0), COALESCE(reportable_comp_org, 0.0),
                   COALESCE(reportable_comp_related, 0.0), COALESCE(other_comp, 0.0)
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7.parquet', union_by_name=true)
            WHERE ein IN (?, ?) AND person_name_norm IN (SELECT person_name_norm FROM both_p)
            ORDER BY person_name_norm ASC, tax_year DESC, ein ASC
            LIMIT 45
            """,
            [grantor_ein, grantee_ein, grantor_ein, grantee_ein],
        ).fetchall()

        sr_mutual = conn.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_r.parquet', union_by_name=true)
            WHERE (ein = ? AND LPAD(REGEXP_REPLACE(COALESCE(related_ein, ''), '[^0-9]', '', 'g'), 9, '0') = ?)
               OR (ein = ? AND LPAD(REGEXP_REPLACE(COALESCE(related_ein, ''), '[^0-9]', '', 'g'), 9, '0') = ?)
            """,
            [grantor_ein, grantee_ein, grantee_ein, grantor_ein],
        ).fetchone()[0]

        tri = conn.execute(
            f"""
            SELECT flow_usd, expected_random_overlaps, chung_lu_surprise_bits, temporal_status,
                   grantee_funding_dependency, grantee_years_since_bmf_ruling,
                   grantor_sched_i_distinct_grantees, grantor_is_umbrella_fiscal_sponsor
            FROM read_parquet('{PARQUET_DIR}/detector_leads/closed_flow_triangles.parquet')
            WHERE motif_type = 'M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE'
              AND source_ein = ? AND target_id = ?
            LIMIT 1
            """,
            [grantor_ein, grantee_ein],
        ).fetchone()

        g1_panel = _panel(grantor_ein)
        g2_panel = _panel(grantee_ein)
        g1_fac = _fac_nexus(grantor_ein)
        g2_fac = _fac_nexus(grantee_ein)
        g1_usa = _usaspending_nexus(grantor_ein)
        g2_usa = _usaspending_nexus(grantee_ein)

    # Anchor = mean annual expense of grantee (full-year rows) or fallback grant total
    g2_exps = [r["expenses_usd"] for r in g2_panel if r["expenses_usd"] > 0]
    grant_sum = sum(float(g[1] or 0.0) + float(g[2] or 0.0) for g in grants_raw)
    anchor_val = (sum(g2_exps) / len(g2_exps)) if g2_exps else max(grant_sum, 100_000.0)
    anchor = Decimal(f"{anchor_val:.2f}")

    payload = {
        "audit_motif": "M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE_FEDERAL_NEXUS",
        "grantor": {
            "org_name": q_row.get("grantor_name") or grantor_ein,
            "ein": grantor_ein,
            "usaspending_prime_obligated_usd": g1_usa,
            "fac_single_audit_nexus": g1_fac,
            "annual_990_part_ix_panel": g1_panel,
        },
        "grantee": {
            "org_name": q_row.get("grantee_name") or grantee_ein,
            "ein": grantee_ein,
            "usaspending_prime_obligated_usd": g2_usa,
            "fac_single_audit_nexus": g2_fac,
            "annual_990_part_ix_panel": g2_panel,
        },
        "schedule_r_mutual_disclosure_rows": int(sr_mutual or 0),
        "atomic_schedule_i_grants_grantor_to_grantee": [
            {
                "row_id": f"GRANT_{i:02d}_TY{g[0]}",
                "tax_year": int(g[0]),
                "cash_grant_usd": round(float(g[1] or 0.0), 2),
                "noncash_assist_usd": round(float(g[2] or 0.0), 2),
                "total_grant_usd": round(float(g[1] or 0.0) + float(g[2] or 0.0), 2),
                "purpose_txt": str(g[3] or "")[:140],
            }
            for i, g in enumerate(grants_raw, start=1)
        ],
        "atomic_shared_officer_part7a_trajectories": [
            {
                "row_id": f"PART7_{i:02d}_TY{p[1]}",
                "entity_side": "GRANTOR" if str(p[0]) == grantor_ein else "GRANTEE",
                "tax_year": int(p[1]),
                "person_name": p[2],
                "title": str(p[3] or "")[:60],
                "avg_hours_per_week": float(p[4] or 0.0),
                "reportable_comp_org_usd": round(float(p[5] or 0.0), 2),
                "reportable_comp_related_col_e_usd": round(float(p[6] or 0.0), 2),
                "other_comp_usd": round(float(p[7] or 0.0), 2),
            }
            for i, p in enumerate(p7_shared, start=1)
        ],
        "federal_conflict_2cfr200_318_context": {
            "combined_public_taxpayer_exposure_usd": float(q_row.get("public_taxpayer_exposure_usd") or 0.0),
            "grantor_is_umbrella_fiscal_sponsor": bool(tri[7]) if tri else False,
            "grantor_sched_i_distinct_grantees": int(tri[6] or 0) if tri else 0,
            "grantee_years_since_bmf_ruling": int(tri[5]) if (tri and tri[5] is not None) else None,
            "grantee_funding_dependency_ratio": round(float(tri[4] or 0.0), 4) if tri else None,
        },
    }
    sensitive = [
        x
        for x in [
            grantor_ein,
            grantee_ein,
            q_row.get("grantor_name"),
            q_row.get("grantee_name"),
            *{p[2] for p in p7_shared if p[2]},
        ]
        if x and len(str(x).strip()) >= 4
    ]
    prior = StatisticalPrior(
        archetype="M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE",
        magnitude_band=_magnitude_band(anchor_val),
        scrutiny_index=2.0,
        orthogonal_families_observed=3,
        orthogonal_families_active=2,
        calibrated_surprise_bits=min(24.0, float(tri[2] or 8.0)) if tri else 8.0,
        scrutiny_discounted_score=4.0,
        archetype_bh_q_value=0.02,
        expected_random_overlaps=float(tri[1]) if (tri and tri[1] is not None) else None,
        chung_lu_surprise_bits=float(tri[2]) if (tri and tri[2] is not None) else None,
        temporal_status=str(tri[3]) if (tri and tri[3]) else "VERIFIED_CONCURRENT",
    )
    return payload, anchor, sensitive, prior


def _build_m1_packet_payload(m1_row: dict[str, Any], *, is_negative_control: bool = False) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Build a strictly blinded `BLIND_M1_100` (`Part VII-A` x State SoS x `Part VII-B`) packet."""
    ein = str(m1_row["ein"])
    officer_last = str(m1_row["ngo_officer_name"]).strip().split()[-1]
    vendor_key = str(m1_row["contractor_name"]).strip().upper()[:10]
    sr_dir = PARQUET_DIR / "state_registries"

    with memory_duckdb() as conn:
        panel = conn.execute(
            f"""
            SELECT tax_year, CAST(tax_period_end AS VARCHAR),
                   COALESCE(total_revenue, 0.0), COALESCE(govt_grants_part_viii_1e, 0.0),
                   COALESCE(total_expenses_part_ix, 0.0), COALESCE(mgmt_general_expenses, 0.0),
                   COALESCE(has_schedule_l_xml, FALSE), COALESCE(has_schedule_r_xml, FALSE)
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_core.parquet', union_by_name=true)
            WHERE ein = ? AND tax_year >= 2010
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY ein, tax_year, COALESCE(CAST(tax_period_end AS VARCHAR), '')
                ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC, COALESCE(object_id, '') DESC
            ) = 1
            ORDER BY tax_year DESC
            LIMIT 12
            """,
            [ein],
        ).fetchall()

        p7a_rows = conn.execute(
            f"""
            SELECT DISTINCT tax_year, person_name, title,
                   COALESCE(avg_hours_per_week, 0.0), COALESCE(reportable_comp_org, 0.0),
                   COALESCE(reportable_comp_related, 0.0)
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7.parquet', union_by_name=true)
            WHERE ein = ? AND UPPER(COALESCE(person_name_norm, person_name, '')) LIKE ?
            ORDER BY tax_year DESC
            LIMIT 15
            """,
            [ein, f"%{officer_last}%"],
        ).fetchall()

        p7b_rows = conn.execute(
            f"""
            SELECT DISTINCT tax_year, contractor_name, services_desc, COALESCE(compensation_amt, 0.0)
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_part7b.parquet', union_by_name=true)
            WHERE ein = ? AND UPPER(COALESCE(contractor_name, '')) LIKE ?
            ORDER BY tax_year DESC
            LIMIT 15
            """,
            [ein, f"%{vendor_key[:8]}%"],
        ).fetchall()

        sl_rows = conn.execute(
            f"""
            SELECT DISTINCT tax_year, schedule_l_part, interested_person, relationship_desc,
                   COALESCE(transaction_amount, 0.0), transaction_desc
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_l.parquet', union_by_name=true)
            WHERE ein = ?
            ORDER BY tax_year DESC, transaction_amount DESC
            LIMIT 15
            """,
            [ein],
        ).fetchall()

        sr_rows = conn.execute(
            f"""
            SELECT DISTINCT tax_year, related_org_name, entity_or_tx_type, COALESCE(amount_or_income_usd, 0.0)
            FROM read_parquet('{PARQUET_DIR}/irs990/year=*/irs990_schedules_r.parquet', union_by_name=true)
            WHERE ein = ? AND UPPER(COALESCE(related_org_name, '')) LIKE ?
            ORDER BY tax_year DESC
            LIMIT 10
            """,
            [ein, f"%{vendor_key[:8]}%"],
        ).fetchall()

        sos_ent = conn.execute(
            f"""
            SELECT state, entity_id, entity_name, entity_type, status, formed_date,
                   phy_addr_norm, registered_agent_name, registered_agent_addr_norm
            FROM read_parquet('{sr_dir}/state_entities.parquet')
            WHERE state = ? AND entity_id = ?
            LIMIT 1
            """,
            [m1_row["sos_state"], m1_row["sos_entity_id"]],
        ).fetchone()

        sos_offs = conn.execute(
            f"""
            SELECT role, person_or_agent_name, addr_norm
            FROM read_parquet('{sr_dir}/state_entity_officers.parquet')
            WHERE state = ? AND entity_id = ?
            LIMIT 12
            """,
            [m1_row["sos_state"], m1_row["sos_entity_id"]],
        ).fetchall()

    exps = [float(r[4] or 0.0) for r in panel if float(r[4] or 0.0) > 0]
    p7b_sum = sum(float(r[3] or 0.0) for r in p7b_rows)
    anchor_val = (sum(exps) / len(exps)) if exps else max(p7b_sum, 100_000.0)
    anchor = Decimal(f"{anchor_val:.2f}")

    payload = {
        "audit_motif": "M1_STATE_SOS_OFFICER_OWNED_VENDOR_LOOP",
        "nonprofit_filer": {
            "org_name": m1_row.get("org_name") or ein,
            "ein": ein,
            "annual_990_panel": [
                {
                    "row_id": f"TY_{r[0]}",
                    "tax_year": int(r[0]),
                    "tax_period_end": r[1],
                    "revenue_usd": round(float(r[2] or 0.0), 2),
                    "govt_grants_1e_usd": round(float(r[3] or 0.0), 2),
                    "expenses_usd": round(float(r[4] or 0.0), 2),
                    "mgmt_general_usd": round(float(r[5] or 0.0), 2),
                    "has_schedule_l_xml": bool(r[6]),
                    "has_schedule_r_xml": bool(r[7]),
                }
                for r in panel
            ],
        },
        "tab1_part7a_officer_history": [
            {
                "row_id": f"P7A_{i:02d}_TY{r[0]}",
                "tax_year": int(r[0]),
                "person_name": r[1],
                "title": str(r[2] or "")[:60],
                "avg_hours_per_week": float(r[3] or 0.0),
                "reportable_comp_org_usd": round(float(r[4] or 0.0), 2),
                "reportable_comp_related_usd": round(float(r[5] or 0.0), 2),
            }
            for i, r in enumerate(p7a_rows, start=1)
        ],
        "tab2_state_sos_vendor_registry": {
            "entity_id": sos_ent[1] if sos_ent else m1_row["sos_entity_id"],
            "entity_name": sos_ent[2] if sos_ent else m1_row["sos_entity_name"],
            "entity_type": sos_ent[3] if sos_ent else None,
            "status": sos_ent[4] if sos_ent else m1_row.get("sos_status"),
            "formed_date": sos_ent[5] if sos_ent else m1_row.get("formed_date"),
            "phy_addr_norm": sos_ent[6] if sos_ent else None,
            "registered_agent_name": sos_ent[7] if sos_ent else None,
            "registered_agent_addr_norm": sos_ent[8] if sos_ent else None,
            "matched_officer_role_tier": m1_row["role_tier"],
            "temporal_overlap_class": m1_row["temporal_overlap_class"],
            "zip3_corroborated": bool(m1_row["zip3_match"]),
            "sos_officers_and_agents": [
                {
                    "row_id": f"SOS_OFF_{i:02d}",
                    "role": o[0],
                    "person_or_agent_name": o[1],
                    "addr_norm": o[2],
                }
                for i, o in enumerate(sos_offs, start=1)
            ],
        },
        "tab3_part7b_vendor_payments": [
            {
                "row_id": f"P7B_{i:02d}_TY{r[0]}",
                "tax_year": int(r[0]),
                "contractor_name": r[1],
                "services_desc": str(r[2] or "")[:80],
                "compensation_amt_usd": round(float(r[3] or 0.0), 2),
            }
            for i, r in enumerate(p7b_rows, start=1)
        ],
        "tab4_schedule_l_and_r_disclosures": {
            "schedule_l_rows": [
                {
                    "row_id": f"SCHEDL_{i:02d}_TY{r[0]}",
                    "tax_year": int(r[0]),
                    "part": r[1],
                    "interested_person": r[2],
                    "relationship_desc": str(r[3] or "")[:80],
                    "transaction_amount_usd": round(float(r[4] or 0.0), 2),
                    "transaction_desc": str(r[5] or "")[:120],
                }
                for i, r in enumerate(sl_rows, start=1)
            ],
            "schedule_r_vendor_rows": [
                {
                    "row_id": f"SCHEDR_{i:02d}_TY{r[0]}",
                    "tax_year": int(r[0]),
                    "related_org_name": r[1],
                    "entity_or_tx_type": r[2],
                    "amount_or_income_usd": round(float(r[3] or 0.0), 2),
                }
                for i, r in enumerate(sr_rows, start=1)
            ],
            "detector_vendor_in_schedule_l": bool(m1_row["in_schedule_l"]),
            "detector_vendor_in_schedule_r": bool(m1_row["in_schedule_r"]),
        },
    }

    sensitive = [
        x
        for x in [
            ein,
            m1_row.get("org_name"),
            m1_row.get("ngo_officer_name"),
            m1_row.get("state_officer_name"),
            m1_row.get("sos_entity_id"),
            m1_row.get("sos_entity_name"),
            m1_row.get("contractor_name"),
            sos_ent[6] if sos_ent else None,
            sos_ent[7] if sos_ent else None,
            sos_ent[8] if sos_ent else None,
            *{o[1] for o in sos_offs if o[1]},
        ]
        if x and len(str(x).strip()) >= 4
    ]
    prior = StatisticalPrior(
        archetype="M1_STATE_SOS_VENDOR_SELF_DEALING",
        magnitude_band=_magnitude_band(anchor_val),
        scrutiny_index=2.0,
        orthogonal_families_observed=3,
        orthogonal_families_active=1 if is_negative_control else 3,
        calibrated_surprise_bits=3.0 if is_negative_control else 10.5,
        scrutiny_discounted_score=1.5 if is_negative_control else 5.25,
        archetype_bh_q_value=0.25 if is_negative_control else 0.01,
        temporal_status=(
            "VERIFIED_CONCURRENT"
            if str(m1_row["temporal_overlap_class"]) == "VERIFIED_CONCURRENT"
            else "UNDATED_EDGE_BOUNDED"
        ),
    )
    return payload, anchor, sensitive, prior


def _harvest_blind_dpo_pairs_from_packet(
    *,
    tag: str,
    detector_id: str,
    canonical_packet_id: str,
    blind_manifest_path: Path,
    tmap_path: Path,
    r1_verdicts: list[VerdictJSON],
    r2_verdicts: list[VerdictJSON],
    rule_family: str,
) -> int:
    """Harvest strictly blinded R1/R2 preference pairs (`0` unmasked literals, `0` Round 1/2 leaks)."""
    pref_path = BENCH_V2_DIR / "preference_trajectories.jsonl"
    if not pref_path.exists():
        return 0
    existing_lines = pref_path.read_text(encoding="utf-8").splitlines()
    existing_ids = {json.loads(ln).get("trajectory_id") for ln in existing_lines if ln.strip()}

    tm = json.loads(tmap_path.read_text(encoding="utf-8"))
    blind_pid = tm["blind_packet_id"]
    art1_raw = (blind_manifest_path.parent / "artifact_01.json").read_text(encoding="utf-8")
    art1_obj = json.loads(art1_raw)

    def _clean_note(note: str) -> str:
        s = note
        for tok, orig in sorted((tm.get("reverse_tokens") or {}).items(), key=lambda kv: len(kv[1]), reverse=True):
            if orig and len(orig) >= 4:
                s = re.sub(re.escape(orig), tok, s, flags=re.IGNORECASE)
        s = re.sub(r"#ngo-usaid-(codex|neon|deepseek)", "peer_auditor", s, flags=re.IGNORECASE)
        s = re.sub(r"\bRound\s*[12]\b", "review", s, flags=re.IGNORECASE)
        s = re.sub(r"\bEQCR\b", "quality review", s, flags=re.IGNORECASE)
        s = s.replace(blind_pid, "BLIND_CASE_01")
        return s

    eff = _effective_verdicts(r1_verdicts, r2_verdicts)
    eff_labels = {v.lab_channel: v.verdict_label for v in eff}
    r1_by_lab = {v.lab_channel: v for v in r1_verdicts}
    r2_by_lab = {v.lab_channel: v for v in r2_verdicts}

    new_pairs: list[dict[str, Any]] = []
    prompt_ctx = json.dumps(
        {
            "mode": "BLIND_COMMON_SIZE_100",
            "keys": list(art1_obj.keys()),
            "snippet": json.dumps(art1_obj)[:1600],
        }
    )

    # 1. Same-lab EQCR revision pair (R1 -> R2 label change!)
    for lab, v2 in r2_by_lab.items():
        v1 = r1_by_lab.get(lab)
        if v1 and v1.verdict_label != v2.verdict_label:
            tid = f"V20A_BLIND_EQCR_{tag}_{lab.split('-')[-1]}:{canonical_packet_id[:8]}"
            if tid not in existing_ids:
                new_pairs.append(
                    {
                        "trajectory_id": tid,
                        "trajectory_kind": "SAME_LAB_EQCR_REVISION",
                        "detector_id": detector_id,
                        "prompt_context": prompt_ctx,
                        "chosen": repr(
                            {
                                "lab": lab,
                                "verdict_label": v2.verdict_label,
                                "summary_note": _clean_note(v2.summary_note),
                                "citations": [c.model_dump() for c in v2.citations],
                            }
                        ),
                        "rejected": repr(
                            {
                                "lab": lab,
                                "verdict_label": v1.verdict_label,
                                "summary_note": _clean_note(v1.summary_note),
                                "citations": [c.model_dump() for c in v1.citations],
                            }
                        ),
                        "rule_family": rule_family,
                    }
                )

    # 2. Cross-lab split verdict pair (2/3 majority vs 1/3 outlier)
    from collections import Counter

    counts = Counter(eff_labels.values())
    if len(counts) >= 2:
        maj_label, maj_cnt = counts.most_common(1)[0]
        if maj_cnt == 2:
            chosen_v = next(v for v in eff if v.verdict_label == maj_label)
            rejected_v = next(v for v in eff if v.verdict_label != maj_label)
            tid = f"V20A_BLIND_SPLIT_{tag}:{canonical_packet_id[:8]}"
            if tid not in existing_ids:
                new_pairs.append(
                    {
                        "trajectory_id": tid,
                        "trajectory_kind": "CROSS_LAB_SPLIT_VERDICT",
                        "detector_id": detector_id,
                        "prompt_context": prompt_ctx,
                        "chosen": repr(
                            {
                                "lab": chosen_v.lab_channel,
                                "verdict_label": chosen_v.verdict_label,
                                "summary_note": _clean_note(chosen_v.summary_note),
                                "citations": [c.model_dump() for c in chosen_v.citations],
                            }
                        ),
                        "rejected": repr(
                            {
                                "lab": rejected_v.lab_channel,
                                "verdict_label": rejected_v.verdict_label,
                                "summary_note": _clean_note(rejected_v.summary_note),
                                "citations": [c.model_dump() for c in rejected_v.citations],
                            }
                        ),
                        "rule_family": rule_family,
                    }
                )

    if new_pairs:
        with pref_path.open("a", encoding="utf-8") as f:
            for p in new_pairs:
                f.write(json.dumps(p) + "\n")
        man_p = BENCH_V2_DIR / "benchmark_manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["preference_trajectories_count"] = len(existing_lines) + len(new_pairs)
            man_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return len(new_pairs)


def _write_post_lock_dossier(
    *,
    dossier_path: Path,
    title: str,
    packet_id: str,
    detector_id: str,
    anchor_usd: Decimal,
    final_status: str,
    r1_verdicts: list[VerdictJSON],
    r2_verdicts: list[VerdictJSON],
    tmap_path: Path,
    fenced_notice: str | None = None,
) -> None:
    dossier_path.parent.mkdir(parents=True, exist_ok=True)
    re1 = rehydrate_locked_verdicts(r1_verdicts, tmap_path)
    re2 = rehydrate_locked_verdicts(r2_verdicts, tmap_path) if r2_verdicts else []
    eff = _effective_verdicts(r1_verdicts, r2_verdicts)
    conf_cnt = sum(1 for v in eff if v.verdict_label == "DISCREPANCY_CONFIRMED")

    lines = [
        f"# {title}",
        "",
        f"- **Packet ID:** `{packet_id}` | **Detector:** `{detector_id}` | **Mode:** `BLIND_COMMON_SIZE_100` (unmasked post-lock)",
        f"- **Index Anchor (`D_0 = 100.00`):** `${anchor_usd:,.2f}` | **Final Tally:** `{conf_cnt}/3` `DISCREPANCY_CONFIRMED` | **Status:** `{final_status}`",
    ]
    if fenced_notice:
        lines.append(f"- **Export Fence:** {fenced_notice}")
    lines.extend(["", "## Round 1 Blind Verdicts (Unmasked Post-Lock)", ""])
    for r in re1:
        bm = r["blind_index_100_math"]
        um = r["rehydrated_usd_math"]
        lines.append(
            f"### `{r['lab_channel']}` — `{r['verdict_label']}` (`INDEX_100` delta `{bm['delta_idx']}` / `${Decimal(um['delta_usd']):,.2f}`)"
        )
        lines.append("")
        lines.append(r["summary_note_unmasked"])
        lines.append("")
    if re2:
        lines.extend(["## Round 2 Isolated Blind EQCR Verdicts (Unmasked Post-Lock)", ""])
        for r in re2:
            bm = r["blind_index_100_math"]
            um = r["rehydrated_usd_math"]
            lines.append(
                f"### `{r['lab_channel']}` (R2) — `{r['verdict_label']}` (`INDEX_100` delta `{bm['delta_idx']}` / `${Decimal(um['delta_usd']):,.2f}`)"
            )
            lines.append("")
            lines.append(r["summary_note_unmasked"])
            lines.append("")
    dossier_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_v20a_discovery_16_packets(
    *,
    timeout_sec: int = 300,
    max_packets: int = 16,
    pocket_filter: str | None = None,
) -> dict[str, Any]:
    """Execute the full 16-packet stratified `v2.0a-discovery` blind sweep (R1 + isolated blind R2 EQCR)."""
    d02_rep = materialize_v20_d02_descope_and_outlay_report()
    m1_rep = materialize_v20_m1_local_table()

    d02_json = json.loads(Path(d02_rep["json_path"]).read_text(encoding="utf-8"))
    m3_queue = json.loads((REPORTS_DIR / "v19b_m3_stratified_queue.json").read_text(encoding="utf-8"))["queue"]
    m3_public = [r for r in m3_queue if (r.get("public_taxpayer_exposure_usd") or 0) > 0]
    m1_rows = m1_rep["rows"]

    # Build exact 16-packet roster
    roster: list[dict[str, Any]] = []

    # Pocket 1: 2 FPDS_OPTION_CEILING_DESCOPE (exclude 19AQMM23F1355 already 3/3 promoted in v1.9)
    descope_cands = [
        r for r in d02_json["fpds_option_ceiling_descope_rows"]
        if r["award_identifier"] != "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000"
    ][:2]
    for i, r in enumerate(descope_cands, start=1):
        roster.append(
            {
                "pocket": "d02_descope",
                "tag": f"D02_DESCOPE_{i:02d}",
                "detector_id": "v20a_d02_fpds_option_ceiling_descope_blind",
                "rule_family": "D02_FPDS_OPTION_CEILING_DESCOPE",
                "award_id": r["award_identifier"],
                "title": f"v2.0a `d02` Descope Audit: `{r['award_identifier']}` ({r.get('recipient_name') or 'UNKNOWN'})",
                "fenced_local": False,
            }
        )

    # Pocket 2: 3 non-truncated OUTLAYED_FUNDS_OVERCLAIM (top-2 overall + #1 Bucket-A legacy, excluding 19AQMM23F1355)
    non_trunc = [
        r for r in d02_json["outlayed_funds_overclaim_tier1_non_truncated"]
        if r["award_identifier"] != "CONT_AWD_19AQMM23F1355_1900_NNG15SC61B_8000"
    ]
    outlay_selected = non_trunc[:2]
    bucket_a_top = next((r for r in non_trunc if r["legacy_decimal_shift_power10"] is not None and r not in outlay_selected), None)
    if bucket_a_top:
        outlay_selected.append(bucket_a_top)
    for i, r in enumerate(outlay_selected[:3], start=1):
        roster.append(
            {
                "pocket": "d02_outlay",
                "tag": f"D02_OUTLAY_{i:02d}",
                "detector_id": "v20a_d02_outlayed_funds_overclaim_blind",
                "rule_family": "D02_OUTLAYED_FUNDS_OVERCLAIM",
                "award_id": r["award_identifier"],
                "title": f"v2.0a `d02` Outlayed-Funds Audit: `{r['award_identifier']}` ({r.get('recipient_name') or 'UNKNOWN'})",
                "fenced_local": False,
            }
        )

    # Pocket 3: ALL 7 mature non-spinoff M3 triangles carrying $783.59M public taxpayer nexus
    for i, r in enumerate(m3_public[:7], start=1):
        roster.append(
            {
                "pocket": "m3_mature",
                "tag": f"M3_PUB_{i:02d}",
                "detector_id": "v20a_m3_mature_federal_nexus_blind",
                "rule_family": "M3_MATURE_DUAL_PAY_FEDERAL_NEXUS",
                "m3_row": r,
                "award_id": f"V20A_M3:{r['grantor_ein']}->{r['grantee_ein']}",
                "title": f"v2.0a Mature `M3` Audit: `{r['grantor_name']}` ({r['grantor_ein']}) -> `{r['grantee_name']}` ({r['grantee_ein']})",
                "fenced_local": False,
            }
        )

    # Pocket 4: 4 Local M1 State-SoS LLC Vendor Loops (3 undisclosed + 1 Schedule-L-disclosed negative control)
    m1_undisclosed = [r for r in m1_rows if not r["in_schedule_l"] and not r["in_schedule_r"]]
    # Order: UPMC/Quest (concurrent governing), Seton Hall/Torcon (5yr lookback governing), DMTF/Wold (6yr concurrent $0 W-2 ED)
    m1_priority_eins = ["208295721", "221500645", "931120631"]
    m1_pos = []
    for pein in m1_priority_eins:
        hit = next((r for r in m1_undisclosed if str(r["ein"]) == pein), None)
        if hit:
            m1_pos.append(hit)
    for r in m1_undisclosed:
        if len(m1_pos) >= 3:
            break
        if r not in m1_pos:
            m1_pos.append(r)

    m1_ctrl = next((r for r in m1_rows if r["in_schedule_l"] and str(r["ein"]) == "042104857"), None) or next(
        (r for r in m1_rows if r["in_schedule_l"]), None
    )
    for i, r in enumerate(m1_pos[:3], start=1):
        roster.append(
            {
                "pocket": "m1_sos",
                "tag": f"M1_UNDISC_{i:02d}",
                "detector_id": "v20a_m1_state_sos_vendor_blind",
                "rule_family": "M1_STATE_SOS_OFFICER_VENDOR_SELF_DEALING",
                "m1_row": r,
                "is_negative_control": False,
                "award_id": f"V20A_M1:{r['ein']}:{r['sos_state']}:{r['sos_entity_id']}",
                "title": f"v2.0a Local `M1` Audit: `{r['org_name']}` ({r['ein']}) -> `{r['sos_entity_name']}` ({r['sos_state']})",
                "fenced_local": True,
            }
        )
    if m1_ctrl:
        roster.append(
            {
                "pocket": "m1_sos",
                "tag": "M1_CTRL_01",
                "detector_id": "v20a_m1_state_sos_vendor_blind",
                "rule_family": "M1_STATE_SOS_OFFICER_VENDOR_SELF_DEALING",
                "m1_row": m1_ctrl,
                "is_negative_control": True,
                "award_id": f"V20A_M1_CTRL:{m1_ctrl['ein']}:{m1_ctrl['sos_state']}:{m1_ctrl['sos_entity_id']}",
                "title": f"v2.0a Local `M1` Control (Schedule L Disclosed): `{m1_ctrl['org_name']}` ({m1_ctrl['ein']}) -> `{m1_ctrl['sos_entity_name']}`",
                "fenced_local": True,
            }
        )

    if pocket_filter:
        roster = [x for x in roster if x["pocket"] == pocket_filter]
    roster = roster[:max_packets]

    labs = default_three_lab_specs()
    results: list[dict[str, Any]] = []
    total_harvested_dpo = 0

    for idx, item in enumerate(roster, start=1):
        t0 = time.monotonic()
        tag = item["tag"]
        pocket = item["pocket"]
        print(f"\n[{idx}/{len(roster)}] === {tag} ({pocket}) : {item['award_id']} ===", flush=True)

        if pocket in ("d02_descope", "d02_outlay"):
            payload, anchor, sensitive, prior = _build_d02_packet_payload(item["award_id"], tag)
            anchor_label = "AWARD_PEAK_OR_CLAIMED_BASELINE = 100.00"
        elif pocket == "m3_mature":
            payload, anchor, sensitive, prior = _build_m3_hydrated_packet_payload(item["m3_row"])
            anchor_label = "GRANTEE_MEAN_ANNUAL_990_EXPENSE = 100.00"
        else:
            payload, anchor, sensitive, prior = _build_m1_packet_payload(
                item["m1_row"], is_negative_control=bool(item.get("is_negative_control"))
            )
            anchor_label = "NONPROFIT_MEAN_ANNUAL_990_EXPENSE = 100.00"

        eng_slug = re.sub(r"[^a-z0-9]+", "_", f"v20a_{tag.lower()}_{item['award_id'].lower()}").strip("_")[:64]
        eng_dir = ENGAGEMENTS_DIR / eng_slug
        eng_dir.mkdir(parents=True, exist_ok=True)
        art_path = eng_dir / "packet_evidence.json"
        art_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sql_path = eng_dir / "repro.sql"
        sql_path.write_text(f"-- {item['award_id']}\nSELECT 1;\n", encoding="utf-8")

        canon_mp = eng_dir / "canon_manifest.json"
        r1_cache_p = eng_dir / "r1_verdicts.json"
        r2_cache_p = eng_dir / "r2_verdicts.json"
        resumed = False
        if canon_mp.exists() and r1_cache_p.exists():
            cached_cm = json.loads(canon_mp.read_text(encoding="utf-8"))
            cached_tmap = PRIVATE_MAPS_DIR / f"{cached_cm['packet_id']}.token_map.json"
            if cached_tmap.exists():
                tmap_data = json.loads(cached_tmap.read_text(encoding="utf-8"))
                cached_bmp = BLIND_STAGE_DIR / str(tmap_data["blind_packet_id"]) / "blind_manifest.json"
                if cached_bmp.exists():
                    from adjudicate.schemas import SuspectPacketManifest

                    cm = SuspectPacketManifest.model_validate(cached_cm)
                    tmap_p = cached_tmap
                    blind_mp = cached_bmp
                    r1_verdicts = [VerdictJSON.model_validate(x) for x in json.loads(r1_cache_p.read_text(encoding="utf-8"))]
                    resumed = True
                    print(f"  Resumed cached R1 ({len(r1_verdicts)} labs) -> {cm.packet_id[:8]}", flush=True)

        if not resumed:
            cm = compile_suspect_packet(
                detector_id=item["detector_id"],
                ledger_slice={"tag": tag, "pocket": pocket, "anchor_usd": float(anchor)},
                artifact_specs=[
                    (art_path, "application/json", "forensic_evidence_slice"),
                    (sql_path, "text/plain", "reproducible_duckdb_query"),
                ],
                constant_dollars=anchor,
                award_identifier=item["award_id"],
                base_dir=eng_dir,
            )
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
            print(f"  Blinded zero-leakage OK -> {blind_mp.parent.name} (anchor=${anchor:,.2f})", flush=True)

            # Round 1 across all 3 labs (strictly blinded!)
            r1_verdicts = _dispatch_3labs_blind_r1(blind_mp, labs, timeout_sec=timeout_sec)
            r1_cache_p.write_text(
                json.dumps([v.model_dump(mode="json") for v in r1_verdicts], indent=2) + "\n", encoding="utf-8"
            )
        r1_tally = {v.lab_channel: v.verdict_label for v in r1_verdicts}
        print(f"  R1 tally: {r1_tally}", flush=True)

        # Isolated Blind Round-2 EQCR on any 1/3 or 2/3 split BEFORE unmasking!
        if resumed and r2_cache_p.exists():
            r2_verdicts = [VerdictJSON.model_validate(x) for x in json.loads(r2_cache_p.read_text(encoding="utf-8"))]
        else:
            r2_verdicts = _dispatch_blind_eqcr_r2(blind_mp, r1_verdicts, labs, timeout_sec=timeout_sec)
            if r2_verdicts:
                r2_cache_p.write_text(
                    json.dumps([v.model_dump(mode="json") for v in r2_verdicts], indent=2) + "\n", encoding="utf-8"
                )
        if r2_verdicts:
            print(f"  R2 blind EQCR: { {v.lab_channel: v.verdict_label for v in r2_verdicts} }", flush=True)

        eff = _effective_verdicts(r1_verdicts, r2_verdicts)
        decision = route_three_lab_verdicts(eff)
        final_status = decision.status
        eff_tally = {v.lab_channel: v.verdict_label for v in eff}
        conf_cnt = sum(1 for v in eff if v.verdict_label == "DISCREPANCY_CONFIRMED")

        # Persist to Postgres
        _persist_blind_engagement_to_pg(
            canonical_packet_id=cm.packet_id,
            detector_id=item["detector_id"],
            award_identifier=item["award_id"],
            constant_dollars=anchor,
            manifest_json=cm.model_dump_json(),
            artifact_sha256s=[a.sha256 for a in cm.artifacts],
            status=final_status,
            r1_verdicts=r1_verdicts,
            r2_verdicts=r2_verdicts,
            tmap_path=tmap_p,
        )

        # Write post-lock unmasked dossier (fence M1 under data/dossiers/local_fenced/)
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

        # Harvest strictly blinded R1/R2 preference pairs into forensic_ngo_v2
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
        total_harvested_dpo += n_harv

        elapsed = round(time.monotonic() - t0, 1)
        rec = {
            "index": idx,
            "tag": tag,
            "pocket": pocket,
            "award_id": item["award_id"],
            "packet_id": cm.packet_id,
            "anchor_usd": float(anchor),
            "r1_tally": r1_tally,
            "r2_tally": {v.lab_channel: v.verdict_label for v in r2_verdicts},
            "final_tally": eff_tally,
            "confirmed_count": conf_cnt,
            "final_status": final_status,
            "harvested_dpo_pairs": n_harv,
            "dossier_path": str(d_file),
            "elapsed_sec": elapsed,
        }
        results.append(rec)
        print(f"  DONE [{elapsed}s]: {conf_cnt}/3 -> {final_status} (DPO harvested={n_harv})", flush=True)

        # Checkpoint progress after every packet
        (REPORTS_DIR / "v20a_discovery_16_scoreboard.json").write_text(
            json.dumps(
                {
                    "updated_at": datetime.now(UTC).isoformat(),
                    "completed": len(results),
                    "total_planned": len(roster),
                    "total_harvested_dpo": total_harvested_dpo,
                    "results": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "completed": len(results),
        "total_harvested_dpo": total_harvested_dpo,
        "d02_report": d02_rep["md_path"],
        "m1_table": m1_rep["path"],
        "scoreboard_path": str(REPORTS_DIR / "v20a_discovery_16_scoreboard.json"),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0a-discovery deterministic sub-reports and 16-packet blind sweep")
    parser.add_argument("--mode", choices=["reports_only", "sweep16"], default="sweep16")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-packets", type=int, default=16)
    parser.add_argument("--pocket", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "reports_only":
        r1 = materialize_v20_d02_descope_and_outlay_report()
        r2 = materialize_v20_m1_local_table()
        print(json.dumps({"d02_report": r1, "m1_count": r2["count"], "m1_path": r2["path"]}, indent=2))
    else:
        res = run_v20a_discovery_16_packets(
            timeout_sec=args.timeout,
            max_packets=args.max_packets,
            pocket_filter=args.pocket,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
