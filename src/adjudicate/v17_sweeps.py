"""v1.7 Live 3-Lab Execution Harness:
1. Hydrated Twin-Shell & Same-Floor Engagements:
   - 44 FARNSWORTH ST ($6.14B, re-evaluated with DOL PN 002 plan-migration proof + Schedule L/R/O XMLs)
   - 4885 EDGEMOOR LN APT 606 ($1.89B: URC LLC + IBI LLC + Center for Human Services 52-0887367)
   - 125 BROAD ST FL 9 (AVAC <-> IAVI bi-directional same-floor FSRS subaward loop)
2. Double-Blind Common-Size (`Index = 100.00`) A/B Calibration + Top Mid-Tier (`$5M–$100M`) Sweep
   surfaced by `wide_net_ranker.py` across our approved non-Claude 3-Lab Fleet
   (`#ngo-usaid-codex`, `#ngo-usaid-neon`, `#ngo-usaid-deepseek`).
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from adjudicate.acp_client import ACPLabSpec, default_three_lab_specs, run_blind_packet_review
from adjudicate.double_blind import blind_suspect_packet, rehydrate_locked_verdicts
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import StatisticalPrior, VerdictJSON
from adjudicate.twin_shell_engagement import (
    DOSSIERS_DIR,
    ENGAGEMENTS_DIR,
    FARNSWORTH_ADDR,
    FARNSWORTH_DOL_EINS,
    build_twin_shell_workpaper_binder,
)
from common.config import ARTIFACTS_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import save_content_addressed

HYDRATED_NARRATIVES_PATH = ARTIFACTS_DIR / "xml_narratives" / "v17_priority_clusters_hydrated.json"

PRIORITY_CLUSTERS = [
    ("44_farnsworth_hydrated", FARNSWORTH_ADDR, FARNSWORTH_DOL_EINS),
    ("4885_edgemoor_apt606", "4885 EDGEMOOR LN APT 606|BETHESDA|MD|20814", []),
    ("125_broad_fl9_avac_iavi", "125 BROAD ST FL 9|NEW YORK|NY|10004", []),
]


def _run_three_labs_blind(packet_path: Path, *, timeout_sec: float = 180.0) -> tuple[list[VerdictJSON], dict[str, str]]:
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


def _persist_packet_and_verdicts(
    *,
    packet_id: str,
    detector_id: str,
    award_identifier: str,
    constant_dollars: Decimal,
    manifest_json: str,
    artifact_sha256s: list[str],
    status: str,
    verdicts: list[VerdictJSON],
    rehydrated_by_lab: dict[str, dict[str, Any]] | None = None,
) -> None:
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO suspect_packets (
                    packet_id, detector_id, award_identifier, constant_dollars,
                    manifest_json, artifact_sha256s, status
                ) VALUES (%s::uuid, %s, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (packet_id) DO UPDATE SET status = EXCLUDED.status, updated_at = now()
                """,
                (packet_id, detector_id, award_identifier, constant_dollars, manifest_json, artifact_sha256s, status),
            )
            for v in verdicts:
                rh = (rehydrated_by_lab or {}).get(v.lab_channel)
                math_obj = {
                    "value_unit": v.value_unit,
                    "recomputed_inflow_usd": str(v.recomputed_inflow_usd),
                    "recomputed_outflow_usd": str(v.recomputed_outflow_usd),
                    "recomputed_delta_usd": str(v.recomputed_delta_usd),
                    "entity_identity_confidence": float(v.entity_identity_confidence),
                    "summary_note": rh["summary_note_unmasked"] if rh else v.summary_note,
                }
                if rh:
                    math_obj["rehydrated_usd_math"] = rh["rehydrated_usd_math"]
                    math_obj["blind_index_100_math"] = rh["blind_index_100_math"]
                cites = rh["citations"] if rh else [c.model_dump() for c in v.citations]
                cur.execute(
                    """
                    INSERT INTO model_verdicts (
                        verdict_id, packet_id, lab_channel, round_number, verdict_label,
                        recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                    ) VALUES (%s::uuid, %s::uuid, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                    ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                        verdict_label = EXCLUDED.verdict_label,
                        recomputed_math_json = EXCLUDED.recomputed_math_json,
                        citations_json = EXCLUDED.citations_json,
                        harmless_checklist_json = EXCLUDED.harmless_checklist_json
                    """,
                    (
                        str(uuid.uuid4()),
                        packet_id,
                        v.lab_channel,
                        v.round_number,
                        v.verdict_label,
                        json.dumps(math_obj),
                        json.dumps(cites),
                        v.harmless_checklist.model_dump_json(),
                    ),
                )


def _compact_narratives(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep Schedule L/R narratives verbatim and trim long boilerplate Schedule O essays."""
    out: list[dict[str, Any]] = []
    for row in entries:
        sched_o = row.get("schedule_o_governance_notes") or []
        trimmed_o = [
            {"ref": s.get("ref"), "text": str(s.get("text", ""))[:450]}
            for s in sched_o[:6]
        ]
        out.append(
            {
                "tax_year": row.get("tax_year"),
                "ein": row.get("ein"),
                "object_id": row.get("object_id"),
                "total_employee_cnt": row.get("total_employee_cnt"),
                "total_revenue": row.get("total_revenue"),
                "schedule_l_part5_notes": row.get("schedule_l_part5_notes") or [],
                "schedule_r_part7_notes": row.get("schedule_r_part7_notes") or [],
                "schedule_o_governance_notes": trimmed_o,
            }
        )
    return out


def run_priority_cluster_engagements(*, timeout_sec: float = 240.0) -> list[dict[str, Any]]:
    """Run hydrated 3-lab Big 4 engagements on 44 Farnsworth St, 4885 Edgemoor Apt 606, and 125 Broad St Fl 9."""
    hydrated = json.loads(HYDRATED_NARRATIVES_PATH.read_text(encoding="utf-8")) if HYDRATED_NARRATIVES_PATH.exists() else {}
    narr_by_ein = (hydrated.get("narratives") or {}).get("by_ein") or {}
    erisa_mig = (hydrated.get("erisa_migration") or {}).get("filings") or []

    results: list[dict[str, Any]] = []
    for slug, addr, extra_dol in PRIORITY_CLUSTERS:
        t0 = time.monotonic()
        raw_binder = build_twin_shell_workpaper_binder(addr, extra_dol_eins=extra_dol)
        c3_eins = [m["ein"] for m in raw_binder["tab1_co_located_hq_members"] if m.get("ein")]
        # Place hydrated public XML narratives + DOL ERISA migration directly after Tab 1 so
        # no downstream truncation can ever hide the primary public reconciliations.
        tab6_payload = {
            "xml_narratives_by_ein": {e: _compact_narratives(narr_by_ein.get(e, [])) for e in c3_eins},
            "dol_erisa_plan_migration_check": [
                f for f in erisa_mig if f["spons_dfe_ein"] in set(c3_eins) | set(extra_dol)
            ],
        }
        binder: dict[str, Any] = {}
        inserted_tab6 = False
        for k, v in raw_binder.items():
            binder[k] = v
            if k == "tab1_co_located_hq_members":
                binder["tab6_hydrated_public_xml_narratives_and_erisa_migration"] = tab6_payload
                inserted_tab6 = True
        if not inserted_tab6:
            binder["tab6_hydrated_public_xml_narratives_and_erisa_migration"] = tab6_payload
        b_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
        b_sha, b_path = save_content_addressed(b_bytes, ".json")
        s_bytes = f"-- Hydrated cluster binder for {addr}\nSELECT '{addr}' AS phy_addr_norm;\n".encode()
        s_sha, s_path = save_content_addressed(s_bytes, ".sql")

        packet_id = str(uuid.uuid4())
        exposure = float(binder["total_cluster_usaspending_const_2026_usd"])
        manifest = compile_suspect_packet(
            detector_id="d10_co_located_hybrids_and_vendor_self_dealing",
            ledger_slice={
                "cluster_slug": slug,
                "phy_addr_norm": addr,
                "members": [m["sam_legal_name"] for m in binder["tab1_co_located_hq_members"]],
                "total_cluster_nominal_usd": binder["total_cluster_usaspending_nominal_usd"],
                "total_cluster_const_2026_usd": exposure,
                "hydrated_xml_filings": sum(len(v) for v in binder["tab6_hydrated_public_xml_narratives_and_erisa_migration"]["xml_narratives_by_ein"].values()),
                "erisa_migration_rows": len(binder["tab6_hydrated_public_xml_narratives_and_erisa_migration"]["dol_erisa_plan_migration_check"]),
            },
            artifact_specs=[
                (b_path, "application/json", "hydrated_cluster_workpaper_binder"),
                (s_path, "text/plain", "reproducible_duckdb_query"),
            ],
            constant_dollars=Decimal(str(round(exposure, 2))),
            award_identifier=f"D10_HYDRATED:{addr}",
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v17_{slug}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        mp = eng_dir / "binder_manifest.json"
        mp.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (eng_dir / "binder_data.json").write_text(json.dumps(binder, indent=2, default=str) + "\n", encoding="utf-8")

        verdicts, errors = _run_three_labs_blind(mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(verdicts) if len(verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="d10_co_located_hybrids_and_vendor_self_dealing",
            award_identifier=f"D10_HYDRATED:{addr}",
            constant_dollars=Decimal(str(round(exposure, 2))),
            manifest_json=manifest.model_dump_json(),
            artifact_sha256s=[b_sha, s_sha],
            status=status,
            verdicts=verdicts,
        )
        DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
        dpath = DOSSIERS_DIR / f"v17_{slug}_{packet_id[:8]}.md"
        md = [
            f"# v1.7 Hydrated Cluster Audit: `{slug}` (`{addr}`)",
            "",
            f"- **Packet ID:** `{packet_id}` | **Exposure (2026 USD):** `${exposure:,.2f}` | **Status:** `{status}` (`{len(decision.confirming_labs) if decision else 0}/3` confirmed)",
            "",
        ]
        for v in verdicts:
            md.append(f"## `{v.lab_channel}` — `{v.verdict_label}` (conf `{v.entity_identity_confidence:.2f}`)")
            md.append("")
            md.append(v.summary_note)
            md.append("")
        dpath.write_text("\n".join(md), encoding="utf-8")

        results.append(
            {
                "slug": slug,
                "packet_id": packet_id,
                "status": status,
                "verdicts": {v.lab_channel: v.verdict_label for v in verdicts},
                "dossier_path": str(dpath),
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": errors,
            }
        )
    return results


def run_double_blind_midtier_sweep(*, limit: int = 9, timeout_sec: float = 150.0) -> dict[str, Any]:
    """Run stratified double-blind `Index = 100.00` 3-lab sweep across top `$5M–$100M` non-whale surprise leads."""
    rank_p = PARQUET_DIR / "detector_leads" / "entity_surprise_rankings.parquet"
    tri_p = PARQUET_DIR / "detector_leads" / "closed_flow_triangles.parquet"
    as_p = PARQUET_DIR / "normalized" / "awards_standalone.parquet"
    ac_p = PARQUET_DIR / "normalized" / "awards_child_orders.parquet"
    core_glob = PARQUET_DIR / "irs990" / "year=*" / "irs990_core.parquet"
    d02_p = PARQUET_DIR / "detector_leads" / "d02_termination_ledger_mismatch_leads.parquet"
    br_p = PARQUET_DIR / "normalized" / "bridge_doge_to_usaspending.parquet"

    per_class = max(1, limit // 3)
    selected: list[dict[str, Any]] = []
    with memory_duckdb() as conn:
        for cls in ("US_501C3", "FOR_PROFIT", "FOREIGN_OR_MULTILATERAL"):
            rows = conn.execute(
                f"""
                SELECT uei, ein, display_name, entity_class, magnitude_band,
                       oblig_nominal_usd, oblig_const_2026_usd, distinct_offices,
                       fac_years, irs990_years, dol_years, is_sec_10k,
                       scrutiny_index, orthogonal_families_observed, orthogonal_families_active,
                       calibrated_surprise_bits, s_score, archetype_bh_q_value, family_pvalues_json
                FROM read_parquet('{str(rank_p).replace("'", "''")}')
                WHERE entity_class = ?
                  AND oblig_const_2026_usd BETWEEN 5000000.0 AND 100000000.0
                  AND COALESCE(enterprise_scale_usd, oblig_const_2026_usd) <= 100000000.0
                  AND LENGTH(COALESCE(display_name, '')) >= 6
                  AND display_name <> uei
                ORDER BY s_score DESC
                LIMIT ?
                """,
                [cls, per_class],
            ).fetchall()
            cols = [
                "uei", "ein", "display_name", "entity_class", "magnitude_band",
                "oblig_nominal_usd", "oblig_const_2026_usd", "distinct_offices",
                "fac_years", "irs990_years", "dol_years", "is_sec_10k",
                "scrutiny_index", "orthogonal_families_observed", "orthogonal_families_active",
                "calibrated_surprise_bits", "s_score", "archetype_bh_q_value", "family_pvalues_json",
            ]
            selected.extend(dict(zip(cols, r, strict=True)) for r in rows)

    sweep_results: list[dict[str, Any]] = []
    for rec in selected:
        t0 = time.monotonic()
        uei = str(rec["uei"])
        ein = rec["ein"]
        name = str(rec["display_name"])
        anchor = Decimal(str(round(max(float(rec["oblig_const_2026_usd"]), 1.0), 2)))

        # Gather atomic 40 KB entity evidence slice (top-20 individual awards + OTHER_AGGREGATE_REMAINDER,
        # individual DOGE receipt lines, year-by-year 990 panel, and closed flow-control triangles)
        with memory_duckdb() as conn:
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
                ORDER BY ABS(oblig_2026) DESC
                LIMIT 20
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
                ORDER BY ABS(var_usd) DESC
                LIMIT 15
                """,
                [uei],
            ).fetchall()

            irs_rows: list[Any] = []
            if ein:
                irs_rows = conn.execute(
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
            tri_row = (tri_rows[0][0], tri_rows[0][4], tri_rows[0][5], tri_rows[0][6], tri_rows[0][7]) if tri_rows else None

        top20_oblig_sum = sum(float(r[7] or 0.0) for r in atomic_awds)
        top20_outlay_sum = sum(float(r[8] or 0.0) for r in atomic_awds)
        tot_oblig = sum(float(r[3] or 0.0) for r in awd_rows)
        tot_outlay = sum(float(r[4] or 0.0) for r in awd_rows)
        rem_oblig = round(tot_oblig - top20_oblig_sum, 2)
        rem_outlay = round(tot_outlay - top20_outlay_sum, 2)
        atomic_awards_list = [
            {
                "generated_unique_award_id": r[0],
                "kind": r[1],
                "agency": r[2],
                "first_action_date": str(r[3] or ""),
                "last_action_date": str(r[4] or ""),
                "extent_competed": str(r[5] or ""),
                "outlay_status": str(r[6] or ""),
                "oblig_2026_usd": float(r[7] or 0.0),
                "outlay_usd": float(r[8] or 0.0),
            }
            for r in atomic_awds
        ]
        if abs(rem_oblig) > 0.01 or abs(rem_outlay) > 0.01:
            atomic_awards_list.append(
                {
                    "row_id": "OTHER_AGGREGATE_REMAINDER",
                    "generated_unique_award_id": None,
                    "kind": "remainder",
                    "agency": "ALL",
                    "first_action_date": "",
                    "last_action_date": "",
                    "extent_competed": "",
                    "outlay_status": "AGGREGATED",
                    "oblig_2026_usd": rem_oblig,
                    "outlay_usd": rem_outlay,
                }
            )

        evidence = {
            "org_name": name,
            "uei": uei,
            "ein": ein,
            "entity_class": rec["entity_class"],
            "oblig_const_2026_usd": float(rec["oblig_const_2026_usd"]),
            "award_summary": [
                {"kind": r[0], "agency": r[1], "count": int(r[2]), "oblig_2026_usd": float(r[3] or 0.0), "outlay_usd": float(r[4] or 0.0)}
                for r in awd_rows
            ],
            "atomic_awards_top20_with_remainder": atomic_awards_list,
            "atomic_doge_receipts": [
                {
                    "award_identifier": r[0],
                    "flag": r[1],
                    "fiscal_year": int(r[2]) if r[2] else None,
                    "variance_usd": float(r[3] or 0.0),
                    "evidence_excerpt": str(r[4] or "")[:300],
                }
                for r in d02_atomic
            ],
            "irs990_annual_panel": [
                {
                    "tax_year": int(r[0]),
                    "revenue_usd": float(r[1] or 0.0),
                    "expenses_usd": float(r[2] or 0.0),
                    "mgmt_usd": float(r[3] or 0.0),
                    "line_11g_usd": float(r[4] or 0.0),
                    "sched_f_usd": float(r[5] or 0.0),
                }
                for r in irs_rows
            ],
            "closed_flow_triangles": [
                {
                    "motif_type": r[0],
                    "person_name": r[1],
                    "org_name": r[2],
                    "flow_usd": float(r[3] or 0.0),
                    "expected_random_overlaps": float(r[4] or 0.0),
                    "chung_lu_surprise_bits": float(r[5] or 0.0),
                    "temporal_status": r[7],
                }
                for r in tri_rows
            ],
            "family_pvalues": json.loads(rec["family_pvalues_json"]),
        }
        e_sha, e_path = save_content_addressed((json.dumps(evidence, indent=2) + "\n").encode("utf-8"), ".json")
        s_sha, s_path = save_content_addressed(f"-- Mid-tier surprise lead {uei}\nSELECT '{uei}';\n".encode(), ".sql")

        packet_id = str(uuid.uuid4())
        canon_manifest = compile_suspect_packet(
            detector_id="v17_wide_net_orthogonal_surprise",
            ledger_slice={"org_name": name, "uei": uei, "ein": ein, "oblig_2026_usd": float(rec["oblig_const_2026_usd"])},
            artifact_specs=[(e_path, "application/json", "midtier_surprise_evidence"), (s_path, "text/plain", "reproducible_duckdb_query")],
            constant_dollars=anchor,
            award_identifier=f"SURPRISE:{uei}",
            packet_id=packet_id,
            base_dir=REPO_ROOT,
        )
        eng_dir = ENGAGEMENTS_DIR / f"v17_blind_{uei}_{packet_id[:8]}"
        eng_dir.mkdir(parents=True, exist_ok=True)
        canon_mp = eng_dir / "canon_manifest.json"
        canon_mp.write_text(canon_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

        prior = StatisticalPrior(
            archetype=str(rec["entity_class"]),
            magnitude_band=rec["magnitude_band"],
            scrutiny_index=float(rec["scrutiny_index"]),
            orthogonal_families_observed=int(rec["orthogonal_families_observed"]),
            orthogonal_families_active=int(rec["orthogonal_families_active"]),
            calibrated_surprise_bits=float(rec["calibrated_surprise_bits"]),
            scrutiny_discounted_score=float(rec["s_score"]),
            archetype_bh_q_value=float(rec["archetype_bh_q_value"]),
            triangle_motif_type=str(tri_row[0]) if tri_row else None,
            expected_random_overlaps=float(tri_row[1]) if tri_row else None,
            chung_lu_surprise_bits=float(tri_row[2]) if tri_row else None,
            reverse_exclusivity=float(tri_row[3]) if tri_row else None,
            temporal_status=tri_row[4] if tri_row else "NOT_APPLICABLE",
        )
        sensitive = [name, uei] + ([str(ein)] if ein else [])
        blind_mp, tmap_p = blind_suspect_packet(
            canon_mp,
            anchor_usd=anchor,
            anchor_label="TOTAL_CAREER_OBLIGATIONS_CONST_2026 = 100.00",
            statistical_prior=prior,
            sensitive_literals=sensitive,
        )

        verdicts, errors = _run_three_labs_blind(blind_mp, timeout_sec=timeout_sec)
        (eng_dir / "r1_verdicts.json").write_text(
            json.dumps([v.model_dump(mode="json") for v in verdicts], indent=2) + "\n", encoding="utf-8"
        )
        decision = route_three_lab_verdicts(verdicts) if len(verdicts) == 3 else None
        status = decision.status if decision else "IN_BLIND_REVIEW"
        rehydrated = rehydrate_locked_verdicts(verdicts, tmap_p) if verdicts else []
        rh_by_lab = {r["lab_channel"]: r for r in rehydrated}

        _persist_packet_and_verdicts(
            packet_id=packet_id,
            detector_id="v17_wide_net_orthogonal_surprise",
            award_identifier=f"SURPRISE:{uei}",
            constant_dollars=anchor,
            manifest_json=canon_manifest.model_dump_json(),
            artifact_sha256s=[e_sha, s_sha],
            status=status,
            verdicts=verdicts,
            rehydrated_by_lab=rh_by_lab,
        )
        sweep_results.append(
            {
                "display_name": name,
                "uei": uei,
                "entity_class": rec["entity_class"],
                "oblig_2026_m": round(float(rec["oblig_const_2026_usd"]) / 1e6, 2),
                "s_score": float(rec["s_score"]),
                "status": status,
                "verdicts": {v.lab_channel: v.verdict_label for v in verdicts},
                "value_units": {v.lab_channel: v.value_unit for v in verdicts},
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "errors": errors,
            }
        )

    out_p = ENGAGEMENTS_DIR / "v17_double_blind_midtier_sweep.json"
    out_p.write_text(json.dumps(sweep_results, indent=2) + "\n", encoding="utf-8")
    return {"packets_run": len(sweep_results), "report_path": str(out_p), "results": sweep_results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="v17-sweeps")
    parser.add_argument("--mode", choices=("clusters", "midtier", "all"), default="all")
    parser.add_argument("--midtier-limit", type=int, default=6)
    args = parser.parse_args(argv)
    out: dict[str, Any] = {}
    if args.mode in ("clusters", "all"):
        out["clusters"] = run_priority_cluster_engagements()
    if args.mode in ("midtier", "all"):
        out["midtier"] = run_double_blind_midtier_sweep(limit=args.midtier_limit)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
