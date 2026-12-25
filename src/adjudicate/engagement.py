"""Single-NGO Big 4 Electronic Workpaper Binder & GAGAS 5-Cs Engagement Mode (`usaid-engagement --ein <EIN>`)."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.acp_client import (
    ACPLabSpec,
    ACPSessionClient,
    _extract_json_object,
    default_three_lab_specs,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import LabChannel, VerdictJSON
from common.config import ARTIFACTS_DIR, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import fetch_httpx_first, save_content_addressed
from runbook.profiler import DOMESTIC_COHORT_DIR, profile_entity

ENGAGEMENTS_DIR = ARTIFACTS_DIR / "engagements"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _clean_ein(raw: str) -> str:
    digits = re.sub(r"[^0-9]", "", raw)
    if len(digits) != 9:
        raise ValueError(f"Expected 9-digit EIN, got {raw!r}")
    return digits


def build_ngo_engagement_binder(
    ein: str,
    *,
    parquet_root: Path = PARQUET_DIR,
    fetch_live_propublica: bool = True,
) -> dict[str, Any]:
    """Assemble a complete 5-tab Big 4 Electronic Workpaper Binder for a single NGO EIN."""
    clean_ein = _clean_ein(ein)
    out_dir = ENGAGEMENTS_DIR / clean_ein
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = parquet_root / "normalized"

    binder: dict[str, Any] = {
        "ein": clean_ein,
        "entity_profile": profile_entity(clean_ein, parquet_root=parquet_root),
        "tab1_entity_and_affiliates": {},
        "tab2_financial_history_and_capture_curve": [],
        "tab3_federal_awards_and_single_audits": {},
        "tab4_governance_comp_and_related_party": {},
    }

    with memory_duckdb() as conn:
        # ---- TAB 1: EO BMF + Crosswalk UEIs/DUNS + Schedule R Affiliates ----
        bmf_p = parquet_root / "irs_eo_bmf.parquet"
        if bmf_p.exists():
            rows = conn.execute(
                f"""
                SELECT ein, org_name, name_norm, state, zip5, subsection_code,
                       group_exemption_num, affiliation_code, ruling_yyyymm,
                       ntee_code, ntee_major_group, bmf_asset_amt, bmf_revenue_amt
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE ein = ?
                """,
                [clean_ein],
            ).fetchall()
            cols = [
                "ein", "org_name", "name_norm", "state", "zip5", "subsection_code",
                "group_exemption_num", "affiliation_code", "ruling_yyyymm",
                "ntee_code", "ntee_major_group", "bmf_asset_amt", "bmf_revenue_amt",
            ]
            binder["tab1_entity_and_affiliates"]["irs_eo_bmf"] = [dict(zip(cols, r, strict=True)) for r in rows]

        cw_p = norm_dir / "entity_crosswalk.parquet"
        linked_ueis: set[str] = set()
        if cw_p.exists():
            cw_rows = conn.execute(
                f"""
                SELECT canonical_entity_id, ein, uei, duns, canonical_name_norm, entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE ein = ?
                """,
                [clean_ein],
            ).fetchall()
            cw_cols = ["canonical_entity_id", "ein", "uei", "duns", "canonical_name_norm", "entity_class"]
            binder["tab1_entity_and_affiliates"]["crosswalk_rows"] = [dict(zip(cw_cols, r, strict=True)) for r in cw_rows]
            for r in cw_rows:
                if r[2]:
                    linked_ueis.add(str(r[2]))

        fz_p = norm_dir / "entity_fuzzy_links.parquet"
        if fz_p.exists():
            fz_rows = conn.execute(
                f"""
                SELECT left_id_type, left_id_value, right_ein, matched_name_norm, matched_zip5, confidence_score
                FROM read_parquet('{_esc(fz_p)}')
                WHERE right_ein = ?
                ORDER BY confidence_score DESC
                LIMIT 10
                """,
                [clean_ein],
            ).fetchall()
            fz_cols = ["left_id_type", "left_id_value", "right_ein", "matched_name_norm", "matched_zip5", "confidence_score"]
            binder["tab1_entity_and_affiliates"]["fuzzy_links"] = [dict(zip(fz_cols, r, strict=True)) for r in fz_rows]
            for r in fz_rows:
                if r[0] == "UEI" and r[1]:
                    linked_ueis.add(str(r[1]))

        sr_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
        related_eins: set[str] = {clean_ein}
        if sr_files:
            sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
            sr_rows = conn.execute(
                f"""
                SELECT DISTINCT ein, tax_year, schedule_r_part, related_ein, related_org_name,
                       domicile_state_or_country, entity_or_tx_type, amount_or_income_usd
                FROM read_parquet('{sr_glob}', union_by_name=true)
                WHERE ein = ? OR related_ein = ?
                ORDER BY tax_year DESC, schedule_r_part
                LIMIT 40
                """,
                [clean_ein, clean_ein],
            ).fetchall()
            sr_cols = [
                "ein", "tax_year", "schedule_r_part", "related_ein", "related_org_name",
                "domicile_state_or_country", "entity_or_tx_type", "amount_or_income_usd",
            ]
            binder["tab1_entity_and_affiliates"]["schedule_r_affiliates"] = [dict(zip(sr_cols, r, strict=True)) for r in sr_rows]
            for r in sr_rows:
                if r[0]:
                    related_eins.add(str(r[0]))
                if r[3]:
                    related_eins.add(str(r[3]))

        # ---- TAB 2: Multi-Decade 990 History & 20-Year Overhead Capture Curve ----
        core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
        core_rows = conn.execute(
            f"""
            SELECT
                tax_year,
                MAX(tax_period_end) AS tax_period_end,
                MAX(form_type) AS form_type,
                MAX(total_revenue) AS total_revenue,
                MAX(govt_grants_part_viii_1e) AS govt_grants_1e,
                MAX(total_expenses_part_ix) AS total_expenses,
                MAX(program_expenses) AS program_expenses,
                MAX(mgmt_general_expenses) AS mgmt_general_expenses,
                MAX(fundraising_expenses) AS fundraising_expenses,
                MAX(other_fees_part_ix_11g) AS other_fees_11g,
                MAX(COALESCE(sched_f_part1_exp, 0.0) + COALESCE(sched_f_part2_grants, 0.0)) AS sched_f_foreign_outlays
            FROM read_parquet('{core_glob}', union_by_name=true)
            WHERE ein = ?
              AND tax_year IS NOT NULL
            GROUP BY tax_year
            ORDER BY tax_year ASC
            """,
            [clean_ein],
        ).fetchall()
        curve: list[dict[str, Any]] = []
        for r in core_rows:
            rev = float(r[3] or 0.0)
            gov = float(r[4] or 0.0)
            exp = float(r[5] or 0.0)
            mgmt = float(r[7] or 0.0)
            f11g = float(r[9] or 0.0)
            sf = float(r[10] or 0.0)
            curve.append(
                {
                    "tax_year": int(r[0]),
                    "tax_period_end": r[1],
                    "form_type": r[2],
                    "total_revenue": rev,
                    "govt_grants_1e": gov,
                    "total_expenses": exp,
                    "program_expenses": float(r[6] or 0.0),
                    "mgmt_general_expenses": mgmt,
                    "fundraising_expenses": float(r[8] or 0.0),
                    "other_fees_11g": f11g,
                    "sched_f_foreign_outlays": sf,
                    "govt_dependency_pct": round(100.0 * gov / rev, 2) if rev > 0 else None,
                    "domestic_overhead_plus_11g_pct": round(100.0 * (mgmt + f11g) / exp, 2) if exp > 0 else None,
                    "sched_f_foreign_pct": round(100.0 * sf / exp, 2) if exp > 0 else None,
                }
            )
        binder["tab2_financial_history_and_capture_curve"] = curve

        # ---- TAB 3: Federal Awards (Prime + Subawards) & FAC Single Audits (Full Schedule R Cluster) ----
        total_usasp_oblig = 0.0
        if linked_ueis:
            uei_ph = ",".join(["?"] * len(linked_ueis))
            uei_list = sorted(linked_ueis)
            awd_rows = conn.execute(
                f"""
                WITH all_awd AS (
                    SELECT generated_unique_award_id, award_bucket, awarding_agency_code, min_fiscal_year, max_fiscal_year,
                           CAST(net_obligated AS DOUBLE) AS net_obligated,
                           CAST(net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
                           CAST(cumulative_outlays AS DOUBLE) AS cumulative_outlays,
                           outlay_status, pop_country_code, cfda_number, product_or_service_code,
                           left(COALESCE(award_description, ''), 120) AS desc_short
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE recipient_uei IN ({uei_ph})
                    UNION ALL
                    SELECT generated_unique_award_id, award_bucket, awarding_agency_code, min_fiscal_year, max_fiscal_year,
                           CAST(net_obligated AS DOUBLE), CAST(net_obligated_const_2026 AS DOUBLE),
                           CAST(cumulative_outlays AS DOUBLE), outlay_status, pop_country_code, cfda_number,
                           product_or_service_code, left(COALESCE(award_description, ''), 120)
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE recipient_uei IN ({uei_ph})
                )
                SELECT * FROM all_awd
                ORDER BY net_obligated_const_2026 DESC NULLS LAST
                LIMIT 25
                """,
                uei_list + uei_list,
            ).fetchall()
            a_cols = [
                "generated_unique_award_id", "award_bucket", "awarding_agency_code", "min_fiscal_year",
                "max_fiscal_year", "net_obligated", "net_obligated_const_2026", "cumulative_outlays",
                "outlay_status", "pop_country_code", "cfda_number", "psc", "desc_short",
            ]
            binder["tab3_federal_awards_and_single_audits"]["top_usaspending_awards"] = [
                dict(zip(a_cols, r, strict=True)) for r in awd_rows
            ]
            total_usasp_oblig = sum(float(r[6] or 0.0) for r in awd_rows)

            # Matching DOGE terminations for this entity's awards
            bridge_p = norm_dir / "bridge_doge_to_usaspending.parquet"
            if bridge_p.exists() and awd_rows:
                awd_ids = [r[0] for r in awd_rows]
                id_ph = ",".join(["?"] * len(awd_ids))
                dg_rows = conn.execute(
                    f"""
                    SELECT doge_row_id, kind, agency, award_identifier, deleted_date, claimed_value, claimed_savings,
                           join_status, generated_unique_award_id, CAST(net_obligated AS DOUBLE), CAST(cumulative_outlays AS DOUBLE)
                    FROM read_parquet('{_esc(bridge_p)}')
                    WHERE generated_unique_award_id IN ({id_ph})
                    """,
                    awd_ids,
                ).fetchall()
                d_cols = [
                    "doge_row_id", "kind", "agency", "award_identifier", "deleted_date", "claimed_value",
                    "claimed_savings", "join_status", "generated_unique_award_id", "net_obligated", "cumulative_outlays",
                ]
                binder["tab3_federal_awards_and_single_audits"]["doge_terminations"] = [
                    dict(zip(d_cols, r, strict=True)) for r in dg_rows
                ]

        fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
        if fac_p.exists():
            rel_list = sorted(related_eins)
            rel_ph = ",".join(["?"] * len(rel_list))
            fac_rows = conn.execute(
                f"""
                SELECT auditee_ein, audit_year, left(cfda_number, 2) AS cfda_prefix,
                       COUNT(*) AS row_count, SUM(award_amount) AS expended_usd,
                       SUM(CASE WHEN upper(COALESCE(material_weakness_raw, '')) IN ('Y', 'YES', 'TRUE', '1') THEN 1 ELSE 0 END) AS mw_rows
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IN ({rel_ph})
                GROUP BY 1, 2, 3
                ORDER BY 2 DESC, 5 DESC
                LIMIT 30
                """,
                rel_list,
            ).fetchall()
            f_cols = ["auditee_ein", "audit_year", "cfda_prefix", "row_count", "expended_usd", "material_weakness_rows"]
            binder["tab3_federal_awards_and_single_audits"]["fac_single_audits_cluster"] = [
                dict(zip(f_cols, r, strict=True)) for r in fac_rows
            ]

        # ---- TAB 4: Part VII Officers, Part VII-B Contractors, Schedule J, Schedule L, Schedule I ----
        for key, fname, sql_tpl in [
            (
                "top_part7_officers",
                "irs990_schedules_part7.parquet",
                "SELECT tax_year, person_name_norm, title, avg_hours_per_week, reportable_comp_org, reportable_comp_related "
                "FROM read_parquet('{g}', union_by_name=true) WHERE ein = ? ORDER BY tax_year DESC, reportable_comp_org DESC NULLS LAST LIMIT 20",
            ),
            (
                "top_part7b_contractors",
                "irs990_schedules_part7b.parquet",
                "SELECT tax_year, contractor_name_norm, services_desc, compensation_amt "
                "FROM read_parquet('{g}', union_by_name=true) WHERE ein = ? ORDER BY tax_year DESC, compensation_amt DESC NULLS LAST LIMIT 15",
            ),
            (
                "schedule_l_related_party",
                "irs990_schedules_l.parquet",
                "SELECT tax_year, schedule_l_part, interested_person, relationship_desc, transaction_amount "
                "FROM read_parquet('{g}', union_by_name=true) WHERE ein = ? ORDER BY tax_year DESC, transaction_amount DESC NULLS LAST LIMIT 20",
            ),
            (
                "top_schedule_i_subgrants",
                "irs990_schedules_i.parquet",
                "SELECT tax_year, recipient_name_norm, recipient_ein, cash_grant_amt, purpose_txt "
                "FROM read_parquet('{g}', union_by_name=true) WHERE ein = ? ORDER BY tax_year DESC, cash_grant_amt DESC NULLS LAST LIMIT 15",
            ),
        ]:
            files = list((parquet_root / "irs990").glob(f"year=*/{fname}"))
            rows_tab4: list[dict[str, Any]] = []
            if files:
                g = _esc(parquet_root / "irs990" / "year=*" / fname)
                cur = conn.execute(sql_tpl.format(g=g), [clean_ein])
                cols = [d[0] for d in cur.description]
                rows_tab4 = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
            dom_f = DOMESTIC_COHORT_DIR / fname
            if not rows_tab4 and dom_f.exists():
                cur = conn.execute(sql_tpl.format(g=_esc(dom_f)), [clean_ein])
                cols = [d[0] for d in cur.description]
                rows_tab4 = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
            binder["tab4_governance_comp_and_related_party"][key] = rows_tab4

        rev_si_p = DOMESTIC_COHORT_DIR / "reverse_schedule_i_inflows.parquet"
        if rev_si_p.exists():
            r_cur = conn.execute(
                f"""
                SELECT grantor_ein, tax_year, cash_grant_amt, purpose_txt
                FROM read_parquet('{_esc(rev_si_p)}')
                WHERE recipient_ein = ?
                ORDER BY tax_year DESC, cash_grant_amt DESC NULLS LAST
                LIMIT 15
                """,
                [clean_ein],
            )
            r_cols = [d[0] for d in r_cur.description]
            binder["tab3_federal_awards_and_single_audits"]["reverse_schedule_i_inflows"] = [
                dict(zip(r_cols, r, strict=True)) for r in r_cur.fetchall()
            ]

    # Save content-addressed binder JSON + reproducible DuckDB SQL + optional live httpx ProPublica artifact.
    binder_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
    b_sha, b_path = save_content_addressed(binder_bytes, ".json")

    org_name = (
        binder["tab1_entity_and_affiliates"].get("irs_eo_bmf", [{}])[0].get("org_name")
        if binder["tab1_entity_and_affiliates"].get("irs_eo_bmf")
        else clean_ein
    )
    sql_script = (
        f"-- Big 4 Electronic Workpaper Binder reproduction script for EIN {clean_ein} ({org_name})\n"
        f"SELECT tax_year, MAX(total_revenue) AS rev, MAX(govt_grants_part_viii_1e) AS gov, "
        f"MAX(total_expenses_part_ix) AS exp, MAX(mgmt_general_expenses) AS mgmt, MAX(other_fees_part_ix_11g) AS f11g "
        f"FROM read_parquet('{_esc(parquet_root / 'irs990' / 'year=*' / 'irs990_core.parquet')}', union_by_name=true) "
        f"WHERE ein = '{clean_ein}' GROUP BY 1 ORDER BY 1;\n"
    )
    s_sha, s_path = save_content_addressed(sql_script.encode("utf-8"), ".sql")

    artifact_specs: list[tuple[Path, str, str]] = [
        (b_path, "application/json", "big4_electronic_workpaper_binder"),
        (s_path, "text/plain", "reproducible_duckdb_query"),
    ]

    propublica_status = "SKIPPED"
    if fetch_live_propublica:
        allow_cdp = os.environ.get("USAID_ENABLE_CDP_FALLBACK", "").strip().lower() in ("1", "true", "yes")
        res = fetch_httpx_first(
            f"https://projects.propublica.org/nonprofits/api/v2/organizations/{clean_ein}.json",
            allow_cdp_fallback=allow_cdp,
            timeout_seconds=25.0,
        )
        propublica_status = f"{res.status} ({res.transport_used})"
        if res.status == "COMPLETED" and res.local_path:
            artifact_specs.append((res.local_path, res.media_type or "application/json", "propublica_nonprofit_api_json"))

    exposure_usd = max(
        total_usasp_oblig,
        max((float(r["total_revenue"]) for r in binder["tab2_financial_history_and_capture_curve"]), default=0.0),
    )
    packet_id = str(uuid.uuid4())
    manifest = compile_suspect_packet(
        detector_id="big4_single_ngo_engagement",
        ledger_slice={
            "ein": clean_ein,
            "org_name": org_name,
            "linked_ueis": sorted(linked_ueis),
            "schedule_r_cluster_size": len(related_eins),
            "years_of_990_history": len(binder["tab2_financial_history_and_capture_curve"]),
            "propublica_harvest": propublica_status,
        },
        artifact_specs=artifact_specs,
        constant_dollars=Decimal(str(round(exposure_usd, 2))),
        award_identifier=f"ENGAGEMENT:EIN:{clean_ein}",
        packet_id=packet_id,
        base_dir=REPO_ROOT,
    )

    manifest_path = out_dir / "binder_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out_dir / "binder_data.json").write_text(json.dumps(binder, indent=2, default=str) + "\n", encoding="utf-8")

    return {
        "ein": clean_ein,
        "org_name": org_name,
        "packet_id": packet_id,
        "manifest_path": str(manifest_path),
        "binder_sha256": b_sha,
        "sql_sha256": s_sha,
        "linked_ueis": sorted(linked_ueis),
        "schedule_r_cluster_eins": sorted(related_eins),
        "years_of_990_history": len(binder["tab2_financial_history_and_capture_curve"]),
        "exposure_usd": round(exposure_usd, 2),
        "propublica_status": propublica_status,
    }


def _build_big4_engagement_prompt(manifest_path: Path, lab_channel: LabChannel) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[str] = []
    for art in manifest.get("artifacts", []):
        rel = art["relative_path"]
        p = REPO_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists():
            continue
        if art["role"] == "big4_electronic_workpaper_binder":
            raw_obj = json.loads(p.read_text(encoding="utf-8"))
            # Keep ALL 4 Big 4 tabs balanced so Tabs 3 (Awards/FAC) & 4 (Officers/Sched L/I) are never truncated!
            compact_binder = {
                "ein": raw_obj.get("ein"),
                "tab1_entity_and_affiliates": raw_obj.get("tab1_entity_and_affiliates", {}),
                "tab2_recent_12yr_capture_curve": (raw_obj.get("tab2_financial_history_and_capture_curve") or [])[-12:],
                "tab3_federal_awards_and_single_audits": raw_obj.get("tab3_federal_awards_and_single_audits", {}),
                "tab4_governance_comp_and_related_party": raw_obj.get("tab4_governance_comp_and_related_party", {}),
            }
            docs.append(
                f"--- ARTIFACT role={art['role']} sha256={art['sha256']} path={rel} ---\n"
                f"{json.dumps(compact_binder, separators=(',', ':'), default=str)[:22_000]}\n"
            )
        else:
            docs.append(
                f"--- ARTIFACT role={art['role']} sha256={art['sha256']} path={rel} ---\n"
                f"{p.read_text(encoding='utf-8', errors='ignore')[:4_000]}\n"
            )
    return (
        f"You are executing the 3-Module Big 4 NGO Audit Workprogram blindly in {lab_channel}.\n"
        "Do NOT call any tools or inspect any other lab channel. Work strictly from the Electronic Workpaper Binder below.\n\n"
        "Execute ALL THREE modules:\n"
        "- Module A (Uniform Guidance / 2 CFR Part 200): Reconcile USAspending awards vs. FAC SEFA history across the full Schedule R cluster, DOGE receipts, NICRA, and forward funding.\n"
        "- Module B (EO Tax / Form 990 IRC § 4958): Audit multi-year capture curve (mgmt + Line 11g vs. Schedule F foreign spend), Part VII/VII-B compensation, Schedule L related-party deals, and Schedule R sister entities.\n"
        "- Module C (Component & Sub-Recipient Forensics): Inspect Schedule I pass-throughs, linked UEIs, and public-record gaps.\n\n"
        "Format `summary_note` explicitly in GAGAS '5 Cs': [Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ...\n"
        "Never allege fraud, motive, or unlawful intent. Enforce `recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd`.\n"
        "Return ONLY a single valid JSON object (no prose outside JSON) matching this EXACT schema:\n"
        "{\n"
        f'  "packet_id": "{manifest["packet_id"]}",\n'
        f'  "lab_channel": "{lab_channel}",\n'
        '  "round_number": 1,\n'
        '  "verdict_label": "DISCREPANCY_CONFIRMED | BENIGN_ACCOUNTING | ENTITY_HOMONYM_MISMATCH | INSUFFICIENT_EVIDENCE",\n'
        '  "recomputed_inflow_usd": "0.00",\n'
        '  "recomputed_outflow_usd": "0.00",\n'
        '  "recomputed_delta_usd": "0.00",\n'
        '  "entity_identity_confidence": 0.95,\n'
        '  "citations": [{"source_type": "FAC_ROW", "locator": "...", "artifact_sha256": "<exact-64-hex-from-manifest>", "excerpt": "..."}],\n'
        '  "harmless_checklist": {\n'
        '    "nicra_ruled_out": true, "nicra_rationale": "...",\n'
        '    "forward_funding_ruled_out": true, "forward_funding_rationale": "...",\n'
        '    "commodities_in_kind_ruled_out": true, "commodities_in_kind_rationale": "...",\n'
        '    "group_exemption_or_fiscal_sponsor_ruled_out": true, "group_exemption_rationale": "..."\n'
        "  },\n"
        '  "summary_note": "[Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ..."\n'
        "}\n\n"
        f"=== BINDER MANIFEST ===\n{json.dumps(manifest, indent=2)}\n\n"
        f"=== ELECTRONIC WORKPAPER BINDER ARTIFACTS ===\n{''.join(docs)}"
    )


def run_big4_engagement_adjudication(
    ein: str,
    *,
    timeout_seconds: float = 240.0,
) -> dict[str, Any]:
    """Build Single-NGO Electronic Workpaper Binder and run 3-lab Big 4 Workprogram blind review -> GAGAS 5-Cs Memo."""
    meta = build_ngo_engagement_binder(ein)
    out_dir = ENGAGEMENTS_DIR / meta["ein"]
    manifest_path = Path(meta["manifest_path"])
    specs = default_three_lab_specs()

    def _run_lab(spec: ACPLabSpec) -> tuple[VerdictJSON, dict[str, Any]]:
        t0 = time.monotonic()
        client = ACPSessionClient(spec, cwd=REPO_ROOT, timeout_seconds=timeout_seconds)
        try:
            client.start()
            prompt = _build_big4_engagement_prompt(manifest_path, spec.lab_channel)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            last_err: Exception | None = None
            usage: dict[str, Any] = {}
            for attempt in range(2):
                cur_p = (
                    prompt
                    if attempt == 0
                    else f"Fix JSON/schema error ({last_err}) and return ONLY valid VerdictJSON with 64-hex artifact_sha256."
                )
                raw, u = client.prompt_text(cur_p)
                usage.update(u)
                try:
                    obj = _extract_json_object(raw)
                    obj["packet_id"] = manifest["packet_id"]
                    obj["lab_channel"] = spec.lab_channel
                    obj["round_number"] = 1
                    verdict = VerdictJSON.model_validate(obj)
                    break
                except Exception as exc:
                    last_err = exc
            else:
                assert last_err is not None
                raise last_err
            (out_dir / f"verdict_{spec.slug}.json").write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return verdict, {
                "lab_channel": spec.lab_channel,
                "active_model": client.active_model,
                "active_effort": client.active_effort,
                "wall_clock_seconds": round(time.monotonic() - t0, 2),
                "usage": usage,
            }
        finally:
            client.close()

    verdicts: list[VerdictJSON] = []
    lab_telemetry: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for v, tm in pool.map(_run_lab, specs):
            verdicts.append(v)
            lab_telemetry[v.lab_channel] = tm

    decision = route_three_lab_verdicts(verdicts)

    # Render GAGAS 5-Cs Engagement Memorandum Markdown
    memo_lines = [
        f"# Single-NGO Big 4 Forensic Engagement Memorandum — `{meta['org_name']}` (EIN `{meta['ein']}`)",
        "",
        f"- **Packet ID:** `{meta['packet_id']}`",
        f"- **Routing Outcome:** `{decision.status}` (`{decision.target_channel}`)",
        f"- **Confirming Labs:** {', '.join(decision.confirming_labs) or 'None'} | **Dissenting Labs:** {', '.join(decision.dissenting_labs) or 'None'}",
        f"- **Arithmetic Verified:** `{decision.arithmetic_verified}` | **990 History:** `{meta['years_of_990_history']}` years | **Schedule R Cluster EINs:** `{len(meta['schedule_r_cluster_eins'])}`",
        f"- **Electronic Workpaper Binder SHA-256:** `{meta['binder_sha256']}`",
        "",
        "## Independent 3-Lab Blind Review (Modules A, B, C — GAGAS 5-Cs)",
    ]
    for v in sorted(verdicts, key=lambda x: x.lab_channel):
        memo_lines.extend(
            [
                f"### {v.lab_channel} (`{v.verdict_label}`)",
                f"- Recomputed Math: Inflow `${v.recomputed_inflow_usd:,.2f}` | Outflow `${v.recomputed_outflow_usd:,.2f}` | Delta `${v.recomputed_delta_usd:,.2f}` | Identity Confidence: `{v.entity_identity_confidence:.2f}`",
                f"- Harmless Accounting Checklist ruled out: NICRA=`{v.harmless_checklist.nicra_ruled_out}`, ForwardFunding=`{v.harmless_checklist.forward_funding_ruled_out}`, Commodities=`{v.harmless_checklist.commodities_in_kind_ruled_out}`, GroupExemption=`{v.harmless_checklist.group_exemption_or_fiscal_sponsor_ruled_out}`",
                f"- **GAGAS 5-Cs Summary:** {v.summary_note}",
                "- **Primary Citations:**",
            ]
        )
        for c in v.citations:
            memo_lines.append(f"  - `[{c.source_type}]` `{c.locator}` (`sha256:{c.artifact_sha256[:12]}...`): {c.excerpt}")
        memo_lines.append("")

    memo_path = out_dir / "gagas_5cs_memorandum.md"
    memo_path.write_text("\n".join(memo_lines) + "\n", encoding="utf-8")

    result = {
        "binder": meta,
        "route_status": decision.status,
        "target_channel": decision.target_channel,
        "confirming_labs": decision.confirming_labs,
        "dissenting_labs": decision.dissenting_labs,
        "arithmetic_verified": decision.arithmetic_verified,
        "memo_path": str(memo_path),
        "lab_telemetry": lab_telemetry,
    }
    (out_dir / "engagement_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-engagement", description="Single-NGO Big 4 Electronic Workpaper Binder")
    parser.add_argument("--ein", required=True, help="9-digit target NGO EIN (with or without hyphen)")
    parser.add_argument("--adjudicate", action="store_true", help="Run 3-lab blind ACP Big 4 Workprogram review")
    parser.add_argument("--no-live-fetch", action="store_true", help="Skip live ProPublica httpx fetch")
    args = parser.parse_args(argv)

    if args.adjudicate:
        res = run_big4_engagement_adjudication(args.ein)
    else:
        res = build_ngo_engagement_binder(args.ein, fetch_live_propublica=not args.no_live_fetch)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
