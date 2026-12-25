"""Read-only DuckDB analytical query layer powering the 4-pane forensic workbench."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def get_macro_overview(*, parquet_root: Path = PARQUET_DIR, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Return cross-ledger macro series (FY2001-2026), M3 detector gate status, and M4 dossier summary."""
    norm_dir = parquet_root / "normalized"
    rec_path = norm_dir / "cross_ledger_reconciliation_summary.parquet"
    reconcile_rows: list[dict[str, Any]] = []
    if rec_path.exists():
        with memory_duckdb() as conn:
            cur = conn.execute(
                f"""
                SELECT
                    fiscal_year,
                    CAST(fa_usaid_obligations_usd AS DOUBLE) AS fa_oblig_usd,
                    CAST(fa_usaid_disbursements_usd AS DOUBLE) AS fa_disb_usd,
                    CAST(usasp_usaid_obligations_usd AS DOUBLE) AS usasp_oblig_usd,
                    CAST(usasp_usaid_reported_outlays_usd AS DOUBLE) AS usasp_outlay_usd,
                    CAST(fac_usaid_98_expended_usd AS DOUBLE) AS fac_98_usd,
                    CAST(doge_usaid_state_claimed_savings_usd AS DOUBLE) AS doge_savings_usd,
                    CAST(fa_vs_usasp_obligations_gap_usd AS DOUBLE) AS fa_minus_usasp_oblig_usd
                FROM read_parquet('{_esc(rec_path)}')
                ORDER BY fiscal_year ASC
                """
            )
            cols = [d[0] for d in cur.description]
            reconcile_rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    val_path = parquet_root / "detector_leads" / "validation_summary.json"
    m3_summary = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else {"detectors": []}

    m4_path = artifacts_root / "dossiers" / "dry_run_adjudication_report.json"
    m4_summary = json.loads(m4_path.read_text(encoding="utf-8")) if m4_path.exists() else {}

    stage1c_dir = parquet_root / "stage1c"
    stage1c_files = sorted(p.name for p in stage1c_dir.glob("*.parquet")) if stage1c_dir.exists() else []

    return {
        "reconciliation_by_year": reconcile_rows,
        "totals": {
            "fa_oblig_bn": round(sum(r["fa_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
            "fa_disb_bn": round(sum(r["fa_disb_usd"] for r in reconcile_rows) / 1e9, 2),
            "usasp_oblig_bn": round(sum(r["usasp_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
            "usasp_outlay_bn": round(sum(r["usasp_outlay_usd"] for r in reconcile_rows) / 1e9, 2),
            "fac_98_bn": round(sum(r["fac_98_usd"] for r in reconcile_rows) / 1e9, 2),
            "doge_savings_bn": round(sum(r["doge_savings_usd"] for r in reconcile_rows) / 1e9, 2),
            "fa_vs_usasp_gap_bn": round(sum(r["fa_minus_usasp_oblig_usd"] for r in reconcile_rows) / 1e9, 2),
        },
        "m3_detectors": m3_summary.get("detectors", []),
        "m4_adjudication": m4_summary,
        "stage1c_tables": stage1c_files,
    }


def search_entities(query: str, *, limit: int = 25, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Search crosswalk + IRS EO BMF by EIN, UEI, or normalized organization name."""
    q = query.strip()
    if not q:
        return []
    digits = re.sub(r"[^0-9]", "", q)
    pat = f"%{q.upper()}%"
    norm_dir = parquet_root / "normalized"
    cw_p = norm_dir / "entity_crosswalk.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    out: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        if cw_p.exists():
            rows = conn.execute(
                f"""
                SELECT canonical_entity_id, ein, uei, canonical_name_norm, entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE (? <> '' AND ein = ?)
                   OR upper(COALESCE(uei, '')) = upper(?)
                   OR upper(COALESCE(canonical_name_norm, '')) LIKE ?
                ORDER BY CASE WHEN entity_class = 'US_501C3' THEN 0 ELSE 1 END, canonical_name_norm
                LIMIT ?
                """,
                [digits, digits, q, pat, limit],
            ).fetchall()
            for r in rows:
                out.append(
                    {
                        "source": "entity_crosswalk",
                        "canonical_entity_id": r[0],
                        "ein": r[1],
                        "uei": r[2],
                        "name": r[3],
                        "entity_class": r[4],
                    }
                )
        if len(out) < limit and bmf_p.exists():
            seen_eins = {x["ein"] for x in out if x.get("ein")}
            rows = conn.execute(
                f"""
                SELECT ein, org_name, state, ntee_code, bmf_revenue_amt
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE (? <> '' AND ein = ?)
                   OR upper(COALESCE(name_norm, '')) LIKE ?
                ORDER BY bmf_revenue_amt DESC NULLS LAST
                LIMIT ?
                """,
                [digits, digits, pat, limit],
            ).fetchall()
            for r in rows:
                if r[0] in seen_eins:
                    continue
                out.append(
                    {
                        "source": "irs_eo_bmf",
                        "canonical_entity_id": None,
                        "ein": r[0],
                        "uei": None,
                        "name": r[1],
                        "entity_class": f"NTEE:{r[3] or 'UNK'} ({r[2] or ''})",
                    }
                )
    return out[:limit]


def get_detector_leads(
    detector_id: str,
    *,
    limit: int = 100,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Return top leads for one M3-passing detector."""
    leads_dir = parquet_root / "detector_leads"
    safe = re.sub(r"[^a-zA-Z0-9_]", "", detector_id)
    fp = leads_dir / f"{safe}_leads.parquet"
    if not fp.exists():
        fp = leads_dir / f"{safe}.parquet"
    if not fp.exists():
        return []
    with memory_duckdb() as conn:
        cur = conn.execute(
            f"""
            SELECT detector_id, canonical_entity_id, ein, uei, award_identifier,
                   fiscal_year, constant_dollars, score, status_flag, evidence_json
            FROM read_parquet('{_esc(fp)}')
            ORDER BY constant_dollars DESC NULLS LAST, score DESC NULLS LAST
            LIMIT ?
            """,
            [limit],
        )
        cols = [d[0] for d in cur.description]
        rows = []
        for r in cur.fetchall():
            d = dict(zip(cols, r, strict=True))
            try:
                d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
            except Exception:
                d["evidence"] = {}
            rows.append(d)
        return rows


def get_ngo_capture_curve(ein: str, *, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Return 40-year overhead drift & foreign pass-through curve for a target EIN."""
    clean = re.sub(r"[^0-9]", "", ein)
    if len(clean) != 9:
        return {"ein": clean, "org_name": None, "series": []}

    core_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    bmf_p = parquet_root / "irs_eo_bmf.parquet"
    org_name = clean
    with memory_duckdb() as conn:
        if bmf_p.exists():
            row = conn.execute(f"SELECT org_name FROM read_parquet('{_esc(bmf_p)}') WHERE ein = ? LIMIT 1", [clean]).fetchone()
            if row and row[0]:
                org_name = str(row[0])
        rows = conn.execute(
            f"""
            SELECT
                tax_year,
                MAX(total_revenue) AS total_revenue,
                MAX(govt_grants_part_viii_1e) AS govt_grants_1e,
                MAX(total_expenses_part_ix) AS total_expenses,
                MAX(mgmt_general_expenses) AS mgmt_general,
                MAX(other_fees_part_ix_11g) AS fees_11g,
                MAX(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0))) AS sched_f_outlays
            FROM read_parquet('{core_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year IS NOT NULL
            GROUP BY tax_year
            ORDER BY tax_year ASC
            """,
            [clean],
        ).fetchall()

    series = []
    for yr, rev, gov, exp, mgmt, f11g, sf in rows:
        rev_f, gov_f, exp_f = float(rev or 0.0), float(gov or 0.0), float(exp or 0.0)
        mgmt_f, f11g_f, sf_f = float(mgmt or 0.0), float(f11g or 0.0), float(sf or 0.0)
        series.append(
            {
                "tax_year": int(yr),
                "total_revenue": rev_f,
                "govt_grants_1e": gov_f,
                "total_expenses": exp_f,
                "sched_f_outlays": sf_f,
                "overhead_plus_11g_pct": round(100.0 * (mgmt_f + f11g_f) / exp_f, 2) if exp_f > 0 else None,
                "sched_f_foreign_pct": round(100.0 * sf_f / exp_f, 2) if exp_f > 0 else None,
                "govt_dependency_pct": round(100.0 * gov_f / rev_f, 2) if rev_f > 0 else None,
            }
        )
    return {"ein": clean, "org_name": org_name, "series": series}


def get_entity_graph(identifier: str, *, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Build Cytoscape.js nodes & edges for an EIN or UEI (Agencies -> Awards -> NGO -> Sched R / Sched I / Part VII)."""
    ident = identifier.strip()
    digits = re.sub(r"[^0-9]", "", ident)
    is_ein = len(digits) == 9
    norm_dir = parquet_root / "normalized"

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def add_node(nid: str, label: str, kind: str, meta: dict[str, Any] | None = None) -> None:
        if nid not in nodes:
            nodes[nid] = {"data": {"id": nid, "label": label, "kind": kind, **(meta or {})}}

    def add_edge(src: str, dst: str, label: str, kind: str, amount: float | None = None) -> None:
        edges.append(
            {
                "data": {
                    "id": f"{src}->{dst}:{kind}:{len(edges)}",
                    "source": src,
                    "target": dst,
                    "label": label,
                    "kind": kind,
                    "amount": amount,
                }
            }
        )

    ueis: set[str] = set()
    ein: str | None = digits if is_ein else None
    center_label = ident

    with memory_duckdb() as conn:
        cw_p = norm_dir / "entity_crosswalk.parquet"
        if cw_p.exists():
            if is_ein:
                rows = conn.execute(
                    f"SELECT ein, uei, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE ein = ?",
                    [digits],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT ein, uei, canonical_name_norm, entity_class FROM read_parquet('{_esc(cw_p)}') WHERE upper(uei) = upper(?)",
                    [ident],
                ).fetchall()
            for r_ein, r_uei, r_name, _r_cls in rows:
                if r_ein:
                    ein = str(r_ein)
                if r_uei:
                    ueis.add(str(r_uei))
                if r_name:
                    center_label = str(r_name)
        if not is_ein:
            ueis.add(ident.upper())

        center_id = f"ENT:{ein or ident.upper()}"
        add_node(center_id, center_label, "target_entity", {"ein": ein, "ueis": sorted(ueis)})

        # Federal prime awards -> target entity
        if ueis and (norm_dir / "awards_standalone.parquet").exists():
            ph = ",".join(["?"] * len(ueis))
            ul = sorted(ueis)
            awds = conn.execute(
                f"""
                SELECT awarding_agency_code, COUNT(*) AS cnt, SUM(CAST(net_obligated_const_2026 AS DOUBLE)) AS tot
                FROM (
                    SELECT awarding_agency_code, recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    UNION ALL
                    SELECT awarding_agency_code, recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                )
                WHERE recipient_uei IN ({ph})
                GROUP BY 1
                """,
                ul,
            ).fetchall()
            ag_names = {"072": "USAID (072)", "019": "State Dept (019)", "077": "DFC (077)"}
            for ag, cnt, tot in awds:
                aid = f"AG:{ag}"
                add_node(aid, ag_names.get(str(ag), f"Agency {ag}"), "agency")
                add_edge(aid, center_id, f"${(tot or 0)/1e6:.1f}M ({cnt} awards)", "federal_prime", float(tot or 0))

        # Schedule R sister orgs, Schedule I domestic subgrants, and top Part VII officers
        if ein:
            sr_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
            if sr_files:
                sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
                srows = conn.execute(
                    f"""
                    SELECT DISTINCT related_ein, related_org_name, schedule_r_part
                    FROM read_parquet('{sr_glob}', union_by_name=true)
                    WHERE ein = ? AND related_org_name IS NOT NULL
                    LIMIT 12
                    """,
                    [ein],
                ).fetchall()
                for rein, rname, part in srows:
                    rid = f"SR:{rein or rname[:18]}"
                    add_node(rid, str(rname)[:36], "schedule_r_affiliate", {"ein": rein})
                    add_edge(center_id, rid, f"Sched R ({part})", "schedule_r")

            si_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_i.parquet"))
            if si_files:
                si_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet")
                irows = conn.execute(
                    f"""
                    SELECT recipient_ein, MAX(nm) AS nm, SUM(yr_tot) AS tot
                    FROM (
                        SELECT recipient_ein, tax_year, MAX(nm) AS nm, MAX(filing_tot) AS yr_tot
                        FROM (
                            SELECT recipient_ein, tax_year, year, COALESCE(object_id, '') AS object_id,
                                   MAX(recipient_name_norm) AS nm, SUM(COALESCE(cash_grant_amt, 0.0)) AS filing_tot
                            FROM read_parquet('{si_glob}', union_by_name=true)
                            WHERE ein = ? AND cash_grant_amt > 50000
                            GROUP BY recipient_ein, tax_year, year, COALESCE(object_id, '')
                        )
                        GROUP BY recipient_ein, tax_year
                    )
                    GROUP BY recipient_ein
                    ORDER BY tot DESC
                    LIMIT 10
                    """,
                    [ein],
                ).fetchall()
                for rein, rname, tot in irows:
                    sid = f"SI:{rein or str(rname)[:18]}"
                    add_node(sid, str(rname or rein)[:34], "subgrantee", {"ein": rein})
                    add_edge(center_id, sid, f"${float(tot)/1e6:.2f}M", "schedule_i_grant", float(tot))

            p7_files = list((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
            if p7_files:
                p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
                prows = conn.execute(
                    f"""
                    SELECT person_name_norm, MAX(title) AS title, MAX(reportable_comp_org) AS comp
                    FROM read_parquet('{p7_glob}', union_by_name=true)
                    WHERE ein = ? AND person_name_norm IS NOT NULL
                    GROUP BY person_name_norm
                    ORDER BY comp DESC NULLS LAST
                    LIMIT 8
                    """,
                    [ein],
                ).fetchall()
                for pname, title, comp in prows:
                    pid = f"OFF:{pname}"
                    add_node(pid, str(pname)[:30], "officer", {"title": title, "comp": comp})
                    add_edge(pid, center_id, f"${float(comp or 0)/1e3:.0f}k", "officer_role")

    return {"elements": list(nodes.values()) + edges, "ein": ein, "ueis": sorted(ueis), "label": center_label}


def get_dossiers_and_engagements(*, artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """List verified #ngo-usaid-dossiers, #ngo-usaid-cross-exam, #ngo-usaid-detector-prs, and Big 4 Engagement Memoranda."""
    dossiers: list[dict[str, Any]] = []
    d_dir = artifacts_root / "dossiers"
    if d_dir.exists():
        for md in sorted(d_dir.glob("*.md")):
            pid = md.stem
            j_path = d_dir / f"{pid}.json"
            meta = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else {}
            mermaid = (
                f"flowchart LR\n"
                f'  PKT["Packet {pid[:8]}"] --> CODEX["#ngo-usaid-codex\\ngpt-6.2-sol high"]\n'
                f'  PKT --> NEON["#ngo-usaid-neon\\ngemini-4-neon-high"]\n'
                f'  PKT --> DS["#ngo-usaid-deepseek\\ndeepseek-flash"]\n'
                f'  CODEX --> DOS["#ngo-usaid-dossiers\\n{meta.get("category", "VERIFIED")}"]\n'
                f'  NEON --> DOS\n'
                f'  DS --> DOS\n'
            )
            dossiers.append(
                {
                    "packet_id": pid,
                    "category": meta.get("category", "VERIFIED"),
                    "confirming_labs": meta.get("confirming_labs", []),
                    "markdown": md.read_text(encoding="utf-8"),
                    "mermaid": mermaid,
                }
            )

    engagements: list[dict[str, Any]] = []
    e_dir = artifacts_root / "engagements"
    if e_dir.exists():
        for sub in sorted(e_dir.iterdir()):
            if not sub.is_dir():
                continue
            memo = sub / "gagas_5cs_memorandum.md"
            res_p = sub / "engagement_result.json"
            b_p = sub / "binder_manifest.json"
            engagements.append(
                {
                    "ein": sub.name,
                    "has_memorandum": memo.exists(),
                    "memorandum_markdown": memo.read_text(encoding="utf-8") if memo.exists() else None,
                    "result": json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else None,
                    "manifest": json.loads(b_p.read_text(encoding="utf-8")) if b_p.exists() else None,
                }
            )

    r2_path = artifacts_root / "cross_exam" / "round2_eqcr_report.json"
    cross_exam = json.loads(r2_path.read_text(encoding="utf-8")) if r2_path.exists() else {}

    return {"dossiers": dossiers, "engagements": engagements, "cross_exam_round2": cross_exam}


def get_poi_summary(*, parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Return local Stage 1C Wikipedia/Wikidata Person-of-Interest graph summary (5 U.S.C. § 13107(c) fenced)."""
    p = parquet_root / "stage1c" / "poi_graph_summary.json"
    if not p.exists():
        return {"available": False, "nodes_total": 0, "edges_total": 0, "paths_total": 0}
    data = json.loads(p.read_text(encoding="utf-8"))
    data.pop("files", None)
    return {"available": True, **data}


def search_poi_nodes(query: str, *, limit: int = 25, parquet_root: Path = PARQUET_DIR) -> list[dict[str, Any]]:
    """Search local POI graph nodes by name, Wikidata QID, or Wikipedia title."""
    q = query.strip()
    nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    if not q or not nodes_p.exists():
        return []
    pat = f"%{q.upper()}%"
    with memory_duckdb() as conn:
        rows = conn.execute(
            f"""
            SELECT node_id, node_type, wikidata_qid, name_raw, birth_year,
                   wikipedia_title, wikipedia_url, seed_sources_csv, usaid_exposure_const_2026
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE upper(node_id) = upper(?)
               OR upper(COALESCE(wikidata_qid, '')) = upper(?)
               OR upper(name_norm) LIKE ?
               OR upper(COALESCE(wikipedia_title, '')) LIKE ?
            ORDER BY CASE WHEN node_type = 'PERSON' THEN 0 ELSE 1 END,
                     usaid_exposure_const_2026 DESC NULLS LAST,
                     name_raw ASC
            LIMIT ?
            """,
            [q, q, pat, pat, limit],
        ).fetchall()
    return [
        {
            "node_id": r[0],
            "node_type": r[1],
            "wikidata_qid": r[2],
            "name": r[3],
            "birth_year": r[4],
            "wikipedia_title": r[5],
            "wikipedia_url": r[6],
            "seed_sources": r[7],
            "usaid_exposure_const_2026": float(r[8] or 0.0),
        }
        for r in rows
    ]


def get_poi_paths(
    *,
    path_type: str | None = None,
    limit: int = 100,
    parquet_root: Path = PARQUET_DIR,
) -> list[dict[str, Any]]:
    """Return top multi-hop revolving-door and kinship paths ranked by operational triage score.

    Prioritizes: (a) dated temporal overlap over UNDATED_WIKI_EDGE, (b) compensated roles (Part VII > $0)
    over unpaid board trustees, (c) inverse NGO hub degree so operational loops beat mega-think-tank boards.
    """
    paths_p = parquet_root / "stage1c" / "poi_revolving_door_paths.parquet"
    if not paths_p.exists():
        return []
    where = "WHERE p.path_type = ?" if path_type else ""
    params: list[Any] = [path_type, limit] if path_type else [limit]
    with memory_duckdb() as conn:
        cur = conn.execute(
            f"""
            WITH raw_p AS (
                SELECT path_id, path_type, hop_count, person_a_id, person_a_name,
                       person_b_id, person_b_name, relation_chain, org_id, org_name,
                       ein, usaid_exposure_const_2026, compensation_usd, provenance_json
                FROM read_parquet('{_esc(paths_p)}')
            ),
            hub_deg AS (
                SELECT org_id, COUNT(*) AS org_hub_degree
                FROM raw_p
                GROUP BY org_id
            )
            SELECT
                p.path_id, p.path_type, p.hop_count, p.person_a_id, p.person_a_name,
                p.person_b_id, p.person_b_name, p.relation_chain, p.org_id, p.org_name,
                p.ein, p.usaid_exposure_const_2026, p.compensation_usd, p.provenance_json,
                COALESCE(h.org_hub_degree, 1) AS org_hub_degree,
                CASE
                    WHEN COALESCE(p.provenance_json, '') LIKE '%[null, null]%' THEN 'UNDATED_WIKI_EDGE'
                    ELSE 'DATED_EDGE'
                END AS temporal_status,
                ROUND(
                    (CASE WHEN p.path_type LIKE 'KINSHIP%' THEN 2.0 ELSE 1.0 END)
                    * (CASE WHEN COALESCE(p.compensation_usd, 0.0) > 0 THEN 3.0 ELSE 1.0 END)
                    * (CASE WHEN COALESCE(p.provenance_json, '') LIKE '%[null, null]%' THEN 0.5 ELSE 1.5 END)
                    * (1.0 / SQRT(CAST(GREATEST(COALESCE(h.org_hub_degree, 1), 1) AS DOUBLE)))
                    * LOG10(GREATEST(COALESCE(p.usaid_exposure_const_2026, 1.0), 10.0)),
                    4
                ) AS operational_triage_score
            FROM raw_p p
            LEFT JOIN hub_deg h ON p.org_id = h.org_id
            {where}
            ORDER BY operational_triage_score DESC NULLS LAST, p.compensation_usd DESC NULLS LAST, p.usaid_exposure_const_2026 DESC NULLS LAST
            LIMIT ?
            """,
            params,
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def get_poi_ego_graph(
    node_id: str,
    *,
    hops: int = 2,
    max_edges: int = 80,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Return a Cytoscape-ready 1- or 2-hop ego graph centered on one POI node (person, org, or committee)."""
    nodes_p = parquet_root / "stage1c" / "poi_nodes.parquet"
    edges_p = parquet_root / "stage1c" / "poi_edges.parquet"
    if not (nodes_p.exists() and edges_p.exists()):
        return {"elements": [], "center_id": node_id, "label": node_id}

    with memory_duckdb() as conn:
        # Resolve free-text name or bare QID to exact node_id if needed
        target_row = conn.execute(
            f"""
            SELECT node_id, name_raw, wikipedia_url, node_type
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id = ?
               OR upper(COALESCE(wikidata_qid, '')) = upper(?)
               OR upper(name_norm) LIKE ?
            ORDER BY CASE WHEN node_id = ? THEN 0 WHEN upper(COALESCE(wikidata_qid,'')) = upper(?) THEN 1 ELSE 2 END,
                     CASE WHEN node_type = 'PERSON' THEN 0 ELSE 1 END
            LIMIT 1
            """,
            [node_id, node_id, f"%{node_id.upper()}%", node_id, node_id],
        ).fetchone()
        if not target_row:
            return {"elements": [], "center_id": node_id, "label": node_id}
        center_id, center_label, center_wiki, _center_type = target_row

        hop1 = conn.execute(
            f"""
            SELECT src_id, dst_id, relation_type, source_ledger, start_year, end_year, compensation_usd, provenance_url
            FROM read_parquet('{_esc(edges_p)}')
            WHERE src_id = ? OR dst_id = ?
            ORDER BY compensation_usd DESC NULLS LAST, relation_type ASC, src_id ASC, dst_id ASC
            LIMIT ?
            """,
            [center_id, center_id, max_edges],
        ).fetchall()

        all_edges = list(hop1)
        frontier = {r[0] for r in hop1} | {r[1] for r in hop1}
        frontier.discard(center_id)

        if hops >= 2 and frontier and len(all_edges) < max_edges:
            ph = ",".join(["?"] * len(frontier))
            hop2 = conn.execute(
                f"""
                SELECT src_id, dst_id, relation_type, source_ledger, start_year, end_year, compensation_usd, provenance_url
                FROM read_parquet('{_esc(edges_p)}')
                WHERE (src_id IN ({ph}) OR dst_id IN ({ph}))
                  AND relation_type IN (
                      'SPOUSE','CHILD','SIBLING','FATHER','MOTHER','RELATIVE','EMPLOYER','MEMBER_OF',
                      'OVERSIGHT_MEMBER_OF','OPM_PLUM_APPOINTEE',
                      'IRS990_PART7:PAID_COMPENSATION','IRS990_PART7:BOARD_TRUSTEE_UNPAID'
                  )
                ORDER BY compensation_usd DESC NULLS LAST, relation_type ASC, src_id ASC, dst_id ASC
                LIMIT ?
                """,
                list(frontier) + list(frontier) + [max_edges - len(all_edges)],
            ).fetchall()
            all_edges.extend(hop2)

        node_ids = {center_id} | {r[0] for r in all_edges} | {r[1] for r in all_edges}
        ph_n = ",".join(["?"] * len(node_ids))
        nrows = conn.execute(
            f"""
            SELECT node_id, node_type, name_raw, wikidata_qid, wikipedia_url, seed_sources_csv, usaid_exposure_const_2026
            FROM read_parquet('{_esc(nodes_p)}')
            WHERE node_id IN ({ph_n})
            """,
            list(node_ids),
        ).fetchall()

    kind_map = {
        "PERSON": "poi_person",
        "ORG": "poi_org",
        "COMMITTEE": "agency",
        "AGENCY": "agency",
        "UNIVERSITY": "schedule_r_affiliate",
        "POSITION": "subgrantee",
        "POLITICAL_PARTY": "officer",
    }
    cy_nodes = [
        {
            "data": {
                "id": r[0],
                "label": str(r[2])[:34],
                "kind": "target_entity" if r[0] == center_id else kind_map.get(str(r[1]), "poi_person"),
                "node_type": r[1],
                "wikidata_qid": r[3],
                "wikipedia_url": r[4],
                "seed_sources": r[5],
                "usaid_exposure_const_2026": float(r[6] or 0.0),
            }
        }
        for r in nrows
    ]
    seen_e: set[tuple[str, str, str]] = set()
    cy_edges = []
    for src, dst, rel, src_led, syr, eyr, comp, purl in all_edges:
        k = (src, dst, rel)
        if k in seen_e:
            continue
        seen_e.add(k)
        lbl = f"{rel}" + (f" (${comp/1e3:.0f}k)" if comp and comp > 0 else "")
        cy_edges.append(
            {
                "data": {
                    "id": f"{src}->{dst}:{rel}",
                    "source": src,
                    "target": dst,
                    "label": lbl,
                    "source_ledger": src_led,
                    "years": [syr, eyr],
                    "provenance_url": purl,
                }
            }
        )
    return {
        "elements": cy_nodes + cy_edges,
        "center_id": center_id,
        "label": center_label,
        "wikipedia_url": center_wiki,
    }
