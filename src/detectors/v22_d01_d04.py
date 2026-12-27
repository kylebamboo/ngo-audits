"""Vein #4 Queue Builder: `d01` Vanishing Field Dollar & `d04` Capacity / `$750K` Notch Bunching.

Materializes the empirically audited Vein #4 blind trio slates into `v22_d01_d04_queue.json`:
  - `d01` (`9` cases = `7` sharp Arm A / Arm B targets + `2` clean negative controls: ACE & Root Capital)
  - `d04` (`12` cases = `10` sharp sub-$15M Single-Audit cliff huggers / overnight spikes / chronic missing FAC
    + `2` clean negative controls: NIBS [FAR contracts] & Sustainable Fishery Advocates [annualized <$750K])
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_d01_d04_queue.json"

D01_SLATE: tuple[dict[str, Any], ...] = (
    {"ein": "382935397", "name": "International Youth Foundation", "arm": "A+B", "is_control": False},
    {"ein": "311726494", "name": "EcoHealth Alliance Inc", "arm": "A+B", "is_control": False},
    {"ein": "980575195", "name": "Building Markets Ltd", "arm": "A", "is_control": False},
    {"ein": "223098727", "name": "Institute for Sustainable Communities", "arm": "A", "is_control": False},
    {"ein": "271703237", "name": "Community Organized Relief Effort (CORE)", "arm": "A+B", "is_control": False},
    {"ein": "363383933", "name": "Center for Victims of Torture", "arm": "B", "is_control": False},
    {"ein": "520848769", "name": "Partners of the Americas", "arm": "A", "is_control": False},
    {"ein": "530196573", "name": "American Council on Education", "arm": "CONTROL_STALE_EXIT", "is_control": True},
    {"ein": "043478123", "name": "Root Capital Inc", "arm": "CONTROL_IMPACT_LENDER", "is_control": True},
)

D04_SLATE: tuple[dict[str, Any], ...] = (
    {"ein": "042593591", "name": "New England Foundation for the Arts", "category": "CHRONIC_MISSING_FAC", "is_control": False},
    {"ein": "133100197", "name": "World Environment Center Inc", "category": "CHRONIC_MISSING_FAC_TINY_STAFF", "is_control": False},
    {"ein": "522272092", "name": "PeacePlayers International", "category": "MISSING_FAC_NOTCH_HUGGER", "is_control": False},
    {"ein": "205917278", "name": "Hollings Center for Intl Dialogue", "category": "TEXTBOOK_750K_CLIFF_HUGGER", "is_control": False},
    {"ein": "272049290", "name": "LAU Health Foundation Inc", "category": "OVERNIGHT_128X_SPIKE_ZERO_PAY", "is_control": False},
    {"ein": "824727734", "name": "ICUDDR", "category": "NEW_STARTUP_MISSING_FAC", "is_control": False},
    {"ein": "650679401", "name": "Grupo de Apoyo a la Democracia", "category": "POST_GRANT_FILING_BLACKOUT", "is_control": False},
    {"ein": "650615598", "name": "CubaNet News Inc", "category": "MULTI_YR_750K_HUGGER_0_FAC", "is_control": False},
    {"ein": "521323610", "name": "Agriculture and Food Systems Institute", "category": "CLIFF_HUGGER_TO_4YR_0_FAC", "is_control": False},
    {"ein": "311726494", "name": "EcoHealth Alliance Inc", "category": "CROSS_VEIN_MISSING_FY24_FAC", "is_control": False},
    {"ein": "521107937", "name": "National Institute of Building Sciences", "category": "CONTROL_FAR_CONTRACTS_EXEMPT", "is_control": True},
    {"ein": "571169538", "name": "Sustainable Fishery Advocates", "category": "CONTROL_SUB_750K_ANNUALIZED", "is_control": True},
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def materialize_v22_d01_d04_queues(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_json: Path = QUEUE_JSON_PATH,
) -> dict[str, Any]:
    """Hydrate verified summary metrics for the 9-case `d01` slate and 12-case `d04` slate."""
    irs_c_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    irs_f_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_f.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")
    norm_dir = parquet_root / "normalized"

    d01_queue: list[dict[str, Any]] = []
    d04_queue: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        for spec in D01_SLATE:
            ein = spec["ein"]
            c_row = conn.execute(
                f"""
                WITH yr AS (
                    SELECT tax_year,
                           MAX(COALESCE(total_expenses_part_ix, 0.0)) AS exp,
                           MAX(COALESCE(mgmt_general_expenses, 0.0)) AS mgmt,
                           MAX(COALESCE(other_fees_part_ix_11g, 0.0)) AS f11g,
                           MAX(COALESCE(govt_grants_part_viii_1e, 0.0)) AS g1e
                    FROM read_parquet('{irs_c_glob}', union_by_name=true)
                    WHERE ein = ? AND tax_year >= 2009
                    GROUP BY 1
                )
                SELECT
                    COUNT(*),
                    COALESCE(AVG(CASE WHEN tax_year >= 2019 AND exp > 0 THEN exp END), AVG(CASE WHEN exp > 0 THEN exp END), 0.0) AS post_asu_mean_exp,
                    COALESCE(MAX(CASE WHEN tax_year >= 2019 AND exp > 0 THEN mgmt * 100.0 / exp END), 0.0) AS peak_post_mgmt_pct,
                    COALESCE(MIN(CASE WHEN tax_year < 2019 AND exp > 0 THEN mgmt * 100.0 / exp END), 0.0) AS min_pre_mgmt_pct,
                    COALESCE(ARG_MAX(g1e, tax_year), 0.0) AS latest_g1e
                FROM yr
                """,
                [ein],
            ).fetchone()
            sf_row = conn.execute(
                f"""
                SELECT COALESCE(SUM(CASE WHEN tax_year >= 2019 THEN COALESCE(amount_usd, 0.0) ELSE 0.0 END), 0.0),
                       COUNT(DISTINCT CASE WHEN tax_year >= 2019 THEN tax_year END)
                FROM read_parquet('{irs_f_glob}', union_by_name=true)
                WHERE ein = ?
                """,
                [ein],
            ).fetchone()
            d01_queue.append(
                {
                    "ein": ein,
                    "org_name": spec["name"],
                    "arm": spec["arm"],
                    "is_negative_control": bool(spec["is_control"]),
                    "fenced_local": False,
                    "n_990_years": int(c_row[0] or 0),
                    "post_asu_mean_exp_usd": round(float(c_row[1] or 0.0), 2),
                    "min_pre_asu_mgmt_pct": round(float(c_row[3] or 0.0), 1),
                    "peak_post_asu_mgmt_pct": round(float(c_row[2] or 0.0), 1),
                    "latest_govt_1e_usd": round(float(c_row[4] or 0.0), 2),
                    "post_2019_sched_f_sum_usd": round(float(sf_row[0] or 0.0), 2),
                    "post_2019_sched_f_years": int(sf_row[1] or 0),
                }
            )

        for spec in D04_SLATE:
            ein = spec["ein"]
            c_row = conn.execute(
                f"""
                WITH yr AS (
                    SELECT tax_year,
                           MAX(COALESCE(total_revenue, 0.0)) AS rev,
                           MAX(COALESCE(govt_grants_part_viii_1e, 0.0)) AS g1e
                    FROM read_parquet('{irs_c_glob}', union_by_name=true)
                    WHERE ein = ? AND tax_year BETWEEN 2016 AND 2025
                    GROUP BY 1
                )
                SELECT
                    COUNT(*),
                    COALESCE(MAX(g1e), 0.0) AS peak_g1e,
                    SUM(CASE WHEN g1e >= 750000 THEN 1 ELSE 0 END) AS yrs_over_750k,
                    SUM(CASE WHEN g1e BETWEEN 680000 AND 749999 THEN 1 ELSE 0 END) AS yrs_cliff_hug
                FROM yr
                """,
                [ein],
            ).fetchone()
            fac_r = conn.execute(
                f"""
                SELECT COUNT(DISTINCT TRY_CAST(audit_year AS INTEGER)),
                       MAX(TRY_CAST(audit_year AS INTEGER))
                FROM read_parquet('{fac_p}')
                WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
                  AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2016 AND 2025
                """,
                [ein],
            ).fetchone()
            awd_r = conn.execute(
                f"""
                WITH u AS (
                    SELECT DISTINCT UPPER(TRIM(uei)) AS uei
                    FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
                    WHERE ein = ? AND uei IS NOT NULL AND TRIM(uei) != ''
                ),
                all_a AS (
                    SELECT generated_unique_award_id, COALESCE(net_obligated, 0.0) AS ob
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN (SELECT uei FROM u)
                    UNION ALL
                    SELECT generated_unique_award_id, COALESCE(net_obligated, 0.0) AS ob
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN (SELECT uei FROM u)
                )
                SELECT
                    COALESCE(SUM(CASE WHEN generated_unique_award_id LIKE 'ASST_%' THEN ob ELSE 0.0 END), 0.0),
                    COALESCE(SUM(CASE WHEN generated_unique_award_id LIKE 'CONT_%' THEN ob ELSE 0.0 END), 0.0)
                FROM all_a
                """,
                [ein],
            ).fetchone()
            d04_queue.append(
                {
                    "ein": ein,
                    "org_name": spec["name"],
                    "category": spec["category"],
                    "is_negative_control": bool(spec["is_control"]),
                    "fenced_local": False,
                    "n_990_years_16_25": int(c_row[0] or 0),
                    "peak_govt_1e_usd": round(float(c_row[1] or 0.0), 2),
                    "years_over_750k_1e": int(c_row[2] or 0),
                    "years_cliff_hug_680k_749k": int(c_row[3] or 0),
                    "fac_years_16_25": int(fac_r[0] or 0),
                    "latest_fac_year": int(fac_r[1]) if fac_r[1] is not None else None,
                    "asst_oblig_usd": round(float(awd_r[0] or 0.0), 2),
                    "cont_oblig_usd": round(float(awd_r[1] or 0.0), 2),
                }
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "d01_count": len(d01_queue),
        "d04_count": len(d04_queue),
        "d01_queue": d01_queue,
        "d04_queue": d04_queue,
    }
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = materialize_v22_d01_d04_queues()
    print(f"Vein #4 d01 ({res['d01_count']}) + d04 ({res['d04_count']}) materialized:")
    for r in res["d01_queue"]:
        tag = " [CTRL]" if r["is_negative_control"] else ""
        print(f"  [D01] {r['ein']} | {r['org_name'][:34]:34s} | exp=${r['post_asu_mean_exp_usd']/1e6:5.1f}M | mgmt {r['min_pre_asu_mgmt_pct']:4.1f}%->{r['peak_post_asu_mgmt_pct']:5.1f}%{tag}")
    for r in res["d04_queue"]:
        tag = " [CTRL]" if r["is_negative_control"] else ""
        print(f"  [D04] {r['ein']} | {r['org_name'][:34]:34s} | >750k={r['years_over_750k_1e']}y hug={r['years_cliff_hug_680k_749k']}y fac={r['fac_years_16_25']}y | asst=${r['asst_oblig_usd']/1e6:5.2f}M cont=${r['cont_oblig_usd']/1e6:5.2f}M{tag}")
