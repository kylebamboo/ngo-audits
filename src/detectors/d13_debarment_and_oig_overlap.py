"""Vein #5 Detector: `d13` Debarment, Exclusion & Multilateral Sanction Overlap (`v22_d13_debarment_queue.json`).

Cross-checks 248,900+ public exclusion records (`data/parquet/exclusions/`) against USAID (`072`),
State (`019`), and DFC (`077`) prime transactions (`usaspending_prime`) and FSRS sub-awards
(`usaspending_subawards`) with strict identity & timing guards:
  - Tier-1 identity lock: Exact 12-character SAM UEI match (zero name-homonym false positives).
  - World Bank multilateral debarment lock: Exact normalized org name + Country code match.
  - Strict transaction-level separation of lawful post-exclusion negative de-obligations / closeout
    modifications (`action_type_code IN ('E','F','K','N','X')` or `obligation <= 0`) vs. genuine
    post-exclusion positive obligations (`> $10,000`).
  - Detects coordinated multi-UEI debarment rings (same excluding authority + same start date).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_d13_debarment_queue.json"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def materialize_v22_d13_queue(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_json: Path = QUEUE_JSON_PATH,
) -> dict[str, Any]:
    """Run deterministic Tier-1 UEI & Country-Locked World Bank debarment overlap audit."""
    excl_dir = parquet_root / "exclusions"
    sam_p = _esc(excl_dir / "sam_exclusions.parquet")
    wb_p = _esc(excl_dir / "worldbank_debarred.parquet")
    prime_glob = _esc(parquet_root / "usaspending_prime" / "decade=*" / "fy=*" / "*.parquet")
    sub_glob = _esc(parquet_root / "usaspending_subawards" / "fy=*" / "*.parquet")
    cw_p = _esc(parquet_root / "normalized" / "entity_crosswalk.parquet")

    with memory_duckdb() as conn:
        # 1. Tier-1 Exact UEI SAM Exclusions x Prime (072/019/077) + FSRS Subawards
        t1_rows = conn.execute(
            f"""
            WITH sam_uei AS (
                SELECT UPPER(TRIM(uei)) AS uei,
                       MIN(start_date) AS excl_start,
                       MAX(end_date) AS excl_end,
                       ARG_MIN(name, start_date) AS sam_name,
                       ARG_MIN(authority, start_date) AS authority,
                       ARG_MIN(reason, start_date) AS reason,
                       BOOL_OR(is_active) AS is_active
                FROM read_parquet('{sam_p}')
                WHERE uei IS NOT NULL AND LENGTH(TRIM(uei)) = 12 AND start_date IS NOT NULL
                GROUP BY 1
            ),
            prime_agg AS (
                SELECT UPPER(TRIM(recipient_uei)) AS uei,
                       COUNT(DISTINCT generated_unique_award_id) AS prime_award_cnt,
                       COUNT(*) AS prime_tx_cnt,
                       SUM(COALESCE(federal_action_obligation, 0.0)) AS career_prime_ob_usd,
                       MIN(CAST(action_date AS VARCHAR)) AS first_prime_date,
                       MAX(CAST(action_date AS VARCHAR)) AS last_prime_date,
                       MAX(CASE WHEN COALESCE(federal_action_obligation, 0.0) > 1000 THEN CAST(action_date AS VARCHAR) END) AS last_pos_prime_date
                FROM read_parquet('{prime_glob}', union_by_name=true)
                WHERE recipient_uei IS NOT NULL AND awarding_agency_code IN ('072', '019', '077')
                GROUP BY 1
            ),
            prime_post AS (
                SELECT s.uei,
                       SUM(CASE WHEN CAST(p.action_date AS VARCHAR) >= s.excl_start THEN 1 ELSE 0 END) AS post_tx_cnt,
                       SUM(CASE WHEN CAST(p.action_date AS VARCHAR) >= s.excl_start
                                     AND COALESCE(p.federal_action_obligation, 0.0) > 10000
                                     AND COALESCE(p.action_type_code, '') NOT IN ('E','F','K','N','X')
                                THEN COALESCE(p.federal_action_obligation, 0.0) ELSE 0.0 END) AS post_new_ob_usd,
                       SUM(CASE WHEN CAST(p.action_date AS VARCHAR) >= s.excl_start
                                     AND COALESCE(p.federal_action_obligation, 0.0) < 0
                                THEN COALESCE(p.federal_action_obligation, 0.0) ELSE 0.0 END) AS post_deob_usd
                FROM sam_uei s
                JOIN read_parquet('{prime_glob}', union_by_name=true) p
                  ON s.uei = UPPER(TRIM(p.recipient_uei))
                WHERE p.awarding_agency_code IN ('072', '019', '077')
                GROUP BY 1
            ),
            sub_agg AS (
                SELECT UPPER(TRIM(subawardee_uei)) AS uei,
                       COUNT(*) AS sub_cnt,
                       SUM(COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0)) AS sub_usd,
                       MAX(CAST(subaward_action_date AS VARCHAR)) AS last_sub_date
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE subawardee_uei IS NOT NULL AND LENGTH(TRIM(subawardee_uei)) = 12
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                GROUP BY 1
            ),
            cw_ein AS (
                SELECT UPPER(TRIM(uei)) AS uei, MAX(ein) AS ein
                FROM read_parquet('{cw_p}')
                WHERE uei IS NOT NULL AND ein IS NOT NULL
                GROUP BY 1
            ),
            joined AS (
                SELECT s.uei, c.ein, s.sam_name, s.authority, s.reason, s.excl_start, s.excl_end, s.is_active,
                       COALESCE(p.prime_award_cnt, 0) AS prime_award_cnt,
                       COALESCE(p.prime_tx_cnt, 0) AS prime_tx_cnt,
                       COALESCE(p.career_prime_ob_usd, 0.0) AS career_prime_ob_usd,
                       p.first_prime_date, p.last_prime_date, p.last_pos_prime_date,
                       COALESCE(pp.post_tx_cnt, 0) AS post_tx_cnt,
                       COALESCE(pp.post_new_ob_usd, 0.0) AS post_new_ob_usd,
                       COALESCE(pp.post_deob_usd, 0.0) AS post_deob_usd,
                       COALESCE(sa.sub_cnt, 0) AS sub_cnt,
                       COALESCE(sa.sub_usd, 0.0) AS sub_usd,
                       sa.last_sub_date
                FROM sam_uei s
                LEFT JOIN prime_agg p ON s.uei = p.uei
                LEFT JOIN prime_post pp ON s.uei = pp.uei
                LEFT JOIN sub_agg sa ON s.uei = sa.uei
                LEFT JOIN cw_ein c ON s.uei = c.uei
                WHERE COALESCE(p.career_prime_ob_usd, 0.0) >= 100000.0 OR COALESCE(sa.sub_usd, 0.0) >= 500000.0
            ),
            ring_cnt AS (
                SELECT authority, excl_start, COUNT(*) AS ring_size
                FROM joined
                GROUP BY 1, 2
            )
            SELECT j.*, COALESCE(rc.ring_size, 1) AS ring_size
            FROM joined j
            LEFT JOIN ring_cnt rc ON j.authority = rc.authority AND j.excl_start = rc.excl_start
            ORDER BY j.post_new_ob_usd DESC, (j.career_prime_ob_usd + j.sub_usd) DESC
            """
        ).fetchall()

        # 2. World Bank Debarred Firms matched strictly on Org Name + Country against FSRS subawards
        wb_rows = conn.execute(
            f"""
            WITH wb AS (
                SELECT name, name_norm, UPPER(TRIM(COALESCE(country, ''))) AS country,
                       MIN(start_date) AS excl_start, MAX(end_date) AS excl_end,
                       ARG_MIN(reason, start_date) AS reason, BOOL_OR(is_active) AS is_active
                FROM read_parquet('{wb_p}')
                WHERE entity_schema != 'Person' AND LENGTH(name_norm) >= 10 AND country IS NOT NULL
                GROUP BY 1, 2, 3
            ),
            sub_clean AS (
                SELECT TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(UPPER(COALESCE(subawardee_name, '')),
                           '[^A-Z0-9 ]+', ' ', 'g'),
                           '\\b(INCORPORATED|CORPORATION|COMPANY|LIMITED|INC|CORP|LLC|LTD|LP|LLP|PLLC|PC|CO)\\b', ' ', 'g'),
                           '\\s+', ' ', 'g')) AS s_norm,
                       UPPER(TRIM(COALESCE(subawardee_country_code, ''))) AS s_ctry,
                       COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt,
                       CAST(subaward_action_date AS VARCHAR) AS act_dt,
                       prime_awardee_name
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE subawardee_name IS NOT NULL AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 10000
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
            )
            SELECT w.name, w.name_norm, w.country, w.excl_start, w.excl_end, w.reason, w.is_active,
                   COUNT(*) AS sub_cnt, SUM(s.amt) AS sub_usd, MAX(s.act_dt) AS last_sub_date,
                   SUM(CASE WHEN s.act_dt >= w.excl_start THEN s.amt ELSE 0.0 END) AS post_sub_usd,
                   STRING_AGG(DISTINCT s.prime_awardee_name, ' | ') AS primes
            FROM wb w
            JOIN sub_clean s ON w.name_norm = s.s_norm
            WHERE s.s_ctry = '' OR s.s_ctry = w.country OR SUBSTR(s.s_ctry, 1, 2) = w.country
            GROUP BY 1, 2, 3, 4, 5, 6, 7
            ORDER BY sub_usd DESC
            LIMIT 10
            """
        ).fetchall()

    all_t1: list[dict[str, Any]] = []
    for r in t1_rows:
        (
            uei, ein, name, auth, reason, estart, eend, active,
            p_cnt, p_tx, p_ob, f_dt, l_dt, l_pos_dt,
            post_tx, post_new, post_deob, sub_cnt, sub_usd, l_sub_dt, ring_sz,
        ) = r
        total_exp = float(p_ob or 0.0) + float(sub_usd or 0.0)
        if float(post_new or 0.0) > 10_000.0:
            cat = "POST_DEBARMENT_NEW_OBLIGATION"
        elif int(ring_sz or 1) >= 2 and total_exp >= 150_000.0:
            cat = "COORDINATED_RING_DEBARMENT"
        elif float(post_deob or 0.0) < 0.0:
            cat = "POST_DEBARMENT_CLOSEOUT_DEOB_CONTROL"
        elif total_exp >= 1_000_000.0:
            cat = "HIGH_EXPOSURE_PRE_DEBARMENT_RECIPIENT"
        else:
            cat = "PRE_DEBARMENT_HISTORICAL"

        all_t1.append(
            {
                "entity_key": str(uei),
                "uei": str(uei),
                "ein": str(ein) if ein else None,
                "org_name": str(name),
                "registry": "SAM_EXCLUSIONS",
                "authority": str(auth or "FEDERAL_AGENCY"),
                "reason": str(reason or "Ineligible / Debarred"),
                "excl_start": str(estart),
                "excl_end": str(eend) if eend else None,
                "is_active": bool(active),
                "category": cat,
                "ring_size": int(ring_sz or 1),
                "prime_award_cnt": int(p_cnt or 0),
                "prime_tx_cnt": int(p_tx or 0),
                "career_prime_ob_usd": round(float(p_ob or 0.0), 2),
                "subaward_cnt": int(sub_cnt or 0),
                "subaward_usd": round(float(sub_usd or 0.0), 2),
                "total_exposure_usd": round(total_exp, 2),
                "first_prime_date": str(f_dt) if f_dt else None,
                "last_prime_date": str(l_dt) if l_dt else None,
                "last_pos_prime_date": str(l_pos_dt) if l_pos_dt else None,
                "last_sub_date": str(l_sub_dt) if l_sub_dt else None,
                "post_tx_cnt": int(post_tx or 0),
                "post_new_ob_usd": round(float(post_new or 0.0), 2),
                "post_deob_usd": round(float(post_deob or 0.0), 2),
                "is_negative_control": False,
                "fenced_local": False,
            }
        )

    wb_matches: list[dict[str, Any]] = []
    for idx_w, (wname, wnorm, ctry, estart, eend, reason, active, scnt, susd, lsub, post_sub, primes) in enumerate(wb_rows, 1):
        wb_matches.append(
            {
                "entity_key": f"WB_{idx_w:02d}_{ctry}",
                "uei": None,
                "ein": None,
                "org_name": str(wname),
                "name_norm": str(wnorm),
                "country": str(ctry),
                "registry": "WORLDBANK_DEBARRED",
                "authority": "WORLD_BANK",
                "reason": str(reason or "World Bank Sanctioned Firm"),
                "excl_start": str(estart) if estart else None,
                "excl_end": str(eend) if eend else None,
                "is_active": bool(active),
                "category": "PRE_DEBARMENT_WORLD_BANK_SUBAWARD",
                "ring_size": 1,
                "prime_award_cnt": 0,
                "prime_tx_cnt": 0,
                "career_prime_ob_usd": 0.0,
                "subaward_cnt": int(scnt or 0),
                "subaward_usd": round(float(susd or 0.0), 2),
                "total_exposure_usd": round(float(susd or 0.0), 2),
                "first_prime_date": None,
                "last_prime_date": None,
                "last_pos_prime_date": None,
                "last_sub_date": str(lsub) if lsub else None,
                "post_tx_cnt": 0,
                "post_new_ob_usd": round(float(post_sub or 0.0), 2),
                "post_deob_usd": 0.0,
                "primes_summary": str(primes or ""),
                "is_negative_control": False,
                "fenced_local": False,
            }
        )

    # Curate bounded high-signal 10-case blind trio queue:
    # Top 8 targets (EcoHealth, Talon/Sanford GSA ring, Jamal Al-Aalem FSRS, DOS logistics ring, World Bank subaward)
    # + 2 explicit clean negative controls (Edifice Worldwide post-debarment de-ob only; Anjuman Dove pre-exclusion only)
    t1_by_uei = {r["uei"]: r for r in all_t1}

    pilot_queue: list[dict[str, Any]] = []
    priority_ueis = [
        "TKS7NBB4JDN6",  # EcoHealth Alliance ($62M prime+sub, HHS debarred Jan 2025)
        "DNVYMLE3PDG7",  # Talon East Fuel Services ($10M, GSA 2025-09-12 3-UEI ring)
        "RBCJDAS355L9",  # Sanford Federal Africa ($1.58M, GSA 2025-09-12 ring, last tx 63d before ban!)
        "SF6TZ1V9K8D5",  # Jamal Al-Aalem Co ($5.52M FSRS subawards from PAE, GSA debarred)
        "KFLAALECDWD1",  # Iris Kim Inc ($6.64M, 11-yr USN debarment + closeout de-ob)
        "NRZPCEMN4L45",  # Arman Haiderkhel Logistics ($0.52M, DOS 2026-07-23 3-UEI ring)
        "PWW2JFLPV9F3",  # King Rox LLC ($0.40M, dual DOS + USA Army debarment ring)
    ]
    for u in priority_ueis:
        if u in t1_by_uei:
            pilot_queue.append(dict(t1_by_uei[u]))
    if wb_matches:
        pilot_queue.append(dict(wb_matches[0]))  # CROSSWORDS LTD. (DAI subaward 39d before 6-yr WB ban)
    for u in ("EYJ9DFLDG3Y7", "P4KMSLBKD9B9"):
        if u in t1_by_uei:
            ctrl = dict(t1_by_uei[u])
            ctrl["is_negative_control"] = True
            ctrl["category"] = (
                "CONTROL_POST_DEBARMENT_DEOB_ONLY" if u == "EYJ9DFLDG3Y7" else "CONTROL_PRE_DEBARMENT_ONLY"
            )
            pilot_queue.append(ctrl)

    post_new_count = sum(1 for r in all_t1 if r["post_new_ob_usd"] > 10_000.0)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_tier1_sam_uei_matches": len(all_t1),
        "post_debarment_new_obligation_count": post_new_count,
        "worldbank_subaward_matches": len(wb_matches),
        "pilot_queue_count": len(pilot_queue),
        "control_count": sum(1 for r in pilot_queue if r["is_negative_control"]),
        "pilot_queue": pilot_queue,
        "all_tier1_matches": all_t1,
        "worldbank_matches": wb_matches,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = materialize_v22_d13_queue()
    print(
        f"Vein #5 d13 materialized: {res['total_tier1_sam_uei_matches']} Tier-1 SAM UEI matches "
        f"(post-debarment new >$10K = {res['post_debarment_new_obligation_count']}), "
        f"{res['worldbank_subaward_matches']} WB subawards, {res['pilot_queue_count']} pilot cases:"
    )
    for r in res["pilot_queue"]:
        tag = " [CTRL]" if r["is_negative_control"] else ""
        print(
            f"  [D13] {r['entity_key']:12s} | {r['org_name'][:34]:34s} | {r['authority'][:10]:10s} "
            f"excl={r['excl_start']} | tot=${r['total_exposure_usd']/1e6:5.2f}M | "
            f"post_new=${r['post_new_ob_usd']/1e6:4.2f}M deob=${r['post_deob_usd']/1e6:5.2f}M | ring={r['ring_size']}{tag}"
        )
