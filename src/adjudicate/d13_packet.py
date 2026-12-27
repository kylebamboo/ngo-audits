"""Double-Blind `INDEX_100` Packet Builder for Vein #5 (`BLIND_D13_100` — Debarment & Exclusion Overlap).

Hydrates 3 strictly anonymized schedules (`tab_1` exclusion & ring timeline, `tab_2` pre- vs.
post-exclusion prime & subaward ledger separating lawful negative de-obligations from new positive
obligations, and `tab_3` audit/FAC/DOGE context) anchored to `MAX(CAREER_EXPOSURE, $500K) = 100.00`.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.double_blind import scale_decimal_to_index100
from adjudicate.schemas import StatisticalPrior
from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _band(anchor: Decimal) -> str:
    v = float(anchor)
    if v < 5_000_000:
        return "BAND_1M_5M"
    if v < 75_000_000:
        return "BAND_5M_75M"
    if v < 500_000_000:
        return "BAND_75M_500M"
    return "BAND_GT_500M"


def _days_between(d1: str | None, d2: str | None) -> int | None:
    if not d1 or not d2:
        return None
    try:
        return (date.fromisoformat(d2[:10]) - date.fromisoformat(d1[:10])).days
    except Exception:
        return None


def build_d13_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Hydrate BLIND_D13_100 (3 tables) for one Vein #5 Debarment / Exclusion target or control."""
    uei = str(row.get("uei") or "").upper()
    ein = str(row.get("ein") or "").zfill(9) if row.get("ein") else None
    excl_start = str(row.get("excl_start") or "")
    anchor_flt = max(float(row.get("total_exposure_usd") or 0.0), 500_000.0)
    anchor = Decimal(f"{anchor_flt:.2f}")

    sensitive: list[str] = [
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "Department of State",
    ]
    if uei:
        sensitive.append(uei)
    if ein:
        sensitive.append(ein)
        sensitive.append(f"{ein[:2]}-{ein[2:]}")

    prime_glob = _esc(parquet_root / "usaspending_prime" / "decade=*" / "fy=*" / "*.parquet")
    sub_glob = _esc(parquet_root / "usaspending_subawards" / "fy=*" / "*.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")

    tx_timeline: list[dict[str, Any]] = []
    sub_timeline: list[dict[str, Any]] = []
    fac_years: list[int] = []
    agency_count = 0

    with memory_duckdb() as conn:
        if uei:
            raw_tx = conn.execute(
                f"""
                SELECT TRY_CAST(fiscal_year AS INTEGER) AS fy,
                       CAST(action_date AS VARCHAR) AS act_date,
                       COALESCE(action_type_code, 'UNSPEC') AS atype,
                       COALESCE(federal_action_obligation, 0.0) AS ob,
                       awarding_agency_code
                FROM read_parquet('{prime_glob}', union_by_name=true)
                WHERE UPPER(TRIM(recipient_uei)) = ?
                  AND awarding_agency_code IN ('072', '019', '077')
                ORDER BY act_date DESC
                LIMIT 40
                """,
                [uei],
            ).fetchall()
            agency_count = len({str(r[4]) for r in raw_tx if r[4]})
            for idx_t, (fy, adt, atype, ob, _agc) in enumerate(raw_tx, 1):
                ob_f = float(ob or 0.0)
                is_post = bool(excl_start and adt and str(adt) >= excl_start)
                is_closeout = str(atype) in ("E", "F", "K", "N", "X") or ob_f <= 0.0
                tx_timeline.append(
                    {
                        "tx_token": f"PRIME_TX_{idx_t:02d}",
                        "fiscal_year": int(fy or 0),
                        "action_date": str(adt or ""),
                        "action_type_code": str(atype),
                        "period_vs_exclusion": "POST_EXCLUSION" if is_post else "PRE_EXCLUSION",
                        "is_deob_or_closeout_mod": is_closeout,
                        "obligation_idx100": scale_decimal_to_index100(ob_f, anchor),
                    }
                )

            raw_sub = conn.execute(
                f"""
                SELECT TRY_CAST(fiscal_year AS INTEGER) AS fy,
                       CAST(subaward_action_date AS VARCHAR) AS sdt,
                       COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt,
                       prime_awardee_name
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE UPPER(TRIM(subawardee_uei)) = ?
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                ORDER BY sdt DESC
                LIMIT 20
                """,
                [uei],
            ).fetchall()
            prime_map: dict[str, str] = {}
            for idx_s, (fy, sdt, amt, pname) in enumerate(raw_sub, 1):
                p_str = str(pname or "PRIME")
                if p_str not in prime_map:
                    prime_map[p_str] = f"PRIME_ORG_{len(prime_map) + 1:02d}"
                    if len(p_str) >= 8 and "MISCELLANEOUS" not in p_str.upper():
                        sensitive.append(p_str)
                is_post = bool(excl_start and sdt and str(sdt) >= excl_start)
                sub_timeline.append(
                    {
                        "sub_token": f"SUB_TX_{idx_s:02d}",
                        "fiscal_year": int(fy or 0),
                        "subaward_date": str(sdt or ""),
                        "prime_token": prime_map[p_str],
                        "period_vs_exclusion": "POST_EXCLUSION" if is_post else "PRE_EXCLUSION",
                        "subaward_idx100": scale_decimal_to_index100(float(amt or 0.0), anchor),
                    }
                )

        if ein:
            fac_years = [
                int(r[0])
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT TRY_CAST(audit_year AS INTEGER)
                    FROM read_parquet('{fac_p}')
                    WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
                      AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2016 AND 2025
                    ORDER BY 1
                    """,
                    [ein],
                ).fetchall()
            ]

    last_pos_any = max(
        [d for d in (row.get("last_pos_prime_date"), row.get("last_sub_date")) if d],
        default=None,
    )
    days_lag = _days_between(last_pos_any, excl_start)

    tab1 = {
        "exclusion_registry": str(row.get("registry") or "SAM_EXCLUSIONS"),
        "excluding_authority_class": "MULTILATERAL_BANK" if row.get("registry") == "WORLDBANK_DEBARRED" else "FEDERAL_AGENCY",
        "exclusion_start_date": excl_start or None,
        "exclusion_end_date": row.get("excl_end"),
        "exclusion_currently_active": bool(row.get("is_active")),
        "coordinated_ring_same_date_entity_count": int(row.get("ring_size") or 1),
        "last_positive_federal_action_date": last_pos_any,
        "days_from_last_positive_action_to_exclusion": days_lag,
    }

    tab2 = {
        "career_prime_oblig_idx100": scale_decimal_to_index100(float(row.get("career_prime_ob_usd") or 0.0), anchor),
        "career_subaward_idx100": scale_decimal_to_index100(float(row.get("subaward_usd") or 0.0), anchor),
        "post_exclusion_new_positive_oblig_idx100": scale_decimal_to_index100(float(row.get("post_new_ob_usd") or 0.0), anchor),
        "post_exclusion_negative_deob_idx100": scale_decimal_to_index100(float(row.get("post_deob_usd") or 0.0), anchor),
        "post_exclusion_tx_count": int(row.get("post_tx_cnt") or 0),
        "recent_prime_transactions": tx_timeline[:25],
        "recent_subaward_transactions": sub_timeline[:15],
    }

    tab3 = {
        "prime_award_count": int(row.get("prime_award_cnt") or 0),
        "subaward_count": int(row.get("subaward_cnt") or 0),
        "distinct_foreign_aid_agencies_observed": agency_count,
        "has_us_nonprofit_ein": bool(ein),
        "fac_single_audit_years_2016_2025": fac_years,
    }

    payload = {
        "packet_schema": "BLIND_D13_100",
        "subject_token": "ORG_TARGET",
        "anchor_definition": "CAREER_PRIME_PLUS_SUBAWARD_EXPOSURE_BASELINE = 100.00",
        "audit_questions": [
            "1. Did ORG_TARGET receive any unlawful NEW positive federal obligations (`post_exclusion_new_positive_oblig_idx100 > 0`) or subawards AFTER its federal/multilateral exclusion start date?",
            "2. If post-exclusion transactions exist, are they strictly negative closeout de-obligations (`is_deob_or_closeout_mod = True`, negative index) — which represent lawful termination/closeout accounting rather than a compliance breach?",
            "3. Does ORG_TARGET represent a high-exposure pre-debarment accountability case (e.g., part of a coordinated multi-entity debarment ring with `ring_size >= 2`, or receiving large disbursements within 90 days prior to debarment)?",
        ],
        "harmless_accounting_rules": [
            "RULE_1_POST_DEBARMENT_DEOB_IS_LAWFUL: Under FAR 9.405-1, negative de-obligations (`obligation_idx100 < 0`) and administrative closeout modifications (`E/F/K/N/X`) executed AFTER debarment are lawful wind-down actions, NOT new prohibited awards. Do NOT confirm an unlawful post-debarment payment if `post_exclusion_new_positive_oblig_idx100 == 0`.",
            "RULE_2_PRE_DEBARMENT_AWARDS_NOT_ILLEGAL_PER_SE: Awards obligated strictly BEFORE `exclusion_start_date` with zero post-exclusion positive obligations were legally eligible at award time; return BENIGN_ACCOUNTING or INSUFFICIENT_EVIDENCE unless corroborated by a specific pre-debarment audit/governance breach or coordinated multi-entity ring red flag.",
            "RULE_3_COORDINATED_RING_DISTINCTION: When `coordinated_ring_same_date_entity_count >= 2` and positive disbursements occurred shortly before debarment, distinguish clearly between (a) pre-debarment exposure requiring post-award recovery/audit review vs. (b) post-debarment payment violation.",
            "RULE_4_MULTILATERAL_DEBARMENT_TIMING: World Bank debarments are independent of U.S. SAM.gov until cross-listed; note exact timing lag between subaward date and multilateral debarment date.",
        ],
        "tab_1_exclusion_and_ring_timeline_index100": tab1,
        "tab_2_pre_vs_post_exclusion_ledger_index100": tab2,
        "tab_3_audit_and_disclosure_context_index100": tab3,
    }

    prior = StatisticalPrior(
        archetype="V5_D13_DEBARMENT_AND_EXCLUSION_OVERLAP",
        magnitude_band=_band(anchor),
        scrutiny_index=0.15,
        orthogonal_families_observed=3,
        orthogonal_families_active=2 if not row.get("is_negative_control") else 1,
        calibrated_surprise_bits=3.5 if not row.get("is_negative_control") else 1.1,
        scrutiny_discounted_score=2.9 if not row.get("is_negative_control") else 0.8,
        archetype_bh_q_value=0.05 if not row.get("is_negative_control") else 0.40,
    )
    return payload, anchor, sensitive, prior
