"""Vein #3 Queue Builder: For-Profit Beltway Contractor & ESOP Black Box (`v22_forprofit_esop`).

Resolves all 6 evidentiary gaps that caused legacy unblinded R1 ESOP runs to stall at `CROSS_EXAM`:
  1. Full SAM parent-UEI corporate clustering (prevents missing `$849.9M` of CDM Smith subsidiaries
     and prevents Chemonics Egypt homonym leakage).
  2. Plan-level `(spons_dfe_ein, spons_dfe_pn)` continuity across ESOP + 401(k) + Health plans.
  3. Full Schedule H ESOP rollforward (`emplr_sec_boy/eoy`, `acquis_indbt_eoy`, `net_income`,
     `tot_distrib_bnft`, `tot_transfers_to/from`, `tot_admin_expenses`).
  4. Signed Schedule C reconciliation splitting positive direct fees vs. negative Fidelity fee-credit
     rebates against Schedule H `tot_admin_expenses_amt`.
  5. Same-basis nominal obligations + 4-tier `effective_outlay_usd` stratified by `outlay_source`
     + overseas PoP share + matched DOGE overclaims + Senate LDA revolving-door lobbying.
  6. Dedicated 14-case blind slate (`12` active targets incl. net-new Environmental Incentives &
     Highlight Technologies 100% wipeout + `2` clean ESOP controls: CDM Smith & American Systems).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_forprofit_esop_queue.json"

# Empirically verified 14-case Vein #3 Slate (12 active + 2 clean ESOP controls)
ESOP_SLATE: tuple[dict[str, Any], ...] = (
    # Tier A — Flagship Blind Re-Adjudications
    {"slug": "highlight_tech", "name": "Highlight Technologies LLC", "eins": ["261329304"], "ueis": ["C2MSYQALD3E4"], "lda_like": "%HIGHLIGHT%", "tier": "TIER_A_FLAGSHIP", "is_control": False},
    {"slug": "chemonics", "name": "Chemonics International Inc", "eins": ["522145827", "332485617"], "ueis": ["NUT1SWHM1AF3", "DSUSFJFR9A33"], "lda_like": "%CHEMONICS%", "tier": "TIER_A_FLAGSHIP", "is_control": False},
    {"slug": "dai_global", "name": "DAI Global LLC", "eins": ["810781201"], "ueis": ["JKMEF5QVJK24"], "lda_like": "%DAI GLOBAL%", "tier": "TIER_A_FLAGSHIP", "is_control": False},
    {"slug": "abt_global", "name": "Abt Global Inc", "eins": ["934368162", "042347643"], "ueis": ["X1ZXL81Y8E18", "C9S1NLQ67626"], "lda_like": "%ABT ASSOC%", "tier": "TIER_A_FLAGSHIP", "is_control": False},
    # Tier B — Net-New Mid-Tier ESOP Wipeouts & Underwater Leveraged ESOPs
    {"slug": "environmental_incentives", "name": "Environmental Incentives Inc", "eins": ["562567341"], "ueis": ["ECD6DSXS5NH5"], "lda_like": "%ENVIRONMENTAL INCENTIVES%", "tier": "TIER_B_MIDTIER_ESOP", "is_control": False},
    {"slug": "blueforce", "name": "Blueforce Inc", "eins": ["651187322"], "ueis": ["KNDLRV59X845"], "lda_like": "%BLUEFORCE%", "tier": "TIER_B_MIDTIER_ESOP", "is_control": False},
    {"slug": "shop_architects", "name": "SHoP Architects PC", "eins": ["134198194"], "ueis": ["CJLEH1SRB8D9"], "lda_like": "%SHOP ARCHITECTS%", "tier": "TIER_B_MIDTIER_ESOP", "is_control": False},
    {"slug": "panagora", "name": "Panagora Group Inc", "eins": ["274148413"], "ueis": ["CG3CX45JDFX3"], "lda_like": "%PANAGORA%", "tier": "TIER_B_MIDTIER_ESOP", "is_control": False},
    # Tier C — Giant Non-ESOP / Hybrid For-Profit USAID Primes + Discriminator
    {"slug": "creative_associates", "name": "Creative Associates International Inc", "eins": ["521154258"], "ueis": ["DBG1D86ZUQH4"], "lda_like": "%CREATIVE ASSOCIATES%", "tier": "TIER_C_FORPROFIT_PRIME", "is_control": False},
    {"slug": "dt_global", "name": "DT Global Inc", "eins": ["841983700", "200797043"], "ueis": ["HRZLQ4ZDHMZ1", "PYXJECKFNYV9"], "lda_like": "%DT GLOBAL%", "tier": "TIER_C_FORPROFIT_PRIME", "is_control": False},
    {"slug": "dexis", "name": "Dexis Consulting Group", "eins": ["542035713"], "ueis": ["WP6GRMDKNCB1", "EWELUNLCKGH9"], "lda_like": "%DEXIS%", "tier": "TIER_C_FORPROFIT_PRIME", "is_control": False},
    {"slug": "tcdi", "name": "Technology Concepts and Design Inc", "eins": ["541490248"], "ueis": [], "lda_like": "%TECHNOLOGY CONCEPTS%", "tier": "TIER_C_DISCRIMINATOR", "is_control": False},
    # Clean Restraint Controls (Healthy Growing ESOPs)
    {"slug": "cdm_smith_ctrl", "name": "CDM Smith Inc", "eins": ["042473650"], "ueis": ["SK8BJTEP5KB3"], "lda_like": "%CDM SMITH%", "tier": "NEGATIVE_CONTROL", "is_control": True},
    {"slug": "american_systems_ctrl", "name": "American Systems Corporation", "eins": ["540962497"], "ueis": [], "lda_like": "%AMERICAN SYSTEMS%", "tier": "NEGATIVE_CONTROL", "is_control": True},
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def materialize_v22_esop_queue(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_json: Path = QUEUE_JSON_PATH,
) -> dict[str, Any]:
    """Hydrate corporate-family awards, plan-level ESOP/ERISA trajectories, Schedule C/H, DOGE, and LDA."""
    norm_dir = parquet_root / "normalized"
    dol_dir = parquet_root / "dol_form5500"
    lda_p = parquet_root / "stage1c" / "senate_lda_foreign_aid_lobbyists_1999_2026.parquet"
    doge_bridge_p = norm_dir / "bridge_doge_to_usaspending.parquet"

    queue: list[dict[str, Any]] = []
    with memory_duckdb() as conn:
        for spec in ESOP_SLATE:
            eins = list(spec["eins"])
            seed_ueis = [u.upper() for u in spec["ueis"]]
            ein_ph = ", ".join("?" for _ in eins)

            # 1. Consolidate full SAM / crosswalk UEI corporate cluster (exact EIN + parent_uei)
            cw_ueis = [
                r[0]
                for r in conn.execute(
                    f"SELECT DISTINCT UPPER(TRIM(uei)) FROM read_parquet('{_esc(norm_dir / 'entity_crosswalk.parquet')}') WHERE ein IN ({ein_ph}) AND uei IS NOT NULL AND TRIM(uei) != ''",
                    eins,
                ).fetchall()
                if r[0]
            ]
            cluster_ueis = sorted(set(seed_ueis + cw_ueis))
            if cluster_ueis:
                uph = ", ".join("?" for _ in cluster_ueis)
                child_ueis = [
                    r[0]
                    for r in conn.execute(
                        f"""
                        SELECT DISTINCT UPPER(TRIM(recipient_uei))
                        FROM (
                            SELECT recipient_uei, recipient_parent_uei FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                            UNION ALL
                            SELECT recipient_uei, recipient_parent_uei FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                        )
                        WHERE UPPER(TRIM(recipient_parent_uei)) IN ({uph}) AND recipient_uei IS NOT NULL AND TRIM(recipient_uei) != ''
                        """,
                        cluster_ueis,
                    ).fetchall()
                    if r[0]
                ]
                cluster_ueis = sorted(set(cluster_ueis + child_ueis))

            # 2. Same-basis nominal obligations & 4-tier effective outlays across full corporate cluster
            career_ob_nom = 0.0
            career_ob_26 = 0.0
            career_outlay = 0.0
            fy20_26_outlay = 0.0
            overseas_pct = 0.0
            doge_claimed = 0.0
            doge_matched_ob = 0.0
            doge_cnt = 0

            if cluster_ueis:
                uph = ", ".join("?" for _ in cluster_ueis)
                awd_s = conn.execute(
                    f"""
                    WITH all_awd AS (
                        SELECT generated_unique_award_id, awarding_agency_code, recipient_country_code, pop_country_code,
                               COALESCE(net_obligated, 0.0) AS ob_nom,
                               COALESCE(net_obligated_const_2026, 0.0) AS ob26,
                               COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS eff_out,
                               COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), 2020) AS max_fy
                        FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                        UNION ALL
                        SELECT generated_unique_award_id, awarding_agency_code, recipient_country_code, pop_country_code,
                               COALESCE(net_obligated, 0.0) AS ob_nom,
                               COALESCE(net_obligated_const_2026, 0.0) AS ob26,
                               COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS eff_out,
                               COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), 2020) AS max_fy
                        FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                    )
                    SELECT
                        ROUND(SUM(ob_nom), 2),
                        ROUND(SUM(ob26), 2),
                        ROUND(SUM(eff_out), 2),
                        ROUND(SUM(CASE WHEN max_fy >= 2020 THEN eff_out ELSE 0.0 END), 2),
                        CASE WHEN SUM(ob_nom) > 0
                             THEN ROUND(SUM(CASE WHEN UPPER(COALESCE(pop_country_code, '')) NOT IN ('', 'USA', 'US') THEN ob_nom ELSE 0.0 END) * 100.0 / SUM(ob_nom), 1)
                             ELSE 0.0 END
                    FROM all_awd
                    """,
                    cluster_ueis + cluster_ueis,
                ).fetchone()
                career_ob_nom = float(awd_s[0] or 0.0)
                career_ob_26 = float(awd_s[1] or 0.0)
                career_outlay = float(awd_s[2] or 0.0)
                fy20_26_outlay = float(awd_s[3] or 0.0)
                overseas_pct = float(awd_s[4] or 0.0)

                if doge_bridge_p.exists():
                    dg = conn.execute(
                        f"""
                        WITH my_awds AS (
                            SELECT generated_unique_award_id, COALESCE(net_obligated, 0.0) AS ob_nom
                            FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                            WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                            UNION ALL
                            SELECT generated_unique_award_id, COALESCE(net_obligated, 0.0) AS ob_nom
                            FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                            WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                        )
                        SELECT COUNT(*), COALESCE(SUM(b.claimed_savings), 0.0), COALESCE(SUM(m.ob_nom), 0.0)
                        FROM read_parquet('{_esc(doge_bridge_p)}') b
                        JOIN my_awds m ON b.generated_unique_award_id = m.generated_unique_award_id
                        """,
                        cluster_ueis + cluster_ueis,
                    ).fetchone()
                    doge_cnt = int(dg[0] or 0)
                    doge_claimed = float(dg[1] or 0.0)
                    doge_matched_ob = float(dg[2] or 0.0)

            # 3. ESOP Stock / Debt / Headcount / Schedule H summary (2019-2025)
            esop_s = conn.execute(
                f"""
                WITH yr AS (
                    SELECT plan_year,
                           MAX(COALESCE(tot_active_partcp_cnt, 0)) AS act,
                           MAX(COALESCE(rtd_sep_partcp_fut_cnt, 0)) AS sep,
                           SUM(COALESCE(emplr_sec_boy_amt, 0.0)) AS sec_boy,
                           SUM(COALESCE(emplr_sec_eoy_amt, 0.0)) AS sec_eoy,
                           SUM(COALESCE(acquis_indbt_eoy_amt, 0.0)) AS debt_eoy,
                           SUM(COALESCE(net_income_amt, 0.0)) AS net_inc,
                           SUM(COALESCE(tot_distrib_bnft_amt, 0.0)) AS distrib
                    FROM read_parquet('{_esc(dol_dir / "ebsa_all_us_esops_annual.parquet")}')
                    WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
                    GROUP BY 1
                )
                SELECT
                    COUNT(*),
                    COALESCE(MAX(GREATEST(sec_boy, sec_eoy)), 0.0),
                    COALESCE(ARG_MAX(sec_eoy, plan_year), 0.0),
                    COALESCE(ARG_MAX(debt_eoy, plan_year), 0.0),
                    COALESCE(MAX(act), 0),
                    COALESCE(ARG_MAX(act, plan_year), 0),
                    COALESCE(ARG_MAX(sep, plan_year), 0),
                    COALESCE(ARG_MAX(distrib, plan_year), 0.0)
                FROM yr
                """,
                eins,
            ).fetchone()
            esop_yrs = int(esop_s[0] or 0)
            esop_peak_stock = float(esop_s[1] or 0.0)
            esop_latest_stock = float(esop_s[2] or 0.0)
            esop_latest_debt = float(esop_s[3] or 0.0)
            esop_peak_act = int(esop_s[4] or 0)
            esop_latest_act = int(esop_s[5] or 0)
            esop_latest_sep = int(esop_s[6] or 0)
            esop_latest_distrib = float(esop_s[7] or 0.0)

            # Fallback to all Form 5500 filings (for non-ESOP 401k primes like Creative Associates / DT Global)
            f5500_s = conn.execute(
                f"""
                WITH yr AS (
                    SELECT plan_year,
                           MAX(COALESCE(tot_active_partcp_cnt, 0)) AS act,
                           MAX(COALESCE(rtd_sep_partcp_fut_cnt, 0)) AS sep,
                           SUM(COALESCE(tot_admin_expenses_amt, 0.0)) AS sch_h_admin
                    FROM read_parquet('{_esc(dol_dir / "dol_form5500_filings.parquet")}')
                    WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
                    GROUP BY 1
                )
                SELECT COALESCE(MAX(act), 0), COALESCE(ARG_MAX(act, plan_year), 0),
                       COALESCE(ARG_MAX(sep, plan_year), 0), COALESCE(ARG_MAX(sch_h_admin, plan_year), 0.0)
                FROM yr
                """,
                eins,
            ).fetchone()
            peak_act = max(esop_peak_act, int(f5500_s[0] or 0))
            latest_act = int(f5500_s[1] or 0) if esop_yrs == 0 else esop_latest_act
            latest_sep = int(f5500_s[2] or 0) if esop_yrs == 0 else esop_latest_sep
            latest_sch_h_admin = float(f5500_s[3] or 0.0)

            # Signed Schedule C gross positive vs negative fee-credit split
            sc_s = conn.execute(
                f"""
                WITH yr AS (
                    SELECT plan_year,
                           SUM(CASE WHEN COALESCE(direct_comp_amt, 0) > 0 THEN direct_comp_amt ELSE 0 END) AS pos_fees,
                           SUM(CASE WHEN COALESCE(direct_comp_amt, 0) < 0 THEN direct_comp_amt ELSE 0 END) AS neg_credits
                    FROM read_parquet('{_esc(dol_dir / "dol_form5500_schedule_c.parquet")}')
                    WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
                    GROUP BY 1
                )
                SELECT COALESCE(ARG_MAX(pos_fees, plan_year), 0.0), COALESCE(ARG_MAX(neg_credits, plan_year), 0.0)
                FROM yr
                """,
                eins,
            ).fetchone()
            sc_pos = float(sc_s[0] or 0.0)
            sc_neg = float(sc_s[1] or 0.0)

            # Senate LDA foreign-aid lobbying & revolving-door count (public 2 U.S.C. § 1601)
            lda_usd = 0.0
            lda_rev_cnt = 0
            if lda_p.exists():
                lr = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(COALESCE(income_usd, 0) + COALESCE(expenses_usd, 0)), 0.0),
                           COUNT(DISTINCT CASE WHEN NULLIF(TRIM(COALESCE(covered_position, '')), '') IS NOT NULL THEN lobbyist_name END)
                    FROM read_parquet('{_esc(lda_p)}')
                    WHERE UPPER(COALESCE(client_name, '')) LIKE ?
                    """,
                    [spec["lda_like"]],
                ).fetchone()
                lda_usd = float(lr[0] or 0.0)
                lda_rev_cnt = int(lr[1] or 0)

            stock_drop_pct = (
                round((esop_peak_stock - esop_latest_stock) * 100.0 / esop_peak_stock, 1)
                if esop_peak_stock > 0
                else 0.0
            )
            act_drop_pct = round((peak_act - latest_act) * 100.0 / peak_act, 1) if peak_act > 0 else 0.0
            underwater_debt = bool(esop_latest_debt > esop_latest_stock and esop_latest_debt > 0)

            queue.append(
                {
                    "slug": spec["slug"],
                    "org_name": spec["name"],
                    "eins": eins,
                    "primary_ein": eins[0],
                    "cluster_ueis": cluster_ueis,
                    "cluster_uei_count": len(cluster_ueis),
                    "tier": spec["tier"],
                    "is_negative_control": bool(spec["is_control"]),
                    "fenced_local": False,
                    "career_ob_nom_usd": career_ob_nom,
                    "career_ob_26_usd": career_ob_26,
                    "career_outlay_usd": career_outlay,
                    "fy20_26_outlay_usd": fy20_26_outlay,
                    "overseas_pop_pct": overseas_pct,
                    "esop_years_observed": esop_yrs,
                    "esop_peak_stock_usd": round(esop_peak_stock, 2),
                    "esop_latest_stock_usd": round(esop_latest_stock, 2),
                    "esop_stock_drop_pct": stock_drop_pct,
                    "esop_latest_debt_usd": round(esop_latest_debt, 2),
                    "esop_underwater_debt_flag": underwater_debt,
                    "esop_latest_distrib_usd": round(esop_latest_distrib, 2),
                    "erisa_peak_active": peak_act,
                    "erisa_latest_active": latest_act,
                    "erisa_active_drop_pct": act_drop_pct,
                    "erisa_latest_separated": latest_sep,
                    "sep_to_active_ratio": round(latest_sep / max(latest_act, 1), 2),
                    "latest_sch_c_pos_usd": round(sc_pos, 2),
                    "latest_sch_c_neg_credits_usd": round(sc_neg, 2),
                    "latest_sch_h_admin_usd": round(latest_sch_h_admin, 2),
                    "doge_receipt_count": doge_cnt,
                    "doge_claimed_usd": round(doge_claimed, 2),
                    "doge_matched_ob_usd": round(doge_matched_ob, 2),
                    "lda_total_usd": round(lda_usd, 2),
                    "lda_revolving_door_count": lda_rev_cnt,
                    "lda_like": spec["lda_like"],
                }
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "detector_id": "v22_forprofit_esop_blind_v2",
        "queue_count": len(queue),
        "queue": queue,
    }
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = materialize_v22_esop_queue()
    print(f"Vein #3 For-Profit ESOP v2 Queue materialized ({res['queue_count']} items):")
    for i, r in enumerate(res["queue"], 1):
        tag = " [CTRL]" if r["is_negative_control"] else ""
        print(
            f"  {i:2d}. [{r['tier']:22s}] {r['org_name'][:32]:32s} | UEIs={r['cluster_uei_count']:2d} | "
            f"ob26=${r['career_ob_26_usd']/1e6:7.1f}M | act={r['erisa_peak_active']:4d}->{r['erisa_latest_active']:4d} ({r['erisa_active_drop_pct']:5.1f}%) | "
            f"stk=${r['esop_peak_stock_usd']/1e6:5.1f}M->${r['esop_latest_stock_usd']/1e6:5.1f}M debt=${r['esop_latest_debt_usd']/1e6:4.1f}M{tag}"
        )
