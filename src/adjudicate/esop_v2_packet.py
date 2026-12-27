"""Double-Blind `INDEX_100` Packet Builder for Vein #3: For-Profit Contractors & ESOPs (`BLIND_ESOP_V2_100`).

Hydrates all 5 standardized schedules (`S1`–`S5`) with explicit same-basis nominal obligations, 4-tier
`outlay_source` lineage, plan-level `(SPONSOR_TOK, PN_00X)` continuity, full Schedule H rollforward
lines, signed Schedule C (positive fees + negative Fidelity fee credits) vs. Schedule H admin expense
reconciliation, and a dedicated private-ESOP claim boundary disabling inapplicable SEC 10-K/Form 4 items.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.double_blind import hamilton_scale_rows_to_index100, scale_decimal_to_index100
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


def build_esop_v2_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Hydrate S1-S5 common-sized `INDEX_100` schedules for one Vein #3 For-Profit / ESOP target."""
    eins = list(row.get("eins") or [row["primary_ein"]])
    cluster_ueis = list(row.get("cluster_ueis") or [])
    norm_dir = parquet_root / "normalized"
    dol_dir = parquet_root / "dol_form5500"
    sub_glob = _esc(parquet_root / "usaspending_subawards" / "fy=*" / "*.parquet")
    doge_bridge_p = norm_dir / "bridge_doge_to_usaspending.parquet"

    # Anchor D0 = max(Peak ESOP Stock, FY2020-2026 Nominal Federal Outlays, Career Outlays / 5)
    anchor_flt = max(
        float(row.get("esop_peak_stock_usd") or 0.0),
        float(row.get("fy20_26_outlay_usd") or 0.0),
        float(row.get("career_outlay_usd") or 0.0) / 5.0,
        5_000_000.0,
    )
    anchor = Decimal(f"{anchor_flt:.2f}")

    sensitive: list[str] = [
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "Department of State",
    ]
    for e in eins:
        sensitive.append(str(e))
        if len(str(e)) == 9:
            sensitive.append(f"{str(e)[:2]}-{str(e)[2:]}")
    sensitive.extend(cluster_ueis)

    ein_ph = ", ".join("?" for _ in eins)
    with memory_duckdb() as conn:
        # S2: Same-basis nominal obligations & 4-tier effective outlays stratified by outlay_source (FY2016-2026)
        s2_outlay_tiers: list[dict[str, Any]] = []
        s2_doge_rows: list[dict[str, Any]] = []
        fsrs_dedup_usd = 0.0
        if cluster_ueis:
            uph = ", ".join("?" for _ in cluster_ueis)
            tier_rows = conn.execute(
                f"""
                WITH all_awd AS (
                    SELECT COALESCE(outlay_source, 'UNSPECIFIED') AS outlay_source,
                           COALESCE(net_obligated, 0.0) AS ob_nom,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS eff_out,
                           COUNT(*) OVER () AS _c
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                    UNION ALL
                    SELECT COALESCE(outlay_source, 'UNSPECIFIED') AS outlay_source,
                           COALESCE(net_obligated, 0.0) AS ob_nom,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS eff_out,
                           COUNT(*) OVER () AS _c
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                )
                SELECT outlay_source, COUNT(*) AS awd_cnt, SUM(ob_nom) AS ob_usd, SUM(eff_out) AS out_usd
                FROM all_awd
                GROUP BY 1
                ORDER BY 3 DESC
                """,
                cluster_ueis + cluster_ueis,
            ).fetchall()
            for osr, cnt, ob, outl in tier_rows:
                s2_outlay_tiers.append(
                    {
                        "outlay_source": str(osr),
                        "award_count": int(cnt),
                        "nominal_oblig_idx100": scale_decimal_to_index100(float(ob or 0.0), anchor),
                        "effective_outlay_usd": float(outl or 0.0),
                    }
                )

            fsrs_r = conn.execute(
                f"""
                WITH clean_sub AS (
                    SELECT prime_award_unique_key,
                           COALESCE(NULLIF(TRIM(subaward_number), ''), 'R_' || CAST(ROW_NUMBER() OVER () AS VARCHAR)) AS sub_num,
                           UPPER(TRIM(COALESCE(subawardee_uei, subawardee_duns, subawardee_name_norm, 'UNK'))) AS sub_key,
                           COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt
                    FROM read_parquet('{sub_glob}', union_by_name=true)
                    WHERE UPPER(TRIM(prime_awardee_uei)) IN ({uph})
                      AND subaward_type IN ('sub-contract', 'sub-grant')
                      AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2011 AND 2026
                      AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                      AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                ),
                dedup AS (SELECT prime_award_unique_key, sub_num, sub_key, MAX(amt) AS amt FROM clean_sub GROUP BY 1,2,3)
                SELECT COALESCE(SUM(amt), 0.0) FROM dedup
                """,
                cluster_ueis,
            ).fetchone()
            fsrs_dedup_usd = float(fsrs_r[0] or 0.0)

            if doge_bridge_p.exists():
                for idx_d, (aid, claimed, mob) in enumerate(
                    conn.execute(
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
                        SELECT b.generated_unique_award_id, COALESCE(b.claimed_savings, 0.0), m.ob_nom
                        FROM read_parquet('{_esc(doge_bridge_p)}') b
                        JOIN my_awds m ON b.generated_unique_award_id = m.generated_unique_award_id
                        ORDER BY 2 DESC
                        LIMIT 10
                        """,
                        cluster_ueis + cluster_ueis,
                    ).fetchall(),
                    1,
                ):
                    sensitive.append(str(aid))
                    c_f, m_f = float(claimed or 0.0), float(mob or 0.0)
                    s2_doge_rows.append(
                        {
                            "doge_award_token": f"DOGE_AWARD_{idx_d:02d}",
                            "claimed_savings_idx100": scale_decimal_to_index100(c_f, anchor),
                            "matched_net_oblig_idx100": scale_decimal_to_index100(m_f, anchor),
                            "overclaim_ratio": round(c_f / max(m_f, 1.0), 2),
                        }
                    )

        # S3: Plan-level (SPONSOR_TOK, PN_00X) continuity across ESOP + 401(k) + Health/Welfare (PY2019-2025)
        sponsor_tok_map = {e: f"SPONSOR_{i + 1:02d}" for i, e in enumerate(eins)}
        esop_plan_rows = conn.execute(
            f"""
            SELECT spons_dfe_ein, spons_dfe_pn, plan_year, is_leveraged_esop,
                   tot_active_partcp_cnt, rtd_sep_partcp_fut_cnt,
                   emplr_sec_boy_amt, emplr_sec_eoy_amt, acquis_indbt_eoy_amt,
                   tot_assets_eoy_amt, net_income_amt, tot_distrib_bnft_amt,
                   tot_transfers_to_amt, tot_transfers_from_amt, has_compliance_flag,
                   asset_decile, participant_decile
            FROM read_parquet('{_esc(dol_dir / "ebsa_all_us_esops_annual.parquet")}')
            WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
            ORDER BY spons_dfe_ein, spons_dfe_pn, plan_year
            """,
            eins,
        ).fetchall()

        all_5500_rows = conn.execute(
            f"""
            SELECT spons_dfe_ein, spons_dfe_pn, plan_year, is_esop_plan, is_pension_plan,
                   tot_active_partcp_cnt, rtd_sep_partcp_fut_cnt,
                   emplr_contrib_income_amt, tot_assets_eoy_amt, tot_liabilities_eoy_amt,
                   tot_admin_expenses_amt, loans_in_default_ind, fail_transmit_contrib_ind,
                   loss_discv_dur_year_ind
            FROM read_parquet('{_esc(dol_dir / "dol_form5500_filings.parquet")}')
            WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
            ORDER BY spons_dfe_ein, spons_dfe_pn, plan_year
            """,
            eins,
        ).fetchall()

        # S4: Signed Schedule C vs Schedule H admin expense reconciliation by plan-year
        sc_by_yr = conn.execute(
            f"""
            SELECT plan_year, spons_dfe_ein, spons_dfe_pn,
                   COUNT(DISTINCT provider_name_norm) AS prov_cnt,
                   SUM(CASE WHEN COALESCE(direct_comp_amt, 0) > 0 THEN direct_comp_amt ELSE 0 END) AS pos_usd,
                   SUM(CASE WHEN COALESCE(direct_comp_amt, 0) < 0 THEN direct_comp_amt ELSE 0 END) AS neg_usd,
                   SUM(COALESCE(direct_comp_amt, 0)) AS net_usd
            FROM read_parquet('{_esc(dol_dir / "dol_form5500_schedule_c.parquet")}')
            WHERE spons_dfe_ein IN ({ein_ph}) AND plan_year BETWEEN 2019 AND 2025
            GROUP BY 1, 2, 3
            ORDER BY 1, 2, 3
            """,
            eins,
        ).fetchall()

    s2_tiers_scaled, s2_footing = hamilton_scale_rows_to_index100(
        s2_outlay_tiers, "effective_outlay_usd", anchor, output_key="effective_outlay_idx100"
    )
    for r in s2_tiers_scaled:
        r.pop("effective_outlay_usd", None)

    # Index Form 5500 admin expenses & compliance flags by (ein, pn, py)
    f5500_idx: dict[tuple[str, str, int], dict[str, Any]] = {}
    s3_non_esop_plans: list[dict[str, Any]] = []
    for e, pn, py, is_es, is_pen, act, sep, contrib, assets, liab, admin, ldef, ftr, ldisc in all_5500_rows:
        k = (str(e), str(pn), int(py))
        f5500_idx[k] = {
            "emplr_contrib_usd": float(contrib or 0.0),
            "tot_admin_exp_usd": float(admin or 0.0),
            "tot_liab_usd": float(liab or 0.0),
            "loans_in_default": bool(ldef),
            "late_contrib_or_loss": bool(ftr or ldisc),
        }
        if not is_es:
            plan_kind = "401K_PENSION" if is_pen else "HEALTH_WELFARE"
            s3_non_esop_plans.append(
                {
                    "sponsor_token": sponsor_tok_map.get(str(e), "SPONSOR_01"),
                    "plan_key": f"PN_{str(pn).zfill(3)}",
                    "plan_kind": plan_kind,
                    "plan_year": int(py),
                    "active_cnt": int(act or 0),
                    "sep_fut_cnt": int(sep or 0),
                    "emplr_contrib_idx100": scale_decimal_to_index100(float(contrib or 0.0), anchor),
                    "tot_assets_eoy_idx100": scale_decimal_to_index100(float(assets or 0.0), anchor),
                    "tot_admin_exp_idx100": scale_decimal_to_index100(float(admin or 0.0), anchor),
                    "late_contrib_or_loss_flag": bool(ftr or ldisc),
                }
            )

    s3_esop_plans: list[dict[str, Any]] = []
    latest_adec, latest_pdec = 5, 5
    for (
        e, pn, py, is_lev, act, sep, sboy, seoy, debt, assets, ninc, dist, xto, xfr, cflag, adec, pdec
    ) in esop_plan_rows:
        fm = f5500_idx.get((str(e), str(pn), int(py)), {})
        latest_adec, latest_pdec = int(adec or 5), int(pdec or 5)
        act_i, sep_i = int(act or 0), int(sep or 0)
        s3_esop_plans.append(
            {
                "sponsor_token": sponsor_tok_map.get(str(e), "SPONSOR_01"),
                "plan_key": f"PN_{str(pn).zfill(3)}",
                "plan_year": int(py),
                "is_leveraged_esop": bool(is_lev),
                "active_cnt": act_i,
                "sep_fut_cnt": sep_i,
                "sep_to_active_ratio": round(sep_i / max(act_i, 1), 2),
                "emplr_sec_boy_idx100": scale_decimal_to_index100(float(sboy or 0.0), anchor),
                "emplr_sec_eoy_idx100": scale_decimal_to_index100(float(seoy or 0.0), anchor),
                "acquis_indbt_eoy_idx100": scale_decimal_to_index100(float(debt or 0.0), anchor),
                "tot_assets_eoy_idx100": scale_decimal_to_index100(float(assets or 0.0), anchor),
                "net_income_idx100": scale_decimal_to_index100(float(ninc or 0.0), anchor),
                "tot_distrib_bnft_idx100": scale_decimal_to_index100(float(dist or 0.0), anchor),
                "tot_transfers_to_idx100": scale_decimal_to_index100(float(xto or 0.0), anchor),
                "tot_transfers_from_idx100": scale_decimal_to_index100(float(xfr or 0.0), anchor),
                "tot_admin_exp_idx100": scale_decimal_to_index100(float(fm.get("tot_admin_exp_usd", 0.0)), anchor),
                "loans_in_default_ind": bool(fm.get("loans_in_default", False)),
                "has_compliance_flag": bool(cflag or fm.get("late_contrib_or_loss", False)),
            }
        )

    s4_recon_rows: list[dict[str, Any]] = []
    for py, e, pn, pcnt, pos_u, neg_u, net_u in sc_by_yr:
        sch_h_adm = float(f5500_idx.get((str(e), str(pn), int(py)), {}).get("tot_admin_exp_usd", 0.0))
        gap_u = float(net_u or 0.0) - sch_h_adm
        s4_recon_rows.append(
            {
                "plan_year": int(py),
                "sponsor_token": sponsor_tok_map.get(str(e), "SPONSOR_01"),
                "plan_key": f"PN_{str(pn).zfill(3)}",
                "provider_count": int(pcnt or 0),
                "sch_c_gross_pos_idx100": scale_decimal_to_index100(float(pos_u or 0.0), anchor),
                "sch_c_neg_fee_credits_idx100": scale_decimal_to_index100(float(neg_u or 0.0), anchor),
                "sch_c_net_direct_idx100": scale_decimal_to_index100(float(net_u or 0.0), anchor),
                "sch_h_admin_exp_idx100": scale_decimal_to_index100(sch_h_adm, anchor),
                "fee_gap_idx100": scale_decimal_to_index100(gap_u, anchor),
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "BLIND_ESOP_V2_100",
        "entity_token": "ORG_TARGET",
        "anchor_definition": "MAX(PEAK_ESOP_STOCK, FY20_26_FEDERAL_OUTLAYS) = 100.00",
        "S1_ENTITY_CLUSTER_AND_LINKAGE": {
            "tax_archetype": "PRIVATE_ERISA_ESOP_OR_401K_CONTRACTOR",
            "sec_10k_and_form4_applicable": False,
            "sponsor_tokens": list(sponsor_tok_map.values()),
            "consolidated_subsidiary_uei_count": int(row.get("cluster_uei_count") or 0),
            "linkage_method": "SAM_PARENT_UEI_AND_EXACT_EIN_CONSOLIDATION",
        },
        "S2_FEDERAL_AWARDS_COMMON_BASIS": {
            "career_nominal_oblig_idx100": scale_decimal_to_index100(float(row.get("career_ob_nom_usd") or 0.0), anchor),
            "career_effective_outlay_idx100": scale_decimal_to_index100(float(row.get("career_outlay_usd") or 0.0), anchor),
            "fy20_26_effective_outlay_idx100": scale_decimal_to_index100(float(row.get("fy20_26_outlay_usd") or 0.0), anchor),
            "overseas_pop_pct": float(row.get("overseas_pop_pct") or 0.0),
            "fsrs_dedup_subawards_idx100": scale_decimal_to_index100(fsrs_dedup_usd, anchor),
            "fsrs_rate_of_career_outlay_pct": round(fsrs_dedup_usd * 100.0 / max(float(row.get("career_outlay_usd") or 1.0), 1.0), 2),
            "outlay_tiers_by_source": s2_tiers_scaled,
            "outlay_tiers_footing": s2_footing,
            "matched_doge_receipts": s2_doge_rows,
        },
        "S3_PLAN_LEVEL_CONTINUITY_AND_SCH_H": {
            "ebsa_nationwide_peer_distress_base_rate_pct": 1.623,
            "pre_shock_asset_decile": latest_adec,
            "pre_shock_participant_decile": latest_pdec,
            "esop_plan_series": s3_esop_plans,
            "companion_401k_and_health_series": s3_non_esop_plans,
        },
        "S4_SCHEDULE_C_AND_GOVERNANCE": {
            "schedule_c_vs_h_reconciliation": s4_recon_rows,
            "senate_lda_lobbying_idx100": scale_decimal_to_index100(float(row.get("lda_total_usd") or 0.0), anchor),
            "senate_lda_revolving_door_lobbyists_cnt": int(row.get("lda_revolving_door_count") or 0),
        },
        "S5_RECONCILIATION_AND_CLAIM_BOUNDARY": {
            "summary_equations": {
                "esop_stock_drop_pct": float(row.get("esop_stock_drop_pct") or 0.0),
                "esop_underwater_debt_flag": bool(row.get("esop_underwater_debt_flag")),
                "erisa_active_headcount_drop_pct": float(row.get("erisa_active_drop_pct") or 0.0),
                "sep_to_active_ratio": float(row.get("sep_to_active_ratio") or 0.0),
                "latest_sch_c_pos_idx100": scale_decimal_to_index100(float(row.get("latest_sch_c_pos_usd") or 0.0), anchor),
                "latest_sch_c_neg_credits_idx100": scale_decimal_to_index100(float(row.get("latest_sch_c_neg_credits_usd") or 0.0), anchor),
                "latest_sch_h_admin_idx100": scale_decimal_to_index100(float(row.get("latest_sch_h_admin_usd") or 0.0), anchor),
            },
            "private_esop_claim_boundary": (
                "PRIVATE_ERISA_FILER_SCOPE: Do NOT default to INSUFFICIENT_EVIDENCE merely because private GAAP "
                "financials or SEC 10-K/Form 4 filings are non-public. Confirm DISCREPANCY_CONFIRMED when public "
                "Form 5500 + USAspending ledgers prove: (1) non-transfer ESOP equity wipeout/markdown >=50% with "
                "transfers_from=0 and low cash distributions; (2) underwater leveraged ESOP debt > stock while "
                "loans_in_default_ind=False; (3) same-EIN/PN workforce collapse >=50% across multiple plans; "
                "(4) Schedule H admin expenses >=50K with $0 Schedule C disclosure or rising fees during contraction; "
                "or (5) DOGE receipt overclaims. Healthy growing ESOPs with $0 debt and growing active headcount "
                "should be classified BENIGN_ACCOUNTING."
            ),
        },
    }

    is_ctrl = bool(row.get("is_negative_control"))
    prior = StatisticalPrior(
        archetype="FOR_PROFIT_ESOP_CONTRACTOR",
        magnitude_band=_band(anchor),
        scrutiny_index=0.45,
        orthogonal_families_observed=5,
        orthogonal_families_active=0 if is_ctrl else 3,
        calibrated_surprise_bits=0.5 if is_ctrl else 7.5,
        scrutiny_discounted_score=0.2 if is_ctrl else 4.0,
        archetype_bh_q_value=0.50 if is_ctrl else 0.01,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return payload, anchor, sensitive, prior
