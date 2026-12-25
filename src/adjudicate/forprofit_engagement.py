"""Big 4 Electronic Workpaper Binder & 3-Lab GAGAS 5-Cs Engagement Runner for Beltway FOR_PROFIT Primes.

Builds a 4-tab For-Profit Electronic Workpaper Binder (USAspending/MATOC + FSRS pass-through +
DOL Form 5500 ERISA/ESOP + SEC EDGAR 10-K/Exhibit 21/DEF 14A/Form 4 + FFATA officers), mounts
`packs/for_profit_prime.yaml`, runs blind 3-lab review (#ngo-usaid-codex gpt-6.2-sol, #ngo-usaid-neon
gemini-4-neon-high, #ngo-usaid-deepseek deepseek-flash — ZERO Claude), enforces the 4-item For-Profit
Harmless Accounting Checklist, publishes GAGAS 5-Cs memoranda to `data/dossiers/` & `#ngo-usaid-dossiers`,
and persists packets/verdicts into PostgreSQL for live inspection in `usaid-workbench`.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from adjudicate.acp_client import (
    ACPLabSpec,
    ACPSessionClient,
    _extract_json_object,
    default_three_lab_specs,
)
from adjudicate.packets import compile_suspect_packet
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import LabChannel, VerdictJSON
from common.config import ARTIFACTS_DIR, DATA_DIR, DATABASE_URL, PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb
from harvester.transport import save_content_addressed
from runbook.profiler import profile_forprofit_prime

ENGAGEMENTS_DIR = ARTIFACTS_DIR / "engagements"
DOSSIERS_DIR = DATA_DIR / "dossiers"

# Top-5 Flagship Beltway For-Profit Primes (3 private ESOPs + 2 public SEC filers)
TOP5_FORPROFIT_PRIMES: tuple[dict[str, Any], ...] = (
    {
        "slug": "chemonics",
        "display_name": "Chemonics International Inc. (ESOP)",
        "profile_key": "CHEMONICS",
        "name_regex": "^CHEMONICS",
        "dol_anchor": "CHEMONICS",
        "sec_cik": None,
    },
    {
        "slug": "dai_global",
        "display_name": "DAI Global LLC (ESOP)",
        "profile_key": "DAI GLOBAL",
        "name_regex": "^(DAI GLOBAL|DEVELOPMENT ALTERNATIVES)",
        "dol_anchor": "DAI GLOBAL",
        "sec_cik": None,
    },
    {
        "slug": "abt_global",
        "display_name": "Abt Global LLC / Abt Associates (ESOP)",
        "profile_key": "ABT GLOBAL",
        "name_regex": "^(ABT GLOBAL|ABT ASSOCIATES)",
        "dol_anchor": "ABT GLOBAL",
        "sec_cik": None,
    },
    {
        "slug": "tetra_tech",
        "display_name": "Tetra Tech, Inc. (NASDAQ: TTEK, incl. MSI & ARD)",
        "profile_key": "TTEK",
        "name_regex": "^(TETRA TECH|MANAGEMENT SYSTEMS INTERNATIONAL|ARD INC)",
        "dol_anchor": "TETRA TECH",
        "sec_cik": "0000831641",
    },
    {
        "slug": "icf_international",
        "display_name": "ICF International, Inc. (NASDAQ: ICFI, incl. ICF Macro)",
        "profile_key": "ICFI",
        "name_regex": "^ICF ",
        "dol_anchor": "ICF INTERNATIONAL",
        "sec_cik": "0001362004",
    },
)


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def build_forprofit_engagement_binder(
    spec: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> dict[str, Any]:
    """Assemble a 4-tab Big 4 Electronic Workpaper Binder for a Beltway FOR_PROFIT prime."""
    slug = str(spec["slug"])
    out_dir = ENGAGEMENTS_DIR / f"forprofit_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = parquet_root / "normalized"
    dol_dir = parquet_root / "dol_form5500"
    sec_dir = parquet_root / "sec_edgar"

    profile = profile_forprofit_prime(str(spec["profile_key"]), parquet_root=parquet_root)
    name_regex = str(spec["name_regex"])
    dol_anchor = str(spec["dol_anchor"])
    sec_cik = spec.get("sec_cik")

    binder: dict[str, Any] = {
        "slug": slug,
        "display_name": spec["display_name"],
        "entity_profile": profile,
        "tab1_entity_cluster_and_subsidiaries": {},
        "tab2_usaspending_matoc_and_passthrough": {},
        "tab3_dol_form5500_erisa_esop": {},
        "tab4_sec_edgar_form4_and_ffata_officers": {},
    }

    total_oblig_2026 = 0.0
    primary_canonical_id: str | None = None
    primary_uei: str | None = None
    primary_ein: str | None = None

    with memory_duckdb() as conn:
        # ---- TAB 1: Crosswalk Cluster + SEC Exhibit 21 Subsidiaries ----
        cw_p = norm_dir / "entity_crosswalk.parquet"
        if cw_p.exists():
            cw_rows = conn.execute(
                f"""
                SELECT canonical_entity_id, ein, duns, uei, canonical_name_norm, entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE regexp_matches(COALESCE(canonical_name_norm, ''), ?)
                ORDER BY (entity_class = 'FOR_PROFIT') DESC, (ein IS NOT NULL) DESC, (uei IS NOT NULL AND duns IS NOT NULL) DESC, length(canonical_name_norm) ASC
                LIMIT 25
                """,
                [name_regex],
            ).fetchall()
            cols = ["canonical_entity_id", "ein", "duns", "uei", "canonical_name_norm", "entity_class"]
            cw_dicts = [dict(zip(cols, r, strict=True)) for r in cw_rows]
            binder["tab1_entity_cluster_and_subsidiaries"]["crosswalk_entities"] = cw_dicts
            if cw_dicts:
                primary_canonical_id = cw_dicts[0]["canonical_entity_id"]
                primary_uei = cw_dicts[0]["uei"]
                primary_ein = cw_dicts[0]["ein"]

        ex21_p = sec_dir / "sec_exhibit21_subsidiaries.parquet"
        if sec_cik and ex21_p.exists():
            ex_rows = conn.execute(
                f"""
                SELECT subsidiary_name, jurisdiction, filing_date
                FROM read_parquet('{_esc(ex21_p)}')
                WHERE parent_cik = ?
                ORDER BY subsidiary_name
                LIMIT 40
                """,
                [sec_cik],
            ).fetchall()
            binder["tab1_entity_cluster_and_subsidiaries"]["sec_exhibit21_subsidiaries_sample"] = [
                {"subsidiary_name": r[0], "jurisdiction": r[1], "filing_date": r[2]} for r in ex_rows
            ]

        # ---- TAB 2: USAspending Awards, MATOC Pools, 4-Tier Outlays, FSRS Pass-Through, DOGE ----
        st_p = norm_dir / "awards_standalone.parquet"
        ch_p = norm_dir / "awards_child_orders.parquet"
        idv_p = norm_dir / "v_idv_family_rollup.parquet"
        sub_p = norm_dir / "unified_subawards.parquet"
        doge_p = norm_dir / "bridge_doge_to_usaspending.parquet"

        if st_p.exists() and ch_p.exists():
            yr_rows = conn.execute(
                f"""
                WITH all_a AS (
                    SELECT generated_unique_award_id, awarding_agency_code, recipient_name_norm,
                           max_fiscal_year AS fy, pop_country_code, outlay_source,
                           CAST(net_obligated AS DOUBLE) AS net_oblig,
                           CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                           CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_outlay,
                           CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS rep_outlay
                    FROM read_parquet('{_esc(st_p)}')
                    WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                    UNION ALL
                    SELECT generated_unique_award_id, awarding_agency_code, recipient_name_norm,
                           max_fiscal_year AS fy, pop_country_code, outlay_source,
                           CAST(net_obligated AS DOUBLE) AS net_oblig,
                           CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                           CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_outlay,
                           CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS rep_outlay
                    FROM read_parquet('{_esc(ch_p)}')
                    WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                ),
                sub_yr AS (
                    SELECT CAST(u.fiscal_year AS INTEGER) AS fy, SUM(CAST(COALESCE(u.subaward_amount_nominal, 0.0) AS DOUBLE)) AS sub_usd
                    FROM read_parquet('{_esc(sub_p)}') u
                    SEMI JOIN all_a a ON u.prime_award_unique_key = a.generated_unique_award_id
                    WHERE u.fiscal_year IS NOT NULL
                    GROUP BY 1
                )
                SELECT
                    a.fy,
                    COUNT(*) AS n_awards,
                    ROUND(SUM(a.oblig_2026), 2) AS oblig_const_2026,
                    ROUND(SUM(a.net_oblig), 2) AS oblig_nominal,
                    ROUND(SUM(a.eff_outlay), 2) AS eff_outlay_usd,
                    ROUND(COALESCE(MAX(s.sub_usd), 0.0), 2) AS fsrs_subawards_usd,
                    ROUND(100.0 * SUM(CASE WHEN COALESCE(a.pop_country_code, 'USA') <> 'USA' THEN GREATEST(a.oblig_2026, 0.0) ELSE 0.0 END) / NULLIF(SUM(GREATEST(a.oblig_2026, 0.0)), 0.0), 1) AS overseas_pop_pct
                FROM all_a a
                LEFT JOIN sub_yr s ON a.fy = s.fy
                WHERE a.fy BETWEEN 2012 AND 2026
                GROUP BY 1
                ORDER BY 1
                """,
                [name_regex, name_regex],
            ).fetchall()
            cols = ["fiscal_year", "award_count", "oblig_const_2026_usd", "oblig_nominal_usd", "effective_outlay_usd", "fsrs_subawards_usd", "overseas_pop_pct"]
            yr_dicts = []
            for r in yr_rows:
                d = dict(zip(cols, r, strict=True))
                eff = float(d["effective_outlay_usd"] or 0.0)
                sub = float(d["fsrs_subawards_usd"] or 0.0)
                d["subaward_passthrough_pct"] = round(100.0 * sub / eff, 2) if eff > 0 else None
                yr_dicts.append(d)
            binder["tab2_usaspending_matoc_and_passthrough"]["annual_awards_and_passthrough_2012_2026"] = yr_dicts

            tot_row = conn.execute(
                f"""
                WITH all_a AS (
                    SELECT awarding_agency_code, CAST(net_obligated_const_2026 AS DOUBLE) AS ob26,
                           CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff, outlay_source
                    FROM read_parquet('{_esc(st_p)}') WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                    UNION ALL
                    SELECT awarding_agency_code, CAST(net_obligated_const_2026 AS DOUBLE) AS ob26,
                           CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff, outlay_source
                    FROM read_parquet('{_esc(ch_p)}') WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                )
                SELECT COUNT(*), ROUND(SUM(ob26), 2),
                       ROUND(SUM(CASE WHEN awarding_agency_code='072' THEN ob26 ELSE 0 END), 2),
                       ROUND(SUM(eff), 2)
                FROM all_a
                """,
                [name_regex, name_regex],
            ).fetchone()
            total_oblig_2026 = float(tot_row[1] or 0.0)
            binder["tab2_usaspending_matoc_and_passthrough"]["career_totals_2001_2026"] = {
                "total_awards": int(tot_row[0] or 0),
                "career_obligated_const_2026_usd": total_oblig_2026,
                "usaid_072_obligated_const_2026_usd": float(tot_row[2] or 0.0),
                "career_effective_outlays_usd": float(tot_row[3] or 0.0),
            }

            if idv_p.exists():
                m_rows = conn.execute(
                    f"""
                    SELECT idv_unique_award_id, CAST(idv_ceiling_value AS DOUBLE), CAST(children_net_obligated AS DOUBLE),
                           shared_matoc_pool_id, matoc_pool_holder_count, CAST(matoc_pool_unexercised_ceiling AS DOUBLE)
                    FROM read_parquet('{_esc(idv_p)}')
                    WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                    ORDER BY idv_ceiling_value DESC NULLS LAST
                    LIMIT 10
                    """,
                    [name_regex],
                ).fetchall()
                binder["tab2_usaspending_matoc_and_passthrough"]["top_idvs_and_matoc_pools"] = [
                    {
                        "idv_key": r[0], "idv_ceiling_usd": r[1], "children_net_obligated_usd": r[2],
                        "shared_matoc_pool_id": r[3], "matoc_pool_holders": r[4], "matoc_pool_unexercised_usd": r[5],
                    }
                    for r in m_rows
                ]

            if doge_p.exists():
                d_row = conn.execute(
                    f"""
                    WITH all_a AS (
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{_esc(st_p)}')
                        WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                        UNION ALL
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{_esc(ch_p)}')
                        WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                        UNION ALL
                        SELECT generated_unique_award_id, recipient_name_norm FROM read_parquet('{_esc(norm_dir / 'awards_idv_parents.parquet')}')
                        WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                    )
                    SELECT COUNT(*), ROUND(SUM(COALESCE(b.claimed_savings, 0.0)), 2),
                           ROUND(SUM(CAST(COALESCE(b.net_obligated, 0.0) AS DOUBLE)), 2)
                    FROM read_parquet('{_esc(doge_p)}') b
                    SEMI JOIN all_a a ON b.generated_unique_award_id = a.generated_unique_award_id
                    WHERE b.join_status IN ('UNIQUE_MATCH', 'UNIQUE_HEURISTIC_GRANT_MATCH')
                    """,
                    [name_regex, name_regex, name_regex],
                ).fetchone()
                binder["tab2_usaspending_matoc_and_passthrough"]["doge_termination_receipts_matched"] = {
                    "matched_receipt_count": int(d_row[0] or 0),
                    "total_claimed_savings_usd": float(d_row[1] or 0.0),
                    "matched_award_net_obligated_usd": float(d_row[2] or 0.0),
                }

        # ---- TAB 3: DOL Form 5500 ERISA / ESOP Annual Panel & Schedule C Providers ----
        erisa_p = dol_dir / "forprofit_erisa_annual.parquet"
        esop_univ_p = dol_dir / "ebsa_all_us_esops_annual.parquet"
        sc_p = dol_dir / "dol_form5500_schedule_c.parquet"
        if erisa_p.exists():
            dol_ein_filter = spec.get("dol_ein")
            if dol_ein_filter:
                e_rows = conn.execute(
                    f"""
                    SELECT spons_dfe_ein, plan_year, sponsor_name_norm, plan_count, has_esop_plan,
                           us_active_headcount_proxy, separated_partcp_fut_proxy, separated_partcp_yoy_delta,
                           pension_emplr_contrib_usd, esop_emplr_sec_eoy_usd, esop_acquis_indbt_eoy_usd,
                           pension_tot_assets_eoy_usd, has_defaulted_loan, has_party_in_interest_violation,
                           party_in_interest_usd, schedule_c_direct_fees_usd
                    FROM read_parquet('{_esc(erisa_p)}')
                    WHERE spons_dfe_ein = ? AND plan_year >= 2014
                    ORDER BY spons_dfe_ein, plan_year
                    """,
                    [str(dol_ein_filter)],
                ).fetchall()
            else:
                e_rows = conn.execute(
                    f"""
                    SELECT spons_dfe_ein, plan_year, sponsor_name_norm, plan_count, has_esop_plan,
                           us_active_headcount_proxy, separated_partcp_fut_proxy, separated_partcp_yoy_delta,
                           pension_emplr_contrib_usd, esop_emplr_sec_eoy_usd, esop_acquis_indbt_eoy_usd,
                           pension_tot_assets_eoy_usd, has_defaulted_loan, has_party_in_interest_violation,
                           party_in_interest_usd, schedule_c_direct_fees_usd
                    FROM read_parquet('{_esc(erisa_p)}')
                    WHERE match_anchor = ? AND plan_year >= 2016
                    ORDER BY spons_dfe_ein, plan_year
                    """,
                    [dol_anchor],
                ).fetchall()
            ecols = [
                "spons_dfe_ein", "plan_year", "sponsor_name_norm", "plan_count", "has_esop_plan",
                "us_active_headcount_proxy", "separated_partcp_fut_proxy", "separated_partcp_yoy_delta",
                "pension_emplr_contrib_usd", "esop_emplr_sec_eoy_usd", "esop_acquis_indbt_eoy_usd",
                "pension_tot_assets_eoy_usd", "has_defaulted_loan", "has_party_in_interest_violation",
                "party_in_interest_usd", "schedule_c_direct_fees_usd",
            ]
            e_dicts = [dict(zip(ecols, r, strict=True)) for r in e_rows]
            binder["tab3_dol_form5500_erisa_esop"]["erisa_annual_2016_2025"] = e_dicts
            if e_dicts and primary_ein is None:
                primary_ein = e_dicts[-1]["spons_dfe_ein"]

            # Include full Schedule H Line 2l transfers, net income, & IRC § 409(o) distributions from nationwide ESOP table
            if esop_univ_p.exists() and e_dicts:
                eins_list = sorted({d["spons_dfe_ein"] for d in e_dicts})
                in_lit = ",".join(f"'{e}'" for e in eins_list)
                u_rows = conn.execute(
                    f"""
                    SELECT spons_dfe_ein, spons_dfe_pn, plan_year, tot_active_partcp_cnt, rtd_sep_partcp_fut_cnt,
                           emplr_sec_boy_amt, emplr_sec_eoy_amt, net_income_amt, tot_distrib_bnft_amt,
                           tot_transfers_to_amt, tot_transfers_from_amt, schedule_c_direct_fees_usd,
                           asset_decile, participant_decile
                    FROM read_parquet('{_esc(esop_univ_p)}')
                    WHERE spons_dfe_ein IN ({in_lit})
                    ORDER BY spons_dfe_ein, spons_dfe_pn, plan_year
                    """
                ).fetchall()
                ucols = [
                    "spons_dfe_ein", "spons_dfe_pn", "plan_year", "active_cnt", "separated_cnt",
                    "emplr_sec_boy_amt", "emplr_sec_eoy_amt", "net_income_amt", "tot_distrib_bnft_amt",
                    "tot_transfers_to_amt", "tot_transfers_from_amt", "schedule_c_direct_fees_usd",
                    "asset_decile", "participant_decile",
                ]
                binder["tab3_dol_form5500_erisa_esop"]["schedule_h_esop_409o_decomposition"] = [
                    dict(zip(ucols, r, strict=True)) for r in u_rows
                ]

            if sc_p.exists() and e_dicts:
                eins_list = sorted({d["spons_dfe_ein"] for d in e_dicts})
                in_lit = ",".join(f"'{e}'" for e in eins_list)
                sc_rows = conn.execute(
                    f"""
                    SELECT plan_year, provider_name, provider_relation, SUM(COALESCE(direct_comp_amt, 0.0)) AS fees
                    FROM read_parquet('{_esc(sc_p)}')
                    WHERE spons_dfe_ein IN ({in_lit}) AND direct_comp_amt > 0 AND plan_year >= 2021
                    GROUP BY 1, 2, 3
                    ORDER BY fees DESC
                    LIMIT 12
                    """
                ).fetchall()
                binder["tab3_dol_form5500_erisa_esop"]["top_schedule_c_providers_2021_plus"] = [
                    {"plan_year": r[0], "provider_name": r[1], "relation": r[2], "direct_fees_usd": round(float(r[3]), 2)}
                    for r in sc_rows
                ]

        # ---- TAB 4: SEC EDGAR 10-K / DEF 14A / Form 4 + FFATA Private Contractor Officers ----
        sfin_p = sec_dir / "sec_prime_financials.parquet"
        sf4_p = sec_dir / "sec_form4_insider_trades.parquet"
        if sec_cik and sfin_p.exists():
            f_rows = conn.execute(
                f"""
                SELECT fiscal_year, period_end, gross_revenue_usd, sga_expense_usd, operating_income_usd,
                       net_income_usd, share_repurchases_usd, dividends_paid_usd, def14a_ceo_total_comp_usd,
                       federal_fa_revenue_share, subaward_passthrough_ratio
                FROM read_parquet('{_esc(sfin_p)}')
                WHERE cik = ? AND fiscal_year >= 2018
                ORDER BY fiscal_year
                """,
                [sec_cik],
            ).fetchall()
            fcols = [
                "fiscal_year", "period_end", "gross_revenue_usd", "sga_expense_usd", "operating_income_usd",
                "net_income_usd", "share_repurchases_usd", "dividends_paid_usd", "def14a_ceo_total_comp_usd",
                "federal_fa_revenue_share", "subaward_passthrough_ratio",
            ]
            binder["tab4_sec_edgar_form4_and_ffata_officers"]["sec_10k_and_def14a_2018_2026"] = [
                dict(zip(fcols, r, strict=True)) for r in f_rows
            ]

        if sec_cik and sf4_p.exists():
            f4_sum = conn.execute(
                f"""
                SELECT
                    transaction_code,
                    aff_10b5_1,
                    COUNT(*) AS n_tx,
                    COUNT(DISTINCT insider_name_norm) AS n_insiders,
                    ROUND(SUM(COALESCE(transaction_value_usd, 0.0)), 2) AS tot_usd
                FROM read_parquet('{_esc(sf4_p)}')
                WHERE cik = ? AND transaction_date >= '2023-01-01'
                GROUP BY 1, 2
                ORDER BY tot_usd DESC
                """,
                [sec_cik],
            ).fetchall()
            binder["tab4_sec_edgar_form4_and_ffata_officers"]["sec_form4_summary_2023_2026"] = [
                {"transaction_code": r[0], "aff_10b5_1": bool(r[1]), "tx_count": int(r[2]), "distinct_insiders": int(r[3]), "total_usd": float(r[4] or 0.0)}
                for r in f4_sum
            ]

        # FFATA executive officers from usaspending_prime (crucial for private/ESOP primes!)
        prime_glob = parquet_root / "usaspending_prime" / "**" / "*.parquet"
        if list((parquet_root / "usaspending_prime").glob("**/*.parquet")):
            ff_rows = conn.execute(
                f"""
                SELECT fiscal_year,
                       MAX(highly_compensated_officer_1_name) AS o1, MAX(highly_compensated_officer_1_amount) AS a1,
                       MAX(highly_compensated_officer_2_name) AS o2, MAX(highly_compensated_officer_2_amount) AS a2,
                       MAX(highly_compensated_officer_3_name) AS o3, MAX(highly_compensated_officer_3_amount) AS a3
                FROM read_parquet('{_esc(prime_glob)}', union_by_name=true)
                WHERE regexp_matches(COALESCE(recipient_name_norm, ''), ?)
                  AND highly_compensated_officer_1_name IS NOT NULL
                  AND fiscal_year >= 2020
                GROUP BY 1
                ORDER BY 1 DESC
                LIMIT 6
                """,
                [name_regex],
            ).fetchall()
            binder["tab4_sec_edgar_form4_and_ffata_officers"]["ffata_top_officers_2020_plus"] = [
                {"fiscal_year": r[0], "officer_1": r[1], "amt_1": r[2], "officer_2": r[3], "amt_2": r[4], "officer_3": r[5], "amt_3": r[6]}
                for r in ff_rows
            ]

    binder_bytes = (json.dumps(binder, indent=2, default=str) + "\n").encode("utf-8")
    b_sha, b_path = save_content_addressed(binder_bytes, ".json")

    sql_script = (
        f"-- Big 4 For-Profit Prime Workpaper Binder reproduction script ({spec['display_name']})\n"
        f"SELECT plan_year, spons_dfe_ein, sponsor_name_norm, us_active_headcount_proxy, separated_partcp_fut_proxy, "
        f"esop_emplr_sec_eoy_usd, has_party_in_interest_violation, schedule_c_direct_fees_usd "
        f"FROM read_parquet('data/parquet/dol_form5500/forprofit_erisa_annual.parquet') "
        f"WHERE match_anchor = '{dol_anchor}' ORDER BY spons_dfe_ein, plan_year;\n"
    )
    s_sha, s_path = save_content_addressed(sql_script.encode("utf-8"), ".sql")

    packet_id = str(uuid.uuid4())
    manifest = compile_suspect_packet(
        detector_id="big4_forprofit_prime_engagement",
        ledger_slice={
            "slug": slug,
            "display_name": spec["display_name"],
            "tax_archetype": profile.get("tax_archetype"),
            "mounted_pack": "packs/for_profit_prime.yaml",
            "primary_ein": primary_ein,
            "primary_uei": primary_uei,
            "sec_cik": sec_cik,
            "career_obligated_const_2026_usd": total_oblig_2026,
        },
        artifact_specs=[
            (b_path, "application/json", "big4_forprofit_workpaper_binder"),
            (s_path, "text/plain", "reproducible_duckdb_query"),
        ],
        constant_dollars=Decimal(str(round(total_oblig_2026, 2))),
        award_identifier=f"ENGAGEMENT:FORPROFIT:{slug.upper()}",
        packet_id=packet_id,
        base_dir=REPO_ROOT,
    )

    manifest_path = out_dir / "binder_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (out_dir / "binder_data.json").write_text(json.dumps(binder, indent=2, default=str) + "\n", encoding="utf-8")

    return {
        "slug": slug,
        "display_name": spec["display_name"],
        "tax_archetype": profile.get("tax_archetype"),
        "packet_id": packet_id,
        "canonical_entity_id": primary_canonical_id,
        "primary_ein": primary_ein,
        "primary_uei": primary_uei,
        "manifest_path": str(manifest_path),
        "binder_sha256": b_sha,
        "sql_sha256": s_sha,
        "exposure_usd": round(total_oblig_2026, 2),
    }


def _build_forprofit_prompt(manifest_path: Path, lab_channel: LabChannel) -> str:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[str] = []
    for art in manifest.get("artifacts", []):
        rel = art["relative_path"]
        p = REPO_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists():
            continue
        docs.append(
            f"--- ARTIFACT role={art['role']} sha256={art['sha256']} path={rel} ---\n"
            f"{p.read_text(encoding='utf-8', errors='ignore')[:26_000]}\n"
        )
    return (
        f"You are executing the Big 4 For-Profit Beltway Prime Forensic Workprogram (`packs/for_profit_prime.yaml`) blindly in {lab_channel}.\n"
        "Do NOT call any tools or inspect other lab channels. Work strictly from the 4-Tab Electronic Workpaper Binder below.\n\n"
        "Evaluate ALL FOUR modules:\n"
        "1. Federal Contract & MATOC Pass-Through: Audit 2001-2026 obligations, MATOC shared-pool caps, 4-tier effective outlays, DOGE receipts, and FSRS sub-award pass-through compression.\n"
        "2. DOL Form 5500 ERISA / ESOP Forensics: Audit MAX U.S. active headcount trajectory, 2024-2025 separated-participant surges, ESOP appraised equity (EMPLR_SEC_EOY_AMT), acquisition debt, Part IV party-in-interest/default flags, and Schedule C provider fees.\n"
        "3. SEC EDGAR & Governance: For public primes audit 10-K SG&A, buybacks, federal_fa_revenue_share, DEF 14A CEO comp, and Form 4 Code 'S' (discretionary vs 10b5-1, excluding Code 'F'); for private ESOPs audit FFATA officer_1..5 disclosures and holding-company transfers.\n"
        "4. Mandatory 4-Item For-Profit Harmless Accounting Checklist (map into the 4 checklist fields below):\n"
        "   - nicra_ruled_out / nicra_rationale -> Test FAR Contract-Type Mix (FFP vs CPFF vs T&M margin risk).\n"
        "   - forward_funding_ruled_out / forward_funding_rationale -> Test Non-U.S. Local-National Staffing Exclusion from U.S. ERISA Form 5500.\n"
        "   - commodities_in_kind_ruled_out / commodities_in_kind_rationale -> Test Portfolio Diversification (federal_fa_revenue_share vs commercial/defense revenue).\n"
        "   - group_exemption_or_fiscal_sponsor_ruled_out / group_exemption_rationale -> Test Rule 10b5-1 pre-scheduled trades / Code 'F' tax withholding / IRC 401(a)(28) ESOP diversification.\n\n"
        "Format `summary_note` strictly in GAGAS '5 Cs': [Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ...\n"
        "Never allege fraud, motive, or unlawful intent. Enforce `recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd`.\n"
        "Return ONLY a single valid JSON object matching this EXACT schema:\n"
        "{\n"
        f'  "packet_id": "{manifest["packet_id"]}",\n'
        f'  "lab_channel": "{lab_channel}",\n'
        '  "round_number": 1,\n'
        '  "verdict_label": "DISCREPANCY_CONFIRMED | BENIGN_ACCOUNTING | ENTITY_HOMONYM_MISMATCH | INSUFFICIENT_EVIDENCE",\n'
        '  "recomputed_inflow_usd": "0.00",\n'
        '  "recomputed_outflow_usd": "0.00",\n'
        '  "recomputed_delta_usd": "0.00",\n'
        '  "entity_identity_confidence": 0.95,\n'
        '  "citations": [{"source_type": "USASPENDING_MOD", "locator": "...", "artifact_sha256": "<exact-64-hex-from-manifest>", "excerpt": "..."}],\n'
        '  "harmless_checklist": {\n'
        '    "nicra_ruled_out": true, "nicra_rationale": "FAR Contract-Type Mix: ...",\n'
        '    "forward_funding_ruled_out": true, "forward_funding_rationale": "Non-US ERISA Exclusion: ...",\n'
        '    "commodities_in_kind_ruled_out": true, "commodities_in_kind_rationale": "Portfolio Diversification FA Share: ...",\n'
        '    "group_exemption_or_fiscal_sponsor_ruled_out": true, "group_exemption_rationale": "10b5-1 / ESOP Diversification: ..."\n'
        "  },\n"
        '  "summary_note": "[Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ..."\n'
        "}\n\n"
        f"=== BINDER MANIFEST ===\n{json.dumps(manifest, indent=2)}\n\n"
        f"=== ELECTRONIC WORKPAPER BINDER ARTIFACTS ===\n{''.join(docs)}"
    )


def run_forprofit_prime_engagement(
    spec: dict[str, Any],
    *,
    timeout_seconds: float = 240.0,
    write_postgres: bool = True,
) -> dict[str, Any]:
    """Build 4-tab For-Profit Workpaper Binder, run 3-lab blind review, save dossier & persist to Postgres."""
    meta = build_forprofit_engagement_binder(spec)
    out_dir = ENGAGEMENTS_DIR / f"forprofit_{meta['slug']}"
    manifest_path = Path(meta["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs = default_three_lab_specs()

    def _run_lab(lab: ACPLabSpec) -> tuple[VerdictJSON, dict[str, Any]]:
        t0 = time.monotonic()
        client = ACPSessionClient(lab, cwd=REPO_ROOT, timeout_seconds=timeout_seconds)
        try:
            client.start()
            prompt = _build_forprofit_prompt(manifest_path, lab.lab_channel)
            last_err: Exception | None = None
            usage: dict[str, Any] = {}
            for attempt in range(2):
                cur_p = (
                    prompt
                    if attempt == 0
                    else f"Fix JSON/schema error ({last_err}) and return ONLY valid VerdictJSON with exact 64-hex artifact_sha256 and exact recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd."
                )
                raw, u = client.prompt_text(cur_p)
                usage.update(u)
                try:
                    obj = _extract_json_object(raw)
                    obj["packet_id"] = manifest["packet_id"]
                    obj["lab_channel"] = lab.lab_channel
                    obj["round_number"] = 1
                    verdict = VerdictJSON.model_validate(obj)
                    break
                except Exception as exc:
                    last_err = exc
            else:
                assert last_err is not None
                raise last_err
            (out_dir / f"verdict_{lab.slug}.json").write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return verdict, {
                "lab_channel": lab.lab_channel,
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

    memo_lines = [
        f"# Beltway For-Profit Prime Big 4 Engagement Memorandum — `{meta['display_name']}`",
        "",
        f"- **Packet ID:** `{meta['packet_id']}` | **Archetype:** `{meta['tax_archetype']}` | **Mounted Pack:** `packs/for_profit_prime.yaml`",
        f"- **Primary EIN:** `{meta['primary_ein']}` | **Primary UEI:** `{meta['primary_uei']}` | **Career Federal Exposure (2026$):** `${meta['exposure_usd']:,.2f}`",
        f"- **3-Lab Routing Outcome:** `{decision.status}` (`{decision.target_channel}`)",
        f"- **Confirming Labs:** {', '.join(decision.confirming_labs) or 'None'} | **Dissenting Labs:** {', '.join(decision.dissenting_labs) or 'None'}",
        f"- **Arithmetic Verified:** `{decision.arithmetic_verified}` | **Binder SHA-256:** `{meta['binder_sha256']}`",
        "",
        "## Independent 3-Lab Blind Review (`packs/for_profit_prime.yaml` — GAGAS 5-Cs)",
    ]
    for v in sorted(verdicts, key=lambda x: x.lab_channel):
        memo_lines.extend(
            [
                f"### {v.lab_channel} (`{v.verdict_label}`)",
                f"- Recomputed Math: Inflow `${v.recomputed_inflow_usd:,.2f}` | Outflow `${v.recomputed_outflow_usd:,.2f}` | Delta `${v.recomputed_delta_usd:,.2f}` | Confidence: `{v.entity_identity_confidence:.2f}`",
                f"- For-Profit Harmless Checklist ruled out: FAR_Pricing=`{v.harmless_checklist.nicra_ruled_out}`, NonUS_ERISA=`{v.harmless_checklist.forward_funding_ruled_out}`, Portfolio_FA_Share=`{v.harmless_checklist.commodities_in_kind_ruled_out}`, Rule10b5_1_ESOP=`{v.harmless_checklist.group_exemption_or_fiscal_sponsor_ruled_out}`",
                f"- **GAGAS 5-Cs Summary:** {v.summary_note}",
                "- **Primary Citations:**",
            ]
        )
        for c in v.citations:
            memo_lines.append(f"  - `[{c.source_type}]` `{c.locator}` (`sha256:{c.artifact_sha256[:12]}...`): {c.excerpt}")
        memo_lines.append("")

    memo_md = "\n".join(memo_lines)
    memo_path = out_dir / "GAGAS_5Cs_MEMO.md"
    memo_path.write_text(memo_md, encoding="utf-8")
    DOSSIERS_DIR.mkdir(parents=True, exist_ok=True)
    dossier_path = DOSSIERS_DIR / f"forprofit_{meta['slug']}_{meta['packet_id'][:8]}.md"
    dossier_path.write_text(memo_md, encoding="utf-8")

    # Persist into Postgres so usaid-workbench renders all 5 Beltway Prime dossiers immediately!
    if write_postgres and DATABASE_URL:
        artifact_shas = [a["sha256"] for a in manifest.get("artifacts", []) if a.get("sha256")]
        with psycopg.connect(DATABASE_URL, autocommit=True) as pg:
            with pg.cursor() as cur:
                # Verify canonical_entity_id exists in entity_crosswalk before inserting FK
                cid_valid = None
                if meta.get("canonical_entity_id"):
                    cur.execute(
                        "SELECT canonical_entity_id FROM entity_crosswalk WHERE canonical_entity_id = %s",
                        (meta["canonical_entity_id"],),
                    )
                    if cur.fetchone():
                        cid_valid = meta["canonical_entity_id"]
                cur.execute(
                    """
                    INSERT INTO suspect_packets (
                        packet_id, detector_id, canonical_entity_id, award_identifier,
                        constant_dollars, manifest_json, artifact_sha256s, status
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (packet_id) DO UPDATE SET status = EXCLUDED.status, updated_at = now()
                    """,
                    (
                        meta["packet_id"],
                        "big4_forprofit_prime_engagement",
                        cid_valid,
                        f"ENGAGEMENT:FORPROFIT:{meta['slug'].upper()}",
                        round(meta["exposure_usd"], 2),
                        json.dumps(manifest),
                        artifact_shas,
                        decision.status,
                    ),
                )
                for v in verdicts:
                    recomp_math = {
                        "recomputed_inflow_usd": str(v.recomputed_inflow_usd),
                        "recomputed_outflow_usd": str(v.recomputed_outflow_usd),
                        "recomputed_delta_usd": str(v.recomputed_delta_usd),
                        "entity_identity_confidence": v.entity_identity_confidence,
                        "summary_note": v.summary_note,
                    }
                    cur.execute(
                        """
                        INSERT INTO model_verdicts (
                            packet_id, lab_channel, round_number, verdict_label,
                            recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                        ) VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                        ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                            verdict_label = EXCLUDED.verdict_label,
                            recomputed_math_json = EXCLUDED.recomputed_math_json,
                            citations_json = EXCLUDED.citations_json,
                            harmless_checklist_json = EXCLUDED.harmless_checklist_json
                        """,
                        (
                            v.packet_id,
                            v.lab_channel,
                            v.round_number,
                            v.verdict_label,
                            json.dumps(recomp_math),
                            json.dumps([c.model_dump() for c in v.citations]),
                            json.dumps(v.harmless_checklist.model_dump()),
                        ),
                    )

    result = {
        **meta,
        "routing_status": decision.status,
        "target_channel": decision.target_channel,
        "confirming_labs": list(decision.confirming_labs),
        "dissenting_labs": list(decision.dissenting_labs),
        "arithmetic_verified": decision.arithmetic_verified,
        "verdicts": {v.lab_channel: v.verdict_label for v in verdicts},
        "memo_path": str(memo_path),
        "dossier_path": str(dossier_path),
        "lab_telemetry": lab_telemetry,
    }
    (out_dir / "engagement_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


WAVE2_ESOP_PRIMES: tuple[dict[str, Any], ...] = (
    {
        "slug": "twd_associates",
        "display_name": "TWD & Associates, Inc. (ESOP)",
        "profile_key": "541637078",
        "name_regex": "^TWD ",
        "dol_anchor": "NAME_ZIP:TWD AND ASSOCIATES",
        "dol_ein": "541637078",
        "sec_cik": None,
    },
    {
        "slug": "highlight_technologies",
        "display_name": "Highlight Technologies, Inc. (ESOP)",
        "profile_key": "261329304",
        "name_regex": "^HIGHLIGHT TECHNOLOGIES",
        "dol_anchor": "NAME_ZIP:HIGHLIGHT TECHNOLOGIES",
        "dol_ein": "261329304",
        "sec_cik": None,
    },
    {
        "slug": "westat",
        "display_name": "Westat, Inc. (ESOP)",
        "profile_key": "840529566",
        "name_regex": "^WESTAT",
        "dol_anchor": "NAME_ZIP:WESTAT",
        "dol_ein": "840529566",
        "sec_cik": None,
    },
    {
        "slug": "cdm_smith",
        "display_name": "CDM Smith Inc. (ESOP)",
        "profile_key": "042473650",
        "name_regex": "^(CDM SMITH|CAMP DRESSER)",
        "dol_anchor": "NAME_ZIP:CDM SMITH",
        "dol_ein": "042473650",
        "sec_cik": None,
    },
)


def run_top5_forprofit_engagements() -> list[dict[str, Any]]:
    """Run full 3-lab Big 4 5-Cs engagements on all 5 flagship Beltway FOR_PROFIT primes."""
    results: list[dict[str, Any]] = []
    for spec in TOP5_FORPROFIT_PRIMES:
        print(f"=== Running Big 4 For-Profit Engagement: {spec['display_name']} ===", flush=True)
        res = run_forprofit_prime_engagement(spec)
        print(
            f"  -> {res['routing_status']} ({res['target_channel']}) | verdicts={res['verdicts']} | dossier={res['dossier_path']}",
            flush=True,
        )
        results.append(res)
    summary_p = ENGAGEMENTS_DIR / "top5_forprofit_summary.json"
    summary_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_wave2_esop_engagements() -> list[dict[str, Any]]:
    """Run 3-lab Big 4 ERISA 5-Cs engagements on TWD & Associates + Highlight Technologies + Westat + CDM Smith."""
    results: list[dict[str, Any]] = []
    for spec in WAVE2_ESOP_PRIMES:
        print(f"=== Running Wave-2 ESOP Engagement: {spec['display_name']} ===", flush=True)
        res = run_forprofit_prime_engagement(spec)
        print(
            f"  -> {res['routing_status']} ({res['target_channel']}) | verdicts={res['verdicts']} | dossier={res['dossier_path']}",
            flush=True,
        )
        results.append(res)
    summary_p = ENGAGEMENTS_DIR / "wave2_esop_summary.json"
    summary_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_top5_forprofit_engagements(), indent=2))
