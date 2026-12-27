"""Double-Blind `INDEX_100` Packet Builders for Vein #4 (`BLIND_D01_100` & `BLIND_D04_100`).

1. `build_d01_packet_payload()` (`BLIND_D01_100`):
   - Anchor `100.00 = ORG_MEAN_POST_ASU_ANNUAL_EXPENSE` (TY2019-2025 mean Form 990 Part IX expenses).
   - 3 hydrated tables:
     * `tab_1_capture_curve_index100`: 2009-2025 annual trajectory (revenue, govt grants 1e, total exp,
       program exp, M&G exp, 11g other fees, M&G%, pre/post-ASU 2016-14 marker).
     * `tab_2_award_geography_and_fac_index100`: Federal assistance split pre-2018 vs 2019-2025 (so stale
       post-exit organizations like ACE clear cleanly), Schedule F foreign footprint, and FAC audit years.
     * `tab_3_part7b_and_sched_r_l_index100`: Top tokenized Part VII-B contractors (`VENDOR_01..10`),
       Schedule R related entities (`REL_ORG_01..10`), and Schedule L insider transactions.

2. `build_d04_packet_payload()` (`BLIND_D04_100`):
   - Anchor `100.00 = SINGLE_AUDIT_THRESHOLD_ERA` (`$750,000.00` — the 2 CFR 200.501 threshold, so
     a `$749,000` cliff hugger renders cleanly as `99.87`!).
   - 3 hydrated tables:
     * `tab_1_annual_cliff_and_fac_matrix_index100`: 2016-2025 annual 990 govt grants 1e (`idx100`),
       annualized federal assistance obligations (`idx100`), FAC Single Audit filed flag, cluster FAC flag,
       and `threshold_idx = 100.00`.
     * `tab_2_award_instrument_and_duration_index100`: Tokenized awards (`AWARD_01..15`) explicitly
       labeled `ASST` (subject to 2 CFR 200 Single Audit) vs `CONT` (FAR procurement, exempt from Single
       Audit!), active fiscal-year span, total obligations (`idx100`), outlays (`idx100`), and implied
       annualized burn (`idx100`).
     * `tab_3_organizational_capacity_index100`: Years since IRS BMF ruling, peak YoY revenue multiple,
       paid Part VII officer count, latest M&G%, and Schedule R cluster audit coverage.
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


def _scrub_free_text(text: str | None, max_len: int = 96) -> str:
    if not text:
        return "UNSPECIFIED"
    s = " ".join(str(text).split())
    # Strip agency names / country specifics if embedded in short service descriptors
    for bad in ("USAID", "U.S.A.I.D.", "STATE DEPARTMENT", "DEPARTMENT OF STATE"):
        s = s.replace(bad, "AGENCY").replace(bad.title(), "AGENCY").replace(bad.lower(), "agency")
    return s[:max_len]


def build_d01_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Hydrate BLIND_D01_100 (3 tables) for one Vein #4 `d01` Vanishing Field Dollar target or control."""
    ein = str(row["ein"]).zfill(9)
    irs_c_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    irs_f_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_f.parquet")
    irs_p7b_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7b.parquet")
    irs_sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
    irs_sl_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_l.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")
    norm_dir = parquet_root / "normalized"

    anchor_flt = max(float(row.get("post_asu_mean_exp_usd") or 0.0), 1_000_000.0)
    anchor = Decimal(f"{anchor_flt:.2f}")

    sensitive: list[str] = [
        str(row.get("org_name") or ""),
        ein,
        f"{ein[:2]}-{ein[2:]}",
        "USAID",
        "State Department",
        "Department of State",
    ]

    with memory_duckdb() as conn:
        # Resolve UEIs linked to this EIN
        ueis = [
            str(r[0]).upper()
            for r in conn.execute(
                f"""
                SELECT DISTINCT UPPER(TRIM(uei))
                FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
                WHERE ein = ? AND uei IS NOT NULL AND TRIM(uei) != ''
                """,
                [ein],
            ).fetchall()
        ]
        sensitive.extend(ueis)

        # Tab 1: 2009-2025 Capture Curve (deduplicated per tax_year, tax_period_end)
        curve_rows = conn.execute(
            f"""
            WITH dedup AS (
                SELECT tax_year, tax_period_end,
                       COALESCE(total_revenue, 0.0) AS rev,
                       COALESCE(govt_grants_part_viii_1e, 0.0) AS g1e,
                       COALESCE(total_expenses_part_ix, 0.0) AS exp,
                       COALESCE(program_expenses, 0.0) AS prog,
                       COALESCE(mgmt_general_expenses, 0.0) AS mgmt,
                       COALESCE(other_fees_part_ix_11g, 0.0) AS f11g,
                       ROW_NUMBER() OVER (PARTITION BY tax_year, tax_period_end ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC) AS rn
                FROM read_parquet('{irs_c_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year BETWEEN 2009 AND 2025
            )
            SELECT tax_year, tax_period_end, rev, g1e, exp, prog, mgmt, f11g
            FROM dedup WHERE rn = 1
            ORDER BY tax_year, tax_period_end
            """,
            [ein],
        ).fetchall()

        # Schedule F foreign expenditures by tax_year
        sf_by_yr = {
            int(ty): (float(amt or 0.0), int(cnt or 0))
            for ty, amt, cnt in conn.execute(
                f"""
                SELECT tax_year, SUM(COALESCE(amount_usd, 0.0)), COUNT(*)
                FROM read_parquet('{irs_f_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year BETWEEN 2009 AND 2025
                GROUP BY 1
                """,
                [ein],
            ).fetchall()
        }

        # Tab 2: Federal awards split pre-2018 vs 2019-2025 (so stale exits clear immediately)
        pre18_ob = pre18_out = post19_ob = post19_out = 0.0
        pre18_cnt = post19_cnt = 0
        if ueis:
            uph = ", ".join("?" for _ in ueis)
            awd_split = conn.execute(
                f"""
                WITH all_a AS (
                    SELECT generated_unique_award_id,
                           COALESCE(net_obligated, 0.0) AS ob,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl,
                           TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER) AS last_fy
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                    UNION ALL
                    SELECT generated_unique_award_id,
                           COALESCE(net_obligated, 0.0) AS ob,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl,
                           TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER) AS last_fy
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph}) AND awarding_agency_code IN ('072', '019', '077')
                )
                SELECT
                    CASE WHEN COALESCE(last_fy, 2018) <= 2018 THEN 'PRE_2019' ELSE 'POST_2019' END AS era,
                    COUNT(*),
                    SUM(ob),
                    SUM(outl)
                FROM all_a
                GROUP BY 1
                """,
                ueis + ueis,
            ).fetchall()
            for era, cnt, ob, outl in awd_split:
                if era == "PRE_2019":
                    pre18_cnt, pre18_ob, pre18_out = int(cnt), float(ob or 0.0), float(outl or 0.0)
                else:
                    post19_cnt, post19_ob, post19_out = int(cnt), float(ob or 0.0), float(outl or 0.0)

        # FAC Single Audit history
        fac_years = [
            int(r[0])
            for r in conn.execute(
                f"""
                SELECT DISTINCT TRY_CAST(audit_year AS INTEGER)
                FROM read_parquet('{fac_p}')
                WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
                  AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2015 AND 2025
                ORDER BY 1
                """,
                [ein],
            ).fetchall()
        ]

        # Tab 3: Top Part VII-B contractors (2019-2025), Schedule R related entities, Schedule L insider rows
        p7b_rows = conn.execute(
            f"""
            SELECT contractor_name_norm, MAX(services_desc), COUNT(DISTINCT tax_year), SUM(COALESCE(compensation_amt, 0.0))
            FROM read_parquet('{irs_p7b_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year >= 2019 AND contractor_name_norm IS NOT NULL
            GROUP BY 1
            ORDER BY 4 DESC
            LIMIT 10
            """,
            [ein],
        ).fetchall()

        sr_rows = conn.execute(
            f"""
            SELECT related_org_name_norm, MAX(schedule_r_part), MAX(entity_or_tx_type),
                   COUNT(DISTINCT tax_year), MAX(COALESCE(eoy_assets_usd, 0.0))
            FROM read_parquet('{irs_sr_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year >= 2019 AND related_org_name_norm IS NOT NULL
            GROUP BY 1
            ORDER BY 5 DESC, 4 DESC
            LIMIT 10
            """,
            [ein],
        ).fetchall()

        sl_rows = conn.execute(
            f"""
            SELECT tax_year, schedule_l_part, relationship_desc,
                   COALESCE(transaction_amount, 0.0), COALESCE(balance_due_amount, 0.0)
            FROM read_parquet('{irs_sl_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year >= 2019
            ORDER BY tax_year DESC, 4 DESC
            LIMIT 10
            """,
            [ein],
        ).fetchall()

    tab1: list[dict[str, Any]] = []
    for ty, tpe, rev, g1e, exp, prog, mgmt, f11g in curve_rows:
        ty_i = int(ty)
        exp_f = float(exp or 0.0)
        mgmt_f = float(mgmt or 0.0)
        prog_f = float(prog or 0.0)
        f11g_f = float(f11g or 0.0)
        sf_amt, sf_cnt = sf_by_yr.get(ty_i, (0.0, 0))
        tab1.append(
            {
                "tax_year": ty_i,
                "tax_period_end": str(tpe or ""),
                "accounting_regime": "POST_ASU_2016_14" if ty_i >= 2019 else "PRE_ASU_2016_14",
                "total_revenue_idx100": scale_decimal_to_index100(float(rev or 0.0), anchor),
                "govt_grants_1e_idx100": scale_decimal_to_index100(float(g1e or 0.0), anchor),
                "total_expenses_idx100": scale_decimal_to_index100(exp_f, anchor),
                "program_expenses_idx100": scale_decimal_to_index100(prog_f, anchor),
                "mgmt_general_idx100": scale_decimal_to_index100(mgmt_f, anchor),
                "other_fees_11g_idx100": scale_decimal_to_index100(f11g_f, anchor),
                "sched_f_foreign_idx100": scale_decimal_to_index100(sf_amt, anchor),
                "sched_f_row_count": sf_cnt,
                "mgmt_pct": round(mgmt_f * 100.0 / exp_f, 1) if exp_f > 0 else 0.0,
                "fees_11g_pct": round(f11g_f * 100.0 / exp_f, 1) if exp_f > 0 else 0.0,
                "sched_f_pct_of_exp": round(sf_amt * 100.0 / exp_f, 1) if exp_f > 0 else 0.0,
            }
        )

    tab2 = {
        "pre_2019_federal_era": {
            "award_count": pre18_cnt,
            "net_oblig_idx100": scale_decimal_to_index100(pre18_ob, anchor),
            "effective_outlay_idx100": scale_decimal_to_index100(pre18_out, anchor),
        },
        "post_2019_federal_era": {
            "award_count": post19_cnt,
            "net_oblig_idx100": scale_decimal_to_index100(post19_ob, anchor),
            "effective_outlay_idx100": scale_decimal_to_index100(post19_out, anchor),
        },
        "has_active_post_2019_federal_aid": post19_cnt > 0 and (post19_ob > 0 or post19_out > 0),
        "post_2019_sched_f_total_idx100": scale_decimal_to_index100(float(row.get("post_2019_sched_f_sum_usd") or 0.0), anchor),
        "post_2019_sched_f_years_reported": int(row.get("post_2019_sched_f_years") or 0),
        "fac_single_audit_years_2015_2025": fac_years,
    }

    p7b_raw = []
    for idx_v, (cname, sdesc, yrs, amt) in enumerate(p7b_rows, 1):
        if cname and len(str(cname)) >= 6:
            sensitive.append(str(cname))
        p7b_raw.append(
            {
                "vendor_token": f"VENDOR_{idx_v:02d}",
                "service_category": _scrub_free_text(sdesc, 64),
                "years_paid_2019_2025": int(yrs or 0),
                "comp_usd": float(amt or 0.0),
            }
        )
    p7b_scaled, p7b_foot = hamilton_scale_rows_to_index100(p7b_raw, "comp_usd", anchor, output_key="total_comp_idx100")
    for r in p7b_scaled:
        r.pop("comp_usd", None)

    sr_toks = []
    for idx_r, (rname, spart, etype, yrs, eoy_a) in enumerate(sr_rows, 1):
        if rname and len(str(rname)) >= 6:
            sensitive.append(str(rname))
        sr_toks.append(
            {
                "related_org_token": f"REL_ORG_{idx_r:02d}",
                "schedule_r_part": str(spart or "UNSPECIFIED"),
                "entity_type": _scrub_free_text(etype, 48),
                "years_reported_2019_2025": int(yrs or 0),
                "max_eoy_assets_idx100": scale_decimal_to_index100(float(eoy_a or 0.0), anchor),
            }
        )

    sl_toks = [
        {
            "insider_tx_token": f"INSIDER_TX_{idx_l:02d}",
            "tax_year": int(ty or 0),
            "schedule_l_part": str(slp or "UNSPECIFIED"),
            "tx_amount_idx100": scale_decimal_to_index100(float(tamt or 0.0), anchor),
            "balance_due_idx100": scale_decimal_to_index100(float(bamt or 0.0), anchor),
        }
        for idx_l, (ty, slp, _rdesc, tamt, bamt) in enumerate(sl_rows, 1)
    ]

    payload = {
        "packet_schema": "BLIND_D01_100",
        "subject_token": "ORG_TARGET",
        "anchor_definition": "ORG_MEAN_POST_ASU_ANNUAL_EXPENSE = 100.00",
        "audit_questions": [
            "1. Did ORG_TARGET experience a persistent post-ASU 2016-14 (TY2019+) structural jump in Management & General overhead or Part IX Line 11g outside consulting fees while retaining active federal grant inflows?",
            "2. Or is the apparent M&G spike explained by a benign structural factor: (a) FASB ASU 2016-14 accounting reclassification in 2018-2019, (b) stale pre-2019 federal exit with zero active post-2019 federal aid, (c) mission-native impact lending / capital-deployment Schedule F structure, or (d) temporary pandemic/wind-down denominator contraction?",
            "3. Does Schedule F foreign fieldwork reporting align with active post-2019 federal inflows and Part VII-B vendor concentration?",
        ],
        "harmless_accounting_rules": [
            "RULE_1_ASU_2016_14_RECLASSIFICATION: One-time M&G ratio step-ups in TY2018-TY2019 under FASB ASU 2016-14 are benign unless M&G continues climbing into TY2021-TY2024 or exceeds 35% alongside active federal aid.",
            "RULE_2_STALE_PRE_2019_FEDERAL_EXIT: If post_2019_federal_era shows zero active federal awards and govt_grants_1e is negligible post-2019, historical federal awards do not support a current taxpayer-overhead capture claim — return BENIGN or INSUFFICIENT_EVIDENCE.",
            "RULE_3_IMPACT_LENDING_CAPITAL_DEPLOYER: If Schedule F shows sustained, large post-2019 foreign program deployment (>=50% of annual expenses) consistent with an impact lender or loan-guarantee fund while FAC audits are clean and M&G rises moderately due to capital/credit-risk administration, do NOT misclassify as overhead extraction.",
            "RULE_4_DENOMINATOR_SHOCK_VS_EXTRACTION: Verify whether nominal M&G index actually increased or merely held fixed while total program expenses collapsed during a grant wind-down.",
        ],
        "tab_1_capture_curve_index100": tab1,
        "tab_2_award_geography_and_fac_index100": tab2,
        "tab_3_part7b_and_sched_r_l_index100": {
            "top_part7b_contractors_2019_2025": p7b_scaled,
            "part7b_footing_check": p7b_foot,
            "schedule_r_related_entities_2019_2025": sr_toks,
            "schedule_l_insider_transactions_2019_2025": sl_toks,
        },
    }

    prior = StatisticalPrior(
        archetype="V4_D01_VANISHING_FIELD_DOLLAR",
        magnitude_band=_band(anchor),
        scrutiny_index=0.10,
        orthogonal_families_observed=3,
        orthogonal_families_active=2 if not row.get("is_negative_control") else 1,
        calibrated_surprise_bits=3.4 if not row.get("is_negative_control") else 1.2,
        scrutiny_discounted_score=2.8 if not row.get("is_negative_control") else 0.9,
        archetype_bh_q_value=0.05 if not row.get("is_negative_control") else 0.35,
    )
    return payload, anchor, sensitive, prior


def build_d04_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Hydrate BLIND_D04_100 (3 tables, anchor = $750,000 Single Audit threshold) for one Vein #4 `d04` target/control."""
    ein = str(row["ein"]).zfill(9)
    irs_c_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")
    irs_p7_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_part7.parquet")
    irs_sr_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_r.parquet")
    fac_p = _esc(parquet_root / "fac" / "fac_single_audits.parquet")
    bmf_p = _esc(parquet_root / "irs_eo_bmf.parquet")
    norm_dir = parquet_root / "normalized"

    # Anchor = $750,000.00 (2 CFR 200.501 Single Audit threshold for FY2016-2024; $749K renders cleanly as 99.87!)
    anchor = Decimal("750000.00")

    sensitive: list[str] = [
        str(row.get("org_name") or ""),
        ein,
        f"{ein[:2]}-{ein[2:]}",
        "USAID",
        "State Department",
        "Department of State",
    ]

    with memory_duckdb() as conn:
        ueis = [
            str(r[0]).upper()
            for r in conn.execute(
                f"""
                SELECT DISTINCT UPPER(TRIM(uei))
                FROM read_parquet('{_esc(norm_dir / "entity_crosswalk.parquet")}')
                WHERE ein = ? AND uei IS NOT NULL AND TRIM(uei) != ''
                """,
                [ein],
            ).fetchall()
        ]
        sensitive.extend(ueis)

        # Schedule R related EINs for consolidated Single Audit check
        rel_eins = [
            str(r[0]).zfill(9)
            for r in conn.execute(
                f"""
                SELECT DISTINCT LPAD(REGEXP_REPLACE(CAST(related_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0')
                FROM read_parquet('{irs_sr_glob}', union_by_name=true)
                WHERE ein = ? AND related_ein IS NOT NULL AND LENGTH(REGEXP_REPLACE(CAST(related_ein AS VARCHAR), '[^0-9]', '', 'g')) >= 7
                """,
                [ein],
            ).fetchall()
        ]
        cluster_eins = sorted(set([ein] + rel_eins))
        for re_i in rel_eins:
            sensitive.append(re_i)
            sensitive.append(f"{re_i[:2]}-{re_i[2:]}")

        # Own and cluster FAC Single Audit years (2016-2025)
        own_fac_yrs = {
            int(r[0])
            for r in conn.execute(
                f"""
                SELECT DISTINCT TRY_CAST(audit_year AS INTEGER)
                FROM read_parquet('{fac_p}')
                WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
                  AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2016 AND 2025
                """,
                [ein],
            ).fetchall()
        }
        cph = ", ".join("?" for _ in cluster_eins)
        cluster_fac_yrs = {
            int(r[0])
            for r in conn.execute(
                f"""
                SELECT DISTINCT TRY_CAST(audit_year AS INTEGER)
                FROM read_parquet('{fac_p}')
                WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') IN ({cph})
                  AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2016 AND 2025
                """,
                cluster_eins,
            ).fetchall()
        }

        # Form 990 annual panel 2016-2025
        c_rows = conn.execute(
            f"""
            WITH dedup AS (
                SELECT tax_year, tax_period_end,
                       COALESCE(total_revenue, 0.0) AS rev,
                       COALESCE(govt_grants_part_viii_1e, 0.0) AS g1e,
                       COALESCE(total_expenses_part_ix, 0.0) AS exp,
                       COALESCE(mgmt_general_expenses, 0.0) AS mgmt,
                       ROW_NUMBER() OVER (PARTITION BY tax_year, tax_period_end ORDER BY COALESCE(total_revenue, 0.0) DESC) AS rn
                FROM read_parquet('{irs_c_glob}', union_by_name=true)
                WHERE ein = ? AND tax_year BETWEEN 2016 AND 2025
            )
            SELECT tax_year, tax_period_end, rev, g1e, exp, mgmt
            FROM dedup WHERE rn = 1
            ORDER BY tax_year, tax_period_end
            """,
            [ein],
        ).fetchall()

        # Award-level ASST vs CONT breakdown + active span + implied annual burn
        awd_rows: list[tuple[Any, ...]] = []
        annual_asst_ob: dict[int, float] = {}
        if ueis:
            uph = ", ".join("?" for _ in ueis)
            awd_rows = conn.execute(
                f"""
                WITH all_a AS (
                    SELECT generated_unique_award_id,
                           CASE WHEN generated_unique_award_id LIKE 'ASST_%' THEN 'ASST_FEDERAL_GRANT'
                                WHEN generated_unique_award_id LIKE 'CONT_%' THEN 'CONT_FAR_CONTRACT'
                                ELSE 'OTHER' END AS instrument_type,
                           COALESCE(min_fiscal_year, TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER), 2020) AS min_fy,
                           COALESCE(max_fiscal_year, TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER), 2020) AS max_fy,
                           COALESCE(net_obligated, 0.0) AS ob,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                    UNION ALL
                    SELECT generated_unique_award_id,
                           CASE WHEN generated_unique_award_id LIKE 'ASST_%' THEN 'ASST_FEDERAL_GRANT'
                                WHEN generated_unique_award_id LIKE 'CONT_%' THEN 'CONT_FAR_CONTRACT'
                                ELSE 'OTHER' END AS instrument_type,
                           COALESCE(min_fiscal_year, TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER), 2020) AS min_fy,
                           COALESCE(max_fiscal_year, TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER), 2020) AS max_fy,
                           COALESCE(net_obligated, 0.0) AS ob,
                           COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS outl
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                )
                SELECT generated_unique_award_id, instrument_type, min_fy, max_fy, ob, outl
                FROM all_a
                WHERE ob > 0 OR outl > 0
                ORDER BY GREATEST(ob, outl) DESC
                LIMIT 20
                """,
                ueis + ueis,
            ).fetchall()

            for fy_r, ob_r in conn.execute(
                f"""
                SELECT TRY_CAST(fiscal_year AS INTEGER) AS fy, SUM(COALESCE(federal_action_obligation, 0.0))
                FROM read_parquet('{_esc(parquet_root / "usaspending_prime" / "decade=*" / "fy=*" / "agency=*_assistance.parquet")}', union_by_name=true)
                WHERE UPPER(TRIM(recipient_uei)) IN ({uph})
                  AND generated_unique_award_id LIKE 'ASST_%'
                  AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2016 AND 2025
                GROUP BY 1
                """,
                ueis,
            ).fetchall():
                if fy_r is not None:
                    annual_asst_ob[int(fy_r)] = float(ob_r or 0.0)

        # Organizational capacity: BMF ruling date + paid Part VII officers
        bmf_r = conn.execute(
            f"SELECT ruling_yyyymm, ntee_code FROM read_parquet('{bmf_p}') WHERE ein = ? LIMIT 1",
            [ein],
        ).fetchone()
        p7_r = conn.execute(
            f"""
            SELECT
                COUNT(DISTINCT CASE WHEN COALESCE(reportable_comp_org, 0.0) > 0 THEN person_name_norm END) AS paid_officers,
                COUNT(DISTINCT person_name_norm) AS total_officers,
                COALESCE(SUM(COALESCE(reportable_comp_org, 0.0)), 0.0) AS sum_comp_latest
            FROM read_parquet('{irs_p7_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year = (
                SELECT MAX(tax_year) FROM read_parquet('{irs_p7_glob}', union_by_name=true) WHERE ein = ?
            )
            """,
            [ein, ein],
        ).fetchone()

    # Build Tab 1: Annual cliff & FAC matrix
    tab1: list[dict[str, Any]] = []
    prev_rev: float | None = None
    max_yoy_mult = 1.0
    latest_mgmt_pct = 0.0
    years_seen: set[int] = set()
    for ty, tpe, rev, g1e, exp, mgmt in c_rows:
        ty_i = int(ty)
        years_seen.add(ty_i)
        rev_f, g1e_f, exp_f, mgmt_f = float(rev or 0.0), float(g1e or 0.0), float(exp or 0.0), float(mgmt or 0.0)
        if prev_rev and prev_rev > 10_000.0 and rev_f > 0:
            max_yoy_mult = max(max_yoy_mult, rev_f / prev_rev)
        if rev_f > 0:
            prev_rev = rev_f
        if exp_f > 0:
            latest_mgmt_pct = round(mgmt_f * 100.0 / exp_f, 1)
        asst_ob_yr = annual_asst_ob.get(ty_i, 0.0)
        tab1.append(
            {
                "tax_year": ty_i,
                "tax_period_end": str(tpe or ""),
                "single_audit_threshold_idx100": 100.00,
                "govt_grants_1e_idx100": scale_decimal_to_index100(g1e_f, anchor),
                "total_revenue_idx100": scale_decimal_to_index100(rev_f, anchor),
                "asst_grant_oblig_yr_idx100": scale_decimal_to_index100(asst_ob_yr, anchor),
                "own_fac_audit_filed": ty_i in own_fac_yrs,
                "cluster_fac_audit_filed": ty_i in cluster_fac_yrs,
                "in_cliff_zone_90_to_100": 680_000.0 <= g1e_f < 750_000.0,
                "above_threshold_100": g1e_f >= 750_000.0,
            }
        )
    # Append any post-2019 years where ASST grants were obligated even if 990 is missing (filing blackout!)
    for fy_extra in sorted(annual_asst_ob):
        if fy_extra not in years_seen and annual_asst_ob[fy_extra] > 0:
            tab1.append(
                {
                    "tax_year": fy_extra,
                    "tax_period_end": "MISSING_990_FILING",
                    "single_audit_threshold_idx100": 100.00,
                    "govt_grants_1e_idx100": None,
                    "total_revenue_idx100": None,
                    "asst_grant_oblig_yr_idx100": scale_decimal_to_index100(annual_asst_ob[fy_extra], anchor),
                    "own_fac_audit_filed": fy_extra in own_fac_yrs,
                    "cluster_fac_audit_filed": fy_extra in cluster_fac_yrs,
                    "in_cliff_zone_90_to_100": False,
                    "above_threshold_100": annual_asst_ob[fy_extra] >= 750_000.0,
                }
            )
    tab1.sort(key=lambda r: (r["tax_year"], r["tax_period_end"]))

    # Build Tab 2: Award instrument & annualized duration
    tab2_awards: list[dict[str, Any]] = []
    tot_asst_annualized_usd = 0.0
    tot_cont_usd = 0.0
    for idx_a, (aid, itype, min_fy, max_fy, ob, outl) in enumerate(awd_rows, 1):
        sensitive.append(str(aid))
        span_yrs = max(1, int(max_fy or 2020) - int(min_fy or 2020) + 1)
        ob_f, outl_f = float(ob or 0.0), float(outl or 0.0)
        ann_burn = max(ob_f, outl_f) / span_yrs
        if itype == "ASST_FEDERAL_GRANT":
            tot_asst_annualized_usd += ann_burn
        elif itype == "CONT_FAR_CONTRACT":
            tot_cont_usd += ob_f
        tab2_awards.append(
            {
                "award_token": f"AWARD_{idx_a:02d}",
                "instrument_type": str(itype),
                "subject_to_2cfr200_single_audit": itype == "ASST_FEDERAL_GRANT",
                "active_fy_span_years": span_yrs,
                "first_fy": int(min_fy or 0),
                "latest_fy": int(max_fy or 0),
                "net_oblig_idx100": scale_decimal_to_index100(ob_f, anchor),
                "effective_outlay_idx100": scale_decimal_to_index100(outl_f, anchor),
                "implied_annual_burn_idx100": scale_decimal_to_index100(ann_burn, anchor),
            }
        )

    ruling_ym = str(bmf_r[0]) if bmf_r and bmf_r[0] else ""
    ruling_yr = int(ruling_ym[:4]) if len(ruling_ym) >= 4 and ruling_ym[:4].isdigit() else None
    tab3 = {
        "ruling_year": ruling_yr,
        "years_since_ruling_as_of_2025": (2025 - ruling_yr) if ruling_yr else None,
        "ntee_major_code": str(bmf_r[1])[:1] if bmf_r and bmf_r[1] else "UNKNOWN",
        "peak_yoy_revenue_multiple": round(max_yoy_mult, 2),
        "latest_paid_part7_officer_count": int(p7_r[0] or 0) if p7_r else 0,
        "latest_total_part7_officer_count": int(p7_r[1] or 0) if p7_r else 0,
        "latest_part7_comp_idx100": scale_decimal_to_index100(float(p7_r[2] or 0.0), anchor) if p7_r else 0.0,
        "latest_mgmt_general_pct": latest_mgmt_pct,
        "schedule_r_cluster_size": len(cluster_eins),
        "own_fac_years_count_2016_2025": len(own_fac_yrs),
        "cluster_fac_years_count_2016_2025": len(cluster_fac_yrs),
        "total_asst_oblig_idx100": scale_decimal_to_index100(float(row.get("asst_oblig_usd") or 0.0), anchor),
        "total_cont_far_oblig_idx100": scale_decimal_to_index100(float(row.get("cont_oblig_usd") or 0.0), anchor),
        "sum_asst_implied_annual_burn_idx100": scale_decimal_to_index100(tot_asst_annualized_usd, anchor),
    }

    payload = {
        "packet_schema": "BLIND_D04_100",
        "subject_token": "ORG_TARGET",
        "anchor_definition": "SINGLE_AUDIT_THRESHOLD_ERA = 100.00 (2 CFR 200.501 threshold = 100.00 index units)",
        "audit_questions": [
            "1. Did ORG_TARGET exceed 100.00 index units in annual federal financial assistance (ASST grants / Form 990 Line 1e) without any own or Schedule-R consolidated FAC Single Audit — OR cluster suspiciously in the 90.00–99.99 cliff zone immediately below 100.00 across multiple years — OR experience an extreme capacity shock / filing blackout after receiving federal grants?",
            "2. Check instrument type FIRST: are the federal dollars actually FAR procurement contracts (`CONT_FAR_CONTRACT`, exempt from 2 CFR 200 Single Audit) rather than federal financial assistance (`ASST_FEDERAL_GRANT`)?",
            "3. Check multi-year annualization SECOND: when a multi-year grant is divided across its active fiscal-year span, does actual annual expenditure stay strictly below 100.00?",
        ],
        "harmless_accounting_rules": [
            "RULE_1_FAR_CONTRACTS_EXEMPT: Procurement contracts (`CONT_FAR_CONTRACT`) are governed by the FAR, NOT 2 CFR 200.501 Single Audit rules. If `total_asst_oblig_idx100` is near 0 while `total_cont_far_oblig_idx100` is large, zero FAC Single Audits is 100% lawful — return BENIGN.",
            "RULE_2_MULTI_YEAR_ANNUALIZATION: A 3-to-5 year grant whose cumulative obligation exceeds 100.00 but whose implied annual expenditure (`implied_annual_burn_idx100`) and annual Form 990 Line 1e remain strictly below 100.00 does NOT trigger a Single Audit — return BENIGN.",
            "RULE_3_STATE_OR_LOCAL_LINE_1E_CONFOUNDER: Form 990 Part VIII Line 1e includes State, local, and foreign government grants as well as federal grants. Only federal financial assistance triggers a 2 CFR 200 Single Audit; corroborate Line 1e against `tab_2_award_instrument_and_duration_index100`.",
            "RULE_4_CONSOLIDATED_SCHEDULE_R_AUDIT: If `cluster_fac_audit_filed` is True even when `own_fac_audit_filed` is False, the parent/sister Schedule R consolidated audit satisfies 2 CFR 200.501 — return BENIGN.",
        ],
        "tab_1_annual_cliff_and_fac_matrix_index100": tab1,
        "tab_2_award_instrument_and_duration_index100": tab2_awards,
        "tab_3_organizational_capacity_index100": tab3,
    }

    prior = StatisticalPrior(
        archetype="V4_D04_CAPACITY_AND_NOTCH_BUNCHING",
        magnitude_band="BAND_1M_5M",
        scrutiny_index=0.05,
        orthogonal_families_observed=3,
        orthogonal_families_active=2 if not row.get("is_negative_control") else 1,
        calibrated_surprise_bits=3.6 if not row.get("is_negative_control") else 1.0,
        scrutiny_discounted_score=3.1 if not row.get("is_negative_control") else 0.7,
        archetype_bh_q_value=0.04 if not row.get("is_negative_control") else 0.45,
    )
    return payload, anchor, sensitive, prior
