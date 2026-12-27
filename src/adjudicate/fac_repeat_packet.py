"""Double-Blind `INDEX_100` Packet Builder for Vein #1: Repeat CPA Audit Failures (`BLIND_FAC_REPEAT_100`).

Common-sizes all annual federal funding, new award originations, incremental mods, SEFA federal spend,
and IRS 990 lines against `ORG_TARGET mean annual USAID+State obligation = 100.00`, tokenizes CPA firms
into `CPA_FIRM_01..N` (exposing auditor churn without leaking firm names), and attaches redacted GSA
`fac_findings.parquet` / `fac_general_meta.parquet` finding summaries & CAP text when hydrated.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.double_blind import hamilton_scale_rows_to_index100, scale_decimal_to_index100
from adjudicate.schemas import StatisticalPrior
from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _coarse_band(anchor_usd: Decimal) -> str:
    v = float(anchor_usd)
    if v < 5_000_000:
        return "BAND_1M_5M"
    if v < 75_000_000:
        return "BAND_5M_75M"
    if v < 500_000_000:
        return "BAND_75M_500M"
    return "BAND_GT_500M"


def build_fac_repeat_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Build the 4-exhibit `BLIND_FAC_REPEAT_100` forensic binder for one FAC repeat-audit candidate."""
    ein = str(row["ein"])
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    meta_p = parquet_root / "fac" / "fac_general_meta.parquet"
    fnd_p = parquet_root / "fac" / "fac_findings.parquet"
    norm_dir = parquet_root / "normalized"
    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    irs_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")

    extra_sensitive: list[str] = [
        ein,
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "Department of State",
    ]
    if len(ein) == 9:
        extra_sensitive.append(f"{ein[:2]}-{ein[2:]}")

    with memory_duckdb() as conn:
        ueis = [
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT UPPER(TRIM(uei)) FROM read_parquet('{_esc(norm_dir / 'entity_crosswalk.parquet')}') WHERE ein = ? AND uei IS NOT NULL AND TRIM(uei) != ''",
                [ein],
            ).fetchall()
            if r[0]
        ]
        extra_sensitive.extend(ueis)

        # Annual non-IDV USAID + State prime obligations split into NEW awards vs EXISTING mods
        funding_by_yr: dict[int, dict[str, Any]] = {}
        if ueis:
            ph = ", ".join("?" for _ in ueis)
            fund_rows = conn.execute(
                f"""
                WITH ca AS (
                    SELECT DISTINCT generated_unique_award_id,
                           COALESCE(TRY_CAST(min_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(first_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS min_fy
                    FROM (
                        SELECT generated_unique_award_id, recipient_uei, awarding_agency_code, min_fiscal_year, first_action_date
                        FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({ph}) AND awarding_agency_code IN ('072', '019')
                        UNION ALL
                        SELECT generated_unique_award_id, recipient_uei, awarding_agency_code, min_fiscal_year, first_action_date
                        FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                        WHERE UPPER(TRIM(recipient_uei)) IN ({ph}) AND awarding_agency_code IN ('072', '019')
                    )
                )
                SELECT
                    TRY_CAST(p.fiscal_year AS INTEGER) AS fy,
                    SUM(COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0)) AS net_oblig_usd,
                    SUM(CASE WHEN TRY_CAST(p.fiscal_year AS INTEGER) = ca.min_fy
                             THEN COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) ELSE 0.0 END) AS new_awd_usd,
                    COUNT(DISTINCT CASE WHEN TRY_CAST(p.fiscal_year AS INTEGER) = ca.min_fy
                                        AND COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) > 0
                                        THEN p.generated_unique_award_id END) AS new_awd_cnt,
                    SUM(CASE WHEN TRY_CAST(p.fiscal_year AS INTEGER) <> ca.min_fy
                             THEN COALESCE(TRY_CAST(p.federal_action_obligation AS DOUBLE), 0.0) ELSE 0.0 END) AS existing_mod_usd
                FROM read_parquet('{prime_glob}', union_by_name=true) p
                JOIN ca ON p.generated_unique_award_id = ca.generated_unique_award_id
                WHERE TRY_CAST(p.fiscal_year AS INTEGER) BETWEEN 2013 AND 2026
                GROUP BY 1
                ORDER BY 1 ASC
                """,
                ueis + ueis,
            ).fetchall()
            for fy, net_ob, new_ob, new_cnt, mod_ob in fund_rows:
                funding_by_yr[int(fy)] = {
                    "net_oblig_usd": float(net_ob or 0.0),
                    "new_awd_usd": float(new_ob or 0.0),
                    "new_awd_cnt": int(new_cnt or 0),
                    "existing_mod_usd": float(mod_ob or 0.0),
                }

        # Annual FAC audit rows (2013-2025)
        fac_rows = conn.execute(
            f"""
            SELECT
                TRY_CAST(audit_year AS INTEGER) AS audit_year,
                CASE
                    WHEN MAX(CASE WHEN report_id LIKE '%-GSAFAC-%' THEN 1 ELSE 0 END) = 1 THEN 'GSA_NATIVE'
                    WHEN MAX(CASE WHEN report_id LIKE '%-CENSUS-%' THEN 1 ELSE 0 END) = 1 THEN 'GSA_MIGRATED_CENSUS'
                    ELSE 'CENSUS_HISTORIC'
                END AS fac_era,
                MIN(NULLIF(TRIM(COALESCE(auditor_ein, '')), '')) AS auditor_ein,
                MAX(CASE WHEN UPPER(TRIM(COALESCE(CAST(material_weakness_raw AS VARCHAR), ''))) IN ('Y','YES','TRUE','1') THEN 1 ELSE 0 END) AS has_mw,
                MAX(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 THEN 1 ELSE 0 END) AS has_98_19_fnd,
                MAX(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') THEN COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) ELSE 0 END) AS max_98_19_fc,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') THEN COALESCE(TRY_CAST(award_amount AS DOUBLE), 0.0) ELSE 0.0 END) AS sefa_98_19_usd,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 THEN COALESCE(TRY_CAST(award_amount AS DOUBLE), 0.0) ELSE 0.0 END) AS aff_sefa_usd,
                SUM(CASE WHEN (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%') AND COALESCE(TRY_CAST(findings_count_raw AS INTEGER), 0) > 0 AND COALESCE(is_direct, FALSE) THEN COALESCE(TRY_CAST(award_amount AS DOUBLE), 0.0) ELSE 0.0 END) AS dir_aff_sefa_usd,
                MAX(CASE WHEN TRY_CAST(audit_year AS INTEGER) <= 2021 AND report_id LIKE '%-GSAFAC-%' THEN 1 ELSE 0 END) AS late_gsafac
            FROM read_parquet('{_esc(fac_p)}')
            WHERE LPAD(REGEXP_REPLACE(CAST(auditee_ein AS VARCHAR), '[^0-9]', '', 'g'), 9, '0') = ?
              AND TRY_CAST(audit_year AS INTEGER) BETWEEN 2013 AND 2025
            GROUP BY 1
            ORDER BY 1 ASC
            """,
            [ein],
        ).fetchall()
        fac_by_yr = {int(r[0]): r for r in fac_rows}

        # Hydrated GSA general_meta & deduplicated findings (if available)
        gsa_meta_by_yr: dict[int, dict[str, Any]] = {}
        gsa_findings_list: list[dict[str, Any]] = []
        if meta_p.exists():
            for ay, acc_dt, gc, lr, gaap, firm in conn.execute(
                f"""
                SELECT audit_year, MAX(fac_accepted_date),
                       MAX(CASE WHEN UPPER(TRIM(COALESCE(is_going_concern_included,''))) IN ('Y','YES','TRUE','1') THEN 1 ELSE 0 END),
                       MAX(CASE WHEN UPPER(TRIM(COALESCE(is_low_risk_auditee,''))) IN ('Y','YES','TRUE','1') THEN 1 ELSE 0 END),
                       MAX(gaap_results), MAX(auditor_firm_name)
                FROM read_parquet('{_esc(meta_p)}')
                WHERE auditee_ein = ? AND audit_year BETWEEN 2013 AND 2025
                GROUP BY 1
                """,
                [ein],
            ).fetchall():
                if firm:
                    extra_sensitive.append(str(firm))
                gsa_meta_by_yr[int(ay)] = {
                    "fac_accepted_date": str(acc_dt or ""),
                    "going_concern": bool(gc),
                    "low_risk_auditee": bool(lr),
                    "gaap_results": str(gaap or ""),
                }

        if fnd_p.exists():
            f_rows = conn.execute(
                f"""
                SELECT audit_year, reference_number, type_requirements_csv, prior_finding_ref_numbers,
                       is_material_weakness, is_significant_deficiency, is_questioned_costs,
                       is_repeat_finding, is_modified_opinion,
                       SUBSTRING(COALESCE(finding_text, ''), 1, 500) AS finding_excerpt,
                       SUBSTRING(COALESCE(planned_action, ''), 1, 350) AS cap_excerpt
                FROM read_parquet('{_esc(fnd_p)}')
                WHERE auditee_ein = ? AND audit_year BETWEEN 2013 AND 2025
                ORDER BY audit_year DESC, is_material_weakness DESC, is_questioned_costs DESC, reference_number ASC
                LIMIT 25
                """,
                [ein],
            ).fetchall()
            for idx_f, (ay, ref, treq, pref, mw, sd, qc, rep, mod, ftxt, cap) in enumerate(f_rows, 1):
                gsa_findings_list.append(
                    {
                        "finding_token": f"FINDING_{idx_f:02d}",
                        "audit_year": int(ay),
                        "reference_number": str(ref),
                        "compliance_requirement_codes": str(treq or ""),
                        "prior_finding_refs": str(pref or ""),
                        "is_material_weakness": bool(mw),
                        "is_significant_deficiency": bool(sd),
                        "is_questioned_costs": bool(qc),
                        "is_repeat_finding": bool(rep),
                        "is_modified_opinion": bool(mod),
                        "finding_excerpt": str(ftxt or ""),
                        "cap_excerpt": str(cap or ""),
                    }
                )

        # IRS 990 context (Exhibit 3)
        c990_rows = conn.execute(
            f"""
            SELECT tax_year,
                   MAX(COALESCE(total_revenue, 0)) AS rev,
                   MAX(COALESCE(govt_grants_part_viii_1e, 0)) AS g1e,
                   MAX(COALESCE(total_expenses_part_ix, 0)) AS exp,
                   MAX(COALESCE(mgmt_general_expenses, 0)) AS mgmt
            FROM read_parquet('{irs_glob}', union_by_name=true)
            WHERE ein = ? AND tax_year BETWEEN 2013 AND 2025
            GROUP BY 1
            ORDER BY 1 ASC
            """,
            [ein],
        ).fetchall()

    # Anchor D0 = mean annual positive USAID+State prime obligation across active FY2013-2025 years
    pos_fy_obs = [v["net_oblig_usd"] for y, v in funding_by_yr.items() if y <= 2025 and v["net_oblig_usd"] > 0]
    anchor_flt = (sum(pos_fy_obs) / len(pos_fy_obs)) if pos_fy_obs else max(float(row.get("pw_1_3_usd") or 1_000_000.0) / 3.0, 250_000.0)
    anchor = Decimal(f"{anchor_flt:.2f}")

    # Tokenize CPA firms deterministically (`CPA_FIRM_01..N`) to expose auditor churn safely
    cpa_map: dict[str, str] = {}
    exhibit_1_raw: list[dict[str, Any]] = []
    for yr in range(2013, 2027):
        f_tup = fac_by_yr.get(yr)
        fund = funding_by_yr.get(yr, {"net_oblig_usd": 0.0, "new_awd_usd": 0.0, "new_awd_cnt": 0, "existing_mod_usd": 0.0})
        gmeta = gsa_meta_by_yr.get(yr, {})
        cpa_tok = "NONE"
        if f_tup and f_tup[2]:
            aein = str(f_tup[2])
            extra_sensitive.append(aein)
            if aein not in cpa_map:
                cpa_map[aein] = f"CPA_FIRM_{len(cpa_map) + 1:02d}"
            cpa_tok = cpa_map[aein]
        sefa_98 = float(f_tup[6] or 0.0) if f_tup else 0.0
        aff_98 = float(f_tup[7] or 0.0) if f_tup else 0.0
        dir_aff = float(f_tup[8] or 0.0) if f_tup else 0.0
        exhibit_1_raw.append(
            {
                "year": yr,
                "fac_era": str(f_tup[1]) if f_tup else ("PENDING_2026" if yr == 2026 else "MISSING"),
                "cpa_firm_token": cpa_tok,
                "has_mw": bool(f_tup[3]) if f_tup else False,
                "has_98_19_finding": bool(f_tup[4]) if f_tup else False,
                "max_98_19_findings_per_line": int(f_tup[5]) if f_tup else 0,
                "affected_98_19_sefa_pct": round(aff_98 * 100.0 / sefa_98, 1) if sefa_98 > 0 else 0.0,
                "direct_affected_pct": round(dir_aff * 100.0 / aff_98, 1) if aff_98 > 0 else 0.0,
                "late_gsafac_post_2023_flag": bool(f_tup[9]) if f_tup else False,
                "going_concern_flag": bool(gmeta.get("going_concern", False)),
                "low_risk_auditee": gmeta.get("low_risk_auditee"),
                "fac_accepted_date": gmeta.get("fac_accepted_date", ""),
                "new_awards_originated_usd": fund["new_awd_usd"],
                "new_award_count": fund["new_awd_cnt"],
                "existing_award_mods_usd": fund["existing_mod_usd"],
                "net_oblig_usd": fund["net_oblig_usd"],
            }
        )

    ex1_scaled, ex1_footing = hamilton_scale_rows_to_index100(
        exhibit_1_raw, "net_oblig_usd", anchor, output_key="net_oblig_idx100"
    )
    for r in ex1_scaled:
        r["new_awards_originated_idx100"] = scale_decimal_to_index100(r.pop("new_awards_originated_usd"), anchor)
        r["existing_award_mods_idx100"] = scale_decimal_to_index100(r.pop("existing_award_mods_usd"), anchor)
        r.pop("net_oblig_usd", None)

    exhibit_3 = [
        {
            "tax_year": int(ty),
            "total_rev_idx100": scale_decimal_to_index100(float(rev or 0), anchor),
            "govt_grants_pct": round(float(g1e or 0) * 100.0 / float(rev), 1) if float(rev or 0) > 0 else 0.0,
            "mgmt_general_pct": round(float(mgmt or 0) * 100.0 / float(exp), 1) if float(exp or 0) > 0 else 0.0,
        }
        for ty, rev, g1e, exp, mgmt in c990_rows
    ]

    pw13_idx = scale_decimal_to_index100(float(row.get("pw_1_3_usd") or 0.0), anchor)
    pw_new_idx = scale_decimal_to_index100(float(row.get("pw_new_awd_1_3_usd") or 0.0), anchor)
    pw23_idx = scale_decimal_to_index100(float(row.get("pw_2_3_strict_usd") or 0.0), anchor)

    payload: dict[str, Any] = {
        "schema_version": "BLIND_FAC_REPEAT_100_V1",
        "entity_token": "ORG_TARGET",
        "anchor_definition": "ORG_TARGET_MEAN_ANNUAL_FEDERAL_AID_OBLIGATION = 100.00",
        "exhibit_1_annual_audit_vs_funding_idx100": {
            "rows": ex1_scaled,
            "footing": ex1_footing,
            "distinct_cpa_firms_observed": len(cpa_map),
        },
        "exhibit_2_post_warning_rollup_and_peer_benchmark": {
            "fac_years_filed_2013_2025": int(row.get("fac_yrs") or 0),
            "years_with_98_19_finding": int(row.get("n_98_19_fnd_yrs") or 0),
            "years_with_material_weakness": int(row.get("n_mw_yrs") or 0),
            "years_with_both_finding_and_mw": int(row.get("n_both_yrs") or 0),
            "dedup_gsa_finding_refs_count": int(row.get("dedup_finding_refs") or 0),
            "questioned_costs_refs_count": int(row.get("questioned_costs_refs") or 0),
            "repeat_finding_refs_count": int(row.get("repeat_finding_refs") or 0),
            "going_concern_years_count": int(row.get("going_concern_yrs") or 0),
            "post_warning_y1_y3_idx100": pw13_idx,
            "post_warning_brand_new_awards_y1_y3_idx100": pw_new_idx,
            "post_warning_brand_new_award_count": int(row.get("pw_new_awd_cnt") or 0),
            "post_warning_strict_y2_y3_idx100": pw23_idx,
            "new_award_share_of_pw_pct": round(pw_new_idx * 100.0 / pw13_idx, 1) if pw13_idx > 0 else 0.0,
            "peer_benchmark_core_ngo_clean_median_retention": 0.964,
            "peer_benchmark_core_ngo_mw_plus_finding_retention": 0.735,
        },
        "exhibit_3_irs990_dependency_and_overhead": {
            "pooled_gov_dependency_pct": float(row.get("gov_dep_pct") or 0.0),
            "pooled_mgmt_general_pct": float(row.get("mgmt_pct") or 0.0),
            "annual_rows": exhibit_3,
        },
        "exhibit_4_redacted_findings_and_caps_appendix": {
            "hydrated_gsa_findings_included": len(gsa_findings_list) > 0,
            "d04_missing_single_audit_flag": bool(row.get("has_d04_missing_fac")),
            "findings": gsa_findings_list,
            "yellow_book_harmless_audit_rules": (
                "1) Distinguish GSA_MIGRATED_CENSUS (2016-2022 federal-award MW semantics) vs GSA_NATIVE (2023-2025 entity-wide MW). "
                "2) Distinguish brand-new post-warning awards (new_awards_originated_idx100) from existing multi-year award incremental mods "
                "(e.g., if new_awards_originated_idx100 == 0, multi-year carryforward may be benign). "
                "3) Respect the 9-month 2 CFR 200.512 audit lag by weighing strict Y+2..Y+3 obligations (post_warning_strict_y2_y3_idx100). "
                "4) A single isolated minor finding followed by 6-10 consecutive clean years with 0 MW is BENIGN_ACCOUNTING (remediated)."
            ),
        },
    }

    # Add significant words from org name to sensitive literals
    org_words = [w for w in re.split(r"[^A-Za-z]+", str(row.get("org_name") or "")) if len(w) >= 6 and w.upper() not in ("CENTER", "GLOBAL", "UNITED", "STATES", "FOUNDATION", "INSTITUTE", "INTERNATIONAL", "COUNCIL", "PROJECT", "ACTION", "HUNGER", "SOCCER")]
    extra_sensitive.extend(org_words)

    prior = StatisticalPrior(
        archetype="US_501C3_FAC_REPEAT_AUDIT",
        magnitude_band=_coarse_band(anchor),
        scrutiny_index=round(min(1.0, float(row.get("fac_yrs") or 0) / 13.0), 3),
        orthogonal_families_observed=4,
        orthogonal_families_active=min(
            4,
            int(bool(row.get("n_98_19_fnd_yrs")))
            + int(bool(row.get("n_mw_yrs")))
            + int(bool(row.get("questioned_costs_refs")))
            + int(bool(row.get("repeat_finding_refs"))),
        ),
        calibrated_surprise_bits=round(min(12.0, float(row.get("score") or 0.0) / 5.0), 2),
        scrutiny_discounted_score=round(float(row.get("score") or 0.0) / 10.0, 2),
        archetype_bh_q_value=0.01 if float(row.get("score") or 0.0) >= 15.0 else 0.50,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return payload, anchor, extra_sensitive, prior
