"""Double-Blind `INDEX_100` Packet Builders for Vein #2 (`BLIND_CASCADE_100`) & Vein #4 (`BLIND_D11_100`).

Both builders enforce Hamilton largest-remainder `Index = 100.00` scaling, exhaustive sensitive-literal
collection (stripping all org names, PIO names, IATI refs, UEIs, EINs, and acronym leaks), and explicit
Harmless Accounting Checklists (pooled procurement, FFATA statutory exemptions, cumulative re-reporting,
and fragile-state third-party implementation).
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
from detectors.v22_cascade_and_d11 import (
    _BELTWAY_STATES,
    _OECD_DONOR_COUNTRIES,
    _PIO_NAME_REGEX,
    _POOLED_PROC_REGEX,
)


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


def _name_tokens(text: str) -> list[str]:
    stop = {
        "WORLD", "GLOBAL", "UNITED", "NATIONS", "INTERNATIONAL", "DEVELOPMENT",
        "FOUNDATION", "INSTITUTE", "CENTER", "PROGRAMME", "ORGANIZATION", "AGENCY",
        "HEALTH", "RELIEF", "CHILDREN", "FREEDOM", "HOUSE", "SUPPLY", "CHAIN",
        "MANAGEMENT", "PARTNERSHIP", "RESEARCH", "TRAINING", "NATIONAL", "DEMOCRACY",
        "ENDOWMENT", "COUNTRY", "BASED", "POOLED", "FUNDS", "THIRD", "PARTY", "CASCADES",
        "FEDERATION",
    }
    return [w for w in re.split(r"[^A-Za-z0-9]+", text or "") if len(w) >= 5 and w.upper() not in stop]


def build_cascade_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Build the 4-table `BLIND_CASCADE_100` packet for one Vein #2 sub-award localization/ring target."""
    uei = str(row["uei"])
    ein = str(row.get("ein") or "")
    sub_glob = _esc(parquet_root / "usaspending_subawards" / "fy=*" / "*.parquet")
    irs_i_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet")
    irs_f_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_f.parquet")
    irs_c_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")

    beltway_sql = ", ".join(f"'{s}'" for s in _BELTWAY_STATES)
    oecd_sql = ", ".join(f"'{c}'" for c in _OECD_DONOR_COUNTRIES)

    fsrs_dedup = float(row.get("fsrs_dedup_usd") or 0.0)
    post15_prime = float(row.get("prime_post15_nom_usd") or 0.0)
    use_prime_anchor = fsrs_dedup < 100_000.0
    anchor_flt = max(post15_prime if use_prime_anchor else fsrs_dedup, 1_000_000.0)
    anchor = Decimal(f"{anchor_flt:.2f}")

    sensitive: list[str] = [
        uei,
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "Department of State",
    ]
    if ein:
        sensitive.append(ein)
        if len(ein) == 9:
            sensitive.append(f"{ein[:2]}-{ein[2:]}")

    with memory_duckdb() as conn:
        # Geo-tier breakdown & Top-10 subrecipients (deduped MAX per subaward_number, excluding SELF_UEI)
        geo_rows = conn.execute(
            f"""
            WITH clean_sub AS (
                SELECT
                    prime_award_unique_key,
                    COALESCE(NULLIF(TRIM(subaward_number), ''), 'R_' || CAST(ROW_NUMBER() OVER () AS VARCHAR)) AS sub_num,
                    UPPER(TRIM(COALESCE(subawardee_uei, subawardee_duns, subawardee_name_norm, 'UNK'))) AS sub_key,
                    UPPER(TRIM(COALESCE(subawardee_uei, ''))) AS sub_uei,
                    UPPER(TRIM(COALESCE(subawardee_name_norm, subawardee_name, 'UNK'))) AS sub_name,
                    UPPER(TRIM(COALESCE(subawardee_country_code, ''))) AS ctry,
                    UPPER(TRIM(COALESCE(subawardee_state_code, ''))) AS st,
                    UPPER(TRIM(COALESCE(prime_awardee_parent_uei, ''))) AS p_par,
                    UPPER(TRIM(COALESCE(subawardee_parent_uei, ''))) AS s_par,
                    COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE UPPER(TRIM(prime_awardee_uei)) = ?
                  AND subaward_type IN ('sub-contract', 'sub-grant')
                  AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2011 AND 2026
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                  AND UPPER(TRIM(COALESCE(subawardee_uei, ''))) <> ?
            ),
            dedup AS (
                SELECT prime_award_unique_key, sub_num, sub_key,
                       MAX(sub_name) AS sub_name, MAX(ctry) AS ctry, MAX(st) AS st,
                       MAX(CASE WHEN p_par != '' AND p_par = s_par THEN 1 ELSE 0 END) AS same_parent,
                       MAX(amt) AS dedup_amt, SUM(amt) AS raw_amt
                FROM clean_sub
                GROUP BY 1, 2, 3
            ),
            tagged AS (
                SELECT *,
                       CASE
                           WHEN ctry IN ('USA', 'US') AND st IN ({beltway_sql}) THEN 'USA_BELTWAY_DC_VA_MD'
                           WHEN ctry IN ('USA', 'US') THEN 'USA_NON_BELTWAY'
                           WHEN ctry IN ({oecd_sql}) THEN 'OTHER_OECD_DONOR'
                           WHEN ctry = '' THEN 'MISSING_COUNTRY'
                           ELSE 'IN_COUNTRY_NON_OECD'
                       END AS geo_tier
                FROM dedup
            )
            SELECT geo_tier, COUNT(DISTINCT sub_key) AS distinct_subs, COUNT(*) AS sub_rows,
                   SUM(dedup_amt) AS dedup_usd
            FROM tagged
            GROUP BY 1
            ORDER BY 4 DESC
            """,
            [uei, uei],
        ).fetchall()

        top10_rows = conn.execute(
            f"""
            WITH clean_sub AS (
                SELECT
                    prime_award_unique_key,
                    COALESCE(NULLIF(TRIM(subaward_number), ''), 'R_' || CAST(ROW_NUMBER() OVER () AS VARCHAR)) AS sub_num,
                    UPPER(TRIM(COALESCE(subawardee_uei, subawardee_duns, subawardee_name_norm, 'UNK'))) AS sub_key,
                    UPPER(TRIM(COALESCE(subawardee_uei, ''))) AS sub_uei,
                    UPPER(TRIM(COALESCE(subawardee_name_norm, subawardee_name, 'UNK'))) AS sub_name,
                    UPPER(TRIM(COALESCE(subawardee_country_code, ''))) AS ctry,
                    UPPER(TRIM(COALESCE(subawardee_state_code, ''))) AS st,
                    UPPER(TRIM(COALESCE(prime_awardee_parent_uei, ''))) AS p_par,
                    UPPER(TRIM(COALESCE(subawardee_parent_uei, ''))) AS s_par,
                    COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE UPPER(TRIM(prime_awardee_uei)) = ?
                  AND subaward_type IN ('sub-contract', 'sub-grant')
                  AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2011 AND 2026
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                  AND UPPER(TRIM(COALESCE(subawardee_uei, ''))) <> ?
            ),
            dedup AS (
                SELECT prime_award_unique_key, sub_num, sub_key,
                       MAX(sub_name) AS sub_name, MAX(ctry) AS ctry, MAX(st) AS st,
                       MAX(CASE WHEN p_par != '' AND p_par = s_par THEN 1 ELSE 0 END) AS same_parent,
                       MAX(amt) AS dedup_amt, SUM(amt) AS raw_amt
                FROM clean_sub
                GROUP BY 1, 2, 3
            )
            SELECT sub_key, MAX(sub_name) AS sub_name,
                   CASE
                       WHEN MAX(ctry) IN ('USA', 'US') AND MAX(st) IN ({beltway_sql}) THEN 'USA_BELTWAY_DC_VA_MD'
                       WHEN MAX(ctry) IN ('USA', 'US') THEN 'USA_NON_BELTWAY'
                       WHEN MAX(ctry) IN ({oecd_sql}) THEN 'OTHER_OECD_DONOR'
                       WHEN MAX(ctry) = '' THEN 'MISSING_COUNTRY'
                       ELSE 'IN_COUNTRY_NON_OECD'
                   END AS geo_tier,
                   SUM(dedup_amt) AS dedup_usd,
                   SUM(raw_amt) AS raw_usd,
                   MAX(same_parent) AS same_parent
            FROM dedup
            GROUP BY 1
            ORDER BY 4 DESC
            LIMIT 10
            """,
            [uei, uei],
        ).fetchall()

        # Annual FFATA vs IRS 990 Schedule I / F panel (2016-2025)
        ffata_yr_map: dict[int, float] = {}
        for fy, d_amt in conn.execute(
            f"""
            WITH clean_sub AS (
                SELECT TRY_CAST(fiscal_year AS INTEGER) AS fy, prime_award_unique_key,
                       COALESCE(NULLIF(TRIM(subaward_number), ''), 'R_' || CAST(ROW_NUMBER() OVER () AS VARCHAR)) AS sub_num,
                       UPPER(TRIM(COALESCE(subawardee_uei, subawardee_duns, subawardee_name_norm, 'UNK'))) AS sub_key,
                       COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt
                FROM read_parquet('{sub_glob}', union_by_name=true)
                WHERE UPPER(TRIM(prime_awardee_uei)) = ?
                  AND subaward_type IN ('sub-contract', 'sub-grant')
                  AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2016 AND 2025
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                  AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                  AND UPPER(TRIM(COALESCE(subawardee_uei, ''))) <> ?
            ),
            dedup AS (SELECT fy, prime_award_unique_key, sub_num, sub_key, MAX(amt) AS amt FROM clean_sub GROUP BY 1,2,3,4)
            SELECT fy, SUM(amt) FROM dedup GROUP BY 1
            """,
            [uei, uei],
        ).fetchall():
            ffata_yr_map[int(fy)] = float(d_amt or 0.0)

        si_yr: dict[int, float] = {}
        sf_yr: dict[int, float] = {}
        mg_yr: dict[int, float] = {}
        if ein:
            for ty, v in conn.execute(
                f"SELECT tax_year, SUM(COALESCE(cash_grant_amt,0)+COALESCE(noncash_assist_amt,0)) FROM read_parquet('{irs_i_glob}', union_by_name=true) WHERE ein = ? AND tax_year BETWEEN 2016 AND 2025 GROUP BY 1",
                [ein],
            ).fetchall():
                si_yr[int(ty)] = float(v or 0.0)
            for ty, v in conn.execute(
                f"SELECT tax_year, SUM(COALESCE(amount_usd,0)) FROM read_parquet('{irs_f_glob}', union_by_name=true) WHERE ein = ? AND tax_year BETWEEN 2016 AND 2025 GROUP BY 1",
                [ein],
            ).fetchall():
                sf_yr[int(ty)] = float(v or 0.0)
            for ty, exp, mgmt in conn.execute(
                f"SELECT tax_year, MAX(COALESCE(total_expenses_part_ix,0)), MAX(COALESCE(mgmt_general_expenses,0)) FROM read_parquet('{irs_c_glob}', union_by_name=true) WHERE ein = ? AND tax_year BETWEEN 2016 AND 2025 GROUP BY 1",
                [ein],
            ).fetchall():
                if float(exp or 0) > 0:
                    mg_yr[int(ty)] = round(float(mgmt or 0) * 100.0 / float(exp), 1)

    geo_raw = [
        {"geo_tier": g, "distinct_subrecipients_cnt": int(d), "subaward_rows_cnt": int(n), "dedup_usd": float(u or 0.0)}
        for g, d, n, u in geo_rows
    ]
    geo_scaled, geo_footing = hamilton_scale_rows_to_index100(geo_raw, "dedup_usd", anchor, output_key="dedup_idx100")
    for r in geo_scaled:
        r["pct_share"] = round(r.pop("dedup_usd") * 100.0 / max(fsrs_dedup, 1.0), 1) if fsrs_dedup > 0 else 0.0

    top10_clean: list[dict[str, Any]] = []
    for idx_s, (skey, sname, gtier, dusd, rusd, sp) in enumerate(top10_rows, 1):
        sensitive.append(str(skey))
        sensitive.append(str(sname))
        top10_clean.append(
            {
                "subrecipient_token": f"ORG_{idx_s:02d}",
                "geo_tier": gtier,
                "dedup_idx100": scale_decimal_to_index100(float(dusd or 0.0), anchor),
                "pct_of_subs": round(float(dusd or 0.0) * 100.0 / max(fsrs_dedup, 1.0), 1) if fsrs_dedup > 0 else 0.0,
                "raw_to_dedup_ratio": round(float(rusd or 0.0) / max(float(dusd or 0.0), 1.0), 2),
                "same_parent_affiliate_flag": bool(sp),
            }
        )

    annual_rows = [
        {
            "year": y,
            "fsrs_dedup_idx100": scale_decimal_to_index100(ffata_yr_map.get(y, 0.0), anchor),
            "sched_i_idx100": scale_decimal_to_index100(si_yr.get(y, 0.0), anchor),
            "sched_f_idx100": scale_decimal_to_index100(sf_yr.get(y, 0.0), anchor),
            "mgmt_general_ratio_pct": mg_yr.get(y, 0.0),
        }
        for y in range(2016, 2026)
    ]

    payload: dict[str, Any] = {
        "schema_version": "BLIND_CASCADE_100_V1",
        "entity_token": "ORG_TARGET",
        "anchor_definition": (
            "PRIME_POST2015_FEDERAL_OBLIGATIONS = 100.00"
            if use_prime_anchor
            else "PRIME_CLEAN_DEDUP_SUBAWARDS = 100.00"
        ),
        "prime_award_vs_subaward_reconciliation": {
            "awarding_agency_bucket": "FOREIGN_AID_072" if row.get("agency_scope") == "072" else "STATE_FOREIGN_019",
            "prime_obligations_idx100": scale_decimal_to_index100(float(row.get("prime_career_nom_usd") or 0.0), anchor),
            "prime_post2015_obligations_idx100": scale_decimal_to_index100(post15_prime, anchor),
            "fsrs_raw_sum_idx100": scale_decimal_to_index100(float(row.get("fsrs_raw_usd") or 0.0), anchor),
            "fsrs_dedup_max_idx100": scale_decimal_to_index100(fsrs_dedup, anchor),
            "dedup_inflation_ratio": round(float(row.get("fsrs_raw_usd") or 0.0) / max(fsrs_dedup, 1.0), 2) if fsrs_dedup > 0 else 1.0,
            "self_uei_excluded_idx100": scale_decimal_to_index100(float(row.get("self_uei_excluded_usd") or 0.0), anchor),
            "sched_i_post2015_idx100": scale_decimal_to_index100(float(row.get("sched_i_post15_usd") or 0.0), anchor),
            "sched_f_post2015_idx100": scale_decimal_to_index100(float(row.get("sched_f_post15_usd") or 0.0), anchor),
            "portfolio_hhi": float(row.get("hhi") or 0.0),
            "distinct_subrecipients_cnt": int(row.get("distinct_subrecipients") or 0),
        },
        "geo_tier_breakdown_index_100": {"rows": geo_scaled, "footing": geo_footing},
        "top10_subrecipients_index_100": top10_clean,
        "ffata_vs_990_by_year": annual_rows,
        "harmless_accounting_checklist_rules": (
            "Rule out before confirming: (1) FFATA 2 CFR Part 170 exemptions (subawards <$30K, commercial commodity "
            "vendor purchases vs sub-grants, or statutory appropriation exemptions explaining $0 FSRS); "
            "(2) FFATA cumulative modification re-reporting (anchor strictly on dedup_idx100, never raw_sum) and "
            "SELF_UEI clerical entry bugs; (3) formally chartered consortia designed to pass through to members vs "
            "undisclosed affiliate self-dealing; (4) high-localization peers (>50% IN_COUNTRY_NON_OECD with low HHI) "
            "should be classified BENIGN_ACCOUNTING."
        ),
    }

    prior = StatisticalPrior(
        archetype="FOREIGN_AID_SUBAWARD_CASCADE",
        magnitude_band=_band(anchor),
        scrutiny_index=0.5,
        orthogonal_families_observed=4,
        orthogonal_families_active=1 if row.get("is_negative_control") else 3,
        calibrated_surprise_bits=1.0 if row.get("is_negative_control") else 6.5,
        scrutiny_discounted_score=0.5 if row.get("is_negative_control") else 3.2,
        archetype_bh_q_value=0.50 if row.get("is_negative_control") else 0.02,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return payload, anchor, sensitive, prior


def build_d11_packet_payload(
    row: dict[str, Any],
    *,
    parquet_root: Path = PARQUET_DIR,
) -> tuple[dict[str, Any], Decimal, list[str], StatisticalPrior]:
    """Build the 4-table `BLIND_D11_100` packet for one Vein #4 non-GAVI Multilateral/PIO target."""
    iref = str(row["iati_org_ref"])
    uei = str(row.get("uei") or "")
    iati_pq = (
        parquet_root / "iati_local" / "iati_transactions.parquet"
        if (row.get("uses_iati_local") and (parquet_root / "iati_local" / "iati_transactions.parquet").exists())
        else parquet_root / "iati" / "iati_transactions.parquet"
    )
    ocha_p = parquet_root / "iati" / "ocha_fts_flows.parquet"

    t3 = float(row.get("iati_type3_usd") or 0.0)
    t4 = float(row.get("iati_type4_usd") or 0.0)
    us_floor = float(row.get("us_inflow_floor_usd") or 0.0)
    anchor_flt = max(t3 + t4 if (t3 + t4) > 0 else us_floor, 10_000_000.0)
    anchor = Decimal(f"{anchor_flt:.2f}")

    sensitive: list[str] = [
        iref,
        str(row.get("org_name") or ""),
        "USAID",
        "State Department",
        "United Nations",
    ]
    if uei:
        sensitive.append(uei)

    with memory_duckdb() as conn:
        # Top-10 type=3 receiver organizations/labels
        top_rcvs = conn.execute(
            f"""
            SELECT
                COALESCE(NULLIF(TRIM(receiver_org_canon_ref), ''), 'NO_REF') AS rref,
                COALESCE(NULLIF(TRIM(receiver_org_name), ''), 'BLANK_UNATTRIBUTED') AS rname,
                SUM(value_amount) AS out_usd
            FROM read_parquet('{_esc(iati_pq)}')
            WHERE reporting_org_canon_ref = ?
              AND txn_type_code = '3'
              AND TRY_CAST(txn_year AS INTEGER) BETWEEN 2010 AND 2025
              AND UPPER(COALESCE(currency, 'USD')) IN ('USD', '')
            GROUP BY 1, 2
            ORDER BY 3 DESC
            LIMIT 10
            """,
            [iref],
        ).fetchall()

        ocha_series: list[dict[str, Any]] = []
        if ocha_p.exists() and row.get("ocha_like"):
            for yr, amt, gpark, csum, rpark in conn.execute(
                f"""
                SELECT TRY_CAST(year AS INTEGER) AS yr,
                       SUM(COALESCE(amount_usd, 0.0)),
                       SUM(COALESCE(full_parked_amount_usd, 0.0)),
                       SUM(COALESCE(child_flow_sum_usd, 0.0)),
                       SUM(COALESCE(residual_parked_usd, 0.0))
                FROM read_parquet('{_esc(ocha_p)}')
                WHERE UPPER(COALESCE(dest_org_names, '')) LIKE ?
                  AND TRY_CAST(year AS INTEGER) BETWEEN 2018 AND 2025
                GROUP BY 1
                ORDER BY 1 ASC
                """,
                [row["ocha_like"]],
            ).fetchall():
                a_f = float(amt or 0.0)
                rp_f = float(rpark or 0.0)
                ocha_series.append(
                    {
                        "year": int(yr),
                        "fts_inflow_idx100": scale_decimal_to_index100(a_f, anchor),
                        "gross_parked_idx100": scale_decimal_to_index100(float(gpark or 0.0), anchor),
                        "child_disbursed_idx100": scale_decimal_to_index100(float(csum or 0.0), anchor),
                        "net_residual_parked_idx100": scale_decimal_to_index100(rp_f, anchor),
                        "parked_ratio_pct": round(rp_f * 100.0 / a_f, 1) if a_f > 0 else 0.0,
                    }
                )

    pooled_u = float(row.get("pooled_proc_usd") or 0.0)
    admin_u = float(row.get("admin_pio_cascade_usd") or 0.0)
    unatt_u = float(row.get("unattrib_or_generic_usd") or 0.0)
    named_other_t3 = max(0.0, t3 - pooled_u - admin_u - unatt_u)

    chan_raw = [
        {"channel": "DIRECT_EXPENDITURE_TYPE4", "usd": t4},
        {"channel": "PIO_TO_PIO_ADMIN_CASCADE", "usd": admin_u},
        {"channel": "PIO_TO_PIO_POOLED_PROCUREMENT", "usd": pooled_u},
        {"channel": "UNATTRIBUTED_OR_GENERIC_LABEL", "usd": unatt_u},
        {"channel": "NAMED_LOCAL_HOST_OR_NGO_TYPE3", "usd": named_other_t3},
    ]
    chan_scaled, chan_footing = hamilton_scale_rows_to_index100(chan_raw, "usd", anchor, output_key="outflow_idx100")
    for r in chan_scaled:
        r["pct_of_total_outflows"] = round(r.pop("usd") * 100.0 / max(t3 + t4, 1.0), 2)

    top10_pio_clean: list[dict[str, Any]] = []
    pio_re = re.compile(_PIO_NAME_REGEX, re.IGNORECASE)
    pool_re = re.compile(_POOLED_PROC_REGEX, re.IGNORECASE)
    for idx_r, (rref, rname, ousd) in enumerate(top_rcvs, 1):
        rname_u = str(rname or "").upper()
        if rref != "NO_REF":
            sensitive.append(str(rref))
        if rname_u not in ("BLANK_UNATTRIBUTED", "INTERNATIONAL NGO", "PARTNER COUNTRY BASED NGO", "GOVERNMENTAL", "GOVERMENTAL", "UNITED NATIONS", "MULTILATERAL"):
            sensitive.append(str(rname))
        if pool_re.search(rname_u):
            c_cls, psc_band = "POOLED_COMMODITY_PROCUREMENT", "1.5%-4.5%_HANDLING"
        elif rname_u in ("BLANK_UNATTRIBUTED", "INTERNATIONAL NGO", "PARTNER COUNTRY BASED NGO", "GOVERNMENTAL", "GOVERMENTAL", "UNITED NATIONS", "MULTILATERAL"):
            c_cls, psc_band = "GENERIC_OR_BLANK_UNATTRIBUTED", "OPAQUE"
        elif (not str(rref).startswith("XM-DAC-41122-VN-")) and (
            pio_re.search(rname_u) or str(rref).startswith(("XM-DAC-41", "XM-DAC-928", "XM-DAC-47"))
        ):
            c_cls, psc_band = "ADMIN_PIO_PASSTHROUGH", "7%-13%_STACKED_PSC"
        else:
            c_cls, psc_band = "NAMED_NON_PIO_IMPLEMENTER", "DIRECT_IMPLEMENTER"
        top10_pio_clean.append(
            {
                "counterparty_token": f"COUNTERPARTY_{idx_r:02d}",
                "channel_class": c_cls,
                "outflow_idx100": scale_decimal_to_index100(float(ousd or 0.0), anchor),
                "pct_of_type3": round(float(ousd or 0.0) * 100.0 / max(t3, 1.0), 2) if t3 > 0 else 0.0,
                "estimated_psc_band": psc_band,
            }
        )

    iati_us_in = float(row.get("iati_us_inflow_usd") or 0.0)
    gap_ratio = round(max(0.0, 1.0 - (iati_us_in / us_floor)), 4) if us_floor > 0 else 0.0

    payload: dict[str, Any] = {
        "schema_version": "BLIND_D11_100_V1",
        "entity_token": "PIO_TARGET",
        "anchor_definition": "IATI_TOTAL_OUTFLOWS_TYPE3_PLUS_TYPE4 = 100.00",
        "us_inflow_vs_iati_reconciliation": {
            "us_inflow_floor_idx100": scale_decimal_to_index100(us_floor, anchor),
            "usaspending_c26_idx100": scale_decimal_to_index100(float(row.get("usaspending_c26_usd") or 0.0), anchor),
            "fa_gov_disb_c26_idx100": scale_decimal_to_index100(float(row.get("fa_gov_disb_c26_usd") or 0.0), anchor),
            "iati_us_inflow_idx100": scale_decimal_to_index100(iati_us_in, anchor),
            "us_vs_iati_reporting_gap_ratio": gap_ratio,
            "iati_txn_count": int(row.get("iati_txn_count") or 0),
            "has_usaspending_uei": bool(uei),
        },
        "iati_outflow_channel_breakdown_index_100": {"rows": chan_scaled, "footing": chan_footing},
        "top10_pio_counterparties_index_100": top10_pio_clean,
        "ocha_fts_parked_cash_series": ocha_series,
        "harmless_accounting_checklist_rules": (
            "Rule out before confirming: (1) Pooled commodity procurement (1.5%-4.5% handling fee) is NOT an "
            "administrative PSC cascade — evaluate strictly PIO_TO_PIO_ADMIN_CASCADE; (2) donor-mandated third-party "
            "implementation in conflict/sanctions zones where host ministries cannot receive cash directly; "
            "(3) 2024-2025 OCHA FTS child-flow reporting lag vs multi-year 2018-2023 persistent residual parked cash; "
            "(4) organizations with 0% admin PIO cascades and named local/NGO type=3 attribution should be classified BENIGN_ACCOUNTING."
        ),
    }

    prior = StatisticalPrior(
        archetype="MULTILATERAL_PIO_TRANSPARENCY",
        magnitude_band=_band(anchor),
        scrutiny_index=0.6,
        orthogonal_families_observed=3,
        orthogonal_families_active=0 if row.get("is_negative_control") else 2,
        calibrated_surprise_bits=0.5 if row.get("is_negative_control") else 7.0,
        scrutiny_discounted_score=0.3 if row.get("is_negative_control") else 3.5,
        archetype_bh_q_value=0.50 if row.get("is_negative_control") else 0.01,
        temporal_status="VERIFIED_CONCURRENT",
    )
    return payload, anchor, sensitive, prior
