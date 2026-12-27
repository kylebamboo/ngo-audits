"""Vein #2 (Sub-Award Localization & Beltway Rings) + Vein #4 (`d11` Non-GAVI PIO Cascades) Queue Builder.

Implements the empirically verified clean gates across `usaspending_subawards`, `irs990_schedules_i/f`,
`iati_transactions`, `iati_local`, `ocha_fts_flows`, and `foreign_assistance.parquet`:
  1. Purges the `$186.74B` CSV-shift corruption (`subaward_type IN ('sub-contract','sub-grant')` AND
     `fiscal_year BETWEEN 2011 AND 2026`).
  2. Quarantines FFATA single-row decimal typos (`subaward_amount >= $300M`).
  3. Deduplicates cumulative FFATA modification re-reporting (`MAX` per `(prime_award, subaward_number, subawardee)`).
  4. Separates `SELF_UEI` clerical bugs (`prime_awardee_uei = subawardee_uei`) from localization shares.
  5. Rescues `d11` non-GAVI multilateral/PIO cascades (`Global Fund`, `UNOCHA-CBPF`, `World Bank *-COA-*`,
     `UNHCR`, `WHO`, `WFP`) plus clean restraint controls (`FHI 360` for localization, `UNICEF` for `d11`),
     strictly separating pooled commodity procurement from stacked administrative PSC cascades and keeping
     `other-at` `iati_local` sources fenced (`fenced_local=True`).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR, PARQUET_DIR
from common.parquet_io import memory_duckdb

REPORTS_DIR = ARTIFACTS_DIR / "reports"
QUEUE_JSON_PATH = REPORTS_DIR / "v22_cascade_and_d11_queue.json"

_BELTWAY_STATES = ("DC", "VA", "MD")
_OECD_DONOR_COUNTRIES = (
    "GBR", "GB", "UK", "CHE", "CH", "NOR", "NO", "IRL", "IE", "FRA", "FR", "DEU", "DE",
    "NLD", "NL", "SWE", "SE", "DNK", "DK", "CAN", "CA", "AUS", "AU", "BEL", "BE",
    "JPN", "JP", "AUT", "AT", "FIN", "FI", "ITA", "IT", "ESP", "ES", "LUX", "LU", "NZL", "NZ", "KOR", "KR",
)

# Verified 8-case Vein #2 Cascade Slate (7 active + 1 high-localization restraint control)
CASCADE_SLATE: tuple[dict[str, Any], ...] = (
    {"uei": "E3U6WMW4XSK7", "ein": "521943638", "name": "CEPPS", "sub_pocket": "cascade_beltway", "agency_scope": "072", "is_control": False},
    {"uei": "LAMCXMJQUMG3", "ein": "131656647", "name": "Freedom House", "sub_pocket": "cascade_beltway", "agency_scope": "072", "is_control": False},
    {"uei": "M69LTP4RZZN9", "ein": "", "name": "IBTCI", "sub_pocket": "cascade_beltway", "agency_scope": "072", "is_control": False},
    {"uei": "LKTNULLR6FL6", "ein": "042679824", "name": "JSI Research and Training Institute", "sub_pocket": "cascade_affiliate", "agency_scope": "072", "is_control": False},
    {"uei": "V2BDJK5JZU56", "ein": "060726487", "name": "Save the Children Federation", "sub_pocket": "cascade_oecd_shell", "agency_scope": "072", "is_control": False},
    {"uei": "KH6TMX6EA148", "ein": "521344831", "name": "National Endowment for Democracy", "sub_pocket": "cascade_ffata_gap", "agency_scope": "019", "is_control": False},
    {"uei": "NNJ7FAUKAGD3", "ein": "203258654", "name": "Partnership for Supply Chain Management", "sub_pocket": "cascade_ffata_gap", "agency_scope": "072", "is_control": False},
    {"uei": "VRAASTY11EA3", "ein": "237413005", "name": "FHI 360", "sub_pocket": "cascade_control", "agency_scope": "072", "is_control": True},
)

# Verified 7-case Vein #4 (d11) Non-GAVI Multilateral/PIO Slate (6 active + 1 clean control)
D11_SLATE: tuple[dict[str, Any], ...] = (
    {"iati_ref": "XM-DAC-47045", "uei": "HQ1BANWJPHJ1", "name": "The Global Fund", "fa_like": "%GLOBAL FUND%", "ocha_like": "%GLOBAL FUND%", "sub_pocket": "d11_pio_cascade", "uses_iati_local": False, "is_control": False},
    {"iati_ref": "XM-OCHA-CBPF", "uei": "", "name": "UNOCHA Country-Based Pooled Funds", "fa_like": "%OCHA%", "ocha_like": "%OCHA%", "sub_pocket": "d11_pio_cascade", "uses_iati_local": False, "is_control": False},
    {"iati_ref": "XM-DAC-44000", "uei": "LJ47VMQX7KM4", "name": "World Bank Third-Party UN Cascades", "fa_like": "%WORLD BANK%", "ocha_like": "%WORLD BANK%", "sub_pocket": "d11_pio_cascade", "uses_iati_local": True, "is_control": False},
    {"iati_ref": "XM-DAC-41121", "uei": "", "name": "UNHCR", "fa_like": "%REFUGEES%", "ocha_like": "%UNHCR%", "sub_pocket": "d11_pio_opacity", "uses_iati_local": False, "is_control": False},
    {"iati_ref": "XM-DAC-928", "uei": "FDE2NT8BSX11", "name": "World Health Organization", "fa_like": "%WORLD HEALTH ORGANIZATION%", "ocha_like": "%WORLD HEALTH ORGANIZATION%", "sub_pocket": "d11_pio_opacity", "uses_iati_local": False, "is_control": False},
    {"iati_ref": "XM-DAC-41140", "uei": "EBJMGSYM9C77", "name": "World Food Programme", "fa_like": "%WORLD FOOD PROGRAMME%", "ocha_like": "%WORLD FOOD PROGRAMME%", "sub_pocket": "d11_pio_parked", "uses_iati_local": False, "is_control": False},
    {"iati_ref": "XM-DAC-41122", "uei": "MRMSDA8LK7H5", "name": "UNICEF", "fa_like": "%UNICEF%", "ocha_like": "%UNICEF%", "sub_pocket": "d11_control", "uses_iati_local": False, "is_control": True},
)

_PIO_NAME_REGEX = (
    r"\b(UNICEF|UNDP|UNOPS|UNHCR|WFP|WHO|FAO|IOM|UNFPA|UNRWA|OCHA|ICRC|UNESCO|ILO|"
    r"WORLD FOOD PROGRAMME|WORLD HEALTH ORGANIZATION|UNITED NATIONS|UN AGENCY|"
    r"INTERNATIONAL ORGANIZATION FOR MIGRATION|OFFICE FOR THE COORDINATION OF HUMANITARIAN)\b"
)
_POOLED_PROC_REGEX = r"(SUPPLY DIVISION|REVOLVING FUND|GLOBAL DRUG FACILITY|POOLED PROCUREMENT)"


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def materialize_v22_cascade_and_d11_queues(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_json: Path = QUEUE_JSON_PATH,
) -> dict[str, Any]:
    """Compute empirically verified metrics for both Vein #2 (`cascade`) and Vein #4 (`d11`) slates."""
    sub_glob = _esc(parquet_root / "usaspending_subawards" / "fy=*" / "*.parquet")
    norm_dir = parquet_root / "normalized"
    irs_i_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_i.parquet")
    irs_f_glob = _esc(parquet_root / "irs990" / "year=*" / "irs990_schedules_f.parquet")
    iati_pub = parquet_root / "iati" / "iati_transactions.parquet"
    iati_loc = parquet_root / "iati_local" / "iati_transactions.parquet"
    ocha_p = parquet_root / "iati" / "ocha_fts_flows.parquet"
    fa_p = parquet_root / "foreign_assistance.parquet"

    beltway_sql = ", ".join(f"'{s}'" for s in _BELTWAY_STATES)
    oecd_sql = ", ".join(f"'{c}'" for c in _OECD_DONOR_COUNTRIES)

    cascade_queue: list[dict[str, Any]] = []
    d11_queue: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        # --- ANGLE A: Sub-Award Localization, Beltway Rings & FFATA Gaps ---
        for spec in CASCADE_SLATE:
            uei = spec["uei"]
            ein = spec["ein"]
            ag = spec["agency_scope"]

            # Prime obligations (post-2015 & career) from non-IDV standalone + child orders
            p_row = conn.execute(
                f"""
                WITH all_awd AS (
                    SELECT awarding_agency_code, COALESCE(net_obligated, 0) AS ob_nom,
                           COALESCE(net_obligated_const_2026, 0) AS ob26,
                           COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS max_fy
                    FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) = ? AND awarding_agency_code IN ('072', '019')
                    UNION ALL
                    SELECT awarding_agency_code, COALESCE(net_obligated, 0) AS ob_nom,
                           COALESCE(net_obligated_const_2026, 0) AS ob26,
                           COALESCE(TRY_CAST(max_fiscal_year AS INTEGER), TRY_CAST(SUBSTRING(CAST(latest_action_date AS VARCHAR), 1, 4) AS INTEGER)) AS max_fy
                    FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    WHERE UPPER(TRIM(recipient_uei)) = ? AND awarding_agency_code IN ('072', '019')
                )
                SELECT
                    ROUND(SUM(ob_nom), 2) AS career_nom,
                    ROUND(SUM(CASE WHEN max_fy >= 2015 THEN ob_nom ELSE 0 END), 2) AS post15_nom,
                    ROUND(SUM(CASE WHEN awarding_agency_code = ? THEN ob_nom ELSE 0 END), 2) AS scope_nom
                FROM all_awd
                """,
                [uei, uei, ag],
            ).fetchone()
            career_nom = float(p_row[0] or 0.0)
            post15_nom = float(p_row[1] or 0.0)

            # Clean, typo-capped, deduped (MAX per subaward_number) FSRS subawards
            sub_stats = conn.execute(
                f"""
                WITH clean_sub AS (
                    SELECT
                        prime_award_unique_key,
                        COALESCE(NULLIF(TRIM(subaward_number), ''), 'ROW_' || CAST(ROW_NUMBER() OVER () AS VARCHAR)) AS sub_num,
                        UPPER(TRIM(COALESCE(subawardee_uei, subawardee_duns, subawardee_name_norm, 'UNK'))) AS sub_key,
                        UPPER(TRIM(COALESCE(subawardee_uei, ''))) AS sub_uei,
                        UPPER(TRIM(COALESCE(subawardee_country_code, ''))) AS ctry,
                        UPPER(TRIM(COALESCE(subawardee_state_code, ''))) AS st,
                        COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) AS amt
                    FROM read_parquet('{sub_glob}', union_by_name=true)
                    WHERE UPPER(TRIM(prime_awardee_uei)) = ?
                      AND subaward_type IN ('sub-contract', 'sub-grant')
                      AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2011 AND 2026
                      AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) > 0
                      AND COALESCE(TRY_CAST(subaward_amount AS DOUBLE), 0.0) < 300000000
                ),
                non_self AS (
                    SELECT * FROM clean_sub WHERE sub_uei <> ?
                ),
                dedup AS (
                    SELECT prime_award_unique_key, sub_num, sub_key,
                           MAX(ctry) AS ctry, MAX(st) AS st,
                           MAX(amt) AS dedup_amt, SUM(amt) AS raw_amt
                    FROM non_self
                    GROUP BY 1, 2, 3
                ),
                by_sub AS (
                    SELECT sub_key, SUM(dedup_amt) AS sub_tot
                    FROM dedup
                    GROUP BY 1
                )
                SELECT
                    (SELECT COALESCE(SUM(amt), 0.0) FROM clean_sub WHERE sub_uei = ?) AS self_uei_usd,
                    COALESCE(SUM(raw_amt), 0.0) AS fsrs_raw_usd,
                    COALESCE(SUM(dedup_amt), 0.0) AS fsrs_dedup_usd,
                    COUNT(DISTINCT sub_key) AS distinct_subs,
                    COALESCE(SUM(CASE WHEN ctry IN ('USA', 'US') AND st IN ({beltway_sql}) THEN dedup_amt ELSE 0.0 END), 0.0) AS beltway_usd,
                    COALESCE(SUM(CASE WHEN ctry IN ('USA', 'US') AND st NOT IN ({beltway_sql}) THEN dedup_amt ELSE 0.0 END), 0.0) AS usa_other_usd,
                    COALESCE(SUM(CASE WHEN ctry IN ({oecd_sql}) THEN dedup_amt ELSE 0.0 END), 0.0) AS oecd_usd,
                    COALESCE(SUM(CASE WHEN ctry NOT IN ('', 'USA', 'US') AND ctry NOT IN ({oecd_sql}) THEN dedup_amt ELSE 0.0 END), 0.0) AS local_usd,
                    (SELECT COALESCE(SUM(POWER(sub_tot / NULLIF((SELECT SUM(dedup_amt) FROM dedup), 0), 2)), 0.0) FROM by_sub) AS hhi
                FROM dedup
                """,
                [uei, uei, uei],
            ).fetchone()

            self_uei_usd = float(sub_stats[0] or 0.0)
            fsrs_raw_usd = float(sub_stats[1] or 0.0)
            fsrs_dedup_usd = float(sub_stats[2] or 0.0)
            distinct_subs = int(sub_stats[3] or 0)
            beltway_usd = float(sub_stats[4] or 0.0)
            usa_other_usd = float(sub_stats[5] or 0.0)
            oecd_usd = float(sub_stats[6] or 0.0)
            local_usd = float(sub_stats[7] or 0.0)
            hhi = round(float(sub_stats[8] or 0.0), 4)

            sched_i_usd = 0.0
            sched_f_usd = 0.0
            if ein:
                si = conn.execute(
                    f"SELECT COALESCE(SUM(COALESCE(cash_grant_amt, 0) + COALESCE(noncash_assist_amt, 0)), 0.0) FROM read_parquet('{irs_i_glob}', union_by_name=true) WHERE ein = ? AND tax_year >= 2015",
                    [ein],
                ).fetchone()
                sched_i_usd = float(si[0] or 0.0)
                sf = conn.execute(
                    f"SELECT COALESCE(SUM(COALESCE(amount_usd, 0)), 0.0) FROM read_parquet('{irs_f_glob}', union_by_name=true) WHERE ein = ? AND tax_year >= 2015",
                    [ein],
                ).fetchone()
                sched_f_usd = float(sf[0] or 0.0)

            tot_d = max(fsrs_dedup_usd, 1.0)
            cascade_queue.append(
                {
                    "uei": uei,
                    "ein": ein,
                    "org_name": spec["name"],
                    "sub_pocket": spec["sub_pocket"],
                    "agency_scope": ag,
                    "is_negative_control": bool(spec["is_control"]),
                    "fenced_local": False,
                    "prime_career_nom_usd": round(career_nom, 2),
                    "prime_post15_nom_usd": round(post15_nom, 2),
                    "fsrs_raw_usd": round(fsrs_raw_usd, 2),
                    "fsrs_dedup_usd": round(fsrs_dedup_usd, 2),
                    "self_uei_excluded_usd": round(self_uei_usd, 2),
                    "distinct_subrecipients": distinct_subs,
                    "beltway_pct": round(beltway_usd * 100.0 / tot_d, 1) if fsrs_dedup_usd > 0 else 0.0,
                    "usa_total_pct": round((beltway_usd + usa_other_usd) * 100.0 / tot_d, 1) if fsrs_dedup_usd > 0 else 0.0,
                    "oecd_donor_pct": round(oecd_usd * 100.0 / tot_d, 1) if fsrs_dedup_usd > 0 else 0.0,
                    "in_country_local_pct": round(local_usd * 100.0 / tot_d, 1) if fsrs_dedup_usd > 0 else 0.0,
                    "hhi": hhi,
                    "sched_i_post15_usd": round(sched_i_usd, 2),
                    "sched_f_post15_usd": round(sched_f_usd, 2),
                }
            )

        # --- ANGLE B: Non-GAVI d11 Multilateral / PIO Cascades & Opacity ---
        for spec in D11_SLATE:
            iref = spec["iati_ref"]
            uei = spec["uei"]
            src_pq = iati_loc if (spec["uses_iati_local"] and iati_loc.exists()) else iati_pub

            iati_row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(CASE WHEN txn_type_code = '3' THEN value_amount ELSE 0.0 END), 0.0) AS t3_usd,
                    COALESCE(SUM(CASE WHEN txn_type_code = '4' THEN value_amount ELSE 0.0 END), 0.0) AS t4_usd,
                    COALESCE(SUM(CASE WHEN txn_type_code = '3'
                                      AND REGEXP_MATCHES(UPPER(COALESCE(receiver_org_name, '')), '{_POOLED_PROC_REGEX}')
                                 THEN value_amount ELSE 0.0 END), 0.0) AS pooled_proc_usd,
                    COALESCE(SUM(CASE WHEN txn_type_code = '3'
                                      AND NOT REGEXP_MATCHES(UPPER(COALESCE(receiver_org_name, '')), '{_POOLED_PROC_REGEX}')
                                      AND COALESCE(receiver_org_canon_ref, '') NOT LIKE 'XM-DAC-41122-VN-%'
                                      AND (
                                          COALESCE(receiver_org_canon_ref, '') LIKE 'XM-DAC-41%'
                                          OR COALESCE(receiver_org_canon_ref, '') LIKE 'XM-DAC-928%'
                                          OR COALESCE(receiver_org_canon_ref, '') LIKE 'XM-DAC-47%'
                                          OR REGEXP_MATCHES(UPPER(COALESCE(receiver_org_name, '')), '{_PIO_NAME_REGEX}')
                                      )
                                 THEN value_amount ELSE 0.0 END), 0.0) AS admin_pio_cascade_usd,
                    COALESCE(SUM(CASE WHEN txn_type_code = '3'
                                      AND (
                                          NULLIF(TRIM(COALESCE(receiver_org_name, '')), '') IS NULL
                                          OR UPPER(TRIM(COALESCE(receiver_org_name, ''))) IN (
                                              'INTERNATIONAL NGO', 'PARTNER COUNTRY BASED NGO',
                                              'GOVERNMENTAL', 'GOVERMENTAL', 'UNITED NATIONS', 'MULTILATERAL', 'UN AGENCY'
                                          )
                                      )
                                 THEN value_amount ELSE 0.0 END), 0.0) AS unattrib_or_generic_usd,
                    COALESCE(SUM(CASE WHEN txn_type_code = '1'
                                      AND UPPER(COALESCE(provider_org_canon_ref, '') || ' ' || COALESCE(provider_org_name, '')) LIKE '%US-GOV%'
                                 THEN value_amount ELSE 0.0 END), 0.0) AS iati_us_inflow_usd,
                    COUNT(*) AS txn_cnt
                FROM read_parquet('{_esc(src_pq)}')
                WHERE reporting_org_canon_ref = ?
                  AND TRY_CAST(txn_year AS INTEGER) BETWEEN 2010 AND 2025
                  AND UPPER(COALESCE(currency, 'USD')) IN ('USD', '')
                """,
                [iref],
            ).fetchone()
            t3_usd = float(iati_row[0] or 0.0)
            t4_usd = float(iati_row[1] or 0.0)
            pooled_usd = float(iati_row[2] or 0.0)
            admin_pio_usd = float(iati_row[3] or 0.0)
            unattrib_usd = float(iati_row[4] or 0.0)
            iati_us_in = float(iati_row[5] or 0.0)
            txn_cnt = int(iati_row[6] or 0)

            usas_usd = 0.0
            if uei:
                ur = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(net_obligated_const_2026), 0.0)
                    FROM (
                        SELECT recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_standalone.parquet")}')
                        UNION ALL
                        SELECT recipient_uei, net_obligated_const_2026 FROM read_parquet('{_esc(norm_dir / "awards_child_orders.parquet")}')
                    )
                    WHERE UPPER(TRIM(recipient_uei)) = ?
                    """,
                    [uei],
                ).fetchone()
                usas_usd = float(ur[0] or 0.0)

            fa_usd = 0.0
            if fa_p.exists():
                fr = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(constant_dollar_amount), 0.0)
                    FROM read_parquet('{_esc(fa_p)}')
                    WHERE UPPER(COALESCE(implementing_partner_name, '')) LIKE ?
                      AND UPPER(COALESCE(transaction_type_name, '')) LIKE '%DISBURS%'
                      AND TRY_CAST(fiscal_year AS INTEGER) BETWEEN 2010 AND 2025
                    """,
                    [spec["fa_like"]],
                ).fetchone()
                fa_usd = float(fr[0] or 0.0)

            ocha_parked_usd = 0.0
            if ocha_p.exists():
                oc = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(COALESCE(residual_parked_usd, 0.0)), 0.0)
                    FROM read_parquet('{_esc(ocha_p)}')
                    WHERE UPPER(COALESCE(dest_org_names, '')) LIKE ?
                      AND TRY_CAST(year AS INTEGER) BETWEEN 2018 AND 2025
                    """,
                    [spec["ocha_like"]],
                ).fetchone()
                ocha_parked_usd = float(oc[0] or 0.0)

            us_floor = max(usas_usd, fa_usd)
            t3_den = max(t3_usd, 1.0)
            d11_queue.append(
                {
                    "iati_org_ref": iref,
                    "uei": uei,
                    "org_name": spec["name"],
                    "fa_like": spec["fa_like"],
                    "ocha_like": spec["ocha_like"],
                    "sub_pocket": spec["sub_pocket"],
                    "uses_iati_local": bool(spec["uses_iati_local"]),
                    "fenced_local": bool(spec["uses_iati_local"]),
                    "is_negative_control": bool(spec["is_control"]),
                    "us_inflow_floor_usd": round(us_floor, 2),
                    "usaspending_c26_usd": round(usas_usd, 2),
                    "fa_gov_disb_c26_usd": round(fa_usd, 2),
                    "iati_us_inflow_usd": round(iati_us_in, 2),
                    "iati_type3_usd": round(t3_usd, 2),
                    "iati_type4_usd": round(t4_usd, 2),
                    "pooled_proc_usd": round(pooled_usd, 2),
                    "admin_pio_cascade_usd": round(admin_pio_usd, 2),
                    "admin_pio_cascade_pct_of_t3": round(admin_pio_usd * 100.0 / t3_den, 2) if t3_usd > 0 else 0.0,
                    "unattrib_or_generic_usd": round(unattrib_usd, 2),
                    "unattrib_pct_of_t3": round(unattrib_usd * 100.0 / t3_den, 2) if t3_usd > 0 else 0.0,
                    "ocha_residual_parked_usd": round(ocha_parked_usd, 2),
                    "iati_txn_count": txn_cnt,
                }
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at": datetime.now(UTC).isoformat(),
        "cascade_count": len(cascade_queue),
        "d11_count": len(d11_queue),
        "cascade_queue": cascade_queue,
        "d11_queue": d11_queue,
    }
    out_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return bundle


if __name__ == "__main__":
    res = materialize_v22_cascade_and_d11_queues()
    print(f"Vein #2 Cascade ({res['cascade_count']}) + Vein #4 d11 ({res['d11_count']}) materialized:")
    for r in res["cascade_queue"]:
        tag = " [CTRL]" if r["is_negative_control"] else ""
        print(
            f"  [CASCADE] {r['uei']} | {r['org_name'][:32]:32s} | prime=${r['prime_career_nom_usd']/1e6:7.1f}M | "
            f"fsrs=${r['fsrs_dedup_usd']/1e6:6.1f}M (raw=${r['fsrs_raw_usd']/1e6:6.1f}M) | "
            f"belt={r['beltway_pct']:5.1f}% loc={r['in_country_local_pct']:5.1f}% hhi={r['hhi']:.3f}{tag}"
        )
    for r in res["d11_queue"]:
        tag = " [CTRL]" if r["is_negative_control"] else (" [FENCED]" if r["fenced_local"] else "")
        print(
            f"  [D11    ] {r['iati_org_ref']:14s} | {r['org_name'][:30]:30s} | us=${r['us_inflow_floor_usd']/1e9:5.2f}B | "
            f"t3=${r['iati_type3_usd']/1e9:6.2f}B | admPIO={r['admin_pio_cascade_pct_of_t3']:5.1f}% unatt={r['unattrib_pct_of_t3']:5.1f}% | "
            f"park=${r['ocha_residual_parked_usd']/1e6:6.1f}M{tag}"
        )
