"""Deterministic cross-ledger unmasking of USAspending redacted recipient buckets.

Recovers real recipient identities behind 'MISCELLANEOUS FOREIGN AWARDEES' and
'DOMESTIC AWARDEES UNDISCLOSED' using strictly deterministic, verifiable public-record
joins already inside the local Parquet lake (zero guessing, zero web scraping):

  Tier 1 (SAME_AWARD_UNMASKED_MOD):
      Another modification on the exact same `generated_unique_award_id` in
      `usaspending_prime` carries a valid, non-redacted recipient name.
  Tier 2 (FOREIGN_ASSISTANCE_EXACT_CODE):
      Exact normalized award-code match (`norm_award_code == REGEXP_REPLACE(activity_project_number, ...)`)
      against `foreign_assistance_1946_2026.parquet` (`implementing_partner_name`).
  Tier 3 (PARENT_IDV_UNAMBIGUOUS):
      Unambiguous single-vendor parent IDV (`COUNT(DISTINCT recipient_name_norm) = 1`)
      matched on `norm_parent_piid` in `awards_idv_parents.parquet`.
  Tier 4 (FSRS_SUBAWARD_PRIME):
      Exact match on `prime_award_unique_key` in `unified_subawards.parquet`
      with an unredacted `prime_or_passthrough_name` (and always attaches
      named downstream sub-recipients when present).
  Tier 5 (AWARD_DESCRIPTION_EXPLICIT):
      Explicit institutional name inside the government's own `award_description`
      (e.g., World Bank / ARTF, UN World Food Programme, UNICEF, UNHCR, WHO, IOM,
      The Global Fund, GAVI Alliance).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet

REDACTED_NAMES = ("MISCELLANEOUS FOREIGN AWARDEES", "DOMESTIC AWARDEES UNDISCLOSED")

_BAD_NAME_SQL = """
    ({col} IS NOT NULL AND TRIM({col}) <> ''
     AND UPPER({col}) NOT IN (
         'MISCELLANEOUS FOREIGN AWARDEES',
         'DOMESTIC AWARDEES UNDISCLOSED',
         'REDACTED DUE TO PII',
         'MULTIPLE RECIPIENTS',
         'MULTIPLE FOREIGN RECIPIENTS',
         'UNKNOWN',
         'NOT APPLICABLE',
         'N/A',
         'NONE',
         'VARIOUS',
         'VARIOUS RECIPIENTS'
     )
     AND UPPER({col}) NOT LIKE '%MISCELLANEOUS%'
     AND UPPER({col}) NOT LIKE '%UNDISCLOSED%'
     AND UPPER({col}) NOT LIKE '%REDACTED%'
     AND UPPER({col}) NOT LIKE '%UNKNOWN%'
     AND UPPER({col}) NOT LIKE '%ENTERPRISE FUNDS%'
     AND UPPER({col}) NOT LIKE '%NOT APPLICABLE%'
     AND NOT REGEXP_MATCHES(UPPER(TRIM({col})), '^[0-9\\-]+$')
     AND NOT REGEXP_MATCHES(UPPER(TRIM({col})), '^[A-Z0-9]{{12}}$'))
"""


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def _find_foreign_assistance_parquet(parquet_root: Path) -> Path | None:
    candidates = [
        parquet_root / "foreign_assistance" / "foreign_assistance_1946_2026.parquet",
        parquet_root / "foreign_assistance_1946_2026.parquet",
        REPO_ROOT / "usaid" / "data" / "foreign_assistance" / "foreign_assistance_1946_2026.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def build_redacted_award_unmasking(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build `redacted_award_unmasking.parquet` and summary JSON via 5 deterministic public tiers."""
    norm_dir = parquet_root / "normalized"
    target_dir = out_dir or norm_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    sa_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    idv_p = norm_dir / "awards_idv_parents.parquet"
    sub_p = norm_dir / "unified_subawards.parquet"
    fa_p = _find_foreign_assistance_parquet(parquet_root)
    prime_files = list((parquet_root / "usaspending_prime").glob("**/*.parquet"))

    if not sa_p.exists():
        raise FileNotFoundError(f"Missing normalized awards file: {sa_p}")

    out_parquet = target_dir / "redacted_award_unmasking.parquet"
    out_summary = target_dir / "redacted_award_unmasking_summary.json"

    awd_parts = [
        f"""
        SELECT generated_unique_award_id, norm_award_code, norm_parent_piid,
               parent_generated_unique_award_id, award_bucket, awarding_agency_code,
               awarding_office_name, recipient_name_norm AS redacted_bucket,
               pop_country_code, min_fiscal_year, max_fiscal_year,
               CAST(net_obligated AS DOUBLE) AS net_obligated_nominal,
               CAST(net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
               CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS cumulative_outlays_nominal,
               award_description
        FROM read_parquet('{_esc(sa_p)}')
        WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
        """
    ]
    if ch_p.exists():
        awd_parts.append(
            f"""
            SELECT generated_unique_award_id, norm_award_code, norm_parent_piid,
                   parent_generated_unique_award_id, award_bucket, awarding_agency_code,
                   awarding_office_name, recipient_name_norm AS redacted_bucket,
                   pop_country_code, min_fiscal_year, max_fiscal_year,
                   CAST(net_obligated AS DOUBLE) AS net_obligated_nominal,
                   CAST(net_obligated_const_2026 AS DOUBLE) AS net_obligated_const_2026,
                   CAST(COALESCE(cumulative_outlays, 0.0) AS DOUBLE) AS cumulative_outlays_nominal,
                   award_description
            FROM read_parquet('{_esc(ch_p)}')
            WHERE recipient_name_norm IN ('MISCELLANEOUS FOREIGN AWARDEES', 'DOMESTIC AWARDEES UNDISCLOSED')
            """
        )

    prime_glob = _esc(parquet_root / "usaspending_prime" / "**" / "*.parquet")
    tier1_sql = (
        f"""
        SELECT generated_unique_award_id,
               ARG_MAX(recipient_name_norm, action_date) AS t1_name,
               ARG_MAX(NULLIF(recipient_uei, ''), action_date) AS t1_uei,
               COUNT(*) AS t1_mod_count
        FROM read_parquet('{prime_glob}', union_by_name=true)
        WHERE {_BAD_NAME_SQL.format(col='recipient_name_norm')}
        GROUP BY generated_unique_award_id
        """
        if prime_files
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t1_name, NULL::VARCHAR AS t1_uei, 0::BIGINT AS t1_mod_count WHERE FALSE"
    )

    tier2_sql = (
        f"""
        SELECT UPPER(REGEXP_REPLACE(activity_project_number, '[^A-Za-z0-9]', '', 'g')) AS norm_code,
               ARG_MAX(implementing_partner_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_name,
               ARG_MAX(activity_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_activity_name,
               ARG_MAX(implementing_partner_category_name, ABS(CAST(current_dollar_amount AS DOUBLE))) AS t2_partner_cat
        FROM read_parquet('{_esc(fa_p)}')
        WHERE activity_project_number IS NOT NULL AND TRIM(activity_project_number) <> ''
          AND {_BAD_NAME_SQL.format(col='implementing_partner_name')}
        GROUP BY 1
        """
        if fa_p and fa_p.exists()
        else "SELECT NULL::VARCHAR AS norm_code, NULL::VARCHAR AS t2_name, NULL::VARCHAR AS t2_activity_name, NULL::VARCHAR AS t2_partner_cat WHERE FALSE"
    )

    tier3_sql = (
        f"""
        SELECT norm_parent_piid,
               MAX(recipient_name_norm) AS t3_name,
               MAX(NULLIF(recipient_uei, '')) AS t3_uei
        FROM (
            SELECT norm_award_code AS norm_parent_piid, recipient_name_norm, recipient_uei
            FROM read_parquet('{_esc(idv_p)}')
            WHERE norm_award_code IS NOT NULL AND norm_award_code <> ''
              AND {_BAD_NAME_SQL.format(col='recipient_name_norm')}
        )
        GROUP BY norm_parent_piid
        HAVING COUNT(DISTINCT recipient_name_norm) = 1
        """
        if idv_p.exists()
        else "SELECT NULL::VARCHAR AS norm_parent_piid, NULL::VARCHAR AS t3_name, NULL::VARCHAR AS t3_uei WHERE FALSE"
    )

    tier4_sql = (
        f"""
        SELECT prime_award_unique_key AS generated_unique_award_id,
               MAX(CASE WHEN {_BAD_NAME_SQL.format(col='prime_or_passthrough_name')} THEN prime_or_passthrough_name END) AS t4_prime_name,
               COUNT(*) AS subaward_count,
               SUM(CAST(COALESCE(subaward_amount_const_2026, 0.0) AS DOUBLE)) AS subaward_total_const_2026,
               STRING_AGG(DISTINCT subawardee_name_norm, '; ' ORDER BY subawardee_name_norm) AS subawardees_csv
        FROM read_parquet('{_esc(sub_p)}')
        WHERE prime_award_unique_key IS NOT NULL
        GROUP BY prime_award_unique_key
        """
        if sub_p.exists()
        else "SELECT NULL::VARCHAR AS generated_unique_award_id, NULL::VARCHAR AS t4_prime_name, 0::BIGINT AS subaward_count, 0.0::DOUBLE AS subaward_total_const_2026, NULL::VARCHAR AS subawardees_csv WHERE FALSE"
    )

    # Tier 5: strict explicit multilateral entity regex inside the government's own award_description
    t5_case = """
        CASE
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%WORLD BANK%'
                 OR UPPER(COALESCE(m.award_description, '')) LIKE '%ADMINISTERS THE ARTF%'
                THEN 'WORLD BANK (IBRD / ARTF)'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%WORLD FOOD PROGRAM%'
                THEN 'UNITED NATIONS WORLD FOOD PROGRAMME'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%UNICEF%'
                THEN 'UNICEF'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%UNHCR%'
                THEN 'UN REFUGEE AGENCY (UNHCR)'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%WORLD HEALTH ORGANIZATION%'
                THEN 'WORLD HEALTH ORGANIZATION'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%INTERNATIONAL ORGANIZATION FOR MIGRATION%'
                THEN 'INTERNATIONAL ORGANIZATION FOR MIGRATION'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%GLOBAL FUND%'
                THEN 'THE GLOBAL FUND (AIDS, TB & MALARIA)'
            WHEN UPPER(COALESCE(m.award_description, '')) LIKE '%GAVI%'
                THEN 'GAVI ALLIANCE'
            ELSE NULL
        END
    """

    full_sql = f"""
    WITH masked AS ({' UNION ALL '.join(awd_parts)}),
    t1 AS ({tier1_sql}),
    t2 AS ({tier2_sql}),
    t3 AS ({tier3_sql}),
    t4 AS ({tier4_sql}),
    joined AS (
        SELECT
            m.generated_unique_award_id,
            m.norm_award_code,
            m.award_bucket,
            m.awarding_agency_code,
            m.awarding_office_name,
            m.redacted_bucket,
            m.pop_country_code,
            m.min_fiscal_year,
            m.max_fiscal_year,
            m.net_obligated_nominal,
            m.net_obligated_const_2026,
            m.cumulative_outlays_nominal,
            m.award_description,
            COALESCE(t1.t1_name, t2.t2_name, t3.t3_name, t4.t4_prime_name, {t5_case}) AS resolved_recipient_name,
            COALESCE(t1.t1_uei, t3.t3_uei) AS resolved_uei,
            CASE
                WHEN t1.t1_name IS NOT NULL THEN 'SAME_AWARD_UNMASKED_MOD'
                WHEN t2.t2_name IS NOT NULL THEN 'FOREIGN_ASSISTANCE_EXACT_CODE'
                WHEN t3.t3_name IS NOT NULL THEN 'PARENT_IDV_UNAMBIGUOUS'
                WHEN t4.t4_prime_name IS NOT NULL THEN 'FSRS_SUBAWARD_PRIME'
                WHEN ({t5_case}) IS NOT NULL THEN 'AWARD_DESCRIPTION_EXPLICIT'
                ELSE 'STILL_REDACTED'
            END AS unmask_method,
            CASE
                WHEN t1.t1_name IS NOT NULL THEN 'HIGH'
                WHEN t2.t2_name IS NOT NULL THEN 'HIGH'
                WHEN t3.t3_name IS NOT NULL THEN 'HIGH'
                WHEN t4.t4_prime_name IS NOT NULL THEN 'HIGH'
                WHEN ({t5_case}) IS NOT NULL THEN 'MEDIUM_HIGH'
                ELSE 'NONE'
            END AS unmask_confidence,
            t2.t2_activity_name AS fa_activity_name,
            t2.t2_partner_cat AS fa_partner_category,
            COALESCE(t4.subaward_count, 0) AS fsrs_subaward_count,
            COALESCE(t4.subaward_total_const_2026, 0.0) AS fsrs_subaward_const_2026,
            LEFT(COALESCE(t4.subawardees_csv, ''), 240) AS fsrs_named_subawardees
        FROM masked m
        LEFT JOIN t1 ON m.generated_unique_award_id = t1.generated_unique_award_id
        LEFT JOIN t2 ON m.norm_award_code = t2.norm_code
        LEFT JOIN t3 ON m.norm_parent_piid = t3.norm_parent_piid
        LEFT JOIN t4 ON m.generated_unique_award_id = t4.generated_unique_award_id
    )
    SELECT *
    FROM joined
    WHERE unmask_method <> 'STILL_REDACTED' OR fsrs_subaward_count > 0
    """

    with memory_duckdb() as conn:
        write_sorted_zstd_parquet(
            conn,
            full_sql,
            out_parquet,
            order_by="net_obligated_const_2026 DESC NULLS LAST",
        )

        # Compute full reconciliation statistics (total masked vs unmasked by bucket & tier)
        stats_sql = f"""
        WITH masked AS ({' UNION ALL '.join(awd_parts)}),
        unm AS (SELECT * FROM read_parquet('{_esc(out_parquet)}'))
        SELECT
            m.redacted_bucket,
            COALESCE(u.unmask_method, 'STILL_REDACTED') AS method,
            COUNT(*) AS award_count,
            ROUND(SUM(m.net_obligated_const_2026), 2) AS total_const_2026
        FROM masked m
        LEFT JOIN unm u USING (generated_unique_award_id)
        GROUP BY 1, 2
        ORDER BY 1, 4 DESC
        """
        breakdown = [
            {
                "redacted_bucket": str(r[0]),
                "method": str(r[1]),
                "award_count": int(r[2]),
                "total_const_2026": float(r[3] or 0.0),
            }
            for r in conn.execute(stats_sql).fetchall()
        ]

        top_partners = [
            {
                "resolved_recipient_name": str(r[0]),
                "award_count": int(r[1]),
                "total_const_2026": float(r[2] or 0.0),
                "methods": str(r[3]),
            }
            for r in conn.execute(
                f"""
                SELECT resolved_recipient_name,
                       COUNT(*) AS cnt,
                       ROUND(SUM(net_obligated_const_2026), 2) AS tot26,
                       STRING_AGG(DISTINCT unmask_method, ', ' ORDER BY unmask_method) AS methods
                FROM read_parquet('{_esc(out_parquet)}')
                WHERE unmask_method <> 'STILL_REDACTED' AND resolved_recipient_name IS NOT NULL
                GROUP BY 1
                ORDER BY 3 DESC
                LIMIT 25
                """
            ).fetchall()
        ]

        # Remaining still-redacted >=$10M FOIA priority list
        foia_remaining = conn.execute(
            f"""
            WITH masked AS ({' UNION ALL '.join(awd_parts)}),
            unm AS (SELECT generated_unique_award_id, unmask_method FROM read_parquet('{_esc(out_parquet)}'))
            SELECT COUNT(*) AS cnt, ROUND(SUM(m.net_obligated_const_2026), 2) AS tot26
            FROM masked m
            LEFT JOIN unm u USING (generated_unique_award_id)
            WHERE COALESCE(u.unmask_method, 'STILL_REDACTED') = 'STILL_REDACTED'
              AND m.net_obligated_const_2026 >= 10000000
            """
        ).fetchone()

    total_unmasked_awards = sum(b["award_count"] for b in breakdown if b["method"] != "STILL_REDACTED")
    total_unmasked_usd = round(sum(b["total_const_2026"] for b in breakdown if b["method"] != "STILL_REDACTED"), 2)
    total_redacted_awards = sum(b["award_count"] for b in breakdown)
    total_redacted_usd = round(sum(b["total_const_2026"] for b in breakdown), 2)

    summary = {
        "total_redacted_awards": total_redacted_awards,
        "total_redacted_const_2026_usd": total_redacted_usd,
        "total_unmasked_awards": total_unmasked_awards,
        "total_unmasked_const_2026_usd": total_unmasked_usd,
        "unmasked_dollar_share_pct": round(100.0 * total_unmasked_usd / total_redacted_usd, 2) if total_redacted_usd > 0 else 0.0,
        "still_redacted_major_10m_plus_awards": int(foia_remaining[0] or 0) if foia_remaining else 0,
        "still_redacted_major_10m_plus_usd": float(foia_remaining[1] or 0.0) if foia_remaining else 0.0,
        "by_bucket_and_method": breakdown,
        "top_unmasked_recipients": top_partners,
        "output_parquet": str(out_parquet),
    }
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    res = build_redacted_award_unmasking()
    print(
        f"Unmasked {res['total_unmasked_awards']:,} of {res['total_redacted_awards']:,} redacted awards "
        f"(${res['total_unmasked_const_2026_usd'] / 1e9:.2f}B / ${res['total_redacted_const_2026_usd'] / 1e9:.2f}B = "
        f"{res['unmasked_dollar_share_pct']:.1f}%)"
    )
    for row in res["by_bucket_and_method"]:
        print(f"  {row['redacted_bucket']:32s} | {row['method']:30s} | {row['award_count']:7,d} | ${row['total_const_2026'] / 1e9:6.2f}B")
    print("\nTop 15 Unmasked Recipients:")
    for tp in res["top_unmasked_recipients"][:15]:
        print(f"  ${tp['total_const_2026'] / 1e9:6.2f}B ({tp['award_count']:4d} awards) | {tp['resolved_recipient_name']} [{tp['methods']}]")


if __name__ == "__main__":
    main()
