"""CC0 Federal/Address & Authoritative EIN Bridge (`SAM.gov` Public V2 + `AuthoritativeEin`).

Stream-filters `piercewetter3/irs-990-parsed` (CC0-1.0) via DuckDB `httpfs` without
downloading monolithic raw files, attaching:
  1. `sam_crosswalk_entities.parquet` — CAGE codes, physical & mailing street addresses,
     `entity_url`, `business_types`, and `primary_naics` for every `entity_crosswalk` UEI.
  2. `sam_shared_address_clusters.parquet` — deterministic shared physical street address
     clusters across federal vendors (`>= 2` distinct UEIs at the same normalized street+ZIP5).
  3. `authoritative_ein_matches.parquet` — unambiguous normalized-name -> EIN linkages
     for `entity_crosswalk` entities lacking EINs and `irs990_schedules_part7b` (`>$100k`)
     contractors (quarantining multi-EIN name collisions as `AMBIGUOUS_MULTI_EIN`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet

SAM_ENTITIES_HF_URL = (
    "https://huggingface.co/datasets/piercewetter3/irs-990-parsed/resolve/main/sam_entities.parquet"
)
AUTHORITATIVE_EIN_HF_URL = (
    "https://huggingface.co/datasets/piercewetter3/irs-990-parsed/resolve/main/AuthoritativeEin.parquet"
)

SAM_OUT_DIR = PARQUET_DIR / "sam_public_v2"


def _esc(val: Path | str) -> str:
    return str(val).replace("'", "''")


def normalize_org_name_sql(col: str) -> str:
    """SQL expression matching `normalize_entity_name` for deterministic cross-ledger joins."""
    return (
        f"TRIM(REGEXP_REPLACE("
        f"REGEXP_REPLACE(UPPER(COALESCE({col}, '')), '[^A-Z0-9 ]', ' ', 'g'), "
        f"'\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'"
        f"))"
    )


def normalize_street_sql(line1_col: str, city_col: str, state_col: str, zip_col: str) -> str:
    """Normalized physical address key (`STREET | CITY | ST | ZIP5`) for co-location clustering."""
    return (
        f"CASE WHEN NULLIF(TRIM(COALESCE({line1_col}, '')), '') IS NULL THEN NULL "
        f"ELSE "
        f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(UPPER(COALESCE({line1_col}, '')), '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) "
        f"|| '|' || TRIM(REGEXP_REPLACE(UPPER(COALESCE({city_col}, '')), '[^A-Z0-9 ]', ' ', 'g')) "
        f"|| '|' || UPPER(TRIM(COALESCE({state_col}, ''))) "
        f"|| '|' || LEFT(REGEXP_REPLACE(COALESCE({zip_col}, ''), '[^0-9]', '', 'g'), 5) "
        f"END"
    )


def normalize_org_name_py(raw: str | None) -> str:
    """Python equivalent of `normalize_org_name_sql`."""
    if not raw:
        return ""
    cleaned = re.sub(r"[^A-Z0-9 ]", " ", raw.upper())
    cleaned = re.sub(
        r"\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\b",
        "",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def ingest_sam_public_v2_and_ein_bridge(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    sam_source: str = SAM_ENTITIES_HF_URL,
    ein_source: str = AUTHORITATIVE_EIN_HF_URL,
) -> dict[str, Any]:
    """Stream-filter SAM.gov Public V2 and AuthoritativeEin (CC0) against local Parquet tables."""
    target_dir = out_dir or (parquet_root / "sam_public_v2")
    target_dir.mkdir(parents=True, exist_ok=True)

    cw_path = parquet_root / "normalized" / "entity_crosswalk.parquet"
    if not cw_path.exists():
        raise FileNotFoundError(f"Missing entity_crosswalk.parquet at {cw_path}")

    use_httpfs = str(sam_source).startswith("http") or str(ein_source).startswith("http")
    sam_esc = _esc(sam_source)
    ein_esc = _esc(ein_source)
    cw_esc = _esc(cw_path)

    part7b_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
    dom_p7b = parquet_root / "domestic_cohort" / "irs990_schedules_part7b.parquet"
    if dom_p7b.exists():
        part7b_files.append(dom_p7b)

    with memory_duckdb() as conn:
        if use_httpfs:
            conn.execute("INSTALL httpfs; LOAD httpfs;")

        # 1. SAM.gov Public V2 entities scoped to our entity_crosswalk UEIs
        sam_dst = target_dir / "sam_crosswalk_entities.parquet"
        sam_addr_expr = normalize_street_sql("s.phy_line1", "s.phy_city", "s.phy_state", "s.phy_zip5")
        sam_name_expr = normalize_org_name_sql("s.legal_name")
        sam_res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=f"""
                WITH cw_ueis AS (
                    SELECT
                        UPPER(TRIM(uei)) AS uei_key,
                        ANY_VALUE(canonical_entity_id) AS canonical_entity_id,
                        ANY_VALUE(canonical_name_norm) AS crosswalk_name,
                        ANY_VALUE(entity_class) AS entity_class,
                        ANY_VALUE(ein) AS crosswalk_ein
                    FROM read_parquet('{cw_esc}')
                    WHERE uei IS NOT NULL AND TRIM(uei) <> ''
                    GROUP BY 1
                ),
                sam_dedup AS (
                    SELECT DISTINCT ON (UPPER(TRIM(uei)))
                        UPPER(TRIM(uei)) AS uei,
                        NULLIF(TRIM(cage), '') AS cage,
                        NULLIF(TRIM(purpose), '') AS purpose,
                        registration_date,
                        expiration_date,
                        last_update_date,
                        activation_date,
                        NULLIF(TRIM(legal_name), '') AS legal_name,
                        NULLIF(TRIM(dba_name), '') AS dba_name,
                        NULLIF(TRIM(phy_line1), '') AS phy_line1,
                        NULLIF(TRIM(phy_line2), '') AS phy_line2,
                        NULLIF(TRIM(phy_city), '') AS phy_city,
                        NULLIF(TRIM(phy_state), '') AS phy_state,
                        LEFT(REGEXP_REPLACE(COALESCE(phy_zip, ''), '[^0-9]', '', 'g'), 5) AS phy_zip5,
                        NULLIF(TRIM(phy_country), '') AS phy_country,
                        NULLIF(TRIM(mail_line1), '') AS mail_line1,
                        NULLIF(TRIM(mail_city), '') AS mail_city,
                        NULLIF(TRIM(mail_state), '') AS mail_state,
                        LEFT(REGEXP_REPLACE(COALESCE(mail_zip, ''), '[^0-9]', '', 'g'), 5) AS mail_zip5,
                        NULLIF(TRIM(mail_country), '') AS mail_country,
                        NULLIF(TRIM(entity_url), '') AS entity_url,
                        NULLIF(TRIM(business_types), '') AS business_types,
                        NULLIF(TRIM(primary_naics), '') AS primary_naics
                    FROM read_parquet('{sam_esc}')
                    WHERE uei IS NOT NULL AND TRIM(uei) <> ''
                    ORDER BY UPPER(TRIM(uei)), last_update_date DESC NULLS LAST
                )
                SELECT
                    s.uei,
                    c.canonical_entity_id,
                    c.crosswalk_name,
                    c.entity_class,
                    c.crosswalk_ein,
                    s.cage,
                    s.purpose,
                    s.registration_date,
                    s.expiration_date,
                    s.last_update_date,
                    s.activation_date,
                    s.legal_name,
                    REGEXP_REPLACE({sam_name_expr}, '\\s+', ' ', 'g') AS legal_name_norm,
                    s.dba_name,
                    s.phy_line1,
                    s.phy_line2,
                    s.phy_city,
                    s.phy_state,
                    NULLIF(s.phy_zip5, '') AS phy_zip5,
                    s.phy_country,
                    {sam_addr_expr} AS phy_addr_norm,
                    s.mail_line1,
                    s.mail_city,
                    s.mail_state,
                    NULLIF(s.mail_zip5, '') AS mail_zip5,
                    s.mail_country,
                    s.entity_url,
                    s.business_types,
                    s.primary_naics,
                    'CC0-1.0:piercewetter3/irs-990-parsed/sam_entities' AS source_license
                FROM cw_ueis c
                INNER JOIN sam_dedup s ON c.uei_key = s.uei
            """,
            dest_path=sam_dst,
            order_by="uei",
        )

        # 2. Shared physical street address clusters (>= 2 distinct UEIs at identical physical street+city+state+zip5)
        sam_dst_esc = _esc(sam_dst)
        awards_standalone = parquet_root / "normalized" / "awards_standalone.parquet"
        awards_child = parquet_root / "normalized" / "awards_child_orders.parquet"
        has_awards = awards_standalone.exists() and awards_child.exists()
        if has_awards:
            oblig_cte = f"""
                uei_oblig AS (
                    SELECT UPPER(TRIM(recipient_uei)) AS uei, SUM(CAST(net_obligated AS DOUBLE)) AS total_oblig_usd
                    FROM (
                        SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(awards_standalone)}')
                        UNION ALL
                        SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(awards_child)}')
                    )
                    WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                    GROUP BY 1
                )
            """
        else:
            oblig_cte = """
                uei_oblig AS (
                    SELECT CAST(NULL AS VARCHAR) AS uei, CAST(0.0 AS DOUBLE) AS total_oblig_usd WHERE 1 = 0
                )
            """

        cluster_dst = target_dir / "sam_shared_address_clusters.parquet"
        cluster_res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=f"""
                WITH {oblig_cte},
                enriched AS (
                    SELECT
                        s.*,
                        COALESCE(o.total_oblig_usd, 0.0) AS total_oblig_usd
                    FROM read_parquet('{sam_dst_esc}') s
                    LEFT JOIN uei_oblig o ON s.uei = o.uei
                    WHERE s.phy_addr_norm IS NOT NULL
                      AND s.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
                      AND NOT REGEXP_MATCHES(UPPER(COALESCE(s.phy_line1, '')), '^(P\\.?\\s*O\\.?\\s*BOX|PO BOX|POST OFFICE BOX|EMBASSY|USAID|U S EMBASSY|DEPARTMENT OF STATE|N/A|NONE|UNKNOWN)')
                )
                SELECT
                    phy_addr_norm,
                    ANY_VALUE(phy_line1) AS sample_phy_line1,
                    ANY_VALUE(phy_city) AS phy_city,
                    ANY_VALUE(phy_state) AS phy_state,
                    ANY_VALUE(phy_zip5) AS phy_zip5,
                    ANY_VALUE(phy_country) AS phy_country,
                    COUNT(DISTINCT uei) AS distinct_uei_count,
                    COUNT(DISTINCT legal_name_norm) AS distinct_legal_name_count,
                    COUNT(DISTINCT entity_class) AS distinct_entity_class_count,
                    ROUND(SUM(total_oblig_usd), 2) AS cluster_total_oblig_usd,
                    STRING_AGG(DISTINCT entity_class, ',' ORDER BY entity_class) AS entity_classes,
                    STRING_AGG(uei || ':' || COALESCE(legal_name, ''), ' ; ' ORDER BY total_oblig_usd DESC, uei) AS member_ueis_and_names
                FROM enriched
                GROUP BY phy_addr_norm
                HAVING COUNT(DISTINCT uei) >= 2 AND COUNT(DISTINCT legal_name_norm) >= 2
            """,
            dest_path=cluster_dst,
            order_by="cluster_total_oblig_usd DESC, distinct_uei_count DESC, phy_addr_norm",
        )

        # 3. AuthoritativeEin bridge for entity_crosswalk (missing EIN) + Part VII-B contractors
        p7b_union_sql = ""
        if part7b_files:
            p7b_paths_sql = ", ".join(f"'{_esc(p)}'" for p in part7b_files)
            p7b_union_sql = f"""
                UNION ALL
                SELECT
                    'PART7B_CONTRACTOR' AS target_source,
                    ein AS source_key,
                    contractor_name AS raw_name,
                    REGEXP_REPLACE({normalize_org_name_sql('contractor_name')}, '\\s+', ' ', 'g') AS name_norm,
                    CAST(NULL AS VARCHAR) AS entity_class
                FROM read_parquet([{p7b_paths_sql}], union_by_name=true)
                WHERE contractor_name IS NOT NULL AND TRIM(contractor_name) <> ''
            """

        ein_dst = target_dir / "authoritative_ein_matches.parquet"
        ein_res = write_sorted_zstd_parquet(
            conn=conn,
            select_sql=f"""
                WITH targets AS (
                    SELECT DISTINCT
                        target_source,
                        source_key,
                        raw_name,
                        name_norm,
                        entity_class
                    FROM (
                        SELECT
                            'ENTITY_CROSSWALK_NO_EIN' AS target_source,
                            canonical_entity_id AS source_key,
                            canonical_name_norm AS raw_name,
                            REGEXP_REPLACE({normalize_org_name_sql('canonical_name_norm')}, '\\s+', ' ', 'g') AS name_norm,
                            entity_class
                        FROM read_parquet('{cw_esc}')
                        WHERE (ein IS NULL OR TRIM(ein) = '')
                          AND entity_class <> 'REDACTED_AGGREGATE_BUCKET'
                          AND canonical_name_norm IS NOT NULL AND TRIM(canonical_name_norm) <> ''
                        {p7b_union_sql}
                    )
                    WHERE LENGTH(name_norm) >= 4
                ),
                auth_raw AS (
                    SELECT
                        REGEXP_REPLACE({normalize_org_name_sql('name')}, '\\s+', ' ', 'g') AS name_norm,
                        LPAD(REGEXP_REPLACE(COALESCE(ein, ''), '[^0-9]', '', 'g'), 9, '0') AS ein_clean,
                        SUM(COALESCE(count, 1)) AS total_filings_count,
                        ANY_VALUE(name) AS auth_sample_name
                    FROM read_parquet('{ein_esc}')
                    WHERE name IS NOT NULL AND ein IS NOT NULL
                    GROUP BY 1, 2
                    HAVING LENGTH(ein_clean) = 9 AND ein_clean <> '000000000' AND LENGTH(name_norm) >= 4
                ),
                auth_agg AS (
                    SELECT
                        name_norm,
                        COUNT(DISTINCT ein_clean) AS candidate_ein_count,
                        SUM(total_filings_count) AS total_evidence_count,
                        ARG_MAX(ein_clean, total_filings_count) AS top_ein,
                        MAX(total_filings_count) AS top_ein_count,
                        ARG_MAX(auth_sample_name, total_filings_count) AS auth_sample_name
                    FROM auth_raw
                    GROUP BY name_norm
                )
                SELECT
                    t.target_source,
                    t.source_key,
                    t.raw_name,
                    t.name_norm,
                    t.entity_class,
                    CASE
                        WHEN a.candidate_ein_count = 1 AND a.top_ein_count >= 2 THEN 'UNIQUE_AUTHORITATIVE_EIN'
                        WHEN a.candidate_ein_count = 1 THEN 'SINGLETON_AUTHORITATIVE_EIN'
                        WHEN a.candidate_ein_count > 1 AND a.top_ein_count >= 5 * (a.total_evidence_count - a.top_ein_count) THEN 'DOMINANT_AUTHORITATIVE_EIN'
                        ELSE 'AMBIGUOUS_MULTI_EIN'
                    END AS match_status,
                    CASE
                        WHEN a.candidate_ein_count = 1
                          OR (a.candidate_ein_count > 1 AND a.top_ein_count >= 5 * (a.total_evidence_count - a.top_ein_count))
                        THEN a.top_ein
                        ELSE NULL
                    END AS matched_ein,
                    a.candidate_ein_count,
                    a.top_ein_count,
                    a.total_evidence_count,
                    a.auth_sample_name,
                    'CC0-1.0:piercewetter3/irs-990-parsed/AuthoritativeEin' AS source_license
                FROM targets t
                INNER JOIN auth_agg a ON t.name_norm = a.name_norm
            """,
            dest_path=ein_dst,
            order_by="target_source, match_status, name_norm, source_key",
        )

        # Compute summary diagnostics
        sam_by_class = conn.execute(
            f"""
            SELECT entity_class, COUNT(*) AS cnt, COUNT(cage) AS with_cage, COUNT(phy_addr_norm) AS with_phy_addr
            FROM read_parquet('{sam_dst_esc}')
            GROUP BY 1 ORDER BY 2 DESC
            """
        ).fetchall()

        top_clusters = conn.execute(
            f"""
            SELECT phy_addr_norm, distinct_uei_count, distinct_legal_name_count, cluster_total_oblig_usd, entity_classes, LEFT(member_ueis_and_names, 180)
            FROM read_parquet('{_esc(cluster_dst)}')
            LIMIT 10
            """
        ).fetchall()

        ein_summary = conn.execute(
            f"""
            SELECT target_source, match_status, COUNT(*) AS rows, COUNT(DISTINCT matched_ein) AS distinct_eins
            FROM read_parquet('{_esc(ein_dst)}')
            GROUP BY 1, 2
            ORDER BY 1, 3 DESC
            """
        ).fetchall()

    report = {
        "sam_crosswalk_entities_rows": sam_res.row_count,
        "sam_crosswalk_entities_mb": round(sam_dst.stat().st_size / (1024 * 1024), 3),
        "sam_by_entity_class": [
            {"entity_class": r[0], "rows": int(r[1]), "with_cage": int(r[2]), "with_phy_addr": int(r[3])}
            for r in sam_by_class
        ],
        "sam_shared_address_clusters_rows": cluster_res.row_count,
        "top_shared_address_clusters": [
            {
                "phy_addr_norm": r[0],
                "distinct_uei_count": int(r[1]),
                "distinct_legal_name_count": int(r[2]),
                "cluster_total_oblig_usd": float(r[3] or 0.0),
                "entity_classes": r[4],
                "members_preview": r[5],
            }
            for r in top_clusters
        ],
        "authoritative_ein_matches_rows": ein_res.row_count,
        "authoritative_ein_summary": [
            {
                "target_source": r[0],
                "match_status": r[1],
                "rows": int(r[2]),
                "distinct_eins": int(r[3]),
            }
            for r in ein_summary
        ],
    }
    (target_dir / "sam_public_v2_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(ingest_sam_public_v2_and_ein_bridge(), indent=2))
