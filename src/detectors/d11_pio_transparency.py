"""Detector d11 (`v1.7b`): Multilateral / UN PIO & Foreign Aid Transparency Pack (`IATI` + `UN-OCHA FTS`).

Implements `PACK_MULTILATERAL_PIO_AND_FOREIGN` (`packs/multilateral_pio.yaml`) across all clean
`FOREIGN_OR_MULTILATERAL` entities (`USAspending` + `ForeignAssistance.gov` + `IATI` + `UN-OCHA FTS`),
emitting:
1. `d11_pio_transparency_leads.parquet` (standard `DETECTOR_LEAD_SCHEMA`)
2. `d11_f7_entity_metrics.parquet` (per-UEI Family `F7: IATI_OCHA_MULTILAT` p-values for `wide_net_ranker.py`)

Key domain & aid-accounting safeguards built in:
- **Clean Universe Gate:** Excludes redacted placeholders & CSV-shifted U.S. domestic firms.
- **IATI Dual-Side Deduplication:** Deduplicates bilateral donor `txn_type='3'` vs PIO `txn_type IN ('1','11')`
  via `(provider_org_canon_ref, receiver_org_canon_ref, COALESCE(provider_activity_id, iati_identifier), txn_year)`.
- **OCHA FTS Residual Parked Cash:** Uses `residual_parked_usd = MAX(0, fullParkedAmountUSD - SUM(childFlowIds))`
  rather than gross `fullParkedAmountUSD` so already-disbursed parent grants never trigger false alerts.
- **Zero-Selection-Bias Non-Reporter Scoring (`F7`):** Keeps Family `F7` observable for EVERY clean
  `FOREIGN_OR_MULTILATERAL` entity `>= $5M` even when it publishes zero IATI XML rows, preventing
  non-reporting entities from dropping `F7` out of their observable family set `O_i`.
- **Valid FPDS Codes Only:** Restricts sole-source calculations strictly to valid FPDS `extent_competed`
  codes `('A','B','C','D','E','F','G','CDO','NDO')` and neutralizes commercial data/software NAICS.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from detectors.base import DETECTOR_LEAD_SCHEMA, ValidationReport
from ingest.iati import KNOWN_PIO_CANON_REFS

REDACTED_UEIS = ("LN9PU5M2YZN5", "KA5HQCLKUVW1", "NN2NGPDNCK23", "ZZPRNXXMD6W7", "ZZNUPTS7W5J3", "ZLHSJ6VUN627")
VALID_FPDS_COMPETED = ("A", "B", "C", "D", "E", "F", "G", "CDO", "NDO")
SOLE_SOURCE_FPDS = ("B", "C", "G", "NDO")
COMMERCIAL_DATA_NAICS = ("511210", "513210", "516210", "518210", "519130", "519290")

# Deterministic name-pattern -> canonical IATI PIO org-ID bridge for major UN/Multilateral PIOs
PIO_NAME_TO_IATI_REF: tuple[tuple[str, str], ...] = (
    (r"\bWORLD FOOD PROG|\bWFP\b", "XM-DAC-41140"),
    (r"\bUNICEF\b|UNITED NATIONS CHILDREN", "XM-DAC-41122"),
    (r"\bGLOBAL FUND TO FIGHT", "XM-DAC-47045"),
    (r"\bGAVI\b|GLOBAL ALLIANCE FOR VACCINES", "XM-DAC-47122"),
    (r"\bUNDP\b|UNITED NATIONS DEVELOPMENT PROG", "XM-DAC-41114"),
    (r"\bUNHCR\b|HIGH COMMISSIONER FOR REFUGEES", "XM-DAC-41121"),
    (r"\bWORLD HEALTH ORG|\bWHO\b", "XM-DAC-928"),
    (r"INTERNATIONAL ORGANIZATION FOR MIGRATION|\bIOM\b", "XM-DAC-47066"),
    (r"FOOD AND AGRICULTURE ORG|\bFAO\b", "XM-DAC-41301"),
    (r"\bUNOPS\b|OFFICE FOR PROJECT SERVICES", "XM-DAC-41128"),
    (r"\bUNRWA\b|RELIEF AND WORKS AGENCY", "XM-DAC-41130"),
    (r"\bUNAIDS\b|PROGRAMME ON HIV", "XM-DAC-41110"),
    (r"INTERNATIONAL COMMITTEE OF THE RED CROSS|\bICRC\b", "XM-DAC-21016"),
    (r"\bCGIAR\b", "XM-DAC-47015"),
    (r"INTERNATIONAL LABOUR ORG|INTERNATIONAL LABOR ORG|\bILO\b", "XM-DAC-41302"),
    (r"\bUNESCO\b|EDUCATIONAL SCIENTIFIC AND CULTURAL", "XM-DAC-41304"),
    (r"\bUNOCHA\b|\bOCHA\b|COORDINATION OF HUMANITARIAN AFFAIRS", "XM-DAC-41127"),
    (r"INTERNATIONAL BANK FOR RECONSTRUCTION|WORLD BANK|\bIBRD\b|\bIDA\b", "XM-DAC-44000"),
    (r"\bUNFPA\b|UNITED NATIONS POPULATION FUND", "XM-DAC-41119"),
)
_PIO_PATTERNS = [(re.compile(pat, re.IGNORECASE), ref) for pat, ref in PIO_NAME_TO_IATI_REF]
_HOST_GOV_RE = re.compile(r"\b(MINISTRY OF|GOVERNMENT OF|REPUBLIC OF|DEPARTMENT OF HEALTH|NATIONAL TREASURY|PARLIAMENT OF)\b", re.IGNORECASE)
_FOREIGN_NGO_UNIV_RE = re.compile(
    r"\b(FOUNDATION|FUNDACION|FONDATION|TRUST|CHARITY|INSTITUTE|INSTITUT|UNIVERSITY|UNIVERSITE|"
    r"ASSOCIATION|ASOCIACION|SOCIETY|COUNCIL|RED CROSS|RED CRESCENT|ACTION CONTRE|SOLIDARITES|"
    r"CONCERN WORLDWIDE|DANISH REFUGEE|NORWEGIAN REFUGEE|OXFAM|GOAL|ACTED|HALO TRUST|CARE |SAVE THE CHILDREN)\b",
    re.IGNORECASE,
)
_FOREIGN_CORP_RE = re.compile(r"\b(LTD|LIMITED|PTY|GMBH|S A|S A R L|SARL|B V|BV|AG|PLC|NV|LLC|INC|CORP|CO LTD|PVT|SP Z O O)\b", re.IGNORECASE)
_TREATY_CAMPUS_ADDRS = (
    "CHEMIN DU POMMIER 40",
    "PLATZ DER VEREINTEN NATIONEN 1",
    "DAVID ATTENBOROUGH",
)
_VIRTUAL_OFFICE_HUBS = ("71 75 SHELTON STREET", "20 22 WENLOCK ROAD", "27 OLD GLOUCESTER STREET")
# Specialized UN/PIO bulk commodity & vaccine procurement arms operating on negotiated ~1.5%-4.5% handling
# schedules (distinguished from general 7%-13% administrative PSC pass-through layers in d11a).
_POOLED_PROCUREMENT_RECEIVER_SQL = (
    "(UPPER(COALESCE(receiver_org_name, '')) LIKE '%SUPPLY DIVISION%' "
    "OR UPPER(COALESCE(receiver_org_name, '')) LIKE '%REVOLVING FUND%' "
    "OR UPPER(COALESCE(receiver_org_name, '')) LIKE '%GLOBAL DRUG FACILITY%' "
    "OR UPPER(COALESCE(receiver_org_name, '')) LIKE '%PROCUREMENT SERVICES%')"
)


_FX_TO_USD_SQL = """
CASE UPPER(COALESCE(currency, 'USD'))
    WHEN 'USD' THEN 1.0
    WHEN 'EUR' THEN 1.10
    WHEN 'GBP' THEN 1.28
    WHEN 'CHF' THEN 1.12
    WHEN 'CAD' THEN 0.74
    WHEN 'AUD' THEN 0.67
    WHEN 'DKK' THEN 0.147
    WHEN 'NOK' THEN 0.095
    WHEN 'SEK' THEN 0.096
    WHEN 'JPY' THEN 0.0070
    WHEN 'XDR' THEN 1.34
    WHEN 'NZD' THEN 0.61
    WHEN 'CZK' THEN 0.043
    WHEN 'PLN' THEN 0.25
    WHEN 'ZAR' THEN 0.055
    WHEN 'KES' THEN 0.0077
    ELSE NULL
END
""".strip()


def _esc(p: Path) -> str:
    return str(p).replace("'", "''")


def match_pio_iati_ref(name: str | None) -> str | None:
    if not name:
        return None
    for rx, ref in _PIO_PATTERNS:
        if rx.search(name):
            return ref
    return None


def classify_foreign_subclass(name: str | None) -> str:
    s = (name or "").strip().upper()
    if match_pio_iati_ref(s) or "UNITED NATIONS" in s:
        return "A_MULTILATERAL_UN_PIO"
    if _HOST_GOV_RE.search(s):
        return "D_HOST_COUNTRY_GOVT_MINISTRY"
    if _FOREIGN_NGO_UNIV_RE.search(s):
        return "B_FOREIGN_BILATERAL_NGO_OR_UNIV"
    if _FOREIGN_CORP_RE.search(s):
        return "C_FOREIGN_FOR_PROFIT_FIRM"
    return "B_FOREIGN_BILATERAL_NGO_OR_UNIV"


def _empirical_upper_tail_p(values: np.ndarray) -> np.ndarray:
    """Upper-tail mid-rank empirical p-value: (rank_desc + 0.5) / (N + 1)."""
    n = len(values)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(n, dtype=float)
    # Handle ties conservatively with average rank
    uniq, inv, cnts = np.unique(values, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for idx_u, c in enumerate(cnts):
            if c > 1:
                mask = inv == idx_u
                ranks[mask] = float(np.mean(ranks[mask]))
    return (ranks + 0.5) / (n + 1.0)


@dataclass(frozen=True)
class D11Summary:
    validation: ValidationReport
    raw_lead_count: int
    emitted_lead_count: int
    leads_path: Path
    f7_entities_scored: int
    pio_iati_matched: int
    ocha_residual_parked_entities: int
    leads_by_arm: dict[str, int]
    f7_metrics_path: Path


def run_d11_pio_transparency(
    *,
    parquet_root: Path | None = None,
    out_dir: Path | None = None,
    permutations: int = 200,
    seed: int = 20260711,
) -> D11Summary:
    """Run d11_pio_and_foreign_aid_transparency across clean FOREIGN_OR_MULTILATERAL entities."""
    p_root = parquet_root or PARQUET_DIR
    leads_dir = out_dir or (p_root / "detector_leads")
    leads_dir.mkdir(parents=True, exist_ok=True)

    cw_p = p_root / "normalized" / "entity_crosswalk.parquet"
    as_p = p_root / "normalized" / "awards_standalone.parquet"
    ac_p = p_root / "normalized" / "awards_child_orders.parquet"
    sub_p = p_root / "normalized" / "unified_subawards.parquet"
    fa_p = p_root / "foreign_assistance.parquet"
    sam_p = p_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    cl_p = p_root / "sam_public_v2" / "sam_shared_address_clusters.parquet"

    iati_pub_txns = p_root / "iati" / "iati_transactions.parquet"
    iati_loc_txns = p_root / "iati_local" / "iati_transactions.parquet"
    ocha_p = p_root / "iati" / "ocha_fts_flows.parquet"

    iati_txn_files = [p for p in (iati_pub_txns, iati_loc_txns) if p.exists()]

    with memory_duckdb() as conn:
        # 1. Clean FOREIGN_OR_MULTILATERAL entity universe (>= $1M const-2026) with valid FPDS sole-source & FSRS
        sam_join = (
            f"LEFT JOIN read_parquet('{_esc(sam_p)}') sam ON UPPER(TRIM(a.recipient_uei)) = UPPER(TRIM(sam.uei))"
            if sam_p.exists()
            else ""
        )
        cl_join = (
            f"LEFT JOIN read_parquet('{_esc(cl_p)}') cl ON sam.phy_addr_norm = cl.phy_addr_norm"
            if (sam_p.exists() and cl_p.exists())
            else ""
        )
        sam_cols = (
            "ANY_VALUE(sam.legal_name) AS sam_name, ANY_VALUE(sam.phy_addr_norm) AS phy_addr_norm, "
            "MAX(COALESCE(cl.distinct_uei_count, 1)) AS addr_deg, "
            "ANY_VALUE(cl.cluster_address_type) AS addr_type,"
            if (sam_p.exists() and cl_p.exists())
            else "NULL AS sam_name, NULL AS phy_addr_norm, 1 AS addr_deg, NULL AS addr_type,"
        )

        fsrs_cte = (
            f"""
            fsrs_by_prime AS (
                SELECT UPPER(TRIM(a.recipient_uei)) AS uei, COUNT(*) AS fsrs_cnt,
                       SUM(CAST(u.subaward_amount_nominal AS DOUBLE)) AS fsrs_usd
                FROM read_parquet('{_esc(sub_p)}') u
                INNER JOIN (
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{_esc(as_p)}')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{_esc(ac_p)}')
                ) a ON u.prime_award_unique_key = a.generated_unique_award_id
                WHERE u.source_ledger = 'FSRS' AND a.recipient_uei IS NOT NULL
                GROUP BY 1
            ),
            """
            if sub_p.exists()
            else "fsrs_by_prime AS (SELECT CAST(NULL AS VARCHAR) AS uei, 0 AS fsrs_cnt, 0.0 AS fsrs_usd WHERE 1=0),"
        )

        ent_rows = conn.execute(
            f"""
            WITH all_awards AS (
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, award_kind,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_c26,
                       CASE WHEN COALESCE(max_fiscal_year, 2020) >= 2016 THEN CAST(net_obligated_const_2026 AS DOUBLE) ELSE 0.0 END AS post_2016_c26,
                       CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff_outlay,
                       UPPER(TRIM(COALESCE(extent_competed_code, ''))) AS ext_comp,
                       TRIM(COALESCE(naics_code, '')) AS naics_code
                FROM read_parquet('{_esc(as_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                UNION ALL
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, award_kind,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_c26,
                       CASE WHEN COALESCE(max_fiscal_year, 2020) >= 2016 THEN CAST(net_obligated_const_2026 AS DOUBLE) ELSE 0.0 END AS post_2016_c26,
                       CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff_outlay,
                       UPPER(TRIM(COALESCE(extent_competed_code, ''))) AS ext_comp,
                       TRIM(COALESCE(naics_code, '')) AS naics_code
                FROM read_parquet('{_esc(ac_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
            ),
            {fsrs_cte}
            cw_foreign AS (
                SELECT UPPER(TRIM(uei)) AS uei, canonical_name_norm,
                       json_extract_string(source_evidence_json, '$.country') AS country
                FROM read_parquet('{_esc(cw_p)}')
                WHERE entity_class = 'FOREIGN_OR_MULTILATERAL'
                  AND uei IS NOT NULL AND TRIM(uei) <> ''
                  AND UPPER(TRIM(uei)) NOT IN {REDACTED_UEIS}
            )
            SELECT
                c.uei,
                COALESCE(NULLIF(TRIM(ANY_VALUE(sam.legal_name)), ''), NULLIF(TRIM(MODE(a.recipient_name_norm)), ''), c.canonical_name_norm) AS display_name,
                c.country,
                {sam_cols}
                COUNT(DISTINCT a.generated_unique_award_id) AS award_cnt,
                ROUND(SUM(a.oblig_nom), 2) AS oblig_nom,
                ROUND(SUM(a.oblig_c26), 2) AS oblig_c26,
                ROUND(SUM(a.post_2016_c26), 2) AS post_2016_c26,
                ROUND(SUM(a.eff_outlay), 2) AS eff_outlay,
                ROUND(SUM(CASE WHEN a.award_kind = 'contracts' AND a.ext_comp IN {VALID_FPDS_COMPETED}
                               AND a.naics_code NOT IN {COMMERCIAL_DATA_NAICS} THEN GREATEST(a.oblig_nom, 0) ELSE 0 END), 2) AS valid_contr_usd,
                ROUND(SUM(CASE WHEN a.award_kind = 'contracts' AND a.ext_comp IN {SOLE_SOURCE_FPDS}
                               AND a.naics_code NOT IN {COMMERCIAL_DATA_NAICS} THEN GREATEST(a.oblig_nom, 0) ELSE 0 END), 2) AS sole_src_usd,
                COALESCE(MAX(f.fsrs_cnt), 0) AS fsrs_cnt,
                ROUND(COALESCE(MAX(f.fsrs_usd), 0.0), 2) AS fsrs_usd
            FROM cw_foreign c
            INNER JOIN all_awards a ON c.uei = UPPER(TRIM(a.recipient_uei))
            {sam_join}
            {cl_join}
            LEFT JOIN fsrs_by_prime f ON c.uei = f.uei
            GROUP BY c.uei, c.canonical_name_norm, c.country
            HAVING SUM(a.oblig_c26) >= 1000000.0
            ORDER BY oblig_c26 DESC
            """
            if sam_p.exists() and cl_p.exists()
            else f"""
            WITH all_awards AS (
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, award_kind,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_c26,
                       CASE WHEN COALESCE(max_fiscal_year, 2020) >= 2016 THEN CAST(net_obligated_const_2026 AS DOUBLE) ELSE 0.0 END AS post_2016_c26,
                       CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff_outlay,
                       UPPER(TRIM(COALESCE(extent_competed_code, ''))) AS ext_comp,
                       TRIM(COALESCE(naics_code, '')) AS naics_code
                FROM read_parquet('{_esc(as_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                UNION ALL
                SELECT generated_unique_award_id, recipient_uei, recipient_name_norm, award_kind,
                       CAST(net_obligated AS DOUBLE) AS oblig_nom,
                       CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_c26,
                       CASE WHEN COALESCE(max_fiscal_year, 2020) >= 2016 THEN CAST(net_obligated_const_2026 AS DOUBLE) ELSE 0.0 END AS post_2016_c26,
                       CAST(COALESCE(effective_outlay_usd, 0.0) AS DOUBLE) AS eff_outlay,
                       UPPER(TRIM(COALESCE(extent_competed_code, ''))) AS ext_comp,
                       TRIM(COALESCE(naics_code, '')) AS naics_code
                FROM read_parquet('{_esc(ac_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
            ),
            {fsrs_cte}
            cw_foreign AS (
                SELECT UPPER(TRIM(uei)) AS uei, canonical_name_norm,
                       json_extract_string(source_evidence_json, '$.country') AS country
                FROM read_parquet('{_esc(cw_p)}')
                WHERE entity_class = 'FOREIGN_OR_MULTILATERAL'
                  AND uei IS NOT NULL AND TRIM(uei) <> ''
                  AND UPPER(TRIM(uei)) NOT IN {REDACTED_UEIS}
            )
            SELECT
                c.uei,
                COALESCE(NULLIF(TRIM(MODE(a.recipient_name_norm)), ''), c.canonical_name_norm) AS display_name,
                c.country,
                NULL AS sam_name, NULL AS phy_addr_norm, 1 AS addr_deg, NULL AS addr_type,
                COUNT(DISTINCT a.generated_unique_award_id) AS award_cnt,
                ROUND(SUM(a.oblig_nom), 2) AS oblig_nom,
                ROUND(SUM(a.oblig_c26), 2) AS oblig_c26,
                ROUND(SUM(a.post_2016_c26), 2) AS post_2016_c26,
                ROUND(SUM(a.eff_outlay), 2) AS eff_outlay,
                ROUND(SUM(CASE WHEN a.award_kind = 'contracts' AND a.ext_comp IN {VALID_FPDS_COMPETED}
                               AND a.naics_code NOT IN {COMMERCIAL_DATA_NAICS} THEN GREATEST(a.oblig_nom, 0) ELSE 0 END), 2) AS valid_contr_usd,
                ROUND(SUM(CASE WHEN a.award_kind = 'contracts' AND a.ext_comp IN {SOLE_SOURCE_FPDS}
                               AND a.naics_code NOT IN {COMMERCIAL_DATA_NAICS} THEN GREATEST(a.oblig_nom, 0) ELSE 0 END), 2) AS sole_src_usd,
                COALESCE(MAX(f.fsrs_cnt), 0) AS fsrs_cnt,
                ROUND(COALESCE(MAX(f.fsrs_usd), 0.0), 2) AS fsrs_usd
            FROM cw_foreign c
            INNER JOIN all_awards a ON c.uei = UPPER(TRIM(a.recipient_uei))
            LEFT JOIN fsrs_by_prime f ON c.uei = f.uei
            GROUP BY c.uei, c.canonical_name_norm, c.country
            HAVING SUM(a.oblig_c26) >= 1000000.0
            ORDER BY oblig_c26 DESC
            """
        ).fetchall()

        # 2. ForeignAssistance.gov multilateral disbursement floor (captures IOM/UNDP/CGIAR invisible in USAspending!)
        fa_by_iati_ref: dict[str, float] = {}
        if fa_p.exists():
            fa_rows = conn.execute(
                f"""
                SELECT implementing_partner_name, SUM(CAST(constant_dollar_amount AS DOUBLE)) AS disb_c26
                FROM read_parquet('{_esc(fa_p)}')
                WHERE lower(COALESCE(transaction_type_name, '')) LIKE '%disburse%'
                  AND implementing_partner_name IS NOT NULL
                  AND fiscal_year BETWEEN 2001 AND 2025
                GROUP BY 1
                """
            ).fetchall()
            for pname, amt in fa_rows:
                ref = match_pio_iati_ref(str(pname))
                if ref and amt and float(amt) > 0:
                    fa_by_iati_ref[ref] = fa_by_iati_ref.get(ref, 0.0) + float(amt)

        # 3. IATI metrics with strict dual-side `provider_activity_id` deduplication
        iati_stats_by_ref: dict[str, dict[str, float]] = {}
        reciprocal_loop_by_ref: dict[str, float] = {}
        if iati_txn_files:
            union_sql = " UNION ALL ".join(f"SELECT * FROM read_parquet('{_esc(p)}')" for p in iati_txn_files)
            pio_tuple = tuple(sorted(KNOWN_PIO_CANON_REFS))
            # Dual-side deduplicated US->PIO incoming flows (prevents double-counting US-GOV type=3 + PIO type=1/11)
            us_in_rows = conn.execute(
                f"""
                WITH raw_tx AS ({union_sql}),
                us_edges AS (
                    SELECT
                        COALESCE(provider_org_canon_ref, reporting_org_canon_ref) AS prov_ref,
                        CASE
                            WHEN txn_type_code = '3' AND reporting_org_canon_ref IN ('US-GOV-1', 'US-GOV-11', 'US-GOV-18')
                                THEN receiver_org_canon_ref
                            WHEN txn_type_code IN ('1', '11') AND provider_org_canon_ref IN ('US-GOV-1', 'US-GOV-11', 'US-GOV-18')
                                THEN reporting_org_canon_ref
                            ELSE NULL
                        END AS target_ref,
                        COALESCE(NULLIF(TRIM(provider_activity_id), ''), iati_identifier) AS dedup_act_key,
                        COALESCE(txn_year, 0) AS yr,
                        txn_type_code,
                        ABS(value_amount) * ({_FX_TO_USD_SQL}) AS amt
                    FROM raw_tx
                    WHERE ({_FX_TO_USD_SQL}) IS NOT NULL
                      AND COALESCE(txn_year, 2020) BETWEEN 2010 AND 2025
                ),
                deduped AS (
                    SELECT prov_ref, target_ref, dedup_act_key, yr,
                           MAX(amt) AS dedup_amt
                    FROM us_edges
                    WHERE target_ref IS NOT NULL
                    GROUP BY 1, 2, 3, 4
                )
                SELECT target_ref, ROUND(SUM(dedup_amt), 2) AS iati_us_inflow_usd, COUNT(*) AS dedup_edges
                FROM deduped
                GROUP BY 1
                """
            ).fetchall()
            for tref, us_in, cnt in us_in_rows:
                iati_stats_by_ref.setdefault(str(tref), {}).update(
                    {"iati_us_inflow_usd": float(us_in or 0.0), "iati_us_edges": float(cnt or 0)}
                )

            # Outgoing disbursements (type 3) vs direct expenditures (type 4) + PIO-to-PIO onion hops + unattributed receivers
            out_rows = conn.execute(
                f"""
                WITH raw_tx AS ({union_sql})
                SELECT
                    reporting_org_canon_ref AS org_ref,
                    ROUND(SUM(CASE WHEN txn_type_code IN ('3', '4') THEN GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL}) ELSE 0 END), 2) AS tot_out_usd,
                    ROUND(SUM(CASE WHEN txn_type_code = '3' AND receiver_org_canon_ref IN {pio_tuple}
                                    AND receiver_org_canon_ref <> reporting_org_canon_ref
                                   THEN GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL}) ELSE 0 END), 2) AS pio_to_pio_usd,
                    ROUND(SUM(CASE WHEN txn_type_code = '3' AND receiver_org_canon_ref IN {pio_tuple}
                                    AND receiver_org_canon_ref <> reporting_org_canon_ref
                                    AND {_POOLED_PROCUREMENT_RECEIVER_SQL}
                                   THEN GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL}) ELSE 0 END), 2) AS pooled_proc_usd,
                    ROUND(SUM(CASE WHEN txn_type_code = '3' AND (receiver_org_canon_ref IS NULL OR TRIM(receiver_org_canon_ref) = '')
                                    AND (receiver_org_name IS NULL OR TRIM(receiver_org_name) = '')
                                   THEN GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL}) ELSE 0 END), 2) AS unattrib_out_usd,
                    ROUND(SUM(CASE WHEN txn_type_code = '4' THEN GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL}) ELSE 0 END), 2) AS direct_exp_usd,
                    COUNT(*) AS txn_cnt
                FROM raw_tx
                WHERE reporting_org_canon_ref IS NOT NULL
                  AND ({_FX_TO_USD_SQL}) IS NOT NULL
                  AND COALESCE(txn_year, 2020) BETWEEN 2010 AND 2025
                GROUP BY 1
                """
            ).fetchall()
            for oref, tot_out, p2p, pooled_proc, unattrib, dexp, tcnt in out_rows:
                iati_stats_by_ref.setdefault(str(oref), {}).update(
                    {
                        "iati_tot_out_usd": float(tot_out or 0.0),
                        "iati_pio_to_pio_usd": float(p2p or 0.0),
                        "iati_pooled_proc_usd": float(pooled_proc or 0.0),
                        "iati_unattrib_out_usd": float(unattrib or 0.0),
                        "iati_direct_exp_usd": float(dexp or 0.0),
                        "iati_txn_cnt": float(tcnt or 0),
                    }
                )

            # Reciprocal PIO-to-PIO loops (A -> B and B -> A within 3 years -> stacked PSC risk!)
            loop_rows = conn.execute(
                f"""
                WITH raw_tx AS ({union_sql}),
                pio_edges AS (
                    SELECT reporting_org_canon_ref AS src, receiver_org_canon_ref AS dst,
                           txn_year, SUM(GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL})) AS amt
                    FROM raw_tx
                    WHERE txn_type_code = '3'
                      AND reporting_org_canon_ref IN {pio_tuple}
                      AND receiver_org_canon_ref IN {pio_tuple}
                      AND reporting_org_canon_ref <> receiver_org_canon_ref
                      AND ({_FX_TO_USD_SQL}) IS NOT NULL
                      AND txn_year BETWEEN 2015 AND 2025
                    GROUP BY 1, 2, 3
                    HAVING SUM(GREATEST(value_amount, 0) * ({_FX_TO_USD_SQL})) >= 1000000.0
                )
                SELECT e1.src, ROUND(SUM(LEAST(e1.amt, e2.amt)), 2) AS reciprocal_usd
                FROM pio_edges e1
                INNER JOIN pio_edges e2
                  ON e1.src = e2.dst AND e1.dst = e2.src
                 AND ABS(e1.txn_year - e2.txn_year) <= 3
                GROUP BY 1
                """
            ).fetchall()
            for src, rusd in loop_rows:
                reciprocal_loop_by_ref[str(src)] = float(rusd or 0.0)

        # 4. UN-OCHA FTS residual parked cash (strictly net of childFlowIds!)
        ocha_parked_by_ref: dict[str, dict[str, float]] = {}
        if ocha_p.exists():
            ocha_rows = conn.execute(
                f"""
                SELECT dest_org_names, SUM(amount_usd) AS fts_in,
                       SUM(full_parked_amount_usd) AS gross_parked,
                       SUM(residual_parked_usd) AS net_residual_parked
                FROM read_parquet('{_esc(ocha_p)}')
                WHERE dest_org_names IS NOT NULL AND year BETWEEN 2018 AND 2025
                GROUP BY 1
                """
            ).fetchall()
            for dname, fts_in, gprk, nprk in ocha_rows:
                ref = match_pio_iati_ref(str(dname))
                if ref:
                    st = ocha_parked_by_ref.setdefault(ref, {"fts_in": 0.0, "gross_parked": 0.0, "residual_parked": 0.0})
                    st["fts_in"] += float(fts_in or 0.0)
                    st["gross_parked"] += float(gprk or 0.0)
                    st["residual_parked"] += float(nprk or 0.0)

    # Assemble per-entity feature vectors
    records: list[dict[str, Any]] = []
    pio_iati_matched = 0
    ocha_residual_entities = 0
    for row in ent_rows:
        (
            uei,
            dname,
            country,
            _sam_nm,
            phy_addr,
            addr_deg,
            addr_type,
            awd_cnt,
            oblig_nom,
            oblig_c26,
            post_2016_c26,
            eff_outlay,
            valid_contr,
            sole_src,
            fsrs_cnt,
            fsrs_usd,
        ) = row
        subclass = classify_foreign_subclass(dname)
        iati_ref = match_pio_iati_ref(dname)
        fa_disb = fa_by_iati_ref.get(iati_ref, 0.0) if iati_ref else 0.0
        us_inflow_floor = max(float(eff_outlay or 0.0), float(oblig_c26 or 0.0), fa_disb)
        post_2016_floor = max(float(post_2016_c26 or 0.0), fa_disb if iati_ref else 0.0)
        ist = iati_stats_by_ref.get(iati_ref, {}) if iati_ref else {}
        if ist.get("iati_txn_cnt", 0.0) > 0:
            pio_iati_matched += 1
        ocha_st = ocha_parked_by_ref.get(iati_ref, {}) if iati_ref else {}
        residual_parked = float(ocha_st.get("residual_parked", 0.0))
        if residual_parked >= 1_000_000.0:
            ocha_residual_entities += 1

        tot_out = float(ist.get("iati_tot_out_usd", 0.0))
        p2p_usd = float(ist.get("iati_pio_to_pio_usd", 0.0))
        pooled_proc_usd = float(ist.get("iati_pooled_proc_usd", 0.0))
        net_p2p_usd = max(0.0, p2p_usd - pooled_proc_usd)
        unattrib_usd = float(ist.get("iati_unattrib_out_usd", 0.0))
        iati_us_in = float(ist.get("iati_us_inflow_usd", 0.0))
        recip_usd = float(reciprocal_loop_by_ref.get(iati_ref, 0.0)) if iati_ref else 0.0

        raw_onion_share = (p2p_usd / tot_out) if tot_out > 0 else 0.0
        pooled_proc_share = (pooled_proc_usd / tot_out) if tot_out > 0 else 0.0
        onion_share = (net_p2p_usd / tot_out) if tot_out > 0 else 0.0
        unattrib_share = (unattrib_usd / tot_out) if tot_out > 0 else 0.0
        fts_in = float(ocha_st.get("fts_in", 0.0))
        parked_ratio = (residual_parked / max(fts_in + residual_parked, 1.0)) if residual_parked > 0 else 0.0

        # d11b: U.S. Disbursements vs IATI reporting gap (v1.8 era gate: require >= $5M in POST-2016
        # obligations before penalizing a 0-IATI non-reporter so pre-IATI 2007 construction JVs like
        # SSANGYONG HUTAMA do not take anachronistic IATI penalties!)
        has_iati = bool(ist.get("iati_txn_cnt", 0.0) > 0 or iati_us_in > 0)
        f7_observable = bool(post_2016_floor >= 5_000_000.0 or has_iati)
        non_reporter_flag = bool(f7_observable and (not has_iati) and int(fsrs_cnt or 0) == 0)
        if has_iati and us_inflow_floor > 0:
            reporting_gap_ratio = max(0.0, (us_inflow_floor - iati_us_in) / us_inflow_floor)
        elif non_reporter_flag:
            reporting_gap_ratio = 1.0
        else:
            reporting_gap_ratio = 0.0

        # d11c: Valid FPDS sole-source excess + non-campus foreign physical co-location
        sole_src_share = (float(sole_src) / float(valid_contr)) if float(valid_contr or 0.0) >= 500_000.0 else 0.0
        addr_up = str(phy_addr or "").upper()
        is_treaty_campus = any(tok in addr_up for tok in _TREATY_CAMPUS_ADDRS)
        is_virtual_hub = any(tok in addr_up for tok in _VIRTUAL_OFFICE_HUBS)
        coloc_signal = (
            1.0
            if (addr_type == "PHYSICAL_HQ_CLUSTER" and 2 <= int(addr_deg or 1) <= 10 and not is_treaty_campus and not is_virtual_hub)
            else 0.0
        )

        # Composite per-entity raw transparency/anomaly scores for subclass-stratified empirical ranking
        d11a_score = onion_share * 0.5 + parked_ratio * 0.35 + (0.25 if recip_usd >= 5_000_000.0 else 0.0) + unattrib_share * 0.2
        d11b_score = reporting_gap_ratio * math.log10(1.0 + us_inflow_floor / 1e6)
        d11c_score = (sole_src_share * math.log10(1.0 + float(valid_contr or 0.0) / 1e6)) + (2.5 * coloc_signal)
        log_dec = min(9, max(0, int(math.floor(math.log10(max(float(oblig_c26), 1.0)) - 5.0))))

        records.append(
            {
                "uei": str(uei),
                "display_name": str(dname or uei),
                "country": str(country or ""),
                "entity_subclass": subclass,
                "log_oblig_decile": log_dec,
                "iati_org_ref": iati_ref,
                "oblig_nom": float(oblig_nom or 0.0),
                "oblig_c26": float(oblig_c26 or 0.0),
                "eff_outlay": float(eff_outlay or 0.0),
                "fa_disb_c26": round(fa_disb, 2),
                "us_inflow_floor": round(us_inflow_floor, 2),
                "iati_us_inflow_usd": round(iati_us_in, 2),
                "iati_tot_out_usd": round(tot_out, 2),
                "iati_pio_to_pio_usd": round(p2p_usd, 2),
                "iati_pooled_proc_usd": round(pooled_proc_usd, 2),
                "reciprocal_pio_loop_usd": round(recip_usd, 2),
                "ocha_residual_parked_usd": round(residual_parked, 2),
                "raw_onion_share": round(raw_onion_share, 4),
                "pooled_proc_share": round(pooled_proc_share, 4),
                "onion_share": round(onion_share, 4),
                "unattrib_share": round(unattrib_share, 4),
                "parked_ratio": round(parked_ratio, 4),
                "f7_observable": f7_observable,
                "has_iati": has_iati,
                "non_reporter_flag": non_reporter_flag,
                "reporting_gap_ratio": round(reporting_gap_ratio, 4),
                "valid_contr_usd": float(valid_contr or 0.0),
                "sole_src_usd": float(sole_src or 0.0),
                "sole_src_share": round(sole_src_share, 4),
                "fsrs_cnt": int(fsrs_cnt or 0),
                "fsrs_usd": float(fsrs_usd or 0.0),
                "phy_addr_norm": phy_addr,
                "addr_deg": int(addr_deg or 1),
                "coloc_signal": coloc_signal,
                "is_treaty_campus": is_treaty_campus,
                "d11a_score": d11a_score,
                "d11b_score": d11b_score,
                "d11c_score": d11c_score,
            }
        )

    # Compute subclass-stratified empirical p-values for F7 (d11a + d11b) and d11c
    by_sub: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        by_sub.setdefault(rec["entity_subclass"], []).append(idx)

    f7_pvals = np.ones(len(records), dtype=float)
    d11a_pvals = np.ones(len(records), dtype=float)
    d11b_pvals = np.ones(len(records), dtype=float)
    d11c_pvals = np.ones(len(records), dtype=float)

    for _sub, idxs in by_sub.items():
        if not idxs:
            continue
        pa_arr = _empirical_upper_tail_p(np.array([records[i]["d11a_score"] for i in idxs], dtype=float))
        pb_arr = _empirical_upper_tail_p(np.array([records[i]["d11b_score"] for i in idxs], dtype=float))
        pc_arr = _empirical_upper_tail_p(np.array([records[i]["d11c_score"] for i in idxs], dtype=float))
        for pos, i in enumerate(idxs):
            d11a_pvals[i] = float(pa_arr[pos])
            d11b_pvals[i] = float(pb_arr[pos])
            d11c_pvals[i] = float(pc_arr[pos])
            # Family F7 combines d11a (onion/parked) & d11b (reporting gap / non-reporter) via min-tail / CCT
            if records[i]["f7_observable"]:
                p_a = min(max(float(pa_arr[pos]), 1e-12), 0.90)
                p_b = min(max(float(pb_arr[pos]), 1e-12), 0.90)
                t_c = 0.5 * (math.tan((0.5 - p_a) * math.pi) + math.tan((0.5 - p_b) * math.pi))
                f7_pvals[i] = float(min(max(0.5 - math.atan(t_c) / math.pi, 1e-12), 1.0))

    # Emit per-UEI Family F7 metrics table for wide_net_ranker.py
    f7_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        f7_rows.append(
            {
                "uei": rec["uei"],
                "entity_subclass": rec["entity_subclass"],
                "iati_org_ref": rec["iati_org_ref"],
                "f7_observable": bool(rec["f7_observable"]),
                "has_iati": bool(rec["has_iati"]),
                "non_reporter_flag": bool(rec["non_reporter_flag"]),
                "f7_p_value": round(float(f7_pvals[i]), 8),
                "d11a_p_value": round(float(d11a_pvals[i]), 8),
                "d11b_p_value": round(float(d11b_pvals[i]), 8),
                "d11c_p_value": round(float(d11c_pvals[i]), 8),
                "raw_onion_share": rec["raw_onion_share"],
                "pooled_proc_share": rec["pooled_proc_share"],
                "onion_share": rec["onion_share"],
                "ocha_residual_parked_usd": rec["ocha_residual_parked_usd"],
                "reporting_gap_ratio": rec["reporting_gap_ratio"],
                "sole_src_share": rec["sole_src_share"],
                "coloc_signal": float(rec["coloc_signal"]),
            }
        )
    f7_path = leads_dir / "d11_f7_entity_metrics.parquet"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(f7_rows)
        if f7_rows
        else pa.table(
            {
                "uei": pa.array([], pa.string()),
                "entity_subclass": pa.array([], pa.string()),
                "iati_org_ref": pa.array([], pa.string()),
                "f7_observable": pa.array([], pa.bool_()),
                "has_iati": pa.array([], pa.bool_()),
                "non_reporter_flag": pa.array([], pa.bool_()),
                "f7_p_value": pa.array([], pa.float64()),
                "d11a_p_value": pa.array([], pa.float64()),
                "d11b_p_value": pa.array([], pa.float64()),
                "d11c_p_value": pa.array([], pa.float64()),
                "raw_onion_share": pa.array([], pa.float64()),
                "pooled_proc_share": pa.array([], pa.float64()),
                "onion_share": pa.array([], pa.float64()),
                "ocha_residual_parked_usd": pa.array([], pa.float64()),
                "reporting_gap_ratio": pa.array([], pa.float64()),
                "sole_src_share": pa.array([], pa.float64()),
                "coloc_signal": pa.array([], pa.float64()),
            }
        ),
        dest_path=f7_path,
        order_by="f7_p_value, uei",
    )

    # Emit concrete candidate leads across d11a / d11b / d11c
    raw_leads: list[dict[str, Any]] = []
    arm_counts = {"d11a_pio_onion_layering": 0, "d11b_usaspending_vs_iati_reporting_gap": 0, "d11c_foreign_sole_source_and_co_location_anomaly": 0}
    now_iso = datetime.now(UTC).isoformat()

    for i, rec in enumerate(records):
        # d11a: PIO onion layering (>= 15% PIO-to-PIO pass-through OR >= $5M reciprocal loop OR >= $10M residual net OCHA parked)
        if rec["entity_subclass"] == "A_MULTILATERAL_UN_PIO" and (
            rec["onion_share"] >= 0.15
            or rec["reciprocal_pio_loop_usd"] >= 5_000_000.0
            or rec["ocha_residual_parked_usd"] >= 10_000_000.0
        ):
            arm = "d11a_pio_onion_layering"
            arm_counts[arm] += 1
            raw_leads.append(
                {
                    "detector_id": "d11_pio_and_foreign_aid_transparency",
                    "canonical_entity_id": None,
                    "ein": None,
                    "uei": rec["uei"],
                    "award_identifier": f"D11A:{rec['uei']}",
                    "fiscal_year": 2025,
                    "constant_dollars": round(rec["us_inflow_floor"], 2),
                    "score": round(-math.log2(max(float(d11a_pvals[i]), 1e-12)), 4),
                    "status_flag": "PIO_ONION_OR_RESIDUAL_PARKED",
                    "evidence_json": json.dumps({"arm": arm, "entity_name": rec["display_name"], "p_value": round(float(d11a_pvals[i]), 6), "generated_at": now_iso, **{k: rec[k] for k in ("entity_subclass", "iati_org_ref", "onion_share", "iati_pio_to_pio_usd", "reciprocal_pio_loop_usd", "ocha_residual_parked_usd", "unattrib_share")}}),
                }
            )
        # d11b: U.S. >= $25M foreign/PIO non-reporter with zero IATI & zero FSRS, OR >= 50% IATI inflow reporting gap on >= $50M PIO
        if (rec["non_reporter_flag"] and rec["us_inflow_floor"] >= 25_000_000.0) or (
            rec["has_iati"] and rec["us_inflow_floor"] >= 50_000_000.0 and rec["reporting_gap_ratio"] >= 0.50
        ):
            arm = "d11b_usaspending_vs_iati_reporting_gap"
            arm_counts[arm] += 1
            raw_leads.append(
                {
                    "detector_id": "d11_pio_and_foreign_aid_transparency",
                    "canonical_entity_id": None,
                    "ein": None,
                    "uei": rec["uei"],
                    "award_identifier": f"D11B:{rec['uei']}",
                    "fiscal_year": 2025,
                    "constant_dollars": round(rec["us_inflow_floor"], 2),
                    "score": round(-math.log2(max(float(d11b_pvals[i]), 1e-12)), 4),
                    "status_flag": "IATI_NON_REPORTER_ZERO_FSRS" if rec["non_reporter_flag"] else "US_VS_IATI_INFLOW_GAP",
                    "evidence_json": json.dumps({"arm": arm, "entity_name": rec["display_name"], "p_value": round(float(d11b_pvals[i]), 6), "generated_at": now_iso, **{k: rec[k] for k in ("entity_subclass", "iati_org_ref", "us_inflow_floor", "fa_disb_c26", "iati_us_inflow_usd", "reporting_gap_ratio", "non_reporter_flag", "fsrs_cnt")}}),
                }
            )
        # d11c: Foreign physical co-location (non-campus, non-virtual-office) + >= $5M, OR >= 85% valid sole-source on >= $10M contracts
        if (rec["coloc_signal"] > 0 and rec["oblig_c26"] >= 5_000_000.0) or (
            rec["valid_contr_usd"] >= 10_000_000.0 and rec["sole_src_share"] >= 0.85
        ):
            arm = "d11c_foreign_sole_source_and_co_location_anomaly"
            arm_counts[arm] += 1
            raw_leads.append(
                {
                    "detector_id": "d11_pio_and_foreign_aid_transparency",
                    "canonical_entity_id": None,
                    "ein": None,
                    "uei": rec["uei"],
                    "award_identifier": f"D11C:{rec['uei']}",
                    "fiscal_year": 2025,
                    "constant_dollars": round(rec["oblig_c26"], 2),
                    "score": round(-math.log2(max(float(d11c_pvals[i]), 1e-12)), 4),
                    "status_flag": "FOREIGN_CO_LOCATED_HQ" if rec["coloc_signal"] > 0 else "FOREIGN_SOLE_SOURCE_CONCENTRATION",
                    "evidence_json": json.dumps({"arm": arm, "entity_name": rec["display_name"], "p_value": round(float(d11c_pvals[i]), 6), "generated_at": now_iso, **{k: rec[k] for k in ("entity_subclass", "country", "phy_addr_norm", "addr_deg", "valid_contr_usd", "sole_src_usd", "sole_src_share", "fsrs_cnt")}}),
                }
            )

    # 200x subclass-stratified permutation null gate (evaluating joint multi-signal concentration:
    # high sole-source/co-location OR onion/parked co-occurring with high non-reporter/inflow floor)
    rng = np.random.default_rng(seed)
    n_rec = len(records)
    obs_hits = 0
    perm_hits = np.zeros(permutations, dtype=float)
    if n_rec > 0:
        high_exposure = np.array([1 if r["us_inflow_floor"] >= 10_000_000.0 else 0 for r in records], dtype=int)
        risk_flag = np.array(
            [
                1
                if (
                    r["coloc_signal"] > 0
                    or r["sole_src_share"] >= 0.85
                    or r["onion_share"] >= 0.15
                    or r["ocha_residual_parked_usd"] >= 10_000_000.0
                )
                else 0
                for r in records
            ],
            dtype=int,
        )
        obs_hits = int(np.sum(high_exposure & risk_flag))
        strata: dict[str, np.ndarray] = {}
        for sub, idxs in by_sub.items():
            strata[sub] = np.array(idxs, dtype=int)
        for p_idx in range(permutations):
            shuffled = risk_flag.copy()
            for idxs in strata.values():
                if len(idxs) > 1:
                    shuffled[idxs] = rng.permutation(risk_flag[idxs])
            perm_hits[p_idx] = float(np.sum(high_exposure & shuffled))

    null_mean = float(np.mean(perm_hits)) if permutations > 0 else 0.0
    enrichment = (obs_hits / null_mean) if null_mean > 0 else (float(obs_hits) if obs_hits > 0 else 1.0)
    emp_fdr = (null_mean / obs_hits) if obs_hits > 0 else 1.0
    perm_p = float((1 + np.sum(perm_hits >= obs_hits)) / (permutations + 1)) if permutations > 0 else 1.0
    passed = bool(obs_hits >= 5 and enrichment >= 1.5 and perm_p <= 0.05)

    leads_path = leads_dir / "d11_pio_transparency_leads.parquet"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(raw_leads if passed else [], schema=DETECTOR_LEAD_SCHEMA),
        dest_path=leads_path,
        order_by="score DESC, constant_dollars DESC",
    )

    null_p95 = float(np.percentile(perm_hits, 95)) if permutations > 0 else 0.0
    val_rep = ValidationReport(
        detector_id="d11_pio_and_foreign_aid_transparency",
        gate_type="PERMUTATION_NULL",
        passed=passed,
        live_hit_count=obs_hits,
        null_p95_hit_count=round(null_p95, 3),
        enrichment_ratio=round(enrichment, 3),
        empirical_fdr=min(1.0, round(emp_fdr, 4)),
        p_value=round(perm_p, 5),
        details={
            "entities_evaluated": n_rec,
            "pio_iati_matched": pio_iati_matched,
            "ocha_residual_parked_entities": ocha_residual_entities,
            "null_mean_hits": round(null_mean, 3),
            "leads_by_arm": arm_counts,
        },
    )
    return D11Summary(
        validation=val_rep,
        raw_lead_count=len(raw_leads),
        emitted_lead_count=len(raw_leads) if passed else 0,
        leads_path=leads_path,
        f7_entities_scored=len(f7_rows),
        pio_iati_matched=pio_iati_matched,
        ocha_residual_parked_entities=ocha_residual_entities,
        leads_by_arm=arm_counts,
        f7_metrics_path=f7_path,
    )
