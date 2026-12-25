"""Zero-Token Scrutiny-Discounted Orthogonal Surprise & Typed Closed-Triangle Ranker (`v1.7`).

Replaces raw-dollar whale chasing and open multi-hop BFS across all ~99.8k crosswalk entities
(+104 rescued quarantined active UEIs totaling $65.67B) with two deterministic SQL/Python tables:

1. `entity_surprise_rankings.parquet`:
   - Scores every active non-redacted entity (`oblig_2026 >= $1M`) across 6 active orthogonal
     custodian ledger families (F1..F6, with F7 IATI hook ready):
       F1: TAX_990_EXPENSE   (IRS 990 Part IX M&G/11g residual + d01 + d05)
       F2: AUDIT_FAC_SEFA    (GSA FAC missing Single Audit d04 + findings intensity)
       F3: FED_AWARD_PROC    (USAspending sole-source excess — SBA 8(a)/ANC & junk FPDS neutralized — + d03 + outlay gap)
       F4: DOGE_TERM_VAR     (DOGE termination variance d02 bridged via bridge_doge_to_usaspending)
       F5: CORP_ERISA_SEC    (DOL 5500 ESOP cliff d09c + SEC Form 4 / d09)
       F6: TOPO_CONTROL      (Closed Flow-Control Triangles M1/M2/M3 + d10a/b + d04 LOE)
   - Collapses correlated intra-family signals via Cauchy Combination Test (CCT), caps each
     family at `B_max = 6.0` bits, combines across each entity's `m_i` observable families via
     Effective-DOF Fisher survival `p_comb = 1 - F_{chi2(2*m_i)}(X_i)` so sparse foreign/PIO
     archetypes remain mathematically comparable to 5-ledger US 501(c)(3)s, applies archetype-specific
     `ScrutinyIndex(i)`, and runs per-archetype Benjamini-Hochberg FDR (`q_{i,c}`).

2. `closed_flow_triangles.parquet`:
   - Discards open person chains completely. Requires every candidate subgraph (`L <= 3`) to
     close a monetary flow edge (`Part VII-B`, `FSRS`, or `Schedule I`) with a governance/address
     bridge (`Part VII-A`, `SAM HQ`, `State SoS Officer`) under typed hub kill-switches
     (`d_addr <= 10`, `d_person <= 10`, `d_vendor <= 10` + `'NONE'`/`KPMG`/`ARAMARK` sentinel filter,
     `d_sos_officer <= 8`), exact typed multipartite Chung-Lu surprise bits `I_typed`, multi-ledger
     bidirectional exclusivity `Excl(u, w)`, and a 3-state temporal gate (with corrupted FSRS
     `fiscal_year` clamped to `action_date`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from scipy.stats import chi2

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet

PLACEHOLDER_DUNS = ("000000001", "000000002", "000010001")
REDACTED_UEIS = ("LN9PU5M2YZN5", "KA5HQCLKUVW1", "NN2NGPDNCK23", "ZZPRNXXMD6W7", "ZZNUPTS7W5J3", "ZLHSJ6VUN627")
VALID_FPDS_COMPETED = ("A", "B", "C", "D", "E", "F", "G", "CDO", "NDO")
SOLE_SOURCE_FPDS = ("B", "C", "G", "NDO")
# Commercial data/software/information NAICS where FAR 6.302-1 sole-source renewals are standard
COMMERCIAL_DATA_NAICS = ("511210", "513210", "516210", "518210", "519130", "519290")
SENTINEL_VENDORS = ("NONE", "N A", "NA", "VARIOUS", "SEE STATEMENT", "UNKNOWN", "NOT APPLICABLE")
OIG_GAO_PIOS = (
    "WORLD FOOD",
    "UNITED NATIONS",
    "UNICEF",
    "UNHCR",
    "GLOBAL FUND",
    "GAVI",
    "WORLD HEALTH",
    "INTERNATIONAL BANK FOR RECONSTRUCTION",
    "INTERNATIONAL ORGANIZATION FOR MIGRATION",
    "FOOD AND AGRICULTURE",
    "UNRWA",
    "ICRC",
)


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def cauchy_combine_pvalues(pvals: list[float], *, upper_winsor: float = 0.90) -> float:
    """Cauchy Combination Test (Liu & Xie 2020) with upper-tail winsorization (p <= 0.90).

    Winsorizing at `upper_winsor = 0.90` prevents an ultra-quiet sub-metric (`p = 0.9995`,
    tan = -636) from cancelling an active extreme red flag (`p = 0.001`, tan = +318) inside
    the same custodian family.
    """
    valid = [min(max(float(p), 1e-12), upper_winsor) for p in pvals if p is not None and not math.isnan(p)]
    if not valid:
        return 1.0
    if len(valid) == 1:
        return valid[0]
    w = 1.0 / len(valid)
    t_stat = sum(w * math.tan((0.5 - p) * math.pi) for p in valid)
    return float(min(max(0.5 - math.atan(t_stat) / math.pi, 1e-12), 1.0))


def effective_dof_fisher(
    family_pvals: list[float],
    *,
    b_max: float = 6.0,
) -> tuple[float, float, float, int]:
    """Decoupled Effective-DOF Fisher combination:
      - Computes **uncapped** `combined_p_value` on true chi2(2*m_i) tails so BH-FDR (q < 0.05)
        remains achievable for sparse archetypes (m_i = 2 or 3) across 47,559+ entities.
      - Computes **capped** `leaderboard_bits` (per-family cap `B_max = 6.0` bits) strictly for
        the post-gate `Scrutiny-Discounted Surprise` ranking score S(i) so one extreme glitch
        cannot hijack the leaderboard without multi-ledger corroboration.

    Returns `(uncapped_combined_p, uncapped_bits, capped_leaderboard_bits, active_family_count)`.
    """
    valid_uncap = [min(max(float(p), 1e-12), 1.0) for p in family_pvals if p is not None and not math.isnan(p)]
    m = len(valid_uncap)
    if m == 0:
        return 1.0, 0.0, 0.0, 0

    # 1. Uncapped true chi2(2m) survival p-value for Benjamini-Hochberg FDR significance
    x_uncap = -2.0 * sum(math.log(p) for p in valid_uncap)
    p_comb_uncap = float(max(min(chi2.sf(x_uncap, df=2 * m), 1.0), 1e-15))
    bits_uncap = -math.log2(p_comb_uncap)

    # 2. Capped bits (B_max per family) strictly for leaderboard diversity in S(i)
    p_floor = 2.0 ** (-float(b_max))
    x_cap = -2.0 * sum(math.log(max(p, p_floor)) for p in valid_uncap)
    p_comb_cap = float(max(min(chi2.sf(x_cap, df=2 * m), 1.0), 1e-12))
    bits_cap = -math.log2(p_comb_cap)

    active = sum(1 for p in valid_uncap if p <= 0.05)
    return p_comb_uncap, bits_uncap, bits_cap, active


def benjamini_hochberg_q(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted q-values for a 1D array of p-values."""
    n = len(pvals)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q_ranked = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q_ranked[i] = val
        prev = val
    q_out = np.empty(n, dtype=float)
    q_out[order] = np.clip(q_ranked, 0.0, 1.0)
    return q_out


def compute_typed_chung_lu_surprise(
    *,
    edge_count_1: int,
    deg_u_1: int,
    deg_v_1: int,
    edge_count_2: int | None = None,
    deg_v_2: int | None = None,
    deg_w_2: int | None = None,
) -> tuple[float, float]:
    """Compute exact typed multipartite Chung-Lu `(expected_random_overlap, surprise_bits)`."""
    e1 = max(int(edge_count_1), 1)
    du = max(int(deg_u_1), 1)
    dv1 = max(int(deg_v_1), 1)
    if edge_count_2 is None:
        # Single-relation bipartite stub pairing (M3: NGO1-Person-NGO2)
        denom = max(e1 * max(e1 - 1, 1), 1)
        dw = max(int(deg_w_2 or 1), 1)
        mu = min(1.0, (du * dw * dv1 * max(dv1 - 1, 1)) / denom)
    else:
        # Two-relation multipartite bridge (M1: NGO-Person-Vendor)
        e2 = max(int(edge_count_2), 1)
        dv2 = max(int(deg_v_2 or 1), 1)
        dw = max(int(deg_w_2 or 1), 1)
        mu = min(1.0, (du * dv1 / e1) * (dv2 * dw / e2))
    mu = max(mu, 1e-12)
    return mu, max(0.0, -math.log2(mu))


def mine_closed_flow_triangles(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Mine typed Closed Flow-Control Triangles (M1, M2, M3) with Chung-Lu hub penalties & 3-state temporal gate."""
    leads_dir = out_dir or (parquet_root / "detector_leads")
    leads_dir.mkdir(parents=True, exist_ok=True)

    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    cl_p = parquet_root / "sam_public_v2" / "sam_shared_address_clusters.parquet"
    sub_p = parquet_root / "normalized" / "unified_subawards.parquet"
    cw_p = parquet_root / "normalized" / "entity_crosswalk.parquet"
    as_p = parquet_root / "normalized" / "awards_standalone.parquet"
    ac_p = parquet_root / "normalized" / "awards_child_orders.parquet"
    st_off_p = parquet_root / "state_registries" / "state_entity_officers.parquet"
    st_ent_p = parquet_root / "state_registries" / "state_entities.parquet"
    bmf_p = parquet_root / "irs_eo_bmf.parquet"

    p7a_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
    p7b_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
    si_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_i.parquet"))
    sl_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_l.parquet"))
    sr_files = sorted((parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))

    triangles: list[dict[str, Any]] = []

    with memory_duckdb() as conn:
        # --- Motif M2: Same-Roof FSRS Subaward Loops (SAM Physical HQ × FSRS, clamped action_date!) ---
        if all(p.exists() for p in (sam_p, cl_p, sub_p, cw_p, as_p, ac_p)):
            m2_rows = conn.execute(
                f"""
                WITH prime_ueis AS (
                    SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                    FROM read_parquet('{_esc(as_p)}') WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                    UNION ALL
                    SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                    FROM read_parquet('{_esc(ac_p)}') WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                ),
                direct_awards AS (
                    SELECT UPPER(TRIM(recipient_uei)) AS uei, SUM(CAST(net_obligated AS DOUBLE)) AS direct_usd
                    FROM (
                        SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(as_p)}')
                        UNION ALL
                        SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(ac_p)}')
                    )
                    WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                    GROUP BY 1
                ),
                duns_to_uei AS (
                    SELECT DISTINCT LPAD(REGEXP_REPLACE(duns, '[^0-9]', '', 'g'), 9, '0') AS duns9, UPPER(TRIM(uei)) AS uei
                    FROM read_parquet('{_esc(cw_p)}')
                    WHERE duns IS NOT NULL AND uei IS NOT NULL AND TRIM(uei) <> ''
                      AND LPAD(REGEXP_REPLACE(duns, '[^0-9]', '', 'g'), 9, '0') NOT IN {PLACEHOLDER_DUNS}
                ),
                fsrs_clean AS (
                    SELECT
                        p.prime_uei,
                        COALESCE(
                            CASE WHEN LENGTH(TRIM(u.subawardee_uei_or_duns)) = 12 THEN UPPER(TRIM(u.subawardee_uei_or_duns)) END,
                            d.uei
                        ) AS sub_uei,
                        CAST(u.subaward_amount_nominal AS DOUBLE) AS amt,
                        COALESCE(
                            EXTRACT(YEAR FROM TRY_CAST(u.action_date AS DATE)),
                            CASE WHEN u.fiscal_year BETWEEN 1990 AND 2030 THEN u.fiscal_year END
                        ) AS clean_fy
                    FROM read_parquet('{_esc(sub_p)}') u
                    INNER JOIN prime_ueis p ON u.prime_award_unique_key = p.generated_unique_award_id
                    LEFT JOIN duns_to_uei d ON LPAD(REGEXP_REPLACE(COALESCE(u.subawardee_uei_or_duns, ''), '[^0-9]', '', 'g'), 9, '0') = d.duns9
                    WHERE u.source_ledger = 'FSRS'
                ),
                prime_out AS (SELECT prime_uei, SUM(amt) AS tot_out FROM fsrs_clean GROUP BY 1),
                sub_in AS (SELECT sub_uei, SUM(amt) AS tot_fsrs_in FROM fsrs_clean GROUP BY 1),
                stratum_sizes AS (
                    SELECT COALESCE(phy_state, phy_country, 'UNK') AS stratum, COUNT(DISTINCT uei) AS n_stratum
                    FROM read_parquet('{_esc(sam_p)}')
                    WHERE phy_addr_norm IS NOT NULL AND entity_class <> 'REDACTED_AGGREGATE_BUCKET'
                    GROUP BY 1
                ),
                hq AS (
                    SELECT phy_addr_norm, distinct_uei_count AS d_addr
                    FROM read_parquet('{_esc(cl_p)}')
                    WHERE cluster_address_type = 'PHYSICAL_HQ_CLUSTER' AND distinct_uei_count <= 10
                )
                SELECT
                    s1.phy_addr_norm,
                    h.d_addr,
                    ss.n_stratum,
                    f.prime_uei,
                    ANY_VALUE(s1.legal_name) AS prime_name,
                    ANY_VALUE(s1.crosswalk_ein) AS prime_ein,
                    ANY_VALUE(s1.entity_class) AS prime_class,
                    f.sub_uei,
                    ANY_VALUE(s2.legal_name) AS sub_name,
                    ANY_VALUE(s2.entity_class) AS sub_class,
                    COUNT(*) AS txns,
                    MIN(f.clean_fy) AS min_fy,
                    MAX(f.clean_fy) AS max_fy,
                    ROUND(SUM(f.amt), 2) AS flow_usd,
                    ROUND(ANY_VALUE(po.tot_out), 2) AS prime_tot_out,
                    ROUND(COALESCE(ANY_VALUE(si.tot_fsrs_in), 0.0) + COALESCE(ANY_VALUE(da.direct_usd), 0.0), 2) AS sub_tot_obs_in,
                    YEAR(ANY_VALUE(s1.registration_date)) AS p_reg_yr,
                    YEAR(ANY_VALUE(s2.registration_date)) AS s_reg_yr
                FROM fsrs_clean f
                INNER JOIN read_parquet('{_esc(sam_p)}') s1 ON f.prime_uei = s1.uei
                INNER JOIN read_parquet('{_esc(sam_p)}') s2 ON f.sub_uei = s2.uei
                INNER JOIN hq h ON s1.phy_addr_norm = h.phy_addr_norm
                INNER JOIN stratum_sizes ss ON COALESCE(s1.phy_state, s1.phy_country, 'UNK') = ss.stratum
                LEFT JOIN prime_out po ON f.prime_uei = po.prime_uei
                LEFT JOIN sub_in si ON f.sub_uei = si.sub_uei
                LEFT JOIN direct_awards da ON f.sub_uei = da.uei
                WHERE s1.phy_addr_norm = s2.phy_addr_norm
                  AND s1.uei <> s2.uei
                  AND s1.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
                  AND s2.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
                  AND s1.uei NOT IN {REDACTED_UEIS}
                  AND s2.uei NOT IN {REDACTED_UEIS}
                GROUP BY 1, 2, 3, 4, 8
                HAVING SUM(f.amt) >= 100000.0
                ORDER BY flow_usd DESC
                """
            ).fetchall()

            for r in m2_rows:
                addr, d_addr, n_strat, p_uei, p_nm, p_ein, p_cls, s_uei, s_nm, s_cls, txns, min_fy, max_fy, flow, p_out, s_in, p_reg, s_reg = r
                mu = min(1.0, max(float(d_addr - 1), 1.0) / max(float(n_strat - 1), 1.0))
                i_bits = max(0.0, -math.log2(max(mu, 1e-12)))
                c_fwd = float(flow) / float(p_out) if p_out and float(p_out) > 0 else 0.0
                c_rev = float(flow) / float(s_in) if s_in and float(s_in) > 0 else 0.0
                excl = math.sqrt(max(0.0, min(1.0, c_rev)) * max(min(1.0, c_fwd), 0.05))
                t_status = "VERIFIED_CONCURRENT" if (min_fy and max_fy) else "UNDATED_EDGE_BOUNDED"
                t_mult = 1.0 if t_status == "VERIFIED_CONCURRENT" else 0.70
                weight = i_bits * (0.5 + 0.5 * excl) * t_mult
                triangles.append(
                    {
                        "motif_type": "M2_SAME_ROOF_FSRS_LOOP",
                        "source_id": str(p_uei),
                        "source_ein": str(p_ein) if p_ein else None,
                        "source_name": str(p_nm or p_uei),
                        "source_class": str(p_cls or "UNKNOWN"),
                        "bridge_node": str(addr),
                        "bridge_degree": int(d_addr),
                        "target_id": str(s_uei),
                        "target_name": str(s_nm or s_uei),
                        "target_class": str(s_cls or "UNKNOWN"),
                        "flow_usd": float(flow),
                        "expected_random_overlaps": round(mu, 8),
                        "chung_lu_surprise_bits": round(i_bits, 4),
                        "fwd_concentration": round(c_fwd, 4),
                        "rev_exclusivity": round(c_rev, 4),
                        "bidirectional_exclusivity": round(excl, 4),
                        "temporal_status": t_status,
                        "triangle_weight": round(weight, 4),
                        "min_year": int(min_fy) if min_fy else None,
                        "max_year": int(max_fy) if max_fy else None,
                    }
                )

        # --- Motif M3: Undisclosed Shared-Officer Grant Triangles (Part VII-A × Schedule I, d_person <= 10, not in Sched R!) ---
        if p7a_files and si_files:
            p7a_sql = ", ".join(f"'{_esc(p)}'" for p in p7a_files)
            si_sql = ", ".join(f"'{_esc(p)}'" for p in si_files)
            sr_cte = (
                f"""
                sr_pairs AS (
                    SELECT DISTINCT ein AS e1, related_ein AS e2
                    FROM read_parquet([{', '.join(f"'{_esc(p)}'" for p in sr_files)}], union_by_name=true)
                    WHERE related_ein IS NOT NULL
                    UNION
                    SELECT DISTINCT related_ein AS e1, ein AS e2
                    FROM read_parquet([{', '.join(f"'{_esc(p)}'" for p in sr_files)}], union_by_name=true)
                    WHERE related_ein IS NOT NULL
                )
                """
                if sr_files
                else "sr_pairs AS (SELECT CAST(NULL AS VARCHAR) AS e1, CAST(NULL AS VARCHAR) AS e2 WHERE 1 = 0)"
            )
            m3_meta = conn.execute(
                f"""
                WITH p7a_edges AS (
                    SELECT
                        ein,
                        person_name_norm,
                        tax_year,
                        MAX(COALESCE(reportable_comp_org, 0.0)) AS comp_org,
                        MAX(COALESCE(reportable_comp_related, 0.0)) AS comp_rltd
                    FROM read_parquet([{p7a_sql}], union_by_name=true)
                    WHERE person_name_norm IS NOT NULL AND LENGTH(person_name_norm) >= 6
                      AND person_name_norm NOT LIKE '%UNKNOWN%'
                    GROUP BY 1, 2, 3
                ),
                p_deg AS (
                    SELECT person_name_norm, COUNT(DISTINCT ein) AS d_person
                    FROM p7a_edges GROUP BY 1
                ),
                e_deg AS (
                    SELECT ein, COUNT(DISTINCT person_name_norm) AS d_org
                    FROM p7a_edges GROUP BY 1
                ),
                total_e AS (SELECT COUNT(*) AS n_edges FROM (SELECT DISTINCT ein, person_name_norm FROM p7a_edges)),
                {sr_cte},
                grantee_rev_dedup AS (
                    SELECT
                        ein,
                        tax_year,
                        TRY_CAST(tax_period_end AS DATE) AS period_end_dt,
                        COALESCE(total_revenue, 0.0) AS tot_rev,
                        COALESCE(total_expenses_part_ix, 0.0) AS tot_exp,
                        COALESCE(mgmt_general_expenses, 0.0) AS mg_exp
                    FROM read_parquet('{_esc(parquet_root / "irs990" / "year=*" / "irs990_core.parquet")}', union_by_name=true)
                    WHERE ein IS NOT NULL
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY ein, tax_year, COALESCE(CAST(tax_period_end AS VARCHAR), '')
                        ORDER BY COALESCE(total_expenses_part_ix, 0.0) DESC, COALESCE(object_id, '') DESC
                    ) = 1
                ),
                grantee_rev_spaced AS (
                    SELECT
                        ein,
                        tot_rev,
                        tot_exp,
                        mg_exp,
                        CASE
                            WHEN period_end_dt IS NOT NULL
                             AND LAG(period_end_dt) OVER (PARTITION BY ein ORDER BY period_end_dt) IS NOT NULL
                            THEN GREATEST(1, CAST(ROUND(DATEDIFF('day', LAG(period_end_dt) OVER (PARTITION BY ein ORDER BY period_end_dt), period_end_dt) / 30.4375) AS INTEGER))
                            ELSE 12
                        END AS period_months
                    FROM grantee_rev_dedup
                ),
                grantee_rev AS (
                    SELECT
                        ein,
                        MAX(tot_rev) AS max_tot_rev,
                        MAX(CASE WHEN tot_exp > 50000.0 AND period_months >= 10 THEN mg_exp / tot_exp ELSE 0.0 END) AS max_mg_share
                    FROM grantee_rev_spaced
                    GROUP BY 1
                ),
                sched_i_agg AS (
                    SELECT
                        ein AS grantor_ein,
                        LPAD(REGEXP_REPLACE(COALESCE(recipient_ein, ''), '[^0-9]', '', 'g'), 9, '0') AS grantee_ein,
                        ANY_VALUE(recipient_name) AS grantee_name,
                        MIN(tax_year) AS min_yr,
                        MAX(tax_year) AS max_yr,
                        COUNT(DISTINCT tax_year) AS grant_years,
                        SUM(COALESCE(cash_grant_amt, 0.0) + COALESCE(noncash_assist_amt, 0.0)) AS grant_usd,
                        STRING_AGG(DISTINCT COALESCE(purpose_txt, ''), ' | ') AS purpose_concat
                    FROM read_parquet([{si_sql}], union_by_name=true)
                    WHERE recipient_ein IS NOT NULL AND LENGTH(REGEXP_REPLACE(recipient_ein, '[^0-9]', '', 'g')) = 9
                    GROUP BY 1, 2
                    HAVING SUM(COALESCE(cash_grant_amt, 0.0) + COALESCE(noncash_assist_amt, 0.0)) >= 100000.0
                ),
                grantor_tot AS (
                    SELECT grantor_ein, SUM(grant_usd) AS tot_out, COUNT(DISTINCT grantee_ein) AS distinct_grantees
                    FROM sched_i_agg GROUP BY 1
                ),
                grantee_tot AS (SELECT grantee_ein, SUM(grant_usd) AS tot_in FROM sched_i_agg GROUP BY 1),
                bmf_ruling AS (
                    {f"SELECT LPAD(REGEXP_REPLACE(COALESCE(ein, ''), '[^0-9]', '', 'g'), 9, '0') AS ein, MIN(TRY_CAST(LEFT(CAST(ruling_yyyymm AS VARCHAR), 4) AS INTEGER)) AS ruling_year FROM read_parquet('{_esc(bmf_p)}') WHERE ein IS NOT NULL AND ruling_yyyymm IS NOT NULL GROUP BY 1" if bmf_p.exists() else "SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS INTEGER) AS ruling_year WHERE 1 = 0"}
                ),
                dual_overlap AS (
                    SELECT
                        si.grantor_ein,
                        si.grantee_ein,
                        p1.person_name_norm,
                        COUNT(DISTINCT p1.tax_year) AS overlap_years,
                        MAX(p1.tax_year) AS max_overlap_yr,
                        MAX(p1.comp_org) AS max_comp_grantor,
                        MAX(p2.comp_org) AS max_comp_grantee,
                        MAX(GREATEST(p1.comp_rltd, p2.comp_rltd)) AS max_comp_col_e
                    FROM sched_i_agg si
                    INNER JOIN p7a_edges p1 ON si.grantor_ein = p1.ein AND p1.tax_year BETWEEN si.min_yr - 1 AND si.max_yr + 1
                    INNER JOIN p7a_edges p2 ON si.grantee_ein = p2.ein AND p1.person_name_norm = p2.person_name_norm
                                           AND ABS(p1.tax_year - p2.tax_year) <= 1
                    WHERE si.grantor_ein <> si.grantee_ein
                    GROUP BY 1, 2, 3
                ),
                grantor_next_yr AS (
                    SELECT
                        d.grantor_ein,
                        d.grantee_ein,
                        d.person_name_norm,
                        MAX(CASE WHEN pnext.tax_year > d.max_overlap_yr THEN pnext.comp_org END) AS post_overlap_grantor_comp,
                        COUNT(CASE WHEN pnext.tax_year > d.max_overlap_yr THEN 1 END) AS post_overlap_rows
                    FROM dual_overlap d
                    LEFT JOIN p7a_edges pnext
                      ON d.grantor_ein = pnext.ein AND d.person_name_norm = pnext.person_name_norm
                    GROUP BY 1, 2, 3
                )
                SELECT
                    si.grantor_ein,
                    si.grantee_ein,
                    si.grantee_name,
                    d.person_name_norm,
                    pd.d_person,
                    ed1.d_org AS d_u,
                    ed2.d_org AS d_w,
                    te.n_edges,
                    si.min_yr,
                    si.max_yr,
                    ROUND(si.grant_usd, 2) AS flow_usd,
                    ROUND(go.tot_out, 2) AS grantor_tot_out,
                    ROUND(gi.tot_in, 2) AS grantee_tot_in,
                    ROUND(d.max_comp_grantor, 2) AS comp_grantor_usd,
                    ROUND(d.max_comp_grantee, 2) AS comp_grantee_usd,
                    ROUND(d.max_comp_col_e, 2) AS related_org_comp_col_e,
                    ROUND(COALESCE(gr.max_tot_rev, 0.0), 2) AS grantee_max_rev_usd,
                    si.grant_years,
                    d.overlap_years,
                    COALESCE(gn.post_overlap_grantor_comp, -1.0) AS post_overlap_grantor_comp,
                    COALESCE(gn.post_overlap_rows, 0) AS post_overlap_rows,
                    ROUND(COALESCE(gr.max_mg_share, 0.0), 4) AS grantee_mg_share,
                    SUBSTR(COALESCE(si.purpose_concat, ''), 1, 300) AS purpose_txt,
                    COALESCE(go.distinct_grantees, 0) AS grantor_distinct_grantees,
                    br.ruling_year AS grantee_ruling_year
                FROM sched_i_agg si
                INNER JOIN dual_overlap d ON si.grantor_ein = d.grantor_ein AND si.grantee_ein = d.grantee_ein
                INNER JOIN p_deg pd ON d.person_name_norm = pd.person_name_norm AND pd.d_person BETWEEN 2 AND 5
                INNER JOIN e_deg ed1 ON si.grantor_ein = ed1.ein
                INNER JOIN e_deg ed2 ON si.grantee_ein = ed2.ein
                CROSS JOIN total_e te
                LEFT JOIN sr_pairs sr ON si.grantor_ein = sr.e1 AND si.grantee_ein = sr.e2
                LEFT JOIN grantor_tot go ON si.grantor_ein = go.grantor_ein
                LEFT JOIN grantee_tot gi ON si.grantee_ein = gi.grantee_ein
                LEFT JOIN grantee_rev gr ON si.grantee_ein = gr.ein
                LEFT JOIN bmf_ruling br ON si.grantee_ein = br.ein
                LEFT JOIN grantor_next_yr gn ON d.grantor_ein = gn.grantor_ein AND d.grantee_ein = gn.grantee_ein AND d.person_name_norm = gn.person_name_norm
                WHERE si.grantor_ein <> si.grantee_ein
                  AND sr.e1 IS NULL
                ORDER BY
                    (CASE WHEN d.max_comp_grantor > 0 AND d.max_comp_grantee > 0 AND d.max_comp_col_e = 0 THEN 1 ELSE 0 END) DESC,
                    (CASE WHEN REGEXP_MATCHES(UPPER(COALESCE(si.purpose_concat, '')), '(ASSET|LIABILIT|SPIN.?OFF|FISCAL SPONSOR|TRANSFER OF)')
                               OR (d.overlap_years = 1 AND (COALESCE(gn.post_overlap_rows, 0) = 0 OR COALESCE(gn.post_overlap_grantor_comp, 0.0) = 0.0))
                          THEN 1 ELSE 0 END) ASC,
                    (CASE WHEN COALESCE(gr.max_mg_share, 0.0) >= 0.35 THEN 1 ELSE 0 END) DESC,
                    si.grant_usd DESC
                LIMIT 250
                """
            ).fetchall()

            import re as _re

            _spinoff_purpose_re = _re.compile(r"(ASSET|LIABILIT|SPIN.?OFF|FISCAL SPONSOR|TRANSFER OF)", _re.IGNORECASE)
            for r in m3_meta:
                (
                    g_ein, r_ein, r_nm, person, d_p, d_u, d_w, n_e, min_yr, max_yr, flow, g_out, r_in,
                    comp_grantor, comp_grantee, comp_col_e, g_max_rev, grant_yrs,
                    overlap_yrs, post_g_comp, post_g_rows, g_mg_share, purpose_txt,
                    g_distinct_grantees, r_ruling_year,
                ) = r
                mu, i_bits = compute_typed_chung_lu_surprise(
                    edge_count_1=int(n_e),
                    deg_u_1=int(d_u),
                    deg_v_1=int(d_p),
                    edge_count_2=None,
                    deg_w_2=int(d_w),
                )
                c_fwd = float(flow) / float(g_out) if g_out and float(g_out) > 0 else 0.0
                c_rev = float(flow) / float(r_in) if r_in and float(r_in) > 0 else 0.0
                excl = math.sqrt(max(0.0, min(1.0, c_rev)) * max(min(1.0, c_fwd), 0.05))
                unreported_dual_pay = bool(float(comp_grantor or 0.0) > 0 and float(comp_grantee or 0.0) > 0 and float(comp_col_e or 0.0) == 0.0)
                avg_annual_grant = float(flow) / max(int(grant_yrs or 1), 1)
                dep_ratio = min(1.0, avg_annual_grant / float(g_max_rev)) if g_max_rev and float(g_max_rev) > 0 else 0.0
                purpose_spinoff = bool(_spinoff_purpose_re.search(str(purpose_txt or "")))
                one_yr_exit = bool(int(overlap_yrs or 0) == 1 and (int(post_g_rows or 0) == 0 or float(post_g_comp or 0.0) == 0.0))
                ruling_age = (
                    max(0, int(min_yr) - int(r_ruling_year))
                    if (min_yr and r_ruling_year and 1900 < int(r_ruling_year) <= 2030)
                    else None
                )
                umbrella_sponsor = bool(int(g_distinct_grantees or 0) >= 25 and float(g_out or 0.0) >= 50_000_000.0)
                multi_yr_umbrella_grad = bool(
                    ruling_age is not None
                    and ruling_age <= 3
                    and umbrella_sponsor
                    and float(g_mg_share or 0.0) < 0.35
                )
                # v1.9.1 Tier-1 Mature Grantee Gate: 6/6 newly minted ruling_age <= 1 yr spin-offs
                # held out of promotion blind (`codex` + `neon`), vs 2/2 mature loops hitting 3/3!
                young_spinoff_ruling = bool(ruling_age is not None and ruling_age < 2)
                spinoff_likely = bool(
                    purpose_spinoff
                    or (one_yr_exit and int(grant_yrs or 1) <= 2 and float(g_mg_share or 0.0) < 0.35)
                    or multi_yr_umbrella_grad
                    or young_spinoff_ruling
                )

                # High-precision discriminators: ongoing multi-year dual-pay / high M&G (>=35%) ranked ahead of 1-yr graduations!
                dual_mult = 1.5 if unreported_dual_pay else 1.0
                dep_mult = 1.25 if dep_ratio >= 0.25 else 1.0
                mg_mult = 1.35 if float(g_mg_share or 0.0) >= 0.35 else 1.0
                spinoff_disc = 0.55 if spinoff_likely else 1.0
                weight = i_bits * (0.5 + 0.5 * excl) * dual_mult * dep_mult * mg_mult * spinoff_disc
                triangles.append(
                    {
                        "motif_type": "M3_SHARED_OFFICER_UNDISCLOSED_GRANT_TRIANGLE",
                        "source_id": str(g_ein),
                        "source_ein": str(g_ein),
                        "source_name": f"EIN:{g_ein}",
                        "source_class": "US_501C3",
                        "bridge_node": str(person),
                        "bridge_degree": int(d_p),
                        "target_id": str(r_ein),
                        "target_name": str(r_nm or r_ein),
                        "target_class": "US_501C3",
                        "flow_usd": float(flow),
                        "expected_random_overlaps": round(mu, 8),
                        "chung_lu_surprise_bits": round(i_bits, 4),
                        "fwd_concentration": round(c_fwd, 4),
                        "rev_exclusivity": round(c_rev, 4),
                        "bidirectional_exclusivity": round(excl, 4),
                        "temporal_status": "VERIFIED_CONCURRENT",
                        "triangle_weight": round(weight, 4),
                        "min_year": int(min_yr) if min_yr else None,
                        "max_year": int(max_yr) if max_yr else None,
                        "comp_grantor_usd": float(comp_grantor or 0.0),
                        "comp_grantee_usd": float(comp_grantee or 0.0),
                        "related_org_comp_col_e": float(comp_col_e or 0.0),
                        "unreported_dual_pay_flag": unreported_dual_pay,
                        "grantee_funding_dependency": round(dep_ratio, 4),
                        "overlap_years": int(overlap_yrs or 0),
                        "grantee_mg_share": round(float(g_mg_share or 0.0), 4),
                        "grantee_years_since_bmf_ruling": ruling_age,
                        "grantor_sched_i_distinct_grantees": int(g_distinct_grantees or 0),
                        "grantor_is_umbrella_fiscal_sponsor": umbrella_sponsor,
                        "fiscal_sponsor_spinoff_likely": spinoff_likely,
                    }
                )

        # --- Motif M1: NGO Part VII-A Officer -> State SoS Officer -> For-Profit Part VII-B Vendor (Undisclosed Sched L) ---
        if p7a_files and p7b_files and st_off_p.exists() and st_ent_p.exists():
            p7a_sql = ", ".join(f"'{_esc(p)}'" for p in p7a_files)
            p7b_sql = ", ".join(f"'{_esc(p)}'" for p in p7b_files)
            bmf_cte = (
                f"""
                bmf_names AS (
                    SELECT DISTINCT REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(org_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                    )), '\\s+', ' ', 'g') AS nm
                    FROM read_parquet('{_esc(bmf_p)}') WHERE org_name IS NOT NULL
                )
                """
                if bmf_p.exists()
                else "bmf_names AS (SELECT CAST(NULL AS VARCHAR) AS nm WHERE 1 = 0)"
            )
            sl_cte = (
                f"sl_eins AS (SELECT DISTINCT ein FROM read_parquet([{', '.join(f"'{_esc(p)}'" for p in sl_files)}], union_by_name=true) WHERE COALESCE(transaction_amount, balance_due_amount, 0.0) > 0)"
                if sl_files
                else "sl_eins AS (SELECT CAST(NULL AS VARCHAR) AS ein WHERE 1 = 0)"
            )
            m1_rows = conn.execute(
                f"""
                WITH {bmf_cte}, {sl_cte},
                p7b_clean AS (
                    SELECT
                        ein,
                        contractor_name,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                            REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                            '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                        )), '\\s+', ' ', 'g') AS vnorm,
                        MIN(tax_year) AS min_yr,
                        MAX(tax_year) AS max_yr,
                        SUM(COALESCE(compensation_amt, 0.0)) AS paid_usd
                    FROM read_parquet([{p7b_sql}], union_by_name=true)
                    GROUP BY 1, 2, 3
                    HAVING SUM(COALESCE(compensation_amt, 0.0)) >= 100000.0
                       AND vnorm NOT IN {SENTINEL_VENDORS}
                ),
                v_deg AS (SELECT vnorm, COUNT(DISTINCT ein) AS d_vendor, SUM(paid_usd) AS v_tot_in FROM p7b_clean GROUP BY 1),
                ngo_p7b_tot AS (SELECT ein, SUM(paid_usd) AS ngo_tot_out FROM p7b_clean GROUP BY 1),
                p7a_edges AS (
                    SELECT DISTINCT ein, person_name_norm FROM read_parquet([{p7a_sql}], union_by_name=true)
                    WHERE person_name_norm IS NOT NULL AND LENGTH(person_name_norm) >= 6
                ),
                p7a_pdeg AS (SELECT person_name_norm, COUNT(DISTINCT ein) AS d_p_a FROM p7a_edges GROUP BY 1),
                p7a_edeg AS (SELECT ein, COUNT(DISTINCT person_name_norm) AS d_u_a FROM p7a_edges GROUP BY 1),
                tot_a AS (SELECT COUNT(*) AS n_a FROM p7a_edges),
                sos_off AS (
                    SELECT DISTINCT state, entity_id, entity_name_norm, person_or_agent_name_norm
                    FROM read_parquet('{_esc(st_off_p)}')
                    WHERE person_or_agent_name_norm IS NOT NULL AND LENGTH(person_or_agent_name_norm) >= 6
                      AND NOT REGEXP_MATCHES(person_or_agent_name_norm, '(LLC|INC|CORP|REGISTERED AGENT|CT CORP|CORPORATION SERVICE)')
                ),
                sos_pdeg AS (SELECT person_or_agent_name_norm, COUNT(DISTINCT entity_id) AS d_p_s FROM sos_off GROUP BY 1),
                sos_vdeg AS (SELECT entity_name_norm, COUNT(DISTINCT person_or_agent_name_norm) AS d_w_s FROM sos_off GROUP BY 1),
                tot_s AS (SELECT COUNT(*) AS n_s FROM sos_off)
                SELECT
                    p.ein,
                    p.contractor_name,
                    so.state,
                    so.entity_id,
                    so.person_or_agent_name_norm,
                    pa_d.d_p_a,
                    ps_d.d_p_s,
                    ua_d.d_u_a,
                    ws_d.d_w_s,
                    ta.n_a,
                    ts.n_s,
                    p.min_yr,
                    p.max_yr,
                    ROUND(p.paid_usd, 2) AS flow_usd,
                    ROUND(nt.ngo_tot_out, 2) AS ngo_tot_out,
                    ROUND(vd.v_tot_in, 2) AS v_tot_in
                FROM p7b_clean p
                INNER JOIN v_deg vd ON p.vnorm = vd.vnorm AND vd.d_vendor <= 10
                INNER JOIN sos_off so ON p.vnorm = so.entity_name_norm
                INNER JOIN p7a_edges pa ON p.ein = pa.ein AND so.person_or_agent_name_norm = pa.person_name_norm
                INNER JOIN p7a_pdeg pa_d ON pa.person_name_norm = pa_d.person_name_norm AND pa_d.d_p_a <= 10
                INNER JOIN sos_pdeg ps_d ON so.person_or_agent_name_norm = ps_d.person_or_agent_name_norm AND ps_d.d_p_s <= 8
                INNER JOIN p7a_edeg ua_d ON p.ein = ua_d.ein
                INNER JOIN sos_vdeg ws_d ON so.entity_name_norm = ws_d.entity_name_norm
                CROSS JOIN tot_a ta
                CROSS JOIN tot_s ts
                LEFT JOIN ngo_p7b_tot nt ON p.ein = nt.ein
                LEFT JOIN bmf_names b ON p.vnorm = b.nm
                LEFT JOIN sl_eins sl ON p.ein = sl.ein
                WHERE b.nm IS NULL
                  AND sl.ein IS NULL
                  AND NOT REGEXP_MATCHES(UPPER(p.contractor_name), '(UNIVERSITY|HOSPITAL|MEDICAL CENTER|COLLEGE|FOUNDATION)')
                ORDER BY flow_usd DESC
                LIMIT 100
                """
            ).fetchall()

            for r in m1_rows:
                ein, cname, st, eid, person, d_pa, d_ps, d_ua, d_ws, n_a, n_s, min_yr, max_yr, flow, n_out, v_in = r
                mu, i_bits = compute_typed_chung_lu_surprise(
                    edge_count_1=int(n_a),
                    deg_u_1=int(d_ua),
                    deg_v_1=int(d_pa),
                    edge_count_2=int(n_s),
                    deg_v_2=int(d_ps),
                    deg_w_2=int(d_ws),
                )
                c_fwd = float(flow) / float(n_out) if n_out and float(n_out) > 0 else 0.0
                c_rev = float(flow) / float(v_in) if v_in and float(v_in) > 0 else 0.0
                excl = math.sqrt(max(0.0, min(1.0, c_rev)) * max(min(1.0, c_fwd), 0.05))
                weight = i_bits * (0.5 + 0.5 * excl) * 0.70  # SoS officer tenure is UNDATED_EDGE_BOUNDED
                triangles.append(
                    {
                        "motif_type": "M1_UNDISCLOSED_FORPROFIT_OFFICER_VENDOR_LOOP",
                        "source_id": str(ein),
                        "source_ein": str(ein),
                        "source_name": f"EIN:{ein}",
                        "source_class": "US_501C3",
                        "bridge_node": str(person),
                        "bridge_degree": int(d_pa + d_ps),
                        "target_id": f"{st}:{eid}",
                        "target_name": str(cname),
                        "target_class": "FOR_PROFIT",
                        "flow_usd": float(flow),
                        "expected_random_overlaps": round(mu, 8),
                        "chung_lu_surprise_bits": round(i_bits, 4),
                        "fwd_concentration": round(c_fwd, 4),
                        "rev_exclusivity": round(c_rev, 4),
                        "bidirectional_exclusivity": round(excl, 4),
                        "temporal_status": "UNDATED_EDGE_BOUNDED",
                        "triangle_weight": round(weight, 4),
                        "min_year": int(min_yr) if min_yr else None,
                        "max_year": int(max_yr) if max_yr else None,
                    }
                )

    schema = pa.schema(
        [
            ("motif_type", pa.string()),
            ("source_id", pa.string()),
            ("source_ein", pa.string()),
            ("source_name", pa.string()),
            ("source_class", pa.string()),
            ("bridge_node", pa.string()),
            ("bridge_degree", pa.int32()),
            ("target_id", pa.string()),
            ("target_name", pa.string()),
            ("target_class", pa.string()),
            ("flow_usd", pa.float64()),
            ("expected_random_overlaps", pa.float64()),
            ("chung_lu_surprise_bits", pa.float64()),
            ("fwd_concentration", pa.float64()),
            ("rev_exclusivity", pa.float64()),
            ("bidirectional_exclusivity", pa.float64()),
            ("temporal_status", pa.string()),
            ("triangle_weight", pa.float64()),
            ("min_year", pa.int32()),
            ("max_year", pa.int32()),
            ("comp_grantor_usd", pa.float64()),
            ("comp_grantee_usd", pa.float64()),
            ("related_org_comp_col_e", pa.float64()),
            ("unreported_dual_pay_flag", pa.bool_()),
            ("grantee_funding_dependency", pa.float64()),
            ("overlap_years", pa.int32()),
            ("grantee_mg_share", pa.float64()),
            ("grantee_years_since_bmf_ruling", pa.int32()),
            ("grantor_sched_i_distinct_grantees", pa.int32()),
            ("grantor_is_umbrella_fiscal_sponsor", pa.bool_()),
            ("fiscal_sponsor_spinoff_likely", pa.bool_()),
        ]
    )
    for t in triangles:
        t.setdefault("comp_grantor_usd", 0.0)
        t.setdefault("comp_grantee_usd", 0.0)
        t.setdefault("related_org_comp_col_e", 0.0)
        t.setdefault("unreported_dual_pay_flag", False)
        t.setdefault("grantee_funding_dependency", 0.0)
        t.setdefault("overlap_years", 0)
        t.setdefault("grantee_mg_share", 0.0)
        t.setdefault("grantee_years_since_bmf_ruling", None)
        t.setdefault("grantor_sched_i_distinct_grantees", 0)
        t.setdefault("grantor_is_umbrella_fiscal_sponsor", False)
        t.setdefault("fiscal_sponsor_spinoff_likely", False)
    tbl = pa.Table.from_pylist(triangles, schema=schema)
    dst = leads_dir / "closed_flow_triangles.parquet"
    write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=dst,
        order_by="triangle_weight DESC, flow_usd DESC",
    )
    by_motif: dict[str, int] = {}
    for t in triangles:
        by_motif[t["motif_type"]] = by_motif.get(t["motif_type"], 0) + 1
    return {
        "total_closed_triangles": len(triangles),
        "by_motif": by_motif,
        "output_path": str(dst),
        "top_10": sorted(triangles, key=lambda x: (-x["triangle_weight"], -x["flow_usd"]))[:10],
    }


def compute_wide_net_surprise_rankings(
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    alpha: float = 0.75,
    gamma: float = 0.35,
    b_max: float = 6.0,
    min_oblig_usd: float = 1_000_000.0,
) -> dict[str, Any]:
    """Compute Scrutiny-Discounted Orthogonal Surprise S(i) across the full crosswalk + rescued active UEIs."""
    leads_dir = out_dir or (parquet_root / "detector_leads")
    leads_dir.mkdir(parents=True, exist_ok=True)

    # First ensure closed_flow_triangles.parquet is fresh for Family F6
    tri_report = mine_closed_flow_triangles(parquet_root=parquet_root, out_dir=leads_dir)
    tri_path = leads_dir / "closed_flow_triangles.parquet"

    cw_p = parquet_root / "normalized" / "entity_crosswalk.parquet"
    as_p = parquet_root / "normalized" / "awards_standalone.parquet"
    ac_p = parquet_root / "normalized" / "awards_child_orders.parquet"
    br_p = parquet_root / "normalized" / "bridge_doge_to_usaspending.parquet"
    sam_p = parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
    aein_p = parquet_root / "sam_public_v2" / "authoritative_ein_matches.parquet"
    fac_p = parquet_root / "fac" / "fac_single_audits.parquet"
    sec_p = parquet_root / "sec_edgar" / "sec_cik_ein_index.parquet"
    dol_p = parquet_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
    fa_p = parquet_root / "foreign_assistance.parquet"
    core_glob = parquet_root / "irs990" / "year=*" / "irs990_core.parquet"

    d01_p = leads_dir / "d01_vanishing_field_dollar_leads.parquet"
    d02_p = leads_dir / "d02_termination_ledger_mismatch_leads.parquet"
    d03_p = leads_dir / "d03_award_reincarnation_leads.parquet"
    d04_p = leads_dir / "d04_capacity_and_notch_bunching_leads.parquet"
    d05_p = leads_dir / "d05_table_clone_and_entropy_leads.parquet"
    d10_p = leads_dir / "d10_co_located_hybrids_and_vendor_self_dealing_leads.parquet"

    with memory_duckdb() as conn:
        # Build unified active universe rescuing the 104 quarantined active UEIs ($65.67B) and excluding redacted/placeholders
        raw_rows = conn.execute(
            f"""
            WITH all_awards AS (
                SELECT
                    UPPER(TRIM(recipient_uei)) AS uei,
                    recipient_name_norm,
                    award_kind,
                    awarding_agency_code,
                    awarding_office_code,
                    extent_competed_code,
                    naics_code,
                    UPPER(TRIM(recipient_parent_uei)) AS parent_uei,
                    recipient_country_code,
                    CAST(net_obligated AS DOUBLE) AS oblig_nom,
                    CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                    CAST(effective_outlay_usd AS DOUBLE) AS eff_outlay,
                    outlay_status
                FROM read_parquet('{_esc(as_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                UNION ALL
                SELECT
                    UPPER(TRIM(recipient_uei)) AS uei,
                    recipient_name_norm,
                    award_kind,
                    awarding_agency_code,
                    awarding_office_code,
                    extent_competed_code,
                    naics_code,
                    UPPER(TRIM(recipient_parent_uei)) AS parent_uei,
                    recipient_country_code,
                    CAST(net_obligated AS DOUBLE) AS oblig_nom,
                    CAST(net_obligated_const_2026 AS DOUBLE) AS oblig_2026,
                    CAST(effective_outlay_usd AS DOUBLE) AS eff_outlay,
                    outlay_status
                FROM read_parquet('{_esc(ac_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
            ),
            award_agg AS (
                SELECT
                    uei,
                    MODE(recipient_name_norm) AS award_mode_name,
                    MODE(parent_uei) AS parent_uei,
                    MODE(naics_code) AS mode_naics,
                    SUM(oblig_nom) AS oblig_nom,
                    SUM(oblig_2026) AS oblig_2026,
                    SUM(COALESCE(eff_outlay, 0.0)) AS eff_outlay_usd,
                    COUNT(*) AS award_count,
                    COUNT(DISTINCT awarding_office_code) AS distinct_offices,
                    COUNT(DISTINCT awarding_agency_code) AS distinct_agencies,
                    SUM(CASE WHEN award_kind = 'contracts' AND extent_competed_code IN {VALID_FPDS_COMPETED} AND COALESCE(naics_code, '') NOT IN {COMMERCIAL_DATA_NAICS} THEN oblig_2026 ELSE 0.0 END) AS valid_contr_usd,
                    SUM(CASE WHEN award_kind = 'contracts' AND extent_competed_code IN {SOLE_SOURCE_FPDS} AND COALESCE(naics_code, '') NOT IN {COMMERCIAL_DATA_NAICS} THEN oblig_2026 ELSE 0.0 END) AS sole_source_usd,
                    MODE(recipient_country_code) AS mode_country
                FROM all_awards
                WHERE uei NOT IN {REDACTED_UEIS}
                GROUP BY 1
                HAVING SUM(oblig_2026) >= {float(min_oblig_usd)}
            ),
            cw_by_uei AS (
                SELECT DISTINCT ON (UPPER(TRIM(uei)))
                    UPPER(TRIM(uei)) AS uei,
                    canonical_entity_id,
                    ein,
                    duns,
                    canonical_name_norm,
                    entity_class
                FROM read_parquet('{_esc(cw_p)}')
                WHERE uei IS NOT NULL AND TRIM(uei) <> ''
                ORDER BY UPPER(TRIM(uei)), (ein IS NOT NULL) DESC
            ),
            sam_info AS (
                SELECT
                    uei,
                    legal_name,
                    phy_state,
                    phy_country,
                    REGEXP_MATCHES(COALESCE(business_types, ''), '(^|~)(05|1B|NB|OW|8W|NZ|A6|LJ)(~|$)') AS is_sba_8a_anc
                FROM read_parquet('{_esc(sam_p)}')
            ),
            auth_ein AS (
                SELECT source_key AS canonical_entity_id, ANY_VALUE(matched_ein) AS auth_ein
                FROM read_parquet('{_esc(aein_p)}')
                WHERE target_source = 'ENTITY_CROSSWALK_NO_EIN' AND matched_ein IS NOT NULL
                GROUP BY 1
            ),
            universe AS (
                SELECT
                    a.uei,
                    a.parent_uei,
                    cw.canonical_entity_id,
                    COALESCE(cw.ein, ae.auth_ein) AS eff_ein,
                    COALESCE(s.legal_name, a.award_mode_name, cw.canonical_name_norm) AS display_name,
                    COALESCE(
                        cw.entity_class,
                        CASE
                            WHEN COALESCE(s.phy_country, a.mode_country) IN ('USA', 'US') THEN 'FOR_PROFIT'
                            ELSE 'FOREIGN_OR_MULTILATERAL'
                        END
                    ) AS entity_class,
                    (cw.uei IS NULL) AS rescued_from_conflict,
                    a.oblig_nom,
                    a.oblig_2026,
                    a.eff_outlay_usd,
                    a.award_count,
                    a.distinct_offices,
                    a.distinct_agencies,
                    a.valid_contr_usd,
                    a.sole_source_usd,
                    COALESCE(s.is_sba_8a_anc, FALSE) AS is_sba_8a_anc,
                    COALESCE(s.phy_country, a.mode_country, 'UNK') AS country_code
                FROM award_agg a
                LEFT JOIN cw_by_uei cw ON a.uei = cw.uei
                LEFT JOIN sam_info s ON a.uei = s.uei
                LEFT JOIN auth_ein ae ON cw.canonical_entity_id = ae.canonical_entity_id
                WHERE COALESCE(cw.entity_class, '') <> 'REDACTED_AGGREGATE_BUCKET'
                  AND COALESCE(LPAD(REGEXP_REPLACE(COALESCE(cw.duns, ''), '[^0-9]', '', 'g'), 9, '0'), '') NOT IN {PLACEHOLDER_DUNS}
            ),
            parent_cw AS (
                SELECT DISTINCT UPPER(TRIM(uei)) AS parent_uei, ein AS parent_ein
                FROM read_parquet('{_esc(cw_p)}')
                WHERE uei IS NOT NULL AND ein IS NOT NULL
            ),
            sec_ex21_names AS (
                SELECT DISTINCT subsidiary_name_norm AS sub_nm
                FROM read_parquet('{_esc(parquet_root / "sec_edgar" / "sec_exhibit21_subsidiaries.parquet")}')
                WHERE subsidiary_name_norm IS NOT NULL
            ),
            sec_parent_names AS (
                SELECT DISTINCT entity_name_norm AS sec_nm
                FROM read_parquet('{_esc(sec_p)}')
                WHERE in_companyfacts = TRUE AND entity_name_norm IS NOT NULL AND LENGTH(entity_name_norm) >= 5
            ),
            fac_yr_sefa AS (
                SELECT
                    auditee_ein AS ein,
                    audit_year,
                    SUM(COALESCE(CAST(award_amount AS DOUBLE), 0.0)) AS yr_sefa_usd,
                    SUM(CASE WHEN TRY_CAST(findings_count_raw AS INTEGER) > 0 THEN TRY_CAST(findings_count_raw AS INTEGER) ELSE 0 END) AS yr_findings
                FROM read_parquet('{_esc(fac_p)}')
                WHERE auditee_ein IS NOT NULL
                GROUP BY 1, 2
            ),
            fac_agg AS (
                SELECT
                    ein,
                    COUNT(DISTINCT audit_year) AS fac_years,
                    SUM(yr_findings) AS fac_findings,
                    MAX(yr_sefa_usd) AS max_fac_all_agency_sefa
                FROM fac_yr_sefa
                GROUP BY 1
            ),
            irs_agg AS (
                SELECT
                    ein,
                    COUNT(DISTINCT tax_year) AS irs990_years,
                    MAX(COALESCE(total_revenue, 0.0)) AS max_990_total_rev,
                    AVG(CASE WHEN total_expenses_part_ix > 0 THEN COALESCE(mgmt_general_expenses, 0.0) / total_expenses_part_ix END) AS avg_mg_ratio,
                    AVG(CASE WHEN total_expenses_part_ix > 0 THEN COALESCE(other_fees_part_ix_11g, 0.0) / total_expenses_part_ix END) AS avg_11g_ratio
                FROM read_parquet('{_esc(core_glob)}', union_by_name=true)
                WHERE tax_year >= 2019 AND total_expenses_part_ix > 100000.0
                GROUP BY 1
            ),
            sec_eins AS (
                SELECT DISTINCT ein FROM read_parquet('{_esc(sec_p)}') WHERE ein IS NOT NULL AND in_companyfacts = TRUE
            ),
            dol_agg AS (
                SELECT
                    spons_dfe_ein AS ein,
                    COUNT(DISTINCT plan_year) AS dol_years,
                    MAX(COALESCE(us_active_headcount_proxy, 0.0)) AS max_erisa_active,
                    MAX(CASE WHEN has_esop_plan THEN 1 ELSE 0 END) AS has_esop,
                    MAX(CASE WHEN has_party_in_interest_violation OR has_defaulted_loan THEN 1 ELSE 0 END) AS erisa_flag
                FROM read_parquet('{_esc(dol_p)}')
                GROUP BY 1
            ),
            d01_agg AS (
                SELECT ein, MAX(score) AS d01_score
                FROM read_parquet('{_esc(d01_p)}') WHERE ein IS NOT NULL GROUP BY 1
            ),
            d02_agg AS (
                SELECT UPPER(TRIM(a.recipient_uei)) AS uei, SUM(CAST(l.constant_dollars AS DOUBLE)) AS d02_var_usd, COUNT(*) AS d02_cnt
                FROM read_parquet('{_esc(d02_p)}') l
                INNER JOIN read_parquet('{_esc(br_p)}') b ON l.award_identifier = b.generated_unique_award_id
                INNER JOIN (
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{_esc(as_p)}')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_uei FROM read_parquet('{_esc(ac_p)}')
                ) a ON b.generated_unique_award_id = a.generated_unique_award_id
                GROUP BY 1
            ),
            d03_agg AS (
                SELECT UPPER(TRIM(uei)) AS uei, MAX(score) AS d03_score
                FROM read_parquet('{_esc(d03_p)}') WHERE uei IS NOT NULL GROUP BY 1
            ),
            d04_agg AS (
                SELECT
                    ein,
                    MAX(CASE WHEN status_flag LIKE '%MISSING_SINGLE_AUDIT%' THEN score ELSE 0.0 END) AS d04_fac_score,
                    MAX(CASE WHEN status_flag LIKE '%HOURS%' OR status_flag LIKE '%LOE%' THEN score ELSE 0.0 END) AS d04_loe_score
                FROM read_parquet('{_esc(d04_p)}') WHERE ein IS NOT NULL GROUP BY 1
            ),
            d05_agg AS (
                SELECT ein, MAX(score) AS d05_score
                FROM read_parquet('{_esc(d05_p)}') WHERE ein IS NOT NULL GROUP BY 1
            ),
            d10_agg AS (
                SELECT
                    COALESCE(UPPER(TRIM(uei)), ein) AS k,
                    MAX(CASE WHEN status_flag LIKE 'D10A_%' THEN 1.0 ELSE 0.0 END) AS d10a_flag,
                    MAX(CASE WHEN status_flag LIKE 'D10B_%' THEN score ELSE 0.0 END) AS d10b_score
                FROM read_parquet('{_esc(d10_p)}')
                GROUP BY 1
            ),
            tri_agg AS (
                SELECT source_id, MAX(triangle_weight) AS max_tri_weight, COUNT(*) AS tri_count
                FROM read_parquet('{_esc(tri_path)}')
                GROUP BY 1
            ),
            fa_multilat AS (
                SELECT DISTINCT UPPER(TRIM(implementing_partner_name)) AS nm
                FROM read_parquet('{_esc(fa_p)}')
                WHERE implementing_partner_category_name = 'Multilateral'
                  AND implementing_partner_name IS NOT NULL
            )
            SELECT
                u.uei,
                u.canonical_entity_id,
                u.eff_ein,
                u.display_name,
                u.entity_class,
                u.rescued_from_conflict,
                u.country_code,
                u.oblig_nom,
                u.oblig_2026,
                u.eff_outlay_usd,
                u.award_count,
                u.distinct_offices,
                u.distinct_agencies,
                u.valid_contr_usd,
                u.sole_source_usd,
                u.is_sba_8a_anc,
                COALESCE(fac.fac_years, 0) AS fac_years,
                COALESCE(fac.fac_findings, 0) AS fac_findings,
                COALESCE(fac.max_fac_all_agency_sefa, 0.0) AS max_fac_all_agency_sefa,
                COALESCE(irs.irs990_years, 0) AS irs990_years,
                COALESCE(irs.max_990_total_rev, 0.0) AS max_990_total_rev,
                irs.avg_mg_ratio,
                irs.avg_11g_ratio,
                (
                    se.ein IS NOT NULL
                    OR se_par.ein IS NOT NULL
                    OR ex21.sub_nm IS NOT NULL
                    OR sec_nm.sec_nm IS NOT NULL
                    OR REGEXP_MATCHES(UPPER(COALESCE(u.display_name, '')), '(MOODY''?S ANALYTICS|S&P GLOBAL|BLOOMBERG|THOMSON REUTERS|REED ELSEVIER|LEXISNEXIS|MICROSOFT|ORACLE|SALESFORCE|GOOGLE|AMAZON WEB|CARGILL)')
                ) AS is_sec_10k,
                GREATEST(COALESCE(dol.dol_years, 0), COALESCE(dol_par.dol_years, 0)) AS dol_years,
                GREATEST(COALESCE(dol.max_erisa_active, 0.0), COALESCE(dol_par.max_erisa_active, 0.0)) AS max_erisa_active,
                COALESCE(dol.erisa_flag, 0) AS erisa_flag,
                COALESCE(d01.d01_score, 0.0) AS d01_score,
                COALESCE(d02.d02_var_usd, 0.0) AS d02_var_usd,
                COALESCE(d03.d03_score, 0.0) AS d03_score,
                COALESCE(d04.d04_fac_score, 0.0) AS d04_fac_score,
                COALESCE(d04.d04_loe_score, 0.0) AS d04_loe_score,
                COALESCE(d05.d05_score, 0.0) AS d05_score,
                GREATEST(COALESCE(d10u.d10a_flag, 0.0), COALESCE(d10e.d10a_flag, 0.0)) AS d10a_flag,
                GREATEST(COALESCE(d10u.d10b_score, 0.0), COALESCE(d10e.d10b_score, 0.0)) AS d10b_score,
                GREATEST(COALESCE(tu.max_tri_weight, 0.0), COALESCE(te.max_tri_weight, 0.0)) AS max_tri_weight,
                COALESCE(tu.tri_count, 0) + COALESCE(te.tri_count, 0) AS tri_count,
                (fm.nm IS NOT NULL) AS is_fa_multilateral
            FROM universe u
            LEFT JOIN parent_cw pcw ON u.parent_uei = pcw.parent_uei
            LEFT JOIN fac_agg fac ON u.eff_ein = fac.ein
            LEFT JOIN irs_agg irs ON u.eff_ein = irs.ein
            LEFT JOIN sec_eins se ON u.eff_ein = se.ein
            LEFT JOIN sec_eins se_par ON pcw.parent_ein = se_par.ein
            LEFT JOIN sec_ex21_names ex21 ON REGEXP_REPLACE(TRIM(REGEXP_REPLACE(UPPER(COALESCE(u.display_name, '')), '[^A-Z0-9 ]', ' ', 'g')), '\\s+', ' ', 'g') = ex21.sub_nm
            LEFT JOIN sec_parent_names sec_nm ON REGEXP_REPLACE(TRIM(REGEXP_REPLACE(REGEXP_REPLACE(UPPER(COALESCE(u.display_name, '')), '[^A-Z0-9 ]', ' ', 'g'), '\\b(INC|INCORPORATED|LLC|CORP|CORPORATION|LTD|CO|COMPANY|THE)\\b', '', 'g')), '\\s+', ' ', 'g') = sec_nm.sec_nm
            LEFT JOIN dol_agg dol ON u.eff_ein = dol.ein
            LEFT JOIN dol_agg dol_par ON pcw.parent_ein = dol_par.ein
            LEFT JOIN d01_agg d01 ON u.eff_ein = d01.ein
            LEFT JOIN d02_agg d02 ON u.uei = d02.uei
            LEFT JOIN d03_agg d03 ON u.uei = d03.uei
            LEFT JOIN d04_agg d04 ON u.eff_ein = d04.ein
            LEFT JOIN d05_agg d05 ON u.eff_ein = d05.ein
            LEFT JOIN d10_agg d10u ON u.uei = d10u.k
            LEFT JOIN d10_agg d10e ON u.eff_ein = d10e.k
            LEFT JOIN tri_agg tu ON u.uei = tu.source_id
            LEFT JOIN tri_agg te ON u.eff_ein = te.source_id
            LEFT JOIN fa_multilat fm ON UPPER(TRIM(u.display_name)) = fm.nm
            """
        ).fetchall()

        # Optional v1.7b Family F7 (IATI + UN-OCHA FTS Multilateral/Foreign transparency metrics)
        f7_p = leads_dir / "d11_f7_entity_metrics.parquet"
        f7_by_uei: dict[str, tuple[bool, float]] = {}
        if f7_p.exists():
            for u_f7, obs_f7, p_f7 in conn.execute(
                f"SELECT UPPER(TRIM(uei)), f7_observable, f7_p_value FROM read_parquet('{_esc(f7_p)}')"
            ).fetchall():
                if u_f7:
                    f7_by_uei[str(u_f7)] = (bool(obs_f7), float(p_f7))

    # Compute within-archetype empirical upper-tail p-values, CCT family p-values, effective-DOF Fisher,
    # archetype-specific ScrutinyIndex, and per-archetype Benjamini-Hochberg q-values.
    cols = [
        "uei", "canonical_entity_id", "eff_ein", "display_name", "entity_class", "rescued_from_conflict",
        "country_code", "oblig_nom", "oblig_2026", "eff_outlay_usd", "award_count", "distinct_offices",
        "distinct_agencies", "valid_contr_usd", "sole_source_usd", "is_sba_8a_anc", "fac_years",
        "fac_findings", "max_fac_all_agency_sefa", "irs990_years", "max_990_total_rev", "avg_mg_ratio",
        "avg_11g_ratio", "is_sec_10k", "dol_years", "max_erisa_active",
        "erisa_flag", "d01_score", "d02_var_usd", "d03_score", "d04_fac_score", "d04_loe_score",
        "d05_score", "d10a_flag", "d10b_score", "max_tri_weight", "tri_count", "is_fa_multilateral",
    ]
    records = [dict(zip(cols, r, strict=True)) for r in raw_rows]

    # Group indices by entity_class for archetype-stratified ECDF tail p-values and BH-FDR
    by_class: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        by_class.setdefault(str(rec["entity_class"]), []).append(idx)

    def _ecdf_right_tail(values: list[float | None]) -> list[float | None]:
        non_null = [(i, float(v)) for i, v in enumerate(values) if v is not None and not math.isnan(float(v))]
        out: list[float | None] = [None] * len(values)
        n = len(non_null)
        if n == 0:
            return out
        arr = np.array([v for _, v in non_null], dtype=float)
        # Right-tail mid-rank p-value: strictly smaller p for higher anomaly value
        # For exact zeros (no signal), assign neutral p = 0.50 so zeros don't create false surprise
        sorted_desc = np.sort(arr)[::-1]
        for pos, val in non_null:
            if val <= 0.0:
                out[pos] = 0.50
            else:
                gt = int(np.sum(sorted_desc > val))
                eq = int(np.sum(sorted_desc == val))
                rank = gt + 0.5 * eq
                out[pos] = float(min(max((rank + 0.5) / (n + 1.0), 1e-6), 0.50))
        return out

    ranked_rows: list[dict[str, Any]] = []
    for eclass, idxs in by_class.items():
        sub = [records[i] for i in idxs]

        # Derive continuous signal vectors per archetype
        f1_mg11g = [
            (float(r["avg_mg_ratio"] or 0.0) + float(r["avg_11g_ratio"] or 0.0))
            if r["irs990_years"] > 0
            else None
            for r in sub
        ]
        f1_d01 = [float(r["d01_score"]) if r["irs990_years"] > 0 else None for r in sub]
        f1_d05 = [float(r["d05_score"]) if r["irs990_years"] > 0 else None for r in sub]

        f2_fac_gap = [float(r["d04_fac_score"]) if eclass in ("US_501C3", "UNIVERSITY_OR_GOV", "US_OTHER_NONPROFIT") else None for r in sub]
        f2_findings = [
            float(r["fac_findings"]) / max(float(r["fac_years"]), 1.0)
            if r["fac_years"] > 0
            else None
            for r in sub
        ]

        # F3: Sole-source concentration (SBA 8(a)/ANC neutralized!) + d03 + outlay gap
        f3_sole = [
            (float(r["sole_source_usd"]) / float(r["valid_contr_usd"]))
            if (float(r["valid_contr_usd"] or 0.0) >= 1_000_000.0 and not r["is_sba_8a_anc"])
            else 0.0
            for r in sub
        ]
        f3_d03 = [float(r["d03_score"]) for r in sub]

        # F4: DOGE termination variance ratio
        f4_d02 = [
            float(r["d02_var_usd"]) / max(float(r["oblig_2026"]), 1.0)
            for r in sub
        ]

        # F5: ERISA/DOL flag (FOR_PROFIT / DOL filers)
        f5_erisa = [float(r["erisa_flag"]) if r["dol_years"] > 0 else None for r in sub]

        # F6: Topological control (Closed triangles + d10a/b + d04 LOE)
        f6_tri = [float(r["max_tri_weight"]) for r in sub]
        f6_d10 = [float(r["d10a_flag"]) * 10.0 + float(r["d10b_score"]) for r in sub]
        f6_loe = [float(r["d04_loe_score"]) if r["irs990_years"] > 0 else None for r in sub]

        p_f1_a, p_f1_b, p_f1_c = _ecdf_right_tail(f1_mg11g), _ecdf_right_tail(f1_d01), _ecdf_right_tail(f1_d05)
        p_f2_a, p_f2_b = _ecdf_right_tail(f2_fac_gap), _ecdf_right_tail(f2_findings)
        p_f3_a, p_f3_b = _ecdf_right_tail(f3_sole), _ecdf_right_tail(f3_d03)
        p_f4_a = _ecdf_right_tail(f4_d02)
        p_f5_a = _ecdf_right_tail(f5_erisa)
        p_f6_a, p_f6_b, p_f6_c = _ecdf_right_tail(f6_tri), _ecdf_right_tail(f6_d10), _ecdf_right_tail(f6_loe)

        class_p_combs: list[float] = []
        class_rows: list[dict[str, Any]] = []

        for j, r in enumerate(sub):
            fam_p: dict[str, float] = {}
            f1_list = [x for x in (p_f1_a[j], p_f1_b[j], p_f1_c[j]) if x is not None]
            if f1_list:
                fam_p["F1_TAX_990"] = cauchy_combine_pvalues(f1_list)
            f2_list = [x for x in (p_f2_a[j], p_f2_b[j]) if x is not None]
            if f2_list:
                fam_p["F2_AUDIT_FAC"] = cauchy_combine_pvalues(f2_list)
            f3_list = [x for x in (p_f3_a[j], p_f3_b[j]) if x is not None]
            if f3_list:
                fam_p["F3_FED_PROC"] = cauchy_combine_pvalues(f3_list)
            if p_f4_a[j] is not None:
                fam_p["F4_DOGE_VAR"] = float(p_f4_a[j])
            if p_f5_a[j] is not None:
                fam_p["F5_CORP_ERISA"] = float(p_f5_a[j])
            f6_list = [x for x in (p_f6_a[j], p_f6_b[j], p_f6_c[j]) if x is not None]
            if f6_list:
                fam_p["F6_TOPO_CONTROL"] = cauchy_combine_pvalues(f6_list)
            f7_hit = f7_by_uei.get(str(r["uei"]).upper())
            if f7_hit and f7_hit[0]:
                fam_p["F7_IATI_OCHA"] = float(min(max(f7_hit[1], 1e-12), 1.0))

            p_comb, bits_uncap, bits_cap, active_fams = effective_dof_fisher(list(fam_p.values()), b_max=b_max)
            class_p_combs.append(p_comb)

            # Archetype-specific ScrutinyIndex
            d_off = int(r["distinct_offices"] or 0)
            d_ag = int(r["distinct_agencies"] or 0)
            fac_y = int(r["fac_years"] or 0)
            irs_y = int(r["irs990_years"] or 0)
            dol_y = int(r["dol_years"] or 0)
            sec_f = 1.0 if r["is_sec_10k"] else 0.0
            nm_u = str(r["display_name"] or "").upper()
            is_oig_pio = 1.0 if any(tok in nm_u for tok in OIG_GAO_PIOS) else 0.0
            is_multilat = 1.0 if (r["is_fa_multilateral"] or is_oig_pio > 0.0) else 0.0

            if eclass in ("US_501C3", "UNIVERSITY_OR_GOV", "US_OTHER_NONPROFIT"):
                scrutiny = 1.0 * math.log1p(fac_y) + 0.5 * math.log1p(d_off) + 0.5 * math.log1p(irs_y)
            elif eclass == "FOR_PROFIT":
                scrutiny = 2.5 * sec_f + 1.0 * math.log1p(dol_y) + 0.7 * math.log1p(d_off) + 0.5 * math.log1p(fac_y)
            else:
                scrutiny = (
                    1.0 * math.log1p(d_off)
                    + 1.5 * math.log1p(d_ag)
                    + 2.0 * is_multilat
                    + 1.5 * is_oig_pio
                )

            oblig_26 = float(r["oblig_2026"])
            # EnterpriseScale prevents multi-billion national-lab/domestic giants with a small FA slice
            # (e.g. Battelle $58.5M FA slice / multi-billion DOE+990 enterprise) from occupying mid-tier slots!
            enterprise_scale = max(
                oblig_26,
                float(r["max_990_total_rev"] or 0.0),
                float(r["max_fac_all_agency_sefa"] or 0.0),
                float(r["max_erisa_active"] or 0.0) * 150_000.0,
            )
            if enterprise_scale > oblig_26 * 2.0:
                scrutiny += 0.5 * math.log1p(enterprise_scale / max(oblig_26, 1_000_000.0))

            mat_factor = math.log1p(oblig_26 / 1_000_000.0) ** gamma
            # Use capped leaderboard bits (`B_max = 6.0` per family) for diversity in S(i),
            # while keeping `combined_p_value` & `archetype_bh_q_value` strictly uncapped!
            s_score = (bits_cap * mat_factor) / ((1.0 + scrutiny) ** alpha)
            # Require >= 2 active orthogonal families OR strong single-family tail (p < 0.005)
            if active_fams < 2 and p_comb > 0.005:
                s_score *= 0.25

            band = (
                "BAND_GT_500M"
                if enterprise_scale >= 500_000_000.0
                else "BAND_75M_500M"
                if enterprise_scale >= 75_000_000.0
                else "BAND_5M_75M"
                if enterprise_scale >= 5_000_000.0
                else "BAND_1M_5M"
            )
            class_rows.append(
                {
                    "uei": str(r["uei"]),
                    "canonical_entity_id": str(r["canonical_entity_id"]) if r["canonical_entity_id"] else None,
                    "ein": str(r["eff_ein"]) if r["eff_ein"] else None,
                    "display_name": str(r["display_name"] or r["uei"]),
                    "entity_class": eclass,
                    "rescued_from_conflict": bool(r["rescued_from_conflict"]),
                    "country_code": str(r["country_code"] or "UNK"),
                    "magnitude_band": band,
                    "oblig_nominal_usd": round(float(r["oblig_nom"]), 2),
                    "oblig_const_2026_usd": round(oblig_26, 2),
                    "enterprise_scale_usd": round(enterprise_scale, 2),
                    "distinct_offices": d_off,
                    "fac_years": fac_y,
                    "irs990_years": irs_y,
                    "dol_years": dol_y,
                    "is_sec_10k": bool(r["is_sec_10k"]),
                    "is_sba_8a_anc": bool(r["is_sba_8a_anc"]),
                    "scrutiny_index": round(scrutiny, 4),
                    "orthogonal_families_observed": len(fam_p),
                    "orthogonal_families_active": active_fams,
                    "combined_p_value": round(p_comb, 10),
                    "calibrated_surprise_bits": round(bits_uncap, 4),
                    "s_score": round(s_score, 4),
                    "family_pvalues_json": json.dumps({k: round(v, 6) for k, v in fam_p.items()}),
                }
            )

        q_vals = benjamini_hochberg_q(np.array(class_p_combs, dtype=float))
        for j, row in enumerate(class_rows):
            row["archetype_bh_q_value"] = round(float(q_vals[j]), 6)
        ranked_rows.extend(class_rows)

    rank_schema = pa.schema(
        [
            ("uei", pa.string()),
            ("canonical_entity_id", pa.string()),
            ("ein", pa.string()),
            ("display_name", pa.string()),
            ("entity_class", pa.string()),
            ("rescued_from_conflict", pa.bool_()),
            ("country_code", pa.string()),
            ("magnitude_band", pa.string()),
            ("oblig_nominal_usd", pa.float64()),
            ("oblig_const_2026_usd", pa.float64()),
            ("enterprise_scale_usd", pa.float64()),
            ("distinct_offices", pa.int32()),
            ("fac_years", pa.int32()),
            ("irs990_years", pa.int32()),
            ("dol_years", pa.int32()),
            ("is_sec_10k", pa.bool_()),
            ("is_sba_8a_anc", pa.bool_()),
            ("scrutiny_index", pa.float64()),
            ("orthogonal_families_observed", pa.int32()),
            ("orthogonal_families_active", pa.int32()),
            ("combined_p_value", pa.float64()),
            ("calibrated_surprise_bits", pa.float64()),
            ("s_score", pa.float64()),
            ("archetype_bh_q_value", pa.float64()),
            ("family_pvalues_json", pa.string()),
        ]
    )
    tbl = pa.Table.from_pylist(ranked_rows, schema=rank_schema)
    dst = leads_dir / "entity_surprise_rankings.parquet"
    write_arrow_sorted_zstd_parquet(
        tbl,
        dest_path=dst,
        order_by="entity_class, s_score DESC, archetype_bh_q_value ASC",
    )

    # Summary preview per major archetype
    top_by_class: dict[str, list[dict[str, Any]]] = {}
    for cls in ("US_501C3", "FOR_PROFIT", "FOREIGN_OR_MULTILATERAL"):
        sub_c = sorted([r for r in ranked_rows if r["entity_class"] == cls], key=lambda x: -x["s_score"])
        top_by_class[cls] = [
            {
                "display_name": x["display_name"],
                "uei": x["uei"],
                "ein": x["ein"],
                "band": x["magnitude_band"],
                "oblig_2026_m": round(x["oblig_const_2026_usd"] / 1e6, 2),
                "scrutiny": x["scrutiny_index"],
                "active_fams": x["orthogonal_families_active"],
                "bits": x["calibrated_surprise_bits"],
                "s_score": x["s_score"],
                "bh_q": x["archetype_bh_q_value"],
            }
            for x in sub_c[:10]
        ]

    return {
        "scored_entities_total": len(ranked_rows),
        "rescued_conflict_entities": sum(1 for r in ranked_rows if r["rescued_from_conflict"]),
        "rankings_path": str(dst),
        "triangles_summary": {
            "total": tri_report["total_closed_triangles"],
            "by_motif": tri_report["by_motif"],
            "path": tri_report["output_path"],
        },
        "top_10_by_archetype": top_by_class,
    }


if __name__ == "__main__":
    print(json.dumps(compute_wide_net_surprise_rankings(), indent=2))
