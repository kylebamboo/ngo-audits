"""Detector d10: Co-Located Twin-Shell Hybrids, Same-Roof FSRS Sub-Award Loops & Undisclosed Vendor Officers.

Three deterministic zero-token arms screened strictly on non-RA physical HQ clusters
(`cluster_address_type = 'PHYSICAL_HQ_CLUSTER'`) and state-matched for-profit vendors:

  1. `d10a_c3_forprofit_twin_shell`:
     Physical HQ clusters hosting BOTH a `US_501C3` and a `FOR_PROFIT` (`>= $25M` combined
     USAspending inflows, e.g. `44 FARNSWORTH ST` `$6.14B`), auditing whether `Schedule R`
     discloses the co-located corporate twin and whether `Part VII-B`, `Schedule L`, or
     same-roof `FSRS` sub-awards cross between them.

  2. `d10b_same_roof_subaward_loop`:
     `FSRS` sub-awards (`unified_subawards.parquet`) where `prime_uei` and `subawardee_uei`
     (bridged via `DUNS -> UEI`) reside at the exact same non-RA physical street/suite
     (`s1.uei <> s2.uei`, excluding `REDACTED_AGGREGATE_BUCKET`), computing each prime's
     `same_roof_subaward_usd` and `same_roof_subaward_share` of total FSRS pass-throughs.

  3. `d10c_undisclosed_vendor_officer_or_new_llc`:
     Form 990 `Part VII-B` (`>$100k`) payments to for-profit state-registered vendors
     (`NOT IN irs_eo_bmf` — strictly filtering out benign 501(c)(3) hospital/university
     trustee interlocks like Thomas Jefferson University `23-1352294`) where EITHER:
       - A paying NGO `Part VII-A` officer/trustee matches a state-registered vendor
         officer/principal with `$0` disclosed on `Schedule L`, OR
       - Vendor `formed_date` falls within `0 <= days <= 365` before `tax_period_end`
         (and the vendor is not disclosed as a `Schedule R` affiliate).

Fail-closed validation gate (`PERMUTATION_NULL`):
  - Permutes physical address assignments across active SAM UEIs (`200x` stratified draws)
    to test whether observed co-located hybrid clusters (`d10a`) + same-roof FSRS loops
    (`d10b`) exceed random geographic co-location at `enrichment >= 5.0x` and `FDR < 0.05`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet
from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


class CoLocatedHybridsAndVendorDetector(DetectorPlugin):
    """Fail-closed d10 detector across SAM physical HQ clusters, FSRS sub-awards, and state officers."""

    detector_id = "d10_co_located_hybrids_and_vendor_self_dealing"
    description = (
        "Co-located US_501C3 + FOR_PROFIT twin shells (d10a), same-roof FSRS sub-award loops (d10b), "
        "and undisclosed for-profit vendor officer / new-LLC $100k+ payouts (d10c)."
    )

    def __init__(
        self,
        parquet_root: Path = PARQUET_DIR,
        *,
        min_hybrid_oblig_usd: float = 25_000_000.0,
        min_same_roof_subaward_usd: float = 1_000_000.0,
        n_permutations: int = 200,
        seed: int = 20261225,
    ) -> None:
        self.parquet_root = parquet_root
        self.min_hybrid_oblig_usd = min_hybrid_oblig_usd
        self.min_same_roof_subaward_usd = min_same_roof_subaward_usd
        self.n_permutations = n_permutations
        self.seed = seed

    def _run_d10a_hybrids(self, conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        sam_p = self.parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
        cl_p = self.parquet_root / "sam_public_v2" / "sam_shared_address_clusters.parquet"
        if not (sam_p.exists() and cl_p.exists()):
            return []

        sr_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
        p7b_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
        sl_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_l.parquet"))
        dom_sr = self.parquet_root / "domestic_cohort" / "irs990_schedules_r.parquet"
        dom_p7b = self.parquet_root / "domestic_cohort" / "irs990_schedules_part7b.parquet"
        dom_sl = self.parquet_root / "domestic_cohort" / "irs990_schedules_l.parquet"
        if dom_sr.exists():
            sr_files.append(dom_sr)
        if dom_p7b.exists():
            p7b_files.append(dom_p7b)
        if dom_sl.exists():
            sl_files.append(dom_sl)

        rows = conn.execute(
            f"""
            SELECT
                phy_addr_norm,
                distinct_uei_count,
                distinct_legal_name_count,
                cluster_total_oblig_usd,
                entity_classes,
                member_ueis_and_names
            FROM read_parquet('{_esc(cl_p)}')
            WHERE cluster_address_type = 'PHYSICAL_HQ_CLUSTER'
              AND entity_classes LIKE '%US_501C3%'
              AND entity_classes LIKE '%FOR_PROFIT%'
              AND cluster_total_oblig_usd >= ?
            ORDER BY cluster_total_oblig_usd DESC
            """,
            [self.min_hybrid_oblig_usd],
        ).fetchall()

        leads: list[dict[str, Any]] = []
        for addr, uei_cnt, name_cnt, oblig_usd, classes, members_str in rows:
            members = conn.execute(
                f"""
                SELECT uei, canonical_entity_id, crosswalk_ein, entity_class, legal_name, legal_name_norm
                FROM read_parquet('{_esc(sam_p)}')
                WHERE phy_addr_norm = ?
                """,
                [addr],
            ).fetchall()
            c3_eins = sorted({str(m[2]) for m in members if m[3] == "US_501C3" and m[2]})
            fp_norms = sorted({str(m[5]) for m in members if m[3] == "FOR_PROFIT" and m[5]})
            fp_ueis = sorted({str(m[0]) for m in members if m[3] == "FOR_PROFIT" and m[0]})
            c3_ueis = sorted({str(m[0]) for m in members if m[3] == "US_501C3" and m[0]})

            sched_r_disclosed = False
            cross_p7b_usd = 0.0
            cross_sl_usd = 0.0
            if c3_eins and fp_norms:
                ein_placeholders = ", ".join(["?"] * len(c3_eins))
                if sr_files:
                    sr_paths = ", ".join(f"'{_esc(p)}'" for p in sr_files)
                    sr_hits = conn.execute(
                        f"""
                        SELECT COUNT(*)
                        FROM read_parquet([{sr_paths}], union_by_name=true)
                        WHERE ein IN ({ein_placeholders})
                          AND related_org_name IS NOT NULL
                        """,
                        c3_eins,
                    ).fetchone()[0]
                    # Check if any Schedule R related_org_name shares first token of any co-located FOR_PROFIT
                    if sr_hits:
                        sr_names = [
                            str(r[0]).upper()
                            for r in conn.execute(
                                f"SELECT DISTINCT related_org_name FROM read_parquet([{sr_paths}], union_by_name=true) WHERE ein IN ({ein_placeholders})",
                                c3_eins,
                            ).fetchall()
                            if r[0]
                        ]
                        for fn in fp_norms:
                            tok = fn.split()[0]
                            if len(tok) >= 4 and any(tok in sn for sn in sr_names):
                                sched_r_disclosed = True
                if p7b_files:
                    p7b_paths = ", ".join(f"'{_esc(p)}'" for p in p7b_files)
                    for fn in fp_norms:
                        tok = fn.split()[0]
                        if len(tok) >= 4:
                            val = conn.execute(
                                f"""
                                SELECT COALESCE(SUM(compensation_amt), 0.0)
                                FROM read_parquet([{p7b_paths}], union_by_name=true)
                                WHERE ein IN ({ein_placeholders})
                                  AND UPPER(COALESCE(contractor_name, '')) LIKE ?
                                """,
                                [*c3_eins, f"%{tok}%"],
                            ).fetchone()[0]
                            cross_p7b_usd += float(val or 0.0)
                if sl_files:
                    sl_paths = ", ".join(f"'{_esc(p)}'" for p in sl_files)
                    for fn in fp_norms:
                        tok = fn.split()[0]
                        if len(tok) >= 4:
                            val = conn.execute(
                                f"""
                                SELECT COALESCE(SUM(COALESCE(transaction_amount, balance_due_amount, 0.0)), 0.0)
                                FROM read_parquet([{sl_paths}], union_by_name=true)
                                WHERE ein IN ({ein_placeholders})
                                  AND UPPER(COALESCE(interested_person, '')) LIKE ?
                                """,
                                [*c3_eins, f"%{tok}%"],
                            ).fetchone()[0]
                            cross_sl_usd += float(val or 0.0)

            # v1.8 Code-as-Memory: stratify Active Hybrid Bridges vs Dormant Legacy Affiliates
            c3_recent_rev_usd = 0.0
            core_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_core.parquet"))
            if c3_eins and core_files:
                core_paths = ", ".join(f"'{_esc(p)}'" for p in core_files)
                ein_placeholders = ", ".join("?" for _ in c3_eins)
                rev_val = conn.execute(
                    f"""
                    SELECT COALESCE(MAX(total_revenue), 0.0)
                    FROM read_parquet([{core_paths}], union_by_name=true)
                    WHERE ein IN ({ein_placeholders}) AND tax_year >= 2022
                    """,
                    c3_eins,
                ).fetchone()[0]
                c3_recent_rev_usd = float(rev_val or 0.0)

            cross_total = cross_p7b_usd + cross_sl_usd
            has_suite_or_unit = bool(
                re.search(r"\b(?:STE|SUITE|FL|FLOOR|OFC|OFFICE|RM|ROOM|UNIT|APT)\b", str(addr or ""), re.IGNORECASE)
            )
            is_dormant_legacy = bool(cross_total == 0.0 and c3_recent_rev_usd < 50_000.0 and len(c3_eins) > 0)
            is_multi_tenant_tower = bool(
                not is_dormant_legacy
                and cross_total == 0.0
                and not sched_r_disclosed
                and not has_suite_or_unit
            )
            if is_dormant_legacy:
                d10a_tier = "DORMANT_LEGACY_AFFILIATE"
            elif is_multi_tenant_tower:
                d10a_tier = "MULTI_TENANT_OFFICE_TOWER"
            else:
                d10a_tier = "ACTIVE_HYBRID_BRIDGE"
            raw_score = float(oblig_usd or 0.0) / 1e6
            adj_score = round(raw_score * (0.1 if (is_dormant_legacy or is_multi_tenant_tower) else 1.0), 3)

            status_flag = (
                "D10A_UNDISCLOSED_C3_FORPROFIT_TWIN_SHELL"
                if not sched_r_disclosed
                else "D10A_DISCLOSED_C3_FORPROFIT_HYBRID_HQ"
            )
            primary_c3 = next((m for m in members if m[3] == "US_501C3"), members[0])
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": str(primary_c3[1]) if primary_c3[1] else None,
                    "ein": c3_eins[0] if c3_eins else None,
                    "uei": c3_ueis[0] if c3_ueis else (fp_ueis[0] if fp_ueis else None),
                    "award_identifier": f"D10A_HYBRID:{addr}",
                    "fiscal_year": None,
                    "constant_dollars": round(float(oblig_usd or 0.0), 2),
                    "score": adj_score,
                    "status_flag": status_flag,
                    "evidence_json": json.dumps(
                        {
                            "arm": "d10a_c3_forprofit_twin_shell",
                            "d10a_tier": d10a_tier,
                            "c3_recent_rev_2022_plus_usd": round(c3_recent_rev_usd, 2),
                            "phy_addr_norm": addr,
                            "distinct_uei_count": int(uei_cnt),
                            "distinct_legal_name_count": int(name_cnt),
                            "entity_classes": classes,
                            "c3_eins": c3_eins,
                            "c3_ueis": c3_ueis,
                            "forprofit_ueis": fp_ueis,
                            "forprofit_names_norm": fp_norms,
                            "schedule_r_disclosed_twin": sched_r_disclosed,
                            "cross_boundary_part7b_usd": round(cross_p7b_usd, 2),
                            "cross_boundary_schedule_l_usd": round(cross_sl_usd, 2),
                            "members": members_str[:400],
                        }
                    ),
                }
            )
        return leads

    def _run_d10b_same_roof_subawards(self, conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        sam_p = self.parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
        cl_p = self.parquet_root / "sam_public_v2" / "sam_shared_address_clusters.parquet"
        sub_p = self.parquet_root / "normalized" / "unified_subawards.parquet"
        cw_p = self.parquet_root / "normalized" / "entity_crosswalk.parquet"
        as_p = self.parquet_root / "normalized" / "awards_standalone.parquet"
        ac_p = self.parquet_root / "normalized" / "awards_child_orders.parquet"
        if not all(p.exists() for p in (sam_p, cl_p, sub_p, cw_p, as_p, ac_p)):
            return []

        rows = conn.execute(
            f"""
            WITH prime_ueis AS (
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(as_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                UNION ALL
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(ac_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
            ),
            duns_to_uei AS (
                SELECT DISTINCT
                    LPAD(REGEXP_REPLACE(duns, '[^0-9]', '', 'g'), 9, '0') AS duns9,
                    UPPER(TRIM(uei)) AS uei
                FROM read_parquet('{_esc(cw_p)}')
                WHERE duns IS NOT NULL AND uei IS NOT NULL AND TRIM(uei) <> ''
            ),
            fsrs_resolved AS (
                SELECT
                    p.prime_uei,
                    COALESCE(
                        CASE WHEN LENGTH(TRIM(u.subawardee_uei_or_duns)) = 12 THEN UPPER(TRIM(u.subawardee_uei_or_duns)) END,
                        d.uei
                    ) AS sub_uei,
                    CAST(u.subaward_amount_nominal AS DOUBLE) AS sub_amt,
                    CAST(u.subaward_amount_const_2026 AS DOUBLE) AS sub_amt_const
                FROM read_parquet('{_esc(sub_p)}') u
                INNER JOIN prime_ueis p ON u.prime_award_unique_key = p.generated_unique_award_id
                LEFT JOIN duns_to_uei d
                  ON LPAD(REGEXP_REPLACE(COALESCE(u.subawardee_uei_or_duns, ''), '[^0-9]', '', 'g'), 9, '0') = d.duns9
                WHERE u.source_ledger = 'FSRS'
            ),
            prime_totals AS (
                SELECT prime_uei, SUM(sub_amt) AS prime_total_fsrs_usd, COUNT(*) AS prime_total_txns
                FROM fsrs_resolved
                GROUP BY 1
            ),
            valid_hq_clusters AS (
                SELECT phy_addr_norm
                FROM read_parquet('{_esc(cl_p)}')
                WHERE cluster_address_type = 'PHYSICAL_HQ_CLUSTER'
            )
            SELECT
                s1.phy_addr_norm,
                f.prime_uei,
                ANY_VALUE(s1.canonical_entity_id) AS prime_canon_id,
                ANY_VALUE(s1.crosswalk_ein) AS prime_ein,
                ANY_VALUE(s1.legal_name) AS prime_name,
                ANY_VALUE(s1.entity_class) AS prime_class,
                f.sub_uei,
                ANY_VALUE(s2.crosswalk_ein) AS sub_ein,
                ANY_VALUE(s2.legal_name) AS sub_name,
                ANY_VALUE(s2.entity_class) AS sub_class,
                COUNT(*) AS same_roof_txns,
                ROUND(SUM(f.sub_amt), 2) AS same_roof_usd,
                ROUND(SUM(f.sub_amt_const), 2) AS same_roof_const_usd,
                ROUND(ANY_VALUE(pt.prime_total_fsrs_usd), 2) AS prime_total_fsrs_usd
            FROM fsrs_resolved f
            INNER JOIN read_parquet('{_esc(sam_p)}') s1 ON f.prime_uei = s1.uei
            INNER JOIN read_parquet('{_esc(sam_p)}') s2 ON f.sub_uei = s2.uei
            INNER JOIN valid_hq_clusters vc ON s1.phy_addr_norm = vc.phy_addr_norm
            LEFT JOIN prime_totals pt ON f.prime_uei = pt.prime_uei
            WHERE s1.phy_addr_norm = s2.phy_addr_norm
              AND s1.uei <> s2.uei
              AND s1.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
              AND s2.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
            GROUP BY 1, 2, 7
            HAVING SUM(f.sub_amt) >= ?
            ORDER BY same_roof_usd DESC
            """,
            [self.min_same_roof_subaward_usd],
        ).fetchall()

        # Code-as-Memory rule (distilled from 125 Broad St Fl 9 AVAC <-> IAVI 0/3 BENIGN_ACCOUNTING):
        # Pre-fetch prime direct obligations, Part VII-A shared officers, and FAC findings to suppress
        # benign <2% US_501C3 <-> US_501C3 consortium co-locations with zero officer interlocks & zero findings.
        prime_oblig_by_uei: dict[str, float] = {}
        for u, tot_o in conn.execute(
            f"""
            SELECT UPPER(TRIM(recipient_uei)), SUM(CAST(net_obligated AS DOUBLE))
            FROM (
                SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(as_p)}')
                UNION ALL
                SELECT recipient_uei, net_obligated FROM read_parquet('{_esc(ac_p)}')
            )
            WHERE recipient_uei IS NOT NULL GROUP BY 1
            """
        ).fetchall():
            prime_oblig_by_uei[str(u)] = float(tot_o or 0.0)

        p7a_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
        fac_p = self.parquet_root / "fac" / "fac_single_audits.parquet"

        leads: list[dict[str, Any]] = []
        for r in rows:
            addr, p_uei, p_cid, p_ein, p_nm, p_cls, s_uei, s_ein, s_nm, s_cls, txns, sr_usd, sr_const, p_tot = r
            share = float(sr_usd) / float(p_tot) if p_tot and float(p_tot) > 0 else 0.0
            prime_inflow = prime_oblig_by_uei.get(str(p_uei).upper(), 0.0)
            sub_inflow = prime_oblig_by_uei.get(str(s_uei).upper(), 0.0)
            combined_inflow = prime_inflow + sub_inflow
            inflow_share = float(sr_usd) / combined_inflow if combined_inflow > 0 else 1.0

            if p_cls == "US_501C3" and s_cls == "US_501C3" and p_ein and s_ein and inflow_share < 0.02:
                shared_paid_off = 0
                if p7a_files:
                    p7a_sql = ", ".join(f"'{_esc(p)}'" for p in p7a_files)
                    shared_paid_off = int(
                        conn.execute(
                            f"""
                            WITH a AS (
                                SELECT DISTINCT person_name_norm
                                FROM read_parquet([{p7a_sql}], union_by_name=true)
                                WHERE ein = ? AND person_name_norm IS NOT NULL AND COALESCE(reportable_comp_org, 0.0) > 0
                            ),
                            b AS (
                                SELECT DISTINCT person_name_norm
                                FROM read_parquet([{p7a_sql}], union_by_name=true)
                                WHERE ein = ? AND person_name_norm IS NOT NULL AND COALESCE(reportable_comp_org, 0.0) > 0
                            )
                            SELECT COUNT(*) FROM a INNER JOIN b ON a.person_name_norm = b.person_name_norm
                            """,
                            [str(p_ein), str(s_ein)],
                        ).fetchone()[0]
                    )
                fac_findings = 0
                if fac_p.exists():
                    fac_findings = int(
                        conn.execute(
                            f"""
                            SELECT COALESCE(SUM(CASE WHEN TRY_CAST(findings_count_raw AS INTEGER) > 0 THEN TRY_CAST(findings_count_raw AS INTEGER) ELSE 0 END), 0)
                            FROM read_parquet('{_esc(fac_p)}')
                            WHERE auditee_ein IN (?, ?) AND audit_year >= 2018
                            """,
                            [str(p_ein), str(s_ein)],
                        ).fetchone()[0]
                    )
                if shared_paid_off == 0 and fac_findings == 0:
                    continue
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": str(p_cid) if p_cid else None,
                    "ein": str(p_ein) if p_ein else None,
                    "uei": str(p_uei),
                    "award_identifier": f"D10B_SAME_ROOF:{p_uei}->{s_uei}",
                    "fiscal_year": None,
                    "constant_dollars": float(sr_const or sr_usd or 0.0),
                    "score": round(share * 100.0, 2),
                    "status_flag": "D10B_SAME_ROOF_FSRS_SUBAWARD_LOOP",
                    "evidence_json": json.dumps(
                        {
                            "arm": "d10b_same_roof_subaward_loop",
                            "phy_addr_norm": addr,
                            "prime_uei": p_uei,
                            "prime_name": p_nm,
                            "prime_class": p_cls,
                            "subawardee_uei": s_uei,
                            "subawardee_name": s_nm,
                            "subawardee_class": s_cls,
                            "same_roof_txns": int(txns),
                            "same_roof_subaward_usd": float(sr_usd),
                            "same_roof_subaward_const_2026_usd": float(sr_const or sr_usd or 0.0),
                            "prime_total_fsrs_usd": float(p_tot or 0.0),
                            "same_roof_subaward_share": round(share, 4),
                        }
                    ),
                }
            )
        return leads

    def _run_d10c_forprofit_vendor_officers_and_new_llcs(self, conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        st_ent_p = self.parquet_root / "state_registries" / "state_entities.parquet"
        st_off_p = self.parquet_root / "state_registries" / "state_entity_officers.parquet"
        bmf_p = self.parquet_root / "irs_eo_bmf.parquet"
        if not st_ent_p.exists():
            return []

        p7b_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_part7b.parquet"))
        p7a_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_part7.parquet"))
        sl_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_l.parquet"))
        sr_files = sorted((self.parquet_root / "irs990").glob("year=*/irs990_schedules_r.parquet"))
        for sub_name, bucket in (
            ("irs990_schedules_part7b.parquet", p7b_files),
            ("irs990_schedules_part7.parquet", p7a_files),
            ("irs990_schedules_l.parquet", sl_files),
            ("irs990_schedules_r.parquet", sr_files),
        ):
            dp = self.parquet_root / "domestic_cohort" / sub_name
            if dp.exists():
                bucket.append(dp)
        if not p7b_files:
            return []

        p7b_sql = ", ".join(f"'{_esc(p)}'" for p in p7b_files)
        bmf_norm_cte = (
            f"""
            bmf_exempt_names AS (
                SELECT DISTINCT
                    REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(org_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                    )), '\\s+', ' ', 'g') AS exempt_name_norm
                FROM read_parquet('{_esc(bmf_p)}')
                WHERE org_name IS NOT NULL
            )
            """
            if bmf_p.exists()
            else "bmf_exempt_names AS (SELECT CAST(NULL AS VARCHAR) AS exempt_name_norm WHERE 1 = 0)"
        )

        sl_eins_cte = (
            f"""
            sl_disclosed AS (
                SELECT DISTINCT ein
                FROM read_parquet([{', '.join(f"'{_esc(p)}'" for p in sl_files)}], union_by_name=true)
                WHERE COALESCE(transaction_amount, balance_due_amount, 0.0) > 0
            )
            """
            if sl_files
            else "sl_disclosed AS (SELECT CAST(NULL AS VARCHAR) AS ein WHERE 1 = 0)"
        )

        sr_links_cte = (
            f"""
            sr_affiliates AS (
                SELECT DISTINCT
                    ein,
                    REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(related_org_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                    )), '\\s+', ' ', 'g') AS aff_norm
                FROM read_parquet([{', '.join(f"'{_esc(p)}'" for p in sr_files)}], union_by_name=true)
                WHERE related_org_name IS NOT NULL
            )
            """
            if sr_files
            else "sr_affiliates AS (SELECT CAST(NULL AS VARCHAR) AS ein, CAST(NULL AS VARCHAR) AS aff_norm WHERE 1 = 0)"
        )

        leads: list[dict[str, Any]] = []

        # Sub-arm 1: Part VII-A officer matches state corporate officer of a FOR-PROFIT Part VII-B vendor with $0 Schedule L
        if p7a_files and st_off_p.exists():
            p7a_sql = ", ".join(f"'{_esc(p)}'" for p in p7a_files)
            off_rows = conn.execute(
                f"""
                WITH {bmf_norm_cte}, {sl_eins_cte}, {sr_links_cte},
                p7b AS (
                    SELECT
                        ein,
                        contractor_name,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                            REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                            '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                        )), '\\s+', ' ', 'g') AS cname_norm,
                        SUM(COALESCE(compensation_amt, 0.0)) AS total_paid_usd,
                        MAX(tax_year) AS max_tax_year
                    FROM read_parquet([{p7b_sql}], union_by_name=true)
                    GROUP BY 1, 2, 3
                    HAVING SUM(COALESCE(compensation_amt, 0.0)) >= 100000.0
                ),
                p7a AS (
                    SELECT DISTINCT
                        ein,
                        REGEXP_REPLACE(TRIM(REGEXP_REPLACE(UPPER(COALESCE(person_name, '')), '[^A-Z0-9 ]', ' ', 'g')), '\\s+', ' ', 'g') AS officer_norm,
                        ANY_VALUE(person_name) AS ngo_officer_name,
                        ANY_VALUE(title) AS ngo_title
                    FROM read_parquet([{p7a_sql}], union_by_name=true)
                    WHERE person_name IS NOT NULL AND LENGTH(TRIM(person_name)) >= 5
                    GROUP BY 1, 2
                )
                SELECT
                    p.ein,
                    p.contractor_name,
                    ROUND(p.total_paid_usd, 2) AS total_paid_usd,
                    p.max_tax_year,
                    o.state,
                    o.entity_id,
                    o.role,
                    o.person_or_agent_name,
                    a.ngo_officer_name,
                    a.ngo_title
                FROM p7b p
                INNER JOIN read_parquet('{_esc(st_off_p)}') o ON p.cname_norm = o.entity_name_norm
                INNER JOIN p7a a ON p.ein = a.ein AND o.person_or_agent_name_norm = a.officer_norm
                LEFT JOIN bmf_exempt_names b ON p.cname_norm = b.exempt_name_norm
                LEFT JOIN sl_disclosed sl ON p.ein = sl.ein
                LEFT JOIN sr_affiliates sr ON p.ein = sr.ein AND p.cname_norm = sr.aff_norm
                WHERE b.exempt_name_norm IS NULL
                  AND sl.ein IS NULL
                  AND sr.aff_norm IS NULL
                  AND NOT REGEXP_MATCHES(UPPER(p.contractor_name), '(UNIVERSITY|HOSPITAL|MEDICAL CENTER|COLLEGE|HEALTH SYSTEM|FOUNDATION)')
                ORDER BY 3 DESC
                """
            ).fetchall()
            for r in off_rows:
                ein, cname, paid, yr, st, eid, role, so_nm, ngo_nm, ngo_title = r
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": None,
                        "ein": str(ein),
                        "uei": None,
                        "award_identifier": f"D10C_OFFICER:{ein}:{st}:{eid}",
                        "fiscal_year": int(yr) if yr else None,
                        "constant_dollars": float(paid),
                        "score": round(float(paid) / 100_000.0, 2),
                        "status_flag": "D10C_UNDISCLOSED_FORPROFIT_VENDOR_OFFICER",
                        "evidence_json": json.dumps(
                            {
                                "arm": "d10c_undisclosed_vendor_officer_or_new_llc",
                                "sub_signal": "UNDISCLOSED_VENDOR_OFFICER_OVERLAP",
                                "paying_ngo_ein": ein,
                                "vendor_name": cname,
                                "state": st,
                                "state_entity_id": eid,
                                "vendor_officer_role": role,
                                "vendor_officer_name": so_nm,
                                "ngo_officer_name": ngo_nm,
                                "ngo_officer_title": ngo_title,
                                "schedule_l_disclosed": False,
                                "total_paid_usd": float(paid),
                            }
                        ),
                    }
                )

        # Sub-arm 2: Rapid <=365-day newly formed DOMESTIC captive for-profit LLC/corp receiving >=$100k
        # Guards:
        #   - Exclude FOREIGN qualifications (foreign registration date != original incorporation date)
        #   - Exclude multi-NGO national vendors (require <= 2 distinct paying NGOs across full Part VII-B lake)
        #   - Exclude SEC-listed public companies (`sec_cik_ein_index.parquet`)
        sec_p = self.parquet_root / "sec_edgar" / "sec_cik_ein_index.parquet"
        sec_norm_cte = (
            f"sec_public_names AS (SELECT DISTINCT entity_name_norm FROM read_parquet('{_esc(sec_p)}') WHERE entity_name_norm IS NOT NULL)"
            if sec_p.exists()
            else "sec_public_names AS (SELECT CAST(NULL AS VARCHAR) AS entity_name_norm WHERE 1 = 0)"
        )
        new_llc_rows = conn.execute(
            f"""
            WITH {bmf_norm_cte}, {sr_links_cte}, {sec_norm_cte},
            p7b_vendor_breadth AS (
                SELECT
                    REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                    )), '\\s+', ' ', 'g') AS cname_norm,
                    COUNT(DISTINCT ein) AS paying_ngo_count
                FROM read_parquet([{p7b_sql}], union_by_name=true)
                GROUP BY 1
            ),
            p7b_first AS (
                SELECT
                    ein,
                    contractor_name,
                    REGEXP_REPLACE(TRIM(REGEXP_REPLACE(
                        REGEXP_REPLACE(UPPER(COALESCE(contractor_name, '')), '[^A-Z0-9 ]', ' ', 'g'),
                        '\\b(INC|INCORPORATED|LLC|L L C|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|LP|LLP|PLLC|PC|PA|THE)\\b', '', 'g'
                    )), '\\s+', ' ', 'g') AS cname_norm,
                    UPPER(TRIM(COALESCE(contractor_state, ''))) AS cstate,
                    MIN(TRY_CAST(tax_period_end AS DATE)) AS first_tax_period_end,
                    MIN(tax_year) AS first_tax_year,
                    SUM(COALESCE(compensation_amt, 0.0)) AS total_paid_usd
                FROM read_parquet([{p7b_sql}], union_by_name=true)
                WHERE compensation_amt >= 100000.0
                GROUP BY 1, 2, 3, 4
            ),
            st_parsed AS (
                SELECT
                    state,
                    entity_id,
                    entity_name,
                    entity_name_norm,
                    entity_type,
                    jurisdiction,
                    TRY_CAST(LEFT(formed_date, 10) AS DATE) AS formed_dt
                FROM read_parquet('{_esc(st_ent_p)}')
                WHERE formed_date IS NOT NULL AND TRIM(formed_date) <> ''
            )
            SELECT
                p.ein,
                p.contractor_name,
                ROUND(p.total_paid_usd, 2) AS total_paid_usd,
                p.first_tax_year,
                CAST(p.first_tax_period_end AS VARCHAR) AS first_tpe,
                s.state,
                s.entity_id,
                s.entity_name,
                s.entity_type,
                CAST(s.formed_dt AS VARCHAR) AS formed_dt,
                DATEDIFF('day', s.formed_dt, p.first_tax_period_end) AS days_to_first_payout
            FROM p7b_first p
            INNER JOIN st_parsed s
              ON p.cname_norm = s.entity_name_norm
             AND (p.cstate = '' OR p.cstate = s.state)
            INNER JOIN p7b_vendor_breadth vb ON p.cname_norm = vb.cname_norm
            LEFT JOIN bmf_exempt_names b ON p.cname_norm = b.exempt_name_norm
            LEFT JOIN sr_affiliates sr ON p.ein = sr.ein AND p.cname_norm = sr.aff_norm
            LEFT JOIN sec_public_names sp ON p.cname_norm = sp.entity_name_norm
            WHERE b.exempt_name_norm IS NULL
              AND sr.aff_norm IS NULL
              AND sp.entity_name_norm IS NULL
              AND vb.paying_ngo_count <= 2
              AND s.formed_dt IS NOT NULL
              AND p.first_tax_period_end IS NOT NULL
              AND DATEDIFF('day', s.formed_dt, p.first_tax_period_end) BETWEEN 0 AND 365
              AND NOT REGEXP_MATCHES(UPPER(COALESCE(s.entity_type, '')), '(FOREIGN|NONPROFIT|NOT-FOR-PROFIT|CHARITABLE)')
              AND (s.jurisdiction IS NULL OR UPPER(TRIM(s.jurisdiction)) IN ('', s.state, 'NEW YORK', 'PENNSYLVANIA', 'COLORADO', 'CONNECTICUT', 'OREGON', 'TEXAS'))
              AND NOT REGEXP_MATCHES(UPPER(p.contractor_name), '(UNIVERSITY|HOSPITAL|MEDICAL CENTER|COLLEGE|FOUNDATION)')
            ORDER BY 3 DESC
            LIMIT 50
            """
        ).fetchall()

        for r in new_llc_rows:
            ein, cname, paid, yr, tpe, st, eid, ename, etype, fdt, days = r
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": None,
                    "ein": str(ein),
                    "uei": None,
                    "award_identifier": f"D10C_NEW_LLC:{ein}:{st}:{eid}",
                    "fiscal_year": int(yr) if yr else None,
                    "constant_dollars": float(paid),
                    "score": round(float(paid) / max(float(days or 1), 1.0), 2),
                    "status_flag": "D10C_NEW_FORPROFIT_LLC_RAPID_100K_PAYOUT",
                    "evidence_json": json.dumps(
                        {
                            "arm": "d10c_undisclosed_vendor_officer_or_new_llc",
                            "sub_signal": "NEW_LLC_RAPID_100K_PAYOUT",
                            "paying_ngo_ein": ein,
                            "vendor_name": cname,
                            "state": st,
                            "state_entity_id": eid,
                            "state_entity_name": ename,
                            "state_entity_type": etype,
                            "formed_date": fdt,
                            "first_tax_period_end": tpe,
                            "days_from_formation_to_tax_period_end": int(days),
                            "total_paid_usd": float(paid),
                        }
                    ),
                }
            )

        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        all_leads: list[dict[str, Any]] = []
        all_leads.extend(self._run_d10a_hybrids(duckdb_conn))
        all_leads.extend(self._run_d10b_same_roof_subawards(duckdb_conn))
        all_leads.extend(self._run_d10c_forprofit_vendor_officers_and_new_llcs(duckdb_conn))
        if not all_leads:
            return empty_leads_table()
        return pa.Table.from_pylist(all_leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x geographic address permutation null across active SAM UEIs for co-located hybrids & same-roof loops."""
        live_tbl = self.run(duckdb_conn)
        live_rows = live_tbl.to_pylist()
        d10a_hits = [r for r in live_rows if str(r["status_flag"]).startswith("D10A_")]
        d10b_hits = [r for r in live_rows if str(r["status_flag"]).startswith("D10B_")]
        d10c_hits = [r for r in live_rows if str(r["status_flag"]).startswith("D10C_")]

        sam_p = self.parquet_root / "sam_public_v2" / "sam_crosswalk_entities.parquet"
        sub_p = self.parquet_root / "normalized" / "unified_subawards.parquet"
        cw_p = self.parquet_root / "normalized" / "entity_crosswalk.parquet"
        as_p = self.parquet_root / "normalized" / "awards_standalone.parquet"
        ac_p = self.parquet_root / "normalized" / "awards_child_orders.parquet"

        if not (sam_p.exists() and sub_p.exists() and cw_p.exists() and as_p.exists() and ac_p.exists()):
            return ValidationReport(
                detector_id=self.detector_id,
                gate_type="PERMUTATION_NULL",
                passed=False,
                live_hit_count=len(live_rows),
                details={"error": "Missing required SAM or FSRS tables for permutation null"},
            )

        # Build UEI -> address array for active FSRS primes & subawardees, then permute addresses across UEIs
        # within the same U.S. state (preserving state density!) to compute the exact null rate of same-roof pairs!
        pair_rows = duckdb_conn.execute(
            f"""
            WITH prime_ueis AS (
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(as_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
                UNION ALL
                SELECT generated_unique_award_id, UPPER(TRIM(recipient_uei)) AS prime_uei
                FROM read_parquet('{_esc(ac_p)}')
                WHERE recipient_uei IS NOT NULL AND TRIM(recipient_uei) <> ''
            ),
            duns_to_uei AS (
                SELECT DISTINCT
                    LPAD(REGEXP_REPLACE(duns, '[^0-9]', '', 'g'), 9, '0') AS duns9,
                    UPPER(TRIM(uei)) AS uei
                FROM read_parquet('{_esc(cw_p)}')
                WHERE duns IS NOT NULL AND uei IS NOT NULL AND TRIM(uei) <> ''
            ),
            fsrs_pairs AS (
                SELECT
                    p.prime_uei,
                    COALESCE(
                        CASE WHEN LENGTH(TRIM(u.subawardee_uei_or_duns)) = 12 THEN UPPER(TRIM(u.subawardee_uei_or_duns)) END,
                        d.uei
                    ) AS sub_uei,
                    SUM(CAST(u.subaward_amount_nominal AS DOUBLE)) AS tot_usd
                FROM read_parquet('{_esc(sub_p)}') u
                INNER JOIN prime_ueis p ON u.prime_award_unique_key = p.generated_unique_award_id
                LEFT JOIN duns_to_uei d
                  ON LPAD(REGEXP_REPLACE(COALESCE(u.subawardee_uei_or_duns, ''), '[^0-9]', '', 'g'), 9, '0') = d.duns9
                WHERE u.source_ledger = 'FSRS'
                GROUP BY 1, 2
                HAVING SUM(CAST(u.subaward_amount_nominal AS DOUBLE)) >= ?
            )
            SELECT f.prime_uei, f.sub_uei
            FROM fsrs_pairs f
            INNER JOIN read_parquet('{_esc(sam_p)}') s1 ON f.prime_uei = s1.uei
            INNER JOIN read_parquet('{_esc(sam_p)}') s2 ON f.sub_uei = s2.uei
            WHERE s1.uei <> s2.uei
              AND s1.phy_addr_norm IS NOT NULL AND s2.phy_addr_norm IS NOT NULL
              AND s1.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
              AND s2.entity_class <> 'REDACTED_AGGREGATE_BUCKET'
            """,
            [self.min_same_roof_subaward_usd],
        ).fetchall()

        uei_meta = duckdb_conn.execute(
            f"""
            SELECT uei, COALESCE(phy_state, phy_country, 'UNK') AS stratum, phy_addr_norm
            FROM read_parquet('{_esc(sam_p)}')
            WHERE phy_addr_norm IS NOT NULL AND entity_class <> 'REDACTED_AGGREGATE_BUCKET'
            """
        ).fetchall()
        uei_to_idx = {r[0]: i for i, r in enumerate(uei_meta)}
        strata: dict[str, list[int]] = {}
        addrs = np.array([r[2] for r in uei_meta], dtype=object)
        for i, (_, st, _) in enumerate(uei_meta):
            strata.setdefault(str(st), []).append(i)

        valid_pairs = [
            (uei_to_idx[p], uei_to_idx[s])
            for p, s in pair_rows
            if p in uei_to_idx and s in uei_to_idx
        ]

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=float)
        if valid_pairs:
            p_idx = np.array([x[0] for x in valid_pairs], dtype=int)
            s_idx = np.array([x[1] for x in valid_pairs], dtype=int)
            for b in range(self.n_permutations):
                perm_addrs = addrs.copy()
                for idxs in strata.values():
                    if len(idxs) > 1:
                        arr = np.array(idxs, dtype=int)
                        perm_addrs[arr] = perm_addrs[rng.permutation(arr)]
                null_counts[b] = float(np.sum(perm_addrs[p_idx] == perm_addrs[s_idx]))

        obs_geo = len(d10b_hits)
        null_mean = float(np.mean(null_counts)) if len(null_counts) else 0.0
        null_p95 = float(np.percentile(null_counts, 95)) if len(null_counts) else 0.0
        enrichment = (obs_geo / max(null_p95, 0.5)) if obs_geo > 0 else 0.0
        emp_fdr = min(1.0, null_mean / obs_geo) if obs_geo > 0 else 1.0
        p_val = float((np.sum(null_counts >= obs_geo) + 1.0) / (self.n_permutations + 1.0)) if obs_geo > 0 else 1.0

        passed = (obs_geo > 0) and (enrichment >= 5.0) and (emp_fdr < 0.05)
        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=len(live_rows),
            null_p95_hit_count=round(null_p95, 4),
            enrichment_ratio=round(enrichment, 3),
            empirical_fdr=round(emp_fdr, 5),
            p_value=round(p_val, 5),
            details={
                "d10a_c3_forprofit_hybrids": len(d10a_hits),
                "d10b_same_roof_fsrs_loops": len(d10b_hits),
                "d10c_forprofit_vendor_officer_or_new_llc": len(d10c_hits),
                "evaluated_fsrs_pairs_ge_1m": len(valid_pairs),
                "null_mean_same_roof_hits": round(null_mean, 4),
                "n_permutations": self.n_permutations,
                "stratified_by": "phy_state_or_country",
            },
        )


def run_d10_and_write_leads(parquet_root: Path = PARQUET_DIR) -> dict[str, Any]:
    """Run d10 live, evaluate its fail-closed permutation gate, and write leads if passed."""
    det = CoLocatedHybridsAndVendorDetector(parquet_root=parquet_root)
    with memory_duckdb() as conn:
        leads_tbl = det.run(conn)
        report = det.validate(conn)
        out_path = parquet_root / "detector_leads" / f"{det.detector_id}_leads.parquet"
        if report.passed and leads_tbl.num_rows > 0:
            conn.register("_d10_leads", leads_tbl)
            write_sorted_zstd_parquet(
                conn=conn,
                select_sql="SELECT * FROM _d10_leads",
                dest_path=out_path,
                order_by="status_flag, constant_dollars DESC NULLS LAST, award_identifier",
            )
    return {
        "validation": report.model_dump(),
        "leads_preview": leads_tbl.to_pylist()[:25],
    }


if __name__ == "__main__":
    print(json.dumps(run_d10_and_write_leads(), indent=2))
