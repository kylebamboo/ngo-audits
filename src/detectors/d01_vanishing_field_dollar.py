"""d01_vanishing_field_dollar: Cohort-adjusted domestic retention & overhead leakage detector."""

from __future__ import annotations

import json
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)


class VanishingFieldDollarDetector(DetectorPlugin):
    """Flag high-FA-dependency US_501C3 NGOs with low Schedule F pass-through and high domestic overhead/fees."""

    detector_id = "d01_vanishing_field_dollar"
    description = (
        "d01_v4 two-arm detector: Arm A (CORE_OVERHEAD_11G_DRIFT, ASU 2016-14 controlled) + "
        "Arm B (CROSS_BORDER_SCHED_F_DEFICIT, scaled by Tier-1 CFDA & Tier-2 ISO-3 overseas award share)."
    )

    def __init__(
        self,
        *,
        min_inflow_usd: float = 5_000_000.0,
        min_dependency: float = 0.35,
        max_sched_f_ratio: float = 0.25,
        mad_threshold: float = 2.0,
        min_drift_r2: float = 0.45,
        min_years: int = 8,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_inflow_usd = min_inflow_usd
        self.min_dependency = min_dependency
        self.max_sched_f_ratio = max_sched_f_ratio
        self.mad_threshold = mad_threshold
        self.min_drift_r2 = min_drift_r2
        self.min_years = min_years
        self.n_permutations = n_permutations
        self.seed = seed

    def _has_longitudinal_view(self, duckdb_conn: duckdb.DuckDBPyConnection) -> bool:
        tables = {r[0] for r in duckdb_conn.execute("SHOW TABLES").fetchall()}
        return "v_d01_longitudinal_panel" in tables

    def _fetch_longitudinal(self, duckdb_conn: duckdb.DuckDBPyConnection) -> dict[str, list[dict[str, Any]]]:
        cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d01_longitudinal_panel").fetchall()}
        ntee_expr = "COALESCE(ntee_major_group, 'UNKNOWN')" if "ntee_major_group" in cols else "'UNKNOWN'"
        if "asu_2016_14_active" in cols:
            asu_expr = "CAST(COALESCE(asu_2016_14_active, CASE WHEN tax_year >= 2019 THEN 1 ELSE 0 END) AS INTEGER)"
        elif "tax_period_end" in cols:
            asu_expr = "CASE WHEN TRY_CAST(tax_period_end AS DATE) >= DATE '2018-12-15' THEN 1 ELSE 0 END"
        else:
            asu_expr = "CASE WHEN tax_year >= 2019 THEN 1 ELSE 0 END"
        f11g_expr = "CAST(COALESCE(line_11g_ratio, 0.0) AS DOUBLE)" if "line_11g_ratio" in cols else "0.0::DOUBLE"
        sf_expr = "CAST(COALESCE(sched_f_ratio, 0.0) AS DOUBLE)" if "sched_f_ratio" in cols else "0.0::DOUBLE"
        ovs_expr = "CAST(overseas_award_share AS DOUBLE)" if "overseas_award_share" in cols else "CAST(NULL AS DOUBLE)"
        dom_cfda_expr = "CAST(COALESCE(tier1_domestic_cfda_share, 0.0) AS DOUBLE)" if "tier1_domestic_cfda_share" in cols else "0.0::DOUBLE"

        rows = duckdb_conn.execute(
            f"""
            SELECT
                canonical_entity_id,
                ein,
                uei,
                {ntee_expr} AS ntee_major_group,
                CAST(tax_year AS INTEGER) AS tax_year,
                {asu_expr} AS asu_2016_14_active,
                CAST(career_fa_const_2026 AS DOUBLE) AS career_fa_const_2026,
                CAST(adj_overhead_ratio AS DOUBLE) AS adj_overhead_ratio,
                CAST(COALESCE(sched_i_cash, 0.0) AS DOUBLE) AS sched_i_cash,
                {f11g_expr} AS line_11g_ratio,
                {sf_expr} AS sched_f_ratio,
                {ovs_expr} AS overseas_award_share,
                {dom_cfda_expr} AS tier1_domestic_cfda_share
            FROM v_d01_longitudinal_panel
            WHERE tax_year BETWEEN 2009 AND 2025
              AND adj_overhead_ratio IS NOT NULL
            ORDER BY ein, tax_year
            """
        ).fetchall()
        by_ein: dict[str, list[dict[str, Any]]] = {}
        for cid, ein, uei, ntee, yr, asu_flag, fa_tot, ov, si, f11g_r, sf_r, ovs_sh, dom_cfda_sh in rows:
            by_ein.setdefault(str(ein), []).append(
                {
                    "canonical_entity_id": str(cid) if cid else None,
                    "ein": str(ein),
                    "uei": str(uei) if uei else None,
                    "ntee_major_group": str(ntee),
                    "tax_year": int(yr),
                    "asu_2016_14_active": int(asu_flag),
                    "career_fa_const_2026": float(fa_tot),
                    "adj_overhead_ratio": float(ov),
                    "sched_i_cash": float(si),
                    "line_11g_ratio": float(f11g_r),
                    "sched_f_ratio": float(sf_r),
                    "overseas_award_share": float(ovs_sh) if ovs_sh is not None else None,
                    "tier1_domestic_cfda_share": float(dom_cfda_sh),
                }
            )
        return {
            ein: pts
            for ein, pts in by_ein.items()
            if len(pts) >= self.min_years
            and sum(1 for p in pts if p["asu_2016_14_active"] == 0) >= 3
            and sum(1 for p in pts if p["asu_2016_14_active"] == 1) >= 4
        }

    def _compute_cohort_regime_medians(self, by_ein: dict[str, list[dict[str, Any]]]) -> dict[tuple[str, int], float]:
        buckets: dict[tuple[str, int], list[float]] = {}
        for pts in by_ein.values():
            for p in pts:
                buckets.setdefault((p["ntee_major_group"], p["asu_2016_14_active"]), []).append(p["adj_overhead_ratio"])
        return {k: float(np.median(v)) for k, v in buckets.items()}

    def _score_longitudinal(
        self,
        by_ein: dict[str, list[dict[str, Any]]],
        cohort_medians: dict[tuple[str, int], float] | None = None,
    ) -> list[dict[str, Any]]:
        """d01_v4: Two-arm split decoupling CORE_IRS_GAAP overhead drift (Arm A) from PACK_CROSS_BORDER_AID Schedule F deficit (Arm B)."""
        coh_med = cohort_medians if cohort_medians is not None else self._compute_cohort_regime_medians(by_ein)
        leads: list[dict[str, Any]] = []
        for ein, pts in by_ein.items():
            pre = [p for p in pts if p["asu_2016_14_active"] == 0]
            post = [p for p in pts if p["asu_2016_14_active"] == 1]
            if len(pre) < 3 or len(post) < 4:
                continue

            ntee = pts[0]["ntee_major_group"]
            raw_ovs = pts[0].get("overseas_award_share")
            ovs_share = float(raw_ovs) if raw_ovs is not None else None
            dom_cfda_share = float(pts[0].get("tier1_domestic_cfda_share", 0.0))

            dm_pre = float(np.mean([p["adj_overhead_ratio"] - coh_med.get((ntee, 0), 0.0) for p in pre])) * 100.0
            dm_post = float(np.mean([p["adj_overhead_ratio"] - coh_med.get((ntee, 1), 0.0) for p in post])) * 100.0
            dm_jump_pp = dm_post - dm_pre

            ys = np.array([p["tax_year"] for p in pts], dtype=np.float64)
            vs = np.array([p["adj_overhead_ratio"] for p in pts], dtype=np.float64)
            ym, vm = float(ys.mean()), float(vs.mean())
            denom = float(np.sum((ys - ym) ** 2))
            if denom <= 0.0:
                continue
            ss_tot = float(np.sum((vs - vm) ** 2))

            # Step-dummy-controlled OLS: y = alpha + beta_t * t + gamma * asu_2016_14_active
            d_all = np.array([p["asu_2016_14_active"] for p in pts], dtype=np.float64)
            x_mat = np.column_stack([np.ones(len(pts)), ys - 2015.0, d_all])
            beta, *_ = np.linalg.lstsq(x_mat, vs, rcond=None)
            pred_ctrl = x_mat @ beta
            r2_ctrl = 1.0 - float(np.sum((vs - pred_ctrl) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
            ctrl_trend_pp = float(beta[1] * float(ys.max() - ys.min()) * 100.0)
            asu_step_pp = float(beta[2] * 100.0)

            # Within-post-ASU (adoption period onward) OLS drift
            ys_p = np.array([p["tax_year"] for p in post], dtype=np.float64)
            vs_p = np.array([p["adj_overhead_ratio"] for p in post], dtype=np.float64)
            denom_p = float(np.sum((ys_p - ys_p.mean()) ** 2))
            slope_p = float(np.sum((ys_p - ys_p.mean()) * (vs_p - vs_p.mean())) / denom_p) if denom_p > 0 else 0.0
            post_drift_pp = slope_p * float(ys_p.max() - ys_p.min()) * 100.0

            # Function-invariant signals unaffected by ASU 2016-14 Part IX Column B <-> Column C shifts
            f11g_delta_pp = (
                float(np.mean([p["line_11g_ratio"] for p in post]))
                - float(np.mean([p["line_11g_ratio"] for p in pre]))
            ) * 100.0
            late_sf_ratio = float(np.mean([p["sched_f_ratio"] for p in post]))
            sf_delta_pp = (late_sf_ratio - float(np.mean([p["sched_f_ratio"] for p in pre]))) * 100.0

            # Arm A (SCOPE: CORE_IRS_GAAP): Portable across all nonprofits (never muted by 19.510 domestic overrides).
            arm_a = (
                r2_ctrl >= self.min_drift_r2
                and dm_jump_pp >= 4.0
                and ctrl_trend_pp >= 9.0
                and (post_drift_pp >= 5.0 or (f11g_delta_pp >= 5.0 and post_drift_pp >= 0.0))
            )
            # Arm B (SCOPE: PACK_CROSS_BORDER_AID): Only applies when verified overseas award share >= 50%
            # (after Tier-1 19.510/19.400 override & Tier-2 ISO-3 POP filter) AND Schedule F actually sits below floor.
            expected_sf_floor = round(0.40 * ovs_share, 4) if ovs_share is not None else None
            arm_b = (
                r2_ctrl >= self.min_drift_r2
                and dm_jump_pp >= 4.0
                and ctrl_trend_pp >= 9.0
                and ovs_share is not None
                and expected_sf_floor is not None
                and ovs_share >= 0.50
                and post_drift_pp >= 0.0
                and late_sf_ratio < expected_sf_floor
            )

            if arm_a or arm_b:
                arms: list[str] = []
                if arm_a:
                    arms.append("CORE_OVERHEAD_11G_DRIFT")
                if arm_b:
                    arms.append("CROSS_BORDER_SCHED_F_DEFICIT")
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": pts[0]["canonical_entity_id"],
                        "ein": ein,
                        "uei": pts[0]["uei"],
                        "award_identifier": f"CAPTURE_DRIFT_V4:{ein}:{int(ys.min())}-{int(ys.max())}",
                        "fiscal_year": int(ys.max()),
                        "constant_dollars": float(pts[0]["career_fa_const_2026"]),
                        "score": round(float((dm_jump_pp + ctrl_trend_pp) * r2_ctrl), 4),
                        "status_flag": "|".join(arms),
                        "evidence_json": json.dumps(
                            {
                                "ein": ein,
                                "ntee_major_group": ntee,
                                "arms_triggered": arms,
                                "overseas_award_share": round(ovs_share, 4) if ovs_share is not None else None,
                                "tier1_domestic_cfda_share": round(dom_cfda_share, 4),
                                "expected_sched_f_floor": expected_sf_floor,
                                "late_sched_f_ratio": round(late_sf_ratio, 4),
                                "xml_years_count": len(pts),
                                "pre_asu_years": len(pre),
                                "post_asu_years": len(post),
                                "year_span": [int(ys.min()), int(ys.max())],
                                "ols_r2_controlled": round(r2_ctrl, 4),
                                "cohort_demeaned_jump_pp": round(dm_jump_pp, 2),
                                "asu_2016_14_step_pp": round(asu_step_pp, 2),
                                "asu_controlled_trend_pp": round(ctrl_trend_pp, 2),
                                "post_asu_drift_pp": round(post_drift_pp, 2),
                                "line_11g_delta_pp": round(f11g_delta_pp, 2),
                                "sched_f_delta_pp": round(sf_delta_pp, 2),
                                "career_fa_const_2026": round(float(pts[0]["career_fa_const_2026"]), 2),
                                "schedule_i_adjusted": True,
                            }
                        ),
                    }
                )
        return leads

    def _fetch_panel(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Query expected temp/registered view `v_d01_ngo_panel`."""
        q = """
            SELECT
                canonical_entity_id,
                ein,
                uei,
                tax_year,
                COALESCE(ntee_major_group, 'UNKNOWN') AS ntee_major_group,
                COALESCE(is_commodity_or_training, FALSE) AS is_commodity_or_training,
                CAST(total_revenue AS DOUBLE) AS total_revenue,
                CAST(total_expenses AS DOUBLE) AS total_expenses,
                CAST(fa_inflow_const_2026 AS DOUBLE) AS fa_inflow_const_2026,
                CAST(GREATEST(COALESCE(sched_f_part1_exp, 0.0), COALESCE(sched_f_part2_grants, 0.0)) AS DOUBLE) AS sched_f_total,
                CAST(COALESCE(mgmt_general_expenses, 0.0) + COALESCE(other_fees_part_ix_11g, 0.0) AS DOUBLE) AS overhead_11g,
                CAST(COALESCE(sched_l_related_party, 0.0) AS DOUBLE) AS sched_l_related_party
            FROM v_d01_ngo_panel
            WHERE entity_class = 'US_501C3'
              AND total_expenses > 0
              AND total_revenue > 0
        """
        cur = duckdb_conn.execute(q)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def _score_rows(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, tuple[float, float]]]:
        if not rows:
            return [], {}
        # Compute cohort median & MAD of overhead_ratio within (tax_year, ntee_major_group).
        by_cohort: dict[tuple[Any, str], list[float]] = {}
        for r in rows:
            r["dep_ratio"] = r["fa_inflow_const_2026"] / r["total_revenue"]
            r["sched_f_ratio"] = r["sched_f_total"] / r["total_expenses"]
            r["overhead_ratio"] = r["overhead_11g"] / r["total_expenses"]
            by_cohort.setdefault((r["tax_year"], r["ntee_major_group"]), []).append(r["overhead_ratio"])

        cohort_stats: dict[str, tuple[float, float]] = {}
        for key, vals in by_cohort.items():
            arr = np.asarray(vals, dtype=np.float64)
            med = float(np.median(arr))
            raw_mad = float(np.median(np.abs(arr - med)))
            # Scale raw MAD by 1.4826 for Gaussian-consistent robust sigma (Iglewicz-Hoaglin).
            mad = raw_mad * 1.4826
            if mad < 1e-6:
                mad = max(float(np.std(arr)), 0.02)
            cohort_stats[f"{key[0]}:{key[1]}"] = (med, mad)

        leads: list[dict[str, Any]] = []
        for r in rows:
            if r["fa_inflow_const_2026"] < self.min_inflow_usd:
                continue
            if r["is_commodity_or_training"]:
                continue
            if r["dep_ratio"] < self.min_dependency:
                # Bucket low-dependency mega-NGOs explicitly rather than false-flagging.
                continue

            ckey = f"{r['tax_year']}:{r['ntee_major_group']}"
            med, mad = cohort_stats[ckey]
            z_mad = (r["overhead_ratio"] - med) / mad
            low_foreign = r["sched_f_ratio"] < self.max_sched_f_ratio
            high_leak = (z_mad >= self.mad_threshold) or (r["sched_l_related_party"] > 0.0)

            if low_foreign and high_leak:
                score = float((1.0 - min(r["sched_f_ratio"], 1.0)) * max(z_mad, 1.0))
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": r["canonical_entity_id"],
                        "ein": r["ein"],
                        "uei": r["uei"],
                        "award_identifier": None,
                        "fiscal_year": int(r["tax_year"]) if r["tax_year"] is not None else None,
                        "constant_dollars": float(r["fa_inflow_const_2026"]),
                        "score": round(score, 4),
                        "status_flag": "FLAGGED_DOMESTIC_RETENTION",
                        "evidence_json": json.dumps(
                            {
                                "dep_ratio": round(r["dep_ratio"], 4),
                                "sched_f_ratio": round(r["sched_f_ratio"], 4),
                                "overhead_ratio": round(r["overhead_ratio"], 4),
                                "cohort_median": round(med, 4),
                                "cohort_mad": round(mad, 4),
                                "z_mad": round(z_mad, 3),
                                "sched_l_related_party": round(r["sched_l_related_party"], 2),
                            }
                        ),
                    }
                )
        return leads, cohort_stats

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        if self._has_longitudinal_view(duckdb_conn):
            by_ein = self._fetch_longitudinal(duckdb_conn)
            leads = self._score_longitudinal(by_ein)
            if not leads:
                return empty_leads_table()
            return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)
        rows = self._fetch_panel(duckdb_conn)
        leads, _ = self._score_rows(rows)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x unbiased within-entity (longitudinal d01_v4 two-arm) or within-stratum permutation null."""
        if self._has_longitudinal_view(duckdb_conn):
            by_ein = self._fetch_longitudinal(duckdb_conn)
            live_leads = self._score_longitudinal(by_ein, cohort_medians=None)
            live_hits = len(live_leads)
            rng = np.random.default_rng(self.seed)
            null_counts = np.zeros(self.n_permutations, dtype=np.int64)
            for p in range(self.n_permutations):
                perm_data: dict[str, list[dict[str, Any]]] = {}
                for ein, pts in by_ein.items():
                    idx = rng.permutation(len(pts))
                    perm_data[ein] = [
                        {
                            **pts[i],
                            "adj_overhead_ratio": pts[idx[i]]["adj_overhead_ratio"],
                            "line_11g_ratio": pts[idx[i]]["line_11g_ratio"],
                            "sched_f_ratio": pts[idx[i]]["sched_f_ratio"],
                        }
                        for i in range(len(pts))
                    ]
                # Recompute cohort_medians inside each permutation to avoid anti-conservative ASU-step bias.
                null_counts[p] = len(self._score_longitudinal(perm_data, cohort_medians=None))
            null_mean = float(np.mean(null_counts))
            null_p95 = float(np.percentile(null_counts, 95))
            enrichment = (live_hits / null_p95) if null_p95 > 0 else (float("inf") if live_hits > 0 else 0.0)
            fdr = min(1.0, (null_mean / live_hits)) if live_hits > 0 else 1.0
            passed = live_hits > 0 and fdr < 0.05 and enrichment >= 5.0
            return ValidationReport(
                detector_id=self.detector_id,
                gate_type="PERMUTATION_NULL",
                passed=passed,
                live_hit_count=live_hits,
                null_p95_hit_count=round(null_p95, 4),
                enrichment_ratio=round(enrichment, 4) if np.isfinite(enrichment) else 999.0,
                empirical_fdr=round(fdr, 4),
                details={
                    "mode": "d01_v4_two_arm_asu_and_overseas",
                    "n_permutations": self.n_permutations,
                    "eligible_entities": len(by_ein),
                },
            )
        rows = self._fetch_panel(duckdb_conn)
        live_leads, cohort_stats = self._score_rows(rows)
        live_hits = len(live_leads)

        # Group by (tax_year, dependency_bucket, ntee_major_group) and permute sched_f_ratio
        # independently of overhead_ratio to test joint tail coupling under the null.
        rng = np.random.default_rng(self.seed)
        eligible = [
            r
            for r in rows
            if r["fa_inflow_const_2026"] >= self.min_inflow_usd
            and not r["is_commodity_or_training"]
            and r["dep_ratio"] >= self.min_dependency
        ]
        strata: dict[tuple[Any, int, str], list[dict[str, Any]]] = {}
        for r in eligible:
            dec = min(9, int(r["dep_ratio"] * 10))
            strata.setdefault((r["tax_year"], dec, r["ntee_major_group"]), []).append(r)

        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        for p in range(self.n_permutations):
            hits = 0
            for (ty, _dec, ntee), grp in strata.items():
                if len(grp) < 2:
                    continue
                sf = np.array([g["sched_f_ratio"] for g in grp], dtype=np.float64)
                ov = np.array([g["overhead_ratio"] for g in grp], dtype=np.float64)
                sl = np.array([g["sched_l_related_party"] for g in grp], dtype=np.float64)
                rng.shuffle(sf)
                rng.shuffle(ov)
                rng.shuffle(sl)
                med, mad = cohort_stats[f"{ty}:{ntee}"]
                z = (ov - med) / mad
                hits += int(np.sum((sf < self.max_sched_f_ratio) & ((z >= self.mad_threshold) | (sl > 0.0))))
            null_counts[p] = hits

        null_mean = float(np.mean(null_counts))
        null_p95 = float(np.percentile(null_counts, 95))
        enrichment = (live_hits / null_p95) if null_p95 > 0 else (float("inf") if live_hits > 0 else 0.0)
        fdr = min(1.0, (null_mean / live_hits)) if live_hits > 0 else 1.0
        passed = live_hits > 0 and fdr < 0.05 and enrichment >= 5.0

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(null_p95, 4),
            enrichment_ratio=round(enrichment, 4) if np.isfinite(enrichment) else 999.0,
            empirical_fdr=round(fdr, 4),
            details={"n_permutations": self.n_permutations, "eligible_rows": len(eligible)},
        )
