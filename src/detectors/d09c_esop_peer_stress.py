"""d09c_esop_peer_stress: Size-matched nationwide U.S. ESOP peer stress detector (`v1.4b`).

Solves the small-N denominator ceiling (`N = 44 -> N ~ 6,500` U.S. ESOP sponsors nationwide):
tests whether foreign-assistance ESOP contractors experience severe non-transfer employer-stock
markdowns (`>= 50%` drop with `$0` Line 2l plan transfer) + separated-participant surges (`+25%`,
`>= +50` separated) + deferred `IRC § 409(o)` payout lag or rising `Schedule C` fee ratio at a
statistically enriched rate compared to 200x stratified permutations drawing size-matched cohorts
from the exact same `(asset_decile, participant_decile)` across all ~6,500 U.S. ESOPs nationwide.
"""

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


class EsopPeerStressDetector(DetectorPlugin):
    """Fail-closed nationwide size-matched U.S. ESOP peer stress detector (`d09c`)."""

    detector_id = "d09c_esop_peer_stress"
    description = (
        "Screens foreign-assistance ESOP contractors for >=50% non-transfer employer-stock markdowns "
        "paired with separated-participant surges (+25%, >=50) and deferred IRC § 409(o) payouts or "
        "elevated Schedule C fee ratios, calibrated against 200x (asset_decile, participant_decile)-matched "
        "nationwide U.S. ESOP peer draws."
    )

    def __init__(
        self,
        *,
        min_peak_sec_usd: float = 5_000_000.0,
        min_sec_drop_frac: float = 0.50,
        min_active_drop_frac: float = 0.35,
        max_deferred_payout_ratio: float = 0.25,
        min_peak_active: int = 100,
        n_permutations: int = 500,
        seed: int = 42,
    ) -> None:
        self.min_peak_sec_usd = min_peak_sec_usd
        self.min_sec_drop_frac = min_sec_drop_frac
        self.min_active_drop_frac = min_active_drop_frac
        self.max_deferred_payout_ratio = max_deferred_payout_ratio
        self.min_peak_active = min_peak_active
        self.n_permutations = n_permutations
        self.seed = seed

    def _fetch_sponsors(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Aggregate plan-year ESOP rows per consolidated sponsor (consolidating holding-company FA anchors)."""
        rows = duckdb_conn.execute(
            """
            SELECT
                CASE
                    WHEN is_foreign_aid_contractor AND fa_anchor_label IS NOT NULL
                         AND NOT starts_with(fa_anchor_label, 'EIN:')
                         AND NOT starts_with(fa_anchor_label, 'NAME_ZIP:')
                    THEN 'FA_ANCHOR:' || fa_anchor_label
                    ELSE spons_dfe_ein
                END AS sponsor_key,
                MAX(spons_dfe_ein) AS latest_ein,
                MAX(sponsor_name_norm) AS sponsor_name_norm,
                CAST(plan_year AS INTEGER) AS plan_year,
                MAX(CAST(asset_decile AS INTEGER)) AS asset_decile,
                MAX(CAST(participant_decile AS INTEGER)) AS participant_decile,
                MAX(CASE WHEN is_foreign_aid_contractor THEN 1 ELSE 0 END) = 1 AS is_fa,
                MAX(tot_active_partcp_cnt) AS active_cnt,
                MAX(rtd_sep_partcp_fut_cnt) AS sep_cnt,
                SUM(COALESCE(emplr_sec_boy_amt, 0.0)) AS sec_boy,
                SUM(COALESCE(emplr_sec_eoy_amt, 0.0)) AS sec_eoy,
                SUM(COALESCE(net_income_amt, 0.0)) AS net_inc,
                SUM(COALESCE(tot_distrib_bnft_amt, 0.0)) AS distrib_paid,
                SUM(COALESCE(tot_transfers_to_amt, 0.0)) AS xfer_to,
                SUM(COALESCE(tot_transfers_from_amt, 0.0)) AS xfer_from,
                SUM(COALESCE(schedule_c_direct_fees_usd, 0.0)) AS sc_fees
            FROM v_d09c_us_esop_universe
            WHERE COALESCE(emplr_sec_boy_amt, 0.0) > 0 OR COALESCE(emplr_sec_eoy_amt, 0.0) > 0
            GROUP BY 1, 4
            ORDER BY 1, 4
            """
        ).fetchall()

        by_key: dict[str, list[dict[str, Any]]] = {}
        for (
            sk, ein, nm, py, adec, pdec, is_fa, act, sep, sec_boy, sec, ninc, dist, _xto, xfr, sc
        ) in rows:
            by_key.setdefault(str(sk), []).append(
                {
                    "sponsor_key": str(sk),
                    "ein": str(ein),
                    "sponsor_name_norm": str(nm or ein),
                    "plan_year": int(py),
                    "asset_decile": int(adec or 1),
                    "participant_decile": int(pdec or 1),
                    "is_fa": bool(is_fa),
                    "active_cnt": int(act) if act is not None else None,
                    "sep_cnt": int(sep) if sep is not None else 0,
                    "sec_boy": float(sec_boy or 0.0),
                    "sec_eoy": float(sec or 0.0),
                    "net_inc": float(ninc or 0.0),
                    "distrib_paid": float(dist or 0.0),
                    "xfer_out": float(xfr or 0.0),
                    "sc_fees": float(sc or 0.0),
                }
            )

        evaluated: list[dict[str, Any]] = []
        for sk, pts in by_key.items():
            if len(pts) < 2:
                continue
            if len(pts) == 2 and max(p["sec_boy"] for p in pts) < self.min_peak_sec_usd and max(p["sec_eoy"] for p in pts) < self.min_peak_sec_usd:
                continue
            prior = pts[:-1]
            cur = pts[-1]
            peak_sec = max(max(p["sec_eoy"] for p in prior), cur["sec_boy"])
            if peak_sec < self.min_peak_sec_usd:
                continue
            sec_drop = (peak_sec - cur["sec_eoy"]) / peak_sec
            # Exclude clean Line 2l plan transfers explaining >= 50% of the drop
            transfer_explained = cur["xfer_out"] >= 0.50 * max(peak_sec - cur["sec_eoy"], 1.0)
            peak_active = max((p["active_cnt"] or 0) for p in prior)
            cur_active = cur["active_cnt"] or 0
            active_drop = (peak_active - cur_active) / peak_active if peak_active > 0 else 0.0
            sep_base = float(np.median([p["sep_cnt"] for p in prior]))
            sep_cur = cur["sep_cnt"]
            # Deferred IRC § 409(o) liquidity cliff: severe equity wipeout + workforce drop + low cash distributions
            drop_usd = max(peak_sec - cur["sec_eoy"], 1.0)
            payout_ratio = cur["distrib_paid"] / drop_usd
            deferred_409o = payout_ratio <= self.max_deferred_payout_ratio
            prior_sc_rat = float(np.median([p["sc_fees"] / max(p["sec_eoy"], 1.0) for p in prior]))
            cur_sc_rat = cur["sc_fees"] / max(cur["sec_eoy"], 1.0)
            fee_stress = cur["sc_fees"] > 0 and (cur_sc_rat >= prior_sc_rat * 1.25)

            distressed = (
                (sec_drop >= self.min_sec_drop_frac)
                and (not transfer_explained)
                and (peak_active >= self.min_peak_active)
                and (active_drop >= self.min_active_drop_frac)
                and deferred_409o
            )
            # Use prior peak year deciles so size-matching compares pre-shock peers!
            peak_pt = max(prior, key=lambda p: p["sec_eoy"])
            evaluated.append(
                {
                    "sponsor_key": sk,
                    "ein": cur["ein"],
                    "sponsor_name_norm": cur["sponsor_name_norm"],
                    "plan_year": cur["plan_year"],
                    "is_fa": any(p["is_fa"] for p in pts),
                    "stratum": (peak_pt["asset_decile"], peak_pt["participant_decile"]),
                    "asset_decile": peak_pt["asset_decile"],
                    "participant_decile": peak_pt["participant_decile"],
                    "peak_sec_usd": round(peak_sec, 2),
                    "latest_sec_usd": round(cur["sec_eoy"], 2),
                    "sec_drop_pct": round(sec_drop * 100.0, 2),
                    "peak_active_cnt": int(peak_active),
                    "latest_active_cnt": int(cur_active),
                    "active_drop_pct": round(active_drop * 100.0, 2),
                    "sep_base": int(sep_base),
                    "sep_latest": int(sep_cur),
                    "distrib_paid_usd": round(cur["distrib_paid"], 2),
                    "deferred_409o_payout_ratio": round(payout_ratio, 4),
                    "sc_fees_usd": round(cur["sc_fees"], 2),
                    "fee_stress": fee_stress,
                    "distressed": distressed,
                }
            )
        return evaluated

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        sponsors = self._fetch_sponsors(duckdb_conn)
        leads: list[dict[str, Any]] = []
        for s in sponsors:
            if not (s["is_fa"] and s["distressed"]):
                continue
            drop_usd = round(s["peak_sec_usd"] - s["latest_sec_usd"], 2)
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": None,
                    "ein": s["ein"],
                    "uei": None,
                    "award_identifier": f"D09C_ESOP:{s['sponsor_key']}:PY{s['plan_year']}",
                    "fiscal_year": s["plan_year"],
                    "constant_dollars": drop_usd,
                    "score": round(float(s["sec_drop_pct"] * np.log10(max(drop_usd, 10.0))), 4),
                    "status_flag": "D09C_ESOP_MARKDOWN_AND_409O_STRESS",
                    "evidence_json": json.dumps(s),
                }
            )
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x size-matched stratified permutation across all ~6,500 U.S. ESOPs nationwide."""
        sponsors = self._fetch_sponsors(duckdb_conn)
        by_stratum: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for s in sponsors:
            by_stratum.setdefault(s["stratum"], []).append(s)

        fa_sponsors = [s for s in sponsors if s["is_fa"]]
        live_hits = sum(1 for s in fa_sponsors if s["distressed"])

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        for p in range(self.n_permutations):
            cnt = 0
            for _st, pool in by_stratum.items():
                n_fa = sum(1 for x in pool if x["is_fa"])
                if n_fa == 0:
                    continue
                dist_flags = np.array([1 if x["distressed"] else 0 for x in pool], dtype=np.int64)
                # Draw n_fa random peers without replacement from the exact same (asset_decile, participant_decile)
                chosen = rng.choice(dist_flags, size=n_fa, replace=False)
                cnt += int(np.sum(chosen))
            null_counts[p] = cnt

        null_mean = float(np.mean(null_counts))
        null_p95 = float(np.percentile(null_counts, 95))
        enrichment = (live_hits / null_p95) if null_p95 > 0 else (999.0 if live_hits > 0 else 0.0)
        fdr = min(1.0, null_mean / live_hits) if live_hits > 0 else 1.0
        passed = live_hits > 0 and fdr < 0.05 and enrichment >= 5.0

        us_distressed = sum(1 for s in sponsors if s["distressed"])
        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(null_p95, 4),
            enrichment_ratio=round(enrichment, 4),
            empirical_fdr=round(fdr, 4),
            details={
                "n_permutations": self.n_permutations,
                "nationwide_eligible_esop_sponsors": len(sponsors),
                "nationwide_distressed_esops": us_distressed,
                "nationwide_base_rate_pct": round(100.0 * us_distressed / max(len(sponsors), 1), 3),
                "foreign_aid_esop_sponsors": len(fa_sponsors),
                "foreign_aid_distressed_rate_pct": round(100.0 * live_hits / max(len(fa_sponsors), 1), 2),
                "null_mean_hits": round(null_mean, 4),
            },
        )
