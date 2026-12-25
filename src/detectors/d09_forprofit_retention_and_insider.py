"""d09_forprofit_retention_and_insider: Two-arm zero-token forensic screen for Beltway FOR_PROFIT primes.

- Arm A (`d09a_subaward_retention_and_esop_drift`):
  Longitudinal pass-through compression on high-inflow FOR_PROFIT primes (>=$25M constant-dollar inflows):
  flags primes whose FSRS sub-award pass-through ratio (`subawards_issued / effective_prime_outlays`)
  compresses >= 15 pp from early baseline to recent years while accompanied by rising corporate friction
  (SEC SG&A ratio drift, ESOP Schedule H compliance/party-in-interest/default flags, or Schedule H ESOP
  valuation/leverage divergence).
- Arm B (`d09b_pre_termination_form4_cluster`):
  Flags public primes where non-10b5-1 open-market executive Form 4 sales (`transaction_code == 'S'`,
  strictly excluding `Code 'F'` tax withholding and flagging `aff_10b5_1`) cluster within `[-90, -1]` days
  prior to material `USAspending` de-obligations, stop-work mods, or `doge_receipts` terminations (`>= $5M`),
  validated against 200x random non-event date-window permutations.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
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


class ForProfitRetentionAndInsiderDetector(DetectorPlugin):
    """Fail-closed two-arm detector (`d09a` retention/ESOP drift + `d09b` pre-termination Form 4 cluster)."""

    detector_id = "d09_forprofit_retention_and_insider"
    description = (
        "Two-arm FOR_PROFIT prime detector: (d09a) longitudinal FSRS pass-through compression + SG&A/ESOP "
        "compliance drift; (d09b) non-10b5-1 Form 4 Code 'S' open-market executive sales clustering [-90, -1] "
        "days prior to >= $5M federal terminations/de-obligations."
    )

    def __init__(
        self,
        *,
        min_career_inflow_usd: float = 25_000_000.0,
        min_passthrough_drop_pp: float = 15.0,
        min_event_usd: float = 5_000_000.0,
        pre_window_days: int = 90,
        min_pre_sale_usd: float = 500_000.0,
        min_pre_sale_insiders: int = 2,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_career_inflow_usd = min_career_inflow_usd
        self.min_passthrough_drop_pp = min_passthrough_drop_pp
        self.min_event_usd = min_event_usd
        self.pre_window_days = pre_window_days
        self.min_pre_sale_usd = min_pre_sale_usd
        self.min_pre_sale_insiders = min_pre_sale_insiders
        self.n_permutations = n_permutations
        self.seed = seed

    def _view_exists(self, conn: duckdb.DuckDBPyConnection, name: str) -> bool:
        try:
            conn.execute(f"SELECT 1 FROM {name} LIMIT 0")
            return True
        except Exception:
            return False

    # ---- Arm A: d09a_subaward_retention_and_esop_drift ----
    def _fetch_d09a_panel(self, conn: duckdb.DuckDBPyConnection) -> dict[str, list[dict[str, Any]]]:
        if not self._view_exists(conn, "v_d09a_forprofit_panel"):
            return {}
        rows = conn.execute(
            """
            SELECT
                entity_key,
                canonical_entity_id,
                ein,
                uei,
                entity_name_norm,
                CAST(fiscal_year AS INTEGER) AS fy,
                CAST(career_inflow_usd AS DOUBLE) AS career_inflow_usd,
                CAST(effective_outlay_usd AS DOUBLE) AS eff_outlay,
                CAST(subawards_issued_usd AS DOUBLE) AS sub_usd,
                CAST(sga_ratio AS DOUBLE) AS sga_ratio,
                CAST(esop_compliance_flag AS BOOLEAN) AS esop_flag,
                CAST(esop_emplr_sec_eoy_usd AS DOUBLE) AS esop_sec
            FROM v_d09a_forprofit_panel
            WHERE career_inflow_usd >= ?
              AND fiscal_year IS NOT NULL
            ORDER BY entity_key, fiscal_year
            """,
            [self.min_career_inflow_usd],
        ).fetchall()
        by_ent: dict[str, list[dict[str, Any]]] = {}
        for ek, cid, ein, uei, nm, fy, career, eff, sub, sga, eflag, esec in rows:
            eff_f = float(eff or 0.0)
            sub_f = float(sub or 0.0)
            pt = min(1.0, sub_f / eff_f) if eff_f > 0 else None
            by_ent.setdefault(str(ek), []).append(
                {
                    "entity_key": str(ek),
                    "canonical_entity_id": str(cid) if cid else None,
                    "ein": str(ein) if ein else None,
                    "uei": str(uei) if uei else None,
                    "entity_name_norm": str(nm or ek),
                    "fiscal_year": int(fy),
                    "career_inflow_usd": float(career or 0.0),
                    "eff_outlay": eff_f,
                    "sub_usd": sub_f,
                    "passthrough_ratio": pt,
                    "sga_ratio": float(sga) if sga is not None else None,
                    "esop_flag": bool(eflag),
                    "esop_sec": float(esec) if esec is not None else None,
                }
            )
        return {k: v for k, v in by_ent.items() if len(v) >= 4}

    def _score_d09a(self, by_ent: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        leads: list[dict[str, Any]] = []
        for ek, pts in by_ent.items():
            # Split into early half (first half of observed years) vs late half (second half)
            valid_pt = [p for p in pts if p["passthrough_ratio"] is not None]
            if len(valid_pt) < 4:
                continue
            mid = len(valid_pt) // 2
            early = valid_pt[:mid]
            late = valid_pt[mid:]
            early_pt = float(np.median([p["passthrough_ratio"] for p in early]))
            late_pt = float(np.median([p["passthrough_ratio"] for p in late]))
            pt_drop_pp = (early_pt - late_pt) * 100.0

            # Friction signal: rising SG&A ratio >= +2pp OR ESOP Part IV compliance/default flag in late period
            early_sga = [p["sga_ratio"] for p in early if p["sga_ratio"] is not None]
            late_sga = [p["sga_ratio"] for p in late if p["sga_ratio"] is not None]
            sga_drift_pp = (
                (float(np.median(late_sga)) - float(np.median(early_sga))) * 100.0
                if (early_sga and late_sga)
                else 0.0
            )
            late_esop_flag = any(p["esop_flag"] for p in late)
            early_esop_flag = any(p["esop_flag"] for p in early)
            new_esop_flag = late_esop_flag and not early_esop_flag

            # Require substantial pass-through compression (>= 15 pp) from an active sub-awarding baseline (>= 15%)
            # paired with measurable friction (SG&A drift >= +2 pp OR new ESOP Part IV compliance flag),
            # AND clean non-overlapping regime separation (every late year compressed below early median - 10pp).
            late_compressed_frac = sum(
                1 for p in late if (early_pt - float(p["passthrough_ratio"])) * 100.0 >= 10.0
            ) / max(len(late), 1)
            early_clean_frac = sum(
                1 for p in early if (early_pt - float(p["passthrough_ratio"])) * 100.0 < 10.0
            ) / max(len(early), 1)
            if (
                early_pt >= 0.15
                and pt_drop_pp >= self.min_passthrough_drop_pp
                and late_compressed_frac == 1.0
                and early_clean_frac == 1.0
                and (sga_drift_pp >= 2.0 or new_esop_flag)
            ):
                rep = pts[-1]
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": rep["canonical_entity_id"],
                        "ein": rep["ein"],
                        "uei": rep["uei"],
                        "award_identifier": f"D09A_RETENTION:{ek}",
                        "fiscal_year": rep["fiscal_year"],
                        "constant_dollars": round(rep["career_inflow_usd"], 2),
                        "score": round(pt_drop_pp + max(sga_drift_pp, 0.0) * 2.0 + (15.0 if new_esop_flag else 0.0), 4),
                        "status_flag": "D09A_SUBAWARD_RETENTION_ESOP_DRIFT",
                        "evidence_json": json.dumps(
                            {
                                "sub_signal": "d09a_subaward_retention_and_esop_drift",
                                "entity_name_norm": rep["entity_name_norm"],
                                "early_median_passthrough_pct": round(early_pt * 100.0, 2),
                                "late_median_passthrough_pct": round(late_pt * 100.0, 2),
                                "passthrough_compression_pp": round(pt_drop_pp, 2),
                                "sga_drift_pp": round(sga_drift_pp, 2),
                                "new_esop_compliance_flag": new_esop_flag,
                                "years_observed": len(valid_pt),
                            }
                        ),
                    }
                )
        return leads

    # ---- Arm B: d09b_pre_termination_form4_cluster ----
    def _fetch_d09b_data(
        self, conn: duckdb.DuckDBPyConnection
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
        if not (self._view_exists(conn, "v_d09b_form4_sales") and self._view_exists(conn, "v_d09b_termination_events")):
            return {}, {}
        t_rows = conn.execute(
            """
            SELECT cik, ticker, ein, transaction_date, insider_name_norm, insider_title,
                   CAST(aff_10b5_1 AS BOOLEAN) AS aff_10b5_1,
                   CAST(transaction_value_usd AS DOUBLE) AS val_usd,
                   accession_number
            FROM v_d09b_form4_sales
            WHERE transaction_code = 'S'
              AND is_open_market_sale = TRUE
              AND transaction_date IS NOT NULL
              AND transaction_value_usd > 0
            ORDER BY cik, transaction_date
            """
        ).fetchall()
        trades_by_cik: dict[str, list[dict[str, Any]]] = {}
        for cik, tkr, ein, tdt, inm, ititle, b10b5, val, acc in t_rows:
            try:
                d_obj = date.fromisoformat(str(tdt)[:10])
            except ValueError:
                continue
            trades_by_cik.setdefault(str(cik), []).append(
                {
                    "cik": str(cik),
                    "ticker": str(tkr or ""),
                    "ein": str(ein) if ein else None,
                    "tx_date": d_obj,
                    "insider_name_norm": str(inm or ""),
                    "insider_title": str(ititle or ""),
                    "aff_10b5_1": bool(b10b5),
                    "val_usd": float(val or 0.0),
                    "accession_number": str(acc or ""),
                }
            )

        e_rows = conn.execute(
            """
            SELECT cik, ticker, ein, event_date, CAST(event_amount_usd AS DOUBLE) AS amt, event_source, award_id
            FROM v_d09b_termination_events
            WHERE event_date IS NOT NULL
              AND ABS(event_amount_usd) >= ?
            ORDER BY cik, event_date
            """,
            [self.min_event_usd],
        ).fetchall()
        events_by_cik: dict[str, list[dict[str, Any]]] = {}
        for cik, tkr, ein, edt, amt, esrc, aid in e_rows:
            try:
                d_obj = date.fromisoformat(str(edt)[:10])
            except ValueError:
                continue
            events_by_cik.setdefault(str(cik), []).append(
                {
                    "cik": str(cik),
                    "ticker": str(tkr or ""),
                    "ein": str(ein) if ein else None,
                    "event_date": d_obj,
                    "event_amount_usd": abs(float(amt or 0.0)),
                    "event_source": str(esrc or ""),
                    "award_id": str(aid or ""),
                }
            )
        return trades_by_cik, events_by_cik

    def _score_d09b(
        self,
        trades_by_cik: dict[str, list[dict[str, Any]]],
        events_by_cik: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        leads: list[dict[str, Any]] = []
        win = timedelta(days=self.pre_window_days)
        for cik, events in events_by_cik.items():
            trades = trades_by_cik.get(cik) or []
            if not trades:
                continue
            # Strictly discretionary open-market sales (Code 'S', excluding Code 'F' AND excluding aff10b5One == True)
            disc_trades = [t for t in trades if not t["aff_10b5_1"]]
            plan_trades = [t for t in trades if t["aff_10b5_1"]]
            if not disc_trades:
                continue
            # Deduplicate overlapping events within 45 days per CIK into distinct event clusters
            dedup_events: list[dict[str, Any]] = []
            for ev in sorted(events, key=lambda e: e["event_date"]):
                if not dedup_events or (ev["event_date"] - dedup_events[-1]["event_date"]).days > 45:
                    dedup_events.append(dict(ev))
                else:
                    dedup_events[-1]["event_amount_usd"] += ev["event_amount_usd"]

            # Compute issuer baseline 90-day discretionary open-market selling rate across full trade span
            span_days = max((trades[-1]["tx_date"] - trades[0]["tx_date"]).days, 180)
            total_disc_usd = sum(t["val_usd"] for t in disc_trades)
            expected_90d_usd = total_disc_usd * (self.pre_window_days / span_days)

            for ev in dedup_events:
                lo = ev["event_date"] - win
                hi = ev["event_date"] - timedelta(days=1)
                pre_disc = [t for t in disc_trades if lo <= t["tx_date"] <= hi]
                pre_plan = [t for t in plan_trades if lo <= t["tx_date"] <= hi]
                pre_disc_usd = sum(t["val_usd"] for t in pre_disc)
                # Count distinct insiders with material discretionary open-market sales (>= $100k each)
                by_insider_usd: dict[str, float] = {}
                for t in pre_disc:
                    if t["insider_name_norm"]:
                        by_insider_usd[t["insider_name_norm"]] = by_insider_usd.get(t["insider_name_norm"], 0.0) + t["val_usd"]
                distinct_insiders = {nm for nm, amt in by_insider_usd.items() if amt >= 100_000.0}
                surge_ratio = pre_disc_usd / max(expected_90d_usd, 1.0)
                if (
                    pre_disc_usd >= self.min_pre_sale_usd
                    and len(distinct_insiders) >= self.min_pre_sale_insiders
                    and surge_ratio >= 2.5
                ):
                    leads.append(
                        {
                            "detector_id": self.detector_id,
                            "canonical_entity_id": None,
                            "ein": ev["ein"],
                            "uei": None,
                            "award_identifier": f"D09B_FORM4:{ev['ticker'] or cik}:{ev['event_date'].isoformat()}",
                            "fiscal_year": ev["event_date"].year,
                            "constant_dollars": round(pre_disc_usd, 2),
                            "score": round(float(surge_ratio * np.log10(max(pre_disc_usd, 10.0))), 4),
                            "status_flag": "D09B_PRE_TERMINATION_FORM4_CLUSTER",
                            "evidence_json": json.dumps(
                                {
                                    "sub_signal": "d09b_pre_termination_form4_cluster",
                                    "cik": cik,
                                    "ticker": ev["ticker"],
                                    "event_date": ev["event_date"].isoformat(),
                                    "event_amount_usd": round(ev["event_amount_usd"], 2),
                                    "event_source": ev["event_source"],
                                    "pre_window_days": self.pre_window_days,
                                    "discretionary_open_sale_usd": round(pre_disc_usd, 2),
                                    "discretionary_insider_count": len(distinct_insiders),
                                    "insiders": sorted(distinct_insiders)[:8],
                                    "expected_90d_baseline_usd": round(expected_90d_usd, 2),
                                    "surge_ratio_vs_baseline": round(surge_ratio, 2),
                                    "rule_10b5_1_sale_usd_in_window": round(sum(t["val_usd"] for t in pre_plan), 2),
                                }
                            ),
                        }
                    )
        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        d09a_panel = self._fetch_d09a_panel(duckdb_conn)
        trades_by_cik, events_by_cik = self._fetch_d09b_data(duckdb_conn)
        leads = self._score_d09a(d09a_panel) + self._score_d09b(trades_by_cik, events_by_cik)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x unbiased permutation null: temporal shuffle on d09a + random non-event date windows on d09b."""
        d09a_panel = self._fetch_d09a_panel(duckdb_conn)
        trades_by_cik, events_by_cik = self._fetch_d09b_data(duckdb_conn)
        live_a = self._score_d09a(d09a_panel)
        live_b = self._score_d09b(trades_by_cik, events_by_cik)
        live_hits = len(live_a) + len(live_b)

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        for p in range(self.n_permutations):
            # 1. Permute fiscal years within each entity for d09a
            perm_a: dict[str, list[dict[str, Any]]] = {}
            for ek, pts in d09a_panel.items():
                order = rng.permutation(len(pts))
                perm_a[ek] = [
                    {
                        **pts[i],
                        "passthrough_ratio": pts[order[i]]["passthrough_ratio"],
                        "sga_ratio": pts[order[i]]["sga_ratio"],
                        "esop_flag": pts[order[i]]["esop_flag"],
                    }
                    for i in range(len(pts))
                ]
            # 2. Independently randomize trade dates within each issuer's trading calendar for d09b
            # (holds exact event dates, insider count, and dollar volumes fixed; tests temporal clustering in [-90, -1])
            perm_trades: dict[str, list[dict[str, Any]]] = {}
            for cik, trs in trades_by_cik.items():
                if not trs:
                    continue
                min_d = trs[0]["tx_date"]
                max_d = trs[-1]["tx_date"]
                span = max((max_d - min_d).days, 365)
                rand_offs = rng.integers(0, span + 1, size=len(trs))
                shuffled = [
                    {**t, "tx_date": min_d + timedelta(days=int(off))}
                    for t, off in zip(trs, rand_offs, strict=True)
                ]
                shuffled.sort(key=lambda x: x["tx_date"])
                perm_trades[cik] = shuffled

            null_counts[p] = len(self._score_d09a(perm_a)) + len(self._score_d09b(perm_trades, events_by_cik))

        null_mean = float(np.mean(null_counts))
        null_p95 = float(np.percentile(null_counts, 95))
        enrichment = (live_hits / null_p95) if null_p95 > 0 else (999.0 if live_hits > 0 else 0.0)
        fdr = min(1.0, null_mean / live_hits) if live_hits > 0 else 1.0
        passed = live_hits > 0 and fdr < 0.05 and enrichment >= 5.0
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
                "d09a_live_hits": len(live_a),
                "d09b_live_hits": len(live_b),
                "d09a_eligible_entities": len(d09a_panel),
                "d09b_event_ciks": len(events_by_cik),
            },
        )
