"""d08_redaction_share_drift: Within-cell (awarding_office, country) masked-obligation step-jump detector."""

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


class RedactionShareDriftDetector(DetectorPlugin):
    """Flag clean, persistent within-cell (awarding_office_code, pop_country_code) shifts into REDACTED_AGGREGATE_BUCKET.

    Tests whether a cell transitioned cleanly from a low-masking baseline (>= 3 consecutive prior years) into a
    sustained high-masking terminal regime (>= 2 consecutive trailing years each >= +25 pp above baseline median
    and >= $10M masked obligation delta), with zero prior spikes. Standing conflict zones with stable high masking
    and noisy one-year blips do not trigger.
    """

    detector_id = "d08_redaction_share_drift"
    description = (
        "Flags (awarding_office_code, pop_country_code) cells undergoing a clean sustained transition (>= 2 "
        "trailing years vs >= 3 low-masking prior years) where redacted-recipient share jumps >= +25 pp and "
        ">= $10M masked obligation delta per year."
    )

    def __init__(
        self,
        *,
        min_share_jump: float = 0.25,
        min_masked_delta_usd: float = 10_000_000.0,
        min_prior_years: int = 3,
        min_tail_years: int = 2,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_share_jump = min_share_jump
        self.min_masked_delta_usd = min_masked_delta_usd
        self.min_prior_years = min_prior_years
        self.min_tail_years = min_tail_years
        self.min_cell_years = min_prior_years + min_tail_years
        self.n_permutations = n_permutations
        self.seed = seed

    def _fetch_cells(self, duckdb_conn: duckdb.DuckDBPyConnection) -> dict[tuple[str, str], list[dict[str, Any]]]:
        rows = duckdb_conn.execute(
            """
            SELECT
                COALESCE(awarding_office_code, 'UNKNOWN_OFFICE') AS office_code,
                COALESCE(awarding_office_name, '') AS office_name,
                COALESCE(pop_country_code, 'UNK') AS country_code,
                CAST(fiscal_year AS INTEGER) AS fiscal_year,
                CAST(total_obligated_const_2026 AS DOUBLE) AS total_usd,
                CAST(redacted_obligated_const_2026 AS DOUBLE) AS redacted_usd
            FROM v_d08_redaction_panel
            WHERE fiscal_year IS NOT NULL
              AND total_obligated_const_2026 > 0
            ORDER BY 1, 3, 4
            """
        ).fetchall()
        by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for off_c, off_n, ctry, fy, tot, red in rows:
            tot_f = float(tot)
            red_f = max(0.0, float(red or 0.0))
            by_cell.setdefault((str(off_c), str(ctry)), []).append(
                {
                    "office_code": str(off_c),
                    "office_name": str(off_n or off_c),
                    "country_code": str(ctry),
                    "fiscal_year": int(fy),
                    "total_usd": tot_f,
                    "redacted_usd": red_f,
                    "redaction_share": min(1.0, red_f / tot_f) if tot_f > 0 else 0.0,
                }
            )
        return {k: v for k, v in by_cell.items() if len(v) >= self.min_cell_years}

    def _score_cells(self, by_cell: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        leads: list[dict[str, Any]] = []
        for (off_c, ctry), pts in by_cell.items():
            n_pts = len(pts)
            if n_pts < self.min_cell_years:
                continue
            # Scan for the longest clean persistent regime shift into the trailing k_tail years
            best_hit: dict[str, Any] | None = None
            for k_tail in range(self.min_tail_years, n_pts - self.min_prior_years + 1):
                prior = pts[:-k_tail]
                tail = pts[-k_tail:]
                base_share = float(np.median([p["redaction_share"] for p in prior]))
                base_red_usd = float(np.median([p["redacted_usd"] for p in prior]))
                tail_ok = all(
                    (p["redaction_share"] - base_share) >= self.min_share_jump
                    and (p["redacted_usd"] - base_red_usd) >= self.min_masked_delta_usd
                    for p in tail
                )
                prior_clean = all((p["redaction_share"] - base_share) < self.min_share_jump for p in prior)
                if tail_ok and prior_clean:
                    tail_mean_share = float(np.mean([p["redaction_share"] for p in tail]))
                    share_jump = tail_mean_share - base_share
                    cum_delta_usd = float(sum(p["redacted_usd"] - base_red_usd for p in tail))
                    best_hit = {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": None,
                        "ein": None,
                        "uei": None,
                        "award_identifier": f"REDACTION_DRIFT:{off_c}:{ctry}:FY{tail[0]['fiscal_year']}-{tail[-1]['fiscal_year']}",
                        "fiscal_year": tail[-1]["fiscal_year"],
                        "constant_dollars": round(cum_delta_usd, 2),
                        "score": round(float(share_jump * 100.0 * np.log10(max(cum_delta_usd, 10.0))), 4),
                        "status_flag": "REDACTION_SHARE_STEP_SURGE",
                        "evidence_json": json.dumps(
                            {
                                "awarding_office_code": off_c,
                                "awarding_office_name": tail[-1]["office_name"],
                                "pop_country_code": ctry,
                                "transition_start_fy": tail[0]["fiscal_year"],
                                "transition_end_fy": tail[-1]["fiscal_year"],
                                "prior_years_count": len(prior),
                                "tail_years_count": len(tail),
                                "baseline_median_redaction_share": round(base_share, 4),
                                "tail_mean_redaction_share": round(tail_mean_share, 4),
                                "redaction_share_jump_pp": round(share_jump * 100.0, 2),
                                "baseline_median_redacted_usd": round(base_red_usd, 2),
                                "tail_cumulative_redacted_delta_usd": round(cum_delta_usd, 2),
                                "tail_cumulative_total_usd": round(float(sum(p["total_usd"] for p in tail)), 2),
                            }
                        ),
                    }
                    break
            if best_hit is not None:
                leads.append(best_hit)
        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        by_cell = self._fetch_cells(duckdb_conn)
        leads = self._score_cells(by_cell)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x within-cell fiscal-year permutation gate testing whether step surges exceed temporal-shuffle null."""
        by_cell = self._fetch_cells(duckdb_conn)
        live_leads = self._score_cells(by_cell)
        live_hits = len(live_leads)

        # Exact lossless pruning: cells whose peak redacted_usd < min_masked_delta_usd can NEVER trigger under any permutation.
        active_cells = {
            k: v
            for k, v in by_cell.items()
            if max(p["redacted_usd"] for p in v) >= self.min_masked_delta_usd
        }

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        for p in range(self.n_permutations):
            perm_cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for k, pts in active_cells.items():
                order = rng.permutation(len(pts))
                perm_cells[k] = [
                    {
                        **pts[i],
                        "total_usd": pts[order[i]]["total_usd"],
                        "redacted_usd": pts[order[i]]["redacted_usd"],
                        "redaction_share": pts[order[i]]["redaction_share"],
                    }
                    for i in range(len(pts))
                ]
            null_counts[p] = len(self._score_cells(perm_cells))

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
                "eligible_cells": len(by_cell),
                "min_share_jump": self.min_share_jump,
                "min_masked_delta_usd": self.min_masked_delta_usd,
            },
        )
