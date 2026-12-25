"""d02_termination_ledger_mismatch: Cent-exact DOGE receipts vs. USAspending lifecycle reconciliation."""

from __future__ import annotations

import json

import duckdb
import pyarrow as pa

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)


class TerminationLedgerMismatchDetector(DetectorPlugin):
    """Deterministic cent-exact reconciliation between doge_receipts and USAspending rollups."""

    detector_id = "d02_termination_ledger_mismatch"
    description = (
        "Flags (a) claimed savings exceeding unliquidated obligations or relying on unfunded IDV ceilings, "
        "(b) awards expired before 2025-01-20, and (c) positive obligation modifications after termination."
    )

    def __init__(self, *, cutoff_date: str = "2025-01-20") -> None:
        self.cutoff_date = cutoff_date

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        """Expects registered views: v_bridge_doge, v_idv_family, v_prime_txns."""
        q = f"""
            WITH post_term_mods AS (
                SELECT
                    b.doge_row_id,
                    COALESCE(
                        SUM(CAST(ROUND(COALESCE(t.federal_action_obligation, 0.0), 2) AS DECIMAL(18, 2))),
                        CAST(0.00 AS DECIMAL(18, 2))
                    ) AS post_term_net_ob,
                    COALESCE(
                        SUM(
                            CASE WHEN t.action_date >= '{self.cutoff_date}'
                                 THEN CAST(ROUND(COALESCE(t.federal_action_obligation, 0.0), 2) AS DECIMAL(18, 2))
                                 ELSE CAST(0.00 AS DECIMAL(18, 2)) END
                        ),
                        CAST(0.00 AS DECIMAL(18, 2))
                    ) AS post_cutoff_ob
                FROM v_bridge_doge b
                LEFT JOIN v_prime_txns t
                    ON b.generated_unique_award_id = t.generated_unique_award_id
                   AND b.deleted_date IS NOT NULL
                   AND t.action_date > b.deleted_date
                WHERE b.join_status IN ('UNIQUE_MATCH', 'UNIQUE_HEURISTIC_GRANT_MATCH')
                GROUP BY b.doge_row_id
            ),
            joined AS (
                SELECT
                    b.doge_row_id,
                    b.kind,
                    b.agency,
                    b.award_identifier,
                    b.generated_unique_award_id,
                    b.award_bucket,
                    b.deleted_date,
                    CAST(ROUND(COALESCE(b.claimed_value, 0.0), 2) AS DECIMAL(18, 2)) AS claimed_value,
                    CAST(ROUND(COALESCE(b.claimed_savings, 0.0), 2) AS DECIMAL(18, 2)) AS claimed_savings,
                    CAST(ROUND(COALESCE(b.net_obligated, 0.0), 2) AS DECIMAL(18, 2)) AS net_obligated,
                    CAST(ROUND(COALESCE(b.cumulative_outlays, 0.0), 2) AS DECIMAL(18, 2)) AS cumulative_outlays,
                    b.outlay_status,
                    b.period_of_performance_current_end_date AS pop_end,
                    CAST(ROUND(COALESCE(f.children_net_obligated, 0.0), 2) AS DECIMAL(18, 2)) AS idv_children_ob,
                    CAST(ROUND(COALESCE(f.children_known_outlays, 0.0), 2) AS DECIMAL(18, 2)) AS idv_children_outlay,
                    CAST(ROUND(COALESCE(f.idv_unexercised_ceiling, 0.0), 2) AS DECIMAL(18, 2)) AS idv_unexercised_ceiling,
                    COALESCE(pm.post_term_net_ob, CAST(0.00 AS DECIMAL(18, 2))) AS post_term_net_ob,
                    COALESCE(pm.post_cutoff_ob, CAST(0.00 AS DECIMAL(18, 2))) AS post_cutoff_ob
                FROM v_bridge_doge b
                LEFT JOIN v_idv_family f
                    ON b.award_bucket = 'IDV_PARENT'
                   AND b.generated_unique_award_id = f.idv_unique_award_id
                LEFT JOIN post_term_mods pm ON b.doge_row_id = pm.doge_row_id
                WHERE b.join_status IN ('UNIQUE_MATCH', 'UNIQUE_HEURISTIC_GRANT_MATCH')
            ),
            evaluated AS (
                SELECT
                    *,
                    CASE
                        WHEN award_bucket = 'IDV_PARENT' THEN
                            (claimed_savings > (net_obligated + idv_children_ob - idv_children_outlay))
                        WHEN outlay_status <> 'UNKNOWN_PRE_FILE_C' THEN
                            (claimed_savings > (net_obligated - cumulative_outlays))
                        ELSE
                            (claimed_savings > net_obligated)
                    END AS flag_overclaim,
                    (pop_end IS NOT NULL AND pop_end < '{self.cutoff_date}' AND post_cutoff_ob <= CAST(0.00 AS DECIMAL(18, 2)))
                        AS flag_pre_cutoff_expired,
                    (post_term_net_ob > CAST(0.00 AS DECIMAL(18, 2))) AS flag_post_term_pos_mod
                FROM joined
            )
            SELECT
                generated_unique_award_id,
                award_identifier,
                agency,
                award_bucket,
                outlay_status,
                deleted_date,
                pop_end,
                CAST(claimed_savings AS DOUBLE) AS claimed_savings,
                CAST(net_obligated AS DOUBLE) AS net_obligated,
                CAST(cumulative_outlays AS DOUBLE) AS cumulative_outlays,
                CAST(idv_children_ob AS DOUBLE) AS idv_children_ob,
                CAST(idv_unexercised_ceiling AS DOUBLE) AS idv_unexercised_ceiling,
                CAST(post_term_net_ob AS DOUBLE) AS post_term_net_ob,
                flag_overclaim,
                flag_pre_cutoff_expired,
                flag_post_term_pos_mod
            FROM evaluated
            WHERE flag_overclaim OR flag_pre_cutoff_expired OR flag_post_term_pos_mod
        """
        rows = duckdb_conn.execute(q).fetchall()
        if not rows:
            return empty_leads_table()

        leads = []
        for r in rows:
            (
                uniq_id,
                awd_id,
                agency,
                bucket,
                outlay_status,
                deleted_date,
                pop_end,
                claimed_sav,
                net_ob,
                cum_out,
                idv_ch_ob,
                idv_unex,
                post_mod,
                f_over,
                f_exp,
                f_post,
            ) = r
            flags = []
            if f_over:
                flags.append("OVERCLAIM_UNFUNDED_OR_OUTLAYED")
            if f_exp:
                flags.append("EXPIRED_PRE_2025_01_20")
            if f_post:
                flags.append("POST_TERMINATION_POSITIVE_MOD")

            unliq = (net_ob - cum_out) if outlay_status != "UNKNOWN_PRE_FILE_C" else net_ob
            excess = max(0.0, claimed_sav - max(0.0, unliq)) if f_over else 0.0
            score = float(len(flags)) + (excess / 1_000_000.0) + (max(0.0, post_mod) / 1_000_000.0)
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": None,
                    "ein": None,
                    "uei": None,
                    "award_identifier": str(uniq_id),
                    "fiscal_year": 2025,
                    "constant_dollars": float(claimed_sav),
                    "score": round(score, 4),
                    "status_flag": "|".join(flags),
                    "evidence_json": json.dumps(
                        {
                            "raw_award_identifier": awd_id,
                            "agency": agency,
                            "award_bucket": bucket,
                            "outlay_status": outlay_status,
                            "deleted_date": deleted_date,
                            "pop_end": pop_end,
                            "claimed_savings": claimed_sav,
                            "net_obligated": net_ob,
                            "cumulative_outlays": cum_out,
                            "idv_children_obligated": idv_ch_ob,
                            "idv_unexercised_ceiling": idv_unex,
                            "post_term_net_obligation": post_mod,
                        }
                    ),
                }
            )
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(
        self,
        duckdb_conn: duckdb.DuckDBPyConnection,
        *,
        expected_positive_ids: set[str] | None = None,
        clean_control_ids: set[str] | None = None,
    ) -> ValidationReport:
        """Deterministic reconciliation gate: 100% GAO-26-108615 recall and 0 clean-control FPs."""
        leads = self.run(duckdb_conn)
        flagged_ids = set(leads.column("award_identifier").to_pylist()) if leads.num_rows > 0 else set()

        recall: float | None = None
        if expected_positive_ids:
            recall = len(flagged_ids & expected_positive_ids) / len(expected_positive_ids)

        fp_count: int | None = None
        if clean_control_ids is not None:
            fp_count = len(flagged_ids & clean_control_ids)

        passed = True
        if recall is not None and recall < 1.0:
            passed = False
        if fp_count is not None and fp_count > 0:
            passed = False

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="DETERMINISTIC_RECONCILIATION",
            passed=passed,
            live_hit_count=leads.num_rows,
            seeded_recall=recall,
            clean_control_fp=fp_count,
            details={"flagged_award_ids": sorted(flagged_ids)[:25]},
        )
