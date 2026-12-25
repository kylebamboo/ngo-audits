"""d02_termination_ledger_mismatch: Cent-exact DOGE receipts vs. USAspending lifecycle reconciliation."""

from __future__ import annotations

import json
import math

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
        txn_cols = {str(r[0]).lower() for r in duckdb_conn.execute("DESCRIBE v_prime_txns").fetchall()}
        ceil_expr = (
            "CAST(ROUND(SUM(COALESCE(base_and_all_options_value, 0.0)), 2) AS DECIMAL(18, 2))"
            if "base_and_all_options_value" in txn_cols
            else "CAST(0.00 AS DECIMAL(18, 2))"
        )
        base_mod_expr = (
            "BOOL_OR(modification_number IS NULL OR TRIM(CAST(modification_number AS VARCHAR)) IN ('', '0', '0000', '00', 'P00000') "
            "OR UPPER(TRIM(COALESCE(CAST(action_type_code AS VARCHAR), ''))) = 'A')"
            if ("modification_number" in txn_cols and "action_type_code" in txn_cols)
            else "TRUE"
        )
        q = f"""
            WITH award_ceilings AS (
                SELECT
                    generated_unique_award_id,
                    {ceil_expr} AS cum_ceiling_usd,
                    COALESCE({base_mod_expr}, TRUE) AS has_base_mod_0
                FROM v_prime_txns
                WHERE generated_unique_award_id IS NOT NULL
                GROUP BY generated_unique_award_id
            ),
            post_term_mods AS (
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
                    COALESCE(pm.post_cutoff_ob, CAST(0.00 AS DECIMAL(18, 2))) AS post_cutoff_ob,
                    COALESCE(ac.cum_ceiling_usd, CAST(0.00 AS DECIMAL(18, 2))) AS cum_ceiling_usd,
                    COALESCE(ac.has_base_mod_0, TRUE) AS has_base_mod_0
                FROM v_bridge_doge b
                LEFT JOIN v_idv_family f
                    ON b.award_bucket = 'IDV_PARENT'
                   AND b.generated_unique_award_id = f.idv_unique_award_id
                LEFT JOIN post_term_mods pm ON b.doge_row_id = pm.doge_row_id
                LEFT JOIN award_ceilings ac ON b.generated_unique_award_id = ac.generated_unique_award_id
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
                CAST(cum_ceiling_usd AS DOUBLE) AS cum_ceiling_usd,
                has_base_mod_0,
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
                cum_ceil,
                has_base_mod_0,
                f_over,
                f_exp,
                f_post,
            ) = r
            outlays_exceed_fabs = bool(outlay_status != "UNKNOWN_PRE_FILE_C" and cum_out > net_ob + 1.0)
            fabs_left_truncated = bool((not bool(has_base_mod_0)) or outlays_exceed_fabs)
            flags = []
            decimal_shift_factor: int | None = None
            decimal_shift_overstated_usd: float | None = None
            if f_over:
                flags.append("OVERCLAIM_UNFUNDED_OR_OUTLAYED")
                denom_base = (
                    max(net_ob, cum_ceil, idv_ch_ob + max(0.0, idv_unex))
                    if bucket == "IDV_PARENT"
                    else max(net_ob, cum_ceil)
                )
                if claimed_sav > denom_base > 0.0:
                    log_r = math.log10(claimed_sav / denom_base)
                    nearest_pow = round(log_r)
                    if nearest_pow in (1, 2, 3) and abs(log_r - nearest_pow) <= 0.05:
                        decimal_shift_factor = int(10**nearest_pow)
                        decimal_shift_overstated_usd = round(claimed_sav - denom_base, 2)
                        flags.append("DECIMAL_SHIFT_OVERCLAIM")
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
                            "cumulative_ceiling_usd": cum_ceil,
                            "cumulative_outlays": cum_out,
                            "idv_children_obligated": idv_ch_ob,
                            "idv_unexercised_ceiling": idv_unex,
                            "post_term_net_obligation": post_mod,
                            "decimal_shift_power10": decimal_shift_factor,
                            "decimal_shift_overstated_usd": decimal_shift_overstated_usd,
                            "has_base_mod_0": bool(has_base_mod_0),
                            "outlays_exceed_fabs": outlays_exceed_fabs,
                            "fabs_left_truncated_risk": fabs_left_truncated,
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
