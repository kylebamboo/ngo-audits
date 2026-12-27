"""d04_capacity_and_notch_bunching: Uncensored federal notch bunching, missing Single Audits, & Schedule-R-collapsed >90hr/wk Part VII."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
from scipy import stats

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)


def compute_notch_z_score(
    values: np.ndarray,
    threshold: float,
    *,
    bandwidth: float = 50_000.0,
) -> tuple[float, float, int, int]:
    """Local binned density discontinuity test immediately below vs. above a regulatory cliff."""
    below = int(np.sum((values >= threshold - bandwidth) & (values < threshold)))
    above = int(np.sum((values >= threshold) & (values < threshold + bandwidth)))
    total = below + above
    if total < 20:
        return 0.0, 1.0, below, above
    z = (below - 0.5 * total) / math.sqrt(0.25 * total)
    p_val = float(stats.norm.sf(z))
    return float(z), p_val, below, above


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class CapacityAndNotchBunchingDetector(DetectorPlugin):
    """Test uncensored federal Single Audit cliffs, missing Single Audits, and Schedule-R-collapsed >90hr/wk claims."""

    detector_id = "d04_capacity_and_notch_bunching"
    description = (
        "Tests uncensored federal outlay & scoped 1e bunching below Single Audit cliffs ($500k/$750k/$1M, "
        "falsified at $600k/$850k placebos), flags missing Single Audits above era thresholds, and sums "
        "Part VII weekly hours strictly across unrelated (Schedule-R-collapsed) EIN clusters with geo/name corroboration."
    )

    def __init__(
        self,
        *,
        max_weekly_hours: float = 90.0,
        bandwidth: float = 40_000.0,
        alpha: float = 0.01,
    ) -> None:
        self.max_weekly_hours = max_weekly_hours
        self.bandwidth = bandwidth
        self.alpha = alpha

    def _run_notch_tests(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Evaluate real regulatory cliffs and placebos on uncensored federal outlays and/or scoped 1e."""
        tables = {r[0] for r in duckdb_conn.execute("SHOW TABLES").fetchall()}
        results: list[dict[str, Any]] = []

        # Series A: pure federal annual outlays + sub-awards (USAspending FY2019-2026)
        if "v_d04_federal_outlays" in tables:
            specs_fed = [
                ("FED_OUTLAY_750K_2019_2024", 750_000.0, 2019, 2024, False),
                ("FED_OUTLAY_1000K_2025_2026", 1_000_000.0, 2025, 2026, False),
                ("FED_PLACEBO_600K_2019_2024", 600_000.0, 2019, 2024, True),
                ("FED_PLACEBO_850K_2019_2024", 850_000.0, 2019, 2024, True),
            ]
            for label, thresh, y0, y1, is_placebo in specs_fed:
                vals = np.array(
                    [
                        float(r[0])
                        for r in duckdb_conn.execute(
                            f"""
                            SELECT CAST(federal_outlays AS DOUBLE)
                            FROM v_d04_federal_outlays
                            WHERE fiscal_year BETWEEN {y0} AND {y1}
                              AND federal_outlays BETWEEN {thresh - self.bandwidth} AND {thresh + self.bandwidth}
                            """
                        ).fetchall()
                    ],
                    dtype=np.float64,
                )
                z, p_val, below, above = compute_notch_z_score(vals, thresh, bandwidth=self.bandwidth)
                results.append(
                    {
                        "series": "USASPENDING_FEDERAL_OUTLAYS",
                        "label": label,
                        "threshold": thresh,
                        "is_placebo": is_placebo,
                        "z_score": round(z, 4),
                        "p_value": round(p_val, 6),
                        "below_count": below,
                        "above_count": above,
                    }
                )

        # Series B: uncensored Part VIII 1e scoped to federal/foreign-assistance NGO cohort
        if "v_d04_expenditures" in tables:
            specs = [
                ("SCOPED_1E_500K_2004_2014", 500_000.0, 2004, 2014, False),
                ("SCOPED_1E_750K_2015_2024", 750_000.0, 2015, 2024, False),
                ("SCOPED_1E_PLACEBO_600K", 600_000.0, 2015, 2024, True),
                ("SCOPED_1E_PLACEBO_850K", 850_000.0, 2015, 2024, True),
            ]
            for label, thresh, y0, y1, is_placebo in specs:
                vals = np.array(
                    [
                        float(r[0])
                        for r in duckdb_conn.execute(
                            f"""
                            SELECT CAST(total_expended AS DOUBLE)
                            FROM v_d04_expenditures
                            WHERE audit_year BETWEEN {y0} AND {y1}
                              AND total_expended BETWEEN {thresh - self.bandwidth} AND {thresh + self.bandwidth}
                            """
                        ).fetchall()
                    ],
                    dtype=np.float64,
                )
                z, p_val, below, above = compute_notch_z_score(vals, thresh, bandwidth=self.bandwidth)
                results.append(
                    {
                        "series": "SCOPED_990_LINE_1E",
                        "label": label,
                        "threshold": thresh,
                        "is_placebo": is_placebo,
                        "z_score": round(z, 4),
                        "p_value": round(p_val, 6),
                        "below_count": below,
                        "above_count": above,
                    }
                )
        return results

    def _run_missing_single_audits(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Flag US_501C3 NGOs (audit_year <= 2024) exceeding 1.25x era threshold on outlays/rolling avg with zero cluster FAC audit."""
        tables = {r[0] for r in duckdb_conn.execute("SHOW TABLES").fetchall()}
        if not {"v_d04_federal_outlays", "v_d04_fac_filers"} <= tables:
            return []

        # Build Schedule R related-EIN connected components to detect consolidated parent/sister Single Audits.
        uf = _UnionFind()
        if "v_d04_schedule_r_edges" in tables:
            for e1, e2 in duckdb_conn.execute(
                "SELECT ein, related_ein FROM v_d04_schedule_r_edges WHERE ein IS NOT NULL AND related_ein IS NOT NULL"
            ).fetchall():
                uf.union(str(e1), str(e2))

        audited_clusters_by_year: set[tuple[str, int]] = set()
        for ein, yr in duckdb_conn.execute(
            "SELECT auditee_ein, audit_year FROM v_d04_fac_filers WHERE auditee_ein IS NOT NULL AND audit_year IS NOT NULL"
        ).fetchall():
            audited_clusters_by_year.add((uf.find(str(ein)), int(yr)))

        cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d04_federal_outlays").fetchall()}
        basis_col = "outlay_basis" if "outlay_basis" in cols else "'DIRECT_OUTLAY_OR_ROLLING_AVG'"

        q = f"""
            SELECT
                o.canonical_entity_id,
                o.ein,
                o.uei,
                o.fiscal_year,
                CAST(o.federal_outlays AS DOUBLE) AS federal_outlays,
                {basis_col} AS outlay_basis,
                CASE
                    WHEN o.fiscal_year >= 2016 THEN 937500.0
                    ELSE 625000.0
                END AS margin_cutoff
            FROM v_d04_federal_outlays o
            WHERE o.entity_class = 'US_501C3'
              AND o.ein IS NOT NULL
              AND o.fiscal_year <= 2024
              AND o.federal_outlays > (
                  CASE
                      WHEN o.fiscal_year >= 2016 THEN 937500.0
                      ELSE 625000.0
                  END
              )
        """
        leads = []
        for cid, ein, uei, fy, outlays, basis, cutoff in duckdb_conn.execute(q).fetchall():
            cluster = uf.find(str(ein))
            # Check exact audit_year and adjacent year (+/-1) for fiscal-year cutoff alignment across full Schedule R cluster.
            if any((cluster, int(fy) + delta) in audited_clusters_by_year for delta in (0, 1)):
                continue
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": str(cid) if cid else None,
                    "ein": str(ein),
                    "uei": str(uei) if uei else None,
                    "award_identifier": f"MISSING_FAC:{ein}:{fy}",
                    "fiscal_year": int(fy),
                    "constant_dollars": float(outlays),
                    "score": round(float(outlays) / float(cutoff), 4),
                    "status_flag": "MISSING_SINGLE_AUDIT",
                    "evidence_json": json.dumps(
                        {
                            "ein": str(ein),
                            "fiscal_year": int(fy),
                            "federal_outlays_usd": round(float(outlays), 2),
                            "outlay_basis": str(basis),
                            "era_margin_cutoff_usd": float(cutoff),
                            "schedule_r_cluster_audited": False,
                        }
                    ),
                }
            )
        return leads

    def _run_capacity_hours(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Sum Part VII AverageHoursPerWeekRt strictly across UNRELATED Schedule-R clusters with geo/name lock."""
        tables = {r[0] for r in duckdb_conn.execute("SHOW TABLES").fetchall()}
        if "v_d04_part7_officers" not in tables:
            return []

        # Build Schedule R related-EIN connected components if available.
        uf = _UnionFind()
        if "v_d04_schedule_r_edges" in tables:
            for e1, e2 in duckdb_conn.execute(
                "SELECT ein, related_ein FROM v_d04_schedule_r_edges WHERE ein IS NOT NULL AND related_ein IS NOT NULL"
            ).fetchall():
                uf.union(str(e1), str(e2))

        p7_cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d04_part7_officers").fetchall()}
        zip_expr = "substr(COALESCE(zip5, ''), 1, 3)" if "zip5" in p7_cols else "''"
        state_expr = "COALESCE(state, '')" if "state" in p7_cols else "''"
        title_filter = (
            "AND NOT REGEXP_MATCHES(UPPER(COALESCE(title, '')), "
            "'FORMER|UNTIL|FROM|BEG|THRU|PART[- ]?YEAR|RESIGN|END|AS OF|AS ON|TO [0-9]')"
            if "title" in p7_cols
            else ""
        )

        rows = duckdb_conn.execute(
            f"""
            SELECT
                ein,
                tax_year,
                person_name_norm,
                CAST(avg_hours_per_week AS DOUBLE) AS hrs_this_org,
                CAST(COALESCE(reportable_comp_org, 0.0) AS DOUBLE) AS comp_org,
                {zip_expr} AS zip3,
                {state_expr} AS state
            FROM v_d04_part7_officers
            WHERE person_name_norm IS NOT NULL
              AND length(person_name_norm) >= 5
              AND avg_hours_per_week > 0
              {title_filter}
            """
        ).fetchall()

        # Group by (person_name_norm, tax_year) -> collapse by Schedule R cluster (take max within sister cluster).
        grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        for ein, ty, pname, hrs, comp, zip3, state in rows:
            cluster = uf.find(str(ein))
            key = (str(pname), int(ty) if ty is not None else 0)
            entry = grouped[key].get(cluster)
            if entry is None:
                grouped[key][cluster] = {
                    "eins": {str(ein)},
                    "max_hrs": float(hrs),
                    "comp": float(comp),
                    "zip3s": {str(zip3)} if zip3 else set(),
                    "states": {str(state)} if state else set(),
                }
            else:
                entry["eins"].add(str(ein))
                entry["max_hrs"] = max(entry["max_hrs"], float(hrs))
                entry["comp"] += float(comp)
                if zip3:
                    entry["zip3s"].add(str(zip3))
                if state:
                    entry["states"].add(str(state))

        leads: list[dict[str, Any]] = []
        for (pname, ty), clusters in grouped.items():
            if len(clusters) < 2:
                continue
            # Require paid compensation at >= 2 unrelated clusters so volunteer/mid-year transitions don't false-positive.
            paid_clusters = sum(1 for c in clusters.values() if c["comp"] > 0.0)
            if paid_clusters < 2:
                continue
            total_unrelated_hrs = sum(c["max_hrs"] for c in clusters.values())
            if total_unrelated_hrs <= self.max_weekly_hours:
                continue

            # Homonym suppression (Code-as-Memory distilled): require a true middle name/initial OR shared ZIP3.
            # Never treat surname particles (e.g., "KELLY O BRIEN" from "O'Brien", "DE LA", "VAN") as middle initials.
            _surname_particles = {"O", "MC", "MAC", "DE", "LA", "ST", "VAN", "VON", "DA", "DI", "DEL", "SAN", "LE"}
            tokens = pname.split()
            middle_tokens = [t for t in tokens[1:-1] if t not in _surname_particles]
            has_middle_token = len(middle_tokens) >= 1
            all_zip3s = [c["zip3s"] for c in clusters.values() if c["zip3s"]]
            all_states = [c["states"] for c in clusters.values() if c["states"]]
            shared_zip3 = len(all_zip3s) >= 2 and bool(set.intersection(*all_zip3s))
            shared_state = len(all_states) >= 2 and bool(set.intersection(*all_states))
            has_geo_data = bool(all_zip3s)

            if has_geo_data and not (shared_zip3 or has_middle_token):
                continue

            all_eins = sorted({e for c in clusters.values() for e in c["eins"]})
            total_comp = sum(c["comp"] for c in clusters.values())
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": None,
                    "ein": all_eins[0],
                    "uei": None,
                    "award_identifier": f"OFFICER:{pname}:{ty}",
                    "fiscal_year": ty,
                    "constant_dollars": round(total_comp, 2),
                    "score": round(total_unrelated_hrs, 2),
                    "status_flag": "EXCESS_CONCURRENT_WEEKLY_HOURS",
                    "evidence_json": json.dumps(
                        {
                            "person_name_norm": pname,
                            "unrelated_cluster_count": len(clusters),
                            "eins": all_eins,
                            "total_unrelated_weekly_hours": round(total_unrelated_hrs, 2),
                            "total_comp_usd": round(total_comp, 2),
                            "corroboration": {
                                "has_middle_token": has_middle_token,
                                "shared_zip3": shared_zip3,
                                "shared_state": shared_state,
                            },
                        }
                    ),
                }
            )
        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        leads = self._run_capacity_hours(duckdb_conn) + self._run_missing_single_audits(duckdb_conn)
        for res in self._run_notch_tests(duckdb_conn):
            if not res["is_placebo"] and res["p_value"] < self.alpha and res["z_score"] > 0:
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": None,
                        "ein": None,
                        "uei": None,
                        "award_identifier": res["label"],
                        "fiscal_year": None,
                        "constant_dollars": float(res["threshold"]),
                        "score": float(res["z_score"]),
                        "status_flag": "REGULATORY_NOTCH_BUNCHING",
                        "evidence_json": json.dumps(res),
                    }
                )
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        notch_results = self._run_notch_tests(duckdb_conn)
        real_hits = [r for r in notch_results if not r["is_placebo"] and r["p_value"] < self.alpha and r["z_score"] > 0]
        placebo_fps = [r for r in notch_results if r["is_placebo"] and r["p_value"] < self.alpha and r["z_score"] > 0]
        hour_leads = self._run_capacity_hours(duckdb_conn)
        missing_audits = self._run_missing_single_audits(duckdb_conn)

        min_p = min((r["p_value"] for r in notch_results if not r["is_placebo"]), default=1.0)
        total_live = len(real_hits) + len(hour_leads) + len(missing_audits)
        passed = total_live > 0 and len(placebo_fps) == 0

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="DENSITY_DISCONTINUITY",
            passed=passed,
            live_hit_count=total_live,
            p_value=min_p,
            clean_control_fp=len(placebo_fps),
            details={
                "notch_tests": notch_results,
                "excess_hour_leads": len(hour_leads),
                "missing_single_audit_leads": len(missing_audits),
            },
        )
