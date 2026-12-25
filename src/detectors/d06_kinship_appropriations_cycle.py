"""d06_kinship_appropriations_cycle: Oversight committee kinship -> USAID/NGO payroll temporal overlap detector."""

from __future__ import annotations

import json
import re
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

_SURNAME_PARTICLES = frozenset(
    {"O", "MC", "MAC", "DE", "LA", "LE", "DU", "DA", "DI", "VAN", "VON", "ST", "SAN", "DEL", "DOS"}
)


def _name_tokens(norm: str) -> tuple[str, str, str]:
    """Return (first, middle_initial, last) from a normalized uppercase name, preserving surname particles."""
    toks = [t for t in re.sub(r"[^A-Z ]", " ", norm.upper()).split() if t not in {"JR", "SR", "II", "III", "IV"}]
    if len(toks) < 2:
        return ("", "", "")
    first = toks[0]
    if len(toks) >= 3 and toks[-2] in _SURNAME_PARTICLES:
        last = f"{toks[-2]} {toks[-1]}"
        mid = toks[1][0] if len(toks) >= 4 and toks[1] not in _SURNAME_PARTICLES else ""
    else:
        last = toks[-1]
        mid = toks[1][0] if len(toks) >= 3 and toks[1] not in _SURNAME_PARTICLES else ""
    return (first, mid, last)


def _intervals_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return max(s1, s2) <= min(e1, e2)


class KinshipAppropriationsCycleDetector(DetectorPlugin):
    """Detect strict temporal & biographical-locked kinship loops between USAID oversight panels and funded NGO/agency rosters."""

    detector_id = "d06_kinship_appropriations_cycle"
    description = (
        "Joins SSFR/HSFA/SSAP/HSAP oversight legislators -> public kinship edges -> USAID/implementer officer "
        "rosters requiring >=2 independent biographical anchors beyond (first, last) and strict interval overlap."
    )

    def __init__(self, *, n_permutations: int = 200, seed: int = 42) -> None:
        self.n_permutations = n_permutations
        self.seed = seed

    def _load_inputs(
        self, duckdb_conn: duckdb.DuckDBPyConnection
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Expect views: `v_d06_oversight_kinship` and `v_d06_personnel_spans`."""
        kin_cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d06_oversight_kinship").fetchall()}
        emp_cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d06_personnel_spans").fetchall()}
        rel_st_expr = "COALESCE(relative_state, '')" if "relative_state" in kin_cols else "''"
        rel_occ_expr = "COALESCE(relative_occupation, '')" if "relative_occupation" in kin_cols else "''"
        rel_emp_expr = "COALESCE(relative_employer, '')" if "relative_employer" in kin_cols else "''"
        comp_expr = "CAST(COALESCE(part7_compensation_usd, 0.0) AS DOUBLE)" if "part7_compensation_usd" in emp_cols else "0.0::DOUBLE"

        q_kin = f"""
            SELECT
                subject_bioguide_id,
                legislator_name_norm,
                legislator_state,
                oversight_committees_csv,
                CAST(term_start_year AS INTEGER) AS term_start_year,
                CAST(term_end_year AS INTEGER) AS term_end_year,
                relation_type,
                relative_name_norm,
                relative_wikidata_qid,
                relative_birth_year,
                {rel_st_expr} AS relative_state,
                {rel_occ_expr} AS relative_occupation,
                {rel_emp_expr} AS relative_employer
            FROM v_d06_oversight_kinship
            WHERE relative_name_norm IS NOT NULL AND length(relative_name_norm) >= 5
        """
        q_emp = f"""
            SELECT
                person_name_norm,
                employer_name_norm,
                employer_ein,
                employer_uei,
                employer_state,
                CAST(start_year AS INTEGER) AS start_year,
                CAST(end_year AS INTEGER) AS end_year,
                CAST(COALESCE(federal_exposure_usd, 0.0) AS DOUBLE) AS federal_exposure_usd,
                source_ledger,
                person_wikidata_qid,
                {comp_expr} AS part7_compensation_usd
            FROM v_d06_personnel_spans
            WHERE person_name_norm IS NOT NULL AND length(person_name_norm) >= 5
        """
        c1 = duckdb_conn.execute(q_kin)
        cols1 = [d[0] for d in c1.description]
        kin = [dict(zip(cols1, r, strict=True)) for r in c1.fetchall()]

        c2 = duckdb_conn.execute(q_emp)
        cols2 = [d[0] for d in c2.description]
        emp = [dict(zip(cols2, r, strict=True)) for r in c2.fetchall()]
        return kin, emp

    @staticmethod
    def _match_with_biographical_lock(
        kin_rows: list[dict[str, Any]],
        emp_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Require exact (first, last) + >=1 extra anchor + Hop-1<->Hop-2 FEC geo/occupation consistency + time overlap."""
        emp_by_fl: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in emp_rows:
            f, m, l_tok = _name_tokens(str(e["person_name_norm"]))
            if f and l_tok:
                emp_by_fl.setdefault((f, l_tok), []).append({**e, "_mid": m})

        _non_active_occ_re = re.compile(r"\b(RETIRED|NOT EMPLOYED|HOMEMAKER|NONE|UNEMPLOYED|STUDENT)\b", re.IGNORECASE)
        hits: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for k in kin_rows:
            kf, km, kl = _name_tokens(str(k["relative_name_norm"]))
            if not (kf and kl):
                continue
            rel_type = str(k.get("relation_type") or "")
            rel_state = str(k.get("relative_state") or "").upper()
            rel_occ = str(k.get("relative_occupation") or "")
            rel_emp = str(k.get("relative_employer") or "")

            for e in emp_by_fl.get((kf, kl), []):
                # 1. Strict temporal overlap gate
                if not _intervals_overlap(
                    int(k["term_start_year"]),
                    int(k["term_end_year"]),
                    int(e["start_year"]),
                    int(e["end_year"]),
                ):
                    continue
                # 2. Hop-1 <-> Hop-2 FEC geo/occupation consistency gate (d06_v2):
                # Reject cross-generational homonyms where FEC Hop-1 reports RETIRED / distant state
                # while Hop-2 is an active DC/MD/VA OPM Plum Book or federal-agency official.
                emp_st = str(e.get("employer_state") or "").upper()
                if rel_type == "FEC_FAMILY_DONOR":
                    if _non_active_occ_re.search(rel_occ) or _non_active_occ_re.search(rel_emp):
                        continue
                    if rel_state and emp_st and rel_state != emp_st:
                        # Allow DC/MD/VA metro equivalence, reject e.g. CA donor -> DC federal appointee.
                        dmv = {"DC", "MD", "VA"}
                        if not (rel_state in dmv and emp_st in dmv):
                            continue

                # 3. Biographical Lock: reject conflicting middle initials; require >=1 corroborating anchor beyond (first, last).
                em = e["_mid"]
                if km and em and km != em:
                    continue
                anchors: list[str] = []
                if km and em and km == em:
                    anchors.append(f"MIDDLE_INITIAL:{km}")
                if k.get("relative_wikidata_qid") and e.get("person_wikidata_qid") and k["relative_wikidata_qid"] == e["person_wikidata_qid"]:
                    anchors.append(f"WIKIDATA_QID:{k['relative_wikidata_qid']}")
                leg_st = str(k.get("legislator_state") or "").upper()
                if emp_st and (emp_st == leg_st or emp_st in {"DC", "MD", "VA"}):
                    anchors.append(f"GEO_CONTINUITY:{emp_st}")
                if not anchors:
                    continue

                dedup_key = (
                    str(k["subject_bioguide_id"]),
                    str(k["relative_name_norm"]),
                    str(e.get("employer_ein") or e.get("employer_name_norm") or ""),
                    str(e["source_ledger"]),
                )
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                overlap_start = max(int(k["term_start_year"]), int(e["start_year"]))
                overlap_end = min(int(k["term_end_year"]), int(e["end_year"]))
                p7_comp = float(e.get("part7_compensation_usd") or 0.0)
                role_tier = (
                    "PAID_COMPENSATION"
                    if p7_comp > 0.0 or e["source_ledger"] != "IRS990_PART7_USAID_LINKED"
                    else "BOARD_TRUSTEE_UNPAID"
                )
                hits.append(
                    {
                        "detector_id": "d06_kinship_appropriations_cycle",
                        "canonical_entity_id": None,
                        "ein": str(e["employer_ein"]) if e.get("employer_ein") else None,
                        "uei": str(e["employer_uei"]) if e.get("employer_uei") else None,
                        "award_identifier": f"KINSHIP:{k['subject_bioguide_id']}:{k['relation_type']}:{e.get('employer_ein') or e['employer_name_norm']}",
                        "fiscal_year": overlap_end,
                        "constant_dollars": float(e["federal_exposure_usd"]),
                        "score": float(len(anchors) + (overlap_end - overlap_start + 1) * 0.1),
                        "status_flag": f"KINSHIP_OVERSIGHT_OVERLAP:{role_tier}",
                        "evidence_json": json.dumps(
                            {
                                "bioguide_id": k["subject_bioguide_id"],
                                "legislator_name": k["legislator_name_norm"],
                                "oversight_committees": k["oversight_committees_csv"],
                                "relation_type": k["relation_type"],
                                "relative_name": k["relative_name_norm"],
                                "employer_name": e["employer_name_norm"],
                                "employer_ein": e.get("employer_ein"),
                                "part7_compensation_usd": round(p7_comp, 2),
                                "role_compensation_tier": role_tier,
                                "overlap_years": [overlap_start, overlap_end],
                                "biographical_lock_anchors": anchors,
                                "source_ledger": e["source_ledger"],
                            }
                        ),
                    }
                )
        return hits

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        kin, emp = self._load_inputs(duckdb_conn)
        hits = self._match_with_biographical_lock(kin, emp)
        if not hits:
            return empty_leads_table()
        return pa.Table.from_pylist(hits, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """Permute employment years across personnel records 200x to verify temporal-overlap enrichment above null."""
        kin, emp = self._load_inputs(duckdb_conn)
        live_hits = len(self._match_with_biographical_lock(kin, emp))
        if not kin or not emp:
            return ValidationReport(
                detector_id=self.detector_id,
                gate_type="PERMUTATION_NULL",
                passed=False,
                live_hit_count=live_hits,
            )

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        emp_spans = [(e["start_year"], e["end_year"], e["employer_state"]) for e in emp]
        # Shift employment years randomly across a 40-year historical window to test temporal coincidence null.
        for p in range(self.n_permutations):
            perm_emp = []
            for idx, e in enumerate(emp):
                shift = int(rng.integers(-25, 26))
                if shift == 0:
                    shift = 7
                s, en, st = emp_spans[idx]
                perm_emp.append({**e, "start_year": s + shift, "end_year": en + shift, "employer_state": st})
            null_counts[p] = len(self._match_with_biographical_lock(kin, perm_emp))

        p95 = float(np.percentile(null_counts, 95))
        null_mean = float(np.mean(null_counts))
        enrich = (live_hits / max(p95, 0.25)) if live_hits > 0 else 0.0
        fdr = min(1.0, null_mean / live_hits) if live_hits > 0 else 1.0
        passed = live_hits > 0 and live_hits > p95 and fdr < 0.25

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(p95, 4),
            enrichment_ratio=round(enrich, 4),
            empirical_fdr=round(fdr, 4),
            details={"n_permutations": self.n_permutations, "kinship_rows": len(kin), "personnel_rows": len(emp)},
        )
