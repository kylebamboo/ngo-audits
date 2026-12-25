"""d03_award_reincarnation: Terminated FY2025 USAID -> FY2025-2026 State/DFC successor matcher."""

from __future__ import annotations

import json
import re
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
from sklearn.feature_extraction.text import TfidfVectorizer

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)

_REDACTED_UEIS = {"LN9PU5M2YZN5", "KA5HQCLKUVW1", "GSAMIGRATION"}
_VALID_COUNTRY_RE = re.compile(r"^[A-Z]{3}$")
_VALID_OFFICER_RE = re.compile(r"^[A-Z][A-Z .'\-]{4,60}$")
_NON_PERSON_TOKENS = {
    "OTHER ACTION",
    "CORRECT AN EXISTING RECORD",
    "NEW",
    "CONTINUATION",
    "REVISION",
    "NOT APPLICABLE",
    "NONE",
    "UNKNOWN",
    "REDACTED",
    "MULTIPLE RECIPIENTS",
    "MISCELLANEOUS FOREIGN AWARDEES",
}


def _clean_officer_set(raw_csv: str) -> set[str]:
    """Keep strictly valid human officer names; reject CSV-shifted action codes/numbers/quotes."""
    out: set[str] = set()
    for part in raw_csv.split("|"):
        tok = re.sub(r"\s+", " ", part.strip().upper())
        if not tok or '"' in tok or any(ch.isdigit() for ch in tok):
            continue
        if tok in _NON_PERSON_TOKENS:
            continue
        if not _VALID_OFFICER_RE.match(tok):
            continue
        words = [w for w in tok.split() if len(w) >= 2]
        if len(words) < 2:
            continue
        out.add(tok)
    return out


_TRANSPARENT_TRANSFER_RE = re.compile(
    r"RE-?OBLIGATION OF REMAINING BALANCE|ADMINISTRATIVE TRANSFER|TRANSFER OF REMAINING|STATUTORY TRANSFER",
    re.IGNORECASE,
)


def _is_valid_description(desc: str) -> bool:
    """Reject CSV-shifted fragments (e.g. ' OR INDIRECT FINANCIAL ASSISTANCE\"') and trivial strings."""
    s = desc.strip()
    if len(s) < 25 or len(s.split()) < 4:
        return False
    if s.startswith(("OR ", "AND ", '"')) or (s.endswith('"') and s.count('"') % 2 == 1):
        return False
    return True


class AwardReincarnationDetector(DetectorPlugin):
    """Detect terminated FY2025 USAID awards rebadged under State (019) or DFC (077)."""

    detector_id = "d03_award_reincarnation"
    description = (
        "Matches terminated FY2025 USAID (072) awards against new FY2025-2026 State (019)/DFC (077) awards "
        "via entity/officer overlap and within-stratum TF-IDF description similarity above the 99th-percentile null."
    )

    def __init__(
        self,
        *,
        min_cosine_sim: float = 0.45,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_cosine_sim = min_cosine_sim
        self.n_permutations = n_permutations
        self.seed = seed

    def _load_sides(
        self, duckdb_conn: duckdb.DuckDBPyConnection
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        term_cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d03_terminated_usaid").fetchall()}
        new_cols = {r[0] for r in duckdb_conn.execute("DESCRIBE v_d03_new_state_dfc").fetchall()}
        term_parent_expr = "COALESCE(recipient_parent_uei, '')" if "recipient_parent_uei" in term_cols else "''"
        new_parent_expr = "COALESCE(recipient_parent_uei, '')" if "recipient_parent_uei" in new_cols else "''"
        q_term = f"""
            SELECT
                generated_unique_award_id,
                recipient_uei,
                {term_parent_expr} AS recipient_parent_uei,
                recipient_name_norm,
                COALESCE(pop_country_code, 'UNK') AS country,
                COALESCE(left(product_or_service_code, 2), left(cfda_number, 2), 'XX') AS sector,
                CAST(net_obligated_const_2026 AS DOUBLE) AS const_usd,
                COALESCE(award_description, '') AS description,
                COALESCE(officers_csv, '') AS officers_csv
            FROM v_d03_terminated_usaid
            WHERE length(trim(COALESCE(award_description, ''))) >= 15
        """
        q_new = f"""
            SELECT
                generated_unique_award_id,
                awarding_agency_code,
                recipient_uei,
                {new_parent_expr} AS recipient_parent_uei,
                recipient_name_norm,
                COALESCE(pop_country_code, 'UNK') AS country,
                COALESCE(left(product_or_service_code, 2), left(cfda_number, 2), 'XX') AS sector,
                CAST(net_obligated_const_2026 AS DOUBLE) AS const_usd,
                COALESCE(award_description, '') AS description,
                COALESCE(officers_csv, '') AS officers_csv
            FROM v_d03_new_state_dfc
            WHERE length(trim(COALESCE(award_description, ''))) >= 15
        """
        c1 = duckdb_conn.execute(q_term)
        cols1 = [d[0] for d in c1.description]
        term = [
            row
            for row in (dict(zip(cols1, r, strict=True)) for r in c1.fetchall())
            if _VALID_COUNTRY_RE.match(str(row["country"]).strip().upper())
            and _is_valid_description(str(row["description"]))
            and str(row["recipient_uei"] or "").upper() not in _REDACTED_UEIS
            and str(row["recipient_name_norm"] or "").upper() not in _REDACTED_UEIS
            and str(row["recipient_name_norm"] or "") != str(row["recipient_uei"] or "")
        ]

        c2 = duckdb_conn.execute(q_new)
        cols2 = [d[0] for d in c2.description]
        new = [
            row
            for row in (dict(zip(cols2, r, strict=True)) for r in c2.fetchall())
            if _VALID_COUNTRY_RE.match(str(row["country"]).strip().upper())
            and _is_valid_description(str(row["description"]))
            and str(row["recipient_uei"] or "").upper() not in _REDACTED_UEIS
            and str(row["recipient_name_norm"] or "").upper() not in _REDACTED_UEIS
            and str(row["recipient_name_norm"] or "") != str(row["recipient_uei"] or "")
        ]
        return term, new

    @staticmethod
    def _entity_or_officer_link(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
        links: list[str] = []
        if a["recipient_uei"] and a["recipient_uei"] == b["recipient_uei"] and a["recipient_uei"] not in _REDACTED_UEIS:
            links.append("SAME_UEI")
        elif (
            a.get("recipient_parent_uei")
            and a["recipient_parent_uei"] == b.get("recipient_parent_uei")
            and a["recipient_parent_uei"] not in _REDACTED_UEIS
        ):
            links.append("SAME_PARENT_UEI")
        elif (
            a["recipient_name_norm"]
            and len(str(a["recipient_name_norm"])) >= 6
            and a["recipient_name_norm"] == b["recipient_name_norm"]
        ):
            links.append("SAME_NAME_NORM")
        oa = _clean_officer_set(str(a["officers_csv"]))
        ob = _clean_officer_set(str(b["officers_csv"]))
        shared = oa & ob
        if shared:
            links.append(f"SHARED_OFFICER:{len(shared)}")
        return links

    def _compute_matches_and_null(
        self, term: list[dict[str, Any]], new: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], float]:
        if not term or not new:
            return [], 0.0

        corpus = [r["description"] for r in term] + [r["description"] for r in new]
        vec = TfidfVectorizer(stop_words="english", min_df=1, ngram_range=(1, 2))
        mat = vec.fit_transform(corpus)
        t_mat = mat[: len(term)]
        n_mat = mat[len(term) :]
        sim_matrix = (t_mat @ n_mat.T).toarray()

        # Build within-stratum (country, sector) permutation null for 99th-percentile similarity.
        rng = np.random.default_rng(self.seed)
        null_sims: list[float] = []
        term_by_stratum: dict[tuple[str, str], list[int]] = {}
        new_by_stratum: dict[tuple[str, str], list[int]] = {}
        for i, r in enumerate(term):
            term_by_stratum.setdefault((r["country"], r["sector"]), []).append(i)
        for j, r in enumerate(new):
            new_by_stratum.setdefault((r["country"], r["sector"]), []).append(j)

        for key, t_idxs in term_by_stratum.items():
            n_idxs = new_by_stratum.get(key)
            if not n_idxs or (len(t_idxs) < 2 and len(n_idxs) < 2):
                continue
            for _ in range(self.n_permutations):
                ti = int(rng.choice(t_idxs))
                nj = int(rng.choice(n_idxs))
                # Exclude exact self-linked entity pairs from random background null.
                if not self._entity_or_officer_link(term[ti], new[nj]):
                    null_sims.append(float(sim_matrix[ti, nj]))

        p99_null = float(np.percentile(null_sims, 99)) if null_sims else 0.0
        eff_thresh = max(self.min_cosine_sim, p99_null)

        leads: list[dict[str, Any]] = []
        for i, tr in enumerate(term):
            for j, nr in enumerate(new):
                if tr["country"] != nr["country"]:
                    continue
                sim = float(sim_matrix[i, j])
                if sim < eff_thresh:
                    continue
                links = self._entity_or_officer_link(tr, nr)
                if not links:
                    continue
                # Code-as-Memory distilled (Round-2 sweep50): exclude transparent statutory interagency balance
                # transfers to the exact same UEI explicitly documented as re-obligation of remaining balance.
                if "SAME_UEI" in links and _TRANSPARENT_TRANSFER_RE.search(str(nr["description"])):
                    continue
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": None,
                        "ein": None,
                        "uei": nr["recipient_uei"] or tr["recipient_uei"],
                        "award_identifier": f"{tr['generated_unique_award_id']}->{nr['generated_unique_award_id']}",
                        "fiscal_year": 2025,
                        "constant_dollars": float(nr["const_usd"]),
                        "score": round(sim, 4),
                        "status_flag": "REINCARNATED_SUCCESSOR_CANDIDATE",
                        "evidence_json": json.dumps(
                            {
                                "terminated_usaid_award": tr["generated_unique_award_id"],
                                "new_successor_award": nr["generated_unique_award_id"],
                                "successor_agency": nr["awarding_agency_code"],
                                "country": tr["country"],
                                "tfidf_cosine": round(sim, 4),
                                "stratum_null_p99": round(p99_null, 4),
                                "entity_links": links,
                            }
                        ),
                    }
                )
        return leads, p99_null

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        term, new = self._load_sides(duckdb_conn)
        leads, _ = self._compute_matches_and_null(term, new)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        term, new = self._load_sides(duckdb_conn)
        leads, p99_null = self._compute_matches_and_null(term, new)
        live_hits = len(leads)
        passed = live_hits > 0 and p99_null < max(self.min_cosine_sim, 0.99)
        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(p99_null, 4),
            details={"stratum_null_p99_cosine": round(p99_null, 4), "n_permutations": self.n_permutations},
        )
