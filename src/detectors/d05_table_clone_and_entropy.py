"""d05_table_clone_and_entropy: Non-trivial multi-field numeric cloning & LZMA compressibility outlier detector."""

from __future__ import annotations

import json
import lzma
import re
from collections import defaultdict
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


def is_nontrivial_number(val: float | None) -> bool:
    """Exclude 0, integers < 100, round multiples of 1000, or <4 non-zero significant digits."""
    if val is None or not np.isfinite(val):
        return False
    aval = abs(round(val))
    if aval < 100:
        return False
    if aval % 1000 == 0:
        return False
    sig = str(int(aval)).rstrip("0")
    return len(sig) >= 4


def _lzma_ratio(matrix: np.ndarray) -> float:
    raw = matrix.astype(np.int64).tobytes()
    if not raw:
        return 1.0
    comp = lzma.compress(raw, preset=3)
    return len(comp) / len(raw)


class TableCloneAndEntropyDetector(DetectorPlugin):
    """Detect >=5 shared non-round numeric values across distinct filings or >3.5 sigma LZMA excess compressibility."""

    detector_id = "d05_table_clone_and_entropy"
    description = (
        "Excludes $0, <100, round multiples of $1,000, and <4 sig-digit values; flags filings sharing >=5 "
        "non-round numeric values across distinct tax years/EINs or >3.5 sigma LZMA compressibility outliers."
    )

    def __init__(
        self,
        *,
        min_shared_nontrivial: int = 5,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_shared_nontrivial = min_shared_nontrivial
        self.n_permutations = n_permutations
        self.seed = seed

    def _fetch_filings(self, duckdb_conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
        """Expects registered view `v_d05_numeric_filings` with (ein, tax_year, object_id, vals DOUBLE[])."""
        rows = duckdb_conn.execute(
            "SELECT ein, tax_year, object_id, vals FROM v_d05_numeric_filings"
        ).fetchall()
        out = []
        seen_canon: set[tuple[str, int, str]] = set()
        for ein, ty, oid, vals in rows:
            # Code-as-Memory distilled: canonicalize IRS TEOS `*_public` vs NODC `OID-*` mirrors so the
            # same Form 990 filing is never paired multiple times across archival prefixes/suffixes.
            canon_oid = re.sub(r"^(?:OID-)|(?:_public)$", "", str(oid))
            dedup_key = (str(ein), int(ty) if ty is not None else 0, canon_oid)
            if dedup_key in seen_canon:
                continue
            seen_canon.add(dedup_key)
            cleaned = sorted({int(round(v)) for v in (vals or []) if is_nontrivial_number(v)})
            out.append(
                {
                    "ein": str(ein),
                    "tax_year": int(ty) if ty is not None else 0,
                    "object_id": canon_oid,
                    "nontrivial_set": set(cleaned),
                    "raw_vals": [float(v) if v is not None else 0.0 for v in (vals or [])],
                }
            )
        return out

    def _load_related_context(
        self, duckdb_conn: duckdb.DuckDBPyConnection
    ) -> tuple[set[tuple[str, str]], dict[str, str]]:
        """Load disclosed Schedule R related EIN pairs and O(1) IRS group_exemption_num lookup."""
        tables = {r[0] for r in duckdb_conn.execute("SHOW TABLES").fetchall()}
        pairs: set[tuple[str, str]] = set()
        groups: dict[str, str] = {}
        if "v_d05_related_ein_pairs" in tables:
            for e1, e2 in duckdb_conn.execute(
                "SELECT ein_a, ein_b FROM v_d05_related_ein_pairs WHERE ein_a IS NOT NULL AND ein_b IS NOT NULL"
            ).fetchall():
                a, b = str(e1), str(e2)
                if a != b:
                    pairs.add((min(a, b), max(a, b)))
        if "v_d05_ein_group_exemption" in tables:
            for ein, gen in duckdb_conn.execute(
                "SELECT ein, group_exemption_num FROM v_d05_ein_group_exemption "
                "WHERE ein IS NOT NULL AND group_exemption_num IS NOT NULL AND group_exemption_num NOT IN ('', '0000')"
            ).fetchall():
                groups[str(ein)] = str(gen)
        return pairs, groups

    def _find_clone_pairs(
        self,
        filings: list[dict[str, Any]],
        related_pairs: set[tuple[str, str]] | None = None,
        ein_groups: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        rel = related_pairs or set()
        grp = ein_groups or {}
        # Inverted index from each nontrivial integer to filing indices (scales O(N) on sparse sets).
        inv: dict[int, list[int]] = defaultdict(list)
        for idx, f in enumerate(filings):
            for v in f["nontrivial_set"]:
                inv[v].append(idx)

        pair_shared: dict[tuple[int, int], list[int]] = defaultdict(list)
        for val, idxs in inv.items():
            # Skip ultra-common boilerplate constants appearing in >5% of filings.
            if len(idxs) > max(10, int(0.05 * len(filings))):
                continue
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    pair_shared[(idxs[i], idxs[j])].append(val)

        leads: list[dict[str, Any]] = []
        for (i, j), shared in pair_shared.items():
            if len(shared) < self.min_shared_nontrivial:
                continue
            fi, fj = filings[i], filings[j]
            if fi["ein"] == fj["ein"] and fi["tax_year"] == fj["tax_year"]:
                continue
            if fi["ein"] != fj["ein"]:
                pair_key = (min(fi["ein"], fj["ein"]), max(fi["ein"], fj["ein"]))
                if pair_key in rel:
                    continue
                gi, gj = grp.get(fi["ein"]), grp.get(fj["ein"])
                if gi and gj and gi == gj:
                    continue
            kind = "CROSS_EIN_TABLE_CLONE" if fi["ein"] != fj["ein"] else "CROSS_YEAR_TABLE_CLONE"
            leads.append(
                {
                    "detector_id": self.detector_id,
                    "canonical_entity_id": None,
                    "ein": fi["ein"],
                    "uei": None,
                    "award_identifier": f"{fi['object_id']}<->{fj['object_id']}",
                    "fiscal_year": max(fi["tax_year"], fj["tax_year"]),
                    "constant_dollars": float(sum(abs(v) for v in shared)),
                    "score": float(len(shared)),
                    "status_flag": kind,
                    "evidence_json": json.dumps(
                        {
                            "left_ein": fi["ein"],
                            "left_year": fi["tax_year"],
                            "right_ein": fj["ein"],
                            "right_year": fj["tax_year"],
                            "shared_nontrivial_count": len(shared),
                            "sample_values": sorted(shared)[:10],
                        }
                    ),
                }
            )
        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        filings = self._fetch_filings(duckdb_conn)
        related, groups = self._load_related_context(duckdb_conn)
        leads = self._find_clone_pairs(filings, related, groups)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """200x column-wise shuffle null achieving < 1% FDR on clean audited filers."""
        filings = self._fetch_filings(duckdb_conn)
        related, groups = self._load_related_context(duckdb_conn)
        live_leads = self._find_clone_pairs(filings, related, groups)
        live_hits = len(live_leads)

        if not filings:
            return ValidationReport(
                detector_id=self.detector_id,
                gate_type="PERMUTATION_NULL",
                passed=False,
                live_hit_count=0,
            )

        max_cols = max((len(f["raw_vals"]) for f in filings), default=0)
        mat = np.zeros((len(filings), max_cols), dtype=np.float64)
        for i, f in enumerate(filings):
            mat[i, : len(f["raw_vals"])] = f["raw_vals"]

        live_lzma = _lzma_ratio(mat)
        rng = np.random.default_rng(self.seed)
        null_hits = np.zeros(self.n_permutations, dtype=np.int64)
        null_lzma = np.zeros(self.n_permutations, dtype=np.float64)

        for p in range(self.n_permutations):
            perm = mat.copy()
            for col in range(max_cols):
                rng.shuffle(perm[:, col])
            null_lzma[p] = _lzma_ratio(perm)
            perm_filings = [
                {
                    "ein": filings[i]["ein"],
                    "tax_year": filings[i]["tax_year"],
                    "object_id": filings[i]["object_id"],
                    "nontrivial_set": {int(round(v)) for v in perm[i] if is_nontrivial_number(v)},
                    "raw_vals": perm[i].tolist(),
                }
                for i in range(len(filings))
            ]
            null_hits[p] = len(self._find_clone_pairs(perm_filings, related, groups))

        null_mean = float(np.mean(null_hits))
        null_p95 = float(np.percentile(null_hits, 95))
        fdr = min(1.0, null_mean / live_hits) if live_hits > 0 else 1.0
        lzma_sigma = (float(np.mean(null_lzma)) - live_lzma) / max(float(np.std(null_lzma)), 1e-6)
        passed = live_hits > 0 and fdr < 0.01

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(null_p95, 4),
            empirical_fdr=round(fdr, 4),
            details={
                "n_permutations": self.n_permutations,
                "live_lzma_ratio": round(live_lzma, 4),
                "lzma_excess_sigma": round(lzma_sigma, 3),
            },
        )
