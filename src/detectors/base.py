"""Locked base interfaces for Phase 3 zero-token forensic detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

import duckdb
import pyarrow as pa
from pydantic import BaseModel, Field

GateType = Literal[
    "PERMUTATION_NULL",
    "DETERMINISTIC_RECONCILIATION",
    "DENSITY_DISCONTINUITY",
]

DETECTOR_LEAD_SCHEMA = pa.schema(
    [
        pa.field("detector_id", pa.string(), nullable=False),
        pa.field("canonical_entity_id", pa.string(), nullable=True),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("uei", pa.string(), nullable=True),
        pa.field("award_identifier", pa.string(), nullable=True),
        pa.field("fiscal_year", pa.int32(), nullable=True),
        pa.field("constant_dollars", pa.float64(), nullable=True),
        pa.field("score", pa.float64(), nullable=False),
        pa.field("status_flag", pa.string(), nullable=False),
        pa.field("evidence_json", pa.string(), nullable=False),
    ]
)


def empty_leads_table() -> pa.Table:
    """Return an empty PyArrow table conforming to DETECTOR_LEAD_SCHEMA."""
    return pa.Table.from_pylist([], schema=DETECTOR_LEAD_SCHEMA)


class ValidationReport(BaseModel):
    """Per-detector validation gate output required before leads enter Phase 5."""

    detector_id: str
    gate_type: GateType
    passed: bool
    live_hit_count: int = Field(ge=0)
    null_p95_hit_count: float | None = None
    enrichment_ratio: float | None = None
    empirical_fdr: float | None = Field(default=None, ge=0.0, le=1.0)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    seeded_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    clean_control_fp: int | None = Field(default=None, ge=0)
    details: dict[str, Any] = Field(default_factory=dict)


class DetectorPlugin(ABC):
    """Abstract zero-token detector interface (no LLM calls permitted)."""

    detector_id: str
    description: str

    @abstractmethod
    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        """Execute deterministic SQL/Python screening and return a DETECTOR_LEAD_SCHEMA table."""

    @abstractmethod
    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """Execute this detector's specific null or reconciliation gate."""
