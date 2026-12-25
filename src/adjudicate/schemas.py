"""Strict Pydantic contracts for Phase 5 Suspect Packets, 3-Lab Verdicts, and Harmless Accounting Checklist."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

LabChannel = Literal["#ngo-usaid-codex", "#ngo-usaid-neon", "#ngo-usaid-deepseek"]
VerdictLabel = Literal[
    "DISCREPANCY_CONFIRMED",
    "BENIGN_ACCOUNTING",
    "ENTITY_HOMONYM_MISMATCH",
    "INSUFFICIENT_EVIDENCE",
]
CitationSourceType = Literal[
    "XML_XPATH",
    "USASPENDING_MOD",
    "PDF_PAGE_BBOX",
    "PPTX_SLIDE",
    "FAC_ROW",
]


class DocumentCitation(BaseModel):
    """Exact documentary citation linking a claim to an immutable primary record."""

    source_type: CitationSourceType
    locator: str = Field(min_length=3, description="XPath, PIID+mod, PDF page+bbox, or FAC report_id")
    artifact_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    excerpt: str = Field(min_length=1, max_length=2000)


class HarmlessAccountingChecklist(BaseModel):
    """Mandatory 4-item federal accounting checklist every blind lab model must rule on."""

    nicra_ruled_out: bool
    nicra_rationale: str = Field(min_length=5)
    forward_funding_ruled_out: bool
    forward_funding_rationale: str = Field(min_length=5)
    commodities_in_kind_ruled_out: bool
    commodities_in_kind_rationale: str = Field(min_length=5)
    group_exemption_or_fiscal_sponsor_ruled_out: bool
    group_exemption_rationale: str = Field(min_length=5)

    def confirmed_benign_factors(self) -> list[str]:
        factors: list[str] = []
        if not self.nicra_ruled_out:
            factors.append("NICRA_INDIRECT_RECOVERY")
        if not self.forward_funding_ruled_out:
            factors.append("MULTI_YEAR_FORWARD_FUNDING")
        if not self.commodities_in_kind_ruled_out:
            factors.append("COMMODITIES_ASSISTANCE_IN_KIND")
        if not self.group_exemption_or_fiscal_sponsor_ruled_out:
            factors.append("GROUP_EXEMPTION_OR_FISCAL_SPONSOR")
        return factors


class StatisticalPrior(BaseModel):
    """Precomputed DuckDB combinatorial base-rate & surprise metadata for GAGAS Criteria/Cause."""

    archetype: str
    magnitude_band: Literal["BAND_1M_5M", "BAND_5M_75M", "BAND_75M_500M", "BAND_GT_500M"]
    scrutiny_index: float = Field(ge=0.0)
    orthogonal_families_observed: int = Field(ge=1)
    orthogonal_families_active: int = Field(ge=0)
    calibrated_surprise_bits: float = Field(ge=0.0)
    scrutiny_discounted_score: float = Field(ge=0.0)
    archetype_bh_q_value: float = Field(ge=0.0, le=1.0)
    triangle_motif_type: str | None = None
    expected_random_overlaps: float | None = Field(default=None, ge=0.0)
    chung_lu_surprise_bits: float | None = Field(default=None, ge=0.0)
    reverse_exclusivity: float | None = Field(default=None, ge=0.0, le=1.0)
    temporal_status: Literal["VERIFIED_CONCURRENT", "UNDATED_EDGE_BOUNDED", "NOT_APPLICABLE"] = "NOT_APPLICABLE"
    rounding_1k_in_index_units: float | None = Field(default=None, ge=0.0)


class VerdictJSON(BaseModel):
    """Strict output contract for #ngo-usaid-codex, #ngo-usaid-neon, and #ngo-usaid-deepseek blind review."""

    packet_id: str
    lab_channel: LabChannel
    round_number: int = Field(default=1, ge=1)
    verdict_label: VerdictLabel
    value_unit: Literal["USD", "INDEX_100"] = "USD"
    recomputed_inflow_usd: Decimal
    recomputed_outflow_usd: Decimal
    recomputed_delta_usd: Decimal
    entity_identity_confidence: float = Field(ge=0.0, le=1.0)
    citations: list[DocumentCitation] = Field(min_length=1)
    harmless_checklist: HarmlessAccountingChecklist
    summary_note: str = Field(min_length=10, max_length=8000)

    def arithmetic_is_consistent(self, tolerance: Decimal = Decimal("0.01")) -> bool:
        expected = self.recomputed_inflow_usd - self.recomputed_outflow_usd
        return abs(expected - self.recomputed_delta_usd) <= tolerance


class PacketArtifactRef(BaseModel):
    """Reference to one content-addressed primary document inside a Suspect Packet."""

    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    relative_path: str
    media_type: str
    role: str


class SuspectPacketManifest(BaseModel):
    """Self-contained immutable manifest for Phase 5 blind adjudication (2-8 linked docs)."""

    packet_id: str
    detector_id: str
    canonical_entity_id: str | None = None
    award_identifier: str | None = None
    constant_dollars: Decimal
    ledger_slice: dict[str, Any]
    artifacts: list[PacketArtifactRef] = Field(min_length=2, max_length=8)
    packet_mode: Literal["RAW_USD", "BLIND_COMMON_SIZE_100", "BLIND_CLUSTER_100"] = "RAW_USD"
    index_anchor_label: str | None = None
    statistical_prior: StatisticalPrior | None = None

    @field_validator("artifacts")
    @classmethod
    def _unique_sha256s(cls, items: list[PacketArtifactRef]) -> list[PacketArtifactRef]:
        hashes = [i.sha256 for i in items]
        if len(hashes) != len(set(hashes)):
            raise ValueError("Duplicate artifact SHA-256 entries are not allowed in a SuspectPacket.")
        return items
