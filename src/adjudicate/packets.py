"""Deterministic Suspect Packet compiler verifying 2-8 local content-addressed artifacts."""

from __future__ import annotations

import hashlib
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from adjudicate.schemas import PacketArtifactRef, SuspectPacketManifest


def cap_schedule_rows(payload: dict[str, Any], *, max_rows: int = 15) -> dict[str, Any]:
    """Deterministically cap dense multi-year schedule arrays to top-K rows while keeping annual summary tables intact."""
    capped: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, list) and len(v) > max_rows and "annual" not in k.lower() and "curve" not in k.lower():
            capped[k] = v[:max_rows]
            capped[f"{k}_truncated_from"] = len(v)
        else:
            capped[k] = v
    return capped


def compile_suspect_packet(
    *,
    detector_id: str,
    ledger_slice: dict[str, Any],
    artifact_specs: list[tuple[Path, str, str]],
    constant_dollars: Decimal | float | str,
    canonical_entity_id: str | None = None,
    award_identifier: str | None = None,
    packet_id: str | None = None,
    base_dir: Path | None = None,
) -> SuspectPacketManifest:
    """Verify SHA-256 digests of 2-8 local artifacts and build an immutable SuspectPacketManifest.

    Each tuple in `artifact_specs` is `(path, media_type, role)`.
    """
    if not (2 <= len(artifact_specs) <= 8):
        raise ValueError(
            f"SuspectPacket requires between 2 and 8 linked artifacts, got {len(artifact_specs)}."
        )

    refs: list[PacketArtifactRef] = []
    for path, media_type, role in artifact_specs:
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact for SuspectPacket: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rel = str(path.relative_to(base_dir)) if (base_dir and path.is_relative_to(base_dir)) else str(path)
        refs.append(
            PacketArtifactRef(
                sha256=digest,
                relative_path=rel,
                media_type=media_type,
                role=role,
            )
        )

    return SuspectPacketManifest(
        packet_id=packet_id or str(uuid.uuid4()),
        detector_id=detector_id,
        canonical_entity_id=canonical_entity_id,
        award_identifier=award_identifier,
        constant_dollars=Decimal(str(constant_dollars)),
        ledger_slice=ledger_slice,
        artifacts=refs,
    )
