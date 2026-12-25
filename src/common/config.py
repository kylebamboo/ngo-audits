"""Shared configuration, path layout, and identifier normalization helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)

DATA_DIR = Path(os.environ.get("USAID_AUDIT_DATA_DIR", REPO_ROOT / "data"))
PARQUET_DIR = DATA_DIR / "parquet"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
STAGE_1A_SEEDS_DIR = PARQUET_DIR / "seeds"

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://localhost:5432/usaid_audit")
BROWSER_USE_API_KEY = os.environ.get("BROWSER_USE_API_KEY")

FOREIGN_ASSISTANCE_AGENCY_CODES: tuple[str, ...] = ("072", "019", "077")
FOREIGN_ASSISTANCE_CFDA_PREFIXES: tuple[str, ...] = ("98.", "19.", "77.")

_NON_ALNUM_RE = re.compile(r"[^A-Z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\D+")
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(INCORPORATED|INC|CORPORATION|CORP|LIMITED|LTD|LLC|LLP|PLLC|CO|COMPANY|NFP|FOUNDATION|FDN)\b$"
)


def ensure_data_dirs() -> None:
    """Create local immutable data lake directories if missing."""
    for path in (DATA_DIR, PARQUET_DIR, ARTIFACTS_DIR, STAGE_1A_SEEDS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def normalize_ein(raw: str | int | None) -> str | None:
    """Normalize an IRS EIN to a 9-digit numeric string, or None if invalid."""
    if raw is None:
        return None
    digits = _DIGITS_RE.sub("", str(raw).strip())
    if not digits or len(digits) > 9:
        return None
    ein = digits.zfill(9)
    if ein == "000000000":
        return None
    return ein


def normalize_duns(raw: str | int | None) -> str | None:
    """Normalize a legacy 9-digit DUNS number, or None if invalid."""
    if raw is None:
        return None
    digits = _DIGITS_RE.sub("", str(raw).strip())
    if not digits or len(digits) > 9:
        return None
    duns = digits.zfill(9)
    if duns == "000000000":
        return None
    return duns


def normalize_uei(raw: str | None) -> str | None:
    """Normalize a 12-character SAM.gov UEI, rejecting GSA migration placeholders."""
    if not raw:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", str(raw).strip()).upper()
    if len(cleaned) != 12 or cleaned == "GSAMIGRATION":
        return None
    return cleaned


def normalize_zip5(raw: str | int | None) -> str | None:
    """Extract a 5-digit U.S. ZIP code prefix."""
    if raw is None:
        return None
    digits = _DIGITS_RE.sub("", str(raw).strip())
    if len(digits) < 5:
        return None
    return digits[:5]


def normalize_name(raw: str | None) -> str:
    """Deterministic uppercase organization-name normalizer for seed/fuzzy matching."""
    if not raw:
        return ""
    text = str(raw).upper().replace("&", " AND ")
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    # Strip a single trailing corporate designator if present.
    stripped = _LEGAL_SUFFIX_RE.sub("", text).strip()
    return stripped or text
