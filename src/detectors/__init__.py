"""Phase 3 zero-token forensic detectors registry."""

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)
from detectors.d01_vanishing_field_dollar import VanishingFieldDollarDetector
from detectors.d02_termination_ledger_mismatch import TerminationLedgerMismatchDetector
from detectors.d03_award_reincarnation import AwardReincarnationDetector
from detectors.d04_capacity_and_notch_bunching import CapacityAndNotchBunchingDetector
from detectors.d05_table_clone_and_entropy import TableCloneAndEntropyDetector
from detectors.d08_redaction_share_drift import RedactionShareDriftDetector
from detectors.d09_forprofit_retention_and_insider import ForProfitRetentionAndInsiderDetector
from detectors.d10_co_located_hybrids import CoLocatedHybridsAndVendorDetector

ALL_DETECTORS: tuple[type[DetectorPlugin], ...] = (
    VanishingFieldDollarDetector,
    TerminationLedgerMismatchDetector,
    AwardReincarnationDetector,
    CapacityAndNotchBunchingDetector,
    TableCloneAndEntropyDetector,
    RedactionShareDriftDetector,
    ForProfitRetentionAndInsiderDetector,
    CoLocatedHybridsAndVendorDetector,
)

__all__ = [
    "ALL_DETECTORS",
    "DETECTOR_LEAD_SCHEMA",
    "DetectorPlugin",
    "ValidationReport",
    "empty_leads_table",
    "VanishingFieldDollarDetector",
    "TerminationLedgerMismatchDetector",
    "AwardReincarnationDetector",
    "CapacityAndNotchBunchingDetector",
    "TableCloneAndEntropyDetector",
    "RedactionShareDriftDetector",
    "ForProfitRetentionAndInsiderDetector",
    "CoLocatedHybridsAndVendorDetector",
]
