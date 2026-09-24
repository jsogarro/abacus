"""Compatibility imports for the shared timing contract."""
from __future__ import annotations

from abacus_core.timing import (
    DateLike as DateLike,
    FoldWindow as FoldWindow,
    RollingStatus as RollingStatus,
    RollingUnavailableError as RollingUnavailableError,
    TimingError as TimingError,
    TimingMode as TimingMode,
    TimingPolicy as TimingPolicy,
    build_monthly_folds as build_monthly_folds,
    eligible_label_positions as eligible_label_positions,
)

__all__ = [
    "TimingMode",
    "RollingStatus",
    "DateLike",
    "TimingError",
    "RollingUnavailableError",
    "TimingPolicy",
    "FoldWindow",
    "build_monthly_folds",
    "eligible_label_positions",
]
