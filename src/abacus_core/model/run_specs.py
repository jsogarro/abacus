"""The out-of-sample run matrix: one ``RunSpec`` per (case, arm, horizon, fold, seed).

``cpi_only`` is λ = 0 and ``forecast_all`` is λ > 0 (PR-12.1); both run on the same
folds, graphs and seeds, so the H2 contrast is paired by construction. Model defaults
come from ``tcn`` and ``training`` and the seeds from ``seeding``; nothing here fits.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

from abacus_core.model.tcn import DILATIONS_BY_HORIZON, HIDDEN_WIDTH
from abacus_core.model.training import DROPOUT, EPOCHS, LEARNING_RATE
from abacus_core.seeding import SEEDS
from abacus_core.timing import FoldWindow

CASES = ("cpi_only", "forecast_all")
ARMS = ("arm1", "arm2", "arm3", "arm4", "arm5")   # A-2: Arms 1-4 differ by graph (Arm 2 also by features)
LAMBDA = 0.2                        # PR-11.1 starting default for the forecast-all case


@dataclass(frozen=True, order=True, kw_only=True)
class RunSpec:
    """One fit. Ordered by horizon, fold, then arm, so each (horizon, fold, arm) input is built once per pass."""

    horizon: int
    fold_id: int
    arm: str
    case: str
    seed: int
    lam: float
    lr: float = LEARNING_RATE
    hidden: int = HIDDEN_WIDTH
    dropout: float = DROPOUT
    epochs: int = EPOCHS

    def __post_init__(self) -> None:
        if self.case not in CASES:
            raise ValueError(f"case must be one of {CASES}")
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if self.horizon not in DILATIONS_BY_HORIZON:
            raise ValueError("horizon must be on the ladder 1, 3, 6, 12")
        if type(self.fold_id) is not int or self.fold_id < 0:
            raise ValueError("fold_id must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in 0..2**32-1")
        if type(self.hidden) is not int or self.hidden < 1:
            raise ValueError("hidden must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(self.lam) or (self.lam != 0 if self.case == "cpi_only" else self.lam <= 0):
            raise ValueError("cpi_only needs lam = 0 and forecast_all needs a finite lam > 0 (PR-12.1)")

    @property
    def hyperparameters(self) -> dict[str, float | int]:
        return {"lr": self.lr, "hidden": self.hidden, "dropout": self.dropout, "lam": self.lam, "epochs": self.epochs}


def enumerate_runs(
    *,
    horizons: Iterable[int],
    fold_ids: Iterable[int],
    arms: Sequence[str] = ("arm1",),
    seeds: Sequence[int] = SEEDS,
    cases: Sequence[str] = CASES,
    lam: float = LAMBDA,
    lr: float = LEARNING_RATE,
    hidden: int = HIDDEN_WIDTH,
    dropout: float = DROPOUT,
    epochs: int = EPOCHS,
) -> tuple[RunSpec, ...]:
    """Every (case, arm, horizon, fold, seed), sorted; cpi_only always carries λ = 0."""
    folds = tuple(fold_ids)
    runs = sorted(
        RunSpec(horizon=h, fold_id=f, case=c, arm=a, seed=s, lam=0.0 if c == "cpi_only" else lam,
                lr=lr, hidden=hidden, dropout=dropout, epochs=epochs)
        for h in horizons for f in folds for c in cases for a in arms for s in seeds
    )
    if len(set(runs)) != len(runs):
        raise ValueError("the run matrix has duplicate fits")
    return tuple(runs)


def select_timing_subset(
    specs: Sequence[RunSpec], *, period: str, horizon: str | None, fold_ids: str | None,
) -> tuple[RunSpec, ...]:
    """Select complete test-period horizon/fold groups for an explicitly partial timing run.

    With neither selector set, retain the registered matrix. A partial selection
    is limited to four folds and never changes case, arm, or seed membership.
    """
    if horizon is None and fold_ids is None:
        return tuple(specs)
    if period != "test":
        raise ValueError("the timing subset is allowed only for the test period")
    if horizon is None or fold_ids is None:
        raise ValueError("the timing subset needs both horizon and fold IDs")
    if not horizon.isascii() or not horizon.isdecimal():
        raise ValueError("the timing horizon must be a decimal integer")
    selected_horizon = int(horizon)
    if str(selected_horizon) != horizon or selected_horizon not in DILATIONS_BY_HORIZON:
        raise ValueError("the timing horizon must be on the registered ladder")
    parts = fold_ids.split(",")
    if not 1 <= len(parts) <= 4 or any(not p.isascii() or not p.isdecimal() for p in parts):
        raise ValueError("the timing subset needs one to four comma-separated fold IDs")
    selected_folds = tuple(int(p) for p in parts)
    if any(str(fold_id) != part for fold_id, part in zip(selected_folds, parts)):
        raise ValueError("timing fold IDs must use canonical decimal notation")
    if len(set(selected_folds)) != len(selected_folds):
        raise ValueError("the timing subset repeats a fold ID")
    available = {(s.horizon, s.fold_id) for s in specs}
    if any((selected_horizon, fold_id) not in available for fold_id in selected_folds):
        raise ValueError("the timing subset names a horizon/fold outside the test matrix")
    return tuple(s for s in specs if s.horizon == selected_horizon and s.fold_id in selected_folds)


def budget_hours(n_fits: int, seconds_per_fit: float) -> float:
    """Compute hours for ``n_fits`` at ``seconds_per_fit`` (PR-18.2's ledger)."""
    return n_fits * seconds_per_fit / 3600


_TEST_START = pd.Timestamp("2010-01-01")         # PR-3.9: test block 2010-01..2025-12
_STUDY_END = pd.Timestamp("2025-12-31")


def _blocks(folds: Sequence[FoldWindow]) -> list[tuple[int, pd.DatetimeIndex]]:
    """(fold_id, forecast-origin month ends) sorted by fold id; duplicate ids raise."""
    ids = [f.fold_id for f in folds]
    if len(set(ids)) != len(ids):
        raise ValueError("fold ids must be unique")
    return [(f.fold_id, pd.DatetimeIndex([f.month_ends[p] for p in f.test_positions]))
            for f in sorted(folds, key=lambda f: f.fold_id)]


def test_fold_ids(folds: Sequence[FoldWindow]) -> tuple[int, ...]:
    """Original ids of the folds whose whole forecast block lies in 2010-01..2025-12 (PR-3.9)."""
    out = []
    for fold_id, months in _blocks(folds):
        if months[-1] < _TEST_START:
            continue
        if months[0] < _TEST_START or months[-1] > _STUDY_END:
            raise ValueError(f"fold {fold_id} straddles the 2010-01 or 2025-12 boundary")
        out.append(fold_id)
    return tuple(out)

