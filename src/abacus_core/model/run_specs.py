"""The out-of-sample run matrix: one ``RunSpec`` per (case, arm, horizon, fold, seed).

``cpi_only`` is λ = 0 and ``forecast_all`` is λ > 0 (PR-12.1); both run on the same
folds, graphs and seeds, so the H2 contrast is paired by construction. Model defaults
come from ``tcn`` and ``training`` and the seeds from ``seeding`` (validation fits the first
three, ``VALIDATION_SEEDS``); nothing here fits.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

from abacus_core.model.ar_skip import MAX_SD_WINDOW, MAX_SHORT_LAGS, MIN_SD_WINDOW, MIN_SHORT_LAGS, N_SHORT_LAGS, SD_WINDOW
from abacus_core.model.fold_fit import (   # tuning's approved values, so a spec can only be one tuning can select
    APPROVED_DF_FLOORS, APPROVED_DROPOUTS, APPROVED_EPOCHS, APPROVED_HEADS, APPROVED_LAMBDAS, APPROVED_LEARNING_RATES,
    APPROVED_WIDTHS,
    V2_APPROVED_DROPOUTS, V2_APPROVED_EPOCHS, V2_APPROVED_LAGS, V2_APPROVED_LEARNING_RATES,
    V2_APPROVED_RGAT_LAYERS, V2_APPROVED_WEIGHT_DECAYS, V2_APPROVED_WIDTHS,
)
from abacus_core.model.rgat import RGAT_LAYERS
from abacus_core.model.tcn import DILATIONS_BY_HORIZON, HIDDEN_WIDTH
from abacus_core.model.training import DROPOUT, EPOCHS, LEARNING_RATE, WEIGHT_DECAY
from abacus_core.seeding import SEEDS
from abacus_core.timing import FoldWindow

CASES = ("cpi_only", "forecast_all")
ARMS = ("arm1", "arm2", "arm3", "arm4", "arm5")   # A-2: Arms 1-4 differ by graph (Arm 2 also by features)
LAMBDA = 0.2                        # PR-11.1 starting default for the forecast-all case
DF_FLOORS = tuple(sorted(APPROVED_DF_FLOORS))   # spec A.3: the residual-df floors a graph may be screened at
DF_FLOOR = 30                       # the floor the published graph used (3.1.2's MIN_DF_RESID)
VALIDATION_SEEDS: tuple[int, ...] = (0, 1, 2)   # DU-007: validation fits three seeds; out-of-sample fits all of SEEDS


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
    short_lag_count: int = N_SHORT_LAGS     # the AR head (DU-005); the fold inputs must match
    volatility_window: int = SD_WINDOW
    df_floor: int = DF_FLOOR                # the floor the fold's graph was screened at
    network: str = "v1"
    lags: int | None = None
    weight_decay: float = WEIGHT_DECAY
    rgat_layers: int = RGAT_LAYERS
    screen: str = "original"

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
        if self.network == "v1":
            if type(self.hidden) is not int or self.hidden not in APPROVED_WIDTHS:
                raise ValueError(f"hidden must be an approved width {sorted(APPROVED_WIDTHS)}")
            if not isinstance(self.lr, float) or self.lr not in APPROVED_LEARNING_RATES:
                raise ValueError(f"lr must be an approved learning rate {sorted(APPROVED_LEARNING_RATES)}")
            if type(self.epochs) is not int or self.epochs not in APPROVED_EPOCHS:
                raise ValueError(f"epochs must be an approved budget {sorted(APPROVED_EPOCHS)}")
            if not isinstance(self.dropout, float) or self.dropout not in APPROVED_DROPOUTS:
                raise ValueError(f"dropout must be an approved dropout {sorted(APPROVED_DROPOUTS)}")
            if self.lags is not None:
                raise ValueError("v1 lags must be None")
            if type(self.weight_decay) is not float or self.weight_decay != WEIGHT_DECAY:
                raise ValueError("v1 weight_decay must be 0.1")
            if type(self.rgat_layers) is not int or self.rgat_layers != RGAT_LAYERS:
                raise ValueError("v1 rgat_layers must be 2")
        elif self.network == "v2":
            if type(self.hidden) is not int or self.hidden not in V2_APPROVED_WIDTHS:
                raise ValueError(f"v2 hidden must be an approved width {sorted(V2_APPROVED_WIDTHS)}")
            if not isinstance(self.lr, float) or self.lr not in V2_APPROVED_LEARNING_RATES:
                raise ValueError(f"v2 lr must be an approved learning rate {sorted(V2_APPROVED_LEARNING_RATES)}")
            if type(self.epochs) is not int or self.epochs not in V2_APPROVED_EPOCHS:
                raise ValueError(f"v2 epochs must be an approved budget {sorted(V2_APPROVED_EPOCHS)}")
            if not isinstance(self.dropout, float) or self.dropout not in V2_APPROVED_DROPOUTS:
                raise ValueError(f"v2 dropout must be an approved dropout {sorted(V2_APPROVED_DROPOUTS)}")
            if type(self.lags) is not int or self.lags not in V2_APPROVED_LAGS:
                raise ValueError(f"v2 lags must be one of {sorted(V2_APPROVED_LAGS)}")
            if type(self.weight_decay) is not float or self.weight_decay not in V2_APPROVED_WEIGHT_DECAYS:
                raise ValueError(f"v2 weight_decay must be one of {sorted(V2_APPROVED_WEIGHT_DECAYS)}")
            if type(self.rgat_layers) is not int or self.rgat_layers not in V2_APPROVED_RGAT_LAYERS:
                raise ValueError(f"v2 rgat_layers must be one of {sorted(V2_APPROVED_RGAT_LAYERS)}")
        else:
            raise ValueError("network must be 'v1' or 'v2'")
        if not math.isfinite(self.lam) or (self.lam != 0 if self.case == "cpi_only" else self.lam <= 0):
            raise ValueError("cpi_only needs lam = 0 and forecast_all needs a finite lam > 0 (PR-12.1)")
        if not isinstance(self.lam, float) or self.lam not in APPROVED_LAMBDAS:
            raise ValueError(f"lam must be an approved lambda {sorted(APPROVED_LAMBDAS)}")
        if type(self.short_lag_count) is not int or not MIN_SHORT_LAGS <= self.short_lag_count <= MAX_SHORT_LAGS:
            raise ValueError(f"short_lag_count must be an integer in [{MIN_SHORT_LAGS}, {MAX_SHORT_LAGS}] (DU-005)")
        if type(self.volatility_window) is not int or not MIN_SD_WINDOW <= self.volatility_window <= MAX_SD_WINDOW:
            raise ValueError(f"volatility_window must be an integer in [{MIN_SD_WINDOW}, {MAX_SD_WINDOW}] (DU-005)")
        if (self.short_lag_count, self.volatility_window) not in APPROVED_HEADS:
            raise ValueError(f"(short_lag_count, volatility_window) must be an approved head {sorted(APPROVED_HEADS)}")
        if type(self.df_floor) is not int or self.df_floor not in DF_FLOORS:
            raise ValueError(f"df_floor must be one of {DF_FLOORS}")
        if self.screen not in ("original", "power"):
            raise ValueError("screen must be 'original' or 'power'")

    @property
    def hyperparameters(self) -> dict[str, float | int | str]:
        payload: dict[str, float | int | str] = {
            "lr": self.lr, "hidden": self.hidden, "dropout": self.dropout, "lam": self.lam, "epochs": self.epochs,
            "short_lag_count": self.short_lag_count, "volatility_window": self.volatility_window,
            "df_floor": self.df_floor,
        }
        if self.network != "v1":
            lags = self.lags
            if type(lags) is not int:
                raise ValueError("v2 lags must be an integer")
            payload["network"] = self.network
            payload["lags"] = lags
            payload["weight_decay"] = self.weight_decay
            payload["rgat_layers"] = self.rgat_layers
        if self.screen != "original":
            payload["screen"] = self.screen
        return payload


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
    short_lag_count: int = N_SHORT_LAGS,
    volatility_window: int = SD_WINDOW,
    df_floor: int = DF_FLOOR,
    network: str = "v1",
    lags: int | None = None,
    weight_decay: float = WEIGHT_DECAY,
    rgat_layers: int = RGAT_LAYERS,
    screen: str = "original",
) -> tuple[RunSpec, ...]:
    """Every (case, arm, horizon, fold, seed), sorted; cpi_only always carries λ = 0."""
    folds = tuple(fold_ids)
    runs = sorted(
        RunSpec(horizon=h, fold_id=f, case=c, arm=a, seed=s, lam=0.0 if c == "cpi_only" else lam,
                lr=lr, hidden=hidden, dropout=dropout, epochs=epochs, short_lag_count=short_lag_count,
                volatility_window=volatility_window, df_floor=df_floor,
                network=network, lags=lags, weight_decay=weight_decay, rgat_layers=rgat_layers,
                screen=screen)
        for h in horizons for f in folds for c in cases for a in arms for s in seeds
    )
    if len(set(runs)) != len(runs):
        raise ValueError("the run matrix has duplicate fits")
    return tuple(runs)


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


def forecasts_test_period(fold: FoldWindow) -> bool:
    """True when the last forecast month of ``fold`` falls on or after 2010-01 (PR-3.9's test block).

    A fold that straddles the boundary counts as test, so a gate built on this fails closed.
    """
    return fold.month_ends[max(fold.test_positions)] >= _TEST_START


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

