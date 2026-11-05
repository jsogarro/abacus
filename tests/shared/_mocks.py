"""Test doubles for the walk-forward dry run — Task 2.2.1.

Stand-ins for the ST-GNN, the edge estimators and the baselines, so the walk-forward
loop (2.2.2), the contract assertions (2.2.3) and the validation harness (2.2.4) can all
be exercised before a single real component exists.

WHAT A DOUBLE IS FOR HERE
    Not "fake data to fill a hole." Each double implements the exact interface its real
    counterpart will implement, so the loop that drives them is tested for real. When
    the R-GAT lands it drops into a harness that already works.

    They are also deliberately WRONG in known ways. MockConstantForecaster always says
    2.0; MockRandomWalkForecaster is exactly the MASE denominator and must therefore
    score 1.000 (Invariant 1). A harness that cannot tell these apart cannot tell a
    good model from a bad one either.

DESIGN RULES
    1. Deterministic. Same seed, same fold, same output — always (Invariant 6). The
       draws come from SHA-256, not ``hash()``, which is salted per process.
    2. Contract-respecting. The doubles construct real FoldWindow, EdgeSet, Forecast
       and ExperimentRun objects, so the dry run exercises the same validation the
       real pipeline will.
    3. No hidden peeking. MockEdgeEstimator reads only its fold's training window, so a
       leak in the LOOP surfaces as a ContractViolation rather than passing quietly.

REBUILT AGAINST THE REAL INTERFACES
    The design sketch for this task predates the contracts landing, and was written
    against a standalone Fold carrying its own origin, horizon and target_date, with
    dates on the first of the month. Those are gone:

    * ``timing.FoldWindow`` owns fold geometry. It carries explicit row membership on
      a month-end grid and a whole block of test origins, not one origin, so a
      forecaster is asked for a prediction at a named origin drawn from that block.
    * ``build_monthly_folds`` is the fold source. The sketch's throwaway ``make_folds``
      is gone; tests use the blueprint per-horizon configuration instead.
    * ``EdgeSet`` takes the fold itself rather than a fold id, and a forward-label
      estimator must declare the horizon its labels were formed at.
    * Everything is on the month-end grid, so a horizon advances by month ends and
      ``data`` is indexed by position against ``fold.month_ends``.

Owner: Bonnie Ng · Reviewer: TBD · Task 2.2.1
"""
from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from abacus_core.experiment_contracts import (
    EdgeSet,
    ExperimentRun,
    Forecast,
    last_label_eligible_origin,
)
from abacus_core.timing import FoldWindow

#: A fixed point in time for run manifests, so a manifest is reproducible.
MOCK_TIMESTAMP = dt.datetime(2026, 9, 22, 12, 0)


# ---------------------------------------------------------------- interfaces
class EdgeEstimator(Protocol):
    """Anything that turns a fold plus its training data into a graph.

    Real implementations: Granger-BH (Arm 1), Granger-BH + FFD (Arm 2),
    density-matched correlation (Arm 3), degree-preserving rewiring (Arm 4).
    """

    name: str
    arm: str

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet: ...


class Forecaster(Protocol):
    """Anything that turns a fold, an origin and a graph into a prediction.

    Real implementations: the ST-GNN, SARIMA, XGBoost, and the benchmark panel.
    """

    name: str
    arm: str
    horizon: int

    @property
    def hyperparameters(self) -> Mapping[str, object]: ...

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast: ...


def _stable_unit(*parts: object) -> float:
    """A repeatable pseudo-random number in [0, 1) from the given parts.

    Not random at all — a hash. Deterministic across machines and Python runs, which
    ``hash()`` is not. Invariant 6 needs bit-identical output on a fresh machine.
    """
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def observed(fold: FoldWindow, values: Sequence[float], origin: pd.Timestamp) -> list[float]:
    """The values a forecaster may see at this origin: months up to and including it.

    ``values`` is positional against ``fold.month_ends``, so this is the one place
    that turns a date into a slice. A double that reached past it would be peeking.

    A shorter-than-grid series is legitimate — a series that starts late simply has
    fewer values — so this does not require equal lengths. What it does require is
    that the values reach the requested origin. Without that, a prefix ending before
    the origin returns a stale last observation and the caller gets a number with no
    signal that the history never arrived: the random walk would forecast that stale
    value, and MockSTGNN would build a persistence term from it.
    """
    cutoff = pd.Timestamp(origin)
    if not values:
        raise ValueError("observed() needs at least one value; got an empty series")
    covered = sum(1 for position in range(min(len(values), len(fold.month_ends)))
                  if fold.month_ends[position] <= cutoff)
    if covered == 0:
        raise ValueError(
            f"observed() was asked for origin {cutoff.date()} but the values start "
            f"after it; the series does not reach this origin"
        )
    required = sum(1 for end in fold.month_ends if end <= cutoff)
    if len(values) < required:
        raise ValueError(
            f"observed() was asked for origin {cutoff.date()}, which is month "
            f"{required} of this fold's grid, but only {len(values)} values were "
            f"supplied; the series stops before the origin"
        )
    return [value for position, value in enumerate(values)
            if position < len(fold.month_ends) and fold.month_ends[position] <= cutoff]


def graph_signature(edges: EdgeSet | None) -> str:
    """A structure-sensitive rendering of a graph, stable under edge ordering.

    Edge COUNT is not enough to identify a graph, and for this project it is the
    one thing the arms deliberately hold equal: Arm 3 is density-matched to Arm 1
    and Arm 4 is degree-preserving, so all three carry the same number of edges by
    construction. A lever keyed on count alone returns the same prediction for all
    three, which makes the matched-arm comparison — the entire ablation — a
    guaranteed null.

    Direction is preserved, because Granger runs both directions and (a, b) is not
    (b, a). Sorting makes the signature independent of the order the estimator
    happened to emit.

    An absent graph and an empty graph are the same thing here: Arm 5 and a
    zero-edge fallback must not be distinguishable by the model.
    """
    if edges is None or not edges.edges:
        return ""
    return "|".join(f"{source}>{target}" for source, target in sorted(edges.edges))


def _target_date(origin: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin) + pd.offsets.MonthEnd(horizon)


# ---------------------------------------------------------------- edge estimators
@dataclass
class MockEdgeEstimator:
    """Emits a deterministic graph at a chosen density.

    Density is the lever that matters. Arm 3 must be density-matched to Arm 1 and
    Arm 4 must preserve Arm 1's degree sequence, so the loop has to handle graphs of
    a given size. Set density to 0.0 to exercise the empty-graph fallback path.
    """

    name: str = "mock-granger"
    density: float = 0.05
    arm: str = "arm1"
    horizon: int = 6
    excluded_pairs: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    lag_order: int = 6

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        edges: list[tuple[str, str]] = []
        p_value: dict[tuple[str, str], float] = {}
        excluded = {tuple(sorted(pair)) for pair in self.excluded_pairs}
        for source in series_ids:
            for target in series_ids:
                if source == target or tuple(sorted((source, target))) in excluded:
                    continue
                draw = _stable_unit(self.name, self.arm, fold.fold_id, source, target)
                if draw < self.density:
                    edges.append((source, target))
                    p_value[(source, target)] = draw * 0.05
        # This estimator does not read `data` at all — none of the four here do.
        # The parameter exists to satisfy the EdgeEstimator interface a real
        # Granger estimator will need. What EdgeSet.__post_init__ validates is the
        # DECLARED estimation_start/estimation_end against the fold; it cannot tell
        # whether an estimator actually read future data, only whether the window it
        # claims is in bounds. Do not tighten the caller believing there is a
        # read-check here.
        return EdgeSet(
            fold=fold,
            edges=edges,
            estimator="granger",
            arm=self.arm,
            lag_order=self.lag_order,
            estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, self.horizon),
            horizon=self.horizon,
            p_value=p_value,
            excluded_pairs=self.excluded_pairs,
        )


@dataclass
class MockNoGraphEstimator:
    """Arm 5. Returns an empty graph, legally.

    ``none`` is not a forward-label estimator, so it declares no horizon: there is no
    dependent variable to realize.
    """

    name: str = "mock-no-graph"
    arm: str = "arm5"

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return EdgeSet(
            fold=fold, edges=[], estimator="none", arm=self.arm, lag_order=0,
            estimation_start=fold.train_start, estimation_end=fold.train_end,
        )


@dataclass
class MockTestBlockLeakEstimator:
    """Leak one: estimates straight through the fold boundary into the test block.

    Exists to be caught. The estimation window ends at the fold's first test origin,
    which is past ``train_end`` on any geometry, so the training-window bound rejects
    it whatever the horizon. If this ever stops raising, the tripwire has been
    disarmed and every later result is suspect.
    """

    name: str = "mock-leaky-test-block"
    arm: str = "leaky"

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return EdgeSet(
            fold=fold,
            edges=[(series_ids[0], series_ids[1])] if len(series_ids) > 1 else [],
            estimator="granger", arm=self.arm, lag_order=6,
            estimation_start=fold.train_start,
            estimation_end=fold.test_start,       # <-- past train_end. Must raise.
            horizon=6,
        )


@dataclass
class MockLabelWindowLeakEstimator:
    """Leak two: stays inside the training block, but its own labels do not.

    A distinct failure from the first, and the subtler one. The estimation window
    ends exactly at ``train_end``, which the training-window bound allows, but the
    forward h-month dependent variable formed at that origin reads h months further
    on. Whether that is a leak depends on the fold: a blueprint fold carries the
    purge inside its window, so ``train_end`` is already label-safe and this double
    is legal there. On a fold whose purge does not cover the horizon — a policy with
    ``purge_months=0``, or a hand-built window — the label window runs past the
    training block and the label-eligible bound rejects it.
    """

    name: str = "mock-leaky-label-window"
    arm: str = "leaky"
    horizon: int = 6

    def estimate(self, fold: FoldWindow, series_ids: Sequence[str],
                 data: Mapping[str, Sequence[float]] | None = None) -> EdgeSet:
        return EdgeSet(
            fold=fold,
            edges=[(series_ids[0], series_ids[1])] if len(series_ids) > 1 else [],
            estimator="granger", arm=self.arm, lag_order=6,
            estimation_start=fold.train_start,
            estimation_end=fold.train_end,        # <-- labels read h months past it.
            horizon=self.horizon,
        )


# ---------------------------------------------------------------- forecasters
@dataclass
class MockRandomWalkForecaster:
    """The MASE denominator. Predicts that the last observed value repeats.

    Invariant 1 says this must score MASE = 1.000 on every fold and every target.
    It is the single most useful double here: if the harness gives it anything
    other than 1.000, the metric code is wrong, not the model.
    """

    name: str = "mock-random-walk"
    arm: str = "benchmark"
    horizon: int = 6

    @property
    def hyperparameters(self) -> Mapping[str, object]:
        return {}

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast:
        history = observed(fold, data["target"], origin)
        value = history[-1] if history else 0.0
        return Forecast(fold, origin, self.horizon, _target_date(origin, self.horizon),
                        self.name, self.arm, seed, value, Forecast.FROZEN_TARGET_OBJECT)


@dataclass
class MockConstantForecaster:
    """Always predicts the same number. Deliberately useless.

    A harness that scores this well is broken. Set to 2.0 — near the long-run US
    average — precisely because a plausible-looking wrong answer is the hard case.
    """

    name: str = "mock-constant"
    constant: float = 2.0
    arm: str = "control"
    horizon: int = 6

    @property
    def hyperparameters(self) -> Mapping[str, object]:
        return {"constant": self.constant}

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast:
        return Forecast(fold, origin, self.horizon, _target_date(origin, self.horizon),
                        self.name, self.arm, seed, self.constant,
                        Forecast.FROZEN_TARGET_OBJECT)


@dataclass
class MockSTGNN:
    """Stand-in for the real model. Deterministic given (fold, origin, seed, graph).

    ``graph_sensitivity`` is the lever for the ablation machinery: at 0.0 the output
    is identical whatever graph it is handed, so Arms 1 through 5 must score
    identically. Above 0.0 the graph shifts the answer. That gives the ablation code
    a known signal and a known null before real results exist.

    ``skip_weight`` mirrors the architecture's AR head plus skip connection — the
    model can fall back to persistence when the graph is uninformative (A-2).
    """

    name: str = "mock-stgnn"
    arm: str = "arm1"
    horizon: int = 6
    graph_sensitivity: float = 0.0
    skip_weight: float = 0.8
    noise: float = 0.0

    @property
    def hyperparameters(self) -> Mapping[str, object]:
        return {
            "graph_sensitivity": self.graph_sensitivity,
            "skip_weight": self.skip_weight,
            "noise": self.noise,
        }

    def fit_predict(self, fold: FoldWindow, origin: pd.Timestamp, edges: EdgeSet | None,
                    data: Mapping[str, Sequence[float]], seed: int = 0) -> Forecast:
        history = observed(fold, data["target"], origin)
        persistence = history[-1] if history else 0.0

        # Keyed on the edge SET, not its size — see graph_signature. An absent or
        # empty graph contributes exactly zero, so Arm 5 is the clean baseline.
        signature = graph_signature(edges)
        graph_term = (
            0.0 if not signature
            else self.graph_sensitivity * (_stable_unit(self.name, signature) - 0.5)
        )

        jitter = 0.0
        if self.noise:
            jitter = self.noise * (_stable_unit(self.name, fold.fold_id, origin, seed) - 0.5)

        value = self.skip_weight * persistence + graph_term + jitter
        return Forecast(fold, origin, self.horizon, _target_date(origin, self.horizon),
                        self.name, self.arm, seed, value, Forecast.FROZEN_TARGET_OBJECT)


# ---------------------------------------------------------------- synthetic economy
@dataclass
class SyntheticEconomy:
    """A toy economy where the true edges are known. Groundwork for Task 2.2.4.

    ``driver`` leads ``target`` by ``lead_months``; every other series is independent
    noise. An edge estimator that cannot recover driver -> target here, and reject
    target -> driver, will not be trusted on real data. Invariant 5 is exactly this.
    """

    n_series: int = 6
    n_months: int = 240
    lead_months: int = 3
    signal: float = 0.8
    seed: int = 20260919

    @property
    def series_ids(self) -> list[str]:
        return ["target", "driver"] + [f"noise_{index}" for index in range(self.n_series - 2)]

    @property
    def true_edges(self) -> set[tuple[str, str]]:
        return {("driver", "target")}

    def generate(self) -> dict[str, list[float]]:
        values: dict[str, list[float]] = {}
        driver = [_stable_unit(self.seed, "driver", month) - 0.5 for month in range(self.n_months)]
        values["driver"] = driver

        target: list[float] = []
        for month in range(self.n_months):
            own = _stable_unit(self.seed, "target", month) - 0.5
            led = driver[month - self.lead_months] if month >= self.lead_months else 0.0
            target.append(self.signal * led + (1 - self.signal) * own)
        values["target"] = target

        for series_id in self.series_ids[2:]:
            values[series_id] = [
                _stable_unit(self.seed, series_id, month) - 0.5
                for month in range(self.n_months)
            ]
        return values


# ---------------------------------------------------------------- run manifests
def _mock_digest(*parts: object) -> str:
    """A 64-character SHA-256 digest, the shape ExperimentRun pins its hashes to."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def _mock_commit(*parts: object) -> str:
    """A 40-character lowercase hex string, the shape of a full git object name."""
    return _mock_digest(*parts)[:40]


def mock_run_manifest(forecaster: Forecaster, *, seed: int = 0,
                      config: Mapping[str, object] | None = None) -> ExperimentRun:
    """A run manifest for one mock run, with identity inputs in their pinned shapes.

    The dry run needs somewhere to record what produced a forecast before any real
    run exists, and ExperimentRun refuses anything that is not a full git object name
    and two SHA-256 digests, so the doubles have to supply real-shaped ones.
    """
    return ExperimentRun(
        run_id=f"mock-{forecaster.name}-{seed}",
        code_commit=_mock_commit("code", forecaster.name),
        config_hash=_mock_digest("config", forecaster.name, sorted((config or {}).items())),
        prereg_hash=ExperimentRun.FROZEN_PREREG_HASH or _mock_digest("prereg", "task-2.2.1"),
        seed=seed,
        hyperparameters=dict(forecaster.hyperparameters),
        arm=forecaster.arm,
        timestamp=MOCK_TIMESTAMP,
    )
