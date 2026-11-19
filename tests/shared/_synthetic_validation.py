"""Synthetic ground-truth validation harness — Task 2.2.4, Invariant 5.

Invariant 5 says edges are recoverable on a synthetic economy with a known
directed dependency, and the reverse direction is rejected at the stated FDR.
This is the harness that decides that, and it is the only place in the project
where an estimator is scored against a graph we actually know.

WRITTEN AGAINST THE INTERFACE, NOT THE MOCKS
    Every function here takes an ``EdgeEstimator`` — the Protocol the Granger-BH
    arms will implement — or an ``EdgeSet`` those produce. Nothing imports a
    concrete double, and nothing depends on how edges were drawn. When Arm 1
    lands, it goes through unchanged.

    That is what makes the harness worth having. A validator that only works on
    the doubles proves that the doubles are self-consistent, which is not a
    claim about anything.

WHAT IS AND IS NOT A FALSE POSITIVE
    ``SyntheticEconomy`` has exactly one true edge, ``driver -> target``. Every
    other ordered pair is null by construction, so any edge among them is a
    false discovery. The reverse edge ``target -> driver`` is counted
    separately rather than folded into the false-positive total, because it is
    the failure the invariant names: an estimator that reports it has not
    merely lost precision, it has the causal direction backwards, and a
    lead-lag screen that does that is unusable regardless of its FDR.

FDR IS AN EXPECTATION, SO IT IS NOT A PER-TRIAL TEST
    ``false_discovery_proportion`` divides false discoveries by *discoveries* —
    the quantity BH controls. But BH controls its **expectation**, and this
    economy has exactly one true edge, so a single trial's FDP can only take
    the values 0, 1/2, 2/3, ... Requiring FDP <= 0.10 on one realisation is
    therefore a demand for *zero* false positives, which is Bonferroni's
    guarantee and not the one being claimed.

    Measured: a correct lead-lag screen with BH at 0.10 recovers
    ``driver -> target`` at p = 0 and also admits ``noise_1 -> noise_0`` at
    p = 0.0045, a chance finding among independent series. FDP for that trial
    is 0.50, and the screen is behaving exactly as specified.

    So the invariant splits in two:

    * **Per trial** (``passes``): every true edge recovered, and no reverse
      edge. Deterministic, and what PR-19.5 names.
    * **Across trials** (``assert_fdr_controlled``): mean FDP over independent
      economies is within the stated level. That is the claim BH actually
      makes, and it needs more than one economy to evaluate.

    An estimator that discovers nothing has an FDP of 0.0, which is why the
    per-trial clause requires the true edge and the two cannot be traded off.
"""
from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import pandas as pd

from abacus_core.experiment_contracts import EdgeSet
from abacus_core.model.graph_parallel import parallel_map, usable_cpus
from abacus_core.timing import FoldWindow

from _mocks import EdgeEstimator, SyntheticEconomy

_T = TypeVar("_T")


class RecoveryFailure(AssertionError):
    """Raised when an estimator fails Invariant 5 against a known economy."""


@dataclass(frozen=True)
class RecoveryReport:
    """What an estimator found on an economy whose true graph is known."""

    true_edges: tuple[tuple[str, str], ...]
    recovered: tuple[tuple[str, str], ...]
    missed: tuple[tuple[str, str], ...]
    reverse_found: tuple[tuple[str, str], ...]
    false_positives: tuple[tuple[str, str], ...]
    n_discoveries: int
    n_null_pairs: int

    @property
    def false_discovery_proportion(self) -> float:
        """False discoveries over discoveries. Zero discoveries scores 0.0."""
        if self.n_discoveries == 0:
            return 0.0
        return (len(self.false_positives) + len(self.reverse_found)) / self.n_discoveries

    @property
    def power(self) -> float:
        """Recovered true edges over true edges."""
        return len(self.recovered) / len(self.true_edges) if self.true_edges else 0.0

    def passes(self) -> bool:
        """The per-trial half of Invariant 5: every true edge, no reverse edge.

        No FDR argument. FDP is reported but not asserted here — see the module
        docstring, and ``assert_fdr_controlled`` for the across-trials half.
        Recovering nothing gives an FDP of 0.0, so the true-edge clause is what
        stops an empty graph passing.
        """
        return not self.missed and not self.reverse_found

    def describe(self) -> str:
        return (
            f"recovered {len(self.recovered)}/{len(self.true_edges)} true edges "
            f"(power {self.power:.2f}); reverse edges {list(self.reverse_found)}; "
            f"{len(self.false_positives)} false positives over {self.n_discoveries} "
            f"discoveries among {self.n_null_pairs} null pairs; "
            f"FDP {self.false_discovery_proportion:.3f}"
        )


def score_edges(edges: EdgeSet, economy: SyntheticEconomy) -> RecoveryReport:
    """Score any EdgeSet against an economy whose true graph is known.

    Takes an EdgeSet rather than an estimator so a caller can score edges that
    were produced anywhere — a real Arm 1 run, a stored artefact, a double.
    """
    # Built as explicit 2-tuples: tuple(pair) widens to tuple[str, ...] and
    # loses the pair shape the report is typed on.
    truth: set[tuple[str, str]] = {(a, b) for a, b in economy.true_edges}
    reverse: set[tuple[str, str]] = {(b, a) for a, b in truth}
    found: set[tuple[str, str]] = {(a, b) for a, b in edges.edges}

    ids = economy.series_ids
    ordered_pairs = {(a, b) for a in ids for b in ids if a != b}
    null_pairs = ordered_pairs - truth

    recovered = sorted(found & truth)
    missed = sorted(truth - found)
    reverse_found = sorted(found & reverse)
    false_positives = sorted(found & (null_pairs - reverse))

    return RecoveryReport(
        true_edges=tuple(sorted(truth)),
        recovered=tuple(recovered),
        missed=tuple(missed),
        reverse_found=tuple(reverse_found),
        false_positives=tuple(false_positives),
        n_discoveries=len(found),
        n_null_pairs=len(null_pairs),
    )


def synthetic_fold(economy: SyntheticEconomy, *,
                   start: str = "1990-01-31") -> FoldWindow:
    """A fold whose month grid matches the economy, for estimators that need one.

    Deliberately minimal: the economy is the object under test, not the fold
    geometry, which ``test_timing`` and ``test_mocks`` already cover. Purge and
    embargo are present but small, because an estimator still has to declare a
    legal estimation window to construct an EdgeSet at all.
    """
    from abacus_core.timing import TimingPolicy, build_monthly_folds

    months = pd.date_range(start, periods=economy.n_months, freq="ME")
    policy = TimingPolicy(
        mode="rolling", rolling_window_years=10, validation_months=0,
        test_months=12, embargo_months=3, purge_months=1,
        rolling_status="verified", stage_id="2.2.4",
    )
    folds = build_monthly_folds(months, policy, n_folds=1, min_train_months=1)
    if not folds:
        raise ValueError(
            f"economy of {economy.n_months} months is too short for one fold"
        )
    return folds[0]


def run_recovery_trial(
    estimator: EdgeEstimator,
    economy: SyntheticEconomy,
    *,
    fold: FoldWindow | None = None,
) -> RecoveryReport:
    """Run ``estimator`` on ``economy`` and score what it found.

    The estimator is handed the economy's own series IDs and generated values
    through the ``EdgeEstimator`` interface, so a real Granger-BH estimator and
    a double are called identically.
    """
    fold = synthetic_fold(economy) if fold is None else fold
    data = economy.generate()
    edges = estimator.estimate(fold, economy.series_ids, data)
    return score_edges(edges, economy)


def assert_invariant_5(
    estimator: EdgeEstimator,
    economy: SyntheticEconomy,
    *,
    fold: FoldWindow | None = None,
) -> RecoveryReport:
    """Assert the per-trial half: true edges recovered, reverse rejected.

    Returns the report on success so a caller can assert further. The FDR half
    is :func:`assert_fdr_controlled`, which needs several economies.
    """
    report = run_recovery_trial(estimator, economy, fold=fold)
    if not report.passes():
        reasons = []
        if report.missed:
            reasons.append(f"missed true edges {list(report.missed)}")
        if report.reverse_found:
            reasons.append(
                f"reported the REVERSE direction {list(report.reverse_found)} — "
                f"the estimator has the causal direction backwards"
            )
        raise RecoveryFailure(
            f"{type(estimator).__qualname__} fails Invariant 5: "
            + "; ".join(reasons) + f". {report.describe()}"
        )
    return report


# Below this many seeds a fork costs more than it saves, and the fast tier's small sweeps keep
# running in-process (a test double that counts calls in the parent sees every one).
POOL_MIN_SEEDS = 64


def sweep_workers(n_seeds: int) -> int:
    """``ABACUS_SWEEP_WORKERS``, else usable CPUs for a long sweep and 1 for a short one; never above ``n_seeds``."""
    raw = os.environ.get("ABACUS_SWEEP_WORKERS")
    wanted = int(raw) if raw else (usable_cpus() if n_seeds >= POOL_MIN_SEEDS else 1)
    return max(1, min(wanted, n_seeds))


def _map_seeds(trial: Callable[[int], _T], seeds: Sequence[int], workers: int | None) -> list[_T]:
    """``[trial(s) for s in seeds]`` in seed order, the tail forked across ``workers`` processes.

    The first seed runs in this process, so anything ``trial`` memoises in shared state (the
    fixed-b references) is built before the fork and inherited, not rebuilt in every worker.
    """
    seeds = list(seeds)
    if not seeds:
        return []
    count = sweep_workers(len(seeds)) if workers is None else max(1, min(workers, len(seeds)))
    head = parallel_map(trial, seeds[:1], 1)
    return head + parallel_map(trial, seeds[1:], min(count, len(seeds) - 1) or 1)


@dataclass(frozen=True)
class FdrReport:
    """Mean false-discovery proportion over independent synthetic economies."""

    trials: tuple[RecoveryReport, ...]

    @property
    def mean_fdp(self) -> float:
        return (sum(r.false_discovery_proportion for r in self.trials)
                / len(self.trials)) if self.trials else 0.0

    @property
    def mean_power(self) -> float:
        return sum(r.power for r in self.trials) / len(self.trials) if self.trials else 0.0

    def describe(self) -> str:
        per_trial = ", ".join(f"{r.false_discovery_proportion:.2f}" for r in self.trials)
        return (f"{len(self.trials)} trials; mean FDP {self.mean_fdp:.3f}; "
                f"mean power {self.mean_power:.2f}; per-trial FDP [{per_trial}]")


def estimate_fdr(
    estimator_factory: Callable[[], EdgeEstimator],
    *,
    seeds: Sequence[int],
    economy_factory: Callable[[int], SyntheticEconomy] | None = None,
    workers: int | None = None,
) -> FdrReport:
    """Run one economy per seed and collect the false-discovery proportions.

    A fresh estimator per trial, for the same reason the walk-forward loop
    builds one per fold: a screen that accumulated state across economies would
    not be measuring what this claims to measure.
    """
    build = economy_factory or (lambda s: SyntheticEconomy(seed=s))
    trials = _map_seeds(lambda seed: run_recovery_trial(estimator_factory(), build(seed)), seeds, workers)
    return FdrReport(trials=tuple(trials))


def assert_fdr_controlled(
    estimator_factory: Callable[[], EdgeEstimator],
    *,
    seeds: Sequence[int],
    fdr: float,
    tolerance: float = 2.0,
) -> FdrReport:
    """Assert mean FDP is within ``fdr * tolerance`` across trials.

    The tolerance is not slack for a sloppy estimator; it is the coarseness of
    the statistic. With one true edge a trial's FDP is 0, 1/2 or 2/3, so the
    mean over any affordable number of trials is high-variance. Measured on a
    correctly implemented BH screen at q = 0.10: 0.125 over 8 trials, 0.063
    over 16, 0.113 over 32, 0.136 over 64, against a guarantee of
    q*m0/m = 0.0967. Asserting <= 0.10 directly would fail a correct estimator
    roughly half the time.

    :func:`assert_global_null_controlled` is the sharper test and should be
    preferred where the question is whether the screen's level is honest.
    """
    report = estimate_fdr(estimator_factory, seeds=seeds)
    if report.mean_fdp > fdr * tolerance:
        raise RecoveryFailure(
            f"mean false-discovery proportion {report.mean_fdp:.3f} exceeds "
            f"{fdr:.3f} x {tolerance:.1f} = {fdr * tolerance:.3f}. "
            f"{report.describe()}"
        )
    return report


def global_null_rejection_rate(
    estimator_factory: Callable[[], EdgeEstimator],
    *,
    seeds: Sequence[int],
    workers: int | None = None,
) -> float:
    """Fraction of economies with **no** true edge where the screen finds anything.

    Setting ``signal=0`` makes the target pure noise, so every ordered pair is
    null. Under the global null, FDR at level q reduces to the probability of
    making any rejection at all, which is bounded by q. That is a single
    Bernoulli rate rather than a mean of a coarse ratio, so it is far less
    noisy than :func:`estimate_fdr` and is the better instrument for asking
    whether a screen's stated level is honest.
    """
    found = _map_seeds(
        lambda seed: run_recovery_trial(estimator_factory(), SyntheticEconomy(signal=0.0, seed=seed)).n_discoveries > 0,
        seeds, workers,
    )
    return sum(found) / len(found) if found else 0.0


def assert_global_null_controlled(
    estimator_factory: Callable[[], EdgeEstimator],
    *,
    seeds: Sequence[int],
    fdr: float,
    tolerance: float = 1.5,
) -> float:
    """Assert the global-null rejection rate is within ``fdr * tolerance``."""
    rate = global_null_rejection_rate(estimator_factory, seeds=seeds)
    if rate > fdr * tolerance:
        raise RecoveryFailure(
            f"on economies with no true edge, the screen made a discovery in "
            f"{rate:.3f} of trials, above {fdr:.3f} x {tolerance:.1f} = "
            f"{fdr * tolerance:.3f}. Its stated level is not honest."
        )
    return rate


# ------------------------------------------------------------------ statistics
def lagged_correlation(x: Sequence[float], y: Sequence[float], lag: int) -> float:
    """Pearson correlation of ``y[t]`` against ``x[t - lag]``. Directed by construction."""
    if lag < 1:
        raise ValueError("lag must be at least 1; lag 0 carries no direction")
    pairs = [(x[t - lag], y[t]) for t in range(lag, min(len(x), len(y)))]
    if len(pairs) < 3:
        return 0.0
    n = len(pairs)
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    cov = sum((a - mx) * (b - my) for a, b in pairs)
    sx = math.sqrt(sum((a - mx) ** 2 for a, _ in pairs))
    sy = math.sqrt(sum((b - my) ** 2 for _, b in pairs))
    return 0.0 if sx == 0.0 or sy == 0.0 else cov / (sx * sy)


def correlation_pvalue(r: float, n: int) -> float:
    """Two-sided p-value for a Pearson r on ``n`` pairs, via the t approximation."""
    if n <= 2:
        return 1.0
    r = max(-0.999999999, min(0.999999999, r))
    t = abs(r) * math.sqrt((n - 2) / (1 - r * r))
    # Student-t survival via the incomplete beta, expressed with erfc for large
    # df. n is 200+ here, so the normal approximation is accurate to well under
    # the thresholds in use; kept explicit so the approximation is visible.
    return math.erfc(t / math.sqrt(2.0))


def benjamini_hochberg(pvalues: Mapping[tuple[str, str], float],
                       fdr: float) -> set[tuple[str, str]]:
    """The BH-surviving set at level ``fdr``. Empty when nothing survives."""
    if not pvalues:
        return set()
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    cutoff_rank = 0
    for rank, (_, p) in enumerate(ordered, start=1):
        if p <= fdr * rank / m:
            cutoff_rank = rank
    return {pair for pair, _ in ordered[:cutoff_rank]}
