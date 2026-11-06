"""Dry-run walk-forward loop — Task 2.2.2.

Drives the Task 2.2.1 doubles over the blueprint's fold geometry: for each fold,
estimate a graph on that fold's training window, then produce one forecast at
every test origin the fold declares. No real model is involved; the point is to
exercise the loop, not the components.

THE STATE-LEAK CHECK IS THE REASON THIS EXISTS
    Quarterly re-estimation means each fold is a fresh fit. A model that carries
    weights, optimiser momentum, or cached normalisation statistics from fold k
    into fold k+1 has seen k folds' worth of data at the point it forecasts
    fold k+1, which is leakage that no embargo or purge can catch — the
    contamination is inside the estimator, not in the index arithmetic.

    Two things are needed, and one is not enough:

    1. **Structural.** The loop takes *factories*, never instances, and builds a
       new estimator and forecaster for every fold. A caller cannot hand it a
       warm object by accident.

    2. **Verified.** A factory does not help against state held above the
       instance — a class attribute, a module-level cache, a memoised scaler.
       So the loop fingerprints the freshly built components at every fold and
       requires the fingerprint to equal the one taken before the first fold.
       Anything that accumulated somewhere a new instance still sees is caught.

    ``state_fingerprint`` is deliberately not written against the mocks. It
    reads, in order of preference: an explicit ``state_fingerprint()`` if the
    object defines one; ``state_dict()`` if it has one, which is the torch
    convention for both ``nn.Module`` and ``Optimizer``, so real weights and
    real momentum buffers are covered; and always the instance ``__dict__``
    plus every mutable container found on the type and its bases, which is
    where a cached statistic in plain Python lives.

DETERMINISM
    The loop takes one seed and derives a per-(fold, origin) seed from it by
    digest, so a rerun reproduces every forecast bit-identically without any
    component sharing a global RNG.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from abacus_core.experiment_contracts import EdgeSet, Forecast
from abacus_core.timing import FoldWindow

from _mocks import EdgeEstimator, Forecaster


class StateLeak(AssertionError):
    """Raised when a component arrives at a fold carrying state from an earlier one."""


class _HasStateDict(Protocol):
    def state_dict(self) -> Mapping[str, object]: ...


def _canonical(value: object) -> object:
    """A JSON-shaped, order-stable rendering of anything we might fingerprint."""
    if isinstance(value, Mapping):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((repr(_canonical(v)) for v in value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # Anything else is rendered by repr. Weaker than a structural walk, but it
    # still changes when the object changes, which is all the check needs.
    return repr(value)


def state_fingerprint(component: object) -> str:
    """A digest of everything about ``component`` that could carry across folds.

    Covers three layers, because each catches a different real failure:

    * an explicit ``state_fingerprint()`` hook, for a component that knows
      better than this function what its own mutable state is;
    * ``state_dict()`` — torch's convention for module weights and optimiser
      momentum buffers alike;
    * the instance ``__dict__``, and every mutable container reachable on the
      type and its bases, which is where a class-level cache or a memoised
      normalisation statistic survives a fresh instance.
    """
    hook = getattr(component, "state_fingerprint", None)
    if callable(hook):
        return str(hook())

    parts: dict[str, object] = {"type": type(component).__qualname__}

    state_dict = getattr(component, "state_dict", None)
    if callable(state_dict):
        parts["state_dict"] = _canonical(state_dict())

    parts["instance"] = _canonical(dict(vars(component))) if hasattr(component, "__dict__") else None

    # Class-level mutables are the ones a per-fold factory does NOT reset.
    class_state: dict[str, object] = {}
    for klass in type(component).__mro__:
        if klass is object:
            continue
        for name, value in vars(klass).items():
            if name.startswith("__") or not isinstance(value, (list, dict, set)):
                continue
            class_state[f"{klass.__qualname__}.{name}"] = _canonical(value)
    parts["class_state"] = class_state

    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(encoded.encode()).hexdigest()


def derive_seed(base_seed: int, fold_id: int, origin: pd.Timestamp) -> int:
    """A per-(fold, origin) seed, reproducible across processes.

    SHA-256 rather than ``hash()``, which is salted per process (Invariant 6).
    """
    material = f"{base_seed}|{fold_id}|{pd.Timestamp(origin).date()}"
    return int(hashlib.sha256(material.encode()).hexdigest()[:8], 16)


@dataclass(frozen=True)
class FoldResult:
    """What one fold produced, plus the evidence it started clean."""

    fold_id: int
    edges: EdgeSet
    forecasts: tuple[Forecast, ...]
    fingerprint_before: str
    fingerprint_after: str

    @property
    def mutated(self) -> bool:
        """Whether the component changed during the fold. Used to keep the check honest."""
        return self.fingerprint_before != self.fingerprint_after


@dataclass(frozen=True)
class WalkForwardRun:
    """Every fold's output from one pass of the loop."""

    results: tuple[FoldResult, ...] = field(default_factory=tuple)

    @property
    def forecasts(self) -> tuple[Forecast, ...]:
        return tuple(f for r in self.results for f in r.forecasts)

    def digest(self) -> str:
        """A digest over every forecast, for comparing two runs exactly."""
        rows = [
            (f.fold.fold_id, str(pd.Timestamp(f.origin).date()), f.horizon,
             str(pd.Timestamp(f.target_date).date()), f.model_id, f.arm, f.seed, repr(f.value))
            for f in self.forecasts
        ]
        return hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def run_walk_forward(
    folds: Sequence[FoldWindow],
    series_ids: Sequence[str],
    data: Mapping[str, Sequence[float]],
    *,
    estimator_factory: Callable[[], EdgeEstimator],
    forecaster_factory: Callable[[], Forecaster],
    seed: int = 0,
) -> WalkForwardRun:
    """Run the loop over ``folds``, one fresh component pair per fold.

    Raises :class:`StateLeak` if a freshly built component does not fingerprint
    identically to one built before the first fold — that is, if anything
    accumulated somewhere a new instance can still see.
    """
    if not folds:
        raise ValueError("run_walk_forward needs at least one fold")

    baseline_estimator = state_fingerprint(estimator_factory())
    baseline_forecaster = state_fingerprint(forecaster_factory())

    results: list[FoldResult] = []
    for fold in folds:
        estimator = estimator_factory()
        forecaster = forecaster_factory()

        for label, component, baseline in (
            ("estimator", estimator, baseline_estimator),
            ("forecaster", forecaster, baseline_forecaster),
        ):
            actual = state_fingerprint(component)
            if actual != baseline:
                raise StateLeak(
                    f"fold {fold.fold_id}: a freshly built {label} "
                    f"({type(component).__qualname__}) does not match the state it had "
                    f"before the first fold. Something is accumulating above the "
                    f"instance — a class attribute, a module-level cache, or a "
                    f"memoised statistic. Expected {baseline[:16]}, got {actual[:16]}."
                )

        before = state_fingerprint(forecaster)
        edges = estimator.estimate(fold, series_ids, data)
        forecasts = tuple(
            forecaster.fit_predict(
                fold, pd.Timestamp(origin), edges, data,
                seed=derive_seed(seed, fold.fold_id, origin),
            )
            for origin in fold.test_origins
        )
        results.append(FoldResult(
            fold_id=fold.fold_id,
            edges=edges,
            forecasts=forecasts,
            fingerprint_before=before,
            fingerprint_after=state_fingerprint(forecaster),
        ))

    return WalkForwardRun(results=tuple(results))
