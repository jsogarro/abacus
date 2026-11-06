"""Deterministic selection: pooled ensemble MSE and the minimum-MSE choice.

Task 6a.1.1, spec 1.6 and build plan 4.1.  Two rules live here and nowhere else:

``pooled_ensemble_mse``
    Average the seed predictions at every scored origin *first*, then square the
    error against the label, then average over the scored origins.  Averaging
    seed-specific MSEs instead would be a different, non-registered estimand.

``select_min_mse``
    Take the lowest loss over the whole evaluated union, ignoring incomplete
    configurations, with exact ties broken by the preassigned candidate id.
    There is no one-standard-error rule, no near-tie tolerance, no complexity
    index and no default preference.

Neither function knows which candidate is the default, so neither can prefer it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..experiment_contracts import ContractViolation
from .protocol import VALIDATION_SEEDS

__all__: tuple[str, ...] = (
    "pooled_ensemble_mse",
    "CandidateEvaluation",
    "Evaluation",
    "select_min_mse",
)


def _float_vector(value: ArrayLike, label: str) -> NDArray[np.float64]:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ContractViolation(f"{label} must be a numeric array") from error
    if array.ndim != 1:
        raise ContractViolation(f"{label} must be one-dimensional; got shape {array.shape}")
    return array


def _mask_vector(value: ArrayLike, label: str) -> NDArray[np.bool_]:
    array = np.asarray(value)
    if array.ndim != 1:
        raise ContractViolation(f"{label} must be one-dimensional; got shape {array.shape}")
    if array.dtype != np.bool_:
        raise ContractViolation(f"{label} must be a boolean array; got dtype {array.dtype}")
    return np.asarray(array, dtype=np.bool_)


def _scored_mask(
    mask: ArrayLike | Mapping[int, ArrayLike] | None,
    expected_seeds: tuple[int, ...],
    length: int,
) -> NDArray[np.bool_]:
    if mask is None:
        return np.ones(length, dtype=np.bool_)
    if isinstance(mask, Mapping):
        provided = tuple(sorted(mask))
        if provided != expected_seeds:
            raise ContractViolation(
                f"per-seed masks must cover exactly seeds {expected_seeds}; got {provided}"
            )
        resolved = _mask_vector(mask[expected_seeds[0]], "mask")
        for seed in expected_seeds[1:]:
            other = _mask_vector(mask[seed], "mask")
            if other.shape != resolved.shape or not np.array_equal(other, resolved):
                raise ContractViolation(
                    f"seed {seed} scores a different origin set; every seed must share one mask"
                )
        if resolved.shape[0] != length:
            raise ContractViolation(
                f"mask length {resolved.shape[0]} does not match {length} origins"
            )
        return resolved
    resolved = _mask_vector(mask, "mask")
    if resolved.shape[0] != length:
        raise ContractViolation(f"mask length {resolved.shape[0]} does not match {length} origins")
    return resolved


def pooled_ensemble_mse(
    predictions: Mapping[int, ArrayLike],
    labels: ArrayLike,
    mask: ArrayLike | Mapping[int, ArrayLike] | None = None,
    *,
    expected_seeds: tuple[int, ...] = VALIDATION_SEEDS,
) -> float:
    """Pooled MSE of the seed-ensemble mean forecast (spec 1.6).

    ``predictions`` maps seed to an origin-aligned forecast vector; ``labels``
    and ``mask`` are the common scored-origin set, so no candidate can improve
    its score by dropping a difficult origin.  The default ``expected_seeds`` is
    the registered three-seed validation selector; a fidelity round that has not
    yet reached full fidelity passes its own nested subset and the *same*
    definition is applied to it (spec I.3.6.4), never a second metric.

    Raises ``ContractViolation`` for a missing or unexpected seed, differing
    shapes, differing masks, non-finite values at a scored origin, or a
    non-positive scored-origin count.
    """
    if not expected_seeds:
        raise ContractViolation("expected_seeds must not be empty")
    provided = tuple(sorted(predictions))
    if provided != expected_seeds:
        missing = [seed for seed in expected_seeds if seed not in predictions]
        extra = [seed for seed in provided if seed not in expected_seeds]
        raise ContractViolation(
            f"predictions must cover exactly seeds {expected_seeds}; "
            f"missing {missing}, unexpected {extra}"
        )

    label_array = _float_vector(labels, "labels")
    length = label_array.shape[0]
    scored = _scored_mask(mask, expected_seeds, length)
    if not bool(scored.any()):
        raise ContractViolation("at least one origin must be scored")

    stacked: list[NDArray[np.float64]] = []
    for seed in expected_seeds:
        forecast = _float_vector(predictions[seed], f"predictions[{seed}]")
        if forecast.shape != label_array.shape:
            raise ContractViolation(
                f"predictions[{seed}] has shape {forecast.shape}, labels have {label_array.shape}"
            )
        if not bool(np.isfinite(forecast[scored]).all()):
            raise ContractViolation(f"predictions[{seed}] must be finite at every scored origin")
        stacked.append(forecast)
    if not bool(np.isfinite(label_array[scored]).all()):
        raise ContractViolation("labels must be finite at every scored origin")

    ensemble = np.mean(np.vstack(stacked), axis=0)
    residuals = (label_array - ensemble)[scored]
    return float(np.mean(residuals * residuals))


class CandidateEvaluation(Protocol):
    """What ``select_min_mse`` needs to know about one evaluated configuration."""

    @property
    def candidate_id(self) -> str:
        """Immutable, preassigned candidate id; its ordering is part of the registry."""
        ...

    @property
    def loss(self) -> float:
        """Pooled ensemble MSE, or a sentinel for an incomplete configuration."""
        ...

    @property
    def complete(self) -> bool:
        """False when any seed or origin of the configuration is missing."""
        ...


@dataclass(frozen=True, slots=True)
class Evaluation:
    """A plain ``CandidateEvaluation`` for drivers and tests."""

    candidate_id: str
    loss: float
    complete: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ContractViolation("candidate_id must be a nonempty string")
        if self.candidate_id != self.candidate_id.strip():
            raise ContractViolation("candidate_id must not have surrounding whitespace")
        if not isinstance(self.complete, bool):
            raise ContractViolation("complete must be a bool")
        if self.complete and not math.isfinite(float(self.loss)):
            raise ContractViolation(f"a complete candidate needs a finite loss; got {self.loss}")


def select_min_mse(evaluations: Iterable[CandidateEvaluation]) -> str:
    """Lowest complete-pipeline MSE over the evaluated union (spec 1.6).

    Incomplete configurations are never eligible.  Exact numerical ties go to the
    lexicographically lowest ``candidate_id``; ids are preassigned and immutable
    (``C-Ai-profile-Gdd`` composites, ``I-profile`` initials), so lexicographic
    order is a fixed part of the registry rather than a property of this run.
    """
    seen: set[str] = set()
    winner: str | None = None
    best_loss = math.inf
    for item in evaluations:
        candidate_id = item.candidate_id
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ContractViolation("candidate_id must be a nonempty string")
        if candidate_id in seen:
            raise ContractViolation(f"duplicate candidate id {candidate_id!r} in the evaluated union")
        seen.add(candidate_id)
        if not item.complete:
            continue
        loss = float(item.loss)
        if not math.isfinite(loss):
            raise ContractViolation(f"complete candidate {candidate_id!r} has a non-finite loss")
        if loss < best_loss or (loss == best_loss and winner is not None and candidate_id < winner):
            winner = candidate_id
            best_loss = loss
    if winner is None:
        raise ContractViolation("no complete candidate is eligible for selection")
    return winner
