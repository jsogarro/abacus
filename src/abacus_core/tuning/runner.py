"""Task 6a.1.1: the staged runner — the real fold fitter and head screen.

``search.py`` defines ``FoldRunner``, ``HeadScreenRunner`` and ``StagedRunner`` as
Protocols and never implements them: the engine fits nothing itself, so a runner
is injected.  This module is the injected runner for the real path.  It is thin
on purpose — every numeric decision already lives in
:mod:`abacus_core.model.fold_fit`, and every data decision in the provider — and
it adds exactly three things:

* it decodes the staged candidate id into the approved head profile, neural
  profile, lambda and df floor the registry names;
* it turns one fold's :class:`~abacus_core.model.fold_fit.FitResult` into the
  origin-aligned :class:`~abacus_core.tuning.search.ResultRecord` the engine
  pools, taking the CPI column and the fold's own scoring labels;
* it turns each fold's :func:`~abacus_core.model.fold_fit.screen_head` into the
  per-horizon :class:`~abacus_core.tuning.search.HeadScreenRecord`.

WHAT IT REFUSES, AND WHY
    A screening id passed to ``run`` is refused: the head screen is not a
    pipeline configuration and must never enter the selection pool.  The
    candidate's df floor is passed to the provider, which serves the floor it was
    asked for or raises ``ReadinessError``; the runner does not substitute one, and
    it re-checks the served graph's own floor so a provider that ignored the
    argument cannot fit one floor while recording another.  A provider failure
    propagates: an unexpected schema, alignment or leakage failure must stop the
    run, never become a score (spec 2.5).

WHAT DOES NOT PROPAGATE
    ``fit_fixed_epochs`` raises ``FloatingPointError`` when a training loss or a
    gradient stops being finite.  That is a candidate-specific numerical failure,
    and DU-007 says it removes that candidate only: ``run`` returns a
    ``ResultRecord`` with ``complete=False`` and no rows, which the engine scores
    ``inf`` and never selects.  Everything else — ``ReadinessError``,
    ``ContractViolation``, any provider or contract failure — still propagates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, overload

import numpy as np
from numpy.typing import NDArray

from ..experiment_contracts import ContractViolation
from ..model.fold_fit import (
    V2_EPOCH_CHECKPOINTS,
    HeadSpec,
    NeuralSpec,
    fit_one_fold,
    screen_head,
)
from ..model.training import TrainingDivergence
from ..timing import FoldWindow
from .protocol import Cell
from .providers import DataProvider
from .registry import HEAD_PROFILES, NEURAL_PROFILES
from .search import (
    HeadScreenRecord,
    ResultRecord,
    decode_candidate_id,
)

__all__: tuple[str, ...] = ("ProviderStagedRunner",)


def _incomplete_record(cell: Cell, config_id: str, seed: int, fold_id: int) -> ResultRecord:
    empty = np.empty(0, dtype=np.float64)
    return ResultRecord(
        cell=cell,
        config_id=config_id,
        seed=seed,
        folds=(fold_id,),
        predictions=empty,
        labels=empty.copy(),
        mask=np.empty(0, dtype=np.bool_),
        complete=False,
    )


def _complete_record(cell: Cell, config_id: str, seed: int, fold_id: int, result: object) -> ResultRecord:
    labels = np.asarray(result.test_labels, dtype=np.float64).copy()  # type: ignore[attr-defined]
    predictions = np.asarray(result.test_predictions[:, 0], dtype=np.float64).copy()  # type: ignore[attr-defined]
    return ResultRecord(
        cell=cell,
        config_id=config_id,
        seed=seed,
        folds=(fold_id,),
        predictions=predictions,
        labels=labels,
        mask=np.isfinite(labels),
        complete=True,
    )

#: The six A.7.1 head rows, by registry id.
_HEAD_SPECS: Final[dict[str, HeadSpec]] = {
    row.candidate_id: HeadSpec(row.short_lag_count, row.volatility_window)
    for row in HEAD_PROFILES
}
#: The A.11.1 initial neural rows, by registry id.  An ``F`` row is an ``N`` row
#: at another lambda, so its widths, rates and epochs come from the base row.
_NEURAL_SPECS: Final[dict[str, NeuralSpec]] = {
    row.candidate_id: NeuralSpec(
        row.learning_rate, row.width, row.shared_dropout, row.epochs
    )
    for row in NEURAL_PROFILES
}


@dataclass(frozen=True, slots=True)
class ProviderStagedRunner:
    """The staged runner over a data provider: the real fold fitter plus the screen.

    ``fold_windows`` is the provider's validation geometry, so the engine derives
    PR-3.14's scoring membership from the same folds the fits use.  ``run`` fits
    one candidate/seed/fold through ``fit_one_fold``; ``run_head_screen`` screens
    one head profile across every fold at a horizon through ``screen_head``.
    """

    provider: DataProvider
    device: str = "cpu"

    def fold_windows(self, horizon: int) -> tuple[FoldWindow, ...]:
        """The validation fold geometry at ``horizon``, in the provider's order."""
        return tuple(
            self.provider.fold(horizon, fold_id) for fold_id in self.provider.fold_ids(horizon)
        )

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        """Fit one candidate/seed/fold and return its origin-aligned CPI forecasts."""
        if len(folds) != 1:
            raise ContractViolation(
                f"the provider runner fits one fold per call; got {len(folds)}"
            )
        settings = decode_candidate_id(config_id, cell.supervision)
        if not settings.is_pipeline_configuration:
            raise ContractViolation(
                f"{config_id!r} names a screening measurement, not a pipeline configuration"
            )
        neural_id = settings.base_neural_id
        lam = settings.lambda_weight
        floor = settings.df_floor
        if neural_id is None or lam is None or floor is None:
            raise ContractViolation(
                f"{config_id!r} does not name a complete head, neural profile and df floor"
            )
        fold_id = folds[0]
        inputs = self.provider.fold_inputs(cell.horizon, fold_id, floor)
        if inputs.graph.df_floor != floor:
            # The provider is contracted to serve the floor it was asked for, and the
            # floor is a tuned axis: a provider that ignored it would fit the registered
            # search on one floor while recording another.
            raise ContractViolation(
                f"{config_id!r} asks for df floor {floor}, but the provider served a graph "
                f"recorded at floor {inputs.graph.df_floor}"
            )
        try:
            result = fit_one_fold(
                inputs,
                head=_HEAD_SPECS[settings.head_id],
                neural=_NEURAL_SPECS[neural_id],
                lam=lam,
                seed=seed,
                device=self.device,
            )
        except FloatingPointError:
            # DU-007: a candidate-specific numerical failure removes that candidate
            # only, never the origin.  The engine scores an incomplete record `inf`
            # and never selects it, so this is the whole of the policy; an empty,
            # same-shape record is what ResultRecord's own validation requires.
            return _incomplete_record(cell, config_id, seed, fold_id)
        return _complete_record(cell, config_id, seed, fold_id, result)

    @overload
    def run_spec(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        with_losses: Literal[False] = False,
    ) -> ResultRecord: ...

    @overload
    def run_spec(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        with_losses: Literal[True],
    ) -> tuple[ResultRecord, NDArray[np.float64]]: ...

    def run_spec(  # noqa: PLR0913  # keyword-only fit specification parameters
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        with_losses: bool = False,
    ) -> ResultRecord | tuple[ResultRecord, NDArray[np.float64]]:
        """Fit one already-decoded ``NeuralSpec``. Used by the v2 Pass 2 path."""
        if len(folds) != 1:
            raise ContractViolation(
                f"the provider runner fits one fold per call; got {len(folds)}"
            )
        fold_id = folds[0]
        inputs = self.provider.fold_inputs(cell.horizon, fold_id, floor)
        if inputs.graph.df_floor != floor:
            raise ContractViolation(
                f"{config_id!r} asks for df floor {floor}, but the provider served a graph "
                f"recorded at floor {inputs.graph.df_floor}"
            )
        try:
            result = fit_one_fold(
                inputs, head=head, neural=neural, lam=lam, seed=seed, device=self.device,
            )
        except FloatingPointError as error:
            record = _incomplete_record(cell, config_id, seed, fold_id)
            if with_losses:
                partial = error.losses if isinstance(error, TrainingDivergence) else ()
                return record, np.asarray(partial, dtype=np.float64)
            return record
        record = _complete_record(cell, config_id, seed, fold_id, result)
        if with_losses:
            return record, np.asarray(result.losses, dtype=np.float64)
        return record

    @overload
    def run_checkpoints(
        self,
        cell: Cell,
        base_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
        with_losses: Literal[False] = False,
    ) -> tuple[ResultRecord, ...]: ...

    @overload
    def run_checkpoints(
        self,
        cell: Cell,
        base_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
        with_losses: Literal[True],
    ) -> tuple[tuple[ResultRecord, ...], NDArray[np.float64]]: ...

    def run_checkpoints(
        self,
        cell: Cell,
        base_id: str,
        seed: int,
        folds: tuple[int, ...],
        *,
        head: HeadSpec,
        neural: NeuralSpec,
        lam: float,
        floor: int,
        checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
        with_losses: bool = False,
    ) -> tuple[ResultRecord, ...] | tuple[tuple[ResultRecord, ...], NDArray[np.float64]]:
        """One 200-epoch fit, one ``ResultRecord`` per checkpoint (DU-020).

        A checkpoint the fit reached is complete. A checkpoint after a
        ``TrainingDivergence`` is empty and incomplete, the way ``run`` marks a
        diverged v1 candidate. ``run`` is unchanged.
        """
        if len(folds) != 1:
            raise ContractViolation(
                f"the provider runner fits one fold per call; got {len(folds)}"
            )
        fold_id = folds[0]
        inputs = self.provider.fold_inputs(cell.horizon, fold_id, floor)
        if inputs.graph.df_floor != floor:
            raise ContractViolation(
                f"{base_id!r} asks for df floor {floor}, but the provider served a graph "
                f"recorded at floor {inputs.graph.df_floor}"
            )
        result = fit_one_fold(
            inputs,
            head=head,
            neural=neural,
            lam=lam,
            seed=seed,
            device=self.device,
            checkpoints=checkpoints,
        )
        records: list[ResultRecord] = []
        for k in checkpoints:
            config_id = f"{base_id}-E{k:03d}"
            stored = result.checkpoint_predictions.get(k)
            if stored is None:
                records.append(_incomplete_record(cell, config_id, seed, fold_id))
                continue
            records.append(
                ResultRecord(
                    cell=cell,
                    config_id=config_id,
                    seed=seed,
                    folds=(fold_id,),
                    predictions=np.asarray(stored[:, 0], dtype=np.float64).copy(),
                    labels=np.asarray(result.test_labels, dtype=np.float64).copy(),
                    mask=np.isfinite(result.test_labels),
                    complete=True,
                )
            )
        out = tuple(records)
        if with_losses:
            return out, np.asarray(result.losses, dtype=np.float64)
        return out

    def run_head_screen(self, horizon: int, head_id: str) -> HeadScreenRecord:
        """Screen one A.7.1 head profile across every fold at ``horizon``."""
        if head_id not in _HEAD_SPECS:
            raise ContractViolation(f"{head_id!r} is not an approved head profile")
        head = _HEAD_SPECS[head_id]
        fold_ids = self.provider.fold_ids(horizon)
        predictions: list[NDArray[np.float64]] = []
        labels: list[NDArray[np.float64]] = []
        masks: list[NDArray[np.bool_]] = []
        for fold_id in fold_ids:
            screen = screen_head(self.provider.fold_inputs(horizon, fold_id), head)
            predictions.append(np.asarray(screen.predictions, dtype=np.float64))
            labels.append(np.asarray(screen.labels, dtype=np.float64))
            masks.append(np.asarray(screen.mask, dtype=np.bool_))
        return HeadScreenRecord(
            horizon=horizon,
            head_id=head_id,
            fold_ids=tuple(fold_ids),
            predictions=tuple(predictions),
            labels=tuple(labels),
            masks=tuple(masks),
        )
