"""Out-of-sample fits authorised by a freeze (PR-3.12, spec 2.2).

``load_authority`` reads a freeze and the expected context it is verified
against; ``frozen_specs`` builds the out-of-sample specs from the freeze's
selected configurations.  ``run_frozen_matrix`` is the only door from a freeze to ``walkforward.run_matrix``:
it passes the record through ``require_frozen``, then refuses any spec whose
tuned settings differ from the selected configuration of its ``(horizon,
supervision)`` cell, or whose seed is not an OOS seed.  Arms 2-5 inherit the
Arm-1 cell, so the arm is not part of the lookup.  Nothing is fitted until
every spec has passed.  It lives in ``tuning`` so ``model`` never imports
``tuning``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, TypedDict

from ..model.run_specs import RunSpec, enumerate_runs
from ..model.walkforward import FitResult, FoldInputs, RunKey, run_matrix
from .cli import expected_context
from .freeze import (
    OOS_ARMS, ExpectedContext, FreezeRecord, FreezeViolation, SelectedConfig, load_frozen, require_frozen,
)
from .v2_registry import V2NeuralProfile

__all__ = ("frozen_specs", "load_authority", "run_frozen_matrix")

#: Spec 2.2: the arms an OOS spec may name.  Arm 1 is the frozen baseline; the
#: post-freeze variants are ``OOS_ARMS``, and no other arm id is an OOS arm.
_ALLOWED_ARMS: Final[tuple[str, ...]] = ("arm1",) + tuple(arm for arm, _ in OOS_ARMS)


def load_authority(freeze_path: str | Path, expect_path: str | Path) -> tuple[FreezeRecord, ExpectedContext]:
    """The freeze at ``freeze_path`` and the context in ``expect_path`` (parsed as ``check-freeze --expect`` does),
    returned only once ``require_frozen`` accepts them, so a caller fails before it builds any inputs."""
    record, expected = load_frozen(freeze_path), expected_context(str(expect_path))
    require_frozen(record, expected)
    return record, expected


def _cells(record: FreezeRecord) -> dict[tuple[int, str], SelectedConfig]:
    return {(item.cell.horizon, item.cell.supervision): item.selected for item in record.cells}


def _cell(cells: Mapping[tuple[int, str], SelectedConfig], horizon: int, case: str) -> SelectedConfig:
    config = cells.get((horizon, case))
    if config is None:
        raise FreezeViolation(f"the freeze records no cell for h = {horizon}, {case}")
    return config


class _Settings(TypedDict, total=False):
    lr: float
    hidden: int
    dropout: float
    epochs: int
    lam: float
    short_lag_count: int
    volatility_window: int
    df_floor: int
    network: str
    lags: int
    weight_decay: float
    rgat_layers: int
    screen: str


def _record_screen(record: FreezeRecord) -> str:
    if record.variant is None:
        return "original"
    return record.variant.screen


def _frozen_settings(config: SelectedConfig, *, screen: str = "original") -> _Settings:
    payload: _Settings = {
        "lr": config.neural.learning_rate, "hidden": config.neural.width,
        "dropout": config.neural.shared_dropout, "epochs": config.neural.epochs,
        "lam": config.lambda_weight,
        "short_lag_count": config.head.short_lag_count,
        "volatility_window": config.head.volatility_window,
        "df_floor": config.df_floor,
    }
    neural = config.neural
    if isinstance(neural, V2NeuralProfile):
        payload["network"] = "v2"
        payload["lags"] = neural.lags
        payload["weight_decay"] = neural.weight_decay
        payload["rgat_layers"] = neural.rgat_layers
    if screen != "original":
        payload["screen"] = screen
    return payload


def frozen_specs(
    record: FreezeRecord,
    fold_ids: Mapping[int, Sequence[int]],
    *,
    cases: Sequence[str],
    arms: Sequence[str] = ("arm1",),
) -> tuple[RunSpec, ...]:
    """One spec per requested arm at every OOS seed for each ``(horizon, folds)`` and case.

    Every arm inherits the matching Arm-1 cell's frozen settings — only
    ``RunSpec.arm`` differs (spec 2.2, DU-007), so ``arm1`` is the default and
    the only behaviour a caller gets without asking otherwise.  ``arms`` must
    name Arm 1 or an id from :data:`~abacus_core.tuning.freeze.OOS_ARMS`.
    """
    unknown = [arm for arm in arms if arm not in _ALLOWED_ARMS]
    if unknown:
        raise FreezeViolation(f"unknown OOS arm(s) {unknown}; the allowed arms are {list(_ALLOWED_ARMS)}")
    cells = _cells(record)
    screen = _record_screen(record)
    return tuple(sorted(
        spec for horizon, folds in fold_ids.items() for case in cases
        for spec in enumerate_runs(horizons=(horizon,), fold_ids=folds, seeds=record.policy.oos_seeds, cases=(case,),
                                   arms=arms, **_frozen_settings(_cell(cells, horizon, case), screen=screen))
    ))


def run_frozen_matrix(
    specs: Sequence[RunSpec],
    inputs_for: Callable[[RunKey], FoldInputs],
    record: FreezeRecord,
    expected: ExpectedContext,
    *,
    on_result: Callable[[FitResult], None] | None = None,
    workers: int = 1,
    device: str = "cuda",
) -> tuple[FitResult, ...]:
    """``run_matrix(specs, ...)`` once ``record`` verifies against ``expected`` and every spec is frozen.

    ``device`` defaults to ``cuda`` because DU-008 and Amendment 4 make the out-of-sample run
    CUDA-only: a default of ``cpu`` let a registered run quietly produce CPU numbers that the
    freeze could not distinguish from the registered path's. Any other device is refused
    (DU-008(b)); there is no development override.
    """
    require_frozen(record, expected)
    if device != "cuda":
        # DU-008(b): a non-test-only freeze needs a CUDA selection, so no legitimate caller
        # runs the test period elsewhere. Deliberately no escape hatch.
        raise FreezeViolation(f"the out-of-sample run is CUDA-only (DU-008), not {device!r}")
    cells = _cells(record)
    for spec in specs:
        config = _cell(cells, spec.horizon, spec.case)
        if spec.seed not in record.policy.oos_seeds:
            raise FreezeViolation(f"seed {spec.seed} is not one of the frozen OOS seeds {list(record.policy.oos_seeds)}")
        frozen: Mapping[str, object] = _frozen_settings(config, screen=_record_screen(record))
        hyper = spec.hyperparameters
        differs = {
            key: (hyper.get(key), frozen.get(key))
            for key in set(hyper) | set(frozen)
            if hyper.get(key) != frozen.get(key)
        }
        if differs:
            raise FreezeViolation(f"{spec} differs from the frozen h = {spec.horizon}, {spec.case} cell: {differs}")
    return run_matrix(specs, inputs_for, on_result=on_result, workers=workers, device=device,
                      freeze_digest=record.freeze_digest)
