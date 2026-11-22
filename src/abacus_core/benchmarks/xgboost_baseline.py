"""Full-pool XGBoost CPI benchmark — Task 5.2.1 (PR-14.3, A-13, PR-14.1).

One configuration only, per the locked spec: the full 30-node lagged
candidate pool, evaluated on the same OOS folds, horizons and inference
protocol as every other arm (same ``FoldWindow`` geometry, same
``last_label_eligible_origin`` training bound, same ``Forecast`` contract).
No information-matched / Arm-1-filtered variant is built here — PR-14.3
rejects that design by name, and Arm 5 (no-graph ablation) already answers
the graph-specific question without a second confound across model
families. This is also one of the mandatory §14 benchmarks (PR-14.1), so the
ST-GNN vs XGBoost comparison is a non-nested one scored with DM + HLN
(PR-16.3), not implemented here.

CPU ONLY
    A-13: benchmarks are outside the project's GPU budget. ``fit`` refuses
    any parameter override that asks for a GPU tree method or device.

DETERMINISM
    A ``Forecast`` requires a seed (PR-19... via ``experiment_contracts``),
    so every fit takes one explicitly and passes it straight to XGBoost's
    own ``random_state``; nothing here reads an ambient global seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import xgboost as xgb

from ..experiment_contracts import ContractViolation, Forecast, last_label_eligible_origin
from ..timing import FoldWindow

__all__ = ("DEFAULT_XGBOOST_PARAMS", "FullPoolXGBoostBenchmark")


class _FittedRegressor(Protocol):
    """Just the two calls this module makes, so a dataclass field needs no
    annotation reaching into xgboost's own (partly untyped, sklearn-derived)
    class hierarchy.
    """

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...

#: CPU-only (A-13); "hist" is XGBoost's CPU tree method. ``max_depth`` and
#: ``n_estimators`` are ordinary-tuning defaults, not locked values: PR-14.3
#: fixes the feature set, not the hyperparameters.
DEFAULT_XGBOOST_PARAMS: dict[str, object] = {
    "tree_method": "hist",
    "device": "cpu",
    "max_depth": 6,
    "n_estimators": 500,
    "objective": "reg:squarederror",
}


#: Allow-listed, not block-listed: a block-list of GPU spellings ("gpu_hist",
#: "cuda", ...) lets any spelling it does not name through ("gpu:0", "GPU",
#: "sycl"); only these tree methods and the literal device "cpu" pass.
_CPU_TREE_METHODS = frozenset({"auto", "exact", "approx", "hist"})


def _require_cpu(params: dict[str, object]) -> None:
    tree_method = params.get("tree_method", "auto")
    device = params.get("device", "cpu")
    if tree_method not in _CPU_TREE_METHODS:
        raise ContractViolation(
            f"the V1 XGBoost benchmark is CPU only (A-13); tree_method {tree_method!r} "
            f"is not one of {sorted(_CPU_TREE_METHODS)}"
        )
    if type(device) is not str or device.strip().lower() != "cpu":
        raise ContractViolation(
            f"the V1 XGBoost benchmark is CPU only (A-13); device {device!r} is not 'cpu'"
        )


def _reject_seed_override(params: dict[str, object]) -> None:
    conflicting = {"random_state", "seed"} & params.keys()
    if conflicting:
        raise ContractViolation(
            f"pass the model's seed via the explicit `seed` argument, not "
            f"xgb_params={sorted(conflicting)}: a duplicate `random_state` raises a "
            f"TypeError from XGBRegressor, and a duplicate `seed` would silently "
            f"disagree with the seed Forecast records"
        )


@dataclass(frozen=True)
class FullPoolXGBoostBenchmark:
    """One fitted model for one ``(fold, horizon)``. ``model_id`` is ``"xgboost_full_pool"``."""

    fold: FoldWindow
    horizon: int
    model: _FittedRegressor
    feature_columns: tuple[str, ...]
    seed: int

    MODEL_ID = "xgboost_full_pool"
    ARM = "benchmark"

    @classmethod
    def fit(
        cls,
        fold: FoldWindow,
        horizon: int,
        features: pd.DataFrame,
        target: pd.Series[float],
        target_known_at: pd.Series[pd.Timestamp],
        *,
        seed: int = 0,
        xgb_params: dict[str, object] | None = None,
    ) -> "FullPoolXGBoostBenchmark":
        """Fit on the fold's training rows at or before its last label-eligible origin.

        ``features`` and ``target`` are aligned to ``fold.month_ends`` by
        position; both must carry exactly that many rows, the same
        convention ``abacus_core.model.dataset.WindowDataset`` uses for a
        panel. Training is restricted to positions whose forward label
        would not read past the fold's training window — the identical
        bound Task 3.1.2's Granger screen reads via the same function, so
        the two arms never disagree about which origins are admissible.
        A training row whose target is missing or non-finite is dropped,
        never invented; the fit fails only if every training row is.

        ``target_known_at`` (aligned the same way) is each label's
        publication date; a training row whose label was not published by
        ``fold.test_start`` is dropped, as ``bridge_baseline`` does, so a
        late-revised or late-released label never trains a model scored on
        that fold. A missing publication date counts as not yet published.
        """
        n_rows = len(fold.month_ends)
        if len(features) != n_rows or len(target) != n_rows or len(target_known_at) != n_rows:
            raise ContractViolation(
                "features, target and target_known_at must have one row per "
                "fold.month_ends position"
            )
        params = dict(DEFAULT_XGBOOST_PARAMS)
        if xgb_params:
            params.update(xgb_params)
        _require_cpu(params)
        _reject_seed_override(params)

        bound = last_label_eligible_origin(fold, horizon)
        train_positions = np.asarray(
            [position for position in fold.train_positions if fold.month_ends[position] <= bound],
            dtype=np.intp,
        )
        if not train_positions.size:
            raise ContractViolation(
                f"fold {fold.fold_id} h={horizon}: no label-eligible training rows"
            )

        x_train = features.iloc[train_positions]
        y_train = target.iloc[train_positions]
        published = (
            pd.to_datetime(target_known_at.iloc[train_positions]) <= fold.test_start
        ).to_numpy()
        finite = (
            y_train.notna().to_numpy() & np.isfinite(y_train.to_numpy(dtype=float)) & published
        )
        if not bool(finite.any()):
            raise ContractViolation(
                f"fold {fold.fold_id} h={horizon}: every training target is missing, non-finite or published after test_start"
            )
        x_train = x_train.loc[finite]
        y_train = y_train.loc[finite]

        model = xgb.XGBRegressor(random_state=seed, **params)
        model.fit(x_train.to_numpy(dtype=float), y_train.to_numpy(dtype=float))
        return cls(
            fold=fold,
            horizon=horizon,
            model=model,
            feature_columns=tuple(features.columns),
            seed=seed,
        )

    def predict(self, features: pd.DataFrame) -> list[Forecast]:
        """One ``Forecast`` per the fold's test origins, against the frozen target definition.

        ``features`` must carry the same columns, in the same order, this
        model was fit on; a silent column reorder would feed a different
        regressor its training columns under the wrong name.
        """
        if tuple(features.columns) != self.feature_columns:
            raise ContractViolation(
                "features columns do not match the columns this model was fit on"
            )
        if len(features) != len(self.fold.month_ends):
            raise ContractViolation("features must have one row per fold.month_ends position")

        test_rows = features.iloc[np.asarray(self.fold.test_positions, dtype=np.intp)].to_numpy(dtype=float)
        predictions = self.model.predict(test_rows)
        return [
            Forecast(
                fold=self.fold,
                origin=origin,
                horizon=self.horizon,
                target_date=origin + pd.offsets.MonthEnd(self.horizon),
                model_id=self.MODEL_ID,
                arm=self.ARM,
                seed=self.seed,
                value=float(value),
                target_object=Forecast.FROZEN_TARGET_OBJECT,
            )
            for origin, value in zip(self.fold.test_origins, predictions)
        ]
