"""Task 6a.1.1 (build plan 4.2): one fold's fit, over the existing model primitives.

What this module is
-------------------
A single reusable fit/predict for one ``(fold, horizon, candidate, seed)``: the
joint OLS start, the two linear heads, the causal encoder, the two R-GAT layers,
the MLP decoder and the masked loss, wired exactly as the model modules already
define them.  It adds no architecture, no loss and no optimiser of its own — it
composes :mod:`abacus_core.model.decomposition`, ``.ar_skip``, ``.tcn``,
``.rgat``, ``.decoder``, ``.loss`` and ``.training``.

The whole-model membership
--------------------------
D-061 and #207 D-071 put the target scale, both heads and the trained rows on
one membership: ``JointDesign.positions``.  ``fit_fold_heads`` fits the scale
first and then both heads on those rows, and refuses a design row the fit mask
would drop.  The neural fit then trains on the same rows, so the OLS start and
the gradient path cannot disagree about which origins the fold owns.

That membership is D-052's mask, not the label table's presence alone: a row is
trained on a target only when the label exists **and** the target's node is
present at the origin, ``fit_mask & node_present``.  A node absent from every
panel would otherwise contribute all of its labels and shift the fitted target
mean.  The intersected mask drives the target scale, both heads and the loss, so
there is one mask in the fit and not three.

Zero-decoder identity
---------------------
``MLPDecoder`` starts with its output layer at zero, so at step 0 ``g = 0`` and
``STGNN`` returns ``target_mean + linear_terms`` for CPI — exactly the joint OLS
prediction the heads were initialised with.  ``FitResult.train_step_zero_predictions``
and ``FitResult.test_step_zero_predictions`` record that state on both row sets
before the first optimiser step, and the test suite compares each with an
independently computed least-squares fit.  The identity is the reason the neural
model nests the linear benchmark rather than replacing it.

Held-out rows, and why only they are scorable
---------------------------------------------
The registered objective is pooled CPI MSE on the fold's validation origins —
the test origins — so a fit that reported only training-row output would select
in sample.  After fitting, ``fit_one_fold`` builds the fold's held-out rows with
:func:`~abacus_core.model.decomposition.build_joint_test_rows`, using the same
AR columns the heads were fitted with, and runs the fitted encoder, R-GAT, skip
path, decoder and linear heads over them.  Those arrays are
``FitResult.test_predictions`` (and ``test_step_zero_predictions``), aligned to
``FitResult.test_positions``.

``train_predictions`` and ``train_step_zero_predictions`` describe the rows the
fit trained on.  Neither may enter ``pooled_ensemble_mse``: they are diagnostics
of the fit, not a forecast.

What is deliberately absent
---------------------------
No early stopping, no validation data, no scheduler, no gradient clipping and no
fold-specific budget: ``fit_fixed_epochs`` runs exactly ``epochs`` full-batch
updates and returns their losses.  Nothing is scored here either — the caller
scores — and no fitted network, head or module is returned, so one candidate can
never be warm-started from another (spec 2.5).  Only arrays and provenance leave
this module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor

from ..seeding import seed_everything
from ..timing import FoldWindow
from .ar_skip import AR_HORIZONS, ArDesign, ArHead, build_ar_design
from . import device as device_path
from .decomposition import (
    COMPONENT_NODES,
    DecompHead,
    JointDesign,
    build_joint_design,
    build_joint_test_rows,
    fit_fold_heads,
    linear_terms,
)
from .decoder import ModelOutput, build_stgnn
from .loss import TargetScale, label_mask, supervised_loss
from .rgat import RGAT_LAYERS
from .tcn import KERNEL_SIZE, dilations_for_horizon, receptive_field
from .tensors import OBSERVED, PanelTensor
from .training import WEIGHT_DECAY, TrainingDivergence, fit_fixed_epochs, make_optimizer

__all__ = (
    "APPROVED_DROPOUTS",
    "APPROVED_DF_FLOORS",
    "APPROVED_EPOCHS",
    "APPROVED_HEADS",
    "APPROVED_LAMBDAS",
    "APPROVED_LEARNING_RATES",
    "APPROVED_WIDTHS",
    "V2_APPROVED_DROPOUTS",
    "V2_APPROVED_EPOCHS",
    "V2_APPROVED_LAGS",
    "V2_APPROVED_LEARNING_RATES",
    "V2_APPROVED_RGAT_LAYERS",
    "V2_APPROVED_WEIGHT_DECAYS",
    "V2_APPROVED_WIDTHS",
    "V2_EPOCH_CHECKPOINTS",
    "V2_MAX_EPOCHS",
    "FoldFitError",
    "FoldGraph",
    "FoldInputs",
    "HeadSpec",
    "NeuralSpec",
    "FitResult",
    "HeadScreen",
    "lookback_windows",
    "linear_prediction",
    "screen_head",
    "fit_one_fold",
)

#: Spec A.7.1: the six approved head rows, ``(short lag count, SD window)``.
APPROVED_HEADS: Final[frozenset[tuple[int, int]]] = frozenset(
    {(1, 6), (1, 12), (3, 6), (3, 12), (6, 6), (6, 12)}
)
#: Spec A.11.1: the approved widths, shared dropouts, learning rates and epochs.
APPROVED_WIDTHS: Final[frozenset[int]] = frozenset({16, 32})
APPROVED_DROPOUTS: Final[frozenset[float]] = frozenset({0.0, 0.1, 0.3})
APPROVED_LEARNING_RATES: Final[frozenset[float]] = frozenset(
    {0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01}
)
APPROVED_EPOCHS: Final[frozenset[int]] = frozenset({20, 40})
#: Spec A.10: CPI-only 0 and the forecast-all ladder 0.1 / 0.2 / 0.5.
APPROVED_LAMBDAS: Final[frozenset[float]] = frozenset({0.0, 0.1, 0.2, 0.5})
#: Spec A.3: the only graph tuning axis, the residual-df floor.
APPROVED_DF_FLOORS: Final[frozenset[int]] = frozenset({15, 20, 30})
#: DU-020 v2 grid. Not added to the v1 sets above.
V2_MAX_EPOCHS: Final = 200
V2_EPOCH_CHECKPOINTS: Final[tuple[int, ...]] = (20, 40, 60, 80, 120, 140, 160, 180, 200)
V2_APPROVED_EPOCHS: Final[frozenset[int]] = frozenset(V2_EPOCH_CHECKPOINTS)
V2_APPROVED_WIDTHS: Final[frozenset[int]] = frozenset({6, 8, 16})
V2_APPROVED_DROPOUTS: Final[frozenset[float]] = frozenset({0.0, 0.1})
V2_APPROVED_LEARNING_RATES: Final[frozenset[float]] = frozenset({0.001, 0.003, 0.01, 0.03})
V2_APPROVED_WEIGHT_DECAYS: Final[frozenset[float]] = frozenset({0.1, 1.0, 3.0})
V2_APPROVED_LAGS: Final[frozenset[int]] = frozenset({3, 6, 12})
V2_APPROVED_RGAT_LAYERS: Final[frozenset[int]] = frozenset({1, 2})
#: A ``GraphRecord``'s canonical digest, as ``tuning.graph`` computes it.
_RECORD_DIGEST: Final = re.compile(r"[0-9a-f]{64}")


class FoldFitError(ValueError):
    """Raised when a fold fit is asked for an unapproved or unusable configuration."""


@dataclass(frozen=True, slots=True)
class HeadSpec:
    """One A.7.1 head row: the AR short-lag count and the SD window."""

    short_lag_count: int
    volatility_window: int

    def __post_init__(self) -> None:
        pair = (self.short_lag_count, self.volatility_window)
        if any(type(value) is not int for value in pair) or pair not in APPROVED_HEADS:
            raise FoldFitError(
                f"head {pair} is not one of the approved rows {sorted(APPROVED_HEADS)}"
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "short_lag_count": self.short_lag_count,
            "volatility_window": self.volatility_window,
        }


@dataclass(frozen=True, slots=True)
class NeuralSpec:
    """One A.11.1 neural row: a complete configuration, not a knob."""

    learning_rate: float
    width: int
    shared_dropout: float
    epochs: int
    network: str = "v1"
    lags: int | None = None
    weight_decay: float = WEIGHT_DECAY
    rgat_layers: int = RGAT_LAYERS

    def __post_init__(self) -> None:
        if self.network == "v1":
            if type(self.learning_rate) is not float or self.learning_rate not in APPROVED_LEARNING_RATES:
                raise FoldFitError(
                    f"learning rate {self.learning_rate!r} is not one of the approved values"
                )
            if type(self.width) is not int or self.width not in APPROVED_WIDTHS:
                raise FoldFitError(f"width {self.width!r} is not one of {sorted(APPROVED_WIDTHS)}")
            if type(self.shared_dropout) is not float or self.shared_dropout not in APPROVED_DROPOUTS:
                raise FoldFitError(
                    f"shared dropout {self.shared_dropout!r} is not one of the approved values"
                )
            if type(self.epochs) is not int or self.epochs not in APPROVED_EPOCHS:
                raise FoldFitError(f"epochs {self.epochs!r} is not one of {sorted(APPROVED_EPOCHS)}")
            if self.lags is not None:
                raise FoldFitError("v1 lags must be None")
            if type(self.weight_decay) is not float or self.weight_decay != WEIGHT_DECAY:
                raise FoldFitError("v1 weight_decay must be 0.1")
            if type(self.rgat_layers) is not int or self.rgat_layers != RGAT_LAYERS:
                raise FoldFitError("v1 rgat_layers must be 2")
            return
        if self.network != "v2":
            raise FoldFitError("network must be 'v1' or 'v2'")
        if type(self.learning_rate) is not float or self.learning_rate not in V2_APPROVED_LEARNING_RATES:
            raise FoldFitError(
                f"v2 learning rate {self.learning_rate!r} is not one of the approved values"
            )
        if type(self.width) is not int or self.width not in V2_APPROVED_WIDTHS:
            raise FoldFitError(f"v2 width {self.width!r} is not one of {sorted(V2_APPROVED_WIDTHS)}")
        if type(self.shared_dropout) is not float or self.shared_dropout not in V2_APPROVED_DROPOUTS:
            raise FoldFitError(
                f"v2 shared dropout {self.shared_dropout!r} is not one of the approved values"
            )
        if type(self.epochs) is not int or self.epochs not in V2_APPROVED_EPOCHS:
            raise FoldFitError(f"v2 epochs {self.epochs!r} is not one of {sorted(V2_APPROVED_EPOCHS)}")
        if type(self.lags) is not int or self.lags not in V2_APPROVED_LAGS:
            raise FoldFitError(f"v2 lags {self.lags!r} is not one of {sorted(V2_APPROVED_LAGS)}")
        if type(self.weight_decay) is not float or self.weight_decay not in V2_APPROVED_WEIGHT_DECAYS:
            raise FoldFitError(
                f"v2 weight_decay {self.weight_decay!r} is not one of the approved values"
            )
        if type(self.rgat_layers) is not int or self.rgat_layers not in V2_APPROVED_RGAT_LAYERS:
            raise FoldFitError(
                f"v2 rgat_layers {self.rgat_layers!r} is not one of {sorted(V2_APPROVED_RGAT_LAYERS)}"
            )

    def to_dict(self) -> dict[str, float | int | str | None]:
        payload: dict[str, float | int | str | None] = {
            "learning_rate": self.learning_rate,
            "width": self.width,
            "shared_dropout": self.shared_dropout,
            "epochs": self.epochs,
        }
        if self.network != "v1":
            payload["network"] = self.network
            payload["lags"] = self.lags
            payload["weight_decay"] = self.weight_decay
            payload["rgat_layers"] = self.rgat_layers
        return payload


@dataclass(frozen=True, slots=True)
class FoldGraph:
    """The fold's fixed graph, with the residual-df floor that produced it.

    ``df_floor`` is a *label*: on its own it cannot tell a floor-15 graph from the
    floor-15 graph of a different fold or family, so a graph stored under the wrong
    key would pass every check that reads the label alone.  ``record_digest`` is the
    ``GraphRecord`` the graph was built from, which pins the fold, the horizon, the
    floor and the edges together.  It is optional so a hand-built graph (a test
    fixture, or a caller that has no record) can still exist — but a graph that
    carries one can be checked against its record, and
    ``tuning.bundle.write_bundle`` refuses a graph whose digest is not its record's.
    """

    edge_index: Tensor       # [2, E] integer
    edge_type: Tensor        # [E] integer
    df_floor: int
    record_digest: str = ""

    def __post_init__(self) -> None:
        if self.edge_index.dim() != 2 or self.edge_index.shape[0] != 2:
            raise FoldFitError("edge_index must have shape [2, E]")
        if self.edge_type.shape != (self.edge_index.shape[1],):
            raise FoldFitError("edge_type must have one entry per edge")
        if self.edge_index.dtype not in (torch.int32, torch.int64):
            raise FoldFitError("edge_index must be an integer tensor")
        if self.edge_type.dtype not in (torch.int32, torch.int64):
            raise FoldFitError("edge_type must be an integer tensor")
        if type(self.df_floor) is not int or self.df_floor not in APPROVED_DF_FLOORS:
            raise FoldFitError(f"df floor {self.df_floor!r} is not one of {sorted(APPROVED_DF_FLOORS)}")
        if self.record_digest and not _RECORD_DIGEST.fullmatch(self.record_digest):
            raise FoldFitError(
                f"record digest {self.record_digest!r} is not a lowercase SHA-256 hex string"
            )


@dataclass(frozen=True, slots=True)
class FoldInputs:
    """Everything one fold's fit reads, assembled by a provider.

    ``panels`` holds the as-of panel for each origin the fold touches (D-044):
    every origin carries the panel built from the history known at that origin,
    so a later vintage cannot enter a raw feature.  The fold's **test** origins
    need one too, because the held-out rows
    :func:`~abacus_core.model.decomposition.build_joint_test_rows` builds read
    the same as-of panels; a bundle that supplies training panels only cannot
    produce a scorable forecast.  ``cpi_histories`` and ``component_histories``
    likewise carry an entry per position, training and test alike.

    ``labels`` and ``label_known_at`` are the CPI design labels and their
    publication dates on the fold's month grid; ``targets`` and ``fit_mask`` are
    the whole label table, CPI first.

    ``scoring_labels`` is a **separate** column: the realised CPI target at each
    origin, bounded by the label bound and *not* by the fold's publication
    cutoff.  The training table is publication-masked as of the fold's first
    forecast origin, so every held-out endpoint is NaN in it; scoring against
    that column would leave the registered objective with nothing to score.  The
    training columns stay masked, and the held-out rows read ``scoring_labels``.

    ``node_present`` is D-052's presence flag on the fold's month grid, one
    column per panel node: whether that node is observed at or before the origin
    step of the lookback window the encoder reads (``node_present_by_step``),
    which is ``observed.any()`` across that window.  The loss mask is
    ``fit_mask & node_present`` at the target nodes, so a node the model cannot
    see contributes no training label even when its level exists in the label
    table.
    """

    fold: FoldWindow
    horizon: int
    lag_months: int
    panels: Mapping[int, PanelTensor]
    cpi_histories: Mapping[int, pd.Series[float]]
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]]
    labels: tuple[float, ...]
    scoring_labels: tuple[float, ...]
    label_known_at: tuple[pd.Timestamp, ...]
    targets: Tensor
    fit_mask: Tensor
    node_present: Tensor
    target_nodes: tuple[int, ...]
    graph: FoldGraph

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon not in AR_HORIZONS:
            raise FoldFitError(f"horizon {self.horizon!r} is not one of {AR_HORIZONS}")
        if type(self.lag_months) is not int or self.lag_months < 0:
            raise FoldFitError("lag_months must be a nonnegative integer")
        months = len(self.fold.month_ends)
        if len(self.labels) != months or len(self.label_known_at) != months:
            raise FoldFitError("labels and label_known_at must have one entry per month end")
        if len(self.scoring_labels) != months:
            raise FoldFitError("scoring_labels must have one entry per month end")
        if self.targets.dim() != 2 or self.targets.shape[0] != months:
            raise FoldFitError("targets must be [months, targets] on the fold's grid")
        if self.fit_mask.dtype != torch.bool or self.fit_mask.shape != self.targets.shape:
            raise FoldFitError("fit_mask must be a bool tensor shaped like targets")
        if (
            self.node_present.dtype != torch.bool
            or self.node_present.dim() != 2
            or self.node_present.shape[0] != months
        ):
            raise FoldFitError("node_present must be a bool tensor [months, nodes]")
        if len(self.target_nodes) != self.targets.shape[1]:
            raise FoldFitError("target_nodes must name one node per target column")
        if any(type(node) is not int or node < 0 for node in self.target_nodes):
            raise FoldFitError("target_nodes must be non-negative integers")
        if self.target_nodes and max(self.target_nodes) >= self.node_present.shape[1]:
            raise FoldFitError("target_nodes must index node_present's node axis")
        if not self.fold.train_positions:
            raise FoldFitError("the fold has no training positions")
        if not self.fold.test_positions:
            raise FoldFitError(
                "the fold has no test positions; a fold fit reports the held-out origins "
                "the objective scores"
            )
        without_panel = [p for p in self.fold.test_positions if p not in self.panels]
        if without_panel:
            raise FoldFitError(
                f"test positions {without_panel} have no as-of panel; the held-out rows "
                "cannot be built without one"
            )
        without_cpi = [p for p in self.fold.test_positions if p not in self.cpi_histories]
        if without_cpi:
            raise FoldFitError(
                f"test positions {without_cpi} have no CPI history; the held-out AR terms "
                "cannot be built without one"
            )
        without_components = [
            p
            for p in self.fold.test_positions
            if p not in self.component_histories
            or any(node not in self.component_histories[p] for node in COMPONENT_NODES)
        ]
        if without_components:
            raise FoldFitError(
                f"test positions {without_components} have no complete component history; "
                "the held-out spread terms cannot be built without one"
            )


@dataclass(frozen=True, slots=True, eq=False)
class FitResult:
    """One fold fit: origin-indexed predictions plus the provenance of the fit.

    ``test_predictions`` is the fitted model's output on the fold's **held-out
    test origins**, in raw label units, one row per ``test_positions`` entry and
    one column per target (CPI first).  It is the only scorable array here: the
    registered objective is pooled CPI MSE on those origins, so
    ``pooled_ensemble_mse`` takes ``test_predictions`` and never
    ``train_predictions``.

    ``train_predictions`` is the same model's output on the rows it trained on.
    It is a diagnostic of the fit, not a forecast, and it may not be scored —
    doing so would select in sample.  ``train_step_zero_predictions`` and
    ``test_step_zero_predictions`` are the same two row sets before the first
    optimiser step, which is the joint OLS start.

    No fitted network, head or module is carried: every field is an array, a
    plain value or provenance.  A live module could be reused as a warm start,
    which spec 2.5 forbids.
    """

    fold_id: int
    horizon: int
    seed: int
    head: HeadSpec
    neural: NeuralSpec
    lam: float
    df_floor: int
    train_positions: tuple[int, ...]
    train_origins: tuple[pd.Timestamp, ...]
    train_predictions: NDArray[np.float64]
    train_step_zero_predictions: NDArray[np.float64]
    train_labels: NDArray[np.float64]
    train_mask: NDArray[np.bool_]
    test_positions: tuple[int, ...]
    test_origins: tuple[pd.Timestamp, ...]
    test_predictions: NDArray[np.float64]
    test_step_zero_predictions: NDArray[np.float64]
    test_labels: NDArray[np.float64]
    test_exclusions: Mapping[str, int]
    target_scale: TargetScale
    losses: tuple[float, ...]
    ar_rows: int
    joint_rows: int
    ar_exclusions: Mapping[str, int]
    spread_exclusions: Mapping[str, int]
    rank: int
    rank_deficient: bool
    checkpoint_predictions: Mapping[int, NDArray[np.float64]] = MappingProxyType({})
    diverged_at_epoch: int | None = None

    @property
    def epochs(self) -> int:
        """The fixed epoch budget the fit actually ran."""
        return self.neural.epochs

    def provenance(self) -> dict[str, object]:
        """A detached, JSON-able record of what produced this fit."""
        return {
            "fold_id": self.fold_id,
            "horizon": self.horizon,
            "seed": self.seed,
            "head": self.head.to_dict(),
            "neural": self.neural.to_dict(),
            "lambda": self.lam,
            "df_floor": self.df_floor,
            "train_rows": len(self.train_positions),
            "test_rows": len(self.test_positions),
            "test_exclusions": dict(self.test_exclusions),
            "ar_rows": self.ar_rows,
            "joint_rows": self.joint_rows,
            "ar_exclusions": dict(self.ar_exclusions),
            "spread_exclusions": dict(self.spread_exclusions),
            "rank": self.rank,
            "rank_deficient": self.rank_deficient,
        }


def _check_lambda(lam: object) -> float:
    if type(lam) is not float or lam not in APPROVED_LAMBDAS:
        raise FoldFitError(f"lambda {lam!r} is not one of {sorted(APPROVED_LAMBDAS)}")
    return lam


def _check_seed(seed: object) -> int:
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise FoldFitError("seed must be an exact Python int in range 0..4294967295")
    return seed


def _grid(panel: PanelTensor, fold: FoldWindow) -> None:
    expected = pd.PeriodIndex(fold.month_ends, freq="M")
    if not panel.months.equals(expected):
        raise FoldFitError("a panel is not on the fold's month grid")


def lookback_windows(
    panels: Mapping[int, PanelTensor], positions: Sequence[int], lookback: int
) -> Tensor:
    """``[rows, lookback, nodes, features]``: the window ending at each origin.

    The same cut ``WindowDataset`` makes: the slice never reaches past the
    origin, so a later month is structurally unreachable, and a month before the
    grid is left-padded with zeros.  A node with no observed month in the window
    is absent, so all of its features are zeroed and its ``observed`` flag with
    them (D.052).
    """
    if type(lookback) is not int or lookback < 1:
        raise FoldFitError("lookback must be a positive integer")
    windows: list[Tensor] = []
    for position in positions:
        if type(position) is not int:
            raise FoldFitError("positions must be exact integers")
        panel = panels.get(position)
        if panel is None:
            raise FoldFitError(f"position {position} has no as-of panel")
        if not 0 <= position < len(panel.months):
            raise FoldFitError(f"position {position} is outside the panel grid")
        start = position - lookback + 1
        window = panel.features[max(start, 0): position + 1]
        if start < 0:
            pad = window.new_zeros((-start, *window.shape[1:]))
            window = torch.cat([pad, window], dim=0)
        present = window[:, :, OBSERVED].bool().any(dim=0)
        windows.append(window * present[None, :, None])
    if not windows:
        raise FoldFitError("no origin to cut a window at")
    return torch.stack(windows, dim=0)


def _design(inputs: FoldInputs, head: HeadSpec) -> tuple[ArDesign, JointDesign]:
    ar_design = build_ar_design(
        inputs.cpi_histories,
        fold=inputs.fold,
        horizon=inputs.horizon,
        labels=inputs.labels,
        label_known_at=inputs.label_known_at,
        lag_months=inputs.lag_months,
        n_short_lags=head.short_lag_count,
        sd_window=head.volatility_window,
    )
    return ar_design, build_joint_design(
        ar_design, inputs.component_histories, lag_months=inputs.lag_months
    )


def fit_one_fold(
    inputs: FoldInputs,
    *,
    head: HeadSpec,
    neural: NeuralSpec,
    lam: float,
    seed: int,
    device: str = "cpu",
    checkpoints: tuple[int, ...] = (),
) -> FitResult:
    """Fit one fold for one approved configuration and one seed.

    The fit is deterministic given ``(inputs, head, neural, lam, seed)``: the
    shared seeding utility sets Python and NumPy, and torch is seeded here at
    the model entry point (spec 2.4).  Heads, model and optimiser are built
    fresh on every call, so nothing trained survives into the next candidate or
    seed.

    The returned ``test_predictions`` are the fitted model's output on this
    fold's held-out test origins — one call covers one fold, never several, and
    never the concatenated scored origin set across folds.

    ``device`` is ``"cpu"`` or ``"cuda"`` and goes through ``model/device.py``, the same
    path ``walkforward.fit_one`` takes.  Everything is built on the CPU, so every device
    starts from the same weights, then moved; the outputs come back on the CPU.
    """
    target = device_path.start_fit(device)
    weight = _check_lambda(lam)
    _check_seed(seed)
    horizon = inputs.horizon
    ar_design, design = _design(inputs, head)
    if not design.rows:
        raise FoldFitError(
            f"fold {inputs.fold.fold_id} h={horizon}: no joint design row to fit"
        )
    for position in design.positions:
        panel = inputs.panels.get(position)
        if panel is None:
            raise FoldFitError(f"position {position} has no as-of panel")
        _grid(panel, inputs.fold)

    test_rows = build_joint_test_rows(
        design,
        inputs.cpi_histories,
        inputs.component_histories,
        fold=inputs.fold,
        labels=inputs.scoring_labels,
        lag_months=inputs.lag_months,
    )
    if not test_rows.positions:
        raise FoldFitError(
            f"fold {inputs.fold.fold_id} h={horizon}: no held-out test row to score"
        )
    for position in test_rows.positions:
        panel = inputs.panels[position]
        _grid(panel, inputs.fold)

    rows = list(design.positions)
    # D-052: a label counts only where it exists AND its node is present at the
    # origin, so a node absent from the panel contributes no training label.  The
    # same intersected mask drives the target scale, the heads and the loss.
    train_mask = inputs.fit_mask.clone()
    train_mask[rows] = label_mask(
        inputs.fit_mask[rows], inputs.node_present[rows], inputs.target_nodes
    )
    ar_head, decomp_head, report, scale = fit_fold_heads(design, inputs.targets, train_mask)

    # Seeded *after* the OLS heads, so the encoder is built from the same RNG
    # state ``walkforward.fit_one`` uses (seed -> build_model -> make_head).
    # The heads are OLS-initialised, so their own draw never enters a forecast;
    # seeding before them would offset the encoder's stream and break the
    # bit-identity the #202 parity test asserts.
    seed_everything(seed)
    torch.manual_seed(seed)

    lookback = receptive_field(KERNEL_SIZE, dilations_for_horizon(horizon))
    x = lookback_windows(inputs.panels, rows, lookback)
    x_ar = torch.from_numpy(design.ar_matrix).to(torch.float32)
    x_spread = torch.from_numpy(design.spread_matrix).to(torch.float32)
    y = torch.nan_to_num(inputs.targets[rows]).to(torch.float32)
    mask = train_mask[rows]

    x_test = lookback_windows(inputs.panels, list(test_rows.positions), lookback)
    x_ar_test = torch.from_numpy(test_rows.ar_matrix).to(torch.float32)
    x_spread_test = torch.from_numpy(test_rows.spread_matrix).to(torch.float32)

    model = build_stgnn(
        network=neural.network,
        in_features=int(x.shape[3]),
        horizon=horizon,
        hidden=neural.width,
        dropout=neural.shared_dropout,
        target_nodes=inputs.target_nodes,
        scale=scale,
        arm="arm1",
        lags=neural.lags,
        rgat_layers=neural.rgat_layers,
    )
    heads = (ar_head, decomp_head)
    for module in (model, *heads):
        module.to(target)
    device_path.require_on_gpu(device, (model, *heads))
    optimizer = make_optimizer(
        model, linear_heads=heads, lr=neural.learning_rate, weight_decay=neural.weight_decay,
    )

    edge_index, edge_type = inputs.graph.edge_index.to(target), inputs.graph.edge_type.to(target)
    device_scale = TargetScale(scale.mean.to(target), scale.scale.to(target))
    x, x_ar, x_spread, y, device_mask = (t.to(target) for t in (x, x_ar, x_spread, y, mask))
    x_test, x_ar_test, x_spread_test = (t.to(target) for t in (x_test, x_ar_test, x_spread_test))

    def predict(windows: Tensor, ar_features: Tensor, spread_features: Tensor) -> Tensor:
        out: ModelOutput = model(
            windows, edge_index, edge_type,
            linear_terms(ar_head, decomp_head, ar_features, spread_features),
        )
        return out.pred

    def snapshot(windows: Tensor, ar_features: Tensor, spread_features: Tensor) -> NDArray[np.float64]:
        values: NDArray[np.float64] = (
            predict(windows, ar_features, spread_features)
            .detach()
            .to(torch.float64)
            .cpu()
            .numpy()
            .copy()
        )
        return values

    model.eval()
    ar_head.eval()
    decomp_head.eval()
    with torch.no_grad():
        train_step_zero = snapshot(x, x_ar, x_spread)
        test_step_zero = snapshot(x_test, x_ar_test, x_spread_test)

    def step() -> Tensor:
        return supervised_loss(
            predict(x, x_ar, x_spread), y, device_mask, device_scale, lam=weight,
            n_aux=len(inputs.target_nodes) - 1,
        )

    stored: dict[int, NDArray[np.float64]] = {}
    diverged_at: int | None = None

    def on_checkpoint(k: int) -> None:
        model.eval()
        ar_head.eval()
        decomp_head.eval()
        with torch.no_grad():
            stored[k] = snapshot(x_test, x_ar_test, x_spread_test)

    try:
        losses = fit_fixed_epochs(
            [model, *heads], step, optimizer, epochs=neural.epochs,
            checkpoints=checkpoints, on_checkpoint=on_checkpoint if checkpoints else None,
        )
    except TrainingDivergence as err:
        if not checkpoints:
            raise
        diverged_at = err.epoch
        losses = list(err.losses)

    model.eval()
    ar_head.eval()
    decomp_head.eval()
    with torch.no_grad():
        train_fitted = snapshot(x, x_ar, x_spread)
        if checkpoints:
            if neural.epochs in stored:
                test_fitted = stored[neural.epochs]
            elif stored:
                test_fitted = stored[max(stored)]
            else:
                test_fitted = snapshot(x_test, x_ar_test, x_spread_test)
        else:
            test_fitted = snapshot(x_test, x_ar_test, x_spread_test)

    device_path.finish_fit(device, (model, *heads))

    test_exclusions: dict[str, int] = {}
    for exclusion in test_rows.exclusions:
        test_exclusions[exclusion.reason] = test_exclusions.get(exclusion.reason, 0) + 1

    return FitResult(
        fold_id=inputs.fold.fold_id,
        horizon=horizon,
        seed=seed,
        head=head,
        neural=neural,
        lam=weight,
        df_floor=inputs.graph.df_floor,
        train_positions=design.positions,
        train_origins=tuple(row.origin for row in design.rows),
        train_predictions=train_fitted,
        train_step_zero_predictions=train_step_zero,
        train_labels=design.labels.copy(),
        train_mask=mask.numpy().copy(),
        test_positions=test_rows.positions,
        test_origins=tuple(inputs.fold.month_ends[position] for position in test_rows.positions),
        test_predictions=test_fitted,
        test_step_zero_predictions=test_step_zero,
        test_labels=np.array(
            [inputs.scoring_labels[position] for position in test_rows.positions],
            dtype=np.float64,
        ),
        test_exclusions=MappingProxyType(test_exclusions),
        target_scale=TargetScale(scale.mean.clone(), scale.scale.clone()),
        losses=tuple(losses),
        ar_rows=design.ar_rows,
        joint_rows=len(design.rows),
        ar_exclusions=MappingProxyType(ar_design.exclusion_reasons()),
        spread_exclusions=MappingProxyType(design.exclusion_reasons()),
        rank=report.rank,
        rank_deficient=report.rank_deficient,
        checkpoint_predictions=MappingProxyType(dict(stored)),
        diverged_at_epoch=diverged_at,
    )


@dataclass(frozen=True, slots=True, eq=False)
class HeadScreen:
    """One head profile's deterministic screen, the decoder held identically at zero.

    ``predictions``, ``labels`` and ``mask`` are aligned to ``positions``, the
    fold's held-out origins whose rows could be built.  The screen is a screening
    measurement, not a pipeline configuration: no neural fit runs and no seed is
    drawn, so it costs no fold fit and is reproducible from the fold and the head
    alone (spec A.7.1).
    """

    head: HeadSpec
    positions: tuple[int, ...]
    predictions: NDArray[np.float64]
    labels: NDArray[np.float64]
    mask: NDArray[np.bool_]

    def __post_init__(self) -> None:
        if not isinstance(self.head, HeadSpec):
            raise FoldFitError("a head screen names a HeadSpec")
        shapes = {self.predictions.shape, self.labels.shape, self.mask.shape}
        if shapes != {(len(self.positions),)}:
            raise FoldFitError("head screen arrays must be one-dimensional and origin-aligned")
        if self.mask.dtype != np.bool_:
            raise FoldFitError("a head screen mask must be boolean")


def linear_prediction(
    scale: TargetScale,
    ar_head: ArHead,
    decomp_head: DecompHead,
    ar_features: Tensor,
    spread_features: Tensor,
) -> NDArray[np.float64]:
    """The decoder-zero forecast in label units: ``target_mean + the two heads``.

    This is the one definition of the A.7.1 screen's value, and the expression
    :meth:`~abacus_core.model.decoder.STGNN.forward` reduces to when it is called
    with ``decoder_zero=True``.  Holding both on this function is what makes the
    contract checkable instead of a docstring: the model's zero-decoder branch and
    the screen cannot drift apart without a test failing.
    """
    with torch.no_grad():
        terms = linear_terms(ar_head, decomp_head, ar_features, spread_features)
        values = scale.mean[0] + terms
    return values.detach().to(torch.float64).numpy().copy()


def screen_head(inputs: FoldInputs, head: HeadSpec) -> HeadScreen:
    """Screen one A.7.1 head profile with the decoder held identically at zero.

    The screen fits the joint OLS heads on the fold's training rows — the same
    membership ``fit_one_fold`` uses — builds the held-out rows with the design's
    own AR columns, and evaluates :func:`linear_prediction` on them.  Nothing is
    trained and no seed is drawn, so the screen is deterministic given the fold
    and the head profile, which is what lets one screen serve both supervision
    arms of a horizon.

    A fold with no usable training row or no buildable held-out row raises: an
    empty screen would otherwise be pooled as a complete candidate at zero cost.
    """
    if not isinstance(head, HeadSpec):
        raise FoldFitError("a head screen takes a HeadSpec")
    horizon = inputs.horizon
    _ar_design, design = _design(inputs, head)
    if not design.rows:
        raise FoldFitError(
            f"fold {inputs.fold.fold_id} h={horizon}: no joint design row to screen"
        )
    for position in design.positions:
        panel = inputs.panels.get(position)
        if panel is None:
            raise FoldFitError(f"position {position} has no as-of panel")
        _grid(panel, inputs.fold)

    test_rows = build_joint_test_rows(
        design,
        inputs.cpi_histories,
        inputs.component_histories,
        fold=inputs.fold,
        labels=inputs.scoring_labels,
        lag_months=inputs.lag_months,
    )
    if not test_rows.positions:
        raise FoldFitError(
            f"fold {inputs.fold.fold_id} h={horizon}: no held-out test row to screen"
        )
    for position in test_rows.positions:
        _grid(inputs.panels[position], inputs.fold)

    rows = list(design.positions)
    train_mask = inputs.fit_mask.clone()
    train_mask[rows] = label_mask(
        inputs.fit_mask[rows], inputs.node_present[rows], inputs.target_nodes
    )
    ar_head, decomp_head, _report, scale = fit_fold_heads(design, inputs.targets, train_mask)
    predictions = linear_prediction(
        scale,
        ar_head,
        decomp_head,
        torch.from_numpy(test_rows.ar_matrix).to(torch.float32),
        torch.from_numpy(test_rows.spread_matrix).to(torch.float32),
    )
    labels = np.array(
        [inputs.scoring_labels[position] for position in test_rows.positions], dtype=np.float64
    )
    return HeadScreen(
        head=head,
        positions=test_rows.positions,
        predictions=predictions,
        labels=labels,
        mask=np.isfinite(labels),
    )
