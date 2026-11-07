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

Zero-decoder identity
---------------------
``MLPDecoder`` starts with its output layer at zero, so at step 0 ``g = 0`` and
``STGNN`` returns ``target_mean + linear_terms`` for CPI — exactly the joint OLS
prediction the heads were initialised with.  ``FitResult.step_zero_predictions``
records that state before the first optimiser step, and the test suite compares
it with an independently computed least-squares fit.  The identity is the
reason the neural model nests the linear benchmark rather than replacing it.

What is deliberately absent
---------------------------
No early stopping, no validation data, no scheduler, no gradient clipping and no
fold-specific budget: ``fit_fixed_epochs`` runs exactly ``epochs`` full-batch
updates and returns their losses.  No test-origin scoring happens here either —
the caller scores; this module fits and reports the training-side predictions
with their provenance.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor

from ..seeding import seed_everything
from ..timing import FoldWindow
from .ar_skip import AR_HORIZONS, ArDesign, build_ar_design
from .decomposition import JointDesign, build_joint_design, fit_fold_heads, linear_terms
from .decoder import MLPDecoder, ModelOutput, STGNN
from .loss import TargetScale, supervised_loss
from .rgat import RGATStack
from .tcn import KERNEL_SIZE, CausalTCN, dilations_for_horizon, receptive_field
from .tensors import OBSERVED, PanelTensor
from .training import fit_fixed_epochs, make_optimizer

__all__ = (
    "APPROVED_DROPOUTS",
    "APPROVED_DF_FLOORS",
    "APPROVED_EPOCHS",
    "APPROVED_HEADS",
    "APPROVED_LAMBDAS",
    "APPROVED_LEARNING_RATES",
    "APPROVED_WIDTHS",
    "FoldFitError",
    "FoldGraph",
    "FoldInputs",
    "HeadSpec",
    "NeuralSpec",
    "FitResult",
    "lookback_windows",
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

    def __post_init__(self) -> None:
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

    def to_dict(self) -> dict[str, float | int]:
        return {
            "learning_rate": self.learning_rate,
            "width": self.width,
            "shared_dropout": self.shared_dropout,
            "epochs": self.epochs,
        }


@dataclass(frozen=True, slots=True)
class FoldGraph:
    """The fold's fixed graph, with the residual-df floor that produced it."""

    edge_index: Tensor       # [2, E] integer
    edge_type: Tensor        # [E] integer
    df_floor: int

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


@dataclass(frozen=True, slots=True)
class FoldInputs:
    """Everything one fold's fit reads, assembled by a provider.

    ``panels`` holds the as-of panel for each training origin (D-044): every
    origin carries the panel built from the history known at that origin, so a
    later vintage cannot enter a raw feature.  ``labels`` and ``label_known_at``
    are the CPI design labels and their publication dates on the fold's month
    grid; ``targets`` and ``fit_mask`` are the whole label table, CPI first.
    """

    fold: FoldWindow
    horizon: int
    lag_months: int
    panels: Mapping[int, PanelTensor]
    cpi_histories: Mapping[int, pd.Series[float]]
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]]
    labels: tuple[float, ...]
    label_known_at: tuple[pd.Timestamp, ...]
    targets: Tensor
    fit_mask: Tensor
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
        if self.targets.dim() != 2 or self.targets.shape[0] != months:
            raise FoldFitError("targets must be [months, targets] on the fold's grid")
        if self.fit_mask.dtype != torch.bool or self.fit_mask.shape != self.targets.shape:
            raise FoldFitError("fit_mask must be a bool tensor shaped like targets")
        if len(self.target_nodes) != self.targets.shape[1]:
            raise FoldFitError("target_nodes must name one node per target column")
        if any(type(node) is not int or node < 0 for node in self.target_nodes):
            raise FoldFitError("target_nodes must be non-negative integers")
        if not self.fold.train_positions:
            raise FoldFitError("the fold has no training positions")


@dataclass(frozen=True, slots=True, eq=False)
class FitResult:
    """One fold fit: origin-indexed predictions plus the provenance of the fit.

    ``predictions`` is the trained model's output on the fit rows, in raw label
    units, one row per ``positions`` entry and one column per target (CPI
    first).  ``step_zero_predictions`` is the same tensor before the first
    optimiser step, which is the joint OLS start.  Nothing here is a score: the
    caller owns the scoring mask and the test origins.
    """

    fold_id: int
    horizon: int
    seed: int
    head: HeadSpec
    neural: NeuralSpec
    lam: float
    df_floor: int
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    predictions: NDArray[np.float64]
    step_zero_predictions: NDArray[np.float64]
    labels: NDArray[np.float64]
    mask: NDArray[np.bool_]
    target_scale: TargetScale
    losses: tuple[float, ...]
    ar_rows: int
    joint_rows: int
    ar_exclusions: Mapping[str, int]
    spread_exclusions: Mapping[str, int]
    rank: int
    rank_deficient: bool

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
            "rows": len(self.positions),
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
) -> FitResult:
    """Fit one fold for one approved configuration and one seed.

    The fit is deterministic given ``(inputs, head, neural, lam, seed)``: the
    shared seeding utility sets Python and NumPy, and torch is seeded here at
    the model entry point (spec 2.4).  Heads, model and optimiser are built
    fresh on every call, so nothing trained survives into the next candidate or
    seed.
    """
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

    seed_everything(seed)
    torch.manual_seed(seed)

    ar_head, decomp_head, report, scale = fit_fold_heads(design, inputs.targets, inputs.fit_mask)

    rows = list(design.positions)
    lookback = receptive_field(KERNEL_SIZE, dilations_for_horizon(horizon))
    x = lookback_windows(inputs.panels, rows, lookback)
    x_ar = torch.from_numpy(design.ar_matrix).to(torch.float32)
    x_spread = torch.from_numpy(design.spread_matrix).to(torch.float32)
    y = torch.nan_to_num(inputs.targets[rows]).to(torch.float32)
    mask = inputs.fit_mask[rows]

    model = STGNN(
        CausalTCN(int(x.shape[3]), horizon=horizon, hidden=neural.width),
        RGATStack(neural.width, dropout=neural.shared_dropout),
        MLPDecoder(neural.width, dropout=neural.shared_dropout),
        inputs.target_nodes,
        scale,
    )
    heads = (ar_head, decomp_head)
    optimizer = make_optimizer(model, linear_heads=heads, lr=neural.learning_rate)

    def predict() -> Tensor:
        out: ModelOutput = model(
            x, inputs.graph.edge_index, inputs.graph.edge_type,
            linear_terms(ar_head, decomp_head, x_ar, x_spread),
        )
        return out.pred

    model.eval()
    ar_head.eval()
    decomp_head.eval()
    with torch.no_grad():
        step_zero = predict().detach().to(torch.float64).numpy().copy()

    def step() -> Tensor:
        return supervised_loss(
            predict(), y, mask, scale, lam=weight, n_aux=len(inputs.target_nodes) - 1
        )

    losses = fit_fixed_epochs([model, *heads], step, optimizer, epochs=neural.epochs)

    model.eval()
    ar_head.eval()
    decomp_head.eval()
    with torch.no_grad():
        fitted = predict().detach().to(torch.float64).numpy().copy()

    return FitResult(
        fold_id=inputs.fold.fold_id,
        horizon=horizon,
        seed=seed,
        head=head,
        neural=neural,
        lam=weight,
        df_floor=inputs.graph.df_floor,
        positions=design.positions,
        origins=tuple(row.origin for row in design.rows),
        predictions=fitted,
        step_zero_predictions=step_zero,
        labels=design.labels.copy(),
        mask=mask.numpy().copy(),
        target_scale=TargetScale(scale.mean.clone(), scale.scale.clone()),
        losses=tuple(losses),
        ar_rows=design.ar_rows,
        joint_rows=len(design.rows),
        ar_exclusions=MappingProxyType(ar_design.exclusion_reasons()),
        spread_exclusions=MappingProxyType(design.exclusion_reasons()),
        rank=report.rank,
        rank_deficient=report.rank_deficient,
    )
