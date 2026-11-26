"""Task 6a.1.1 / 6a.1.2 (build plan 4.2): the typed data, fold and label boundary.

Why a boundary at all
---------------------
``fit_one_fold`` reads one bundle — :class:`~abacus_core.model.fold_fit.FoldInputs`
— and the search engine reads one runner.  Neither may reach for data itself, so
something has to own the step from "the canonical as-of histories and folds" to
"that bundle".  This module is that seam, and it is a Protocol rather than an
import of a notebook.

What is real and what is not
----------------------------
``RealDataProvider`` **implements** the contract: given the canonical folds, the
per-origin as-of level histories, the adopted level representation, the
publication dates, the DU-001 proxy tags and one graph per
``(horizon, fold, df floor)``, it builds the panels through :func:`~abacus_core.model.tensors.build_panel_tensor`
and the labels through :func:`~abacus_core.model.aux_labels.build_auxiliary_labels`.
The panels and histories must cover every origin a fold touches, training and
test alike: a fold's held-out rows are built from the same as-of inputs, so a
provider that supplies training origins only is refused.

What it cannot do is *acquire* those inputs.  The canonical quarterly fold path
(PR #201), the as-of monthly histories and the Arm-1 representation are
notebook-owned; no module in ``src`` produces them.  So
:func:`canonical_provider` refuses with :class:`ReadinessError` naming the
missing prerequisite instead of returning an empty provider, an empty fold list
or a zero head.  A synthetic fixture is available for arithmetic and wiring
tests and says so in its own name — it is not the adopted data path.

No I/O
------
Nothing here reads a file, fetches data or materialises derived artefacts.  The
caller supplies already-selected as-of histories, which is the rule the whole
``abacus_core.model`` package follows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch

from ..experiment_contracts import assert_embargo_sufficient, assert_purge_matches_horizon
from ..model.ar_skip import AR_HORIZONS
from ..model.aux_labels import AuxiliaryLabels, build_auxiliary_labels
from ..model.decomposition import COMPONENT_NODES
from ..model.fold_fit import FoldGraph, FoldInputs
from ..model.tensors import OBSERVED, PanelTensor, build_panel_tensor, fit_node_scaler
from ..model.tcn import KERNEL_SIZE, dilations_for_horizon, receptive_field
from ..timing import VALIDATION_LABEL_BOUND, FoldWindow
from .protocol import FIRST_TEST_FOLD_ID, Readiness
from .registry import DF_FLOORS, INITIAL_DF_FLOOR

__all__: tuple[str, ...] = (
    "PROVIDER_SCHEMA",
    "ReadinessError",
    "CANONICAL_PREREQUISITES",
    "SYNTHETIC_NODES",
    "SYNTHETIC_LOG_NODES",
    "CanonicalInputs",
    "FoldProvider",
    "DataProvider",
    "RealDataProvider",
    "SyntheticProvider",
    "canonical_provider",
    "provider_readiness",
)

#: Identifies what a provider's reported provenance covers, so a later change to
#: the bundle is a visible schema change rather than a silent shift.
PROVIDER_SCHEMA: Final = "abacus-tuning-data-provider-v1"

type DateLike = date | datetime | pd.Timestamp | pd.Period | str


class ReadinessError(RuntimeError):
    """A prerequisite of the real data path is absent from this checkout."""


#: Build plan 4.2 / Stage 3c: what the real inputs still need.  Each entry names
#: a prerequisite, not a workaround: none of them may be replaced by a stand-in.
CANONICAL_PREREQUISITES: Final[tuple[str, ...]] = (
    "PR #201 canonical quarterly fold path: the validation FoldWindow of each of the 40 quarterly folds",
    "the as-of monthly CPI and component level histories per forecast origin (D-044 vintage selection)",
    "the adopted Arm-1 level representation per node, with its publication dates and DU-001 proxy tags",
    "the adopted 30-node as-of frames and seasonal flags, from which each fold's own node scaler is fitted",
)


class FoldProvider(Protocol):
    """The folds one provider can supply, per horizon.

    A fold's purge is exactly ``h`` months and its embargo is at least
    ``max(3, h - 1)``, so the geometry is horizon-specific: the same provider
    answers a different fold set at h = 1 and at h = 12.
    """

    @property
    def horizons(self) -> tuple[int, ...]:
        """The horizons this provider has folds for."""
        ...

    def fold_ids(self, horizon: int) -> tuple[int, ...]:
        """The validation fold ids available at ``horizon``."""
        ...

    def fold(self, horizon: int, fold_id: int) -> FoldWindow:
        """One validation fold, or raise rather than return a stand-in."""
        ...

    def graph(self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR) -> FoldGraph:
        """The fold's graph as screened at ``df_floor``, or raise.

        The floor is the one graph axis DU-007 tunes, so a provider answers per
        floor rather than per fold.  A floor it does not hold is refused by name
        instead of substituted.
        """
        ...


class DataProvider(FoldProvider, Protocol):
    """Everything ``fit_one_fold`` needs, keyed by ``(horizon, fold)``."""

    @property
    def node_ids(self) -> tuple[str, ...]:
        """The frozen node order of every panel this provider builds."""
        ...

    @property
    def target_nodes(self) -> tuple[int, ...]:
        """Target positions, CPI first; ``len(target_nodes) - 1`` is D.062's ``n_aux``."""
        ...

    def fold_inputs(
        self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR
    ) -> FoldInputs:
        """The complete fit bundle at ``df_floor``, or a raised failure — never a partial
        one.

        The bundle must cover the fold's **test** origins as well as its
        training ones: an as-of panel and a CPI/component history per test
        position, since the held-out rows the registered objective scores are
        built from them.  A provider that supplies training inputs only is
        refused rather than allowed to report an unscorable fold.

        ``df_floor`` names the graph the fit reads.  It defaults to the
        registered baseline so a caller that does not tune the floor is
        unchanged; a floor the provider does not hold is refused rather than
        substituted.
        """
        ...


@dataclass(frozen=True, slots=True)
class CanonicalInputs:
    """The real data path's inputs, exactly as PR #201 and Arm 1 would supply them.

    ``folds`` is keyed by horizon because the geometry is.  ``asof_frames`` is
    keyed by grid position and holds the **unscaled** transformed values known at
    that origin, one column per node and NaN where a month is not observed as of
    it (D-044): that is what keeps a later vintage out of a raw feature.  An
    entry is needed for every origin a fold touches — training **and** test —
    because the held-out rows
    :func:`~abacus_core.model.decomposition.build_joint_test_rows` builds read
    the same as-of inputs.  ``levels`` is the adopted level representation ``r``
    on the whole month grid, used for the labels only.

    **Why frames and not panels.**  D-044 makes the per-node scaler a fitted
    parameter of the fold: "It is fitted once, on the training rows of the
    history as known at the fold's first test origin, and applied to every sample
    in the fold."  A bundle of ready-built :class:`PanelTensor`s carries one
    scaler for every fold, which is not a fold fit at all; a scaler refitted per
    origin is the other reading D-044 rejects.  So the bundle carries the raw
    as-of frames and :class:`RealDataProvider` fits each fold's own scaler.
    """

    folds: Mapping[int, tuple[FoldWindow, ...]]
    asof_frames: Mapping[int, pd.DataFrame]
    cpi_histories: Mapping[int, pd.Series[float]]
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]]
    levels: pd.DataFrame
    node_ids: tuple[str, ...]
    seasonal_nodes: tuple[str, ...]
    target_nodes: tuple[int, ...]
    lag_months: int
    label_known_at: tuple[pd.Timestamp, ...]
    graphs: Mapping[tuple[int, int, int], FoldGraph]
    label_bound: DateLike = VALIDATION_LABEL_BOUND
    endpoint_known_at: pd.DataFrame | None = None
    proxy_nodes: tuple[str, ...] = ()
    proxy_first_vintage: Mapping[str, DateLike] | None = None
    proxy_oldest_levels: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if not self.folds:
            raise ReadinessError("canonical inputs name no horizon's folds")
        unknown = sorted(set(self.folds) - set(AR_HORIZONS))
        if unknown:
            raise ReadinessError(f"canonical inputs name unapproved horizons {unknown}")
        for horizon, folds in self.folds.items():
            if not folds:
                raise ReadinessError(f"canonical inputs carry no fold at h={horizon}")
            for fold in folds:
                if not isinstance(fold, FoldWindow):
                    raise ReadinessError("every fold must be a timing.FoldWindow")
                if fold.fold_id >= FIRST_TEST_FOLD_ID:
                    raise ReadinessError(
                        f"fold {fold.fold_id} is not a validation fold; tuning may not read it"
                    )
                assert_embargo_sufficient(fold, horizon)
                assert_purge_matches_horizon(fold, horizon)
        if not self.node_ids or len(set(self.node_ids)) != len(self.node_ids):
            raise ReadinessError("node_ids must be nonempty and unique")
        if not self.target_nodes or len(set(self.target_nodes)) != len(self.target_nodes):
            raise ReadinessError("target_nodes must be nonempty and unique")
        if any(not 0 <= node < len(self.node_ids) for node in self.target_nodes):
            raise ReadinessError("target_nodes must index node_ids")
        unknown_seasonal = sorted(set(self.seasonal_nodes) - set(self.node_ids))
        if unknown_seasonal:
            raise ReadinessError(f"seasonal_nodes names unknown nodes {unknown_seasonal}")
        if not self.asof_frames:
            raise ReadinessError("canonical inputs carry no as-of frames")
        for position, frame in self.asof_frames.items():
            if type(position) is not int or position < 0:
                raise ReadinessError("as-of frames must be keyed by non-negative grid positions")
            if not isinstance(frame, pd.DataFrame):
                raise ReadinessError(f"the as-of frame at position {position} is not a DataFrame")
            if not isinstance(frame.index, pd.PeriodIndex) or frame.index.freqstr != "M":
                raise ReadinessError(
                    f"the as-of frame at position {position} must be indexed by a monthly PeriodIndex"
                )
            absent = [node for node in self.node_ids if node not in frame.columns]
            if absent:
                raise ReadinessError(
                    f"the as-of frame at position {position} has no column for nodes {absent}"
                )
        missing = [node for node in self.node_ids if node not in self.levels.columns]
        if missing:
            raise ReadinessError(f"levels has no column for nodes {missing}")
        if not self.graphs:
            raise ReadinessError("canonical inputs carry no graphs")
        for key, graph in self.graphs.items():
            if len(key) != 3 or any(type(part) is not int for part in key):
                raise ReadinessError(
                    "graphs must be keyed by (horizon, fold id, df floor); "
                    f"got {key!r}"
                )
            horizon, fold_id, floor = key
            if floor not in DF_FLOORS:
                raise ReadinessError(
                    f"graph {key!r} names df floor {floor}, not one of {DF_FLOORS}"
                )
            if not isinstance(graph, FoldGraph):
                raise ReadinessError(f"graph {key!r} is not a FoldGraph")
            if graph.df_floor != floor:
                raise ReadinessError(
                    f"graph {key!r} is recorded at df floor {graph.df_floor}, "
                    f"which is not its key's floor {floor}"
                )
            known = {fold.fold_id for fold in self.folds.get(horizon, ())}
            if fold_id not in known:
                raise ReadinessError(
                    f"graph {key!r} names fold {fold_id}, which is not a validation "
                    f"fold at h={horizon}"
                )
        if not isinstance(self.levels.index, pd.PeriodIndex) or self.levels.index.freqstr != "M":
            raise ReadinessError("levels must be indexed by a monthly PeriodIndex")
        if len(self.label_known_at) != len(self.levels):
            raise ReadinessError("label_known_at must have one entry per month of levels")
        if type(self.lag_months) is not int or self.lag_months < 0:
            raise ReadinessError("lag_months must be a nonnegative integer")
        unknown_proxy = [node for node in self.proxy_nodes if node not in self.node_ids]
        if unknown_proxy:
            raise ReadinessError(f"proxy_nodes names unknown nodes {unknown_proxy}")
        if self.proxy_nodes:
            if self.proxy_first_vintage is None or self.proxy_oldest_levels is None:
                raise ReadinessError(
                    "a DU-001 proxy needs proxy_first_vintage and proxy_oldest_levels: the "
                    "oldest vintage is admitted by date and verified by value"
                )
            absent = [node for node in self.proxy_nodes if node not in self.proxy_first_vintage]
            if absent:
                raise ReadinessError(f"proxy_first_vintage has no first vintage for {absent}")

    @property
    def cpi_node(self) -> str:
        """The CPI node, which must be the first target (D.061)."""
        return self.node_ids[self.target_nodes[0]]

    @property
    def auxiliary_nodes(self) -> tuple[str, ...]:
        """Every target after CPI, in target order."""
        return tuple(self.node_ids[node] for node in self.target_nodes[1:])


def _check_horizon(horizon: object, available: Sequence[int]) -> int:
    if type(horizon) is not int or horizon not in AR_HORIZONS:
        raise ReadinessError(f"horizon {horizon!r} is not one of {AR_HORIZONS}")
    if horizon not in available:
        raise ReadinessError(f"no fold geometry is available at horizon {horizon}")
    return horizon


class RealDataProvider:
    """The real provider contract over already-acquired canonical inputs.

    Every method either returns the canonical object or raises; none of them
    falls back to an empty panel, an empty label table or a zero head.

    **One scaler per fold, and only one fold's panels in memory.**  D-044 makes
    the per-node scaler a fitted parameter of the fold, fitted on the fold's
    training rows of the history known at its first test origin.  Building every
    fold's panels up front would either share one scaler across all folds (not a
    fold fit) or hold 160 (horizon, fold) panel sets at once.  So the panels are
    built on demand for the fold being fitted and the previous fold's are
    dropped: at most one fold's panels exist at a time.
    """

    def __init__(self, inputs: CanonicalInputs) -> None:
        self._inputs = inputs
        self._panels_for: tuple[tuple[int, int], dict[int, PanelTensor]] | None = None

    @property
    def inputs(self) -> CanonicalInputs:
        """The canonical bundle this provider reads."""
        return self._inputs

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted(self._inputs.folds))

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self._inputs.node_ids

    @property
    def target_nodes(self) -> tuple[int, ...]:
        return self._inputs.target_nodes

    def fold_ids(self, horizon: int) -> tuple[int, ...]:
        steps = _check_horizon(horizon, self.horizons)
        return tuple(fold.fold_id for fold in self._inputs.folds[steps])

    def fold(self, horizon: int, fold_id: int) -> FoldWindow:
        steps = _check_horizon(horizon, self.horizons)
        for fold in self._inputs.folds[steps]:
            if fold.fold_id == fold_id:
                return fold
        raise ReadinessError(
            f"no validation fold {fold_id} at horizon {steps}; "
            f"available: {self.fold_ids(steps)}"
        )

    def labels(self, horizon: int, fold: FoldWindow) -> AuxiliaryLabels:
        """The approved label table, published as of the fold's first forecast origin."""
        steps = _check_horizon(horizon, self.horizons)
        return build_auxiliary_labels(
            self._inputs.levels,
            horizon=steps,
            target_node=self._inputs.cpi_node,
            auxiliary_nodes=self._inputs.auxiliary_nodes,
            label_bound=self._inputs.label_bound,
            endpoint_known_at=self._inputs.endpoint_known_at,
            label_known_by=fold.test_start if self._inputs.endpoint_known_at is not None else None,
            proxy_nodes=self._inputs.proxy_nodes,
            proxy_first_vintage=self._inputs.proxy_first_vintage,
            proxy_oldest_levels=self._inputs.proxy_oldest_levels,
        )

    def scoring_labels(self, horizon: int, fold: FoldWindow) -> AuxiliaryLabels:
        """The realised label table, bounded by the label bound and by nothing else.

        The training table :meth:`labels` is masked as of ``fold.test_start``, so
        every held-out endpoint — every endpoint after that cutoff — is NaN in
        it.  Scoring against it would compare finite forecasts with an all-NaN
        label vector.  This column is the realised target at each origin instead:
        no publication cutoff and no proxy, only ``label_bound``.  It is the
        *scoring* column, never a training input.
        """
        steps = _check_horizon(horizon, self.horizons)
        if not self._inputs.folds.get(steps):
            raise ReadinessError(f"no fold geometry is available at horizon {steps}")
        return build_auxiliary_labels(
            self._inputs.levels,
            horizon=steps,
            target_node=self._inputs.cpi_node,
            auxiliary_nodes=self._inputs.auxiliary_nodes,
            label_bound=self._inputs.label_bound,
        )

    def _fold_panels(self, fold: FoldWindow, horizon: int) -> dict[int, PanelTensor]:
        """The fold's as-of panels, scaled by a scaler fitted on this fold alone.

        D-044: the per-node scaler is fitted once, on the fold's **training**
        rows of the history known at the fold's **first test origin**, and
        applied to every sample in the fold.  A bundle-wide scaler would not be a
        fold fit; a scaler refitted per origin would scale each training sample
        differently.  Both are the readings D-044 rejects.

        The cache holds one fold.  Requesting another fold replaces it, so peak
        memory is one fold's panels rather than the whole validation period's.
        """
        key = (horizon, fold.fold_id)
        cached = self._panels_for
        if cached is not None and cached[0] == key:
            return cached[1]
        positions = sorted({*fold.train_positions, *fold.test_positions})
        first_test = fold.test_positions[0]
        anchor = self._inputs.asof_frames.get(first_test)
        if anchor is None:
            raise ReadinessError(
                f"fold {fold.fold_id} h={horizon}: no as-of frame at the first test origin "
                f"{first_test}, so the fold's node scaler cannot be fitted"
            )
        scaler = fit_node_scaler(anchor, self._inputs.node_ids, fold.train_positions)
        panels: dict[int, PanelTensor] = {}
        for position in positions:
            asof = self._inputs.asof_frames.get(position)
            if asof is None:
                raise ReadinessError(
                    f"fold {fold.fold_id} h={horizon}: no as-of frame at position {position}"
                )
            panels[position] = build_panel_tensor(
                asof, self._inputs.node_ids, self._inputs.seasonal_nodes, scaler
            )
        self._panels_for = (key, panels)
        return panels

    def _node_presence(
        self, fold: FoldWindow, horizon: int, panels: Mapping[int, PanelTensor]
    ) -> torch.Tensor:
        """D-052 presence on the fold's month grid: observed at or before the origin step.

        The encoder's flag is the origin step of ``node_present_by_step`` over the
        lookback window, which is ``observed.any()`` across the window: a node seen
        anywhere in the window is present even when the origin month itself is
        missing.  Using the origin month alone would drop a node the model can
        still read, and would raise inside ``fit_fold_heads`` whenever CPI is
        observed earlier in the window but not at the origin.

        Each origin reads its own as-of panel, so presence cannot leak a later
        vintage any more than the panel can.  The flag is scaler-independent, so
        the fold's own scaler changes nothing here.
        """
        months = len(fold.month_ends)
        nodes = len(self._inputs.node_ids)
        lookback = receptive_field(KERNEL_SIZE, dilations_for_horizon(horizon))
        present = torch.zeros((months, nodes), dtype=torch.bool)
        for position in sorted({*fold.train_positions, *fold.test_positions}):
            panel = panels.get(position)
            if panel is None:
                raise ReadinessError(
                    f"fold {fold.fold_id}: no as-of panel at position {position}, so D-052 "
                    "presence cannot be established"
                )
            if panel.node_ids != self._inputs.node_ids:
                raise ReadinessError(
                    f"fold {fold.fold_id}: the panel at position {position} carries nodes "
                    "in a different order than node_ids"
                )
            if not 0 <= position < len(panel.months):
                raise ReadinessError(
                    f"fold {fold.fold_id}: position {position} is outside the panel grid, so "
                    "D-052 presence cannot be established"
                )
            start = max(position - lookback + 1, 0)
            window = panel.features[start: position + 1]
            present[position] = window[:, :, OBSERVED].bool().any(dim=0)
        return present

    def graph(
        self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR
    ) -> FoldGraph:
        """The fold's graph as screened at ``df_floor``, or a refusal naming what is present.

        A floor this bundle does not hold is refused by name rather than
        substituted: the floor is the one graph axis DU-007 tunes, and fitting a
        floor-15 candidate on a floor-30 graph would record a configuration that
        never existed.
        """
        steps = _check_horizon(horizon, self.horizons)
        if type(df_floor) is not int or df_floor not in DF_FLOORS:
            raise ReadinessError(f"df floor {df_floor!r} is not one of {DF_FLOORS}")
        graph = self._inputs.graphs.get((steps, fold_id, df_floor))
        if graph is not None:
            return graph
        present = sorted(
            floor for (h, f, floor) in self._inputs.graphs if h == steps and f == fold_id
        )
        raise ReadinessError(
            f"no graph for horizon {steps} fold {fold_id} at df floor {df_floor}; "
            f"this bundle holds floors {present or '[]'} for that fold"
        )

    def fold_inputs(
        self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR
    ) -> FoldInputs:
        steps = _check_horizon(horizon, self.horizons)
        fold = self.fold(steps, fold_id)
        graph = self.graph(steps, fold_id, df_floor)
        absent = [position for position in fold.train_positions if position not in self._inputs.asof_frames]
        if absent:
            raise ReadinessError(
                f"fold {fold_id} h={steps}: no as-of frame for training positions {absent}"
            )
        no_test_frame = [
            position for position in fold.test_positions
            if position not in self._inputs.asof_frames
        ]
        if no_test_frame:
            raise ReadinessError(
                f"fold {fold_id} h={steps}: no as-of frame for test positions "
                f"{no_test_frame}; the held-out origins cannot be scored without one"
            )
        no_test_history = [
            position for position in fold.test_positions
            if position not in self._inputs.cpi_histories
            or position not in self._inputs.component_histories
            or any(
                node not in self._inputs.component_histories[position]
                for node in COMPONENT_NODES
            )
        ]
        if no_test_history:
            raise ReadinessError(
                f"fold {fold_id} h={steps}: no complete CPI/component history for test "
                f"positions {no_test_history}; the held-out rows cannot be built without one"
            )
        table = self.labels(steps, fold)
        scoring = self.scoring_labels(steps, fold)
        cpi = table.labels[:, 0].to(torch.float64).numpy()
        held_out = scoring.labels[:, 0].to(torch.float64).numpy()
        # A fold whose held-out origins all fall past ``label_bound`` has no realised
        # CPI label and cannot be scored.  It is served anyway, with the NaN scoring
        # column intact, because PR-3.14's trim — not this provider — decides what is
        # scored: the engine fits every fold its rounds name and skips a fold the
        # membership does not, so refusing the inputs here would abort the run on a
        # fold the engine intends to fit and then discard (D-092's 960 fitted, 912
        # scored).  ``build_joint_test_rows`` reads this column for finiteness only,
        # so no value here reaches a feature or a label.
        panels = self._fold_panels(fold, steps)
        return FoldInputs(
            fold=fold,
            horizon=steps,
            lag_months=self._inputs.lag_months,
            panels=panels,
            cpi_histories=self._inputs.cpi_histories,
            component_histories=self._inputs.component_histories,
            labels=tuple(float(value) for value in cpi),
            scoring_labels=tuple(float(value) for value in held_out),
            label_known_at=self._inputs.label_known_at,
            targets=table.labels,
            fit_mask=table.fit_mask,
            node_present=self._node_presence(fold, steps, panels),
            target_nodes=self._inputs.target_nodes,
            graph=graph,
        )


def canonical_provider(inputs: CanonicalInputs | None = None) -> DataProvider:
    """The real provider for canonical inputs, or a refusal naming what is missing.

    There is no in-``src`` source for those inputs, so a call with no argument
    cannot succeed.  It raises instead of returning an empty provider: a
    provider that silently produces no data is the failure mode the build plan
    forbids.
    """
    if inputs is None:
        raise ReadinessError(
            "canonical data and fold inputs are unavailable: " + "; ".join(CANONICAL_PREREQUISITES)
        )
    return RealDataProvider(inputs)


def provider_readiness(inputs: CanonicalInputs | None) -> Readiness:
    """Whether a real provider can be built now, with every blocking reason stated."""
    if inputs is None:
        return Readiness(state="blocked", reasons=CANONICAL_PREREQUISITES)
    reasons: list[str] = []
    for horizon, folds in inputs.folds.items():
        for fold in folds:
            missing_floors = [
                floor
                for floor in DF_FLOORS
                if (horizon, fold.fold_id, floor) not in inputs.graphs
            ]
            if missing_floors:
                reasons.append(
                    f"h={horizon} fold {fold.fold_id} has no df-floor graph at "
                    f"floors {missing_floors}"
                )
            absent = [position for position in fold.train_positions if position not in inputs.asof_frames]
            if absent:
                reasons.append(
                    f"h={horizon} fold {fold.fold_id} has no as-of frame at positions {absent}"
                )
            absent_test = [
                position for position in fold.test_positions if position not in inputs.asof_frames
            ]
            if absent_test:
                reasons.append(
                    f"h={horizon} fold {fold.fold_id} has no as-of frame at test positions "
                    f"{absent_test}"
                )
            absent_history = [
                position for position in fold.test_positions
                if position not in inputs.cpi_histories
                or position not in inputs.component_histories
                or any(
                    node not in inputs.component_histories[position]
                    for node in COMPONENT_NODES
                )
            ]
            if absent_history:
                reasons.append(
                    f"h={horizon} fold {fold.fold_id} has no complete test-origin history at "
                    f"positions {absent_history}"
                )
    if reasons:
        return Readiness(state="blocked", reasons=tuple(reasons))
    return Readiness(state="ready")


#: The synthetic node order: CPI first, then the three Route-A components, then
#: two rate nodes that exist only to give the label table a non-log-class column.
SYNTHETIC_NODES: Final[tuple[str, ...]] = (
    "CPIAUCNS",
    "CPILFENS",
    "CPIUFDNS",
    "CPIENGNS",
    "PAYNSA",
    "UNRATE",
)
#: Nodes whose level representation is a log (D.1: "log for the log-class series").
SYNTHETIC_LOG_NODES: Final[frozenset[str]] = frozenset(
    {"CPIAUCNS", "CPILFENS", "CPIUFDNS", "CPIENGNS"}
)


def _synthetic_graph(df_floor: int = INITIAL_DF_FLOOR) -> FoldGraph:
    """A fixed chain over the synthetic nodes, recorded at ``df_floor``.

    The structure is the same at every floor on purpose: the synthetic bundle
    exists to exercise the contract, and what matters is that three distinct
    floors are present and each is recorded with its own floor.
    """
    nodes = len(SYNTHETIC_NODES)
    sources = list(range(nodes))
    targets = [(node + 1) % nodes for node in range(nodes)]
    return FoldGraph(
        edge_index=torch.tensor([sources, targets], dtype=torch.int64),
        edge_type=torch.zeros(nodes, dtype=torch.int64),
        df_floor=df_floor,
    )


def _synthetic_fold(
    month_ends: tuple[pd.Timestamp, ...],
    horizon: int,
    train_months: int,
    *,
    fold_id: int = 0,
    step_months: int = 0,
) -> FoldWindow:
    """One synthetic validation fold; ``step_months`` moves a later fold's windows on.

    A second fold exists so the per-fold scaler can be tested: two folds whose
    training windows differ must be scaled differently (D-044), and a single
    fold cannot show that.
    """
    embargo = max(3, horizon - 1)
    start = train_months + fold_id * step_months
    train = tuple(range(start))
    purge = tuple(range(start, start + horizon))
    after_purge = start + horizon
    embargo_positions = tuple(range(after_purge, after_purge + embargo))
    test_start = after_purge + embargo
    return FoldWindow(
        train_positions=train,
        validation_positions=(),
        test_positions=tuple(range(test_start, test_start + 6)),
        purge_positions=purge,
        embargo_positions=embargo_positions,
        month_ends=month_ends,
        policy_identity=hashlib.sha256(
            f"synthetic-provider h={horizon} fold={fold_id}".encode()
        ).hexdigest(),
        fold_id=fold_id,
    )


class SyntheticProvider:
    """A tiny synthetic provider, for tests only.  It is not the adopted data path.

    It manufactures a :class:`CanonicalInputs` bundle and delegates to
    :class:`RealDataProvider`, so the synthetic and real paths share one
    assembly: the arithmetic under test is the arithmetic that will run.  The
    series are exponential random walks with a fixed seed and no vintage
    structure — clearly labelled as synthetic, never a claim about the data.
    """

    def __init__(
        self,
        *,
        periods: int = 84,
        train_months: int = 36,
        seed: int = 0,
        horizons: Sequence[int] = (1,),
        seasonal_nodes: Sequence[str] = ("CPIAUCNS", "CPILFENS", "CPIUFDNS", "CPIENGNS"),
        proxy_nodes: Sequence[str] = (),
        folds_per_horizon: int = 1,
        fold_step_months: int = 6,
    ) -> None:
        if type(periods) is not int or periods < 24:
            raise ReadinessError("periods must be an integer of at least 24 months")
        if type(train_months) is not int or train_months < 13:
            raise ReadinessError("train_months must be an integer of at least 13")
        if any(horizon not in AR_HORIZONS for horizon in horizons):
            raise ReadinessError(f"horizons must come from {AR_HORIZONS}")
        if type(folds_per_horizon) is not int or folds_per_horizon < 1:
            raise ReadinessError("folds_per_horizon must be a positive integer")
        if type(fold_step_months) is not int or fold_step_months < 1:
            raise ReadinessError("fold_step_months must be a positive integer")
        if folds_per_horizon > FIRST_TEST_FOLD_ID:
            raise ReadinessError(
                f"folds_per_horizon must stay below the test period boundary "
                f"{FIRST_TEST_FOLD_ID}"
            )
        months = pd.period_range("2000-01", periods=periods, freq="M")
        ends = pd.date_range("2000-01-31", periods=periods, freq="ME")
        month_ends = tuple(pd.Timestamp(value) for value in ends)
        folds = {
            horizon: tuple(
                _synthetic_fold(
                    month_ends,
                    horizon,
                    train_months,
                    fold_id=fold_id,
                    step_months=fold_step_months,
                )
                for fold_id in range(folds_per_horizon)
            )
            for horizon in horizons
        }
        for fold_set in folds.values():
            last = fold_set[-1]
            if last.test_positions[-1] >= periods:
                raise ReadinessError(
                    "periods is too short for folds_per_horizon at "
                    f"fold_step_months {fold_step_months}"
                )
        levels = self._series(months, seed)
        representation = levels.copy()
        for node in SYNTHETIC_LOG_NODES & set(levels.columns):
            representation[node] = np.log(levels[node])
        # Unscaled as-of frames, one per grid position: the fold's own scaler is
        # fitted by ``RealDataProvider`` from the frame at its first test origin,
        # so the synthetic path exercises the same D-044 arithmetic as the real one.
        asof_frames = {}
        for position in range(periods):
            asof = levels.copy()
            asof.loc[months[position] + 1:] = np.nan
            asof_frames[position] = asof
        self._horizons = tuple(horizons)
        self._node_ids = SYNTHETIC_NODES
        self._target_nodes = tuple(range(len(SYNTHETIC_NODES)))
        proxied = tuple(proxy_nodes)
        self._inputs = CanonicalInputs(
            folds=folds,
            asof_frames=asof_frames,
            cpi_histories={
                position: levels["CPIAUCNS"].loc[: months[position]]
                for position in range(periods)
            },
            component_histories={
                position: {
                    node: levels[node].loc[: months[position]] for node in COMPONENT_NODES
                }
                for position in range(periods)
            },
            levels=representation,
            node_ids=SYNTHETIC_NODES,
            seasonal_nodes=tuple(seasonal_nodes),
            target_nodes=self._target_nodes,
            lag_months=1,
            label_known_at=tuple(
                pd.Timestamp(value) + pd.offsets.MonthEnd(2) for value in month_ends
            ),
            graphs={
                (horizon, fold.fold_id, floor): _synthetic_graph(floor)
                for horizon, fold_set in folds.items()
                for fold in fold_set
                for floor in DF_FLOORS
            },
            proxy_nodes=proxied,
            # The synthetic bundle has no vintage structure, so the oldest vintage is
            # the representation itself and the first vintage is the last month.
            proxy_first_vintage=(
                {node: month_ends[-1] for node in proxied} if proxied else None
            ),
            proxy_oldest_levels=(
                representation.loc[:, list(proxied)] if proxied else None
            ),
        )
        self._provider = RealDataProvider(self._inputs)

    @staticmethod
    def _series(months: pd.PeriodIndex, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        drifts = {"CPIAUCNS": 0.0022, "CPILFENS": 0.0020, "CPIUFDNS": 0.0028,
                  "CPIENGNS": 0.0016, "PAYNSA": 0.0025, "UNRATE": -0.0005}
        noise = {"CPIAUCNS": 0.0018, "CPILFENS": 0.0013, "CPIUFDNS": 0.0026,
                 "CPIENGNS": 0.0080, "PAYNSA": 0.0040, "UNRATE": 0.0300}
        base = {"CPIAUCNS": 127.0, "CPILFENS": 130.0, "CPIUFDNS": 131.0,
                "CPIENGNS": 97.0, "PAYNSA": 3.0e4, "UNRATE": 5.5}
        columns: dict[str, NDArray[np.float64]] = {}
        for node in SYNTHETIC_NODES:
            steps = drifts[node] + noise[node] * rng.standard_normal(len(months))
            columns[node] = base[node] * np.exp(np.cumsum(steps))
        return pd.DataFrame(columns, index=months)

    @property
    def canonical_inputs(self) -> CanonicalInputs:
        """The manufactured bundle, so a test can drive ``RealDataProvider`` directly."""
        return self._inputs

    @property
    def horizons(self) -> tuple[int, ...]:
        return self._horizons

    @property
    def node_ids(self) -> tuple[str, ...]:
        return self._node_ids

    @property
    def target_nodes(self) -> tuple[int, ...]:
        return self._target_nodes

    def fold_ids(self, horizon: int) -> tuple[int, ...]:
        return self._provider.fold_ids(horizon)

    def fold(self, horizon: int, fold_id: int) -> FoldWindow:
        return self._provider.fold(horizon, fold_id)

    def graph(
        self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR
    ) -> FoldGraph:
        return self._provider.graph(horizon, fold_id, df_floor)

    def fold_inputs(
        self, horizon: int, fold_id: int, df_floor: int = INITIAL_DF_FLOOR
    ) -> FoldInputs:
        return self._provider.fold_inputs(horizon, fold_id, df_floor)
