"""DU-015 power screen: p = 3, two BH thresholds, a 240-month test window.

The original Arm 1 screen stays the default. This module is the new screen
beside it. It reuses ``tuning.graph``'s definition loader with ``GRANGER_P = 3``
overridden in a private namespace, builds the width-11 design itself (it does
not call ``pair_design``, ``primary_reference`` or the fixed-b functions), and
types surviving edges as relation 0 (q = 0.05) or relation 1 (q = 0.10 only).

Validation passes the model fold, so the rows are that fold's ``granger_rows``.
The test launcher passes a screen fold whose training block starts 240 months
before ``test_start`` and stops at the model ``train_end``. Purge and embargo
sit in that gap and are not training rows, so the block is shorter than 240.
Rows then stop at the same last label-eligible origin.
``rolling_window_years`` stays 10; 20 is still refused by ``TimingPolicy``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Final, Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import f as f_dist, ncf

from ..experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from ..model.edges import RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO, EdgeIndex
from ..model.wild_bootstrap import dependent_wild_hac_pvalue, wild_hc3_pvalue
from ..timing import FoldWindow
from .controls import combine_typed_edge_index, digest_of_graph
from .graph import (
    DefinitionBlock,
    GraphDefinitions,
    PairFamilyInputs,
    RawPairCache,
    _table_digest,
    build_namespace,
    extract_definition_source,
    filter_family,
)
from .protocol import HORIZONS
from .registry import DF_FLOORS

__all__: tuple[str, ...] = (
    "POWER_LAG_COUNT",
    "POWER_CAUSE_COLS",
    "POWER_DESIGN_WIDTH",
    "POWER_SCREEN_MONTHS",
    "POWER_BH_Q",
    "POWER_BH_Q_RELAXED",
    "POWER_REFERENCE_H1",
    "POWER_REFERENCE_LONG",
    "POWER_MDE_ALPHA",
    "POWER_MDE_POWER",
    "POWER_MDE_CEILING",
    "POWER_FAMILY_SIZE",
    "POWER_SCREEN_POLICY",
    "HAC_NUMPY_BLOCK",
    "TypedEdge",
    "PowerGraphRecord",
    "FeasibilityReport",
    "power_reference",
    "power_namespace",
    "power_screen_fold",
    "run_power_family",
    "build_power_raw_pairs",
    "select_power_family",
    "build_power_graph",
    "build_power_graphs_for_floors",
    "feasibility_mde",
    "feasibility_gate",
)

POWER_LAG_COUNT: Final = 3
POWER_CAUSE_COLS: Final[tuple[int, ...]] = (4, 5, 6)
POWER_DESIGN_WIDTH: Final = 11
POWER_SCREEN_MONTHS: Final = 240
POWER_BH_Q: Final = 0.05
POWER_BH_Q_RELAXED: Final = 0.10
POWER_REFERENCE_H1: Final = "wild_bootstrap_hc3"
POWER_REFERENCE_LONG: Final = "dependent_wild_bootstrap_hac"
POWER_MDE_ALPHA: Final = 0.05
POWER_MDE_POWER: Final = 0.80
POWER_MDE_CEILING: Final = 0.10
POWER_FAMILY_SIZE: Final = 860
POWER_SCREEN_POLICY: Final = "abacus-power-screen-fold-v1"

#: Not in ``GRAPH_BLOCK_MARKERS``: the original screen never calls it. The power
#: namespace loads it so unit tests can compare the bootstrap statistic with the
#: pinned helper under ``GRANGER_P = 3``.
HAC_NUMPY_BLOCK: Final = DefinitionBlock(
    "function", "hac_wald_numpy", "def hac_wald_numpy(y, X, cause_cols, L):",
)

_POWER_BINDINGS: dict[tuple[str, str, int], dict[str, object]] = {}

Array = NDArray[np.float64]


class _LoadedCallable(Protocol):
    def __call__(self, *args: object) -> object: ...


def _require_floor(floor: int) -> None:
    if isinstance(floor, bool) or not isinstance(floor, int):
        raise ContractViolation("df floor must be an integer")
    if floor not in DF_FLOORS:
        raise ContractViolation(f"df floor must be one of the approved floors {DF_FLOORS}")


def power_reference(horizon: int) -> str:
    """The bootstrap named on a power-screen family row."""
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ContractViolation(f"horizon must be one of {HORIZONS}")
    return POWER_REFERENCE_H1 if horizon == 1 else POWER_REFERENCE_LONG


def power_namespace(definitions: GraphDefinitions, floor: int) -> dict[str, object]:
    """The pinned helpers with ``GRANGER_P = 3`` and cause columns 4–6.

    ``GRAPH_BLOCK_MARKERS`` is unchanged. ``hac_wald_numpy`` is extracted as an
    extra block and ``GRANGER_P`` / ``_CAUSE_COLS`` are overridden after exec,
    so ``hac_wald_statsmodels``, ``hac_wald_numpy`` and ``ols_f_test`` accept
    three cause columns and report the Wald as ``3 · stat``.
    """
    _require_floor(floor)
    key = (str(definitions.export_path), definitions.export_digest, floor)
    cached = _POWER_BINDINGS.get(key)
    if cached is not None:
        return cached
    extra = extract_definition_source(
        definitions.export_path.read_text(encoding="utf-8"),
        (HAC_NUMPY_BLOCK,),
        filename=str(definitions.export_path),
    )
    namespace = build_namespace((*definitions.sources, *extra), floor=floor)
    namespace["GRANGER_P"] = POWER_LAG_COUNT
    namespace["_CAUSE_COLS"] = POWER_CAUSE_COLS
    _POWER_BINDINGS[key] = namespace
    return namespace


def _function(namespace: Mapping[str, object], name: str) -> _LoadedCallable:
    if name not in namespace:
        raise ContractViolation(f"{name!r} was not loaded into the power-screen namespace")
    return cast(_LoadedCallable, namespace[name])


def power_screen_fold(model_fold: FoldWindow) -> FoldWindow:
    """The test-screen fold: from 240 months before ``test_start`` through ``train_end``.

    Purge and embargo sit between ``train_end`` and ``test_start`` and are not
    training rows, so the training block is shorter than 240 by that gap.
    Those positions, the test positions, the month grid and ``fold_id`` stay
    the model fold's. ``policy_identity`` is a new SHA-256, so the screen fold
    is not the model fold. ``EdgeSet`` then checks the estimation window
    against this fold, not the 10-year one.
    """
    if not isinstance(model_fold, FoldWindow):
        raise ContractViolation("model_fold must be a FoldWindow")
    test_start_pos = int(model_fold.test_positions[0])
    start = test_start_pos - POWER_SCREEN_MONTHS
    if start < 0:
        raise ContractViolation(
            f"fold {model_fold.fold_id}: test_start position {test_start_pos} "
            f"has no {POWER_SCREEN_MONTHS}-month history on this grid"
        )
    train_end_pos = int(model_fold.train_positions[-1])
    train_positions = tuple(range(start, train_end_pos + 1))
    payload = (
        f"{POWER_SCREEN_POLICY}|{model_fold.policy_identity}|"
        f"{POWER_SCREEN_MONTHS}|{model_fold.fold_id}|{test_start_pos}|{train_end_pos}"
    )
    identity = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return FoldWindow(
        train_positions=train_positions,
        validation_positions=model_fold.validation_positions,
        test_positions=model_fold.test_positions,
        purge_positions=model_fold.purge_positions,
        embargo_positions=model_fold.embargo_positions,
        month_ends=model_fold.month_ends,
        policy_identity=identity,
        fold_id=model_fold.fold_id,
    )


def _as_frame(values: object, name: str) -> pd.DataFrame:
    index = getattr(values, "index", None)
    array = np.asarray(values, dtype=float)
    if index is None:
        return pd.DataFrame({name: array})
    return pd.DataFrame({name: array}, index=index)


def _power_design(
    d_y: object,
    z_x: object,
    horizon: int,
    rows: pd.PeriodIndex,
    scale: float,
    namespace: Mapping[str, object],
) -> tuple[Array, Array, pd.PeriodIndex]:
    """Intercept, own shifts 0–2, cause shifts 0–2, Fourier-2. Width 11."""
    own_frame = _as_frame(d_y, "y")
    cause_frame = _as_frame(z_x, "x")
    index = pd.PeriodIndex(rows, freq="M")
    dependent = _function(namespace, "horizon_dependent")(own_frame["y"], horizon, scale)
    y = np.asarray(_as_frame(dependent, "y").reindex(index)["y"].to_numpy(dtype=float), dtype=np.float64)
    own = [
        np.asarray(own_frame["y"].shift(lag).reindex(index).to_numpy(dtype=float), dtype=np.float64)
        for lag in range(POWER_LAG_COUNT)
    ]
    cause = [
        np.asarray(cause_frame["x"].shift(lag).reindex(index).to_numpy(dtype=float), dtype=np.float64)
        for lag in range(POWER_LAG_COUNT)
    ]
    fourier = np.asarray(_function(namespace, "fourier2")(index), dtype=float)
    design = np.column_stack([np.ones(len(index)), *own, *cause, fourier])
    if design.shape[1] != POWER_DESIGN_WIDTH:
        raise AssertionError(f"power design width is not {POWER_DESIGN_WIDTH}")
    finite = np.isfinite(y) & np.isfinite(design).all(axis=1)
    kept = index[finite]
    return (
        np.asarray(y[finite], dtype=np.float64),
        np.asarray(design[finite], dtype=np.float64),
        pd.PeriodIndex(kept, freq="M"),
    )


def _blank_row(
    fold_id: int, horizon: int, cause: str, effect: str, status: str, reference: str,
) -> dict[str, object]:
    return {
        "fold_id": fold_id,
        "h": horizon,
        "cause": cause,
        "effect": effect,
        "status": status,
        "n_obs": np.nan,
        "df_resid": np.nan,
        "reference": reference,
        "stat_primary": np.nan,
        "p_raw": np.nan,
        "stat": np.nan,
        "wald": np.nan,
        "p_F": np.nan,
        "stat_ols": np.nan,
        "p_ols": np.nan,
    }


def run_power_family(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
) -> pd.DataFrame:
    """One (fold, horizon) family at ``p = 3``. Same columns as ``run_granger_family``.

    ``h = 1`` calls ``wild_hc3_pvalue``. ``h > 1`` calls
    ``dependent_wild_hac_pvalue``. ``hac_wald_statsmodels`` and ``ols_f_test``
    still fill ``p_F`` and ``p_ols``. The design is built here; ``pair_design``
    is not called.
    """
    _require_floor(floor)
    namespace = power_namespace(definitions, floor)
    fold = inputs.fold
    horizon = inputs.horizon
    rows = pd.PeriodIndex(
        cast("pd.PeriodIndex", _function(namespace, "granger_rows")(fold, horizon)),
        freq="M",
    )
    bound = last_label_eligible_origin(fold, horizon).to_period("M")
    if len(rows) and rows[-1] > bound:
        raise ContractViolation(
            f"fold {fold.fold_id}: power-screen rows pass the last label-eligible origin"
        )
    admissible, excluded = cast(
        tuple[Sequence[Sequence[str]], Sequence[Sequence[str]]],
        _function(namespace, "candidate_pairs")(
            list(inputs.nodes), [tuple(pair) for pair in inputs.overlap_pairs],
        ),
    )
    reference = power_reference(horizon)
    bandwidth = int(cast(int, _function(namespace, "nw_bandwidth")(horizon)))
    records: list[dict[str, object]] = []
    for cause, effect in excluded:
        records.append(
            _blank_row(fold.fold_id, horizon, str(cause), str(effect), "overlap", reference)
        )
    min_df = int(cast(int, namespace["MIN_DF_RESID"]))
    for cause, effect in admissible:
        cause_id, effect_id = str(cause), str(effect)
        scale = 1200.0 if inputs.cpi_id is not None and effect_id == inputs.cpi_id else 1.0
        y, design, _kept = _power_design(
            inputs.changes[effect_id],
            inputs.standardized[cause_id],
            horizon,
            rows,
            scale,
            namespace,
        )
        n_obs, n_cols = int(design.shape[0]), int(design.shape[1])
        df_resid = n_obs - n_cols
        if df_resid < min_df:
            row = _blank_row(
                fold.fold_id, horizon, cause_id, effect_id, "insufficient_df", reference,
            )
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        if int(np.linalg.matrix_rank(design)) < n_cols:
            row = _blank_row(
                fold.fold_id, horizon, cause_id, effect_id, "rank_deficient", reference,
            )
            row["n_obs"] = n_obs
            row["df_resid"] = df_resid
            records.append(row)
            continue
        hac = cast(
            Mapping[str, object],
            _function(namespace, "hac_wald_statsmodels")(y, design, POWER_CAUSE_COLS, bandwidth),
        )
        ols = cast(
            Mapping[str, object],
            _function(namespace, "ols_f_test")(y, design, POWER_CAUSE_COLS),
        )
        key = f"{fold.fold_id}|{horizon}|{cause_id}|{effect_id}"
        if horizon == 1:
            stat_primary, p_raw = wild_hc3_pvalue(y, design, POWER_CAUSE_COLS, key)
        else:
            stat_primary, p_raw = dependent_wild_hac_pvalue(
                y, design, POWER_CAUSE_COLS, key, horizon=horizon,
            )
        records.append(
            {
                "fold_id": fold.fold_id,
                "h": horizon,
                "cause": cause_id,
                "effect": effect_id,
                "status": "tested",
                "n_obs": hac["n_obs"],
                "df_resid": hac["df_resid"],
                "reference": reference,
                "stat_primary": stat_primary,
                "p_raw": p_raw,
                "stat": hac["stat"],
                "wald": hac["wald"],
                "p_F": hac["p_F"],
                "stat_ols": ols["stat_ols"],
                "p_ols": ols["p_ols"],
            }
        )
    table = pd.DataFrame.from_records(records)
    if table.empty:
        return table
    return table.sort_values(["cause", "effect"], kind="mergesort").reset_index(drop=True)


def build_power_raw_pairs(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int | None = None,
) -> RawPairCache:
    """Test every pair the most permissive approved floor admits, on the power screen."""
    cache_floor = min(DF_FLOORS) if floor is None else floor
    _require_floor(cache_floor)
    table = run_power_family(inputs, definitions, floor=cache_floor)
    reference = (
        str(table["reference"].iloc[0]) if len(table) else power_reference(inputs.horizon)
    )
    namespace = power_namespace(definitions, cache_floor)
    rows = _function(namespace, "granger_rows")(inputs.fold, inputs.horizon)
    return RawPairCache(
        floor=cache_floor,
        fold_id=inputs.fold.fold_id,
        horizon=inputs.horizon,
        reference=reference,
        row_count=len(cast(Sequence[object], rows)),
        table=table,
        digest=_table_digest(table),
    )


@dataclass(frozen=True, slots=True)
class TypedEdge:
    """One directed pair with the DU-015 relation integer."""

    source: str
    target: str
    relation: int

    @property
    def pair(self) -> tuple[str, str]:
        return (self.source, self.target)


@dataclass(frozen=True, slots=True)
class PowerGraphRecord:
    """One ``(fold, horizon, floor)`` power-screen graph, with typed edges."""

    floor: int
    fold_id: int
    horizon: int
    reference: str
    row_count: int
    node_set: tuple[str, ...]
    tested: tuple[tuple[str, str], ...]
    family_size: int
    relation_0: tuple[tuple[str, str], ...]
    relation_1: tuple[tuple[str, str], ...]
    fallback: bool
    estimator: str
    lag_order: int
    n_obs: tuple[int, ...]
    edge_index: EdgeIndex
    candidate_digest: str
    raw_digest: str
    final_digest: str

    @property
    def final_edges(self) -> tuple[TypedEdge, ...]:
        return tuple(
            TypedEdge(source, target, RELATION_MACRO_TO_MACRO)
            for source, target in self.relation_0
        ) + tuple(
            TypedEdge(source, target, RELATION_MACRO_TO_CORPORATE)
            for source, target in self.relation_1
        )

    @property
    def final_edges_digest(self) -> str:
        return self.final_digest

    @property
    def record_digest(self) -> str:
        payload = {
            "floor": self.floor,
            "fold_id": self.fold_id,
            "horizon": self.horizon,
            "relation_0": [list(edge) for edge in self.relation_0],
            "relation_1": [list(edge) for edge in self.relation_1],
            "fallback": self.fallback,
            "candidate_digest": self.candidate_digest,
            "raw_digest": self.raw_digest,
            "final_digest": self.final_digest,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _edgeset_template(
    inputs: PairFamilyInputs, *, estimator: str, lag_order: int, edges: Sequence[tuple[str, str]],
) -> EdgeSet:
    return EdgeSet(
        fold=inputs.fold,
        edges=tuple(edges),
        estimator=estimator,
        arm="arm1",
        lag_order=lag_order,
        estimation_start=inputs.fold.train_start,
        estimation_end=last_label_eligible_origin(inputs.fold, inputs.horizon),
        horizon=inputs.horizon,
        excluded_pairs=frozenset(
            (str(pair[0]), str(pair[1])) for pair in inputs.overlap_pairs
        ),
    )


def _digest_index(index: EdgeIndex) -> str:
    return digest_of_graph(index.edge_index, index.edge_type, index.node_ids)


def select_power_family(
    table: pd.DataFrame,
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
) -> PowerGraphRecord:
    """Filter to ``floor``, BH at 0.05 and 0.10, type edges, fall back only if both empty."""
    _require_floor(floor)
    family = filter_family(table, floor)
    namespace = power_namespace(definitions, floor)
    tested_rows = family.loc[family["status"] == "tested"].sort_values(
        ["cause", "effect"], kind="mergesort",
    )
    tested = tuple(
        (str(row.cause), str(row.effect)) for row in tested_rows.itertuples(index=False)
    )
    p_values = [float(value) for value in tested_rows["p_raw"].to_numpy(dtype=float)]
    bh_select = _function(namespace, "bh_select")
    reject_05, _adj_05 = cast(
        tuple[Sequence[bool], Sequence[float]], bh_select(list(p_values), POWER_BH_Q),
    ) if p_values else ((), ())
    reject_10, _adj_10 = cast(
        tuple[Sequence[bool], Sequence[float]], bh_select(list(p_values), POWER_BH_Q_RELAXED),
    ) if p_values else ((), ())
    relation_0: list[tuple[str, str]] = []
    relation_1: list[tuple[str, str]] = []
    for row, keep_05, keep_10 in zip(
        tested_rows.itertuples(index=False), reject_05, reject_10, strict=True,
    ):
        pair = (str(row.cause), str(row.effect))
        if keep_05:
            relation_0.append(pair)
        elif keep_10:
            relation_1.append(pair)
    fallback = False
    estimator = "granger"
    lag_order = POWER_LAG_COUNT
    if not relation_0 and not relation_1:
        fallback_edgeset = _function(namespace, "fallback_edgeset")
        edgeset, _record = cast(
            tuple[EdgeSet, Mapping[str, object]],
            fallback_edgeset(
                inputs.standardized,
                inputs.fold,
                inputs.horizon,
                list(inputs.nodes),
                [tuple(pair) for pair in inputs.overlap_pairs],
            ),
        )
        relation_0 = [(str(source), str(target)) for source, target in edgeset.edges]
        fallback = True
        estimator = str(edgeset.estimator)
        lag_order = int(edgeset.lag_order)

    all_pairs = tuple(relation_0) + tuple(relation_1)
    template = _edgeset_template(
        inputs, estimator=estimator, lag_order=lag_order, edges=all_pairs,
    )
    empty = combine_typed_edge_index({}, template, inputs.nodes)
    candidate = combine_typed_edge_index(
        {
            RELATION_MACRO_TO_MACRO: tuple(relation_0) if not fallback else (),
            RELATION_MACRO_TO_CORPORATE: tuple(relation_1),
        },
        template,
        inputs.nodes,
    )
    raw = candidate
    final = combine_typed_edge_index(
        {
            RELATION_MACRO_TO_MACRO: tuple(relation_0),
            RELATION_MACRO_TO_CORPORATE: tuple(relation_1),
        },
        template,
        inputs.nodes,
    )
    n_obs_values = tested_rows["n_obs"].to_numpy(dtype=float) if len(tested_rows) else np.array([])
    tested_n_obs = tuple(int(value) for value in n_obs_values if np.isfinite(value))
    rows = _function(namespace, "granger_rows")(inputs.fold, inputs.horizon)
    reference = (
        str(family["reference"].iloc[0]) if len(family) else power_reference(inputs.horizon)
    )
    return PowerGraphRecord(
        floor=floor,
        fold_id=inputs.fold.fold_id,
        horizon=inputs.horizon,
        reference=reference,
        row_count=len(cast(Sequence[object], rows)),
        node_set=tuple(inputs.nodes),
        tested=tested,
        family_size=len(tested),
        relation_0=tuple(relation_0),
        relation_1=tuple(relation_1),
        fallback=fallback,
        estimator=estimator,
        lag_order=lag_order,
        n_obs=tested_n_obs,
        edge_index=final,
        candidate_digest=_digest_index(candidate if not fallback else empty),
        raw_digest=_digest_index(raw if not fallback else empty),
        final_digest=_digest_index(final),
    )


def build_power_graph(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
) -> PowerGraphRecord:
    """Build one ``(fold, horizon, floor)`` power-screen graph."""
    cache = build_power_raw_pairs(inputs, definitions, floor=floor)
    return select_power_family(cache.table, inputs, definitions, floor=floor)


def build_power_graphs_for_floors(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floors: Sequence[int] = DF_FLOORS,
) -> tuple[PowerGraphRecord, ...]:
    """Test once at the permissive floor, filter for each requested floor."""
    requested = tuple(floors)
    for floor in requested:
        _require_floor(floor)
    cache = build_power_raw_pairs(inputs, definitions)
    return tuple(
        select_power_family(cache.table, inputs, definitions, floor=floor) for floor in requested
    )


@dataclass(frozen=True, slots=True)
class FeasibilityReport:
    """DU-015's pre-pvalue gate on a horizon's per-fold ``n_obs``."""

    n_obs: tuple[int, ...]
    mde: tuple[float, ...]
    median_mde: float
    lone_edge_mde: tuple[float, ...]
    median_lone_edge_mde: float
    mde_ceiling: float
    lone_edge_alpha: float
    runs: bool


def feasibility_mde(
    n_obs: int,
    *,
    alpha: float = POWER_MDE_ALPHA,
    power: float = POWER_MDE_POWER,
    restrictions: int = POWER_LAG_COUNT,
    design_width: int = POWER_DESIGN_WIDTH,
) -> float:
    """Minimum detectable partial R² under noncentral ``F(3, n − 11)``.

    Noncentrality is ``f² · n_obs`` with ``f² = R² / (1 − R²)``, the convention
    that reproduces DU-015's figures (about 0.05 at 240 rows, 0.107–0.116 at
    ``q/m``).
    """
    if type(n_obs) is not int or n_obs <= design_width:
        raise ContractViolation("n_obs must exceed the design width")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise ContractViolation("alpha and power must lie in (0, 1)")
    nu = n_obs - design_width
    critical = float(f_dist.ppf(1.0 - alpha, restrictions, nu))

    def achieved(partial_r2: float) -> float:
        f2 = partial_r2 / (1.0 - partial_r2)
        nc = f2 * float(n_obs)
        return 1.0 - float(ncf.cdf(critical, restrictions, nu, nc))

    lo, hi = 1e-12, 0.999999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if achieved(mid) < power:
            lo = mid
        else:
            hi = mid
    return float(hi)


def power_screen_n_obs(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
) -> int:
    """Smallest tested-pair design-row count for one fold, before any p-value.

    The feasibility gate reads this minimum so the MDE gate is conservative
    when series start dates or transform depths give admissible pairs
    different row counts; every tested pair in ``build_power_graph`` then has
    at least this many rows.
    """
    _require_floor(floor)
    namespace = power_namespace(definitions, floor)
    fold = inputs.fold
    horizon = inputs.horizon
    rows = pd.PeriodIndex(
        cast("pd.PeriodIndex", _function(namespace, "granger_rows")(fold, horizon)),
        freq="M",
    )
    admissible, _excluded = cast(
        tuple[Sequence[Sequence[str]], Sequence[Sequence[str]]],
        _function(namespace, "candidate_pairs")(
            list(inputs.nodes), [tuple(pair) for pair in inputs.overlap_pairs],
        ),
    )
    counts: set[int] = set()
    min_df = int(cast(int, namespace["MIN_DF_RESID"]))
    for cause, effect in admissible:
        cause_id, effect_id = str(cause), str(effect)
        scale = 1200.0 if inputs.cpi_id is not None and effect_id == inputs.cpi_id else 1.0
        _y, design, _kept = _power_design(
            inputs.changes[effect_id],
            inputs.standardized[cause_id],
            horizon,
            rows,
            scale,
            namespace,
        )
        n_obs, n_cols = int(design.shape[0]), int(design.shape[1])
        if n_obs - n_cols >= min_df:
            counts.add(n_obs)
    if not counts:
        raise ContractViolation(
            f"fold {fold.fold_id} horizon {horizon} has no admissible pair clearing floor {floor}"
        )
    return min(counts)


def feasibility_gate(
    n_obs_by_fold: Sequence[int],
    *,
    mde_ceiling: float = POWER_MDE_CEILING,
    family_size: int = POWER_FAMILY_SIZE,
    relaxed_q: float = POWER_BH_Q_RELAXED,
) -> FeasibilityReport:
    """Median-fold MDE against 0.10; the ``q/m`` MDE is reported and does not gate."""
    if not n_obs_by_fold:
        raise ContractViolation("feasibility_gate needs at least one fold n_obs")
    obs = tuple(int(value) for value in n_obs_by_fold)
    mde = tuple(feasibility_mde(value) for value in obs)
    lone_alpha = relaxed_q / family_size
    lone = tuple(feasibility_mde(value, alpha=lone_alpha) for value in obs)
    median = float(np.median(np.asarray(mde, dtype=float)))
    median_lone = float(np.median(np.asarray(lone, dtype=float)))
    return FeasibilityReport(
        n_obs=obs,
        mde=mde,
        median_mde=median,
        lone_edge_mde=lone,
        median_lone_edge_mde=median_lone,
        mde_ceiling=mde_ceiling,
        lone_edge_alpha=lone_alpha,
        runs=median < mde_ceiling,
    )


