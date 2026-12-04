"""Task 6a.1.2: the df-only graph adapter over the Arm 1 graph in ``abacus_core.arm1_graph``.

Why this module is an adapter and not an estimator
--------------------------------------------------
The canonical Granger/BH/fallback logic lives in ``abacus_core/arm1_graph.py``:
``GRANGER_P``, ``MIN_DF_RESID``, ``bh_select``, ``run_granger_family``,
``fallback_edgeset`` and ``final_arm1_graph`` are defined there, unannotated, and
the notebook uses the same text.  Build plan 4.2 therefore asks for "a small read-only
definition-loader/adapter with exact unique markers/allowlists, isolated
per-call configuration and explicit dependencies", and forbids "a wholesale
independent rewrite of all graph logic".  So this module:

* extracts *only* the named definitions it needs from that module's source, by exact
  unique marker line, and ``exec``s *only* those extracted blocks into a
  namespace this module owns;
* never imports the module, never reads a data file and never touches any
  runtime globals;
* injects the one tunable quantity — the residual-df floor — by overriding
  ``MIN_DF_RESID`` in that private namespace, so the module source itself is
  unchanged and two floors can be evaluated side by side;
* recomputes Benjamini-Hochberg on each resulting family instead of reusing
  adjusted values computed under another floor.

What it does not do
-------------------
It does not acquire data, build the 30-node panel, or produce a real graph.  The
real canonical inputs need the PR #201 quarterly fold path plus the Arm-1
representation; until those exist :func:`require_canonical_inputs` refuses with
:class:`GraphReadinessError` rather than returning a stand-in graph.

The floor is the only tuning axis
---------------------------------
Spec A.3/A.3.2 fix p = 6, Fourier order 2, BH q = 0.05, the overlap and rank
rules, the zero-survivor fallback and its independent 30-observation minimum.
``df_resid = n - (1 + 2p + 2K) = n - 17``, so floors 15/20/30 need at least
32/37/47 complete regression rows.  Lowering the floor can admit a pair *and*
enlarge the family enough to sink a previously surviving edge; the effect is not
monotonic and nothing here tries to make it so.

Caching
-------
Spec A.3.3 caches complete raw pair tests at the most permissive approved floor
and filters to a higher floor, recomputing BH afterwards.  :func:`build_raw_pairs`
produces that cache, :func:`filter_family` performs the filter and
:func:`verify_floor_equivalence` proves a filtered cache reproduces a fresh
build.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, MutableMapping, Sequence, Sized
from dataclasses import dataclass, field
import hashlib
import importlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Protocol, cast

import numpy as np
import pandas as pd

from ..experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from ..model.wild_bootstrap import wild_hc3_pvalue
from ..timing import FoldWindow
from .protocol import HORIZONS, Readiness
from .registry import (
    BH_Q,
    DF_FLOORS,
    FALLBACK_MIN_OBSERVATIONS,
    FIXED_B_DRAWS,
    FOURIER_ORDER,
    GRANGER_LAG_COUNT,
    INITIAL_DF_FLOOR,
)

__all__: tuple[str, ...] = (
    "GRAPH_RECORD_SCHEMA",
    "GRAPH_BLOCK_MARKERS",
    "GRAPH_MODULE_RELATIVE",
    "NOTEBOOK_EXPORT_RELATIVE",
    "SPEARMAN_FALLBACK_LAG",
    "CANONICAL_PREREQUISITES",
    "NotebookDefinitionError",
    "GraphReadinessError",
    "DefinitionBlock",
    "DefinitionBlockSource",
    "GraphDefinitions",
    "PairExclusion",
    "ExcludedPair",
    "PairFamilyInputs",
    "RawPairCache",
    "GraphRecord",
    "extract_definition_source",
    "build_namespace",
    "load_graph_definitions",
    "filter_family",
    "build_raw_pairs",
    "select_family",
    "build_graph",
    "build_graphs_for_floors",
    "fixedb_keys_for",
    "same_edges",
    "verify_floor_equivalence",
    "graph_readiness",
    "require_canonical_inputs",
)

#: Identifies what a record digest covers, so a later shape change is visible.
GRAPH_RECORD_SCHEMA: Final = "abacus-tuning-graph-record-v1"

#: Repo-relative path of the module whose source this adapter reads.
GRAPH_MODULE_RELATIVE: Final = Path("src") / "abacus_core" / "arm1_graph.py"

#: The name this constant had while the notebook export owned the definitions.
NOTEBOOK_EXPORT_RELATIVE: Final = GRAPH_MODULE_RELATIVE

#: Spec A.3: the fallback uses one lag-1 Spearman in-neighbour per effect.
SPEARMAN_FALLBACK_LAG: Final = 1

#: Spec A.3.3 exclusions, in the notebook's own vocabulary.
type PairExclusion = Literal["overlap", "insufficient_df", "rank_deficient"]

#: Columns the notebook's ``run_granger_family`` fills only for a tested pair.
_MEASUREMENT_COLUMNS: Final[tuple[str, ...]] = (
    "stat_primary",
    "p_raw",
    "stat",
    "wald",
    "p_F",
    "stat_ols",
    "p_ols",
)


class NotebookDefinitionError(RuntimeError):
    """The targeted definition block is missing, ambiguous or unusable."""


class _LoadedCallable(Protocol):
    """A definition lifted from the module source; its signature lives there."""

    def __call__(self, *args: object) -> object: ...


class GraphReadinessError(RuntimeError):
    """The real canonical graph inputs are not available in this checkout."""


#: Build plan 4.2 / Stage 3c: what the real inputs still need.
CANONICAL_PREREQUISITES: Final[tuple[str, ...]] = (
    "PR #201 canonical quarterly fold path: the as-of monthly history per validation fold",
    "the Arm-1 representation and flag application (represent_levels/apply_arm1) over that history",
    "the adopted 30-node panel with its registered construction overlap pairs",
)


@dataclass(frozen=True, slots=True)
class DefinitionBlock:
    """One named definition to lift out of the graph module source.

    ``marker`` is matched against a whole source line (constants) or against the
    start of one (functions).  It must match exactly once; the loader refuses
    anything else rather than guessing which definition was meant.
    """

    kind: Literal["constant", "function"]
    name: str
    marker: str


#: The transitive closure of what the df-only adapter needs, in exec order.
#: Constants come first because ``bh_select(p, q=BH_Q)`` and
#: ``lead_lag_spearman(..., lag=SPEARMAN_LAG)`` bind their defaults at def time.
GRAPH_BLOCK_MARKERS: Final[tuple[DefinitionBlock, ...]] = (
    DefinitionBlock("constant", "GRANGER_P", "GRANGER_P = 6"),
    DefinitionBlock("constant", "FOURIER_K", "FOURIER_K = 2"),
    DefinitionBlock("constant", "BH_Q", "BH_Q = 0.05"),
    DefinitionBlock("constant", "MIN_DF_RESID", "MIN_DF_RESID = 30"),
    DefinitionBlock("constant", "ORIGIN_STEP_MONTHS", "ORIGIN_STEP_MONTHS = 1"),
    DefinitionBlock("constant", "FIXEDB_DRAWS", "FIXEDB_DRAWS = 200_000"),
    DefinitionBlock("constant", "FIXEDB_CHUNK", "FIXEDB_CHUNK = 10_000"),
    DefinitionBlock("constant", "FIXEDB_SEED_BASE", "FIXEDB_SEED_BASE = 2026"),
    DefinitionBlock("constant", "_CAUSE_COLS", "_CAUSE_COLS = (7, 8, 9, 10, 11, 12)"),
    DefinitionBlock("constant", "SPEARMAN_LAG", "SPEARMAN_LAG = 1"),
    DefinitionBlock("constant", "MIN_CORR_OBS", "MIN_CORR_OBS = 30"),
    DefinitionBlock("function", "nw_bandwidth", "def nw_bandwidth(h):"),
    DefinitionBlock("function", "primary_reference", "def primary_reference(h):"),
    DefinitionBlock("function", "fixedb_reference", "def fixedb_reference(n, L):"),
    DefinitionBlock("function", "fixedb_pvalue", "def fixedb_pvalue(W, n, L, ref_cache):"),
    DefinitionBlock("function", "fourier2", "def fourier2(periods):"),
    DefinitionBlock("function", "horizon_dependent", "def horizon_dependent(d_y, h, scale=1.0):"),
    DefinitionBlock("function", "candidate_pairs", "def candidate_pairs(nodes, overlap_pairs):"),
    DefinitionBlock("function", "pair_design", "def pair_design(d_y, z_x, h, rows, scale):"),
    DefinitionBlock("function", "_restriction", "def _restriction(n_cols, cause_cols):"),
    DefinitionBlock(
        "function", "hac_wald_statsmodels", "def hac_wald_statsmodels(y, X, cause_cols, L):",
    ),
    DefinitionBlock("function", "ols_f_test", "def ols_f_test(y, X, cause_cols):"),
    DefinitionBlock("function", "granger_rows", "def granger_rows(fold, h):"),
    DefinitionBlock(
        "function", "_blank_row", "def _blank_row(fold_id, h, cause, effect, status):",
    ),
    DefinitionBlock(
        "function",
        "run_granger_family",
        'def run_granger_family(d, z, fold, h, nodes, overlap_pairs, ref_cache, cpi_id="CPIAUCNS"):',
    ),
    DefinitionBlock("function", "bh_select", "def bh_select(p, q=BH_Q):"),
    DefinitionBlock("function", "by_select", "def by_select(p, q=BH_Q):"),
    DefinitionBlock(
        "function", "raw_arm1_edgeset", "def raw_arm1_edgeset(results, fold, h, nodes, overlap_pairs):",
    ),
    DefinitionBlock("function", "_period_series", "def _period_series(values):"),
    DefinitionBlock("function", "_lexical_pair", "def _lexical_pair(left, right):"),
    DefinitionBlock(
        "function", "lead_lag_spearman", "def lead_lag_spearman(z_x, z_y, rows, lag=SPEARMAN_LAG):",
    ),
    DefinitionBlock(
        "function", "fallback_edgeset", "def fallback_edgeset(z, fold, h, nodes, overlap_pairs):",
    ),
    DefinitionBlock(
        "function",
        "final_arm1_graph",
        "def final_arm1_graph(raw, raw_record, z, fold, h, nodes, overlap_pairs):",
    ),
)

#: The only builtins the extracted definitions may reach.  A missing name raises
#: ``NameError`` at call time instead of silently resolving from the process.
_ALLOWED_BUILTINS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "AssertionError": AssertionError,
        "NameError": NameError,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
)


@dataclass(frozen=True, slots=True)
class DefinitionBlockSource:
    """The exact source lines extracted for one :class:`DefinitionBlock`."""

    name: str
    marker: str
    filename: str
    source: str


def _matches(line: str, block: DefinitionBlock) -> bool:
    if block.kind == "constant":
        return line.rstrip("\r\n") == block.marker
    return line.startswith(block.marker)


def _definition_node(
    tree: ast.Module, block: DefinitionBlock, lineno: int, filename: str,
) -> ast.stmt:
    found: list[ast.stmt] = []
    for node in tree.body:
        if node.lineno != lineno:
            continue
        if block.kind == "function":
            if isinstance(node, ast.FunctionDef) and node.name == block.name:
                found.append(node)
        elif isinstance(node, ast.Assign):
            targets = node.targets
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id == block.name:
                found.append(node)
    if len(found) != 1:
        raise NotebookDefinitionError(
            f"{filename}: line {lineno} matching {block.marker!r} is not the single "
            f"{block.kind} definition of {block.name!r}"
        )
    return found[0]


def extract_definition_source(
    source: str,
    blocks: Sequence[DefinitionBlock] = GRAPH_BLOCK_MARKERS,
    *,
    filename: str = "<arm1-graph-module>",
) -> tuple[DefinitionBlockSource, ...]:
    """Slice the named definitions out of ``source`` without executing anything.

    The export is *parsed* (``ast``) to find each definition's end line, so a
    multi-line body is taken whole and nothing after it is taken at all.  A
    marker that matches zero lines, or more than one, raises
    :class:`NotebookDefinitionError` naming it.
    """
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=filename)
    extracted: list[DefinitionBlockSource] = []
    for block in blocks:
        hits = [number for number, line in enumerate(lines, start=1) if _matches(line, block)]
        if not hits:
            raise NotebookDefinitionError(
                f"{filename}: marker {block.marker!r} for {block.name!r} is missing"
            )
        if len(hits) > 1:
            raise NotebookDefinitionError(
                f"{filename}: marker {block.marker!r} for {block.name!r} is not unique; "
                f"it matched lines {hits}"
            )
        start = hits[0]
        node = _definition_node(tree, block, start, filename)
        end = node.end_lineno
        if end is None or end < start:
            raise NotebookDefinitionError(
                f"{filename}: cannot determine the end of {block.name!r} at line {start}"
            )
        extracted.append(
            DefinitionBlockSource(
                name=block.name,
                marker=block.marker,
                filename=f"{filename}:{start}",
                source="".join(lines[start - 1 : end]),
            )
        )
    return tuple(extracted)


def _default_dependencies() -> dict[str, object]:
    """The graph module's own imports, resolved at load time.

    ``statsmodels`` and ``scipy`` are resolved through ``importlib`` so that
    importing this module needs only numpy and pandas, exactly like the rest of
    the package, and so no new untyped-import exception is needed.
    """
    return {
        "np": np,
        "pd": pd,
        "sm": importlib.import_module("statsmodels.api"),
        "stats": importlib.import_module("scipy.stats"),
        "EdgeSet": EdgeSet,
        "last_label_eligible_origin": last_label_eligible_origin,
        "wild_hc3_pvalue": wild_hc3_pvalue,
    }


def build_namespace(
    sources: Sequence[DefinitionBlockSource],
    *,
    floor: int,
    seed: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Execute only ``sources`` in a fresh namespace and pin the df floor.

    The namespace is created here, seeded with an explicit dependency map and a
    restricted builtins table, and discarded with the caller.  ``MIN_DF_RESID``
    is written *after* the constants block runs, so the notebook's own value is
    observed and then replaced for this binding only.
    """
    namespace: dict[str, object] = {"__builtins__": dict(_ALLOWED_BUILTINS)}
    namespace.update(_default_dependencies() if seed is None else seed)
    for block in sources:
        exec(compile(block.source, block.filename, "exec"), namespace)
    namespace["MIN_DF_RESID"] = floor
    return namespace


def _default_export_path() -> Path:
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            export = candidate / GRAPH_MODULE_RELATIVE
            if export.is_file():
                return export
    raise NotebookDefinitionError(
        f"graph module {GRAPH_MODULE_RELATIVE} was not found above {Path(__file__).resolve().parent}"
    )


def _require_floor(floor: int) -> None:
    if isinstance(floor, bool) or not isinstance(floor, int):
        raise ContractViolation("df floor must be an integer")
    if floor not in DF_FLOORS:
        raise ContractViolation(f"df floor must be one of the approved floors {DF_FLOORS}")


def _require_notebook_constant(name: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise NotebookDefinitionError(
            f"graph constant {name} is {actual!r} but the approved registry says {expected!r}"
        )


@dataclass(frozen=True, slots=True, eq=False)
class GraphDefinitions:
    """The extracted graph definitions, bound to a floor on demand.

    Construct through :func:`load_graph_definitions`.  The object is immutable
    from the caller's side: each binding is a private namespace, and the
    source file is only ever read.  Identity equality is deliberate — the
    per-floor bindings are a cache, not part of the value.
    """

    export_path: Path
    export_digest: str
    sources: tuple[DefinitionBlockSource, ...]
    constants: Mapping[str, object]
    _bindings: dict[int, dict[str, object]] = field(default_factory=dict, repr=False)

    def binding(self, floor: int) -> Mapping[str, object]:
        """The namespace for ``floor``, built once and reused."""
        _require_floor(floor)
        if floor not in self._bindings:
            self._bindings[floor] = build_namespace(self.sources, floor=floor)
        return self._bindings[floor]

    def function(self, name: str, floor: int) -> _LoadedCallable:
        namespace = self.binding(floor)
        if name not in namespace:
            raise NotebookDefinitionError(f"{name!r} was not loaded from {self.export_path}")
        return cast(_LoadedCallable, namespace[name])

    # ---- typed wrappers around the extracted definitions -------------------

    def granger_row_count(self, fold: FoldWindow, horizon: int, floor: int) -> int:
        result = self.function("granger_rows", floor)(fold, horizon)
        return len(cast(Sized, result))

    def primary_reference(self, horizon: int, floor: int) -> str:
        return str(self.function("primary_reference", floor)(horizon))

    def candidate_pairs(
        self, nodes: Sequence[str], overlap_pairs: Sequence[tuple[str, str]], floor: int,
    ) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
        result = self.function("candidate_pairs", floor)(list(nodes), list(overlap_pairs))
        admissible, excluded = cast(
            tuple[Sequence[Sequence[str]], Sequence[Sequence[str]]], result,
        )
        return (
            tuple((str(pair[0]), str(pair[1])) for pair in admissible),
            tuple((str(pair[0]), str(pair[1])) for pair in excluded),
        )

    def bh_select(self, p: Sequence[float], floor: int) -> tuple[tuple[bool, ...], tuple[float, ...]]:
        result = self.function("bh_select", floor)(list(p), BH_Q)
        reject, adjusted = cast(tuple[Sequence[bool], Sequence[float]], result)
        return tuple(reject), tuple(adjusted)

    def run_family(
        self,
        inputs: PairFamilyInputs,
        floor: int,
        ref_cache: MutableMapping[tuple[int, int], object] | None,
    ) -> pd.DataFrame:
        runner = self.function("run_granger_family", floor)
        table = runner(
            inputs.changes,
            inputs.standardized,
            inputs.fold,
            inputs.horizon,
            list(inputs.nodes),
            [tuple(pair) for pair in inputs.overlap_pairs],
            {} if ref_cache is None else ref_cache,
            inputs.cpi_id,
        )
        if not isinstance(table, pd.DataFrame):
            raise NotebookDefinitionError("run_granger_family did not return a DataFrame")
        return table

    def raw_edgeset(
        self, family: pd.DataFrame, inputs: PairFamilyInputs, floor: int,
    ) -> tuple[EdgeSet, dict[str, object]]:
        result = self.function("raw_arm1_edgeset", floor)(
            family,
            inputs.fold,
            inputs.horizon,
            list(inputs.nodes),
            [tuple(pair) for pair in inputs.overlap_pairs],
        )
        edgeset, record = cast(tuple[object, object], result)
        if not isinstance(edgeset, EdgeSet) or not isinstance(record, dict):
            raise NotebookDefinitionError("raw_arm1_edgeset did not return (EdgeSet, record)")
        return edgeset, cast(dict[str, object], record)

    def final_graph(
        self,
        raw: EdgeSet,
        raw_record: Mapping[str, object],
        inputs: PairFamilyInputs,
        floor: int,
    ) -> tuple[EdgeSet, dict[str, object]]:
        result = self.function("final_arm1_graph", floor)(
            raw,
            dict(raw_record),
            inputs.standardized,
            inputs.fold,
            inputs.horizon,
            list(inputs.nodes),
            [tuple(pair) for pair in inputs.overlap_pairs],
        )
        edgeset, record = cast(tuple[object, object], result)
        if not isinstance(edgeset, EdgeSet) or not isinstance(record, dict):
            raise NotebookDefinitionError("final_arm1_graph did not return (EdgeSet, record)")
        return edgeset, cast(dict[str, object], record)


def load_graph_definitions(export_path: Path | None = None) -> GraphDefinitions:
    """Read the graph module source and load the definitions, or refuse.

    Refuses when the file is missing, when any required marker is missing or
    non-unique, and when the module's fixed constants disagree with the
    approved registry — a drift that would silently change the science.
    """
    path = _default_export_path() if export_path is None else Path(export_path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise NotebookDefinitionError(f"graph module {path} does not exist") from error
    sources = extract_definition_source(text, filename=str(path))
    base = build_namespace(sources, floor=INITIAL_DF_FLOOR)
    constants: dict[str, object] = {
        "GRANGER_P": base["GRANGER_P"],
        "FOURIER_K": base["FOURIER_K"],
        "BH_Q": base["BH_Q"],
        "MIN_DF_RESID": base["MIN_DF_RESID"],
        "MIN_CORR_OBS": base["MIN_CORR_OBS"],
        "SPEARMAN_LAG": base["SPEARMAN_LAG"],
        "FIXEDB_DRAWS": base["FIXEDB_DRAWS"],
        "_CAUSE_COLS": base["_CAUSE_COLS"],
    }
    _require_notebook_constant("GRANGER_P", constants["GRANGER_P"], GRANGER_LAG_COUNT)
    _require_notebook_constant("FOURIER_K", constants["FOURIER_K"], FOURIER_ORDER)
    _require_notebook_constant("BH_Q", constants["BH_Q"], BH_Q)
    _require_notebook_constant("MIN_DF_RESID", constants["MIN_DF_RESID"], INITIAL_DF_FLOOR)
    _require_notebook_constant(
        "MIN_CORR_OBS", constants["MIN_CORR_OBS"], FALLBACK_MIN_OBSERVATIONS,
    )
    _require_notebook_constant("SPEARMAN_LAG", constants["SPEARMAN_LAG"], SPEARMAN_FALLBACK_LAG)
    _require_notebook_constant("FIXEDB_DRAWS", constants["FIXEDB_DRAWS"], FIXED_B_DRAWS)
    expected_cause = tuple(range(1 + GRANGER_LAG_COUNT, 1 + 2 * GRANGER_LAG_COUNT))
    _require_notebook_constant("_CAUSE_COLS", constants["_CAUSE_COLS"], expected_cause)
    return GraphDefinitions(
        export_path=path,
        export_digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        sources=sources,
        constants=MappingProxyType(constants),
    )


@dataclass(frozen=True, slots=True)
class PairFamilyInputs:
    """The canonical pair-test inputs for one ``(fold, horizon)``.

    ``changes`` is the one-month change panel and ``standardized`` the Arm-1
    applied panel; both are monthly, ``PeriodIndex``-ed, and restricted to the
    fold's own history by the caller.  Nothing here is built from raw data —
    Stage 3c supplies these frames once PR #201 lands.
    """

    changes: pd.DataFrame
    standardized: pd.DataFrame
    fold: FoldWindow
    horizon: int
    nodes: tuple[str, ...]
    overlap_pairs: tuple[tuple[str, str], ...] = ()
    cpi_id: str | None = "CPIAUCNS"

    def __post_init__(self) -> None:
        if not isinstance(self.changes, pd.DataFrame) or not isinstance(
            self.standardized, pd.DataFrame
        ):
            raise ContractViolation("changes and standardized must be DataFrames")
        if not isinstance(self.fold, FoldWindow):
            raise ContractViolation("fold must be a FoldWindow")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise ContractViolation("horizon must be an integer")
        if self.horizon not in HORIZONS:
            raise ContractViolation(f"horizon must be one of {HORIZONS}")
        nodes = tuple(self.nodes)
        if not nodes:
            raise ContractViolation("nodes must be non-empty")
        if len(set(nodes)) != len(nodes):
            raise ContractViolation("nodes must be unique")
        for frame, label in ((self.changes, "changes"), (self.standardized, "standardized")):
            if not isinstance(frame.index, pd.PeriodIndex):
                raise ContractViolation(f"{label} must be indexed by monthly periods")
            missing = [node for node in nodes if node not in frame.columns]
            if missing:
                raise ContractViolation(f"{label} is missing nodes {missing}")
        for pair in self.overlap_pairs:
            if len(tuple(pair)) != 2:
                raise ContractViolation(f"overlap pair {pair!r} is not a pair")
            for node in pair:
                if node not in nodes:
                    raise ContractViolation(f"overlap pair {pair!r} names an unknown node")
        if self.cpi_id is not None and (
            not isinstance(self.cpi_id, str) or not self.cpi_id
        ):
            raise ContractViolation("cpi_id must be None or a non-empty string")


@dataclass(frozen=True, slots=True)
class ExcludedPair:
    """One ordered pair the family did not test, with the reason and the audit.

    The notebook reports ``overlap``, ``insufficient_df`` and
    ``rank_deficient``.  It folds "missing history" into a reduced ``n_obs``
    rather than a fourth status, so ``missing_rows`` is carried beside the
    status instead of replacing it.  It counts the complete rows lost to
    non-finite inputs *beyond* the ``p`` lag rows and ``h`` forward-label rows
    every pair pays, so a complete panel reports zero.
    """

    cause: str
    effect: str
    reason: PairExclusion
    n_obs: float
    df_resid: float
    missing_rows: int

    @property
    def missing_history(self) -> bool:
        """True when non-finite inputs, not the lag/label geometry, cost rows."""
        return self.missing_rows > 0


@dataclass(frozen=True, slots=True)
class RawPairCache:
    """Complete raw pair tests at the most permissive approved floor."""

    floor: int
    fold_id: int
    horizon: int
    reference: str
    row_count: int
    table: pd.DataFrame
    digest: str

    def filtered(self, floor: int) -> pd.DataFrame:
        """The same raw tests restricted to ``floor``, with BH still to be recomputed."""
        return filter_family(self.table, floor)


@dataclass(frozen=True, slots=True)
class GraphRecord:
    """One ``(fold, horizon, floor)`` family, its survivors and its final graph.

    Everything spec A.3.3 asks to retain is here: tested identities, exclusions
    by reason, raw p-values, adjusted q-values, the exact BH family size, raw
    survivors, the fallback flag and its edges, the final graph and both
    digests.  ``final_edges_digest`` deliberately excludes the floor, so two
    floors that both fall back to Spearman produce the same digest.
    """

    floor: int
    fold_id: int
    horizon: int
    reference: str
    row_count: int
    node_set: tuple[str, ...]
    candidates: tuple[tuple[str, str], ...]
    tested: tuple[tuple[str, str], ...]
    excluded: tuple[ExcludedPair, ...]
    family_size: int
    p_raw: Mapping[tuple[str, str], float]
    q_bh: Mapping[tuple[str, str], float]
    raw_survivors: tuple[tuple[str, str], ...]
    n_by: int
    n_bh_F: int
    fallback: bool
    fallback_edges: tuple[tuple[str, str], ...]
    final_edges: tuple[tuple[str, str], ...]
    estimator: str
    lag_order: int
    cpi_in_degree: int
    isolated_nodes: tuple[str, ...]
    final_edges_digest: str = field(init=False)
    record_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _require_floor(self.floor)
        if self.family_size != len(self.tested):
            raise ContractViolation("family size must equal the number of tested pairs")
        if set(self.p_raw) != set(self.tested) or set(self.q_bh) != set(self.tested):
            raise ContractViolation("p/q values must cover exactly the tested pairs")
        if not self.fallback and self.fallback_edges:
            raise ContractViolation("a non-fallback record cannot carry fallback edges")
        if self.fallback and self.final_edges != self.fallback_edges:
            raise ContractViolation("a fallback record's final graph is its fallback graph")
        object.__setattr__(
            self,
            "final_edges_digest",
            _digest(
                {
                    "estimator": self.estimator,
                    "lag_order": self.lag_order,
                    "horizon": self.horizon,
                    "edges": [list(edge) for edge in sorted(self.final_edges)],
                }
            ),
        )
        object.__setattr__(self, "record_digest", _digest(self.to_dict()))

    # ``p_raw`` and ``q_bh`` are ``MappingProxyType`` so the record cannot be mutated
    # in place.  A proxy is not picklable, and ``graph_parallel`` pickles every worker's
    # result back to the parent, so the two mappings travel as plain dicts and are
    # re-wrapped on arrival.  Without this the bundle build raises ``TypeError: cannot
    # pickle 'mappingproxy' object`` on any machine with more than one worker, which is
    # the default (CPUs - 1).
    def __getstate__(self) -> dict[str, object]:
        state: dict[str, object] = {}
        for name in self.__slots__:
            value = getattr(self, name)
            state[name] = dict(value) if name in ("p_raw", "q_bh") else value
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        for name in self.__slots__:
            value = state[name]
            if name in ("p_raw", "q_bh"):
                value = MappingProxyType(cast("dict[tuple[str, str], float]", value))
            object.__setattr__(self, name, value)

    def excluded_pairs(self, reason: PairExclusion) -> tuple[tuple[str, str], ...]:
        """The ordered pairs excluded for ``reason``, in table order."""
        return tuple((pair.cause, pair.effect) for pair in self.excluded if pair.reason == reason)

    @property
    def n_bh(self) -> int:
        """How many raw Arm 1 edges survived BH — the fallback trigger's operand."""
        return len(self.raw_survivors)

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready audit record, without the two digests it derives."""
        return {
            "schema": GRAPH_RECORD_SCHEMA,
            "floor": self.floor,
            "fold_id": self.fold_id,
            "horizon": self.horizon,
            "reference": self.reference,
            "row_count": self.row_count,
            "node_set": list(self.node_set),
            "candidates": [list(edge) for edge in self.candidates],
            "tested": [list(edge) for edge in self.tested],
            "excluded": [
                {
                    "cause": pair.cause,
                    "effect": pair.effect,
                    "reason": pair.reason,
                    "n_obs": _finite_or_none(pair.n_obs),
                    "df_resid": _finite_or_none(pair.df_resid),
                    "missing_rows": pair.missing_rows,
                }
                for pair in self.excluded
            ],
            "family_size": self.family_size,
            "p_raw": [[cause, effect, value] for (cause, effect), value in self.p_raw.items()],
            "q_bh": [[cause, effect, value] for (cause, effect), value in self.q_bh.items()],
            "raw_survivors": [list(edge) for edge in self.raw_survivors],
            "n_by": self.n_by,
            "n_bh_F": self.n_bh_F,
            "fallback": self.fallback,
            "fallback_edges": [list(edge) for edge in self.fallback_edges],
            "final_edges": [list(edge) for edge in self.final_edges],
            "estimator": self.estimator,
            "lag_order": self.lag_order,
            "cpi_in_degree": self.cpi_in_degree,
            "isolated_nodes": list(self.isolated_nodes),
        }


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _canonical(value: object) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)


def _digest(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _table_digest(table: pd.DataFrame) -> str:
    records = cast(list[dict[str, object]], table.to_dict(orient="records"))
    payload = [
        {str(key): _canonical(value) for key, value in record.items()} for record in records
    ]
    return _digest({"schema": "abacus-tuning-graph-pairs-v1", "rows": payload})


def filter_family(table: pd.DataFrame, floor: int) -> pd.DataFrame:
    """Restrict a raw family table to ``floor`` without retesting anything.

    A pair tested at a lower floor whose ``df_resid`` is below ``floor`` is
    demoted to the notebook's own ``insufficient_df`` shape: measurements
    blanked, ``n_obs``/``df_resid`` kept.  That is byte-for-byte what a fresh
    build at ``floor`` records for the same pair, which is what makes the cache
    legitimate (spec A.3.3).  Overlap and rank-deficient rows pass through
    unchanged — rank deficiency is a property of the design, not of the floor.
    """
    _require_floor(floor)
    for column in ("status", "df_resid", "cause", "effect"):
        if column not in table.columns:
            raise ContractViolation(f"family table is missing the {column!r} column")
    work = table.copy()
    for column in _MEASUREMENT_COLUMNS:
        work[column] = work[column].astype(float)
    demoted = work["status"].eq("tested") & work["df_resid"].lt(floor)
    for column in _MEASUREMENT_COLUMNS:
        work.loc[demoted, column] = np.nan
    work.loc[demoted, "status"] = "insufficient_df"
    return work.sort_values(["cause", "effect"], kind="mergesort").reset_index(drop=True)


def build_raw_pairs(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int | None = None,
    ref_cache: MutableMapping[tuple[int, int], object] | None = None,
) -> RawPairCache:
    """Test every pair the most permissive approved floor admits, once.

    ``floor`` defaults to ``min(DF_FLOORS)``, the spec's cache key: a lower
    floor is a superset of the pairs a higher one can test, so one build serves
    all three.
    """
    cache_floor = min(DF_FLOORS) if floor is None else floor
    _require_floor(cache_floor)
    table = definitions.run_family(inputs, cache_floor, ref_cache)
    reference = (
        str(table["reference"].iloc[0])
        if len(table)
        else definitions.primary_reference(inputs.horizon, cache_floor)
    )
    return RawPairCache(
        floor=cache_floor,
        fold_id=inputs.fold.fold_id,
        horizon=inputs.horizon,
        reference=reference,
        row_count=definitions.granger_row_count(inputs.fold, inputs.horizon, cache_floor),
        table=table,
        digest=_table_digest(table),
    )


def _as_float(value: object) -> float:
    """Numeric coercion that also accepts numpy scalars and passes NaN through."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(cast(int | float, value))
    raise ContractViolation(f"{value!r} is not a number")


def _excluded_pairs(
    family: pd.DataFrame, structural_rows: int,
) -> tuple[ExcludedPair, ...]:
    excluded: list[ExcludedPair] = []
    rows = family.loc[family["status"] != "tested"]
    for row in rows.itertuples(index=False):
        reason = str(row.status)
        if reason not in ("overlap", "insufficient_df", "rank_deficient"):
            raise ContractViolation(f"unknown pair status {reason!r}")
        measured = _as_float(row.n_obs)
        n_obs = measured if np.isfinite(measured) else float("nan")
        missing = int(structural_rows - n_obs) if np.isfinite(n_obs) else 0
        excluded.append(
            ExcludedPair(
                cause=str(row.cause),
                effect=str(row.effect),
                reason=cast(PairExclusion, reason),
                n_obs=n_obs,
                df_resid=_as_float(row.df_resid),
                missing_rows=max(missing, 0),
            )
        )
    return tuple(excluded)


def select_family(
    table: pd.DataFrame,
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
) -> GraphRecord:
    """Filter to ``floor``, recompute BH on that family and build the final graph.

    The adjusted q-values always come from this family's own raw p-values; a
    family of a different size is never reused.
    """
    _require_floor(floor)
    family = filter_family(table, floor)
    raw_edgeset, raw_record = definitions.raw_edgeset(family, inputs, floor)
    final_edgeset, final_record = definitions.final_graph(raw_edgeset, raw_record, inputs, floor)
    row_count = definitions.granger_row_count(inputs.fold, inputs.horizon, floor)
    lag_count = int(cast(int, definitions.constants["GRANGER_P"]))
    structural_rows = max(row_count - inputs.horizon - (lag_count - 1), 0)

    tested_rows = family.loc[family["status"] == "tested"].sort_values(
        ["cause", "effect"], kind="mergesort",
    )
    tested = tuple(
        (str(row.cause), str(row.effect)) for row in tested_rows.itertuples(index=False)
    )
    p_values = tuple(float(value) for value in tested_rows["p_raw"].to_numpy(dtype=float))
    reject, adjusted = definitions.bh_select(p_values, floor)
    survivors = tuple((str(cause), str(effect)) for cause, effect in raw_edgeset.edges)
    if len(survivors) != sum(reject):
        raise ContractViolation(
            "raw Arm 1 survivors disagree with BH on the same family: "
            f"{len(survivors)} edges but {sum(reject)} rejections"
        )
    fallback = bool(final_record.get("fallback", False))
    final_edges = tuple((str(cause), str(effect)) for cause, effect in final_edgeset.edges)
    node_set = tuple(inputs.nodes)
    incident = {node for edge in final_edges for node in edge}
    cpi_id = inputs.cpi_id
    candidates, _blocked = definitions.candidate_pairs(
        node_set, inputs.overlap_pairs, floor,
    )
    return GraphRecord(
        floor=floor,
        fold_id=inputs.fold.fold_id,
        horizon=inputs.horizon,
        reference=str(final_record.get("reference", raw_record.get("reference", ""))),
        row_count=row_count,
        node_set=node_set,
        candidates=candidates,
        tested=tested,
        excluded=_excluded_pairs(family, structural_rows),
        family_size=len(tested),
        p_raw=MappingProxyType(dict(zip(tested, p_values, strict=True))),
        q_bh=MappingProxyType(dict(zip(tested, adjusted, strict=True))),
        raw_survivors=survivors,
        n_by=int(cast(int, final_record.get("n_by", 0))),
        n_bh_F=int(cast(int, final_record.get("n_bh_F", 0))),
        fallback=fallback,
        fallback_edges=final_edges if fallback else (),
        final_edges=final_edges,
        estimator=final_edgeset.estimator,
        lag_order=int(final_edgeset.lag_order),
        cpi_in_degree=(
            sum(1 for _cause, effect in final_edges if effect == cpi_id) if cpi_id else 0
        ),
        isolated_nodes=tuple(node for node in node_set if node not in incident),
    )


def build_graph(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int,
    ref_cache: MutableMapping[tuple[int, int], object] | None = None,
) -> GraphRecord:
    """Build one ``(fold, horizon, floor)`` graph record from the canonical inputs."""
    cache = build_raw_pairs(inputs, definitions, floor=floor, ref_cache=ref_cache)
    return select_family(cache.table, inputs, definitions, floor=floor)


def build_graphs_for_floors(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floors: Sequence[int] = DF_FLOORS,
    ref_cache: MutableMapping[tuple[int, int], object] | None = None,
) -> tuple[GraphRecord, ...]:
    """The production path: test once at the permissive floor, filter for each floor."""
    cache = build_raw_pairs(inputs, definitions, ref_cache=ref_cache)
    return tuple(select_family(cache.table, inputs, definitions, floor=floor) for floor in floors)


def fixedb_keys_for(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floor: int | None = None,
) -> frozenset[tuple[int, int]]:
    """The ``(n, L)`` keys a build at ``floor`` reads from the fixed-b cache.

    ``build_graphs_for_floors`` tests at the most permissive approved floor, which
    admits smaller samples than the floor the notebook discovered its cache at.
    A read-only cache raises on a miss, and its membership test is always true,
    so those keys have to be known before the real build. This runs the family
    against a recorder and returns the keys it asked for. ``floor`` defaults to
    that permissive floor.
    """
    from ..model.graph_parallel import KeyRecorder

    cache_floor = min(DF_FLOORS) if floor is None else floor
    _require_floor(cache_floor)
    if definitions.primary_reference(inputs.horizon, cache_floor) != "fixedb":
        return frozenset()      # the h = 1 wild bootstrap reads no fixed-b key
    recorder = KeyRecorder()
    definitions.run_family(
        inputs, cache_floor, cast(MutableMapping[tuple[int, int], object], recorder),
    )
    return frozenset(recorder.keys)


def same_edges(left: Sequence[Sequence[str]], right: Sequence[Sequence[str]]) -> bool:
    """True when both sequences name the same directed edges, in any order.

    The notebook sorts ``FINAL_EDGES``. ``select_family`` keeps the edge-set
    order. A Spearman fallback can list the same edges in a different order;
    the graph is the same.
    """
    def ordered(edges: Sequence[Sequence[str]]) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((str(edge[0]), str(edge[1])) for edge in edges))

    return ordered(left) == ordered(right)


def verify_floor_equivalence(
    inputs: PairFamilyInputs,
    definitions: GraphDefinitions,
    *,
    floors: Sequence[int] = DF_FLOORS,
    ref_cache: MutableMapping[tuple[int, int], object] | None = None,
) -> None:
    """Raise unless filtering the cache reproduces a fresh build at every floor."""
    cache = build_raw_pairs(inputs, definitions, ref_cache=ref_cache)
    for floor in floors:
        fresh = build_raw_pairs(inputs, definitions, floor=floor, ref_cache=ref_cache).table
        try:
            pd.testing.assert_frame_equal(cache.filtered(floor), fresh)
        except AssertionError as error:
            raise ContractViolation(
                f"cached floor {floor} family differs from a fresh build: {error}"
            ) from error


def graph_readiness(inputs: PairFamilyInputs | None = None) -> Readiness:
    """Whether a real graph can be built now, with every blocking reason stated."""
    if inputs is not None:
        return Readiness(state="ready")
    return Readiness(state="blocked", reasons=CANONICAL_PREREQUISITES)


def require_canonical_inputs(inputs: PairFamilyInputs | None) -> PairFamilyInputs:
    """Return the real inputs, or refuse instead of fabricating a graph."""
    if inputs is None:
        raise GraphReadinessError(
            "canonical graph inputs are unavailable: " + "; ".join(CANONICAL_PREREQUISITES)
        )
    return inputs
