"""Immutable freeze records, the independent verifier and the OOS handoff.

Task 6a.1.3, build plan 4.3 and spec 2.6 / J.3.  A freeze is the artefact that
turns "the search picked something" into "these exact settings, on this exact
registry, code, data and backend, may not move again".  Four rules shape it:

*What a freeze records*
    One record per selected cell — the selected head, neural profile, lambda, df
    floor and epoch budget, the resolved fixed policy, the registry and plan
    digests, the evaluated candidate union, the expected and evaluated origins
    with the scoring mask, the MASE reference identity, the candidate/raw/final
    graph provenance and the results/evidence digests — plus the code, data,
    backend, stationarity and panel-overlap manifests, the SHA-256 of the
    selection file that was frozen and that run's UTC start.  Validation seeds
    and OOS seeds are separate named fields, never one list.

*What its hash proves*
    Only that the file was not corrupted.  ``freeze_digest`` is a SHA-256 over
    the canonical JSON of the record's own fields, so a one-byte edit or a
    rehashed self-consistent edit both fail it — but a *self-consistent* record
    that was rehashed after a wrong scientific edit still hashes to itself.
    Nothing here is a digital signature, and no authenticity is claimed.

*Why verification takes an external context*
    ``check_freeze(record, expected)`` never trusts a copy of the approved
    policy, registry, candidate tables or manifest digests stored inside the
    file it is checking: those come from ``ExpectedContext``, which the caller
    builds from the approved sources.  A record whose ``fourier_order`` was
    edited and rehashed therefore still fails, because the approved policy the
    caller supplies says 2.

*What authorises execution*
    Nothing in this module.  ``require_frozen`` is the real gate: it runs
    ``check_freeze``, then additionally refuses a test-only artefact, an
    incomplete result set and any expectation the caller did not supply.  A
    ``FreezeCheck`` with ``ok`` true only means "no contradiction was found";
    ``FreezeCheck.authorises_real_execution`` says whether the gate would pass.
    ``synthetic_test_freeze`` builds a permanently test-only record so a demo or
    a test can never be mistaken for a real selection.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Final, Literal, cast

from ..experiment_contracts import ContractViolation
from ..types import JSONValue, as_json_value, decode_json
from .candidate_ids import INITIAL_PROFILE_ID, base_neural_id, profile_lambda
from .protocol import (
    FIRST_TEST_FOLD_ID,
    HORIZONS,
    OOS_SEEDS,
    SUPERVISIONS,
    VALIDATION_FOLD_IDS,
    VALIDATION_SEEDS,
    Cell,
    SearchPlan,
    Supervision,
    all_cells,
    ensure_validation_boundary,
)
from .registry import (
    BASELINE_HEAD_ID,
    BASELINE_NEURAL_ID,
    CPI_ONLY_LOSS_WEIGHT,
    DF_FLOORS,
    FALLBACK_MIN_OBSERVATIONS,
    FIXED_CONSTANTS,
    FORECAST_ALL_BASE_LOSS_WEIGHT,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    NEURAL_PROFILES,
    FixedConstant,
    HeadProfile,
    NeuralProfile,
    registry_digest,
)
from .selection import Evaluation, select_min_mse
from .v2_registry import V2NeuralProfile, decode_pass2_id

__all__: tuple[str, ...] = (
    "FREEZE_SCHEMA",
    "FALLBACK_RULE",
    "FORECAST_ALL_LAMBDAS",
    "APPROVED_LAMBDAS",
    "BENCHMARK_IDS",
    "OOS_ARMS",
    "N_SENSITIVITY_NODES",
    "FreezeViolation",
    "FixedPolicy",
    "FreezeManifests",
    "OriginSet",
    "MaseReference",
    "GraphProvenance",
    "SelectedConfig",
    "DecodedCandidate",
    "decode_candidate_id",
    "SelectionTrace",
    "CellFreeze",
    "BenchmarkStatus",
    "BenchmarkFreeze",
    "PlanIdentity",
    "FreezeVariant",
    "FreezeRecord",
    "write_freeze",
    "load_frozen",
    "record_from_document",
    "OriginGeometry",
    "ExpectedContext",
    "FreezeCheck",
    "check_freeze",
    "require_frozen",
    "require_test_graph_access",
    "require_no_retuning",
    "InheritedConfig",
    "OosArm",
    "OosSensitivity",
    "OosConfig",
    "oos_config",
    "synthetic_test_freeze",
)

#: Identifies what a freeze document covers.  A later change to the payload
#: shape is then a visible schema change, not a silent reinterpretation of every
#: recorded digest.
FREEZE_SCHEMA: Final = "abacus-tuning-freeze-v1"

#: Spec A.3.2 / graph adapter: the empty-graph fallback is the lag-1 Spearman
#: rule, and the label is recorded in the freeze so a different fallback cannot
#: be substituted without changing the record.  ``graph.SPEARMAN_FALLBACK_LAG``
#: is the numeric constant this label names.
FALLBACK_RULE: Final = "lag1_spearman"

#: Spec A.11.1: the lambdas the forecast-all arm may select.  The twelve neural
#: rows run at the base weight and the six additions at 0.1 and 0.5.
FORECAST_ALL_LAMBDAS: Final[frozenset[float]] = frozenset(
    {FORECAST_ALL_BASE_LOSS_WEIGHT} | {row.lambda_weight for row in FORECAST_ALL_PROFILES}
)

#: Spec 1.6 / A.11.1: CPI-only is fixed at lambda 0, so 0 is not a forecast-all
#: choice; the union is the full approved set.
APPROVED_LAMBDAS: Final[frozenset[float]] = FORECAST_ALL_LAMBDAS | {CPI_ONLY_LOSS_WEIGHT}

#: Spec C: the benchmarks a freeze may record a selection for.
BENCHMARK_IDS: Final[tuple[str, ...]] = ("sarima", "xgboost", "bridge")

#: Spec 2.2: Arms 2-5 inherit their matching Arm-1 cell's selected settings and
#: each retains its own frozen construction rule.  No arm is retuned.
OOS_ARMS: Final[tuple[tuple[str, str], ...]] = (
    ("arm2", "retains the frozen FFD procedure"),
    ("arm3", "retains the prescribed lead-lag Spearman matching rule"),
    ("arm4", "preserves the reference degree sequence"),
    ("arm5", "removes the graph path"),
)

#: Spec 2.2: the N sensitivity inherits the Arm-1 h = 6 configuration only.
N_SENSITIVITY_NODES: Final[tuple[int, ...]] = (20, 40)
SENSITIVITY_HORIZON: Final = 6

_HEX64: Final = re.compile(r"\A[0-9a-f]{64}\Z")

#: The 28 fixed controls DU-007 names, in the registry's own order.  A freeze
#: carries them as one resolved policy so the guard compares a typed object
#: rather than a loose dictionary.
_POLICY_FIELDS: Final[tuple[str, ...]] = (
    "granger_lag_count",
    "fourier_order",
    "bh_q",
    "fallback_min_observations",
    "fixed_b_draws",
    "hac_bandwidth_rule",
    "primary_reference_short_horizon",
    "primary_reference_long_horizon",
    "model_weight_decay",
    "bias_weight_decay",
    "head_lr_ratio",
    "head_weight_decay",
    "tcn_kernel_size",
    "rgat_layer_count",
    "receptive_field_max_months",
    "optimizer",
    "full_batch",
    "learning_rate_schedule",
    "gradient_clipping",
    "aggregation",
    "validation_seeds",
    "oos_seeds",
    "baseline_head_id",
    "baseline_neural_id",
    "initial_df_floor",
    "cpi_only_loss_weight",
    "forecast_all_base_loss_weight",
    "sarima_fallback_rule",
)

_MANIFEST_FIELDS: Final[tuple[str, ...]] = (
    "code_digest",
    "data_digest",
    "backend_digest",
    "stationarity_digest",
    "overlap_pairs_digest",
)


class FreezeViolation(ContractViolation):
    """A freeze record, expectation or guard request was refused."""


# ---------------------------------------------------------------------------
# Canonical encoding and small typed accessors
# ---------------------------------------------------------------------------


def _canonical(value: object) -> bytes:
    """Canonical JSON bytes: sorted keys, no padding, ASCII, finite numbers.

    ``json.dumps`` writes a float with Python's shortest round-trip repr, so
    ``0.1`` and ``0.10`` in a source document both encode as ``0.1`` and the
    digest is decimal-stable without any rounding rule of our own.
    """
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise FreezeViolation("freeze identity input is not finite JSON") from None


def _digest(value: object) -> str:
    """Lowercase SHA-256 hex over the canonical encoding of ``value``."""
    return hashlib.sha256(_canonical(value)).hexdigest()


def _require_text(name: str, value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise FreezeViolation(f"{name} must be a nonempty string")
    if value != value.strip():
        raise FreezeViolation(f"{name} must not have surrounding whitespace")
    return value


def _require_digest(name: str, value: object) -> str:
    text = _require_text(name, value)
    if _HEX64.fullmatch(text) is None:
        raise FreezeViolation(f"{name} must be 64 lowercase hexadecimal characters")
    return text


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool or not isinstance(value, bool):
        raise FreezeViolation(f"{name} must be a bool")
    return value


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int or not isinstance(value, int) or value < 1:
        raise FreezeViolation(f"{name} must be a positive integer; got {value!r}")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if type(value) is not float or not isinstance(value, float) or not math.isfinite(value):
        raise FreezeViolation(f"{name} must be a finite float; got {value!r}")
    return value


def _require_int_tuple(name: str, value: object) -> tuple[int, ...]:
    if not isinstance(value, tuple) or not value:
        raise FreezeViolation(f"{name} must be a nonempty tuple of integers")
    previous: int | None = None
    resolved: list[int] = []
    for item in value:
        if type(item) is not int or not isinstance(item, int):
            raise FreezeViolation(f"{name} must contain only integers; got {item!r}")
        if previous is not None and item <= previous:
            raise FreezeViolation(f"{name} must be strictly increasing")
        previous = item
        resolved.append(item)
    return tuple(resolved)


def _require_text_tuple(name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not value:
        raise FreezeViolation(f"{name} must be a nonempty tuple of strings")
    resolved: list[str] = []
    for item in value:
        text = _require_text(f"{name} entry", item)
        if text in resolved:
            raise FreezeViolation(f"{name} repeats {text!r}")
        resolved.append(text)
    return tuple(resolved)


def _jsonable(value: object) -> object:
    return list(value) if isinstance(value, tuple) else value


def _object(value: JSONValue, where: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise FreezeViolation(f"{where} must be a JSON object")
    return value


def _array(value: JSONValue, where: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise FreezeViolation(f"{where} must be a JSON array")
    return value


def _string(value: JSONValue, where: str) -> str:
    if not isinstance(value, str):
        raise FreezeViolation(f"{where} must be a JSON string")
    return value


def _integer(value: JSONValue, where: str) -> int:
    if type(value) is not int:
        raise FreezeViolation(f"{where} must be a JSON integer; got {value!r}")
    return value


def _number(value: JSONValue, where: str) -> float:
    if type(value) is int:
        return float(value)
    if type(value) is float:
        return value
    raise FreezeViolation(f"{where} must be a JSON number; got {value!r}")


def _boolean(value: JSONValue, where: str) -> bool:
    if type(value) is not bool:
        raise FreezeViolation(f"{where} must be a JSON boolean; got {value!r}")
    return value


def _int_tuple(value: JSONValue, where: str) -> tuple[int, ...]:
    return tuple(_integer(item, f"{where} entry") for item in _array(value, where))


def _text_tuple(value: JSONValue, where: str) -> tuple[str, ...]:
    return tuple(_string(item, f"{where} entry") for item in _array(value, where))


def _keys(mapping: Mapping[str, JSONValue], expected: Sequence[str], where: str) -> None:
    """Refuse a document that carries an unknown field or omits a known one."""
    actual = frozenset(mapping)
    required = frozenset(expected)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing or unknown:
        raise FreezeViolation(
            f"{where} has missing fields {missing} and unknown fields {unknown}"
        )


def _supervision(value: JSONValue, where: str) -> Supervision:
    text = _string(value, where)
    if text not in SUPERVISIONS:
        raise FreezeViolation(f"{where} must be one of {SUPERVISIONS}; got {text!r}")
    return text


def _cell_from_document(document: JSONValue, where: str) -> Cell:
    table = _object(document, where)
    _keys(table, ("cell_id", "horizon", "supervision"), where)
    cell = Cell(
        horizon=_integer(table["horizon"], f"{where}.horizon"),
        supervision=_supervision(table["supervision"], f"{where}.supervision"),
    )
    if _string(table["cell_id"], f"{where}.cell_id") != cell.cell_id:
        raise FreezeViolation(f"{where}.cell_id does not match its horizon and supervision")
    return cell


# ---------------------------------------------------------------------------
# Fixed policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FixedPolicy:
    """The 28 fixed statistical controls, resolved into one typed object.

    Every field is a value DU-007 fixes: p, the Fourier order, q, the primary
    reference procedure, the fallback and its independent observation minimum,
    the architecture outside hidden width, the optimiser, the aggregation rule
    and the two seed sets.  A freeze carries this object so the guard compares
    values rather than trusting a prose copy of the decision row.
    """

    granger_lag_count: int
    fourier_order: int
    bh_q: float
    fallback_min_observations: int
    fixed_b_draws: int
    hac_bandwidth_rule: str
    primary_reference_short_horizon: str
    primary_reference_long_horizon: str
    model_weight_decay: float
    bias_weight_decay: float
    head_lr_ratio: float
    head_weight_decay: float
    tcn_kernel_size: int
    rgat_layer_count: int
    receptive_field_max_months: int
    optimizer: str
    full_batch: bool
    learning_rate_schedule: str
    gradient_clipping: str
    aggregation: str
    validation_seeds: tuple[int, ...]
    oos_seeds: tuple[int, ...]
    baseline_head_id: str
    baseline_neural_id: str
    initial_df_floor: int
    cpi_only_loss_weight: float
    forecast_all_base_loss_weight: float
    sarima_fallback_rule: str

    def __post_init__(self) -> None:
        _require_positive_int("policy granger_lag_count", self.granger_lag_count)
        _require_positive_int("policy fourier_order", self.fourier_order)
        if not 0.0 < _require_finite_float("policy bh_q", self.bh_q) < 1.0:
            raise FreezeViolation("policy bh_q must lie strictly between 0 and 1")
        _require_positive_int("policy fallback_min_observations", self.fallback_min_observations)
        _require_positive_int("policy fixed_b_draws", self.fixed_b_draws)
        _require_text("policy hac_bandwidth_rule", self.hac_bandwidth_rule)
        _require_text("policy primary_reference_short_horizon", self.primary_reference_short_horizon)
        _require_text("policy primary_reference_long_horizon", self.primary_reference_long_horizon)
        _require_finite_float("policy model_weight_decay", self.model_weight_decay)
        _require_finite_float("policy bias_weight_decay", self.bias_weight_decay)
        _require_finite_float("policy head_lr_ratio", self.head_lr_ratio)
        _require_finite_float("policy head_weight_decay", self.head_weight_decay)
        _require_positive_int("policy tcn_kernel_size", self.tcn_kernel_size)
        _require_positive_int("policy rgat_layer_count", self.rgat_layer_count)
        _require_positive_int("policy receptive_field_max_months", self.receptive_field_max_months)
        _require_text("policy optimizer", self.optimizer)
        _require_bool("policy full_batch", self.full_batch)
        _require_text("policy learning_rate_schedule", self.learning_rate_schedule)
        _require_text("policy gradient_clipping", self.gradient_clipping)
        _require_text("policy aggregation", self.aggregation)
        _require_int_tuple("policy validation_seeds", self.validation_seeds)
        _require_int_tuple("policy oos_seeds", self.oos_seeds)
        if not set(self.validation_seeds) <= set(self.oos_seeds):
            raise FreezeViolation(
                "the OOS seed set must cover the validation seeds; both are drawn from the "
                "same registered seed pool with separate named roles"
            )
        _require_text("policy baseline_head_id", self.baseline_head_id)
        _require_text("policy baseline_neural_id", self.baseline_neural_id)
        _require_positive_int("policy initial_df_floor", self.initial_df_floor)
        _require_finite_float("policy cpi_only_loss_weight", self.cpi_only_loss_weight)
        _require_finite_float("policy forecast_all_base_loss_weight", self.forecast_all_base_loss_weight)
        _require_text("policy sarima_fallback_rule", self.sarima_fallback_rule)

    @classmethod
    def from_constants(cls, constants: Sequence[FixedConstant]) -> FixedPolicy:
        """Build the policy from the registry's named controls.

        Missing or extra names are refused rather than ignored: a new fixed
        control must be added here deliberately, otherwise a policy change would
        slip past the guard as an unrecognised key.
        """
        table = {item.name: item.value for item in constants}
        missing = [name for name in _POLICY_FIELDS if name not in table]
        unknown = sorted(name for name in table if name not in _POLICY_FIELDS)
        if missing or unknown:
            raise FreezeViolation(
                f"fixed controls are missing {missing} and carry unknown {unknown}"
            )
        return cls(
            granger_lag_count=_constant_int(table, "granger_lag_count"),
            fourier_order=_constant_int(table, "fourier_order"),
            bh_q=_constant_float(table, "bh_q"),
            fallback_min_observations=_constant_int(table, "fallback_min_observations"),
            fixed_b_draws=_constant_int(table, "fixed_b_draws"),
            hac_bandwidth_rule=_constant_text(table, "hac_bandwidth_rule"),
            primary_reference_short_horizon=_constant_text(table, "primary_reference_short_horizon"),
            primary_reference_long_horizon=_constant_text(table, "primary_reference_long_horizon"),
            model_weight_decay=_constant_float(table, "model_weight_decay"),
            bias_weight_decay=_constant_float(table, "bias_weight_decay"),
            head_lr_ratio=_constant_float(table, "head_lr_ratio"),
            head_weight_decay=_constant_float(table, "head_weight_decay"),
            tcn_kernel_size=_constant_int(table, "tcn_kernel_size"),
            rgat_layer_count=_constant_int(table, "rgat_layer_count"),
            receptive_field_max_months=_constant_int(table, "receptive_field_max_months"),
            optimizer=_constant_text(table, "optimizer"),
            full_batch=_constant_bool(table, "full_batch"),
            learning_rate_schedule=_constant_text(table, "learning_rate_schedule"),
            gradient_clipping=_constant_text(table, "gradient_clipping"),
            aggregation=_constant_text(table, "aggregation"),
            validation_seeds=_constant_int_tuple(table, "validation_seeds"),
            oos_seeds=_constant_int_tuple(table, "oos_seeds"),
            baseline_head_id=_constant_text(table, "baseline_head_id"),
            baseline_neural_id=_constant_text(table, "baseline_neural_id"),
            initial_df_floor=_constant_int(table, "initial_df_floor"),
            cpi_only_loss_weight=_constant_float(table, "cpi_only_loss_weight"),
            forecast_all_base_loss_weight=_constant_float(table, "forecast_all_base_loss_weight"),
            sarima_fallback_rule=_constant_text(table, "sarima_fallback_rule"),
        )

    @classmethod
    def approved(cls) -> FixedPolicy:
        """The approved policy, read from the registry's literal controls."""
        return cls.from_constants(FIXED_CONSTANTS)

    def to_dict(self) -> dict[str, object]:
        return {name: _jsonable(getattr(self, name)) for name in _POLICY_FIELDS}

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "policy") -> FixedPolicy:
        table = _object(document, where)
        _keys(table, _POLICY_FIELDS, where)
        return cls(
            granger_lag_count=_integer(table["granger_lag_count"], f"{where}.granger_lag_count"),
            fourier_order=_integer(table["fourier_order"], f"{where}.fourier_order"),
            bh_q=_number(table["bh_q"], f"{where}.bh_q"),
            fallback_min_observations=_integer(
                table["fallback_min_observations"], f"{where}.fallback_min_observations"
            ),
            fixed_b_draws=_integer(table["fixed_b_draws"], f"{where}.fixed_b_draws"),
            hac_bandwidth_rule=_string(table["hac_bandwidth_rule"], f"{where}.hac_bandwidth_rule"),
            primary_reference_short_horizon=_string(
                table["primary_reference_short_horizon"],
                f"{where}.primary_reference_short_horizon",
            ),
            primary_reference_long_horizon=_string(
                table["primary_reference_long_horizon"],
                f"{where}.primary_reference_long_horizon",
            ),
            model_weight_decay=_number(
                table["model_weight_decay"], f"{where}.model_weight_decay"
            ),
            bias_weight_decay=_number(table["bias_weight_decay"], f"{where}.bias_weight_decay"),
            head_lr_ratio=_number(table["head_lr_ratio"], f"{where}.head_lr_ratio"),
            head_weight_decay=_number(table["head_weight_decay"], f"{where}.head_weight_decay"),
            tcn_kernel_size=_integer(table["tcn_kernel_size"], f"{where}.tcn_kernel_size"),
            rgat_layer_count=_integer(table["rgat_layer_count"], f"{where}.rgat_layer_count"),
            receptive_field_max_months=_integer(
                table["receptive_field_max_months"], f"{where}.receptive_field_max_months"
            ),
            optimizer=_string(table["optimizer"], f"{where}.optimizer"),
            full_batch=_boolean(table["full_batch"], f"{where}.full_batch"),
            learning_rate_schedule=_string(
                table["learning_rate_schedule"], f"{where}.learning_rate_schedule"
            ),
            gradient_clipping=_string(
                table["gradient_clipping"], f"{where}.gradient_clipping"
            ),
            aggregation=_string(table["aggregation"], f"{where}.aggregation"),
            validation_seeds=_int_tuple(table["validation_seeds"], f"{where}.validation_seeds"),
            oos_seeds=_int_tuple(table["oos_seeds"], f"{where}.oos_seeds"),
            baseline_head_id=_string(table["baseline_head_id"], f"{where}.baseline_head_id"),
            baseline_neural_id=_string(table["baseline_neural_id"], f"{where}.baseline_neural_id"),
            initial_df_floor=_integer(table["initial_df_floor"], f"{where}.initial_df_floor"),
            cpi_only_loss_weight=_number(
                table["cpi_only_loss_weight"], f"{where}.cpi_only_loss_weight"
            ),
            forecast_all_base_loss_weight=_number(
                table["forecast_all_base_loss_weight"],
                f"{where}.forecast_all_base_loss_weight",
            ),
            sarima_fallback_rule=_string(
                table["sarima_fallback_rule"], f"{where}.sarima_fallback_rule"
            ),
        )


def _constant_value(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> str | int | float | bool | tuple[int, ...]:
    try:
        return table[name]
    except KeyError:
        raise FreezeViolation(f"fixed control {name!r} is missing") from None


def _constant_int(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> int:
    value = _constant_value(table, name)
    if type(value) is not int:
        raise FreezeViolation(f"fixed control {name!r} must be an integer")
    return value


def _constant_float(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> float:
    value = _constant_value(table, name)
    if type(value) is int:
        return float(value)
    if type(value) is not float:
        raise FreezeViolation(f"fixed control {name!r} must be a number")
    return value


def _constant_text(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> str:
    value = _constant_value(table, name)
    if type(value) is not str:
        raise FreezeViolation(f"fixed control {name!r} must be a string")
    return value


def _constant_bool(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> bool:
    value = _constant_value(table, name)
    if type(value) is not bool:
        raise FreezeViolation(f"fixed control {name!r} must be a bool")
    return value


def _constant_int_tuple(
    table: Mapping[str, str | int | float | bool | tuple[int, ...]], name: str
) -> tuple[int, ...]:
    value = _constant_value(table, name)
    if not isinstance(value, tuple):
        raise FreezeViolation(f"fixed control {name!r} must be a tuple of integers")
    return value


def _policy_differences(recorded: FixedPolicy, approved: FixedPolicy) -> tuple[str, ...]:
    """Name every field where the recorded policy departs from the approved one."""
    differences: list[str] = []
    for name in _POLICY_FIELDS:
        left = getattr(recorded, name)
        right = getattr(approved, name)
        if left != right:
            differences.append(f"{name}: recorded {left!r} but the approved policy has {right!r}")
    return tuple(differences)


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FreezeManifests:
    """The code, data, backend and two frozen-determination manifests.

    ``stationarity_digest`` covers the frozen Arm-1 levels/diff determination and
    ``overlap_pairs_digest`` the registered 30-node panel's overlap pairs; both
    are fixed scientific inputs, so the guard treats them exactly like the code
    and data digests rather than as data-dependent details.
    """

    code_digest: str
    data_digest: str
    backend_digest: str
    stationarity_digest: str
    overlap_pairs_digest: str

    def __post_init__(self) -> None:
        for name in _MANIFEST_FIELDS:
            _require_digest(f"manifest {name}", getattr(self, name))

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _MANIFEST_FIELDS}

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "manifests") -> FreezeManifests:
        table = _object(document, where)
        _keys(table, _MANIFEST_FIELDS, where)
        return cls(
            code_digest=_string(table["code_digest"], f"{where}.code_digest"),
            data_digest=_string(table["data_digest"], f"{where}.data_digest"),
            backend_digest=_string(table["backend_digest"], f"{where}.backend_digest"),
            stationarity_digest=_string(
                table["stationarity_digest"], f"{where}.stationarity_digest"
            ),
            overlap_pairs_digest=_string(
                table["overlap_pairs_digest"], f"{where}.overlap_pairs_digest"
            ),
        )

    def differences(self, approved: FreezeManifests) -> tuple[str, ...]:
        return tuple(
            f"{name}: recorded {getattr(self, name)!r} but the expected context has "
            f"{getattr(approved, name)!r}"
            for name in _MANIFEST_FIELDS
            if getattr(self, name) != getattr(approved, name)
        )


# ---------------------------------------------------------------------------
# Per-cell evidence
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OriginSet:
    """The expected and evaluated origins and the shared scoring mask.

    ``scored`` indexes ``evaluated``.  ``mask_digest`` is recomputed from the
    origin labels and the mask vector on construction, so it is always
    consistent with the values beside it; a mask that differs from the approved
    one is caught by ``ExpectedContext.masks``, not by this digest.
    """

    expected: tuple[str, ...]
    evaluated: tuple[str, ...]
    scored: tuple[int, ...]
    mask_digest: str = ""

    def __post_init__(self) -> None:
        _require_text_tuple("origins expected", self.expected)
        _require_text_tuple("origins evaluated", self.evaluated)
        if not isinstance(self.scored, tuple) or not self.scored:
            raise FreezeViolation("origins scored must be a nonempty tuple of indices")
        previous = -1
        for index in self.scored:
            if type(index) is not int or index < 0:
                raise FreezeViolation("origins scored must hold non-negative integer indices")
            if index <= previous:
                raise FreezeViolation("origins scored must be strictly increasing")
            if index >= len(self.evaluated):
                raise FreezeViolation(
                    f"origins scored index {index} is outside {len(self.evaluated)} evaluated origins"
                )
            previous = index
        missing = [origin for origin in self.expected if origin not in self.evaluated]
        if missing:
            raise FreezeViolation(f"expected origins {missing} were not evaluated")
        object.__setattr__(self, "mask_digest", _digest(self._mask_payload()))

    def _mask_vector(self) -> list[bool]:
        scored = set(self.scored)
        return [index in scored for index in range(len(self.evaluated))]

    def _mask_payload(self) -> dict[str, object]:
        return {"origins": list(self.evaluated), "mask": self._mask_vector()}

    def to_dict(self) -> dict[str, object]:
        return {
            "expected": list(self.expected),
            "evaluated": list(self.evaluated),
            "scored": list(self.scored),
            "mask_digest": self.mask_digest,
        }

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "origins") -> OriginSet:
        table = _object(document, where)
        _keys(table, ("expected", "evaluated", "scored", "mask_digest"), where)
        resolved = cls(
            expected=_text_tuple(table["expected"], f"{where}.expected"),
            evaluated=_text_tuple(table["evaluated"], f"{where}.evaluated"),
            scored=_int_tuple(table["scored"], f"{where}.scored"),
        )
        recorded = _string(table["mask_digest"], f"{where}.mask_digest")
        if recorded != resolved.mask_digest:
            raise FreezeViolation(
                f"{where}.mask_digest does not match the recorded origins and mask"
            )
        return resolved


@dataclass(frozen=True, slots=True)
class MaseReference:
    """The MASE denominator identity: one reference per fold and horizon.

    Spec 2.3 fixes the matched-random-walk in-sample denominator as a common
    reference, not a candidate-specific row subset, and asks for the reference
    and the scoring-mask digest to be stored.  This record is that identity.
    """

    reference_id: str
    scale_rule: str
    sample_start: str
    sample_end: str
    digest: str

    def __post_init__(self) -> None:
        _require_text("mase reference_id", self.reference_id)
        _require_text("mase scale_rule", self.scale_rule)
        _require_text("mase sample_start", self.sample_start)
        _require_text("mase sample_end", self.sample_end)
        _require_digest("mase digest", self.digest)

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_id": self.reference_id,
            "scale_rule": self.scale_rule,
            "sample_start": self.sample_start,
            "sample_end": self.sample_end,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "mase_reference") -> MaseReference:
        table = _object(document, where)
        _keys(
            table,
            ("reference_id", "scale_rule", "sample_start", "sample_end", "digest"),
            where,
        )
        return cls(
            reference_id=_string(table["reference_id"], f"{where}.reference_id"),
            scale_rule=_string(table["scale_rule"], f"{where}.scale_rule"),
            sample_start=_string(table["sample_start"], f"{where}.sample_start"),
            sample_end=_string(table["sample_end"], f"{where}.sample_end"),
            digest=_string(table["digest"], f"{where}.digest"),
        )


@dataclass(frozen=True, slots=True)
class GraphProvenance:
    """Candidate, raw and final graph digests for the chosen floor.

    Spec A.3.3 asks for one publication per floor, so every cell carries its own
    block with the floor that produced it, and ``CellFreeze`` refuses a block
    whose floor is not the selected configuration's floor.  The three digests
    are recorded separately so a record cannot collapse them into a single
    default that pretends every floor produced the same graph.

    Identical ``final_digest`` values across two floors are *not* a defect: spec
    A.3.3 fixes the digest to the graph rather than to the floor, so two floors
    that both fall back to the lag-1 Spearman graph — or whose extra admitted
    pairs do not survive BH — legitimately publish the same graph.  The same
    horizon's two supervision arms are tuned independently and share one graph,
    so this is reachable in a correct freeze and is therefore not refused.
    """

    df_floor: int
    candidate_digest: str
    raw_digest: str
    final_digest: str
    fallback_used: bool
    fallback_rule: str
    fallback_min_observations: int

    def __post_init__(self) -> None:
        _require_positive_int("graph df_floor", self.df_floor)
        _require_digest("graph candidate_digest", self.candidate_digest)
        _require_digest("graph raw_digest", self.raw_digest)
        _require_digest("graph final_digest", self.final_digest)
        _require_bool("graph fallback_used", self.fallback_used)
        _require_text("graph fallback_rule", self.fallback_rule)
        _require_positive_int("graph fallback_min_observations", self.fallback_min_observations)

    def to_dict(self) -> dict[str, object]:
        return {
            "df_floor": self.df_floor,
            "candidate_digest": self.candidate_digest,
            "raw_digest": self.raw_digest,
            "final_digest": self.final_digest,
            "fallback_used": self.fallback_used,
            "fallback_rule": self.fallback_rule,
            "fallback_min_observations": self.fallback_min_observations,
        }

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "graph") -> GraphProvenance:
        table = _object(document, where)
        _keys(
            table,
            (
                "df_floor",
                "candidate_digest",
                "raw_digest",
                "final_digest",
                "fallback_used",
                "fallback_rule",
                "fallback_min_observations",
            ),
            where,
        )
        return cls(
            df_floor=_integer(table["df_floor"], f"{where}.df_floor"),
            candidate_digest=_string(table["candidate_digest"], f"{where}.candidate_digest"),
            raw_digest=_string(table["raw_digest"], f"{where}.raw_digest"),
            final_digest=_string(table["final_digest"], f"{where}.final_digest"),
            fallback_used=_boolean(table["fallback_used"], f"{where}.fallback_used"),
            fallback_rule=_string(table["fallback_rule"], f"{where}.fallback_rule"),
            fallback_min_observations=_integer(
                table["fallback_min_observations"], f"{where}.fallback_min_observations"
            ),
        )


@dataclass(frozen=True, slots=True)
class SelectedConfig:
    """The selected configuration of one cell: a complete joint setting.

    The head row, the neural row, lambda and the df floor are the only tuned
    values.  ``head`` and ``neural`` are the registry's own immutable rows, so a
    value and its preassigned id cannot drift apart inside the record.
    """

    head: HeadProfile
    neural: NeuralProfile | V2NeuralProfile
    lambda_weight: float
    df_floor: int

    def __post_init__(self) -> None:
        if not isinstance(self.head, HeadProfile):
            raise FreezeViolation("selected head must be a registry HeadProfile row")
        if not isinstance(self.neural, (NeuralProfile, V2NeuralProfile)):
            raise FreezeViolation("selected neural must be a registry NeuralProfile or V2NeuralProfile row")
        if _require_finite_float("selected lambda", self.lambda_weight) not in APPROVED_LAMBDAS:
            raise FreezeViolation(
                f"selected lambda {self.lambda_weight!r} is not one of {sorted(APPROVED_LAMBDAS)}"
            )
        if _require_positive_int("selected df_floor", self.df_floor) not in DF_FLOORS:
            raise FreezeViolation(f"selected df floor {self.df_floor!r} is not one of {DF_FLOORS}")

    @property
    def composite_id(self) -> str:
        """The registered id for this exact combination."""
        if isinstance(self.neural, V2NeuralProfile):
            return self.neural.candidate_id
        return f"C-{self.head.candidate_id}-{self.neural.candidate_id}-G{self.df_floor:02d}"

    def settings(self) -> tuple[HeadProfile, NeuralProfile | V2NeuralProfile, float, int]:
        """The four tuned settings, in the form a candidate id decodes into."""
        return (self.head, self.neural, self.lambda_weight, self.df_floor)

    def to_dict(self) -> dict[str, object]:
        return {
            "head": self.head.to_dict(),
            "neural": self.neural.to_dict(),
            "lambda": self.lambda_weight,
            "df_floor": self.df_floor,
        }

    @classmethod
    def from_dict(
        cls,
        document: JSONValue,
        where: str = "selected",
        *,
        variant: FreezeVariant | None = None,
    ) -> SelectedConfig:
        table = _object(document, where)
        _keys(table, ("head", "neural", "lambda", "df_floor"), where)
        head_table = _object(table["head"], f"{where}.head")
        _keys(head_table, ("candidate_id", "short_lag_count", "volatility_window"), f"{where}.head")
        neural_table = _object(table["neural"], f"{where}.neural")
        head = HeadProfile(
            candidate_id=_string(head_table["candidate_id"], f"{where}.head.candidate_id"),
            short_lag_count=_integer(
                head_table["short_lag_count"], f"{where}.head.short_lag_count"
            ),
            volatility_window=_integer(
                head_table["volatility_window"], f"{where}.head.volatility_window"
            ),
        )
        if variant is not None and variant.network == "v2":
            _keys(
                neural_table,
                (
                    "candidate_id",
                    "learning_rate",
                    "weight_decay",
                    "epochs",
                    "rgat_layers",
                    "lags",
                    "width",
                    "shared_dropout",
                ),
                f"{where}.neural",
            )
            neural: NeuralProfile | V2NeuralProfile = V2NeuralProfile(
                candidate_id=_string(
                    neural_table["candidate_id"], f"{where}.neural.candidate_id"
                ),
                learning_rate=_number(
                    neural_table["learning_rate"], f"{where}.neural.learning_rate"
                ),
                weight_decay=_number(
                    neural_table["weight_decay"], f"{where}.neural.weight_decay"
                ),
                epochs=_integer(neural_table["epochs"], f"{where}.neural.epochs"),
                rgat_layers=_integer(
                    neural_table["rgat_layers"], f"{where}.neural.rgat_layers"
                ),
                lags=_integer(neural_table["lags"], f"{where}.neural.lags"),
                width=_integer(neural_table["width"], f"{where}.neural.width"),
                shared_dropout=_number(
                    neural_table["shared_dropout"], f"{where}.neural.shared_dropout"
                ),
            )
        else:
            _keys(
                neural_table,
                ("candidate_id", "learning_rate", "width", "shared_dropout", "epochs"),
                f"{where}.neural",
            )
            neural = NeuralProfile(
                candidate_id=_string(
                    neural_table["candidate_id"], f"{where}.neural.candidate_id"
                ),
                learning_rate=_number(
                    neural_table["learning_rate"], f"{where}.neural.learning_rate"
                ),
                width=_integer(neural_table["width"], f"{where}.neural.width"),
                shared_dropout=_number(
                    neural_table["shared_dropout"], f"{where}.neural.shared_dropout"
                ),
                epochs=_integer(neural_table["epochs"], f"{where}.neural.epochs"),
            )
        return cls(
            head=head,
            neural=neural,
            lambda_weight=_number(table["lambda"], f"{where}.lambda"),
            df_floor=_integer(table["df_floor"], f"{where}.df_floor"),
        )


@dataclass(frozen=True, slots=True)
class DecodedCandidate:
    """A candidate id resolved into the exact settings it names.

    A freeze must be able to say "the winner is the configuration that was
    selected" without comparing id strings, because two legal id forms name the
    same configuration: an initial profile (``I-N9``) and a composite
    (``C-A4-N9-G30``) both mean head A4, neural row N9, lambda 0 or the
    forecast-all base weight, and df floor 30.  An initial profile names no head
    and no floor because the initial-profile stage fixes both.
    """

    head: HeadProfile
    neural: NeuralProfile
    lambda_weight: float
    df_floor: int

    def __post_init__(self) -> None:
        if not isinstance(self.head, HeadProfile):
            raise FreezeViolation("a decoded candidate needs a registry HeadProfile row")
        if not isinstance(self.neural, NeuralProfile):
            raise FreezeViolation("a decoded candidate needs a registry NeuralProfile row")
        if _require_finite_float("decoded lambda", self.lambda_weight) not in APPROVED_LAMBDAS:
            raise FreezeViolation(
                f"decoded lambda {self.lambda_weight!r} is not one of {sorted(APPROVED_LAMBDAS)}"
            )
        if _require_positive_int("decoded df_floor", self.df_floor) not in DF_FLOORS:
            raise FreezeViolation(
                f"decoded df floor {self.df_floor!r} is not one of {DF_FLOORS}"
            )

    def settings(self) -> tuple[HeadProfile, NeuralProfile, float, int]:
        """The four tuned settings, comparable with :meth:`SelectedConfig.settings`."""
        return (self.head, self.neural, self.lambda_weight, self.df_floor)

    def to_dict(self) -> dict[str, object]:
        return {
            "head": self.head.to_dict(),
            "neural": self.neural.to_dict(),
            "lambda": self.lambda_weight,
            "df_floor": self.df_floor,
        }


_COMPOSITE_CANDIDATE: Final = re.compile(
    r"\AC-(?P<head>[A-Z][A-Z0-9]*[0-9])-(?P<neural>[A-Z][A-Z0-9]*[0-9])-G(?P<floor>[0-9]{2})\Z"
)


def decode_candidate_id(candidate_id: str, *, supervision: Supervision) -> DecodedCandidate:
    """Decode a ``C-…`` or ``I-…`` candidate id into the settings it names.

    The two legal forms are the composite ``C-<head>-<profile>-G<floor>`` and the
    initial profile ``I-<profile>`` — the grammar the staged search emits and
    ``tuning.candidate_ids`` owns.  An initial profile names no head and no
    floor: the initial-profile stage evaluates every A.11.1 row at the baseline
    A4 head and df floor 30, so ``I-N9`` and ``I-F15`` are candidates and
    ``I-A4-N9`` is not.

    The lambda an id does not spell out comes from ``supervision``: the twelve
    A.11.1 neural rows run at the forecast-all base weight, or at the CPI-only
    weight in a CPI-only cell.  The six forecast-all additions (``F13``…``F18``)
    name their own lambda and exist in the forecast-all arm only.  Anything that
    does not resolve to an approved row is refused rather than guessed at.
    """
    if not isinstance(candidate_id, str):
        raise FreezeViolation("a candidate id must be a string")
    if supervision not in SUPERVISIONS:
        raise FreezeViolation(f"candidate supervision must be one of {SUPERVISIONS}")
    composite = _COMPOSITE_CANDIDATE.fullmatch(candidate_id)
    initial = INITIAL_PROFILE_ID.fullmatch(candidate_id)
    if composite is not None:
        floor = int(composite.group("floor"))
        head_id = composite.group("head")
        neural_id = composite.group("neural")
    elif initial is not None:
        floor = INITIAL_DF_FLOOR
        head_id = BASELINE_HEAD_ID
        neural_id = initial.group("neural")
    else:
        raise FreezeViolation(
            f"candidate id {candidate_id!r} is neither C-<head>-<profile>-G<floor> nor "
            "I-<profile> (an initial profile names no head and no floor: 'I-N9', 'I-F15')"
        )
    if floor not in DF_FLOORS:
        raise FreezeViolation(
            f"candidate id {candidate_id!r} names df floor {floor}, which is not one of "
            f"{list(DF_FLOORS)}"
        )
    head = next((row for row in HEAD_PROFILES if row.candidate_id == head_id), None)
    if head is None:
        raise FreezeViolation(
            f"candidate id {candidate_id!r} names head {head_id!r}, which is not an "
            f"approved A.7.1 row ({[row.candidate_id for row in HEAD_PROFILES]})"
        )
    try:
        weight = profile_lambda(neural_id, supervision)
        base_id = base_neural_id(neural_id)
    except ContractViolation as error:
        raise FreezeViolation(
            f"candidate id {candidate_id!r} names neural {neural_id!r}, which is not an "
            f"approved A.11.1 row ({[row.candidate_id for row in NEURAL_PROFILES]} or "
            f"{[row.candidate_id for row in FORECAST_ALL_PROFILES]})"
        ) from error
    neural = next(row for row in NEURAL_PROFILES if row.candidate_id == base_id)
    return DecodedCandidate(head=head, neural=neural, lambda_weight=weight, df_floor=floor)


@dataclass(frozen=True, slots=True)
class SelectionTrace:
    """The evaluated union and its losses, enough to re-derive the winner.

    ``select_min_mse`` is re-run on construction, so a trace whose recorded
    winner is not the minimum eligible pooled MSE cannot exist.  That is what
    makes the freeze refuse a post-freeze retune: a candidate added or improved
    after the fact would change the winner, not just the evidence.
    """

    evaluations: tuple[Evaluation, ...]
    winner: str

    def __post_init__(self) -> None:
        if not isinstance(self.evaluations, tuple) or not self.evaluations:
            raise FreezeViolation("selection trace must hold at least one evaluation")
        for item in self.evaluations:
            if not isinstance(item, Evaluation):
                raise FreezeViolation("selection trace entries must be Evaluation records")
        reproduced = select_min_mse(self.evaluations)
        if reproduced != self.winner:
            raise FreezeViolation(
                f"selection trace records {self.winner!r} but the minimum eligible "
                f"pooled MSE is {reproduced!r}"
            )

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(sorted(item.candidate_id for item in self.evaluations))

    def to_dict(self) -> dict[str, object]:
        return {
            "evaluations": [
                {
                    "candidate_id": item.candidate_id,
                    # An unavailable loss is ``null``: a diverged candidate has no finite
                    # pooled MSE, and ``Infinity`` is neither valid JSON nor hashable by
                    # the record's own canonical encoder.
                    "loss": item.loss if math.isfinite(item.loss) else None,
                    "complete": item.complete,
                }
                for item in self.evaluations
            ],
            "winner": self.winner,
        }

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "selection") -> SelectionTrace:
        table = _object(document, where)
        _keys(table, ("evaluations", "winner"), where)
        evaluations: list[Evaluation] = []
        for index, item in enumerate(_array(table["evaluations"], f"{where}.evaluations")):
            entry_where = f"{where}.evaluations[{index}]"
            entry = _object(item, entry_where)
            _keys(entry, ("candidate_id", "loss", "complete"), entry_where)
            recorded = entry["loss"]
            evaluations.append(
                Evaluation(
                    candidate_id=_string(entry["candidate_id"], f"{entry_where}.candidate_id"),
                    loss=(
                        math.inf
                        if recorded is None
                        else _number(recorded, f"{entry_where}.loss")
                    ),
                    complete=_boolean(entry["complete"], f"{entry_where}.complete"),
                )
            )
        return cls(
            evaluations=tuple(evaluations),
            winner=_string(table["winner"], f"{where}.winner"),
        )


@dataclass(frozen=True, slots=True)
class CellFreeze:
    """One selected cell and the evidence that selected it."""

    cell: Cell
    selected_candidate_id: str
    selected: SelectedConfig
    candidate_ids: tuple[str, ...]
    selection: SelectionTrace
    folds: tuple[int, ...]
    seeds: tuple[int, ...]
    origins: OriginSet
    mase_reference: MaseReference
    graph: GraphProvenance
    results_digest: str
    evidence_digest: str
    lock: Mapping[int, SelectionTrace] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cell, Cell):
            raise FreezeViolation("cell freeze must name a tuning Cell")
        _require_text("cell selected_candidate_id", self.selected_candidate_id)
        if not isinstance(self.selected, SelectedConfig):
            raise FreezeViolation("cell freeze must carry a SelectedConfig")
        if not isinstance(self.selection, SelectionTrace):
            raise FreezeViolation("cell freeze must carry a SelectionTrace")
        if not isinstance(self.origins, OriginSet):
            raise FreezeViolation("cell freeze must carry an OriginSet")
        if not isinstance(self.mase_reference, MaseReference):
            raise FreezeViolation("cell freeze must carry a MaseReference")
        if not isinstance(self.graph, GraphProvenance):
            raise FreezeViolation("cell freeze must carry GraphProvenance")
        if not isinstance(self.candidate_ids, tuple) or not self.candidate_ids:
            raise FreezeViolation("cell freeze must record the evaluated candidate ids")
        if tuple(sorted(self.candidate_ids)) != self.candidate_ids:
            raise FreezeViolation("cell freeze candidate ids must be sorted")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise FreezeViolation("cell freeze candidate ids must be unique")
        if self.selection.candidate_ids != self.candidate_ids:
            raise FreezeViolation(
                "cell freeze candidate ids must match the selection trace's evaluated union"
            )
        if self.selection.winner != self.selected_candidate_id:
            raise FreezeViolation(
                "cell freeze selected candidate must be the selection trace's winner"
            )
        _require_int_tuple("cell folds", self.folds)
        ensure_validation_boundary(self.folds)
        _require_int_tuple("cell seeds", self.seeds)
        if self.graph.df_floor != self.selected.df_floor:
            raise FreezeViolation(
                "graph provenance floor must be the floor the selected configuration used"
            )
        if self.cell.supervision == "cpi_only":
            if self.selected.lambda_weight != CPI_ONLY_LOSS_WEIGHT:
                raise FreezeViolation(
                    "a CPI-only cell is fixed at the policy's CPI-only loss weight"
                )
        elif self.selected.lambda_weight not in FORECAST_ALL_LAMBDAS:
            raise FreezeViolation(
                f"a forecast-all cell must use one of {sorted(FORECAST_ALL_LAMBDAS)}"
            )
        _require_digest("cell results_digest", self.results_digest)
        _require_digest("cell evidence_digest", self.evidence_digest)
        if self.lock is not None:
            if not self.lock:
                raise FreezeViolation("a v2 cell lock must name at least one depth")
            for depth, trace in self.lock.items():
                if type(depth) is not int or depth < 1:
                    raise FreezeViolation(f"lock depth {depth!r} must be a positive integer")
                if not isinstance(trace, SelectionTrace):
                    raise FreezeViolation("lock entries must be SelectionTrace records")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "cell": self.cell.to_dict(),
            "selected_candidate_id": self.selected_candidate_id,
            "selected": self.selected.to_dict(),
            "candidate_ids": list(self.candidate_ids),
            "selection": self.selection.to_dict(),
            "folds": list(self.folds),
            "seeds": list(self.seeds),
            "origins": self.origins.to_dict(),
            "mase_reference": self.mase_reference.to_dict(),
            "graph": self.graph.to_dict(),
            "results_digest": self.results_digest,
            "evidence_digest": self.evidence_digest,
        }
        if self.lock is not None:
            payload["lock"] = {
                str(depth): trace.to_dict() for depth, trace in sorted(self.lock.items())
            }
        return payload

    @classmethod
    def from_dict(
        cls,
        document: JSONValue,
        where: str = "cell",
        *,
        variant: FreezeVariant | None = None,
    ) -> CellFreeze:
        table = _object(document, where)
        expected: tuple[str, ...] = (
            "cell",
            "selected_candidate_id",
            "selected",
            "candidate_ids",
            "selection",
            "folds",
            "seeds",
            "origins",
            "mase_reference",
            "graph",
            "results_digest",
            "evidence_digest",
        )
        if variant is not None and variant.network == "v2":
            expected = expected + ("lock",)
        _keys(table, expected, where)
        lock: Mapping[int, SelectionTrace] | None = None
        if variant is not None and variant.network == "v2":
            lock_table = _object(table["lock"], f"{where}.lock")
            parsed: dict[int, SelectionTrace] = {}
            for key, value in lock_table.items():
                depth = int(key) if isinstance(key, str) and key.isdigit() else key
                if type(depth) is not int:
                    raise FreezeViolation(f"{where}.lock keys must be integer depths")
                parsed[depth] = SelectionTrace.from_dict(value, f"{where}.lock[{depth}]")
            lock = parsed
        return cls(
            cell=_cell_from_document(table["cell"], f"{where}.cell"),
            selected_candidate_id=_string(
                table["selected_candidate_id"], f"{where}.selected_candidate_id"
            ),
            selected=SelectedConfig.from_dict(
                table["selected"], f"{where}.selected", variant=variant
            ),
            candidate_ids=_text_tuple(table["candidate_ids"], f"{where}.candidate_ids"),
            selection=SelectionTrace.from_dict(table["selection"], f"{where}.selection"),
            folds=_int_tuple(table["folds"], f"{where}.folds"),
            seeds=_int_tuple(table["seeds"], f"{where}.seeds"),
            origins=OriginSet.from_dict(table["origins"], f"{where}.origins"),
            mase_reference=MaseReference.from_dict(
                table["mase_reference"], f"{where}.mase_reference"
            ),
            graph=GraphProvenance.from_dict(table["graph"], f"{where}.graph"),
            results_digest=_string(table["results_digest"], f"{where}.results_digest"),
            evidence_digest=_string(table["evidence_digest"], f"{where}.evidence_digest"),
            lock=lock,
        )


type BenchmarkStatus = Literal["selected", "not_evaluated"]


@dataclass(frozen=True, slots=True)
class BenchmarkFreeze:
    """One tuned benchmark row for one horizon, selected or explicitly blocked.

    ``status="not_evaluated"`` is a first-class outcome, not an omission: a
    missing ``(family, h)`` is recorded as blocked with its reason rather than
    as an invented winner. A selected bridge row is a completed selection — the
    6a.2.4 adapter exists — and is recorded the same way as SARIMA and XGBoost.
    """

    benchmark_id: str
    horizon: int
    status: BenchmarkStatus
    candidate_id: str | None
    detail: str
    results_digest: str | None

    def __post_init__(self) -> None:
        _require_text("benchmark benchmark_id", self.benchmark_id)
        if self.benchmark_id not in BENCHMARK_IDS:
            raise FreezeViolation(
                f"benchmark id {self.benchmark_id!r} must be one of {BENCHMARK_IDS}"
            )
        if _require_positive_int("benchmark horizon", self.horizon) not in HORIZONS:
            raise FreezeViolation(f"benchmark horizon must be one of {HORIZONS}")
        if self.status not in ("selected", "not_evaluated"):
            raise FreezeViolation(f"unknown benchmark status {self.status!r}")
        _require_text("benchmark detail", self.detail)
        if self.status == "selected":
            _require_text("benchmark candidate_id", self.candidate_id)
            _require_digest("benchmark results_digest", self.results_digest)
        else:
            if self.candidate_id is not None or self.results_digest is not None:
                raise FreezeViolation(
                    "a not_evaluated benchmark row must not carry a candidate or a results digest"
                )

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark_id": self.benchmark_id,
            "horizon": self.horizon,
            "status": self.status,
            "candidate_id": self.candidate_id,
            "detail": self.detail,
            "results_digest": self.results_digest,
        }

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "benchmark") -> BenchmarkFreeze:
        table = _object(document, where)
        _keys(
            table,
            ("benchmark_id", "horizon", "status", "candidate_id", "detail", "results_digest"),
            where,
        )
        status = _string(table["status"], f"{where}.status")
        if status not in ("selected", "not_evaluated"):
            raise FreezeViolation(f"{where}.status must be 'selected' or 'not_evaluated'")
        candidate = table["candidate_id"]
        results = table["results_digest"]
        return cls(
            benchmark_id=_string(table["benchmark_id"], f"{where}.benchmark_id"),
            horizon=_integer(table["horizon"], f"{where}.horizon"),
            status=cast(BenchmarkStatus, status),
            candidate_id=None if candidate is None else _string(candidate, f"{where}.candidate_id"),
            detail=_string(table["detail"], f"{where}.detail"),
            results_digest=None if results is None else _string(results, f"{where}.results_digest"),
        )


@dataclass(frozen=True, slots=True)
class PlanIdentity:
    """Which approved plan record the selection came from, by name and digest."""

    name: str
    digest: str

    def __post_init__(self) -> None:
        _require_text("plan name", self.name)
        _require_digest("plan digest", self.digest)

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "digest": self.digest}

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "plan") -> PlanIdentity:
        table = _object(document, where)
        _keys(table, ("name", "digest"), where)
        return cls(
            name=_string(table["name"], f"{where}.name"),
            digest=_string(table["digest"], f"{where}.digest"),
        )


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FreezeVariant:
    """Optional top-level freeze key. Absent means v1 original; present is parsed exactly.

    A missing ``screen`` means ``"original"``. v2 original keeps keys
    ``(network, network_policy)``. v1.1 is ``(network, screen, screen_policy)``.
    v2.1 is the v2 block plus ``screen`` and ``screen_policy``.
    """

    network: str
    network_policy: Mapping[str, object] | None = None
    screen: str = "original"
    screen_policy: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.network not in ("v1", "v2"):
            raise FreezeViolation(f"freeze variant network must be 'v1' or 'v2'; got {self.network!r}")
        if self.screen not in ("original", "power"):
            raise FreezeViolation(f"freeze variant screen must be 'original' or 'power'; got {self.screen!r}")
        if self.network == "v1" and self.screen != "power":
            raise FreezeViolation("a v1 variant is only valid for screen='power'")
        if self.network == "v2":
            if not isinstance(self.network_policy, Mapping) or not self.network_policy:
                raise FreezeViolation("freeze variant needs a network_policy object")
        elif self.network_policy is not None:
            raise FreezeViolation("a v1.1 variant has no network_policy")
        if self.screen == "power":
            if not isinstance(self.screen_policy, Mapping) or not self.screen_policy:
                raise FreezeViolation("a power variant needs a screen_policy object")
        elif self.screen_policy is not None:
            raise FreezeViolation("an original-screen variant has no screen_policy")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"network": self.network}
        if self.network_policy is not None:
            payload["network_policy"] = dict(self.network_policy)
        if self.screen != "original":
            payload["screen"] = self.screen
            payload["screen_policy"] = dict(self.screen_policy or {})
        return payload

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "variant") -> FreezeVariant:
        table = _object(document, where)
        network = _string(table["network"], f"{where}.network")
        screen_raw = table.get("screen")
        if screen_raw is None:
            _keys(table, ("network", "network_policy"), where)
            policy = _object(table["network_policy"], f"{where}.network_policy")
            return cls(network=network, network_policy=dict(policy), screen="original")
        screen = _string(screen_raw, f"{where}.screen")
        if network == "v1":
            _keys(table, ("network", "screen", "screen_policy"), where)
            policy = _object(table["screen_policy"], f"{where}.screen_policy")
            return cls(network="v1", screen=screen, screen_policy=dict(policy))
        _keys(table, ("network", "network_policy", "screen", "screen_policy"), where)
        network_policy = _object(table["network_policy"], f"{where}.network_policy")
        screen_policy = _object(table["screen_policy"], f"{where}.screen_policy")
        return cls(
            network=network,
            network_policy=dict(network_policy),
            screen=screen,
            screen_policy=dict(screen_policy),
        )


@dataclass(frozen=True, slots=True)
class FreezeRecord:
    """One immutable freeze: every selected cell, benchmark row and manifest.

    ``freeze_digest`` is derived in ``__post_init__`` from the canonical JSON of
    every other field, so a record cannot be constructed with a stale hash and a
    ``dataclasses.replace`` of a scientific field produces a *self-consistent*
    record whose new hash says nothing about approval — which is exactly why
    verification needs ``ExpectedContext``.
    """

    freeze_id: str
    plan: PlanIdentity
    registry_digest: str
    policy: FixedPolicy
    cells: tuple[CellFreeze, ...]
    benchmarks: tuple[BenchmarkFreeze, ...]
    manifests: FreezeManifests
    complete: bool
    test_only: bool
    selection_sha256: str
    selection_started_at_utc: str
    variant: FreezeVariant | None = None
    schema: str = FREEZE_SCHEMA
    freeze_digest: str = field(init=False, default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.schema != FREEZE_SCHEMA:
            raise FreezeViolation(f"freeze schema must be {FREEZE_SCHEMA!r}; got {self.schema!r}")
        _require_text("freeze_id", self.freeze_id)
        if not isinstance(self.plan, PlanIdentity):
            raise FreezeViolation("freeze must carry a PlanIdentity")
        _require_digest("registry_digest", self.registry_digest)
        if not isinstance(self.policy, FixedPolicy):
            raise FreezeViolation("freeze must carry a FixedPolicy")
        if not isinstance(self.manifests, FreezeManifests):
            raise FreezeViolation("freeze must carry FreezeManifests")
        if not isinstance(self.cells, tuple) or not self.cells:
            raise FreezeViolation("a freeze must record at least one selected cell")
        seen: set[str] = set()
        for item in self.cells:
            if not isinstance(item, CellFreeze):
                raise FreezeViolation("freeze cells must be CellFreeze records")
            if item.cell.cell_id in seen:
                raise FreezeViolation(f"freeze repeats cell {item.cell.cell_id!r}")
            seen.add(item.cell.cell_id)
        if not isinstance(self.benchmarks, tuple):
            raise FreezeViolation("freeze benchmarks must be a tuple")
        pairs: set[tuple[str, int]] = set()
        for entry in self.benchmarks:
            if not isinstance(entry, BenchmarkFreeze):
                raise FreezeViolation("freeze benchmarks must be BenchmarkFreeze records")
            pair = (entry.benchmark_id, entry.horizon)
            if pair in pairs:
                raise FreezeViolation(f"freeze repeats benchmark row {pair}")
            pairs.add(pair)
        _require_bool("freeze complete", self.complete)
        _require_bool("freeze test_only", self.test_only)
        _require_digest("selection_sha256", self.selection_sha256)
        _require_text("selection_started_at_utc", self.selection_started_at_utc)
        if self.variant is not None and not isinstance(self.variant, FreezeVariant):
            raise FreezeViolation("freeze variant must be a FreezeVariant")
        if self.variant is not None and self.variant.network == "v2":
            for item in self.cells:
                if item.lock is None:
                    raise FreezeViolation(
                        f"v2 cell {item.cell.cell_id} must carry a Pass 1 lock"
                    )
        object.__setattr__(self, "freeze_digest", _digest(self._payload()))

    @property
    def cell_ids(self) -> tuple[str, ...]:
        return tuple(item.cell.cell_id for item in self.cells)

    def cell(self, cell: Cell) -> CellFreeze:
        """The frozen record for one cell, refusing a cell this freeze omits."""
        for item in self.cells:
            if item.cell == cell:
                return item
        raise FreezeViolation(
            f"cell {cell.cell_id} is not in freeze {self.freeze_id!r}; it has "
            f"{list(self.cell_ids)}"
        )

    def _payload(self) -> dict[str, object]:
        """Every field the digest covers.

        Values only, and no path.  ``selection_sha256`` and
        ``selection_started_at_utc`` pin the selection file that was frozen.
        They are that file's own identity, not this freeze's clock, so two hosts
        freezing the same file still agree.
        """
        payload: dict[str, object] = {
            "schema": self.schema,
            "freeze_id": self.freeze_id,
            "plan": self.plan.to_dict(),
            "registry_digest": self.registry_digest,
            "policy": self.policy.to_dict(),
            "cells": [item.to_dict() for item in self.cells],
            "benchmarks": [item.to_dict() for item in self.benchmarks],
            "manifests": self.manifests.to_dict(),
            "complete": self.complete,
            "test_only": self.test_only,
            "selection_sha256": self.selection_sha256,
            "selection_started_at_utc": self.selection_started_at_utc,
        }
        if self.variant is not None:
            payload["variant"] = self.variant.to_dict()
        return payload

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        payload["freeze_digest"] = self.freeze_digest
        return payload


def write_freeze(record: FreezeRecord, path: str | Path) -> str:
    """Write ``record`` as canonical JSON and return its freeze digest.

    The file is refused if it already exists: a freeze is immutable, so a second
    write is either a mistake or an attempt to replace evidence.  No path is
    written.  The selection file's SHA-256 and that run's UTC start are values
    in the digest, so two hosts freezing the same file produce the same digest.
    This freeze's own clock is not recorded.
    """
    if not isinstance(record, FreezeRecord):
        raise FreezeViolation("write_freeze needs a FreezeRecord")
    target = Path(path)
    if target.exists():
        raise FreezeViolation(f"refusing to overwrite the existing freeze {target.name!r}")
    text = json.dumps(
        record.to_dict(),
        ensure_ascii=True,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    try:
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text + "\n")
    except FileExistsError as error:
        raise FreezeViolation(f"refusing to overwrite the existing freeze {target.name!r}") from error
    return record.freeze_digest


def load_frozen(path: str | Path) -> FreezeRecord:
    """Parse, shape-check and hash-check a freeze document.

    Unknown fields are refused at every level, so a later policy change cannot
    be smuggled in as an extra key that the reader silently drops.  The recorded
    ``freeze_digest`` is compared with the digest recomputed from the parsed
    values, which is what makes a one-byte edit a refusal rather than a
    differently-scored run.
    """
    target = Path(path)
    try:
        raw = target.read_bytes()
    except OSError:
        raise FreezeViolation(f"freeze file {target.name!r} is unreadable") from None
    try:
        document: JSONValue = decode_json(raw)
    except ValueError:
        raise FreezeViolation(
            f"freeze file {target.name!r} is not canonical finite JSON"
        ) from None
    return record_from_document(document)


def record_from_document(document: JSONValue) -> FreezeRecord:
    """Build a :class:`FreezeRecord` from a parsed JSON document, strictly."""
    table = _object(document, "freeze")
    expected: tuple[str, ...] = (
        "schema",
        "freeze_id",
        "plan",
        "registry_digest",
        "policy",
        "cells",
        "benchmarks",
        "manifests",
        "complete",
        "test_only",
        "selection_sha256",
        "selection_started_at_utc",
        "freeze_digest",
    )
    variant: FreezeVariant | None = None
    if "variant" in table:
        expected = expected + ("variant",)
        variant = FreezeVariant.from_dict(table["variant"], "freeze.variant")
    _keys(table, expected, "freeze")
    record = FreezeRecord(
        schema=_string(table["schema"], "freeze.schema"),
        freeze_id=_string(table["freeze_id"], "freeze.freeze_id"),
        plan=PlanIdentity.from_dict(table["plan"], "freeze.plan"),
        registry_digest=_string(table["registry_digest"], "freeze.registry_digest"),
        policy=FixedPolicy.from_dict(table["policy"], "freeze.policy"),
        cells=tuple(
            CellFreeze.from_dict(item, f"freeze.cells[{index}]", variant=variant)
            for index, item in enumerate(_array(table["cells"], "freeze.cells"))
        ),
        benchmarks=tuple(
            BenchmarkFreeze.from_dict(item, f"freeze.benchmarks[{index}]")
            for index, item in enumerate(_array(table["benchmarks"], "freeze.benchmarks"))
        ),
        manifests=FreezeManifests.from_dict(table["manifests"], "freeze.manifests"),
        complete=_boolean(table["complete"], "freeze.complete"),
        test_only=_boolean(table["test_only"], "freeze.test_only"),
        selection_sha256=_string(table["selection_sha256"], "freeze.selection_sha256"),
        selection_started_at_utc=_string(
            table["selection_started_at_utc"], "freeze.selection_started_at_utc"
        ),
        variant=variant,
    )
    recorded = _string(table["freeze_digest"], "freeze.freeze_digest")
    if recorded != record.freeze_digest:
        raise FreezeViolation(
            "freeze_digest does not match the recorded content: the file was altered after "
            "it was written"
        )
    return record


# ---------------------------------------------------------------------------
# The independent expectation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OriginGeometry:
    """How many folds and origins per fold a cell's evidence must cover."""

    folds: tuple[int, ...]
    origins_per_fold: int

    def __post_init__(self) -> None:
        _require_int_tuple("geometry folds", self.folds)
        _require_positive_int("geometry origins_per_fold", self.origins_per_fold)

    def to_dict(self) -> dict[str, object]:
        return {"folds": list(self.folds), "origins_per_fold": self.origins_per_fold}

    @classmethod
    def from_dict(cls, document: JSONValue, where: str = "geometry") -> OriginGeometry:
        table = _object(document, where)
        _keys(table, ("folds", "origins_per_fold"), where)
        return cls(
            folds=_int_tuple(table["folds"], f"{where}.folds"),
            origins_per_fold=_integer(table["origins_per_fold"], f"{where}.origins_per_fold"),
        )


@dataclass(frozen=True, slots=True)
class ExpectedContext:
    """The approved context a freeze is verified against, supplied by the caller.

    Nothing here is read from the record being checked.  ``approved()`` builds
    the scientific half from the literal registry and the baseline plan record;
    the data-dependent half — manifests, origin geometry and per-cell scoring
    masks — is supplied by whoever has the real inputs, because those are not
    derivable from the registry and must not be taken from the file.
    """

    policy: FixedPolicy
    registry_digest: str
    plan_digest: str
    cells: tuple[Cell, ...]
    heads: Mapping[str, HeadProfile]
    neural: Mapping[str, NeuralProfile]
    df_floors: tuple[int, ...]
    folds: tuple[int, ...]
    manifests: FreezeManifests | None = None
    geometry: Mapping[str, OriginGeometry] | None = None
    masks: Mapping[str, str] | None = None
    variant: FreezeVariant | None = None
    v2_pass2_ids: Mapping[tuple[int, str], tuple[str, ...]] | None = None
    v2_pass1_ids: Mapping[int, tuple[str, ...]] | None = None
    v1_graphs: Mapping[tuple[int, str], GraphProvenance] | None = None
    v1_benchmarks: tuple[BenchmarkFreeze, ...] | None = None
    cell_heads: Mapping[tuple[int, str], HeadProfile] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy, FixedPolicy):
            raise FreezeViolation("expected context needs a FixedPolicy")
        _require_digest("expected registry_digest", self.registry_digest)
        _require_digest("expected plan_digest", self.plan_digest)
        if not isinstance(self.cells, tuple) or not self.cells:
            raise FreezeViolation("expected context needs the approved cells")
        for cell in self.cells:
            if not isinstance(cell, Cell):
                raise FreezeViolation("expected context cells must be Cell records")
        if not self.heads or not self.neural:
            raise FreezeViolation("expected context needs the approved candidate tables")
        _require_int_tuple("expected folds", self.folds)
        if self.manifests is not None and not isinstance(self.manifests, FreezeManifests):
            raise FreezeViolation("expected manifests must be FreezeManifests")
        if self.v1_graphs is not None:
            if not isinstance(self.v1_graphs, Mapping) or not self.v1_graphs:
                raise FreezeViolation("v1_graphs must be a nonempty mapping")
            for graph in self.v1_graphs.values():
                if not isinstance(graph, GraphProvenance):
                    raise FreezeViolation("v1_graphs values must be GraphProvenance")
        if self.v1_benchmarks is not None:
            if not isinstance(self.v1_benchmarks, tuple):
                raise FreezeViolation("v1_benchmarks must be a tuple")
            for item in self.v1_benchmarks:
                if not isinstance(item, BenchmarkFreeze):
                    raise FreezeViolation("v1_benchmarks must be BenchmarkFreeze records")
        if self.variant is not None and self.cell_heads is None:
            raise FreezeViolation("a variant context must bind each frozen v1 cell head")
        if self.cell_heads is not None:
            wanted = {(cell.horizon, cell.supervision) for cell in self.cells}
            if set(self.cell_heads) != wanted or any(
                not isinstance(head, HeadProfile) for head in self.cell_heads.values()
            ):
                raise FreezeViolation("cell_heads must name one HeadProfile for every approved cell")

    @classmethod
    def approved(
        cls,
        *,
        manifests: FreezeManifests | None = None,
        geometry: Mapping[str, OriginGeometry] | None = None,
        masks: Mapping[str, str] | None = None,
        plan: SearchPlan | None = None,
        variant: Mapping[str, object] | FreezeVariant | None = None,
        v1_freeze: FreezeRecord | None = None,
        v1_freeze_path: str | Path | None = None,
        cell_settings: Mapping[tuple[int, str], tuple[HeadProfile, int]] | None = None,
    ) -> ExpectedContext:
        """The approved registry, policy and plan, plus whatever the caller has.

        With no ``variant`` this is today's v1 context. ``variant`` builds the
        v2, v1.1 or v2.1 context from code plus the v1 freeze (heads and floors
        from that freeze, never from the record under check). A missing
        ``screen`` means ``"original"``.
        """
        if variant is None:
            active = SearchPlan.baseline() if plan is None else plan
            return cls(
                policy=FixedPolicy.approved(),
                registry_digest=registry_digest(),
                plan_digest=active.digest,
                cells=all_cells(),
                heads={row.candidate_id: row for row in HEAD_PROFILES},
                neural={row.candidate_id: row for row in NEURAL_PROFILES},
                df_floors=DF_FLOORS,
                folds=VALIDATION_FOLD_IDS,
                manifests=manifests,
                geometry=geometry,
                masks=masks,
            )
        from .power_registry import (
            SCREEN_POLICY,
            build_v11_registry,
            build_v21_registry,
            v11_registry_digest,
            v21_registry_digest,
        )
        from .v2_registry import (
            NETWORK_POLICY,
            build_v2_registry,
            cell_settings_from_v1_cells,
            v2_registry_digest,
            v2_search_plan,
        )

        if isinstance(variant, FreezeVariant):
            parsed = variant
        else:
            screen_raw = variant.get("screen", "original")
            if screen_raw == "power":
                payload: dict[str, object] = {
                    "network": str(variant["network"]),
                    "screen": "power",
                    "screen_policy": dict(SCREEN_POLICY),
                }
                if str(variant["network"]) == "v2":
                    policy_raw = variant.get("network_policy", NETWORK_POLICY)
                    if not isinstance(policy_raw, Mapping):
                        raise FreezeViolation("network_policy must be a mapping")
                    payload["network_policy"] = dict(policy_raw)
                parsed = FreezeVariant.from_dict(as_json_value(payload), "variant")
            else:
                policy_raw = variant.get("network_policy", NETWORK_POLICY)
                if not isinstance(policy_raw, Mapping):
                    raise FreezeViolation("network_policy must be a mapping")
                parsed = FreezeVariant(
                    network=str(variant["network"]),
                    network_policy=dict(policy_raw),
                )
        v1_graphs: dict[tuple[int, str], GraphProvenance] | None = None
        v1_benchmarks = None
        if cell_settings is None:
            record = v1_freeze
            if record is None:
                if v1_freeze_path is None:
                    raise FreezeViolation("v2 requires an explicit v1 freeze record or metadata path")
                path = Path(v1_freeze_path)
                record = load_frozen(path)
            v1_check = check_freeze(record, cls.approved())
            if not v1_check.ok:
                raise FreezeViolation(
                    "the v1 freeze does not match the approved context: "
                    + "; ".join(v1_check.reasons)
                )
            cell_settings = cell_settings_from_v1_cells(record.cells)
            if parsed.screen == "original":
                v1_graphs = {
                    (item.cell.horizon, item.cell.supervision): item.graph
                    for item in record.cells
                }
            v1_benchmarks = tuple(record.benchmarks)
        if parsed.screen == "power" and parsed.network == "v1":
            heads = {key: head for key, (head, _floor) in cell_settings.items()}
            v11 = build_v11_registry(heads)
            active = SearchPlan.baseline() if plan is None else plan
            return cls(
                policy=FixedPolicy.approved(),
                registry_digest=v11_registry_digest(v11),
                plan_digest=active.digest,
                cells=all_cells(),
                heads={row.candidate_id: row for row in HEAD_PROFILES},
                neural={row.candidate_id: row for row in NEURAL_PROFILES},
                df_floors=DF_FLOORS,
                folds=VALIDATION_FOLD_IDS,
                manifests=manifests,
                geometry=geometry,
                masks=masks,
                variant=parsed,
                cell_heads={key: head for key, (head, _floor) in cell_settings.items()},
            )
        if parsed.screen == "power":
            registry = build_v21_registry(cell_settings)
            digest = v21_registry_digest(registry)
        else:
            registry = build_v2_registry(cell_settings)
            digest = v2_registry_digest(registry)
        v2_plan = v2_search_plan()
        v2_plan.validate(extra_digests=(v2_plan.digest,))
        return cls(
            policy=FixedPolicy.approved(),
            registry_digest=digest,
            plan_digest=v2_plan.digest,
            cells=all_cells(),
            heads={row.candidate_id: row for row in HEAD_PROFILES},
            neural={row.candidate_id: row for row in NEURAL_PROFILES},
            df_floors=DF_FLOORS,
            folds=VALIDATION_FOLD_IDS,
            manifests=manifests,
            geometry=geometry,
            masks=masks,
            variant=parsed,
            v2_pass2_ids={
                key: tuple(row.candidate_id for row in registry.pass2_by_cell[key])
                for key in registry.pass2_by_cell
            },
            v1_graphs=v1_graphs,
            v2_pass1_ids={h: tuple(row.candidate_id for row in rows)
                          for h, rows in registry.pass1_by_horizon.items()},
            v1_benchmarks=v1_benchmarks,
            cell_heads={key: head for key, (head, _floor) in cell_settings.items()},
        )


@dataclass(frozen=True, slots=True)
class FreezeCheck:
    """The outcome of verifying a freeze against an external expectation.

    ``ok`` means no contradiction was found between the record and the supplied
    expectation; it is not an approval and authorises nothing on its own.
    ``authorises_real_execution`` is the stronger statement ``require_frozen``
    makes: verified, complete, not test-only, and no expectation left unverified.
    """

    ok: bool
    reasons: tuple[str, ...]
    unverified: tuple[str, ...]
    test_only: bool
    complete: bool
    authorises_real_execution: bool

    def describe(self) -> str:
        if self.ok:
            return "PASS"
        return "FAIL: " + "; ".join(self.reasons)


def _check_v2_horizon_locks(record: FreezeRecord, reasons: list[str]) -> None:
    """Both cells of a horizon carry the same Pass 1 lock (DU-020)."""
    by_horizon: dict[int, dict[str, Mapping[int, SelectionTrace]]] = {}
    for item in record.cells:
        if item.lock is None:
            continue
        by_horizon.setdefault(item.cell.horizon, {})[item.cell.supervision] = item.lock
    for horizon, locks in sorted(by_horizon.items()):
        cpi = locks.get("cpi_only")
        forecast = locks.get("forecast_all")
        if cpi is None or forecast is None:
            continue
        if dict(cpi) != dict(forecast):
            reasons.append(
                f"horizon {horizon}: CPI-only and forecast-all Pass 1 locks differ"
            )


def _check_v2_cell(
    item: CellFreeze,
    expected: ExpectedContext,
    reasons: list[str],
) -> None:
    """Verify a v2 cell: Pass 2 winner, Pass 1 lock, and locked (lr, wd, epochs)."""
    cell_id = item.cell.cell_id
    if item.lock is None:
        reasons.append(f"{cell_id}: v2 cell is missing its Pass 1 lock")
        return
    if not isinstance(item.selected.neural, V2NeuralProfile):
        reasons.append(f"{cell_id}: v2 selected neural is not a V2NeuralProfile")
        return
    try:
        layers, lags, hidden, dropout, lam, floor = decode_pass2_id(item.selected_candidate_id)
    except ContractViolation as error:
        reasons.append(f"{cell_id}: {error}")
        return
    neural = item.selected.neural
    if (
        neural.rgat_layers != layers
        or neural.lags != lags
        or neural.width != hidden
        or neural.shared_dropout != dropout
        or item.selected.lambda_weight != lam
        or item.selected.df_floor != floor
    ):
        reasons.append(
            f"{cell_id}: selected settings do not match Pass 2 id {item.selected_candidate_id!r}"
        )
    from .v2_registry import decode_pass1_id

    if expected.v2_pass1_ids is not None:
        approved = expected.v2_pass1_ids.get(item.cell.horizon, ())
        depths = {decode_pass1_id(candidate)[0] for candidate in approved}
        if set(item.lock) != depths:
            reasons.append(f"{cell_id}: Pass 1 lock depths differ from the approved table")
        for depth, trace in item.lock.items():
            required = {candidate for candidate in approved if decode_pass1_id(candidate)[0] == depth}
            if {row.candidate_id for row in trace.evaluations} != required:
                reasons.append(f"{cell_id}: Pass 1 rows differ from the approved table")
    if layers not in item.lock:
        reasons.append(f"{cell_id}: Pass 1 lock has no depth {layers}")
    for depth, lock_trace in sorted(item.lock.items()):
        reproduced = select_min_mse(lock_trace.evaluations)
        if reproduced != lock_trace.winner:
            reasons.append(
                f"{cell_id}: lock depth {depth} records {lock_trace.winner!r} but the "
                f"minimum is {reproduced!r}"
            )
        try:
            lock_layers, lr, wd, epochs = decode_pass1_id(lock_trace.winner)
        except ContractViolation as error:
            reasons.append(f"{cell_id}: {error}")
            continue
        if lock_layers != depth:
            reasons.append(f"{cell_id}: lock winner depth {lock_layers} is not {depth}")
        if depth == layers and (
            neural.learning_rate != lr
            or neural.weight_decay != wd
            or neural.epochs != epochs
        ):
            reasons.append(
                f"{cell_id}: Pass 2 (lr, wd, epochs) disagree with the Pass 1 lock"
            )
    for evaluation in item.selection.evaluations:
        try:
            row_layers = decode_pass2_id(evaluation.candidate_id)[0]
        except ContractViolation as error:
            reasons.append(f"{cell_id}: {error}")
            continue
        if row_layers not in item.lock:
            reasons.append(
                f"{cell_id}: Pass 2 row {evaluation.candidate_id!r} has no Pass 1 lock"
            )
    if expected.v2_pass2_ids is not None:
        allowed = expected.v2_pass2_ids.get((item.cell.horizon, item.cell.supervision))
        cid = item.selected_candidate_id
        power = expected.variant is not None and expected.variant.screen == "power"
        required = set(allowed or ())
        if power and allowed is not None:
            from .power_registry import floor_cross_ids

            pass2_rows = tuple(
                row for row in item.selection.evaluations if row.candidate_id in required
            )
            try:
                required.update(floor_cross_ids(select_min_mse(pass2_rows)))
            except ContractViolation as error:
                reasons.append(f"{cell_id}: cannot reconstruct the Pass 2 floor cross: {error}")
        if allowed is None or {row.candidate_id for row in item.selection.evaluations} != required:
            reasons.append(f"{cell_id}: Pass 2 rows differ from the approved table")
        if cid not in required:
            reasons.append(
                f"{cell_id}: {cid!r} is not in the v2 Pass 2 table"
            )


def _check_cell(
    item: CellFreeze,
    expected: ExpectedContext,
    reasons: list[str],
) -> None:
    """Verify one cell's selected configuration, seeds, origins and evidence."""
    cell_id = item.cell.cell_id
    if expected.variant is not None and expected.variant.network == "v2":
        _check_v2_cell(item, expected, reasons)

    head = expected.heads.get(item.selected.head.candidate_id)
    if head is None:
        reasons.append(f"{cell_id}: head id {item.selected.head.candidate_id!r} is not approved")
    elif head != item.selected.head:
        reasons.append(
            f"{cell_id}: head {item.selected.head.candidate_id!r} records "
            f"{item.selected.head.to_dict()} but the approved row is {head.to_dict()}"
        )
    if expected.cell_heads is not None:
        cell_head = expected.cell_heads[(item.cell.horizon, item.cell.supervision)]
        if item.selected.head != cell_head:
            reasons.append(f"{cell_id}: head differs from the frozen v1 cell head")

    if expected.variant is None or expected.variant.network == "v1":
        neural = expected.neural.get(item.selected.neural.candidate_id)
        if neural is None:
            reasons.append(
                f"{cell_id}: neural id {item.selected.neural.candidate_id!r} is not approved"
            )
        elif neural != item.selected.neural:
            reasons.append(
                f"{cell_id}: neural {item.selected.neural.candidate_id!r} records "
                f"{item.selected.neural.to_dict()} but the approved row is {neural.to_dict()}"
            )

    if item.selected.df_floor not in expected.df_floors:
        reasons.append(
            f"{cell_id}: df floor {item.selected.df_floor} is not in the approved floors "
            f"{list(expected.df_floors)}"
        )

    if item.cell.supervision == "cpi_only":
        if item.selected.lambda_weight != expected.policy.cpi_only_loss_weight:
            reasons.append(
                f"{cell_id}: CPI-only lambda must be the policy's "
                f"{expected.policy.cpi_only_loss_weight!r}"
            )
    elif item.selected.lambda_weight not in FORECAST_ALL_LAMBDAS:
        reasons.append(
            f"{cell_id}: forecast-all lambda {item.selected.lambda_weight!r} is not approved"
        )

    if item.seeds != expected.policy.validation_seeds:
        reasons.append(
            f"{cell_id}: seeds {list(item.seeds)} are not the approved validation seeds "
            f"{list(expected.policy.validation_seeds)}"
        )

    outside = [fold for fold in item.folds if fold not in expected.folds]
    if outside:
        reasons.append(f"{cell_id}: folds {outside} are not approved validation folds")

    geometry = None if expected.geometry is None else expected.geometry.get(cell_id)
    if geometry is not None:
        if item.folds != geometry.folds:
            reasons.append(
                f"{cell_id}: folds {list(item.folds)} do not match the expected "
                f"{list(geometry.folds)}"
            )
        wanted = len(geometry.folds) * geometry.origins_per_fold
        if len(item.origins.evaluated) != wanted:
            reasons.append(
                f"{cell_id}: {len(item.origins.evaluated)} evaluated origins, but the "
                f"expected geometry implies {wanted}"
            )
        if len(item.origins.scored) > wanted:
            reasons.append(
                f"{cell_id}: {len(item.origins.scored)} scored origins exceed the "
                f"{wanted} the geometry implies"
            )

    if expected.masks is not None:
        approved_mask = expected.masks.get(cell_id)
        if approved_mask is None:
            reasons.append(f"{cell_id}: the expected context supplies no scoring mask")
        elif approved_mask != item.origins.mask_digest:
            reasons.append(
                f"{cell_id}: scoring mask digest {item.origins.mask_digest} is not the "
                f"approved {approved_mask}"
            )

    if item.graph.fallback_min_observations != expected.policy.fallback_min_observations:
        reasons.append(
            f"{cell_id}: fallback minimum {item.graph.fallback_min_observations} is not the "
            f"policy's {expected.policy.fallback_min_observations}"
        )
    if item.graph.fallback_rule != FALLBACK_RULE:
        reasons.append(
            f"{cell_id}: fallback rule {item.graph.fallback_rule!r} is not {FALLBACK_RULE!r}"
        )

    reproduced = select_min_mse(item.selection.evaluations)
    if reproduced != item.selected_candidate_id:
        reasons.append(
            f"{cell_id}: the recorded winner {item.selected_candidate_id!r} is not the minimum "
            f"eligible pooled MSE, which is {reproduced!r}"
        )

    if expected.variant is not None:
        return
    # The winner's id must name the configuration the freeze locks, compared by
    # decoded settings: an initial-profile id and a composite id that name the
    # same head, neural row, lambda and floor are the same configuration, so an
    # id-string comparison would falsely reject a legal winner.
    try:
        decoded = decode_candidate_id(
            item.selected_candidate_id, supervision=item.cell.supervision
        )
    except FreezeViolation as error:
        reasons.append(
            f"{cell_id}: the recorded winner {item.selected_candidate_id!r} cannot be decoded "
            f"into approved settings: {error}"
        )
    else:
        if decoded.settings() != item.selected.settings():
            reasons.append(
                f"{cell_id}: the recorded winner {item.selected_candidate_id!r} decodes to "
                f"{decoded.to_dict()} but the selected configuration is "
                f"{item.selected.to_dict()}"
            )


def check_freeze(record: FreezeRecord, expected: ExpectedContext) -> FreezeCheck:
    """Verify ``record`` against an independently supplied approved context.

    The record's own hash is checked first, then every scientific field is
    compared with ``expected`` rather than with the copy stored in the record, so
    a wrong setting that was rehashed to look self-consistent still fails.  The
    recorded winner's id is decoded into its settings and required to equal the
    selected configuration, so a freeze cannot lock a configuration the
    selection did not choose.  Expectations the caller did not supply are
    reported in ``unverified`` and block ``authorises_real_execution``; they are
    never assumed to match.
    """
    if not isinstance(record, FreezeRecord):
        raise FreezeViolation("check_freeze needs a FreezeRecord")
    if not isinstance(expected, ExpectedContext):
        raise FreezeViolation("check_freeze needs an ExpectedContext")

    reasons: list[str] = []

    if record.freeze_digest != _digest(record._payload()):
        reasons.append("freeze_digest does not match the record's canonical content")
    if record.registry_digest != expected.registry_digest:
        reasons.append(
            f"registry digest {record.registry_digest} is not the approved "
            f"{expected.registry_digest}"
        )
    if record.plan.digest != expected.plan_digest:
        reasons.append(
            f"plan digest {record.plan.digest} is not the approved {expected.plan_digest}"
        )
    reasons.extend(_policy_differences(record.policy, expected.policy))
    if expected.variant is not None:
        if record.variant is None:
            reasons.append("the freeze carries no variant")
        else:
            if record.variant.network != expected.variant.network:
                reasons.append(
                    f"variant network {record.variant.network!r} is not "
                    f"{expected.variant.network!r}"
                )
            if dict(record.variant.network_policy or {}) != dict(expected.variant.network_policy or {}):
                reasons.append("network_policy does not match the expected context")
            if record.variant.screen != expected.variant.screen:
                reasons.append(
                    f"variant screen {record.variant.screen!r} is not "
                    f"{expected.variant.screen!r}"
                )
            if dict(record.variant.screen_policy or {}) != dict(expected.variant.screen_policy or {}):
                reasons.append("screen_policy does not match the expected context")
    elif record.variant is not None:
        reasons.append("the freeze carries a variant the expected context does not")

    expected_ids = {cell.cell_id for cell in expected.cells}
    recorded_ids = set(record.cell_ids)
    missing = sorted(expected_ids - recorded_ids)
    extra = sorted(recorded_ids - expected_ids)
    if missing:
        reasons.append(f"the freeze omits approved cells {missing}")
    if extra:
        reasons.append(f"the freeze records cells this plan does not tune {extra}")

    for item in record.cells:
        _check_cell(item, expected, reasons)
    if record.variant is not None:
        _check_v2_horizon_locks(record, reasons)

    if not record.complete:
        reasons.append("the freeze records an incomplete result set")

    if expected.manifests is not None:
        reasons.extend(record.manifests.differences(expected.manifests))

    unverified: list[str] = []
    if expected.manifests is None:
        unverified.append("manifests")
    if expected.geometry is None:
        unverified.append("geometry")
    if expected.masks is None:
        unverified.append("masks")

    ok = not reasons
    return FreezeCheck(
        ok=ok,
        reasons=tuple(reasons),
        unverified=tuple(unverified),
        test_only=record.test_only,
        complete=record.complete,
        authorises_real_execution=(
            ok and record.complete and not record.test_only and not unverified
        ),
    )


def require_frozen(record: FreezeRecord, expected: ExpectedContext) -> FreezeRecord:
    """The real gate: refuse anything that may not authorise execution.

    A caller with a freeze in hand must pass through here before a validation or
    OOS run, before a test graph is read and before any benchmark is refitted.
    It refuses a record that contradicts the approved context, a test-only
    artefact, an incomplete result set, and an expectation the caller did not
    supply — the last one because "we did not check" is not "it matched".
    """
    check = check_freeze(record, expected)
    if not check.ok:
        raise FreezeViolation("the freeze does not match the approved context: " + "; ".join(check.reasons))
    if record.test_only:
        raise FreezeViolation(
            "a test-only freeze authorises no real validation, benchmark or OOS execution"
        )
    if not record.complete:
        raise FreezeViolation("the freeze records an incomplete result set")
    if check.unverified:
        raise FreezeViolation(
            "the expected context does not verify "
            + ", ".join(check.unverified)
            + "; a freeze cannot authorise execution against an unverified input"
        )
    return record


def require_test_graph_access(record: FreezeRecord, expected: ExpectedContext) -> FreezeRecord:
    """Refuse a production test-graph read or build without a verified real freeze.

    Spec 2.6 allows test graphs only in the post-freeze evaluation path.  This is
    the named entry point for that path: it is ``require_frozen`` plus the
    requirement that every cell published a final graph, so a caller cannot read
    a test graph on the strength of a partial or synthetic record.
    """
    frozen = require_frozen(record, expected)
    for item in frozen.cells:
        if not item.graph.final_digest:
            raise FreezeViolation(
                f"cell {item.cell.cell_id} has no final graph publication; test-graph access "
                "needs the frozen graph the selection used"
            )
    return frozen


def require_no_retuning(
    record: FreezeRecord, expected: ExpectedContext, cells: Sequence[Cell]
) -> None:
    """Refuse a new search over a cell that a verified freeze already locks.

    Called before a validation run is planned: if the freeze covers a requested
    cell, the answer is no.  Reopening the search from OOS or validation outcomes
    is the failure this guard exists to prevent, so it does not take a reason
    argument and offers no override.
    """
    frozen = require_frozen(record, expected)
    locked = {item.cell.cell_id for item in frozen.cells}
    requested = [cell.cell_id for cell in cells]
    overlap = [cell_id for cell_id in requested if cell_id in locked]
    if overlap:
        raise FreezeViolation(
            f"cells {overlap} are locked by freeze {frozen.freeze_id!r}; retuning is refused"
        )


# ---------------------------------------------------------------------------
# OOS handoff
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InheritedConfig:
    """One cell's selected configuration, inherited unchanged by a variant."""

    cell: Cell
    config: SelectedConfig

    def to_dict(self) -> dict[str, object]:
        return {"cell": self.cell.to_dict(), "config": self.config.to_dict()}


@dataclass(frozen=True, slots=True)
class OosArm:
    """One graph arm of the post-freeze plan and the settings it inherits."""

    arm_id: str
    rule: str
    inherited: tuple[InheritedConfig, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_id": self.arm_id,
            "rule": self.rule,
            "inherited": [item.to_dict() for item in self.inherited],
        }


@dataclass(frozen=True, slots=True)
class OosSensitivity:
    """One N-sensitivity variant, inheriting the Arm-1 h = 6 configuration."""

    panel_nodes: int
    inherited: tuple[InheritedConfig, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "panel_nodes": self.panel_nodes,
            "inherited": [item.to_dict() for item in self.inherited],
        }


@dataclass(frozen=True, slots=True)
class OosConfig:
    """The inherited post-freeze configuration, as data.

    It carries no test-fold set: the canonical timing source owns that, and
    inventing a count here would be a scientific decision this handoff is not
    allowed to make.  Only ``first_test_fold`` is named, because it is a
    calendar boundary the approved records already fix.
    """

    freeze_digest: str
    first_test_fold: int
    seeds: tuple[int, ...]
    arms: tuple[OosArm, ...]
    sensitivities: tuple[OosSensitivity, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "freeze_digest": self.freeze_digest,
            "first_test_fold": self.first_test_fold,
            "seeds": list(self.seeds),
            "arms": [arm.to_dict() for arm in self.arms],
            "sensitivities": [item.to_dict() for item in self.sensitivities],
        }


def oos_config(
    record: FreezeRecord,
    expected: ExpectedContext | None = None,
    *,
    allow_test_only: bool = False,
) -> OosConfig:
    """Build the inherited configuration for Arms 2-5 and the N sensitivity.

    Spec 2.2: Arms 2-5 inherit their matching Arm-1 cell's selected settings and
    the N = 20/40 sensitivity inherits the Arm-1 h = 6 configuration; nothing is
    retuned and every variant is fitted anew.  The five OOS seeds are the
    registered OOS set, never the validation set.

    ``selected`` is what is inherited, and it is safe to inherit because
    ``check_freeze`` now proves the recorded winner decodes to exactly those
    settings — the configuration handed to OOS is the one the search chose.

    ``allow_test_only`` exists only so a synthetic record can be inspected in a
    test or a demo; the default refuses it, and a real caller also passes
    ``expected`` so the record is verified before anything is inherited.
    """
    if not isinstance(record, FreezeRecord):
        raise FreezeViolation("oos_config needs a FreezeRecord")
    if record.test_only and not allow_test_only:
        raise FreezeViolation(
            "a test-only freeze authorises no OOS configuration; pass allow_test_only only "
            "for a synthetic demonstration"
        )
    if not record.complete:
        raise FreezeViolation("the freeze records an incomplete result set")
    if expected is not None:
        check = check_freeze(record, expected)
        if not check.ok:
            raise FreezeViolation(
                "the freeze does not match the approved context: " + "; ".join(check.reasons)
            )

    seeds = record.policy.oos_seeds
    if seeds != OOS_SEEDS:
        raise FreezeViolation(
            f"the recorded OOS seeds {list(seeds)} are not the registered {list(OOS_SEEDS)}"
        )

    inherited = tuple(
        InheritedConfig(cell=item.cell, config=item.selected) for item in record.cells
    )
    arms = tuple(
        OosArm(arm_id=arm_id, rule=rule, inherited=inherited) for arm_id, rule in OOS_ARMS
    )
    sensitivities = tuple(
        OosSensitivity(
            panel_nodes=panel,
            inherited=tuple(item for item in inherited if item.cell.horizon == SENSITIVITY_HORIZON),
        )
        for panel in N_SENSITIVITY_NODES
    )
    if not all(item.inherited for item in sensitivities):
        raise FreezeViolation(
            f"the freeze records no h = {SENSITIVITY_HORIZON} cell for the N sensitivity"
        )
    return OosConfig(
        freeze_digest=record.freeze_digest,
        first_test_fold=FIRST_TEST_FOLD_ID,
        seeds=seeds,
        arms=arms,
        sensitivities=sensitivities,
    )


# ---------------------------------------------------------------------------
# Synthetic, permanently test-only artefacts
# ---------------------------------------------------------------------------

_SYNTHETIC_LOSSES: Final[tuple[tuple[str, float], ...]] = (
    ("C-A1-N9-G30", 0.015678),
    ("C-A4-N3-G20", 0.012345),
    ("C-A4-N9-G15", 0.017891),
    ("C-A4-N9-G30", 0.010123),
    ("I-N9", 0.02),
)


def _synthetic_digest(*parts: str) -> str:
    return _digest({"synthetic": list(parts)})


def _month_label(index: int) -> str:
    return f"{2000 + index // 12:04d}-{index % 12 + 1:02d}"


#: A synthetic record has no selection file.  The marker is inside the digest so
#: a test-only freeze still round-trips, and it is the same on every one of them.
_SYNTHETIC_SELECTION_SHA256: Final = _digest({"synthetic": "no-selection-file"})
_SYNTHETIC_SELECTION_STARTED_AT: Final = "1970-01-01T00:00:00Z"


def synthetic_test_freeze(
    *,
    freeze_id: str = "synthetic-test-freeze",
    cells: Sequence[Cell] | None = None,
    folds: tuple[int, ...] = (0, 10, 20, 30),
    origins_per_fold: int = 2,
    seeds: tuple[int, ...] = VALIDATION_SEEDS,
    benchmarks: tuple[BenchmarkFreeze, ...] = (),
) -> FreezeRecord:
    """A clearly marked, permanently test-only freeze built from approved tables.

    The policy, registry digest, plan, cells and candidate rows are the real
    approved ones, so the record exercises the real verifier; only the results,
    evidence, graph and manifest digests are synthetic.  ``test_only`` is always
    true and ``require_frozen`` always refuses it, so this can never be mistaken
    for a selected configuration.  It has no selection file: the recorded SHA and
    UTC start are a fixed marker, the same on every synthetic record.
    """
    approved_cells = all_cells() if cells is None else tuple(cells)
    if not approved_cells:
        raise FreezeViolation("a synthetic freeze needs at least one cell")
    _require_positive_int("synthetic origins_per_fold", origins_per_fold)
    head = next(row for row in HEAD_PROFILES if row.candidate_id == BASELINE_HEAD_ID)
    neural = next(row for row in NEURAL_PROFILES if row.candidate_id == BASELINE_NEURAL_ID)
    traces = tuple(
        Evaluation(candidate_id=name, loss=loss) for name, loss in _SYNTHETIC_LOSSES
    )
    winner = select_min_mse(traces)
    origin_count = len(folds) * origins_per_fold
    origin_labels = tuple(_month_label(index) for index in range(origin_count))

    frozen_cells: list[CellFreeze] = []
    for cell in approved_cells:
        if not isinstance(cell, Cell):
            raise FreezeViolation("a synthetic freeze needs Cell records")
        lambda_weight = (
            CPI_ONLY_LOSS_WEIGHT if cell.supervision == "cpi_only" else FORECAST_ALL_BASE_LOSS_WEIGHT
        )
        selected = SelectedConfig(
            head=head,
            neural=neural,
            lambda_weight=lambda_weight,
            df_floor=INITIAL_DF_FLOOR,
        )
        frozen_cells.append(
            CellFreeze(
                cell=cell,
                selected_candidate_id=winner,
                selected=selected,
                candidate_ids=tuple(sorted(name for name, _ in _SYNTHETIC_LOSSES)),
                selection=SelectionTrace(evaluations=traces, winner=winner),
                folds=folds,
                seeds=seeds,
                origins=OriginSet(
                    expected=origin_labels,
                    evaluated=origin_labels,
                    scored=tuple(range(origin_count)),
                ),
                mase_reference=MaseReference(
                    reference_id="matched_random_walk_in_sample",
                    scale_rule="mean_absolute_naive_difference_seasonal_period_12",
                    sample_start="2000-01",
                    sample_end="2009-12",
                    digest=_synthetic_digest(cell.cell_id, "mase-reference"),
                ),
                graph=GraphProvenance(
                    df_floor=selected.df_floor,
                    candidate_digest=_synthetic_digest(cell.cell_id, "candidate-pairs"),
                    raw_digest=_synthetic_digest(cell.cell_id, "raw-edges"),
                    final_digest=_synthetic_digest(cell.cell_id, "final-graph"),
                    fallback_used=False,
                    fallback_rule=FALLBACK_RULE,
                    fallback_min_observations=FALLBACK_MIN_OBSERVATIONS,
                ),
                results_digest=_synthetic_digest(cell.cell_id, "results"),
                evidence_digest=_synthetic_digest(cell.cell_id, "evidence"),
            )
        )

    return FreezeRecord(
        freeze_id=freeze_id,
        plan=PlanIdentity(name=SearchPlan.baseline().name, digest=SearchPlan.baseline().digest),
        registry_digest=registry_digest(),
        policy=FixedPolicy.approved(),
        cells=tuple(frozen_cells),
        benchmarks=benchmarks,
        manifests=FreezeManifests(
            code_digest=_synthetic_digest("manifest", "code"),
            data_digest=_synthetic_digest("manifest", "data"),
            backend_digest=_synthetic_digest("manifest", "backend"),
            stationarity_digest=_synthetic_digest("manifest", "stationarity"),
            overlap_pairs_digest=_synthetic_digest("manifest", "overlap-pairs"),
        ),
        complete=True,
        test_only=True,
        selection_sha256=_SYNTHETIC_SELECTION_SHA256,
        selection_started_at_utc=_SYNTHETIC_SELECTION_STARTED_AT,
    )
