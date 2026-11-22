"""Literal approved candidate tables and the canonical registry digest (Task 6a.1.2).

Every row here is transcribed from the owner-approved
``Abacus_Hyperparameter_Search_and_Selection_versionFINAL.md``: the six head
profiles of A.7.1, the twelve neural profiles and six forecast-all additions of
A.11.1, the three Granger residual-df floors of A.3, the six bridge rows of C.4,
the four SARIMA order rules of C.5 and the thirteen XGBoost profiles of C.6.
The fixed controls the DU-007 row names — p = 6, Fourier-2, BH q = 0.05, the
30-observation fallback minimum, the architecture outside hidden width, the
head ratios, AdamW and its decays, the three validation seeds, the five OOS
seeds and mean aggregation — are named constants below.

What this module is not
-----------------------
It is not a search space.  There is no range object, no sampler, no prior and no
generic option dictionary: a candidate is a row, and the row's values are the
ones the specification prints.  It is also not a fitter: nothing here reads a
file, acquires data or imports a model, so importing it does no work beyond
binding these tables.

Identity and provenance
-----------------------
Candidate IDs are immutable strings carried by frozen dataclasses, so a caller
cannot rename a row in place.  ``registry_digest`` hashes the canonical JSON of
every table plus the fixed constants — no Python ``repr``, no timestamps, no
paths — so any single changed value produces a different digest and a freeze
context that no longer matches.  The digest is computed on each call from the
tables passed in, which is what lets a test prove a one-field mutation moves it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Final

from ..experiment_contracts import ContractViolation
from ..model.rgat import RGAT_LAYERS
from ..model.tcn import KERNEL_SIZE, RECEPTIVE_FIELD_CAP
from ..model.training import LINEAR_HEAD_LR_RATIO, LINEAR_HEAD_WEIGHT_DECAY, WEIGHT_DECAY
from .protocol import OOS_SEEDS, VALIDATION_SEEDS

__all__: tuple[str, ...] = (
    "REGISTRY_SCHEMA",
    "SPEC_SECTIONS",
    "GRANGER_LAG_COUNT",
    "FOURIER_ORDER",
    "BH_Q",
    "FALLBACK_MIN_OBSERVATIONS",
    "FIXED_B_DRAWS",
    "HAC_BANDWIDTH_RULE",
    "PRIMARY_REFERENCE_SHORT_HORIZON",
    "PRIMARY_REFERENCE_LONG_HORIZON",
    "MODEL_WEIGHT_DECAY",
    "BIAS_WEIGHT_DECAY",
    "HEAD_LR_RATIO",
    "HEAD_WEIGHT_DECAY",
    "TCN_KERNEL_SIZE",
    "RGAT_LAYER_COUNT",
    "RECEPTIVE_FIELD_MAX_MONTHS",
    "OPTIMIZER",
    "FULL_BATCH",
    "LEARNING_RATE_SCHEDULE",
    "GRADIENT_CLIPPING",
    "AGGREGATION",
    "BASELINE_HEAD_ID",
    "BASELINE_NEURAL_ID",
    "INITIAL_DF_FLOOR",
    "CPI_ONLY_LOSS_WEIGHT",
    "FORECAST_ALL_BASE_LOSS_WEIGHT",
    "SARIMA_FALLBACK_RULE",
    "HeadProfile",
    "NeuralProfile",
    "ForecastAllProfile",
    "BridgeProfile",
    "SarimaRule",
    "XGBoostProfile",
    "FixedConstant",
    "HEAD_PROFILES",
    "NEURAL_PROFILES",
    "FORECAST_ALL_PROFILES",
    "DF_FLOORS",
    "BRIDGE_PROFILES",
    "SARIMA_RULES",
    "XGBOOST_PROFILES",
    "FIXED_CONSTANTS",
    "registry_digest",
    "render",
)

#: Identifies what the digest covers, so a later change to the payload shape is
#: a visible schema change rather than a silent shift in every recorded digest.
REGISTRY_SCHEMA: Final = "abacus-tuning-registry-v1"

#: The approved sections this module transcribes.  Documentation only: it is not
#: part of the digest payload, which carries values rather than citations.
SPEC_SECTIONS: Final = "A.7.1, A.11.1, A.3, A.13, C.4, C.5, C.6"

# ---- Fixed controls named by DU-007 (not searchable) -----------------------
#
# The Granger constants live in the notebook today (``GRANGER_P``,
# ``FOURIER_K``, ``BH_Q``, ``MIN_CORR_OBS``); no package module owns them, so
# they are declared here as the registry's own fixed policy rather than read
# from an execution artefact.

#: Spec A.3: lag count in every Granger equation, no per-pair BIC selection.
GRANGER_LAG_COUNT: Final = 6
#: Spec A.3: Fourier order 2 in every Granger equation.
FOURIER_ORDER: Final = 2
#: Spec A.3: Benjamini-Hochberg q, one family per fold/horizon.
BH_Q: Final = 0.05
#: Spec A.3: the empty-graph fallback's own minimum, independent of the df floor.
FALLBACK_MIN_OBSERVATIONS: Final = 30
#: Spec A.3: fixed-b HAC draws for the long-horizon reference statistic.
FIXED_B_DRAWS: Final = 200_000
#: Spec A.3: HAC bandwidth rule for the long-horizon reference statistic.
HAC_BANDWIDTH_RULE: Final = "max(h - 1, 4)"
#: Spec A.3 / D-024 / DU-003, amended for N2: a restricted wild bootstrap of the HC3 Wald at h = 1 ...
PRIMARY_REFERENCE_SHORT_HORIZON: Final = "wild_bootstrap_hc3"
#: ... and fixed-b HAC at h > 1.
PRIMARY_REFERENCE_LONG_HORIZON: Final = "fixed_b_hac"

#: Spec A.7/A.11: AdamW model decay, head decay and head LR ratio.  The first
#: two are read from the training module so the registry cannot drift from the
#: optimiser that actually runs; biases never decay.
MODEL_WEIGHT_DECAY: Final = WEIGHT_DECAY
BIAS_WEIGHT_DECAY: Final = 0.0
HEAD_LR_RATIO: Final = LINEAR_HEAD_LR_RATIO
HEAD_WEIGHT_DECAY: Final = LINEAR_HEAD_WEIGHT_DECAY

#: Spec A.5/A.6/A.8: the architecture outside hidden width, read from the model
#: modules.  Width alone is tuned, through the neural profiles below.
TCN_KERNEL_SIZE: Final = KERNEL_SIZE
RGAT_LAYER_COUNT: Final = RGAT_LAYERS
RECEPTIVE_FIELD_MAX_MONTHS: Final = RECEPTIVE_FIELD_CAP

#: Spec A.11: AdamW, full-batch, constant learning rate, no clipping, no schedule.
OPTIMIZER: Final = "adamw"
FULL_BATCH: Final = True
LEARNING_RATE_SCHEDULE: Final = "constant"
GRADIENT_CLIPPING: Final = "none"

#: Spec 2.4 / A.12: mean aggregation over the seed ensemble.
AGGREGATION: Final = "mean"

#: Spec A.7.1 and A.11.1: the retained baseline head and neural profile, the
#: df floor the initial neural search uses, and the two arms' loss weights.
BASELINE_HEAD_ID: Final = "A4"
BASELINE_NEURAL_ID: Final = "N9"
INITIAL_DF_FLOOR: Final = 30
CPI_ONLY_LOSS_WEIGHT: Final = 0.0
FORECAST_ALL_BASE_LOSS_WEIGHT: Final = 0.2

#: Spec C.5: a failed fixed-order ladder falls back to the S1 airline rule.
SARIMA_FALLBACK_RULE: Final = "S1"

_CANDIDATE_ID = re.compile(r"\A[A-Z][A-Z0-9]*[0-9]\Z")


def _require_candidate_id(value: str) -> None:
    if not isinstance(value, str) or _CANDIDATE_ID.fullmatch(value) is None:
        raise ContractViolation(
            f"candidate id {value!r} must be an uppercase letter prefix followed by digits"
        )


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractViolation(f"{name} must be a positive integer; got {value!r}")


def _require_positive_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, float) or not math.isfinite(value):
        raise ContractViolation(f"{name} must be a finite float; got {value!r}")
    if value <= 0.0:
        raise ContractViolation(f"{name} must be positive; got {value!r}")


@dataclass(frozen=True, slots=True, order=True)
class HeadProfile:
    """One row of the A.7.1 head screen: short lags crossed with the SD window."""

    candidate_id: str
    short_lag_count: int
    volatility_window: int

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        _require_positive_int("head short_lag_count", self.short_lag_count)
        _require_positive_int("head volatility_window", self.volatility_window)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "short_lag_count": self.short_lag_count,
            "volatility_window": self.volatility_window,
        }


@dataclass(frozen=True, slots=True, order=True)
class NeuralProfile:
    """One complete joint neural configuration from A.11.1, not a knob."""

    candidate_id: str
    learning_rate: float
    width: int
    shared_dropout: float
    epochs: int

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        _require_positive_float("neural learning_rate", self.learning_rate)
        _require_positive_int("neural width", self.width)
        if (
            isinstance(self.shared_dropout, bool)
            or not isinstance(self.shared_dropout, float)
            or not 0.0 <= self.shared_dropout < 1.0
        ):
            raise ContractViolation(
                f"neural shared_dropout must be a float in [0, 1); got {self.shared_dropout!r}"
            )
        _require_positive_int("neural epochs", self.epochs)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "learning_rate": self.learning_rate,
            "width": self.width,
            "shared_dropout": self.shared_dropout,
            "epochs": self.epochs,
        }


@dataclass(frozen=True, slots=True, order=True)
class ForecastAllProfile:
    """One forecast-all addition: a base neural profile at another lambda."""

    candidate_id: str
    base_neural_id: str
    lambda_weight: float

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        _require_candidate_id(self.base_neural_id)
        _require_positive_float("forecast-all lambda", self.lambda_weight)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "base_neural_id": self.base_neural_id,
            "lambda": self.lambda_weight,
        }


@dataclass(frozen=True, slots=True, order=True)
class BridgeProfile:
    """One C.4 bridge row: the CPI AR lag set and the market-lag count."""

    candidate_id: str
    cpi_ar_lags: tuple[int, ...]
    market_lag_count: int

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        if not isinstance(self.cpi_ar_lags, tuple) or not self.cpi_ar_lags:
            raise ContractViolation("bridge cpi_ar_lags must be a nonempty tuple")
        previous = -1
        for lag in self.cpi_ar_lags:
            if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
                raise ContractViolation(f"bridge cpi_ar_lags must be non-negative integers; got {lag!r}")
            if lag <= previous:
                raise ContractViolation("bridge cpi_ar_lags must be strictly increasing")
            previous = lag
        _require_positive_int("bridge market_lag_count", self.market_lag_count)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "cpi_ar_lags": list(self.cpi_ar_lags),
            "market_lag_count": self.market_lag_count,
        }


@dataclass(frozen=True, slots=True, order=True)
class SarimaRule:
    """One C.5 order rule, printed as the specification prints it."""

    candidate_id: str
    order_rule: str

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        if not isinstance(self.order_rule, str) or not self.order_rule.strip():
            raise ContractViolation("sarima order_rule must be a nonempty string")

    def to_dict(self) -> dict[str, object]:
        return {"candidate_id": self.candidate_id, "order_rule": self.order_rule}


@dataclass(frozen=True, slots=True, order=True)
class XGBoostProfile:
    """One C.6 joint XGBoost profile; lags per node is the only feature variation."""

    candidate_id: str
    learning_rate: float
    trees: int
    depth: int
    min_child_weight: int
    lags_per_node: int

    def __post_init__(self) -> None:
        _require_candidate_id(self.candidate_id)
        _require_positive_float("xgboost learning_rate", self.learning_rate)
        _require_positive_int("xgboost trees", self.trees)
        _require_positive_int("xgboost depth", self.depth)
        _require_positive_int("xgboost min_child_weight", self.min_child_weight)
        _require_positive_int("xgboost lags_per_node", self.lags_per_node)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "learning_rate": self.learning_rate,
            "trees": self.trees,
            "depth": self.depth,
            "min_child_weight": self.min_child_weight,
            "lags_per_node": self.lags_per_node,
        }


@dataclass(frozen=True, slots=True, order=True)
class FixedConstant:
    """One named, non-searchable control, carried as data for the digest."""

    name: str
    value: str | int | float | bool | tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractViolation("fixed constant name must be a nonempty string")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "value": _jsonable(self.value)}


def _jsonable(value: str | int | float | bool | tuple[int, ...]) -> object:
    """JSON-native form: a tuple becomes a list, everything else passes through."""
    return list(value) if isinstance(value, tuple) else value


#: Spec A.7.1, row by row.  A4 = (3, 12) is the retained baseline head.
HEAD_PROFILES: tuple[HeadProfile, ...] = (
    HeadProfile("A1", 1, 6),
    HeadProfile("A2", 1, 12),
    HeadProfile("A3", 3, 6),
    HeadProfile("A4", 3, 12),
    HeadProfile("A5", 6, 6),
    HeadProfile("A6", 6, 12),
)

#: Spec A.11.1, row by row.  A complete joint configuration per row.
NEURAL_PROFILES: tuple[NeuralProfile, ...] = (
    NeuralProfile("N1", 0.00003, 16, 0.1, 20),
    NeuralProfile("N2", 0.00003, 32, 0.3, 40),
    NeuralProfile("N3", 0.0001, 32, 0.0, 20),
    NeuralProfile("N4", 0.0001, 16, 0.1, 40),
    NeuralProfile("N5", 0.0003, 16, 0.3, 20),
    NeuralProfile("N6", 0.0003, 32, 0.0, 40),
    NeuralProfile("N7", 0.001, 32, 0.1, 20),
    NeuralProfile("N8", 0.001, 16, 0.3, 40),
    NeuralProfile("N9", 0.003, 16, 0.1, 20),
    NeuralProfile("N10", 0.003, 32, 0.0, 40),
    NeuralProfile("N11", 0.01, 32, 0.3, 20),
    NeuralProfile("N12", 0.01, 16, 0.0, 40),
)

#: Spec A.11.1: forecast-all evaluates the twelve rows above at lambda 0.2 plus
#: these six.  N9 at 0 or 0.2 is the baseline profile.
FORECAST_ALL_PROFILES: tuple[ForecastAllProfile, ...] = (
    ForecastAllProfile("F13", "N7", 0.1),
    ForecastAllProfile("F14", "N7", 0.5),
    ForecastAllProfile("F15", "N9", 0.1),
    ForecastAllProfile("F16", "N9", 0.5),
    ForecastAllProfile("F17", "N10", 0.1),
    ForecastAllProfile("F18", "N10", 0.5),
)

#: Spec A.3: the only graph tuning axis, the minimum Granger residual df.
DF_FLOORS: tuple[int, ...] = (15, 20, 30)

#: Spec C.4: six bridge configurations.  ``{0}`` is one lagged/anchored CPI
#: regressor, not an intercept-only model.
BRIDGE_PROFILES: tuple[BridgeProfile, ...] = (
    BridgeProfile("B1", (0,), 1),
    BridgeProfile("B2", (0,), 3),
    BridgeProfile("B3", (0, 1, 2), 1),
    BridgeProfile("B4", (0, 1, 2), 3),
    BridgeProfile("B5", (0, 1, 2, 3, 4, 5), 1),
    BridgeProfile("B6", (0, 1, 2, 3, 4, 5), 3),
)

#: Spec C.5: three fixed order rules and one training-only AICc search.
SARIMA_RULES: tuple[SarimaRule, ...] = (
    SarimaRule("S1", "(0,1,1)(0,1,1)[12]"),
    SarimaRule("S2", "(1,1,1)(0,1,1)[12], existing default"),
    SarimaRule("S3", "(2,1,0)(0,1,1)[12]"),
    SarimaRule(
        "S4",
        "Per-fold training-only AICc over p,q in {0,1,2}, P,Q in {0,1}, d = 1, "
        "D in {0,1}, seasonal period 12",
    ),
)

#: Spec C.6, row by row.  X13 is the source default kept for comparison.
XGBOOST_PROFILES: tuple[XGBoostProfile, ...] = (
    XGBoostProfile("X1", 0.03, 100, 2, 5, 3),
    XGBoostProfile("X2", 0.03, 300, 2, 1, 6),
    XGBoostProfile("X3", 0.03, 1000, 2, 5, 6),
    XGBoostProfile("X4", 0.03, 100, 4, 1, 6),
    XGBoostProfile("X5", 0.03, 300, 4, 5, 3),
    XGBoostProfile("X6", 0.03, 1000, 4, 1, 3),
    XGBoostProfile("X7", 0.1, 100, 2, 1, 6),
    XGBoostProfile("X8", 0.1, 300, 2, 5, 3),
    XGBoostProfile("X9", 0.1, 1000, 2, 1, 3),
    XGBoostProfile("X10", 0.1, 100, 4, 5, 3),
    XGBoostProfile("X11", 0.1, 300, 4, 1, 6),
    XGBoostProfile("X12", 0.1, 1000, 4, 5, 6),
    XGBoostProfile("X13", 0.3, 500, 6, 1, 6),
)

#: The fixed controls, in the order DU-007 names them.
FIXED_CONSTANTS: tuple[FixedConstant, ...] = (
    FixedConstant("granger_lag_count", GRANGER_LAG_COUNT),
    FixedConstant("fourier_order", FOURIER_ORDER),
    FixedConstant("bh_q", BH_Q),
    FixedConstant("fallback_min_observations", FALLBACK_MIN_OBSERVATIONS),
    FixedConstant("fixed_b_draws", FIXED_B_DRAWS),
    FixedConstant("hac_bandwidth_rule", HAC_BANDWIDTH_RULE),
    FixedConstant("primary_reference_short_horizon", PRIMARY_REFERENCE_SHORT_HORIZON),
    FixedConstant("primary_reference_long_horizon", PRIMARY_REFERENCE_LONG_HORIZON),
    FixedConstant("model_weight_decay", MODEL_WEIGHT_DECAY),
    FixedConstant("bias_weight_decay", BIAS_WEIGHT_DECAY),
    FixedConstant("head_lr_ratio", HEAD_LR_RATIO),
    FixedConstant("head_weight_decay", HEAD_WEIGHT_DECAY),
    FixedConstant("tcn_kernel_size", TCN_KERNEL_SIZE),
    FixedConstant("rgat_layer_count", RGAT_LAYER_COUNT),
    FixedConstant("receptive_field_max_months", RECEPTIVE_FIELD_MAX_MONTHS),
    FixedConstant("optimizer", OPTIMIZER),
    FixedConstant("full_batch", FULL_BATCH),
    FixedConstant("learning_rate_schedule", LEARNING_RATE_SCHEDULE),
    FixedConstant("gradient_clipping", GRADIENT_CLIPPING),
    FixedConstant("aggregation", AGGREGATION),
    FixedConstant("validation_seeds", VALIDATION_SEEDS),
    FixedConstant("oos_seeds", OOS_SEEDS),
    FixedConstant("baseline_head_id", BASELINE_HEAD_ID),
    FixedConstant("baseline_neural_id", BASELINE_NEURAL_ID),
    FixedConstant("initial_df_floor", INITIAL_DF_FLOOR),
    FixedConstant("cpi_only_loss_weight", CPI_ONLY_LOSS_WEIGHT),
    FixedConstant("forecast_all_base_loss_weight", FORECAST_ALL_BASE_LOSS_WEIGHT),
    FixedConstant("sarima_fallback_rule", SARIMA_FALLBACK_RULE),
)


def _payload(
    *,
    heads: Sequence[HeadProfile],
    neural: Sequence[NeuralProfile],
    forecast_all: Sequence[ForecastAllProfile],
    df_floors: Sequence[int],
    bridge: Sequence[BridgeProfile],
    sarima: Sequence[SarimaRule],
    xgboost: Sequence[XGBoostProfile],
    constants: Sequence[FixedConstant],
) -> dict[str, object]:
    """Canonical, order-stable payload.  Values only — no paths, no timestamps."""
    return {
        "schema": REGISTRY_SCHEMA,
        "head_profiles": [row.to_dict() for row in heads],
        "neural_profiles": [row.to_dict() for row in neural],
        "forecast_all_profiles": [row.to_dict() for row in forecast_all],
        "df_floors": list(df_floors),
        "bridge_profiles": [row.to_dict() for row in bridge],
        "sarima_rules": [row.to_dict() for row in sarima],
        "xgboost_profiles": [row.to_dict() for row in xgboost],
        "fixed_constants": {item.name: _jsonable(item.value) for item in constants},
    }


def registry_digest(
    *,
    heads: Sequence[HeadProfile] = HEAD_PROFILES,
    neural: Sequence[NeuralProfile] = NEURAL_PROFILES,
    forecast_all: Sequence[ForecastAllProfile] = FORECAST_ALL_PROFILES,
    df_floors: Sequence[int] = DF_FLOORS,
    bridge: Sequence[BridgeProfile] = BRIDGE_PROFILES,
    sarima: Sequence[SarimaRule] = SARIMA_RULES,
    xgboost: Sequence[XGBoostProfile] = XGBOOST_PROFILES,
    constants: Sequence[FixedConstant] = FIXED_CONSTANTS,
) -> str:
    """SHA-256 (lowercase hex) over the canonical JSON of every table.

    The keyword arguments exist so a test can hash a deliberately mutated table
    and show the digest moves; the defaults are the approved registry.  Decimal
    stability comes from ``json.dumps``' own float repr, not from ``repr(row)``.
    """
    encoded = json.dumps(
        _payload(
            heads=heads,
            neural=neural,
            forecast_all=forecast_all,
            df_floors=df_floors,
            bridge=bridge,
            sarima=sarima,
            xgboost=xgboost,
            constants=constants,
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _format_value(value: str | int | float | bool | tuple[int, ...]) -> str:
    if isinstance(value, tuple):
        return "(" + ", ".join(str(item) for item in value) + ")"
    return str(value)


def _format_float(value: float) -> str:
    """Fixed-point, trailing zeros trimmed, always at least one decimal.

    Mirrors the specification's own spelling (``0.00003``, ``0.1``, ``0.0``)
    instead of exponent notation, so the preview can be compared row by row.
    """
    text = f"{value:.5f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def _format_lag_set(lags: tuple[int, ...]) -> str:
    """The C.4 spelling of a CPI AR lag set: ``{0}``, ``{0, 1, 2}``."""
    return "{" + ", ".join(str(lag) for lag in lags) + "}"


def render() -> str:
    """The approved tables as a stable, fixed-width multi-line report."""
    lines: list[str] = [f"Abacus tuning registry ({REGISTRY_SCHEMA})", ""]
    lines.append("Head profiles (A.7.1)")
    lines.append(f"  {'ID':<5}{'short_lags':>12}{'vol_window':>12}")
    for head in HEAD_PROFILES:
        lines.append(
            f"  {head.candidate_id:<5}{head.short_lag_count:>12}{head.volatility_window:>12}"
        )
    lines.append("")
    lines.append("Neural profiles (A.11.1)")
    lines.append(f"  {'ID':<5}{'learning_rate':>15}{'width':>7}{'dropout':>9}{'epochs':>8}")
    for neural_row in NEURAL_PROFILES:
        lines.append(
            f"  {neural_row.candidate_id:<5}{_format_float(neural_row.learning_rate):>15}"
            f"{neural_row.width:>7}{_format_float(neural_row.shared_dropout):>9}"
            f"{neural_row.epochs:>8}"
        )
    lines.append("")
    lines.append("Forecast-all additions (A.11.1)")
    lines.append(f"  {'ID':<5}{'base':<7}{'lambda':>8}")
    for addition in FORECAST_ALL_PROFILES:
        lines.append(
            f"  {addition.candidate_id:<5}{addition.base_neural_id:<7}"
            f"{_format_float(addition.lambda_weight):>8}"
        )
    lines.append("")
    lines.append("Granger residual df floors (A.3)")
    lines.append("  " + ", ".join(str(floor) for floor in DF_FLOORS))
    lines.append("")
    lines.append("Bridge configurations (C.4)")
    lines.append(f"  {'ID':<5}{'cpi_ar_lags':<22}{'market_lags':>12}")
    for row in BRIDGE_PROFILES:
        lags = _format_lag_set(row.cpi_ar_lags)
        lines.append(f"  {row.candidate_id:<5}{lags:<22}{row.market_lag_count:>12}")
    lines.append("")
    lines.append("SARIMA order rules (C.5)")
    for rule in SARIMA_RULES:
        lines.append(f"  {rule.candidate_id:<5}{rule.order_rule}")
    lines.append("")
    lines.append("XGBoost profiles (C.6)")
    lines.append(
        f"  {'ID':<5}{'learning_rate':>15}{'trees':>8}{'depth':>7}"
        f"{'min_child_weight':>18}{'lags_per_node':>15}"
    )
    for xgb_row in XGBOOST_PROFILES:
        lines.append(
            f"  {xgb_row.candidate_id:<5}{_format_float(xgb_row.learning_rate):>15}"
            f"{xgb_row.trees:>8}{xgb_row.depth:>7}{xgb_row.min_child_weight:>18}"
            f"{xgb_row.lags_per_node:>15}"
        )
    lines.append("")
    lines.append("Fixed constants (DU-007)")
    for constant in FIXED_CONSTANTS:
        lines.append(f"  {constant.name} = {_format_value(constant.value)}")
    return "\n".join(lines)
