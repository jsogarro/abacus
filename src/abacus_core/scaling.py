"""Pure, training-membership-aware scaling for numeric feature arrays.

The scaler accepts the causal feature tensor used by Abacus, with shape
``(time, nodes, channels)``, and the simpler ``(time, channels)`` shape.  Fit
membership is always supplied explicitly as a list or tuple of row positions;
there is no prefix or ``train_end`` interpretation.  A fitted scaler may then
transform any requested rows with its immutable parameters.  Row selection for
transformation is positional and relative to the supplied array, and is not a
second fit-membership contract.

This module deliberately contains no label, fold, model, rolling-window, data
acquisition, or global runtime state.  It is a reusable numeric contract for
callers that already own those policies.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

__all__: tuple[str, ...] = (
    "ChannelKind",
    "ScalingTreatment",
    "FeatureArray",
    "ScaledArray",
    "TrainingPositions",
    "ChannelPolicy",
    "ScalerFitRecord",
    "FittedScaler",
    "ScalingError",
    "fit_scaler",
    "fit_channel_scaler",
    "transform_features",
    "inverse_transform_features",
)

type ChannelKind = Literal["numeric", "flag", "age", "coverage"]
type ScalingTreatment = Literal["standardize", "passthrough"]
type FeatureArray = NDArray[np.generic]
type ScaledArray = NDArray[np.float64]
type TrainingPositions = list[int] | tuple[int, ...]

_CHANNEL_KINDS: tuple[ChannelKind, ...] = ("numeric", "flag", "age", "coverage")
_TREATMENTS: tuple[ScalingTreatment, ...] = ("standardize", "passthrough")
_SCALER_SCHEMA = "abacus-channel-scaler-v1"


class ScalingError(ValueError):
    """Raised when a feature array or scaling contract is invalid."""


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ScalingError(f"{label} must be a nonempty string")
    if value != value.strip():
        raise ScalingError(f"{label} must not have surrounding whitespace")
    return value


def _exact_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ScalingError(f"{label} must be an integer")
    return int(value)


def _policy_payload(
    name: str,
    index: int,
    kind: ChannelKind,
    treatment: ScalingTreatment,
    policy_identity: str,
) -> dict[str, str | int]:
    return {
        "name": name,
        "index": index,
        "kind": kind,
        "treatment": treatment,
        "policy_identity": policy_identity,
    }


@dataclass(frozen=True, slots=True, init=False)
class ChannelPolicy:
    """Immutable declaration for one feature channel.

    ``flag`` channels default to passthrough and reject standardization.  The
    other channel kinds default to standardization, while callers may declare
    passthrough explicitly.  If no identity is supplied, a stable SHA-256
    identity is derived from the declaration itself.  ``identity`` and
    ``policy_id`` are accepted as keyword aliases for ``policy_identity`` for
    callers using either terminology.
    """

    name: str
    index: int
    kind: ChannelKind
    treatment: ScalingTreatment
    policy_identity: str

    def __init__(
        self,
        name: str,
        index: int,
        kind: ChannelKind = "numeric",
        treatment: ScalingTreatment | None = None,
        policy_identity: str | None = None,
        *,
        identity: str | None = None,
        policy_id: str | None = None,
    ) -> None:
        if policy_identity is not None and identity is not None:
            raise TypeError("Provide policy_identity or identity, not both")
        if policy_identity is not None and policy_id is not None:
            raise TypeError("Provide policy_identity or policy_id, not both")
        if identity is not None and policy_id is not None:
            raise TypeError("Provide identity or policy_id, not both")

        clean_name = _text(name, "Channel name")
        clean_index = _exact_int(index, "Channel index")
        if clean_index < 0:
            raise ScalingError("Channel index must be nonnegative")
        if kind not in _CHANNEL_KINDS:
            raise ScalingError(f"Unknown channel kind: {kind}")

        resolved_treatment: ScalingTreatment
        if treatment is None:
            resolved_treatment = "passthrough" if kind == "flag" else "standardize"
        else:
            if treatment not in _TREATMENTS:
                raise ScalingError(f"Unknown scaling treatment: {treatment}")
            resolved_treatment = treatment
        if kind == "flag" and resolved_treatment != "passthrough":
            raise ScalingError("Flag channels require passthrough treatment")

        supplied_identity = policy_identity or identity or policy_id
        if supplied_identity is not None:
            clean_identity = _text(supplied_identity, "Channel policy identity")
        else:
            clean_identity = _digest(
                {
                    "schema": _SCALER_SCHEMA,
                    "channel": _policy_payload(
                        clean_name,
                        clean_index,
                        kind,
                        resolved_treatment,
                        "derived",
                    ),
                }
            )

        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "index", clean_index)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "treatment", resolved_treatment)
        object.__setattr__(self, "policy_identity", clean_identity)
        self.__post_init__()

    def __post_init__(self) -> None:
        _text(self.name, "Channel name")
        if self.index < 0:
            raise ScalingError("Channel index must be nonnegative")
        if self.kind not in _CHANNEL_KINDS:
            raise ScalingError(f"Unknown channel kind: {self.kind}")
        if self.treatment not in _TREATMENTS:
            raise ScalingError(f"Unknown scaling treatment: {self.treatment}")
        if self.kind == "flag" and self.treatment != "passthrough":
            raise ScalingError("Flag channels require passthrough treatment")
        _text(self.policy_identity, "Channel policy identity")

    @property
    def identity(self) -> str:
        """Stable identity alias for the channel policy."""
        return self.policy_identity

    @property
    def policy_id(self) -> str:
        """Stable policy-id alias for the channel policy."""
        return self.policy_identity


def _validate_digest(value: str, label: str) -> None:
    if type(value) is not str or not isinstance(value, str) or len(value) != 64:
        raise ScalingError(f"{label} must be a SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise ScalingError(f"{label} must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class ScalerFitRecord:
    """Immutable audit record for one explicit scaler fit."""

    fit_positions: tuple[int, ...]
    fit_start: int
    fit_end: int
    channel_policies: tuple[ChannelPolicy, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    constant_channels: tuple[bool, ...]
    fit_policy_identity: str
    parameter_identity: str
    input_ndim: Literal[2, 3]
    channel_count: int

    def __post_init__(self) -> None:
        if type(self.fit_positions) is not tuple or not self.fit_positions:
            raise ScalingError("fit_positions must be a nonempty tuple")
        normalized_positions = tuple(_exact_int(value, "Fit position") for value in self.fit_positions)
        if normalized_positions != self.fit_positions:
            raise ScalingError("fit_positions must contain plain integer values")
        if len(set(self.fit_positions)) != len(self.fit_positions):
            raise ScalingError("fit_positions must be unique")
        if any(value < 0 for value in self.fit_positions):
            raise ScalingError("fit_positions must be nonnegative")

        start = _exact_int(self.fit_start, "fit_start")
        end = _exact_int(self.fit_end, "fit_end")
        if (start, end) != (min(self.fit_positions), max(self.fit_positions)):
            raise ScalingError("fit bounds must match fit_positions")
        if start > end:
            raise ScalingError("fit bounds must be ordered")

        if type(self.channel_policies) is not tuple or not self.channel_policies:
            raise ScalingError("channel_policies must be a nonempty tuple")
        if any(not isinstance(policy, ChannelPolicy) for policy in self.channel_policies):
            raise ScalingError("channel_policies must contain ChannelPolicy values")
        indices = tuple(policy.index for policy in self.channel_policies)
        if indices != tuple(range(self.channel_count)):
            raise ScalingError("channel_policies must cover channels in index order")
        names = tuple(policy.name for policy in self.channel_policies)
        if len(set(names)) != len(names):
            raise ScalingError("channel policy names must be unique")

        for label, values in (
            ("means", self.means),
            ("scales", self.scales),
        ):
            if type(values) is not tuple or len(values) != self.channel_count:
                raise ScalingError(f"{label} must match channel count")
            if any(type(value) is not float or not math.isfinite(value) for value in values):
                raise ScalingError(f"{label} must contain finite floats")
        if type(self.constant_channels) is not tuple or len(self.constant_channels) != self.channel_count:
            raise ScalingError("constant_channels must match channel count")
        if any(type(value) is not bool for value in self.constant_channels):
            raise ScalingError("constant_channels must contain booleans")
        if any(value <= 0.0 for value in self.scales):
            raise ScalingError("scales must be positive")

        if self.input_ndim not in (2, 3):
            raise ScalingError("input_ndim must be 2 or 3")
        if type(self.channel_count) is not int or self.channel_count <= 0:
            raise ScalingError("channel_count must be a positive integer")
        _validate_digest(self.fit_policy_identity, "fit_policy_identity")
        _validate_digest(self.parameter_identity, "parameter_identity")

    @property
    def fit_bounds(self) -> tuple[int, int]:
        """Inclusive ``(minimum_position, maximum_position)`` bounds."""
        return self.fit_start, self.fit_end

    @property
    def fit_position_bounds(self) -> tuple[int, int]:
        """Alias for the inclusive fit-position bounds."""
        return self.fit_bounds

    @property
    def channel_policy(self) -> tuple[ChannelPolicy, ...]:
        """Alias retaining the singular contract terminology."""
        return self.channel_policies

    @property
    def policies(self) -> tuple[ChannelPolicy, ...]:
        """Short alias for the immutable channel declarations."""
        return self.channel_policies

    @property
    def fit_identity(self) -> str:
        """Identity combining the fit policy and fitted parameters."""
        return _digest(
            {
                "schema": _SCALER_SCHEMA,
                "fit_policy_identity": self.fit_policy_identity,
                "parameter_identity": self.parameter_identity,
            }
        )


@dataclass(frozen=True, slots=True)
class FittedScaler:
    """Immutable scaler carrying parameters fitted on explicit rows only."""

    fit_record: ScalerFitRecord

    def __post_init__(self) -> None:
        if not isinstance(self.fit_record, ScalerFitRecord):
            raise TypeError("fit_record must be a ScalerFitRecord")

    @classmethod
    def fit(
        cls,
        features: FeatureArray,
        fit_positions: TrainingPositions,
        channel_policies: Sequence[ChannelPolicy],
    ) -> FittedScaler:
        """Fit a scaler using the same explicit contract as :func:`fit_scaler`."""
        return fit_scaler(features, fit_positions, channel_policies)

    @property
    def record(self) -> ScalerFitRecord:
        """Short alias for the immutable fit record."""
        return self.fit_record

    @property
    def fit_positions(self) -> tuple[int, ...]:
        return self.fit_record.fit_positions

    @property
    def fit_bounds(self) -> tuple[int, int]:
        return self.fit_record.fit_bounds

    @property
    def channel_policies(self) -> tuple[ChannelPolicy, ...]:
        return self.fit_record.channel_policies

    @property
    def means(self) -> tuple[float, ...]:
        return self.fit_record.means

    @property
    def scales(self) -> tuple[float, ...]:
        return self.fit_record.scales

    @property
    def constant_channels(self) -> tuple[bool, ...]:
        return self.fit_record.constant_channels

    @property
    def fit_policy_identity(self) -> str:
        return self.fit_record.fit_policy_identity

    @property
    def parameter_identity(self) -> str:
        return self.fit_record.parameter_identity

    def transform(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None = None,
    ) -> ScaledArray:
        """Transform selected rows with frozen parameters.

        With ``positions=None`` every row is transformed.  Supplied positions
        select rows relative to ``features`` and may include rows outside the
        fit positions; this is intentional so a caller can transform validation
        or future rows without refitting.  The returned array has the same
        rank and channel dimensions as the selected input and the input is
        never mutated.
        """
        return self._apply(features, positions, inverse=False)

    def inverse_transform(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None = None,
    ) -> ScaledArray:
        """Invert this scaler's finite affine transforms on selected rows."""
        return self._apply(features, positions, inverse=True)

    def _apply(
        self,
        features: FeatureArray,
        positions: TrainingPositions | None,
        *,
        inverse: bool,
    ) -> ScaledArray:
        values = _coerce_features(features)
        if values.shape[-1] != self.fit_record.channel_count:
            raise ScalingError(
                "Feature channel count does not match the fitted scaler "
                f"({values.shape[-1]} != {self.fit_record.channel_count})"
            )
        selected = _select_rows(values, positions)
        result = cast(ScaledArray, np.array(selected, dtype=np.float64, copy=True))

        for policy, mean, scale in zip(
            self.fit_record.channel_policies,
            self.fit_record.means,
            self.fit_record.scales,
            strict=True,
        ):
            if policy.treatment == "passthrough":
                continue
            channel = result[..., policy.index]
            if not bool(np.isfinite(channel).all()):
                raise ScalingError(
                    "Standardized channels require finite transform values"
                )
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                try:
                    transformed = channel * scale + mean if inverse else (channel - mean) / scale
                except FloatingPointError as error:
                    operation = "inverse transform" if inverse else "transform"
                    raise ScalingError(f"{operation} produced nonfinite values") from error
            if not bool(np.isfinite(transformed).all()):
                operation = "inverse transform" if inverse else "transform"
                raise ScalingError(f"{operation} produced nonfinite values")
            result[..., policy.index] = transformed
        return result


def _coerce_features(features: FeatureArray) -> NDArray[np.float64]:
    if not isinstance(features, np.ndarray):
        raise TypeError("features must be a numpy ndarray")
    if features.ndim not in (2, 3):
        raise ScalingError("Features must have 2D or 3D shape")
    if any(size == 0 for size in features.shape):
        raise ScalingError("Features must have nonempty dimensions")
    if features.dtype.kind not in "biuf":
        raise TypeError("features must use a real numeric dtype")
    if np.iscomplexobj(features):
        raise TypeError("features must use a real numeric dtype")
    try:
        result = np.array(features, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("features must use a real numeric dtype") from error
    return result


def _validate_positions(
    positions: TrainingPositions,
    row_count: int,
    *,
    require_nonempty: bool,
) -> tuple[int, ...]:
    if not isinstance(positions, (list, tuple)):
        raise TypeError("positions must be an explicit list or tuple")
    if require_nonempty and not positions:
        raise ScalingError("fit_positions must be nonempty")
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_position in positions:
        position = _exact_int(raw_position, "Position")
        if position < 0 or position >= row_count:
            raise ScalingError(f"Position {position} is outside the feature rows")
        if position in seen:
            raise ScalingError("positions must be unique")
        seen.add(position)
        normalized.append(position)
    return tuple(normalized)


def _select_rows(
    values: NDArray[np.float64],
    positions: TrainingPositions | None,
) -> NDArray[np.float64]:
    if positions is None:
        return cast(NDArray[np.float64], np.array(values, dtype=np.float64, copy=True))
    selected_positions = _validate_positions(
        positions,
        values.shape[0],
        require_nonempty=False,
    )
    indices = np.asarray(selected_positions, dtype=np.intp)
    return cast(
        NDArray[np.float64],
        np.take(values, indices, axis=0),
    )


def _canonical_policies(
    channel_policies: Sequence[ChannelPolicy],
    channel_count: int,
) -> tuple[ChannelPolicy, ...]:
    try:
        policies = tuple(channel_policies)
    except TypeError as error:
        raise TypeError("channel_policies must be a sequence") from error
    if len(policies) != channel_count:
        raise ScalingError("channel_policies must declare every feature channel")
    if any(not isinstance(policy, ChannelPolicy) for policy in policies):
        raise TypeError("channel_policies must contain ChannelPolicy values")
    ordered = tuple(sorted(policies, key=lambda policy: policy.index))
    if tuple(policy.index for policy in ordered) != tuple(range(channel_count)):
        raise ScalingError("channel_policies must cover every channel exactly once")
    if len({policy.name for policy in ordered}) != channel_count:
        raise ScalingError("channel policy names must be unique")
    return ordered


def _fit_channel(
    selected: NDArray[np.float64],
    policy: ChannelPolicy,
) -> tuple[float, float, bool]:
    raw_values = np.ravel(selected[..., policy.index])
    if not bool(np.isfinite(raw_values).all()):
        raise ScalingError(
            f"Fit values for channel {policy.name!r} must be finite"
        )
    if policy.treatment == "passthrough":
        return 0.0, 1.0, False

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean = float(np.mean(raw_values, dtype=np.float64))
            scale = float(np.std(raw_values, dtype=np.float64, ddof=0))
        except FloatingPointError as error:
            raise ScalingError(
                f"Fit statistics for channel {policy.name!r} are nonfinite"
            ) from error
    if not math.isfinite(mean) or not math.isfinite(scale):
        raise ScalingError(f"Fit statistics for channel {policy.name!r} are nonfinite")
    if scale == 0.0:
        return mean, 1.0, True
    if scale < 0.0:
        raise ScalingError(f"Fit scale for channel {policy.name!r} is invalid")
    return mean, scale, False


def fit_scaler(
    features: FeatureArray,
    fit_positions: TrainingPositions,
    channel_policies: Sequence[ChannelPolicy],
) -> FittedScaler:
    """Fit a pure channel scaler on exactly ``fit_positions``.

    ``fit_positions`` is mandatory and must be an explicit nonempty list or
    tuple of unique row positions in ``features``.  For a 3D tensor, each
    selected time row contributes all nodes to that channel's statistics.  No
    other row can influence the fit.  The returned record stores inclusive
    bounds, declarations, finite means/scales, constant-channel status, and
    two reproducible identities.
    """
    values = _coerce_features(features)
    positions = _validate_positions(
        fit_positions,
        values.shape[0],
        require_nonempty=True,
    )
    policies = _canonical_policies(channel_policies, values.shape[-1])
    selected = cast(
        NDArray[np.float64],
        np.take(values, np.asarray(positions, dtype=np.intp), axis=0),
    )

    means: list[float] = []
    scales: list[float] = []
    constants: list[bool] = []
    for policy in policies:
        mean, scale, constant = _fit_channel(selected, policy)
        means.append(mean)
        scales.append(scale)
        constants.append(constant)

    policy_payload = [
        _policy_payload(
            policy.name,
            policy.index,
            policy.kind,
            policy.treatment,
            policy.policy_identity,
        )
        for policy in policies
    ]
    fit_policy_identity = _digest(
        {
            "schema": _SCALER_SCHEMA,
            "fit_positions": list(positions),
            "fit_bounds": [min(positions), max(positions)],
            "input_ndim": values.ndim,
            "channel_count": values.shape[-1],
            "channel_policies": policy_payload,
        }
    )
    mean_tuple = tuple(means)
    scale_tuple = tuple(scales)
    constant_tuple = tuple(constants)
    parameter_identity = _digest(
        {
            "schema": _SCALER_SCHEMA,
            "fit_policy_identity": fit_policy_identity,
            "means": list(mean_tuple),
            "scales": list(scale_tuple),
            "constant_channels": list(constant_tuple),
        }
    )
    record = ScalerFitRecord(
        fit_positions=positions,
        fit_start=min(positions),
        fit_end=max(positions),
        channel_policies=policies,
        means=mean_tuple,
        scales=scale_tuple,
        constant_channels=constant_tuple,
        fit_policy_identity=fit_policy_identity,
        parameter_identity=parameter_identity,
        input_ndim=cast(Literal[2, 3], values.ndim),
        channel_count=values.shape[-1],
    )
    return FittedScaler(record)


def fit_channel_scaler(
    features: FeatureArray,
    fit_positions: TrainingPositions,
    channel_policies: Sequence[ChannelPolicy],
) -> FittedScaler:
    """Descriptive alias for :func:`fit_scaler`."""
    return fit_scaler(features, fit_positions, channel_policies)


def transform_features(
    features: FeatureArray,
    fitted_scaler: FittedScaler,
    positions: TrainingPositions | None = None,
) -> ScaledArray:
    """Transform rows with an existing immutable fitted scaler."""
    if not isinstance(fitted_scaler, FittedScaler):
        raise TypeError("fitted_scaler must be a FittedScaler")
    return fitted_scaler.transform(features, positions)


def inverse_transform_features(
    features: FeatureArray,
    fitted_scaler: FittedScaler,
    positions: TrainingPositions | None = None,
) -> ScaledArray:
    """Invert rows with an existing immutable fitted scaler."""
    if not isinstance(fitted_scaler, FittedScaler):
        raise TypeError("fitted_scaler must be a FittedScaler")
    return fitted_scaler.inverse_transform(features, positions)
