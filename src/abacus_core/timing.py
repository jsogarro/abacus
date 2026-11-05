"""Pure timing contracts for monthly walk-forward evaluation.

The contracts in this module describe calendar boundaries and explicit row
membership.  They do not acquire data, fit models, or infer a purge from a
nominal forecast horizon.  Expanding folds retain the historical Abacus
position semantics.  Rolling windows carry a fixed-width span with the purge
and embargo blocks inside it, and only execute once every fitted consumer
has been audited for explicit membership and the policy is verified.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import json
from numbers import Integral
from typing import Final, Literal, cast

import pandas as pd

__all__: tuple[str, ...] = (
    "TimingMode",
    "RollingStatus",
    "DateLike",
    "TimingError",
    "RollingUnavailableError",
    "TimingPolicy",
    "FoldWindow",
    "build_monthly_folds",
    "eligible_label_positions",
    "VALIDATION_LABEL_BOUND",
    "ValidationTrim",
    "scoreable_validation_origins",
)

type TimingMode = Literal["expanding", "rolling"]
type RollingStatus = Literal["pending", "verified"]
type DateLike = str | date | datetime | pd.Timestamp

_SCHEMA = "abacus-timing-v2"
_MODES: tuple[TimingMode, ...] = ("expanding", "rolling")
_ROLLING_STATUSES: tuple[RollingStatus, ...] = ("pending", "verified")


class TimingError(ValueError):
    """Raised when a timing policy, fold, or label boundary is invalid."""


class RollingUnavailableError(TimingError):
    """Raised when a declared rolling policy is asked to execute prematurely."""


def _digest(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise TimingError(f"{label} must be a nonempty string")
    if value != value.strip():
        raise TimingError(f"{label} must not have surrounding whitespace")
    return value


def _exact_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TimingError(f"{label} must be an integer")
    return int(value)


def _timestamp(value: object, label: str) -> pd.Timestamp:
    if not isinstance(value, (str, date, datetime, pd.Timestamp)):
        raise TimingError(f"{label} must be a valid timestamp")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TimingError(f"{label} must be a valid timestamp") from error
    if pd.isna(parsed):
        raise TimingError(f"{label} must be present")
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed


def _digest_text(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise TimingError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _position_tuple(value: object, label: str, *, allow_empty: bool) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TimingError(f"{label} must be a sequence of integer positions")
    result = tuple(_exact_int(item, f"{label} position") for item in value)
    if not allow_empty and not result:
        raise TimingError(f"{label} must be nonempty")
    if any(item < 0 for item in result):
        raise TimingError(f"{label} positions must be nonnegative")
    if len(set(result)) != len(result):
        raise TimingError(f"{label} positions must be unique")
    if result != tuple(sorted(result)):
        raise TimingError(f"{label} positions must be strictly increasing")
    return result


def _month_end_tuple(value: object, label: str = "month_ends") -> tuple[pd.Timestamp, ...]:
    if not isinstance(value, pd.DatetimeIndex):
        raise TimingError(f"{label} must be a pandas DatetimeIndex")
    if len(value) == 0:
        raise TimingError(f"{label} must be nonempty")
    if value.tz is not None:
        raise TimingError(f"{label} must be timezone-naive")
    return _validate_month_end_values(tuple(value), label)


def _validate_month_end_values(
    value: Sequence[object], label: str = "month_ends"
) -> tuple[pd.Timestamp, ...]:
    if not value:
        raise TimingError(f"{label} must be nonempty")
    result = tuple(_timestamp(item, label) for item in value)
    if any(item != item.normalize() or item.day != item.days_in_month for item in result):
        raise TimingError(f"{label} must contain midnight month-end timestamps")
    if any(left >= right for left, right in zip(result, result[1:])):
        raise TimingError(f"{label} must be strictly increasing")
    return result


def _timestamp_sequence(value: object, label: str) -> tuple[pd.Timestamp, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TimingError(f"{label} must be a sequence of timestamps")
    return tuple(_timestamp(item, f"{label} value") for item in value)


@dataclass(frozen=True, slots=True, init=False)
class TimingPolicy:
    """Immutable monthly timing declaration.

    ``rolling_window_years`` is required to be five or ten only for rolling
    policies; that field declares the window's total calendar span, and the
    purge and embargo blocks are declared integers carved out of months
    inside it.  Rolling execution requires ``rolling_status="verified"`` so
    every fitted consumer must opt into the explicit fold memberships.

    ``stage`` and ``wave_id`` are accepted as keyword aliases for
    ``stage_id``.  ``rolling_years`` is an alias for
    ``rolling_window_years`` so serialized state has one canonical spelling.
    """

    mode: TimingMode
    rolling_window_years: int | None
    validation_months: int
    test_months: int
    embargo_months: int
    purge_months: int
    lookback: int
    stage_id: str
    rolling_status: RollingStatus

    def __init__(
        self,
        mode: TimingMode = "expanding",
        rolling_window_years: int | None = None,
        validation_months: int = 12,
        test_months: int = 12,
        embargo_months: int = 5,
        lookback: int = 0,
        stage_id: str = "E1",
        rolling_status: RollingStatus = "pending",
        purge_months: int = 0,
        *,
        stage: str | None = None,
        wave_id: str | None = None,
        rolling_years: int | None = None,
    ) -> None:
        if rolling_window_years is not None and rolling_years is not None:
            raise TypeError("Provide rolling_window_years or rolling_years, not both")
        if rolling_years is not None:
            rolling_window_years = rolling_years

        aliases = tuple(value for value in (stage, wave_id) if value is not None)
        if aliases and any(value != aliases[0] for value in aliases):
            raise TypeError("stage and wave_id must agree")
        if aliases and stage_id != "E1" and stage_id != aliases[0]:
            raise TypeError("stage_id, stage, and wave_id must agree")
        if aliases:
            stage_id = aliases[0]

        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "rolling_window_years", rolling_window_years)
        object.__setattr__(self, "validation_months", validation_months)
        object.__setattr__(self, "test_months", test_months)
        object.__setattr__(self, "embargo_months", embargo_months)
        object.__setattr__(self, "lookback", lookback)
        object.__setattr__(self, "stage_id", stage_id)
        object.__setattr__(self, "rolling_status", rolling_status)
        object.__setattr__(self, "purge_months", purge_months)
        self.__post_init__()

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in _MODES:
            raise TimingError("mode must be expanding or rolling")
        validation = _exact_int(self.validation_months, "validation_months")
        if validation < 0:
            raise TimingError("validation_months must be nonnegative")
        test = _exact_int(self.test_months, "test_months")
        if test <= 0:
            raise TimingError("test_months must be positive")
        embargo = _exact_int(self.embargo_months, "embargo_months")
        if embargo <= 0:
            raise TimingError("embargo_months must be nonzero and positive")
        purge = _exact_int(self.purge_months, "purge_months")
        if purge < 0:
            raise TimingError("purge_months must be nonnegative")
        lookback = _exact_int(self.lookback, "lookback")
        if lookback < 0:
            raise TimingError("lookback must be nonnegative")
        _text(self.stage_id, "stage_id")
        if type(self.rolling_status) is not str or self.rolling_status not in _ROLLING_STATUSES:
            raise TimingError("rolling_status must be pending or verified")

        window = self.rolling_window_years
        if window is not None:
            window = _exact_int(window, "rolling_window_years")
            if window not in (5, 10):
                raise TimingError("rolling_window_years must be 5 or 10")
        if self.mode == "rolling" and window is None:
            raise TimingError("rolling policies require a 5 or 10 year window")
        if self.mode == "expanding" and window is not None:
            raise TimingError("expanding policies cannot declare a rolling window")
        if self.mode == "rolling" and window is not None and purge + embargo >= window * 12:
            raise TimingError("purge and embargo must leave at least one training month in the rolling window")

    @property
    def identity(self) -> str:
        """Stable SHA-256 identity of the canonical policy declaration."""
        return _digest(self._identity_payload())

    @property
    def identity_hash(self) -> str:
        """Alias for :attr:`identity`."""
        return self.identity

    @property
    def policy_identity(self) -> str:
        """Alias used by fold and export contracts."""
        return self.identity

    @property
    def policy_id(self) -> str:
        """Alias for the stable policy identity."""
        return self.identity

    @property
    def stage(self) -> str:
        """Alias for the canonical stage identifier."""
        return self.stage_id

    @property
    def wave_id(self) -> str:
        """Alias for the canonical stage identifier."""
        return self.stage_id

    @property
    def rolling_years(self) -> int | None:
        """Alias for the canonical rolling window field."""
        return self.rolling_window_years

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "calendar_unit": "calendar_months",
            "mode": self.mode,
            "rolling_window_years": self.rolling_window_years,
            "validation_months": self.validation_months,
            "test_months": self.test_months,
            "embargo_months": self.embargo_months,
            "purge_months": self.purge_months,
            "lookback": self.lookback,
            "stage_id": self.stage_id,
            "rolling_status": self.rolling_status,
        }

    def to_dict(self) -> dict[str, str | int | None]:
        """Return a detached JSON-compatible policy record."""
        payload = cast(dict[str, str | int | None], self._identity_payload().copy())
        payload["identity"] = self.identity
        return payload

    @property
    def metadata(self) -> dict[str, str | int | None]:
        """Detached serializable metadata for this policy."""
        return self.to_dict()

    def to_json(self) -> str:
        """Return canonical JSON for the policy metadata."""
        return json.dumps(self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


@dataclass(frozen=True, slots=True)
class FoldWindow:
    """Immutable fold with explicit row membership and calendar boundaries."""

    train_positions: tuple[int, ...]
    validation_positions: tuple[int, ...]
    test_positions: tuple[int, ...]
    purge_positions: tuple[int, ...] = ()
    embargo_positions: tuple[int, ...] = ()
    month_ends: tuple[pd.Timestamp, ...] = ()
    policy_identity: str = ""
    fold_id: int = 0
    train_start: pd.Timestamp = field(init=False)
    train_end: pd.Timestamp = field(init=False)
    validation_start: pd.Timestamp | None = field(init=False)
    validation_end: pd.Timestamp | None = field(init=False)
    test_start: pd.Timestamp = field(init=False)
    test_end: pd.Timestamp = field(init=False)
    training_cutoff: pd.Timestamp = field(init=False)
    validation_cutoff: pd.Timestamp = field(init=False)
    test_cutoff: pd.Timestamp = field(init=False)

    def __post_init__(self) -> None:
        train = _position_tuple(self.train_positions, "train", allow_empty=False)
        validation = _position_tuple(self.validation_positions, "validation", allow_empty=True)
        test = _position_tuple(self.test_positions, "test", allow_empty=False)
        purge = _position_tuple(self.purge_positions, "purge", allow_empty=True)
        embargo = _position_tuple(self.embargo_positions, "embargo", allow_empty=True)
        if isinstance(self.month_ends, (str, bytes, bytearray)) or not isinstance(self.month_ends, Sequence):
            raise TimingError("month_ends must be a sequence of timestamps")
        month_ends = _validate_month_end_values(self.month_ends)
        identity = _digest_text(self.policy_identity, "policy_identity")
        fold_id = _exact_int(self.fold_id, "fold_id")
        if fold_id < 0:
            raise TimingError("fold_id must be nonnegative")

        object.__setattr__(self, "train_positions", train)
        object.__setattr__(self, "validation_positions", validation)
        object.__setattr__(self, "test_positions", test)
        object.__setattr__(self, "purge_positions", purge)
        object.__setattr__(self, "embargo_positions", embargo)
        object.__setattr__(self, "month_ends", month_ends)
        object.__setattr__(self, "policy_identity", identity)
        object.__setattr__(self, "fold_id", fold_id)

        groups = {
            "train": set(train),
            "validation": set(validation),
            "test": set(test),
            "purge": set(purge),
            "embargo": set(embargo),
        }
        names = tuple(groups)
        for index, left_name in enumerate(names):
            for right_name in names[index + 1 :]:
                if groups[left_name] & groups[right_name]:
                    raise TimingError(f"{left_name} and {right_name} positions overlap")

        maximum = len(month_ends) - 1
        if any(position > maximum for group in groups.values() for position in group):
            raise TimingError("fold positions are outside month_ends")
        boundary = validation[0] if validation else test[0]
        if train[-1] >= boundary:
            if validation:
                raise TimingError("train and validation positions overlap or have no gap")
            raise TimingError("train positions must precede the validation or test block")
        if validation and validation[-1] + 1 != test[0]:
            raise TimingError("validation and test positions must be adjacent")

        expected_gap = tuple(range(train[-1] + 1, boundary))
        declared_gap = tuple(sorted(purge + embargo))
        if not expected_gap:
            raise TimingError("a nonzero train-validation gap is required")
        if declared_gap != expected_gap:
            raise TimingError("purge and embargo positions must cover the exact gap")
        if not embargo:
            raise TimingError("embargo positions must be nonempty")

        object.__setattr__(self, "train_start", month_ends[train[0]])
        object.__setattr__(self, "train_end", month_ends[train[-1]])
        object.__setattr__(self, "validation_start", month_ends[validation[0]] if validation else None)
        object.__setattr__(self, "validation_end", month_ends[validation[-1]] if validation else None)
        object.__setattr__(self, "test_start", month_ends[test[0]])
        object.__setattr__(self, "test_end", month_ends[test[-1]])
        # These cutoffs retain the historical train->validation and
        # validation->test release-boundary convention.
        object.__setattr__(self, "training_cutoff", month_ends[boundary])
        object.__setattr__(self, "validation_cutoff", month_ends[test[0]])
        object.__setattr__(self, "test_cutoff", month_ends[test[-1]])

    @property
    def test_origins(self) -> tuple[pd.Timestamp, ...]:
        """The test origin dates in explicit test-position order."""
        return tuple(self.month_ends[position] for position in self.test_positions)

    @property
    def timing_policy_identity(self) -> str:
        """Alias for the policy identity carried by the fold."""
        return self.policy_identity

    @property
    def boundary_metadata(self) -> dict[str, str | None]:
        """Detached date and release-cutoff metadata."""
        values: dict[str, pd.Timestamp | None] = {
            "train_start": self.train_start,
            "train_end": self.train_end,
            "validation_start": self.validation_start,
            "validation_end": self.validation_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "training_cutoff": self.training_cutoff,
            "validation_cutoff": self.validation_cutoff,
            "test_cutoff": self.test_cutoff,
            "purge_start": self.month_ends[self.purge_positions[0]] if self.purge_positions else None,
            "purge_end": self.month_ends[self.purge_positions[-1]] if self.purge_positions else None,
            "embargo_start": self.month_ends[self.embargo_positions[0]],
            "embargo_end": self.month_ends[self.embargo_positions[-1]],
        }
        return {key: value.isoformat() if value is not None else None for key, value in values.items()}

    def _identity_payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "fold_id": self.fold_id,
            "policy_identity": self.policy_identity,
            "month_ends": [item.isoformat() for item in self.month_ends],
            "train_positions": list(self.train_positions),
            "validation_positions": list(self.validation_positions),
            "test_positions": list(self.test_positions),
            "purge_positions": list(self.purge_positions),
            "embargo_positions": list(self.embargo_positions),
            "boundaries": self.boundary_metadata,
        }

    @property
    def identity(self) -> str:
        """Stable SHA-256 identity of the complete fold window."""
        return _digest(self._identity_payload())

    @property
    def identity_hash(self) -> str:
        """Alias for :attr:`identity`."""
        return self.identity

    def to_dict(self) -> dict[str, object]:
        """Return detached JSON-compatible fold metadata."""
        payload = self._identity_payload().copy()
        payload["identity"] = self.identity
        return payload

    @property
    def metadata(self) -> dict[str, object]:
        """Detached serializable metadata for this fold."""
        return self.to_dict()

    def to_json(self) -> str:
        """Return canonical JSON for the fold metadata."""
        return json.dumps(self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _validate_fold_inputs(
    month_ends: pd.DatetimeIndex,
    policy: TimingPolicy,
    n_folds: int | None,
    min_train_months: int | None,
) -> tuple[tuple[pd.Timestamp, ...], int, int]:
    if not isinstance(policy, TimingPolicy):
        raise TypeError("policy must be a TimingPolicy")
    normalized_months = _month_end_tuple(month_ends)
    if n_folds is None:
        folds = len(normalized_months)
    else:
        folds = _exact_int(n_folds, "n_folds")
        if folds <= 0:
            raise TimingError("n_folds must be positive")
    if min_train_months is None:
        minimum = max(policy.lookback * 3, len(normalized_months) // 3)
    else:
        minimum = _exact_int(min_train_months, "min_train_months")
        if minimum <= 0:
            raise TimingError("min_train_months must be positive")
    return normalized_months, folds, minimum


def build_monthly_folds(
    month_ends: pd.DatetimeIndex,
    policy: TimingPolicy,
    *,
    n_folds: int | None = 4,
    min_train_months: int | None = None,
) -> tuple[FoldWindow, ...]:
    """Build deterministic monthly folds from an increasing month-end index.

    Expanding folds use a train prefix, followed by an optional purge block,
    a nonzero embargo, and adjacent validation/test positions; the historical
    prefix layout is otherwise unchanged. Rolling folds carry a fixed 60- or
    120-month span whose *entire width* is training months plus the purge and
    embargo carved out of that same span, plus a validation block whenever
    ``policy.validation_months`` is nonzero — the blueprint's per-horizon
    configuration sets it to 0, so rolling folds carry no validation block
    under that configuration, but this function does not itself reject a
    rolling policy that declares one. Rolling folds step by ``test_months``
    so every fold's test block picks up immediately where the previous one
    ended; the step is whatever the policy declares, and nothing here is
    specific to a yearly cadence. Rolling execution requires a verified policy
    because fitted consumers must honor the returned memberships explicitly.

    ``n_folds=None`` builds every fold that fits the index — contiguous test
    blocks stepping by ``test_months`` — rather than a fixed count spaced to
    span the index; passing an explicit ``n_folds`` keeps the historical
    expanding-fold spacing.

    If the index cannot contain one complete fold, the result is the explicit
    empty tuple.  No integer horizon is used to infer purge positions.
    """
    normalized_months, folds, minimum = _validate_fold_inputs(
        month_ends, policy, n_folds, min_train_months
    )
    if policy.mode == "rolling" and policy.rolling_status != "verified":
        raise RollingUnavailableError(
            "Rolling fold execution requires rolling_status='verified' after fitted-consumer membership verification"
        )

    n_obs = len(normalized_months)
    validation = policy.validation_months
    test = policy.test_months
    purge = policy.purge_months
    embargo = policy.embargo_months
    gap = purge + embargo
    if policy.mode == "rolling":
        years = policy.rolling_window_years
        if years is None:
            raise TimingError("rolling policies require a 5 or 10 year window")
        span = years * 12                      # the blueprint's fixed-width window
        window = span - gap                    # training months inside the span
        step = test                            # re-estimation cadence: contiguous test blocks
    else:
        window = minimum
        first_test_end = window + gap + validation + test
        room = n_obs - first_test_end
        step = (max(test, room // max(folds - 1, 1)) if room > 0 else test) if n_folds is not None else test

    result: list[FoldWindow] = []
    for fold_id in range(folds):
        train_end = window + fold_id * step
        embargo_start = train_end + purge
        validation_start = embargo_start + embargo
        test_start = validation_start + validation
        test_end = test_start + test
        if test_end > n_obs:
            break
        train_start = train_end - window if policy.mode == "rolling" else 0
        result.append(
            FoldWindow(
                train_positions=tuple(range(train_start, train_end)),
                validation_positions=tuple(range(validation_start, test_start)),
                test_positions=tuple(range(test_start, test_end)),
                purge_positions=tuple(range(train_end, embargo_start)),
                embargo_positions=tuple(range(embargo_start, validation_start)),
                month_ends=normalized_months,
                policy_identity=policy.identity,
                fold_id=fold_id,
            )
        )
    return tuple(result)


def eligible_label_positions(
    candidate_positions: Sequence[int],
    label_period_starts: Sequence[DateLike],
    label_period_ends: Sequence[DateLike],
    known_at: Sequence[DateLike],
    origin: DateLike,
    release_cutoff: DateLike,
) -> tuple[int, ...]:
    """Return candidate labels eligible for one origin and release cutoff.

    Candidates must be explicitly supplied.  Every candidate interval must be
    valid, occur strictly after ``origin``, and be separated from the other
    candidate intervals by a positive date gap.  ``known_at`` is inclusive at
    ``release_cutoff``.  A label is eligible only after its economic interval
    is complete and its release is known.  A late-known or incomplete label is
    excluded, while malformed or overlapping candidate intervals are rejected.
    The helper never derives a purge from an integer horizon.
    """
    positions = _position_tuple(candidate_positions, "candidate", allow_empty=True)
    starts = _timestamp_sequence(label_period_starts, "label_period_starts")
    ends = _timestamp_sequence(label_period_ends, "label_period_ends")
    known = _timestamp_sequence(known_at, "known_at")
    if not len(starts) == len(ends) == len(known):
        raise TimingError("label period and known_at sequences must have equal lengths")
    if any(position >= len(starts) for position in positions):
        raise TimingError("candidate positions are outside label metadata")

    origin_timestamp = _timestamp(origin, "origin")
    cutoff_timestamp = _timestamp(release_cutoff, "release_cutoff")
    intervals: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for position in positions:
        start = starts[position]
        end = ends[position]
        if start > end:
            raise TimingError("label period starts must not follow period ends")
        if start <= origin_timestamp:
            raise TimingError("candidate labels must start strictly after origin")
        intervals.append((start, end, position))

    ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
    for previous, current in zip(ordered, ordered[1:]):
        if current[0] <= previous[1]:
            raise TimingError("candidate label intervals overlap or touch at a boundary")

    return tuple(
        position
        for position in positions
        if known[position] <= cutoff_timestamp and ends[position] <= cutoff_timestamp
    )


VALIDATION_LABEL_BOUND: Final = "2009-12"


@dataclass(frozen=True)
class ValidationTrim:
    """PR-3.14's scoreable validation forecasts at one horizon."""

    horizon: int
    label_bound: pd.Period
    fold_ids: tuple[int, ...]
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    last_scored_quarter: pd.Period | None
    last_label: pd.Period | None

    def __post_init__(self) -> None:
        if len(self.positions) != len(self.origins):
            raise TimingError("positions and origins must have one entry per scored forecast")
        if bool(self.fold_ids) != bool(self.positions):
            raise TimingError("scored folds and scored origins must be empty together")
        if bool(self.positions) != (self.last_scored_quarter is not None):
            raise TimingError("a nonempty trim must name its last scored quarter")
        if (self.last_scored_quarter is None) != (self.last_label is None):
            raise TimingError("the last scored quarter and the last label must be set together")


def scoreable_validation_origins(
    folds: Sequence[FoldWindow],
    horizon: int,
    *,
    label_bound: DateLike = VALIDATION_LABEL_BOUND,
) -> ValidationTrim:
    """Return PR-3.14's scoreable validation forecasts, trimmed to whole quarters.

    A validation forecast at ``horizon`` is scored only if its label is realised
    on or before ``label_bound``.  The target at origin ``t`` is the cumulative
    change from ``t`` to ``t + horizon`` (A-1), so the label month is the origin
    month plus the horizon.  The trim then drops any calendar quarter that is
    not scoreable in full, so tuning never scores part of a quarter.

    Fold geometry is untouched.  This reads folds and returns positions; it
    builds no fold and alters none.  PR-3.5's embargo is not applied at this
    boundary, because validation and test folds are fitted on separate windows
    and the trim removes the offending forecasts outright.

    Selection is the bound's work alone, so a sequence may hold validation and
    test folds together: a fold whose origins all postdate the bound by more
    than the horizon carries no scoreable forecast and is left out.

    A fold with origins on both sides of the stop is refused.  Amendment 3's
    quarterly folds are calendar-quarter aligned, which is what makes the
    quarter trim and the fold boundary the same cut, and a straddling fold means
    the geometry is not what the trim was registered against.
    """
    months = _exact_int(horizon, "horizon")
    if months <= 0:
        raise TimingError("horizon must be positive")
    if isinstance(folds, (str, bytes, bytearray)) or not isinstance(folds, Sequence):
        raise TimingError("folds must be a sequence of FoldWindow")
    windows = tuple(folds)
    if any(not isinstance(window, FoldWindow) for window in windows):
        raise TimingError("folds must be a sequence of FoldWindow")
    if len({window.month_ends for window in windows}) > 1:
        raise TimingError("every fold must index the same month_ends grid")
    identifiers = [window.fold_id for window in windows]
    if len(set(identifiers)) != len(identifiers):
        raise TimingError("fold_ids must be unique")
    bound = pd.Period(_timestamp(label_bound, "label_bound"), freq="M")

    def scoreable(quarter: pd.Period) -> bool:
        return cast(pd.Period, pd.Period(quarter.end_time, freq="M") + months) <= bound

    scored: list[tuple[int, int, pd.Timestamp]] = []
    quarters: set[pd.Period] = set()
    for window in windows:
        origins = {position: window.month_ends[position] for position in window.test_positions}
        kept = {pd.Period(origin, freq="M").asfreq("Q") for origin in origins.values()}
        keep = {quarter for quarter in kept if scoreable(quarter)}
        if keep and keep != kept:
            raise TimingError(
                f"fold {window.fold_id} has origins on both sides of the {bound} "
                f"label boundary at horizon {months}"
            )
        if not keep:
            continue
        quarters |= keep
        scored.extend((position, window.fold_id, origin) for position, origin in origins.items())

    scored.sort()
    if len({position for position, _, _ in scored}) != len(scored):
        raise TimingError("folds must not share a test position")
    last = max(quarters) if quarters else None
    return ValidationTrim(
        horizon=months,
        label_bound=bound,
        fold_ids=tuple(sorted({fold_id for _, fold_id, _ in scored})),
        positions=tuple(position for position, _, _ in scored),
        origins=tuple(origin for _, _, origin in scored),
        last_scored_quarter=last,
        last_label=None if last is None else cast(pd.Period, pd.Period(last.end_time, freq="M") + months),
    )
