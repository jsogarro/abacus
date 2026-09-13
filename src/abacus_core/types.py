"""Stdlib wire types and bounded acquisition options; no provider I/O.

JSON narrowing copies containers and accepts only exact built-in JSON types.
Provider numeric-string parsing and event/config semantics belong to their
respective canonical helpers, not this module.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Literal, NewType, NoReturn, TypeGuard

__all__ = [
    "JSONValue", "Cadence", "SelectionPurpose", "CompanionPurpose", "AcquisitionPurpose",
    "AvailabilityConvention", "SeriesId",
    "JSONValueError", "as_json_value", "decode_json", "as_series_id", "canonical_date",
    "checked_timeout", "checked_retries", "checked_page_limit", "FetchOptions",
]

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type Cadence = Literal["M", "D", "W", "Q"]
type SelectionPurpose = Literal["model_v1", "cadence_probes"]
type CompanionPurpose = Literal["qualification_companions"]
type AcquisitionPurpose = SelectionPurpose | CompanionPurpose
type AvailabilityConvention = Literal["alfred_realtime_start_next_day_utc"]
SeriesId = NewType("SeriesId", str)


class JSONValueError(ValueError):
    """A fixed diagnostic that never retains invalid JSON or field names."""

    def __init__(self) -> None:
        super().__init__("Expected finite JSON data with unique string keys (maximum depth 64).")


def _object_list(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


def _object_dict(value: object) -> TypeGuard[dict[object, object]]:
    return type(value) is dict


def _json_value(value: object, ancestors: set[int], depth: int) -> JSONValue:
    if depth > 64:
        raise JSONValueError() from None
    if value is None:
        return None
    if type(value) in (str, bool, int) and isinstance(value, (str, bool, int)):
        return value
    if type(value) is float and isinstance(value, float) and math.isfinite(value):
        return value
    if id(value) in ancestors:
        raise JSONValueError() from None
    if _object_list(value):
        return [_json_value(item, ancestors | {id(value)}, depth + 1) for item in value]
    if _object_dict(value):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if type(key) is not str or not isinstance(key, str):
                raise JSONValueError() from None
            result[key] = _json_value(item, ancestors | {id(value)}, depth + 1)
        return result
    raise JSONValueError() from None


def as_json_value(value: object) -> JSONValue:
    """Validate and detach finite JSON, rejecting cycles and excessive nesting."""
    return _json_value(value, set(), 0)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise JSONValueError() from None
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise JSONValueError() from None


def decode_json(data: str | bytes) -> JSONValue:
    """Decode text/UTF-8 bytes without duplicate keys, nonfinite values or coercion.

    Failures are raised outside the parser's exception handler so its exception
    (which retains the source document) is not exposed through exception context.
    """
    if type(data) not in (str, bytes):
        raise JSONValueError() from None
    try:
        text = data.decode("utf-8", errors="strict") if isinstance(data, bytes) else data
        decoded: object = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        return as_json_value(decoded)
    except (ValueError, RecursionError):
        pass
    raise JSONValueError() from None


def as_series_id(value: object) -> SeriesId:
    """Check an ALFRED provider identifier without stripping or stringifying it."""
    if type(value) is not str or not isinstance(value, str):
        raise ValueError("Expected a provider series identifier string.")
    if re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value) is None:
        raise ValueError("Expected a provider series identifier string.")
    return SeriesId(value)


def canonical_date(value: object) -> str:
    """Preserve exact YYYY-MM-DD text, including open bounds like 9999-12-31."""
    if type(value) is str and isinstance(value, str) and len(value) == 10:
        try:
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
    raise ValueError("Expected a canonical calendar date (YYYY-MM-DD).")


def checked_timeout(value: object) -> float:
    """Accept exact int/float seconds only, within the existing adapter's bounds."""
    if type(value) in (int, float) and isinstance(value, (int, float)) and 0 < value <= 120:
        return float(value)
    raise ValueError("Timeout must be finite and greater than 0 and at most 120 seconds.")


def checked_retries(value: object) -> int:
    if type(value) is int and isinstance(value, int) and 0 <= value <= 5:
        return value
    raise ValueError("Retries must be an integer from 0 to 5.")


def checked_page_limit(value: object) -> int:
    if type(value) is int and isinstance(value, int) and 1 <= value <= 100000:
        return value
    raise ValueError("Page limit must be an integer from 1 to 100000.")


@dataclass(frozen=True, slots=True)
class FetchOptions:
    """Immutable operational bounds; does not select series or authorize a fit."""

    timeout: float = 30.0
    retries: int = 2
    page_limit: int = 100000

    def __post_init__(self) -> None:
        object.__setattr__(self, "timeout", checked_timeout(self.timeout))
        checked_retries(self.retries)
        checked_page_limit(self.page_limit)
