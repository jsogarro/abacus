"""Canonical offline validation of the explicit ALFRED monthly declaration.

Resource I/O needs an explicit root. Supplied evidence maps the registry document
names (``combined`` and ``companion``) to text and permits filesystem-free
validation. Importing this module reads no resources or environment variables.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import date
from os import PathLike
from os.path import normpath
from pathlib import Path
from typing import Literal, NoReturn, NotRequired, TypeGuard, TypedDict

from .types import AvailabilityConvention, Cadence, CompanionPurpose, JSONValue, SelectionPurpose

__all__ = [
    "SeriesConfigError", "canonical_config_digest", "is_source_preview_schema",
    "validate_series_config",
    "load_series_config", "selected_series", "ResourceRoot", "SeriesRegistry",
    "SeriesContract", "PublicationLagPolicy",
    "ConstructionOverlapPair", "SeriesDeclaration", "EvidencePaths", "EvidenceReference",
    "PeriodPolicy", "AggregationPolicy", "SeriesMetadata", "SelectionPolicy",
    "CompanionSelectionPolicy", "selected_companion_series",
    "WorkflowPolicy", "MonthlyGridPolicy", "AvailabilityPolicy", "DevelopmentDefault",
    "TargetOutput", "TargetPolicy", "SourcePreviewTargetPolicy", "SourceRequestPolicy",
    "StalenessPolicy", "QualificationPolicy", "ExcludedInput",
]

type ResourceRoot = str | PathLike[str]


class EvidencePaths(TypedDict):
    combined: str
    companion: str


class EvidenceReference(TypedDict):
    document: str
    locator: str


class PeriodPolicy(TypedDict):
    cadence: Cadence
    observation_label: str
    start: str
    end: str
    bounds: Literal["inclusive_dates"]


class AggregationPolicy(TypedDict):
    mode: Literal["passthrough", "last_released", "last", "mean", "sum"]
    partial_month_policy: Literal["completed_months_only"]
    cross_month_week: Literal["not_applicable", "point_date", "exclude", "end_date"]
    coverage: Literal["observed_count_and_span_not_assumed_completeness"]


class SeriesMetadata(TypedDict):
    status: Literal["partial", "pending"]
    checked_on: str | None
    verified_fields: list[str]
    pending_fields: list[str]


class SeriesDeclaration(TypedDict):
    id: str
    provider: Literal["ALFRED"]
    publisher: str
    title: str
    role: Literal["target_history", "history", "activity", "energy", "cost",
                  "financial", "expectations", "demand"]
    native_cadence: Cadence
    provider_frequency: str
    units: str
    seasonal_adjustment: Literal["Seasonally Adjusted", "Not Seasonally Adjusted",
                                 "Seasonally Adjusted Annual Rate"]
    value_kind: Literal["index", "signed_index", "rate", "price", "signed_price",
                        "period_flow", "annualized_flow", "stock"]
    transformation: Literal["identity"]
    period_policy: str
    aggregation: AggregationPolicy
    availability_convention: AvailabilityConvention
    staleness_threshold_days: int
    source_url: str
    evidence: list[EvidenceReference]
    metadata: SeriesMetadata
    qualification_status: Literal["not_acquired", "pending_qualification", "excluded"]
    model_deferral_reason: str | None
    notes: str


class SeriesRegistry(TypedDict):
    schema: Literal["abacus-alfred-series-v1"]
    evidence_documents: EvidencePaths
    period_policies: dict[str, PeriodPolicy]
    series: list[SeriesDeclaration]


class SelectionPolicy(TypedDict):
    model_v1: list[str]
    cadence_probes: list[str]
    purpose: str


class CompanionSelectionPolicy(TypedDict):
    """An explicit successor scope kept outside the closed V1 selection map."""

    purpose: CompanionPurpose
    series_ids: list[str]


class WorkflowPolicy(TypedDict):
    scope: Literal["macro_only"]
    provider: Literal["ALFRED"]
    revenue_source: Literal["none"]
    # The original fixed-policy digest accepts JSON-serializable tuples too.
    corporate_targets: list[str] | tuple[str, ...]
    wrds_enabled: Literal[False]
    latest_vintage_fallback: Literal[False]
    synthetic_fallback: Literal[False]


class MonthlyGridPolicy(TypedDict):
    cadence: Literal["M"]
    interval: Literal["calendar_month_inclusive_dates"]
    partial_month_policy: Literal["completed_months_only"]
    coverage: Literal["observed_count_and_span_not_assumed_completeness"]


class AvailabilityPolicy(TypedDict):
    convention: AvailabilityConvention
    date_only_precision: Literal["day"]
    effective_known_at: str
    timestamp_representation: Literal["UTC_timezone_naive"]
    features: str
    scoring_truth: Literal["first_disclosed_in_supplied_archive"]
    filter_before_aggregation: Literal[True]
    latest_value_order: str
    missing_or_withdrawn: str
    preserve_raw_fields: list[str] | tuple[str, ...]
    separate_clocks: list[str] | tuple[str, ...]
    source_urls: list[str] | tuple[str, ...]


class DevelopmentDefault(TypedDict):
    output_id: Literal["CPIAUCSL_yoy_fraction"]
    legacy_target_key: Literal["cpi"]
    task: Literal["F"]
    horizon: Literal[1]
    horizon_unit: Literal["monthly_origin_steps"]


class TargetOutput(TypedDict):
    id: str
    transformation: Literal["identity", "fractional_change"]
    lag_months: Literal[0, 1, 12]
    units: str
    formula: str


class TargetPolicy(TypedDict):
    source_series: Literal["CPIAUCSL"]
    cadence: Literal["M"]
    seasonal_adjustment: Literal["inherit_source"]
    outputs: list[TargetOutput]
    denominator: Literal["exact_calendar_month_no_fill"]
    missing_or_zero_denominator: Literal["missing"]
    derived_availability: Literal["max_operand_known_at"]
    target_fill: Literal["none"]
    development_default: DevelopmentDefault
    final_primary_target_approved: Literal[False]
    final_horizon_approved: Literal[False]
    proposal_1Q_resolved: Literal[False]
    training_enabled: Literal[False]
    inference_enabled: Literal[False]


class SourcePreviewTargetPolicy(TypedDict):
    schema: Literal["abacus-target-policy-v2"]
    source_series: Literal["CPIAUCNS"]
    role: Literal["target_history"]
    cadence: Literal["M"]
    seasonal_adjustment: Literal["Not Seasonally Adjusted"]
    transformation: Literal["identity"]
    channels: list[Literal["level"]]
    target_outputs: list[object]
    preview_only: Literal[True]
    final_primary_target_approved: Literal[False]
    final_horizon_approved: Literal[False]
    proposal_1Q_resolved: Literal[False]
    training_enabled: Literal[False]
    inference_enabled: Literal[False]


class StalenessPolicy(TypedDict):
    basis: Literal["economic_period_end"]
    unit: Literal["calendar_days"]
    threshold_status: Literal["provisional_engineering"]
    action: Literal["flag_only"]
    report_separately: list[str] | tuple[str, ...]


class QualificationPolicy(TypedDict):
    status: Literal["not_acquired"]
    metadata_check_is_source_qualification: Literal[False]
    required_gates: list[str]
    staleness: StalenessPolicy


class ExcludedInput(TypedDict):
    name: str
    reason: str
    evidence: EvidenceReference


class PublicationLagPolicy(TypedDict):
    unit: Literal["months"]
    clock_policy: str
    series: dict[str, int]


type ConstructionOverlapPair = list[str]


class SourceRequestPolicy(TypedDict):
    purpose: Literal["model_v1"]
    observation_start: str
    observation_end: str
    realtime_start: Literal["1776-07-04"]
    realtime_end: Literal["9999-12-31"]


class SeriesContract(TypedDict):
    schema: Literal["abacus-macro-data-contract-v1", "abacus-macro-data-contract-v2",
                    "abacus-macro-data-contract-v3", "abacus-macro-data-contract-v4"]
    workflow: WorkflowPolicy
    selection: SelectionPolicy
    monthly_grid: MonthlyGridPolicy
    availability: AvailabilityPolicy
    target_policy: TargetPolicy | SourcePreviewTargetPolicy
    qualification: QualificationPolicy
    excluded_inputs: list[ExcludedInput]
    publication_lags: NotRequired[PublicationLagPolicy]
    construction_overlap_pairs: NotRequired[list[ConstructionOverlapPair]]
    source_request: NotRequired[SourceRequestPolicy]


class SeriesConfigError(ValueError):
    """The source declaration is malformed or violates its monthly contract."""


_ID = re.compile(r"[A-Z][A-Z0-9_]{0,63}\Z")
_CADENCES = {"Monthly": "M", "Daily": "D", "Weekly": "W", "Quarterly": "Q"}
_METADATA_FIELDS = {"id", "title", "native_cadence", "units", "seasonal_adjustment"}
_GATES = {
    "economic_interval_semantics", "historical_publication_timing",
    "observation_history_range", "earliest_usable_vintage", "accessible_history_range",
    "origin_coverage_and_eligible_labels", "original_and_revised_record_examples",
    "retrieval_timestamp_and_artifact_hashes", "source_rights_and_redistribution",
}
_PERIODS = {
    "calendar_month": ("M", "month_start", "calendar_month_start", "calendar_month_end"),
    "month_end_sample": ("M", "month_start", "calendar_month_end", "calendar_month_end"),
    "calendar_quarter": ("Q", "quarter_start", "calendar_quarter_start", "calendar_quarter_end"),
    "observation_day": ("D", "observation_day", "observation_date", "observation_date"),
    "week_ending_saturday": ("W", "saturday", "observation_date_minus_6_days", "observation_date"),
    "week_ending_friday": ("W", "friday", "observation_date_minus_6_days", "observation_date"),
    "monday_point": ("W", "monday", "observation_date", "observation_date"),
}
_PERIOD_BY_FREQUENCY = {
    "Monthly": "calendar_month", "Monthly, End of Period": "month_end_sample",
    "Quarterly": "calendar_quarter", "Daily": "observation_day",
    "Daily, 7-Day": "observation_day", "Weekly, Ending Saturday": "week_ending_saturday",
    "Weekly, Ending Friday": "week_ending_friday", "Weekly, Ending Monday": "monday_point",
}
_COVERAGE = "observed_count_and_span_not_assumed_completeness"
_AVAILABILITY = "alfred_realtime_start_next_day_utc"
_CONTRACT_V1_FIELDS = frozenset({
    "schema", "workflow", "selection", "monthly_grid", "availability", "target_policy",
    "qualification", "excluded_inputs",
})
_CONTRACT_V2_FIELDS = _CONTRACT_V1_FIELDS | frozenset({
    "publication_lags", "construction_overlap_pairs",
})
_CONTRACT_V3_FIELDS = _CONTRACT_V1_FIELDS | frozenset({"source_request"})
# V4 is purely additive: the V3 source-preview request together with the V2 lag
# declarations. Contract versions are append-only, so V3 is never retroactively
# required to carry the V2 fields and existing V3 declarations keep validating.
_CONTRACT_V4_FIELDS = _CONTRACT_V2_FIELDS | _CONTRACT_V3_FIELDS
_CONTRACT_FIELDS = {
    "abacus-macro-data-contract-v1": _CONTRACT_V1_FIELDS,
    "abacus-macro-data-contract-v2": _CONTRACT_V2_FIELDS,
    "abacus-macro-data-contract-v3": _CONTRACT_V3_FIELDS,
    "abacus-macro-data-contract-v4": _CONTRACT_V4_FIELDS,
}
_SOURCE_PREVIEW_SCHEMAS = frozenset({
    "abacus-macro-data-contract-v3", "abacus-macro-data-contract-v4",
})


def is_source_preview_schema(schema: object) -> bool:
    """Report whether a contract schema string selects the source-preview mode.

    V3 introduced that mode and V4 keeps every part of it while additionally
    declaring the V2 publication lags and construction overlap pairs. Downstream
    source-preview branches must therefore accept both envelopes instead of
    comparing against a single literal.
    """
    return isinstance(schema, str) and schema in _SOURCE_PREVIEW_SCHEMAS


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SeriesConfigError(message)


def _dictionary(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def _object(value: object, keys: Iterable[str], where: str) -> dict[str, object]:
    if not _dictionary(value):
        detail = "missing or unknown fields" if isinstance(value, dict) else "expected an object"
        raise SeriesConfigError(f"{where}: {detail}")
    _require(set(value) == set(keys), f"{where}: missing or unknown fields")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SeriesConfigError(f"{where}: expected nonempty text")
    return value


def _list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _strings(value: object, where: str, *, nonempty: bool = True) -> list[str]:
    if not _list(value):
        raise SeriesConfigError(f"{where}: expected a list")
    _require(not nonempty or bool(value), f"{where}: empty list")
    strings = [_text(item, where) for item in value]
    _require(len(set(strings)) == len(strings), f"{where}: duplicate entries")
    return strings


def _fixed(value: object, expected: Mapping[str, object], where: str) -> None:
    _object(value, expected, where)
    # bool and int equality must not make 1 an acceptable authorization flag.
    _require(canonical_config_digest(value, {}) == canonical_config_digest(expected, {}),
             f"{where}: unsupported policy")


def _read_json(path: Path) -> JSONValue:
    def pairs(items: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
        result: dict[str, JSONValue] = {}
        for key, value in items:
            _require(key not in result, "JSON: duplicate object key")
            result[key] = value
        return result

    def reject_constant(_value: str) -> NoReturn:
        raise SeriesConfigError("JSON: nonfinite numeric constant")

    try:
        decoded: JSONValue = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                                        parse_constant=reject_constant)
        return decoded
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SeriesConfigError(f"Cannot read configuration file {path.name}") from exc


def canonical_config_digest(registry: object, contract: object) -> str:
    """SHA-256 of both JSON objects; key/whitespace order is irrelevant, list order is not."""
    try:
        encoded = json.dumps({"registry": registry, "contract": contract}, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SeriesConfigError("Configuration must be finite JSON data") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _evidence_documents(
    paths: object, root: Path | None, supplied: Mapping[str, str] | None,
) -> dict[str, str]:
    paths = _object(paths, {"combined", "companion"}, "evidence_documents")
    if supplied is not None:
        _require(isinstance(supplied, Mapping) and set(supplied) == set(paths),
                 "Supplied evidence documents must contain exactly combined and companion")
    elif root is None:
        raise SeriesConfigError("An explicit project_root or evidence_documents is required")
    documents: dict[str, str] = {}
    for name, raw_path in paths.items():
        path = _text(raw_path, "evidence path")
        if supplied is not None:
            # Supplied text is authoritative; lexical checks never consult the filesystem.
            relative = Path(normpath(path))
            _require(not relative.is_absolute() and len(relative.parts) > 1
                     and relative.parts[0] == "research",
                     "Evidence must resolve inside project research/")
            text = supplied[name]
            _require(isinstance(text, str), "Supplied evidence document must be text")
            documents[name] = text
        else:
            assert root is not None
            target = (root / path).resolve()
            _require(not Path(path).is_absolute() and (root / "research").resolve() in target.parents,
                     "Evidence must resolve inside project research/")
            try:
                documents[name] = target.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise SeriesConfigError(f"Missing local evidence document: {name}") from exc
    return documents


def _evidence(reference: object, documents: Mapping[str, str]) -> str:
    reference = _object(reference, {"document", "locator"}, "evidence reference")
    document = _text(reference["document"], "evidence document")
    locator = _text(reference["locator"], "evidence locator")
    _require(document in documents, "Unknown evidence document")
    matches = [line for line in documents[document].splitlines() if locator in line]
    _require(bool(matches), "Evidence locator does not resolve locally")
    return "\n".join(matches)


def _validate_series(row: object, documents: Mapping[str, str]) -> TypeGuard[SeriesDeclaration]:
    row = _object(row, {
        "id", "provider", "publisher", "title", "role", "native_cadence", "provider_frequency",
        "units", "seasonal_adjustment", "value_kind", "transformation", "period_policy",
        "aggregation", "availability_convention", "staleness_threshold_days", "source_url",
        "evidence", "metadata", "qualification_status", "model_deferral_reason", "notes",
    }, "series")
    for key in ("id", "publisher", "title", "units", "provider_frequency", "notes"):
        _text(row[key], f"series.{key}")
    series_id = _text(row["id"], "series.id")
    _require(bool(_ID.fullmatch(series_id)), "Invalid series ID")
    _require(row["provider"] == "ALFRED", "Only ALFRED declarations belong in this registry")
    _require(row["source_url"] == f"https://fred.stlouisfed.org/series/{row['id']}",
             "source_url must be the exact public metadata page without query credentials")
    _require(row["role"] in ("target_history", "history", "activity", "energy", "cost",
                              "financial", "expectations", "demand"), "Invalid macro role")
    _require(row["value_kind"] in ("index", "signed_index", "rate", "price", "signed_price",
                                    "period_flow", "annualized_flow", "stock"), "Invalid value_kind")
    _require(row["seasonal_adjustment"] in ("Seasonally Adjusted", "Not Seasonally Adjusted",
                                             "Seasonally Adjusted Annual Rate"), "Invalid adjustment")
    _require(row["transformation"] == "identity", "Source transformation must preserve native units")
    frequency = _text(row["provider_frequency"], "series.provider_frequency")
    _require(frequency in _PERIOD_BY_FREQUENCY, "Unsupported provider frequency")
    cadence = _CADENCES[frequency.split(",")[0]]
    _require(row["native_cadence"] == cadence, "Native cadence contradicts provider frequency")
    _require(row["period_policy"] == _PERIOD_BY_FREQUENCY[frequency],
             "Period policy contradicts provider frequency/observation label")
    aggregation = row["aggregation"]
    aggregation = _object(aggregation, {"mode", "partial_month_policy", "cross_month_week", "coverage"}, "aggregation")
    allowed = {"M": ("passthrough",), "Q": ("last_released",),
               "D": ("last", "mean", "sum"), "W": ("last", "mean", "sum")}
    _require(aggregation["mode"] in allowed[cadence], "Incompatible cadence/aggregation")
    _require(aggregation["partial_month_policy"] == "completed_months_only", "Partial months are unsupported")
    _require(aggregation["coverage"] == _COVERAGE, "Coverage cannot imply calendar completeness")
    if aggregation["mode"] == "sum":
        _require(row["value_kind"] == "period_flow" and
                 "Annual Rate" not in _text(row["seasonal_adjustment"], "series.seasonal_adjustment"),
                 "Only nonannualized period flows can be summed")
        _require(row["period_policy"] != "monday_point", "Point samples cannot be summed")
    cross = aggregation["cross_month_week"]
    if cadence != "W":
        _require(cross == "not_applicable", "Nonweekly cross-month policy")
    elif row["period_policy"] == "monday_point":
        _require(cross == "point_date", "Weekly point samples require point-date assignment")
    elif aggregation["mode"] == "sum":
        _require(cross == "exclude", "Cross-month weekly totals must be excluded, never prorated")
    else:
        _require(cross in ("exclude", "end_date"), "Unsupported cross-month weekly policy")
    _require(row["availability_convention"] == _AVAILABILITY, "Unsupported availability convention")
    threshold = row["staleness_threshold_days"]
    _require(type(threshold) is int and isinstance(threshold, int) and threshold > 0, "Staleness threshold must be positive integer days")
    references = row["evidence"]
    if not _list(references) or not references:
        raise SeriesConfigError("Missing research evidence")
    resolved = [_evidence(ref, documents) for ref in references]
    identifier = re.compile(rf"(?<![A-Z0-9_]){re.escape(series_id)}(?![A-Z0-9_])")
    _require(any(identifier.search(text) for text in resolved), "Evidence does not name the exact series")
    metadata = row["metadata"]
    metadata = _object(metadata, {"status", "checked_on", "verified_fields", "pending_fields"}, "metadata")
    _require(metadata["status"] in ("partial", "pending"), "Unknown or overstated metadata state")
    verified = _strings(metadata["verified_fields"], "verified_fields", nonempty=False)
    pending = _strings(metadata["pending_fields"], "pending_fields")
    _require(set(verified) <= _METADATA_FIELDS, "Unknown verified metadata field")
    _require(set(pending) <= _GATES, "Unknown pending metadata gate")
    if metadata["status"] == "partial":
        checked_on = _text(metadata["checked_on"], "metadata.checked_on")
        try:
            parsed = date.fromisoformat(checked_on)
        except ValueError as exc:
            raise SeriesConfigError("Invalid metadata check date") from exc
        _require(parsed.isoformat() == metadata["checked_on"] and bool(metadata["verified_fields"]),
                 "Partial metadata needs an ISO date and checked fields")
    else:
        _require(metadata["checked_on"] is None and not metadata["verified_fields"],
                 "Pending metadata cannot claim completed checks")
    _require(row["qualification_status"] in ("not_acquired", "pending_qualification", "excluded"),
             "Registry metadata cannot certify source qualification")
    if row["model_deferral_reason"] is not None:
        _text(row["model_deferral_reason"], "model_deferral_reason")
    return True


def _validate_target(target: object) -> None:
    target = _object(target, {
        "source_series", "cadence", "seasonal_adjustment", "outputs", "denominator",
        "missing_or_zero_denominator", "derived_availability", "target_fill", "development_default",
        "final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
        "training_enabled", "inference_enabled",
    }, "target_policy")
    for field, expected in {
        "source_series": "CPIAUCSL", "cadence": "M", "seasonal_adjustment": "inherit_source",
        "denominator": "exact_calendar_month_no_fill", "missing_or_zero_denominator": "missing",
        "derived_availability": "max_operand_known_at", "target_fill": "none",
    }.items():
        _require(target[field] == expected, f"target_policy.{field}: unsupported policy")
    for field in ("final_primary_target_approved", "final_horizon_approved", "proposal_1Q_resolved",
                  "training_enabled", "inference_enabled"):
        _require(target[field] is False, f"target_policy.{field}: scientific authorization is absent")
    _fixed(target["development_default"], {
        "output_id": "CPIAUCSL_yoy_fraction", "legacy_target_key": "cpi", "task": "F",
        "horizon": 1, "horizon_unit": "monthly_origin_steps",
    }, "development_default")
    outputs = target["outputs"]
    if not _list(outputs) or len(outputs) != 3:
        raise SeriesConfigError("Three distinct CPI identities are required")
    for actual, (suffix, lag) in zip(outputs, (("level", 0), ("mom_fraction", 1), ("yoy_fraction", 12))):
        _fixed(actual, {
            "id": f"CPIAUCSL_{suffix}", "transformation": "identity" if lag == 0 else "fractional_change",
            "lag_months": lag, "units": "Index 1982-1984=100" if lag == 0 else "fraction",
            "formula": "level[t]" if lag == 0 else "level[t] / level[t-k] - 1",
        }, "CPI output")


def _validate_source_preview_target(
    target: object, by_id: Mapping[str, SeriesDeclaration], selected_ids: set[str],
) -> None:
    target = _object(target, {
        "schema", "source_series", "role", "cadence", "seasonal_adjustment",
        "transformation", "channels", "target_outputs", "preview_only",
        "final_primary_target_approved", "final_horizon_approved", "training_enabled",
        "proposal_1Q_resolved", "inference_enabled",
    }, "target_policy")
    _fixed(target, {
        "schema": "abacus-target-policy-v2", "source_series": "CPIAUCNS",
        "role": "target_history", "cadence": "M",
        "seasonal_adjustment": "Not Seasonally Adjusted", "transformation": "identity",
        "channels": ["level"], "target_outputs": [], "preview_only": True,
        "final_primary_target_approved": False, "final_horizon_approved": False,
        "proposal_1Q_resolved": False, "training_enabled": False, "inference_enabled": False,
    }, "target_policy")
    _require("CPIAUCNS" in selected_ids, "Source preview selection must include CPIAUCNS")
    declaration = by_id.get("CPIAUCNS")
    _require(declaration is not None, "Source preview target is absent from the registry")
    assert declaration is not None
    _require(
        declaration["role"] == "target_history"
        and declaration["native_cadence"] == "M"
        and declaration["period_policy"] == "calendar_month"
        and declaration["units"] == "Index 1982-1984=100"
        and declaration["value_kind"] == "index"
        and declaration["seasonal_adjustment"] == "Not Seasonally Adjusted"
        and declaration["transformation"] == "identity",
        "CPIAUCNS target must preserve its exact monthly NSA index identity",
    )


def _validate_source_request(value: object) -> None:
    _fixed(value, {
        "purpose": "model_v1", "observation_start": "1990-01-01",
        "observation_end": "2025-12-31", "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
    }, "source_request")


def _validate_publication_lags(value: object, known_ids: set[str]) -> None:
    declaration = _object(value, {"unit", "clock_policy", "series"}, "publication_lags")
    _require(declaration["unit"] == "months", "publication_lags.unit: unsupported policy")
    _text(declaration["clock_policy"], "publication_lags.clock_policy")
    series = declaration["series"]
    if not _dictionary(series):
        raise SeriesConfigError("publication_lags.series: expected an object")
    for series_id, lag in series.items():
        _require(series_id in known_ids, "publication_lags.series: unknown series ID")
        _require(
            type(lag) is int and lag >= 0,
            "publication_lags.series: expected a nonnegative exact integer",
        )


def _validate_overlap_pairs(value: object, known_ids: set[str]) -> None:
    if not _list(value):
        raise SeriesConfigError("construction_overlap_pairs: expected a list")
    seen: set[tuple[str, str]] = set()
    for index, raw_pair in enumerate(value):
        where = f"construction_overlap_pairs[{index}]"
        if not _list(raw_pair) or len(raw_pair) != 2:
            raise SeriesConfigError(f"{where}: expected two series IDs")
        left = _text(raw_pair[0], f"{where}[0]")
        right = _text(raw_pair[1], f"{where}[1]")
        _require(left in known_ids and right in known_ids, f"{where}: unknown series ID")
        _require(left != right, f"{where}: self-pairs are unsupported")
        _require(left < right, f"{where}: endpoints must be in strict lexical order")
        pair = (left, right)
        _require(pair not in seen, f"{where}: duplicate pair")
        seen.add(pair)


def _validate_config(
    config: tuple[object, object], *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> TypeGuard[tuple[SeriesRegistry, SeriesContract]]:
    """Narrow the original objects only after complete semantic validation."""
    registry, contract = config
    canonical_config_digest(registry, contract)  # Reject non-JSON/nonfinite input before inspection.
    root = (Path(project_root).resolve()
            if project_root is not None and evidence_documents is None else None)
    registry = _object(registry, {"schema", "evidence_documents", "period_policies", "series"}, "registry")
    _require(registry["schema"] == "abacus-alfred-series-v1", "Unsupported registry schema")
    policies = registry["period_policies"]
    policies = _object(policies, _PERIODS, "period_policies")
    for name, (cadence, label, start, end) in _PERIODS.items():
        _fixed(policies[name], {"cadence": cadence, "observation_label": label, "start": start,
                               "end": end, "bounds": "inclusive_dates"}, f"period_policies.{name}")
    documents = _evidence_documents(registry["evidence_documents"], root, evidence_documents)
    rows = registry["series"]
    if not _list(rows) or not 30 <= len(rows) <= 50:
        raise SeriesConfigError("Catalog must contain 30–50 candidates")
    by_id: dict[str, SeriesDeclaration] = {}
    for row in rows:
        if _validate_series(row, documents):
            _require(row["id"] not in by_id, "Duplicate series ID")
            by_id[row["id"]] = row
    if not _dictionary(contract):
        _object(contract, _CONTRACT_V1_FIELDS, "contract")
        raise AssertionError("unreachable")
    schema = contract.get("schema")
    fields = _CONTRACT_FIELDS.get(schema) if isinstance(schema, str) else None
    contract = _object(contract, _CONTRACT_V1_FIELDS if fields is None else fields, "contract")
    if fields is None:
        raise SeriesConfigError("Unsupported contract schema")
    is_preview = is_source_preview_schema(schema)
    if fields >= _CONTRACT_V2_FIELDS:
        known_ids = set(by_id)
        _validate_publication_lags(contract["publication_lags"], known_ids)
        _validate_overlap_pairs(contract["construction_overlap_pairs"], known_ids)
    if is_preview:
        _validate_source_request(contract["source_request"])
    _fixed(contract["workflow"], {
        "scope": "macro_only", "provider": "ALFRED", "revenue_source": "none", "corporate_targets": [],
        "wrds_enabled": False, "latest_vintage_fallback": False, "synthetic_fallback": False,
    }, "workflow")
    _fixed(contract["monthly_grid"], {"cadence": "M", "interval": "calendar_month_inclusive_dates",
                                    "partial_month_policy": "completed_months_only", "coverage": _COVERAGE},
           "monthly_grid")
    selection = contract["selection"]
    selection = _object(selection, {"model_v1", "cadence_probes", "purpose"}, "selection")
    _text(selection["purpose"], "selection.purpose")
    selected: dict[str, list[str]] = {}
    for purpose in ("model_v1", "cadence_probes"):
        selected[purpose] = _strings(
            selection[purpose], f"selection.{purpose}",
            nonempty=purpose != "cadence_probes" or not is_preview,
        )
        _require(set(selected[purpose]) <= set(by_id), "Selected ID is absent from the registry")
    model, probes = set(selected["model_v1"]), set(selected["cadence_probes"])
    _require(not model & probes, "Cadence probes must be separate from model membership")
    if is_preview:
        _require("CPIAUCNS" in model, "Source preview selection must preserve CPIAUCNS")
    else:
        _require("CPIAUCSL" in model, "Model selection must preserve CPIAUCSL")
    if not is_preview:
        _require({by_id[sid]["native_cadence"] for sid in probes} >= {"D", "W", "Q"},
                 "Cadence probes must include actual selected D/W/Q candidates")
    for sid, row in by_id.items():
        if sid in model:
            _require(row["model_deferral_reason"] is None, "Selected model series cannot be marked deferred")
        else:
            _text(row["model_deferral_reason"], "Every nonmodel candidate needs a model deferral reason")
        if sid in model | probes:
            _require(row["metadata"]["status"] == "partial" and
                     _METADATA_FIELDS <= set(row["metadata"]["verified_fields"]),
                     "Selected input lacks the required public metadata checks")
            _require(row["qualification_status"] != "excluded", "Excluded series cannot be selected")
    _fixed(contract["availability"], {
        "convention": _AVAILABILITY, "date_only_precision": "day",
        "effective_known_at": "realtime_start + 1 calendar day at 00:00 UTC",
        "timestamp_representation": "UTC_timezone_naive",
        "features": "latest_eligible_version_per_interval_at_each_origin",
        "scoring_truth": "first_disclosed_in_supplied_archive", "filter_before_aggregation": True,
        "latest_value_order": "economic_period_end_then_period_start",
        "missing_or_withdrawn": "exclude_or_error_never_substitute_stale_version",
        "preserve_raw_fields": ["date", "realtime_start", "realtime_end"],
        "separate_clocks": ["economic_interval", "forecast_origin", "training_cutoff", "source_vintage", "retrieved_at"],
        "source_urls": ["https://fred.stlouisfed.org/docs/api/fred/realtime_period.html",
                        "https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html"],
    }, "availability")
    if is_preview:
        _validate_source_preview_target(contract["target_policy"], by_id, model)
    else:
        _validate_target(contract["target_policy"])
        cpi = by_id["CPIAUCSL"]
        _require(cpi["native_cadence"] == "M" and cpi["period_policy"] == "calendar_month" and
                 cpi["units"] == "Index 1982-1984=100" and cpi["value_kind"] == "index" and
                 cpi["role"] == "target_history" and cpi["seasonal_adjustment"] == "Seasonally Adjusted",
                 "CPI source must preserve its monthly SA index identity")
    qualification = contract["qualification"]
    qualification = _object(qualification, {"status", "metadata_check_is_source_qualification", "required_gates", "staleness"},
            "qualification")
    _require(qualification["status"] == "not_acquired" and
             qualification["metadata_check_is_source_qualification"] is False,
             "Metadata checks do not establish acquisition or qualification")
    gates = _strings(qualification["required_gates"], "required_gates")
    _require(set(gates) == _GATES, "Missing or unknown qualification gates")
    _fixed(qualification["staleness"], {
        "basis": "economic_period_end", "unit": "calendar_days", "threshold_status": "provisional_engineering",
        "action": "flag_only", "report_separately": ["economic_period_age", "release_age", "missingness", "aggregation_coverage"],
    }, "staleness")
    exclusions = contract["excluded_inputs"]
    if not _list(exclusions) or not exclusions:
        raise SeriesConfigError("Missing excluded-input dispositions")
    names: list[str] = []
    for item in exclusions:
        item = _object(item, {"name", "reason", "evidence"}, "excluded input")
        name = _text(item["name"], "excluded input name")
        _text(item["reason"], "excluded input reason")
        _evidence(item["evidence"], documents)
        names.append(name)
    _require(len(set(names)) == len(names), "Duplicate excluded-input disposition")
    return True


def validate_series_config(
    registry: object, contract: object, *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> None:
    """Validate declarations using an explicit root or document-name/text mapping.

    Supplied evidence takes precedence over filesystem resources, including when
    a root is also given. Declarations and evidence are never mutated. Passing
    validation cannot certify acquisition or enable fitting/statistical inference.
    """
    _validate_config((registry, contract), project_root=project_root,
                     evidence_documents=evidence_documents)


def load_series_config(
    project_root: ResourceRoot | None = None, *,
    evidence_documents: Mapping[str, str] | None = None,
) -> tuple[SeriesRegistry, SeriesContract]:
    """Load config/*.json from an explicit root and validate its declarations.

    Evidence may be supplied separately; otherwise it is read under that root's
    research directory. This installed module never discovers a checkout.
    """
    if project_root is None:
        raise SeriesConfigError("An explicit project_root is required to load configuration")
    root = Path(project_root).resolve()
    config = (_read_json(root / "config" / "alfred_series.json"),
              _read_json(root / "config" / "macro_data_contract.json"))
    if _validate_config(config, project_root=root, evidence_documents=evidence_documents):
        return config
    raise AssertionError("Configuration validation must return true or raise")


def selected_series(
    registry: SeriesRegistry, contract: SeriesContract, purpose: SelectionPurpose = "model_v1",
) -> list[SeriesDeclaration]:
    """Return an ordered list of original declarations from a validated config."""
    _require(purpose in ("model_v1", "cadence_probes"), "Unknown selection purpose")
    by_id = {row["id"]: row for row in registry["series"]}
    ids = contract["selection"][purpose]
    _require(set(ids) <= set(by_id), "Selected ID is absent from the registry")
    return [by_id[sid] for sid in ids]


def selected_companion_series(
    registry: SeriesRegistry,
    contract: SeriesContract,
    selection: CompanionSelectionPolicy,
) -> list[SeriesDeclaration]:
    """Return a separately declared companion scope without widening V1 selection.

    ``selection`` is deliberately a separate typed payload because the current
    V1 contract has a closed ``model_v1``/``cadence_probes`` map. A companion
    scope therefore cannot be obtained by passing a new purpose to
    :func:`selected_series`, and it must remain disjoint from both legacy sets.
    The declarations are returned by reference, matching ``selected_series``;
    this helper performs no configuration loading, acquisition or qualification.
    """
    selection_object = _object(selection, {"purpose", "series_ids"}, "companion selection")
    purpose = selection_object["purpose"]
    _require(
        type(purpose) is str and purpose == "qualification_companions",
        "Companion selection requires the qualification_companions purpose",
    )
    ids = _strings(selection_object["series_ids"], "companion selection.series_ids")
    by_id = {row["id"]: row for row in registry["series"]}
    _require(set(ids) <= set(by_id), "Companion ID is absent from the registry")
    legacy_ids = set(contract["selection"]["model_v1"]) | set(
        contract["selection"]["cadence_probes"]
    )
    _require(
        not set(ids) & legacy_ids,
        "Companion selection must be separate from model_v1 and cadence_probes",
    )
    return [by_id[sid] for sid in ids]
