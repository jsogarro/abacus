#!/usr/bin/env python3
"""Validate, plan, and explicitly manage one Vast instance."""

from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import functools
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

PINNED_CLI_VERSION = "1.11.0"
DEFAULT_CONFIG = Path("infra/vast/instance.json")
# Directly under $HOME, in a directory this tool creates 0700: ~/.local is not
# guaranteed private on every teammate's machine.
DEFAULT_STATE = Path.home() / ".abacus" / "vast" / "vast-instance.json"
FORBIDDEN_KEY = re.compile(r"(?:api[_-]?key|token|private[_-]?key|password|secret)", re.IGNORECASE)
HEX_SHA1_OR_SHA256 = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
SAFE_LABEL = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$")
SAFE_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_GPU_NAME = re.compile(r"^[A-Za-z0-9_]+$")
MAX_RESULTS = 20
COMMAND_TIMEOUT_SECONDS = 30
MAX_READINESS_TIMEOUT_SECONDS = 1800
MAX_POLL_INTERVAL_SECONDS = 60
MAX_INSTANCE_ID = 10**20 - 1
DURATION_FILTER_SCALE = 10**12
HOURLY_FILTER_SCALE = 10**8
MAX_HOURLY_USD_CEILING = 5.0
MAX_RUNTIME_HOURS_CEILING = 72
MAX_TOTAL_USD_CEILING = 100.0
SHOW_INSTANCE_ATTEMPTS = 3
DEFAULT_LOCK_PATH = DEFAULT_STATE.with_name("vast-account.lock")
DEFAULT_OUTPUTS_DIR = Path("vast-outputs")
ENV_MAX_HOURLY_USD = "ABACUS_VAST_MAX_HOURLY_USD"
ENV_MAX_TOTAL_USD = "ABACUS_VAST_MAX_TOTAL_USD"
ENV_OUTPUTS_DIR = "ABACUS_VAST_OUTPUTS"
SHA256_MANIFEST_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](\S.*)$")
OPENSSH_FINGERPRINT = re.compile(r"^SHA256:[A-Za-z0-9+/]{43}$")

KNOWN_INSTANCE_STATUSES = {
    "created", "loading", "running", "stopped", "frozen", "exited",
    "rebooting", "unknown", "offline", "destroyed", "unavail",
}
TERMINAL_INSTANCE_STATUSES = {"stopped", "exited", "unknown", "offline", "destroyed", "unavail"}
UNRESOLVED_STATUSES = {
    "start_requested", "start_uncertain", "stop_requested", "stop_uncertain",
    "destroy_requested", "destroy_uncertain",
}
UNCERTAIN_BURNING_STATUSES = {
    "create_uncertain",
    "readiness_failed",
    "readiness_timeout",
    "start_requested",
    "start_uncertain",
    "stop_requested",
    "stop_uncertain",
    "destroy_requested",
    "destroy_uncertain",
}
RUNNING_BOX_STATUSES = {
    "creating",
    "provisioning",
    "ready",
    "inventory_reconciled",
    *UNCERTAIN_BURNING_STATUSES,
}
STATE_STATUSES = {
    "creating", "create_uncertain", "provisioning", "ready", "readiness_failed",
    "readiness_timeout", "stop_requested", "stop_uncertain", "stopped",
    "start_requested", "start_uncertain", "destroy_requested", "destroy_uncertain",
    "destroyed", "missing",
    "inventory_reconciled", "resolved_absent",
}


class PlanError(ValueError):
    """Raised when config or CLI evidence is invalid or incomplete."""


@dataclass(frozen=True)
class PriceCaps:
    """Resolved per-run price cap overrides and ceilings."""

    max_hourly_usd: float | None = MAX_HOURLY_USD_CEILING
    max_total_usd: float | None = MAX_TOTAL_USD_CEILING
    hourly_override: bool = False
    total_override: bool = False
    no_price_ceiling: bool = False


def _parse_cap_value(
    raw: str,
    *,
    flag_name: str,
    no_price_ceiling: bool,
) -> float | None:
    cleaned = raw.strip()
    if cleaned.lower() == "none":
        if not no_price_ceiling:
            raise PlanError(
                f"{flag_name} 'none' is only accepted together with --no-price-ceiling"
            )
        return None
    try:
        parsed = float(cleaned)
    except ValueError as error:
        raise PlanError(f"{flag_name} must be a positive finite number or 'none'") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise PlanError(f"{flag_name} must be a positive finite number or 'none'")
    return parsed


def resolve_price_caps(
    *,
    max_hourly_usd: str | None = None,
    max_total_usd: str | None = None,
    no_price_ceiling: bool = False,
    environ: Mapping[str, str] | None = None,
) -> PriceCaps:
    """Resolve price caps with precedence: flag > environment > default ceiling."""
    env = os.environ if environ is None else environ
    raw_hourly = max_hourly_usd
    if raw_hourly is None:
        env_hourly = env.get(ENV_MAX_HOURLY_USD)
        if env_hourly is not None and env_hourly.strip():
            raw_hourly = env_hourly
    raw_total = max_total_usd
    if raw_total is None:
        env_total = env.get(ENV_MAX_TOTAL_USD)
        if env_total is not None and env_total.strip():
            raw_total = env_total

    hourly_override = raw_hourly is not None
    total_override = raw_total is not None
    resolved_hourly = (
        _parse_cap_value(raw_hourly, flag_name="--max-hourly-usd", no_price_ceiling=no_price_ceiling)
        if raw_hourly is not None else MAX_HOURLY_USD_CEILING
    )
    resolved_total = (
        _parse_cap_value(raw_total, flag_name="--max-total-usd", no_price_ceiling=no_price_ceiling)
        if raw_total is not None else MAX_TOTAL_USD_CEILING
    )
    return PriceCaps(
        max_hourly_usd=resolved_hourly,
        max_total_usd=resolved_total,
        hourly_override=hourly_override,
        total_override=total_override,
        no_price_ceiling=no_price_ceiling,
    )


def resolve_state_file(
    *,
    state_file: Path | None = None,
    box: str | None = None,
) -> tuple[Path, bool]:
    """Return (state_path, is_custom) from --state-file, --box, or DEFAULT_STATE."""
    if state_file is not None and box is not None:
        raise PlanError("use either --state-file or --box, not both")
    if box is not None:
        if not SAFE_LABEL.fullmatch(box):
            raise PlanError("--box must contain 1-63 safe letters, digits, dots, underscores, or hyphens")
        return DEFAULT_STATE.parent / f"{box}.json", True
    if state_file is not None:
        return state_file, True
    return DEFAULT_STATE, False


def _resolve_effective_label(
    config_label: str,
    *,
    box: str | None,
    state_file: Path | None,
) -> str:
    """Ensure every per-box state file carries its own label so inventory lookups cannot collide."""
    if box is not None:
        return box
    if state_file is not None:
        if state_file.expanduser().resolve(strict=False) == DEFAULT_STATE.expanduser().resolve(strict=False):
            return config_label
        derived = state_file.stem
        if not SAFE_LABEL.fullmatch(derived):
            raise PlanError(
                "--state-file filename stem must contain 1-63 safe letters, digits, dots, underscores, or hyphens"
            )
        if derived == config_label:
            raise PlanError(
                f"custom --state-file stem {derived!r} must differ from the default config label "
                "to avoid colliding with another box"
            )
        return derived
    return config_label


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_number(value: object, field: str, errors: list[str]) -> None:
    try:
        valid = _is_number(value) and math.isfinite(float(value)) and float(value) > 0
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        errors.append(f"{field} must be a finite number greater than zero")


def _positive_integer(value: object, field: str, errors: list[str]) -> None:
    try:
        valid = (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            and math.isfinite(float(value))
        )
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        errors.append(f"{field} must be a positive finite integer")


def _required_string(value: object, field: str, errors: list[str]) -> None:
    if not isinstance(value, str) or not value.strip() or value.strip().lower() in {
        "replace-me", "todo", "unknown", "null"
    }:
        errors.append(f"{field} is required")


def _check_keys(value: object, field: str, allowed: set[str], errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append(f"{field} must be an object")
        return
    unknown = sorted(set(value) - allowed)
    if unknown:
        errors.append(f"{field} contains unknown field(s): {', '.join(unknown)}")


def _find_forbidden_keys(value: object, path: str = "config") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            if FORBIDDEN_KEY.search(key_text):
                found.append(f"{path}.{key_text}")
            found.extend(_find_forbidden_keys(child, f"{path}.{key_text}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_find_forbidden_keys(child, f"{path}[{index}]"))
    return found


def _validate_template_section(template: object, errors: list[str]) -> None:
    _check_keys(
        template,
        "template",
        {"name", "image", "hash", "image_digest", "disk_gb"},
        errors,
    )
    if not isinstance(template, dict):
        return
    _required_string(template.get("name"), "template.name", errors)
    _required_string(template.get("image"), "template.image", errors)
    _required_string(template.get("hash"), "template.hash", errors)
    disk = template.get("disk_gb")
    try:
        valid_disk = (
            isinstance(disk, int)
            and not isinstance(disk, bool)
            and disk >= 130
            and math.isfinite(float(disk))
        )
    except (OverflowError, ValueError):
        valid_disk = False
    if not valid_disk:
        errors.append("template.disk_gb must be an integer of at least 130 GB")
    digest = template.get("image_digest")
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest)
    ):
        errors.append("template.image_digest must be null or sha256:<64 hex characters>")


def _validate_rental_section(
    rental: object,
    errors: list[str],
    *,
    max_hourly_usd_ceiling: float | None,
    max_total_usd_ceiling: float | None,
) -> None:
    _check_keys(
        rental,
        "rental",
        {"type", "max_hourly_usd", "max_total_usd", "max_runtime_hours"},
        errors,
    )
    if not isinstance(rental, dict):
        return
    if rental.get("type") != "on-demand":
        errors.append("rental.type must be on-demand")
    if max_hourly_usd_ceiling is not None or rental.get("max_hourly_usd") is not None:
        _positive_number(rental.get("max_hourly_usd"), "rental.max_hourly_usd", errors)
    if max_total_usd_ceiling is not None or rental.get("max_total_usd") is not None:
        _positive_number(rental.get("max_total_usd"), "rental.max_total_usd", errors)
    _positive_number(rental.get("max_runtime_hours"), "rental.max_runtime_hours", errors)
    for field, ceiling in (
        ("max_hourly_usd", max_hourly_usd_ceiling),
        ("max_runtime_hours", MAX_RUNTIME_HOURS_CEILING),
        ("max_total_usd", max_total_usd_ceiling),
    ):
        if ceiling is None:
            continue
        value = rental.get(field)
        if _is_number(value) and value > ceiling:
            errors.append(f"rental.{field} must not exceed {ceiling}")


def _validate_requirements_section(requirements: object, errors: list[str]) -> None:
    _check_keys(
        requirements,
        "requirements",
        {
            "gpu_name", "num_gpus", "gpu_ram_mb", "cpu_ram_mb",
            "cpu_cores_effective", "vms_enabled", "verified", "rentable",
        },
        errors,
    )
    if not isinstance(requirements, dict):
        return
    gpu_name = requirements.get("gpu_name")
    if not isinstance(gpu_name, str) or not SAFE_GPU_NAME.fullmatch(gpu_name):
        errors.append("requirements.gpu_name must use the Vast CLI token form, such as RTX_5090")
    for field in ("num_gpus", "gpu_ram_mb", "cpu_ram_mb", "cpu_cores_effective"):
        _positive_integer(requirements.get(field), f"requirements.{field}", errors)
    errors.extend(
        f"requirements.{field} must be true"
        for field in ("vms_enabled", "verified", "rentable")
        if requirements.get(field) is not True
    )


def _validate_top_level_fields(config: dict[str, Any], errors: list[str]) -> None:
    if config.get("schema_version") != 1 or isinstance(config.get("schema_version"), bool):
        errors.append("schema_version must be 1")
    label = config.get("label")
    if not isinstance(label, str) or not SAFE_LABEL.fullmatch(label):
        errors.append("label must contain 1-63 safe letters, digits, dots, underscores, or hyphens")
    if config.get("vast_cli_version") != PINNED_CLI_VERSION:
        errors.append(f"vast_cli_version must be pinned to {PINNED_CLI_VERSION}")
    fingerprint = config.get("operator_ssh_key_fingerprint")
    if not isinstance(fingerprint, str) or not OPENSSH_FINGERPRINT.fullmatch(fingerprint):
        errors.append("operator_ssh_key_fingerprint must be an OpenSSH SHA256 fingerprint")


def validate_config(
    config: object,
    *,
    max_hourly_usd_ceiling: float | None = MAX_HOURLY_USD_CEILING,
    max_total_usd_ceiling: float | None = MAX_TOTAL_USD_CEILING,
) -> dict[str, Any]:
    """Validate the complete instance contract; never fill missing values."""
    errors: list[str] = []
    if not isinstance(config, dict):
        raise PlanError("config must be a JSON object")

    forbidden = _find_forbidden_keys(config)
    if forbidden:
        errors.append("secret-like fields are not allowed: " + ", ".join(forbidden))

    top_keys = {
        "schema_version", "label", "vast_cli_version", "template", "rental",
        "requirements", "source_sha", "runtime_name", "runtime_lock_sha256",
        "operator_ssh_key_fingerprint",
    }
    _check_keys(config, "config", top_keys, errors)
    _validate_top_level_fields(config, errors)
    _validate_template_section(config.get("template"), errors)
    _validate_rental_section(
        config.get("rental"),
        errors,
        max_hourly_usd_ceiling=max_hourly_usd_ceiling,
        max_total_usd_ceiling=max_total_usd_ceiling,
    )
    _validate_requirements_section(config.get("requirements"), errors)

    source_sha = config.get("source_sha")
    if not isinstance(source_sha, str) or not HEX_SHA1_OR_SHA256.fullmatch(source_sha):
        errors.append("source_sha must be a full 40-character Git SHA-1 or 64-character SHA-256")
    _required_string(config.get("runtime_name"), "runtime_name", errors)
    runtime_sha = config.get("runtime_lock_sha256")
    if not isinstance(runtime_sha, str) or not SHA256.fullmatch(runtime_sha):
        errors.append("runtime_lock_sha256 must be a full 64-character SHA-256")

    if errors:
        raise PlanError("Invalid configuration:\n- " + "\n- ".join(errors))
    return config


def _strict_json(text: str, what: str, *, unique_keys: bool = True) -> Any:
    """json.loads that refuses NaN/Infinity and, unless unique_keys is False, duplicate object keys."""

    def nonfinite(value: str) -> None:
        raise PlanError(f"{what} contains a non-finite JSON value: {value}")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise PlanError(f"{what} contains a duplicate JSON object key")
            result[key] = value
        return result

    return json.loads(text, parse_constant=nonfinite, object_pairs_hook=unique if unique_keys else None)


def load_config(path: Path, *, price_caps: PriceCaps | None = None) -> dict[str, Any]:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PlanError(f"cannot read a valid UTF-8 config file: {path}") from error
    try:
        parsed = _strict_json(content, "config")
    except PlanError:
        raise
    except (ValueError, RecursionError) as error:
        raise PlanError(f"config is not valid finite JSON: {path}") from error
    if price_caps is None:
        return validate_config(parsed)
    if isinstance(parsed, dict) and isinstance(parsed.get("rental"), dict):
        if price_caps.hourly_override:
            parsed["rental"]["max_hourly_usd"] = price_caps.max_hourly_usd
        if price_caps.total_override:
            parsed["rental"]["max_total_usd"] = price_caps.max_total_usd
    return validate_config(
        parsed,
        max_hourly_usd_ceiling=price_caps.max_hourly_usd,
        max_total_usd_ceiling=price_caps.max_total_usd,
    )


def _run_cli(
    binary: str,
    args: Sequence[str],
    *,
    runner: Any = subprocess.run,
) -> str:
    """Run a CLI command without a shell and discard raw error output."""
    try:
        result = runner(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise PlanError("Vast CLI command could not be completed") from error
    if result.returncode != 0:
        raise PlanError(f"Vast CLI command failed with exit status {result.returncode}")
    return result.stdout


def _verify_cli_version(binary: str, expected: str, *, runner: Any = subprocess.run) -> None:
    output = _run_cli(binary, ["--version"], runner=runner)
    found_versions = re.findall(r"(?<!\d)(\d+\.\d+\.\d+)(?!\d)", output)
    if found_versions != [expected]:
        raise PlanError(
            f"Vast CLI version must be exactly {expected}; command reported an unexpected version"
        )


def _public_key_fingerprint(public_key: str) -> str | None:
    fields = public_key.strip().split()
    if len(fields) < 2 or not fields[0].startswith(("ssh-", "ecdsa-sha2-", "sk-")):
        return None
    try:
        key_blob = base64.b64decode(fields[1], validate=True)
    except (binascii.Error, ValueError):
        return None
    digest = base64.b64encode(hashlib.sha256(key_blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


def _parse_registered_ssh_keys(output: str) -> set[str]:
    try:
        payload: object = _strict_json(output, "Vast CLI output", unique_keys=False)
    except (json.JSONDecodeError, PlanError, ValueError, RecursionError) as error:
        raise PlanError("Vast CLI returned malformed JSON for registered SSH keys") from error
    if isinstance(payload, dict) and isinstance(payload.get("ssh_keys"), list):
        payload = payload["ssh_keys"]
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise PlanError("Vast CLI SSH-key result must be a JSON list of objects")
    fingerprints: set[str] = set()
    for item in payload:
        if item.get("deleted_at") is not None:
            continue
        key = item.get("key", item.get("public_key"))
        if isinstance(key, str):
            fingerprint = _public_key_fingerprint(key)
            if fingerprint is not None:
                fingerprints.add(fingerprint)
    return fingerprints


def _verify_operator_ssh_key(
    config: dict[str, Any], *, binary: str, runner: Any,
) -> None:
    output = _run_cli(binary, ["show", "ssh-keys", "--raw"], runner=runner)
    fingerprints = _parse_registered_ssh_keys(output)
    expected = config["operator_ssh_key_fingerprint"]
    if expected not in fingerprints:
        raise PlanError(
            "the configured operator SSH key is not registered with this Vast account; "
            "add that public key in the account UI before creating a VM; no rental was attempted"
        )


def _offer_query(config: dict[str, Any]) -> str:
    req = config["requirements"]
    rental = config["rental"]
    try:
        seconds = math.ceil(float(rental["max_runtime_hours"]) * 3600)
    except (OverflowError, ValueError) as error:
        raise PlanError("rental.max_runtime_hours is too large for a Vast duration filter") from error
    # The API returns RAM in MB and duration in seconds, but the pinned CLI
    # query parser accepts RAM in GB and duration in days, then scales them.
    # Round duration down and hourly price up to avoid excluding a valid offer
    # at the exact configured cap. _offer_matches applies the exact limits.
    duration_scaled = seconds * DURATION_FILTER_SCALE // 86400
    duration_whole, duration_fraction = divmod(duration_scaled, DURATION_FILTER_SCALE)
    duration_days = f"{duration_whole}.{duration_fraction:012d}"
    terms = [
        f"gpu_name={req['gpu_name']}",
        f"num_gpus={req['num_gpus']}",
        f"gpu_ram>={req['gpu_ram_mb'] / 1000:.3f}",
        f"cpu_ram>={req['cpu_ram_mb'] / 1000:.3f}",
        f"cpu_cores_effective>={req['cpu_cores_effective']}",
        f"duration>={duration_days}",
    ]
    if rental["max_hourly_usd"] is not None:
        hourly_scaled = int(
            (
                Decimal(str(rental["max_hourly_usd"])) * Decimal(HOURLY_FILTER_SCALE)
            ).to_integral_value(rounding=ROUND_CEILING)
        )
        hourly_whole, hourly_fraction = divmod(hourly_scaled, HOURLY_FILTER_SCALE)
        hourly_limit = f"{hourly_whole}.{hourly_fraction:08d}"
        terms.append(f"dph_total<={hourly_limit}")
    terms.extend(("vms_enabled=true", "verified=true", "rentable=true"))
    return " ".join(terms)


def _parse_offers(output: str) -> list[dict[str, Any]]:
    try:
        payload: object = _strict_json(output, "Vast CLI output", unique_keys=False)
    except (json.JSONDecodeError, PlanError) as error:
        raise PlanError("Vast CLI returned malformed JSON for the offer search") from error
    offers: object
    if isinstance(payload, list):
        offers = payload
    elif isinstance(payload, dict) and isinstance(payload.get("offers"), list):
        offers = payload["offers"]
    else:
        raise PlanError("Vast CLI offer result must be a JSON list")
    if not all(isinstance(item, dict) for item in offers):
        raise PlanError("Vast CLI offer result contains a non-object entry")
    return offers  # type: ignore[return-value]


def _num(offer: dict[str, Any], key: str) -> float | None:
    value = offer.get(key)
    try:
        if not _is_number(value) or not math.isfinite(float(value)):
            return None
    except (OverflowError, ValueError):
        return None
    return float(value)


def _offer_matches(offer: dict[str, Any], config: dict[str, Any]) -> bool:
    requirements = config["requirements"]
    rental = config["rental"]
    template = config["template"]
    checks: tuple[tuple[str, float], ...] = (
        ("num_gpus", float(requirements["num_gpus"])),
        ("gpu_ram", float(requirements["gpu_ram_mb"])),
        ("cpu_ram", float(requirements["cpu_ram_mb"])),
        ("cpu_cores_effective", float(requirements["cpu_cores_effective"])),
        ("disk_space", float(template["disk_gb"])),
    )
    offer_id = offer.get("id")
    if not isinstance(offer_id, int) or isinstance(offer_id, bool) or offer_id <= 0:
        return False
    if str(offer.get("gpu_name", "")).replace(" ", "_") != requirements["gpu_name"]:
        return False
    if any((_num(offer, field) is None or _num(offer, field) < minimum) for field, minimum in checks):
        return False
    hourly = _num(offer, "dph_total")
    if hourly is None or hourly < 0:
        return False
    if rental["max_hourly_usd"] is not None and hourly > float(rental["max_hourly_usd"]):
        return False
    for rate_field in ("storage_cost", "inet_up_cost", "inet_down_cost"):
        rate = _num(offer, rate_field)
        if rate is not None and rate < 0:
            return False
    if offer.get("vms_enabled") is not True or offer.get("rentable") is not True:
        return False
    if offer.get("verified") is not True and offer.get("verification") != "verified":
        return False
    if offer.get("is_bid") is not False:
        return False
    duration = _num(offer, "duration")
    required_seconds = math.ceil(float(rental["max_runtime_hours"]) * 3600)
    if duration is None or duration < required_seconds:
        return False
    return True


def build_plan(config: dict[str, Any], offers: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a sanitized plan from locally validated config and raw search data."""
    template = config["template"]
    rental = config["rental"]
    requirements = config["requirements"]
    runtime_hours = float(rental["max_runtime_hours"])
    matching = [offer for offer in offers if _offer_matches(offer, config)]
    planned: list[dict[str, Any]] = []
    for offer in matching:
        hourly = float(_num(offer, "dph_total") or 0.0)
        active_period_estimate = hourly * runtime_hours
        if not math.isfinite(active_period_estimate):
            raise PlanError("computed active-period cost exceeds the supported numeric range")
        storage_rate = _num(offer, "storage_cost")
        upload_rate = _num(offer, "inet_up_cost")
        download_rate = _num(offer, "inet_down_cost")
        # The CLI search uses --storage for the requested allocation, and
        # dph_total is the resulting total hourly offer price. Bandwidth is
        # usage-based; storage also continues while stopped until destruction.
        within_hourly = (
            rental["max_hourly_usd"] is None or hourly <= float(rental["max_hourly_usd"])
        )
        within_total = (
            rental["max_total_usd"] is None or active_period_estimate <= float(rental["max_total_usd"])
        )
        active_period_estimate_within_caps = within_hourly and within_total
        planned.append(
            {
                "offer_id": offer["id"],
                "gpu": {"name": offer["gpu_name"], "count": int(_num(offer, "num_gpus") or 0)},
                "host_capacity": {
                    "gpu_ram_mb": int(_num(offer, "gpu_ram") or 0),
                    "cpu_ram_mb": int(_num(offer, "cpu_ram") or 0),
                    "effective_vcpus": int(_num(offer, "cpu_cores_effective") or 0),
                    "disk_capacity_gb": int(_num(offer, "disk_space") or 0),
                    "vm_enabled": offer["vms_enabled"],
                },
                "allocation_note": (
                    "Offer values describe advertised host/offer capacity; the actual VM allocation "
                    "must be checked after provisioning."
                ),
                "rates": {
                    "total_offer_usd_per_hour_for_requested_storage": round(hourly, 6),
                    "storage_usd_per_gb_month": storage_rate,
                    "upload_usd_per_gb": upload_rate,
                    "download_usd_per_gb": download_rate,
                },
                "cost_projection": {
                    "runtime_hours": runtime_hours,
                    "active_period_total_usd_at_max_runtime": round(active_period_estimate, 2),
                    "active_period_within_hourly_cap": within_hourly,
                    "active_period_within_total_cap": within_total,
                    "transfer_cost_included": False,
                    "post_stop_storage_bounded": False,
                    "all_in_total_cap_status": "unknown_until_transfer_and_storage_retention_are_bounded",
                    "note": (
                        "The active-period projection uses Vast's total hourly offer price with the "
                        "requested storage allocation. Upload/download charges depend on actual use. "
                        "Storage continues while stopped until the instance is destroyed, so the "
                        "all-in total is not bounded by max_runtime_hours alone."
                    ),
                },
                "active_period_estimate_within_caps": active_period_estimate_within_caps,
            }
        )
    return {
        "schema_version": 1,
        "read_only": True,
        "template": {
            "name": template["name"],
            "image": template["image"],
            "hash": template["hash"],
            "image_digest": template.get("image_digest"),
            "disk_gb": template["disk_gb"],
        },
        "template_identity_status": "configured_hash_not_live_verified",
        "pinned_source_sha": config["source_sha"],
        "runtime_name": config["runtime_name"],
        "runtime_lock_sha256": config["runtime_lock_sha256"],
        "requirements": {
            "gpu_name": requirements["gpu_name"],
            "num_gpus": requirements["num_gpus"],
            "gpu_ram_mb_minimum": requirements["gpu_ram_mb"],
            "cpu_ram_mb_minimum": requirements["cpu_ram_mb"],
            "effective_vcpus_minimum": requirements["cpu_cores_effective"],
            "vm_enabled": requirements["vms_enabled"],
            "verified": requirements["verified"],
            "rental_type": rental["type"],
        },
        "caps": {
            "max_hourly_usd": rental["max_hourly_usd"],
            "max_total_usd": rental["max_total_usd"],
            "max_runtime_hours": rental["max_runtime_hours"],
        },
        "offers": planned[:MAX_RESULTS],
        "proposed_actions": [
            "Review a matching offer and the current hourly and variable rates.",
            "Confirm the selected template hash and application runtime lock against the intended source.",
            "Verify actual VM CPU, memory, GPU, disk, driver, and runtime allocation after provisioning.",
            "Create only after a separate explicit operator action; this plan did not rent an instance.",
        ],
    }


def run_plan(
    config: dict[str, Any],
    *,
    binary: str = "vastai",
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
    return build_plan(config, _search_offers(config, binary, runner))


def _validated_state_path(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise PlanError("state file must not be a symbolic link")
    resolved = candidate.resolve(strict=False)
    for directory in (resolved.parent, *resolved.parent.parents):
        if (directory / ".git").exists():
            raise PlanError("private lifecycle state must be stored outside every Git worktree")
    missing_directories: list[Path] = []
    directory = resolved.parent
    while not directory.exists():
        missing_directories.append(directory)
        parent = directory.parent
        if parent == directory:
            break
        directory = parent
    for directory in reversed(missing_directories):
        try:
            directory.mkdir(mode=0o700)
            os.chmod(directory, 0o700)
        except FileExistsError:
            pass
        except OSError as error:
            raise PlanError("private lifecycle state directory could not be created") from error
    directory = resolved.parent
    while directory.exists():
        try:
            directory_info = directory.stat()
        except OSError as error:
            raise PlanError("private lifecycle state directory cannot be inspected") from error
        directory_mode = stat.S_IMODE(directory_info.st_mode)
        shared_write_is_safe = (
            directory_info.st_uid == 0
            and bool(directory_mode & stat.S_ISVTX)
        )
        if directory_mode & 0o022 and not shared_write_is_safe:
            raise PlanError("private lifecycle state cannot use a group/world-writable directory")
        parent = directory.parent
        if parent == directory:
            break
        directory = parent
    if resolved.exists():
        try:
            state_info = resolved.stat()
        except OSError as error:
            raise PlanError("private lifecycle state file cannot be inspected") from error
        if state_info.st_uid != os.geteuid() or stat.S_IMODE(state_info.st_mode) & 0o077:
            raise PlanError("private lifecycle state file must be owned by this user with mode 0600")
    return resolved


@contextmanager
def _state_lock(state_path: Path):
    """Serialize lifecycle operations account-wide, even across custom state paths."""
    del state_path  # Lock identity is account-wide; a custom state path cannot bypass it.
    lock_path = DEFAULT_LOCK_PATH.expanduser()
    try:
        lock_path = _validated_state_path(lock_path)
        if lock_path.is_symlink():
            raise PlanError("state lock must not be a symbolic link")
        if lock_path.exists():
            lock_info = lock_path.stat()
            if lock_info.st_uid != os.geteuid() or stat.S_IMODE(lock_info.st_mode) & 0o077:
                raise PlanError("private lifecycle state lock must be owned by this user with mode 0600")
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
    except PlanError:
        raise
    except OSError as error:
        raise PlanError("cannot create the private lifecycle state lock") from error
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PlanError("another lifecycle operation is using this state file") from error
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _load_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise PlanError("private lifecycle state must be a regular file")
    try:
        payload = _strict_json(path.read_text(encoding="utf-8"), "private lifecycle state")
    except PlanError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise PlanError("private lifecycle state is unreadable or malformed") from error
    if not isinstance(payload, dict):
        raise PlanError("private lifecycle state must be a JSON object")
    if payload.get("schema_version") != 1 or isinstance(payload.get("schema_version"), bool):
        raise PlanError("private lifecycle state has an unsupported schema version")
    state_status = payload.get("status")
    if not isinstance(state_status, str) or state_status not in STATE_STATUSES:
        raise PlanError("private lifecycle state has an unknown operation status")
    label = payload.get("label")
    if not isinstance(label, str) or not SAFE_LABEL.fullmatch(label):
        raise PlanError("private lifecycle state has an invalid label")
    instance_id = payload.get("instance_id")
    if instance_id is not None and _positive_id(instance_id) is None:
        raise PlanError("private lifecycle state has an invalid instance ID")
    if instance_id is None and payload["status"] not in {
        "creating", "create_uncertain", "resolved_absent",
    }:
        raise PlanError("private lifecycle state is missing a required instance ID")
    identity = payload.get("identity")
    if not isinstance(identity, dict) or identity.get("label") != label:
        raise PlanError("private lifecycle state has an invalid resource identity")
    identity_requirements = identity.get("requirements")
    if (
        not isinstance(identity.get("template_hash"), str)
        or not identity.get("template_hash")
        or not isinstance(identity.get("image"), str)
        or not isinstance(identity.get("disk_gb"), int)
        or isinstance(identity.get("disk_gb"), bool)
        or not isinstance(identity_requirements, dict)
    ):
        raise PlanError("private lifecycle state has an incomplete resource identity")
    if any(
        not isinstance(identity_requirements.get(field), int)
        or isinstance(identity_requirements.get(field), bool)
        or identity_requirements[field] <= 0
        for field in ("num_gpus", "gpu_ram_mb", "cpu_ram_mb", "cpu_cores_effective")
    ) or not isinstance(identity_requirements.get("gpu_name"), str):
        raise PlanError("private lifecycle state has invalid resource requirements")
    candidates = payload.get("candidate_instance_ids", [])
    if not isinstance(candidates, list) or any(_positive_id(candidate) is None for candidate in candidates):
        raise PlanError("private lifecycle state has invalid reconciliation evidence")
    if _find_forbidden_keys(payload):
        raise PlanError("private lifecycle state contains a secret-like field")
    return payload


def _write_state(path: Path, state: dict[str, Any]) -> None:
    """Atomically persist the secret-free instance identity with owner-only mode."""
    path = _validated_state_path(path)
    if path.is_symlink():
        raise PlanError("private lifecycle state must not be a symbolic link")
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    descriptor = -1
    temporary_path: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary_path = Path(name)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = -1
            json.dump(state, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
        os.chmod(path, 0o600)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (OSError, TypeError, ValueError) as error:
        raise PlanError("private lifecycle state could not be written atomically") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _positive_id(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= MAX_INSTANCE_ID:
        return value
    if isinstance(value, str) and value.isdecimal() and len(value) <= 20:
        try:
            parsed = int(value)
        except ValueError:
            return None
        return parsed if 0 < parsed <= MAX_INSTANCE_ID else None
    return None


def _parse_instance_list(output: str) -> list[dict[str, Any]]:
    try:
        payload: object = _strict_json(output, "Vast CLI output", unique_keys=False)
    except (json.JSONDecodeError, PlanError, ValueError, RecursionError) as error:
        raise PlanError("Vast CLI returned malformed JSON for the instance inventory") from error
    if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
        payload = payload["instances"]
    elif isinstance(payload, dict) and any(
        key in payload for key in ("id", "instance_id", "new_contract")
    ):
        payload = [payload]
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise PlanError("Vast CLI instance inventory must be a JSON list of objects")
    instances = payload
    seen: set[int] = set()
    for instance in instances:
        instance_id = _instance_id(instance)
        if instance_id is None:
            raise PlanError("Vast CLI instance inventory contains an invalid identity")
        if instance_id in seen:
            raise PlanError("Vast CLI instance inventory contains a duplicate identity")
        seen.add(instance_id)
    return instances


def _instance_id(instance: dict[str, Any]) -> int | None:
    for key in ("id", "instance_id", "new_contract"):
        if key in instance:
            return _positive_id(instance[key])
    return None


def _parse_single_instance(output: str) -> dict[str, Any]:
    instances = _parse_instance_list(output)
    if len(instances) != 1:
        raise PlanError("Vast CLI returned an ambiguous instance detail result")
    return instances[0]


def _parse_created_id(output: str) -> int | None:
    try:
        payload: object = _strict_json(output, "Vast CLI output", unique_keys=False)
    except (json.JSONDecodeError, PlanError, ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    ids: set[int] = set()
    for key in ("new_contract", "instance_id", "id"):
        if key in payload:
            parsed = _positive_id(payload[key])
            if parsed is not None:
                ids.add(parsed)
    return next(iter(ids)) if len(ids) == 1 else None


def _list_instances(binary: str, *, runner: Any) -> list[dict[str, Any]]:
    output = _run_cli(binary, ["show", "instances", "--raw"], runner=runner)
    return _parse_instance_list(output)


def _show_instance(binary: str, instance_id: int, *, runner: Any) -> dict[str, Any]:
    output = _run_cli(
        binary, ["show", "instance", str(instance_id), "--raw"], runner=runner
    )
    instance = _parse_single_instance(output)
    if _instance_id(instance) != instance_id:
        raise PlanError("Vast CLI returned a different instance identity than requested")
    return instance


def _resource_identity(config: dict[str, Any]) -> dict[str, Any]:
    template = config["template"]
    requirements = config["requirements"]
    return {
        "label": config["label"],
        "template_hash": template["hash"],
        "image": template["image"],
        "image_digest": template.get("image_digest"),
        "disk_gb": template["disk_gb"],
        "requirements": {
            "gpu_name": requirements["gpu_name"],
            "num_gpus": requirements["num_gpus"],
            "gpu_ram_mb": requirements["gpu_ram_mb"],
            "cpu_ram_mb": requirements["cpu_ram_mb"],
            "cpu_cores_effective": requirements["cpu_cores_effective"],
        },
    }


def _image_matches(observed: object, configured: object) -> bool:
    """Match the configured image, or the tag Vast resolves for an untagged one."""
    if not isinstance(observed, str) or not isinstance(configured, str):
        return False
    untagged = ":" not in configured.rsplit("/", 1)[-1] and "@" not in configured
    return observed == configured or (untagged and observed.startswith(configured + ":"))


def _image_identity_matches(instance: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Match the immutable template and image identity."""
    # The pinned Vast CLI's raw instance objects preserve API names.
    template_hash = instance.get("template_hash_id")
    image = instance.get("image_uuid")
    if template_hash is not None:
        if template_hash != identity.get("template_hash"):
            return False
    elif not _image_matches(image, identity.get("image")):
        return False
    if image is not None and not _image_matches(image, identity.get("image")):
        return False
    return identity.get("image_digest") is None or instance.get("image_digest") == identity["image_digest"]


def _requirements_met(instance: dict[str, Any], identity: dict[str, Any]) -> bool:
    """The advertised GPU, GPU count, and resource minimums the config asked for."""
    requirements = identity["requirements"]
    if str(instance.get("gpu_name", "")).replace(" ", "_") != requirements["gpu_name"]:
        return False
    exact_checks = (("num_gpus", requirements["num_gpus"]),)
    minimum_checks = (
        ("gpu_ram", requirements["gpu_ram_mb"]),
        ("cpu_ram", requirements["cpu_ram_mb"]),
        ("cpu_cores_effective", requirements["cpu_cores_effective"]),
        ("disk_space", identity["disk_gb"]),
    )
    for field, expected in exact_checks:
        observed = _num(instance, field)
        if observed is None or observed != float(expected):
            return False
    for field, minimum in minimum_checks:
        observed = _num(instance, field)
        if observed is None or observed < float(minimum):
            return False
    return True


def _resource_matches(instance: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Match inventory resources only when label and advertised allocation agree."""
    return (
        instance.get("label") == identity["label"]
        and _image_identity_matches(instance, identity)
        and _requirements_met(instance, identity)
    )


def _known_state_identity_matches(
    instance: dict[str, Any], state: dict[str, Any],
) -> bool:
    """Match the recorded ID, label and immutable template/image identity."""
    if _instance_id(instance) != state.get("instance_id") or instance.get("label") != state.get("label"):
        return False
    identity = state.get("identity")
    return isinstance(identity, dict) and _image_identity_matches(instance, identity)


def _known_state_resource_matches(
    instance: dict[str, Any], state: dict[str, Any],
) -> bool:
    """Verify that the recorded VM also meets its requested resource minimums."""
    return _known_state_identity_matches(instance, state) and _requirements_met(instance, state["identity"])


def _label_instances(instances: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    return [
        instance for instance in instances
        if instance.get("label") == label
        and str(instance.get("actual_status", "")).lower() != "destroyed"
    ]


def _search_offers(config: dict[str, Any], binary: str, runner: Any) -> list[dict[str, Any]]:
    command = [
        "search", "offers", _offer_query(config),
        "--type", "on-demand",
        "--order", "dph_total",
        "--limit", str(MAX_RESULTS),
        "--storage", str(config["template"]["disk_gb"]),
        "--raw",
    ]
    return _parse_offers(_run_cli(binary, command, runner=runner))


def _offer_for_create(
    config: dict[str, Any], offer_id: int, *, binary: str, runner: Any,
) -> dict[str, Any]:
    offers = _search_offers(config, binary, runner)
    selected = [offer for offer in offers if _positive_id(offer.get("id")) == offer_id]
    if len(selected) != 1 or not _offer_matches(selected[0], config):
        raise PlanError("selected offer is no longer present within the configured resource and hourly caps")
    offer = selected[0]
    try:
        hourly = Decimal(str(offer["dph_total"]))
        runtime = Decimal(str(config["rental"]["max_runtime_hours"]))
        active_total = hourly * runtime
        raw_total_cap = config["rental"]["max_total_usd"]
        total_cap = Decimal(str(raw_total_cap)) if raw_total_cap is not None else None
    except (KeyError, ArithmeticError, ValueError) as error:
        raise PlanError("selected offer cannot be checked against the configured total cap") from error
    check_values = (hourly, runtime, active_total) + (() if total_cap is None else (total_cap,))
    if not all(value.is_finite() for value in check_values):
        raise PlanError("selected offer has non-finite spend evidence")
    if total_cap is not None and active_total > total_cap:
        raise PlanError("selected offer exceeds the configured active-runtime total cap")
    return offer


def _parse_user_credit(output: str) -> Decimal:
    try:
        payload: object = _strict_json(output, "Vast CLI output", unique_keys=False)
    except (json.JSONDecodeError, PlanError, ValueError, RecursionError) as error:
        raise PlanError("Vast CLI returned malformed JSON for account credit") from error
    if not isinstance(payload, dict) or not _is_number(payload.get("credit")):
        raise PlanError("Vast CLI user info did not include a numeric credit field")
    try:
        credit = Decimal(str(payload["credit"]))
    except (ArithmeticError, ValueError) as error:
        raise PlanError("Vast CLI account credit is not a valid number") from error
    if not credit.is_finite():
        raise PlanError("Vast CLI account credit is not finite")
    return credit


def _validate_credit_gate_args(
    *,
    planned_hours: float | None,
    planned_boxes: int | None,
    pilot_usd: float | None,
    default_planned_hours: float,
) -> tuple[Decimal, int, Decimal]:
    if (planned_boxes is not None or pilot_usd is not None) and planned_hours is None:
        raise PlanError("credit gate requires --planned-hours")
    effective_hours = default_planned_hours if planned_hours is None else planned_hours
    if not _is_number(effective_hours) or not math.isfinite(float(effective_hours)) or float(effective_hours) <= 0:
        raise PlanError("--planned-hours must be a finite number greater than zero")
    boxes = 1 if planned_boxes is None else planned_boxes
    if not isinstance(boxes, int) or isinstance(boxes, bool) or boxes < 1:
        raise PlanError("--planned-boxes must be an integer >= 1")
    pilot = 0.0 if pilot_usd is None else pilot_usd
    if not _is_number(pilot) or not math.isfinite(float(pilot)) or float(pilot) < 0:
        raise PlanError("--pilot-usd must be a finite number >= 0")
    return Decimal(str(effective_hours)), boxes, Decimal(str(pilot))


CREDIT_GATE_USABLE_FRACTION = Decimal("0.85")


def _remaining_hours_for_box(state: dict[str, Any], max_hours: float, now: datetime) -> float:
    status = state.get("status")
    deadline = state.get("runtime_deadline")
    estimated: float | None = None
    if isinstance(deadline, str):
        try:
            delta = (datetime.fromisoformat(deadline) - now).total_seconds() / 3600.0
            # An overdue box with a burning status is still billing (deadline is advisory only).
            estimated = delta if delta > 0 else max_hours
        except ValueError:
            pass
    if estimated is None:
        running_since = state.get("running_since")
        if isinstance(running_since, str):
            try:
                elapsed = max(0.0, (now - datetime.fromisoformat(running_since)).total_seconds() / 3600.0)
                remaining = max_hours - elapsed
                estimated = remaining if remaining > 0 else max_hours
            except ValueError:
                pass
    if estimated is None:
        estimated = max_hours
    if status in UNCERTAIN_BURNING_STATUSES:
        return max(estimated, max_hours)
    return estimated


def _other_running_boxes_remaining_burn(current_state_path: Path, now: datetime) -> Decimal:
    """Sum hourly * remaining_hours across every other running or uncertain tracked box state file."""
    current_resolved = current_state_path.expanduser().resolve(strict=False)
    search_dirs = {DEFAULT_STATE.expanduser().resolve(strict=False).parent, current_resolved.parent}
    seen_files: set[Path] = set()
    total_burn = Decimal(0)
    for directory in sorted(search_dirs):
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            entries = sorted(directory.glob("*.json"))
        except OSError:
            continue
        for candidate in entries:
            resolved = candidate.resolve(strict=False)
            if resolved == current_resolved or resolved in seen_files:
                continue
            seen_files.add(resolved)
            try:
                state = _load_state(candidate)
            except PlanError:
                continue
            if state is None or state.get("status") not in RUNNING_BOX_STATUSES:
                continue
            if state.get("status") == "inventory_reconciled" and state.get("last_actual_status") in {
                "stopped", "destroyed"
            }:
                continue
            offer = state.get("selected_offer") or {}
            hourly = offer.get("dph_total_usd_per_hour")
            max_hours = offer.get("configured_max_runtime_hours")
            if not _is_number(hourly) or float(hourly) <= 0 or not _is_number(max_hours) or float(max_hours) <= 0:
                continue
            remaining = _remaining_hours_for_box(state, float(max_hours), now)
            total_burn += Decimal(str(hourly)) * Decimal(str(remaining))
    return total_burn


def _check_credit_gate(  # noqa: PLR0913  # keyword-only credit gate inputs
    offer: dict[str, Any],
    *,
    planned_hours: Decimal,
    planned_boxes: int,
    pilot_usd: Decimal,
    state_path: Path,
    now: datetime,
    binary: str,
    runner: Any,
) -> dict[str, Any]:
    credit = _parse_user_credit(_run_cli(binary, ["show", "user", "--raw"], runner=runner))
    hourly = Decimal(str(offer["dph_total"]))
    new_box_spend = hourly * planned_hours * Decimal(planned_boxes) + pilot_usd
    other_burn = _other_running_boxes_remaining_burn(state_path, now)
    projected_spend = new_box_spend + other_burn
    reserve_fraction = Decimal(1) - CREDIT_GATE_USABLE_FRACTION
    usable_pct = int(CREDIT_GATE_USABLE_FRACTION * Decimal(100))
    reserve_pct = int(reserve_fraction * Decimal(100))
    usable_credit = credit * CREDIT_GATE_USABLE_FRACTION
    reserve = credit * reserve_fraction
    passed = projected_spend <= usable_credit
    status = "PASS" if passed else "FAIL"
    other_note = f", other_running_burn=${other_burn:.2f}" if other_burn > 0 else ""
    print(  # noqa: T201  # operator CLI credit gate report to stderr
        f"Credit gate {status}: credit=${credit:.2f}, projected_spend=${projected_spend:.2f}"
        f"{other_note}, reserve=${reserve:.2f} ({reserve_pct}%), usable=${usable_credit:.2f}",
        file=sys.stderr,
    )
    if not passed:
        raise PlanError(
            f"credit gate FAIL: projected spend ${projected_spend:.2f}{other_note} exceeds "
            f"{usable_pct}% of account credit ${credit:.2f} "
            f"(usable ${usable_credit:.2f}, reserve ${reserve:.2f}); no rental was attempted"
        )
    return {
        "status": "PASS",
        "credit_usd": float(round(credit, 2)),
        "projected_spend_usd": float(round(projected_spend, 2)),
        "other_running_boxes_burn_usd": float(round(other_burn, 2)),
        "reserve_usd": float(round(reserve, 2)),
        "usable_credit_usd": float(round(usable_credit, 2)),
    }


def _parse_manifest_entry(raw: str, *, context: str) -> tuple[str, str]:
    match = SHA256_MANIFEST_LINE.fullmatch(raw)
    if match is None:
        raise PlanError(f"destroy refused: malformed entry in {context}")
    digest, rel = match.group(1).lower(), match.group(2)
    rel = rel.removeprefix("./")
    if not rel or rel == "VERIFIED" or Path(rel).is_absolute() or ".." in rel.split("/"):
        raise PlanError(f"destroy refused: unsafe path {rel!r} in {context}")
    return rel, digest


def _hash_local_output_dir(output_dir: Path) -> dict[str, str]:
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise PlanError(f"destroy refused: output directory {output_dir} is missing or not a real directory")
    local: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(output_dir):
        for dname in dirnames:
            if (Path(dirpath) / dname).is_symlink():
                raise PlanError(f"destroy refused: symlinked subdirectory in {output_dir}")
        for name in filenames:
            full = Path(dirpath) / name
            rel = os.path.relpath(full, output_dir).replace(os.sep, "/")
            if rel == "VERIFIED":
                continue
            if full.is_symlink() or not full.is_file():
                raise PlanError(f"destroy refused: non-regular or symlinked file {rel!r} in {output_dir}")
            digest = hashlib.sha256()
            try:
                with full.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError as error:
                raise PlanError(f"destroy refused: unreadable output file {rel!r} in {output_dir}") from error
            local[rel] = digest.hexdigest()
    return local


def _parse_verified_header(
    header: str,
    marker: Path,
    recorded: dict[str, int | str | None],
) -> None:
    if header.startswith("instance_id="):
        if recorded["instance_id"] is not None:
            raise PlanError(f"destroy refused: duplicate instance_id in VERIFIED manifest ({marker})")
        instance_id = _positive_id(header.split("=", 1)[1].strip())
        if instance_id is None:
            raise PlanError(f"destroy refused: invalid instance_id in VERIFIED manifest ({marker})")
        recorded["instance_id"] = instance_id
        return
    if header.startswith("run="):
        if recorded["run"] is not None:
            raise PlanError(f"destroy refused: duplicate run name in VERIFIED manifest ({marker})")
        candidate_run = header.split("=", 1)[1].strip()
        if not SAFE_RUN_NAME.fullmatch(candidate_run):
            raise PlanError(f"destroy refused: invalid run name in VERIFIED manifest ({marker})")
        recorded["run"] = candidate_run
        return
    if header == "provenance: missing":
        if recorded["provenance"] is not None:
            raise PlanError(f"destroy refused: duplicate provenance header in VERIFIED manifest ({marker})")
        recorded["provenance"] = "missing"
        return
    raise PlanError(f"destroy refused: unexpected header in VERIFIED manifest ({marker})")


def _parse_verified_marker(
    content: str,
    marker: Path,
) -> tuple[int | None, str | None, dict[str, str]]:
    recorded: dict[str, int | str | None] = {"instance_id": None, "run": None, "provenance": None}
    expected: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            _parse_verified_header(line[1:].strip(), marker, recorded)
            continue
        rel, digest = _parse_manifest_entry(raw, context=f"VERIFIED manifest ({marker})")
        if rel in expected:
            raise PlanError(f"destroy refused: duplicate path {rel!r} in VERIFIED manifest ({marker})")
        expected[rel] = digest
    rec_inst = recorded["instance_id"]
    rec_run = recorded["run"]
    return (
        rec_inst if isinstance(rec_inst, int) else None,
        rec_run if isinstance(rec_run, str) else None,
        expected,
    )


def _verify_local_manifest_files(output_dir: Path, expected: dict[str, str]) -> None:
    local = _hash_local_output_dir(output_dir)
    missing = sorted(set(expected) - set(local))
    extra = sorted(set(local) - set(expected))
    mismatched = sorted(k for k in set(expected) & set(local) if expected[k] != local[k])
    if missing:
        raise PlanError(f"destroy refused: VERIFIED manifest in {output_dir} has missing files: {missing}")
    if extra:
        raise PlanError(f"destroy refused: VERIFIED manifest in {output_dir} has extra unverified files: {extra}")
    if mismatched:
        raise PlanError(f"destroy refused: VERIFIED manifest in {output_dir} has digest mismatch for: {mismatched}")


def _verify_remote_manifest(output_dir: Path, expected: dict[str, str], remote_manifest: str) -> None:
    remote: dict[str, str] = {}
    for raw in remote_manifest.splitlines():
        if not raw.strip():
            continue
        rel, digest = _parse_manifest_entry(raw, context="remote VM manifest")
        if rel in remote:
            raise PlanError(f"destroy refused: duplicate path {rel!r} in remote VM manifest")
        remote[rel] = digest
    if not remote:
        raise PlanError("destroy refused: remote VM manifest is empty")
    r_missing = sorted(set(remote) - set(expected))
    r_extra = sorted(set(expected) - set(remote))
    r_mismatched = sorted(k for k in set(remote) & set(expected) if remote[k] != expected[k])
    if r_missing or r_extra or r_mismatched:
        raise PlanError(
            f"destroy refused: local VERIFIED outputs in {output_dir} do not match VM "
            f"(remote_only={r_missing}, local_only={r_extra}, changed={r_mismatched})"
        )


def _verify_output_marker(
    output_dir: Path,
    *,
    expected_instance_id: int,
    expected_run: str | None,
    remote_manifest: str | None = None,
) -> None:
    marker = output_dir / "VERIFIED"
    if marker.is_symlink() or not marker.is_file():
        raise PlanError(
            f"destroy refused: no valid VERIFIED manifest found in {output_dir}; "
            "fetch and verify outputs first, or pass --force-unverified in addition to --ack-data-loss"
        )
    try:
        content = marker.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise PlanError(f"destroy refused: VERIFIED manifest in {output_dir} is unreadable") from error
    recorded_instance, recorded_run, expected = _parse_verified_marker(content, marker)
    if not expected:
        raise PlanError(f"destroy refused: VERIFIED manifest in {output_dir} contains no verified files")
    if recorded_instance != expected_instance_id:
        raise PlanError(
            f"destroy refused: VERIFIED manifest in {output_dir} is stamped for instance {recorded_instance}, "
            f"not instance {expected_instance_id}"
        )
    want_run = output_dir.name if expected_run is None else expected_run
    if recorded_run != want_run:
        raise PlanError(
            f"destroy refused: VERIFIED manifest in {output_dir} is stamped for run {recorded_run!r}, "
            f"not run {want_run!r}"
        )
    _verify_local_manifest_files(output_dir, expected)
    if remote_manifest is not None:
        _verify_remote_manifest(output_dir, expected, remote_manifest)


def _default_box_output_dir(box: str | None) -> Path:
    root = Path(os.environ.get(ENV_OUTPUTS_DIR, str(DEFAULT_OUTPUTS_DIR)))
    return root / box if box is not None else root


def _state_for_create(
    config: dict[str, Any],
    offer: dict[str, Any] | None,
    *,
    status: str = "creating",
    instance: dict[str, Any] | None = None,
    no_price_ceiling: bool = False,
) -> dict[str, Any]:
    rental = config["rental"]
    selected_offer = None
    if offer is not None:
        hourly = _num(offer, "dph_total")
        selected_offer = {
            "offer_id": offer["id"],
            "dph_total_usd_per_hour": hourly,
            "active_runtime_usd_estimate": round(
                float(hourly or 0.0) * float(rental["max_runtime_hours"]), 2
            ),
            "storage_usd_per_gb_month": _num(offer, "storage_cost"),
            "upload_usd_per_gb": _num(offer, "inet_up_cost"),
            "download_usd_per_gb": _num(offer, "inet_down_cost"),
            "configured_max_runtime_hours": rental["max_runtime_hours"],
            "configured_max_total_usd": rental["max_total_usd"],
        }
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "label": config["label"],
        "instance_id": _instance_id(instance) if instance is not None else None,
        "identity": _resource_identity(config),
        "selected_offer": selected_offer,
        "provenance": {
            "template_hash": config["template"]["hash"],
            "image": config["template"]["image"],
            "image_digest": config["template"].get("image_digest"),
            "source_sha": config["source_sha"] if offer is not None else None,
            "runtime_name": config["runtime_name"] if offer is not None else None,
            "runtime_lock_sha256": config["runtime_lock_sha256"] if offer is not None else None,
            "status": (
                "configured_at_create_request" if offer is not None
                else "unknown_for_preexisting_resource"
            ),
        },
        "candidate_instance_ids": (
            [_instance_id(instance)] if instance is not None else []
        ),
        "last_actual_status": _status(instance) if instance is not None else None,
    }
    if no_price_ceiling:
        state["no_price_ceiling"] = True
    return state


def _status(instance: dict[str, Any]) -> str | None:
    value = instance.get("actual_status")
    if value is None:
        return None
    if not isinstance(value, str):
        raise PlanError("Vast CLI returned an invalid instance status")
    normalized = value.strip().lower()
    if normalized in {"", "null"}:
        return None
    if normalized not in KNOWN_INSTANCE_STATUSES:
        raise PlanError("Vast CLI returned an unsupported instance status")
    # A stopped Vast VM reports "exited"; read it as stopped so stop, reconcile and start agree.
    return "stopped" if normalized == "exited" else normalized


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _billing_warning(instance_id: object) -> str:
    return (
        f"instance {instance_id} may still be billing; run `manage.py stop` or "
        "`manage.py destroy` to end charges"
    )


def _stamp_runtime(state: dict[str, Any], config: dict[str, Any], now: datetime, *, created: bool) -> None:
    if created:
        state["created_at"] = now.isoformat()
    state["runtime_deadline"] = (
        now + timedelta(hours=float(config["rental"]["max_runtime_hours"]))
    ).isoformat()
    # The GPU bills only while running, so remember when this running interval began.
    state["running_since"] = now.isoformat()
    if created:
        state["running_hours"] = 0.0


def _bank_running_hours(state: dict[str, Any], now: datetime) -> None:
    """Fold the finished running interval into running_hours once the box is confirmed stopped."""
    since = state.get("running_since")
    if since is None or state.get("status") != "stopped":
        return
    try:
        ran = max(0.0, (now - datetime.fromisoformat(since)).total_seconds() / 3600)
    except (TypeError, ValueError):
        return  # keep running_since: counting from it overestimates, which errs safe
    state["running_hours"] = round(float(state.get("running_hours") or 0.0) + ran, 4)
    state["running_since"] = None


STOPPED_STORAGE_USD_PER_GB_MONTH = 0.20  # Vast's usual disk rate when the offer does not state one
HOURS_PER_MONTH = 730


def _estimated_spend(state: dict[str, Any], offer: dict[str, Any], now: datetime, elapsed: float, hourly: float) -> float:
    """Running hours at the GPU rate plus stopped hours at the disk rate.

    A state from before running time was tracked has no running_hours, so every hour since create
    is charged at the GPU rate, which only overestimates.
    """
    if "running_hours" not in state:
        return elapsed * hourly
    running = float(state.get("running_hours") or 0.0)
    try:
        running += max(0.0, (now - datetime.fromisoformat(state["running_since"])).total_seconds() / 3600)
    except (KeyError, TypeError, ValueError):
        pass  # not running now
    stopped = max(0.0, elapsed - running)
    disk_gb = (state.get("identity") or {}).get("disk_gb")
    rate = offer.get("storage_usd_per_gb_month")
    disk_hourly = (rate if _is_number(rate) else STOPPED_STORAGE_USD_PER_GB_MONTH) * (
        disk_gb if _is_number(disk_gb) else 130) / HOURS_PER_MONTH
    return running * hourly + stopped * disk_hourly


def _settle_running_clock(state: dict[str, Any], now: datetime) -> None:
    """After reconcile: bank a stopped box's hours, or start counting a box found running."""
    _bank_running_hours(state, now)
    if state.get("status") == "ready" and "running_hours" in state and state.get("running_since") is None:
        state["running_since"] = now.isoformat()  # start time unknown: counting from now undercounts, so note it
        state["running_clock_note"] = "running time before reconcile was not tracked"


def _cost_visibility(state: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Elapsed hours and estimated spend from recorded state; None when unknown."""
    elapsed = spend = None
    try:
        elapsed = round((now - datetime.fromisoformat(state["created_at"])).total_seconds() / 3600, 4)
    except (KeyError, TypeError, ValueError):
        pass
    offer = state.get("selected_offer") or {}
    hourly = offer.get("dph_total_usd_per_hour")
    if elapsed is not None and _is_number(hourly):
        spend = round(_estimated_spend(state, offer, now, elapsed, hourly), 2)
    stopped = state.get("status") == "stopped"   # past the deadline no longer matters; only storage bills
    warnings = []
    try:
        if not stopped and now > datetime.fromisoformat(state["runtime_deadline"]):
            warnings.append("runtime deadline exceeded; stop the instance")
    except (KeyError, TypeError, ValueError):
        pass
    max_total = offer.get("configured_max_total_usd")
    if spend is not None and _is_number(max_total) and spend > max_total:
        warnings.append("estimated spend exceeds configured max_total_usd; "
                        + ("destroy the instance once its outputs are copied" if stopped else "stop the instance"))
    return {
        "elapsed_hours": elapsed,
        "estimated_spend_usd": spend,
        "runtime_deadline": state.get("runtime_deadline"),
        "warning": "; ".join(warnings) or None,
    }


def _check_polling(timeout_seconds: int, poll_interval_seconds: int) -> None:
    if not 1 <= timeout_seconds <= MAX_READINESS_TIMEOUT_SECONDS:
        raise PlanError(f"readiness timeout must be between 1 and {MAX_READINESS_TIMEOUT_SECONDS} seconds")
    if not 1 <= poll_interval_seconds <= MAX_POLL_INTERVAL_SECONDS:
        raise PlanError(f"poll interval must be between 1 and {MAX_POLL_INTERVAL_SECONDS} seconds")


def _wait_until_ready(
    binary: str,
    state_path: Path,
    state: dict[str, Any],
    *,
    timeout_seconds: int,
    poll_interval_seconds: int,
    allow_stopped_transition: bool = False,
    runner: Any,
    sleeper: Any,
    monotonic: Any,
) -> None:
    try:
        instance_id = state.get("instance_id")
        if not isinstance(instance_id, int):
            raise PlanError("instance identity is not available for readiness polling")
        warning = _billing_warning(instance_id)
        deadline = monotonic() + timeout_seconds
        last_status: str | None = None
        while True:
            for attempt in range(SHOW_INSTANCE_ATTEMPTS):
                try:
                    instance = _show_instance(binary, instance_id, runner=runner)
                    break
                except PlanError as error:
                    if attempt == SHOW_INSTANCE_ATTEMPTS - 1:
                        state["status"] = "provisioning"
                        state["last_actual_status"] = last_status
                        _write_state(state_path, state)
                        raise PlanError(
                            f"instance {instance_id} is recorded, but readiness could not be checked; "
                            f"state retained; {warning}"
                        ) from error
                    sleeper(poll_interval_seconds)
            if not _known_state_resource_matches(instance, state):
                state["status"] = "readiness_failed"
                state["last_actual_status"] = None
                _write_state(state_path, state)
                raise PlanError(f"instance identity does not match private lifecycle state; {warning}")
            last_status = _status(instance)
            state["last_actual_status"] = last_status
            if last_status == "running":
                state["status"] = "ready"
                _write_state(state_path, state)
                return
            if last_status in TERMINAL_INSTANCE_STATUSES and not (
                allow_stopped_transition and last_status == "stopped"
            ):
                state["status"] = "readiness_failed"
                _write_state(state_path, state)
                raise PlanError(
                    f"instance {instance_id} reached terminal status {last_status}; "
                    f"state retained for recovery; {warning}"
                )
            if monotonic() >= deadline:
                state["status"] = "readiness_timeout"
                _write_state(state_path, state)
                raise PlanError(
                    f"instance {instance_id} did not become ready before the bounded timeout; "
                    f"state retained; {warning}"
                )
            remaining = max(0.0, deadline - monotonic())
            sleeper(min(poll_interval_seconds, remaining))
    except KeyboardInterrupt:
        state["status"] = "provisioning"
        _write_state(state_path, state)
        print(
            f"interrupted while waiting; state retained; {_billing_warning(state.get('instance_id'))}",
            file=sys.stderr,
        )
        raise


def _state_result(state: dict[str, Any], *, action: str, created: bool) -> dict[str, Any]:
    selected_offer = state.get("selected_offer")
    return {
        "action": action,
        "created": created,
        "instance_id": state.get("instance_id"),
        "label": state["label"],
        "actual_status": state.get("last_actual_status"),
        "selected_offer": selected_offer,
        "provenance": state.get("provenance"),
        "state_schema_version": state["schema_version"],
        "billing_note": (
            "No automatic runtime stop or provider-enforced total-spend cap is set. The configured "
            "runtime and total values are pre-action checks only; the operator must stop the instance "
            "manually. Actual charges can exceed the estimate through runtime overrun, usage-based "
            "transfer, and storage after stop until destroy."
        ),
        "cost_control": {
            "runtime_limit_is_automatically_enforced": False,
            "total_spend_cap_is_provider_enforced": False,
            "manual_operator_stop_required": True,
            "transfer_cost_included": False,
            "post_stop_storage_bounded": False,
        },
    }


def run_create(
    config: dict[str, Any],
    offer_id: int,
    *,
    acknowledge_manual_runtime: bool = False,
    state_file: Path = DEFAULT_STATE,
    allow_custom_state_file: bool = False,
    no_price_ceiling: bool = False,
    planned_hours: float | None = None,
    planned_boxes: int | None = None,
    pilot_usd: float | None = None,
    binary: str = "vastai",
    runner: Any = subprocess.run,
    readiness_timeout_seconds: int = 1200,
    poll_interval_seconds: int = 10,
    sleeper: Any = time.sleep,
    monotonic: Any = time.monotonic,
    clock: Any = None,
) -> dict[str, Any]:
    """Create at most one matching resource, retaining identity across uncertainty."""
    clock_fn = _utc_now if clock is None else clock
    if acknowledge_manual_runtime is not True:
        raise PlanError(
            "create requires explicit --acknowledge-manual-runtime: configured runtime and "
            "total values are pre-create checks; there is no automatic stop or provider-enforced "
            "spend cap, and transfer plus post-stop storage are not included"
        )
    if _positive_id(offer_id) is None:
        raise PlanError("offer ID must be a positive integer")
    _check_polling(readiness_timeout_seconds, poll_interval_seconds)
    hours_dec, boxes_int, pilot_dec = _validate_credit_gate_args(
        planned_hours=planned_hours,
        planned_boxes=planned_boxes,
        pilot_usd=pilot_usd,
        default_planned_hours=config["rental"]["max_runtime_hours"],
    )
    requested_state = state_file.expanduser().resolve(strict=False)
    account_state = DEFAULT_STATE.expanduser().resolve(strict=False)
    if not allow_custom_state_file and requested_state != account_state:
        raise PlanError(
            "create must use the account-wide default state file; custom state paths can lose "
            "unresolved create requests and allow duplicate rentals"
        )
    path = _validated_state_path(state_file)
    with _state_lock(path):
        return _run_create_locked(
            config,
            offer_id,
            state_path=path,
            no_price_ceiling=no_price_ceiling,
            credit_gate=(hours_dec, boxes_int, pilot_dec),
            binary=binary,
            runner=runner,
            readiness_timeout_seconds=readiness_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            sleeper=sleeper,
            monotonic=monotonic,
            clock=clock_fn,
        )


def _inventory_created_id(
    config: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
    *,
    binary: str,
    runner: Any,
) -> int | None:
    inventory = _list_instances(binary, runner=runner)
    labeled = _label_instances(inventory, config["label"])
    matching = [item for item in labeled if _resource_matches(item, state["identity"])]
    candidates = sorted(
        candidate for item in labeled if (candidate := _instance_id(item)) is not None
    )
    state["candidate_instance_ids"] = candidates
    _write_state(state_path, state)
    if len(labeled) == 1 and len(matching) == 1:
        return _instance_id(matching[0])
    return None


def _run_create_locked(
    config: dict[str, Any],
    offer_id: int,
    *,
    state_path: Path,
    no_price_ceiling: bool = False,
    credit_gate: tuple[Decimal, int, Decimal] | None = None,
    binary: str,
    runner: Any,
    readiness_timeout_seconds: int,
    poll_interval_seconds: int,
    sleeper: Any,
    monotonic: Any,
    clock: Any,
) -> dict[str, Any]:
    wait = functools.partial(
        _wait_until_ready, binary, state_path,
        timeout_seconds=readiness_timeout_seconds, poll_interval_seconds=poll_interval_seconds,
        runner=runner, sleeper=sleeper, monotonic=monotonic,
    )
    _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
    state = _load_state(state_path)
    retired_state = None
    if (
        state is not None
        and state["status"] == "destroyed"
        and state["label"] != config["label"]
    ):
        retired_state = state
        state = None
    if state is not None and state["label"] != config["label"]:
        raise PlanError("private lifecycle state belongs to a different configured label")
    if (
        state is not None
        and state["status"] != "destroyed"
        and state.get("identity") != _resource_identity(config)
    ):
        raise PlanError(
            "configured template or resource requirements differ from the persisted lifecycle identity; "
            "use the matching config or a new label after resolving the existing resource"
        )
    inventory = _list_instances(binary, runner=runner)
    if retired_state is not None and _label_instances(inventory, retired_state["label"]):
        raise PlanError(
            "previously destroyed label still has live resources in inventory; "
            "reconcile the old instance before creating under a new label"
        )
    labeled = _label_instances(inventory, config["label"])

    if state is not None and state["instance_id"] is not None:
        state_instance = next(
            (item for item in inventory if _instance_id(item) == state["instance_id"]), None
        )
        if state["status"] == "destroyed":
            if labeled:
                raise PlanError("destroyed state conflicts with a live resource carrying the configured label")
        elif state_instance is not None:
            if not _known_state_resource_matches(state_instance, state):
                raise PlanError("recorded instance ID no longer matches private lifecycle identity")
            if labeled and any(_instance_id(item) != state["instance_id"] for item in labeled):
                raise PlanError("multiple live resources carry the configured label; refusing to create")
            if state["status"] in UNRESOLVED_STATUSES:
                raise PlanError(
                    "a lifecycle outcome is unresolved; run the separate reconcile command before create"
                )
            current_status = _status(state_instance)
            if current_status is None:
                state_instance = _show_instance(binary, state["instance_id"], runner=runner)
                if not _known_state_resource_matches(state_instance, state):
                    raise PlanError("recorded instance ID no longer matches private lifecycle identity")
                current_status = _status(state_instance)
            if current_status == "stopped":
                state["status"] = "stopped"
                state["last_actual_status"] = "stopped"
                _bank_running_hours(state, clock())
                _write_state(state_path, state)
                return _state_result(state, action="already_stopped", created=False)
            wait(state)
            return _state_result(state, action="reconciled", created=False)
        elif state["status"] != "destroyed":
            state["status"] = "missing"
            _write_state(state_path, state)
            raise PlanError(
                "recorded instance ID is absent from inventory; state retained and create is blocked"
            )

    if state is not None and state["instance_id"] is None and state["status"] in {
        "creating", "create_uncertain",
    }:
        if len(labeled) == 1 and _resource_matches(labeled[0], _resource_identity(config)):
            state["instance_id"] = _instance_id(labeled[0])
            state["status"] = "provisioning"
            state["candidate_instance_ids"] = [state["instance_id"]]
            _write_state(state_path, state)
            wait(state)
            return _state_result(state, action="reconciled_after_uncertain_create", created=False)
        candidate_ids = sorted(
            instance_id for item in labeled if (instance_id := _instance_id(item)) is not None
        )
        state["candidate_instance_ids"] = candidate_ids
        _write_state(state_path, state)
        if labeled:
            raise PlanError(
                "unresolved create has labeled inventory candidates "
                f"{candidate_ids}; state retained and no new create was issued"
            )
        raise PlanError(
            "unresolved create remains blocked after a successful empty-label inventory check; "
            "pending state is retained. Review the account inventory, then use the separate "
            "reconcile command with --confirm-no-instance-and-no-pending-create-after-review "
            "and the exact configured label"
        )

    elif labeled:
        if len(labeled) != 1 or not _resource_matches(labeled[0], _resource_identity(config)):
            candidate_ids = sorted(
                instance_id for item in labeled if (instance_id := _instance_id(item)) is not None
            )
            raise PlanError(
                "resource label collision or ambiguous inventory identity; "
                f"candidate instance IDs: {candidate_ids}; no create was issued"
            )
        state = _state_for_create(
            config, None, status="inventory_reconciled", instance=labeled[0]
        )
        _write_state(state_path, state)
        wait(state)
        return _state_result(state, action="reconciled", created=False)

    if state is not None and state.get("instance_id") is None and state.get("status") != "resolved_absent":
        raise PlanError("private lifecycle state is unresolved; create is blocked until a separate reconcile command resolves it")
    _verify_operator_ssh_key(config, binary=binary, runner=runner)
    offer = _offer_for_create(config, offer_id, binary=binary, runner=runner)
    credit_result: dict[str, Any] | None = None
    if credit_gate is not None:
        hours_dec, boxes_int, pilot_dec = credit_gate
        credit_result = _check_credit_gate(
            offer,
            planned_hours=hours_dec,
            planned_boxes=boxes_int,
            pilot_usd=pilot_dec,
            state_path=state_path,
            now=clock(),
            binary=binary,
            runner=runner,
        )
    if state is None or state.get("status") == "destroyed":
        state = _state_for_create(config, offer, no_price_ceiling=no_price_ceiling)
    elif state.get("status") == "resolved_absent":
        prior_resolution = state.get("reconciliation")
        prior_attempt = state.get("prior_unresolved_attempt")
        state = _state_for_create(config, offer, no_price_ceiling=no_price_ceiling)
        if prior_resolution is not None:
            state["prior_resolution"] = prior_resolution
        if prior_attempt is not None:
            state["prior_unresolved_attempt"] = prior_attempt
    _write_state(state_path, state)
    create_command = [
        "create", "instance", str(offer_id),
        "--template_hash", config["template"]["hash"],
        "--disk", str(config["template"]["disk_gb"]),
        "--label", config["label"],
        "--cancel-unavail",
        "--raw",
    ]
    try:
        create_output = _run_cli(binary, create_command, runner=runner)
    except PlanError as error:
        state["status"] = "create_uncertain"
        _write_state(state_path, state)
        try:
            recovered_id = _inventory_created_id(
                config, state, state_path, binary=binary, runner=runner
            )
        except PlanError as inventory_error:
            raise PlanError(
                "create result is uncertain and account inventory could not be checked; "
                "pending state was retained and no retry was issued"
            ) from inventory_error
        if recovered_id is not None:
            state["instance_id"] = recovered_id
            state["status"] = "provisioning"
            _stamp_runtime(state, config, clock(), created=True)
            _write_state(state_path, state)
            wait(state)
            return _state_result(state, action="reconciled_after_uncertain_create", created=False)
        if state["candidate_instance_ids"]:
            raise PlanError(
                "create result is uncertain; inventory candidates "
                f"{state['candidate_instance_ids']} do not establish one exact matching resource; state retained"
            ) from error
        raise PlanError(
            "create result is uncertain; the successful inventory check found no matching label, "
            "pending state was retained and no retry was issued"
        ) from error

    created_id = _parse_created_id(create_output)
    if created_id is None:
        state["status"] = "create_uncertain"
        _write_state(state_path, state)
        try:
            created_id = _inventory_created_id(
                config, state, state_path, binary=binary, runner=runner
            )
        except PlanError as error:
            raise PlanError(
                "create response did not establish an instance ID and inventory could not be checked; "
                "pending state was retained"
            ) from error
        if created_id is None:
            raise PlanError(
                "create response did not establish an instance ID; "
                f"inventory candidate IDs: {state['candidate_instance_ids']}; pending state retained"
            )

    state["instance_id"] = created_id
    state["status"] = "provisioning"
    state["candidate_instance_ids"] = [created_id]
    _stamp_runtime(state, config, clock(), created=True)
    try:
        _write_state(state_path, state)
    except PlanError as error:
        raise PlanError(
            f"instance {created_id} (label {config['label']}) was created but its state could not "
            f"be written; record this ID; {_billing_warning(created_id)}"
        ) from error
    wait(state)
    result = _state_result(state, action="created", created=True)
    if credit_result is not None:
        result["credit_gate"] = credit_result
    return result


def _resolve_state_instance(
    config: dict[str, Any], state_path: Path, *, binary: str, runner: Any,
    require_resource_match: bool = True,
    require_config_identity_match: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    state = _load_state(state_path)
    if state is None or state.get("instance_id") is None:
        raise PlanError("no reconciled private instance identity is available")
    if state.get("label") != config["label"]:
        raise PlanError("private lifecycle state belongs to a different configured label")
    if state.get("status") == "destroyed":
        raise PlanError("private lifecycle state records that the instance was destroyed")
    if require_config_identity_match and state.get("identity") != _resource_identity(config):
        raise PlanError(
            "configured template or resource requirements differ from the persisted lifecycle identity; "
            "use the matching config or a new label after resolving the existing resource"
        )
    instance_id = state["instance_id"]
    instance = _show_instance(binary, instance_id, runner=runner)
    if not _known_state_identity_matches(instance, state):
        raise PlanError("requested instance does not match the exact private lifecycle identity")
    if require_resource_match and not _known_state_resource_matches(instance, state):
        raise PlanError("recorded instance does not meet the configured resource requirements")
    return state, instance


def _manual_runtime_note() -> str:
    return (
        "There is no automatic stop or provider-enforced spend cap. Runtime and total values are "
        "pre-action estimates; start refuses when the estimated spend so far (counted from create, so it errs high) "
        "plus its own worst case would pass the total cap. Runtime overrun, transfer, "
        "and post-stop storage can increase actual charges."
    )


def run_status(
    config: dict[str, Any],
    *,
    state_file: Path = DEFAULT_STATE,
    binary: str = "vastai",
    runner: Any = subprocess.run,
    clock: Any = _utc_now,
) -> dict[str, Any]:
    """Report live status and rate for only the recorded instance (read-only; never blocked by another box's lock)."""
    path = _validated_state_path(state_file)
    _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
    state, instance = _resolve_state_instance(
        config, path, binary=binary, runner=runner, require_resource_match=False
    )
    return {
        "action": "status",
        "instance_id": state["instance_id"],
        "label": state["label"],
        "actual_status": _status(instance),
        "listed_hourly_usd": _num(instance, "dph_total"),
        "requirements_match": _known_state_resource_matches(instance, state),
        "cost_visibility": _cost_visibility(state, clock()),
        "billing_note": _manual_runtime_note(),
    }


def run_start(
    config: dict[str, Any],
    *,
    acknowledge_manual_runtime: bool = False,
    confirm_remaining_budget_reviewed: bool = False,
    state_file: Path = DEFAULT_STATE,
    binary: str = "vastai",
    runner: Any = subprocess.run,
    readiness_timeout_seconds: int = 1200,
    poll_interval_seconds: int = 10,
    sleeper: Any = time.sleep,
    monotonic: Any = time.monotonic,
    clock: Any = _utc_now,
) -> dict[str, Any]:
    """Start the recorded stopped instance after live cost checks."""
    if acknowledge_manual_runtime is not True:
        raise PlanError(
            "start requires explicit --acknowledge-manual-runtime: there is no automatic stop or "
            "provider-enforced spend cap, the cumulative check uses an estimate rather than the provider's bill, "
            "and transfer plus post-stop storage are not included"
        )
    if confirm_remaining_budget_reviewed is not True:
        raise PlanError(
            "start requires --confirm-remaining-budget-reviewed: the total cap is checked "
            "against an estimate, not your Vast bill; review remaining spend before each restart"
        )
    _check_polling(readiness_timeout_seconds, poll_interval_seconds)
    path = _validated_state_path(state_file)
    with _state_lock(path):
        _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
        state, instance = _resolve_state_instance(
            config, path, binary=binary, runner=runner,
            require_config_identity_match=True,
        )
        instance_id = state["instance_id"]
        actual_status = _status(instance)

        if state["status"] in UNRESOLVED_STATUSES:
            raise PlanError("a lifecycle outcome is unresolved; run the separate reconcile command before start")

        if actual_status == "running":
            state["status"] = "ready"
            state["last_actual_status"] = actual_status
            _write_state(path, state)
            return {
                "action": "already_running",
                "instance_id": instance_id,
                "actual_status": actual_status,
                "cost_visibility": _cost_visibility(state, clock()),
                "billing_note": _manual_runtime_note(),
            }

        if actual_status != "stopped":
            raise PlanError(f"start requires actual status stopped; current status is {actual_status}")

        hourly = _num(instance, "dph_total")
        if hourly is None or hourly <= 0:
            raise PlanError("current hourly price is missing or invalid; start was not attempted")
        try:
            hourly_decimal = Decimal(str(instance["dph_total"]))
            raw_max_hourly = config["rental"]["max_hourly_usd"]
            raw_max_total = config["rental"]["max_total_usd"]
            max_hourly = Decimal(str(raw_max_hourly)) if raw_max_hourly is not None else None
            max_total = Decimal(str(raw_max_total)) if raw_max_total is not None else None
            max_runtime = Decimal(str(config["rental"]["max_runtime_hours"]))
            active_total = hourly_decimal * max_runtime
        except (ArithmeticError, KeyError, ValueError) as error:
            raise PlanError("current price cannot be checked against configured spend limits") from error
        limit_values = [hourly_decimal, max_runtime, active_total]
        if max_hourly is not None:
            limit_values.append(max_hourly)
        if max_total is not None:
            limit_values.append(max_total)
        if not all(value.is_finite() for value in limit_values):
            raise PlanError("current price or configured spend limit is not finite")
        if max_hourly is not None and hourly_decimal > max_hourly:
            raise PlanError("current instance hourly price exceeds the configured hourly cap; start was not attempted")
        if max_total is not None and active_total > max_total:
            raise PlanError("current instance active-runtime estimate exceeds the configured total cap; start was not attempted")
        # The estimate counts every hour since create (stopped time too), so it errs high.
        if max_total is not None:
            prior_spend = _cost_visibility(state, clock())["estimated_spend_usd"]
            if prior_spend is None:
                raise PlanError(
                    "prior spend is unknown (the recorded state has no usable create time or rate), so the "
                    "cumulative cap cannot be checked; start was not attempted"
                )
            if Decimal(str(prior_spend)) + active_total > max_total:
                raise PlanError(
                    f"cumulative spend estimate ${prior_spend:.2f} plus this start's worst case "
                    f"${active_total:.2f} exceeds the configured total cap ${max_total}; start was not attempted. "
                    "Outputs on the stopped disk stay out of reach until it starts: raise max_total_usd "
                    "once your Vast bill shows the real spend, or destroy the instance and lose the outputs"
                )

        _stamp_runtime(state, config, clock(), created=False)
        state["status"] = "start_requested"
        state["last_actual_status"] = actual_status
        _write_state(path, state)
        try:
            _run_cli(binary, ["start", "instance", str(instance_id), "--raw"], runner=runner)
        except PlanError as error:
            try:
                after = _show_instance(binary, instance_id, runner=runner)
            except PlanError as status_error:
                state["status"] = "start_uncertain"
                _write_state(path, state)
                raise PlanError("start result is uncertain; private instance identity is retained") from status_error
            if not _known_state_resource_matches(after, state):
                state["status"] = "start_uncertain"
                _write_state(path, state)
                raise PlanError("start result is uncertain; instance identity changed and state is retained") from error
            after_status = _status(after)
            state["last_actual_status"] = after_status
            if after_status == "running":
                state["status"] = "ready"
                _write_state(path, state)
                return {
                    "action": "start_reconciled_after_cli_error",
                    "instance_id": instance_id,
                    "actual_status": after_status,
                    "cost_visibility": _cost_visibility(state, clock()),
                    "billing_note": _manual_runtime_note(),
                }
            state["status"] = "start_uncertain"
            _write_state(path, state)
            raise PlanError(
                f"start result is uncertain; instance status is {after_status}; run reconcile before retrying"
            ) from error

        state["status"] = "provisioning"
        _write_state(path, state)
        _wait_until_ready(
            binary, path, state,
            timeout_seconds=readiness_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            allow_stopped_transition=True,
            runner=runner, sleeper=sleeper, monotonic=monotonic,
        )
        return {
            "action": "start",
            "instance_id": instance_id,
            "actual_status": state["last_actual_status"],
            "cost_visibility": _cost_visibility(state, clock()),
            "billing_note": _manual_runtime_note(),
        }


def run_stop(
    config: dict[str, Any],
    *,
    state_file: Path = DEFAULT_STATE,
    binary: str = "vastai",
    runner: Any = subprocess.run,
    clock: Any = _utc_now,
) -> dict[str, Any]:
    """Stop only the privately recorded resource and explain continuing storage charges."""
    path = _validated_state_path(state_file)
    with _state_lock(path):
        _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
        state, instance = _resolve_state_instance(
            config, path, binary=binary, runner=runner, require_resource_match=False
        )
        instance_id = state["instance_id"]
        if state["status"] in UNRESOLVED_STATUSES:
            raise PlanError("a lifecycle outcome is unresolved; run the separate reconcile command before stop")
        before_status = _status(instance)
        if before_status in {"destroyed", "unavail"}:
            raise PlanError(f"cannot stop an instance in terminal status {before_status}")
        if before_status == "stopped":
            state["status"] = "stopped"
            state["last_actual_status"] = before_status
            _bank_running_hours(state, clock())
            _write_state(path, state)
            return {
                "action": "stop",
                "instance_id": instance_id,
                "actual_status": before_status,
                "already_stopped": True,
                "billing_note": "The instance is stopped; storage charges continue until it is destroyed.",
            }
        state["status"] = "stop_requested"
        _write_state(path, state)
        try:
            _run_cli(binary, ["stop", "instance", str(instance_id), "--raw"], runner=runner)
        except PlanError as error:
            try:
                after = _show_instance(binary, instance_id, runner=runner)
            except PlanError:
                state["status"] = "stop_uncertain"
                _write_state(path, state)
                raise PlanError(
                    "stop result is uncertain; exact instance identity remains in private state"
                ) from error
            if not _known_state_identity_matches(after, state):
                state["status"] = "stop_uncertain"
                _write_state(path, state)
                raise PlanError(
                    "stop result is uncertain; instance identity changed and state is retained"
                ) from error
            after_status = _status(after)
            state["last_actual_status"] = after_status
            state["status"] = "stopped" if after_status == "stopped" else "stop_uncertain"
            _bank_running_hours(state, clock())
            _write_state(path, state)
            if after_status != "stopped":
                raise PlanError(
                    f"stop result is uncertain; instance status is {after_status}; state retained"
                ) from error
        else:
            try:
                after = _show_instance(binary, instance_id, runner=runner)
                if not _known_state_identity_matches(after, state):
                    raise PlanError("instance identity changed while checking stop result")
                after_status = _status(after)
            except PlanError:
                after_status = None
                state["status"] = "stop_uncertain"
            else:
                state["status"] = "stopped" if after_status == "stopped" else "stop_requested"
            state["last_actual_status"] = after_status
            _bank_running_hours(state, clock())
            _write_state(path, state)
        if state.get("status") != "stopped":
            raise PlanError(
                "stop was requested but a stopped status could not be confirmed; "
                "private lifecycle state is retained for reconciliation"
            )
        return {
            "action": "stop",
            "instance_id": instance_id,
            "actual_status": state.get("last_actual_status") or "stop_requested",
            "already_stopped": False,
            "billing_note": (
                "Vast stop preserves the instance disk and storage charges continue until destroy; "
                "usage-based transfer charges may also apply."
            ),
        }


def run_destroy(
    config: dict[str, Any],
    instance_id: int,
    *,
    acknowledge_data_loss: bool,
    force_unverified: bool = False,
    output_dir: Path | None = None,
    run_name: str | None = None,
    box: str | None = None,
    state_file: Path = DEFAULT_STATE,
    binary: str = "vastai",
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Destroy only the exact recorded resource after explicit data-loss acknowledgement."""
    if _positive_id(instance_id) is None:
        raise PlanError("instance ID must be a positive integer")
    if acknowledge_data_loss is not True:
        raise PlanError("destroy requires explicit --ack-data-loss acknowledgement")
    if run_name is not None and not SAFE_RUN_NAME.fullmatch(run_name):
        raise PlanError("--run must contain 1-128 safe letters, digits, dots, underscores, or hyphens")
    path = _validated_state_path(state_file)
    with _state_lock(path):
        _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
        state, instance = _resolve_state_instance(
            config, path, binary=binary, runner=runner, require_resource_match=False
        )
        if state["status"] in {"destroy_requested", "destroy_uncertain"}:
            raise PlanError(
                "destroy outcome is unresolved; run the separate reconcile command before retrying"
            )
        if state["instance_id"] != instance_id or _instance_id(instance) != instance_id:
            raise PlanError("destroy target must exactly match the recorded instance ID")
        if not force_unverified:
            if output_dir is not None:
                target_dir = output_dir
            elif run_name is not None:
                target_dir = _default_box_output_dir(box) / run_name
            else:
                raise PlanError(
                    "destroy refused: pass --output-dir PATH or --run NAME pointing to a VERIFIED output "
                    "directory (or pass --force-unverified in addition to --ack-data-loss)"
                )
            _verify_output_marker(
                target_dir,
                expected_instance_id=instance_id,
                expected_run=run_name,
            )
        state["status"] = "destroy_requested"
        _write_state(path, state)
        try:
            _run_cli(
                binary,
                ["destroy", "instance", str(instance_id), "-y", "--raw"],
                runner=runner,
            )
        except PlanError as error:
            try:
                inventory = _list_instances(binary, runner=runner)
            except PlanError as inventory_error:
                state["status"] = "destroy_uncertain"
                _write_state(path, state)
                raise PlanError(
                    "destroy result is uncertain; exact resource identity remains in private state"
                ) from inventory_error
            remaining = [item for item in inventory if _instance_id(item) == instance_id]
            state["reconciliation"] = {
                "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "recorded_instance_present": bool(remaining),
                "operator_confirmed_absent_after_authoritative_review": False,
            }
            if remaining:
                state["status"] = "destroy_uncertain"
                _write_state(path, state)
                raise PlanError(
                    "destroy result is uncertain; exact instance remains in inventory and state is retained"
                ) from error
            state["status"] = "destroy_uncertain"
            _write_state(path, state)
            raise PlanError(
                "destroy result is uncertain; latest inventory does not list the exact ID, "
                "but state remains blocked until a separate reviewed reconcile"
            ) from error
        else:
            try:
                inventory = _list_instances(binary, runner=runner)
            except PlanError as error:
                state["status"] = "destroy_uncertain"
                _write_state(path, state)
                raise PlanError(
                    "destroy command completed but inventory could not confirm removal; state retained"
                ) from error
            remaining = [item for item in inventory if _instance_id(item) == instance_id]
            if remaining:
                state["status"] = "destroy_requested"
                _write_state(path, state)
                raise PlanError(
                    "destroy command completed but the exact instance remains in inventory; state retained"
                )
        state["status"] = "destroyed"
        state["last_actual_status"] = "destroyed"
        _write_state(path, state)
        return {
            "action": "destroy",
            "instance_id": instance_id,
            "destroyed": True,
            "data_loss_acknowledged": True,
            "billing_note": "Destroy permanently removes the instance and its local data.",
        }


def run_reconcile(
    config: dict[str, Any],
    *,
    confirm_no_instance_and_no_pending_create_after_review: str | None = None,
    confirm_instance_absent_after_review: int | None = None,
    state_file: Path = DEFAULT_STATE,
    binary: str = "vastai",
    runner: Any = subprocess.run,
    clock: Any = _utc_now,
) -> dict[str, Any]:
    """Review unresolved lifecycle identity without issuing create or destroy."""
    path = _validated_state_path(state_file)
    with _state_lock(path):
        _verify_cli_version(binary, config["vast_cli_version"], runner=runner)
        state = _load_state(path)
        if state is None:
            raise PlanError("no private lifecycle state exists to reconcile")
        if state.get("label") != config["label"]:
            raise PlanError("private lifecycle state belongs to a different configured label")
        inventory = _list_instances(binary, runner=runner)
        labeled = _label_instances(inventory, config["label"])
        checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if state.get("instance_id") is not None:
            instance_id = state["instance_id"]
            current = next(
                (item for item in inventory if _instance_id(item) == instance_id), None
            )
            if current is not None:
                if not _known_state_identity_matches(current, state):
                    state["candidate_instance_ids"] = [instance_id]
                    _write_state(path, state)
                    raise PlanError("inventory contains the recorded ID but its label or identity differs")
                current_status = _status(current)
                requirements_match = _known_state_resource_matches(current, state)
                state["last_actual_status"] = current_status
                state["candidate_instance_ids"] = [instance_id]
                if current_status == "destroyed":
                    state["status"] = "destroyed"
                elif not requirements_match:
                    state["status"] = "readiness_failed"
                elif current_status == "running":
                    state["status"] = "ready"
                elif current_status == "stopped":
                    state["status"] = "stopped"
                else:
                    state["status"] = "provisioning"
                _settle_running_clock(state, clock())
                state["reconciliation"] = {
                    "checked_at": checked_at,
                    "inventory_instance_count": len(inventory),
                    "label_match_count": len(labeled),
                    "recorded_instance_present": True,
                }
                _write_state(path, state)
                return {
                    "action": "reconcile",
                    "resolution": (
                        "recorded_instance_destroyed"
                        if current_status == "destroyed" else "recorded_instance_present"
                    ),
                    "instance_id": instance_id,
                    "actual_status": current_status,
                    "requirements_match": requirements_match,
                    "label_match_count": len(labeled),
                }

            state["status"] = "missing"
            state["candidate_instance_ids"] = sorted(
                candidate for item in labeled if (candidate := _instance_id(item)) is not None
            )
            state["reconciliation"] = {
                "checked_at": checked_at,
                "inventory_instance_count": len(inventory),
                "label_match_count": len(labeled),
                "recorded_instance_present": False,
                "operator_confirmed_absent_after_authoritative_review": False,
            }
            _write_state(path, state)
            if confirm_instance_absent_after_review != instance_id:
                raise PlanError(
                    f"recorded instance {instance_id} is absent from the latest inventory; "
                    "identity is retained. After authoritative review, run reconcile with "
                    f"--confirm-instance-absent-after-review {instance_id}"
                )
            previous_instance_id = instance_id
            state["prior_unresolved_attempt"] = {
                "status": "missing",
                "instance_id": previous_instance_id,
                "candidate_instance_ids": state["candidate_instance_ids"],
            }
            state["instance_id"] = None
            state["status"] = "resolved_absent"
            state["resolved_previous_instance_id"] = previous_instance_id
            state["reconciliation"]["operator_confirmed_absent_after_authoritative_review"] = True
            state["reconciliation"]["confirmed_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            _write_state(path, state)
            return {
                "action": "reconcile",
                "resolution": "operator_confirmed_recorded_instance_absent",
                "resolved_instance_id": previous_instance_id,
                "label_match_count": len(labeled),
                "create_unblocked_for_a_later_explicit_command": True,
            }

        if state["status"] not in {"creating", "create_uncertain", "resolved_absent"}:
            raise PlanError("private state has no unresolved or resolvable instance identity")
        if labeled:
            matching = [
                item for item in labeled
                if _resource_matches(item, state.get("identity", _resource_identity(config)))
            ]
            candidate_ids = sorted(
                candidate for item in labeled if (candidate := _instance_id(item)) is not None
            )
            state["candidate_instance_ids"] = candidate_ids
            state["reconciliation"] = {
                "checked_at": checked_at,
                "inventory_instance_count": len(inventory),
                "label_match_count": len(labeled),
                "candidate_instance_ids": candidate_ids,
            }
            if len(labeled) != 1 or len(matching) != 1:
                _write_state(path, state)
                raise PlanError(
                    "inventory has labeled candidates but does not establish one exact matching resource; "
                    f"candidate IDs: {candidate_ids}; state remains unresolved"
                )
            instance = matching[0]
            instance_id = _instance_id(instance)
            if instance_id is None:
                _write_state(path, state)
                raise PlanError("matching inventory result has no valid instance identity")
            state["instance_id"] = instance_id
            state["last_actual_status"] = _status(instance)
            state["status"] = (
                "ready" if state["last_actual_status"] == "running" else
                "stopped" if state["last_actual_status"] == "stopped" else "provisioning"
            )
            state["reconciliation"]["recorded_instance_present"] = True
            _settle_running_clock(state, clock())
            _write_state(path, state)
            return {
                "action": "reconcile",
                "resolution": "matching_resource_adopted",
                "instance_id": instance_id,
                "actual_status": state["last_actual_status"],
                "candidate_instance_ids": candidate_ids,
            }

        state["candidate_instance_ids"] = []
        state["reconciliation"] = {
            "checked_at": checked_at,
            "inventory_instance_count": len(inventory),
            "label_match_count": 0,
            "recorded_instance_present": False,
            "operator_confirmed_absent_after_authoritative_review": False,
        }
        if state["status"] == "resolved_absent":
            _write_state(path, state)
            return {
                "action": "reconcile",
                "resolution": "previously_resolved_absence_still_empty",
                "label_match_count": 0,
            }
        if confirm_no_instance_and_no_pending_create_after_review != config["label"]:
            _write_state(path, state)
            raise PlanError(
                "inventory shows zero resources with the configured label; pending create state is "
                "retained. Review the account UI for both live instances and pending requests, then "
                "run reconcile with "
                f"--confirm-no-instance-and-no-pending-create-after-review {config['label']}"
            )
        state["prior_unresolved_attempt"] = {
            "status": state["status"],
            "selected_offer": state.get("selected_offer"),
            "candidate_instance_ids": [],
        }
        state["status"] = "resolved_absent"
        state["reconciliation"]["operator_confirmed_absent_after_authoritative_review"] = True
        state["reconciliation"]["confirmed_at"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        _write_state(path, state)
        return {
            "action": "reconcile",
            "resolution": "operator_confirmed_no_matching_instance",
            "label_match_count": 0,
            "create_unblocked_for_a_later_explicit_command": True,
        }


def _positive_id_argument(value: str) -> int:
    parsed = _positive_id(value)
    if parsed is None:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    def parent(*flags: tuple[tuple[str, ...], dict[str, Any]]) -> argparse.ArgumentParser:
        holder = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        for names, options in flags:
            holder.add_argument(*names, **options)
        return holder

    common = parent(
        (("--config",), {"type": Path, "default": DEFAULT_CONFIG}),
        (("--vastai-bin",), {"default": os.environ.get("VASTAI_BIN", "vastai")}),
        (("--state-file",), {"type": Path, "default": None, "help": "per-box private lifecycle state file"}),
        (("--box",), {"default": None, "help": "box label mapped to <default state dir>/<label>.json"}),
        (("--max-hourly-usd",), {
            "default": None,
            "help": "per-run hourly USD cap (or 'none' with --no-price-ceiling); overrides env and default",
        }),
        (("--max-total-usd",), {
            "default": None,
            "help": "per-run total USD cap (or 'none' with --no-price-ceiling); overrides env and default",
        }),
        (("--no-price-ceiling",), {
            "action": "store_true",
            "help": "explicitly allow 'none' (no price ceiling) for --max-hourly-usd or --max-total-usd",
        }),
    )
    polling = parent(
        (("--readiness-timeout-seconds",), {
            "type": int, "default": 1200, "help": f"readiness polling bound (1-{MAX_READINESS_TIMEOUT_SECONDS})"}),
        (("--poll-interval-seconds",), {
            "type": int, "default": 10, "help": f"readiness polling interval (1-{MAX_POLL_INTERVAL_SECONDS})"}),
    )
    acknowledged = parent((("--acknowledge-manual-runtime",), {
        "action": "store_true",
        "help": (
            "required: accept that runtime/total limits are pre-action checks; there is no automatic "
            "stop or provider-enforced spend cap, and transfer plus post-stop storage are not included; "
            "start checks estimated spend so far plus its own worst case against the total cap"
        ),
    }))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "plan", "status", "stop"):
        commands.add_parser(name, parents=[common], allow_abbrev=False)
    create = commands.add_parser(
        "create",
        parents=[common, polling, acknowledged],
        allow_abbrev=False,
        help=(
            f"rent an offer after checking the always-on credit gate "
            f"(projected spend <= {int(CREDIT_GATE_USABLE_FRACTION * 100)}%% of Vast account credit)"
        ),
    )
    create.add_argument("--offer-id", type=_positive_id_argument, required=True)
    create.add_argument(
        "--planned-hours",
        type=float,
        default=None,
        help="planned hours for the always-on credit gate (defaults to rental.max_runtime_hours)",
    )
    create.add_argument("--planned-boxes", type=int, default=None, help="number of boxes for the always-on credit gate (default 1)")
    create.add_argument("--pilot-usd", type=float, default=None, help="pilot spend USD for the always-on credit gate (default 0)")
    start = commands.add_parser("start", parents=[common, polling, acknowledged], allow_abbrev=False)
    start.add_argument(
        "--confirm-remaining-budget-reviewed",
        action="store_true",
        help=(
            "required: confirm that remaining spend was reviewed; the cap check "
            "uses estimated spend since create, not your Vast bill"
        ),
    )
    destroy = commands.add_parser("destroy", parents=[common], allow_abbrev=False)
    destroy.add_argument("--instance-id", type=_positive_id_argument, required=True)
    destroy.add_argument("--ack-data-loss", action="store_true")
    destroy.add_argument(
        "--force-unverified",
        action="store_true",
        help="allow destroy without a local VERIFIED output manifest (still requires --ack-data-loss)",
    )
    destroy.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="local output directory to check for VERIFIED before destroy",
    )
    destroy.add_argument(
        "--run",
        default=None,
        help="run name whose local output dir must contain a VERIFIED manifest for this instance",
    )
    reconcile = commands.add_parser("reconcile", parents=[common], allow_abbrev=False)
    reconcile.add_argument(
        "--confirm-no-instance-and-no-pending-create-after-review",
        help=(
            "confirm the Vast account UI shows no live instance or pending "
            "create request with the configured label"
        ),
    )
    reconcile.add_argument(
        "--confirm-instance-absent-after-review",
        type=_positive_id_argument,
        help="confirm account review found no resource with this exact recorded ID",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    binary = args.vastai_bin
    try:
        state_file, is_custom_state = resolve_state_file(state_file=args.state_file, box=args.box)
        price_caps = resolve_price_caps(
            max_hourly_usd=args.max_hourly_usd,
            max_total_usd=args.max_total_usd,
            no_price_ceiling=args.no_price_ceiling,
        )
        uncapped = price_caps.no_price_ceiling and (
            price_caps.max_hourly_usd is None or price_caps.max_total_usd is None
        )
        config = load_config(args.config, price_caps=price_caps)
        config["label"] = _resolve_effective_label(
            config["label"], box=args.box, state_file=args.state_file
        )
        if uncapped:
            hourly_text = "none" if config["rental"]["max_hourly_usd"] is None else f"${config['rental']['max_hourly_usd']}"
            total_text = "none" if config["rental"]["max_total_usd"] is None else f"${config['rental']['max_total_usd']}"
            print(  # noqa: T201  # operator CLI warning to stderr
                f"WARNING: --no-price-ceiling active (max_hourly_usd={hourly_text}, max_total_usd={total_text})",
                file=sys.stderr,
            )
        if args.command == "validate":
            print(f"Configuration is complete and valid: {args.config}")
            return 0
        if args.command == "plan":
            plan = run_plan(config, binary=binary)
        elif args.command == "create":
            plan = run_create(
                config,
                args.offer_id,
                acknowledge_manual_runtime=args.acknowledge_manual_runtime,
                state_file=state_file,
                allow_custom_state_file=is_custom_state,
                no_price_ceiling=uncapped,
                planned_hours=args.planned_hours,
                planned_boxes=args.planned_boxes,
                pilot_usd=args.pilot_usd,
                binary=binary,
                readiness_timeout_seconds=args.readiness_timeout_seconds,
                poll_interval_seconds=args.poll_interval_seconds,
            )
        elif args.command == "status":
            plan = run_status(config, state_file=state_file, binary=binary)
        elif args.command == "start":
            plan = run_start(
                config,
                acknowledge_manual_runtime=args.acknowledge_manual_runtime,
                confirm_remaining_budget_reviewed=args.confirm_remaining_budget_reviewed,
                state_file=state_file,
                binary=binary,
                readiness_timeout_seconds=args.readiness_timeout_seconds,
                poll_interval_seconds=args.poll_interval_seconds,
            )
        elif args.command == "stop":
            plan = run_stop(config, state_file=state_file, binary=binary)
        elif args.command == "destroy":
            plan = run_destroy(
                config,
                args.instance_id,
                acknowledge_data_loss=args.ack_data_loss,
                force_unverified=args.force_unverified,
                output_dir=args.output_dir,
                run_name=args.run,
                box=args.box,
                state_file=state_file,
                binary=binary,
            )
        else:
            plan = run_reconcile(
                config,
                confirm_no_instance_and_no_pending_create_after_review=(
                    args.confirm_no_instance_and_no_pending_create_after_review
                ),
                confirm_instance_absent_after_review=args.confirm_instance_absent_after_review,
                state_file=state_file,
                binary=binary,
            )
    except PlanError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
