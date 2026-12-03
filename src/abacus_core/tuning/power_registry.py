"""v1.1 / v2.1 candidate lists for the DU-015 power screen (Part B).

The v1 tables in ``registry.py`` and ``registry_digest()`` stay the original
screen. This module builds the two power-screen lists from those tables plus
the verified v1 freeze's heads. It does not fit, does not write a freeze, and
does not edit the v1 digest.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Final

from ..experiment_contracts import ContractViolation
from .protocol import HORIZONS, Cell, all_cells
from .registry import (
    BASELINE_NEURAL_ID,
    DF_FLOORS,
    FORECAST_ALL_PROFILES,
    HAC_BANDWIDTH_RULE,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    NEURAL_PROFILES,
    HeadProfile,
)
from .v2_registry import (
    V2Registry,
    build_v2_registry,
    decode_pass2_id,
    pass2_id,
    v2_registry_digest,
)

__all__ = (
    "POWER_SCREEN",
    "ORIGINAL_SCREEN",
    "SCREEN_POLICY",
    "V11_REGISTRY_SCHEMA",
    "V11Cell",
    "V11Registry",
    "neural_stage_profile_ids",
    "neural_stage_ids",
    "cross_new_ids",
    "build_v11_registry",
    "v11_registry_digest",
    "v21_cell_settings",
    "build_v21_registry",
    "v21_registry_digest",
    "pass2_id_at_floor",
    "floor_cross_ids",
    "v11_baseline_id",
)

POWER_SCREEN: Final = "power"
ORIGINAL_SCREEN: Final = "original"
V11_REGISTRY_SCHEMA: Final = "abacus-tuning-registry-v1.1"
_POWER_FLOOR_CROSS: Final[tuple[int, ...]] = (15, 20)

SCREEN_POLICY: Final[dict[str, object]] = {
    "granger_lag_count": 3,
    "bh_q": [0.05, 0.10],
    "storage": "strictest_threshold_once",
    "primary_reference_short_horizon": "wild_bootstrap_hc3",
    "primary_reference_long_horizon": "dependent_wild_bootstrap_hac",
    "multiplier_bandwidth": "h",
    "draws": [1999, 19999],
    "hac_bandwidth_rule": HAC_BANDWIDTH_RULE,
    "test_window": "240 months before test_start",
    "validation_window": "fold rows",
    "superseded_policy_fields": [
        "granger_lag_count",
        "bh_q",
        "primary_reference_long_horizon",
        "fixed_b_draws",
    ],
}


def neural_stage_profile_ids(supervision: str) -> tuple[str, ...]:
    """A.11.1 neural ids one arm evaluates at the frozen head and floor 30.

    Twelve ``N`` rows in both arms; forecast-all adds the six ``F`` rows.
    """
    ids = [row.candidate_id for row in NEURAL_PROFILES]
    if supervision == "forecast_all":
        ids.extend(row.candidate_id for row in FORECAST_ALL_PROFILES)
    elif supervision != "cpi_only":
        raise ContractViolation(f"unknown supervision {supervision!r}")
    return tuple(ids)


def neural_stage_ids(head: HeadProfile, supervision: str) -> tuple[str, ...]:
    """Composite ``C-<head>-<profile>-G30`` ids. There are no ``I-`` ids on v1.1."""
    if not isinstance(head, HeadProfile):
        raise ContractViolation("v1.1 cell head must be a registry HeadProfile")
    return tuple(
        f"C-{head.candidate_id}-{profile_id}-G{INITIAL_DF_FLOOR}"
        for profile_id in neural_stage_profile_ids(supervision)
    )


def v11_baseline_id(head: HeadProfile) -> str:
    """The DU-007 baseline neural profile at the frozen head and floor 30."""
    return f"C-{head.candidate_id}-{BASELINE_NEURAL_ID}-G{INITIAL_DF_FLOOR}"


def cross_new_ids(head: HeadProfile, retained_ids: Sequence[str]) -> tuple[str, ...]:
    """The four new cross rows: two retained profiles × floors {15, 20}.

    Floor-30 rows are the neural-stage rows themselves and are not repeated.
    ``retained_ids`` are composite ``C-…-G30`` ids from the neural stage.
    """
    if len(retained_ids) != 2:
        raise ContractViolation(
            f"v1.1 retention is the baseline plus one other; got {len(retained_ids)} ids"
        )
    new: list[str] = []
    for candidate_id in retained_ids:
        prefix, floor_text = _split_composite_floor(candidate_id)
        if int(floor_text) != INITIAL_DF_FLOOR:
            raise ContractViolation(
                f"{candidate_id!r} is not a floor-{INITIAL_DF_FLOOR} neural-stage id"
            )
        if not prefix.startswith(f"C-{head.candidate_id}-"):
            raise ContractViolation(
                f"{candidate_id!r} does not use head {head.candidate_id!r}"
            )
        for floor in _POWER_FLOOR_CROSS:
            new.append(f"{prefix}-G{floor:02d}")
    return tuple(new)


def _split_composite_floor(candidate_id: str) -> tuple[str, str]:
    if not isinstance(candidate_id, str) or "-G" not in candidate_id:
        raise ContractViolation(f"{candidate_id!r} is not a C-<head>-<profile>-Gdd id")
    prefix, floor_text = candidate_id.rsplit("-G", 1)
    if not prefix.startswith("C-") or not floor_text.isdigit():
        raise ContractViolation(f"{candidate_id!r} is not a C-<head>-<profile>-Gdd id")
    return prefix, floor_text


@dataclass(frozen=True, slots=True)
class V11Cell:
    """One v1.1 cell: the frozen v1 head and the floor-30 neural-stage ids."""

    cell: Cell
    head: HeadProfile
    neural_stage_ids: tuple[str, ...]

    @property
    def horizon(self) -> int:
        return self.cell.horizon

    @property
    def supervision(self) -> str:
        return self.cell.supervision


@dataclass(frozen=True, slots=True)
class V11Registry:
    """The eight v1.1 cells. No ``HEAD_PROFILES`` table, no ``I-`` ids."""

    cells: tuple[V11Cell, ...]

    def cell_map(self) -> dict[tuple[int, str], V11Cell]:
        return {(item.horizon, item.supervision): item for item in self.cells}


def build_v11_registry(
    heads: Mapping[tuple[int, str], HeadProfile],
) -> V11Registry:
    """Build the v1.1 list from one frozen v1 head per Arm 1 cell."""
    wanted = {(cell.horizon, cell.supervision) for cell in all_cells()}
    if set(heads) != wanted:
        raise ContractViolation(
            f"v1.1 registry needs every Arm 1 cell; got {sorted(heads)} wanted {sorted(wanted)}"
        )
    approved_heads = {row.candidate_id: row for row in HEAD_PROFILES}
    rows: list[V11Cell] = []
    for cell in all_cells():
        head = heads[(cell.horizon, cell.supervision)]
        if not isinstance(head, HeadProfile):
            raise ContractViolation("v1.1 cell head must be a registry HeadProfile")
        if head.candidate_id not in approved_heads:
            raise ContractViolation(f"{head.candidate_id!r} is not an approved A.7.1 head")
        if approved_heads[head.candidate_id] != head:
            raise ContractViolation(
                f"head {head.candidate_id!r} does not match the approved row"
            )
        rows.append(
            V11Cell(
                cell=cell,
                head=head,
                neural_stage_ids=neural_stage_ids(head, cell.supervision),
            )
        )
    return V11Registry(cells=tuple(rows))


def v11_registry_digest(registry: V11Registry) -> str:
    """Digest of the list v1.1 scores: neural-stage composites at floor 30, per cell."""
    payload = {
        "schema": V11_REGISTRY_SCHEMA,
        "screen": POWER_SCREEN,
        "retention": "baseline_plus_best_other",
        "floors": list(DF_FLOORS),
        "neural_stage_floor": INITIAL_DF_FLOOR,
        "cross_new_floors": list(_POWER_FLOOR_CROSS),
        "cells": [
            {
                "horizon": item.horizon,
                "supervision": item.supervision,
                "head_id": item.head.candidate_id,
                "short_lag_count": item.head.short_lag_count,
                "volatility_window": item.head.volatility_window,
                "neural_stage_ids": list(item.neural_stage_ids),
            }
            for item in registry.cells
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def v21_cell_settings(
    heads_and_floors: Mapping[tuple[int, str], tuple[HeadProfile, int]],
) -> dict[tuple[int, str], tuple[HeadProfile, int]]:
    """v2.1 runs the light-network grid at floor 30, using the v1 heads."""
    return {key: (head, INITIAL_DF_FLOOR) for key, (head, _floor) in heads_and_floors.items()}


def build_v21_registry(
    heads_and_floors: Mapping[tuple[int, str], tuple[HeadProfile, int]],
) -> V2Registry:
    """Call the light-network builder at floor 30. Do not copy it."""
    return build_v2_registry(v21_cell_settings(heads_and_floors))


def v21_registry_digest(registry: V2Registry) -> str:
    """v2 digest plus the power-screen floor-cross rule, so it cannot collide with v2."""
    payload = {
        "schema": "abacus-tuning-registry-v2.1",
        "screen": POWER_SCREEN,
        "floor_cross": list(_POWER_FLOOR_CROSS),
        "inner": v2_registry_digest(registry),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def pass2_id_at_floor(candidate_id: str, df_floor: int) -> str:
    """Rewrite a ``V2B-…-Gdd`` id to another approved floor."""
    layers, lags, hidden, dropout, lam, _floor = decode_pass2_id(candidate_id)
    return pass2_id(
        rgat_layers=layers, lags=lags, hidden=hidden, dropout=dropout, lam=lam, df_floor=df_floor,
    )


def floor_cross_ids(winner_id: str) -> tuple[str, str]:
    """The two new rows at the Pass 2 winner: ``-G15`` and ``-G20``. Floor 30 is reused."""
    return pass2_id_at_floor(winner_id, 15), pass2_id_at_floor(winner_id, 20)
