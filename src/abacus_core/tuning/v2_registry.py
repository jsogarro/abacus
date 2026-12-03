"""Arm 1 v2 search registry: candidate ids and tables, nothing that fits (DU-020).

DU-007's registry, its candidate tables and ``registry_digest()`` stay the v1
search. This module is the v2 list of cells. Its builder takes, for each
``(horizon, case)``, the AR head and the df floor as arguments; the launcher
passes the matching v1 freeze's values. Arm 4 and Arm 5 are not in the table.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Final

from ..experiment_contracts import ContractViolation
from ..model.fold_fit import (
    V2_APPROVED_DROPOUTS,
    V2_APPROVED_EPOCHS,
    V2_APPROVED_LAGS,
    V2_APPROVED_LEARNING_RATES,
    V2_APPROVED_RGAT_LAYERS,
    V2_APPROVED_WEIGHT_DECAYS,
    V2_APPROVED_WIDTHS,
    V2_EPOCH_CHECKPOINTS,
    V2_MAX_EPOCHS,
    NeuralSpec,
)
from ..model.training import LINEAR_HEAD_WEIGHT_DECAY
from .protocol import HORIZONS, SearchPlan, all_cells
from .registry import HeadProfile
from .selection import Evaluation, select_min_mse

__all__ = (
    "V2_REGISTRY_SCHEMA",
    "V2_HELD_LAGS",
    "V2_HELD_HIDDEN",
    "V2_HELD_DROPOUT",
    "NETWORK_POLICY",
    "V2NeuralProfile",
    "V2Pass1Setting",
    "V2Pass2Setting",
    "V2Registry",
    "v2_search_plan",
    "pass1_id",
    "pass1_base_id",
    "pass2_id",
    "decode_pass1_id",
    "decode_pass2_id",
    "pass1_lock",
    "profile_from_pass2",
    "cell_settings_from_v1_cells",
    "build_v2_registry",
    "v2_registry_digest",
)

V2_REGISTRY_SCHEMA: Final = "abacus-tuning-registry-v2"
V2_HELD_LAGS: Final = 3
V2_HELD_HIDDEN: Final = 8
V2_HELD_DROPOUT: Final = 0.0

_LR_CODE: Final[dict[float, str]] = {0.001: "001", 0.003: "003", 0.01: "010", 0.03: "030"}
_WD_CODE: Final[dict[float, str]] = {0.1: "01", 1.0: "10", 3.0: "30"}
_LAG_CODE: Final[dict[int, str]] = {3: "03", 6: "06", 12: "12"}
_HIDDEN_CODE: Final[dict[int, str]] = {6: "06", 8: "08", 16: "16"}
_DROP_CODE: Final[dict[float, str]] = {0.0: "00", 0.1: "01"}
_LAM_CODE: Final[dict[float, str]] = {0.0: "00", 0.1: "01", 0.2: "02", 0.5: "05"}
_CODE_LR: Final[dict[str, float]] = {code: value for value, code in _LR_CODE.items()}
_CODE_WD: Final[dict[str, float]] = {code: value for value, code in _WD_CODE.items()}
_CODE_LAG: Final[dict[str, int]] = {code: value for value, code in _LAG_CODE.items()}
_CODE_HIDDEN: Final[dict[str, int]] = {code: value for value, code in _HIDDEN_CODE.items()}
_CODE_DROP: Final[dict[str, float]] = {code: value for value, code in _DROP_CODE.items()}
_CODE_LAM: Final[dict[str, float]] = {code: value for value, code in _LAM_CODE.items()}

_PASS1 = re.compile(r"\AV2A-D([12])-R(001|003|010|030)-W(01|10|30)-E(\d{3})\Z")
_PASS1_BASE = re.compile(r"\AV2A-D([12])-R(001|003|010|030)-W(01|10|30)\Z")
_PASS2 = re.compile(
    r"\AV2B-D([12])-L(03|06|12)-H(06|08|16)-P(00|01)-F(00|01|02|05)-G(\d{2})\Z"
)

NETWORK_POLICY: Final[dict[str, object]] = {
    "encoder": "lag_linear",
    "decoder": "linear",
    "head_weight_decay": LINEAR_HEAD_WEIGHT_DECAY,
    "training_rule": "fixed_epochs_no_early_stopping_constant_lr",
    "pass1_checkpoints": list(V2_EPOCH_CHECKPOINTS),
    "superseded_policy_fields": ["model_weight_decay", "rgat_layer_count"],
}


def v2_search_plan() -> SearchPlan:
    """Baseline shape (40 folds, seeds 0-2, one round, no elimination) under its own name."""
    return SearchPlan.v2_light()


def pass1_base_id(*, rgat_layers: int, learning_rate: float, weight_decay: float) -> str:
    try:
        return f"V2A-D{rgat_layers}-R{_LR_CODE[learning_rate]}-W{_WD_CODE[weight_decay]}"
    except KeyError as exc:
        raise ContractViolation(f"unapproved pass-1 codes: {exc}") from exc


def pass1_id(
    *, rgat_layers: int, learning_rate: float, weight_decay: float, epochs: int,
) -> str:
    if epochs not in V2_APPROVED_EPOCHS:
        raise ContractViolation(f"unapproved v2 epochs {epochs}")
    return f"{pass1_base_id(rgat_layers=rgat_layers, learning_rate=learning_rate, weight_decay=weight_decay)}-E{epochs:03d}"


def pass2_id(
    *,
    rgat_layers: int,
    lags: int,
    hidden: int,
    dropout: float,
    lam: float,
    df_floor: int,
) -> str:
    try:
        return (
            f"V2B-D{rgat_layers}-L{_LAG_CODE[lags]}-H{_HIDDEN_CODE[hidden]}"
            f"-P{_DROP_CODE[dropout]}-F{_LAM_CODE[lam]}-G{df_floor:02d}"
        )
    except KeyError as exc:
        raise ContractViolation(f"unapproved pass-2 codes: {exc}") from exc


def decode_pass1_id(candidate_id: str) -> tuple[int, float, float, int]:
    match = _PASS1.fullmatch(candidate_id)
    if match is None:
        raise ContractViolation(f"{candidate_id!r} is not a v2 Pass 1 id")
    layers, lr_code, wd_code, epoch_text = match.groups()
    epochs = int(epoch_text)
    if epochs not in V2_APPROVED_EPOCHS:
        raise ContractViolation(f"{candidate_id!r} names an unapproved epoch count")
    return int(layers), _CODE_LR[lr_code], _CODE_WD[wd_code], epochs


def decode_pass2_id(candidate_id: str) -> tuple[int, int, int, float, float, int]:
    match = _PASS2.fullmatch(candidate_id)
    if match is None:
        raise ContractViolation(f"{candidate_id!r} is not a v2 Pass 2 id")
    layers, lag_code, hidden_code, drop_code, lam_code, floor_text = match.groups()
    return (
        int(layers),
        _CODE_LAG[lag_code],
        _CODE_HIDDEN[hidden_code],
        _CODE_DROP[drop_code],
        _CODE_LAM[lam_code],
        int(floor_text),
    )


@dataclass(frozen=True, slots=True, order=True)
class V2NeuralProfile:
    """One v2 neural row: learning rate, decay, epochs, depth, lags, width, dropout."""

    candidate_id: str
    learning_rate: float
    weight_decay: float
    epochs: int
    rgat_layers: int
    lags: int
    width: int
    shared_dropout: float

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.startswith("V2"):
            raise ContractViolation(f"v2 neural id {self.candidate_id!r} must start with V2")
        NeuralSpec(
            self.learning_rate, self.width, self.shared_dropout, self.epochs,
            network="v2", lags=self.lags, weight_decay=self.weight_decay,
            rgat_layers=self.rgat_layers,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "rgat_layers": self.rgat_layers,
            "lags": self.lags,
            "width": self.width,
            "shared_dropout": self.shared_dropout,
        }

    def neural_spec(self) -> NeuralSpec:
        return NeuralSpec(
            self.learning_rate, self.width, self.shared_dropout, self.epochs,
            network="v2", lags=self.lags, weight_decay=self.weight_decay,
            rgat_layers=self.rgat_layers,
        )


@dataclass(frozen=True, slots=True)
class V2Pass1Setting:
    candidate_id: str
    base_id: str
    rgat_layers: int
    learning_rate: float
    weight_decay: float
    epochs: int


@dataclass(frozen=True, slots=True)
class V2Pass2Setting:
    candidate_id: str
    rgat_layers: int
    lags: int
    hidden: int
    dropout: float
    lam: float
    df_floor: int


@dataclass(frozen=True, slots=True)
class V2Registry:
    """The v2 candidate tables for one set of inherited heads and floors."""

    cell_settings: Mapping[tuple[int, str], tuple[HeadProfile, int]]
    pass1_by_horizon: Mapping[int, tuple[V2Pass1Setting, ...]]
    pass2_by_cell: Mapping[tuple[int, str], tuple[V2Pass2Setting, ...]]

    def neural_rows(self) -> tuple[V2NeuralProfile, ...]:
        """Pass 2 rows at a dummy lock, for a digest that does not depend on winners."""
        rows: list[V2NeuralProfile] = []
        for (horizon, case), settings in sorted(self.pass2_by_cell.items()):
            head, floor = self.cell_settings[(horizon, case)]
            del head, floor
            for item in settings:
                rows.append(
                    V2NeuralProfile(
                        candidate_id=item.candidate_id,
                        learning_rate=0.003,
                        weight_decay=0.1,
                        epochs=20,
                        rgat_layers=item.rgat_layers,
                        lags=item.lags,
                        width=item.hidden,
                        shared_dropout=item.dropout,
                    )
                )
        return tuple(rows)


def _pass1_settings() -> tuple[V2Pass1Setting, ...]:
    rows: list[V2Pass1Setting] = []
    for layers in sorted(V2_APPROVED_RGAT_LAYERS):
        for lr in sorted(V2_APPROVED_LEARNING_RATES):
            for wd in sorted(V2_APPROVED_WEIGHT_DECAYS):
                base = pass1_base_id(rgat_layers=layers, learning_rate=lr, weight_decay=wd)
                for epochs in V2_EPOCH_CHECKPOINTS:
                    rows.append(
                        V2Pass1Setting(
                            candidate_id=pass1_id(
                                rgat_layers=layers, learning_rate=lr, weight_decay=wd, epochs=epochs,
                            ),
                            base_id=base,
                            rgat_layers=layers,
                            learning_rate=lr,
                            weight_decay=wd,
                            epochs=epochs,
                        )
                    )
    return tuple(rows)


def _pass2_settings(*, case: str, df_floor: int) -> tuple[V2Pass2Setting, ...]:
    lambdas = (0.0,) if case == "cpi_only" else (0.1, 0.2, 0.5)
    rows: list[V2Pass2Setting] = []
    for layers in sorted(V2_APPROVED_RGAT_LAYERS):
        for lags in sorted(V2_APPROVED_LAGS):
            for hidden in sorted(V2_APPROVED_WIDTHS):
                for dropout in sorted(V2_APPROVED_DROPOUTS):
                    for lam in lambdas:
                        rows.append(
                            V2Pass2Setting(
                                candidate_id=pass2_id(
                                    rgat_layers=layers, lags=lags, hidden=hidden,
                                    dropout=dropout, lam=lam, df_floor=df_floor,
                                ),
                                rgat_layers=layers,
                                lags=lags,
                                hidden=hidden,
                                dropout=dropout,
                                lam=lam,
                                df_floor=df_floor,
                            )
                        )
    return tuple(rows)


def build_v2_registry(
    cell_settings: Mapping[tuple[int, str], tuple[HeadProfile, int]],
) -> V2Registry:
    """Build the v2 tables from one ``(head, df_floor)`` pair per cell."""
    wanted = {(cell.horizon, cell.supervision) for cell in all_cells()}
    if set(cell_settings) != wanted:
        raise ContractViolation(
            f"v2 registry needs every Arm 1 cell; got {sorted(cell_settings)} wanted {sorted(wanted)}"
        )
    pass1 = _pass1_settings()
    pass1_by_horizon = {horizon: pass1 for horizon in HORIZONS}
    pass2_by_cell: dict[tuple[int, str], tuple[V2Pass2Setting, ...]] = {}
    for (horizon, case), (head, floor) in cell_settings.items():
        if not isinstance(head, HeadProfile):
            raise ContractViolation("v2 cell head must be a registry HeadProfile")
        if type(floor) is not int:
            raise ContractViolation("v2 cell df_floor must be an int")
        pass2_by_cell[(horizon, case)] = _pass2_settings(case=case, df_floor=floor)
    return V2Registry(
        cell_settings=dict(cell_settings),
        pass1_by_horizon=pass1_by_horizon,
        pass2_by_cell=pass2_by_cell,
    )


def v2_registry_digest(registry: V2Registry) -> str:
    payload = {
        "schema": V2_REGISTRY_SCHEMA,
        "held": {"lags": V2_HELD_LAGS, "hidden": V2_HELD_HIDDEN, "dropout": V2_HELD_DROPOUT},
        "checkpoints": list(V2_EPOCH_CHECKPOINTS),
        "max_epochs": V2_MAX_EPOCHS,
        "network_policy": NETWORK_POLICY,
        "cells": [
            {
                "horizon": horizon,
                "case": case,
                "head_id": head.candidate_id,
                "short_lag_count": head.short_lag_count,
                "volatility_window": head.volatility_window,
                "df_floor": floor,
                "pass1_ids": [row.candidate_id for row in registry.pass1_by_horizon[horizon]],
                "pass2_ids": [row.candidate_id for row in registry.pass2_by_cell[(horizon, case)]],
            }
            for (horizon, case), (head, floor) in sorted(registry.cell_settings.items())
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def pass1_lock(
    evaluations: Sequence[Evaluation],
) -> dict[int, tuple[float, float, int, str]]:
    """One ``(lr, wd, epochs, winner_id)`` per depth from that depth's Pass 1 rows."""
    by_depth: dict[int, list[Evaluation]] = {}
    for item in evaluations:
        layers, _, _, _ = decode_pass1_id(item.candidate_id)
        by_depth.setdefault(layers, []).append(item)
    lock: dict[int, tuple[float, float, int, str]] = {}
    for layers, rows in by_depth.items():
        if not any(item.complete for item in rows):
            continue
        winner = select_min_mse(rows)
        _, lr, wd, epochs = decode_pass1_id(winner)
        lock[layers] = (lr, wd, epochs, winner)
    return lock


def profile_from_pass2(
    candidate_id: str,
    lock: Mapping[int, tuple[float, float, int, str]],
) -> V2NeuralProfile:
    layers, lags, hidden, dropout, _lam, _floor = decode_pass2_id(candidate_id)
    try:
        lr, wd, epochs, _winner = lock[layers]
    except KeyError as exc:
        raise ContractViolation(
            f"{candidate_id!r} has no Pass 1 lock for depth {layers}"
        ) from exc
    return V2NeuralProfile(
        candidate_id=candidate_id,
        learning_rate=lr,
        weight_decay=wd,
        epochs=epochs,
        rgat_layers=layers,
        lags=lags,
        width=hidden,
        shared_dropout=dropout,
    )


def default_cell_settings_from_heads(
    *,
    head_by_cell: Mapping[tuple[int, str], HeadProfile],
    floor_by_cell: Mapping[tuple[int, str], int],
) -> dict[tuple[int, str], tuple[HeadProfile, int]]:
    return {
        key: (head_by_cell[key], floor_by_cell[key])
        for key in head_by_cell
    }


def cell_settings_from_v1_cells(
    cells: Sequence[object],
) -> dict[tuple[int, str], tuple[HeadProfile, int]]:
    """``(head, df_floor)`` per cell, taken from a v1 freeze's selected rows."""
    out: dict[tuple[int, str], tuple[HeadProfile, int]] = {}
    for item in cells:
        cell = getattr(item, "cell")
        selected = getattr(item, "selected")
        out[(cell.horizon, cell.supervision)] = (selected.head, selected.df_floor)
    return out
