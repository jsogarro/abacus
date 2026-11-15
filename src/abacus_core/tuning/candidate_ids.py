"""The one candidate-id grammar and profile-lambda rule the search and freeze share.

Tasks 6a.1.1 and 6a.1.3.  Two modules decode the same staged candidate ids: the
staged search, which generates them, and the freeze, which has to accept the id
the search actually returned.  They must agree, so the parts that can drift live
here once instead of as two literals.

An initial profile is ``I-<profile>`` — ``I-N9``, ``I-F15`` — and never
``I-<head>-<profile>``: the id names the A.11.1 neural profile only, because the
initial-profile stage evaluates every profile at the baseline A4 head and df
floor 30, so the head and the floor are not things the id chooses.  A profile
row's lambda is the arm's baseline weight for an ``N`` row (0 for CPI-only, 0.2
for forecast-all, because the same twelve rows run in both arms) and its own
weight for an ``F`` row, which exists in the forecast-all arm only.

Why this matters: two grammars that disagree make a legal search winner
unfreezable — the search returns ``I-N9`` and the freeze refuses it because it
expected ``I-A4-N9``.  One regex is the fix; a shared regex is what keeps it
fixed.
"""
from __future__ import annotations

import re
from typing import Final

from ..experiment_contracts import ContractViolation
from .protocol import Supervision
from .registry import (
    CPI_ONLY_LOSS_WEIGHT,
    FORECAST_ALL_BASE_LOSS_WEIGHT,
    FORECAST_ALL_PROFILES,
    NEURAL_PROFILES,
)

__all__: tuple[str, ...] = (
    "INITIAL_PROFILE_ID",
    "profile_lambda",
    "base_neural_id",
)

#: ``I-<profile>``: one A.11.1 initial neural profile at the baseline A4 head and
#: df floor 30, carrying the arm's lambda or the forecast-all row's own lambda.
INITIAL_PROFILE_ID: Final = re.compile(r"\AI-(?P<neural>[NF][0-9]+)\Z")

_NEURAL_IDS: Final = frozenset(row.candidate_id for row in NEURAL_PROFILES)
_FORECAST_ALL_IDS: Final = frozenset(row.candidate_id for row in FORECAST_ALL_PROFILES)
_FORECAST_ALL_LAMBDAS: Final = {
    row.candidate_id: row.lambda_weight for row in FORECAST_ALL_PROFILES
}
_FORECAST_ALL_BASES: Final = {
    row.candidate_id: row.base_neural_id for row in FORECAST_ALL_PROFILES
}


def profile_lambda(profile_id: str, supervision: Supervision) -> float:
    """The loss weight one profile row is evaluated at inside one arm.

    An ``N`` row is the arm's baseline weight — lambda 0 for CPI-only, 0.2 for
    forecast-all.  An ``F`` row carries its own lambda and exists only in the
    forecast-all arm, where the weight is the thing being added.
    """
    if profile_id in _FORECAST_ALL_IDS:
        if supervision != "forecast_all":
            raise ContractViolation(
                f"forecast-all addition {profile_id!r} belongs to the forecast-all arm only"
            )
        return _FORECAST_ALL_LAMBDAS[profile_id]
    if profile_id not in _NEURAL_IDS:
        raise ContractViolation(f"{profile_id!r} is not an approved neural profile")
    return CPI_ONLY_LOSS_WEIGHT if supervision == "cpi_only" else FORECAST_ALL_BASE_LOSS_WEIGHT


def base_neural_id(profile_id: str) -> str:
    """The N row behind a profile id; an F row is an N row at another lambda."""
    return _FORECAST_ALL_BASES.get(profile_id, profile_id)
