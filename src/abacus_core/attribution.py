"""Task 6b.2.4 / #87: read-only Arm 1 vs Arm 4 and Arm 1 vs Arm 5 attribution.

WHY THIS MODULE EXISTS
    PR-8.3 asks whether the reference model "beats" each graph control. The
    owner-confirmed reading is the PR-1.5 per-pair conjunction, applied to each
    control independently and reported per supervision case: at h = 6 Arm 1 must
    have a strictly lower adjusted median-of-folds MASE *and* a directionally
    favourable Giacomini-White rejection at the registered 10% level. Nothing
    new is estimated here -- the metric is ``evaluation``'s A-14 scorer on the
    shared matched-random-walk denominator, and the test is #225's landed GW.
    This module only binds already-persisted panels to that rule.

WHAT IT ACCEPTS, AND WHAT IT NEVER DOES
    The caller has already read the panels and their manifests (for example
    with ``model.artefacts.read_panel``) and the design's required origins and
    shared MASE reference. This module performs **no file I/O, no fitting, no
    GPU work, no Granger work and no fit callback**. It is a pure function of
    the frames, manifests and identity claims it is given.

    The panel already carries the five-seed ensemble mean (A-14: average the
    seeds' predictions first, then score once), so each panel row is scored
    exactly once. Complete seed lineage and node order are not recoverable from
    the panel bytes, so the caller declares them on :class:`ArmPanel`; a claim
    that does not match the registered expectation is refused rather than
    ignored.

PAIR-SPECIFIC COVERAGE
    For each ``(case, h)`` the two contrasts are evaluated **independently**:
    Arm 1 vs Arm 4 on the intersection of both arms' scoreable rows with the
    required origins, then Arm 1 vs Arm 5 on its own intersection. There is no
    three-way complete-case filter and no pooling across cases or horizons, so
    one arm's missing origin cannot shrink another contrast. Each
    :class:`~abacus_core.inference.PairReport` keeps its own coverage, its own
    ``sample_id`` (a SHA-256 over the paired keys) and its GW record's
    ``n_eff``.

THE GW-ONLY CONTRAST
    :func:`~abacus_core.inference.compare_arm_pair` reuses the landed pair
    calculation with an explicit GW-only statistics override: an arm pair has
    no ``DISPATCH`` row, no CW role and no DM+HLN role, and the six-benchmark
    :func:`~abacus_core.inference.gating_verdict` is untouched. Arm 1 is the
    "model" argument and the control is the comparator, so the loss
    differential stays ``err_model**2 - err_benchmark**2`` and a negative
    signed GW statistic favours Arm 1. The reported signed median-MASE
    improvement is ``control - Arm 1``: positive means Arm 1 is lower (better).

STATUS BY HORIZON
    h = 1 and h = 3 are inferential but issue no gate verdict; h = 12 is
    descriptive only (its GW record already carries ``verdict="descriptive"``);
    h = 6 alone is eligible for the attribution gate. At h = 6 a case passes
    only when **both** contrasts show a strict MASE win and a favourable GW
    verdict. The outcome vocabulary is #225's: an evaluable non-improvement
    (including a tie) or a significant loss is ``fail``; absent common
    estimates, an inconclusive or non-estimable GW is ``not_established``;
    ``fail`` takes precedence. Invalid or missing required input raises instead
    of being formatted as a result.

DEGENERATE AND LOW-CHANGE SENSITIVITY
    The rewire preflight reports which graph keys
    ``(horizon, fold_id, floor)`` are degenerate (no legal switch exists) and
    each key's changed-edge fraction. The floor is part of the key because the
    two supervision cases can select different frozen floors at the same
    ``(horizon, fold_id)``, so one case's floor never substitutes for the
    other's. The caller supplies the keys, the fractions and each
    ``(horizon, case)`` cell's selected floor. The headline verdict is reported
    over every key; it is then reported again with the degenerate keys excluded
    and again with the low-change keys (fraction under the registered 50%)
    excluded. Those variants are descriptive: they never replace the headline
    and never gate. Every degenerate key is flagged in the report.

    The panels are the OOS (test-period) panels: a fixture or validation panel
    is refused rather than reported as an empirical attribution.
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .inference import (
    ALPHA,
    GATING_HORIZON,
    SUPPORTED_HORIZONS,
    GateStatus,
    PairReport,
    TestStatistic,
    _FAILING_PAIR_REASONS,  # the landed precedence set, imported rather than re-typed
    compare_arm_pair,
)
from .tuning.protocol import OOS_SEEDS, SUPERVISIONS

__all__ = (
    "ARM_ORDER", "CONTROL_ARMS", "COMPARATOR_ARMS", "ARM_MODEL_IDS", "CASES",
    "LOW_CHANGE_THRESHOLD",
    "ArmName", "ControlArm", "AttributionVariantLabel", "GraphKey",
    "ArmPanel", "ArmCoverage", "PairAttribution", "PairComparison", "CaseAttribution",
    "AttributionVariant", "AttributionReport", "evaluate_attribution",
    "compare_arm_pair_panels", "comparison_records", "select_comparator_arms",
)

# --------------------------------------------------------------------------- #
# Type aliases and registered constants
# --------------------------------------------------------------------------- #

ArmName = Literal["arm1", "arm2", "arm3", "arm4", "arm5"]
ControlArm = Literal["arm4", "arm5"]
AttributionVariantLabel = Literal["headline", "excluding_degenerate", "excluding_low_change"]
#: ``(horizon, fold_id, floor)``: one rewired graph key, in the preflight's own
#: order. The floor is part of the key because the two supervision cases can
#: select different frozen df floors for the same ``(horizon, fold_id)``.
GraphKey = tuple[int, int, int]

ARM_ORDER: Final[tuple[ArmName, ArmName, ArmName]] = ("arm1", "arm4", "arm5")
CONTROL_ARMS: Final[tuple[ControlArm, ControlArm]] = ("arm4", "arm5")

#: The arms :func:`compare_arm_pair_panels` may take as comparators. PR-8.1
#: registers no gate for them, so their comparison is descriptive only.
COMPARATOR_ARMS: Final[tuple[str, ...]] = ("arm2", "arm3")


def select_comparator_arms(available: Mapping[str, bool]) -> tuple[str, ...]:
    """The registered comparators whose panel the caller found.

    ``available`` is keyed by arm id, in registration order. A missing Arm 2
    panel (the owner no-go'd that GPU run) is skipped; an empty selection is
    refused rather than writing a comparison with no pairs that could be read
    as a result. This function does no I/O: the caller checks the directories.
    """
    extra = sorted(name for name in available if name not in COMPARATOR_ARMS)
    if extra:
        raise ValueError(
            f"unknown comparator arm {tuple(extra)}; the registered comparator arms "
            f"are {COMPARATOR_ARMS}"
        )
    selected = tuple(arm for arm in COMPARATOR_ARMS if bool(available.get(arm)))
    if not selected:
        raise ValueError(
            "no comparator panel is present; the comparison needs stgnn-arm2 or "
            "stgnn-arm3 and will not invent a result from the arm that remains"
        )
    return selected


#: The panel ``model_id`` each arm is persisted under (plan STOP-3: the
#: evaluation reads ``stgnn``, ``stgnn-arm4`` and ``stgnn-arm5``; Arm 2 and Arm 3
#: are read by :func:`compare_arm_pair_panels` alone).
ARM_MODEL_IDS: Final[Mapping[str, str]] = {
    "arm1": "stgnn", "arm2": "stgnn-arm2", "arm3": "stgnn-arm3",
    "arm4": "stgnn-arm4", "arm5": "stgnn-arm5",
}

#: Both supervision arms, never a subset: a report that dropped one would be
#: selecting the better case, which PR-8.3 forbids.
CASES: Final[tuple[str, ...]] = tuple(SUPERVISIONS)

#: Registered label for "low-change": a key whose changed-edge fraction is
#: below 50%. Descriptive only -- no percentage gates anything.
LOW_CHANGE_THRESHOLD: Final[float] = 0.5

#: Mirrors ``model.artefacts.PANEL_COLUMNS``; re-declared because this module
#: is a pure function of frames it is handed and must not import the readers.
_PANEL_COLUMNS: Final[tuple[str, ...]] = (
    "model_id", "case", "arm", "config_id", "fold_id", "h", "origin",
    "target_value", "forecast", "scored",
)
#: The five battery columns plus the declared-scoring mask.
_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "fold_id", "h", "origin", "target_value", "forecast", "scored",
)
_KEY_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "origin")
_REFERENCE_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "scale")

#: Mirrors ``model.artefacts``'s manifest keys; a panel manifest missing one is
#: malformed input, not a partial result.
_PANEL_MANIFEST_KEYS: Final[frozenset[str]] = frozenset({
    "period", "code_commit", "freeze_digest", "rows", "panel_digest",
    "mask_digest", "target_digest", "mase_reference_digest",
})
_PANEL_PERIODS: Final[tuple[str, ...]] = ("smoke", "validation", "test")
_SHA256: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_COMMIT: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40}")

# --------------------------------------------------------------------------- #
# Public records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ArmPanel:
    """One already-read arm panel plus the identity its reader verified.

    ``panel`` carries the persisted panel columns (including ``scored``) for
    every supervision case; ``manifest`` is the panel manifest its reader
    validated, recorded here as provenance. ``node_ids`` is the graph node
    order the arm ran with, and ``seeds`` is the complete seed lineage the
    ensemble mean was built from -- neither is recoverable from the panel
    bytes, so both are declared and checked rather than assumed.
    """

    arm: ArmName
    panel: pd.DataFrame
    manifest: Mapping[str, object]
    node_ids: tuple[str, ...]
    seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ArmCoverage:
    """One arm's in-scope rows at one ``(case, h)``, with its declared exclusions.

    ``rows`` counts the panel rows present in the scope (after a sensitivity
    variant's exclusions), ``scored`` those the panel declares scoreable, and
    ``excluded`` the declared exclusions -- an unscored row is a declaration,
    not a missing forecast.
    """

    arm: str
    rows: int
    scored: int
    excluded: int


@dataclass(frozen=True, slots=True)
class PairAttribution:
    """One Arm 1 vs one control at one ``(case, h)``.

    ``report`` is the landed pair record: coverage, the pair-bound adjusted
    MASE, the paired ``sample_id`` and the GW statistic bound to those same
    keys. ``adjusted_mase_delta_median``/``_mean`` are ``control - Arm 1``, so
    a positive value means Arm 1's adjusted MASE is lower. ``gate_reasons``
    carries the bare #225 reason tokens; they are advisory at h != 6 and are
    the gate input at h = 6.
    """

    case: str
    horizon: int
    model_arm: str
    control_arm: str
    report: PairReport
    gw: TestStatistic
    adjusted_mase_delta_median: float | None
    adjusted_mase_delta_mean: float | None
    gate_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PairComparison:
    """One Arm 1 vs one comparator arm at one ``(case, h)``: facts, never a verdict.

    ``report`` is the landed pair record for this pair's own intersection of the
    two arms with the design's required origins, and ``gw`` its single
    Giacomini-White record bound to those same keys.
    ``adjusted_mase_delta_median``/``_mean`` are ``comparator - Arm 1``, so a
    positive value means Arm 1's adjusted MASE is lower. PR-8.1 registers no
    gate for Arm 2 or Arm 3, so nothing here carries a pass or a fail.
    """

    case: str
    horizon: int
    comparator_arm: str
    report: PairReport
    gw: TestStatistic
    adjusted_mase_delta_median: float | None
    adjusted_mase_delta_mean: float | None


@dataclass(frozen=True, slots=True)
class CaseAttribution:
    """One supervision case at one horizon: both contrasts and, at h = 6, its gate.

    ``pairs`` holds Arm 1 vs Arm 4 then Arm 1 vs Arm 5, each evaluated on its
    own intersection. ``gate`` is ``None`` for every horizon but 6. A variant
    that excludes every origin of a cell reports no pairs, ``gate``
    ``not_established`` at h = 6 and the reason ``no_required_origins``; it can
    never manufacture a pass.
    """

    case: str
    horizon: int
    members: tuple[ArmCoverage, ...]
    pairs: tuple[PairAttribution, ...]
    gate: GateStatus | None
    gate_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AttributionVariant:
    """The headline result, or one descriptive sensitivity variant over it.

    ``excluded_keys`` lists the graph keys dropped for this variant, so a
    reader can reproduce it. A variant never replaces the headline verdict and
    never gates.
    """

    label: AttributionVariantLabel
    excluded_keys: tuple[GraphKey, ...]
    cases: tuple[CaseAttribution, ...]


@dataclass(frozen=True, slots=True)
class AttributionReport:
    """The read-only attribution artifact: headline plus both sensitivities.

    ``headline`` uses every design key; ``excluding_degenerate`` drops the
    flagged degenerate graph keys; ``excluding_low_change`` drops the keys whose
    changed-edge fraction is under :data:`LOW_CHANGE_THRESHOLD`. The last two
    are descriptive and never gate. ``changed_fractions`` is the caller's own
    preflight input, restated as sorted ``(horizon, fold_id, floor, fraction)``
    rows. ``provenance`` is a tuple of pairs so the record stays hashable and
    immutable.
    """

    period: str
    freeze_digest: str
    cases: tuple[str, ...]
    horizons: tuple[int, ...]
    headline: AttributionVariant
    excluding_degenerate: AttributionVariant
    excluding_low_change: AttributionVariant
    degenerate_keys: tuple[GraphKey, ...]
    low_change_keys: tuple[GraphKey, ...]
    changed_fractions: tuple[tuple[int, int, int, float], ...]
    low_change_threshold: float
    provenance: tuple[tuple[str, str], ...]


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def evaluate_attribution(
    *,
    arm1: ArmPanel,
    arm4: ArmPanel,
    arm5: ArmPanel,
    mase_reference: pd.DataFrame,
    required_origins: pd.DataFrame,
    selected_floors: Mapping[tuple[int, str], int],
    degenerate_keys: Iterable[GraphKey],
    changed_fractions: Mapping[GraphKey, float],
    horizons: Sequence[int] = SUPPORTED_HORIZONS,
    expected_seeds: tuple[int, ...] = OOS_SEEDS,
) -> AttributionReport:
    """Evaluate the PR-8.3 attribution rule from persisted panels, with no fits.

    ``arm1`` is the model and ``arm4``/``arm5`` are the controls; each
    :class:`ArmPanel` is one arm's already-read panel covering both supervision
    cases. ``mase_reference`` is the shared matched-random-walk denominator
    (``fold_id``, ``h``, ``scale``) used for every arm, so the adjusted MASEs
    are on one scale. ``required_origins`` is the design's own key frame
    (``fold_id``, ``h``, ``origin``) from the timing geometry, never derived
    from panel rows.

    ``selected_floors`` maps ``(horizon, case)`` to that cell's frozen df floor,
    as read from the freeze by the caller; it is never inferred from a panel.
    The floor is part of the graph key because the two supervision cases can
    select different floors for the same ``(horizon, fold_id)``, so the design
    keys are ``(h, fold_id, selected_floors[(h, case)])`` and one case's floor
    is never a substitute for the other's.

    ``degenerate_keys`` and ``changed_fractions`` come from the rewire
    preflight, keyed the same way; every requested graph key must carry a
    fraction, and a supplied key must name a real design key. ``horizons``
    defaults to the four registered horizons; ``expected_seeds`` defaults to the
    five OOS seeds.

    Raises ``ValueError`` naming the offending arm, manifest field or key when
    any required identity or input is missing or inconsistent. It never returns
    a partial result that could be read as a pass.
    """
    resolved_horizons = _require_horizons(horizons)
    resolved_seeds = _require_seeds(expected_seeds)
    resolved_floors = _require_selected_floors(selected_floors, horizons=resolved_horizons)

    panels = _require_arm_panels(
        arm1=arm1, arm4=arm4, arm5=arm5, expected_seeds=resolved_seeds,
    )
    freeze_digest, period = _require_common_identity(panels)

    denominators = _require_reference(mase_reference)
    _require_reference_coverage(panels, denominators, horizons=resolved_horizons)

    required_by_horizon = _require_required_origins(
        required_origins, horizons=resolved_horizons,
    )
    design_keys = _design_graph_keys(required_by_horizon, resolved_floors)
    degenerate, low_change, fractions = _require_graph_inputs(
        degenerate_keys=degenerate_keys,
        changed_fractions=changed_fractions,
        design_keys=design_keys,
        requested_keys=design_keys,
    )

    headline = _evaluate_variant(
        label="headline",
        excluded=frozenset(),
        panels=panels,
        required_by_horizon=required_by_horizon,
        selected_floors=resolved_floors,
        denominators=denominators,
        horizons=resolved_horizons,
    )
    excluding_degenerate = _evaluate_variant(
        label="excluding_degenerate",
        excluded=degenerate,
        panels=panels,
        required_by_horizon=required_by_horizon,
        selected_floors=resolved_floors,
        denominators=denominators,
        horizons=resolved_horizons,
    )
    excluding_low_change = _evaluate_variant(
        label="excluding_low_change",
        excluded=low_change,
        panels=panels,
        required_by_horizon=required_by_horizon,
        selected_floors=resolved_floors,
        denominators=denominators,
        horizons=resolved_horizons,
    )

    provenance: list[tuple[str, str]] = [
        ("source", "abacus_core.attribution.evaluate_attribution"),
        ("period", period),
        ("freeze_digest", freeze_digest),
        ("cases", "|".join(CASES)),
        ("horizons", "|".join(str(horizon) for horizon in resolved_horizons)),
        ("alpha", repr(ALPHA)),
        ("low_change_threshold", repr(LOW_CHANGE_THRESHOLD)),
        ("degenerate_keys", "|".join(_key_token(key) for key in sorted(degenerate))),
        ("low_change_keys", "|".join(_key_token(key) for key in sorted(low_change))),
    ]
    for arm in ARM_ORDER:
        manifest = panels[arm].manifest
        provenance.extend(
            (
                (f"{arm}_model_id", ARM_MODEL_IDS[arm]),
                (f"{arm}_panel_digest", str(manifest["panel_digest"])),
                (f"{arm}_code_commit", str(manifest["code_commit"])),
                (f"{arm}_rows", str(len(panels[arm].panel))),
            )
        )

    return AttributionReport(
        period=period,
        freeze_digest=freeze_digest,
        cases=CASES,
        horizons=resolved_horizons,
        headline=headline,
        excluding_degenerate=excluding_degenerate,
        excluding_low_change=excluding_low_change,
        degenerate_keys=tuple(sorted(degenerate)),
        low_change_keys=tuple(sorted(low_change)),
        changed_fractions=tuple(
            (horizon, fold_id, floor, value)
            for (horizon, fold_id, floor), value in sorted(fractions.items())
        ),
        low_change_threshold=LOW_CHANGE_THRESHOLD,
        provenance=tuple(provenance),
    )


# --------------------------------------------------------------------------- #
# Arm 1 vs Arm 2 / Arm 3: descriptive comparison, no gate (D-113)
# --------------------------------------------------------------------------- #

#: The fixed ``gate`` token every comparator record carries. PR-8.1 registers
#: no gate for Arm 2 or Arm 3, so the record says so rather than borrowing the
#: Arm 1/4/5 rule.
_COMPARATOR_GATE: Final[str] = (
    "none: PR-8.1 registers no gate for arm2 or arm3; this comparison is descriptive"
)


def compare_arm_pair_panels(
    *,
    arm1: ArmPanel,
    comparator: ArmPanel,
    mase_reference: pd.DataFrame,
    required_origins: pd.DataFrame,
    horizons: Sequence[int] = SUPPORTED_HORIZONS,
    expected_seeds: tuple[int, ...] = OOS_SEEDS,
) -> tuple[PairComparison, ...]:
    """Arm 1 vs one comparator arm at every ``(case, h)``: facts, never a verdict.

    ``arm1`` is the reference model and ``comparator`` is Arm 2 or Arm 3; each
    :class:`ArmPanel` is one arm's already-read panel covering both supervision
    cases. ``mase_reference`` is the shared matched-random-walk denominator
    (``fold_id``, ``h``, ``scale``) and ``required_origins`` the design's own key
    frame, exactly as :func:`evaluate_attribution` takes them.

    Each pair is evaluated on **its own** intersection of the two arms with the
    required origins, so one arm's missing origin cannot shrink another
    contrast. The whole numeric half is
    :func:`~abacus_core.inference.compare_arm_pair`'s: no statistical code is
    copied, ``DISPATCH`` and :func:`~abacus_core.inference.gating_verdict` are
    untouched, and no gate or verdict is produced.

    Raises ``ValueError`` naming the offending arm, manifest field or key when a
    panel is malformed, an arm is not registered, a freeze, node order,
    configuration or seed lineage disagrees, or a MASE scale is not strictly
    positive. It never returns a partial result that could be read as a verdict.
    """
    resolved_horizons = _require_horizons(horizons)
    resolved_seeds = _require_seeds(expected_seeds)
    _require_comparator_panels(arm1=arm1, comparator=comparator, expected_seeds=resolved_seeds)
    _require_comparison_identity(arm1, comparator)

    denominators = _require_reference(mase_reference)
    required_by_horizon = _require_required_origins(
        required_origins, horizons=resolved_horizons,
    )

    rows: list[PairComparison] = []
    for case in CASES:
        for horizon in resolved_horizons:
            rows.append(
                _pair_comparison(
                    case=case,
                    horizon=horizon,
                    comparator_arm=comparator.arm,
                    model_frame=_cell_frame(arm1.panel, arm="arm1", case=case, horizon=horizon),
                    comparator_frame=_cell_frame(
                        comparator.panel, arm=comparator.arm, case=case, horizon=horizon,
                    ),
                    required=required_by_horizon[horizon],
                    denominators=denominators,
                )
            )
    return tuple(rows)


def comparison_records(rows: Sequence[PairComparison]) -> list[dict[str, object]]:
    """The JSON-ready record for each comparison, carrying no verdict field.

    Every record names its own ``case`` and ``horizon`` (nothing is pooled), the
    pair's ``model_id``/``control_id``, both sides' pair-bound adjusted MASE
    statistics, the ``comparator - Arm 1`` deltas, the GW record bound to those
    same keys, and the fixed :data:`_COMPARATOR_GATE` token. No key holds
    ``pass`` or ``fail``: PR-8.1 registers no gate for Arm 2 or Arm 3.
    """
    records: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, PairComparison):
            raise ValueError(f"expected a PairComparison; got {type(row).__name__}")
        report = row.report
        records.append(
            {
                "case": row.case,
                "horizon": row.horizon,
                "comparator_arm": row.comparator_arm,
                "model_id": report.model_id,
                "control_id": report.benchmark_id,
                "arm1_adjusted_mase_median": report.model_mase_median,
                "comparator_adjusted_mase_median": report.benchmark_mase_median,
                "arm1_adjusted_mase_mean": report.model_mase_mean,
                "comparator_adjusted_mase_mean": report.benchmark_mase_mean,
                "adjusted_mase_delta_median": row.adjusted_mase_delta_median,
                "adjusted_mase_delta_mean": row.adjusted_mase_delta_mean,
                "gw_statistic": row.gw.signed_statistic,
                "gw_p_value": row.gw.p_value,
                "gw_status": row.gw.status,
                "gw_direction": row.gw.verdict,
                "n_eff": row.gw.n_eff,
                "arm1_rows": report.model_covered,
                "comparator_rows": report.benchmark_covered,
                "paired_origins": report.paired_observations,
                "gate": _COMPARATOR_GATE,
            }
        )
    return records


def _require_comparator_panels(
    *, arm1: ArmPanel, comparator: ArmPanel, expected_seeds: tuple[int, ...],
) -> None:
    """Both panels, checked with the same per-panel rules as the Arm 1/4/5 trio.

    :func:`_require_arm_panels` hard-codes the Arm 1/4/5 slots, so the same four
    per-panel checks (identity, manifest, node order, seed lineage) are applied
    here to the pair rather than widening that function.
    """
    if not isinstance(arm1, ArmPanel):
        raise ValueError(f"arm1: expected an ArmPanel; got {type(arm1).__name__}")
    if not isinstance(comparator, ArmPanel):
        raise ValueError(f"comparator: expected an ArmPanel; got {type(comparator).__name__}")
    if arm1.arm != "arm1":
        raise ValueError(
            f"the ArmPanel supplied as arm1 declares arm {arm1.arm!r}; the model slot is Arm 1 "
            "and the declared arm must agree"
        )
    if comparator.arm not in COMPARATOR_ARMS:
        raise ValueError(
            f"the comparator declares arm {comparator.arm!r}; the registered comparator arms "
            f"are {COMPARATOR_ARMS}"
        )
    for candidate in (arm1, comparator):
        arm = candidate.arm
        _require_panel_identity(candidate.panel, arm=arm)
        _require_manifest(candidate.manifest, arm=arm, panel=candidate.panel)
        _require_node_ids(candidate.node_ids, arm=arm)
        _require_seed_lineage(candidate.seeds, arm=arm, expected=expected_seeds)


def _require_comparison_identity(arm1: ArmPanel, comparator: ArmPanel) -> None:
    """The one freeze, node order and per-cell configuration both arms share."""
    if comparator.node_ids != arm1.node_ids:
        raise ValueError(
            f"the {comparator.arm} panel declares a different graph node order than arm1; the "
            "two arms must run on one node order for their forecasts to be paired"
        )
    freeze = str(arm1.manifest["freeze_digest"])
    other_freeze = str(comparator.manifest["freeze_digest"])
    if freeze != other_freeze:
        raise ValueError(
            f"the two arm panels record different freezes ({freeze!r} and {other_freeze!r}); "
            "one comparison reads panels from one freeze"
        )
    configs = {
        candidate.arm: _config_ids_by_cell(candidate.panel, arm=candidate.arm)
        for candidate in (arm1, comparator)
    }
    if configs[comparator.arm] != configs["arm1"]:
        raise ValueError(
            f"the {comparator.arm} panel records per-cell config_id values "
            f"{configs[comparator.arm]}, not Arm 1's {configs['arm1']}; both arms of a "
            "comparison hold one selected configuration per (case, h)"
        )


def _cell_frame(
    panel: pd.DataFrame, *, arm: ArmName, case: str, horizon: int,
) -> pd.DataFrame:
    """One arm's rows at one ``(case, h)``, in the landed frame columns.

    A comparison excludes no graph key, so unlike :func:`_arm_scope` it takes no
    floor; the pair calculation then intersects this frame with the design's
    required origins.
    """
    hs = _integral_column(panel, "h", label=f"{arm} panel")
    mask = (
        np.asarray(panel["case"].eq(case).to_numpy(dtype=np.bool_), dtype=np.bool_)
        & (hs == horizon)
    )
    return panel.loc[mask, list(_FRAME_COLUMNS)].reset_index(drop=True)


def _pair_comparison(
    *,
    case: str,
    horizon: int,
    comparator_arm: ArmName,
    model_frame: pd.DataFrame,
    comparator_frame: pd.DataFrame,
    required: pd.DataFrame,
    denominators: Mapping[tuple[int, int], float],
) -> PairComparison:
    """Arm 1 vs one comparator at one ``(case, h)``, delegated whole to inference."""
    report = compare_arm_pair(
        model_frame,
        comparator_frame,
        model_id=ARM_MODEL_IDS["arm1"],
        control_id=ARM_MODEL_IDS[comparator_arm],
        horizon=horizon,
        mase_denominators=denominators,
        required_origins=required,
    )
    gw = _require_gw(report)
    model_median = report.model_mase_median
    comparator_median = report.benchmark_mase_median
    model_mean = report.model_mase_mean
    comparator_mean = report.benchmark_mase_mean
    return PairComparison(
        case=case,
        horizon=horizon,
        comparator_arm=comparator_arm,
        report=report,
        gw=gw,
        adjusted_mase_delta_median=(
            None if model_median is None or comparator_median is None
            else float(comparator_median - model_median)
        ),
        adjusted_mase_delta_mean=(
            None if model_mean is None or comparator_mean is None
            else float(comparator_mean - model_mean)
        ),
    )


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def _require_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    """The requested horizons, sorted, each a registered integer and unique."""
    if isinstance(horizons, (str, bytes, bytearray)):
        raise ValueError("horizons must be a sequence of integers, not a string")
    selected = tuple(horizons)
    if not selected:
        raise ValueError("horizons must name at least one horizon")
    for horizon in selected:
        if isinstance(horizon, bool) or not isinstance(horizon, int):
            raise ValueError(f"horizons must hold exact integers; got {horizon!r}")
        if horizon not in SUPPORTED_HORIZONS:
            raise ValueError(
                f"horizon {horizon} is not one of the supported {SUPPORTED_HORIZONS}"
            )
    if len(set(selected)) != len(selected):
        raise ValueError(f"horizons repeats a value: {selected}")
    return tuple(sorted(selected))


def _require_seeds(seeds: tuple[int, ...]) -> tuple[int, ...]:
    """The expected seed lineage, refusing an empty, duplicated or non-integer set."""
    if not isinstance(seeds, tuple) or not seeds:
        raise ValueError("expected_seeds must be a non-empty tuple of integers")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"expected_seeds must hold exact integers; got {seed!r}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"expected_seeds repeats a seed: {seeds}")
    return tuple(sorted(seeds))


def _require_arm_panels(
    *,
    arm1: ArmPanel,
    arm4: ArmPanel,
    arm5: ArmPanel,
    expected_seeds: tuple[int, ...],
) -> dict[ArmName, ArmPanel]:
    """Validate all three arm panels and return them in :data:`ARM_ORDER`.

    Each panel is checked against its own declared arm, its registered
    ``model_id``, the two supervision cases, one ``config_id``, its manifest
    schema and the declared node order and seed lineage. Nothing is inferred
    from whichever fields happen to be present.
    """
    supplied: dict[ArmName, ArmPanel] = {"arm1": arm1, "arm4": arm4, "arm5": arm5}
    for arm in ARM_ORDER:
        candidate = supplied[arm]
        if not isinstance(candidate, ArmPanel):
            raise ValueError(f"{arm}: expected an ArmPanel; got {type(candidate).__name__}")
        if candidate.arm != arm:
            raise ValueError(
                f"the ArmPanel supplied for {arm} declares arm {candidate.arm!r}; "
                "the arm slot and the declared arm must agree"
            )
        _require_panel_identity(candidate.panel, arm=arm)
        _require_manifest(candidate.manifest, arm=arm, panel=candidate.panel)
        _require_node_ids(candidate.node_ids, arm=arm)
        _require_seed_lineage(candidate.seeds, arm=arm, expected=expected_seeds)
    return supplied


def _config_ids_by_cell(panel: pd.DataFrame, *, arm: ArmName) -> dict[tuple[str, int], str]:
    """One non-empty ``config_id`` per ``(case, h)``, as ``6a.EXE`` writes the panel."""
    grouped: dict[tuple[object, object], tuple[str, ...]] = {}
    for key, frame in panel.groupby(["case", "h"], sort=True):
        case, horizon = cast(tuple[object, object], key)
        grouped[(case, horizon)] = tuple(sorted({str(value) for value in frame["config_id"]}))
    configs: dict[tuple[str, int], str] = {}
    bad: dict[tuple[str, int], tuple[str, ...]] = {}
    for key, values in grouped.items():
        case, horizon = key
        cell = (str(case), int(str(horizon)))
        if len(values) != 1 or not values[0].strip():
            bad[cell] = values
        else:
            configs[cell] = values[0]
    if bad:
        raise ValueError(
            f"the {arm} panel carries config_id value(s) {bad}; every (case, h) cell holds "
            "exactly one selected configuration"
        )
    return configs


def _require_panel_identity(panel: pd.DataFrame, *, arm: ArmName) -> None:
    """Refuse a panel that is not exactly this arm, model, case set and per-cell config."""
    _require_frame(panel, label=f"{arm} panel")
    _require_columns(panel, _PANEL_COLUMNS, label=f"{arm} panel")
    expected_model = ARM_MODEL_IDS[arm]
    for column, expected in (("model_id", expected_model), ("arm", arm)):
        values = sorted({str(value) for value in panel[column]})
        if values != [expected]:
            raise ValueError(
                f"the {arm} panel carries {column} value(s) {values}; the registered "
                f"identity for {arm} is {expected!r}"
            )
    case_values = sorted({str(value) for value in panel["case"]})
    if case_values != sorted(CASES):
        raise ValueError(
            f"the {arm} panel carries case value(s) {case_values}; the attribution reports "
            f"every registered supervision case {sorted(CASES)} and never selects one"
        )
    _config_ids_by_cell(panel, arm=arm)
    _require_panel_dtypes(panel, arm=arm)


def _require_panel_dtypes(panel: pd.DataFrame, *, arm: ArmName) -> None:
    """Validate the column types the whole panel must carry, before any subset."""
    label = f"{arm} panel"
    _integral_column(panel, "fold_id", label=label)
    _integral_column(panel, "h", label=label)
    _bool_column(panel, "scored", label=label)
    _real_column(panel, "target_value", label=label)
    _real_column(panel, "forecast", label=label)
    if not pd.api.types.is_datetime64_any_dtype(panel["origin"].dtype):
        raise ValueError(
            f"{label}: column 'origin' must be datetime; got dtype {panel['origin'].dtype}"
        )


def _require_manifest(
    manifest: Mapping[str, object], *, arm: ArmName, panel: pd.DataFrame,
) -> None:
    """Refuse a manifest that is not the verified test-period panel manifest."""
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{arm}: the panel manifest must be a mapping; got {type(manifest).__name__}")
    keys = frozenset(manifest.keys())
    if keys != _PANEL_MANIFEST_KEYS:
        raise ValueError(
            f"{arm}: the panel manifest needs exactly {sorted(_PANEL_MANIFEST_KEYS)}; "
            f"missing {sorted(_PANEL_MANIFEST_KEYS - keys)}, unexpected {sorted(keys - _PANEL_MANIFEST_KEYS)}"
        )
    period = manifest["period"]
    if period not in _PANEL_PERIODS:
        raise ValueError(f"{arm}: the panel manifest period must be one of {_PANEL_PERIODS}; got {period!r}")
    if period != "test":
        raise ValueError(
            f"{arm}: the panel manifest records period {period!r}; the attribution reports the "
            "OOS test-period panels and refuses a smoke or validation panel"
        )
    code_commit = manifest["code_commit"]
    if not isinstance(code_commit, str) or _COMMIT.fullmatch(code_commit) is None:
        raise ValueError(f"{arm}: the panel manifest code_commit must be a 40-character git hash")
    freeze_digest = manifest["freeze_digest"]
    if not isinstance(freeze_digest, str) or _SHA256.fullmatch(freeze_digest) is None:
        raise ValueError(f"{arm}: the panel manifest freeze_digest must be a lowercase SHA-256")
    rows = manifest["rows"]
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError(f"{arm}: the panel manifest rows must be an exact integer; got {rows!r}")
    if rows != len(panel):
        raise ValueError(
            f"{arm}: the panel manifest records {rows} row(s) but the panel holds {len(panel)}"
        )
    for key in ("panel_digest", "mask_digest", "target_digest", "mase_reference_digest"):
        value = manifest[key]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"{arm}: the panel manifest {key} must be a lowercase SHA-256")


def _require_node_ids(node_ids: tuple[str, ...], *, arm: ArmName) -> None:
    """Refuse an empty, duplicated or non-text node order."""
    if not isinstance(node_ids, tuple) or not node_ids:
        raise ValueError(f"{arm}: node_ids must be a non-empty tuple of node names")
    for node in node_ids:
        if not isinstance(node, str) or not node.strip():
            raise ValueError(f"{arm}: node_ids must hold non-empty strings; got {node!r}")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError(f"{arm}: node_ids repeats a node; the graph node order must be a permutation")


def _require_seed_lineage(seeds: tuple[int, ...], *, arm: ArmName, expected: tuple[int, ...]) -> None:
    """Refuse an incomplete, duplicated or unexpected seed lineage."""
    if not isinstance(seeds, tuple) or not seeds:
        raise ValueError(f"{arm}: seeds must be a non-empty tuple of integers")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{arm}: seeds must hold exact integers; got {seed!r}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{arm}: seeds repeats a seed: {seeds}")
    if tuple(sorted(seeds)) != expected:
        raise ValueError(
            f"{arm}: the declared seed lineage {tuple(sorted(seeds))} is not the registered "
            f"{expected}; no partial ensemble is scored"
        )


def _require_common_identity(panels: Mapping[ArmName, ArmPanel]) -> tuple[str, str]:
    """The one freeze, node order, configuration and period all three arms share."""
    freezes = {arm: str(panels[arm].manifest["freeze_digest"]) for arm in ARM_ORDER}
    if len(set(freezes.values())) != 1:
        raise ValueError(
            f"the three arm panels record different freezes {freezes}; one attribution reads "
            "panels from one freeze"
        )
    periods = {arm: str(panels[arm].manifest["period"]) for arm in ARM_ORDER}
    if len(set(periods.values())) != 1:
        raise ValueError(f"the three arm panels record different periods {periods}")

    reference_node_ids = panels["arm1"].node_ids
    for arm in ARM_ORDER[1:]:
        if panels[arm].node_ids != reference_node_ids:
            raise ValueError(
                f"the {arm} panel declares a different graph node order than arm1; the arms "
                "must run on one node order for their forecasts to be paired"
            )

    configs = {
        arm: _config_ids_by_cell(panels[arm].panel, arm=arm) for arm in ARM_ORDER
    }
    reference_configs = configs["arm1"]
    for arm in ARM_ORDER[1:]:
        if configs[arm] != reference_configs:
            raise ValueError(
                f"the {arm} panel records per-cell config_id values {configs[arm]}, not Arm 1's "
                f"{reference_configs}; Arms 4 and 5 inherit Arm 1's selected configuration and "
                "only the graph or arm changes"
            )

    reference_digests = {
        arm: str(panels[arm].manifest["mase_reference_digest"]) for arm in ARM_ORDER
    }
    if len(set(reference_digests.values())) != 1:
        raise ValueError(
            f"the three arm panels record different mase_reference_digest values "
            f"{reference_digests}; one attribution needs one matched-RW MASE scale"
        )

    return freezes["arm1"], periods["arm1"]


def _require_reference(reference: pd.DataFrame) -> dict[tuple[int, int], float]:
    """``(fold_id, h) -> scale`` from the shared matched-RW reference."""
    label = "shared MASE reference"
    _require_frame(reference, label=label)
    _require_columns(reference, _REFERENCE_COLUMNS, label=label)
    folds = _integral_column(reference, "fold_id", label=label)
    horizons = _integral_column(reference, "h", label=label)
    scales = _real_column(reference, "scale", label=label)
    result: dict[tuple[int, int], float] = {}
    for fold, horizon, raw in zip(folds, horizons, scales):
        key = (int(fold), int(horizon))
        value = float(raw)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"{label}: the scale for (fold_id, h) = {key} must be finite and strictly "
                f"positive; got {value!r}"
            )
        if key in result:
            raise ValueError(f"{label}: repeats the (fold_id, h) key {key}")
        result[key] = value
    if not result:
        raise ValueError(f"{label}: carries no scale")
    return result


def _require_reference_coverage(
    panels: Mapping[ArmName, ArmPanel],
    denominators: Mapping[tuple[int, int], float],
    *,
    horizons: tuple[int, ...],
) -> None:
    """Every scored row of every arm at a requested horizon needs a shared scale."""
    missing: set[tuple[int, int]] = set()
    for arm in ARM_ORDER:
        panel = panels[arm].panel
        folds = _integral_column(panel, "fold_id", label=f"{arm} panel")
        hs = _integral_column(panel, "h", label=f"{arm} panel")
        scored = _bool_column(panel, "scored", label=f"{arm} panel")
        unsupported = sorted(set(int(value) for value in np.unique(hs)) - set(SUPPORTED_HORIZONS))
        if unsupported:
            raise ValueError(
                f"the {arm} panel carries unsupported h value(s) {unsupported}; the registered "
                f"horizons are {SUPPORTED_HORIZONS}"
            )
        in_scope = np.isin(hs, horizons) & scored
        for fold, horizon in zip(folds[in_scope], hs[in_scope]):
            key = (int(fold), int(horizon))
            if key not in denominators:
                missing.add(key)
    if missing:
        raise ValueError(
            f"the shared MASE reference has no scale for scored (fold_id, h) key(s) "
            f"{sorted(missing)}; one matched-RW denominator is shared by every arm"
        )


def _require_required_origins(
    required_origins: pd.DataFrame, *, horizons: tuple[int, ...],
) -> dict[int, pd.DataFrame]:
    """The design's required origins, split by requested horizon."""
    label = "required_origins"
    _require_frame(required_origins, label=label)
    _require_columns(required_origins, _KEY_COLUMNS, label=label)
    if tuple(required_origins.columns) != _KEY_COLUMNS:
        extra = sorted(set(required_origins.columns) - set(_KEY_COLUMNS))
        raise ValueError(f"{label}: must carry exactly {_KEY_COLUMNS}; unexpected {extra}")
    folds = _integral_column(required_origins, "fold_id", label=label)
    hs = _integral_column(required_origins, "h", label=label)
    if not pd.api.types.is_datetime64_any_dtype(required_origins["origin"].dtype):
        raise ValueError(
            f"{label}: column 'origin' must be datetime; got dtype {required_origins['origin'].dtype}"
        )
    unsupported = sorted(set(int(value) for value in np.unique(hs)) - set(SUPPORTED_HORIZONS))
    if unsupported:
        raise ValueError(
            f"{label}: carries unsupported h value(s) {unsupported}; the registered horizons "
            f"are {SUPPORTED_HORIZONS}"
        )
    if bool(required_origins.duplicated(list(_KEY_COLUMNS)).any()):
        raise ValueError(f"{label}: repeats a (fold_id, h, origin) key")

    by_horizon: dict[int, pd.DataFrame] = {}
    for horizon in horizons:
        subset = required_origins.loc[hs == horizon].reset_index(drop=True)
        if subset.empty:
            raise ValueError(
                f"{label}: carries no origin at h={horizon}; the design does not define that "
                "cell, so it cannot be reported"
            )
        by_horizon[horizon] = subset
    return by_horizon


def _require_selected_floors(
    selected_floors: Mapping[tuple[int, str], int], *, horizons: tuple[int, ...],
) -> dict[tuple[int, str], int]:
    """The frozen df floor for every ``(horizon, case)`` cell the report covers.

    The floor is part of a graph key, so it is required input, never inferred:
    the two supervision cases may select different floors at the same
    ``(horizon, fold_id)``.
    """
    if not isinstance(selected_floors, Mapping):
        raise ValueError(
            f"selected_floors must be a mapping; got {type(selected_floors).__name__}"
        )
    resolved: dict[tuple[int, str], int] = {}
    for key, value in selected_floors.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                f"selected_floors: a key must be a (horizon, case) tuple; got {key!r}"
            )
        horizon, case = key
        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise ValueError(f"selected_floors: a horizon must be an exact integer; got {key!r}")
        if horizon not in SUPPORTED_HORIZONS:
            raise ValueError(
                f"selected_floors: horizon {horizon} is not one of the supported {SUPPORTED_HORIZONS}"
            )
        if not isinstance(case, str) or case not in CASES:
            raise ValueError(
                f"selected_floors: case {case!r} is not one of the registered {CASES}"
            )
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(
                f"selected_floors[{(horizon, case)!r}] must be a non-negative integer df floor; "
                f"got {value!r}"
            )
        resolved[(horizon, case)] = value
    missing = [(horizon, case) for horizon in horizons for case in CASES if (horizon, case) not in resolved]
    if missing:
        raise ValueError(
            f"selected_floors has no frozen df floor for {missing}; every reported "
            "(horizon, case) cell needs the floor its graph key was built with"
        )
    return resolved


def _design_graph_keys(
    required_by_horizon: Mapping[int, pd.DataFrame],
    selected_floors: Mapping[tuple[int, str], int],
) -> frozenset[GraphKey]:
    """Every ``(horizon, fold_id, floor)`` the design defines, for key validation.

    One key per case: the same ``(horizon, fold_id)`` at two different selected
    floors is two distinct graphs, so both keys exist and neither substitutes
    for the other.
    """
    keys: set[GraphKey] = set()
    for horizon, frame in required_by_horizon.items():
        folds = _integral_column(frame, "fold_id", label="required_origins")
        for case in CASES:
            floor = selected_floors[(horizon, case)]
            keys.update((int(horizon), int(fold), floor) for fold in np.unique(folds))
    return frozenset(keys)


def _require_graph_inputs(
    *,
    degenerate_keys: Iterable[GraphKey],
    changed_fractions: Mapping[GraphKey, float],
    design_keys: frozenset[GraphKey],
    requested_keys: frozenset[GraphKey],
) -> tuple[frozenset[GraphKey], frozenset[GraphKey], dict[GraphKey, float]]:
    """Validate the preflight's degenerate keys and changed-edge fractions."""
    degenerate = _require_graph_key_set(degenerate_keys, label="degenerate_keys")
    unknown_degenerate = degenerate - design_keys
    if unknown_degenerate:
        raise ValueError(
            f"degenerate_keys names key(s) the design does not define: {sorted(unknown_degenerate)}"
        )

    if not isinstance(changed_fractions, Mapping):
        raise ValueError(
            f"changed_fractions must be a mapping; got {type(changed_fractions).__name__}"
        )
    fractions: dict[GraphKey, float] = {}
    for key, value in changed_fractions.items():
        validated = _require_graph_key(key, label="changed_fractions")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"changed_fractions[{validated!r}] must be a real number; got {value!r}")
        fraction = float(value)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError(
                f"changed_fractions[{validated!r}] must be finite and within [0, 1]; got {fraction!r}"
            )
        fractions[validated] = fraction
    unknown_fractions = frozenset(fractions) - design_keys
    if unknown_fractions:
        raise ValueError(
            f"changed_fractions names key(s) the design does not define: {sorted(unknown_fractions)}"
        )
    missing_fractions = requested_keys - frozenset(fractions)
    if missing_fractions:
        raise ValueError(
            f"changed_fractions has no value for requested key(s) {sorted(missing_fractions)}; "
            "a low-change variant over a partial list is not reported"
        )

    low_change = frozenset(
        key for key in requested_keys if fractions[key] < LOW_CHANGE_THRESHOLD
    )
    return degenerate, low_change, fractions


def _require_graph_key_set(values: Iterable[GraphKey], *, label: str) -> frozenset[GraphKey]:
    """A frozenset of validated ``(horizon, fold_id, floor)`` keys."""
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(
            f"{label} must be an iterable of (horizon, fold_id, floor) tuples, not a string"
        )
    keys: set[GraphKey] = set()
    for value in values:
        keys.add(_require_graph_key(value, label=label))
    return frozenset(keys)


def _require_graph_key(value: object, *, label: str) -> GraphKey:
    """Refuse a graph key that is not three exact integers ``(horizon, fold_id, floor)``."""
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError(
            f"{label}: a graph key must be a (horizon, fold_id, floor) tuple; got {value!r}"
        )
    horizon, fold_id, floor = value
    for part in (horizon, fold_id, floor):
        if not isinstance(part, int) or isinstance(part, bool):
            raise ValueError(f"{label}: a graph key must hold exact integers; got {value!r}")
    return (horizon, fold_id, floor)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def _evaluate_variant(
    *,
    label: AttributionVariantLabel,
    excluded: frozenset[GraphKey],
    panels: Mapping[ArmName, ArmPanel],
    required_by_horizon: Mapping[int, pd.DataFrame],
    selected_floors: Mapping[tuple[int, str], int],
    denominators: Mapping[tuple[int, int], float],
    horizons: tuple[int, ...],
) -> AttributionVariant:
    """One pass of the rule, optionally dropping a set of graph keys."""
    results: list[CaseAttribution] = []
    for case in CASES:
        for horizon in horizons:
            floor = selected_floors[(horizon, case)]
            required = _variant_required_origins(
                required_by_horizon[horizon], horizon=horizon, floor=floor, excluded=excluded,
            )
            scopes = {
                arm: _arm_scope(
                    panels[arm].panel, arm=arm, case=case, horizon=horizon,
                    floor=floor, excluded=excluded,
                )
                for arm in ARM_ORDER
            }
            members = tuple(scopes[arm][1] for arm in ARM_ORDER)
            if required.empty:
                no_origins_gate: GateStatus | None = (
                    "not_established" if horizon == GATING_HORIZON else None
                )
                results.append(
                    CaseAttribution(
                        case=case,
                        horizon=horizon,
                        members=members,
                        pairs=(),
                        gate=no_origins_gate,
                        gate_reasons=("no_required_origins",),
                    )
                )
                continue
            pairs = tuple(
                _pair_attribution(
                    case=case,
                    horizon=horizon,
                    control_arm=control,
                    model_frame=scopes["arm1"][0],
                    control_frame=scopes[control][0],
                    required=required,
                    denominators=denominators,
                )
                for control in CONTROL_ARMS
            )
            gate, gate_reasons = _gate_for_pairs(pairs, horizon=horizon)
            results.append(
                CaseAttribution(
                    case=case,
                    horizon=horizon,
                    members=members,
                    pairs=pairs,
                    gate=gate,
                    gate_reasons=gate_reasons,
                )
            )
    return AttributionVariant(
        label=label, excluded_keys=tuple(sorted(excluded)), cases=tuple(results),
    )


def _variant_required_origins(
    required: pd.DataFrame, *, horizon: int, floor: int, excluded: frozenset[GraphKey],
) -> pd.DataFrame:
    """The design's origins at one horizon, minus any excluded graph key's fold.

    Only this case's selected floor is matched: a key for another case's floor
    names a different graph and must not drop this case's origins.
    """
    if not excluded:
        return required
    folds = _integral_column(required, "fold_id", label="required_origins")
    keep = np.asarray(
        [(horizon, int(fold), floor) not in excluded for fold in folds], dtype=np.bool_,
    )
    return required.loc[keep].reset_index(drop=True)


def _arm_scope(
    panel: pd.DataFrame, *, arm: ArmName, case: str, horizon: int, floor: int,
    excluded: frozenset[GraphKey],
) -> tuple[pd.DataFrame, ArmCoverage]:
    """One arm's frame and coverage at one ``(case, h)``, with declared exclusions."""
    folds = _integral_column(panel, "fold_id", label=f"{arm} panel")
    hs = _integral_column(panel, "h", label=f"{arm} panel")
    scored = _bool_column(panel, "scored", label=f"{arm} panel")
    mask = np.asarray(panel["case"].eq(case).to_numpy(dtype=np.bool_), dtype=np.bool_) & (hs == horizon)
    if excluded:
        mask = mask & np.asarray(
            [(horizon, int(fold), floor) not in excluded for fold in folds], dtype=np.bool_,
        )
    scope = panel.loc[mask, list(_FRAME_COLUMNS)].reset_index(drop=True)
    scope_scored = int(np.count_nonzero(scored[mask]))
    coverage = ArmCoverage(
        arm=arm,
        rows=len(scope),
        scored=scope_scored,
        excluded=len(scope) - scope_scored,
    )
    return scope, coverage


def _pair_attribution(
    *,
    case: str,
    horizon: int,
    control_arm: ControlArm,
    model_frame: pd.DataFrame,
    control_frame: pd.DataFrame,
    required: pd.DataFrame,
    denominators: Mapping[tuple[int, int], float],
) -> PairAttribution:
    """Arm 1 vs one control, delegated whole to the landed pair calculation."""
    report = compare_arm_pair(
        model_frame,
        control_frame,
        model_id=ARM_MODEL_IDS["arm1"],
        control_id=ARM_MODEL_IDS[control_arm],
        horizon=horizon,
        mase_denominators=denominators,
        required_origins=required,
    )
    gw = _require_gw(report)
    model_median = report.model_mase_median
    control_median = report.benchmark_mase_median
    model_mean = report.model_mase_mean
    control_mean = report.benchmark_mase_mean
    return PairAttribution(
        case=case,
        horizon=horizon,
        model_arm="arm1",
        control_arm=control_arm,
        report=report,
        gw=gw,
        adjusted_mase_delta_median=(
            None if model_median is None or control_median is None
            else float(control_median - model_median)
        ),
        adjusted_mase_delta_mean=(
            None if model_mean is None or control_mean is None
            else float(control_mean - model_mean)
        ),
        gate_reasons=_pair_gate_reasons(report, gw),
    )


def _require_gw(report: PairReport) -> TestStatistic:
    """The pair's one GW record, bound to this pair's keys and the landed settings."""
    records = tuple(record for record in report.statistics if record.statistic == "giacomini_white")
    if len(records) != 1 or len(report.statistics) != 1:
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: the "
            "arm-pair contrast must carry exactly one Giacomini-White record and no supplementary "
            "statistic"
        )
    gw = records[0]
    if (
        gw.model_id != report.model_id
        or gw.benchmark_id != report.benchmark_id
        or gw.horizon != report.horizon
    ):
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: the GW "
            "record names a different pair or horizon"
        )
    if gw.n_obs != report.paired_observations:
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: GW was "
            f"estimated on {gw.n_obs} observation(s) but the pair carries "
            f"{report.paired_observations}; the metric and the test must share one sample"
        )
    if gw.alpha != ALPHA:
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: the GW "
            f"alpha {gw.alpha!r} is not the registered {ALPHA!r}"
        )
    if gw.reference != "fixed_b_two_sided" or gw.loss != "squared_error":
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: the GW "
            "record does not carry the landed fixed-b two-sided reference on squared loss"
        )
    if gw.status == "estimable" and (gw.signed_statistic is None or gw.p_value is None):
        raise ValueError(
            f"model {report.model_id!r} vs {report.benchmark_id!r} at h={report.horizon}: an "
            "estimable GW record must carry both a signed statistic and a p-value"
        )
    return gw


def _pair_gate_reasons(report: PairReport, gw: TestStatistic) -> tuple[str, ...]:
    """The #225 pair reasons, applied to Arm 1 as the model and the control as benchmark."""
    reasons: list[str] = []
    model_median = report.model_mase_median
    control_median = report.benchmark_mase_median
    if model_median is None or control_median is None:
        reasons.append("mase_unavailable")
    elif not model_median < control_median:
        reasons.append("no_mase_improvement")
    if gw.status != "estimable":
        reasons.append("gw_not_estimable")
    elif gw.verdict == "loss":
        reasons.append("gw_loss")
    elif gw.verdict != "win":
        reasons.append("gw_inconclusive")
    if report.paired_observations == 0:
        reasons.append("zero_overlap")
    return tuple(reasons)


def _gate_for_pairs(
    pairs: tuple[PairAttribution, ...], *, horizon: int,
) -> tuple[GateStatus | None, tuple[str, ...]]:
    """The per-case h=6 conjunction over both controls, with #225's precedence."""
    if horizon != GATING_HORIZON:
        return None, ()
    if len(pairs) != len(CONTROL_ARMS):
        raise ValueError(
            f"h={horizon}: the attribution gate needs both contrasts; got {len(pairs)}"
        )
    failing = False
    blocked = False
    tokens: list[str] = []
    for pair in pairs:
        for reason in pair.gate_reasons:
            tokens.append(f"{pair.control_arm}:{reason}")
            if reason in _FAILING_PAIR_REASONS:
                failing = True
            else:
                blocked = True
    if failing:
        status: GateStatus = "fail"
    elif blocked:
        status = "not_established"
    else:
        status = "pass"
    return status, tuple(tokens)


# --------------------------------------------------------------------------- #
# Column helpers
# --------------------------------------------------------------------------- #


def _require_frame(frame: object, *, label: str) -> None:
    """Refuse anything that is not a DataFrame."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{label} must be a DataFrame; got {type(frame).__name__}")


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], *, label: str) -> None:
    """Refuse a frame missing a column this module reads."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label}: missing column(s) {missing}; expected {tuple(columns)}")


def _integral_column(frame: pd.DataFrame, column: str, *, label: str) -> NDArray[np.int64]:
    """A key column that is integral, non-null and finite, as ``int64``.

    Schema validation only, mirroring ``inference``'s own guard; a silent float
    cast would truncate ``0.9`` to ``0`` and quietly move a key.
    """
    series = frame[column]
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype) or not (
        pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
    ):
        raise ValueError(f"{label}: column {column!r} must hold integers; got dtype {dtype}")
    if bool(series.isna().any()):
        raise ValueError(f"{label}: column {column!r} has null value(s)")
    values = series.to_numpy(dtype=np.float64)
    if not bool(np.isfinite(values).all()):
        raise ValueError(f"{label}: column {column!r} has non-finite value(s)")
    rounded = np.rint(values)
    if not bool(np.array_equal(values, rounded)):
        raise ValueError(f"{label}: column {column!r} has non-integral value(s)")
    integral: NDArray[np.int64] = rounded.astype(np.int64)
    return integral


def _real_column(frame: pd.DataFrame, column: str, *, label: str) -> NDArray[np.float64]:
    """A numeric column that is not boolean and holds no infinity."""
    series = frame[column]
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype) or not (
        pd.api.types.is_float_dtype(dtype) or pd.api.types.is_integer_dtype(dtype)
    ):
        raise ValueError(f"{label}: column {column!r} must be numeric; got dtype {dtype}")
    values = series.to_numpy(dtype=np.float64)
    if bool(np.isinf(values).any()):
        raise ValueError(f"{label}: column {column!r} holds an infinite value")
    return values


def _bool_column(frame: pd.DataFrame, column: str, *, label: str) -> NDArray[np.bool_]:
    """A non-null boolean mask column."""
    series = frame[column]
    if not pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{label}: column {column!r} must be boolean; got dtype {series.dtype}")
    if bool(series.isna().any()):
        raise ValueError(f"{label}: column {column!r} has null value(s)")
    mask: NDArray[np.bool_] = series.to_numpy(dtype=np.bool_)
    return mask


def _key_token(key: GraphKey) -> str:
    """``h<horizon>/fold<fold_id>/floor<floor>`` for a provenance string."""
    return f"h{key[0]}/fold{key[1]}/floor{key[2]}"
