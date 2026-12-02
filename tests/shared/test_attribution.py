"""Task 6b.2.4 / #87: read-only Arm 1 vs Arm 4 / Arm 5 attribution, on fake panels.

The fixtures here are synthetic panels in the persisted ``PANEL_COLUMNS`` shape:
no fit, no file, no GPU. They exercise the rule, the coverage bookkeeping, the
GW-only contrast, the h=6 conjunction and the descriptive sensitivity variants.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from abacus_core import attribution, inference

_FOLDS: tuple[int, ...] = (0, 1, 2)
_FOLD_STARTS: dict[int, str] = {0: "2014-01-01", 1: "2015-01-01", 2: "2016-01-01"}
_ORIGINS_PER_FOLD = 12
_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
_NODES: tuple[str, ...] = ("cpi", "food", "energy")
#: Two supervision cases can select different frozen df floors at one (h, fold).
_FLOORS: dict[str, int] = {"cpi_only": 30, "forecast_all": 20}
_FREEZE = "f" * 64
_CONFIG = "cfg-1"
_PANEL_COLUMNS = (
    "model_id", "case", "arm", "config_id", "fold_id", "h", "origin",
    "target_value", "forecast", "scored",
)


def _base(horizon: int) -> pd.DataFrame:
    """The design's rows at one horizon: three folds of twelve month-start origins."""
    blocks = [
        pd.DataFrame({
            "fold_id": fold,
            "h": horizon,
            "origin": pd.date_range(_FOLD_STARTS[fold], periods=_ORIGINS_PER_FOLD, freq="MS"),
        })
        for fold in _FOLDS
    ]
    base = pd.concat(blocks, ignore_index=True)
    base["target_value"] = 2.0 + 0.05 * np.arange(len(base), dtype=np.float64)
    return base


def _errors(horizon: int) -> np.ndarray:
    """One deterministic error draw per row, shared by every arm of a horizon.

    h=12 uses a slow deterministic wave rather than an i.i.d. draw: with only 36
    rows, the HAC's eleven untapered overlap lags can cancel an i.i.d. sample's
    long-run variance and make the record ``not_estimable``, which would test the
    estimability guard instead of the descriptive rule. A smooth series keeps the
    differential positively autocorrelated, so the record is estimable and the
    test can assert PR-15.5's descriptive status. Every other horizon keeps the
    i.i.d. draw the h=6 conjunction needs.
    """
    length = len(_FOLDS) * _ORIGINS_PER_FOLD
    if horizon in inference.DESCRIPTIVE_HORIZONS:
        positions = np.arange(length, dtype=np.float64)
        return 1.0 + 0.5 * np.sin(positions / 20.0)
    generator = np.random.default_rng(7 + horizon)
    return np.asarray(generator.normal(0.0, 1.0, length), dtype=np.float64)


def _panel(
    arm: str,
    *,
    horizons: tuple[int, ...],
    arm1_scale: dict[str, float],
    unscored: dict[str, frozenset[tuple[str, int, int]]],
    constant_errors: bool,
    config_ids: dict[tuple[str, int], str] | None = None,
    arm1_noise: float = 0.0,
) -> pd.DataFrame:
    """One arm's panel rows for every supervision case and requested horizon."""
    skipped = unscored.get(arm, frozenset())
    rows: list[dict[str, object]] = []
    for case in attribution.CASES:
        for horizon in horizons:
            base = _base(horizon)
            errors = _errors(horizon)
            noise = np.random.default_rng(123).normal(0.0, 1.0, len(base))
            for position, (fold, origin, target) in enumerate(
                zip(base["fold_id"], base["origin"], base["target_value"]),
            ):
                if constant_errors:
                    error = 0.1 if arm == "arm1" else 1.0
                elif arm == "arm1":
                    error = arm1_scale[case] * float(errors[position]) + arm1_noise * float(noise[position])
                else:
                    error = float(errors[position])
                rows.append({
                    "model_id": attribution.ARM_MODEL_IDS[arm],
                    "case": case,
                    "arm": arm,
                    "config_id": (config_ids or {}).get((case, horizon), _CONFIG),
                    "fold_id": int(fold),
                    "h": horizon,
                    "origin": origin,
                    "target_value": float(target),
                    "forecast": float(target) + error,
                    "scored": (case, horizon, position) not in skipped,
                })
    return pd.DataFrame(rows, columns=list(_PANEL_COLUMNS))


def _manifest(panel: pd.DataFrame, *, freeze: str, period: str = "test") -> dict[str, object]:
    """A manifest in the shape ``model.artefacts.read_panel`` validates."""
    return {
        "period": period,
        "code_commit": "c" * 40,
        "freeze_digest": freeze,
        "rows": len(panel),
        "panel_digest": "a" * 64,
        "mask_digest": "b" * 64,
        "target_digest": "d" * 64,
        "mase_reference_digest": "e" * 64,
    }


def _reference(horizons: tuple[int, ...], *, scale: float = 1.0) -> pd.DataFrame:
    """The shared matched-RW denominator: one positive scale per (fold_id, h)."""
    rows = [{"fold_id": fold, "h": horizon, "scale": scale} for horizon in horizons for fold in _FOLDS]
    return pd.DataFrame(rows, columns=["fold_id", "h", "scale"])


def _build(
    *,
    horizons: tuple[int, ...] = (1, 3, 6, 12),
    arm1_scale: float = 0.2,
    case_arm1_scale: dict[str, float] | None = None,
    unscored: dict[str, frozenset[tuple[str, int, int]]] | None = None,
    freezes: dict[str, str] | None = None,
    seeds: dict[str, tuple[int, ...]] | None = None,
    node_ids: dict[str, tuple[str, ...]] | None = None,
    reference: pd.DataFrame | None = None,
    degenerate: tuple[tuple[int, int, int], ...] = (),
    fractions: dict[tuple[int, int, int], float] | None = None,
    period: str = "test",
    constant_errors: bool = False,
    config_ids: dict[str, dict[tuple[str, int], str]] | None = None,
    arm1_noise: float = 0.0,
) -> dict[str, object]:
    """``evaluate_attribution``'s keyword arguments, with Arm 1 the better arm."""
    scales = {case: arm1_scale for case in attribution.CASES}
    scales.update(case_arm1_scale or {})
    unscored = unscored or {}
    panels = {
        arm: _panel(
            arm, horizons=horizons, arm1_scale=scales, unscored=unscored,
            constant_errors=constant_errors,
            config_ids=(config_ids or {}).get(arm),
            arm1_noise=arm1_noise,
        )
        for arm in attribution.ARM_ORDER
    }
    arm_panels = {
        arm: attribution.ArmPanel(
            arm=arm,
            panel=panels[arm],
            manifest=_manifest(panels[arm], freeze=(freezes or {}).get(arm, _FREEZE), period=period),
            node_ids=(node_ids or {}).get(arm, _NODES),
            seeds=(seeds or {}).get(arm, _SEEDS),
        )
        for arm in attribution.ARM_ORDER
    }
    design = pd.concat([_base(horizon) for horizon in horizons], ignore_index=True)
    return {
        "arm1": arm_panels["arm1"],
        "arm4": arm_panels["arm4"],
        "arm5": arm_panels["arm5"],
        "mase_reference": reference if reference is not None else _reference(horizons),
        "required_origins": design.loc[:, ["fold_id", "h", "origin"]],
        "selected_floors": {
            (horizon, case): _FLOORS[case]
            for horizon in horizons
            for case in attribution.CASES
        },
        "degenerate_keys": degenerate,
        "changed_fractions": (
            fractions if fractions is not None
            else {
                (horizon, fold, _FLOORS[case]): 0.9
                for horizon in horizons
                for fold in _FOLDS
                for case in attribution.CASES
            }
        ),
        "horizons": horizons,
    }


def _case(variant: attribution.AttributionVariant, case: str, horizon: int) -> attribution.CaseAttribution:
    """The one case entry for ``(case, horizon)``, refusing an ambiguous fixture."""
    matches = [
        entry for entry in variant.cases
        if entry.case == case and entry.horizon == horizon
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one entry for {case!r} at h={horizon}; got {len(matches)}")
    return matches[0]


def _pair(entry: attribution.CaseAttribution, control: str) -> attribution.PairAttribution:
    """The one contrast against ``control``."""
    matches = [pair for pair in entry.pairs if pair.control_arm == control]
    if len(matches) != 1:
        raise AssertionError(f"expected one {control} contrast; got {len(matches)}")
    return matches[0]


def _comparison(
    rows: tuple[attribution.PairComparison, ...], case: str, horizon: int,
) -> attribution.PairComparison:
    """The one comparison for ``(case, horizon)``, refusing an ambiguous fixture."""
    matches = [row for row in rows if row.case == case and row.horizon == horizon]
    if len(matches) != 1:
        raise AssertionError(f"expected one comparison for {case!r} at h={horizon}; got {len(matches)}")
    return matches[0]


def _comparison_build(
    *,
    comparator_arm: str = "arm2",
    horizons: tuple[int, ...] = (1, 3, 6, 12),
    arm1_scale: float = 0.2,
    case_arm1_scale: dict[str, float] | None = None,
    unscored: dict[str, frozenset[tuple[str, int, int]]] | None = None,
    freezes: dict[str, str] | None = None,
    seeds: dict[str, tuple[int, ...]] | None = None,
    node_ids: dict[str, tuple[str, ...]] | None = None,
    reference: pd.DataFrame | None = None,
    arm1_noise: float = 0.0,
) -> dict[str, object]:
    """``compare_arm_pair_panels``'s keyword arguments, with Arm 1 the better arm."""
    scales = {case: arm1_scale for case in attribution.CASES}
    scales.update(case_arm1_scale or {})
    unscored = unscored or {}
    panels = {
        arm: _panel(
            arm, horizons=horizons, arm1_scale=scales, unscored=unscored,
            constant_errors=False, arm1_noise=arm1_noise,
        )
        for arm in ("arm1", comparator_arm)
    }
    arm_panels = {
        arm: attribution.ArmPanel(
            arm=arm,
            panel=panels[arm],
            manifest=_manifest(panels[arm], freeze=(freezes or {}).get(arm, _FREEZE)),
            node_ids=(node_ids or {}).get(arm, _NODES),
            seeds=(seeds or {}).get(arm, _SEEDS),
        )
        for arm in ("arm1", comparator_arm)
    }
    design = pd.concat([_base(horizon) for horizon in horizons], ignore_index=True)
    return {
        "arm1": arm_panels["arm1"],
        "comparator": arm_panels[comparator_arm],
        "mase_reference": reference if reference is not None else _reference(horizons),
        "required_origins": design.loc[:, ["fold_id", "h", "origin"]],
        "horizons": horizons,
    }


class AttributionComparatorTests(unittest.TestCase):
    """Arm 1 vs Arm 2 / Arm 3: descriptive facts, no gate (D-113)."""

    #: The Arm 1/4/5 report's own serialisation, captured before this comparison
    #: was added. It must never move: PR-8.1 registers no change to that rule.
    ARM145_DIGEST = "408a0a60437f501c148f10a60f52a74319654c2fac7fea54ec749eb2e30e939a"
    COMPARATOR_GATE = (
        "none: PR-8.1 registers no gate for arm2 or arm3; this comparison is descriptive"
    )

    def test_arm1_arm4_arm5_report_is_byte_identical(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        payload = json.dumps(
            dataclasses.asdict(report), sort_keys=True, separators=(",", ":"), default=str,
        )
        self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), self.ARM145_DIGEST)

    def test_pair_specific_coverage_uses_each_pairs_own_intersection(self) -> None:
        unscored = {
            "arm1": frozenset({("cpi_only", 6, 20)}),
            "arm2": frozenset(("cpi_only", 6, position) for position in range(4)),
        }
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(unscored=unscored),
        )
        entry = _comparison(rows, "cpi_only", 6)
        report = entry.report
        total = len(_FOLDS) * _ORIGINS_PER_FOLD
        self.assertEqual(report.required_origins, total)
        self.assertEqual(report.missing_model_keys, 1)
        self.assertEqual(report.missing_benchmark_keys, 4)
        self.assertEqual(report.model_covered, total - 1)
        self.assertEqual(report.benchmark_covered, total - 4)
        self.assertEqual(report.paired_observations, total - 5)
        record = attribution.comparison_records([entry])[0]
        self.assertEqual(record["paired_origins"], total - 5)
        self.assertEqual(record["arm1_rows"], total - 1)
        self.assertEqual(record["comparator_rows"], total - 4)

    def test_delta_sign_is_comparator_minus_arm1_both_ways(self) -> None:
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(case_arm1_scale={"forecast_all": 5.0}),
        )
        better = _comparison(rows, "cpi_only", 6)
        worse = _comparison(rows, "forecast_all", 6)
        self.assertIsNotNone(better.adjusted_mase_delta_median)
        self.assertIsNotNone(worse.adjusted_mase_delta_median)
        assert better.adjusted_mase_delta_median is not None
        assert worse.adjusted_mase_delta_median is not None
        self.assertGreater(better.adjusted_mase_delta_median, 0.0)
        self.assertLess(worse.adjusted_mase_delta_median, 0.0)
        assert better.report.model_mase_median is not None
        assert better.report.benchmark_mase_median is not None
        self.assertLess(
            better.report.model_mase_median, better.report.benchmark_mase_median,
        )
        assert worse.report.model_mase_median is not None
        assert worse.report.benchmark_mase_median is not None
        self.assertGreater(
            worse.report.model_mase_median, worse.report.benchmark_mase_median,
        )

    def test_gw_record_is_bound_to_the_same_keys(self) -> None:
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(),
        )
        records = attribution.comparison_records(rows)
        self.assertEqual(len(records), len(rows))
        for row, record in zip(rows, records):
            report = row.report
            self.assertRegex(report.sample_id, r"^[0-9a-f]{64}$")
            self.assertEqual(row.gw.model_id, report.model_id)
            self.assertEqual(row.gw.benchmark_id, report.benchmark_id)
            self.assertEqual(row.gw.horizon, report.horizon)
            self.assertEqual(row.gw.horizon, row.horizon)
            self.assertEqual(row.gw.n_obs, report.paired_observations)
            self.assertEqual(row.gw.n_eff, record["n_eff"])
            self.assertEqual(record["model_id"], report.model_id)
            self.assertEqual(record["control_id"], report.benchmark_id)
            self.assertEqual(record["horizon"], report.horizon)
            self.assertEqual(record["case"], row.case)
            self.assertEqual(record["gw_statistic"], row.gw.signed_statistic)
            self.assertEqual(record["gw_p_value"], row.gw.p_value)
            self.assertEqual(record["gw_status"], row.gw.status)
            self.assertEqual(record["gw_direction"], row.gw.verdict)
            self.assertEqual(record["paired_origins"], report.paired_observations)
            self.assertEqual(
                record["adjusted_mase_delta_median"], row.adjusted_mase_delta_median,
            )

    def test_malformed_panel_schema_is_rejected(self) -> None:
        kwargs = _comparison_build()
        comparator = kwargs["comparator"]
        assert isinstance(comparator, attribution.ArmPanel)
        kwargs["comparator"] = dataclasses.replace(
            comparator, panel=comparator.panel.drop(columns=["scored"]),
        )
        with self.assertRaisesRegex(ValueError, "scored"):
            attribution.compare_arm_pair_panels(**kwargs)

    def test_arm1_is_not_a_registered_comparator(self) -> None:
        kwargs = _comparison_build()
        comparator = kwargs["comparator"]
        assert isinstance(comparator, attribution.ArmPanel)
        kwargs["comparator"] = dataclasses.replace(comparator, arm="arm1")
        with self.assertRaisesRegex(ValueError, "registered comparator arms"):
            attribution.compare_arm_pair_panels(**kwargs)

    def test_wrong_freeze_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "different freezes"):
            attribution.compare_arm_pair_panels(
                **_comparison_build(freezes={"arm2": "a" * 64}),
            )

    def test_non_positive_mase_scale_is_rejected(self) -> None:
        reference = _reference((1, 3, 6, 12))
        reference.loc[0, "scale"] = 0.0
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            attribution.compare_arm_pair_panels(
                **_comparison_build(reference=reference),
            )

    def test_incomplete_seed_ensemble_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "seed lineage"):
            attribution.compare_arm_pair_panels(
                **_comparison_build(seeds={"arm2": (0, 1, 2)}),
            )

    def test_wrong_node_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "node order"):
            attribution.compare_arm_pair_panels(
                **_comparison_build(node_ids={"arm2": ("energy", "food", "cpi")}),
            )

    def test_records_carry_no_verdict(self) -> None:
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(),
        )
        for record in attribution.comparison_records(rows):
            for key, value in record.items():
                self.assertNotIn(key, {"pass", "fail"})
                self.assertNotEqual(value, "pass")
                self.assertNotEqual(value, "fail")
                if isinstance(value, str):
                    self.assertNotIn(value, {"pass", "fail"})
            self.assertEqual(record["gate"], self.COMPARATOR_GATE)

    def test_both_cases_and_all_four_horizons_without_pooling(self) -> None:
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(),
        )
        records = attribution.comparison_records(rows)
        self.assertEqual(len(records), len(attribution.CASES) * len(inference.SUPPORTED_HORIZONS))
        cells = {(record["case"], record["horizon"]) for record in records}
        self.assertEqual(
            cells,
            {
                (case, horizon)
                for case in attribution.CASES
                for horizon in inference.SUPPORTED_HORIZONS
            },
        )
        self.assertEqual(len(cells), len(records))
        for row, record in zip(rows, records):
            self.assertEqual((record["case"], record["horizon"]), (row.case, row.horizon))

    def test_h12_is_present_and_descriptive(self) -> None:
        rows = attribution.compare_arm_pair_panels(
            **_comparison_build(),
        )
        records = attribution.comparison_records(rows)
        at_h12 = [record for record in records if record["horizon"] == 12]
        self.assertEqual(len(at_h12), len(attribution.CASES))
        for row in rows:
            if row.horizon == 12:
                self.assertEqual(row.gw.verdict, "descriptive")
        for record in records:
            self.assertEqual(record["gate"], self.COMPARATOR_GATE)

    def test_select_comparator_arms_keeps_registration_order(self) -> None:
        self.assertEqual(
            attribution.select_comparator_arms({"arm2": True, "arm3": True}),
            ("arm2", "arm3"),
        )
        self.assertEqual(
            attribution.select_comparator_arms({"arm3": True, "arm2": True}),
            ("arm2", "arm3"),
        )

    def test_select_comparator_arms_skips_a_missing_panel(self) -> None:
        self.assertEqual(attribution.select_comparator_arms({"arm2": False, "arm3": True}), ("arm3",))
        self.assertEqual(attribution.select_comparator_arms({"arm3": True}), ("arm3",))

    def test_select_comparator_arms_refuses_an_empty_selection(self) -> None:
        with self.assertRaisesRegex(ValueError, "no comparator panel"):
            attribution.select_comparator_arms({"arm2": False, "arm3": False})
        with self.assertRaisesRegex(ValueError, "no comparator panel"):
            attribution.select_comparator_arms({})

    def test_select_comparator_arms_refuses_an_unknown_arm(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown comparator arm"):
            attribution.select_comparator_arms({"arm4": True, "arm2": True})

    def test_arm2_and_arm3_both_work_and_records_are_json_serialisable(self) -> None:
        for comparator_arm in attribution.COMPARATOR_ARMS:
            rows = attribution.compare_arm_pair_panels(
                **_comparison_build(comparator_arm=comparator_arm),
            )
            records = attribution.comparison_records(rows)
            self.assertEqual(len(records), 8)
            for record in records:
                self.assertEqual(record["comparator_arm"], comparator_arm)
                self.assertEqual(
                    record["control_id"], attribution.ARM_MODEL_IDS[comparator_arm],
                )
                self.assertEqual(record["model_id"], attribution.ARM_MODEL_IDS["arm1"])
            self.assertIn(comparator_arm, json.dumps(records))


class AttributionGateTests(unittest.TestCase):
    def test_both_strict_wins_pass_per_case_at_h6(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        for case in attribution.CASES:
            entry = _case(report.headline, case, 6)
            self.assertEqual(entry.gate, "pass")
            self.assertEqual(entry.gate_reasons, ())
            self.assertEqual(len(entry.pairs), 2)
            self.assertEqual({pair.control_arm for pair in entry.pairs}, {"arm4", "arm5"})
            for pair in entry.pairs:
                self.assertEqual(pair.gate_reasons, ())
                self.assertEqual(pair.gw.status, "estimable")
                self.assertEqual(pair.gw.verdict, "win")
                self.assertIsNotNone(pair.gw.signed_statistic)
                self.assertIsNotNone(pair.gw.p_value)
                assert pair.gw.signed_statistic is not None and pair.gw.p_value is not None
                self.assertLess(pair.gw.signed_statistic, 0.0)
                self.assertLessEqual(pair.gw.p_value, inference.ALPHA)

    def test_sign_is_control_minus_arm1_and_negative_z_favours_arm1(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        entry = _case(report.headline, "cpi_only", 6)
        for pair in entry.pairs:
            self.assertGreater(pair.adjusted_mase_delta_median, 0.0)
            self.assertGreater(pair.adjusted_mase_delta_mean, 0.0)
            assert pair.gw.signed_statistic is not None
            self.assertLess(pair.gw.signed_statistic, 0.0)
            self.assertLess(pair.report.model_mase_median, pair.report.benchmark_mase_median)

    def test_sign_reverses_when_arm1_is_worse(self) -> None:
        report = attribution.evaluate_attribution(
            **_build(case_arm1_scale={case: 5.0 for case in attribution.CASES}),
        )
        entry = _case(report.headline, "cpi_only", 6)
        for pair in entry.pairs:
            self.assertLess(pair.adjusted_mase_delta_median, 0.0)
            assert pair.gw.signed_statistic is not None
            self.assertGreater(pair.gw.signed_statistic, 0.0)
            self.assertEqual(pair.gw.verdict, "loss")

    def test_significant_loss_fails(self) -> None:
        report = attribution.evaluate_attribution(
            **_build(case_arm1_scale={case: 5.0 for case in attribution.CASES}),
        )
        for case in attribution.CASES:
            entry = _case(report.headline, case, 6)
            self.assertEqual(entry.gate, "fail")
            self.assertIn("arm4:gw_loss", entry.gate_reasons)
            self.assertIn("arm5:gw_loss", entry.gate_reasons)

    def test_a_tie_fails(self) -> None:
        report = attribution.evaluate_attribution(**_build(arm1_scale=1.0))
        entry = _case(report.headline, "cpi_only", 6)
        self.assertEqual(entry.gate, "fail")
        for pair in entry.pairs:
            self.assertIn("no_mase_improvement", pair.gate_reasons)
            self.assertEqual(pair.report.model_mase_median, pair.report.benchmark_mase_median)
            self.assertEqual(pair.adjusted_mase_delta_median, 0.0)

    def test_unresolved_gw_cannot_pass(self) -> None:
        report = attribution.evaluate_attribution(**_build(constant_errors=True))
        entry = _case(report.headline, "cpi_only", 6)
        self.assertEqual(entry.gate, "not_established")
        for pair in entry.pairs:
            self.assertEqual(pair.gw.status, "not_estimable")
            self.assertEqual(pair.gw.reason, "degenerate_variance")
            self.assertGreater(pair.adjusted_mase_delta_median, 0.0)
            self.assertIn("gw_not_estimable", pair.gate_reasons)

    def test_h1_and_h3_are_inferential_but_issue_no_gate(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        for horizon in (1, 3):
            entry = _case(report.headline, "cpi_only", horizon)
            self.assertIsNone(entry.gate)
            self.assertEqual(entry.gate_reasons, ())
            self.assertIn(_pair(entry, "arm4").gw.verdict, {"win", "loss", "inconclusive"})

    def test_h12_is_descriptive_only(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        for case in attribution.CASES:
            entry = _case(report.headline, case, 12)
            self.assertIsNone(entry.gate)
            for pair in entry.pairs:
                self.assertEqual(pair.gw.verdict, "descriptive")
                self.assertIsNone(pair.gw.significant)
                self.assertNotEqual(pair.gw.verdict, "win")

    def test_both_supervision_cases_are_reported_without_pooling(self) -> None:
        report = attribution.evaluate_attribution(
            **_build(case_arm1_scale={"forecast_all": 5.0}),
        )
        self.assertEqual(report.cases, attribution.CASES)
        for horizon in report.horizons:
            entries = [entry for entry in report.headline.cases if entry.horizon == horizon]
            self.assertEqual([entry.case for entry in entries], list(attribution.CASES))
        self.assertEqual(_case(report.headline, "cpi_only", 6).gate, "pass")
        self.assertEqual(_case(report.headline, "forecast_all", 6).gate, "fail")

    def test_gate_precedence_fail_beats_not_established(self) -> None:
        report = attribution.evaluate_attribution(**_build(arm1_scale=1.0))
        entry = _case(report.headline, "cpi_only", 6)
        self.assertEqual(entry.gate, "fail")
        self.assertTrue(any("gw_not_estimable" in token for token in entry.gate_reasons))


    def test_strict_mase_win_with_inconclusive_gw_is_not_established(self) -> None:
        report = attribution.evaluate_attribution(**_build(arm1_scale=0.5, arm1_noise=0.6))
        entry = _case(report.headline, "cpi_only", 6)
        self.assertEqual(entry.gate, "not_established")
        for pair in entry.pairs:
            self.assertGreater(pair.adjusted_mase_delta_median, 0.0)
            self.assertEqual(pair.gw.verdict, "inconclusive")
            self.assertIn(f"{pair.control_arm}:gw_inconclusive", entry.gate_reasons)

    def test_per_cell_config_ids_are_admitted(self) -> None:
        base = {
            (case, horizon): f"{case}-h{horizon}"
            for case in attribution.CASES
            for horizon in (1, 3, 6, 12)
        }
        report = attribution.evaluate_attribution(
            **_build(config_ids={arm: dict(base) for arm in attribution.ARM_ORDER}),
        )
        self.assertEqual(_case(report.headline, "cpi_only", 6).gate, "pass")

    def test_per_cell_config_ids_must_match_across_arms(self) -> None:
        base = {
            (case, horizon): f"{case}-h{horizon}"
            for case in attribution.CASES
            for horizon in (1, 3, 6, 12)
        }
        configs = {arm: dict(base) for arm in attribution.ARM_ORDER}
        configs["arm4"][("cpi_only", 6)] = "arm4-only"
        with self.assertRaisesRegex(ValueError, "per-cell config_id"):
            attribution.evaluate_attribution(**_build(config_ids=configs))

    def test_a_cell_with_two_config_ids_is_rejected(self) -> None:
        kwargs = _build()
        arm1 = kwargs["arm1"]
        panel = arm1.panel.copy()
        index = panel.index[(panel["case"] == "cpi_only") & (panel["h"] == 6)][0]
        panel.loc[index, "config_id"] = "second-config"
        kwargs["arm1"] = dataclasses.replace(arm1, panel=panel)
        with self.assertRaisesRegex(ValueError, r"every \(case, h\) cell"):
            attribution.evaluate_attribution(**kwargs)

    def test_mase_reference_digest_must_match_across_panels(self) -> None:
        kwargs = _build()
        arm4 = kwargs["arm4"]
        kwargs["arm4"] = dataclasses.replace(
            arm4,
            manifest={**arm4.manifest, "mase_reference_digest": "f" * 64},
        )
        with self.assertRaisesRegex(ValueError, "mase_reference_digest"):
            attribution.evaluate_attribution(**kwargs)


class AttributionCoverageTests(unittest.TestCase):
    def test_pair_specific_coverage_differs(self) -> None:
        unscored = {
            "arm4": frozenset(("cpi_only", 6, position) for position in range(4)),
        }
        report = attribution.evaluate_attribution(**_build(unscored=unscored))
        entry = _case(report.headline, "cpi_only", 6)
        arm4_pair = _pair(entry, "arm4").report
        arm5_pair = _pair(entry, "arm5").report
        total = len(_FOLDS) * _ORIGINS_PER_FOLD
        self.assertEqual(arm4_pair.paired_observations, total - 4)
        self.assertEqual(arm5_pair.paired_observations, total)
        self.assertEqual(arm4_pair.missing_benchmark_keys, 4)
        self.assertEqual(arm5_pair.missing_benchmark_keys, 0)
        self.assertEqual(arm4_pair.required_origins, total)
        self.assertEqual(arm5_pair.required_origins, total)
        self.assertEqual(arm4_pair.model_covered, total)
        self.assertNotEqual(arm4_pair.sample_id, arm5_pair.sample_id)

    def test_adjusted_mase_and_gw_are_bound_to_the_same_keys(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        entry = _case(report.headline, "cpi_only", 6)
        for pair in entry.pairs:
            record = pair.report
            self.assertEqual(pair.gw.n_obs, record.paired_observations)
            self.assertEqual(pair.gw.n_eff, record.paired_observations / 6)
            self.assertRegex(record.sample_id, r"^[0-9a-f]{64}$")
            self.assertEqual(pair.gw.model_id, record.model_id)
            self.assertEqual(pair.gw.benchmark_id, record.benchmark_id)
            self.assertEqual(pair.gw.horizon, record.horizon)
            paired_folds = {fold for fold, _ in record.model_mase_per_fold}
            self.assertEqual(paired_folds, set(_FOLDS))
            self.assertEqual(len(record.model_mase_per_fold), len(record.benchmark_mase_per_fold))

    def test_declared_exclusions_and_per_member_coverage_are_kept(self) -> None:
        unscored = {"arm5": frozenset({("forecast_all", 3, 0)})}
        report = attribution.evaluate_attribution(**_build(unscored=unscored))
        entry = _case(report.headline, "forecast_all", 3)
        by_arm = {member.arm: member for member in entry.members}
        self.assertEqual(set(by_arm), {"arm1", "arm4", "arm5"})
        self.assertEqual(by_arm["arm5"].excluded, 1)
        self.assertEqual(by_arm["arm1"].excluded, 0)
        self.assertEqual(by_arm["arm4"].excluded, 0)
        self.assertEqual(
            by_arm["arm5"].rows,
            by_arm["arm5"].scored + by_arm["arm5"].excluded,
        )

    def test_contrast_is_gw_only(self) -> None:
        report = attribution.evaluate_attribution(**_build())
        for entry in report.headline.cases:
            for pair in entry.pairs:
                self.assertEqual(
                    tuple(record.statistic for record in pair.report.statistics),
                    ("giacomini_white",),
                )
                self.assertEqual(pair.report.model_id, "stgnn")
                self.assertIn(pair.report.benchmark_id, {"stgnn-arm4", "stgnn-arm5"})

    def test_dispatch_is_unchanged(self) -> None:
        for arm_id in attribution.ARM_MODEL_IDS.values():
            self.assertNotIn(arm_id, inference.DISPATCH)


class AttributionVariantTests(unittest.TestCase):
    def test_degenerate_and_low_change_variants_are_reported_and_never_replace_headline(self) -> None:
        cpi_floor = _FLOORS["cpi_only"]
        all_floor = _FLOORS["forecast_all"]
        degenerate = ((6, _FOLDS[0], cpi_floor),)
        fractions = {
            (horizon, fold, _FLOORS[case]): 0.9
            for horizon in (1, 3, 6, 12)
            for fold in _FOLDS
            for case in attribution.CASES
        }
        fractions[(6, _FOLDS[1], cpi_floor)] = 0.2
        report = attribution.evaluate_attribution(
            **_build(degenerate=degenerate, fractions=fractions),
        )

        self.assertEqual(report.degenerate_keys, ((6, _FOLDS[0], cpi_floor),))
        self.assertEqual(report.low_change_keys, ((6, _FOLDS[1], cpi_floor),))
        self.assertEqual(report.low_change_threshold, 0.5)
        self.assertEqual(report.headline.label, "headline")
        self.assertEqual(report.excluding_degenerate.excluded_keys, ((6, _FOLDS[0], cpi_floor),))
        self.assertEqual(report.excluding_low_change.excluded_keys, ((6, _FOLDS[1], cpi_floor),))

        headline_pair = _pair(_case(report.headline, "cpi_only", 6), "arm4").report
        degenerate_pair = _pair(
            _case(report.excluding_degenerate, "cpi_only", 6), "arm4",
        ).report
        low_change_pair = _pair(
            _case(report.excluding_low_change, "cpi_only", 6), "arm4",
        ).report
        self.assertEqual(
            headline_pair.required_origins - degenerate_pair.required_origins,
            _ORIGINS_PER_FOLD,
        )
        self.assertEqual(
            headline_pair.required_origins - low_change_pair.required_origins,
            _ORIGINS_PER_FOLD,
        )
        self.assertEqual(headline_pair.required_origins, len(_FOLDS) * _ORIGINS_PER_FOLD)
        self.assertEqual(_case(report.headline, "cpi_only", 6).gate, "pass")
        self.assertEqual(report.changed_fractions[0][0], 1)

        # The same (h, fold) at the other case's floor is a different graph: the
        # degenerate key in cpi_only's floor must not touch forecast_all.
        other_case_headline = _pair(_case(report.headline, "forecast_all", 6), "arm4").report
        other_case_degenerate = _pair(
            _case(report.excluding_degenerate, "forecast_all", 6), "arm4",
        ).report
        self.assertEqual(
            other_case_headline.required_origins,
            other_case_degenerate.required_origins,
        )
        self.assertEqual(other_case_headline.sample_id, other_case_degenerate.sample_id)
        self.assertEqual(
            other_case_headline.required_origins,
            len(_FOLDS) * _ORIGINS_PER_FOLD,
        )
        self.assertNotEqual(cpi_floor, all_floor)

    def test_same_fold_at_two_floors_is_two_graph_keys(self) -> None:
        fractions = {
            (horizon, fold, _FLOORS[case]): 0.9
            for horizon in (1, 3, 6, 12)
            for fold in _FOLDS
            for case in attribution.CASES
        }
        degenerate = ((6, _FOLDS[0], _FLOORS["forecast_all"]),)
        report = attribution.evaluate_attribution(
            **_build(degenerate=degenerate, fractions=fractions),
        )
        self.assertEqual(report.degenerate_keys, ((6, _FOLDS[0], _FLOORS["forecast_all"]),))
        cpi_headline = _pair(_case(report.headline, "cpi_only", 6), "arm4").report
        cpi_variant = _pair(
            _case(report.excluding_degenerate, "cpi_only", 6), "arm4",
        ).report
        self.assertEqual(cpi_headline.required_origins, cpi_variant.required_origins)
        self.assertEqual(cpi_headline.sample_id, cpi_variant.sample_id)
        all_headline = _pair(_case(report.headline, "forecast_all", 6), "arm4").report
        all_variant = _pair(
            _case(report.excluding_degenerate, "forecast_all", 6), "arm4",
        ).report
        self.assertEqual(
            all_headline.required_origins - all_variant.required_origins,
            _ORIGINS_PER_FOLD,
        )

    def test_missing_selected_floor_is_rejected(self) -> None:
        kwargs = _build()
        floors = kwargs["selected_floors"]
        assert isinstance(floors, dict)
        del floors[(6, "forecast_all")]
        with self.assertRaisesRegex(ValueError, "selected_floors"):
            attribution.evaluate_attribution(**kwargs)

    def test_unknown_degenerate_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "degenerate_keys"):
            attribution.evaluate_attribution(**_build(degenerate=((6, 99, _FLOORS["cpi_only"]),)))

    def test_degenerate_key_at_an_unselected_floor_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "degenerate_keys"):
            attribution.evaluate_attribution(**_build(degenerate=((6, _FOLDS[0], 999),)))

    def test_partial_changed_fractions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "changed_fractions"):
            attribution.evaluate_attribution(
                **_build(fractions={(6, 0, _FLOORS["cpi_only"]): 0.9}),
            )

    def test_out_of_range_fraction_is_rejected(self) -> None:
        fractions = {
            (horizon, fold, _FLOORS[case]): 0.9
            for horizon in (1, 3, 6, 12)
            for fold in _FOLDS
            for case in attribution.CASES
        }
        fractions[(6, 0, _FLOORS["cpi_only"])] = 1.5
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            attribution.evaluate_attribution(**_build(fractions=fractions))


class AttributionRejectionTests(unittest.TestCase):
    def test_malformed_panel_schema_is_rejected(self) -> None:
        kwargs = _build()
        arm4 = kwargs["arm4"]
        assert isinstance(arm4, attribution.ArmPanel)
        broken = arm4.panel.drop(columns=["scored"])
        kwargs["arm4"] = dataclasses.replace(arm4, panel=broken)
        with self.assertRaisesRegex(ValueError, "scored"):
            attribution.evaluate_attribution(**kwargs)

    def test_missing_control_is_rejected(self) -> None:
        kwargs = _build()
        arm4 = kwargs["arm4"]
        assert isinstance(arm4, attribution.ArmPanel)
        kwargs["arm4"] = dataclasses.replace(arm4, arm="arm5")
        with self.assertRaisesRegex(ValueError, "declares arm"):
            attribution.evaluate_attribution(**kwargs)

    def test_wrong_freeze_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "different freezes"):
            attribution.evaluate_attribution(**_build(freezes={"arm4": "a" * 64}))

    def test_wrong_mase_scale_is_rejected(self) -> None:
        reference = _reference((1, 3, 6, 12))
        reference.loc[0, "scale"] = 0.0
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            attribution.evaluate_attribution(**_build(reference=reference))

    def test_missing_mase_scale_is_rejected(self) -> None:
        reference = _reference((1, 3, 6, 12))
        reference = reference.loc[~((reference["fold_id"] == 0) & (reference["h"] == 6))]
        with self.assertRaisesRegex(ValueError, "no scale"):
            attribution.evaluate_attribution(**_build(reference=reference))

    def test_incomplete_seed_lineage_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "seed lineage"):
            attribution.evaluate_attribution(**_build(seeds={"arm5": (0, 1, 2)}))

    def test_wrong_node_order_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "node order"):
            attribution.evaluate_attribution(
                **_build(node_ids={"arm5": ("energy", "food", "cpi")}),
            )

    def test_wrong_period_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "test-period"):
            attribution.evaluate_attribution(**_build(period="validation"))

    def test_wrong_model_id_is_rejected(self) -> None:
        kwargs = _build()
        arm1 = kwargs["arm1"]
        assert isinstance(arm1, attribution.ArmPanel)
        broken = arm1.panel.assign(model_id="stgnn-arm4")
        kwargs["arm1"] = dataclasses.replace(arm1, panel=broken)
        with self.assertRaisesRegex(ValueError, "model_id"):
            attribution.evaluate_attribution(**kwargs)

    def test_missing_control_panel_rows_do_not_manufacture_a_pass(self) -> None:
        kwargs = _build()
        arm5 = kwargs["arm5"]
        assert isinstance(arm5, attribution.ArmPanel)
        kwargs["arm5"] = dataclasses.replace(
            arm5, panel=arm5.panel.iloc[0:0].copy(),
        )
        with self.assertRaises(ValueError):
            attribution.evaluate_attribution(**kwargs)


if __name__ == "__main__":
    unittest.main()
