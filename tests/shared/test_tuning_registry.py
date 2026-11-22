"""Contract tests for the literal approved candidate registry (Task 6a.1.2).

Every expected vector below is transcribed by hand from the owner-approved
``Abacus_Hyperparameter_Search_and_Selection_versionFINAL.md`` — A.7.1 for the
head table, A.11.1 for the neural and forecast-all tables, A.3 for the df
floors, C.4/C.5/C.6 for the benchmarks.  Nothing is read back from the registry
to build an expectation, so a mistyped row fails here instead of agreeing with
itself.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import re
import unittest

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning import registry
from abacus_core.tuning.registry import (
    BRIDGE_PROFILES,
    DF_FLOORS,
    FIXED_CONSTANTS,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    NEURAL_PROFILES,
    SARIMA_RULES,
    XGBOOST_PROFILES,
    FixedConstant,
    registry_digest,
    render,
)

#: Spec A.7.1, transcribed row by row: (id, short-lag count, volatility window).
EXPECTED_HEADS: tuple[tuple[str, int, int], ...] = (
    ("A1", 1, 6),
    ("A2", 1, 12),
    ("A3", 3, 6),
    ("A4", 3, 12),
    ("A5", 6, 6),
    ("A6", 6, 12),
)

#: Spec A.11.1, transcribed row by row: (id, learning rate, width, dropout, epochs).
EXPECTED_NEURAL: tuple[tuple[str, float, int, float, int], ...] = (
    ("N1", 0.00003, 16, 0.1, 20),
    ("N2", 0.00003, 32, 0.3, 40),
    ("N3", 0.0001, 32, 0.0, 20),
    ("N4", 0.0001, 16, 0.1, 40),
    ("N5", 0.0003, 16, 0.3, 20),
    ("N6", 0.0003, 32, 0.0, 40),
    ("N7", 0.001, 32, 0.1, 20),
    ("N8", 0.001, 16, 0.3, 40),
    ("N9", 0.003, 16, 0.1, 20),
    ("N10", 0.003, 32, 0.0, 40),
    ("N11", 0.01, 32, 0.3, 20),
    ("N12", 0.01, 16, 0.0, 40),
)

#: Spec A.11.1's six forecast-all additions: (id, base neural profile, lambda).
EXPECTED_FORECAST_ALL: tuple[tuple[str, str, float], ...] = (
    ("F13", "N7", 0.1),
    ("F14", "N7", 0.5),
    ("F15", "N9", 0.1),
    ("F16", "N9", 0.5),
    ("F17", "N10", 0.1),
    ("F18", "N10", 0.5),
)

#: Spec C.4: (id, CPI AR lag set, market-lag count).  {0} is one lagged CPI
#: regressor, not an intercept-only model.
EXPECTED_BRIDGE: tuple[tuple[str, tuple[int, ...], int], ...] = (
    ("B1", (0,), 1),
    ("B2", (0,), 3),
    ("B3", (0, 1, 2), 1),
    ("B4", (0, 1, 2), 3),
    ("B5", (0, 1, 2, 3, 4, 5), 1),
    ("B6", (0, 1, 2, 3, 4, 5), 3),
)

#: Spec C.5: (id, order rule).
EXPECTED_SARIMA: tuple[tuple[str, str], ...] = (
    ("S1", "(0,1,1)(0,1,1)[12]"),
    ("S2", "(1,1,1)(0,1,1)[12], existing default"),
    ("S3", "(2,1,0)(0,1,1)[12]"),
    (
        "S4",
        "Per-fold training-only AICc over p,q in {0,1,2}, P,Q in {0,1}, d = 1, "
        "D in {0,1}, seasonal period 12",
    ),
)

#: Spec C.6: (id, learning rate, trees, depth, minimum child weight, lags/node).
EXPECTED_XGBOOST: tuple[tuple[str, float, int, int, int, int], ...] = (
    ("X1", 0.03, 100, 2, 5, 3),
    ("X2", 0.03, 300, 2, 1, 6),
    ("X3", 0.03, 1000, 2, 5, 6),
    ("X4", 0.03, 100, 4, 1, 6),
    ("X5", 0.03, 300, 4, 5, 3),
    ("X6", 0.03, 1000, 4, 1, 3),
    ("X7", 0.1, 100, 2, 1, 6),
    ("X8", 0.1, 300, 2, 5, 3),
    ("X9", 0.1, 1000, 2, 1, 3),
    ("X10", 0.1, 100, 4, 5, 3),
    ("X11", 0.1, 300, 4, 1, 6),
    ("X12", 0.1, 1000, 4, 5, 6),
    ("X13", 0.3, 500, 6, 1, 6),
)

#: Pinned so any single changed value — or a changed payload shape — fails here
#: instead of silently producing a new freeze context.
PINNED_DIGEST = "7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb"


def _head_vector(row: object) -> tuple[str, int, int]:
    assert isinstance(row, registry.HeadProfile)
    return (row.candidate_id, row.short_lag_count, row.volatility_window)


def _neural_vector(row: object) -> tuple[str, float, int, float, int]:
    assert isinstance(row, registry.NeuralProfile)
    return (row.candidate_id, row.learning_rate, row.width, row.shared_dropout, row.epochs)


def _forecast_all_vector(row: object) -> tuple[str, str, float]:
    assert isinstance(row, registry.ForecastAllProfile)
    return (row.candidate_id, row.base_neural_id, row.lambda_weight)


def _bridge_vector(row: object) -> tuple[str, tuple[int, ...], int]:
    assert isinstance(row, registry.BridgeProfile)
    return (row.candidate_id, row.cpi_ar_lags, row.market_lag_count)


def _sarima_vector(row: object) -> tuple[str, str]:
    assert isinstance(row, registry.SarimaRule)
    return (row.candidate_id, row.order_rule)


def _xgboost_vector(row: object) -> tuple[str, float, int, int, int, int]:
    assert isinstance(row, registry.XGBoostProfile)
    return (
        row.candidate_id,
        row.learning_rate,
        row.trees,
        row.depth,
        row.min_child_weight,
        row.lags_per_node,
    )


class HeadTableTest(unittest.TestCase):
    def test_has_six_rows_in_spec_order(self) -> None:
        self.assertEqual([row.candidate_id for row in HEAD_PROFILES], [item[0] for item in EXPECTED_HEADS])

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(tuple(_head_vector(row) for row in HEAD_PROFILES), EXPECTED_HEADS)

    def test_a4_is_the_retained_baseline(self) -> None:
        a4 = next(row for row in HEAD_PROFILES if row.candidate_id == "A4")
        self.assertEqual((a4.short_lag_count, a4.volatility_window), (3, 12))


class NeuralTableTest(unittest.TestCase):
    def test_has_twelve_rows_in_spec_order(self) -> None:
        self.assertEqual(
            [row.candidate_id for row in NEURAL_PROFILES], [item[0] for item in EXPECTED_NEURAL]
        )

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(tuple(_neural_vector(row) for row in NEURAL_PROFILES), EXPECTED_NEURAL)

    def test_baseline_profile_is_n9(self) -> None:
        n9 = next(row for row in NEURAL_PROFILES if row.candidate_id == "N9")
        self.assertEqual(
            (n9.learning_rate, n9.width, n9.shared_dropout, n9.epochs), (0.003, 16, 0.1, 20)
        )

    def test_the_table_is_not_the_full_cartesian_product(self) -> None:
        # 6 rates x 2 widths x 3 dropouts x 2 epoch budgets would be 72 rows; the
        # approved table is twelve complete joint configurations.
        rates = {row.learning_rate for row in NEURAL_PROFILES}
        widths = {row.width for row in NEURAL_PROFILES}
        dropouts = {row.shared_dropout for row in NEURAL_PROFILES}
        epochs = {row.epochs for row in NEURAL_PROFILES}
        self.assertEqual(rates, {0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01})
        self.assertEqual(widths, {16, 32})
        self.assertEqual(dropouts, {0.0, 0.1, 0.3})
        self.assertEqual(epochs, {20, 40})
        self.assertEqual(len(NEURAL_PROFILES), 12)
        self.assertLess(len(NEURAL_PROFILES), len(rates) * len(widths) * len(dropouts) * len(epochs))


class ForecastAllTableTest(unittest.TestCase):
    def test_has_six_rows_in_spec_order(self) -> None:
        self.assertEqual(
            [row.candidate_id for row in FORECAST_ALL_PROFILES],
            [item[0] for item in EXPECTED_FORECAST_ALL],
        )

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(
            tuple(_forecast_all_vector(row) for row in FORECAST_ALL_PROFILES), EXPECTED_FORECAST_ALL
        )

    def test_only_the_approved_base_profiles_gain_additions(self) -> None:
        bases = {row.base_neural_id for row in FORECAST_ALL_PROFILES}
        self.assertEqual(bases, {"N7", "N9", "N10"})
        self.assertEqual({row.lambda_weight for row in FORECAST_ALL_PROFILES}, {0.1, 0.5})

    def test_forecast_all_totals_eighteen_profiles(self) -> None:
        self.assertEqual(len(NEURAL_PROFILES) + len(FORECAST_ALL_PROFILES), 18)


class FloorTableTest(unittest.TestCase):
    def test_three_granger_floors(self) -> None:
        self.assertEqual(DF_FLOORS, (15, 20, 30))


class BridgeTableTest(unittest.TestCase):
    def test_has_six_rows_in_spec_order(self) -> None:
        self.assertEqual(
            [row.candidate_id for row in BRIDGE_PROFILES], [item[0] for item in EXPECTED_BRIDGE]
        )

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(tuple(_bridge_vector(row) for row in BRIDGE_PROFILES), EXPECTED_BRIDGE)


class SarimaTableTest(unittest.TestCase):
    def test_has_four_rows_in_spec_order(self) -> None:
        self.assertEqual(
            [row.candidate_id for row in SARIMA_RULES], [item[0] for item in EXPECTED_SARIMA]
        )

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(tuple(_sarima_vector(row) for row in SARIMA_RULES), EXPECTED_SARIMA)

    def test_s4_is_the_training_only_aicc_rule(self) -> None:
        s4 = next(row for row in SARIMA_RULES if row.candidate_id == "S4")
        for fragment in (
            "training-only",
            "AICc",
            "p,q in {0,1,2}",
            "P,Q in {0,1}",
            "d = 1",
            "D in {0,1}",
            "seasonal period 12",
        ):
            self.assertIn(fragment, s4.order_rule)


class XGBoostTableTest(unittest.TestCase):
    def test_has_thirteen_rows_in_spec_order(self) -> None:
        self.assertEqual(
            [row.candidate_id for row in XGBOOST_PROFILES], [item[0] for item in EXPECTED_XGBOOST]
        )

    def test_every_row_matches_the_spec(self) -> None:
        self.assertEqual(tuple(_xgboost_vector(row) for row in XGBOOST_PROFILES), EXPECTED_XGBOOST)


class FixedConstantsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.constants = {item.name: item.value for item in FIXED_CONSTANTS}

    def test_no_duplicate_names(self) -> None:
        self.assertEqual(len(self.constants), len(FIXED_CONSTANTS))

    def test_du007_named_controls(self) -> None:
        self.assertEqual(self.constants["granger_lag_count"], 6)
        self.assertEqual(self.constants["fourier_order"], 2)
        self.assertEqual(self.constants["bh_q"], 0.05)
        self.assertEqual(self.constants["fallback_min_observations"], 30)
        self.assertEqual(self.constants["validation_seeds"], (0, 1, 2))
        self.assertEqual(self.constants["oos_seeds"], (0, 1, 2, 3, 4))
        self.assertEqual(self.constants["aggregation"], "mean")

    def test_optimiser_and_head_ratios_are_fixed(self) -> None:
        self.assertEqual(self.constants["optimizer"], "adamw")
        self.assertEqual(self.constants["model_weight_decay"], 0.1)
        self.assertEqual(self.constants["bias_weight_decay"], 0.0)
        self.assertEqual(self.constants["head_lr_ratio"], 0.1)
        self.assertEqual(self.constants["head_weight_decay"], 0.01)
        self.assertIs(self.constants["full_batch"], True)
        self.assertEqual(self.constants["gradient_clipping"], "none")

    def test_lambda_semantics_and_baselines(self) -> None:
        self.assertEqual(self.constants["cpi_only_loss_weight"], 0.0)
        self.assertEqual(self.constants["forecast_all_base_loss_weight"], 0.2)
        self.assertEqual(self.constants["baseline_head_id"], "A4")
        self.assertEqual(self.constants["baseline_neural_id"], "N9")
        self.assertEqual(self.constants["initial_df_floor"], 30)

    def test_granger_reference_is_wild_bootstrap_at_h1_and_fixed_b_above(self) -> None:
        # N2: OLS F at h = 1 rejected a shared-volatility null 37% of the time at a nominal 5%,
        # and fixed-b at h = 1 still failed both D-035 gates.
        self.assertEqual(self.constants["primary_reference_short_horizon"], "wild_bootstrap_hc3")
        self.assertEqual(self.constants["primary_reference_long_horizon"], "fixed_b_hac")


class DigestTest(unittest.TestCase):
    def test_digest_is_lowercase_sha256(self) -> None:
        digest = registry_digest()
        self.assertEqual(len(digest), 64)
        self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")

    def test_digest_is_pinned(self) -> None:
        self.assertEqual(registry_digest(), PINNED_DIGEST)

    def test_digest_is_stable_across_calls(self) -> None:
        self.assertEqual(registry_digest(), registry_digest())

    def test_passing_the_approved_tables_explicitly_reproduces_the_digest(self) -> None:
        self.assertEqual(
            registry_digest(
                heads=HEAD_PROFILES,
                neural=NEURAL_PROFILES,
                forecast_all=FORECAST_ALL_PROFILES,
                df_floors=DF_FLOORS,
                bridge=BRIDGE_PROFILES,
                sarima=SARIMA_RULES,
                xgboost=XGBOOST_PROFILES,
                constants=FIXED_CONSTANTS,
            ),
            PINNED_DIGEST,
        )

    def test_one_changed_neural_field_changes_the_digest(self) -> None:
        mutated = (replace(NEURAL_PROFILES[0], epochs=40), *NEURAL_PROFILES[1:])
        self.assertNotEqual(registry_digest(neural=mutated), PINNED_DIGEST)

    def test_one_changed_head_field_changes_the_digest(self) -> None:
        mutated = (
            *HEAD_PROFILES[:3],
            replace(HEAD_PROFILES[3], volatility_window=6),
            *HEAD_PROFILES[4:],
        )
        self.assertNotEqual(registry_digest(heads=mutated), PINNED_DIGEST)

    def test_one_changed_forecast_all_field_changes_the_digest(self) -> None:
        mutated = (replace(FORECAST_ALL_PROFILES[0], lambda_weight=0.2), *FORECAST_ALL_PROFILES[1:])
        self.assertNotEqual(registry_digest(forecast_all=mutated), PINNED_DIGEST)

    def test_one_changed_bridge_field_changes_the_digest(self) -> None:
        mutated = (replace(BRIDGE_PROFILES[0], market_lag_count=3), *BRIDGE_PROFILES[1:])
        self.assertNotEqual(registry_digest(bridge=mutated), PINNED_DIGEST)

    def test_one_changed_sarima_field_changes_the_digest(self) -> None:
        mutated = (replace(SARIMA_RULES[0], order_rule="(0,1,0)(0,1,1)[12]"), *SARIMA_RULES[1:])
        self.assertNotEqual(registry_digest(sarima=mutated), PINNED_DIGEST)

    def test_one_changed_xgboost_field_changes_the_digest(self) -> None:
        mutated = (*XGBOOST_PROFILES[:-1], replace(XGBOOST_PROFILES[-1], depth=8))
        self.assertNotEqual(registry_digest(xgboost=mutated), PINNED_DIGEST)

    def test_one_changed_floor_changes_the_digest(self) -> None:
        self.assertNotEqual(registry_digest(df_floors=(15, 20, 40)), PINNED_DIGEST)

    def test_one_changed_constant_changes_the_digest(self) -> None:
        mutated = tuple(
            FixedConstant("bh_q", 0.1) if item.name == "bh_q" else item for item in FIXED_CONSTANTS
        )
        self.assertNotEqual(registry_digest(constants=mutated), PINNED_DIGEST)

    def test_the_same_mutation_is_reproducible(self) -> None:
        first = (replace(NEURAL_PROFILES[4], shared_dropout=0.0), *NEURAL_PROFILES[5:])
        second = (replace(NEURAL_PROFILES[4], shared_dropout=0.0), *NEURAL_PROFILES[5:])
        self.assertEqual(registry_digest(neural=first), registry_digest(neural=second))
        self.assertNotEqual(registry_digest(neural=first), PINNED_DIGEST)


class RenderTest(unittest.TestCase):
    def test_render_is_stable(self) -> None:
        self.assertEqual(render(), render())

    def test_render_names_every_candidate(self) -> None:
        text = render()
        for candidate_id in (
            *(item[0] for item in EXPECTED_HEADS),
            *(item[0] for item in EXPECTED_NEURAL),
            *(item[0] for item in EXPECTED_FORECAST_ALL),
            *(item[0] for item in EXPECTED_BRIDGE),
            *(item[0] for item in EXPECTED_SARIMA),
            *(item[0] for item in EXPECTED_XGBOOST),
        ):
            self.assertIn(candidate_id, text)

    def test_render_shows_the_fixed_controls(self) -> None:
        text = render()
        for name in ("granger_lag_count", "fourier_order", "bh_q", "fallback_min_observations"):
            self.assertIn(name, text)


class ImmutabilityTest(unittest.TestCase):
    def test_candidate_rows_are_frozen(self) -> None:
        rows = (
            HEAD_PROFILES[0],
            NEURAL_PROFILES[0],
            FORECAST_ALL_PROFILES[0],
            BRIDGE_PROFILES[0],
            SARIMA_RULES[0],
            XGBOOST_PROFILES[0],
        )
        for row in rows:
            with self.assertRaises(FrozenInstanceError):
                setattr(row, "candidate_id", "Z0")
        with self.assertRaises(FrozenInstanceError):
            setattr(FIXED_CONSTANTS[0], "name", "mutated")

    def test_candidate_ids_are_strings(self) -> None:
        for table in (
            HEAD_PROFILES,
            NEURAL_PROFILES,
            FORECAST_ALL_PROFILES,
            BRIDGE_PROFILES,
            SARIMA_RULES,
            XGBOOST_PROFILES,
        ):
            for row in table:
                self.assertIsInstance(row.candidate_id, str)
                self.assertRegex(row.candidate_id, r"\A[A-Z][A-Z0-9]*[0-9]\Z")

    def test_ids_are_unique_within_each_table(self) -> None:
        for table in (
            HEAD_PROFILES,
            NEURAL_PROFILES,
            FORECAST_ALL_PROFILES,
            BRIDGE_PROFILES,
            SARIMA_RULES,
            XGBOOST_PROFILES,
        ):
            ids = [row.candidate_id for row in table]
            self.assertEqual(len(ids), len(set(ids)))



class SarimaTextMatchesTheFittedTuplesTest(unittest.TestCase):
    """The registry holds the SARIMA rules as text; `tuning/benchmarks.py` holds the tuples.

    `registry_digest()` covers only the text, and each side is pinned by its own test
    against its own literal, so a one-sided edit keeps every test green. This parses the
    text and compares it with the tuples the fit actually uses.
    """

    def test_the_registry_text_names_the_same_orders_as_the_fitted_tuples(self) -> None:
        from abacus_core.tuning.benchmarks import sarima_orders

        fitted = sarima_orders()
        for row in SARIMA_RULES:
            with self.subTest(rule=row.candidate_id):
                self.assertIn(row.candidate_id, fitted)
                rule = fitted[row.candidate_id]
                if rule.order is None:
                    # S4 searches; the registry text must say so and carry no fixed order.
                    self.assertIsNone(rule.seasonal_order)
                    self.assertIn("AICc", row.order_rule)
                    continue
                order, seasonal = _parse_order_text(row.order_rule)
                self.assertEqual(order, rule.order)
                self.assertEqual(seasonal, rule.seasonal_order)


_ORDER_TEXT = re.compile(
    r"\A\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"          # (p, d, q)
    r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"              # (P, D, Q)
    r"\[\s*(\d+)\s*\]"                                           # [s]
    r"(?:\s*,.*)?\Z"                                                # optional note
)


def _parse_order_text(text: str):
    """``"(1,1,1)(0,1,1)[12], existing default"`` -> ``((1,1,1), (0,1,1,12))``.

    Refuses anything it cannot read, so a reworded registry entry fails here rather
    than silently passing.
    """
    match = _ORDER_TEXT.match(text)
    if match is None:
        raise AssertionError(f"cannot parse a SARIMA order rule from {text!r}")
    p, d, q, P, D, Q, s = (int(group) for group in match.groups())
    return (p, d, q), (P, D, Q, s)

class ValidationTest(unittest.TestCase):
    def test_bad_candidate_id_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            registry.HeadProfile("a4", 3, 12)

    def test_non_increasing_lag_set_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            registry.BridgeProfile("B9", (2, 1), 1)

    def test_negative_lag_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            registry.BridgeProfile("B9", (-1, 0), 1)

    def test_dropout_outside_the_unit_interval_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            registry.NeuralProfile("N99", 0.001, 16, 1.0, 20)

    def test_nonpositive_learning_rate_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            registry.NeuralProfile("N99", 0.0, 16, 0.1, 20)


if __name__ == "__main__":
    unittest.main()
