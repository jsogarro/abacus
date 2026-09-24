"""Offline contract tests for explicit-membership channel scaling."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
import inspect
from pathlib import Path
import subprocess
import sys
import textwrap
from unittest import TestCase

import numpy as np

from abacus_core import scaling


ROOT = Path(__file__).resolve().parents[2]


def policies() -> tuple[scaling.ChannelPolicy, ...]:
    return (
        scaling.ChannelPolicy(
            "value", 0, "numeric", "standardize", policy_identity="value-v1"
        ),
        scaling.ChannelPolicy(
            "flag", 1, "flag", policy_identity="flag-v1"
        ),
        scaling.ChannelPolicy(
            "age", 2, "age", "standardize", policy_identity="age-v1"
        ),
        scaling.ChannelPolicy(
            "coverage", 3, "coverage", "passthrough", policy_identity="coverage-v1"
        ),
    )


def feature_matrix() -> np.ndarray:
    return np.asarray(
        [
            [100.0, 0.0, 1.0, 0.25],
            [10.0, 1.0, 2.0, 0.50],
            [30.0, 0.0, 3.0, 0.75],
            [50.0, 1.0, 4.0, 1.00],
            [1000.0, 0.0, 5.0, 0.00],
        ],
        dtype=np.float64,
    )


class PolicyAndFitTests(TestCase):
    def test_channel_policy_declares_kind_treatment_and_stable_identity(self) -> None:
        flag = scaling.ChannelPolicy("missing", 0, "flag")
        same_flag = scaling.ChannelPolicy("missing", 0, "flag")

        self.assertEqual(flag.treatment, "passthrough")
        self.assertEqual(flag.identity, flag.policy_identity)
        self.assertEqual(flag.policy_id, flag.policy_identity)
        self.assertEqual(flag.policy_identity, same_flag.policy_identity)
        with self.assertRaisesRegex(scaling.ScalingError, "Flag"):
            scaling.ChannelPolicy("bad_flag", 0, "flag", "standardize")

    def test_non_prefix_positions_determine_expected_means_and_scales(self) -> None:
        fitted = scaling.fit_scaler(feature_matrix(), [1, 3], policies())

        self.assertEqual(fitted.fit_positions, (1, 3))
        self.assertEqual(fitted.fit_bounds, (1, 3))
        self.assertEqual(fitted.means, (30.0, 0.0, 3.0, 0.0))
        self.assertEqual(fitted.scales, (20.0, 1.0, 1.0, 1.0))
        self.assertEqual(fitted.constant_channels, (False, False, False, False))

        transformed = fitted.transform(feature_matrix(), [0, 3])
        np.testing.assert_allclose(
            transformed,
            np.asarray(
                [[3.5, 0.0, -2.0, 0.25], [1.0, 1.0, 1.0, 1.0]],
                dtype=np.float64,
            ),
        )

    def test_future_and_excluded_rows_cannot_change_fit_or_earlier_output(self) -> None:
        original = feature_matrix()
        changed = original.copy()
        changed[[0, 2, 4], 0] = [9000.0, -7000.0, 12000.0]

        first = scaling.fit_scaler(original, [1, 3], policies())
        second = scaling.fit_scaler(changed, [1, 3], policies())

        self.assertEqual(first.fit_record, second.fit_record)
        np.testing.assert_array_equal(
            first.transform(original, [1]),
            second.transform(changed, [1]),
        )
        self.assertEqual(first.parameter_identity, second.parameter_identity)
        self.assertEqual(first.fit_policy_identity, second.fit_policy_identity)
        np.testing.assert_array_equal(original, feature_matrix())

    def test_2d_and_3d_shapes_are_preserved_and_inverse_is_safe(self) -> None:
        matrix = feature_matrix()
        matrix_policies = policies()
        fitted_2d = scaling.fit_scaler(matrix, [1, 3], matrix_policies)
        before = matrix.copy()
        output_2d = fitted_2d.transform(matrix)

        self.assertEqual(output_2d.shape, matrix.shape)
        self.assertEqual(output_2d.ndim, 2)
        np.testing.assert_array_equal(matrix, before)
        np.testing.assert_allclose(fitted_2d.inverse_transform(output_2d), matrix)

        tensor = np.arange(5 * 2 * 4, dtype=np.float64).reshape(5, 2, 4)
        fitted_3d = scaling.fit_scaler(tensor, [1, 3], matrix_policies)
        output_3d = fitted_3d.transform(tensor)

        self.assertEqual(output_3d.shape, tensor.shape)
        self.assertEqual(output_3d.ndim, 3)
        np.testing.assert_allclose(fitted_3d.inverse_transform(output_3d), tensor)

    def test_age_and_coverage_treatment_is_recorded_per_channel(self) -> None:
        configured = (
            scaling.ChannelPolicy("age", 0, "age", "standardize", "age-v1"),
            scaling.ChannelPolicy("coverage", 1, "coverage", "standardize", "coverage-v1"),
        )
        data = np.asarray([[1.0, 0.25], [3.0, 0.75], [99.0, 0.50]])
        fitted = scaling.fit_scaler(data, [0, 1], configured)

        self.assertEqual(
            [(item.kind, item.treatment) for item in fitted.channel_policies],
            [("age", "standardize"), ("coverage", "standardize")],
        )
        self.assertEqual(fitted.means, (2.0, 0.5))
        np.testing.assert_allclose(fitted.transform(data, [0, 1]), [[-1.0, -1.0], [1.0, 1.0]])

    def test_zero_variance_uses_unit_scale_and_never_creates_nonfinite_output(self) -> None:
        configured = (
            scaling.ChannelPolicy("constant", 0, "numeric", "standardize", "constant-v1"),
        )
        data = np.asarray([[7.0], [7.0], [9.0]], dtype=np.float64)
        fitted = scaling.fit_scaler(data, [0, 1], configured)

        self.assertEqual(fitted.means, (7.0,))
        self.assertEqual(fitted.scales, (1.0,))
        self.assertEqual(fitted.constant_channels, (True,))
        transformed = fitted.transform(data)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_array_equal(transformed[:, 0], [0.0, 0.0, 2.0])
        np.testing.assert_allclose(fitted.inverse_transform(transformed), data)

    def test_invalid_fit_positions_and_nonfinite_fit_values_are_rejected(self) -> None:
        data = feature_matrix()
        for invalid, message in (([], "nonempty"), ([1, 1], "unique"), ([-1], "outside"), ([5], "outside")):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(scaling.ScalingError, message):
                    scaling.fit_scaler(data, invalid, policies())

        for invalid_value in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid_value=invalid_value):
                invalid_data = data.copy()
                invalid_data[1, 0] = invalid_value
                with self.assertRaisesRegex(scaling.ScalingError, "finite"):
                    scaling.fit_scaler(invalid_data, [1, 3], policies())

    def test_fit_record_is_immutable_and_has_reproducible_identities(self) -> None:
        fitted = scaling.fit_scaler(feature_matrix(), [1, 3], policies())
        record = fitted.fit_record

        self.assertIsInstance(record, scaling.ScalerFitRecord)
        self.assertEqual(record.channel_policies, policies())
        self.assertRegex(record.fit_policy_identity, r"^[0-9a-f]{64}$")
        self.assertRegex(record.parameter_identity, r"^[0-9a-f]{64}$")
        self.assertEqual(record.fit_position_bounds, (1, 3))
        self.assertIs(record.channel_policies, fitted.channel_policies)
        with self.assertRaises(FrozenInstanceError):
            record.fit_positions = (0,)  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            fitted.fit_record = record  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            record.fit_positions += (4,)  # type: ignore[misc]

    def test_transform_selection_is_explicit_and_unrestricted_by_fit_membership(self) -> None:
        fitted = scaling.fit_scaler(feature_matrix(), [1, 3], policies())

        selected = fitted.transform(feature_matrix(), [0, 4])
        self.assertEqual(selected.shape, (2, 4))
        with self.assertRaisesRegex(scaling.ScalingError, "unique"):
            fitted.transform(feature_matrix(), [0, 0])
        with self.assertRaisesRegex(scaling.ScalingError, "outside"):
            fitted.transform(feature_matrix(), [5])

    def test_public_fit_api_requires_explicit_positions_without_prefix_argument(self) -> None:
        parameters = inspect.signature(scaling.fit_scaler).parameters
        self.assertEqual(list(parameters), ["features", "fit_positions", "channel_policies"])
        self.assertNotIn("train_end", parameters)


class WrapperAndImportTests(TestCase):
    def test_notebook_wrapper_reexports_exact_shared_objects_and_names(self) -> None:
        sys.path.insert(0, str(ROOT / "notebook"))
        try:
            wrapper = importlib.import_module("abacus_scaling")
        finally:
            sys.path.remove(str(ROOT / "notebook"))

        self.assertEqual(wrapper.__all__, scaling.__all__)
        for name in scaling.__all__:
            self.assertIs(getattr(wrapper, name), getattr(scaling, name))

    def test_subprocess_import_has_no_provider_credential_or_runtime_side_effects(self) -> None:
        code = textwrap.dedent(
            """
            import os
            import sys
            from pathlib import Path

            project = Path.cwd()
            sys.path[:0] = [str(project / "src"), str(project / "notebook")]
            before_environment = dict(os.environ)
            credential_names = {
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
                "FRED_API_KEY", "FRED_KEY", "HF_TOKEN", "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "AZURE_OPENAI_API_KEY",
            }
            original_getitem = os._Environ.__getitem__
            original_get = os._Environ.get
            original_contains = os._Environ.__contains__

            def guarded_getitem(self, key):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_getitem(self, key)

            def guarded_get(self, key, default=None):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_get(self, key, default)

            def guarded_contains(self, key):
                if key in credential_names:
                    raise AssertionError("credential read during import")
                return original_contains(self, key)

            os._Environ.__getitem__ = guarded_getitem
            os._Environ.get = guarded_get
            os._Environ.__contains__ = guarded_contains

            def audit(event, args):
                if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
                    raise AssertionError("side effect during import: " + event)

            sys.addaudithook(audit)
            before_modules = set(sys.modules)
            try:
                import abacus_scaling
            finally:
                os._Environ.__getitem__ = original_getitem
                os._Environ.get = original_get
                os._Environ.__contains__ = original_contains

            after_modules = set(sys.modules)
            forbidden_prefixes = (
                "torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels",
                "abacus_core.alfred", "abacus_core.transport", "requests", "urllib3",
                "httpx", "fredapi", "yfinance", "dotenv", "keyring", "openai",
                "anthropic", "google.auth", "azure.identity", "boto3",
            )
            forbidden_loaded = {
                name for name in after_modules
                if any(name == prefix or name.startswith(prefix + ".")
                       for prefix in forbidden_prefixes)
            }
            assert not forbidden_loaded, sorted(forbidden_loaded)
            assert os.environ == before_environment
            assert {"abacus_scaling", "abacus_core.scaling"} <= (after_modules - before_modules)
            print("SCALING_IMPORT_GUARD_OK")
            """
        )
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SCALING_IMPORT_GUARD_OK", result.stdout)


if __name__ == "__main__":
    import unittest

    unittest.main()
