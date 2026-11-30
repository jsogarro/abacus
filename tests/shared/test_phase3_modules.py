"""The Phase 3 definitions live in ``abacus_core.asof_history`` and ``abacus_core.arm1_graph``.

Three things are pinned: the moved functions reproduce the digests the notebook
definitions produced before the move, every graph marker still names exactly one line
of the module, and Invariant 9 refuses a history whose lag is not the frozen one.
That the notebook imports these names instead of defining them is pinned in
``notebook/tests/test_phase3_bundle_cells.py``.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy._core import _multiarray_umath

import _phase3_golden
from _phase3_golden import (
    CONTINUOUS_TABLE_COLUMNS,
    DISCRETE_TABLE_COLUMNS,
    GOLDEN_NPY_DISABLE_CPU_FEATURES,
    assert_golden_matches,
    compute_digests_in_subprocess,
    discrete_tables_digest,
    extract_table_values,
    golden_subprocess_env,
)
from abacus_core import arm1_graph, asof_history
from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model import graph_parallel
from abacus_core.model.invariants import assert_publication_lags
from abacus_core.tuning.graph import GRAPH_BLOCK_MARKERS

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "phase3_golden.json"
ASOF = pd.Timestamp("2020-06-30")


def monthly_events(last_month: str) -> pd.DataFrame:
    ends = pd.date_range("2019-01-31", pd.Period(last_month, "M").to_timestamp("M"), freq="ME")
    return pd.DataFrame({
        "series": "S", "period_start": ends, "period_end": ends, "known_at": ends,
        "value": 1.0, "version": "1", "state": "finite",
    })


def policy(lag: int) -> dict[str, object]:
    return {
        "native_cadence": "M", "mode": "passthrough", "period_policy": "month_end_sample",
        "cross_month_week": "end_date", "L_s": lag, "vintage_class": "GREEN",
    }


class GoldenDigestTests(unittest.TestCase):
    def test_modules_reproduce_the_digests_recorded_from_the_notebook_definitions(self) -> None:
        recorded = json.loads(GOLDEN.read_text(encoding="utf-8"))
        assert_golden_matches(compute_digests_in_subprocess(ROOT), recorded)


class GoldenSubprocessTests(unittest.TestCase):
    def test_subprocess_env_sets_avx512_features_and_clears_conflicting_enable_var(self) -> None:
        env = golden_subprocess_env({"PATH": "/usr/bin", "NPY_ENABLE_CPU_FEATURES": "AVX512_SKX"})
        self.assertEqual(env["NPY_DISABLE_CPU_FEATURES"], GOLDEN_NPY_DISABLE_CPU_FEATURES)
        self.assertEqual(set(env["NPY_DISABLE_CPU_FEATURES"].split(",")), {"AVX512F", "AVX512_SKX"})
        self.assertNotIn("NPY_ENABLE_CPU_FEATURES", env)

        merged = golden_subprocess_env({"NPY_DISABLE_CPU_FEATURES": "AVX2, AVX512_SKX"})
        self.assertEqual(merged["NPY_DISABLE_CPU_FEATURES"], "AVX2,AVX512_SKX,AVX512F")

    def test_subprocess_env_disables_cpu_feature_before_numpy_import(self) -> None:
        probe = (
            "import json, os, platform, sys; "
            "from numpy._core import _multiarray_umath as mu; "
            "feat = sys.argv[1]; "
            "targets = getattr(mu, '__cpu_targets_info__', None); "
            "has_targets = isinstance(targets, dict) and bool(targets); "
            "targets = targets if has_targets else {}; "
            "print(json.dumps({"
            "'env': os.environ.get('NPY_DISABLE_CPU_FEATURES', ''), "
            "'machine': platform.machine().lower(), "
            "'has_targets_info': has_targets, "
            "'target_enabled': bool(mu.__cpu_features__.get(feat, False)), "
            "'avx512f_enabled': bool(mu.__cpu_features__.get('AVX512F', False)), "
            "'avx512_skx_enabled': bool(mu.__cpu_features__.get('AVX512_SKX', False)), "
            "'log_dd_target': str(targets.get('log', {}).get('dd', {}).get('current', '')), "
            "'arcsinh_dd_target': str(targets.get('arcsinh', {}).get('dd', {}).get('current', ''))"
            "}))"
        )
        default_proc = subprocess.run(
            [sys.executable, "-c", probe, "AVX512_SKX"],
            env=golden_subprocess_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        default_observed = json.loads(default_proc.stdout)
        self.assertTrue({"AVX512F", "AVX512_SKX"}.issubset(default_observed["env"].split(",")))
        self.assertFalse(default_observed["avx512f_enabled"])
        self.assertFalse(default_observed["avx512_skx_enabled"])
        if default_observed["machine"] in ("x86_64", "amd64") or default_observed["has_targets_info"]:
            self.assertTrue(default_observed["log_dd_target"])
            self.assertTrue(default_observed["arcsinh_dd_target"])
            self.assertNotIn("AVX512", default_observed["log_dd_target"])
            self.assertNotIn("AVX512", default_observed["arcsinh_dd_target"])

        active = [
            feat for feat in _multiarray_umath.__cpu_dispatch__
            if _multiarray_umath.__cpu_features__.get(feat)
        ]
        if active:
            target = active[-1]
            self.assertTrue(_multiarray_umath.__cpu_features__[target])
            proc = subprocess.run(
                [sys.executable, "-c", probe, target],
                env=golden_subprocess_env(disable_features=target),
                capture_output=True,
                text=True,
                check=True,
            )
            observed = json.loads(proc.stdout)
            self.assertIn(target, observed["env"].split(","))
            self.assertFalse(observed["target_enabled"])

    def test_compute_digests_in_subprocess_invokes_child_with_golden_env_and_surfaces_failures(self) -> None:
        captured: dict[str, Any] = {}
        sample = _sample_golden_payload(_sample_granger_table())

        def fake_run(cmd: list[str], *, env: dict[str, str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["env"] = env
            Path(cmd[-1]).write_text(json.dumps(sample), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with patch.object(_phase3_golden.subprocess, "run", side_effect=fake_run):
            result = compute_digests_in_subprocess(ROOT)

        self.assertEqual(result, sample)
        self.assertTrue(
            {"AVX512F", "AVX512_SKX"}.issubset(captured["env"]["NPY_DISABLE_CPU_FEATURES"].split(","))
        )
        self.assertNotIn("NPY_ENABLE_CPU_FEATURES", captured["env"])

        failed = subprocess.CompletedProcess(["python"], 1, "", "boom")
        with (
            patch.object(_phase3_golden.subprocess, "run", return_value=failed),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            compute_digests_in_subprocess(ROOT)


def _sample_granger_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fold_id": 0, "h": 1, "cause": "A", "effect": "B", "status": "tested",
                "n_obs": 110.0, "df_resid": 93.0, "reference": "wild_hc3",
                "stat_primary": 1.250000005, "p_raw": 0.049999995, "stat": 0.921056005,
                "wald": 5.52633603, "p_F": 0.483581005, "stat_ols": 0.835857005, "p_ols": 0.545297005,
            },
            {
                "fold_id": 0, "h": 1, "cause": "B", "effect": "A", "status": "tested",
                "n_obs": 110.0, "df_resid": 93.0, "reference": "wild_hc3",
                "stat_primary": 3.5, "p_raw": 0.0025, "stat": 3.125,
                "wald": 18.75, "p_F": 1e-4, "stat_ols": 2.75, "p_ols": 2e-4,
            },
            {
                "fold_id": 0, "h": 1, "cause": "A", "effect": "C", "status": "insufficient_df",
                "n_obs": 26.0, "df_resid": 9.0, "reference": "wild_hc3",
                "stat_primary": np.nan, "p_raw": np.nan, "stat": np.nan,
                "wald": np.nan, "p_F": np.nan, "stat_ols": np.nan, "p_ols": np.nan,
            },
            {
                "fold_id": 0, "h": 1, "cause": "B", "effect": "C", "status": "overlap",
                "n_obs": np.nan, "df_resid": np.nan, "reference": "wild_hc3",
                "stat_primary": np.nan, "p_raw": np.nan, "stat": np.nan,
                "wald": np.nan, "p_F": np.nan, "stat_ols": np.nan, "p_ols": np.nan,
            },
        ],
        columns=list(DISCRETE_TABLE_COLUMNS + CONTINUOUS_TABLE_COLUMNS),
    )


def _load_fresh_golden_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_phase3_golden_isolated",
        Path(_phase3_golden.__file__),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_golden_payload(table: pd.DataFrame) -> dict[str, Any]:
    tables = {(0, 1): table}
    return {
        "frozen_config_sha256": "abc",
        "flags_digest": "def",
        "folds": {
            "0": {
                "asof": "2000-01-31",
                "hist": "h0",
                "flags_frame": "ff0",
                "rep": "r0",
                "z": "z0",
                "d": "d0",
                "horizons": {
                    "1": {
                        "table_discrete": discrete_tables_digest(tables),
                        "raw_edges": "re01",
                        "final_edges": "fe01",
                        "fallback": False,
                        "n_edges": 1,
                    },
                },
            },
        },
        "tables_discrete_digest": discrete_tables_digest(tables),
        "edges_digest": "ed0",
        "edge_cache_coverage": "ecc0",
        "fixedb_keys": ["101,4"],
        "table_numeric_columns": list(CONTINUOUS_TABLE_COLUMNS),
        "table_values": extract_table_values(tables),
    }


class GoldenTableComparisonTests(unittest.TestCase):
    def test_accepts_measured_openblas_ulp_drift_and_rounding_boundary_crossings(self) -> None:
        base = _sample_granger_table()
        # Include the extreme regimes present in the real golden tables:
        # large Wald statistic (fold 40 h=1 row 91) and tiny positive p-values.
        base.loc[1, "wald"] = 105.38347048464223
        base.loc[1, "p_F"] = 9.370166233368968e-14
        base.loc[1, "p_ols"] = 6.305713423789609e-13

        drifted = base.copy()
        # Cross decimal rounding boundaries at the 8th/9th digits with ULP-scale perturbations
        # (measured OpenBLAS arm64 vs amd64 drift: max abs 1.970e-9, max rel 6.676e-10).
        for idx, col in enumerate(CONTINUOUS_TABLE_COLUMNS):
            sign = 1.0 if idx % 2 == 0 else -1.0
            drifted.loc[0, col] = float(base.loc[0, col]) + sign * 3e-10
            drifted.loc[1, col] = float(base.loc[1, col]) * (1.0 + sign * 7e-10)
        drifted.loc[1, "wald"] = float(base.loc[1, "wald"]) + 2e-9

        recorded = _sample_golden_payload(base)
        actual = _sample_golden_payload(drifted)
        self.assertEqual(actual["tables_discrete_digest"], recorded["tables_discrete_digest"])
        assert_golden_matches(actual, recorded)

    def test_rejects_numeric_drift_in_every_continuous_column(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)
        # Fixed perturbations independent of any tolerance constants.
        for col in CONTINUOUS_TABLE_COLUMNS:
            mutated = base.copy()
            mutated.loc[0, col] = float(base.loc[0, col]) + 1e-7
            with self.subTest(column=col), self.assertRaises(AssertionError):
                assert_golden_matches(_sample_golden_payload(mutated), recorded)

    def test_rejects_large_stat_drift_above_absolute_cap(self) -> None:
        base = _sample_granger_table()
        base.loc[1, "wald"] = 105.38347048464223
        recorded = _sample_golden_payload(base)
        for delta in (1e-6, 1e-7):
            mutated = base.copy()
            mutated.loc[1, "wald"] = float(base.loc[1, "wald"]) + delta
            with self.subTest(source="synthetic", delta=delta), self.assertRaises(AssertionError):
                assert_golden_matches(_sample_golden_payload(mutated), recorded)

        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        wald_idx = CONTINUOUS_TABLE_COLUMNS.index("wald")
        table_key, row_idx, max_wald = max(
            (
                (key, idx, float(row[wald_idx]))
                for key, rows in golden["table_values"].items()
                for idx, row in enumerate(rows)
            ),
            key=lambda item: item[2],
        )
        self.assertGreater(max_wald, 100.0)
        for delta in (1e-6, 1e-7):
            mutated_golden = copy.deepcopy(golden)
            mutated_golden["table_values"][table_key][row_idx][wald_idx] += delta
            with self.subTest(source="recorded_golden", delta=delta), self.assertRaises(AssertionError):
                assert_golden_matches(mutated_golden, golden)

    def test_rejects_zeroing_and_relative_drift_on_tiny_positive_probabilities(self) -> None:
        base = _sample_granger_table()
        base.loc[1, "p_F"] = 9.370166233368968e-14
        base.loc[1, "p_ols"] = 6.305713423789609e-13
        recorded = _sample_golden_payload(base)

        for col in ("p_F", "p_ols"):
            zeroed = base.copy()
            zeroed.loc[1, col] = 0.0
            with self.subTest(source="synthetic_zero", column=col), self.assertRaises(AssertionError):
                assert_golden_matches(_sample_golden_payload(zeroed), recorded)

            rel_drifted = base.copy()
            rel_drifted.loc[1, col] = float(base.loc[1, col]) * (1.0 + 1e-7)
            with self.subTest(source="synthetic_rel", column=col), self.assertRaises(AssertionError):
                assert_golden_matches(_sample_golden_payload(rel_drifted), recorded)

        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        for col in ("p_F", "p_ols"):
            col_idx = CONTINUOUS_TABLE_COLUMNS.index(col)
            zeroed_all = copy.deepcopy(golden)
            zeroed_count = 0
            for rows in zeroed_all["table_values"].values():
                for row in rows:
                    if 0.0 < row[col_idx] < 1e-8:
                        row[col_idx] = 0.0
                        zeroed_count += 1
            self.assertGreater(zeroed_count, 0)
            with self.subTest(source="recorded_golden_zero_all", column=col), self.assertRaises(AssertionError):
                assert_golden_matches(zeroed_all, golden)

    def test_rejects_stringified_count_tokens_in_n_obs_and_df_resid(self) -> None:
        base = _sample_granger_table()
        cases = (
            ("n_obs", 0, "110.0"),
            ("n_obs", 0, "110"),
            ("n_obs", 3, "nan"),
            ("n_obs", 3, None),
            ("df_resid", 0, "93.0"),
            ("df_resid", 0, "93"),
            ("df_resid", 3, "nan"),
            ("df_resid", 3, None),
        )
        for col, row_idx, bad_value in cases:
            mutated = base.copy()
            mutated[col] = mutated[col].astype(object)
            mutated.loc[row_idx, col] = bad_value
            with (
                self.subTest(column=col, row_idx=row_idx, value=bad_value),
                self.assertRaises(TypeError),
            ):
                discrete_tables_digest({(0, 1): mutated})

    def test_rejects_producer_side_column_rename_with_values_and_positions_preserved(self) -> None:
        base = _sample_granger_table()
        for old_name, new_name in (("cause", "source"), ("wald", "wald_stat")):
            renamed = base.rename(columns={old_name: new_name})
            renamed_cols = tuple(renamed.columns)
            self.assertEqual(len(renamed_cols), len(base.columns))
            self.assertEqual(renamed.to_numpy().shape, base.to_numpy().shape)
            with self.subTest(mode="producer_only", old=old_name, new=new_name):
                with self.assertRaises(ValueError):
                    discrete_tables_digest({(0, 1): renamed})
                with self.assertRaises(ValueError):
                    extract_table_values({(0, 1): renamed})
            with (
                self.subTest(mode="producer_and_schema_co_rename", old=old_name, new=new_name),
                patch.object(graph_parallel, "TABLE_COLUMNS", renamed_cols),
            ):
                fresh = _load_fresh_golden_module()
                with self.assertRaises(ValueError):
                    fresh.discrete_tables_digest({(0, 1): renamed})
                with self.assertRaises(ValueError):
                    fresh.extract_table_values({(0, 1): renamed})

    def test_rejects_single_fixedb_draw_flip_in_p_raw(self) -> None:
        base = _sample_granger_table()
        mutated = base.copy()
        mutated.loc[0, "p_raw"] = float(base.loc[0, "p_raw"]) + 1.0 / 200_001.0
        with self.assertRaises(AssertionError):
            assert_golden_matches(_sample_golden_payload(mutated), _sample_golden_payload(base))

    def test_rejects_cancelling_drift_and_row_value_swaps(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)

        cancelling = base.copy()
        cancelling.loc[0, "stat"] = float(base.loc[0, "stat"]) + 1e-6
        cancelling.loc[1, "stat"] = float(base.loc[1, "stat"]) - 1e-6
        with self.assertRaises(AssertionError):
            assert_golden_matches(_sample_golden_payload(cancelling), recorded)

        swapped = base.copy()
        swapped.loc[0, "stat"], swapped.loc[1, "stat"] = base.loc[1, "stat"], base.loc[0, "stat"]
        with self.assertRaises(AssertionError):
            assert_golden_matches(_sample_golden_payload(swapped), recorded)

    def test_rejects_nan_or_infinite_corruption_in_continuous_cells(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)
        for bad_value in (np.nan, np.inf, -np.inf):
            mutated = base.copy()
            mutated.loc[0, "stat_primary"] = bad_value
            with self.subTest(bad_value=bad_value):
                self.assertNotEqual(
                    discrete_tables_digest({(0, 1): mutated}),
                    recorded["tables_discrete_digest"],
                )
                with self.assertRaises((AssertionError, ValueError)):
                    assert_golden_matches(_sample_golden_payload(mutated), recorded)

        stray_finite = base.copy()
        stray_finite.loc[2, "stat_primary"] = 0.0
        self.assertNotEqual(
            discrete_tables_digest({(0, 1): stray_finite}),
            recorded["tables_discrete_digest"],
        )

    def test_rejects_every_discrete_table_mutation_with_exact_digest(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)
        mutations: list[tuple[str, pd.DataFrame]] = []
        for label, row_idx, col, value in (
            ("fold_id", 0, "fold_id", 1),
            ("h", 0, "h", 3),
            ("cause", 0, "cause", "X"),
            ("effect", 0, "effect", "Y"),
            ("status", 2, "status", "rank_deficient"),
            ("n_obs_int", 0, "n_obs", 109.0),
            ("n_obs_frac", 0, "n_obs", 110.5),
            ("n_obs_nan", 3, "n_obs", 0.0),
            ("df_resid", 0, "df_resid", 92.0),
            ("reference", 0, "reference", "fixedb"),
        ):
            mutated = base.copy()
            mutated.loc[row_idx, col] = value
            mutations.append((label, mutated))

        reordered_rows = base.iloc[[1, 0, 2, 3]].reset_index(drop=True)
        mutations.append(("row_order", reordered_rows))

        for label, mutated in mutations:
            with self.subTest(mutation=label):
                self.assertNotEqual(
                    discrete_tables_digest({(0, 1): mutated}),
                    recorded["tables_discrete_digest"],
                )
                with self.assertRaises(AssertionError):
                    assert_golden_matches(_sample_golden_payload(mutated), recorded)

        reordered_cols = base[list(reversed(base.columns))]
        with self.assertRaises(ValueError):
            discrete_tables_digest({(0, 1): reordered_cols})

    def test_rejects_edge_and_non_table_exact_key_mutations(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)

        top_level_keys = (
            "frozen_config_sha256",
            "flags_digest",
            "edges_digest",
            "edge_cache_coverage",
            "fixedb_keys",
        )
        for key in top_level_keys:
            mutated = copy.deepcopy(recorded)
            mutated[key] = ["999,4"] if key == "fixedb_keys" else "tampered"
            with self.subTest(key=key), self.assertRaises(AssertionError):
                assert_golden_matches(mutated, recorded)

        for key in ("raw_edges", "final_edges", "fallback", "n_edges"):
            mutated = copy.deepcopy(recorded)
            horizon = mutated["folds"]["0"]["horizons"]["1"]
            horizon[key] = (not horizon[key]) if key == "fallback" else (99 if key == "n_edges" else "tampered")
            with self.subTest(horizon_key=key), self.assertRaises(AssertionError):
                assert_golden_matches(mutated, recorded)

    def test_rejects_structural_table_values_mismatches(self) -> None:
        base = _sample_granger_table()
        recorded = _sample_golden_payload(base)

        missing_key = copy.deepcopy(recorded)
        missing_key["table_values"] = {}
        with self.assertRaises(AssertionError):
            assert_golden_matches(missing_key, recorded)

        dropped_row = copy.deepcopy(recorded)
        dropped_row["table_values"]["0,1"] = dropped_row["table_values"]["0,1"][:-1]
        with self.assertRaises(AssertionError):
            assert_golden_matches(dropped_row, recorded)

        non_finite_value = copy.deepcopy(recorded)
        non_finite_value["table_values"]["0,1"][0][0] = float("nan")
        with self.assertRaises(AssertionError):
            assert_golden_matches(non_finite_value, recorded)

    def test_reports_exact_nested_paths_when_fold_or_horizon_keys_differ(self) -> None:
        recorded = _sample_golden_payload(_sample_granger_table())
        mutated = copy.deepcopy(recorded)
        mutated["folds"]["0"]["rep"] = "tampered-rep"
        mutated["folds"]["0"]["horizons"]["1"]["raw_edges"] = "tampered-edges"
        del mutated["folds"]["0"]["z"]
        with self.assertRaises(AssertionError) as ctx:
            assert_golden_matches(mutated, recorded)
        message = str(ctx.exception)
        self.assertIn("folds.0.rep", message)
        self.assertIn("folds.0.z", message)
        self.assertIn("folds.0.horizons.1.raw_edges", message)


class GraphMarkerTests(unittest.TestCase):
    def test_every_graph_marker_names_exactly_one_line_of_the_module(self) -> None:
        lines = Path(str(arm1_graph.__file__)).read_text(encoding="utf-8").splitlines()
        for block in GRAPH_BLOCK_MARKERS:
            hits = [line for line in lines if (line == block.marker if block.kind == "constant" else line.startswith(block.marker))]
            with self.subTest(name=block.name):
                self.assertEqual(len(hits), 1)


class Invariant9Tests(unittest.TestCase):
    def test_truncate_to_lag_drops_months_past_the_last_visible_one(self) -> None:
        for lag, last_visible in ((2, "2020-04"), (1, "2020-05")):
            monthly = pd.DataFrame({
                "ref_month": pd.period_range("2020-01", "2020-06", freq="M"),
                "value": 1.0,
            })
            with self.subTest(lag=lag):
                kept = asof_history.truncate_to_lag(monthly, ASOF, lag)
                self.assertEqual(kept["ref_month"].max(), pd.Period(last_visible, "M"))
                self.assertEqual(len(kept), len(monthly) - lag)

    def history(self, lags: dict[str, int]) -> pd.DataFrame:
        events = {series: monthly_events("2020-06") for series in lags}
        wide, _flags = asof_history.monthly_history_asof(
            events, ASOF, {s: policy(lag) for s, lag in lags.items()},
            {s: "1990-01-01" for s in lags}, fallback=True,
        )
        return wide.loc[: ASOF.to_period("M")]

    def test_histories_built_with_the_frozen_lags_pass(self) -> None:
        frozen = {"A": 2, "B": 2}
        self.assertEqual(assert_publication_lags(self.history(frozen), ASOF, frozen, {}), frozenset())

    def test_a_series_whose_lag_is_shorter_than_frozen_is_a_look_ahead(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "Look-ahead"):
            assert_publication_lags(self.history({"A": 2, "B": 1}), ASOF, {"A": 2, "B": 2}, {})

    def test_a_series_whose_lag_is_longer_than_frozen_needs_a_frozen_record(self) -> None:
        with self.assertRaisesRegex(ContractViolation, "frozen record"):
            assert_publication_lags(self.history({"A": 2, "B": 3}), ASOF, {"A": 2, "B": 2}, {})


if __name__ == "__main__":
    unittest.main()
