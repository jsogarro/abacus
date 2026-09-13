"""Actual fixed-model fits and information-set checks for the development pilot."""
import copy
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from test_integration import cell_namespace


class DevelopmentBaselineTests(unittest.TestCase):
    def setUp(self):
        self.ns = cell_namespace()
        self.data = self.ns["make_synthetic_cache"](T=110)
        self.fold = dict(train=(0, 70), val=(70, 85), test=(85, 89))

    def inputs(self, data=None, fold=None, target="cpi"):
        data, fold = data or self.data, fold or self.fold
        datasets = self.ns["make_fold_datasets"](data, fold, 4, [target])[target]
        return data, fold, data["target_specs"][target], datasets, 42

    def require_xgboost(self):
        try:
            import xgboost
        except ImportError:
            if os.getenv("ABACUS_REQUIRE_BASELINES") == "1":
                self.fail("CI requires actual XGBoost fits; install requirements-ci.txt")
            self.skipTest("optional XGBoost absent; fail-visible behavior tested separately")
        return xgboost

    def test_actual_xgboost_receives_exact_model_windows_and_aux(self):
        xgboost = self.require_xgboost()
        args = self.inputs()
        model = xgboost.XGBRegressor(n_estimators=50, max_depth=2, learning_rate=.05,
            reg_lambda=1., subsample=1., colsample_bytree=1., tree_method="hist", n_jobs=1, random_state=42)
        with patch("xgboost.XGBRegressor", return_value=model) as constructor, \
                patch.object(model, "fit", wraps=model.fit) as fit, \
                patch.object(model, "predict", wraps=model.predict) as predict:
            predictions, status = self.ns["development_baselines"](*args)
        for dataset, supplied in ((args[3]["train"], fit.call_args.args[0]),
                                   (args[3]["test"], predict.call_args.args[0])):
            expected = np.stack([np.r_[dataset[i][0].numpy().ravel(), dataset[i][3].numpy()] for i in range(len(dataset))])
            np.testing.assert_array_equal(supplied, expected)
            self.assertEqual(supplied.shape[1], 4 * self.data["X"].shape[1] * 7 + 5)
        self.assertEqual(constructor.call_args.kwargs["n_estimators"], 50)
        np.testing.assert_array_equal(fit.call_args.args[1], args[2]["y"][args[3]["train"].ts])
        self.assertEqual(status["xgboost"]["status"], "completed")
        self.assertTrue(np.isfinite(predictions["xgboost"]).all())
        self.assertEqual(status["xgboost"]["training_identity_hash"], self.ns["canonical_hash"](
            self.ns["forecast_ids"](self.data, args[2], args[3]["train"].ts)))
        self.assertIn("ST-GNN selects epochs", status["xgboost"]["tuning_policy"])

    def test_actual_sarima_frozen_parameters_and_release_gap(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAXResults
        apply = SARIMAXResults.apply
        calls, forecasts = [], []
        def spy(fitted, history, **kwargs):
            calls.append((fitted.params.copy(), history.copy(), kwargs))
            state = apply(fitted, history, **kwargs)
            forecast = state.forecast
            def forecast_spy(steps=1, **forecast_kwargs):
                result = forecast(steps=steps, **forecast_kwargs)
                forecasts.append((steps, np.asarray(result)[-1]))
                return result
            state.forecast = forecast_spy
            return state
        args = self.inputs()
        with patch.object(SARIMAXResults, "apply", spy):
            predictions, status = self.ns["development_baselines"](*args)
        sarima = status["sarima"]
        self.assertEqual(sarima["status"], "completed", sarima)
        self.assertEqual(len(calls), len(args[3]["test"]))
        for (params, history, kwargs), t, origin in zip(calls, args[3]["test"].ts, sarima["origins"]):
            self.assertEqual(kwargs, {"refit": False})
            np.testing.assert_array_equal(params, calls[0][0])
            np.testing.assert_array_equal(history, self.ns["disclosed_history"](args[2], self.data["time_index"][t]).value)
            self.assertEqual(origin["parameter_hash"], sarima["parameter_hash"])
            self.assertEqual(origin["forecast_steps"], 2)
        self.assertTrue(np.isfinite(predictions["sarima"]).all())
        self.assertEqual([steps for steps, _ in forecasts], [2] * len(calls))
        np.testing.assert_array_equal(predictions["sarima"], [value for _, value in forecasts])
        self.assertEqual(sarima["fit_cutoff"], str(self.data["time_index"][70]))

    def test_future_source_revision_does_not_change_either_prediction(self):
        self.require_xgboost()
        original, status = self.ns["development_baselines"](*self.inputs())
        changed = copy.deepcopy(self.data)
        # The revision is a new publication, never an overwrite of original truth.
        revision = changed["source_events"].iloc[[30]].copy()
        revision["known_at"] = self.data["time_index"][100]
        revision["value"] *= 10
        revision["version"] = "future-revision"
        changed["source_events"] = pd.concat([changed["source_events"], revision], ignore_index=True)
        changed["X"] = self.ns["causal_node_features"](changed["source_events"], changed["time_index"],
            changed["node_names"], changed["source_kinds"], changed["source_frequencies"])
        hist_revision = changed["target_specs"]["cpi"]["history_events"].iloc[[10]].copy()
        hist_revision["known_at"] = self.data["time_index"][100]
        hist_revision["value"] = 100.
        hist_revision["version"] = "future-target-revision"
        changed["target_specs"]["cpi"]["history_events"] = pd.concat([
            changed["target_specs"]["cpi"]["history_events"], hist_revision], ignore_index=True)
        predictions, revised = self.ns["development_baselines"](*self.inputs(changed))
        for name in ("sarima", "xgboost"):
            np.testing.assert_array_equal(predictions[name], original[name])
            self.assertEqual(revised[name]["training_input_hash"], status[name]["training_input_hash"])

    def test_unsupported_modes_short_sample_and_missing_dependencies_are_visible(self):
        for key, value in (("series", "GDPC1"), ("lead", 2), ("frequency", "quarterly"), ("units", "percent")):
            args = list(self.inputs())
            args[2] = dict(args[2], **{key: value})
            predictions, statuses = self.ns["development_baselines"](*args)
            self.assertTrue(all(row["status"] == "unsupported" for row in statuses.values()))
            self.assertTrue(all(np.isnan(p).all() for p in predictions.values()))
        args = self.inputs(fold=dict(train=(0,32), val=(32,44), test=(44,48)))
        _, statuses = self.ns["development_baselines"](*args)
        self.assertEqual(statuses["sarima"]["status"], "short_sample")
        with patch.dict("sys.modules", {"xgboost": None, "statsmodels.tsa.statespace.sarimax": None}):
            predictions, statuses = self.ns["development_baselines"](*self.inputs())
        self.assertTrue(all(row["status"] == "dependency_missing" for row in statuses.values()))
        self.assertTrue(all(np.isnan(p).all() for p in predictions.values()))

    def test_nonconvergence_and_cutoff_violation_fail_visible(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        actual_fit = SARIMAX.fit
        def failed_fit(model, **kwargs):
            result = actual_fit(model, **kwargs)
            result.mle_retvals["converged"] = False
            return result
        with patch.object(SARIMAX, "fit", failed_fit):
            predictions, statuses = self.ns["development_baselines"](*self.inputs())
        self.assertEqual(statuses["sarima"]["status"], "nonconvergence")
        self.assertTrue(np.isnan(predictions["sarima"]).all())
        args = list(self.inputs())
        args[2] = copy.deepcopy(args[2])
        args[2]["known_at"][args[3]["train"].ts[0]] = self.data["time_index"][90].to_datetime64()
        with self.assertRaisesRegex(ValueError, "exceeds common cutoff"):
            self.ns["development_baselines"](*args)

    def test_missing_fold_cannot_masquerade_as_full_coverage(self):
        # Only neural predictions are substituted: exercise actual baseline dispatch/aggregation.
        self.require_xgboost()
        self.ns["CFG"].DO_ABLATION = self.ns["CFG"].DO_H4 = False
        self.ns["CFG"].N_SEEDS = 1
        def ensemble(factory, fds, edges, active, targets, epochs, bs):
            ens, spread = {}, {}
            for target in targets:
                truth = fds[target]["test"].y[fds[target]["test"].ts]
                ens[target] = (truth, truth + .01)
                spread[target] = np.array([truth + .01])
            return ens, spread, None
        import torch
        self.ns.update(train_predict_ensemble=ensemble,
                       build_fold_edges=lambda *args: (torch.empty((2,0), dtype=torch.long), torch.empty(0, dtype=torch.long), None),
                       apply_graph_mode=lambda mode, ei, et, n: (ei, et),
                       compute_rmse=lambda a,b: float(np.mean((np.asarray(a)-np.asarray(b))**2)**.5),
                       compute_mae=lambda a,b: float(np.mean(np.abs(np.asarray(a)-np.asarray(b)))),
                       directional_accuracy=lambda a,b: 0.)
        folds = [self.fold, dict(train=(0,74), val=(74,89), test=(89,93))]
        actual = self.ns["run_baselines"]
        def missing(*args, **kwargs):
            actual(*args, **kwargs)
            if kwargs["fold_idx"] == 0:
                self.ns["EXT_RESULTS"][:] = [r for r in self.ns["EXT_RESULTS"] if r["model"] != "xgboost"]
        full = self.ns["run_experiment"](self.data, folds, ["cpi"], epochs=1)
        for model in ("sarima", "xgboost"):
            self.assertTrue(full["bench_metrics"]["cpi"][model]["full_coverage"])
            self.assertEqual(full["bench_metrics"]["cpi"][model]["n_paired"], 8)
        self.ns["run_baselines"] = missing
        partial = self.ns["run_experiment"](self.data, folds, ["cpi"], epochs=1)
        metric = partial["bench_metrics"]["cpi"]["xgboost"]
        self.assertFalse(metric["full_coverage"])
        self.assertEqual(metric["n_expected"], 8)
        self.assertEqual(metric["n_paired"], 4)
        self.assertTrue(np.isfinite(metric["mase"]))
        self.assertTrue(np.isnan(partial["bench_mase"]["cpi"]["xgboost"]))

    def test_missing_months_are_never_interpolated(self):
        args = list(self.inputs())
        args[3]["train"].ts.remove(35)
        predictions, statuses = self.ns["development_baselines"](*args)
        self.assertEqual(statuses["sarima"]["status"], "fit_failed")
        self.assertIn("consecutive", statuses["sarima"]["reason"])
        self.assertTrue(np.isnan(predictions["sarima"]).all())
        args = list(self.inputs())
        args[2] = copy.deepcopy(args[2])
        # A missing disclosed history month is a different failure from a training gap.
        args[2]["history_events"] = args[2]["history_events"].drop(args[2]["history_events"].index[5])
        predictions, statuses = self.ns["development_baselines"](*args)
        self.assertEqual(statuses["sarima"]["status"], "partial")
        self.assertTrue(all(row["status"] == "unsupported_timing" for row in statuses["sarima"]["origins"]))
        self.assertTrue(np.isnan(predictions["sarima"]).all())
