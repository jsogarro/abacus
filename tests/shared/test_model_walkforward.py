"""Tasks 6a.0.1, 6a.2.1, 6a.2.2, 6a.2.6: run matrix, OOS execution loop, λ contrast, seed ensembling."""
import dataclasses
import functools
import inspect
import math
import pickle
import platform
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch import nn

from _walkforward import state_fingerprint
from test_model_decomposition import wired_design, wired_fold
from abacus_core.experiment_contracts import Forecast
from abacus_core.model import decomposition as decomp
from abacus_core.model.aux_labels import AuxiliaryLabels
from abacus_core.model.ar_skip import ArHead, build_ar_design
from abacus_core.model.decomposition import SpreadExclusion
from abacus_core.model.loss import supervised_loss
from abacus_core.model.training import fit_fixed_epochs, make_optimizer
from abacus_core.model.tensors import FEATURE_NAMES, OBSERVED, PanelTensor
from test_model_run_specs import folds_for
from abacus_core.model import fold_fit, run_specs, walkforward
from abacus_core.model.run_specs import test_fold_ids
from abacus_core.model.walkforward import (
    CASES, RunSpec, build_fold_inputs, build_joint_fold_inputs, build_joint_fold_inputs_from_histories,
    build_model, enumerate_runs,
    ensemble, fit_one, inputs_digest, run_matrix,
)
from abacus_core.seeding import SEEDS
from abacus_core.timing import scoreable_validation_origins
from abacus_core.timing import FoldWindow, TimingPolicy

NODES = ("CPI", "A", "B", "C")
EDGES = (torch.tensor([[1, 2, 3], [0, 0, 1]]), torch.zeros(3, dtype=torch.int64))
SMALL = {"hidden": 16, "lr": 3e-3, "dropout": 0.1, "epochs": 20}   # the smallest approved model (spec A.11.1)


def setUpModule():
    global _previous
    _previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def tearDownModule():
    torch.use_deterministic_algorithms(_previous[0])
    torch.set_num_threads(_previous[1])


def fold(h=1, fold_id=0, train=24, test=3, purge=None):
    embargo = max(3, h - 1)
    purge = h if purge is None else purge
    gap = purge + embargo
    months = tuple(pd.date_range("2000-01-31", periods=train + gap + test, freq="ME"))
    policy = TimingPolicy(validation_months=0, test_months=test, embargo_months=embargo, purge_months=purge)
    return FoldWindow(
        train_positions=tuple(range(train)), validation_positions=(),
        test_positions=tuple(range(train + gap, len(months))),
        purge_positions=tuple(range(train, train + purge)), embargo_positions=tuple(range(train + purge, train + gap)),
        month_ends=months, policy_identity=policy.identity, fold_id=fold_id,
    )


def inputs(h=1, fold_id=0, *, aux="none", head=False, absent_until=0, arm="arm1", purge=None, edges=EDGES,
           train=24, test=3, nan_cpi=(), **membership):
    """A 4-node synthetic fold. ``aux``: none (K = 1), masked (K = 4, no auxiliary label), labelled (K = 4)."""
    window = fold(h, fold_id, train=train, test=test, purge=purge)
    months = len(window.month_ends)
    gen = torch.Generator().manual_seed(100 + fold_id)
    features = torch.randn(months, len(NODES), len(FEATURE_NAMES), generator=gen)
    features[..., OBSERVED] = 1.0
    features[:absent_until, 2] = 0.0                                 # node B unobserved before this month
    panel = PanelTensor(features, pd.PeriodIndex(window.month_ends, freq="M"), NODES)
    cpi = torch.randn(months, generator=gen)
    cpi[list(nan_cpi)] = math.nan
    if aux == "none":
        targets, nodes = cpi, (0,)
    else:
        extra = torch.randn(months, 3, generator=gen) if aux == "labelled" else torch.full((months, 3), math.nan)
        targets, nodes = torch.cat([cpi[:, None], extra], dim=1), (0, 1, 2, 3)
    kwargs = dict(membership)
    if head:
        kwargs = {"make_head": functools.partial(nn.Linear, 2, 1), "head_features": torch.randn(months, 2, generator=gen)}
    return build_fold_inputs(window, h, {p: panel for p in range(months)}, targets, nodes, *edges, arm=arm, **kwargs)


def excluded(window, position, reason="missing_history"):
    return SpreadExclusion(position=position, month=window.month_ends[position].to_period("M"), reason=reason)


def spec(case="cpi_only", *, seed=0, h=1, fold_id=0, arm="arm1", **hyper):
    lam = 0.0 if case == "cpi_only" else 0.2
    return RunSpec(case=case, arm=arm, horizon=h, fold_id=fold_id, seed=seed, lam=lam, **(SMALL | hyper))


def bits(t):
    return t.detach().contiguous().view(torch.int32)


class RunSpecImportTests(unittest.TestCase):
    def test_old_imports_are_the_run_specs_objects(self):
        for name in ("CASES", "ARMS", "LAMBDA", "RunSpec", "enumerate_runs", "budget_hours"):
            with self.subTest(name=name):
                self.assertIs(getattr(walkforward, name), getattr(run_specs, name))
        self.assertEqual(walkforward.ZERO_GRAPH_ARM, "arm5")
        self.assertEqual(walkforward.MODEL_ID, "stgnn")

    def test_oos_specs_selected_by_test_fold_ids_hold_no_validation_id(self):
        for h in (1, 3, 6, 12):
            with self.subTest(h=h):
                folds = folds_for(h)
                validation = set(scoreable_validation_origins(folds, h).fold_ids)
                specs = enumerate_runs(horizons=(h,), fold_ids=test_fold_ids(folds))
                self.assertTrue(validation)
                self.assertFalse({s.fold_id for s in specs} & validation)
                self.assertEqual({s.fold_id for s in specs}, set(test_fold_ids(folds)))


class FitTests(unittest.TestCase):
    def test_refit_is_bit_identical_and_seed_matters(self):          # PR-19.6
        data = inputs()
        first, again, other = fit_one(spec(), data), fit_one(spec(), data), \
            fit_one(spec(seed=1), data)
        self.assertEqual(first.losses, again.losses)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in again.forecasts])
        self.assertTrue(torch.equal(bits(first.h0), bits(again.h0)))
        self.assertNotEqual([f.value for f in first.forecasts], [f.value for f in other.forecasts])

    def test_headless_inputs_refuse_a_tuned_head(self):               # no AR head ran, so none may be recorded
        for change in (dict(short_lag_count=6), dict(volatility_window=6)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "no AR head"):
                fit_one(spec(**change), inputs())
        fit_one(spec(), inputs())                               # today's defaults still fit headless

    def test_fresh_state_per_fit(self):                              # the 2.2.2 rule on the real model
        data = inputs()
        torch.manual_seed(0)
        baseline = state_fingerprint(build_model(spec(), data))
        fit_one(spec(), data)
        torch.manual_seed(0)
        self.assertEqual(state_fingerprint(build_model(spec(), data)), baseline)

    def test_forecasts_follow_the_contract(self):
        data = inputs(h=6)
        result = fit_one(spec(h=6, seed=2), data)
        self.assertEqual(len(result.forecasts), len(data.fold.test_positions))
        for forecast, origin in zip(result.forecasts, data.fold.test_origins):
            self.assertIsInstance(forecast, Forecast)
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(6))
            self.assertEqual((forecast.model_id, forecast.arm, forecast.seed), ("stgnn", "arm1", 2))
            self.assertTrue(math.isfinite(forecast.value))
        self.assertEqual(len(result.losses), SMALL["epochs"])
        n_test = len(data.fold.test_positions)
        self.assertEqual(tuple(result.h0.shape), (n_test, len(NODES), SMALL["hidden"]))
        self.assertEqual([tuple(a.shape) for a in result.attention], [(n_test, 3)] * 2)
        self.assertEqual([tuple(e.shape) for e in result.embeddings], [(n_test, len(NODES), SMALL["hidden"])] * 2)

    def test_predicts_in_eval_mode(self):                             # dropout off at the test origins
        calls, forward = [], nn.Dropout.forward

        def record(module, x):
            calls.append((torch.is_grad_enabled(), module.training))
            return forward(module, x)

        with mock.patch.object(nn.Dropout, "forward", autospec=True, side_effect=record):
            fit_one(spec(), inputs(head=True))
        self.assertIn((False, False), calls)
        self.assertNotIn((False, True), calls)

    def test_no_validation_input(self):                              # PR-3.8
        names = set(inspect.signature(fit_one).parameters) | set(inspect.signature(run_matrix).parameters)
        self.assertFalse({n for n in names if "valid" in n or "early" in n or "patience" in n})

    def test_cpi_only_equals_forecast_all_with_auxiliary_masked(self):   # #77, D-062, A-11
        cpi_only = fit_one(spec("cpi_only"), inputs(aux="none"))
        masked = fit_one(spec("forecast_all"), inputs(aux="masked"))
        self.assertEqual(cpi_only.losses, masked.losses)
        self.assertEqual([f.value for f in cpi_only.forecasts], [f.value for f in masked.forecasts])
        self.assertTrue(torch.equal(bits(cpi_only.h0), bits(masked.h0)))

    def test_forecast_all_differs_from_cpi_only_on_the_same_inputs(self):   # K > 1 path; D-062
        data = inputs(aux="labelled")
        cpi_only = fit_one(spec("cpi_only"), data)
        forecast_all = fit_one(spec("forecast_all"), data)
        self.assertTrue(all(math.isfinite(f.value) for f in forecast_all.forecasts))
        self.assertNotEqual(cpi_only.losses, forecast_all.losses)

    def test_cpi_only_unchanged_by_attached_aux(self):               # D-062 extended: lambda = 0 makes the labels inert
        k1 = fit_one(spec("cpi_only"), inputs(aux="none"))
        labelled = fit_one(spec("cpi_only"), inputs(aux="labelled"))
        self.assertEqual(k1.losses, labelled.losses)
        self.assertEqual([f.value for f in k1.forecasts], [f.value for f in labelled.forecasts])
        self.assertTrue(torch.equal(bits(k1.h0), bits(labelled.h0)))

    def test_fit_one_refuses_a_test_period_fold_without_a_freeze_digest(self):   # PR-3.12: the gate sits under run_matrix
        test_inputs = inputs(train=124)                              # the forecast block starts in 2010, a test fold (PR-3.9)
        self.assertGreaterEqual(test_inputs.fold.month_ends[test_inputs.fold.test_positions[0]], run_specs._TEST_START)
        s = spec()
        with self.assertRaisesRegex(ValueError, "freeze"):
            fit_one(s, test_inputs)
        with self.assertRaisesRegex(ValueError, "freeze"):
            run_matrix([s], lambda key: test_inputs)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fit_one(s, test_inputs, freeze_digest="not-a-digest")
        result = fit_one(s, test_inputs, freeze_digest="0" * 64)
        self.assertTrue(np.isfinite(result.losses).all())
        self.assertTrue(np.isfinite(run_matrix([s], lambda key: test_inputs, freeze_digest="0" * 64)[0].losses).all())
        self.assertTrue(np.isfinite(fit_one(s, inputs()).losses).all())   # a pre-2010 fold fits with no digest

    def test_target_scale_skips_absent_nodes(self):                  # D-052: a label counts only if its node is present
        data = inputs(aux="labelled", absent_until=12)
        cpi_only = inputs(aux="labelled")
        rows = [p for p in data.fold.train_positions if p >= 12]
        gen = torch.Generator().manual_seed(100)
        torch.randn(len(data.fold.month_ends), len(NODES), len(FEATURE_NAMES), generator=gen)
        torch.randn(len(data.fold.month_ends), generator=gen)
        labels = torch.randn(len(data.fold.month_ends), 3, generator=gen)[rows, 1].double()
        self.assertAlmostEqual(float(data.scale.mean[2]), float(labels.mean()), places=6)
        self.assertNotAlmostEqual(float(data.scale.mean[2]), float(cpi_only.scale.mean[2]), places=6)
        self.assertEqual(float(data.scale.mean[1]), float(cpi_only.scale.mean[1]))

    def test_linear_head_is_fresh_and_trained(self):                 # heads enter as factories, never instances
        data = inputs(head=True)
        first, again = fit_one(spec(), data), fit_one(spec(), data)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in again.forecasts])
        bare = fit_one(spec(), inputs())
        self.assertNotEqual([f.value for f in first.forecasts], [f.value for f in bare.forecasts])

    def test_arm5_returns_no_graph_outputs(self):                    # D-061
        result = fit_one(spec(arm="arm5"), inputs(arm="arm5"))
        self.assertEqual((result.attention, result.embeddings), ((), ()))

    def test_origin_step_outputs_own_their_memory(self):             # a slice view would keep all T steps alive
        result = fit_one(spec(), inputs())
        for tensor in (result.h0, *result.attention, *result.embeddings):
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())

    def test_leak_guard(self):                                      # samples must sit in their own block
        data = inputs()
        with self.assertRaises(ValueError):
            dataclasses.replace(data, test=data.train)
        with self.assertRaises(ValueError):
            dataclasses.replace(data, train=data.test)

    def test_training_labels_stay_out_of_the_gap(self):              # PR-3.4 purge, PR-19.3
        data = inputs(h=3, purge=1)                                  # purge shorter than h: the filter must act
        dropped = sorted(set(data.fold.train_positions) - set(data.train.origin.tolist()))
        self.assertEqual(dropped, list(data.fold.train_positions[-3:]))
        full = inputs(h=3, purge=3)
        with self.assertRaises(ValueError):                          # 24 origins, three of whose labels reach the gap
            dataclasses.replace(data, train=full.train)

    def test_inputs_digest_covers_the_data(self):                    # the run identity names what was fitted
        base = fit_one(spec(), inputs()).inputs_digest
        self.assertEqual(base, fit_one(spec(seed=1), inputs()).inputs_digest)
        other_graph = (torch.tensor([[1, 2], [0, 0]]), torch.zeros(2, dtype=torch.int64))
        for variant in (inputs(head=True), inputs(edges=other_graph), inputs(aux="masked"), inputs(absent_until=3)):
            self.assertNotEqual(fit_one(spec(), variant).inputs_digest, base)

    @staticmethod
    def with_coefficients(data, weight, calls=None):                 # same features, a deterministic head start
        def make():
            if calls is not None:
                calls.append(1)
            head = nn.Linear(2, 1)
            head.weight.data.fill_(weight), head.bias.data.fill_(0.0)
            return head
        return dataclasses.replace(data, make_head=make)

    def test_digest_names_the_initial_head_coefficients(self):
        base = inputs(head=True)
        half, again, quarter = (fit_one(spec(), self.with_coefficients(base, w)).inputs_digest
                                for w in (0.5, 0.5, 0.25))
        self.assertEqual(half, again)
        self.assertNotEqual(half, quarter)

    def test_digest_is_of_the_weights_before_any_update(self):
        data = self.with_coefficients(inputs(head=True), 0.5)
        result = fit_one(spec(), data)
        self.assertEqual(result.inputs_digest, inputs_digest(data, initial_head_state=data.make_head().state_dict()))

    def test_digest_covers_every_state_field(self):
        data = self.with_coefficients(inputs(head=True), 0.5)
        state = data.make_head().state_dict()
        base = inputs_digest(data, initial_head_state=state)
        window = fold(h=1, test=4)
        middle = window.test_positions[1]
        kept = [p for p in window.test_positions if p != middle]
        flagged = inputs(test=4, nan_cpi=(middle,), test_positions=kept, test_exclusions=(excluded(window, middle),))
        detailed = dataclasses.replace(flagged, test_exclusions=(dataclasses.replace(excluded(window, middle), detail="x"),))
        self.assertNotEqual(inputs_digest(flagged), inputs_digest(detailed))
        variants = {
            "dtype": {k: v.view(torch.int32) for k, v in state.items()},      # same bytes, another dtype
            "key": {"renamed." + k: v for k, v in state.items()},
            "shape": {**state, "weight": state["weight"].reshape(2, 1)},
        }
        for name, variant in variants.items():
            self.assertNotEqual(inputs_digest(data, initial_head_state=variant), base, name)
        wide = {"weight": torch.arange(6.0).reshape(2, 3).t(), "bias": torch.zeros(1)}      # a non-contiguous view
        copied = {**wide, "weight": wide["weight"].contiguous()}
        self.assertFalse(wide["weight"].is_contiguous())
        self.assertEqual(inputs_digest(data, initial_head_state=wide), inputs_digest(data, initial_head_state=copied))

    def test_same_template_refits_reproduce_digest_and_forecasts(self):
        data = self.with_coefficients(inputs(head=True), 0.5)
        template = data.make_head()
        before = [p.detach().clone() for p in template.parameters()]
        first, second = fit_one(spec(), data), fit_one(spec(), data)
        self.assertEqual(first.inputs_digest, second.inputs_digest)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in second.forecasts])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, data.make_head().parameters())))

    def test_hashing_neither_calls_the_factory_nor_moves_the_rng(self):
        calls: list[int] = []
        data = self.with_coefficients(inputs(head=True), 0.5, calls)
        state = data.make_head().state_dict()
        calls.clear()
        rng = torch.get_rng_state()
        inputs_digest(data, initial_head_state=state)
        self.assertEqual(calls, [])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        real = fit_one(spec(), data)
        self.assertEqual(calls, [1])                                 # the factory runs once per fit
        with mock.patch("abacus_core.model.walkforward.inputs_digest", return_value="x"):
            unhashed = fit_one(spec(), data)
        self.assertEqual([f.value for f in real.forecasts], [f.value for f in unhashed.forecasts])

    def test_digest_covers_exclusions_and_demands_head_state(self):
        window = fold(h=1, test=4)
        middle = window.test_positions[1]
        kept = [p for p in window.test_positions if p != middle]
        data = inputs(test=4, nan_cpi=(middle,), test_positions=kept, test_exclusions=(excluded(window, middle),))
        changed = dataclasses.replace(data, test_exclusions=(excluded(window, middle, reason="other"),))
        self.assertNotEqual(inputs_digest(data), inputs_digest(changed))
        self.assertEqual(inputs_digest(data), inputs_digest(data))
        headed = inputs(head=True)
        with self.assertRaisesRegex(ValueError, "initial head state"):
            inputs_digest(headed)
        with self.assertRaisesRegex(ValueError, "initial head state"):
            inputs_digest(inputs(), initial_head_state=headed.make_head().state_dict())

    def test_requires_deterministic_single_thread(self):             # PR-19.6: threads change the forecasts
        torch.set_num_threads(2)
        try:
            with self.assertRaisesRegex(RuntimeError, "one torch thread"):
                fit_one(spec(), inputs())
        finally:
            torch.set_num_threads(1)
        for mode, warn_only in ((False, False), (True, True)):            # off, or on but only warning
            torch.use_deterministic_algorithms(mode, warn_only=warn_only)
            try:
                with self.assertRaisesRegex(RuntimeError, "deterministic"):
                    fit_one(spec(), inputs())
            finally:
                torch.use_deterministic_algorithms(True)

    def test_spec_must_match_inputs(self):
        with self.assertRaises(ValueError):
            fit_one(spec(fold_id=1), inputs(fold_id=0))
        with self.assertRaises(ValueError):
            fit_one(spec(h=6), inputs(h=1))
        with self.assertRaises(ValueError):
            fit_one(spec(arm="arm2"), inputs(arm="arm1"))


class MembershipTests(unittest.TestCase):
    def test_joint_train_membership(self):                           # early joint-row exclusions leave fold, graph, nodes alone
        full = inputs()
        chosen = full.train.origin.tolist()[4:]
        subset = inputs(train_positions=chosen)
        self.assertEqual(subset.train.origin.tolist(), chosen)
        self.assertEqual(subset.fold, full.fold)
        self.assertEqual(subset.node_ids, full.node_ids)
        self.assertTrue(torch.equal(subset.edge_index, full.edge_index))
        self.assertTrue(torch.equal(subset.test.x, full.test.x))
        self.assertFalse(torch.equal(subset.scale.mean, full.scale.mean))
        expected = torch.tensor(  # the CPI column of inputs(): same generator, first draws after the features
            [float(v) for v in full.train.y[4:, 0]], dtype=torch.float64)
        self.assertAlmostEqual(float(subset.scale.mean[0]), float(expected.mean()), places=6)
        self.assertTrue(torch.equal(subset.train.y, full.train.y[4:]))

    def test_middle_test_exclusion_preserves_origins(self):
        window = fold(h=1, test=4)
        middle = window.test_positions[1]
        kept = [p for p in window.test_positions if p != middle]
        data = inputs(test=4, nan_cpi=(middle,), test_positions=kept, test_exclusions=(excluded(window, middle),))
        self.assertEqual(data.test.origin.tolist(), kept)
        self.assertEqual(data.test_exclusions, (excluded(window, middle),))
        result = fit_one(spec(), data)
        self.assertEqual([f.origin for f in result.forecasts], [window.month_ends[p] for p in kept])
        self.assertEqual([f.target_date for f in result.forecasts], [window.month_ends[p] + pd.offsets.MonthEnd(1) for p in kept])
        self.assertEqual(result.test_exclusions, data.test_exclusions)

    def test_invalid_membership_is_rejected(self):
        window = fold(h=1)
        train, test = list(window.train_positions), list(window.test_positions)
        middle = test[1]
        kept = [p for p in test if p != middle]
        bad = {
            "duplicate train": dict(train_positions=[0, 0, 1, 2]),
            "unordered train": dict(train_positions=[3, 2, 1]),
            "train outside block": dict(train_positions=[0, 1, test[0]]),
            "train in purge gap": dict(train_positions=[0, 1, train[-1] + 1]),
            "empty train": dict(train_positions=[]),
            "duplicate test": dict(test_positions=[test[0], test[0], test[1], test[2]]),
            "unordered test": dict(test_positions=test[::-1]),
            "test outside block": dict(test_positions=[test[0], test[1], test[2] + 1]),
            "undeclared drop": dict(test_positions=kept),
            "overlap": dict(test_positions=test, nan_cpi=(test[0],), test_exclusions=(excluded(window, test[0]),)),
            "labelled exclusion": dict(test_positions=kept, test_exclusions=(excluded(window, middle),)),
            "unlabelled train row": dict(train_positions=[0, 1, 2], nan_cpi=(1,)),
            "wrong month": dict(test_positions=kept, nan_cpi=(middle,), test_exclusions=(
                SpreadExclusion(position=middle, month=window.month_ends[middle].to_period("M") + 1, reason="r"),)),
            "duplicate exclusion": dict(test_positions=kept, nan_cpi=(middle,), test_exclusions=(
                excluded(window, middle), excluded(window, middle))),
            "exclusion outside block": dict(test_positions=test, test_exclusions=(excluded(window, 0),)),
        }
        for name, change in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                inputs(**change)
        with self.assertRaisesRegex(ValueError, "every test origin is excluded"):
            inputs(test_positions=[], test_exclusions=tuple(excluded(window, p) for p in test))

    def test_exclusion_finiteness_reads_the_cpi_column_only(self):   # K > 1
        window = fold(h=1)
        middle = window.test_positions[1]
        kept = [p for p in window.test_positions if p != middle]
        data = inputs(aux="labelled", nan_cpi=(middle,), test_positions=kept,
                      test_exclusions=(excluded(window, middle),))     # auxiliaries finite there, CPI not
        self.assertEqual(data.test.origin.tolist(), kept)
        with self.assertRaises(ValueError):
            inputs(aux="labelled", test_positions=kept, test_exclusions=(excluded(window, middle),))
        with self.assertRaises(ValueError):
            inputs(aux="masked", test_positions=kept, test_exclusions=(excluded(window, middle),))

    def test_exclusions_are_stored_in_position_order(self):
        window = fold(h=1)
        a, b = window.test_positions[0], window.test_positions[2]
        data = inputs(nan_cpi=(a, b), test_positions=[window.test_positions[1]],
                      test_exclusions=(excluded(window, b), excluded(window, a)))
        self.assertEqual([e.position for e in data.test_exclusions], [a, b])
        with self.assertRaises(ValueError):
            dataclasses.replace(data, test_exclusions=data.test_exclusions[::-1])

    def test_prediction_count_is_checked(self):
        real = build_model

        def short(spec, data):
            model = real(spec, data)
            forward = model.forward

            def drop_when_scoring(*args, **kwargs):
                out = forward(*args, **kwargs)
                return out if model.training else out._replace(pred=out.pred[:-1])

            model.forward = drop_when_scoring
            return model

        with mock.patch("abacus_core.model.walkforward.build_model", short), \
                self.assertRaisesRegex(RuntimeError, "number of predictions"):
            fit_one(spec(), inputs())

    def test_structural_check_without_labels(self):                   # __post_init__ sees positions, not labels
        window = fold(h=1)
        middle = window.test_positions[1]
        kept = [p for p in window.test_positions if p != middle]
        data = inputs(nan_cpi=(middle,), test_positions=kept, test_exclusions=(excluded(window, middle),))
        with self.assertRaises(ValueError):
            dataclasses.replace(data, test_exclusions=())
        with self.assertRaises(ValueError):
            dataclasses.replace(data, test_exclusions=(excluded(window, window.test_positions[0]),))


class RunLoopTests(unittest.TestCase):
    def test_shared_inputs_split_when_the_floor_or_the_head_differs(self):
        same = (spec(h=3, fold_id=0), spec(case="forecast_all", h=3, fold_id=0, seed=1))
        self.assertEqual(walkforward.batches_for_shared_inputs(same), (same,))
        other_floor = spec(h=3, fold_id=0, df_floor=15)
        other_head = spec(case="forecast_all", h=3, fold_id=0, short_lag_count=1, volatility_window=6)
        batches = walkforward.batches_for_shared_inputs((same[0], other_floor, other_head))
        self.assertEqual(batches, ((same[0],), (other_floor,), (other_head,)))

    def test_inputs_built_once_per_fold_and_results_in_order(self):
        specs = enumerate_runs(horizons=(1, 6), fold_ids=range(2), arms=("arm1", "arm2"), seeds=(0, 1), lr=3e-3)
        calls, seen = [], []

        def inputs_for(key):                                         # a dict's __getitem__ also fits
            calls.append(key)
            return inputs(key[0], key[1], arm=key[2])

        results = run_matrix(specs, inputs_for, on_result=lambda r: seen.append(r.spec))
        self.assertEqual(calls, [(h, f, a) for h in (1, 6) for f in (0, 1) for a in ("arm1", "arm2")])
        self.assertEqual(seen, list(specs))
        self.assertEqual([r.spec for r in results], list(specs))
        self.assertTrue(all(len(r.forecasts) == 3 for r in results))

    def test_workers_match_serial_bit_for_bit(self):                 # PR-19.6 holds across processes
        specs = enumerate_runs(horizons=(1,), fold_ids=range(2), seeds=(0, 1))

        def inputs_for(key):                                         # a closure: fork inherits it
            return inputs(key[0], key[1], arm=key[2])

        serial = run_matrix(specs, inputs_for)
        seen = []
        parallel = run_matrix(specs, inputs_for, on_result=lambda r: seen.append(r.spec), workers=2)
        self.assertEqual(seen, list(specs))
        self.assertEqual([r.spec for r in parallel], list(specs))
        for a, b in zip(serial, parallel):
            self.assertEqual(a.losses, b.losses)
            self.assertEqual([f.value for f in a.forecasts], [f.value for f in b.forecasts])
            self.assertTrue(torch.equal(bits(a.h0), bits(b.h0)))
        with self.assertRaises(ValueError):
            run_matrix(specs, inputs_for, workers=0)


def fake(case, seed, values, *, fold_id=0, arm="arm1"):
    window = fold(fold_id=fold_id)
    forecasts = tuple(
        Forecast(fold=window, origin=o, horizon=1, target_date=o + pd.offsets.MonthEnd(1), model_id="stgnn",
                 arm=arm, seed=seed, value=v, target_object=Forecast.FROZEN_TARGET_OBJECT)
        for o, v in zip(window.test_origins, values)
    )
    return types.SimpleNamespace(spec=spec(case, seed=seed, fold_id=fold_id, arm=arm), forecasts=forecasts)


class EnsembleTests(unittest.TestCase):
    def test_mean_and_dispersion(self):                              # PR-15.4
        per_seed = [[0.1, 0.2, 0.3], [0.5, 0.1, 0.2], [0.3, 0.3, 0.3], [0.2, 0.4, 0.6], [0.9, 0.0, 0.1]]
        results = [fake("cpi_only", s, v) for s, v in reversed(list(zip(SEEDS, per_seed)))]
        out = ensemble(results)
        self.assertEqual(len(out), 3)
        values = np.array(per_seed)
        for i, row in enumerate(out):
            self.assertEqual(row.seeds, SEEDS)
            self.assertEqual(row.per_seed, tuple(values[:, i]))
            self.assertEqual(row.mean, float(np.mean(values[:, i])))
            self.assertEqual(row.sd, float(np.std(values[:, i])))
            self.assertEqual(row.spread, float(values[:, i].max() - values[:, i].min()))
            self.assertEqual((row.case, row.arm, row.horizon, row.fold_id), ("cpi_only", "arm1", 1, 0))

    def test_missing_seed_raises_and_names_it(self):
        results = [fake("cpi_only", s, [0.1, 0.2, 0.3]) for s in SEEDS]
        results += [fake("cpi_only", s, [0.1, 0.2, 0.3], fold_id=1) for s in SEEDS if s != 3]
        with self.assertRaisesRegex(ValueError, r"\b3\b"):
            ensemble(results)

    def test_a_seed_missing_everywhere_raises(self):                 # PR-15.6 locks five seeds
        with self.assertRaisesRegex(ValueError, r"missing seed\(s\) \[4\]"):
            ensemble([fake("cpi_only", s, [0.1, 0.2, 0.3]) for s in SEEDS[:4]])
        with self.assertRaisesRegex(ValueError, r"unexpected seed\(s\) \[4\]"):
            ensemble([fake("cpi_only", s, [0.1, 0.2, 0.3]) for s in SEEDS], seeds=SEEDS[:4])
        with self.assertRaisesRegex(ValueError, "repeats a seed"):           # would double-weight seed 0
            ensemble([fake("cpi_only", s, [0.1] * 3) for s in (0, 1)], seeds=(0, 0, 1))
        self.assertEqual(ensemble([fake("cpi_only", s, [0.1] * 3) for s in SEEDS[:3]], seeds=SEEDS[:3])[0].seeds,
                         SEEDS[:3])

    def test_duplicate_seed_raises(self):
        with self.assertRaises(ValueError):
            ensemble([fake("cpi_only", 0, [0.1, 0.2, 0.3])] * 2)

    def test_seeds_fit_under_different_configurations_are_not_averaged(self):  # a tuned head or floor is a new model
        for change in (dict(df_floor=15), dict(short_lag_count=6), dict(epochs=40)):
            results = [fake("cpi_only", s, [0.1] * 3) for s in SEEDS[1:]]
            odd = fake("cpi_only", SEEDS[0], [0.1] * 3)
            odd.spec = spec("cpi_only", seed=SEEDS[0], **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "different hyperparameters"):
                ensemble([odd, *results])

    def test_cases_stay_separate(self):
        results = [fake(c, s, [float(s)] * 3) for c in CASES for s in SEEDS]
        out = ensemble(results)
        self.assertEqual(sorted({r.case for r in out}), sorted(CASES))
        self.assertEqual(len(out), 6)

    def test_returns_ensemble_forecast_not_mean_error(self):         # scoring is 6b; mean first, then error
        out = ensemble([fake("cpi_only", s, [v] * 3) for s, v in zip(SEEDS, [-1.0, 1.0, -1.0, 1.0, 0.0])])
        self.assertEqual(out[0].mean, 0.0)                           # |mean − 0| = 0, not mean|e| = 0.8


class JointAdapterTests(unittest.TestCase):
    """``build_joint_fold_inputs`` on main's joint fixture: h = 6, joint rows 13..59, twelve test origins."""

    def joint(self, *, aux="none", absent=None, absent_nodes=(), parts=None, horizon=None, edit_design=None,
              edit_rows=None, edit_targets=None):
        parts = parts or wired_fold()
        design = wired_design(parts)
        rows = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories, fold=parts.fold, labels=parts.labels, lag_months=1)
        design = edit_design(design) if edit_design else design
        rows = edit_rows(rows) if edit_rows else rows
        months = len(parts.fold.month_ends)
        gen = torch.Generator().manual_seed(7)
        features = torch.randn(months, len(NODES), len(FEATURE_NAMES), generator=gen)
        features[..., OBSERVED] = 1.0
        for position in absent or ():                                  # CPI unobserved through this origin's whole window
            features[:position + 1, 0, OBSERVED] = 0.0
        for node in absent_nodes:
            features[:, node, OBSERVED] = 0.0
        panel = PanelTensor(features, pd.PeriodIndex(parts.fold.month_ends, freq="M"), NODES)
        cpi = torch.from_numpy(parts.labels).float()
        if aux == "none":
            targets, nodes = cpi, (0,)
        else:
            extra = torch.randn(months, 3, generator=gen) if aux == "labelled" else torch.full((months, 3), math.nan)
            targets, nodes = torch.cat([cpi[:, None], extra], dim=1), (0, 1, 2, 3)
        if edit_targets:
            targets = edit_targets(targets)
        panels = {p: panel for p in range(months)}
        data = build_joint_fold_inputs(
            parts.fold, horizon or parts.horizon, panels, targets, nodes, *EDGES, design=design, test_rows=rows)
        return SimpleNamespace(parts=parts, design=design, rows=rows, data=data, targets=targets, panels=panels)

    def frames(self, parts, horizons=None):
        frame = pd.DataFrame({"target_value": parts.labels,
                              "target_known_at": [pd.Timestamp("1989-01-01")] * len(parts.labels)})
        return {h: frame for h in (horizons or (parts.horizon,))}

    def from_histories(self, case, frames=None, horizon=None, lag_months=1, auxiliary=None, target_nodes=None, **head):
        parts = case.parts
        extra = {} if auxiliary is None else {"auxiliary": auxiliary}
        return build_joint_fold_inputs_from_histories(
            parts.fold, horizon or parts.horizon, case.panels, frames or self.frames(parts),
            target_nodes or ((0,) if auxiliary is None else (0, 1, 2, 3)), *EDGES,
            cpi_histories=parts.cpi_histories, component_histories=parts.component_histories, lag_months=lag_months,
            **extra, **head)

    def auxiliary(self, parts, *, horizon=None, nodes=("A", "B", "C"), shift=0, masked=()):
        """A label table whose column 0 is the fixture's CPI target; ``shift`` rolls the whole table by months."""
        gen = torch.Generator().manual_seed(11)
        cpi = torch.from_numpy(parts.labels).float()
        labels = torch.cat([cpi[:, None], torch.randn(len(cpi), len(nodes), generator=gen)], dim=1)
        labels[:, [1 + i for i in masked]] = math.nan
        labels = torch.roll(labels, shift, dims=0)
        ok = torch.ones_like(labels, dtype=torch.bool)
        return AuxiliaryLabels(
            horizon=horizon or parts.horizon, target_node="CPI", auxiliary_nodes=tuple(nodes), labels=labels,
            endpoint_mask=torch.isfinite(labels), publication_mask=ok, origin_publication_mask=ok,
            endpoint_publication_mask=ok, presence_mask=ok, proxy_mask=~ok, endpoint_proxy_mask=~ok)

    def test_from_histories_carries_auxiliary_columns(self):
        case = self.joint()
        aux = self.auxiliary(case.parts)
        inputs = self.from_histories(case, auxiliary=aux)
        self.assertEqual(inputs.train.y.shape[1], aux.columns)
        self.assertEqual(inputs.test.y.shape[1], aux.columns)
        self.assertEqual(inputs.target_nodes, (0, 1, 2, 3))
        rows = inputs.train.origin
        self.assertTrue(torch.allclose(inputs.train.y[:, 1:].float(), aux.labels[rows, 1:]))

    def test_cpi_column_unchanged_by_auxiliary(self):
        case = self.joint()
        plain = self.from_histories(case)
        with_aux = self.from_histories(case, auxiliary=self.auxiliary(case.parts))
        self.assertTrue(torch.equal(plain.train.y[:, 0], with_aux.train.y[:, 0]))
        self.assertTrue(torch.equal(plain.test.y[:, 0], with_aux.test.y[:, 0]))

    def test_without_auxiliary_digest_is_pinned(self):                 # D-062: the CPI-only path is bit-identical to HEAD
        data = self.from_histories(self.joint())
        # the head starts from an OLS fit, whose last bits depend on the architecture's BLAS: arm64 was pinned
        # before the auxiliary path existed, x86_64 is the value CI computed at the first push that carried it
        pinned = {"arm64": "60ca7ad900d7ccb086ce220b2db87a18bde9b43f643eb24b94e832f54495fd1c",
                  "aarch64": "60ca7ad900d7ccb086ce220b2db87a18bde9b43f643eb24b94e832f54495fd1c",
                  "x86_64": "373d04102e9394e1bd6bf94d9f244b80b8e3a2296aacaeb774105852073f0472"}
        self.assertIn(platform.machine(), pinned)
        self.assertEqual(inputs_digest(data, initial_head_state=data.make_head().state_dict()), pinned[platform.machine()])

    def test_refuses_aux_for_another_horizon(self):
        case = self.joint()
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.from_histories(case, auxiliary=self.auxiliary(case.parts, horizon=3))

    def test_refuses_aux_with_another_row_count(self):
        case = self.joint()
        aux = self.auxiliary(case.parts)
        short = dataclasses.replace(aux, **{f.name: getattr(aux, f.name)[:-1] for f in dataclasses.fields(aux)
                                            if isinstance(getattr(aux, f.name), torch.Tensor)})
        with self.assertRaisesRegex(ValueError, "rows"):
            self.from_histories(case, auxiliary=short)

    def test_refuses_permuted_target_nodes(self):                      # a column count cannot see a permutation
        case = self.joint()
        with self.assertRaisesRegex(ValueError, "target nodes"):
            self.from_histories(case, auxiliary=self.auxiliary(case.parts), target_nodes=(0, 2, 1, 3))

    def test_refuses_aux_whose_cpi_column_disagrees(self):             # a table shifted one month still has the right shape
        case = self.joint()
        with self.assertRaisesRegex(ValueError, r"CPI column.*month 1989-"):
            self.from_histories(case, auxiliary=self.auxiliary(case.parts, shift=1))

    def test_all_masked_aux_column_fits(self):                         # NaN labels are unscored; no mask code is needed
        case = self.joint()
        inputs = self.from_histories(case, auxiliary=self.auxiliary(case.parts, masked=(0, 1, 2)))
        self.assertFalse(bool(inputs.train.y_mask[:, 1:].any()))
        self.assertTrue(bool(inputs.train.y_mask[:, 0].any()))
        self.assertEqual(len(fit_one(spec("forecast_all", h=6), inputs).forecasts), len(inputs.test.origin))

    def test_fit_uses_spec_head(self):                                 # a frozen A6 head is fitted, not A4
        case = self.joint()
        data = self.from_histories(case, n_short_lags=6)
        head = data.make_head()
        self.assertEqual(head.ar_head.n_short_lags, 6)
        self.assertEqual(sum(n.startswith("d") and n[1:].isdigit() for n in head.ar_head.names), 6)
        self.assertEqual(fit_one(spec(h=6, short_lag_count=6), data).spec.short_lag_count, 6)
        with self.assertRaisesRegex(ValueError, "head"):
            fit_one(spec(h=6), data)                                   # the A4 default would silently run A6's inputs

    def test_fit_uses_spec_df_floor(self):                             # the graph's floor must be the spec's
        case = self.joint()
        data = self.from_histories(case, df_floor=15)
        self.assertEqual(data.df_floor, 15)
        self.assertEqual(case.data.df_floor, 30)
        self.assertEqual(fit_one(spec(h=6, df_floor=15), data).spec.df_floor, 15)
        with self.assertRaisesRegex(ValueError, "df floor"):
            fit_one(spec(h=6), data)

    def test_fit_uses_spec_volatility_window(self):                    # the window is checked, not only the lags
        case = self.joint()
        data = self.from_histories(case, sd_window=6)
        self.assertEqual(data.make_head().ar_head.sd_window, 6)
        self.assertEqual(fit_one(spec(h=6, volatility_window=6), data).spec.volatility_window, 6)
        with self.assertRaisesRegex(ValueError, "head"):
            fit_one(spec(h=6), data)

    def test_a_non_joint_head_refuses_a_tuned_head_and_names_itself(self):  # a head exists, but not an AR one
        data = dataclasses.replace(self.joint().data, make_head=lambda: nn.Linear(1, 1))
        with self.assertRaisesRegex(ValueError, "Linear has no AR head"):
            fit_one(spec(h=6, short_lag_count=6), data)

    def test_a_standalone_ar_head_is_checked_like_a_joint_one(self):   # build_fold_inputs takes any head
        data = dataclasses.replace(self.joint().data, make_head=lambda: ArHead(6, n_short_lags=6, sd_window=6))
        with self.assertRaisesRegex(ValueError, r"is not the inputs' head \(6, 6\)"):
            fit_one(spec(h=6), data)
        with self.assertRaisesRegex(ValueError, r"is not the inputs' head \(6, 6\)"):
            fit_one(spec(h=6, short_lag_count=6), data)

    def test_an_ar_head_built_for_another_horizon_is_refused(self):  # same column count, different lags
        data = dataclasses.replace(self.joint().data, make_head=lambda: ArHead(3))
        with self.assertRaisesRegex(ValueError, "built for horizon 3, not 6"):
            fit_one(spec(h=6), data)

    def test_a_wrapped_ar_head_is_found_and_checked(self):            # any module holding an ArHead, at any depth
        class Wrapper(nn.Module):
            def __init__(self, *heads):
                super().__init__()
                self.inner = nn.ModuleList(heads)
        one = lambda: Wrapper(ArHead(6, n_short_lags=6, sd_window=6))
        with self.assertRaisesRegex(ValueError, r"is not the inputs' head \(6, 6\)"):
            fit_one(spec(h=6), dataclasses.replace(self.joint().data, make_head=one))
        two = lambda: Wrapper(ArHead(6), ArHead(6))
        with self.assertRaisesRegex(ValueError, "2 AR heads"):
            fit_one(spec(h=6), dataclasses.replace(self.joint().data, make_head=two))

    def test_df_floor_is_validated_and_hashed(self):                    # the floor is part of what the fit read
        data = self.joint().data
        with self.assertRaises(ValueError):
            dataclasses.replace(data, df_floor=25)
        with self.assertRaises(ValueError):                             # 30.0 == 30, but a float is not a floor
            dataclasses.replace(data, df_floor=30.0)
        state = data.make_head().state_dict()
        self.assertNotEqual(inputs_digest(data, initial_head_state=state),
                            inputs_digest(dataclasses.replace(data, df_floor=15), initial_head_state=state))

    def test_history_adapter_builds_the_same_inputs_from_one_fold_and_horizon(self):
        case = self.joint()
        data = self.from_histories(case)
        self.assertEqual(data.horizon, case.parts.horizon)
        self.assertEqual(data.train.origin.tolist(), list(case.design.positions))
        self.assertEqual(data.test.origin.tolist(), list(case.rows.positions))
        self.assertTrue(torch.equal(data.head_train, case.data.head_train))
        self.assertTrue(torch.equal(data.head_test, case.data.head_test))
        self.assertTrue(torch.equal(data.scale.mean, case.data.scale.mean))
        self.assertIsNotNone(data.head_report)

    def test_history_adapter_reads_the_frame_of_its_own_horizon(self):
        case = self.joint(parts=wired_fold(3))                         # a horizon other than 6, so a pinned frame differs
        horizon = case.parts.horizon
        good = self.frames(case.parts)[horizon]
        other = good.assign(target_value=case.parts.labels + 5.0)
        self.assertTrue(torch.equal(self.from_histories(case, {horizon: good, 6: other}).train.y, case.data.train.y))
        with self.assertRaisesRegex(ValueError, "no target frame for horizon 3"):
            self.from_histories(case, {6: other})

    def test_history_adapter_drops_a_training_row_whose_label_is_published_after_the_fold_starts(self):
        case = self.joint()
        late = case.design.positions[-1]
        frame = self.frames(case.parts)[case.parts.horizon].copy()
        frame.loc[late, "target_known_at"] = case.parts.fold.test_start + pd.Timedelta(days=1)
        data = self.from_histories(case, {case.parts.horizon: frame})
        self.assertEqual(data.train.origin.tolist(), list(case.design.positions)[:-1])
        self.assertNotIn(late, data.train.origin.tolist())

    def test_history_adapter_builds_test_rows_at_the_lag_it_is_given(self):
        parts = wired_fold()
        case = self.joint(parts=parts)
        def design_at(lag):
            return decomp.build_joint_design(
                build_ar_design(
                    parts.cpi_histories, fold=parts.fold, horizon=parts.horizon, labels=parts.labels.tolist(),
                    label_known_at=[pd.Timestamp("1989-01-01")] * len(parts.labels), lag_months=lag),
                parts.component_histories, lag_months=lag)
        design = design_at(2)
        rows = decomp.build_joint_test_rows(
            design, parts.cpi_histories, parts.component_histories, fold=parts.fold, labels=parts.labels, lag_months=2)
        lag_one = decomp.build_joint_test_rows(
            design_at(1), parts.cpi_histories, parts.component_histories, fold=parts.fold, labels=parts.labels,
            lag_months=1)
        self.assertFalse(torch.equal(torch.as_tensor(rows.ar_matrix), torch.as_tensor(lag_one.ar_matrix)))   # the lag changes the row
        data = self.from_histories(case, lag_months=2)
        expected = build_joint_fold_inputs(
            parts.fold, parts.horizon, case.panels, torch.from_numpy(parts.labels).float(), (0,), *EDGES,
            design=design, test_rows=rows)
        self.assertTrue(torch.equal(data.head_test, expected.head_test))
        self.assertTrue(torch.equal(data.head_train, expected.head_train))

    def test_fit_one_matches_the_tuning_fold_fit_bit_for_bit(self):
        # One estimator, two entry points: 6a.EXE's fit_one and tuning's fold_fit.fit_one_fold read the
        # same fold, seed and configuration, so rows, labels, masks, losses and forecasts must not differ.
        case = self.joint()
        data, parts = self.from_histories(case), case.parts
        months = len(parts.fold.month_ends)
        targets = torch.tensor(parts.labels)[:, None]
        lookback = fold_fit.receptive_field(fold_fit.KERNEL_SIZE, fold_fit.dilations_for_horizon(parts.horizon))
        features = case.panels[0].features
        present = torch.stack([features[max(p - lookback + 1, 0): p + 1, :, OBSERVED].bool().any(0)
                               for p in range(months)])
        labels = tuple(float(v) for v in parts.labels)
        fin = fold_fit.FoldInputs(
            fold=parts.fold, horizon=parts.horizon, lag_months=1, panels=case.panels,
            cpi_histories=parts.cpi_histories, component_histories=parts.component_histories,
            labels=labels, scoring_labels=labels, label_known_at=(pd.Timestamp("1989-01-01"),) * months,
            targets=targets, fit_mask=torch.isfinite(targets), node_present=present, target_nodes=(0,),
            graph=fold_fit.FoldGraph(*EDGES, run_specs.DF_FLOOR))
        for case_name in CASES:
            for seed in (0, 3):
                with self.subTest(case=case_name, seed=seed):
                    run = spec(case_name, seed=seed, h=parts.horizon)
                    ours = walkforward.fit_one(run, data)
                    theirs = fold_fit.fit_one_fold(
                        fin, head=fold_fit.HeadSpec(run.short_lag_count, run.volatility_window),
                        neural=fold_fit.NeuralSpec(run.lr, run.hidden, run.dropout, run.epochs),
                        lam=run.lam, seed=seed)
                    self.assertEqual(data.train.origin.tolist(), list(theirs.train_positions))
                    self.assertEqual(data.test.origin.tolist(), list(theirs.test_positions))
                    self.assertTrue(np.array_equal(data.train.y[:, 0].numpy(), theirs.train_labels.astype(np.float32)))
                    self.assertTrue(np.array_equal(data.train.y_mask.numpy(), theirs.train_mask))
                    self.assertTrue(np.array_equal(data.test.y[:, 0].numpy(),
                                                   np.nan_to_num(theirs.test_labels).astype(np.float32)))
                    self.assertTrue(np.array_equal(data.test.y_mask[:, 0].numpy(), np.isfinite(theirs.test_labels)))
                    self.assertEqual(ours.losses, theirs.losses)
                    forecasts = np.array([f.value for f in ours.forecasts], dtype=np.float32)
                    self.assertEqual(forecasts.tobytes(), theirs.test_predictions[:, 0].astype(np.float32).tobytes())

    def test_v2_fit_one_matches_fold_fit_bit_for_bit(self):
        case = self.joint()
        data, parts = self.from_histories(case), case.parts
        months = len(parts.fold.month_ends)
        targets = torch.tensor(parts.labels)[:, None]
        lookback = fold_fit.receptive_field(fold_fit.KERNEL_SIZE, fold_fit.dilations_for_horizon(parts.horizon))
        features = case.panels[0].features
        present = torch.stack([features[max(p - lookback + 1, 0): p + 1, :, OBSERVED].bool().any(0)
                               for p in range(months)])
        labels = tuple(float(v) for v in parts.labels)
        fin = fold_fit.FoldInputs(
            fold=parts.fold, horizon=parts.horizon, lag_months=1, panels=case.panels,
            cpi_histories=parts.cpi_histories, component_histories=parts.component_histories,
            labels=labels, scoring_labels=labels, label_known_at=(pd.Timestamp("1989-01-01"),) * months,
            targets=targets, fit_mask=torch.isfinite(targets), node_present=present, target_nodes=(0,),
            graph=fold_fit.FoldGraph(*EDGES, run_specs.DF_FLOOR))
        run = spec(
            "cpi_only", seed=0, h=parts.horizon, network="v2", lags=3, hidden=8,
            dropout=0.1, epochs=20, weight_decay=0.1, rgat_layers=1,
        )
        ours = walkforward.fit_one(run, data)
        theirs = fold_fit.fit_one_fold(
            fin, head=fold_fit.HeadSpec(run.short_lag_count, run.volatility_window),
            neural=fold_fit.NeuralSpec(
                run.lr, run.hidden, run.dropout, run.epochs,
                network="v2", lags=run.lags, weight_decay=run.weight_decay, rgat_layers=run.rgat_layers,
            ),
            lam=run.lam, seed=0)
        self.assertEqual(ours.losses, theirs.losses)
        forecasts = np.array([f.value for f in ours.forecasts], dtype=np.float32)
        self.assertEqual(forecasts.tobytes(), theirs.test_predictions[:, 0].astype(np.float32).tobytes())

    def test_joint_head_feeds_each_head_contiguous_columns(self):
        # Some x86 runners round nn.Linear differently on a strided column slice, which broke the parity
        # test above on CI only: each head must see the contiguous matrix fold_fit gives it.
        head = self.from_histories(self.joint()).make_head()
        seen = []
        for child in (head.ar_head, head.decomp_head):
            child.register_forward_pre_hook(lambda module, args: seen.append(args[0].is_contiguous()))
        head(torch.zeros(3, len(head.ar_head.names) + len(head.decomp_head.names)))
        self.assertEqual(seen, [True, True])

    def test_helper_labels_are_columns_of_a_two_dimensional_y(self):
        case = self.joint()
        data, labels = case.data, case.targets                       # labels: the 1-D table a batch is built from
        picks = list(case.design.positions)
        self.assertEqual(tuple(data.train.y.shape), (len(picks), 1))
        self.assertFalse(torch.equal(data.train.y, labels[picks]))   # the shape alone differs
        self.assertTrue(torch.equal(data.train.y[:, 0], labels[picks]))
        self.assertTrue(torch.equal(data.test.y_mask[:, 0], torch.isfinite(labels[list(case.rows.positions)])))

    def test_joint_inputs_survive_a_pickle_round_trip(self):        # a spawned CUDA worker receives them as bytes
        data = self.joint().data
        again = pickle.loads(pickle.dumps(data))
        self.assertEqual(inputs_digest(again, initial_head_state=again.make_head().state_dict()),
                         inputs_digest(data, initial_head_state=data.make_head().state_dict()))
        self.assertEqual([f.value for f in fit_one(spec(h=6), again).forecasts],
                         [f.value for f in fit_one(spec(h=6), data).forecasts])

    def test_headed_fits_cross_a_forked_worker_like_serial_ones(self):
        case = self.joint()
        specs = [spec(c, seed=s, h=6) for c in CASES for s in SEEDS[:2]]
        serial = run_matrix(specs, lambda key: case.data)
        forked = run_matrix(specs, lambda key: case.data, workers=2)
        for a, b in zip(serial, forked):
            self.assertEqual([f.value for f in a.forecasts], [f.value for f in b.forecasts])
            self.assertEqual(a.inputs_digest, b.inputs_digest)
            self.assertEqual(a.head_report, b.head_report)
            self.assertEqual(a.losses, b.losses)

    def test_scale_and_step_zero_prediction_are_the_joint_ols_contract(self):
        case = self.joint()
        data, design = case.data, case.design
        table = case.targets.reshape(-1, 1)
        ar_head, decomp_head, _, scale = decomp.fit_fold_heads(design, table, torch.isfinite(table))
        self.assertTrue(torch.equal(data.scale.mean, scale.mean) and torch.equal(data.scale.scale, scale.scale))
        self.assertEqual(data.train.origin.tolist(), list(design.positions))
        self.assertEqual(data.test.origin.tolist(), list(case.rows.positions))
        self.assertEqual(data.test_exclusions, case.rows.exclusions)
        self.assertEqual(data.fold, case.parts.fold)                         # the fold and its scaler/graph block are untouched
        model, head = build_model(spec(h=6), data), data.make_head()
        with torch.no_grad():
            out = model(data.test.x, *EDGES, head(data.head_test))
            expected = scale.mean[0] + decomp.linear_terms(
                ar_head, decomp_head, torch.from_numpy(case.rows.ar_matrix).float(),
                torch.from_numpy(case.rows.spread_matrix).float())
        # The two paths feed nn.Linear different layouts (a column slice versus contiguous
        # matrices), and some x86 kernels round those differently, so allow a few float32 ulps.
        bound = 8 * torch.finfo(torch.float32).eps * expected.abs().max().item()
        torch.testing.assert_close(out.pred[:, 0], expected, rtol=0, atol=bound)

    def test_misplaced_or_unselected_rows_are_not_fed_to_the_heads(self):
        case = self.joint()
        data = case.data
        self.assertTrue(torch.isfinite(data.head_train).all() and torch.isfinite(data.head_test).all())
        self.assertEqual(tuple(data.head_train.shape), (len(case.design.positions), len(case.design.names)))
        self.assertTrue(torch.equal(data.head_train, torch.from_numpy(case.design.matrix).float()))
        self.assertTrue(torch.equal(data.head_test, torch.from_numpy(
            np.hstack([case.rows.ar_matrix, case.rows.spread_matrix])).float()))

    def train(self, case, epochs=SMALL["epochs"]):
        data = case.data
        torch.manual_seed(0)
        model, head = build_model(spec(h=6), data), data.make_head()
        before = [p.detach().clone() for p in (*model.parameters(), *head.parameters())]
        optimizer = make_optimizer(model, linear_heads=(head,))
        train, mask = data.train, torch.isfinite(data.train.y)

        def step():
            out = model(train.x, *EDGES, head(data.head_train))
            return supervised_loss(out.pred, train.y, mask, data.scale, lam=0.0, n_aux=0)

        fit_fixed_epochs([model, head], step, optimizer, epochs)
        return model, head, optimizer, before

    def test_two_updates_move_both_heads_and_the_network_under_the_head_groups(self):
        case = self.joint()
        model, head, optimizer, before = self.train(case)
        for name, parameter in (*[("ar." + n, p) for n, p in head.ar_head.named_parameters()],
                                *[("spread." + n, p) for n, p in head.decomp_head.named_parameters()],
                                ("g out", model.decoder.out.weight)):
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
        after = [*model.parameters(), *head.parameters()]
        self.assertTrue(all(not torch.equal(a, b.detach()) for a, b in zip(before, after)))
        groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        lr, decay = groups[id(model.decoder.out.weight)]["lr"], groups[id(model.decoder.out.weight)]["weight_decay"]
        for parameter in head.parameters():
            self.assertLess(groups[id(parameter)]["lr"], lr)
            self.assertLess(groups[id(parameter)]["weight_decay"], decay)
        self.assertEqual(groups[id(head.ar_head.bias)]["weight_decay"], 0.0)

    def test_the_template_is_pristine_after_training(self):
        case = self.joint()
        fresh = case.data.make_head()
        pristine = [p.detach().clone() for p in fresh.parameters()]
        self.train(case)
        again = case.data.make_head()
        self.assertTrue(all(torch.equal(a, b.detach()) for a, b in zip(pristine, again.parameters())))
        self.assertTrue(any(float(p.detach().abs().sum()) > 0 for p in again.parameters()))       # a fitted start, not zeros
        self.assertIsNot(fresh, again)
        first = fit_one(spec(h=6), case.data)
        second = fit_one(spec(h=6), case.data)
        self.assertEqual([f.value for f in first.forecasts], [f.value for f in second.forecasts])
        self.assertEqual(first.losses, second.losses)

    def test_fit_one_wires_the_head_groups(self):                    # a reference loop with the groups spelled out
        case = self.joint()
        data = case.data
        result = fit_one(spec(h=6), data)
        model, head, *_ = self.train(case)
        model.eval(), head.eval()
        with torch.no_grad():
            pred = model(data.test.x, *EDGES, head(data.head_test)).pred[:, 0]
        self.assertEqual([f.value for f in result.forecasts], pred.tolist())

    def test_fit_one_forecasts_each_origin_with_its_own_target_date(self):
        parts = wired_fold()
        gap = parts.fold.test_positions[5]
        parts.labels[gap] = np.nan
        history = parts.cpi_histories[gap]
        parts.cpi_histories[gap] = history.drop(history.index[-3])
        case = self.joint(parts=parts)
        self.assertEqual([e.position for e in case.data.test_exclusions], [gap])
        result = fit_one(spec(h=6), case.data)
        kept = [p for p in parts.fold.test_positions if p != gap]
        self.assertEqual([f.origin for f in result.forecasts], [parts.fold.month_ends[p] for p in kept])
        self.assertEqual([f.target_date for f in result.forecasts],
                         [parts.fold.month_ends[p] + pd.offsets.MonthEnd(6) for p in kept])

    def test_a_masked_cpi_joint_row_is_rejected(self):               # D-052 would drop a row the OLS uses
        parts = wired_fold()
        with self.assertRaisesRegex(decomp.DecompositionError, "masked for the target scale"):
            self.joint(parts=parts, absent=[parts.fold.train_positions[30]])

    def test_a_supplied_scale_must_match_the_selected_rows(self):
        case = self.joint()
        window, good = case.parts.fold, case.data.scale

        def build(scale):
            return build_fold_inputs(window, 6, case.panels, case.targets, (0,), *EDGES,
                                     train_positions=list(case.design.positions), scale=scale)

        self.assertTrue(torch.equal(build(good).scale.mean, good.mean))                   # control: the right scale passes
        for name, wrong in (("mean", good._replace(mean=good.mean + 1)), ("scale", good._replace(scale=good.scale * 2))):
            with self.subTest(differs=name), self.assertRaisesRegex(ValueError, "supplied target scale"):
                build(wrong)

    def test_the_head_report_is_carried_and_reports_rank_deficiency(self):      # D-058
        case = self.joint()
        report = case.data.head_report
        self.assertEqual((report.rank, report.n_parameters, report.positions),
                         (len(case.design.names) + 1, len(case.design.names) + 1, case.design.positions))
        self.assertFalse(report.rank_deficient)
        self.assertIs(fit_one(spec(h=6), case.data).head_report, report)
        self.assertIsNone(inputs().head_report)
        self.assertIsNone(fit_one(spec(), inputs()).head_report)

        def duplicate_spreads(design):
            rows = tuple(dataclasses.replace(r, spread_features=np.repeat(r.spread_features[:1], 2)) for r in design.rows)
            return dataclasses.replace(design, rows=rows)

        deficient = self.joint(edit_design=duplicate_spreads).data.head_report
        self.assertTrue(deficient.rank_deficient)
        self.assertEqual((deficient.rank, deficient.n_parameters), (len(case.design.names), len(case.design.names) + 1))

    def test_the_ols_is_fitted_once_per_fold(self):
        with mock.patch("abacus_core.model.walkforward.fit_fold_heads", wraps=decomp.fit_fold_heads) as spy:
            case = self.joint()
            case.data.make_head()
            fit_one(spec(h=6), case.data)
        self.assertEqual(spy.call_count, 1)

    def test_mismatched_test_rows_are_rejected(self):
        def trim(rows):
            return dataclasses.replace(rows, ar_matrix=rows.ar_matrix[:, :-1])

        def trim_spread(rows):
            return dataclasses.replace(rows, spread_matrix=rows.spread_matrix[:, :-1])

        def one_row(rows):                                           # would broadcast to every position
            return dataclasses.replace(rows, ar_matrix=rows.ar_matrix[:1], spread_matrix=rows.spread_matrix[:1])

        def short_ar(rows):
            return dataclasses.replace(rows, ar_matrix=rows.ar_matrix[:-1])

        for name, edit, message in (("ar width", trim, "design's columns"), ("spread width", trim_spread, "design's columns"),
                                    ("one row", one_row, "one feature row"), ("short ar", short_ar, "one feature row")):
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, message):
                self.joint(edit_rows=edit)
        with self.assertRaisesRegex(ValueError, "different horizon"):
            self.joint(horizon=3)

    def test_labelled_auxiliaries_at_absent_nodes_stay_out_of_the_loss(self):   # D-052
        def same(a, b):
            self.assertEqual(a.losses, b.losses)
            self.assertEqual([f.value for f in a.forecasts], [f.value for f in b.forecasts])
            self.assertTrue(torch.equal(bits(a.h0), bits(b.h0)))

        def fit(**kw):
            return fit_one(spec("forecast_all", h=6), self.joint(**kw).data)

        present = fit(aux="labelled")
        same(fit(aux="labelled", absent_nodes=(1, 2, 3)), fit(aux="masked", absent_nodes=(1, 2, 3)))
        self.assertNotEqual(fit(aux="labelled", absent_nodes=(1, 2, 3)).losses, present.losses)
        k1 = fit_one(spec("cpi_only", h=6), self.joint(absent_nodes=(1, 2, 3)).data)
        same(fit(aux="labelled", absent_nodes=(1, 2, 3)), k1)           # nothing but CPI is left to fit

        def rewrite_node_2(targets):                                    # node 2 sits in column 2 of the target table
            targets = targets.clone()
            targets[:, 2] = targets[:, 2] * -3.0 + 5.0
            return targets
        one_absent = fit(aux="labelled", absent_nodes=(2,))
        same(one_absent, fit(aux="labelled", absent_nodes=(2,), edit_targets=rewrite_node_2))   # its labels are inert
        self.assertNotEqual(one_absent.losses, present.losses)

    def test_labelled_auxiliaries_are_inert_under_cpi_only_and_masked_ones_equal_k1(self):
        k1 = fit_one(spec("cpi_only", h=6), self.joint().data)
        labelled = fit_one(spec("cpi_only", h=6), self.joint(aux="labelled").data)
        masked = fit_one(spec("forecast_all", h=6), self.joint(aux="masked").data)
        for other in (labelled, masked):
            self.assertEqual(k1.losses, other.losses)
            self.assertEqual([f.value for f in k1.forecasts], [f.value for f in other.forecasts])
            self.assertTrue(torch.equal(bits(k1.h0), bits(other.h0)))
        forecast_all = fit_one(spec("forecast_all", h=6), self.joint(aux="labelled").data)
        self.assertNotEqual(forecast_all.losses, k1.losses)
        with self.assertRaises(ValueError):
            RunSpec(case="cpi_only", arm="arm1", horizon=6, fold_id=0, seed=0, lam=0.2, **SMALL)


if __name__ == "__main__":
    unittest.main()
