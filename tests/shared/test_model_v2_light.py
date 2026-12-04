"""Arm 1 v2 light network: factory, specs, checkpoints, panel ids (DU-020)."""
from __future__ import annotations

from unittest import mock
import unittest

import numpy as np
import torch

from abacus_core.attribution import ARM_MODEL_IDS
from abacus_core.model.artefacts import panel_model_id
from abacus_core.model.decoder import (
    ZERO_GRAPH_ARM,
    LinearDecoder,
    MLPDecoder,
    STGNN,
    build_stgnn,
)
from abacus_core.model.fold_fit import (
    V2_APPROVED_EPOCHS,
    V2_EPOCH_CHECKPOINTS,
    V2_MAX_EPOCHS,
    FoldFitError,
    HeadSpec,
    NeuralSpec,
    fit_one_fold,
)
from abacus_core.model.loss import TargetScale
from abacus_core.model.rgat import RGAT_LAYERS, RGATStack
from abacus_core.model.run_specs import RunSpec, enumerate_runs
from abacus_core.model.tcn import CausalTCN, LagLinearEncoder
from abacus_core.model.training import WEIGHT_DECAY, TrainingDivergence, fit_fixed_epochs
from abacus_core.model.walkforward import run_matrix
from abacus_core.tuning.providers import SyntheticProvider

SCALE = TargetScale(torch.zeros(2), torch.ones(2))
HEAD = HeadSpec(3, 12)


def _inline_v1(*, dropout: float = 0.1, hidden: int = 16) -> STGNN:
    return STGNN(
        CausalTCN(6, horizon=1, hidden=hidden),
        RGATStack(hidden, dropout=dropout),
        MLPDecoder(hidden, dropout=dropout),
        (0, 1),
        SCALE,
    )


class FactoryTests(unittest.TestCase):
    def test_v1_factory_matches_inline_construction(self):
        torch.manual_seed(0)
        inline = _inline_v1()
        torch.manual_seed(0)
        built = build_stgnn(
            network="v1", in_features=6, horizon=1, hidden=16, dropout=0.1,
            target_nodes=(0, 1), scale=SCALE, arm="arm1",
        )
        self.assertIsInstance(built.encoder, CausalTCN)
        self.assertIsInstance(built.rgat, RGATStack)
        self.assertIsInstance(built.decoder, MLPDecoder)
        self.assertEqual(len(built.rgat.layers), RGAT_LAYERS)
        self.assertFalse(built.zero_graph)
        for left, right in zip(inline.parameters(), built.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))

    def test_v1_zero_graph_only_on_arm5(self):
        kwargs = dict(
            network="v1", in_features=6, horizon=1, hidden=16, dropout=0.1,
            target_nodes=(0, 1), scale=SCALE,
        )
        self.assertFalse(build_stgnn(**kwargs, arm="arm1").zero_graph)
        self.assertFalse(build_stgnn(**kwargs, arm="arm4").zero_graph)
        self.assertTrue(build_stgnn(**kwargs, arm=ZERO_GRAPH_ARM).zero_graph)

    def test_v2_factory_leaves_and_layer_counts(self):
        for layers in (1, 2):
            with self.subTest(layers=layers):
                built = build_stgnn(
                    network="v2", in_features=6, horizon=1, hidden=8, dropout=0.1,
                    target_nodes=(0, 1), scale=SCALE, arm="arm1", lags=3, rgat_layers=layers,
                )
                self.assertIsInstance(built.encoder, LagLinearEncoder)
                self.assertIsInstance(built.decoder, LinearDecoder)
                self.assertEqual(len(built.rgat.layers), layers)
                self.assertFalse(built.zero_graph)
                self.assertTrue(torch.equal(built.decoder.out.weight, torch.zeros_like(built.decoder.out.weight)))
                self.assertTrue(torch.equal(built.decoder.out.bias, torch.zeros_like(built.decoder.out.bias)))

    def test_v2_zero_graph_only_on_arm5(self):
        kwargs = dict(
            network="v2", in_features=6, horizon=1, hidden=8, dropout=0.0,
            target_nodes=(0, 1), scale=SCALE, lags=3, rgat_layers=1,
        )
        self.assertFalse(build_stgnn(**kwargs, arm="arm4").zero_graph)
        self.assertTrue(build_stgnn(**kwargs, arm="arm5").zero_graph)

    def test_linear_decoder_is_zero_at_init(self):
        decoder = LinearDecoder(4)
        g = decoder(torch.randn(2, 5, 8))
        self.assertTrue(torch.equal(g, torch.zeros(2, 5)))


class SpecTests(unittest.TestCase):
    def test_v1_neural_spec_to_dict_is_unchanged(self):
        spec = NeuralSpec(0.003, 16, 0.1, 20)
        self.assertEqual(
            spec.to_dict(),
            {"learning_rate": 0.003, "width": 16, "shared_dropout": 0.1, "epochs": 20},
        )

    def test_v1_runspec_hyperparameters_are_unchanged(self):
        spec = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        self.assertEqual(
            spec.hyperparameters,
            {
                "lr": 3e-3, "hidden": 16, "dropout": 0.1, "lam": 0.0, "epochs": 20,
                "short_lag_count": 3, "volatility_window": 12, "df_floor": 30,
            },
        )
        self.assertEqual(spec.network, "v1")
        self.assertIsNone(spec.lags)
        self.assertEqual(spec.weight_decay, WEIGHT_DECAY)
        self.assertEqual(spec.rgat_layers, RGAT_LAYERS)

    def test_v1_rejects_v2_only_values(self):
        base = dict(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        for change in (
            dict(hidden=6), dict(hidden=8), dict(lr=3e-2), dict(weight_decay=1.0),
            dict(weight_decay=3.0), dict(lags=3), dict(epochs=60), dict(epochs=200),
            dict(rgat_layers=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                RunSpec(**(base | change))
        for kwargs in (
            dict(learning_rate=0.003, width=6, shared_dropout=0.1, epochs=20),
            dict(learning_rate=0.003, width=8, shared_dropout=0.1, epochs=20),
            dict(learning_rate=0.03, width=16, shared_dropout=0.1, epochs=20),
            dict(learning_rate=0.003, width=16, shared_dropout=0.1, epochs=20, weight_decay=1.0),
            dict(learning_rate=0.003, width=16, shared_dropout=0.1, epochs=20, lags=3),
            dict(learning_rate=0.003, width=16, shared_dropout=0.1, epochs=60),
            dict(learning_rate=0.003, width=16, shared_dropout=0.1, epochs=200),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(FoldFitError):
                NeuralSpec(**kwargs)

    def test_v2_accepts_the_decision_3_grid_and_rejects_v1_only_values(self):
        neural = NeuralSpec(
            0.03, 8, 0.0, 200, network="v2", lags=3, weight_decay=1.0, rgat_layers=1,
        )
        self.assertEqual(neural.network, "v2")
        self.assertIn("network", neural.to_dict())
        self.assertEqual(neural.to_dict()["lags"], 3)
        for epochs in V2_APPROVED_EPOCHS:
            NeuralSpec(0.003, 8, 0.1, epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=2)
        self.assertEqual(V2_MAX_EPOCHS, 200)
        self.assertEqual(V2_EPOCH_CHECKPOINTS[-1], V2_MAX_EPOCHS)
        RunSpec(
            case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0,
            network="v2", hidden=6, lr=0.03, dropout=0.0, epochs=80, lags=12,
            weight_decay=3.0, rgat_layers=1,
        )
        for kwargs in (
            dict(learning_rate=0.003, width=32, shared_dropout=0.0, epochs=20, network="v2", lags=3),
            dict(learning_rate=0.003, width=8, shared_dropout=0.3, epochs=20, network="v2", lags=3),
            dict(learning_rate=3e-5, width=8, shared_dropout=0.0, epochs=20, network="v2", lags=3),
            dict(learning_rate=3e-4, width=8, shared_dropout=0.0, epochs=20, network="v2", lags=3),
            dict(learning_rate=0.003, width=8, shared_dropout=0.0, epochs=30, network="v2", lags=3),
            dict(learning_rate=0.003, width=8, shared_dropout=0.0, epochs=300, network="v2", lags=3),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(FoldFitError):
                NeuralSpec(**kwargs)

    def test_default_enumerate_runs_is_v1(self):
        runs = enumerate_runs(horizons=(1,), fold_ids=(0,))
        self.assertTrue(all(r.network == "v1" and r.lags is None for r in runs))
        self.assertEqual(len(runs), 10)

    def test_run_matrix_allows_a_mix_of_networks(self):
        v1 = RunSpec(case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0)
        v2 = RunSpec(
            case="cpi_only", arm="arm1", horizon=1, fold_id=0, seed=0, lam=0.0,
            network="v2", hidden=8, lr=0.003, dropout=0.0, epochs=20,
            lags=3, weight_decay=0.1, rgat_layers=1,
        )

        class Sentinel(Exception):
            pass

        def inputs_for(_key: object) -> object:
            raise Sentinel

        with self.assertRaises(Sentinel):
            run_matrix((v1, v2), inputs_for)  # type: ignore[arg-type]


class CheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)

    def tearDown(self) -> None:
        torch.use_deterministic_algorithms(self._previous[0])
        torch.set_num_threads(self._previous[1])

    def test_checkpoints_must_be_ascending_and_end_at_epochs(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

        def step() -> torch.Tensor:
            return (model(torch.ones(1, 1)) ** 2).sum()

        with self.assertRaises(ValueError):
            fit_fixed_epochs([model], step, optimizer, epochs=20, checkpoints=(20, 10))
        with self.assertRaises(ValueError):
            fit_fixed_epochs([model], step, optimizer, epochs=20, checkpoints=(10, 20, 20))
        with self.assertRaises(ValueError):
            fit_fixed_epochs([model], step, optimizer, epochs=20, checkpoints=(10,))

    def test_empty_checkpoints_match_todays_loop(self):
        def train(checkpoints: tuple[int, ...]) -> list[float]:
            torch.manual_seed(0)
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

            def step() -> torch.Tensor:
                return (model(torch.ones(1, 1)) ** 2).sum()

            return fit_fixed_epochs([model], step, optimizer, epochs=7, checkpoints=checkpoints)

        self.assertEqual(train(()), train(()))
        self.assertEqual(len(train(())), 7)

    def test_fit_one_fold_checkpoint_equals_a_shorter_fit(self):
        inputs = SyntheticProvider().fold_inputs(1, 0)
        seen: dict[int, np.ndarray] = {}
        for layers in (1, 2):
            with self.subTest(layers=layers):
                long = NeuralSpec(
                    0.003, 8, 0.1, 200, network="v2", lags=3, weight_decay=0.1, rgat_layers=layers,
                )
                result = fit_one_fold(
                    inputs, head=HEAD, neural=long, lam=0.0, seed=0, checkpoints=(20, 80, 200),
                )
                self.assertEqual(set(result.checkpoint_predictions), {20, 80, 200})
                np.testing.assert_array_equal(
                    result.test_predictions, result.checkpoint_predictions[200],
                )
                for k in (20, 80):
                    short = NeuralSpec(
                        0.003, 8, 0.1, k, network="v2", lags=3, weight_decay=0.1, rgat_layers=layers,
                    )
                    plain = fit_one_fold(inputs, head=HEAD, neural=short, lam=0.0, seed=0)
                    np.testing.assert_array_equal(
                        result.checkpoint_predictions[k], plain.test_predictions,
                    )
                    seen[layers, k] = plain.test_predictions
                self.assertFalse(np.array_equal(seen[layers, 20], seen[layers, 80]))

    def test_divergence_keeps_checkpoints_before_j(self):
        inputs = SyntheticProvider().fold_inputs(1, 0)
        neural = NeuralSpec(
            0.003, 8, 0.0, 200, network="v2", lags=3, weight_decay=0.1, rgat_layers=1,
        )
        real = fit_one_fold.__globals__["fit_fixed_epochs"]
        calls = {"n": 0}

        def gated(modules, step, optimizer, epochs=20, *, checkpoints=(), on_checkpoint=None):
            def counted() -> torch.Tensor:
                calls["n"] += 1
                if calls["n"] == 100:
                    raise TrainingDivergence("forced", 100, [])
                return step()

            return real(
                modules, counted, optimizer, epochs,
                checkpoints=checkpoints, on_checkpoint=on_checkpoint,
            )

        with mock.patch("abacus_core.model.fold_fit.fit_fixed_epochs", gated):
            result = fit_one_fold(
                inputs, head=HEAD, neural=neural, lam=0.0, seed=0,
                checkpoints=(20, 40, 80, 140, 200),
            )
        self.assertEqual(result.diverged_at_epoch, 100)
        self.assertEqual(set(result.checkpoint_predictions), {20, 40, 80})
        self.assertNotIn(140, result.checkpoint_predictions)
        self.assertNotIn(200, result.checkpoint_predictions)


class PanelIdTests(unittest.TestCase):
    def test_v1_matches_arm_model_ids(self):
        for arm, model_id in ARM_MODEL_IDS.items():
            self.assertEqual(panel_model_id("v1", arm), model_id)

    def test_v2_panel_ids(self):
        self.assertEqual(panel_model_id("v2", "arm1"), "stgnn-v2")
        self.assertEqual(panel_model_id("v2", "arm4"), "stgnn-v2-arm4")
        self.assertEqual(panel_model_id("v2", "arm5"), "stgnn-v2-arm5")
        for name in (
            panel_model_id("v1", "arm1"), panel_model_id("v1", "arm4"), panel_model_id("v1", "arm5"),
            panel_model_id("v2", "arm1"), panel_model_id("v2", "arm4"), panel_model_id("v2", "arm5"),
        ):
            with self.subTest(name=name):
                self.assertRegex(name, r"^[a-z0-9][a-z0-9_-]{0,99}$")


if __name__ == "__main__":
    unittest.main()
