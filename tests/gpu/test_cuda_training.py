"""CUDA identity check for single-sync training epochs (skipped without CUDA).

Compares 200-epoch fits at dropout 0.0 and 0.1 on the GPU against the test-local
pre-single-sync reference loop, byte for byte across predictions, checkpoints and losses.
"""
import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

from abacus_core.model.fold_fit import V2_EPOCH_CHECKPOINTS, HeadSpec, NeuralSpec, fit_one_fold  # noqa: E402
from abacus_core.model.walkforward import cuda_determinism  # noqa: E402
from abacus_core.tuning.providers import SyntheticProvider  # noqa: E402
from test_model_training import _float_bits, _reference_fit_fixed_epochs  # noqa: E402

CUDA = torch.cuda.is_available()


def setUpModule():
    global _previous, _stack
    _previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    _stack = contextlib.ExitStack()
    if CUDA:
        _stack.enter_context(cuda_determinism("cuda"))


def tearDownModule():
    _stack.close()
    torch.use_deterministic_algorithms(_previous[0])
    torch.set_num_threads(_previous[1])


@unittest.skipUnless(CUDA, "needs a CUDA device")
class CudaSingleSyncTrainingTests(unittest.TestCase):
    def test_200_epoch_cuda_fit_byte_identical_to_reference_at_dropout_0_and_01(self):
        data = SyntheticProvider().fold_inputs(1, 0)
        for dropout in (0.0, 0.1):
            with self.subTest(dropout=dropout):
                neural = NeuralSpec(
                    0.003, 16, dropout, 200,
                    network="v2", lags=3, weight_decay=0.1, rgat_layers=2,
                )
                kwargs = dict(
                    head=HeadSpec(3, 12), neural=neural, lam=0.2, seed=0,
                    checkpoints=V2_EPOCH_CHECKPOINTS, device="cuda",
                )
                actual = fit_one_fold(data, **kwargs)
                with mock.patch("abacus_core.model.fold_fit.fit_fixed_epochs", _reference_fit_fixed_epochs):
                    expected = fit_one_fold(data, **kwargs)
                self.assertIsNone(actual.diverged_at_epoch)
                self.assertEqual(len(actual.losses), 200)
                self.assertEqual(_float_bits(actual.losses), _float_bits(expected.losses))
                self.assertEqual(actual.test_predictions.tobytes(), expected.test_predictions.tobytes())
                self.assertEqual(actual.train_predictions.tobytes(), expected.train_predictions.tobytes())
                self.assertEqual(set(actual.checkpoint_predictions), set(V2_EPOCH_CHECKPOINTS))
                for k in V2_EPOCH_CHECKPOINTS:
                    self.assertEqual(
                        actual.checkpoint_predictions[k].tobytes(),
                        expected.checkpoint_predictions[k].tobytes(),
                    )


if __name__ == "__main__":
    unittest.main()
