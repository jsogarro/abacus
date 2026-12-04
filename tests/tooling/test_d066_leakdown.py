"""Phase A pins for the D-066 synthetic generator: purity, design arithmetic, g = 0 identity, no real data."""

from __future__ import annotations

import builtins
import contextlib
import csv
import dataclasses
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))
import d066_paired as p  # noqa: E402
import d066_paired_launch as launch  # noqa: E402
import d066_synthetic as d  # noqa: E402


class GeneratorTests(unittest.TestCase):
    def test_pure_and_seeded(self) -> None:
        a, b, c = d.make_fold(3, "strong"), d.make_fold(3, "strong"), d.make_fold(4, "strong")
        self.assertTrue((a.x_train == b.x_train).all() and (a.y_test == b.y_test).all())
        self.assertFalse(np.array_equal(a.y_train, c.y_train))

    def test_shapes_match_d066(self) -> None:
        f = d.make_fold(0, "noise")
        self.assertEqual(tuple(f.x_train.shape), (109, 31, 30, 6))
        self.assertEqual(tuple(f.x_test.shape), (500, 31, 30, 6))
        self.assertEqual(f.f_train.shape, (109, 10))

    def test_signal_enters_only_through_the_neighbour_term(self) -> None:
        # Same seed, same random stream: the signal and noise labels differ by exactly coef * neighbour.
        noise, signal = d.make_fold(2, "noise", n_train=8, n_test=4), d.make_fold(2, "signal", n_train=8, n_test=4)
        np.testing.assert_allclose(signal.y_train - noise.y_train, 1.0 * signal.nbr_train, atol=1e-12)
        np.testing.assert_allclose(signal.f_train, noise.f_train)

    def test_d066_oracle_ratio_arithmetic(self) -> None:
        # Unit-variance neighbour, coefficient 2, noise variance 0.8**2: 0.64 / (0.64 + 4) = 0.138.
        self.assertEqual(round(d.NOISE_VAR / (d.NOISE_VAR + d.COEF["strong"] ** 2), 3), 0.138)

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            d.make_fold(0, "bogus")


class ProductionFitTests(unittest.TestCase):
    def setUp(self) -> None:
        d.configure_cpu()

    def _small_fold(self) -> d.Fold:
        return d.make_fold(0, "noise", n_train=40, n_test=60, n_nodes=4)

    def _independent_nested_mse(self, fold: d.Fold) -> float:
        """Held-out MSE of the OLS start, computed without any torch or production code."""
        a = np.column_stack([np.ones(len(fold.y_train)), fold.f_train])
        coef = np.linalg.lstsq(a, fold.y_train, rcond=None)[0]
        pred = np.column_stack([np.ones(len(fold.y_test)), fold.f_test]) @ coef
        return float(np.mean((pred - fold.y_test) ** 2))

    def _check_fit(self, fold: d.Fold, result: d.FitResult) -> None:
        self.assertAlmostEqual(result.mse_nested, self._independent_nested_mse(fold), delta=1e-4)
        self.assertAlmostEqual(result.ratio, result.mse_model / self._independent_nested_mse(fold), delta=1e-3)
        self.assertGreater(abs(result.ratio - 1.0), 1e-4)              # a constant-1 ratio must fail

    def test_small_real_fit_has_a_nonunit_ratio_matching_an_independent_baseline(self) -> None:
        fold = self._small_fold()
        self._check_fit(fold, d.fit_one(fold, 0, d.FitConfig(epochs=20)))

    def test_the_ratio_check_rejects_a_constant_one_mutant(self) -> None:
        fold = self._small_fold()
        with mock.patch.object(d, "_mse", return_value=1.0):
            mutant = d.fit_one(fold, 0, d.FitConfig(epochs=2))
        with self.assertRaises(AssertionError):
            self._check_fit(fold, mutant)

    def test_heldout_labels_do_not_reach_the_fit(self) -> None:
        fold = self._small_fold()
        perturbed = dataclasses.replace(fold, y_test=fold.y_test + 5.0)
        a, b = d.fit_one(fold, 0, d.FitConfig(epochs=5)), d.fit_one(perturbed, 0, d.FitConfig(epochs=5))
        self.assertEqual(a.head_weight, b.head_weight)
        self.assertEqual(a.losses, b.losses)
        self.assertNotEqual(a.mse_model, b.mse_model)

    def test_small_lr_barely_moves_g(self) -> None:
        # Not a verification of D-066's g = 0 rows: that needs CPI's own g and the full condition.
        f = d.make_fold(0, "noise")
        r = d.fit_one(f, 0, d.FitConfig(epochs=2, lr=3e-5))
        self.assertAlmostEqual(r.ratio, 1.0, delta=0.002)
        self.assertLess(r.g_test_abs, 1e-3)

    def test_uses_production_components(self) -> None:
        src = (PROJECT / "scripts" / "diagnostics" / "d066_synthetic.py").read_text()
        for name in ("STGNN", "CausalTCN", "RGATStack", "MLPDecoder", "make_optimizer", "fit_fixed_epochs"):
            self.assertIn(name, src)
        self.assertNotIn("class STGNN", src)


class ReproductionGateTests(unittest.TestCase):
    def _result(self, ratio: float) -> d.FitResult:
        return d.FitResult(1.0, 1.0, 1.0, ratio, 0.0, [], ())

    def test_stops_at_the_first_mismatch_and_marks_the_csv(self) -> None:
        logged: list[str] = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d, "fit_one", return_value=self._result(1.5)):
            out = Path(tmp) / "reproduction.csv"
            self.assertFalse(d.reproduction(out, logged.append, seeds=(0, 1)))
            lines = out.read_text().splitlines()
        self.assertEqual(len(lines), 2)                       # header + the failed noise_e20 row only
        self.assertIn("stopped at mismatch: noise_e20", lines[1])
        self.assertTrue(any("seed 1" in m for m in logged))

    def test_complete_when_every_row_matches(self) -> None:
        conditions = (d.Condition("only", "noise", d.FitConfig(), 1.014, 3),)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(d, "A2_CONDITIONS", conditions), \
                mock.patch.object(d, "fit_one", return_value=self._result(1.014)), \
                mock.patch.object(d, "_oracle_ratio", return_value=0.138):
            out = Path(tmp) / "reproduction.csv"
            self.assertTrue(d.reproduction(out, lambda _m: None, seeds=(0,)))
            self.assertIn("complete", out.read_text())

    def test_cli_main_runs_end_to_end_on_a_stub_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(d, "reproduction", return_value=True) as run:
            self.assertEqual(d.main(Path(tmp) / "r.csv"), 0)
        run.assert_called_once()


@contextlib.contextmanager
def forbid_real_data():  # type: ignore[no-untyped-def]
    """Raise on any open() of a path under the project's data/ or verification/6a-* (relative paths resolved)."""
    real_open = io.open

    def guarded(file: object, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if isinstance(file, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(file)).resolve()
            parts = path.relative_to(PROJECT).parts if path.is_relative_to(PROJECT) else ()
            if parts[:1] == ("data",) or (parts[:1] == ("verification",) and parts[1:2] and parts[1].startswith("6a-")):
                raise AssertionError(f"real data opened: {path}")
        return real_open(file, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(builtins, "open", guarded), mock.patch.object(io, "open", guarded):
        yield


class NoRealDataAccessTests(unittest.TestCase):
    def test_guard_catches_relative_and_absolute_reads(self) -> None:
        old = Path.cwd()
        os.chdir(PROJECT)
        try:
            for target in ("data/example.csv", "verification/6a-arm1-oos/x.json", str(PROJECT / "data" / "x.csv")):
                with forbid_real_data(), self.assertRaises(AssertionError), io.open(target):
                    pass
                with forbid_real_data(), self.assertRaises(AssertionError), Path(target).open():
                    pass
        finally:
            os.chdir(old)

    def test_generator_and_fit_never_open_real_data(self) -> None:
        d.configure_cpu()
        with forbid_real_data():
            d.fit_one(d.make_fold(0, "noise", n_train=20, n_test=10, n_nodes=4), 0, d.FitConfig(epochs=1))


class NoRealDataTests(unittest.TestCase):
    def test_scripts_do_not_name_real_data(self) -> None:
        for path in (PROJECT / "scripts" / "diagnostics").glob("d066_*.py"):
            text = path.read_text(encoding="utf-8")
            for banned in ('"data"', "'data'", "/data/", "verification/6a", "6a-arm1", "read_csv", "read_parquet"):
                self.assertNotIn(banned, text, f"{path.name} mentions {banned}")


DC5428BC_FOLD_DIGESTS: dict[tuple[str, int], str] = {
    ("noise", 0): "4dc9982eede9f6680ced950e48f2e51a5695ca44a9e458b2e8839082001d6712",
    ("noise", 1): "ffee0a1c1ec14c293eb2f9857c7c74a3ce53e5eee4a28856e491a8932781f8c8",
    ("noise", 2): "e8670a7e478c1bd750b0cd6090b2569f88e809dcc1d390d4aff1f6c8e66725bf",
    ("noise", 3): "08d28c253121159c6818fc65ce593d3ed33a75ec87a4881fbce0b57715761b1b",
    ("noise", 4): "7e78fd8fa68da48e379372782fe3e2bfe924382eaa322a910664ed785de90d60",
    ("signal", 0): "05735e0b03d9027f24dc2bb2149e7d8931331a29b7e8c02b6b31072c47851069",
    ("signal", 1): "7a6685e6b2fdaefaf23d48e1dd59ce6a18daa91bf6a7f292dbe961ad0d86da24",
    ("signal", 2): "930cd50d857ef509df3b880d93d9649af5d94935f97fedf83329c30069faa952",
    ("signal", 3): "3f60af351137397970c77a4e11bf5d4acd055aa4c575b6a08f4da00c84d45643",
    ("signal", 4): "078b3db06ac5d5a3dee76d8691bf6a14ec1febad2fc19608b51613361b5ce49b",
    ("strong", 0): "4dfb84dc533d4dcccc8bc01ee7495edcdc8cf92babe05b6705a78e711e8757f1",
    ("strong", 1): "c7394aed511d62e1ee2fb649b3ce06974e03a0b53c8818877b23478e8109f2a5",
    ("strong", 2): "e3afcb6f2858685bde0003b9800242443a3224deb19385a246fc9c5af408a0f2",
    ("strong", 3): "6986813f8117d482f4e1ddfaf75478566e3b55eb799a01d56745c4f216ea37a6",
    ("strong", 4): "ff8e5945f35dc74378b3459e2c39a033b4ae67f3f9956ffd21e2f7532007b22e",
}


class GeneratorInvarianceTests(unittest.TestCase):
    def test_make_fold_matches_dc5428bc_digests(self) -> None:
        # Data generation only (no fits): pins draws, labels, head columns, and oracle column to dc5428bc.
        for (kind, seed), expected in DC5428BC_FOLD_DIGESTS.items():
            fp = d.fold_fingerprint(d.make_fold(seed, kind))
            self.assertEqual(fp["combined"], expected, f"generator drift on {kind} seed {seed}")

    def test_fold_fingerprint_hashes_all_eight_ordered_arrays(self) -> None:
        f = d.make_fold(0, "noise", n_train=16, n_test=10, n_nodes=4)
        fp = d.fold_fingerprint(f)
        expected_keys = {"x_train", "x_test", "f_train", "f_test", "y_train", "y_test", "nbr_train", "nbr_test", "combined"}
        self.assertEqual(set(fp), expected_keys)
        for digest in fp.values():
            self.assertEqual(len(digest), 64)
        swapped = dataclasses.replace(f, y_test=f.y_test[::-1].copy())
        fp_swapped = d.fold_fingerprint(swapped)
        self.assertNotEqual(fp_swapped["y_test"], fp["y_test"])
        self.assertNotEqual(fp_swapped["combined"], fp["combined"])
        self.assertEqual(fp_swapped["y_train"], fp["y_train"])


class RecoverableShareTests(unittest.TestCase):
    def test_recoverable_share_exact_arithmetic(self) -> None:
        self.assertEqual(p.recoverable_share(4.0, 4.0, 1.0), 0.0)
        self.assertEqual(p.recoverable_share(4.0, 1.0, 1.0), 1.0)
        self.assertAlmostEqual(p.recoverable_share(4.0, 2.5, 1.0) or 0.0, 0.5, places=15)
        self.assertAlmostEqual(p.recoverable_share(4.0, 4.3, 1.0) or 0.0, -0.1, places=15)

    def test_recoverable_share_undefined_on_nonpositive_oracle_gap(self) -> None:
        self.assertIsNone(p.recoverable_share(1.0, 0.9, 1.0))
        self.assertIsNone(p.recoverable_share(1.0, 0.9, 1.05))
        self.assertIsNone(p.recoverable_share(float("nan"), 0.9, 0.5))

    def _stub_paired(
        self, kind: str, seed: int, *, ols: float, head_only: float, full: float, oracle: float,
    ) -> p.PairedResult:
        rec_full = None if kind == "noise" else p.recoverable_share(ols, full, oracle)
        rec_head = None if kind == "noise" else p.recoverable_share(ols, head_only, oracle)
        status = (
            "not_applicable_noise" if kind == "noise"
            else ("defined" if rec_full is not None and rec_head is not None else "undefined_nonpositive_gap")
        )
        zeros = np.zeros(4, dtype=np.float64)
        return p.PairedResult(
            kind=kind, seed=seed, mse_ols_start=ols, mse_head_only=head_only, mse_full=full, mse_oracle=oracle,
            ratio_full_vs_head_only=full / head_only, ratio_full_vs_ols_start=full / ols,
            ratio_head_only_vs_ols_start=head_only / ols, ratio_oracle_vs_ols_start=oracle / ols,
            delta_full_minus_head_only=full - head_only, delta_full_minus_ols_start=full - ols,
            recoverable_full=rec_full, recoverable_head_only=rec_head, recoverable_status=status,
            g_abs_head_only=0.0, g_cpi_abs_head_only=0.0, g_abs_full=0.1, g_cpi_abs_full=0.1,
            init_state_sha256="a" * 64,
            trained_state_sha256_head_only="c" * 64,
            trained_state_sha256_full="d" * 64,
            fold_fingerprint={"combined": "b" * 64},
            head_weight_start=(0.0,), head_weight_head_only=(0.0,), head_weight_full=(0.0,),
            y_test=zeros, pred_ols_start=zeros, pred_head_only=zeros, pred_full=zeros, pred_oracle=zeros,
        )

    def test_summarize_paired_rules(self) -> None:
        noise = [
            self._stub_paired("noise", s, ols=1.0, head_only=1.001, full=1.02 + 0.01 * s, oracle=0.99)
            for s in range(5)
        ]
        strong_valid = [
            self._stub_paired("strong", s, ols=4.0, head_only=3.9, full=3.7 - 0.1 * s, oracle=1.0)
            for s in range(5)
        ]
        strong_invalid = [
            *strong_valid[:4],
            self._stub_paired("strong", 4, ols=1.0, head_only=1.01, full=0.98, oracle=1.05),   # non-positive gap
        ]
        summary = p.summarize_paired([*noise, *strong_valid])
        self.assertIsNone(summary["noise"]["recoverable_full"])
        self.assertIsNone(summary["noise"]["recoverable_head_only"])
        self.assertEqual(summary["noise"]["n_valid_recoverable_seeds"], 0)
        self.assertEqual(summary["strong"]["n_valid_recoverable_seeds"], 5)
        expected_mean_rec = float(np.mean([r.recoverable_full for r in strong_valid if r.recoverable_full is not None]))
        self.assertAlmostEqual(summary["strong"]["recoverable_full"]["mean"], expected_mean_rec, places=15)

        summary_invalid = p.summarize_paired(strong_invalid)
        self.assertEqual(summary_invalid["strong"]["n_seeds"], 5)
        self.assertEqual(summary_invalid["strong"]["n_valid_recoverable_seeds"], 4)
        self.assertIsNone(summary_invalid["strong"]["recoverable_full"])
        self.assertIsNone(summary_invalid["strong"]["recoverable_head_only"])
        self.assertIsNotNone(summary_invalid["strong"]["ratio_full_vs_head_only"])

        # Duplicate seeds must be rejected so repeated seeds cannot inflate valid-seed count.
        with self.assertRaises(ValueError):
            p.summarize_paired([strong_valid[0]] * 5)


class PairedFitTests(unittest.TestCase):
    def setUp(self) -> None:
        d.configure_cpu()

    def _small_noise_fold(self) -> d.Fold:
        return d.make_fold(0, "noise", n_train=30, n_test=20, n_nodes=4)

    def _synthetic_strong_fold(self) -> d.Fold:
        # Built from the small noise fold so no generated signal/strong fold is fitted before clearance.
        base = self._small_noise_fold()
        return dataclasses.replace(
            base,
            y_train=base.y_train + 2.0 * base.nbr_train,
            y_test=base.y_test + 2.0 * base.nbr_test,
            kind="strong",
        )

    def _independent_ols(self, f_train: np.ndarray, y_train: np.ndarray, f_test: np.ndarray) -> np.ndarray:
        a = np.column_stack([np.ones(len(y_train)), f_train])
        coef = np.linalg.lstsq(a, y_train, rcond=None)[0]
        return np.column_stack([np.ones(len(f_test)), f_test]) @ coef

    def _assert_no_heldout_leakage(self, fold: d.Fold) -> None:
        cfg = d.FitConfig(epochs=2)
        base = p.fit_paired(fold, 0, cfg)

        # Label perturbation on rows 1: only (sentinel row 0 unchanged).
        y_pert = fold.y_test.copy()
        y_pert[1:] += 5.0
        after_y = p.fit_paired(dataclasses.replace(fold, y_test=y_pert), 0, cfg)
        self.assertEqual(base.head_weight_head_only, after_y.head_weight_head_only)
        self.assertEqual(base.head_weight_full, after_y.head_weight_full)
        self.assertEqual(base.trained_state_sha256_head_only, after_y.trained_state_sha256_head_only)
        self.assertEqual(base.trained_state_sha256_full, after_y.trained_state_sha256_full)
        for field in ("pred_ols_start", "pred_head_only", "pred_full", "pred_oracle"):
            self.assertEqual(float(getattr(base, field)[0]), float(getattr(after_y, field)[0]))
        self.assertNotEqual(base.mse_full, after_y.mse_full)
        self.assertNotEqual(base.mse_oracle, after_y.mse_oracle)

        # Feature perturbation on rows 1: only (sentinel row 0 unchanged).
        x_pert = fold.x_test.clone()
        x_pert[1:] += 3.0
        f_pert = fold.f_test.copy()
        f_pert[1:] += 3.0
        nbr_pert = fold.nbr_test.copy()
        nbr_pert[1:] += 3.0
        after_x = p.fit_paired(
            dataclasses.replace(fold, x_test=x_pert, f_test=f_pert, nbr_test=nbr_pert), 0, cfg,
        )
        self.assertEqual(base.head_weight_head_only, after_x.head_weight_head_only)
        self.assertEqual(base.head_weight_full, after_x.head_weight_full)
        self.assertEqual(base.trained_state_sha256_head_only, after_x.trained_state_sha256_head_only)
        self.assertEqual(base.trained_state_sha256_full, after_x.trained_state_sha256_full)
        for field in ("pred_ols_start", "pred_head_only", "pred_full", "pred_oracle"):
            self.assertEqual(float(getattr(base, field)[0]), float(getattr(after_x, field)[0]))
            self.assertFalse(np.allclose(getattr(base, field)[1:], getattr(after_x, field)[1:]))

    def test_paired_shares_exact_fold_initial_weights_and_decoder_zero_contract(self) -> None:
        fold = self._small_noise_fold()
        seen_folds: list[d.Fold] = []
        seen_decoder_zero: list[tuple[bool, bool]] = []   # (is_training, decoder_zero)
        orig_fit_arm = d._fit_arm
        orig_forward = d.STGNN.forward

        def spy_fit_arm(
            f: d.Fold, seed: int, cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG, *, decoder_zero: bool = False,
        ):  # type: ignore[no-untyped-def]
            seen_folds.append(f)
            return orig_fit_arm(f, seed, cfg, decoder_zero=decoder_zero)

        def spy_forward(self_m, x, edge_index, edge_type, linear_terms=None, *, decoder_zero=False):  # type: ignore[no-untyped-def]
            seen_decoder_zero.append((self_m.training, decoder_zero))
            return orig_forward(self_m, x, edge_index, edge_type, linear_terms, decoder_zero=decoder_zero)

        with mock.patch.object(d, "_fit_arm", side_effect=spy_fit_arm), \
                mock.patch.object(d.STGNN, "forward", autospec=True, side_effect=spy_forward):
            res = p.fit_paired(fold, 0, d.FitConfig(epochs=2))

        self.assertEqual(len(seen_folds), 2)
        self.assertIs(seen_folds[0], fold)
        self.assertIs(seen_folds[1], fold)
        self.assertTrue(torch.equal(seen_folds[0].x_train, seen_folds[1].x_train))
        self.assertTrue(torch.equal(seen_folds[0].x_test, seen_folds[1].x_test))
        for attr in ("f_train", "f_test", "y_train", "y_test", "nbr_train", "nbr_test"):
            self.assertTrue(np.array_equal(getattr(seen_folds[0], attr), getattr(seen_folds[1], attr)))
        # First arm (head-only): 2 training steps + 1 eval scoring call, all decoder_zero=True.
        # Second arm (full): 2 training steps + 1 eval scoring call, all decoder_zero=False.
        self.assertEqual(seen_decoder_zero, [
            (True, True), (True, True), (False, True),
            (True, False), (True, False), (False, False),
        ])
        self.assertEqual(res.g_abs_head_only, 0.0)
        self.assertEqual(res.g_cpi_abs_head_only, 0.0)
        self.assertGreater(res.g_abs_full, 0.0)
        self.assertNotEqual(res.head_weight_head_only, res.head_weight_start)
        self.assertNotEqual(res.trained_state_sha256_head_only, res.trained_state_sha256_full)
        self.assertIsNone(res.recoverable_full)
        self.assertIsNone(res.recoverable_head_only)
        self.assertEqual(res.recoverable_status, "not_applicable_noise")
        self.assertEqual(res.fold_fingerprint, d.fold_fingerprint(fold))

    def test_paired_independent_mse_ratio_and_recoverable_recomputation(self) -> None:
        fold = self._synthetic_strong_fold()
        res = p.fit_paired(fold, 0, d.FitConfig(epochs=2))
        for val in (res.mse_ols_start, res.mse_head_only, res.mse_full, res.mse_oracle):
            self.assertTrue(np.isfinite(val))
            self.assertGreater(val, 0.0)

        ols_pred = self._independent_ols(fold.f_train, fold.y_train, fold.f_test)
        oracle_pred = self._independent_ols(
            np.column_stack([fold.f_train, fold.nbr_train]), fold.y_train,
            np.column_stack([fold.f_test, fold.nbr_test]),
        )
        np.testing.assert_allclose(res.pred_ols_start, ols_pred, atol=1e-4)
        np.testing.assert_allclose(res.pred_oracle, oracle_pred, atol=1e-12)
        self.assertAlmostEqual(res.mse_ols_start, float(np.mean((res.pred_ols_start - fold.y_test) ** 2)), places=15)
        self.assertAlmostEqual(res.mse_head_only, float(np.mean((res.pred_head_only - fold.y_test) ** 2)), places=15)
        self.assertAlmostEqual(res.mse_full, float(np.mean((res.pred_full - fold.y_test) ** 2)), places=15)
        self.assertAlmostEqual(res.mse_oracle, float(np.mean((res.pred_oracle - fold.y_test) ** 2)), places=15)
        self.assertAlmostEqual(res.ratio_full_vs_head_only, res.mse_full / res.mse_head_only, places=15)
        self.assertAlmostEqual(res.ratio_full_vs_ols_start, res.mse_full / res.mse_ols_start, places=15)
        self.assertAlmostEqual(res.ratio_head_only_vs_ols_start, res.mse_head_only / res.mse_ols_start, places=15)
        self.assertAlmostEqual(res.ratio_oracle_vs_ols_start, res.mse_oracle / res.mse_ols_start, places=15)
        self.assertAlmostEqual(res.delta_full_minus_head_only, res.mse_full - res.mse_head_only, places=15)
        self.assertAlmostEqual(res.delta_full_minus_ols_start, res.mse_full - res.mse_ols_start, places=15)
        self.assertEqual(res.recoverable_status, "defined")
        gap = res.mse_ols_start - res.mse_oracle
        self.assertAlmostEqual(res.recoverable_full or 0.0, (res.mse_ols_start - res.mse_full) / gap, places=15)
        self.assertAlmostEqual(res.recoverable_head_only or 0.0, (res.mse_ols_start - res.mse_head_only) / gap, places=15)

    def test_paired_row_alignment(self) -> None:
        fold = self._small_noise_fold()
        cfg = d.FitConfig(epochs=2)
        base = p.fit_paired(fold, 0, cfg)
        perm = np.arange(len(fold.y_test))[::-1].copy()
        permuted = dataclasses.replace(
            fold,
            x_test=fold.x_test[torch.tensor(perm, dtype=torch.int64)],
            f_test=fold.f_test[perm],
            y_test=fold.y_test[perm],
            nbr_test=fold.nbr_test[perm],
        )
        res_perm = p.fit_paired(permuted, 0, cfg)
        for field in ("pred_ols_start", "pred_head_only", "pred_full", "pred_oracle"):
            np.testing.assert_allclose(getattr(res_perm, field), getattr(base, field)[perm], atol=1e-6)
        self.assertAlmostEqual(res_perm.mse_full, base.mse_full, places=6)
        self.assertAlmostEqual(res_perm.mse_head_only, base.mse_head_only, places=6)
        self.assertAlmostEqual(res_perm.mse_oracle, base.mse_oracle, places=12)

        misaligned = dataclasses.replace(fold, y_test=fold.y_test[perm])
        res_mis = p.fit_paired(misaligned, 0, cfg)
        self.assertNotAlmostEqual(res_mis.mse_full, base.mse_full, places=3)

    def test_paired_no_heldout_label_or_feature_leakage(self) -> None:
        self._assert_no_heldout_leakage(self._small_noise_fold())

    def test_wrong_fold_mutant_is_rejected(self) -> None:
        fold = self._small_noise_fold()
        other = d.make_fold(1, "noise", n_train=30, n_test=20, n_nodes=4)
        orig_fit_arm = d._fit_arm

        def wrong_fold_arm(
            f: d.Fold, seed: int, cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG, *, decoder_zero: bool = False,
        ):  # type: ignore[no-untyped-def]
            return orig_fit_arm(f if decoder_zero else other, seed, cfg, decoder_zero=decoder_zero)

        with mock.patch.object(d, "_fit_arm", side_effect=wrong_fold_arm), self.assertRaises(RuntimeError):
            p.fit_paired(fold, 0, d.FitConfig(epochs=1))

    def test_mismatched_initial_weights_mutant_is_rejected(self) -> None:
        fold = self._small_noise_fold()
        orig_fit_arm = d._fit_arm

        def shifted_seed_arm(
            f: d.Fold, seed: int, cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG, *, decoder_zero: bool = False,
        ):  # type: ignore[no-untyped-def]
            return orig_fit_arm(f, seed if decoder_zero else seed + 1, cfg, decoder_zero=decoder_zero)

        with mock.patch.object(d, "_fit_arm", side_effect=shifted_seed_arm), self.assertRaises(RuntimeError):
            p.fit_paired(fold, 0, d.FitConfig(epochs=1))

    def test_leaky_test_row_oracle_mutant_is_caught_by_leakage_check(self) -> None:
        fold = self._small_noise_fold()

        def leaky_oracle(f: d.Fold) -> np.ndarray:
            a = np.column_stack([
                np.ones(len(f.y_train) + len(f.y_test)),
                np.vstack([f.f_train, f.f_test]),
                np.concatenate([f.nbr_train, f.nbr_test]),
            ])
            coef = np.linalg.lstsq(a, np.concatenate([f.y_train, f.y_test]), rcond=None)[0]
            b = np.column_stack([np.ones(len(f.y_test)), f.f_test, f.nbr_test])
            return b @ coef

        with mock.patch.object(d, "_oracle_predict", side_effect=leaky_oracle), self.assertRaises(AssertionError):
            self._assert_no_heldout_leakage(fold)


class PairedRunnerAndProvenanceTests(unittest.TestCase):
    def _valid_prov(self, plan_file: Path) -> p.PairedProvenance:
        return p.PairedProvenance(
            base_commit="e8aa03c2",
            head_commit="e8aa03c2",
            code_commit="uncommitted working tree on e8aa03c2",
            image_id="sha256:" + "a" * 64,
            plan_file=plan_file,
            plan_sha256=p._file_sha256(plan_file),
            expected_generator_sha256=p._file_sha256(Path(d.__file__).resolve()),
            expected_runner_sha256=p._file_sha256(Path(p.__file__).resolve()),
            expected_test_sha256=p._file_sha256(p.DEFAULT_TEST_PATH),
        )

    def _make_plan(self, tmp: str) -> Path:
        plan = Path(tmp) / "amendment-plan.md"
        plan.write_text("# Amendment A plan snapshot\n")
        return plan

    def _stub_fit_paired(
        self, fold: d.Fold, seed: int, _cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG,
    ) -> p.PairedResult:
        ols = 1.0 if fold.kind == "noise" else 4.0
        head_only = ols * 1.001
        full = ols * (1.02 if fold.kind == "noise" else 0.95)
        oracle = 0.99 if fold.kind == "noise" else 0.64
        rec_full = None if fold.kind == "noise" else p.recoverable_share(ols, full, oracle)
        rec_head = None if fold.kind == "noise" else p.recoverable_share(ols, head_only, oracle)
        status = "not_applicable_noise" if fold.kind == "noise" else "defined"
        y = np.asarray(fold.y_test, dtype=np.float64)
        return p.PairedResult(
            kind=fold.kind, seed=seed, mse_ols_start=ols, mse_head_only=head_only, mse_full=full, mse_oracle=oracle,
            ratio_full_vs_head_only=full / head_only, ratio_full_vs_ols_start=full / ols,
            ratio_head_only_vs_ols_start=head_only / ols, ratio_oracle_vs_ols_start=oracle / ols,
            delta_full_minus_head_only=full - head_only, delta_full_minus_ols_start=full - ols,
            recoverable_full=rec_full, recoverable_head_only=rec_head, recoverable_status=status,
            g_abs_head_only=0.0, g_cpi_abs_head_only=0.0, g_abs_full=0.05, g_cpi_abs_full=0.05,
            init_state_sha256="1" * 64,
            trained_state_sha256_head_only="2" * 64,
            trained_state_sha256_full="3" * 64,
            fold_fingerprint=d.fold_fingerprint(fold),
            head_weight_start=(0.0,), head_weight_head_only=(0.0,), head_weight_full=(0.0,),
            y_test=y,
            pred_ols_start=y + np.sqrt(ols),
            pred_head_only=y + np.sqrt(head_only),
            pred_full=y + np.sqrt(full),
            pred_oracle=y + np.sqrt(oracle),
        )

    def _outputs(self, tmp: str) -> p.PairedOutputs:
        root = Path(tmp)
        return p.PairedOutputs(
            csv=root / "paired.csv",
            manifest=root / "paired-manifest.json",
            predictions=root / "paired-predictions.npz",
        )

    def test_provenance_and_spec_reject_invalid_mismatched_or_duplicate_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            valid = self._valid_prov(plan)
            base_kwargs = dataclasses.asdict(valid)

            for overrides in (
                {"base_commit": ""}, {"base_commit": "TBD"}, {"base_commit": "not-a-sha"},
                {"head_commit": "unknown"}, {"code_commit": "placeholder"},
                {"image_id": "sha256:short"}, {"plan_sha256": "unknown"}, {"image": "   "},
            ):
                with self.assertRaises(ValueError):
                    p.PairedProvenance(**{**base_kwargs, **overrides})

            for bad_spec in (
                {"kinds": ("noise", "noise")}, {"kinds": ()}, {"kinds": ("bogus",)},
                {"seeds": (0, 0)}, {"seeds": ()},
            ):
                with self.assertRaises(ValueError):
                    p.PairedRunSpec(provenance=valid, **bad_spec)  # type: ignore[arg-type]

            # Well-formed but mismatched plan / generator / runner / test SHA-256 must prevent fit.
            wrong_hex = "0" * 64
            for field in ("plan_sha256", "expected_generator_sha256", "expected_runner_sha256", "expected_test_sha256"):
                bad_prov = dataclasses.replace(valid, **{field: wrong_hex})
                outs = self._outputs(tmp)
                spec = p.PairedRunSpec(provenance=bad_prov, kinds=("noise",), seeds=(0,))
                with mock.patch.object(p, "fit_paired", side_effect=AssertionError("must not fit on mismatch")), \
                        self.assertRaises(ValueError):
                    p.run_paired(outs, lambda _m: None, spec)
                self.assertFalse(outs.manifest.exists())

            # Missing plan file or test file prevents fit and leaves no reserved outputs.
            outs = self._outputs(tmp)
            missing_plan = dataclasses.replace(valid, plan_file=Path(tmp) / "no-plan.md")
            with self.assertRaises(FileNotFoundError):
                p.run_paired(outs, lambda _m: None, p.PairedRunSpec(provenance=missing_plan, kinds=("noise",), seeds=(0,)))
            self.assertFalse(outs.manifest.exists())
            with self.assertRaises(FileNotFoundError):
                p.run_paired(
                    outs, lambda _m: None, p.PairedRunSpec(provenance=valid, kinds=("noise",), seeds=(0,)),
                    test_path=Path(tmp) / "missing.py",
                )
            self.assertFalse(outs.manifest.exists())

    def test_run_paired_persists_fold_fingerprints_prefit_verifies_outputs_and_blocks_stale(self) -> None:
        logged: list[str] = []
        prefit_snapshots: list[tuple[str, dict[str, object]]] = []
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            valid = self._valid_prov(plan)

            def spy_fit(fold: d.Fold, seed: int, cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG) -> p.PairedResult:
                snap = json.loads(outs.manifest.read_text())
                prefit_snapshots.append((f"{fold.kind}_seed{seed}", snap))
                return self._stub_fit_paired(fold, seed, cfg)

            with mock.patch.object(d, "make_fold", wraps=d.make_fold) as spy_fold, \
                    mock.patch.object(p, "fit_paired", side_effect=spy_fit), \
                    forbid_real_data():
                spec = p.PairedRunSpec(provenance=valid, kinds=("noise", "signal", "strong"), seeds=(0, 1))
                results = p.run_paired(outs, logged.append, spec)
                with outs.csv.open(newline="") as fh:
                    rows = list(csv.DictReader(fh))
                manifest = json.loads(outs.manifest.read_text())

            # Stale complete manifest / existing outputs must be refused before any fit runs.
            with mock.patch.object(p, "fit_paired", side_effect=AssertionError("must not fit on stale outputs")), \
                    self.assertRaises(FileExistsError):
                p.run_paired(outs, logged.append, spec)

        # Before the very first arm runs, the current fold fingerprint is already persisted in status=running.
        first_key, first_snap = prefit_snapshots[0]
        self.assertEqual(first_key, "noise_seed0")
        self.assertEqual(first_snap["status"], "running")
        self.assertIsNone(first_snap["finished_utc"])
        self.assertEqual(first_snap["completed_runs"], 0)
        self.assertEqual(first_snap["current_run"], "noise_seed0")
        self.assertEqual(
            first_snap["fold_fingerprints"]["noise_seed0"]["combined"],
            DC5428BC_FOLD_DIGESTS[("noise", 0)],
        )

        self.assertEqual(spy_fold.call_count, 6)
        self.assertEqual(len(results), 6)
        self.assertEqual(len(rows), 6)
        self.assertEqual(manifest["status"], "complete")
        self.assertIsNotNone(manifest["finished_utc"])
        self.assertEqual(manifest["completed_runs"], 6)
        self.assertEqual(manifest["baseline_generator_sha256"], p.BASELINE_GENERATOR_SHA256)
        self.assertEqual(manifest["plan_sha256"], valid.plan_sha256)
        self.assertEqual(manifest["generator_script_sha256"], valid.expected_generator_sha256)
        self.assertEqual(manifest["runner_script_sha256"], valid.expected_runner_sha256)
        self.assertEqual(manifest["test_sha256"], valid.expected_test_sha256)
        self.assertTrue(manifest["provenance_verification"]["plan_bytes_verified_in_runner"])
        self.assertEqual(len(manifest["output_sha256"]["paired_csv"]), 64)
        self.assertEqual(len(manifest["output_sha256"]["paired_predictions_npz"]), 64)
        self.assertFalse(manifest["real_data_read"])
        self.assertFalse(manifest["historical_d066_match_claimed"])
        self.assertEqual(manifest["fold_fingerprints"]["strong_seed1"]["combined"], DC5428BC_FOLD_DIGESTS[("strong", 1)])
        self.assertIsNone(manifest["summary"]["noise"]["recoverable_full"])
        self.assertIsNone(manifest["summary"]["strong"]["recoverable_full"])   # fewer than 5 valid seeds -> None

    def test_interrupted_second_seed_preserves_checkpoint_hashes_and_second_fold_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = p.PairedRunSpec(provenance=self._valid_prov(plan), kinds=("noise",), seeds=(0, 1))

            def fail_on_seed_one(fold: d.Fold, seed: int, cfg: d.FitConfig = d.DEFAULT_FIT_CONFIG) -> p.PairedResult:
                if seed == 1:
                    raise RuntimeError("boom on seed 1")
                return self._stub_fit_paired(fold, seed, cfg)

            with mock.patch.object(p, "fit_paired", side_effect=fail_on_seed_one), \
                    self.assertRaises(RuntimeError):
                p.run_paired(outs, lambda _m: None, spec)
            manifest = json.loads(outs.manifest.read_text())
            ckpt_csv = outs.manifest.parent / manifest["checkpoint_files"]["paired_csv"]
            ckpt_npz = outs.manifest.parent / manifest["checkpoint_files"]["paired_predictions_npz"]
            csv_hash = p._file_sha256(ckpt_csv)
            npz_hash = p._file_sha256(ckpt_npz)
            p.verify_paired_outputs(
                ckpt_csv, ckpt_npz,
                p.VerificationContract(
                    expected_pairs=(("noise", 0),),
                    expected_n_test=d.N_TEST,
                    expected_y_test_sha256={("noise", 0): manifest["fold_fingerprints"]["noise_seed0"]["y_test"]},
                ),
            )

        self.assertEqual(manifest["status"], "interrupted")
        self.assertIsNotNone(manifest["interrupted_utc"])
        self.assertIsNone(manifest["finished_utc"])
        self.assertEqual(manifest["completed_runs"], 1)
        self.assertEqual(manifest["checkpoint_generation"], 1)
        self.assertEqual(manifest["current_run"], "noise_seed1")
        self.assertIn("noise_seed0", manifest["fold_fingerprints"])
        self.assertEqual(
            manifest["fold_fingerprints"]["noise_seed1"]["combined"],
            DC5428BC_FOLD_DIGESTS[("noise", 1)],
        )
        self.assertEqual(manifest["output_sha256"]["paired_csv"], csv_hash)
        self.assertEqual(manifest["output_sha256"]["paired_predictions_npz"], npz_hash)
        self.assertIn("boom on seed 1", str(manifest["error"]))

    def test_failure_between_csv_and_npz_preserves_verifiable_prior_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = p.PairedRunSpec(provenance=self._valid_prov(plan), kinds=("noise",), seeds=(0, 1))
            real_write_preds = p._write_predictions
            abrupt_state: list[dict[str, object]] = []
            calls = 0

            def crash_on_second_npz(out_predictions: Path, arrays: dict[str, np.ndarray]) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    # Simulate abrupt interruption right after gen-2 CSV was written, BEFORE except cleanup.
                    on_disk = json.loads(outs.manifest.read_text())
                    gen1_csv = outs.manifest.parent / on_disk["checkpoint_files"]["paired_csv"]
                    gen1_npz = outs.manifest.parent / on_disk["checkpoint_files"]["paired_predictions_npz"]
                    p.verify_paired_outputs(
                        gen1_csv, gen1_npz,
                        p.VerificationContract(
                            expected_pairs=(("noise", 0),),
                            expected_n_test=d.N_TEST,
                            expected_y_test_sha256={("noise", 0): on_disk["fold_fingerprints"]["noise_seed0"]["y_test"]},
                        ),
                    )
                    abrupt_state.append({
                        "gen": on_disk["checkpoint_generation"],
                        "csv_hash_match": p._file_sha256(gen1_csv) == on_disk["output_sha256"]["paired_csv"],
                        "npz_hash_match": p._file_sha256(gen1_npz) == on_disk["output_sha256"]["paired_predictions_npz"],
                    })
                    raise OSError("simulated crash between gen2 csv and npz")
                real_write_preds(out_predictions, arrays)

            with mock.patch.object(p, "fit_paired", side_effect=self._stub_fit_paired), \
                    mock.patch.object(p, "_write_predictions", side_effect=crash_on_second_npz), \
                    self.assertRaises(OSError):
                p.run_paired(outs, lambda _m: None, spec)

            manifest = json.loads(outs.manifest.read_text())
            gen1_csv = outs.manifest.parent / manifest["checkpoint_files"]["paired_csv"]
            gen1_npz = outs.manifest.parent / manifest["checkpoint_files"]["paired_predictions_npz"]
            gen2_csv, gen2_npz = p._generation_paths(outs, 2)
            p.verify_paired_outputs(
                gen1_csv, gen1_npz,
                p.VerificationContract(
                    expected_pairs=(("noise", 0),),
                    expected_n_test=d.N_TEST,
                    expected_y_test_sha256={("noise", 0): manifest["fold_fingerprints"]["noise_seed0"]["y_test"]},
                ),
            )
            self.assertEqual(p._file_sha256(gen1_csv), manifest["output_sha256"]["paired_csv"])
            self.assertEqual(p._file_sha256(gen1_npz), manifest["output_sha256"]["paired_predictions_npz"])
            self.assertFalse(gen2_csv.exists())
            self.assertFalse(gen2_npz.exists())

        self.assertEqual(abrupt_state, [{"gen": 1, "csv_hash_match": True, "npz_hash_match": True}])
        self.assertEqual(manifest["status"], "interrupted")
        self.assertEqual(manifest["checkpoint_generation"], 1)
        self.assertEqual(manifest["completed_runs"], 1)

    def test_corrupted_csv_omission_and_joint_permutation_mutants_trip_final_audit(self) -> None:
        real_verify = p.verify_paired_outputs

        def run_with_mutant(
            seeds: tuple[int, ...],
            corrupt_fn: object,
        ) -> dict[str, object]:
            with tempfile.TemporaryDirectory() as tmp:
                plan = self._make_plan(tmp)
                outs = self._outputs(tmp)
                spec = p.PairedRunSpec(provenance=self._valid_prov(plan), kinds=("noise",), seeds=seeds)

                def wrapped_verify(
                    out_csv: Path, out_predictions: Path, contract: p.VerificationContract | None = None,
                ) -> None:
                    corrupt_fn(out_csv, out_predictions)  # type: ignore[operator]
                    real_verify(out_csv, out_predictions, contract)

                with mock.patch.object(p, "fit_paired", side_effect=self._stub_fit_paired), \
                        mock.patch.object(p, "verify_paired_outputs", side_effect=wrapped_verify), \
                        self.assertRaises(RuntimeError):
                    p.run_paired(outs, lambda _m: None, spec)
                return json.loads(outs.manifest.read_text())

        # Mutant 1: swap mse_full and mse_head_only in paired.csv.
        def swap_csv(out_csv: Path, _out_preds: Path) -> None:
            with out_csv.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            rows[0]["mse_full"], rows[0]["mse_head_only"] = rows[0]["mse_head_only"], rows[0]["mse_full"]
            p._write_paired_csv(out_csv, rows)

        # Mutant 2: omit seed 1 from BOTH paired.csv and paired-predictions.npz.
        def omit_seed_one(out_csv: Path, out_preds: Path) -> None:
            with out_csv.open(newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if int(r["seed"]) == 0]
            p._write_paired_csv(out_csv, rows)
            with np.load(out_preds, allow_pickle=False) as npz:
                kept = {k: npz[k].copy() for k in npz.files if k.startswith("noise_seed0_")}
            p._write_predictions(out_preds, kept)

        # Mutant 3: jointly permute y_test and all 4 forecasts together (every MSE unchanged, y_test hash changes).
        def joint_permute(out_csv: Path, out_preds: Path) -> None:
            del out_csv
            with np.load(out_preds, allow_pickle=False) as npz:
                flipped = {k: npz[k][::-1].copy() for k in npz.files}
            p._write_predictions(out_preds, flipped)

        # Mutant 4: truncate held-out rows from 500 to 499 while keeping CSV MSEs consistent with truncated arrays.
        def truncate_rows(out_csv: Path, out_preds: Path) -> None:
            del out_csv
            with np.load(out_preds, allow_pickle=False) as npz:
                short = {k: npz[k][:499].copy() for k in npz.files}
            p._write_predictions(out_preds, short)

        for seeds, mutant, needle in (
            ((0,), swap_csv, "mismatch"),
            ((0, 1), omit_seed_one, "set mismatch"),
            ((0,), joint_permute, "y_test hash mismatch"),
            ((0,), truncate_rows, "row count mismatch"),
        ):
            manifest = run_with_mutant(seeds, mutant)
            self.assertEqual(manifest["status"], "interrupted")
            self.assertIsNone(manifest["finished_utc"])
            self.assertIsNotNone(manifest["interrupted_utc"])
            self.assertIn(needle, str(manifest["error"]))

    def test_concurrent_start_reserves_exclusively_one_winner_and_rejects_loser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = p.PairedRunSpec(provenance=self._valid_prov(plan), kinds=("noise",), seeds=(0,))
            barrier = threading.Barrier(2)
            outcomes: list[str] = []

            def worker() -> None:
                barrier.wait()
                try:
                    p.run_paired(outs, lambda _m: None, spec)
                    outcomes.append("ok")
                except FileExistsError:
                    outcomes.append("exists")

            with mock.patch.object(p, "fit_paired", side_effect=self._stub_fit_paired):
                t1 = threading.Thread(target=worker)
                t2 = threading.Thread(target=worker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()

            manifest = json.loads(outs.manifest.read_text())
            p.verify_paired_outputs(outs.csv, outs.predictions)

        self.assertEqual(sorted(outcomes), ["exists", "ok"])
        self.assertEqual(manifest["status"], "complete")

    def test_output_path_guards_refuse_protected_and_colliding_paths(self) -> None:
        ver = PROJECT / "verification" / "d066-leakdown"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                p.PairedOutputs(csv=ver / "reproduction.csv", manifest=root / "m.json", predictions=root / "p.npz")
            with self.assertRaises(ValueError):
                p.PairedOutputs(csv=root / "p.csv", manifest=ver / "manifest.json", predictions=root / "p.npz")
            same = root / "same.npz"
            with self.assertRaises(ValueError):
                p.PairedOutputs(csv=same, manifest=same, predictions=root / "p.npz")
            with self.assertRaises(ValueError):
                p.PairedOutputs(csv=root / "p.csv", manifest=root / "m.json", predictions=root / "preds.bin")

    def test_clis_disable_abbreviations_parse_before_dispatch_and_isolate_runners(self) -> None:
        with mock.patch.object(d, "reproduction", side_effect=AssertionError("must not run reproduction")), \
                mock.patch.object(p, "run_paired", side_effect=AssertionError("must not run paired")):
            for argv in ([], ["--help"], ["--bogus"], ["--run-hist"], ["--run-historical"],
                         ["--run-historical-reproduction", "--over"]):
                with self.assertRaises(SystemExit), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    d._cli(argv)
            for argv in ([], ["--help"], ["--bogus"], ["--base", "e8aa03c2"]):
                with self.assertRaises(SystemExit), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    p.main(argv)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(p, "fit_paired", side_effect=self._stub_fit_paired), \
                mock.patch.object(d, "reproduction", side_effect=AssertionError("must not run reproduction")), \
                forbid_real_data():
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            valid = self._valid_prov(plan)
            rc = p.main([
                "--out-csv", str(outs.csv), "--out-manifest", str(outs.manifest),
                "--out-predictions", str(outs.predictions),
                "--kinds", "noise", "--seeds", "0",
                "--base-commit", valid.base_commit,
                "--head-commit", valid.head_commit,
                "--code-commit", valid.code_commit,
                "--image-id", valid.image_id,
                "--plan-file", str(valid.plan_file),
                "--plan-sha256", valid.plan_sha256,
                "--expected-generator-sha256", valid.expected_generator_sha256,
                "--expected-runner-sha256", valid.expected_runner_sha256,
                "--expected-test-sha256", valid.expected_test_sha256,
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(outs.csv.is_file() and outs.manifest.is_file() and outs.predictions.is_file())


class HostLauncherTests(unittest.TestCase):
    def _mock_cmd(self, argv: list[str], *, cwd: Path) -> str:
        del cwd
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "rev-parse", "HEAD"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "status", "--porcelain"]:
            return " M .gitignore"
        if argv[:3] == ["docker", "image", "inspect"]:
            return "sha256:" + "b" * 64
        raise AssertionError(f"unexpected command: {argv}")

    def test_host_launcher_derives_live_plan_snapshots_outside_repo_and_pins_docker_image_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan_file = Path(tmp) / "amendment-plan.md"
            plan_file.write_text("# plan\n")
            snap_dir = Path(tmp) / "vault-snaps"

            with mock.patch.object(launch, "_run_cmd", side_effect=self._mock_cmd):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = launch.main([
                        "--dry-run", "--plan-file", str(plan_file),
                        "--snapshot-dir", str(snap_dir), "--kinds", "noise", "--seeds", "0",
                    ])
                self.assertEqual(rc, 0)
                self.assertFalse(snap_dir.exists())           # --dry-run writes no snapshots
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["image_id"], "sha256:" + "b" * 64)
                self.assertEqual(parsed["plan_sha256"], launch._file_sha256(plan_file))
                self.assertIn("sha256:" + "b" * 64, parsed["docker_argv"])
                self.assertTrue(
                    any(a.endswith(",target=/plan/amendment-plan.md,readonly") for a in parsed["docker_argv"]),
                )

                plan = launch.derive_host_launch_plan(
                    plan_file,
                    launch.HostLaunchOptions(snapshot_dir=snap_dir, kinds=("noise",), seeds=(0,)),
                )
                snaps = launch.snapshot_executed_sources(plan)
                self.assertEqual(set(snaps), {"generator", "runner", "test", "launcher"})
                self.assertEqual(launch._file_sha256(Path(snaps["generator"])), plan.generator_sha256)
                self.assertEqual(launch._file_sha256(Path(snaps["runner"])), plan.runner_sha256)

                # Private snapshots must never be written inside the repository.
                bad_plan = dataclasses.replace(plan, snapshot_dir=str(PROJECT / "verification" / "snaps"))
                with self.assertRaises(ValueError):
                    launch.snapshot_executed_sources(bad_plan)

        for bad_argv in ([], ["--help"], ["--dry", "--plan-file", "x"]):
            with self.assertRaises(SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                launch.main(bad_argv)


if __name__ == "__main__":
    unittest.main()
