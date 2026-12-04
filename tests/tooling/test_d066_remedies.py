"""Amendment A Wave E tests: remedies E1/E3, unrun E2/E4-E6, parity, ridge, invariance, audit, checkpoints, and launcher."""

from __future__ import annotations

import ast
import builtins
from collections.abc import Mapping
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))
import d066_e_launch as e_launch  # noqa: E402
import d066_leakdown as bc  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_remedies as rem  # noqa: E402
import d066_synthetic as syn  # noqa: E402

from abacus_core.model import training  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402

VER_DIR = PROJECT / "verification" / "d066-leakdown"
PINNED_PAIRED_MANIFEST = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
PINNED_PAIRED_PREDICTIONS = "8f55a53ce26d4ad53e9d2882c2c407a9384c2ea7a0768771d6cc0f030f59a4a0"
PINNED_BC_MANIFEST = "cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a"
PINNED_D_MANIFEST = "bb2b8788671165852aed2b424e215a025020e96fd92a929fbdab37432384e631"


@contextlib.contextmanager
def forbid_real_data():  # type: ignore[no-untyped-def]
    """Raise on any open() under data/ or verification/6a-*."""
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_baseline_ref() -> rem.BaselineEvidenceReference:
    return rem.BaselineEvidenceReference(
        paired_manifest_file=VER_DIR / "paired-manifest.json",
        paired_csv_file=VER_DIR / "paired.csv",
        paired_predictions_file=VER_DIR / "paired-predictions.npz",
        bc_manifest_file=VER_DIR / "bc-manifest.json",
        bc_stages_file=VER_DIR / "stages.csv",
        bc_decomposition_file=VER_DIR / "decomposition.csv",
        bc_dynamics_file=VER_DIR / "dynamics.csv",
        bc_predictions_file=VER_DIR / "bc-predictions.npz",
        d_manifest_file=VER_DIR / "d-manifest.json",
        d_learnability_file=VER_DIR / "learnability.csv",
        d_stages_file=VER_DIR / "learnability-stages.csv",
        d_predictions_file=VER_DIR / "d-predictions.npz",
        expected_paired_manifest_sha256=PINNED_PAIRED_MANIFEST,
        expected_paired_predictions_sha256=PINNED_PAIRED_PREDICTIONS,
        expected_bc_manifest_sha256=PINNED_BC_MANIFEST,
        expected_d_manifest_sha256=PINNED_D_MANIFEST,
        expected_paired_helper_sha256=_sha256(Path(paired.__file__).resolve()),
        expected_bc_helper_sha256=_sha256(Path(bc.__file__).resolve()),
    )


def _live_image_id() -> str:
    man = json.loads((VER_DIR / "paired-manifest.json").read_text())
    return str(man["image_id"])


def _write_valid_receipt(
    tmp_dir: Path,
    plan_file: Path,
    *,
    overrides: Mapping[str, object] | None = None,
) -> tuple[Path, str]:
    image_id = _live_image_id()
    payload: dict[str, object] = {
        "wave": "E",
        "status": "approved",
        "image_id": image_id,
        "plan_sha256": _sha256(plan_file),
        "synthetic_sha256": _sha256(Path(syn.__file__).resolve()),
        "paired_sha256": _sha256(Path(paired.__file__).resolve()),
        "bc_leakdown_sha256": _sha256(Path(bc.__file__).resolve()),
        "remedies_sha256": _sha256(Path(rem.__file__).resolve()),
        "test_sha256": _sha256(Path(__file__).resolve()),
        "launcher_sha256": _sha256(Path(e_launch.__file__).resolve()),
        "paired_manifest_sha256": PINNED_PAIRED_MANIFEST,
        "paired_predictions_sha256": PINNED_PAIRED_PREDICTIONS,
        "bc_manifest_sha256": PINNED_BC_MANIFEST,
        "d_manifest_sha256": PINNED_D_MANIFEST,
    }
    if overrides:
        payload.update(overrides)
    receipt = tmp_dir / "approved-e-receipt.json"
    receipt.write_text(json.dumps(payload, indent=2) + "\n")
    return receipt, _sha256(receipt)


def _make_provenance(
    tmp_dir: Path,
    *,
    receipt_overrides: Mapping[str, object] | None = None,
    prov_overrides: Mapping[str, object] | None = None,
) -> rem.RemediesProvenance:
    plan_file = tmp_dir / "plan.md"
    if not plan_file.exists():
        plan_file.write_text("# Synthetic test plan fixture\n")
    receipt_file, receipt_sha = _write_valid_receipt(tmp_dir, plan_file, overrides=receipt_overrides)
    p_man = json.loads((VER_DIR / "paired-manifest.json").read_text())
    kwargs: dict[str, object] = {
        "base_commit": str(p_man["base_commit"]),
        "head_commit": str(p_man["head_commit"]),
        "code_commit": str(p_man["code_commit"]),
        "image": str(p_man["image"]),
        "image_id": str(p_man["image_id"]),
        "plan_file": plan_file,
        "plan_sha256": _sha256(plan_file),
        "expected_synthetic_sha256": _sha256(Path(syn.__file__).resolve()),
        "expected_remedies_sha256": _sha256(Path(rem.__file__).resolve()),
        "expected_test_sha256": _sha256(Path(__file__).resolve()),
        "expected_launcher_sha256": _sha256(Path(e_launch.__file__).resolve()),
        "approval_receipt_file": receipt_file,
        "expected_receipt_sha256": receipt_sha,
        "baseline_ref": _make_baseline_ref(),
    }
    if prov_overrides:
        kwargs.update(prov_overrides)
    return rem.RemediesProvenance(**kwargs)  # type: ignore[arg-type]


def _make_outputs(tmp_dir: Path, prefix: str = "out") -> rem.RemediesOutputs:
    out_dir = tmp_dir / prefix
    return rem.RemediesOutputs(
        remedies_csv=out_dir / "remedies.csv",
        manifest=out_dir / "e-manifest.json",
        predictions=out_dir / "e-predictions.npz",
    )


class RemedyEligibilityAndContractTests(unittest.TestCase):
    def test_predeclared_remedy_registry_and_unrun_reasons(self) -> None:
        self.assertEqual(rem.ALL_REMEDIES, ("E1", "E2", "E3", "E4", "E5", "E6"))
        self.assertEqual(rem.ELIGIBLE_REMEDIES, ("E1", "E3"))
        self.assertEqual(rem.UNRUN_REMEDIES, ("E2", "E4", "E5", "E6"))
        self.assertEqual(rem.E_CONDITIONS, ("noise", "strong"))
        self.assertEqual(rem.E_SEEDS, (0, 1, 2, 3, 4))
        self.assertEqual(rem.E1_DECODER_OUT_INIT_STD, 1e-3)
        self.assertEqual(rem.NOISE_PARITY_MAX_RATIO, 1.02)

        for rid in rem.UNRUN_REMEDIES:
            spec = rem.REMEDY_REGISTRY[rid]
            self.assertFalse(spec.eligible)
            self.assertEqual(spec.status, "unrun")
            self.assertTrue(spec.unrun_reason.strip(), f"{rid} must have a non-empty predeclared unrun reason")
        self.assertIn("frozen", rem.REMEDY_REGISTRY["E2"].unrun_reason.lower())
        self.assertIn("auxiliary", rem.REMEDY_REGISTRY["E4"].unrun_reason.lower())
        self.assertIn("edge", rem.REMEDY_REGISTRY["E5"].unrun_reason.lower())
        self.assertIn("origin", rem.REMEDY_REGISTRY["E6"].unrun_reason.lower())

        for rid in rem.ELIGIBLE_REMEDIES:
            spec = rem.REMEDY_REGISTRY[rid]
            self.assertTrue(spec.eligible)
            self.assertEqual(spec.status, "run")
            self.assertEqual(spec.unrun_reason, "")

    def test_rejects_ineligible_unknown_or_duplicate_remedies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prov = _make_provenance(Path(td))
            for bad in (("E2",), ("E4",), ("E5",), ("E6",), ("E1", "E2"), ("E7",), ("E1", "E1"), ()):
                with self.assertRaises(ValueError, msg=f"expected rejection for remedies={bad!r}"):
                    rem.ERunSpec(provenance=prov, remedies=bad)

    def test_is_canonical_grid_requires_exact_ordered_tuples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prov = _make_provenance(Path(td))
            self.assertTrue(rem.is_canonical_grid(rem.ERunSpec(provenance=prov)))
            self.assertFalse(rem.is_canonical_grid(rem.ERunSpec(provenance=prov, remedies=("E3", "E1"))))
            self.assertFalse(rem.is_canonical_grid(rem.ERunSpec(provenance=prov, conditions=("strong", "noise"))))
            self.assertFalse(rem.is_canonical_grid(rem.ERunSpec(provenance=prov, seeds=(4, 3, 2, 1, 0))))
            self.assertFalse(rem.is_canonical_grid(rem.ERunSpec(provenance=prov, cfg=syn.FitConfig(epochs=5))))

    def test_pinned_baseline_hashes_match_runner_and_launcher(self) -> None:
        self.assertEqual(rem.PINNED_PAIRED_MANIFEST_SHA256, PINNED_PAIRED_MANIFEST)
        self.assertEqual(rem.PINNED_PAIRED_PREDICTIONS_SHA256, PINNED_PAIRED_PREDICTIONS)
        self.assertEqual(rem.PINNED_BC_MANIFEST_SHA256, PINNED_BC_MANIFEST)
        self.assertEqual(rem.PINNED_D_MANIFEST_SHA256, PINNED_D_MANIFEST)

        self.assertEqual(e_launch.PINNED_PAIRED_MANIFEST_SHA256, PINNED_PAIRED_MANIFEST)
        self.assertEqual(e_launch.PINNED_PAIRED_PREDICTIONS_SHA256, PINNED_PAIRED_PREDICTIONS)
        self.assertEqual(e_launch.PINNED_BC_MANIFEST_SHA256, PINNED_BC_MANIFEST)
        self.assertEqual(e_launch.PINNED_D_MANIFEST_SHA256, PINNED_D_MANIFEST)


class FoldInitParityAndProductionUseTests(unittest.TestCase):
    def test_production_components_used_and_no_real_data_opened(self) -> None:
        src = Path(rem.__file__).read_text()
        tree = ast.parse(src)
        defined_classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        for prod_name in ("STGNN", "CausalTCN", "RGATStack", "MLPDecoder", "ArHead"):
            self.assertNotIn(prod_name, defined_classes, f"remedies runner must not redefine production {prod_name}")

        self.assertTrue(issubclass(rem.SmallInitMLPDecoder, MLPDecoder))
        self.assertTrue(issubclass(rem.RidgeReadoutDecoder, MLPDecoder))

        syn.configure_cpu()
        fold = syn.make_fold(0, "strong", n_train=20, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        with (
            forbid_real_data(),
            mock.patch.object(STGNN, "forward", autospec=True, wraps=STGNN.forward) as spy_fwd,
            mock.patch.object(training, "make_optimizer", wraps=training.make_optimizer) as spy_opt,
            mock.patch.object(training, "fit_fixed_epochs", wraps=training.fit_fixed_epochs) as spy_fit,
            mock.patch.object(rem, "skip_concat", wraps=rem.skip_concat) as spy_skip,
        ):
            e1_out = rem.fit_e1(fold, seed=0, cfg=cfg)
            self.assertGreaterEqual(spy_fwd.call_count, 3)
            self.assertEqual(spy_opt.call_count, 1)
            self.assertEqual(spy_fit.call_count, 1)
            self.assertEqual(spy_fit.call_args.args[3], 2)

            spy_fwd.reset_mock()
            spy_opt.reset_mock()
            spy_fit.reset_mock()
            spy_skip.reset_mock()

            e3_out = rem.fit_e3(fold, seed=0, cfg=cfg)
            self.assertGreaterEqual(spy_fwd.call_count, 4)
            self.assertEqual(spy_opt.call_count, 1)
            self.assertEqual(spy_fit.call_count, 1)
            self.assertEqual(spy_fit.call_args.args[3], 2)
            self.assertGreaterEqual(spy_skip.call_count, 1)
            self.assertEqual(e1_out.fold_combined_sha256, e3_out.fold_combined_sha256)

    def test_e1_init_parity_backbone_and_rng_match_unmodified_full_and_kills_zero_init_mutant(self) -> None:
        syn.configure_cpu()
        fold = syn.make_fold(1, "strong", n_train=20, n_test=12)
        cfg = syn.FitConfig(epochs=2)

        # Baseline unmodified components + post-init torch RNG state.
        base_model, base_head, _base_scale = bc._build_initial_components(fold, 1, cfg)
        base_rng = torch.get_rng_state().clone()
        base_backbone_sha = rem._backbone_state_sha256(base_model, base_head)

        # E1 components must match every non-decoder.out.weight tensor and leave global torch RNG identical.
        e1_model, e1_head, _e1_scale = rem._build_e1_initial_components(fold, 1, cfg, out_init_std=rem.E1_DECODER_OUT_INIT_STD)
        e1_rng = torch.get_rng_state().clone()
        e1_backbone_sha = rem._backbone_state_sha256(e1_model, e1_head)

        self.assertEqual(e1_backbone_sha, base_backbone_sha)
        self.assertTrue(torch.equal(e1_rng, base_rng))
        self.assertTrue(torch.equal(e1_model.decoder.out.bias, torch.zeros_like(e1_model.decoder.out.bias)))
        self.assertGreater(float(e1_model.decoder.out.weight.detach().abs().max()), 0.0)
        self.assertLess(float(e1_model.decoder.out.weight.detach().abs().max()), 0.02)

        # Zero-std boundary reproduces unmodified full arm bit-for-bit.
        base_full = syn._fit_arm(fold, 1, cfg, decoder_zero=False)
        e1_zero = rem.fit_e1(fold, 1, cfg, out_init_std=0.0)
        np.testing.assert_array_equal(e1_zero.pred_remedy, base_full.pred_arm)
        np.testing.assert_array_equal(e1_zero.pred_ols_start, base_full.pred_ols_start)

        # Standard E1 (std=1e-3) differs from zero-init mutant and has non-zero initial out weight norm.
        e1_real = rem.fit_e1(fold, 1, cfg)
        self.assertGreater(e1_real.decoder_out_init_weight_norm, 0.0)
        self.assertFalse(np.array_equal(e1_real.pred_remedy, base_full.pred_arm))

        # Zero-init mutant caught by _assert_e1_init_nonzero.
        with self.assertRaisesRegex(RuntimeError, "non-zero"):
            rem._assert_e1_init_nonzero(base_model.decoder)

    def test_e3_trained_backbone_matches_unmodified_full_and_applies_closed_form_ridge_on_skip_concat(self) -> None:
        syn.configure_cpu()
        fold = syn.make_fold(2, "strong", n_train=24, n_test=16)
        cfg = syn.FitConfig(epochs=2)

        base_full = syn._fit_arm(fold, 2, cfg, decoder_zero=False)
        e3_out = rem.fit_e3(fold, 2, cfg)

        # E3 starts from the exact unmodified 20-epoch (here 2-epoch) full fit.
        np.testing.assert_array_equal(e3_out.pred_full_baseline, base_full.pred_arm)
        np.testing.assert_array_equal(e3_out.pred_ols_start, base_full.pred_ols_start)
        np.testing.assert_array_equal(e3_out.pred_oracle, base_full.pred_oracle)
        self.assertIn(e3_out.selected_alpha, bc.RIDGE_ALPHAS)
        self.assertIsNotNone(e3_out.train_loo_mse)
        assert e3_out.train_loo_mse is not None
        self.assertTrue(math.isfinite(e3_out.train_loo_mse))

        # Verify independent float64 closed-form agreement with STGNN.forward(RidgeReadoutDecoder).
        assert e3_out.ridge_fit is not None
        assert e3_out.pred_head_trained_test is not None
        assert e3_out.target_mean is not None
        assert e3_out.target_scale is not None
        expected_f64 = e3_out.target_mean + e3_out.target_scale * e3_out.ridge_pred_test_f64 + e3_out.pred_head_trained_test
        np.testing.assert_allclose(e3_out.pred_remedy, expected_f64, rtol=1e-5, atol=1e-5)

    def test_a_prime_fold_fingerprints_and_baseline_forecasts_match_n30_strong_and_noise(self) -> None:
        p_man = json.loads((VER_DIR / "paired-manifest.json").read_text())
        with np.load(VER_DIR / "paired-predictions.npz", allow_pickle=False) as p_npz:
            for kind in rem.E_CONDITIONS:
                for seed in rem.E_SEEDS:
                    key = f"{kind}_seed{seed}"
                    fold = syn.make_fold(seed, kind)
                    self.assertEqual(syn.fold_fingerprint(fold), p_man["fold_fingerprints"][key])
                    np.testing.assert_array_equal(fold.y_test, p_npz[f"{key}_y_test"])
                    np.testing.assert_allclose(
                        syn._oracle_predict(fold), p_npz[f"{key}_pred_oracle"], rtol=0, atol=1e-12,
                    )


class FrozenOlsParityTests(unittest.TestCase):
    def test_roundoff_uses_frozen_denominator_but_material_drift_is_rejected(self) -> None:
        syn.configure_cpu()
        with tempfile.TemporaryDirectory() as td:
            spec = rem.ERunSpec(
                provenance=_make_provenance(Path(td)),
                conditions=("noise",), seeds=(0,), cfg=syn.FitConfig(epochs=2),
            )
            fold = syn.make_fold(0, "noise", n_train=24, n_test=16)
            fit = rem.fit_e1(fold, 0, spec.cfg)
            frozen = fit.pred_ols_start.copy()
            pair = ("noise", 0)
            bundle = rem._FoldBaselineBundle(
                folds={pair: fold}, fingerprints={"noise_seed0": syn.fold_fingerprint(fold)},
                y_test={pair: fold.y_test}, pred_ols_start={pair: frozen},
                pred_full_baseline={pair: frozen.copy()}, pred_oracle={pair: fit.pred_oracle},
            )
            for remedy, fitter in (("E1", "fit_e1"), ("E3", "fit_e3")):
                with self.subTest(remedy=remedy):
                    rounded = dataclasses.replace(fit, remedy=remedy, pred_ols_start=frozen + 5e-7)
                    with mock.patch.object(rem, fitter, return_value=rounded):
                        checked = rem._fit_one_remedy_cell(remedy, fold, 0, spec, bundle)
                    np.testing.assert_array_equal(checked.pred_ols_start, frozen)
                    self.assertFalse(np.shares_memory(checked.pred_ols_start, frozen))
                    self.assertIs(checked.pred_remedy, rounded.pred_remedy)
                    cell = rem._build_cell_result(checked, fold, bundle.pred_full_baseline[("noise", 0)], 0.0)
                    self.assertEqual(cell.mse_ols_start, bc._mse(frozen, fold.y_test))

                    for bad in (frozen + 2e-6, frozen[:1], frozen[:, None],
                                np.full_like(frozen, np.nan), np.full_like(frozen, np.inf)):
                        with self.subTest(shape=bad.shape, first=bad.flat[0]):
                            drifted = dataclasses.replace(rounded, pred_ols_start=bad)
                            with (
                                mock.patch.object(rem, fitter, return_value=drifted),
                                self.assertRaisesRegex(RuntimeError, "OLS-start prediction drifted"),
                            ):
                                rem._fit_one_remedy_cell(remedy, fold, 0, spec, bundle)


class TrainingOnlyRidgeAndPerturbationInvarianceTests(unittest.TestCase):
    def test_e3_ridge_receives_training_rows_only(self) -> None:
        syn.configure_cpu()
        fold = syn.make_fold(0, "strong", n_train=22, n_test=15)
        cfg = syn.FitConfig(epochs=2)

        # Independently train the identical production full model to derive ground-truth eval-mode inputs.
        ref_model, ref_head, ref_scale = bc._build_initial_components(fold, 0, cfg)
        y_tr_t = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
        mask_t = torch.ones_like(y_tr_t, dtype=torch.bool)
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        edge_index, edge_type = bc._graph_tensors()

        def ref_step() -> torch.Tensor:
            out = ref_model(fold.x_train, edge_index, edge_type, ref_head(ftr), decoder_zero=False)
            return rem.supervised_loss(out.pred, y_tr_t, mask_t, ref_scale, lam=0.0, n_aux=0)

        ref_opt = training.make_optimizer(ref_model, linear_heads=[ref_head], lr=cfg.lr, weight_decay=cfg.weight_decay)
        training.fit_fixed_epochs([ref_model, ref_head], ref_step, ref_opt, cfg.epochs)
        ref_model.eval()
        ref_head.eval()
        with torch.no_grad():
            ref_head_tr = ref_head(ftr)
            ref_out = ref_model(fold.x_train, edge_index, edge_type, ref_head_tr, decoder_zero=False)
            expected_z_cpi_last = (
                rem.skip_concat(ref_out.h0, ref_out.embeddings[1], ref_out.h0.shape[1] - 1)[:, syn.CPI, :]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            mutant_z_nbr_last = (
                rem.skip_concat(ref_out.h0, ref_out.embeddings[1], ref_out.h0.shape[1] - 1)[:, syn.NBR, :]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            mutant_z_cpi_first = (
                rem.skip_concat(ref_out.h0, ref_out.embeddings[1], 0)[:, syn.CPI, :]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        mu = float(ref_scale.mean[0])
        sd = float(ref_scale.scale[0])
        head_tr_np = ref_head_tr.detach().cpu().numpy().astype(np.float64)
        expected_g_target = (fold.y_train.astype(np.float64) - (mu + head_tr_np)) / sd

        # Confirm eval-mode vs train-mode (dropout active) differs on this fold so train-mode mutant is killable.
        ref_model.train()
        with torch.no_grad():
            train_mode_out = ref_model(fold.x_train, edge_index, edge_type, ref_head_tr, decoder_zero=False)
            mutant_z_train_mode = (
                rem.skip_concat(train_mode_out.h0, train_mode_out.embeddings[1], train_mode_out.h0.shape[1] - 1)[
                    :, syn.CPI, :,
                ]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        self.assertFalse(np.array_equal(expected_z_cpi_last, mutant_z_nbr_last))
        self.assertFalse(np.array_equal(expected_z_cpi_last, mutant_z_cpi_first))
        self.assertFalse(np.array_equal(expected_z_cpi_last, mutant_z_train_mode))
        self.assertFalse(np.allclose(expected_g_target, fold.y_train.astype(np.float64) - (mu + head_tr_np)))
        self.assertFalse(np.allclose(expected_g_target, fold.y_train.astype(np.float64) / sd))

        forward_modes: list[bool] = []
        orig_forward = STGNN.forward

        def spy_forward(self_mod: STGNN, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
            forward_modes.append(bool(self_mod.training))
            return orig_forward(self_mod, *args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.object(bc, "fit_ridge_loocv", wraps=bc.fit_ridge_loocv) as spy_ridge,
            mock.patch.object(STGNN, "forward", spy_forward),
        ):
            rem.fit_e3(fold, 0, cfg)

        # First cfg.epochs calls are training; all post-training calls (extract train/test, score E3) must be eval mode.
        self.assertEqual(forward_modes[: cfg.epochs], [True] * cfg.epochs)
        self.assertTrue(all(mode is False for mode in forward_modes[cfg.epochs :]))
        self.assertGreaterEqual(len(forward_modes), cfg.epochs + 3)

        self.assertEqual(spy_ridge.call_count, 1)
        x_tr_arg, y_tr_arg, x_te_arg = spy_ridge.call_args.args[:3]
        alphas_arg = spy_ridge.call_args.kwargs.get("alphas")
        self.assertEqual(x_tr_arg.shape, (22, 2 * cfg.hidden))
        self.assertEqual(y_tr_arg.shape, (22,))
        np.testing.assert_array_equal(x_tr_arg, expected_z_cpi_last)
        np.testing.assert_array_equal(y_tr_arg, expected_g_target)
        # E3 passes only training rows (no test rows) into fit_ridge_loocv.
        self.assertEqual(x_te_arg.shape, (1, 2 * cfg.hidden))
        np.testing.assert_array_equal(x_te_arg[0], x_tr_arg[0])
        self.assertEqual(tuple(alphas_arg), bc.RIDGE_ALPHAS)

    def test_held_out_label_and_feature_perturbation_invariance_for_e1_and_e3_and_kills_leak_mutant(self) -> None:
        syn.configure_cpu()
        fold = syn.make_fold(3, "strong", n_train=22, n_test=14)
        cfg = syn.FitConfig(epochs=2)
        sentinel = 0

        # Perturb y_test only.
        y_pert = fold.y_test.copy()
        y_pert += 123.45
        fold_y_pert = dataclasses.replace(fold, y_test=y_pert)

        # Perturb non-sentinel held-out features/head columns/oracle neighbour only.
        x_pert = fold.x_test.clone()
        x_pert[1:] = x_pert[1:] * -3.5 + 9.0
        f_pert = fold.f_test.copy()
        f_pert[1:] = f_pert[1:] * -2.0 + 7.5
        nbr_pert = fold.nbr_test.copy()
        nbr_pert[1:] = nbr_pert[1:] * -4.0 + 11.0
        fold_x_pert = dataclasses.replace(fold, x_test=x_pert, f_test=f_pert, nbr_test=nbr_pert)

        e1_base = rem.fit_e1(fold, 3, cfg)
        e1_y = rem.fit_e1(fold_y_pert, 3, cfg)
        e1_x = rem.fit_e1(fold_x_pert, 3, cfg)

        self.assertEqual(e1_base.trained_state_sha256, e1_y.trained_state_sha256)
        self.assertEqual(e1_base.trained_state_sha256, e1_x.trained_state_sha256)
        np.testing.assert_array_equal(e1_base.pred_remedy, e1_y.pred_remedy)
        self.assertEqual(float(e1_base.pred_remedy[sentinel]), float(e1_x.pred_remedy[sentinel]))

        e3_base = rem.fit_e3(fold, 3, cfg)
        e3_y = rem.fit_e3(fold_y_pert, 3, cfg)
        e3_x = rem.fit_e3(fold_x_pert, 3, cfg)

        self.assertEqual(e3_base.trained_state_sha256, e3_y.trained_state_sha256)
        self.assertEqual(e3_base.trained_state_sha256, e3_x.trained_state_sha256)
        self.assertEqual(e3_base.selected_alpha, e3_y.selected_alpha)
        self.assertEqual(e3_base.selected_alpha, e3_x.selected_alpha)
        assert e3_base.ridge_fit is not None and e3_y.ridge_fit is not None and e3_x.ridge_fit is not None
        np.testing.assert_array_equal(e3_base.ridge_fit.slopes, e3_y.ridge_fit.slopes)
        np.testing.assert_array_equal(e3_base.ridge_fit.slopes, e3_x.ridge_fit.slopes)
        np.testing.assert_array_equal(e3_base.ridge_fit.x_mean, e3_x.ridge_fit.x_mean)
        np.testing.assert_array_equal(e3_base.ridge_fit.x_std, e3_x.ridge_fit.x_std)
        np.testing.assert_array_equal(e3_base.pred_remedy, e3_y.pred_remedy)
        self.assertEqual(float(e3_base.pred_remedy[sentinel]), float(e3_x.pred_remedy[sentinel]))

        # Mutant killed: transductive scaler leaking x_test into z-scoring changes sentinel prediction.
        z_tr = e3_base.z_train_cpi
        z_te = e3_base.z_test_cpi
        z_te_pert = e3_x.z_test_cpi
        assert z_tr is not None and z_te is not None and z_te_pert is not None
        leaky_mean_base = np.vstack([z_tr, z_te]).mean(axis=0)
        leaky_mean_pert = np.vstack([z_tr, z_te_pert]).mean(axis=0)
        self.assertFalse(np.allclose(leaky_mean_base, leaky_mean_pert))


class ExploratoryRuleBoundaryTests(unittest.TestCase):
    def _make_record(
        self,
        remedy: str,
        fold: str,
        seed: int,
        *,
        mse_ols: float,
        mse_full: float,
        mse_oracle: float,
        mse_remedy: float,
        run_status: str = "ok",
    ) -> rem.RemedySeedSummaryInput:
        return rem.RemedySeedSummaryInput(
            remedy=remedy,
            fold=fold,
            seed=seed,
            mse_ols_start=mse_ols,
            mse_full_baseline=mse_full,
            mse_oracle=mse_oracle,
            mse_remedy=mse_remedy,
            run_status=run_status,
        )

    def test_exploratory_improvement_passes_when_strong_diff_positive_oracle_gaps_positive_and_noise_le_102(self) -> None:
        rows: list[rem.RemedySeedSummaryInput] = []
        for s in range(5):
            # strong: ols=10, oracle=2 (gap=8), full=9.2 (share=0.10), remedy=8.4 (share=0.20, diff=+0.10)
            rows.append(self._make_record("E1", "strong", s, mse_ols=10.0, mse_full=9.2, mse_oracle=2.0, mse_remedy=8.4))
            # noise: exact 1.02 boundary passes (<= 1.02)
            rows.append(self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.02))
        verdict = rem.evaluate_exploratory_remedy("E1", rows)
        self.assertTrue(verdict["evaluable"])
        self.assertTrue(verdict["all_five_oracle_gaps_positive"])
        self.assertTrue(verdict["noise_parity_passed"])
        self.assertTrue(verdict["signal_improvement_passed"])
        self.assertTrue(verdict["exploratory_signal_improvement"])
        self.assertEqual(verdict["exploratory_verdict"], "exploratory_improvement")
        self.assertFalse(verdict["confirmatory_claim"])
        self.assertFalse(verdict["adopted_into_v2"])
        self.assertAlmostEqual(float(verdict["mean_strong_recoverable_diff_vs_full"]), 0.10, places=12)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(verdict["mean_noise_ratio_vs_ols_start"]), 1.02, places=12)  # type: ignore[arg-type]

    def test_exact_tie_fails_improvement_and_noise_above_102_rejects_and_nonfinite_or_gap_le0_not_evaluable(self) -> None:
        # 1) Exact tie on strong recoverable share (diff == 0.0) FAILS improvement.
        tie_rows = [
            self._make_record("E1", "strong", s, mse_ols=10.0, mse_full=9.0, mse_oracle=2.0, mse_remedy=9.0)
            for s in range(5)
        ] + [
            self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.00)
            for s in range(5)
        ]
        v_tie = rem.evaluate_exploratory_remedy("E1", tie_rows)
        self.assertTrue(v_tie["evaluable"])
        self.assertFalse(v_tie["signal_improvement_passed"])
        self.assertFalse(v_tie["exploratory_signal_improvement"])
        self.assertEqual(v_tie["exploratory_verdict"], "no_exploratory_improvement_signal_tie_or_worse")

        # 2) Noise ratio 1.020001 (> 1.02) fails noise parity and rejects remedy even with strong gain.
        bad_noise_rows = [
            self._make_record("E3", "strong", s, mse_ols=10.0, mse_full=9.0, mse_oracle=2.0, mse_remedy=5.0)
            for s in range(5)
        ] + [
            self._make_record("E3", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.020001)
            for s in range(5)
        ]
        v_noise = rem.evaluate_exploratory_remedy("E3", bad_noise_rows)
        self.assertTrue(v_noise["evaluable"])
        self.assertTrue(v_noise["signal_improvement_passed"])
        self.assertFalse(v_noise["noise_parity_passed"])
        self.assertFalse(v_noise["exploratory_signal_improvement"])
        self.assertEqual(v_noise["exploratory_verdict"], "rejected_noise_parity_failure")

        # 3) Non-positive oracle gap on one strong seed (gap == 0.0) -> not evaluable.
        zero_gap_rows = [
            self._make_record("E1", "strong", s, mse_ols=10.0, mse_full=9.0, mse_oracle=10.0 if s == 2 else 2.0, mse_remedy=8.0)
            for s in range(5)
        ] + [
            self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.00)
            for s in range(5)
        ]
        v_gap = rem.evaluate_exploratory_remedy("E1", zero_gap_rows)
        self.assertFalse(v_gap["evaluable"])
        self.assertFalse(v_gap["all_five_oracle_gaps_positive"])
        self.assertIsNone(v_gap["exploratory_signal_improvement"])
        self.assertEqual(v_gap["exploratory_verdict"], "not_evaluable_nonpositive_oracle_gap")

        # 4) Non-finite seed MSE or failed seed -> not evaluable, no replacement.
        nan_rows = [
            self._make_record("E1", "strong", s, mse_ols=10.0, mse_full=9.0, mse_oracle=2.0, mse_remedy=math.nan if s == 4 else 8.0)
            for s in range(5)
        ] + [
            self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.00)
            for s in range(5)
        ]
        v_nan = rem.evaluate_exploratory_remedy("E1", nan_rows)
        self.assertFalse(v_nan["evaluable"])
        self.assertIsNone(v_nan["exploratory_signal_improvement"])
        self.assertEqual(v_nan["exploratory_verdict"], "not_evaluable_failed_or_nonfinite_seed")

        # 5) Missing seed (4/5) -> not evaluable.
        v_short = rem.evaluate_exploratory_remedy("E1", tie_rows[1:])
        self.assertFalse(v_short["evaluable"])
        self.assertEqual(v_short["exploratory_verdict"], "not_evaluable_incomplete_seeds")

        # 6) Unrounded precision boundary: rounding MSEs to 4 decimals would turn +1e-5 diff into 0.0 tie.
        unrounded_rows = [
            self._make_record("E1", "strong", s, mse_ols=10.0, mse_full=9.00001, mse_oracle=2.0, mse_remedy=9.0)
            for s in range(5)
        ] + [
            self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.019999)
            for s in range(5)
        ]
        v_unr = rem.evaluate_exploratory_remedy("E1", unrounded_rows)
        self.assertTrue(v_unr["exploratory_signal_improvement"])

        # 7) Duplicate / replacement seed after a failed/NaN seed must be rejected, never silently overwritten.
        replacement_rows = [
            self._make_record("E1", "strong", 0, mse_ols=10.0, mse_full=9.2, mse_oracle=2.0, mse_remedy=math.nan, run_status="failed"),
            *unrounded_rows,
        ]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            rem.evaluate_exploratory_remedy("E1", replacement_rows)

        # 8) Bool seed (subclass of int) must be rejected explicitly.
        bool_seed_rows = [
            self._make_record("E1", "strong", True, mse_ols=10.0, mse_full=9.2, mse_oracle=2.0, mse_remedy=8.4),  # type: ignore[arg-type]
        ]
        with self.assertRaisesRegex(ValueError, "exact int"):
            rem.evaluate_exploratory_remedy("E1", bool_seed_rows)

        # 9) Strictly positive subnormal oracle gap (1e-320) causing inf - inf = nan after division -> not evaluable.
        overflow_rows = [
            self._make_record(
                "E1",
                "strong",
                s,
                mse_ols=1e-320 if s == 0 else 1.0,
                mse_full=0.5,
                mse_oracle=0.0 if s == 0 else 0.2,
                mse_remedy=0.4,
            )
            for s in range(5)
        ] + [
            self._make_record("E1", "noise", s, mse_ols=1.0, mse_full=1.03, mse_oracle=0.99, mse_remedy=1.00)
            for s in range(5)
        ]
        v_ovf = rem.evaluate_exploratory_remedy("E1", overflow_rows)
        self.assertFalse(v_ovf["evaluable"])
        self.assertTrue(v_ovf["all_five_oracle_gaps_positive"])
        self.assertIsNone(v_ovf["exploratory_signal_improvement"])
        self.assertEqual(v_ovf["exploratory_verdict"], "not_evaluable_failed_or_nonfinite_seed")


class ProtectedPathsAndProvenanceTests(unittest.TestCase):
    def test_refuses_all_protected_prior_wave_paths_duplicates_and_split_dirs(self) -> None:
        protected_names = (
            "reproduction.csv",
            "manifest.json",
            "paired.csv",
            "paired-manifest.json",
            "paired-predictions.npz",
            "stages.csv",
            "decomposition.csv",
            "dynamics.csv",
            "bc-manifest.json",
            "bc-predictions.npz",
            "learnability.csv",
            "learnability-stages.csv",
            "d-manifest.json",
            "d-predictions.npz",
            "README.md",
            "analysis.md",
        )
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for name in protected_names:
                p = VER_DIR / name
                with self.assertRaisesRegex(ValueError, "protected", msg=f"failed to refuse protected {name}"):
                    rem.RemediesOutputs(
                        remedies_csv=p if name.endswith(".csv") else base / "remedies.csv",
                        manifest=p if name.endswith((".json", ".md")) else base / "e-manifest.json",
                        predictions=p if name.endswith(".npz") else base / "e-predictions.npz",
                    )

            # Duplicate output paths rejected.
            with self.assertRaisesRegex(ValueError, "distinct"):
                rem.RemediesOutputs(base / "a.csv", base / "a.csv", base / "a.npz")

            # Non-.npz predictions rejected.
            with self.assertRaisesRegex(ValueError, r"\.npz"):
                rem.RemediesOutputs(base / "a.csv", base / "a.json", base / "a.npy")

            # Split directory output bundle rejected.
            with self.assertRaisesRegex(ValueError, "same directory"):
                rem.RemediesOutputs(base / "d1" / "remedies.csv", base / "d2" / "e-manifest.json", base / "d1" / "e-predictions.npz")

            # Partial canonical paths and role-swapped canonical paths rejected.
            canon_dir = base / "canon_role_check"
            c_csv = (canon_dir / "remedies.csv").resolve()
            c_man = (canon_dir / "e-manifest.json").resolve()
            c_npz = (canon_dir / "e-predictions.npz").resolve()
            with (
                mock.patch.object(rem, "_CANONICAL_ROLE_PATHS", (c_csv, c_man, c_npz)),
                mock.patch.object(rem, "_CANONICAL_OUTPUTS", frozenset({c_csv, c_man, c_npz})),
            ):
                with self.assertRaisesRegex(ValueError, "partial or misassigned canonical"):
                    rem.RemediesOutputs(c_csv, canon_dir / "other-manifest.json", canon_dir / "other.npz")
                with self.assertRaisesRegex(ValueError, "partial or misassigned canonical"):
                    rem.RemediesOutputs(c_man, c_csv, c_npz)

    def test_refuses_canonical_override_and_tampered_provenance_before_reserving_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            canon_dir = base / "canon"
            canon_outputs = rem.RemediesOutputs(
                canon_dir / "remedies.csv",
                canon_dir / "e-manifest.json",
                canon_dir / "e-predictions.npz",
            )
            prov = _make_provenance(base)
            reduced_spec = rem.ERunSpec(
                provenance=prov,
                remedies=("E1",),
                conditions=("strong",),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=1),
            )
            with mock.patch.object(rem, "_CANONICAL_ROLE_PATHS", (
                canon_outputs.remedies_csv.resolve(),
                canon_outputs.manifest.resolve(),
                canon_outputs.predictions.resolve(),
            )), mock.patch.object(rem, "_CANONICAL_OUTPUTS", frozenset({
                canon_outputs.remedies_csv.resolve(),
                canon_outputs.manifest.resolve(),
                canon_outputs.predictions.resolve(),
            })):
                with self.assertRaisesRegex(ValueError, "non-canonical"):
                    rem.run_e(canon_outputs, lambda _: None, reduced_spec)
                self.assertFalse(canon_outputs.manifest.exists())

            # Tampered pinned baseline SHA rejected before reservation.
            bad_ref = dataclasses.replace(_make_baseline_ref(), expected_d_manifest_sha256="0" * 64)
            bad_prov = _make_provenance(base, prov_overrides={"baseline_ref": bad_ref})
            bad_spec = rem.ERunSpec(provenance=bad_prov, remedies=("E1",), conditions=("strong",), seeds=(0,), cfg=syn.FitConfig(epochs=1))
            out = _make_outputs(base, "bad_ref")
            with self.assertRaisesRegex(ValueError, "pinned Wave D"):
                rem.run_e(out, lambda _: None, bad_spec)
            self.assertFalse(out.manifest.exists())

            # Tampered approval receipt rejected before reservation.
            bad_rec_prov = _make_provenance(base, receipt_overrides={"wave": "D"})
            bad_rec_spec = rem.ERunSpec(provenance=bad_rec_prov, remedies=("E1",), conditions=("strong",), seeds=(0,), cfg=syn.FitConfig(epochs=1))
            out2 = _make_outputs(base, "bad_rec")
            with self.assertRaisesRegex(ValueError, "wave='E'"):
                rem.run_e(out2, lambda _: None, bad_rec_spec)
            self.assertFalse(out2.manifest.exists())

            # Placeholder image_id rejected in provenance construction.
            with self.assertRaisesRegex(ValueError, "image_id"):
                _make_provenance(base, prov_overrides={"image_id": "tbd"})


class EndToEndAuditCheckpointsAndPostPublicationTests(unittest.TestCase):
    def _assert_csv_mutant_fails(
        self,
        out_dir: Path,
        filename: str,
        mutated_rows: list[dict[str, str]],
        outputs: rem.RemediesOutputs,
        pattern: str,
    ) -> None:
        mut_path = out_dir / filename
        bc._write_csv(mut_path, mutated_rows)
        with self.assertRaisesRegex(RuntimeError, pattern):
            rem.verify_e_outputs(
                rem.RemediesOutputs(mut_path, outputs.manifest, outputs.predictions),
                paired_predictions_file=VER_DIR / "paired-predictions.npz",
            )

    def _assert_npz_mutant_fails(
        self,
        out_dir: Path,
        filename: str,
        outputs: rem.RemediesOutputs,
        mutate: object,
        pattern: str,
    ) -> None:
        mut_npz = out_dir / filename
        with np.load(outputs.predictions, allow_pickle=False) as npz:
            arrs = {k: npz[k].copy() for k in npz.files}
        mutate(arrs)  # type: ignore[operator]
        bc._write_predictions(mut_npz, arrs)
        with self.assertRaisesRegex(RuntimeError, pattern):
            rem.verify_e_outputs(
                rem.RemediesOutputs(outputs.remedies_csv, outputs.manifest, mut_npz),
                paired_predictions_file=VER_DIR / "paired-predictions.npz",
            )

    def test_end_to_end_run_e_independent_audit_and_kills_audit_mutants(self) -> None:
        syn.configure_cpu()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            prov = _make_provenance(base)
            outputs = _make_outputs(base, "e2e")
            # Run E1 and E3 on seed 0 for noise & strong with 2 epochs (fast, non-canonical).
            spec = rem.ERunSpec(
                provenance=prov,
                remedies=("E1", "E3"),
                conditions=("noise", "strong"),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=2),
            )
            logs: list[str] = []
            with forbid_real_data():
                results = rem.run_e(outputs, logs.append, spec, test_path=Path(__file__).resolve())

            self.assertEqual(len(results), 4)
            manifest = json.loads(outputs.manifest.read_text())
            self.assertEqual(manifest["status"], "complete_noncanonical")
            self.assertFalse(manifest["canonical_publication"])
            self.assertFalse(manifest["real_data_read"])
            self.assertFalse(manifest["historical_d066_match_claimed"])
            self.assertFalse(manifest["confirmatory_claim"])
            self.assertFalse(manifest["adopted_into_v2"])
            self.assertEqual(manifest["completed_runs"], 4)
            self.assertEqual(manifest["expected_runs"], 4)
            self.assertEqual(manifest["output_sha256"]["remedies_csv"], _sha256(outputs.remedies_csv))
            self.assertEqual(manifest["output_sha256"]["e_predictions_npz"], _sha256(outputs.predictions))

            # No leftover staged .gen files after completion.
            self.assertEqual(list(outputs.manifest.parent.glob(".*.gen*")), [])

            # Check remedies.csv has 4 run rows + 4 explicit unrun rows = 8 rows.
            with outputs.remedies_csv.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 8)
            run_rows = [r for r in rows if r["status"] == "run"]
            unrun_rows = [r for r in rows if r["status"] == "unrun"]
            self.assertEqual(len(run_rows), 4)
            self.assertEqual([r["remedy"] for r in unrun_rows], ["E2", "E4", "E5", "E6"])
            for ur in unrun_rows:
                self.assertEqual(ur["unrun_reason"], rem.REMEDY_REGISTRY[ur["remedy"]].unrun_reason)
                self.assertEqual(ur["mse_remedy"], "")

            e2e_dir = base / "e2e"
            strong_idx = next(i for i, r in enumerate(rows) if r["status"] == "run" and r["fold"] == "strong")
            e1_idx = next(i for i, r in enumerate(rows) if r["remedy"] == "E1")
            e3_idx = next(i for i, r in enumerate(rows) if r["remedy"] == "E3")

            def _clone_with(idx: int, col: str, val: str) -> list[dict[str, str]]:
                cloned = [dict(r) for r in rows]
                cloned[idx][col] = val
                return cloned

            # CSV audit mutants 1-10.
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_mse.csv", _clone_with(0, "mse_remedy", str(float(rows[0]["mse_remedy"]) + 1e-6)),
                outputs, "mse_remedy",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_drop.csv", [dict(r) for r in rows if r["remedy"] != "E4"], outputs, "unrun",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_diff.csv",
                _clone_with(strong_idx, "diff_recoverable_vs_full", str(float(rows[strong_idx]["diff_recoverable_vs_full"]) + 0.01)),
                outputs, "diff_recoverable_vs_full",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_init.csv", _clone_with(0, "init_backbone_sha256", "0" * 64), outputs, "parity mismatch",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_e1_norm.csv", _clone_with(e1_idx, "decoder_out_init_weight_norm", "0.0"),
                outputs, "decoder_out_init_weight_norm",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_e3_alpha.csv", _clone_with(e3_idx, "selected_alpha", "42.0"), outputs, "selected_alpha",
            )
            blank_both = [
                {**r, "init_backbone_sha256": ""} if r["status"] == "run" and r["fold"] == "strong" else dict(r)
                for r in rows
            ]
            self._assert_csv_mutant_fails(e2e_dir, "mut_blank_sha.csv", blank_both, outputs, "init_backbone_sha256")
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_elig.csv", _clone_with(0, "eligible", "False"), outputs, "metadata mismatch",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_neg_loo.csv", _clone_with(e3_idx, "train_loo_mse", "-0.1"), outputs, "train_loo_mse",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_sig.csv", _clone_with(0, "fold", "signal"), outputs, "condition",
            )

            # NPZ audit mutants: permuted y_test, drifted pred_full_baseline vs A-prime, extra key.
            self._assert_npz_mutant_fails(
                e2e_dir, "mut_y.npz", outputs,
                lambda a: a.__setitem__("strong_seed0_y_test", a["strong_seed0_y_test"][::-1].copy()),
                "y_test",
            )
            self._assert_npz_mutant_fails(
                e2e_dir, "mut_full.npz", outputs,
                lambda a: a.__setitem__("strong_seed0_pred_full_baseline", a["strong_seed0_pred_full_baseline"] + 1e-3),
                "A-prime",
            )
            self._assert_npz_mutant_fails(
                e2e_dir, "mut_extra.npz", outputs,
                lambda a: a.__setitem__("rogue_key", np.zeros(5, dtype=np.float64)),
                "unexpected keys",
            )

            # Non-blank recoverable cell on undefined_nonpositive_gap row -> must fail.
            bad_gap_row = {
                "fold": "strong",
                "recoverable_status": "undefined_nonpositive_gap",
                "recoverable_remedy": "0.5",
                "recoverable_full_baseline": "",
                "diff_recoverable_vs_full": "",
            }
            with self.assertRaisesRegex(RuntimeError, "blank"):
                rem._verify_run_recoverable(bad_gap_row, "E1_strong_seed0", (1.0, 0.9, 1.0, 0.8))

            # Noise-row status and blank-column mutants on e2e fixture.
            noise_idx = next(i for i, r in enumerate(rows) if r["status"] == "run" and r["fold"] == "noise")
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_noise_blank.csv", _clone_with(noise_idx, "recoverable_remedy", "0.1"),
                outputs, "must leave recoverable_remedy blank",
            )
            self._assert_csv_mutant_fails(
                e2e_dir, "mut_noise_status.csv", _clone_with(noise_idx, "recoverable_status", "defined"),
                outputs, "not_applicable_noise",
            )

            # Contract-level _verify_cell_contract checks: passing control + wrong y_test/fold/n_test mutants.
            fps = manifest["fold_fingerprints"]
            valid_contract = rem.EVerificationContract(
                expected_cells=(("E1", "noise", 0), ("E3", "noise", 0), ("E1", "strong", 0), ("E3", "strong", 0)),
                expected_n_test=syn.N_TEST,
                expected_y_test_sha256={
                    ("noise", 0): fps["noise_seed0"]["y_test"],
                    ("strong", 0): fps["strong_seed0"]["y_test"],
                },
                expected_fold_combined_sha256={
                    ("noise", 0): fps["noise_seed0"]["combined"],
                    ("strong", 0): fps["strong_seed0"]["combined"],
                },
                canonical=False,
            )
            self.assertEqual(
                rem.verify_e_outputs(outputs, valid_contract, paired_predictions_file=VER_DIR / "paired-predictions.npz"),
                {"run_rows": 4, "unrun_rows": 4, "total_rows": 8},
            )
            bad_y_contract = dataclasses.replace(
                valid_contract,
                expected_y_test_sha256={**valid_contract.expected_y_test_sha256, ("strong", 0): "0" * 64},
            )
            with self.assertRaisesRegex(RuntimeError, "ordered y_test hash mismatch"):
                rem.verify_e_outputs(outputs, bad_y_contract, paired_predictions_file=VER_DIR / "paired-predictions.npz")
            bad_fp_contract = dataclasses.replace(
                valid_contract,
                expected_fold_combined_sha256={**valid_contract.expected_fold_combined_sha256, ("strong", 0): "0" * 64},
            )
            with self.assertRaisesRegex(RuntimeError, "fold_combined_sha256 mismatch"):
                rem.verify_e_outputs(outputs, bad_fp_contract, paired_predictions_file=VER_DIR / "paired-predictions.npz")
            bad_n_contract = dataclasses.replace(valid_contract, expected_n_test=syn.N_TEST - 1)
            with self.assertRaisesRegex(RuntimeError, "y_test row count mismatch"):
                rem.verify_e_outputs(outputs, bad_n_contract, paired_predictions_file=VER_DIR / "paired-predictions.npz")

            # Fresh reservation refuses to overwrite existing completed bundle without deleting it.
            orig_manifest_bytes = outputs.manifest.read_bytes()
            with self.assertRaises(FileExistsError):
                rem.run_e(outputs, lambda _: None, spec, test_path=Path(__file__).resolve())
            self.assertEqual(outputs.manifest.read_bytes(), orig_manifest_bytes)

    def test_checkpoint_interruption_and_post_complete_interruption_preserve_published_canonical_manifest(self) -> None:
        syn.configure_cpu()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            prov = _make_provenance(base)
            spec = rem.ERunSpec(
                provenance=prov,
                remedies=("E1", "E3"),
                conditions=("strong",),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=1),
            )

            # Case A: interrupt during the 2nd remedy fit -> manifest status is 'interrupted' with valid gen001 files.
            out_mid = _make_outputs(base, "mid_interrupt")
            with (
                mock.patch.object(rem, "fit_e3", side_effect=KeyboardInterrupt("simulated mid-run interrupt")),
                self.assertRaises(KeyboardInterrupt),
            ):
                rem.run_e(out_mid, lambda _: None, spec, test_path=Path(__file__).resolve())
            mid_man = json.loads(out_mid.manifest.read_text())
            self.assertEqual(mid_man["status"], "interrupted")
            self.assertEqual(mid_man["checkpoint_generation"], 1)
            gen_csv = out_mid.manifest.parent / str(mid_man["checkpoint_files"]["remedies_csv"])
            gen_npz = out_mid.manifest.parent / str(mid_man["checkpoint_files"]["e_predictions_npz"])
            self.assertTrue(gen_csv.is_file())
            self.assertTrue(gen_npz.is_file())
            self.assertEqual(_sha256(gen_csv), mid_man["output_sha256"]["remedies_csv"])
            self.assertEqual(_sha256(gen_npz), mid_man["output_sha256"]["e_predictions_npz"])

            # Case B: interrupt right after manifest replacement on gen001 -> published gen001 files stay intact.
            out_after_replace = _make_outputs(base, "after_replace")
            real_write_man = bc._write_manifest

            def interrupt_after_gen1_replace(path: Path, payload: Mapping[str, object]) -> None:
                real_write_man(path, payload)
                if payload.get("checkpoint_generation") == 1 and payload.get("status") == "running":
                    raise KeyboardInterrupt("simulated interrupt right after gen001 manifest replace")

            with (
                mock.patch.object(bc, "_write_manifest", side_effect=interrupt_after_gen1_replace),
                self.assertRaises(KeyboardInterrupt),
            ):
                rem.run_e(out_after_replace, lambda _: None, spec, test_path=Path(__file__).resolve())
            rep_man = json.loads(out_after_replace.manifest.read_text())
            self.assertEqual(rep_man["status"], "interrupted")
            self.assertEqual(rep_man["checkpoint_generation"], 1)
            rep_csv = out_after_replace.manifest.parent / str(rep_man["checkpoint_files"]["remedies_csv"])
            rep_npz = out_after_replace.manifest.parent / str(rep_man["checkpoint_files"]["e_predictions_npz"])
            self.assertTrue(rep_csv.is_file())
            self.assertTrue(rep_npz.is_file())
            self.assertEqual(_sha256(rep_csv), rep_man["output_sha256"]["remedies_csv"])
            self.assertEqual(_sha256(rep_npz), rep_man["output_sha256"]["e_predictions_npz"])

            # Case C: interrupt AFTER canonical complete manifest write -> terminal complete bytes stay intact!
            canon_dir = base / "canon_complete_interrupt"
            out_canon = rem.RemediesOutputs(
                canon_dir / "remedies.csv",
                canon_dir / "e-manifest.json",
                canon_dir / "e-predictions.npz",
            )
            real_unlink = Path.unlink
            complete_bytes_at_publish: list[bytes] = []

            def fail_post_complete_cleanup(self_path: Path, missing_ok: bool = False) -> None:
                if ".gen002." in self_path.name and out_canon.manifest.is_file():
                    raw = out_canon.manifest.read_bytes()
                    if json.loads(raw).get("status") == "complete":
                        complete_bytes_at_publish.append(raw)
                        raise KeyboardInterrupt("simulated interrupt after canonical complete publication")
                real_unlink(self_path, missing_ok=missing_ok)

            with (
                mock.patch.object(rem, "_CANONICAL_ROLE_PATHS", (
                    out_canon.remedies_csv.resolve(),
                    out_canon.manifest.resolve(),
                    out_canon.predictions.resolve(),
                )),
                mock.patch.object(rem, "_CANONICAL_OUTPUTS", frozenset({
                    out_canon.remedies_csv.resolve(),
                    out_canon.manifest.resolve(),
                    out_canon.predictions.resolve(),
                })),
                mock.patch.object(rem, "is_canonical_grid", return_value=True),
                mock.patch.object(rem, "_enforce_canonical_counts", return_value=None),
                mock.patch.object(Path, "unlink", fail_post_complete_cleanup),
                self.assertRaises(KeyboardInterrupt),
            ):
                rem.run_e(out_canon, lambda _: None, spec, test_path=Path(__file__).resolve())

            self.assertEqual(len(complete_bytes_at_publish), 1)
            self.assertEqual(out_canon.manifest.read_bytes(), complete_bytes_at_publish[0])
            fin_man = json.loads(out_canon.manifest.read_text())
            self.assertEqual(fin_man["status"], "complete")
            self.assertTrue(fin_man["canonical_publication"])
            self.assertIsNone(fin_man["error"])
            self.assertEqual(fin_man["output_sha256"]["remedies_csv"], _sha256(out_canon.remedies_csv))
            self.assertEqual(fin_man["output_sha256"]["e_predictions_npz"], _sha256(out_canon.predictions))

    def test_post_publication_bundle_verifier_works_on_fixture_and_survives_canonical_presence(self) -> None:
        syn.configure_cpu()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            prov = _make_provenance(base)
            outputs = _make_outputs(base, "postpub")
            spec = rem.ERunSpec(
                provenance=prov,
                remedies=("E1", "E3"),
                conditions=("noise", "strong"),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=1),
            )
            rem.run_e(outputs, lambda _: None, spec, test_path=Path(__file__).resolve())
            report = rem.verify_published_e_bundle(
                outputs,
                paired_predictions_file=VER_DIR / "paired-predictions.npz",
                require_canonical=False,
            )
            self.assertEqual(report["run_rows"], 4)
            self.assertEqual(report["unrun_rows"], 4)

            orig_man = json.loads(outputs.manifest.read_text())

            # Mutant A: tampered summary exploratory_verdict / adopted_into_v2 fails verify_published_e_bundle.
            man_bad_verdict = json.loads(json.dumps(orig_man))
            man_bad_verdict["summary"]["evaluated_remedies"]["E1"]["exploratory_verdict"] = "exploratory_improvement"
            p_bad_v = outputs.manifest.parent / "bad-verdict-manifest.json"
            bc._write_manifest(p_bad_v, man_bad_verdict)
            with self.assertRaisesRegex(RuntimeError, "summary"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_v, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=False,
                )

            man_bad_adopt = json.loads(json.dumps(orig_man))
            man_bad_adopt["summary"]["evaluated_remedies"]["E1"]["adopted_into_v2"] = True
            p_bad_a = outputs.manifest.parent / "bad-adopt-manifest.json"
            bc._write_manifest(p_bad_a, man_bad_adopt)
            with self.assertRaisesRegex(RuntimeError, "summary"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_a, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=False,
                )

            # Mutant B: tampered checkpoint_files pointing to .gen file fails verify_published_e_bundle.
            man_bad_ckpt = json.loads(json.dumps(orig_man))
            man_bad_ckpt["checkpoint_files"]["remedies_csv"] = ".remedies.csv.gen004.csv"
            p_bad_c = outputs.manifest.parent / "bad-ckpt-manifest.json"
            bc._write_manifest(p_bad_c, man_bad_ckpt)
            with self.assertRaisesRegex(RuntimeError, "checkpoint_files"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_c, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=False,
                )

            # Mutant C: tampered fold_fingerprints fails independent syn.fold_fingerprint recomputation.
            man_bad_fp = json.loads(json.dumps(orig_man))
            man_bad_fp["fold_fingerprints"]["strong_seed0"]["y_test"] = "0" * 64
            p_bad_fp = outputs.manifest.parent / "bad-fp-manifest.json"
            bc._write_manifest(p_bad_fp, man_bad_fp)
            with self.assertRaisesRegex(RuntimeError, "fold_fingerprints"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_fp, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=False,
                )

            # Mutant D: canonical verification rejects tampered config, wrong completed_runs, and unpinned paired_predictions.
            man_canon_bad_cfg = json.loads(json.dumps(orig_man))
            man_canon_bad_cfg["status"] = "complete"
            man_canon_bad_cfg["canonical_publication"] = True
            man_canon_bad_cfg["config"]["epochs"] = 5
            p_bad_cfg = outputs.manifest.parent / "bad-canon-cfg-manifest.json"
            bc._write_manifest(p_bad_cfg, man_canon_bad_cfg)
            with self.assertRaisesRegex(RuntimeError, "canonical"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_cfg, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=True,
                )

            man_canon_bad_runs = json.loads(json.dumps(orig_man))
            man_canon_bad_runs["status"] = "complete"
            man_canon_bad_runs["canonical_publication"] = True
            man_canon_bad_runs["completed_runs"] = 19
            p_bad_runs = outputs.manifest.parent / "bad-canon-runs-manifest.json"
            bc._write_manifest(p_bad_runs, man_canon_bad_runs)
            with self.assertRaisesRegex(RuntimeError, "completed_runs|canonical"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_runs, outputs.predictions),
                    paired_predictions_file=VER_DIR / "paired-predictions.npz",
                    require_canonical=True,
                )

            fake_paired_npz = base / "fake-paired-predictions.npz"
            fake_paired_npz.write_bytes(b"not-the-pinned-archive")
            with self.assertRaisesRegex(RuntimeError, "pinned"):
                rem.verify_published_e_bundle(
                    rem.RemediesOutputs(outputs.remedies_csv, p_bad_cfg, outputs.predictions),
                    paired_predictions_file=fake_paired_npz,
                    require_canonical=True,
                )

            # Mutant E: numeric float summary tampering caught by _assert_summary_matches.
            exp_sum = {
                "evaluated_remedies": {"E1": {"mean_strong_recoverable_diff_vs_full": 0.123456789}},
            }
            bad_sum = {
                "evaluated_remedies": {"E1": {"mean_strong_recoverable_diff_vs_full": 0.123456999}},
            }
            with self.assertRaisesRegex(RuntimeError, "summary"):
                rem._assert_summary_matches(bad_sum, exp_sum)

        # If canonical outputs already exist after publication, verify them without breaking pre-publication runs.
        canon = rem.RemediesOutputs()
        if canon.manifest.is_file():
            report = rem.verify_published_e_bundle(
                canon,
                paired_predictions_file=VER_DIR / "paired-predictions.npz",
                require_canonical=True,
            )
            self.assertEqual(report["run_rows"], 20)
            self.assertEqual(report["unrun_rows"], 4)

    def test_canonical_bundle_verifier_unmocked_success_path_and_isolated_mutants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out_dir = base / "canon_fixture"
            outputs = rem.RemediesOutputs(
                out_dir / "remedies.csv",
                out_dir / "e-manifest.json",
                out_dir / "e-predictions.npz",
            )
            run_rows: list[dict[str, object]] = []
            pred_arrays: dict[str, np.ndarray] = {}
            fingerprints: dict[str, dict[str, str]] = {}
            dummy_hex = "a" * 64

            with np.load(VER_DIR / "paired-predictions.npz", allow_pickle=False) as p_npz:
                for cond in rem.E_CONDITIONS:
                    for seed in rem.E_SEEDS:
                        prefix = f"{cond}_seed{seed}"
                        fold = syn.make_fold(seed, cond)
                        fp = syn.fold_fingerprint(fold)
                        fingerprints[prefix] = fp
                        y = np.asarray(p_npz[f"{prefix}_y_test"], dtype=np.float64)
                        p_ols = np.asarray(p_npz[f"{prefix}_pred_ols_start"], dtype=np.float64)
                        p_full = np.asarray(p_npz[f"{prefix}_pred_full"], dtype=np.float64)
                        p_or = np.asarray(p_npz[f"{prefix}_pred_oracle"], dtype=np.float64)
                        pred_arrays[f"{prefix}_y_test"] = y
                        pred_arrays[f"{prefix}_pred_ols_start"] = p_ols
                        pred_arrays[f"{prefix}_pred_full_baseline"] = p_full
                        pred_arrays[f"{prefix}_pred_oracle"] = p_or

                        for rid, weight in (("E1", 0.5), ("E3", 0.8)):
                            pred_r = weight * p_full + (1.0 - weight) * p_ols
                            pred_arrays[f"{prefix}_pred_{rid}"] = pred_r
                            fit_stub = rem.RemedyFitOutput(
                                remedy=rid,
                                fold_kind=cond,
                                seed=seed,
                                fold_combined_sha256=fp["combined"],
                                init_backbone_sha256=dummy_hex,
                                init_state_sha256=dummy_hex,
                                trained_state_sha256=dummy_hex,
                                pred_ols_start=p_ols,
                                pred_full_baseline=p_full,
                                pred_oracle=p_or,
                                pred_remedy=pred_r,
                                decoder_out_init_weight_norm=0.004 if rid == "E1" else 0.0,
                                g_cpi_test_abs_mean=0.01,
                                g_test_max_abs=0.05,
                                selected_alpha=1.0 if rid == "E3" else None,
                                train_loo_mse=0.5 if rid == "E3" else None,
                            )
                            cell = rem._build_cell_result(fit_stub, fold, p_full, 0.01)
                            run_rows.append(rem._run_csv_row(cell))

            bc._write_csv(outputs.remedies_csv, [*run_rows, *rem._unrun_csv_rows()])
            bc._write_predictions(outputs.predictions, pred_arrays)
            summary = rem._recompute_summary_from_outputs(outputs)
            canon_manifest: dict[str, object] = {
                "status": "complete",
                "canonical_publication": True,
                "current_run": None,
                "error": None,
                "completed_runs": 20,
                "expected_runs": 20,
                "audit_row_counts": {"run_rows": 20, "unrun_rows": 4, "total_rows": 24},
                "checkpoint_files": {
                    "remedies_csv": outputs.remedies_csv.name,
                    "e_predictions_npz": outputs.predictions.name,
                },
                "output_sha256": {
                    "remedies_csv": _sha256(outputs.remedies_csv),
                    "e_predictions_npz": _sha256(outputs.predictions),
                },
                "config": rem._expected_canonical_config(),
                "fold_fingerprints": fingerprints,
                "unrun_remedies": {rid: rem.REMEDY_REGISTRY[rid].unrun_reason for rid in rem.UNRUN_REMEDIES},
                "summary": summary,
                "real_data_read": False,
                "historical_d066_match_claimed": False,
                "confirmatory_claim": False,
                "adopted_into_v2": False,
            }
            bc._write_manifest(outputs.manifest, canon_manifest)

            # Unmocked canonical success path must pass.
            counts = rem.verify_published_e_bundle(
                outputs,
                paired_predictions_file=VER_DIR / "paired-predictions.npz",
                require_canonical=True,
            )
            self.assertEqual(counts, {"run_rows": 20, "unrun_rows": 4, "total_rows": 24})

            # Isolated single-field canonical mutants must each fail with their specific message.
            def _check_manifest_mutant(name: str, mutator: object, pattern: str) -> None:
                mut = json.loads(json.dumps(canon_manifest))
                mutator(mut)  # type: ignore[operator]
                p = out_dir / name
                bc._write_manifest(p, mut)
                with self.assertRaisesRegex(RuntimeError, pattern):
                    rem.verify_published_e_bundle(
                        rem.RemediesOutputs(outputs.remedies_csv, p, outputs.predictions),
                        paired_predictions_file=VER_DIR / "paired-predictions.npz",
                        require_canonical=True,
                    )

            _check_manifest_mutant(
                "mut-epochs.json",
                lambda m: m["config"].__setitem__("epochs", 5),
                "canonical e-manifest config",
            )
            _check_manifest_mutant(
                "mut-std.json",
                lambda m: m["config"].__setitem__("e1_decoder_out_init_std", 0.05),
                "canonical e-manifest config",
            )
            _check_manifest_mutant(
                "mut-completed.json",
                lambda m: m.__setitem__("completed_runs", 19),
                "completed_runs/expected_runs",
            )
            _check_manifest_mutant(
                "mut-audit-counts.json",
                lambda m: m["audit_row_counts"].__setitem__("run_rows", 19),
                "audit_row_counts",
            )
            _check_manifest_mutant(
                "mut-summary-float.json",
                lambda m: m["summary"]["evaluated_remedies"]["E1"].__setitem__(
                    "mean_strong_recoverable_diff_vs_full",
                    float(m["summary"]["evaluated_remedies"]["E1"]["mean_strong_recoverable_diff_vs_full"]) + 1e-6,
                ),
                "numeric mismatch",
            )

            # Unmocked _enforce_canonical_counts boundary checks.
            canon_cells = tuple(
                (rid, cond, seed)
                for cond in rem.E_CONDITIONS
                for seed in rem.E_SEEDS
                for rid in rem.ELIGIBLE_REMEDIES
            )
            valid_canon_contract = rem.EVerificationContract(
                expected_cells=canon_cells,
                expected_n_test=syn.N_TEST,
                canonical=True,
            )
            rem._enforce_canonical_counts(20, 4, valid_canon_contract)
            with self.assertRaisesRegex(RuntimeError, "run_rows=19/20"):
                rem._enforce_canonical_counts(19, 4, valid_canon_contract)
            with self.assertRaisesRegex(RuntimeError, "unrun_rows=3/4"):
                rem._enforce_canonical_counts(20, 3, valid_canon_contract)
            with self.assertRaisesRegex(RuntimeError, "n_test=499/500"):
                rem._enforce_canonical_counts(20, 4, dataclasses.replace(valid_canon_contract, expected_n_test=499))


class HostLauncherTests(unittest.TestCase):
    def test_launcher_uses_stdlib_only_and_dry_run_verifies_receipt_without_repo_writes(self) -> None:
        src = Path(e_launch.__file__).read_text()
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        non_stdlib = imported - sys.stdlib_module_names
        self.assertEqual(non_stdlib, set(), f"host launcher must use stdlib only, found: {sorted(non_stdlib)}")

        p_man = json.loads((VER_DIR / "paired-manifest.json").read_text())
        fake_base = str(p_man["base_commit"])
        fake_head = str(p_man["head_commit"])
        fake_img = str(p_man["image_id"])

        def fake_run_cmd(argv: list[str], *, cwd: Path) -> str:
            if argv[:3] == ["git", "rev-parse", "origin/main"]:
                return fake_base
            if argv[:3] == ["git", "rev-parse", "HEAD"]:
                return fake_head
            if argv[:2] == ["git", "status"]:
                return " M .gitignore"
            if argv[:3] == ["docker", "image", "inspect"]:
                return fake_img
            raise AssertionError(f"unexpected command: {argv}")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            plan_file = base / "plan.md"
            plan_file.write_text("# Plan fixture\n")
            receipt_file, _receipt_sha = _write_valid_receipt(base, plan_file)
            snap_dir = base / "snaps"
            buf = io.StringIO()
            with (
                mock.patch.object(e_launch, "_run_cmd", side_effect=fake_run_cmd),
                contextlib.redirect_stdout(buf),
            ):
                rc = e_launch.main([
                    "--dry-run",
                    "--plan-file", str(plan_file),
                    "--approved-receipt", str(receipt_file),
                    "--snapshot-dir", str(snap_dir),
                ])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["approved_receipt_verified"])
            self.assertEqual(parsed["image_id"], fake_img)
            self.assertEqual(parsed["pinned_paired_manifest_sha256"], PINNED_PAIRED_MANIFEST)
            self.assertEqual(parsed["pinned_paired_predictions_sha256"], PINNED_PAIRED_PREDICTIONS)
            self.assertEqual(parsed["pinned_bc_manifest_sha256"], PINNED_BC_MANIFEST)
            self.assertEqual(parsed["pinned_d_manifest_sha256"], PINNED_D_MANIFEST)
            self.assertIn("scripts/diagnostics/d066_remedies.py", parsed["docker_argv"])
            self.assertFalse(snap_dir.exists())

            # Launcher-to-runner CLI parity: every generated flag parses cleanly via d066_remedies ArgumentParser.
            docker_argv = list(parsed["docker_argv"])
            runner_idx = docker_argv.index("scripts/diagnostics/d066_remedies.py")
            runner_args = rem._build_arg_parser().parse_args(docker_argv[runner_idx + 1 :])
            self.assertEqual(tuple(runner_args.remedies), ("E1", "E3"))
            self.assertEqual(tuple(runner_args.conditions), ("noise", "strong"))
            self.assertEqual(tuple(runner_args.seeds), (0, 1, 2, 3, 4))
            self.assertEqual(runner_args.image_id, fake_img)
            self.assertEqual(runner_args.expected_paired_manifest_sha256, PINNED_PAIRED_MANIFEST)
            self.assertEqual(runner_args.expected_paired_predictions_sha256, PINNED_PAIRED_PREDICTIONS)
            self.assertEqual(runner_args.expected_bc_manifest_sha256, PINNED_BC_MANIFEST)
            self.assertEqual(runner_args.expected_d_manifest_sha256, PINNED_D_MANIFEST)

            # Non-canonical CLI overrides (including reordered remedies/conditions/seeds) refused.
            for bad_opts in (
                e_launch.EHostLaunchOptions(remedies=("E1",)),
                e_launch.EHostLaunchOptions(remedies=("E3", "E1")),
                e_launch.EHostLaunchOptions(conditions=("strong", "noise")),
                e_launch.EHostLaunchOptions(seeds=(4, 3, 2, 1, 0)),
            ):
                with (
                    mock.patch.object(e_launch, "_run_cmd", side_effect=fake_run_cmd),
                    self.assertRaisesRegex(ValueError, "non-canonical"),
                ):
                    e_launch.derive_host_launch_plan(plan_file, receipt_file, bad_opts)

            # Snapshot inside repo refused.
            plan_obj = e_launch.EHostLaunchPlan(**{**parsed, "snapshot_dir": str(PROJECT / "bad-snaps")})
            with self.assertRaisesRegex(ValueError, "inside the repository"):
                e_launch.snapshot_executed_sources(plan_obj)


if __name__ == "__main__":
    unittest.main()
