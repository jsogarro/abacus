"""Task 6a.1.1: the provider-backed staged runner and the decoder-zero contract.

Two things are checked here and nowhere else.

**The runner.**  ``ProviderStagedRunner`` is the injected ``StagedRunner`` the
engine was written against: it decodes a staged candidate id into the approved
head, neural profile, lambda and df floor, fits one fold, and returns the
origin-aligned CPI arrays the selector pools.  A screening id and a multi-fold
call are refused rather than fitted, and a floor the provider's bundle does not
hold is refused by the provider.  A candidate that diverges numerically returns
an incomplete record rather than aborting the search (DU-007).

**The decoder-zero contract.**  The A.7.1 head screen holds the decoder
identically at zero, so its forecast must be exactly ``target_mean +
linear_terms``.  That identity is asserted twice, from both ends: the model's
``decoder_zero=True`` branch against :func:`linear_prediction`, and the screen
against a fit's own ``test_step_zero_predictions``.  If either drifts, one of
these fails.

The data is the synthetic provider's and says so in its name: nothing here reads
a canonical history or claims a forecast result.
"""

from __future__ import annotations

from dataclasses import replace
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.ar_skip import build_ar_design
from abacus_core.model.decomposition import (
    build_joint_design,
    build_joint_test_rows,
    fit_fold_heads,
)
from abacus_core.model.decoder import MLPDecoder, STGNN
from abacus_core.model.fold_fit import (
    FoldFitError,
    FoldInputs,
    HeadSpec,
    NeuralSpec,
    fit_one_fold,
    linear_prediction,
    lookback_windows,
    screen_head,
)
from abacus_core.model.rgat import RGATStack
from abacus_core.model.tcn import KERNEL_SIZE, CausalTCN, dilations_for_horizon, receptive_field
from abacus_core.tuning import runner as runner_module
from abacus_core.tuning.bundle import load_bundle, write_bundle
from abacus_core.tuning.protocol import Cell, scoring_membership
from abacus_core.tuning.providers import ReadinessError, RealDataProvider, SyntheticProvider
from abacus_core.tuning.runner import ProviderStagedRunner

from test_tuning_bundle import COMMIT, PROJECT_ROOT, records_for

HEAD = HeadSpec(3, 12)
NEURAL = NeuralSpec(0.003, 16, 0.1, 20)


def provider() -> SyntheticProvider:
    return SyntheticProvider(horizons=(1,))


def cell(supervision: str = "cpi_only") -> Cell:
    return Cell(horizon=1, supervision=supervision)          # type: ignore[arg-type]


class RunnerRecordTests(unittest.TestCase):
    def test_a_pipeline_candidate_returns_origin_aligned_cpi_arrays(self) -> None:
        runner = ProviderStagedRunner(provider())
        record = runner.run(cell(), "I-N9", 0, (0,))
        inputs = provider().fold_inputs(1, 0)
        self.assertEqual(record.folds, (0,))
        self.assertEqual(record.seed, 0)
        self.assertEqual(record.predictions.shape, (len(inputs.fold.test_positions),))
        self.assertEqual(record.predictions.shape, record.labels.shape)
        self.assertEqual(record.predictions.shape, record.mask.shape)
        self.assertTrue(bool(np.isfinite(record.predictions).all()))
        self.assertTrue(record.complete)

    def test_the_record_scores_the_realised_labels_not_the_masked_training_column(self) -> None:
        runner = ProviderStagedRunner(provider())
        record = runner.run(cell(), "I-N9", 0, (0,))
        inputs = provider().fold_inputs(1, 0)
        expected = np.array(
            [inputs.scoring_labels[position] for position in inputs.fold.test_positions],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(record.labels, expected)

    def test_a_screening_id_is_refused_as_a_pipeline_candidate(self) -> None:
        runner = ProviderStagedRunner(provider())
        with self.assertRaisesRegex(ContractViolation, "screening measurement"):
            runner.run(cell(), "H-A4", 0, (0,))

    def test_a_multi_fold_call_is_refused(self) -> None:
        runner = ProviderStagedRunner(provider())
        with self.assertRaisesRegex(ContractViolation, "one fold per call"):
            runner.run(cell(), "I-N9", 0, (0, 1))

    def test_a_floor_the_bundle_does_not_hold_is_refused(self) -> None:
        synthetic = provider()
        partial = replace(
            synthetic.canonical_inputs,
            graphs={k: v for k, v in synthetic.canonical_inputs.graphs.items() if k[2] != 15},
        )
        runner = ProviderStagedRunner(RealDataProvider(partial))
        with self.assertRaisesRegex(ReadinessError, "floor 15"):
            runner.run(cell(), "C-A4-N9-G15", 0, (0,))

    def test_a_floor_15_candidate_runs_when_the_bundle_holds_it(self) -> None:
        runner = ProviderStagedRunner(provider())
        record = runner.run(cell(), "C-A4-N9-G15", 0, (0,))
        self.assertTrue(record.complete)
        self.assertEqual(record.predictions.shape, record.labels.shape)

    def test_the_fold_geometry_is_the_provider_s(self) -> None:
        runner = ProviderStagedRunner(provider())
        self.assertEqual([fold.fold_id for fold in runner.fold_windows(1)], [0])


class DivergingCandidateTests(unittest.TestCase):
    """DU-007: a candidate-specific numerical failure removes that candidate only.

    ``fit_fixed_epochs`` raises ``FloatingPointError`` when a training loss or
    gradient stops being finite.  Before this, that propagated out of ``run`` and
    out of the staged search, so one diverging candidate aborted the whole run
    (jsogarro's review note on #213 at ``tuning/runner.py:119``).  The engine's own
    handling of an incomplete record — ``loss=inf``, never selected — is already
    covered by ``test_tuning_search``; what is new here is that the runner produces
    one instead of raising, and that nothing else was swallowed.
    """

    def test_a_diverging_candidate_returns_an_incomplete_record(self) -> None:
        runner = ProviderStagedRunner(provider())
        with mock.patch(
            "abacus_core.tuning.runner.fit_one_fold",
            side_effect=FloatingPointError("non-finite training loss"),
        ):
            record = runner.run(cell(), "I-N9", 0, (0,))
        self.assertFalse(record.complete)
        self.assertEqual(record.predictions.shape, (0,))
        self.assertEqual(record.labels.shape, (0,))
        self.assertEqual(record.mask.shape, (0,))
        self.assertEqual(record.folds, (0,))
        self.assertEqual(record.config_id, "I-N9")

    def test_a_provider_failure_still_propagates(self) -> None:
        """The catch is ``FloatingPointError`` only; a broken bundle must still stop the run."""
        synthetic = provider()
        partial = replace(
            synthetic.canonical_inputs,
            graphs={k: v for k, v in synthetic.canonical_inputs.graphs.items() if k[2] != 15},
        )
        runner = ProviderStagedRunner(RealDataProvider(partial))
        with self.assertRaises(ReadinessError):
            runner.run(cell(), "C-A4-N9-G15", 0, (0,))


    def test_a_non_floating_point_failure_still_propagates(self) -> None:
        """DU-007 removes a *numerical* failure only; everything else must stop the run.

        Without this the handler could be widened to ``except Exception`` and a CUDA
        out-of-memory error would become an incomplete candidate with every test green.
        """
        runner = ProviderStagedRunner(provider())
        with mock.patch(
            "abacus_core.tuning.runner.fit_one_fold",
            side_effect=RuntimeError("CUDA out of memory"),
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                runner.run(cell(), "I-N9", 0, (0,))

    def test_a_contract_failure_still_propagates(self) -> None:
        runner = ProviderStagedRunner(provider())
        with mock.patch(
            "abacus_core.tuning.runner.fit_one_fold",
            side_effect=ContractViolation("inputs do not match the spec"),
        ):
            with self.assertRaises(ContractViolation):
                runner.run(cell(), "I-N9", 0, (0,))


class DecoderZeroContractTests(unittest.TestCase):
    """A-13 / A.7.1: a zeroed decoder must return the joint OLS start, exactly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.inputs = provider().fold_inputs(1, 0)
        design = cls.design(cls.inputs)
        rows = list(design.positions)
        mask = cls.inputs.fit_mask.clone()
        from abacus_core.model.loss import label_mask

        mask[rows] = label_mask(
            cls.inputs.fit_mask[rows], cls.inputs.node_present[rows], cls.inputs.target_nodes
        )
        cls.ar_head, cls.decomp_head, _report, cls.scale = fit_fold_heads(
            design, cls.inputs.targets, mask
        )
        cls.test_rows = build_joint_test_rows(
            design,
            cls.inputs.cpi_histories,
            cls.inputs.component_histories,
            fold=cls.inputs.fold,
            labels=cls.inputs.scoring_labels,
            lag_months=cls.inputs.lag_months,
        )

    @staticmethod
    def design(inputs):
        ar_design = build_ar_design(
            inputs.cpi_histories,
            fold=inputs.fold,
            horizon=inputs.horizon,
            labels=inputs.labels,
            label_known_at=inputs.label_known_at,
            lag_months=inputs.lag_months,
            n_short_lags=HEAD.short_lag_count,
            sd_window=HEAD.volatility_window,
        )
        return build_joint_design(
            ar_design, inputs.component_histories, lag_months=inputs.lag_months
        )

    def _model_and_inputs(self):
        lookback = receptive_field(KERNEL_SIZE, dilations_for_horizon(self.inputs.horizon))
        x = lookback_windows(self.inputs.panels, list(self.test_rows.positions), lookback)
        model = STGNN(
            CausalTCN(int(x.shape[3]), horizon=self.inputs.horizon, hidden=NEURAL.width),
            RGATStack(NEURAL.width, dropout=NEURAL.shared_dropout),
            MLPDecoder(NEURAL.width, dropout=NEURAL.shared_dropout),
            self.inputs.target_nodes,
            self.scale,
        )
        model.eval()
        return model, x

    def test_the_model_s_zero_decoder_returns_the_linear_prediction(self) -> None:
        model, x = self._model_and_inputs()
        # The decoder's output layer starts at zero, so a fresh model would pass
        # with the flag disabled.  Make it non-zero first, so the flag is what
        # produces the identity rather than the initialisation.
        with torch.no_grad():
            model.decoder.out.weight.fill_(0.5)
            model.decoder.out.bias.fill_(0.25)
        ar_features = torch.from_numpy(self.test_rows.ar_matrix).to(torch.float32)
        spread_features = torch.from_numpy(self.test_rows.spread_matrix).to(torch.float32)
        expected = linear_prediction(
            self.scale, self.ar_head, self.decomp_head, ar_features, spread_features
        )
        with torch.no_grad():
            terms = self.ar_head(ar_features) + self.decomp_head(spread_features)
            out = model(
                x,
                self.inputs.graph.edge_index,
                self.inputs.graph.edge_type,
                terms,
                decoder_zero=True,
            )
            live = model(
                x,
                self.inputs.graph.edge_index,
                self.inputs.graph.edge_type,
                terms,
            )
        # Bitwise: the flag must bypass the decoder entirely, not merely shrink it.
        np.testing.assert_array_equal(
            out.pred[:, 0].detach().to(torch.float64).numpy(), expected
        )
        self.assertTrue(bool(torch.equal(out.g, torch.zeros_like(out.g))))
        # And the live path must differ, or the assertion above proves nothing.
        self.assertFalse(
            np.array_equal(live.pred[:, 0].detach().to(torch.float64).numpy(), expected)
        )

    def test_the_screen_matches_a_fit_s_step_zero_predictions(self) -> None:
        screen = screen_head(self.inputs, HEAD)
        result = fit_one_fold(self.inputs, head=HEAD, neural=NEURAL, lam=0.2, seed=0)
        self.assertEqual(screen.positions, result.test_positions)
        np.testing.assert_array_equal(
            screen.predictions, result.test_step_zero_predictions[:, 0]
        )
        np.testing.assert_array_equal(screen.labels, result.test_labels)
        np.testing.assert_array_equal(screen.mask, np.isfinite(result.test_labels))

    def test_a_head_screen_record_covers_every_fold_at_the_horizon(self) -> None:
        runner = ProviderStagedRunner(provider())
        screen = runner.run_head_screen(1, "A4")
        self.assertEqual(screen.fold_ids, (0,))
        self.assertEqual(screen.horizon, 1)
        self.assertEqual(screen.head_id, "A4")
        self.assertEqual(len(screen.predictions), 1)
        self.assertTrue(screen.complete)

    def test_an_unapproved_head_id_is_refused(self) -> None:
        runner = ProviderStagedRunner(provider())
        with self.assertRaisesRegex(ContractViolation, "not an approved head profile"):
            runner.run_head_screen(1, "A99")


class _FloorIgnoringProvider(SyntheticProvider):
    """A provider that serves its floor-30 graph whatever floor it is asked for.

    No shipped provider does this, which is exactly why the runner re-checks the
    served graph's own floor: a third-party ``DataProvider`` that ignored the
    argument would otherwise fit one floor while recording another.
    """

    def fold_inputs(self, horizon: int, fold_id: int, df_floor: int = 30) -> FoldInputs:
        return super().fold_inputs(horizon, fold_id, 30)


class FloorPassThroughTests(unittest.TestCase):
    """The floor is a tuned axis, so the runner checks what it was actually served."""

    def test_a_provider_that_ignores_the_floor_is_refused(self) -> None:
        runner = ProviderStagedRunner(_FloorIgnoringProvider(horizons=(1,)))
        with self.assertRaisesRegex(
            ContractViolation, "served a graph recorded at floor 30"
        ):
            runner.run(cell(), "C-A4-N9-G15", 0, (0,))

    def test_a_provider_that_honours_the_floor_is_accepted(self) -> None:
        runner = ProviderStagedRunner(provider())
        record = runner.run(cell(), "C-A4-N9-G15", 0, (0,))
        self.assertTrue(record.complete)


class ForecastAllLambdaTests(unittest.TestCase):
    """A.11 / D-062: lambda > 0 must change the fit, not only the label on it.

    Every other runner test uses the ``cpi_only`` cell, so nothing exercised the
    auxiliary loss.  A bundle that carries auxiliary targets and a lambda above
    zero has to move the trained weights and the reported losses.
    """

    def test_lambda_changes_the_fit_when_auxiliary_targets_exist(self) -> None:
        inputs = provider().fold_inputs(1, 0)
        self.assertGreater(len(inputs.target_nodes), 1)      # auxiliaries present
        cpi_only = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        forecast_all = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.2, seed=0)
        self.assertNotEqual(cpi_only.losses, forecast_all.losses)
        self.assertFalse(
            np.array_equal(cpi_only.test_predictions, forecast_all.test_predictions)
        )

    def test_the_runner_fits_a_forecast_all_cell_at_its_lambda(self) -> None:
        """The cell's supervision is what carries lambda into the fit (D-062, A.11)."""
        runner = ProviderStagedRunner(provider())
        cpi_only = runner.run(cell("cpi_only"), "C-A4-N9-G30", 0, (0,))
        forecast_all = runner.run(cell("forecast_all"), "C-A4-N9-G30", 0, (0,))

        self.assertTrue(cpi_only.complete)
        self.assertTrue(forecast_all.complete)
        self.assertEqual(cpi_only.config_id, forecast_all.config_id)
        # Same head, neural row, floor and seed: only the auxiliary loss differs, so
        # identical predictions would mean the runner dropped the cell's lambda.
        self.assertFalse(np.array_equal(cpi_only.predictions, forecast_all.predictions))

    def test_lambda_is_an_approved_value(self) -> None:
        inputs = provider().fold_inputs(1, 0)
        with self.assertRaisesRegex(FoldFitError, "not one of"):
            fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.7, seed=0)


    def test_the_graph_record_survives_the_worker_handoff(self) -> None:
        """The device the runner is built with is the device the fit is asked for."""
        runner = ProviderStagedRunner(provider(), device="cuda")
        with mock.patch.object(
            runner_module, "fit_one_fold", return_value=SimpleNamespace(
                test_labels=np.array([1.0]), test_predictions=np.array([[1.0]])
            )
        ) as fit:
            runner.run(cell(), "C-A4-N9-G30", 0, (0,))
        self.assertEqual(fit.call_args.kwargs["device"], "cuda")


class TrimmedFoldTests(unittest.TestCase):
    """A fold PR-3.14 trims is fitted and then not scored, never refused.

    D-092 registers the run as 960 fitted and 912 scored: the engine fits every fold
    its rounds name and ``_evaluate`` skips a fold the scoring membership does not.
    The provider used to refuse the inputs of a fold whose held-out origins all fall
    past ``label_bound``, which aborted the run on a fold the engine was about to
    discard — the head screen stopped at the first such fold.

    This drives a bundle written and loaded through the real loader into the real
    provider and runner, so the refusal cannot come back unnoticed: the fold's
    scoring column is all NaN, its record is complete with an all-False mask, and the
    trim is what keeps it out of the scored set.
    """

    def setUp(self) -> None:
        synthetic = SyntheticProvider(
            periods=200,
            train_months=36,
            horizons=(3,),
            folds_per_horizon=4,
            fold_step_months=30,
        )
        inputs = synthetic.canonical_inputs
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        write_bundle(
            inputs,
            records_for(inputs),
            Path(temporary.name) / "bundle",
            code_commit=COMMIT,
            project_root=PROJECT_ROOT,
        )
        self.provider = RealDataProvider(load_bundle(Path(temporary.name) / "bundle").inputs)
        self.runner = ProviderStagedRunner(self.provider)
        self.trimmed = 3

    def test_the_trimmed_fold_has_no_realised_held_out_label(self) -> None:
        inputs = self.provider.fold_inputs(3, self.trimmed)
        held_out = [inputs.scoring_labels[position] for position in inputs.fold.test_positions]
        self.assertTrue(held_out)
        self.assertTrue(bool(np.isnan(np.array(held_out, dtype=np.float64)).all()))

    def test_the_trimmed_fold_is_served_rather_than_refused(self) -> None:
        inputs = self.provider.fold_inputs(3, self.trimmed)
        self.assertEqual(inputs.fold.fold_id, self.trimmed)
        # The training column is masked as of the fold's own cutoff and is untouched.
        self.assertTrue(bool(np.isfinite(np.array(inputs.labels, dtype=np.float64)).any()))

    def test_the_head_screen_covers_every_fitted_fold(self) -> None:
        screen = self.runner.run_head_screen(3, "A4")
        self.assertEqual(screen.fold_ids, self.provider.fold_ids(3))
        self.assertTrue(screen.complete)
        covered = {
            fold_id: bool(np.any(mask))
            for fold_id, mask in zip(screen.fold_ids, screen.masks, strict=True)
        }
        self.assertEqual(
            sorted(fold_id for fold_id, any_true in covered.items() if not any_true),
            [self.trimmed],
        )

    def test_the_trimmed_fold_is_fitted_and_its_record_is_complete(self) -> None:
        record = self.runner.run(
            Cell(horizon=3, supervision="cpi_only"), "C-A4-N9-G30", 0, (self.trimmed,)
        )
        self.assertEqual(record.folds, (self.trimmed,))
        self.assertTrue(record.complete)
        self.assertEqual(len(record.mask), len(self.provider.fold(3, self.trimmed).test_positions))
        self.assertFalse(bool(np.any(record.mask)))
        self.assertFalse(bool(np.isfinite(record.labels).any()))

    def test_the_trim_is_what_excludes_the_fold_from_scoring(self) -> None:
        fitted = self.provider.fold_ids(3)
        trim = scoring_membership(self.runner.fold_windows(3), 3)
        self.assertEqual(fitted, (0, 1, 2, 3))
        self.assertNotIn(self.trimmed, trim.fold_ids)
        self.assertEqual(trim.fold_ids, tuple(f for f in fitted if f != self.trimmed))


if __name__ == "__main__":
    unittest.main()
