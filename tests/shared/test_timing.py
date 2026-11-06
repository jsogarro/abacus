"""Offline acceptance tests for the shared monthly timing contracts."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd

from abacus_core import timing


def month_ends(start: str = "2020-01-31", periods: int = 24) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=periods, freq="ME")


def policy(
    mode: timing.TimingMode = "expanding",
    rolling_window_years: int | None = None,
    validation_months: int = 2,
    test_months: int = 2,
    embargo_months: int = 2,
    purge_months: int = 0,
    lookback: int = 1,
    stage_id: str = "E1",
    rolling_status: timing.RollingStatus = "pending",
) -> timing.TimingPolicy:
    return timing.TimingPolicy(
        mode=mode,
        rolling_window_years=rolling_window_years,
        validation_months=validation_months,
        test_months=test_months,
        embargo_months=embargo_months,
        purge_months=purge_months,
        lookback=lookback,
        stage_id=stage_id,
        rolling_status=rolling_status,
    )


def valid_fold() -> timing.FoldWindow:
    local_policy = policy(validation_months=2, test_months=2, embargo_months=1)
    return timing.FoldWindow(
        train_positions=(0, 1),
        validation_positions=(4, 5),
        test_positions=(6, 7),
        purge_positions=(2,),
        embargo_positions=(3,),
        month_ends=tuple(month_ends(periods=8)),
        policy_identity=local_policy.identity,
        fold_id=3,
    )


class TimingPolicyTests(unittest.TestCase):
    def test_identity_and_serialization_are_deterministic_and_detached(self) -> None:
        first = policy()
        second = policy()

        self.assertEqual(first.identity, second.identity)
        self.assertEqual(first.identity, first.identity_hash)
        self.assertEqual(first.policy_identity, first.identity)
        self.assertEqual(first.policy_id, first.identity)
        self.assertEqual(len(first.identity), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in first.identity))

        record = first.to_dict()
        self.assertEqual(record, first.metadata)
        self.assertEqual(record, json.loads(first.to_json()))
        self.assertEqual(first.to_json(), first.to_json())
        self.assertEqual(first.stage, "E1")
        self.assertEqual(first.wave_id, "E1")
        self.assertEqual(first.rolling_years, None)

        record["mode"] = "rolling"
        record["validation_months"] = 99
        metadata = first.metadata
        metadata["stage_id"] = "mutated"
        self.assertEqual(first.mode, "expanding")
        self.assertEqual(first.validation_months, 2)
        self.assertEqual(first.stage_id, "E1")
        self.assertEqual(first.to_dict()["mode"], "expanding")

        self.assertNotEqual(first.identity, policy(embargo_months=3).identity)

    def test_rolling_five_and_ten_year_policies_are_pending_and_unavailable(self) -> None:
        for years in (5, 10):
            with self.subTest(years=years):
                declared = policy(
                    mode="rolling",
                    rolling_window_years=years,
                    rolling_status="pending",
                )
                self.assertEqual(declared.rolling_window_years, years)
                self.assertEqual(declared.rolling_years, years)
                self.assertEqual(declared.rolling_status, "pending")
                self.assertEqual(declared.to_dict()["rolling_status"], "pending")
                with self.assertRaises(timing.RollingUnavailableError):
                    timing.build_monthly_folds(
                        month_ends(periods=36),
                        declared,
                        n_folds=2,
                        min_train_months=12,
                    )

    def test_verified_rolling_folds_have_fixed_width_membership(self) -> None:
        index = month_ends(start="2000-01-31", periods=180)
        for years in (5, 10):
            with self.subTest(years=years):
                declared = policy(
                    mode="rolling", rolling_window_years=years, validation_months=2,
                    test_months=2, embargo_months=2, purge_months=1, rolling_status="verified",
                )
                folds = timing.build_monthly_folds(index, declared, n_folds=2, min_train_months=1)
                span = years * 12
                self.assertEqual(len(folds), 2)
                for fold in folds:
                    self.assertEqual(
                        len(fold.train_positions) + len(fold.purge_positions) + len(fold.embargo_positions), span
                    )
                    self.assertEqual(len(fold.train_positions), span - 3)
                    self.assertEqual(
                        fold.train_positions,
                        tuple(range(fold.train_positions[-1] - (span - 3) + 1, fold.train_positions[-1] + 1)),
                    )
                    self.assertEqual(len(fold.purge_positions), 1)
                    self.assertEqual(len(fold.embargo_positions), 2)
                    self.assertTrue(set(fold.train_positions).isdisjoint(fold.validation_positions))
                    self.assertTrue(set(fold.validation_positions).isdisjoint(fold.test_positions))
                self.assertEqual(folds[1].test_positions[0], folds[0].test_positions[-1] + 1)

    def test_rolling_folds_reproduce_blueprint_v5_label_counts(self) -> None:
        """A-3 / PR-3.6: 120-month span, purge h and embargo max(3, h-1) inside it, no
        validation. PR-3.3: the span steps by test_months = 3, giving 104 folds."""
        index = month_ends(start="1990-01-31", periods=432)   # 1990-01 .. 2025-12
        for horizon, expected_labels in ((1, 116), (3, 114), (6, 109), (12, 97)):
            with self.subTest(horizon=horizon):
                declared = timing.TimingPolicy(
                    mode="rolling", rolling_window_years=10, validation_months=0,
                    test_months=3, embargo_months=max(3, horizon - 1),
                    purge_months=horizon, rolling_status="verified",
                )
                folds = timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=1)
                self.assertEqual(len(folds), 104)
                first = folds[0]
                self.assertEqual(len(first.train_positions), expected_labels)
                self.assertEqual(len(first.purge_positions), horizon)
                self.assertEqual(len(first.embargo_positions), max(3, horizon - 1))
                self.assertEqual(
                    len(first.train_positions) + len(first.purge_positions) + len(first.embargo_positions), 120
                )
                self.assertEqual(first.validation_positions, ())
                self.assertEqual(first.test_origins[0], pd.Timestamp("2000-01-31"))
                self.assertEqual(len(first.test_positions), 3)
                self.assertEqual(folds[-1].test_origins[-1], pd.Timestamp("2025-12-31"))
                for earlier, later in zip(folds, folds[1:]):
                    self.assertEqual(later.train_positions[0] - earlier.train_positions[0], 3)
                    self.assertEqual(later.test_positions[0], earlier.test_positions[-1] + 1)

    def test_purge_months_is_declared_nonnegative_and_part_of_identity(self) -> None:
        base = policy()
        purged = policy(purge_months=6)
        self.assertEqual(base.purge_months, 0)
        self.assertEqual(purged.purge_months, 6)
        self.assertNotEqual(base.identity, purged.identity)
        self.assertEqual(purged.to_dict()["purge_months"], 6)
        self.assertEqual(purged.to_dict()["schema"], "abacus-timing-v2")
        with self.assertRaisesRegex(timing.TimingError, "purge_months must be nonnegative"):
            policy(purge_months=-1)
        with self.assertRaisesRegex(timing.TimingError, "purge_months"):
            policy(purge_months=True)

    def test_validation_months_zero_is_accepted_and_negative_is_rejected(self) -> None:
        declared = policy(validation_months=0)
        self.assertEqual(declared.validation_months, 0)
        with self.assertRaisesRegex(timing.TimingError, "validation_months must be nonnegative"):
            policy(validation_months=-1)
        with self.assertRaisesRegex(timing.TimingError, "test_months must be positive"):
            policy(test_months=0)

    def test_rolling_gap_must_leave_training_months(self) -> None:
        with self.assertRaisesRegex(timing.TimingError, "leave at least one training month"):
            policy(mode="rolling", rolling_window_years=5, purge_months=50, embargo_months=10)


class FoldWindowTests(unittest.TestCase):
    def test_expanding_monthly_folds_have_explicit_nonzero_embargo_and_boundaries(self) -> None:
        index = month_ends(periods=18)
        before = index.copy()
        declared = policy(validation_months=2, test_months=2, embargo_months=2, lookback=0)

        folds = timing.build_monthly_folds(
            index,
            declared,
            n_folds=2,
            min_train_months=4,
        )

        self.assertTrue(index.equals(before))
        self.assertEqual(len(folds), 2)
        self.assertEqual(
            [
                (
                    fold.train_positions,
                    fold.validation_positions,
                    fold.test_positions,
                    fold.purge_positions,
                    fold.embargo_positions,
                )
                for fold in folds
            ],
            [
                ((0, 1, 2, 3), (6, 7), (8, 9), (), (4, 5)),
                ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), (14, 15), (16, 17), (), (12, 13)),
            ],
        )
        self.assertEqual(folds[0].boundary_metadata, {
            "train_start": "2020-01-31T00:00:00",
            "train_end": "2020-04-30T00:00:00",
            "validation_start": "2020-07-31T00:00:00",
            "validation_end": "2020-08-31T00:00:00",
            "test_start": "2020-09-30T00:00:00",
            "test_end": "2020-10-31T00:00:00",
            "training_cutoff": "2020-07-31T00:00:00",
            "validation_cutoff": "2020-09-30T00:00:00",
            "test_cutoff": "2020-10-31T00:00:00",
            "purge_start": None,
            "purge_end": None,
            "embargo_start": "2020-05-31T00:00:00",
            "embargo_end": "2020-06-30T00:00:00",
        })
        self.assertEqual(folds[1].boundary_metadata, {
            "train_start": "2020-01-31T00:00:00",
            "train_end": "2020-12-31T00:00:00",
            "validation_start": "2021-03-31T00:00:00",
            "validation_end": "2021-04-30T00:00:00",
            "test_start": "2021-05-31T00:00:00",
            "test_end": "2021-06-30T00:00:00",
            "training_cutoff": "2021-03-31T00:00:00",
            "validation_cutoff": "2021-05-31T00:00:00",
            "test_cutoff": "2021-06-30T00:00:00",
            "purge_start": None,
            "purge_end": None,
            "embargo_start": "2021-01-31T00:00:00",
            "embargo_end": "2021-02-28T00:00:00",
        })

        for fold in folds:
            groups = (
                fold.train_positions,
                fold.validation_positions,
                fold.test_positions,
                fold.purge_positions,
                fold.embargo_positions,
            )
            for left, right in ((groups[i], groups[j]) for i in range(len(groups)) for j in range(i + 1, len(groups))):
                self.assertTrue(set(left).isdisjoint(right))
            self.assertEqual(
                tuple(range(fold.train_positions[-1] + 1, fold.validation_positions[0])),
                fold.embargo_positions,
            )
            self.assertEqual(fold.policy_identity, declared.identity)

        self.assertEqual(folds[0].test_origins, (index[8], index[9]))
        self.assertEqual(folds[1].test_origins, (index[16], index[17]))

    def test_n_folds_none_builds_every_fold_that_fits(self) -> None:
        index = month_ends(periods=18)
        declared = policy(validation_months=2, test_months=2, embargo_months=2, lookback=0)
        explicit = timing.build_monthly_folds(index, declared, n_folds=2, min_train_months=4)
        every = timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=4)
        self.assertEqual(len(explicit), 2)
        self.assertGreaterEqual(len(every), 2)
        self.assertEqual(every[0].train_positions, explicit[0].train_positions)
        with self.assertRaisesRegex(timing.TimingError, "n_folds must be positive"):
            timing.build_monthly_folds(index, declared, n_folds=0, min_train_months=4)

    def test_expanding_folds_with_purge_insert_the_block_before_the_embargo(self) -> None:
        index = month_ends(periods=18)
        declared = policy(validation_months=2, test_months=2, embargo_months=2, purge_months=1, lookback=0)
        folds = timing.build_monthly_folds(index, declared, n_folds=1, min_train_months=4)
        self.assertEqual(folds[0].train_positions, (0, 1, 2, 3))
        self.assertEqual(folds[0].purge_positions, (4,))
        self.assertEqual(folds[0].embargo_positions, (5, 6))
        self.assertEqual(folds[0].validation_positions, (7, 8))
        self.assertEqual(folds[0].test_positions, (9, 10))

    def test_fold_serialization_is_detached_and_identity_is_stable(self) -> None:
        fold = valid_fold()
        first = fold.to_dict()
        second = fold.to_dict()

        self.assertEqual(fold.identity, fold.identity_hash)
        self.assertEqual(first, second)
        self.assertEqual(first, fold.metadata)
        self.assertEqual(first, json.loads(fold.to_json()))

        train_positions = first["train_positions"]
        month_end_values = first["month_ends"]
        boundaries = first["boundaries"]
        self.assertIsInstance(train_positions, list)
        self.assertIsInstance(month_end_values, list)
        self.assertIsInstance(boundaries, dict)
        train_positions.append(99)
        month_end_values[0] = "mutated"
        boundaries["train_start"] = "mutated"
        self.assertEqual(fold.train_positions, (0, 1))
        self.assertEqual(fold.month_ends[0], pd.Timestamp("2020-01-31"))
        self.assertEqual(fold.boundary_metadata["train_start"], "2020-01-31T00:00:00")

        with self.assertRaises(FrozenInstanceError):
            setattr(fold, "fold_id", 7)

    def test_zero_gap_removed_gap_and_overlap_are_rejected(self) -> None:
        local_policy = policy()
        dates = tuple(month_ends(periods=8))

        with self.assertRaisesRegex(timing.TimingError, "nonzero train-validation gap"):
            timing.FoldWindow(
                train_positions=(0, 1),
                validation_positions=(2, 3),
                test_positions=(4, 5),
                month_ends=dates,
                policy_identity=local_policy.identity,
            )

        with self.assertRaisesRegex(timing.TimingError, "exact gap"):
            timing.FoldWindow(
                train_positions=(0, 1),
                validation_positions=(3, 4),
                test_positions=(5, 6),
                month_ends=dates,
                policy_identity=local_policy.identity,
            )

        with self.assertRaisesRegex(timing.TimingError, "positions overlap"):
            timing.FoldWindow(
                train_positions=(0, 1),
                validation_positions=(3, 4),
                test_positions=(4, 5),
                embargo_positions=(2,),
                month_ends=dates,
                policy_identity=local_policy.identity,
            )

    def test_fold_without_validation_block_is_valid_and_adjacent_to_test(self) -> None:
        index = month_ends(periods=12)
        declared = policy(validation_months=0, embargo_months=2, purge_months=1)
        fold = timing.FoldWindow(
            train_positions=(0, 1, 2, 3),
            validation_positions=(),
            test_positions=(7, 8),
            purge_positions=(4,),
            embargo_positions=(5, 6),
            month_ends=tuple(index),
            policy_identity=declared.identity,
            fold_id=0,
        )
        self.assertEqual(fold.validation_positions, ())
        self.assertIsNone(fold.validation_start)
        self.assertIsNone(fold.validation_end)
        self.assertEqual(fold.training_cutoff, index[7])
        self.assertEqual(fold.validation_cutoff, index[7])
        self.assertEqual(fold.test_origins, (index[7], index[8]))
        self.assertEqual(fold.boundary_metadata["validation_start"], None)
        self.assertEqual(fold.boundary_metadata["purge_start"], index[4].isoformat())
        with self.assertRaisesRegex(timing.TimingError, "cover the exact gap"):
            timing.FoldWindow(
                train_positions=(0, 1, 2, 3), validation_positions=(), test_positions=(7, 8),
                purge_positions=(), embargo_positions=(5, 6),
                month_ends=tuple(index), policy_identity=declared.identity, fold_id=0,
            )

    def test_fold_date_inputs_are_validated(self) -> None:
        declared = policy()
        invalid_indexes = (
            pd.DatetimeIndex([]),
            pd.DatetimeIndex(["2020-01-30", "2020-02-29"]),
            pd.DatetimeIndex(["2020-01-31", "2020-01-31"]),
            pd.date_range("2020-01-31", periods=2, freq="ME", tz="UTC"),
        )
        for invalid in invalid_indexes:
            with self.subTest(invalid=invalid):
                with self.assertRaises(timing.TimingError):
                    timing.build_monthly_folds(invalid, declared, n_folds=1, min_train_months=1)


class LabelEligibilityTests(unittest.TestCase):
    def test_late_known_labels_are_excluded_and_cutoff_equality_is_inclusive(self) -> None:
        starts = ("2020-01-16", "2020-02-01", "2020-03-01")
        ends = ("2020-01-31", "2020-02-29", "2020-03-31")
        known = ("2020-02-10", "2020-03-31", "2020-04-01")

        eligible = timing.eligible_label_positions(
            (0, 1, 2),
            starts,
            ends,
            known,
            origin="2020-01-15",
            release_cutoff="2020-03-31",
        )
        self.assertEqual(eligible, (0, 1))

        equality_only = timing.eligible_label_positions(
            (1,),
            starts,
            ends,
            known,
            origin="2020-01-15",
            release_cutoff="2020-03-31",
        )
        self.assertEqual(equality_only, (1,))

        self.assertEqual(
            timing.eligible_label_positions(
                (2,),
                starts,
                ends,
                known,
                origin="2020-01-15",
                release_cutoff="2020-03-31",
            ),
            (),
        )

    def test_label_one_day_before_irregular_origin_is_rejected(self) -> None:
        with self.assertRaisesRegex(timing.TimingError, "strictly after origin"):
            timing.eligible_label_positions(
                (0,),
                ("2020-01-14",),
                ("2020-01-31",),
                ("2020-02-10",),
                origin="2020-01-15",
                release_cutoff="2020-02-10",
            )

    def test_empty_candidate_and_all_late_candidates_return_empty_tuples(self) -> None:
        self.assertEqual(
            timing.eligible_label_positions(
                (), (), (), (), origin="2020-01-15", release_cutoff="2020-02-10"
            ),
            (),
        )
        self.assertEqual(
            timing.eligible_label_positions(
                (0,),
                ("2020-01-16",),
                ("2020-01-31",),
                ("2020-02-11",),
                origin="2020-01-15",
                release_cutoff="2020-02-10",
            ),
            (),
        )

    def test_overlapping_and_touching_label_intervals_are_rejected(self) -> None:
        cases = (
            (("2020-01-01", "2020-01-15"), ("2020-01-31", "2020-02-29")),
            (("2020-01-01", "2020-01-31"), ("2020-01-31", "2020-02-29")),
        )
        for starts, ends in cases:
            with self.subTest(starts=starts, ends=ends):
                with self.assertRaisesRegex(timing.TimingError, "overlap or touch"):
                    timing.eligible_label_positions(
                        (0, 1),
                        starts,
                        ends,
                        ("2020-02-10", "2020-03-10"),
                        origin="2019-12-31",
                        release_cutoff="2020-03-31",
                    )

    def test_incomplete_labels_wait_for_release_cutoff(self) -> None:
        self.assertEqual(
            timing.eligible_label_positions(
                (0,), ("2020-02-01",), ("2020-02-29",), ("2020-02-27",),
                origin="2020-01-31", release_cutoff="2020-02-27",
            ),
            (),
        )
        self.assertEqual(
            timing.eligible_label_positions(
                (0,), ("2020-02-01",), ("2020-02-29",), ("2020-02-27",),
                origin="2020-01-31", release_cutoff="2020-02-29",
            ),
            (0,),
        )

    def test_invalid_label_intervals_dates_and_metadata_are_rejected(self) -> None:
        with self.assertRaisesRegex(timing.TimingError, "must not follow"):
            timing.eligible_label_positions(
                (0,), ("2020-02-01",), ("2020-01-31",), ("2020-02-10",),
                origin="2019-12-31", release_cutoff="2020-03-31",
            )

        with self.assertRaisesRegex(timing.TimingError, "valid timestamp"):
            timing.eligible_label_positions(
                (0,), ("not-a-date",), ("2020-01-31",), ("2020-02-10",),
                origin="2019-12-31", release_cutoff="2020-03-31",
            )

        with self.assertRaisesRegex(timing.TimingError, "valid timestamp"):
            timing.eligible_label_positions(
                (0,), ("2020-01-01",), ("2020-01-31",), ("2020-02-10",),
                origin="not-a-date", release_cutoff="2020-03-31",
            )

        with self.assertRaisesRegex(timing.TimingError, "equal lengths"):
            timing.eligible_label_positions(
                (0,), ("2020-01-01",), (), ("2020-02-10",),
                origin="2019-12-31", release_cutoff="2020-03-31",
            )

        with self.assertRaisesRegex(timing.TimingError, "outside label metadata"):
            timing.eligible_label_positions(
                (1,), ("2020-01-01",), ("2020-01-31",), ("2020-02-10",),
                origin="2019-12-31", release_cutoff="2020-03-31",
            )


class ImportAndMutationTests(unittest.TestCase):
    def test_timing_operations_do_not_mutate_inputs_and_wrapper_reexports_core_objects(self) -> None:
        index = month_ends(periods=18)
        index_before = index.copy()
        candidate_positions = [0, 1]
        starts = ["2020-01-16", "2020-02-01"]
        ends = ["2020-01-31", "2020-02-29"]
        known = ["2020-02-10", "2020-03-01"]
        source_snapshots = (candidate_positions[:], starts[:], ends[:], known[:])

        timing.build_monthly_folds(
            index,
            policy(validation_months=2, test_months=2, embargo_months=1),
            n_folds=1,
            min_train_months=4,
        )
        self.assertTrue(index.equals(index_before))
        self.assertEqual((candidate_positions, starts, ends, known), source_snapshots)
        self.assertEqual(
            timing.eligible_label_positions(
                candidate_positions, starts, ends, known,
                origin="2020-01-15", release_cutoff="2020-03-01",
            ),
            (0, 1),
        )
        self.assertEqual((candidate_positions, starts, ends, known), source_snapshots)

        project = Path(__file__).resolve().parents[2]
        wrapper_path = project / "notebook" / "abacus_timing.py"
        spec = importlib.util.spec_from_file_location("timing_wrapper_test", wrapper_path)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertIsNotNone(spec.loader)
        assert spec.loader is not None
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        core = importlib.import_module("abacus_core.timing")
        self.assertEqual(set(wrapper.__all__), set(core.__all__))
        for name in wrapper.__all__:
            self.assertIs(getattr(wrapper, name), getattr(core, name))

    def test_wrapper_import_guard_blocks_model_provider_and_credential_side_effects(self) -> None:
        project = Path(__file__).resolve().parents[2]
        code = f'''
import importlib
import importlib.abc
import importlib.util
from pathlib import Path
import sys

project = Path({str(project)!r})
sys.path.insert(0, str(project / "src"))
blocked = {{
    "anthropic", "boto3", "fredapi", "google", "openai", "plotly",
    "requests", "statsmodels", "streamlit", "torch", "torch_geometric", "xgboost",
}}
attempts = []

class NoEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            attempts.append(fullname)
            raise AssertionError("unexpected model/provider/credential import: " + fullname)
        return None

sys.meta_path.insert(0, NoEngines())

def audit(event, args):
    if event.startswith("socket."):
        raise AssertionError("unexpected network side effect")
    if event == "open" and isinstance(args[0], (str, bytes)):
        if Path(args[0]).name.startswith(".env"):
            raise AssertionError("unexpected credential-file read")

sys.addaudithook(audit)
wrapper_spec = importlib.util.spec_from_file_location(
    "guarded_abacus_timing", project / "notebook" / "abacus_timing.py"
)
assert wrapper_spec is not None and wrapper_spec.loader is not None
wrapper = importlib.util.module_from_spec(wrapper_spec)
wrapper_spec.loader.exec_module(wrapper)
core = importlib.import_module("abacus_core.timing")
assert not attempts
assert all(getattr(wrapper, name) is getattr(core, name) for name in wrapper.__all__)
assert not (blocked & {{name.split(".", 1)[0] for name in sys.modules}})
print("timing wrapper import: inert")
'''
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            cwd=project,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("timing wrapper import: inert", result.stdout)


if __name__ == "__main__":
    unittest.main()


def quarterly_folds(horizon: int, test_months: int = 3) -> tuple[timing.FoldWindow, ...]:
    """Amendment 3's registered rolling geometry on the notebook's own grid."""
    declared = timing.TimingPolicy(
        mode="rolling", rolling_window_years=10, validation_months=0,
        test_months=test_months, embargo_months=max(3, horizon - 1),
        purge_months=horizon, stage_id="3.1.2", rolling_status="verified",
    )
    index = month_ends(start="1990-01-31", periods=432)        # 1990-01 .. 2025-12
    return timing.build_monthly_folds(index, declared, n_folds=None, min_train_months=1)


class ValidationBoundaryTrimTests(unittest.TestCase):
    """PR-3.14: which validation forecasts tuning is allowed to score."""

    #  h: origins, folds, last scored quarter, last origin, last label
    REGISTERED = {
        1: (117, 39, "2009Q3", "2009-09", "2009-10"),
        3: (117, 39, "2009Q3", "2009-09", "2009-12"),
        6: (114, 38, "2009Q2", "2009-06", "2009-12"),
        12: (108, 36, "2008Q4", "2008-12", "2009-12"),
    }

    def test_the_registered_counts_and_boundaries_are_reproduced(self) -> None:
        for horizon, expected in self.REGISTERED.items():
            with self.subTest(horizon=horizon):
                folds = quarterly_folds(horizon)
                self.assertEqual(len(folds), 104)
                trim = timing.scoreable_validation_origins(folds, horizon)
                origins, fold_count, quarter, last_origin, last_label = expected
                self.assertEqual(len(trim.positions), origins)
                self.assertEqual(len(trim.fold_ids), fold_count)
                self.assertEqual(str(trim.last_scored_quarter), quarter)
                self.assertEqual(str(pd.Period(trim.origins[-1], freq="M")), last_origin)
                self.assertEqual(str(trim.last_label), last_label)
                self.assertEqual(trim.label_bound, pd.Period("2009-12", freq="M"))
                self.assertEqual(trim.horizon, horizon)

    def test_the_trim_drops_a_whole_quarter_and_not_only_the_late_origins(self) -> None:
        """The discriminating case. A per-origin trim at h = 1 keeps 119 origins.

        The labels of 2009-10 and 2009-11 are 2009-11 and 2009-12, both inside the
        bound, so an origin-by-origin rule scores them. PR-3.14 trims to whole
        quarters, so Q4 2009 goes entirely and the count is 117.
        """
        folds = timing.scoreable_validation_origins(quarterly_folds(1), 1)
        months = [str(pd.Period(origin, freq="M")) for origin in folds.origins]
        within_bound = [month for month in ("2009-10", "2009-11") if month in months]
        self.assertEqual(within_bound, [])
        self.assertEqual(len(months), 117)
        self.assertEqual(months[-1], "2009-09")
        self.assertEqual(len(months) + 2, 119)                 # what a per-origin trim would keep

    def test_no_scored_origin_reaches_the_test_period(self) -> None:
        for horizon in self.REGISTERED:
            with self.subTest(horizon=horizon):
                trim = timing.scoreable_validation_origins(quarterly_folds(horizon), horizon)
                self.assertEqual(trim.fold_ids, tuple(range(len(trim.fold_ids))))
                self.assertLess(max(trim.origins), pd.Timestamp("2010-01-01"))
                self.assertEqual(min(trim.origins), pd.Timestamp("2000-01-31"))

    def test_the_folds_are_not_altered(self) -> None:
        folds = quarterly_folds(6)
        before = [
            (fold.fold_id, fold.train_positions, fold.test_positions,
             fold.purge_positions, fold.embargo_positions, fold.policy_identity)
            for fold in folds
        ]
        timing.scoreable_validation_origins(folds, 6)
        after = [
            (fold.fold_id, fold.train_positions, fold.test_positions,
             fold.purge_positions, fold.embargo_positions, fold.policy_identity)
            for fold in folds
        ]
        self.assertEqual(before, after)

    def test_a_fold_with_origins_on_both_sides_of_the_stop_is_refused(self) -> None:
        """Two-month test blocks straddle a quarter, so the stop is not a fold boundary."""
        folds = quarterly_folds(1, test_months=2)
        with self.assertRaisesRegex(
            timing.TimingError,
            r"has origins on both sides of the 2009-12 label boundary at horizon 1",
        ):
            timing.scoreable_validation_origins(folds, 1)

    def test_a_bound_before_the_first_label_scores_nothing(self) -> None:
        trim = timing.scoreable_validation_origins(quarterly_folds(6), 6, label_bound="1999-12")
        self.assertEqual(trim.positions, ())
        self.assertEqual(trim.fold_ids, ())
        self.assertIsNone(trim.last_scored_quarter)
        self.assertIsNone(trim.last_label)

    def test_a_later_bound_scores_more_quarters(self) -> None:
        """The bound does the selecting, so test folds enter only when it moves."""
        trim = timing.scoreable_validation_origins(quarterly_folds(1), 1, label_bound="2010-12")
        self.assertEqual(str(trim.last_scored_quarter), "2010Q3")
        self.assertEqual(len(trim.fold_ids), 43)

    def test_a_nonpositive_or_nonintegral_horizon_is_refused(self) -> None:
        folds = quarterly_folds(6)
        with self.assertRaisesRegex(timing.TimingError, "horizon must be positive"):
            timing.scoreable_validation_origins(folds, 0)
        with self.assertRaisesRegex(timing.TimingError, "horizon must be positive"):
            timing.scoreable_validation_origins(folds, -6)
        with self.assertRaisesRegex(timing.TimingError, "horizon must be an integer"):
            timing.scoreable_validation_origins(folds, 6.0)            # type: ignore[arg-type]

    def test_something_other_than_folds_is_refused(self) -> None:
        for candidate in ("folds", 3, (valid_fold(), "fold")):
            with self.subTest(candidate=candidate):
                with self.assertRaisesRegex(
                    timing.TimingError, "folds must be a sequence of FoldWindow"
                ):
                    timing.scoreable_validation_origins(candidate, 6)  # type: ignore[arg-type]

    def test_folds_from_two_different_grids_are_refused(self) -> None:
        mixed = (quarterly_folds(6)[0], valid_fold())
        with self.assertRaisesRegex(
            timing.TimingError, "every fold must index the same month_ends grid"
        ):
            timing.scoreable_validation_origins(mixed, 6)

    def test_a_repeated_fold_id_is_refused(self) -> None:
        folds = quarterly_folds(6)
        with self.assertRaisesRegex(timing.TimingError, "fold_ids must be unique"):
            timing.scoreable_validation_origins((folds[0], folds[0]), 6)

    def test_a_bad_label_bound_is_refused(self) -> None:
        with self.assertRaisesRegex(timing.TimingError, "label_bound must be a valid timestamp"):
            timing.scoreable_validation_origins(quarterly_folds(6), 6, label_bound="not a date")

    def test_the_result_refuses_an_inconsistent_construction(self) -> None:
        quarter = pd.Period("2009Q3", freq="Q")
        with self.assertRaisesRegex(
            timing.TimingError, "positions and origins must have one entry per scored forecast"
        ):
            timing.ValidationTrim(
                horizon=6, label_bound=pd.Period("2009-12", freq="M"), fold_ids=(0,),
                positions=(1, 2), origins=(pd.Timestamp("2000-01-31"),),
                last_scored_quarter=quarter, last_label=pd.Period("2009-12", freq="M"),
            )
        with self.assertRaisesRegex(
            timing.TimingError, "scored folds and scored origins must be empty together"
        ):
            timing.ValidationTrim(
                horizon=6, label_bound=pd.Period("2009-12", freq="M"), fold_ids=(0,),
                positions=(), origins=(), last_scored_quarter=None, last_label=None,
            )
        with self.assertRaisesRegex(
            timing.TimingError, "a nonempty trim must name its last scored quarter"
        ):
            timing.ValidationTrim(
                horizon=6, label_bound=pd.Period("2009-12", freq="M"), fold_ids=(0,),
                positions=(1,), origins=(pd.Timestamp("2000-01-31"),),
                last_scored_quarter=None, last_label=None,
            )
        with self.assertRaisesRegex(
            timing.TimingError, "the last scored quarter and the last label must be set together"
        ):
            timing.ValidationTrim(
                horizon=6, label_bound=pd.Period("2009-12", freq="M"), fold_ids=(0,),
                positions=(1,), origins=(pd.Timestamp("2000-01-31"),),
                last_scored_quarter=quarter, last_label=None,
            )
