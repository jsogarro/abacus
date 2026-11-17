"""Task 6a.2.5: per-fit artefacts (attention, embeddings, forecasts, run manifest) written and read back."""
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from torch import nn

from abacus_core.experiment_contracts import ExperimentRun
from abacus_core.benchmarks.tuning import FrozenConfig, verify_freeze
from abacus_core.model.artefacts import (BENCHMARK_FREEZE, FORECASTS, MANIFEST, OUTPUTS, PANEL_COLUMNS, artefact_dir,
                                         iter_fits, panel_from_benchmark, panel_from_ensemble, prereg_digest,
                                         persist_benchmark_freeze, read_benchmark_freeze, read_fit, read_panel,
                                         write_benchmark_freeze, write_benchmark_panel, write_fit, write_panel)
from abacus_core.model.walkforward import EnsembleForecast
from abacus_core.model.walkforward import fit_one
from abacus_core.run_manifest import RunManifestError, config_digest
from test_model_walkforward import excluded, fold, inputs, spec

from test_model_walkforward import setUpModule, tearDownModule  # noqa: F401  one thread, deterministic (PR-19.6)

COMMIT = "a" * 40
PREREG = ExperimentRun.FROZEN_PREREG_HASH or "b" * 64
FREEZE = "c" * 64
FITS = {}


def fitted(case="cpi_only", seed=0, arm="arm1", fold_id=0):
    key = (case, seed, arm, fold_id)
    if key not in FITS:
        FITS[key] = fit_one(spec(case, seed=seed, arm=arm, fold_id=fold_id, epochs=20), inputs(fold_id=fold_id, arm=arm))
    return FITS[key]


def gapped_fit():
    """A fit with two non-adjacent declared exclusions, the first test origin and the third."""
    window = fold(h=1, test=5)
    gaps = [window.test_positions[0], window.test_positions[2]]
    kept = [p for p in window.test_positions if p not in gaps]
    data = inputs(test=5, nan_cpi=tuple(gaps), test_positions=kept,
                  test_exclusions=(dataclasses.replace(excluded(window, gaps[0]), detail="2025-10 level absent"),
                                   excluded(window, gaps[1], reason="other")))
    return window, gaps, kept, fit_one(spec(epochs=20), data)


def headed_fit(weight):
    data = inputs(head=True)

    def make():
        head = nn.Linear(2, 1)
        head.weight.data.fill_(weight), head.bias.data.fill_(0.0)
        return head
    return fit_one(spec(epochs=20), dataclasses.replace(data, make_head=make))


class ArtefactTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def test_prereg_digest_is_the_one_the_run_contract_admits(self):
        """The notebook stamps every manifest with this digest, so ExperimentRun's lock must admit it (PR-19.7)."""
        digest = prereg_digest(Path(__file__).resolve().parents[2])
        self.assertIsNotNone(ExperimentRun.FROZEN_PREREG_HASH)
        self.assertEqual(digest, ExperimentRun.FROZEN_PREREG_HASH)
        self.assertEqual(read_fit(write_fit(fitted(), self.root, code_commit=COMMIT, prereg_hash=digest,
                                           freeze_digest=None), freeze_digest=None).manifest.prereg_hash,
                         digest)

    def write(self, result, root=None, freeze_digest=None):
        return write_fit(result, root or self.root, code_commit=COMMIT, prereg_hash=PREREG,
                         freeze_digest=freeze_digest)

    def test_round_trip_is_bit_identical(self):
        result = fitted()
        stored = read_fit(self.write(result), freeze_digest=None)
        self.assertTrue(np.array_equal(stored.arrays["h0"], result.h0.numpy()))
        for layer, tensor in enumerate(result.attention):
            self.assertTrue(np.array_equal(stored.arrays[f"attention_{layer}"], tensor.numpy()))
        for depth, tensor in enumerate(result.embeddings, start=1):
            self.assertTrue(np.array_equal(stored.arrays[f"embedding_{depth}"], tensor.numpy()))
        self.assertTrue(np.array_equal(stored.arrays["edge_index"], result.edge_index.numpy()))
        self.assertEqual([f["value"] for f in stored.record["forecasts"]], [f.value for f in result.forecasts])
        self.assertEqual(stored.record["losses"], list(result.losses))
        self.assertEqual(stored.record["node_ids"], list(result.node_ids))
        self.assertEqual(stored.record["graph_outputs"], "origin_step")
        self.assertEqual((stored.manifest.seed, stored.manifest.arm), (0, "arm1"))
        self.assertEqual(dict(stored.manifest.hyperparameters), result.spec.hyperparameters)

    def test_identity_follows_the_inputs(self):                      # Invariant 7
        first = read_fit(self.write(fitted()), freeze_digest=None).manifest
        again = read_fit(self.write(fitted(), Path(tempfile.mkdtemp(dir=self.root))), freeze_digest=None).manifest
        other_seed = read_fit(self.write(fitted(seed=1)), freeze_digest=None).manifest
        other_fold = read_fit(self.write(fitted(fold_id=1)), freeze_digest=None).manifest
        self.assertEqual(first.manifest_hash, again.manifest_hash)
        self.assertNotEqual(first.manifest_hash, other_seed.manifest_hash)
        self.assertEqual(first.config_hash, other_seed.config_hash)   # seeds of one configuration group together
        self.assertNotEqual(first.config_hash, other_fold.config_hash)
        s = fitted().spec
        self.assertEqual(first.config_hash, config_digest(
            s.hyperparameters | {"case": s.case, "arm": s.arm, "horizon": s.horizon, "fold_id": s.fold_id,
                                 "inputs_digest": fitted().inputs_digest, "device": "cpu", "freeze_digest": None}))
        with_head = fit_one(spec(epochs=20), inputs(head=True))       # same spec, different inputs
        self.assertNotEqual(read_fit(self.write(with_head, self.root / "head"), freeze_digest=None).manifest.config_hash,
                            first.config_hash)

    def test_payload_is_durable_before_the_manifest(self):          # the manifest marks a finished fit
        synced = []
        real = os.fsync

        def record(fd):
            synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name if os.path.exists("/proc/self/fd") else fd)
            return real(fd)

        with mock.patch("os.fsync", side_effect=record):
            self.write(fitted())
        names = [n for n in synced if isinstance(n, str)]
        self.assertGreaterEqual(len(synced), 5)
        if names:
            payload = [i for i, n in enumerate(names) if OUTPUTS in n or FORECASTS in n]
            manifest = [i for i, n in enumerate(names) if MANIFEST in n]
            directory = [i for i, n in enumerate(names) if n == "seed0"]   # the renames themselves are durable
            self.assertEqual(len(payload), 2)
            self.assertTrue(any(max(payload) < i < min(manifest) for i in directory))
            self.assertGreater(max(directory), max(manifest))

    def test_refuses_to_overwrite(self):
        self.write(fitted())
        with self.assertRaises(FileExistsError):
            self.write(fitted())

    def test_unfinished_fit_is_rewritten(self):                      # no manifest means the write never finished
        result = fitted()
        target = artefact_dir(self.root, result.spec)
        target.mkdir(parents=True)
        (target / "outputs.npz").write_bytes(b"partial")
        stored = read_fit(self.write(result), freeze_digest=None)
        self.assertTrue(np.array_equal(stored.arrays["h0"], result.h0.numpy()))

    def test_tampered_manifest_is_rejected(self):
        path = self.write(fitted()) / "manifest.json"
        document = json.loads(path.read_text())
        document["run"]["run_id"] = "edited"
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(RunManifestError, "document hash"):
            read_fit(path.parent, freeze_digest=None)

    def test_misplaced_fit_is_rejected(self):                        # a copied directory must not read as another fit
        source = self.write(fitted())
        slot = self.root / "cpi_only" / "arm1" / "h01" / "fold000" / "seed1"
        shutil.copytree(source, slot)
        with self.assertRaisesRegex(ValueError, "does not match its directory"):
            read_fit(slot, freeze_digest=None)
        record = json.loads((slot / FORECASTS).read_text())
        record["identity"]["seed"] = 1                                # forged to fit the slot; the manifest says seed 0
        (slot / FORECASTS).write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "does not match its directory"):
            read_fit(slot, freeze_digest=None)

    def test_relative_and_linked_paths_read(self):                   # the check uses the resolved path
        path = self.write(fitted())
        link = self.root / "latest"
        link.symlink_to(path)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(path.parent)
        for alias in (Path("seed0"), Path("../fold000/seed0"), link):
            self.assertEqual(read_fit(alias, freeze_digest=None).manifest.seed, 0)

    def test_malformed_identity_is_a_value_error(self):
        path = self.write(fitted()) / FORECASTS
        record = json.loads(path.read_text())
        del record["identity"]["seed"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "no fit identity"):
            read_fit(path.parent, freeze_digest=None)

    def test_config_hash_is_recomputed(self):                         # identity is checked, not only its format
        path = self.write(fitted()) / FORECASTS
        record = json.loads(path.read_text())
        record["identity"]["inputs_digest"] = "0" * 64
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "config_hash"):
            read_fit(path.parent, freeze_digest=None)

    def test_freeze_digest_round_trips(self):
        stored = read_fit(self.write(fitted(), freeze_digest=FREEZE), freeze_digest=FREEZE)
        self.assertEqual(stored.record["identity"]["freeze_digest"], FREEZE)

    def test_fit_without_freeze_round_trips(self):                    # smoke cell and pre-freeze runs
        path = self.write(fitted())
        self.assertIsNone(json.loads((path / FORECASTS).read_text())["identity"]["freeze_digest"])
        self.assertIsNone(read_fit(path, freeze_digest=None).record["identity"]["freeze_digest"])

    def test_config_hash_changes_with_freeze_digest(self):
        hashes = {read_fit(self.write(fitted(), self.root / name, freeze_digest=digest), freeze_digest=digest).manifest.config_hash
                  for name, digest in (("none", None), ("one", FREEZE), ("two", "d" * 64))}
        self.assertEqual(len(hashes), 3)

    def test_read_refuses_fit_from_another_freeze(self):              # same spec, copied between freezes
        path = self.write(fitted(), freeze_digest=FREEZE) / FORECASTS
        record = json.loads(path.read_text())
        record["identity"]["freeze_digest"] = "d" * 64
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "config_hash"):
            read_fit(path.parent, freeze_digest=FREEZE)

    def test_read_fit_requires_the_expected_freeze(self):             # no silent pass for a caller who names none
        path = self.write(fitted())
        with self.assertRaises(TypeError):
            read_fit(path)  # type: ignore[call-arg]

    def test_read_fit_refuses_another_freeze(self):
        path = self.write(fitted(), freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "ran under freeze"):
            read_fit(path, freeze_digest="b" * 64)

    def test_unfrozen_fit_is_refused_by_a_frozen_reader(self):
        path = self.write(fitted())
        with self.assertRaisesRegex(ValueError, "ran under freeze None"):
            read_fit(path, freeze_digest=FREEZE)

    def test_frozen_fit_is_refused_by_an_unfrozen_reader(self):
        path = self.write(fitted(), freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "ran under freeze"):
            read_fit(path, freeze_digest=None)

    def test_malformed_freeze_digest_is_refused_before_writing(self):  # a SHA-256 hex digest or None, nothing else
        for bad in ("", "not-a-digest", "C" * 64, "c" * 63, 5, True, ["c" * 64]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.write(fitted(), self.root / "bad", freeze_digest=bad)
        self.assertFalse((self.root / "bad").exists())

    def test_fit_written_before_freeze_digest_is_refused(self):        # older identities are not comparable
        path = self.write(fitted()) / FORECASTS
        record = json.loads(path.read_text())
        del record["identity"]["freeze_digest"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "no fit identity"):
            read_fit(path.parent, freeze_digest=None)

    def test_write_requires_freeze_digest_argument(self):             # every caller decides whether a freeze applies
        with self.assertRaises(TypeError):
            write_fit(fitted(), self.root, code_commit=COMMIT, prereg_hash=PREREG)  # type: ignore[call-arg]

    def test_exclusions_and_gapped_origins_round_trip(self):         # no forecast is invented for an excluded origin
        window, gaps, kept, result = gapped_fit()
        record = read_fit(self.write(result), freeze_digest=None).record
        self.assertEqual([f["origin"] for f in record["forecasts"]],
                         [window.month_ends[p].isoformat() for p in kept])
        self.assertEqual(len(record["forecasts"]), len(kept))
        self.assertEqual(record["exclusions"], [
            {"position": gaps[0], "month": str(window.month_ends[gaps[0]].to_period("M")),
             "reason": "missing_history", "detail": "2025-10 level absent"},
            {"position": gaps[1], "month": str(window.month_ends[gaps[1]].to_period("M")),
             "reason": "other", "detail": ""}])
        self.assertEqual(read_fit(self.write(fitted(), self.root / "plain"), freeze_digest=None).record["exclusions"], [])

    def test_record_without_exclusions_reads_as_none(self):          # historical records carry no such field
        path = self.write(fitted()) / FORECASTS
        record = json.loads(path.read_text())
        del record["exclusions"]
        path.write_text(json.dumps(record))
        self.assertEqual(read_fit(path.parent, freeze_digest=None).record["exclusions"], [])

    def test_malformed_exclusions_are_rejected(self):
        window, gaps, kept, result = gapped_fit()
        good = [{"position": gaps[0], "month": str(window.month_ends[gaps[0]].to_period("M")),
                 "reason": "r", "detail": ""}]
        origin_month = str(window.month_ends[kept[0]].to_period("M"))
        cases = {
            "not a list": "oops", "null": None, "not a mapping": ["x"],
            "wrong keys": [{"position": 1}],
            "wrong types": [{"position": "x", "month": 5, "reason": 1, "detail": None}],
            "bool position": [good[0] | {"position": True}],
            "non-string reason": [good[0] | {"reason": 1}],
            "non-string detail": [good[0] | {"detail": None}],
            "bad month": [good[0] | {"month": "1999-13"}],
            "day in month": [good[0] | {"month": "2002-06-15"}],
            "short month": [good[0] | {"month": "2002-6"}],
            "quarter": [good[0] | {"month": "2002Q2"}],
            "unordered": [good[0] | {"position": 10**6}, good[0]],
            "duplicate": good + good,
            "month of a forecast": [good[0] | {"month": origin_month}],
        }
        for name, bad in cases.items():
            with self.subTest(name):
                path = self.write(result, Path(tempfile.mkdtemp(dir=self.root))) / FORECASTS
                record = json.loads(path.read_text())
                record["exclusions"] = bad
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "exclusions"):
                    read_fit(path.parent, freeze_digest=None)

    def test_every_written_exclusion_reads_back(self):                # an empty reason is a valid string
        window, gaps, kept, result = gapped_fit()
        blank = result._replace(test_exclusions=tuple(dataclasses.replace(e, reason="") for e in result.test_exclusions))
        record = read_fit(self.write(blank), freeze_digest=None).record
        self.assertEqual([e["reason"] for e in record["exclusions"]], ["", ""])

    def test_writer_refuses_exclusion_fields_the_reader_would_refuse(self):
        window, gaps, kept, result = gapped_fit()
        for field in ("reason", "detail"):
            with self.subTest(field):
                bad = result._replace(test_exclusions=tuple(
                    dataclasses.replace(e, **{field: None}) for e in result.test_exclusions))
                with self.assertRaisesRegex(ValueError, "exclusion"):
                    self.write(bad)
                self.assertFalse(artefact_dir(self.root, result.spec).exists())     # nothing written

    def test_numpy_integer_exclusion_position_is_written(self):
        window, gaps, kept, result = gapped_fit()
        numpy_typed = result._replace(test_exclusions=tuple(
            dataclasses.replace(e, position=np.int64(e.position)) for e in result.test_exclusions))
        record = read_fit(self.write(numpy_typed), freeze_digest=None).record
        self.assertEqual([e["position"] for e in record["exclusions"]], gaps)

    def test_stray_seed_directory_does_not_hide_fits(self):
        path = self.write(fitted())
        stray = path.parent / "seedX"
        stray.mkdir()
        (stray / MANIFEST).write_text("{}")
        for name in ("seed", "seed1x", "seed1.bak", "seed1_old", "seed\u0663"):
            (path.parent / name).mkdir()
            (path.parent / name / MANIFEST).write_text("{}")
        for stray in ("h01.bak/fold000/seed0", "h01/fold000.old/seed0", "h\u0661\u0661/fold000/seed0",
                      "h01/fold\u0660\u0660\u0660/seed0"):
            (path.parent.parent.parent / stray).mkdir(parents=True)
            (path.parent.parent.parent / stray / MANIFEST).write_text("{}")
        self.assertEqual(list(iter_fits(self.root)), [path])

    def test_initial_head_coefficients_reach_the_manifest(self):     # same spec and features, different initial OLS coefficients
        half, quarter = (read_fit(self.write(headed_fit(w), self.root / str(w)), freeze_digest=None).manifest for w in (0.5, 0.25))
        self.assertNotEqual(half.config_hash, quarter.config_hash)
        self.assertEqual(half.hyperparameters, quarter.hyperparameters)

    def test_fit_copied_into_another_fold_slot_is_rejected(self):
        source = self.write(fitted())
        slot = self.root / "cpi_only" / "arm1" / "h01" / "fold001" / "seed0"
        shutil.copytree(source, slot)
        with self.assertRaisesRegex(ValueError, "does not match its directory"):
            read_fit(slot, freeze_digest=None)

    def test_arm5_has_no_graph_outputs(self):                        # D-061
        stored = read_fit(self.write(fitted(arm="arm5")), freeze_digest=None)
        self.assertEqual(stored.record["graph_outputs"], "none")
        self.assertEqual(sorted(stored.arrays), ["edge_index", "edge_type", "h0"])

    def test_layout_and_filters(self):
        for case in ("cpi_only", "forecast_all"):
            for seed in (10, 2, 0):                                   # 10 sorts after 2 as a number
                self.write(fitted(case, seed))
        self.write(fitted(fold_id=1))
        self.assertEqual(artefact_dir(self.root, fitted().spec),
                         self.root / "cpi_only" / "arm1" / "h01" / "fold000" / "seed0")
        found = list(iter_fits(self.root, case="cpi_only", horizon=1, fold_id=0))
        self.assertEqual([p.name for p in found], ["seed0", "seed2", "seed10"])
        self.assertEqual(len(list(iter_fits(self.root))), 7)
        self.assertEqual(len(list(iter_fits(self.root, fold_id=1))), 1)

    def test_writes_nothing_outside_root(self):
        parent = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(parent))
        root = parent / "root"
        self.write(fitted(), root)
        self.assertEqual([p.name for p in parent.iterdir()], ["root"])
        self.assertTrue(all(p.is_relative_to(root) for p in parent.rglob("*") if p != root))


def panel(**changes):
    """Two folds at h = 6, two origins each, every row scored."""
    rows = [{"model_id": "stgnn", "case": "cpi_only", "arm": "arm1", "config_id": "e" * 64, "fold_id": fold_id, "h": 6,
             "origin": pd.Timestamp(origin), "target_value": 1.5 + i + fold_id, "forecast": 1.0 / 3 + i, "scored": True}
            for fold_id in (0, 1) for i, origin in enumerate(("2010-01-31", "2010-02-28"))]
    # the folds share no origin, so one target per (h, origin) holds
    for row in rows[2:]:
        row["origin"] += pd.offsets.MonthEnd(2)
    frame = pd.DataFrame(rows, columns=PANEL_COLUMNS)
    for column, value in changes.items():
        frame[column] = value
    return frame


REFERENCE = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [0.7, 1.1]})


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def write(self, frame=None, reference=None, *, name="run", period="validation", freeze_digest=None):
        return write_panel(panel() if frame is None else frame, REFERENCE if reference is None else reference, self.root,
                           name=name, period=period, code_commit=COMMIT, freeze_digest=freeze_digest)

    def test_round_trip_is_exact(self):
        frame = panel().iloc[::-1]
        stored = read_panel(self.write(frame), freeze_digest=None)
        expected = frame.sort_values(["model_id", "case", "arm", "fold_id", "h", "origin"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(stored.panel, expected)
        pd.testing.assert_frame_equal(stored.mase_reference, REFERENCE)
        self.assertEqual(stored.manifest["rows"], 4)
        for key in ("panel_digest", "mask_digest", "target_digest", "mase_reference_digest"):
            self.assertRegex(stored.manifest[key], r"^[0-9a-f]{64}$")

    def test_columns_must_be_exact(self):
        with self.assertRaisesRegex(ValueError, "scored"):
            self.write(panel().drop(columns="scored"))
        with self.assertRaisesRegex(ValueError, "extra"):
            self.write(panel(extra=1))
        with self.assertRaisesRegex(ValueError, "scale"):
            self.write(reference=REFERENCE.drop(columns="scale"))

    def test_duplicate_key_is_refused(self):
        frame = panel()
        with self.assertRaisesRegex(ValueError, "repeats"):
            self.write(pd.concat([frame, frame.iloc[:1]]))

    def test_one_target_per_horizon_origin(self):
        frame = panel()
        other = frame.iloc[:1].assign(case="forecast_all", target_value=99.0)
        with self.assertRaisesRegex(ValueError, "one target"):
            self.write(pd.concat([frame, other]))

    def test_scored_row_needs_finite_target_and_forecast(self):
        for column in ("target_value", "forecast"):
            for bad in (np.nan, np.inf):
                frame = panel()
                frame.loc[0, column] = bad
                with self.subTest(column=column, bad=bad), self.assertRaisesRegex(ValueError, "finite"):
                    self.write(frame)
        frame = panel()
        frame.loc[0, ["forecast", "scored"]] = [np.nan, False]
        read_panel(self.write(frame), freeze_digest=None)              # an unscored row may hold no forecast

    def test_scored_fold_horizon_needs_a_positive_scale(self):
        for scale in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "scale"):
                self.write(reference=REFERENCE.assign(scale=[0.7, scale]))
        with self.assertRaisesRegex(ValueError, "scale"):
            self.write(reference=REFERENCE.iloc[:1])
        with self.assertRaisesRegex(ValueError, "repeats"):
            self.write(reference=pd.concat([REFERENCE, REFERENCE.iloc[:1]]))

    def test_test_period_needs_a_freeze(self):
        with self.assertRaisesRegex(ValueError, "freeze"):
            self.write(period="test")
        read_panel(self.write(period="test", freeze_digest=FREEZE), freeze_digest=FREEZE)
        with self.assertRaisesRegex(ValueError, "period"):
            self.write(period="oos")
        for bad in ("C" * 64, "c" * 63, 5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "freeze_digest"):
                self.write(name="bad", freeze_digest=bad)
        with self.assertRaisesRegex(ValueError, "scored must be boolean"):
            self.write(panel(scored=1))
        with self.assertRaisesRegex(ValueError, "name"):
            self.write(name="../escape")
        self.assertFalse((self.root / "panels" / "bad").exists())

    def test_origins_are_dates(self):                                 # the CSV keeps the date only
        for bad in (pd.Timestamp("2010-01-31 12:00"), pd.Timestamp("2010-01-31", tz="UTC"), pd.NaT):
            frame = panel()
            frame["origin"] = frame["origin"].astype(object)
            frame.loc[0, "origin"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "origin"):
                self.write(frame)
        path = self.write()
        text = (path / "panel.csv").read_text()
        (path / "panel.csv").write_text(text.replace(",2010-01-31,", ",2010-01-31 13:00:00,", 1))
        with self.assertRaisesRegex(ValueError, "origin"):
            read_panel(path, freeze_digest=None)

    def test_key_columns_are_not_coerced(self):
        for column, bad in (("fold_id", [0.0, 0.0, 0.9, 1.0]), ("h", [6.0] * 4), ("fold_id", [True] * 4),
                            ("model_id", [None, "stgnn", "stgnn", "stgnn"]), ("case", ["", "a", "a", "a"])):
            with self.subTest(column=column, bad=bad), self.assertRaisesRegex(ValueError, column):
                self.write(panel(**{column: bad}))
        with self.assertRaisesRegex(ValueError, "fold_id"):
            self.write(reference=REFERENCE.assign(fold_id=[0.0, 0.6]))

    def test_commit_and_name_are_checked(self):
        with self.assertRaisesRegex(ValueError, "code_commit"):
            write_panel(panel(), REFERENCE, self.root, name="run", period="smoke", code_commit="zzz", freeze_digest=None)
        with self.assertRaisesRegex(ValueError, "name"):
            self.write(name="a" * 101)

    def test_edited_manifest_is_refused(self):
        for key, value in (("period", "oos"), ("period", "test"), ("code_commit", "zzz"), ("extra", 1), ("rows", None)):
            path = self.write(name=f"m-{key}-{value}".lower())
            manifest = json.loads((path / "panel_manifest.json").read_text())
            if value is None:
                del manifest[key]
            else:
                manifest[key] = value
            (path / "panel_manifest.json").write_text(json.dumps(manifest))
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                read_panel(path, freeze_digest=None)

    def test_labels_are_plain_tokens(self):                           # no byte the CSV parser could drop or split
        for bad in ("a\x00b", "a,b", 'a"b', "a\nb", "a b"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "model_id"):
                self.write(panel(model_id=bad), name="labels")

    def test_keys_stay_in_range(self):
        huge = np.array([2**64 - 1] * 4, dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, "fold_id must be"):
            self.write(panel(fold_id=huge), REFERENCE.assign(fold_id=np.array([2**64 - 1, 1], dtype=np.uint64)))
        with self.assertRaisesRegex(ValueError, "h must be"):
            self.write(panel(h=[-6] * 4), REFERENCE.assign(h=[-6, -6]))
        for column, bad in (("fold_id", [0, -1]), ("h", [6, -6])):            # the reference alone, panel valid
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, f"{column} must be"):
                self.write(reference=REFERENCE.assign(**{column: bad}))

    def test_bytes_that_parse_the_same_are_still_refused(self):       # the files must be the canonical bytes
        for name, edit in (("nul", lambda t: t.replace("stgnn,", "stgnn\x00DIFFERENT,", 1)),
                           ("reordered", lambda t: "\n".join([t.split("\n")[0], *t.split("\n")[1:-1][::-1], ""]))):
            for file in ("panel.csv", "mase_reference.csv"):
                path = self.write(name=f"{name}-{file[:5]}")
                (path / file).write_bytes(edit((path / file).read_text().replace("0,6,", "0\x00X,6,", 1)
                                                if name == "nul" and file != "panel.csv" else (path / file).read_text())
                                           .encode())
                with self.subTest(name=name, file=file), self.assertRaisesRegex(ValueError, file):
                    read_panel(path, freeze_digest=None)

    def test_every_manifest_digest_and_the_row_count_are_checked(self):
        for key, value in (("rows", 3), ("mask_digest", "0" * 64), ("target_digest", "0" * 64),
                           ("panel_digest", "0" * 64), ("mase_reference_digest", "0" * 64)):
            path = self.write(name=key.replace("_", "-"))
            manifest = json.loads((path / "panel_manifest.json").read_text())
            manifest[key] = value
            (path / "panel_manifest.json").write_text(json.dumps(manifest))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                read_panel(path, freeze_digest=None)

    def test_edited_panel_is_refused(self):
        path = self.write()
        text = (path / "panel.csv").read_text()
        (path / "panel.csv").write_text(text.replace("0.33333333333333331", "0.33333333333333337", 1))
        with self.assertRaisesRegex(ValueError, "panel_digest"):
            read_panel(path, freeze_digest=None)
        path = self.write(name="other")
        (path / "mase_reference.csv").write_text((path / "mase_reference.csv").read_text().replace("0.69999999999999996", "0.80000000000000004"))
        with self.assertRaisesRegex(ValueError, "mase_reference_digest"):
            read_panel(path, freeze_digest=None)

    def test_reader_names_the_freeze(self):
        path = self.write(freeze_digest=FREEZE)
        with self.assertRaises(TypeError):
            read_panel(path)  # type: ignore[call-arg]
        with self.assertRaisesRegex(ValueError, "ran under freeze"):
            read_panel(path, freeze_digest="b" * 64)
        with self.assertRaisesRegex(ValueError, "ran under freeze"):
            read_panel(path, freeze_digest=None)

    def test_existing_panel_is_refused(self):
        self.write()
        with self.assertRaises(FileExistsError):
            self.write()

    def test_panel_from_ensemble_looks_up_targets(self):
        def forecast(origin, mean):
            origin = pd.Timestamp(origin)
            return EnsembleForecast(case="cpi_only", arm="arm1", horizon=6, fold_id=0, origin=origin,
                                    target_date=origin + pd.offsets.MonthEnd(6), seeds=(0, 1, 2),
                                    per_seed=(mean,) * 3, mean=mean, sd=0.0, spread=0.0)

        targets = {6: pd.DataFrame({"origin": pd.to_datetime(["2010-01-31", "2010-02-28"]),
                                    "target_value": [2.5, np.nan]})}
        frame = panel_from_ensemble([forecast("2010-01-31", 2.0), forecast("2010-02-28", 2.1)], targets,
                                    model_id="stgnn", config_id="e" * 64)
        self.assertEqual(tuple(frame.columns), PANEL_COLUMNS)
        self.assertEqual(frame["target_value"].iloc[0], 2.5)
        self.assertEqual(frame["forecast"].tolist(), [2.0, 2.1])
        self.assertEqual(frame["scored"].tolist(), [True, False])
        self.assertEqual(frame["h"].tolist(), [6, 6])
        with self.assertRaisesRegex(ValueError, "2010-03-31"):
            panel_from_ensemble([forecast("2010-03-31", 2.0)], targets, model_id="stgnn", config_id="e" * 64)
        doubled = {6: pd.concat([targets[6], targets[6].iloc[:1].assign(target_value=99.0)])}
        respelled = {6: pd.DataFrame({"origin": ["2010-1-31", "2010-01-31"], "target_value": [2.5, 99.0]})}
        with self.assertRaisesRegex(ValueError, "repeats"):                    # the same date, spelled twice
            panel_from_ensemble([forecast("2010-01-31", 2.0)], respelled, model_id="stgnn", config_id="e" * 64)
        with self.assertRaisesRegex(ValueError, "repeats"):
            panel_from_ensemble([forecast("2010-01-31", 2.0)], doubled, model_id="stgnn", config_id="e" * 64)

    def test_panel_from_benchmark_shares_the_panel(self):
        # the 6a.2.4 harness frame: (fold_id, h, origin, target_value, forecast), extra columns allowed
        bench = pd.DataFrame({"fold_id": [0, 0, 1], "h": [6, 6, 6],
                              "origin": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31"]),
                              "target_value": [1.5, 2.5, 3.5], "forecast": [1.4, np.nan, 3.6], "note": ["", "", ""]})
        frame = panel_from_benchmark(bench, model_id="rw", case="cpi_only", arm="arm1", config_id="rw-h6")
        self.assertEqual(tuple(frame.columns), PANEL_COLUMNS)
        self.assertEqual(frame["scored"].tolist(), [True, False, True])        # a missing forecast is unscored
        self.assertEqual(set(frame["model_id"]), {"rw"})
        stgnn = panel()
        stored = read_panel(self.write(pd.concat([stgnn, frame.iloc[[0, 2]].assign(
            origin=stgnn["origin"].iloc[[0, 2]].to_numpy(), target_value=stgnn["target_value"].iloc[[0, 2]].to_numpy())]),
            name="shared"), freeze_digest=None)
        self.assertEqual(set(stored.panel["model_id"]), {"stgnn", "rw"})      # one panel, one set of digests
        with self.assertRaisesRegex(ValueError, "forecast"):
            panel_from_benchmark(bench.drop(columns="forecast"), model_id="rw", case="cpi_only", arm="arm1",
                                 config_id="rw-h6")
        respelled = bench.assign(origin=["2010-1-31", "2010-01-31", "2010-03-31"])
        with self.assertRaisesRegex(ValueError, "repeats"):                    # the same date, spelled twice
            panel_from_benchmark(respelled, model_id="rw", case="cpi_only", arm="arm1", config_id="rw-h6")

    def test_mask_digest_moves_with_the_mask_only(self):
        base = read_panel(self.write(), freeze_digest=None).manifest
        flipped = panel()
        flipped.loc[0, "scored"] = False
        masked = read_panel(self.write(flipped, name="flipped"), freeze_digest=None).manifest
        self.assertNotEqual(masked["mask_digest"], base["mask_digest"])
        self.assertEqual(masked["target_digest"], base["target_digest"])
        moved = flipped.copy()
        moved.loc[0, "forecast"] = 9.0
        again = read_panel(self.write(moved, name="moved"), freeze_digest=None).manifest
        self.assertEqual(again["mask_digest"], masked["mask_digest"])
        self.assertNotEqual(again["panel_digest"], masked["panel_digest"])


def frozen(family="bridge", h=6, params=None):
    params = {"ar_lags": [1, 2], "market_lag_count": 1} if params is None else params
    return FrozenConfig(family=family, h=h, candidate_id="B2", pooled_mse=0.125,
                        config_hash=config_digest({"family": family, "h": h, "candidate_id": "B2", "candidate_params": params}))


class BenchmarkFreezeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))

    def test_each_family_adds_to_one_file_that_reads_back_exactly(self):
        write_benchmark_freeze(self.root, [frozen(h=6), frozen(h=1)])
        write_benchmark_freeze(self.root, [frozen("sarima", 6)])
        stored = read_benchmark_freeze(self.root)
        self.assertEqual(stored.configs, {("bridge", 1): frozen(h=1), ("bridge", 6): frozen(h=6),
                                          ("sarima", 6): frozen("sarima", 6)})
        self.assertEqual(stored.digest, hashlib.sha256((self.root / BENCHMARK_FREEZE).read_bytes()).hexdigest())

    def test_read_back_freeze_catches_a_changed_parameter(self):
        write_benchmark_freeze(self.root, [frozen()])
        stored = read_benchmark_freeze(self.root).configs[("bridge", 6)]
        verify_freeze(stored, candidate_id="B2", candidate_params={"ar_lags": [1, 2], "market_lag_count": 1})
        with self.assertRaisesRegex(ValueError, "do not match"):
            verify_freeze(stored, candidate_id="B2", candidate_params={"ar_lags": [1, 2], "market_lag_count": 2})

    def test_a_family_horizon_is_frozen_once(self):
        write_benchmark_freeze(self.root, [frozen()])
        with self.assertRaisesRegex(ValueError, "already"):
            write_benchmark_freeze(self.root, [frozen()])
        with self.assertRaisesRegex(ValueError, "repeats"):
            write_benchmark_freeze(self.root, [frozen("sarima"), frozen("sarima")])
        with self.assertRaisesRegex(ValueError, "nothing"):
            write_benchmark_freeze(self.root, [])
        self.assertEqual(set(read_benchmark_freeze(self.root).configs), {("bridge", 6)})   # a refused write adds nothing

    def test_read_refuses_an_edited_file(self):
        write_benchmark_freeze(self.root, [frozen()])
        path = self.root / BENCHMARK_FREEZE
        record = json.loads(path.read_text())
        for edit in ({**record[0], "extra": 1}, {**record[0], "config_hash": "x"}, {**record[0], "h": "6"}):
            with self.subTest(edit=edit):
                path.write_text(json.dumps([edit], sort_keys=True) + "\n")
                with self.assertRaises(ValueError):
                    read_benchmark_freeze(self.root)
        path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")   # same content, other bytes: digest is ill-defined
        with self.assertRaisesRegex(ValueError, "canonical"):
            read_benchmark_freeze(self.root)

    def test_persist_returns_the_freeze_as_read_back(self):
        in_memory = {6: frozen(h=6), 1: frozen(h=1)}
        stored = persist_benchmark_freeze(self.root, in_memory)
        self.assertEqual(stored, in_memory)
        self.assertEqual(set(read_benchmark_freeze(self.root).configs), {("bridge", 1), ("bridge", 6)})
        with self.assertRaisesRegex(ValueError, "keyed"):                    # a dict keyed by the wrong horizon
            persist_benchmark_freeze(Path(tempfile.mkdtemp(dir=self.root)), {3: frozen("sarima", 6)})

    def test_persist_hands_back_the_disk_copy_not_the_argument(self):
        from abacus_core.model import artefacts

        on_disk = dataclasses.replace(frozen(), config_hash="b" * 64)
        with mock.patch.object(artefacts, "read_benchmark_freeze",
                               lambda root: artefacts.StoredFreeze({("bridge", 6): on_disk}, "d" * 64)):
            self.assertIs(persist_benchmark_freeze(self.root, {6: frozen()})[6], on_disk)

    def test_read_refuses_a_repeated_family_horizon(self):
        write_benchmark_freeze(self.root, [frozen()])
        path = self.root / BENCHMARK_FREEZE
        record = json.loads(path.read_text())
        path.write_text(json.dumps(record * 2, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "canonical"):
            read_benchmark_freeze(self.root)


def bench(forecast=(1.4, 2.6)):
    return pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "origin": pd.to_datetime(["2010-01-31", "2010-02-28"]),
                         "target_value": [1.5, 2.5], "forecast": list(forecast)})


class BenchmarkPanelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.root))
        self.denominators = pd.DataFrame({"fold_id": [0, 1, 7], "horizon_m": [6, 6, 1], "mase_denominator": [0.5, 0.9, 3.0]})

    def test_one_panel_holds_every_benchmark_under_the_agreed_identity(self):
        frames = {"matched_rw": bench(), "sarima": bench((1.0, np.nan))}
        stored = write_benchmark_panel(frames, self.denominators, self.root, period="test", code_commit=COMMIT,
                                       freeze_digest="f" * 64)
        again = read_panel(self.root / "panels" / "benchmarks-test", freeze_digest="f" * 64)
        self.assertEqual(stored.manifest, again.manifest)
        pd.testing.assert_frame_equal(stored.panel, again.panel)
        rows = stored.panel
        self.assertEqual(set(rows["model_id"]), set(frames))
        self.assertEqual(set(zip(rows["case"], rows["arm"])), {("cpi_only", "arm1")})
        self.assertTrue((rows["config_id"] == rows["model_id"]).all())
        self.assertEqual(stored.mase_reference.to_dict("list"), {"fold_id": [0, 1], "h": [6, 6], "scale": [0.5, 0.9]})
        self.assertEqual(int(rows["scored"].sum()), 3)

    def test_validation_has_no_freeze_and_test_needs_one(self):
        write_benchmark_panel({"rw": bench()}, self.denominators, self.root, period="validation", code_commit=COMMIT,
                              freeze_digest=None)
        self.assertTrue((self.root / "panels" / "benchmarks-validation").is_dir())
        with self.assertRaisesRegex(ValueError, "freeze_digest"):
            write_benchmark_panel({"rw": bench()}, self.denominators, self.root, period="test", code_commit=COMMIT,
                                  freeze_digest=None)
        with self.assertRaisesRegex(RuntimeError, "every benchmark"):           # a model with no rows is not on disk
            write_benchmark_panel({"rw": bench(), "ao": bench().iloc[:0]}, self.denominators, self.root,
                                  period="smoke", code_commit=COMMIT, freeze_digest=None)
        with self.assertRaisesRegex(ValueError, "no benchmark"):
            write_benchmark_panel({}, self.denominators, self.root, period="test", code_commit=COMMIT, freeze_digest="f" * 64)


if __name__ == "__main__":
    unittest.main()
