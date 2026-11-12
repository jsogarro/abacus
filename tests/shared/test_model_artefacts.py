"""Task 6a.2.5: per-fit artefacts (attention, embeddings, forecasts, run manifest) written and read back."""
import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from torch import nn

from abacus_core.experiment_contracts import ExperimentRun
from abacus_core.model.artefacts import (FORECASTS, MANIFEST, OUTPUTS, artefact_dir, iter_fits, prereg_digest, read_fit,
                                         write_fit)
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
        FITS[key] = fit_one(spec(case, seed=seed, arm=arm, fold_id=fold_id, epochs=1), inputs(fold_id=fold_id, arm=arm))
    return FITS[key]


def gapped_fit():
    """A fit with two non-adjacent declared exclusions, the first test origin and the third."""
    window = fold(h=1, test=5)
    gaps = [window.test_positions[0], window.test_positions[2]]
    kept = [p for p in window.test_positions if p not in gaps]
    data = inputs(test=5, nan_cpi=tuple(gaps), test_positions=kept,
                  test_exclusions=(dataclasses.replace(excluded(window, gaps[0]), detail="2025-10 level absent"),
                                   excluded(window, gaps[1], reason="other")))
    return window, gaps, kept, fit_one(spec(epochs=1), data)


def headed_fit(weight):
    data = inputs(head=True)

    def make():
        head = nn.Linear(2, 1)
        head.weight.data.fill_(weight), head.bias.data.fill_(0.0)
        return head
    return fit_one(spec(epochs=1), dataclasses.replace(data, make_head=make))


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
        self.assertNotEqual(first.config_hash, other_fold.config_hash)
        s = fitted().spec
        self.assertEqual(first.config_hash, config_digest(
            s.hyperparameters | {"case": s.case, "arm": s.arm, "horizon": s.horizon, "fold_id": s.fold_id,
                                 "inputs_digest": fitted().inputs_digest, "freeze_digest": None}))
        with_head = fit_one(spec(epochs=1), inputs(head=True))       # same spec, different inputs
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


if __name__ == "__main__":
    unittest.main()
