"""The Phase 3 build: store round trip, byte determinism, tamper refusal, leakage and the check.

The data is synthetic and says so: a five-node monthly world with one construction-overlap pair, three
folds and two horizons (the h = 1 wild bootstrap and the h = 3 fixed-b reference).  The fixed-b draw count
is cut so the fixture runs in seconds; the draw count is a module constant, not an input of the build.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Callable
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core import arm1_graph, asof_history, phase3_build
from abacus_core.model.graph_parallel import fixedb_digest, tables_digest
from abacus_core.phase3_build import (
    Phase3Build,
    Phase3BundleError,
    Phase3Spec,
    audit_phase3_fold,
    build_phase3,
    check_phase3,
    load_phase3,
    load_phase3_fold,
    write_phase3,
)

NODES = ("CPIAUCNS", "A", "B", "C", "D")
MONTHS = pd.period_range("1989-01", "2000-12", freq="M")
GRID = pd.date_range("1990-01-31", "2000-12-31", freq="ME")
Events = Callable[[pd.DataFrame], pd.DataFrame]


def frozen_config() -> dict[str, object]:
    series = {
        name: {
            "publication_lag_months": 1, "arm1_class": "dlog" if name == "CPIAUCNS" else "diff",
            **({"log_or_arcsinh": "log"} if name == "CPIAUCNS" else {}),
        }
        for name in NODES
    }
    return {
        "node_set": {"target": "CPIAUCNS", "predictors": list(NODES[1:])},
        "series": series,
        "arm1_stationarity": {"series": {name: {"decision": "diff"} for name in NODES}},
        "construction_overlap_pairs": [["A", "B"]],
    }


def base_events() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for name in NODES:
        level = 100.0 + np.cumsum(rng.normal(0.2, 1.0, len(MONTHS)))
        for month, value in zip(MONTHS, level, strict=True):
            end = month.to_timestamp("M")
            rows.append({
                "series": name, "period_start": month.to_timestamp(), "period_end": end,
                "known_at": (end + pd.Timedelta(days=20)).strftime("%Y-%m-%dT00:00:00.000000Z"),
                "value": float(value), "version": "v1", "state": "finite",
            })
    return pd.DataFrame(rows)


def write_project(root: Path, events: Events = lambda frame: frame) -> Spec:
    (root / "config").mkdir(parents=True)
    (root / "data" / "derived-v5").mkdir(parents=True)
    frozen = frozen_config()
    (root / phase3_build.FROZEN_CONFIG).write_text(json.dumps(frozen), encoding="utf-8")
    registry = {"series": [
        {"id": name, "native_cadence": "M", "period_policy": "calendar_month",
         "aggregation": {"mode": "passthrough", "cross_month_week": "not_applicable"}}
        for name in NODES
    ]}
    (root / phase3_build.REGISTRY_CONFIG).write_text(json.dumps(registry), encoding="utf-8")
    meta = {"series": {name: {"vintage_class": "GREEN", "first_vintage": "1980-01-01"} for name in NODES}}
    (root / phase3_build.METADATA_CONFIG).write_text(json.dumps(meta), encoding="utf-8")
    events(base_events()).to_csv(root / phase3_build.EVENTS_CSV, index=False)
    pd.DataFrame({"origin": [stamp.date().isoformat() for stamp in GRID]}).to_csv(
        root / phase3_build.FEATURES_CSV, index=False,
    )
    (root / "src" / "abacus_core").mkdir(parents=True)
    (root / "src" / "abacus_core" / "marker.py").write_text("VALUE = 1\n", encoding="utf-8")
    sha = hashlib.sha256(asof_history.t311_canonical_config(frozen).encode("utf-8")).hexdigest()
    return Phase3Spec(fold_ids=(0, 1, 2), horizons=(1, 3), frozen_sha256=sha)


Spec = Phase3Spec


def move_value(series: str, period: str, value: float) -> Events:
    def apply(frame: pd.DataFrame) -> pd.DataFrame:
        mask = frame["series"].eq(series) & frame["period_end"].eq(pd.Period(period, "M").to_timestamp("M"))
        frame = frame.copy()
        frame.loc[mask, "value"] = value
        return frame
    return apply


def revise_later(series: str, period: str, value: float, known_at: str) -> Events:
    """A new version of one past month, released at ``known_at``: published after earlier as-of dates."""
    def apply(frame: pd.DataFrame) -> pd.DataFrame:
        end = pd.Period(period, "M").to_timestamp("M")
        row = frame.loc[frame["series"].eq(series) & frame["period_end"].eq(end)].iloc[0].copy()
        row["value"], row["version"], row["known_at"] = value, "v2", known_at
        return pd.concat([frame, row.to_frame().T], ignore_index=True)
    return apply


def patched_constants() -> list[mock._patch[object]]:
    return [
        mock.patch.object(arm1_graph, "FIXEDB_DRAWS", 2000),
        mock.patch.object(arm1_graph, "FIXEDB_CHUNK", 1000),
        mock.patch.object(arm1_graph, "FIXEDB_PINNED_QUANTILES", {}),
    ]


class FixtureCase(unittest.TestCase):
    """Builds the base project once per class, with the cheap fixed-b constants."""

    def setUp(self) -> None:
        for patcher in patched_constants():
            patcher.start()
            self.addCleanup(patcher.stop)

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "project"
        cls.spec = write_project(cls.root)
        patchers = patched_constants()
        for patcher in patchers:
            patcher.start()
        try:
            cls.base = build_phase3(cls.root, workers=1, spec=cls.spec)
        finally:
            for patcher in patchers:
                patcher.stop()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def scratch(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def stored(self) -> Path:
        return write_phase3(self.base, self.scratch() / "store", code_commit="0" * 40)

    def other_project(self, events: Events) -> tuple[Path, Phase3Build]:
        root = self.scratch() / "project"
        spec = write_project(root, events)
        return root, build_phase3(root, workers=1, spec=spec)


def same_build(test: unittest.TestCase, left: Phase3Build, right: Phase3Build) -> None:
    test.assertEqual(left.nodes, right.nodes)
    test.assertEqual(left.family, right.family)
    test.assertEqual(left.fixedb_keys, right.fixedb_keys)
    test.assertEqual(left.fixedb_digest, right.fixedb_digest)
    test.assertEqual(left.tables_digest, right.tables_digest)
    test.assertEqual(left.edges_digest, right.edges_digest)
    test.assertEqual(left.raw_json, right.raw_json)
    test.assertEqual(left.final_json, right.final_json)
    test.assertEqual(left.proxy, right.proxy)
    test.assertEqual(left.asof, right.asof)
    for fold_id in left.spec.fold_ids:
        for kind in ("hist", "z", "d"):
            pd.testing.assert_frame_equal(
                getattr(left, kind)[fold_id], getattr(right, kind)[fold_id], check_exact=True,
            )
    test.assertEqual(sorted(left.tables), sorted(right.tables))
    for key, table in left.tables.items():
        pd.testing.assert_frame_equal(table, right.tables[key], check_exact=True)


def file_bytes(store: Path) -> dict[str, bytes]:
    return {p.relative_to(store).as_posix(): p.read_bytes() for p in sorted(store.rglob("*")) if p.is_file()}


class BuildShapeTests(FixtureCase):
    def test_the_fixture_exercises_both_references_and_the_overlap_pair(self) -> None:
        self.assertEqual(sorted(self.base.tables), [(f, h) for f in (0, 1, 2) for h in (1, 3)])
        table = self.base.tables[(0, 3)]
        self.assertEqual(set(table["reference"]), {"fixedb"})
        self.assertEqual(set(self.base.tables[(0, 1)]["reference"]), {"wild_hc3"})
        self.assertEqual(int((table["status"] == "overlap").sum()), 2)
        self.assertEqual(int((table["status"] == "tested").sum()), 18)
        self.assertTrue(self.base.fixedb_keys)

    def test_every_training_origin_is_used_and_none_beyond(self) -> None:
        # the fixture has no gaps, so a tested pair uses exactly the fold's train block (the label of the last origin sits in the purge)
        for (fold_id, h), table in self.base.tables.items():
            fold = arm1_graph.rolling_folds_for_horizon(self.base.month_ends, h)[fold_id]
            tested = table.loc[table["status"] == "tested"]
            self.assertEqual(set(tested["n_obs"]), {len(fold.train_positions)})

    def test_edge_sets_rederive_to_the_stored_json(self) -> None:
        final = self.base.final_edges()
        self.assertEqual(arm1_graph.edges_digest(final), self.base.edges_digest)
        self.assertEqual(sorted(self.base.raw_edges()), sorted(final))
        cache = self.base.edge_cache()
        self.assertEqual(sorted(cache), sorted(final))


class RoundTripTests(FixtureCase):
    def test_store_equals_the_in_process_result_exactly(self) -> None:
        loaded = load_phase3(self.stored(), self.root)
        same_build(self, self.base, loaded)
        self.assertEqual(loaded.spec, self.spec)
        self.assertEqual(loaded.overlap_pairs, self.base.overlap_pairs)
        self.assertTrue(loaded.month_ends.equals(self.base.month_ends))
        for key, ref in self.base.fixedb.items():
            np.testing.assert_array_equal(loaded.fixedb[key], ref)
        self.assertEqual(tables_digest(loaded.tables), self.base.tables_digest)
        self.assertEqual(fixedb_digest(loaded.fixedb), self.base.fixedb_digest)
        self.assertEqual(arm1_graph.edges_digest(loaded.final_edges()), self.base.edges_digest)

    def test_the_loaded_edge_cache_matches_the_in_process_one(self) -> None:
        loaded = load_phase3(self.stored(), self.root)
        left, right = self.base.edge_cache(), loaded.edge_cache()
        for key in left:
            self.assertEqual(left[key]["family"], right[key]["family"])
            self.assertEqual(left[key]["record"], right[key]["record"])
            self.assertEqual(tuple(left[key]["edgeset"].edges), tuple(right[key]["edgeset"].edges))

    def test_fixedb_regenerates_when_only_its_keys_are_stored(self) -> None:
        with mock.patch.object(phase3_build, "FIXEDB_STORE_LIMIT_BYTES", 0):
            store = write_phase3(self.base, self.scratch() / "store")
        self.assertFalse((store / "fixedb").exists())
        loaded = load_phase3(store, self.root)
        self.assertEqual(loaded.fixedb, {})
        for key, ref in loaded.regenerate_fixedb(1).items():
            np.testing.assert_array_equal(ref, self.base.fixedb[key])

    def test_rewriting_a_loaded_regenerate_bundle_preserves_regenerate_mode(self) -> None:
        with mock.patch.object(phase3_build, "FIXEDB_STORE_LIMIT_BYTES", 0):
            first = write_phase3(self.base, self.scratch() / "first")
        loaded = load_phase3(first, self.root)
        self.assertEqual(loaded.fixedb, {})
        self.assertTrue(loaded.fixedb_keys)
        rewritten = write_phase3(loaded, self.scratch() / "rewritten")
        self.assertFalse((rewritten / "fixedb").exists())
        layout = json.loads((rewritten / "layout.json").read_text(encoding="utf-8"))
        self.assertEqual(layout["fixedb"]["mode"], "regenerate")
        self.assertEqual(file_bytes(first), file_bytes(rewritten))
        reloaded = load_phase3(rewritten, self.root)
        same_build(self, self.base, reloaded)
        self.assertEqual(reloaded.fixedb, {})
        for key, ref in reloaded.regenerate_fixedb(1).items():
            np.testing.assert_array_equal(ref, self.base.fixedb[key])

    def test_writing_refuses_an_existing_directory(self) -> None:
        store = self.stored()
        with self.assertRaisesRegex(Phase3BundleError, "already exists"):
            write_phase3(self.base, store)


class DeterminismTests(FixtureCase):
    def test_two_writes_are_byte_identical(self) -> None:
        first = file_bytes(self.stored())
        second = file_bytes(self.stored())
        self.assertEqual(first, second)
        self.assertIn("manifest.json", first)

    def test_worker_count_does_not_change_a_byte(self) -> None:
        parallel = build_phase3(self.root, workers=2, spec=self.spec)
        same_build(self, self.base, parallel)
        serial_files = file_bytes(write_phase3(self.base, self.scratch() / "a"))
        parallel_files = file_bytes(write_phase3(parallel, self.scratch() / "b"))
        self.assertEqual(serial_files, parallel_files)


class TamperTests(FixtureCase):
    def test_a_flipped_byte_names_the_file(self) -> None:
        store = self.stored()
        target = store / "asof" / "001_z.npy"
        data = bytearray(target.read_bytes())
        data[-1] ^= 0x01
        target.write_bytes(bytes(data))
        with self.assertRaisesRegex(Phase3BundleError, r"asof/001_z\.npy"):
            load_phase3(store, self.root)

    def test_an_edited_content_digest_is_refused(self) -> None:
        store = self.stored()
        manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
        manifest["content_digest"] = "0" * 64
        (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(Phase3BundleError, "content_digest"):
            load_phase3(store, self.root)

    def test_a_deleted_file_names_the_file(self) -> None:
        store = self.stored()
        (store / "edges" / "final.json").unlink()
        with self.assertRaisesRegex(Phase3BundleError, r"edges/final\.json"):
            load_phase3(store, self.root)

    def test_an_unlisted_file_is_refused(self) -> None:
        store = self.stored()
        (store / "extra.npy").write_bytes(b"x")
        with self.assertRaisesRegex(Phase3BundleError, "extra.npy"):
            load_phase3(store, self.root)

    def test_a_changed_frozen_input_is_stale(self) -> None:
        store = self.stored()
        path = self.scratch() / "project"
        shutil.copytree(self.root, path)
        config = path / phase3_build.REGISTRY_CONFIG
        config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(Phase3BundleError, "stale.*alfred_series"):
            load_phase3(store, path)

    def test_an_edited_source_tree_is_stale(self) -> None:
        store = self.stored()
        with mock.patch.object(phase3_build, "code_digest", return_value="f" * 64):
            with self.assertRaisesRegex(Phase3BundleError, "stale: code_digest"):
                load_phase3(store, self.root)

    def test_the_loader_never_rebuilds(self) -> None:
        with mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")):
            with self.assertRaisesRegex(Phase3BundleError, "no Phase 3 store"):
                load_phase3(self.scratch() / "absent", self.root)
            store = self.stored()
            (store / "asof" / "000_hist.npy").unlink()
            with self.assertRaisesRegex(Phase3BundleError, "000_hist"):
                load_phase3(store, self.root)

    def test_edited_edges_fail_the_rederivation_even_without_verification(self) -> None:
        store = self.stored()
        path = store / "edges" / "final.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored["0,1"]["edges"] = []
        path.write_text(json.dumps(stored), encoding="utf-8")
        loaded = load_phase3(store, self.root, verify=False)
        with self.assertRaisesRegex(Phase3BundleError, "final edges"):
            loaded.final_edges()

    def test_edited_content_metadata_digests_are_refused_on_load(self) -> None:
        for field in ("tables_digest", "edges_digest", "fixedb_digest"):
            with self.subTest(field=field):
                store = self.stored()
                manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
                manifest[field] = "0" * 64
                (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(Phase3BundleError, field):
                    load_phase3(store, self.root)


class LeakageTests(FixtureCase):
    """Every 'does not move' is paired with a 'does move' on the same fold."""

    def assert_fold_same(self, other: Phase3Build, fold_id: int) -> None:
        for kind in ("hist", "z", "d"):
            pd.testing.assert_frame_equal(
                getattr(self.base, kind)[fold_id], getattr(other, kind)[fold_id], check_exact=True,
            )
        for h in (1, 3):
            pd.testing.assert_frame_equal(self.base.tables[(fold_id, h)], other.tables[(fold_id, h)], check_exact=True)
            self.assertEqual(self.base.final_json[(fold_id, h)], other.final_json[(fold_id, h)])
            self.assertEqual(self.base.raw_json[(fold_id, h)], other.raw_json[(fold_id, h)])

    def test_a_release_after_the_as_of_date_leaves_that_fold_unchanged(self) -> None:
        _root, later = self.other_project(revise_later("A", "1995-06", 500.0, "2000-03-15T00:00:00.000000Z"))
        self.assert_fold_same(later, 0)

    def test_the_same_release_moves_the_fold_that_can_see_it(self) -> None:
        _root, later = self.other_project(revise_later("A", "1995-06", 500.0, "2000-03-15T00:00:00.000000Z"))
        self.assertFalse(self.base.hist[1].equals(later.hist[1]))
        self.assertNotEqual(self.base.tables_digest, later.tables_digest)
        self.assertFalse(self.base.tables[(1, 1)].equals(later.tables[(1, 1)]))

    def test_a_month_beyond_the_last_label_eligible_origin_leaves_the_tables_unchanged(self) -> None:
        # 1999-12 is in fold 0's history but after its training window, purge and embargo
        _root, moved = self.other_project(move_value("A", "1999-12", 400.0))
        for h in (1, 3):
            pd.testing.assert_frame_equal(self.base.tables[(0, h)], moved.tables[(0, h)], check_exact=True)
            self.assertEqual(self.base.final_json[(0, h)], moved.final_json[(0, h)])

    def test_the_first_month_no_eligible_label_reads_leaves_the_tables_unchanged(self) -> None:
        # The last origin is 1999-08 at h = 1 and 1999-06 at h = 3 and its label reads up to origin + h,
        # so 1999-10 is the first month only a row past the last eligible origin would read, at both horizons.
        _root, moved = self.other_project(move_value("A", "1999-10", 400.0))
        for h in (1, 3):
            pd.testing.assert_frame_equal(self.base.tables[(0, h)], moved.tables[(0, h)], check_exact=True)
        self.assertFalse(self.base.z[0].equals(moved.z[0]))

    def test_a_month_inside_the_publication_lag_is_excluded_even_when_a_release_exists(self) -> None:
        # 2000-01 is the as-of month of fold 0 and A is published one month late
        _root, early = self.other_project(revise_later("A", "2000-01", 500.0, "2000-01-25T00:00:00.000000Z"))
        self.assert_fold_same(early, 0)

    def test_the_same_early_release_one_month_older_is_in_the_history(self) -> None:
        _root, early = self.other_project(revise_later("A", "1999-12", 500.0, "2000-01-25T00:00:00.000000Z"))
        self.assertFalse(self.base.hist[0].equals(early.hist[0]))

    def test_a_training_month_moves_the_tables_and_fails_the_check(self) -> None:
        store = self.stored()
        root, moved = self.other_project(move_value("A", "1995-06", 400.0))
        self.assertFalse(self.base.tables[(0, 1)].equals(moved.tables[(0, 1)]))
        self.assertFalse(self.base.z[0].equals(moved.z[0]))
        with self.assertRaises(Phase3BundleError):
            check_phase3(store, root, workers=1)

    def test_the_month_beyond_the_window_still_moves_the_history(self) -> None:
        _root, moved = self.other_project(move_value("A", "1999-12", 400.0))
        self.assertFalse(self.base.hist[0].equals(moved.hist[0]))
        self.assertFalse(self.base.z[0].equals(moved.z[0]))


class ManifestTests(FixtureCase):
    def test_the_content_digest_covers_every_file_on_disk(self) -> None:
        store = self.stored()
        manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
        on_disk = sorted(
            [p.relative_to(store).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()]
            for p in store.rglob("*") if p.is_file() and p.name != "manifest.json"
        )
        self.assertEqual(manifest["files"], on_disk)
        canonical = json.dumps(on_disk, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        self.assertEqual(manifest["content_digest"], hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        self.assertEqual(manifest["schema"], "abacus-phase3-bundle-v1")
        self.assertEqual(manifest["edges_digest"], self.base.edges_digest)


class CheckTests(FixtureCase):
    def test_check_passes_on_an_untouched_store(self) -> None:
        store = self.stored()
        on_disk = sorted(
            [p.relative_to(store).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()]
            for p in store.rglob("*") if p.is_file() and p.name != "manifest.json"
        )
        expected = hashlib.sha256(
            json.dumps(on_disk, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        result = check_phase3(store, self.root, workers=2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["content_digest"], expected)

    def test_check_forwards_workers_to_rebuild(self) -> None:
        store = self.stored()
        expected = json.loads((store / "manifest.json").read_text(encoding="utf-8"))["content_digest"]
        for workers in (1, 2):
            with self.subTest(workers=workers):
                with mock.patch.object(phase3_build, "build_phase3", wraps=phase3_build.build_phase3) as build_spy:
                    result = check_phase3(store, self.root, workers=workers)
                self.assertTrue(result["ok"])
                self.assertEqual(result["content_digest"], expected)
                build_spy.assert_called_once()
                self.assertEqual(build_spy.call_args.kwargs.get("workers"), workers)

    def test_check_names_a_corrupted_store_file(self) -> None:
        store = self.stored()
        target = store / "tables" / "h1" / "p_raw.npy"
        data = bytearray(target.read_bytes())
        data[-1] ^= 0x01
        target.write_bytes(bytes(data))
        with (
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, r"tables/h1/p_raw\.npy"),
        ):
            check_phase3(store, self.root, workers=1)

    def test_check_refuses_an_edited_content_digest_before_rebuilding(self) -> None:
        store = self.stored()
        manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
        manifest["content_digest"] = "0" * 64
        (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with (
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, "content_digest"),
        ):
            check_phase3(store, self.root, workers=1)

    def test_check_refuses_an_unlisted_file_before_rebuilding(self) -> None:
        store = self.stored()
        (store / "extra.npy").write_bytes(b"x")
        with (
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, "extra.npy"),
        ):
            check_phase3(store, self.root, workers=1)

    def test_check_refuses_edited_content_metadata_digests_before_rebuilding(self) -> None:
        for field in ("tables_digest", "edges_digest", "fixedb_digest"):
            with self.subTest(field=field):
                store = self.stored()
                manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
                manifest[field] = "0" * 64
                (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with (
                    mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
                    self.assertRaisesRegex(Phase3BundleError, field),
                ):
                    check_phase3(store, self.root, workers=1)

    def test_check_refuses_edited_fixedb_digest_when_fixedb_is_regenerated(self) -> None:
        with mock.patch.object(phase3_build, "FIXEDB_STORE_LIMIT_BYTES", 0):
            store = write_phase3(self.base, self.scratch() / "store")
            manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
            manifest["fixedb_digest"] = "0" * 64
            (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(Phase3BundleError, "fixedb_digest"):
                check_phase3(store, self.root, workers=1)

    def test_check_refuses_an_edited_source_tree_before_rebuilding(self) -> None:
        store = self.stored()
        with (
            mock.patch.object(phase3_build, "code_digest", return_value="f" * 64),
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, "stale: code_digest"),
        ):
            check_phase3(store, self.root, workers=1)

    def test_check_refuses_a_changed_frozen_input_before_rebuilding(self) -> None:
        store = self.stored()
        path = self.scratch() / "project"
        shutil.copytree(self.root, path)
        config = path / phase3_build.REGISTRY_CONFIG
        config.write_text(config.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with (
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, "stale: frozen input.*alfred_series"),
        ):
            check_phase3(store, path, workers=1)

    def test_check_names_files_differing_from_a_rebuild(self) -> None:
        _root, moved = self.other_project(move_value("A", "1995-06", 400.0))
        store = write_phase3(moved, self.scratch() / "store")
        manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
        manifest["inputs"] = phase3_build.input_digests(self.root)
        manifest["code_digest"] = phase3_build.code_digest(self.root)
        (store / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(Phase3BundleError, r"the rebuild differs from the store in:.*tables/h1"):
            check_phase3(store, self.root, workers=1)

    def test_a_later_release_leaves_payload_identical_but_makes_check_and_loader_refuse(self) -> None:
        # A release dated after every as-of date changes a frozen input and no payload byte.
        store = self.stored()
        root, later = self.other_project(revise_later("A", "1995-06", 500.0, "2030-01-01T00:00:00.000000Z"))
        same_build(self, self.base, later)
        with (
            mock.patch.object(phase3_build, "build_phase3", side_effect=AssertionError("rebuilt")),
            self.assertRaisesRegex(Phase3BundleError, "stale: frozen input"),
        ):
            check_phase3(store, root, workers=1)
        with self.assertRaisesRegex(Phase3BundleError, "stale: frozen input"):
            load_phase3(store, root)


class FoldAuditAndLoadTests(FixtureCase):
    def _cpi_targets(self, levels: pd.Series) -> dict[int, pd.DataFrame]:
        frames: dict[int, pd.DataFrame] = {}
        for h in self.spec.horizons:
            rows = []
            for origin in levels.index:
                end = origin + h
                if end not in levels.index:
                    continue
                start_val = float(levels.loc[origin])
                end_val = float(levels.loc[end])
                if np.isfinite(start_val) and np.isfinite(end_val) and start_val > 0.0 and end_val > 0.0:
                    rows.append({
                        "origin": origin.to_timestamp("M"),
                        "target_value": float((1200.0 / h) * (np.log(end_val) - np.log(start_val))),
                    })
            frames[h] = pd.DataFrame(rows)
        return frames

    def test_audit_phase3_fold_accepts_exact_and_explained_revision_and_rejects_drift(self) -> None:
        hist = self.base.hist[0]
        d = self.base.d[0]
        fd_level = hist["CPIAUCNS"].astype(float).copy()
        targets = self._cpi_targets(fd_level)

        lines, compared = audit_phase3_fold(
            0, hist, d, target_frames=targets, first_disclosed_level=fd_level,
        )
        self.assertEqual(len(lines), len(self.spec.horizons))
        for h, line in zip(self.spec.horizons, lines, strict=True):
            self.assertGreater(compared[h], 0)
            self.assertIn(f"t312_cpi fold 0 h {h} compared {compared[h]}", line)
            self.assertIn("explained_revision 0 unexplained 0", line)

        # Explained revision: first-disclosed CPI differs from as-of CPI and target matches first-disclosed.
        revised_fd = fd_level.copy()
        revised_month = revised_fd.index[20]
        revised_fd.loc[revised_month] = float(revised_fd.loc[revised_month]) * 1.02
        revised_targets = self._cpi_targets(revised_fd)
        rev_lines, rev_compared = audit_phase3_fold(
            0, hist, d, target_frames=revised_targets, first_disclosed_level=revised_fd,
        )
        self.assertEqual(rev_compared, compared)
        self.assertTrue(all("unexplained 0" in line for line in rev_lines))
        self.assertTrue(all("explained_revision 0" not in line for line in rev_lines))

        # Unexplained target drift with identical CPI levels fails with STOP-312-CPI unexplained.
        drifted_targets = {h: frame.copy() for h, frame in targets.items()}
        drifted_targets[1].loc[0, "target_value"] = float(drifted_targets[1].loc[0, "target_value"]) + 0.5
        with self.assertRaisesRegex(AssertionError, r"STOP-312-CPI unexplained fold 0 h 1 "):
            audit_phase3_fold(
                0, hist, d, target_frames=drifted_targets, first_disclosed_level=fd_level,
            )

        # Dependent series inconsistent with as-of CPI levels fails with STOP-312-CPI as-of formula.
        bad_d = d.copy()
        bad_d["CPIAUCNS"] = bad_d["CPIAUCNS"] + 0.5
        with self.assertRaisesRegex(AssertionError, r"STOP-312-CPI as-of formula fold 0 h 1 "):
            audit_phase3_fold(
                0, hist, bad_d, target_frames=targets, first_disclosed_level=fd_level,
            )

    def test_load_phase3_fold_returns_verified_fold_and_rejects_asof_or_audit_mismatch(self) -> None:
        loaded = load_phase3(self.stored(), self.root)
        folds = loaded.folds()
        fd_level = loaded.hist[1]["CPIAUCNS"].astype(float).copy()
        targets = self._cpi_targets(fd_level)

        z, d, proxy, lines, compared = load_phase3_fold(
            1,
            build=loaded,
            folds=folds,
            target_frames=targets,
            first_disclosed_level=fd_level,
        )
        pd.testing.assert_frame_equal(z, loaded.z[1], check_exact=True)
        pd.testing.assert_frame_equal(d, loaded.d[1], check_exact=True)
        self.assertEqual(proxy, set(loaded.proxy[1]))
        self.assertEqual(len(lines), len(self.spec.horizons))
        self.assertTrue(all(compared[h] > 0 for h in self.spec.horizons))

        # Mismatched bundle as-of date is refused.
        bad_asof_build = load_phase3(self.stored(), self.root)
        bad_asof_build.asof[1] = bad_asof_build.asof[0]
        with self.assertRaisesRegex(AssertionError, r"fold 1"):
            load_phase3_fold(
                1,
                build=bad_asof_build,
                folds=folds,
                target_frames=targets,
                first_disclosed_level=fd_level,
            )

        # Disagreement across horizons on fold as-of date is refused.
        bad_folds = {1: folds[1], 3: (folds[3][0], folds[3][0], folds[3][2])}
        with self.assertRaisesRegex(AssertionError, r"fold 1"):
            load_phase3_fold(
                1,
                build=loaded,
                folds=bad_folds,
                target_frames=targets,
                first_disclosed_level=fd_level,
            )

        # Audit failure propagates through load_phase3_fold.
        bad_targets = {h: frame.copy() for h, frame in targets.items()}
        bad_targets[1].loc[0, "target_value"] = float(bad_targets[1].loc[0, "target_value"]) + 0.5
        with self.assertRaisesRegex(AssertionError, r"STOP-312-CPI unexplained fold 1 h 1 "):
            load_phase3_fold(
                1,
                build=loaded,
                folds=folds,
                target_frames=bad_targets,
                first_disclosed_level=fd_level,
            )


if __name__ == "__main__":
    unittest.main()
