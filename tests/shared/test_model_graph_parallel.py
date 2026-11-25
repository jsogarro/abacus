"""Tasks 3.1.2, 3.4.1: the parallel Arm 1 graph build (D-082).

The first class tests ``abacus_core.model.graph_parallel`` on its own. The second runs the
notebook's own definitions on a small synthetic economy: one run in-process, one in forked
workers, and the tables, digests and EdgeSets must be identical.
"""
import contextlib
import copy
import io
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from abacus_core.model import graph_parallel as gp
from abacus_core.model import wild_bootstrap as wb
from test_phase3_granger_harness import NOTEBOOK, load_notebook_defs


def fake_reference(n, L):
    return np.sort(np.random.default_rng(1000 * L + n).standard_normal(64))


def make_table(p_raw=0.01):
    rows = [
        {"fold_id": 3, "h": 6, "cause": "A", "effect": "B", "status": "tested", "n_obs": 109, "df_resid": 80,
         "reference": "fixedb", "stat_primary": 1.5, "p_raw": p_raw, "stat": 1.5, "wald": 12.0, "p_F": 0.02,
         "stat_ols": 1.7, "p_ols": 0.03},
        {"fold_id": 3, "h": 6, "cause": "B", "effect": "A", "status": "overlap", "n_obs": np.nan,
         "df_resid": np.nan, "reference": "fixedb", "stat_primary": np.nan, "p_raw": np.nan, "stat": np.nan,
         "wald": np.nan, "p_F": np.nan, "stat_ols": np.nan, "p_ols": np.nan},
    ]
    return pd.DataFrame(rows)[list(gp.TABLE_COLUMNS)]


def write(directory, name, text):
    path = Path(directory) / name
    path.write_text(text)
    return path


class WorkerCountTests(unittest.TestCase):
    def workers(self, environ=None, meminfo=None, cgroup=None):
        with tempfile.TemporaryDirectory() as empty:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                value = gp.graph_workers(
                    environ or {}, meminfo or str(Path(empty) / "no-meminfo"), cgroup or str(Path(empty) / "no-cgroup"))
        return value, out.getvalue()

    def test_usable_cpus_reads_the_affinity_mask_and_falls_back_to_cpu_count(self):
        with tempfile.TemporaryDirectory() as empty:
            with mock.patch.object(gp.os, "sched_getaffinity", return_value=set(range(61)), create=True):
                self.assertEqual(gp.usable_cpus(empty), 61)
            with mock.patch.object(gp.os, "sched_getaffinity", side_effect=AttributeError, create=True), \
                    mock.patch.object(gp.os, "cpu_count", return_value=7):
                self.assertEqual(gp.usable_cpus(empty), 7)

    def test_a_cgroup_cpu_quota_below_the_affinity_count_wins(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(gp.os, "sched_getaffinity", return_value=set(range(8)), create=True):
            write(directory, "cpu.max", "200000 100000\n")
            self.assertEqual(gp.usable_cpus(directory), 2)
            write(directory, "cpu.max", "max 100000\n")
            self.assertEqual(gp.usable_cpus(directory), 8)

    def test_default_is_usable_cpus_minus_one_with_a_floor_of_one(self):
        with mock.patch.object(gp.os, "sched_getaffinity", return_value=set(range(61)), create=True):
            self.assertEqual(self.workers()[0], 60)
        with mock.patch.object(gp.os, "sched_getaffinity", return_value={0}, create=True):
            self.assertEqual(self.workers()[0], 1)

    def test_environment_override_must_be_a_positive_integer(self):
        self.assertEqual(self.workers({"ABACUS_GRAPH_WORKERS": "3"})[0], 3)
        for bad in ("0", "-2", "x", "2.5", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.workers({"ABACUS_GRAPH_WORKERS": bad})

    def test_memory_cap_is_printed_and_applies_to_an_explicit_value(self):
        with tempfile.TemporaryDirectory() as directory:
            meminfo = write(directory, "meminfo", f"MemAvailable: {20 * 2**20} kB\n")
            expected = (20 * 2**30 - gp.HEADROOM_BYTES) // gp.GRAPH_TASK_PEAK_BYTES
            self.assertGreaterEqual(expected, 1)
            value, text = self.workers({"ABACUS_GRAPH_WORKERS": "100000"}, str(meminfo))
            self.assertEqual(value, expected)
            self.assertIn(f"graph_workers capped 100000->{expected} by RAM", text)
            value, text = self.workers({"ABACUS_GRAPH_WORKERS": "1"}, str(meminfo))
            self.assertEqual((value, text), (1, ""))

    def test_container_limit_is_the_smaller_of_cgroup_headroom_and_meminfo(self):
        with tempfile.TemporaryDirectory() as directory:
            meminfo = write(directory, "meminfo", f"MemAvailable: {512 * 2**20} kB\n")
            room = gp.HEADROOM_BYTES + 5 * gp.GRAPH_TASK_PEAK_BYTES
            write(directory, "memory.max", str(room + 1000) + "\n")
            write(directory, "memory.current", "1000\n")
            value, _text = self.workers({"ABACUS_GRAPH_WORKERS": "100000"}, str(meminfo), directory)
            self.assertEqual(value, 5)
            write(directory, "memory.max", "max\n")      # no limit: meminfo is the only bound
            value, _text = self.workers({"ABACUS_GRAPH_WORKERS": "100000"}, str(meminfo), directory)
            self.assertEqual(value, (512 * 2**30 - gp.HEADROOM_BYTES) // gp.GRAPH_TASK_PEAK_BYTES)

    def test_memory_cap_never_goes_below_one(self):
        with tempfile.TemporaryDirectory() as directory:
            meminfo = write(directory, "meminfo", "MemAvailable: 1024 kB\n")
            self.assertEqual(self.workers({"ABACUS_GRAPH_WORKERS": "8"}, str(meminfo))[0], 1)

    def fit_workers(self, environ=None, meminfo=None, cgroup=None):
        with tempfile.TemporaryDirectory() as empty:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                value = gp.fit_workers(
                    environ or {}, meminfo or str(Path(empty) / "no-meminfo"), cgroup or str(Path(empty) / "no-cgroup"))
        return value, out.getvalue()

    def test_fit_workers_default_to_six_but_never_above_the_usable_cpus(self):
        with mock.patch.object(gp.os, "sched_getaffinity", return_value=set(range(61)), create=True):
            self.assertEqual(self.fit_workers()[0], 6)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(gp.os, "sched_getaffinity", return_value=set(range(8)), create=True):
            write(directory, "cpu.max", "200000 100000\n")                       # a container limited to 2 CPUs
            self.assertEqual(self.fit_workers(cgroup=directory)[0], 2)

    def test_fit_workers_read_abacus_6a_workers_and_refuse_a_bad_value(self):
        self.assertEqual(self.fit_workers({"ABACUS_6A_WORKERS": "3"})[0], 3)
        for bad in ("0", "-1", "x", ""):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "ABACUS_6A_WORKERS"):
                self.fit_workers({"ABACUS_6A_WORKERS": bad})

    def test_fit_workers_are_capped_by_ram_at_a_fit_workers_own_budget_and_say_so(self):
        with tempfile.TemporaryDirectory() as directory:
            meminfo = write(directory, "meminfo", f"MemAvailable: {10 * 2**20} kB\n")
            expected = (10 * 2**30 - gp.HEADROOM_BYTES) // gp.FIT_WORKER_BYTES
            self.assertGreater(gp.FIT_WORKER_BYTES, gp.GRAPH_TASK_PEAK_BYTES)
            value, text = self.fit_workers({"ABACUS_6A_WORKERS": "100"}, str(meminfo))
            self.assertEqual(value, expected)
            self.assertIn(f"fit_workers capped 100->{expected} by RAM", text)

    def test_pass2_plan_runs_the_folds_reversed_at_a_different_worker_count(self):
        self.assertEqual(gp.pass2_plan(5, 60), ([4, 3, 2, 1, 0], 30))
        for workers in (2, 3, 9, 60):
            self.assertNotEqual(gp.pass2_plan(4, workers)[1], workers)
        self.assertEqual(gp.pass2_plan(4, 1)[1], 1)


def pools(_item):
    return [pool["num_threads"] for pool in threadpool_info()]


def stop_on_two_and_four(item):
    if item in (2, 4):
        raise AssertionError(f"STOP at {item}")
    return item


class ParallelMapTests(unittest.TestCase):
    def test_workers_one_and_three_return_the_same_list_in_input_order(self):
        items = list(range(9))
        self.assertEqual(gp.parallel_map(lambda x: x * x, items, 1), [x * x for x in items])
        self.assertEqual(gp.parallel_map(lambda x: x * x, items, 3), [x * x for x in items])

    def test_the_first_failure_in_input_order_is_the_one_raised(self):
        for workers in (1, 3):
            with self.subTest(workers=workers), self.assertRaisesRegex(AssertionError, "STOP at 2"):
                gp.parallel_map(stop_on_two_and_four, range(6), workers)

    def test_parent_is_not_single_threaded_after_a_call_that_ran_in_process(self):
        with threadpool_limits(2):
            before = max(pools(None))
            gp.parallel_map(pools, range(2), 1)
            self.assertEqual(max(pools(None)), before)

    def test_every_task_runs_with_one_thread_per_pool(self):
        with threadpool_limits(2):
            if max(pools(None)) < 2:
                self.skipTest("this machine cannot run a pool with 2 threads")
            for workers in (1, 3):
                seen_by_task = gp.parallel_map(pools, range(3), workers)
                self.assertEqual(len(seen_by_task), 3)
                for seen in seen_by_task:
                    self.assertEqual(set(seen), {1}, workers)

    def test_assert_single_thread_rejects_a_multithreaded_pool(self):
        with threadpool_limits(2):
            if max(pools(None)) < 2:
                self.skipTest("this machine cannot run a pool with 2 threads")
            with self.assertRaises(AssertionError):
                gp.assert_single_thread()
        with threadpool_limits(1):
            gp.assert_single_thread()


class KeyAndRefTests(unittest.TestCase):
    def test_key_recorder_accepts_every_key_and_records_it_as_plain_ints(self):
        recorder = gp.KeyRecorder()
        self.assertIn((3, 4), recorder)
        self.assertEqual(len(recorder[(np.int64(3), 4)]), 1)
        recorder[(7, 2)]
        self.assertEqual(recorder.keys, {(3, 4), (7, 2)})
        self.assertTrue(all(type(part) is int for key in recorder.keys for part in key))

    def test_build_makes_each_missing_key_in_workers_equal_to_the_in_process_value(self):
        keys = [(30, 4), (10, 2), (20, 3)]
        for workers in (1, 3):
            refs = gp.build_fixedb_refs(keys, fake_reference, workers, {})
            self.assertIsInstance(refs, gp.FrozenRefs)
            self.assertEqual(list(refs), sorted(keys))
            for key in keys:
                self.assertTrue(np.array_equal(refs[key], fake_reference(*key)))

    def test_build_keeps_existing_keys_and_rebuilds_only_the_ones_to_verify(self):
        good = fake_reference(5, 2)
        wrong = good + 1.0
        refs = gp.build_fixedb_refs([(9, 3)], fake_reference, 2, {(5, 2): good, (6, 2): wrong})
        self.assertEqual(list(refs), [(5, 2), (6, 2), (9, 3)])
        self.assertTrue(np.array_equal(refs[(6, 2)], wrong))        # not rebuilt, so not compared
        gp.build_fixedb_refs([], fake_reference, 2, {(5, 2): good}, verify=[(5, 2)])
        with self.assertRaisesRegex(AssertionError, r"STOP-312-FIXEDB.*\(6, 2\)"):
            gp.build_fixedb_refs([], fake_reference, 2, {(6, 2): wrong}, verify=[(6, 2)])

    def test_copies_and_pickles_keep_every_reference_and_stay_frozen(self):
        refs = gp.build_fixedb_refs([(9, 3), (4, 2)], fake_reference, 1, {})
        for clone in (copy.copy(refs), copy.deepcopy(refs), pickle.loads(pickle.dumps(refs))):
            self.assertIsInstance(clone, gp.FrozenRefs)
            self.assertEqual(list(clone), list(refs))
            self.assertTrue(all(np.array_equal(clone[key], refs[key]) for key in refs))
            with self.assertRaisesRegex(KeyError, r"\(1, 1\) not precomputed"):
                clone[(1, 1)] = fake_reference(1, 1)

    def test_get_of_a_missing_key_raises_instead_of_returning_none(self):
        refs = gp.build_fixedb_refs([(9, 3)], fake_reference, 1, {})
        self.assertTrue(np.array_equal(refs.get((9, 3)), fake_reference(9, 3)))
        with self.assertRaisesRegex(KeyError, r"\(8, 8\) not precomputed"):
            refs.get((8, 8))

    def test_a_missing_key_raises_at_once_and_a_set_raises(self):
        refs = gp.build_fixedb_refs([(9, 3)], fake_reference, 1, {})
        made = []

        def fixedb_pvalue_like(key):
            if key not in refs:                      # what the notebook's fixedb_pvalue does
                made.append(key)
                refs[key] = fake_reference(*key)
            return refs[key]

        with self.assertRaisesRegex(KeyError, r"\(40, 4\)"):
            fixedb_pvalue_like((40, 4))
        self.assertEqual(made, [])
        with self.assertRaises(KeyError):
            refs[(1, 1)] = fake_reference(1, 1)
        self.assertTrue(np.array_equal(fixedb_pvalue_like((9, 3)), fake_reference(9, 3)))


class DigestTests(unittest.TestCase):
    def test_fixedb_digest_ignores_insertion_order_and_numpy_ints_and_sees_one_ulp(self):
        a, b = fake_reference(5, 2), fake_reference(6, 3)
        base = gp.fixedb_digest({(5, 2): a, (6, 3): b})
        self.assertEqual(gp.fixedb_digest({(6, 3): b, (5, 2): a}), base)
        self.assertEqual(gp.fixedb_digest({(np.int64(5), 2): a, (6, 3): b}), base)
        nudged = a.copy()
        nudged[3] = np.nextafter(nudged[3], np.inf)
        self.assertNotEqual(gp.fixedb_digest({(5, 2): nudged, (6, 3): b}), base)
        self.assertNotEqual(gp.fixedb_digest({(5, 3): a, (6, 3): b}), base)

    def test_tables_digest_ignores_key_order_and_sees_one_ulp_in_a_primary_p(self):
        base = gp.tables_digest({(3, 6): make_table(), (0, 1): make_table()})
        self.assertEqual(gp.tables_digest({(0, 1): make_table(), (3, 6): make_table()}), base)
        self.assertEqual(gp.tables_digest({(np.int64(0), 1): make_table(), (3, 6): make_table()}), base)
        self.assertNotEqual(gp.tables_digest({(3, 6): make_table(np.nextafter(0.01, 1.0)), (0, 1): make_table()}), base)

    def test_tables_digest_sees_a_change_in_every_column(self):
        base = gp.tables_digest({(3, 6): make_table()})
        for column in gp.TABLE_COLUMNS:
            with self.subTest(column=column):
                table = make_table()
                value = table.at[0, column]
                if isinstance(value, str):
                    table.at[0, column] = value + "x"
                elif column in ("fold_id", "h", "n_obs", "df_resid"):
                    table[column] = table[column].astype(float)
                    table.at[0, column] = float(value) + 1.0
                else:
                    table.at[0, column] = float(np.nextafter(value, np.inf))
                self.assertNotEqual(gp.tables_digest({(3, 6): table}), base)

    def test_tables_digest_refuses_a_table_with_other_columns(self):
        table = make_table()
        with self.assertRaises(ValueError):
            gp.tables_digest({(3, 6): table.assign(extra=1.0)})
        with self.assertRaises(ValueError):
            gp.tables_digest({(3, 6): table.drop(columns=["p_ols"])})


class EnvironmentRecordTests(unittest.TestCase):
    def test_record_names_the_libraries_the_threads_and_the_machine(self):
        record = gp.environment_record()
        json.dumps(record)
        for field in ("python", "numpy", "scipy", "statsmodels", "pandas", "machine", "thread_env", "cpu_max",
                      "usable_cpus", "pools"):
            self.assertIn(field, record)
        self.assertTrue(record["pools"])
        for pool in record["pools"]:
            for field in ("internal_api", "architecture", "version", "filepath", "num_threads"):
                self.assertIn(field, pool)
        self.assertEqual(set(record["thread_env"]), {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"})
        self.assertEqual(record["numpy"], np.__version__)


DEFS_341 = (
    "# 3.4.2-defs lead-lag Spearman, fallback, final graph and diagnostics",
    "# 3.4.1-defs synthetic validation, edge leakage, digest and edge cache",
)
NODES = ["CPIAUCNS", "A", "B", "C", "D", "E"]
OVERLAP = [("C", "E")]
HORIZONS = (1, 6)
N_FOLDS = 3
RECORDED_EDGES_DIGEST = "ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353"


def cell_source(marker):
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    found = ["".join(c["source"]) for c in document["cells"] if c["cell_type"] == "code"
             and "".join(c["source"]).startswith(marker)]
    assert len(found) == 1, marker
    return found[0]


def make_events():
    rng = np.random.default_rng(7)
    ends = pd.date_range("1990-01-31", periods=129, freq="ME")
    growth = {name: rng.normal(0.002, 0.01, len(ends)) for name in NODES}
    growth["B"] = 0.9 * np.roll(growth["A"], 1) + rng.normal(0.0, 0.004, len(ends))
    events = {}
    for name in NODES:
        events[name] = pd.DataFrame({
            "period_end": pd.PeriodIndex(ends, freq="M"),
            "value": np.exp(np.cumsum(growth[name])),
            "known_at": ends + pd.Timedelta(days=10),
        })
    return ends, events


def stub_history(events, asof, policies, first_vintages, fallback=True):
    columns = {}
    for name, frame in events.items():
        columns[name] = frame.loc[pd.to_datetime(frame["known_at"]) <= asof].set_index("period_end")["value"]
    flags = pd.DataFrame({"series": NODES, "vintage_proxy": [name == "D" for name in NODES]})
    return pd.DataFrame(columns).sort_index(), flags


def leaky_history(events, asof, policies, first_vintages, fallback=True):
    """Rescales the history by a function of events not yet known: the leak E-LEAK exists to catch."""
    hist, flags = stub_history(events, asof, policies, first_vintages, fallback)
    future = float(events["A"].loc[pd.to_datetime(events["A"]["known_at"]) > asof, "value"].sum())
    hist["A"] = hist["A"] * np.linspace(1.0, 1.0 + 0.05 * np.tanh(future), len(hist))
    return hist, flags


def make_ns():
    ns = load_notebook_defs(DEFS_341)
    ns["FIXEDB_DRAWS"], ns["FIXEDB_CHUNK"] = 2000, 1000
    ns["HORIZONS"] = HORIZONS
    ends, events = make_events()
    ns.update(
        monthly_history_asof=stub_history, represent_levels=lambda hist, policies: np.log(hist),
        month_ends=ends, t311_events_by_series=events,
        t311_policies=None, t311_first_vintages=None, t311_flags={name: "levels" for name in NODES},
        t312_nodes=NODES, t312_overlap=OVERLAP,
        t312_folds={h: ns["rolling_folds_for_horizon"](ends, h) for h in HORIZONS},
    )
    fd_level = events["CPIAUCNS"].set_index("period_end")["value"].astype(float)
    ns["t312_fd_level"] = fd_level
    frames = {}
    for h in HORIZONS:
        origins = [p for p in fd_level.index if np.isfinite(ns["t312_cpi_formula"](fd_level, p, h))]
        frames[h] = pd.DataFrame({
            "origin": [p.to_timestamp() for p in origins],
            "target_value": [ns["t312_cpi_formula"](fd_level, p, h) for p in origins],
        })
    ns["cpi_pi_target_frames"] = frames
    assert len(ns["t312_folds"][1]) == N_FOLDS
    return ns


def run_pass_one(ns, workers):
    """The notebook's 3.1.2 stages on the fixture: inputs, discovery, fixed-b build, families."""
    inputs = gp.parallel_map(ns["t312_fold_inputs"], range(N_FOLDS), workers)
    ns["t312_z_by_fold"] = {i: item[0] for i, item in enumerate(inputs)}
    ns["t312_d_by_fold"] = {i: item[1] for i, item in enumerate(inputs)}
    order = [(f, h) for f in range(N_FOLDS) for h in HORIZONS]
    found = gp.parallel_map(ns["t312_family_keys"], order, workers)
    ns["FIXEDB_REF"] = gp.build_fixedb_refs(set().union(*found), ns["fixedb_reference"], workers, {})
    results = dict(zip(order, gp.parallel_map(ns["t312_family"], order, workers), strict=True))
    return inputs, results


def edges_of(ns, results, inputs):
    out = {}
    for fold_id in range(N_FOLDS):
        families = ({h: results[(fold_id, h)] for h in HORIZONS}, inputs[fold_id][0], inputs[fold_id][2])
        for h, item in ns["fold_graphs"](families, fold_id, ns["t312_folds"]).items():
            out[(fold_id, h)] = (item["edgeset"], item["record"])
    return out


class NotebookParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = make_ns()
        cls.inputs1, cls.results1 = run_pass_one(cls.ns, 1)
        cls.refs1 = cls.ns["FIXEDB_REF"]
        cls.inputs3, cls.results3 = run_pass_one(cls.ns, 3)
        cls.refs3 = cls.ns["FIXEDB_REF"]
        cls.ns["GRANGER_RESULTS"] = cls.results3                     # the first build the leak stage reuses
        cls.ns["FINAL_EDGES"] = edges_of(cls.ns, cls.results3, cls.inputs3)
        cls.ns["t312_proxy_by_fold"] = {i: item[2] for i, item in enumerate(cls.inputs3)}

    def setUp(self):
        self.ns["FIXEDB_REF"] = self.refs3

    def quiet(self, fn, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args)

    def test_workers_one_and_three_give_identical_inputs_tables_and_digests(self):
        ns = self.ns
        for left, right in zip(self.inputs1, self.inputs3, strict=True):
            pd.testing.assert_frame_equal(left[0], right[0], check_exact=True)
            pd.testing.assert_frame_equal(left[1], right[1], check_exact=True)
            self.assertEqual(left[2:], right[2:])
        self.assertEqual(list(self.results1), list(self.results3))
        for key in self.results1:
            pd.testing.assert_frame_equal(self.results1[key], self.results3[key], check_exact=True)
        self.assertEqual(gp.tables_digest(self.results1), gp.tables_digest(self.results3))
        self.assertEqual(gp.fixedb_digest(self.refs1), gp.fixedb_digest(self.refs3))
        edges1, edges3 = edges_of(ns, self.results1, self.inputs1), edges_of(ns, self.results3, self.inputs3)
        self.assertEqual(ns["edges_digest"](edges1), ns["edges_digest"](edges3))
        self.assertTrue(any(len(es.edges) for es, _record in edges3.values()), "the fixture finds no edge at all")

    def test_forked_build_equals_the_original_serial_loop_with_a_plain_dict(self):
        ns = self.ns
        cache = {}
        for (fold_id, h), parallel in self.results3.items():
            serial = ns["run_granger_family"](
                self.inputs3[fold_id][1], self.inputs3[fold_id][0], ns["t312_folds"][h][fold_id], h,
                NODES, OVERLAP, cache)
            pd.testing.assert_frame_equal(serial, parallel, check_exact=True)
        self.assertEqual(set(cache), set(self.refs3))        # discovery found exactly the keys serial code builds
        self.assertEqual(gp.fixedb_digest(cache), gp.fixedb_digest(self.refs3))
        self.assertTrue(all(np.array_equal(cache[key], self.refs3[key]) for key in cache))

    def test_a_missing_fixed_b_key_raises_in_a_worker_naming_the_key(self):
        ns = self.ns
        dropped = sorted(self.refs3)[-1]
        ns["FIXEDB_REF"] = gp.build_fixedb_refs(set(self.refs3) - {dropped}, ns["fixedb_reference"], 2, {})
        keys = [(f, h) for f in range(N_FOLDS) for h in HORIZONS]
        with self.assertRaisesRegex(KeyError, r"fixed-b key \(%d, %d\)" % dropped):
            gp.parallel_map(ns["t312_family"], keys, 2)

    def test_pin_check_passes_on_the_pinned_quantiles_and_stops_on_a_changed_one(self):
        ns = self.ns
        key = (30, 3)
        ref = ns["fixedb_reference"](*key)
        ns["FIXEDB_PINNED_QUANTILES"] = {key: tuple(
            float(ref[int(np.ceil(q * ns["FIXEDB_DRAWS"])) - 1]) for q in (0.95, 0.99, 0.999))}
        ns["assert_fixedb_pins"]({key: ref})
        with self.assertRaisesRegex(AssertionError, "STOP-312-FIXEDB"):
            ns["assert_fixedb_pins"]({key: ref + 1e-6})

    def test_cpi_stop_comes_from_the_fold_that_fails_and_names_it(self):
        ns = self.ns
        saved = ns["cpi_pi_target_frames"]
        bumped = {}
        for h, frame in saved.items():
            frame = frame.copy()
            late = frame["origin"] >= pd.Timestamp("2000-03-01")     # only fold 2's as-of history reaches these
            frame.loc[late, "target_value"] += 0.5
            bumped[h] = frame
        ns["cpi_pi_target_frames"] = bumped
        try:
            for workers in (1, 3):
                with self.subTest(workers=workers), self.assertRaisesRegex(AssertionError, "STOP-312-CPI unexplained fold 2 "):
                    gp.parallel_map(ns["t312_fold_inputs"], range(N_FOLDS), workers)
        finally:
            ns["cpi_pi_target_frames"] = saved

    def test_fold_inputs_report_the_cpi_comparison_and_the_proxy_series(self):
        _z, _d, proxy, lines, compared = self.inputs3[0]
        self.assertEqual(proxy, {"D"})
        self.assertEqual(len(lines), len(HORIZONS))
        self.assertTrue(lines[0].startswith("t312_cpi fold 0 h 1 compared "))
        self.assertTrue(all(compared[h] > 0 for h in HORIZONS))

    def test_leak_fold_returns_the_proxy_and_stops_on_a_history_leak(self):
        ns = self.ns
        self.assertEqual(ns["t341_leak_fold"](1), ["D"])
        real = ns["run_granger_family"]

        def leaky(d, z, fold, h, nodes, overlap, ref_cache, cpi_id="CPIAUCNS"):
            table = real(d, z, fold, h, nodes, overlap, ref_cache, cpi_id)
            table["stat"] = table["stat"] + float(d["A"].iloc[-1])       # reads the last row, past every bound
            return table

        ns["run_granger_family"] = leaky
        try:
            with self.assertRaisesRegex(AssertionError, r"STOP-341-LEAK history fold 1 h 1"):
                gp.parallel_map(ns["t341_leak_fold"], range(N_FOLDS)[1:], 2)
        finally:
            ns["run_granger_family"] = real

    def test_discovery_skips_the_h1_families_the_wild_bootstrap_tests(self):
        ns = self.ns
        real = ns["t312_family"]

        def refuse(key, ref_cache=None):
            raise AssertionError(f"discovery ran family {key}")

        ns["t312_family"] = refuse
        try:
            self.assertEqual(ns["t312_family_keys"]((0, 1)), set())
            with self.assertRaisesRegex(AssertionError, r"discovery ran family \(0, 3\)"):
                ns["t312_family_keys"]((0, 3))
        finally:
            ns["t312_family"] = real

    def test_synthetic_pairs_use_the_wild_bootstrap_at_h1_and_fixed_b_above(self):
        ns = self.ns
        rng = np.random.default_rng(5)
        y, x = ns["ar1"](rng, 120, 0.5), ns["ar1"](rng, 120, 0.5)
        p1 = ns["synthetic_pair_pvalues"](y, x, 1, gp.FrozenRefs())[0]     # any fixed-b read would raise
        self.assertEqual(p1, ns["synthetic_pair_pvalues"](y, x, 1, gp.FrozenRefs())[0])
        draws = wb.WILD_B if p1 >= wb.WILD_EXTEND_BELOW else wb.WILD_B_EXTENDED
        self.assertAlmostEqual(p1 * (draws + 1), round(p1 * (draws + 1)))   # on the bootstrap's grid
        recorder = gp.KeyRecorder()
        ns["synthetic_pair_pvalues"](y, x, 6, recorder)
        self.assertTrue(recorder.keys)

    def test_leak_fold_reuses_the_first_build_as_its_base(self):
        ns = self.ns
        real = ns["run_granger_family"]
        calls = []

        def counted(*args, **kwargs):
            calls.append(args[3])
            return real(*args, **kwargs)

        ns["run_granger_family"] = counted
        try:
            ns["t341_leak_fold"](1)
        finally:
            ns["run_granger_family"] = real
        self.assertEqual(sorted(calls), sorted(list(HORIZONS) * 2))     # the perturbed history and events builds only

    def test_leak_fold_stops_on_an_events_leak(self):
        ns = self.ns
        saved = {name: ns[name] for name in ("GRANGER_RESULTS", "FINAL_EDGES")}
        ns["monthly_history_asof"] = leaky_history
        try:
            # The first build reads the same leaky history, so only the events perturbation can differ.
            first = ns["build_fold_graphs"](ns["t311_events_by_series"], 1, ns["t312_folds"])
            ns["GRANGER_RESULTS"] = {**saved["GRANGER_RESULTS"], **{(1, h): first[h]["results"] for h in HORIZONS}}
            ns["FINAL_EDGES"] = {
                **saved["FINAL_EDGES"], **{(1, h): (first[h]["edgeset"], first[h]["record"]) for h in HORIZONS},
            }
            with self.assertRaisesRegex(AssertionError, r"STOP-341-LEAK events fold 1 h \d"):
                ns["t341_leak_fold"](1)
        finally:
            ns["monthly_history_asof"] = stub_history
            ns.update(saved)

    def test_a_missing_key_in_the_leak_stage_is_a_leak_stop_naming_the_key(self):
        ns = self.ns
        ns["FIXEDB_REF"] = gp.FrozenRefs()
        with self.assertRaisesRegex(AssertionError, r"STOP-341-LEAK history fold 1 h \d+: fixed-b key \(\d+, \d+\) not precomputed"):
            ns["t341_leak_fold"](1)

    def second_pass(self, workers=6):
        ids, w2 = gp.pass2_plan(N_FOLDS, workers)
        return self.ns["t341_second_build"](ids, w2)

    def test_second_build_reversed_at_other_workers_equals_the_first_on_both_digests(self):
        ns = self.ns
        edges1 = edges_of(ns, self.results3, self.inputs3)
        edges2, tables2 = self.second_pass(3)
        self.assertEqual(ns["edges_digest"](edges1), ns["edges_digest"](edges2))
        self.assertEqual(gp.tables_digest(self.results3), gp.tables_digest(tables2))
        self.quiet(ns["t341_assert_same_build"], edges1, self.results3, edges2, tables2)

    def tampered(self, mutate):
        ns = self.ns
        results = {key: table.copy() for key, table in self.results3.items()}
        mutate(results)
        return results, edges_of(ns, results, self.inputs3)

    def test_a_p_value_moved_across_the_bh_line_fails_both_digests_and_the_comparison(self):
        ns = self.ns
        edges2, tables2 = self.second_pass()

        def across(results):
            table = results[(1, 6)]
            tested = table.index[table["status"] == "tested"]
            p = table.loc[tested, "p_raw"].to_numpy(dtype=float)
            reject, _adjusted = ns["bh_select"](p)
            smallest = int(np.argmin(p))
            table.at[tested[smallest], "p_raw"] = 1.0 if reject[smallest] else 1e-12

        results, edges = self.tampered(across)
        self.assertNotEqual(ns["edges_digest"](edges), ns["edges_digest"](edges2))
        self.assertNotEqual(gp.tables_digest(results), gp.tables_digest(tables2))
        with self.assertRaisesRegex(AssertionError, "STOP-341-DET digests differ"):
            self.quiet(ns["t341_assert_same_build"], edges, results, edges2, tables2)

    def test_one_ulp_in_a_p_value_away_from_the_cutoff_moves_only_the_tables_digest(self):
        ns = self.ns
        edges2, tables2 = self.second_pass()

        def one_ulp(results):
            table = results[(1, 6)]
            tested = table.index[table["status"] == "tested"]
            largest = tested[int(np.argmax(table.loc[tested, "p_raw"].to_numpy(dtype=float)))]
            table.at[largest, "p_raw"] = float(np.nextafter(table.at[largest, "p_raw"], 0.0))

        results, edges = self.tampered(one_ulp)
        self.assertEqual(ns["edges_digest"](edges), ns["edges_digest"](edges2))
        self.assertNotEqual(gp.tables_digest(results), gp.tables_digest(tables2))
        with self.assertRaisesRegex(AssertionError, "STOP-341-DET tables_digest differs"):
            self.quiet(ns["t341_assert_same_build"], edges, results, edges2, tables2)

    def test_second_build_stops_with_a_determinism_stop_on_a_missing_key(self):
        ns = self.ns
        ns["FIXEDB_REF"] = gp.FrozenRefs()
        with self.assertRaisesRegex(AssertionError, r"STOP-341-DET second build: fixed-b key"):
            ns["t341_second_build"]([2, 1, 0], 2)

    def test_the_in_process_control_passes_and_catches_a_one_ulp_difference(self):
        ns = self.ns
        ns["t341_serial_control"](self.results3, (0, 1, 2))
        results = {key: table.copy() for key, table in self.results3.items()}
        table = results[(2, 6)]
        row = table.index[table["status"] == "tested"][0]
        table.at[row, "p_ols"] = float(np.nextafter(table.at[row, "p_ols"], 2.0))
        with self.assertRaisesRegex(AssertionError, "STOP-341-DET in-process rebuild"):
            ns["t341_serial_control"](results, (0, 1, 2))

    def with_full_horizons(self):
        self.ns["HORIZONS"] = (1, 3, 6, 12)           # the synthetic stage runs the registered ladder
        self.addCleanup(self.ns.__setitem__, "HORIZONS", HORIZONS)

    def test_synthetic_discovery_covers_every_trial_kind_and_chunks_are_worker_independent(self):
        ns = self.ns
        self.with_full_horizons()
        refs = gp.build_fixedb_refs(ns["synthetic_keys"](), ns["fixedb_reference"], 1, {})
        self.assertEqual({L for _n, L in refs}, {4, 5, 11})            # h = 3, 6, 12 each have a bandwidth
        ns["FIXEDB_REF"] = refs
        tasks = [("recovery", 6, 0, 3), ("null", 3, 0, 3), ("null", 6, 0, 3), ("null", 12, 0, 3),
                 ("null", 1, 0, 3), ("economy", 1, 0, 2), ("fdp", 0, 0, 3)]
        serial = gp.parallel_map(ns["synthetic_chunk"], tasks, 1)
        self.assertEqual(serial, gp.parallel_map(ns["synthetic_chunk"], tasks, 3))
        self.assertEqual(serial[0], [ns["recovery_trial"](seed, 6, refs) for seed in range(3)])
        self.assertEqual(serial[6], [ns["bh_fdp_trial"](seed) for seed in range(3)])

    def test_synthetic_tasks_cover_the_registered_seed_counts_in_seed_order(self):
        ns = self.ns
        self.with_full_horizons()
        tasks = ns["synthetic_tasks"]()
        outputs = [list(range(lo, hi)) for _kind, _h, lo, hi in tasks]
        trials = ns["synthetic_trials"](tasks, outputs)
        self.assertEqual(sorted(trials), sorted(
            [("recovery", 1), ("recovery", 6), ("fdp", 0), ("economy", 1)] + [("null", h) for h in (1, 3, 6, 12)]))
        self.assertEqual(trials[("recovery", 6)], list(range(100)))
        self.assertEqual(trials[("fdp", 0)], list(range(200)))
        self.assertEqual(trials[("economy", 1)], list(range(100)))
        for h in (1, 3, 6, 12):
            self.assertEqual(trials[("null", h)], list(range(2000)))
        with self.assertRaises(ValueError):
            ns["synthetic_trials"](tasks, outputs[1:])


class NotebookCellTests(unittest.TestCase):
    def test_pass_two_is_the_reversed_plan_at_the_planned_worker_count(self):
        cell = cell_source("# 3.4.1-exec")
        self.assertIn("t341_pass2_ids, t341_pass2_workers = pass2_plan(len(FOLD_ASOF), GRAPH_WORKERS)", cell)
        self.assertIn('print(f"t341_pass2 order=reversed workers={t341_pass2_workers}")', cell)
        self.assertIn("t341_second_build(t341_pass2_ids, t341_pass2_workers)", cell)
        self.assertIn("t341_assert_same_build(FINAL_EDGES, GRANGER_RESULTS, t341_second, t341_second_tables)", cell)

    def test_the_pinned_edges_digest_is_unchanged_and_still_asserted(self):
        cell = cell_source("# 3.4.1-exec")
        self.assertIn(f'EDGES_DIGEST = "{RECORDED_EDGES_DIGEST}"', cell)
        self.assertIn("assert edges_digest(FINAL_EDGES) == EDGES_DIGEST", cell)

    def test_the_stage_pins_one_thread_in_the_parent_before_any_fan_out_and_joins_its_pool(self):
        first = cell_source("# 3.1.2-exec")
        self.assertLess(first.index("threadpool_limits(1)"), first.index("parallel_map("))
        self.assertLess(first.index("assert_single_thread()"), first.index("parallel_map("))
        last = cell_source("# 3.4.1-exec")
        self.assertIn("assert not multiprocessing.active_children()", last)
        self.assertIn("t312_threads.restore_original_limits()", last)
        self.assertLess(last.index("assert not multiprocessing.active_children()"),
                        last.index("t312_threads.restore_original_limits()"))

    def test_the_pins_are_checked_again_after_the_build_and_the_assembly_cannot_truncate(self):
        cell = cell_source("# 3.1.2-exec")
        self.assertEqual(cell.count("assert_fixedb_pins(FIXEDB_REF)"), 2)
        self.assertIn("zip(t312_family_order, parallel_map(t312_family, t312_family_order, GRAPH_WORKERS), strict=True)", cell)
        self.assertIn("verify=FIXEDB_PINNED_QUANTILES", cell)

    def test_the_digests_and_the_environment_are_printed_beside_the_edges_digest(self):
        cell = cell_source("# 3.4.1-exec")
        for needle in ('print("FIXEDB_DIGEST", FIXEDB_DIGEST)', 'print("TABLES_DIGEST", TABLES_DIGEST)',
                       'print("environment_record", json.dumps(environment_record(), sort_keys=True))'):
            self.assertIn(needle, cell)

    def test_the_6a_exe_cell_sizes_its_workers_by_ram_and_restores_its_pins_even_on_failure(self):   # #215 review
        cell = cell_source("# 6a.EXE-run")
        self.assertIn("T6A_WORKERS = fit_workers()", cell)
        run = cell.index("run_matrix(t6a_batch")
        self.assertLess(cell.index("try:", cell.index("torch.set_num_threads(1)")), run)
        restore = cell.index("torch.use_deterministic_algorithms(t6a_deterministic)")
        self.assertLess(cell.rindex("finally:", 0, restore), restore)
        self.assertGreater(cell.rindex("finally:", 0, restore), run)

    def test_the_heavy_run_forks_at_least_two_workers_and_uses_every_usable_cpu(self):
        text = (Path(__file__).resolve().parents[1] / "heavy" / "test_notebook_full_run.py").read_text()
        self.assertIn('workers = max(2, len(os.sched_getaffinity(0))', text)
        self.assertIn('"ABACUS_GRAPH_WORKERS": str(workers)', text)

    def test_the_stage_is_timed_per_fan_out(self):
        text = cell_source("# 3.1.2-exec") + cell_source("# 3.4.1-exec") + cell_source("# inv911-run")
        for stage in ("asof", "discovery", "fixedb", "families", "synthetic", "leak", "pass2", "inv911"):
            self.assertIn(f'graph_wall("{stage}"', text)

    def test_graph_wall_prints_the_stage_and_returns_a_later_clock(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            clock = gp.graph_wall("asof", 0.0)
        self.assertRegex(out.getvalue(), r"^graph_wall stage=asof seconds=\d+\.\d\n$")
        self.assertGreater(clock, 0.0)


if __name__ == "__main__":
    unittest.main()
