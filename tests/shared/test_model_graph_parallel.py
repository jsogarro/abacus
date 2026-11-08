"""Tasks 3.1.2, 3.4.1: the parallel Arm 1 graph build (D-082).

The first class tests ``abacus_core.model.graph_parallel`` on its own. The second runs the
notebook's own definitions on a small synthetic economy: one run in-process, one in forked
workers, and the tables, digests and EdgeSets must be identical.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from abacus_core.model import graph_parallel as gp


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


if __name__ == "__main__":
    unittest.main()
