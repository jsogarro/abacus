"""Tests for M3: ABACUS_6A_SENTINEL mode, v2_launch.sentinel_jobs/run_v2_sentinel, and job_records compare."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from abacus_core.model.fold_fit import (
    V2_APPROVED_DROPOUTS,
    V2_APPROVED_EPOCHS,
    V2_APPROVED_LAGS,
    V2_APPROVED_LEARNING_RATES,
    V2_APPROVED_RGAT_LAYERS,
    V2_APPROVED_WEIGHT_DECAYS,
    V2_APPROVED_WIDTHS,
    HeadSpec,
    NeuralSpec,
)
from abacus_core.tuning import job_records, v2_launch
from abacus_core.tuning.job_records import job_identity, job_key, write_job_record
from abacus_core.tuning.protocol import Cell
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.search import ResultRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIGEST = "a" * 64
CODE_DIGEST = "b" * 64
DEVICE_CLASS = '{"device":"cpu","torch":"2.8.0"}'


def _flip_one_float64_bit(arr: np.ndarray) -> np.ndarray:
    copy = np.array(arr, dtype=np.float64, copy=True)
    bits = copy.view(np.uint64)
    bits[0] ^= np.uint64(1)
    return copy


def _sample_record_pair() -> list[tuple[str, dict[str, object], object, np.ndarray]]:
    head = HeadSpec(3, 12)
    neural = NeuralSpec(0.003, 8, 0.0, 20, network="v2", lags=3, weight_decay=0.1, rgat_layers=1)
    cell_cpi = Cell(horizon=1, supervision="cpi_only")
    cell_all = Cell(horizon=1, supervision="forecast_all")

    ckpt_job = ("checkpoints", None, "cpu", cell_cpi, "V2A-D1-R003-W01", 0, 0, head, neural, 0.0, 30, (20,))
    ckpt_id = job_identity(ckpt_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
    ckpt_key = job_key(ckpt_id)
    ckpt_rec = (
        ResultRecord(
            cell=cell_cpi,
            config_id="V2A-D1-R003-W01-E020",
            seed=0,
            folds=(0,),
            predictions=np.array([0.1, 0.2, 0.3], dtype=np.float64),
            labels=np.array([0.15, 0.25, 0.35], dtype=np.float64),
            mask=np.array([True, True, False], dtype=np.bool_),
            complete=True,
        ),
    )
    ckpt_loss = np.array([1.25, 0.75, 0.5], dtype=np.float64)

    fit_job = ("fit", None, "cpu", cell_all, "V2B-D1-L03-H08-P00-F02-G30", 0, 0, head, neural, 0.2, 30)
    fit_id = job_identity(fit_job, bundle_digest=BUNDLE_DIGEST, code_digest=CODE_DIGEST, device_class=DEVICE_CLASS)
    fit_key = job_key(fit_id)
    fit_rec = ResultRecord(
        cell=cell_all,
        config_id="V2B-D1-L03-H08-P00-F02-G30",
        seed=0,
        folds=(0,),
        predictions=np.array([0.4, 0.5, 0.6], dtype=np.float64),
        labels=np.array([0.45, 0.55, 0.65], dtype=np.float64),
        mask=np.array([True, True, True], dtype=np.bool_),
        complete=True,
    )
    fit_loss = np.array([2.0, 1.5, 1.0], dtype=np.float64)

    return [
        (ckpt_key, ckpt_id, ckpt_rec, ckpt_loss),
        (fit_key, fit_id, fit_rec, fit_loss),
    ]


class SentinelSubsetTests(unittest.TestCase):
    def test_sentinel_jobs_pins_exact_deterministic_subset(self) -> None:
        provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
        first = v2_launch.sentinel_jobs(provider, device="cpu")
        second = v2_launch.sentinel_jobs(provider, device="cpu")
        self.assertEqual(first, second)

        # Pinned 9-job dev subset (D-111 proof gate (2)):
        # 4 base configs x 2 seeds (0, 1) + 1 floor-cross fit (floor 15).
        self.assertEqual(len(first), 9)
        pinned_summary = [
            (
                job[0],
                job[3].horizon,
                job[3].supervision,
                job[4],
                job[5],
                job[6],
                job[8].rgat_layers,
                job[8].shared_dropout,
                job[9],
                job[10],
            )
            for job in first
        ]
        self.assertEqual(
            pinned_summary,
            [
                ("checkpoints", 1, "cpi_only", "V2A-D1-R003-W01", 0, 0, 1, 0.0, 0.0, 30),
                ("checkpoints", 1, "cpi_only", "V2A-D1-R003-W01", 1, 0, 1, 0.0, 0.0, 30),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P01-F00-G30", 0, 0, 1, 0.1, 0.0, 30),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P01-F00-G30", 1, 0, 1, 0.1, 0.0, 30),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P00-F02-G30", 0, 0, 2, 0.0, 0.2, 30),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P00-F02-G30", 1, 0, 2, 0.0, 0.2, 30),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P01-F02-G30", 0, 0, 2, 0.1, 0.2, 30),
                ("fit", 1, "forecast_all", "V2B-D2-L06-H08-P01-F02-G30", 1, 0, 2, 0.1, 0.2, 30),
                ("fit", 1, "cpi_only", "V2B-D1-L06-H08-P00-F00-G15", 0, 0, 1, 0.0, 0.0, 15),
            ],
        )

        # Verify every D-111 axis is covered and every job key is unique and approved.
        depths = {job[8].rgat_layers for job in first}
        cases = {job[3].supervision for job in first}
        dropouts = {job[8].shared_dropout for job in first}
        floors = {job[10] for job in first}
        self.assertEqual(depths, {1, 2})
        self.assertEqual(cases, {"cpi_only", "forecast_all"})
        self.assertEqual(dropouts, {0.0, 0.1})
        self.assertEqual(floors, {15, 30})
        self.assertEqual(sum(1 for job in first if job[10] != 30), 1)

        keys = set()
        for job in first:
            neural = job[8]
            self.assertIsInstance(neural, NeuralSpec)
            self.assertEqual(neural.network, "v2")
            self.assertIn(neural.learning_rate, V2_APPROVED_LEARNING_RATES)
            self.assertIn(neural.width, V2_APPROVED_WIDTHS)
            self.assertIn(neural.shared_dropout, V2_APPROVED_DROPOUTS)
            self.assertIn(neural.epochs, V2_APPROVED_EPOCHS)
            self.assertIn(neural.lags, V2_APPROVED_LAGS)
            self.assertIn(neural.weight_decay, V2_APPROVED_WEIGHT_DECAYS)
            self.assertIn(neural.rgat_layers, V2_APPROVED_RGAT_LAYERS)
            identity = job_identity(
                job,
                bundle_digest=BUNDLE_DIGEST,
                code_digest=CODE_DIGEST,
                device_class=DEVICE_CLASS,
            )
            keys.add(job_key(identity))
        self.assertEqual(len(keys), len(first))

    def test_run_v2_sentinel_writes_to_sentinel_records_and_matches_serial_vs_spawned(self) -> None:
        script = """
import json, sys, tempfile, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
from abacus_core.tuning.bundle import load_bundle, write_bundle
from abacus_core.tuning.job_records import compare_record_dirs
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.v2_launch import run_v2_sentinel
from test_tuning_v2 import COMMIT, PROJECT_ROOT, records_for

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

provider = SyntheticProvider(horizons=(1,), folds_per_horizon=2)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    bundle_dir = root / "bundle"
    write_bundle(
        provider.canonical_inputs,
        records_for(provider.canonical_inputs),
        bundle_dir,
        code_commit=COMMIT,
        project_root=PROJECT_ROOT,
    )
    loaded = load_bundle(bundle_dir)
    run_a = root / "run-a"
    run_b = root / "run-b"
    dir_a = run_v2_sentinel(bundle=loaded, run_root=run_a, workers=1, device="cpu")
    dir_b = run_v2_sentinel(bundle=loaded, run_root=run_b, workers=2, device="cpu")
    report = compare_record_dirs(dir_a, dir_b)
    print(json.dumps({
        "dir_a": dir_a.name,
        "dir_b": dir_b.name,
        "ok": report.ok,
        "checked": report.checked,
        "heartbeat_a": (dir_a / "heartbeat.json").is_file(),
        "heartbeat_b": (dir_b / "heartbeat.json").is_file(),
    }))
"""
        done = subprocess.run(
            [sys.executable, "-c", script, json.dumps(sys.path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["dir_a"], "sentinel-records")
        self.assertEqual(out["dir_b"], "sentinel-records")
        self.assertTrue(out["ok"])
        self.assertEqual(out["checked"], 9)
        self.assertTrue(out["heartbeat_a"])
        self.assertTrue(out["heartbeat_b"])

    def test_notebook_sentinel_switch_off_leaves_matrix_and_v2_cell_unchanged(self) -> None:
        notebook = json.loads((PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb").read_text(encoding="utf-8"))
        v2_source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-v2-run")
        exe_source = next("".join(cell["source"]) for cell in notebook["cells"] if cell.get("id") == "t6a-exe-run")
        export_text = (PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.py").read_text(encoding="utf-8")

        # Export must include the switch (and regenerated parity).
        self.assertIn("ABACUS_6A_SENTINEL", v2_source)
        self.assertIn("run_v2_sentinel", v2_source)
        self.assertIn("ABACUS_6A_SENTINEL", exe_source)
        self.assertIn("ABACUS_6A_SENTINEL", export_text)
        self.assertIn("run_v2_sentinel", export_text)

        # Switch ON: v2 cell calls run_v2_sentinel ONLY, never run_v2_validation.
        sentinel_bundle = object()
        sentinel_root = Path("/tmp/fake-run-root")
        options = {"bundle": object(), "expected": object()}
        with mock.patch("abacus_core.tuning.v2_launch.run_v2_sentinel", return_value=sentinel_root / "sentinel-records") as sentinel, \
                mock.patch("abacus_core.tuning.v2_launch.run_v2_validation") as validation, \
                mock.patch("abacus_core.tuning.v2_registry.build_v2_registry", return_value="registry") as registry:
            env_on = {k: v for k, v in os.environ.items() if not k.startswith("ABACUS_6A_")}
            env_on["ABACUS_6A_SENTINEL"] = "1"
            env_on["ABACUS_6A_NETWORK"] = "v2"
            with mock.patch.dict(os.environ, env_on, clear=True):
                exec(v2_source, {"t6p_loaded": sentinel_bundle, "T6A_ROOT": sentinel_root})
            sentinel.assert_called_once_with(
                bundle=sentinel_bundle,
                run_root=sentinel_root,
                validation_options=None,
            )
            validation.assert_not_called()
            registry.assert_not_called()

            # Switch OFF: v2 cell calls run_v2_validation exactly as before; sentinel not called.
            sentinel.reset_mock()
            env_off = {k: v for k, v in os.environ.items() if not k.startswith("ABACUS_6A_")}
            env_off["ABACUS_6A_NETWORK"] = "v2"
            with mock.patch.dict(os.environ, env_off, clear=True):
                exec(v2_source, {"v2_cell_settings": {}, "v2_validation_options": options})
            sentinel.assert_not_called()
            registry.assert_called_once_with({})
            validation.assert_called_once_with("registry", **options)

        # Switch ON in 6a.EXE-run skips the full matrix even if ABACUS_6A_FULL=1.
        self.assertIn('os.environ.get("ABACUS_6A_SENTINEL") != "1"', exe_source)

        # Verify exact byte-for-byte nbconvert export parity when nbconvert is installed in the image.
        try:
            import nbformat
            from nbconvert.exporters import PythonExporter
        except ImportError:
            pass
        else:
            nb_node = nbformat.read(PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb", as_version=4)
            body, _ = PythonExporter().from_notebook_node(nb_node)
            self.assertEqual(
                body.encode("utf-8"),
                (PROJECT_ROOT / "notebook/Abacus_Unified_STGNN_FINAL.py").read_bytes(),
            )


class JobRecordCompareTests(unittest.TestCase):
    def _write_fixture_dirs(self, dir_a: Path, dir_b: Path) -> list[tuple[str, dict[str, object], object, np.ndarray]]:
        entries = _sample_record_pair()
        for key, identity, result, loss in entries:
            write_job_record(dir_a, key, identity, result, loss)
            write_job_record(dir_b, key, identity, result, loss)
        return entries

    def _run_cli(self, dir_a: Path, dir_b: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "abacus_core.tuning.job_records", "compare", str(dir_a), str(dir_b)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_compare_passes_on_identical_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            self._write_fixture_dirs(dir_a, dir_b)

            report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertTrue(report.ok)
            self.assertEqual(report.checked, 2)
            self.assertEqual(report.only_in_a, ())
            self.assertEqual(report.only_in_b, ())
            self.assertEqual(report.mismatches, ())

            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn("OK: 2", cli.stdout)

    def test_compare_fails_on_one_flipped_byte(self) -> None:
        for mode in ("prediction_bit", "train_loss_bit", "label_bit", "mask_bit", "raw_file_byte"):
            with self.subTest(mode=mode), \
                    tempfile.TemporaryDirectory() as tmp_a, \
                    tempfile.TemporaryDirectory() as tmp_b:
                dir_a, dir_b = Path(tmp_a), Path(tmp_b)
                entries = _sample_record_pair()
                for key, identity, result, loss in entries:
                    write_job_record(dir_a, key, identity, result, loss)

                # Write first entry unchanged, mutate second ("fit") entry according to mode.
                write_job_record(dir_b, *entries[0])
                fit_key, fit_id, fit_rec_obj, fit_loss = entries[1]
                assert isinstance(fit_rec_obj, ResultRecord)

                if mode == "prediction_bit":
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=_flip_one_float64_bit(fit_rec_obj.predictions),
                        labels=fit_rec_obj.labels.copy(),
                        mask=fit_rec_obj.mask.copy(),
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                elif mode == "train_loss_bit":
                    write_job_record(dir_b, fit_key, fit_id, fit_rec_obj, _flip_one_float64_bit(fit_loss))
                elif mode == "label_bit":
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=fit_rec_obj.predictions.copy(),
                        labels=_flip_one_float64_bit(fit_rec_obj.labels),
                        mask=fit_rec_obj.mask.copy(),
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                elif mode == "mask_bit":
                    mutated_mask = fit_rec_obj.mask.copy()
                    mutated_mask[0] = not mutated_mask[0]
                    mutated_rec = ResultRecord(
                        cell=fit_rec_obj.cell,
                        config_id=fit_rec_obj.config_id,
                        seed=fit_rec_obj.seed,
                        folds=fit_rec_obj.folds,
                        predictions=fit_rec_obj.predictions.copy(),
                        labels=fit_rec_obj.labels.copy(),
                        mask=mutated_mask,
                        complete=fit_rec_obj.complete,
                    )
                    write_job_record(dir_b, fit_key, fit_id, mutated_rec, fit_loss)
                else:
                    path_b = write_job_record(dir_b, fit_key, fit_id, fit_rec_obj, fit_loss)
                    raw = bytearray(path_b.read_bytes())
                    raw[-1] ^= 0x01
                    path_b.write_bytes(bytes(raw))

                report = job_records.compare_record_dirs(dir_a, dir_b)
                self.assertFalse(report.ok)
                self.assertEqual(len(report.mismatches), 1)
                self.assertEqual(report.mismatches[0][0], fit_key)

                cli = self._run_cli(dir_a, dir_b)
                self.assertEqual(cli.returncode, 1)
                self.assertIn(fit_key, cli.stderr + cli.stdout)

    def test_compare_fails_on_missing_or_extra_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            entries = self._write_fixture_dirs(dir_a, dir_b)
            missing_key = entries[1][0]
            (dir_b / f"{missing_key}.pkl").unlink()

            report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertFalse(report.ok)
            self.assertEqual(report.only_in_a, (missing_key,))
            self.assertEqual(report.only_in_b, ())

            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 1)
            self.assertIn(missing_key, cli.stderr + cli.stdout)

            # Reverse direction: extra key in B (missing in A).
            rev = job_records.compare_record_dirs(dir_b, dir_a)
            self.assertFalse(rev.ok)
            self.assertEqual(rev.only_in_a, ())
            self.assertEqual(rev.only_in_b, (missing_key,))

    def test_compare_ignores_mps_metadata_and_timestamp_differences(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a, dir_b = Path(tmp_a), Path(tmp_b)
            self._write_fixture_dirs(dir_a, dir_b)
            (dir_a / "heartbeat.json").write_text(
                json.dumps({"utc_time": "2026-12-07T01:00:00Z", "pid": 100, "mps": False}) + "\n",
                encoding="utf-8",
            )
            (dir_b / "heartbeat.json").write_text(
                json.dumps({"utc_time": "2026-12-07T02:30:00Z", "pid": 200, "mps": True}) + "\n",
                encoding="utf-8",
            )

            # Real CLI ignores heartbeat timestamp differences.
            cli = self._run_cli(dir_a, dir_b)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn("OK: 2", cli.stdout)

            # Records with differing mps flag, timestamp metadata, and outer payload_sha256 still match.
            real_read = job_records.read_job_record

            def read_with_mps_diff(path: Path, **kwargs: object) -> object:
                rec = real_read(path, **kwargs)  # type: ignore[arg-type]
                is_b = path.parent.resolve() == dir_b.resolve()
                return SimpleNamespace(
                    key=rec.key,
                    identity=rec.identity,
                    result=rec.result,
                    train_loss=rec.train_loss,
                    payload_sha256=("2" * 64) if is_b else ("1" * 64),
                    mps=is_b,
                    written_at_utc="2026-12-07T02:30:00Z" if is_b else "2026-12-07T01:00:00Z",
                )

            with mock.patch.object(job_records, "read_job_record", side_effect=read_with_mps_diff):
                report = job_records.compare_record_dirs(dir_a, dir_b)
            self.assertTrue(report.ok)
            self.assertEqual(report.checked, 2)


if __name__ == "__main__":
    unittest.main()
