"""TDD tests for fit-revision pin manifest, refit-check receipt, publish/audit acceptance, and worker protection."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

import d066_synthetic as syn  # noqa: E402
import lg_audit as lga  # noqa: E402
import lg_experiment as lge  # noqa: E402
import lg_fitpin as lgfp  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_registry as lgr  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

_TINY_CFG = syn.FitConfig(epochs=1)
_B_TINY = 24
_N_TEST_TINY = 12
_SUB_REG = tuple(s for s in lgm.REGISTRY if s.name in {"A00", "A11"})

_PINNED_LG_EXP_HASH = "a" * 64
_PINNED_T1_REG_SHA = "b" * 64
_PINNED_A4_REG_SHA = "c" * 64
_OTHER_REVISION_HASH = "d" * 64


def _pinned_script_hashes() -> dict[str, str]:
    hashes = lge.script_source_hashes()
    hashes["lg_experiment.py"] = _PINNED_LG_EXP_HASH
    return hashes


def _iter_checkpoint_dirs(work_root: Path) -> list[Path]:
    ck_root = work_root / "checkpoints"
    if not ck_root.is_dir():
        return []
    out: list[Path] = []
    for shard in sorted(ck_root.iterdir()):
        if shard.is_dir() and not shard.name.startswith("."):
            for cdir in sorted(shard.iterdir()):
                if cdir.is_dir() and not cdir.name.startswith("."):
                    out.append(cdir)
    return out


def _retag_work_dir_to_pinned(
    work_root: Path,
    *,
    script_hashes: dict[str, str] | None = None,
    t1_reg_sha: str = _PINNED_T1_REG_SHA,
    a4_reg_sha: str = _PINNED_A4_REG_SHA,
) -> None:
    """Retag all checkpoints and fold records in ``work_root`` to simulate a prior fit revision."""
    pinned_scripts = _pinned_script_hashes() if script_hashes is None else dict(script_hashes)
    for cdir in _iter_checkpoint_dirs(work_root):
        mpath = cdir / "meta.json"
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        fk = meta["execution_id"]["fit_key"]
        meta["script_hashes"] = dict(pinned_scripts)
        meta["registry_sha256"] = a4_reg_sha if fk.get("registry_fit_key") else t1_reg_sha
        mpath.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    folds_dir = work_root / "folds"
    if folds_dir.is_dir():
        for fpath in sorted(folds_dir.glob("*.json")):
            rec = json.loads(fpath.read_text(encoding="utf-8"))
            rec["script_hashes"] = dict(pinned_scripts)
            fpath.write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _flip_one_array_byte(cdir: Path, array_name: str) -> None:
    """Flip one byte in ``array_name`` inside ``arrays.npz`` and update ``meta['arrays_sha256']``."""
    arr_path = cdir / "arrays.npz"
    with np.load(arr_path, allow_pickle=False) as npz:
        arrs = {k: npz[k].copy() for k in npz.files}
    target = np.ascontiguousarray(arrs[array_name])
    raw = bytearray(target.tobytes())
    raw[0] ^= 0x01
    arrs[array_name] = np.frombuffer(bytes(raw), dtype=target.dtype).reshape(target.shape).copy()
    arr_bytes = lge._arrays_to_npz_bytes(arrs)
    arr_path.write_bytes(arr_bytes)
    mpath = cdir / "meta.json"
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    meta["arrays_sha256"] = hashlib.sha256(arr_bytes).hexdigest()
    mpath.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _snapshot_meta_bytes(work_root: Path) -> dict[str, bytes]:
    return {
        cdir.name: (cdir / "meta.json").read_bytes()
        for cdir in _iter_checkpoint_dirs(work_root)
    }


def _first_pkgh_units(n: int = 4) -> list[lge.WorkUnit]:
    all_units = lge.enumerate_tier_work_units("PkgH", (5,), incremental_only=True)
    picked: list[lge.WorkUnit] = []
    for u in all_units:
        if u.registry_fit_key and u.kind == "full" and u.generator == "known1hop":
            picked.append(lge._bind_unit(u, _TINY_CFG, _N_TEST_TINY))
            if len(picked) >= n:
                break
    return picked


class FitRevisionPinTests(unittest.TestCase):
    """End-to-end TDD suite for fit-revision manifests, refit-check receipts, publish/audit, and workers."""

    _shared_tmp: tempfile.TemporaryDirectory[str]
    _base_work: Path
    _mc: lge.MachineClass
    _t1_units: tuple[lge.WorkUnit, ...]
    _pkgh_units: tuple[lge.WorkUnit, ...]
    _fold_cache: dict[lge.FoldCacheKey, lgs.GraphFold]

    @classmethod
    def setUpClass(cls) -> None:
        syn.configure_cpu()
        cls._shared_tmp = tempfile.TemporaryDirectory(prefix="abacus-fitpin-")
        cls._base_work = Path(cls._shared_tmp.name) / "base_work"
        cls._mc = lge.detect_machine_class()
        cls._t1_units = tuple(
            lge.enumerate_t1_work_units(
                lgs.DEV_SEEDS,
                registry=_SUB_REG,
                batch="all",
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                cfg=_TINY_CFG,
            )
        )
        cls._pkgh_units = tuple(_first_pkgh_units(4))
        cls._fold_cache = {}
        summary = lge.run_work_units(
            [*cls._t1_units, *cls._pkgh_units],
            cls._base_work,
            registry=_SUB_REG,
            cfg=_TINY_CFG,
            n_test=_N_TEST_TINY,
            machine_class=cls._mc,
            fold_cache=cls._fold_cache,
        )
        assert not summary.corrupt, f"unexpected corrupt units in fixture: {summary.corrupt}"
        assert not summary.unresolved_keys, f"unresolved units in fixture: {summary.unresolved_keys}"
        _retag_work_dir_to_pinned(cls._base_work)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_tmp.cleanup()

    def setUp(self) -> None:
        syn.configure_cpu()

    def _copy_pinned_work(self, dst: Path) -> Path:
        shutil.copytree(self._base_work, dst)
        return dst

    # ------------------------------------------------------------------
    # 1. Fit-revision manifest
    # ------------------------------------------------------------------

    def test_build_manifest_reads_single_revision_and_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            out_m = root / "fit_revision_manifest.json"
            manifest, msha = lgfp.build_fit_revision_manifest(work, out_path=out_m)

            self.assertEqual(manifest.schema_version, lgfp.FIT_REVISION_PIN_SCHEMA)
            self.assertEqual(dict(manifest.script_hashes), _pinned_script_hashes())
            self.assertEqual(manifest.t1_registry_sha256, _PINNED_T1_REG_SHA)
            self.assertEqual(manifest.a4_registry_sha256, _PINNED_A4_REG_SHA)
            self.assertEqual(manifest.machine_class_id, lge.machine_class_id(self._mc))
            self.assertEqual(manifest.checkpoint_count, len(_iter_checkpoint_dirs(work)))
            self.assertGreaterEqual(manifest.checkpoint_count, lgfp.MIN_REFIT_CHECK_KEYS)
            self.assertEqual(set(manifest.tiers_present), {"T1", "PkgH"})
            self.assertTrue(out_m.is_file())
            self.assertEqual(hashlib.sha256(out_m.read_bytes()).hexdigest(), msha)

            loaded, loaded_sha = lgfp.load_fit_revision_manifest(out_m)
            self.assertEqual(loaded, manifest)
            self.assertEqual(loaded_sha, msha)

    def test_build_manifest_refuses_mixed_script_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = self._copy_pinned_work(Path(td) / "work")
            cdir = _iter_checkpoint_dirs(work)[0]
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["script_hashes"]["lg_experiment.py"] = _OTHER_REVISION_HASH
            (cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            with self.assertRaises(lgfp.FitPinError):
                lgfp.build_fit_revision_manifest(work)

    def test_build_manifest_refuses_mixed_registry_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Case A: mixed T1 registry_sha256
            work_t1 = self._copy_pinned_work(root / "work_t1")
            t1_cdir = next(
                c for c in _iter_checkpoint_dirs(work_t1)
                if not json.loads((c / "meta.json").read_text())["execution_id"]["fit_key"].get("registry_fit_key")
            )
            meta = json.loads((t1_cdir / "meta.json").read_text(encoding="utf-8"))
            meta["registry_sha256"] = _OTHER_REVISION_HASH
            (t1_cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.build_fit_revision_manifest(work_t1)

            # Case B: mixed A4 registry_sha256
            work_a4 = self._copy_pinned_work(root / "work_a4")
            a4_cdir = next(
                c for c in _iter_checkpoint_dirs(work_a4)
                if json.loads((c / "meta.json").read_text())["execution_id"]["fit_key"].get("registry_fit_key")
            )
            meta = json.loads((a4_cdir / "meta.json").read_text(encoding="utf-8"))
            meta["registry_sha256"] = _OTHER_REVISION_HASH
            (a4_cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.build_fit_revision_manifest(work_a4)

    def test_build_manifest_refuses_empty_work_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty"
            empty.mkdir()
            with self.assertRaises(lgfp.FitPinError):
                lgfp.build_fit_revision_manifest(empty)

    # ------------------------------------------------------------------
    # 2. Refit-check command & receipt pass/fail
    # ------------------------------------------------------------------

    def test_refit_check_pass_stratified_deterministic_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            before = _snapshot_meta_bytes(work)
            out1 = root / "refit_out_1"
            receipt1, rsha1 = lgfp.run_refit_check(
                work,
                out1,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt1["passed"])
            self.assertEqual(len(receipt1["sampled_key_digests"]), 50)
            self.assertEqual(len(set(receipt1["sampled_key_digests"])), 50)
            self.assertEqual(set(receipt1["tiers_present"]), {"T1", "PkgH"})
            self.assertEqual(set(receipt1["tiers_sampled"]), {"T1", "PkgH"})
            self.assertEqual(receipt1["live_script_hashes"], lge.script_source_hashes())
            self.assertTrue((out1 / "fit_revision_manifest.json").is_file())
            self.assertTrue((out1 / "refit_check_receipt.json").is_file())
            self.assertEqual(
                hashlib.sha256((out1 / "refit_check_receipt.json").read_bytes()).hexdigest(),
                rsha1,
            )
            self.assertEqual(_snapshot_meta_bytes(work), before)

            # Same RNG seed yields identical sampled keys; different seed changes sample.
            out2 = root / "refit_out_2"
            receipt2, _ = lgfp.run_refit_check(
                work,
                out2,
                manifest_path=out1 / "fit_revision_manifest.json",
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertEqual(receipt2["sampled_key_digests"], receipt1["sampled_key_digests"])

            sampled_alt = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=99)
            self.assertNotEqual(
                [item.key_digest for item in sampled_alt],
                receipt1["sampled_key_digests"],
            )

            # Sample size < 50 refused.
            with self.assertRaises(ValueError):
                lgfp.run_refit_check(work, root / "too_small", sample_size=49, rng_seed=42)

    def test_refit_check_fails_on_single_flipped_array_byte(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=42)
            # Pick a sampled key that has pred_raw (status == ok).
            target_key = next(
                item for item in sampled
                if json.loads((item.checkpoint_dir / "row.json").read_text())["status"] == "ok"
            )
            _flip_one_array_byte(target_key.checkpoint_dir, "pred_raw")

            out = root / "refit_fail"
            receipt, _ = lgfp.run_refit_check(
                work,
                out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertFalse(receipt["passed"])
            by_key = {r["key_digest"]: r for r in receipt["results"]}
            self.assertFalse(by_key[target_key.key_digest]["passed"])
            self.assertIn("pred_raw", by_key[target_key.key_digest]["mismatched_arrays"])

            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    out / "fit_revision_manifest.json",
                    out / "refit_check_receipt.json",
                    work_root=work,
                    machine_class_id=lge.machine_class_id(self._mc),
                    live_script_hashes=lge.script_source_hashes(),
                )

    def test_refit_check_fails_on_non_pred_array_byte_flip_and_meta_sha_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Non-pred array byte flip (y_test)
            work1 = self._copy_pinned_work(root / "work1")
            sampled1 = lgfp.sample_stratified_keys(work1, sample_size=50, rng_seed=42)
            _flip_one_array_byte(sampled1[0].checkpoint_dir, "y_test")
            out1 = root / "out1"
            receipt1, _ = lgfp.run_refit_check(
                work1,
                out1,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertFalse(receipt1["passed"])

            # Fit-relevant meta (init_sha) mismatch in row.json
            work2 = self._copy_pinned_work(root / "work2")
            sampled2 = lgfp.sample_stratified_keys(work2, sample_size=50, rng_seed=42)
            cdir = sampled2[0].checkpoint_dir
            row = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
            row["init_sha"] = "f" * 64
            rbytes = (json.dumps(row, sort_keys=True, indent=2) + "\n").encode("utf-8")
            (cdir / "row.json").write_bytes(rbytes)
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["row_sha256"] = hashlib.sha256(rbytes).hexdigest()
            (cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            out2 = root / "out2"
            receipt2, _ = lgfp.run_refit_check(
                work2,
                out2,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertFalse(receipt2["passed"])

    # ------------------------------------------------------------------
    # 3. Publish & audit acceptance / rejection
    # ------------------------------------------------------------------

    def test_publish_t1_refuses_pinned_without_receipt_and_accepts_with_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            refit_out = root / "refit_out"
            receipt, receipt_sha = lgfp.run_refit_check(
                work,
                refit_out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = refit_out / "fit_revision_manifest.json"
            rpath = refit_out / "refit_check_receipt.json"
            _, manifest_sha = lgfp.load_fit_revision_manifest(mpath)

            # Without receipt -> refused at checkpoint provenance check (not merely fold record).
            with self.assertRaises(lge.PublishError) as cm_no_rec:
                lge.publish(
                    work,
                    root / "pub_no_receipt",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                )
            self.assertIn("corrupt checkpoint", str(cm_no_rec.exception))

            insp_no_rec = lge.inspect_checkpoints(
                self._t1_units[:3],
                work,
                registry=_SUB_REG,
                machine_class=self._mc,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache=self._fold_cache,
            )
            self.assertEqual(len(insp_no_rec.corrupt_keys), 3)

            insp_with_rec = lge.inspect_checkpoints(
                self._t1_units[:3],
                work,
                registry=_SUB_REG,
                machine_class=self._mc,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache=self._fold_cache,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertEqual(insp_with_rec.corrupt_keys, ())

            # Manifest without receipt -> refused.
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work,
                    root / "pub_manifest_only",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=mpath,
                )

            # With passing receipt -> accepted, manifest records pin + receipt sha, audit passes.
            pub_dir = root / "pub_ok"
            manifest = lge.publish(
                work,
                pub_dir,
                seeds=lgs.DEV_SEEDS,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                cfg=_TINY_CFG,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertEqual(manifest["refit_check_receipt_sha256"], receipt_sha)
            pin_rec = manifest["fit_revision_pin"]
            self.assertIsInstance(pin_rec, dict)
            self.assertEqual(pin_rec["manifest_sha256"], manifest_sha)
            self.assertEqual(pin_rec["receipt_sha256"], receipt_sha)
            self.assertEqual(pin_rec["script_hashes"], _pinned_script_hashes())
            self.assertEqual(pin_rec["registry_sha256"]["t1"], _PINNED_T1_REG_SHA)

            report = lga.audit_bundle(pub_dir)
            self.assertEqual(report.publication_status, "FIXTURE_DEV_COMPLETE")

            # Tampering fit_revision_pin in published manifest fails audit.
            bad_bundle = root / "pub_bad_pin"
            shutil.copytree(pub_dir, bad_bundle)
            mjson = json.loads((bad_bundle / "manifest.json").read_text(encoding="utf-8"))
            del mjson["refit_check_receipt_sha256"]
            (bad_bundle / "manifest.json").write_text(json.dumps(mjson, sort_keys=True, indent=2) + "\n")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bad_bundle)

    def test_publish_rejects_receipt_for_different_manifest_work_dir_or_live_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work_a = self._copy_pinned_work(root / "work_a")
            work_b = self._copy_pinned_work(root / "work_b")
            refit_a = root / "refit_a"
            receipt_a, _ = lgfp.run_refit_check(
                work_a,
                refit_a,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt_a["passed"])
            mpath_a = refit_a / "fit_revision_manifest.json"
            rpath_a = refit_a / "refit_check_receipt.json"

            # 1. Different manifest file (altered bytes/content) -> rejected.
            other_manifest = root / "other_manifest.json"
            mdata = json.loads(mpath_a.read_text(encoding="utf-8"))
            mdata["checkpoint_count"] = int(mdata["checkpoint_count"]) + 1
            other_manifest.write_text(json.dumps(mdata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_a,
                    root / "pub_wrong_manifest",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=other_manifest,
                    refit_check_receipt=rpath_a,
                )

            # 2. Receipt generated for work_a against work_b with different contents -> rejected.
            sampled_a = set(receipt_a["sampled_key_digests"])
            unsampled_b = next(c for c in _iter_checkpoint_dirs(work_b) if c.name not in sampled_a)
            _flip_one_array_byte(unsampled_b, "y_test")
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_b,
                    root / "pub_wrong_workdir",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=mpath_a,
                    refit_check_receipt=rpath_a,
                )

            # 3. Receipt with stale live_script_hashes -> rejected.
            stale_live_receipt = root / "stale_live_receipt.json"
            rdata = json.loads(rpath_a.read_text(encoding="utf-8"))
            rdata["live_script_hashes"]["lg_experiment.py"] = _OTHER_REVISION_HASH
            stale_live_receipt.write_text(json.dumps(rdata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_a,
                    root / "pub_stale_live",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=mpath_a,
                    refit_check_receipt=stale_live_receipt,
                )

            # 4. Receipt with < 50 sampled keys -> rejected.
            short_receipt = root / "short_receipt.json"
            rdata2 = json.loads(rpath_a.read_text(encoding="utf-8"))
            rdata2["sampled_key_digests"] = rdata2["sampled_key_digests"][:10]
            rdata2["results"] = rdata2["results"][:10]
            rdata2["sample_size"] = 10
            short_receipt.write_text(json.dumps(rdata2, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_a,
                    root / "pub_short_receipt",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=mpath_a,
                    refit_check_receipt=short_receipt,
                )

            # 5. Checkpoint tampered after refit-check -> rejected.
            work_tampered = self._copy_pinned_work(root / "work_tampered")
            refit_t = root / "refit_t"
            rec_t, _ = lgfp.run_refit_check(
                work_tampered,
                refit_t,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(rec_t["passed"])
            d0 = rec_t["sampled_key_digests"][0]
            _flip_one_array_byte(lge.checkpoint_dir(work_tampered, d0), "y_test")
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_tampered,
                    root / "pub_post_tamper",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=refit_t / "fit_revision_manifest.json",
                    refit_check_receipt=refit_t / "refit_check_receipt.json",
                )

    def test_resolve_checkpoint_for_fit_key_and_fitkey_digest_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            refit_out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                refit_out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = refit_out / "fit_revision_manifest.json"
            rpath = refit_out / "refit_check_receipt.json"

            # Reconstruct the FitKey for one of our pinned PkgH units.
            pkgh_u = self._pkgh_units[0]
            raw_fk = json.loads(pkgh_u.registry_fit_key)
            fk = lgr.FitKey(*raw_fk, repeat=pkgh_u.repeat)

            # Without receipt -> refused.
            with self.assertRaises(lge.CorruptCheckpointError):
                lge.resolve_checkpoint_for_fit_key(
                    work,
                    fk,
                    pkgh_u.seed,
                    self._mc,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    registry=_SUB_REG,
                    fold_cache=self._fold_cache,
                )

            # With passing receipt -> accepted.
            eff_u, cdir = lge.resolve_checkpoint_for_fit_key(
                work,
                fk,
                pkgh_u.seed,
                self._mc,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                registry=_SUB_REG,
                fold_cache=self._fold_cache,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertEqual(lge.key_digest(eff_u, lge.machine_class_id(self._mc)), cdir.name)

            # Corrupting key_digest inside meta.json is STILL rejected even with valid receipt.
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["key_digest"] = "0" * 64
            (cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises((lge.CorruptCheckpointError, lgfp.FitPinError)):
                lge.resolve_checkpoint_for_fit_key(
                    work,
                    fk,
                    pkgh_u.seed,
                    self._mc,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    registry=_SUB_REG,
                    fold_cache=self._fold_cache,
                    fit_revision_manifest=mpath,
                    refit_check_receipt=rpath,
                )

    def test_publish_package_accepts_pinned_with_receipt_and_refuses_without(self) -> None:
        from tests.tooling.test_lg_experiment import _seed_package_fixture, _write_minimal_t1_bundle_manifest

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "pkg_work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells, _, folds, mc = _seed_package_fixture(work, seeds=lgs.DEV_SEEDS)
            # Ensure >= 50 checkpoints in work by adding extra T1 units if needed (fixture already has >50).
            if len(_iter_checkpoint_dirs(work)) < lgfp.MIN_REFIT_CHECK_KEYS:
                extra = lge.enumerate_t1_work_units(
                    lgs.DEV_SEEDS, registry=_SUB_REG, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG
                )
                lge.run_work_units(
                    extra, work, registry=_SUB_REG, cfg=_TINY_CFG, n_test=_N_TEST_TINY, machine_class=mc
                )
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            _retag_work_dir_to_pinned(work)

            with self.assertRaises(lge.PublishError):
                lge.publish_package(
                    "PkgH",
                    work,
                    root / "pkgh_no_receipt",
                    seeds=lgs.DEV_SEEDS,
                    cells=pkgh_cells,
                    t1_a3_manifest=a3_mpath,
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

            # _seed_package_fixture uses synthetic arrays, so build the matching receipt directly to test
            # publish_package and audit_package_bundle pin acceptance/rejection end-to-end.
            mpath = root / "pkg_pin_manifest.json"
            manifest_obj, manifest_sha = lgfp.build_fit_revision_manifest(work, out_path=mpath)
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=7)
            results = []
            for item in sampled:
                cdir = item.checkpoint_dir
                row_obj = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
                results.append({
                    "key_digest": item.key_digest,
                    "tier": item.tier,
                    "kind": item.kind,
                    "passed": True,
                    "reason": None,
                    "stored_meta_sha256": hashlib.sha256((cdir / "meta.json").read_bytes()).hexdigest(),
                    "stored_row_sha256": hashlib.sha256((cdir / "row.json").read_bytes()).hexdigest(),
                    "stored_arrays_sha256": hashlib.sha256((cdir / "arrays.npz").read_bytes()).hexdigest(),
                    "stored_status": row_obj["status"],
                    "live_status": row_obj["status"],
                    "stored_init_sha": row_obj["init_sha"],
                    "live_init_sha": row_obj["init_sha"],
                    "stored_trained_sha": row_obj["trained_sha"],
                    "live_trained_sha": row_obj["trained_sha"],
                    "arrays_checked": ["y_test"],
                    "mismatched_arrays": [],
                })
            reg_sha = lgm.registry_sha256(lgm.REGISTRY)
            app_sha = lge.applicability_sha256(lge.build_applicability(lgm.REGISTRY))
            all_entries = lgfp._scan_work_checkpoints(work)
            strata_present = [[t, k] for t, k in sorted({(t, k) for _, _, _, t, k, _ in all_entries})]
            strata_sampled = [[t, k] for t, k in sorted({(item.tier, item.kind) for item in sampled})]
            rpayload = {
                "schema_version": lgfp.REFIT_CHECK_RECEIPT_SCHEMA,
                "fit_revision_manifest_sha256": manifest_sha,
                "work_root": str(work.resolve()),
                "machine_class_id": lge.machine_class_id(mc),
                "rng_seed": 7,
                "sample_size": len(sampled),
                "tiers_present": list(manifest_obj.tiers_present),
                "tiers_sampled": sorted({r["tier"] for r in results}),
                "strata_present": strata_present,
                "strata_sampled": strata_sampled,
                "live_script_hashes": lge.script_source_hashes(),
                "live_lg_registry_sha256": lgfp.live_lg_registry_sha256(),
                "live_registry_sha256": {
                    "t1": reg_sha,
                    "a4": lge._a4_registry_sha256(reg_sha, app_sha),
                },
                "sampled_key_digests": [item.key_digest for item in sampled],
                "results": results,
                "passed": True,
            }
            rpath = root / "pkg_receipt.json"
            rbytes = (json.dumps(rpayload, sort_keys=True, indent=2) + "\n").encode("utf-8")
            rpath.write_bytes(rbytes)
            rsha = hashlib.sha256(rbytes).hexdigest()

            pkgh_out = root / "pkgh_ok"
            h_manifest = lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=lgs.DEV_SEEDS,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertEqual(h_manifest["refit_check_receipt_sha256"], rsha)
            self.assertEqual(h_manifest["fit_revision_pin"]["manifest_sha256"], manifest_sha)
            self.assertEqual(h_manifest["fit_revision_pin"]["receipt_sha256"], rsha)

            # Audit with work_root REFUSES pinned checkpoints without passing manifest + receipt.
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(
                    pkgh_out,
                    t1_a3_manifest_path=a3_mpath,
                    work_root=work,
                )

            # Audit with work_root ACCEPTS pinned checkpoints when valid manifest + receipt are supplied.
            lga.audit_package_bundle(
                pkgh_out,
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )

            # Audit rejects a different manifest even when receipt exists.
            other_m = root / "other_pkg_manifest.json"
            om_data = json.loads(mpath.read_text(encoding="utf-8"))
            om_data["checkpoint_count"] = int(om_data["checkpoint_count"]) + 1
            other_m.write_text(json.dumps(om_data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(
                    pkgh_out,
                    t1_a3_manifest_path=a3_mpath,
                    work_root=work,
                    fit_revision_manifest=other_m,
                    refit_check_receipt=rpath,
                )

    # ------------------------------------------------------------------
    # 4. Worker resume & never-replace-pinned protection
    # ------------------------------------------------------------------

    def test_worker_refuses_without_receipt_and_never_replaces_pinned_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            refit_out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                refit_out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = refit_out / "fit_revision_manifest.json"
            before = _snapshot_meta_bytes(work)

            # 1. Worker WITHOUT receipt refuses to start and leaves EVERY checkpoint untouched.
            with self.assertRaises(lgfp.FitPinError):
                lge.run_work_units(
                    self._t1_units[:3],
                    work,
                    registry=_SUB_REG,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                )
            self.assertEqual(_snapshot_meta_bytes(work), before)

            # 2. run_workers WITHOUT receipt also refuses to start.
            with self.assertRaises(lgfp.FitPinError):
                lge.run_workers(
                    self._t1_units[:3],
                    work,
                    workers=1,
                    registry=_SUB_REG,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    machine_class=self._mc,
                )
            self.assertEqual(_snapshot_meta_bytes(work), before)

            # 3. Worker WITH manifest but NO receipt refuses to start.
            with self.assertRaises(lgfp.FitPinError):
                lge.run_work_units(
                    self._t1_units[:3],
                    work,
                    registry=_SUB_REG,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    fit_revision_manifest=mpath,
                )
            self.assertEqual(_snapshot_meta_bytes(work), before)

            # 3b. Worker also refuses A4 registry-only drift (same script_hashes, different a4 registry_sha256) without receipt.
            work_reg_only = self._copy_pinned_work(root / "work_reg_only")
            _retag_work_dir_to_pinned(
                work_reg_only,
                script_hashes=lge.script_source_hashes(),
                t1_reg_sha=lgm.registry_sha256(_SUB_REG),
                a4_reg_sha=_PINNED_A4_REG_SHA,
            )
            before_reg_only = _snapshot_meta_bytes(work_reg_only)
            with self.assertRaises(lgfp.FitPinError):
                lge.run_work_units(
                    self._pkgh_units[:1],
                    work_reg_only,
                    registry=_SUB_REG,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                )
            self.assertEqual(_snapshot_meta_bytes(work_reg_only), before_reg_only)

            # 4. Resume WITH valid receipt on a partial pinned work dir (missing 1 unit before pin).
            work_partial = self._copy_pinned_work(root / "work_partial")
            mc_id = lge.machine_class_id(self._mc)
            drop_unit = next(u for u in self._t1_units if u.kind == "full")
            drop_digest = lge.key_digest(drop_unit, mc_id)
            shutil.rmtree(lge.checkpoint_dir(work_partial, drop_digest))
            before_partial = _snapshot_meta_bytes(work_partial)

            refit_partial = root / "refit_partial"
            rec_partial, _ = lgfp.run_refit_check(
                work_partial,
                refit_partial,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(rec_partial["passed"])
            mpath_p = refit_partial / "fit_revision_manifest.json"
            rpath_p = refit_partial / "refit_check_receipt.json"

            summary = lge.run_work_units(
                self._t1_units,
                work_partial,
                registry=_SUB_REG,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
                fit_revision_manifest=mpath_p,
                refit_check_receipt=rpath_p,
            )
            self.assertEqual(summary.executed, 1)
            self.assertEqual(summary.skipped_committed, len(self._t1_units) - 1)
            self.assertEqual(summary.corrupt, ())

            # Every previously pinned checkpoint is byte-for-byte untouched (never refit/replaced).
            after = _snapshot_meta_bytes(work_partial)
            for digest, orig_bytes in before_partial.items():
                self.assertEqual(after[digest], orig_bytes, f"pinned checkpoint {digest} was modified!")
            # The newly fitted checkpoint carries LIVE script_hashes.
            new_meta = json.loads((lge.checkpoint_dir(work_partial, drop_digest) / "meta.json").read_text())
            self.assertEqual(new_meta["script_hashes"], lge.script_source_hashes())

            # Publishing the resumed work dir (pinned + newly fitted live checkpoint) succeeds!
            pub_resumed = root / "pub_resumed"
            lge.publish(
                work_partial,
                pub_resumed,
                seeds=lgs.DEV_SEEDS,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                cfg=_TINY_CFG,
                fit_revision_manifest=mpath_p,
                refit_check_receipt=rpath_p,
            )
            lga.audit_bundle(pub_resumed)

    def test_mixed_third_revision_work_dir_refused_at_publish_and_worker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            refit_out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                refit_out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = refit_out / "fit_revision_manifest.json"
            rpath = refit_out / "refit_check_receipt.json"

            # Alter a NON-sampled checkpoint to a third unknown revision.
            sampled_set = set(receipt["sampled_key_digests"])
            unsampled_cdir = next(c for c in _iter_checkpoint_dirs(work) if c.name not in sampled_set)
            meta = json.loads((unsampled_cdir / "meta.json").read_text(encoding="utf-8"))
            meta["script_hashes"]["lg_experiment.py"] = _OTHER_REVISION_HASH
            (unsampled_cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")

            with self.assertRaises(lgfp.FitPinError):
                lge.run_work_units(
                    self._t1_units[:3],
                    work,
                    registry=_SUB_REG,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    fit_revision_manifest=mpath,
                    refit_check_receipt=rpath,
                )

            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work,
                    root / "pub_third_rev",
                    seeds=lgs.DEV_SEEDS,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    fold_cache=self._fold_cache,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=_TINY_CFG,
                    fit_revision_manifest=mpath,
                    refit_check_receipt=rpath,
                )

    # ------------------------------------------------------------------
    # 5. CLI integration (--experiment refit-check)
    # ------------------------------------------------------------------

    def test_cli_refit_check_exit_codes_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            out_ok = root / "cli_ok"
            rc_ok = lge.main([
                "--experiment", "refit-check",
                "--work", str(work),
                "--out", str(out_ok),
                "--sample-size", "50",
                "--rng-seed", "42",
            ])
            self.assertEqual(rc_ok, 0)
            self.assertTrue((out_ok / "fit_revision_manifest.json").is_file())
            self.assertTrue((out_ok / "refit_check_receipt.json").is_file())
            rec_ok = json.loads((out_ok / "refit_check_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(rec_ok["passed"])

            # Flip a byte in one sampled key -> CLI exits 1 and writes passed=False receipt.
            d0 = rec_ok["sampled_key_digests"][0]
            _flip_one_array_byte(lge.checkpoint_dir(work, d0), "y_test")
            out_fail = root / "cli_fail"
            rc_fail = lge.main([
                "--experiment", "refit-check",
                "--work", str(work),
                "--out", str(out_fail),
                "--sample-size", "50",
                "--rng-seed", "42",
            ])
            self.assertEqual(rc_fail, 1)
            rec_fail = json.loads((out_fail / "refit_check_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(rec_fail["passed"])

    # ------------------------------------------------------------------
    # 6. Round-2 TDD regressions (Opus H2, M1, M4, L1-L3, L5; Sol #2, #4)
    # ------------------------------------------------------------------

    def test_h2_manifest_covers_all_checkpoints_redraws_sample_and_allows_copied_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work_orig")
            out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = out / "fit_revision_manifest.json"
            rpath = out / "refit_check_receipt.json"
            manifest, _ = lgfp.load_fit_revision_manifest(mpath)
            all_cdirs = _iter_checkpoint_dirs(work)
            self.assertEqual(len(manifest.checkpoint_meta_sha256), len(all_cdirs))
            for cdir in all_cdirs:
                self.assertEqual(
                    manifest.checkpoint_meta_sha256[cdir.name],
                    hashlib.sha256((cdir / "meta.json").read_bytes()).hexdigest(),
                )

            mc_id = lge.machine_class_id(self._mc)
            live_scripts = lge.script_source_hashes()
            reg_sha = lgm.registry_sha256(_SUB_REG)
            a4_reg_sha = lge._a4_registry_sha256(reg_sha, lge.applicability_sha256(lge.build_applicability(_SUB_REG)))

            # (a) Copying the folder to another path still passes verification.
            work_copied = root / "elsewhere" / "work_copied"
            shutil.copytree(work, work_copied)
            pin_copied = lgfp.verify_refit_check_receipt(
                mpath,
                rpath,
                work_root=work_copied,
                machine_class_id=mc_id,
                live_script_hashes=live_scripts,
                live_t1_reg_sha=reg_sha,
                live_a4_reg_sha=a4_reg_sha,
            )
            self.assertEqual(pin_copied.work_root, work_copied.resolve())

            sampled_set = set(receipt["sampled_key_digests"])
            unsampled_name = next(c.name for c in all_cdirs if c.name not in sampled_set)

            # (b) Tampering an unsampled checkpoint's arrays.npz + updating meta.json is caught.
            work_tamper = root / "work_tamper_unsampled"
            shutil.copytree(work, work_tamper)
            _flip_one_array_byte(lge.checkpoint_dir(work_tamper, unsampled_name), "y_test")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_tamper,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

            # (c) Deleting an unsampled checkpoint is caught.
            work_deleted = root / "work_deleted_unsampled"
            shutil.copytree(work, work_deleted)
            shutil.rmtree(lge.checkpoint_dir(work_deleted, unsampled_name))
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_deleted,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

            # (d) Adding an unmanifested pinned checkpoint is caught.
            work_added = root / "work_added_pinned"
            shutil.copytree(work, work_added)
            extra_cdir = lge.checkpoint_dir(work_added, unsampled_name)
            fake_digest = "e" * 64
            fake_dir = lge.checkpoint_dir(work_added, fake_digest)
            shutil.copytree(extra_cdir, fake_dir)
            fake_meta = json.loads((fake_dir / "meta.json").read_text(encoding="utf-8"))
            fake_meta["key_digest"] = fake_digest
            (fake_dir / "meta.json").write_text(json.dumps(fake_meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_added,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

            # (e) Changing rng_seed in the receipt (so re-drawn sample disagrees) is caught.
            bad_seed_rpath = root / "receipt_bad_rng_seed.json"
            rdata = json.loads(rpath.read_text(encoding="utf-8"))
            rdata["rng_seed"] = 999
            bad_seed_rpath.write_text(json.dumps(rdata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    bad_seed_rpath,
                    work_root=work,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

    def test_sol2_preverified_pin_rejects_replay_across_work_mc_and_live_revision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work_a = self._copy_pinned_work(root / "work_a")
            work_b = self._copy_pinned_work(root / "work_b")
            out_a = root / "refit_a"
            receipt, _ = lgfp.run_refit_check(
                work_a,
                out_a,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mc_id = lge.machine_class_id(self._mc)
            live_scripts = lge.script_source_hashes()
            reg_sha = lgm.registry_sha256(_SUB_REG)
            a4_reg_sha = lge._a4_registry_sha256(reg_sha, lge.applicability_sha256(lge.build_applicability(_SUB_REG)))
            pin = lgfp.verify_refit_check_receipt(
                out_a / "fit_revision_manifest.json",
                out_a / "refit_check_receipt.json",
                work_root=work_a,
                machine_class_id=mc_id,
                live_script_hashes=live_scripts,
                live_t1_reg_sha=reg_sha,
                live_a4_reg_sha=a4_reg_sha,
            )

            # Different work_root -> rejected.
            with self.assertRaises(lgfp.FitPinError):
                lgfp.resolve_fit_pin_for_publish(
                    work_root=work_b,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                    preverified=pin,
                )
            # Different machine_class_id -> rejected.
            with self.assertRaises(lgfp.FitPinError):
                lgfp.resolve_fit_pin_for_publish(
                    work_root=work_a,
                    machine_class_id="9" * 64,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                    preverified=pin,
                )
            # Different live_script_hashes -> rejected.
            bad_scripts = {**live_scripts, "lg_experiment.py": _OTHER_REVISION_HASH}
            with self.assertRaises(lgfp.FitPinError):
                lgfp.resolve_fit_pin_for_publish(
                    work_root=work_a,
                    machine_class_id=mc_id,
                    live_script_hashes=bad_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                    preverified=pin,
                )
            # Different live registry sha -> rejected.
            with self.assertRaises(lgfp.FitPinError):
                lgfp.resolve_fit_pin_for_publish(
                    work_root=work_a,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=_OTHER_REVISION_HASH,
                    live_a4_reg_sha=a4_reg_sha,
                    preverified=pin,
                )
            # Replay through inspect_checkpoints on another work dir -> rejected.
            with self.assertRaises(lgfp.FitPinError):
                lge.inspect_checkpoints(
                    self._t1_units[:2],
                    work_b,
                    registry=_SUB_REG,
                    machine_class=self._mc,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache=self._fold_cache,
                    _fit_pin=pin,
                )

    def test_sol4_refit_compare_rejects_target_scale_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=42)
            target = next(
                item for item in sampled
                if json.loads((item.checkpoint_dir / "row.json").read_text(encoding="utf-8")).get("target_scale") is not None
            )
            cdir = target.checkpoint_dir
            row = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
            row["target_scale"] = float(row["target_scale"]) + 1.0
            rbytes = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            (cdir / "row.json").write_bytes(rbytes)
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["row_sha256"] = hashlib.sha256(rbytes).hexdigest()
            (cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            receipt, _ = lgfp.run_refit_check(
                work,
                root / "refit_scale_fail",
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertFalse(receipt["passed"])
            by_key = {r["key_digest"]: r for r in receipt["results"]}
            self.assertFalse(by_key[target.key_digest]["passed"])
            self.assertIn("target_scale", str(by_key[target.key_digest]["reason"]))

    def test_m1_refit_check_with_manifest_ignores_live_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            mc_id = lge.machine_class_id(self._mc)
            drop_unit = next(u for u in self._t1_units if u.kind == "full")
            drop_digest = lge.key_digest(drop_unit, mc_id)
            shutil.rmtree(lge.checkpoint_dir(work, drop_digest))

            out1 = root / "refit_1"
            rec1, _ = lgfp.run_refit_check(
                work,
                out1,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(rec1["passed"])
            mpath = out1 / "fit_revision_manifest.json"
            rpath1 = out1 / "refit_check_receipt.json"

            # Resume adds 1 live-code checkpoint to the work dir (creating pinned + live revisions).
            summary = lge.run_work_units(
                self._t1_units,
                work,
                registry=_SUB_REG,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath1,
            )
            self.assertEqual(summary.executed, 1)

            # Re-running refit-check with the supplied manifest succeeds and checks only pinned keys.
            out2 = root / "refit_2"
            rec2, _ = lgfp.run_refit_check(
                work,
                out2,
                manifest_path=mpath,
                sample_size=50,
                rng_seed=7,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(rec2["passed"])
            self.assertNotIn(drop_digest, set(rec2["sampled_key_digests"]))
            reg_sha = lgm.registry_sha256(_SUB_REG)
            a4_reg_sha = lge._a4_registry_sha256(reg_sha, lge.applicability_sha256(lge.build_applicability(_SUB_REG)))
            lgfp.verify_refit_check_receipt(
                mpath,
                out2 / "refit_check_receipt.json",
                work_root=work,
                machine_class_id=mc_id,
                live_script_hashes=lge.script_source_hashes(),
                live_t1_reg_sha=reg_sha,
                live_a4_reg_sha=a4_reg_sha,
            )

    def test_m4_refit_check_compares_readings_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=42)
            target = next(
                item for item in sampled
                if (item.checkpoint_dir / "readings.json").is_file()
                and isinstance(json.loads((item.checkpoint_dir / "readings.json").read_text(encoding="utf-8")).get("cf"), dict)
            )
            cdir = target.checkpoint_dir
            readings = json.loads((cdir / "readings.json").read_text(encoding="utf-8"))
            first_cf = next(iter(readings["cf"]))
            readings["cf"][first_cf]["mse"] = float(readings["cf"][first_cf]["mse"]) + 123.0
            rbytes = (json.dumps(readings, sort_keys=True, indent=2) + "\n").encode("utf-8")
            (cdir / "readings.json").write_bytes(rbytes)
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["readings_sha256"] = hashlib.sha256(rbytes).hexdigest()
            (cdir / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            receipt, _ = lgfp.run_refit_check(
                work,
                root / "refit_readings_fail",
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertFalse(receipt["passed"])
            by_key = {r["key_digest"]: r for r in receipt["results"]}
            self.assertFalse(by_key[target.key_digest]["passed"])
            self.assertIn("readings", str(by_key[target.key_digest]["reason"]))

    def test_l1_stratifies_by_tier_and_kind_and_supports_200_plus_sample_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=42)
            strata_sampled = {(item.tier, item.kind) for item in sampled}
            # Every (tier, kind) present in work must be represented in the sample.
            all_strata: set[tuple[str, str]] = set()
            for cdir in _iter_checkpoint_dirs(work):
                meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
                fk = meta["execution_id"]["fit_key"]
                tier = lgfp._infer_checkpoint_tier(fk, int(meta["execution_id"].get("repeat", 0)))
                all_strata.add((tier, str(fk["kind"])))
            self.assertEqual(strata_sampled, all_strata)

            # Verify allocation and sampling with sample_size=200 across T1, PkgH, PkgH-B strata.
            alloc_200 = lgfp._allocate_stratified_counts(
                {
                    ("T1", "full"): 100,
                    ("T1", "head"): 30,
                    ("PkgH", "full"): 80,
                    ("PkgH", "inner"): 60,
                    ("PkgH-B", "full"): 40,
                },
                200,
            )
            self.assertEqual(sum(alloc_200.values()), 200)
            self.assertTrue(all(v >= 1 for v in alloc_200.values()))

            # CLI parser accepts --sample-size 200 and --workers 2.
            parsed = lge._build_cli_parser().parse_args([
                "--experiment", "refit-check",
                "--work", str(work),
                "--out", str(root / "out"),
                "--sample-size", "200",
                "--workers", "2",
            ])
            self.assertEqual(parsed.sample_size, 200)
            self.assertEqual(parsed.workers, 2)

    def test_l2_refit_check_runs_with_worker_processes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            out_seq = root / "out_seq"
            out_par = root / "out_par"
            rec_seq, _ = lgfp.run_refit_check(
                work,
                out_seq,
                sample_size=50,
                rng_seed=42,
                workers=1,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            rec_par, _ = lgfp.run_refit_check(
                work,
                out_par,
                sample_size=50,
                rng_seed=42,
                workers=2,
                registry=_SUB_REG,
                machine_class=self._mc,
            )
            self.assertTrue(rec_seq["passed"])
            self.assertTrue(rec_par["passed"])
            self.assertEqual(rec_par["sampled_key_digests"], rec_seq["sampled_key_digests"])
            self.assertEqual(rec_par["results"], rec_seq["results"])

    def test_l3_and_l5_receipt_requires_live_lg_registry_and_live_registry_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                out,
                sample_size=50,
                rng_seed=42,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            expected_lg_reg = hashlib.sha256(
                (PROJECT / "scripts" / "diagnostics" / "lg_registry.py").read_bytes()
            ).hexdigest()
            self.assertEqual(receipt.get("live_lg_registry_sha256"), expected_lg_reg)
            # _SCRIPT_NAMES must remain untouched (hard fit-safety constraint).
            self.assertNotIn("lg_registry.py", lge._SCRIPT_NAMES)

            mpath = out / "fit_revision_manifest.json"
            mc_id = lge.machine_class_id(self._mc)
            live_scripts = lge.script_source_hashes()
            reg_sha = lgm.registry_sha256(_SUB_REG)
            a4_reg_sha = lge._a4_registry_sha256(reg_sha, lge.applicability_sha256(lge.build_applicability(_SUB_REG)))

            # L3: missing or altered live_lg_registry_sha256 is refused.
            for mutated in (
                {k: v for k, v in receipt.items() if k != "live_lg_registry_sha256"},
                {**receipt, "live_lg_registry_sha256": _OTHER_REVISION_HASH},
            ):
                bad_r = root / f"bad_lg_reg_{len(mutated)}.json"
                bad_r.write_text(json.dumps(mutated, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                with self.assertRaises(lgfp.FitPinError):
                    lgfp.verify_refit_check_receipt(
                        mpath,
                        bad_r,
                        work_root=work,
                        machine_class_id=mc_id,
                        live_script_hashes=live_scripts,
                        live_t1_reg_sha=reg_sha,
                        live_a4_reg_sha=a4_reg_sha,
                    )

            # L5: missing live_registry_sha256 is refused (not silently skipped).
            no_reg = {k: v for k, v in receipt.items() if k != "live_registry_sha256"}
            no_reg_path = root / "no_live_reg.json"
            no_reg_path.write_text(json.dumps(no_reg, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    no_reg_path,
                    work_root=work,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

    def test_h1_end_to_end_pinned_publish_audit_leads_seal_dispatch_and_evidence(self) -> None:
        """Opus H1 / Sol HIGH 3: pinned T1+PkgH+PkgH-B+PkgJ -> audit+CLI -> leads -> seal -> dispatch -> evidence."""
        from tests.tooling.test_lg_experiment import (
            _seed_package_fixture,
            _write_minimal_t1_bundle_manifest,
        )

        h_named = lgr.package_h_named_cells()
        j_named = lgr.package_j_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*"]))
        xs_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H24.xs"]))
        v1t_cstr = lgr.canonical_string(lgr.canonicalize(h_named["v1+G=t"]))
        hstar_218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
        a11c_cstr = lgr.canonical_string(lgr.canonicalize(j_named["A11.G=c"]))
        a11t_cstr = lgr.canonical_string(lgr.canonicalize(j_named["A11.G=t"]))
        pkgh_sel = (h_by_cstr[hstar_cstr], h_by_cstr[xs_cstr], h_by_cstr[v1t_cstr], hb_by_cstr[hstar_218])
        pkgj_sel = (j_by_cstr[a11c_cstr], j_by_cstr[a11t_cstr])
        seeds = lgs.CONFIRM_SEEDS

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work_pinned"
            pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
                work, seeds=seeds, pkgh_cells=pkgh_sel, pkgj_cells=pkgj_sel,
            )
            t1_dir = root / "t1_bundle"
            a3_dir = root / "t1_a3"
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_dir, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_dir / "t1_a3_manifest.json"

            # Retag entire T1 + PkgH + PkgH-B + PkgJ work directory to pinned revision.
            _retag_work_dir_to_pinned(work)
            mpath = root / "fit_revision_manifest.json"
            manifest_obj, manifest_sha = lgfp.build_fit_revision_manifest(work, out_path=mpath)
            self.assertTrue({"T1", "PkgH", "PkgH-B"}.issubset(set(manifest_obj.tiers_present)))

            # Build matching passing receipt (fixture uses synthetic arrays, so verify manifest/sample/hash binding).
            sampled = lgfp.sample_stratified_keys(work, sample_size=50, rng_seed=19)
            results = []
            for item in sampled:
                cdir = item.checkpoint_dir
                row_obj = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
                meta_obj = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
                entry: dict[str, object] = {
                    "key_digest": item.key_digest,
                    "tier": item.tier,
                    "kind": item.kind,
                    "passed": True,
                    "reason": None,
                    "stored_meta_sha256": hashlib.sha256((cdir / "meta.json").read_bytes()).hexdigest(),
                    "stored_row_sha256": hashlib.sha256((cdir / "row.json").read_bytes()).hexdigest(),
                    "stored_arrays_sha256": hashlib.sha256((cdir / "arrays.npz").read_bytes()).hexdigest(),
                    "stored_status": row_obj["status"],
                    "live_status": row_obj["status"],
                    "stored_init_sha": row_obj["init_sha"],
                    "live_init_sha": row_obj["init_sha"],
                    "stored_trained_sha": row_obj["trained_sha"],
                    "live_trained_sha": row_obj["trained_sha"],
                    "arrays_checked": ["y_test"],
                    "mismatched_arrays": [],
                }
                if "readings_sha256" in meta_obj:
                    entry["stored_readings_sha256"] = hashlib.sha256((cdir / "readings.json").read_bytes()).hexdigest()
                results.append(entry)
            reg_sha = lgm.registry_sha256(lgm.REGISTRY)
            app_sha = lge.applicability_sha256(lge.build_applicability(lgm.REGISTRY))
            all_entries = lgfp._scan_work_checkpoints(work)
            strata_present = [[t, k] for t, k in sorted({(t, k) for _, _, _, t, k, _ in all_entries})]
            strata_sampled = [[t, k] for t, k in sorted({(item.tier, item.kind) for item in sampled})]
            rpayload = {
                "schema_version": lgfp.REFIT_CHECK_RECEIPT_SCHEMA,
                "fit_revision_manifest_sha256": manifest_sha,
                "work_root": str(work.resolve()),
                "machine_class_id": lge.machine_class_id(mc),
                "rng_seed": 19,
                "sample_size": len(sampled),
                "tiers_present": list(manifest_obj.tiers_present),
                "tiers_sampled": sorted({str(r["tier"]) for r in results}),
                "strata_present": strata_present,
                "strata_sampled": strata_sampled,
                "live_script_hashes": lge.script_source_hashes(),
                "live_lg_registry_sha256": lgfp.live_lg_registry_sha256(),
                "live_registry_sha256": {
                    "t1": reg_sha,
                    "a4": lge._a4_registry_sha256(reg_sha, app_sha),
                },
                "sampled_key_digests": [item.key_digest for item in sampled],
                "results": results,
                "passed": True,
            }
            rpath = root / "refit_check_receipt.json"
            rpath.write_text(json.dumps(rpayload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            # 1. Pinned publish PkgH & PkgJ (with shrunk H24.xs + PkgH-B).
            pkgh_out = root / "pkgh"
            pkgj_out = root / "pkgj"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=seeds, cells=pkgh_cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY,
                fold_cache=folds, fit_revision_manifest=mpath, refit_check_receipt=rpath,
                readings_hook=None,
            )
            lge.publish_package(
                "PkgJ", work, pkgj_out, seeds=seeds, cells=pkgj_cells,
                t1_a3_manifest=a3_mpath, prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
                fit_revision_manifest=mpath, refit_check_receipt=rpath,
                readings_hook=None,
            )

            # 2. Audit both bundles via API and via lg_audit CLI (must fail without pin, pass with pin).
            self.assertEqual(
                lga.main([
                    str(pkgh_out), "--t1-a3-manifest", str(a3_mpath), "--work-root", str(work),
                    "--fit-revision-manifest", str(mpath), "--refit-check-receipt", str(rpath),
                ]),
                0,
            )
            self.assertEqual(
                lga.main([
                    str(pkgj_out), "--t1-a3-manifest", str(a3_mpath), "--work-root", str(work),
                    "--prior-bundle", f"PkgH={pkgh_out}",
                    "--fit-revision-manifest", str(mpath), "--refit-check-receipt", str(rpath),
                ]),
                0,
            )
            self.assertEqual(
                lga.main([str(pkgh_out), "--t1-a3-manifest", str(a3_mpath), "--work-root", str(work)]),
                1,
            )

            # 3. Lead derivation refuses pinned bundles without pin/receipt, succeeds with pin/receipt.
            lead_dir = root / "leads"
            with self.assertRaises(lge.ReplicationGateError):
                lge.build_lead_list(
                    pkgh_out, pkgj_out, root / "leads_nopin",
                    t1_a3_manifest_path=a3_mpath, work_root=work,
                )
            sealed = lge.build_lead_list(
                pkgh_out, pkgj_out, lead_dir,
                t1_a3_manifest_path=a3_mpath, work_root=work,
                fit_revision_manifest=mpath, refit_check_receipt=rpath,
            )
            self.assertGreater(len(sealed.leads), 0)  # type: ignore[attr-defined]

            # 4. Seal run manifest refuses without pin/receipt, succeeds with pin/receipt.
            rm_path = root / "run_manifest.json"
            approval_sha = "7" * 64
            with self.assertRaises(lge.ReplicationGateError):
                lge.seal_run_manifest(
                    root / "rm_nopin.json",
                    approved=True,
                    approval_digest=approval_sha,
                    lead_list_dir=lead_dir,
                    discovery_manifests={"PkgH": pkgh_out / "manifest.json", "PkgJ": pkgj_out / "manifest.json"},
                    t1_a3_manifest_path=a3_mpath,
                    work_root=work,
                )
            lge.seal_run_manifest(
                rm_path,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=lead_dir,
                discovery_manifests={"PkgH": pkgh_out / "manifest.json", "PkgJ": pkgj_out / "manifest.json"},
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )

            # 5. Dispatch authorization refuses without pin/receipt, succeeds with pin/receipt.
            auth_nopin = lge.ReplicationAuth(
                rm_path,
                pkgh_out / "manifest.json",
                pkgj_out / "manifest.json",
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
            )
            with self.assertRaises(lge.ReplicationGateError):
                lge.verify_replication_auth(auth_nopin)

            auth_ok = lge.ReplicationAuth(
                rm_path,
                pkgh_out / "manifest.json",
                pkgj_out / "manifest.json",
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            state = lge.verify_replication_auth(auth_ok)
            self.assertIsNotNone(state.a4_approval)

            # Authorize an actual replication seed 21 unit from an elected lead; reject an unelected unit.
            import lg_readings as lgread

            first_lead = sealed.leads[0]  # type: ignore[attr-defined]
            lead_gen = first_lead.generator.split(",")[0]
            lead_reg = first_lead.regime if first_lead.kind == "effect" else "moderate"
            lead_lv = lgread._levels_from_canonical(first_lead.cell.split("@", 1)[0])
            lead_pair = lgr.cell_fit_keys(lead_lv, lead_gen, lead_reg, sample_size=first_lead.sample_size_a)
            assert lead_pair is not None
            rep_fk = lead_pair[0][0] if lead_pair[0] else lead_pair[1][0]
            auth_unit = lge.work_unit_for_fit_key(rep_fk, 21, tier="A4-Rep")
            lge._authorize_replication_unit(auth_unit, auth_ok, state)

            unauth_pair = lgr.cell_fit_keys(j_named["A11.G=none"], "screened", "moderate", sample_size=syn.B)
            assert unauth_pair is not None
            unauth_unit = lge.work_unit_for_fit_key(unauth_pair[0][0], 21, tier="A4-Rep")
            with self.assertRaises(lge.ReplicationGateError):
                lge._authorize_replication_unit(unauth_unit, auth_ok, state)

            # 6. build_replication_evidence accepts fit_revision_manifest + refit_check_receipt.
            ev = lge.build_replication_evidence(
                lead_dir,
                work,
                expected_sha256=sealed.lead_list_sha256,  # type: ignore[attr-defined]
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertIsNotNone(ev)

    def test_sol1_rejects_mislabeled_tier_mismatched_live_status_and_unsampled_payload_tamper(
        self,
    ) -> None:
        """Sol CRITICAL 1: receipt entry labels/shas & unsampled checkpoint payloads are verified."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = self._copy_pinned_work(root / "work")
            out_dir = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work,
                out_dir,
                sample_size=50,
                rng_seed=19,
                registry=_SUB_REG,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
            )
            self.assertTrue(receipt["passed"])
            mpath = out_dir / "fit_revision_manifest.json"
            rpath = out_dir / "refit_check_receipt.json"
            mc_id = lge.machine_class_id(self._mc)
            live_scripts = lge.script_source_hashes()
            reg_sha = lgm.registry_sha256(_SUB_REG)
            a4_reg_sha = lge._a4_registry_sha256(
                reg_sha, lge.applicability_sha256(lge.build_applicability(_SUB_REG))
            )

            def _verify_custom_receipt(mutator) -> None:
                payload = json.loads(rpath.read_text(encoding="utf-8"))
                mutator(payload)
                bad_rpath = root / "bad_receipt.json"
                bad_rpath.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                with self.assertRaises(lgfp.FitPinError):
                    lgfp.verify_refit_check_receipt(
                        mpath,
                        bad_rpath,
                        work_root=work,
                        machine_class_id=mc_id,
                        live_script_hashes=live_scripts,
                        live_t1_reg_sha=reg_sha,
                        live_a4_reg_sha=a4_reg_sha,
                    )

            # (a) Relabeling entry tier (Sol's probe: T1 checkpoint relabeled as PkgJ) -> rejected.
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("tier", "PkgJ"))
            # (b) Relabeling entry kind -> rejected.
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("kind", "inner"))
            # (c) Non-null reason on a passing entry -> rejected.
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("reason", "forged"))
            # (d) Live init/trained/status fields disagreeing with stored row -> rejected.
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("live_init_sha", "0" * 64))
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("live_trained_sha", "0" * 64))
            _verify_custom_receipt(lambda d: d["results"][0].__setitem__("live_status", "failed"))
            # (e) Tampering tiers_sampled or strata_sampled -> rejected.
            _verify_custom_receipt(lambda d: d.__setitem__("tiers_sampled", ["PkgJ"]))
            _verify_custom_receipt(lambda d: d.__setitem__("strata_sampled", [["PkgJ", "full"]]))

            # (f) Tampering an unsampled checkpoint's arrays.npz WITHOUT updating meta.json -> rejected.
            sampled_set = set(receipt["sampled_key_digests"])
            unsampled_cdir = next(
                c for c in _iter_checkpoint_dirs(work) if c.name not in sampled_set
            )
            work_bad_arr = root / "work_bad_arr"
            shutil.copytree(work, work_bad_arr)
            bad_arr_path = lge.checkpoint_dir(work_bad_arr, unsampled_cdir.name) / "arrays.npz"
            bad_arr_path.write_bytes(bad_arr_path.read_bytes() + b"\x00")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_bad_arr,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )
            with self.assertRaises(lgfp.FitPinError):
                lgfp.build_fit_revision_manifest(work_bad_arr)

            # (g) Tampering an unsampled checkpoint's row.json WITHOUT updating meta.json -> rejected.
            work_bad_row = root / "work_bad_row"
            shutil.copytree(work, work_bad_row)
            bad_row_path = lge.checkpoint_dir(work_bad_row, unsampled_cdir.name) / "row.json"
            bad_row_path.write_text(bad_row_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_bad_row,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

            # (h) Tampering an unsampled checkpoint's readings.json (or injecting unauthenticated one) -> rejected.
            work_bad_readings = root / "work_bad_readings"
            shutil.copytree(work, work_bad_readings)
            r_cdir = lge.checkpoint_dir(work_bad_readings, unsampled_cdir.name)
            r_file = r_cdir / "readings.json"
            if r_file.is_file():
                r_file.write_text('{"tampered": true}\n', encoding="utf-8")
            else:
                r_file.write_text('{"injected": true}\n', encoding="utf-8")
            with self.assertRaises(lgfp.FitPinError):
                lgfp.verify_refit_check_receipt(
                    mpath,
                    rpath,
                    work_root=work_bad_readings,
                    machine_class_id=mc_id,
                    live_script_hashes=live_scripts,
                    live_t1_reg_sha=reg_sha,
                    live_a4_reg_sha=a4_reg_sha,
                )

    def test_failed_error_cell_publish_audit_and_refit_check(self) -> None:
        """Real failed_error cell (H*.E=dir on screened/nonlin): publish, audit, tamper check, and refit-check."""
        from tests.tooling.test_lg_experiment import (
            _N_TEST_TINY,
            _seed_package_fixture,
            _write_minimal_t1_bundle_manifest,
        )
        exp_n_test = _N_TEST_TINY

        target_cstr = "X.dir.lin.s0.t.x.a1.gat.d16.h1.b2.e1.u0.rjt.n0.z.t0.p0.r0"
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        h_named = lgr.package_h_named_cells()
        fail_cell = h_by_cstr[target_cstr]
        h_star = h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named["H*"]))]
        seeds = lgs.CONFIRM_SEEDS

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_dir = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(
                work, seeds=seeds, pkgh_cells=(fail_cell, h_star), pkgj_cells=()
            )
            mc_id = lge.machine_class_id(mc)

            # Fit H*.E=dir with the real fitter on screened & nonlin across all 10 CONFIRM_SEEDS.
            real_failed_units: list[lge.WorkUnit] = []
            for gen in ("screened", "nonlin"):
                for reg in lgr.REGIMES:
                    pair = lgr.cell_fit_keys(fail_cell.levels, gen, reg, sample_size=syn.B)
                    assert pair is not None
                    fk = pair[0][0]
                    for s in seeds:
                        u = lge._bind_unit(
                            lge.work_unit_for_fit_key(fk, s, levels=fail_cell.levels), None, exp_n_test
                        )
                        cdir = lge.checkpoint_dir(work, lge.key_digest(u, mc_id))
                        if cdir.exists():
                            shutil.rmtree(cdir)
                        real_failed_units.append(u)
            lge.run_work_units(
                real_failed_units, work, cfg=None, n_test=exp_n_test, machine_class=mc, fold_cache=folds
            )

            # Confirm all 60 real fits failed with ValueError at epoch 1 and capture real pred_ols_start per fold.
            real_ols_by_fold: dict[tuple[str, str, int, int], np.ndarray] = {}
            failed_digests: list[str] = []
            for u in real_failed_units:
                d = lge.key_digest(u, mc_id)
                failed_digests.append(d)
                cdir = lge.checkpoint_dir(work, d)
                r_obj = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
                self.assertEqual(r_obj["status"], "failed_error")
                self.assertEqual(r_obj["error_type"], "ValueError")
                self.assertEqual(r_obj["epoch_failed"], 1)
                self.assertIsNone(r_obj["trained_sha"])
                self.assertFalse((cdir / "readings.json").exists())
                with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
                    real_ols_by_fold[(u.generator, u.regime, u.seed, u.n_train)] = npz["pred_ols_start"].copy()

            # Align synthetic sibling checkpoints on screened/nonlin folds to the real float32 pred_ols_start.
            for mfile in (work / "checkpoints").rglob("meta.json"):
                cdir = mfile.parent
                row_obj = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
                if row_obj["status"] != "ok":
                    continue
                meta_obj = json.loads(mfile.read_text(encoding="utf-8"))
                fid = (row_obj["generator"], row_obj["regime"], int(row_obj["seed"]), int(meta_obj["n_train"]))
                if fid not in real_ols_by_fold:
                    continue
                with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
                    arrs = {k: npz[k].copy() for k in npz.files}
                arrs["pred_ols_start"] = real_ols_by_fold[fid]
                sc = lge._score_metrics(
                    lge._ScoreInputs(
                        row_obj["regime"],
                        arrs["y_test"],
                        arrs["pred_ols_start"],
                        arrs["pred_oracle"],
                        arrs["pred_raw"],
                        arrs["pred_calibrated"],
                    )
                )
                for field in (
                    "mse_raw",
                    "mse_calibrated",
                    "mse_ols_start",
                    "mse_oracle",
                    "ratio",
                    "ratio_calibrated",
                    "share",
                    "share_calibrated",
                ):
                    row_obj[field] = getattr(sc, field)
                rb = (json.dumps(row_obj, sort_keys=True, indent=2) + "\n").encode("utf-8")
                ab = lge._arrays_to_npz_bytes(arrs)
                (cdir / "row.json").write_bytes(rb)
                (cdir / "arrays.npz").write_bytes(ab)
                meta_obj["row_sha256"] = hashlib.sha256(rb).hexdigest()
                meta_obj["arrays_sha256"] = hashlib.sha256(ab).hexdigest()
                mfile.write_text(json.dumps(meta_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_dir, work_root=work, seeds=seeds, n_test=exp_n_test)
            a3_mpath = a3_dir / "t1_a3_manifest.json"

            # 1. Publish PkgH with H*.E=dir failed on all 10 seeds on screened & nonlin.
            pkgh_out = root / "pkgh_out"
            man = lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=seeds,
                cells=(fail_cell, h_star),
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=exp_n_test,
                fold_cache=folds,
            )
            self.assertEqual(man["verdicts"][target_cstr]["gates"], {"X-M": "failed_fit", "X-S": "failed_fit", "X-N": "failed_fit"})
            self.assertFalse(man["verdicts"][target_cstr]["exploratory_supported"])
            for gen in ("screened", "nonlin"):
                self.assertEqual(man["verdicts"][target_cstr]["per_generator"][gen]["X-M"], "failed_fit")
                for reg in lgr.REGIMES:
                    eid = f"PkgH:h_variant:H*.E=dir_vs_H*:{gen}:{reg}"
                    eff_rec = man["effects_summary"]["evaluated"][eid]
                    self.assertEqual(eff_rec["status"], "failed_fit")
                    self.assertEqual(eff_rec["n_failed_seeds"], len(seeds))
                    self.assertEqual(eff_rec["n_seeds"], 0)
            with (pkgh_out / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                failed_csv_rows = [r for r in csv.DictReader(fh) if r["status"] == "failed_error"]
            self.assertEqual(len(failed_csv_rows), 60)
            self.assertTrue(all(r["error_type"] == "ValueError" and r["epoch_failed"] == "1" for r in failed_csv_rows))
            readings = json.loads((pkgh_out / "readings.json").read_text(encoding="utf-8"))
            self.assertEqual(
                readings["pair_readings"][target_cstr]["screened"]["moderate"][str(seeds[0])],
                {"status": "failed_fit"},
            )

            # 2. Audit passes on the genuine bundle + work_root.
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 3. Post-seal tampering of failed_error status/error_type/epoch_failed on disk fails audit.
            sample_fd = failed_digests[0]
            for field, new_val, update_meta_status in (
                ("status", "failed_nonfinite", True),
                ("error_type", "RuntimeError", False),
                ("epoch_failed", 2, False),
            ):
                bad_work = root / f"bad_work_{field}"
                shutil.copytree(work, bad_work)
                cdir = lge.checkpoint_dir(bad_work, sample_fd)
                r_obj = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
                r_obj[field] = new_val
                rb = (json.dumps(r_obj, sort_keys=True, indent=2) + "\n").encode("utf-8")
                (cdir / "row.json").write_bytes(rb)
                m_obj = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
                if update_meta_status:
                    m_obj["status"] = new_val
                m_obj["row_sha256"] = hashlib.sha256(rb).hexdigest()
                (cdir / "meta.json").write_text(json.dumps(m_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                with self.assertRaises(lga.AuditError):
                    lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=bad_work)

            # 4. refit-check sampling real failed_error checkpoints reproduces the exact same failure.
            work_rf = root / "work_rf"
            lge.run_work_units(
                real_failed_units, work_rf, cfg=None, n_test=exp_n_test, machine_class=mc, fold_cache=folds
            )
            _retag_work_dir_to_pinned(work_rf)
            rf_out = root / "refit_out"
            receipt, _ = lgfp.run_refit_check(
                work_rf,
                rf_out,
                sample_size=50,
                rng_seed=3,
                workers=2,
                machine_class=mc,
                fold_cache=folds,
            )
            self.assertTrue(receipt["passed"])
            failed_entries = [e for e in receipt["results"] if e["stored_status"] == "failed_error"]
            self.assertEqual(len(failed_entries), 50)
            self.assertTrue(all(e["live_status"] == "failed_error" and e["passed"] is True for e in failed_entries))
            pin = lgfp.verify_refit_check_receipt(
                rf_out / "fit_revision_manifest.json",
                rf_out / "refit_check_receipt.json",
                work_root=work_rf,
                machine_class_id=mc_id,
                live_script_hashes=lge.script_source_hashes(),
            )
            self.assertEqual(pin.manifest.checkpoint_count, 60)

            # Tampering stored error_type on a sampled failed_error checkpoint fails refit-check.
            work_rf_bad = root / "work_rf_bad"
            shutil.copytree(work_rf, work_rf_bad)
            tamper_kd = str(receipt["sampled_key_digests"][0])
            tcdir = lge.checkpoint_dir(work_rf_bad, tamper_kd)
            tr_obj = json.loads((tcdir / "row.json").read_text(encoding="utf-8"))
            tr_obj["error_type"] = "RuntimeError"
            trb = (json.dumps(tr_obj, sort_keys=True, indent=2) + "\n").encode("utf-8")
            (tcdir / "row.json").write_bytes(trb)
            tm_obj = json.loads((tcdir / "meta.json").read_text(encoding="utf-8"))
            tm_obj["row_sha256"] = hashlib.sha256(trb).hexdigest()
            (tcdir / "meta.json").write_text(json.dumps(tm_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            bad_rec, _ = lgfp.run_refit_check(
                work_rf_bad,
                root / "refit_out_bad",
                sample_size=50,
                rng_seed=3,
                machine_class=mc,
                fold_cache=folds,
            )
            self.assertFalse(bad_rec["passed"])


if __name__ == "__main__":
    unittest.main()
