"""TDD tests for fit-revision pin manifest, refit-check receipt, publish/audit acceptance, and worker protection."""
from __future__ import annotations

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

            # 2. Receipt generated for work_a used against work_b -> rejected.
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
            rpayload = {
                "schema_version": lgfp.REFIT_CHECK_RECEIPT_SCHEMA,
                "fit_revision_manifest_sha256": manifest_sha,
                "work_root": str(work.resolve()),
                "machine_class_id": lge.machine_class_id(mc),
                "rng_seed": 7,
                "sample_size": len(sampled),
                "tiers_present": list(manifest_obj.tiers_present),
                "tiers_sampled": sorted({r["tier"] for r in results}),
                "live_script_hashes": lge.script_source_hashes(),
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
            rpath = refit_out / "refit_check_receipt.json"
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

            # 4. Resume WITH valid receipt: remove one non-sampled checkpoint so worker has 1 missing unit.
            sampled_set = set(receipt["sampled_key_digests"])
            mc_id = lge.machine_class_id(self._mc)
            drop_unit = next(
                u for u in self._t1_units
                if u.kind == "full" and lge.key_digest(u, mc_id) not in sampled_set
            )
            drop_digest = lge.key_digest(drop_unit, mc_id)
            shutil.rmtree(lge.checkpoint_dir(work, drop_digest))

            summary = lge.run_work_units(
                self._t1_units,
                work,
                registry=_SUB_REG,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                machine_class=self._mc,
                fold_cache=self._fold_cache,
                fit_revision_manifest=mpath,
                refit_check_receipt=rpath,
            )
            self.assertEqual(summary.executed, 1)
            self.assertEqual(summary.skipped_committed, len(self._t1_units) - 1)
            self.assertEqual(summary.corrupt, ())

            # Every previously pinned checkpoint is byte-for-byte untouched (never refit/replaced).
            after = _snapshot_meta_bytes(work)
            for digest, orig_bytes in before.items():
                if digest == drop_digest:
                    continue
                self.assertEqual(after[digest], orig_bytes, f"pinned checkpoint {digest} was modified!")
            # The newly fitted checkpoint carries LIVE script_hashes.
            new_meta = json.loads((lge.checkpoint_dir(work, drop_digest) / "meta.json").read_text())
            self.assertEqual(new_meta["script_hashes"], lge.script_source_hashes())

            # Publishing the resumed work dir (pinned + newly fitted live checkpoint) succeeds!
            pub_resumed = root / "pub_resumed"
            lge.publish(
                work,
                pub_resumed,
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


if __name__ == "__main__":
    unittest.main()
