"""Unit tests for the standalone numpy-only bundle auditor (lg_audit.py)."""
from __future__ import annotations

import ast
import csv
from dataclasses import asdict, replace
import hashlib
import io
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
import lg_models as lgm  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

from tests.tooling.test_lg_experiment import (  # noqa: E402
    _B_TINY,
    _N_TEST_TINY,
    _seed_package_fixture,
    _seed_synthetic_checkpoints,
    _write_minimal_t1_bundle_manifest,
)


def _refresh_file_sha(bundle_dir: Path, filename: str) -> None:
    """Update manifest.json's file_sha256 for ``filename`` so downstream semantic checks are exercised."""
    mpath = bundle_dir / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["file_sha256"][filename] = hashlib.sha256((bundle_dir / filename).read_bytes()).hexdigest()
    mpath.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # type: ignore[arg-type]
    path.write_bytes(buf.getvalue())


def _publish_fixture(
    root: Path,
    cell_names: tuple[str, ...] = ("A00", "A01", "A11", "R1", "G00", "Gq10", "G01", "G11", "P11", "PL0", "S-d32"),
    *,
    seeds: tuple[int, ...] = lgs.CONFIRM_SEEDS,
    failed_cell: tuple[int, str, str, str, str] | None = None,
    skip_predicate: object = None,
    allow_incomplete: bool = False,
) -> Path:
    sub_reg = tuple(lgm.cell_spec(n) for n in cell_names)
    work_root = root / "work"
    out_dir = root / "bundle"
    folds = _seed_synthetic_checkpoints(
        work_root, sub_reg, seeds, failed_cell=failed_cell, skip_predicate=skip_predicate
    )
    lge.publish(
        work_root,
        out_dir,
        seeds=seeds,
        registry=sub_reg,
        fold_cache=folds,
        n_train=_B_TINY,
        n_test=_N_TEST_TINY,
        allow_incomplete=allow_incomplete,
    )
    return out_dir


def _relabel_bundle_status_consistently(
    bundle: Path,
    new_status: str,
    new_marker: str,
    *,
    n_train: int | None = None,
    n_test: int | None = None,
) -> None:
    """Relabel publication_status, regenerate summaries, refresh file hashes, and swap marker."""
    mpath = bundle / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["publication_status"] = new_status
    if n_train is not None:
        manifest["n_train"] = n_train
    if n_test is not None:
        manifest["n_test"] = n_test
    with (bundle / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sub_reg = tuple(
        lgm.CellSpec(
            name=str(s["name"]),
            registry=str(s["registry"]),
            encoder=str(s["encoder"]),
            readout=str(s["readout"]),
            attention=str(s["attention"]),
            tiers=str(s["tiers"]),
            hidden=int(s["hidden"]),
            generators=tuple(str(g) for g in s["generators"]),
            control=(
                s["control"]
                if s["control"] is None or isinstance(s["control"], str)
                else tuple((str(p[0]), str(p[1])) for p in s["control"])
            ),
            options=tuple((str(p[0]), p[1]) for p in s["options"]),
            status=str(s["status"]),
            pc2_variant=str(s["pc2_variant"]),
            base_cell=s["base_cell"],
        )
        for s in manifest["registry"]
    )
    verdicts = lge.evaluate_gates(
        [r for r in rows if r["registry"] != "control"],
        registry=sub_reg,
        incomplete=new_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE ")),
    )
    sum_csv, sum_md = lge.render_a1_summaries(
        rows,
        registry=sub_reg,
        verdicts=verdicts,
        publication_status=new_status,
        seeds=tuple(int(s) for s in manifest["published_seeds"]),
    )
    (bundle / "summary.csv").write_text(sum_csv, encoding="utf-8")
    (bundle / "summary.md").write_text(sum_md, encoding="utf-8")
    for fname in ("summary.csv", "summary.md"):
        manifest["file_sha256"][fname] = hashlib.sha256((bundle / fname).read_bytes()).hexdigest()
    mpath.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    for old_marker in ("COMPLETE", "FIXTURE_COMPLETE", "INCOMPLETE"):
        mp = bundle / old_marker
        if mp.exists():
            mp.unlink()
    (bundle / new_marker).write_text(f"{new_status}\n", encoding="utf-8")


def _edit_pred_keeping_bundle_consistent(bundle: Path, prefix: str, delta: float) -> None:
    """Perturb one row's predictions and refresh rows.csv, summaries, verdicts and manifest hashes."""
    reg_name, gen, regime, seed_tok, cell, cut = prefix.split("__")
    seed = int(seed_tok.removeprefix("seed"))
    with np.load(bundle / "arrays.npz", allow_pickle=False) as npz:
        arrs = {k: npz[k].copy() for k in npz.files}
    alt = arrs[f"{prefix}__pred_raw"] + delta
    arrs[f"{prefix}__pred_raw"] = alt
    arrs[f"{prefix}__pred_calibrated"] = alt.copy()
    _save_npz(bundle / "arrays.npz", arrs)

    y = arrs[f"{prefix}__y_test"]
    ols = arrs[f"{prefix}__pred_ols_start"]
    ora = arrs[f"{prefix}__pred_oracle"]
    m = lge._score_metrics(lge._ScoreInputs(regime, y, ols, ora, alt, alt))
    with (bundle / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        cols = list(rows[0].keys())
    for r in rows:
        if (r["registry"], r["generator"], r["regime"], int(r["seed"]), r["cell"], r["cut"]) == (
            reg_name, gen, regime, seed, cell, cut
        ):
            r["mse_raw"] = lge._fmt_float(m.mse_raw)
            r["mse_calibrated"] = lge._fmt_float(m.mse_calibrated)
            r["ratio"] = lge._fmt_float(m.ratio)
            r["ratio_calibrated"] = lge._fmt_float(m.ratio_calibrated)
            r["share"] = lge._fmt_float(m.share)
            r["share_calibrated"] = lge._fmt_float(m.share_calibrated)
    with (bundle / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    mpath = bundle / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    sub_reg = tuple(lgm.cell_spec(str(s["name"])) for s in manifest["registry"])
    verdicts = lge.evaluate_gates([r for r in rows if r["registry"] != "control"], registry=sub_reg)
    sum_csv, sum_md = lge.render_a1_summaries(
        rows,
        registry=sub_reg,
        verdicts=verdicts,
        publication_status=str(manifest["publication_status"]),
        seeds=tuple(int(s) for s in manifest["published_seeds"]),
    )
    (bundle / "summary.csv").write_text(sum_csv, encoding="utf-8")
    (bundle / "summary.md").write_text(sum_md, encoding="utf-8")
    manifest["verdicts"] = {
        k: {
            "cell": v.cell,
            "registry": v.registry,
            "status": v.status,
            "track": v.track,
            "gates": dict(v.gates),
            "passed": v.passed,
            "criterion_changed_post_result": v.criterion_changed_post_result,
            "confirmatory": v.confirmatory,
        }
        for k, v in verdicts.items()
    }
    for fname in ("rows.csv", "folds.csv", "arrays.npz", "summary.csv", "summary.md"):
        manifest["file_sha256"][fname] = hashlib.sha256((bundle / fname).read_bytes()).hexdigest()
    mpath.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")


class LgAuditTests(unittest.TestCase):
    _shared_tmp: tempfile.TemporaryDirectory[str]
    _base_confirm_full: Path
    _base_confirm_pair: Path
    _base_confirm_graph: Path

    @classmethod
    def setUpClass(cls) -> None:
        syn.configure_cpu()
        cls._shared_tmp = tempfile.TemporaryDirectory()
        base = Path(cls._shared_tmp.name)
        cls._base_confirm_full = _publish_fixture(base / "full")
        cls._base_confirm_pair = _publish_fixture(base / "pair", cell_names=("A00", "A11"))
        cls._base_confirm_graph = _publish_fixture(
            base / "graph", cell_names=("A00", "G00", "G20", "G10", "G01", "G11")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_tmp.cleanup()

    def setUp(self) -> None:
        syn.configure_cpu()

    @staticmethod
    def _copy_bundle(src: Path, dst: Path) -> Path:
        shutil.copytree(src, dst)
        return dst

    def test_lg_audit_imports_only_stdlib_and_numpy(self) -> None:
        src = (PROJECT / "scripts" / "diagnostics" / "lg_audit.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_roots = {
            "lg_experiment",
            "lg_models",
            "lg_synthetic",
            "d066_synthetic",
            "d066_paired",
            "d066_leakdown",
            "torch",
            "abacus_core",
            "pandas",
            "scipy",
        }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported.isdisjoint(forbidden_roots),
            f"lg_audit must be numpy+stdlib only, found forbidden imports: {imported & forbidden_roots}",
        )
        self.assertIn("numpy", imported)

    def test_audit_passes_on_complete_confirm_bundle_including_r1_and_cli(self) -> None:
        report = lga.audit_bundle(self._base_confirm_full)
        self.assertEqual(report.publication_status, "FIXTURE_COMPLETE")
        self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Path"], "not_applicable")
        self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Bypass"], "not_applicable")
        self.assertEqual(report.verdicts["Gq10:legacy"]["gates"]["Path"], "not_applicable")
        self.assertTrue(report.verdicts["A11:legacy"]["passed"])
        self.assertFalse(report.verdicts["R1:legacy"]["passed"])
        self.assertEqual(lga.main([str(self._base_confirm_full)]), 0)

    def test_audit_passes_on_official_full_t1_registry_complete_bundle(self) -> None:
        self.assertEqual(lga._FULL_T1_REGISTRY_SHA256, lgm.registry_sha256(lgm.REGISTRY))
        self.assertEqual(lga._PROD_N_TRAIN, syn.B)
        self.assertEqual(lga._PROD_N_TEST, syn.N_TEST)
        self.assertEqual(dict(lga._PROD_FIT_CONFIG), asdict(syn.DEFAULT_FIT_CONFIG))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Full 29-cell registry at tiny dims publishes as FIXTURE_DEV_COMPLETE and audits clean.
            work_tiny = root / "work_tiny"
            bundle_tiny = root / "bundle_tiny"
            folds_tiny = _seed_synthetic_checkpoints(work_tiny, lgm.REGISTRY, lgs.DEV_SEEDS)
            lge.publish(
                work_tiny,
                bundle_tiny,
                seeds=lgs.DEV_SEEDS,
                registry=lgm.REGISTRY,
                fold_cache=folds_tiny,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            self.assertTrue((bundle_tiny / "FIXTURE_COMPLETE").is_file())
            self.assertFalse((bundle_tiny / "COMPLETE").exists())
            rep_tiny = lga.audit_bundle(bundle_tiny)
            self.assertEqual(rep_tiny.publication_status, "FIXTURE_DEV_COMPLETE")
            self.assertEqual(len(rep_tiny.verdicts), 2 * len(lgm.REGISTRY))

            # Relabelling tiny full-registry bundle consistently to DEV_COMPLETE must fail marker check.
            bundle_tiny_bad = self._copy_bundle(bundle_tiny, root / "tiny_bad")
            _relabel_bundle_status_consistently(bundle_tiny_bad, "DEV_COMPLETE", "COMPLETE")
            with self.assertRaisesRegex(lga.AuditError, "canonical registry / production config"):
                lga.audit_bundle(bundle_tiny_bad)

            # 2. Canonical 29-cell registry with production dims & DEFAULT_FIT_CONFIG passes official DEV_COMPLETE.
            bundle_prod = self._copy_bundle(bundle_tiny, root / "prod_ok")
            _relabel_bundle_status_consistently(
                bundle_prod, "DEV_COMPLETE", "COMPLETE", n_train=syn.B, n_test=syn.N_TEST
            )
            rep_prod = lga.audit_bundle(bundle_prod)
            self.assertEqual(rep_prod.publication_status, "DEV_COMPLETE")
            self.assertEqual(len(rep_prod.verdicts), 2 * len(lgm.REGISTRY))

            # 3. Same 29 names with one altered option gets FIXTURE_DEV_COMPLETE and passes audit.
            alt_reg = tuple(
                replace(s, options=(("heads", 3),)) if s.name == "S-h2" else s
                for s in lgm.REGISTRY
            )
            work_alt = root / "work_alt"
            bundle_alt = root / "bundle_alt"
            _seed_synthetic_checkpoints(work_alt, alt_reg, lgs.DEV_SEEDS, folds_override=folds_tiny)
            lge.publish(
                work_alt,
                bundle_alt,
                seeds=lgs.DEV_SEEDS,
                registry=alt_reg,
                fold_cache=folds_tiny,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            rep_alt = lga.audit_bundle(bundle_alt)
            self.assertEqual(rep_alt.publication_status, "FIXTURE_DEV_COMPLETE")

            # Even with production dims and consistent summaries, altered-option registry cannot claim DEV_COMPLETE.
            _relabel_bundle_status_consistently(
                bundle_alt, "DEV_COMPLETE", "COMPLETE", n_train=syn.B, n_test=syn.N_TEST
            )
            with self.assertRaisesRegex(lga.AuditError, "canonical registry / production config"):
                lga.audit_bundle(bundle_alt)

    def test_audit_handles_terminal_failure_and_incomplete_bundle_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle_fail = _publish_fixture(
                Path(tmp) / "f",
                cell_names=("A00", "A01", "A11"),
                failed_cell=(11, "known1hop", "strong", "A11", "full"),
            )
            rep = lga.audit_bundle(bundle_fail)
            self.assertEqual(rep.verdicts["A11:legacy"]["gates"]["L-strong"], "failed_fit")
            self.assertTrue(rep.verdicts["A01:legacy"]["passed"])

            bundle_inc = _publish_fixture(
                Path(tmp) / "inc",
                cell_names=("A00", "A11"),
                skip_predicate=lambda u: u.seed > 13,
                allow_incomplete=True,
            )
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle_inc)
            rep_inc = lga.audit_bundle(bundle_inc, allow_incomplete=True)
            self.assertEqual(rep_inc.publication_status, "FIXTURE_INCOMPLETE 3/10")
            self.assertEqual(rep_inc.verdicts["A11:legacy"]["gates"]["N1"], "unevaluated_incomplete")

    def test_audit_fails_on_permuted_y_test_alone_and_joint_permutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Permute y_test alone within a key.
            b1 = self._copy_bundle(self._base_confirm_pair, Path(tmp) / "b1")
            with np.load(b1 / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            prefix = "architecture__known1hop__strong__seed11__A11__full"
            arrs[f"{prefix}__y_test"] = arrs[f"{prefix}__y_test"][::-1].copy()
            _save_npz(b1 / "arrays.npz", arrs)
            _refresh_file_sha(b1, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b1)

            # 2. Permute y_test and ALL predictions jointly (identical MSEs!) -> still fails pre-fit digest.
            b2 = self._copy_bundle(self._base_confirm_pair, Path(tmp) / "b2")
            with np.load(b2 / "arrays.npz", allow_pickle=False) as npz:
                arrs2 = {k: npz[k].copy() for k in npz.files}
            for arr_name in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated"):
                arrs2[f"{prefix}__{arr_name}"] = arrs2[f"{prefix}__{arr_name}"][::-1].copy()
            _save_npz(b2 / "arrays.npz", arrs2)
            _refresh_file_sha(b2, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b2)

    def test_audit_fails_on_pred_oracle_mismatch_and_screened_core_source_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. pred_oracle differs between A00 and A11 on the same fold.
            b1 = self._copy_bundle(self._base_confirm_pair, Path(tmp) / "b1")
            with np.load(b1 / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            arrs["architecture__known1hop__strong__seed11__A11__full__pred_oracle"] += 0.25
            _save_npz(b1 / "arrays.npz", arrs)
            _refresh_file_sha(b1, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b1)

            # 2. screened fold core_source disagrees with edge_is_fallback_count.
            b2 = self._copy_bundle(self._base_confirm_graph, Path(tmp) / "b2")
            with (b2 / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
                frows = list(csv.DictReader(fh))
                fcols = list(frows[0].keys())
            for fr in frows:
                if fr["generator"] == "screened":
                    fr["core_source"] = "fallback" if fr["core_source"] == "discovery" else "discovery"
                    break
            with (b2 / "folds.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fcols, lineterminator="\n")
                w.writeheader()
                w.writerows(frows)
            _refresh_file_sha(b2, "folds.csv")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b2)

    def test_audit_regenerates_a1_summaries_and_diag_edit_changes_no_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._copy_bundle(self._base_confirm_pair, Path(tmp) / "b")
            rep_before = lga.audit_bundle(bundle)

            # Editing a diag_* column to another finite float leaves verdicts and summaries unchanged.
            with (bundle / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
                cols = list(rows[0].keys())
            rows[0]["diag_c"] = "123.456"
            with (bundle / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            _refresh_file_sha(bundle, "rows.csv")
            rep_after = lga.audit_bundle(bundle)
            self.assertEqual(rep_before.verdicts, rep_after.verdicts)

            # Non-finite diag_* on an ok row fails audit.
            rows[0]["diag_c"] = "nan"
            with (bundle / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            _refresh_file_sha(bundle, "rows.csv")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)

            # Restore finite diag_c, then tamper 1 byte in summary.csv and summary.md (even with updated hash).
            rows[0]["diag_c"] = "0.42"
            with (bundle / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            _refresh_file_sha(bundle, "rows.csv")

            orig_csv = (bundle / "summary.csv").read_bytes()
            (bundle / "summary.csv").write_bytes(orig_csv + b" ")
            _refresh_file_sha(bundle, "summary.csv")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)
            (bundle / "summary.csv").write_bytes(orig_csv)
            _refresh_file_sha(bundle, "summary.csv")

            orig_md = (bundle / "summary.md").read_bytes()
            (bundle / "summary.md").write_bytes(orig_md + b" ")
            _refresh_file_sha(bundle, "summary.md")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)

    def test_audit_fails_on_tampered_verdict_and_missing_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._copy_bundle(self._base_confirm_pair, Path(tmp) / "b")
            mpath = bundle / "manifest.json"
            orig_manifest = mpath.read_text(encoding="utf-8")

            # Tamper verdict in manifest.json.
            tampered = json.loads(orig_manifest)
            tampered["verdicts"]["A11:legacy"]["passed"] = False
            mpath.write_text(json.dumps(tampered, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)
            mpath.write_text(orig_manifest, encoding="utf-8")

            # Delete one array from arrays.npz.
            with np.load(bundle / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            del arrs["architecture__known1hop__strong__seed11__A11__full__pred_raw"]
            _save_npz(bundle / "arrays.npz", arrs)
            _refresh_file_sha(bundle, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)

    def test_audit_enforces_official_complete_registry_and_seed_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Reduced registry relabelled consistently as COMPLETE must fail the registry/config rule specifically.
            bundle = self._copy_bundle(self._base_confirm_pair, root / "sub")
            _relabel_bundle_status_consistently(
                bundle, "COMPLETE", "COMPLETE", n_train=syn.B, n_test=syn.N_TEST
            )
            with self.assertRaisesRegex(lga.AuditError, "canonical registry / production config"):
                lga.audit_bundle(bundle)

            # 2. Wrong seed membership rejected with seed-specific error for every status kind.
            orig_manifest = (self._base_confirm_pair / "manifest.json").read_text(encoding="utf-8")
            bad_seed_cases = (
                ("COMPLETE", "COMPLETE", [11, 12, 13, 14, 15, 16, 17, 18, 19, 21], False, "must hold seeds"),
                ("DEV_COMPLETE", "COMPLETE", [5, 7], False, "must hold seeds"),
                ("INCOMPLETE 3/10", "INCOMPLETE", [5, 11, 12], True, "subset of CONFIRM_SEEDS"),
                ("FIXTURE_COMPLETE", "FIXTURE_COMPLETE", [11, 12, 13, 14, 15, 16, 17, 18, 19, 21], False, "must hold seeds"),
                ("FIXTURE_DEV_COMPLETE", "FIXTURE_COMPLETE", [5, 7], False, "must hold seeds"),
                ("FIXTURE_INCOMPLETE 3/10", "INCOMPLETE", [5, 11, 12], True, "subset of CONFIRM_SEEDS"),
            )
            for status, marker, bad_seeds, allow_inc, err_pat in bad_seed_cases:
                with self.subTest(status=status, seeds=bad_seeds):
                    cdir = root / f"case_{status.replace(' ', '_').replace('/', '_')}"
                    cdir.mkdir()
                    (cdir / marker).write_text(f"{status}\n", encoding="utf-8")
                    cm = json.loads(orig_manifest)
                    cm["publication_status"] = status
                    cm["published_seeds"] = bad_seeds
                    if not status.startswith("FIXTURE_"):
                        cm["registry"] = [asdict(s) for s in lgm.REGISTRY]
                        cm["registry_sha256"] = lgm.registry_sha256(lgm.REGISTRY)
                        cm["n_train"] = syn.B
                        cm["n_test"] = syn.N_TEST
                        cm["fit_config"] = asdict(syn.DEFAULT_FIT_CONFIG)
                    (cdir / "manifest.json").write_text(
                        json.dumps(cm, sort_keys=True, indent=2) + "\n", encoding="utf-8"
                    )
                    with self.assertRaisesRegex(lga.AuditError, err_pat):
                        lga.audit_bundle(cdir, allow_incomplete=allow_inc)

    def test_audit_rejects_missing_required_diag_and_accepts_legitimately_empty_diag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _publish_fixture(
                Path(tmp), cell_names=("A00", "A0M", "R1"), seeds=lgs.DEV_SEEDS
            )
            lga.audit_bundle(bundle)

            # Removing diag_c from a successful gated row (A0M) must fail audit.
            with (bundle / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
                cols = list(rows[0].keys())
            target = next(r for r in rows if r["cell"] == "A0M" and r["status"] == "ok")
            # Confirm A00 legitimately has empty diag_c and diag_gamma.
            a00_row = next(r for r in rows if r["cell"] == "A00" and r["status"] == "ok")
            self.assertEqual(a00_row["diag_gamma"], "")
            target["diag_c"] = ""
            with (bundle / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            _refresh_file_sha(bundle, "rows.csv")
            with self.assertRaisesRegex(lga.AuditError, "diag_c"):
                lga.audit_bundle(bundle)

    def test_audit_rejects_divergent_identity_pairs_with_consistent_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. G20 vs A00 on twohop with internally consistent metrics/summaries.
            bundle = self._copy_bundle(self._base_confirm_graph, Path(tmp) / "g20")
            _edit_pred_keeping_bundle_consistent(
                bundle, "graph__twohop__strong__seed11__G20__full", delta=0.05
            )
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle)

            # 2. G11 vs G01 on an empty-candidate screened fold with consistent metrics/summaries.
            bundle2 = self._copy_bundle(self._base_confirm_graph, Path(tmp) / "g11")
            with (bundle2 / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
                empty_fold = next(
                    fr for fr in csv.DictReader(fh) if lge._candidate_tier_empty(fr)
                )
            p2 = f"graph__screened__{empty_fold['regime']}__seed{empty_fold['seed']}__G11__full"
            _edit_pred_keeping_bundle_consistent(bundle2, p2, delta=0.05)
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle2)

            # 3. G10 vs G00 on an empty-candidate screened fold with consistent metrics/summaries.
            bundle3 = self._copy_bundle(self._base_confirm_graph, Path(tmp) / "g10")
            p3 = f"graph__screened__{empty_fold['regime']}__seed{empty_fold['seed']}__G10__full"
            _edit_pred_keeping_bundle_consistent(bundle3, p3, delta=0.05)
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle3)

            # 4. Status mismatch within an identity pair (G20 failed while A00 ok) must fail audit.
            bundle4 = self._copy_bundle(self._base_confirm_graph, Path(tmp) / "g20_st")
            with np.load(bundle4 / "arrays.npz", allow_pickle=False) as npz:
                arrs4 = {k: npz[k].copy() for k in npz.files}
            p4 = "graph__twohop__strong__seed11__G20__full"
            del arrs4[f"{p4}__pred_raw"]
            del arrs4[f"{p4}__pred_calibrated"]
            _save_npz(bundle4 / "arrays.npz", arrs4)
            with (bundle4 / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                r4 = list(csv.DictReader(fh))
                cols4 = list(r4[0].keys())
            for r in r4:
                if (
                    r["cell"] == "G20"
                    and r["generator"] == "twohop"
                    and r["regime"] == "strong"
                    and int(r["seed"]) == 11
                    and r["cut"] == "full"
                ):
                    r["status"] = "failed_nonfinite"
                    r["trained_sha"] = ""
                    r["error_type"] = "FloatingPointError"
                    r["epoch_failed"] = "1"
                    for col in (
                        "mse_raw", "mse_calibrated", "mse_ols_start", "mse_oracle",
                        "ratio", "ratio_calibrated", "share", "share_calibrated",
                    ):
                        r[col] = ""
            with (bundle4 / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols4, lineterminator="\n")
                w.writeheader()
                w.writerows(r4)
            _refresh_file_sha(bundle4, "rows.csv")
            _refresh_file_sha(bundle4, "arrays.npz")
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle4)


class PackageAuditTests(unittest.TestCase):
    """Piece 3 (A4 4c): standalone numpy-only audit of PkgH and PkgJ bundles."""

    def test_audit_package_bundle_accepts_valid_pkgh_and_pkgj_and_rejects_tampering(self) -> None:
        import lg_registry as lgr

        h_named = lgr.package_h_named_cells()
        v1_an_cstr = lgr.canonical_string(lgr.canonicalize(h_named["v1+AN"]))
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
                work, seeds=lgs.CONFIRM_SEEDS, fail_nonlin_cstr=v1_an_cstr
            )
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.CONFIRM_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.CONFIRM_SEEDS, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            pkgh_out = root / "pkgh"
            pkgj_out = root / "pkgj"
            lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=lgs.CONFIRM_SEEDS,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            lge.publish_package(
                "PkgJ",
                work,
                pkgj_out,
                seeds=lgs.CONFIRM_SEEDS,
                cells=pkgj_cells,
                t1_a3_manifest=a3_mpath,
                prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )

            # 1. Valid PkgH and PkgJ pass standalone audit.
            rep_h = lga.audit_package_bundle(
                pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work
            )
            rep_j = lga.audit_package_bundle(
                pkgj_out,
                t1_a3_manifest_path=a3_mpath,
                prior_bundle_dirs={"PkgH": pkgh_out},
                work_root=work,
            )
            self.assertEqual(rep_h.publication_status, "FIXTURE_COMPLETE")
            self.assertEqual(rep_j.publication_status, "FIXTURE_COMPLETE")
            self.assertTrue(rep_h.verdicts[hstar_cstr]["exploratory_supported"])
            self.assertFalse(rep_h.verdicts[v1_an_cstr]["exploratory_supported"])

            # 2. Tampering verdicts.json to claim legacy_candidate=True or exploratory_supported=True fails.
            vpath = pkgh_out / "verdicts.json"
            orig_v = vpath.read_text(encoding="utf-8")
            mpath = pkgh_out / "manifest.json"
            orig_m = mpath.read_text(encoding="utf-8")
            bad_v = json.loads(orig_v)
            bad_v[v1_an_cstr]["exploratory_supported"] = True
            vpath.write_text(json.dumps(bad_v, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            _refresh_file_sha(pkgh_out, "verdicts.json")
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            vpath.write_text(orig_v, encoding="utf-8")
            mpath.write_text(orig_m, encoding="utf-8")

            # 3. Missing applicable generator (deleting nonlin rows) fails audit.
            rpath = pkgh_out / "rows.csv"
            orig_rows = rpath.read_text(encoding="utf-8")
            with rpath.open("r", encoding="utf-8", newline="") as fh:
                all_r = list(csv.DictReader(fh))
                cols = list(all_r[0].keys())
            kept_r = [r for r in all_r if not (r["cell"] == hstar_cstr and r["generator"] == "nonlin")]
            with rpath.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(kept_r)
            _refresh_file_sha(pkgh_out, "rows.csv")
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            rpath.write_text(orig_rows, encoding="utf-8")
            mpath.write_text(orig_m, encoding="utf-8")

            # 4. Substituted Arm 5 twin (v1's twin replacing v1.AN=rjt's own twin) fails audit (A4 4.2).
            j_mpath = pkgj_out / "manifest.json"
            orig_jm = j_mpath.read_text(encoding="utf-8")
            bad_jm = json.loads(orig_jm)
            v1_zero = lgr.canonical_string(lgr.canonicalize({**lgr.V1, "G": "zero"}))
            for c_spec in bad_jm["cells"]:
                if c_spec["canonical_str"] == v1_an_cstr:
                    c_spec["twin_canonical_str"] = v1_zero
            j_mpath.write_text(json.dumps(bad_jm, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "twin"):
                lga.audit_package_bundle(
                    pkgj_out, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs={"PkgH": pkgh_out}
                )
            j_mpath.write_text(orig_jm, encoding="utf-8")

            # 5. Editing PkgH's manifest after sealing breaks PkgJ's prior-bundle SHA check.
            mpath.write_text(orig_m + " ", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "PkgH"):
                lga.audit_package_bundle(
                    pkgj_out, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs={"PkgH": pkgh_out}
                )
            mpath.write_text(orig_m, encoding="utf-8")

            # 6. Tampering a T1 reading record authenticated by t1_a3_manifest fails audit.
            a3_data = json.loads(a3_mpath.read_text(encoding="utf-8"))
            d0 = next(iter(a3_data["reading_record_sha256"]))
            t1_rpath = lge.checkpoint_dir(work, d0) / "readings.json"
            orig_t1_r = t1_rpath.read_text(encoding="utf-8")
            t1_rpath.write_text('{"probe_t1_dummy": -1.0}\n', encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "reading"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            t1_rpath.write_text(orig_t1_r, encoding="utf-8")

            # 7. Auditing PkgJ without prior_bundle_dirs={'PkgH': ...} is refused (HIGH-B / Sol HIGH #6).
            with self.assertRaisesRegex(lga.AuditError, "prior_bundle_dirs"):
                lga.audit_package_bundle(pkgj_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 8. Tampering readings_summary (e.g. substituting base twin's comb50.arm5 with metadata intact)
            #    fails independent readings recomputation in audit_package_bundle (Sol HIGH #6 / Opus MED #1).
            j_rpath = pkgj_out / "readings.json"
            orig_jr = j_rpath.read_text(encoding="utf-8")
            bad_jr = json.loads(orig_jr)
            bad_jr["pair_readings"][v1_an_cstr]["screened"]["strong"]["11"]["comb50"]["delta_vs_arm5"] += 0.123
            j_rpath.write_text(json.dumps(bad_jr, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            bad_jm2 = json.loads(orig_jm)
            bad_jm2["readings_summary"] = bad_jr
            bad_jm2["file_sha256"]["readings.json"] = hashlib.sha256(j_rpath.read_bytes()).hexdigest()
            j_mpath.write_text(json.dumps(bad_jm2, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "readings_summary"):
                lga.audit_package_bundle(
                    pkgj_out,
                    t1_a3_manifest_path=a3_mpath,
                    prior_bundle_dirs={"PkgH": pkgh_out},
                    work_root=work,
                )
            j_rpath.write_text(orig_jr, encoding="utf-8")
            j_mpath.write_text(orig_jm, encoding="utf-8")

    @staticmethod
    def _consistently_substitute_row_pred(
        bdir: Path, row_idx: int, new_pred: np.ndarray
    ) -> None:
        rpath = bdir / "rows.csv"
        with rpath.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
            cols = list(rows[0].keys())
        row = rows[row_idx]
        with np.load(bdir / "arrays.npz", allow_pickle=False) as npz:
            arrs = {k: np.asarray(npz[k]).copy() for k in npz.files}
        pred_key = lga._pkg_array_key(row, "pred_raw")
        y_arr = arrs[lga._pkg_array_key(row, "y_test")].astype(np.float64)
        ols_arr = arrs[lga._pkg_array_key(row, "pred_ols_start")].astype(np.float64)
        ora_arr = arrs[lga._pkg_array_key(row, "pred_oracle")].astype(np.float64)
        arrs[pred_key] = new_pred.astype(arrs[pred_key].dtype, copy=False)
        mse_raw = lga._mse(arrs[pred_key], y_arr)
        mse_ols = lga._mse(ols_arr, y_arr)
        mse_ora = lga._mse(ora_arr, y_arr)
        row["mse_raw"] = lga._fmt_float(mse_raw)
        row["ratio"] = lga._fmt_float(mse_raw / mse_ols)
        row["share"] = "" if row["regime"] == "noise" else lga._fmt_float(
            lga._recoverable_share(mse_ols, mse_raw, mse_ora)
        )
        with rpath.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (bdir / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(arrs))
        _refresh_file_sha(bdir, "rows.csv")
        _refresh_file_sha(bdir, "arrays.npz")

    def test_audit_rejects_consistent_substitutions_shrunk_heads_effects_deps_and_coverage(self) -> None:
        """Wave 4 re-review Opus HIGH-2/MED-4, Sol HIGH #4, A4 rev 5 post-seal ckpt, readings handoff."""
        import lg_readings as lgread
        import lg_registry as lgr
        from tests.tooling.test_lg_experiment import (
            _N_TEST_TINY,
            _seed_package_fixture,
            _write_minimal_t1_bundle_manifest,
        )

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*"]))
        xs_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H24.xs"]))
        frz_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=frz"]))
        rfz_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=rfz"]))
        cells = (h_by_cstr[hstar_cstr], h_by_cstr[xs_cstr], h_by_cstr[frz_cstr], h_by_cstr[rfz_cstr])
        seeds = (11, 12, 13)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=seeds, pkgh_cells=cells, pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            pkgh_out = root / "pkgh"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=seeds, cells=cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 1. Missing work_root on a bundle containing shrunk (xs/xr) cells is refused.
            with self.assertRaisesRegex(lga.AuditError, "work_root"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=None)

            # 2. Consistent s0 substitution for H24.xs (re-hashed rows.csv + arrays.npz) fails shrunk audit.
            b_xs = root / "tamper_xs"
            shutil.copytree(pkgh_out, b_xs)
            with (b_xs / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                r_list = list(csv.DictReader(fh))
            xs_idx = next(i for i, r in enumerate(r_list) if r["role"] == "cell" and r["cell"] == xs_cstr)
            with np.load(b_xs / "arrays.npz", allow_pickle=False) as npz:
                cur_pred = np.asarray(npz[lga._pkg_array_key(r_list[xs_idx], "pred_raw")]).copy()
            self._consistently_substitute_row_pred(b_xs, xs_idx, cur_pred + 0.5)
            with self.assertRaisesRegex(lga.AuditError, "shrunk"):
                lga.audit_package_bundle(b_xs, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 3. Consistent trained-head substitution for head_only_frz AND head_only_rfz fails closed-form audit.
            for h_label in ("head_only_frz", "head_only_rfz"):
                b_hd = root / f"tamper_{h_label}"
                shutil.copytree(pkgh_out, b_hd)
                h_idx = next(i for i, r in enumerate(r_list) if r["role"] == "head_only" and r["cell"] == h_label)
                with np.load(b_hd / "arrays.npz", allow_pickle=False) as npz:
                    hp = np.asarray(npz[lga._pkg_array_key(r_list[h_idx], "pred_raw")]).copy()
                self._consistently_substitute_row_pred(b_hd, h_idx, hp + 0.2)
                with self.assertRaisesRegex(lga.AuditError, h_label):
                    lga.audit_package_bundle(b_hd, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 4. Tampering an evaluated effect CI in manifest["effects_summary"] fails lgread.audit_effect_result.
            b_eff = root / "tamper_eff"
            shutil.copytree(pkgh_out, b_eff)
            m_eff = json.loads((b_eff / "manifest.json").read_text(encoding="utf-8"))
            first_eid = next(
                eid for eid, rec in m_eff["effects_summary"]["evaluated"].items()
                if rec.get("ci_low") is not None
            )
            m_eff["effects_summary"]["evaluated"][first_eid]["ci_low"] += 0.25
            (b_eff / "manifest.json").write_text(json.dumps(m_eff, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "effect audit failed"):
                lga.audit_package_bundle(b_eff, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 5. Post-seal checkpoint alteration in work_root fails audit naming the corrupted key_digest.
            bad_work = root / "bad_work"
            shutil.copytree(work, bad_work)
            h_row = next(r for r in r_list if r["role"] == "cell" and r["cell"] == hstar_cstr)
            bad_d = h_row["key_digest"]
            cdir = lge.checkpoint_dir(bad_work, bad_d)
            with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
                carr = {k: np.asarray(npz[k]).copy() for k in npz.files}
            carr["pred_raw"] = carr["pred_raw"] + 0.3
            (cdir / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(carr))
            with self.assertRaisesRegex(lga.AuditError, bad_d):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=bad_work)

            # 6. Fabricated pending_shrunk_cells entry when inner checkpoint exists on disk fails audit.
            b_pend = root / "tamper_pend"
            shutil.copytree(pkgh_out, b_pend)
            m_pend = json.loads((b_pend / "manifest.json").read_text(encoding="utf-8"))
            existing_inner_d = m_pend["dependencies"]["inner_keys"][0]["key_digest"]
            m_pend["pending_shrunk_cells"] = {xs_cstr: [existing_inner_d]}
            (b_pend / "manifest.json").write_text(json.dumps(m_pend, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "pending_shrunk_cells"):
                lga.audit_package_bundle(b_pend, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 7. Extraneous unlisted digest in dependencies["own_keys"] AND deleted pair_readings fail audit.
            b_dep = root / "tamper_dep"
            shutil.copytree(pkgh_out, b_dep)
            m_dep = json.loads((b_dep / "manifest.json").read_text(encoding="utf-8"))
            m_dep["dependencies"]["own_keys"].append({"key_digest": "f" * 64, "owner_tier": "PkgH"})
            (b_dep / "manifest.json").write_text(json.dumps(m_dep, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "dependencies"):
                lga.audit_package_bundle(b_dep, t1_a3_manifest_path=a3_mpath, work_root=work)

            b_pr = root / "tamper_pr"
            shutil.copytree(pkgh_out, b_pr)
            (b_pr / "readings.json").write_text("{}\n", encoding="utf-8")
            m_pr = json.loads((b_pr / "manifest.json").read_text(encoding="utf-8"))
            m_pr["readings_summary"] = {}
            m_pr["file_sha256"]["readings.json"] = hashlib.sha256((b_pr / "readings.json").read_bytes()).hexdigest()
            (b_pr / "manifest.json").write_text(json.dumps(m_pr, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "pair_readings"):
                lga.audit_package_bundle(b_pr, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 8. audit_package_coverage delegates to lgread.verify_a4_coverage (passes full, fails missing field).
            cov_h, cov_j = root / "cov_h", root / "cov_j"
            cov_h.mkdir()
            cov_j.mkdir()
            eff_bytes = lgread.effects_json_bytes(lgread.build_a4_effect_list())
            (cov_h / "effects.json").write_bytes(eff_bytes)
            (cov_j / "effects.json").write_bytes(eff_bytes)
            h_cells_meta = [
                {"canonical_str": c.canonical_str, "sample_size": c.sample_size, "levels": dict(c.levels), "head_only_cell": "head_only"}
                for t in ("PkgH", "PkgH-B") for _, c in lgr.iter_tier(t)
            ]
            j_cells_meta = [
                {"canonical_str": c.canonical_str, "sample_size": c.sample_size, "levels": dict(c.levels), "head_only_cell": "head_only"}
                for _, c in lgr.iter_tier("PkgJ")
            ]
            cov_rs = {
                "pair_readings": {"dummy": True},
                "diag_attn_perm": {"dummy": True},
                "cf.ridge": True,
                "H24.xr": True,
                "R1": True,
                "L.par": True,
                "L.rand": True,
                "L.all": True,
            }
            cov_es = {"evaluated": {"e0": {"tie_status": "ok"}}}
            (cov_h / "manifest.json").write_text(
                json.dumps({"cells": h_cells_meta, "readings_summary": cov_rs, "effects_summary": cov_es}),
                encoding="utf-8",
            )
            (cov_j / "manifest.json").write_text(
                json.dumps({"cells": j_cells_meta, "readings_summary": cov_rs, "effects_summary": cov_es}),
                encoding="utf-8",
            )
            lga.audit_package_coverage(cov_h, cov_j)
            # Stripping diag_attn_perm fails effective coverage.
            bad_cov_rs = {k: v for k, v in cov_rs.items() if k != "diag_attn_perm"}
            (cov_h / "manifest.json").write_text(
                json.dumps({"cells": h_cells_meta, "readings_summary": bad_cov_rs, "effects_summary": cov_es}),
                encoding="utf-8",
            )
            (cov_j / "manifest.json").write_text(
                json.dumps({"cells": j_cells_meta, "readings_summary": bad_cov_rs, "effects_summary": cov_es}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(lga.AuditError, "coverage"):
                lga.audit_package_coverage(cov_h, cov_j)

    def test_audit_authenticates_row_twin_shrunk_and_head_fit_keys(self) -> None:
        """Sol HIGH 5 + Opus M1/M2/M3: bind row/twin/shrunk-base/inner digests and head_only_cell."""
        import lg_registry as lgr
        from tests.tooling.test_lg_experiment import (
            _N_TEST_TINY,
            _seed_package_fixture,
            _write_minimal_t1_bundle_manifest,
        )

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*"]))
        jnt_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*-AN"]))
        xs_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H24.xs"]))
        frz_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=frz"]))
        cells = (h_by_cstr[hstar_cstr], h_by_cstr[jnt_cstr], h_by_cstr[xs_cstr], h_by_cstr[frz_cstr])
        seeds = (11, 12)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=seeds, pkgh_cells=cells, pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            pkgh_out = root / "pkgh"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=seeds, cells=cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            def _rewrite_bundle_consistent(bdir: Path, rows: list[dict[str, str]], arrs: dict[str, np.ndarray], man: dict[str, object]) -> None:
                with (bdir / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)
                (bdir / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(arrs))
                new_rs = lge.default_package_readings_hook({
                    "tier": man["tier"],
                    "cells": man["cells"],
                    "rows": rows,
                    "arrays": arrs,
                    "seeds": man["published_seeds"],
                    "work_root": work,
                    "deps": man["dependencies"],
                    "folds": folds,
                    "n_test": _N_TEST_TINY,
                })
                man["readings_summary"] = new_rs
                (bdir / "readings.json").write_text(
                    json.dumps(new_rs, sort_keys=True, indent=2) + "\n", encoding="utf-8"
                )
                _, _, new_es = lge._evaluate_pkg_frozen_effects(
                    str(man["tier"]),
                    rows,
                    arrs,
                    tuple(int(s) for s in man["published_seeds"]),  # type: ignore[arg-type]
                )
                man["effects_summary"] = new_es
                for fname in ("rows.csv", "arrays.npz", "readings.json"):
                    man["file_sha256"][fname] = hashlib.sha256((bdir / fname).read_bytes()).hexdigest()  # type: ignore[index]
                (bdir / "manifest.json").write_text(json.dumps(man, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            # Attack 1 (Sol HIGH 5 / Opus M1): relabel same-fold AN=jnt twin checkpoint as AN=rjt (H*) twin.
            b_twin = root / "tamper_twin_id"
            shutil.copytree(pkgh_out, b_twin)
            with (b_twin / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows_t = list(csv.DictReader(fh))
            with np.load(b_twin / "arrays.npz", allow_pickle=False) as npz:
                arrs_t = {k: np.asarray(npz[k]).copy() for k in npz.files}
            man_t = json.loads((b_twin / "manifest.json").read_text(encoding="utf-8"))
            hstar_twin_cstr = lgr.canonical_string(lgr.canonicalize({**h_named["H*"], "G": "zero"}))
            jnt_twin_cstr = lgr.canonical_string(lgr.canonicalize({**h_named["H*-AN"], "G": "zero"}))
            dst_r = next(
                r for r in rows_t
                if r["role"] == "twin" and r["cell"] == hstar_twin_cstr
                and r["generator"] == "screened" and r["regime"] == "moderate" and r["seed"] == "11"
            )
            src_r = next(
                r for r in rows_t
                if r["role"] == "twin" and r["cell"] == jnt_twin_cstr
                and r["generator"] == "screened" and r["regime"] == "moderate" and r["seed"] == "11"
            )
            old_d, new_d = dst_r["key_digest"], src_r["key_digest"]
            self.assertNotEqual(old_d, new_d)
            for aname in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated"):
                old_k = lga._pkg_array_key(dst_r, aname)
                src_k = lga._pkg_array_key(src_r, aname)
                dst_r_tmp = {**dst_r, "key_digest": new_d}
                arrs_t[lga._pkg_array_key(dst_r_tmp, aname)] = arrs_t[src_k].copy()
                if old_k in arrs_t and old_k != lga._pkg_array_key(dst_r_tmp, aname):
                    del arrs_t[old_k]
            dst_r["key_digest"] = new_d
            for col in ("mse_raw", "mse_calibrated", "ratio", "ratio_calibrated", "share", "share_calibrated"):
                dst_r[col] = src_r[col]
            man_t["dependencies"]["twin_keys"] = [
                rec for rec in man_t["dependencies"]["twin_keys"] if rec["key_digest"] != old_d
            ]
            _rewrite_bundle_consistent(b_twin, rows_t, arrs_t, man_t)
            with self.assertRaisesRegex(lga.AuditError, "execution|FitKey|key_digest|digest"):
                lga.audit_package_bundle(b_twin, t1_a3_manifest_path=a3_mpath, work_root=work)

            # Attack 2 (Sol HIGH 5): shrunk dep substitutes inner split 0 for inner split 1 consistently.
            b_in = root / "tamper_shrunk_inner"
            shutil.copytree(pkgh_out, b_in)
            with (b_in / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows_in = list(csv.DictReader(fh))
            with np.load(b_in / "arrays.npz", allow_pickle=False) as npz:
                arrs_in = {k: np.asarray(npz[k]).copy() for k in npz.files}
            man_in = json.loads((b_in / "manifest.json").read_text(encoding="utf-8"))
            s_rec = next(
                rec for rec in man_in["dependencies"]["own_keys"] if rec.get("s_level") == "xs"
            )
            old_sd = s_rec["key_digest"]
            bad_inners = list(s_rec["inner_key_digests"])
            bad_inners[1] = bad_inners[0]
            new_sd = hashlib.sha256(
                json.dumps(["shrunk_derived", "xs", s_rec["base_key_digest"], bad_inners], separators=(",", ":")).encode()
            ).hexdigest()
            recomp_bad = lga._recompute_shrunk_pred_raw(work, s_rec["base_key_digest"], bad_inners, "xs")
            assert recomp_bad is not None
            s_rec["inner_key_digests"] = bad_inners
            s_rec["key_digest"] = new_sd
            xs_r = next(r for r in rows_in if r["key_digest"] == old_sd)
            old_keys = {an: lga._pkg_array_key(xs_r, an) for an in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated")}
            xs_r["key_digest"] = new_sd
            for an, ok in old_keys.items():
                arrs_in[lga._pkg_array_key(xs_r, an)] = arrs_in.pop(ok)
            arrs_in[lga._pkg_array_key(xs_r, "pred_raw")] = recomp_bad
            y_v = arrs_in[lga._pkg_array_key(xs_r, "y_test")].astype(np.float64)
            ols_v = arrs_in[lga._pkg_array_key(xs_r, "pred_ols_start")].astype(np.float64)
            ora_v = arrs_in[lga._pkg_array_key(xs_r, "pred_oracle")].astype(np.float64)
            mse_r = lga._mse(recomp_bad, y_v)
            mse_o = lga._mse(ols_v, y_v)
            xs_r["mse_raw"] = lga._fmt_float(mse_r)
            xs_r["ratio"] = lga._fmt_float(mse_r / mse_o)
            xs_r["share"] = "" if xs_r["regime"] == "noise" else lga._fmt_float(
                lga._recoverable_share(mse_o, mse_r, lga._mse(ora_v, y_v))
            )
            _rewrite_bundle_consistent(b_in, rows_in, arrs_in, man_in)
            with self.assertRaisesRegex(lga.AuditError, "inner|shrunk|execution|digest"):
                lga.audit_package_bundle(b_in, t1_a3_manifest_path=a3_mpath, work_root=work)

            # Attack 3 (Opus M2): publish plain s0 base checkpoint as H24.xs with shrunk dep stripped.
            b_s0 = root / "tamper_xs_as_s0"
            shutil.copytree(pkgh_out, b_s0)
            with (b_s0 / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows_s0 = list(csv.DictReader(fh))
            with np.load(b_s0 / "arrays.npz", allow_pickle=False) as npz:
                arrs_s0 = {k: np.asarray(npz[k]).copy() for k in npz.files}
            man_s0 = json.loads((b_s0 / "manifest.json").read_text(encoding="utf-8"))
            s0_rec = next(rec for rec in man_s0["dependencies"]["own_keys"] if rec.get("s_level") == "xs")
            old_xs_d = s0_rec["key_digest"]
            base_s0_d = s0_rec["base_key_digest"]
            _, _, base_arr = lga._load_verified_checkpoint(work, base_s0_d)
            xs_r0 = next(r for r in rows_s0 if r["key_digest"] == old_xs_d)
            old_k0 = {an: lga._pkg_array_key(xs_r0, an) for an in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated")}
            xs_r0["key_digest"] = base_s0_d
            for an, ok in old_k0.items():
                arrs_s0[lga._pkg_array_key(xs_r0, an)] = arrs_s0.pop(ok)
            arrs_s0[lga._pkg_array_key(xs_r0, "pred_raw")] = base_arr["pred_raw"].copy()
            arrs_s0[lga._pkg_array_key(xs_r0, "pred_calibrated")] = base_arr["pred_calibrated"].copy()
            y_0 = arrs_s0[lga._pkg_array_key(xs_r0, "y_test")].astype(np.float64)
            ols_0 = arrs_s0[lga._pkg_array_key(xs_r0, "pred_ols_start")].astype(np.float64)
            ora_0 = arrs_s0[lga._pkg_array_key(xs_r0, "pred_oracle")].astype(np.float64)
            m_r0, m_c0, m_o0, m_or0 = lga._mse(base_arr["pred_raw"], y_0), lga._mse(base_arr["pred_calibrated"], y_0), lga._mse(ols_0, y_0), lga._mse(ora_0, y_0)
            xs_r0["mse_raw"] = lga._fmt_float(m_r0)
            xs_r0["mse_calibrated"] = lga._fmt_float(m_c0)
            xs_r0["ratio"] = lga._fmt_float(m_r0 / m_o0)
            xs_r0["ratio_calibrated"] = lga._fmt_float(m_c0 / m_o0)
            xs_r0["share"] = "" if xs_r0["regime"] == "noise" else lga._fmt_float(lga._recoverable_share(m_o0, m_r0, m_or0))
            xs_r0["share_calibrated"] = "" if xs_r0["regime"] == "noise" else lga._fmt_float(lga._recoverable_share(m_o0, m_c0, m_or0))
            man_s0["dependencies"]["own_keys"] = [
                rec for rec in man_s0["dependencies"]["own_keys"] if rec["key_digest"] != old_xs_d
            ]
            _rewrite_bundle_consistent(b_s0, rows_s0, arrs_s0, man_s0)
            with self.assertRaisesRegex(lga.AuditError, "shrunk"):
                lga.audit_package_bundle(b_s0, t1_a3_manifest_path=a3_mpath, work_root=work)

            # Attack 4 (Opus M3): map AN=frz cell's head_only_cell to trained 'head_only' in manifest.
            b_hd = root / "tamper_head_map"
            shutil.copytree(pkgh_out, b_hd)
            man_hd = json.loads((b_hd / "manifest.json").read_text(encoding="utf-8"))
            for cspec in man_hd["cells"]:
                if cspec["canonical_str"] == frz_cstr:
                    cspec["head_only_cell"] = "head_only"
            (b_hd / "manifest.json").write_text(json.dumps(man_hd, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "head_only_cell"):
                lga.audit_package_bundle(b_hd, t1_a3_manifest_path=a3_mpath, work_root=work)

            # Attack 5 (Sol Prior HIGH - Frozen-registry binding): tampered registry_sha256 fails audit.
            b_reg = root / "tamper_reg_sha"
            shutil.copytree(pkgh_out, b_reg)
            man_reg = json.loads((b_reg / "manifest.json").read_text(encoding="utf-8"))
            man_reg["registry_sha256"] = "0" * 64
            (b_reg / "manifest.json").write_text(json.dumps(man_reg, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "registry_sha256"):
                lga.audit_package_bundle(b_reg, t1_a3_manifest_path=a3_mpath, work_root=work)

    def test_sol4_ordinary_load_and_audit_reject_tampered_execution_id(self) -> None:
        """Sol HIGH 4: recompute execution_id digest on ordinary checkpoint load and audit load."""
        import lg_registry as lgr

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*"]))
        seeds = (11, 12)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            _, _, folds, mc = _seed_package_fixture(
                work, seeds=seeds, pkgh_cells=(h_by_cstr[hstar_cstr],), pkgj_cells=()
            )
            pair = lgr.cell_fit_keys(h_named["H*"], "screened", "moderate", sample_size=syn.B)
            assert pair is not None
            fk = pair[0][0]
            eff_u, cdir = lge.resolve_checkpoint_for_fit_key(
                work, fk, seeds[0], mc, n_test=_N_TEST_TINY, fold_cache=folds
            )
            digest = cdir.name

            # Tamper embedded execution_id while keeping key_digest and file hashes intact.
            meta_path = cdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["execution_id"]["repeat"] = int(meta["execution_id"].get("repeat", 0)) + 99
            meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            insp = lge.inspect_checkpoints(
                (eff_u,), work, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds
            )
            self.assertEqual(len(insp.corrupt_keys), 1)
            self.assertIn("execution_id", insp.corrupt_keys[0][1])

            with self.assertRaises(lge.CorruptCheckpointError):
                lge.resolve_checkpoint_for_fit_key(
                    work, fk, seeds[0], mc, n_test=_N_TEST_TINY, fold_cache=folds
                )

            with self.assertRaisesRegex(lga.AuditError, "execution_id"):
                lga._load_verified_checkpoint(work, digest)

    def test_sol5_row_identity_split_and_t1_key_map_required(self) -> None:
        """Sol HIGH 5: reject cell/canonical_str split and require t1_key_map for reused T1 keys."""
        import lg_registry as lgr

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*"]))
        jnt_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*-AN"]))
        cells = (h_by_cstr[hstar_cstr], h_by_cstr[jnt_cstr])
        seeds = (11, 12)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=seeds, pkgh_cells=cells, pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            pkgh_out = root / "pkgh"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=seeds, cells=cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
                readings_hook=None,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            # (a) Twin row keeps cell=H*_twin while canonical_str, digest, and arrays belong to jnt_twin.
            b_split = root / "tamper_split_twin"
            shutil.copytree(pkgh_out, b_split)
            with (b_split / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows_s = list(csv.DictReader(fh))
                cols = list(rows_s[0].keys())
            with np.load(b_split / "arrays.npz", allow_pickle=False) as npz:
                arrs_s = {k: np.asarray(npz[k]).copy() for k in npz.files}
            man_s = json.loads((b_split / "manifest.json").read_text(encoding="utf-8"))
            hstar_twin_cstr = lgr.canonical_string(lgr.canonicalize({**h_named["H*"], "G": "zero"}))
            jnt_twin_cstr = lgr.canonical_string(lgr.canonicalize({**h_named["H*-AN"], "G": "zero"}))
            dst_r = next(
                r for r in rows_s
                if r["role"] == "twin" and r["cell"] == hstar_twin_cstr
                and r["generator"] == "screened" and r["regime"] == "moderate" and r["seed"] == "11"
            )
            src_r = next(
                r for r in rows_s
                if r["role"] == "twin" and r["cell"] == jnt_twin_cstr
                and r["generator"] == "screened" and r["regime"] == "moderate" and r["seed"] == "11"
            )
            old_d, new_d = dst_r["key_digest"], src_r["key_digest"]
            for aname in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated"):
                old_k = lga._pkg_array_key(dst_r, aname)
                src_k = lga._pkg_array_key(src_r, aname)
                dst_tmp = {**dst_r, "key_digest": new_d}
                arrs_s[lga._pkg_array_key(dst_tmp, aname)] = arrs_s[src_k].copy()
                if old_k in arrs_s and old_k != lga._pkg_array_key(dst_tmp, aname):
                    del arrs_s[old_k]
            dst_r["canonical_str"] = jnt_twin_cstr
            dst_r["key_digest"] = new_d
            for col in ("mse_raw", "mse_calibrated", "ratio", "ratio_calibrated", "share", "share_calibrated"):
                dst_r[col] = src_r[col]
            # Direct helper check must fail on cell != canonical_str.
            with self.assertRaises(lga.AuditError):
                lga._expected_fit_keys_for_row(dst_r)
            man_s["dependencies"]["twin_keys"] = [
                rec for rec in man_s["dependencies"]["twin_keys"] if rec["key_digest"] != old_d
            ]
            with (b_split / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows_s)
            (b_split / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(arrs_s))
            for fname in ("rows.csv", "arrays.npz"):
                man_s["file_sha256"][fname] = hashlib.sha256((b_split / fname).read_bytes()).hexdigest()
            (b_split / "manifest.json").write_text(json.dumps(man_s, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(b_split, t1_a3_manifest_path=a3_mpath, work_root=work)

            # (b) Reused T1 key without t1_a3_manifest_path (t1_key_map=None) must be refused.
            with (pkgh_out / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                orig_rows = list(csv.DictReader(fh))
            t1_row = next(r for r in orig_rows if r["owner_tier"] == "T1")
            t1_meta, _, _ = lga._load_verified_checkpoint(work, t1_row["key_digest"])
            _, t1_fk, _ = lga._expected_fit_keys_for_row(t1_row)
            with self.assertRaisesRegex(lga.AuditError, "t1_key_map|t1_a3_manifest"):
                lga._authenticate_checkpoint_identity(
                    t1_meta,
                    t1_row["key_digest"],
                    t1_fk,
                    int(t1_row["seed"]),
                    lge.machine_class_id(mc),
                    owner_tier="T1",
                    t1_key_map=None,
                )
            with self.assertRaisesRegex(lga.AuditError, "t1_key_map|t1_a3_manifest"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=None, work_root=work)

    def test_m3_audit_checks_provenance_of_shrunk_base_and_inner_checkpoints(self) -> None:
        """Opus M3 / Sol HIGH 3: shrunk base and inner checkpoints must pass provenance check."""
        import lg_registry as lgr

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        xs_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H24.xs"]))
        cells = (h_by_cstr[xs_cstr],)
        seeds = (11, 12)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=seeds, pkgh_cells=cells, pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_meta / "t1_a3_manifest.json"
            pkgh_out = root / "pkgh"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=seeds, cells=cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            man = json.loads((pkgh_out / "manifest.json").read_text(encoding="utf-8"))
            s_rec = next(rec for rec in man["dependencies"]["own_keys"] if rec.get("s_level") == "xs")
            base_d = s_rec["base_key_digest"]
            inner_d = s_rec["inner_key_digests"][0]

            # (a) Unauthorized script_hashes on shrunk BASE checkpoint -> refused.
            work_bad_base = root / "work_bad_base"
            shutil.copytree(work, work_bad_base)
            bm_path = lge.checkpoint_dir(work_bad_base, base_d) / "meta.json"
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            bm["script_hashes"]["lg_experiment.py"] = "a" * 64
            bm_path.write_text(json.dumps(bm, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "provenance|receipt"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work_bad_base)

            # (b) Unauthorized script_hashes on shrunk INNER checkpoint -> refused.
            work_bad_inner = root / "work_bad_inner"
            shutil.copytree(work, work_bad_inner)
            im_path = lge.checkpoint_dir(work_bad_inner, inner_d) / "meta.json"
            im = json.loads(im_path.read_text(encoding="utf-8"))
            im["script_hashes"]["lg_experiment.py"] = "a" * 64
            im_path.write_text(json.dumps(im, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "provenance|receipt"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work_bad_inner)

    def test_m5_audit_recomputes_cf_xr_attn_perm_and_linear_readings(self) -> None:
        """Opus M5: tampering cf.ridge, diag_attn_perm, H24.xr, R1, L.par, L.rand, or L.all fails audit."""
        import lg_registry as lgr

        h_named = lgr.package_h_named_cells()
        j_named = lgr.package_j_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        pkgh_sel = tuple(
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named[n]))]
            for n in ("H*", "H24.xs", "v1+G=t")
        )
        pkgj_sel = tuple(
            j_by_cstr[lgr.canonical_string(lgr.canonicalize(j_named[n]))]
            for n in ("A11.G=c", "A11.G=t")
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
                work, seeds=lgs.DEV_SEEDS, pkgh_cells=pkgh_sel, pkgj_cells=pkgj_sel
            )
            hstar_pair = lgr.cell_fit_keys(h_named["H*"], "screened", "moderate", sample_size=syn.B)
            assert hstar_pair is not None
            hstar_u = lge._bind_unit(
                lge.work_unit_for_fit_key(hstar_pair[0][0], lgs.DEV_SEEDS[0]),
                syn.DEFAULT_FIT_CONFIG,
                _N_TEST_TINY,
            )
            hstar_cdir = lge.checkpoint_dir(work, lge.key_digest(hstar_u, lge.machine_class_id(mc)))
            r_bytes = (
                json.dumps(
                    {
                        "cf": {"cf.loo": {"selected_alpha": 1.0, "mse": 0.5, "ratio_vs_ols": 0.9}},
                        "diag_attn_perm": {
                            "status": "ok",
                            "mse_change": 0.01,
                            "n_eligible_groups": 2,
                            "n_eligible_edges": 4,
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            (hstar_cdir / "readings.json").write_bytes(r_bytes)
            m_obj = json.loads((hstar_cdir / "meta.json").read_text(encoding="utf-8"))
            m_obj["readings_sha256"] = hashlib.sha256(r_bytes).hexdigest()
            (hstar_cdir / "meta.json").write_text(json.dumps(m_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            t1_dir = root / "t1_bundle"
            a3_dir = root / "t1_a3"
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(t1_dir, a3_dir, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY)
            a3_mpath = a3_dir / "t1_a3_manifest.json"

            pkgh_out = root / "pkgh"
            lge.publish_package(
                "PkgH", work, pkgh_out, seeds=lgs.DEV_SEEDS, cells=pkgh_cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            pkgj_out = root / "pkgj"
            lge.publish_package(
                "PkgJ", work, pkgj_out, seeds=lgs.DEV_SEEDS, cells=pkgj_cells,
                t1_a3_manifest=a3_mpath, prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            lga.audit_package_bundle(
                pkgj_out, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs={"PkgH": pkgh_out}, work_root=work
            )

            def _tamper_readings_and_audit(
                src_dir: Path,
                name: str,
                mutator: object,
                *,
                priors: dict[str, Path] | None = None,
            ) -> None:
                dst = root / f"tamper_{name}"
                shutil.copytree(src_dir, dst)
                rs = json.loads((dst / "readings.json").read_text(encoding="utf-8"))
                mutator(rs)  # type: ignore[operator]
                (dst / "readings.json").write_text(json.dumps(rs, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                man = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
                man["readings_summary"] = rs
                man["file_sha256"]["readings.json"] = hashlib.sha256((dst / "readings.json").read_bytes()).hexdigest()
                (dst / "manifest.json").write_text(json.dumps(man, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                with self.assertRaises(lga.AuditError, msg=f"audit accepted tampered {name}"):
                    lga.audit_package_bundle(
                        dst, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs=priors, work_root=work
                    )

            def _mut_attn(rs: dict[str, object]) -> None:
                k = next(iter(rs["diag_attn_perm"]))  # type: ignore[arg-type]
                rs["diag_attn_perm"][k]["mse_change"] += 0.5  # type: ignore[index]

            def _mut_cf(rs: dict[str, object]) -> None:
                k = next(iter(rs["cf.ridge"]))  # type: ignore[arg-type]
                rs["cf.ridge"][k]["cf"]["cf.loo"]["mse"] += 0.5  # type: ignore[index]

            def _mut_xr(rs: dict[str, object]) -> None:
                k = next(iter(rs["H24.xr"]))  # type: ignore[arg-type]
                rs["H24.xr"][k]["mse_raw"] += 0.5  # type: ignore[index]

            def _mut_r1(rs: dict[str, object]) -> None:
                k = next(iter(rs["R1"]))  # type: ignore[arg-type]
                rs["R1"][k]["mse_raw"] += 0.5  # type: ignore[index]

            def _mut_lall(rs: dict[str, object]) -> None:
                k = next(iter(rs["L.all"]))  # type: ignore[arg-type]
                rs["L.all"][k]["mse"] += 0.5  # type: ignore[index]

            def _mut_lrand(rs: dict[str, object]) -> None:
                k = next(iter(rs["L.rand"]))  # type: ignore[arg-type]
                rs["L.rand"][k]["mse"] += 0.5  # type: ignore[index]

            def _mut_lpar(rs: dict[str, object]) -> None:
                fk = next(iter(rs["L.par"]))  # type: ignore[arg-type]
                gv = next(iter(rs["L.par"][fk]))  # type: ignore[index, arg-type]
                rs["L.par"][fk][gv]["mse"] += 0.5  # type: ignore[index]

            _tamper_readings_and_audit(pkgh_out, "diag_attn_perm", _mut_attn)
            _tamper_readings_and_audit(pkgh_out, "cf_ridge", _mut_cf)
            _tamper_readings_and_audit(pkgh_out, "H24_xr", _mut_xr)
            _tamper_readings_and_audit(pkgj_out, "R1", _mut_r1, priors={"PkgH": pkgh_out})
            _tamper_readings_and_audit(pkgj_out, "L_all", _mut_lall, priors={"PkgH": pkgh_out})
            _tamper_readings_and_audit(pkgj_out, "L_rand", _mut_lrand, priors={"PkgH": pkgh_out})
            _tamper_readings_and_audit(pkgj_out, "L_par", _mut_lpar, priors={"PkgH": pkgh_out})

    def test_closed_form_pred_ols_start_tolerance_and_exact_reference_rules(self) -> None:
        """closed_form pred_ols_start allows float64-vs-float32 drift (<=1e-6); rejects 1e-3 on closed_form & 1-ulp on normal/oracle."""
        import lg_registry as lgr

        from tests.tooling.test_lg_experiment import (
            _N_TEST_TINY,
            _seed_package_fixture,
            _write_minimal_t1_bundle_manifest,
        )

        frz_cell = next(c for _, c in lgr.iter_tier("PkgH") if c.levels["AN"] == "frz")
        seeds = lgs.DEV_SEEDS

        def _rewrite_bundle(
            src_dir: Path,
            dst_dir: Path,
            *,
            cf_first: bool = False,
            cf_ols_delta: float = 3e-8,
            normal_ols_ulp: bool = False,
            cf_oracle_ulp: bool = False,
        ) -> None:
            shutil.copytree(src_dir, dst_dir)
            with (dst_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fieldnames = list(reader.fieldnames or ())
                rows = list(reader)
            with np.load(dst_dir / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}

            target_fid = (rows[0]["generator"], rows[0]["regime"], int(rows[0]["seed"]), int(rows[0]["sample_size"]))
            seen_normal_on_target = 0
            for row in rows:
                ols_k = lga._pkg_array_key(row, "pred_ols_start")
                ora_k = lga._pkg_array_key(row, "pred_oracle")
                raw_k = lga._pkg_array_key(row, "pred_raw")
                cal_k = lga._pkg_array_key(row, "pred_calibrated")
                y_arr = np.asarray(arrs[lga._pkg_array_key(row, "y_test")], dtype=np.float64)
                fid = (row["generator"], row["regime"], int(row["seed"]), int(row["sample_size"]))
                if row["owner_tier"] == "closed_form":
                    base_f32 = arrs[ols_k].astype(np.float32)
                    new_ols = base_f32.astype(np.float64)
                    if fid == target_fid and cf_ols_delta != 0.0:
                        new_ols = new_ols.copy()
                        new_ols[0] += cf_ols_delta
                    arrs[ols_k] = new_ols
                    arrs[raw_k] = new_ols.copy()
                    arrs[cal_k] = new_ols.copy()
                    if fid == target_fid and cf_oracle_ulp:
                        new_ora = arrs[ora_k].astype(np.float64).copy()
                        new_ora[0] = np.nextafter(new_ora[0], np.inf)
                        arrs[ora_k] = new_ora
                else:
                    new_ols = arrs[ols_k].astype(np.float32).copy()
                    if fid == target_fid:
                        seen_normal_on_target += 1
                        if normal_ols_ulp and seen_normal_on_target == 2:
                            new_ols[0] = np.nextafter(new_ols[0], np.float32(np.inf))
                    arrs[ols_k] = new_ols
                sc = lge._score_metrics(
                    lge._ScoreInputs(
                        row["regime"], y_arr, arrs[ols_k], arrs[ora_k], arrs[raw_k], arrs[cal_k]
                    )
                )
                for col in (
                    "mse_raw",
                    "mse_calibrated",
                    "mse_ols_start",
                    "mse_oracle",
                    "ratio",
                    "ratio_calibrated",
                    "share",
                    "share_calibrated",
                ):
                    v = getattr(sc, col)
                    row[col] = "" if v is None else repr(float(v))

            if cf_first:
                rows.sort(key=lambda r: (0 if r["owner_tier"] == "closed_form" else 1))

            with (dst_dir / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            (dst_dir / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(arrs))
            man = json.loads((dst_dir / "manifest.json").read_text(encoding="utf-8"))
            for fname in ("rows.csv", "arrays.npz"):
                man["file_sha256"][fname] = hashlib.sha256((dst_dir / fname).read_bytes()).hexdigest()
            (dst_dir / "manifest.json").write_text(json.dumps(man, sort_keys=True, indent=2) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_dir = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=seeds, pkgh_cells=(frz_cell,), pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_dir, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_dir / "t1_a3_manifest.json"
            base_out = root / "pkgh_base"
            lge.publish_package(
                "PkgH",
                work,
                base_out,
                seeds=seeds,
                cells=(frz_cell,),
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                readings_hook=None,
            )

            # (a) closed_form float64 pred_ols_start differing by 3e-8 from float32 normal rows passes.
            b_ok = root / "b_cf_drift_ok"
            _rewrite_bundle(base_out, b_ok, cf_first=False, cf_ols_delta=3e-8)
            lga.audit_package_bundle(b_ok, t1_a3_manifest_path=a3_mpath)

            # (b) Same when closed_form row appears FIRST in rows.csv (must not become the exact reference).
            b_cf_first = root / "b_cf_first_ok"
            _rewrite_bundle(base_out, b_cf_first, cf_first=True, cf_ols_delta=3e-8)
            lga.audit_package_bundle(b_cf_first, t1_a3_manifest_path=a3_mpath)

            # (c) 1e-3 change on closed_form pred_ols_start is rejected.
            b_cf_bad = root / "b_cf_1e3_bad"
            _rewrite_bundle(base_out, b_cf_bad, cf_first=True, cf_ols_delta=1e-3)
            with self.assertRaisesRegex(lga.AuditError, "pred_ols_start/pred_oracle differs"):
                lga.audit_package_bundle(b_cf_bad, t1_a3_manifest_path=a3_mpath)

            # (d) 1-ulp change on a normal row's pred_ols_start is rejected even when closed_form appeared first.
            b_norm_ulp = root / "b_norm_ulp_bad"
            _rewrite_bundle(base_out, b_norm_ulp, cf_first=True, cf_ols_delta=3e-8, normal_ols_ulp=True)
            with self.assertRaisesRegex(lga.AuditError, "pred_ols_start/pred_oracle differs"):
                lga.audit_package_bundle(b_norm_ulp, t1_a3_manifest_path=a3_mpath)

            # (e) 1-ulp change on closed_form pred_oracle is still rejected (pred_oracle stays exact).
            b_ora_ulp = root / "b_cf_ora_ulp_bad"
            _rewrite_bundle(base_out, b_ora_ulp, cf_first=True, cf_ols_delta=3e-8, cf_oracle_ulp=True)
            with self.assertRaisesRegex(lga.AuditError, "pred_ols_start/pred_oracle differs"):
                lga.audit_package_bundle(b_ora_ulp, t1_a3_manifest_path=a3_mpath)


if __name__ == "__main__":
    unittest.main()
