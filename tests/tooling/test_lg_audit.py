"""Unit tests for the standalone numpy-only bundle auditor (lg_audit.py)."""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
from pathlib import Path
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
    _seed_synthetic_checkpoints,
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


def _publish_confirm_fixture(
    root: Path,
    cell_names: tuple[str, ...] = ("A00", "A01", "A11", "R1", "G00", "Gq10", "G01", "G11", "P11", "PL0", "S-d32"),
    *,
    failed_cell: tuple[int, str, str, str, str] | None = None,
    skip_predicate: object = None,
    allow_incomplete: bool = False,
) -> Path:
    sub_reg = tuple(lgm.cell_spec(n) for n in cell_names)
    work_root = root / "work"
    out_dir = root / "bundle"
    folds = _seed_synthetic_checkpoints(
        work_root, sub_reg, lgs.CONFIRM_SEEDS, failed_cell=failed_cell, skip_predicate=skip_predicate
    )
    lge.publish(
        work_root,
        out_dir,
        seeds=lgs.CONFIRM_SEEDS,
        registry=sub_reg,
        fold_cache=folds,
        n_train=_B_TINY,
        n_test=_N_TEST_TINY,
        allow_incomplete=allow_incomplete,
    )
    return out_dir


class LgAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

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
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _publish_confirm_fixture(Path(tmp))
            report = lga.audit_bundle(bundle)
            self.assertEqual(report.publication_status, "COMPLETE")
            self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Path"], "not_applicable")
            self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Bypass"], "not_applicable")
            self.assertEqual(report.verdicts["Gq10:legacy"]["gates"]["Path"], "not_applicable")
            self.assertTrue(report.verdicts["A11:legacy"]["passed"])
            self.assertFalse(report.verdicts["R1:legacy"]["passed"])
            self.assertEqual(lga.main([str(bundle)]), 0)

    def test_audit_handles_terminal_failure_and_incomplete_bundle_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle_fail = _publish_confirm_fixture(
                Path(tmp) / "f",
                cell_names=("A00", "A01", "A11"),
                failed_cell=(11, "known1hop", "strong", "A11", "full"),
            )
            rep = lga.audit_bundle(bundle_fail)
            self.assertEqual(rep.verdicts["A11:legacy"]["gates"]["L-strong"], "failed_fit")
            self.assertTrue(rep.verdicts["A01:legacy"]["passed"])

            bundle_inc = _publish_confirm_fixture(
                Path(tmp) / "inc",
                cell_names=("A00", "A11"),
                skip_predicate=lambda u: u.seed > 13,
                allow_incomplete=True,
            )
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle_inc)
            rep_inc = lga.audit_bundle(bundle_inc, allow_incomplete=True)
            self.assertEqual(rep_inc.publication_status, "INCOMPLETE 3/10")
            self.assertEqual(rep_inc.verdicts["A11:legacy"]["gates"]["N1"], "unevaluated_incomplete")

    def test_audit_fails_on_permuted_y_test_alone_and_joint_permutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Permute y_test alone within a key.
            b1 = _publish_confirm_fixture(Path(tmp) / "b1", cell_names=("A00", "A11"))
            with np.load(b1 / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            prefix = "architecture__known1hop__strong__seed11__A11__full"
            arrs[f"{prefix}__y_test"] = arrs[f"{prefix}__y_test"][::-1].copy()
            _save_npz(b1 / "arrays.npz", arrs)
            _refresh_file_sha(b1, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b1)

            # 2. Permute y_test and ALL predictions jointly (identical MSEs!) -> still fails pre-fit digest.
            b2 = _publish_confirm_fixture(Path(tmp) / "b2", cell_names=("A00", "A11"))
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
            b1 = _publish_confirm_fixture(Path(tmp) / "b1", cell_names=("A00", "A11"))
            with np.load(b1 / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            arrs["architecture__known1hop__strong__seed11__A11__full__pred_oracle"] += 0.25
            _save_npz(b1 / "arrays.npz", arrs)
            _refresh_file_sha(b1, "arrays.npz")
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(b1)

            # 2. screened fold core_source disagrees with edge_is_fallback_count.
            b2 = _publish_confirm_fixture(Path(tmp) / "b2", cell_names=("G00", "Gq10"))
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
            bundle = _publish_confirm_fixture(Path(tmp), cell_names=("A00", "A11"))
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
            bundle = _publish_confirm_fixture(Path(tmp), cell_names=("A00", "A11"))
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


if __name__ == "__main__":
    unittest.main()
