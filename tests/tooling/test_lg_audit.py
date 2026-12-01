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
            self.assertEqual(report.publication_status, "FIXTURE_COMPLETE")
            self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Path"], "not_applicable")
            self.assertEqual(report.verdicts["R1:legacy"]["gates"]["Bypass"], "not_applicable")
            self.assertEqual(report.verdicts["Gq10:legacy"]["gates"]["Path"], "not_applicable")
            self.assertTrue(report.verdicts["A11:legacy"]["passed"])
            self.assertFalse(report.verdicts["R1:legacy"]["passed"])
            self.assertEqual(lga.main([str(bundle)]), 0)

    def test_audit_passes_on_official_full_t1_registry_complete_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _publish_confirm_fixture(
                Path(tmp), cell_names=tuple(s.name for s in lgm.REGISTRY)
            )
            self.assertTrue((bundle / "COMPLETE").is_file())
            report = lga.audit_bundle(bundle)
            self.assertEqual(report.publication_status, "COMPLETE")
            self.assertEqual(len(report.verdicts), 2 * len(lgm.REGISTRY))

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
            self.assertEqual(rep_inc.publication_status, "FIXTURE_INCOMPLETE 3/10")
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

    def test_audit_enforces_official_complete_registry_and_seed_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Reduced registry claiming official COMPLETE must be rejected by audit.
            bundle = _publish_confirm_fixture(Path(tmp) / "sub", cell_names=("A00", "A11"))
            mpath = bundle / "manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["publication_status"] = "COMPLETE"
            mpath.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            (bundle / "COMPLETE").write_text("COMPLETE\n", encoding="utf-8")
            if (bundle / "FIXTURE_COMPLETE").exists():
                (bundle / "FIXTURE_COMPLETE").unlink()
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)

    def test_audit_rejects_missing_required_diag_and_accepts_legitimately_empty_diag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _publish_confirm_fixture(Path(tmp), cell_names=("A00", "A0M", "R1"))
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
            with self.assertRaises(lga.AuditError):
                lga.audit_bundle(bundle)

    def test_audit_rejects_divergent_identity_pairs_with_consistent_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. G20 vs A00 on twohop with internally consistent metrics/summaries.
            bundle = _publish_confirm_fixture(
                Path(tmp) / "g20", cell_names=("A00", "G00", "G20", "G10", "G01", "G11")
            )
            _edit_pred_keeping_bundle_consistent(
                bundle, "graph__twohop__strong__seed11__G20__full", delta=0.05
            )
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle)

            # 2. G11 vs G01 on an empty-candidate screened fold with consistent metrics/summaries.
            bundle2 = _publish_confirm_fixture(
                Path(tmp) / "g11", cell_names=("G00", "G10", "G01", "G11")
            )
            with (bundle2 / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
                empty_fold = next(
                    fr for fr in csv.DictReader(fh) if lge._candidate_tier_empty(fr)
                )
            p2 = f"graph__screened__{empty_fold['regime']}__seed{empty_fold['seed']}__G11__full"
            _edit_pred_keeping_bundle_consistent(bundle2, p2, delta=0.05)
            with self.assertRaisesRegex(lga.AuditError, "identity"):
                lga.audit_bundle(bundle2)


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
            t1_rpath.write_text('{"probe_t1_dummy": -1.0}\n', encoding="utf-8")
            with self.assertRaisesRegex(lga.AuditError, "reading"):
                lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)


if __name__ == "__main__":
    unittest.main()
