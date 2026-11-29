"""Published-bundle audits, summary/mean pins, verifier corruption tests, and real guard checks for D-066."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DIAG_DIR = str(PROJECT / "scripts" / "diagnostics")
if DIAG_DIR not in sys.path:
    sys.path.insert(0, DIAG_DIR)

import d066_leakdown as bc  # noqa: E402
import d066_learnability as learn  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_remedies as rem  # noqa: E402
import d066_synthetic as syn  # noqa: E402

VER_DIR = PROJECT / "verification" / "d066-leakdown"
_DUMMY_HEX = "a" * 64


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _pure_stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def _assert_nested_close(
    test: unittest.TestCase,
    actual: object,
    expected: object,
    path: str = "root",
) -> None:
    if isinstance(expected, dict):
        test.assertIsInstance(actual, dict, f"{path}: expected dict, got {type(actual).__name__}")
        assert isinstance(actual, dict)
        test.assertEqual(set(actual.keys()), set(expected.keys()), f"{path}: key mismatch")
        for key in expected:
            _assert_nested_close(test, actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        test.assertIsInstance(actual, list, f"{path}: expected list, got {type(actual).__name__}")
        assert isinstance(actual, list)
        test.assertEqual(len(actual), len(expected), f"{path}: length mismatch")
        for idx, (act_item, exp_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_nested_close(test, act_item, exp_item, f"{path}[{idx}]")
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, (str, int)):
        test.assertIs(type(actual), type(expected), f"{path}: type mismatch {actual!r} vs {expected!r}")
        test.assertEqual(actual, expected, f"{path}: value mismatch")
        return
    if isinstance(expected, float):
        test.assertIsInstance(actual, (int, float), f"{path}: expected float, got {type(actual).__name__}")
        assert isinstance(actual, (int, float))
        test.assertFalse(isinstance(actual, bool), f"{path}: bool is not float")
        test.assertTrue(
            math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{path}: {actual!r} != {expected!r}",
        )
        return
    test.assertEqual(actual, expected, f"{path}: mismatch")


def _corrupt_csv_cell(
    path: Path,
    column: str,
    *,
    row_idx: int = 0,
    replacement: str | None = None,
) -> None:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows[row_idx][column] = (
        str(float(rows[row_idx][column]) + 0.05) if replacement is None else replacement
    )
    bc._write_csv(path, rows)


def _make_stage_records(
    trained_by_stage: Mapping[str, Sequence[float | None]],
    untrained_by_stage: Mapping[str, Sequence[float | None]] | None = None,
    *,
    fold: str = "strong",
) -> list[bc.StageProbeRecord]:
    untrained = untrained_by_stage or {
        stage: [0.0 if v is not None else None for v in vals]
        for stage, vals in trained_by_stage.items()
    }
    records: list[bc.StageProbeRecord] = []
    for stage, tr_vals in trained_by_stage.items():
        for seed, tr_share in enumerate(tr_vals):
            un_share = untrained[stage][seed]
            for mode, share in (("trained", tr_share), ("untrained", un_share)):
                mse_ols, mse_oracle = (4.0, 1.0) if share is not None else (1.0, 1.2)
                mse_stage = mse_ols - share * (mse_ols - mse_oracle) if share is not None else 1.05
                records.append(
                    bc.StageProbeRecord(
                        fold=fold,
                        seed=seed,
                        model_state=mode,
                        stage=stage,
                        is_control=stage in bc.CONTROL_STAGES,
                        mse_stage=mse_stage,
                        mse_ols_start=mse_ols,
                        mse_oracle=mse_oracle,
                        ratio_vs_ols_start=mse_stage / mse_ols,
                        delta_vs_ols_start=mse_stage - mse_ols,
                        recoverable_share=share,
                        recoverable_status="defined" if share is not None else "undefined_nonpositive_gap",
                        selected_alpha=0.01 if stage not in bc.RAW_STAGES else None,
                        train_loo_mse=0.5 if stage not in bc.RAW_STAGES else None,
                        pred_test=np.zeros(4, dtype=np.float64),
                    ),
                )
    return records


def _make_decomp_record(fold: str, seed: int, mses: Mapping[str, float]) -> bc.DecompositionRecord:
    mse_map = dict(mses)
    rec_keys = ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
    if fold == "noise":
        recoverable: dict[str, float | None] = dict.fromkeys(rec_keys)
        status = "not_applicable_noise"
    else:
        recoverable = {
            k: paired.recoverable_share(mse_map["C0_ols_start"], mse_map[k], mse_map["oracle_exact"])
            for k in rec_keys
        }
        status = "defined" if all(v is not None for v in recoverable.values()) else "undefined_nonpositive_gap"
    zeros = np.zeros(4, dtype=np.float64)
    return bc.DecompositionRecord(
        fold=fold,
        seed=seed,
        mses=mse_map,
        recoverable=recoverable,
        recoverable_status=status,
        g_test_max_abs={"C1_head_only": 0.0, "C2_full": 0.1, "C3_g_only": 0.1, "C4_frozen_head": 0.1},
        init_model_sha256=_DUMMY_HEX,
        trained_model_sha256={"C1_head_only": _DUMMY_HEX, "C2_full": _DUMMY_HEX, "C3_g_only": _DUMMY_HEX, "C4_frozen_head": _DUMMY_HEX},
        trained_state_sha256={"C1_head_only": _DUMMY_HEX, "C2_full": _DUMMY_HEX, "C3_g_only": _DUMMY_HEX, "C4_frozen_head": _DUMMY_HEX},
        head_weight_start=(0.0,),
        head_weight_by_variant={"C1_head_only": (0.0,), "C2_full": (0.0,), "C3_g_only": (0.0,), "C4_frozen_head": (0.0,)},
        fold_fingerprint={"combined": _DUMMY_HEX},
        y_test=zeros,
        predictions=dict.fromkeys(bc.DECOMPOSITION_PRED_KEYS, zeros),
    )


def _make_paired_record(
    kind: str,
    seed: int,
    *,
    ols: float,
    head_only: float,
    full: float,
    oracle: float,
) -> paired.PairedResult:
    if kind == "noise":
        rec_full, rec_head, status = None, None, "not_applicable_noise"
    else:
        rec_full = paired.recoverable_share(ols, full, oracle)
        rec_head = paired.recoverable_share(ols, head_only, oracle)
        status = "defined" if rec_full is not None and rec_head is not None else "undefined_nonpositive_gap"
    zeros = np.zeros(4, dtype=np.float64)
    return paired.PairedResult(
        kind=kind,
        seed=seed,
        mse_ols_start=ols,
        mse_head_only=head_only,
        mse_full=full,
        mse_oracle=oracle,
        ratio_full_vs_head_only=full / head_only,
        ratio_full_vs_ols_start=full / ols,
        ratio_head_only_vs_ols_start=head_only / ols,
        ratio_oracle_vs_ols_start=oracle / ols,
        delta_full_minus_head_only=full - head_only,
        delta_full_minus_ols_start=full - ols,
        recoverable_full=rec_full,
        recoverable_head_only=rec_head,
        recoverable_status=status,
        g_abs_head_only=0.0,
        g_cpi_abs_head_only=0.0,
        g_abs_full=0.1,
        g_cpi_abs_full=0.1,
        init_state_sha256=_DUMMY_HEX,
        trained_state_sha256_head_only=_DUMMY_HEX,
        trained_state_sha256_full=_DUMMY_HEX,
        fold_fingerprint={"combined": _DUMMY_HEX},
        head_weight_start=(0.0,),
        head_weight_head_only=(0.0,),
        head_weight_full=(0.0,),
        y_test=zeros,
        pred_ols_start=zeros,
        pred_head_only=zeros,
        pred_full=zeros,
        pred_oracle=zeros,
    )


def _build_stage_records_from_preds(
    fold: str,
    seed: int,
    y: np.ndarray,
    preds_base: Mapping[str, np.ndarray],
) -> tuple[bc.StageProbeRecord, ...]:
    ols = preds_base["ols"]
    full = preds_base["full"]
    oracle = preds_base["oracle"]
    m_ols = bc._mse(ols, y)
    m_or = bc._mse(oracle, y)
    b1_pred = 0.25 * ols + 0.75 * oracle
    records: list[bc.StageProbeRecord] = []
    for mode in ("trained", "untrained"):
        for idx, stage in enumerate(bc.ALL_STAGES):
            if stage == "B0_oracle_residual_control":
                pred = oracle.copy()
            elif stage == "B1_input":
                pred = b1_pred.copy()
            elif stage == "B8_forecast":
                pred = full.copy() if mode == "trained" else ols.copy()
            elif stage == "B7_g_cpi_raw" and mode == "untrained":
                pred = ols.copy()
            else:
                w = 0.1 + 0.05 * idx if mode == "trained" else 0.02 * idx
                pred = (1.0 - w) * ols + w * oracle
            m_st = bc._mse(pred, y)
            if fold == "noise":
                share, status = None, "not_applicable_noise"
            else:
                share = paired.recoverable_share(m_ols, m_st, m_or)
                status = "defined" if share is not None else "undefined_nonpositive_gap"
            records.append(
                bc.StageProbeRecord(
                    fold=fold,
                    seed=seed,
                    model_state=mode,
                    stage=stage,
                    is_control=stage in bc.CONTROL_STAGES,
                    mse_stage=m_st,
                    mse_ols_start=m_ols,
                    mse_oracle=m_or,
                    ratio_vs_ols_start=m_st / m_ols,
                    delta_vs_ols_start=m_st - m_ols,
                    recoverable_share=share,
                    recoverable_status=status,
                    selected_alpha=None if stage in bc.RAW_STAGES else 1.0,
                    train_loo_mse=None if stage in bc.RAW_STAGES else 0.4,
                    pred_test=pred,
                ),
            )
    return tuple(records)


def _make_clean_bc_bundle(root: Path) -> tuple[bc.LeakdownOutputs, bc.BCVerificationContract]:
    outputs = bc.LeakdownOutputs(
        stages_csv=root / "stages.csv",
        decomposition_csv=root / "decomposition.csv",
        dynamics_csv=root / "dynamics.csv",
        manifest=root / "bc-manifest.json",
        predictions=root / "bc-predictions.npz",
    )
    rng = np.random.default_rng(2026)
    n_test = 16
    decomp_rows: list[dict[str, object]] = []
    stage_rows: list[dict[str, object]] = []
    dyn_rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    y_hashes: dict[tuple[str, int], str] = {}
    comb_hashes: dict[tuple[str, int], str] = {}

    for fold_idx, fold in enumerate(("strong", "noise")):
        seed = 0
        y = rng.standard_normal(n_test).astype(np.float64)
        ols = y + (2.0 if fold == "strong" else 0.8) * np.ones(n_test, dtype=np.float64)
        oracle = y + (0.5 if fold == "strong" else 0.85) * np.ones(n_test, dtype=np.float64)
        preds = {
            "C0_ols_start": ols,
            "C1_head_only": ols + 0.05,
            "C2_full": 0.6 * ols + 0.4 * oracle,
            "C3_g_only": ols + 0.3,
            "C4_frozen_head": 0.65 * ols + 0.35 * oracle,
            "C5_oracle_head": oracle.copy(),
            "oracle_exact": oracle.copy(),
        }
        mses = {k: bc._mse(v, y) for k, v in preds.items()}
        rec_keys = ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
        if fold == "noise":
            rec_map: dict[str, float | None] = dict.fromkeys(rec_keys)
            rec_status = "not_applicable_noise"
        else:
            rec_map = {k: paired.recoverable_share(mses["C0_ols_start"], mses[k], mses["oracle_exact"]) for k in rec_keys}
            rec_status = "defined"
        comb_hex = f"{fold_idx + 1:064x}"
        decomp = bc.DecompositionRecord(
            fold=fold,
            seed=seed,
            mses=mses,
            recoverable=rec_map,
            recoverable_status=rec_status,
            g_test_max_abs={"C1_head_only": 0.0, "C2_full": 0.2, "C3_g_only": 0.3, "C4_frozen_head": 0.2},
            init_model_sha256=_DUMMY_HEX,
            trained_model_sha256={"C1_head_only": _DUMMY_HEX, "C2_full": _DUMMY_HEX, "C3_g_only": _DUMMY_HEX, "C4_frozen_head": _DUMMY_HEX},
            trained_state_sha256={"C1_head_only": _DUMMY_HEX, "C2_full": _DUMMY_HEX, "C3_g_only": _DUMMY_HEX, "C4_frozen_head": _DUMMY_HEX},
            head_weight_start=(0.0,),
            head_weight_by_variant={"C1_head_only": (0.0,), "C2_full": (0.0,), "C3_g_only": (0.0,), "C4_frozen_head": (0.0,)},
            fold_fingerprint={"combined": comb_hex},
            y_test=y,
            predictions=preds,
        )
        stages = _build_stage_records_from_preds(
            fold,
            seed,
            y,
            {"ols": ols, "full": preds["C2_full"], "oracle": oracle},
        )
        dynamics = tuple(
            bc.EpochDynamicsRecord(
                fold=fold,
                seed=seed,
                variant=variant,
                epoch=1,
                train_loss=0.5,
                g_train_l2=0.1,
                g_train_rms=0.1,
                g_train_abs_mean=0.1,
                g_test_l2=0.1,
                g_test_rms=0.1,
                g_test_abs_mean=0.1,
                grad_norm_model_decay=0.1,
                grad_norm_model_no_decay=0.1,
                grad_norm_head_decay=0.1,
                grad_norm_head_no_decay=0.1,
                disp_model_decay=0.1,
                disp_model_no_decay=0.1,
                disp_head_decay=0.1,
                disp_head_no_decay=0.1,
                decoder_out_weight_norm=0.1,
                decoder_out_bias_abs=0.01,
                attn_layer1_true_edge_train_mean=1.0,
                attn_layer2_true_edge_train_mean=1.0,
                attn_layer1_true_edge_test_mean=1.0,
                attn_layer2_true_edge_test_mean=1.0,
            )
            for variant in bc.DYNAMICS_VARIANTS
        )
        fold_res = bc.BCFoldResult(decomp, stages, dynamics, _DUMMY_HEX)
        bc._record_predictions(pred_arrays, fold_res)
        decomp_rows.append(bc._decomp_csv_row(decomp, 0.1))
        stage_rows.extend(bc._stage_csv_row(st) for st in stages)
        dyn_rows.extend(bc._dynamics_csv_row(dyn) for dyn in dynamics)
        y_hashes[(fold, seed)] = _array_sha256(y)
        comb_hashes[(fold, seed)] = comb_hex

    bc._write_csv(outputs.decomposition_csv, decomp_rows)
    bc._write_csv(outputs.stages_csv, stage_rows)
    bc._write_csv(outputs.dynamics_csv, dyn_rows)
    bc._write_predictions(outputs.predictions, pred_arrays)
    pairs = (("strong", 0), ("noise", 0))
    contract = bc.BCVerificationContract(
        expected_decomp_pairs=pairs,
        expected_stage_pairs=pairs,
        expected_epochs=1,
        expected_n_test=n_test,
        expected_y_test_sha256=y_hashes,
        expected_fold_combined_sha256=comb_hashes,
    )
    return outputs, contract


def _make_clean_d_bundle(root: Path) -> tuple[learn.LearnabilityOutputs, learn.DVerificationContract]:
    outputs = learn.LearnabilityOutputs(
        learnability_csv=root / "learnability.csv",
        stages_csv=root / "learnability-stages.csv",
        manifest=root / "d-manifest.json",
        predictions=root / "d-predictions.npz",
    )
    rng = np.random.default_rng(2027)
    n_test = 16
    y = rng.standard_normal(n_test).astype(np.float64)
    shared_test_sha = "b" * 64
    cells = (
        learn.DCellId("strong", 109, 5, "iid", 0),
        learn.DCellId("strong", 218, 5, "iid", 0),
    )
    learn_rows: list[dict[str, object]] = []
    stage_rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    y_hashes: dict[learn.DCellId, str] = {}
    comb_hashes: dict[learn.DCellId, str] = {}
    test_hashes: dict[learn.DCellId, str] = {}

    for idx, cid in enumerate(cells):
        ols = y + (2.0 - 0.1 * idx) * np.ones(n_test, dtype=np.float64)
        oracle = y + 0.5 * np.ones(n_test, dtype=np.float64)
        full = (0.6 - 0.1 * idx) * ols + (0.4 + 0.1 * idx) * oracle
        m_ols = bc._mse(ols, y)
        m_full = bc._mse(full, y)
        m_or = bc._mse(oracle, y)
        rec = paired.recoverable_share(m_ols, m_full, m_or)
        comb_hex = f"{idx + 10:064x}"
        stages = _build_stage_records_from_preds(
            cid.condition,
            cid.seed,
            y,
            {"ols": ols, "full": full, "oracle": oracle},
        )
        res = learn.DCellResult(
            cell_id=cid,
            mse_ols_start=m_ols,
            mse_full=m_full,
            mse_oracle=m_or,
            recoverable_full=rec,
            recoverable_status="defined",
            g_max_full=0.2,
            init_model_sha256=_DUMMY_HEX,
            trained_model_sha256=_DUMMY_HEX,
            trained_state_sha256=_DUMMY_HEX,
            fold_fingerprint={"combined": comb_hex},
            test_set_sha256=shared_test_sha,
            y_test=y.copy(),
            pred_ols_start=ols.copy(),
            pred_full=full.copy(),
            pred_oracle=oracle.copy(),
            stage_records=stages,
        )
        learn._record_cell_predictions(pred_arrays, res)
        learn_rows.append(learn._learnability_csv_row(res, 0.1))
        stage_rows.extend(learn._d_stage_csv_row(cid, st) for st in stages)
        y_hashes[cid] = _array_sha256(y)
        comb_hashes[cid] = comb_hex
        test_hashes[cid] = shared_test_sha

    bc._write_csv(outputs.learnability_csv, learn_rows)
    bc._write_csv(outputs.stages_csv, stage_rows)
    bc._write_predictions(outputs.predictions, pred_arrays)
    contract = learn.DVerificationContract(
        expected_cells=cells,
        expected_n_test=n_test,
        expected_y_test_sha256=y_hashes,
        expected_fold_combined_sha256=comb_hashes,
        expected_test_set_sha256=test_hashes,
        canonical=False,
    )
    return outputs, contract


def _recompute_published_bc_summary(decomp_csv: Path, stages_csv: Path) -> dict[str, object]:
    """Independently recompute bc-manifest.json['summary'] from CSV columns alone."""
    with decomp_csv.open(newline="") as fh:
        decomp_rows = list(csv.DictReader(fh))
    with stages_csv.open(newline="") as fh:
        stage_rows = list(csv.DictReader(fh))

    mse_col_by_key = {
        "C0_ols_start": "mse_ols_start",
        "C1_head_only": "mse_head_only",
        "C2_full": "mse_full",
        "C3_g_only": "mse_g_only",
        "C4_frozen_head": "mse_frozen_head",
        "C5_oracle_head": "mse_oracle_head",
        "oracle_exact": "mse_oracle",
    }
    rec_col_by_key = {
        "C1_head_only": "recoverable_head_only",
        "C2_full": "recoverable_full",
        "C3_g_only": "recoverable_g_only",
        "C4_frozen_head": "recoverable_frozen_head",
        "C5_oracle_head": "recoverable_oracle_head",
    }

    by_fold: dict[str, list[dict[str, str]]] = {}
    for row in decomp_rows:
        by_fold.setdefault(row["fold"], []).append(row)

    c_by_fold: dict[str, object] = {}
    noise_full_head_mean: float | None = None
    for fold, group in by_fold.items():
        r_fh = [float(r["mse_full"]) / float(r["mse_head_only"]) for r in group]
        r_fo = [float(r["mse_full"]) / float(r["mse_ols_start"]) for r in group]
        r_go = [float(r["mse_g_only"]) / float(r["mse_ols_start"]) for r in group]
        r_fr_o = [float(r["mse_frozen_head"]) / float(r["mse_ols_start"]) for r in group]
        r_f_fr = [float(r["mse_full"]) / float(r["mse_frozen_head"]) for r in group]
        if fold == "noise":
            noise_full_head_mean = sum(r_fh) / len(r_fh)
        valid_rec = [r for r in group if r["recoverable_status"] == "defined"]
        rec_summary: dict[str, object] | None = None
        if fold != "noise" and len(valid_rec) == len(group) and len(valid_rec) >= 5:
            rec_summary = {
                key: _pure_stats([float(r[col]) for r in valid_rec])
                for key, col in rec_col_by_key.items()
            }
        c_by_fold[fold] = {
            "n_seeds": len(group),
            "n_valid_recoverable_seeds": len(valid_rec),
            "mses": {key: _pure_stats([float(r[col]) for r in group]) for key, col in mse_col_by_key.items()},
            "ratio_full_vs_head_only": _pure_stats(r_fh),
            "ratio_full_vs_ols_start": _pure_stats(r_fo),
            "ratio_g_only_vs_ols_start": _pure_stats(r_go),
            "ratio_frozen_head_vs_ols_start": _pure_stats(r_fr_o),
            "ratio_full_vs_frozen_head": _pure_stats(r_f_fr),
            "delta_full_minus_frozen_head": _pure_stats([float(r["mse_full"]) - float(r["mse_frozen_head"]) for r in group]),
            "gain_vs_ols_start": {
                key: _pure_stats([float(r["mse_ols_start"]) - float(r[mse_col_by_key[key]]) for r in group])
                for key in rec_col_by_key
            },
            "recoverable": rec_summary,
        }

    strong_ratios = [float(r["mse_full"]) / float(r["mse_head_only"]) for r in by_fold["strong"]]
    strong_mean = sum(strong_ratios) / len(strong_ratios)
    if strong_mean < bc.C_INERT_LOW:
        c_label = "lift"
    elif strong_mean > bc.C_INERT_HIGH:
        c_label = "diluting"
    else:
        c_label = "inert"

    strong_stages = [r for r in stage_rows if r["fold"] == "strong"]
    by_ms: dict[tuple[str, str], list[float]] = {}
    for r in strong_stages:
        by_ms.setdefault((r["model_state"], r["stage"]), []).append(float(r["recoverable_share"]))

    mean_trained: dict[str, float] = {}
    stage_controls: dict[str, object] = {}
    for stage in bc.ALL_STAGES:
        tr_vals = by_ms[("trained", stage)]
        un_vals = by_ms[("untrained", stage)]
        tr_mean = sum(tr_vals) / len(tr_vals)
        un_mean = sum(un_vals) / len(un_vals)
        mean_trained[stage] = tr_mean
        diff = tr_mean - un_mean
        stage_controls[stage] = {
            "trained_mean_share": tr_mean,
            "untrained_mean_share": un_mean,
            "trained_minus_untrained": diff,
            "label": (
                "present_without_demonstrated_learned_encoding"
                if diff <= bc.UNTRAINED_DELTA_THRESHOLD
                else "learned_gain_over_untrained"
            ),
        }

    drops = [
        {
            "path_index": idx,
            "from_stage": bc.PRIMARY_STAGE_PATH[idx],
            "to_stage": bc.PRIMARY_STAGE_PATH[idx + 1],
            "from_mean_share": mean_trained[bc.PRIMARY_STAGE_PATH[idx]],
            "to_mean_share": mean_trained[bc.PRIMARY_STAGE_PATH[idx + 1]],
            "drop": mean_trained[bc.PRIMARY_STAGE_PATH[idx]] - mean_trained[bc.PRIMARY_STAGE_PATH[idx + 1]],
            "exceeds_threshold": (
                mean_trained[bc.PRIMARY_STAGE_PATH[idx]] - mean_trained[bc.PRIMARY_STAGE_PATH[idx + 1]]
            ) > bc.STAGE_DROP_THRESHOLD,
        }
        for idx in range(len(bc.PRIMARY_STAGE_PATH) - 1)
    ]
    ordered_drops = sorted(drops, key=lambda d: (-float(d["drop"]), int(d["path_index"])))  # type: ignore[arg-type]
    eligible = [d for d in ordered_drops if bool(d["exceeds_threshold"])]
    max_drop = float(eligible[0]["drop"])  # type: ignore[arg-type]
    top = [d for d in eligible if max_drop - float(d["drop"]) <= bc.STAGE_TIE_TOLERANCE]  # type: ignore[arg-type]
    bottlenecks = [str(d["to_stage"]) for d in top]
    b_status = "single_stage_readout_recovery_drop" if len(top) == 1 else "joint_readout_recovery_drop"

    return {
        "phase_b_stage_ranking": {
            "status": b_status,
            "reason": None,
            "n_seeds": 5,
            "n_valid_seeds": 5,
            "bottleneck_stages": bottlenecks,
            "stage_mean_shares": {s: mean_trained[s] for s in bc.PRIMARY_STAGE_PATH},
            "ordered_drops": ordered_drops,
            "stage_controls": stage_controls,
            "calibrated_g_diagnostic": {
                "decoder_hidden_mean_share": mean_trained["B6_decoder_hidden_cpi"],
                "g_cpi_calibrated_mean_share": mean_trained["B7_g_cpi_calibrated"],
                "g_cpi_raw_mean_share": mean_trained["B7_g_cpi_raw"],
                "drop_hidden_to_calibrated_g": mean_trained["B6_decoder_hidden_cpi"] - mean_trained["B7_g_cpi_calibrated"],
                "drop_calibrated_g_to_raw_g": mean_trained["B7_g_cpi_calibrated"] - mean_trained["B7_g_cpi_raw"],
            },
            "prior_ranking": list(bc.HEERA_PRIOR_ORDER),
            "noise_mean_full_vs_head_ratio": noise_full_head_mean,
            "noise_parity_failure": bool(noise_full_head_mean is not None and noise_full_head_mean > bc.NOISE_PARITY_MAX_RATIO),
        },
        "phase_c_strong_classification": {
            "label": c_label,
            "n_seeds": len(strong_ratios),
            "min_seeds_required": 5,
            "mean_ratio": strong_mean,
            "min_ratio": min(strong_ratios),
            "max_ratio": max(strong_ratios),
            "band": [bc.C_INERT_LOW, bc.C_INERT_HIGH],
        },
        "phase_c_by_fold": c_by_fold,
    }


def _recompute_published_e_evaluated(remedies_csv: Path) -> dict[str, object]:
    """Independently recompute e-manifest.json['summary']['evaluated_remedies'] from remedies.csv."""
    with remedies_csv.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "run"]

    evaluated: dict[str, object] = {}
    for rid in rem.ELIGIBLE_REMEDIES:
        strong = sorted([r for r in rows if r["remedy"] == rid and r["fold"] == "strong"], key=lambda r: int(r["seed"]))
        noise = sorted([r for r in rows if r["remedy"] == rid and r["fold"] == "noise"], key=lambda r: int(r["seed"]))
        rec_rem = [
            (float(r["mse_ols_start"]) - float(r["mse_remedy"]))
            / (float(r["mse_ols_start"]) - float(r["mse_oracle"]))
            for r in strong
        ]
        rec_full = [
            (float(r["mse_ols_start"]) - float(r["mse_full_baseline"]))
            / (float(r["mse_ols_start"]) - float(r["mse_oracle"]))
            for r in strong
        ]
        diffs = [a - b for a, b in zip(rec_rem, rec_full, strict=True)]
        noise_ratios = [float(r["mse_remedy"]) / float(r["mse_ols_start"]) for r in noise]
        mean_rem = sum(rec_rem) / len(rec_rem)
        mean_full = sum(rec_full) / len(rec_full)
        mean_diff = sum(diffs) / len(diffs)
        mean_noise = sum(noise_ratios) / len(noise_ratios)
        sig_ok = mean_diff > 0.0
        noise_ok = mean_noise <= rem.NOISE_PARITY_MAX_RATIO
        improved = sig_ok and noise_ok
        if improved:
            verdict = "exploratory_improvement"
        elif sig_ok and not noise_ok:
            verdict = "rejected_noise_parity_failure"
        elif not sig_ok and noise_ok:
            verdict = "no_exploratory_improvement_signal_tie_or_worse"
        else:
            verdict = "rejected_signal_and_noise"
        evaluated[rid] = {
            "remedy": rid,
            "evaluable": True,
            "n_strong_seeds": len(strong),
            "n_noise_seeds": len(noise),
            "all_five_oracle_gaps_positive": True,
            "strong_recoverable_remedy": _pure_stats(rec_rem),
            "strong_recoverable_full_baseline": _pure_stats(rec_full),
            "strong_recoverable_diff_vs_full": _pure_stats(diffs),
            "noise_ratio_vs_ols_start": _pure_stats(noise_ratios),
            "mean_strong_recoverable_remedy": mean_rem,
            "mean_strong_recoverable_full_baseline": mean_full,
            "mean_strong_recoverable_diff_vs_full": mean_diff,
            "mean_noise_ratio_vs_ols_start": mean_noise,
            "signal_improvement_passed": sig_ok,
            "noise_parity_passed": noise_ok,
            "exploratory_signal_improvement": improved,
            "exploratory_verdict": verdict,
            "confirmatory_claim": False,
            "adopted_into_v2": False,
            "standing": "exploratory_only_same_seeds_as_selection",
        }
    return evaluated


class SummarizeBCTests(unittest.TestCase):
    def test_summarize_bc_separates_strong_from_noise_and_head_only_from_ols(self) -> None:
        # Strong: full/head-only ratios have mean 0.97 (<0.99 -> lift, median 0.995 -> inert),
        # while full/OLS-start ratios have mean 1.1155 (>1.01 -> diluting).
        strong_fh = (0.995, 0.995, 0.995, 0.995, 0.870)
        # Noise: full/head-only ratios have mean 1.04 (>1.02 -> parity failure, median 1.01 -> pass),
        # while full/OLS-start ratios have mean 0.936 (<=1.02 -> pass).
        noise_fh = (1.01, 1.01, 1.01, 1.01, 1.16)

        decomps: list[bc.DecompositionRecord] = []
        for seed, ratio in enumerate(strong_fh):
            c1 = 4.6
            decomps.append(
                _make_decomp_record(
                    "strong",
                    seed,
                    {
                        "C0_ols_start": 4.0,
                        "C1_head_only": c1,
                        "C2_full": c1 * ratio,
                        "C3_g_only": 4.5,
                        "C4_frozen_head": 4.3,
                        "C5_oracle_head": 1.0,
                        "oracle_exact": 1.0,
                    },
                ),
            )
        for seed, ratio in enumerate(noise_fh):
            c1 = 1.8
            decomps.append(
                _make_decomp_record(
                    "noise",
                    seed,
                    {
                        "C0_ols_start": 2.0,
                        "C1_head_only": c1,
                        "C2_full": c1 * ratio,
                        "C3_g_only": 2.5,
                        "C4_frozen_head": 1.9,
                        "C5_oracle_head": 2.0,
                        "oracle_exact": 2.0,
                    },
                ),
            )

        stages = _make_stage_records(
            {
                "B1_input": [0.9, 0.9, 0.9, 0.9, 0.9],
                "B2_tcn_h0_nbr": [0.9, 0.9, 0.9, 0.9, 0.1],
                "B4_rgat_h2_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
                "B5_skip_concat_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
                "B6_decoder_hidden_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
                "B7_g_cpi_raw": [0.9, 0.9, 0.9, 0.9, 0.1],
                "B8_forecast": [0.9, 0.9, 0.9, 0.9, 0.1],
            },
        )
        summary = bc.summarize_bc(decomps, stages)

        cls = summary["phase_c_strong_classification"]
        assert isinstance(cls, dict)
        self.assertEqual(cls["label"], "lift")
        self.assertAlmostEqual(float(cls["mean_ratio"]), 0.97, places=12)

        ranking = summary["phase_b_stage_ranking"]
        assert isinstance(ranking, dict)
        self.assertIsNotNone(ranking["noise_mean_full_vs_head_ratio"])
        self.assertAlmostEqual(float(ranking["noise_mean_full_vs_head_ratio"]), 1.04, places=12)
        self.assertIs(ranking["noise_parity_failure"], True)
        self.assertEqual(ranking["bottleneck_stages"], ["B2_tcn_h0_nbr"])

        by_fold = summary["phase_c_by_fold"]
        assert isinstance(by_fold, dict)
        strong_fold = by_fold["strong"]
        noise_fold = by_fold["noise"]
        assert isinstance(strong_fold, dict) and isinstance(noise_fold, dict)
        self.assertAlmostEqual(float(strong_fold["ratio_full_vs_head_only"]["mean"]), 0.97, places=12)
        self.assertAlmostEqual(float(strong_fold["ratio_full_vs_ols_start"]["mean"]), 4.6 * 0.97 / 4.0, places=12)
        self.assertAlmostEqual(float(noise_fold["ratio_full_vs_head_only"]["mean"]), 1.04, places=12)
        self.assertAlmostEqual(float(noise_fold["ratio_full_vs_ols_start"]["mean"]), 1.8 * 1.04 / 2.0, places=12)
        self.assertIsNone(noise_fold["recoverable"])
        self.assertIsNotNone(strong_fold["recoverable"])


class PublishedBundleAuditTests(unittest.TestCase):
    def test_published_bundles_exist_and_match_pinned_hashes(self) -> None:
        required_files = (
            "paired-manifest.json",
            "paired.csv",
            "paired-predictions.npz",
            "bc-manifest.json",
            "stages.csv",
            "decomposition.csv",
            "dynamics.csv",
            "bc-predictions.npz",
            "d-manifest.json",
            "learnability.csv",
            "learnability-stages.csv",
            "d-predictions.npz",
            "e-manifest.json",
            "remedies.csv",
            "e-predictions.npz",
        )
        for name in required_files:
            self.assertTrue((VER_DIR / name).is_file(), f"missing published artifact: {name}")

        paired_man_sha = _sha256(VER_DIR / "paired-manifest.json")
        bc_man_sha = _sha256(VER_DIR / "bc-manifest.json")
        d_man_sha = _sha256(VER_DIR / "d-manifest.json")
        paired_npz_sha = _sha256(VER_DIR / "paired-predictions.npz")

        self.assertEqual(paired_man_sha, bc.PINNED_PAIRED_MANIFEST_SHA256)
        self.assertEqual(paired_man_sha, learn.PINNED_PAIRED_MANIFEST_SHA256)
        self.assertEqual(paired_man_sha, rem.PINNED_PAIRED_MANIFEST_SHA256)
        self.assertEqual(paired_npz_sha, rem.PINNED_PAIRED_PREDICTIONS_SHA256)
        self.assertEqual(bc_man_sha, learn.PINNED_BC_MANIFEST_SHA256)
        self.assertEqual(bc_man_sha, rem.PINNED_BC_MANIFEST_SHA256)
        self.assertEqual(d_man_sha, rem.PINNED_D_MANIFEST_SHA256)

        manifest_outputs = (
            ("paired-manifest.json", {"paired_csv": "paired.csv", "paired_predictions_npz": "paired-predictions.npz"}),
            (
                "bc-manifest.json",
                {
                    "stages_csv": "stages.csv",
                    "decomposition_csv": "decomposition.csv",
                    "dynamics_csv": "dynamics.csv",
                    "bc_predictions_npz": "bc-predictions.npz",
                },
            ),
            (
                "d-manifest.json",
                {
                    "learnability_csv": "learnability.csv",
                    "learnability_stages_csv": "learnability-stages.csv",
                    "d_predictions_npz": "d-predictions.npz",
                },
            ),
            ("e-manifest.json", {"remedies_csv": "remedies.csv", "e_predictions_npz": "e-predictions.npz"}),
        )
        for man_name, file_map in manifest_outputs:
            manifest = json.loads((VER_DIR / man_name).read_text())
            recorded = manifest["output_sha256"]
            for key, filename in file_map.items():
                self.assertEqual(_sha256(VER_DIR / filename), recorded[key], f"{man_name}:{key}")

    def test_published_bc_manifest_summary_recomputed_from_csvs_and_e2_reason(self) -> None:
        bc_manifest_path = VER_DIR / "bc-manifest.json"
        decomp_csv = VER_DIR / "decomposition.csv"
        stages_csv = VER_DIR / "stages.csv"
        for path in (bc_manifest_path, decomp_csv, stages_csv):
            self.assertTrue(path.is_file(), f"missing published file: {path.name}")

        recorded_summary = json.loads(bc_manifest_path.read_text())["summary"]
        independent_summary = _recompute_published_bc_summary(decomp_csv, stages_csv)
        _assert_nested_close(self, recorded_summary, independent_summary, "bc_manifest.summary")

        with decomp_csv.open(newline="") as fh:
            decomp_recs = [
                _make_decomp_record(
                    r["fold"],
                    int(r["seed"]),
                    {
                        "C0_ols_start": float(r["mse_ols_start"]),
                        "C1_head_only": float(r["mse_head_only"]),
                        "C2_full": float(r["mse_full"]),
                        "C3_g_only": float(r["mse_g_only"]),
                        "C4_frozen_head": float(r["mse_frozen_head"]),
                        "C5_oracle_head": float(r["mse_oracle_head"]),
                        "oracle_exact": float(r["mse_oracle"]),
                    },
                )
                for r in csv.DictReader(fh)
            ]
        with stages_csv.open(newline="") as fh:
            stage_recs = [
                bc.StageProbeRecord(
                    fold=r["fold"],
                    seed=int(r["seed"]),
                    model_state=r["model_state"],
                    stage=r["stage"],
                    is_control=r["is_control"] == "True",
                    mse_stage=float(r["mse_stage"]),
                    mse_ols_start=float(r["mse_ols_start"]),
                    mse_oracle=float(r["mse_oracle"]),
                    ratio_vs_ols_start=float(r["ratio_vs_ols_start"]),
                    delta_vs_ols_start=float(r["delta_vs_ols_start"]),
                    recoverable_share=None if r["recoverable_share"] == "" else float(r["recoverable_share"]),
                    recoverable_status=r["recoverable_status"],
                    selected_alpha=None if r["selected_alpha"] == "" else float(r["selected_alpha"]),
                    train_loo_mse=None if r["train_loo_mse"] == "" else float(r["train_loo_mse"]),
                    pred_test=np.zeros(1, dtype=np.float64),
                )
                for r in csv.DictReader(fh)
            ]
        _assert_nested_close(self, bc.summarize_bc(decomp_recs, stage_recs), recorded_summary, "summarize_bc(published)")

        # Pin the two published strong five-seed means hardcoded in REMEDY_REGISTRY["E2"].unrun_reason.
        strong_fold = independent_summary["phase_c_by_fold"]["strong"]  # type: ignore[index]
        full_vs_ols = float(strong_fold["ratio_full_vs_ols_start"]["mean"])  # type: ignore[index]
        frozen_vs_ols = float(strong_fold["ratio_frozen_head_vs_ols_start"]["mean"])  # type: ignore[index]
        e2_reason = rem.REMEDY_REGISTRY["E2"].unrun_reason
        self.assertIn(f"{full_vs_ols:.10f}", e2_reason)
        self.assertIn(f"{frozen_vs_ols:.10f}", e2_reason)

    def test_published_e_bundle_unconditionally_verified_and_independently_recomputed(self) -> None:
        canon = rem.RemediesOutputs()
        paired_npz = VER_DIR / "paired-predictions.npz"
        for path in (canon.manifest, canon.remedies_csv, canon.predictions, paired_npz):
            self.assertTrue(path.is_file(), f"missing published Wave E artifact: {path.name}")

        report = rem.verify_published_e_bundle(
            canon,
            paired_predictions_file=paired_npz,
            require_canonical=True,
        )
        self.assertEqual(report, {"run_rows": 20, "unrun_rows": 4, "total_rows": 24})

        recorded_eval = json.loads(canon.manifest.read_text())["summary"]["evaluated_remedies"]
        independent_eval = _recompute_published_e_evaluated(canon.remedies_csv)
        _assert_nested_close(self, recorded_eval, independent_eval, "e_manifest.summary.evaluated_remedies")

        # Published E1 strong per-seed share diffs have positive arithmetic mean and negative median.
        with canon.remedies_csv.open(newline="") as fh:
            e1_diffs = [
                float(r["diff_recoverable_vs_full"])
                for r in csv.DictReader(fh)
                if r["status"] == "run" and r["remedy"] == "E1" and r["fold"] == "strong"
            ]
        self.assertEqual(len(e1_diffs), 5)
        self.assertGreater(sum(e1_diffs) / len(e1_diffs), 0.0)
        self.assertLess(float(np.median(e1_diffs)), 0.0)
        self.assertIs(recorded_eval["E1"]["signal_improvement_passed"], True)


class AsymmetricMeanNotMedianTests(unittest.TestCase):
    def test_rank_stage_drops_uses_arithmetic_mean_not_median(self) -> None:
        trained = {
            "B1_input": [0.9, 0.9, 0.9, 0.9, 0.9],
            "B2_tcn_h0_nbr": [0.9, 0.9, 0.9, 0.9, 0.1],
            "B4_rgat_h2_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
            "B5_skip_concat_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
            "B6_decoder_hidden_cpi": [0.9, 0.9, 0.9, 0.9, 0.1],
            "B7_g_cpi_raw": [0.9, 0.9, 0.9, 0.9, 0.1],
            "B8_forecast": [0.9, 0.9, 0.9, 0.9, 0.1],
        }
        untrained = {
            "B1_input": [0.9, 0.9, 0.9, 0.9, 0.9],
            "B2_tcn_h0_nbr": [0.0, 0.0, 0.0, 0.0, 0.0],
            # Untrained mean 0.576 vs median 0.72: trained mean (0.74) - 0.576 > 0.05,
            # while 0.74 - 0.72 = 0.02 <= 0.05 flips the control label under median.
            "B4_rgat_h2_cpi": [0.72, 0.72, 0.72, 0.72, 0.0],
            "B5_skip_concat_cpi": [0.0, 0.0, 0.0, 0.0, 0.0],
            "B6_decoder_hidden_cpi": [0.0, 0.0, 0.0, 0.0, 0.0],
            "B7_g_cpi_raw": [0.0, 0.0, 0.0, 0.0, 0.0],
            "B8_forecast": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
        res = bc.rank_stage_drops(
            _make_stage_records(trained, untrained),
            noise_mean_full_vs_head_ratio=1.01,
        )
        self.assertEqual(res["status"], "single_stage_readout_recovery_drop")
        self.assertEqual(res["bottleneck_stages"], ["B2_tcn_h0_nbr"])
        shares = res["stage_mean_shares"]
        assert isinstance(shares, dict)
        self.assertAlmostEqual(float(shares["B1_input"]), 0.9, places=12)
        self.assertAlmostEqual(float(shares["B2_tcn_h0_nbr"]), 0.74, places=12)
        ordered = res["ordered_drops"]
        assert isinstance(ordered, list)
        self.assertAlmostEqual(float(ordered[0]["drop"]), 0.16, places=12)
        b4_ctrl = res["stage_controls"]["B4_rgat_h2_cpi"]  # type: ignore[index]
        self.assertAlmostEqual(float(b4_ctrl["untrained_mean_share"]), 0.576, places=12)
        self.assertEqual(b4_ctrl["label"], "learned_gain_over_untrained")

    def test_summarize_paired_uses_arithmetic_mean_not_median(self) -> None:
        # Four identical seeds plus one outlier separate mean from median across all fields.
        strong = [
            _make_paired_record("strong", s, ols=4.0, head_only=4.0, full=mse_f, oracle=1.0)
            for s, mse_f in enumerate((3.7, 3.7, 3.7, 3.7, 1.3))
        ]
        noise = [
            _make_paired_record("noise", s, ols=1.0, head_only=1.0, full=mse_f, oracle=1.0)
            for s, mse_f in enumerate((1.0, 1.0, 1.0, 1.0, 1.2))
        ]
        summary = paired.summarize_paired([*strong, *noise])
        self.assertAlmostEqual(float(summary["strong"]["recoverable_full"]["mean"]), 0.26, places=12)  # type: ignore[index]
        self.assertAlmostEqual(float(summary["strong"]["mse_full"]["mean"]), 3.22, places=12)  # type: ignore[index]
        self.assertAlmostEqual(float(summary["strong"]["ratio_full_vs_head_only"]["mean"]), 0.805, places=12)  # type: ignore[index]
        self.assertAlmostEqual(float(summary["noise"]["ratio_full_vs_ols_start"]["mean"]), 1.04, places=12)  # type: ignore[index]

    def test_summarize_d_uses_arithmetic_mean_not_median(self) -> None:
        zeros = np.zeros(4, dtype=np.float64)
        strong_shares = (0.1, 0.1, 0.1, 0.1, 0.9)
        b2_shares = (0.9, 0.9, 0.9, 0.9, 0.1)
        noise_fulls = (1.0, 1.0, 1.0, 1.0, 1.2)
        cells: list[learn.DCellResult] = []
        for seed in range(5):
            st_recs = _make_stage_records(
                {
                    "B1_input": [0.9],
                    "B2_tcn_h0_nbr": [b2_shares[seed]],
                    "B4_rgat_h2_cpi": [b2_shares[seed]],
                    "B5_skip_concat_cpi": [b2_shares[seed]],
                    "B6_decoder_hidden_cpi": [b2_shares[seed]],
                    "B7_g_cpi_raw": [b2_shares[seed]],
                    "B8_forecast": [b2_shares[seed]],
                },
            )
            st_recs_seeded = tuple(dataclasses.replace(r, seed=seed) for r in st_recs)
            m_full_s = 4.0 - strong_shares[seed] * 3.0
            cells.append(
                learn.DCellResult(
                    cell_id=learn.DCellId("strong", 109, 5, "iid", seed),
                    mse_ols_start=4.0,
                    mse_full=m_full_s,
                    mse_oracle=1.0,
                    recoverable_full=strong_shares[seed],
                    recoverable_status="defined",
                    g_max_full=0.1,
                    init_model_sha256=_DUMMY_HEX,
                    trained_model_sha256=_DUMMY_HEX,
                    trained_state_sha256=_DUMMY_HEX,
                    fold_fingerprint={"combined": _DUMMY_HEX},
                    test_set_sha256=_DUMMY_HEX,
                    y_test=zeros,
                    pred_ols_start=zeros,
                    pred_full=zeros,
                    pred_oracle=zeros,
                    stage_records=st_recs_seeded,
                ),
            )
            cells.append(
                learn.DCellResult(
                    cell_id=learn.DCellId("noise", 109, 5, "iid", seed),
                    mse_ols_start=1.0,
                    mse_full=noise_fulls[seed],
                    mse_oracle=1.0,
                    recoverable_full=None,
                    recoverable_status="not_applicable_noise",
                    g_max_full=0.1,
                    init_model_sha256=_DUMMY_HEX,
                    trained_model_sha256=_DUMMY_HEX,
                    trained_state_sha256=_DUMMY_HEX,
                    fold_fingerprint={"combined": _DUMMY_HEX},
                    test_set_sha256=_DUMMY_HEX,
                    y_test=zeros,
                    pred_ols_start=zeros,
                    pred_full=zeros,
                    pred_oracle=zeros,
                    stage_records=(),
                ),
            )

        summary = learn.summarize_d(cells)
        group = summary["by_cell_group"]["B109_nuis5_iid"]  # type: ignore[index]
        self.assertAlmostEqual(float(group["strong"]["recoverable_full"]["mean"]), 0.26, places=12)
        self.assertAlmostEqual(
            float(group["strong"]["stages"]["trained"]["B2_tcn_h0_nbr"]["recoverable_share"]["mean"]),
            0.74,
            places=12,
        )
        self.assertAlmostEqual(float(group["noise"]["ratio_full_vs_ols_start"]["mean"]), 1.04, places=12)
        self.assertIs(group["noise"]["noise_parity_failure"], True)
        self.assertEqual(group["phase_b_stage_ranking"]["bottleneck_stages"], ["B2_tcn_h0_nbr"])

    def test_evaluate_exploratory_remedy_uses_arithmetic_mean_not_median(self) -> None:
        # Strong shares: full=[0.1,0.1,0.1,0.1,0.3] (mean 0.14, med 0.10),
        # rem=[0.08,0.08,0.08,0.08,0.58] (mean 0.18, med 0.08),
        # diffs=[-0.02,-0.02,-0.02,-0.02,+0.28] (mean +0.04 > 0, med -0.02 < 0).
        strong_full_shares = (0.10, 0.10, 0.10, 0.10, 0.30)
        strong_rem_shares = (0.08, 0.08, 0.08, 0.08, 0.58)
        strong_recs = [
            rem.RemedySeedSummaryInput(
                remedy="E1",
                fold="strong",
                seed=seed,
                mse_ols_start=4.0,
                mse_full_baseline=4.0 - f_sh * 3.0,
                mse_oracle=1.0,
                mse_remedy=4.0 - r_sh * 3.0,
            )
            for seed, (f_sh, r_sh) in enumerate(zip(strong_full_shares, strong_rem_shares, strict=True))
        ]

        # Noise ratios: [1,1,1,1,1.15] -> mean 1.03 (>1.02 fail), median 1.0 (<=1.02 pass).
        noise_fail = [
            rem.RemedySeedSummaryInput("E1", "noise", s, 1.0, 1.0, 1.0, mse_r)
            for s, mse_r in enumerate((1.0, 1.0, 1.0, 1.0, 1.15))
        ]
        res_fail = rem.evaluate_exploratory_remedy("E1", [*strong_recs, *noise_fail])
        self.assertAlmostEqual(float(res_fail["mean_strong_recoverable_remedy"]), 0.18, places=12)
        self.assertAlmostEqual(float(res_fail["mean_strong_recoverable_full_baseline"]), 0.14, places=12)
        self.assertAlmostEqual(float(res_fail["mean_strong_recoverable_diff_vs_full"]), 0.04, places=12)
        self.assertAlmostEqual(float(res_fail["mean_noise_ratio_vs_ols_start"]), 1.03, places=12)
        self.assertIs(res_fail["signal_improvement_passed"], True)
        self.assertIs(res_fail["noise_parity_passed"], False)
        self.assertEqual(res_fail["exploratory_verdict"], "rejected_noise_parity_failure")

        # Noise ratios passing (mean 1.01 <= 1.02): median on diffs would flip verdict from improvement to tie/worse.
        noise_pass = [
            rem.RemedySeedSummaryInput("E1", "noise", s, 1.0, 1.0, 1.0, mse_r)
            for s, mse_r in enumerate((1.0, 1.0, 1.0, 1.0, 1.05))
        ]
        res_pass = rem.evaluate_exploratory_remedy("E1", [*strong_recs, *noise_pass])
        self.assertIs(res_pass["signal_improvement_passed"], True)
        self.assertIs(res_pass["noise_parity_passed"], True)
        self.assertIs(res_pass["exploratory_signal_improvement"], True)
        self.assertEqual(res_pass["exploratory_verdict"], "exploratory_improvement")


class VerifierCorruptionTests(unittest.TestCase):
    def test_bc_verifier_rejects_corrupted_stage_share_and_decomp_ratios_and_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs, contract = _make_clean_bc_bundle(Path(tmp))
            self.assertEqual(
                bc.verify_bc_outputs(outputs, contract),
                {"decomposition": 2, "stages": 40, "dynamics": 4},
            )
            clean_stages = outputs.stages_csv.read_bytes()
            clean_decomp = outputs.decomposition_csv.read_bytes()

            # Stage row 0 is strong/defined: corrupt recoverable_share, status, ratio, and delta.
            stage_corruptions: tuple[tuple[str, str | None, str], ...] = (
                ("recoverable_share", None, "recoverable_share"),
                ("recoverable_status", "bogus", "recoverable status"),
                ("ratio_vs_ols_start", None, "ratio_vs_ols_start"),
                ("delta_vs_ols_start", None, "delta_vs_ols_start"),
            )
            for col, repl, needle in stage_corruptions:
                outputs.stages_csv.write_bytes(clean_stages)
                _corrupt_csv_cell(outputs.stages_csv, col, row_idx=0, replacement=repl)
                with self.assertRaisesRegex(RuntimeError, needle):
                    bc.verify_bc_outputs(outputs, contract)
            outputs.stages_csv.write_bytes(clean_stages)

            # Decomposition row 0 is strong/defined: corrupt every ratio and delta column (lines 1577-1586).
            decomp_cols = (
                "ratio_full_vs_head_only",
                "ratio_full_vs_ols_start",
                "ratio_g_only_vs_ols_start",
                "ratio_frozen_head_vs_ols_start",
                "ratio_full_vs_frozen_head",
                "ratio_oracle_head_vs_ols_start",
                "ratio_oracle_vs_ols_start",
                "delta_full_minus_head_only",
                "delta_full_minus_ols_start",
                "delta_full_minus_frozen_head",
            )
            for col in decomp_cols:
                outputs.decomposition_csv.write_bytes(clean_decomp)
                _corrupt_csv_cell(outputs.decomposition_csv, col, row_idx=0)
                with self.assertRaisesRegex(RuntimeError, col):
                    bc.verify_bc_outputs(outputs, contract)

    def test_d_verifier_rejects_strong_defined_gap_ratios_hashes_and_cross_b_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs, contract = _make_clean_d_bundle(Path(tmp))
            self.assertEqual(
                learn.verify_d_outputs(outputs, contract),
                {"learnability": 2, "stages": 40},
            )
            clean_learn = outputs.learnability_csv.read_bytes()
            clean_stages = outputs.stages_csv.read_bytes()

            learn_corruptions: tuple[tuple[str, str | None, str], ...] = (
                ("recoverable_full", None, "recoverable_full"),
                ("recoverable_status", "bogus", "recoverable_status"),
                ("ratio_full_vs_ols_start", None, "ratio_full_vs_ols_start"),
                ("ratio_oracle_vs_ols_start", None, "ratio_oracle_vs_ols_start"),
                ("delta_full_minus_ols_start", None, "delta_full_minus_ols_start"),
                ("fold_combined_sha256", "0" * 64, "fold_combined_sha256 mismatch"),
            )
            for col, repl, needle in learn_corruptions:
                outputs.learnability_csv.write_bytes(clean_learn)
                _corrupt_csv_cell(outputs.learnability_csv, col, row_idx=0, replacement=repl)
                with self.assertRaisesRegex(RuntimeError, needle):
                    learn.verify_d_outputs(outputs, contract)

            # Corrupt test_set_sha256 identically across both B rows so only the contract check (line 1214) can reject.
            outputs.learnability_csv.write_bytes(clean_learn)
            _corrupt_csv_cell(outputs.learnability_csv, "test_set_sha256", row_idx=0, replacement="0" * 64)
            _corrupt_csv_cell(outputs.learnability_csv, "test_set_sha256", row_idx=1, replacement="0" * 64)
            with self.assertRaisesRegex(RuntimeError, "test_set_sha256 mismatch"):
                learn.verify_d_outputs(outputs, contract)
            outputs.learnability_csv.write_bytes(clean_learn)

            stage_corruptions: tuple[tuple[str, str | None, str], ...] = (
                ("recoverable_share", None, "recoverable_share"),
                ("ratio_vs_ols_start", None, "ratio_vs_ols_start"),
                ("delta_vs_ols_start", None, "delta_vs_ols_start"),
            )
            for col, repl, needle in stage_corruptions:
                outputs.stages_csv.write_bytes(clean_stages)
                _corrupt_csv_cell(outputs.stages_csv, col, row_idx=0, replacement=repl)
                with self.assertRaisesRegex(RuntimeError, needle):
                    learn.verify_d_outputs(outputs, contract)
            outputs.stages_csv.write_bytes(clean_stages)

            # Drift test_set_sha256 on B=218 and match contract's per-cell expectation so line 1363 is reached.
            drifted_sha = "f" * 64
            _corrupt_csv_cell(outputs.learnability_csv, "test_set_sha256", row_idx=1, replacement=drifted_sha)
            cid_b218 = contract.expected_cells[1]
            drifted_contract = dataclasses.replace(
                contract,
                expected_test_set_sha256={
                    **dict(contract.expected_test_set_sha256),
                    cid_b218: drifted_sha,
                },
            )
            with self.assertRaisesRegex(RuntimeError, "drifted across B"):
                learn.verify_d_outputs(outputs, drifted_contract)


class RealGuardTests(unittest.TestCase):
    def test_ridge_and_oracle_guards_are_strictly_train_only(self) -> None:
        rng = np.random.default_rng(73)
        x_tr = rng.standard_normal((24, 6))
        y_tr = 1.5 * x_tr[:, 0] + 0.5 * rng.standard_normal(24)
        x_te = rng.standard_normal((12, 6))
        x_te_alt = x_te.copy()
        x_te_alt[1:] += 250.0

        fit_a = bc.fit_ridge_loocv(x_tr, y_tr, x_te)
        fit_b = bc.fit_ridge_loocv(x_tr, y_tr, x_te_alt)
        self.assertEqual(fit_a.selected_alpha, fit_b.selected_alpha)
        np.testing.assert_array_equal(fit_a.x_mean, fit_b.x_mean)
        np.testing.assert_array_equal(fit_a.x_std, fit_b.x_std)
        np.testing.assert_array_equal(fit_a.slopes, fit_b.slopes)
        self.assertEqual(fit_a.intercept, fit_b.intercept)
        self.assertEqual(fit_a.pred_test[0], fit_b.pred_test[0])

        fold = syn.make_fold(0, "strong", n_train=28, n_test=20, n_nodes=4)
        fold_y_corrupt = dataclasses.replace(fold, y_test=fold.y_test + 1000.0)
        np.testing.assert_array_equal(syn._oracle_predict(fold), syn._oracle_predict(fold_y_corrupt))
        np.testing.assert_array_equal(
            bc.fit_residual_oracle_control(fold),
            bc.fit_residual_oracle_control(fold_y_corrupt),
        )

        f_alt = fold.f_test.copy()
        nbr_alt = fold.nbr_test.copy()
        f_alt[1:] += 80.0
        nbr_alt[1:] -= 40.0
        fold_x_corrupt = dataclasses.replace(fold, f_test=f_alt, nbr_test=nbr_alt)
        self.assertEqual(
            float(syn._oracle_predict(fold)[0]),
            float(syn._oracle_predict(fold_x_corrupt)[0]),
        )
        self.assertEqual(
            float(bc.fit_residual_oracle_control(fold)[0]),
            float(bc.fit_residual_oracle_control(fold_x_corrupt)[0]),
        )

    def test_d_terminal_manifest_guard_preserves_complete_and_marks_running_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for terminal_status in ("complete", "complete_noncanonical"):
                path = root / f"{terminal_status}.json"
                bc._write_manifest(path, {"status": terminal_status, "checkpoint_generation": 120})
                before = path.read_bytes()
                learn._record_interrupted_manifest(
                    path,
                    {"status": "running", "checkpoint_generation": 1},
                    0.0,
                    KeyboardInterrupt("post-write signal"),
                )
                self.assertEqual(path.read_bytes(), before)

            running_path = root / "running.json"
            bc._write_manifest(running_path, {"status": "running", "checkpoint_generation": 5})
            learn._record_interrupted_manifest(
                running_path,
                {"status": "running", "checkpoint_generation": 1},
                0.0,
                RuntimeError("mid-run failure"),
            )
            after = json.loads(running_path.read_text())
            self.assertEqual(after["status"], "interrupted")
            self.assertEqual(after["checkpoint_generation"], 5)
            self.assertIsNotNone(after["interrupted_utc"])
            self.assertIn("RuntimeError: mid-run failure", after["error"])


if __name__ == "__main__":
    unittest.main()
