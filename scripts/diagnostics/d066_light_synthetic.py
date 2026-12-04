"""Paired synthetic sweep for the seven light ST-GNN variants.

No file under ``data/`` or ``verification/`` is read: everything is drawn from a seeded
generator. Outputs land in ``verification/d066-leakdown/``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "verification" / "d066-leakdown"
for _p in (PROJECT / "src", PROJECT / "scripts" / "diagnostics"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import d066_synthetic  # noqa: E402
from abacus_core.model import training  # noqa: E402
from abacus_core.model.loss import fit_target_scale, supervised_loss  # noqa: E402
from d066_synthetic import (  # noqa: E402
    B,
    CPI,
    COEF,
    FEATURES,
    FitConfig,
    HORIZON,
    N,
    NBR,
    N_TEST,
    T,
    build_head,
    fold_fingerprint,
    make_fold as base_make_fold,
    oracle_mse,
)
from d066_light_stgnn import VARIANTS, build_light_stgnn, param_count  # noqa: E402

IMPORTED_FROM_D066 = [
    "make_fold",
    "build_head",
    "fold_fingerprint",
    "FitConfig",
    "COEF",
    "B",
    "T",
    "N",
    "N_TEST",
    "FEATURES",
    "CPI",
    "NBR",
    "HORIZON",
    "oracle_mse",
]

SEEDS = (0, 1, 2, 3, 4)
BODY_WDS = (0.1, 1.0, 3.0, 10.0)
KINDS = ("noise", "signal", "strong")
ABS_BAR = 1.02


def make_fold(seed: int, kind: str, *, lag: int = 0) -> d066_synthetic.Fold:
    """Keep the recorded generator unchanged; shift only the later lag screen's target."""
    if type(lag) is not int or not 0 <= lag < T:
        raise ValueError(f"lag must be an int in 0..{T - 1}, got {lag!r}")
    base = base_make_fold(seed, kind)
    if lag == 0:
        return base
    rng = np.random.default_rng(seed)
    n = B + N_TEST
    rng.standard_normal((n, T, N, FEATURES))
    s = d066_synthetic._ar1(rng, n, T, 0.8)
    nbr = d066_synthetic._ar1(rng, n, T, d066_synthetic.NBR_RHO[kind])
    month = rng.integers(0, 12, n)
    ang = 2 * np.pi * month / 12
    sin1, cos1 = np.sin(ang), np.cos(ang)
    y = (
        0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1
        + COEF[kind] * nbr[:, -1 - lag]
        + np.sqrt(d066_synthetic.NOISE_VAR) * rng.standard_normal(n)
    )
    return replace(
        base,
        y_train=y[:B], y_test=y[B:],
        nbr_train=nbr[:B, -1 - lag], nbr_test=nbr[B:, -1 - lag],
    )
RESULT_FIELDS = (
    "variant",
    "wd",
    "kind",
    "seed",
    "mse_ols_start",
    "mse_model",
    "mse_oracle",
    "ratio_vs_ols",
    "recoverable_share",
    "g_test_abs",
    "param_count",
    "params_per_row",
    "fold_combined_sha256",
    "trained_state_sha256",
)

RECORDED_V1 = {
    "strong": (0.0978, 0.0614, 0.1649),
    "signal": (-0.0125, -0.0757, 0.0101),
    "noise": (1.0334, 1.0131, 1.0637),
}
RECORDED_E1_STRONG = (0.1132, 0.0475, 0.1979)
RECORDED_E1_NOISE = (1.0556, 1.0149, 1.1162)
RECORDED_E3_STRONG = (0.2218, 0.1028, 0.3768)
RECORDED_E3_NOISE = (1.2357, 1.1679, 1.3089)


def _mse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(((np.asarray(pred) - np.asarray(y)) ** 2).mean())


def _state_sha256(*modules: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for module in modules:
        for name, tensor in sorted(module.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _edges() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([[NBR], [CPI]]), torch.zeros(1, dtype=torch.int64)


def _fmt(mean: float, low: float, high: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _stats(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.min()), float(array.max())


def _mark(passed: bool) -> str:
    return "✅" if passed else "❌"


def _fingerprint_status() -> str:
    manifest_path = OUT / "paired-manifest.json"
    if not manifest_path.is_file():
        return "skipped: paired-manifest.json is absent; fingerprint parity not checked"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "fold_combined_sha256" in payload:
        got = fold_fingerprint(make_fold(0, "noise"))["combined"]
        if got != payload["fold_combined_sha256"]:
            return "FAILED: fold_combined_sha256 mismatch"
        return "verified fold_combined_sha256 against paired-manifest.json"
    fingerprints = payload.get("fold_fingerprints")
    extra = ""
    if isinstance(fingerprints, dict) and "noise_seed0" in fingerprints:
        recorded = fingerprints["noise_seed0"]["combined"]
        got = fold_fingerprint(make_fold(0, "noise"))["combined"]
        extra = (
            f" Nested fold_fingerprints.noise_seed0.combined is recorded {recorded}; "
            f"current make_fold produces {got}"
            + (
                " — not byte-identical to the recorded PR #246 run."
                if got != recorded
                else " — matches."
            )
        )
    return (
        "skipped: paired-manifest.json has no fold_combined_sha256; fingerprint parity not checked."
        + extra
    )


def fit_one(
    variant: str,
    wd: float,
    kind: str,
    seed: int,
    *,
    lag: int = 0,
    epochs: int | None = None,
    lr: float = 3e-3,
) -> dict[str, object]:
    torch.manual_seed(seed)
    fold = make_fold(seed, kind, lag=lag)
    n_epochs = training.EPOCHS if epochs is None else epochs
    head = build_head(fold)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    scale = fit_target_scale(y[:, 0], list(range(len(y))))
    model = build_light_stgnn(scale, variant=variant)
    n_params = param_count(model)
    edge_index, edge_type = _edges()
    mask = torch.ones_like(y, dtype=torch.bool)
    mu = float(scale.mean[0])
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    ols_pred = (mu + head(fte).detach().numpy()).copy()
    mse_ols = _mse(ols_pred, fold.y_test)
    mse_or = oracle_mse(fold)

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr))
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=lr, weight_decay=wd)
    losses: list[float] = []
    diverged = False
    for _ in range(n_epochs):
        try:
            losses.extend(training.fit_fixed_epochs([model, head], step, opt, 1))
        except FloatingPointError:
            diverged = True
            break
    model.eval()
    head.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, head(fte))
    pred = out.pred[:, 0].numpy().copy()
    mse_model = _mse(pred, fold.y_test)
    share: float | None
    if kind == "noise" or mse_ols == mse_or:
        share = None
    else:
        share = (mse_ols - mse_model) / (mse_ols - mse_or)
    return {
        "variant": variant,
        "wd": wd,
        "kind": kind,
        "seed": seed,
        "mse_ols_start": mse_ols,
        "mse_model": mse_model,
        "mse_oracle": mse_or,
        "ratio_vs_ols": mse_model / mse_ols,
        "recoverable_share": share,
        "g_test_abs": float(out.g.abs().mean()),
        "g_cpi_abs": float(out.g[:, CPI].abs().mean()),
        "lag": lag,
        "lr": lr,
        "epochs": n_epochs,
        "epochs_completed": len(losses),
        "diverged": diverged,
        "loss_curve": losses,
        "param_count": n_params,
        "params_per_row": n_params / B,
        "fold_combined_sha256": fold_fingerprint(fold)["combined"],
        "trained_state_sha256": _state_sha256(model, head),
    }


def _csv_cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def _aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], float]:
    grouped: dict[tuple[str, float], dict[str, list[float]]] = defaultdict(
        lambda: {"signal": [], "strong": [], "noise": [], "params": []}
    )
    for row in rows:
        key = (str(row["variant"]), float(row["wd"]))
        kind = str(row["kind"])
        grouped[key]["params"].append(float(row["param_count"]))
        if kind == "noise":
            grouped[key]["noise"].append(float(row["ratio_vs_ols"]))
        else:
            grouped[key][kind].append(float(row["recoverable_share"]))
    v1_bar = _stats(grouped[("V1", 0.1)]["noise"])[0]
    v1_same = {wd: _stats(grouped[("V1", wd)]["noise"])[0] for wd in BODY_WDS}
    cells = []
    for (variant, wd), parts in grouped.items():
        mid_mean, mid_lo, mid_hi = _stats(parts["signal"])
        strong_mean, strong_lo, strong_hi = _stats(parts["strong"])
        noise_mean, noise_lo, noise_hi = _stats(parts["noise"])
        n_params = int(parts["params"][0])
        cells.append(
            {
                "variant": variant,
                "wd": wd,
                "role": "incumbent" if variant == "V1" else "challenger",
                "mid_mean": mid_mean,
                "mid_lo": mid_lo,
                "mid_hi": mid_hi,
                "strong_mean": strong_mean,
                "strong_lo": strong_lo,
                "strong_hi": strong_hi,
                "noise_mean": noise_mean,
                "noise_lo": noise_lo,
                "noise_hi": noise_hi,
                "filter_pass": noise_mean <= v1_bar,
                "same_wd_pass": noise_mean <= v1_same[wd],
                "abs_pass": noise_mean <= ABS_BAR,
                "param_count": n_params,
                "params_per_row": n_params / B,
            }
        )
    cells.sort(key=lambda cell: (-cell["mid_mean"], -cell["strong_mean"], cell["noise_mean"]))
    return cells, v1_bar


def _write_mse_csv(path: Path, rows: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, float, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["variant"]), float(row["wd"]), str(row["kind"]))].append(row)
    fields = (
        "variant",
        "wd",
        "kind",
        "mse_model_mean",
        "mse_model_min",
        "mse_model_max",
        "mse_ols_start_mean",
        "mse_oracle_mean",
        "ratio_vs_ols_mean",
        "recoverable_share_mean",
        "param_count",
        "params_per_row",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (variant, wd, kind), group in sorted(grouped.items()):
            model_mse = [float(r["mse_model"]) for r in group]
            ols = [float(r["mse_ols_start"]) for r in group]
            oracle = [float(r["mse_oracle"]) for r in group]
            ratio = [float(r["ratio_vs_ols"]) for r in group]
            shares = [r["recoverable_share"] for r in group if r["recoverable_share"] is not None]
            writer.writerow(
                {
                    "variant": variant,
                    "wd": wd,
                    "kind": kind,
                    "mse_model_mean": _csv_cell(float(np.mean(model_mse))),
                    "mse_model_min": _csv_cell(float(np.min(model_mse))),
                    "mse_model_max": _csv_cell(float(np.max(model_mse))),
                    "mse_ols_start_mean": _csv_cell(float(np.mean(ols))),
                    "mse_oracle_mean": _csv_cell(float(np.mean(oracle))),
                    "ratio_vs_ols_mean": _csv_cell(float(np.mean(ratio))),
                    "recoverable_share_mean": _csv_cell(float(np.mean(shares)) if shares else None),
                    "param_count": group[0]["param_count"],
                    "params_per_row": _csv_cell(float(group[0]["params_per_row"])),
                }
            )


def paired_metric_deltas(
    rows: list[dict[str, object]],
    left: tuple[str, float],
    right: tuple[str, float],
    kind: str,
) -> list[float]:
    """Per-seed left-minus-right on one kind. Noise uses the OLS ratio; other kinds use recoverable share."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")

    def _value(row: dict[str, object]) -> float:
        if kind == "noise":
            return float(row["ratio_vs_ols"])
        if row["recoverable_share"] is None or row["recoverable_share"] == "":
            raise ValueError(f"recoverable share missing for {kind}")
        return float(row["recoverable_share"])

    def _by_seed(variant: str, wd: float) -> dict[int, float]:
        found = {
            int(row["seed"]): _value(row)
            for row in rows
            if row["variant"] == variant and float(row["wd"]) == wd and row["kind"] == kind
        }
        if set(found) != set(SEEDS):
            raise ValueError(f"{variant}@{wd:g} {kind} does not cover seeds {list(SEEDS)}")
        return found

    left_seeds = _by_seed(*left)
    right_seeds = _by_seed(*right)
    return [left_seeds[seed] - right_seeds[seed] for seed in SEEDS]


def _fmt_paired(label: str, diffs: list[float]) -> str:
    mean = sum(diffs) / len(diffs)
    positive = sum(diff > 0 for diff in diffs)
    negative = sum(diff < 0 for diff in diffs)
    return (
        f"{label}: mean {mean:+.4f}, {positive}/{len(diffs)} positive, "
        f"{negative}/{len(diffs)} negative, min {min(diffs):+.4f}, max {max(diffs):+.4f}"
    )


def _write_summary(
    path: Path,
    cells: list[dict[str, object]],
    rows: list[dict[str, object]],
    v1_bar: float,
    fingerprint: str,
    wall_s: float,
) -> None:
    v1_prod = next(c for c in cells if c["variant"] == "V1" and c["wd"] == 0.1)
    passed = [c for c in cells if c["filter_pass"]]
    leader = cells[0]
    runner_up = cells[1]
    lines = [
        "# Light ST-GNN local synthetic summary",
        "",
        f"**Noise filter bar:** V1@wd=0.1 noise ratio = {v1_bar:.4f} "
        f"(in-harness, this run). A cell passes when its 5-seed mean noise ratio is at or below this number.",
        "",
        f"Wall time: {wall_s:.1f}s. Fits: {len(VARIANTS) * len(BODY_WDS) * len(KINDS) * len(SEEDS)}. "
        f"Filter cleared by {len(passed)} of {len(cells)} cells.",
        "",
        "### 4.3 Top-5 shortlist",
        "",
        "| rank | role | variant | wd | mid rec | strong rec | noise ratio | filter vs V1@0.1 | param_count | params_per_row |",
        "|---:|---|---|---:|---|---|---|---|---:|---:|",
    ]
    for rank, cell in enumerate(cells[:5], start=1):
        lines.append(
            f"| {rank} | {cell['role']} | `{cell['variant']}` | {cell['wd']:g} | "
            f"{_fmt(cell['mid_mean'], cell['mid_lo'], cell['mid_hi'])} | "
            f"{_fmt(cell['strong_mean'], cell['strong_lo'], cell['strong_hi'])} | "
            f"{_fmt(cell['noise_mean'], cell['noise_lo'], cell['noise_hi'])} | "
            f"{_mark(cell['filter_pass'])} | {cell['param_count']} | {cell['params_per_row']:.2f} |"
        )
    lines += [
        "",
        "### 4.1 Ranked table (all 28 cells)",
        "",
        "Sorted mid rec descending → strong rec descending → noise ratio ascending.",
        "",
        "| role | Variant | wd | strong rec | mid rec | noise ratio | filter vs V1@0.1 | same-wd (diag) | vs 1.02 (diag) |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for cell in cells:
        lines.append(
            f"| {cell['role']} | `{cell['variant']}` | {cell['wd']:g} | "
            f"{_fmt(cell['strong_mean'], cell['strong_lo'], cell['strong_hi'])} | "
            f"{_fmt(cell['mid_mean'], cell['mid_lo'], cell['mid_hi'])} | "
            f"{_fmt(cell['noise_mean'], cell['noise_lo'], cell['noise_hi'])} | "
            f"{_mark(cell['filter_pass'])} | {_mark(cell['same_wd_pass'])} | {_mark(cell['abs_pass'])} |"
        )
    lines += [
        "",
        "### 4.2 Reference rows",
        "",
        "| Reference | strong recoverable | mid recoverable | noise ratio |",
        "|---|---|---|---|",
        f"| **V1** (PR #246 recorded) | {_fmt(*RECORDED_V1['strong'])} | {_fmt(*RECORDED_V1['signal'])} | **{_fmt(*RECORDED_V1['noise'])}** |",
        f"| **E1** (PR #246 recorded) | {_fmt(*RECORDED_E1_STRONG)} | — | {_fmt(*RECORDED_E1_NOISE)} |",
        f"| **E3** (PR #246 recorded) | {_fmt(*RECORDED_E3_STRONG)} | — | **{_fmt(*RECORDED_E3_NOISE)}** |",
        "| **Head-only** (PR #246 recorded) | 0.0000 | −0.0000 | 1.0000 |",
        "| **OLS** | 0 [ref] | 0 [ref] | 1.00 [ref] |",
        "| **Oracle** | 1 [ref] | 1 [ref] | — |",
        "",
        f"In-harness V1@wd=0.1 (this run): strong {_fmt(v1_prod['strong_mean'], v1_prod['strong_lo'], v1_prod['strong_hi'])}, "
        f"mid {_fmt(v1_prod['mid_mean'], v1_prod['mid_lo'], v1_prod['mid_hi'])}, "
        f"noise {_fmt(v1_prod['noise_mean'], v1_prod['noise_lo'], v1_prod['noise_hi'])}. "
        f"Harness offset vs PR #246 recorded: "
        f"strong {v1_prod['strong_mean'] - RECORDED_V1['strong'][0]:+.4f}, "
        f"mid {v1_prod['mid_mean'] - RECORDED_V1['signal'][0]:+.4f}, "
        f"noise {v1_prod['noise_mean'] - RECORDED_V1['noise'][0]:+.4f}.",
        "",
        "### 4.4 Commentary",
        "",
    ]
    if leader["role"] == "incumbent":
        lines.append(
            f"1. **V1 itself ranks first** at wd={leader['wd']:g}. Nothing beat the incumbent on the "
            f"ranking keys. Mid rec {_fmt(leader['mid_mean'], leader['mid_lo'], leader['mid_hi'])}, "
            f"strong {_fmt(leader['strong_mean'], leader['strong_lo'], leader['strong_hi'])}."
        )
    else:
        lines.append(
            f"1. Leading cell is challenger `{leader['variant']}` at wd={leader['wd']:g}. "
            f"Vs in-harness V1@0.1: mid {leader['mid_mean'] - v1_prod['mid_mean']:+.4f} "
            f"({_fmt(leader['mid_mean'], leader['mid_lo'], leader['mid_hi'])} vs "
            f"{_fmt(v1_prod['mid_mean'], v1_prod['mid_lo'], v1_prod['mid_hi'])}), "
            f"strong {leader['strong_mean'] - v1_prod['strong_mean']:+.4f} "
            f"({_fmt(leader['strong_mean'], leader['strong_lo'], leader['strong_hi'])} vs "
            f"{_fmt(v1_prod['strong_mean'], v1_prod['strong_lo'], v1_prod['strong_hi'])}). "
            f"Filter {_mark(leader['filter_pass'])}."
        )
    top_pair = []
    for kind, unit in (("signal", "mid rec"), ("strong", "strong rec"), ("noise", "noise ratio")):
        diffs = paired_metric_deltas(
            rows,
            (str(leader["variant"]), float(leader["wd"])),
            (str(runner_up["variant"]), float(runner_up["wd"])),
            kind,
        )
        top_pair.append(_fmt_paired(f"{unit}", diffs))
    lines.append(
        f"2. Top two cells, per seed (`{leader['variant']}`@{leader['wd']:g} minus "
        f"`{runner_up['variant']}`@{runner_up['wd']:g}): " + "; ".join(top_pair) + ". "
        "Separability is this within-seed difference, not whether the five-seed ranges overlap."
    )
    v1_params = next(c["params_per_row"] for c in cells if c["variant"] == "V1")
    v1h8_params = next(c["params_per_row"] for c in cells if c["variant"] == "V1_H8")
    lines.append(
        f"3. Capacity: leader `{leader['variant']}` has {leader['param_count']} params "
        f"({leader['params_per_row']:.2f} per row) vs V1 {v1_params:.2f} per row "
        f"(~41 from Part 1) and V1_H8 {v1h8_params:.2f} per row (~13)."
    )
    lines.append(
        "4. Package caveat: the headline V1-vs-light comparison moves encoder depth, hidden width, "
        "decoder nonlinearity **and dropout** (0.1 on V1/V1_H8, 0.0 on light). It is a package "
        "comparison. Only L1_mlp vs L1_lin3_rgat1 (decoder), L1_lin3_rgat1 vs L1_nograph (graph), "
        "and L1_lin3_rgat1 vs L2_lin3_rgat2 (R-GAT depth) are single-variable."
    )
    lines.append(
        "5. Attribution at wd=0.1, per seed (mean, sign count, min, max). "
        "Range overlap is not the separability test."
    )
    for label, left, right in (
        ("L1_mlp minus L1_lin3_rgat1 (decoder)", "L1_mlp", "L1_lin3_rgat1"),
        ("L1_lin3_rgat1 minus L1_nograph (graph)", "L1_lin3_rgat1", "L1_nograph"),
        ("L2_lin3_rgat2 minus L1_lin3_rgat1 (R-GAT depth)", "L2_lin3_rgat2", "L1_lin3_rgat1"),
    ):
        parts = [
            _fmt_paired(unit, paired_metric_deltas(rows, (left, 0.1), (right, 0.1), kind))
            for kind, unit in (("signal", "mid"), ("strong", "strong"), ("noise", "noise"))
        ]
        lines.append(f"   - {label}: " + "; ".join(parts) + ".")
    if leader["variant"] != "V1":
        lines.append(
            f"6. Same-wd reading for the leading challenger: noise vs V1 at wd={leader['wd']:g} is "
            f"{_mark(leader['same_wd_pass'])} "
            f"(leader {_fmt(leader['noise_mean'], leader['noise_lo'], leader['noise_hi'])})."
        )
    else:
        lines.append("6. Same-wd reading: the leader is V1, so the diagnostic is tautological for that cell.")
    if not passed:
        lines.append("7. **No cell cleared the relative noise filter.** Top 5 misses against the bar:")
        for cell in cells[:5]:
            miss = cell["noise_mean"] - v1_bar
            pct = 100.0 * miss / v1_bar
            lines.append(
                f"   - `{cell['variant']}` wd={cell['wd']:g}: noise "
                f"{_fmt(cell['noise_mean'], cell['noise_lo'], cell['noise_hi'])}, "
                f"miss {miss:+.4f} ({pct:+.2f}%)."
            )
    else:
        lines.append(
            f"7. Filter: {len(passed)} cell(s) at or below V1@wd=0.1. "
            "Diagnostic `vs 1.02` is not the filter; V1's recorded 1.0334 fails it too."
        )
    lines += ["", f"**Fold-fingerprint status:** {fingerprint}", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    results_path = OUT / "light-results.csv"
    mse_path = OUT / "light-mse.csv"
    summary_path = OUT / "light-summary.md"
    manifest_path = OUT / "light-manifest.json"
    existing = [path for path in (results_path, mse_path, summary_path, manifest_path) if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite published light-screen outputs: "
            + ", ".join(path.name for path in existing)
        )
    fingerprint = _fingerprint_status()
    start = time.monotonic()
    rows: list[dict[str, object]] = []
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        total = len(VARIANTS) * len(BODY_WDS) * len(KINDS) * len(SEEDS)
        done = 0
        for variant in VARIANTS:
            for wd in BODY_WDS:
                for kind in KINDS:
                    for seed in SEEDS:
                        row = fit_one(variant, wd, kind, seed)
                        rows.append(row)
                        writer.writerow({k: _csv_cell(row[k]) for k in RESULT_FIELDS})
                        handle.flush()
                        done += 1
                        elapsed = time.monotonic() - start
                        print(
                            f"[{done}/{total}] {variant} wd={wd:g} {kind} seed={seed} "
                            f"mse={row['mse_model']:.4f} ratio={row['ratio_vs_ols']:.4f} "
                            f"elapsed={elapsed:.1f}s",
                            flush=True,
                        )
    wall_s = time.monotonic() - start
    cells, v1_bar = _aggregate(rows)
    _write_mse_csv(mse_path, rows)
    _write_summary(summary_path, cells, rows, v1_bar, fingerprint, wall_s)
    manifest = {
        "imported_from_d066_synthetic": IMPORTED_FROM_D066,
        "script_sha256": _file_sha256(Path(__file__)),
        "light_stgnn_sha256": _file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_light_stgnn.py"),
        "light-results.csv": _file_sha256(results_path),
        "light-mse.csv": _file_sha256(mse_path),
        "light-summary.md": _file_sha256(summary_path),
        "seeds": list(SEEDS),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "grid": {
            "variants": list(VARIANTS),
            "body_wd": list(BODY_WDS),
            "kinds": list(KINDS),
            "epochs": training.EPOCHS,
            "lr": 3e-3,
            "head_wd": 0.01,
        },
        "wall_seconds": round(wall_s, 1),
        "v1_wd01_noise_ratio_bar": v1_bar,
        "fold_fingerprint_status": fingerprint,
        "FitConfig_default_dropout": FitConfig().dropout,
        "n_fits": len(rows),
        "B": B,
        "T": T,
        "N": N,
        "N_TEST": N_TEST,
        "FEATURES": FEATURES,
        "HORIZON": HORIZON,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"done wall={wall_s:.1f}s bar={v1_bar:.4f} fingerprint={fingerprint}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
