"""Synthetic D-066 fold: generator, production-model fit and the Phase A reproduction grid.

The original generator was never committed (plan A1), so this rebuilds it from D-066's text. Every
choice D-066 does not state is listed in ``ASSUMPTIONS`` and is fixed before any fit. The model,
encoder, R-GAT, decoder, loss, optimizer groups and fixed-epoch loop are the production ones.

No file under ``data/`` or ``verification/`` is read: everything is drawn from a seeded generator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from abacus_core.model import training  # noqa: E402
from abacus_core.model.ar_skip import ArDesign, ArDesignRow, ArHead, ar_feature_names, fit_ar_head  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402
from abacus_core.model.loss import fit_target_scale, supervised_loss  # noqa: E402
from abacus_core.model.rgat import RGATStack  # noqa: E402
from abacus_core.model.tcn import CausalTCN  # noqa: E402

B, T, N, H, N_TEST, FEATURES = 109, 31, 30, 16, 500, 6
CPI, NBR = 0, 1
HORIZON = 6
NOISE_VAR = 0.8**2
COEF = {"noise": 0.0, "signal": 1.0, "strong": 2.0}
NBR_RHO = {"noise": 0.0, "signal": 0.0, "strong": 0.9}

ASSUMPTIONS = (
    "Horizon 6: T = 31 equals the production receptive field at h = 6 and 12 (dilations 1, 2, 4, 8).",
    "x ~ N(0, 1) in all six channels of every node (31*30*6 = 5,580 values, D-066), except that the CPI node carries "
    "its own history in channel 0 and a Fourier-2 calendar in channels 2-5 and the neighbour its series in channel 0. "
    "The PR #189 review describes pure-noise node inputs; here the CPI node holds target-related inputs.",
    "CPI history is AR(1) with rho 0.8 and unit variance; y = 0.7*s_T + 0.5*sin_1 + 0.3*cos_1 + coef*nbr_T + N(0, 0.8^2).",
    "Noise fold: no signal. Signal fold: iid unit neighbour, coefficient 1. Strong fold: AR(1) rho 0.9 unit-variance neighbour, coefficient 2.",
    "Samples are independent windows (D-066: 'independent values per sample'), 109 train rows and 500 test rows per seed.",
    "One edge, neighbour to CPI, relation 0, in every fold including noise; attention on it is therefore 1 by "
    "construction, and the other 28 nodes have no path to CPI.",
    "The head is the production ArHead (horizon 6, 10 columns) fitted by production fit_ar_head on the centred label. "
    "Its columns are built here and differ from build_ar_features: d0-d2 are the last three CPI levels, c6 and c12 are "
    "the raw levels 6 and 12 steps back (not cumulative annualised changes) and sd12 is the population SD (ddof 0), "
    "not the sample SD; there is no decomposition head. The historical head is unknown (the AR head existed on "
    "other branches on 2026-10-19, absent from 44f0bdf3).",
    "Nested OLS (ratio denominator) = target mean + the OLS-initialised head, before training.",
    "Seed s drives both the data and the model initialisation; ratios are means over seeds 0-4, ranges reported.",
)


@dataclass(frozen=True)
class Fold:
    x_train: torch.Tensor
    x_test: torch.Tensor
    f_train: np.ndarray       # [B, 10] head columns
    f_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    nbr_train: np.ndarray     # neighbour value at the origin step, the oracle regressor
    nbr_test: np.ndarray
    kind: str


def _ar1(rng: np.random.Generator, n: int, steps: int, rho: float) -> np.ndarray:
    out = np.empty((n, steps))
    out[:, 0] = rng.standard_normal(n)
    for t in range(1, steps):
        out[:, t] = rho * out[:, t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return out


def make_fold(
    seed: int,
    kind: str,
    *,
    n_train: int = B,
    n_test: int = N_TEST,
    n_nodes: int = N,
    lag: int = 0,
) -> Fold:
    """Pure and seeded: the same arguments give the same bytes.

    ``lag=0`` is the original generator. A positive ``lag`` changes only the outcome
    term and the oracle neighbour column, to ``nbr[t-lag]``. The node series in ``x``
    stays the raw path, so a delay-0 reader does not receive the lagged value.
    """
    if kind not in COEF:
        raise ValueError(f"unknown fold kind {kind!r}")
    if type(lag) is not int or not 0 <= lag < T:
        raise ValueError(f"lag must be an int in 0..{T - 1}, got {lag!r}")
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    x = rng.standard_normal((n, T, n_nodes, FEATURES))
    s = _ar1(rng, n, T, 0.8)
    nbr = _ar1(rng, n, T, NBR_RHO[kind])
    month = rng.integers(0, 12, n)
    ang = 2 * np.pi * month / 12
    sin1, cos1, sin2, cos2 = np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)
    x[:, :, CPI, 0] = s
    x[:, :, NBR, 0] = nbr
    for ch, v in zip(range(2, 6), (sin1, cos1, sin2, cos2), strict=True):
        x[:, :, CPI, ch] = v[:, None]
    x[:, :, :, 1] = np.where(np.arange(n_nodes) < 2, 1.0, x[:, :, :, 1])   # present flags of the two real nodes
    if lag == 0:
        y = 0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1 + COEF[kind] * nbr[:, -1] + np.sqrt(NOISE_VAR) * rng.standard_normal(n)
        nbr_at_lag = nbr[:, -1]
    else:
        y = 0.7 * s[:, -1] + 0.5 * sin1 + 0.3 * cos1 + COEF[kind] * nbr[:, -1 - lag] + np.sqrt(NOISE_VAR) * rng.standard_normal(n)
        nbr_at_lag = nbr[:, -1 - lag]
    feats = np.column_stack([s[:, -1], s[:, -2], s[:, -3], s[:, -7], s[:, -13], s[:, -12:].std(1),
                             sin1, cos1, sin2, cos2])
    tr, te = slice(0, n_train), slice(n_train, n)
    xt = torch.tensor(x, dtype=torch.float32)
    return Fold(xt[tr], xt[te], feats[tr], feats[te], y[tr], y[te], nbr_at_lag[tr], nbr_at_lag[te], kind)


def _mse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((pred - y) ** 2))


def _oracle_predict(fold: Fold) -> np.ndarray:
    a = np.column_stack([np.ones(len(fold.y_train)), fold.f_train, fold.nbr_train])
    coef = np.linalg.lstsq(a, fold.y_train, rcond=None)[0]
    b = np.column_stack([np.ones(len(fold.y_test)), fold.f_test, fold.nbr_test])
    return b @ coef


def oracle_mse(fold: Fold) -> float:
    """OLS on head columns plus the true neighbour regressor, scored on the test rows."""
    return _mse(_oracle_predict(fold), fold.y_test)


def fold_fingerprint(fold: Fold) -> dict[str, str]:
    """SHA-256 hex digests of every ordered train/test array and their combined byte stream."""
    arrays = (
        ("x_train", fold.x_train.detach().cpu().numpy()),
        ("x_test", fold.x_test.detach().cpu().numpy()),
        ("f_train", fold.f_train),
        ("f_test", fold.f_test),
        ("y_train", fold.y_train),
        ("y_test", fold.y_test),
        ("nbr_train", fold.nbr_train),
        ("nbr_test", fold.nbr_test),
    )
    combined = hashlib.sha256()
    digests: dict[str, str] = {}
    for name, arr in arrays:
        raw = np.ascontiguousarray(arr).tobytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        combined.update(raw)
    digests["combined"] = combined.hexdigest()
    return digests


def build_head(fold: Fold) -> ArHead:
    names = ar_feature_names(HORIZON)
    mu = float(fold.y_train.mean())
    rows = tuple(ArDesignRow(i, pd.Timestamp("2000-01-31"), pd.Period("2000-01"), f, float(y - mu))
                 for i, (f, y) in enumerate(zip(fold.f_train, fold.y_train, strict=True)))
    head, _ = fit_ar_head(ArDesign(HORIZON, names, rows, (), 0))
    return head


@dataclass(frozen=True)
class FitResult:
    mse_model: float
    mse_nested: float
    mse_oracle: float
    ratio: float
    g_test_abs: float
    losses: list[float]
    head_weight: tuple[float, ...]


@dataclass(frozen=True)
class FitConfig:
    epochs: int = training.EPOCHS
    lr: float = training.LEARNING_RATE
    weight_decay: float = training.WEIGHT_DECAY
    dropout: float = training.DROPOUT
    hidden: int = H


DEFAULT_FIT_CONFIG = FitConfig()


@dataclass(frozen=True)
class _ArmOutput:
    result: FitResult
    pred_ols_start: np.ndarray
    pred_arm: np.ndarray
    pred_oracle: np.ndarray
    head_weight_start: tuple[float, ...]
    init_state_sha256: str
    trained_state_sha256: str
    fold_combined_sha256: str
    g_cpi_test_abs: float
    g_test_max_abs: float


def _state_sha256(*modules: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for module in modules:
        for name, param in module.named_parameters():
            h.update(name.encode())
            h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _fit_arm(fold: Fold, seed: int, cfg: FitConfig = DEFAULT_FIT_CONFIG, *, decoder_zero: bool = False) -> _ArmOutput:
    torch.manual_seed(seed)
    head = build_head(fold)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    scale = fit_target_scale(y[:, 0], list(range(len(y))))
    model = STGNN(CausalTCN(FEATURES, HORIZON, cfg.hidden), RGATStack(cfg.hidden, dropout=cfg.dropout),
                  MLPDecoder(cfg.hidden, dropout=cfg.dropout), [CPI], scale)
    init_state = _state_sha256(model, head)
    head_weight_start = tuple(head.linear.weight.detach().flatten().tolist())
    edge_index, edge_type = torch.tensor([[NBR], [CPI]]), torch.zeros(1, dtype=torch.int64)
    mask = torch.ones_like(y, dtype=torch.bool)
    mu = float(scale.mean[0])
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr), decoder_zero=decoder_zero)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=cfg.lr, weight_decay=cfg.weight_decay)
    nested_pred = (mu + head(fte).detach().numpy()).copy()
    if nested_pred.shape != fold.y_test.shape:       # a [B, 1] head output would broadcast to B x B
        raise ValueError(f"head output {nested_pred.shape} does not align with y_test {fold.y_test.shape}")
    nested = _mse(nested_pred, fold.y_test)
    losses = training.fit_fixed_epochs([model, head], step, opt, cfg.epochs)
    model.eval()
    head.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, head(fte), decoder_zero=decoder_zero)
    pred_arm = out.pred[:, 0].numpy().copy()
    if pred_arm.shape != fold.y_test.shape:
        raise ValueError(f"model output {pred_arm.shape} does not align with y_test {fold.y_test.shape}")
    m = _mse(pred_arm, fold.y_test)
    pred_oracle = _oracle_predict(fold)
    if pred_oracle.shape != fold.y_test.shape:
        raise ValueError(f"oracle output {pred_oracle.shape} does not align with y_test {fold.y_test.shape}")
    omse = _mse(pred_oracle, fold.y_test)
    res = FitResult(m, nested, omse, m / nested, float(out.g.abs().mean()), losses,
                    tuple(head.linear.weight.detach().flatten().tolist()))
    return _ArmOutput(
        res, nested_pred, pred_arm, pred_oracle, head_weight_start, init_state,
        _state_sha256(model, head), fold_fingerprint(fold)["combined"],
        float(out.g[:, CPI].abs().mean()), float(out.g.abs().max()),
    )


def fit_one(fold: Fold, seed: int, cfg: FitConfig = DEFAULT_FIT_CONFIG, *, decoder_zero: bool = False) -> FitResult:
    return _fit_arm(fold, seed, cfg, decoder_zero=decoder_zero).result


class Condition(NamedTuple):
    label: str
    kind: str
    cfg: FitConfig
    published: float
    decimals: int
    seed_range: tuple[float, float] | None = None   # the published seed range, where D-066 gives one


# Phase A2 conditions. The comparison target is the published precision: a condition matches only if the
# seed-mean ratio rounds to the published value. There is no tolerance band; a mismatch is a reconstruction
# failure. The first condition is the hard gate, so it runs first and a mismatch stops the grid.
A2_CONDITIONS = (
    Condition("noise_e20", "noise", FitConfig(), 1.014, 3),
    Condition("signal_e20", "signal", FitConfig(), 1.003, 3),
    Condition("strong_e20", "strong", FitConfig(), 0.969, 3),
    Condition("noise_e15", "noise", FitConfig(epochs=15), 1.00, 2),
    Condition("noise_e30", "noise", FitConfig(epochs=30), 1.33, 2),
    Condition("noise_e300", "noise", FitConfig(epochs=300), 1.52, 2, (1.26, 1.66)),
    Condition("noise_lr3e-5", "noise", FitConfig(lr=3e-5), 1.000, 3),
    Condition("noise_wd30", "noise", FitConfig(weight_decay=30.0), 1.000, 3),
)
ORACLE = Condition("strong_oracle", "strong", FitConfig(epochs=1), 0.138, 3)
SEEDS = (0, 1, 2, 3, 4)


def _row(cond: Condition, ratios: list[float], seconds: float) -> dict[str, object]:
    mean = float(np.mean(ratios))
    low_high = cond.seed_range
    in_range = low_high is None or all(low_high[0] <= r <= low_high[1] for r in ratios)
    return {"condition": cond.label, "published": cond.published, "decimals": cond.decimals,
            "published_seed_range": "" if low_high is None else f"{low_high[0]}-{low_high[1]}",
            "mean_ratio": round(mean, 4), "rounded": round(mean, cond.decimals), "min": round(min(ratios), 4),
            "max": round(max(ratios), 4), "per_seed": " ".join(f"{r:.4f}" for r in ratios),
            "match": round(mean, cond.decimals) == cond.published and in_range, "seconds": round(seconds, 1)}


def _oracle_ratio(seed: int) -> float:
    fold = make_fold(seed, "strong")
    return oracle_mse(fold) / fit_one(fold, seed, FitConfig(epochs=1)).mse_nested


def _write(out: Path, rows: list[dict[str, object]], status: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*rows[0], "run_status"])
        writer.writeheader()
        writer.writerows({**row, "run_status": status} for row in rows)


def reproduction(out: Path, log: Callable[[str], None], seeds: tuple[int, ...] = SEEDS) -> bool:
    """Fail-fast grid: persist the CSV after every condition and stop at the first mismatch."""
    rows: list[dict[str, object]] = []
    jobs = [(cond, lambda s, c=cond: fit_one(make_fold(s, c.kind), s, c.cfg).ratio) for cond in A2_CONDITIONS]
    jobs.append((ORACLE, _oracle_ratio))
    for cond, ratio_of in jobs:
        start, ratios = time.monotonic(), []
        for seed in seeds:
            ratios.append(ratio_of(seed))
            log(f"{cond.label} seed {seed} ratio {ratios[-1]:.4f} elapsed {time.monotonic() - start:.1f}s")
        row = _row(cond, ratios, time.monotonic() - start)
        rows.append(row)
        log(f"{cond.label} published {cond.published} mean {row['mean_ratio']} {'MATCH' if row['match'] else 'MISMATCH'}")
        if not row["match"]:
            _write(out, rows, f"stopped at mismatch: {cond.label}")
            return False
        _write(out, rows, "running")
    _write(out, rows, "complete")
    return True


def configure_cpu() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def main(out: Path) -> int:
    configure_cpu()
    return 0 if reproduction(out, _log) else 1


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Archival Phase A D-066 reconstruction runner",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--run-historical-reproduction", action="store_true", required=True,
        help="Explicitly authorize running the archival Phase A reproduction grid",
    )
    parser.add_argument("--out", type=Path, default=PROJECT / "verification" / "d066-leakdown" / "reproduction.csv")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output CSV")
    args = parser.parse_args(argv)
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite existing historical output without --overwrite: {args.out}")
    return main(args.out)


if __name__ == "__main__":
    raise SystemExit(_cli())
