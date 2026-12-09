# v2.1 test: Arms 1, 4 and 5

The test-period run of the v2.1 freeze recorded in `../v21-arm1-validation/`
(D-112). Arm 1 is the selected network. Arms 4 and 5 are the graph-ablation
controls (rewired graph, no graph). The tables below are this run's decision
tables. Nothing here was refitted after the run.

## Run

| Field | Value |
|---|---|
| Machine | one Vast instance, 8 RTX 5090, driver 580.95.05, Torch 2.8.0+cu128 |
| Source commit | `faec4c8d67fe5e45f93ec0345b34d8973e83499e` (branch `fix/v21-test-nobs`, unmerged when run) |
| Image | `abacus-gpu:faec4c8d67fe-886bd720a318` |
| Settings | `ABACUS_6A_FULL=1`, period `test`, arms `arm1,arm4,arm5`, network `v2`, screen `power`, device `cuda`, 64 workers on 8 GPUs under MPS (D-111, D-114) |
| Freeze and expectation | `../v21-arm1-validation/freeze.json`, `expect.json` |
| Benchmarks | not fitted: `ABACUS_BENCH_ROOT=verification/6a-arm1-oos/root`, the recorded v1 Arm 1 panels |
| Started | `2026-12-09T05:35:13Z`; wall 3,374 s; exit 0; not timed out |
| Fits | 7,680 (2,560 per arm); mean fit 1.52 s; 0.63 GPU-hours; 12 test exclusions; no rank-deficient fit |
| Panels | `stgnn-v2_1`, `stgnn-v2_1-arm4`, `stgnn-v2_1-arm5`: 1,528 rows each, freeze digest `286c002a…16007` |

`gpu_util_mean` in `run/timing.json` is 5.5% because it averages the whole
run. The fit cell took 2,281 s of the 3,374 s, and the rest was single-threaded
setup. GPU utilisation during the fits reached 96%.

## How the tables were produced

`crosscheck/score.py` runs the notebook export's own cells: setup, the cheap
benchmarks, the recorded benchmark load, and the 6a.2.4 audit. It then runs
6b.2.1-run once per case, with asserted substitutions that point it at a given
panel. `attribution/run_attribution.py` rebuilds the 6b.ATTRIBUTION comparison
from the saved panels, the freeze and `root/rewire_report.json`. Neither script
fits anything. In the container `/work` was the run's source tree, `/r3` the
run's output directory and `/val` the validation directory holding
`freeze.json` and `expect.json`:

```bash
python crosscheck/score.py --model-root /r3/root --model-id stgnn-v2_1 --tag v21 \
  --display-name "STGNN v2.1" --freeze /val/freeze.json --expect /val/expect.json \
  --v1-freeze /work/verification/6a-freeze/freeze.json \
  --bench-root /work/verification/6a-arm1-oos/root --network v2 --screen power \
  --compare v2:<v2 Arm 1 root>/panels/stgnn-v2:/work/verification/v2-arm1-validation/freeze.json \
  --compare v1:/work/verification/6a-arm1-oos/root/panels/stgnn:/work/verification/6a-freeze/freeze.json \
  --out <dir>
python attribution/run_attribution.py --arm1-root /r3/root --control-root /r3/root \
  --freeze /val/freeze.json --expect /val/expect.json \
  --v1-freeze /work/verification/6a-freeze/freeze.json --network v2 --screen power \
  --arm1-id stgnn-v2_1 --out <dir>/attribution.json
```

`<v2 Arm 1 root>` is `verification/v2-arm1-test/root` from #254. The v2 check
ran the same two scripts with `--screen original` on #254's and #256's roots
and the v2 freeze.

The recorded cheap benchmarks matched their replay within 1e-12. Both scripts
were checked against the v2 records before use. On the v2 inputs, score.py
reproduces #254's `median-mase-test.csv`, `gw-test.csv` and `h6-gate.csv`
byte for byte, and its other two tables to within 2.4e-16 relative (1 to 2 ULP in `gw_z`). The
attribution script reproduces #256's `attribution.json` to within 3.8e-16.

## Decision tables

Win and loss are significant at α = 0.10; `inc` is not significant. z < 0
favours STGNN v2.1. h = 12 is descriptive and cannot gate. Full precision and
the z values are in `results/`.

### Median MASE, test (lower is better)

| | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| STGNN v2.1, cpi_only | 0.509 | 0.412 | 0.393 | 0.653 |
| STGNN v2.1, forecast_all | 0.505 | 0.415 | 0.393 | 0.653 |
| Matched random walk | 0.819 | 0.792 | 0.714 | 0.575 |
| Atkeson–Ohanian | 0.606 | 0.509 | 0.475 | 0.575 |
| Seasonal naive | 0.576 | 0.435 | 0.413 | 0.575 |
| Bridge | 0.609 | 0.467 | 0.392 | 0.727 |
| SARIMA | 0.441 | 0.353 | 0.415 | 0.548 |
| XGBoost | 0.544 | 0.377 | 0.454 | 0.615 |

### Giacomini–White, STGNN v2.1 against the six benchmarks

| Row | Matched RW | AO | Seasonal naive | Bridge | SARIMA | XGBoost |
|---|---|---|---|---|---|---|
| cpi_only, h=1 | inc 0.16 | loss 0.088 | inc 0.44 | inc 0.65 | loss 0.001 | loss 0.043 |
| forecast_all, h=1 | inc 0.12 | inc 0.11 | inc 0.53 | inc 0.77 | loss 0.001 | loss 0.057 |
| cpi_only, h=3 | inc 0.18 | inc 0.26 | inc 0.35 | inc 0.93 | loss 0.042 | inc 0.26 |
| forecast_all, h=3 | inc 0.13 | inc 0.30 | inc 0.41 | inc 0.91 | loss 0.051 | inc 0.32 |
| cpi_only, h=6 | inc 0.96 | inc 0.30 | inc 0.35 | inc 0.99 | inc 0.15 | inc 0.22 |
| forecast_all, h=6 | inc 0.98 | inc 0.33 | inc 0.38 | inc 0.83 | inc 0.18 | inc 0.25 |
| cpi_only, h=12 | desc 0.16 | desc 0.16 | desc 0.16 | desc 0.37 | desc 0.18 | desc 0.48 |
| forecast_all, h=12 | desc 0.16 | desc 0.16 | desc 0.16 | desc 0.37 | desc 0.18 | desc 0.48 |

The z values are in `gw-test.csv`. Every h=12 z is positive.

**h = 6 gate: fail in both cases.** The run log gives the reasons. Every GW
test is inconclusive. Against the bridge there is also no MASE improvement:
v2.1 scores 0.3926 and 0.3934, against the bridge's 0.3919.

### v2.1 Arm 1 against v2 and v1 Arm 1 (second pass, not a registered gate)

| Row | MASE v2.1 | MASE v2 | vs v2: GW p (z) | MASE v1 | vs v1: GW p (z) |
|---|---|---|---|---|---|
| cpi_only, h=1 | 0.509 | 0.474 | **loss** 0.060 (+1.95) | 0.489 | **loss** 0.028 (+2.29) |
| forecast_all, h=1 | 0.505 | 0.484 | **loss** 0.080 (+1.81) | 0.493 | **loss** 0.044 (+2.10) |
| cpi_only, h=3 | 0.412 | 0.429 | inc 0.35 (+0.96) | 0.411 | inc 0.70 (+0.40) |
| forecast_all, h=3 | 0.415 | 0.448 | inc 0.46 (+0.75) | 0.411 | inc 0.99 (+0.01) |
| cpi_only, h=6 | 0.393 | 0.528 | inc 0.85 (+0.19) | 0.449 | inc 0.69 (+0.43) |
| forecast_all, h=6 | 0.393 | 0.526 | inc 0.93 (−0.09) | 0.453 | inc 0.97 (+0.04) |
| cpi_only, h=12 | 0.653 | 0.656 | desc 0.51 (+0.73) | 0.653 | desc 0.24 (−1.35) |
| forecast_all, h=12 | 0.653 | 0.656 | desc 0.52 (+0.71) | 0.646 | desc 0.72 (−0.39) |

### Arms 4 and 5 (attribution, headline)

Delta is control MASE minus Arm 1 MASE; positive means Arm 1 is lower. z < 0 favours Arm 1.

| Case, h | Control | Arm 1 MASE | Control MASE | Delta | GW | p | z | n |
|---|---|---|---|---|---|---|---|---|
| cpi_only, 1 | Arm 4 | 0.508 | 0.492 | −0.017 | **loss** | 0.005 | +2.93 | 189 |
| cpi_only, 1 | Arm 5 | 0.508 | 0.513 | +0.004 | **loss** | 0.097 | +1.72 | 189 |
| forecast_all, 1 | Arm 4 | 0.505 | 0.525 | +0.020 | inc | 0.75 | +0.33 | 189 |
| forecast_all, 1 | Arm 5 | 0.505 | 0.512 | +0.007 | inc | 0.15 | +1.49 | 189 |
| cpi_only, 3 | Arm 4 | 0.412 | 0.455 | +0.042 | inc | 0.16 | +1.47 | 188 |
| cpi_only, 3 | Arm 5 | 0.412 | 0.409 | −0.003 | inc | 0.68 | +0.43 | 188 |
| forecast_all, 3 | Arm 4 | 0.415 | 0.434 | +0.018 | inc | 0.55 | −0.61 | 188 |
| forecast_all, 3 | Arm 5 | 0.415 | 0.410 | −0.005 | inc | 0.98 | +0.03 | 188 |
| cpi_only, 6 | Arm 4 | 0.393 | 0.438 | +0.045 | inc | 0.90 | +0.13 | 185 |
| cpi_only, 6 | Arm 5 | 0.393 | 0.442 | +0.049 | inc | 0.81 | +0.25 | 185 |
| forecast_all, 6 | Arm 4 | 0.393 | 0.458 | +0.065 | **win** | 0.051 | −2.20 | 185 |
| forecast_all, 6 | Arm 5 | 0.393 | 0.445 | +0.052 | inc | 0.90 | −0.13 | 185 |
| cpi_only, 12 | Arm 4 / Arm 5 | 0.653 | 0.653 / 0.653 | 0.000 | desc | 0.29 / 0.23 | +1.22 / −1.39 | 179 |
| forecast_all, 12 | Arm 4 / Arm 5 | 0.653 | 0.653 / 0.653 | 0.000 | desc | 0.26 / 0.30 | +1.29 / −1.18 | 179 |

**h = 6 attribution gate: not_established in both cases.** The rule needs a
strict MASE win and a favourable GW against both controls. Arm 1 has the lower
MASE in all four h = 6 pairs, but only one GW is significant (forecast_all
against Arm 4, p = 0.051). The other three are inconclusive, so neither case
passes and neither fails. For comparison, v2 failed this gate.

There are 5 degenerate and 16 low-change graph keys; v2 had 12 and 91.
Excluding either set leaves every h = 6 verdict unchanged.

## Disclosures

1. **Code digest.** The run's `src/abacus_core` digest is
   `b1c14abd225ea0f2a5b0751637708b75f6294fc28733c8f7fb4915d52dcbc5e6`. The
   freeze records `9cd6f6b8a8c73e475132bf667687bdd6bdc0bab0df183ff10a381dfc410fa14e`
   (main at validation). The only difference is the test-path fix in #258,
   which validation never executes. The test path checks the freeze against the
   expectation file and does not recompute the live digest.
2. **Unmerged branch.** The run used the #258 branch before its review or CI,
   on Jamal's call. It was staged on the run machine from a git bundle.
3. **First attempt.** `v21-test-r2` ran from `a91400dd` and stopped in 6a.EXE
   before any fit. B1 in #258 caused the stop (`admissible pairs do not share
   one n_obs`). That attempt was launched before the nightly heavy tier on its
   commit finished, also on Jamal's call; that heavy run later passed. This run
   launched after it.

## Files

- `root/`: the run root, with the fits under `cpi_only/` and `forecast_all/`,
  the three panels, `ensemble.csv`, `power-test-graph-manifest.json`,
  `rewire_report.json`, `timing.json` and `device_class.json`.
- `run/`: `notebook.log`, `run.log`, `nvidia-smi.csv`, `timing.json`. The
  executed notebook is not tracked.
- `results/`: the decision tables as CSV, plus the scoring log.
- `attribution/`: `attribution.json` and the script that wrote it.
- `crosscheck/`: `score.py`.
