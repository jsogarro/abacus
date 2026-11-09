# 6a Arm 1 GPU timing runs

Four headless CUDA runs of `notebook/Abacus_Unified_STGNN_FINAL.ipynb` over the 6a Arm 1
test matrix: 2,560 fits (2 cases × 4 horizons × 5 seeds × 64 folds) on 4 spawned workers.
Each directory holds the executed notebook with its outputs, the run logs, a per-second
`nvidia-smi` sample, the run's `timing.json`, and the stage's `6a/timing.json` and
`6a/ensemble.csv` (1,528 forecasts, 4 rank-deficient test exclusions).

| Directory | Source | Epochs / width | Wall | Fit stage | s per fit (mean / max) | Peak GPU memory (4 workers / 1 fit) | GPU hours |
|---|---|---|---|---|---|---|---|
| `run-arm1-20261108T232120Z` | `ca62833` | 20 / 16 | 1386 s | 501 s | 0.76 / 1.69 | 5.9 GB / 356 MiB | 0.14 |
| `run1-e20-w16-20261109T183542Z` | `d1f6f83` | 20 / 16 | 2804 s | 678 s | 1.00 / 2.94 | 5.8 GB / 356 MiB | 0.19 |
| `run2-e40-w16-20261109T200405Z` | `d1f6f83` | 40 / 16 | 3429 s | 1291 s | 1.95 / 3.87 | 6.0 GB / 356 MiB | 0.36 |
| `run3-e40-w32-20261109T210215Z` | `d1f6f83` | 40 / 32 | 3476 s | 1371 s | 2.08 / 3.89 | 9.4 GB / 604 MiB | 0.38 |

- `ca62833` was a local checkout that was never pushed. Its run is kept because the
  0.76 s and 0.20 s figures in the pull request come from it. `d1f6f83` is on
  `run/6a-upper-bound` and adds only the `ABACUS_6A_EPOCHS` and `ABACUS_6A_HIDDEN`
  test-period overrides from `bb9bbdc`.
- Seconds per fit are mean wall seconds per fit with 4 workers sharing one GPU, not a
  single-fit latency. `cpi_only` and `forecast_all` time the same at every setting
  (`fit_s_mean_by_case`); the cases were not clocked as separate runs.
- Width is `HIDDEN_WIDTH`, the channel count of each TCN, R-GAT and decoder layer. It is not
  the number of series.
- Hardware: one RTX 5090 (32 GB) on a rented Vast.ai VM, torch 2.8.0+cu128, CUDA 12.8,
  deterministic algorithms on. The `ca62833` box had 30 vCPU and VM driver 580.178.04; the
  `d1f6f83` box had 23 vCPU and VM driver 580.95.05. The CPU-bound graph build took about
  2.2× longer on the 23 vCPU box, so wall times are comparable only within the `d1f6f83` runs.
- The two 20-epoch, width-16 runs produced byte-identical `6a/ensemble.csv` files
  (SHA-256 `21843f47…35cacd`) on different VMs, drivers and commits.
