# 6a registered validation run

The DU-007 staged validation search, run once on the registered CUDA path over the
canonical PREGATE2 input bundle, on 2026-11-23. It produced one selection per cell
(4 horizons × 2 supervision cases). Nothing here is a freeze and no out-of-sample
fit was run.

| Step | What ran | Wall | Result |
|---|---|---|---|
| GPU preflight (`ac17ccb`) | `tests/gpu` in the pinned runtime | | failed: `gpu_tests_failed` (stale epoch budget, fixed by #231) |
| GPU preflight (`504d885`) | `tests/gpu` in the pinned runtime | | passed |
| Bundle | headless notebook, `ABACUS_6A_BUNDLE` + `ABACUS_6A_COMMIT`, 4 workers | 3,073 s | exit 0, bundle written |
| Validation | `python -m abacus_core.tuning run-validation --device cuda`, one serial process | 13:48:11Z to 16:54Z (about 3 h 06 min) | exit 0, 8 selections |

## Identity

| Field | Value |
|---|---|
| Source commit | `504d885a2bbce96a02608a21696d551762ab93d2` (`ac17ccb` on `main` plus the test-only change in #231) |
| Code digest (`src/abacus_core/**/*.py`) | `7da6a57e4d4f0b8654e4f75f5c3c2d91cfd6564d0c9ec8660511b67823eeff06`, matching the running tree |
| Bundle content digest | `57098a279f72b796397d7bda783e6068e704f2edcbf89879aa7323239c259479` |
| Bundle counts | 480 graphs, 160 folds, 240 as-of frames, 30 nodes, 4 horizons |
| Pre-registration hash | `b3c206d9c3a47c19de52518a748b41a08a38da2df007c562389e21ad8f98f814` |
| Plan | `baseline`, `dcea30990de94725990ede6f53f7158d7190caf77f7548c18ca038f226da6f81` |
| Registry digest | `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb` |
| Selection digest (in the file) | `393030b237da98273854f200e851298466bd2a75245de5c4cb672406853270e8` |
| `selection.json` SHA-256 (receipt) | `7c1f62d6d4f0cbe4688f12926b5fd858f3618f429939c5ec2e380612be0d790a` |
| Runtime image | `abacus-gpu:504d885a2bbc-886bd720a318`, `sha256:c32ea920…63d5`, lock `886bd720…2e0c` |
| Hardware | one RTX 5090 (32 GB), driver 580.95.05, CUDA 12.8, torch 2.8.0+cu128, 30 effective vCPU, Vast.ai instance in Japan |

## Selections

| Cell | Candidate | Head | Neural | Floor | Pooled loss |
|---|---|---|---|---|---|
| h1 cpi_only | `C-A2-N9-G15` | A2 | N9 | 15 | 24.5151 |
| h1 forecast_all | `C-A2-F16-G15` | A2 | F16 | 15 | 24.5109 |
| h3 cpi_only | `C-A2-N8-G30` | A2 | N8 | 30 | 13.7337 |
| h3 forecast_all | `C-A2-N8-G30` | A2 | N8 | 30 | 13.7311 |
| h6 cpi_only | `C-A1-N9-G20` | A1 | N9 | 20 | 6.31261 |
| h6 forecast_all | `C-A1-F16-G30` | A1 | F16 | 30 | 6.28094 |
| h12 cpi_only | `C-A3-N5-G15` | A3 | N5 | 15 | 2.69046 |
| h12 forecast_all | `C-A3-F14-G20` | A3 | F14 | 20 | 2.68428 |

The run made 24 head-screen evaluations and the eight traces hold 248 candidate
rows in all (`selections[].trace`), each with its stage, completeness, eligibility
and pooled loss.

## Benchmark validation selections

The bundle run's notebook tuned the three benchmark families on the validation
folds and printed each horizon's winner. This run set no `ABACUS_6A_ROOT`, so it
wrote no `benchmarks/freeze.json`; these lines are the only record. Validation
pooled MSE only; the test period is not recorded here.

| Family | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| Bridge (B1–B6) | B1, 30.597564 | B1, 19.117622 | B5, 10.559579 | B1, 4.003098 |
| SARIMA | S4, 20.661921 | S4, 11.410995 | S3, 5.666248 | S3, 2.632236 |
| XGBoost | X12, 27.916851 | X4, 12.770289 | X5, 6.114403 | X2, 2.244839 |

## Files

- `selection/selection.json`, `selection/selection.json.sha256`: the selection
  with its per-cell trace, and the receipt `run-validation` wrote beside it.
- `selection/run.log`, `selection/exit_code`: the command's whole output and its
  exit status.
- `selection/launch.sh`: the exact `docker run` that started the validation
  (read-only root, `--network none`, source mounted read-only).
- `selection/gpu-polls.log`: a ten-minute liveness poll from the operator's
  machine (container alive, one `nvidia-smi` sample).
- The executed notebook that built the bundle is not tracked. Its saved output
  includes the 6a.2.4 benchmark test-period headline, and test-period scores are
  not committed before the out-of-sample run. The benchmark validation selections
  it printed are recorded below instead.
- `bundle-run/notebook.log`, `bundle-run/timing.json`, `bundle-run/nvidia-smi.csv`:
  cell start and end lines, the run settings and wall time, and the per-second GPU
  sample.
- `bundle-run/bundle-manifest.json`: the bundle's manifest. The 28 MB bundle
  itself is not tracked; it is rebuilt from `504d885` by the same notebook run, and
  the content digest above identifies it.
- `provenance/`: the runtime and GPU-preflight records for both commits.

## Not done here: the freeze

`tuning freeze` needs three input files this run does not produce, and it cannot
invent them:

1. `benchmarks/freeze.json` under an `ABACUS_6A_ROOT`, written by the notebook's
   benchmark tuning (bridge, SARIMA, XGBoost). This run set no root.
2. `ABACUS_6A_MASE_DIGEST`, the SHA-256 of the MASE scale table, for
   `--mase-reference`. #230 (open) changes the MASE eligibility mask and #226
   (open) the notebook's MASE denominator, so the table is not final yet.
3. The five manifest digests for `--expect` (code, data, backend, stationarity,
   overlap pairs). Only the code digest is recorded above.

The notebook's `6a.EXE-freeze-inputs` cell writes all three once they exist, and
`check-freeze --require-real --inputs <bundle>` then verifies the freeze against
this bundle's graphs.
