# v2.1 Arm 1 validation and freeze

DU-015 and DU-021 registered this search in `docs/DECISIONS.md` before the December 8 run. v2.1 is the DU-020 light network with the power-options graph screen.

The search of record ran on 2026-12-08 on one machine with 8 RTX 5090 GPUs, 64
fit workers (8 per GPU) under CUDA MPS (D-111). One command,
`run-v2-validation`, wrote the selection and the freeze. The twelve benchmark
rows are the v1 harness winners carried forward (`detail` is
`harness freeze.json winner`).

Nothing here is a test-period result. The bundle, the per-fit records and the
run log are not in this record.

`python -m abacus_core.tuning check-freeze freeze.json --expect expect.json`
builds only the v1 context, so it rejects this freeze (registry digest, plan
digest and every `V2B` id). The check that applies is the notebook's
power-screen v2 check: `load_frozen`, `expected_context` with network `v2` and
screen `power` (`SCREEN_POLICY`, `NETWORK_POLICY`) and the v1 freeze, then
`require_frozen` and `require_test_graph_access`. That check passed on these
files.

| Field | Value |
|---|---|
| Freeze id | `abacus-v2.1-arm1-validation-20261206` |
| Source commit | `a91400dd212be706a7d09128574de2547accfa7b` |
| Device | `cuda`, `development_run` false |
| Started | `2026-12-08T19:55:37Z` |
| Files written | `2026-12-08T21:01Z` |
| Selection digest | `2852fef78485a2fe07316aa9f89d0d850f64e0ff8c8ecc1a43c8e275c9828b46` |
| `selection.json` SHA-256 | `42ff03f323f89b12a0b6ac5da134f4e58db3e1379e6da2395512fa8c967704d8` |
| `freeze.json` SHA-256 | `aa70fe742bbafe5a5c06d09d9dac4fed94fe8abdfc85dea39a57ca9c0c829461` |
| Freeze digest | `286c002a6872fe588419586f7bc3555308ceb6dfdc507e97ddac61bbab516007` |
| Plan digest | `c6996989619891082850cbc16516caf8ab451760929d62ce1663a9a8d6fd63c0` |
| Registry digest | `75e01b656148e6618014af5e2bbaed0fbc765db1ab85a44b8310ea8d19004c76` |
| Bundle content digest | `a4d401791e62fd3f4981d552e1f1fdc3cd564c8ff9195673fc73d5d6ea365098` |
| Code digest | `9cd6f6b8a8c73e475132bf667687bdd6bdc0bab0df183ff10a381dfc410fa14e` |
| Variant | `network=v2`, `screen=power` |
| Cells | 8, `complete` true |
| Fit records | 81,600 (11,520 Pass 1, 68,160 Pass 2, 1,920 floor-cross) |

## Cells

Loss is the selected row's pooled loss in `selection.json`.

| Cell | Candidate | Head | Floor | Lambda | Loss |
|---|---|---|---|---|---|
| h1 cpi_only | `V2B-D1-L03-H06-P00-F00-G30` | A2 | 30 | 0.0 | 19.447968 |
| h1 forecast_all | `V2B-D1-L03-H06-P00-F02-G15` | A2 | 15 | 0.2 | 19.550200 |
| h3 cpi_only | `V2B-D2-L03-H08-P00-F00-G30` | A2 | 30 | 0.0 | 11.276378 |
| h3 forecast_all | `V2B-D2-L03-H08-P00-F01-G15` | A2 | 15 | 0.1 | 11.264165 |
| h6 cpi_only | `V2B-D1-L03-H08-P00-F00-G20` | A1 | 20 | 0.0 | 5.048418 |
| h6 forecast_all | `V2B-D1-L03-H08-P00-F01-G30` | A1 | 30 | 0.1 | 5.106905 |
| h12 cpi_only | `V2B-D2-L03-H06-P01-F00-G15` | A3 | 15 | 0.0 | 2.693465 |
| h12 forecast_all | `V2B-D2-L03-H06-P00-F02-G15` | A3 | 15 | 0.2 | 2.689173 |

## Benchmark rows carried forward

These are the v1 winners. This run did not re-tune them.

| Family | h=1 | h=3 | h=6 | h=12 |
|---|---|---|---|---|
| SARIMA | S4 | S4 | S3 | S3 |
| XGBoost | X12 | X4 | X5 | X2 |
| Bridge | B1 | B1 | B5 | B1 |

## Gates before the run

**Bundle.** The bundle's `content_digest` on the run machine matched the
baseline bundle's, and its 9 files matched the copy source.

**Tests.** `tests/shared`, `notebook/tests` and `tests/tooling` (3,858 passed)
and mypy ran on the same tree on a second, 2-GPU machine. On the 8-GPU machine
`tests/gpu` passed 22 of 23. The failure,
`test_recorded_gpu_dispatch_writes_worker_gpu_index_and_uuid`, is a fixture
limit: it builds more folds than its 84 months hold at 8 or more GPUs, and
stops before any GPU work.

**G2-MPS, under an amended clause.** D-111 as recorded requires every GPU's mean
utilisation to be at least 50%. This machine did not meet that: under the real
64-worker load the means were 39.0% to 46.1% (box 42.8%). The clause was
amended before the launch: every GPU UUID gets records, each GPU's utilisation
is at least 0.5 times the box mean, and a measured fit rate is recorded; the 50%
figure is informational. D-114 records that amendment.
Under it the machine passed: lowest GPU 0.91 times the box mean, 8 distinct
UUIDs with a min/max record ratio of 0.85, every record under MPS, the MPS check
passed, a mismatched GPU and pipe pair was refused, peak memory at most 23.9% of
32,607 MiB, and 43,659 fits per hour. A separate 6-minute sample read 42.4% to
45.7% utilisation and 53,202 fits per hour.

**D-111 sentinels.** The first MPS comparison ran 16 jobs and failed on GPU
coverage only (5 of 8 UUIDs on each side); its numbers were within bound
(predictions 9.537e-7 against 1.907e-6, train loss 1.788e-7 against 3.576e-7).
It was rerun with 160 jobs, three runs without MPS and one with. The rerun used
the real `run_v2_sentinel` with one override, `_sentinel_min_jobs` returning
160, and no change to the repository. The driver script's SHA-256 is
`d1fef328357978b49ca087bd9f6a8ff8035056cc915fd3c2a3851c5f62dd3341`. Each run
covered all 8 GPUs and the comparison passed:

| Field | MPS max abs diff | Bound (2 x control max) |
|---|---|---|
| predictions | 1.907e-6 | 1.793e-2 |
| train_loss | 1.788e-7 | 8.893e-5 |

The bound is much looser than the 16-job one because the runs without MPS differ
from each other by up to 9.0e-3 in predictions. Over the 160 jobs the median
worst control-pair difference per job is 3.6e-7, and only 2 jobs exceed 1e-6,
both configuration `V2A-D1-R003-W01`. In the 9.0e-3 job one run without MPS
leaves the others: train loss is identical to epoch 3 and differs by 4.4e-5 at
epoch 20. Every run trains all 20 epochs, with no divergence. The reading is
float-level GPU nondeterminism amplified by that configuration's training path.
It is not specific to a GPU: the MPS run on the same GPU matched the other two.
The MPS differences are also within the 16-job bounds.

## Freeze id

The id `abacus-v2.1-arm1-validation-20261206` was reserved for Heera's
independent v2.1 run on a separate 1-GPU machine, and that run's plan keeps it.
This run used the same id. Two different freezes can therefore carry the same id.
Tell them apart by `freeze_digest` and the `selection.json` SHA-256 in the table
above, never by the id.

## Second machine (not of record)

The same command and source commit also ran to completion on a 2-GPU machine as
insurance. This machine (8 GPUs) is the run of record because it finished and
passed verification first. The second run is a reproducibility check only.
Its selection SHA-256 is
`fe44535ac1fe9577444a17122cd9e54de7a157115648fabf69b4d7653817f601`, and its
freeze SHA-256 is
`3860c642afa0ecb282b561136e4bebed5f56e07d20376327b4f50f3c0617b192`. The winners
differ in 5 of 8 cells:

| Cell | This run (loss) | Second machine (loss) | Why |
|---|---|---|---|
| h1 cpi_only | `…F00-G30` (19.448) | `…F00-G15` (19.164) | Pass-1 epoch lock 140 here, 180 there |
| h1 forecast_all | `…F02-G15` (19.550) | `…F01-G20` (19.438) | same lock difference |
| h6 forecast_all | `…F01-G30` (5.1069) | `…F01-G15` (5.1052) | floor, losses within 0.04% |
| h12 cpi_only | `…P01-F00-G15` (2.6935) | `…G30` (2.6935) | floor, tied to 4 decimals |
| h12 forecast_all | `…F02-G15` (2.6892) | `…F02-G20` (2.6892) | floor, tied to 4 decimals |

h3 (both cases) and h6 cpi_only agree. The two runs share 72,600 job records.
The other 9,000 on each side are h = 1 Pass-2 jobs, which differ because the
Pass-1 lock differs. Over the shared records:

- Predictions: max absolute difference 9.31, median 4.8e-7. 27,529 records
  differ by more than 1e-6, and 23,541 are identical.
- Training loss: max 0.65, median 1.2e-7.
- Freeze evaluation losses (2,317 matched): median relative difference 3.3e-5,
  max 6.0e-2.

GPU training on two machines is not bit-identical. A tail of fits diverges, and
selections that are nearly tied (mostly the df floor, plus the h = 1 epoch
checkpoint) flip.

## Run

The log ends with the selection and freeze being written and has no error or
traceback line. All 8 GPU UUIDs have between 9,793 and 10,610 records (lowest
0.96 times the mean), and every record is marked MPS.

## Files

- `selection.json`, `selection.json.sha256`: the selection and the receipt written beside it.
- `freeze.json`: the freeze from the same command. Its `selection_sha256` is the receipt above.
- `expect.json`: the expectation file that command checked.
