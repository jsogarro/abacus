# CPU-versus-CUDA drift on the real fold (DU-008)

`drift.py` fits the fold the 6a.EXE cell dumps (`ABACUS_6A_FOLD_DUMP`; Arm 1, `cpi_only`,
horizon 1, fold 40, three test forecasts, hidden 16, target scale 5.35) on the CPU and on CUDA.
It covers seeds 0 to 4, at 1, 2, 5, 10, 20 and 40 epochs, with dropout 0 and with the registered
dropout of 0.1. `drift.json` and `drift.log` hold the summary rows. The fold is in the test period, so its
forecasts are not kept.
`gpu-tier.log` is `tests/gpu` on the same fold. The fold file itself is not kept here.

It ran on one RTX 5090 with torch 2.8.0+cu128, from `d1f6f83` in image
`abacus-gpu:d1f6f83a9876-886bd720a318`.

`gpu-tier.log`: 17 of 18 tests pass, including bit-identical CUDA reruns at the production shape
and spawned workers matching a serial fit bit for bit. The one failure is DU-008 (b) on the real
fold: max |dforecast| 0.0927 against a bound of 0.000535 (ratio 173). A CUDA rerun of the
registered spec in `drift.py` is also bit-identical.

All columns except the last are the largest values over the 5 seeds and the fold's 3 test forecasts.

| Epochs | Dropout | CPU-CUDA gap | Gap ÷ bound | Seed spread, CPU / CUDA | Gap between 5-seed means |
|---|---|---|---|---|---|
| 1 | 0 | 0.020 | 38 | 0.024 / 0.024 | 0.020 |
| 2 | 0 | 0.006 | 11 | 0.010 / 0.009 | 0.004 |
| 5 | 0 | 0.016 | 30 | 0.030 / 0.042 | 0.007 |
| 10 | 0 | 0.027 | 51 | 0.214 / 0.193 | 0.011 |
| 20 | 0 | 0.683 | 1,278 | 3.22 / 3.15 | 0.196 |
| 40 | 0 | 1.644 | 3,075 | 3.71 / 5.01 | 0.274 |
| 1 | 0.1 | 0.033 | 63 | 0.017 / 0.015 | 0.026 |
| 20 | 0.1 | 0.553 | 1,034 | 1.20 / 0.91 | 0.074 |
| 40 | 0.1 | 5.04 | 9,421 | 3.85 / 6.56 | 1.259 |

With dropout 0.1 the two devices draw different dropout masks, so DU-008 (c) compares those rows
and does not equate them. With dropout 0, the CPU-CUDA gap is smaller than the seed-to-seed spread
on either device at every epoch count. With dropout 0.1, it is not always smaller (1, 5 and 40 epochs).
