# 6b GATE-A: the 6b.2.1 battery on the recorded Arm 1 run

The 6b.2.1 forecast-comparison battery, run on 2026-12-05 on the recorded Arm 1 out-of-sample run in
`verification/6a-arm1-oos/` (#238), under the registered freeze in `verification/6a-freeze/` (#237). It
scores the ST-GNN against the six mandatory benchmarks on the test period, for both supervision cases and
all four horizons. It fits nothing and reads only the verified panels.

| Field | Value |
|---|---|
| Source | `4d8a1b6b874b6b46e542f82154dd3e116ac3dbf3` (`main`, after #242) |
| Code digest | `35760c2967b604a88a1cc04dc7d98f0b4ca2a57ead59a30d0744e39b914c90e9` (`tuning.bundle.code_digest`) |
| Tuning freeze | `abacus-6a-registered-20261125`, digest `edfda81aac6793ba1289bdf401672a81b6ecde40fd1dea8b4705cd3193f6b0f3` |
| Benchmark freeze | digest `04d35221aac91f2c7295c53b78af24917a3580a56dcbfdb2f43450931f2864fe` |
| Model panel | `verification/6a-arm1-oos/root/panels/stgnn`, digest `a009c12f130c4c4faf4d4aa0441eee30f22b780c005bc523c868d95ea6f120aa`, 1,528 rows |
| Benchmark panel | `verification/6a-arm1-oos/root/panels/benchmarks-test`, digest `7d1e7e9e9fd40367ccd775cdc2282262ceb83313b1803721316a3e759bc10d31`, 4,608 rows |
| Where | locally, in the project image built from the source commit, offline, on a read-only checkout |

The code digest differs from the Arm 1 run's because `main` has moved since. `inference.py` and
`evaluation.py`, which compute everything recorded here, are unchanged since that run's commit.

## How it was produced

The notebook's 6b.2.1 cell prints its result and writes no file. `record_gate_a.py` executes that cell,
unchanged, once per case, and serialises the reports the cell built. It adds no statistic. It builds the
fold geometry the cell reads with the package functions the notebook calls, and does not run the notebook's
Phase 3 graph build, which the cell does not read.

```
docker build -t abacus-gate .
docker run --rm --network none \
    --mount "type=bind,source=$PWD,target=/work,readonly" \
    --mount "type=bind,source=$OUT,target=/out" -w /work abacus-gate \
    python verification/6b-gate-a/record_gate_a.py --out /out/run1 \
        --commit 4d8a1b6b874b6b46e542f82154dd3e116ac3dbf3
```

The script sets these for the cell, once per case, and clears every other `ABACUS_` variable:

```
ABACUS_6B_INFERENCE=1
ABACUS_6B_ROOT=verification/6a-arm1-oos/root
ABACUS_6B_CASE=cpi_only            # then forecast_all
ABACUS_6B_ARM=arm1
ABACUS_6B_PERIOD=test
ABACUS_6A_FREEZE=verification/6a-freeze/freeze.json          # SHA-256 19828286…74802d
ABACUS_6A_EXPECT=verification/6a-freeze/inputs/expect.json   # SHA-256 f006dcac…fc0505
```

`ABACUS_BENCH_ROOT` is unset, so the benchmark panel is read from the same root. A second run wrote
byte-identical files.

## What the reports hold

One JSON file per case and horizon. Each has, per benchmark: paired and required origins, coverage, mean and
median MASE for the model and the benchmark on the paired rows, and every statistic the registered dispatch
allows, with its signed statistic, p-value, verdict, `n_eff`, HAC lags and reference distribution.
`mean_squared_loss_difference` is model minus benchmark, so a negative value favours the model.
`identity` holds the commit, code digest, both freeze digests and both panel manifests. Per-fold MASE values
are left out.

- Giacomini-White is the primary test for every pair. Clark-West is recorded for SARIMA only and
  Diebold-Mariano with the HLN correction for XGBoost only.
- h = 6 is the only gating horizon. Its files carry `"gating": true` and the `gate` block: the overall status
  and each pair's MASE and GW reasons.
- h = 12 files carry `"descriptive": true`. Every verdict there is `descriptive`; its p-values are
  diagnostic and are never to be called significant (PR-15.5).
- h = 1 and h = 3 are reported in full and do not gate.

## Verdicts

Both cases give the same verdict on every pair at every horizon.

- **h = 6 gate: fail in both cases.** Each pair has 185 of 192 origins paired. MASE improves against the
  matched random walk, Atkeson-Ohanian and XGBoost, and does not against seasonal naive, the bridge and
  SARIMA. GW is inconclusive for all six. This matches the table on issue #167.
- **h = 1:** GW is a win against the matched random walk and a loss against SARIMA; the other four are
  inconclusive.
- **h = 3:** GW is a loss against SARIMA; the other five are inconclusive.
- **Clark-West against SARIMA** is inconclusive at h = 1, 3 and 6.
- **DM+HLN against XGBoost is not estimable at any horizon**, with reason `irregular_hln_sample`: the paired
  sample has calendar gaps and the statistic refuses rather than compress time. GW remains the test for
  that pair.

## Files

SHA-256 of each file:

```
1981b3261fea183fd44ed395a55e3e0a1e22107ba50682467cd798e8eb1451a8  cpi_only-h01.json
72418182d64efe2a8a4dac11de25b4e278a2ea8485435629e18e61d7162072ff  cpi_only-h03.json
478637c87df404314065a6b43106da161cefa775e4e8cf254936fcd273669c5a  cpi_only-h06.json
e6c098ba31192ea620e4fb6a6f94c6d79801beb4ccec6c9f15ca573da527557b  cpi_only-h12.json
7e57b442dad5e440c859dc1f841c1a5d4c397f9318c4fe60eb0fe449ab9d7cf2  forecast_all-h01.json
72625a2e06dc60881aef5d448b6ca87c1035af4e2e7886d27d40c5580ff25923  forecast_all-h03.json
e923c94c415cb83cc1161782539b5ed9ff83bd1e1ac0a6cbb4cb93233cf8b0a7  forecast_all-h06.json
a3d4b7f4fa88602cf8f1e5f7bee73b43be817d47bcc96064fde56c66336df85b  forecast_all-h12.json
296b19ceb98b1b17221bd67400dd58a81bde50ed200a8b74c5e2e0270bf54835  cell-output.txt
```

- `cell-output.txt`: what the cell printed, per case.
- `record_gate_a.py`: the script above.
