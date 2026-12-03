# D-066 Synthetic Signal Leak-Down

This directory holds the immutable synthetic outputs and manifests for the D-066 signal leak-down diagnostic on branch `diag/d066-leakdown` (base `origin/main` at `e8aa03c27caff8c9c03e726cd6366f0bf5dc9820`).

## Scope and boundaries

- **No historical D-066 match is claimed (`historical_d066_match_claimed: false`).** Phase A2 fails to reproduce D-066 on its first condition (`noise_e20`) and remains stopped and immutable (`reproduction.csv`, `manifest.json`). Waves A′–E evaluate a separate synthetic continuation on the frozen reconstructed generator (`scripts/diagnostics/d066_synthetic.py`).
- **Pilot disclosure.** The five-seed `noise_e20` outcome (`mean = 1.0334`, seeds 0–4) was observed in Phase A before Amendment A and is a disclosed pilot, not a pre-registered threshold. An earlier interrupted buffered attempt (426 s, `script_sha256` `46fd6b1c67a2534b40a60ee20d2aab8d41aeeeed71580bcc438aea3d46bc1ec7`) wrote no output.
- **No real data is read (`real_data_read: false`).** No script in this diagnostic opens `data/` or `verification/6a-*`, and `src/abacus_core/model/` is unchanged.
- **No Arm 1 v2 adoption (`confirmatory_claim: false`, `adopted_into_v2: false`).** Both evaluated Wave E remedies fail the `<= 1.02` noise parity bar and are rejected; v1 is unchanged.

## Phase A: historical reconstruction mismatch (stopped, immutable)

`scripts/diagnostics/d066_synthetic.py` rebuilds the D-066 fold (`B = 109`, `T = 31`, `N = 30`, `H = 16`, 500 test rows/seed, 20 epochs, seeds 0–4) from D-066's text because the PR `#189` (`44f0bdf3`) generator is unrecovered. Known differences from historical D-066 are fixed in `ASSUMPTIONS`:

- CPI node inputs carry CPI AR(1) history (`rho = 0.8`) and Fourier-2 calendar channels, whereas PR `#189` review finding I3 describes pure-noise node inputs.
- One directed edge (`NBR -> CPI`, relation 0) connects the planted neighbour to CPI; attention weight is `1.0` by construction and 28 nodes have no path to CPI.
- The head is production `ArHead` (10 columns, no decomposition head) with synthetic raw levels for `d0`–`d2`, `c6`, `c12` and population SD (`ddof = 0`); the head used in `44f0bdf3` is unknown (`ar_skip.py` existed on branch `74fc0d1b` on 2026-10-19 but is absent from `44f0bdf3`).

Phase A2 stops fail-fast at `noise_e20` (`reproduction.csv` line 2):

- Per-seed ratios (`model / nested OLS`, seeds 0–4): `1.0131, 1.0441, 1.0302, 1.0637, 1.0159`.
- Five-seed mean: `1.0334` (rounded `1.033`, range `1.0131–1.0637`) versus D-066's published `1.014` (no published seed range); `match = False`, `run_status = stopped at mismatch: noise_e20`, `64.1 s`.
- This is a failure to reconstruct D-066, not a refutation of D-066.

## Amendment A: paired synthetic continuation

All waves run inside `abacus-v5-contract-check` (`sha256:16066c728bff70057b7b046db7695e9fb72ef8d2d549ffa8442a0b5311f8b0f9`; Python `3.12.8`, PyTorch `2.8.0+cpu`, CPU, 1 thread, `deterministic_algorithms = true`). Recoverable share on signal/strong folds is `(MSE_OLS_start - MSE_P) / (MSE_OLS_start - MSE_oracle)` and is undefined on `noise`.

### Wave A′: paired baseline and oracle (`paired.csv`, `paired-manifest.json`)

Each `(fold, seed)` passes one shared `Fold` object across OLS-start, trained head-only (`decoder_zero = True`), full model (`head + g`), and train-only joint OLS oracle (`paired.csv` lines 2–16, `N = 30`, `B = 109`, seeds 0–4):

| Fold | CSV lines | Mean `full / head_only` [min, max] | Mean `full / ols_start` | Mean `recoverable_full` [min, max] | Oracle gaps > 0 |
|---|---:|---:|---:|---:|---:|
| `noise` (pilot prior) | L2–L6 | 1.033390 [1.013035, 1.063657] | 1.033378 | undefined (`not_applicable_noise`) | n/a |
| `signal` | L7–L11 | 1.007320 [0.993361, 1.044884] | 1.007332 | -0.012511 [-0.075733, 0.010072] | 5/5 |
| `strong` | L12–L16 | 0.915649 [0.854737, 0.946240] | 0.915658 | 0.097835 [0.061405, 0.164918] | 5/5 |

Concrete extremes: `noise` seed 0 L2 (`1.013035`) to seed 3 L5 (`1.063657`); `signal` seed 3 L10 (`-0.075733`) to seed 2 L9 (`0.010072`); `strong` seed 0 L12 (`0.061405`) to seed 1 L13 (`0.164918`), with mean strong MSEs OLS-start `5.042784`, full `4.601006`, oracle `0.702302`.

### Wave B+C: stage readout probes and head-vs-g decomposition (`stages.csv`, `decomposition.csv`, `dynamics.csv`, `bc-manifest.json`)

**Phase B (`stages.csv` lines 2–201).** Train-only fixed-scaler ridge LOOCV probes (`alpha in {1e-4 .. 100}`) target `y_train - OLS_start(train)` in `eval()` mode on the strong fold (trained lines 102–191; untrained lines 112–201; noise controls lines 2–101):

| Stage | Strong trained lines | Trained mean share [min, max] | Untrained mean share | Noise trained mean ratio vs OLS-start |
|---|---:|---:|---:|---:|
| `B0_oracle_residual_control` | L102, 122, 142, 162, 182 | 1.000000 [1.000000, 1.000000] | 1.000000 | 1.006645 |
| `B1_input` | L103, 123, 143, 163, 183 | 0.829143 [0.699375, 0.908816] | 0.829143 | 1.054137 |
| `B2_tcn_h0_nbr` | L104, 124, 144, 164, 184 | 0.242484 [0.101553, 0.379534] | 0.023535 | 1.286736 |
| `B3_tcn_h0_cpi_control` | L105, 125, 145, 165, 185 | -0.025181 [-0.051691, -0.009347] | -0.029363 | 1.024613 |
| `B4_rgat_h2_cpi` | L106, 126, 146, 166, 186 | 0.222824 [0.101564, 0.343324] | 0.030222 | 1.258448 |
| `B5_skip_concat_cpi` | L107, 127, 147, 167, 187 | 0.221346 [0.102706, 0.375627] | 0.003560 | 1.235521 |
| `B6_decoder_hidden_cpi` | L108, 128, 148, 168, 188 | 0.233839 [0.079978, 0.344201] | 0.021119 | 1.246469 |
| `B7_g_cpi_calibrated` | L109, 129, 149, 169, 189 | 0.203788 [0.049943, 0.295796] | 0.000000 | 1.257081 |
| `B7_g_cpi_raw` | L110, 130, 150, 170, 190 | 0.097053 [0.058839, 0.163850] | 0.000000 | 1.033269 |
| `B8_forecast` | L111, 131, 151, 171, 191 | 0.097835 [0.061405, 0.164918] | 0.000000 | 1.033378 |

- The largest consecutive drop is `B1_input -> B2_tcn_h0_nbr` (`0.586659`), with a secondary drop at `B6_decoder_hidden_cpi -> B7_g_cpi_raw` (`0.136787`, split into `0.030051` for `B6 -> B7_calibrated` and `0.106736` for `B7_calibrated -> B7_raw`). Trained `B2` exceeds untrained `B2` by `+0.218949`, confirming learned gain at that readout.
- **`B1_input` is NBR channel 0 only** (the neighbour series, 31 steps). `B2_tcn_h0_nbr` is the TCN state, and the TCN receives all six NBR channels. Channel 0 is the series, channel 1 is the present flag, and channels 2–5 are `N(0, 1)` draws from `make_fold`. The 0.829 → 0.242 drop mixes TCN compression with inputs `B1` never sees. No six-channel `B1` control was fit.
- **Readout drop vs. information loss:** These drops measure conditional linear readout recovery from fixed-scaler ridge probes fit on 109 training rows (whose trained noise-fold ratios inflate to `1.236–1.287`); they do not prove that intermediate representations destroyed information.
- Because `noise` `full / head_only` mean is `1.033390 > 1.02`, Phase B carries a `noise_parity_failure` label.

**Phase C (`decomposition.csv` lines 2–16; `dynamics.csv` lines 2–601).**

- Strong `C2_full / C1_head_only` mean is `0.915649` (`0.854737–0.946240`, L12–L16), classified **`lift`** under `[0.99, 1.01]`.
- Strong `C2_full` vs. `C4_frozen_head` (`full / ols_start` `0.915658` vs. `frozen / ols_start` `0.916014`; `C2 / C4` `0.999574`, L12–L16) shows no material gap and does not establish head-gradient starvation (`dynamics.csv` epoch 20 L421..581: mean `disp_head_decay` `0.00671` vs. `disp_model_decay` `1.91332`; `attn_layer1/2_true_edge` identically `1.0`).
- `C3_g_only` degrades `noise` (`1.735487x` OLS-start, L2–L6) and `signal` (`1.238822x`, L7–L11) and has wide seed spread on `strong` (mean share `0.027480`, seed 2 L14 `-0.124975` to seed 1 L13 `0.306426`).

### Wave D: learnability curve (`learnability.csv`, `learnability-stages.csv`, `d-manifest.json`)

Wave D runs a separate nested-prefix generator (`scripts/diagnostics/d066_learnability.py`) with `B in {109, 218, 436}`, one common 500-row held-out set per `(condition, n_nuisance, regime, seed)`, and `n_nuisance in {29, 5}` disconnected nuisance nodes beyond CPI and NBR, giving total **`N in {31, 7}`**. Because both node count (`N = 31` or `7` vs. A′ `N = 30`) and master draws differ, **Wave D cells are not directly comparable to Wave A′ `N = 30`**.

| `B` | `n_nuisance` (`N`) | Strong lines (`iid` / `pers`) | Strong mean recoverable share [min, max] | Strong `Δ(B1→B2)` | Noise lines (`iid` / `pers`) | Noise mean `full / ols_start` [min, max] |
|---:|---:|---|---:|---:|---|---:|
| 109 | 29 (31) | L62..74 / L77..89 | 0.167214 [0.035705, 0.243871] | 0.551818 | L2..14 / L17..29 | 1.004810 [0.994726, 1.014233] |
| 218 | 29 (31) | L63..75 / L78..90 | 0.264195 [0.188825, 0.396682] | 0.516412 | L3..15 / L18..30 | 1.008689 [0.996572, 1.022375] |
| 436 | 29 (31) | L64..76 / L79..91 | 0.291714 [0.190180, 0.390926] | 0.494046 | L4..16 / L19..31 | 1.003752 [0.996391, 1.008321] |
| 109 | 5 (7) | L92..104 / L107..119 | 0.175606 [0.115278, 0.239696] | 0.534264 | L32..44 / L47..59 | 1.005945 [0.997987, 1.014811] |
| 218 | 5 (7) | L93..105 / L108..120 | 0.247248 [0.165154, 0.416958] | 0.526732 | L33..45 / L48..60 | 1.010509 [1.003711, 1.030739] |
| 436 | 5 (7) | L94..106 / L109..121 | 0.243914 [0.022530, 0.434442] | 0.598899 | L34..46 / L49..61 | 1.000157 [0.991078, 1.007789] |

- All strong cells have 5/5 positive oracle gaps, and all matched D noise means stay `<= 1.02`. Recovery increases from `B = 109` to `B = 218` at both node counts, continues rising at `B = 436` for `N = 31`, and plateaus/dips at `B = 436` for `N = 7` (seed 2 L100 `0.022530`, seed 3 L103 `0.150682`); ~71–76% of the oracle gap remains unrecovered at `B = 436`.
- **Disconnected nuisance invariance:** `iid` and `persistent_correlated` (`AR(1) rho = 0.9`, pairwise innovation correlation `0.3`) yield exact string-equal `mse_full` on all 60/60 matched pairs despite 60/60 distinct `fold_combined_sha256` hashes, because disconnected nuisance nodes cannot reach CPI under target-only loss. Wave D does not test correlated informative neighbours or attention competition.

### Wave E: exploratory conditional remedies (`remedies.csv`, `e-manifest.json`)

Wave E evaluates the two eligible remedies (`E1`, `E3`) on the matched A′ `N = 30` strong and noise folds (`remedies.csv` lines 2–25). Both are exploratory (selected using these same seeds and held-out rows) and **both are rejected for noise parity failure (`> 1.02`)**:

| Remedy | Strong lines | Strong mean share (diff vs. full `0.097835`) | Noise lines | Noise mean `remedy / ols_start` [min, max] | Verdict |
|---|---|---:|---|---:|---|
| `E1` (`decoder_out` init std `1e-3`) | L12, 14, 16, 18, 20 | `0.113234` (`+0.015399`; 3/5 seeds negative: L12, L14, L20; L18 `+0.116873`) | L2, 4, 6, 8, 10 | `1.055619` [1.014917, 1.116221] | `rejected_noise_parity_failure` |
| `E3` (train-only ridge on `[h0 \|\| h2]`) | L13, 15, 17, 19, 21 | `0.221784` (`+0.123949`; 5/5 seeds positive: L19 `+0.021713` to L15 `+0.211907`) | L3, 5, 7, 9, 11 | `1.235741` [1.167867, 1.308915] | `rejected_noise_parity_failure` |

Unrun remedies (`remedies.csv` lines 22–25): `E2` (no material full-vs-frozen-head gap in B+C), `E4` (no auxiliary targets defined), `E5` (single incoming edge softmax normalizes to `1.0`), `E6` (planted origin value already inside production `CausalTCN` receptive field).

## Commands and code paths

Scripts under `scripts/diagnostics/`:

- `scripts/diagnostics/d066_synthetic.py` — frozen synthetic generator and archival Phase A runner (requires `--run-historical-reproduction`; refuses to overwrite `reproduction.csv` without `--overwrite`).
- `scripts/diagnostics/d066_paired.py` and `scripts/diagnostics/d066_paired_launch.py` — Wave A′ runner and host stdlib launcher.
- `scripts/diagnostics/d066_leakdown.py` and `scripts/diagnostics/d066_bc_launch.py` — Wave B+C runner and host stdlib launcher.
- `scripts/diagnostics/d066_learnability.py` and `scripts/diagnostics/d066_d_launch.py` — Wave D generator/runner and host stdlib launcher.
- `scripts/diagnostics/d066_remedies.py` and `scripts/diagnostics/d066_e_launch.py` — Wave E runner and host stdlib launcher.

Run the synthetic diagnostic unit tests inside the pinned read-only container image:

```bash
docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" -w /work \
    abacus-v5-contract-check python -B -m unittest \
    tests.tooling.test_d066_leakdown \
    tests.tooling.test_d066_leakdown_bc \
    tests.tooling.test_d066_learnability \
    tests.tooling.test_d066_remedies \
    tests.tooling.test_d066_published -v
```

Inspect host launcher provenance without executing fits (`--plan-file` and `--approved-receipt` point to external operator-supplied files outside the repository):

```bash
python3.12 scripts/diagnostics/d066_paired_launch.py --dry-run --plan-file <plan-path>
python3.12 scripts/diagnostics/d066_bc_launch.py --dry-run --plan-file <plan-path>
python3.12 scripts/diagnostics/d066_d_launch.py --dry-run --plan-file <plan-path> --approved-receipt <d-receipt-path>
python3.12 scripts/diagnostics/d066_e_launch.py --dry-run --plan-file <plan-path> --approved-receipt <e-receipt-path>
```

## Immutable manifest and output hashes

| File | Rows / keys | SHA-256 |
|---|---:|---|
| `manifest.json` | Phase A manifest | `f73b6918d0b7b2d86662f4ca96ed5cda6ad93c974060ae5ea425f47740980ed8` |
| `reproduction.csv` | 1 data row (L2) | `f14d99463d4cfbed6b6ae3600d2be4f29163aa093d70cf31c13d17b0c8715767` |
| `paired-manifest.json` | Wave A′ manifest | `d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f` |
| `paired.csv` | 15 data rows (L2–L16) | `1716e0f4352fc2cd97217a500024d550d8a4705552e62708ffcd50460ae69216` |
| `paired-predictions.npz` | 15 cells × 500 rows | `8f55a53ce26d4ad53e9d2882c2c407a9384c2ea7a0768771d6cc0f030f59a4a0` |
| `bc-manifest.json` | Wave B+C manifest | `cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a` |
| `stages.csv` | 200 data rows (L2–L201) | `e22280aaabc411855a8910637149b6b6cd0c4f13b3e350db2cb18e9c3299cb26` |
| `decomposition.csv` | 15 data rows (L2–L16) | `48aca3535d046b87b29752bd125e8bd5e068338eb26df913b6abb7aafb1eae9a` |
| `dynamics.csv` | 600 data rows (L2–L601) | `fa02f868a0cd0794339ce50b03572d6ec7ca83f292b6154c28e836f8cf9eb7d5` |
| `bc-predictions.npz` | ordered B+C forecasts | `73bdaf3c89a047af6b8c4bfb8f377fe95188cdd207451b25b12238208db1b404` |
| `d-manifest.json` | Wave D manifest | `bb2b8788671165852aed2b424e215a025020e96fd92a929fbdab37432384e631` |
| `learnability.csv` | 120 data rows (L2–L121) | `baa9ea5b2fcdc5a17fc8860beb8c0f1587a822d0c419de733404472d548d4d6a` |
| `learnability-stages.csv` | 2,400 data rows (L2–L2401) | `d0338ab96303129b92b9eccfc948abca52b81e248d28820007b1b3335058cc2b` |
| `d-predictions.npz` | 2,880 keys | `46ecf34cddc89a97f6ab17914525baa913333da6de83377fa2c4040e965e0d95` |
| `e-manifest.json` | Wave E manifest | `a59ea4e4a8d4befa52fb8ee0ee65d50307b9043a04eb97c5a27c830b5f2d6082` |
| `remedies.csv` | 24 rows (20 run, 4 unrun) | `26e0d5f2f2087d7923ef2bf6ee2c05b29758b626a6912d620a5155e0983058ec` |
| `e-predictions.npz` | 60 arrays × 500 rows | `4c791b39e81626c2f8171df3479ccbca02d3fe64d4606ea3f1421423cb0a5ab0` |

## Light architecture screen

A separate local screen of seven encoders and decoders on the same three folds and seeds 0–4 (`scripts/diagnostics/d066_light_stgnn.py`, `scripts/diagnostics/d066_light_synthetic.py`). It does not change `src/abacus_core/`. 420 fits, 2055.7 s, torch 2.8.0+cpu, Windows / Anaconda Python 3.12.11. In-harness V1 at `wd = 0.1` reproduces the Wave A′ V1 row within 0.0008 (strong 0.0971 vs 0.0978, mid −0.0119 vs −0.0125, noise 1.0338 vs 1.0334). The lock after the Part 2 gates is `readoutrecommendation.md`: `L1_lin3_rgat1`, `wd` not pinned, `L0` dropped. Validation sweeps `lr` over `{3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}` and trains with early stopping, 300 epochs maximum.

The screen's `make_fold(0, "noise")` fingerprint is `4bb4efdf915c141ca147e352c60bb28f8226f6399df540bb8ba0deb617f555c9`. `paired-manifest.json` records the pinned-image fingerprint `4dc9982eede9f6680ced950e48f2e51a5695ca44a9e458b2e8839082001d6712` at `fold_fingerprints.noise_seed0.combined`. Those two hashes are different environments. This amendment does not make them match.

`light-manifest.json` is the run record. Its `script_sha256` and `light_stgnn_sha256` are the pre-commit scripts that produced the CSVs (`9dd9e499…`, `b9c83f48…`). They match neither the LF nor the CRLF bytes of the committed scripts. The CSV byte hashes below match that manifest. `light-summary.md` and `readoutrecommendation.md` were amended after the run, so their manifest entries (`ace4f44c…` for the summary, which is the CRLF hash of the unamended file) are the run-time bytes, not the files in this commit. LF SHA-256 below normalises newlines to `\n`.

| File | Role | SHA-256 |
|---|---|---|
| `light-results.csv` | 420 per-seed rows, bytes as committed (CRLF, `text` disabled) | `5dfbc7a80281351b78b8191ed9e428c56097c8e74c168fd431d8fd7636e5ec31` |
| `light-mse.csv` | 84 per-cell rows, bytes as committed (CRLF) | `2980de564d8a1f82b2978cefc81e65db834993826e9ab2ba5d7b8f395f77f2bb` |
| `light-manifest.json` | run provenance, LF | `f2c3e535f7b9a99a4043c02972afdb577ff9ec4f5e410225165b6a85ee3adcaf` |
| `light-summary.md` | ranked table, amended, LF | `2cd0b1705e15b696596a60e0b0748429c917fc22af0148e0900d0a2ee18de306` |
| `readoutrecommendation.md` | lock after Part 2, LF | `7b9066bb80dc85439faaf7c0199f3024cbdf6fb0378171e46f09ff1076127450` |
| `scripts/diagnostics/d066_light_synthetic.py` | committed script, LF | `4e65866eb7d666714b6dbcc4353ceb2a8428c4824ee746c00026c102d9f11e7b` |
| `scripts/diagnostics/d066_light_stgnn.py` | committed model, LF | `8aa26051829788b4c98b86b08d9127e65f7a70ad3ffc3a4207df5915aa7d0951` |
| `scripts/diagnostics/d066_synthetic.py` | generator with optional lag, LF | `f4948cc090554bc54adf1fae5bf676550aa3de2e38b191f9e175d23316c4444c` |
| `scripts/diagnostics/d066_light_part2.py` | Part 2 runner, LF | `77a813b790c75418a8cda8e4f69fddf28d98455a1c1fd4c4e2e687b6ab8c127a` |
| `part2-lag-results.csv` | 270 lag-gate rows, LF | `ef8877faf9d3009ac1349dd1e53809532ba78e092b4878bde9879232f526036b` |
| `part2-lag-manifest.json` | lag-gate provenance, LF | `b21aaaeefbc5a781e21f5e3ebff8e510093dc3415c334aae90a0b59fa936b4d9` |
| `part2-budget-results.csv` | 60 budget-gate rows, LF | `ba40b3ecc60aca2fbe3fbc0e2fee79f21bddfd9a267ee06eebc67471c5088c3a` |
| `part2-budget-curves.csv` | 6,600 training-loss rows, LF | `c7ea036f878bd866ac511074b9d47bf95d023374176f30210ad2641545a4e129` |
| `part2-budget-manifest.json` | budget-gate provenance, LF | `a1cfc524e0518b9b125c9a79fa5cb50b0c397ba7fb1142a5cac6c4f1a1628e8a` |
