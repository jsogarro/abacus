# Light ST-GNN Synthetic Run — Interim v2 Lock

> **Status:** interim lock, not a registration. `L1_lin3_rgat1` is the working
> v2 architecture. Part 2 (a lagged-synthetic gate, then a training-budget
> gate) has not been run and can amend this lock. Nothing here is merged or
> registered.
>
> **Scope:** the 420-fit screen was produced locally on Windows / Anaconda
> Python 3.12.11. This copy is the published record on `diag/d066-leakdown`.
> The CSVs, summary, and run manifest are in this directory. The code is
> `scripts/diagnostics/d066_light_stgnn.py` and
> `scripts/diagnostics/d066_light_synthetic.py`. The tests are
> `tests/tooling/test_d066_light_stgnn.py` (fourteen tests: the variant
> contract plus the published-artifact checks). `src/abacus_core/` is unchanged.
> No run log was committed.

---

## 1. Interim lock

**Architecture.** `L1_lin3_rgat1`: lag-linear encoder, one R-GAT layer, linear
decoder. `wd` is not pinned.

**`L1` validation surface**, selected by the registered validation metric,
then frozen, then tested once:

| Knob | Values |
|---|---|
| `wd` | `{0.1, 1.0, 3.0}` |
| `lags` | `{3, 6, 12}` — maximum delays **2, 5, and 11**. `lags=L` is a causal kernel over delays `0 … L−1` |
| `hidden` | `{6, 8, 16}` |
| dropout | `{0.1, 0.0}` |
| `lr` | the registered learning-rate sweep |

**Pinned, and not reopened in validation:** one R-GAT layer, linear decoder,
`head_wd = 0.01`, `epochs = 20`. The pin is the paired trade-off in §1.3.
The budget gate in §9 can still hold the whole promotion. It is not a second
architecture sweep.

**`L0_raw_rgat1`:** provisionally dropped. No validation slot. Its zero
temporal context is inconsistent with a lag-based Granger graph and is
untested on real data. That is not a proof that `L0` is wrong. The lag gate
in §9 tests it.

**Dropped outright:** `L1_mlp`, `L2_lin3_rgat2`, `L1_nograph`, `V1_H8`.

### 1.1 The screen does not select `wd`

Wave E's `≤ 1.02` bar rejected `E1` (noise 1.0556). The v2 screen does not
select `wd`. The screen-time bars — absolute `≤ 1.02`, and the in-harness
`V1@0.1` ratio 1.0338 — are diagnostics. The final selection rule is the
registered validation metric. No cell is pre-committed to a `wd`.

### 1.2 Why `L1` at an unpinned `wd`

Means are the five seeds 0–4 in `light-mse.csv`. Recovery is
`(MSE_OLS − MSE_model) / (MSE_OLS − MSE_oracle)`.

`L1@0.1` versus `V1@0.1`: noise MSE 0.73745 versus 0.72185 (**+2.2%** MSE;
the noise ratios are 1.0599 versus 1.0338, a **+2.5%** ratio gap). That buys
mid MSE 1.63810 versus 1.91091 (**−14%**) and strong MSE 3.48634 versus
4.60428 (**−24%**). In recovery the gains are **+0.226 mid** and **+0.264
strong**, against a noise-ratio gap of **+0.026**. Per seed the mid and strong
gains are positive in 5/5. The noise-ratio gap is positive in 3/5 (mean
+0.0261, min −0.0314, max +0.1234).

`wd` is a signal/noise dial, so the screen does not set it. Inside `L1`,
strong recovery falls 0.3614 → 0.3331 → 0.2752 → 0.1327 across
`wd ∈ {0.1, 1, 3, 10}`, and the noise ratio falls 1.0599 → 1.0490 → 1.0309 →
1.0044. `V1`'s mid recovery is about 0 by `wd=3` (−0.0119 → −0.0063 → +0.0004
→ +0.0001). Its strong recovery is still 0.048 at `wd=3` and 0.006 at
`wd=10`.

The cross-`wd` pair is only that illustration. `L1_mlp@3` has noise MSE
0.70663, mid 1.75294, strong 4.19020, against `L1@0.1`. It changes the decoder
and `wd` together. It is not the reason the MLP is dropped.

### 1.3 Pinned contrasts, per seed at `wd=0.1`

Left minus right. Positive means the left cell is higher. For recovery, higher
is more signal. For the noise ratio, higher is noisier.

| Contrast | mid recovery | strong recovery | noise ratio |
|---|---|---|---|
| MLP − linear (`L1_mlp` − `L1`) | mean −0.0403, 1/5 positive, min −0.0871, max +0.0127 | mean −0.0799, **0/5 positive** (linear wins 5/5), min −0.1358, max −0.0577 | mean −0.0253, **4/5 negative** (MLP quieter), min −0.0592, max +0.0010 |
| 2-layer − 1-layer (`L2` − `L1`) | mean +0.0302, 3/5 positive, min −0.0663, max +0.0959 | mean +0.0552, **5/5 positive**, min +0.0389, max +0.0618 | mean +0.0409, **4/5 positive**, min −0.0050, max +0.1405 |
| `L1` − `L1_nograph` | mean +0.2146, 5/5 positive, min +0.0681, max +0.2806 | mean +0.3615, 5/5 positive | mean +0.0602, 4/5 positive |

The MLP is dropped because, at matched `wd=0.1`, the linear decoder wins
strong in 5/5. The second R-GAT layer adds strong recovery in 5/5 and costs
noise in 4/5. The synthetic graph has a single `NBR→CPI` edge, so there is
no 2-hop path and the depth evidence is 1-hop only. One layer and the linear
decoder are pinned. Validation does not reopen them.

`L0@0.1` minus `L0@1` is positive on mid in 5/5 (mean +0.0214, min +0.0128,
max +0.0268). The old range-overlap test called those two cells inseparable.
Separability is the within-seed difference.

At matched `wd`, 15 of the 16 graph-bearing light cells (`L0`, `L1`, `L2`,
`L1_mlp` × four decays) are noisier than `V1`. The exception is `L1_mlp@10`.

### 1.4 What this screen does not show

The TCN underperforms `L1` under the frozen 20-step budget (`lr=3e-3`,
zero-initialised decoder). That is a package comparison, not a demonstration
that the TCN destroyed information. The budget gate in §9 confirms or
overturns it.

`g_test_abs` in `light-results.csv` is the mean of `|g|` over all 30 nodes.
Only CPI is predicted, so that mean is not the CPI decoder output. The
no-graph check in §4.4 uses this all-node figure. CPI-only `|g|` is not in
the published files. Part 2 logs it as `g_cpi_abs`.

---

## 2. What ran

| Field | Value |
|---|---|
| Fits | **420** = 7 variants × 4 `wd` × 3 kinds × 5 seeds |
| Wall time | **2055.7 s** (~34 min) |
| Environment | Python 3.12.11 (Anaconda, Windows), **torch 2.8.0+cpu**, numpy 2.0.2 |
| Variants | `L0_raw_rgat1`, `L1_lin3_rgat1`, `L2_lin3_rgat2`, `L1_mlp`, `L1_nograph`, `V1`, `V1_H8` |
| Grid | `body_wd ∈ {0.1, 1.0, 3.0, 10.0}`, `head_wd = 0.01`, `lr = 3e-3`, `epochs = 20` |
| Light dropout | `0.0` on every light variant. `V1` and `V1_H8` use `0.1` |
| Kinds | `noise` (coefficient 0), `signal` (1), `strong` (2) |

Published files in this directory: `light-results.csv` (420 per-seed rows),
`light-mse.csv` (84 cell means), `light-summary.md`, `light-manifest.json`.
`light-manifest.json` hashes the scripts that produced the run. Those hashes
do not match the committed files. The README lists both.

420 unique `(variant, wd, kind, seed)` rows. `recoverable_share` is null on
the 140 `noise` rows.

---

## 3. Trust

### 3.1 Harness reproduction

| Metric | In-harness V1@0.1 | Wave A′ recorded | Δ |
|---|---:|---:|---:|
| strong recoverable | 0.0971 | 0.0978 | **−0.0007** |
| mid recoverable | −0.0119 | −0.0125 | **+0.0006** |
| noise ratio | 1.0338 | 1.0334 | **+0.0004** |

The in-harness `V1` agrees with Wave A′ within 0.0008 on all three metrics.
That is why the screen can be compared with Wave A′. It does not make the
fold arrays byte-identical.

### 3.2 Fold fingerprint

`paired-manifest.json` stores the pinned-image fingerprint at
`fold_fingerprints.noise_seed0.combined` = `4dc9982e…`. The screen's own
`make_fold`, on the Windows environment that ran it, produced `4bb4efdf…`.
That value is what `light-results.csv` records. The gap is the environment.
This amendment does not close it, and it does not rewrite either hash.
`test_06_fold_fingerprint_parity` compares a live `make_fold(0, "noise")`
with `4dc9982e…`. That passes in the pinned image and fails on the Windows
environment that produced the screen.

### 3.3 Tests

The contract tests live in `tests/tooling/test_d066_light_stgnn.py`. No
`test-light-stgnn.log` was committed, and `light-manifest.json` does not
reference one. Re-run the file on the committed code; do not treat a missing
transcript as a passed run.

---

## 4. Results readout

The tables below are the screen. The `V1@0.1` bar (1.0338) and the absolute
`≤ 1.02` column are diagnostics (§1.1). They do not select the architecture
or `wd`.

### 4.1 Head-to-head at `wd = 0.1`

| Variant | mid rec | strong rec | noise ratio | excess vs 1.0338 | params |
|---|---:|---:|---:|---:|---:|
| `L0_raw_rgat1` | **0.3565** [0.214, 0.439] | 0.2823 [0.154, 0.343] | 1.0357 [1.005, 1.131] | +0.0019 | 199 |
| `L1_lin3_rgat1` | 0.2145 [0.068, 0.281] | 0.3614 [0.306, 0.392] | 1.0599 | +0.0261 | 481 |
| `L2_lin3_rgat2` | 0.2447 [0.002, 0.349] | **0.4167** [0.368, 0.452] | 1.1008 | +0.0670 | 793 |
| `L1_mlp` | 0.1742 | 0.2815 | 1.0346 | +0.0008 | 609 |
| `L1_nograph` | −0.0001 | −0.0001 | 0.9997 | −0.0341 | 481 |
| `V1` | −0.0119 [−0.072, 0.010] | 0.0971 [0.060, 0.164] | 1.0338 | 0 | 5,473 |
| `V1_H8` | 0.0005 | 0.0086 | 1.0008 | −0.0330 | 1,521 |

Every graph-bearing light variant beats `V1` on mid and on strong at this
decay. `L1_nograph` and `V1_H8` pass the diagnostic noise bar and recover
about nothing. The per-seed reading of the `L1` noise gap is in §1.2, not in
the excess column alone.

### 4.2 Cells that clear a diagnostic noise bar and still recover signal

Absolute noise ratio `≤ 1.02`:

| Cell | mid rec | strong rec | noise |
|---|---:|---:|---:|
| `L0@wd=10` | 0.1735 | 0.1331 | 1.0082 |
| `L1_mlp@wd=3` | 0.1212 | 0.1969 | 1.0131 |
| `L2@wd=10` | 0.0830 | 0.1192 | 1.0058 |
| `L1_lin3_rgat1@wd=10` | 0.0823 | 0.1327 | 1.0044 |
| `L1_mlp@wd=10` | 0.0450 | 0.0741 | 0.9994 |

`L0@wd=1` (mid 0.3351, noise 1.0320) and `L0@wd=3` (mid 0.2914, noise 1.0246)
beat `V1` on mid and sit under the 1.0338 diagnostic. They do not clear
`≤ 1.02`. These cells are evidence about the dial. They are not candidates.
`L0` has no validation slot unless the lag gate adds one.

### 4.3 `L1_nograph` matches OLS

`L1_nograph` reproduces OLS across `wd` 0.1 through 10. On `signal` at
`wd=0.1`, its all-node mean `|g|` is 0.0011 against 0.0578 for `L1`. That
figure is the 30-node mean, not CPI-only `|g|`. The neighbour term is the
only planted signal, and it is reachable only through the graph. The check
confirms the graph channel on this generator. It does not answer Arm 4/5 on
real data.

---

## 5. Lag window

`y` depends on the neighbour at the origin step. A contemporaneous generator
cannot punish an encoder that ignores history.

`lags=L` reads delays `0 … L−1` (L steps ending at the origin).

| Variant | Encoder | Delays that reach the graph |
|---|---|---|
| `V1` | TCN, dilations (1, 2, 4, 8) | up to 24–31 steps |
| `L1_lin3_rgat1` | `LagLinearEncoder(lags=3)` | **0, 1, and 2** |
| `L0_raw_rgat1` | identity (`lags=1`) | **0 only** |

CPI's own history is in the AR head on every variant. The blind spot is other
nodes' history. `L0` cannot widen that window: identity fixes `lags=1` and
`H=6`. `L1`'s validation grid `{3, 6, 12}` covers maximum delays 2, 5, and
11, not 3, 6, and 12.

---

## 6. What the screen can support

1. In-harness `V1` matches Wave A′ within 0.0008.
2. At matched `wd=0.1`, the linear decoder beats the MLP on strong in 5/5.
   The MLP is quieter in 4/5. The linear decoder is the pin. The MLP is out.
3. A second R-GAT layer adds strong recovery in 5/5 and noise in 4/5, on a
   graph with no 2-hop path. One layer is the pin. `L2` is out.
4. The graph channel carries the planted signal (`L1` minus `L1_nograph`,
   5/5 on mid and strong).
5. Under the frozen 20-step budget, `L1` beats `V1` on mid and strong in 5/5.
   The TCN sentence stops there until the budget gate.
6. `wd` moves signal and noise together inside a variant. It is a validation
   knob, not a cell the screen pre-commits.

It cannot support a claim about real CPI, a real-data graph effect, a correct
lag window, byte-identical folds across the Windows run and the pinned image,
or a CPI-only reading of `g_test_abs`.

---

## 7. Validation surface

One model, `L1_lin3_rgat1`. The screen's light cells used dropout 0.0 and
`hidden=8`. Validation adds dropout 0.1 and the widths below. `hidden=8` is
the screened width. `6` and `16` were not screened on `L1`.

| Hyperparameter | Sweep | Fixed? |
|---|---|---|
| `wd` | `{0.1, 1.0, 3.0}` | no |
| `lags` | `{3, 6, 12}` (max delays 2, 5, 11) | no |
| `hidden` | `{6, 8, 16}` | no |
| dropout | `{0.1, 0.0}` | no |
| `lr` | registered sweep | no |
| R-GAT layers | 1 | yes |
| decoder | linear | yes |
| `head_wd` | 0.01 | yes |
| `epochs` | 20 | yes, unless §9 holds the promotion |

Selection uses the registered validation metric. Freeze, then test once.

`L1_nograph` is the Arm 5 control, not an architecture candidate. `V1_H8`
was the capacity control on this screen and is not carried forward.

---

## 8. What promotion will cost, after Part 2

Not in this amendment. When the lock survives Part 2, promotion is a
`src/abacus_core/model` change: move `LagLinearEncoder`, `LinearDecoder`,
`LightRGATStack`, and the factory; regenerate `data/derived-v5` into a fresh
output root; register a new freeze and a D/DU row; document every public name.

---

## 9. Part 2 — not run

These gates run after this interim lock. Either one can amend §1. Rule 3
dominates rule 1: if `L1` fails inside its window, the gate stops, including
when `L0` only ties it at zero.

### 9.1 Lagged neighbour

Change only the outcome term, to `coef * nbr[t−k]`, and point the oracle
neighbour column at the same lag. Leave `x[:, :, NBR, 0]` as the raw series.
`k=0` stays the current generator, so existing folds are unchanged in the
environment that built them. `k ∈ {1, 2, 6}`: delays 1 and 2 are inside
`L1`'s kernel, delay 6 is outside it.

Cells: `L0`, `L1`, `V1`. `wd ∈ {0.1, 1.0}`. Kinds: `noise`, `signal`,
`strong`. Seeds 0–4. 270 fits. Log `g_cpi_abs = mean(|g[:, CPI]|)`.

The **signal** kind decides. Its neighbour is iid, so a blind model cannot
ride `nbr[t]` onto `nbr[t−k]`. The strong kind is AR(1) with ρ = 0.9, and a
blind `L0` still correlates with the lagged neighbour at `0.9^k`. The noise
kind has coefficient 0 and decides nothing.

On the signal kind, per seed, recoverable share:

1. Add `L0` to validation only if it beats or ties `L1` at both `k=1` and
   `k=2`, in a majority of the five seeds at each. Its surface would be `wd`,
   dropout, and `lr`, with no `lags` or `hidden` knob.
2. Any other `L0` pattern, including a split across `k=1` and `k=2`, leaves
   `L0` dropped.
3. If `L1` loses its recovery at `k=1` or `k=2`, stop. The encoder failed
   inside its own window. Do not add `L0` on a tie, including a 0=0 tie.
4. `L1` recovering at `k=1` and `k=2` and failing at `k=6` is the window
   working. The lags grid does not change.
5. `L1` recovering at `k=6` on the signal kind stops the gate. Treat that as
   leakage or a bug.

### 9.2 Budget

`V1@0.1` and `L1@0.1`, seeds 0–4, all three kinds. Four runs: each model at
200 epochs with `lr=3e-3`, and each model at 20 epochs with `lr=3e-2`. 120
fits. Score the last epoch, and keep the epoch curve.

Screen baselines at 20 epochs and `lr=3e-3`: mid recovery 0.2145 versus
−0.0119, strong 0.3614 versus 0.0971.

Hold the light direction only if, on final weights, `V1` matches or beats
`L1` on mid or on strong in a majority of the five seeds. A smaller `L1`
lead confirms §1. A diverged `lr=3e-2` run is uninformative, not a hold. A
peak mid-curve that is gone by the last epoch is not a hold. The last-epoch
rule is the decision. The curve is the record of it.

---

## 10. Provenance already recorded

- Windows `make_fold` fingerprint `4bb4efdf…` versus pinned-image
  `4dc9982e…`, with in-harness `V1` inside 0.0008. Not reconciled.
- `light-manifest.json` keeps the hashes of the scripts and the summary as
  the run wrote them. The committed files differ. CSV byte hashes still match
  that manifest. See the README.
- `g_test_abs` is all-node. `g_cpi_abs` waits on Part 2.
- The budget comment is open until §9.2.

---

## 11. One-line answer

Interim v2 architecture: **`L1_lin3_rgat1`**, one R-GAT layer, linear
decoder, `wd` and the lag window chosen in validation. `L0` stays out unless
the lag gate adds it. The budget gate can still hold this promotion.
