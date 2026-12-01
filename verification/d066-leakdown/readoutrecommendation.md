# Light ST-GNN Synthetic Run — Readout & v2 Recommendation

> **Status:** readout and recommendation, not a decision. No variant has been
> selected and nothing has been promoted. This file exists so anyone
> implementing the downstream v2 probe has the full evidence, the full caveat
> set, and the exact validation specification in one place.
>
> **Scope:** the run was produced locally. This copy is the published record on
> `diag/d066-leakdown`. The CSVs, summary, and manifest are in this directory.
> The code is `scripts/diagnostics/d066_light_stgnn.py` and
> `scripts/diagnostics/d066_light_synthetic.py`; the contract tests are
> `tests/tooling/test_d066_light_stgnn.py`. `src/abacus_core/` is unchanged.
> `test-light-stgnn.log` was not committed: the tests passed before the sweep
> and were not re-run after it (§3.3). `light-manifest.json` hashes the local
> run scripts, not these path-adjusted copies.

---

## 1. Executive summary

The run is a **sound architecture screen**. One provenance gap is real
(unexplained fold-hash mismatch); the other is weaker than first reported (the
tests did pass, their record is missing).

1. **Harness is trustworthy.** In-harness V1 reproduces PR #246's recorded V1
   to **±0.0007** on all three metrics.
2. **The light family recovers more synthetic signal than V1**, at production
   decay, but the noise cost is **not uniform across the family** and must be
   read per variant, not as one number:

   | Variant | noise @ `wd=0.1` | excess vs bar |
   |---|---:|---:|
   | `L1_mlp` | 1.0346 | **+0.0008** |
   | `L0_raw_rgat1` | 1.0357 | **+0.0019** |
   | `L1_lin3_rgat1` | 1.0599 | **+0.0261** |
   | `L2_lin3_rgat2` | 1.1008 | **+0.0670** |

   The first two are inside seed noise and are not real failures. The primary
   `L1` (+0.026) and `L2` (+0.067) are materially larger and are **not**
   dismissible the same way. Separately, four cells retain real signal at an
   absolute `≤ 1.02` noise ratio, and `L0@1` / `L0@3` beat V1 on mid **and**
   clear the V1-relative bar (§4.5, §4.6).
3. **Two red herrings are dead:** decoder nonlinearity and R-GAT depth are
   irrelevant (inside seed noise). The **graph channel** is the only
   separable contributor. The **encoder** is directionally supported but not
   a controlled contrast (see §4.3 and §6).
4. **The decisive caveat:** the synthetic signal is **contemporaneous**, so
   the run structurally cannot punish a short lag window. The synthetic
   winner (`L0`) has **zero** temporal context into the graph. On real data
   this is a blind spot the synthetic task cannot see.

**Recommendation:** promote **`L1_lin3_rgat1` as primary** and **`L0_raw_rgat1`
as the aggressive twin** for a real-data v2 validation probe — never as "the
new architecture." Keep the **lag window** as a v2-validation decision, because
it is the one axis the synthetic run cannot be trusted on.

---

## 2. What ran

| Field | Value |
|---|---|
| Fits | **420** = 7 variants × 4 `wd` × 3 kinds × 5 seeds |
| Wall time | **2055.7 s** (~34 min) |
| Environment | Python 3.12.11, **torch 2.8.0+cpu** (the pinned version), numpy 2.0.2 |
| Variants | `L0_raw_rgat1`, `L1_lin3_rgat1`, `L2_lin3_rgat2`, `L1_mlp`, `L1_nograph`, `V1`, `V1_H8` |
| Grid | `body_wd ∈ {0.1, 1.0, 3.0, 10.0}`, `head_wd = 0.01`, `lr = 3e-3`, `epochs = 20` |
| Kinds | `noise` (COEF 0.0), `signal` (1.0), `strong` (2.0) |

**Artefacts** (all in `_lightrevisedNNdesign/`, hashes in `light-manifest.json`):

| File | Purpose |
|---|---|
| `light-results.csv` | 420 per-seed rows; complete record |
| `light-mse.csv` | 84 per-cell rows; raw MSE preserved for retrieval |
| `light-summary.md` | ranked table, reference rows, commentary |
| `light-manifest.json` | SHA-256 of script + CSVs + summary, grid, environment, bar |
| `light_stgnn.py` / `test_light_stgnn.py` / `run_light_synthetic.py` | implementation |

CSV integrity verified: 420 unique `(variant, wd, kind, seed)` rows, no
duplicates, no missing seeds; `recoverable_share` is null on exactly the 140
`noise` rows (by design — recoverable is undefined when there is no oracle-OLS
gap).

---

## 3. Trust verdict

### 3.1 Harness reproduction — near-exact

| Metric | In-harness V1@0.1 | PR #246 recorded | Δ |
|---|---:|---:|---:|
| strong recoverable | 0.0971 | 0.0978 | **−0.0007** |
| mid recoverable | −0.0119 | −0.0125 | **+0.0006** |
| noise ratio | 1.0338 | 1.0334 | **+0.0004** |

This is a near-exact reproduction. It is the strongest evidence the run is
valid.

### 3.2 Gap 1 — fold fingerprint hash mismatches

The plan's Step 2 test 6 skipped (per plan) because
`paired-manifest.json` has no `fold_combined_sha256` key. The recorded nested
hash and the freshly computed one differ:

- recorded `fold_fingerprints.noise_seed0.combined` = `4dc9982e…`
- current `make_fold` = `4bb4efdf…`

**Interpretation: suggests definitional, not data — but this is unproven.** A
±0.0007 reproduction on three metrics makes a data difference very unlikely:
if the folds differed materially, V1 could not land that close. But matching
V1 does **not** prove the arrays are byte-identical, and the recorded manifest
came from an uncommitted generator, so the hash definitions are not known to
be comparable.

**Action before any downstream decision:** explain the difference and record
the explanation. Do not treat the run as invalid — the reproduction is the
higher-quality evidence — but do not record the mismatch as resolved until the
hash definitions are reconciled.

### 3.3 Gap 2 — unit-test result was not in the manifest

The plan required the 11 contract tests at 100% pass (Step 4 item 1). They
**passed before the sweep**, and a transcript copy now exists at
`test-light-stgnn.log`. What was missing is the record: the log is **not**
referenced in `light-manifest.json`, and the tests were not re-run after the
sweep.

This is a weaker gap than "unverified harness" — the tests did pass. It is
still a provenance defect: a reader of the manifest cannot see that they ran.

**Action:** add the `test-light-stgnn.log` SHA-256 to `light-manifest.json`,
and re-run the tests once to confirm the committed code still passes. This is
a provenance requirement, not a formality.

---

## 4. Results readout

Bar: `V1@wd=0.1` noise ratio = **1.0338**. 21 of 28 cells pass.

### 4.1 The head-to-head at production decay (`wd = 0.1`)

| Variant | mid rec | strong rec | noise ratio | excess vs bar | filter | params | params/row |
|---|---:|---:|---:|---:|---|---:|---:|
| `L0_raw_rgat1` | **0.3565** [0.214, 0.439] | 0.2823 [0.154, 0.343] | 1.0357 [1.005, 1.131] | **+0.0019** | ❌ | 199 | 1.83 |
| `L1_lin3_rgat1` | 0.2145 [0.068, 0.281] | 0.3614 [0.306, 0.392] | 1.0599 | **+0.0261** | ❌ | 481 | 4.41 |
| `L2_lin3_rgat2` | 0.2447 [0.002, 0.349] | **0.4167** [0.368, 0.452] | 1.1008 | **+0.0670** | ❌ | 793 | 7.28 |
| `L1_mlp` | 0.1742 | 0.2815 | 1.0346 | **+0.0008** | ❌ | 609 | 5.59 |
| `L1_nograph` | −0.0001 | −0.0001 | 0.9997 | −0.0341 | ✅ | 481 | 4.41 |
| `V1` (incumbent) | −0.0119 [−0.072, 0.010] | 0.0971 [0.060, 0.164] | 1.0338 | 0.0000 | ✅ (the bar) | 5,473 | 50.21 |
| `V1_H8` | 0.0005 | 0.0086 | 1.0008 | −0.0330 | ✅ | 1,521 | 13.95 |

Two readings side by side:

- **On signal:** every graph-bearing light variant beats V1. `L0` leads mid
  (+0.37 over V1); `L2` leads strong (+0.32).
- **On noise:** every architecture that recovers signal is noisier than V1;
  every architecture that passes the noise bar (`L1_nograph`, `V1_H8`)
  recovers **nothing**. The size of the noise penalty differs sharply —
  `L0` and `L1_mlp` by under 0.002, `L1` by 0.026, `L2` by 0.067.

**At `wd = 0.1` there is no point that both beats V1 on signal and passes the
noise bar.** The frontier is real and the trade is steep. **It is not,
however, a global impossibility** — see §4.6: `L0@1` and `L0@3` do both.

### 4.2 The noise filter: a false cliff for `L0` and `L1_mlp`, real for `L1` and `L2`

The excess over the bar is **not one number**:

| Variant | Excess | Read |
|---|---:|---|
| `L1_mlp` | +0.0008 | Inside seed noise — not a failure |
| `L0_raw_rgat1` | +0.0019 | Inside seed noise — not a failure |
| `L1_lin3_rgat1` | +0.0261 | **Material** — ~13× larger than `L0`'s |
| `L2_lin3_rgat2` | +0.0670 | **Material** — ~35× larger |

For **`L0`**, the argument is strong: it "fails" by **0.0019** against a seed
spread of ~0.05–0.13, while its mid win over V1 (+0.37) is separated by
**0.20 with no range overlap**. A discrete pass/fail at 1.0338 is passing
judgment on the fifth decimal of a quantity measured to the second, and the
filter would reject a real signal gain on a difference that is itself
statistical noise. **The same defence does not extend to `L1` or `L2`** — a
0.026 or 0.067 excess is a genuine noise cost and must be stated as one.

So: do not let the ❌ column alone drive the decision, but do not treat all
four ❌ cells as equivalent either. Two are rounding; two are real.

### 4.3 Attribution deltas at `wd = 0.1` (the only single-variable contrasts)

| Contrast | Δ mid rec | Separable from seed noise? |
|---|---:|---|
| `L1_mlp` − `L1_lin3_rgat1` (decoder class) | −0.0403 | **No** — ranges overlap |
| `L1_lin3_rgat1` − `L1_nograph` (graph) | **+0.2146** | **Yes** |
| `L1_lin3_rgat1` − `L2_lin3_rgat2` (R-GAT depth) | −0.0302 | **No** — ranges overlap |

- **The graph is the only separable contributor.** The entire learned signal
  travels through the R-GAT channel.
- **Decoder nonlinearity does not matter.** The MLP is not the binding
  constraint; PR #246's `23% → 10%` MLP squeeze is not where signal dies.
- **R-GAT depth does not matter.** One layer suffices.

**Not a controlled contrast: `L0` vs `L1`.** This pair changes **both** the
lag window and the hidden width (`L0` is identity, `H=6`; `L1` is `lags=3`,
`H=8`), and their seed ranges overlap on mid and strong. The evidence that the
TCN encoder is lossy is **directional** — V1's mid recoverable is negative
while every light variant's is positive, a gap far larger than any seed spread
— but it is a **package** contrast against V1, not a clean encoder ablation.
No cell in this run isolates the encoder alone.

### 4.4 `L1_nograph ≡ OLS` — expected and diagnostic

`L1_nograph` reproduces OLS to four decimals at **every** `wd` (0.1 through
10), and its decoder output is **~53× smaller** than the same architecture
with the graph at `wd=0.1` on `signal` (`g_test_abs` **0.0011** vs **0.0578**).

This is not a bug. The synthetic signal is the **neighbour term**, reachable
only through the graph. Without the graph the decoder has nothing to learn
beyond the AR head, which is already OLS-equivalent. It is a *consistency
check*, not a discovery — and it is the cleanest confirmation that the graph
channel is doing the only real work on this generator.

### 4.5 Weight decay is monotone and blunt

Higher `wd` kills noise **and** signal together, in every variant. V1 itself
collapses to OLS by `wd = 3` (mid −0.0119 → −0.0063 → +0.0004 → +0.0001).

**There is no weight decay that keeps the signal without the noise.** `wd`
acts on `g`, which bundles signal and noise inseparably. The only place to
separate them is **upstream** — graph sparsity or aggregation — not downstream
in the decay.

**Several cells, not one, combine real signal recovery with an absolute
`≤ 1.02` noise ratio:**

| Cell | mid rec | strong rec | noise |
|---|---:|---:|---:|
| `L0@wd=10` | **0.1735** | 0.1331 | 1.0082 |
| `L1_mlp@wd=3` | 0.1212 | **0.1969** | 1.0131 |
| `L2@wd=10` | 0.0830 | 0.1192 | 1.0058 |
| `L1_lin3_rgat1@wd=10` | 0.0823 | 0.1327 | 1.0044 |

(`L1_nograph` and `V1_H8` also pass the absolute bar at every `wd`, but
recover ≈0 — they are not signal-bearing.)

So the frontier **does** retain reduced signal at acceptable noise — it is
steep, not impassable. But the retained signal is roughly **half** its
`wd = 0.1` value at best (`L0` 0.3565 → 0.1735), and the ordering of cells
changes with `wd`, which is why `wd` must be pinned rather than tuned on the
synthetic result.

### 4.6 The V1-relative bar is not a global veto

Two cells beat V1 on mid **and** clear the V1-relative filter, contradicting a
reading of §4.1 that "nothing does both":

| Cell | mid rec | noise | vs bar |
|---|---:|---:|---|
| `L0@wd=1` | **0.3351** | 1.0320 | ✅ (−0.0018) |
| `L0@wd=3` | 0.2914 | 1.0246 | ✅ (−0.0092) |

Both are well above V1's −0.0119 mid and both sit below the 1.0338 bar. The
§4.1 statement holds **at `wd = 0.1` only**; at higher decay `L0` clears both
criteria. This is a further reason the 0.0019 "failure" at `wd = 0.1` should
not be treated as disqualifying — the same architecture passes cleanly one
step away.

---

## 5. The temporal blind spot — the correction that must be absorbed

### 5.1 What it is

The synthetic generator makes `y` a function of CPI's own features **plus a
current-month neighbour term**, and the oracle regresses on
`[1, f_own, f_nbr]`. The signal is therefore **contemporaneous
cross-section**.

The lag window is how many months of each node's history enter the graph:

| Variant | Encoder | Lag window into the graph |
|---|---|---|
| `V1` | TCN, dilations (1,2,4,8) | **24–31 months** |
| `L1_lin3_rgat1` | `LagLinearEncoder(lags=3)` | **3 months** |
| `L0_raw_rgat1` | identity (`lags=1`) | **0 months (current month only)** |

CPI's **own** history is safe in every variant — the AR head carries
`d0,d1,d2, c6/c12, sd12, Fourier`. The blind spot is exclusively the
**cross-series channel**: other nodes' histories reaching CPI through the
graph.

### 5.2 Why the synthetic run cannot see it

The synthetic task has **no lagged signal to hide**. A generator whose truth
is contemporaneous cannot punish an architecture that ignores history. So:

- "The encoder is the bottleneck" is **half true**: the TCN is lossy (PR #246
  confirmed), but replacing it with 1–3 lags trades encoder loss for a **lag
  blind spot** the generator is structurally incapable of detecting.
- `L0`'s synthetic win is therefore **partly an artefact** of the generator,
  not evidence that zero temporal context is right for real CPI.

On real data, cross-series transmission is lagged (energy → CPI, rates →
activity, over 6–12 months). A 3-month window — let alone zero — may be far
too short.

### 5.3 Why L0 cannot be fixed on this axis

`L0`'s identity encoder **freezes `lags=1` and `H=6`** — there is no lag knob
and no width knob. The levers it does have are `dropout` (swept `{0.1, 0.0}`),
`lr` (tuned as v1 did) and `wd` (pinned at 0.1). **None of those three touches
the temporal channel.** Dropping out attention weights, re-scaling the step
size, or shrinking `g` toward zero cannot give the graph access to a month it
never receives.

So the statement is not "nothing in `L0` is tunable" — it is that **nothing
tunable in `L0` can widen the lag window.** **Selecting `L0` means committing
to zero temporal context with no validation lever on it.**

Only `L1` (or a mid-lag variant) can have its lag window swept in validation.
This is a decisive, concrete reason `L1` is the primary candidate.

---

## 6. What the synthetic run can and cannot support

**Can support (portable):**

1. The harness is sound (V1 ±0.0007).
2. Decoder nonlinearity is irrelevant — drop it from v2.
3. R-GAT depth is irrelevant — pin one layer in v2.
4. The TCN is a bottleneck — replacing it is justified **directionally**
   (V1's mid recoverable is negative; every light variant's is positive, a gap
   far larger than any seed spread). This is a **package** contrast against
   V1, not a controlled encoder ablation: `L0` vs `L1` changes lags **and**
   width, and their seed ranges overlap on mid and strong.
5. The light family recovers more synthetic signal than V1 at `wd = 0.1` — but
   the noise cost is **per-variant, not uniform**: `L1_mlp` +0.0008,
   `L0` +0.0019, `L1` +0.0261, `L2` +0.0670. Do not describe the family as
   "roughly equal noise."
6. Several cells retain real signal at an absolute `≤ 1.02` noise ratio
   (`L0@10`, `L1_mlp@3`, `L2@10`, `L1@10`), and `L0@1` / `L0@3` beat V1 on mid
   **and** clear the V1-relative bar (§4.5, §4.6).

**Cannot support (must not be claimed):**

1. That the light model forecasts **real CPI** better. `B = 109`, synthetic
   generator, known oracle.
2. That `dropout = 0.0` is safe on real data. No single-variable dropout
   evidence exists; real data has a generalization gap synthetic lacks.
3. That the **graph** adds value on real data. The generator puts the signal
   in the neighbour channel by construction, so the graph is guaranteed to
   matter here. Real-data graph value is the **Arm 4/5** question, answered
   separately.
4. That any specific lag window is correct. The generator is contemporaneous;
   the window is the least trustworthy axis.
5. That `L0` is better than `L1` on real data. `L0`'s edge is partly an
   artefact.
6. That the fold arrays are **byte-identical** to PR #246's. V1 reproduces to
   ±0.0007, which makes a material data difference very unlikely, but the hash
   mismatch is unexplained and the recorded manifest came from an uncommitted
   generator.
7. That the 11 contract tests were re-run **after** the sweep. They passed
   before it; the transcript exists at `test-light-stgnn.log` but is not
   referenced in `light-manifest.json`.

---

## 7. Recommendation — the v2 "chisel" probe

### 7.1 Candidates: trim seven → two (plus the incumbent)

| Role | Variant | Params | Position |
|---|---|---|---|
| Reference | `V1` | 5,473 | incumbent; v2 must beat it |
| **Primary** | `L1_lin3_rgat1` | 481 | conservative; retains a minimal temporal channel |
| **Aggressive** | `L0_raw_rgat1` | 199 | synthetic-optimal; temporally blind |

Dropped and why:

- `L2_lin3_rgat2` — depth is a settled red herring **and** it carries the
  largest noise penalty of the family (+0.0670). Its mid/strong point
  estimates are higher than `L1`'s, but the mid gap (−0.0302) is inside seed
  noise and the ranges overlap heavily ([0.002, 0.349] vs [0.068, 0.281]).
  L1 therefore dominates it on the two settled axes (noise, capacity) while
  the signal difference is a coin flip. **If you want it settled on real
  data, carry L2 as an optional third candidate** — depth is the cheapest knob
  to sweep, and this run cannot exclude a small real advantage on `strong`.
- `L1_mlp` — decoder nonlinearity is a settled red herring, **and** it is
  dominated: worse on both mid (0.1742 vs 0.2145) and strong (0.2815 vs
  0.3614) than `L1`, with +128 params, and its only gain (noise +0.0008 vs
  +0.0261) is inside the seed spread.
- `L1_nograph` — no-graph control; belongs to the **Arm 5** rerun, not the
  architecture probe.
- `V1_H8` — capacity control; served its purpose in the synthetic run, not
  needed in v2.

### 7.2 Optional addition: a mid-lag variant

Add one light variant with `lags ∈ {6, 12}`. The synthetic run cannot see
lagged transmission; this is the only new knob, and it exists precisely so v2
validation can discover that real CPI needs more than 3 months of neighbour
history. Without it, you will not know until the test run — too late.

### 7.3 What "all else equal as v1" actually requires

| Axis | Decision | Reason |
|---|---|---|
| `wd` | **Pin 0.1** (production value, D-064) | The `L0`/`L1_mlp` noise excess (0.002) is inside seed noise, and `L0@1`/`L0@3` beat V1 **and** clear the bar. But `L1`'s excess is +0.026 and `L2`'s +0.067 — carry that noise cost knowingly. No `wd` change is justified from synthetic evidence |
| dropout | **0.1 for the head-to-head** (ablate 0.0 inside v2 if desired) | v1 runs 0.1; keep the regularization axis equal; real data has a generalization gap |
| `lr` | **Tuned in validation** | v1 tuned lr (D-051); v2 must, too |
| validation | **Re-run fully** | v2 is a new model; it needs its own hyperparameter selection |
| Arm 4/5 | **Re-run for v2** | Same logic as v1 — this is the graph-value answer, separate from the architecture probe |

**Do not re-sweep in v2:** R-GAT depth (pin 1), decoder class (pin linear),
`head_wd = 0.01`, `epochs = 20`. The synthetic run settled these.

---

## 8. v2 validation — exactly what must be tuned

This is the hyperparameter surface for the v2 validation run, **per variant**.
Selection happens on validation, before freeze, never on test — the same
protocol v1 used (D-051: "only lr, width, dropout and λ are tuned").

### 8.1 `L1_lin3_rgat1` (primary) — four tunables

| Hyperparameter | Values to sweep | Note |
|---|---|---|
| **`lags`** (lag window) | **`{3, 6, 12}`** | **The blind-spot knob.** 3 is synthetic-tested; 6/12 untested. This is the sweep that matters most |
| **`hidden` (H)** | **`{6, 8, 16}`** | Width knob; 8 is synthetic-tested |
| **dropout** | **`{0.1, 0.0}`** | 0.1 recommended to match v1; 0.0 is synthetic-tested |
| **`lr`** | tuned as v1 did | v1 tuned lr; replicate the protocol |

**Fixed (do not tune):** `wd = 0.1`, `head_wd = 0.01`, `epochs = 20`,
1-layer R-GAT, linear decoder.

### 8.2 `L0_raw_rgat1` (aggressive) — effectively fixed

The identity encoder forces `lags = 1, H = 6`. Therefore:

| Hyperparameter | Value | Note |
|---|---|---|
| `lags` | **1 (fixed)** | identity; no knob |
| `hidden` | **6 (fixed)** | identity; no knob |
| dropout | `{0.1, 0.0}` | only architecture-adjacent lever |
| `lr` | tuned as v1 did | |
| `wd` | 0.1 (pinned) | |

**Consequence:** `L0` cannot be tuned on the temporal blind spot at all. If
you want any validation control over the lag window, `L1` (or a mid-lag
variant) **must** be in the candidate set. `L0` alone commits you to zero
temporal context with no way back.

### 8.3 Selection metric

Pick by the registered validation metric v1 used (MASE / the validation-run
headline), on the validation folds, for the architecture probe. Freeze the
winning configuration, then run test **once**. No test-set tuning.

---

## 9. Operational scope — what promotion costs

Promotion is a real `src/abacus_core/model` change, not a notebook-local
tweak:

1. **Move code into `src/abacus_core/model/`.** `LagLinearEncoder`,
   `LinearDecoder`, `LightRGATStack`, `build_light_stgnn` move from
   `_lightrevisedNNdesign/light_stgnn.py`. Notebooks call functions; they do
   not define them (repo rule).
2. **Top-level `src` edit stales every `data/derived-v5/*.manifest.json`** →
   fresh `materialize --output-root`, never a hand-patched hash.
3. **Registration:** new freeze (`freeze_id` suffixed `-v2`), a D/DU row
   disclosing the architecture change and the synthetic evidence, and the
   prereg snapshot discipline.
4. **Docs + tests + gitignore:** `docs/module-reference.md` for every public
   name, unit tests, `.gitignore` negations (deny-all `*`), and the full
   pre-push gate (`reviewing-code`, `documenting-code`, `finding-dead-code`).

---

## 10. Artifact & provenance checklist (before any downstream work)

- [ ] Explain the **fingerprint hash mismatch** (definitional vs data) and
      record the reconciliation. A ±0.0007 reproduction argues definitional but
      does not prove it — do not mark resolved until the hash definitions are
      compared.
- [ ] Re-run `test_light_stgnn.py` once on the committed code and record the
      result. The pre-sweep transcript exists at `test-light-stgnn.log`; what
      is missing is a run **after** the sweep and a manifest reference.
- [ ] Append the `test-light-stgnn.log` SHA-256 to `light-manifest.json` so a
      reader can see the tests ran.
- [ ] Confirm `light-manifest.json` hashes still match the three CSVs and the
      summary after any re-run.
- [ ] Record the **decision of record** (which variant, if any, is promoted)
      in the plan, with the owner's explicit confirmation — not in this readout.
- [ ] When promotion happens, capture the v2 freeze id, the D/DU row id, the
      new manifest digests, and the validation selection in one place so the
      v2 run is reproducible from the same evidence this file provides.

---

## 11. Downstream sequence (suggested)

1. Close the two provenance gaps (§3.2, §3.3).
2. Owner confirms promotion of `L1` (primary) + `L0` (aggressive) + optional
   mid-lag variant.
3. Implement in `src/abacus_core/model/`, regenerate manifests, register
   freeze + D row.
4. **v2 validation:** sweep §8 surfaces; select; freeze.
5. **v2 test:** run once.
6. **v2 Arm 4/5 rerun:** answer the graph-value question for v2, mirroring
   the v1 Arm 4/5 logic.

---

## 12. One-line answer

Promote **`L1_lin3_rgat1`** (with `L0_raw_rgat1` as the aggressive twin) as
the v2 chisel — a real-data probe, never a settled claim — and keep the
**lag window** as a v2-validation decision, because it is the one axis this
synthetic run is structurally incapable of measuring.
