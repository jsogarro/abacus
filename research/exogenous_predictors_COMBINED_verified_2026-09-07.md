**PART A · FINAL-CUT PROPOSAL CHANGES (REDLINE)**

Each entry: **why necessary · why this approach · why not bloat · Maps to.**

---

**A-1 · TARGET TRANSFORMATION — STANDALONE CONFIRMATION**

**Change.** The forecast target is **Δlog of NSA headline CPI (CPIAUCNS), never YoY, never SA.** At horizon h the target object is the **annualized forward cumulative h-month log change**:

$${\pi }_{t→t+h}^{h}  =  \frac{1200}{h}\left[{\ln ln\ {P}_{t+h}\ -\ln ln\ {P}_{t}\ }\right], h∈\left\{{12}\right\}$$

At h=1 this reduces exactly to annualized monthly Δlog. Forecasts are produced **direct** (one model per horizon), never iterated. Evaluation is on this object; any YoY figure shown in the report is a derived presentation of it.

**Why necessary.** (i) NSA eliminates the seasonal-factor look-ahead — BLS re-estimates SA factors over the prior five years each January, so the "final" SA value for month t embeds future data, while the NSA index is never revised. (ii) NSA eliminates the two-sided-filter bias in the Granger network: X-13 is a symmetric filter that distorts estimated dynamic cross-correlation and can induce or destroy apparent Granger causality (Sims 1974; Wallis 1974; Ghysels & Perron 1993\) — mixing SA and NSA series is the worst configuration, as it introduces an artificial phase shift the screen reads as lead–lag. (iii) The cumulative specification is the literature standard at h\>1 and is the only tractable object at h=12; the single month h periods ahead is essentially noise.

**Why this approach over alternatives.** SA target \+ ALFRED first-release vintages would control the revision channel but not the filter-bias channel. Forecasting the single future month is unforecastable at medium horizons. Backward YoY is \~92% mechanically determined at short h and is not a forward object at all.

**Not bloat.** It is a two-line change to the target constructor. It *reduces* work: no SA vintage retrieval for the target, and at h=12 the deterministic seasonal cancels exactly, so the target needs no seasonal treatment at that horizon.

**Maps to:** Build Plan **Task 1.1.2a** (lock the CPI/macro target definition — this entry answers it definitively); Proposal **§3.4.3** (targets defined as growth rates); Proposal **§1.4** (Variables); Build Plan **Task 1.3.4**.

---

**A-2 · OWN-HISTORY MECHANISM (OPTION C) — STANDALONE CONFIRMATION**

**Change.** CPI's own history enters through **three** paths:

CPI history ──► TCN(shared) ──► h⁰\_CPI ──┬──► R-GAT ×2 ──► h²\_CPI ──┐

                                          │                          ├─► concat ─► MLP ─► g(·)

                                          └────────  skip  ──────────┘

predictors  ──► TCN(shared) ──► h⁰\_j   ──► R-GAT ×2

π̂^h\_{t→t+h}  \=  AR/decomposition head (explicit, linear)  \+  g( \[h⁰\_CPI ‖ h²\_CPI\] )

1. **Graph-node path** — preserves in-edge attention for RQ3.

2. **Skip connection** — bypasses message passing so the AR signal is not diluted by neighbour aggregation before reaching the decoder.

3. **Explicit linear AR head** (specification in A-4).

Initialise the AR head at the fold's in-sample OLS solution; apply **lower weight decay to the AR head than to g(·)** so the linear component is the default and the graph must earn its contribution.

**Why necessary.** Without the skip, the strongest available predictor — inflation persistence — is smoothed through message passing before it reaches the decoder. This is the documented failure mode of naive ST-GNNs on persistent series. With the skip and AR head, the model can degenerate to a linear AR (g→0) if the graph is uninformative, which guarantees it cannot be badly beaten by the AR benchmark by construction.

**Why this approach.** Option A (ordinary node only) dilutes. Option B (excluded from graph) forfeits RQ3. Option C is the hybrid structure validated by the M4 winner (Smyl 2020\) and matches the econometric decomposition the cited ML literature supports: nonlinear methods add value *on top of* the linear component, not instead of it.

**Not bloat.** One skip tensor concatenation and one linear layer. In exchange it **sharpens the central ablation** — the no-graph arm becomes literally "zero out h²," and the delta is the clean marginal value of relational structure over persistence.

**Consequential and mandatory:** because the model now **nests** the AR/SARIMA benchmark, plain Diebold–Mariano is invalid (degenerate loss differential under the null; Clark & West 2006). See A-13.

**Maps to:** Proposal **§3.5.2** (ST-GNN architecture); Build Plan **Tasks 4.2.4, 4.2.5** (R-GAT, MLP decoder); Proposal **§1.6.1**.

---

**A-3 · TRAINING WINDOW, STUDY PERIOD, HORIZON, CADENCE**

**Change.** Window **120 months**. Study period **1990–2025** (gated, A-5). Horizons **h=6 primary, h=12 secondary, h=1 as the statistical-power arm**, h=3 optional. Cadence: **annual re-estimation, monthly forecast origins, monthly vintage slicing.** Purge: training origins t ∈ \[win\_start, win\_end − h\]. Embargo: 3 months. **n\_eff \= T\_oos/h reported alongside every significance statistic.**

**Why necessary.** 120 months roughly doubles Granger residual df (≈110 vs ≈50) and effective labels, which is what removes the statistical-power justification for a small node set. The horizon ladder resolves the tension in §2.2: h=6 balances hypothesis plausibility against n\_eff; h=1 is retained specifically because it is the only horizon with power to deliver a verdict. Annual re-estimation is forced by the GPU budget (Part B).

**Why this approach.** Monthly re-estimation is \~7× the compute for negligible information gain — policy institutions re-estimate annually and update data monthly, which is exactly this design. Expanding windows would contaminate the fold-comparability of the graph-stability diagnostic.

**Not bloat.** Window length is one config integer. The horizon ladder reuses the identical pipeline (Proposal §3.6.4 already specifies "the entire pipeline, edges, and baseline panel reused unchanged at each horizon").

**Maps to:** Proposal **§3.4.5** (sample and sampling procedures), **§3.6.4** (multi-horizon), **§3.8** (Setting — temporal span); Build Plan **Tasks 2.1.1–2.1.3, 6a.2.1**.

---

**A-4 · AR / DECOMPOSITION HEAD AND TCN RECEPTIVE FIELD — RE-DERIVED FOR h=6–12**

**Change.**

| Component | h \= 1–3 | h \= 6 | h \= 12 |
| :---- | :---- | :---- | :---- |
| AR head terms | 3 lags Δlog; 12m trailing mean; 12m trailing SD; core−headline trend gap | **π^6\_{t−6→t}; π^12\_{t−12→t} (the AO term); 12m trailing SD; 3 lags Δlog; Fourier-2** | **Same, Fourier optional** (seasonal cancels in the target) |
| TCN receptive field | 13–15 mo | **24–31 mo** (kernel 3, dilations {1,2,4,8}) | **24–31 mo**, cap 36 |
| Decomposition | 3-way {core, food, energy} | **Same**, forecast as cumulative h-month component changes | Same |
| Recombination | **Learned linear layer (3 params, optionally simplex-constrained), NOT hard-coded BLS weights** |  |  |

**Why necessary.** The v1 sizing was derived for h=1–3 and does not transfer. At medium horizons the relevant memory is longer and the AO term (trailing 12-month rate) becomes the single most informative scalar available — it is literally the benchmark being targeted. The 3-way partition correction is a mathematical necessity (§1.6). Learned weights solve the PIT problem, the annual-revision problem, and the log-aggregation approximation problem simultaneously.

**Why this approach.** Supplying the AO term and the trailing volatility directly — rather than hoping a 30-month TCN infers them from \~110 observations — is a large efficiency gain in a supervision-scarce regime and mirrors the UC-SV insight without building UC-SV. Learned recombination is *simpler* than sourcing PIT relative-importance tables.

**Not bloat.** Five scalars and one 3-parameter layer. The optional 4-way partition {shelter, all-less-food-shelter-energy, food, energy} is a single registered sensitivity, not a default.

**Maps to:** Proposal **§3.5.2**; Build Plan **Tasks 4.2.1** (TCN), **4.2.5** (decoder); new sub-task under Step 4.2 for the decomposition head.

---

**A-5 · VINTAGE-AVAILABILITY GATE AND THE MASKING RULE (SUPERSEDES FALLBACK-TO-LATEST)**

**Change.** At Task 1.1.4, programmatically retrieve **first-vintage date** for every candidate. Decision rule:

* Never-revised market prices (WTI, gasoline, gas, rates, breakevens, gold): use the observation series directly; **hash on first pull** so any later restatement is detected rather than silently absorbed.

* Revision-prone statistical releases with first-vintage **after** a fold's origin: **the feature is masked (absent) for that fold. Never substituted with latest-revision values.** Node presence logged per fold and reported with the graph diagnostics.

* **Study start is locked at max(1990, earliest date at which ≥80% of the candidate pool has vintage coverage).**

**Why necessary.** This supersedes the proposal's §3.4.1 rule that vintage-less series "fall back to latest-vintage values," which is a leakage channel for any revision-prone release. It is also the gate that determines whether the 120-month window is affordable at all (§2.1).

**Why this approach.** Masking is leakage-free, prior-free, and uses the masked-loss/staleness machinery already built at V1. Backfilling with latest values would import exactly the look-ahead the project exists to prevent.

**Not bloat.** It reuses existing masking infrastructure and *removes* a fallback branch.

**Maps to:** Proposal **§3.4.1** (macroeconomic data — directly amends the fallback rule); Build Plan **Tasks 1.1.4, 1.2.1, 1.2.3**.

---

**A-6 · EDGE CONSTRUCTION — COMPLETE REPLACEMENT OF §3.5.1 MACRO→MACRO PROCEDURE**

**Change.** Replace the specified ADF → BIC-lag → OLS Granger F → BH procedure with:

| Step | v1 / Proposal | v2 |
| :---- | :---- | :---- |
| Stationarity | ADF per fold, difference if nonstationary | **Toda–Yamamoto: levels VAR with p+1 lags, Wald-test first p only. No ADF, no differencing decision.** |
| Lag order | BIC-selected, max 6 | **Fixed p \= 6 ex ante, decoupled from h.** Sensitivity: p ∈ {3, 12}. BIC-then-report-F is invalid (p-value not uniform under the null when the lag was chosen on the same data ⇒ BH controls nothing). |
| Target of the test | Contemporaneous y\_t | **Horizon-matched: π^h\_{t→t+h}** |
| Controls | none | **Fourier-2 seasonal terms in every equation (uniform)** |
| Test statistic | OLS F | **HAC-robust Wald (Newey–West, lag ≥ h−1)** — mandatory; residuals are MA(h−1) by construction at h\>1 |
| Family | all ordered pairs | **all ordered pairs, minus construction-overlap pairs (A-9), minus CPI components (Route A)**; quarterly candidates in a separately-labelled sub-family |
| Multiplicity | BH q=0.05 | **BH q=0.05 primary; Benjamini–Yekutieli survivor counts reported as standing dependence sensitivity** |
| Structural arms | Granger / prior / union | **Granger / correlation-matched / rewired-matched / no-graph (§2.4)** |

**Why necessary.** Four of these are correctness fixes, not preferences: BIC-then-F invalidates BH; the OLS F over-rejects at h\>1; the contemporaneous target tests the wrong object; BH's dependence assumption is unverified for this family. The prior arm is withdrawn per Bar 1 and replaced by a compliant estimator arm.

**Why this approach.** Toda–Yamamoto is the only cointegration-robust procedure that requires **zero** pair-specific belief. Fixed-p is the only way to keep BH valid. HAC is the only way to keep the F-test honest. All are uniform rules.

**Not bloat — net simplification.** Removes the ADF step, removes the per-fold differencing branch, removes BIC lag search. Adds: one covariance estimator swap, four seasonal regressors, one extra lag, one flag list. **Fewer code paths than the original.**

**Maps to:** Proposal **§3.5.1** (edge construction — supersedes the macro→macro paragraph in full); Build Plan **Tasks 3.1.1, 3.1.2, 3.1.3, 3.4.1, 2.2.4**.

---

**A-7 · NODE SET — 30 CANDIDATES, MECHANICALLY PRUNED, NO HAND CURATION**

**Change.** Candidate pool \= **30 series** (Part C), assembled as the global union of everything named in this review, filtered *only* by mechanical criteria: ALFRED-native, adequate observation history, vintage availability (A-5), and NSA availability. **No literature-belief filter is applied.** If dev-sample diagnostics force a reduction, the reduction rule is mechanical and pre-registered, in this order: (1) vintage-unavailable for \>25% of folds, (2) NSA variant unavailable, (3) construction-overlap degree ≥ 3, (4) observation history \< 120 months at study start.

**Why necessary.** The 13–17 ceiling was conditional on assumptions you have overturned. Your own recomputed arithmetic — which I have verified and accept — shows BH power is not binding out to N=50 at p=6 and 120 months. The binding constraints become factor collinearity, attention identifiability and Occam.

**Why 30 and not 50\.** Three reasons, none of which is a belief about any individual series: (i) monthly U.S. macro panels are well approximated by \~8 factors (McCracken & Ng 2016; Stock & Watson's factor work), so beyond \~25–30 economically distinct series the marginal node is factor-redundant and message aggregation converges toward a noisy leading principal component; (ii) HAC-robust testing raises the true ΔR² requirement above your tabulated figures; (iii) Bar 2\.

**Not bloat.** 30 config-dictionary entries. The incremental person-hour cost over 15 is the quality-gate and NSA-variant verification pass, sized in Part B.

**Maps to:** Proposal **§3.4.1** (amends "approximately 30 to 50" to a specified 30 with a pre-registered pruning rule), **§3.4.5**; Build Plan **Tasks 1.1.1a, 1.1.4**.

---

**A-8 · SEASONALITY — NSA UNIFORM, FOURIER-2 DEFAULT, DUMMIES AS REGISTERED SENSITIVITY**

**Change.** NSA for the target and every predictor with a genuine NSA variant. Fourier-2 (4 terms) as a **uniform control in every Granger equation** and as node features on the CPI/decomposition head. **11 monthly dummies as a single pre-registered sensitivity arm on the development sample**, frozen before OOS. Documented SA exceptions (median/trimmed-mean/sticky CPI, TCU if no NSA variant) carry an explicit flag and Fourier controls in every equation involving them.

**Why necessary.** Your challenge \#5 was correct: resolving Fourier-vs-dummies by fiat was inconsistent with the discipline applied everywhere else, and energy seasonality (RVP blend switchover, January excise changes) has genuine step features two harmonics cannot represent. The 120-month window is what makes the dummy arm affordable (11 df of \~110, vs 11 of \~50 at 60 months).

**Why this approach.** Uniform Fourier controls in every equation avoids 30 per-series judgment calls — which would themselves be soft priors. One registered comparison resolves the specification question empirically.

**Not bloat.** Four regressors, uniform. One extra dev-sample run.

**Maps to:** Proposal **§3.4.1, §3.5.1**; Build Plan **Tasks 1.1.4, 1.3.4, 3.1.2**.

---

**A-9 · CONSTRUCTION-OVERLAP RULE (NEW — FORMALISES YOUR OWN ROUTE-B LOGIC)**

**Change.** A pair (X, Y) is flagged **construction-overlapping** iff one series is a definitional or mechanical input to the other's construction. Flagged **pairs** are excluded from the Granger test family; **both nodes are retained** in the graph and in message passing. The list is frozen at Task 1.1.4 and published in the appendix.

**Initial enumeration (verify at 1.1.4):**

| Pair | Basis |
| :---- | :---- |
| TCU ↔ INDPRO | TCU \= industrial production ÷ capacity index |
| T10Y3M ↔ GS10; T10Y3M ↔ TB3MS | T10Y3M \= GS10 − TB3MS by definition |
| CFNAI ↔ {INDPRO, UNRATE, PAYEMS, RSAFS, HOUST} | CFNAI is a principal component of \~85 series including these |
| PERMIT ↔ HOUST | Same Census survey; permits→starts is definitional sequencing |
| Median CPI ↔ Trimmed-mean CPI | Order statistics of the identical monthly component cross-section |
| Sticky-price CPI ↔ Median/Trimmed-mean | Weighted subset of the same component cross-section |
| AHETPI ↔ CES0500000003 | Nested CES employment aggregates |
| WTI ↔ Brent | Same physical commodity, arbitrage-linked |
| PALLFNFINDEXM ↔ PFOODINDEXM | Food index is a component of the all-commodity index |
| **UNRATE ↔ PAYEMS: NOT flagged** | Different surveys (CPS vs CES); the relationship is economic, not definitional |

**Why necessary.** This is your own Route-B argument, applied consistently: *"a Granger test between headline and its own component tests arithmetic, not an economic hypothesis, and will pass BH almost by mathematical necessity."* Reduced in force but identical in kind for construction-overlapping pairs. Without the rule, TCU→INDPRO and T10Y3M→GS10 become dominant attention hubs for trivial reasons and contaminate RQ3 exactly as you feared for the CPI components.

**Why this approach and not exclusion of the node.** Excluding the node would be a belief-based selection (Bar 1 violation). Excluding the *pair* removes only the arithmetic test while preserving every genuine economic test the node participates in.

**Not bloat.** A frozen list of \~15 pairs and one set-membership check inside the test loop.

**Maps to:** Proposal **§3.5.1**; Build Plan **Tasks 1.1.4, 3.1.2, 3.1.3**.

---

**A-10 · MULTI-OUTPUT vs CPI-ONLY — CO-PRIMARY A/B**

**Change.** Both arms run at every configuration; both reported; neither designated in advance. λ ∈ \[0.1, 0.3\] swept **jointly with N** on the development sample. **Auxiliary targets standardised per node by training-window SD before weighting.** Per-node auxiliary out-of-sample R² reported as a diagnostic. **CPI components are not auxiliary targets** (already supervised via the recombination path — §1.6).

**Why necessary.** Your negative-transfer argument is sound and the claim was unearned. The standardisation requirement is a correctness fix: unstandardised, the auxiliary loss is dominated by whichever node has the largest variance and λ is uninterpretable.

**Not bloat.** Mask-bit flip; the masked multi-task loss already supports both (Build Plan Task 4.3.1). Doubles run count — costed in Part B and within budget under annual re-estimation.

**Maps to:** Proposal **§3.5.2** (masked loss), **§3.6.5** (multi-task vs single-task contrast — this *is* the V1 instantiation of H2); Build Plan **Tasks 4.3.1, 6a.2.1, 6a.2.2**.

---

**A-11 · BENCHMARK PANEL**

**Change.** Mandatory: **seasonal naive / h-step random walk**, **Atkeson–Ohanian**, **gasoline–oil bridge regression**, **SARIMA**. Recommended-not-mandatory: **UC-SV**. All benchmarks receive the identical information set, identical folds, identical vintages, identical target object.

**Why necessary.** Beating SARIMA establishes nothing. AO is the canonical benchmark for the cumulative h-month object (§2.3) and is now the *central* comparison. The bridge is the h=1 examiner question. **The proposal's §3.6.3 as written compares the ST-GNN against "the random walk" only — this is a substantive amendment, not a clarification.**

**Why UC-SV is optional.** Your Occam argument holds: AO delivers UC-SV's operational content at medium horizons.

**Not bloat.** Three of the four mandatory items are ≤20 lines each.

**Maps to:** Proposal **§3.6.1** (baseline panel), **§3.6.3**; Build Plan **Tasks 5.1.1, 6a.2.4**.

---

**A-12 · METRICS**

**Change.** MASE denominator \= **h-step random walk on the target object** (at h=12, numerically identical to your settled seasonal naive). **Median-of-folds reported alongside mean.** Directional accuracy \= **sign of h-month inflation acceleration**, never sign of the YoY level change. **Ensemble-mean forecast metrics** primary (average seed predictions first, then compute error once), with per-seed dispersion reported. **n\_eff reported with every significance statistic.**

**Why necessary.** The proposal's §3.6.2 directional-accuracy definition ("hit rate on the sign of the year-over-year change") is degenerate — U.S. YoY headline inflation was negative in roughly 8 of \~300 months over 2000–2025, so a constant "positive" forecast scores \~97%. The ensemble-mean convention is the honest deployment object. n\_eff is the only defence against over-reading an h=12 result.

**Not bloat.** Metric definitions, not architecture.

**Maps to:** Proposal **§3.6.2**; Build Plan **Tasks 6b.1.1, 6b.1.2**.

---

**A-13 · INFERENCE**

**Change.** **Giacomini–White (2006) primary** (valid for nested models under a *fixed rolling* window — which this design uses); **Clark–West MSPE-adjusted** for the nested AR/SARIMA comparison; **DM+HLN retained only for genuinely non-nested comparisons.** **All HAC variance estimators use lag ≥ h−1.** Direction guard preserved.

**Why necessary.** The AR head makes the model nest the AR benchmark; under the null the loss differential is degenerate and DM is not asymptotically normal (Clark & West 2006). **The test specified in Proposal §3.6.3 is invalid for the architecture specified in §3.5.2.** The HAC lag requirement is a consequence of the horizon flip.

**Not bloat.** GW is already in the proposal's reference list and currently unused.

**Maps to:** Proposal **§3.6.3**; Build Plan **Task 6b.2.1**.

---

**A-14 · RELEASE CALENDAR, STRATIFICATION, DIAGNOSTICS**

**Change.** Frozen publication-lag table L\_s, forecast origin \= day after the CPI release for month t−1. New **CI Invariant 9**: at every origin, the last non-missing reference month for each series equals the frozen L\_s, independently confirmed by the vintage slice. **Stratification by *target* date primary, origin date secondary**; trimmed arm restated in target-date terms (§2.8). Fold-wise graph diagnostics per §1.7 plus BY survivor counts and node-presence counts.

**Maps to:** Proposal **§3.4.1, §3.4.3, §3.6.2**; Build Plan **Tasks 1.1.4, 1.3.0, 2.2.5, 6b.2.4**.

---

**A-15 · TRANSFORMATION HYGIENE (WTI / NON-POSITIVE PRICES)**

**Change.** Transformations apply to **monthly aggregates**, never daily values. Assert positivity of the monthly aggregate with a logged exception. If any monthly aggregate is ≤ 0, fall back to **arcsinh**. (April 2020 WTI monthly average ≈ $16.55 — positive, so log survives.)

**Maps to:** Proposal **§3.4.3**; Build Plan **Tasks 1.3.0, 1.3.4, 1.2.3**.

---

**PART B · IMPLICATIONS**

**B.1 Compute budget**

Run matrix under **annual re-estimation** (Scenario C, 1990–2025, 26 annual folds):

$$2 arms×3 N-values×2 horizons×4 graph arms×5 seeds×26 folds  =  6,240 fits$$

At \~30 s per fit (models are 4k–6k parameters on \~110 × 30 × F tensors; this is generous), **≈ 52 GPU-hours**, plus \~25 GPU-hours for development-sample tuning (λ × N × p × seasonal-spec sweep). **Total ≈ 75–85 GPU-hours against a 100–150 budget.** Comfortable.

**Monthly re-estimation would give 300+ fits per configuration ⇒ ≈ 620 GPU-hours. Over budget by 4×. This settles the cadence question on arithmetic, not preference.**

Reserve \~20 GPU-hours for the inevitable rerun cycle.

**Maps to:** Build Plan **Task 6a.0.1** (compute ledger — re-enumerate against this matrix before Week 7).

**B.2 Person-hours and critical path**

| Change | Δ person-hours | Critical path? |
| :---- | :---- | :---- |
| N: 15 → 30 config entries \+ quality gates | \+8–12 h | No |
| **NSA variant sourcing & verification for 30 series** | **\+12–16 h** | **No, but must complete before Task 1.2.1** |
| **ALFRED first-vintage verification \+ masking logic** | **\+8–12 h** | **YES — gates the window/study-period lock** |
| Toda–Yamamoto (replaces ADF branch) | **−2 to 0 h** (net neutral/negative) | No |
| HAC-robust Wald in Granger | \+2–3 h | No |
| BY sensitivity counts | \+1 h | No |
| Construction-overlap rule \+ frozen list | \+3–4 h | No |
| Decomposition head (3-way \+ learned recombination) | \+10–14 h | Adjacent to Task 4.2.4 |
| Correlation-matched ablation arm (Arm 2\) | \+6–8 h | No — pulls forward Tasks 3.3.1–3.3.2 |
| Cumulative-target constructor \+ MASE restatement | \+4–6 h | No |
| Extra benchmarks (AO, seasonal naive, bridge) | \+8–10 h | No |
| GW \+ Clark–West \+ HAC lag rule | \+6–8 h | No |
| Dual-arm (λ=0 / λ\>0) orchestration | \+4 h | No |
| Target-date stratification | \+2 h | No |
| **Total** | **≈ \+75–100 h of 1,200–1,500** |  |

**Roughly 6–8% of the person-hour envelope.** The R-GAT critical path (Build Plan Task 4.2.4) is **unchanged** — none of these touch the R-GAT implementation. The decomposition head is adjacent, not serial.

**The one genuine new critical-path item is the ALFRED first-vintage verification (A-5), because the study-period and window locks depend on its outcome. It must complete in Week 1–2, before Task 1.2.1 executes at scale.** If verification shows \<80% vintage coverage before \~2000, the 120-month window must be reconsidered and the whole node-count calculus shifts back toward my v1 range. **This is the single largest residual risk in the redesign and it is cheap to retire early.**

**B.3 Architecture cascade from the medium-term horizon**

| Element | h \= 1–3 sizing | h \= 6–12 sizing | Consequence |
| :---- | :---- | :---- | :---- |
| TCN receptive field | 13–15 mo, dilations {1,2,4} | **24–31 mo, dilations {1,2,4,8}** | \+1 layer ⇒ TCN params ≈ 2,300 → ≈ 3,100 at width 16 |
| Total shared params (width 16\) | ≈ 3,000 | **≈ 4,200–5,000** | Label ratio **worsens** \~40% |
| Hidden width | 16 or 32 | **16 default; 32 only if dev sample demonstrates it** | Direct consequence of the above |
| Effective labels/fold | 119 (h=1) | **114 (h=6) / 108 (h=12)** | Modest; direct multi-step with point labels loses h origins, not 2h |
| Fourier on target | required | **required at h=6; near-redundant at h=12** (seasonal cancels) | Free simplification at h=12 |
| AR head | 3 lags \+ 12m mean \+ 12m SD \+ trend gap | **π^6, π^12 (AO), 12m SD, 3 lags Δlog** | AO term becomes the dominant scalar |

**The deepened TCN worsening the label ratio is a real cascade and it argues in two directions at once:** toward the forecast-all arm (more supervision) and toward width 16 over 32 (fewer parameters). Both are already in the plan; note the reinforcement.

**B.4 Implications for predictor selection specifically**

1. **BH power stops being the binding constraint.** At 120 months and p=6, the marginal cost of N rises slowly (20th-edge requirement ≈ 17% at N=20 vs ≈ 20% at N=50 on your figures; add 2–5 pp for HAC). The ceiling is now set by factor collinearity, attention identifiability and Occam — **which is exactly your Bar-1-favourable conclusion, and I concede it.**

2. **Horizon-dependent reinstatements are material, not marginal.** Housing (HOUST, PERMIT, CSUSHPINSA), labour (UNRATE, PAYEMS, AHETPI, AWHMAN), MICH, SPF, M2 and PPI all move from "wrong horizon" to "plausibly correct horizon."

3. **The underlying-inflation block (median / trimmed-mean / sticky CPI) becomes the strongest *new* addition**, precisely because its documented predictive edge over core CPI for future headline is established at 12–36 months.

4. **CPI components exit the candidate pool entirely** (Route A). N is measured net of them.

5. **Quarterly candidates (ECI, ULC, SPF, NTRR) are a lower-power sub-family** and must be tested and reported as such.

6. **Node presence becomes time-varying** under the A-5 masking rule. This is honest and must be reported per fold, not hidden.

---

**PART C · FINAL CANDIDATE TABLE — 30 NODES, h \= 6–12 PRIMARY**

**Excluded by architecture (Route A — appear in the decomposition head, not here):** Core CPI CPILFENS, Food CPI CPIUFDNS, Energy CPI CPIENGNS; optional 4-way sensitivity adds Shelter CUUR0000SAH1 and CUUR0000SA0L12E†. **Target:** CPIAUCNS.

**Legend.** † \= ID/start/vintage requires programmatic verification at Task 1.1.4. **Seasonality column:** *Published-NSA* / *Published-SA-only* / *N-A (market price, no SA concept)* — and whether the series carries material deterministic seasonality. **Fourier column:** whether the series warrants Fourier-2 as a node feature (note: Fourier-2 enters *every* Granger equation as a uniform control regardless — see A-8, so this column governs node-feature representation only). Tiers are assessed **against the h=6–12 primary horizon**; horizon annotations flag where h=1–3 would differ. Short-form citations; full references Part E.

*Tables transcribed to text from the original embedded images on 2026-09-13 so they can be read, cited and diffed. `[ILLEGIBLE]` marks spans the images did not resolve; the author should restore those from the source document. Structured columns are complete for all rows; legible identifiers and sampled start dates were checked against FRED.*

### C.1 Identity and acquisition (columns 1 to 8)

| Name | Series index/ID | Source database | Free or paid | Point-in-time vintage availability | Native frequency | History start | Freq adj to monthly grid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **UNDERLYING INFLATION BLOCK** | | | | | | | |
| Cleveland Fed Median CPI | MEDCPIM158SFRBCLE | FRB Cleveland via FRED | Free | Yes ‡ | Monthly | 1983-01 | No |
| Cleveland Fed 16% Trimmed-Mean CPI | TRMMEANCPIM158SFRBCLE | FRB Cleveland via FRED | Free | Yes ‡ | Monthly | 1983-01 | No |
| Atlanta Fed Sticky-Price CPI | STICKCPIM157SFRBATL † | FRB Atlanta via FRED | Free | Yes ‡ | Monthly | 1967-02 | No |
| **PIPELINE / PRODUCER / IMPORTED** | | | | | | | |
| PPI, all commodities | PPIACO | BLS via FRED/ALFRED | Free | Yes | Monthly | 1913-01 | No |
| PPI, finished goods | WPSFD49207 | BLS via FRED/ALFRED | Free | Yes ‡ | Monthly | 1947-04 | No |
| PPI, intermediate/crude stage of processing | WPUID61 † / WPUID62 † | BLS via FRED/ALFRED | Free | Yes ‡ | Monthly | 1947-01 | No |
| Import Price Index, all commodities | IR | BLS via FRED/ALFRED | Free | Yes ‡ | Monthly | 1982-09 | No |
| **ENERGY / COMMODITIES** | | | | | | | |
| WTI crude oil spot | DCOILWTICO | EIA via FRED | Free | N-A (market price, no SA concept). Medium pull | Daily | 1986-01-02 | Yes |
| U.S. regular retail gasoline | GASREGW | EIA via FRED/ALFRED | Free | Minimal, weekly survey, essentially unrevised; treat as point-in-time | Weekly (Mon) | 1990-08-20 | Yes |
| Henry Hub natural gas spot | DHHNGSP | EIA via FRED | Free | N-A (market price) | Daily | 1997-01-07 | Yes |
| IMF global food commodity price | PFOODINDEXM | IMF via FRED | Free | Unknown/limited †, IMF revises, no confirmed formal vintage archive † | Monthly | 1992-01 | No |
| IMF all-commodity index (non-fuel + fuel) | PALLFNFINDEXM | IMF via FRED | Free | Unknown † | Monthly | 1992-01 | No |
| **LABOUR** | | | | | | | |
| Unemployment rate | UNRATENSA (SA: UNRATE) | BLS via FRED/ALFRED | Free | Yes | Monthly | 1948-01 | No |
| Total nonfarm payrolls | PAYNSA (SA: PAYEMS) | BLS via FRED/ALFRED | Free | Yes, benchmark + seasonal revisions, large | Monthly | 1939-01 | No |
| Average weekly hours, manufacturing | AWHMAN † (NSA variant †) | BLS via FRED/ALFRED | Free | Yes ‡ | Monthly | 1939-01 | No |
| Average hourly earnings, prod./nonsup. | AHETPI | BLS via FRED/ALFRED | Free | Yes | Monthly | 1964-01 | No |
| Initial unemployment claims | ICNSA (SA: ICSA) | DOL via FRED/ALFRED | Free | Yes | Weekly | 1967-01-07 | Yes |
| **ACTIVITY / DEMAND** | | | | | | | |
| Industrial production | IPB50001N † (SA: INDPRO) | FRB via FRED/ALFRED | Free | Yes, essential; annual + quinquennial benchmark revisions | Monthly | 1919-01 | No |
| Capacity utilization, total industry | TCU (NSA variant †) | FRB via FRED/ALFRED | Free | Yes | Monthly | 1967-01 | No |
| Retail & food services sales | RSAFSNA † (SA: RSAFS) | Census via FRED/ALFRED | Free | Yes | Monthly | 1992-01 | No |
| Personal income | PI † (NSA variant †) | BEA via FRED/ALFRED | Free | Yes | Monthly | 1959-01 | No |
| **HOUSING** | | | | | | | |
| Housing starts | HOUSTNSA (SA: HOUST) | Census/HUD via FRED/ALFRED | Free | Yes | Monthly | 1959-01 | No |
| Building permits | PERMITNSA (SA: PERMIT) | Census/HUD via FRED/ALFRED | Free | Yes | Monthly | 1960-01 | No |
| Case-Shiller U.S. national HPI | CSUSHPINSA | S&P CoreLogic via FRED/ALFRED | Free via FRED | Yes for FRED-distributed values | Monthly (3-mo moving avg) | 1987-01 | No |
| **RATES / MONEY / CREDIT** | | | | | | | |
| Effective federal funds rate | FEDFUNDS | FRB via FRED/ALFRED | Free | Yes | Monthly | 1954-07 | No |
| 10-year Treasury constant maturity | GS10 | FRB via FRED/ALFRED | Free | Yes (standard/revised transform) | Monthly | 1953-04 | No |
| M2 money stock | M2NS (SA: M2SL) | FRB via FRED/ALFRED | Free | Yes; definitional break May 2020, verify & encode as dated structure (§ [ILLEGIBLE].4) | Monthly | 1959-01 | No |
| Total consumer credit outstanding | TOTALSL † | FRB via FRED/ALFRED | Free | Yes ‡ | Monthly | 1943-01 | No |
| **EXPECTATIONS / CONDITIONS** | | | | | | | |
| U. Michigan 1-year expected inflation | MICH | U. Michigan via FRED/ALFRED | Free (aggregate) | Yes ‡ | Monthly (prelim mid-month, final month-end) | 1978-01 | No |
| Chicago Fed National Financial Conditions Index | NFCI | FRB Chicago via FRED/ALFRED | Free | Yes, though historical values shift as component inputs revise | Weekly | 1971-01-08 | Yes |


### C.2 Treatment, rationale and citation (columns 9 to 16)

Row order matches C.1. Section-header rows are repeated for alignment and carry no data.

| Name | Adjustment method + justification | Typical transformation | New infra beyond ALFRED | Seasonality status | Fourier-2 as node feature? | Economic rationale / transmission channel | Tier (1 to 3) | Key reference (method) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **UNDERLYING INFLATION BLOCK** | | | | | | | | |
| Cleveland Fed Median CPI | (blank) | Level (annualized %) or first diff | No | Published SA only †, [ILLEGIBLE] no NSA counterpart, however [ILLEGIBLE] and its Granger equations | No (already SA) | Order statistic of the component price-change distribution, [ILLEGIBLE] outperforms core CPI as a predictor of *future headline* 12 to 36 months. [ILLEGIBLE] Best-documented horizon match in the entire pool | 1 | Bryan, Cecchetti & Wiggins (formal properties), Meyer, Venkatu & Zaman (OOS forecast evaluation), Smith (IMCM) |
| Cleveland Fed 16% Trimmed-Mean CPI | — | Level or first diff | No | Published SA only † | No | Same robustness, asymmetric tails rather than median. *Construction-overlap flagged vs Median CPI (same construction)* | 1 | Bryan & Cecchetti (construction); Ball & Mazumder (forecast evaluation) |
| Atlanta Fed Sticky-Price CPI | — | Level or first diff | No | Published SA † | No | Weighted subset of infrequently repriced components; tracks the persistent, expectations-linked component. *Overlap-flagged vs median/trimmed* | 1 | Bryan & Meyer (construction + persistence evidence) |
| **PIPELINE / PRODUCER / IMPORTED** | | | | | | | | |
| PPI, all commodities | — | Δlog | No | Published NSA, material seasonality (energy, ag) | Yes | Upstream cost push. *[ILLEGIBLE] the "12-day release, no timing lead" objection was fuel-specific and dies with the horizon flip; what matters is pipeline pass-through* | 2 | Clark (first lag, negative), Furlong & Ingenito (commodity regression); Medeiros et al. (RF) — *upgrade vs h=1 to 3* |
| PPI, finished goods | — | Δlog | No | Published NSA | Yes | Later-stage producer prices, closer to the consumer basket than all commodities | 2 | Clark; Diamond Fed review — *upgrade vs h=1 to 3* |
| PPI, intermediate/crude stage of processing | — | Δlog | No | Published NSA | Yes | Earliest pipeline stage, the multi-month pass-through channel with the longest documented lead, the channel best matched to a 6 to 12 month horizon | 2 | Furlong & Ingenito; Clark — *upgrade vs h=1 to 3* |
| Import Price Index, all commodities | — | Δlog | No | Published NSA (NSA is the only SA-comparable variant) | Yes | Carries the FX pass-through channel with full imported prices, the transmission channel through which the dollar reaches CPI | 2 | McCarthy (distribution-chain VAR), Campa & Goldberg (pass-through elasticity) |
| **ENERGY / COMMODITIES** | | | | | | | | |
| WTI crude oil spot | **Monthly average of daily closes through the origin**, averages the month's inputs and is [ILLEGIBLE] a single close. **Transformation applied to the monthly aggregate only (A-15)** | Δlog | No | N-A (market price), weekly/monthly deterministic seasonality | No | Upstream driver of gasoline, heating, airfares, transported inputs | 1 | Edelstein & Kilian (direct/second-round lag, ~6 to 9 months); Hamilton (structural VAR); Medeiros et al. (RF). *Very strongest predictors at h ~ 6 to 8, retained at h = 12 on transmission grounds* |
| U.S. regular retail gasoline | **Monthly average of weeks published on or before the origin. BLS collects gasoline prices throughout the month, so the CPI gasoline relative approximates a within-month average** | Δlog | No | **STRONG deterministic seasonality**, driving-season, RVP blend switchover, January excise **changes** | **Yes, and the primary reason the [ILLEGIBLE] seasonality carve-out exists (A-8)** | Consumer pump price including refining margin, closer to the CPI [ILLEGIBLE] than crude | 1 | Knotek & Zaman (real-time bridge); Modugno (mixed-frequency DFM); Edelstein & Kilian — *[ILLEGIBLE] retained* |
| Henry Hub natural gas spot | **Monthly average of daily closes. Utility rates reflect a lagged input cost, not a single close** | Δlog | No | N-A (market price) but strong heating-season seasonality | Yes | Utility gas directly; electricity generation cost indirectly. **Regulated rate-setting and billing lags** [ILLEGIBLE] pass-through, [ILLEGIBLE] | 2 | Modugno, Knotek & Zaman — *upgrade vs h=1 to 3* |
| IMF global food commodity price | (blank) | Δlog | No | Published NSA, moderate ag seasonality | Yes | Global agricultural cost to processed-food CPI over 2 to 6 months, [ILLEGIBLE]. *Pass-through lag exceeds/spans the primary horizon* | 2 | Hamermesh & Kilian (agricultural VAR); Gomez, Raupp & Hovanesian (food-price pass-through) |
| IMF all-commodity index (non-fuel + fuel) | — | Δlog | No | Published NSA | Yes | Broad early-stage input-cost environment. *Overlap-flagged vs the food index* | 2 | Modugno; Edelstein & Kilian |
| **LABOUR** | | | | | | | | |
| Unemployment rate | — | Level or first diff, gap vs CBO NAIRU | No | NSA variant available, **strong seasonality in NSA** | **Yes** | Phillips-curve slack. [ILLEGIBLE] and cost-side post-1985; **Naghi's SHAP reanalysis places labour-market importance at h=12, not h=1** — *this is now a direct component of the primary horizon* | 2 | Stock & Watson (Phillips-curve comparison, negative at short h); Hazell et al. (regional identification); Naghi (SHAP by horizon) — *upgrade vs h=1 to 3* |
| Total nonfarm payrolls | — | Δlog | No | NSA available; very strong seasonality | **Yes** | Labour demand and aggregate production conditions. *Reinstated per §2.1; not construction-overlapping with UNRATE (NSA vs. CPS)* | 2 | Medeiros et al. (RF); Naghi — *upgrade vs h=1 to 3* |
| Average weekly hours, manufacturing | — | Level or first diff | No | SA published, NSA seasonal component [ILLEGIBLE] † | Yes, if NSA | Firms adjust hours before headcount, so this is an early capacity-pressure signal on the labour block; a Conference Board LEI component | 2 | Medeiros et al. (RF, employment block); Conference Board LEI construction |
| Average hourly earnings, prod./nonsup. | — | Δlog | No | SA published, NSA seasonal † | Yes, if NSA | **Wage-to-price pass-through. Peneva & Rudd find it** small and slow at short horizons, *which is exactly the [ILLEGIBLE] for a more appropriate horizon, not a reason it is* ***inappropriate*** | 2 | Peneva & Rudd (pass-through estimates); Emery & Chang (Granger, ambiguous lead); Naghi — *upgrade vs h=1 to 3* |
| Initial unemployment claims | **Monthly average of weeks published through the origin. Claims are a flow;** averaging is appropriate, no delay/staleness issue | Log level or Δlog | No | NSA available; **extreme** seasonality | Yes | Highest-frequency labour-deterioration signal; leads employment and demand | 3 | *Goulet Coulombe et al., data-rich forecasting literature* |
| **ACTIVITY / DEMAND** | | | | | | | | |
| Industrial production | (blank) | Δlog | No | NSA available; moderate seasonality | Yes | Real activity, capacity pressure, *goods demand*. Non-linear and regime-dependent | 3 | Stock & Watson; Medeiros et al. (RF); Goulet Coulombe et al. |
| Capacity utilization, total industry | (blank) | Level or first diff | No | SA published; NSA variant available † | Yes, if NSA | **Bottleneck / pricing-power proxy.** *Reinstated per §2.1; construction-overlap flagged vs INDPRO (TCU is a ratio whose numerator is production indexed)* | 3 | Stock & Watson (1999); Gordon (triangle model) |
| Retail & food services sales | — | Δlog, deflated variant optional | No | NSA available, extreme **December seasonality** | **Yes** | Nominal demand pressure. *Nominal-in-prices §S.3 caveat, nominal sales are mechanically related to the price level* — **lagged use only** | 2 | Medeiros et al. (RF); Goulet Coulombe et al. |
| Personal income | (blank) | Δlog | No | SA published, NSA variant † | Yes, if NSA | Household purchasing power to nominal demand. *Named in Proposal §S 4.1* | 3 | Proposal-named; not a named stand-alone in the CPI study literature — *see references (Note 1)* |
| **HOUSING** | | | | | | | | |
| Housing starts | — | Log level or Δlog | No | NSA available; **strong seasonality** | **Yes** | Construction activity to materials cost and, via the rental pipeline, shelter. *Documented lead of 12+ months was the h=1 to 3 exclusion ground; that ground is [ILLEGIBLE] at h=12* | 2 | Medeiros et al. (RF, housing block); *Goulet Coulombe et al.* — **major upgrade vs h=1 to 3** |
| Building permits | (blank) | Δlog | No | NSA available; strong seasonality | Yes | **Leads starts and construction.** *Construction-overlap flagged vs HOUST* | 3 | Stock & Watson; Goulet Coulombe et al. — **major upgrade vs h=1 to 3** |
| Case-Shiller U.S. national HPI | — | Δlog (YoY conventional) | No | **Published NSA (the NSA variant is the named variant); seasonality present** | **Yes** | House prices to OER/rent with a **documented ~12 month lead. 2-month publication lag.** *Both the lead and the lag were disqualifying at h=1 to 3; the [ILLEGIBLE] lead is now matched by the horizon* | 2 | Adams, Loewenstein, Montag & Verbrugge — **major upgrade vs h=1 to 3** |
| **RATES / MONEY / CREDIT** | | | | | | | | |
| Effective federal funds rate | — | Level or first diff | No | N-A (policy rate, no seasonality) | **No** | Policy stance, transmission peaks at 12 to 18 months (Christiano-Eichenbaum-Evans). *Reinstated per §2.1; the "12 to 18 month lag is irrelevant" argument was horizon-specific and has been inverted at h=12* | 2 | Christiano, Eichenbaum & Evans (structural VAR); Medeiros et al. (RF) — *upgrade vs h=1 to 3* |
| 10-year Treasury constant maturity | (blank) | Level or first diff | No | N-A | **No** | **Long-rate expectations component embeds** expected inflation and term premium. *Named in Proposal §S 4.1* | 3 | Proposal-named; Ang, Bekaert & Wei term-structure literature (surveys dominate) — *see references* |
| M2 money stock | — | Δlog, 12-month growth | No | NSA available; mild seasonality | Yes | **Monetarist nominal-demand channel operating at** 12 to 24 months. *Reinstated per §2.1; the lag [ILLEGIBLE] documented at h=12* | 3 | Friedman & Schwartz (narrative); Medeiros et al. (RF, **money stock ranks below prices/employment/rates/housing**) — *upgrade at h=12 evaluated* |
| Total consumer credit outstanding | (blank) | Δlog | No | SA published, NSA variant † | Yes, if NSA | Household credit availability to nominal demand. *Named in Proposal §S 4.1* | 3 | Proposal-named; no canonical CPI study identified — *see references* |
| **EXPECTATIONS / CONDITIONS** | | | | | | | | |
| U. Michigan 1-year expected inflation | (blank) | Level or first diff | No | N-A (survey) | No | **Expectations enter wage bargaining and price setting. Ang, Bekaert & Wei's survey-superiority result is** at **the 1-year horizon, a near-exact** [ILLEGIBLE] **match vs the energy block** | 1 | Ang, Bekaert & Wei (OOS horse-race); Faust & Wright (Handbook survey, survey-anchored forecasts dominate) — **major upgrade vs h=1 to 3** |
| Chicago Fed National Financial Conditions Index | **Last published value at or before the origin. NFCI is a state/level variable and not a flow; averaging blurs the state** | Level or first diff | No | N-A (constructed index) | No | **Financial conditions to credit, demand, pricing** [ILLEGIBLE] | 3 | Goulet Coulombe et al. — *upgrade vs h=1 to 3* |

**Count: 30 candidate nodes.** Construction-overlap flagged pairs: 6 (median↔trimmed, sticky↔median, sticky↔trimmed, TCU↔INDPRO, PERMIT↔HOUST, PALLFNF↔PFOOD). Directed test family at N=30 \+ CPI target \= 31 nodes ⇒ 930 ordered pairs, less 12 overlap-excluded directed tests ⇒ **m ≈ 918**.

---

**PART D · STRETCH TABLE TO N \= 50, AND MAXIMUM NODE COUNTS**

**D.1 Ordering logic — mechanical, not evidential**

Additions are ordered by **feasibility criteria only**, so the ordering itself imposes no belief: (1) ALFRED-native \+ monthly \+ full history \+ NSA available; (2) ALFRED-native but SA-only or short history; (3) construction-overlap-heavy; (4) quarterly (lower-power sub-family); (5) new acquisition infrastructure. Where an evidential consideration enters, it is flagged as such.

### D.1 Identity, acquisition and monthly-grid treatment (columns 1 to 11)

| Order | Name | Ticker | Source | Free/Paid | PIT vintage | Freq | Start | Freq adj to monthly | Transform |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 31 | 3-month Treasury bill rate | TB3MS | FRB/FRED | Free | Yes | Monthly | 1934-01 | No | Level / first diff |
| 32 | Brent crude spot | DCOILBRENTEU | EIA/FRED | Free | No (market) | Daily | 1987-05-20 | **Yes, monthly average** | Δlog |
| 33 | Import Price Index, nonfuel | IREXFUELS † | BLS/FRED | Free | Yes ‡ | Monthly | 1985 † | No | Δlog |
| 34 | PPI, crude materials for further processing | WPUID62 † / WPUSOP1000 † | BLS/FRED | Free | Yes ‡ | Monthly | 1947 † | No | Δlog |
| 35 | CES total private avg hourly earnings | CES0500000003 | BLS/FRED | Free | Yes | Monthly | 2006-03 | No | Δlog |
| 36 | Revolving consumer credit | REVOLSL | FRB/FRED | Free | Yes ‡ | Monthly | 1968-01 | No | Δlog |
| 37 | 5-year TIPS breakeven | T5YIE | FRB/FRED | Free | No (market-derived) | Daily | 2003-01-02 | **Yes, last value at/before month end; an expectation is a state, not a flow** | Level / first diff |
| 38 | 10-year TIPS breakeven | T10YIE | FRB/FRED | Free | No | Daily | 2003-01-02 | Yes, last value at month end | Level / first diff |
| 39 | 10Y-3M term spread | T10Y3M | FRB/FRED | Free | No | Daily | 1982-01 | Yes, monthly average | Level |
| 40 | Economic Policy Uncertainty Index | USEPUINDXM | EPU via FRED | Free | No | Monthly | 1985-01 | No | Level |
| 41 | Chicago Fed National Activity Index | CFNAI | FRB Chicago/FRED | Free | Yes ‡ | Monthly | 1967-03 | No | Level (3-month MA variant available) |
| 42 | Gold price (LBMA) | GOLDAMGBD228NLBM † — **verify; LBMA data has been withdrawn from FRED** | LBMA/FRED | Free † | No (market) | Daily | 1968-04 † | Yes, monthly average | Δlog |
| 43 | S&P GSCI commodity index | SPGSCI † | S&P DJI via FRED | **Free via FRED, licensing applies** | No (market index) | Daily | 1969-12 † | **Yes, monthly average** | Δlog |
| 44 | Trade-weighted broad dollar | DTWEXBGS **+ Fed H.10 linked historical series †** | FRB/FRED | Free | No (market index) | Daily | 2006-01-02 (**linked series may extend †**) | Yes, monthly average | Δlog |
| 45 | Employment Cost Index, wages & salaries | ECIWAG † | BLS/FRED,ALFRED | Free | Yes | Quarterly | 2001-Q1 | **Yes, forward-fill from actual release date with staleness** counter; never backdate to the reference quarter | Δlog / YoY |
| 46 | Nonfarm business unit labour costs | ULCNFB | BLS/FRED,ALFRED | Free | Yes | Quarterly | 1947-Q1 | Yes, forward-fill from release + staleness | Δlog |
| 47 | SPF median CPI forecast (horizon-matched fold) | Philadelphia Fed RTDRC SPF tables † | FRB Philadelphia RTDRC † | Free | **Yes, genuine archived-vintage history** | Quarterly | 1981-Q3 | Yes, forward-fill only after the survey release date | Level |
| 48 | BLS New Tenant Rent Index (R-CPI-NTR) | BLS research series † | BLS | Free | **Unknown, experimental; revision policy unverified** | Quarterly | ~2005 † | Yes, forward-fill from publication + staleness | Δlog / YoY |
| 49 | Atlanta Fed Business Inflation Expectations | FRB Atlanta series † ‡ | FRB Atlanta | Free | No | Monthly | 2011-10 | No | Level |
| 50 | Michigan 5-10 year expected inflation | MICH5YR † (reading uncertain, see note A-7) | U. Michigan/FRED | Free | Yes ‡ | Monthly | 1990-01 † | No | Level / first diff |


### D.2 Treatment, rationale, citation and addition ground (columns 12 to 18)

| Order | Name | New infra | Seasonality | Fourier? | Rationale | Tier | Reference | Addition ground |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 31 | 3-month Treasury bill rate | No | N-A | No | Short-rate expectations, near-substitute for FEDFUNDS post-2008 | 3 | Medeiros et al. | (1) |
| 32 | Brent crude spot | No | N-A | No | **Waterborne-crude benchmark; differs from WTI in landlocked-discount** episodes. *Overlap-flagged vs WTI* | 2 | Edelstein & Kilian | (1) |
| 33 | Import Price Index, nonfuel | No | Published NSA | Yes | **Isolates the** *non-energy imported goods channel from the fuel channel* | 2 | McCarthy | (1) |
| 34 | PPI, crude materials for further processing | No | Published NSA | Yes | **Earliest observable production stage; longest pipeline lead** | 2 | Furlong & Ingenito | (1) |
| 35 | CES total private avg hourly earnings | No | SA; NSA variant † | Yes if NSA | **Broader wage aggregate than AHETPI.** *Overlap-flagged vs AHETPI; short history* | 2 | Peneva & Rudd | (2) |
| 36 | Revolving consumer credit | No | SA; NSA † | Yes if NSA | Credit-financed consumption. *Overlap-flagged vs TOTALSL* | 3 | Proposal-named | (2)(3) |
| 37 | 5-year TIPS breakeven | No | N-A | No | Market-implied expectations, liquidity-premium contaminated. **History starts 2003, so absent from all pre-2013 folds under a 120-month window** | 2 | Gurkaynak & Huang; Faust & Wright (cautionary) | (2) |
| 38 | 10-year TIPS breakeven | No | N-A | No | Longer-horizon market-implied expectations. *Overlap-flagged vs T5YIE* | 2 | Gurkaynak & Huang | (2)(3) |
| 39 | 10Y-3M term spread | No | N-A | No | Cyclical expectations proxy. *Reinstated per §2.1; carries less coverage; overlap-flagged vs GS10 and TB3MS (it is their difference)* | 3 | Estrella & Mishkin | (3) |
| 40 | Economic Policy Uncertainty Index | No | N-A (constructed index) | No | Uncertainty / precautionary channel. *Goulet Coulombe et al. find nonlinear uncertainty responses; concurrently supportive. Reinstated per §2.1* | 3 | Baker, Bloom & Davis (index construction, and CPI forecasting) | (2) |
| 41 | Chicago Fed National Activity Index | No | SA inputs | No | **Broad activity composite.** *Overlap-flagged vs* **INDPRO, UNRATE, PAYEMS, RSAFS, HOUST**, so may induce a poorly-**connected, poorly-interpretable node** | 3 | Stock & Watson (factor **methodology**) | (3) |
| 42 | Gold price (LBMA) | No † | N-A | No | Inflation-hedge / distinct / risk-aversion proxy; not a transmission channel. *Reinstated per §S.?* | 3 | **Small-sample MI observers only** | (2) |
| 43 | S&P GSCI commodity index | No | N-A | No | Broad tradable-commodity basket. *Overlap-flagged vs WTI and IMF indices* | 2 | **Green, Paap & Ravazzolo** | (2) |
| 44 | Trade-weighted broad dollar | **Conditional, splice; if the H.10 linked series is continuous** | N-A | No | **FX to imported prices to goods CPI.** *Reinstate only if Task 1.1.4 confirms a* **continuous linked history; otherwise IR carries the channel** | 3 | Campa & Goldberg | (2), **conditional** |
| 45 | Employment Cost Index, wages & salaries | No | SA published | No | **Cleanest compensation-cost measure. Quarterly, so ~40 obs at 120** months; test at p_q=2 on the separately-labelled low-power sub-family | 3 | Peneva & Rudd; Emery & Chang (comparison) | (4) |
| 46 | Nonfarm business unit labour costs | No | SA published | No | **Labour cost per unit of output. Evidence generally finds prices lead ULC rather than the reverse.** *Quarterly sub-family* | 3 | Emery & Chang; Peneva & Rudd | (4) |
| 47 | SPF median CPI forecast (horizon-matched fold) | **Yes** | N-A (survey) | No | **Professional forecasts pool contemporaneous information efficiently. Horizon-upgraded per §1.0 item 2 if a 6 to 12 month field can be** matched, quarterly power caveat carried forward | 2 | Ang, Bekaert & Wei; Croushore & Stark (real-time framework) | (5), **horizon-upgraded** |
| 48 | BLS New Tenant Rent Index (R-CPI-NTR) | **Yes** | N-A | No | New-lease rents lead official CPI/rent by a documented 9 to 18 months. **The h=1 to 3 "wrong horizon" exclusion is exactly inverted at h=12, this is now close to an ideal horizon match. Constraints are now history** length and vintage policy, not horizon | 2 | Adams, Loewenstein, Montag & Verbrugge; Ambrose, Coulson & Yoshida | (5), **horizon-reinstated** |
| 49 | Atlanta Fed Business Inflation Expectations | Yes | N-A (survey) | No | **Firm-level unit-cost expectations, conceptually superior to household** surveys for price setting. **History starts 2011, so absent from all pre-2021 folds at a 120-month window** | 3 | Bryan, Meyer & Parker | (5) |
| 50 | Michigan 5-10 year expected inflation | No | N-A | No | **Long-run expectation anchor; distinguishes anchored from de-anchored regimes.** *Overlap-flagged vs MICH* | 2 | Ang, Bekaert & Wei; Faust & Wright | (2) |

**Count: 20 additions, numbered 31 to 50**, taking the pool from 30 to exactly 50.

The addition-ground codes (1) to (5) correspond to the five feasibility criteria enumerated in the
document at D.1: (1) ALFRED-native + monthly + full history + NSA available; (2) ALFRED-native but
SA-only or short history; (3) construction-overlap-heavy; (4) quarterly, lower-power sub-family;
(5) new acquisition infrastructure.

---


**Global-union completeness: candidates named in this review but not counted toward N**

| Candidate | Status | Ground (never belief-based) |
| :---- | :---- | :---- |
| Core / Food / Energy / Shelter CPI, OER | **Architecture** | Route A decomposition head (§1.6) — not candidate nodes |
| GSCPI | **Disqualified** | Model-backfilled before Jan-2022 first publication ⇒ information-set violation in every earlier fold |
| Google Trends | **Disqualified** | Dynamically renormalised per query; historical values not reproducible ⇒ structural PIT violation |
| ISM Manufacturing Prices Paid (NAPMPRI) | **Excluded** | FRED mirror discontinued 2016; no free complete PIT history 1990–2025. *(Bognanni's negative CPI finding is noted but is **not** the operative ground under Bar 1\)* |
| Manheim UVVI | **Excluded** | New non-ALFRED infrastructure; no maintained vintage archive |
| PriceStats / BPP online index | **Excluded** | Paid; archived as-published snapshots not contractually guaranteed |
| Cavallo–Kryvtsov stockout rate | **Excluded** | No maintained vintage API; history starts 2019-11 ⇒ absent from all folds at a 120-month window |
| Baltic Dry Index / Cass Freight | **Excluded** | Paid / no vintage archive |
| Zillow ZORI | **Excluded** | Retroactively revised on methodology updates with no dated archive ⇒ PIT violation |
| Case-Shiller 20-city | **Excluded** | Construction-overlapping with CSUSHPINSA (national), which is already in Part C |

**D.2 Recommended maximum node count — by arm**

|  | CPI-only arm (λ \= 0\) | Forecast-all arm (λ \> 0\) |
| :---- | :---- | :---- |
| **Recommended pool** | **30** (Part C) | **30** (Part C) |
| **Absolute maximum** | **32** | **40** |
| Effective supervision/fold | \~114 CPI labels (h=6) | \~114 CPI \+ λ·N·114 auxiliary |
| Your ratio table, at N=30 | 0.042 | 0.169 (λ=0.1) → 0.422 (λ=0.3) |
| Dominant binding constraint | **Labels-to-parameters** — ratio ≈ 0.04 against \~4,500 params at h=6 sizing | **Oversmoothing / factor redundancy** — supervision is no longer the binding wall |

**Why the maxima differ, and why the gap is modest rather than dramatic.** Your appended ratio table shows forecast-all operating at a 4–16× less severe overparameterisation ratio, which is the right directional evidence, and I accept it. But the gap between the two maxima is **\+8, not \+20**, because the two arms hit *different* walls at different N:

* The CPI-only arm's wall is **supervision scarcity** — \~114 labels against \~4,500 parameters. Auxiliary supervision directly relieves this, which is why forecast-all can go higher at all.

* The forecast-all arm's wall is **representational, not supervisory**: aggregating N factor-redundant neighbours into a 16–32-dimensional message converges toward a noisy leading principal component regardless of how many labels you have. Monthly U.S. macro panels are well approximated by \~8 factors (McCracken & Ng 2016), so beyond roughly 30–40 economically distinct series the marginal node adds weight to a factor already represented.

* Auxiliary supervision *partially* mitigates even this — forcing the network to reconstruct each node's own dynamics penalises over-smoothed representations, which is a real mechanism. Hence the gap is positive, not zero. But it is a second-order effect, hence the gap is small.

**Both arms also share two N-independent walls:** graph-stability churn (more nodes ⇒ lower adjacent-fold Jaccard ⇒ direct falsification of the proposal's own §1.5.1 static-graph-within-fold assumption), and Bar 2\.

**N \= 50 is survivable but not recommended as primary.** Your arithmetic — which I have verified — shows BH power holds at p=6 out to N=50 (20th edge ≈ 20% ΔR², plus 2–5 pp for HAC). So power is not the objection. The objections are factor redundancy, the sheer number of construction-overlap pairs at that scale, and defensibility. **Recommendation: if you want the stress test, run N=50 as a single pre-registered sensitivity arm on the development sample only, and report it as a sensitivity — never promote it to primary after seeing OOS results.**

**Stated plainly, as you requested:** neither maximum is a precisely derived quantity. The ratio table bounds the *direction* and *rough scale* of the gap between the arms; it cannot produce an exact number. **Only the joint λ × N sweep on the 2000–2015 development sample can determine the actual figures, and the pre-registration should record 30 as the anchor with 32/40 as the arm-specific ceilings, subject to that sweep.**

---

**PART E · CONSOLIDATED REFERENCES**

Adams, B., Loewenstein, L., Montag, H., & Verbrugge, R. (2022/2024). *Disentangling rent index differences: Data, methods, and scope*; *New-tenant rent passthrough and the future of rent inflation.* BLS OSMR / FRB Cleveland. [https://www.bls.gov/osmr/research-papers/2022/ec220100.htm](https://www.bls.gov/osmr/research-papers/2022/ec220100.htm) · [https://www.clevelandfed.org/publications/economic-commentary/2024/ec-202417](https://www.clevelandfed.org/publications/economic-commentary/2024/ec-202417)

Ambrose, B. W., Coulson, N. E., & Yoshida, J. (2018). The repeat rent index. *REStat, 100*(4), 609–621. [https://doi.org/10.1162/rest\_a\_00709](https://doi.org/10.1162/rest_a_00709)

Ang, A., Bekaert, G., & Wei, M. (2007). Do macro variables, asset markets, or surveys forecast inflation better? *JME, 54*(4), 1163–1212. [https://doi.org/10.1016/j.jmoneco.2006.04.006](https://doi.org/10.1016/j.jmoneco.2006.04.006)

Atkeson, A., & Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *FRB Minneapolis Quarterly Review, 25*(1), 2–11.

Baker, S. R., Bloom, N., & Davis, S. J. (2016). Measuring economic policy uncertainty. *QJE, 131*(4), 1593–1636. [https://doi.org/10.1093/qje/qjw024](https://doi.org/10.1093/qje/qjw024)

**Ball, L., & Mazumder, S. (2019). A Phillips curve with anchored expectations and short-term unemployment.** *JMCB, 51*(1), 111–137. *(trimmed-mean evaluation)*

Baumeister, C., & Kilian, L. (2014). Do oil price increases cause higher food prices? *Economic Journal, 124*(559), 1577–1600. [https://doi.org/10.1111/ecoj.12047](https://doi.org/10.1111/ecoj.12047)

Benigno, G., di Giovanni, J., Groen, J. J. J., & Noble, A. I. (2022). *A new barometer of global supply chain pressures.* FRBNY Staff Report 1017\.

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B, 57*(1), 289–300.

**Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics, 29*(4), 1165–1188.** [https://doi.org/10.1214/aos/1013699998](https://doi.org/10.1214/aos/1013699998)

Bognanni, M. (2018). *An assessment of the ISM manufacturing price index for inflation forecasting.* FRB Cleveland Economic Commentary 2018-05.

**Bryan, M. F., & Cecchetti, S. G. (1994). Measuring core inflation. In N. G. Mankiw (Ed.), *Monetary Policy* (pp. 195–215). University of Chicago Press.** [https://www.nber.org/chapters/c8332](https://www.nber.org/chapters/c8332)

**Bryan, M. F., Cecchetti, S. G., & Wiggins, R. L. (1997). *Efficient inflation estimation.* NBER Working Paper 6183\.** [https://doi.org/10.3386/w6183](https://doi.org/10.3386/w6183)

**Bryan, M. F., & Meyer, B. (2010). *Are some prices in the CPI more forward looking than others? We think so.* FRB Cleveland Economic Commentary 2010-02.** [https://www.clevelandfed.org/publications/economic-commentary/2010/ec-201002](https://www.clevelandfed.org/publications/economic-commentary/2010/ec-201002)

Bryan, M. F., Meyer, B. H., & Parker, N. B. (2015). *The inflation expectations of firms.* FRB Atlanta WP 2014-27a.

Campa, J. M., & Goldberg, L. S. (2005). Exchange rate pass-through into import prices. *REStat, 87*(4), 679–690. · Goldberg & Campa (2010), *REStat, 92*(2), 392–407.

Carrière-Swallow, Y., Deb, P., Furceri, D., Jiménez, D., & Ostry, J. D. (2023). Shipping costs and inflation. *JIMF, 130*.

Cavallo, A., & Rigobon, R. (2016). The Billion Prices Project. *JEP, 30*(2), 151–178. · Cavallo, A., & Kryvtsov, O. (2023). What can stockouts tell us about inflation? *JIE, 146*.

Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports, 8*, 6085\.

Choi, H., & Varian, H. (2012). Predicting the present with Google Trends. *Economic Record, 88*(s1), 2–9.

Christiano, L. J., Eichenbaum, M., & Evans, C. L. (1999). Monetary policy shocks. In *Handbook of Macroeconomics* 1A. Elsevier.

Clark, T. E. (1995). Do producer prices lead consumer prices? *FRB Kansas City Economic Review, 80*(3), 25–39.

**Clark, T. E., & West, K. D. (2006). Using out-of-sample mean squared prediction errors to test the martingale difference hypothesis. *Journal of Econometrics, 135*(1–2), 155–186.** · **(2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics, 138*(1), 291–311.** [https://doi.org/10.1016/j.jeconom.2006.05.023](https://doi.org/10.1016/j.jeconom.2006.05.023)

Croushore, D., & Stark, T. (2001). A real-time data set for macroeconomists. *Journal of Econometrics, 105*(1), 111–130.

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *JBES, 13*(3), 253–263.

Edelstein, P., & Kilian, L. (2007/2009). Retail energy prices and consumer expenditures; commodity-price inflation forecast analysis. University of Michigan.

Emery, K. M., & Chang, C.-P. (1996). Do wages help predict inflation? *FRB Dallas Economic Review*, Q1, 2–9.

Estrella, A., & Mishkin, F. S. (1997). The predictive power of the term structure. *European Economic Review, 41*(7), 1375–1401.

Faust, J., & Wright, J. H. (2013). Forecasting inflation. In *Handbook of Economic Forecasting* 2A, 2–56. Elsevier.

Friedman, M., & Schwartz, A. J. (1963). *A monetary history of the United States, 1867–1960.* Princeton University Press.

Furlong, F., & Ingenito, R. (1996). Commodity prices and inflation. *FRB San Francisco Economic Review, 2*, 27–47.

**Ghysels, E., & Perron, P. (1993). The effect of seasonal adjustment filters on tests for a unit root. *Journal of Econometrics, 55*(1–2), 57–98.**

**Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. *Econometrica, 74*(6), 1545–1578.** [https://doi.org/10.1111/j.1468-0262.2006.00718.x](https://doi.org/10.1111/j.1468-0262.2006.00718.x)

Gordon, R. J. (2013). *The Phillips Curve is alive and well.* NBER WP 19390\.

Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *JAE, 37*(5), 920–964. [https://doi.org/10.1002/jae.2910](https://doi.org/10.1002/jae.2910)

Granger, C. W. J. (1969). Investigating causal relations. *Econometrica, 37*(3), 424–438.

Grishchenko, O. V., & Huang, J. Z. (2013). The inflation risk premium: Evidence from the TIPS market. *Journal of Fixed Income, 22*(4), 5–30.

Groen, J. J. J., Paap, R., & Ravazzolo, F. (2013). Real-time inflation forecasting in a changing world. *JBES, 31*(1), 29–44.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *RFS, 33*(5), 2223–2273.

Hamilton, J. D. (2009). Causes and consequences of the oil shock of 2007–08. *BPEA, 2009*(1), 215–261.

Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometrica, 79*(2), 453–497.

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction MSEs. *IJF, 13*(2), 281–291.

Hazell, J., Herreño, J., Nakamura, E., & Steinsson, J. (2022). The slope of the Phillips Curve. *QJE, 137*(3), 1299–1344.

Knotek, E. S. II, & Zaman, S. (2017). Nowcasting U.S. headline and core inflation. *JMCB, 49*(5), 931–968. [https://doi.org/10.1111/jmcb.12401](https://doi.org/10.1111/jmcb.12401)

Koenig, E. F. (2002). Using the Purchasing Managers' Index. *FRB Dallas EFPR, 1*(6).

McCarthy, J. (2000). *Pass-through of exchange rates and import prices to domestic inflation.* FRBNY Staff Report 111\.

McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *JBES, 34*(4), 574–589. [https://doi.org/10.1080/07350015.2015.1086655](https://doi.org/10.1080/07350015.2015.1086655)

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021). Forecasting inflation in a data-rich environment. *JBES, 39*(1), 98–119. [https://doi.org/10.1080/07350015.2019.1637745](https://doi.org/10.1080/07350015.2019.1637745)

**Meyer, B. H., Venkatu, G., & Zaman, S. (2013). *Forecasting inflation? Target the middle.* FRB Cleveland Economic Commentary 2013-05.** [https://www.clevelandfed.org/publications/economic-commentary/2013/ec-201305](https://www.clevelandfed.org/publications/economic-commentary/2013/ec-201305)

Modugno, M. (2013). Now-casting inflation using high-frequency data. *IJF, 29*(4), 664–675.

Naghi, A. A. (2024). The benefits of forecasting inflation with machine learning: New evidence. *Journal of Applied Econometrics.* [https://onlinelibrary.wiley.com/doi/full/10.1002/jae.3088](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.3088) — *SHAP-by-horizon finding requires independent verification before citation in the report.*

**Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica, 55*(3), 703–708.**

Peneva, E. V., & Rudd, J. B. (2017). The passthrough of labor costs to price inflation. *JMCB, 49*(8), 1777–1802.

**Sims, C. A. (1974). Seasonality in regression. *JASA, 69*(347), 618–626.** · **Wallis, K. F. (1974). Seasonal adjustment and relations between variables. *JASA, 69*(345), 18–31.**

**Smith, J. K. (2004). Weighted median inflation: Is this core inflation? *JMCB, 36*(2), 253–263.**

Smyl, S. (2020). A hybrid method of exponential smoothing and RNNs. *IJF, 36*(1), 75–85.

Stock, J. H., & Watson, M. W. (1999). Forecasting inflation. *JME, 44*(2), 293–335. · (2007). Why has U.S. inflation become harder to forecast? *JMCB, 39*(s1), 3–33. · (2010). *Modeling inflation after the crisis.* FRB Kansas City symposium.

**Toda, H. Y., & Yamamoto, T. (1995). Statistical inference in vector autoregressions with possibly integrated processes. *Journal of Econometrics, 66*(1–2), 225–250.** [https://doi.org/10.1016/0304-4076(94)01616-8](https://doi.org/10.1016/0304-4076\(94\)01616-8)

Wu, Z., Pan, S., Long, G., Jiang, J., & Zhang, C. (2019). Graph WaveNet. *IJCAI 2019*, 1907–1913. *(multi-node supervision precedent)*

---

**§3 · FOUR QUESTIONS THAT MUST BE ANSWERED BEFORE TASK 1.2.1**

Only these four. Each is load-bearing and none can be resolved from inside this document.

**Q1 · ALFRED first-vintage coverage — the gating question (§2.1, A-5).** Run the verification now, in Week 1, before anything else. **If fewer than \~80% of the 30 candidates have vintage coverage beginning by 2000, the 120-month window with a 1990 start is not achievable**, and the entire node-count calculus reverts toward my v1 range. This is the single largest residual risk in the redesign and it costs roughly half a day to retire. **Decision rule to pre-register:** study start \= max(1990, earliest date with ≥80% pool vintage coverage); series below threshold are masked-not-backfilled.

**Q2 · h \= 6, h \= 12, or both (§2.2)?** The power arithmetic is unambiguous: at h=12 with a 1990 start you have \~25 effectively independent observations and cannot reject anything. **My recommendation: h=6 primary, h=12 secondary-descriptive, h=1 retained explicitly as the statistical-power arm.** That last reframe is worth adopting even if you disagree with the rest — it converts h=1 from "the horizon where the hypothesis is weakest" into "the horizon where the test has power," which is a defensible and honest position at defence. Confirm or overrule.

**Q3 · Do you accept the SA-only exception for median / trimmed-mean / sticky-price CPI (§1.8)?** These are, on the horizon-matched evidence, the strongest *new* additions in the entire exchange — and they are published seasonally adjusted only (pending verification). Including them breaks your NSA-uniform rule and reintroduces, for those three series, exactly the two-sided-filter Granger bias the NSA decision exists to eliminate. **My recommendation: include, flag the exception explicitly in the table and the limitations section, apply Fourier controls in every Granger equation involving them, and report their edges separately in the diagnostics so any filter-induced artefact is visible rather than buried.** The predictive evidence at 12–36 months is strong enough to justify a documented exception. But it is your rule and your call.

**Q4 · Toda–Yamamoto — accept or decline (§2.6, A-6)?** It supersedes a decision you listed as settled (ADF → difference). My case: it is uniform and prior-free (satisfying Bar 1 where the rejected ECM fix did not), it is cointegration-robust, it costs one lag, and it *removes* the per-fold ADF branch that is a live source of the graph instability you are committed to reporting — so it is **net Occam-positive, not a complication.** The cost is that it is a change to a settled item and that edge construction then operates in levels while model features operate in differences (two objects, two purposes, one frozen rule each). If you decline, the fallback is your current uniform ADF-then-difference with the limitation disclosed exactly as you drafted it — that remains defensible, just less powerful against slow-equilibrium relationships.

**§2 · PREREGISTRATION CONSIDERATIONS**

Six items. The first three are load-bearing.

**2.1 The 120-month window silently destroys a third of the out-of-sample period — and ALFRED vintage coverage may make the whole plan infeasible**

| Scenario | Window | First training window | First origin | Origins (to h=12) | n\_eff at h=12 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| A · Original | 60 mo | 2000–2004 | 2005-01 | 240 | 20 |
| B · Your plan | 120 mo | 2000–2009 | 2010-01 | **180** | **15** |
| C · **Recommended** | 120 mo | 1990–1999 | 2000-01 | **300** | **25** |

Doubling the window moves the first forecast origin forward by five years. Under Scenario B you lose 60 out-of-sample origins and, at h=12, retain roughly **15 effectively independent observations.** That is not enough to support any inferential claim. **Recommendation: extend the study period to 1990–2025.** The proposal already contemplates this ("potentially expanded to start at January 1990"), and the observation histories support it — the binding series are GASREGW (1990-08) and PFOODINDEXM (\~1992).

**The real gate, and nobody has raised it: the binding constraint on study start is not the observation start date — it is the ALFRED *first-vintage* date, which for many series is far later.** ALFRED archives what FRED archived; coverage is highly series-specific and for some series begins in the mid-1990s or 2000s. If a series' first vintage post-dates a fold's origin, that fold cannot be vintage-correct for that series.

**This must be a hard Task 1.1.4 verification gate with a pre-registered decision rule:**

For each candidate series, programmatically retrieve the first available vintage date. If first-vintage \> study start: the series is **masked (feature absent) for all origins before its first vintage** — never backfilled with latest-revision values. Node presence is logged per fold and reported alongside the graph diagnostics.

This supersedes the proposal's §3.4.1 "fall back to latest-vintage" rule for revision-prone releases (it remains correct only for never-revised market prices). Masking is leakage-free, prior-free, implementable with the existing masked-loss machinery, and honest: the graph's composition legitimately varies over historical time because the information set did.

**2.2 The horizon flip improves the hypothesis and destroys the test — quantify before locking**

For an h-step forecast made at every monthly origin, consecutive forecast errors overlap by h−1 months and are **MA(h−1) by construction.** Two consequences:

**(a) HAC is mandatory, not optional.** Giacomini–White, Diebold–Mariano and Clark–West all require a HAC variance estimator with lag **≥ h−1**. Default automatic lag selection will under-select and the tests will be badly over-sized. At h=1 this was a detail; at h=12 it is decisive.

**(b) Effective sample collapses roughly as T\_oos/h.**

| Horizon | Origins (Scenario C) | n\_eff ≈ T/h | √n\_eff | Implied t for a loss-differential Sharpe of 0.2 |
| :---- | :---- | :---- | :---- | :---- |
| h \= 1 | 300 | 300 | 17.3 | **3.46** |
| h \= 3 | 300 | 100 | 10.0 | 2.00 |
| **h \= 6** | 300 | **50** | 7.07 | **1.41** |
| h \= 12 | 300 | 25 | 5.00 | 1.00 |

Realised per-observation loss-differential Sharpe ratios in the applied inflation-forecasting literature sit around 0.1–0.3. At h=12 you cannot reject anything. **This is the genuine, unpriced cost of the horizon flip: you have moved to the horizon where the relational hypothesis is most likely true and simultaneously to the horizon where you have the least ability to demonstrate it.**

**Recommendation, and it reframes h=1 usefully:**

* **h \= 6 primary.** Best compromise between hypothesis plausibility and n\_eff.

* **h \= 12 secondary.** Report with n\_eff stated and a plain acknowledgement that it is descriptive, not inferential.

* **h \= 1 retained — not as a hypothesis arm but as the *statistical-power* arm.** It is the only horizon with enough independent observations to produce a powered verdict on whether the graph does anything at all. Framing it this way converts a weakness into a designed feature and answers the obvious examiner question in advance.

* **Report n\_eff alongside every DM/GW/CW statistic.** Non-negotiable.

**2.3 The forecast target object must change — and it is fully compatible with your settled decision**

At h=1, "Δlog MoM" is unambiguous. At h=6–12 there are two distinct objects and they behave completely differently:

* **(a) The single month's inflation h periods ahead**, Δlog P\_{t+h}. At h=12 this is essentially unforecastable noise.

* **(b) The cumulative forward h-month inflation, annualized:** π^h\_{t→t+h} \= (1200/h)·\[ln P\_{t+h} − ln P\_t\]. **This is what Stock & Watson (2007), Faust & Wright (2013), Medeiros et al. (2021) and the entire horse-race literature actually forecast at h \> 1\.**

**Ruling: the target is (b).** And note precisely why this does *not* reverse anything you settled:

* It is still a **Δlog object** — the h-month cumulative change is literally the sum of h consecutive monthly Δlog values.

* It is still **not YoY**. My v1 objection to YoY was that forecasting π^12\_{t+1} (backward-looking, P\_{t+1}/P\_{t−11}) is \~92% mechanically determined by already-observed data. **π^12\_{t→t+12} is forward-looking from the origin and shares zero months with the observed data.** The objection does not apply.

* It is still **NSA**.

**And it delivers a free property nobody has noticed:** the forward 12-month cumulative log change sums twelve consecutive monthly changes, covering **each calendar month exactly once regardless of t**. The deterministic seasonal component therefore **cancels exactly at h=12**. At h=6 it does not (the six-month window's seasonal sum depends on t), so Fourier controls remain necessary at h=6 and become near-redundant for the target at h=12. This is a genuine, useful asymmetry between your two candidate horizons and it should be documented.

**Downstream reconciliations, all clean:**

* **MASE denominator** = h-step random walk on the target object, π̂ \= π^h\_{t−h→t}, computed in-sample. At h=12 this is numerically identical to the "seasonal naive (12-month)" you already settled on. **Your decision is preserved.**

* **Atkeson–Ohanian becomes the *central* benchmark**, not a side item — AO is literally π̂^h\_{t→t+h} \= π^12\_{t−12→t}, i.e. the canonical benchmark for exactly this object. Your mandatory-benchmark ruling is now doing more work than you realised.

* **Directional accuracy** = sign of (π^h\_{t→t+h} − π^h\_{t−h→t}), acceleration. Consistent with your settled rule.

**2.4 The prior-free substitute for the withdrawn prior graph**

The prior graph's *only* legitimate function was to make a null result interpretable. That function can be served without any economic prior by substituting a **different statistical estimator on the identical node set**:

**Four-arm ablation grid (primary target, all arms fold-identical):**

| Arm | Construction | What it isolates |
| :---- | :---- | :---- |
| **1 · Granger \+ BH** | Horizon-matched direct Granger, HAC-Wald, BH | The primary hypothesis |
| **2 · Correlation-matched** | Thresholded lead-lag Spearman on the same nodes, threshold set per fold so **edge count matches Arm 1's survivor count** | Whether the *Granger estimator specifically* is the bottleneck — separates "which estimator" from "how dense" |
| **3 · Rewired-matched** | Random rewiring preserving Arm 1's degree sequence | Whether estimated structure beats matched-density noise |
| **4 · No graph** | TCN \+ AR/decomposition head only | Whether any relational structure helps at all |

**Why this is strictly better for your charter than my withdrawn prior:** it asserts no edge, no direction, no economic belief. It is a second *procedure*, not a second *hypothesis*. Density-matching is the key detail — without it, Arm 2 vs Arm 1 conflates estimator choice with sparsity.

**Cost: near zero.** The proposal already specifies rolling lead-lag Spearman for corporate↔corporate edges at V4 (Build Plan Tasks 3.3.1–3.3.2) and already specifies a nearest-neighbour correlation fallback. Arm 2 is pulling that code forward and pointing it at macro nodes. Roughly one day. **Occam-positive relative to the prior graph, which required curating and defending 13 edges.**

**2.5 The Granger lag order should be decoupled from the forecast horizon — this dissolves your p=12 power problem**

Your appended arithmetic assumes p should be "matched to the horizon," yielding a punishing 24–33% ΔR² requirement at p=12. **That assumption is wrong, and dropping it recovers all the lost power.**

The Granger lag p answers *"how far back does the predictor's influence extend?"* — a question about the persistence of transmission. The forecast horizon h answers *"how far forward are we predicting?"* These are orthogonal. A predictor can Granger-cause at lag 3 and remain useful for a 12-month-ahead forecast.

**The correct specification for edge construction at horizon h is a horizon-matched *direct* Granger test:**

$${\pi }_{t→t+h}^{h}=α+\sum\limits_{l=0}^{p-1}{\beta }_{l} {\pi }_{t-l}+\sum\limits_{l=0}^{p-1}{\gamma }_{l} {x}_{t-l}+Fourier-2+{\varepsilon }_{t}, {H}_{0}: {\gamma }_{0}=⋯={\gamma }_{p-1}=0$$

This tests exactly the thing the model needs — *does X's recent history improve the h-step-ahead forecast?* — at any p you choose. **Set p \= 6, independent of h.** From your own table, p=6 at N=50 requires \~20% ΔR² for the 20th edge: comfortably achievable. The p=12 row becomes irrelevant.

**Three mandatory implementation details:**

1. **HAC-robust Wald, not OLS F.** The residuals ε\_t are MA(h−1) by construction (overlapping cumulative targets). The OLS F over-rejects badly at h\>1. Use Newey–West with lag ≥ h−1 or Andrews automatic. **Without this the entire edge set is contaminated with false discoveries and BH is controlling nothing.** This is the second load-bearing catch in this section.

2. Because HAC is conservative relative to the invalid F, **the true ΔR² requirement is modestly higher than your table indicates** — perhaps 2–5 percentage points. Directionally this argues for the lower end of the N range, but it does not change the conclusion that BH power is not the binding constraint at 120 months.

3. Report p ∈ {3, 12} as registered sensitivity arms.

**2.6 Toda–Yamamoto: a uniform, prior-free replacement for ADF-then-difference**

Detailed in §1.3. The essential points: valid under unknown integration/cointegration order; applied identically to every pair with no belief input; costs one lag; **and it removes the per-fold ADF branch that was a live source of graph instability** (ADF power at n=120 remains modest against local alternatives, so per-fold transformation switching injects noise into edge composition across adjacent folds — directly degrading the Jaccard-stability diagnostic you are committed to reporting).

Note the clean separation: **Toda–Yamamoto governs edge construction only.** Model input features remain on the frozen Δlog/level-by-economic-class convention. Two objects, two purposes, one frozen rule each — not two competing rules for one object.

**2.7 Route A corrections — see §1.6**

(The shelter-⊄\-partition error and the learned-recombination-weights fix. Both are in Part A-4.)

**2.8 Stratification must be by target date, not origin date**

Your settled stratified reporting (2000–07 / 2008–19 / 2020–25) and the trimmed arm excluding 2020M3–M8 were both specified under h=1, where origin ≈ target. **At h=12 they diverge by a full year**, and the two stratifications answer different questions.

At h=12, forecast origins in 2020–2021 map to targets in 2021–2022 — the inflation surge, where 12-month headline peaked at 9.1% (June 2022). Every model will miss it. **The loss function will be dominated by 2021–22 *targets*, reached from 2020–21 *origins*.**

**Ruling: stratify by *target* date as primary** (the economically meaningful question is "when did the model fail?"), **and report the origin-date stratification alongside** (the operational question is "what information set was it working from?"). Restate the trimmed arm in target-date terms. Cost: one extra column.

Related, and worth pre-registering so it is not read as failure: with a 120-month rolling window, the fold trained 2010–2019 (low, stable inflation) forecasting 2020–2022 will fail catastrophically, and the fold trained 2013–2022 forecasting 2023–2024 will over-extrapolate. **That is the honest finding about rolling-window forecasting through a regime break, consistent with Stock & Watson's persistent/transitory variance-ratio result. Pre-register it.**





