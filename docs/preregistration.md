**PROJECT ABACUS — MASTER BLUEPRINT v5 (LOCKED)**

**Version 1.4, amended from v1.3 (frozen 2026-11-02T23:31:11Z)**

**PART A · FINAL-CUT PROPOSAL CHANGES (COMPLETE REDLINE)**

**Self-contained.** Every change from the approved proposal. Each entry: change · why necessary · why this approach · why not bloat · Maps to.

**A-1 · TARGET TRANSFORMATION AND FORECAST OBJECT**

**Change.** The forecast target is the annualized forward cumulative h-month log change of the NSA headline CPI index, applied uniformly at every horizon:

pi_h = (1200 / h) * [ ln P_(t+h) - ln P_t ], P = CPIAUCNS, h in {1, 3, 6, 12}

* Forecasts are direct (one model per horizon), never iterated. Never SA. Never backward-looking YoY. Any YoY figure in the report is a derived presentation of this object.

**Why necessary.** (i) NSA eliminates the seasonal-factor look-ahead — BLS re-estimates SA factors over the prior five years each January, so the "final" SA value for month t embeds data from t+1…t+60, while the NSA index is never revised. (ii) NSA eliminates two-sided-filter bias in the Granger network: X-13 is a symmetric filter that distorts estimated dynamic cross-correlation between series and can induce or destroy apparent Granger causality (Sims 1974; Wallis 1974). Mixing SA and NSA series is the worst configuration, introducing an artificial phase shift the screen reads as lead–lag. (iii) The cumulative specification is the only tractable object at h > 1.

**Why uniform across the ladder.** One target constructor, one MASE family, one benchmark specification, one transformation code path, across a 4-horizon × 2-supervision-arm × 5-graph-arm matrix. The cost — the h = 3 arm blurs the single-month transmission timing a bridge equation exploits — is accepted and disclosed in the methodology, because h = 1 preserves that test with zero loss (at h = 1 the object reduces exactly to 1200·Δlog P_{t+1}).

**Not bloat.** Two lines in the target constructor. It reduces work: no SA vintage retrieval for the target, and at h = 12 the deterministic seasonal cancels exactly.

**Attribution.** The project's own construction, consistent with but not copied from any single cited paper. Stock & Watson (2007) evaluate multi-horizon inflation forecasts in cumulative annualized terms and Atkeson & Ohanian's (2001) benchmark is defined on the trailing 12-month cumulative object. The Medeiros et al. (2021) attribution is withdrawn — their target is the single-month object π_{t+h}, with accumulated figures built from separately-produced direct forecasts.

**Maps to:** Build Plan Task 1.1.2a (answers it definitively); Proposal §3.4.3, §1.4; Build Plan Task 1.3.4.

**A-2 · OWN-HISTORY MECHANISM — OPTION C**

**Change.** CPI's own history enters through three paths:

CPI history ──► TCN(shared) ──► h⁰_CPI ──┬──► R-GAT ×2 ──► h²_CPI ──┐  
                                          │                          ├─► concat ─► MLP ─► g(·)  
                                          └────────  skip  ──────────┘  
predictors  ──► TCN(shared) ──► h⁰_j   ──► R-GAT ×2

pî_h(t->t+h) = AR/decomposition head (explicit, linear) + g( [ h⁰_CPI ‖ h²_CPI ] )

* Graph-node path — CPI remains a node, so in-edge attention is extractable for RQ3.

* Skip connection — bypasses message passing so persistence is not diluted by neighbour aggregation before reaching the decoder.

* Explicit linear AR/decomposition head — A-4.

* Initialise the AR head at the fold's in-sample OLS solution. Apply lower weight decay to the AR head than to g(·), so the linear component is the default and the graph must earn its contribution.

**Why necessary.** Without the skip, inflation persistence — the strongest available predictor — is smoothed through message passing before reaching the decoder, the documented failure mode of naive ST-GNNs on persistent series. With the skip plus AR head, the model can degenerate to a linear AR (g → 0) if the graph is uninformative, guaranteeing it cannot be badly beaten by the AR benchmark by construction. At ~109 labels against ~4,500 parameters (A-4, A-3), that guarantee is structural, not decorative.

**Why this approach.** Ordinary-node-only dilutes the AR signal; excluding CPI from the graph forfeits RQ3. Option C is the hybrid structure validated by the M4 winner (Smyl 2020, already in the proposal's reference list) and matches the econometric decomposition the cited ML literature supports.

**Not bloat.** One skip-tensor concatenation, one linear layer. It sharpens the central ablation — Arm 5 becomes literally "zero out h²," and the delta is the clean marginal value of relational structure over persistence.

**Mandatory consequence.** The model nests the AR/SARIMA benchmark, so plain Diebold–Mariano is invalid (degenerate loss differential under the null; Clark & West 2006). See A-14.

**Maps to:** Proposal §3.5.2; Build Plan Tasks 4.2.4, 4.2.5; Proposal §1.6.1.

**A-3 · WINDOW, STUDY PERIOD, HORIZON LADDER, CADENCE, PURGE, EMBARGO**

**Change.**

| Parameter | Setting |
| :---- | :---- |
| Training window | 120 months, rolling, fixed-width (not expanding) |
| Study period | 1990–2025. |
| Horizon ladder | h = 6 PRIMARY · h = 3 supporting sub-arm · h = 1 statistical-power arm · h = 12 descriptive-only arm. All four run OOS. |
| Fold cadence | Quarterly re-estimation · monthly forecast origins · monthly vintage slicing |
| Purge | Training origins t ∈ [win_start, win_end − h] |
| Embargo | E = max(3, h−1) months, applied after the purge boundary |
| Input lookback | May extend before the window start (inputs, not labels). Standard specification: up to 31 months. Arm 2 FFD lookback is l* months per series (A-6), bounded above by L_max — the 75th percentile of the measured unconstrained l* distribution across FFD-eligible series (A-6.3). L_max is derived from measurement on pre-2000 data, not asserted as a constant, and may exceed 31; it is not open-ended. The l*/d* determination uses each series' own available history back to its observation start (never 2000 or later), not a fixed shared development window. |
| Reporting | n_eff = T_oos/h reported per horizon, alongside every significance statistic |

* **Labels per fold:** h = 1 → 116 · h = 3 → 114 · h = 6 → 109 · h = 12 → 97.

* **Test origins:** 192 monthly test origins across 64 quarterly test folds (2010-01 to 2025-12). The 192 count includes origins whose label is realized after 2025-12 and therefore cannot be scored at that horizon, so the scoreable count and n_eff are reported per horizon: h = 1 → 191 scoreable, n_eff ≈ 191 · h = 3 → 189, n_eff ≈ 63 · h = 6 → 186, n_eff ≈ 31 · h = 12 → 180, n_eff ≈ 15. The validation period 2000–2009 supplies a further 120 monthly origins across 40 quarterly validation folds (fold ids 0 to 39), of which 39 / 39 / 38 / 36 folds carry scoreable origins at h = 1 / 3 / 6 / 12 under PR-3.14, reported separately and never pooled with the test figures.

**Why necessary.** 120 months roughly doubles Granger residual df versus 60 and roughly doubles effective labels. The horizon ladder resolves the central tension: the relational hypothesis is most plausible at medium horizons but n_eff collapses as T/h — h = 6 anchors, h = 1 supplies power, h = 12 supplies the best-prior descriptive result, h = 3 bridges. The embargo scales because targets are MA(h−1) overlapping by construction; a fixed 3 months is inadequate at h = 6 and h = 12.

**Why quarterly re-estimation.** Annual re-estimation leaves a fitted model and an estimated graph in service for up to eleven months, and an h = 12 label from the last origin of a fold year is realised twenty-four months after the fit. The forecast is therefore made from a model materially older than the data it is fed, which is not how a forecasting system is operated and which weakens the comparison against the benchmarks the success criterion names. Quarterly shortens the gap to two months. The cost is compute: at 64 quarterly test folds the run matrix is 14,080 fits against 5,720, and the budget holds at or below 30 s per fit. Expanding windows remain rejected because they break fold-comparability of the graph-stability diagnostic. Each quarter's edges are estimated at that quarter's first origin, so the backward leak that D-022 rejects within an annual fold does not arise.

**Why 1990.** Under a 120-month window the first origin cannot precede the study start plus ten years, so a 2000 start would put the first origin at 2010-01, which is the first test origin, and leave no validation period at all. A 1990 start is what makes a validation period possible. The study therefore runs 1990–2025: 1990–1999 supplies the initial training history and the two frozen pre-2000 determinations, 2000–2009 is the validation period at 120 monthly origins, and 2010–2025 is the test period at 192. n_eff at h = 12 falls to roughly 15, below the figure an earlier version of this section called insufficient for inferential claims. That is accepted rather than overlooked: Amendment 1 makes h = 6 the sole gating horizon and PR-15.5 makes the h = 12 arm descriptive rather than inferential, so no claim rests on the count that falls furthest.

**Not bloat.** Window length and embargo are config integers. The horizon ladder reuses the identical pipeline — Proposal §3.6.4 already specifies that pipeline, edges and baseline panel are reused unchanged at each horizon.

**Maps to:** Proposal §3.4.5, §3.6.4, §3.8; Build Plan Tasks 2.1.1, 2.1.2, 2.1.3, 6a.2.1.

**A-4 · AR/DECOMPOSITION HEAD, TCN, AND ROUTE-A COMPONENT HANDLING**

**Change — architecture sizing by horizon:**

| Component | h = 1 | h = 3 | h = 6 (primary) | h = 12 |
| :---- | :---- | :---- | :---- | :---- |
| AR head terms | 3 lags Δlog; π¹²_{t−12→t}; 12m trailing SD; Fourier-2 | π³_{t−3→t}; π¹²_{t−12→t}; 12m SD; 3 lags Δlog; Fourier-2 | π⁶_{t−6→t}; π¹²_{t−12→t} (the AO term); 12m trailing SD; 3 lags Δlog; Fourier-2 | Same as h = 6; Fourier retained though near-redundant **[Amended by PR-10.3 under Amendment 4: at every horizon the short-lag count (1, 3 or 6) and the SD window (6 or 12 months) are tuned as six joint head profiles; 3 lags and 12 months are the baseline.]** |
| TCN receptive field | 13–15 mo (kernel 3, dilations {1,2,4}) | 18–24 mo | 24–31 mo (kernel 3, dilations {1,2,4,8}) | 24–31 mo, hard cap 36 |
| Hidden width | 16 starting default (A-10) | — | — | — |

**Change — CPI component handling (Route A):**

* Core, food and energy CPI are not candidate nodes and do not count toward N. They are headline's own components by definition — the same epistemic category as CPI's own history. A Granger test between headline and its own component tests arithmetic, not economics, and would pass BH near-mechanically, making the components dominant attention hubs for a trivial reason and contaminating RQ3.

They enter through a skip-style bottom-up decomposition path, architecturally identical in spirit to the AR head:

* **Partition (3-way, exact, the only partition):** {Core CPILFENS, Food CPIUFDNS, Energy CPIENGNS}. Shelter remains embedded inside Core. Each component's own cumulative h-month change is forecast; the three are recombined and fed to the output alongside the graph residual.

* **Recombination:** a learned linear layer (3 parameters, optionally simplex-constrained to be non-negative and sum to one), fitted in-sample per fold. NOT hard-coded BLS relative-importance weights.

* Components are NOT auxiliary multi-output targets (A-11).

* Components are not fractionally differenced in any arm.

**Why the 3-way partition.** BLS core = all items less food and energy, so shelter ⊂ core; a weighted sum over {core, food, energy, shelter} double-counts shelter and cannot reconstruct headline for any weight vector summing to one. The 3-way partition is exact and uses only canonical series.

**Why learned recombination.** Relative importances are revised annually (biennially pre-2023, decennially pre-1998), so current weights in a 2005 fold are a look-ahead, and PIT relative-importance tables are real extra infrastructure. A learned layer is prior-free, automatically point-in-time, requires no external data source, absorbs the log-aggregation approximation error, and reuses the AR-head mechanism.

**Why the deeper TCN at medium horizons.** Medium-horizon forecasting requires longer memory. Supplying the AO term and trailing volatility directly — rather than hoping a 30-month TCN infers them from ~109 observations — is a large efficiency gain in a supervision-scarce regime and captures the UC-SV insight without building UC-SV.

**Cascade.** The deeper TCN raises shared parameters from ≈3,000 to ≈4,200–5,000 at width 16. With 109 labels at h = 6, the CPI-only arm runs at a labels-to-parameters ratio of ≈0.024.

**Not bloat.** Five scalars in the AR head, one extra dilation layer, one 3-parameter recombination layer.

**Maps to:** Proposal §3.5.2; Build Plan Tasks 4.2.1, 4.2.5; new sub-task under Step 4.2 for the decomposition head.

**A-5 · VINTAGE-AVAILABILITY GATE AND MASKING RULE**

**Change.** At Task 1.1.4, programmatically retrieve the first-vintage date for every candidate. Frozen decision rule:

| Series class | Rule |
| :---- | :---- |
| Never-revised market prices (WTI, gasoline, natural gas, rates, breakevens, gold) | Use the observation series directly. Hash on first pull so any later restatement is detected rather than silently absorbed. |
| Revision-prone releases, first-vintage ≤ fold origin | Retrieve the vintage as of the forecast origin. |
| Revision-prone releases, first-vintage > fold origin | Feature MASKED (absent) for that fold. Never substituted with latest-revision values. Node presence logged per fold. **[Superseded by PR-4.3 under Amendment 3: the oldest-vintage proxy replaces masking.]** |
| Study start | max(1990, earliest date at which ≥80% of the candidate pool has vintage coverage) **[Superseded by PR-3.2 under Amendment 3: study start = 1990; coverage is a measurement, not a gate.]** |

* **Retrieval mechanics.** One get_series_all_releases call per series returns the full (reference_date × vintage_date) matrix; persist, hash, slice locally at every origin. O(N), not O(F·N) — roughly 30 API calls.

* **Additional masking trigger, Arm 2 only.** A series whose FFD transform requires l* months of lookback is absent from Arm 2 for any fold whose input window begins before (series observation start + l*). Because l* is now capped at L_max (A-6.3) rather than open-ended, this trigger is bounded by construction. This uses the identical masking machinery; no new mechanism. Arm 2 node-presence counts are reported per fold alongside Arm 1's.

* **FFD eligibility floor, Arm 2 only.** An otherwise-FFD-eligible series requires at least 84 months (7 years) of its own observed history strictly before 2000 to enter the d*-search at all. Below that floor the series skips the search entirely and takes d = 1 — identical to Arm 1's treatment. Automatic, no exceptions, no case-by-case override.

**Why necessary.** This supersedes Proposal §3.4.1's "fall back to latest-vintage values" rule, a live leakage channel for any revision-prone release. It is also the gate determining whether the 120-month window with a 1990 start is achievable — ALFRED archives what FRED archived, and coverage is highly series-specific. **[Superseded by PR-3.2 under Amendment 3: this is no longer a gate.]**

**Why masking, not backfilling.** Backfilling imports exactly the look-ahead the project exists to prevent. Masking is leakage-free, prior-free, and reuses the masked-loss/staleness machinery already built at V1. **[Superseded by PR-4.3 under Amendment 3; see amendment item 2 for the oldest-vintage proxy and its five control steps.]**

**Not bloat.** Reuses existing infrastructure and removes a fallback branch.

**Maps to:** Proposal §3.4.1, §3.9; Build Plan Tasks 1.1.4, 1.2.1, 1.2.3.

**A-6 · EDGE CONSTRUCTION — COMPLETE REPLACEMENT OF THE MACRO→MACRO PROCEDURE**

**Change.** Replace the proposal's ADF-per-fold → BIC-lag → OLS Granger F → BH procedure with the following. Toda–Yamamoto is dead: its validity guarantee is proven for a levels VAR augmented to p + d_max lags, and does not transfer once the dependent variable becomes the differenced, overlapping, transformed π^h object.

**A-6.1 · Common specification (both Granger arms)**

pi_h(t->t+h) = a + SUM_(l=0..p-1) b_l * pi_(t-l) + SUM_(l=0..p-1) g_l * x_(t-l)(.) + Fourier-2 + e_t

H0 : g_0 = ... = g_(p-1) = 0

| Element | Specification |
| :---- | :---- |
| Lag order | p = 6, fixed ex ante, decoupled from h. PERMANENT — never tuned, never searched, not a hyperparameter (A-10). BIC-then-report-F is prohibited: the p-value is not uniform under the null when the lag was chosen on the same data, and BH would control nothing. |
| Seasonal controls | Fourier-2 (4 terms) in EVERY equation, EVERY pair, EVERY horizon, BOTH arms. PERMANENT — never tuned (A-10). |
| Test statistic | HAC-robust Wald, Newey–West, bandwidth L = max(h−1, 4). Mandatory: residuals are MA(h−1) by construction and the OLS F over-rejects badly. **[Amended by PR-7.3 under Amendment 4: at h = 1 the edge test uses the HC3 Wald statistic with a restricted wild bootstrap reference.]** |
| Test family | All ordered pairs, minus construction-overlap pairs (A-9), minus CPI components (Route A, A-4). Quarterly candidates tested at p_q = 2 in a separately-labelled low-power sub-family. m = 860 at N = 30. |
| Multiplicity | BH q = 0.05, primary and permanent. No switching rule. BY (Benjamini–Yekutieli) survivor counts reported as a zero-cost standing diagnostic. |
| Per-fold estimation | Edges re-estimated for every fold from that fold's training window only. |
| Empty-graph fallback | The proposal's own minimal nearest-neighbour correlation graph, unchanged. Trigger rate reported per fold. |

* Arm 2 runs its own fully independent BH correction pass across the same m = 860 candidate pairs, entirely separate from Arm 1's. Pooling the two arms' p-values into one family would make the arms non-comparable.

**A-6.2 · Arm 1 transformation — frozen ex-ante standard differencing**

One stationarity determination per series, made once, on the 1990–1999 isolated development sample only — using each series' own available history back to its observation start, never touching 2000 or later. Never on the full span; never per fold; never touching true OOS data.

**Frozen rule:** ADF with constant, lag order by AIC up to 12, reject at 5% ⇒ levels; fail to reject ⇒ first differences (Δlog for price/quantity indices, first difference for rates and diffusion indices). Where ADF and KPSS disagree, default to differencing.

Written into the frozen configuration dictionary at Task 1.1.4 and never re-evaluated.

* Applied uniformly to every pair, every fold, every horizon.

**A-6.3 · Arm 2 transformation — MLDP fixed-width-window fractional differencing**

**Operator.** For series X_t and real d:

X~*t = SUM*(k=0..l*) w_k * X_(t-k), with w_0 = 1, w_k = -w_(k-1) * (d - k + 1) / k

* At d = 1 this collapses to the ordinary first difference; at d = 0 it is the identity.

**FFD truncation.** The infinite sum is truncated at the smallest lag l* such that |w_{l*}| < τ, with τ = 10⁻⁴, fixed. This produces a finite fixed-width window applied uniformly across the sample, avoiding the expanding-window method's non-stationary behaviour near the sample start. l* is computed per series from the recursion and reported in the configuration dictionary and in the fold-wise diagnostics. τ remains the decay-rate definition and is never tuned; what is new in v5 is that the l* it implies is bounded above by L_max, defined mechanically below.

**Eligibility, two conditions, both mechanical:**

* **Economic class.** Applies to the same economic class Arm 1 would otherwise first-difference — price and quantity indices. Rate and diffusion-index series are unaffected and enter Arm 2 identically to Arm 1. Marked per-series in Part C.

* **History floor.** The series must have at least 84 months (7 years) of its own observed history strictly before 2000. A series below that floor skips the d*-search entirely and takes d = 1 — identical to Arm 1's treatment for that series. Automatic; no exceptions, no case-by-case override.

* **Step 1 — unconstrained measurement, run once.** For every series clearing both eligibility conditions, run the ADF-search with no lookback cap, using the standard MLDP recursion at τ = 10⁻⁴ and using that series' own full available history up to 1999-12 — not a shared fixed 1990–1999 window. Record each series' natural d* and the l* that d* implies.

* **Step 2 — L_max, set by a pre-committed mechanical rule.** L_max = the 75th percentile of the resulting l* distribution across all eligible series. The formula is fixed before any of these numbers are seen, so no discretion enters once they arrive; the 75th-percentile convention is not newly invented here — it reuses the retention cutoff already established at Build Plan Task 3.2.3.

* **Step 3 — joint-constrained ADF-search for d*, locked:*\*

  * Compute X^(d)_t via FFD across the grid d ∈ {0.00, 0.05, 0.10, …, 1.00}, fixed.

  * For each d, run the identical ADF specification frozen for Arm 1 — constant term, AIC lag order up to 12 — against X^(d)_t.

  * d* = min{ d ∈ grid : ADF rejects the unit-root null at 5% AND l*(d) ≤ L_max }.

* If no d ≤ 1 satisfies both conditions, fall back to d = 1 — identical to Arm 1's treatment for that series. The procedure always produces a usable stationary series.

* Whether the L_max constraint was binding for a given series is recorded and reported (A-16c).

d* is determined once, on pre-2000 data only — each series using its own available history up to 1999-12 — frozen into the configuration dictionary exactly as Arm 1's binary flag is frozen — never re-estimated per fold, never touching true OOS data.

* **Scope of the transform within Arm 2.** FFD applies to the predictor series representation throughout Arm 2 — both the Granger-screen regressors and the ST-GNN's predictor node features. The target is never fractionally differenced in any arm. The AR head and the decomposition head remain on the standard specification in every arm.

* **Power characterization.** The analytic required-ΔR² derivation is driven by the HAC variance-inflation factor arising from the target's MA(h−1) overlap structure — a function of h and residual overlap, not of how predictor regressors are transformed upstream. It transfers to Arm 2 unmodified. No separate derivation is produced.

* **Disclosed limitation, Arm 2.** Fractionally differenced regressors retain more persistence than d = 1 regressors. In overlapping-target predictive regressions, persistent regressors can produce finite-sample size distortion in the liberal direction (Valkanov 2003; Ferson, Sarkissian & Simin 2003). Because d* is frozen ex ante and never selected per-test, the selection-induced p-value invalidity that rules out BIC-then-report-F does not apply here. Any residual liberality is visible in Arm 2's survivor counts relative to Arm 1's and is bounded in interpretation by the density-matched Arms 3 and 4. Disclosed and accepted.

* **Disclosed limitation, both Granger arms.** Uniform integer differencing in Arm 1 omits the error-correction term for genuinely cointegrated pairs (Engle & Granger 1987), a false-negative risk. Arm 2 exists precisely to bound this empirically: if memory preservation matters, Arm 2 finds edges Arm 1 misses. This supersedes the standalone Johansen count, which is cancelled.

**A-6.4 · Why this specification**

**Why necessary.** Five items are correctness fixes: (i) BIC-then-F invalidates BH; (ii) the OLS F over-rejects at h > 1 because of overlapping-target MA(h−1) residuals; (iii) the contemporaneous target tests the wrong object; (iv) per-fold ADF at n ≈ 120 has weak power against local alternatives, so per-fold transformation switching injects noise directly into the adjacent-fold Jaccard stability diagnostic; (v) TY cannot compose with the horizon-matched target.

**Why frozen-decision over TY and over per-fold estimation.** TY is structurally incompatible. Per-fold ADF produces flip-flop instability. Freezing removes a code path rather than adding one. Freezing on the development sample rather than the full span mirrors the isolation the Build Plan already applies to hyperparameter tuning (Task 6a.1.1) and the proposal already applies to PCA and feature scaling (§2.5). **[Corrected under Amendment 4: tuning now runs on the 2000 to 2009 validation period (PR-3.9), so the analogy to Task 6a.1.1 no longer holds; the isolation argument stands on its own.]**

**Why FFD via ADF-search rather than GPH.** GPH's spectral bandwidth at n ≈ 110–180 monthly observations is m ≈ n^0.5 ≈ 10 points — unreliable. ADF-search reuses machinery already accepted at this sample size, and freezing d* once per series eliminates per-fold drift.

**Why L_max is measured rather than asserted.** τ = 10⁻⁴ alone leaves l* unbounded, which for low-d series implies lookback windows of hundreds of months the monthly history does not contain. A single asserted constant in the other direction (l* fixed at 120 for every series) overcorrects: it imposes a 240-month total history requirement — 120 lookback plus the 120-month training window — on every series regardless of its own persistence, which would mask boundary-constrained series out of Arm 2 for the entire study period. Any hand-picked constant (31, 36, 60, 120) is an unmeasured placeholder passed off as derived — the precise failure mode this specification eliminates everywhere else. The joint-constrained search instead lets each series use exactly as much memory as its own measured persistence justifies, capped at a ceiling read off the observed distribution. Committing to the percentile formula before the numbers are seen preserves the same discipline that forbids BIC-then-report-F: the rule is fixed ex ante, and only its arithmetic is completed later. Measuring on each series' own pre-2000 history rather than a shared 120-month block costs nothing in leakage terms — all of it precedes the first OOS origin — and materially improves the reliability of the estimate for long-history series.

**Why a real validation period.** The previous design made 1990–1999 an isolated development sample and tuned inside it on sub-windows of two to five years. Those sub-windows do not resemble the ten-year rolling window the test folds use, so the tuning did not transfer: the method tuned was not the method tested. The validation period is therefore 2000–2009, forecast from rolling windows ending before each validation origin, under the same geometry as the test folds. 1990–1999 remains the training history those windows draw on, and keeps the two frozen determinations that must sit on pre-2000 data: the Arm 1 stationarity classification and the Arm 2 d\*/L_max search. The test period is 2010–2025 and is never touched by tuning. The cost is n_eff: the test period falls from 26 fold years to 16, test origins from 312 to 192, and n_eff at h = 6 from roughly 51 to roughly 31. This is accepted because Amendment 1 made h = 6 the sole gating horizon and h = 12 descriptive-only, so the count that falls furthest carries no inferential weight, and because a tuning procedure whose results do not transfer is worth less than the origins it costs.

**Not bloat.** Removes: the per-fold ADF step, the per-fold differencing branch, the BIC lag search, the standalone Johansen diagnostic. Adds: one covariance-estimator swap, four seasonal regressors, one frozen flag list, one outer loop of 20 ADF calls per eligible series.

**Maps to:** Proposal §3.5.1 (supersedes the macro→macro paragraph in full); Build Plan Tasks 3.1.1, 3.1.2, 3.1.3, 3.4.1, 2.2.4, 1.1.4.

**A-7 · GRAPH ABLATION ARMS — FIVE, ALL STATISTICAL, NO PRIORS**

**Change.** The pipeline-prior edge graph is withdrawn permanently — it imposes edge existence and direction ahead of any test, violating Subproblem 2's requirement that structure be recovered rather than imposed. Replaced by a five-arm, entirely statistical grid, all arms fold-identical:

| Arm | Construction | What it isolates |
| :---- | :---- | :---- |
| 1 | Granger-BH, standard differencing (A-6.2) | The primary hypothesis |
| 2 | Granger-BH, MLDP fractional differencing (A-6.3), otherwise identical to Arm 1 — same HAC-Wald, same BH pass (independent), same p = 6, same Fourier controls | Whether preserving fractional memory finds more or better edges than full differencing |
| 3 | Correlation-matched: thresholded lead-lag Spearman, threshold set per fold so edge count matches Arm 1's survivor count | Whether the Granger estimator specifically is the bottleneck |
| 4 | Rewired-matched: random rewiring preserving Arm 1's degree sequence | Whether estimated structure beats matched-density noise |
| 5 | No graph: TCN + AR/decomposition head only | Whether any relational structure helps at all |

* Density matching in Arm 3 is mandatory — without it, Arm 3 vs Arm 1 conflates estimator choice with sparsity.

* Relational structure is credited only if the estimated graph beats both Arm 4 and Arm 5 (Proposal §3.6.6, extended from two controls to three).

**Not bloat.** Arm 3 pulls forward code the proposal already specifies for corporate↔corporate edges at V4 (Build Plan Tasks 3.3.1–3.3.2) and already specifies as the nearest-neighbour fallback. Arm 2 is an outer loop around existing ADF machinery.

**Maps to:** Proposal §3.6.6; Build Plan Tasks 3.3.1, 3.3.2 (pulled forward), 6a.2.3.

**A-8 · CANDIDATE POOL — 30 NODES, UNCONDITIONAL, MECHANICALLY SELECTED**

**Change.** Candidate pool = 30 series (Part C), the global union of every candidate named anywhere in this review, filtered only by mechanical criteria: ALFRED-native (or FRED-mirrored with no new infrastructure) · adequate observation history · vintage availability per A-5 · NSA variant available or a justified A-12 exception. No literature-belief filter is applied at any point.

* N = 30 is unconditional. It rests on the analytic required-ΔR² derivation plus the retained N-sensitivity arm (N = 20 and N = 40, Arm 1 only, primary horizon, real-data OOS).

* Reinstated on no-priors grounds (previously excluded on weak-literature-evidence alone): M2, EPU, gold, T10Y3M, FEDFUNDS, RSAFS, TCU, PAYEMS.

* Mechanical reduction rule, applied in this order if Task 1.1.4 verification forces a reduction: (1) vintage-unavailable for >25% of folds; (2) NSA variant unavailable and no justified A-12 exception; (3) construction-overlap degree ≥ 3; (4) observation history < 120 months at study start; (5) reverse order of the Part D preference ordering.

**Why 30.** (i) Monthly U.S. macro panels are well approximated by ~8 factors (McCracken & Ng 2016), so beyond ~25–30 economically distinct series the marginal node is factor-redundant and message aggregation converges toward a noisy leading principal component; (ii) required ΔR² rises with N; (iii) Occam. Why not fewer: no-priors forbids trimming the literature's union on belief.

**Not bloat.** 30 configuration-dictionary entries.

**Maps to:** Proposal §3.4.1 (amends "approximately 30 to 50" to a specified 30), §3.4.5; Build Plan Tasks 1.1.1a, 1.1.4.

**A-9 · CONSTRUCTION-OVERLAP RULE**

**Change.** A pair (X, Y) is flagged construction-overlapping iff one series is a definitional or mechanical input to the other's construction. Flagged pairs are excluded from the Granger test family in both Granger arms. Both nodes are retained in the graph and in message passing. List frozen at Task 1.1.4, published in the report appendix.

| Pair | Basis |
| :---- | :---- |
| TCU ↔ INDPRO | TCU = industrial production ÷ capacity index |
| T10Y3M ↔ GS10; T10Y3M ↔ TB3MS | T10Y3M = GS10 − TB3MS by definition |
| CFNAI ↔ {INDPRO, UNRATE, PAYEMS, RSAFS, HOUST} | CFNAI is a principal component of ~85 series including these |
| PERMIT ↔ HOUST | Same Census survey; permits→starts is definitional sequencing |
| Median CPI ↔ Trimmed-mean CPI | Order statistics of the identical monthly component cross-section |
| Sticky-price CPI ↔ Median / Trimmed-mean CPI | Weighted subset of the same component cross-section |
| AHETPI ↔ CES0500000003 | Nested CES employment aggregates |
| WTI ↔ Brent | Same physical commodity, arbitrage-linked |
| PALLFNFINDEXM ↔ PFOODINDEXM | Food index is a component of the all-commodity index |
| MICH ↔ Michigan 5–10yr | Same survey instrument, nested horizons |
| UNRATE ↔ PAYEMS: NOT flagged | CPS household vs CES establishment — the relationship is economic, not definitional |

**[Amendment 4: the table is the rule applied to the original candidate list. The pairs in force are the 5 with both series in the frozen 30-node set: PERMITNSA ↔ HOUSTNSA, Median CPI ↔ Trimmed-mean CPI, Sticky-price CPI ↔ Median CPI, Sticky-price CPI ↔ Trimmed-mean CPI, and PALLFNFINDEXM ↔ PFOODINDEXM (`construction_overlap_pairs` in `config/frozen_series_config_v1.json`; D-026). Each of the other 11 flagged pairs names a series outside the node set, so it never enters the test family. m = 860 follows: 870 ordered pairs less 10.]**

**Why necessary.** The identical argument that excludes CPI components: a Granger test between two series where one is definitionally constructed from the other tests arithmetic, not an economic hypothesis, and will pass BH near-mechanically. Without the rule, TCU→INDPRO and T10Y3M→GS10 become dominant attention hubs for trivial reasons, contaminating RQ3.

**Why exclude the pair, not the node.** Excluding the node would be belief-based selection. Excluding the pair removes only the arithmetic test while preserving every genuine economic test the node participates in. It also reduces the multiplicity burden.

**Not bloat.** A frozen list of ~15 pairs and one set-membership check. **[Corrected under Amendment 4: the frozen list carries 5 pairs.]**

**Maps to:** Proposal §3.5.1; Build Plan Tasks 1.1.4, 3.1.2, 3.1.3.

**A-10 · HYPERPARAMETER POLICY VS FROZEN STATISTICAL PARAMETERS**

**Change.** This distinction is load-bearing and is stated explicitly wherever either class of parameter appears.

| Class | Members | Treatment |
| :---- | :---- | :---- |
| Genuine neural-network hyperparameters | λ (multi-output weight), hidden width | Starting defaults λ = 0.2, width = 16. Final operating values set through ordinary hyperparameter tuning during normal model development on the 2000–2009 validation period (PR-3.9), forecast from rolling windows ending before each validation origin under the same geometry as the test folds. Shorter inner windows are not used. The previous design tuned on sub-windows of 60–84 months inside the 1990–1999 sample because a full 120-month inner window fits barely one cycle in a ten-year block; that constraint disappears once tuning runs on its own period, and a tuning result obtained under a geometry different from the test folds does not transfer. This stays proportionate to what is being confirmed: two coarse, already-argued defaults, not a blind high-dimensional search. Not a separately named, separately costed pre-registered exercise. No contingency ladder beyond PR-18.5's recorded reduction. **[Amended by PR-11.1 under Amendment 4: eight settings are tuned, by the staged search PR-11.1 describes. The sentence "Not a separately named, separately costed pre-registered exercise" is withdrawn: the search is named in PR-11.1, costed in PR-18.5 and pre-registered by Amendment 4; see Amendment 4, item 1. On "No contingency ladder": two de-escalation scenarios are pre-specified and inactive; see Amendment 4, item 4.]** Note: this boundary intentionally overrides the Build Plan's generic Task 6a.1.1 "2000–2015 sub-sample" default for the CPI wave (A-6.4). |
| Frozen statistical parameters — NOT hyperparameters, NEVER tuned | p = 6 (Granger lag order); Fourier-2 (seasonal control specification) | Frozen by argument, permanently. Both are inputs to the same hypothesis test whose p-values feed the BH correction. Adaptive selection of either — by any mechanism, including a development-sample search — breaks BH's p-value uniformity assumption, the identical failure mode that invalidates BIC-then-report-F lag selection. |

**Why necessary.** λ and hidden width enter only the loss function and never a reported p-value; searching them is ordinary practice. p and the seasonal specification enter the null distribution of every Granger test in the family; searching them contaminates every p-value BH then operates on. The line is drawn at whether the parameter touches a p-value. **[Amendment 4: the minimum Granger residual df is tuned by forecast loss and decides which pairs enter the BH family; PR-11.3 carries the caveat.]**

**Not bloat.** It is a policy statement that removes two pre-registered exercises. **[Amended under Amendment 4: the hyperparameter search is now a pre-registered exercise, named in PR-11.1 and costed in PR-18.5, so this sentence no longer holds for it; see Amendment 4, item 1.]**

**Maps to:** Proposal §3.5.1, §3.5.3; Build Plan Tasks 1.1.6, 3.1.2, 6a.1.1, 6a.1.2, 6a.1.3.

**A-11 · SUPERVISION — MULTI-OUTPUT vs CPI-ONLY, CO-PRIMARY A/B**

**Change.** Both arms run at every configuration; both reported; neither designated primary in advance; neither selected after the fact based on which wins. A/B testing, not model selection.

L = L_CPI + lambda * (1/N) * SUM_(j in candidates) L_j^standardised, lambda = 0.2 starting default

* Auxiliary targets standardised per node by training-window SD before weighting. Mandatory correctness requirement — unstandardised, the auxiliary loss is dominated by whichever node has the largest variance and λ is uninterpretable.

* Per-node auxiliary out-of-sample R² reported as a diagnostic.

* CPI components are NOT auxiliary targets. Under Route A they are already supervised — their forecast errors propagate into the CPI loss through the recombination layer. Adding them separately would supply a second, differently-weighted gradient on the same parameters with the relative weighting set arbitrarily by λ: an identification problem in the loss, not merely redundancy.

* λ is tuned as an ordinary hyperparameter (A-10), not as a dedicated pre-registered grid exercise.

**Why necessary.** The claim that multi-output is "the single highest-leverage change available" is retracted; it is the highest-expected-value untested change. The sensor-network precedent (Graph WaveNet, DCRNN, STGCN) comes from hundreds-to-thousands of homogeneous nodes — a materially different regime from 30 heterogeneous, differently-scaled macro series, where negative transfer is live.

**Not bloat.** A mask-bit flip; the masked multi-task loss already supports both (Build Plan Task 4.3.1). It makes H2 testable within V1 rather than deferred.

**Maps to:** Proposal §3.5.2, §3.6.5; Build Plan Tasks 4.3.1, 6a.2.1, 6a.2.2.

**A-12 · SEASONALITY — NSA UNIFORM, WITH A JUSTIFIED EXCEPTION AND A TWO-ITEM DISCLOSURE**

**Change.**

* NSA for the target and every predictor with a genuine NSA variant.

* Fourier-2 (4 terms) as a uniform control in EVERY Granger equation, EVERY pair, EVERY horizon, BOTH Granger arms. Permanent, never tuned (A-10).

* Fourier-2 as node features on the CPI/decomposition head and every seasonal predictor node. At h = 12 the target's deterministic seasonal cancels exactly, making the CPI-head terms near-redundant; retained anyway — four zero-coefficient regressors cost nothing and removing them would be a special case.

* The Fourier-vs-dummies sensitivity is cancelled. Fourier-2 is permanent.

**SA-exception rule:**

* Verify at Task 1.1.4 whether NSA variants exist for MEDCPIM158SFRBCLE, TRMMEANCPIM158SFRBCLE, CORESTICKM159SFRBATL. If they do, use them and no exception arises.

**If none exist:** include the SA series, on the grounds that their documented predictive edge over core CPI for future headline at 12–36 months (Bryan, Cecchetti & Wiggins 1997; Meyer, Venkatu & Zaman 2013; Bryan & Meyer 2010; Smith 2004) is the best horizon match in the pool.

**TCU exception test:** if no NSA variant exists, DROP TCU rather than break the rule — Tier-2 evidence does not justify the exception, and INDPRO carries substantially the same real-activity channel with an NSA variant.

* **Two-item disclosure package where the exception is granted:**

**(i)** Pre-registered limitations text: "Three candidate series are published seasonally adjusted only. Their inclusion breaks this study's NSA-uniform rule. Fourier controls in every Granger equation address shared deterministic seasonality but do not address the two-sided-filter phase distortion identified by Sims (1974) and Wallis (1974), under which a symmetric seasonal-adjustment filter applied to one member of a pair can induce or suppress apparent lead–lag structure. This residual risk is accepted and disclosed. The direction of the resulting bias is not signable a priori."

**(ii)** Diagnostic tabulation: edges involving SA-exception series flagged and separately tabulated within the standing fold-wise graph diagnostics. Zero incremental cost.

* The with/without SA-block full re-run is cancelled.

**Maps to:** Proposal §3.4.1, §3.5.1, §3.9; Build Plan Tasks 1.1.4, 1.1.6, 1.3.4, 3.1.2.

**A-13 · BENCHMARK PANEL — XGBOOST PULLED FORWARD TO V1+**

Change — mandatory, all reported at every horizon, all on identical folds, vintages, and target object:

| Benchmark | Definition | Note |
| :---- | :---- | :---- |
| Matched-horizon random walk | π̂ = (1200/h)[ln P_t − ln P_{t−h}] | The MASE denominator |
| Atkeson–Ohanian | π̂ = 100[ln P_t − ln P_{t−12}], fixed 12-month trailing, at every h | Distinct from the matched RW at h = 1, 3, 6. Coincides only at h = 12. |
| Seasonal naive | π̂^h_{t→t+h} = π^h_{t−12→t−12+h} | Same calendar window one year prior |
| Gasoline–oil bridge regression | AR terms + monthly-average gasoline + monthly-average WTI, OLS | The Knotek–Zaman-style comparison |
| SARIMA | Univariate, no exogenous regressors | The proposal's original classical baseline |
| XGBoost — V1+, built before V2 work begins | One configuration: the full 30-node lagged candidate pool. Evaluated on the same OOS folds, same horizons, same inference protocol as everything else. CPU; outside the GPU budget. **[Amended by PR-14.3 under Amendment 4: "one configuration" reads "one feature pool"; 13 XGBoost profiles, 6 bridge profiles and 4 SARIMA order rules are tuned on validation folds only.]** | The proposal's operational success criterion — beating a wide-feature tree ensemble — is now a V1 test, not a V3 promise. Non-nested vs the ST-GNN ⇒ DM+HLN applies (A-15). |

**Why one configuration, not two.** The previously specified information-matched configuration — XGBoost restricted to Arm 1's surviving neighbour set per fold — is dropped. It hands XGBoost a feature set already filtered by a screen this design itself acknowledges is underpowered at N = 30, h = 6, denying XGBoost precisely the variables the screen was too weak to detect for reasons unrelated to those variables' actual usefulness. Any apparent ST-GNN advantage under that setup would be partly an artefact of that handicap rather than evidence of architectural superiority. It is also redundant: whether the graph specifically helps is answered more cleanly by Arm 5 (no-graph ablation within the same architecture), without introducing a second confound across model families. The full-pool configuration is the fair, apples-to-apples test of the operational success criterion (PR-1.5) and matches the original project's own stated reasoning for a wide-feature XGBoost baseline.

**Recommended, not mandatory:** UC-SV (Stock & Watson 2007). Build late in the schedule if time allows. If a resourcing conflict arises between UC-SV and XGBoost, XGBoost takes priority.

**Why necessary.** Proposal §3.6.3 as written compares the ST-GNN against "the random walk" only — a substantive gap. Beating SARIMA establishes nothing. The AO ≢ matched-RW distinction is material: at h = 1 the matched RW is weak and MASE will look flattering; at h = 12 AO is strong and hard to beat, so both ratios must be reported at every horizon for the ladder's results to be comparable across h.

**Not bloat.** Four of the six mandatory benchmarks are ≤20 lines each; SARIMA and XGBoost already exist in the Build Plan (Tasks 5.1.1, 3.2.2, 5.2.1, 5.2.2) and are pulled forward, not newly created.

**Maps to:** Proposal §3.6.1, §3.6.3; Build Plan Tasks 3.2.2, 5.1.1, 5.2.1, 5.2.2 (all pulled forward to V1+), 6a.2.4.

**A-14 · METRICS**

| Metric | Specification |
| :---- | :---- |
| MASE (headline) | Denominator = matched-horizon random walk on the target object, computed in-sample per fold. Median-of-folds reported alongside mean. |
| Ratio vs AO | Reported separately at every horizon — distinct from MASE except at h = 12 |
| RMSE, MAE | On the target scale |
| Directional accuracy | sign(π^h_{t→t+h} − π^h_{t−h→t}) — inflation acceleration. Never the sign of the YoY level change (a constant "positive" forecast scores ~97% on U.S. data and the metric carries no information). |
| Seed aggregation | Ensemble-mean forecast metrics primary — average the 5 seeds' predictions first, then compute the error once. Per-seed dispersion reported alongside. **[Amended by PR-15.6 under Amendment 4: validation-period tuning averages 3 seeds; the out-of-sample run keeps 5.]** |
| n_eff | Reported with every significance statistic, n_eff ≈ T_oos/h |

**Why necessary.** Proposal §3.6.2's directional-accuracy definition is degenerate. The ensemble-mean convention is the honest deployment object. n_eff is the only defence against over-reading an h = 12 result with ~15 effective observations.

**Maps to:** Proposal §3.6.2; Build Plan Tasks 6b.1.1, 6b.1.2.

**A-15 · INFERENCE**

* Giacomini–White (2006) primary — valid for nested models under a fixed rolling window, which this design uses.

* Clark–West MSPE-adjusted for the nested AR/SARIMA comparison.

DM + Harvey–Leybourne–Newbold retained for genuinely non-nested comparisons — which now includes ST-GNN vs XGBoost in V1 (A-13), understood as the single full-30-node-pool XGBoost configuration, as well as ST-GNN vs UC-SV if built.

* All HAC variance estimators use bandwidth L ≥ h−1.

**Direction guard:** a significant difference whose sign favours the baseline is reported as a significant loss, never a win.

* Holm–Bonferroni and the 90% Model Confidence Set remain V5-scope per the Build Plan.

**Why necessary.** The AR head (A-2) makes the ST-GNN nest the AR/SARIMA benchmark. Under the null the loss differential is degenerate and DM is not asymptotically normal (Clark & West 2006). The test specified in Proposal §3.6.3 is invalid for the architecture specified in §3.5.2 — an internal inconsistency in the approved proposal, not a preference.

**Not bloat.** Giacomini–White is already in the proposal's reference list and currently unused.

**Maps to:** Proposal §3.6.3; Build Plan Task 6b.2.1.

**A-16 · RELEASE CALENDAR, STRATIFICATION, DIAGNOSTICS**

**(a)** Frozen publication-lag table. Forecast origin = the day after the CPI release for reference month t−1 (≈ the 12th of month t). L_s = months by which the latest complete reference month for series s lags the origin month:

| Block | L_s |
| :---- | :---- |
| Daily/weekly market series (WTI, gasoline, natural gas, rates, breakevens, gold) | 1 |
| Employment Situation (UNRATE, PAYEMS, AWHMAN, AHETPI) | 1 |
| CPI and components; underlying-inflation measures | 1 |
| Michigan (final); IMF commodity indices; initial claims | 1 |
| PPI (all stages); Import Price Index; IP; TCU; retail sales; personal income; housing starts; permits; M2; consumer credit | 2 |
| Case-Shiller | 3 |
| Quarterly series (ECI, ULC, SPF) | quarter + 1 |

**CI Invariant 9:** at every origin, the last non-missing reference month for each series equals the frozen L_s, independently confirmed by the vintage slice.

**(b)** Stratification by TARGET date primary, origin date secondary. Windows 2000–07 / 2008–19 / 2020–25 by target date, plus a pre-registered trimmed arm excluding target months 2020M3–2020M8, both reported. At h = 12 origin and target diverge by a full year and the two stratifications answer different questions.

**(c)** Fold-wise graph diagnostics, standing requirement, reported for both Granger arms: candidate-test count · BH survivor count · BY survivor count (diagnostic only) · degree distribution · isolate count · adjacent-fold edge Jaccard · fallback-trigger rate · node-presence count (A-5 masking, reported separately for Arm 1 and Arm 2) · SA-exception-edge count · Arm 2 only: d* and l* per series, plus a flag for whether the L_max cap was binding for that series (free diagnostic from the Step 1 measurement, A-6.3).

**(d)** Interpretability-language constraint. Attention weights and learned edge strengths are described as recovering predictive precedence / a timing relationship, never structural causation — stated before any attention figure is presented. Pairwise Granger in a common-factor system declares X→Y whenever X loads on a common factor faster than Y does; the recovered chain is genuine economics and a measurement-lag artefact, and the two are not separable pairwise.

**(e)** Pre-registered neutral statistical expectation: "Given N ≈ 30, a 120-month window, and the approximately 8-factor structure documented for monthly U.S. macro panels (McCracken & Ng 2016), we expect the BH-surviving graph to exhibit a strongly right-skewed degree distribution and a non-trivial isolate fraction. We pre-register an expected isolate fraction of 30–60% and an expected zero-edge fallback-trigger rate below 10% of folds. Outcomes materially outside these ranges are reported as a finding about screen behaviour, not a pipeline failure."

**(f)** Pre-registered regime-break expectation: "With a 120-month rolling window, the fold trained 2010–2019 forecasting 2020–2022 targets will fail substantially, and the fold trained 2013–2022 forecasting 2023–2024 will over-extrapolate. This is the expected behaviour of rolling-window forecasting through a regime break, consistent with the persistent/transitory variance-ratio result of Stock & Watson (2007)."

**(g)** Pre-registered sparse-graph expectation: "Given the analytic required incremental R² at N = 30, h = 6, we expect the surviving graph to be dominated by the price-pipeline and underlying-inflation blocks, with labour, activity, housing and money nodes largely isolates. This is a finding about the power of a pairwise Granger screen at medium horizons in a factor-structured macro panel, not a failure."

**Maps to:** Proposal §3.4.1, §3.4.3, §3.6.2, §3.9; Build Plan Tasks 1.1.4, 1.1.6, 1.3.0, 2.2.5, 6b.2.4.

**A-17 · TRANSFORMATION HYGIENE AND FREQUENCY DISPATCHER**

**Change.** Transformations apply to monthly aggregates, never to daily values. Assert positivity of the monthly aggregate with a logged exception. If any monthly aggregate is ≤ 0, fall back to arcsinh (defined on all reals, ≈ log for large positive arguments).

* **Frequency-adjustment dispatcher, uniform:**

* **Lower-than-monthly (quarterly):** forward-fill from the actual release date only, with a staleness counter. Never backdated to the reference quarter.

* Higher-than-monthly, flows and prices paid across the month (WTI, gasoline, natural gas, claims, gold, GSCI, term spread): monthly average of observations published on or before the origin.

* **Higher-than-monthly, state variables (NFCI, TIPS breakevens):** last value at or before month-end — averaging blurs the state.

**Monthly-native:** pass through unchanged.

**Why necessary.** WTI front-month settled at −37.63 on 20 April 2020, so DCOILWTICO contains a negative daily value and unconditional log-differencing of daily data would break. The April 2020 monthly average was ≈ +16.55, so the transformation survives at the aggregate level. One rule, one assertion, one documented fallback.

**Maps to:** Proposal §3.4.3; Build Plan Tasks 1.3.0, 1.3.4, 1.2.3.

**PART B · IMPLICATIONS**

**B.1 · Compute budget — final, five arms**

**Run matrix (quarterly re-estimation, 1990–2025, 64 quarterly test folds, 192 monthly test origins):**

| Component | Fits |  |
| :---- | :---- | :---- |
| Core OOS: 2 supervision arms × 4 horizons × 5 graph arms × 5 seeds × 64 folds | 12,800 |  |
| N-sensitivity (N = 20, N = 40; Arm 1 only; primary horizon; 2 supervision arms × 5 seeds × 64 folds) | 1,280 |  |
| SA-block sensitivity | 0 — cancelled |  |
| Validation-period tuning | Reduced matrix per PR-18.5, recorded in `docs/DECISIONS.md` before tuning runs. Not included in the totals above |  |
| Total OOS fits | 14,080 |  |
| Assumed s/fit | OOS GPU-hours (14,080 fits) | Verdict vs 100–150 budget |
| --- | --- | --- |
| 20 s | 78.2 | Comfortable |
| 30 s | 117.3 | Inside, little margin — 137.3 of 150 with the 20-hour reserve |
| 60 s | 234.7 | Over budget |
| 120 s | 469.3 | Over budget |

* No timing pilot is run. Per-fit time is an unmeasured placeholder. If it becomes a problem once training starts it is addressed reactively; no contingency ladder is pre-registered. The reactive levers, for reference only: seed count (5 → 3), horizon count (drop h = 12 or h = 3 from OOS), graph-arm count (drop Arm 3; A-7 credits relational structure only against Arm 4 and Arm 5, so neither of those is a lever), hidden-width grid. **[Amended by PR-18.3 under Amendment 4: per-fit time was measured, on CPU in D-079 and on GPU in D-084. On "no contingency ladder": two de-escalation scenarios are pre-specified and inactive; see Amendment 4, item 4.]**

* Benchmarks (SARIMA, AO, matched RW, seasonal naive, bridge, XGBoost) are CPU and outside this budget.

**Reserve:** 20 GPU-hours for the rerun cycle the Build Plan anticipates.

**Maps to:** Build Plan Task 6a.0.1 — re-enumerate against this matrix.

**B.2 · Person-hours and critical path**

| Change | Δ person-hours | Critical path? |
| :---- | :---- | :---- |
| Pool 15 → 30 config entries + quality gates | +8–12 | No |
| NSA variant sourcing and verification, 30 series | +12–16 | No — must precede Task 1.2.1 |
| ALFRED first-vintage verification + masking logic (A-5) | +8–12 | No — PR-3.2 reports pool coverage as a measurement, not a gate, so nothing gates the study-period lock |
| Frozen-ADF determination, Arm 1 (A-6.2) | +3–4 | No — replaces per-fold ADF |
| FFD implementation + ADF-search for d*, Arm 2 (A-6.3), incl. 84-month eligibility check and the L_max percentile computation | +5–8 | No — outer loop on existing machinery; the eligibility check and percentile step are cheap additions to it |
| HAC-robust Wald in the Granger estimator | +2–3 | No |
| BY sensitivity counts | +1 | No |
| Construction-overlap rule and frozen list | +3–4 | No |
| Decomposition head (3-way + learned recombination) | +10–14 | Adjacent to Task 4.2.4 |
| Arm 3 (correlation-matched) | +6–8 | No — pulls forward Tasks 3.3.1–3.3.2 |
| XGBoost pulled to V1+ (Tasks 3.2.2, 5.2.1, 5.2.2), single full-pool configuration | +9–12 | No — parallel to R-GAT, but must land before V1 evaluation |
| Cumulative-target constructor + MASE/AO dual reporting | +6–8 | No |
| Extra benchmarks (AO, matched RW, seasonal naive, bridge) | +10–12 | No |
| GW + Clark–West + HAC bandwidth rule | +6–8 | No |
| Dual-arm (λ = 0 / λ > 0) orchestration | +4 | No |
| Target-date stratification | +2 | No |
| Embargo scaling + label recomputation | +2 | No |
| Total | ≈ +96–130 of 1,200–1,500 (7–9%) | — |

**Net vs v3:** the cancelled exercises (power simulation −8/−12, timing pilot −3/−4, nonlinearity-onset diagnostic −6, Johansen −2, SA-block plumbing −3, dedicated λ×N/width/Fourier/p sweeps) offset roughly two-thirds of XGBoost's pull-forward cost.

The R-GAT critical path (Build Plan Task 4.2.4) is unchanged. The decomposition head and XGBoost are adjacent, not serial.

* One genuine critical-path item remains: the ALFRED first-vintage sweep, which determines whether a 1990 start is achievable. Roughly half a day; retire it in Week 1.

**B.3 · Architecture cascade from the medium-term horizon**

| Element | h = 1 | h = 3 | h = 6 (primary) | h = 12 |
| :---- | :---- | :---- | :---- | :---- |
| TCN receptive field | 13–15 mo | 18–24 mo | 24–31 mo | 24–31 mo, cap 36 |
| Shared params (width 16) | ≈3,000 | ≈3,800 | ≈4,200–5,000 | ≈4,200–5,000 |
| Labels/fold | 116 | 114 | 109 | 97 |
| Labels-to-params, CPI-only arm | ≈0.026 | ≈0.026 | ≈0.024 | ≈0.022 |
| Granger residual df (p = 6, Fourier-2, constant) | ≈102 | ≈100 | ≈97 | ≈91 |
| Fourier on target head | required | required | required | near-redundant (retained) |
| AR head | 3 lags + trailing stats | π³, π¹², 12m SD, 3 lags | π⁶, π¹² (AO), 12m SD, 3 lags | same |

The deepened TCN worsening the label ratio argues simultaneously toward the forecast-all arm (auxiliary supervision relieves label scarcity) and toward width 16 (fewer parameters). Both are the starting defaults.

**B.4 · Implications for predictor selection**

* The screen is demanding at N = 30, h = 6. Expect a sparse, right-skewed graph dominated by the price-pipeline and underlying-inflation blocks, with labour, activity, housing and money nodes largely isolates. Pre-registered as a finding (A-16g), not a failure. The N = 20 sensitivity arm is the empirical read on whether pool size is the binding constraint.

* Arm 2 is the empirical bound on the omitted-cointegration concern. If memory preservation matters, Arm 2 finds edges Arm 1 misses; the comparison is direct and on real data. This supersedes the cancelled Johansen count.

* Arm 2 node availability will differ from Arm 1's in early folds wherever l* exceeds a series' pre-sample history (A-5). That divergence is now bounded rather than open-ended: l* cannot exceed L_max (A-6.3), and any series with under 84 months of pre-2000 history takes d = 1 and is therefore treated identically to Arm 1 rather than masked. Reported per fold, together with whether the L_max cap bound for each series; the Arm 1 vs Arm 2 comparison is read conditional on node availability.

* Horizon-dependent reinstatements are material. Housing (HOUST, PERMIT, CSUSHPINSA), labour (UNRATE, PAYEMS, AHETPI, AWHMAN), MICH, M2, PPI (all stages), FEDFUNDS all move from "wrong horizon" to "plausibly correct horizon" under h = 6–12. The prior exclusions for these were h = 1–3-specific and are void.

* The underlying-inflation block is the strongest addition — median, trimmed-mean and sticky-price CPI have the only evidence base established specifically at 12–36 months. Inclusion conditional on the A-12 NSA-exception test.

* CPI components exit the pool entirely (Route A). N is measured net of them.

* Quarterly candidates are a lower-power sub-family, tested at p_q = 2 and reported separately; at 120 months a quarterly series yields 40 observations.

* XGBoost's V1+ presence changes what a null H1 means. If the ST-GNN loses to XGBoost on the full 30-node candidate pool, the proposal's own stated criterion — that the graph adds nothing a well-regularised nonlinear baseline does not already capture — is met directly and in V1, rather than inferred.

**PART C · FINAL CANDIDATE TABLE — 31 CANDIDATE ROWS (N = 30: 29 PREDICTORS PLUS THE CPI TARGET)**

**Target:** CPIAUCNS — annualized forward cumulative h-month log change (A-1).

**Excluded by architecture (Route A, A-4 — decomposition head, not candidate rows, not counted toward N):** Core CPILFENS · Food CPIUFDNS · Energy CPIENGNS. CUUR0000SA0L12E and CUUR0000SAH1 are removed from the Task 1.1.4 verification checklist — the 4-way partition is cancelled.

**Legend.** † = requires programmatic verification at Task 1.1.4. Seasonality: Published-NSA / Published-SA-only / N-A. Fourier column governs node-feature representation only — Fourier-2 enters EVERY Granger equation as a uniform control regardless (A-12). FFD column: whether the series is eligible for Arm 2 fractional differencing (price/quantity indices yes; rate and diffusion-index series unaffected, entering Arm 2 identically to Arm 1). Tiers assessed at h = 6–12.

**C.1 · Sourcing, vintage discipline and coverage**

| Name | Ticker | Source | Free/Paid | PIT vintage | Freq | Start | New infra | Seasonality |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **UNDERLYING-INFLATION BLOCK — inclusion conditional on the A-12 NSA-exception test** | — | — | — | — | — | — | — | — |
| Cleveland Fed Median CPI | MEDCPIM158SFRBCLE | FRB Cleveland/FRED | Free | Yes† | Monthly | 1983-01† | No | SA only† — check NSA first |
| Cleveland Fed 16% Trimmed-Mean CPI | TRMMEANCPIM158SFRBCLE | FRB Cleveland/FRED | Free | Yes† | Monthly | 1983-01† | No | SA only† |
| Atlanta Fed Sticky-Price CPI | CORESTICKM159SFRBATL† | FRB Atlanta/FRED | Free | Yes† | Monthly | 1967-01† | No | SA† |
| **PIPELINE / PRODUCER / IMPORTED** | — | — | — | — | — | — | — | — |
| PPI, all commodities | PPIACO | BLS/FRED/ALFRED | Free | Yes | Monthly | 1913-01 | No | NSA — material energy/ag seasonality |
| PPI, finished goods | WPSFD49207† | BLS/FRED/ALFRED | Free | Yes† | Monthly | 1947-04† | No | NSA |
| PPI, intermediate demand | WPUID62† (verify; WPUSOP1000 may be discontinued) | BLS/FRED/ALFRED | Free | Yes† | Monthly | 1947† | No | NSA |
| PPI, crude materials | WPUID61† / PPICRM† | BLS/FRED/ALFRED | Free | Yes† | Monthly | 1947† | No | NSA |
| Import Price Index, all commodities | IR | BLS/FRED/ALFRED | Free | Yes† | Monthly | 1982-09† | No | NSA (BLS does not SA most MPI) |
| **ENERGY / COMMODITIES** | — | — | — | — | — | — | — | — |
| WTI crude oil spot | DCOILWTICO | EIA/FRED | Free | No — market price; hash on pull | Daily | 1986-01-02 | No | N-A; no reliable deterministic seasonality |
| U.S. regular retail gasoline | GASREGW | EIA/FRED/ALFRED | Free | Minimal — weekly survey, essentially unrevised; hash on pull | Weekly (Mon) | 1990-08-20 | No | N-A but STRONG seasonality — driving season, RVP switchover, Jan excise |
| Henry Hub natural gas spot | DHHNGSP | EIA/FRED | Free | No — market price | Daily | 1997-01-07 | No | N-A but strong heating-season seasonality |
| IMF global food commodity index | PFOODINDEXM | IMF/FRED | Free | Unknown/limited — IMF restates† | Monthly | 1992-01† | No | NSA; moderate ag seasonality |
| IMF all-commodity index | PALLFNFINDEXM | IMF/FRED | Free | Unknown† | Monthly | 1992-01† | No | NSA |
| **LABOUR** | — | — | — | — | — | — | — | — |
| Unemployment rate | UNRATENSA | BLS/FRED/ALFRED | Free | Yes | Monthly | 1948-01 | No | NSA available; strong seasonality |
| Total nonfarm payrolls | PAYNSA | BLS/FRED/ALFRED | Free | Yes — essential; large benchmark revisions | Monthly | 1939-01 | No | NSA; very strong seasonality |
| Average weekly hours, manufacturing | AWHMAN† (NSA†) | BLS/FRED/ALFRED | Free | Yes† | Monthly | 1939-01 | No | SA published; NSA variant† |
| Average hourly earnings, prod./nonsup. | AHETPI (NSA†) | BLS/FRED/ALFRED | Free | Yes | Monthly | 1964-01 | No | SA published; NSA† |
| Initial unemployment claims | ICNSA | DOL/FRED/ALFRED | Free | Yes | Weekly | 1967-01-07 | No | NSA; extreme seasonality |
| **ACTIVITY / DEMAND** | — | — | — | — | — | — | — | — |
| Industrial production | IPB50001N† | FRB/FRED/ALFRED | Free | Yes — essential; benchmark revisions | Monthly | 1919-01 | No | NSA available; moderate seasonality |
| Capacity utilization | TCU† (NSA†) | FRB/FRED/ALFRED | Free | Yes | Monthly | 1967-01 | No | SA published; NSA uncertain† — DROP if none (A-12) |
| Retail & food-services sales | RSAFSNA† | Census/FRED/ALFRED | Free | Yes | Monthly | 1992-01 | No | NSA; extreme December seasonality |
| Personal income | PI† (NSA†) | BEA/FRED/ALFRED | Free | Yes | Monthly | 1959-01 | No | SA published; NSA† |
| **HOUSING** | — | — | — | — | — | — | — | — |
| Housing starts | HOUSTNSA | Census-HUD/FRED/ALFRED | Free | Yes | Monthly | 1959-01 | No | NSA; strong seasonality |
| Building permits | PERMITNSA† (start requires verification) | Census-HUD/FRED/ALFRED | Free | Yes | Monthly | 1960-01† | No | NSA; strong seasonality |
| Case-Shiller U.S. national HPI | CSUSHPINSA | S&P CoreLogic/FRED/ALFRED | Free via FRED | Yes | Monthly (3-mo MA) | 1987-01 | No | NSA (named series is the NSA variant) |
| **RATES / MONEY / CREDIT** | — | — | — | — | — | — | — | — |
| Effective federal funds rate | FEDFUNDS | FRB/FRED/ALFRED | Free | Yes | Monthly | 1954-07 | No | N-A |
| 10-year Treasury constant maturity | GS10 | FRB/FRED/ALFRED | Free | Yes | Monthly | 1953-04 | No | N-A |
| M2 money stock | M2NS | FRB/FRED/ALFRED | Free | Yes; May-2020 definitional break — verify and encode as a dated indicator | Monthly | 1959-01 | No | NSA; mild seasonality |
| Total consumer credit outstanding | TOTALSL† (NSA†) | FRB/FRED/ALFRED | Free | Yes† | Monthly | 1943-01† | No | SA published; NSA† |
| **EXPECTATIONS / CONDITIONS** | — | — | — | — | — | — | — | — |
| U. Michigan 1-year expected inflation | MICH | U. Michigan/FRED/ALFRED | Free (aggregate) | Yes† | Monthly | 1978-01 | No | N-A (survey) |
| Chicago Fed National Financial Conditions Index | NFCI | FRB Chicago/FRED/ALFRED | Free | Yes, though values shift as inputs revise | Weekly | 1971-01-08 | No | N-A |

**C.2 · Frequency adjustment and transformation treatment**

| Name | Ticker | Freq adj? | Adjustment method + justification | Transformation (Arm 1) | Arm 2 FFD eligible? | Fourier as node feature? |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **UNDERLYING-INFLATION BLOCK — inclusion conditional on the A-12 NSA-exception test** | — | — | — | — | — | — |
| Cleveland Fed Median CPI | MEDCPIM158SFRBCLE | No | — | Level (annualized %) or first diff | No — rate-type series | No |
| Cleveland Fed 16% Trimmed-Mean CPI | TRMMEANCPIM158SFRBCLE | No | — | Level or first diff | No | No |
| Atlanta Fed Sticky-Price CPI | CORESTICKM159SFRBATL† | No | — | Level or first diff | No | No |
| **PIPELINE / PRODUCER / IMPORTED** | — | — | — | — | — | — |
| PPI, all commodities | PPIACO | No | — | Δlog | Yes | Yes |
| PPI, finished goods | WPSFD49207† | No | — | Δlog | Yes | Yes |
| PPI, intermediate demand | WPUID62† (verify; WPUSOP1000 may be discontinued) | No | — | Δlog | Yes | Yes |
| PPI, crude materials | WPUID61† / PPICRM† | No | — | Δlog | Yes | Yes |
| Import Price Index, all commodities | IR | No | — | Δlog | Yes | Yes |
| **ENERGY / COMMODITIES** | — | — | — | — | — | — |
| WTI crude oil spot | DCOILWTICO | Yes | Monthly average of daily closes published on or before the origin. Averages the month's input-cost environment. Transformation on the monthly aggregate only (A-17); Apr-2020 monthly avg ≈ +$16.55 | Δlog | Yes | No |
| U.S. regular retail gasoline | GASREGW | Yes | Monthly average of weeks published on or before the origin. BLS collects gasoline prices throughout the month | Δlog | Yes | Yes |
| Henry Hub natural gas spot | DHHNGSP | Yes | Monthly average of daily closes. Utility rates reflect sustained input cost | Δlog | Yes | Yes |
| IMF global food commodity index | PFOODINDEXM | No | — | Δlog | Yes | Yes |
| IMF all-commodity index | PALLFNFINDEXM | No | — | Δlog | Yes | Yes |
| **LABOUR** | — | — | — | — | — | — |
| Unemployment rate | UNRATENSA | No | — | Level or first diff | No — rate series | Yes |
| Total nonfarm payrolls | PAYNSA | No | — | Δlog | Yes | Yes |
| Average weekly hours, manufacturing | AWHMAN† (NSA†) | No | — | Level or first diff | No — rate-type | Yes if NSA |
| Average hourly earnings, prod./nonsup. | AHETPI (NSA†) | No | — | Δlog | Yes | Yes if NSA |
| Initial unemployment claims | ICNSA | Yes | Monthly average of weeks published through the origin. Claims are a flow | Log level or Δlog | Yes | Yes |
| **ACTIVITY / DEMAND** | — | — | — | — | — | — |
| Industrial production | IPB50001N† | No | — | Δlog | Yes | Yes |
| Capacity utilization | TCU† (NSA†) | No | — | Level or first diff | No — rate series | Yes if NSA |
| Retail & food-services sales | RSAFSNA† | No | — | Δlog | Yes | Yes |
| Personal income | PI† (NSA†) | No | — | Δlog | Yes | Yes if NSA |
| **HOUSING** | — | — | — | — | — | — |
| Housing starts | HOUSTNSA | No | — | Log level or Δlog | Yes | Yes |
| Building permits | PERMITNSA† (start requires verification) | No | — | Δlog | Yes | Yes |
| Case-Shiller U.S. national HPI | CSUSHPINSA | No | — | Δlog | Yes | Yes |
| **RATES / MONEY / CREDIT** | — | — | — | — | — | — |
| Effective federal funds rate | FEDFUNDS | No | — | Level or first diff | No — rate series | No |
| 10-year Treasury constant maturity | GS10 | No | — | Level or first diff | No — rate series | No |
| M2 money stock | M2NS | No | — | Δlog | Yes | Yes |
| Total consumer credit outstanding | TOTALSL† (NSA†) | No | — | Δlog | Yes | Yes if NSA |
| **EXPECTATIONS / CONDITIONS** | — | — | — | — | — | — |
| U. Michigan 1-year expected inflation | MICH | No | — | Level or first diff | No — rate-type survey | No |
| Chicago Fed National Financial Conditions Index | NFCI | Yes | Last published value at or before the origin. NFCI is a state variable; averaging blurs the state (A-17) | Level or first diff | No — index is already a standardized state | No |

**C.3 · Economic rationale, tier and evidence base**

| Name | Ticker | Rationale / channel | Tier | Reference | Horizon note |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **UNDERLYING-INFLATION BLOCK — inclusion conditional on the A-12 NSA-exception test** | — | — | — | — | — |
| Cleveland Fed Median CPI | MEDCPIM158SFRBCLE | Order statistic of the component price-change distribution; strips transitory tails. Documented to outperform core CPI as a predictor of future headline at 12–36 months — the closest horizon match in the pool | 1 | Bryan, Cecchetti & Wiggins; Meyer, Venkatu & Zaman; Smith | Downgrade if h=1–3 |
| Cleveland Fed 16% Trimmed-Mean CPI | TRMMEANCPIM158SFRBCLE | Same mechanism, symmetric trim. Overlap-flagged vs Median (A-9) | 1 | Bryan & Cecchetti; Ball & Mazumder | Downgrade if h=1–3 |
| Atlanta Fed Sticky-Price CPI | CORESTICKM159SFRBATL† | Weighted subset of infrequently-repriced components ⇒ tracks the persistent, expectations-linked component. Overlap-flagged vs median and trimmed | 1 | Bryan & Meyer | Downgrade if h=1–3 |
| **PIPELINE / PRODUCER / IMPORTED** | — | — | — | — | — |
| PPI, all commodities | PPIACO | Upstream cost-push. The "±2-day release, no timing lead" objection was h=1-specific; what remains is genuine multi-month pass-through | 2 | Clark (negative); Furlong & Ingenito; Medeiros et al. | Upgrade vs h=1–3 |
| PPI, finished goods | WPSFD49207† | Later-stage producer prices, closer to the consumer basket | 2 | Clark; Richmond Fed review | Upgrade vs h=1–3 |
| PPI, intermediate demand | WPUID62† (verify; WPUSOP1000 may be discontinued) | Mid-pipeline stage; multi-month lead into finished goods | 2 | Furlong & Ingenito; Clark | Upgrade vs h=1–3 |
| PPI, crude materials | WPUID61† / PPICRM† | Earliest observable production stage — longest pipeline lead, the channel best matched to a 6–12 month target | 2 | Furlong & Ingenito | Upgrade vs h=1–3 |
| Import Price Index, all commodities | IR | Carries the FX pass-through channel with full history — import prices are the mechanism through which the dollar reaches CPI | 2 | McCarthy; Campa & Goldberg | No change |
| **ENERGY / COMMODITIES** | — | — | — | — | — |
| WTI crude oil spot | DCOILWTICO | Upstream driver of gasoline, fuel oil, airfare, freight, petrochemical inputs | 1 | Edelstein & Kilian; Hamilton; Medeiros et al. | Strongest evidence at h=1–3; retained on transmission grounds |
| U.S. regular retail gasoline | GASREGW | Consumer pump price including refining margin, distribution, taxes; closer to the CPI basket than crude | 1 | Knotek & Zaman; Modugno; Edelstein & Kilian | Downgrade to 2 at h=12 |
| Henry Hub natural gas spot | DHHNGSP | Utility gas directly; electricity generation indirectly. Regulated rate-setting and billing lags ⇒ 2–6 month pass-through | 2 | Modugno; Knotek & Zaman | Upgrade vs h=1–3 |
| IMF global food commodity index | PFOODINDEXM | Global agricultural cost → processed-food CPI over 2–6 months, buffered by inventories and margins | 2 | Baumeister & Kilian; Groen, Paap & Ravazzolo | Upgrade vs h=1–3 |
| IMF all-commodity index | PALLFNFINDEXM | Broad early-stage input-cost environment. Overlap-flagged vs the food index | 2 | Modugno; Edelstein & Kilian | No change |
| **LABOUR** | — | — | — | — | — |
| Unemployment rate | UNRATENSA | Phillips-curve slack. Naghi's SHAP reanalysis places labour-market importance at h=12, not h=1 | 2 | Stock & Watson (negative at short h); Hazell et al.; Naghi | Upgrade vs h=1–3 |
| Total nonfarm payrolls | PAYNSA | Labour demand and aggregate production. Reinstated. Not overlap-flagged vs UNRATE — CPS vs CES | 2 | Medeiros et al.; Naghi | Upgrade vs h=1–3 |
| Average weekly hours, manufacturing | AWHMAN† (NSA†) | Firms adjust hours before headcount ⇒ timeliest capacity-pressure signal; Conference Board LEI component | 2 | Medeiros et al.; Conference Board LEI | Upgrade vs h=1–3 |
| Average hourly earnings, prod./nonsup. | AHETPI (NSA†) | Wage→price pass-through. Peneva & Rudd find it small and slow — horizon-appropriate here | 2 | Peneva & Rudd; Emery & Chang (negative); Naghi | Upgrade vs h=1–3 |
| Initial unemployment claims | ICNSA | Highest-frequency labour-deterioration signal | 2 | Goulet Coulombe et al. | No change |
| **ACTIVITY / DEMAND** | — | — | — | — | — |
| Industrial production | IPB50001N† | Real activity, capacity pressure, goods demand, cycle state | 2 | Stock & Watson; Medeiros et al.; Goulet Coulombe et al. | No change |
| Capacity utilization | TCU† (NSA†) | Bottleneck/pricing-power proxy. Reinstated. Overlap-flagged vs INDPRO — node retained, pair excluded | 2 | Stock & Watson (1999); Gordon | No change |
| Retail & food-services sales | RSAFSNA† | Nominal demand pressure. Reinstated. Nominal series mechanically related to the price level — lagged use only | 2 | Medeiros et al.; Goulet Coulombe et al. | No change |
| Personal income | PI† (NSA†) | Household purchasing power → nominal demand. Proposal-named | 3 | Proposal-named — screen decides | No change |
| **HOUSING** | — | — | — | — | — |
| Housing starts | HOUSTNSA | Construction activity → materials cost and, via the rental pipeline, shelter. The 12+ month lead was the h=1–3 exclusion ground; that ground is gone | 2 | Medeiros et al.; Goulet Coulombe et al. | MAJOR upgrade |
| Building permits | PERMITNSA† (start requires verification) | Leads starts and construction. Overlap-flagged vs HOUST | 2 | Stock & Watson; Goulet Coulombe et al. | MAJOR upgrade |
| Case-Shiller U.S. national HPI | CSUSHPINSA | House prices → OER/rent via lease reset, ~12-month lead; 2-month publication lag (L_s = 3). Both were disqualifying at h=1–3; the lead is now an asset and the lag is absorbed by L_s | 2 | Adams, Loewenstein, Montag & Verbrugge | MAJOR upgrade |
| **RATES / MONEY / CREDIT** | — | — | — | — | — |
| Effective federal funds rate | FEDFUNDS | Policy stance; transmission at 12–18 months. Reinstated. The lag objection was h=1-specific and largely closes at h=12 | 2 | Christiano, Eichenbaum & Evans; Medeiros et al. | Upgrade vs h=1–3 |
| 10-year Treasury constant maturity | GS10 | Long-rate expectations component embeds expected inflation and term premium. Proposal-named | 3 | Proposal-named; Ang, Bekaert & Wei — screen decides | No change |
| M2 money stock | M2NS | Monetarist nominal-demand channel at 12–24 months. Reinstated; the lag objection partially closes at h=12 | 3 | Friedman & Schwartz; Medeiros et al. | Upgrade if h=12 weighted |
| Total consumer credit outstanding | TOTALSL† (NSA†) | Household credit availability → nominal demand. Proposal-named | 3 | Proposal-named — screen decides | No change |
| **EXPECTATIONS / CONDITIONS** | — | — | — | — | — |
| U. Michigan 1-year expected inflation | MICH | Expectations → wage bargaining and price setting. Ang, Bekaert & Wei's survey-superiority result is established at the 1-year horizon — a near-exact match to the primary target. Household expectations are gasoline-driven ⇒ redundancy vs the energy block is a live question the screen resolves | 1 | Ang, Bekaert & Wei; Faust & Wright | MAJOR upgrade |
| Chicago Fed National Financial Conditions Index | NFCI | Financial conditions → credit, demand, pricing power. Indirect and slow ⇒ better matched to h=6–12 | 2 | Goulet Coulombe et al. | Upgrade vs h=1–3 |

* **Count:** 30 candidate nodes, the CPI target among them. Ordered directed pairs = 870, less 10 construction-overlap-excluded ⇒ m = 860 per Granger arm.

* **Arm 2 FFD-eligible:** 20 of 30. The 10 rate-type / index-type series (three underlying-inflation measures, UNRATE, AWHMAN, TCU, FEDFUNDS, GS10, MICH, NFCI) enter Arm 2 identically to Arm 1. The count is unchanged in v5 — eligibility is by economic class, not by the new history floor.

* **84-month history-floor note (A-6.3).** Four FFD-eligible series clear the 84-month pre-2000 history floor but with thinner margins than the rest of the pool, given their own start dates: GASREGW (1990-08, ≈113 months of pre-2000 history) and PFOODINDEXM, PALLFNFINDEXM and RSAFS (all 1992-01, ≈96 months each). All four remain eligible and enter the d*-search normally. Disclosed as a known characteristic of the pool, not a defect. Any series that fails the floor at Task 1.1.4 verification takes d = 1 automatically.

* **Construction-overlap pairs within Part C:** Median↔Trimmed · Sticky↔Median · Sticky↔Trimmed · TCU↔INDPRO · PERMIT↔HOUST · PALLFNF↔PFOOD.

**PART D · STRETCH TABLE TO N = 50, AND MAXIMUM NODE COUNTS**

**D.1 · Ordering logic — mechanical, imposing no belief**

**Ordered by feasibility only:** (1) ALFRED-native + monthly + full history + NSA available; (2) ALFRED-native but SA-only or short history; (3) construction-overlap-heavy; (4) quarterly (lower-power sub-family); (5) requires new acquisition infrastructure.

**D.1a · Sourcing, vintage discipline and coverage**

| Order | Name | Ticker | Source | PIT vintage | Freq | Start | New infra | Seasonality |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 31 | 3-month Treasury bill rate | TB3MS | FRB/FRED | Yes | Monthly | 1934-01 | No | N-A |
| 32 | Brent crude spot | DCOILBRENTEU | EIA/FRED | No (market) | Daily | 1987-05-20 | No | N-A |
| 33 | Import Price Index, nonfuel | IREXFUELS† (start requires verification) | BLS/FRED | Yes† | Monthly | 1985† | No | NSA |
| 34 | Import Price Index, consumer goods ex-autos | IR4† | BLS/FRED | Yes† | Monthly | 1982-06† | No | NSA |
| 35 | CES total private avg hourly earnings | CES0500000003 (NSA†) | BLS/FRED | Yes | Monthly | 2006-03 | No | SA; NSA† |
| 36 | Revolving consumer credit | REVOLSL† | FRB/FRED | Yes† | Monthly | 1968-01† | No | SA; NSA† |
| 37 | 5-year TIPS breakeven | T5YIE | FRB/FRED | No (market) | Daily | 2003-01-02 | No | N-A |
| 38 | 10-year TIPS breakeven | T10YIE | FRB/FRED | No | Daily | 2003-01-02 | No | N-A |
| 39 | Michigan 5–10 year expected inflation | ID requires resolution† | U. Michigan/FRED | Yes† | Monthly | 1990-01† | No | N-A (survey) |
| 40 | 10Y−3M term spread | T10Y3M | FRB/FRED | No | Daily | 1982-01 | No | N-A |
| 41 | Economic Policy Uncertainty Index | USEPUINDXM | BBD/FRED | No | Monthly | 1985-01 | No | N-A |
| 42 | Chicago Fed National Activity Index | CFNAI | FRB Chicago/FRED | Yes† | Monthly | 1967-03 | No | SA inputs |
| 43 | S&P GSCI commodity index | SPGSCI† | S&P DJI/FRED | No | Daily | 1969-12† | No | N-A **[Dropped under A-8, Amendment 4: the series ID returns HTTP 400.]** |
| 44 | Gold price (LBMA) | GOLDAMGBD228NLBM† — verify availability | LBMA/FRED | No (market) | Daily | 1968-04† | No† | N-A **[Dropped under A-8, Amendment 4: the series ID returns HTTP 400.]** |
| 45 | Trade-weighted broad dollar | DTWEXBGS + H.10 linked series† | FRB/FRED | No | Daily | 2006-01-02† | Conditional — splice handling unless the linked series is continuous | N-A |
| 46 | Employment Cost Index, wages & salaries | ECIWAG† | BLS/FRED/ALFRED | Yes | Quarterly | 2001-Q1† | No | SA |
| 47 | Nonfarm business unit labour costs | ULCNFB | BLS/FRED/ALFRED | Yes | Quarterly | 1947-Q1 | No | SA |
| 48 | SPF median CPI forecast (horizon-matched field) | Philadelphia Fed RTDRC† | FRB Philadelphia | Yes — genuine archived-vintage history | Quarterly | 1981-Q3 | Yes | N-A (survey) |
| 49 | BLS New Tenant Rent Index | BLS research series† | BLS | Unknown — experimental | Quarterly | ~2005† | Yes | N-A |
| 50 | Atlanta Fed Business Inflation Expectations | FRB Atlanta direct† | FRB Atlanta | No | Monthly | 2011-10 | Yes | N-A (survey) |

**D.1b · Frequency adjustment and transformation treatment**

| Order | Name | Freq adj | Transform | FFD? | Fourier? |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 31 | 3-month Treasury bill rate | No | Level/diff | No | No |
| 32 | Brent crude spot | Monthly average | Δlog | Yes | No |
| 33 | Import Price Index, nonfuel | No | Δlog | Yes | Yes |
| 34 | Import Price Index, consumer goods ex-autos | No | Δlog | Yes | Yes |
| 35 | CES total private avg hourly earnings | No | Δlog | Yes | Yes if NSA |
| 36 | Revolving consumer credit | No | Δlog | Yes | Yes if NSA |
| 37 | 5-year TIPS breakeven | Last value at/before month-end — an expectation is a state | Level/diff | No | No |
| 38 | 10-year TIPS breakeven | Last value at month-end | Level/diff | No | No |
| 39 | Michigan 5–10 year expected inflation | No | Level/diff | No | No |
| 40 | 10Y−3M term spread | Monthly average | Level | No | No |
| 41 | Economic Policy Uncertainty Index | No | Level | No | No |
| 42 | Chicago Fed National Activity Index | No | Level | No | No |
| 43 | S&P GSCI commodity index | Monthly average | Δlog | Yes | No |
| 44 | Gold price (LBMA) | Monthly average | Δlog | Yes | No |
| 45 | Trade-weighted broad dollar | Monthly average | Δlog | Yes | No |
| 46 | Employment Cost Index, wages & salaries | Forward-fill from the actual release date with staleness; never backdated | Δlog/YoY | Yes | No |
| 47 | Nonfarm business unit labour costs | Forward-fill from release + staleness | Δlog | Yes | No |
| 48 | SPF median CPI forecast (horizon-matched field) | Forward-fill only after the survey release date | Level | No | No |
| 49 | BLS New Tenant Rent Index | Forward-fill from publication + staleness | Δlog/YoY | Yes | No |
| 50 | Atlanta Fed Business Inflation Expectations | No | Level | No | No |

**D.1c · Economic rationale, tier, evidence and grounds**

| Order | Name | Rationale | Tier | Reference | Ground |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 31 | 3-month Treasury bill rate | Short-rate expectations; near-substitute for FEDFUNDS post-2008 | 2 | Medeiros et al. | (1) |
| 32 | Brent crude spot | Waterborne-crude benchmark; diverges from WTI in landlocked-discount episodes. Overlap-flagged vs WTI | 2 | Edelstein & Kilian | (1) |
| 33 | Import Price Index, nonfuel | Isolates the non-energy imported-goods channel | 2 | McCarthy | (1) |
| 34 | Import Price Index, consumer goods ex-autos | More tightly matched to the retail consumer basket than aggregate imports | 2 | McCarthy; Campa & Goldberg | (1) |
| 35 | CES total private avg hourly earnings | Broader wage aggregate than AHETPI. Overlap-flagged vs AHETPI; short history | 2 | Peneva & Rudd | (2)(3) |
| 36 | Revolving consumer credit | Credit-financed consumption. Overlap-flagged vs TOTALSL | 3 | Proposal-named | (2)(3) |
| 37 | 5-year TIPS breakeven | Market-implied expectations; liquidity-premium contaminated. Starts 2003 ⇒ masked in all pre-2013 folds | 2 | Grishchenko & Huang; Faust & Wright | (2) |
| 38 | 10-year TIPS breakeven | Longer-horizon market expectations. Overlap-flagged vs T5YIE | 2 | Grishchenko & Huang | (2)(3) |
| 39 | Michigan 5–10 year expected inflation | Long-run expectation anchor; distinguishes anchored from de-anchored regimes — conceptually the best-matched expectations measure at h=12. Overlap-flagged vs MICH | 2 | Ang, Bekaert & Wei; Faust & Wright | (2)(3) |
| 40 | 10Y−3M term spread | Cycle/expectations proxy. Reinstated. Overlap-flagged vs GS10 AND TB3MS — it is their difference | 3 | Estrella & Mishkin | (3) |
| 41 | Economic Policy Uncertainty Index | Menu-cost/uncertainty channel; Goulet Coulombe et al. find nonlinear gains concentrate in high-uncertainty regimes. Reinstated | 3 | Baker, Bloom & Davis (index validation) | (2) |
| 42 | Chicago Fed National Activity Index | Broad activity composite. Overlap-flagged vs INDPRO, UNRATE, PAYEMS, RSAFS, HOUST — five excluded pairs make it a poorly-connected node | 3 | Stock & Watson (factor methodology) | (3) |
| 43 | S&P GSCI commodity index | Broad tradable-commodity basket. Overlap-flagged vs WTI and the IMF indices | 2 | Groen, Paap & Ravazzolo | (3) |
| 44 | Gold price (LBMA) | Inflation-fear/dollar/risk-aversion proxy; no clean direct basket transmission. Reinstated | 3 | Small-sample ML studies only | (2) |
| 45 | Trade-weighted broad dollar | FX → import prices → goods CPI. Reinstate only if Task 1.1.4 confirms a continuous linked history; otherwise IR carries the channel | 2 | Campa & Goldberg | (2), conditional |
| 46 | Employment Cost Index, wages & salaries | Cleanest compensation-cost measure. ~40 obs at 120 months; tested at p_q = 2 in the low-power sub-family | 3 | Peneva & Rudd; Emery & Chang (negative) | (4) |
| 47 | Nonfarm business unit labour costs | Labour cost per unit of output. Evidence finds prices lead ULC rather than the reverse | 3 | Emery & Chang; Peneva & Rudd | (4) |
| 48 | SPF median CPI forecast (horizon-matched field) | Professional forecasts pool contemporaneous information efficiently. Horizon-upgraded if a 6–12 month field matches; quarterly-power caveat carried forward | 2 | Ang, Bekaert & Wei; Croushore & Stark | (5) |
| 49 | BLS New Tenant Rent Index | New-lease rents lead official OER/rent by 9–16 months. The h=1–3 "wrong horizon" exclusion is exactly inverted at h=12. Binding constraints are now history length and vintage policy | 2 | Adams, Loewenstein, Montag & Verbrugge; Ambrose, Coulson & Yoshida | (5) |
| 50 | Atlanta Fed Business Inflation Expectations | Firm-level unit-cost expectations — conceptually superior to household surveys for price-setting. Starts 2011 ⇒ masked in all pre-2021 folds | 2 | Bryan, Meyer & Parker | (5) |

**D.2 · Global-union completeness — named anywhere, not counted toward N**

| Candidate | Status | Ground (never belief-based) |
| :---- | :---- | :---- |
| Core / Food / Energy CPI | Architecture | Route A decomposition head (A-4) |
| Shelter CPI CUUR0000SAH1; CUUR0000SA0L12E; OER | Cancelled | The 4-way partition is cancelled; shelter is embedded inside Core. Removed from the Task 1.1.4 verification checklist. |
| GSCPI | Disqualified | Model-backfilled before its January 2022 first publication ⇒ information-set violation in every earlier fold |
| Google Trends | Disqualified | Dynamically renormalised per query; historical values not reproducible ⇒ structural PIT violation |
| ISM Manufacturing Prices Paid (NAPMPRI) | Excluded | FRED mirror discontinued 2016; no free complete PIT history 1990–2025 |
| Manheim UVVI | Excluded | New non-ALFRED infrastructure; no maintained vintage archive |
| PriceStats / BPP online index | Excluded | Paid; archived as-published snapshots not contractually guaranteed |
| Cavallo–Kryvtsov stockout rate | Excluded | No maintained vintage API; starts 2019-11 ⇒ masked in every fold |
| Baltic Dry Index / Cass Freight Index | Excluded | Paid / no vintage archive |
| Zillow ZORI | Excluded | Retroactively revised on methodology updates with no dated archive |
| Case-Shiller 20-city | Excluded | Construction-overlapping with the national index, already in Part C |

**D.3 · Node-count ceilings and the retained sensitivity arm**

| CPI-only arm (λ = 0) | Forecast-all arm (λ > 0) |  |
| :---- | :---- | :---- |
| Operating pool | 30 (Part C), unconditional | 30 (Part C), unconditional |
| Absolute ceiling | 32 | 40 |
| Labels/fold at h = 6 | 109 | 109 CPI + λ·N·109 auxiliary |
| Labels-to-params (≈4,500) | ≈0.024 | ≈0.097 (λ = 0.1) → ≈0.24 (λ = 0.3) |
| Binding constraint | Supervision scarcity | Oversmoothing / factor redundancy |

**Why the ceilings differ.** The arms hit different walls at different N. CPI-only's wall is supervision scarcity — 109 labels against ~4,500 parameters — which auxiliary supervision directly relieves. Forecast-all's wall is representational: aggregating N factor-redundant neighbours into a 16–32-dimensional message converges toward a noisy leading principal component regardless of label count, and monthly U.S. macro panels are well approximated by ~8 factors (McCracken & Ng 2016). Auxiliary supervision partially mitigates even this — reconstructing each node's own dynamics penalises over-smoothed representations — so the gap is positive but second-order.

**Retained sensitivity arm:** N = 20 and N = 40, Arm 1 only, primary horizon, real-data OOS, 1,280 fits. N = 20 is the informative direction if the screen proves underpowered at N = 30; N = 40 sits at the forecast-all ceiling and above the CPI-only ceiling, which is the point of a ceiling test. Scope does not extend to Arm 2 — Arm 1 is the base-case experiment and the node-count robustness question is specifically about the primary hypothesis test.

* The N = 50 configuration is documentation only. Part D is the ordered global union, not a run list.

* **Footnote on the FFD? column, rows 31–50.** The column continues to record economic-class eligibility only and carries no functional consequence, since N = 30 is unconditional and locked and Part D is not a run list. Were any row ever promoted into the operating pool, the A-6.3 methodology would apply to it unchanged — including the 84-month pre-2000 history floor, which several short-history rows (CES0500000003 from 2006-03, T5YIE/T10YIE from 2003-01, DTWEXBGS from 2006-01, the BLS New Tenant Rent Index from ~2005, Atlanta Fed BIE from 2011-10) would fail, taking d = 1 automatically.

**PART F · OPEN ITEMS AND PRE-REGISTRATION**

**F.1 · OPEN ITEMS**

**Exhaustive.** Only three categories remain: two v3 items the current letter does not touch (and which therefore carry forward), and the data-verification executions that were not cancelled.

**F.1.1 · Carried forward from v3, untouched by the current letter**

| # | Item | Status | Recommendation |
| :---- | :---- | :---- | :---- |
| O-1 | Operational success criterion (PR-1.5) | **[RESOLVED — Amendment 1, 2026-09-23, Heera Mathew]** | The ST-GNN beats the full §14 benchmark panel, including XGBoost, on median-of-folds MASE at h = 6, with a Giacomini–White test significant at 10% per PR-16.6 and the §16 direction guard satisfied. **h = 6 is the sole gating horizon.** h = 1, h = 3 and h = 12 continue to run and are reported in full, but do not gate the success declaration: h = 1 remains the statistical-power arm, h = 12 remains descriptive. |
| O-2 | Significance level (PR-16.6) | **[RESOLVED — Amendment 1, 2026-09-23, Heera Mathew]** | 10% for the primary Giacomini–White test, with n_eff reported alongside every significance statistic. At n_eff ≈ 50 at h = 6 a 5% threshold has low power against realistic forecast improvements, and no more credible alternative was available at the time of freezing. |

**F.1.2 · Verification executions — not decisions, not cancelled**

| # | Gate | Timing | Blocks | Rule |
| :---- | :---- | :---- | :---- | :---- |
| V-1 | ALFRED first-vintage coverage sweep, all 30 candidates | Week 1, before Task 1.2.1 at scale | Study start (PR-3.2) | Study start = max(1990, earliest date with ≥80% pool vintage coverage). **[Discharged by PR-3.2 under Amendment 3: the sweep ran at #122, the ≥80% rule cannot be satisfied, and the study start is 1990 with coverage reported as a measurement.]** |
| V-2 | NSA variant verification, all 30 series | Task 1.1.4 | Node set; SA-exception decisions | Any series with no NSA variant and no justified A-12 exception is dropped |
| V-3 | SA-exception check for MEDCPIM158SFRBCLE, TRMMEANCPIM158SFRBCLE, CORESTICKM159SFRBATL | Task 1.1.4 | Underlying-inflation block | NSA variant exists ⇒ use it. None ⇒ include SA with the two-item disclosure (A-12) |
| V-4 | TCU NSA check | Task 1.1.4 | TCU inclusion | No NSA variant ⇒ drop TCU |
| V-5 | Series-level fact checks: IREXFUELS start · WPUSOP1000 status (substitute WPUID62?) · Michigan 5–10yr FRED ID · PERMITNSA start · WPUID61/PPICRM post-2014 restructuring · GOLDAMGBD228NLBM availability · CORESTICKM159SFRBATL · WPSFD49207 start | Task 1.1.4 | Configuration dictionary | Substitute (documented) or drop (documented) per A-8's mechanical rule **[Amendment 4: GOLDAMGBD228NLBM is dropped and its check is discharged.]** |
| V-6 | Construction-overlap list frozen and published | Task 1.1.4 | Edge estimator | Published in the report appendix |
| V-7 | d* and l* determination, all FFD-eligible series, on pre-2000 data only — each series using its own available history up to 1999-12, not a shared fixed window | Ablation block, before any Arm 2 run | Arm 2 | Three mechanical steps per A-6.3: (i) apply the 84-month pre-2000 history floor — series below it take d = 1 automatically; (ii) run the unconstrained ADF-search (τ = 10⁻⁴) on every series clearing the floor and record natural d* and implied l*; (iii) set L_max = the 75th percentile of that l* distribution, then take d* = min{d ∈ grid : ADF rejects at 5% AND l*(d) ≤ L_max}, falling back to d = 1 if nothing satisfies both. Frozen into the configuration dictionary; d*, l* and cap-binding status reported per series; Arm 2 node availability per fold derived from l* (A-5) |
| V-8 | DTWEXBGS H.10 linked-history check | Task 1.1.4 | Stretch table row 45 only | Continuous ⇒ eligible at order 45. Not continuous ⇒ remains excluded |

**F.1.3 · Closed — no further action**

Toda–Yamamoto (dead — cannot compose with a horizon-matched transformed target) · pipeline-prior edge graph (withdrawn — no-priors) · pair-specific ECM/cointegration fix (rejected — no-priors + Occam) · Johansen standalone diagnostic (cancelled — superseded by Arm 2) · power simulation (cancelled) · timing pilot (cancelled) · nonlinearity-onset diagnostic (cancelled — subsumed by XGBoost at V1+) · Fourier-vs-dummies sensitivity (cancelled — Fourier-2 permanent) · p ∈ {3,12} sensitivity (cancelled — p = 6 permanent) · λ×N dedicated grid (cancelled — ordinary tuning) · hidden-width dedicated demonstration (cancelled — ordinary tuning) · SA-block with/without re-run (cancelled) · 4-way decomposition sensitivity (cancelled) · N = 50 run (replaced by N = 20/40 OOS, Arm 1) · BH/BY switching rule (resolved: BH permanent, BY diagnostic) · component auxiliary-forecasting (resolved: identification problem in the loss) · per-fold vintage retrieval cost (resolved: O(N)) · bivariate TY validity (moot).

**F.2 · PRE-REGISTRATION DOCUMENT**

**Exhaustive for the whole V1+ scope.** [LOCKED] = converged and final. [MUST BE FINALIZED] = requires a pick. [VERIFY] = execution, not decision. Hash and timestamp on freeze, per Build Plan Task 1.1.6.

**§1 · Hypotheses and success criterion**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-1.1 | H1: a relational ST-GNN produces more accurate out-of-sample forecasts of monthly U.S. headline CPI than the benchmark panel in §7 | [LOCKED] |
| PR-1.2 | H2: instantiated in V1 as the multi-output vs CPI-only co-primary contrast | [LOCKED] |
| PR-1.3 | H0: no meaningful out-of-sample difference; any improvement within sampling variation | [LOCKED] |
| PR-1.4 | RQ3: attention weights interpreted as predictive precedence, never structural causation | [LOCKED] |
| PR-1.5 | Operational success criterion: the ST-GNN beats the full §14 benchmark panel, including XGBoost, on median-of-folds MASE at h = 6, with a Giacomini–White test significant at 10% per PR-16.6 and the §16 direction guard satisfied. h = 6 is the sole gating horizon; h = 1, h = 3 and h = 12 are reported in full but do not gate. Each comparison between two models, the ST-GNN against one benchmark, uses the adjusted metric on the origins both models reached (Amendment 4 item 6) | [LOCKED - Amendment 4] |

**§2 · Target**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-2.1 | π^h_{t→t+h} = (1200/h)[ln P_{t+h} − ln P_t], P = CPIAUCNS, uniform at every h | [LOCKED] |
| PR-2.2 | NSA, never SA. Never backward-looking YoY. | [LOCKED] |
| PR-2.3 | Direct forecasts, one model per horizon, never iterated | [LOCKED] |
| PR-2.4 | Attribution: the project's own construction. Medeiros et al. attribution withdrawn | [LOCKED] |
| PR-2.5 | Ladder: h = 6 PRIMARY · h = 3 supporting · h = 1 statistical-power arm · h = 12 descriptive-only. All four OOS. | [LOCKED] |
| PR-2.6 | The target is never fractionally differenced, in any arm | [LOCKED] |

**§3 · Sample, window, folds, leakage**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-3.1 | Window: 120 months, rolling, fixed-width | [LOCKED] |
| PR-3.2 | Study start = 1990. Pool vintage coverage is computed and reported as a measurement, not a gate; the ≥80% coverage date is the documented boundary between the proxied era and the genuine point-in-time era | [LOCKED — Amendment 3, V-1 discharged] |
| PR-3.3 | Quarterly re-estimation · monthly origins · monthly vintage slicing | [LOCKED — Amendment 3] |
| PR-3.4 | Purge: t ∈ [win_start, win_end − h] | [LOCKED] |
| PR-3.5 | Embargo: E = max(3, h−1) | [LOCKED] |
| PR-3.6 | Labels/fold: 116 / 114 / 109 / 97 at h = 1/3/6/12 | [LOCKED] |
| PR-3.7 | Pre-window input lookback permitted. Standard: up to 31 months. Arm 2: l* months per series, bounded above by L_max (PR-5.3). Labels never extend before the window | [LOCKED] |
| PR-3.8 | No early stopping; a fixed epoch budget per candidate profile, 20 or 40 epochs (PR-11.1), with the selected profile's budget frozen for the out-of-sample run; no in-fold validation carve-out | [LOCKED - Amendment 4] |
| PR-3.9 | Development sample: 1990–1999, carrying the frozen Arm 1 stationarity determination and the frozen Arm 2 d\*/L_max determination. Validation period: 2000–2009, forecast from rolling windows ending before each validation origin under the same geometry as the test folds, used for hyperparameter tuning. Test period: 2010–2025, never touched by tuning or validation, subject to the PR-3.14 boundary trim | [LOCKED — Amendment 3] |
| PR-3.10 | Forecast origin = the day after the CPI release for reference month t−1 | [LOCKED] |
| PR-3.11 | Frozen publication-lag table L_s; CI Invariant 9 | [LOCKED] |
| PR-3.12 | Interim-look safeguard: no locked parameter, architecture choice, or edge-construction rule altered because of an interim result; any change logged as a dated deviation with outcome-independent justification | [LOCKED] |
| PR-3.13 | Hyperparameter identification: for every phase, the owner identifies the hyperparameters that phase exposes and records them in `docs/DECISIONS.md` before that phase's results are seen. The record names the parameter, its frozen or tunable status, and its value or search range. Which parameters exist is pre-registered by this process; what they are tuned to is not | [LOCKED — Amendment 3] |
| PR-3.14 | Validation/test boundary trim: a validation forecast at horizon h is scored only if its label is realised on or before 2009-12, trimmed to whole quarters. Scoreable validation origins 117 / 117 / 114 / 108 across 39 / 39 / 38 / 36 quarterly folds at h = 1/3/6/12, the last scored quarter being Q3 2009 / Q3 2009 / Q2 2009 / Q4 2008. PR-3.5's embargo is not applied at this boundary. Fold geometry is unchanged | [LOCKED — Amendment 3] |

**§4 · Point-in-time discipline**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-4.1 | One get_series_all_releases call per series; persist, hash, slice locally. O(N) | [LOCKED] |
| PR-4.2 | Never-revised market prices: use observations directly; hash on first pull | [LOCKED] |
| PR-4.3 | Revision-prone releases with first-vintage > fold origin: fall back to the series' oldest available vintage, restricted to reference months ≤ month(A) − L_s, logged `vintage_proxy=True` with `proxy_vintage=FV_s`. Never masked, never any vintage other than the oldest. Supersedes Proposal §3.4.1's fallback-to-latest. DU-001 supersedes A-5's revision-prone masking rule only; A-5's Arm 2 additional-masking trigger (PR-4.5) stands, subject to D-046 | [LOCKED — Amendment 3, superseded by DU-001] |
| PR-4.4 | Node presence logged per fold, separately for Arm 1 and Arm 2 | [LOCKED] |
| PR-4.5 | Arm 2 additional masking: series absent from Arm 2 for any fold whose input window begins before (observation start + l*). Bounded by construction, since l* ≤ L_max (PR-5.3); series failing the 84-month pre-2000 history floor take d = 1 and are treated identically to Arm 1 rather than masked | [LOCKED] |

**§5 · Transformations and stationarity**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-5.1 | Arm 1: frozen ex-ante stationarity determination. One ADF (constant, AIC ≤12, 5%) per series, once on the 1990–1999 isolated development sample only, using each series' own available history back to its observation start and never touching 2000 or later. ADF/KPSS disagreement ⇒ default to differencing. Never re-evaluated | [LOCKED] |
| PR-5.2 | Transformation classes frozen by economic class: Δlog for price/quantity indices; first difference for rates and diffusion indices | [LOCKED] |
| PR-5.3 | Arm 2: MLDP FFD. Weights w_0 = 1, w_k = −w_{k−1}(d − k + 1)/k. FFD truncation at τ = 10⁻⁴, fixed — τ is the decay-rate definition and is never tuned. Grid d ∈ {0.00, 0.05, …, 1.00}, fixed. History floor: a series needs ≥84 months of its own observed history strictly before 2000 to enter the search at all; below that floor it takes d = 1 automatically, no exceptions. Step 1 — for every series clearing the floor, run the unconstrained ADF-search (no lookback cap) using that series' own full available history up to 1999-12, and record natural d* and implied l*. Step 2 — L_max = the 75th percentile of that l* distribution across eligible series, a formula committed to before the numbers are seen, reusing the Build Plan Task 3.2.3 percentile convention. Step 3 — d* = min{d ∈ grid : ADF rejects the unit-root null at 5% under the identical Arm 1 ADF specification AND l*(d) ≤ L_max}; fallback d = 1 if no d ≤ 1 satisfies both. d*, l* and cap-binding status reported per series. d* frozen once on pre-2000 data, never re-estimated per fold | [LOCKED] |
| PR-5.4 | Arm 2 eligibility: price and quantity indices only. Rate and diffusion-index series enter Arm 2 identically to Arm 1 | [LOCKED] |
| PR-5.5 | Arm 2 scope: FFD applies to predictor series in both the Granger-screen regressors and the ST-GNN's predictor node features. Target, AR head and decomposition head unaffected in every arm | [LOCKED] |
| PR-5.6 | Toda–Yamamoto dead. Its validity guarantee does not transfer to a horizon-matched transformed target | [LOCKED] |
| PR-5.7 | Disclosed limitation, Arm 1: uniform integer differencing omits the error-correction term for cointegrated pairs (Engle & Granger 1987) — a false-negative risk, bounded empirically by Arm 2. The standalone Johansen count is cancelled | [LOCKED] |
| PR-5.8 | Disclosed limitation, Arm 2: fractionally differenced regressors retain more persistence and may produce liberal finite-sample size in overlapping-target regressions (Valkanov 2003; Ferson, Sarkissian & Simin 2003). d* frozen ex ante ⇒ no selection-induced invalidity. Visible in survivor counts; bounded by Arms 3–4 | [LOCKED] |
| PR-5.9 | Transformations on monthly aggregates only; positivity asserted with a logged exception; arcsinh fallback if ≤ 0 | [LOCKED] |
| PR-5.10 | Frequency dispatcher: quarterly → forward-fill from release date with staleness, never backdated; daily/weekly flows → monthly average through the origin; daily/weekly state variables → last value at/before month-end; monthly-native → pass through | [LOCKED] |

**§6 · Seasonality**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-6.1 | NSA for the target and every predictor with a genuine NSA variant | [LOCKED] |
| PR-6.2 | Fourier-2 uniform control in EVERY Granger equation, EVERY pair, EVERY horizon, BOTH Granger arms. PERMANENT, never tuned | [LOCKED] |
| PR-6.3 | Fourier-2 node features on the CPI/decomposition head and every seasonal predictor node; retained at h = 12 despite near-redundancy | [LOCKED] |
| PR-6.4 | The Fourier-vs-dummies sensitivity is cancelled | [LOCKED] |
| PR-6.5 | SA-exception rule: verify NSA variants; if none, include the underlying-inflation block with the two-item disclosure; drop TCU if no NSA variant | [VERIFY — V-3, V-4] |
| PR-6.6 | Two-item disclosure package: (i) pre-registered limitations text on the Sims/Wallis phase-distortion residual risk, bias direction not signable; (ii) SA-exception edges flagged and separately tabulated in the fold-wise diagnostics. The with/without re-run is cancelled | [LOCKED] |

**§7 · Edge construction**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-7.1 | Specification: π^h = α + Σβ_ℓπ_{t−ℓ} + Σγ_ℓx_{t−ℓ} + Fourier-2 + ε; H₀: all γ = 0 | [LOCKED] |
| PR-7.2 | p = 6, fixed ex ante, decoupled from h. PERMANENT — never tuned, not a hyperparameter. BIC-then-report-F prohibited | [LOCKED] |
| PR-7.3 | HAC-robust Wald, Newey–West, L = max(h−1, 4), at h = 3, 6 and 12. At h = 1, where the h-step windows do not overlap, the HC3 Wald statistic with a restricted wild bootstrap reference (Amendment 4 item 12). Mandatory | [LOCKED - Amendment 4] |
| PR-7.4 | Family: all ordered pairs minus construction-overlap pairs minus CPI components. Quarterly candidates at p_q = 2 in a separately-labelled low-power sub-family. m = 860 at N = 30 | [LOCKED — Amendment 3] |
| PR-7.5 | BH q = 0.05, primary and permanent. No switching rule. BY survivor counts reported as a standing diagnostic only | [LOCKED] |
| PR-7.6 | Arm 2 runs its own fully independent BH pass across the same m = 860 pairs | [LOCKED — Amendment 3] |
| PR-7.7 | Construction-overlap rule: flagged pairs excluded from the test family in both Granger arms; both nodes retained. List frozen at Task 1.1.4 and published | [LOCKED / VERIFY — V-6] |
| PR-7.8 | Empty-graph fallback: the proposal's minimal nearest-neighbour correlation graph, unchanged. Trigger rate reported | [LOCKED] |
| PR-7.9 | The pipeline-prior edge graph is withdrawn permanently | [LOCKED] |
| PR-7.10 | Edges re-estimated per fold from that fold's training window only | [LOCKED] |

**§8 · Graph ablation arms**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-8.1 | Five arms: 1 Granger-BH standard differencing · 2 Granger-BH FFD · 3 correlation-matched (density-matched to Arm 1) · 4 rewired-matched (Arm 1's degree sequence) · 5 no graph | [LOCKED] |
| PR-8.2 | Density matching in Arm 3 is mandatory | [LOCKED] |
| PR-8.3 | Relational structure credited only if the estimated graph beats both Arm 4 and Arm 5 | [LOCKED] |

**§9 · CPI components (Route A)**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-9.1 | Core, food, energy are NOT candidate nodes and do NOT count toward N | [LOCKED] |
| PR-9.2 | Skip-style bottom-up decomposition path | [LOCKED] |
| PR-9.3 | 3-way partition only: {CPILFENS, CPIUFDNS, CPIENGNS}, exact. Shelter embedded inside Core. The 4-way sensitivity is cancelled; CUUR0000SA0L12E removed from verification | [LOCKED] |
| PR-9.4 | Learned linear recombination (3 params, optionally simplex-constrained), fitted in-sample per fold. NOT hard-coded BLS weights | [LOCKED] |
| PR-9.5 | Components are NOT auxiliary multi-output targets — already supervised through the recombination layer; separate auxiliary terms would create an identification problem in the loss | [LOCKED] |
| PR-9.6 | Components are not fractionally differenced in any arm | [LOCKED] |

**§10 · Architecture**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-10.1 | Option C: CPI as graph node + skip connection + explicit linear AR/decomposition head | [LOCKED] |
| PR-10.2 | AR head initialised at the fold's in-sample OLS; lower weight decay on the AR head than on g(·) | [LOCKED] |
| PR-10.3 | AR head at h = 6: π⁶_{t−6→t}; π¹²_{t−12→t}; trailing SD over 6 or 12 months; 1, 3 or 6 lags Δlog CPI; Fourier-2. The lag count and the SD window are tuned together as six head profiles (PR-11.1, DU-005); the baseline is 3 lags and 12 months | [LOCKED - Amendment 4] |
| PR-10.4 | TCN: causal dilated, strict left-padding; receptive field 24–31 months at h = 6–12 (kernel 3, dilations {1,2,4,8}), cap 36; 13–15 months at h = 1 | [LOCKED] |
| PR-10.5 | Two R-GAT layers, relation-specific, built generic for all three relation slots (macro→macro active in V1). Dropout, L2 weight decay, no early stopping | [LOCKED] |
| PR-10.6 | Attention weights and node embeddings exposed as retrievable outputs | [LOCKED] |

**§11 · Hyperparameter policy**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-11.1 | Eight settings are genuine hyperparameters, tuned over the fixed candidate values of DU-007 (registry digest `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb`): AR-head short-lag count, volatility SD window, learning rate, hidden width, shared dropout, epoch budget, forecast-all λ, and the minimum Granger residual df (PR-11.3). Baseline values: 3 lags, 12 months, learning rate 3e-3, width 16, dropout 0.1, 20 epochs, λ = 0.2, df floor 30. Final values set on the 2000–2009 validation period (PR-3.9) by one staged search on Arm 1 at N = 30, in eight cells (four horizons by CPI-only and forecast-all): the winner is the minimum pooled MSE of the 3-seed ensemble-mean CPI forecast over every complete candidate; exact ties go to the candidate ID that sorts first under a string comparison of the IDs, so `I-N10` precedes `I-N2` (and X10 precedes X2 among the benchmark candidates of PR-14.3), and this string order is the registered one; no one-standard-error rule; then frozen. If the baseline-plus-one head or neural retention cannot be supplied from eligible candidates, the run stops and reports. Arms 2 to 5 and the N-sensitivity inherit the selected settings and are refitted. Tuning uses the same fold geometry as the test period: 120-month rolling windows ending before each validation origin, with the same purge and the same embargo. Inner windows shorter than the outer design are not used, because a tuning result obtained under a different geometry does not transfer | [LOCKED - Amendment 4] |
| PR-11.2 | p and the seasonal control specification are NOT hyperparameters. Both feed the BH-corrected p-value family; adaptive selection of either breaks BH's uniformity assumption — the identical failure mode that invalidates BIC-then-report-F. p = 6 and Fourier-2 are frozen by argument, permanently | [LOCKED] |
| PR-11.3 | Minimum Granger residual df: a pair below the floor is not tested and does not enter the BH family (D-025). The floor is tuned over 15, 20 and 30 by validation forecast loss (PR-11.1); baseline 30. Because the floor is selected by forecast loss, q = 0.05 (PR-7.5) does not by itself guarantee nominal FDR for the selected graphs. PR-11.2's fixed p = 6 and Fourier-2 are unchanged | [LOCKED - Amendment 4] |

**§12 · Supervision**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-12.1 | Multi-output vs CPI-only: co-primary A/B. Both run, both reported; neither designated in advance; neither selected post hoc | [LOCKED] |
| PR-12.2 | 𝓛 = 𝓛_CPI + λ·(1/N)Σ𝓛_j^standardised | [LOCKED] |
| PR-12.3 | Auxiliary targets standardised per node by training-window SD before weighting. Mandatory | [LOCKED] |
| PR-12.4 | Per-node auxiliary out-of-sample R² reported as a diagnostic | [LOCKED] |
| PR-12.5 | The "single highest-leverage change" claim is retracted; it is the highest-expected-value untested change | [LOCKED] |
| PR-12.6 | Auxiliary target for a non-CPI node: the horizon-average change of its level representation, (r_{t+h} − r_t)/h, with r the log, raw or arcsinh level its class registers; never the stationary or FFD value. A label enters the loss only if the node is present at the origin and the origin and the endpoint are each published by the cutoff or a verified DU-001 proxy. n_aux = K − 1 is fixed and does not shrink when a node is masked. Adopted by DU-007, which resolves D-063 | [LOCKED - Amendment 4] |

**§13 · Node set**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-13.1 | Candidate pool = the global union, filtered only by mechanical criteria. No literature-belief filter | [LOCKED] |
| PR-13.2 | Reinstated on no-priors grounds: M2, EPU, gold, T10Y3M, FEDFUNDS, RSAFS, TCU, PAYEMS | [LOCKED] |
| PR-13.3 | N = 30, unconditional. No contingency ladder | [LOCKED] |
| PR-13.4 | Mechanical reduction rule (vintage >25% missing · no NSA variant without justified exception · overlap degree ≥3 · history <120 months · reverse Part D order) | [LOCKED] |
| PR-13.5 | Ceilings: 32 (CPI-only) / 40 (forecast-all) | [LOCKED] |
| PR-13.6 | N-sensitivity: N = 20 and N = 40, Arm 1 only, primary horizon, real-data OOS, 1,280 fits. Does not extend to Arm 2 | [LOCKED — Amendment 3] |
| PR-13.7 | Operationally excluded, never on belief: GSCPI · Google Trends · ISM Prices Paid · Manheim · PriceStats/BPP · Cavallo–Kryvtsov stockouts · Baltic Dry · Cass Freight · Zillow ZORI · Case-Shiller 20-city | [LOCKED] |

**§14 · Benchmarks**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-14.1 | Mandatory at every horizon: matched-horizon RW · Atkeson–Ohanian · seasonal naive · gasoline–oil bridge · SARIMA · XGBoost (V1+) | [LOCKED] |
| PR-14.2 | AO and the matched-horizon RW are distinct at h = 1, 3, 6; coincide only at h = 12. Both reported at every horizon | [LOCKED] |
| PR-14.3 | XGBoost built before V2 work begins, one feature pool: lags of all 30 candidate nodes, counted from the origin month. Lag 0 is unavailable under the publication lag, so the 3-lag profiles have at most lags 1 and 2 and the 6-lag profiles at most lags 1 to 5. Same OOS folds, horizons, and inference protocol. The previously specified information-matched configuration is dropped: it handicaps XGBoost with an acknowledged-underpowered screen's blind spots, and Arm 5 already answers the graph-specific question more cleanly (A-13). XGBoost (13 profiles), the bridge regression (6 profiles) and SARIMA (4 order rules) are tuned per horizon on validation folds only, from the candidates fixed in the DU-007 registry (PR-11.1). Selection is per benchmark per horizon on validation folds 0 to 39 under the PR-3.14 trim: minimum pooled MSE on one scored-origin mask per horizon shared by every model, exact ties to the candidate ID that sorts first as text, an incomplete candidate ineligible. The twelve selections are frozen, each with a digest, before the benchmark out-of-sample pass, and only the frozen winners are refitted on test folds 40 to 103; validation and test are reported in separate tables and never pooled. On validation and test folds alike, every SARIMA rule is fitted by the L-BFGS, Nelder-Mead, Powell ladder; S2, S3 or S4 failing on a fold falls back to a labelled S1, (0,1,1)(0,1,1)[12], and stays eligible; a failure of S1 is a failure; the fallback count is reported per horizon; S4 has one implementation for both periods. No fold is dropped for any model: a fold where a model has no forecast is recorded and reported for that model, and metrics are reported as computed, with the adjusted metric beside them; a comparison between two models uses the origins both models reached, for the six benchmarks and the ST-GNN alike. The frozen configurations, both benchmark panels and the selection trace are written to disk (DU-009; Amendment 4 item 6) | [LOCKED - Amendment 4] |
| PR-14.4 | UC-SV recommended, not mandatory, built late if time allows. If a resourcing conflict arises, XGBoost takes priority | [LOCKED] |
| PR-14.5 | All benchmarks receive the identical information set, folds, vintages, and target object | [LOCKED] |

**§15 · Metrics**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-15.1 | MASE denominator = matched-horizon RW, in-sample per fold. Median-of-folds alongside mean | [LOCKED] |
| PR-15.2 | Ratio vs AO reported separately at every horizon | [LOCKED] |
| PR-15.3 | Directional accuracy = sign(π^h_{t→t+h} − π^h_{t−h→t}). Never the YoY level-change sign | [LOCKED] |
| PR-15.4 | Ensemble-mean forecast metrics primary; per-seed dispersion reported | [LOCKED] |
| PR-15.5 | n_eff ≈ T_oos/h reported with every significance statistic. The h = 12 arm is descriptive, not inferential, stated in the results text | [LOCKED] |
| PR-15.6 | Seeds: 5 out of sample (0 to 4). Validation-period tuning uses 3 (0 to 2), a PR-18.5 reduction | [LOCKED - Amendment 4] |

**§16 · Inference**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-16.1 | Giacomini–White (2006) primary — valid for nested models under a fixed rolling window. Plain DM is invalid because the AR head nests the AR/SARIMA benchmark (Clark & West 2006) | [LOCKED] |
| PR-16.2 | Clark–West MSPE-adjusted for the nested AR/SARIMA comparison | [LOCKED] |
| PR-16.3 | DM + HLN for non-nested comparisons, including ST-GNN vs XGBoost in V1 | [LOCKED] |
| PR-16.4 | All HAC bandwidths L ≥ h−1 | [LOCKED] |
| PR-16.5 | Direction guard: a significant difference favouring the baseline is reported as a significant loss | [LOCKED] |
| PR-16.6 | Significance level: 10% for the primary Giacomini–White test, fixed in advance, with n_eff reported alongside every significance statistic | [LOCKED — Amendment 1, O-2 resolved] |
| PR-16.7 | Holm–Bonferroni and the 90% MCS remain V5-scope | [LOCKED] |

**§17 · Reporting and diagnostics**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-17.1 | Stratification by TARGET date primary, origin date secondary. 2000–07 / 2008–19 / 2020–25, plus a trimmed arm excluding target months 2020M3–2020M8, both reported | [LOCKED] |
| PR-17.2 | Fold-wise graph diagnostics, both Granger arms: candidate-test count · BH survivors · BY survivors · degree distribution · isolates · adjacent-fold Jaccard · fallback-trigger rate · node-presence count · SA-exception-edge count · Arm 2: d*, l*, and L_max-cap-binding flag per series | [LOCKED] |
| PR-17.3 | Interpretability-language constraint stated before any attention figure | [LOCKED] |
| PR-17.4 | Neutral statistical expectation: right-skewed degree distribution; isolate fraction 30–60%; fallback-trigger rate <10% of folds | [LOCKED] |
| PR-17.5 | Regime-break expectation for the 2010–2019 and 2013–2022 training folds | [LOCKED] |
| PR-17.6 | Sparse-graph expectation: surviving graph dominated by price-pipeline and underlying-inflation blocks; labour/activity/housing/money largely isolates. A finding about screen power, not a failure | [LOCKED] |

**§18 · Compute**

| ID | Content | Status |
| :---- | :---- | :---- |
| PR-18.1 | Run matrix: 64 quarterly test folds. 12,800 core OOS + 1,280 N-sensitivity = 14,080 OOS fits. Validation-period fits are additional and run a reduced matrix per PR-18.5. Benchmarks CPU, outside the GPU budget | [LOCKED — Amendment 3] |
| PR-18.2 | Budget: 78.2 / 117.3 / 234.7 / 469.3 GPU-hours at 20/30/60/120 s per fit, kept as the planning ledger. Measured for the Arm 1 model trained on CPI alone (D-084): 0.196 to 0.536 s of wall time per fit with 4 workers on one GPU, over 20 or 40 epochs and width 16 or 32. A recorded measurement, not asserted | [LOCKED - Amendment 4] |
| PR-18.3 | Per-fit time was measured to size compute, on CPU (D-079) and on GPU (D-084). Handled reactively if it becomes a problem. No contingency ladder [two de-escalation scenarios are pre-specified and inactive; see Amendment 4, item 4] | [LOCKED - Amendment 4] |
| PR-18.4 | Reserve: 20 GPU-hours | [LOCKED] |
| PR-18.5 | Validation-period compute: tuning runs a reduced matrix relative to PR-18.1. What is reduced, and by how much, is recorded in `docs/DECISIONS.md` before tuning runs. The reduction is chosen on compute grounds and never on tuning outcomes. Recorded reduction: Arm 1 at N = 30 only, and 3 seeds against 5; at most 24,000 validation fits on 40 folds, of which at most 22,800 fall on the folds PR-3.14 leaves scored | [LOCKED - Amendment 4] |

**§19 · CI invariants**

| ID | Invariant | Status |
| :---- | :---- | :---- |
| PR-19.1 | (a) The MASE scorer, applied to the matched-horizon random walk over each fold's own training window, returns 1.000 to floating-point tolerance on every fold and every horizon. (b) On synthetic data without regime change, the random walk's out-of-sample MASE averages 1.000 within a tolerance fixed by simulation before any real result. (c) Real-data out-of-sample random-walk MASE is reported per fold and not asserted | [LOCKED] |
| PR-19.2 | The temporal encoder cannot see the future: perturbing any input at t+1 or later leaves the output at t bit-identical | [LOCKED] |
| PR-19.3 | No training index lies within the embargo of any test index; no label window overlaps a test window. Asserted per fold with E = max(3, h−1) | [LOCKED] |
| PR-19.4 | A masked-out target step contributes exactly zero gradient | [LOCKED] |
| PR-19.5 | Edges are recoverable on a synthetic economy with a known directed dependency, with the reverse direction rejected at the stated FDR | [LOCKED] |
| PR-19.6 | Determinism: same seed and configuration produce identical numbers on a fresh machine of the same device class (DU-008, confirmed by the team in DU-010). The registered run fits on CUDA only, in validation tuning and out of sample alike; CPU and CUDA numbers are not equated and no tolerance is set | [LOCKED - Amendment 4] |
| PR-19.7 | The manifest hash changes if and only if an input changed | [LOCKED] |
| PR-19.8 | Significance-testing code validated against synthetic cases with known answers before use on real predictions | [LOCKED] |
| PR-19.9 | Invariant 9: at every origin, the last non-missing reference month for each series equals the frozen L_s, confirmed independently by the vintage slice | [LOCKED] |
| PR-19.10 | Invariant 10: the frozen stationarity/transformation configuration (Arm 1 flags and Arm 2 d* values) is identical across every fold; any per-fold variation raises an error | [LOCKED] |
| PR-19.11 | Invariant 11: no construction-overlap-flagged pair appears in any fold's Granger test family, in either Granger arm | [LOCKED] |
| PR-19.12 | Invariant 12: at every origin, no feature value derives from a vintage dated after that origin, except values proxied under PR-4.3, which come from a post-dated vintage by design, are logged `vintage_proxy=True`, and are listed in the fold output. The exemption is confined to those values; every other feature is checked exactly | [LOCKED — Amendment 3, carve-out stated] |
| PR-19.13 | Invariant 13: the FFD weight recursion reproduces the exact first difference at d = 1 and the identity at d = 0, asserted numerically at build time | [LOCKED] |

**§20 · Items requiring a decision before Task 1.2 executes**

* Two, both carried forward from v3 and untouched by the current letter: PR-1.5 (operational success criterion) and PR-16.6 (significance level). **Both RESOLVED by Amendment 1 on 2026-09-23 (Heera Mathew); see the amendment log.**

* Eight verification executions, none a decision: V-1 through V-8. V-1 (ALFRED first-vintage sweep) is the only critical-path item and costs roughly half a day.

**PART E · CONSOLIDATED REFERENCES**

Adams, B., Loewenstein, L., Montag, H., & Verbrugge, R. (2022/2024). Disentangling rent index differences: Data, methods, and scope; New-tenant rent passthrough and the future of rent inflation. BLS OSMR / FRB Cleveland. [https://www.bls.gov/osmr/research-papers/2022/ec220100.htm](https://www.bls.gov/osmr/research-papers/2022/ec220100.htm) · [https://www.clevelandfed.org/publications/economic-commentary/2024/ec-202417](https://www.clevelandfed.org/publications/economic-commentary/2024/ec-202417)

Ambrose, B. W., Coulson, N. E., & Yoshida, J. (2018). The repeat rent index. Review of Economics and Statistics, 100(4), 609–621. [https://doi.org/10.1162/rest_a_00709](https://doi.org/10.1162/rest_a_00709)

Ang, A., Bekaert, G., & Wei, M. (2007). Do macro variables, asset markets, or surveys forecast inflation better? Journal of Monetary Economics, 54(4), 1163–1212. [https://doi.org/10.1016/j.jmoneco.2006.04.006](https://doi.org/10.1016/j.jmoneco.2006.04.006)

Atkeson, A., & Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? FRB Minneapolis Quarterly Review, 25(1), 2–11.

Bai, S., Kolter, J. Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271.

Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism. Notices of the AMS, 61(5), 458–471.

Baker, S. R., Bloom, N., & Davis, S. J. (2016). Measuring economic policy uncertainty. Quarterly Journal of Economics, 131(4), 1593–1636. [https://doi.org/10.1093/qje/qjw024](https://doi.org/10.1093/qje/qjw024)

Ball, L., & Mazumder, S. (2019). A Phillips curve with anchored expectations and short-term unemployment. Journal of Money, Credit and Banking, 51(1), 111–137.

Baumeister, C., & Kilian, L. (2014). Do oil price increases cause higher food prices? Economic Journal, 124(559), 1577–1600. [https://doi.org/10.1111/ecoj.12047](https://doi.org/10.1111/ecoj.12047)

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. JRSS-B, 57(1), 289–300.

Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. Annals of Statistics, 29(4), 1165–1188. [https://doi.org/10.1214/aos/1013699998](https://doi.org/10.1214/aos/1013699998)

Bognanni, M. (2018). An assessment of the ISM manufacturing price index for inflation forecasting. FRB Cleveland Economic Commentary 2018-05.

Bryan, M. F., & Cecchetti, S. G. (1994). Measuring core inflation. In N. G. Mankiw (Ed.), Monetary Policy (pp. 195–215). University of Chicago Press. [https://www.nber.org/chapters/c8332](https://www.nber.org/chapters/c8332)

Bryan, M. F., Cecchetti, S. G., & Wiggins, R. L. (1997). Efficient inflation estimation. NBER Working Paper 6183. [https://doi.org/10.3386/w6183](https://doi.org/10.3386/w6183)

Bryan, M. F., & Meyer, B. (2010). Are some prices in the CPI more forward looking than others? We think so. FRB Cleveland Economic Commentary 2010-02.

Bryan, M. F., Meyer, B. H., & Parker, N. B. (2015). The inflation expectations of firms. FRB Atlanta Working Paper 2014-27a.

Busbridge, D., Sherburn, D., Cavallo, P., & Hammerla, N. Y. (2019). Relational graph attention networks. arXiv:1904.05811.

Campa, J. M., & Goldberg, L. S. (2005). Exchange rate pass-through into import prices. REStat, 87(4), 679–690. · Goldberg, L. S., & Campa, J. M. (2010). The sensitivity of the CPI to exchange rates. REStat, 92(2), 392–407.

Cavallo, A., & Rigobon, R. (2016). The Billion Prices Project. JEP, 30(2), 151–178. · Cavallo, A., & Kryvtsov, O. (2023). What can stockouts tell us about inflation? Journal of International Economics, 146.

Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. Scientific Reports, 8, 6085.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD 2016, 785–794. [https://doi.org/10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

Choi, H., & Varian, H. (2012). Predicting the present with Google Trends. Economic Record, 88(s1), 2–9.

Christiano, L. J., Eichenbaum, M., & Evans, C. L. (1999). Monetary policy shocks: What have we learned and to what end? In Handbook of Macroeconomics Vol. 1A. Elsevier.

Clark, T. E. (1995). Do producer prices lead consumer prices? FRB Kansas City Economic Review, 80(3), 25–39.

Clark, T. E., & West, K. D. (2006). Using out-of-sample mean squared prediction errors to test the martingale difference hypothesis. Journal of Econometrics, 135(1–2), 155–186. · Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. Journal of Econometrics, 138(1), 291–311. [https://doi.org/10.1016/j.jeconom.2006.05.023](https://doi.org/10.1016/j.jeconom.2006.05.023)

Croushore, D., & Stark, T. (2001). A real-time data set for macroeconomists. Journal of Econometrics, 105(1), 111–130.

Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. JASA, 74(366), 427–431.

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. JBES, 13(3), 253–263.

Dolado, J. J., & Lütkepohl, H. (1996). Making Wald tests work for cointegrated VAR systems. Econometric Reviews, 15(4), 369–386. [https://doi.org/10.1080/07474939608800362](https://doi.org/10.1080/07474939608800362)

Edelstein, P., & Kilian, L. (2007/2009). Retail energy prices and consumer expenditures; commodity-price inflation forecast analysis. University of Michigan.

Emery, K. M., & Chang, C.-P. (1996). Do wages help predict inflation? FRB Dallas Economic Review, Q1, 2–9.

Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. Econometrica, 55(2), 251–276. [https://doi.org/10.2307/1913236](https://doi.org/10.2307/1913236)

Estrella, A., & Mishkin, F. S. (1997). The predictive power of the term structure of interest rates in Europe and the United States. European Economic Review, 41(7), 1375–1401.

Faust, J., & Wright, J. H. (2013). Forecasting inflation. In Handbook of Economic Forecasting Vol. 2A, 2–56. Elsevier. (General survey reference. NOT used to support the target-object formula.)

Ferson, W. E., Sarkissian, S., & Simin, T. T. (2003). Spurious regressions in financial economics? Journal of Finance, 58(4), 1393–1413. (persistent-regressor size distortion — Arm 2 disclosure, A-6.3)

Friedman, M., & Schwartz, A. J. (1963). A monetary history of the United States, 1867–1960. Princeton University Press.

Furlong, F., & Ingenito, R. (1996). Commodity prices and inflation. FRB San Francisco Economic Review, 2, 27–47.

Geweke, J., & Porter-Hudak, S. (1983). The estimation and application of long memory time series models. Journal of Time Series Analysis, 4(4), 221–238. (GPH — the estimator NOT used; see A-6.3)

Ghysels, E., & Perron, P. (1993). The effect of seasonal adjustment filters on tests for a unit root. Journal of Econometrics, 55(1–2), 57–98. (cited only for its actual scope — univariate unit-root testing. Its prior attribution to the two-sided-filter Granger-distortion claim is withdrawn; that claim rests on Sims 1974 and Wallis 1974 alone.)

Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. Econometrica, 74(6), 1545–1578. [https://doi.org/10.1111/j.1468-0262.2006.00718.x](https://doi.org/10.1111/j.1468-0262.2006.00718.x)

Gordon, R. J. (2013). The Phillips Curve is alive and well. NBER Working Paper 19390.

Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? JAE, 37(5), 920–964. [https://doi.org/10.1002/jae.2910](https://doi.org/10.1002/jae.2910)

Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. Econometrica, 37(3), 424–438.

Grishchenko, O. V., & Huang, J. Z. (2013). The inflation risk premium: Evidence from the TIPS market. Journal of Fixed Income, 22(4), 5–30.

Groen, J. J. J., Paap, R., & Ravazzolo, F. (2013). Real-time inflation forecasting in a changing world. JBES, 31(1), 29–44.

Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. RFS, 33(5), 2223–2273.

Hamilton, J. D. (2009). Causes and consequences of the oil shock of 2007–08. BPEA, 2009(1), 215–261.

Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. Econometrica, 79(2), 453–497.

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. IJF, 13(2), 281–291.

Hazell, J., Herreño, J., Nakamura, E., & Steinsson, J. (2022). The slope of the Phillips Curve: Evidence from U.S. states. QJE, 137(3), 1299–1344.

Hodrick, R. J. (1992). Dividend yields and expected stock returns: Alternative procedures for inference and measurement. RFS, 5(3), 357–386. (overlapping-observation variance inflation)

Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. Econometrica, 59(6), 1551–1580. (cited for the record; the standalone Johansen diagnostic is cancelled, superseded by Arm 2)

Knotek, E. S. II, & Zaman, S. (2017). Nowcasting U.S. headline and core inflation. JMCB, 49(5), 931–968. [https://doi.org/10.1111/jmcb.12401](https://doi.org/10.1111/jmcb.12401)

Koenig, E. F. (2002). Using the Purchasing Managers' Index. FRB Dallas EFPR, 1(6).

Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. Journal of Econometrics, 54(1–3), 159–178.

López de Prado, M. (2018). Advances in financial machine learning. John Wiley & Sons. (Chapter 5 — fixed-width-window fractional differencing, the Arm 2 procedure; also purging and embargoing)

McCarthy, J. (2000). Pass-through of exchange rates and import prices to domestic inflation in some industrialized economies. FRBNY Staff Report 111.

McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. JBES, 34(4), 574–589. [https://doi.org/10.1080/07350015.2015.1086655](https://doi.org/10.1080/07350015.2015.1086655)

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021). Forecasting inflation in a data-rich environment. JBES, 39(1), 98–119. [https://doi.org/10.1080/07350015.2019.1637745](https://doi.org/10.1080/07350015.2019.1637745) (Their target is the single-month object π_{t+h}, with accumulated figures built from separately-produced direct forecasts. This paper does NOT support the cumulative target-object formula and its prior attribution is withdrawn.)

Meyer, B. H., Venkatu, G., & Zaman, S. (2013). Forecasting inflation? Target the middle. FRB Cleveland Economic Commentary 2013-05.

Modugno, M. (2013). Now-casting inflation using high-frequency data. IJF, 29(4), 664–675.

Naghi, A. A. (2024). The benefits of forecasting inflation with machine learning: New evidence. Journal of Applied Econometrics. [https://onlinelibrary.wiley.com/doi/full/10.1002/jae.3088](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.3088) — the SHAP-by-horizon finding requires independent verification before citation in the report.

Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica, 55(3), 703–708. [https://doi.org/10.2307/1913610](https://doi.org/10.2307/1913610)

Peneva, E. V., & Rudd, J. B. (2017). The passthrough of labor costs to price inflation. JMCB, 49(8), 1777–1802.

Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. JASA, 89(428), 1303–1313.

Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling relational data with graph convolutional networks. ESWC 2018, 593–607.

Sims, C. A. (1974). Seasonality in regression. JASA, 69(347), 618–626. · Wallis, K. F. (1974). Seasonal adjustment and relations between variables. JASA, 69(345), 18–31. (the sole citation basis for the two-sided-filter Granger-distortion claim)

Smith, J. K. (2004). Weighted median inflation: Is this core inflation? JMCB, 36(2), 253–263.

Smyl, S. (2020). A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting. IJF, 36(1), 75–85.

Stock, J. H., & Watson, M. W. (1999). Forecasting inflation. JME, 44(2), 293–335. · (2007). Why has U.S. inflation become harder to forecast? JMCB, 39(s1), 3–33. [https://doi.org/10.1111/j.1538-4616.2007.00014.x](https://doi.org/10.1111/j.1538-4616.2007.00014.x) · (2010). Modeling inflation after the crisis. FRB Kansas City symposium.

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy. IJF, 16(4), 437–450.

Toda, H. Y., & Yamamoto, T. (1995). Statistical inference in vector autoregressions with possibly integrated processes. Journal of Econometrics, 66(1–2), 225–250. [https://doi.org/10.1016/0304-4076(94)01616-8](https://doi.org/10.1016/0304-4076(94)01616-8) (cited for the record; withdrawn from the specification — its validity guarantee does not transfer to a horizon-matched transformed target)

Valkanov, R. (2003). Long-horizon regressions: Theoretical results and applications. Journal of Financial Economics, 68(2), 201–232. (persistent regressors in overlapping long-horizon regressions — Arm 2 disclosure, A-6.3)

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. ICLR 2018.

Yamada, H., & Toda, H. Y. (1998). Inference in possibly integrated vector autoregressive models: Some finite sample evidence. Journal of Econometrics, 86(1), 55–95.

Wu, Z., Pan, S., Long, G., Jiang, J., & Zhang, C. (2019). Graph WaveNet for deep spatial-temporal graph modeling. IJCAI 2019, 1907–1913. (multi-node supervision precedent; regime caveat noted in A-11)

**END OF BLUEPRINT v5 — LOCKED.**

---

**AMENDMENT LOG**

Amendments are dated and appended. An amendment never edits the text of an
earlier version; it is recorded here and the resulting document is frozen as a
new version in `docs/preregistration.FROZEN.md`.

**Amendment 1 — 2026-09-23 · decided by Heera Mathew · recorded in #phase-1-data-engine**

Resolves the three items left open at the v1.0 freeze.

1. **O-2 / PR-16.6 — significance level.** Set to 10% for the primary
   Giacomini–White test, with n_eff reported alongside every significance
   statistic. At n_eff ≈ 50 at h = 6, a 5% threshold has low power against
   realistic forecast improvements, and no more credible alternative was
   available at the time of freezing.

2. **O-1 / PR-1.5 — operational success criterion.** The ST-GNN beats the full
   §14 benchmark panel, including XGBoost, on median-of-folds MASE at h = 6,
   with a Giacomini–White test significant at 10% per PR-16.6 and the §16
   direction guard satisfied. h = 6 is the sole gating horizon. h = 1, h = 3
   and h = 12 continue to run and are reported in full but do not gate the
   success declaration; h = 1 remains the statistical-power arm and h = 12
   remains descriptive.

3. **Test-origin count.** 312 monthly test origins across 26 folds (2000-01 to
   2025-12), replacing the earlier 300. 2000-01 through 2025-12 is arithmetically
   312 — 26 folds × 12-month test blocks — so the 300 was an error rather than a
   design choice: it was the count scoreable at h = 12 standing where the total
   origin count belonged, which is why n_eff ≈ 25 sat correctly beside it. The
   two are now stated separately. The 312 count includes origins whose label is
   realized after 2025-12 and therefore cannot be scored at that horizon, so the
   scoreable count and n_eff are reported per horizon: h = 1 → 311 / ≈ 311 ·
   h = 3 → 309 / ≈ 103 · h = 6 → 306 / ≈ 51 · h = 12 → 300 / ≈ 25.

   Two derived figures follow from the recount: the annual-re-estimation compute
   ratio moves from 11.5× to 12× (312 ÷ 26), and the "Why 1990" rationale now
   states 312 origins and 300 scoreable at h = 12 rather than a single 300.

   **Note on direction.** This correction is the blueprint moving to match the
   code, which is the reverse of the 21 Sep 2026 ruling that the code moves where
   the two disagree. The ruling is not overturned. It is displaced here only
   because the code is arithmetically demonstrable and the blueprint figure was
   an error, not a design choice.

**Amendment 1, correction (a).** §20's O-2 row cited PR-15.6; the register entry
is PR-16.6. Typographical, no change of meaning. Recorded separately from the
resolutions above because it is a correction, not a decision. PR-15.6 is a real
entry ("Seeds: 5"), so the reference resolved to the wrong target rather than to
nothing; every other `PR-x.y`, `A-n` and `§n` cross-reference in the document was
checked and resolves correctly.

**No out-of-sample result existed at the time of this amendment.**

**Amendment 2 — 2026-09-25 · proposed by Heera Mathew in review of #15 · recorded in that pull request's approval comment**

Widens PR-19.1 from an exact equality to a tolerance band.

1. **PR-19.1 — naive random-walk MASE.** The invariant now reads that a naive
   random-walk forecast scores *approximately* MASE = 1.000, with a tolerance
   range of 0.8 to 1.3, on every fold and every target. The previous text
   asserted exact equality. Status is unchanged at [LOCKED]; only the middle
   cell of the row is replaced.

**No out-of-sample result existed at the time of this amendment.**

**Amendment 3 — 2026-10-21 · decided by the team on the 21 October call and by Heera Mathew in pull request #144 · recorded in that pull request, in #phase-1-data-engine and in #all-project-abacus**

Two groups. Items 1 to 5 record the vintage-proxy approach agreed on 2026-09-22
and ruled on 2026-09-28, and discharge V-1; the evidence is the extended vintage
classification in pull request #122, which swept and classified 52 of the 56
candidate rows. Items 6 to 9 are design changes agreed on the 21 October
call. Item 10 re-times V-7 to follow D-046.

1. **PR-3.2 — study start.** The ≥80% pool-coverage rule cannot be satisfied.
   V-1 computed all three defensible readings of A-5's "candidate pool" and none
   permits a 1990 start, nor the documented 2000 fallback: coverage at 1990 is
   9.6%, 12.8% and 34.6% under readings (a), (b) and (c), and at 2000 is 34.6%,
   38.5% and 53.8%. The ≥80% threshold is first met on 2014-11-25, 2014-03-07
   and 2013-06-03 respectively, and a 2015 start leaves roughly 130 months
   against the 432-month index that produces PR-3.6's label counts.

   PR-3.2 is repurposed rather than removed. The study start is 1990. Coverage
   is still computed and reported, as a measurement. The ≥80% date under
   reading (a), 2014-11-25, is the documented boundary between the proxied era
   and the genuine point-in-time era.

2. **PR-4.3 and PR-19.12 — masking replaced by the oldest-vintage proxy.**
   Under DU-001, a revision-prone series whose fold or origin precedes its first
   ALFRED vintage falls back to its oldest available vintage rather than being
   masked. The tainted values enter the dataset and the ex-post control steps
   assess whether the taint had material impact. This reverses PR-4.3's masking
   rule and requires a carve-out in Invariant 12, confined to proxied values,
   which are logged `vintage_proxy=True` and listed per fold. Every other
   feature is checked exactly as before.

   **The five control steps**, recorded in full because the approach rests on
   them. Two ex ante, before anything runs: (1) predictors that are market
   prices are unaffected and pass; (2) of the rest, any whose first vintage
   begins after 2000 is labelled vintage-tainted. Three ex post, after results:
   (3) identify which predictors the edge analysis shows as strong drivers;
   (4) for those only, run an ALFRED-versus-FRED comparison over the clean
   period from 2015; (5) compare post-2015 MASE and MAE against pre-2015 for
   discernible degradation. Steps 3 to 5 are lookback tests. No feedback loop
   is established and no retroactive selection or design change is made on
   their basis, which is what keeps the approach inside PR-3.12.

   Classification of the 52 swept rows: 13 GREEN, 15 CLEAN, 22 VINTAGE TAINTED,
   2 UNAVAILABLE. NFCI and CSUSHPINSA are kept tainted: the Chicago Fed
   re-estimates NFCI across its whole history as inputs are revised, and
   Case-Shiller revises as late-recorded sales arrive, concentrated in the
   recent months a forecast origin depends on. Neither is a rebasing, so
   D-006's reasoning does not reach them.

3. **PR-13.3 — N = 30 left unamended, deliberately.** The row reads "N = 30,
   unconditional. No contingency ladder", while the design runs an
   N-sensitivity arm at N = 20 and N = 40. The arm is a sensitivity analysis,
   not a contingency ladder: N = 30 remains the base case and the success
   criterion is declared at N = 30. The row stands. This entry records the
   decision so the apparent conflict is resolved on file.

4. **V-5 — two series withdrawn from FRED.** `SPGSCI` (stretch table row 43)
   and `GOLDAMGBD228NLBM` (row 44) both return HTTP 400, "the series does not
   exist". For gold this confirms the availability flag V-5 already carried.
   Under A-8's mechanical rule a series failing the ALFRED-native filter drops,
   documented. Both are dropped. Neither is in the 30-node set, so V1 is
   unaffected, and PR-13.2's reinstatement of gold is not overturned:
   reinstatement returns a series to the candidate pool, and A-8's filters then
   decide node membership. Four further rows carry no resolvable FRED ID —
   D-40, D-49, D-50, D-51 — and are recorded unavailable. All four are optional
   Part D rows.

5. **PR-7.4, PR-7.6 and §A — the node count and the Granger family.** The
   reconciled candidate universe is 56: 51 predictors (C-1 to C-30, D-31 to
   D-51) plus 5 rows on the target tab. The earlier figure of 55 counted 4
   target-tab rows because shelter was removed from the Task 1.1.4
   verification checklist when the four-way partition was cancelled (PR-9.3),
   and remains on the sheet as a fifth row. Of the 56, four have no FRED ID,
   so 52 were swept.

   The node set is 30, as frozen in `config/frozen_series_config_v1.json`: 29
   predictors plus the CPIAUCNS target. PI and TCU are excluded for having no
   monthly NSA route. The three Route A decomposition inputs are not nodes. The
   29 predictors are 28 Part C rows plus WPUID61, a Part D row.

   **N = 30 counts the CPI target among the thirty.** The family is therefore
   870 ordered pairs, less 10 for the five construction-overlap pairs, giving
   **m = 860**, as recorded in D-026 and published in the frozen configuration.
   §A's "30 candidate nodes (31 with the CPI target), ordered directed pairs =
   930, less ~12 ⇒ m ≈ 918" is superseded, as is the figure of 918 wherever it
   appears. PR-7.4 and the §7 test-family row read "m ≈ 918 at N = 30", which
   is arithmetically impossible: 918 requires 31 nodes. Both are corrected. The
   sixth pre-registered overlap pair, TCU–INDPRO, is omitted because neither
   endpoint is in the node set. `docs/technical-specification.md` recorded this
   contradiction as unresolved and is corrected in the same pull request.

6. **PR-3.3, PR-18.1 and PR-18.2 — quarterly re-estimation.** Annual
   re-estimation leaves a fitted model and an estimated graph in service for up
   to eleven months, and an h = 12 label from a fold year's last origin is
   realised twenty-four months after the fit. The forecast is made from a model
   materially older than the data it is fed, which is not how a forecasting
   system is operated and which weakens the comparison against the benchmarks
   the success criterion names. Re-estimation moves to quarterly. Origins and
   vintage slicing are unchanged at monthly. Each quarter's edges are estimated
   at that quarter's first origin, so the backward leak D-022 rejects within an
   annual fold does not arise.

   The run matrix follows the test period set in item 7: 64 quarterly test
   folds, 12,800 core OOS fits and 1,280 N-sensitivity fits, 14,080 in total
   against the previous 5,720. PR-13.6's N-sensitivity count moves from 520
   fits to 1,280 with the fold count. The budget restates to 78.2 / 117.3 / 234.7 /
   469.3 GPU-hours at 20 / 30 / 60 / 120 seconds per fit, against the unchanged
   100–150 budget and 20-hour reserve. No fit has yet been timed on GPU; the
   four rates remain assumptions, as they were at the v1.0 freeze. Should the
   measured rate put the matrix outside the budget, the adjustment is made in
   the sensitivity arms rather than by returning to annual re-estimation.

7. **PR-3.9 — a real validation period.** The previous design made 1990–1999 an
   isolated development sample and tuned inside it on sub-windows of two to five
   years. Those sub-windows do not resemble the ten-year rolling window the test
   folds use, so the tuning did not transfer: the method tuned was not the
   method tested. The validation period becomes 2000–2009, forecast from rolling
   windows ending before each validation origin, under the same geometry as the
   test folds. 1990–1999 remains the training history those windows draw on and
   keeps the two frozen determinations that must sit on pre-2000 data: the
   Arm 1 stationarity classification and the Arm 2 d\*/L_max search. The test
   period is 2010–2025 and is never touched by tuning or validation.

   PR-11.1 and A-10 carried the superseded mechanism explicitly, as a nested
   walk-forward on 60–84 month inner windows rolled for two to four cycles,
   and are replaced. Tuning now uses the same 120-month rolling geometry,
   purge and embargo as the test folds. The shorter inner windows existed
   because a 120-month window fits barely one cycle inside a ten-year sample,
   and that constraint goes away once tuning has a period of its own.

   The cost is stated rather than hidden: the test period falls from 26 fold
   years to 16, test origins from 312 to 192, and n_eff at h = 6 from roughly
   51 to roughly 31, at h = 12 from roughly 25 to roughly 15. This is accepted
   because Amendment 1 made h = 6 the sole gating horizon and h = 12
   descriptive-only, so the count that falls furthest carries no inferential
   weight, and because a tuning procedure whose results do not transfer is
   worth less than the origins it costs. O-2's choice of a 10% significance
   level is unaffected and if anything reinforced: it was set because a 5%
   threshold has low power at n_eff ≈ 50, and n_eff at h = 6 is now lower
   still. PR-3.8's bar on an in-fold validation carve-out is unaffected: the
   validation period is a separate span, not a carve-out inside a fold.

8. **PR-3.13 and PR-18.5 — hyperparameters and the cost of tuning them.** A-10
   names λ and hidden width as the genuine hyperparameters and freezes p = 6
   and Fourier-2 permanently, but the list was never claimed exhaustive and the
   phases built since expose more. What is pre-registered is the process, not
   the values: for every phase, the owner identifies the hyperparameters that
   phase exposes and records them in `docs/DECISIONS.md` before that phase's
   results are seen, naming the parameter, its frozen or tunable status, and
   its value or search range. Recording which parameters exist before the
   results are seen is what prevents a parameter being discovered and tuned
   after the fact, which PR-3.12 forbids. Tuned values are set on the
   validation period of item 7 and are not pre-registered.

   Tuning on a real validation period costs GPU time the previous design did
   not spend, and PR-18.1 counts test fits only. Validation therefore runs a
   reduced matrix, and what is reduced is recorded in `docs/DECISIONS.md`
   before tuning runs. The reduction is chosen on compute grounds and never on
   tuning outcomes. Fixing the reduction here would commit to numbers no
   measurement supports; leaving it unstated would leave the tuning procedure
   unregistered. Recording the rule and the resulting choice does neither.

9. **`EDGES_DIGEST` — the pinned edge hash is invalidated by item 6.** D-031
   pins the SHA-256 of the edge lists for all 104 (fold, horizon) graphs, 26
   annual folds by four horizons, and the notebook asserts it on every run.
   Quarterly re-estimation produces 256 test graphs over 64 test folds, and
   each graph is built from a different as-of history than its annual
   predecessor, so neither the count nor the contents survive. The assert will
   fail on the first quarterly build.

   The 40 quarterly validation folds of item 7 carry graphs on the same terms,
   160 of them at four horizons, estimated at each quarter's first origin from
   that quarter's as-of history exactly as a test fold's are. They are part of
   the determinism claim Invariant 6 makes, so the digest covers all 416
   (fold, horizon) graphs, 256 test plus 160 validation, and not the test
   subset. One digest, one fold-id sequence (0 to 103). The compute these
   graphs cost sits in the PR-18.5 reduced validation matrix and stays outside
   PR-18.1's totals.

   That failure is a consequence of this amendment, not an Invariant 6 finding.
   D-031's rule that a digest mismatch "is never handled by re-pinning" governs
   an unexplained mismatch under an unchanged design, which is what the
   tripwire exists to catch. A new digest is computed and pinned after the
   first quarterly build, approved by the owner as D-031 requires, and D-031's
   rule resumes against that new value. The old digest is retained in the
   decision log as the record of the annual-fold design.

10. **V-7 timing.** V-7, the Arm 2 d\*/L_max determination over the
    FFD-eligible series, was timed to Task 1.1.4. D-046 places the Arm 2
    build in the ablation block, so V-7 is re-timed to that block, to
    complete before any Arm 2 run. The data window is unchanged: each
    series' own available history up to 1999-12, which keeps the
    determination inside PR-3.9's development sample and isolated from the
    validation period (2000–2009) and the test period (2010–2025).
    Under the oldest-vintage proxy in item 2, that history carries later
    revisions; this is the limitation already recorded there, not a new one.
    Task 1.1.4 closes without V-7.

11. **PR-3.9 — validation forecasts whose labels land in the test period.**
    Item 7 made 2000–2009 the validation period and 2010–2025 the test period,
    and PR-3.9 says the test period is never touched by tuning or validation.
    That is not true of every validation forecast as the period was drawn. The
    target at origin t and horizon h is the annualised cumulative log change
    from t to t+h (A-1), so a forecast from an origin in the last h months of
    the validation period has its label realised at or after 2010-01, and
    tuning would score it against a CPI value drawn from the test period.

    The rule: **a validation forecast at horizon h is scored only if its label
    is realised on or before 2009-12, trimmed to whole quarters.** Trimming at
    the quarter keeps a quarterly fold from being partly scored, so the stop is
    a fold boundary at every horizon:

    | h | Last scored quarter | Last origin | Last label | Scoreable origins | Scoreable folds |
    |---|---|---|---|---|---|
    | 1 | Q3 2009 | 2009-09 | 2009-10 | 117 | 39 |
    | 3 | Q3 2009 | 2009-09 | 2009-12 | 117 | 39 |
    | 6 | Q2 2009 | 2009-06 | 2009-12 | 114 | 38 |
    | 12 | Q4 2008 | 2008-12 | 2009-12 | 108 | 36 |

    PR-3.5's embargo is not applied at this boundary: no fit spans it, because
    validation folds and test folds are fitted separately on separate windows,
    and the trim removes the offending forecasts outright rather than buffering
    them.

    The fold geometry does not change. The 120-month span, the purge, the
    in-fold embargo, the quarterly step and the fold-id sequence are untouched,
    and what changes is which validation forecasts tuning is allowed to score.

    Ruled by Heera Mathew on issue #199 and pull request #201, 2026-10-30.
    PR-11.1 puts tuning on this period and Task 6a.1.1 executes it, so the trim
    is registered before any tuning run, and the scoreable counts feed PR-18.5's
    reduced validation matrix.

12. **PR-19.1 — naive random-walk MASE, rewritten to test the code rather than
    the economy.** Amendment 2 replaced exact equality with the 0.8 to 1.3 band
    when the only measurement available was 0.879, on a synthetic fold. Measured
    on validation folds only, at h = 6, the band does not hold: the median
    out-of-sample random-walk MASE is 1.97 under quarterly re-estimation, with 8
    of 40 folds inside the band, and 2.29 under annual, with 1 of 10. The
    computation was checked before the band was: numerator and denominator read
    the same horizon and the same target transform.

    The ratio is the random walk's test-window mean absolute error over its own
    training-window mean absolute error, so it measures how much more volatile a
    test window was than the window the model trained on. That is a property of
    the economy, not of the code, and no fixed band separates a scoring bug from
    a volatile period. The invariant therefore moves onto quantities the code
    controls, and the middle cell of the row is replaced by:

    (a) The MASE scorer, applied to the matched-horizon random walk over each
    fold's own training window, returns 1.000 to floating-point tolerance on
    every fold and every horizon. (b) On synthetic data without regime change,
    the random walk's out-of-sample MASE averages 1.000 within a tolerance fixed
    by simulation before any real result. (c) Real-data out-of-sample
    random-walk MASE is reported per fold and not asserted.

    Status is unchanged at [LOCKED]; only the middle cell of the row is
    replaced. (a) and (b) are implemented in Task 6b.1.1's MASE scorer. Until
    that scorer exists, the Task 4.2.3 notebook cell asserts (a) on fold 0 and
    reports the out-of-sample ratio without asserting it.

    Ruled by Heera Mathew on #204.

**No test-period result existed at the time of this amendment, with one disclosed exception:** the decomposition-head comparison of 27 October, which read 2000-2010 and is withdrawn under #198; it bears on none of these items. Item 12's measurements are of the random-walk benchmark on validation folds only, 2000 to 2009, and score no test origin.

**Amendment 4 · 2026-11-22 · decided by Heera Mathew, item 10 by the team (DU-010) · recorded in pull request #218**

Five groups. Items 1 to 7 register the hyperparameter search that DU-007
approves, as PR-3.13 and PR-18.5 require. Items 8 to 10 record the measured fit
rate and the device rule. Item 11 folds in four errata. Item 12 registers the
Granger reference at h = 1. Item 13 registers the forecast-comparison
battery of pull request #225. DU-007, `src/abacus_core/tuning/`,
`src/abacus_core/model/aux_labels.py` and the plan-record digest are cited at
`c5975a1`, the commit that merged #213 to main on 2026-11-14, here and in the
rows this amendment edits. The registry digest is cited at `5d40393`, the commit
that merged #224 to main on 2026-11-22, where the registry's h = 1 reference
constant changed (DU-007, as amended by #224); its candidate tables are
unchanged since `c5975a1`. D-084 and DU-008 are cited at `912797b`, which merged #202 on
2026-11-17. DU-009, first merged in `1101781` with #217 on 2026-11-16, is
cited with its corrections of 2026-11-17 and 2026-11-18, and D-093 and D-094
with it, at `84b4563`, which merged #222 to main on 2026-11-19. DU-010,
DU-012 and DU-013 are recorded in pull request #218, with this amendment.
DU-011 and the 2026-11-21 amendment of DU-003 are cited at `5d40393`. D-094's
correction for the ratio is cited at `ffa0c8e`, which merged #221 on 2026-11-22,
and D-096 to D-100 at `48e8953`, which merged #225 on 2026-11-22.
Four commits of merged pull requests cited below are branch commits and
cannot be reached from main. `a2b47d9` is
on the branch of pull request #213, and the registry file it fixed is
byte-identical on main in #213's squash commit `c5975a1`. `791baa2` is on the
branch of pull request #202, and its effect is on main in #202's squash commit
`912797b`, where none of the four notebooks is tracked. `34d617b` is a head of
pull request #224 that was reviewed before #224 merged in `5d40393`. `e4ca535`
is a head of pull request #225, and `src/abacus_core/inference.py` is
byte-identical at it and in #225's squash commit `48e8953`. Commits of open pull
requests are cited as dated facts, at the head read on the date given.

1. **PR-11.1 and A-10: the tuned settings and the search.** A-10 and PR-11.1
   name λ and hidden width. PR-3.13 has each phase's owner record the
   hyperparameters that phase exposes before its results are seen, and DU-007
   does so for Phase 6a. This item carries the approach in full. Eight settings
   are tuned, each over fixed candidate values: AR-head short-lag count
   {1, 3, 6}; volatility SD window {6, 12} months; learning rate {3e-5, 1e-4,
   3e-4, 1e-3, 3e-3, 1e-2}; hidden width {16, 32}; shared dropout {0, 0.1,
   0.3}; epoch budget {20, 40}; forecast-all loss weight λ {0.1, 0.2, 0.5},
   with CPI-only fixed at λ = 0; minimum Granger residual df {15, 20, 30}.

   The candidates are fixed joint profiles. There are six head profiles, A1 to
   A6 (item 3), and twelve neural profiles, as (learning rate, width, dropout,
   epochs): N1 (3e-5, 16, 0.1, 20); N2 (3e-5, 32, 0.3, 40); N3 (1e-4, 32, 0,
   20); N4 (1e-4, 16, 0.1, 40); N5 (3e-4, 16, 0.3, 20); N6 (3e-4, 32, 0, 40);
   N7 (1e-3, 32, 0.1, 20); N8 (1e-3, 16, 0.3, 40); N9 (3e-3, 16, 0.1, 20); N10
   (3e-3, 32, 0, 40); N11 (1e-2, 32, 0.3, 20); N12 (1e-2, 16, 0, 40). CPI-only
   runs the twelve at λ = 0. Forecast-all runs the twelve at λ = 0.2 and six
   more, F13 to F18, which set λ to 0.1 and 0.5 on N7, N9 and N10: 12 and 18
   initial profiles. The tables are in `src/abacus_core/tuning/registry.py`,
   registry digest
   `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb`; the
   active plan record has digest
   `dcea30990de94725990ede6f53f7158d7190caf77f7548c18ca038f226da6f81`.

   The search runs on Arm 1 at N = 30 in eight cells, the four horizons by
   CPI-only and forecast-all. (a) Head screen. The six head profiles are fitted
   with the decoder identically zero, once per horizon for both supervision
   arms; A4 is kept with the lowest-MSE other profile. (b) Initial profiles.
   The 12 or 18 initial profiles run at head A4 and df floor 30; N9 at the
   arm's baseline λ is kept with the lowest-MSE other profile, including its λ.
   (c) Cross-block. One 2 × 2 × 3 block, the two kept heads by the two kept
   neural profiles by the three df floors, runs once; two of its twelve
   combinations were run in (b) and are reused. (d) Selection. The winner is
   the candidate with the minimum pooled MSE of the 3-seed ensemble-mean CPI
   forecast, the seed predictions averaged before the error is squared, over
   every complete candidate evaluated in the cell, initial profiles included.
   A candidate with a numerical failure or an incomplete seed ensemble is
   ineligible. If the baseline-plus-one retention of (a) or (b) cannot be
   supplied from eligible candidates, the run stops and reports; no
   replacement is invented and no partial seed ensemble is scored. Exact ties
   go to the preassigned candidate ID that sorts first as text. The
   comparison is a string comparison of the IDs, character by character, so
   `I-N10` precedes `I-N2`, every `C-` composite precedes every `I-` initial
   profile, and among the benchmark candidates of item 6 X10 precedes X2
   (`src/abacus_core/tuning/selection.py`). This string order is the
   registered one. There is no one-standard-error
   rule. The search then stops: no further pass, no added candidate value and
   no new setting.

   Arms 2 to 5 inherit the selected settings of their matching Arm 1 cell, and
   the N = 20 and N = 40 sensitivity inherits the Arm 1 h = 6 settings. None is
   retuned and each is fitted anew. PR-11.1's middle cell is replaced, and its
   clause "not a separately named, separately costed, separately laddered
   exercise" goes with it: the search is named in DU-007 and bounded in item 4.
   A-10's sentence "Not a separately named, separately costed pre-registered
   exercise" is withdrawn with it, and so is its "Not bloat" claim to remove
   two pre-registered exercises, as far as the search goes. Both are annotated
   in place: the search is named
   in PR-11.1, costed in PR-18.5 and pre-registered by this amendment
   (accepted by Heera Mathew in his approval of pull request #218,
   2026-11-15).

2. **PR-3.8: the epoch budget.** PR-3.8's three bars stand: no early stopping,
   a fixed epoch budget, no in-fold validation carve-out. The budget becomes a
   tuned setting. Each candidate profile carries a fixed budget of 20 or 40
   epochs and trains to the end of it, and the selected profile's budget is
   frozen for the out-of-sample run. DU-007 supersedes D-066's fixed 20 epochs
   only: the budget becomes the 20 or 40 candidate pair, selected once per
   cell and then frozen. D-066's empirical finding and its rejection of 300
   epochs stand unchanged, and 20 epochs remain the baseline, in N9.

3. **PR-10.3 and A-4: six head profiles.** DU-005 made the AR head's short-lag
   count and volatility window tunable within declared bounds. The search
   adopts six joint profiles, as (short lags, SD window in months): A1 (1, 6);
   A2 (1, 12); A3 (3, 6); A4 (3, 12); A5 (6, 6); A6 (6, 12). A4 is A-4's head
   and the baseline. The cumulative terms and Fourier-2 stay as A-4 fixes them
   at every horizon.

4. **PR-15.6, A-14 and PR-18.5: seeds and the validation matrix.** The
   out-of-sample run keeps five seeds, 0 to 4. Validation-period tuning uses
   three, 0 to 2, and runs on Arm 1 at N = 30 only. Both are the reduction
   PR-18.5 requires to be recorded, chosen on compute grounds. The selector is
   the ensemble mean A-14 defines, over three seeds. The active plan record
   allows 200 configurations, 22 in each CPI-only cell and 28 in each
   forecast-all cell, on 40 validation folds at 3 seeds: a budget of at most
   24,000 validation fits, from `Round(folds=40, seeds=(0, 1, 2), configs=200)`
   and `total += configs * len(round_.seeds) * round_.folds`
   (`src/abacus_core/tuning/protocol.py`, lines 359 and 497). A fit is run on
   each of the 40 folds. PR-3.14's trim leaves 39 / 39 / 38 / 36 folds with a
   scored origin at h = 1 / 3 / 6 / 12, so at most 22,800 of those fits
   contribute a scored forecast: 50 configurations per horizon by 3 seeds by
   152 folds. `protocol.py` names that figure once, at lines 11 to 12: "No
   module may hardcode 24,000, 22,800, 40, 3, 22, 28 or 200 as a control
   value."

   Two de-escalation scenarios are pre-specified in the plan records and are
   inactive per DU-007; activating either needs an explicit owner gate and its
   own record before any comparative outcome is seen. "No contingency ladder"
   in PR-18.3, B.1 and A-10 is annotated to point here.

5. **PR-11.3: minimum Granger residual df.** D-025 leaves a pair with fewer than 30 residual df untested and
   registers that floor as tunable. It is tuned over 15, 20 and 30 in the
   cross-block of item 1, with 30 the baseline. The row is new and follows
   PR-11.2, which is unchanged: p = 6 and Fourier-2 stay frozen, as does BH
   q = 0.05 (PR-7.5). The empty-graph fallback's own 30-observation minimum is
   separate and fixed. One caveat is carried. The floor decides which pairs
   enter each BH family and is selected by forecast loss, so q = 0.05 does not
   by itself guarantee nominal FDR for the selected graphs. A-10's rationale
   line, "The line is drawn at whether the parameter touches a p-value", is
   annotated to point at this caveat.

6. **PR-14.3 and A-13: benchmark tuning.** The bridge regression, SARIMA and
   XGBoost are tuned per horizon on validation folds only, from candidates in
   the registry of item 1 under the same digest. The selection rule, the
   period split and the SARIMA fitting ladder follow the candidate lists.
   Bridge, six profiles as (CPI AR lag set, market lags):
   B1 ({0}, 1); B2 ({0}, 3); B3 ({0, 1, 2}, 1); B4
   ({0, 1, 2}, 3); B5 ({0, 1, 2, 3, 4, 5}, 1); B6 ({0, 1, 2, 3, 4, 5}, 3).
   SARIMA, four order rules: S1 (0,1,1)(0,1,1)[12]; S2 (1,1,1)(0,1,1)[12], the
   existing default; S3 (2,1,0)(0,1,1)[12]; S4, chosen per fold by AICc on that
   fold's training data alone, over the 72 orders p, q in {0, 1, 2}, P, Q in
   {0, 1}, d = 1, D in {0, 1} at seasonal period 12. XGBoost, 13 profiles as
   (learning rate, trees, depth, minimum child weight, lags per node): X1
   (0.03, 100, 2, 5, 3); X2 (0.03, 300, 2, 1, 6); X3 (0.03, 1000, 2, 5, 6); X4
   (0.03, 100, 4, 1, 6); X5 (0.03, 300, 4, 5, 3); X6 (0.03, 1000, 4, 1, 3); X7
   (0.1, 100, 2, 1, 6); X8 (0.1, 300, 2, 5, 3); X9 (0.1, 1000, 2, 1, 3); X10
   (0.1, 100, 4, 5, 3); X11 (0.1, 300, 4, 1, 6); X12 (0.1, 1000, 4, 5, 6); X13
   (0.3, 500, 6, 1, 6), the source default kept for comparison.

   Selection and the split are as Heera Mathew set them out in his review of
   pull request #217 on 2026-11-11, and DU-009 records them as implemented.
   The notebook runs them through `abacus_core.benchmarks.tuning`, whose
   candidate tables are built from `src/abacus_core/tuning/registry.py` (B1 to
   B6, X1 to X13) and `src/abacus_core/tuning/benchmarks.py` (S1 to S4).
   Selection: "folds 0–39 with the PR-3.14 trim, per benchmark per horizon,
   minimum pooled MSE on the common scored-origin mask, deterministic ties,
   incomplete candidates ineligible, full trace. Twelve selections (3 × 4)."
   The mask is one fixed set of scored origins per horizon, shared by every
   model, and a candidate is eligible only if it scores every origin in it.
   An exact tie goes to the candidate ID that sorts first as text
   (`select_candidate`). The comparison is a string comparison of the IDs,
   so X10 precedes X2, as `I-N10` precedes `I-N2` in item 1, and this string
   order is the registered one. For XGBoost that order is X1, X10, X11, X12, X13, X2,
   X3, X4, X5, X6, X7, X8, X9; for B1 to B6 and S1 to S4 it is the numeric
   order. Freeze: "one
   config per benchmark per horizon, with a digest and a guard that rejects
   deviation." Out of sample: "the frozen configs refit on folds 40–103."
   Only the frozen winners are refitted out of sample, one configuration per
   benchmark per horizon (confirmed by Heera Mathew on Slack, 2026-11-14).
   The validation tuning runs before the
   benchmark out-of-sample pass, and no tuning path may read a fold id of 40
   or above: "'Identical folds' in A-13 fixes geometry, not period. The split
   must be explicit and asserted." Validation and test metrics are reported
   in two tables and "Never pooled."

   The record. When the run's output root is set, the run writes to disk: the
   frozen configurations, in `benchmarks/freeze.json`; the validation and
   test benchmark panels, `panels/benchmarks-validation` and
   `panels/benchmarks-test`, the test panel naming the freeze by its SHA-256;
   under `benchmarks/`, for validation and test each, the adjusted A-14 table
   (`a14-validation.csv`, `a14-test.csv`), the per-model table
   (`a14-headline-*`), the coverage table (`a14-coverage-*`) and the
   paired-loss panel (`paired-loss-*`); every SARIMA fallback by period,
   horizon, candidate and fold, in `benchmarks/sarima-fallbacks.csv`; and the
   selection trace,
   `benchmarks/selection-trace.csv`, one row per family, horizon and
   candidate with the columns `family`, `h`, `candidate_id`, `eligible`,
   `reason`, `n_required`, `n_scored`, `n_fallback`, `fallback_folds`,
   `pooled_mse` and `selected`. The per-fold SARIMA attempt log is not
   written. The writers of the freeze and the panels are in
   `src/abacus_core/model/artefacts.py`, which is Task 6a.2.5's (DU-009;
   ruled by Heera Mathew on the team call of 2026-11-17), and are called from
   the three benchmark cells and the Task 6a.2.4 persist cell.

   SARIMA fitting. One numerical policy applies on validation and test folds
   alike (DU-009, final call of 2026-11-18). Every requested order is fitted
   by one fixed ladder, L-BFGS, then Nelder-Mead, then Powell. S2 or S3 whose
   ladder fails on a fold, or an S4 search that leaves no admissible order,
   falls back to S1, (0,1,1)(0,1,1)[12], fitted on that fold by the same
   ladder, and the substitution is labelled. S1 is the fallback in every
   case; if S1 fails, the fit is a failure and nothing replaces it. A rule
   scored through the fallback stays eligible, and the fallback count is
   reported per horizon. S4 has one implementation for both periods:
   "`benchmarks/sarima_baseline.select_order_by_aicc` searches the grid,
   counts `k` the way `model.aicc` does, and returns one record per order"
   (D-093). It takes the lowest AICc over the 72 orders on the fold's
   training data alone, exact ties to the lowest order tuple
   (p, d, q, P, D, Q, s). Out of sample no selection is made: the frozen rule
   is refitted on each test fold under the same policy.

   Missing forecasts. No fold is dropped for any model. A fold where a model
   has no forecast is recorded and reported for that model. Metrics are
   reported as computed, each model on the origins it scored, and beside them
   the adjusted metric for like-for-like comparison. D-094, as corrected on
   2026-11-19, makes the adjusted comparison pairwise: a comparison between
   two models, PR-1.5's gate included, uses the adjusted metric on the origins
   both models reached. The rule is the same for the six benchmarks and the
   ST-GNN.

      SARIMA's information set. SARIMA estimates on as-of CPI levels, as the
   bridge and XGBoost do, which PR-14.5's identical information set requires
   (DU-011).

   SARIMA's fitting sample. SARIMA's fitting sample ends h months before the
   last month in the other models' training labels. This is intended: "A
   supervised h-step benchmark consumes the label h months beyond the
   univariate SARIMA fit's last level. Same train_positions, different
   target. purge_months = h puts that label at test_start − 1." (Heera
   Mathew, pull request #222, 2026-11-18).

      As dated facts, on 2026-11-19. The selection rule, the text-order tie, the
   freeze, the panel writers, the SARIMA policy on both periods, the single S4
   implementation, the per-model, coverage and adjusted tables and the saved
   selection trace and fallbacks are on main at `84b4563`. On main the
   adjusted table is computed on the origins all six benchmarks reached, and
   SARIMA still reads first-release CPI levels. On 2026-11-22 the pairwise
   ratio reached main in `ffa0c8e` (#221), the per-pair MASE and gate in
   `48e8953` (#225), and SARIMA's as-of input in `5d40393` (#224; L15, DU-011).

   PR-14.3's "one configuration" meant one feature pool, set against the
   dropped information-matched configuration. That stands: every XGBoost
   profile uses lags of all 30 candidate nodes, and lags per node is the only
   feature variation. Lags are counted from the origin month, and lag 0 is
   unavailable under the publication lag, so the 3-lag profiles (X1, X5, X6,
   X8, X9, X10) have at most lags 1 and 2 and the 6-lag profiles at most lags
   1 to 5. The registry is unchanged. As a dated measurement, on 2026-11-17
   over the validation origins 2000-01 to 2009-12, 47 of 90 lag columns were
   usable at 3 lags per node and 137 of 180 at 6. The row is reworded to "one
   feature pool" and states the lag count.

7. **PR-12.6: the auxiliary target.** D-063 left the forecast-all label undefined. DU-007 resolves it
   "as the horizon-average level-representation change, `(rep[t+h] − rep[t])/h`
   per auxiliary node, with endpoint, node-presence, publication and DU-001
   proxy masks applied; CPI components are not auxiliary targets".
   `src/abacus_core/model/aux_labels.py` implements it, quoted here from the
   file at `c5975a1`: for a non-CPI auxiliary node j
   "the target is the horizon-average change in"
   the adopted level representation (lines 5 and 6),
   `y^(h)_(j,t) = (r^j_(t+h) - r^j_t) / h`, where r is log for
   the log-class series, raw for the rate and index classes, and the registered
   arcsinh rule where it applies. It is never the stationary or FFD value at
   t + h. CPI keeps its frozen target (A-1). A label enters the loss only when
   the node is present at the origin and each endpoint is admitted on its own
   terms, in the file's lines 51 and 52, with its alignment spaces kept,
   `origin_ok   = origin published by the cutoff   | origin is a verified proxy`
   and
   `endpoint_ok = endpoint published by the cutoff | endpoint is a verified proxy`,
   the proxy being DU-001's. The divisor in PR-12.2 is
   n_aux = K − 1, K being the number of targets, and stays fixed when a node is
   masked. PR-12.3's standardisation is unchanged. The row is new, closes §12,
   and cites DU-007 as the decision that resolves D-063.

8. **PR-18.3: the fit was timed.** PR-18.3 said no timing pilot would run and
   called per-fit time an unmeasured placeholder. The matrix has since been
   timed to size compute: on CPU in D-079, and on GPU in D-084. D-079 reads PR-18.3 as a limitation set at the start of the
   project, which leaves measuring open. The timing runs fitted test folds; the
   attestation states what they wrote.

9. **PR-18.2 and Amendment 3 item 6: the measured rate.** Amendment 3 item 6
   said "No fit has yet been timed on GPU; the four rates remain assumptions".
   That is restated. D-084 measured the Arm 1
   model trained on CPI alone, on one GPU shared by 4 workers, as seconds per
   fit per worker and then wall seconds per fit: 0.76 and 0.196 at 20 epochs
   and width 16 on one box, 1.00 and 0.265 on a second; on that second box,
   1.95 and 0.504 at 40 epochs and width 16, and 2.08 and 0.536 at 40 epochs
   and width 32. PR-18.2's four rates stay as the planning ledger and the
   measurement is recorded beside them. It was taken on 8 and 9 November 2026
   and is not asserted. Forecast-all with its auxiliary targets, Arms 2 to 4,
   N = 20 and 40 and the validation fits are not yet timed.

10. **PR-19.6: determinism is read per device class.** DU-008 sets the rule
    and leaves it "To be confirmed by the team at the next meeting"; DU-010
    records that confirmation, given on 2026-11-17. The same seed and
    configuration produce identical numbers on a fresh machine of the same
    device class: the same GPU model, driver, torch and CUDA version. The
    registered run fits on CUDA only, in validation tuning and out of sample
    alike (confirmed by Heera Mathew on Slack, 2026-11-14). CPU and CUDA
    forecasts are neither
    equated nor held to a tolerance, because the two draw dropout from
    different random streams and sum floats in a different order. The CPU path
    stays for CI and local tests. DU-008 records a tolerance that was set
    before the first GPU run and dropped after that run missed it; no bound is
    fitted to the result.

11. **A-9, A-6, the stretch table and V-5: four errata.** Found by the
    Amendment 3 documentation sweep (`docs/sweeps/amendment3-doc-sweep.md`,
    section 11a) and ruled by Heera Mathew on pull request #201, 2026-11-05:
    none is load-bearing and all four fold into this amendment. (a) A-9, "Not
    bloat": the frozen list carries 5 construction-overlap pairs, where the
    text says about 15. A-9's table is the rule applied to the original
    candidate list and flags 16 pairs; the 5 with both series in the frozen
    30-node set are the ones in force (`construction_overlap_pairs` in
    `config/frozen_series_config_v1.json`; D-026: "870 ordered pairs, minus 10
    for the 5 overlap pairs"). The table stays and is annotated. (b) A-6 likens the stationarity freeze to the isolation
    of hyperparameter tuning under Task 6a.1.1. Tuning now sits in 2000 to
    2009, so the analogy no longer holds; the isolation argument stands on its
    own. (c) Stretch-table rows 43 and 44, `SPGSCI` and `GOLDAMGBD228NLBM`:
    both return HTTP 400 and are dropped under A-8. (d) V-5's
    `GOLDAMGBD228NLBM` availability check is discharged by (c).

12. **PR-7.3, A-6.1 and DU-003: the Granger reference at h = 1.** DU-003
    took the h = 1 p-value from the plain OLS F test, because at h = 1 the
    dependent windows do not overlap and there is no overlap-driven serial
    correlation to correct. OLS F does not allow for heteroskedasticity: a
    diagnostic reported in pull request #224 on 2026-11-18 found it rejecting
    a shared-volatility null 37% of the time against a nominal 5%, which
    admits spurious edges. The edge test at h = 1 now uses a restricted wild
    bootstrap of the HC3 Wald statistic: Rademacher weights on the restricted
    residuals, 1,999 draws extended to 19,999 on the same stream when
    p < 0.05, and a seed hashed from (fold, h, cause, effect) (DU-003 as
    amended on 2026-11-21 in #224). Its smallest p-value is 1/20,000. With
    m = 860 tests at h = 1, BY rejects nothing unless at least seven pairs
    reach that floor, so the h = 1 BY count is floor-limited and is reported
    as such (`t313_by_floor_limited`); BH's first step, 0.05/860, is above the
    floor. At h = 3, 6 and 12 the test keeps D-024's fixed-b (HAC-robust)
    reference, and fixed-b's rejection rates under a shared-volatility null
    are disclosed in D-034 (DU-012, ruled by Heera Mathew on pull request
    #224, 2026-11-22). PR-7.3 and the A-6.1 test statistic are amended at
    h = 1 only. The rows, the BH family at
    q = 0.05 and DU-002's sensitivity analysis are unchanged. No gate limit
    was changed.

    The order of events, as dated facts. On 2026-11-19 Heera Mathew ruled
    fixed-b at h = 1, as at every other horizon. On 2026-11-21 Jamal O'Garro
    posted on pull request #224 the wild bootstrap of the HC3 Wald through
    D-035's gates and Invariant 5 at h = 1, on seeds 0 to 999, with
    B = 1,999 extended to 19,999 when p < 0.05:

    | Gate at h = 1 | Wild bootstrap HC3 | Fixed-b (DU-003, seeds 0 to 199) | Limit |
    |---|---|---|---|
    | Mean false-discovery proportion | 0.053 (se 0.005) | 0.159 | 0.10 |
    | Global-null rejection rate | 0.072 (se 0.008) | 0.225 | 0.075 |
    | Invariant 5 | pass | not rerun | must pass |

    The same day Heera Mathew asked for a dependent wild bootstrap of the
    Bartlett HAC Wald (Shao, 2010) as the primary at h > 1 as well, subject to
    D-035 at h = 6 and the D-029 synthetic tests. On 2026-11-22 Jamal O'Garro
    posted those runs: "The wild bootstrap at h = 1 passes D-029 as well as
    D-035, so it's ready to go into the notebook. The dependent wild
    bootstrap at h > 1 does worse than fixed-b on both harnesses, and it
    fails one D-029 gate". The fixed-b column of the first table is the
    nightly run of 18 November, and of the second the staging figure recorded
    in D-029:

    | D-035 at h = 6 | Dependent wild bootstrap | Fixed-b | Limit |
    |---|---|---|---|
    | Mean false-discovery proportion (gated) | 0.088 (se 0.006) | 0.053 | 0.10 |
    | Global-null rejection rate (reported) | 0.114 (se 0.010) | 0.076 | 0.075 |

    | D-029 | Wild bootstrap (h = 1) / dependent wild bootstrap (h > 1) | Fixed-b | Gate | Result |
    |---|---|---|---|---|
    | (a) direction, h = 1, x → y / y → x | 1.00 / 0.07 | (OLS F) 1.00 / 0.07 | ≥ 0.95 / ≤ 0.15 | pass |
    | (a) direction, h = 6, x → y / y → x | 0.83 / 0.08 | 0.74 / 0.05 | ≥ 0.50 / ≤ 0.15 | pass |
    | (b) size, h = 1 | 0.056 (HAC F 0.189) | (OLS F) 0.059 | ≤ 0.10 | pass |
    | (b) size, h = 3 | 0.074 (HAC F 0.152) | 0.0725 | ≤ 0.10 | pass |
    | (b) size, h = 6 | 0.063 (HAC F 0.124) | 0.054 | ≤ 0.10 | pass |
    | (b) size, h = 12 | 0.0525 (HAC F 0.156) | 0.035 | ≤ 0.05 | fail |
    | (d) Invariant 5 economy, h = 1 | 0.97 | (OLS F) 0.96 | ≥ 0.90 | pass |

    Heera Mathew ruled on pull request #224 at 00:57 UTC on 2026-11-22: "wild
    bootstrap at h=1 only. Keep fixed-b at h>1. Disclose the shared-vol
    tail." The D-029 failure at h = 12 does not apply, because fixed-b stays
    the primary there.

    As dated facts, on 2026-11-22. Pull request #224, merged to main in
    `5d40393`, carries the change: `abacus_core.model.wild_bootstrap`
    implements the test, and
    `PRIMARY_REFERENCE_SHORT_HORIZON` in `tuning/registry.py` is
    `wild_bootstrap_hc3`, which moves the registry digest to
    `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb`
    (DU-007). The h = 1 edges change, and D-031 records `EDGES_DIGEST`
    `ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353`,
    which Heera Mathew approved on #224 on 2026-11-22, with the heavy run after
    the merges to confirm it. A review of #224 at `34d617b` found on real-data
    edge counts that BY is zero at h = 1 in folds 90 to 103, where fewer than
    seven pairs reach the floor, and that resolving BY's first step
    (7.93e-6 at m = 860) would need about 126,156 draws. The draw count was
    kept at 1,999 and 19,999 after that was seen (`5d40393`), because the
    larger count "would cost more than the rest of this change saves" (Jamal
    O'Garro).

13. **A-15, PR-1.5, PR-15.5 and PR-16: the forecast-comparison battery.**
    A-15 names the tests and leaves their construction open. Pull request
    #225 (Task 6b.2.1) builds them in `src/abacus_core/inference.py` and
    records the choices in D-096, D-098 and D-099, cited as merged to main
    in `48e8953` on 2026-11-22. Heera Mathew asked that
    they be registered in this amendment (DU-013). In #225's words:

    (a) Scope and loss. "GW is the primary test against every benchmark
    comparison, CW is supplementary and registered for the AR/SARIMA
    comparison only" (D-096). "Squared error is retained for all three tests
    as a pre-result choice" (D-096 (4)), at alpha 0.10.

    (b) Giacomini-White. "The loss differential is regressed on a constant
    and the constant-instrument Wald statistic is reported as its signed
    square root z" (D-096 (1)). D-098 replaced the two-sided normal reference
    D-096 first recorded: "`z` is still `mean(d)/sqrt(Ω/T)`; p is the Monte
    Carlo tail of the scalar Bartlett Wald `z²` under Gaussian white noise,
    `(#{W* ≥ z²} + 1)/(N+1)`, with `N = 200_000`", and "GW's fixed-b Monte
    Carlo uses the same weights as Ω" (D-099). "DM+HLN stays HLN×t and CW
    stays upper-tail normal" (D-099).

    (c) Long-run variance. "L = max(h−1, floor(4(T/100)^(2/9))), fixed in
    advance; a lag of j means j calendar months, not j surviving rows; every
    autocovariance keeps the 1/T denominator over the observed count; gaps
    remove pairs rather than shifting them together" (D-096 (3)). "Production
    HAC (shared by GW, CW and DM+HLN) now puts weight 1 on lags `1 .. h−1`
    and Bartlett only beyond that", and a non-positive Ω "is refused as
    `nonpositive_long_run_variance`, never floored" (D-099). Those refusals
    "are allowed, named and bounded: the heavy suite admits only that reason,
    and still reports size over all R so a mass-refusal cannot hide as a zero
    rate" (D-099, corrected 2026-11-21). The heavy suite caps them at 20 of
    2,000 replications in every cell except Clark-West at h = 12, which is
    descriptive and capped at 47 of 2,000, the observed maximum (D-099,
    corrected 2026-11-22).
    PR-16.4's L ≥ h−1 holds.

    (d) Direction. "GW and DM+HLN are two-sided and their sign carries
    direction, so a rejection with negative z is a win and positive z a loss;
    CW is upper-tail only and a rejection is evidence for the adjusted
    alternative, while the lower tail is never turned into a manufactured
    loss" (D-096 (2)). This is how PR-16.5's direction guard is applied.

    (e) Pairs and the gate. "Each pair uses its own intersection of
    model-scoreable, benchmark-scoreable and required origins (PR-14.3/D-094),
    never a panel-wide intersection"; PR-1.5's gate "is the conjunction of a
    strict median-of-folds MASE improvement and a directionally favourable GW
    rejection at alpha 0.10 against all six mandatory benchmarks at h=6, a tie
    is not a beat, `fail` precedes `not_established`, and a missing mandatory
    member is malformed rather than a vacuous pass" (D-096 (6)). Each pair's
    gate reason carries its paired-observation and required-origin counts
    (`paired_observations`, `required_origins`). No coverage floor is
    registered.

    (f) Estimability and reporting. A pair that cannot be estimated "yields a
    typed `not_estimable` record with a named reason and no numeric claim,
    never a made-up p-value; h=1 and h=3 are inferential but never gate and
    h=12 is descriptive with `significant=None`; `n_eff = T_oos/h` is reported
    and never used as T in the standard error; p-values are unadjusted for
    multiplicity (Holm and the model confidence set are V5)" (D-096 (7)), as
    PR-15.5 and PR-16.7 require.

    (g) MASE reference. The freeze records "PR-15.1's matched-horizon
    random-walk mean absolute error on each fold's training window plus the
    operator's hash of the scale table" (D-100, corrected 2026-11-21).
    PR-15.1 is unchanged.

    PR-16.3 stands as written; D-096's dispatch table, which limits DM+HLN to
    the XGBoost and UC-SV comparisons, is not registered here. No registered
    quantity, test, threshold or family changes. D-098 and D-099 followed a
    pre-result calibration alarm, Giacomini-White null rejection at h = 6
    above 0.1201246 over 2,000 repetitions, which fired on all three null
    designs under the first kernel (0.1505 to 0.1855). As dated facts, on
    2026-11-22: a reviewer's run of the calibration file at `e4ca535` on the
    repaired kernel passed the h = 6 alarm on all three nulls. Outside the
    alarm's scope, and reported rather than gated, the same run gave DM+HLN
    rejection rates of 0.1260 at h = 6 and 0.1380 at h = 12 on N1 and 0.1420
    at h = 1 on N2, and GW 0.1335 at h = 1 on N2.

**No ST-GNN test-period forecast error existed at the time of this amendment; benchmark test-period error did, and is disclosed.** As dated facts. The candidate registry was fixed on the #213 branch on 2026-11-06 (`a2b47d9`) and reached main byte-identical in `c5975a1` on 2026-11-14. The registry's candidate tables are unchanged since `c5975a1`; in #224, merged in `5d40393`, its h = 1 reference constant changed, first to `fixed_b_hac` and then to `wild_bootstrap_hc3` (DU-007). No ST-GNN forecast error on a test origin has been computed: none is held in any file on main at `48e8953`, which carries #221, #224 and #225, or on the branch of pull request #223 at `9f07952`, as read on 2026-11-22. Timing runs fitted the test folds, D-079 on CPU and four GPU runs on 8 and 9 November 2026 (D-084), and wrote forecasts with no labels attached. For the benchmarks, the SARIMA and XGBoost pooled-error code has been on main since 2026-11-02 and D-070's count dates from 2026-11-01, both before the search proposal, recorded in DU-007 as approved 2026-11-04, and four executed notebooks carrying pooled benchmark MAE were tracked on the #215 branch from 2026-11-09 until 2026-11-15, when `791baa2` untracked them on the #202 branch, before #202 merged; none is tracked on main at `912797b` or at `84b4563`. A repo-wide review on 17 and 18 November 2026 fitted the benchmarks on test folds 40 to 103 to count convergence and scored keys. It fitted S1, S2 and S3 on every test fold at every horizon by the single direct fit and by the ladder: the direct fit failed on 18 to 32 of the 64 folds per rule and horizon, and the ladder on none. It also ran the notebook's benchmark cells with capped SARIMA and XGBoost candidate sets; test-fold forecasts and targets were held in memory, and only keys and scored flags were saved. No test-period forecast error was computed, printed or saved, with one qualification: a notebook run executed the Atkeson-Ohanian, seasonal naive, bridge and matched random walk cells over every fold, and its output file was deleted with only graph timing lines and a four-line tail read. A keyword scan of those four cells found no line that prints an error metric; the scan is not exhaustive. The same review ran that capped benchmark validation on folds 0 to 39, and saw its winners and validation errors, before this amendment. The rule that the ladder applies on test folds was adopted on 2026-11-18, after those test-fold convergence counts were seen. Earlier full notebook runs fitted the decomposition heads on every fold, folds 40 to 103 included, with nothing scored; on main at `84b4563` that fit is restricted to folds 0 to 39. These are disclosed as limitations of the benchmark tuning in item 6. D-069's withdrawn run stands as Amendment 3 disclosed it.
