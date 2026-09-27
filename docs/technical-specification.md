# Abacus — technical specification

Status: draft, tracking the repository as of the pre-registration v1.1 freeze
(2026-09-24T04:10:27Z). This document specifies what the Abacus team is
building. It does not authorize anything by itself — `config/feature_policy.json` and
`config/macro_data_contract.json` remain the load-bearing gates
(`training_approved: false`, `inference_approved: false`,
`wrds_enabled: false`), and nothing here changes those flags.

Every substantive claim below cites the document or file it comes from. Where
the frozen pre-registration (`docs/preregistration.md`, ledgered in
`docs/preregistration.FROZEN.md`) conflicts with an earlier document — the
proposal, the literature review, or the architecture register — the
pre-registration wins for anything inside its scope, and the conflict is
recorded rather than silently resolved. The pre-registration's own scope
boundary matters here: it governs the macroeconomic CPI-forecasting wave only.
It does not mention corporate revenue, WRDS, or SEC EDGAR anywhere in its 1,288
lines, so for the corporate-forecasting half of the project the proposal and
Chapter 2 literature review remain the only written specification, and several
of its details are already superseded by decisions made for the CPI wave (see
§8).

## 1. Purpose and scope

Project Abacus is a Harvard Extension School capstone (team: Nirali Dayal,
Heera Mathew, Bonnie Ng, Jamal O'Garro, Wayne Tao) that tests whether a
spatio-temporal graph neural network (ST-GNN) — a causal temporal convolutional
network (TCN) feeding a relational graph attention network (R-GAT) feeding a
residual-anchor forecast head, trained as a 5-seed ensemble — produces more
accurate out-of-sample forecasts than a broad benchmark panel, for two
targets: monthly U.S. headline CPI (macro) and quarterly retailer revenue
(corporate). The statement of the problem, as proposed: *"Can a spatio-temporal
graph neural network that explicitly models the relational structure linking
macroeconomic indicators and corporate fundamentals produce more accurate
forecasts of monthly headline CPI and quarterly corporate revenue than strong
univariate and machine-learning baselines?"* (`abacus_proposal_final.md`,
Problem and Setting).

This specification governs two things at once, and keeps them visibly
separate throughout:

- **The CPI-forecasting wave**, which has a frozen, hashed pre-registration
  (`docs/preregistration.md`, v1.1 — the freeze ledger describes it as
  "Blueprint v5 Part F.2 verbatim", though the committed file is the whole of
  Blueprint v5, Parts A through F, with the `PR-x.y` register at Part F.2)
  governing every
  design choice from the target transformation through the significance
  tests. Where this document restates something from that pre-registration,
  it cites the section (`A-n`, `PR-x.y`) rather than re-deriving it, because
  the pre-registration is the authority and this document is not permitted to
  drift from it.
- **The corporate-revenue wave**, which has no equivalent freeze. Its last
  written specification is the locked proposal and the Chapter 2 literature
  review. Its data path is not yet authorized: `config/macro_data_contract.json`
  declares `"wrds_enabled": false`, `"revenue_source": "none"`, and
  `"corporate_targets": []`, and `config/edgar_sources.json` marks its
  candidate CIK set `"pending_team_approval"`.

## 2. Goals and non-goals

**Goals**, from the proposal's hypotheses and subproblems:

- Forecast monthly headline CPI and quarterly retailer revenue more accurately
  than a benchmark panel that includes at least one strong nonlinear
  machine-learning baseline (XGBoost), not only a classical econometric one
  (`abacus_proposal_final.md`, H1–H2; superseded in scope and detail for the
  CPI wave by pre-registration §14, PR-14.1–PR-14.5).
- Derive the graph structure the network reasons over from data — Granger
  causality among macro indicators, and (in the corporate design the
  pre-registration does not reach) an out-of-sample-validated Granger split
  for macro→corporate edges and rolling Spearman correlation for
  corporate↔corporate edges — rather than assuming it a priori. The
  data-derived principle and the corporate↔corporate correlation edges are
  the proposal's (`abacus_proposal_final.md`, Subproblems); the
  macro→corporate Granger split is not, and comes from
  `chapter2_literature_review.md` §2.4 and `ARCHITECTURE_IMPROVEMENTS.md` §3,
  which replaced the XGBoost-SHAP attribution edges the proposal's
  Subproblems still specify for that edge type.
- Show that the estimated graph carries information beyond each node's own
  lagged history, evaluated by ablation against a no-graph and a randomized-
  graph control (`abacus_proposal_final.md`, H3; pre-registration §8,
  PR-8.1–PR-8.3, extends this to five arms and three controls for the CPI
  wave).
- Maintain leakage-free, point-in-time data discipline throughout: real-time
  ALFRED vintages for macro series, filing-date alignment for corporate
  fundamentals, and (for the CPI wave) a fully specified vintage-masking rule
  (pre-registration A-5, PR-4.1–PR-4.5).
- Produce an open-source, reusable pipeline whose contribution is
  methodological — the leakage-controlled, mixed-frequency forecasting
  pipeline itself — not a claim of state-of-the-art accuracy
  (`abacus_proposal_final.md`, Importance of the Study).

**Non-goals**. The first four are the proposal's own delimitations, preserved
by every later document; the last three are exclusions the later documents
added:

- Forecasting stock prices or equity returns. The targets are fundamentals
  (CPI, revenue), not valuations (`abacus_proposal_final.md`, Delimitations).
- A dynamically evolving graph; the graph is estimated per fold from that
  fold's training window and held fixed within the fold
  (`abacus_proposal_final.md`, Delimitations; pre-registration PR-7.10).
- Double/debiased machine learning and synthetic-data generation — explicitly
  out of scope (`abacus_proposal_final.md`, Delimitations).
- Sectors outside U.S. retail for the corporate side, and countries outside
  the U.S. for the macro side (`abacus_proposal_final.md`, Delimitations).
- For the CPI wave specifically: a pipeline-prior (hand-specified) edge graph,
  which the pre-registration withdraws permanently on no-priors grounds
  (A-7, PR-7.9); and Toda–Yamamoto, ruled structurally incompatible with the
  horizon-matched transformed target (A-6.4, PR-5.6).
- For the corporate wave: TreeSHAP-attribution edges, evaluated and rejected
  on circularity grounds and documented as such
  (`chapter2_literature_review.md` §2.4, "Feature Attribution via SHAP: A
  Considered and Rejected Alternative"). Those edges were always
  macro→corporate, so the rejection bears on the corporate wave, not the CPI
  wave, which has no corporate nodes.
- Training or inference on the currently published data. The active
  publication is explicitly a source preview
  (`config/feature_policy.json`: `"training_approved": false`,
  `"inference_approved": false`).

## 3. System context and current state

What exists in the repository today, with evidence:

- **A point-in-time data-acquisition pipeline** for ALFRED macro series,
  described in `docs/data-pipeline.md`: `AlfredClient` pulls full real-time
  bounds, `validate_events` rejects malformed or conflicting events,
  `SnapshotWriter` publishes atomically and immutably, and `events_asof`
  reconstructs what was knowable at a given forecast origin. Three separate
  content hashes (economic content, acquisition artifact, run identity)
  distinguish "the data changed" from "we re-fetched it" from "the pipeline
  changed" (`docs/data-pipeline.md`, "The three identities").
- **One published artifact**: the `source-preview-v5-monthly-native-level-v1`
  policy, publishing 33 native-level source channels (29 retained Part C
  predictors, the `CPIAUCNS` target, and the three Route A decomposition
  inputs `CPILFENS`/`CPIUFDNS`/`CPIENGNS`) on a 432-origin monthly grid from
  1990-01-31 through 2025-12-31, at `data/derived-v5/` (`README.md`,
  `config/feature_policy.json`, `data/README.md`). `TCU` and `PI` are
  mechanically excluded under the project's NSA rule
  (`config/macro_data_contract.json`, exclusions list). This publication is
  explicitly a preview: no target transformation, training, or inference is
  activated, and source qualification is pending
  (`docs/data-pipeline.md`, "Coverage and qualification").
- **A shared typed package** (`src/abacus_core`; `README.md`, "Layout", with
  its components named throughout
  `docs/data-pipeline.md`) implementing the acquisition, validation,
  snapshot-storage, and vintage-selection machinery, with its own test suite
  (`tests/`) and an offline CSV quality gate (`ci/`).
- **A read-only notebook**, `notebook/Abacus_Unified_STGNN_FINAL.ipynb`, which
  currently only loads and previews the feature CSV
  — it does not train, forecast, or validate provenance (`README.md`,
  "Running the project"). In this repository the notebook owns its cells and
  is edited directly (`README.md`, "Editing the notebook"); there is no
  `notebook/_build_final.py` generator here, so the
  "all code edits go in `notebook/_build_final.py`" convention recorded in
  `ARCHITECTURE_IMPROVEMENTS.md` §9 describes the pre-capstone working
  project, not this checkout. The notebook directory also contains fold/timing/
  transformation/baseline modules (`abacus_alignment.py`,
  `abacus_baselines.py`, `abacus_temporal.py`, `abacus_transformations.py`,
  `abacus_timing.py`, `abacus_scaling.py`, `abacus_diagnostics.py`,
  `abacus_provenance.py`) that implement pieces of the target architecture
  ahead of full activation; this specification does not attempt to certify
  their completeness against Part F.2, since that certification is exactly
  what the outstanding `V-2`–`V-8` verification gates (§8) exist to do.
- **A frozen pre-registration** for the CPI wave, `docs/preregistration.md`,
  hash-ledgered in `docs/preregistration.FROZEN.md` at v1.1
  (SHA-256 `afd42140da3405b0a99a34cc25b3a2dd7ef6ef766edb6e20806d879ff9e44d32`,
  frozen 2026-09-24T04:10:27Z, amending v1.0).
- **One executed verification gate**, `V-1` (the ALFRED first-vintage
  coverage sweep), committed at `verification/v1-alfred-vintages/` (PR #13,
  2026-09-23). Its result materially complicates the pre-registration's own
  "why 1990" argument; see §8.1 — this is the most consequential open item in
  the repository right now, more so than either of the two `§20` decisions the
  team-lead's brief for this document flagged as open, both of which are in
  fact already resolved (§8.2).
- **No corporate-data activation.** `config/edgar_sources.json` declares a
  candidate five-retailer CIK set (Walmart, Target, Costco, Home Depot and
  Lowe's) with `"qualification_status": "pending_qualification"`
  and `"team_approval_status": "pending"` throughout, and its `selection`
  block states plainly: *"Team decision pending: approve the exact
  five-retailer CIK set and entity mappings before any live SEC
  qualification. These declarations are candidates only."* The macro data
  contract's `workflow` block independently confirms
  `"revenue_source": "none"`, `"wrds_enabled": false`,
  `"corporate_targets": []`. A separate, incomplete execution log
  (`blueprint-v5-execution-checkpoint-2026-09-18.md` in the VAULT, referenced
  here for continuity but outside this repository) records that an earlier
  attempt at a read-only baseline, ownership, access and existing-verification
  audit ("A0") was interrupted before producing findings; no baseline exists
  yet. That audit was scoped to the `jsogarro/abacus` PR #5 baseline — the
  checkpoint does not mention WRDS at all, so it is not evidence about WRDS
  access one way or the other.

## 4. Target architecture — the CPI wave (pre-registered)

The pre-registration is the authority for every item below; this section
names the mechanism and cites the section rather than restating the full
specification.

- **Target object (A-1, PR-2.1–PR-2.6).** The forecast target is
  `π_h = (1200/h)·[ln P_{t+h} − ln P_t]`, `P = CPIAUCNS` (NSA), applied
  uniformly at every horizon `h ∈ {1, 3, 6, 12}`. Forecasts are direct (one
  model per horizon), never iterated, never seasonally adjusted, never a
  backward-looking year-over-year figure. The locked proposal states no
  forecast horizon for CPI at all and gives no cumulative-object definition;
  the multi-horizon ladder was added by the `ARCHITECTURE_IMPROVEMENTS.md`
  register (§3, "Multi-horizon evaluation", which records that the pre-lock
  June 29 proposal had specified "1-step-ahead for CPI, 1-quarter-ahead for
  revenue") before being superseded in its exact form by A-1/A-3.
- **Architecture (A-2, A-4, PR-10.1–PR-10.6).** CPI's own history enters
  through three paths simultaneously: as a graph node (so in-edge attention
  is extractable), through a skip connection that bypasses message passing,
  and through an explicit linear AR/decomposition head initialized at the
  fold's in-sample OLS solution. Core/food/energy CPI enter only through a
  skip-style bottom-up decomposition path (Route A) with a 3-way exact
  partition and a learned (not hard-coded) linear recombination layer — they
  are not candidate graph nodes and do not count toward `N` (A-4, PR-9.1–
  PR-9.6). The causal TCN's receptive field and the AR head's terms scale by
  horizon per the table in A-4: 13–15 months at h=1, 18–24 at h=3, 24–31 at
  h=6, and 24–31 with a hard cap of 36 at h=12.
- **Node set (A-8, Part C, PR-13.1–PR-13.7).** 30 candidate macro nodes,
  mechanically selected as the global union of every candidate named anywhere
  in the review, filtered only by mechanical criteria (ALFRED-native history,
  vintage availability, NSA-variant availability or a justified exception) —
  never by literature belief. Ceilings: 32 (CPI-only supervision arm) / 40
  (forecast-all arm). A retained sensitivity arm runs N=20 and N=40 (Arm 1
  only, primary horizon). Note that the pre-registration's unconditional
  `N = 30` (PR-13.3) and the repository's 29 retained Part C predictors (§3)
  are not the same count: the published registry already drops `TCU` and
  `PI`, which is the outcome `V-2` and `V-4` exist to establish formally
  (§8.3). No document reconciles the two figures.
- **Edge construction (A-6, A-7, A-9, PR-7.1–PR-8.3).** The macro↔macro edge
  procedure is a complete replacement both of the proposal's
  ElasticNet-plus-Bonferroni design and of the register's implemented
  ADF-prescreen / BIC-lag / BH design (A-6;
  `ARCHITECTURE_IMPROVEMENTS.md` §3, "Edge construction"). The
  build-validate split is not part of this replacement — it governs
  macro→corporate edges only, and is covered in §5 and §8.4. The replacement
  is: a frozen lag order `p=6` (never tuned),
  mandatory Fourier-2 seasonal controls in every equation, an HAC-robust Wald
  test with Newey–West bandwidth `L = max(h−1, 4)`, and Benjamini–Hochberg
  FDR control at `q=0.05` (BY survivor counts reported as a diagnostic only).
  Two fully independent Granger arms run the identical procedure over two
  different stationarity treatments — Arm 1 frozen ex-ante differencing
  (A-6.2), Arm 2 MLDP fractional differencing with a mechanically bounded
  lookback (A-6.3) — plus three additional statistical controls (correlation-
  matched, rewired-matched, no-graph), five arms total. A frozen list of
  ~15 construction-overlap pairs (e.g., `TCU`↔`INDPRO`, `T10Y3M`↔`GS10`) is
  excluded from the test family so that definitional arithmetic cannot pass
  as a discovered edge. **The pre-registration is silent on macro→corporate
  and corporate↔corporate edges entirely** — see §8.4 for what that leaves
  unresolved.
- **Supervision (A-11, PR-12.1–PR-12.5).** Multi-output (all 30 nodes) versus
  CPI-only supervision run as a co-primary A/B contrast, not a preferred
  design with a fallback. A-11 and PR-12.5 retract an earlier claim that
  multi-output supervision was "the single highest-leverage change
  available," recasting it as the highest-expected-value *untested* change.
  The retraction is recorded here because the pre-registration makes it; the
  phrase itself appears in neither the locked proposal nor
  `ARCHITECTURE_IMPROVEMENTS.md` (zero occurrences of "leverage" in either),
  so where the claim was originally made is not established by any source
  this specification can check.
- **Benchmarks (A-13, PR-14.1–PR-14.5).** Six mandatory benchmarks at every
  horizon: matched-horizon random walk, Atkeson–Ohanian trailing mean,
  seasonal naive, a gasoline–oil bridge regression, SARIMA, and XGBoost on
  the full 30-node lagged pool (one configuration, not the earlier
  information-matched design). UC-SV is recommended but not mandatory. This
  is a smaller, differently justified panel than the 16-model panel described
  in `ARCHITECTURE_IMPROVEMENTS.md` §3 ("from two models to sixteen") for the
  pipeline-test runs; the pre-registration does not adopt that 16-model
  panel for the confirmatory CPI-wave run, and no document reconciles the two
  panels explicitly (see §8.5).
- **Metrics and inference (A-14, A-15, PR-15.1–PR-16.7).** MASE against the
  matched-horizon random walk, with median-of-folds reported alongside the
  mean (PR-15.1) and median-of-folds the statistic the success criterion
  gates on (PR-1.5), a separately
  reported ratio against Atkeson–Ohanian, directional accuracy defined on
  inflation *acceleration* (never the degenerate YoY-level-sign definition),
  ensemble-mean forecast metrics as primary with per-seed dispersion
  reported. Giacomini–White (2006) is the primary inference test — not plain
  Diebold–Mariano, which is invalid here because the AR head makes the
  ST-GNN nest the AR/SARIMA benchmark (Clark & West 2006); DM+HLN is retained
  for genuinely non-nested comparisons (ST-GNN vs. XGBoost, vs. UC-SV if
  built).
- **Operational success criterion (PR-1.5, resolved by Amendment 1 — see
  §8.2).** The ST-GNN must beat the full benchmark panel including XGBoost
  on median-of-folds MASE at h=6, with a Giacomini–White test significant at
  10% and the direction guard satisfied. h=6 is the sole gating horizon; h=1,
  h=3, and h=12 are reported in full but do not gate the declaration.

## 5. Target architecture — the corporate-revenue wave (not superseded by v5)

The pre-registration does not reach this half of the project. What follows is
the last written specification, from the proposal, Chapter 2 and the
`ARCHITECTURE_IMPROVEMENTS.md` register, with the
places where later CPI-wave decisions already imply a change flagged
explicitly rather than silently carried over. Where those three disagree —
and on macro→corporate edges they do — this section says so rather than
picking a winner.

- **Edges.** Macro→corporate edges: Granger-causal candidates selected on the
  early half of each fold's training window under BH-FDR, retained only if
  they revalidate at `p<0.10` on the held-out later half
  (`ARCHITECTURE_IMPROVEMENTS.md` §3, "Edge construction"). Corporate↔
  corporate edges: rolling 20-quarter Spearman correlation on year-over-year
  revenue growth, retaining the top decile of absolute correlation
  (`ARCHITECTURE_IMPROVEMENTS.md` §3). TreeSHAP-attribution edges were
  implemented, evaluated, and explicitly rejected as circular — a decision
  documented in `chapter2_literature_review.md` §2.4 and treated as settled.
  The locked proposal was never updated to match: its Subproblems and
  Importance-of-the-Study sections still name XGBoost-SHAP attribution as
  the macro→corporate edge mechanism, so "settled" holds against Chapter 2
  and the register, not against the proposal text.
  **Open, unresolved as of this writing:** whether the macro→corporate
  build-validate split should be dropped in favor of a full-training-window
  screen identical to the (now-superseded) macro↔macro procedure — proposed
  decision `N4` in `ARCHITECTURE_IMPROVEMENTS.md` §2, never signed off. If
  adopted, `chapter2_literature_review.md` §2.4's "stricter, forecast-oriented
  filter" passage would need rewriting, and the change would need to be
  reconciled against the CPI wave's now-completely-different macro↔macro
  procedure (A-6), which this document is not authorized to do.
- **Loss and alignment.** A masked MSE loss, with the mask limiting revenue
  supervision to filing-period rows so forward-filled values never
  contribute gradient; quarterly fundamentals aligned to filing/release
  dates, never period-end (`abacus_proposal_final.md`, Subproblems;
  `chapter2_literature_review.md` §2.3).
- **Hypothesis H4 / working hypothesis W-H4.** Jointly modeling macro and
  firm-level series should improve corporate revenue forecasts through
  information sharing beyond per-firm univariate models
  (`abacus_proposal_final.md`, H4). The `ARCHITECTURE_IMPROVEMENTS.md`
  register's proposed reframing — testing incremental rank information
  coefficient over the panel's own persistence-driven anchor IC, rather than
  IC > 0 outright (proposed decision `N2`) — is a reasonable correction given
  its own pipeline-test evidence (a run_3 panel rank IC of +0.646 that the
  anchor's own cross-sectional persistence may largely account for) but was
  never signed off and is not binding.
- **Universe.** No point-in-time inclusion rule has been finalized. The
  candidate CIK set in `config/edgar_sources.json` (Walmart, Target, Costco,
  Home Depot, Lowe's) is explicitly a candidate list pending team approval,
  not a locked universe; `ARCHITECTURE_IMPROVEMENTS.md` §8 (item L) proposes
  a survivorship-safe, point-in-time rule but records no decision.

## 6. Data specification

**Macro (ALFRED), current and CPI-wave target state.** The active source
registry (`config/alfred_series.json`) declares 33 series; the active
materialization contract is the closed `abacus-macro-data-contract-v3`
envelope (`docs/data-pipeline.md`, "Declaration"). Point-in-time discipline:
one `get_series_all_releases`-equivalent call per series, persisted and
hashed, sliced locally at every origin (A-5, PR-4.1). Never-revised market
prices are used directly and hashed on first pull; revision-prone releases
whose first vintage postdates the fold origin are masked, never backfilled.
This removes a fallback that both earlier documents carried in some form:
A-5 records that it supersedes Proposal §3.4.1's "fall back to latest-vintage
values" rule, and the register describes the then-current pipeline as falling
back to latest-vintage data with a one-month release lag and a logged notice
(`ARCHITECTURE_IMPROVEMENTS.md` §3, "Vintages: from limitation to method").
The pre-registration removes the fallback entirely (A-5, PR-4.3). The
requested window is 1990-01-01 through 2025-12-31; a
requested window is explicitly not a completeness guarantee
(`docs/data-pipeline.md`, "Coverage and qualification"; `README.md`).

**Study-start determination (PR-3.2) — verified, and in tension with the
pre-registration's own narrative.** §8.1 covers this in full; it belongs here
too because it is a data-specification fact, not only a risk: the literal
application of PR-3.2's rule to the 29 Part C predictors' real ALFRED vintage
histories selects a study start of **2015-02-18**, not 1990
(`verification/v1-alfred-vintages/report.md`).

**Corporate (SEC EDGAR / WRDS), current and target state.**
`config/edgar_sources.json` specifies the intended mechanics for whenever the
corporate wave is authorized: `companyfacts` endpoint per CIK, forms limited
to 10-Q/10-Q/A/10-K/10-K/A, a 70–110-day duration filter for quarterly facts,
and an availability convention of filed-date-plus-one-day UTC. That duration
filter addresses the "annual facts leaking into quarterly series" bug, but it
is tighter than the fix the register records for it — a 60–120-day band
(`ARCHITECTURE_IMPROVEMENTS.md` §4, pipeline-hardening item 2) — and no
document explains the narrowing. None of this is
active: CIK selection is `pending_team_approval`, every concept is
`pending_qualification`, and the macro data contract's `wrds_enabled` flag is
`false`. The original proposal names WRDS/Capital IQ as the intended source
for corporate fundamentals (`abacus_proposal_final.md`, Problem and Setting);
the current configuration instead targets SEC EDGAR XBRL directly, and no
document explains or authorizes that substitution — it is simply what
`config/edgar_sources.json` implements. This spec records the discrepancy
rather than resolving it.

**Target definitions.** Macro target: `CPIAUCNS`, NSA, per A-1. Corporate
target: total company revenue for its actual fiscal quarter — explicitly not
aggregate retail sales, PCE, scanner sales, or same-store sales, which are
not interchangeable with company revenue
(`research/predictor_curation_companion_2026-09-08.md`, "Revenue: disposition
of the supplied list's 50 rows").

**Predictor curation evidence base.** `research/exogenous_predictors_COMBINED_verified_2026-09-07.md`
and `research/predictor_curation_companion_2026-09-08.md` are the working
curation documents behind Part C and the corporate-side candidate list; the
companion document is explicit that it is "For team selection and acquisition
planning, not a certified data registry" and that no row is yet "approved as
point-in-time acquisition-ready."

**The WRDS pull plan.** No committed pull plan exists in this repository.
`ARCHITECTURE_IMPROVEMENTS.md` §2 records four decisions that must precede any
WRDS pull (the working-hypotheses card, the primary endpoint, the lockbox
fold, and the point-in-time universe rule) and provides a sign-off template
for each; none carries a recorded sign-off date in that register. The
2026-09-18 execution checkpoint (VAULT, outside this repository) records an
interrupted attempt at a read-only access-and-baseline audit that produced no
findings. The WRDS pull is therefore gated on: (1) the four
`ARCHITECTURE_IMPROVEMENTS.md` §2 sign-offs, (2) resolving whether SEC EDGAR
or WRDS/Capital IQ is the actual corporate source (§6 above), and (3) team
approval of the CIK set in `config/edgar_sources.json`.

## 7. Evaluation and acceptance criteria

**CPI wave.** "Done," for the confirmatory run, means: the full benchmark
panel (§4, A-13) evaluated on the identical 26 rolling folds, vintages, and
target object as the ST-GNN; median-of-folds MASE computed against the
matched-horizon random-walk denominator; a Giacomini–White test at the
pre-registered 10% significance level with `n_eff` reported alongside every
significance statistic (PR-16.6, resolved by Amendment 1); the direction
guard applied (a significant result favoring the baseline is reported as a
loss, never reframed); and the graph credited only if it beats both the
rewired-matched and no-graph controls (PR-8.3). The operational success
criterion is gated on h=6 alone (PR-1.5); h=1, h=3, and h=12 are reported but
non-gating. Thirteen CI invariants (PR-19.1–PR-19.13) are pre-registered as
machine-checkable correctness properties — for example, a naive random walk
must score exactly MASE=1.000 on every fold, and perturbing any input at
`t+1` or later must leave the output at `t` bit-identical — and are part of
what "correctly implemented," not merely "complete," means for this wave.

**Corporate wave.** No pre-registered acceptance criterion exists yet. The
proposal's H4 and the `ARCHITECTURE_IMPROVEMENTS.md` register's W-H4 (its
proposed successor) are the only written candidates, and W-H4 has not been
signed off (§6, "WRDS pull plan"; `ARCHITECTURE_IMPROVEMENTS.md` §2 sign-off
table, blank).

## 8. Open decisions and risks

This section is ordered by how much of the pre-registered design each item
threatens, not by document of origin.

### 8.1 The study-start / vintage-coverage conflict (unresolved, highest impact)

`docs/preregistration.md` argues at length for a 1990 study start (A-3, "Why
1990"): under a 120-month window, 1990 yields 312 test origins with 300
scoreable at h=12, versus 180 origins and `n_eff ≈ 15` at h=12 for a 2000
start — "insufficient for any inferential claim." That argument assumes the
1990 start is achievable subject only to verification (`V-1`).

`V-1` has been executed (`verification/v1-alfred-vintages/`, PR #13,
2026-09-23) and the result is not what A-3 anticipated. Applying PR-3.2's rule
literally — "study start = max(1990, earliest date at which ≥80% of the
candidate pool has vintage coverage)" — to the 29 Part C predictors' actual
ALFRED vintage histories selects **2015-02-18**, not 1990
(`verification/v1-alfred-vintages/report.md`). The reason is a gap between
two different things a series can be said to have: how far back its
*economic observations* run (often back to 1913–1990) versus how far back
*ALFRED's real-time vintage archive of it* runs (predominantly 1996–2015 for
this pool; median gap 42.4 years, maximum 96.1 years,
`verification/v1-alfred-vintages/observation_vs_vintage.md`). At a literal
1990 start, 23–24 of the 29 Part C predictors would be masked (PR-4.3: no
vintage available, nothing to fit on) in the first fold's training window at
every horizon; at a 2000 start, 20–22 of 29 remain masked; only a 2015 start
clears the pool (`verification/v1-alfred-vintages/observation_vs_vintage.md`,
"Fold 1 masking by study start").

The commit that produced this finding states plainly: *"Which clock Part C
means is a blueprint question, not a code one, so this records both columns
and leaves the choice open."* No subsequent document in this repository
resolves it. This is a decision the pre-registration itself designates a
verification gate (`V-1`, not a `§20` decision item), but its literal result
now surfaces a real design choice that `A-5`/`A-3` did not anticipate:
whether "vintage coverage" means genuine archived revision history back to
the study start, or a single first-known snapshot treated as sufficient
point-in-time discipline for the earlier era. Resolving it changes the study
window, the fold count, `n_eff` at every horizon, and potentially the entire
"why 1990" argument in A-3. This is the standing risk that most threatens the
pre-registration as currently written, and it should be the team's next
decision, ahead of any modeling work that assumes a study window.

### 8.2 The two `§20` decisions — already resolved, not open

The freeze ledger (`docs/preregistration.FROZEN.md`) records that `O-1`
(operational success criterion) and `O-2` (significance level) were open at
the v1.0 freeze (2026-09-24T01:23:40Z). Both were resolved by Amendment 1
(dated 2026-09-23, decided by Heera Mathew, recorded in
`#phase-1-data-engine`), and the resulting v1.1 document
(`docs/preregistration.md`, frozen 2026-09-24T04:10:27Z, under three hours
after the v1.0 freeze) reflects both
resolutions directly: `PR-16.6` sets the primary Giacomini–White significance
level at 10%, and `PR-1.5` sets h=6 as the sole gating horizon for the
operational success criterion, with h=1/h=3/h=12 reported but non-gating. Any
instruction to treat these as open should be understood as describing the
v1.0 freeze state, not the current document.

Amendment 1 closed a third item the v1.0 entry did not list as a §20
decision, and it matters for §7's fold arithmetic: the test-origin count was
corrected from 300 to **312 monthly test origins across 26 folds (2000-01 to
2025-12)**, with the scoreable count and `n_eff` now stated per horizon
(h=1 → 311/≈311, h=3 → 309/≈103, h=6 → 306/≈51, h=12 → 300/≈25) rather than
conflated. The amendment log also records a typographical correction (a):
§20's `O-2` row had cited `PR-15.6` ("Seeds: 5") instead of `PR-16.6`.

The working-tree `docs/preregistration.md` hashes to
`afd42140da3405b0a99a34cc25b3a2dd7ef6ef766edb6e20806d879ff9e44d32`, matching
the ledger's v1.1 entry exactly; that check was run for this document.

### 8.3 Verification executions `V-2` through `V-8` — not yet run

Only `V-1` has produced a committed artifact in this repository. `V-2`
through `V-8` (NSA-variant verification for all 30 series; the SA-exception
check for the three underlying-inflation series; the TCU NSA drop test; eight
named series-identity fact-checks; the construction-overlap list freeze; the
Arm 2 `d*`/`l*`/`L_max` determination; the `DTWEXBGS` linked-history check)
remain open per `docs/preregistration.md` F.1.2, which §20 summarises as
"eight verification executions, none a decision: V-1 through V-8". None of the node-set,
transformation, or edge-family machinery in A-6 through A-12 can be certified
complete until these run, independent of how §8.1 is resolved.

### 8.4 Macro→corporate and corporate↔corporate edges — outside the freeze

The pre-registration's edge-construction overhaul (A-6, A-7) rewrites the
macro↔macro procedure completely but never mentions macro→corporate or
corporate↔corporate edges. The last written specification for those two edge
types is the pre-v5 `ARCHITECTURE_IMPROVEMENTS.md` register (§3) and the
locked Chapter 2 literature review (§2.4), and proposed decision `N4` in that
register (whether to drop the macro→corporate build-validate split in favor
of a full-window screen) has never been signed off. Whenever the corporate
wave resumes, someone will need to decide whether A-6's frozen-lag,
HAC-Wald, BH-corrected discipline should also govern macro→corporate edges,
or whether the original build-validate design stands on its own terms; this
document takes no position because no authoritative source does.

### 8.5 Two different benchmark panels, never reconciled

The pre-registration's mandatory panel for the CPI wave is six models
(A-13, PR-14.1). The `ARCHITECTURE_IMPROVEMENTS.md` register describes a
16-model panel used in the FRED/SEC pipeline-test runs (§3, "Baseline panel:
from two models to sixteen"; §6, the four-tier threat model) and frames those
runs explicitly as pipeline tests, not citable findings (§1). Nothing states
whether the confirmatory CPI-wave run will report the full 16-model panel
alongside the six mandatory benchmarks, or only the six. This spec does not
resolve it, since the pre-registration — the higher authority for the CPI
wave — is silent on the broader panel rather than contradicting it.

### 8.6 Proposed decisions `N1`–`N3`, status by item

- **`N1` (h=1 anchor choice):** effectively superseded. The pre-registration's
  AR/decomposition head (A-2, A-4) is a materially different, horizon-scaled
  construction from the three candidates `N1` was choosing between — keep the
  Atkeson–Ohanian trailing mean, or switch to a random walk or an AR(4) —
  and h=1 is now explicitly a non-gating "statistical-power arm" (PR-2.5),
  which changes what a weak h=1 floor implies for the project's success
  criterion.
- **`N2` (anchor-IC null for the corporate panel):** unaddressed by the
  pre-registration (corporate side out of scope) and unresolved on its own
  terms — no sign-off recorded.
- **`N3` (median vs. mean seed ensemble):** resolved, in the opposite
  direction `ARCHITECTURE_IMPROVEMENTS.md` recommended. That register's
  evidence (one blown seed dragging a 5-seed mean to 2.32 against a
  four-seed median of ≈2.0) argued for switching to a median ensemble; the
  pre-registration instead locks the **mean** as the primary ensemble
  statistic, with per-seed dispersion reported alongside as a diagnostic
  (A-14, PR-15.4). Whoever implements the CPI-wave ensembling should follow
  PR-15.4, not the `ARCHITECTURE_IMPROVEMENTS.md` recommendation.

### 8.7 Compute budget is an unmeasured placeholder

The pre-registered run matrix is 5,720 OOS fits (5,200 core + 520
N-sensitivity), budgeted at 31.8–190.7 GPU-hours depending on an
**unmeasured** per-fit time assumption of 20–120 seconds (B.1, PR-18.1–
PR-18.3). No timing pilot is pre-registered; if per-fit time exceeds budget,
the response is reactive (seed count, horizon count, or graph-arm count
reductions), not a pre-committed contingency ladder. This is a disclosed,
accepted risk in the pre-registration itself, carried here because it bears
on the milestone sequencing in §9.

### 8.8 Disclosed statistical limitations (accepted, not open, restated for completeness)

The pre-registration discloses several residual risks it accepts rather than
eliminates: Arm 1's uniform integer differencing omits the error-correction
term for genuinely cointegrated pairs (PR-5.7); Arm 2's fractionally
differenced regressors can produce liberal finite-sample size in overlapping-
target regressions (PR-5.8); the SA-exception path (if triggered by `V-3`)
carries an unsigned Sims/Wallis phase-distortion risk (PR-6.6); and pairwise
Granger in a common-factor system cannot separate genuine economic
precedence from a shared-factor measurement-lag artifact (A-16d). These are
accepted design trade-offs, not action items, and are listed here only so
this specification's traceability is complete.

## 9. Milestones and phasing

Phasing evidence in this repository is thin and partially stale; this section
states only what is independently verifiable, and flags the rest as
unverifiable rather than inventing a schedule.

**Verifiable, from commit history and committed artifacts:**

1. Docker environment and contribution guide (commit `28071aa`).
2. VS Code extension recommendations (`5141eb3`).
3. Task 1.1.5 experiment-phase contracts (PR #9, `844def7` — present in this
   repository's object store but not an ancestor of this branch's `HEAD`) and
   the Task 1.1.6 pre-registration commit (PR #11, `7496f67`, which is an
   ancestor), later amended and re-frozen as described in §8.2.
4. Environment/Docker setup script (`f2dc249`).
5. `V-1` ALFRED vintage verification (PR #13, `d93167e`, 2026-09-23) —
   complete as an execution, but its result reopens a design question (§8.1)
   rather than closing one.
6. Section 1.2 data pipeline, quality checks, and starter notebook/script
   (PR #5, `3a7c601`).
7. The pre-registration freeze record (PR #15, `f1cb40f`), which commits the
   ledger carrying both the v1.0 and v1.1 entries. The v1.1 entry's own
   recorded commit (`a2bc830`) is in the object store but is not an ancestor
   of this branch's `HEAD`, so Amendment 1 and the v1.1 freeze are verifiable
   here from the ledger's content and the working-tree hash (§8.2), not from
   this branch's git ancestry.

**Named but not verifiable from this repository:** the `ARCHITECTURE_IMPROVEMENTS.md`
sequencing plan (§9 of that document) describes a five-step order numbered
0–4 — proposal-text items first, then a re-run of the fixed notebook, then
the already-implemented A–D architecture package (residual anchor head,
target-lag skip, causal TCN fix, seed ensemble), then history extension and
regime-conditional evaluation, then the corporate-graph payoff (items F/G)
gated on WRDS access — but that plan
predates the v5 pre-registration in most of its specifics (§8.5–8.6 above)
and its "done" markers describe FRED/SEC pipeline-test runs explicitly
disclaimed as non-confirmatory (`ARCHITECTURE_IMPROVEMENTS.md` §1). It is
retained here as directional context only, not as a committed schedule for
this repository.

**Immediate next steps implied by the current state, in dependency order:**

1. Resolve the study-start conflict (§8.1) — everything else about the CPI
   wave's fold geometry depends on it.
2. Execute `V-2`–`V-8` (§8.3) to certify the node set, transformation flags,
   and construction-overlap list the architecture code will consume.
3. Sign off the four pre-WRDS decisions in `ARCHITECTURE_IMPROVEMENTS.md` §2,
   resolve the WRDS-vs-EDGAR source question (§6), and obtain team approval
   of the CIK set before any corporate-side acquisition.
4. Only then does training/inference authorization
   (`config/feature_policy.json`'s `training_approved`/`inference_approved`
   flags) become a meaningful next flag to flip.

## 10. Traceability appendix

| Spec section here | Source document | Section / locator |
|---|---|---|
| §1 Purpose, problem statement | `abacus_proposal_final.md` | "The Problem and Its Setting" |
| §1 Corporate-side scope boundary | `config/macro_data_contract.json`; `config/edgar_sources.json` | `workflow`; `selection.status` |
| §2 Goals (H1–H4) | `abacus_proposal_final.md` | "A Priori Hypotheses" |
| §2 Non-goals / delimitations | `abacus_proposal_final.md` | "Assumptions, Delimitations, and Limitations" |
| §2 Pipeline-prior graph withdrawn; SHAP rejected; TY dead | `docs/preregistration.md`; `chapter2_literature_review.md` | A-7, PR-7.9, PR-5.6; §2.4 |
| §3 Data pipeline mechanics | `docs/data-pipeline.md` | Whole document |
| §3 Active publication (33 channels, 432 origins) | `README.md`; `config/feature_policy.json`; `data/README.md` | "Current data delivery"; whole file; "Active source-preview publication" |
| §3 Notebook is hand-edited here, not generated | `README.md`; `ARCHITECTURE_IMPROVEMENTS.md` | "Editing the notebook"; §9 (last line) |
| §3 `V-1` execution | `verification/v1-alfred-vintages/` | `report.md`, `observation_vs_vintage.md` |
| §3 Corporate side inactive | `config/edgar_sources.json`; `config/macro_data_contract.json`; VAULT `blueprint-v5-execution-checkpoint-2026-09-18.md` | `selection`; `workflow`; whole file |
| §4 Target object | `docs/preregistration.md`; `ARCHITECTURE_IMPROVEMENTS.md` | A-1, PR-2.1–PR-2.6; §3 "Multi-horizon evaluation" |
| §4 Architecture (Option C) | `docs/preregistration.md` | A-2, A-4, PR-10.1–PR-10.6 |
| §4 Node set | `docs/preregistration.md` | A-8, Part C, PR-13.1–PR-13.7 |
| §4 Edge construction | `docs/preregistration.md` | A-6, A-7, A-9, PR-7.1–PR-8.3 |
| §4 Supervision; "highest-leverage" phrase absent from both earlier documents | `docs/preregistration.md`; `abacus_proposal_final.md`; `ARCHITECTURE_IMPROVEMENTS.md` | A-11, PR-12.1–PR-12.5; full-text search for "leverage" (0 hits in each) |
| §4 Benchmarks | `docs/preregistration.md` | A-13, PR-14.1–PR-14.5 |
| §4 Metrics/inference | `docs/preregistration.md` | A-14, A-15, PR-15.1–PR-16.7 |
| §4 Success criterion | `docs/preregistration.md` | PR-1.5; Amendment 1 |
| §5 Corporate edges/loss/H4 | `ARCHITECTURE_IMPROVEMENTS.md`; `abacus_proposal_final.md`; `chapter2_literature_review.md` | §2, §3; "Subproblems"; §2.3, §2.4 |
| §6 ALFRED mechanics | `docs/data-pipeline.md`; `config/alfred_series.json` | Whole document; whole file |
| §6 Vintage masking supersedes the fallback | `docs/preregistration.md`; `ARCHITECTURE_IMPROVEMENTS.md` | A-5, PR-4.1, PR-4.3; §3 "Vintages: from limitation to method" |
| §6 Study-start verification | `verification/v1-alfred-vintages/report.md` | "Result"; "Addendum" |
| §6 EDGAR mechanics | `config/edgar_sources.json`; `ARCHITECTURE_IMPROVEMENTS.md` | `policy`, `concepts`, `sources`; §4 pipeline-hardening item 2 |
| §6 WRDS pull gating | `ARCHITECTURE_IMPROVEMENTS.md`; VAULT `blueprint-v5-execution-checkpoint-2026-09-18.md` | §2; whole file |
| §7 Acceptance criteria | `docs/preregistration.md` | §19 (PR-19.1–PR-19.13); PR-1.5; PR-8.3; PR-16.5 |
| §8.1 Study-start conflict | `docs/preregistration.md`; `verification/v1-alfred-vintages/` | A-3, PR-3.2; `report.md`, `observation_vs_vintage.md` |
| §8.2 `§20` resolution | `docs/preregistration.FROZEN.md`; `docs/preregistration.md` | v1.0/v1.1 entries; §20, amendment log |
| §8.3 Open verification gates | `docs/preregistration.md` | F.1.2, V-2–V-8 |
| §8.4 Corporate edges outside the freeze | `ARCHITECTURE_IMPROVEMENTS.md`; `chapter2_literature_review.md` | §2 (N4); §2.4 |
| §8.5 Benchmark panel discrepancy | `docs/preregistration.md`; `ARCHITECTURE_IMPROVEMENTS.md` | A-13, PR-14.1; §3, §6 |
| §8.6 N1–N3 status | `ARCHITECTURE_IMPROVEMENTS.md`; `docs/preregistration.md` | §2; A-2/A-4, PR-2.5; A-14, PR-15.4 |
| §8.7 Compute budget | `docs/preregistration.md` | B.1, PR-18.1–PR-18.3 |
| §8.8 Disclosed limitations | `docs/preregistration.md` | PR-5.7, PR-5.8, PR-6.6, A-16d |
| §9 Milestones | Git history (this worktree, including objects not on `HEAD`'s ancestry); `ARCHITECTURE_IMPROVEMENTS.md` | Commit log, `git merge-base --is-ancestor`; §9 |
