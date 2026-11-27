# Proposals: Granger power options, an ST-GNN explainer, and a faster notebook build

**Status: non-binding.** Nothing here changes the pre-registration. This file
proposes options for the team to discuss, and it explains how the model works
so everyone can follow the discussion. `docs/preregistration.md` and
`docs/preregistration.FROZEN.md` are untouched. Where an option would depart
from a locked rule, it says so and is labelled exploratory or future work.

Sources of truth, in order: the code under `src/abacus_core/model/`,
`docs/DECISIONS.md`, then `docs/preregistration.md`. Where the
pre-registration's plan text and the code or DECISIONS disagree, the code and
DECISIONS win. For example, the family size is 860 pairs (D-026), and D-071
re-derives fit-row counts after Amendment 3 moved folds to quarterly
re-estimation (PR-3.3). Every factual claim cites a decision ID, a
pre-registration row, or `file:line`. A number that is arithmetic done for
this document, rather than copied from a source, is marked "arithmetic".

## Contents

- [Prerequisites](#prerequisites)
- [Part 1: Improving Granger power in Arm 1](#part-1-improving-granger-power-in-arm-1)
- [Part 2: The ST-GNN and how this study uses it](#part-2-the-st-gnn-and-how-this-study-uses-it)
- [Part 3: Move the expensive data build out of the notebook](#part-3-move-the-expensive-data-build-out-of-the-notebook)
- [Part 4: What the first results mean for these options](#part-4-what-the-first-results-mean-for-these-options)
- [Part 5: Public data for the gaps](#part-5-public-data-for-the-gaps)
- [Part 6: Exploration after the null result](#part-6-exploration-after-the-null-result)
- [Where to look next](#where-to-look-next)

## Prerequisites

Short definitions of the terms both parts rely on. Each is defined here,
before its first use.

**Time series and differencing.** A time series is one quantity measured
every month, such as the CPI price index. A *level* is the raw value. A
*difference* is this month minus last month. Differencing removes slow trends
so that a series fluctuates around a stable mean (it becomes *stationary*).
Arm 1 keeps each series in levels or differences it once, by a rule fixed in
advance on 1990 to 1999 data (A-6.2). A log difference is approximately a
percentage change.

**The target.** The forecast target is annualised CPI inflation over the next
h months, written π^h and defined as (1200/h)·[ln P(t+h) − ln P(t)] where P is
the CPIAUCNS price index (PR-2.1). The study forecasts at h = 1, 3, 6 and 12
months, with a separate model per horizon (PR-2.3). h = 6 is the one horizon
that gates the success criterion (PR-1.5, PR-2.5).

**OLS (ordinary least squares).** The standard way to fit a straight-line
(linear) relationship by minimising squared errors. Many things below are
"OLS fits": the Granger test regression, the starting point of the model's
linear heads, and the benchmark the neural network must not do worse than.

**Granger causality.** Series X "Granger-causes" series Y if X's past values
improve a forecast of Y beyond what Y's own past already gives. It measures
predictive precedence, not mechanism (PR-1.4). The test fits Y on its own
lags plus X's lags and asks whether all of X's coefficients are zero. Here
the regression uses 6 lags (p = 6, frozen by A-6.1 and A-10), four seasonal
terms (Fourier-2) and a constant. That is 1 + 6 + 6 + 4 = 17 regressors, and
the null hypothesis sets the 6 cause coefficients to zero (D-034, D-023).

**HAC and fixed-b.** When the forecast horizon h is more than one month,
consecutive target windows overlap, so regression errors are correlated.
A *HAC* (heteroskedasticity and autocorrelation consistent) covariance
estimator corrects the standard errors for that. With many regressors and
about 100 rows, the HAC estimate is itself noisy, and the usual F reference
distribution then rejects far too often (D-034). *Fixed-b* is a
corrected reference distribution that accounts for this noise. The primary
p-value is fixed-b at h = 3, 6 and 12 (D-024). At h = 1 it is a restricted
wild bootstrap of the HC3 Wald statistic (DU-012), which replaced the plain
OLS F test that DU-003 first set there.

**Power, size and minimum detectable effect.** *Size* is how often a test
falsely rejects a true null. *Power* is how often it correctly rejects a false
one. The *minimum detectable effect* (MDE) is the smallest true effect the
test finds with a chosen probability. A test with low power returns "no edge"
for real relationships.

**BH and FDR.** Testing many pairs at once produces false positives by
chance. The Benjamini-Hochberg (BH) procedure takes all p-values in a *family*
and keeps those that control the expected false discovery rate (FDR), the
share of kept edges that are false, at a stated level q. Arm 1 uses q = 0.05
on one family per (fold, horizon) (D-026). BH's guarantee holds only if the
p-values are valid, which is why the lag order is frozen rather than chosen
from the data (A-6.1).

**Graph, node, edge.** A graph is a set of nodes joined by edges. Here each of
the 30 series is a node (CPI plus 29 predictors) and an edge from X to Y means
"X passed the Granger screen for predicting Y". Edges point from cause to
effect (D-027, D-041).

**TCN (temporal convolutional network).** A neural network that reads a
series with sliding filters. In a *causal* TCN each output at month t uses
only months up to t. *Dilation* spaces the filter taps apart so the network
sees further back with few layers.

**Attention.** A way for a node to weight its incoming messages. The network
learns a score for each incoming edge and normalises the scores to sum to one,
so a node listens more to some neighbours than others.

**Walk-forward evaluation.** Fit on a window of past data, forecast the months
just after it, then roll the window forward and repeat. It mimics real use,
where the future is never available. *Purge* and *embargo* drop training
months whose labels overlap, or sit next to, the test months, so no future
information reaches the fit (PR-3.4, PR-3.5).

**Fold, arm, label.** A *fold* is one walk-forward round: a training window
and the test months after it. An *arm* is one experimental variant of the
model; the study has five, which differ in how the graph is built (Part 2
lists them). A *label* is the realised value a training row is scored
against, here the realised π^h for that row's origin. An *origin* is the
month a forecast is made from.

**AR (autoregressive) and linear heads.** An AR model forecasts a series from
its own past values. The model's *linear heads* are OLS-fitted linear terms
(AR terms plus two extra columns) added to the network's output, so the
network only has to learn what they miss.

**R-GAT and RQ3.** An R-GAT is a relational graph attention network: graph
attention (see above) with separate weights for each type of edge. RQ3 is the
research question that reads the learned attention weights as predictive
precedence, never as structural causation (PR-1.4).

**Vintage and point-in-time.** Macro series are revised after first release.
A *vintage* is the version of a series as published on a given date.
*Point-in-time* data means a forecast made on a date uses only the vintage
available then.

**MASE.** Mean absolute scaled error: forecast error divided by the error of
a simple random-walk forecast, so 1.0 means "no better than the random walk"
and lower is better (A-14, whose denominator is the in-sample error of a
matched-horizon random walk).

**Pre-registration.** The team's locked plan (`docs/preregistration.md`),
frozen before results exist. Rows are cited as A-n (amendment items) or
PR-n.m (the numbered table). Decision-log rows are D-nnn, and deviations from
the plan are DU-nnn.

## Part 1: Improving Granger power in Arm 1

### The problem

Arm 1 builds a separate graph for each fold and horizon from Granger tests on
that fold's training window only (A-6.1). Per D-034, each test runs on about
97 to 116 training rows with 17 regressors, 6 lags, and a family of 860 pairs
corrected by BH at q = 0.05. The 860 is 30 nodes giving 870 ordered pairs,
minus 10 for the five construction-overlap pairs (D-026, A-9). D-034 records
the consequence in its own words: the Arm 1 graphs are sparse at h = 6 and
nearly Granger-empty at h = 12.

The evidence behind that statement, from D-034 (synthetic data, so the real
numbers depend on how many true edges exist and how strong they are):

- With the primary fixed-b reference, detection of a planted edge with
  coefficient 0.4 is 57% at h = 3, 22% at h = 6 and 4% at h = 12. At
  coefficient 0.8 it is 100%, 71% and 12%.
- At h = 1 the primary test was plain OLS F when D-034 was written, and its
  detection at coefficient 0.4 was 86.5%. DU-012 has since replaced it with a
  restricted wild bootstrap of the HC3 Wald statistic.
- The pre-registered statistic with its F reference (HAC F) detects more
  (73, 40 and 27% at coefficient 0.4) but is badly oversized: at a nominal 5%
  it rejects 10.2 to 14.8% at h = 3, 7.6 to 12.6% at h = 6 and 10.2 to 15.6%
  at h = 12.
- When an empty graph results, A-6.1 substitutes the nearest-neighbour
  correlation graph. D-034 warns the fallback rate may exceed the expected
  under 10% of folds, and D-032 says it is reported as a finding.

D-066 adds a second, separate limit. In a synthetic fold of real size
(109 labels), the network recovered at most about 3% of a signal that OLS on
the true regressor turns into an 86% loss reduction. D-066 draws the
conclusion that a null result for the graph contribution is expected from low
power and is not evidence that the graph carries no signal. Its noise setup
is also described there as pessimistic, because real inputs are persistent
and correlated.

### Why power matters

The study credits relational structure only if the Arm 1 graph beats both
Arm 4 (rewired, same degree sequence) and Arm 5 (no graph) (A-7, PR-8.3).
Arm 4 is matched to Arm 1's degree sequence and Arm 3 to its edge count (A-7,
PR-8.1, PR-8.2), so a sparse Arm 1 makes all three graph arms sparse together.
The reasoning that follows is this document's, not a measured result.
If Arm 1 finds few or no edges because the test lacks power, the three graph
arms differ little from "no graph" by construction. The comparison then
cannot tell "no useful relationships" from "relationships the screen could
not see". Reporting power next to the results is what turns a null into
something the reader can interpret. The pre-registration itself calls the
screen underpowered at N = 30 and h = 6 when it explains why XGBoost is not
given the Arm 1 neighbour set (A-13).

More edges is not automatically better. A false edge sends a neighbour's
noise into the node's message, and D-034 shows the cost of oversized tests:
with HAC F p-values in a synthetic family of 860 tests, BH at q = 0.05 had a
realised false-discovery rate of 44 to 92%, against a nominal 5%. A change
that adds edges by loosening the test, instead of by adding information,
trades a power problem for a noise problem.

### Options, ranked

The ranking weighs expected benefit against cost and against the distance from
the locked design. "Pre-registration status" says what the team would need to
do.

| # | Option | Power gain | Cost | Pre-registration status |
|---|---|---|---|---|
| 1 | Report the DU-002 F-reference sensitivity | Moderate at h = 3 and 6; more edges but oversized | Low: p-values already stored | Already pre-registered (DU-002) |
| 2 | Report a power analysis (MDE per horizon) | None to the graph; makes a null interpretable | Low | Adds a report, changes no rule; record in DECISIONS first |
| 3 | Test only X to CPI (29 tests) | Large for CPI in-edges | Medium: new graph definition, arms 3 and 4 redefined | Contradicts D-023's all-pairs family; exploratory only |
| 4 | Fewer lags or controls | Moderate, not measured | Medium: new simulation | Contradicts A-6.1, A-10, PR-7.2, PR-11.2; exploratory only |
| 5 | More training rows per fold | Largest expected, not measured | High | Conflicts with PR-3.1 and D-067; exploratory or future work |

#### Option 1: report the existing F-reference sensitivity

DU-002 already pre-registers "Arm 1, F-reference sensitivity". It repeats
Arm 1 with p-values from the HAC F reference at every horizon. Phase 3 stores
both p-value columns for every tested pair and the per-(fold, h) BH survivor
count under F, so the sensitivity graphs can be built without re-running any
test (DU-002, D-024).

- Gain: at coefficient 0.4, detection moves from 57 to 73% (h = 3), 22 to 40%
  (h = 6) and 4 to 27% (h = 12). At coefficient 0.8 it moves from 71 to 90%
  (h = 6) and 12 to 56% (h = 12). These are D-034's figures.
- Catch: part of that gain is over-rejection, not information. The same
  reference is oversized under the null (see above) and BH on it had a
  realised false-discovery rate of 44 to 92% in the 860-test synthetic family
  (D-034). Read the extra edges as a sensitivity bound, not a better graph.
- Rules DU-002 sets: results are reported whatever they show, never used to
  choose between the two references or to replace the primary graphs, and no
  other rule may change because of them. Any proposal that uses this
  sensitivity to switch the primary reference would break that rule.

#### Option 2: report a power analysis next to the results

Alongside each horizon's graph, report how large an edge the test could have
found. D-034 already gives two points on the power curve per horizon for the
primary test (coefficients 0.4 and 0.8) and one at h = 1. By itself that
brackets the MDE once the team fixes a target power level. For example, at a
target above 71% the MDE at h = 6 exceeds 0.8, and at a target above 57% and
below 100% the h = 3 MDE lies between 0.4 and 0.8 (assuming power rises with
the coefficient). A finer curve needs a small extra simulation, which
would be new work.

- Gain: no extra edges, but a reader can see which null results the test
  could never have settled. It also supports honest wording of the
  Granger-based claims around RQ3.
- Caveat: D-034's coefficients are in the synthetic generator's units
  (independent AR(1) pairs, 4,000 seeds each), not real effect sizes. The
  team would need to fix a target power level before reporting an MDE.
- Status: it adds a report and changes no locked rule. Record it in
  `docs/DECISIONS.md` before any real-data Granger result is read, so it
  cannot look chosen after the fact (PR-3.12 spirit).

#### Option 3: test only X to CPI (exploratory)

Test only the 29 pairs that point into CPI, instead of 860. The config lists
29 predictors plus the CPIAUCNS target, and none of the five overlap pairs
involves CPI, so the family would be 29 tests
(`config/frozen_series_config_v1.json`, keys `node_set` and
`construction_overlap_pairs`).

- Gain: BH's cutoff for the smallest p-value is q/m, so going from m = 860 to
  m = 29 relaxes it by a factor of 860/29, about 30 (arithmetic). Edges into
  CPI are the ones the CPI forecast reads most directly. D-051 notes that CPI
  attention is informative only where CPI has two or more in-edges, and that
  fold 0 at h = 6 has 3.
- Cost: the graph becomes a star into CPI, which drops every other edge among
  the 29 predictors that the two R-GAT layers could route through. Arms 3 and
  4 are defined from Arm 1's edge count and degree sequence (A-7), so they
  would need redefining too.
- Status: D-023 explicitly rejected this, because it leaves the pre-registered
  all-pairs family undefined. Treat it as an exploratory analysis reported
  separately, never as the Arm 1 graph, and log it as a deviation if it were
  ever proposed as more.

#### Option 4: fewer lags or controls (exploratory)

D-034 attributes the oversizing to estimating the HAC covariance with many
regressors, not only to serial correlation. A smaller regression (fewer cause
lags, or fewer seasonal terms) estimates that covariance with less noise, so
the direction of the gain is supported. Its size is not measured in any
source, so "moderate" here is a judgement.

- Cost: a new simulation per candidate specification.
- Status: p = 6 and Fourier-2 are frozen permanently, because choosing either
  adaptively breaks BH's uniformity assumption (A-6.1, A-10, PR-7.2,
  PR-11.2). The pre-registration bars BIC-then-report-F by name. A fixed,
  smaller specification chosen before seeing any real-data p-value would avoid
  the data-driven-selection problem, but it would still be a deviation from a
  locked row. Exploratory only.

#### Option 5: more training rows per fold (exploratory or future work)

Power rises with sample size, so the most direct fix is more rows. There are
two ways to get them, and both have costs the record already documents.

- Longer history: the study starts in 1990 and D-067 decided to keep it
  pristine, with no pre-1990 CPI observations acquired. D-067 records that
  adding the thirteen earlier CPI months would restore the registered
  116 / 114 / 109 / 97 training counts at h = 1 / 3 / 6 / 12. That is a few
  rows, not a step change.
- Pooling across folds: this multiplies rows but mixes training windows that
  the purge and embargo keep apart (PR-3.4, PR-3.5), and it weakens the
  walk-forward leakage guarantees, so it needs its own leakage argument and
  checks.
- Status: it conflicts with the fixed 120-month window (PR-3.1) and with
  D-067. Present it as exploratory or future work only.

### Recommendation and honest caveat

Adopt options 1 and 2. Both are cheap, both stay inside the pre-registration,
and together they let a reader judge how much of a null result is "no signal"
and how much is "no power". List options 3, 4 and 5 as exploratory or future
work, each labelled as a deviation if it were ever used for a headline result.

The caveat is a judgement, not a measurement: it is not established that more
Granger power would change the outcome. Better edges only help if the model
can use them, and D-066 reports that at this sample size the network recovered
at most about 3% of a signal OLS would exploit, on a deliberately pessimistic
synthetic design. A more powerful screen could therefore leave the headline
comparison unchanged. The sources contain no run that separates the two
effects, so the team should treat the expected benefit of options 3 to 5 as
unknown.

## Part 2: The ST-GNN and how this study uses it

This part is for teammates who want to understand the model without reading
the code first. Every statement below was checked against the code under
`src/abacus_core/model/` and the cited DECISIONS rows.

### The idea in plain terms

A *spatio-temporal graph neural network* (ST-GNN) forecasts a set of
related series by combining two ideas.

- **Time** is handled by a temporal encoder. Here a causal TCN turns each
  series' last few years into a short vector summarising that series' recent
  behaviour.
- **Space** (who relates to whom) is handled by a graph. Each series is a
  node, the estimated graph says which nodes may send messages to which, and
  a graph attention layer lets each node update its summary using its
  neighbours' summaries.

In this study the nodes are the 30 series (CPI plus 29 predictors, D-026),
the edges are the ones the statistical screen estimated for the current fold,
and the question is whether letting neighbours inform the CPI forecast helps
beyond CPI's own history. That question is the primary hypothesis (PR-1.1),
and the five arms below isolate it.

### The pipeline

```mermaid
flowchart TD
    PANEL["Point-in-time panel at the origin<br/>30 nodes, 6 features each"] --> TCN
    TCN["Causal TCN, one set of weights for all nodes<br/>tcn.py: CausalTCN"] --> H0["h0: [B, T, N, 16]<br/>each node's own temporal summary"]
    GRAPH["Fold graph, edges cause to effect<br/>Arm 1: Granger-BH survivors"] --> RGAT
    H0 --> RGAT["Two relation-specific graph attention layers<br/>rgat.py: RGATStack"]
    RGAT --> H2["h2: [B, T, N, 16]<br/>summary after neighbours' messages"]
    H0 --> SKIP["Skip concatenation at the origin step<br/>ar_skip.py: skip_concat<br/>[h0 then h2], width 32 per node"]
    H2 --> SKIP
    SKIP --> G["Shared decoder g: 32 to 16 to 1<br/>last layer starts at zero<br/>decoder.py: MLPDecoder"]
    G --> SCALE["mu + s * g for the CPI entry"]
    LIN["Linear heads: AR terms and Food/Energy spreads<br/>jointly fitted by OLS on the fold"] --> SUM(("+"))
    SCALE --> SUM
    SUM --> OUT["Forecast of CPI inflation over the next h months"]
```

Walking through it, left to right and top to bottom:

1. **Inputs (node features).** For each node and month the encoder reads six
   features, in this order: `value`, `observed`, `sin_1`, `cos_1`, `sin_2`,
   `cos_2` (D-037; `tensors.py:49`). `value` is the node's transformed series
   standardised with mean and spread fitted on the fold's training rows only.
   A month not yet observed carries value 0 and `observed` 0, so nothing is
   forward-filled. The four sine and cosine terms encode the calendar month.
2. **Temporal encoder, h0.** The TCN applies causal dilated convolutions with
   kernel size 3 and a ReLU after each layer (`tcn.py:31`, `tcn.py:111`).
   Padding is on the left only, so the output at month t cannot see later
   months (`tcn.py:70-74`). One set of weights is shared across nodes
   (`tcn.py:109`). The dilation set depends on the horizon: (1, 2, 4) at
   h = 1, (1, 2, 4, 4) at h = 3, and (1, 2, 4, 8) at h = 6 and 12
   (`tcn.py:37-42`). With kernel 3, the receptive field is 1 + 2·sum of
   dilations, which is 15, 23, 31 and 31 months (arithmetic from
   `tcn.py:receptive_field`), inside the registered bands (PR-10.4,
   `tcn.py:45-50`). Hidden width is 16 by default (`tcn.py:32`, PR-11.1);
   tuning kept 16 in seven of the eight cells (see Training).
3. **Graph attention, h1 and h2.** There are two layers (`rgat.py:27`,
   PR-10.5). In each layer, a node's new state is a transform of its own
   previous state plus attention-weighted messages from the nodes with edges
   into it (`rgat.py:127-128`, D-051). Attention is normalised over a node's
   incoming edges, with one weight matrix and one attention vector pair per
   relation. Only relation 0 (macro to macro) has edges in V1, and the other
   two slots are reserved (D-051, `edges.py:31-33`). Edges are used as binary
   present/absent; the stored edge weights are not read (D-050). The layers
   run at every time step with the fold's fixed graph, and an edge is live
   only while both of its ends are present (D-052, `rgat.py:123`). There is
   an ELU nonlinearity between the layers and none after the second
   (`rgat.py:169`). The state after layer 1 is h1 and after layer 2 is h2.
4. **Skip concatenation (D-059, D-073).** The decoder reads both h0 and h2,
   concatenated with h0 first, at the origin step (`ar_skip.py:788-811`).
   Neither is detached or overwritten, so the node keeps its own temporal
   summary even if the graph adds nothing.
5. **Shared decoder g (D-061).** One small network, 32 inputs to 16 hidden
   units (ELU, dropout) to one output, is applied to every node
   (`decoder.py:30-45`). Its last layer is initialised to zero
   (`decoder.py:39-40`), so at the start of training g outputs 0 and the
   forecast is just the linear heads. The graph must earn any contribution
   during training (A-2, D-061). Target k is rescaled as
   `mu_k + s_k * g` using the training-window mean and spread
   (`decoder.py:100`).
6. **Linear heads (D-058, D-061, D-068, DU-006).** The CPI forecast adds
   explicit linear terms to g. The AR head uses CPI's own history: recent
   monthly changes (one, `d0`, at h = 1, 3 and 6 and three, `d0..d2`, at h =
   12 in the frozen profiles), cumulative changes (`c3`, `c6`, `c12` as the
   horizon requires), a volatility term (over 12 months at h = 1 and 3, over 6
   months at h = 6 and 12), and Fourier-2 (`ar_skip.py:204-214`, D-054,
   DU-005; `verification/6a-freeze/freeze.json`). The decomposition head adds
   two columns, Energy minus Core and Food minus Core spreads (DU-006). Both
   heads are fitted together by one OLS with an intercept on the fold's
   training rows and copied in as the starting weights, so at step 0 the
   forecast equals the joint OLS fit, and "g equal to zero" reproduces the
   linear benchmark (D-061; `decomposition.py:689`). They are added to the CPI
   entry only (`decoder.py:101-104`).

Fit membership and eligibility matter for what "training rows" means:
origins that lack thirteen consecutive months of CPI history are excluded from
the whole model's training, not just the AR fit (D-060, D-071). In the first
folds that leaves 96 to 108 rows at h = 6, as D-071 records.

### Training

Training is deliberately simple and short, because the sample is small.

- Optimiser: AdamW with learning rate 3e-3, weight decay 0.1 for the main
  weights, a lower decay of 0.01 for the linear heads, no decay on biases, and
  a head learning rate one tenth of the main rate (`training.py:21-25`,
  D-064). Dropout is 0.1. These are the starting values; the tuned ones are
  in the table below.
- Budget: 20 full-batch epochs by default (40 at h = 3 after tuning), with no
  early stopping and no validation carve-out inside a fold (`training.py:26`,
  PR-3.8, D-066). D-064 first set 300 epochs. D-066 replaced it after a
  synthetic fold of real size showed that 300 epochs let g fit noise, giving
  an out-of-sample error 1.52 times that of the nested OLS on pure-noise
  inputs, while 20 epochs gave 1.014.
- Tuned parameters: learning rate, hidden width (16 or 32), dropout and
  λ, on the 2000 to 2009 validation period (D-051, D-066, PR-11.1). The
  learning-rate grid must reach down to 3e-5, where g stays at zero and
  Arm 1 equals the AR benchmark, so tuning can choose "no graph benefit"
  itself (D-066).
- Scale of the problem: about 109 labels per fold at h = 6 against roughly
  4,200 to 5,000 shared parameters at width 16, a labels-to-parameters ratio
  of about 0.024 for the CPI-only case (PR-3.6, pre-registration Part B.3).
  This is why training stays short and the linear heads carry the baseline.

Tuning on the validation period selected these values, which every test run
uses (`verification/6a-freeze/freeze.json`, freeze
`abacus-6a-registered-20261125`):

| Horizon and case | Head: recent changes, volatility window | Learning rate | Epochs | Dropout | Width | λ |
|---|---|---|---|---|---|---|
| h = 1, `cpi_only` | 1, 12 months | 3e-3 | 20 | 0.1 | 16 | 0 |
| h = 1, `forecast_all` | 1, 12 months | 3e-3 | 20 | 0.1 | 16 | 0.5 |
| h = 3, `cpi_only` | 1, 12 months | 1e-3 | 40 | 0.3 | 16 | 0 |
| h = 3, `forecast_all` | 1, 12 months | 1e-3 | 40 | 0.3 | 16 | 0.2 |
| h = 6, `cpi_only` | 1, 6 months | 3e-3 | 20 | 0.1 | 16 | 0 |
| h = 6, `forecast_all` | 1, 6 months | 3e-3 | 20 | 0.1 | 16 | 0.5 |
| h = 12, `cpi_only` | 3, 6 months | 3e-4 | 20 | 0.3 | 16 | 0 |
| h = 12, `forecast_all` | 3, 6 months | 1e-3 | 20 | 0.1 | 32 | 0.5 |

### The two supervision cases (Hypothesis 2)

H2 is instantiated as a co-primary contrast between two training losses
(PR-1.2, PR-12.1, A-11). Both are run, both are reported, and neither is
designated primary in advance.

- **CPI-only** (λ = 0): the loss scores CPI forecasts only.
- **Forecast-all** (λ > 0): the loss adds the other nodes' own forecasts as
  auxiliary targets, each standardised by its training-window spread, with
  weight λ (base value 0.2; tuning selected 0.5 at h = 1, 6 and 12 and 0.2
  at h = 3; PR-12.2, PR-12.3, PR-11.1).

D-062 builds both from one loss function, a "mask-bit flip". With λ = 0, or a
single target, the loss scores the CPI column alone, and that case is
bit-identical to the forecast-all loss with every auxiliary mask off
(`loss.py:100-102`). The two cases therefore differ only in whether the
auxiliary labels are on. Each auxiliary label is the horizon-average change
in that series' adopted level representation, (r(t+h) − r(t))/h, with its own
fit mask (`src/abacus_core/model/aux_labels.py`, Task 6a.1.1). Both cases
have run at all four horizons (#238, #240).

### The five arms

All five arms use the same network code and the same training recipe. They
differ in which graph, if any, the R-GAT receives (A-7, PR-8.1).

```mermaid
flowchart LR
    subgraph shared["Same network, same recipe, same folds, same seeds"]
        direction TB
        A1["Arm 1: Granger-BH edges<br/>standard differencing"]
        A2["Arm 2: Granger-BH edges<br/>fractional differencing (A-6.3)"]
        A3["Arm 3: correlation edges<br/>count matched to Arm 1"]
        A4["Arm 4: rewired edges<br/>Arm 1's degree sequence"]
        A5["Arm 5: no graph<br/>R-GAT skipped, h2 set to zero"]
    end
    A1 --> RULE{"Credit relational structure only if<br/>Arm 1 beats Arm 4 and Arm 5<br/>(A-7, PR-8.3)"}
    A4 --> RULE
    A5 --> RULE
```

- Arm 1 is the primary hypothesis. Arm 2 repeats it with fractionally
  differenced series and its own independent BH pass (A-6.1, A-6.3). Arm 3
  isolates whether the Granger estimator is the bottleneck, with an edge count
  matched to Arm 1. Arm 4 asks whether estimated structure beats matched-density
  noise. Arm 5 asks whether any relational structure helps at all (A-7).
- **Arm 5 in code:** `STGNN(..., zero_graph=True)` skips the R-GAT and sets h2
  to zeros for every node, so the decoder sees `[h0, 0]`
  (`decoder.py:93-95`, D-061). It records no attention or embeddings, and
  nothing downstream reads Arm 5 attention (D-061).
- **Crediting rule:** the estimated graph is credited only if Arm 1 beats both
  Arm 4 and Arm 5 (A-7, PR-8.3). Beating only the benchmarks is not enough
  to claim the graph helps.
- A forecast from Arm 1 where the Granger screen finds nothing uses the
  nearest-neighbour fallback graph (A-6.1), which is a reason the power
  question in Part 1 matters to every arm.

### Walk-forward evaluation and point-in-time data

```mermaid
flowchart TD
    FOLD["One quarterly test fold<br/>120-month rolling training window<br/>purge and embargo applied (PR-3.1, 3.4, 3.5)"] --> EDGES["Estimate this fold's graphs<br/>from the training window only (A-6.1)"]
    EDGES --> TRAIN["Train each arm, each supervision case, each horizon<br/>5 seeds (seeding.py:12)"]
    TRAIN --> ORIGINS["Forecast the fold's 3 monthly origins<br/>each from data known at that origin"]
    ORIGINS --> ENS["Average the 5 seeds' predictions first,<br/>then score once (A-14, PR-15.4)"]
    ENS --> METRICS["MASE, ratio vs Atkeson-Ohanian,<br/>Giacomini-White tests (A-14, A-15)"]
```

- **Folds and cadence.** Models are re-estimated quarterly and forecast
  monthly: 64 quarterly test folds covering 192 monthly test origins over
  2010 to 2025 (PR-3.3, PR-3.9, pre-registration Part B.1). The window is 120
  months, rolling and fixed width (PR-3.1). Validation is 2000 to 2009 and the
  development sample is 1990 to 1999 (PR-3.9).
- **Separate training per arm.** The core run matrix is 2 supervision cases ×
  4 horizons × 5 graph arms × 5 seeds × 64 folds, which is 12,800 fits
  (pre-registration Part B.1). Each arm trains separately, on identical folds
  and with seeds 0 to 4 (`seeding.py:12`).
- **Seed averaging.** The headline metric averages the five seeds' predictions
  first and then computes the error once, with per-seed spread reported
  alongside (A-14, PR-15.4).
- **Point-in-time data.** An origin may use only what was published by that
  date. Training origins follow the same rule as test origins, each cut from
  the history known at that origin (D-044, PR-19.12). A publication-lag table
  fixes the last visible month for each series (PR-3.11). **Invariant 9**
  checks that at every origin the last non-missing reference month equals
  that frozen lag (PR-19.9); late releases appear as recorded shortfalls in
  the `invariant9` block of `config/frozen_series_config_v1.json`, not as a
  tolerance. A revision-prone series whose first vintage is later than the
  origin falls back to its oldest vintage and is flagged `vintage_proxy=True`
  (DU-001, PR-19.12). A node with no observed month in the window is absent
  for that sample (D-038).
- **No future leakage in the network.** An automated test replaces every input
  after step t with noise and requires the outputs up to t to be bit-identical
  (Invariant 2; D-045, D-052).

### Where the benchmarks fit

The ST-GNN is judged against a mandatory panel on identical folds, vintages
and target (A-13): the matched-horizon random walk, the Atkeson-Ohanian
12-month benchmark, a seasonal naive forecast, a gasoline-oil bridge
regression, SARIMA, and one XGBoost configuration over the full 30-node
lagged pool (`src/abacus_core/benchmarks/sarima_baseline.py`,
`src/abacus_core/benchmarks/xgboost_baseline.py`). XGBoost is the
operational bar because it is given every node's lags with no Granger
screening, which is why a graph-filtered XGBoost variant was dropped (A-13).
The success criterion is that the ST-GNN beats the full panel on
median-of-folds MASE at h = 6, with a Giacomini-White test significant at
10% (PR-1.5). Separately, D-066's "nested OLS" is the floor the network must
not fall below: when g stays at zero, the forecast is the AR benchmark.

### What this means for reading results

Two things can make Arm 1 look no better than Arm 5. The graph may carry no
useful signal, or the screen may be too weak to supply it, or the network may
be unable to exploit it with so few labels (D-034, D-066). The first reading is
the one the study wants to test. Part 1's options 1 and 2 are meant to let a
reader tell the readings apart; they do not remove the others.

## Part 3: Move the expensive data build out of the notebook

**Status: proposal for team discussion.** It would supersede D-033, so it needs
the team's sign-off (D-033's owner is Heera). It changes no pre-registered
rule, threshold or analysis choice: the same functions compute the same
values from the same frozen inputs; only where the results are kept changes.

### The problem

Every notebook run rebuilds the Arm 1 graph and its inputs from the two
derived-v5 CSVs and refits the benchmark panel, in one Python process. The
recorded Arm 1 test run (2026-11-25, one RTX 5090) took 6,412 s. Its per-cell
times show where that went (`verification/6a-arm1-oos/run/notebook.log` at
`438c4de`; shares are arithmetic and rounded):

| Cell | Seconds | Share |
|---|---|---|
| SARIMA benchmark (5.1.1) | 3,598 | 56% |
| ST-GNN fit matrix (6a.EXE), 2,560 fits | 866 | 14% |
| XGBoost benchmark (5.2.1), two cells | 695 | 11% |
| Synthetic acceptance checks (3.4.1) | 495 | 8% |
| Real Granger families (3.1.2) | 231 | 4% |
| Bridge benchmark (5.1.3) | 110 | 2% |
| All other cells | 417 | 7% |

The fits are fast: 2,560 of them took 743 s (`root/timing.json`), about 0.3 s
each. The cells before the fit matrix took 1,237 s, and the cells after it,
which are the SARIMA and XGBoost benchmarks, took 4,300 s (arithmetic). So
the GPU does wait on one CPU core for most of a run. The largest cost by far
is refitting the benchmarks, and the Granger build is a small part of it.
The Arms 4 and 5 run has the same shape: SARIMA 3,835 s of 7,323 s, Granger
275 s. The heavy CI tier, which executes the whole notebook, pays the same
costs on every run.

### Why it is built this way

D-033 keeps the edge cache in memory and rebuilds it on every run. It
rejected a persisted cache because "the computation is small, and a new data
folder would need gate and manifest work." The recorded run bears that out
for the graph: 860 pairs per (fold, h) (D-026), about 358,000 HAC-Wald
regressions over 104 folds and four horizons (arithmetic), take 231 s. D-092
has since moved the validation run's inputs out of the notebook:
`src/abacus_core/tuning/bundle.py` writes the as-of frames, the histories and
the Arm 1 graphs for the 40 validation folds as a manifest-checked bundle.
The test run has no such bundle, and the benchmark forecasts are refitted
every time. `docs/architecture.md` still describes the notebook as a thin
consumer of the derived CSVs, which is the design this proposal returns to.

### The proposal

Move each data-preparation step that meets all four of these rules into the
materialization harness, and save its output as a derived file with a
manifest, the same pattern as `data/derived-v5`:

1. **Deterministic.** The same inputs, config and code give byte-identical
   output.
2. **Frozen inputs only.** It reads the derived-v5 CSVs, the frozen series
   config and the pre-registered fold geometry, never a fitted model or a run
   setting (device, workers, seed).
3. **Leakage unchanged.** Each per-fold output is computed from that fold's
   training positions only, exactly as now.
4. **Checkable.** Its manifest records the input digests and the code digest,
   and `materialize --check` recomputes and compares it.

Candidates. On the recorded run the graph steps total under five minutes,
so the saving per run is modest; the gain is one checked copy that the
validation bundle (D-092), the test run and CI all read:

| Step | Saved output |
|---|---|
| As-of histories (Task 1.3.0) | per-fold as-of frames |
| Arm 1 conditional differencing (Task 3.1.1) | per-fold transformed panel |
| Granger HAC-Wald tests (Task 3.1.2) | per (fold, h) test table |
| BH FDR and EdgeSets (Task 3.1.3; the D-033 cache) | per (fold, h) EdgeSet and candidate family |
| Task 6a input frames | possibly, if the files stay a reasonable size |

The notebook keeps the audits (they then check the loaded files), the
model-stack demonstrations and every fit. `edge_cache_get` keeps its rule of
raising on a missing entry. The builders live in top-level `src/abacus_core`
modules so the code digest covers them (D-036 leaves the model subpackage
out of it), and the Granger loop runs in parallel inside the harness.

The benchmark cells are the larger saving and need a different rule. They do
not meet rule 1 today: SARIMA tuning picked different candidates on two hosts
with the same code and folds (#241). Until that is resolved, a later run
should read a recorded benchmark panel, as #242 does when it scores GATE-A,
instead of refitting it. A run that does so skips about 4,400 s of the
6,412 s (arithmetic: the SARIMA, XGBoost and bridge cells).

### What it would change for tuning

The hyperparameter search was sized in #213 (merged) and runs from the package
CLI, not the notebook. Its provider needs the as-of histories and the Arm 1
representation with publication dates as package inputs. D-092 supplies them
for validation: the notebook assembles the inputs once, writes them as a
manifest-checked bundle, and `run-validation --inputs <path>` loads it, so a
search pays the setup once. What remains is the same treatment for the 64 test
folds. On the recorded GPU run the cells before the fit matrix took 1,237 s.

### Invariant 9 moves with the as-of histories

Bonnie pointed out that the publication-lag rule (Invariant 9: the last
visible month of each series is the frozen lag `L_s` before the as-of date)
is enforced only on the notebook's path. The rule is implemented twice
today: in the notebook's Task 1.3.0 cells and again in
`scripts/task_1_3_0_frequency_dispatcher.py` (`truncate_to_lag`), with `L_s`
read from `publication_lag_months` in both Task 1.1.4a freeze scripts. The
package's as-of path has no lag field: `AlignmentPolicy` and `events_asof`
filter on `known_at` only, and `experiment_contracts.py` lists Invariant 9
as BLOCKED. (`ar_skip.py` and #213 do take a `lag_months` argument, for
other purposes.)

Moving the as-of histories into the harness should move the rule with them,
as one package function that replaces both copies rather than adding a
third. Could it reuse #209's `assert_publication_lags`, which already
honours the D-015 exceptions (PR-19.9)? The port would add two tests first:
a deliberate break (two synthetic series, `L_s = 2`, one value past the last
visible month must fail) and a check that a shortfall not listed in D-015
also fails.

### The Phase 3 graphs become a one-time build

D-031 builds all 416 final graphs twice in one run and requires identical
digests. `EDGES_DIGEST` is already pinned in the notebook (#201) and its
approval is open with Heera; what this proposal needs from that is the
owner's approval of the quarterly digest, not a new pin (D-031 never handles
a mismatch by re-pinning). With the edge files saved and checked against
their manifest, the build becomes one-time for every later run. The check
stays honest: `materialize --check` still recomputes the files (rule 4
above), and D-031's build-twice check moves into the harness with them.

### How it would land

As its own pull request, in this order: write a decision row superseding
D-033 that cites the per-cell timings above; extend the D-092 bundle builders
to the 64 test folds, with tests first (each saved file must equal the
in-notebook result, and a perturbed training row must fail
`materialize --check`); regenerate `data/derived-v5` into a fresh output root
and the notebook export in the project image; run `scripts/verify-local.sh`;
then time the notebook again on CI and on the GPU box.

### Open questions

- How large the saved 6a frames would be, and whether to keep them in the
  notebook but build them in parallel instead.
- How far the CSV quality gate should cover the new file types.

## Part 4: What the first results mean for these options

**Status: added 2026-11-26 for the Friday discussion.** The numbers below are
copied from #242 (GATE-A) and #240 (attribution). Nothing in this part changes
a rule.

### GATE-A at h = 6

#242 scores the recorded Arm 1 test run (#238) against the full benchmark
panel. Each pair has 185 of 192 origins paired. GATE-A fails in both cases.

| Benchmark | ST-GNN lower MASE | GW at 10% |
|---|---|---|
| Matched random walk | yes | inconclusive |
| Atkeson-Ohanian | yes | inconclusive |
| XGBoost | yes | inconclusive |
| Seasonal naive | no | inconclusive |
| Bridge | no | inconclusive |
| SARIMA | no | inconclusive |

`cpi_only` and `forecast_all` give the same verdict on every pair. That is
not yet a formal H2 contrast; #167 stays open for it.

### Arms 4 and 5 at h = 6

#240 compares Arm 1 with its rewired graph (Arm 4) and with no graph (Arm 5).
`adjusted_mase_delta` is control minus Arm 1, so a positive value would favour
the source graph. Every median delta is negative, and every pair fails.

| Case | Control | Median delta | GW |
|---|---|---|---|
| cpi_only | Arm 4 | -0.031 | win, p = 0.054 |
| cpi_only | Arm 5 | -0.013 | inconclusive, p = 0.77 |
| forecast_all | Arm 4 | -0.024 | inconclusive, p = 0.59 |
| forecast_all | Arm 5 | -0.017 | inconclusive, p = 0.70 |

The one GW win points the other way from its median delta, so that pair fails
too. Under A-7 and PR-8.3, relational structure gets no credit at h = 6 on
this run. The other horizons are in #240's `attribution/output.txt`.

### What the null says about Part 1

Part 1 argued that a null result cannot be read without knowing the test's
power. We now have that null, and the recorded runs show that more than one
reading fits it (Part 6 has the evidence):

1. The Granger graph carries no signal CPI can use at h = 6.
2. The screen was too weak to find a signal that is there. In one synthetic
   scenario, D-034 puts detection of a 0.4 coefficient at 22% under fixed-b
   at h = 6. That is not a real-data MDE.
3. The graph rarely reaches the target. CPI has no incoming edge in 37 of 64
   folds at h = 6, so Arm 1 and Arm 4 give the same forecast on 114 of 185
   origins (Part 6, findings 1 and 2).
4. The network could not use a signal either way. D-066 found the network
   recovered at most about 3% of a signal OLS turns into an 86% loss
   reduction, and on the real data it moves little from its OLS start
   (Part 6, finding 3).

Today the write-up cannot choose between them. Options 1 and 2 narrow the gap
on the second reading:

- **Option 2 (power analysis) first.** It needs no model fits, only the
  Phase 3 harness at the real sample sizes. It turns "no graph credit" into
  "no graph credit, and the screen could only have found edges of at least
  this size". Record it in DECISIONS before it runs. It was chosen after the
  null, so it is reported as exploratory.
- **Option 1 (DU-002) is already owed.** DU-002 says the sensitivity graphs
  and their model runs are built with the ablation block. The `p_F` column
  is stored for every pair, but no code path in the notebook builds the
  F-reference graphs or runs Arm 1 on them yet. That is new code plus one
  Arm 1 rerun (2,560 fits, about 12 minutes of fitting on one RTX 5090).
  D-034 put the false share of F-reference edges at 44 to 92% in simulation,
  so it is a sensitivity to report, not a better primary graph.
- **Options 3 to 5 stay exploratory.** Proposing them after seeing the null
  makes them post hoc by construction. None of options 1, 3 and 4 guarantees
  CPI an incoming edge, and option 3's star graph has no degree-preserving
  rewire to act as its control. Part 6 (E4) proposes a graph that reaches
  CPI in every fold, with a random control, reported outside the
  pre-registered bar.

### Diagnostics that reuse saved forecasts

A review of published practice (2026-11-26) suggests five more diagnostics.
All are new analyses chosen after the result was known, so each is labelled
exploratory, recorded in DECISIONS before it runs, and never used to change
GATE-A or the graph-credit rule. They are listed by value for the effort.

1. **Bound the null.** A non-significant GW test does not show the two
   forecasts are equally good (Lakens 2017, doi:10.1177/1948550617697177).
   An interval for the mean loss difference, with an equivalence or
   non-inferiority test against a margin fixed in advance, says which
   improvements the data rule out. It needs no fits, only the saved
   forecasts and realisations. The overlap at h > 1 needs a HAC or block
   calibration, and seeds are not independent observations. It concerns
   mean loss, not the gate's median-of-folds MASE.
2. **Encompassing and combination.** Test whether the ST-GNN forecast adds
   anything to each benchmark, even where it does not beat it, and score a
   fixed 50:50 combination. It needs no fits. A combination gain would not
   credit the Granger edges unless the same combination with the Arm 5
   forecast does worse. Computed since: an equal-weight mix of the six
   benchmarks beats every single model, and adding Arm 1 or Arm 5 changes it
   by the same amount (Part 6, finding 6).
3. **Report the graph diagnostics with the power analysis.** Option 2 should
   sit next to what the real screen produced: the fallback rate, isolate
   share and survivor counts per (fold, h) that D-032 already requires.
   Zero BH survivors trigger the correlation fallback, not an empty graph,
   so low power and fallback graphs have to be read together. Computed since
   on the D-109 branch: no fold used the fallback at h = 6, and CPI has no
   incoming edge in 37 of 64 folds (Part 6, finding 1).
4. **An oracle-graph run on D-066's synthetic data.** Train on the true
   graph, the screened graph and no graph, plus a linear oracle. That
   separates "the screen missed the signal" from "the network could not use
   it", which today's results cannot. About 15 fits per scenario and case.
   It diagnoses the pipeline and cannot overturn the real-data gate.
5. **Check attention faithfulness (later).** RQ3 reads attention as
   predictive precedence. Comparing attention with gradient attribution and
   permuting attention weights (Jain and Wallace 2019, arXiv:1902.10186)
   would test whether the weights matter at all. The fits save attention
   weights (`outputs.npz`) but not model weights, so this needs retraining.
   With no graph credit at h = 6, it ranks last.

Published results give context, not a benchmark. Medeiros et al. (2021,
doi:10.1080/07350015.2019.1637745) report random-forest RMSE ratios against
a random walk of about 0.71 at h = 3 and 6 on U.S. inflation, using training
windows of 360 months or more against our 120. Paranhos (arXiv:2104.03757)
finds a large LSTM no better than an AR model at h = 6. None of these uses
headline NSA CPI, a graph model or our benchmarks, so they make a null
plausible without showing it is typical. The longer windows in the
random-forest results are one more reason option 5 in Part 1 matters.

### Additional benchmarks

A second review (2026-11-26) suggested adding models to the benchmark panel.
None of them changes GATE-A, which is scored against the registered panel
only. They are listed here by how much each would tell us.

| Model | Status | What it would add | Recommendation |
|---|---|---|---|
| UC-SV (Stock and Watson 2007) | Already recommended, not mandatory (PR-14.4, #173); reported as supplementary | The standard inflation benchmark with a drifting trend and stochastic volatility | Build it. It is the only one already registered. Catch: Stock and Watson's model is quarterly and has no seasonal component, and our target is monthly NSA, so it needs a seasonal treatment fixed before it runs |
| Random forest | Not in the panel; needs a DECISIONS entry | A link to Medeiros et al., whose random-forest gains on U.S. inflation used training windows of 360 months or more | Only as the window test below. With our 120-month window it mostly repeats XGBoost on the same 30-node pool |
| Chronos-2 or TimesFM (pretrained) | Not in the panel; needs a DECISIONS entry | Whether outside pretraining helps when local data is scarce, zero-shot and without fine-tuning | Outside the study; see below. Their training corpora may include U.S. macro series from our test period. That has not been checked, so a result is a retrospective transfer benchmark, not a forecast that was possible at the time |
| Prophet | Not in the panel | Another trend-and-seasonality model | Outside the study; see below. SARIMA and seasonal naive already cover this |
| Time-LLM | Not in the panel | Whether language-model pretraining helps | Outside the study; see below. It needs adaptation training, and Tan et al. (NeurIPS 2024, arXiv:2406.16964) found that removing the language model often matched or beat the full model, Time-LLM included. A fair test would need that control too |

The most informative of these is not a new model but a window test: fit
XGBoost (or a random forest) on an expanding window next to the registered
120-month window. Medeiros et al. use fixed rolling windows of 360 months or
more, which our 1990 start cannot fill at the early test origins, so an
expanding window is the contrast we can run (Part 6, E6). If the tree models
only win with the long window, that points at training-data length (Part 1,
option 5) rather than at the graph. Any new benchmark uses the same origins,
vintages, publication lags and NSA target as the registered panel, picks its
settings on validation folds only, and is reported outside the pre-registered
bar.

Order of work, if the team agrees: registered items first (Arms 2 and 3,
DU-002, N-sensitivity, Holm, MCS), then UC-SV, then the window test.

**Proposed: the pretrained and LLM models go in a separate write-up, not the
study.** Comparing Chronos-2 or TimesFM, Time-LLM (with its no-LLM control)
and Prophet against our recorded forecasts is still interesting, but none of
them can count toward the pre-registered result, the pretrained ones cannot
be read as real-time forecasts, and the study's remaining time before GATE-F
(#176) is already committed. A separate write-up, such as a blog post after
submission, can score them against the forecasts already saved under
`verification/6a-arm1-oos/` on the same origins and the same NSA target,
without competing with registered work. It would need the team's agreement
before anything is published, because it reports the team's results.

### Adding features: what is already planned

`cpi_only` and `forecast_all` are the two supervision cases for H2, not two
feature stages: both use the same 30-node graph, and only the loss differs
(section D.3 of the pre-registration). The planned way to grow the graph is
the N-sensitivity arm (PR-13.6, #168): Arm 1 at N = 20 and N = 40, 1,280 fits
at h = 6. It is not run-only: the frozen config holds no N = 20 or N = 40
node list, a 30-series pool cannot supply N = 40, and the fits are not in
`RunSpec` yet (D-076, D-079). A series outside
the frozen candidate pool is a different treatment, not an ablation, so it
enters as exploratory work (Part 5).

### Questions for Friday

1. Does a failed GATE-A stop the ablation block, or does it run as planned?
   The Arms 4 and 5 run already exists either way.
2. Is H2 read from the matching verdicts, or do we run a formal contrast?
3. Do we adopt options 1 and 2, and who owns each?
4. Arms 2 and 3 have no code yet (#169, #172). With GATE-F (#176) in weeks
   10 to 11, which do we drop first if time runs out?

## Part 5: Public data for the gaps

**Status: inventory, for discussion.** The proposal planned some inputs we do
not have: WRDS (Compustat, Capital IQ) for corporate revenue, and several
series `config/macro_data_contract.json` lists under `excluded_inputs`. Most
of them have a free public source. Only WRDS was excluded for lack of
access. The contract's other reasons are unresolved vintages or release
archives, a backfilled history, no NSA route (A-12), or a feed FRED removed.

The table shows which gaps public data actually closes. Rows marked "to
check" were not confirmed for this document and need a check before anyone
relies on them.

| Gap | Public source | Closes the gap? |
|---|---|---|
| Corporate revenue (WRDS/Compustat) | SEC EDGAR XBRL `companyfacts` on data.sec.gov, free, no key, bulk `companyfacts.zip` rebuilt nightly. Already the source in `config/edgar_sources.json` | Mostly. XBRL was first required in 2009, so large retailers have it from 2009. Filing dates and accession numbers support as-filed selection. Pre-2009 quarters that appear in later filings are comparatives, not vintages. Earlier quarters can be rebuilt by hand from original filings and earnings releases (Walmart's May 2008 8-K has contemporaneous quarterly sales), but no complete free panel back to 1990 was found |
| SPF CPI expectations | Philadelphia Fed SPF data files: mean, median, dispersion and individual CPI forecasts, free | Access, yes. CPI forecasts start in 1981 Q3, and the Philadelphia Fed lists true release dates from 1990 Q2. The forecasts are of seasonally adjusted CPI, so A-12 status and the horizon mapping are open. `MICH` (U. Michigan) is already in the candidate table |
| ZORI and BLS new-tenant rents | BLS New Tenant Rent Index (quarterly, from 2005, one-quarter lag); Zillow ZORI CSV (from 2015) | No. BLS keeps dated releases only from November 2023, so there is no real-time history before then. Its April 2025 method change was applied to the whole history, and publication paused in April 2026. ZORI starts in 2015 and was launched in 2020, so its earlier values are backfill. Usable only as exploratory |
| NY Fed GSCPI | NY Fed CSV, free | No. The index starts in 1997, but its vintage columns start in 2022, so the earlier history is a backfill, the contract's own reason |
| ISM (removed from FRED) | Regional Fed manufacturing surveys, for example the Philadelphia Fed Business Outlook (prices paid, delivery times), free | Likely. Monthly from May 1968, with seasonally adjusted and unadjusted downloads and original-release PDFs back to 1968. A regional survey, not a drop-in for ISM; it is a new candidate |
| Wilshire (removed from FRED) | Kenneth French data library, US market return, monthly, free | Partly. Monthly from 1926, but archived cuts start only in 2005, once a year, and the market-return definition was revised in 2012. Returns, not index levels. A new candidate, not a drop-in |
| Gold and S&P GSCI (withdrawn from FRED, V-5) | World Bank commodity price data ("Pink Sheet") | Likely. Monthly prices from January 1960. Not an exact replacement for GSCI, and the gold definition changed in June 2025. A complete first-release archive is not established |
| Card, scanner, visits, search, satellite | Google Trends; Opportunity Insights tracker (2020 on) | No. Google Trends starts in 2004 and is sampled and normalised per request, with no first-release archive; the tracker starts in 2020. The contract also excludes new alternative data from the macro subset |

- **The corporate wave is not blocked on WRDS.** EDGAR covers it from 2009,
  and the config already points at it. The open items are the team's CIK
  set, and the concept, duration and release-date qualification in
  `config/edgar_sources.json`. Roughly 17 years, about 70 quarters per
  retailer, is short, so the corporate wave would need its own power
  argument.
- **Adding a series to the CPI wave is a deviation.** The 30-node set is
  frozen (A-8, PR-13.3). Any series above would enter as V2 or exploratory
  work, never as a change to Arm 1.

## Part 6: Exploration after the null result

**Status: added 2026-11-27 for discussion.** This part collects what the
recorded runs show about the null result, and proposes exploratory work for a
section that follows the registered result in the report. Nothing here changes
a rule, GATE-A or the graph-credit verdict. Every analysis below was chosen
after the test results were known, so it is post hoc and is reported outside
the pre-registered bar.

Three independent reviews of the recorded runs (2026-11-27) were merged into
this part, and their claims were then checked a second time against the files
and the papers. Evidence comes from recorded files at fixed commits: the Arm 1
run, the Arms 4 and 5 run and the validation run at `438c4de` (#240), and the
graph diagnostics at `49fa6c9` (branch `verify/oos-graph-diagnostics`, D-109
on that branch, no PR yet). A number marked "arithmetic" was recomputed from
those files for this document, by two scripts written separately that agree.
These numbers are descriptive. No model was fitted and no significance test
was run. For the literature, "abstract" means only the abstract was read.

### What the recorded runs show

#### 1. CPI usually has no incoming edge

The model forecasts CPI. A series can only send its representation to the CPI
forecast through a graph edge that points into CPI. The table counts, per
horizon, the test folds by the number of edges into CPI
(`verification/graph-diagnostics/offline/structure.csv` and `rollup.csv` at
`49fa6c9`; shares are arithmetic).

| h | No edge into CPI | Exactly one | Two or more | Median edges in the graph | Folds on the fallback graph |
|---|---|---|---|---|---|
| 1 | 27% | 9% | 64% | 71 | 0 of 64 |
| 3 | 38% | 8% | 55% | 82 | 0 of 64 |
| 6 | 58% (37 of 64) | 25% (16) | 17% (11) | 42 | 0 of 64 |
| 12 | 77% | 11% | 13% | 18.5 | 1 of 64 |

So the graph is not empty and the correlation fallback is not the explanation.
The graph has edges between predictors, and most of the time none of them
reaches the target. At h = 6 this changes over the test period: CPI has no
incoming edge in 33 of 40 folds in 2010 to 2019, in 4 of 12 in 2020 to 2022,
and in 0 of 12 in 2023 to 2025 (arithmetic, grouped by origin year after the
fact). In the last period Case-Shiller house prices (`CSUSHPINSA`) point into
CPI in 12 of 12 folds and M2 (`M2NS`) in 6 of 12.

#### 2. Where CPI has no incoming edge, Arm 1 and Arm 4 give the same forecast

Arm 4 rewires Arm 1's graph and keeps every node's degree (PR-8.1). If CPI has
no incoming edge in Arm 1, it has none in Arm 4. Under `cpi_only` the two arms
then produce the same number.

| h | Scored origins | Arm 1 and Arm 4 forecasts exactly equal, `cpi_only` | Same, `forecast_all` |
|---|---|---|---|
| 1 | 189 | 54 | 0 |
| 3 | 188 | 72 | 0 |
| 6 | 185 | 114 (62%) | 0 |
| 12 | 179 | 144 | 27 |

Source: `root/ensemble.csv` in `verification/6a-arm1-oos/` and
`verification/6a-arm45-oos/` at `438c4de`; counts are arithmetic. At h = 6,
111 of the 114 ties are origins where CPI has no incoming edge. Under
`forecast_all` the forecasts are not identical, because the other 29 targets
train the shared weights, but on those same origins they differ by 0.006
points on average against 0.119 elsewhere (arithmetic).

The registered comparison still uses all 185 origins and its verdict stands.
What this adds is that the Arm 1 against Arm 4 contrast at h = 6 could only
ever show a difference on 71 of them.

#### 3. The network adds little to its linear starting point

The linear heads are fitted by OLS first, and the network starts as exactly
that fit (D-061; `decoder.py:39-40` zeroes the last layer). On the validation
folds, the selected model's pooled squared error is this much below the best
head-only fit (`verification/6a-validation-run/selection/selection.json` at
`438c4de`, candidates `H-A*` against the selected candidate; percentages are
arithmetic):

| h | Head only | Selected, `cpi_only` | Reduction | Reduction, `forecast_all` |
|---|---|---|---|---|
| 1 | 25.0217 | 24.5151 | 2.0% | 2.0% |
| 3 | 13.7381 | 13.7337 | 0.03% | 0.05% |
| 6 | 6.3469 | 6.3126 | 0.5% | 1.0% |
| 12 | 2.6907 | 2.6905 | 0.007% | 0.2% |

The test forecasts tell the same story (`cpi_only`, arithmetic from
`root/ensemble.csv` and the per-fit `forecasts.json`):

| Quantity, in annualised percentage points | h = 1 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|
| Mean absolute difference, Arm 1 against Arm 5 | 0.230 | 0.016 | 0.067 | 0.000 |
| Mean spread across the five seeds (standard deviation) | 0.239 | 0.025 | 0.122 | 0.000 |
| Mean absolute difference, Arm 1 against SARIMA | 1.835 | 1.627 | 1.068 | 1.217 |
| Median fall in training loss over the epoch budget | 7.0% | 0.4% | 4.3% | 0.0% |

Removing the graph moves the forecast by no more than changing the random seed
does. D-109's diagnostics agree: at h = 6 the gap between Arm 1 and Arm 4 is
below the seed spread in 59 of 64 folds (`model_use.csv`, column
`inert_vs_noise_arm4`). This matches what D-066 found on synthetic data before
the run. It does not show that the network equals the OLS head, only that
training moves it very little.

#### 4. Attention is close to an equal split

Attention weights can only rank neighbours where a node has at least two. At h
= 6 that is 11 of 64 folds for CPI. In those folds the normalised entropy of
CPI's attention is 0.998 in the first graph layer and 1.000 in the second,
where 1 means every neighbour gets the same weight (`explanation_splits.csv`
at `49fa6c9`, seed 0, medians). The largest weight is 1.08 times an equal
share at the median, and the five seeds agree on the top neighbour 73% of the
time (arithmetic from `outputs.npz`). RQ3 therefore has almost nothing to rank
at h = 6.

#### 5. The metrics disagree, and the 2020 to 2022 surge dominates squared error

At h = 6, `cpi_only`, 185 scored origins (arithmetic from the recorded panels;
the MASE column agrees with the deltas in #240):

| Model | Median-of-folds MASE | Pooled RMSE |
|---|---|---|
| Arm 1 | 0.449 | 3.140 |
| Arm 4 | 0.419 | 3.153 |
| Arm 5 | 0.437 | 3.143 |
| Bridge | 0.392 | 3.199 |
| Seasonal naive | 0.413 | 2.513 |
| SARIMA | 0.415 | 2.535 |
| XGBoost | 0.454 | 2.774 |
| Atkeson-Ohanian | 0.475 | 2.461 |
| Matched random walk | 0.714 | 3.171 |

Arm 1 has a lower median MASE than Atkeson-Ohanian and an RMSE 28% higher. The
gate uses the first and the GW test uses squared error, so the report should
show both and say which each test reads. The RMSE gap comes from one period:

| Model, RMSE at h = 6 | 2010 to 2019 (120 origins) | 2020 to 2022 (36) | 2023 to 2025 (29) |
|---|---|---|---|
| Arm 1 | 1.79 | 6.12 | 1.78 |
| Arm 5 | 1.79 | 6.14 | 1.71 |
| Bridge | 1.82 | 6.26 | 1.70 |
| SARIMA | 1.68 | 4.65 | 1.57 |
| XGBoost | 1.96 | 5.03 | 1.30 |
| Atkeson-Ohanian | 1.99 | 4.01 | 1.51 |

Arm 1's mean error is +0.87 points in 2010 to 2019 and -3.89 in 2020 to 2022.
The cause is not established. These splits are by origin year, were chosen
after the fact, and do not replace the registered strata.

#### 6. An equal-weight mix of the six benchmarks beats every single model, and adding Arm 1 does not help

This is diagnostic 2 above, now computed (arithmetic, no fits; mean absolute
error in points).

| Forecast | h = 6 | h = 12 |
|---|---|---|
| Best single benchmark, picked after the fact | 1.784 | 1.509 |
| Six benchmarks, equal weights | 1.495 | 1.187 |
| Six benchmarks plus Arm 1 | 1.516 | 1.229 |
| Six benchmarks plus Arm 5 | 1.517 | 1.229 |

Arm 1's errors move with SARIMA's (correlation 0.89 at h = 6), so it brings
little that the panel lacks. Swapping Arm 1 for Arm 5 changes nothing, so the
combination gives the graph no credit. Equal weights were not chosen on the
test data, but the decision to compute this was made after seeing it.

#### 7. The graph changes from fold to fold

Consecutive folds share most of their 120 months, yet the edge sets overlap
only partly (arithmetic from `outputs.npz`; overlap is the Jaccard index,
shared edges over all edges in either fold).

| | h = 1 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|
| Median overlap between consecutive folds | 0.80 | 0.77 | 0.73 | 0.63 |
| Distinct edges ever used, of 860 | 268 | 456 | 339 | 247 |
| Edges present in at least half the folds | 44 | 46 | 17 | 5 |

CPI's most frequent parents at h = 1 are retail sales (44% of folds), natural
gas (41%), non-fuel commodities (31%) and import prices (25%). At h = 6 they
are Case-Shiller (22%), M2 (11%), the federal funds rate (9%) and import
prices (9%). Gasoline (`GASREGW`), the input the bridge benchmark is built on,
points into CPI in 3% of folds at h = 1, 2% at h = 6, and never at h = 3 or
12.

#### 8. Most of a run's time is the SARIMA benchmark, not the Granger build

From the per-cell times in `verification/6a-arm1-oos/run/notebook.log` (the
Arm 1 run, 6,412 s in total):

| Cell | Seconds | Share |
|---|---|---|
| SARIMA benchmark | 3,598 | 56% |
| ST-GNN fits (743 s of fitting for 2,560 fits) | 866 | 14% |
| XGBoost benchmark, two cells | 695 | 11% |
| Synthetic acceptance checks | 495 | 8% |
| Real Granger families | 231 | 4% |
| Bridge benchmark | 110 | 2% |

The Arms 4 and 5 run has the same shape: SARIMA 3,835 s of 7,323 s, Granger
275 s. A re-run that reads the recorded benchmark panels, as #242 already does
for scoring, skips the benchmark cells and should take roughly 35 minutes
(arithmetic from the log, not a measured run). A fit costs about 0.2 to 0.3 s
on the recorded hardware.

### How to read these findings

Four separate things could each produce this null, and the recorded runs
cannot yet tell them apart:

1. **Coverage.** The screen rarely gives CPI a parent, so the graph arms
   cannot differ where it matters (findings 1 and 2).
2. **Learning.** The network barely moves from its OLS start, with or without
   a graph (finding 3, D-066).
3. **Sample.** About 109 overlapping training rows at h = 6 limit both the
   screen and the network (Part 1).
4. **Shocks.** One period carries most of the squared error, for every model
   that extrapolates recent dynamics (finding 5).

None of these is shown to be the cause. Each proposal below tests one of them
and holds the others fixed. Changing several at once and seeing an improvement
would not say which change mattered.

### Proposals

Each proposal names the problem, the change, why the change addresses the
problem, the evidence, and the result that would settle it.

#### E1. Report the anatomy of the null (no new fits)

- **Problem.** "GATE-A failed and the graph got no credit" hides the findings
  above. A reader cannot tell a graph that was tested and lost from a graph
  that never reached the target.
- **Change.** Put the tables above in the report next to the registered
  verdict. Add an interval for the mean loss difference with an equivalence
  margin fixed in advance (diagnostic 1), and the combination table. For Arm 1
  against Arm 4, give the interval twice: over all 185 origins and over the 71
  where the two forecasts differ. The 114 exact ties (finding 2) shrink both
  the mean difference and its interval, which makes equivalence easier to
  claim than the comparison supports.
- **Why it helps.** It states what the comparison could and could not have
  detected, which is what a null result needs in order to be informative.
- **Evidence.** Findings 1 to 6. A non-significant test is not evidence of no
  difference (Lakens 2017, doi:10.1177/1948550617697177).
- **Settled when.** The counts, scoring sets and metrics agree across the
  tables. Seeds are not independent samples, so any interval resamples blocks
  of time.

#### E2. A linear test of whether the screen picks useful predictors (CPU only)

- **Problem.** Nothing yet separates "the selected neighbours carry no usable
  information" from "the network cannot use it".
- **Change.** Build one point-in-time table of predictors per fold and fit,
  with the same lags and scaling: the current OLS head; the same head with a
  ridge penalty (ridge shrinks coefficients toward zero); ridge on all 29
  predictors; ridge on CPI's Granger parents only; and ridge on random
  predictor sets of the same size. Choose the penalty on validation folds in
  time order.
- **Why it helps.** Ridge has no optimisation problem and no graph layers. If
  Granger parents beat random sets of the same size here, the screen finds
  signal and the network is the weak link. If they do not, a different network
  on the same graph is unlikely to help.
- **Evidence.** Finding 3. Ridge on CPI item series beat an AR model at six
  months for UK inflation, and the AR model was hard to beat with other models
  (Joseph et al. 2024, doi:10.1016/j.ijforecast.2024.01.001; abstract of the
  working-paper version). Targeted predictor selection before a forecast
  regression is Bai and Ng (2008, doi:10.1016/j.jeconom.2008.08.010; record
  checked, paper not read).
- **Settled when.** Selected predictors beat matched random sets and the full
  pool on validation, or do not. A null here weakens the linear case only.
- **Cost.** 64 fold fits per variant, seconds each. A same-season inflation
  term can be added to the shrunk head as a separate variant; its value must
  have been published at the origin.

#### E3. A control that keeps the graph layers but removes the edges, and a synthetic check

- **Problem.** Arm 5 sets the whole graph representation to zero
  (`decoder.py:99-101`). That removes the messages from neighbours and also
  each layer's own transform of the node (`rgat.py:89`, `:128`). A difference
  between Arm 1 and Arm 5 therefore cannot be assigned to the edges.
- **Change.** Add a "root-only" condition: the graph layers run with no edges,
  so only the node's own transform is active. Record the OLS forecast, the
  head after training, and the network's correction separately for each fit.
  Run diagnostic 4 above (true graph, screened graph, rewired graph,
  root-only, no graph, linear oracle) on synthetic data with a known signal,
  in a linear and a non-linear version.
- **Why it helps.** Root-only against Arm 1 isolates the edges. The synthetic
  run says whether this network, at this sample size and epoch budget, can use
  a signal that is known to be there.
- **Evidence.** Finding 3. D-066: across 172 runs, every setting that moved
  the network fitted noise, at 1.3 to 1.75 times the nested OLS loss.
- **Settled when.** If the linear oracle recovers the signal and the network
  with the true graph does not, fix learning before touching the real graph.
  If the network recovers it with the true graph but not the screened one, the
  screen is the problem.
- **Cost.** One condition at h = 6 is 64 folds x 5 seeds x 2 cases = 640 fits,
  about 3 minutes of fitting (arithmetic). The synthetic runs are about 15
  fits per scenario and case.

#### E4. Re-run Arm 1 at h = 6 with a graph that reaches CPI

- **Problem.** Finding 1. Options 1, 3 and 4 in Part 1 do not fix it by
  construction: none of them guarantees CPI a parent. DU-002's F-reference
  graph adds edges, but D-034 put the false share of such edges at 44 to 92%
  in simulation.
- **Change.** Give every node its k strongest incoming candidates, ranked by
  the test statistic already stored for each pair, with k = 2 or 3 fixed on
  validation. Compare three conditions under the frozen h = 6 recipe: this
  top-k graph, a random graph with the same k incoming edges per node, and
  root-only (E3).
- **Why it helps.** Every node, CPI included, has neighbours in every fold, so
  the graph arms can differ on all 185 origins and attention has something to
  rank. Top-k against random-k then tests whether the ranking carries
  information. Routes between predictors stay, which a star graph into CPI
  (option 3) would remove, and a star has no degree-preserving rewire to serve
  as its control.
- **Evidence.** Findings 1, 2 and 4. Top-k incoming edges per node is the
  sparsification used by MTGNN (arXiv:2005.11650), tested mostly on panels of
  hundreds of series with thousands of time steps, so it is a precedent for
  the construction and not for this sample size. On a 51-state monthly
  unemployment panel, randomised graphs did as well as domain graphs, which
  the authors put down to one national factor explaining 93% of the variance
  (Maru et al., arXiv:2610.34611, preprint). On their traffic and electricity
  data random graphs did worse. That is a warning that top-k may tie random-k
  here, which would itself be a finding. A study built around these controls
  found that the answer depends on the model (Zügner et al., arXiv:2109.04979,
  Tables 2 and 3; full text read). Giving MTGNN a random graph changed its
  error at horizon 12 by −0.03% and +0.02% on two traffic-sensor panels and
  +2.99% on exchange rates. Removing its graph changed it by +0.61% and +0.51%
  on the sensor panels, −15.75% on exchange rates and −23.51% on a third
  traffic panel, and its learned graphs were uncorrelated across seeds (−0.001
  and 0.000). A second model, GTS, lost 22.20% and 18.93% on the sensor panels
  without its graph. The smallest panel there has 7,588 time steps. The
  closest design to ours is linear. Nason and Palasciano (arXiv:2505.04423,
  preprint; full text read) forecast UK CPI from 114 item series on a
  150-month window, with network autoregressions on sparse random graphs,
  keeping each month the graphs that forecast best over the previous 30
  months. At h = 6 their RMSE relative to an averaged AR model runs from 0.83
  to 1.03 across model classes (Table 4). The best graphs give CPI three or
  four neighbours, and dense graphs do poorly, which is consistent with a
  small k.
- **Settled when.** Top-k beats both random-k and root-only, or it does not.
  Average over a fixed number of random draws set in advance; never report the
  best draw. The graph is a ranking, with no false-discovery guarantee, and
  the report must say so.
- **Cost.** 640 fits per condition and per random draw. Three conditions with
  one draw are 1,920 fits, about 10 minutes of fitting plus setup
  (arithmetic).

#### E5. Compare aggregation rules (only if E4 shows a graph effect)

- **Problem.** Finding 4. The attention score in `rgat.py:114` adds a source
  term and a destination term. With that form the ranking of a node's
  neighbours cannot depend on the node (Brody, Alon and Yahav,
  arXiv:2105.14491).
- **Change.** On the same graph and settings, compare a plain average over
  neighbours, the current attention, and GATv2, which reorders the computation
  to remove that limit.
- **Why it helps.** The plain average tests whether learned weights do
  anything. GATv2 tests the specific limit.
- **Evidence.** Finding 4. The GATv2 paper has no time-series benchmark, and
  GATv2 matches the current layer's parameter count only in its tied-weight
  form, so report the counts.
- **Settled when.** GATv2 improves the forecast against both the plain average
  and root-only. Lower entropy alone is not a result.

#### E6. More history against the 120-month window

- **Problem.** Option 5 in Part 1. About 109 rows is a small sample, but older
  data may describe a different economy.
- **Change.** Compare the rolling 120-month window with an expanding window
  from the first admissible month, on ridge (E2) and XGBoost first. Score a
  third forecast as well: a fixed average of the rolling and the expanding
  forecast, which needs no extra fits. Carry it to the network only if those
  gain.
- **Why it helps.** It answers the sample question with models that cost
  seconds, before spending GPU time on it.
- **Evidence.** Medeiros et al. (2021, doi:10.1080/07350015.2019.1637745;
  working-paper version read) use fixed rolling windows of 360 and 492 months,
  and their random forest's RMSE is 0.71 of the random walk's at h = 3 and 6.
  Against their AR benchmark the gain at h = 3 is about 11%. Our data start in
  1990, so a 360-month window cannot be filled at the early test origins;
  rolling 120 against expanding is the contrast we can run. Combining the two
  is an established alternative to choosing one. Clark and McCracken (2009,
  doi:10.1111/j.1468-2354.2009.00533.x; working-paper version read) combine an
  expanding-window forecast with a fixed-window rolling one, 120 months in
  their five monthly US applications. For the change in CPI inflation over
  1985 to 2006, the MSE relative to the expanding window is 0.995 for the
  rolling window and 0.964 for the combination, and that combination is below
  1 in all six of their applications (their Table 4). Pesaran and Timmermann
  (2007, doi:10.1016/j.jeconom.2006.03.010; abstract of the working-paper
  version) propose pooling forecasts across window lengths and support it with
  simulations.
- **Settled when.** Errors are shown for the three periods in finding 5 with
  the original MASE scale kept, so a change of scale is not read as a gain.
  Weighting or dropping the 2020 to 2022 rows is a separate question: Lenza
  and Primiceri (NBER w27771) find that dropping pandemic observations is
  acceptable for estimating parameters and understates uncertainty for
  forecasting.

#### E7. One non-linear comparator that needs no training

- **Problem.** A null for this network and for XGBoost does not cover every
  non-linear use of the same 30 series.
- **Change.** Run TabPFN on the exact lag table, folds and availability rules
  XGBoost already uses. TabPFN is a model pretrained on synthetic tables that
  predicts from a small training set without fitting weights (Hollmann et al.
  2025, Nature 637, 319-326). Pin the file
  `tabpfn-v2.5-regressor-v2.5_default.ckpt`.
- **Why it helps.** It is built for samples of this size, and this checkpoint
  has seen no real data, so it cannot have seen our test period. That is the
  objection that moved Chronos-2 and TimesFM out of the study in Part 4.
- **Evidence.** The model card (huggingface.co/Prior-Labs/tabpfn_2_5, read
  2026-11-27) states that the default regressor checkpoint is trained on
  synthetic data only. The default classifier checkpoint and the "Real-TabPFN"
  variant are trained further on real data, so the file must be named. The
  weights are under a non-commercial licence that permits academic research.
  Use the plain regressor, not TabPFN-TS, which builds calendar features and
  no lags (arXiv:2501.02945).
- **Settled when.** It beats XGBoost and the E2 ridge on the same information,
  or not. It never enters GATE-A.
- **Alternative.** A small TSMixer trained from scratch (arXiv:2303.06053),
  with and without mixing across series, tests cross-series information
  without a graph. None of the papers behind the architectures in the table
  below reports results near 100 training rows; the smallest dataset in any of
  them has 966 time steps.

#### E8. UC-SV with a seasonal term

Already recommended (PR-14.4, #173; Part 4). One addition: Stock and Watson's
model (2007, JMCB 39(s1), 3-33) is fitted to quarterly data and has no
seasonal component, so the seasonal treatment for monthly NSA CPI is ours to
specify, before it runs. Use filtered states at each origin, never smoothed
ones.

#### Architectures considered and not proposed now

| Candidate | What it would test | Why not now |
|---|---|---|
| Learned adjacency: MTGNN, Graph WaveNet (arXiv:1906.00121) | A graph learned with the forecast instead of screened | Adds free parameters to a model that validation already shrinks to its linear start. Run only after E3 shows the network can learn a known graph. MTGNN's learned graphs were uncorrelated across seeds in Zügner et al. (arXiv:2109.04979, Table 3) |
| Node embeddings (AGCRN, arXiv:2007.02842); RevIN (Kim et al., ICLR 2022) | Series-specific behaviour in the shared TCN, which has no node identity (`tcn.py:109-112`) | A reasonable small change, one at a time, after E3 |
| iTransformer (arXiv:2310.06625), TiDE (arXiv:2304.08424), DLinear (arXiv:2205.13504) | Cross-series or linear decomposition without a graph | Same slot as TSMixer in E7; no small-sample evidence. DLinear is equivalent to an unconstrained linear regression, and closed-form least squares beat the gradient-trained linear models in 23 of 32 settings (Toner and Darlow, arXiv:2403.14587), so E2 covers it. On FRED-MD (107 monthly series, horizon 12), AutoARIMA scores 0.473 MASE against 0.713 for DLinear, 0.745 for PatchTST and 0.929 for TFT (Ansari et al., arXiv:2403.07815, Table 10) |
| N-HiTS (arXiv:2201.12886), NBEATSx (arXiv:2104.05522) | Trend and seasonal bases | NBEATSx's exogenous stack needs covariates over the forecast horizon, which we do not have |
| Neural Granger causality (Tank et al., arXiv:1802.05842); lag-structured VAR (arXiv:1412.5250) | Non-linear or joint selection of predictors | Heavier than E2 and E4; the smallest simulated sample in Tank et al. is 250 |
| Full conditional-independence screens such as PCMCI (Runge et al., arXiv:1702.07007) | Edges conditional on all other series | At 150 observations the full test's detection rate falls from about 80% with 5 variables to 40% with 20 |
| Chronos-2, TimesFM, Time-LLM | Outside pretraining | Separate write-up (Part 4). Three of six pretrained models in Carriero et al. (arXiv:2407.00890) were trained on data containing much of FRED-MD, and only three of six beat an AR model there |
| CPI components as nodes, on the BLS aggregation tree | Information below the headline index | A new dataset and a new study. Disaggregates have helped elsewhere (Hendry and Hubrich 2011, doi:10.1198/jbes.2009.07112; abstract). In the UK study cited under E4, using the CPI tree itself as the graph made the neighbour sums redundant with CPI and estimation unstable (arXiv:2505.04423, section 4.1) |

### Order of work and cost

Registered work is still owed: Arms 2 and 3 (#169, #172), DU-002,
N-sensitivity (#168), the H2 contrast (#167), Holm, MCS and UC-SV (#173). The
steps below are listed in dependency order.

| Step | Work | New fits | Depends on |
|---|---|---|---|
| 0 | E1: tables, interval and margin, combinations | None | Merging the D-109 diagnostics |
| 1 | E2: linear test | 64 CPU fits per variant | A point-in-time predictor table; `tuning/bundle.py` (D-092) already writes one for the 40 validation folds |
| 2 | E3: root-only and synthetic check | 640 at h = 6, plus about 15 per synthetic scenario and case | A small decoder change |
| 3 | E4: top-k, random-k, root-only at h = 6 | 640 per condition and draw | A top-k graph builder; step 2 |
| 4 | E5 if step 3 shows a graph effect; E6, E7 and E8 as time allows | 640 per neural condition; the rest is CPU | Steps 1 to 3 |

Which of these steps go in the report, and in what order against the
registered work still owed, is for the team to decide (question 1 below).
Steps 0 and 1 need no GPU. Steps 2 to 4 each need new neural fits.

Rules for all of it:

- The registered tables, gate and credit rule are reported first and
  unchanged.
- Each exploratory analysis is recorded in DECISIONS before it runs. That
  records the plan; it does not make the analysis prospective, because the
  2010 to 2025 results are already known.
- Settings are chosen on the 2000 to 2009 validation folds only. Those folds
  have now been used many times, so every candidate tried is listed.
- A changed recipe gets its own matched controls. The saved Arm 4 and Arm 5
  forecasts are controls for the frozen recipe only.
- Same target, origins, vintages and publication lags as the registered panel.
  Read the recorded benchmark panels instead of refitting them, because SARIMA
  tuning picked different candidates on two hosts (#241).

### Questions for the team

1. Which of steps 0 to 4 go in the report, and which wait until the
   registered work still owed is done?
2. For E4, is k = 2 or 3 with a fixed number of random draws acceptable, given
   that a top-k graph carries no false-discovery guarantee and RQ3's wording
   would have to say "ranking"?
3. E7: TabPFN first, or a small TSMixer?
4. Who opens the PR for the D-109 graph diagnostics, so the tables in findings
   1 to 4 have a home on `main`?
5. N-sensitivity needs node lists and code, and N = 40 needs series outside
   the frozen pool. Do we redefine it, run N = 20 only, or record it as not
   run?

## Where to look next

- `docs/DECISIONS.md`: D-023 to D-035 for the Granger test, D-037 to D-074
  for the model.
- `docs/preregistration.md`: A-2, A-6, A-7, A-11, A-13, A-14 and the PR-n.m
  tables.
- `docs/architecture.md` and `docs/module-reference.md`: how the modules fit
  together and their public APIs.
- `src/abacus_core/model/`: `tcn.py`, `rgat.py`, `decoder.py`, `loss.py`,
  `training.py`, `ar_skip.py`, `decomposition.py`.
