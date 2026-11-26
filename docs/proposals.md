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
Arms 3 and 4 are matched to Arm 1's edge count and degree sequence (A-7,
PR-8.1), so a sparse Arm 1 makes all three graph arms sparse together.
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
   `tcn.py:45-50`). Hidden width is 16 (`tcn.py:32`, PR-11.1).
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
   monthly changes `d0..d2`, cumulative changes (`c3`, `c6`, `c12` as the
   horizon requires), a 12-month volatility term `sd12`, and Fourier-2
   (`ar_skip.py:204-214`, D-054, DU-005). The decomposition head adds two
   columns, Energy minus Core and Food minus Core spreads (DU-006). Both
   heads are fitted together by one OLS with an intercept on the fold's
   training rows and copied in as the starting weights, so at step 0 the
   forecast equals the joint OLS fit, and "g equal to zero" reproduces the
   linear benchmark (D-061; `decomposition.py:689`). They are added to the
   CPI entry only (`decoder.py:101-104`).

Fit membership and eligibility matter for what "training rows" means:
origins that lack thirteen consecutive months of CPI history are excluded from
the whole model's training, not just the AR fit (D-060, D-071). In the first
folds that leaves 96 to 108 rows at h = 6, as D-071 records.

### Training

Training is deliberately simple and short, because the sample is small.

- Optimiser: AdamW with learning rate 3e-3, weight decay 0.1 for the main
  weights, a lower decay of 0.01 for the linear heads, no decay on biases, and
  a head learning rate one tenth of the main rate (`training.py:21-25`,
  D-064). Dropout is 0.1.
- Budget: 20 full-batch epochs, with no early stopping and no validation
  carve-out inside a fold (`training.py:26`, PR-3.8, D-066). D-064 first set
  300 epochs. D-066 replaced it after a synthetic fold of real size showed
  that 300 epochs let g fit noise, giving an out-of-sample error 1.52 times
  that of the nested OLS on pure-noise inputs, while 20 epochs gave 1.014.
- Tuned parameters: learning rate, hidden width (16 or 32), dropout and
  λ, on the 2000 to 2009 validation period (D-051, D-066, PR-11.1). The
  learning-rate grid must reach down to 3e-5, where g stays at zero and
  Arm 1 equals the AR benchmark, so tuning can choose "no graph benefit"
  itself (D-066).
- Scale of the problem: about 109 labels per fold at h = 6 against roughly
  4,200 to 5,000 shared parameters at width 16, a labels-to-parameters ratio
  of about 0.024 for the CPI-only case (PR-3.6, pre-registration Part B.3).
  This is why training stays short and the linear heads carry the baseline.

### The two supervision cases (Hypothesis 2)

H2 is instantiated as a co-primary contrast between two training losses
(PR-1.2, PR-12.1, A-11). Both are run, both are reported, and neither is
designated primary in advance.

- **CPI-only** (λ = 0): the loss scores CPI forecasts only.
- **Forecast-all** (λ > 0): the loss adds the other nodes' own forecasts as
  auxiliary targets, each standardised by its training-window spread, with
  weight λ (starting value 0.2; PR-12.2, PR-12.3, PR-11.1).

D-062 builds both from one loss function, a "mask-bit flip". With λ = 0, or a
single target, the loss scores the CPI column alone, and that case is
bit-identical to the forecast-all loss with every auxiliary mask off
(`loss.py:100-102`). The two cases therefore differ only in whether the
auxiliary labels are on. One caution from D-063: the auxiliary labels
themselves are not yet constructed. The model and loss are generic over
several targets and tested on synthetic ones, and the notebook currently runs
the CPI-only case. What each auxiliary label is, and which vintage it reads,
must be decided before any forecast-all run.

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
derived-v5 CSVs, in one Python process on one CPU core. On the first full
Task 6a run on a rented RTX 5090 (64 CPU cores), the notebook was still in
this setup more than an hour after it started, with one core at 100%, the
other 63 idle and the GPU at 0% (measured, 2026-11-08; the run is still
going, and its per-cell timings will replace this paragraph). The fits it
was waiting for are fast on the GPU: on the `tests/gpu` production-shape
fixture (30 nodes, 400 edges, hidden 16, 20 epochs), one RTX 5090 fitted
about 10,000 fits an hour, and the rate barely moved with the number of
workers: about 9,800 an hour with one worker and 10,100 to 10,400 with two
to eight, after a warm-up of 2 to 3 seconds per worker process (measured,
synthetic data, one run per setting, not the registered matrix). The
fixture is heavier than a real fit (22.5 s of CPU per fit against the 11.1 s
D-079 measured at h = 6), so the real rate is probably no lower. At that rate the Arm 1
test-period matrix, 2,560 fits (2 cases x 4 horizons x 5 seeds x 64
quarterly test folds), takes about 15 minutes (arithmetic). So the GPU
spends most of a run waiting for the CPU. The heavy CI tier, which executes
the whole notebook, pays the same cost on every run.

### Why it is built this way

D-033 keeps the edge cache in memory and rebuilds it on every run. It
rejected a persisted cache because "the computation is small, and a new data
folder would need gate and manifest work." At the scale of the full run it
is not small: the Granger family alone is 860 pairs per (fold, h) (D-026),
or about 358,000 HAC-Wald regressions over 104 folds and four horizons
(arithmetic). `docs/architecture.md` still describes the notebook as a thin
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

Likely candidates, to be confirmed by the measured cell timings:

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

### What it would change for tuning

Draft #213 sizes the hyperparameter search (24,000, 11,760 and 5,880 fits
for its three grids) and runs it from the package CLI, not the notebook. Its
real provider refuses to run until the as-of histories and the Arm 1
representation with publication dates exist as package inputs, which is
what this proposal would save. Setup does not depend on λ or the hidden
width, so a loop over configurations in one session would pay it once.
Heera described the search on #208 as a serial run, one configuration at a
time; if each configuration started a fresh process, each would pay the
setup again. How much of the setup a validation-only run needs is not yet
known. For scale, D-079 measured about 1.4 hours of non-fit time in its CPU
run (8.1 h total against 6.7 h of fitting, arithmetic); the GPU run's setup
total will replace that figure when it finishes.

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

As its own pull request, stacked on the CUDA port (#215), in this order:
measure every notebook cell; write a decision row superseding D-033 that
cites the timings; add the builders with tests first (each saved file must
equal the in-notebook result, and a perturbed training row must fail
`materialize --check`); regenerate `data/derived-v5` into a fresh output
root and the notebook export in the project image; run
`scripts/verify-local.sh`; then time the notebook again on CI and on the GPU
box.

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

### Why this makes Part 1 more urgent, not less

Part 1 argued that a null result cannot be read without knowing the test's
power. We now have that null. Two readings fit it equally well:

1. The Granger graph carries no signal CPI can use at h = 6.
2. The screen and the network were too weak to find and use a signal that is
   there. In one synthetic scenario, D-034 puts detection of a 0.4
   coefficient at 22% under fixed-b at h = 6. That is not a real-data MDE.
   D-066 found the network recovered at most about 3% of a signal
   OLS turns into an 86% loss reduction.

Today the write-up cannot choose between them. Options 1 and 2 are the cheapest
way to narrow that gap:

- **Option 2 (power analysis) first.** It needs no model fits, only the
  Phase 3 harness at the real sample sizes. It turns "no graph credit" into
  "no graph credit, and the screen could only have found edges of at least
  this size". Record it in DECISIONS before it runs, so it reads as planned
  reporting and not as a reaction to the null.
- **Option 1 (DU-002) is already owed.** DU-002 says the sensitivity graphs
  and their model runs are built with the ablation block. The `p_F` column
  is stored for every pair, but no code path in the notebook builds the
  F-reference graphs or runs Arm 1 on them yet. That is new code
  plus one Arm 1 rerun (2,560 fits; the Arms 4 and 5 run took 7,323 s for
  5,120 fits on one RTX 5090, so roughly an hour).
- **Options 3 to 5 stay exploratory.** Proposing them after seeing the null
  makes them post hoc by construction. If the team runs one, option 3 (only
  predictor-to-CPI edges, 29 tests) is the easiest to defend, because CPI is
  the only target, and it has to be reported outside the pre-registered bar.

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
   forecast does worse.
3. **Report the graph diagnostics with the power analysis.** Option 2 should
   sit next to what the real screen produced: the fallback rate, isolate
   share and survivor counts per (fold, h) that D-032 already requires.
   Zero BH survivors trigger the correlation fallback, not an empty graph,
   so low power and fallback graphs have to be read together.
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
| UC-SV (Stock and Watson 2007) | Already recommended, not mandatory (PR-14.4, #173); reported as supplementary | The standard inflation benchmark with a drifting trend and stochastic volatility | Build it. It is the only one already registered. Catch: UC-SV is usually fitted to seasonally adjusted inflation, and our target is NSA, so it needs a seasonal treatment fixed before it runs |
| Random forest | Not in the panel; needs a DECISIONS entry | A link to Medeiros et al., whose random-forest gains on U.S. inflation used training windows of 360 months or more | Only as the window test below. With our 120-month window it mostly repeats XGBoost on the same 30-node pool |
| Chronos-2 or TimesFM (pretrained) | Not in the panel; needs a DECISIONS entry | Whether outside pretraining helps when local data is scarce, zero-shot and without fine-tuning | Outside the study; see below. Their training corpora may include U.S. macro series from our test period. That has not been checked, so a result is a retrospective transfer benchmark, not a forecast that was possible at the time |
| Prophet | Not in the panel | Another trend-and-seasonality model | Outside the study; see below. SARIMA and seasonal naive already cover this |
| Time-LLM | Not in the panel | Whether language-model pretraining helps | Outside the study; see below. It needs adaptation training, and Tan et al. (NeurIPS 2024, arXiv:2406.16964) found that removing the language model often matched or beat the full model, Time-LLM included. A fair test would need that control too |

The most informative of these is not a new model but a window test: fit
XGBoost (or a random forest) on an expanding window, Medeiros-style, next to
the registered 120-month window. If the tree models only win with the long
window, that points at training-data length (Part 1, option 5) rather than at
the graph. Any new benchmark uses the same origins, vintages, publication lags
and NSA target as the registered panel, picks its settings on validation
folds only, and is reported outside the pre-registered bar.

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
the N-sensitivity arm (PR-13.6, #168): Arm 1 at N = 20 and N = 40, nodes read
from the frozen config, 1,280 fits at h = 6, no new code. A series outside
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

## Where to look next

- `docs/DECISIONS.md`: D-023 to D-035 for the Granger test, D-037 to D-074
  for the model.
- `docs/preregistration.md`: A-2, A-6, A-7, A-11, A-13, A-14 and the PR-n.m
  tables.
- `docs/architecture.md` and `docs/module-reference.md`: how the modules fit
  together and their public APIs.
- `src/abacus_core/model/`: `tcn.py`, `rgat.py`, `decoder.py`, `loss.py`,
  `training.py`, `ar_skip.py`, `decomposition.py`.
