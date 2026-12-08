# Architecture

How the pieces of this repository fit together: the shared package, the notebook,
the config contracts, the CI gate, and the Docker environment that ties them to one
pinned runtime. For the economic reasoning behind the pipeline's design (why
vintages matter, what "known_at" means, why there is no fallback), see
[docs/data-pipeline.md](data-pipeline.md). This document is about structure: which
directory does what, and how a change in one place propagates to the others.

## The repository at a glance

```text
src/abacus_core/   Typed shared package: acquisition, contracts, temporal
                    selection, alignment, transformation, scaling,
                    provenance, storage, materialization, delivery
notebook/           Read-only feature-loading notebook, its small
                    abacus_*.py compatibility modules, and notebook/tests
config/             Declared source registries and the feature/target
                    policy contracts
data/               Versioned raw snapshots (data/alfred/), the active
                    derived-v5 publication, the retained legacy derived
                    pair, and the data dictionary (data/README.md)
resources/          Evidence excerpts backing the series registry's
                    citations, and retained historical (DM1) config
research/           Predictor literature review (Markdown, not code)
verification/       Standalone one-off provenance studies (see below)
ci/                 The offline CSV quality gate and its own tests
tests/shared/       Test suite for src/abacus_core
.github/workflows/  CI: shared-tests.yml and csv-quality.yml
scripts/            setup.sh and verify-local.sh
docs/               This documentation
```

`src/abacus_core` is the only package with production import dependents outside
itself: the notebook's `abacus_*.py` modules import it, the CI gate imports it,
and `scripts/verify-local.sh` runs its test suite and its materializer CLI
directly. Nothing in `notebook/`, `ci/`, or `verification/` is imported back into
`src/abacus_core`. Dependencies point one way.

## The shared package's five layers

`src/abacus_core` has 22 Python modules (about 15,150 lines): the 21 listed
below plus a docstring-only `__init__.py`. They group into five layers. The
grouping is thematic rather than a strict dependency ordering, though a few
modules reach upward: `alfred.py` imports `temporal.py` and `series.py`, `edgar.py`
imports `temporal.py` and `provenance.py`, `contracts.py` imports
`provenance.py`, `source_resources.py` imports `delivery.py`, and
`experiment_contracts.py` imports `timing.py`.

1. **Foundations**: `types.py` (JSON-value validation, series-ID and date
   validators, bounded `FetchOptions`) and `transport.py` (the injectable HTTP
   transport, key-provider, and clock protocols). Pure stdlib; no I/O at import
   time.
2. **Acquisition**: `alfred_types.py`, `alfred.py` (the ALFRED vintage-aware
   client), `edgar.py` (the SEC EDGAR companyfacts client, currently unused by
   the active pipeline, see [Corporate revenue is declared but dormant](#corporate-revenue-is-declared-but-dormant)),
   and `source_resources.py` (an in-memory, content-addressed carrier for the
   raw evidence documents a request is bound to).
3. **Contracts**: `contracts.py` (the acquisition-request and CSV envelope
   validators) and `experiment_contracts.py` (the embargo/purge/leakage
   invariants for the not-yet-built forecasting experiment layer).
4. **Temporal reconstruction and transformation**: `series.py` (validates the
   declared registry/contract pair), `timing.py` (fold/embargo calendar
   contracts), `temporal.py` (event validation and as-of reconstruction,
   the module the rest of the pipeline is built around), `alignment.py`
   (places events on the monthly origin grid), `transformations.py` (CPI
   level/MoM/YoY derivation), and `scaling.py` (channel-wise standardization
   for feature tensors, unused by the current CSV-only publication).
5. **Storage, materialization, provenance, and delivery**: `provenance.py`
   (the three canonical identity hashes), `cache.py` (`SnapshotStore`, replays
   a published snapshot with content-hash verification), `cache_writer.py`
   (`SnapshotWriter`, atomic lease-guarded publication), `materialize.py` (the
   `python -m abacus_core.materialize` CLI that builds or verifies the
   `master_events`/`master_features` pair), `derived.py` (the derivation logic
   that CLI wraps), `delivery.py` (packages a fixed file inventory as a
   self-verifying notebook, used for the offline authenticity story described
   in its own docstring), and `diagnostics.py` (a pure, caller-injected
   stationarity-check wrapper around one already-selected monthly series).

Every module in layers 2–5 traces back to a concept in
[docs/data-pipeline.md](data-pipeline.md): declaration, acquisition,
normalization, validation, publication, reading, vintage selection, and the
source-preview policy. The per-module reference in
[docs/module-reference.md](module-reference.md) documents each one's public API,
invariants, and test coverage individually.

## Data flow

```mermaid
flowchart TD
    CFG["config/alfred_series.json<br/>config/macro_data_contract.json"] --> SER["series.py<br/>validate_series_config"]
    SER --> CLIENT

    CLIENT["alfred.py: AlfredClient.acquire_request<br/>edgar.py: EdgarClient.acquire (dormant)"] -.->|"HTTPS, read only"| PROVIDER(("ALFRED / EDGAR"))
    PROVIDER -.-> CLIENT

    CLIENT --> WRITER["cache_writer.py<br/>SnapshotWriter.publish<br/>exclusive lease, atomic rename"]
    WRITER --> SNAP["data/alfred/model_v1/<br/>selection.csv, snapshots/&lt;hash&gt;/"]

    SNAP --> STORE["cache.py<br/>SnapshotStore.read<br/>verifies content hashes"]
    STORE --> TEMPORAL["temporal.py<br/>events_asof / events_asof_state"]
    TEMPORAL --> DERIVED["derived.py<br/>derive_master_events<br/>derive_master_features<br/>(via alignment.py, transformations.py)"]

    DERIVED --> MATERIALIZE["materialize.py<br/>python -m abacus_core.materialize"]
    POL["config/feature_policy.json"] --> MATERIALIZE
    CFG --> MATERIALIZE
    MATERIALIZE --> OUT["data/derived-v5/<br/>master_features_*.csv + manifest<br/>master_events.csv + manifest"]

    OUT --> NB["notebook/Abacus_Unified_STGNN_FINAL.ipynb<br/>pandas.read_csv, head/tail, ADF/KPSS diagnostics"]
    OUT --> GATE["ci/check_csv_quality.py<br/>offline, credential- and network-blocking"]
    SNAP --> GATE
    CFG --> GATE
    GATE --> CIRESULT["accept (exit 0) or reject (exit 1/2)"]

    style DERIVED fill:#fff3cd,stroke:#856404,color:#856404
    style OUT fill:#fff3cd,stroke:#856404,color:#856404
    style PROVIDER fill:#e7f1ff,stroke:#0b5394,color:#0b5394
```

Two independent output shapes come out of `derived.py`, and they are never
joined to each other: `master_events.csv` is the long, validated union of every
source's release/version history (one row per observed value);
`master_features_source-preview-v5-monthly-native-level-v1.csv` is a wide table
with one row per month-end origin and one set of columns per source channel,
built by reconstructing what was knowable at each origin independently. Both are
written under `data/derived-v5/` alongside JSON manifests that record row/column
counts, per-channel coverage, and the derivation identity that ties the output
back to the exact source snapshot, config, code, and environment that produced
it. The full field-level contract for these manifests is in
[docs/data-contracts.md](data-contracts.md).

`materialize.py` never re-derives silently: `python -m abacus_core.materialize`
without `--check` builds (or verifies-and-reuses, if the output already exists
and matches) the pair; with `--check` it only reads and re-verifies an existing
publication, writing nothing. `scripts/verify-local.sh` runs the `--check` form,
then both `unittest` suites, then executes the notebook's Python export and the
notebook itself in a fresh kernel, then runs `ci/check_csv_quality.py` in a
separate hash-locked virtual environment. The CI workflow `csv-quality.yml` runs the same gate script directly on the
runner (`ci/check_csv_quality.py`). The workflow `shared-tests.yml` runs
`tests/tooling_git` on the host, builds the Docker image, and runs the fast
`unittest` suites (`tests/shared`, `notebook/tests`, `tests/tooling`) plus mypy
inside it. On nightly runs, manual dispatches, and pull requests carrying the
`run-heavy` label, `shared-tests.yml` also runs the three `tests/heavy` matrix
legs, including `test_notebook_full_run.py`, which executes the notebook's
Python export (`notebook/Abacus_Unified_STGNN_FINAL.py`) in recorded-replay
mode (building a temporary Phase 3 bundle at `--workers 2` and reading
`verification/6a-arm1-oos/root` via `ABACUS_BENCH_ROOT`). Fresh benchmark
fitting on the Python export (`scripts/verify-local.sh` step 3, or `python
tests/heavy/test_notebook_full_run.py --fresh-benchmarks`) and full `.ipynb`
execution via `nbconvert --execute` (`scripts/verify-local.sh` step 4) run
outside CI.

## The notebook layer is a thin, verified consumer

`notebook/abacus_alignment.py`, `abacus_diagnostics.py`, `abacus_provenance.py`,
`abacus_scaling.py`, `abacus_temporal.py`, `abacus_timing.py`, and
`abacus_transformations.py` are pure re-export shims: each one imports its names
directly from the matching `src/abacus_core` module and adds no logic. This is a
deliberate compatibility layer, not a duplicate implementation: a fix to
`temporal.py` is visible to notebook code through `abacus_temporal.py`
automatically, and `notebook/tests/test_alignment.py` explicitly imports both
copies (`notebook_alignment` and `shared_alignment`) and checks they're the same
module's exports.

Two notebook modules are not pure shims. `notebook/abacus_alfred.py` wraps
`abacus_core.alfred` to add a Colab-first API-key lookup
(`google.colab.userdata` before `os.environ`) and preserves a couple of legacy
call signatures. `notebook/abacus_series.py` wraps `abacus_core.series` to
default `project_root` to the notebook's own parent directory when the caller
omits one. `notebook/abacus_baselines.py` is the one module with real,
independent logic, fixed-parameter SARIMA and XGBoost baselines for the
first-disclosed YoY CPI target, but it is not wired into the active notebook
and is not covered by any test in `notebook/tests/`.

The notebook itself, `notebook/Abacus_Unified_STGNN_FINAL.ipynb` (exported to
`notebook/Abacus_Unified_STGNN_FINAL.py`), has 11 cells. It reads
`data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv`
with a plain `pandas.read_csv`, reports row/column counts and per-channel
missing counts, shows head/tail, and runs ADF/KPSS stationarity diagnostics plus
one matplotlib plot on the `CPIAUCNS` level column. It does not acquire data,
validate a manifest, fit a model, or produce a forecast. A second, smaller
notebook, `notebook/load_published_data.ipynb` (4 cells, exported to
`notebook/load_published_data.py`), demonstrates loading the raw `model_v1`
snapshot through `SnapshotStore`/`SnapshotExpectations` directly (hash-verified
at load time) rather than through the derived CSV.

## Config is the single source of declared scope

`config/alfred_series.json` declares the 33-channel ALFRED source registry
(29 retained Part C channels, `CPIAUCNS`, and the three Route A decomposition
inputs `CPILFENS`/`CPIUFDNS`/`CPIENGNS`); `config/macro_data_contract.json`
declares which of those channels are selected for `model_v1` (all 33, in the
same order) and which candidate inputs are explicitly excluded, with a reason,
in `excluded_inputs`; `config/feature_policy.json` declares the per-channel
construction policy (`source-preview-v5-monthly-native-level-v1`) that
`materialize.py` loads and validates before handing it to `derived.py`, which
uses it to decide which columns to emit. `config/edgar_sources.json` declares a
candidate five-retailer revenue registry that nothing in the active pipeline
reads (see below).

`series.py` is the module that enforces the registry and the macro data
contract stay mutually consistent: it checks the registry's series count, that
`macro_data_contract`'s `model_v1` selection matches the registry's declared IDs
exactly, and that every evidence citation actually appears in the referenced
research document. It does not read `config/feature_policy.json` (that file is
validated in `materialize.py`) or `config/edgar_sources.json`, which
`edgar.load_edgar_registry` owns. `ci/check_csv_quality.py` re-derives the
registry/contract checks independently against a committed byte-hash snapshot
(`resources/evidence/snapshot.json`), and re-reads the raw `data/alfred/`
snapshot through its own `SnapshotStore`, before it will accept a published CSV
pair.

## Corporate revenue is declared but dormant

`src/abacus_core/edgar.py` and `config/edgar_sources.json` implement and
declare, respectively, a full SEC EDGAR acquisition path for corporate revenue
facts (five candidate retailers, revenue concept priority lists, quarterly
duration filtering). `config/macro_data_contract.json` sets
`workflow.revenue_source: "none"` and `workflow.corporate_targets: []`, and its
`excluded_inputs` entry for corporate acquisition names the deferral explicitly
("Deferred to V4"). Nothing in `materialize.py`, `derived.py`, or the CSV
quality gate reads `config/edgar_sources.json` or calls into `edgar.py`. The
module is implemented and tested (`tests/shared/test_edgar.py`) ahead of being
wired in, not a placeholder stub.

## Phase 3 bundle and recorded benchmarks

Four top-level `src/abacus_core/` modules carry Phase 3 graph construction and
recorded benchmark reuse so the notebook, the standalone Phase 3 CLI, and the
tuning graph adapter read one shared implementation (and because they are
top-level `src/abacus_core/*.py` modules, `materialize._source_digest` covers
them):

- `asof_history.py` implements as-of monthly history reconstruction and the
  frozen Arm 1 transformation (Tasks 1.3.0 and 3.1.1).
- `arm1_graph.py` implements rolling folds, Granger HAC-Wald hypothesis
  families, Benjamini–Hochberg edge selection, the lag-1 Spearman fallback,
  fold diagnostics, and the D-033 edge cache (Tasks 3.1.2, 3.1.3, 3.4.1, and
  3.4.2). `tuning/graph.py` extracts its blocks from `arm1_graph.py`'s source
  by exact marker line so it can evaluate alternate `MIN_DF_RESID` floors in
  isolated namespaces without modifying the module.
- `phase3_build.py` computes the same Phase 3 objects from frozen inputs,
  publishes them atomically as C-contiguous `.npy` arrays and canonical JSON
  under a SHA-256 `manifest.json` (`python -m abacus_core.phase3_build build`,
  storing `fixedb/` only when all `fixedb_keys` are present and within
  `FIXEDB_STORE_LIMIT_BYTES`, else recording `"mode": "regenerate"`), verifies
  a stored bundle by rebuilding and comparing file and content digests
  (`check`), loads a verified bundle in the notebook when
  `ABACUS_PHASE3_BUNDLE` is set (refusing any absent, stale, or altered store
  with no fallback), and exposes the shared per-fold CPI audit
  (`audit_phase3_fold`, called by both the inline notebook path and loaded-fold
  replay) and loaded-bundle fold adapter (`load_phase3_fold`, bound in the
  notebook via `functools.partial` when `ABACUS_PHASE3_BUNDLE` is set to verify
  cross-horizon and bundle `asof` alignment and run `audit_phase3_fold`).
- `recorded_benchmarks.py` verifies `panels/benchmarks-<period>/` panels once
  per period through `model/artefacts.py:read_panel` against period, freeze
  digest, and optional target digest, retains each period's verified
  `mase_reference` table on `RecordedBenchmarks.mase_references`, cross-checks
  `benchmarks/freeze.json` against a verified tuning freeze's benchmark
  selections (`check_benchmark_freeze_matches_tuning`, with an optional `panel`
  argument that requires every scored tuned benchmark/horizon row in a verified
  test panel to have `status == "selected"` in the freeze; run automatically
  when `tuning_freeze` is passed to `load_recorded_benchmarks` and directly in
  `6b.2.1`), audits inline cheap benchmarks against recorded rows
  (`check_against_inline`), and audits active local MASE denominators against
  recorded `mase_reference.csv` scales (`check_mase_denominators`). When
  `ABACUS_BENCH_ROOT` is set, the notebook reads recorded `bridge_regression`,
  `sarima_univariate`, and `xgboost_full_pool` forecasts from that root instead
  of refitting them, enforces the recorded `scored` masks and active MASE
  scales, checks `benchmarks/freeze.json` and scored tuned test rows against
  the verified tuning freeze during test-period replay and `6b.2.1` inference,
  normalizes persisted harness benchmark IDs (`matched_rw`,
  `bridge_regression`, `sarima_univariate`, `xgboost_full_pool`) to canonical
  catalogue IDs (`matched_random_walk`, `bridge`, `sarima`, `xgboost`) on a
  copy before `6b.2.1` calls `inference.compare_panels` (rejecting unexpected
  IDs or alias collisions without mutating the verified `StoredPanel`), and
  raises on any verification failure with no fallback.

In CI (`shared-tests.yml`), the `test_notebook_full_run.py` heavy leg exercises
both switches together (building a temporary store via
`python -m abacus_core.phase3_build build --workers 2` into
`ABACUS_PHASE3_BUNDLE` and setting
`ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root` with a no-benchmark-fit
runtime guard), while `test_phase3_granger_sweeps.py` verifies a full 104-fold
build, store round-trip, and serial `check_phase3` parity.

```mermaid
flowchart LR
    notebook["notebook"] --> abacus_core_asof_history["asof_history"]
    notebook --> abacus_core_arm1_graph["arm1_graph"]
    notebook --> abacus_core_phase3_build["phase3_build"]
    notebook --> abacus_core_recorded_benchmarks["recorded_benchmarks"]
    abacus_core_phase3_build --> abacus_core_asof_history
    abacus_core_phase3_build --> abacus_core_arm1_graph
    abacus_core_phase3_build --> abacus_core_experiment_contracts["experiment_contracts"]
    abacus_core_phase3_build --> abacus_core_model_graph_parallel["model.graph_parallel"]
    abacus_core_phase3_build --> abacus_core_model_invariants["model.invariants"]
    abacus_core_phase3_build --> abacus_core_tuning_bundle["tuning.bundle"]
    abacus_core_arm1_graph --> abacus_core_experiment_contracts
    abacus_core_arm1_graph --> abacus_core_model_wild_bootstrap["model.wild_bootstrap"]
    abacus_core_arm1_graph --> abacus_core_timing["timing"]
    abacus_core_recorded_benchmarks --> abacus_core_model_artefacts["model.artefacts"]
    abacus_core_recorded_benchmarks --> abacus_core_tuning_freeze["tuning.freeze"]
    abacus_core_recorded_benchmarks --> abacus_core_tuning_freeze_build["tuning.freeze_build"]
    abacus_core_tuning_graph["tuning.graph"] -.->|"marker slice"| abacus_core_arm1_graph
```

## The tuning subpackage orchestrates the approved search

`src/abacus_core/tuning/` is the Tasks 6a.1 validation harness. It has three
jobs and no fourth: `protocol.py` and `search.py` orchestrate the approved
search (the eight `(horizon, supervision)` cells, the rounds, the halving rule
and the deterministic minimum-MSE selection), `registry.py` holds the literal
candidate tables and their canonical digest so a bounded search is a row
lookup rather than a sampler, and `freeze.py` turns a selection into an
immutable record that a later run must match. `graph.py` and `benchmarks.py`
are adapters over code that already exists (`abacus_core.arm1_graph` and
`abacus_core.benchmarks`), `power_screen.py` is the DU-015 screen beside that
graph (a spec that does not ask for it still builds today's graph), and
`providers.py` is the typed seam between whatever supplies the data and the
fold fit.

What it runs is the search DU-007 records — the only search that will run —
and the fixed controls that row names. The scientific statement behind it is
[docs/preregistration.md](preregistration.md); the decision itself, with the
registry and plan digests, is the DU-007 row in
[docs/DECISIONS.md](DECISIONS.md). Two properties keep the harness honest: it
is a subpackage, so nothing here can stale a `data/derived-v5` manifest
(D-036), and although the canonical quarterly fold path, as-of histories, and
Arm-1 representation live in `asof_history.py`, `arm1_graph.py`, and
`phase3_build.py`, `tuning/` never acquires data itself — every readiness entry
point refuses by name when `CanonicalInputs` is not supplied (real validation
runs pass a verified bundle through `tuning/bundle.py`), rather than running on
a stand-in. The notebook imports only `tuning/oos.py`,
whose `run_frozen_matrix` is the 6a.EXE test period's one door from a freeze to
the out-of-sample fits, and its
three tuning seeds are deliberately not its five OOS seeds.

## Tests, verification studies, and provenance history

`tests/shared/` (22 test files) covers `src/abacus_core`; `notebook/tests/`
(6 test files) covers the notebook layer. Coverage is mapped per-module in
[docs/module-reference.md](module-reference.md). Six modules in
`src/abacus_core` have no dedicated `test_<module>.py` file. `cache.py` and
`cache_writer.py` are exercised through `tests/shared/test_csv_snapshots.py`
and `tests/shared/test_csv_writes.py`, which round-trip real snapshot
read/write paths; `types.py` and `transport.py` are covered by
`tests/shared/test_foundations.py`; `alfred_types.py` is exercised by the
acquisition and CSV suites (`test_alfred.py`, `test_csv_snapshots.py`,
`test_csv_writes.py`, `test_csv_contracts.py`); and `__init__.py` is a
docstring with nothing to test. `provenance.py` is split across two suites:
`tests/shared/test_provenance.py` covers the panel and graph capture helpers,
while the V1 identity-hash projections are unit-tested in
`tests/shared/test_csv_contracts.py`.

`verification/v1-alfred-vintages/` is a standalone, one-off provenance study
(its two fetch scripts state they are "throwaway" tools, not pipeline code)
that queried ALFRED's `series/vintagedates` and `series/observations`
endpoints directly to record each candidate series' earliest available vintage
and first observation date, ahead of building the acquisition client. It is
evidence supporting a data-source decision, not a dependency of
`src/abacus_core` or the notebook.

`resources/history/dm1-v1/` retains the config, research, and resources for the
earlier two-series (`CPIAUCSL`/`UNRATE`) DM1 publication that still lives,
unchanged, under `data/derived/`. The CSV quality gate checks that retained
legacy pair against its own archived resources, separately from the active
`data/derived-v5/` pair.

## Docker is the one pinned runtime

The `abacus` Docker image (`Dockerfile`, base `python:3.12.8-slim-bookworm`,
pinned by digest) installs the runtime pins from `requirements-ci.txt` and the
typing/dev-tool pins from `requirements-typing.lock`, and expects the checkout
to be bind-mounted at `/work` rather than copied into the image: a `.pth` file
pointing at `/work/src` is what makes `abacus_core` importable. Its default
command runs the notebook test suite (`python -m unittest discover -s
notebook/tests`), not JupyterLab; JupyterLab is an installed dependency invoked
explicitly (see [docs/development.md](development.md)) when someone wants to
open the notebook interactively. `scripts/setup.sh` is the one-command bootstrap
that clones the repository if needed, verifies it is genuinely
`jsogarro/abacus`, and builds and runs this image. `scripts/verify-local.sh` is
the full local verification path described under [Data flow](#data-flow) above.
