# Data contracts

The wire and file formats this repository publishes: the four `config/*.json`
declarations, the manifests that accompany every published CSV, the 33-channel
source inventory and its exclusion rules, and what
`ci/check_csv_quality.py` enforces before it will accept a publication as
valid. For the reasoning behind these contracts (why vintages, why no
fallback, what "known_at" means), see
[docs/data-pipeline.md](data-pipeline.md). For the code that implements them,
see [docs/module-reference.md](module-reference.md).

## The four config files

`config/` holds four JSON declarations. They cross-reference each other by
series ID, never by file include. `src/abacus_core/series.py` checks that
`alfred_series.json` and `macro_data_contract.json` stay mutually consistent;
`config/feature_policy.json` is validated separately, in
`materialize._strict_policy`, and `config/edgar_sources.json` by
`edgar.load_edgar_registry`.

**`config/alfred_series.json`** is the source registry: `schema`
(`"abacus-alfred-series-v1"`), `evidence_documents` (maps `combined`/
`companion` to files under `research/`), `period_policies` (7 named cadence
rules: `calendar_month`, `month_end_sample`, `calendar_quarter`,
`observation_day`, `week_ending_saturday`, `week_ending_friday`,
`monday_point`), and `series` (33 entries). Each series entry carries `id,
provider, publisher, title, role, native_cadence, provider_frequency, units,
seasonal_adjustment, value_kind, transformation` (always `"identity"`),
`period_policy` (a key into `period_policies`), `aggregation` (`mode,
partial_month_policy, cross_month_week, coverage`),
`availability_convention, staleness_threshold_days, source_url, evidence[]`
(`document` + `locator`), `metadata` (`status, checked_on, verified_fields,
pending_fields`), `qualification_status`, `model_deferral_reason`, and free-
text `notes`. Every one of the 33 entries carries `qualification_status:
"pending_qualification"`: this registry is a declaration, not evidence of
qualification.

**`config/macro_data_contract.json`** is the selection/exclusion contract,
schema `"abacus-macro-data-contract-v3"`: `workflow` (`scope: "macro_only"`,
`provider: "ALFRED"`, `revenue_source: "none"`, `corporate_targets: []`,
`wrds_enabled: false`, `latest_vintage_fallback: false`, `synthetic_fallback:
false`), `selection` (`model_v1`: the 33 selected IDs, `cadence_probes: []`),
`monthly_grid`, `availability` (convention/clocks), `target_policy` (schema
`"abacus-target-policy-v2"`, `source_series: "CPIAUCNS"`, `channels:
["level"]`, `target_outputs: []`, `preview_only: true`, all approval flags
`false`), `qualification` (`status: "not_acquired"`,
`metadata_check_is_source_qualification: false`, 9 `required_gates`),
`excluded_inputs` (10 entries), and `source_request`. The `selection.model_v1`
array is the exact same ordered list of IDs as `alfred_series.json`'s
`series[].id`: this equality is the field `ci/check_csv_quality.py` asserts
(see [What the CSV quality gate enforces](#what-the-csv-quality-gate-enforces)).

**`config/feature_policy.json`** is the active per-channel construction
policy. Its outer envelope has `schema_id: "abacus-source-preview-policy-v1"`,
`status: "provisional"`, `training_approved`/`inference_approved` both
`false`, `purpose: "source_preview"`, `requested_start`/`requested_end`
(`1990-01-01`/`2025-12-31`), and `grid_start`/`grid_end`/`grid_cadence`/
`grid_timezone` (`1990-01-31T00:00:00Z` through `2025-12-31T00:00:00Z`,
`"ME"`, `"UTC"`). Nested inside is `feature_policy`, with its own `schema_id:
"abacus-feature-policy-v1"` and `policy_id:
"source-preview-v5-monthly-native-level-v1"` (see
[Policy ID semantics](#policy-id-semantics) below), plus a `series[]` array
of 33 entries. Each entry restates `series, units, adjustment, native_cadence,
period_policy` (redundant with the registry, kept for construction-time
self-containment) and adds `period_selection` (`"latest_available"` or
`"origin_month"`), `aggregation_mode`, `cross_month_week`, and three booleans
`include_level: true, include_mom: false, include_yoy: false`: every single
series in the active policy is level-only.

**`config/edgar_sources.json`** declares a five-retailer SEC EDGAR revenue
registry (schema `"abacus-edgar-sources-v1"`; candidates WMT, TGT, COST, HD,
LOW; a `policy` block matching `EdgarPolicy`'s bounds in
`src/abacus_core/edgar.py`). It is entirely dormant: `macro_data_contract.json`
sets `revenue_source: "none"` and `corporate_targets: []`, and its
`excluded_inputs` entry for corporate acquisition is marked "Deferred to V4."
Nothing in `materialize.py`, `derived.py`, or the CSV quality gate reads this
file.

## Manifest fields

Both active manifests share the top-level schema `abacus-master-manifest-v2`.

`data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.manifest.json`
carries: `schema_id, dataset` (`"master_features"`), `policy_id`
(`"source-preview-v5-monthly-native-level-v1"`), `derivation_identity`
(nested, see below), `generated_at_utc, fixture` (`false`),
`development_status` (`"provisional_development"`), `training_approved`
(`false`), `row_count` (`432`), `column_count` (`464`), `columns` (ordered
name list), `column_specs` (ordered `{kind, name}` objects; kinds observed:
`date, text, nullable_float, nullable_date, nullable_utc, nullable_text,
nullable_int, bool, int`), `file_sha256`, and `coverage` (an array of 33
`{series, metric: "level", total_rows: 432, available_rows, missing_rows}`
records, for example `CPIAUCNS` has `available_rows: 431, missing_rows: 1`,
and `MEDCPIM158SFRBCLE` has `available_rows: 143, missing_rows: 289`).

`data/derived-v5/master_events.manifest.json` has the same top-level shape but
`dataset: "master_events"`, `policy_id: "master-events-v2"`, `column_count:
10`, `columns: ["series", "period_start", "period_end", "known_at", "value",
"version", "source", "units", "adjustment", "state"]`, `row_count: 689671`,
and `coverage` with `metric: "events"` per series, for example `NFCI` (a
weekly index with a dense vintage-revision history) has `total_rows: 580691`
with zero missing, while `DCOILWTICO` has `total_rows: 10172` with
`missing_rows: 1055`.

`derivation_identity` is a `MasterDerivationIdentityV1` (see
[docs/module-reference.md](module-reference.md#srcabacus_corederivedpy)):
`schema_id` (`"abacus-master-derivation-identity-v1"`), `dataset, policy_id,
policy_sha256, config_sha256, code_sha256, environment_sha256`, and
`source_snapshots` (here, one entry: `source: "ALFRED"`, `snapshot_id`
matching the published `data/alfred/model_v1/snapshots/<hash>/` directory).

These counts are independently confirmed by `data/README.md` ("33
native-level source channels on a 432-origin month-end grid... 689,671 raw
observations: 686,092 finite events and 3,579 missing or withdrawn states")
and by the raw files themselves: the feature CSV has 464 header columns and
433 lines (432 data rows plus header); `master_events.csv` has 689,672 lines
(689,671 data rows plus header).

## The 33 source channels and exclusion rules

`config/alfred_series.json`'s `series[]` array holds exactly 33 IDs:
`CPIAUCNS, MEDCPIM158SFRBCLE, TRMMEANCPIM158SFRBCLE, CORESTICKM159SFRBATL,
PPIACO, WPUFD49207, WPUID61, WPUID62, IR, DCOILWTICO, GASREGW, DHHNGSP,
PFOODINDEXM, PALLFNFINDEXM, UNRATENSA, PAYNSA, CEU3000000007, CEU0500000008,
ICNSA, IPB50001N, RSAFSNA, HOUSTNSA, PERMITNSA, CSUSHPINSA, FEDFUNDS, GS10,
M2NS, TOTALNS, MICH, NFCI, CPILFENS, CPIUFDNS, CPIENGNS`.
`config/macro_data_contract.json`'s `selection.model_v1` is the identical
ordered list. That is 29 retained Part C entries (`MEDCPIM158SFRBCLE` through
`NFCI`), plus `CPIAUCNS` (the target NSA CPI level history), plus the three
Route A decomposition inputs `CPILFENS`, `CPIUFDNS`, `CPIENGNS`: 29 + 1 + 3
= 33, matching `docs/data-pipeline.md` and `data/README.md`.

TCU and PI are excluded by omission, not by a flag: neither ID appears in
`alfred_series.json`'s `series[]` array. `macro_data_contract.json`'s
`excluded_inputs[]` documents both exclusions explicitly:

- **TCU**: "Excluded under the locked V4 rule: the official monthly route is
  seasonally adjusted and no monthly NSA counterpart was found in the checked
  catalog; raw Part C row C20 remains preserved for traceability."
- **PI**: "Excluded from the source preview: the official monthly route is
  seasonally adjusted annual rate, no monthly NSA route was found, and no v3
  SA exception applies; raw Part C row C22 remains preserved for
  traceability."

`excluded_inputs[]` has 10 entries in total: the two above, plus the
corporate/EDGAR deferral, WRDS/Compustat, SPF CPI expectations, ZORI/BLS
new-tenant rents, the NY Fed GSCPI, merchant-card/scanner/text feeds,
`IREXFDFDS`/`IRQCGDEF`/`ISRTC`, and removed FRED ISM/Wilshire feeds, each
with a `name`, `reason`, and an `evidence{document, locator}` pointer into the
`combined`/`companion` research documents.

`ci/check_csv_quality.py` enforces the 33-count and exact-selection-match
invariant in code: for a source-preview schema (`abacus-macro-data-contract-v3`
or `-v4`), it requires `len(registry["series"]) == 33` and that the selected IDs
equal the registry's declared order exactly, and separately requires
`cadence_probes == ()`.

## What the CSV quality gate enforces

`ci/check_csv_quality.py` is a two-phase offline gate: `export` (verify the
notebook and its `.py` export agree) then `validate` (verify the CSV
catalog), each re-executed in an isolated `python -I -B` subprocess.

**Network, credential, and process denial.** An `OfflineGuard` audits every
system call the checked code makes and raises immediately on: any socket
connection or DNS lookup attempt (`FORBIDDEN_NETWORK_ATTEMPT`); any
subprocess/exec/spawn attempt (`FORBIDDEN_PROCESS_ATTEMPT`); opening a path
any component of which is `.env` (or begins `.env.`), `.netrc`, `.aws`,
`.ssh`, `credentials`, or `application_default_credentials.json`
(`FORBIDDEN_CREDENTIAL_ATTEMPT`, whole path components, not substrings);
importing `torch`, `tensorflow`, `sklearn`, `xgboost`, `lightgbm`, or
`statsmodels` (`FORBIDDEN_MODEL_ATTEMPT`); importing `requests`, `httpx`,
`fredapi`, `openai`, `anthropic`, `keyring`, or `dotenv`
(`FORBIDDEN_PROVIDER_ATTEMPT`); and calling into `abacus_core.alfred`'s fetch
functions, `AlfredClient.*`, `RequestsTransport.get`, or any
`fit`/`fit_transform`/`partial_fit` method, all checked before the call runs.
It also monkey-patches environment-variable reads so that reading (not just
using) any variable matching `API.?KEY|FRED|TOKEN|SECRET|PASSWORD|CREDENTIAL`
raises `FORBIDDEN_CREDENTIAL_ATTEMPT`, confirming the "offline gate"
characterization: no credentials or network are needed, and any attempt to
reach for them is a hard failure, even a caught one.

**Export verification.** Confirms the installed `nbconvert`/`nbformat`
versions exactly, verifies the exporter's own source files against the
installed wheel's recorded hashes (so a tampered exporter can't be
substituted), asserts the notebook has no `execution_count`/`outputs` on any
cell, re-runs the stock `PythonExporter`, and checks the produced bytes equal
the delivered `.py` script byte-for-byte. The notebook itself is never
executed by this gate.

**Resource and config identity.** Loads `alfred_series.json` and
`macro_data_contract.json`, verifies their bytes against a committed
`resources/evidence/snapshot.json` (SHA-256 and byte-length checks), verifies
evidence-document span/locator integrity, computes `canonical_config_digest`
and checks it against the snapshot's recorded value, and (for the active v3
schema) asserts the 33-count and selection-match described above.

**Filesystem inventory.** A bounded, symlink-refusing directory walk
classifies every path against a fixed allowlist of known directories/files;
anything else is flagged `UNKNOWN_CSV` (if it ends `.csv`) or `ORPHANED_STORE`.
No unexpected file silently passes.

**Derived-master reconstruction.** For the active `data/derived-v5/` pair,
calls `materialize.load_published_features()` to independently rebuild
`master_events`/`master_features` from the pinned snapshot and compares
against the checked-in CSV/manifest bytes exactly, distinguishing
`DERIVED_STALE`, `DERIVED_PIPELINE_MISMATCH`, `DERIVED_INVALID`,
`DERIVED_INCOMPLETE`, and `DERIVED_MISSING` as separate failure codes. The
retained legacy `data/derived/` pair is checked independently but deliberately
not reconstructed: `_historical_derived_pair` reads it against its own
recorded manifest identity only, because (as that function states) the
current source, policy, and code must not be used to rebuild archival bytes.
Its distinct resource-resolution failure code is
`DERIVED_HISTORICAL_RESOURCES`.

**Snapshot and body accounting.** Computes per-series `raw`/`missing`/
`finite` counts and cross-checks that tombstone `missing`/`withdrawn` state
counts sum to `raw` (`STATE_MISMATCH` otherwise). It also tallies receipts by
`local_body_availability`. `data/README.md` documents four values for an
`http_entity_bytes` receipt: `not_checked`, `available_unverified`,
`verified`, and `raw_bytes_not_distributed`, plus `not_applicable` for the
`unavailable_legacy_json` and `withheld_sensitive_entity` body kinds, which
carry no entity digest. `raw_bytes_not_distributed` means an `http_entity_bytes`
receipt is present with a recorded entity digest, but the optional raw
response body is not locally checked out. Bodies live only under
gitignored `data/_raw/alfred/` and are never committed
([docs/data-pipeline.md](data-pipeline.md) explains why). This is expected on
a fresh clone, not a failure: `ci/test_csv_quality.py` asserts specific
`raw_bytes_not_distributed` counts against fixtures with no local bodies at
all.

**Exit codes**: `0` means every result entry (inventory, snapshot, resource,
raw-body, and derived-pair alike) was accepted; `1` means at least one entry
was recorded as rejected: invalid, unsupported, or missing data (inspect the
JSON entry codes and counts); `2` means a setup or export failure (bad paths,
reused scratch directories, or an exporter mismatch). The dividing line is
whether a failure is *recorded as an entry* or *raised*: a check that raises
a `GateError` instead of appending an outcome propagates past
`validate_catalog`'s `except SnapshotError` handler and is reported by `main`
as exit `2` carrying that code. Some of those are data-integrity checks
rather than setup problems (`snapshot_counts`'s `INVALID_OBSERVATIONS` and
`STATE_MISMATCH` tombstone-consistency checks among them), so a `2` on its
own does not mean the data was sound. The gate script's own docstring states
the plain 0/1/2 split and carries the same imprecision.

`ci/requirements-csv-quality.lock` pins a 39-package, hash-locked,
Linux-only closure for CPython 3.12.8: the validation roots (`numpy`,
`pandas`, `pydantic`) plus the export roots (`nbconvert`, `nbformat`) and
their full transitive dependency set. No macOS or
source-only wheels are provisioned; this lock is meant to run inside the
Linux CI runner and the Linux-based Docker image, not directly on a
developer's Mac.

## Policy ID semantics

`source-preview-v5-monthly-native-level-v1` is the value of the nested
`feature_policy.policy_id` field in `config/feature_policy.json`. Decoding
its hyphenated segments against the file's own content:

- **`source-preview`** matches the envelope's `purpose: "source_preview"`: a
  raw-source inventory, not an activated feature/target set.
- **`v5`** marks this source-preview policy generation, distinct from the
  earlier `model-v1-monthly-provisional-v1` policy that still governs the
  retained two-series (`CPIAUCSL`/`UNRATE`) DM1 publication under
  `data/derived/` (see `data/README.md` and
  `resources/history/dm1-v1/` for that lineage's own config and evidence).
  Those are the only two generations the repository retains; no v2–v4
  artifacts are checked in.
- **`monthly`** matches `grid_cadence: "ME"` at the envelope level: every
  one of the 432 origins is a completed calendar month end.
- **`native-level`**: every series entry has `include_level: true,
  include_mom: false, include_yoy: false`; there are no MoM or YoY columns in
  this preview (confirmed by `data/README.md` and by the feature manifest's
  464 columns being exactly `origin + policy_id + 33 × 14 level-only suffix
  fields`, with no `__mom__`/`__yoy__` column names present).
- **`v1`** is a trailing revision marker on this specific "monthly
  native-level" policy shape. Nothing in the code parses the identifier:
  `policy_id` is pinned by hash (`derived._policy_hash`) and matched as a
  filename literal in `ci/check_csv_quality.py`, so this segment carries no
  machine-checked meaning.

This string is the load-bearing identity threaded through the active
pipeline: it is `config/feature_policy.json`'s `feature_policy.policy_id`; it
names the two active files under `data/derived-v5/`
(`master_features_source-preview-v5-monthly-native-level-v1.{csv,manifest.json}`);
it is echoed back as `policy_id` and `derivation_identity.policy_id` inside
the feature manifest; and `ci/check_csv_quality.py` hard-codes the literal
active filenames containing it, distinct from the legacy filenames carrying
the older `model-v1-monthly-provisional-v1` policy ID.
