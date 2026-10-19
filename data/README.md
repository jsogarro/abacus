# Abacus data dictionary

ALFRED source snapshots preserve native series values, observation dates and
vintage history. The active publication is the provisional
`source-preview-v5-monthly-native-level-v1` source preview under `data/derived-v5/`.
It contains 33 native-level source channels on a 432-origin month-end grid.
The selected source snapshot retains 689,671 raw observations: 686,092 finite
events and 3,579 missing or withdrawn states. Per-channel availability is
reported by the manifests and notebook. The notebook reads only the active
feature CSV.

These wire contracts describe the format; they do not by themselves attest to
source qualification. The [offline CSV quality checks](#offline-csv-quality-checks)
below validate supplied snapshots and both active and retained artifacts against
these contracts. A requested observation window does not imply complete vintage
coverage; missing and withdrawn states remain explicit.

## File relationships

The following is the format reference for the data root. Paths are relative to
the explicit data root. Angle brackets denote placeholders.

```text
data/
├── README.md
├── alfred/
│   └── <purpose>/
│       ├── selection.csv
│       └── snapshots/
│           └── <acquisition_sha256>/
│               ├── manifest.csv
│               ├── observations.csv
│               └── receipts.csv
└── _raw/
    └── alfred/
        └── <entity_sha256>.body    (optional local original response body)
```

`selection.csv` identifies one exact snapshot. Its `snapshot_id` equals the
manifest's `acquisition_artifact_sha256` and the snapshot directory name; it is
not a date or a “newest file” instruction. Its `manifest_sha256` binds the exact
bytes of `manifest.csv`. That manifest binds the observation and receipt files.
The optional raw-body location is derived from a digest, never an arbitrary
path stored in a receipt.

`purpose` is `model_v1` for the active source preview. The current source
request selects 33 channels in order: 29 retained Part C entries,
`CPIAUCNS`, and `CPILFENS`, `CPIUFDNS`, and `CPIENGNS`. No cadence-probe panel,
target output, model node count, or training/inference activation is part of
this publication. A registry entry or requested date range is not evidence of
complete acquired or usable coverage.

## Active source-preview publication

The active pair is:

```text
data/derived-v5/master_events.csv
data/derived-v5/master_events.manifest.json
data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv
data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.manifest.json
```

The source request is 1990-01-01 through 2025-12-31 with full ALFRED real-time
bounds. The feature grid is 432 completed month ends from 1990-01-31 through
2025-12-31. The feature CSV has 464 columns: `origin`, `policy_id`, and 14
fields for each of the 33 native level channels. There are no MoM or YoY
columns in this preview.

Each level channel has these fields:

| Suffix | Meaning |
| --- | --- |
| `source`, `units`, `adjustment` | Provider identity and native units/seasonal-adjustment labels. |
| `value` | The selected native level, nullable when unavailable. |
| `period_start`, `period_end`, `known_at`, `version` | Economic interval and selected source-vintage provenance. |
| `economic_age_days`, `release_age_days` | Ages relative to the displayed origin under the declared availability convention. |
| `missing` | Explicit unavailable-state flag; no stale-vintage substitution or imputation. |
| `observed_count`, `observed_span_days`, `coverage` | Alignment and source-coverage detail; not a completeness certificate. |

`CPIAUCNS__level__value` is the NSA CPI index-level diagnostic used by the
notebook. Its native units are `Index 1982-1984=100`; it is not multiplied by
100 and is not labeled as a percentage. The three Route A channels and the 29
retained Part C channels keep their own registry-declared native units, including
seasonal-adjustment exceptions.

The active event sidecar reports the exact source event row count and each
source's finite/missing/withdrawn event coverage. The active feature sidecar
reports 432 total origins and the available/missing count for each level channel.
Use those sidecars as the source of truth rather than inferring complete history
from the requested dates.

TCU and PI are mechanically excluded under the supplied document's NSA rule;
their raw Part C rows remain traceable in the contract evidence but are not
active channels. All active sources remain pending source qualification.

## Historical DM1 snapshot (compatibility only)

The following snapshot and derived files are retained for replay of the older
DM1 publication. They are not the active notebook input. The snapshot was
acquired from ALFRED on 2026-09-13
and replayed successfully through the typed `SnapshotStore` reader. The offline
CSV gate also passed over the materialized bytes with no exemptions. This is
engineering acquisition and validation evidence; scientific qualification is
still pending for both selected series.

```text
data/alfred/model_v1/selection.csv
data/alfred/model_v1/snapshots/369d461f91e0794ee56a31a4bc4b0eacf20b211672bb70ec570c30c86bdc92e0/manifest.csv
data/alfred/model_v1/snapshots/369d461f91e0794ee56a31a4bc4b0eacf20b211672bb70ec570c30c86bdc92e0/observations.csv
data/alfred/model_v1/snapshots/369d461f91e0794ee56a31a4bc4b0eacf20b211672bb70ec570c30c86bdc92e0/receipts.csv
```

The snapshot contains 2,899 raw observation rows: 2,057 for `CPIAUCSL` and
842 for `UNRATE`. The state-aware view contains 2,870 finite rows and 29
explicit `withdrawn` rows for `CPIAUCSL`; no stale value is substituted for a
withdrawal. These 2,899 rows are raw observation/vintage history, not a feature
frame and not origin rows. The receipt file contains four successful provider
receipts, and the optional original response bodies remain local under
`_raw/alfred/`.

Per-series qualification remains `pending` until the historical publication
timing, earliest usable vintage, accessible history and origin coverage,
original/revised examples, and source-rights checks are completed. The
configuration continues to preserve the monthly CPI level, separately labeled
MoM and YoY transformations, and the existing monthly YoY horizon-1
development default.

## Historical DM1 artifacts (compatibility only)

`src/abacus_core/derived.py` has two deliberately different output grains. The
historical paths below are retained provisional development artifacts. Their
event master contains 2,899 rows (2,870 finite and 29 withdrawn), and their
feature master contains 420 origins and 76 columns. Exact file hashes and
generation provenance are in their sidecars, separately from the raw snapshot's
identity.

| Published path | Shape and status |
| --- | --- |
| `data/derived/master_events.csv` | Long, release/version/state history. One row per validated source event identity; the sidecar is the authority for the final row count. |
| `data/derived/master_events.manifest.json` | Canonical v2 JSON sidecar for the event CSV. |
| `data/derived/master_features_model-v1-monthly-provisional-v1.csv` | Wide origin frame. One row for each of the 420 explicit month-end origins from 1990-01-31 through 2024-12-31, retaining rows whose channels are missing. |
| `data/derived/master_features_model-v1-monthly-provisional-v1.manifest.json` | Canonical v2 JSON sidecar for the feature CSV. |

The versioned policy is `model-v1-monthly-provisional-v1`. Its envelope has
`status: provisional`, `training_approved: false`, `purpose: model_v1`, and a
UTC `ME` origin grid. It selects only the pinned ALFRED `model_v1` snapshot's
`CPIAUCSL` and `UNRATE` declarations, in that order:

| Series | Retained channels | Units / adjustment | Selection |
| --- | --- | --- | --- |
| `CPIAUCSL` | `level`, `mom`, `yoy` | Level: `Index 1982-1984=100`; changes: `fraction`; `Seasonally Adjusted` | `latest_available` completed monthly state at each origin |
| `UNRATE` | `level` | `Percent`; `Seasonally Adjusted` | `latest_available` completed monthly state at each origin |

The policy does not add cadence probes, other registry entries, EDGAR, SPF,
WRDS or alternative feeds. Scientific qualification, final target/horizon
approval and model training remain outside this provisional publication.

Across the 420 retained origins, CPI level and UNRATE level each have 419
available values, CPI MoM has 418, and CPI YoY has 407. The initial unavailable
history remains missing: respectively 1, 1, 2, and 13 rows. No origin is removed
and no missing value is imputed.

### Grain and provenance boundaries

| Layer | Grain | What must not be inferred |
| --- | --- | --- |
| Source snapshot (`observations.csv`) | Provider observation label × vintage-validity interval, retaining raw scalar tags and missing markers | It is not a feature frame, a simultaneous release table or an origin grid. |
| `master_events.csv` | Normalized economic interval × `known_at` × version, with source metadata and explicit state | A release/version row is not an origin row; `known_at` is the declared next-day UTC boundary, not a verified publication instant. |
| `master_features_*.csv` | One wide row per forecast origin | Different series may have different latest economic periods on one origin; they were not released simultaneously. |

Features are reconstructed independently from each source at each origin and
then placed on that origin row. Never join `master_events` to
`master_features` by economic month: their grains are release/version history
and forecast origin, respectively. No labels, scaling, imputation, train/test
split, graph fitting or forecasting are present in either master.

### `master_events.csv` — stateful v2, 10 columns

The published real DM1 event artifact uses policy ID `master-events-v2` and
manifest schema `abacus-master-manifest-v2`. Rows are sorted deterministically;
identical event identities are deduplicated, while conflicting duplicates fail.
The identity key is `(series, period_start, period_end, known_at, version)`.

| # | Column | Type / nullability | Meaning |
| --- | --- | --- | --- |
| 1 | `series` | Text, required | Source series ID. |
| 2 | `period_start` | Date, required | Inclusive economic interval start. |
| 3 | `period_end` | Date, required | Inclusive economic interval end. |
| 4 | `known_at` | UTC timestamp, required | Effective availability under `realtime_start + 1 calendar day at 00:00 UTC`; not a claimed source release timestamp. |
| 5 | `value` | Nullable finite float | Finite value when `state=finite`; empty when the state is masked. |
| 6 | `version` | Text, required | Source vintage/version identity. |
| 7 | `source` | Text, required | Source provider identity, `ALFRED` for this policy. |
| 8 | `units` | Text, required | Physical source units, such as `Index 1982-1984=100` or `Percent`. |
| 9 | `adjustment` | Text, required | Source seasonal-adjustment label. |
| 10 | `state` | Text enum, required | Exactly `finite`, `missing` or `withdrawn`. |

`finite` requires a finite `value`. `missing` and `withdrawn` require an
empty `value`; they are explicit states, not a permission to fill or revive an
older finite version. A `withdrawn` row records a later explicit withdrawal of
a formerly finite observation. The state tag is distinct from the feature
`missing` boolean below.

### Historical `master_features_model-v1-monthly-provisional-v1.csv` — 76 columns

The fixed columns are `origin` (required calendar-month-end date) and
`policy_id` (required text, always `model-v1-monthly-provisional-v1`). The
remaining names are generated as `<SERIES>__<channel>__<field>` from the
historical policy. Historical channel instances are `CPIAUCSL__level__*`,
`CPIAUCSL__mom__*`, `CPIAUCSL__yoy__*`, and `UNRATE__level__*`.
Every implemented suffix is listed here; the same field semantics apply to
each selected series/channel.

#### Level channel suffixes (14 per selected level)

| Suffix | Type / nullability | Meaning |
| --- | --- | --- |
| `source` | Text, required | Source identity for the selected record. |
| `units` | Text, required | Channel units: native level units. |
| `adjustment` | Text, required | Source seasonal-adjustment label. |
| `value` | Nullable finite float | Latest eligible level, or empty when unavailable. |
| `period_start` | Nullable date | Selected economic interval start. |
| `period_end` | Nullable date | Selected economic interval end. |
| `known_at` | Nullable UTC timestamp | Selected version's effective availability. |
| `version` | Nullable text | Selected source version. |
| `economic_age_days` | Nullable nonnegative integer | Calendar days from selected period end to the origin. |
| `release_age_days` | Nullable integer | Days from selected `known_at` to the origin under the UTC convention. |
| `missing` | Boolean (`1`/`0`) | Whether the level value is unavailable at this origin. |
| `observed_count` | Required nonnegative integer | Count supplied to the selected alignment result; `latest_available` is one when finite. |
| `observed_span_days` | Required nonnegative integer | Inclusive span represented by the selected observation(s). |
| `coverage` | Text, required | Coverage/attrition label; it does not certify complete calendar coverage. |

#### MoM and YoY channel suffixes (23 per selected change)

| Suffix | Type / nullability | Meaning |
| --- | --- | --- |
| `source` | Text, required | Source identity for the selected numerator/denominator history. |
| `units` | Text, required | Always `fraction` for these change channels. |
| `adjustment` | Text, required | Source seasonal-adjustment label. |
| `value` | Nullable finite float | Exact fractional change, or empty when an operand is unavailable/invalid. |
| `period_start` / `period_end` | Nullable date | Derived output interval, normally the numerator interval. |
| `known_at` | Nullable UTC timestamp | Derived availability when the change is usable; based on the operand availabilities. |
| `version` | Nullable text | Derived version, retaining the numerator/denominator versions when usable. |
| `numerator_period_start` / `numerator_period_end` | Nullable date | Exact numerator economic interval. |
| `numerator_known_at` | Nullable UTC timestamp | Exact numerator availability. |
| `numerator_version` | Nullable text | Exact numerator version. |
| `numerator_value` | Nullable finite float | Exact numerator level operand. |
| `denominator_period_start` / `denominator_period_end` | Nullable date | Exact lagged denominator interval. |
| `denominator_known_at` | Nullable UTC timestamp | Exact denominator availability when present. |
| `denominator_version` | Nullable text | Exact denominator version when present. |
| `denominator_value` | Nullable finite float | Exact denominator level operand when present. |
| `economic_age_days` | Nullable nonnegative integer | Calendar age of the derived numerator interval at the origin. |
| `release_age_days` | Nullable integer | Days from derived availability to the origin. |
| `missing` | Boolean (`1`/`0`) | Whether the change value is unavailable. |
| `missing_reason` | Nullable text | Shared transformation/state reason, such as `missing_denominator`, `nonpositive_denominator`, `nonpositive_numerator`, `missing_numerator` or a state-specific missing numerator reason. |
| `coverage` | Text, required | Operand availability/attrition label. |

For CPI changes, `t` is the latest eligible completed CPI month whose state is
finite at the origin, not automatically the origin month. The exact formulas
are:

```text
CPIAUCSL__mom__value = CPI[t] / CPI[t-1 calendar month] - 1
CPIAUCSL__yoy__value = CPI[t] / CPI[t-12 calendar months] - 1
```

The result stays a fraction (for example, `0.05`, not `5`). The denominator
must be the exact calendar-month operand. Its period, version, availability and
value are retained alongside the numerator. A missing or nonpositive required
operand produces an explicit missing row; there is no interpolation,
forward-fill, stale-vintage substitution, imputation or shift to another
denominator. Origins remain in the frame and attrition is reported through the
channel's `missing`, `missing_reason` and manifest coverage fields.

### Master manifest sidecars

Both published real artifacts use canonical JSON sidecars with the exact
`MasterManifestV2` fields below. JSON booleans remain JSON `true`/`false`; the
CSV boolean fields use `1`/`0` as described above.

| Field | Type / meaning |
| --- | --- |
| `schema_id` | Exactly `abacus-master-manifest-v2` for the stateful provisional publication. |
| `dataset` | `master_events` or `master_features`. |
| `policy_id` | `master-events-v2` for events, or `model-v1-monthly-provisional-v1` for features. |
| `derivation_identity` | Nested identity object defined below. |
| `generated_at_utc` | Explicit UTC generation timestamp; provenance only, never a forecast origin. |
| `fixture` | `false` for the published real provisional outputs. |
| `development_status` | Exactly `provisional_development` for the published real outputs. |
| `training_approved` | `false`; the manifest cannot authorize model training. |
| `row_count` | Number of CSV data rows, excluding the header. |
| `column_count` | Number of CSV columns. |
| `columns` | Ordered column-name list; must equal `column_specs` names. |
| `column_specs` | Ordered `{name, kind}` object list defining each CSV scalar type. |
| `file_sha256` | SHA-256 of the exact canonical CSV bytes, including header, quoting and LF endings. |
| `coverage` | Nonempty per-series/channel attrition records defined below. |

`derivation_identity` is `MasterDerivationIdentityV1`:

| Field | Meaning |
| --- | --- |
| `schema_id` | Exactly `abacus-master-derivation-identity-v1`. |
| `dataset` | Must match the enclosing manifest. |
| `source_snapshots` | Ordered objects `{source, snapshot_id}`; `snapshot_id` is the 64-hex acquisition identity of the pinned source snapshot. |
| `policy_id` | Must match the enclosing manifest. |
| `policy_sha256` | Canonical hash of the typed feature policy; for events, the canonical `{"schema_id":"abacus-master-events-policy-v2","policy_id":"master-events-v2"}` identity. |
| `config_sha256` | Materializer binding hash over the canonical source configuration identity and full feature-policy envelope. |
| `code_sha256` | Digest of the loaded Abacus package source used for derivation. |
| `environment_sha256` | Digest of the runtime identity (Python, NumPy, pandas and Pydantic versions). |

`column_specs[].kind` is one of the implemented typed kinds: `date`, `utc`,
`text`, `float`, `int`, `bool`, `nullable_date`, `nullable_utc`,
`nullable_text`, `nullable_float` or `nullable_int`.
`coverage[]` has exactly `series`, `metric`, `total_rows`, `available_rows` and
`missing_rows`; `metric` is `events`, `level`, `mom` or `yoy`, and
`available_rows + missing_rows = total_rows`. The source snapshot's own
manifest remains the authority for its economic-content, acquisition-artifact,
resource and receipt hashes; the master sidecar binds that snapshot through
`source_snapshots[].snapshot_id` and the derivation hashes above.
For `metric: events`, available rows are `state=finite` and missing rows are
the explicit `missing` or `withdrawn` states. Feature metrics count origins
with a false or true channel `missing` flag.

Nullable master CSV cells are quoted empty strings only where the corresponding
`column_specs` kind is nullable. Required cells cannot be empty; the literal
text `null` is not a null marker. This is separate from source
`observations.csv`, where `raw_value_type` is the explicit `str`, `int`,
`float` or `null` tag and `raw_value` preserves the provider scalar evidence.

## Encoding and scalar conventions

The four source CSV schemas use UTF-8 without a byte-order mark, comma delimiters, LF
record endings and `QUOTE_ALL`: every header and cell is enclosed in double
quotes, with embedded double quotes doubled. Headers must match the tables
below exactly, including order and case. Extra, missing or duplicate columns,
malformed quoting and wrong row widths are invalid. Counts exclude headers.

Read cells as text before applying their declared types. Disable automatic
NA, number and date inference. Do not strip or rewrite raw strings. JSON cells
contain a single canonical JSON object: sorted keys, compact separators, ASCII
escapes and finite numbers. CSV quoting is applied around the encoded JSON.
Duplicate JSON keys are invalid. Strict manifest and request objects reject
unknown properties; sanitized provider payloads retain unknown properties.

| Type used below | Representation and constraints |
| --- | --- |
| Series ID | Exact string matching `[A-Z][A-Z0-9_]{0,63}`; no whitespace repair. |
| SHA-256 | Exactly 64 lowercase hexadecimal characters; a digest, not a URL or path. |
| Date | Real calendar date in exact `YYYY-MM-DD` form. Bounds are inclusive and ordered. Preserve `9999-12-31` as a date string. |
| Integer | Base-10 integer text in CSV; a JSON integer in manifest/request objects. No boolean, floating-point or numeric-string substitution in those objects. Counts and indexes are nonnegative unless a stricter bound is stated. |
| Float | Finite Python `repr` spelling in a tagged CSV value. NaN and positive/negative infinity are invalid. |
| Receipt UTC time | `YYYY-MM-DDTHH:MM:SS.ffffffZ`, with exactly six fractional digits on the CSV wire. The decoded boundary accepts `Z` or `+00:00`, with zero to six fractional digits, and normalizes to this spelling. |
| Archive UTC time | ISO timestamp serialized by `ArchiveManifestV1` inside JSON; UTC is explicit, but a six-digit fraction is not required. Its accepted input uses `Z` or `+00:00`, with zero to six fractional digits. |
| JSON object | Finite, uniquely keyed JSON data; maximum nesting depth 64 at the common JSON boundary. Preserve the distinction between strings, integers, floats, booleans and null in provider evidence. |

Every CSV column is required. A quoted empty cell (`""`) represents null only
for `raw_value` with the `null` tag, or for the nullable receipt status/digest
described below. A blank required identifier, date, tag, JSON object, count or
digest is invalid. JSON null is the literal `null`, not an empty string.
Constructor defaults described below are concrete values in serialized
envelopes; they are not permission to leave CSV cells blank.

## `selection.csv` — one row

Column order is `CSV_SELECTION_COLUMNS_V1`.

| # | Column | Type / nullability | Meaning |
| --- | --- | --- | --- |
| 1 | `schema_id` | Required string | Exactly `abacus-csv-selection-v1`. |
| 2 | `snapshot_id` | Required SHA-256 | Full acquisition identity of the selected snapshot; resolves the directory shown above. |
| 3 | `manifest_sha256` | Required SHA-256 | Hash of the finished `manifest.csv` bytes, including header, quoting and LF endings. |

## `manifest.csv` — one row

Column order is `CSV_MANIFEST_COLUMNS_V1`.

| # | Column | Type / nullability | Meaning |
| --- | --- | --- | --- |
| 1 | `schema_id` | Required string | Exactly `abacus-csv-snapshot-manifest-v1`; must also match the JSON envelope's schema ID. |
| 2 | `manifest_json` | Required JSON object | Canonical `CsvSnapshotManifestV1` envelope, whose fields are described below. |

### Manifest envelope

Field paths in this section are relative to `manifest_json`. `[]` denotes
each member of a JSON array. Objects and array members are non-null. There
are no free-form extra fields in the envelope or its nested models.

| Field | Type / nullability | Meaning |
| --- | --- | --- |
| `schema_id` | Fixed string | `abacus-csv-snapshot-manifest-v1`. |
| `archive` | Object | Existing archive envelope, including the exact acquisition request. |
| `source` | Object | Fixed native ALFRED source semantics; defaults to the values below. |
| `declarations` | Nonempty array | References to centrally validated series declarations, exactly in requested-series order. |
| `config_sha256` | SHA-256 | Configuration identity. The central configuration digest covers both registry and macro contract JSON objects; object-key/whitespace order is immaterial, array order matters. |
| `resource_sha256` | SHA-256 | Fingerprint of the supplied resources. A recorded commitment does not establish access to undistributed source documents or their complete context. |
| `source_code_sha256` | SHA-256 | Recorded source-code fingerprint for acquisition provenance. It does not itself establish validator compatibility or require a new acquisition when code changes. |
| `versions` | Object | Serializer, normalizer and row-schema identifiers below. |
| `date_provenance` | Object | Exact date-only availability policy and explicit absence of a verified release timestamp. |
| `series_counts` | Nonempty array | Per-series totals and page records, exactly in requested-series order. |
| `files` | Object | Exactly two commitments, keyed by `observations.csv` and `receipts.csv`. |
| `economic_content_sha256` | SHA-256 | Identity of normalized economic content and missingness; see identity rules below. |
| `acquisition_artifact_sha256` | SHA-256 | Identity of acquisition scope and receipt evidence; equals the selector's `snapshot_id`. |

### Archive, request and operational options

| Field | Type / nullability | Meaning |
| --- | --- | --- |
| `archive.schema_id` | Fixed string | `abacus-archive-manifest-v1`. |
| `archive.request` | Object | Acquisition scope; does not contain credentials. |
| `archive.retrieved_at_utc` | Archive UTC time | Latest successful receipt time across metadata and all observation pages. A read/replay time cannot replace it. |
| `archive.raw_observation_count` | Integer, ≥ 0 | Total raw vintage rows, including genuine missing rows, across all requested series. It is not the number of finite events or unique economic periods. |
| `archive.availability_convention` | Fixed string | `alfred_realtime_start_next_day_utc`. |
| `archive.request.schema_id` | Fixed string | `abacus-acquisition-request-v1`. |
| `archive.request.provider` | Fixed string | `ALFRED`. |
| `archive.request.purpose` | String enum | `model_v1` (constructor default) or `cadence_probes`; identifies the declared selection purpose. |
| `archive.request.series_ids` | Nonempty array of unique series IDs | Ordered requested panel. Declaration references, counts, observations and receipts must agree with it. |
| `archive.request.observation_start` | Date | Inclusive lower bound on provider observation labels; required, with no inferred history extension. |
| `archive.request.observation_end` | Date | Inclusive upper bound on provider observation labels; must not precede the start. Requested scope does not establish coverage. |
| `archive.request.realtime_start` | Date | Exactly `1776-07-04` in this CSV contract: full-archive request lower bound. |
| `archive.request.realtime_end` | Date | Exactly `9999-12-31` in this CSV contract: full-archive request upper bound. |
| `archive.request.options` | Object | Bounded acquisition settings; defaults below. These do not change native series units or authorize fitting. |
| `archive.request.options.timeout` | Finite number, 0 < value ≤ 120 | Request timeout in seconds; default `30.0`. An integer input is normalized to a float. |
| `archive.request.options.retries` | Integer, 0–5 | Retry allowance after an initial attempt; default `2`. |
| `archive.request.options.page_limit` | Integer, 1–100000 | Maximum requested raw rows per observation page; default `100000`. |

### Source, declaration references and versions

All source fields are fixed, non-null values. A full-archive request names a
retrieval scope; it does not certify that ALFRED contains every original release.

| Field | Type / value | Meaning |
| --- | --- | --- |
| `source.provider` | String `ALFRED` | Archive provider. |
| `source.api_origin` | String `https://api.stlouisfed.org/fred` | Fixed query-free API origin. |
| `source.metadata_endpoint` | String `series` | Endpoint for series metadata receipts. |
| `source.observations_endpoint` | String `series/observations` | Endpoint for observation-page receipts. |
| `source.output_type` | Integer `1` | Native observations by real-time validity period within the full requested archive scope. |
| `source.units` | String `lin` | API transformation setting for native, untransformed values. This is not a physical unit. |
| `source.archive_mode` | String `full_vintage` | Retain supplied vintage history rather than a latest-value slice. |
| `source.value_semantics` | String `native_untransformed` | No feature transformation or provider frequency aggregation is represented by these source values. |
| `declarations[].series` | Series ID | Registry declaration being referenced; must match the corresponding requested series. |
| `declarations[].declaration_sha256` | SHA-256 | `declaration_sha256_v1` commitment to the complete validated declaration, using the `abacus-declaration-reference-v1` projection. The manifest stores the reference, not a replacement declaration. |
| `versions.serializer` | String `abacus-csv-utf8-lf-v1` | CSV byte-format contract. |
| `versions.normalizer` | String `abacus-alfred-normalizer-v1` | Interpretation of raw observations as economic events. |
| `versions.observations` | String `abacus-csv-observations-v1` | Six-column observation schema. |
| `versions.receipts` | String `abacus-csv-receipts-v1` | Eleven-column receipt schema. |
| `versions.selection` | String `abacus-csv-selection-v1` | Three-column selector schema. |

### Date provenance

These fixed values preserve the meaning of
`abacus_core.alfred_types.DateProvenance`.

| Field | Type / value | Meaning |
| --- | --- | --- |
| `date_provenance.raw_realtime_start_source` | String `ALFRED date-only realtime_start` | Origin of the raw vintage date. |
| `date_provenance.precision` | String `day` | Source vintage precision; no time of day is verified. |
| `date_provenance.known_at_policy` | String `realtime_start + 1 calendar day at 00:00 UTC` | Conservative effective availability convention. |
| `date_provenance.verified_source_release_timestamp` | Always JSON null | No verified actual publication timestamp is supplied. |
| `date_provenance.verified_source_release_timestamp_status` | String `absent_unverified` | Explicit qualification of that absent timestamp. |
| `date_provenance.scoring_truth_policy` | String `earliest supplied archive, not certified original release` | Earliest supplied vintage cannot by itself certify original-release truth. |

### Series counts, pages and file commitments

| Field | Type / nullability | Meaning |
| --- | --- | --- |
| `series_counts[].series` | Series ID | Series to which this count record belongs. |
| `series_counts[].metadata_receipt_count` | Integer `1` | Exactly one metadata receipt per requested series. |
| `series_counts[].observation_count` | Integer, ≥ 0 | Raw observation rows for this series, including all retained vintages and missing markers. |
| `series_counts[].pages` | Nonempty array | One count record per observation-page receipt; even a zero-row shape requires a page record. |
| `series_counts[].pages[].page_index` | Integer, ≥ 0 | Contiguous zero-based page number within the series. |
| `series_counts[].pages[].offset` | Integer, ≥ 0 | Number of rows preceding this page: zero initially, then cumulative prior page row counts. |
| `series_counts[].pages[].row_count` | Integer, ≥ 0 | Raw rows in this page; must agree with its payload's observation array. |
| `series_counts[].pages[].total_count` | Integer, ≥ 0 | Total raw rows declared for the whole series request; equals `observation_count` on every page. |
| `files["observations.csv"]` | Object | Commitment to the exact observation file. |
| `files["observations.csv"].sha256` | SHA-256 | Digest of all observation-file bytes. |
| `files["observations.csv"].byte_count` | Integer, ≥ 1 | File length in bytes, including the header and CSV encoding. |
| `files["observations.csv"].row_count` | Integer, ≥ 0 | Data rows, excluding the header; equals `archive.raw_observation_count`. |
| `files["receipts.csv"]` | Object | Commitment to the exact receipt file. |
| `files["receipts.csv"].sha256` | SHA-256 | Digest of all receipt-file bytes. |
| `files["receipts.csv"].byte_count` | Integer, ≥ 1 | File length in bytes, including the header and CSV encoding. |
| `files["receipts.csv"].row_count` | Integer, ≥ 0 | One metadata row plus one row per observation page, summed across series. |

Within each series, page row counts sum to `observation_count`. Across series,
observation counts sum to both the archive total and the observation-file row
count. Metadata counts plus page counts sum to the receipt-file row count.
These arithmetic checks on declarations do not verify actual file contents.
Zero is a representable count, not proof that required data or usable history
exists.

## `observations.csv` — all raw vintage rows

Column order is `CSV_OBSERVATION_COLUMNS_V1`. Rows are ordered first by the
requested series order, then ascending `date`, `realtime_start`, `realtime_end`.
There is no per-row schema ID; the manifest identifies the schema.

| # | Column | Type / nullability | Meaning |
| --- | --- | --- | --- |
| 1 | `series` | Required series ID | Joins the request, declaration reference, counts and receipt evidence. |
| 2 | `date` | Required date | Provider observation label for the economic period or point; not a release or retrieval date. Interpret it using the declaration's `period_policy`. |
| 3 | `realtime_start` | Required date | First date in the provider's inclusive validity interval for this vintage. Determines the effective next-day availability convention. |
| 4 | `realtime_end` | Required date | Last date in that validity interval; must be ≥ `realtime_start`. `9999-12-31` is the preserved open upper bound. |
| 5 | `raw_value_type` | Required string enum | Exactly `str`, `int`, `float` or `null`; preserves the original JSON scalar type. |
| 6 | `raw_value` | Tagged scalar; conditionally null | Exact raw string, decimal integer, finite float spelling, or empty cell with tag `null`. Numeric meaning uses the physical units of `series`, listed below. |

The natural key is `(series, date, realtime_start)`. The same observation date
with a different `realtime_start` is a distinct vintage and must be retained.
Repeating a natural key is invalid even when the values agree; changing only
`realtime_end` does not create another valid version. Full raw-row duplicate
and conflicting-value checks also apply. Never deduplicate by observation date
or select the latest vintage as a substitute for an archive.

The following are **scalar-format illustrations**, not acquired observations:

| `raw_value_type` | CSV cell for `raw_value` | Meaning |
| --- | --- | --- |
| `str` | `"100.00"` | Numeric string, with spelling preserved. |
| `int` | `"100"` | JSON integer, distinct raw evidence from the string above. |
| `float` | `"100.0"` | JSON float, also retained as a distinct raw type. |
| `str` | `"."` | Genuine ALFRED missing-value marker. |
| `null` | `""` | Genuine JSON null, preserved separately from the dot marker. |

A blank string with tag `str` is not the null representation and is not a
usable numeric observation. `"null"` and `"NaN"` strings are not missing-value
aliases. Boolean values, malformed numbers and nonfinite numbers are invalid.
The decoded row envelope preserves raw scalar types; numeric interpretation
and historical validity also require central ALFRED normalization.

Ordinary missing rows remain in raw data and counts even when no finite event
is emitted for them. The normalizer rejects overlapping validity intervals,
gaps between successive finite versions, a missing/withdrawn version after a
finite one, and a finite history whose terminal validity end is not
`9999-12-31`. Do not fill, drop, replace or truncate such evidence to make it
appear acceptable. Preserve negative values when valid for the series; zero
is a value, not a missing marker.

### Explicit ALFRED state history

The native six-column `EVENT_COLUMNS` frame remains the finite-value consumer
view. The shared state-aware view adds `state` with one of `finite`, `missing`
or `withdrawn`. Its rows retain `series`, `period_start`, `period_end`,
`known_at`, `version`, `date`, `realtime_start`, `realtime_end` and the raw
value evidence. A finite row has a finite `value`; a `missing` or `withdrawn`
row has a masked `value` and preserves the provider's `.` or JSON-null marker
in `raw_value`.

`missing` identifies an unavailable observation before a finite disclosure.
`withdrawn` identifies a later explicit withdrawal of an observation that had
previously been finite. At an inclusive `known_at` cutoff, as-of selection
returns the withdrawn row as an explicit masked state and never carries an
older value forward. A later finite repost becomes available only at its own
`known_at`. The complete state history is available separately from the
legacy finite view. `validate_events` remains finite-only; state-aware frames
use `validate_tombstone_events`.

Withdrawal representation is an engineering contract. Its interaction with
first-disclosed label semantics, including a withdrawn first release, remains
a pending M1 scoring-policy question and is not resolved by this dictionary.

## `receipts.csv` — metadata and observation-page evidence

Column order is `CSV_RECEIPT_COLUMNS_V1`. Within requested-series order, the
metadata receipt comes first, followed by observation pages in ascending
`page_index`. The manifest supplies the schema identity.

| # | Column | Type / nullability | Meaning |
| --- | --- | --- | --- |
| 1 | `receipt_id` | Required string | Exactly `SERIES:ROLE:PAGE`, for example `CPIAUCSL:metadata:0`; unique across the snapshot. |
| 2 | `series` | Required series ID | Requested series owning the response. |
| 3 | `role` | Required string enum | `metadata` or `observations`. |
| 4 | `page_index` | Required integer, ≥ 0 | Zero for metadata; contiguous zero-based page index for observations within this series. |
| 5 | `endpoint` | Required string enum | `series` for metadata or `series/observations` for observation pages; no origin, credentials or query string. |
| 6 | `request_json` | Required JSON object | Sanitized request parameters only, described below. It is not a nested `{endpoint, params}` object. |
| 7 | `retrieved_at_utc` | Required receipt UTC time | Actual successful response retrieval time. Each receipt retains its own timestamp. |
| 8 | `status_code` | Integer 200–299, or empty cell | Successful HTTP status when recorded. Empty means unavailable status, not success inferred from a missing code; the envelope allows null independently of body kind. |
| 9 | `body_kind` | Required string enum | `http_entity_bytes`, `unavailable_legacy_json` or `withheld_sensitive_entity`; see body evidence below. |
| 10 | `entity_sha256` | Conditionally required SHA-256 | Required exactly when `body_kind` is `http_entity_bytes`; otherwise an empty cell. Commits to decoded HTTP entity bytes, not compressed transport bytes or reserialized JSON. |
| 11 | `payload_json` | Required JSON object | Detached, sanitized provider response, retaining metadata or all rows for one page and safe unknown fields. It is not just the flattened observation rows. |

### Request JSON field dictionary

All listed fields are non-null. Metadata requests contain exactly `series_id`
and `file_type`. Observation requests contain exactly the ten fields below;
the two metadata fields are also part of that request shape. Unknown request
keys are invalid. Credentials and authentication headers are never serialized,
including placeholders for removed credentials.

| Field within `request_json` | Role | Type / value and meaning |
| --- | --- | --- |
| `series_id` | Both | Series ID; equals the enclosing receipt's `series`. |
| `file_type` | Both | String `json`; provider response format. |
| `observation_start` | Observations | Date; same inclusive lower observation bound as the archive request. |
| `observation_end` | Observations | Date; same inclusive upper observation bound as the archive request. |
| `realtime_start` | Observations | String `1776-07-04`; full-archive lower real-time bound. |
| `realtime_end` | Observations | String `9999-12-31`; full-archive upper real-time bound. |
| `output_type` | Observations | Integer `1`; raw observations with validity intervals. |
| `limit` | Observations | Integer 1–100000; requested maximum rows on this page, consistent with the archive's `options.page_limit`. |
| `offset` | Observations | Integer ≥ 0; count of preceding raw rows, not the page number. |
| `sort_order` | Observations | String `asc`; ascending provider order. |

This request schema has no `units`, `frequency` or `aggregation_method` key.
The separate source identity records `lin` and `native_untransformed`.

### Provider payload field dictionary

`payload_json` is a preserved provider object, not a closed metadata schema.
The tables describe the fields consumed by the existing source interpretation
and the retained title field. Provider fields can be absent where stated;
their absence is not permission to invent values. Strict page/request/registry
checks remain separate from acceptance of a JSON object by `CsvReceiptV1`.

| Metadata payload field | Type / presence | Meaning |
| --- | --- | --- |
| `seriess` | Required array of exactly one object | Provider's spelling of the series-metadata collection. |
| `seriess[].id` | Nonempty series ID when present | Provider series identity; must agree with the request when supplied. |
| `seriess[].title` | Provider text when supplied | Descriptive series name; retain it as evidence, not a qualification flag. |
| `seriess[].frequency_short` | Nonempty string when present | `D`, `W`, `M` or `Q`; must agree with the declaration and full frequency label. |
| `seriess[].frequency` | Nonempty string when present | Provider cadence and labeling convention, such as `Weekly, Ending Saturday` or `Monthly, End of Period`. |
| `seriess[].units` | Nonempty string when present | Physical units/index base of values; must agree with the declaration when supplied. This differs from the API's `lin` setting. |
| `seriess[].seasonal_adjustment` | Nonempty string when present | Provider adjustment description; must agree with the declaration when supplied. |

The existing metadata interpreter permits partial metadata with a validated
declaration supplying cadence and period policy. A missing provider field does
not independently verify the corresponding registry claim. Unsupported or
contradictory supplied cadence, units, adjustment or identity is invalid.

| Observation payload field | Type / presence | Meaning |
| --- | --- | --- |
| `count` | Required nonnegative integer or provider decimal-integer string | Total raw rows across the series request, not the length of this page. The total must stay consistent across pages. |
| `offset` | Nonnegative integer or provider decimal-integer string, if supplied | Provider page offset; must equal the request offset. An absent echo does not remove the recorded request offset. |
| `limit` | Positive integer or provider decimal-integer string, if supplied | Provider page limit; must not exceed the requested limit or be smaller than the page's row count. The request limit supplies the bound when this echo is absent. |
| `observations` | Required array of objects | Raw rows on this page, including genuine missing values and supplied vintages. An empty array cannot satisfy an unfinished page sequence. |
| `observations[].date` | Required date | Economic observation label; maps to CSV `date`. |
| `observations[].realtime_start` | Required date | Inclusive vintage-validity start; maps to CSV `realtime_start`. |
| `observations[].realtime_end` | Required date | Inclusive vintage-validity end; maps to CSV `realtime_end`. |
| `observations[].value` | Required key; string, integer, float or JSON null | Maps losslessly to `raw_value_type` plus `raw_value`. A dot string and JSON null remain distinguishable. |

The receipt's `series` supplies series identity when flattening observation
objects. Flattened rows must match `observations.csv` exactly in raw types and
values after the specified ordering. String counters in provider JSON remain
strings in that evidence; manifest counts are strict integers.

Other safe provider fields, including additional nested metadata, page echoes
or observation properties, remain in `payload_json` with their supplied JSON
types and values. They are not additional CSV columns and have no Abacus
semantic interpretation unless explicitly validated. Do not strip them merely
because they are unfamiliar, coerce numeric-looking strings, or treat provider
booleans as integers. This preservation applies to sanitized evidence: it does
not permit storing credentials, sensitive headers or authenticated URLs.

## Series declarations and physical units

The historical registry resource is `alfred_series.json`, schema
`abacus-alfred-series-v1`. Its 38 entries are historical declarations, not
evidence of 38 acquired datasets. The historical `model_v1` and cadence-probe
subsets use the declarations above. The archived macro contract records
`qualification.status` as `not_acquired` and
`metadata_check_is_source_qualification` as `false`.

### Referenced declaration fields

These fields live in each registry `series[]` object, outside `manifest_json`.
They are included in the declaration digest. Strings are non-null unless a
nullable field is explicitly identified.

| Field | Type / meaning |
| --- | --- |
| `id` | Series ID; resolves the manifest declaration reference. |
| `provider` | Fixed string `ALFRED`. |
| `publisher` | Text identifying the publishing institution. |
| `title` | Descriptive series name. |
| `role` | `target_history`, `history`, `activity`, `energy`, `cost`, `financial`, `expectations` or `demand`; classification, not model-selection evidence. |
| `native_cadence` | `D`, `W`, `M` or `Q`; original daily, weekly, monthly or quarterly cadence. |
| `provider_frequency` | Exact supported provider label, including weekday/end-of-period distinctions. |
| `units` | Physical units or index base of raw values; see every series below. |
| `seasonal_adjustment` | `Seasonally Adjusted`, `Not Seasonally Adjusted` or `Seasonally Adjusted Annual Rate`. |
| `value_kind` | `index`, `signed_index`, `rate`, `price`, `signed_price`, `period_flow`, `annualized_flow` or `stock`; economic interpretation constraining aggregation. |
| `transformation` | Fixed string `identity`; preserve source values in native units. |
| `period_policy` | Key into registry `period_policies`; defines the economic interval from the observation label. |
| `aggregation` | Object describing the declared monthly treatment; it does not imply the source CSV is already aggregated. |
| `aggregation.mode` | `passthrough` for monthly data, `last_released` for quarterly data, or `last`, `mean`, `sum` for daily/weekly data subject to value-kind constraints. |
| `aggregation.partial_month_policy` | Fixed `completed_months_only`. |
| `aggregation.cross_month_week` | `not_applicable` for nonweekly data, `point_date` for weekly point samples, or `exclude`/`end_date` for weekly intervals; summed weekly flows require `exclude`, with no prorating. |
| `aggregation.coverage` | Fixed `observed_count_and_span_not_assumed_completeness`; observed rows do not imply complete calendar coverage. |
| `availability_convention` | Fixed `alfred_realtime_start_next_day_utc`. |
| `staleness_threshold_days` | Positive integer calendar days; provisional engineering threshold measured from economic period end. The macro policy flags staleness separately from release age, missingness and aggregation coverage. |
| `source_url` | Exact public series metadata page for this ID, without query credentials. |
| `evidence` | Nonempty array of references to supporting text. References do not certify provider history. |
| `evidence[].document` | Document identifier such as `combined` or `companion`, resolved through the registry's `evidence_documents` mapping. |
| `evidence[].locator` | Exact text locator; evidence resolution must identify the exact series, not a similar ID. |
| `metadata` | Object recording the extent of metadata checks. |
| `metadata.status` | `partial` or `pending`; neither certifies source qualification. |
| `metadata.checked_on` | Canonical date when status is `partial`; JSON null when `pending`. This is a metadata check date, not a release or retrieval timestamp. |
| `metadata.verified_fields` | Array of checked field names from `id`, `title`, `native_cadence`, `units`, `seasonal_adjustment`; nonempty for `partial`, empty for `pending`. |
| `metadata.pending_fields` | Nonempty array naming outstanding qualification checks, such as historical publication timing, accessible history and source rights. |
| `qualification_status` | `not_acquired`, `pending_qualification` or `excluded`; metadata alone cannot assert qualification. |
| `model_deferral_reason` | Text explaining exclusion from the selected model panel, or JSON null. |
| `notes` | Explanatory text and series-specific limitations. |

### Units for all registry series

Cadence codes are `D` daily, `W` weekly, `M` monthly and `Q` quarterly.
Adjustment abbreviations: **SA** = Seasonally Adjusted, **NSA** = Not Seasonally
Adjusted, **SAAR** = Seasonally Adjusted Annual Rate. Unit strings below match
the registry; series titles and further context are in the referenced declarations.

| Series | Cadence | Physical units / index base | Adjustment |
| --- | --- | --- | --- |
| `CPIAUCSL` | M | Index 1982-1984=100 | SA |
| `UNRATE` | M | Percent | SA |
| `DCOILWTICO` | D | Dollars per Barrel | NSA |
| `ICSA` | W | Number | SA |
| `GDPC1` | Q | Billions of Chained 2017 Dollars | SAAR |
| `CPILFESL` | M | Index 1982-1984=100 | SA |
| `CUSR0000SAH1` | M | Index 1982-1984=100 | SA |
| `CUSR0000SEHA` | M | Index 1982-1984=100 | SA |
| `CPIAPPSL` | M | Index 1982-1984=100 | SA |
| `CUSR0000SAF11` | M | Index 1982-1984=100 | SA |
| `DCOILBRENTEU` | D | Dollars per Barrel | NSA |
| `GASREGW` | W | Dollars per Gallon | NSA |
| `GASREGM` | M | Dollars per Gallon | NSA |
| `PAYEMS` | M | Thousands of Persons | SA |
| `CES0500000003` | M | Dollars per Hour | SA |
| `INDPRO` | M | Index 2017=100 | SA |
| `TCU` | M | Percent | SA |
| `HOUST` | M | Thousands of Units | SAAR |
| `CFNAI` | M | Index | NSA |
| `ECIWAG` | Q | Index Dec 2005=100 | SA |
| `ULCNFB` | Q | Index 2017=100 | SA |
| `PPIFIS` | M | Index Nov 2009=100 | SA |
| `WPUFD49116` | M | Index Aug 2013=100 | NSA |
| `IR` | M | Index 2000=100 | NSA |
| `DTWEXBGS` | D | Index Jan 2006=100 | NSA |
| `NFCI` | W | Index | NSA |
| `DFF` | D | Percent | NSA |
| `FEDFUNDS` | M | Percent | NSA |
| `T5YIE` | D | Percent | NSA |
| `T10YIE` | D | Percent | NSA |
| `M2SL` | M | Billions of Dollars | SA |
| `MICH` | M | Percent | NSA |
| `MEDCPIM158SFRBCLE` | M | Percent Change at Annual Rate | SA |
| `TRMMEANCPIM158SFRBCLE` | M | Percent Change at Annual Rate | SA |
| `STICKCPIM157SFRBATL` | M | Percent Change | SA |
| `RSAFS` | M | Millions of Dollars | SA |
| `DSPIC96` | M | Billions of Chained 2017 Dollars | SAAR |
| `PCEC96` | M | Billions of Chained 2017 Dollars | SAAR |

`lin` preserves these units. A rate of `5` in Percent means 5%, not the
fraction `0.05`. CPI source observations are index levels. The declared
level, month-over-month and year-over-year CPI target constructions are
separate from this source schema: fractional change is
`level[t] / level[t-k] - 1` for exact calendar-month lags `k = 1` or `12`.
A missing or zero denominator remains missing, with no fill; derived
availability is the maximum availability of the operands. No derived-target
CSV schema or executed fit is implied by those declarations.

Annualized flows are not monthly or quarterly totals. Annualized CPI change
rates are not index levels. Stocks, prices, indexes and annualized flows
cannot be summed as if they were nonannualized period flows. `DCOILWTICO`
permits signed prices; `CFNAI` and `NFCI` are signed indexes. Preserve their
native signs and the exact series-specific interpretation.

## Economic dates, vintage validity and availability

The registry's `period_policies` objects each contain `cadence`,
`observation_label` (the provider's label convention), `start` and `end`
(rules for deriving economic boundaries), and `bounds`, fixed to
`inclusive_dates`.

| `period_policy` | Raw observation label | Inclusive economic interval |
| --- | --- | --- |
| `calendar_month` | First day of month | Calendar month start through month end. |
| `month_end_sample` | First day of month | Month-end point only; used by `GASREGM`. |
| `calendar_quarter` | First day of quarter | Calendar quarter start through quarter end. |
| `observation_day` | Observation date | That day only. |
| `week_ending_saturday` | Saturday | Six days before the label through that Saturday; `ICSA`. |
| `week_ending_friday` | Friday | Six days before the label through that Friday; `NFCI`. |
| `monday_point` | Monday | That Monday only; `GASREGW`, not a seven-day total. |

Keep five clocks distinct: economic interval, forecast origin, training cutoff,
source vintage and retrieval time. For example, a hypothetical
`realtime_start` of `2024-02-13` gives an effective `known_at` of
`2024-02-14T00:00:00Z`. That midnight is a policy-derived availability boundary,
**not an actual publication timestamp**. The event representation uses
timezone-naive timestamps interpreted as UTC; receipt timestamps explicitly
carry UTC. Neither a retrieval timestamp nor a metadata update establishes
historical publication time.

`realtime_end` describes provider vintage validity, not the economic period
end. Keep its open bound `9999-12-31` intact; do not force it into a nanosecond
timestamp or replace it with today's date. Economic dates and finite vintage
starts must also be representable by the normalizer, even if a date is legal
at the wire boundary.

Origin-specific selection uses eligible versions under the declared
availability convention, with filtering before aggregation. Missing or
withdrawn history must not revive an older stale version. Observed daily or
weekly counts and spans describe the supplied archive; gaps do not authorize
calendar filling or imply complete coverage.

## Original bodies, identities and consistency limits

### Optional original response bodies

Original safe bodies are optional local evidence under
`data/_raw/alfred/<entity_sha256>.body`; this location is for ignored local
artifacts, outside the distributed CSV commitments. No ignore-rule or tracking
configuration is implied by the diagram. A body is the exact decoded HTTP
entity, not reconstructed JSON and not compressed transport bytes.

| `body_kind` | Digest and evidence meaning |
| --- | --- |
| `http_entity_bytes` | A recorded original-entity digest is required. The CSV does not establish that those bytes are locally available or reverified. |
| `unavailable_legacy_json` | Legacy JSON-only response; no original bytes or entity digest. |
| `withheld_sensitive_entity` | Original entity withheld because it contains sensitive material; sanitized payload remains, with no persisted original or entity digest. |

Local body availability is separate from CSV fields and historical body kind.
The reference carrier's `local_body_availability` is `not_checked`,
`raw_bytes_not_distributed`, `available_unverified` or `verified` for an
`http_entity_bytes` receipt. `verified` requires both an original-byte digest
match **and strict typed equality of decoded JSON to `payload_json`**. Boolean
`true`, integer `1` and float `1.0` cannot substitute for one another. The
legacy and withheld kinds use `not_applicable`; they cannot be upgraded by
serializing their JSON again.

Missing optional bodies keep the original body kind and recorded digest, with
an explicit unverified availability state. A present corrupt body or a body
whose digest is valid but whose decoded payload differs is invalid. Do not
repair, redact or re-encode mismatched bytes and label them original. Matching
local bytes and payload establishes consistency, not provider authenticity.

### Identity meanings and hash order

| Identity | Includes | Excludes / limits |
| --- | --- | --- |
| `economic_content_sha256` | Validated native values or missingness, raw observation/vintage dates, inclusive economic intervals, versions, effective availability, and economic metadata such as cadence, physical units, adjustment and period policy. | Retrieval time, page layout, raw numeric spelling, CSV bytes and qualification/notes. Finite values use normalized binary64 hex; positive and negative zero coincide. Dot and null represent the same economic missingness while remaining distinct acquisition evidence. |
| `acquisition_artifact_sha256` | Exact acquisition request/options, fixed source semantics and every receipt's series, role, page, endpoint, request, payload, UTC retrieval, status, body kind and recorded entity digest. | Storage-file hashes, manifest/selector bytes or paths, and local optional-body availability. It does not establish an atomic provider snapshot or an original release. |
| Derivation identity | Economic content plus actual transform, target, timing and source-policy identities; ordered panel, origins, configuration, resources, code and environment. | No assertion that a model was fitted, approved or evaluated. It is a separate data derivation identity, not an additional source CSV column. |

The versioned projection IDs are `abacus-economic-content-v1`,
`abacus-acquisition-artifact-v1` and `abacus-derivation-identity-v1`.
Their canonical JSON bytes use sorted keys, ASCII escapes, compact separators
and no nonfinite numbers. Economic series are sorted by ID and economic rows
by complete canonical row bytes. Acquisition receipts are bound in requested
series order, metadata first, then ascending page. These identities retain
their own meanings and do not replace legacy panel/result fingerprints.

An identical-value refetch can keep the economic identity while changing
acquisition identity through new receipts or retrieval times. A value revision
changes economic content. A transform or target-policy change can change a
derivation identity without changing the source acquisition.

File commitments have an acyclic order: hash finished `observations.csv` and
`receipts.csv` bytes, put those commitments in the manifest, then hash finished
`manifest.csv` bytes for the selector. No manifest, selector, path or self-hash
feeds into its own digest. The economic and acquisition projections do not
include manifest or storage-file commitments.

### Snapshot consistency requirements

These are contract rules for interpreting a snapshot, not a report of checks
run on a particular dataset. The offline gate below enforces these rules.

1. The selector, directory identity, manifest schema and manifest-byte digest
   must agree. Missing referenced files or mismatched commitments are invalid
   or incomplete evidence, not an empty store or permission for silent refetch.
2. Exact columns, scalar types, required values, finite numeric observations,
   ordered dates, natural-key uniqueness and supported historical semantics
   must hold. Preserve genuine missing markers and disclose their counts;
   no filling, dropping, deduplicating or silent panel narrowing is a repair.
3. The requested panel and purpose, validated declaration digests, supported
   versions and supplied configuration/resources must agree. Requested
   observation bounds and available history must be distinguished; a missing
   pinned historical identity cannot be replaced by a new acquisition.
4. One metadata receipt and every observation page must be accounted for per
   series. Request scope, offsets, limits, totals and page sizes must agree
   with receipts, counts and flattened rows. Every receipt observation must
   match the typed raw CSV values; metadata must agree with its declaration.
5. Every committed file's byte digest, byte count and row count, both semantic
   identities, the aggregate maximum receipt retrieval time, and any present
   original-body digest/payload link require independent verification. A
   valid decoded envelope alone does not perform those checks.

Complete counts and hashes cannot detect all provider changes between pages
that preserve the total count, or prove that the supplied earliest vintage is
the original public release. Source qualification also needs evidence about
economic intervals, historical publication timing, accessible history,
origin coverage and eligible labels, original/revised records, retrieval
evidence, and source rights. Internal consistency, metadata checks and a
data-only derivation do not supply that qualification or establish a fit.

## Offline CSV quality checks

The [CSV quality workflow](../.github/workflows/csv-quality.yml) defines the
`abacus-csv-quality` check: contract fixtures followed by the full CSV inventory
gate. Its job targets Ubuntu 24.04 and CPython 3.12.8.

Use a fresh CPython 3.12.8 Linux environment. From the repository root, provision
the [minimal 39-pin CSV/exporter lock](../ci/requirements-csv-quality.lock):

```sh
PIP_CONFIG_FILE=/dev/null python -I -B -m pip --isolated install \
  --index-url https://pypi.org/simple --require-hashes --only-binary=:all: \
  -r ci/requirements-csv-quality.lock
```

The lock includes NumPy 2.0.2, pandas 2.3.3, Pydantic 2.13.5, nbconvert 7.17.1
and nbformat 5.10.4 plus their dependencies. Its hashes cover Linux x86_64 and
aarch64 wheels with glibc >= 2.28; they do not provision macOS. Installation
may download wheels; the two validation commands below run offline.

Replace all `/absolute/...` placeholders with explicit absolute paths, with no
symlinks in any path component and no `..` segments. The notebook and export
must be siblings with the same stem. Use separate, **new scratch roots whose
parents already exist**; let each command create its scratch directory. Keep
scratch outside the checkout and data root. Data and scratch must be unequal,
and neither may contain the other. On macOS, `/tmp` is an alias: use its
physical `/private/tmp` path when supplying scratch paths.

```sh
python -I -B /absolute/clone/ci/test_csv_quality.py \
  --notebook /absolute/clone/notebook/Abacus_Unified_STGNN_FINAL.ipynb \
  --script /absolute/clone/notebook/Abacus_Unified_STGNN_FINAL.py \
  --scratch-root /absolute/new-test-root

python -I -B /absolute/clone/ci/check_csv_quality.py \
  --notebook /absolute/clone/notebook/Abacus_Unified_STGNN_FINAL.ipynb \
  --script /absolute/clone/notebook/Abacus_Unified_STGNN_FINAL.py \
  --data-root /absolute/clone/data \
  --scratch-root /absolute/new-gate-root
```

Both commands check exact notebook/export equality with the pinned genuine
PythonExporter before recovering the delivered reader and resources into
scratch. CSV replay uses the canonical `SnapshotStore`; credential, provider,
network and model-fit attempts are rejected. There is no fallback to ignored
local source/resources, acquisition or repair of missing or corrupt CSVs.

The inventory gate enforces the consistency requirements above, including exact
structure/types, real dates, finite values where present, page/metadata
completeness, cross-file references, hashes and present-body payload linkage.
Blank or null required fields reject. Legitimate `raw_value_type=str` with `.`
and `raw_value_type=null` with an empty cell remain distinct raw evidence,
subject to the vintage-history rules above. Reports retain per-series `raw`,
`missing` and `finite` counts plus local-body availability counts. Duplicate
`(series, date, realtime_start)` keys reject even across pages; different
`realtime_start` values identify distinct vintages to retain.

The active `model_v1` snapshot must request the 33 IDs in
`config/macro_data_contract.json` for 1990-01-01 through 2025-12-31 with the
full native vintage scope, and contain at least one finite observation per
required series. An absent or truly empty required store fails with
`DATASET_MISSING`; a complete zero-row or all-missing required series fails with
`ALL_VALUES_MISSING`. This is a minimum presence check, not a claim of complete
history, source qualification, or forecast eligibility. The retained historical
DM1 snapshot is checked separately against its archived resources.

All retained snapshots and present `cadence_probes` are checked under their own
requests. Unavailable historical resources fail with
`UNSUPPORTED_HISTORICAL_RESOURCES`. Independent entries continue after a failed
entry; unknown CSVs, orphaned entries and unverified or orphaned raw bodies
also fail the gate. Missing optional original bodies retain their explicit
unverified availability state.

| Checker exit | Meaning |
| --- | --- |
| `0` | Every inventory entry is accepted and required data is present. |
| `1` | Missing, invalid or unsupported data; inspect the JSON entry codes and counts. |
| `2` | Setup or export failure, including unsafe input paths or reused/overlapping scratch roots. |

The fixture command requires tests to run with no failures, errors, skips or
expected failures. Passing fixtures do not supply production observations or
replace the separate check of the actual data root. Neither result establishes
source qualification.

## CPI input lookback

`cpi-lookback.json` contains thirteen CPIAUCNS levels for December 1988 through
December 1989, fetched from the official FRED/ALFRED API over the full realtime
archive. Each level has one archived release, dated January 1989 through January
1990. The bundle retains the exact HTTP response entities, their SHA-256 hashes,
sanitized request parameters, retrieval timestamps, and normalized events.
`known_at` is the ALFRED realtime start date plus one day at midnight UTC; it is
not a verified intraday BLS release timestamp. No oldest-vintage proxy is needed.

`abacus_core.model.cpi_history.load_cpi_lookback` checks the pinned bundle digest
before returning its events. The offline CSV quality gate also checks the
requests, response hashes, and equality to the shared ALFRED normalizer.
The notebook appends these events only to the AR input history and selects
releases available at each origin before applying the one-month lag. The
forecast grid remains January 1990–December 2025 (432 months), the original
source and derived publications are unchanged, and October 2025 remains missing.
