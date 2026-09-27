# The data pipeline

How a number gets from the provider into a versioned CSV in this repository, what
is checked along the way, and which assumptions the design rests on.

This describes the implemented point-in-time ingestion and the current
`source-preview-v5-monthly-native-level-v1` materialization policy. The active
publication is a provisional source-level panel: qualification, target
construction, training, and inference remain disabled.

## Why this is not an ordinary ETL

Most pipelines answer "what is the value of this series for January 2020?" This one
answers a harder question: "what did we believe the value for January 2020 was, on
some particular past date?"

Economic statistics are revised. The consumer price index published for a month is
not the number you see today for that same month. A forecasting study that trains on
today's revised history is using information that did not exist at the time, and its
reported accuracy is not something anyone could have achieved. Avoiding that is the
entire reason this pipeline is shaped the way it is.

So every observation carries not only a value and the period it describes, but the
date that value became knowable, and which revision it is.

## The flow

```mermaid
flowchart TD
    A["config/alfred_series.json<br/>config/macro_data_contract.json<br/>config/feature_policy.json<br/>33-channel source-preview selection"] --> B

    B["AlfredClient.acquire_request<br/>bounded retries, full pagination, sanitized errors"] --> C
    B -.->|"HTTPS, read only"| P(("ALFRED<br/>provider"))
    P -.-> B

    C["Normalization<br/>raw rows to exact economic intervals"] --> D
    D["validate_events<br/>rejects bad timing, nonfinite values,<br/>conflicting versions"] --> E["SnapshotWriter<br/>exclusive lease, absence recheck,<br/>atomic publish"]
    E --> F

    F["data/alfred/model_v1/<br/>selection.csv, manifest.csv,<br/>observations.csv, receipts.csv"] --> G
    F --> H

    G["SnapshotStore.read<br/>verifies content hashes on load"] --> M["master_events.csv<br/>validated full release/version history"]
    G --> I
    I["Per-origin vintage selection<br/>events_asof / first_disclosed"] --> J
    J["source-preview-v5-monthly-native-level-v1<br/>native levels + declared alignment"]
    J --> L["data/derived-v5/<br/>master_features_*.csv + manifest"]

    H["CSV quality gate<br/>ci/check_csv_quality.py"] --> K
    K["Accept or reject<br/>offline, no credentials"]

    style J fill:#fff3cd,stroke:#856404,color:#856404
    style L fill:#fff3cd,stroke:#856404,color:#856404
    style P fill:#e7f1ff,stroke:#0b5394,color:#0b5394
```

## Each stage

**Declaration.** Nothing is fetched that is not declared first. The active registry
contains 33 selected source channels for `model_v1`: 29 retained Part C entries,
`CPIAUCNS`, and `CPILFENS`, `CPIUFDNS`, and `CPIENGNS`. TCU and PI are excluded by
the explicit NSA rule. Every selected entry carries its native cadence, units,
adjustment, aggregation mode, period boundaries, availability convention, and
qualification status. A selected channel is not thereby qualified or activated as a
model predictor.

The contract validator accepts the legacy `abacus-macro-data-contract-v1` envelope and
the closed `abacus-macro-data-contract-v2` envelope. V2 adds `publication_lags` with
month units, a nonempty clock-policy reference and nonnegative exact-integer series
lags, plus `construction_overlap_pairs` containing known IDs in strict lexical endpoint
order without self, reversed or duplicate pairs. Empty V2 declarations are valid while
policy is pending. Both declarations are part of the canonical configuration
identity. The active source-preview contract is the closed
`abacus-macro-data-contract-v3` envelope, which adds the explicit source request,
source-history target policy, and monthly source-preview checks without claiming a
forecast clock or lag table. The closed `abacus-macro-data-contract-v4` envelope is
V3 plus the two V2 declarations, and is the version under which a source-preview
contract may declare publication lags and construction overlap pairs. Versions are
append-only: V4 exists rather than V3 being redefined, so no published V3
declaration is retroactively required to carry them. Target, training, and inference
authorization remain closed.

**Acquisition.** `AlfredClient` requests the declared series over the configured window
with full real-time bounds, so the provider returns the complete revision history rather
than current values. Pagination is followed to completion, retries are bounded, and
errors are sanitized so a credential can never reach a log. The API key is read from the
environment and never written anywhere.

**Normalization.** Provider rows become exact economic intervals. A monthly observation
becomes a period with a real start and end date, not an inferred one. Raw observation
dates, raw vintage metadata and provenance are preserved separately, because the
normalized event contract cannot express everything the provider sends.

**Validation.** `validate_events` is the gate every event passes. It rejects missing
timing, nonfinite values, reversed economic intervals,
conflicting values recorded at a single availability time, and versions that change a
value or an availability without being a new version.
Release availability may precede the end of its reference period. Consumers that
require completed periods filter those intervals at their requested origin.

**Publication.** `SnapshotWriter` takes an exclusive lock, rechecks that the snapshot is
genuinely absent, and only then acquires. Publication is atomic: it either produces a
complete snapshot or leaves a marker for inspection. Snapshots are immutable and
addressed by the hash of the acquisition artifact, so a later acquisition never
overwrites an earlier one.

**Reading.** `SnapshotStore.read` verifies content hashes on load rather than trusting
that a file on disk is what the manifest says it is. Corrupt or incompatible artifacts
are rejected explicitly rather than silently recomputed.

**Vintage selection.** This is the step that makes the rest worthwhile. `events_asof`
reconstructs what was knowable at a given forecast origin. Changing the origin changes
which revision is eligible; it never changes the stored history.

**Source-preview policy.** `config/feature_policy.json` is the versioned contract for
the current data-only materialization. It is `model_v1` source-preview data with
`status: provisional`, `training_approved: false`, and `inference_approved: false`.
The target-policy entry preserves `CPIAUCNS` as NSA monthly level history only;
`target_outputs` is empty and no target transformation is activated.

The grid is the 432 completed calendar month ends from 1990-01-31 through
2025-12-31, at 00:00 UTC (`ME`). At each origin, each source is reconstructed
independently from versions with `known_at <= origin`. Monthly sources use the
declared `latest_available` completed period; daily and weekly sources use their
registry-declared native alignment and aggregation. Sources may therefore have
different latest economic periods on one origin. Periods, release ages, economic
ages, source units, and coverage fields stay visible rather than being treated as a
simultaneous release.

Every selected channel emits one native level only. The 33-channel inventory is
29 retained Part C entries plus `CPIAUCNS` and the three Route A inputs
`CPILFENS`, `CPIUFDNS`, and `CPIENGNS`. The three Route A inputs are source
channels, not a claim about an approved model-node count. Seasonal adjustment and
units remain the exact registry values; there is no implicit SA/NSA conversion.

TCU and PI are mechanically excluded under the supplied document's NSA rule.
Missing and withdrawn states remain explicit. The pipeline does not interpolate,
forward-fill, substitute a later vintage, impute, or revive an older finite value
after a selected as-of state is missing or withdrawn. Origins remain in the frame
and per-channel attrition is reported.

`master_events.csv` is the validated long union of source release/version events,
deduplicated only for identical identities and retaining source, series, units,
adjustment, interval, availability, version, value, and state. The active wide file
`master_features_source-preview-v5-monthly-native-level-v1.csv` is built independently
for each origin, then combines uniquely named source/channel columns on the shared
`origin` key. The two grains are different (release/version versus origin), so they
are never joined to one another by economic month. The active pair and sidecars live
under `data/derived-v5/`; the [data dictionary](../data/README.md) reports their
actual event and missingness counts. The notebook only reads the feature CSV with
pandas into `master_features_df` and displays its head and tail.
Materialization and source/manifest/pipeline validation run separately through the
manual materializer CLI, CI gate, or local verification script, never in notebook cells.

## What the CSV files contain

| File | Contents |
| --- | --- |
| `selection.csv` | Which snapshot is current for this purpose, and the digest of its manifest |
| `manifest.csv` | The request, per-file digests and row counts, and the three provenance identities |
| `observations.csv` | One row per observation state: series, period, availability, version, value or missing marker |
| `receipts.csv` | One row per provider response: request shape, status, digest. No payloads, no credentials, no authenticated URLs |

Raw response bodies are written to `data/_raw/` locally but are **not** committed. The
gate handles their absence explicitly, reporting `raw_bytes_not_distributed` rather than
failing, so a fresh clone still passes.

## The three identities

A single hash cannot answer every question about whether data changed, so three are kept
separate.

| Identity | Answers |
| --- | --- |
| Economic content | Did the values, intervals, versions or availability change? |
| Acquisition artifact | Did the raw bytes, request scope or retrieval metadata change? |
| Run identity | Did the content, transforms, configuration or code change? |

An identical refetch changes the acquisition identity but not the content identity. That
distinction is what stops a repeated download from looking like new economic information.

## Assumptions, stated plainly

These are design decisions, not facts about the world. Each is somewhere a reviewer
should push.

**Availability is a date convention, not a timestamp.** The provider records real-time
bounds by date, not by publication instant. A value dated as available on a given day is
treated as knowable from the following midnight UTC. That is a declared granularity
convention; it is not a claim about the minute a press release went out.

**"First disclosed" means earliest in the supplied archive.** `first_disclosed` selects
the earliest row present in the ALFRED archive, and the provenance field says exactly
that: `earliest supplied archive, not certified original release`. For any period whose
true first publication predates the archive's own coverage, this is a revised value
wearing a first-release label. Quantifying that band is outstanding work.

**No fallback, ever.** If a source fails, is missing, or cannot be qualified, the
pipeline stops. It does not substitute latest-vintage data, does not interpolate, and
does not fill. Missing is recorded as missing.

**Withdrawn is distinct from missing.** A value the provider later withdrew is recorded
as a withdrawal state, not silently dropped and not treated as absent. The active
event manifest carries the actual per-source counts; no count is inferred from the
requested date range.

**Present is not qualified.** A published snapshot means bytes exist and passed
structural checks. It does not mean the series is scientifically fit for the study.
Qualification is a separate, later judgment and is currently pending.

## Coverage and qualification

The active publication report is the source of truth for event counts and feature
missingness. `master_events.manifest.json` records the total event rows and the
finite/missing/withdrawn counts for each source. The feature manifest records 432
total origins and the available/missing count for each of the 33 level channels.
The requested source window is 1990-01-01 through 2025-12-31 with full real-time
bounds, but a requested window does not guarantee complete vintage coverage.

Structural acceptance means that the snapshot, resources, manifests, CSV bytes, and
offline reconstruction agree. It does not establish source qualification, original
publication timing, source rights, target approval, training approval, or forecast
eligibility.

## What is deliberately not here

Fold-dependent scaling, label construction, forecast lag tables, forecast-clock
selection, train/test splits, graph fitting, model-node counts, and forecasting are
downstream of this source preview and remain outside these CSV contracts. No target,
fit, training, or inference run occurs in this pipeline.
