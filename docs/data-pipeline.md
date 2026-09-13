# The data pipeline

How a number gets from the provider into a versioned CSV in this repository, what
is checked along the way, and which assumptions the design rests on.

This describes Step 1.2, point-in-time ingestion. The alignment and transformation
work of Step 1.3 is not built yet and is marked as such below.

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
    A["config/alfred_series.json<br/>config/macro_data_contract.json<br/>38-entry registry, explicit V1 selection"] --> B

    B["AlfredClient.acquire_request<br/>bounded retries, full pagination, sanitized errors"] --> C
    B -.->|"HTTPS, read only"| P(("ALFRED<br/>provider"))
    P -.-> B

    C["Normalization<br/>raw rows to exact economic intervals"] --> D
    D["validate_events<br/>rejects bad timing, nonfinite values,<br/>conflicting versions"] --> E

    E["SnapshotWriter<br/>exclusive lease, absence recheck,<br/>atomic publish"] --> F

    F["data/alfred/model_v1/<br/>selection.csv, manifest.csv,<br/>observations.csv, receipts.csv"] --> G
    F --> H

    G["SnapshotStore.read<br/>verifies content hashes on load"] --> I
    I["Per-origin vintage selection<br/>events_asof / first_disclosed"] --> J
    J["Step 1.3: alignment and transformation<br/>NOT BUILT YET"]

    H["CSV quality gate<br/>ci/check_csv_quality.py"] --> K
    K["Accept or reject<br/>offline, no credentials"]

    style J fill:#fff3cd,stroke:#856404,color:#856404
    style P fill:#e7f1ff,stroke:#0b5394,color:#0b5394
```

## Each stage

**Declaration.** Nothing is fetched that is not declared first. `config/alfred_series.json`
holds a 38-entry candidate registry; `config/macro_data_contract.json` names the subset
actually selected for `model_v1`, currently CPIAUCSL and UNRATE. Every entry carries its
native cadence, units, adjustment, aggregation mode, period boundaries, availability
convention and qualification status. Entries not selected must record a reason.

**Acquisition.** `AlfredClient` requests the declared series over the configured window
with full real-time bounds, so the provider returns the complete revision history rather
than current values. Pagination is followed to completion, retries are bounded, and
errors are sanitized so a credential can never reach a log. The API key is read from the
environment and never written anywhere.

**Normalization.** Provider rows become exact economic intervals. A monthly observation
becomes a period with a real start and end date, not an inferred one. Raw observation
dates, raw vintage metadata and provenance are preserved separately, because the
six-column event contract cannot express everything the provider sends.

**Validation.** `validate_events` is the gate every event passes. It rejects missing
timing, nonfinite values, intervals that do not precede their own availability,
conflicting values recorded at a single availability time, and versions that change a
value or an availability without being a new version.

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
as a withdrawal state, not silently dropped and not treated as absent. The current
dataset carries 29 such states for CPIAUCSL.

**Present is not qualified.** A published snapshot means bytes exist and passed
structural checks. It does not mean the series is scientifically fit for the study.
Qualification is a separate, later judgment and is currently pending.

## Current dataset

| Series | Raw rows | Finite | Withdrawn |
| --- | --- | --- | --- |
| CPIAUCSL | 2,057 | 2,028 | 29 |
| UNRATE | 842 | 842 | 0 |

Window 1990-01-01 to 2024-12-31, full real-time bounds, four provider responses. The
production gate accepts this dataset with `accepted: 1, failed: 0`.

## What is deliberately not here

Frequency alignment, the transformation outputs (level, month-over-month,
year-over-year), diagnostics and training-window scaling are Step 1.3 and Step 1.4. The
transformation code exists in `src/abacus_core/transformations.py` but is not wired into
the model path yet. No forecast, fit or inference runs anywhere in this pipeline.
