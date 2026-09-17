# The data pipeline

How a number gets from the provider into a versioned CSV in this repository, what
is checked along the way, and which assumptions the design rests on.

This describes Step 1.2, point-in-time ingestion, and the current DM1 provisional
materialization policy. Alignment and transformations are shared, origin-safe
operations declared in `config/feature_policy.json`; any DM1 masters remain
provisional development artifacts and are not approved for model training.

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
    A["config/alfred_series.json<br/>config/macro_data_contract.json<br/>config/feature_policy.json<br/>38-entry registry, explicit V1 selection"] --> B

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
    J["DM1 provisional policy<br/>origin-safe alignment + transformations"]
    J --> L["master_features_<policy>.csv<br/>offline materialization; provisional, not training-approved"]

    H["CSV quality gate<br/>ci/check_csv_quality.py"] --> K
    K["Accept or reject<br/>offline, no credentials"]

    style J fill:#fff3cd,stroke:#856404,color:#856404
    style L fill:#fff3cd,stroke:#856404,color:#856404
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
normalized event contract cannot express everything the provider sends.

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

**DM1 provisional policy.** `config/feature_policy.json` is the versioned contract for
the current development materialization. It is `model_v1` data with `status:
provisional` and `training_approved: false`; scientific qualification, final target and
horizon approval, and model fitting remain pending. The policy selects only the existing
ALFRED `model_v1` snapshot's `CPIAUCSL` and `UNRATE` channels. It does not expand the
declared panel to cadence probes, EDGAR, SPF, WRDS, or other registry candidates.

The origin grid is the 420 completed calendar month ends from 1990-01-31 through
2024-12-31, at 00:00 UTC (`ME`). At each origin, each source is reconstructed
independently from versions with `known_at <= origin`. Only complete calendar-month
intervals are eligible, and `latest_available` chooses the latest eligible economic
month for that source whose period ends by the origin. Sources may therefore have
different latest economic periods on the same origin; those periods, release ages,
economic ages, and coverage fields stay visible rather than being treated as a
simultaneous release.

The retained channels are:

- `CPIAUCSL`: level in `Index 1982-1984=100`, plus fractional month-over-month and
  year-over-year changes. If `t` is the latest eligible CPI month, MoM is
  `CPI[t] / CPI[t-1] - 1` and YoY is `CPI[t] / CPI[t-12] - 1`. Each denominator is the
  exact calendar-month operand, not a nearby observation or the origin month by
  assumption. The numerator and denominator versions, periods, availability, and
  values are retained.
- `UNRATE`: seasonally adjusted level in `Percent`; no additional rate-of-rate channel
  is introduced.

Missing or nonpositive required operands produce an explicit missing output and reason.
There is no interpolation, forward-fill, latest-vintage substitution, imputation, or
shift to another denominator. Withdrawn/tombstone states remain in the long event
history; when a selected as-of state is withdrawn or missing, the pipeline does not
revive an older finite version. Origins without enough history remain as missing rows,
with attrition reported rather than silently dropping the origin.

`master_events.csv` is the validated long union of source release/version events,
deduplicated only for identical identities and retaining source, series, units,
adjustment, interval, availability, version, value, and state. The wide file named
`master_features_model-v1-monthly-provisional-v1.csv` is built independently for each
origin, then combines uniquely named source/channel columns on the shared `origin` key.
The two grains are different (release/version versus forecast origin), so they are
never joined to one another by economic month. The committed provisional masters and
their sidecars live under `data/derived/`; the [data dictionary](../data/README.md)
documents their 2,899 event rows and 420 feature origins. The notebook only reads the
feature CSV with pandas into `master_features_df` and displays its head and tail.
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
as a withdrawal state, not silently dropped and not treated as absent. The current
dataset carries 29 such states for CPIAUCSL.

**Present is not qualified.** A published snapshot means bytes exist and passed
structural checks. It does not mean the series is scientifically fit for the study.
Qualification is a separate, later judgment and is currently pending.

## Current source snapshot

| Series | Raw rows | Finite | Withdrawn |
| --- | --- | --- | --- |
| CPIAUCSL | 2,057 | 2,028 | 29 |
| UNRATE | 842 | 842 | 0 |

Window 1990-01-01 to 2024-12-31, full real-time bounds, four provider responses. The
production gate accepts this source snapshot with `accepted: 1, failed: 0`; that is a
structural ingestion result, not scientific qualification or training approval for the
provisional DM1 materialization.

## What is deliberately not here

Fold-dependent scaling, label construction, train/test splits, graph fitting and
forecasting are downstream of the provisional materialization and remain outside these
CSV contracts. No forecast, fit or inference runs anywhere in this pipeline.
