# Module reference

Per-module reference for the Python modules in `src/abacus_core/` (29 top-level
modules plus the `model/`, `benchmarks/`, `reporting/`, and `tuning/`
subpackages; `py.typed` is a marker file, not documented here) and all ten
`notebook/abacus_*.py` modules (nine compatibility shims plus
`abacus_baselines.py`, which has independent logic) along with the two
notebook exports and the evidence-snapshot helper. For how these modules fit
together, see
[docs/architecture.md](architecture.md); for the data contracts they implement,
see [docs/data-contracts.md](data-contracts.md).

Signatures are copied from the source. Invariants list non-obvious guarantees
the code enforces, with file:line citations where useful for checking the
claim against the source. "Tests" names the file(s) that actually exercise the
module, verified by import, not assumed from filename similarity. Several
modules have no `test_<module>.py` of their own and are instead exercised
indirectly through another test file's fixtures.

## src/abacus_core/\_\_init\_\_.py

One line: `"""Shared Abacus package; importing it performs no initialization."""`.
The package has no top-level side effects; every submodule must be imported
explicitly.

---

## src/abacus_core/types.py

Dependency-free stdlib building blocks shared by the rest of the package: a
strict JSON-value type/validator, provider series-ID and calendar-date
validators, and bounded fetch options. It performs no provider I/O and no
numeric-string parsing. Those are left to ALFRED-specific normalization code
elsewhere; this module's job is to reject malformed input before it reaches
anything that trusts it.

### Public API

- `as_json_value(value: object) -> JSONValue`: recursively validates and
  detaches a value into a "finite JSON" shape: only `None`, `str`, `bool`,
  exact `int`, and finite `float` scalars, plus `list`/`dict` containers with
  exactly-`str` keys, cycle detection via an `ancestors` id-set, and a
  maximum recursion depth of 64. Raises `JSONValueError` for anything else,
  including non-finite floats and cyclic structures.
- `decode_json(data: str | bytes) -> JSONValue`: decodes text or strict
  UTF-8 bytes via `json.loads` with a duplicate-key-rejecting object hook and a
  constant-rejecting parser (`NaN`/`Infinity`/`-Infinity` tokens fail), then
  re-validates through `as_json_value`. Any parser failure is caught and
  re-raised as a bare `JSONValueError` specifically so the original
  exception (which would retain the source document) never leaks through
  exception context.
- `as_series_id(value: object) -> SeriesId`: validates a provider series
  identifier against `^[A-Z][A-Z0-9_]{0,63}$`; does not strip or coerce.
- `canonical_date(value: object) -> str`: accepts only an exact 10-character
  `YYYY-MM-DD` string that round-trips through `date.fromisoformat`:
  preserves sentinel bounds like `"9999-12-31"` as plain text rather than
  parsing them into a `date` object.
- `checked_timeout(value: object) -> float` / `checked_retries(value: object)
  -> int` / `checked_page_limit(value: object) -> int`: bound-check helpers
  used as Pydantic `BeforeValidator`s elsewhere: timeout must be
  `0 < value <= 120` seconds (exact `int`/`float`, not `bool`); retries
  `0..5`; page_limit `1..100000`.
- `FetchOptions` (frozen dataclass, `slots=True`): `timeout: float = 30.0`,
  `retries: int = 2`, `page_limit: int = 100000`. `__post_init__` re-runs all
  three checks even on constructed instances.

### Invariants

- `as_json_value` checks `type(value) in (str, bool, int)` rather than
  `isinstance` alone in some branches, and gates float acceptance to exactly
  `type(value) is float`: this stops NumPy scalar subtypes and other
  look-alikes from silently passing.
- JSON decoding never exposes the underlying parser exception (which would
  retain the source document): always re-raised as a bare `JSONValueError`.
- Depth limiting: `as_json_value` raises past a nesting depth of 64, and
  cycle-checking is by object identity, not equality.
- `canonical_date` only accepts strings already in canonical form: it
  round-trips the input through `date.fromisoformat(...).isoformat()` and
  rejects it if the output text differs, so equivalent-but-non-canonical dates
  are refused rather than normalized.
- `FetchOptions.__post_init__` re-validates its own fields, so direct
  dataclass construction cannot bypass the bounds a Pydantic `BeforeValidator`
  would otherwise enforce.

### Tests

`tests/shared/test_foundations.py` is the dedicated test file, including a
subprocess-isolated test that importing `abacus_core.types` without `pydantic`
still works correctly in a stdlib-only environment. `tests/shared/test_contracts.py`
also imports several of these names to test how `contracts.py`'s Pydantic
models consume them, but is not the primary test file for this module.

---

## src/abacus_core/transport.py

Minimal injectable I/O seam shared by the ALFRED and EDGAR clients: protocols
for HTTP transport, API-key provider, and UTC clock, plus one concrete lazy
`requests`-based HTTP adapter. It performs exactly one HTTP GET per call; all
retry policy, pagination, and provider-specific decoding live in the calling
client modules, not here.

### Public API

- `type QueryParams = Mapping[str, str | int]`
- `class HTTPResponse(Protocol)`: read-only `status_code: int` and
  `content: bytes` `@property` declarations, not plain attributes.
- `class HTTPTransport(Protocol)`: `def get(self, url: str, *, params:
  QueryParams, timeout: float) -> HTTPResponse: ...`
- `class KeyProvider(Protocol)`: `def __call__(self) -> str: ...`
- `class UTCClock(Protocol)`: `def __call__(self) -> datetime: ...`; must
  return an aware UTC retrieval instant, never an inferred release time.
- `ResponseData` (frozen dataclass): `status_code: int`, `content: bytes`;
  validates `100 <= status_code <= 599` and that `content` is `bytes`.
- `class TransportError(RuntimeError)`: `__init__(self, *, retryable: bool)`;
  always raised with a fixed message and never carries the original exception
  or request.
- `class RequestsTransport`: `def get(self, url, *, params, timeout) ->
  HTTPResponse`; imports `requests` lazily inside the call, not at module
  import.

### Invariants

- Importing this module performs no key or environment reads.
- `RequestsTransport.get` marks only `requests.exceptions.Timeout` and
  `requests.exceptions.ConnectionError` as retryable; every other exception
  becomes a non-retryable `TransportError` so unknown SDK failures (which can
  include authenticated URLs) never leak.
- If `requests` is not installed, raises `ImportError` rather than silently
  degrading.

### Tests

`tests/shared/test_foundations.py` is the de facto dedicated test file: its
`TransportTests` class covers the protocols, `ResponseData` validation, the
`requests` adapter's detachment and status handling, and sanitized failure
classification, and its `ImportBoundaryTests` covers the lazy-`requests`
`ImportError` path. Also imported directly by `tests/shared/test_alfred.py`,
`tests/shared/test_edgar.py`, and `notebook/tests/test_csv_source.py`.
`tests/shared/test_diagnostics.py` and `tests/shared/test_scaling.py` name the
module only in a forbidden-import set, asserting it is *not* loaded, and
`tests/shared/test_csv_snapshots.py`/`test_csv_writes.py` patch
`RequestsTransport` purely as an assert-not-called network guard. There is no
dedicated `test_transport.py`.

---

## src/abacus_core/alfred_types.py

Typed data containers for ALFRED acquisition results, deliberately detached
from any credentials, transport objects, or cache identity. Every container
copies its inputs on construction and copies again on every public read, so a
caller can freely mutate a returned frame, list, or dict without touching the
module's stored snapshot.

### Public API

- `class RawObservation(TypedDict)`: the five raw provider fields: `series,
  date, realtime_start, realtime_end, value`.
- `class RawMissingObservation(TypedDict)`: a `RawObservation` plus derived
  fields (`period_start, period_end, known_at, version, state:
  Literal["missing", "withdrawn"]`) that make a missing/withdrawn row a
  first-class version record.
- `DateProvenance` (frozen dataclass): fixed metadata describing ALFRED's
  date-only precision and the "earliest supplied archive, not certified
  original release" truth policy. `to_dict(self) -> dict[str, JSONValue]`.
- `RequestScope` (frozen dataclass, `init=False`): `endpoint: str` plus a
  deep-copied private `_params`; `params` property returns a fresh deep copy
  each access. `to_dict(self) -> dict[str, JSONValue]`.
- `ResponseReceipt` (frozen dataclass, `init=False`): one successful HTTP
  response's evidence: `scope, retrieved_at_utc, status_code, body_kind:
  Literal["http_entity_bytes","unavailable_legacy_json","withheld_sensitive_entity"],
  entity_bytes, payload`. `payload` property deep-copies. `legacy_evidence(self)
  -> dict[str, JSONValue]` returns the original attrs-style JSON schema
  without adding raw bytes.
- `SeriesAcquisition` (frozen dataclass): `series_id: str`, `metadata:
  ResponseReceipt`, `observation_pages: tuple[ResponseReceipt, ...]`.
- `AcquisitionResult` (frozen dataclass, `init=False`): the full acquisition
  snapshot: finite events plus durable evidence. Properties `events,
  raw_observations, raw_missing_observations, tombstone_events, provenance`
  each return a deep copy. `receipts` flattens every acquisition's metadata
  receipt plus its observation-page receipts into one tuple of the stored
  (frozen, self-copying) `ResponseReceipt` objects; it does not deep-copy
  them. Two public fields are returned as stored: `acquisitions:
  tuple[SeriesAcquisition, ...]` and `date_provenance: DateProvenance`, the
  latter always reconstructed as a default `DateProvenance()`.

### Invariants

- `ResponseReceipt.__init__` raises `ValueError` if `body_kind ==
  "http_entity_bytes"` does not match whether `entity_bytes is not None`.
- Every public property on `RequestScope` and `ResponseReceipt`, and every
  `AcquisitionResult` property except `receipts`, returns a `deepcopy` of its
  stored value rather than the live private object.
- `AcquisitionResult.__init__` copies the incoming events frame and its
  `.attrs` rather than storing the caller's frame by reference.
- No credential, transport, or client object is ever stored on
  `AcquisitionResult`.
- Module import performs no I/O of any kind.

### Tests

`tests/shared/test_alfred.py`, `tests/shared/test_csv_snapshots.py`,
`tests/shared/test_csv_writes.py`, `tests/shared/test_csv_contracts.py`.

---

## src/abacus_core/alfred.py

Client for the ALFRED (ArchivaL FRED) vintage-aware API. It fetches every
historical realtime revision of a FRED series ("all vintages"), converts the
raw provider rows into the shared Abacus event contract (finite observations
plus a raw evidence sidecar), and exposes both a modern typed `AlfredClient`
and a legacy positional function API (`build_macro_frame`, `fred_get_json`)
that forwards to the same client. It does not fetch a "latest" fallback value,
does not invent a release timestamp for a series, and does not substitute a
stale value for a missing or withdrawn observation: those are tracked
explicitly as first-class "tombstone" records that participate in as-of
selection.

### Public API

- `class LegacyResponse(Protocol)`: compatibility response shape
  (`raise_for_status()`, `json()`) used by injected legacy transports whose
  fakes may not expose `status_code`/`content`.
- `utc_now() -> datetime`: returns `datetime.now(timezone.utc)`; the default
  clock when no clock is injected.
- `fred_get_json(endpoint, params, *, timeout=FRED_TIMEOUT_SECONDS,
  retries=FRED_RETRIES, transport=None) -> dict[object, object]`: legacy
  one-page fetch returning raw decoded JSON, with bounded retry.
- `alfred_interval(raw_date: str, period_policy: str) -> tuple[pd.Timestamp,
  pd.Timestamp]`: maps one raw ALFRED observation date to its declared
  inclusive economic period `(period_start, period_end)` under a named
  `period_policy` (e.g. `"calendar_month"`, `"calendar_quarter"`,
  `"week_ending_saturday"`). Validates the raw date actually matches the
  policy's expected weekday/day-of-month and raises `ValueError` otherwise.
- `make_alfred_temporal_sidecar(raw_missing, period_policies, *,
  tombstone_observations=None) -> TemporalSidecar[AlfredTemporalPayload]`:
  builds the metadata object the shared temporal selector
  (`abacus_core.temporal`) uses to reconstruct as-of / state-history views.
- `attach_alfred_temporal_sidecar(events, raw_missing, period_policies, *,
  tombstone_observations=None) -> pd.DataFrame`: attaches that sidecar
  without altering the finite six-column schema.
- `normalize_alfred_observations(series_id, observations, *, native_cadence,
  provider_frequency, period_policy) -> pd.DataFrame`: converts raw ALFRED
  rows into a validated finite-event frame plus attached raw-evidence attrs.
  Missing/withdrawn rows are kept in `raw_missing_observations`/
  `tombstone_observations` attrs and used for as-of selection but never enter
  the finite event rows themselves.
- `normalize_alfred_source(series_id, observations, *, native_cadence,
  provider_frequency, period_policy) -> tuple[pd.DataFrame,
  tuple[EconomicObservationV1, ...]]`: pure full-history normalization that
  also returns the shared `EconomicObservationV1` tuple, including ordinary
  missing rows; does not assert coverage, authenticity, or qualification.
- `validate_alfred_metadata(series_id, payload, *, declaration) ->
  tuple[str, str, str]`: pure check that FRED series metadata (cadence,
  frequency label) is consistent with an explicit `SeriesDeclaration`.
- `validate_alfred_page(payload, *, offset, page_limit, expected_count=None)
  -> tuple[int, list[dict[str, JSONValue]]]`: pure validation of one
  paginated `series/observations` response: checks the reported `count`
  hasn't changed across pages and that `offset`/`limit` are consistent. Does
  not itself check cross-page row duplication (left to the caller).
- `load_series_config(project_root=None) -> tuple[SeriesRegistry,
  SeriesContract]`: lazily imports and delegates to
  `abacus_core.series.load_series_config`; the module explicitly avoids
  loading series configuration at import time.
- `selected_series(registry, contract, purpose="model_v1") ->
  list[SeriesDeclaration]`: delegates to the central series-selection
  authority.
- `build_macro_frame_from_config(project_root, start, end,
  purpose="model_v1", **kwargs) -> pd.DataFrame`: loads validated
  declarations from project config and fetches their full ALFRED history.
- `class AlfredClient`: the injectable acquisition client.
  `__init__(self, transport=None, key_provider=None, clock=None, *,
  legacy_transport=None)`: it performs no I/O, but raises `ValueError` if both
  `transport` and `legacy_transport` are supplied. The seams default to
  `RequestsTransport`, an environment-based `FRED_API_KEY` reader, and
  `utc_now`; `legacy_transport` is the positional-callable shape
  `build_macro_frame` itself uses.
  - `acquire(self, series_ids, start, end, *, declarations=None, as_of=None,
    options=None) -> AcquisitionResult`: the primary entry point: fetches
    metadata + full-vintage observations for each series, normalizes and
    concatenates them, returns an `AcquisitionResult`. `as_of` is explicitly
    rejected (must be `None`): snapshotting must be done afterward via the
    re-exported `events_asof`.
  - `acquire_from_config(self, project_root, start, end,
    purpose="model_v1", *, options=None, evidence_documents=None) ->
    AcquisitionResult`: loads declarations from the checkout's config and
    acquires them.
  - `acquire_configured(self, registry, contract, start, end,
    purpose="model_v1", *, project_root=None, evidence_documents=None,
    options=None) -> AcquisitionResult`: same as above with an
    already-loaded registry/contract.
  - `acquire_request(self, request: AcquisitionRequestV1, *, declarations) ->
    AcquisitionResult`: accepts a typed request envelope; requires the
    request's realtime bounds to be the full archive (`1776-07-04` to
    `9999-12-31`) or raises.
- Re-exports (explicit `X as X` aliases at the top of the module, so they are
  importable from here): `EVENT_COLUMNS`, `TOMBSTONE_COLUMNS`, `DateLike`,
  `TemporalSidecar`, `CallableTemporalSidecar`, `attach_temporal_sidecar`,
  `events_asof`, `events_asof_state`, `events_asof_with_state`,
  `events_with_state`, `first_disclosed`, `validate_events`,
  `validate_tombstone_events` (from `abacus_core.temporal`);
  `AcquisitionResult` and `ResponseReceipt` (from `abacus_core.alfred_types`).
- `build_macro_frame(series_ids, start, end, as_of=None, *,
  declarations=None, transport=None, timeout=FRED_TIMEOUT_SECONDS,
  retries=FRED_RETRIES, page_limit=FRED_PAGE_LIMIT, key_provider=None,
  clock=None) -> pd.DataFrame`: legacy function-style API; builds an
  `AlfredClient` internally and returns just the `.events` frame.

### Invariants

- Never fetches a "latest" fallback or fabricates a release timestamp;
  `known_at` is always derived as `realtime_start + 1 calendar day (UTC)`.
- `as_of` snapshotting is explicitly unsupported at the acquisition
  boundary: both the internal acquisition path and `build_macro_frame` raise
  `ValueError` if `as_of is not None`.
- Retries are bounded: request attempts equal `retries + 1`; `retries` must be
  an int in `[0, 5]`; timeout in `(0, 120]` seconds; page_limit in
  `[1, 100000]`.
- Only a fixed set of HTTP statuses is retryable (`408, 429, 500, 502, 503,
  504`); other 4xx/5xx statuses raise immediately.
- Credentials and authenticated URL text are never persisted in acquisition
  evidence: sanitization strips fields matching a fixed secret-field set and
  any text matching an auth-text pattern or containing the API key; a receipt
  is marked `"withheld_sensitive_entity"` and drops raw bytes if sanitization
  changed the payload or the raw text is sensitive.
- Realtime validity intervals for a given observation must be contiguous and
  non-overlapping; a gap or overlap raises `ValueError`.
- A series' latest version must be either an open finite interval ending at
  `9999-12-31` or an open terminal withdrawal ending there; otherwise raises.
- Duplicate raw observation versions (`date, realtime_start, realtime_end`)
  raise `ValueError`, and duplicates encountered during pagination raise
  separately.
- Missing/withdrawn observation validity intervals for the same series+date
  must not overlap.
- `AcquisitionResult`'s frame, tuple, and dict properties return deep copies,
  so mutating a returned frame or tuple never corrupts the client's internal
  state; `receipts` is the exception, returning the stored frozen receipt
  objects themselves.
- Pagination cannot detect same-count row substitutions between pages,
  documented as a known limitation, not silently claimed as safe.

### Tests

`tests/shared/test_alfred.py` is the primary test file. Also imported directly
by `tests/shared/test_temporal.py`, `tests/shared/test_transformations.py`,
and `tests/shared/test_derived.py`, and reached transitively (through
`cache.py`/`cache_writer.py`) by `tests/shared/test_csv_snapshots.py`,
`tests/shared/test_csv_writes.py`, `tests/shared/test_materialize.py`, and
`notebook/tests/test_csv_source.py`. `tests/shared/test_diagnostics.py`,
`tests/shared/test_scaling.py`, and `tests/shared/test_evidence_snapshot.py`
reference the module only to assert it is *not* imported.

---

## src/abacus_core/edgar.py

Client for SEC EDGAR's `companyfacts` API, used to pull as-filed USD revenue
facts for a declared set of CIKs (company identifiers) and derive quarterly
fiscal revenue events. It owns the HTTP/rate-limiting/byte-budget mechanics
and raw-fact extraction, but delegates all quarterly-period selection logic
(duration filtering, tag priority, accession-as-version) to
`abacus_core.temporal.fiscal_revenue_events`. It has no hardcoded universe of
companies and no fallback behavior: every CIK/concept must be explicitly
declared by the caller. SEC EDGAR needs no API key; the only identity the
module owns is the required SEC User-Agent, read from `SEC_USER_AGENT`
(`EDGAR_USER_AGENT_ENV`) when not injected, and stripped from all persisted
evidence. As noted in
[docs/architecture.md](architecture.md#corporate-revenue-is-declared-but-dormant),
nothing in the active materialization pipeline currently calls this module.

### Public API

- Module constants and type aliases exported alongside the classes below:
  `EDGAR_API_ORIGIN`, `EDGAR_COMPANYFACTS_ENDPOINT`, `EDGAR_USER_AGENT_ENV`,
  `EdgarErrorCode`, `EdgarQualificationStatus`. `EDGAR_DEFAULT_CONCEPTS` (five
  us-gaap revenue tags) is exported for callers assembling declarations but is
  never consulted by this module; it is not a fallback.
- `class EdgarError(ValueError)`: carries a fixed `code: EdgarErrorCode`
  (e.g. `"user_agent_required"`, `"budget_exceeded"`, `"rate_limited"`,
  `"malformed_facts"`, `"no_usable_facts"`). `errors(self) -> list[dict[str,
  str]]`.
- `EdgarSourceDeclaration` (frozen dataclass): one CIK plus its ordered
  revenue-concept priority list and taxonomy (default `"us-gaap"`). Validates
  the CIK is a 10-digit nonzero string, concepts are a nonempty unique tuple,
  and auto-derives `source_id` as `f"EDGAR_CIK_{cik}"` if not given.
  `to_dict(self) -> dict[str, JSONValue]`.
- `EdgarConceptDeclaration` (frozen dataclass): registry-level qualification
  state for one `(taxonomy, concept)` pair.
- `EdgarPolicy` (frozen dataclass): declared wire/acquisition limits.
  `unit` is pinned to `"USD"` and `forms` pinned to a fixed 4-form tuple; any
  other value raises at construction.
- `EdgarRegistry` (frozen dataclass): the full declared registry (concepts +
  sources + selection status/policy). Cross-validates that every source's
  concepts are declared in the concept list and that an `"approved"`
  selection matches the source CIKs exactly.
- `EdgarFetchOptions` (frozen dataclass): `timeout, retries, page_limit,
  max_response_bytes, max_total_bytes, max_facts,
  min_request_interval_seconds`, each bounds-checked at construction.
- `EdgarFact` (frozen dataclass, `init=False`): one detached companyfacts
  fact, keeping its original JSON via a `raw` property that deep-copies.
  Validates `start`/`end` are both present or both absent.
- `class EdgarTransport(Protocol)` / `class RequestsEdgarTransport`: injectable
  HTTP seam; the default lazily imports `requests` only when used.
- `load_edgar_registry(path) -> EdgarRegistry` and `load_edgar_sources(path)
  -> tuple[EdgarSourceDeclaration, ...]`: load and strictly validate a JSON
  registry file (fixed schema id `"abacus-edgar-sources-v1"`, fixed
  `api_origin`/`companyfacts_endpoint`/`user_agent_env`).
- `parse_edgar_declaration(value) -> EdgarSourceDeclaration`: validates one
  declaration dict without any I/O.
- `normalize_companyfacts(payload, declaration, observation_start,
  observation_end, *, max_facts=EDGAR_DEFAULT_MAX_FACTS) ->
  tuple[tuple[EdgarFact, ...], pd.DataFrame]`: pure parsing of one
  companyfacts JSON document into raw facts plus fiscal-quarter events;
  aliased as `parse_companyfacts` and `companyfacts_to_events`.
- `EdgarAcquisition` (frozen dataclass, `init=False`): detached raw facts +
  events + receipts + provenance. Properties `events, raw_facts, provenance`
  deep-copy; `acquisition_artifact_sha256` and `economic_content_sha256` are
  deterministic content hashes over sanitized, sorted projections: the
  artifact hash covers declarations+receipts (retrieval/wire identity), the
  content hash covers raw facts+events (economic identity), so re-fetching
  the same facts from a differently-shaped response yields the same content
  hash but potentially a different artifact hash.
- `EdgarCsvSnapshot` (frozen dataclass): the five serialized CSV payloads
  (`manifest, facts, events, receipts, selection`) plus `snapshot_id` and
  `economic_content_sha256`, with a `files` property returning the five
  `(name, bytes)` pairs.
- `serialize_csv_snapshot(acquisition) -> EdgarCsvSnapshot`: serializes an
  acquisition into five deterministic CSV files (`manifest, facts, events,
  receipts, selection`) with no filesystem paths or live claims embedded.
- `class EdgarClient`, aliased `CompanyFactsClient`: the acquisition client.
  - `acquire(self, declarations, observation_start, observation_end, *,
    options: EdgarFetchOptions | FetchOptions | None = None) ->
    EdgarAcquisition`: fetches one companyfacts document per declared CIK,
    extracts configured concepts, and concatenates fiscal revenue events
    across all declarations. A shared `abacus_core.types.FetchOptions` is
    accepted and converted (timeout/retries/page_limit only); any other type
    raises `EdgarError("configuration")`. Raises
    `EdgarError("no_usable_facts")` if every declaration yields zero
    in-range events. With zero declarations, returns an empty
    `EdgarAcquisition` rather than erroring.

### Invariants

- The SEC User-Agent must be non-empty, untrimmed-equal to itself, contain
  `"@"`, and have no control characters, or acquisition raises
  `EdgarError("user_agent_required")`.
- Requests are throttled to at least `min_request_interval_seconds` apart
  (default `0.11s`): a documented courtesy/compliance limit against SEC's
  rate rules.
- Retries are bounded (`retries + 1` attempts per CIK, capped at 5), with
  only a fixed retryable-status set treated as retryable.
- Response size is double-capped: per-response (`"response_too_large"`) and
  cumulative across all declarations (`"budget_exceeded"`).
- Fact count is capped by `max_facts`; exceeding it raises
  `EdgarError("budget_exceeded")` mid-parse, and the remaining budget is
  threaded across declarations.
- Duplicate facts (same series/taxonomy/concept/start/end/accession) raise
  `EdgarError("duplicate_fact")`.
- Only the `"USD"` unit is read from companyfacts; other units are ignored,
  not errored. `EdgarPolicy.unit` is pinned to `"USD"` at construction.
- Forms are fixed to `("10-Q", "10-Q/A", "10-K", "10-K/A")`; `EdgarPolicy`
  rejects any other set.
- Credentials/User-Agent text are stripped from all persisted evidence, and a
  receipt is marked `"withheld_sensitive_entity"` (raw bytes dropped) if
  sanitization changed the payload or raw text still looks sensitive.
- `EdgarAcquisition.__init__` validates before freezing: unique CIKs across
  declarations, unique fact keys, every fact's `series` matches a declared
  source, and every receipt's `retrieved_at_utc` is UTC-aware; malformed
  input raises `EdgarError`, never silently drops rows.
- Quarter-duration filtering (70–110 days) is explicitly delegated to
  `fiscal_revenue_events`, not implemented in this module.

### Tests

`tests/shared/test_edgar.py`.

---

## src/abacus_core/source_resources.py

A small, purely in-memory carrier for "source resource sets": an ordered,
content-addressed table of caller-supplied file bytes (the raw source
documents backing a data acquisition), plus named bindings from a "purpose"
string to one specific resource set's identity. It never reads a directory,
fetches data itself, or picks a replacement resource set; it only validates
and resolves what the caller already supplied. Identity hashing itself is
delegated to `abacus_core.delivery.resource_sha256`.

### Public API

- `SOURCE_RESOURCE_FORMAT = "abacus-source-resource-set-v1"` and
  `SOURCE_RESOURCE_PATHS = RESOURCE_PATHS`: the fixed logical-path ordering
  re-exported from `delivery`.
- `type SourceResourceErrorCode`: one of `"UNSUPPORTED_FORMAT",
  "INVALID_RESOURCE_SET", "RESOURCE_IDENTITY_MISMATCH", "LIMIT_EXCEEDED",
  "INVALID_BINDING", "UNBOUND_PURPOSE", "BINDING_MISMATCH"`.
- `class SourceResourceError(ValueError)`: `__init__(self, code:
  SourceResourceErrorCode)`; message is always `"Abacus source resources: " +
  code`.
- `SourceResourceSet` (frozen dataclass): `format: str`, `files:
  tuple[FilePayload, ...]`, `resource_sha256: str`.
  - `classmethod from_files(cls, files, *, format=SOURCE_RESOURCE_FORMAT) ->
    SourceResourceSet`: computes the identity hash from the given files
    rather than requiring the caller to precompute it.
  - `logical_paths` property; `file_table(self) -> dict[str, bytes]`:
    path-to-bytes map, filesystem-free.
- `SourceResourceBinding` (frozen dataclass): `purpose: str,
  resource_sha256: str`; no default/fallback resource.
- `SourceResourceCatalog` (frozen dataclass): `resource_sets:
  tuple[SourceResourceSet, ...]`, `bindings: tuple[SourceResourceBinding,
  ...]`.
  - `resolve(self, purpose: str) -> SourceResourceSet`: looks up the binding
    for `purpose` and returns the matching resource set.

### Invariants

- `SourceResourceSet.__post_init__` recomputes the resource identity from
  `files` and raises `SourceResourceError("RESOURCE_IDENTITY_MISMATCH")` if it
  doesn't match the declared `resource_sha256`: a stale or hand-edited hash
  is always caught.
- `resource_sha256` must be a 64-character lowercase hex string or
  `SourceResourceError("INVALID_RESOURCE_SET")` is raised.
- `SourceResourceCatalog.__post_init__` rejects duplicate resource-set
  identities and duplicate binding purposes at construction time, before any
  `resolve()` call.
- `resolve()` never falls back to a default: an unbound purpose raises
  `"UNBOUND_PURPOSE"`, and a purpose bound to zero or more-than-one matching
  resource set raises `"BINDING_MISMATCH"`.
- `file_table()` builds its map purely from the already-supplied
  `FilePayload` objects; it does not consult the filesystem.
- A resource-identity computation failure from `delivery.resource_sha256`
  (e.g. exceeding a size limit) is translated to `"LIMIT_EXCEEDED"` or
  `"INVALID_RESOURCE_SET"`, never re-raised as the underlying `DeliveryError`.

### Tests

`tests/shared/test_source_resources.py`.

---

## src/abacus_core/contracts.py

Strict, validation-layer data contracts for two families of envelopes:
acquisition/archive requests sent to the ALFRED provider, and the three CSV
row/manifest envelopes for a published snapshot (`manifest.csv`,
`observations.csv`, `receipts.csv`; the fourth snapshot file,
`selection.csv`, has no envelope class here: only its column tuple
`CSV_SELECTION_COLUMNS_V1`). Every envelope validates its payload at
construction using a private, strict Pydantic model (`extra="forbid"`,
`strict=True`, `allow_inf_nan=False`, `frozen=True`), then exposes a
read-only surface: typed properties on the acquisition/archive and manifest
envelopes, `from_json()`, `to_dict()`/`to_json()`, and per-envelope
conversions (`CsvObservationV1.to_source()`, `CsvReceiptV1.to_reference()`):
the row envelopes expose conversions rather than per-field properties. The
Pydantic models themselves are never exposed publicly because their raw
`ValidationError.errors()` output could leak rejected credentials or other
sensitive input. All public failures collapse into two fixed,
input-independent exceptions (`ContractValidationError`,
`CsvContractValidationError`) that never retain the caller's data. This
module corresponds to the "Declaration" and "Publication" stages described in
[docs/data-pipeline.md](data-pipeline.md): it defines the v1/v2 acquisition
request envelopes and the CSV snapshot contract, but does not itself perform
normalization, event validation, semantic linkage checks, or qualification.

### Public API

- `AcquisitionRequestV1(payload: object)`: validates a credential-free
  ALFRED acquisition scope for `purpose="model_v1"` or `"cadence_probes"`.
  Enforces ordered date bounds (`observation_start <= observation_end`,
  `realtime_start <= realtime_end`), a nonempty set of unique `series_ids`,
  and bounded `FetchOptions` (timeout ≤120s, retries ≤5, page_limit ≤100000).
- `AcquisitionRequestV2(payload: object)`: validates the "qualification
  companions" acquisition scope (schema `abacus-acquisition-request-v2`); its
  scope validator rejects any `purpose` other than
  `"qualification_companions"` and requires the full realtime archive bounds
  (`"1776-07-04"` to `"9999-12-31"`): a narrower realtime window is invalid
  for this purpose.
- `ArchiveManifestV1(payload: object)`: wraps an acquisition request
  together with `retrieved_at_utc` (must be an aware UTC ISO timestamp
  matching a strict regex), a nonnegative `raw_observation_count`, and a
  fixed `availability_convention`.
- `CsvObservationV1(payload: object)` / `.to_source() -> SourceObservationV1`:
  a typed, decoded `observations.csv` row (series, date, realtime_start/
  end, raw_value_type, raw_value). Its scalar-tag validator enforces that
  `raw_value_type` exactly matches the Python type of `raw_value`
  (`"null"`/`"str"`/`"int"`/`"float"`) and that `realtime_start <=
  realtime_end`. This is a decode-only boundary: it does not perform ALFRED
  numeric-string parsing.
- `CsvReceiptV1(payload: object)` / `.to_reference(*,
  local_body_availability=...) -> ReceiptReferenceV1`: a decoded
  `receipts.csv` row. Its scope validator checks that `receipt_id ==
  f"{series}:{role}:{page_index}"`, that a `"metadata"` role receipt is
  always `page_index=0` against the `"series"` endpoint, that any other role
  must target `"series/observations"`, that the embedded request's
  `series_id` matches the row's `series`, and that `body_kind ==
  "http_entity_bytes"` iff `entity_sha256` is present. `to_reference` further
  requires `local_body_availability` to be consistent with `body_kind` or
  raises `CsvContractValidationError`.
- `CsvSnapshotManifestV1(payload: object)`: the full per-snapshot manifest
  (`manifest.csv`'s embedded `manifest_json`). Its scope validator is the
  heaviest check in the module: it requires the archive request's realtime
  bounds to be the full native archive; that `declarations` and
  `series_counts` list series in exactly the same order as the request's
  `series_ids`; that summed `observation_count` across series equals both
  `archive.raw_observation_count` and `files["observations.csv"].row_count`;
  that summed `metadata_receipt_count + len(pages)` equals
  `files["receipts.csv"].row_count`; and that each series' pages form a
  contiguous, correctly offset sequence.
- `ContractValidationError` / `CsvContractValidationError`: both
  fixed-message `ValueError` subclasses whose `.errors()` returns a single
  synthetic `TypedDict` entry; neither ever exposes the invalid payload,
  field locations, or the underlying Pydantic exception.

### Invariants

- CSV envelope construction never surfaces the underlying pydantic
  `ValidationError` or its input-derived detail, always re-raised as a fixed
  diagnostic.
- `AcquisitionRequestV2` is scoped to exactly one purpose and exactly the
  full realtime archive; any other combination is rejected.
- A CSV observation's declared `raw_value_type` must match the actual Python
  type of `raw_value`, including the `"null"` case.
- A CSV receipt's `receipt_id` is not a free-form string but a derived
  triple; a receipt whose embedded JSON body doesn't match its own series is
  rejected.
- `CsvSnapshotManifestV1` cross-validates declared row/observation/receipt
  counts against the manifest's own per-series page breakdown, not just
  against each other in isolation: a manifest can be internally
  self-consistent everywhere except one field and still fail.
- All CSV/JSON scalars pass through the module's raw-scalar/JSON-value
  helpers, so `bool` cannot silently pass as `int` and non-finite floats are
  rejected.
- `CsvSnapshotManifestV1.to_dict()` uses `by_alias=True` unlike the base
  envelope's `to_dict()`, because its nested `files` model's fields
  (`observations.csv`, `receipts.csv`) are Python-illegal identifiers stored
  under field aliases, and `by_alias=True` is what propagates those aliases
  into the dump.

### Tests

`tests/shared/test_contracts.py` is dedicated to the non-CSV envelopes
(`AcquisitionRequestV1`, `AcquisitionRequestV2`, `ArchiveManifestV1`,
`ContractValidationError`). `tests/shared/test_csv_contracts.py` is dedicated
to the CSV envelope family. `tests/shared/test_foundations.py` covers the
optional-dependency behavior of this module (importing `abacus_core.contracts`
without `pydantic` raises a guided `ImportError`). Incidental references
(constructing these envelopes as fixtures, not exercising the module's own
validation): `tests/shared/test_csv_snapshots.py`, `tests/shared/test_alfred.py`,
`tests/shared/test_csv_writes.py`, `notebook/tests/test_csv_source.py`.

---

## src/abacus_core/experiment_contracts.py

This module defines the objects that carry state between phases of the
forecasting experiment (graph estimation, forecasting, run identity), each
validating its own invariants at construction so a leakage bug is caught when
the object is built rather than three phases downstream. It deliberately does
not redefine panel construction, fold membership, or wire/CSV formats; those
belong to `temporal.py`, `timing.py`, and `contracts.py` respectively; this
module only adds the horizon-aware embargo/purge rules and cross-checks that
`timing.FoldWindow` deliberately leaves unenforced. Its module docstring's
invariant-coverage map marks items 3, 7, and 11 of the project's 13-item
invariant list as living here; several others are explicitly out of scope and
enforced elsewhere (item 12 is delegated to `temporal.events_asof`; item 9 is
blocked pending a schema delta). This module
is forward-looking infrastructure for a forecasting layer that is not yet
built on top of the CSV publication described elsewhere in this reference.

### Public API

- `required_embargo_months(horizon: int) -> int`: returns `max(3, horizon -
  1)`: the minimum embargo, in months, required given that the target is an
  MA(h-1) construction that overlaps at h > 4.
- `assert_embargo_sufficient(fold_window, horizon) -> None`: raises
  `ContractViolation` if the fold's declared `embargo_positions` length is
  less than `required_embargo_months(horizon)`. A longer-than-required
  embargo is accepted (merely wasteful of training rows).
- `assert_purge_matches_horizon(fold_window, horizon) -> None`: raises
  `ContractViolation` unless the fold's `purge_positions` length is exactly
  equal to `horizon`: unlike the embargo, this is an equality check, not a
  minimum, because a purge longer than h silently changes the label-count
  assumption downstream.
- `last_label_eligible_origin(fold_window, horizon) -> pd.Timestamp`:
  returns the last training origin whose forward h-month label stays inside
  the fold's training window. Branches on whether the fold's purge already
  covers the horizon; getting this branch wrong double-purges.
- `EdgeSet` (frozen dataclass): the estimated graph for one fold: `fold,
  edges, estimator, arm, lag_order, estimation_start/end`, optional
  `horizon`, `statistic`, `p_value`, `excluded_pairs`. `__post_init__`
  enforces, in order: a valid estimator name; timestamps normalized onto the
  fold's timezone-naive grid; `estimation_start <= estimation_end`; that the
  estimation window is fully inside `[fold.train_start, fold.train_end]`
  (explicitly documented as leakage otherwise); that any forward-label
  estimator (`"granger"`, `"correlation"`) declares a `horizon`; that whenever
  a `horizon` is declared (by any estimator, not only a forward-label one),
  the estimation window ends no later than `last_label_eligible_origin`; and that
  no edge (in either direction) matches an entry in `excluded_pairs`, and no
  self-edges exist.
- `Forecast` (frozen dataclass): a single scored prediction: `fold, origin,
  horizon, target_date, model_id, arm, seed, value, target_object`.
  `__post_init__` enforces that `origin` is one of the fold's own
  `test_origins`; that `target_date` is exactly `origin + horizon` month-ends;
  that `target_object` matches the frozen definition
  `"annualized_forward_cumulative_h_month_dlog_CPIAUCNS_NSA"` exactly (stops a
  YoY figure being scored against a cumulative-dlog forecast); and that
  `seed` is not `None`.
- `ExperimentRun` (frozen dataclass): the manifest for one fitted run:
  `run_id, code_commit, config_hash, prereg_hash, seed, hyperparameters, arm,
  timestamp, gpu_hours`. `__post_init__` enforces `code_commit` is a full
  40-hex-character git SHA (not an abbreviation), `config_hash`/`prereg_hash`
  are 64-hex-character SHA-256 digests, `hyperparameters` normalizes to pure
  JSON values, and (if `FROZEN_PREREG_HASH` is set) `prereg_hash` must match
  it exactly. `.manifest_hash` property is a SHA-256 over the canonical JSON
  of the run's identity fields, using the package's canonical digest function
  so key order never affects the hash.

### Invariants

- The embargo requirement is a floor, the purge requirement is an equality.
- `EdgeSet` rejects estimation windows that reach outside `[fold.train_start,
  fold.train_end]`, explicitly labeled "This is leakage" in the source.
- A forward-label edge set with no declared `horizon` is rejected outright;
  one with a horizon is rejected if its estimation window's forward label
  would read past `train_end`.
- `excluded_pairs` matching is undirected: pairs are canonicalized to
  lexical order before comparison, so a construction-overlap pair is caught
  regardless of which direction the edge was estimated.
- `Forecast.target_date` must equal `origin + horizon` month-ends exactly; no
  other date is accepted.
- `ExperimentRun.code_commit` must be the full 40-character hex git hash; an
  abbreviated hash is rejected because it would digest differently at every
  length.
- `ExperimentRun.manifest_hash` changes if and only if one of its declared
  identity inputs changes; it uses the canonical digest serializer used
  throughout the package, not a naive string join.
- Invariant 9 ("last visible month == frozen lag") is not enforced in this
  module; `model/invariants.py` holds `assert_publication_lags`.

### Tests

`tests/shared/test_experiment_contracts.py`.

---

## src/abacus_core/series.py

Validates the declared ALFRED source registry (`config/alfred_series.json`)
and macro data contract (`config/macro_data_contract.json`): the
"declaration" stage described in [docs/data-pipeline.md](data-pipeline.md).
It performs no acquisition; validation only checks that the declared registry
and contract are internally consistent, that referenced evidence text
actually contains the claimed series ID, and that the closed policy fields
have not been silently loosened. It supports the legacy
`abacus-macro-data-contract-v1` envelope, the closed `v2` envelope (v1 plus
`publication_lags` and `construction_overlap_pairs`), the active closed `v3`
envelope (v1 plus `source_request`, with the source-preview target policy), and
the closed `v4` envelope (v1 plus all three). Each schema's field set is matched
exactly in both directions, so `v3` is not a superset of `v2` and a v3 contract
carrying `publication_lags` or `construction_overlap_pairs` is still rejected:
`v4` is the version under which a source-preview contract declares them. Schema
versions are append-only, so adding `v4` leaves every existing `v1`/`v2`/`v3`
declaration validating exactly as before. `is_source_preview_schema(schema)`
reports whether a schema selects the source-preview mode, which `v3` introduced
and `v4` retains; downstream source-preview branches call it instead of
comparing against a single literal.

### Public API

- `validate_series_config(registry, contract, *, project_root=None,
  evidence_documents=None) -> None`: full semantic validation of the
  registry+contract pair. Supplied `evidence_documents` text takes precedence
  over reading the filesystem, even when a root is also given.
- `load_series_config(project_root=None, *, evidence_documents=None) ->
  tuple[SeriesRegistry, SeriesContract]`: reads
  `config/alfred_series.json` and `config/macro_data_contract.json` under an
  explicit root, validates them, and returns the parsed objects. Requires an
  explicit `project_root`: it never discovers a checkout implicitly.
- `selected_series(registry, contract, purpose="model_v1") ->
  list[SeriesDeclaration]`: returns the ordered original declarations named
  by `contract["selection"][purpose]` (`model_v1` or `cadence_probes`).
- `selected_companion_series(registry, contract, selection) ->
  list[SeriesDeclaration]`: returns a separately-declared "qualification
  companion" scope that must be disjoint from both `model_v1` and
  `cadence_probes`: it cannot widen the closed V1 selection.
- `canonical_config_digest(registry, contract) -> str`: SHA-256 over the
  JSON-serialized `{registry, contract}` pair with sorted keys: key order
  and whitespace are irrelevant, but list order is significant.
- `is_source_preview_schema(schema) -> bool`: reports whether a contract
  schema string is a source-preview envelope (`v3` or `v4`). Downstream
  source-preview branches call it so that adding a version does not require
  finding every literal comparison.

### Invariants

- The series catalog must contain between 30 and 50 candidate declarations.
- A series `source_url` must be exactly
  `https://fred.stlouisfed.org/series/{id}`: no query string or credentials
  permitted.
- An evidence reference is checked only lexically: the locator string must
  literally appear as a substring of some line in the named document; there
  is no semantic verification.
- Nothing in the declared config can assert acquisition; two separate fields
  enforce that independently. Each registry entry carries its own
  `qualification_status`, constrained to `"not_acquired"`,
  `"pending_qualification"`, or `"excluded"` (`series.py:481`); separately, the
  contract-level `qualification.status` is fixed to `"not_acquired"` with
  `metadata_check_is_source_qualification` fixed to `False`
  (`series.py:698-702`). Passing metadata validation never certifies that a
  source is scientifically qualified.
- For the `v3` (active) contract, the target policy must reference
  `CPIAUCNS` with `channels=["level"]`, `target_outputs=[]`, and
  `preview_only=True`: no target transformation is authorized; the legacy
  `v1`/`v2` target policy instead requires exactly three fixed `CPIAUCSL`
  outputs (level/MoM/YoY) with `training_enabled`/`inference_enabled` fixed
  `False`.
- `construction_overlap_pairs` (v2) must use known IDs in strict lexical
  order, reject self-pairs, and reject duplicates.
- `selection.model_v1` and `selection.cadence_probes` must be disjoint sets;
  `v3` requires `CPIAUCNS` in `model_v1`, while pre-`v3` requires `CPIAUCSL`
  in `model_v1`.

### Tests

`tests/shared/test_series.py` is the dedicated suite.
`tests/shared/test_evidence_snapshot.py` and `tests/shared/test_materialize.py`
also import this module, mainly `canonical_config_digest` and
`validate_series_config`. `tests/shared/test_alfred.py` imports it too, but
only for `load_series_config` and `SeriesConfigError`.

---

## src/abacus_core/timing.py

Pure, data-free calendar contracts for monthly walk-forward evaluation: an
immutable `TimingPolicy` declaring fold shape, `build_monthly_folds` which
turns a month-end index and a policy into explicit row-position folds, and
`FoldWindow`, an immutable fold record with validated, non-overlapping
train/purge/embargo/validation/test position sets. It does not fetch data,
fit anything, or infer a purge width from a forecast horizon.

### Public API

- `class TimingPolicy`: frozen dataclass with a custom `__init__` accepting
  alias keywords (`stage`/`wave_id` for `stage_id`, `rolling_years` for
  `rolling_window_years`). Validates: `mode` is `expanding` or `rolling`;
  `test_months > 0`; `embargo_months > 0` (embargo is mandatory and nonzero
  even for expanding mode); `rolling_window_years` only allowed (and
  required) for `rolling` mode, must be `5` or `10`; for rolling,
  `purge_months + embargo_months` must leave at least one training month in
  the window. Exposes `identity` (SHA-256 of the canonical declaration) and
  read-only aliases (`policy_id`, `stage`, `rolling_years`, etc.).
- `class FoldWindow`: frozen dataclass validated in `__post_init__`:
  train/validation/test/purge/embargo position sets must be pairwise
  disjoint; train must precede validation (or test if no validation); the
  validation block must end immediately before the test block begins
  (`validation[-1] + 1 == test[0]`), though neither block's own positions are
  checked for internal contiguity; the entire gap between
  train and validation/test must equal exactly `purge_positions ∪
  embargo_positions`; `embargo_positions` must be nonempty regardless of
  mode. Derives `train_start/end`, `validation_start/end`, `test_start/end`,
  and three release cutoffs. Exposes `identity` (SHA-256 of the full fold).
- `build_monthly_folds(month_ends, policy, *, n_folds=4,
  min_train_months=None) -> tuple[FoldWindow, ...]`: builds deterministic
  folds from an increasing `pd.DatetimeIndex` of month-ends.
  `mode="rolling"` requires `policy.rolling_status == "verified"`, else
  raises `RollingUnavailableError`; rolling folds use a fixed span
  (`rolling_window_years * 12`) with training width `span - (purge+embargo)`
  and step by `test_months`. Expanding folds use an expanding train prefix
  from position 0. `n_folds=None` builds every fold that fits the index
  instead of a fixed spaced count. If the index cannot fit one full fold, or
  a candidate fold's test block would run past the index, that fold (and any
  after it) is silently dropped rather than raising.
- `eligible_label_positions(candidate_positions, label_period_starts,
  label_period_ends, known_at, origin, release_cutoff) -> tuple[int, ...]`:
  given explicit candidate label positions, requires every candidate interval
  to be valid (`start <= end`), to start strictly after `origin`, and to not
  overlap or touch any other candidate interval; then returns only those
  whose `known_at` and `period_end` are both `<= release_cutoff`. Never
  derives a purge width from an integer horizon.
- `VALIDATION_LABEL_BOUND`: `"2009-12"`, the last month a validation label may
  be realised in under PR-3.14. The default bound, not a hard-coded one: the
  bound is a keyword argument.
- `class ValidationTrim`: frozen dataclass recording one horizon's scoreable
  validation forecasts. Carries `horizon`, `label_bound`, `fold_ids`,
  `positions`, `origins`, `last_scored_quarter` and `last_label`. Validates in
  `__post_init__` that `positions` and `origins` have equal length, that scored
  folds and scored origins are empty together, and that a nonempty trim names
  both its last scored quarter and its last label.
- `scoreable_validation_origins(folds, horizon, *,
  label_bound=VALIDATION_LABEL_BOUND) -> ValidationTrim`: PR-3.14's
  validation/test boundary trim. A forecast is scored only if its label month
  (origin month plus `horizon`) is at or before `label_bound`, and the trim then
  drops any calendar quarter that is not scoreable in full. Reads folds and
  returns positions; builds no fold and alters none. Selection is the bound's
  work alone, so validation and test folds may be passed together. Raises
  `TimingError` for a fold with origins on both sides of the stop, for folds on
  different `month_ends` grids, for a repeated `fold_id`, for a non-positive or
  non-integral horizon, and for anything that is not a sequence of `FoldWindow`.

### Invariants

- `embargo_months` must be a positive integer for every `TimingPolicy`,
  expanding or rolling.
- Rolling execution is gated on `rolling_status == "verified"`; a `"pending"`
  rolling policy cannot produce folds.
- A `FoldWindow`'s declared purge+embargo positions must exactly equal the
  arithmetic gap between the last train position and the first
  validation/test position; no partial coverage is accepted.
- `build_monthly_folds` can return fewer folds than `n_folds` (or an empty
  tuple) if the month-end index is too short; it never raises for that case.
- `eligible_label_positions` rejects candidate intervals that overlap or
  merely touch at a boundary; adjacency is not allowed.
- `scoreable_validation_origins` never changes a fold. Under Amendment 3's
  quarterly geometry its stop lands on a fold boundary at every horizon, which
  is why a straddling fold is refused rather than partly scored. Measured on
  the registered geometry, 2026-11-04: 117 / 117 / 114 / 108 scoreable origins
  over 39 / 39 / 38 / 36 folds at h = 1 / 3 / 6 / 12, last scored quarter
  Q3 2009 / Q3 2009 / Q2 2009 / Q4 2008. Those figures are asserted, because
  PR-3.14 registers them.

### Tests

`tests/shared/test_timing.py`. `tests/shared/test_experiment_contracts.py`
also imports `abacus_core.timing` to construct real policies and folds.

---

## src/abacus_core/temporal.py

The temporal core of the pipeline: it validates event records (one row per
observed value with an economic period, an availability timestamp, and a
version), reconstructs what was knowable at a given forecast origin, and
builds forecast targets and causal node features from that reconstruction.
Every timestamp is UTC represented without a timezone, and `known_at` is
strictly an availability/release timestamp, never the end of the economic
period it describes. No function in the module fetches data, imputes a
release, interpolates a target, or restores an old cache.

### Public API

- `validate_events(events: pd.DataFrame) -> pd.DataFrame`: normalizes and
  validates a six-column event frame (`series, period_start, period_end,
  known_at, value, version`). Rejects missing/NaN fields, nonfinite values,
  `period_start > period_end`, empty `series`/`version`, conflicting values
  recorded at one identity, and a version that changes its value or
  `known_at`. Deduplicates exact-identical rows and returns a canonically
  sorted frame.
- `validate_tombstone_events(events) -> pd.DataFrame`: additive validator
  for a state-aware view (adds a `state` column of
  `finite|missing|withdrawn`). A masked (non-finite) value is permitted only
  when state is `missing` or `withdrawn`; a `finite` state requires a finite
  value.
- `select_state_asof(prepared, origin, first=False) -> pd.DataFrame`: fast
  per-origin selection over a frame already run through
  `validate_tombstone_events`. It is importable and is used by `derived.py`,
  but is deliberately absent from the module's `__all__`.
- `events_asof(events, origin, first=False, *, sidecar=None,
  include_tombstones=False) -> pd.DataFrame`: selects one available version
  per exact `(series, period_start, period_end)` at `origin`, filtering on
  `known_at <= origin` only; it does not filter on `period_end`, so a
  released row may still describe an in-progress economic interval;
  completed-period consumers must apply their own `period_end <= origin`
  filter. `first=True` keeps the earliest disclosed row per interval within
  the filtered frame; `first=False` (default) keeps the latest. A sidecar's
  `select()` refinement only runs when `first=False`.
- `events_asof_state(events, origin, first=False, *, sidecar=None) ->
  pd.DataFrame`, alias `events_asof_with_state`: state-aware counterpart
  returning one explicit `finite`/`missing`/`withdrawn` row per interval; a
  withdrawn row keeps `state='withdrawn'` with a masked value rather than
  being dropped.
- `events_with_state(events, *, sidecar=None) -> pd.DataFrame`: returns the
  complete explicit state history (every raw missing/withdrawn version), not
  just the as-of snapshot.
- `first_disclosed(events) -> pd.DataFrame`: fixed scoring truth: earliest
  disclosed version per exact interval, independent of any forecast origin.
- `history_asof(events, origins, periods, series, *, sidecar=None) ->
  FloatArray`: builds an `[origin, period]` matrix of values known at each
  origin; raises if a snapshot has duplicate `period_end` values (ambiguous
  intervals); missing cells stay NaN.
- `fiscal_revenue_events(raw, tag_priority) -> pd.DataFrame`: converts raw
  SEC XBRL facts into validated events. Applies an explicit 70–110-day
  duration filter to admit only direct quarterly facts (13/14-week
  quarters), excludes annual/YTD facts, and sets `known_at =
  filed.normalize() + 1 day`.
- `revenue_targets(events, monthly_index, series, lead=3) -> TargetSpec`:
  sparse fiscal-quarter YoY growth target. Matches a year-ago interval only
  within a 350–380-day separation on both endpoints (permits 52/53-week
  calendars) and raises on an ambiguous match; skips a quarter with no
  matching prior or a non-positive prior value.
- `shift_target(spec, horizon) -> TargetSpec`: shifts label arrays `horizon
  - 1` origins earlier for direct multi-horizon forecasting; requires
  `horizon >= 1`.
- `available_labels(spec, indices, cutoff) -> PositionArray`: filters
  candidate label positions to those with a finite label whose `known_at` and
  (if present) `period_end` are both `<= cutoff`.
- `typed_change(values, kind, periods=1) -> pd.Series[float]`:
  percentage/level change transform for `rate|spread|signed_price` (plain
  diff) or `positive_level` (fractional change); never fills missing months;
  raises on infinite input or a non-positive `positive_level` value.
- `validate_temporal_cache(data: TemporalCache) -> None`: validates a full
  cached feature/target bundle: rejects a non-`abacus-events-v1` schema,
  requires `feature_policy == "per_origin_asof"`, requires `time_index ==
  monthly_index`, requires timezone-naive UTC origins, and requires every
  finite label's origin to strictly precede its `period_start`.
- `monthly_targets(events, origins, series, kind="positive_level") ->
  TargetSpec`: first-disclosed YoY change target built via exact
  12-month-prior matching.
- `target_from_history(history, origins, series, lead, frequency,
  units="fraction") -> TargetSpec`: shared target-array assembly from a
  pre-built event history; raises if multiple targets map to one origin.
- `disclosed_history(spec, origin) -> pd.DataFrame`: first-disclosed target
  values usable for conditioning at `origin` (completed periods only).
- `target_aux(spec, origin, anchor_k, n_lags) -> FeatureArray`: builds an
  anchor-mean + lag feature vector from disclosed target history; raises if
  fewer than `n_lags` values exist (no padding).
- `fit_positions`, `forecast_ids`, `fit_mase_history`: fold-position and
  MASE-history helpers used by evaluation code; `fit_positions` applies
  `available_labels` for the train and val splits, and finite-label filtering
  alone for test.
- `causal_node_features(events, origins, names, kinds, frequencies, *,
  sidecar=None) -> FeatureArray`: builds 7 features per node per origin:
  last level, 1-period change, 6-period change, economic age in
  "months" (`days/30.4375`), a missing flag, and 2 calendar (sin/cos)
  features. Daily sources use monthly means of observed daily values within
  completed months, not assumed business-day coverage; fiscal-quarter series
  compute growth only from an exact year-ago interval match. Zero is used as
  a numeric placeholder whenever paired with an explicit missing flag.
- `attach_temporal_sidecar` / `get_temporal_sidecar`: attach/retrieve a
  deep-copied `TemporalSidecar` on a frame's `.attrs`, used to extend
  selection behavior (e.g. ALFRED withdrawal semantics) without changing the
  finite-only default path.

### Invariants

- `known_at` is availability, never period end; date-only provider releases
  become usable "the following day at 00:00 UTC" by declared convention, not
  a claimed release time.
- `events_asof` never filters on `period_end`; a released row may belong to
  an in-progress interval.
- Sidecar refinement in `events_asof` is skipped entirely when `first=True`.
- `validate_events` treats a version that changes its value or `known_at` as
  invalid, not as a new version.
- `history_asof` raises if any as-of snapshot has duplicate `period_end`
  values; ambiguous intervals are never silently resolved.
- `revenue_targets`/`monthly_targets`/`target_from_history` raise
  `ValueError` rather than overwrite when two source rows map to the same
  forecast origin.
- `validate_temporal_cache` requires every finite label's forecast origin to
  strictly precede its own label `period_start`: a cache with look-ahead
  labels fails validation.
- `causal_node_features` computes economic age as `(origin -
  last.period_end).days / 30.4375`: an approximate month length, not
  calendar months.
- `fiscal_revenue_events` and `revenue_targets` both use an explicit
  day-range match (70–110 for quarter duration; 350–380 for year-ago
  pairing) rather than calendar-quarter/year arithmetic, deliberately
  tolerating 52/53-week fiscal calendars.
- No fallback: missing target history raises rather than pads.

### Tests

`tests/shared/test_temporal.py`. `notebook/tests/test_temporal.py` loads
`notebook/abacus_temporal.py` by path via `importlib.util` rather than
importing this module directly, but that file is a pure re-export shim, so
the objects it exercises are this module's own.
`tests/shared/test_alignment.py`, `tests/shared/test_transformations.py`,
`tests/shared/test_csv_snapshots.py`, `tests/shared/test_alfred.py`,
`tests/shared/test_derived.py`, and `notebook/tests/test_alignment.py` also
import `abacus_core.temporal`.

---

## src/abacus_core/alignment.py

Places validated event records onto a fixed monthly origin grid, one row per
`(origin, series)` pair, applying each series' declared native-cadence
aggregation (monthly passthrough, quarterly last-released, or daily/weekly
last/mean/sum). It is explicitly data-only: it selects versions via
`abacus_core.temporal.events_asof` and then aggregates; it never fetches,
fills, imputes, or uses a later release to repair an earlier origin.

### Public API

- `class AlignmentPolicy`: frozen dataclass validated in `__post_init__`.
  Enforces per-cadence allowed aggregation modes (`M`→`passthrough` only,
  `Q`→`last_released` only, `D`/`W`→`last|mean|sum`), requires
  `partial_month_policy == "completed_months_only"`, and requires weekly
  sources to declare an explicit `cross_month_week` policy (never
  `"not_applicable"`) while nonweekly sources must leave it
  `"not_applicable"`.
- `align_monthly(events, origins, policies: Mapping[str, AlignmentPolicy]) ->
  pd.DataFrame`: for each monthly origin, calls `events_asof(frame, origin)`
  (selecting versions known by that origin) and then, per policy, produces
  one row via dispatch on monthly/quarterly/weekly-or-daily. Because version
  selection happens before aggregation, a correction released after an
  origin cannot retroactively change that origin's aggregate. Every
  origin×policy pair always produces a row: a missing observation is an
  explicit `missing=True` row, not an omitted one. Raises `AlignmentError` if
  more than one monthly event matches a single origin (ambiguous monthly
  identity).
- `align_monthly_asof(events, asof, periods, policies: Mapping[str,
  AlignmentPolicy]) -> pd.DataFrame`: decouples "what was known as of a
  cutoff" from "which economic periods to report" — `align_monthly` ties
  both to the same `origin` argument, which is correct when a caller needs
  exactly one period per origin but wrong when one cutoff must answer for
  several periods (Task 5.2.1's lagged feature tables: lag `L` at origin
  `O` is period `O - L` as known **at O**, not as known at `O - L`'s own
  end). Calls `events_asof(frame, asof)` once, shared across every period in
  `periods`, then dispatches each period through the same per-policy
  aggregation `align_monthly` uses. `periods` must be sorted ascending (the
  function raises otherwise, the same requirement `_origins` enforces). A
  value unavailable at its own period's end becomes usable once a later
  `asof` reaches its release date, and a correction released after `asof`
  still cannot appear at any period's row.

### Invariants

- Version selection (`events_asof`) always runs before any high-frequency
  aggregation, so a post-hoc revision cannot change an already-computed
  aggregate at an earlier origin.
- Daily sources are restricted to the same calendar month as the origin; no
  cross-month accumulation for daily data.
- Weekly cross-month inclusion is governed entirely by the declared
  `cross_month_week` policy (`exclude`, `point_date`, or `end_date`); there
  is no implicit default.
- A monthly source with more than one candidate event for one origin is an
  error, not a silent pick of the latest. Contrast with quarterly, which
  sorts and takes the latest, and daily/weekly, which sort and then either
  take the latest (`mode="last"`) or aggregate every matching row
  (`mode="mean"`/`"sum"`).
- The result frame's `coverage` field is always the fixed string
  `"observed_count_and_span_not_assumed_completeness"`: an observed span or
  count is never presented as proof of calendar completeness.

### Tests

`tests/shared/test_alignment.py` and `notebook/tests/test_alignment.py`
(both import `abacus_core.alignment`, the notebook test aliased as
`shared_alignment`). `test_alignment.py`'s `AlignMonthlyAsofTests` class
covers `align_monthly_asof`, including the "released lag stops being
permanently missing" regression Task 5.2.1 found.

---

## src/abacus_core/transformations.py

Derives the CPI monthly level/MoM/YoY output series from validated events,
keeping every operand's economic period and availability clock visible in the
output row rather than collapsing them into a bare number. It selects a
finite snapshot first (either `first_disclosed` fixed scoring truth, or
`latest_asof` at a caller-given origin), then joins exact calendar-month
operands; no operation fills, interpolates, prorates, or substitutes a
missing or non-positive denominator. Note that the active source-preview
policy (`config/feature_policy.json`) sets `include_mom`/`include_yoy` to
`false` for every channel, so this module's MoM/YoY paths are implemented and
tested but not currently exercised by the published CSV.

### Public API

- `class TransformationPolicy`: frozen dataclass declaring the CPI identity
  and fixed lags: `mom_lag` is pinned to `1` and `yoy_lag` to `12` in
  `__post_init__`; the three output identifiers (`monthly_level`,
  `mom_fraction`, `yoy_fraction`) must be distinct.
- `transform_monthly(events, policy=DEFAULT_TRANSFORMATION_POLICY, *,
  output="monthly_level", selection="first_disclosed", origin=None) ->
  pd.DataFrame`: returns one selected monthly output (level, MoM, or YoY)
  with full operand metadata per row. `selection="latest_asof"` requires an
  explicit `origin` and delegates version selection to `events_asof`.
- `cpi_outputs(events, policy=..., *, selection="first_disclosed",
  origin=None) -> CPIOutputs`, alias `transform_cpi`: returns all three
  monthly frames (`monthly_level`, `mom_fraction`, `yoy_fraction`) built from
  one shared selected snapshot.
- `class CPIOutputs`: frozen dataclass holding the three result frames;
  `__getitem__` supports dict-style access by `OutputKind`; `.level` aliases
  `.monthly_level`.

### Invariants

- A monthly event's `period_start`/`period_end` must exactly match the
  calendar-month bounds implied by `period_start`; otherwise the internal
  monthly-events builder raises: a mis-declared interval is rejected rather
  than coerced.
- Two events cannot claim the same calendar month; that check raises first,
  which also makes a duplicate `(period_start, period_end)` identity
  impossible. A second duplicate-identity guard exists in the source but is
  unreachable behind the month check.
- Lagged output is marked `missing_reason="missing_denominator"` if no exact
  `lag`-months-prior event exists, `"nonpositive_denominator"` if it exists
  but is `<= 0`, and `"nonpositive_numerator"` if the numerator itself is
  `<= 0`: the row is still emitted, with `value=NaN`, rather than silently
  dropped.
- For lagged outputs, the emitted `known_at` is `max(numerator.known_at,
  denominator.known_at)`: the row cannot be marked available before both
  operands were.
- `TransformationPolicy` enforces MoM lag = 1 and YoY lag = 12
  unconditionally; no other lag values are constructible through this
  policy.

### Tests

`tests/shared/test_transformations.py`.

---

## src/abacus_core/scaling.py

Pure, deterministic channel-wise standardization scaler for feature tensors
(`(time, node, channel)` or `(time, channel)`). Fit membership must always be
supplied explicitly as a list/tuple of row positions (there is no "first N
rows" or `train_end` convention), and a fitted scaler's parameters are then
immutable and reusable to transform arbitrary requested rows. The module
contains no notion of labels, folds, models, rolling windows, or data
acquisition; it is a standalone numeric contract. It is implemented and
tested ahead of use: nothing in `src/abacus_core/` imports it, its only
non-test consumer is the notebook shim `notebook/abacus_scaling.py`, and the
CSV publication path does not scale any feature.

### Public API

- `class ChannelPolicy`: frozen dataclass declaring one channel's `name,
  index, kind` (`numeric|flag|age|coverage`), and `treatment`
  (`standardize|passthrough`). `flag` channels default to, and are restricted
  to, `passthrough`: declaring `standardize` for a `flag` channel raises.
  Accepts `identity`/`policy_id` as aliases for `policy_identity`; if none
  supplied, derives a SHA-256 identity from the declaration.
- `fit_scaler(features, fit_positions, channel_policies) -> FittedScaler`,
  alias `fit_channel_scaler`: fits per-channel `(mean, scale)` using only
  the rows named in `fit_positions` (mandatory, nonempty, unique, in-range).
  For a 3D `(time, node, channel)` tensor, each selected time row contributes
  every node's value to that channel's statistics. A channel with zero
  standard deviation (`scale == 0.0`) is treated as constant: `scale` is
  forced to `1.0` and `constant_channels[i] = True` rather than dividing by
  zero.
- `class FittedScaler`: immutable; `.transform(features, positions=None)`
  and `.inverse_transform(features, positions=None)` apply the frozen
  per-channel affine map. `positions=None` transforms every row; supplied
  `positions` are relative to `features` and may include rows outside the
  original fit positions, intentionally, so validation/test/future rows can
  be transformed without refitting. Raises `ScalingError` if the input's
  channel count doesn't match the fitted scaler, or if a standardized
  channel's values (or its transformed output) are non-finite.
- `class ScalerFitRecord`: immutable audit record: `fit_positions`,
  inclusive `fit_start`/`fit_end` bounds, per-channel policies/means/scales/
  constant-flags, and two separate SHA-256 identities: `fit_policy_identity`
  (the fit request: positions, shape, channel declarations) and
  `parameter_identity` (the fitted means/scales/constant flags): kept
  distinct so a request and its numeric result can be verified independently.
- `transform_features(features, fitted_scaler, positions=None) ->
  ScaledArray` / `inverse_transform_features(...)`: free-function wrappers
  around `FittedScaler.transform`/`.inverse_transform` requiring an
  already-`FittedScaler` instance.

### Invariants

- `fit_positions` must be an explicit, nonempty, unique, in-range
  list/tuple; there is no implicit prefix-based fit membership.
- `flag`-kind channels can never be standardized; only `passthrough` is
  legal for them.
- A channel whose fit-window standard deviation is exactly `0.0` gets
  `scale=1.0` and is flagged `constant_channels[i]=True`, avoiding a division
  by zero while making the degeneracy explicit and inspectable.
- `transform`/`inverse_transform` positions are independent of fit positions
  and may reference any valid row in the array passed at call time, not just
  training rows.
- Every fitted mean/scale must be finite; fit raises `ScalingError`
  immediately if raw channel values are non-finite or if the computed
  mean/scale come out non-finite.
- A transform or inverse-transform that produces non-finite output raises
  `ScalingError` rather than propagating NaN/inf silently.

### Tests

`tests/shared/test_scaling.py`.

---

## src/abacus_core/provenance.py

Two independent groups of pure, side-effect-free hashing/projection functions
live here. The first is a legacy fingerprinting toolkit (`canonical_hash`,
`capture_panel`, `capture_edges`) that tolerates numpy/tensor-like inputs and
was built for pre-CSV-era model panels and relation graphs. The second is the
frozen V1 dataclass model plus the projection/hash functions
(`economic_content_sha256_v1`, `acquisition_artifact_sha256_v1`,
`derivation_identity_sha256_v1`, `declaration_sha256_v1`, `identity_bytes_v1`)
that define the three canonical identities
[docs/data-pipeline.md](data-pipeline.md) describes ("economic content,"
"acquisition artifact," "run identity"); these are consumed by `cache.py` to
verify a replayed snapshot and by `cache_writer.py` to compute one at publish
time. Neither group performs storage I/O, network access, or model fitting.
The legacy group's docstring states it neither validates finite events nor
certifies a provenance policy; the V1 group's states that its carrier scalar
checks do not by themselves establish normalized raw/event linkage, page
completeness, payload-to-row equality, qualification, or a fit.

### Public API

- `canonical_hash(value: object) -> str`: SHA-256 over a legacy-normalized
  (numpy/tensor-tolerant, non-finite-float-tagging) JSON encoding of `value`,
  sorted keys, no NaN/Inf.
- `capture_panel(data: PanelData) -> PanelCapture`: captures a model-input
  identity (`input_hash`, over panel metadata + `X`) separately from a
  "world" identity (`world_hash`, over the sorted rows of
  `world_events`/`source_events`); raises `ValueError` if neither is
  supplied.
- `capture_edges(edges, fold, graph_mode, node_names) -> EdgeCapture`:
  captures a supplied relation graph as sorted integer `(source, target,
  relation)` triples plus per-relation counts and a `topology_hash`; records a
  `topology_scope` sentence chosen by `graph_mode`: `"supplied relation
  graph; learned adjacency varies by forward pass"` when `graph_mode ==
  "learned"`, otherwise `"graph supplied to training; layer self-loops are
  implicit"`.
- Frozen V1 dataclasses: `SourceObservationV1`, `SourceMetadataV1` (with a
  `from_declaration` classmethod), `SourceIdentityV1` (the fixed ALFRED
  provider/endpoint/units/archive-mode tuple), `ReceiptReferenceV1`,
  `EconomicObservationV1`, `EconomicContentV1`, `AcquisitionArtifactV1`,
  `DerivationIdentityV1`. `ReceiptReferenceV1.__init__` runs a credential
  rejection pass over both `request` and `payload` (see Invariants).
- `identity_bytes_v1(projection) -> bytes`: the shared canonical
  serialization (sorted keys, ASCII escapes, compact separators, no NaN/Inf)
  that every `*_sha256_v1` function hashes.
- `declaration_sha256_v1(declaration) -> str`.
- `economic_content_projection_v1(content) -> dict[str, JSONValue]` /
  `economic_content_sha256_v1(content) -> str`: the "economic content"
  identity: validates per-series cadence/availability convention and id
  uniqueness, per-observation raw/native-value missingness consistency, and
  sorts observation rows by their own canonical JSON bytes (order-independent).
- `acquisition_artifact_projection_v1(artifact) -> dict[str, JSONValue]` /
  `acquisition_artifact_sha256_v1(artifact) -> str`: the "acquisition
  artifact" identity: validates `receipt_id == f"{series}:{role}:{page}"`,
  receipt-id uniqueness, and that any `metadata`-role receipt is page 0, at
  *most* one per series; requiring one to be present is `cache.py`'s
  `_validate_receipts`, not this projection. Orders receipts by
  `(request series order, role, page_index)`.
- `derivation_identity_projection_v1(identity) -> dict[str, JSONValue]` /
  `derivation_identity_sha256_v1(identity) -> str`: the "run identity":
  binds `economic_content_sha256` together with transform/target/timing/
  source-policy hashes, the ordered panel, origins, and
  config/resource/code/environment hashes.

### Invariants

- `economic_content_projection_v1` accepts only `native_cadence in
  ("M","D","W","Q")` and exactly `availability_convention ==
  "alfred_realtime_start_next_day_utc"`; anything else raises
  `IdentityValidationError`.
- The economic-content row sort key is each row's own canonical JSON bytes,
  so the identity is independent of input/page order, not of an externally
  chosen sort field.
- `acquisition_artifact_projection_v1` requires `artifact.source ==
  SourceIdentityV1()` exactly (the fixed ALFRED provider/endpoint/
  output-type/units/archive-mode/value-semantics tuple); any other source
  identity is rejected. Receipt `status_code`, if present, must be in
  `[200, 300)`.
- A recursive scan over both `request` and `payload` runs at
  `ReceiptReferenceV1` construction time. Strings are matched against a regex
  for `api_key`/`token`/`access_token`/`authorization`/`password`/`secret`
  *followed by* `:` or `=`, or an embedded basic-auth `user:pass@` URL. Dict
  keys are normalized to letters only and rejected on exact match against
  `{apikey, authorization, proxyauthorization, token, accesstoken, password,
  secret, cookie, setcookie, headers, requestheaders}`. The module states
  this is a shape check on already-sanitized evidence, not a guarantee; its
  own docstring notes it cannot detect an unknown secret embedded in prose.
- All V1 dataclasses are `frozen, slots=True`. `DerivationIdentityV1` records
  five upstream content digests (`economic_content`, `transform`, `target`,
  `timing`, `source_policy`), the ordered panel and UTC origins, and four
  environment digests (`config`, `resource`, `code`, `environment`): it
  computes nothing and never references a fit.

### Tests

`tests/shared/test_provenance.py` covers only the legacy group (its imports
are `PanelData, canonical_hash, capture_edges, capture_panel`; none of its
tests reference the V1 dataclasses or any `*_sha256_v1`/`*_projection_v1`
function by name). The V1 identity functions are unit-tested in
`tests/shared/test_csv_contracts.py`, which imports the V1 dataclasses and
every projection/hash function directly and is the only file in the suite
that calls them by name. `tests/shared/test_csv_snapshots.py` (which imports
`EconomicContentV1` and `ReceiptReferenceV1`) and
`tests/shared/test_csv_writes.py` additionally drive them transitively, via
`SnapshotStore.read` and `serialize_acquisition` round trips.

---

## src/abacus_core/cache.py

Bounded, read-only replay of a published CSV source snapshot from an explicit
absolute data root. It has no acquisition client, no key, no clock, no
transport, and no writer of its own; its only job is to walk the on-disk
`alfred/<purpose>/...` layout with descriptor-relative, symlink-refusing I/O,
verify that the bytes on disk match the manifest's own commitments and the
three canonical identities described in
[docs/data-pipeline.md](data-pipeline.md), and hand back a detached,
immutable `Snapshot`. An absent, or literally empty, purpose directory is
the only case that returns `SnapshotAbsent`; every other invalid state raises
`SnapshotError`.

### Public API

- `class ReadLimits`: frozen dataclass of per-call ceilings:
  `file_bytes=128*1024*1024`, `total_bytes=256*1024*1024`, `rows=1_000_000`,
  `directory_entries=4096`. `__post_init__` enforces each is a positive int
  under a hard ceiling (1 GiB / 4 GiB / 5,000,000 / 100,000 respectively).
- `class SnapshotExpectations`: `__init__(*, request, registry, contract,
  evidence_documents, resource_sha256)`. Deep-copies `registry`/`contract`,
  re-runs `validate_series_config` and `selected_series` to independently
  recompute the expected declarations, requires the request's `series_ids`
  match that recomputed selection and that `(realtime_start, realtime_end)
  == ("1776-07-04", "9999-12-31")`. Stores `config_sha256` via
  `canonical_config_digest` and a validated 64-hex `resource_sha256`.
- `class SnapshotAbsent`: frozen dataclass, `purpose: SelectionPurpose,
  state: Literal["absent"]`. The only positive signal that nothing has been
  published yet.
- `class Snapshot`: immutable replayed snapshot.
  - `manifest -> CsvSnapshotManifestV1`, `snapshot_id -> str` (=
    `acquisition_artifact_sha256`), `economic_content_sha256 -> str`.
  - `events -> pd.DataFrame`: returns a deep copy every access.
  - `events_asof(origin) -> pd.DataFrame` / `events_asof_state(origin,
    first=False) -> pd.DataFrame`: reconstruct what was knowable at a given
    forecast origin.
  - `events_with_state() -> pd.DataFrame`: builds the full finite/missing/
    withdrawn state history once and caches it on the frozen instance,
    returning a detached copy thereafter.
  - `economic_content -> EconomicContentV1`: returned by reference, not
    deep-copied (see Invariants).
  - `raw_observations`, `raw_missing_observations`, `receipts`, `provenance`
    (the committed manifest as a dict).
- `class SnapshotStore`: `__init__(root, *, limits=ReadLimits())` requires
  `root` be an absolute, `..`-free, NUL-free path; ancestor symlinks are
  rejected at read time, not construction.
  - `inspect_manifest(purpose, *, snapshot_id=None) ->
    CsvSnapshotManifestV1 | SnapshotAbsent`: reads the envelope only;
    explicitly not a compatibility check or full integrity validation.
  - `verify_bytes(purpose, *, snapshot_id=None) -> CsvSnapshotManifestV1 |
    SnapshotAbsent`: confirms the manifest is bound to `selection.csv` (or
    the pinned id) and that `observations.csv`/`receipts.csv` match the
    manifest's file commitments, without parsing rows, validating receipts,
    or touching raw bodies.
  - `read(purpose, *, expectations, snapshot_id=None) -> Snapshot |
    SnapshotAbsent`: the full verification path: matches manifest
    request/config/resource/declaration hashes against `expectations`,
    verifies observation/receipt file commitments, validates every receipt
    against the request/declaration, re-normalizes raw rows into events,
    validates them, and finally recomputes `economic_content_sha256_v1` and
    `acquisition_artifact_sha256_v1` from the replayed data and requires
    they equal the manifest's stored digests: this is the "verify content
    hashes on load" step [docs/data-pipeline.md](data-pipeline.md)
    describes.

### Invariants

- `V1_PURPOSES = ("model_v1", "cadence_probes")`; a `read`/`inspect_manifest`
  for any other purpose is `INCOMPATIBLE_SCOPE`.
- All directory/file access uses `O_NOFOLLOW` descriptor-relative opens
  walked one path component at a time; a symlink anywhere in the root or
  below it fails the read rather than being followed.
- A file read re-`fstat`s before and after reading and requires `(size,
  mtime_ns, ctime_ns)` to be unchanged and the bytes read to equal the
  recorded size, else `FILE_COMMITMENT_MISMATCH`: guards against concurrent
  mutation mid-read.
- The CSV decoder is a hand-written strict `QUOTE_ALL` linear parser because
  `csv.reader`'s field-size ceiling is process-global and too small for
  archive pages.
- Decoded JSON is required to re-serialize byte-identically to the original
  text: enforces a single canonical JSON form.
- `Snapshot.economic_content` is handed out by reference, not deep-copied,
  because deep-copying ~689k observations costs tens of seconds on
  construction and again on every access; `events`, `receipts`, and
  `manifest` are still deep-copied per access.
- A `.pending` marker for the purpose being read is not treated as absence:
  if the marker file is present in `alfred/.writer/`, `read` raises
  `ORPHANED_STORE` instead of `SnapshotAbsent`, matching the writer's
  guarantee that a crashed/interrupted acquisition blocks further unpinned
  reads.
- A pinned `snapshot_id` read skips `selection.csv` entirely and, if the
  addressed snapshot directory is missing, raises `PINNED_SNAPSHOT_MISSING`
  rather than `SnapshotAbsent`: pinned reads are never "absent."
- Missing resources on a pinned historical read raise
  `UNSUPPORTED_HISTORICAL_RESOURCES`, while the same condition on a current
  (unpinned) read raises `INCOMPATIBLE_RESOURCES`: the error code itself
  records which kind of read failed.

### Tests

`tests/shared/test_csv_snapshots.py` (44 test functions) is the module that
actually exercises `cache.py`: it imports `ReadLimits, Snapshot,
SnapshotAbsent, SnapshotError, SnapshotExpectations, SnapshotStore` directly.
There is no standalone `test_cache.py`. `tests/shared/test_csv_writes.py`
also imports `ReadLimits, Snapshot, SnapshotAbsent, SnapshotError,
SnapshotStore` (all but `SnapshotExpectations`, which it uses only inside an
embedded subprocess script), but only to read back snapshots it has just
written via `cache_writer.py`, borrowing its fixtures from
`test_csv_snapshots.py`.

---

## src/abacus_core/cache_writer.py

Offline, cooperative, immutable publication of a CSV snapshot on macOS/Linux.
It never receives an acquisition/key callback; the caller acquires data
itself and hands the result to `WriterLease.publish`. The module guarantees
that a `prepare()` which finds a snapshot absent durably records a
pending-attempt marker before returning that absence to the caller, so a
crash between "found absent" and "acquired" cannot silently retry as if
nothing happened; publication is atomic (directory rename), and a failed
publish leaves its marker for inspection rather than attempting automatic
cleanup or retry.

### Public API

- `serialize_acquisition(acquisition, *, expectations, source_code_sha256,
  limits=ReadLimits()) -> SerializedSnapshot`: pure, no storage I/O.
  Recomputes economic identity from the central raw-source normalizer rather
  than trusting any caller-supplied identity; rejects unsupported legacy
  scalar/request/datetime shapes.
- `class SerializedSnapshot`: frozen dataclass of detached, deterministic
  bytes: `manifest`, `files` (name/bytes pairs), `selection` (bytes),
  `bodies` (digest/bytes pairs); `snapshot_id` property reads the manifest's
  `acquisition_artifact_sha256`.
- `class SnapshotWriter`: `__init__(root, *, limits=ReadLimits())` wraps a
  `SnapshotStore(root, limits=limits)` and additionally requires
  `len(root.parts) <= 64` and `len(str(root)) <= 4096`.
  - `lease(purpose, *, wait_seconds=10.0) -> ContextManager[WriterLease]`:
    `purpose` must be in `V1_PURPOSES`; `wait_seconds` must be finite and in
    `[0, 60]`; raises `UNSUPPORTED_PLATFORM` off macOS/Linux. Opens/creates
    `alfred/.writer/{purpose}.lock` and polls a non-blocking
    `fcntl.flock(LOCK_EX | LOCK_NB)` until acquired or `wait_seconds`
    elapses, else `LEASE_BUSY`. The lease is held through `prepare`, the
    caller's own acquisition code, and `publish`.
- `class WriterLease`: obtainable only from `SnapshotWriter.lease`.
  - `read(*, expectations, snapshot_id=None) -> Snapshot | SnapshotAbsent`:
    rechecks the source under the held lease; by itself never starts an
    acquisition.
  - `prepare(*, expectations, snapshot_id=None) -> Snapshot |
    SnapshotAbsent`: calls `read()`; if the result is `SnapshotAbsent`,
    durably creates the pending marker before returning that absence.
  - `publish(acquisition, *, expectations, source_code_sha256,
    preserve_bodies=True) -> Snapshot`: publishes new data, or verifies
    byte-for-byte equal reuse if the same snapshot is already published; a
    different hit under the same expectations raises `IMMUTABLE_CONFLICT`.
  - `publish_new_selection(acquisition, *, expectations, source_code_sha256,
    previous_expectations, expected_snapshot_id, preserve_bodies=True) ->
    Snapshot`: deliberate new-selection publish: verifies the prior
    selection under `previous_expectations` still has `snapshot_id ==
    expected_snapshot_id` (else `SELECTION_CONFLICT`), retains every old
    snapshot, and never fetches on its own.

### Invariants

- Only `V1_PURPOSES` are lease-able; `wait_seconds` is clamped to `[0, 60]`;
  only `darwin`/`linux` are supported.
- Directory publication uses the platform's atomic no-replace rename
  (`renameatx_np` on macOS, `renameat2` on Linux) specifically because plain
  POSIX `rename` can silently overwrite an existing empty directory. The
  installing helper's own comment states there is "no safe fallback"; the
  module docstring adds that unsupported systems fail explicitly.
- The lock file itself must be a regular file with `st_nlink == 1` and zero
  size at open time; every lease operation re-verifies that the currently
  held file descriptor still points at the same `(dev, ino, nlink)` as the
  on-disk lock name. This detects the lock inode being replaced out from under
  the lease.
- Cleanup deletes only the exact entries this attempt recorded as owned
  after a successful `O_EXCL` create, never a recursive directory delete.
- Bodies (raw HTTP payloads) are hard-linked from the pending stage into the
  shared `_raw/alfred/` store rather than copied; if a digest path already
  exists, its bytes must match exactly or `IMMUTABLE_CONFLICT` is raised.
- A rejection pass (explicitly not a redaction; original bytes are never
  rewritten) refuses any string in receipt request/payload metadata that
  looks like a local filesystem path (`^/`, `file://`, a Windows drive
  letter, or `/Users/`, `/home/`, `/private/`, `/tmp/` with the trailing
  slash), layered on top of `provenance.py`'s credential-shape checks.
- Publication re-verifies its own staged output before installing it: it
  constructs a fresh `SnapshotStore` over the staged path and calls `.read()`
  on it before the atomic rename.
- After the atomic snapshot-directory install, `selection.csv` is written
  and then the live file is re-read and compared to the value the writer
  captured before starting; a mismatch (a concurrent writer) raises
  `SELECTION_CONFLICT` rather than silently overwriting.
- A failure after the snapshot/selection swap triggers a rollback that
  restores the prior `selection.csv` bytes exactly, or raises
  `SELECTION_CONFLICT` if the live file is neither the old nor the
  just-written value. Rollback is attempted once; a second I/O failure
  leaves the marker for inspection rather than asserting success.

### Tests

`tests/shared/test_csv_writes.py` (42 test functions) is the file that
actually exercises `cache_writer.py`: it imports `SnapshotWriter,
SnapshotWriteError, serialize_acquisition` directly, plus the module itself.
There is no standalone `test_cache_writer.py`.

---

## src/abacus_core/materialize.py

The offline materializer CLI/library that builds and publishes two versioned
"master" CSV artifacts: `master_events.csv` (validated long event history)
and `master_features_*.csv` (the wide, origin-keyed feature panel), from an
already-published `SnapshotStore` source, and separately re-verifies a
previously published pair. It performs no network acquisition and no model
fitting; every step either derives from `derived.py` primitives against a
replayed `Snapshot`, or re-checks that nothing it depends on (code, config,
policy, environment, snapshot bytes) has changed since the last check.

### Public API

- `class MaterializationError(ValueError)`: the error type for this module's
  own contract failures. Note that `derived.PipelineEqualityError` and other
  `derived.DerivedError` subclasses raised during pipeline-equality
  verification are deliberately not wrapped and propagate to the caller as
  `derived.*` errors.
- `class MaterializationResult`: frozen dataclass: `output_root: Path,
  events: derived.MasterArtifact, features: derived.MasterArtifact,
  reused: bool = False`; `event_paths`/`feature_paths` properties join the
  artifact names onto `output_root`.
- `materialize(project_root, data_root=None, output_root=None,
  generated_at_utc=None) -> MaterializationResult`: the top-level
  publish-or-reuse entry point. If the output is already "complete", it
  loads and verifies the existing pair with full re-derivation equality
  (`assert_features_pipeline_equal`), re-checks its dependencies, and
  returns `reused=True`: reuse never skips pipeline verification. Otherwise
  it builds both masters via `derived.build_master_events`/
  `derived.build_master_features`, re-checks, stages the two CSV/manifest
  pairs into a sibling temp directory, reloads and re-verifies the staged
  copy against the in-memory one, re-checks again, confirms `output_root`
  still doesn't exist, and only then atomically `os.replace()`s the staged
  directory into place.
- `load_published_features(project_root, data_root=None, output_root=None,
  *, snapshot=None) -> derived.VerifiedMasterFeatures`: read-only
  verification path: requires the output already be complete, loads both
  masters, requires them be nonfixture/provisional/training-not-approved,
  asserts full pipeline equality, re-checks, and returns the loaded
  features. The `snapshot` keyword lets a caller (e.g. the CSV quality gate)
  that already replayed and verified the source snapshot skip a second
  `SnapshotStore` replay.
- `materialization_report(result) -> dict[str, JSONValue]`: stable,
  JSON-serializable summary: `output_root`, `reused`, and per-artifact
  `csv`/`manifest` filenames, the manifest's `file_sha256`, `row_count`, and
  a `manifest_sha256` computed over the manifest's own bytes.

### Invariants

- The loaded `abacus_core` package must physically be
  `project_root/src/abacus_core`, non-symlinked, or materialization
  refuses, preventing materializing against code that doesn't match the
  declared `project_root`.
- A module-level digest of the imported source is computed once at import
  time; every internal `_inputs()` call recomputes it and requires it be
  unchanged, else "Loaded Abacus source changed; restart before
  materializing," catching code edited mid-process.
- `output_root` may not overlap `src/config/resources/research/notebook/tests`,
  may not equal `data_root`, may not sit inside `data/alfred` or
  `data/_raw`, and may not equal or contain `project_root`.
- A source-preview publication (`feature_policy.schema_id ==
  "abacus-source-preview-policy-v1"`) is explicitly forbidden from writing
  to the legacy `data/derived` output root: the two policy generations can
  never collide on disk.
- The source-preview origin grid is pinned to exactly the 432 monthly ends
  `1990-01-31`…`2025-12-31`; the legacy grid is pinned to exactly 420 months
  `1990-01-31`…`2024-12-31`: hardcoded counts guard silently-drifted policy
  configuration.
- The existence check refuses a partially-written output directory
  outright: if only some of the four expected files exist, or unexpected
  entries are present, it raises rather than treating the state as absent
  or complete. There is no partial-state auto-repair.
- Immediately before the atomic `os.replace`, `materialize()` re-checks that
  `output_root` still doesn't exist and fails with "retry" if it appeared
  mid-run.
- The internal recheck routine re-verifies code/config/policy/environment
  digests and the snapshot's on-disk byte commitments via
  `SnapshotStore.verify_bytes`: without a second full `Snapshot` replay,
  and runs three times inside `materialize()`: after loading and
  pipeline-verifying a "complete" reuse and immediately before returning
  `reused=True`; after building both masters and before staging; and after
  re-verifying the staged copy, immediately before the atomic swap.
  `load_published_features()` runs it once more as its own final step.
- Published artifacts must be nonfixture, `development_status ==
  "provisional_development"`, and `training_approved is False`, or the
  publication guard raises. This blocks accidentally publishing a fixture or an
  already-training-approved artifact through this path.

### CLI

Invocation: `python -m abacus_core.materialize --project-root PATH
[--data-root PATH] [--output-root PATH] [--check]`.

- `--project-root` (required, `Path`): the project tree containing `src/`,
  `config/`, `resources/`, and `data/`.
- `--data-root` (optional, `Path`): defaults to `<project_root>/data`.
- `--output-root` (optional, `Path`): defaults to `<data_root>/derived`,
  except when the active `config/feature_policy.json` carries the
  source-preview schema id and no explicit `--output-root` was given, in
  which case it defaults to `<data_root>/derived-v5` instead.
- `--check` (flag, default `False`): when set, calls
  `load_published_features(...)` instead of `materialize(...)`: this is
  purely a verification run over an already-published pair (load, re-derive,
  diff-check against direct pipeline derivation, re-check every input
  digest) that writes nothing, printing `{"csv", "sha256", "rows",
  "pipeline_equal"}` as JSON. Without `--check`, the CLI calls
  `materialize(...)`, which will write new artifacts if `output_root` is
  absent, or verify-and-reuse an existing complete pair, and prints the
  richer `materialization_report(...)` dict instead.

### Tests

`tests/shared/test_materialize.py` (15 test functions) is the only file under
`tests/shared/` that imports `abacus_core.materialize`. One other test file
reaches the module: `ci/test_csv_quality.py`'s
`SelectedSnapshotPassThroughTests` patches
`abacus_core.materialize.load_published_features` to check that the active-pair
check receives the catalog's already-verified selection instead of replaying
it.

---

## src/abacus_core/derived.py

An offline, origin-safe materialization module: given already-validated
source event snapshots, it deterministically derives two independent output
shapes (the long-format `master_events` union and the wide-format
`master_features_{policy}` per-origin matrix) and serializes/parses/verifies
them as strict typed CSV+JSON-sidecar pairs. The module docstring is explicit
about scope: it does not acquire data, does not write a cache, does not fit a
model, does not decide fold scaling or label eligibility, and does not join
`master_events` to `master_features`.

Policy and identity modeling is built on Pydantic strict models:
`FeatureSeriesPolicyV1`/`FeaturePolicyV1` represent one source-preview series
channel and the whole ordered policy (series order is explicitly part of the
identity); the compatibility check enforces that `latest_available` period
selection requires a monthly source (`native_cadence == "M"` under either a
`calendar_month` or a `month_end_sample` period policy), and that MoM/YoY
changes require the stricter `calendar_month` policy specifically.
`MasterDerivationIdentityV1` and `make_derivation_identity` build the
versioned identity (source snapshot refs, policy id/hash,
config/code/environment hashes) that every derived artifact is checked
against; feature identities include only the source snapshots that actually
supply policy channels, while event identities include every supplied source
snapshot.

Per-origin reconstruction of feature rows works through `derive_master_features`,
which validates the policy, selects one unique source snapshot per policy
series (raising if a series has zero or more than one candidate source),
validates the requested origins are unique, increasing, midnight month-ends,
and builds one row per origin. For each policy series, the row builder
resolves an as-of state snapshot via `events_asof_state`/`select_state_asof`
from `temporal.py` and constructs level and, if configured,
month-over-month/year-over-year change records using the shared
`align_monthly`/`transform_monthly` functions from `alignment.py`/
`transformations.py`. `derive_master_events` instead builds the long union of
validated event rows across all supplied sources, deduplicating
identical-identity rows and rejecting genuine conflicts, and switches between
the finite-only V1 schema and the explicit-state V2 schema depending on
whether any source carries a `state` column or tombstone sidecar.

Column naming and wide-table assembly follow a fixed grammar: internal
helpers generate the per-series `{series}__level__{field}` /
`{series}__{kind}__{field}` column names and turn a `FeaturePolicyV1` into
the ordered, typed `ColumnSpecV1` list that governs both CSV writing and
reading. CSV serialization/deserialization is fully round-trip-checked: the
writer produces canonical, type-checked cell text (floats must
`repr()`-round-trip exactly), and the reader rejects any CSV that is not
byte-identical to what the same writer would produce.

Manifest generation, identity verification, and safe loading close the loop:
the artifact builders assemble a `MasterArtifact`: CSV bytes, canonical
manifest JSON bytes, and a strict `MasterManifestV1`/`MasterManifestV2`
object, whose `__post_init__` independently recomputes the CSV's SHA-256 and
the manifest's canonical bytes and raises `DerivedIntegrityError` on any
mismatch. `load_master_features`/`load_master_events` read a CSV+manifest
pair from disk, compare the manifest's `derivation_identity` against a
caller-supplied `expected_identity`, and raise `DerivedRecomputeRequired`
unless the caller passes an explicit `recompute` callback, whose result is
itself re-verified against the same identity and re-parsed before being
trusted. `assert_features_pipeline_equal` is a separate, stronger check: it
re-derives the whole feature frame directly from source snapshots and
asserts exact frame equality (`check_exact=True, check_dtype=True`) against
what was loaded, and only a features object that has passed this check may
be used to build a `RunRecordV1` via `record_feature_consumption`.

### Public API

- `MASTER_EVENT_COLUMNS_V1` / `MASTER_EVENT_COLUMNS_V2`: fixed column
  tuples for the finite-only and stateful master-events CSV schemas (`V2`
  adds `"state"`).
- `MASTER_EVENTS_POLICY_ID` / `MASTER_EVENTS_POLICY_ID_V2`:
  `"master-events-v1"` / `"master-events-v2"`, the fixed policy identifiers
  for the two event schemas.
- `class DerivedError(ValueError)` and subclasses `DerivedContractError`
  (invalid input contract), `DerivedIntegrityError` (bytes/structure
  inconsistent with their own commitments), `DerivedIdentityMismatch`
  (materialized artifact doesn't match a requested identity),
  `DerivedRecomputeRequired(DerivedIdentityMismatch)` (stale artifact with no
  supplied recompute callback), `PipelineEqualityError` (verified
  materialization differs from direct reconstruction).
- `class SourceSnapshotV1`: `source, snapshot_id, series:
  tuple[SourceSeriesV1,...]`; constructor validates events via
  `validate_events`/`validate_tombstone_events` and stores a defensive deep
  copy; `.events` property returns a fresh `deepcopy` each access.
- `class FeatureSeriesPolicyV1` / `FeaturePolicyV1`: typed per-series and
  whole-policy source-preview configuration, as consumed from
  `config/feature_policy.json`'s `feature_policy` block.
- `class MasterDerivationIdentityV1`: `schema_id` (pinned to
  `"abacus-master-derivation-identity-v1"`), `dataset, source_snapshots,
  policy_id, policy_sha256, config_sha256, code_sha256,
  environment_sha256`; a validator rejects duplicate `(source, snapshot_id)`
  pairs.
- `class ColumnSpecV1`: `name, kind: ColumnKind`.
- `class CoverageRecordV1`: `series, metric, total_rows, available_rows,
  missing_rows`, with `available_rows + missing_rows == total_rows` enforced.
- `class MasterEventV1` / `MasterEventV2`: one finite-only or one
  explicit-state (`finite`/`missing`/`withdrawn`) master event row; V2
  enforces `state == "finite"` iff `value is not None`.
- `class MasterManifestV1` / `MasterManifestV2`: full sidecar contract
  (schema id, dataset, policy id, derivation identity, row/column counts,
  column specs, file hash, coverage); `training_approved` must be `False`
  for this manifest generation ("DM1 artifacts cannot authorize model
  training").
- `class MasterArtifact`: detached CSV+manifest bytes plus parsed frame;
  self-verifies its own hash/canonical-bytes commitments in `__post_init__`.
- `class VerifiedMasterFeatures`: can only be constructed via an internal
  sentinel token, i.e. only by this module's own loader functions.
- `class RunRecordV1`: `run_id, feature_file, feature_file_sha256,
  derivation_identity, materialization: Literal["verified_file",
  "recomputed"]`; explicitly carries no fold-scaling or label-eligibility
  fields.
- `feature_csv_name(policy) -> str` / `feature_manifest_name(policy) -> str`:
  `f"master_features_{policy.policy_id}.csv"` and its `.manifest.json`
  sibling.
- `make_derivation_identity(sources, policy=None, *, config_sha256,
  code_sha256, environment_sha256, dataset=None) ->
  MasterDerivationIdentityV1`: builds the identity used for sidecar
  verification.
- `derive_master_events(sources) -> pd.DataFrame`: pure long-union event
  derivation.
- `derive_master_features(sources, origins, policy) -> pd.DataFrame`: pure
  per-origin wide feature derivation.
- `build_master_events(sources, *, config_sha256, code_sha256,
  environment_sha256, generated_at_utc, fixture=True) -> MasterArtifact`:
  wraps `derive_master_events` with identity + manifest + CSV bytes.
- `build_master_features(sources, origins, policy, *, config_sha256,
  code_sha256, environment_sha256, generated_at_utc, fixture=True) ->
  MasterArtifact`: wraps `derive_master_features` likewise.
- `write_master_artifact(root, artifact) -> tuple[Path, Path]`: writes
  CSV+manifest under an explicit absolute directory; refuses to overwrite an
  existing file with different bytes.
- `load_master_events(csv_path, manifest_path, *, expected_identity,
  recompute=None) -> MasterArtifact` and `load_master_features(csv_path,
  manifest_path, *, policy, expected_identity, recompute=None) ->
  VerifiedMasterFeatures`: strict, identity-checked loaders.
- `assert_features_pipeline_equal(loaded, sources, origins, policy) -> None`:
  direct-reconstruction equality check; sets the loaded object's internal
  `pipeline_equal` flag as a side effect.
- `record_feature_consumption(run_id, loaded) -> RunRecordV1`: only
  callable after `pipeline_equal` is `True`.

### Invariants

- `master_events` and `master_features` are always derived independently
  from source event frames and are never joined to each other, stated
  explicitly in the module docstring and structurally true: the two
  derivation functions each take only `sources`/`origins`/`policy`, with no
  cross-reference between the two output shapes anywhere in the file.
- A `SourceSnapshotV1`'s `.events` property always returns a `deepcopy`, and
  `MasterArtifact.frame`/`VerifiedMasterFeatures.frame` likewise return
  `deepcopy`s; callers cannot mutate the module's internal state through
  returned frames.
- Missing vs. withdrawn are distinct, explicit states in the V2 stateful
  schema; feature-level missingness for `latest_available` series similarly
  reports a `coverage` string like `"missing_state_<state>"` rather than
  silently imputing anything.
- No fallback/imputation is structurally present: the missing-record
  builders construct explicit all-null rows with `missing=True` rather than
  substituting any other value; there is no interpolation, forward-fill, or
  "revive an older value" code path anywhere in the module.
- Feature policy series selection requires an exact one-to-one match between
  a policy series and a source snapshot supplying it, and declared
  units/adjustment in the policy must equal the source's declared
  metadata: this is where a scope mismatch between `config/feature_policy.json`
  and the supplied source snapshots would fail loudly rather than silently.
- CSV output/input is a closed round-trip: the writer uses `csv.QUOTE_ALL`/
  `lineterminator="\n"`, and the reader rejects a BOM, any `\r`, and any
  content whose re-serialization via the same writer does not byte-match the
  input, meaning the loaders never trust a hand-edited or foreign-tool-
  written CSV, only one this module's own writer produced.
- Every loaded artifact's `file_sha256` is independently recomputed and
  compared against the manifest, and manifest bytes are checked to be
  exactly the canonical JSON serialization the module would itself produce
  (tolerating only the legacy pre-`development_status`/`training_approved`
  shape).
- `MasterManifestV1` enforces `training_approved` must be `False`: this
  generation of the module cannot itself produce a manifest that claims
  training authorization, consistent with
  [docs/data-pipeline.md](data-pipeline.md)'s statement that training/
  inference approval remain closed.
- `record_feature_consumption` can only be called on a
  `VerifiedMasterFeatures` that has both `verified` (always `True` once
  constructed via the sentinel token) and `pipeline_equal is True`, i.e. has
  passed `assert_features_pipeline_equal`'s exact direct-reconstruction
  check; a merely-loaded-and-hash-checked artifact is not sufficient to
  produce a `RunRecord`.
- `VerifiedMasterFeatures` cannot be constructed by any caller outside this
  module: its `__init__` requires a private module-level sentinel object
  never exported from the module.

### Tests

`tests/shared/test_derived.py` is the dedicated test file (819 lines, 18
test functions across `PolicyAndEventTests`, `FeatureDerivationTests`,
`StrictLoadingTests`, and `SharedStateValidationTest`), and it imports
`abacus_core.derived` wholesale. `tests/shared/test_materialize.py`
additionally imports `DerivedIntegrityError` and `feature_csv_name` directly
while exercising the publication path (three test classes:
`MaterializeTests`, `RecheckByDigestTests`, `SnapshotPassThroughTests`; 518
lines).

---

## src/abacus_core/delivery.py

A self-contained "readable notebook delivery" mechanism: a scheme for
packaging a fixed, closed inventory of source and resource files as literal
data cells inside a Jupyter notebook (nbformat 4.5), so that the notebook is
both a human-readable artifact and a verifiable, re-materializable copy of
the repository code it depends on. It is explicitly designed to bootstrap
using only the Python standard library, independent of the rest of
`abacus_core`.

The first responsibility is defining a fixed inventory (`SOURCE_PATHS`,
`RESOURCE_PATHS`, `INVENTORY`): 31 source files (18 under
`src/abacus_core/`, which notably excludes `derived.py`, `materialize.py`,
`edgar.py`, `experiment_contracts.py`, and `source_resources.py`; 9
`notebook/abacus_*.py` wrapper modules; plus `pyproject.toml` and the three
`requirements-*` files) plus 5 resource files (contract configs and evidence
excerpts), and a triple-identity
commitment scheme built from domain-separated, length-framed SHA-256 hashes: a
`source_sha256` over source file bytes, a `resource_sha256` over resource file
bytes (also independently exposed via `resource_sha256()`), and an
`execution_sha256` over the source/resource hashes plus every "ordinary"
(non-payload, non-manifest) code cell in canonical order, with only the `CFG`
class's `VERSION` and `BUILD_ID` literals normalized before hashing.

The second responsibility is notebook parsing and validation: it walks
nbformat JSON cell-by-cell, enforces a strict cell schema (exact allowed
keys, unique cell IDs matching a regex, unique tags, restricted
`abacus-delivery-*` reserved tags, restricted output types), identifies
exactly one manifest cell and one `CFG`-tagged cell, and every file payload
cell via a parser that uses `ast.literal_eval` (never `eval`/`exec`) to
recover the file's exact bytes and re-renders it to confirm byte-for-byte
round-tripping. It then reconstructs a `Delivery` object and calls
`verify_delivery` to confirm the manifest's recorded hashes match a freshly
recomputed manifest.

The third responsibility is atomic on-disk materialization and process-local
import safety. `materialize`/`verify_materialization` write the verified
file table into a brand-new, read-only directory tree (`0o500`/`0o400`
permissions) using symlink-refusing (`O_NOFOLLOW`) file operations, or, if
the directory already exists, re-verify that its exact bytes match rather
than overwriting. `refresh_notebook_identities` performs a similarly
hardened, lock-protected, rename-based atomic replace of a notebook file on
disk. `DeliverySession` manages verified dynamic imports of the delivered
source tree into the running Python process for exactly one process/kernel
lifetime, refusing any second distinct delivery load and providing
`checked_call` to re-verify the whole chain (byte identity, module object
identity, module attribute identity) immediately before every checked
operation.

### Public API

- `class DeliveryError(ValueError)`: raised with one of a fixed enum of
  error codes; the exception message never includes payloads, paths, or
  underlying exception text, by explicit design.
- `class DeliveryLimits`: frozen dataclass: `notebook_bytes, file_bytes,
  total_file_bytes, cells, json_depth`, each bounded by a hardcoded ceiling.
- `class FilePayload`: `path: str, content: bytes`; the raw unit of one
  delivered file.
- `class FileDigest`: `path, kind: Literal["source","resource"], size,
  sha256`; one manifest-recorded entry.
- `class DeliveryManifest`: `format, files: tuple[FileDigest,...],
  source_sha256, resource_sha256, execution_sha256`, with `build_id` a
  derived property (first 12 hex chars of `execution_sha256`).
- `class Delivery`: `manifest, files, code: tuple[str,...], cfg_index`;
  `file_table()` returns a fresh `dict[str, bytes]` copy so no mutable state
  escapes.
- `resource_sha256(files, *, limits=DeliveryLimits()) -> str`: computes the
  resource-file identity hash independent of the full delivery; requires the
  files to exactly match `RESOURCE_PATHS` in path and count.
- `create_delivery(files, code, *, cfg_index, limits=DeliveryLimits()) ->
  Delivery`: authoring entry point; computes the manifest and fills in
  `CFG.BUILD_ID` in the returned code.
- `verify_delivery(delivery, *, limits=DeliveryLimits()) -> None`:
  recomputes the manifest from `delivery.files`/`delivery.code` and raises
  `IDENTITY_MISMATCH` on any divergence; treats a `Delivery` instance as
  untrusted data, never an attestation.
- `file_cell_id(path) -> str`: deterministic cell ID
  (`"abacus-file-" + sha256(path)[:32]`) used to bind a file payload cell's
  notebook `id` to its declared path.
- `render_file_cell(file, *, limits=...) -> str` / `parse_file_cell(source,
  *, limits=...) -> FilePayload`: canonical serializer/parser pair for one
  file-payload code cell; parsing re-renders and compares bytes to reject
  any non-canonical spelling.
- `render_manifest(manifest) -> str`: canonical (sorted-key, indent=2) JSON
  serialization of one manifest cell.
- `parse_notebook(data, *, limits=DeliveryLimits()) -> Delivery`: parses
  bounded nbformat 4.5 JSON bytes and returns a fully verified `Delivery`;
  fails closed on stale identities.
- `refresh_notebook_identities(notebook_path, *, expected_sha256,
  limits=...) -> Delivery`: locked, atomic, in-place rewrite of only the
  manifest and `CFG` cell of an on-disk notebook whose current content hash
  matches `expected_sha256`.
- `materialize(delivery, root, *, limits=...) -> Path`: creates a new
  read-only directory tree containing the delivery's exact files, or
  verifies an existing one is byte-identical; never overwrites.
- `verify_materialization(delivery, root, *, limits=...) -> None`:
  re-verifies the delivery and walks the on-disk tree confirming exact
  inventory, immutable file modes, no symlinks, and byte-identical content,
  on every call.
- `bootstrap_module(delivery) -> ModuleType`: executes only the verified
  helper (`src/abacus_core/delivery.py`) source in a fresh, unregistered
  namespace; explicitly makes no authenticity claim about the executed code
  beyond "this is what the verified delivery says."
- `class DeliverySession`: one-process-lifetime import manager.
  - `import_verified(delivery, root, *,
    modules=("abacus_core.delivery",)) -> LoadRecord`: performs ordinary
    `importlib.import_module` calls from the verified materialized root
    after adding it to `sys.path`; refuses reuse if any relevant module name
    is already loaded, and refuses to swap out a previously loaded delivery
    for a different one.
  - `verify_current(delivery) -> LoadRecord`: re-verifies delivery
    identity, on-disk materialization, and every previously bound module's
    object identity/attributes; raises `RESTART_REQUIRED` on any drift.
  - `checked_call(delivery, operation) -> T`: calls `verify_current` then
    invokes `operation()` under the session lock.

### Invariants

- Errors never carry payloads, paths, or wrapped exception text.
- The file inventory is closed and fixed at import time; a delivery whose
  file paths don't exactly equal the fixed inventory in order is rejected.
- Only the `CFG` cell's `VERSION` (must be one of `"V1"`–`"V5"`) and
  `BUILD_ID` (12 lowercase-hex or the literal placeholder `"__BUILD_ID__"`)
  are normalized before hashing; everything else about ordinary code cells
  enters the execution hash verbatim.
- The module's own top-level docstring states that extraction "does not bind
  payload positions relative to ordinary cells" and that integration must
  enforce a canonical executable prefix (file-table initialization, sorted
  payload block, manifest, then bootstrap). That obligation sits with the
  caller: this module enforces cell identity and content, never cell
  position.
- `verify_delivery` is required at essentially every consumption boundary
  (`materialize`, `verify_materialization`, `bootstrap_module`,
  `DeliverySession.import_verified`/`verify_current`): a `Delivery`
  dataclass is explicitly treated as unauthenticated data every time.
- File and directory writes use `dir_fd`-relative syscalls with
  `O_NOFOLLOW`/`O_DIRECTORY`/`O_EXCL` throughout to prevent symlink races;
  materialized trees are chmod'd read-only after writing.
- `refresh_notebook_identities` can leave the system in a
  `REFRESH_DURABILITY_UNCERTAIN` state if the atomic rename succeeded but a
  subsequent read-back/fsync could not confirm it. Callers are told
  explicitly to reread rather than assume the original file is intact.
- `DeliverySession` permits loading only once per process lifetime for a
  given delivery/module set; any module already in `sys.modules` at first
  load time whose name is `abacus_core`, starts with `abacus_core.`, or
  matches one of the nine `notebook/abacus_*.py` wrapper module stems forces
  `RESTART_REQUIRED`.

### Tests

`tests/shared/test_delivery.py` and `tests/shared/test_source_resources.py`
exercise this module. `tests/shared/test_evidence_snapshot.py` references
`"abacus_core.delivery"` only as a string inside an assertion about
disallowed imports, and is not a functional test of this module's behavior.

---

## src/abacus_core/diagnostics.py

A pure, release-agnostic module that turns one already-selected monthly value
frame (a date column plus a value column, optionally a `missing` boolean
column) into an immutable `DiagnosticReport`. It does not acquire data,
select a vintage, or fit a model; a stationarity test implementation is
deliberately injected by the caller as the `checker` parameter so importing
this module stays data-only.

### Public API

- `type StationarityStatus = Literal["passed", "insufficient_sample",
  "failed", "unavailable"]`.
- `class DiagnosticReport`: frozen dataclass with fields `snapshot_id,
  config_sha256, transform_sha256` (each must be a lowercase 64-hex digest),
  `date_start`/`date_end` (both-or-neither, ordered), `total_rows,
  usable_rows, missing_rows` (nonnegative ints that must sum to
  `total_rows`), `missing_fraction` (must exactly equal
  `missing_rows/total_rows`, or `0.0` when `total_rows == 0`),
  `transformation_ids` (nonempty tuple of unique, unpadded strings),
  `stationarity_status`/`stationarity_pvalue`/`stationarity_statistic`/
  `failure`.
- `diagnose_monthly(frame, snapshot_id, config_sha256, transform_sha256,
  transformation_ids=None, *, metadata=None, checker=None, min_sample=12,
  criterion=None, pvalue_threshold=None) -> DiagnosticReport`: the sole
  entry point. Column detection requires exactly one of
  `("period_end","date","month")` and exactly one of `("value","y")`, else
  `ValueError`. Dates must be unique, timezone-normalized-to-naive,
  midnight, calendar month-end timestamps; values must be finite scalar
  reals or missing. `transformation_ids` may be passed directly, or derived
  from `metadata`: supplying both `transformation_ids` and `metadata` is an
  error. `checker` runs only when `usable_rows >= min_sample` (default 12);
  exactly one of `criterion` or `pvalue_threshold` may be supplied, and
  `"passed"` requires one of them to actually evaluate to `True`: a raw
  p-value alone never implies "passed".

### Invariants

- `DiagnosticReport.__post_init__` independently re-validates every field
  even though `diagnose_monthly` is the only in-repo constructor,
  including recomputing `missing_rows/total_rows` and checking it against
  the stored `missing_fraction`, and requiring `stationarity_pvalue` (if
  present) to be within `[0, 1]`.
- Row order never affects the report: rows are sorted by date before any
  counting, and duplicate dates raise `ValueError`.
- If a `"missing"` column is present, it must be boolean and agree exactly
  with which values are null, else `ValueError`: the frame cannot declare a
  value both present and missing.
- A checker exception, a non-numeric or out-of-`[0,1]` p-value, or a
  non-bool criterion result all convert to a `"failed"` status with a fixed,
  hardcoded failure string; the actual exception content or checker output
  text never enters `failure`.
- Calling `diagnose_monthly` with `checker=None` always yields
  `"unavailable"`, and with `usable_rows < min_sample` always yields
  `"insufficient_sample"`, regardless of what data is present; these two
  states are checked before the checker is ever invoked.

### Tests

`tests/shared/test_diagnostics.py` (12 test functions) is the only test file
that imports `abacus_core.diagnostics`.

---

## src/abacus_core/asof_history.py

Policy-driven as-of monthly history reconstruction and the frozen Arm 1
transformation (Tasks 1.3.0 and 3.1.1). Both `notebook/Abacus_Unified_STGNN_FINAL.ipynb`
and `abacus_core.phase3_build` import this module so inline notebook runs and
stored Phase 3 builds execute identical functions. It does not acquire data,
fill missing calendar months, or write files. Function bodies are intentionally
unannotated.

### Public API

- `t311_FROZEN_CONFIG_SHA256 = "3bfeabbeb23d637527c2b30300892ad25a0426ada9382f93d64e2176097f76bf"`:
  expected SHA-256 of canonicalized `config/frozen_series_config_v1.json`.
- `load_events_by_series(path, series_ids)`: reads `master_events.csv` for
  `series_ids`, normalizes `known_at` to timezone-naive UTC timestamps, and
  returns one `DataFrame` per series. Keeps missing and withdrawn rows so later
  tombstones supersede earlier finite versions during as-of selection.
- `select_versions_asof(ev_s, asof, first_vintage, fallback=True)`: selects one
  version per `(period_start, period_end)` interval as known at `asof`,
  dropping non-finite and NaN rows after deduplication. Under DU-001
  (`asof < first_vintage` and `fallback=True`), retains only the oldest vintage
  (`known_at == min known_at`) and sets `vintage_proxy=True` with
  `proxy_vintage=first_vintage`.
- `monthly_aggregate(snap, policy)`: reduces one series's as-of snapshot into
  completed monthly observations under `policy` (`native_cadence` in
  `{"M", "D", "W"}`, `mode`, `period_policy`, `cross_month_week`); leaves
  unobserved months absent.
- `forward_fill_quarterly(snap, month_index)`: Task 1.3.0(a) carry-forward for
  quarterly releases; each release enters at `month(known_at)` with no
  backdating and tracks `staleness_m`, `new_info`, and `entry_month`.
- `truncate_to_lag(monthly, asof, L_s)`: retains only rows with
  `ref_month <= month(asof) - int(L_s)`.
- `positive_or_raise(values, series, mode)`: raises `ValueError` if
  `mode == "log"` and any non-null value is `<= 0`.
- `level_representation(values, arm1_class, log_or_arcsinh)`: returns float
  values unchanged for `arm1_class == "diff"`, else `np.log` when
  `log_or_arcsinh == "log"` and `np.arcsinh` otherwise.
- `represent_series(values, policy)`: guards non-diff `"log"` series via
  `positive_or_raise` before calling `level_representation`.
- `represent_levels(history, policies)`: applies `represent_series` to every
  column of `history`, preserving its index.
- `monthly_history_asof(events_by_series, asof, policies, first_vintages, fallback=True)`:
  builds the wide monthly level frame (continuous `PeriodIndex` named
  `ref_month`, missing months left `NaN`) and per-series provenance `flags`
  frame as known at `asof`.
- `t311_canonical_config(obj)`: serializes `obj` as canonical ASCII JSON
  (`sort_keys=True, separators=(",", ":"), ensure_ascii=True`).
- `load_frozen_config(path, expected_sha256=t311_FROZEN_CONFIG_SHA256)`: reads
  JSON from `path` and asserts its canonical SHA-256 equals `expected_sha256`.
- `arm1_flags(t311_frozen)`: extracts `{series: decision}` from
  `t311_frozen["arm1_stationarity"]["series"]`.
- `flags_digest(t311_flags)`: SHA-256 hex digest of
  `t311_canonical_config(t311_flags)`.
- `apply_arm1(levels_rep, t311_flags)`: applies `"levels"` (identity) or
  `"diff"` (`.diff(1)`) per column on a continuous monthly `PeriodIndex` so
  gaps remain `NaN`.
- `assert_invariant_10(records)`: asserts every `(fold_id, horizon)` record
  carries one identical `(frozen_config_sha256, flags_digest)` pair.
- `one_month_change(rep)`: returns `rep.diff(1)`.

### Invariants

- Missing and withdrawn event rows remain in `load_events_by_series` output so
  a later tombstone supersedes an earlier finite value before
  `select_versions_asof` filters to `state == "finite"` and non-null `value`
  (`src/abacus_core/asof_history.py:27-43`, `src/abacus_core/asof_history.py:66-68`).
- Version ties resolve in `["period_end", "period_start", "known_at", "version"]`
  order (`keep="last"`), and DU-001 proxying activates only when
  `bool(fallback) and asof < first_vintage`
  (`src/abacus_core/asof_history.py:55-66`).
- Monthly `"passthrough"` aggregation raises `ValueError` if more than one
  event maps to the same reference month
  (`src/abacus_core/asof_history.py:81-84`).
- `monthly_history_asof` filters `period_end <= asof` before monthly
  aggregation and then applies `truncate_to_lag` with each series's frozen
  `L_s` (`src/abacus_core/asof_history.py:182-186`,
  `src/abacus_core/asof_history.py:253-255`).
- `load_frozen_config` raises `AssertionError` on any canonical hash mismatch
  (`src/abacus_core/asof_history.py:283-288`).
- `apply_arm1` rejects any non-`PeriodIndex`, non-monthly (`freqstr` outside
  `{"M", "ME"}`), non-monotonic, duplicated, or gappy index, and any decision
  outside `{"levels", "diff"}` (`src/abacus_core/asof_history.py:300-322`).

### Tests

Direct imports: `tests/shared/test_phase3_modules.py` (golden digest parity and
Invariant 9 publication-lag checks), `tests/shared/test_phase3_granger_harness.py`,
`tests/shared/test_phase3_build.py`,
`notebook/tests/test_notebook_aggregation_parity.py`, and
`notebook/tests/test_phase3_bundle_cells.py`. Also named in the notebook import
allowlist in `notebook/tests/test_starter_notebook.py`.

---

## src/abacus_core/arm1_graph.py

Rolling folds, Granger HAC-Wald hypothesis families, Benjamini–Hochberg edge
selection, lag-1 Spearman fallback graphs, fold diagnostics, and the D-033 edge
cache (Tasks 3.1.2, 3.1.3, 3.4.1, and 3.4.2). Both the notebook and
`abacus_core.phase3_build` import it directly; `abacus_core.tuning.graph`
reads its source file by exact single-line markers (`GRAPH_BLOCK_MARKERS`) to
bind alternate `MIN_DF_RESID` floors in isolated namespaces. Because of that
marker extractor, each constant sits on its own line and function signatures
remain unannotated and unwrapped. It does not perform file I/O or fit models.

### Public API

- Constants: `GRANGER_P = 6`, `FOURIER_K = 2`, `BH_Q = 0.05`,
  `HORIZONS = (1, 3, 6, 12)`, `MIN_DF_RESID = 30`, `ROLLING_SPAN_MONTHS = 120`,
  `TEST_MONTHS = 3`, `ORIGIN_STEP_MONTHS = 1`, `FIXEDB_DRAWS = 200_000`,
  `FIXEDB_CHUNK = 10_000`, `FIXEDB_SEED_BASE = 2026`,
  `FIXEDB_PINNED_QUANTILES` (pinned 95%, 99%, and 99.9% quantiles for
  `(114, 4)`, `(109, 5)`, and `(97, 11)`), `SPEARMAN_LAG = 1`,
  `MIN_CORR_OBS = 30`, and `SA_EXCEPTION_SERIES = ("MEDCPIM158SFRBCLE",
  "TRMMEANCPIM158SFRBCLE", "CORESTICKM159SFRBATL")`.
- `nw_bandwidth(h)`: Newey–West Bartlett bandwidth `max(h - 1, 4)`.
- `primary_reference(h)`: returns `"wild_hc3"` for `h <= ORIGIN_STEP_MONTHS`,
  else `"fixedb"`.
- `fixedb_reference(n, L)`: draws and sorts `FIXEDB_DRAWS` fixed-b Wald
  reference statistics from `np.random.default_rng(FIXEDB_SEED_BASE + 1000 * L + n)`.
- `fixedb_pvalue(W, n, L, ref_cache)`: upper-tail empirical p-value of Wald
  statistic `W` against `ref_cache[(n, L)]`, computing and caching the
  reference on a miss.
- `phase3_policy(h)`: returns the `TimingPolicy` for Task 3.1.2 rolling folds
  at horizon `h` (10-year span, `test_months=3`, `purge_months=h`,
  `embargo_months=max(3, h - 1)`).
- `rolling_folds_for_horizon(month_ends, h)`: enumerates `FoldWindow` tuples
  stepping by `TEST_MONTHS` over `month_ends`.
- `fourier2(periods)`: returns the `(len(periods), 4)` seasonal sine/cosine
  harmonics (`FOURIER_K = 2`) for monthly `periods`.
- `horizon_dependent(d_y, h, scale=1.0)`: forward `h`-month mean of `d_y`
  (`skipna=False`) multiplied by `scale`.
- `candidate_pairs(nodes, overlap_pairs)`: returns `(admissible, excluded)`
  sorted ordered pairs `(cause, effect)` with `cause != effect`, excluding any
  undirected pair in `overlap_pairs`.
- `pair_design(d_y, z_x, h, rows, scale)`: builds `(y, design, kept_index)`
  with intercept, `GRANGER_P` own lags, `GRANGER_P` cause lags (columns 7..12),
  and `fourier2`, dropping non-finite rows.
- `hac_wald_statsmodels(y, X, cause_cols, L)`: Newey–West Bartlett HAC Wald
  F-test via `statsmodels.OLS`; returns `stat`, `wald`, `p_F`, `df_resid`,
  `n_obs`.
- `hac_wald_numpy(y, X, cause_cols, L)`: independent NumPy implementation of
  the same HAC Wald F-test for parity verification.
- `ols_f_test(y, X, cause_cols)`: classical OLS joint F-test on `cause_cols`;
  returns `stat_ols`, `p_ols`, `df_resid`, `n_obs`.
- `granger_rows(fold, h)`: monthly `PeriodIndex` of training origins at or
  before `last_label_eligible_origin(fold, h)`.
- `run_granger_family(d, z, fold, h, nodes, overlap_pairs, ref_cache, cpi_id="CPIAUCNS")`:
  evaluates every ordered pair for one `(fold, h)` family, scaling `cpi_id`
  effects by `1200.0`, marking excluded/short/rank-deficient pairs, and
  returning a `DataFrame` sorted by `["cause", "effect"]`.
- `assert_fixedb_pins(refs)`: verifies the pinned 95%, 99%, and 99.9%
  quantiles in `FIXEDB_PINNED_QUANTILES` within `1e-9`.
- `bh_select(p, q=BH_Q)`: Benjamini–Hochberg selection returning
  `(reject, adjusted)`.
- `by_select(p, q=BH_Q)`: Benjamini–Yekutieli selection returning `reject`.
- `raw_arm1_edgeset(results, fold, h, nodes, overlap_pairs)`: applies BH (plus
  BY and asymptotic-F BH diagnostic counts) to `"tested"` rows and returns
  `(EdgeSet, record)` with `-log10(q_bh)` edge weights.
- `class GrangerArm1Estimator`: estimator wrapper with class attributes
  `name = "granger-bh-arm1"` and `arm = "arm1"`,
  `__init__(self, horizon, ref_cache=None, overlap_pairs=())`, and
  `estimate(self, fold, series_ids, data)` returning the raw `EdgeSet` with
  `cpi_id=None`.
- `lead_lag_spearman(z_x, z_y, rows, lag=SPEARMAN_LAG)`: lag-`lag` Spearman
  correlation `(rho, p_value, n_obs)` over finite paired rows; returns NaNs
  when `n_obs < MIN_CORR_OBS` or either series is constant.
- `fallback_edgeset(z, fold, h, nodes, overlap_pairs)`: builds the correlation
  fallback `(EdgeSet, record)` picking at most one strongest finite `|rho|`
  admissible in-neighbour per effect node.
- `final_arm1_graph(raw, raw_record, z, fold, h, nodes, overlap_pairs)`:
  returns `(raw, raw_record)` when `raw` has at least one edge, else runs
  `fallback_edgeset` while retaining the raw family's counts and metadata.
- `edge_jaccard(a, b)`: Jaccard similarity of two edge sets (1.0 when both are
  empty).
- `fold_diagnostics(results, final_es, final_record, prev_final_es, nodes, proxy_series)`:
  per-fold diagnostic summary dict (degrees, isolate fraction, Jaccard vs
  previous fold, fallback, SA-exception edge count, proxy count).
- `diagnostics_table(rows)`: converts diagnostic dicts into a 15-column
  `DataFrame`.
- `expectation_findings(table)`: per-horizon summary of fallback rate (< 10%
  check) and folds outside the 30–60% isolate-fraction band.
- `edges_canonical(final_edges)`: canonical JSON of sorted `(fold_id, h)`
  records with sorted `(cause, effect)` edges and fallback flag.
- `edges_digest(final_edges)`: SHA-256 hex digest of `edges_canonical`.
- `build_edge_cache(folds_by_h, final_edges, granger_results, overlap_pairs, nodes)`:
  builds the D-033 cache dict keyed by `(fold_id, h)`.
- `edge_cache_get(cache, fold_id, h)`: returns the cache entry for
  `(fold_id, h)`.
- `edge_cache_family(cache, fold_id, h)`: returns the admissible pair list from
  the cache entry for `(fold_id, h)`.
- `edge_cache_coverage(cache)`: returns a `DataFrame` of `(fold_id, h, N, arm)`
  rows sorted by `(fold_id, h)`.

### Invariants

- Marker stability for `tuning/graph.py`: every constant sits on its own line
  and extracted functions remain unannotated so `GRAPH_BLOCK_MARKERS` matches
  exactly one line per block (`src/abacus_core/arm1_graph.py:4-6`,
  `src/abacus_core/arm1_graph.py:22-37`).
- Design width is fixed at 17 columns (`1 + 2 * GRANGER_P + 2 * FOURIER_K`)
  with cause columns at `7..12`, asserted on every call to `pair_design`
  (`src/abacus_core/arm1_graph.py:158-162`).
- Label eligibility: `run_granger_family` restricts origins through
  `granger_rows` and asserts `rows[-1] <= last_label_eligible_origin(fold, h)`
  (`src/abacus_core/arm1_graph.py:234-241`,
  `src/abacus_core/arm1_graph.py:265-267`).
- Only `"tested"` pairs (passing overlap exclusion, `df_resid >= MIN_DF_RESID`,
  and full column rank) enter BH selection
  (`src/abacus_core/arm1_graph.py:279-290`,
  `src/abacus_core/arm1_graph.py:377-383`).
- `bh_select` and `by_select` reject non-1D arrays and NaN p-values with
  `ValueError` (`src/abacus_core/arm1_graph.py:328-360`).
- `assert_fixedb_pins` enforces the three pinned fixed-b quantile triples
  within `1e-9` (`src/abacus_core/arm1_graph.py:319-325`).
- `fallback_edgeset` excludes undirected `overlap_pairs` and requires at least
  `MIN_CORR_OBS = 30` finite paired observations with non-constant series
  (`src/abacus_core/arm1_graph.py:483-506`).

### Tests

Direct imports: `tests/shared/test_phase3_modules.py` (golden digest parity and
`GRAPH_BLOCK_MARKERS` single-line checks),
`tests/shared/test_phase3_granger_harness.py`,
`tests/shared/test_phase3_build.py`,
`notebook/tests/test_phase3_bundle_cells.py`,
`tests/heavy/test_phase3_granger_sweeps.py`, and
`tests/heavy/test_notebook_full_run.py` (verifies optional
`ABACUS_PHASE3_BUNDLE` provenance via `edges_digest`). Its source file is also
read directly by `abacus_core.tuning.graph` under
`tests/shared/test_tuning_graph.py`, and the module is named in the notebook
import allowlist in `notebook/tests/test_starter_notebook.py`.

---

## src/abacus_core/phase3_build.py

One-time, manifest-checked builder, publisher, loader, and verifier for Phase 3
artifacts (Tasks 1.3.0, 3.1.1, 3.1.2, 3.1.3, 3.4.2, and the D-033 edge cache),
together with the per-fold CPI audit (`audit_phase3_fold`) and loaded-bundle
fold adapter (`load_phase3_fold`) called by the notebook. Computes as-of
histories, Arm 1 transforms, Granger HAC-Wald tables, and raw and final edge
sets from frozen inputs using `asof_history` and `arm1_graph`, serializing
arrays as C-contiguous `.npy` files and metadata/edges as canonical JSON (never
`.npz`, gzip, or text floats). Exposes a CLI
(`python -m abacus_core.phase3_build build|check`). An absent, malformed,
stale, or altered store raises `Phase3BundleError`; nothing falls back to
recomputing.

### Public API

Exports declared in `__all__`:

- `FULL_SPEC: Final = Phase3Spec()`: default specification for the 104
  quarterly folds (`0..103`), four horizons `(1, 3, 6, 12)`, and
  `asof_history.t311_FROZEN_CONFIG_SHA256`.
- `class Phase3BundleError(ValueError)`: raised when a store is absent,
  malformed, stale, already exists at write time, or differs from a rebuild.
- `class Phase3Spec` (frozen dataclass): `fold_ids: tuple[int, ...] = tuple(range(FULL_FOLDS))`,
  `horizons: tuple[int, ...] = arm1_graph.HORIZONS`,
  `frozen_sha256: str = asof_history.t311_FROZEN_CONFIG_SHA256`. Methods:
  `to_json(self) -> Json`, `classmethod from_json(cls, value: object) -> Phase3Spec`.
- `class Phase3Build` (dataclass): in-memory container holding `spec`,
  `project_root`, `nodes`, `overlap_pairs`, `month_ends`, `asof`, `hist`, `z`,
  `d`, `proxy`, `tables`, `raw_json`, `final_json`, `family`, `fixedb`,
  `fixedb_keys`, `fixedb_digest`, `tables_digest`, `edges_digest`,
  `code_digest`, `input_digests`, `environment`, and `stage_seconds`. Methods:
  - `folds(self) -> dict[int, tuple[object, ...]]`: rolling `FoldWindow` tuples
    per horizon from `month_ends`.
  - `raw_edges(self) -> dict[Key, EdgePair]`: re-derives raw BH `(EdgeSet, record)`
    pairs from `tables` and verifies canonical JSON equality with `raw_json`.
  - `final_edges(self) -> dict[Key, EdgePair]`: re-derives final `(EdgeSet, record)`
    pairs (with fallback) from `tables` and `z` and verifies canonical JSON
    equality with `final_json`.
  - `edge_cache(self) -> dict[Key, dict[str, object]]`: builds the D-033 edge
    cache from verified `final_edges()`.
  - `regenerate_fixedb(self, workers: int) -> dict[Key, Ref]`: rebuilds fixed-b
    reference arrays from `fixedb_keys` when the store holds only keys, raising
    `Phase3BundleError` if `fixedb_digest` disagrees.
- `build_phase3(project_root: str | Path, *, workers: int, spec: Phase3Spec = FULL_SPEC) -> Phase3Build`:
  computes Phase 3 from frozen inputs under single-threaded BLAS/OpenMP pools
  (`threadpool_limits(1)`).
- `write_phase3(build: Phase3Build, out_dir: str | Path, *, code_commit: str | None = None) -> Path`:
  stages files beside `out_dir` and publishes atomically via `os.replace`,
  refusing an existing path or symlink.
- `load_phase3(out_dir: str | Path, project_root: str | Path, *, verify: bool = True) -> Phase3Build`:
  reads a published store and, when `verify=True`, checks manifest schema,
  manifest file-entry paths, every file's SHA-256, absence of unlisted files,
  `content_digest`, `code_digest`, all five frozen input digests, and the
  recomputed `tables_digest`, `edges_digest`, and (when stored)
  `fixedb_digest`.
- `audit_phase3_fold(fold_id: int, hist: pd.DataFrame, d: pd.DataFrame, *, target_frames: Mapping[int, pd.DataFrame], first_disclosed_level: pd.Series[float]) -> tuple[list[str], dict[int, int]]`:
  verifies one fold's as-of `CPIAUCNS` dependent series
  (`arm1_graph.horizon_dependent(d["CPIAUCNS"], h, 1200.0)`) against the
  annualized log-ratio formula on `hist["CPIAUCNS"]` within `1e-9` and compares
  overlapping origins against `target_frames[h]["target_value"]`, allowing only
  exact matches (`<= 1e-9`) or revision gaps explained within `1e-9` by
  differences between `hist["CPIAUCNS"]` and `first_disclosed_level` over
  `[origin, origin + h]`. Raises `AssertionError` (`STOP-312-CPI as-of formula`
  or `STOP-312-CPI unexplained`) on drift and returns `(lines, compared_by_h)`.
  Called by the notebook's inline `t312_fold_inputs` and by `load_phase3_fold`.
- `load_phase3_fold(fold_id: int, *, build: Phase3Build, folds: Mapping[int, Sequence[_FoldWithTestStart]], target_frames: Mapping[int, pd.DataFrame], first_disclosed_level: pd.Series[float]) -> tuple[pd.DataFrame, pd.DataFrame, set[str], list[str], dict[int, int]]`:
  rejects empty `target_frames` with `ValueError`, asserts that every horizon in
  `target_frames` agrees on `folds[h][fold_id].test_start` (where
  `_FoldWithTestStart` is the private `Protocol` exposing
  `test_start: pd.Timestamp`) and matches `build.asof[fold_id]`, runs
  `audit_phase3_fold` on `build.hist[fold_id]` and `build.d[fold_id]`, and
  returns `(z, d, set(proxy), lines, compared_by_h)`. Used by the notebook's
  `t312-asof` segment via `functools.partial` when `ABACUS_PHASE3_BUNDLE` is
  set.
- `check_phase3(out_dir: str | Path, project_root: str | Path, *, workers: int) -> Json`:
  validates the stored bundle's files and content digests, rebuilds the
  store's spec into a temporary directory, compares every file digest plus
  `content_digest`, `tables_digest`, `edges_digest`, and `fixedb_digest`
  against the rebuild, and raises `Phase3BundleError` on any difference.

Additional module constants and CLI helpers (not in `__all__`): `SCHEMA`
(`"abacus-phase3-bundle-v1"`), `MANIFEST` (`"manifest.json"`), `LAYOUT`
(`"layout.json"`), `FIXEDB_STORE_LIMIT_BYTES` (`256 * 10**6`), `INPUT_FILES`
(the five frozen input paths: `EVENTS_CSV`, `FEATURES_CSV`, `FROZEN_CONFIG`,
`REGISTRY_CONFIG`, `METADATA_CONFIG`), `FRAME_KINDS = ("hist", "z", "d")`,
`FULL_FOLDS = 104`, `input_digests(project_root: Path) -> dict[str, str]`, and
`main(argv: Sequence[str] | None = None) -> int`.

### Invariants

- Single-thread guard per worker: `build_phase3` runs inside
  `threadpool_limits(1)` and calls `assert_single_thread()` so worker count
  never changes output bytes (`src/abacus_core/phase3_build.py:356-357`).
- Full-run shape checks: for `spec == FULL_SPEC`, `_assert_full` requires 30
  nodes with `CPIAUCNS` first, exact equality with `CONSTRUCTION_OVERLAP_PAIRS`,
  432 month-ends, 104 quarterly as-of dates per horizon, and 416 Granger tables
  (`src/abacus_core/phase3_build.py:329-336`,
  `src/abacus_core/phase3_build.py:393-394`,
  `src/abacus_core/phase3_build.py:408-424`).
- Fixed-b storage threshold and regenerate mode: reference arrays are written
  under `fixedb/` only when `build.fixedb` contains every key in
  `build.fixedb_keys` and their combined size is at most
  `FIXEDB_STORE_LIMIT_BYTES` (256 MB); when any key is absent (such as
  re-writing a build loaded from a regenerate-mode store) or the total exceeds
  the limit, `layout.json` records `"mode": "regenerate"` and
  `Phase3Build.regenerate_fixedb` verifies the regenerated digest
  (`src/abacus_core/phase3_build.py:168-173`,
  `src/abacus_core/phase3_build.py:497-499`,
  `src/abacus_core/phase3_build.py:510`,
  `src/abacus_core/phase3_build.py:525-527`).
- Atomic, no-overwrite publication: `write_phase3` rejects any pre-existing
  `out_dir` or symlink and stages into a sibling directory removed on error
  before calling `os.replace` (`src/abacus_core/phase3_build.py:520-556`).
- Strict load and check verification: `_manifest_files` rejects malformed,
  absolute, parent-traversing (`..`), or duplicate paths
  (`src/abacus_core/phase3_build.py:578-592`); `_verify_store` requires
  `layout.json` in the manifest, verifies every file SHA-256, rejects unlisted
  files, and checks `content_digest` (`src/abacus_core/phase3_build.py:595-609`);
  `_verify_content_digests` recomputes and verifies `tables_digest`,
  `edges_digest`, and stored `fixedb_digest`
  (`src/abacus_core/phase3_build.py:628-643`); `_verify_inputs` checks
  `code_digest` and all five frozen input SHA-256 digests
  (`src/abacus_core/phase3_build.py:646-655`). `load_phase3` runs all four
  when `verify=True` and never invokes `build_phase3`
  (`src/abacus_core/phase3_build.py:736-746`); `check_phase3` validates the
  store and content digests before rebuilding and compares every file and
  content digest against the rebuild (`src/abacus_core/phase3_build.py:891-913`).
- Edge re-derivation check: `raw_edges()` and `final_edges()` always re-derive
  from the stored tables and `z` frames and compare canonical JSON against the
  stored `edges/*.json`, catching tampered edge files even when loaded with
  `verify=False` (`src/abacus_core/phase3_build.py:149-159`,
  `src/abacus_core/phase3_build.py:299-304`).
- Per-fold CPI audit and loaded-fold alignment: `_audit_fold_horizon` and
  `audit_phase3_fold` check every non-null `horizon_dependent(d["CPIAUCNS"], h,
  1200.0)` entry against `(1200.0 / h) * (log(end) - log(start))` on
  `hist["CPIAUCNS"]` within `1e-9` (`STOP-312-CPI as-of formula`) and require
  every difference from `target_frames[h]` to be either `<= 1e-9` or explained
  within `1e-9` by a level revision over `[origin, origin + h]`
  (`STOP-312-CPI unexplained`) (`src/abacus_core/phase3_build.py:768-857`);
  `load_phase3_fold` rejects empty `target_frames` (`ValueError`), asserts
  cross-horizon and bundle `asof` equality, and delegates to `audit_phase3_fold`
  before returning the fold payload (`src/abacus_core/phase3_build.py:860-885`).

### Tests

Direct imports: `tests/shared/test_phase3_build.py` (fixture build shape, exact
store round-trip, fixed-b key regeneration and regenerate-mode re-write
preservation, byte determinism and worker-count independence,
tamper/stale/absent refusal, leakage perturbation checks, manifest digest
checks, `check_phase3`, `audit_phase3_fold` exact-match, explained-revision,
unexplained-drift, and formula-mismatch checks, and `load_phase3_fold`
verified-fold return, cross-horizon/bundle `asof` mismatch, and audit-failure
propagation), `notebook/tests/test_phase3_bundle_cells.py` (notebook
`ABACUS_PHASE3_BUNDLE` switch behavior, no-fallback refusal, and static AST
verification that `t312_fold_audit`, `t312_fold_loaded`, `audit_phase3_fold`,
and `load_phase3_fold` are not defined in the notebook and that the notebook
imports and calls `audit_phase3_fold` and `load_phase3_fold` from
`abacus_core.phase3_build`),
`tests/heavy/test_phase3_granger_sweeps.py` (`FullBuildTests`: full 104-fold
build, store round-trip with recomputed `tables_digest`/`fixedb_digest` against
the pinned `EDGES_DIGEST`, and serial `check_phase3(..., workers=1)`
byte-for-byte parity against the `workers=2` store), and
`tests/heavy/test_notebook_full_run.py` (verifies optional
`ABACUS_PHASE3_BUNDLE` provenance via `load_phase3`). Also named in the
notebook import allowlist in `notebook/tests/test_starter_notebook.py`.

## src/abacus_core/model/

The Phase 4 model subpackage. It is a subpackage on purpose (D-036):
`materialize._source_digest` hashes the top-level `abacus_core/*.py` files
only, so nothing here can stale the `data/derived-v5` manifests. Every module
imports `torch` and none imports `torch_geometric`, which ships no type
information and would fail the package's strict mypy gate. `wild_bootstrap.py`
also exposes `dependent_wild_hac_pvalue`, `bartlett_hac_wald`, `hac_bandwidth`,
`dependent_multipliers` and `dependent_wild_seed` for the DU-015 h > 1 screen.

### model/tensors.py — Task 4.1.2

Turns one as-of history (months × nodes, already transformed) into the
feature tensor the encoder reads.

- `FEATURE_NAMES = ("value", "observed", "sin_1", "cos_1", "sin_2",
  "cos_2")`, with `VALUE = 0` and `OBSERVED = 1` as the index constants
  (D-037).
- `fourier2(months: pd.PeriodIndex) -> NDArray[np.float64]`: the Fourier-2
  calendar terms, shape `[time, 4]`.
- `class NodeScaler`: frozen dataclass, one `mean` and one `scale` per node.
- `fit_node_scaler(frame, node_ids, fit_positions) -> NodeScaler`: fits on the
  listed row positions only; an unobserved or constant node gets mean 0 and
  scale 1.
- `class PanelTensor`: frozen dataclass with `features` (`[time, nodes, 6]`,
  float32, finite), `months` and `node_ids`.
- `build_panel_tensor(frame, node_ids, seasonal_nodes, scaler) ->
  PanelTensor`: an unobserved month becomes `value = 0`, `observed = 0`;
  nothing is filled from data.
- `class PanelError(ValueError)`: raised for a non-monthly or gapped index,
  infinite values, unknown nodes, or a scaler fitted for a different node
  order.

### model/dataset.py — Task 4.1.1

- `class Sample(NamedTuple)`: `x` (`[lookback, nodes, features]`),
  `node_present` (`[nodes]` bool), `y` and `y_mask` (scalar, or `[targets]`
  when the dataset was given `[months, targets]` labels, D-049), `origin`. The default
  collate stacks samples into a batched `Sample` whose `x` is the 4D tensor
  `[batch, time, nodes, features]`.
- `class WindowDataset(Dataset[Sample])`: built from `(panel, origin
  position)` pairs, a `targets` tensor on the same month grid, and a
  `lookback`. A window ends at its origin and never reaches past it; months
  before the grid are left-padded as unobserved; a node with no observed
  month in the window is absent (D-038); a missing label is masked, not
  invented, and a non-finite label is masked too. Each sample names its own
  panel, so every origin, training or test, carries the panel built from the
  history as known at that origin (PR-3.3, PR-19.12, D-044). All panels must
  share one month grid and one node order, and the dataset keeps its own copy
  of the targets.

### model/tcn.py — Task 4.2.1

- `KERNEL_SIZE = 3`, `HIDDEN_WIDTH = 16`, `RECEPTIVE_FIELD_CAP = 36`.
- `DILATIONS_BY_HORIZON` and `RECEPTIVE_FIELD_BAND`: the pre-registered
  dilation set and receptive-field band per horizon (PR-10.4, D-039).
- `receptive_field(kernel_size, dilations) -> int` and
  `dilations_for_horizon(horizon) -> tuple[int, ...]`.
- `class CausalTCN(nn.Module)`: one encoder shared across nodes, `[batch,
  time, nodes, features]` to `[batch, time, nodes, hidden]`. Every
  convolution pads on the left only, by `(kernel - 1) * dilation`. The
  constructor refuses a horizon off the ladder or a receptive field outside
  its band.
- `class LagLinearEncoder(nn.Module)`: v2's encoder (DU-020). One causal
  `Conv1d(in_features, hidden, kernel_size=lags)` with left padding `lags − 1`
  and no activation. Same permute as `CausalTCN`. Returns every time step;
  the origin step reads the last `lags` months of the TCN receptive-field
  window. No identity mode.

### model/edges.py — Task 4.1.3

- `RELATION_MACRO_TO_MACRO = 0`, with `RELATION_MACRO_TO_CORPORATE = 1` and
  `RELATION_CORPORATE_TO_CORPORATE = 2` reserved.
- `class EdgeKey(NamedTuple)`: `arm, horizon, fold_id, n_nodes`.
- `class EdgeIndex`: frozen dataclass with `key`, `node_ids`, `edge_index`
  (`[2, E]` int64, row 0 source, row 1 target), `edge_type` (`[E]` int64) and
  `edge_weight` (`[E]` float32). `E` may be zero.
- `build_edge_index(edgeset, node_ids, *, weights=None, present=None,
  relation=0) -> EdgeIndex`: sorts edges by position so the result does not
  depend on the order the `EdgeSet` listed them in, drops edges touching an
  absent node, and raises `ContractViolation` for an endpoint outside
  `node_ids`, a duplicate edge, an `EdgeSet` with no horizon, a missing
  weight, or a weight that is not finite and non-negative as float32 (D-041).

### model/invariants.py — Task 4.2.2

- `assert_no_future_dependence(module, x, *, seed=0)`: Invariant 2
  (PR-19.2). For every step `t` it replaces all inputs after `t` with noise
  and requires the outputs up to `t` to be bit-identical. It checks both
  evaluation and training mode, `RANDOM_STATES` (4) random states per mode
  and `PERTURBATION_SCALES` (1, 10, 1000) at every step, runs each forward
  pass on a fresh copy of the module, and compares bits, not values. It is a
  test, not a proof (D-045). It has no side effects on the caller's module or
  random stream; it saves and restores the CUDA generators only once CUDA is
  initialised, so calling it never initialises CUDA in a process that must stay
  fork-safe (D-080). The standing CI check and the real-data dry run (Task
  4.2.3) call this same function.
- `class CausalityViolation(AssertionError)`.
- `assert_publication_lags(history, origin, lags, exceptions) ->
  frozenset[tuple[str, str]]`: Invariant 9 (PR-19.9). For each series in
  `lags`, the last non-missing reference month of the monthly as-of slice
  `history` (a `PeriodIndex` frame) must equal the origin month minus that
  series' frozen lag. It compares months, not values. A later month always
  raises `ContractViolation` (look-ahead). An earlier month passes only when
  `exceptions` holds the exact `(series, 'YYYY-MM-DD' origin)` key with the
  matching `(last_ref, expected)` months; an unlisted shortfall, a record
  that disagrees on either month, a record for a series that is on lag, a
  column missing from `history`, a series with no observed value, and a
  non-`PeriodIndex` index all raise. An exception never authorises an
  all-missing series. It returns the exception keys this origin used and does
  not modify `history`. The check holds the rule exactly; it is not a
  tolerance.
- `CONSTRUCTION_OVERLAP_PAIRS`: the five frozen construction-overlap pairs
  (PR-19.11), undirected, in stored lexical order: CORESTICKM159SFRBATL with
  MEDCPIM158SFRBCLE, CORESTICKM159SFRBATL with TRMMEANCPIM158SFRBCLE, HOUSTNSA
  with PERMITNSA, MEDCPIM158SFRBCLE with TRMMEANCPIM158SFRBCLE, and
  PALLFNFINDEXM with PFOODINDEXM.
- `assert_no_overlap_anywhere(cache, overlap_pairs)`: Invariant 11
  (PR-19.11). `cache` maps `(fold_id, h)` to an entry holding `family`,
  `edgeset` and `results`. For every entry it raises `ContractViolation` if
  an overlap pair appears in the candidate `family`, in the graph's edges, or
  in a results row whose `status` is `tested`, in either direction; the
  message names fold, horizon, arm and the collection. Results rows marked
  `overlap` are diagnostic records of a blocked pair and pass. The guard
  checks the arm each `EdgeSet` carries but takes one cache per call.

The notebook cell `inv911-run` runs both checks before any model is built. It
calls `assert_no_overlap_anywhere(EDGE_CACHE, t312_overlap)` for Arm 1, the
only arm the current edge cache holds. An Arm 2 cache is a separate object,
so Arm 2 is covered only once the notebook calls the same function on that
cache; nothing does so yet. The lag check runs on the full scheduled origin
grid, every test origin of `t312_folds[1]` (the 312 month-ends from 2000-01 to
2025-12), against all 30 frozen series lags and the 106 frozen `invariant9`
exception records. It requires that grid to equal that month-end range in
order, and that the exception keys the checks used equal the frozen records
whose origin is on the grid. The notebook imports both functions and defines
neither.

### model/rgat.py — Task 4.2.4

- `NUM_RELATIONS = 3` (the three relation slots in `edges.py`) and
  `RGAT_LAYERS = 2` (PR-10.5).
- `node_present_by_step(observed) -> Tensor`: `[batch, time, nodes]`
  observed flags to presence, True from a node's first observed month on.
  At the origin step it equals the dataset's `node_present` (D-038); earlier
  steps never read later months (D-052).
- `class RelationalGraphAttention(nn.Module)`: one relation-specific
  graph-attention layer in WIRGAT form (D-051). `forward(x, edge_index,
  edge_type, node_present=None)` maps `[batch, time, nodes, features]` to
  `[batch, time, nodes, out]` and returns the attention `[batch, time, E]`
  with it. Attention sums to one over a target's in-edges within each
  relation; a root transform keeps a node with no live in-edges finite.
  `edge_weight` is not read (D-050). `node_present` is `[batch, time, nodes]`;
  an edge is live at a step only while both its source and its target are
  present, so an absent node neither sends nor receives (D-052). Each
  relation's weight matrix gets its own Xavier initialisation. `dropout` is
  applied to the attention weights before they scale the messages; the
  returned attention is the softmax before dropout. It raises `ValueError` for a malformed graph, a node
  index outside the node axis, a relation id outside the slots, a graph
  that is not int32 or int64, or a `node_present` that is not bool or has
  the wrong shape. It projects each node once per relation and then
  gathers per edge, so no per-edge weight matrix is built. Projection
  storage grows with nodes times relations; the gathered messages still
  take storage proportional to edges times output width.
- `class RGATOutput(NamedTuple)`: `h` (`[batch, time, nodes, hidden]`, the
  node embeddings after both layers), `attention` (one `[batch, time, E]`
  per layer) and `embeddings` (every layer's node embeddings: h¹ after the
  ELU, then h², which is `h`). Both are retrievable per PR-10.6.
- `class RGATStack(nn.Module)`: `layers: int = RGAT_LAYERS` (default 2). ELU
  between layers, not after the last. `layers < 1` raises. Dropout on
  each layer's input also sets each layer's attention dropout (D-051).
  `forward(h0, edge_index, edge_type, node_present=None) -> RGATOutput`.
  It mixes nodes, never time steps, so the encoder-then-R-GAT stack passes
  Invariant 2 (D-052).

### model/decoder.py — Tasks 4.2.5, 4.2.6

- `ZERO_GRAPH_ARM = "arm5"` and `build_stgnn(*, network, in_features, horizon,
  hidden, dropout, target_nodes, scale, arm, lags=None, rgat_layers=RGAT_LAYERS)`:
  the only production constructor. `network="v1"` is CausalTCN, two-layer
  RGAT, MLPDecoder. `network="v2"` is LagLinearEncoder, RGAT at
  `rgat_layers`, LinearDecoder. Encoder then R-GAT then decoder, so v1
  draws match today's inline construction. `arm == ZERO_GRAPH_ARM` sets
  `zero_graph`; the factory never sets `decoder_zero`.
- `class LinearDecoder(nn.Module)`: one `Linear(2H, 1)`, weight and bias
  zero at init (D-061), no dropout. Same skip concat as `MLPDecoder`.
- `class LagLinearEncoder` lives in `model/tcn.py`: one causal Conv1d,
  kernel = lags, left pad lags−1, CausalTCN permute, every time step.
- `class MLPDecoder(nn.Module)`: g(·). `MLPDecoder(hidden, *, dropout=0.0)`
  maps `[batch, nodes, 2·hidden]` to `[batch, nodes]` through
  `2H → H → 1` with ELU and dropout on the hidden layer. It is shared across
  nodes and outputs standardised units. Its last layer (`out`) starts at
  zero, so g = 0 at initialisation (D-061). It raises `ValueError` for an
  input of the wrong width.
- `class ModelOutput(NamedTuple)`: `pred` (`[batch, K]`, raw units; target 0
  is the CPI forecast including `linear_terms`), `g` (`[batch, nodes]`),
  `h0` (`[batch, time, nodes, hidden]`, the encoder output on the skip
  path), `attention` (one `[batch, time, E]` per R-GAT layer) and
  `embeddings` (h¹ and h², each `[batch, time, nodes, hidden]`). RQ3 reads
  the origin step `[:, -1]`; attention columns follow `edge_index` order
  (PR-10.6). Under Arm 5 `attention` and `embeddings` are empty tuples.
- `class STGNN(nn.Module)`: `STGNN(encoder, rgat, decoder, target_nodes,
  scale, *, zero_graph=False)`. `forward(x, edge_index, edge_type,
  linear_terms=None, *, decoder_zero=False) -> ModelOutput` runs the encoder, the R-GAT on the
  per-step presence from `x[..., OBSERVED]`, the `[h⁰ ‖ h²]` concat at the
  origin step and g, then predicts target k as `μ_k + s_k·g` at node
  `target_nodes[k]`. Target 0 must be CPI and also adds `linear_terms`
  (`[batch]`), the seam for the AR head (4.2.4a) and the decomposition head
  (4.2.5a), which must predict the centred target y − μ_CPI as one joint
  OLS fit with an intercept (D-061). That joint design is the AR columns with
  the two Energy-minus-Core and Food-minus-Core spread columns, DU-006
  reparameterising A-4's component forecasts. `zero_graph=True` is Arm 5: h² is
  zero for every node and the R-GAT is skipped. `decoder_zero=True` holds g
  identically at zero, so the forecast is exactly `μ + linear_terms` — the joint
  OLS start — and `ModelOutput.g` is zeros; that is the A.7.1 head screen's
  mode, and `model.fold_fit.linear_prediction` computes the same value without
  a model. It raises `ValueError` for empty,
  repeated or negative `target_nodes`, a target node outside the panel, a
  `scale` of the wrong length, or `linear_terms` that are not `[batch]`.

### model/loss.py — Task 4.3.1

- `class TargetScale(NamedTuple)`: `mean` and `scale`, each `[K]` float32.
- `fit_target_scale(targets, fit_rows, mask=None) -> TargetScale`: per-target
  mean and population SD over `fit_rows` only, keeping finite values and,
  when given, `mask`. A target with no label gets mean 0 and scale 1; one
  whose labels do not spread (including a single label) keeps its observed
  mean with scale 1, unlike `fit_node_scaler`'s (0, 1) for features (D-037,
  D-062). A spread too small for float32 counts as none. `targets` is
  `[months]` or `[months, K]`. It raises `ValueError` for another rank, for
  empty, repeated, non-integer or out-of-range rows, or a mask that is not
  bool or has the wrong shape.
- `check_target_scale(scale, targets)`: raises `ValueError` unless there is
  one finite mean and one finite, positive scale per target. `STGNN` and
  `supervised_loss` both call it.
- `label_mask(y_mask, node_present, target_nodes) -> Tensor`: `[batch, K]`,
  a label counts only if it exists and its node is present at the origin
  (D-052). It raises `ValueError` for shapes that do not match, non-bool
  tensors, or a target node that is not an integer inside the panel.
- `masked_mse(pred, y, mask) -> Tensor`: `[K]` mean squared error per target
  over valid rows; a target with none gives 0. The square is taken outside
  the masking, so a NaN or inf in a masked label or prediction contributes
  exactly zero gradient (PR-19.4).
- `supervised_loss(pred, y, mask, scale, *, lam, n_aux) -> Tensor`:
  `(L_CPI + λ·(1/N)·Σ_j L_j/s²_j) / s²_CPI` with N = `n_aux`, which must
  equal K − 1 (A-11, PR-12.2, PR-12.3, D-062). The bracket is PR-12.2's
  registered objective, so λ is the preregistered λ; the division by s²_CPI
  only puts the loss in standardised units. λ = 0 or `n_aux` = 0 scores the CPI
  column alone, bit-identical to λ > 0 with every auxiliary label masked.
  It raises `ValueError` for a negative or non-finite λ, mismatched shapes,
  a non-bool mask, an invalid scale, or a wrong `n_aux`.

### model/training.py — Task 4.3.2

- `DROPOUT = 0.1`, `LEARNING_RATE = 3e-3`, `LINEAR_HEAD_LR_RATIO = 0.1`,
  `WEIGHT_DECAY = 1e-1`, `LINEAR_HEAD_WEIGHT_DECAY = 1e-2`, `EPOCHS = 20`:
  D-064's frozen starting values (the epoch budget as revised by D-066). Callers pass `DROPOUT` to both `RGATStack`
  and `MLPDecoder`; their own defaults stay 0.
- `param_groups(model, *, linear_heads=(), lr, linear_head_lr=None,
  weight_decay, linear_head_weight_decay) -> list[dict[str, object]]`: model
  weights at `weight_decay`, every bias at 0, and the listed linear heads'
  weights at the lower head decay. Every group carries its own lr; the head
  lr defaults to `lr · LINEAR_HEAD_LR_RATIO`, so the ordering holds however
  the optimizer is built. A bias is a parameter whose name ends in `bias`; a
  head must register its intercept under such a name. A head may be
  registered on the model; listed heads move to the head group, and every
  parameter appears exactly once. An unlisted head gets the model's decay and
  lr. It raises `ValueError` for a learning rate that is not finite and
  positive, a decay that is not finite and non-negative, a head lr or head
  decay not strictly below the model's (when heads are listed), or a head
  parameter listed twice (PR-10.2).
- `make_optimizer(model, *, linear_heads=(), lr, linear_head_lr=None, ...)
  -> torch.optim.AdamW`: AdamW (decoupled weight decay, not an L2 term in
  the loss) over `param_groups`, with the same arguments and checks.
- `class TrainingDivergence(FloatingPointError)`: a non-finite loss or
  gradient at a named `epoch`; `losses` are the finite epoch losses before
  that step. The last step is not applied.
- `fit_fixed_epochs(modules, step, optimizer, epochs=EPOCHS, *,
  checkpoints=(), on_checkpoint=None) -> list[float]`:
  puts `modules` in training mode, leaves them there, and runs exactly
  `epochs` full-batch updates of the loss `step()` returns, returning each
  epoch's training loss. It takes no validation data, so it cannot stop
  early (PR-3.8). `checkpoints` must be strictly ascending and, when given,
  end at `epochs`. After epoch `k` in that tuple the loop calls
  `on_checkpoint(k)` then puts every module back in train mode. Empty
  `checkpoints` is today's loop. It raises `ValueError` for an epoch count
  that is not a positive int, and `TrainingDivergence` (a
  `FloatingPointError`) for a non-finite loss or gradient, before the
  optimizer steps.

### model/run_specs.py — Task 6a.0.1

The out-of-sample run matrix: one `RunSpec` per (case, arm, horizon, fold,
seed). The module enumerates and counts; it fits nothing, reads no file,
creates no tensors and selects no device, so enumeration is identical on any
machine. It imports `tcn`, `training`, `ar_skip`, `seeding`, `timing` and
`pandas`, and reads tuning's approved values from `fold_fit`.

- `CASES = ("cpi_only", "forecast_all")`, `ARMS = ("arm1", ..., "arm5")` and
  `LAMBDA = 0.2`: `cpi_only` is λ = 0 and `forecast_all` is λ > 0 (PR-12.1),
  run on the same folds, graphs and seeds so the H2 contrast is paired.
  `LAMBDA` is the starting value for the forecast-all case (PR-11.1).
- `DF_FLOORS = (15, 20, 30)` (sorted from `fold_fit.APPROVED_DF_FLOORS`) and
  `DF_FLOOR = 30`: the residual-df floors a graph may be screened at (spec
  A.3), and the one the published graph used (3.1.2's `MIN_DF_RESID`).
- `APPROVED_WIDTHS`, `APPROVED_EPOCHS`, `APPROVED_LEARNING_RATES`,
  `APPROVED_DROPOUTS`, `APPROVED_LAMBDAS` and `APPROVED_HEADS`: `fold_fit`'s
  sets (spec A.7.1, A.10, A.11.1), re-exported, not copied.
- `VALIDATION_SEEDS = (0, 1, 2)`: the seeds validation fits (DU-007); the
  out-of-sample matrix fits all of `seeding.SEEDS`.
- `RunSpec`: a frozen, keyword-only, ordered dataclass with `horizon`,
  `fold_id`, `arm`, `case`, `seed`, `lam` and the defaulted `lr`, `hidden`,
  `dropout`, `epochs` (from `training` and `tcn`), then the AR head
  `short_lag_count`, `volatility_window` (from `ar_skip`, DU-005) and
  `df_floor` (`DF_FLOOR`), then `network="v1"`, `lags=None`,
  `weight_decay=WEIGHT_DECAY`, `rgat_layers=RGAT_LAYERS`, `screen="original"`
  at the end so a v1 spec's field order and defaults match today's. `"power"`
  is the only other screen. Instances order by horizon,
  fold, then arm, so each (horizon, fold, arm) input is built once per pass.
  Construction raises `ValueError` for an unknown case or arm, a horizon off
  the 1, 3, 6, 12 ladder, a `fold_id` that is not a non-negative int, a seed
  outside `0..2**32-1`, a `hidden`, `epochs`, `lr`, `dropout` or `lam` outside
  tuning's approved sets, so a spec is always one tuning could select, a `lam`
  that breaks the case rule (`cpi_only` needs exactly 0, `forecast_all` a
  value above 0), an `lr`, `dropout` or `lam` that is not a float, a
  `(short_lag_count, volatility_window)` pair outside `APPROVED_HEADS`,
  a short-lag count or volatility window outside `ar_skip`'s DU-005 bounds, or
  a `df_floor` not in `DF_FLOORS`. `hyperparameters` returns `{"lr", "hidden",
  "dropout", "lam", "epochs", "short_lag_count", "volatility_window", "df_floor"}`
  for v1; v2 adds `network`, `lags`, `weight_decay` and `rgat_layers`;
  `screen="power"` adds `"screen": "power"` and `"original"` stays out of the
  dict so v1/v2 `config_id`s are unchanged. `run_matrix` refuses a mix of
  screens and a mix of networks.
- `enumerate_runs(*, horizons, fold_ids, arms=("arm1",), seeds=SEEDS,
  cases=CASES, lam=LAMBDA, lr=..., hidden=..., dropout=..., epochs=...,
  short_lag_count=..., volatility_window=..., df_floor=DF_FLOOR) ->
  tuple[RunSpec, ...]`: the sorted product of cases, arms, horizons, folds and
  seeds. `cpi_only` always carries λ = 0. It raises `ValueError` if the
  product holds a duplicate fit, for example a repeated fold id.
- `budget_hours(n_fits, seconds_per_fit) -> float`: `n_fits * seconds_per_fit
  / 3600`, the arithmetic of PR-18.2's ledger. It is a conversion of a
  caller-supplied rate; the module holds no measured per-fit time.
- `forecasts_test_period(fold) -> bool`: true when the fold's last forecast month is on or after 2010-01
  (PR-3.9), so a fold that straddles the boundary counts as test. `fit_one` uses it.
- `test_fold_ids(folds) -> tuple[int, ...]`: the original `fold_id`s of the
  `FoldWindow`s whose whole forecast block lies in 2010-01 to 2025-12 (PR-3.9).
  Blocks that end before 2010-01 are skipped. It raises `ValueError` for a
  block that straddles 2010-01 or 2025-12, and for duplicate fold ids.
- The scored validation folds come from `timing.scoreable_validation_origins`
  (PR-3.14), which the notebook builds once as `t312_trim`; Task 6a.0.1's cell
  enumerates its `fold_ids`. This module keeps no second copy of the trim.

The notebook cell `6a-0-1-run` calls these functions on each horizon's own
folds (`t312_folds[h]` and `t312_trim[h]`), because the horizons do not share
validation ids. It defines `t6a_test_ids`, `T6A_FOLDS` (the test-fold count,
asserted equal across horizons), `t6a_matrix` (the Arm 1 test matrix, sorted),
`t6a_validation_matrix` (the unreduced Arm 1 validation candidates, sorted)
and `T6A_PR_18_1_FITS = 14_080`. It prints the test and validation counts and `budget_hours` at
20, 30, 60 and 120 seconds per fit. It executes no model.

### model/ar_skip.py — Task 4.2.4a

The CPI own-history AR term and the own-history skip for Option C,
`y_hat = a_h(x_AR) + g([h0_CPI || h2_CPI])`. The module is pure: it reads no
file, cannot materialize, calls no network, and imports only `numpy`, `pandas`,
`torch` plus `model.tensors`, `timing` and `experiment_contracts`.

- `AR_HORIZONS = (1, 3, 6, 12)`, `ANNUALISATION = 1200.0`,
  `LEVELS_REQUIRED = 13`, `CPI_NODE = "CPIAUCNS"`, and the three starting
  values with their declared bounds: `AR_WEIGHT_DECAY_SCALE = 0.1`,
  `N_SHORT_LAGS = 3`, `SD_WINDOW = 12`, `MIN_SHORT_LAGS`/`MAX_SHORT_LAGS =
  1`/`12` and `MIN_SD_WINDOW`/`MAX_SD_WINDOW = 2`/`12` (D-054, D-057, DU-005).
  The three starting values are tunable — eligible for the Phase 6a search,
  with inclusion set in that plan — and their defaults reproduce the
  pre-change behaviour bit-for-bit. The bounds are what keep the required
  history inside the thirteen levels `c12` already needs, so the
  complete-history training set does not move with them.
- `ar_feature_names(horizon, *, n_short_lags=3, sd_window=12)` /
  `FEATURE_NAMES_BY_HORIZON`: the column order — short lags `d0` … `d{n-1}`,
  then the horizon's cumulative terms (`c12` at h = 1; `c3, c12` at h = 3;
  `c6, c12` at h = 6 and h = 12, per A-4), then one volatility column named
  for its window (`sd12` by default), then `sin_1, cos_1, sin_2, cos_2`
  (D-054). Nine columns at h = 1 and ten otherwise **at the starting values**;
  the count follows `n_short_lags`. `FEATURE_NAMES_BY_HORIZON` holds the
  default order only. `parse_ar_feature_names(names, horizon)` returns the
  `(n_short_lags, sd_window)` a names tuple encodes, and refuses any order the
  builder could not have produced for that horizon; the row, design and head
  validators use it instead of comparing with the map.
- `build_ar_features(history, *, origin, horizon, lag_months, n_short_lags=3,
  sd_window=12) -> ArFeatureVector`: one row from the raw CPI levels already
  known at `origin`. Every inflation and volatility value is an annualised log
  percent; the volatility column is the sample SD (`ddof=1`) of the
  `sd_window` monthly log changes ending at the anchor, with no `sqrt(12)`. The
  Fourier terms are the existing helper's, evaluated at the **forecast
  origin's** calendar month. The anchor is the latest reference month at or
  before `origin_month − lag_months` that the history actually carries, so a
  late release moves the anchor back and a history carrying later months
  cannot leak one in (D-055). A missing, non-positive or non-finite level
  inside the required thirteen raises `ArSkipError` naming the origin and the
  missing months; nothing is filled, substituted or carried forward (D-056,
  DU-004). A `n_short_lags` or `sd_window` outside DU-005's bounds raises.
- `class ArOrigin`, `build_ar_matrix(origins, *, horizon, lag_months,
  n_short_lags=3, sd_window=12) -> ArFeatureMatrix`: the forecast-facing path.
  It has no exclusion path, so an incomplete window raises rather than
  producing a short row or a zero AR contribution (D-056).
- `build_ar_design(histories, *, fold, horizon, labels, label_known_at,
  lag_months, n_short_lags=3, sd_window=12) -> ArDesign`: the fold-local fit
  rows. Positions are the fold's training positions at or before
  `last_label_eligible_origin` — one purge, never two — intersected with
  complete own-history windows, finite labels and labels published no later
  than the fold's first test origin. Each dropped position is reported in
  `ArDesign.exclusions` with a reason (`no_history_for_origin`,
  `incomplete_cpi_history`, `label_unavailable`,
  `label_published_after_fold_start`,
  `after_last_label_eligible_origin`); the `FoldWindow` is never modified.
  `ArDesign.matrix`, `.labels`, `.positions`, `.exclusion_reasons()` and
  `.summary()` expose the result, and `ArDesign.lag_months` records the lag its rows
  were built with. Each row is an `ArDesignRow` (`position`,
  `origin`, `anchor`, `features`, `label`); each exclusion is an
  `ArExclusion` (`position`, `month`, `reason`, `detail`).
- `class ArHead(nn.Module)` / `fit_ar_head(design, *, device=None) ->
  (ArHead, ArFitReport)`: a linear layer with a bias whose width is derived
  from the feature names, initialised by unregularised least squares with an
  explicit intercept column in float64
  (`numpy.linalg.lstsq(..., rcond=None)`) and copied in under `no_grad` with
  `requires_grad=True` retained (D-058). `ArHead(horizon, *, n_short_lags=3,
  sd_window=12)` builds the head for a given order. A rank-deficient design
  takes NumPy's minimum-norm solution and is reported as rank deficient — the
  h = 3 design is rank deficient by one at the starting values, because `c3`
  is exactly the mean of `d0, d1, d2`; no usable row, a non-finite input or a
  non-finite fit raises. `ArFitReport` records the rows, parameters, rank,
  intercept, coefficients and residual sum of squares for the execution log.
- `skip_concat(h0, h2, origin=None)`: `[h0_j || h2_j]` for every node from two
  `[batch, time, nodes, hidden]` outputs — `[batch, time, nodes, 2H]`, or the
  origin step as `[batch, nodes, 2H]`. It is the one concatenation, and
  `STGNN` consumes it for the shared g (D-061, D-073). Nothing is pooled,
  detached, overwritten or dropped from the graph, and gradients reach both
  paths (D-059).
- `cpi_position(node_ids)`, `skip_features(h0, h2, *, node_ids, origin=None)`:
  the CPI node's position in the frozen node order, and the CPI slice of
  `skip_concat` — `[batch, time, 2H]`, or the origin step as `[batch, 2H]`.
- `compose_prediction(residual, ar)`: the additive sum, requiring identical
  `[batch]` shapes, dtype and device so `[batch] + [batch, 1]` cannot
  broadcast; a zero residual reproduces the AR prediction exactly (D-059).
- `ar_parameter_groups(ar_head, residual_parameters=(), *,
  residual_weight_decay, ar_decay_scale=0.1) -> tuple[ArParameterGroup, ...]`:
  three groups — `ar_weight` at `ar_decay_scale × residual_weight_decay`,
  `ar_bias` at `0`, and `residual` at the passed decay. The multiplier
  defaults to the documented starting value and is tunable (D-057, DU-005);
  the intercept stays exempt from weight decay by the standard ridge
  convention. Every trainable parameter appears exactly once; a duplicate, a
  frozen parameter, a negative/non-finite decay or a negative/non-finite scale
  raises. No optimiser, learning rate or search routine is chosen here.

Who selects the CPI history, and why the caller must: the builder cannot see
vintages, so the notebook caller selects the as-of history and keeps the
publication evidence beside it (`last_known_at <= origin`) — see the
`t424a_*` cells in the core notebook.

### model/decomposition.py — Task 4.2.5a

The pure spread feature builder: two columns, the trailing W-month change of
Energy minus Core and of Food minus Core, in the AR head's annualised
log-percent units. W is h at every horizon, 1, 3, 6 and 12, matching `d0`, `c3`,
`c6` and `c12`, each the cumulative h-month term the AR head already carries. A
row needs W + 1 levels per component, so thirteen at h = 12, the same reach the
AR head's own `c12` column has. Core, Food and Energy are `CPILFENS`,
`CPIUFDNS` and `CPIENGNS`, Route A inputs rather than nodes (A-4, DU-006).

- `spread_feature_names(horizon)` returns `(spread_energy_w{W},
  spread_food_w{W})` in that order. `spread_window`, `levels_required` and
  `matching_ar_term` give W, W + 1 and the AR column the window matches.
  `parse_spread_feature_names(names, horizon)` validates and recovers W.
- `build_spread_features(histories, *, origin, horizon, lag_months)` takes the
  three component histories known at the origin. The anchor is the latest
  reference month at or before `origin_month − lag_months` that all three
  carry, so a late release in one component moves the anchor back for all
  three rather than mixing months across a spread. A gap inside the window
  raises `DecompositionError`; nothing is filled. The result is a
  `SpreadFeatureVector` (`origin`, `horizon`, `window`, `cutoff`, `anchor`,
  `months`, `names`, `values`).
  `build_spread_matrix(origins, *, horizon, lag_months)` applies this to
  `SpreadOrigin` entries and has no exclusion path, so a test origin raises;
  it returns a `SpreadFeatureMatrix` (`horizon`, `window`, `names`,
  `positions`, `origins`, `anchors`, `values`).
- `build_joint_design(ar_design, component_histories, *, lag_months)`
  intersects an `ArDesign` with the spread rows the same origins can supply.
  A position with no component history, an incomplete window, or a component
  anchor differing from that row's AR anchor is dropped and recorded on
  `JointDesign.exclusions`. It raises when `lag_months` differs from
  `ar_design.lag_months`. The AR design is read, never modified;
  `ar_rows_dropped` is what the second head costs the fit. Each row is a
  `JointDesignRow` (`position`, `origin`, `anchor`, `ar_features`,
  `spread_features`, `label`); each exclusion is a `SpreadExclusion`
  (`position`, `month`, `reason`, `detail`), mirroring `ar_skip`'s pair.
  `JointDesign.lag_months` is the lag both history builders used, and the
  one `build_joint_test_rows` reads.
- `fit_joint_heads(design, *, target_mean, device=None)` returns an
  `ArHead`, a `DecompHead` and a `JointFitReport`. One float64 least squares
  on `[1 | AR columns | spread columns]` fits `y − target_mean`, and the
  solution is split by column: the intercept and the AR block into the
  `ArHead`, the two spread weights into the `DecompHead`. At step 0 the two
  heads sum to the joint OLS fit, so g = 0 nests the linear benchmark
  (D-061, the linear-head seam). `target_mean` is required and has no
  default. It moves the intercept alone, every slope being identical either
  way, and the caller must pass the fold's `TargetScale` mean because
  `STGNN.forward` adds that mean back to every prediction; a head fitted on
  raw labels would carry the level twice. `0.0` reproduces
  `ar_skip.fit_ar_head`'s raw-label convention and is correct only for a fit
  that never reaches the decoder. Rank deficiency takes NumPy's minimum-norm
  solution and is reported. A design whose matrix is narrower than its
  declared column names raises.
- `fit_fold_heads(design, targets, fit_mask) -> (ArHead, DecompHead,
  JointFitReport, TargetScale)` is what a fold's fit calls: the target scale
  and both heads on `design.positions`, with the scale's mean as `target_mean`
  (D-060, D-061, D-071). `targets` is `[months]` or `[months, K]`, CPI first;
  `fit_mask` is D-052's mask, shaped like it. The caller trains the model on
  the same rows. It raises if the design's labels are not target column 0, or
  if the mask would drop a joint row.
- `build_joint_test_rows(design, cpi_histories, component_histories, *, fold,
  labels, lag_months=None) -> JointTestRows` builds both heads' rows for every test origin, with
  the AR terms and lag `design` was built with. `lag_months` is optional and only
  checked: a value differing from `design.lag_months` raises. `JointTestRows` holds
  `positions`, `ar_matrix`, `spread_matrix` and `exclusions`. A gap raises at an
  origin with a finite label, and is recorded as a `SpreadExclusion` where
  there is no label either (D-056, DU-004, D-072); differing anchors raise when both
  feature builders succeed; an absent history or a design with rows outside
  `fold.train_positions` always raises.
  Forecast one value per entry of `positions`.
- `class DecompHead(nn.Module)`: `nn.Linear(2, 1, bias=False)`. The AR head
  owns the single intercept, and `model.training.param_groups` classifies a
  parameter as a bias by name, so a head with no `bias` parameter decays
  wholly in the linear-head group, at the same decay as the AR head's weight
  (D-057, AR weight decay). Pass both heads:
  `make_optimizer(model, linear_heads=(ar_head, decomp_head))`.
  `linear_terms(ar_head, decomp_head, x_ar, x_spread)` is the `[batch]` seam
  value `STGNN` takes for target 0.
- `recombination_diagnostic(component_changes, headline_changes, *, horizon,
  headline_coefficient, food_coefficient, energy_coefficient)` is report only
  (D-069, PR-3.12). It runs the no-intercept OLS of headline's W-month change
  on the three components' and inverts DU-006's reparameterisation into
  implied Core, Food and Energy weights. It returns a
  `RecombinationDiagnostic`: the fit (`horizon`, `window`, `n_rows`, `rank`,
  `rank_deficient`, `residual_sum_of_squares`), the three blend coefficients
  (`alpha`, `beta`, `gamma`), the coefficients it was given
  (`headline_coefficient`, `food_coefficient`, `energy_coefficient`) and the
  implied weights (`core_weight`, `food_weight`, `energy_weight`). Nothing
  asserts the numbers and nothing downstream reads them.
- The three components carry no `publication_lag_months` in
  `frozen_series_config_v1.json`; L_s = 1 is CPIAUCNS's frozen lag, and the
  release-date equality it rests on is asserted in
  `tests/shared/test_model_decomposition.py` and in the notebook (D-068).
  Core and Energy have no ALFRED vintage before 1996-12-12, so origins before
  it read DU-001's oldest-vintage proxy; Food is contemporaneous throughout.
  The proxy and the early exclusions both end inside the development sample.

### model/device.py — Task 6a.2.1 (GPU port), Task 8

The one device path `walkforward.fit_one` and `fold_fit.fit_one_fold` share
(D-080). It sits below both: `walkforward` imports `fold_fit` through
`run_specs`, so `fold_fit` cannot import `walkforward`. Everything here is
re-exported from `walkforward`, which keeps the notebook's imports unchanged;
`cuda_preflight` stays in `walkforward`, because it spawns workers with that
module's `_map_spawned`.

- `DEVICES`, `CUBLAS_CONFIGS`, `check_device`, `require_cuda_ready`,
  `device_class`, `cuda_determinism`: as described under `model/walkforward.py`.
- `start_fit(device) -> torch.device`: checks the device; for `"cuda"` it calls
  `require_cuda_ready` and `torch.cuda.reset_peak_memory_stats()`.
- `require_on_gpu(device, modules) -> None`: for `"cuda"`, raises
  `RuntimeError` ("not on the GPU") if any parameter is off the GPU. Called
  right after the move, so a stuck module fails with this message and not with
  a device-mismatch error from the first forward pass.
- `finish_fit(device, modules) -> int`: 0 for `"cpu"`; for `"cuda"` it calls
  `require_on_gpu`, synchronizes, and returns `max_memory_allocated()`, which
  must be positive.

### model/walkforward.py — Tasks 6a.0.1, 6a.2.1, 6a.2.2, 6a.2.6

The run matrix, the out-of-sample fit loop, the λ contrast and seed
ensembling. One fit per (case, arm, horizon, fold, seed). The 2.2.2 harness in
`tests/shared/_walkforward.py` drives mocks per origin; this module fits the
real model per fold. Bit-identical refits (PR-19.6) also need
`torch.use_deterministic_algorithms(True)` and one thread, which the caller
sets, because they are process state; `fit_one` raises `RuntimeError` when
either is missing or when determinism is set to `warn_only`.

- `CASES = ("cpi_only", "forecast_all")`, `ARMS = ("arm1", …, "arm5")`,
  `LAMBDA = 0.2` (PR-11.1's starting λ), `ZERO_GRAPH_ARM = "arm5"`,
  `MODEL_ID = "stgnn"`, `DEVICES = ("cpu", "cuda")`,
  `CUBLAS_CONFIGS = (":4096:8", ":16:8")`.
- `check_device(device) -> None`: raises `ValueError` unless `device` is
  `"cpu"` or `"cuda"` (so `"cuda:0"` and `"CUDA"` are refused).
- `require_cuda_ready() -> None`: raises `RuntimeError` unless CUDA is
  available, `CUBLAS_WORKSPACE_CONFIG` is one of `CUBLAS_CONFIGS`, TF32 is off
  for matmul and cuDNN, and `cudnn.benchmark` is off (D-080).
- `cuda_determinism(device)`: a context manager. For `"cuda"` it sets
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `PYTORCH_NVML_BASED_CUDA_CHECK=1`, turns
  TF32 and `cudnn.benchmark` off and `cudnn.deterministic` on, calls
  `require_cuda_ready`, and puts every setting back on exit (the float32
  matmul precision is saved and restored as such, because `allow_tf32` would
  round `"medium"` up to `"high"`); for `"cpu"` it does
  nothing. Use it before starting workers: spawned workers inherit its
  environment and copy its flags.
- `cuda_preflight(device) -> None`: for `"cuda"`, runs one real kernel
  (`torch.ones(2, device="cuda").sum()`) in two spawned workers (the
  top-level `_cuda_probe`, D-083), before any other stage, and raises `RuntimeError` naming the
  worker failure or a wrong sum (a worker that could not start, a `WorkerSetupError`, is
  reported as a failed start, not as a failed kernel); a no-op for `"cpu"`. `is_initialized` sees
  only torch's own lazy init and `require_cuda_ready` shows only that NVML
  counts a GPU, so neither shows that a worker can run a kernel.
- `cuda_device_class(gpu_name) -> dict[str, str | None]`: builds the CUDA
  device-class dictionary (`device`, `gpu_name`, `cuda`, `torch`, `driver`) for
  a known `gpu_name` without initialising CUDA, shared by `device_class("cuda")`
  and `tuning.job_records.device_class_string("cuda")`.
- `device_class(device) -> dict[str, str | None]`: what a fit ran on, recorded
  with every fit and never hashed. CPU gives `device` and `torch`; CUDA calls
  `cuda_device_class(torch.cuda.get_device_name(0))`, adding `gpu_name`,
  `cuda` (`torch.version.cuda`) and `driver` (NVML through `pynvml` when
  importable, else `nvidia-smi`, else `None`). A CUDA class initialises CUDA in
  the calling process, so `fit_one` takes it in its own worker.
- `device_timing(results, device, *, wall_seconds) -> dict`: the device fields
  of a timing record. It raises `RuntimeError` unless every result ran on
  `device` in one device class and, for `"cuda"`, recorded positive
  `peak_device_bytes` (an empty CUDA run is refused). It returns `device`,
  `device_class` and `gpu_hours`: `wall_seconds / 3600` for CUDA, 0 for CPU.
  `wall_seconds` is the run's own wall clock for the fit stage, which is the
  rented-GPU basis for PR-18.2 and PR-18.4; summing the fits' `wall_seconds`
  would count k workers sharing a GPU k times. CUDA adds
  `peak_device_mib_max`. It reads the class from the fits, so the parent never
  initialises CUDA.
- `RunSpec(*, horizon, fold_id, arm, case, seed, lam, lr=LEARNING_RATE,
  hidden=HIDDEN_WIDTH, dropout=DROPOUT, epochs=EPOCHS, short_lag_count=N_SHORT_LAGS,
  volatility_window=SD_WINDOW, df_floor=DF_FLOOR)`: one fit, frozen and
  ordered by horizon, fold, then arm, so each (horizon, fold, arm) input is
  built once per pass. It raises `ValueError` unless `cpi_only` carries
  λ = 0 and `forecast_all` a finite λ > 0 (PR-12.1), the arm is one of
  `ARMS`, the horizon is on the ladder, the fold id and seed are
  non-negative ints, the width, epochs, lr, dropout and λ are in tuning's
  approved sets (`fold_fit.APPROVED_*`, the three rates as floats), the AR
  head is an approved pair within
  DU-005's bounds and the floor is one of `DF_FLOORS`. `hyperparameters`
  returns `{lr, hidden, dropout, lam, epochs, short_lag_count,
  volatility_window, df_floor}`.
- `enumerate_runs(*, horizons, fold_ids, arms=("arm1",), seeds=SEEDS,
  cases=CASES, lam=LAMBDA, lr, hidden, dropout, epochs, short_lag_count,
  volatility_window, df_floor) -> tuple[RunSpec,
  ...]`:
  every combination, sorted and unique, both cases on the same (arm, h, fold,
  seed), so the H2 contrast is paired by construction.
- `budget_hours(n_fits, seconds_per_fit) -> float`: PR-18.2's ledger.
- `FoldInputs(fold, horizon, arm, node_ids, train, test, target_nodes,
  scale, edge_index, edge_type, make_head=None, head_train=None,
  head_test=None, test_exclusions=(), head_report=None, df_floor=DF_FLOOR)`: what one (horizon,
  fold, arm) fit reads. `train` and `test` are full-batch `Sample`s with
  labels `[B, K]`, CPI first. `test_exclusions` are the `SpreadExclusion`s
  for test origins that are declared and not forecast; `head_report` is the
  joint OLS fit's `JointFitReport` (D-058), `None` when no joint head was
  fitted. `df_floor` is the caller's statement of the residual-df floor the
  graph was screened at; it must be one of `DF_FLOORS` and is part of
  `inputs_digest`, but nothing checks the edges against it.
  It raises `ValueError` when a training sample is not at one of the
  fold's training positions or its label reaches past
  `last_label_eligible_origin` into the purge gap (PR-3.4), when the test
  samples and exclusions do not partition the fold's test block, or when the
  head factory and its features are not given together. `make_head` is a
  factory, so a head trained in one fit never starts the next; it maps a row
  of head features to the centred CPI term (D-061).
- `build_fold_inputs(fold, horizon, panels, targets, target_nodes,
  edge_index, edge_type, *, arm="arm1", make_head=None, head_features=None,
  train_positions=None, test_positions=None, test_exclusions=(), scale=None)
  -> FoldInputs`: by default every label-eligible training origin and every
  test origin, each from its own as-of panel (D-044), with the lookback set
  by the horizon's receptive field. `train_positions` selects a nonempty,
  ordered subset of the training origins; `test_positions` and
  `test_exclusions` must partition the fold's test block, and an exclusion
  may not name an origin whose CPI label is finite. The target scale is
  fitted on the training labels D-052's mask admits; a `scale` passed in
  must equal it and is never an override.
- `build_joint_fold_inputs(fold, horizon, panels, targets, target_nodes,
  edge_index, edge_type, *, design, test_rows, arm="arm1", df_floor=DF_FLOOR) -> FoldInputs`:
  fold inputs on a `JointDesign`'s rows, forecasting `test_rows.positions`
  and recording `test_rows.exclusions`. One `fit_fold_heads` call on D-052's
  mask supplies the target scale and both heads; `make_head` deep-copies the
  fitted template, so no fit starts from another's trained weights, and
  `head_report` carries the fit's rank record (rank deficiency is reported,
  not refused). It raises `ValueError` when the design was built for another
  horizon, when the test rows lack the design's columns, or when they do not
  have one row per forecast position. It cannot detect test rows built for
  another horizon or lag of the same width, or shuffled rows.
- `build_joint_fold_inputs_from_histories(fold, horizon, panels,
  target_frames, target_nodes, edge_index, edge_type, *, cpi_histories,
  component_histories, lag_months, arm="arm1", n_short_lags=N_SHORT_LAGS,
  sd_window=SD_WINDOW, df_floor=DF_FLOOR, auxiliary=None) -> FoldInputs`: builds the AR
  design, the joint design and the test rows from one `horizon` and
  `lag_months`, with labels and publication dates from
  `target_frames[horizon]` (`target_value`, `target_known_at`), then calls
  `build_joint_fold_inputs`. `n_short_lags` and `sd_window` set the AR head's
  columns and `df_floor` is recorded on the inputs. A horizon with no target frame raises.
  `auxiliary` is an `AuxiliaryLabels` table: column 0 of the targets stays the
  CPI from `target_frames[horizon]` (so an all-masked table fits bit-identically
  to none, D-062) and columns 1.. are `auxiliary.labels[:, 1:]`, NaN cells
  unscored. It raises `ValueError` when the table is for another horizon, has
  another row count, names a different node set or order than the panel nodes at
  `target_nodes`, or disagrees with the CPI target in column 0 where both are
  finite (a table shifted by a month).
- `inputs_digest(inputs, *, initial_head_state=None) -> str`: SHA-256 over
  everything a fit reads from its inputs: the samples, target scale, graph,
  target nodes, node order, head features, the test exclusions, the df floor, whether a
  head is set and the head's initial state dict. Inputs with a head factory
  require `initial_head_state`; inputs without one refuse it. Hashing never
  calls the factory.
- `build_model(spec, inputs) -> STGNN`: a fresh encoder, R-GAT, decoder and
  ST-GNN at the spec's width and dropout; `zero_graph` under Arm 5.
- `FitResult`: the spec, one `Forecast` per test origin (`model_id
  "stgnn"`), the per-epoch training losses, `h0`, `attention` and
  `embeddings` at the origin step (D-061; `()` under Arm 5), the graph's
  `edge_index` and `edge_type`, `node_ids`, the `inputs_digest`, the
  `SeedRecord`, the wall time, `device` (default `"cpu"`) and
  `peak_device_bytes` (default 0; the CUDA peak allocation of a `cuda` fit),
  `device_class` (what the fit ran on, from `device_class`; `None` only on a
  hand-built result, which `write_fit` refuses),
  the `test_exclusions` (declared test origins
  with no forecast) and the `head_report` copied from the inputs (not part of
  the digest).
- `fit_one(spec, inputs, *, device="cpu", freeze_digest=None) -> FitResult`: seeds Python,
  NumPy and torch with the spec's seed, builds a fresh model and head on the
  CPU, moves them and per-fit copies of the samples, graph, head features and
  target scale to `device` (`inputs` stay on the CPU), trains
  with `make_optimizer` and `fit_fixed_epochs` on the masked loss at the
  spec's λ, then forecasts the test origins in eval mode. It takes no
  validation data (PR-3.8), trains for `spec.epochs`, and raises
  `ValueError` when the spec's horizon, fold, arm or `df_floor` differs from
  the inputs', when the `ArHead` found anywhere inside the inputs' head (alone,
  in a joint head, or in any wrapper) was built for another horizon or has a
  short-lag count or volatility window other than the spec's, when the head holds more than one `ArHead`, when the
  spec asks for a non-default head and the inputs' head holds none, or when `device` is not in `DEVICES`. It also raises `ValueError` when the fold
  forecasts 2010-01 or later and `freeze_digest` is not a lowercase SHA-256 hex digest (`None`
  included): a test-period fit needs a verified freeze (PR-3.12, D-087), and
  `tuning.oos.run_frozen_matrix` passes the record's digest. `h0`, attention and embeddings come
  back as CPU copies. A `cuda` fit first calls `require_cuda_ready`, checks
  that the model and head parameters are on the GPU, synchronises before it
  stops the clock and raises `RuntimeError` unless the peak allocation
  (`max_memory_allocated`) is positive (D-080).
- `batches_for_shared_inputs(specs) -> tuple[tuple[RunSpec, ...], ...]`: splits
  specs that cannot share one `run_matrix` inputs object. A group is one
  `(df_floor, short_lag_count, volatility_window)`, in the original order.
  Two cases at one horizon that freeze different floors or AR heads come back
  as separate batches; one shared floor and head stays one batch.
- `run_matrix(specs, inputs_for, *, on_result=None, workers=1, device="cpu",
  freeze_digest=None, group_timeout=GROUP_TIMEOUT_SECONDS) ->
  tuple[FitResult, ...]`: fits every spec in order, calling
  `inputs_for((horizon, fold_id, arm))` once per consecutive run of that key
  and `on_result` after each fit. Each such group is fitted on one inputs
  object, so both cases of an H2 pair read the same inputs. `workers > 1`
  fits the groups in worker processes; the results are bit-identical to
  `workers=1` and arrive in spec order. `device` and `freeze_digest` go to every `fit_one`. On
  the CPU the workers are forked through `map_forked` and `inputs_for` runs in
  them. On CUDA with `workers > 1` (or `workers == 1` when `ABACUS_WORKER_GPUS` or
  `ABACUS_MPS_PIPE_PREFIX` is set) they are spawned (D-083): `inputs_for` stays in the parent
  (so it may be a closure), which builds each group's `FoldInputs` as the
  workers take them, with at most `2 * workers` groups in flight, sends them
  to the top-level `_fit_group_spawned` as plain pickle bytes, and prints
  `run_matrix inputs_for groups=G seconds=S`, its total time in `inputs_for`.
  Each spawned worker starts by setting the parent's deterministic-algorithms
  (and `warn_only`), thread count, float32 matmul precision, TF32 and cuDNN
  flags, and raises `RuntimeError` if any of them, or `CUBLAS_WORKSPACE_CONFIG`,
  `PYTORCH_NVML_BASED_CUDA_CHECK` or `PYTHONHASHSEED` (`SPAWN_ENV`), differs
  from the parent's. The spawn path raises `RuntimeError` before starting any
  worker when `__main__` is a script spawn would re-run in every worker
  (`python file.py`, as `verify-local.sh` runs the export); a kernel,
  `python -c` and `python -m pkg` (a package's `__main__`) are accepted; `python -m some_module`
  is refused like a script. When `ABACUS_WORKER_GPUS` (comma-separated GPU ids) is set,
  if `CUDA_VISIBLE_DEVICES` is also set in the parent every id must appear in it (else
  `ValueError` before spawning); spawned workers receive ids round-robin in the pool initializer and set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES`
  (`0` together with `CUDA_MPS_PIPE_DIRECTORY=<prefix><id>` when `ABACUS_MPS_PIPE_PREFIX` or an
  MPS pipe is set, because per-GPU MPS daemons remap their GPU to client ordinal `0`; physical `<id>`
  without MPS) before any
  CUDA call, refusing a mismatched pipe directory as `WorkerSetupError`, keeping physical `<id>`
  for record metadata and error messages, verifying torch's actual device-0 UUID against
  `nvidia-smi -i <id>` under MPS (raising `WorkerSetupError` on mismatch, storing canonical
  `GPU-<lowercase>` form in both paths, and falling back to `nvidia-smi` only when torch returns no UUID), and logging
  `worker <pid> gpu <id> uuid <uuid>` once to stderr when CUDA is available; leaving the env unset
  preserves single-visibility behaviour. `_map_spawned` also accepts an optional `shared` object
  pickled once into the initializer and read by workers through `_spawned_shared()`. On
  `BrokenProcessPool` or a worker error matching the CUDA/NVML-unavailable family, `_map_spawned`
  probes CUDA across every target GPU id in fresh spawned processes (each probe sets
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` and logs one stderr line on failure); if all probes succeed, it logs one line to stderr,
  rebuilds the pool at most once with the same initializer arguments (refilled GPU queue and same
  `shared` payload), and resubmits only unyielded items in order (if a probe fails, the re-raised
  error includes `probe failed on GPU <id>`; a second such failure or any
  non-infra exception re-raises immediately). A spawned group that runs over `group_timeout` seconds
  (`GROUP_TIMEOUT_SECONDS`, 3600: a group is about 10 s on a GPU and 80 s on a CPU) stops the
  run with a `RuntimeError` naming the horizon, fold and arm, as does a dead pool. An error, a
  failing `on_result` or `inputs_for`, or closing the iterator cancels the queued groups and
  terminates the workers; a worker also exits when its parent dies. A worker's exception
  re-raises as itself, or as a `WorkerError` with its type name, message and traceback when it
  cannot round-trip through pickle. A `_start_method="spawn"` keyword takes the spawn path on
  the CPU, for tests.
- `WorkerError(RuntimeError)`: a worker's exception that could not be re-raised as itself.
  `WorkerSetupError(RuntimeError)`: a spawned worker whose settings differ from the parent's.
- `map_forked(fn, items, workers, *, device="cpu") -> Iterator`: `fn(item)` for every item,
  in order; with `workers > 1` in a fork-context process pool, so `fn` may be
  a closure and reaches the workers by inheritance rather than by pickling,
  and the notebook export is not re-run in each worker. Items and results are
  pickled as plain bytes, never through `/dev/shm` (64 MB under Docker by
  default). Workers inherit the caller's torch settings except the thread count, which is 1 (a
  child that inherited a started OpenMP team would hang in its first threaded op). Exceptions
  arrive as in `run_matrix`; an error or closing the iterator terminates the workers. It freezes the
  garbage collector while the pool runs so the workers do not copy every
  inherited object, and raises `ValueError` unless `workers` is a positive
  integer and `device` is in `DEVICES`. With `device="cuda"` and `workers > 1`
  it raises `RuntimeError` before forking: once the parent has run any CPU
  backward, the autograd engine has queried CUDA, a forked child cannot
  initialise it, and torch does not report it (D-083).
- `EnsembleForecast` and `ensemble(results, *, seeds=SEEDS) ->
  tuple[EnsembleForecast, ...]`: the mean of the seeds' forecasts at each (case, arm, horizon, fold,
  origin), with the per-seed values, their population SD (`ddof = 0`) and
  their range (PR-15.4). It raises `ValueError`, naming the seed, when a group
  lacks one of `seeds`, holds a seed outside them, or holds a seed twice, and
  when `seeds` itself repeats one (PR-15.6). It also raises when a group's seeds
  were fit with different `hyperparameters`, so a tuned head or floor is never
  averaged with another configuration. It returns
  forecasts, not errors; scoring is 6b's.

### model/graph_parallel.py — Tasks 3.1.2, 3.4.1 (D-082)

The Arm 1 Granger graphs are built in forked worker processes. This module is the
machinery; the notebook's cells 3.1.2, 3.4.1 and `inv911-run` call it, and
`EDGES_DIGEST` is asserted unchanged. Every regression, every fixed-b reference
and every BH pass still runs whole in one process; the fan-out only changes which
process does it and in what order the results arrive (always input order).
`EdgeSet` cannot be pickled, so workers return tables, frames and plain data and
the parent builds every `EdgeSet`. It lives under `model/` because that keeps the
`data/derived-v5` manifests valid (`code_digest` globs top-level `*.py` only), the
mypy and docs gates cover it, and the notebook's import guard admits it by name.

- `usable_cpus(cgroup_dir="/sys/fs/cgroup") -> int`: the affinity mask (else
  `os.cpu_count()`), lowered to a cgroup `cpu.max` quota when that is smaller.
- `graph_workers(environ=None, meminfo="/proc/meminfo", cgroup_dir=...) -> int`:
  `ABACUS_GRAPH_WORKERS` (a positive integer, else `ValueError`), default
  `max(1, usable_cpus() - 1)`, then capped by memory: the smaller of `MemAvailable`
  and the container's remaining `memory.max - memory.current`, minus `HEADROOM_BYTES`
  (4 GiB), over `GRAPH_TASK_PEAK_BYTES` (private growth of one worker, not RSS). A
  cap is printed (`graph_workers capped N->M by RAM`), never silent; the result is
  never below 1. An unreadable `/proc/meminfo` means no cap.
- `fit_workers(environ=None, meminfo="/proc/meminfo", cgroup_dir=...) -> int`: the 6a.EXE
  worker count. `ABACUS_6A_WORKERS` (a positive integer, else `ValueError`), default
  `min(6, usable_cpus())`, capped by memory as `graph_workers` is, at `FIT_WORKER_BYTES` (2 GiB,
  an estimate) a worker; the cap is printed (`fit_workers capped N->M by RAM`).
- `assert_single_thread() -> None`: raises `AssertionError` unless every
  `threadpool_info()` pool reports one thread (G1).
- `parallel_map(fn, items, workers) -> list`: `fn` over `items` in input order,
  through `walkforward.map_forked` (fork; results as plain pickle). Each call runs
  under `threadpool_limits(1)` and `assert_single_thread()`. A worker's exception
  re-raises in the parent at that item, in input order (G3).
- `KeyRecorder`: a discovery `ref_cache` that claims every key and records the
  `(n, L)` pairs it is asked for (as plain ints) in `.keys`.
- `FrozenRefs(dict)`: the read-only fixed-b map (G2). Membership is always true, so
  a miss goes to `__missing__` and raises `KeyError("fixed-b key (n, L) not
  precomputed")` before anything is computed; `__setitem__` raises the same.
- `build_fixedb_refs(keys, reference_fn, workers, existing, verify=()) -> FrozenRefs`:
  `existing` plus every missing key, built in workers (largest `n * (L + 1)`
  first) and stored in sorted key order. Keys in `verify` must be in `existing`;
  they are rebuilt in workers and compared with `np.array_equal`, else
  `STOP-312-FIXEDB`.
- `fixedb_digest(refs) -> str`, `tables_digest(results) -> str`: SHA-256
  diagnostics (G4), printed and never pinned. The first hashes the sorted keys and
  each reference's bytes. The second hashes every column of every Granger table in
  key then row order, numbers by `float.hex`; it raises `ValueError` for a table
  whose columns are not `TABLE_COLUMNS`. Pass 1 and pass 2 of one run must match
  on it (a check stricter than D-031's, which compares edges only).
- `environment_record() -> dict`: Python, NumPy, SciPy, statsmodels and pandas
  versions, the machine, the thread environment variables, `cpu.max`, the usable
  CPU count and every thread pool's `internal_api`, `architecture`, `version`,
  `filepath` and `num_threads` (G6).
- `pass2_plan(n_folds, workers) -> (fold_ids, workers)`: D-031's second build runs
  the folds reversed at `max(1, workers // 2)` workers (G5).
- `graph_wall(stage, started) -> float`: prints `graph_wall stage=... seconds=...`
  and returns the clock for the next stage.
- Constants: `CGROUP_DIR`, `HEADROOM_BYTES`, `GRAPH_TASK_PEAK_BYTES`, `THREAD_ENV`,
  `TABLE_COLUMNS`.

Tests: `tests/shared/test_model_graph_parallel.py`. Its notebook class runs the
notebook's own definitions on a six-node synthetic economy with workers 1 and 3
and requires identical tables, edges and digests, and equality with the original
serial loop over a plain dict.

### model/wild_bootstrap.py — Task 3.1.2 (N2, DU-003)

The Arm 1 Granger primary p-value at h = 1. `abacus_core.arm1_graph.run_granger_family`
(imported by the notebook and `abacus_core.phase3_build`) and the notebook's
`synthetic_pair_pvalues` call it when `primary_reference(h)` is `"wild_hc3"`,
and `tuning.graph` passes it into the namespace it builds from `arm1_graph.py`.
It reads no file and holds no state.

- `wild_hc3_pvalue(y, design, cause_cols, key) -> tuple[float, float]`: the HC3
  Wald statistic on the `cause_cols` block divided by its length, and a restricted
  wild-bootstrap p-value. Residuals come from the fit without the cause block and
  are flipped by Rademacher weights; the p-value is `(1 + hits) / (draws + 1)`
  over `WILD_B` = 1,999 draws, extended on the same stream to `WILD_B_EXTENDED` =
  19,999 when it is below `WILD_EXTEND_BELOW` = 0.05.
- `wild_seed(key) -> int`: the first 8 bytes, little-endian, of the SHA-256 of
  `f"{WILD_SEED_BASE}|{key}"` (`WILD_SEED_BASE` = 20261120). `arm1_graph.run_granger_family`
  keys a real pair as `fold|h|cause|effect` and the notebook's
  `synthetic_pair_pvalues` keys a synthetic pair by a hash of its data,
  so a pair's p-value does not depend on worker order (D-082).
- `by_floor_limited(m, alpha) -> bool`: true when BY's first step over `m` tests,
  `alpha / (m * H_m)`, is below the 1/20,000 p-value floor; false for `m` < 1.
  The notebook prints how many h = 1 families it holds for (`t313_by_floor_limited`),
  since their BY count reflects the draw count (DU-003).
- `DEPENDENT_WILD_SEED_BASE = 20261203`: the seed namespace for the h > 1
  dependent wild bootstrap (DU-015). Distinct from `WILD_SEED_BASE`.
- `dependent_wild_seed(key) -> int`: SHA-256 of `f"{DEPENDENT_WILD_SEED_BASE}|{key}"`,
  first 8 bytes little-endian.
- `hac_bandwidth(horizon) -> int`: `max(h − 1, 4)`, the pinned `nw_bandwidth` rule.
- `bartlett_hac_wald(y, design, cause_cols, bandwidth) -> tuple[float, float]`:
  the Bartlett HAC Wald of the cause block matching the pinned `hac_wald_numpy`
  (`n / (n − k)` meat correction). Returns `(stat, wald)` with `stat` the Wald
  divided by the restriction count. Written here because `wild_bootstrap.py`
  cannot import the notebook helper.
- `dependent_multipliers(n, horizon, rng) -> ndarray`: Shao (2010) Gaussian
  multipliers `W_t = h^{-1/2} · Σ_{j=0}^{h-1} ε_{t+j}`, so
  `Cov(W_t, W_s) = max(0, 1 − |t − s| / h)`.
- `dependent_wild_hac_pvalue(y, design, cause_cols, key, *, horizon, draws=None,
  extend=True) -> tuple[float, float]`: the h > 1 power-screen primary p-value.
  Restricted residuals, dependent multipliers of bandwidth `h`, B = 1,999
  extended on the same stream to 19,999 when p < 0.05. `draws` and `extend` are
  test-only. The function is written from the DU-015 specification; it is not
  #224's uncommitted script. `wild_hc3_pvalue` is unchanged.

### model/artefacts.py — Task 6a.2.5

Per-fit artefacts for interpretability (7.2) and run identity (Invariant 7),
one directory per fit. Every file is written atomically and fsynced, the
directory is fsynced after the payload renames and again after the
manifest, and the manifest goes last: a directory without one is an
unfinished fit and is rewritten, a directory with one is never overwritten. Nothing is written
outside the caller's root.

- `panel_model_id(network, arm, screen="original") -> str`: the panel
  `model_id` for the `(network, arm, screen)` triple (DU-020, DU-021). v1
  original returns `ARM_MODEL_IDS[arm]` (`stgnn`, `stgnn-arm4`, `stgnn-arm5`).
  v2 original returns `stgnn-v2`, `stgnn-v2-arm4`, `stgnn-v2-arm5`. Power
  returns `stgnn-v1_1` / `stgnn-v1_1-arm4` / `stgnn-v1_1-arm5` and
  `stgnn-v2_1` / `stgnn-v2_1-arm4` / `stgnn-v2_1-arm5`. Anything else raises.
  `ARM_MODEL_IDS` is not edited.

- `MANIFEST = "manifest.json"`, `FORECASTS = "forecasts.json"`,
  `OUTPUTS = "outputs.npz"`: the three files in a fit's directory.
- `artefact_dir(root, spec) -> Path`:
  `root/<case>/<arm>/hNN/foldNNN/seedN`.
- `prereg_digest(project_root) -> str`: the SHA-256 of
  `docs/preregistration.md` as checked out, the `prereg_hash` the notebook
  passes to `write_fit`. `ExperimentRun` refuses any other digest while
  `FROZEN_PREREG_HASH` is set, so a fit written off the frozen
  pre-registration raises before anything is written.
- `PersistedFit(manifest, record, arrays)`: the `ExperimentRun`, the parsed
  `forecasts.json` and the arrays of `outputs.npz`.
- `write_fit(result, root, *, code_commit, prereg_hash, freeze_digest,
  run_id=None) -> Path`: writes `outputs.npz` (`h0`, `edge_index`, `edge_type`, and
  `attention_0`, `attention_1`, `embedding_1`, `embedding_2` at the origin
  step, none of the last four under Arm 5), `forecasts.json` (origin, target
  date and value per retained test origin, `exclusions` (the fit's declared
  test exclusions, each with `position`, `month`, `reason` and `detail`; a
  forecast is never written for one), losses, node order, wall seconds,
  `graph_outputs` as `"origin_step"` or `"none"`, and an `identity` of case,
  arm, horizon, fold, seed, `inputs_digest`, `device` and `freeze_digest`) and a `device_class`
  (outside every hash), then the
  `run_manifest.write_manifest` document. Its `config_hash` is
  `config_digest` over the spec's hyperparameters (epochs included) plus
  case, arm, horizon, fold, the fit's `inputs_digest`, its `device` and its `freeze_digest`, so the
  identity changes with the spec, the device, the data, graph or head the fit
  read, or the tuning freeze it ran under. `freeze_digest` is required and keyword-only: a fit
  outside any freeze passes `None`, written as `null`. The manifest's `gpu_hours` is that fit's wall time over 3600 for a
  `cuda` fit and 0 for a CPU one: device-hours of one fit, which overstates
  rented hours when workers share a GPU, so the budget basis is the run-level
  `gpu_hours` in `timing.json`. The first fit written to a root pins its
  device class in `device_class.json` and a later fit from another class
  raises `ValueError` before anything is written (one root is one device
  class, D-080); a result with no device class that names its device is refused
  the same way. A fit written before `device` joined the identity raises
  `ValueError` on `read_fit` saying the field is missing and the fit must be
  refit; so does a record with no `device_class` matching the identity. The
  payload files carry no hash of their own; the manifest's tamper check
  covers the manifest. It raises `FileExistsError` when the directory
  already holds a manifest. It raises `ValueError`, before
  writing anything, for a test exclusion whose reason or detail is not a string, or a
  `freeze_digest` that is neither `None` nor a lowercase SHA-256 hex digest.
- `read_fit(path, *, freeze_digest) -> PersistedFit`: reads one directory; `read_manifest`
  verifies the manifest's document and identity hashes, and `read_fit`
  recomputes `config_hash` from the hyperparameters and `forecasts.json`'s
  identity and checks that identity against the directory path and the
  manifest's arm and seed (the path is resolved first, so a relative or
  linked path works), raising `ValueError` on a missing identity or any
  mismatch, so a fit
  copied into another fit's slot is refused. `freeze_digest` is required and
  keyword-only: the caller names the freeze it expects (`None` outside any),
  and a fit whose stored freeze differs raises `ValueError`. A `forecasts.json` without
  `exclusions` reads as an empty list; a present field is checked for shape
  (a list of entries with exactly `position`, `month`, `reason` and `detail`,
  ascending unique integer positions, a string reason, a month written `YYYY-MM` that
  holds no forecast origin) and a malformed one raises `ValueError`. The
  position-to-month correspondence needs the fold and is not checked. Arrays load without pickle.
- `iter_fits(root, *, case=None, arm=None, horizon=None, fold_id=None)`:
  finished fit directories, filtered, in (case, arm, horizon, fold, seed)
  order with numbers compared as numbers. A directory is a fit only when its
  last three components are `h`, `fold` and `seed` each followed by ASCII
  digits alone; any other is ignored.

The scored panel is the run-level record 6b scores, one directory
`root/panels/<name>/` holding `panel.csv`, `mase_reference.csv` and
`panel_manifest.json`, written the same way (atomic, fsynced, manifest last).

- `PANEL_COLUMNS = ("model_id", "case", "arm", "config_id", "fold_id", "h",
  "origin", "target_value", "forecast", "scored")`, `MASE_REFERENCE_COLUMNS =
  ("fold_id", "h", "scale")`, `PANEL_PERIODS = ("smoke", "validation",
  "test")`, and the file names `PANEL`, `MASE_REFERENCE`, `PANEL_MANIFEST`.
  The panel's columns include the benchmark frame's (`fold_id`, `h`,
  `origin`, `target_value`, `forecast`), so a benchmark frame becomes a panel
  by adding the model, case, arm, configuration and mask.
- `StoredPanel(panel, mase_reference, manifest)`: what `read_panel` returns.
- `panel_from_ensemble(forecasts, target_frames, *, model_id, config_id) ->
  pd.DataFrame`: one row per `EnsembleForecast`, its target looked up in
  `target_frames[h]` by origin and its forecast the ensemble mean; `scored` is
  true when both are finite. An origin the target frame lacks, or a target
  frame that repeats an origin, raises `ValueError`.
- `panel_from_benchmark(frame, *, model_id, case, arm, config_id) ->
  pd.DataFrame`: panel rows for one benchmark's `(fold_id, h, origin,
  target_value, forecast)` frame, the 6a.2.4 harness shape; other columns are
  dropped and `scored` is true when the target and forecast are both finite.
  A missing column, or a frame that repeats a (fold, h, origin) once origins
  are parsed as dates, raises `ValueError`.
- `write_panel(panel, mase_reference, root, *, name, period, code_commit,
  freeze_digest) -> Path`: checks everything before writing, raising
  `ValueError` for columns other than exactly the declared ones, a non-boolean
  `scored`, a `fold_id` or `h` that is not an integer column in
  `0..2**31-1` (no cast truncates 0.9 to 0 or wraps a uint64), a model,
  case, arm or configuration that is not a token of letters, digits, `_`,
  `.`, `:` or `-`, an origin that is not a timezone-naive date with no time of
  day, a repeated (model, case, arm, fold, h, origin) key, two targets for
  one (h, origin), a scored row whose target or forecast is not finite, a
  scored (fold, h) without exactly one finite positive MASE scale, a name that
  is not up to 100 lowercase letters, digits, `_` or `-`, a period outside
  `PANEL_PERIODS`, a malformed `freeze_digest` or `code_commit`, and a test
  period with no freeze. It raises `FileExistsError` when the directory
  already holds a manifest. Rows are written sorted by the key, origins as
  ISO dates and floats with `%.17g`; the manifest records the period, commit,
  freeze, row count and SHA-256 digests of the panel, the scoring mask (key
  plus `scored`), the unique (h, origin, target) rows and the MASE reference,
  each over that canonical form.
- `read_panel(path, *, freeze_digest) -> StoredPanel`: `freeze_digest` is
  required and keyword-only, and a panel from another freeze raises
  `ValueError`. It reads the CSVs back exactly (`float_precision=
  "round_trip"`), reruns `write_panel`'s checks on the files and on the
  manifest's period, commit and freeze, requires each CSV to be byte for
  byte the canonical form, and recomputes every digest, raising
  `ValueError` on any mismatch. The digests detect a changed or damaged file;
  they are not a signature, so they do not stop a deliberate rewrite of the
  files together with the manifest.
- `BENCHMARK_FREEZE = "benchmarks/freeze.json"`: the benchmark freeze, relative
  to the root.
- `StoredFreeze(configs, digest)`: what `read_benchmark_freeze` returns,
  `configs` keyed by (family, h) and `digest` the SHA-256 of the file.
- `write_benchmark_freeze(root, frozen) -> None`: adds the `FrozenConfig`s to
  the root's benchmark freeze, written sorted by (family, h) as one JSON list.
  An empty list, a list that repeats a (family, h), or a (family, h) the file
  already holds raises `ValueError`, and nothing is written.
- `read_benchmark_freeze(root) -> StoredFreeze`: raises `ValueError` for an
  entry without exactly the five `FrozenConfig` fields and their types, a
  `config_hash` that is not a lowercase SHA-256, or a file that is not byte for
  byte the form `write_benchmark_freeze` writes.
- `persist_benchmark_freeze(root, frozen_by_h) -> dict[int, FrozenConfig]`:
  writes one family's frozen winners and returns them as read back, keyed by
  horizon, for the OOS rerun's `verify_freeze`. A config keyed by a horizon
  other than its own raises `ValueError`.
- `write_benchmark_panel(frames, mase_denominators, root, *, period,
  code_commit, freeze_digest) -> StoredPanel`: writes every benchmark's
  harness frame as one panel named `benchmarks-<period>`, each row with
  `case="cpi_only"`, `arm="arm1"` and `config_id` equal to its `model_id`, and
  `mase_denominators` (`fold_id`, `horizon_m`, `mase_denominator`) restricted
  to the panel's (fold, h) pairs as its MASE reference. It reads the panel
  back and raises `RuntimeError` unless every benchmark is in it; no frames
  raises `ValueError`, and `write_panel`'s checks apply.

### model/aux_labels.py — Task 6a.1.1

The approved auxiliary labels and their fit masks (spec D.1). For a non-CPI
auxiliary node `j` the target is the horizon-average change in the adopted
level representation, `y^(h)_(j,t) = (r^j_(t+h) − r^j_t) / h`; it is not the
stationary or FFD value at `t + h`, and the module never differences,
transforms or levels a series — the caller hands in `r` and gets the
registered label back. CPI keeps its frozen target, the annualised cumulative
change `(1200 / h)[ln P_(t+h) − ln P_t]`, so column 0 is the 1200-scaled CPI
label and columns 1..K are the auxiliary ones. No I/O, no fitting, no scaler,
no fold.

- `build_auxiliary_labels(levels, *, horizon, target_node, auxiliary_nodes,
  label_bound=VALIDATION_LABEL_BOUND, endpoint_known_at=None,
  label_known_by=None, proxy_nodes=(), proxy_first_vintage=None,
  proxy_oldest_levels=None) -> AuxiliaryLabels`: `levels` is the
  representation on the month grid. `label_bound` is the validation boundary,
  so an endpoint the validation period has not reached is dropped, not
  computed and hidden. `endpoint_known_at` supplies the publication dates and
  a missing one fails closed (NaT is never "published"). `label_known_by` is
  the training-label as-of vintage, the caller's choice, so the module cannot
  silently read a later one. `proxy_nodes` names series that may use DU-001's
  oldest-vintage fallback, which is date-bounded rather than a permanent tag: a
  series is proxied at an origin only while that origin's month-end as-of date
  precedes the series' first vintage `FV_s`, and from `FV_s` onward the ordinary
  publication rule applies again, so an unpublished value is masked. The caller
  supplies `FV_s` in `proxy_first_vintage` and the oldest vintage's values in
  `proxy_oldest_levels`; an admitted proxy must equal that value, and a proxy
  claim the inputs cannot verify raises instead of being admitted. CPI is not
  special-cased — it may be proxied on the same terms. Each endpoint of the
  label is admitted on its own: the origin's proxy never stands in for the
  endpoint's publication, and the endpoint's proxy never stands in for the
  origin's, so a pre-`FV_s` origin cannot be trained on a later revision of
  `t + h`.
- `class AuxiliaryLabels`: `horizon`, `target_node`, `auxiliary_nodes`,
  `labels` and the reason masks — `endpoint_mask` (endpoint on the grid,
  finite, at or before `label_bound`), `presence_mask` (D-052 node presence at
  the origin), `origin_publication_mask` and `endpoint_publication_mask` (each
  month published inside the caller's information set), their conjunction
  `publication_mask`, and the two DU-001 date-bounded oldest-vintage fallbacks
  `proxy_mask` (the origin) and `endpoint_proxy_mask` (`t + h`). `fit_mask` is
  `endpoint & presence & (origin_publication | proxy) &
  (endpoint_publication | endpoint_proxy)`.
- `class AuxiliaryLabelError(ValueError)`: raised for an unapproved horizon,
  an unknown or repeated node, a target that is also auxiliary, or a
  `levels` frame that is not a monthly grid.
- `first_release_levels(events_by_series, months, *, nodes, first_vintages,
  aggregate, represent) -> AuxLevels`: builds the first-release level table
  the labels are cut from, by CPI's own `first_disclosed` rule applied to every
  node. `aggregate(series, events)` and `represent(wide)` are the caller's
  monthly aggregation and level representation, so labels and features agree;
  a month the events do not cover stays NaN (nothing is forward-filled). A
  cell before a series' first vintage `FV_s` that the oldest vintage lacks
  cannot be verified as a DU-001 proxy, so it is set to NaN and listed in
  `nulled_cells` rather than left to make `build_auxiliary_labels` refuse.
- `class AuxLevels`: frozen `levels` (represented first release),
  `endpoint_known_at` (the latest first-print date in each month),
  `oldest_levels` (represented oldest vintage, the proxy's value), each on the
  `months` x `nodes` grid with CPI first, and `nulled_cells`, a tuple of
  `(node, month)`.
  The notebook's 6a.2-run cell builds one `AuxLevels` (`t6a_aux`), and 6a.EXE
  cuts each fold's labels from it with `build_auxiliary_labels`, before any
  worker starts, and passes them to the fold inputs as `auxiliary=` (D-089).

### model/fold_fit.py — Task 6a.1.1

One `(fold, horizon, candidate, seed)` fit over the existing primitives. It
adds no architecture, no loss and no optimiser: it composes `decomposition`,
`ar_skip`, `tcn`, `rgat`, `decoder`, `loss` and `training` exactly as those
modules define them. D-061 and #207 D-071 put the target scale, both linear
heads and the trained rows on one membership, `JointDesign.positions`, so the
OLS start and the gradient path cannot disagree about which origins the fold
owns. No early stopping, no validation data, no scheduler, no gradient
clipping and no scoring: the caller scores.

The registered objective is pooled CPI MSE on the fold's validation origins, so
after fitting the module builds the fold's held-out rows with
`decomposition.build_joint_test_rows` and runs the fitted encoder, R-GAT, skip
path, decoder and heads over them. Those arrays are `test_predictions`; the
training-row arrays are `train_predictions` and may not be scored. No fitted
network, head or module is returned, so one candidate can never be warm-started
from another (spec 2.5).

- `APPROVED_HEADS`, `APPROVED_LEARNING_RATES`, `APPROVED_WIDTHS`,
  `APPROVED_DROPOUTS`, `APPROVED_EPOCHS`, `APPROVED_LAMBDAS` and
  `APPROVED_DF_FLOORS`: the approved candidate values as frozensets, checked
  on every `HeadSpec`, `NeuralSpec`, `FoldGraph` and `lam`, so a fit cannot
  run a row the registry does not carry. v1's sets are unchanged.
- `V2_APPROVED_WIDTHS`, `V2_APPROVED_DROPOUTS`, `V2_APPROVED_LEARNING_RATES`,
  `V2_APPROVED_WEIGHT_DECAYS`, `V2_APPROVED_LAGS`, `V2_APPROVED_RGAT_LAYERS`,
  `V2_APPROVED_EPOCHS`, `V2_EPOCH_CHECKPOINTS` and `V2_MAX_EPOCHS = 200`:
  the Arm 1 v2 grid (DU-020). They sit beside v1's sets and are never inserted
  into them.
- `class HeadSpec(short_lag_count, volatility_window)` and
  `class NeuralSpec(learning_rate, width, shared_dropout, epochs, *,
  network="v1", lags=None, weight_decay=WEIGHT_DECAY, rgat_layers=RGAT_LAYERS)`:
  the two candidate axes a fit reads; a value outside the approved sets
  raises. v1 `to_dict()` is unchanged; v2 adds `network`, `lags`,
  `weight_decay` and `rgat_layers`.
- `class FoldGraph(edge_index, edge_type, df_floor, record_digest="")`: the graph
  the fit reads, with the floor that produced it. `df_floor` is a label: on its own
  it cannot tell one fold's floor-15 graph from another's, so `record_digest` names
  the `GraphRecord` the graph was built from and `tuning.bundle.write_bundle`
  refuses a graph whose digest is not its record's. It is optional, because a
  hand-built fixture has no record to name; a graph that carries one is checked.
- `class FoldInputs`: `fold`, `horizon`, `lag_months`, `panels` (per grid
  position), `cpi_histories`, `component_histories`, `labels`,
  `scoring_labels`, `label_known_at`, `targets`, `fit_mask`, `node_present`,
  `target_nodes` and `graph` — the whole bundle, which is why
  `tuning.providers` exists to assemble it. The panels and the two history
  maps must cover the fold's **test** positions as well as its training ones,
  because the held-out rows are built from them; a bundle that omits one raises
  `FoldFitError`. `labels`/`targets`/`fit_mask` are the publication-masked
  training table, while `scoring_labels` is the realised CPI target at each
  origin, bounded by `label_bound` and by no publication cutoff: every held-out
  endpoint is NaN in the training table, so the scoring path reads the separate
  column instead. `node_present` is D-052 presence on the month grid, one
  column per panel node: whether the node is observed at or before the origin
  step of the lookback window the encoder reads (the origin step of
  `node_present_by_step`, i.e. `observed.any()` across that window), not merely
  at the origin month. The loss mask is
  `fit_mask & node_present` at `target_nodes` — the same intersected mask fits
  the target scale, both heads and the loss, so a node the model cannot see
  contributes no training label.
- `lookback_windows(panels, positions, lookback) -> Tensor`: the causal
  window tensor for the given grid positions, left-padded and never reaching
  past an origin.
- `fit_one_fold(inputs, *, head, neural, lam, seed, device="cpu",
  checkpoints=()) -> FitResult`: the joint
  OLS start, both heads, the encoder, the R-GAT and the decoder, then
  `fit_fixed_epochs`. The torch RNG is seeded **after** `fit_fold_heads` and
  immediately before the model is built, so the encoder is constructed from the
  same RNG state `model.walkforward.fit_one` uses; the heads are OLS-initialised,
  so their own draw never enters a forecast. `device` goes through `model/device.py`
  (`start_fit`, `finish_fit`), as in `fit_one`: the model and heads are built on
  the CPU, then moved, and every array in the result is on the host. `FitResult` carries the held-out
  side — `test_positions`,
  `test_origins`, `test_predictions` (the only scorable array),
  `test_step_zero_predictions`, `test_labels` and `test_exclusions` — and the
  training side as `train_positions`, `train_origins`, `train_predictions`,
  `train_step_zero_predictions`, `train_labels` and `train_mask`, where the
  step-zero arrays are the state before the first optimiser step that the tests
  compare with an independently computed least squares. It also carries
  `target_scale`, `losses`, `ar_rows`, `joint_rows`, the two exclusion maps,
  `rank` and `rank_deficient`. Empty `checkpoints` trains `neural.epochs` and
  raises on divergence, as today. With `checkpoints`, it fills
  `checkpoint_predictions` (validation-quarter arrays keyed by epoch); a
  `TrainingDivergence` at epoch `j` keeps checkpoints before `j` and sets
  `diverged_at_epoch`. Lookback stays the TCN receptive field; lags do not
  shrink `T`. Validation always uses `arm="arm1"`; Arm 4/5 go through
  `walkforward.fit_one`.
- `class HeadScreen(head, positions, predictions, labels, mask)`: one head
  profile's deterministic screen, origin-aligned like `FitResult`'s held-out
  arrays.
- `linear_prediction(scale, ar_head, decomp_head, ar_features,
  spread_features) -> NDArray`: the decoder-zero forecast in label units,
  `target_mean + the two heads`. This is the single definition of the A.7.1
  screen's value and the expression `STGNN.forward(..., decoder_zero=True)`
  reduces to; a test asserts the two are bitwise equal.
- `screen_head(inputs, head) -> HeadScreen`: fits the joint OLS heads on the
  fold's training rows, builds the held-out rows with the design's own AR
  columns and evaluates `linear_prediction` on them. No neural fit runs and no
  seed is drawn, so one screen serves both supervision arms of a horizon. It
  raises rather than returning an empty screen.
- `class FoldFitError(ValueError)`.

### Tests

`tests/shared/test_model_tensors.py` (15 tests), `test_model_dataset.py`
(17), `test_model_tcn.py` (10), `test_model_edges.py` (11), `test_model_rgat.py` (31), `test_model_decoder.py` (19),
`test_model_loss.py` (23), `test_model_training.py` (19), `test_model_run_specs.py` (26),
`test_model_ar_skip.py` (81), `test_model_decomposition.py` (108),
`test_model_aux_labels.py` (34), `test_model_fold_fit.py` (22), `test_model_walkforward.py` (81),
`test_model_device.py` (67), `test_model_graph_parallel.py` (52),
`test_model_artefacts.py` (55), `test_model_v2_light.py` (17) and `test_tcn_causality.py` (16), plus `test_invariants_9_11.py` (24), which covers the
Invariant 9 and 11 assertions and the `inv911-run` cell wiring. `test_tcn_causality.py` is the
Invariant 2 standing check: it sits in `tests/shared`, so the required
`abacus-shared-tests` job runs it on every pull request to `main`. Its
`TheCheckCanFailTests` class runs the same assertion against encoders that do
look ahead and requires each to be rejected. Two of `test_model_ar_skip.py`'s
tests read the published `data/derived-v5/master_events.csv`: the December
2025 required-history rejection and the check that no other scheduled
forecast origin loses its history on this snapshot.

`tests/gpu/test_cuda_fit.py` (17 tests) is the CUDA tier: it needs a CUDA
device, skips every test without one, and is in no required suite and no CI
job. It runs on the GPU box (`python -m unittest discover -s tests/gpu`), where
the benchmark preflight is meant to run it first. It proves what the mocked
`test_model_device.py` cannot: the model is on the GPU, the peak is this fit's
and positive, a model or head left on the CPU is refused, the clock waits for the kernels, a rerun is bit-identical, two
spawned workers equal one (also after a CPU fit in the parent, and in a parent
that has itself used CUDA), and the parent stays uninitialised. It does not compare CPU and
CUDA forecasts, since the registered run is CUDA-only (DU-008). Its determinism and worker
tests run at the shape the run fits (`tests/gpu/_production.py`: 30 nodes, 400
edges over every relation, about 100 training origins, hidden 16, 20 epochs,
linear head on), because the toy fold of `tests/shared` has too few scatter
collisions and too narrow matmuls to show a size-dependent difference. A
fit's `wall_seconds` excludes CUDA context creation but includes a worker's
first-fit library load, so a worker-count sweep should compare median fit times.

---

## src/abacus_core/benchmarks/

The Task 5 benchmark-panel subpackage (PR-14.1, A-13): full-pool XGBoost
(Task 5.2.1) and univariate SARIMA (Task 5.1.1). A subpackage for the same
reason `abacus_core.model` is one (D-036): nothing here reads a file or
writes derived data, so no module added below can stale a `data/derived-v5`
manifest.

### benchmarks/features.py — Task 5.2.1

Builds the full 30-node lagged feature pool PR-14.3 locks for the XGBoost
benchmark: every node's own history, never the subset any arm's Granger
screen would keep, so the benchmark can't be accidentally handed a
pre-filtered feature set.

- `DEFAULT_LAGS = 6`: own lags per node (matches Task 3.1.2's `GRANGER_P`); a
  project default, not a locked value.
- `fourier2(periods: pd.PeriodIndex) -> NDArray[np.float64]`: the same
  Fourier-2 calendar terms (`[time, 4]`) Task 3.1.2's Granger control and
  `abacus_core.model.tensors` use.
- `build_pool_feature_table(history, node_ids, lags=DEFAULT_LAGS) ->
  pd.DataFrame`: shifts one already-origin-safe `history` frame into
  `(node, lag)` columns plus the four calendar columns. It only shifts what
  it is given; it does not itself guarantee D-044, because one shared
  `history` snapshot cannot be correct at two different origins that each
  need a different as-known-at cutoff for the same past month (module
  docstring).
- `build_origin_safe_pool_feature_table(events, origins, node_ids, policies,
  lags=DEFAULT_LAGS) -> pd.DataFrame`: the origin-safe alternative, one row
  per origin. Calls `abacus_core.alignment.align_monthly_asof` once per
  origin instead of shifting a shared column, so lag `L` at origin `O` is
  month `O - L` as known **at O**: a value unavailable at its own period's
  end becomes usable once a later origin's own as-of reaches its release
  date, and a correction released after `O` still cannot reach `O`'s own
  row, for any lag (`src/abacus_core/benchmarks/features.py`).
- `lag_coverage(frame, *, rows) -> pd.DataFrame`: for each node in `frame`,
  how many of its `node__lagN` columns are finite on the given row positions
  and which lags are never finite. A node with none has `live` False. It
  records the gap and does not raise: a missing lag is missing history, and
  the caller passes whatever lag count the table was built with.

### benchmarks/bridge_baseline.py — Task 5.1.3

Modularizes the notebook's own gasoline-oil bridge regression cell into
`src/`, adding the `market_lag_count` axis Task 6a.2.4's B2/B4/B6 candidates
need (DU-009); at the original defaults it reproduces the notebook's design
bit for bit.

- `DEFAULT_AR_LAGS = (0, 1, 2)`, `DEFAULT_MARKET_LAG_COUNT = 1`,
  `MARKET_SERIES = ("GASREGW", "DCOILWTICO")`.
- `MonthlyHistoryAsOf`: the notebook's own `monthly_history_asof` reader,
  taken as an injected callable rather than imported, since it is itself
  notebook-local; this is the only reason this module takes `events_by_series`,
  `policies` and `first_vintages` as explicit parameters instead of closing
  over notebook globals.
- `bridge_origin_design(origin, ar_lags, *, events_by_series, policies,
  first_vintages, monthly_history_asof, market_lag_count=DEFAULT_MARKET_LAG_COUNT)
  -> (row, proxy_used)`: one origin's predictor row — `constant`, one
  `cpi_change_lag_{lag}` per `ar_lags` entry, and `market_lag_count` columns
  per `MARKET_SERIES` member (`{series}_lag{k}`), each read at that series'
  own permitted reference month under its own publication lag, never filled
  when absent.
- `bridge_benchmark(target_frames, folds_by_horizon, *, events_by_series,
  policies, first_vintages, monthly_history_asof, ar_lags=DEFAULT_AR_LAGS,
  market_lag_count=DEFAULT_MARKET_LAG_COUNT) -> dict[int, pd.DataFrame]`:
  training-only OLS per fold and horizon, predicting every held-out origin;
  one row per `(fold_id, origin)` per horizon with `status` one of
  `"predicted"`, `"missing_predictors"`, `"rank_deficient_training"` or
  `"insufficient_training"`.

### Tests

`tests/shared/test_bridge_baseline.py`: the default configuration matches
the original single-lag design, `market_lag_count` widens the market columns
with distinct values, `ar_lags` controls which `cpi_change` columns appear,
invalid lag arguments raise, and `bridge_benchmark` produces one row per test
origin with the full expected column set under both the default and a wider
`market_lag_count`.

### benchmarks/sarima_baseline.py — Task 5.1.1

- `DEFAULT_ORDER = (1, 1, 1)`, `DEFAULT_SEASONAL_ORDER = (0, 1, 1, 12)`: S2,
  the project's existing default, not the airline rule (S1 is
  `(0, 1, 1)(0, 1, 1, 12)`). An ordinary default, not a locked value (D-068,
  provisional pending development-sample tuning).
- `class SARIMABenchmark`: frozen dataclass, `model_id = "sarima_univariate"`.
  - `fit(fold, horizon, cpi_level, cpi_known_at, *, seed=0, order=DEFAULT_ORDER,
    seasonal_order=DEFAULT_SEASONAL_ORDER) -> SARIMABenchmark`: fits on the
    fold's training rows only, on the log CPI level, with
    `enforce_stationarity=True` and `enforce_invertibility=True`.
    `_assert_fit_is_stable` then raises unless the optimizer's own
    `mle_retvals["converged"]` is true and every fitted AR/MA root lies
    strictly outside the unit circle — a finite forecast alone is not
    accepted as evidence of a valid fit (`sarima_baseline.py:82-96`).
  - `predict() -> list[Forecast]`: walks the fold's test origins forward one
    at a time. At each origin, every position whose `cpi_known_at` is at or
    before that origin, and that has not yet been folded in, is appended to
    the model's state via `append(..., refit=False)` (real released levels,
    fixed parameters from `fit`) before `get_forecast` reads that origin's
    own `ln P_hat_t` and `ln P_hat_(t+h)` off the updated state. The
    origin's own month is never one of the appended positions, however long
    ago it was released, so an endpoint is never a mix of a real value and a
    forecast.
- A non-converged or explosive fit raises `ContractViolation`; this module
  does not guess a retry or fallback policy for it (module docstring).
- `fit(..., method=None)`: an optional optimizer method passed through to
  statsmodels' own `.fit(method=...)`; `None` omits the kwarg entirely
  (statsmodels' default), since passing `method=None` literally raises
  inside statsmodels rather than selecting its default.
- `AICC_METHOD_LADDER = ("lbfgs", "nm", "powell")`,
  `iter_aicc_candidate_orders() -> tuple[...]`: the 72 `(order, seasonal_order)`
  pairs S4 (`abacus_core.benchmarks.tuning.SARIMA_ORDER_RULES`) searches over
  — `p, q in {0,1,2}`, `P, Q, D in {0,1}`, `d=1`, seasonal period 12 — in a
  fixed, deterministic order that is also the tie-break: `(p, d, q, P, D, Q, s)`,
  matching `abacus_core.tuning.benchmarks.order_key`'s priority exactly, so an
  exact AICc tie picks the same order `rank_aicc` would (HTM3 review
  of PR #217, M4: the nesting previously compared Q before D). S4 has one
  implementation: `tuning.benchmarks.sarima_order_selection` calls this function.
- `asof_cpi_inputs(fold, cpi_level, cpi_known_at, asof_levels) -> (cpi_level,
  cpi_known_at)` (DU-011): re-reads a first-disclosed CPI level series as the
  other benchmarks see it. `asof_levels(date)` is the CPI level per reference
  month as known on `date`; estimation positions take the snapshot at
  `fold.test_start`, and each position `predict` folds in takes the snapshot
  at the origin that folds it in (same release gate and walk as `predict`).
  A month a snapshot lacks keeps its input value; `cpi_known_at` is returned
  unchanged. The notebook's SARIMA cell passes its output to every fit path.
- `AICC_METHOD_MAXITER = {"lbfgs": 200, "nm": 1000, "powell": 1000}`: the
  C.5-registered iteration cap per method; shared with
  `abacus_core.tuning.benchmarks.NUMERICAL_POLICY` (the 6a.EXE path), which
  reads this mapping rather than redeclaring it, so the two SARIMA S4
  implementations cannot silently drift onto different optimizer iteration
  caps (HTM3 review of PR #217, C2).
- `AicOrderRecord`: one searched order. Fields `order`, `seasonal_order`,
  `aicc`, `admissible`, `detail`, `attempts` (the ladder rungs for that order).
- `SarimaOrderSearchResult`: the winning fit. Fields `benchmark`, `order`,
  `seasonal_order`, `aicc`, `attempts` (the flat log), `candidates` (one
  `AicOrderRecord` per order, including the labelled fallback when it runs).
- `select_order_by_aicc(fold, horizon, cpi_level, cpi_known_at, *, seed=0,
  candidate_orders=None, method_ladder=AICC_METHOD_LADDER,
  method_maxiter=AICC_METHOD_MAXITER, fallback_order, fallback_seasonal_order)
  -> SarimaOrderSearchResult`: per-fold, training-only AICc search (Section
  C.5, DU-009). The two fallback arguments are required and have no default;
  the caller passes the registry's S1 rule. For each candidate order it tries
  `method_ladder` in sequence and keeps the first method that converges. The
  lowest AICc wins; an exact tie keeps the first order
  `iter_aicc_candidate_orders` yields. If every searched order fails, the
  named fallback is walked through the same ladder and labelled
  (`method="fallback"`). A failure of that ladder raises. This is the one S4
  implementation (D-093).

### benchmarks/xgboost_baseline.py — Task 5.2.1

- `DEFAULT_XGBOOST_PARAMS`: CPU-only (`tree_method="hist"`, `device="cpu"`),
  `max_depth=6`, `n_estimators=500`, `objective="reg:squarederror"`; PR-14.3
  fixes the feature set, not the hyperparameters.
- `_require_cpu(params)`: allow-list, not a block-list — only
  `{"auto", "exact", "approx", "hist"}` and the literal device `"cpu"` pass,
  so an unrecognized spelling (`"gpu:0"`, `"GPU"`, `"sycl"`) is rejected
  rather than silently admitted the way a GPU block-list would admit it.
- `_reject_seed_override(params)`: `xgb_params` carrying `random_state` or
  `seed` raises `ContractViolation`; the model's seed is passed only via the
  explicit `seed` argument, since a duplicate `random_state` raises a
  `TypeError` from `XGBRegressor` and a duplicate `seed` could silently
  disagree with the seed `Forecast` records.
- `class FullPoolXGBoostBenchmark`: frozen dataclass, `model_id =
  "xgboost_full_pool"`.
  - `fit(fold, horizon, features, target, target_known_at, *, seed=0,
    xgb_params=None) -> FullPoolXGBoostBenchmark`: trains only on positions
    at or before `last_label_eligible_origin(fold, horizon)` — the same bound
    Task 3.1.2's Granger screen reads, so the two arms never disagree about
    which origins are admissible. A training row with a missing or
    non-finite target is dropped, never invented, and so is a row whose
    `target_known_at` (its label's publication date, one per
    `fold.month_ends` position) is after `fold.test_start` or missing.
  - `predict(features) -> list[Forecast]`: one `Forecast` per the fold's
    test origins; raises if `features` does not carry exactly the columns,
    in the same order, the model was fit on.

### Tests

`tests/shared/test_alignment.py` (the `align_monthly_asof` cases),
`tests/shared/test_benchmark_features.py`,
`tests/shared/test_sarima_baseline.py` (17 tests) and
`tests/shared/test_xgboost_baseline.py`.

### benchmarks/harness.py — Task 6a.2.4

A-13's six-benchmark panel, combined: the matched-horizon RW, Atkeson-Ohanian,
seasonal naive, the gasoline-oil bridge regression, SARIMA and full-pool
XGBoost. This module fits nothing; it reads each benchmark's own already-
computed forecasts, adapted by the caller into one
`(fold_id, h, origin, target_value, forecast)` shape, and does the
cross-model work.

- `BENCHMARK_FRAME_COLUMNS`: the five columns every adapted frame must carry.
- `validate_benchmark_frame(frame, *, model_id) -> None`: raises on a missing
  column, a non-integer `fold_id`/`h`, a non-datetime `origin`, or a
  duplicate `(fold_id, h, origin)` row.
- `summarize(frame, *, model_id) -> pd.DataFrame`: per `(fold_id, h)`,
  `n_scored` (both `forecast` and `target_value` finite), `mae` and `rmse`. A
  combination with zero scored origins is still a row (`n_scored = 0`, NaN
  errors), never an absent one. This is a coarse, fold-level diagnostic only
  — `common_scoreable` below does not use it, because a `(fold_id, h)` can
  carry several origins and a model can score some of them without scoring
  all.
- `common_scoreable(frames) -> (common, missing)`: the `(fold_id, h, origin)`
  **row** every model scored (not the coarser `(fold_id, h)` combination), and
  what each model is missing from the union — the "no SARIMA fit" / "no
  XGBoost score" accounting Task 5's two-benchmark comparison already does,
  generalised to however many benchmarks are passed in and down to the
  origin rather than the fold, so a model that scores only part of a
  multi-origin fold does not count as having scored the whole thing.
- `split_validation_test(frame, *, validation_scoreable_origins,
  validation_through=2009-12-31) -> (validation_frame, test_frame)`: splits
  one benchmark's frame into its PR-3.14-trimmed validation rows and its test
  rows, because A-3/PR-3.14 require the two periods reported separately and
  never pooled. A row after `validation_through` is test; a row at or before
  it is validation only when its `origin` is in
  `validation_scoreable_origins[h]` (typically built from
  `abacus_core.timing.scoreable_validation_origins`, one call per horizon); a
  2000-2009 origin outside that trimmed set is dropped from both halves.
- `comparison_table(frames, *, mase_denominators, ao_model_id,
  prior_actuals=None) -> (table, common, missing)`: the A-14 metric table
  (MAE, RMSE, MASE mean and median across folds against the matched-RW
  `mase_denominators`, directional accuracy on inflation acceleration when
  `prior_actuals` is given, and `n_eff = n_scored / h`), restricted to
  `common` so one benchmark's gap never silently shrinks only its own
  average, and no model's average runs over an origin another model never
  scored. The ratio against `ao_model_id` is **pairwise** (HTM3 review of PR
  #221; corrects D-094's "origins every model reached" reading of this one
  column): each model's MAE divided by AO's, restricted only to the origins
  that model and AO share at that horizon, reusing
  `evaluation.ratio_vs_reference` -- never narrowed by some third model's own
  poor coverage. `n_paired` reports that pairwise count; `n_scored` still
  reports the panel-wide common count the other columns use. `frames` must
  already be restricted to one period (validation or test); this function
  pools nothing and does not know which period it was given. Directional
  accuracy excludes a row whose actual acceleration is exactly zero (there is
  no sign to get right) rather than counting it as a hit or a miss, and is
  the **acceleration** `sign(pi^h_t - pi^h_{t-h})`, never the degenerate
  YoY-level sign A-14 explicitly rejects.
- `describe_missing(missing) -> list[str]`: one sorted line per missing
  `(fold_id, h, origin, model_id)` row, for the same incomplete-coverage
  report the two-benchmark comparison prints today.
- `headline_table(frames, *, mase_denominators, ao_model_id, required, prior_actuals=None) -> pandas.DataFrame`:
  the same metric columns as `comparison_table`, computed per model on the origins
  that model scored, plus `n_required`, `n_missing` and `missing_folds` from
  `coverage_table`. No intersection, except that `ratio_vs_ao` is the pairwise ratio
  `comparison_table` reports. Paired-loss columns are not here (D-094).
- `coverage_table(frames, *, required) -> pandas.DataFrame`: per model and horizon, `n_required`,
  `n_scored`, `n_missing` and the `missing_folds` ids. `required` is the registered
  `(fold_id, h, origin)` set (`validation_required_mask` or `test_required_mask`), never
  the union of the frames, so a fold every model missed counts as missing for all of
  them; a scored row outside `required` is refused. D-094 (Heera, 2026-11-18) settles
  parity: no benchmark and no model drops a fold because another could not forecast
  there, so the headline metric is computed on each model's own coverage and this table
  is what tells a reader when two numbers are not like for like. `comparison_table`'s
  MAE/RMSE/MASE/directional_accuracy are the **like-for-like** calculation on the origins
  every model reached, and is the only place paired-loss HAC uncertainty is reported --
  forecasts cannot be paired on an origin one model lacks. Its `ratio_vs_ao` column is
  pairwise instead (corrected 2026-11-19, HTM3 review of PR #221): see `comparison_table`
  above. Section 2.3's "same scored origin set" is read as a common mask
  definition, not as a mandate to drop origins.
- **A supervised h-step benchmark's sample ends h months after SARIMA's, and that is not
  leakage.** SARIMA fits levels at `fold.train_positions`; the bridge and XGBoost
  benchmarks fit the h-step-ahead target at the *same* positions, so their last training
  label is the level h months later. `phase3_policy(h)` sets `purge_months = h`, which puts
  that label at `test_start - 1`, inside training. The difference is a property of a
  supervised h-step target, not a defect, and it is recorded here because it was
  previously unrecorded (review of #222, item 4h).

The bridge, SARIMA and XGBoost benchmarks are now dev-sample tuned (DU-009):
`abacus_core.benchmarks.tuning` selects one configuration per horizon, on the
PR-3.14-trimmed validation mask only, before an explicit OOS rerun of just the
frozen winner. `harness.py` itself is still unaffected by *how* a frame's
forecasts were produced — a `frame` for `model_id="SARIMABenchmark.MODEL_ID"`
(or any other benchmark) is whichever single configuration tuning selects and
freezes for that horizon, adapted the same way a fixed default would be — but
two coverage/correctness fixes landed in this module alongside the tuning
work (HTM3's review of PR #217): `common_scoreable`'s `required` is now the
union of every row *present* in any model's frame, scored or not (previously
a row no model scored vanished from every model's `missing` set instead of
surfacing as a shared gap), and `comparison_table` now asserts every pair of
models agrees on `target_value` at a shared key (`_assert_consistent_targets`)
before computing `common_scoreable`, raising and naming both models on a
disagreement (A-13's "identical target object" requirement).

### benchmarks/tuning.py — Task 6a.2.4 (DU-009)

Family-agnostic dev-sample tuning infrastructure shared by the bridge,
SARIMA and XGBoost benchmarks: the three candidate registries, a generic
validation selector and the freeze/guard that pins one winner per family per
horizon before any OOS evaluation. It fits nothing; each family's own fit
function produces the per-candidate validation forecast frame this module
selects over, in `harness.py`'s own `BENCHMARK_FRAME_COLUMNS` shape.

- `BridgeCandidate`/`BRIDGE_CANDIDATES` (B1-B6): `(ar_lags, market_lag_count)`
  pairs, derived from `tuning.registry.BRIDGE_PROFILES` (not re-declared) so the
  DU-007-pinned digest and this table cannot drift apart (HTM3 review of PR
  #217, C1).
- `XGBoostCandidate`/`XGBOOST_CANDIDATES` (X1-X13): `(learning_rate,
  n_estimators, max_depth, min_child_weight, lags_per_node)` tuples, derived
  from `tuning.registry.XGBOOST_PROFILES` for the same reason; X13 is the
  library default, kept for coverage.
- `SarimaCandidate`/`SARIMA_ORDER_RULES` (S1-S4): derived from
  `tuning.benchmarks.SARIMA_ORDER_RULES` (the same table the 6a.EXE path
  reads). S1-S3 are fixed `(order, seasonal_order)` pairs; S4's `order` and
  `seasonal_order` are both `None`, since its seasonal order is itself
  searched (P, Q, D over {0,1}) by `sarima_baseline.select_order_by_aicc` --
  there is no single fixed value to freeze (previously `seasonal_order` was
  hardcoded to a value no S4 fit ever actually used; HTM3 review of PR #217,
  C1).
- `validation_required_mask(folds, horizon, trim) -> set[(fold_id, h, origin)]`:
  rebuilds `select_candidate`'s `required` set from a real
  `abacus_core.timing.ValidationTrim`, since `trim.fold_ids` is the
  deduplicated set of folds the trim touches, not one entry per scored
  origin, so it cannot be zipped against `trim.origins` directly; this looks
  each scored position back up in `folds` instead.
- `test_required_mask(folds, horizon, target_frame, *, exclude_unrealised=EXCLUDE_UNREALISED_TEST_ORIGINS, validation_through=2009-12-31) -> set[(fold_id, h, origin)]`: the registered test-period keys at
  `horizon`, from the folds' test positions after `validation_through`, never from the
  benchmark frames. With `exclude_unrealised` (the module constant, `True`) an origin
  whose label is missing or NaN in `target_frame` is left out, since no model can score
  it. `coverage_table` and `headline_table` take this set (or
  `validation_required_mask`'s) as `required`.
- `select_candidate(family, h, required, evaluations, fallbacks=None) -> SelectionResult`:
  the minimum pooled MSE among candidates whose own scored rows cover
  `required` completely (an incomplete candidate is recorded as a
  `CandidateTraceRow` with `eligible=False` and a `reason`, never silently
  excused); an exact tie breaks on the lowest `candidate_id` in ordinary string
  order, not registry order (`S10` before `S2`); raises if no candidate is
  eligible. `required` is the validation period's
  own fixed scoreable mask, never the union of whichever candidates happen
  to produce a row, so one weak candidate can never shrink the mask every
  other candidate is judged against. `fallbacks` maps a candidate id to the
  fold ids, at this horizon, whose fit took C.5's airline substitution. They
  are recorded in the trace and never used to score, because a fallback changes
  which model produced a forecast, not which candidate is on trial. Refuses a
  candidate that was not evaluated, and a list that repeats a fold id.
- `fallback_ids_at_horizon(recorded, horizon) -> dict[str, tuple[int, ...]]`:
  the fold ids in `recorded` whose key is `(fold_id, horizon)`, sorted, one
  tuple per candidate. A horizon is not handed another horizon's ids. The
  SARIMA validation cell calls it when it builds `select_candidate`'s
  `fallbacks`.
- `sarima_fallback_frame(validation, test, winners) -> DataFrame`: one row
  (`period`, `h`, `candidate_id`, `fold_id`) per fit that took C.5's airline
  substitution: every candidate's validation folds via `fallback_ids_at_horizon`, and
  the frozen winner's test folds at each horizon. It is the content of
  `benchmarks/sarima-fallbacks.csv`.
- `select_order_by_aicc(...) -> SarimaOrderSearchResult`: the one S4 search.
  Defined in `benchmarks/sarima_baseline.py`. `sarima_order_selection`'s S4 branch
  calls it and maps `candidates` into `SarimaCandidate`. The fallback arguments
  are required; the caller passes S1 (`SARIMA_FALLBACK_RULE`).
- `fit_with_ladder(fold, horizon, cpi_level, cpi_known_at, *, order, seasonal_order,
  fallback_order, fallback_seasonal_order, ...)`: the same fixed numerical policy applied
  to **one** order the caller has already chosen — the three-method ladder, then the same
  ladder on the named fallback, labelled. If the requested order is already that fallback,
  a failed ladder raises. C.5 calls this "fixed numerical policy, not a tuning axis", so a
  validation fold and a test fold run it alike (DU-009, final call Heera, 2026-11-18).
  `select_order_by_aicc` applies it per order while searching; this applies it once.
- `freeze_selection(result, *, candidate_params) -> FrozenConfig`,
  `verify_freeze(frozen, *, candidate_id, candidate_params) -> None`: records
  a winner's `config_digest` (`abacus_core.run_manifest.config_digest` over
  `{family, h, candidate_id, candidate_params}`) and raises if a later check
  disagrees on the candidate or its parameters, guarding against a frozen
  winner's configuration silently changing under the same candidate id.
- `selection_trace_frame(results) -> pandas.DataFrame`, `TRACE_COLUMNS`: every
  candidate's `eligible`, `reason`, `n_required`, `n_scored`, `n_fallback`,
  `fallback_folds` and
  `pooled_mse` at one `(family, h)`, one row per candidate, with `selected` true
  for exactly one row. `SelectionResult.trace` is the only record of why a
  candidate won, and without this frame it is printed and discarded, so a
  benchmark freeze cannot be explained from disk afterwards. `n_fallback` is the
  Amendment 4 label: the number of that candidate's folds scored under C.5's
  airline substitution rather than under its own order. `fallback_folds` names those folds
  (`"4;9"`), because a count says the model changed but not where, which is not enough to
  audit or to exclude those origins. Row order is `family`,
  then `h`, then `candidate_id`. Refuses an empty mapping, a selected candidate
  that is not eligible, a non-finite pooled MSE on an eligible row, and a
  `(family, h)` whose trace does not name exactly one selected row. The
  notebook's `6a24-persist` cell writes it as `benchmarks/selection-trace.csv`.
### Tests

`tests/shared/test_benchmark_harness.py`: validation errors, `summarize`'s
known-answer MAE/RMSE and its zero-scored-row behaviour, `common_scoreable`'s
union/intersection/missing accounting including a row no model scores
appearing in every model's `missing` set, and `comparison_table`'s MASE
mean/median, ratio-vs-AO, the missing-fold exclusion applying to every
model's own aggregate (not just the model that is missing it), directional
accuracy's acceleration definition including the tied-actual exclusion, and
the cross-model `target_value` identity assert.

`tests/shared/test_benchmark_tuning.py`: each registry's candidate count and
distinctness, `validation_required_mask` against a real `FoldWindow`/
`ValidationTrim` pair, `select_candidate`'s minimum-pooled-MSE selection, its
deterministic tie-break, an incomplete candidate's ineligibility, restricting
pooled MSE to `required` even with extra rows present, and the freeze/guard
round trip including rejecting a changed candidate or changed parameters
under the same candidate id.

---

## src/abacus_core/recorded_benchmarks.py

Verified reader for recorded benchmark panels (`panels/benchmarks-<period>/`)
so notebook runs can reuse recorded SARIMA, full-pool XGBoost, and gasoline-oil
bridge forecasts instead of refitting them. Each period panel is verified once
through `abacus_core.model.artefacts.read_panel` and checked against its
declared period, freeze digest, and optional target digest, retaining its
verified `mase_reference` table for active-scale auditing. When given a
verified tuning freeze, it also verifies that the recorded root's
`benchmarks/freeze.json` matches the tuning freeze's benchmark selections
before reading any panel, and for `"test"` panels requires every scored tuned
benchmark/horizon row to have `status == "selected"` in the verified freeze. It
performs no fitting and writes no files; any missing, altered, or mismatched
freeze, panel, selected-winner status, or scale raises `RecordedBenchmarkError`
with no fallback to fitting.

### Public API

- `class RecordedBenchmarkError(ValueError)`: raised when a recorded panel or
  benchmark freeze is absent, altered, missing a requested `model_id`,
  disagrees with an inline audit frame, active MASE denominators, or a verified
  tuning freeze, scores a tuned test row without a `"selected"` winner, or does
  not match the expected freeze, period, or target
  (`src/abacus_core/recorded_benchmarks.py:38-39`).
- `class RecordedBenchmarks(NamedTuple)`: fields `panel: pd.DataFrame`,
  `digests: dict[str, dict[str, str | None]]` (per-period `panel_digest`,
  `mask_digest`, `target_digest`, `mase_reference_digest`, `freeze_digest`, and
  `code_commit`), and `mase_references: Mapping[str, pd.DataFrame] =
  MappingProxyType({})` (per-period verified `mase_reference` DataFrames kept
  from the same single `read_panel` pass,
  `src/abacus_core/recorded_benchmarks.py:145-148`,
  `src/abacus_core/recorded_benchmarks.py:407`). Methods:
  - `frame(self, model_id: str) -> pd.DataFrame`: returns `model_id`'s rows in
    the harness's `["fold_id", "h", "origin", "target_value", "forecast"]`
    column shape, in requested period order
    (`src/abacus_core/recorded_benchmarks.py:156-158`).
  - `scored(self, model_id: str) -> pd.Series[bool]`: boolean mask recording
    whether each row of `frame(model_id)` was scored when the panel was
    recorded (`src/abacus_core/recorded_benchmarks.py:160-162`).
  - `check_against_inline(self, frames: Mapping[str, pd.DataFrame], *, atol: float = 1e-12) -> None`:
    requires each inline benchmark frame to match the recorded rows for its
    `model_id` on `["fold_id", "h", "origin"]` keys (order-independent) and on
    `target_value` and `forecast` within `atol` (`rtol=0.0`, `equal_nan=True`)
    (`src/abacus_core/recorded_benchmarks.py:164-180`).
  - `check_mase_denominators(self, period: str, period_frames: Mapping[str, pd.DataFrame], required: Iterable[tuple[int, int, object]], mase_denominators: pd.DataFrame, *, atol: float = 1e-12) -> None`:
    requires the active `(fold_id, h)` scales from `mase_denominators` (union
    of keys present in `period_frames` and `required`, ignoring inactive keys)
    to match the verified recorded `mase_references[period]` scales in key set,
    positivity/finiteness, and value within `atol` (`rtol=0.0`)
    (`src/abacus_core/recorded_benchmarks.py:42-93`,
    `src/abacus_core/recorded_benchmarks.py:182-240`).
- `check_benchmark_freeze_matches_tuning(configs: Mapping[tuple[str, int], object], tuning_freeze: _TuningFreeze, *, panel: pd.DataFrame | None = None) -> None`:
  normalizes `configs` (from `read_benchmark_freeze(root).configs`) through
  `abacus_core.tuning.freeze_build.benchmark_status_from_harness` and verifies
  that every `(benchmark_id, horizon)` key and its `(status, candidate_id,
  results_digest)` tuple match `tuning_freeze.benchmarks` exactly (where
  `_TuningFreeze` is the private `Protocol` requiring a `.benchmarks`
  `Sequence[BenchmarkFreeze]`). When `panel` is supplied (a verified
  test-period benchmark panel), also requires every scored tuned
  benchmark/horizon row in `panel` to have `status == "selected"` in the
  verified freeze (`src/abacus_core/recorded_benchmarks.py:23-30`,
  `src/abacus_core/recorded_benchmarks.py:33-35`,
  `src/abacus_core/recorded_benchmarks.py:96-142`,
  `src/abacus_core/recorded_benchmarks.py:243-274`,
  `src/abacus_core/recorded_benchmarks.py:277-308`).
- `load_recorded_benchmarks(root: Path, *, freeze_digest: str, periods: tuple[str, ...] = ("validation", "test"), target_digest: str | None = None, validation_target_digest: str | None = None, tuning_freeze: _TuningFreeze | None = None) -> RecordedBenchmarks`:
  verifies and concatenates `root/panels/benchmarks-<period>` for each period
  in `periods`, returning `RecordedBenchmarks(panel, digests,
  mase_references)`. When `tuning_freeze` is supplied, verifies
  `root/benchmarks/freeze.json` against `freeze_digest` and
  `tuning_freeze.benchmarks` before reading any panel, and re-checks each
  verified `"test"` panel with `panel=stored.panel` so scored tuned test rows
  must have a `"selected"` winner. `validation_target_digest` pins the
  `"validation"` period's `target_digest` directly (requires `"validation"` in
  `periods` and cannot be combined with `target_digest` when `"validation"` is
  the pinned period).
- `validation_target_digest(bundle: LoadedBundle) -> str`: computes the
  canonical SHA-256 `target_digest` of the bundle's PR-3.14-trimmed validation
  CPI targets directly from `bundle.inputs.levels` and `bundle.inputs.folds`
  using `abacus_core.model.artefacts._canonical_csv`, never from recorded
  manifests.
- `load_recorded_benchmark_freeze(root: Path, *, target_digest: str, tuning_freeze: _TuningFreeze, freeze_digest: str | None = None, periods: tuple[str, ...] = ("validation", "test")) -> tuple[BenchmarkFreeze, ...]`:
  reads `root/benchmarks/freeze.json`, converts its entries through
  `benchmark_status_from_harness`, and verifies the root via
  `load_recorded_benchmarks` with `validation_target_digest=target_digest` and
  the required `tuning_freeze` (requiring exact equality with
  `tuning_freeze.benchmarks`) before returning the `BenchmarkFreeze` rows to
  carry into a tuning freeze; any mismatch raises `RecordedBenchmarkError` with
  no fallback to fitting.

### Invariants

- `load_recorded_benchmarks` rejects an empty `periods` tuple
  (`src/abacus_core/recorded_benchmarks.py:371-372`).
- When `tuning_freeze` is supplied, `load_recorded_benchmarks` reads
  `root/benchmarks/freeze.json` through `read_benchmark_freeze`, checks
  `stored_freeze.digest == freeze_digest`, and calls
  `check_benchmark_freeze_matches_tuning(stored_freeze.configs, tuning_freeze)`
  before calling `read_panel` on any period directory
  (`src/abacus_core/recorded_benchmarks.py:373-383`). After verifying a
  `"test"` period panel, it calls
  `check_benchmark_freeze_matches_tuning(stored_freeze.configs, tuning_freeze, panel=stored.panel)`
  so test-period replay enforces the selected-winner rule without blocking
  `"validation"` panels (`src/abacus_core/recorded_benchmarks.py:403-404`).
- `check_benchmark_freeze_matches_tuning` translates harness-schema errors
  (`FreezeBuildError`, `FreezeViolation`, `ValueError`, `TypeError`,
  `AttributeError`) into `RecordedBenchmarkError` and rejects unexpected
  `(family, h)` entries in `configs`
  (`src/abacus_core/recorded_benchmarks.py:96-122`), requires
  `tuning_freeze.benchmarks` to be a non-empty sequence (not `str`/`bytes`) of
  `BenchmarkFreeze` rows without duplicate `(benchmark_id, horizon)` keys
  (`src/abacus_core/recorded_benchmarks.py:125-142`), and rejects any
  missing/extra key or differing `(status, candidate_id, results_digest)` tuple
  (`src/abacus_core/recorded_benchmarks.py:288-306`).
- Test-period selected-winner guard: when `panel` is passed to
  `check_benchmark_freeze_matches_tuning`,
  `_check_scored_tuned_benchmarks_selected` requires `panel` to be a DataFrame
  with columns `{"model_id", "h", "scored"}`, a non-null boolean `scored`
  column, and non-null integer `h` values on scored rows
  (`src/abacus_core/recorded_benchmarks.py:243-256`,
  `src/abacus_core/recorded_benchmarks.py:307-308`). For every deduplicated
  `(model_id, h)` with `scored == True`, it maps tuned benchmark names — both
  persisted harness IDs (`bridge_regression`, `sarima_univariate`,
  `xgboost_full_pool`) and canonical catalogue IDs (`bridge`, `sarima`,
  `xgboost`) — via `_TUNED_MODEL_FAMILIES`
  (`src/abacus_core/recorded_benchmarks.py:23-30`) and raises
  `RecordedBenchmarkError` if `(family, h)` is absent from the verified freeze
  or its status is not `"selected"` (for example `"not_evaluated"`). Fixed
  models and unscored (`scored == False`) rows are permitted
  (`src/abacus_core/recorded_benchmarks.py:252-274`).
- Each period directory is read once via `read_panel`, its manifest is
  re-validated for `period`, `freeze_digest`, optional `target_digest`, and
  `str | None` digest fields, its verified `mase_reference` DataFrame is stored
  in `mase_references[period]`, and any `OSError`, `ValueError`, or `KeyError`
  converts to `RecordedBenchmarkError`
  (`src/abacus_core/recorded_benchmarks.py:311-352`,
  `src/abacus_core/recorded_benchmarks.py:388-407`).
- Freeze-digest policy: a `"validation"` panel may have `freeze_digest: None`
  (recorded before a freeze exists), but any non-null `freeze_digest` on
  `"validation"` and every `"test"` panel's `freeze_digest` must equal
  `freeze_digest` (`src/abacus_core/recorded_benchmarks.py:318-330`,
  `src/abacus_core/recorded_benchmarks.py:344-348`).
- When `target_digest` is supplied, it pins `"test"` if `"test"` is in
  `periods`, otherwise the last requested period
  (`src/abacus_core/recorded_benchmarks.py:349-352`,
  `src/abacus_core/recorded_benchmarks.py:384`,
  `src/abacus_core/recorded_benchmarks.py:397`).
- `frame()` and `scored()` raise `RecordedBenchmarkError` if `model_id` has no
  rows in `panel` (`src/abacus_core/recorded_benchmarks.py:150-162`).
- `check_against_inline` checks exact key alignment after sorting on
  `["fold_id", "h", "origin"]` and absolute tolerance `atol` (`rtol=0.0`,
  `equal_nan=True`) so NaNs match only positionally
  (`src/abacus_core/recorded_benchmarks.py:164-180`).
- `check_mase_denominators` requires a verified `mase_references[period]`
  DataFrame with exact columns `{"fold_id", "h", "scale"}` and unique
  `(fold_id, h)` keys (`src/abacus_core/recorded_benchmarks.py:42-57`,
  `src/abacus_core/recorded_benchmarks.py:192`), builds the active
  `(fold_id, h)` key set as the deduplicated union of `period_frames` and
  `required` (`src/abacus_core/recorded_benchmarks.py:60-76`,
  `src/abacus_core/recorded_benchmarks.py:193`), requires `mase_denominators`
  to supply `{"fold_id", "horizon_m", "mase_denominator"}` without duplicate
  `(fold_id, h)` rows while ignoring inactive keys
  (`src/abacus_core/recorded_benchmarks.py:79-93`,
  `src/abacus_core/recorded_benchmarks.py:194-200`), rejects missing active
  local scales or key-set mismatch against the recorded reference
  (`src/abacus_core/recorded_benchmarks.py:201-217`), requires all active local
  and recorded scales to be finite and strictly positive
  (`src/abacus_core/recorded_benchmarks.py:218-226`), and rejects any drift
  beyond `atol` with `rtol=0.0`
  (`src/abacus_core/recorded_benchmarks.py:227-240`).

### Tests

Direct imports: `tests/shared/test_recorded_benchmarks.py` (multi-period and
single-period loads, scored masks, digest reporting, single-read
`mase_references`, manifest revalidation, freeze/period/target/byte rejection,
`check_benchmark_freeze_matches_tuning` and `tuning_freeze` winner/digest/edge-case
refusal before panel reads, test-period selected-winner enforcement across both
harness and catalogue `model_id` names while allowing unscored test rows and
validation rows, `check_mase_denominators` active-key/tolerance/
malformed/non-positive checks, harness scoring parity, `check_against_inline`
row-order/tolerance/NaN checks, and verification against
`verification/6a-arm1-oos/root` and `verification/6a-freeze/freeze.json`),
`notebook/tests/test_recorded_benchmark_cells.py` (notebook `ABACUS_BENCH_ROOT`
switch behavior, expensive fit functions unreached when set, inline
cheap-benchmark audit, recorded `scored` mask enforcement,
`check_mase_denominators` audit before scoring, `tuning_freeze` and
`check_benchmark_freeze_matches_tuning` with test-period selected-winner checks
in `t5bench-load` and `6b.2.1`, persisted-to-catalogue `model_id` alias
normalization and collision/extra-ID rejection in `6b.2.1`, and no-fallback
refusal), and `tests/heavy/test_notebook_full_run.py` (verifies the committed
validation panel under `verification/6a-arm1-oos/root` against independent
SHA-256 provenance pins before executing the notebook export in recorded-replay
mode). Also named in the notebook import allowlist in
`notebook/tests/test_starter_notebook.py`.

---

## src/abacus_core/evaluation.py

Tasks 6b.1.1, 6b.1.2. A-14's generic scorer: MASE with seed dispersion
(6b.1.1) and the secondary RMSE/MAE/acceleration-DA/auxiliary-R^2 battery
(6b.1.2; rank IC deferred to V2). Deliberately separate from
`benchmarks.harness`: the harness is fixed to the six-benchmark adapter
shape built for Task 6a.2.4's comparison table; this module is generic over
any model's own per-seed forecasts, including the ST-GNN's once Task 6a.EXE
produces them.

### Public API

Nothing here pools across horizons or scores a partial seed ensemble
(HTM3/bonniewng review of PR #221, CRITICAL 1-3, HIGH 1): every per-row
metric below requires an `h` column and raises if its frame holds more than
one distinct value, and `mase_denominator`/`mase_score` key `denominators`
by the composite `(fold_id, h)` pair, never `fold_id` alone, matching
`benchmarks.harness`'s own `(fold_id, horizon_m)` key.

- `mase_denominator(frame, fold, horizon, *, forecast_column="forecast") ->
  float`: mean absolute matched-horizon-RW training error, restricted to
  `fold`'s own training origins at or before
  `last_label_eligible_origin(fold, horizon)`. Raises if `frame` lacks an `h`
  column, if any row's `h` differs from `horizon`, if no training row is
  eligible, or if every eligible error is zero or non-finite (a scale of zero
  or less is not a valid MASE denominator).
- `mase_training_sample_size(frame, fold, horizon, *,
  forecast_column="forecast") -> int`: the count of eligible training rows
  `mase_denominator` averages over, sharing its one eligibility mask via the
  private `_matched_rw_training_errors` helper (#226: the notebook's own
  `mase_denominator_rw`, Task 5.1.4, duplicated `mase_denominator`'s
  arithmetic a second time; both the notebook's persisted MASE table and its
  "N eligible training errors" known-answer regression check now call these
  two functions directly instead).
- `MaseResult(mean, median, per_fold)`, `mase_score(frame, denominators, *,
  forecast_column="forecast") -> MaseResult`: per-`fold_id` MASE (mean
  absolute `frame` error divided by `denominators[(fold_id, h)]`), never
  pooled into one ratio across folds -- a fold that is easy or hard must not
  silently average into every other fold's own score. `denominators` is
  keyed by the composite `(fold_id, h)` pair. Raises if `frame` holds more
  than one horizon, has a NaN `fold_id`, names a `(fold_id, h)` missing from
  `denominators`, or looks up a denominator that is non-finite or
  non-positive.
- `ratio_vs_reference(frame, reference_frame, *,
  forecast_column="forecast") -> float`: `mae(model) / mae(reference)`,
  restricted to the identical shared `(fold_id, h, origin)` row set between
  the two frames -- raises unless they carry it, matching
  `harness.comparison_table`'s own restriction to a common scoreable set
  before any ratio is computed (never whatever rows each frame happens to
  carry on its own). NaN (not a raise) when the reference's own MAE is zero,
  since a zero-error reference denominator has no meaningful ratio.
- `rmse(frame, *, forecast_column="forecast") -> float`, `mae(frame, *,
  forecast_column="forecast") -> float`: plain error statistics over every
  row in `frame`, restricted to the single horizon `frame` holds (raises
  otherwise).
- `directional_hits(frame, prior_actuals) -> pandas.DataFrame`: one row per
  scoreable origin (`h`, `hit`, `counted`) saying whether the forecast's
  acceleration sign matches the actual's. Public since 2026-11-19 (HTM3
  review of PR #221, MEDIUM): previously lived as `benchmarks.harness`'s
  private `_directional_hits`, which this module imported -- the generic
  scorer depending on a benchmark-specific private helper inverted the
  layering this module's own docstring claims. `harness.py` now imports
  this definition instead, so the acceleration-sign rule stays singular
  with the dependency pointing the intended direction.
- `directional_accuracy(frame, prior_actuals, *,
  forecast_column="forecast") -> float`: reuses this module's own
  `directional_hits`, so the acceleration-sign definition stays singular
  across `evaluation` and `benchmarks.harness`; restricted to the single
  horizon `frame` holds (raises otherwise). `directional_hits` itself
  requires an `h` column and reads a column literally named `"forecast"`;
  `forecast_column` is renamed onto `"forecast"` internally before the
  call, so a caller scoring a differently-named column (e.g.
  `score_with_seed_dispersion(..., forecast_column="yhat")`) is not silently
  scored against a stale `"forecast"` column instead. NaN when no row is
  scoreable.
- `r_squared(y_true, y_pred) -> float`: a generic auxiliary R^2, not specific
  to CPI inflation forecasting; raises on a shape mismatch, no finite pair,
  or an EXACTLY zero-variance `y_true` (D-063's caveat). A near-flat but
  non-zero-variance target is not guarded against and can still return an
  extreme value.
- `ensemble_mean_forecast(seed_predictions, *, expected_seeds=OOS_SEEDS) ->
  pd.Series`: the per-origin mean forecast across seeds. Raises unless
  `seed_predictions` covers exactly `expected_seeds` (Amendment 4/#218/
  PR-15.6: 5 seeds out of sample, 3 for validation -- pass
  `expected_seeds=abacus_core.tuning.protocol.VALIDATION_SEEDS` there), every
  seed shares the identical origin index, and every seed is finite
  throughout; a partial ensemble (a missing seed, or one seed missing an
  origin) is never silently averaged as if it were complete.
- `SeedDispersion(ensemble_value, per_seed_values, dispersion)`,
  `score_with_seed_dispersion(metric_fn, seed_predictions, frame, *,
  forecast_column="forecast", expected_seeds=OOS_SEEDS) -> SeedDispersion`:
  the primary value scores the **ensemble-mean forecast**, not an average of
  each seed's own metric -- the two differ for any nonlinear metric.
  `expected_seeds` is forwarded to `ensemble_mean_forecast`, so the same
  seed-completeness requirement applies here. `dispersion` is the sample
  standard deviation (`ddof=1`) of each seed's own `metric_fn` value, `0.0`
  for a single seed when the caller explicitly declares
  `expected_seeds=(that one seed,)`. Raises if `frame` already carries a
  `"forecast"` column while `forecast_column` names something else (#226):
  this function writes the ensemble's and each seed's prediction into
  `forecast_column` and cannot see what column `metric_fn` itself reads, so
  an unbound metric (plain `mae` rather than
  `lambda f: mae(f, forecast_column="yhat")`) previously silently scored the
  stale `"forecast"` column under every seed and the ensemble alike instead
  of raising.
- `n_eff(frame, horizon) -> float`: A-14's `n_eff ~= T_oos / h`, reported
  alongside every significance statistic; matches
  `benchmarks.harness.comparison_table`'s own `n_scored / h` convention,
  generic over whichever already-scored frame the caller passes in. Raises
  for a non-positive `horizon`.
- `rank_ic(*args, **kwargs)`: raises `NotImplementedError` -- rank IC is V2
  scope (Task 6b.1.2); not implemented in V1.

### Tests

`tests/shared/test_evaluation.py` (56 cases): PR-19.1(a)'s own invariant --
the matched-horizon RW scored against itself over its own training window is
exactly 1.000 (floating-point tolerance) on every one of `blueprint_folds`'
104 folds at every horizon in `(1, 3, 6, 12)` -- plus `mase_denominator`'s
raise cases (no eligible row, zero scale, missing `h` column, a mismatched
horizon, the `target_known_at` publication filter actually changing the
scale, and the cutoff's own inclusive `<=` boundary pinned against strict
`<`), `mase_score`'s per-fold (never pooled) known-answer, missing-h,
missing-denominator, multi-horizon-raises, NaN-`fold_id`-raises and
negative-denominator-raises cases, plus two cases built specifically to kill
mutants the review's mutation testing found surviving (unequal denominators
so mean differs from a pooled ratio; a skewed fold set so mean differs from
median), `ratio_vs_reference`'s known-answer, zero-reference-MAE,
mismatched-row-set, missing-column, duplicate-row and
disagreeing-target-value cases, `rmse`/`mae`'s known answer and
multi-horizon-raises cases, `directional_accuracy`'s known answer,
no-scoreable-row, multi-horizon-raises and `forecast_column`-is-honored
cases, `r_squared`'s perfect/mean-prediction/shape-mismatch/zero-variance/
no-finite-pair cases, `ensemble_mean_forecast`'s averaging, empty-mapping,
partial-seed-set, missing-origin and non-finite-value raise cases,
`score_with_seed_dispersion`'s ensemble-mean-vs-averaged-per-seed-error
distinction, its sample-std dispersion, explicitly-declared-single-seed-zero,
partial-seed-set-raises and seed-index-vs-frame-index-mismatch-raises
cases, `n_eff`'s known answer, empty-frame, zero-horizon-raises and
negative-horizon-raises cases, `rank_ic`'s `NotImplementedError`, and
`Pr191bMonteCarloToleranceTests` (PR-19.1(b)'s synthetic Monte Carlo
tolerance band: 600 replications at each of three horizons, scored through
the full registered pipeline, checked against a closed-form band and shown
to have power against a known mis-scaling); plus (#226) `mase_training_sample_size`'s
shared-eligibility-mask and mismatched-horizon-raises cases, and
`score_with_seed_dispersion`'s stale-`"forecast"`-column-raises case (the
reported 9.0-vs-2.0 discrepancy) and its non-default-`forecast_column`-without-
a-stale-column case proving the guard does not block the legitimate usage.

---

## src/abacus_core/inference.py

Task 6b.2.1. The A-15 forecast-comparison significance battery (PR-16.1–16.7;
plan §3.8's D-6B.1–D-6B.7): for one selected model, case and arm, a registered
set of pairwise tests beside the metric, each on that pair's own overlap, each
with its own sample identity, HAC metadata and inferential-or-descriptive
status. Giacomini-White (GW) is the primary test for every benchmark
comparison. Clark-West (CW) is supplementary and registered for the AR/SARIMA
comparison only. Diebold-Mariano with the Harvey-Leybourne-Newbold correction
(DM+HLN) is supplementary and registered only where genuine non-nesting is
established: the full-pool XGBoost comparison, and UC-SV if supplied. All three
use squared error. Alpha is 0.10. h=6 is the sole gating horizon; h=1 and h=3
are inferential but never gate; h=12 is descriptive. Nothing here fits,
forecasts, tunes, or reads or writes a file. Compare is a pure function of the
frames it is given. Giacomini-White's p-value is a deterministic Kiefer-Vogelsang
(fixed-b) Monte Carlo of the scalar Wald under the production HAC kernel and
Gaussian white noise, keyed by `(T, L, overlap)` — not a caller RNG and not
D-024's Granger tables.

### Public API

- `ALPHA = 0.10`: the one registered level. `compare` takes no `alpha`
  argument; the report carries the level it was computed at, and
  `gating_verdict` refuses any other.
- `SUPPORTED_HORIZONS = (1, 3, 6, 12)`: the four registered horizons. Any other
  horizon raises rather than extrapolating the battery.
- `GATING_HORIZON = 6`: the only horizon `gating_verdict` accepts. It is the
  sole gating horizon (PR-15.5); h=1 and h=3 are inferential and h=12 is
  descriptive.
- `INFERENTIAL_HORIZONS = (1, 3, 6)`: horizons that may carry a win/loss
  verdict. Only h=6 also enters the operational gate.
- `DESCRIPTIVE_HORIZONS = (12,)`: h=12 reports its statistic and diagnostic
  p-value with `significant=None` and no win/loss label; a small h=12 p is
  never a significance claim.
- `FRAME_COLUMNS = ("fold_id", "h", "origin", "target_value", "forecast")`:
  the columns every member frame must carry. `origin` may be written on either
  month boundary and is normalised to the month's first day before pairing.
- `OPTIONAL_FRAME_COLUMNS = ("scored",)`: the optional boolean mask. When it is
  absent, scoreability is inferred from finite target and forecast; when it is
  present, an unscored row is excluded from the arithmetic even if its numbers
  are finite, and a scored row with a non-finite value raises.
- `DISPATCH`: the fixed benchmark-to-statistic table, never a caller option.
  GW is registered everywhere; CW only for `sarima`; DM+HLN only for `xgboost`
  and the optional `uc_sv`. There is no `nested=` flag, no caller-supplied
  statistic list and no fallback from CW to DM; an unknown id raises, and
  `uc_sv` is reported but never enters the gate.
- `LossLabel = Literal["squared_error"]`: the one loss label. It is a label,
  not a switch: no caller can select absolute loss or a different functional.
- `InferenceRole = Literal["primary", "supplementary"]`: GW is `primary`; CW
  and DM+HLN are `supplementary` and never substitute for GW.
- `StatisticName = Literal["giacomini_white", "clark_west",
  "diebold_mariano_hln"]`: the three registered statistics.
- `FIXED_B_DRAWS = 200_000`, `FIXED_B_CHUNK = 10_000`, `FIXED_B_SEED_BASE =
  20261120`: the textbook Kiefer-Vogelsang Monte Carlo for GW. Draw count and
  chunk match D-024; the seed base is distinct so the tables are not Granger's.
- `ReferenceDistribution = Literal["fixed_b_two_sided", "normal_two_sided",
  "normal_upper_tail", "student_t_two_sided"]`: GW uses `fixed_b_two_sided`; the
  upper tail is CW's alone; DM+HLN's Student t has T-1 degrees of freedom.
- `EstimabilityStatus = Literal["estimable", "not_estimable"]`:
  `not_estimable` means the sample cannot support the statistic at all, never
  that the two procedures are equivalent.
- `Verdict = Literal["win", "loss", "inconclusive", "not_estimable",
  "descriptive"]`: the five possible labels. CW has no `loss` branch because
  its lower tail is not tested; h=12 uses `descriptive`.
- `GateStatus = Literal["pass", "fail", "not_established"]`: `fail` means the
  conjunction was not met and does not establish inferiority;
  `not_established` is not "equivalent".
- `Period = Literal["synthetic", "validation", "test"]`: the report period.
  `synthetic` marks a fixture report; its gate verdict carries the explicit
  "not an empirical result" qualification.
- `mandatory_benchmarks() -> tuple[str, ...]`: the six mandatory benchmark ids
  in registry order, derived from `tuning.benchmarks.benchmark_catalogue` by
  lazy import and cached, so this module imports without the benchmark adapters
  or statsmodels. The registry order is pinned by a test; nothing is asserted
  at import time.
- `TestStatistic`: one pairwise test at one horizon, with its own paired-sample
  metadata (`n_obs`, `n_eff`, `hac_lags`, `long_run_variance`), its reference
  and degrees of freedom, its signed statistic, p-value, verdict and reason.
  GW's p-value is the textbook Kiefer-Vogelsang (fixed-b) Monte Carlo of the
  scalar Wald under the same HAC kernel as Omega, not a two-sided normal tail.
  It is not exact under
  arbitrary serial dependence, refit-induced parameter uncertainty, structural
  breaks or model selection, and it is not adjusted for the six mandatory
  comparisons. `mean_differential` is the
  test's own differential (the squared-loss difference for GW and DM+HLN, CW's
  adjusted difference for CW); `mean_squared_loss_difference` is always
  `mean(e_A**2 - e_B**2)`, where a negative value favours the model. A
  `not_estimable` record carries `None` in every numeric field, never a
  made-up p-value.
- `PairReport`: one model-benchmark pair at one horizon: coverage, two MASE
  families and the statistics. `sample_id` hashes the sorted paired
  `(fold_id, h, origin)` keys, so the metric and the statistics provably refer
  to the same rows. `*_mase_*` is `evaluation.mase_score` on the pair-restricted
  frame with one denominator mapping for both members (the gate's comparison);
  `*_own_*` is the same scorer on each member's own finite scored rows, a
  coverage-conditional description that is not comparable across pairs. The
  two families are never mixed. Missing rows stay visible in
  `missing_model_keys`, `missing_benchmark_keys` and `missing_fold_ids`, and a
  pair with no overlap reports `None` MASE, never zero. `notes` carries
  machine-readable tokens (`zero_overlap`, `calendar_gaps:N`,
  `incomplete_folds:N`) and never changes an arithmetic result.
- `BatteryReport`: the whole battery for one selected model, case and arm at
  one horizon. It is a record of what was computed, not a success declaration:
  apply `gating_verdict` separately. `provenance` is a tuple of pairs so the
  record stays hashable and immutable. `synthetic` is set from the period
  alone, so a synthetic report cannot masquerade as an empirical one.
- `PairGateReason`: why one mandatory pair did or did not satisfy the h=6
  gate. `mase_improvement` is `None` when the pair's MASE is unavailable, and a
  tie is `False`: the gate needs a strict improvement. `gw_estimable` and
  `gw_verdict` describe the primary test only; supplementary statistics never
  substitute for it. `paired_observations` and `required_origins` are the pair's
  overlap and design counts; the gate has no coverage floor.
- `GatingVerdict`: the registered h=6 conjunction. `pass` means the conjunction
  was met on the supplied report, not that the model is better on every
  estimand, because GW tests mean squared loss while the MASE half tests a
  median-of-folds absolute-error ratio; a MASE improvement with an inconclusive
  GW can coexist. `fail` means the conjunction was not met and does not by
  itself establish statistical inferiority. `not_established` is not
  "equivalent". A synthetic report carries the explicit "not an empirical
  result" qualification.
- `compare(frames, *, model_id, benchmarks, horizon, mase_denominators,
  required_origins, period, case, arm) -> BatteryReport`: the pure entry point.
  It validates its inputs before any arithmetic and raises `ValueError` with
  the model, horizon and key named for a malformed frame, a duplicate key or
  origin, a contradictory target, a row outside `required_origins`, or a
  non-finite or non-positive MASE denominator. Each comparison uses **that pair's** overlap
  of model-scoreable, benchmark-scoreable and required origins (PR-14.3/D-094),
  never a panel-wide intersection, so one poorly covered benchmark cannot
  shrink another pair. A *valid* pair with no overlap, too few observations, a
  degenerate variance or an unsupported HLN gap pattern returns a typed
  `not_estimable` statistic with its coverage intact rather than raising. An
  origin may be written on either month boundary and is normalised to the
  month's first day before pairing. The result is a record, not a verdict.
- `gating_verdict(report) -> GatingVerdict`: the six-mandatory-benchmark
  conjunction at h=6. It implements no scorer and accepts no detached caller
  boolean: each mandatory pair must show a strict median-of-folds MASE
  improvement and an estimable GW whose verdict is `win` at alpha 0.10. `fail`
  precedes `not_established`; a missing mandatory member is malformed, not a
  vacuous pass; a duplicate, an unregistered benchmark list, an alpha other
  than 0.10, a validation-period report, a horizon other than 6, or a mandatory
  pair whose `sample_id` is not a 64-character lowercase SHA-256 digest raises.
  The six ids are never required to agree: PR-14.3/D-094 intersect each pair on
  its own origins, so a real panel with unequal coverage carries several ids
  and is still gated. Supplementary CW/DM records never substitute for GW. A
  synthetic report may exercise the rule but carries the "synthetic - not an
  empirical result" qualification.
- `compare_arm_pair(model_frame, control_frame, *, model_id, control_id,
  horizon, mase_denominators, required_origins) -> PairReport`: one GW-only
  contrast between two graph arms (Arm 1 against Arm 4 or Arm 5) on their own
  paired origins, for PR-8.3's attribution verdict. It has no `DISPATCH` row,
  so CW and DM+HLN are not run and `gating_verdict` is untouched.
- `compare_panels(model_panel, benchmark_panel, *, model_mase_reference,
  benchmark_mase_reference, model_manifest, benchmark_manifest, model_id,
  benchmarks, horizon, required_origins, period, case, arm) -> BatteryReport`:
  the panel adapter over `compare` for persisted ST-GNN and benchmark panels.
  It performs no file I/O and no fresh cryptographic verification: the
  caller's verified readers own that, and a manifest handed to it is a
  description, not a proof. A panel checksum proves consistency, not that a
  forecast was the mean of a complete five-seed ensemble. The two freezes are
  legitimately different digests and are never compared to each other. The
  model panel must hold exactly one `model_id` and every row's requested
  case/arm; the benchmark panel's rows are written with `case="cpi_only"` and
  `arm="arm1"`, a writer convention the adapter ignores. A `smoke` manifest
  maps to report period `synthetic` and to nothing else. MASE scales are merged
  over the union of the two references' `(fold_id, h)` keys; a shared key must
  carry exactly the same scale. The returned record's `scope` is
  `panel/<period>/<case>/<arm>/h=<horizon>` and its `provenance` gains both
  panel digests and row counts, sorted by key.

### Invariants

- The module is pure: it fits nothing, tunes nothing, reads no file, writes no
  file and draws no random number. The one deferred import is the benchmark
  registry, which only names ids.
- Pairing is per pair. Every statistic and every pair-restricted MASE uses the
  intersection of that pair's scoreable model rows, scoreable benchmark rows
  and the design's required origins. There is no panel-wide common set and no
  model's shortfall removes an origin from another pair's headline sample.
- At a shared `(fold_id, h, origin)` key the two members' `target_value` must
  agree to `atol=1e-12` with `rtol=0`; contradictory targets raise rather than
  averaging. A frame may not repeat a `(fold_id, h, origin)` key, and one
  monthly origin may not sit under two fold ids at one horizon.
- Origins accept exactly a month boundary: the first or the last day of a
  month, timezone-naive. Both spellings are normalised to the month's first
  day before the duplicate checks, pairing, coverage and `sample_id`, so a
  month-end frame and a month-start frame over the same months produce the
  identical report. A mid-month date raises, naming the value.
- The loss is squared error for all three tests. CW's adjustment is
  MSPE-specific and is never applied to GW or DM. GW tests mean squared loss,
  not the median-of-folds MASE functional; the two estimands can disagree in
  sign, and MASE stays a separate gate requirement with its own denominator.
- The HAC variance is a Newey-West scalar with
  `L = max(h-1, floor(4*(T/100)^(2/9)))`, fixed in advance. Lags `1 .. h-1`
  enter at weight 1 (the known MA overlap of h-step losses); lags beyond that,
  up to `L`, keep the Bartlett taper `1 - j/(L+1)`. When `L = h-1` the kernel
  is fully truncated. A lag of `j` means `j` calendar months, not `j`
  surviving rows; every autocovariance keeps the `1/T` denominator over the
  observed count; a gap removes pairs rather than shifting them together. The
  observed-pair sum is implemented by placing centred residuals on the dense
  monthly grid with unobserved slots zero, an algebraic rearrangement, not
  imputation. Leading and trailing trimming is fine while the retained months
  are consecutive. A negative sample autocovariance at full weight can make
  Omega non-positive; that is refused, never floored. A non-rejection is not
  evidence of no difference.
- HLN assumes an evenly spaced h-step sample: a pair with an internal missing
  month reports `not_estimable` with reason `irregular_hln_sample` rather than
  compressing time.
- A valid pair is `not_estimable`, with a named reason and no numeric claim,
  for fewer than three observations, `T <= L+1`, a calendar span shorter than
  `L+1`, a non-finite or non-positive long-run variance, or a variance
  numerically indistinguishable from zero at the sample's own scale. A
  zero-overlap pair keeps its coverage and reports `zero_overlap`. No epsilon
  is added and no degenerate sample is reported as significant.
- GW and DM+HLN are two-sided: the sign of the rejection carries the direction.
  CW is read upper-tail only; its lower tail is never turned into a loss. The
  one tail-aware guard applies this to every statistic, and h=12 overrides it
  to `descriptive` with `significant=None`.
- The dispatch is a fixed table. There is no `nested=` parameter, no
  caller-supplied statistic list and no fallback from CW to DM; an unknown
  benchmark id raises rather than guessing. `uc_sv` is optional and never
  enters the gate.
- The gate is the h=6 conjunction over the six mandatory benchmarks: a strict
  median-of-folds MASE improvement and a directionally favourable GW rejection
  at alpha 0.10 for every one. A tie is not a beat; `fail` precedes
  `not_established`; a missing mandatory member is malformed, not a vacuous
  pass; the six pairs carry their own sample ids and need not share one, so
  unequal coverage gates normally while a malformed id is refused; a
  validation-period report is refused; a synthetic report carries the explicit
  qualification.
- `n_eff = T_oos/h` is reported beside every estimable statistic and is never
  used as `T` in the standard error, which divides by the observation count.
  p-values are unadjusted for multiplicity: Holm and the model confidence set
  are V5 scope.
- A panel manifest's period is the report period's source. Both manifests must
  record one and agree; `smoke` maps to `synthetic` and to nothing else; a
  `validation` or `test` manifest must equal the requested period. The two
  panel freezes are recorded, never compared.

### Tests

`tests/shared/test_inference.py` (108 cases) pins the numeric core and the
public contract: the Bartlett LRV against exact rationals and an independent
pair-sum loop, the untapered overlap weights versus Bartlett, the registered bandwidth and its floor, the calendar-pair rule
and misaligned positions, GW/DM+HLN/CW against their definitions and their
tail behaviour, the degenerate samples they refuse, numerical edge cases, the
per-pair invariance that one badly covered model cannot change another pair,
the alignment refusals (duplicate keys, one origin under two folds,
contradictory targets, null or non-integral keys, mixed horizons, rows outside
the design, self-comparison), scoreability and the pair-bound MASE, `n_eff`,
the fixed dispatch and the tail-aware guard, the h=6 gate truth table and its
precedence, the three malformed-report refusals (missing mandatory, registry
mismatch, duplicate), sparse mandatory coverage with exposed paired/required
counts, the descriptive h=12 status, the month-start/month-end origin
convention (the same months in either spelling give the same `sample_id` and
statistics; a mid-month date raises; the notebook's real month-end geometry
from `timing.build_monthly_folds` is accepted), and the panel adapter's
projection, scope, period resolution, MASE-union, provenance and freeze
handling.

`tests/heavy/test_inference_calibration.py` (7 cases, heavy tier only) is the
pre-result finite-sample calibration: R=2000 Monte Carlo replications per
design at each horizon, reporting null size with a 95% Wilson interval, power,
the CW nested check and the calendar-gap diagnostic, and asserting that the
plan's pre-result alarm for h=6 GW does not fire. Named `nonpositive_long_run_variance`
refusals are allowed and bounded (at most 1% of R at h=6; at most 47 of 2000
for Clark-West at h=12, the observed maximum on a full R=2000 run); size is
still reported over all replications. It establishes that the
registered tests are not obviously mis-sized on those designs; it is not a
proof of universal validity.

---

## src/abacus_core/reporting/

Reporting layers over the scoring code. They filter, label and tabulate what
`inference` and `evaluation` compute, and compute no statistic or metric of
their own. A subpackage for the same reason `abacus_core.model` is one (D-036):
`materialize._source_digest` hashes the top-level `abacus_core/*.py` files
only, so nothing here can stale the `data/derived-v5` manifests. The
`tuning.bundle` code digest covers every file under `abacus_core` and does
move when a file here changes (D-102).

### reporting/stratified.py (Task 6b.2.5)

Target-date stratified reporting (PR-17.1, A-16 b) and the n_eff tables
(PR-15.5, PR-16.6). It cuts already-scored forecast frames to a date window,
calls `inference.compare` once per horizon and stratum, calls the `evaluation`
metric functions on the same paired rows, and labels the result. It fits
nothing, reads no file and changes no model, metric or gate verdict. The
target month is the origin month plus `h` months. Inside a stratum the
median-of-folds MASE weights a fold cut by the window edge like a whole fold,
so a stratum's MASE is descriptive.

The methodology owner ruled on four questions on 2026-11-24 (D-102). Three are
fields of `Rulings`, each defaulting to the ruled value: DM+HLN on the trimmed
arm is reported `not_estimable`, validation-period strata are reported
separately, and this layer owns the refusal of a stratum at the gate. A caller
can pass another option; `"unresolved"` raises `RulingPending` on the path that
depends on the field. The fourth ruling sets the trimmed arm's sample: the
whole sample, with the 2020-2025 stratum also shown trimmed, which is what a
trimmed call on the target basis reports when no strata are named. On the
origin basis, where the trim can reach an origin window before 2020, it reports
the whole sample and all three windows. A validation-period table
carries `VALIDATION_NOTE` on every row, and a table holds one period.

### Public API

- `Basis = Literal["target", "origin"]`: which month a window is applied to.
- `TrimmedDmHln`, `ValidationStrata`, `StratumRefusalOwner`: the option sets of
  the three `Rulings` fields, each `"unresolved"` plus its two options.
- `Stratum(name, first_month, last_month)`: a named inclusive window of
  calendar months; `None` leaves a side open. Refuses a name holding `/` or
  `=`, a bound that is not the first day of a month, and reversed bounds.
- `TARGET_STRATA`: the three PR-17.1 windows, `2000-2007`, `2008-2019`,
  `2020-2025`.
- `ALL_MONTHS`: the open window, so the trimmed arm can be reported on the
  whole sample.
- `TRIMMED_ARM_STRATA`: `ALL_MONTHS` and the `2020-2025` window, the strata of
  the trimmed arm on the target basis. The other two target windows hold none
  of the trim months.
- `TRIM_FIRST_MONTH`, `TRIM_LAST_MONTH`: 2020-03 and 2020-08, the PR-17.1 trim,
  inclusive.
- `PRIMARY_BASIS = "target"`, `SECONDARY_BASIS = "origin"`: PR-17.1's order.
- `NOT_ESTIMABLE`, `NOT_APPLICABLE`, `NOT_AVAILABLE`: the three literals
  `render_table` writes where a value is absent.
- `VALIDATION_NOTE`: the `period_note` of every validation-period table row. It
  says the forecasts were used in tuning and exist only for the reduced
  validation matrix (PR-18.5).
- `Rulings(trimmed_dm_hln="not_estimable", validation_strata="report_separately",
  stratum_refusal_owner="reporting_layer")`: the three switches, defaulting to
  the rulings. An unknown option raises `ValueError`.
- `RulingPending(RuntimeError)`: raised when a code path depends on a switch
  set to `"unresolved"`. The message names the field and its two options.
- `PairMetrics`: the `evaluation` metrics for one pair on that pair's paired
  rows: `n_obs`, `n_eff`, RMSE and MAE for both sides, the MAE ratio, and
  directional accuracy when `prior_actuals` was supplied. A metric with no
  value is `None`.
- `StratumReport`: one stratum at one horizon. `pairs` are
  `inference.compare`'s own `PairReport` records; `label` reads
  `stratum=<basis>:<name>/sample=<full|trimmed>` and `scope` ends with it;
  `provenance` names this module as `source` and `inference.compare` as
  `scorer`. It is a separate type from `BatteryReport` and holds none.
- `with_target_month(frame) -> pd.DataFrame`: a copy with `target_month`, row
  by row, so a stacked multi-horizon panel works. Refuses a mid-month, null or
  timezone-aware origin, a non-positive or non-integral `h`, and a frame that
  already carries the column.
- `stratum_rows(frame, stratum, *, basis, trimmed) -> pd.Series[bool]`: the
  rows inside the window on the chosen basis. `trimmed` drops rows by target
  month on either basis.
- `compare_strata(frames_by_horizon, *, required_origins_by_horizon, model_id,
  benchmarks, mase_denominators, period, case, arm, strata=None,
  basis=PRIMARY_BASIS, trimmed=False, prior_actuals=None, rulings=Rulings())
  -> tuple[StratumReport, ...]`: for each horizon and stratum, cuts every
  frame and the required-origin design to the stratum and calls
  `inference.compare` once. One call covers one period. `strata=None` means
  `TARGET_STRATA` on the full sample; on the trimmed arm, `TRIMMED_ARM_STRATA`
  on the target basis and `ALL_MONTHS` plus `TARGET_STRATA` on the origin
  basis. Raises `RulingPending` for a validation-period call or a trimmed call
  with a DM+HLN benchmark when the matching switch is set to `"unresolved"`.
- `as_battery_report(report, *, rulings=Rulings()) -> BatteryReport`: the one
  place a stratum report could become a gate input. It raises under every
  setting: `ValueError` under `"reporting_layer"` (the default),
  `RulingPending` under `"unresolved"`, `NotImplementedError` under `"gate"`.
- `statistics_table(reports) -> pd.DataFrame`: one row per significance
  statistic, `n_eff` in the column after `p_value`, and an `inference` column
  reading `descriptive` at h = 12. The last column, `period_note`, is
  `VALIDATION_NOTE` on a validation-period table and `not_applicable`
  otherwise. Reports from two periods raise `ValueError`.
- `metrics_table(reports) -> pd.DataFrame`: one row per pair with the
  pair-bound MASE from `compare` and the `PairMetrics` fields, with the same
  `period_note` column and one-period rule.
- `render_table(table) -> pd.DataFrame`: the table as text with no blank cell.
  `None`, NaN and empty text become the matching literal; an infinite number
  raises.
- `write_table(table, path) -> None`: writes the rendered table as CSV and
  raises `FileExistsError` on an existing path.

### Invariants

- **One scorer.** Every statistic comes from `inference.compare` and every
  metric from `evaluation`; `_pair_metrics` raises if its paired row count
  differs from the pair's `paired_observations`.
- **A stratum report never gates.** `inference.gating_verdict` raises
  `gating_verdict requires a BatteryReport` on a `StratumReport`, and the
  unstratified report over the same rows is still accepted.
- **n_eff with every statistic.** `statistics_table` refuses an estimable
  statistic without `n_eff` and a not-estimable one without a reason. Inside a
  stratum `n_eff` is that pair's paired rows in the stratum divided by `h`.
- **The trim is by target month** on both bases (PR-17.1).
- **Periods are never pooled.** `compare_strata` takes one `period` per call,
  and a table refuses reports from two periods (PR-14.3).
- **A validation table says what it is.** Every row of one carries
  `VALIDATION_NOTE` (D-102, ruling b).

### Tests

`tests/shared/test_reporting_stratified.py` (synthetic frames only) and
`notebook/tests/test_stratified_reporting_cell.py` (the notebook cell, flag
off and on).

## src/abacus_core/attribution.py

Task 6b.2.4 (#87). The read-only PR-8.3 attribution verdict: whether Arm 1
"beats" each graph control. The owner-confirmed reading is PR-1.5's per-pair
conjunction, applied to each control independently and reported per
supervision case — at h = 6 Arm 1 must have a strictly lower adjusted
median-of-folds MASE **and** a directionally favourable Giacomini–White
rejection at the registered 10% level. Nothing new is estimated here: the
metric is `evaluation`'s A-14 scorer on the shared matched-random-walk
denominator, and the test is #225's landed GW, reached through
`inference.compare_arm_pair`. This module only binds already-persisted panels
to that rule.

The caller has already read the panels and their manifests (for example with
`model.artefacts.read_panel`), the design's required origins and the shared
MASE reference. The module performs **no file I/O, no fitting, no GPU work, no
Granger work and no fit callback** — it is a pure function of the frames,
manifests and identity claims it is handed. A smoke or validation panel is
refused rather than reported as an empirical attribution.

### Public API

- `ArmName`, `ControlArm`, `AttributionVariantLabel`, `GraphKey` (the
  `(horizon, fold_id, floor)` triple), `ARM_ORDER`, `CONTROL_ARMS`,
  `ARM_MODEL_IDS` (`stgnn`, `stgnn-arm4`, `stgnn-arm5`), `CASES` (both
  supervision arms, never a subset — dropping one would be selecting the
  better case) and `LOW_CHANGE_THRESHOLD = 0.5`.
- `class ArmPanel(arm, panel, manifest, node_ids, seeds)`: one already-read
  arm panel plus the identity its reader verified. The panel already carries
  the five-seed ensemble mean (A-14: average the seeds' predictions first,
  then score once), so every row is scored exactly once. Complete seed
  lineage and node order are not recoverable from the panel bytes, so the
  caller declares them, and a claim that disagrees with the registered
  expectation is refused rather than ignored. The manifest must be the
  verified **test-period** panel manifest — exactly the persisted key set,
  a 40-character commit, SHA-256 digests and a row count that matches the
  frame.
- `class ArmCoverage(arm, rows, scored, excluded)`: one arm's in-scope rows
  at one `(case, h)` with its declared exclusions — an unscored row is a
  declaration, not a missing forecast.
- `class PairAttribution(case, horizon, model_arm, control_arm, report, gw,
  adjusted_mase_delta_median, adjusted_mase_delta_mean, gate_reasons)`: one
  Arm 1 vs one control at one `(case, h)`. `report` is the landed
  `PairReport` with its own coverage, pair-bound adjusted MASE, paired
  `sample_id` and GW record bound to the same keys. The deltas are
  `control − Arm 1`, so a positive value means Arm 1's adjusted MASE is
  lower. `gate_reasons` carries the bare #225 reason tokens — advisory at
  h ≠ 6, the gate input at h = 6.
- `class CaseAttribution(case, horizon, members, pairs, gate, gate_reasons)`:
  one case at one horizon — both contrasts, each on its own intersection,
  and at h = 6 its gate. `gate` is `None` at every other horizon; a variant
  that excludes every origin of a cell reports no pairs, `not_established`
  and `no_required_origins`, so it can never manufacture a pass.
- `class AttributionVariant(label, excluded_keys, cases)`: the headline
  result or one descriptive sensitivity variant over it, with the graph keys
  it dropped so a reader can reproduce it.
- `class AttributionReport(period, freeze_digest, cases, horizons, headline,
  excluding_degenerate, excluding_low_change, degenerate_keys,
  low_change_keys, changed_fractions, low_change_threshold, provenance)`:
  the artifact. `provenance` is a tuple of pairs so the record stays hashable
  and immutable; `changed_fractions` restates the caller's preflight input as
  sorted `(horizon, fold_id, floor, fraction)` rows.
- `evaluate_attribution(*, arm1, arm4, arm5, mase_reference,
  required_origins, selected_floors, degenerate_keys, changed_fractions,
  horizons=SUPPORTED_HORIZONS, expected_seeds=OOS_SEEDS) ->
  AttributionReport`: the entry point. `arm1` is the model and
  `arm4`/`arm5` the controls; `mase_reference` is the shared matched-RW
  denominator (`fold_id`, `h`, `scale`) so every arm is on one scale;
  `required_origins` is the design's own key frame from the timing geometry,
  never derived from panel rows. It validates the three panels' identity
  (one freeze, node order, configuration, period and complete seed lineage),
  the reference's coverage, the required origins and the graph-key inputs,
  then returns the headline and both sensitivities. It raises `ValueError`
  naming the offending arm, manifest field or key instead of returning a
  partial result that could be read as a pass.

### Invariants

- **Pair-specific coverage.** For each `(case, h)` the two contrasts are
  evaluated independently: Arm 1 vs Arm 4 on the intersection of both arms'
  scoreable rows with the required origins, then Arm 1 vs Arm 5 on its own.
  There is no three-way complete-case filter and no pooling across cases or
  horizons, so one arm's missing origin cannot shrink another contrast.
- **The GW-only arm pair.** `inference.compare_arm_pair` reuses the landed
  pair calculation with an explicit GW-only statistics override: an arm pair
  has no `DISPATCH` row, no CW role and no DM+HLN role, and the six-benchmark
  `gating_verdict` is untouched. Arm 1 is the "model" argument and the
  control the comparator, so the loss differential stays
  `err_model**2 − err_benchmark**2` and a negative signed GW statistic
  favours Arm 1.
- **Status by horizon.** h = 1 and h = 3 are inferential but issue no gate
  verdict; h = 12 is descriptive only; h = 6 alone is eligible for the
  attribution gate. At h = 6 a case passes only when **both** contrasts show
  a strict MASE win and a favourable GW verdict. The vocabulary is #225's:
  an evaluable non-improvement (including a tie) or a significant loss is
  `fail`; absent common estimates, an inconclusive or non-estimable GW is
  `not_established`; `fail` takes precedence (`_FAILING_PAIR_REASONS` is
  imported, not re-typed).
- **Selected floors key the graph.** `selected_floors` maps `(horizon, case)`
  to that cell's frozen df floor, as read from the freeze by the caller and
  never inferred from a panel. The design keys are
  `(h, fold_id, selected_floors[(h, case)])`, because the two cases can
  select different floors at the same `(horizon, fold_id)`, so one case's
  floor never substitutes for the other's.
- **Degenerate and low-change variants never gate.** The caller supplies the
  degenerate keys and every key's changed-edge fraction from the rewire
  preflight. The headline is reported over every key; it is reported again
  with degenerate keys excluded and again with low-change keys (fraction
  under 50%) excluded. Those variants are descriptive: they never replace
  the headline and never gate, and every degenerate key is flagged.

### Tests

`tests/shared/test_attribution.py` (37 cases, four classes):
`AttributionGateTests` pins the h = 6 conjunction — both wins pass, either
MASE tie or loss fails, an unresolved or non-estimable GW cannot pass, `fail`
beats `not_established`, h = 1/3 report without a verdict and h = 12 is
descriptive — plus the MASE and GW sign conventions;
`AttributionCoverageTests` pins pair-specific coverage (one contrast's
missing origin does not shrink the other), the per-arm counts, the declared
exclusions and both cases reported without pooling;
`AttributionVariantTests` pins the degenerate and low-change variants, that
they never replace the headline and never gate, and the flagged keys;
`AttributionRejectionTests` refuses a smoke or validation panel, a malformed
or partial manifest, an incomplete seed lineage, a wrong freeze or node
order, a missing reference row, a non-positive denominator, a graph key
outside the design and a requested key without a changed fraction.

---

## src/abacus_core/tuning/

The Tasks 6a.1.1–6a.1.3 validation subpackage: the approved search protocol
and its execution engine (6a.1.1), the literal candidate registry with the
graph and benchmark adapters (6a.1.2), and the freeze record with its policy
guards and OOS handoff (6a.1.3). A subpackage for the same reason
`abacus_core.model` and `abacus_core.benchmarks` are ones (D-036): nothing
below reads a file, acquires data or writes derived data, so no module here
can stale a `data/derived-v5` manifest.

What runs is DU-007's baseline search and nothing else: the tuned settings,
candidate values, retention rules and stopping rule are that row's, and the
approved source is the owner-approved versionFINAL search specification. The
three plan records are data, so a de-escalation would be a record swap behind
the human gate of specification Section 12, not a second code path — and both
de-escalation records are inactive and refused. Nothing in this subpackage
acquires provider data or builds canonical inputs on its own: the canonical
quarterly fold path, as-of histories, and Arm-1 representation live in
`asof_history.py`, `arm1_graph.py`, and `phase3_build.py`, and the readiness
functions refuse by name when no `CanonicalInputs` (or `PairFamilyInputs`) is
supplied rather than returning a stand-in (real validation runs pass a verified
bundle written by `6a.PREGATE2` via `tuning/bundle.py` and `run-validation
--inputs`). The DU-015
power screen is `power_screen.py` (`TypedEdge`, `PowerGraphRecord`,
`FeasibilityReport`, `power_reference`, `power_namespace`, `power_screen_fold`,
`run_power_family`, `build_power_raw_pairs`, `select_power_family`,
`build_power_graph`, `build_power_graphs_for_floors`, `feasibility_mde`, `feasibility_gate`). Arm 4's
per-relation merge is `combine_typed_edge_index`. The v1.1 / v2.1 lists are
`power_registry.py` (`SCREEN_POLICY`, `V11Cell`, `V11Registry`,
`neural_stage_profile_ids`, `neural_stage_ids`, `v11_baseline_id`,
`cross_new_ids`, `build_v11_registry`, `v11_registry_digest`,
`v21_cell_settings`, `build_v21_registry`, `v21_registry_digest`,
`pass2_id_at_floor`, `floor_cross_ids`). The unlaunched launchers are
`power_launch.py` (`V11Selection`, `V21Selection`, `report_v11_budget`,
`report_v21_budget`, `run_v11_validation`, `run_v11_test`,
`run_v21_validation`, `run_v21_test`, `v21_union_winner`,
`power_test_graph_manifest_row`).

### tuning/\_\_init\_\_.py and tuning/\_\_main\_\_.py

The package `__init__.py` is a docstring only; importing the package binds no
plan, no registry and no CLI. `__main__.py` is the entry point for
`python -m abacus_core.tuning`, which delegates to `tuning.cli.main`.

### tuning/protocol.py — Task 6a.1.1

The immutable search-plan records and the validation-time access boundary.
This module owns the *data* of the approved search — the eight cells, the
three approved ladder records and the arithmetic that turns a record into a
fit budget — and no candidate table, no fold geometry and no model code. The
budget is data rather than control flow: no module may hardcode 24,000, 40,
3, 22 or 200 as a control value.

- `PLAN_SCHEMA = "abacus-tuning-search-plan-v1"`, `HORIZONS = (1, 3, 6, 12)`,
  `SUPERVISIONS = ("cpi_only", "forecast_all")`,
  `VALIDATION_SEEDS = (0, 1, 2)`, `OOS_SEEDS = (0, 1, 2, 3, 4)` (three tuning
  seeds and five OOS seeds are separate named constants, never one list),
  `FIRST_TEST_FOLD_ID = 40`, `VALIDATION_FOLD_IDS = tuple(range(40))` and
  `APPROVED_DIGESTS`, the three record digests the engine accepts.
- `class Cell(horizon, supervision)`: one `(horizon, supervision)` tuning
  cell, with `cell_id` (`h1-cpi_only`, …) as the stable string form.
  `all_cells()` returns the eight in canonical order.
- `class Round(folds, seeds, configs)`, `class CrossBlock(head_specs,
  neural_profiles, df_floors, reused_combinations)` (with `combinations` and
  `additional_combinations`, 12 and 10 for the approved block) and
  `class Inheritance(child, source)`: the record's parts.
- `class SearchPlan`: `name`, `active`, `cells`, `rounds`,
  `finalists_per_cell`, `inheritance_map`, `cross_block` and a `digest`
  computed in `__post_init__` from the canonical JSON payload, so a changed
  field is a new digest. Rounds must nest (each keeps every earlier seed and
  cannot drop folds). `validate(extra_digests=())` refuses any digest outside
  `APPROVED_DIGESTS`. The only extra digest that counts is
  `SearchPlan.v2_light().digest`, and only when the caller passes that digest;
  a plan cannot admit itself by handing in its own hash. `require_active()` additionally refuses an inactive
  record, and `to_dict()` emits the payload plus the digest.
  `SearchPlan.baseline()` is the active record (one round, 40 folds, seeds
  0–2, 200 configurations, digest `dcea3099…6f81`, 24,000 fits);
  `SearchPlan.v2_light()` is the same shape under the name `arm1-v2-light`, so
  its digest differs; `SearchPlan.scenario_1()` (`324c8b43…5aa5`, 11,760 fits) and
  `SearchPlan.scenario_2()` (`08de3267…ff27`, 5,880 fits, four h = 3/h = 6
  cells with h = 1 and h = 12 inheriting) are the inactive de-escalation
  records.
- `compute_fit_count(plan, configs_per_cell=None) -> int`: one fit is one
  configuration × one fold × one seed; the recorded per-round configuration
  ceiling is verified against a per-cell inventory when one is supplied, which
  is what proves the budget is data-driven. `retained_count(plan, previous,
  *, final_round)` applies the halving rule with its finalist floor and never
  jumps to one candidate. `round_fold_ids(round_)` derives the evenly spaced,
  nested fold subset from the round's own fold count.
- `class Readiness(state, reasons)` and `plan_readiness(plan)`: `ready` only
  for an approved, active record.
- `ensure_validation_boundary(fold_ids, *, label_endpoints=())`: refuses a
  test-period fold id (≥ 40) and any label endpoint after
  `VALIDATION_LABEL_BOUND` before it is exposed, rather than computing it and
  masking it later.
- `scoring_membership(folds, horizon, *, label_bound=VALIDATION_LABEL_BOUND) ->
  timing.ValidationTrim`: PR-3.14's *whole-quarter* trim and nothing else — it
  delegates to `timing.scoreable_validation_origins`, then validates the answer
  against the geometry it was given (every scored position is a supplied fold's
  forecast origin, every scored origin is that grid month's end, no scored fold
  is a test fold). It is the set of origins that may enter
  `pooled_ensemble_mse`, so at h = 1 it holds 117 origins ending 2009-09 and not
  the 119 a per-origin label-endpoint cutoff would keep.
- `scoring_fold_masks(membership, folds) -> dict[int, tuple[bool, ...]]`: that
  membership as one boolean mask per scored fold, aligned to the fold's
  `test_positions` order. A fold the trim leaves out has no key, so it is never
  scored; a scored fold's mask is what a runner's own mask is intersected with.
  Fold geometry is read, never altered.

### tuning/registry.py — Task 6a.1.2

The literal approved candidate tables and the canonical registry digest.
Every row is transcribed from the versionFINAL specification: A.7.1's six
head profiles, A.11.1's twelve neural profiles and six forecast-all
additions, A.3's three residual-df floors, C.4's six bridge rows, C.5's four
SARIMA order rules and C.6's thirteen XGBoost profiles. It is not a search
space — there is no range object, sampler, prior or generic option dictionary;
a candidate is a row, and the row's values are the ones the specification
prints. It is not a fitter either: nothing here reads a file, acquires data or
imports a model.

- `class HeadProfile(candidate_id, short_lag_count, volatility_window)` (A1–A6),
  `class NeuralProfile(candidate_id, learning_rate, width, shared_dropout,
  epochs)` (N1–N12), `class ForecastAllProfile(candidate_id, base_neural_id,
  lambda_weight)` (F13–F18), `class BridgeProfile(candidate_id, cpi_ar_lags,
  market_lag_count)` (B1–B6), `class SarimaRule(candidate_id, order_rule)`
  (S1–S4) and `class XGBoostProfile(candidate_id, learning_rate, trees, depth,
  min_child_weight, lags_per_node)` (X1–X13): frozen rows with immutable
  string ids, so a caller cannot rename a row in place.
- `HEAD_PROFILES`, `NEURAL_PROFILES`, `FORECAST_ALL_PROFILES`,
  `DF_FLOORS = (15, 20, 30)`, `BRIDGE_PROFILES`, `SARIMA_RULES`,
  `XGBOOST_PROFILES` and `FIXED_CONSTANTS`: the tables, in specification order.
- `class FixedConstant(name, value)`: DU-007's fixed controls as typed rows —
  `GRANGER_LAG_COUNT = 6`, `FOURIER_ORDER = 2`, `BH_Q = 0.05`,
  `FALLBACK_MIN_OBSERVATIONS = 30`, the fixed-b and bandwidth rules, the
  architecture outside hidden width, the head ratios and decays, AdamW,
  full-batch constant-schedule training with no clipping, mean aggregation,
  the three validation and five OOS seeds, `BASELINE_HEAD_ID = "A4"`,
  `BASELINE_NEURAL_ID = "N9"`, `INITIAL_DF_FLOOR = 30`,
  `CPI_ONLY_LOSS_WEIGHT = 0.0`, `FORECAST_ALL_BASE_LOSS_WEIGHT = 0.2` and
  `SARIMA_FALLBACK_RULE = "S1"`.
- `registry_digest(*, heads=HEAD_PROFILES, …) -> str`: SHA-256 over the
  canonical JSON of every table plus the fixed constants — no `repr`, no
  timestamps, no paths — computed on each call from the arguments, which is
  what lets a test prove a one-field mutation moves it. The committed value is
  `7f39ad8bfe56601a5f84491f894251d47d90358c95b9b7dea4b6cbcf3ca08ecb`, recorded
  in DU-007.
- `render() -> str`: the human-readable tables `python -m abacus_core.tuning
  registry` prints.

### tuning/selection.py — Task 6a.1.1

The two selection rules, and the only place either lives. Neither function
knows which candidate is the default, so neither can prefer it.

- `pooled_ensemble_mse(predictions, labels, mask=None, *,
  expected_seeds=VALIDATION_SEEDS) -> float`: average the seed predictions at
  each scored origin *first*, square against the label, then average over the
  scored origins. Averaging seed-specific MSEs would be a different,
  non-registered estimand. `mask` is one shared scored-origin set, or a
  per-seed mapping that must agree across seeds; it raises for a missing or
  unexpected seed, differing shapes, non-finite values at a scored origin, or
  no scored origin at all.
- `class CandidateEvaluation(Protocol)` and `class Evaluation(candidate_id,
  loss, complete)`: what the selector reads.
- `select_min_mse(evaluations) -> str`: the lowest loss over the whole
  evaluated union, ignoring incomplete configurations, with exact ties broken
  by the preassigned candidate id. No one-standard-error rule, no near-tie
  tolerance, no complexity index and no default preference.

### tuning/candidate_ids.py — Tasks 6a.1.1, 6a.1.3

The staged candidate-id grammar and the profile-lambda rule, in one place
because two modules decode the same ids: the staged search generates them and
the freeze has to accept the id the search actually returned. Two literals
drift, and a search winner the freeze cannot parse is a freeze that refuses a
legal selection — which is what happened when the search emitted `I-N9` and the
freeze expected `I-A4-N9`.

- `INITIAL_PROFILE_ID`: `\AI-(?P<neural>[NF][0-9]+)\Z` — an initial profile is
  `I-<profile>` (`I-N9`, `I-F15`) and never `I-<head>-<profile>`, because the
  initial-profile stage evaluates every A.11.1 row at the baseline A4 head and
  df floor 30, so the id chooses neither.
- `profile_lambda(profile_id, supervision) -> float`: an `N` row runs at the
  arm's baseline weight (0 CPI-only, 0.2 forecast-all); an `F` row carries its
  own lambda and is refused outside the forecast-all arm.
- `base_neural_id(profile_id) -> str`: the `N` row behind a profile id, since an
  `F` row is an `N` row at another lambda.

### tuning/search.py — Task 6a.1.1

The one execution path for the three approved records. `run_plan` reads the
rounds, the round's fold and seed subset, the finalist count and the halving
rule from the active `SearchPlan` and does not know which record it is
running, so the baseline's single full-fidelity round and a three-round ladder
traverse the same statements. `run_staged_search` sits above it and owns the
DU-007 sequence — head screen, initial profiles, cross-block, union selection —
while `run_plan` stays the only fold/seed fitter. No candidate *table* and no
graph adapter live here: the tables come from `tuning.registry` and the runner
is injected, so the orchestration is exercised with a cheap deterministic
synthetic runner and later with the real fold fit.

- `class ResultRecord(cell, config_id, seed, folds, predictions, labels, mask,
  complete)`: one fit's origin-aligned output.
- `class FoldRunner(Protocol)`: the injected `fold_windows(horizon)` geometry
  and the `run(cell, config_id, seed, folds) -> ResultRecord` seam, called once
  per fold so a later fidelity round can reuse an earlier fit. A raised failure
  stops the run rather than being converted into a score. The engine derives
  scoring membership from `fold_windows`, so a runner cannot choose its own
  scored origins.
- `class ResultKey(policy_digest, registry_digest, code_digest, cell,
  config_id, seed, fold_id)` and `class ResultCache`: every fit-relevant input
  of one result. A repeated key is reused only when all of them match, so a
  changed policy, registry, code version, cell, candidate, seed or fold is a
  different key rather than a silently reused number. `UNRESOLVED_REGISTRY_DIGEST`
  and `UNRESOLVED_CODE_DIGEST` are the explicit placeholders used until those
  digests are wired in.
- `class RetentionRule(kind, keep, baseline_id, reuse_existing, detail)`,
  `class StageSpec(name, retention)` and `plan_stage_sequence()`: the ordered
  stages and their retention rules as pure data — `head_screen` (A4 plus the
  best other, once per horizon and shared across supervision),
  `initial_profiles` (N9 plus the best other, keeping the arm's lambda) and
  `cross_block` (2 × 2 × 3 = 12 combinations, two exact fits reused).
- `class RoundOutcome(index, folds, seeds, configs_per_cell, new_fits,
  reused_fits)`, `class CellSelection(cell, candidate_id, loss, finalists,
  evaluated)` and `class PlanRun(plan_digest, stages, rounds, selections)`.
- `run_plan(plan, runner, configs, *, require_active=True, label_reference=None)
  -> PlanRun`: runs every round in order, reusing cached fits by exact key,
  applies the halving rule per cell, and runs `select_min_mse` once per cell
  over that cell's finalists. Scoring membership is PR-3.14's whole-quarter
  trim, computed once per horizon from the runner's geometry and shared by
  every candidate and round: a fit still happens for every fold the round
  names, but only origins in `scoring_membership` reach
  `pooled_ensemble_mse`, and the scored set is that membership **alone** — never
  intersected with a candidate's own mask. A record whose mask is False
  anywhere the membership is True is reported incomplete (`loss=inf`) and
  `select_min_mse` never selects it, so a candidate cannot drop a difficult
  origin and win on the remainder. `label_reference` is the run's shared
  scoring-label table (`type LabelReference`, keyed by `(horizon, fold id)`):
  one record fixes each fold's labels and every later record must reproduce
  them, so two candidates cannot each be internally consistent while scoring
  different label arrays. `require_active=True` is the real entry point; `False`
  still validates the record's digest and exists for synthetic verification of
  the three-round path only — it authorises no result and no run.
- `class HeadScreenRecord(horizon, head_id, fold_ids, predictions, labels,
  masks, complete)` and `class HeadScreenRunner(Protocol)`
  (`run_head_screen(horizon, head_id)`): the deterministic A.7.1 screen, with
  the decoder held at zero. It takes a horizon and not a cell, which is what
  lets one screen serve both supervision arms; `class StagedRunner(FoldRunner,
  HeadScreenRunner, Protocol)` is what the staged orchestrator needs.
- `class CandidateSettings(candidate_id, stage, head_id, neural_id,
  base_neural_id, lambda_weight, df_floor)` and
  `decode_candidate_id(candidate_id, supervision) -> CandidateSettings`: the id
  grammar `H-<head>`, `I-<profile>`, `C-<head>-<profile>-G<floor>`. An `N` row's
  lambda is the arm's baseline weight, an `F` row's is its own, and an `F` row
  is refused outside the forecast-all arm. The `I-` and `C-` grammars and that
  lambda rule come from `tuning.candidate_ids`, so the search and the freeze
  cannot disagree about them. A head-screen id is not a pipeline
  configuration (`is_pipeline_configuration` is False); the other two forms are.
- `class CandidateTrace(candidate_id, stage, loss, complete, eligible)`,
  `class StageOutcome(name, new_configurations, reused_configurations,
  new_fits, reused_fits, retained)`, `class StagedCellSelection(cell,
  candidate_id, settings, loss, retained_heads, retained_profiles, trace)` and
  `class StagedSearchRun(plan_digest, registry_digest, stages,
  head_screen_evaluations, stage_outcomes, selections)`.
- `run_staged_search(plan, runner, *, require_active=True, cross_block=None) ->
  StagedSearchRun`: the DU-007 sequence *above* `run_plan`, which stays the only
  fold/seed fitter. Per cell it screens the six heads once per horizon, shares
  that screen across both arms, evaluates 12 (CPI-only) or 18 (forecast-all)
  initial profiles at the retained A4 and df floor 30, retains A4 and N9 plus
  the best other regardless of score, then runs the 2 x 2 x 3 cross-block,
  reusing the two A4 / floor-30 fits the profile stage already produced. The two
  reused combinations enter the union under their `I-<profile>` ids, so one fit
  is never two candidates. Selection is `select_min_mse` over the union of every
  complete configuration evaluated in the cell — not the last stage's survivors
  — and a head-screen row is recorded but ineligible because it names no neural
  profile and no df floor. The screens are scored on the membership alone and
  against the run's shared label reference, so a screen and a pipeline candidate
  cannot score different label arrays for the same origins. `cross_block` exists
  only to be refused: a caller-supplied list could name initial profiles that
  were never evaluated.

### tuning/providers.py — Tasks 6a.1.1, 6a.1.2

The typed data, fold and label boundary. `fit_one_fold` reads one bundle and
the engine reads one runner; neither may reach for data itself, so this module
owns the step from "the canonical as-of histories and folds" to that bundle.

- `class FoldProvider(Protocol)` (`horizons`, `fold_ids(horizon)`,
  `fold(horizon, fold_id)`, `graph(horizon, fold_id, df_floor)` and
  `class DataProvider(FoldProvider, Protocol)`
  (plus `node_ids`, `target_nodes` and `fold_inputs(horizon, fold_id, df_floor)`): the
  contract. A fold's purge is exactly `h` months and its embargo at least
  `max(3, h − 1)`, so the geometry is horizon-specific.
  The graph is answered **per floor**, because the residual-df floor is the one
  graph axis DU-007 tunes (PR-11.3): a pair below the floor is not tested and
  does not enter the BH family, so the three floors are three different graphs,
  not one graph filtered three ways. `df_floor` defaults to
  `INITIAL_DF_FLOOR` — the registered baseline, 30 — so a caller that does not
  tune the floor is unchanged, and a floor the provider does not hold is refused
  by name rather than substituted.
- `class CanonicalInputs`: the real data path's inputs exactly as PR #201 and
  Arm 1 would supply them — folds per horizon, **unscaled as-of frames** per
  origin and the histories, the representation `levels`, the node order,
  `seasonal_nodes`, the target
  positions, `lag_months`, `label_known_at`,
  per-`(horizon, fold, df floor)` graphs,
  `label_bound`, `endpoint_known_at`, `proxy_nodes` and DU-001's proxy
  metadata (`proxy_first_vintage` and `proxy_oldest_levels`). A proxy node
  without both is refused here, before any label table is built. The frames
  and histories must carry an entry for every origin a fold touches, training
  and test alike. The graph map is validated at construction: every key is a
  `(horizon, fold id, floor)` triple, the floor is one of `DF_FLOORS`, the
  `FoldGraph.df_floor` equals its key's floor, and the fold is a validation fold
  at that horizon.
  Each fold's geometry is also checked against the horizon it is filed under
  (`assert_embargo_sufficient`, `assert_purge_matches_horizon`), so a fold
  built for h=1 cannot be served at h=6; a violation raises `ContractViolation`.
  The bundle carries frames rather than ready-built `PanelTensor`s because
  D-044 makes the per-node scaler a fitted parameter of the fold: "It is fitted
  once, on the training rows of the history as known at the fold's first test
  origin, and applied to every sample in the fold." One bundle-wide scaler is
  not a fold fit at all, and a scaler refitted per origin is the other reading
  D-044 rejects, so neither can be baked into the bundle.
- `class RealDataProvider` and `canonical_provider(inputs=None)`: builds each
  fold's panels through `model.tensors.build_panel_tensor` from the bundle's
  unscaled frames, with a scaler fitted on **that fold's** training rows of the
  frame at its first test origin, and the labels through
  `model.aux_labels.build_auxiliary_labels`. Only one fold's panels are held at
  a time: requesting another fold drops the previous set, so peak memory is one
  fold rather than the whole validation period. It cannot *acquire* the inputs,
  so `canonical_provider` refuses with `ReadinessError` naming the missing
  `CANONICAL_PREREQUISITES` (the PR #201 fold path, the as-of histories, the
  Arm-1 representation and the 30-node as-of frames) rather than
  returning an empty provider, an empty fold list or a zero head.
  `fold_inputs` likewise refuses a fold whose **test** origins have no as-of
  frame or no complete CPI/component history: the held-out rows cannot be
  built without them. That is a missing input, not a missing label, which is
  why it refuses where an all-NaN scoring column does not.
  `labels(horizon, fold)` is the publication-masked training table;
  `scoring_labels(horizon, fold)` is the separate scoring column — the realised
  target bounded by `label_bound` alone — and `fold_inputs` serves it with its
  NaN entries intact when no held-out origin has a realised CPI label. It is
  never fabricated, and it is never a reason to refuse: PR-3.14's trim decides
  what is scored, and the engine fits every fold its rounds name before
  `_evaluate` skips the folds the membership does not, so refusing here would
  abort the run on a fold the engine means to fit and discard (D-092: 960
  fitted, 912 scored). `node_present` comes from each origin's own as-of panel,
  so D-052 presence cannot leak a later vintage.
  `graph(horizon, fold_id, df_floor)` returns the floor's graph or refuses,
  naming the horizon, the fold, the requested floor and the floors the bundle
  does hold. `provider_readiness(inputs)` reports the same state as data, and
  names each `(horizon, fold)` whose floors are incomplete.
- `class SyntheticProvider(periods=84, train_months=36, seed=0, horizons=(1,),
  seasonal_nodes=…, proxy_nodes=(), folds_per_horizon=1, fold_step_months=6)`: a
  tests-only provider that manufactures
  a `CanonicalInputs` bundle from seeded exponential random walks and
  delegates to `RealDataProvider`, so the synthetic and real paths share one
  assembly. It says "synthetic" in its own name and is not the adopted data
  path.

### tuning/runner.py — Task 6a.1.1

The injected `StagedRunner` for the real path: the fold fitter plus the head
screen. `search.py` defines the Protocols and never implements them, so this is
the module that turns a staged candidate id into an actual fit. It is thin by
design — every numeric decision lives in `model.fold_fit` and every data
decision in the provider — and it adds only three things.

- `class ProviderStagedRunner(provider, device="cpu")`: a frozen dataclass holding a
  `DataProvider` and the device `run` passes to `fit_one_fold`.
  - `fold_windows(horizon)` returns the provider's validation geometry, so the
    engine derives PR-3.14's scoring membership from the folds the fits use.
  - `run(cell, config_id, seed, folds)` decodes the id into the registry's head
    profile, base neural profile, lambda and df floor, fits one fold through
    `fit_one_fold`, and returns the origin-aligned `ResultRecord` (CPI column,
    the fold's realised `scoring_labels`, and a finite-label mask). It refuses a
    screening id and a call naming more than one fold. The candidate's df floor
    is passed to `fold_inputs`, so a cross-block candidate at floor 15 or 20 is
    fitted on that floor's graph; a floor the provider does not hold is refused
    there, naming the floor and the floors present, and the runner re-checks the
    served graph's own `df_floor` so a provider that ignored the argument cannot
    fit one floor while recording another. A provider failure propagates rather
    than becoming a score.
  - `run_spec(cell, config_id, seed, folds, *, head, neural, lam, floor,
    with_losses=False)`: fits one already-decoded `NeuralSpec` for v2 Pass 2
    and v2.1 floor-cross. With `with_losses=True`, returns
    `(record, train_loss)` where `train_loss` is a 1-D `float64` array of
    per-epoch training losses (partial history on `TrainingDivergence`); the
    default path is unchanged.
  - `run_checkpoints(cell, base_id, seed, folds, *, head, neural, lam, floor,
    checkpoints=V2_EPOCH_CHECKPOINTS, with_losses=False)`: one 200-epoch
    `fit_one_fold` with checkpoints, returning one `ResultRecord` per
    checkpoint. Ids are `{base_id}-E{k:03d}`. A checkpoint the fit reached is
    complete; one after a `TrainingDivergence` is empty and incomplete, the
    way `run` marks a diverged v1 candidate. With `with_losses=True`, returns
    `(records, train_loss)` with the fit's per-epoch training losses. `run` is
    unchanged.
  - `run_head_screen(horizon, head_id)` screens one A.7.1 head profile across
    every fold at the horizon through `screen_head` and returns a
    `HeadScreenRecord`. It refuses an unapproved head id.

`tests/shared/test_tuning_runner.py` covers the record's alignment and labels,
the refusals, the screen across folds, the floor pass-through and the refused
floor-ignoring provider, a `forecast_all` cell fitted at its lambda through the
runner, and the decoder-zero contract from both
ends: `STGNN(..., decoder_zero=True)` bitwise equal to `linear_prediction` with a
deliberately non-zero decoder, and `screen_head` bitwise equal to a fit's own
`test_step_zero_predictions`.

### tuning/graph.py — Task 6a.1.2

The df-only graph adapter over the Arm 1 graph in `src/abacus_core/arm1_graph.py`.
`GRANGER_P`, `MIN_DF_RESID`, `bh_select`, `run_granger_family`,
`fallback_edgeset` and `final_arm1_graph` live in `src/abacus_core/arm1_graph.py`;
a wholesale rewrite is forbidden, so this module lifts *only* the named
definitions it needs out of that module's source by exact unique marker and
`exec`s *only* those blocks into a namespace it owns. It never imports the
module, never reads a data file and never touches any runtime globals. It
injects the one tunable quantity — the residual-df floor — by overriding
`MIN_DF_RESID` in that private namespace, so the module source is unchanged
and two floors can be evaluated side by side, and it recomputes
Benjamini-Hochberg on each resulting family rather than reusing adjusted
values computed under another floor.

`df_resid = n − (1 + 2p + 2K) = n − 17`, so floors 15/20/30 need at least
32/37/47 complete regression rows; lowering the floor can admit a pair *and*
enlarge the family enough to sink a previously surviving edge, and nothing
here tries to make that monotonic.

- `GRAPH_RECORD_SCHEMA = "abacus-tuning-graph-record-v1"`,
  `GRAPH_MODULE_RELATIVE = Path("src") / "abacus_core" / "arm1_graph.py"`,
  `NOTEBOOK_EXPORT_RELATIVE` (alias for `GRAPH_MODULE_RELATIVE`),
  `SPEARMAN_FALLBACK_LAG = 1`,
  `GRAPH_BLOCK_MARKERS` (the exact definition blocks to lift) and
  `CANONICAL_PREREQUISITES`.
- `class DefinitionBlock(kind, name, marker)`, `class DefinitionBlockSource`,
  `extract_definition_source(source, blocks=GRAPH_BLOCK_MARKERS, *, filename="<arm1-graph-module>")`
  and `build_namespace(sources, *, floor, seed=None)`: the extraction and the
  isolated per-call namespace.
- `class GraphDefinitions` and `load_graph_definitions(export_path=None)`:
  the export path and digest, the extracted sources, the constants they bind
  and the private namespace bindings. `class NotebookDefinitionError` is
  raised when a marker is missing or not unique.
- `class PairFamilyInputs(changes, standardized, fold, horizon, nodes,
  overlap_pairs, cpi_id)`: one `(horizon, fold)` family's canonical inputs.
- `class RawPairCache(floor, fold_id, horizon, reference, row_count, table,
  digest)` and `class ExcludedPair(cause, effect, reason, n_obs, df_resid,
  missing_rows)`: the complete raw pair tests at the most permissive approved
  floor, and the pairs a floor removed with why.
- `class GraphRecord`: the selected family — candidate, tested and excluded
  pairs, family size, raw p-values, BH q-values, raw survivors, the
  `n_by`/`n_bh_F` counts, the fallback flag and edges, the final edges with
  their digest, the estimator, lag order, CPI in-degree, isolated nodes and
  `record_digest`.
- `build_raw_pairs(inputs, definitions, *, floor=None, ref_cache=None)`,
  `filter_family(table, floor)`, `select_family(table, inputs, definitions,
  *, floor)`, `build_graph(inputs, definitions, *, floor, ref_cache=None)`,
  `build_graphs_for_floors(inputs, definitions, *, floors=DF_FLOORS,
  ref_cache=None)`, `fixedb_keys_for(inputs, definitions, *, floor=None)`,
  `same_edges(left, right)` and `verify_floor_equivalence(...)`: build the
  cache at the permissive floor, filter to a higher floor, recompute BH, and
  prove a filtered cache reproduces a fresh build. `fixedb_keys_for` returns
  the `(n, L)` keys that floor reads, because a read-only cache discovered at
  floor 30 does not hold the smaller samples floor 15 tests.
  `same_edges` compares the directed edges as a set: the notebook sorts
  `FINAL_EDGES` and `select_family` keeps edge-set order.
- `graph_readiness(inputs=None) -> Readiness` and
  `require_canonical_inputs(inputs)`: refuse with `GraphReadinessError` until
  the canonical inputs exist, rather than returning a stand-in graph.

### tuning/power\_screen.py — DU-015 Step 1

The power screen beside the original Arm 1 graph. The original screen stays
the default (`p = 6`, fixed-b at `h > 1`, one BH threshold, relation 0 only).
This module reuses `tuning.graph`'s definition loader with `GRANGER_P = 3`
overridden in a private namespace, builds the width-11 design itself (it does
not call `pair_design`, `primary_reference` or the fixed-b functions), types
surviving edges as relation 0 (`q = 0.05`) or relation 1 (`q = 0.10` only),
and falls back to the pinned Spearman `fallback_edgeset` only when both sets
are empty. It does not rename `RELATION_MACRO_TO_CORPORATE`, does not emit
slot 2, and does not grow `NUM_RELATIONS`. A spec that does not ask for this
screen still builds today's graph.

- `POWER_LAG_COUNT = 3`, `POWER_CAUSE_COLS = (4, 5, 6)`, `POWER_DESIGN_WIDTH
  = 11`, `POWER_SCREEN_MONTHS = 240`, `POWER_BH_Q = 0.05`, `POWER_BH_Q_RELAXED
  = 0.10`, `POWER_REFERENCE_H1 = "wild_bootstrap_hc3"`, `POWER_REFERENCE_LONG
  = "dependent_wild_bootstrap_hac"`, `POWER_MDE_ALPHA = 0.05`, `POWER_MDE_POWER
  = 0.80`, `POWER_MDE_CEILING = 0.10`, `POWER_FAMILY_SIZE = 860`,
  `POWER_SCREEN_POLICY`, `HAC_NUMPY_BLOCK`.
- `power_reference(horizon) -> str` and `power_namespace(definitions, floor)`:
  the private namespace with `GRANGER_P = 3` so `hac_wald_statsmodels`,
  `hac_wald_numpy` and `ols_f_test` accept cause columns 4–6 and report the
  Wald as `3 · stat`.
- `power_screen_fold(model_fold) -> FoldWindow`: the test-screen fold. Training
  positions run from 240 months before `test_start` through the model
  `train_end`. Purge and embargo sit in the gap and are not training rows, so
  the block is shorter than 240 by that gap. Test positions, the month grid
  and `fold_id` are the model's. `policy_identity` is a new SHA-256.
  `rolling_window_years` stays 10.
- `run_power_family(inputs, definitions, *, floor) -> DataFrame`: the same
  columns as `run_granger_family`. `h = 1` calls `wild_hc3_pvalue`; `h > 1`
  calls `dependent_wild_hac_pvalue`.
- `build_power_raw_pairs`, `select_power_family`, `build_power_graph`,
  `build_power_graphs_for_floors(inputs, definitions, *, floors=DF_FLOORS)`:
  cache at the permissive floor, filter per requested floor, BH at 0.05 and 0.10
  on the same family, type edges, fall back only when both sets are empty.
  Relation-1 edges alone do not fall back. `class TypedEdge(source, target,
  relation)` and `class PowerGraphRecord`: candidate, raw and final digests are
  `digest_of_graph` over the typed edge index.
- `power_screen_n_obs(inputs, definitions, *, floor) -> int`: the smallest
  design-row count over the admissible pairs that clear the floor, before any
  p-value (raising if no pair qualifies). The test launcher's gate reads this
  minimum so the MDE gate is conservative when series start dates or transform
  depths differ.
- `feasibility_mde(n_obs, *, alpha=0.05, power=0.80, restrictions=3,
  design_width=11) -> float` and `feasibility_gate(n_obs_by_fold, *,
  mde_ceiling=0.10, family_size=860, relaxed_q=0.10) -> FeasibilityReport`:
  the DU-015 pre-pvalue gate. Noncentrality is `f² · n_obs` with `f² = R² /
  (1 − R²)`. A horizon runs only when its median-fold MDE is below 0.10; the
  MDE at `q/m` is reported and does not gate. `class FeasibilityReport`.

Tests: `tests/shared/test_tuning_power_screen.py` and the `DependentWildHacTests`
class in `tests/shared/test_model_wild_bootstrap.py`.

### tuning/benchmarks.py — Task 6a.1.2

The six benchmark identities and their adapters. Three are fixed rules with
nothing to tune (C.1 matched random walk under D-043, C.2 Atkeson-Ohanian's
12-month trailing published average, C.3 seasonal naive); three are tuned
families with literal approved rows (C.4 bridge, C.5 SARIMA, C.6 XGBoost).
This is the typed seam between the registry rows and the estimators that
already exist in `abacus_core.benchmarks`, and nothing more. It reads no file,
acquires no data and writes no derived artefact; both upstream benchmarks are
CPU-only by A-13 and no adapter accepts a device argument.

- `class SarimaOrderSearch(p_values, q_values, d, P_values, Q_values,
  D_values, seasonal_period)`, `class SarimaOrderRule(rule_id, order,
  seasonal_order, search)`, `sarima_orders()` and `order_key(order,
  seasonal_order)`: C.5's four rules. S1–S3 are the printed orders; S4 is
  `S4_SEARCH`, the 72-order training-only AICc search over p, q ∈ {0, 1, 2}
  and P, Q ∈ {0, 1} with d = 1, D ∈ {0, 1} and period 12.
- `class SarimaForecastPath(Protocol)` and `class SarimaFit(Protocol)`: the
  statsmodels surface the adapter reads, so a test can inject a fake fit.
- `class SarimaAttempt(method, maxiter, start, outcome, detail)`,
  `class SarimaCandidate(order, seasonal_order, aicc, attempts, detail)` and
  `rank_aicc(candidates)`: every rung of every attempted order is recorded. A
  non-converged fit, roots inside the unit circle, a non-finite forecast or an
  undefined AICc is excluded from the ranking and stays excluded; S4 does not
  retry it with a friendlier order. `rank_aicc` returns `None` when nothing
  survives.
- `class SarimaSelection(rule_id, order, seasonal_order, fallback, aicc,
  attempts, candidates)`, `class SarimaAdapterResult(benchmark, selection)`,
  `sarima_order_selection(fold, horizon, cpi_level, cpi_known_at, *,
  rule_id="S4", space=S4_SEARCH)` and `sarima_adapter(fold, horizon,
  cpi_level, cpi_known_at, seed, s_id)`: `NUMERICAL_POLICY` is the three-rung
  ladder (L-BFGS 200, then Nelder-Mead 1000, then Powell 1000), driven here
  because `SARIMABenchmark.fit` uses statsmodels' single default optimiser. An
  accepted fit is wrapped in the canonical `SARIMABenchmark` dataclass rather
  than refitted, which keeps `predict`'s real-time state update and the
  `(1200/h)(ln P̂_(t+h) − ln P̂_t)` target identical to every other arm. When
  every attempt fails, the S1 airline ladder is tried once and the
  substitution is labelled (`fallback=True`); if that fails too the failure is
  raised.
- `xgboost_profile(x_id)`, `xgboost_params(profile)`,
  `xgboost_feature_depths(columns)`, `xgboost_feature_matches_profile(features,
  profile)`, `class XGBoostAdapterResult(benchmark, profile, params)` and
  `xgboost_adapter(fold, horizon, features, target, target_known_at, seed,
  x_id)`: map an
  X1–X13 row onto `XGBOOST_FIXED_PARAMS` plus the profile's depth and tree
  count and reuse `FullPoolXGBoostBenchmark`. `require_cpu_only()` re-checks
  every parameter set this module can emit against the canonical CPU
  allow-list.
- `class BridgeUnavailable(ReadinessError)`, `class BridgeModel(Protocol)`,
  `class BridgeEstimator(Protocol)`, `class BridgeAdapterResult(model,
  profile, seed)`, `bridge_readiness(estimator=None)` and
  `bridge_adapter(fold, horizon, profile_id, seed=0, estimator=None)`: a typed
  injected seam only. No bridge estimator exists in `src` (`BRIDGE_BLOCKER`
  names PR #193), so the adapter raises `BridgeUnavailable`; a home-made
  estimator here would hide a missing upstream task rather than complete it.
- `class BenchmarkEntry(benchmark_id, label, spec_section, status, coverage,
  candidate_ids, adapter, readiness, note)`, `benchmark_catalogue()` and
  `benchmark_registry()`: the six identities as a checkable list —
  `matched_random_walk`, `atkeson_ohanian` and `seasonal_naive` are `fixed`,
  `bridge` is `injected` and blocked, `sarima` and `xgboost` are `implemented`
  and ready.

### tuning/freeze.py — Task 6a.1.3

The immutable freeze records, the independent verifier and the OOS handoff. A
freeze turns "the search picked something" into "these exact settings, on this
exact registry, code, data and backend, may not move again". Its hash covers
the canonical JSON of the record's own fields, so a one-byte edit fails it —
but a self-consistent record rehashed after a wrong scientific edit still
hashes to itself, so nothing here is a digital signature and no authenticity
is claimed. That is why verification takes an external context.

- `FREEZE_SCHEMA = "abacus-tuning-freeze-v1"`, `FALLBACK_RULE =
  "lag1_spearman"`, `APPROVED_LAMBDAS` (the forecast-all lambdas plus
  `CPI_ONLY_LOSS_WEIGHT`), `BENCHMARK_IDS = ("sarima", "xgboost", "bridge")`,
  `OOS_ARMS` (Arm 2 keeps the frozen FFD procedure, Arm 3 the prescribed
  lead-lag Spearman matching, Arm 4 the reference degree sequence and Arm 5
  removes the graph path), `N_SENSITIVITY_NODES = (20, 40)` and
  `SENSITIVITY_HORIZON = 6`.
- `class FixedPolicy`: the 28 fixed controls DU-007 names, resolved into one
  typed object so the guard compares fields rather than a loose dictionary.
  `validation_seeds` and `oos_seeds` are separate named fields, never one
  list.
- `class FreezeManifests(code_digest, data_digest, backend_digest,
  stationarity_digest, overlap_pairs_digest)` and `class OriginSet(expected,
  evaluated, scored, mask_digest)`: what the record is bound to.
- `class MaseReference(reference_id, scale_rule, sample_start, sample_end,
  digest)` and `class GraphProvenance(df_floor, candidate_digest, raw_digest,
  final_digest, fallback_used, fallback_rule, fallback_min_observations)`: the
  scoring reference identity and the graph's provenance.
- `class SelectedConfig(head, neural, lambda_weight, df_floor)` with
  `composite_id` and `settings()`, `class DecodedCandidate(head, neural,
  lambda_weight, df_floor)` with `decode_candidate_id(candidate_id, *,
  supervision)`, `class SelectionTrace(evaluations, winner)` and
  `class CellFreeze(cell, selected_candidate_id, selected, candidate_ids,
  selection, folds, seeds, origins, mase_reference, graph, results_digest,
  evidence_digest, lock=None)`: one selected cell, with the evaluated candidate union it
  was chosen from. `lock` is v2-only: one `SelectionTrace` per R-GAT depth
  over that horizon's Pass 1 rows; both cells of a horizon carry the same
  lock. Absent on v1. `SelectionTrace.to_dict` writes an unavailable loss as
  `null` and `from_dict` reads it back as `inf`, because the record's own
  canonical encoder refuses `Infinity`: an incomplete candidate is kept as
  evidence, and a complete one with no finite loss cannot be selected. The decoder
  resolves both legal id forms — a composite
  (`C-A4-N9-G30`) and an initial profile (`I-N9`) — into the same four
  settings, taking the lambda an id does not spell out from the cell's
  supervision and the initial floor from the registry. The initial-profile
  grammar and that lambda rule are `tuning.candidate_ids`', not a second copy:
  an initial profile names no head and no floor, so `I-A4-N9` is refused with a
  message naming `I-<profile>`.
- `SELECTION_SEAL_FIELD`, `selection_seal(document) -> str`: `run-validation` writes
  `selection_digest` over its own content and `build_freeze` recomputes it, refusing a
  selection that carries no seal or one whose content moved. It is a tamper seal, not a
  signature — anyone who edits the file and recomputes the seal defeats it, exactly as
  with `freeze_digest`. Without it, editing `"device": "cpu"` to `"cuda"` produced a freeze
  with `test-only: no` that passed `check-freeze --require-real` and `oos.load_authority`:
  one word defeated DU-008.
- `class BenchmarkFreeze(benchmark_id, horizon, status, candidate_id, detail,
  results_digest)`, `class PlanIdentity(name, digest)` and `class
  FreezeRecord(freeze_id, plan, registry_digest, policy, cells, benchmarks,
  manifests, complete, test_only, selection_sha256, selection_started_at_utc, schema,
  freeze_digest)`. `selection_sha256` is the SHA-256 of the selection file's bytes and
  `selection_started_at_utc` is that run's start. Both are inside the digest. A synthetic
  record has no selection file, so those two fields are a fixed marker.
- `write_freeze(record, path) -> str`, `load_frozen(path)` and
  `record_from_document(document)`: round-trip and re-verification of the
  stored digest.
- `class OriginGeometry(folds, origins_per_fold)` and
`class FreezeVariant(network, network_policy=None, screen="original",
  screen_policy=None)`: optional top-level freeze key; absent means v1
  original and is omitted from the digest. A missing `screen` means
  `"original"`. v1.1 is `{network: v1, screen: power, screen_policy}`; v2.1
  is the light-network block plus those two keys. `class ExpectedContext(...,
  variant=None, v1_graphs=None, v1_benchmarks=None, cell_heads=None)` with `approved()` and
  `approved(variant=...)` for the v2, v1.1 or v2.1 context: the approved sources
  the caller supplies. A v2 context built from the verified v1 freeze keeps that
  freeze's graph block per cell and its benchmark rows. Variant contexts keep
  the approved head for every cell. Power-screen contexts use their own graph
  block. A caller that passes `cell_settings` supplies neither v1 graph blocks
  nor benchmark rows.
  Verification never trusts a copy of the approved policy, registry or
  manifest digests stored inside the document being checked.
- `class FreezeCheck(ok, reasons, unverified, test_only, complete,
  authorises_real_execution)` and `check_freeze(record, expected)`:
  `ok` means "no contradiction was found"; `unverified` names expectations the
  caller did not supply, and `authorises_real_execution` is the separate
  answer to whether the gate would pass. Besides re-deriving the minimum-MSE
  winner, the check decodes the winner's id and requires its settings to equal
  `selected`, so a freeze cannot lock a configuration the selection did not
  choose — and an `I-…` winner naming the same configuration as a `C-…` id is
  accepted rather than rejected on the id string.
- `require_frozen(record, expected)`, `require_test_graph_access(record,
  expected)` and `require_no_retuning(record, expected, cells)`: the real
  gates. `require_frozen` refuses a test-only artefact, an incomplete result
  set and any expectation the caller did not supply; `require_no_retuning`
  refuses post-freeze tuning of an already-frozen cell.
- `class InheritedConfig(cell, config)`, `class OosArm(arm_id, rule,
  inherited)`, `class OosSensitivity(panel_nodes, inherited)` and `class
  OosConfig(freeze_digest, first_test_fold, seeds, arms, sensitivities)` with
  `oos_config(record, expected=None, *, allow_test_only=False)`: the OOS
  handoff — the frozen validation configuration is inherited by the OOS arms
  and the N sensitivity rather than re-tuned, and the five OOS seeds are the
  record's own.
- `synthetic_test_freeze(*, freeze_id="synthetic-test-freeze", cells=None,
  folds=(0, 10, 20, 30), origins_per_fold=2, seeds=VALIDATION_SEEDS,
  benchmarks=()) -> FreezeRecord`: a permanently test-only record, so a demo
  or a test can never be mistaken for a real selection.
- `class FreezeViolation(ContractViolation)`: the single refusal type.

### tuning/bundle.py — Task 6a.EXE-PREGATE2

The canonical validation-input bundle: the one seam between the notebook, which
alone can assemble `CanonicalInputs`, and `run-validation`, which must read
exactly what the notebook read. It fits nothing, reads no provider file and runs
no search — it is the payload format, the manifest, the loader and the two
freeze checks.

- `write_bundle(inputs, records, out, *, code_commit, project_root,
  generated_at_utc=None, environment=None) -> str`: writes the grid, folds,
  as-of frames, CPI and component histories, graphs, label tables and proxy
  metadata as `.npy`/`.npz` payload files, then `manifest.json` **last**, so a
  half-written directory is not a bundle. Returns the `content_digest`.
  `records` must cover exactly the keys of `inputs.graphs`, and each graph's
  tensors must be the edges its record names: the digest attests to the record,
  so a graph that disagreed with it would let the freeze vouch for edges no fit
  ever saw.
- `load_bundle(path) -> LoadedBundle`: verifies every payload file's SHA-256
  against the manifest and the manifest's `content_digest` against those pairs
  *before* interpreting any value, then rebuilds the `CanonicalInputs` and
  re-checks the rebuilt fold set. A mismatch raises `BundleError` naming the
  file or field. It also refuses a file the manifest does not name (nothing
  verified it) and a bundle whose `label_bound` is not the approved
  `VALIDATION_LABEL_BOUND`, since that bound is what keeps a validation label
  from reaching past 2009-12.
- `class BundleDigests(candidate_digest, raw_digest, final_digest, record_digest, fallback)`:
  the four digests and the fallback flag one `(horizon, fold, floor)` graph carries.
- `class BundleManifest(schema, code_commit, code_digest, fold_set_digest, content_digest, files, counts, generated_at_utc, environment=None)`:
  what identifies a bundle. `load_bundle` rebuilds it only after every payload file's
  SHA-256 matches `files` and those pairs match `content_digest`.
- `fold_graph_from_record(record, nodes) -> FoldGraph`: the only bridge from a
  `GraphRecord` or `PowerGraphRecord` to the engine's graph. It fills `record_digest`, so the graph names
  the record it came from and `write_bundle` can refuse a graph that names another.
  `FoldGraph` carries no weights. An original-screen record stamps relation 0;
  a power-screen record carries relation 0 and relation 1 from the two BH
  thresholds. Columns stay sorted by source then target position. `write_bundle`
  takes an optional `screen` (`"original"` default; `"power"` is written into
  `index.json` so the bundle is keyed by screen).
- `scored_origins(bundle, horizon) -> ScoredOrigins(folds, evaluated, scored)`: the
  folds and origins the cell is *scored* over after PR-3.14's trim. The engine fits every
  validation fold but scores only the trimmed ones, and the 6a.EXE validation matrix
  enumerates exactly those, so the freeze records the trimmed set rather than every fold
  and test position. The three fields move together: `scored` indexes `evaluated`, and
  `check_freeze` ties `len(evaluated)` to `len(folds) * origins_per_fold`.
- `graph_digest_for(bundle, horizon, floor, kind) -> str`: one cell's digest,
  SHA-256 over the canonical JSON of the sorted `(fold_id, digest)` pairs, so
  any fold's graph changing moves the cell's digest. `kind` is
  `candidate_digest`, `raw_digest` or `final_digest`.
- `verify_freeze_graphs(bundle, record) -> None`: refuses a freeze whose
  `GraphProvenance` disagrees with the bundle, naming the cell, the horizon, the
  floor and both digests. It never calls `require_frozen`; the freeze's own
  authority is `check-freeze`'s job.
- `fold_set_digest(inputs)` and `code_digest(project_root)`: the two digests the
  manifest records besides the content digest.

`tests/shared/test_tuning_bundle.py` covers the round trip (including the proxy
metadata and the environment record), the fold-graph bridge against a real
`EdgeSet`, the manifest's authority over a mutated, truncated or missing file,
digest coverage per floor, the freeze check, and the handoff from a loaded
bundle to the provider `run-validation` builds. The payload digest check was
mutation-tested: skipping it fails three manifest-authority cases.

### tuning/freeze_build.py — Task 6a.EXE-PREGATE2

Turns a recorded selection into the `FreezeRecord` PR-3.12's out-of-sample run needs,
and refuses one it cannot stand behind (D-P2.1).

- `class FreezeBuildError(ValueError)`: a selection that cannot honestly become a freeze.
- `approved_mase_reference(*, digest) -> MaseReference`: the registered MASE identity
  (PR-15.1 matched-horizon random-walk training-window scale) plus the operator's
  hash of the scale table. The digest is supplied, never invented.
- `assemble_expect(*, manifests=None, geometry=None, masks=None) -> dict`: the
  `--expect` document from digests that already exist. A manifests block is all
  five fields or none; a partial set is refused rather than padded with
  placeholder hashes.
- `benchmark_status_from_harness(configs) -> tuple[dict, ...]`: reshape
  `benchmarks/freeze.json` rows into the freeze CLI list. A selected bridge row
  is recorded as selected; a missing `(family, h)` is `not_evaluated`, not an
  invented winner.
- `write_freeze_input(path, payload) -> Path`: canonical JSON for one of those
  three files. It does not build a freeze.
- `write_selection_receipt(selection_path, started_at_utc) -> str` and
  `read_selection_receipt(selection_path) -> tuple[str, str]`: `run-validation` hashes the
  selection file's own bytes and writes `<path>.sha256`, one line `<sha256>  <utc>`.
  The hash cannot sit inside the file it covers. `build_freeze` reads the line back and
  refuses a missing receipt or a file whose bytes no longer match it.
- `build_freeze(bundle, selection, expected, *, freeze_id, mase_reference, benchmarks=(),
  allow_unregistered_device=False, selection_path)`:
  reads the
  selection `run-validation` wrote, rebuilds each cell's `SelectedConfig` from the
  registry rows it names, and records the folds, seeds and origins **from the bundle**
  rather than restating them. The winner must equal `select_min_mse` over the recorded
  trace, and the finished record is passed through `check_freeze` before it is
  returned, so a record this function hands back has already passed the gate
  `check-freeze` applies. An ineligible trace row stays in the selection document
  and is left out of the frozen evaluations, the candidate ids, `results_digest`
  and `evidence_digest`. Search marks every head-screen row ineligible, and every
  incomplete pipeline row too (`eligible` is `complete`). Leaving them out does
  not change the winner: they were never in the argmin. The selection file is
  the record that they were evaluated and failed. `selection_path` is that file.
  Its receipt must name the same bytes and the same `started_at_utc`, and the
  freeze records both.
- It refuses a smoke freeze id, a selection with no device, a selection produced on a
  different bundle, a cell whose head or neural row is not approved, a winner that is
  not the minimum eligible pooled MSE, and an expectation that carries no data
  manifests — a freeze records the data it was selected on, and this module cannot
  invent it.

**What three of its digests attest to.** `check_freeze` verifies the settings, the
folds, the seeds, the floor, the fallback rule and the winner, but it cannot recompute
`results_digest`, `evidence_digest` or `MaseReference.digest`: the staged search keeps
no fit artefacts and the MASE denominators live in the notebook. They are defined as
digests of the record's own content — `evidence_digest` over the frozen cell's eligible evaluations,
`results_digest` over the bundle's `content_digest` plus the cell's
`(candidate_id, loss, complete)` rows, and `MaseReference.digest` over the reference
definition applied to the cell's fold set. They are a content seal, not an independent
attestation, and the module says so rather than implying more.

### tuning/v2_registry.py — DU-020

The Arm 1 v2 candidate tables. DU-007's registry is unchanged. The builder
takes, for each `(horizon, case)`, the AR head and df floor as arguments.

- `V2_REGISTRY_SCHEMA`, `V2_HELD_LAGS = 3`, `V2_HELD_HIDDEN = 8`, `V2_HELD_DROPOUT = 0.0`:
  the schema tag and Pass 1 held body.
- `NETWORK_POLICY`: JSON-stable dict (`encoder=lag_linear`, `decoder=linear`,
  `head_weight_decay=0.01`, the fixed-epoch training rule, the two
  `FixedPolicy` fields v2 supersedes). Lists, not tuples, so freeze round-trip
  comparison holds.
- `class V2NeuralProfile(candidate_id, learning_rate, weight_decay, epochs,
  rgat_layers, lags, width, shared_dropout)`: the freeze-cell neural row.
  Hyphenated `V2A-` / `V2B-` ids are legal; it does not use the v1 candidate-id
  regex.
- `class V2Pass1Setting`, `class V2Pass2Setting`, `class V2Registry`
- `pass1_id` / `pass1_base_id` / `pass2_id` / `decode_pass1_id` / `decode_pass2_id`
- `build_v2_registry(cell_settings) -> V2Registry`, `v2_registry_digest`,
  `v2_search_plan` (`SearchPlan.v2_light()`, name `arm1-v2-light`),
  `cell_settings_from_v1_cells`, `profile_from_pass2`
- `pass1_lock(evaluations)`: one `(lr, wd, epochs, winner_id)` per depth
- Pass 1: 24 fitted settings and 216 ids per horizon. Pass 2: 36 CPI-only, 108 forecast-all. No arm4/arm5 cells.

### tuning/v2_launch.py — DU-020

Validation and test launchers. `run-v2-validation` calls the validation
launcher. The notebook's 6a.EXE cell calls the test launcher when
`ABACUS_6A_NETWORK=v2`. `--screen power` on that command, and the same screen
on the v1 search, are v2.1 and v1.1 (`tuning/power_launch.py`). Default
`workers=4` spawned CUDA (D-083). `workers=1` is in-process serial.

- `V2_DEFAULT_WORKERS = 4`, `V2_PASS1_FITS = 11520`, `V2_PASS2_NEW_SETTINGS = 568`
- `class V2HorizonLock(horizon, by_depth)`, `class V2Selection(plan_digest,
  registry_digest, device, pass1, pass1_evaluations, locks, pass2, pass2_evaluations, winners, development_run=False)`
- `report_pass1_budget(*, seconds_per_fit=None, workers=4, n_fits=11520, epochs=200)`:
  fit count and, when a pilot time is supplied, wall-clock hours divided by `workers`
- `report_pass2_budget(registry, locks, fold_ids, *, seconds_per_fit=None, workers=4, epoch_basis=200)`:
  new Pass 2 fits after the lock, excluding the held CPI rows. Empty locks are refused.
  On the production grid with 40 folds and both depths at 200 epochs this is 568 × 120
- `sentinel_jobs(provider, *, device="cuda", horizon=1, fold_id=None, seeds=None, epochs=20, head=None) -> tuple[tuple[object, ...], ...]`:
  fixed, deterministic dev subset for D-111 MPS sentinel verification (both depths, both supervision cases, dropout 0 and 0.1, both `checkpoints` and `fit` kinds, and one floor-cross fit at floor 15). Uses seeds strictly from `VALIDATION_SEEDS` `(0, 1, 2)` and expands across legal folds/configs when `ABACUS_WORKER_GPUS` has `>4` GPUs so job count is at least `max(9, 2 * len(ABACUS_WORKER_GPUS))`.
- `run_v2_sentinel(*, bundle=None, run_root=None, validation_options=None, workers=None, device=None) -> Path`:
  verifies the bundle `code_digest` against the running source tree, refuses an existing non-empty or symlinked `<run_root>/sentinel-records` directory, defaults `workers` to `max(4, 2 * len(ABACUS_WORKER_GPUS))`, writes `<run_root>/sentinel-records/sentinel-manifest.json` with all expected job keys, and dispatches only `sentinel_jobs` through `JobRecordStore`. Called by the notebook's `t6a-v2-run` cell when `ABACUS_6A_SENTINEL=1` (skipping the full matrix).
- `run_v2_validation(registry, *, selection_path, freeze_path, freeze_id, bundle, expected, mase_reference, workers=4, device="cuda", seconds_per_fit=None, ..., record_dir=None) -> V2Selection`.
  The provider is built from the verified bundle before fitting; the registered run requires all 40 validation fold IDs.
  When `seconds_per_fit` is omitted, times one `pass1_epochs` fit per Pass 1 depth and uses the mean. Reports that budget before Pass 1 and the Pass 2 count only after the lock. Each Pass 1 horizon and Pass 2 cell then prints when its fits start, the first finished fit, every 500 fits, and the last, so a search of about 20 hours shows which cell is in progress. When `record_dir` is set, non-pilot jobs are persisted per job in the parent via `tuning/job_records.py` (with resume and parent heartbeat); `None` preserves the exact original path. Always writes the sealed selection, its receipt, then `build_freeze` / `write_freeze`. Benchmarks are the caller's when passed, otherwise `expected.v1_benchmarks`
- `write_v2_selection(selection, path, *, registry, bundle_content_digest, started_at_utc) -> str`:
  the sealed document `build_freeze` reads, plus the receipt. Returns the file SHA-256.
  Selection, receipt and freeze paths must be fresh; existing evidence is not overwritten
- `authorize_v2_test(freeze_path, expect_path, fold_ids, *, cases, arms=("arm1",), v1_freeze_path=None)`:
  `load_frozen`, `require_frozen`, `require_test_graph_access`, `frozen_specs`. Fits nothing.
  The notebook calls it before building Arm 4 and Arm 5 graphs
- `run_v2_test(freeze_path, expect_path, fold_ids, inputs_for, *, cases, arms=("arm1",), workers=4, device="cuda", v1_freeze_path=None, on_result=None, panel_root=None, ...)`:
  calls `authorize_v2_test`, then one `run_frozen_matrix` per `(df_floor, short_lag_count, volatility_window)`
  batch. `inputs_for(key, df_floor, head)` receives that batch's floor and
  `(short_lag_count, volatility_window)`. When `panel_root` is set, `write_v2_panels`
  writes one panel per arm under one `config_id`. CUDA-only
- `write_v2_panels(forecasts, target_frames, mase_reference, root, *, code_commit, freeze_digest, period, config_id)`:
  `panel_from_ensemble(model_id=panel_model_id("v2", arm))` and
  `write_panel(name=panel_model_id("v2", arm))`. It does not fit a fold
- `selection_fingerprint(selection)`: worker-count-independent hash of the scored records
- `evaluations_from_records`, `decode_winner_lambda`
- Pass 2 jobs for a horizon are queued only after that horizon's Pass 1 lock exists.

CUDA pilots and search fits run in spawned workers, even with `workers=1`.
The parent sets `cuda_determinism` before spawning so workers inherit the
cuBLAS environment and torch flags, and `_dispatch` ships a shared `DataProvider`
once through `_map_spawned(..., shared=provider)` while job tuples carry a
placeholder in slot 1. CPU development runs may run serially.
`allow_unregistered_device=True` is sealed as `development_run`; rebuilding
that selection with default options still produces a `test_only` freeze.
V2 freezes require all expected Pass 1 checkpoint rows and Pass 2 setting
rows, including diverged rows with `complete=False` and a null loss. The
Pass 1 summary and per-cell locks must agree.

The notebook's `t6a-v2-run` cell calls validation when
`ABACUS_6A_NETWORK=v2` and `ABACUS_6A_FULL` is not `1`. It does not call
`run_v2_test` or `write_v2_panels`. A test execute sets `ABACUS_6A_FULL=1`, so
the cell stays off. Before enabling validation, supply `v2_cell_settings` (the
verified v1 head and df floor for each cell) and `v2_validation_options` in
a setup cell. The options are the keyword arguments to `run_v2_validation`:
`bundle` (a loaded bundle), `expected` (a v2 `ExpectedContext`),
`mase_reference`, `selection_path`, `freeze_path`, and `freeze_id`, plus any
explicit timing or worker options. No input or output path is inferred.
Construct the expected context with an explicit `v1_freeze` record or
`v1_freeze_path`; the v2 context no longer reads a default v1 metadata path.
Headless validation is `python -m abacus_core.tuning run-v2-validation`.

The test period is the `t6a-exe-run` cell. With `ABACUS_6A_NETWORK=v2`,
`ABACUS_6A_PERIOD=test` and `ABACUS_6A_V1_FREEZE` set, it calls
`authorize_v2_test` to build the specs, builds the test-period inputs and the
Arm 4 and Arm 5 graphs, then calls `run_v2_test`. `ABACUS_6A_ARMS=arm1` is the
Arm 1 test. `ABACUS_6A_ARMS=arm4,arm5` is the Arm 4 and Arm 5 test from the same
freeze. Panel names are `panel_model_id("v2", arm)`: `stgnn-v2`,
`stgnn-v2-arm4`, `stgnn-v2-arm5`. The cell keeps one config id per horizon and
case. `write_v2_panels` stamps one config id on every row, so the cell does not
call it. The validation bundle cannot serve this run: it holds validation folds
only, and it has no Arm 4 or Arm 5 graphs.

The test launcher likewise requires an explicit `v1_freeze_path` and remains
a separate call after freeze verification.

### tuning/power_registry.py — DU-021

The v1.1 and v2.1 candidate lists for the DU-015 power screen. DU-007's
`registry_digest()` is unchanged. This module does not fit and does not write
a freeze.

- `POWER_SCREEN = "power"`, `ORIGINAL_SCREEN = "original"`,
  `V11_REGISTRY_SCHEMA = "abacus-tuning-registry-v1.1"`
- `SCREEN_POLICY`: JSON-stable dict (`granger_lag_count=3`, `bh_q=[0.05, 0.10]`,
  `storage=strictest_threshold_once`, wild HC3 at `h=1`, dependent wild HAC
  at `h>1`, 240-month test window, fold-row validation window, and the
  `FixedPolicy` fields the power screen supersedes).
- `class V11Cell(cell, head, neural_stage_ids)`, `class V11Registry(cells)`
- `neural_stage_profile_ids(supervision)`, `neural_stage_ids(head, supervision)`,
  `v11_baseline_id(head)`, `cross_new_ids(head, retained_ids)`: composite
  `C-<head>-<profile>-Gdd` ids. No `I-` ids. Floor 30 is the neural stage;
  floors {15, 20} are the four new cross rows (two retained × two floors).
- `build_v11_registry(heads) -> V11Registry`, `v11_registry_digest(registry)`
- `v21_cell_settings(heads_and_floors)`: force floor 30, keep v1 heads.
- `build_v21_registry(heads_and_floors)`: calls `build_v2_registry` at floor 30.
- `v21_registry_digest(registry)`: v2 digest plus the floor-cross rule, so it
  cannot collide with v2.
- `pass2_id_at_floor(candidate_id, df_floor)`, `floor_cross_ids(winner_id)`:
  two new Pass 2 ids at floors {15, 20}.

**Tests:** `tests/shared/test_tuning_power_part_b.py`.

### tuning/power_launch.py — DU-021

Validation and test launchers for v1.1 and v2.1.
`run-validation --screen power` calls `run_v11_validation`.
`run-v2-validation --screen power` calls `run_v21_validation`.
The notebook `t6a-exe-run` cell calls `run_v11_test` or `run_v21_test` when
`ABACUS_6A_SCREEN=power`. This PR does not run them on real folds.

The notebook import guard lists `power_registry` and `power_launch` by exact
module name, as it does `v2_registry` and `v2_launch`. Importing them does no
I/O or fitting; explicit launcher calls can write the artifacts described
below. This does not admit other `tuning` modules. Synthetic import cases in
`notebook/tests/test_starter_notebook.py` check both static and runtime guards.

- `class V11Selection(plan_digest, registry_digest, device, neural_stage,
  cross_new, winners)`, `class V21Selection(v2, floor_cross, winners)`
- `report_v11_budget(*, seconds_per_fit, n_fits, workers=4)`,
  `report_v21_budget(*, seconds_per_fit, n_pass2, n_floor_cross, workers=4)`:
  v2.1 hours are Pass 1 plus Pass 2 plus the floor-cross fits at
  `seconds_per_fit`. Pass 2 omits the held CPI settings (lags 3, hidden 8,
  dropout 0), which reuse a Pass 1 checkpoint. Hours stay the serial total.
- `run_v11_validation(..., workers=4, device="cuda")` and
  `run_v21_validation(..., device="cuda", record_dir=None)`: print the fit budget before
  fitting. v1.1 then prints each cell's neural stage and floor-cross as they
  start, the first finished fit, every 500 fits, and the last. v2.1 does the
  same for the floor-30 search and for each floor-cross cell, and when
  `record_dir` is set threads one `JobRecordStore` across Pass 1, Pass 2, and
  the floor-cross dispatches for per-job durability, resume, `train_loss`
  persistence, and parent heartbeat. A search can run
  for about 20 hours, and these lines are what `docker logs` shows while it
  runs. The launchers write the power bundle when `bundle_out` is set, run the search,
  then write the sealed selection, `write_selection_receipt`, `build_freeze`
  with the power variant, and `write_freeze`. v1.1 spawns when `workers` is
  above 1. v2.1 is the floor-30 v2 search plus two new floor-cross rows.
  Pass 1 cannot win that union. Both validation defaults are CUDA. A CPU
  development selection records `development_run` and remains test-only when
  rebuilt. Registered fits use the power bundle's canonical inputs and graphs.
- `run_v11_test` / `run_v21_test`: `load_frozen`, `require_frozen`,
  `require_test_graph_access`, then `feasibility_gate` on each horizon's
  `screen_n_obs`. A horizon above the ceiling is refused before any test graph
  is built. Otherwise `build_test_graph` builds the graph at the frozen floor.
  Every tested pair's `n_obs` must be at least the gated minimum for that fold
  (and the tested set must be non-empty), while the manifest row records the
  gated `n_obs`. The manifest is written
  under `output_root`; fitted inputs must carry that graph's edges and identity.
  Frozen specs with different floors or AR heads run in separate batches.
  Supply `inputs_for_spec` for those mixed-case runs so each batch receives
  inputs built for its frozen settings. CUDA-only for a registered run (DU-008).
- `v21_union_winner(pass2, floor_cross)`: `select_min_mse` over Pass 2 union
  the two floor rows. Pass 1 is not in that list.
- `power_test_graph_manifest_row(record, *, n_obs, mde)`: one `(h, fold, floor)`
  row of that manifest.

**Tests:** `tests/shared/test_tuning_power_part_b.py`.

### tuning/job_records.py

Durable per-job record store, resume verification, per-epoch `train_loss`
persistence, and atomic parent heartbeat for v2 / v2.1 validation runs. Each
non-pilot job writes one immutable file `<record_dir>/<key>.pkl` in the parent
process as soon as its result arrives, using `_write_durable` + `_fsync_dir`
from `model/artefacts.py` with an embedded payload SHA-256. `train_loss` never
enters `ResultRecord`, `selection_fingerprint`, the selection, its receipt, or
the freeze.

- `JOB_RECORD_SCHEMA = "abacus-v2-job-record-v1"`,
  `HEARTBEAT_FILENAME = "heartbeat.json"`, `HEARTBEAT_INTERVAL_SECONDS = 30.0`,
  `MPS_TOLERANCE_FACTOR = 2`
- `class CorruptJobRecordError(ValueError)`: torn, unreadable, or
  SHA-256-mismatched record file; `JobRecordStore.load_or_prune` deletes the
  file and refits the job.
- `class JobRecord(key, identity, result, train_loss, payload_sha256, mps=False)`
- `device_class_string(device)`: canonical JSON device-class string built via
  `model.device.cuda_device_class`; uses NVML / `nvidia-smi` on CUDA so the
  parent never creates a CUDA context, verifies every id in `ABACUS_WORKER_GPUS`
  shares one GPU model (or resolves `CUDA_VISIBLE_DEVICES` by index/UUID), and
  raises `ContractViolation` on mixed models or an unnameable GPU.
- `job_identity(job, *, bundle_digest, code_digest, device_class)` and
  `job_key(identity)`: deterministic identity mapping (covering kind, cell,
  config/base id, seed, fold id, head, full resolved `NeuralSpec` including
  locked lr/wd/epochs, lambda, floor, checkpoints, bundle digest,
  `code_digest`, and device class) and its SHA-256 hex key.
- `write_job_record(record_dir, key, identity, result, train_loss, *, mps=False, gpu_index=None, gpu_uuid=None, worker_pid=None, mps_pipe=None, mps_pipe_live=False)`
  and `read_job_record(path, *, expected_key=None, expected_identity=None)`:
  atomic durable writer (a second write to an existing key is a no-op when the
  existing file verifies with the same identity, and raises on a different
  identity or a corrupt file; `mps`, `gpu_index`, `gpu_uuid`, `worker_pid`,
  `mps_pipe`, and `mps_pipe_live` are stored in payload metadata outside
  `identity`/`key` for the D-111 audit) and verifying reader (raises
  `CorruptJobRecordError` on torn/malformed/hash-mismatched bytes while letting
  `OSError` propagate so transient read failures never unlink valid records,
  and `ContractViolation` when a hash-verified file's embedded identity
  disagrees with its filename or expected key).
- `SENTINEL_MANIFEST_SCHEMA`, `SENTINEL_MANIFEST_FILENAME` (`"sentinel-manifest.json"`),
  and `write_sentinel_manifest(record_dir, expected_keys, *, bundle_digest, code_digest, device_class) -> Path`:
  atomically writes the sentinel's expected job key list next to the records.
- `class HeartbeatWriter(record_dir, *, interval_seconds=30.0, ...)`: atomically
  rewrites `<record_dir>/heartbeat.json` (`utc_time`, `pid`, `cell`, `done`,
  `total`, `cumulative_done`) at each cell start/end and at most every 30 s.
- `class JobRecordStore(record_dir, *, bundle_digest, code_digest,
  device_class, heartbeat_interval=30.0, mps=None)`: binds provenance, D-111
  MPS audit flag (derived from `CUDA_MPS_PIPE_DIRECTORY` or
  `ABACUS_MPS_PIPE_PREFIX` + `ABACUS_WORKER_GPUS` when omitted), and heartbeat
  for `_dispatch` resume and per-result writes.
- `class ControlPairSummary(dir_a, dir_b, field_maxes)`,
  `class FieldToleranceReport(field_path, control_max, control_bound, control_key, control_source, measured_diff, measured_key)`,
  `class RecordComparison(ok, checked, only_in_a, only_in_b, mismatches, mps_a=(), mps_b=(), gpu_uuids_a=(), gpu_uuids_b=(), mps_pipes_a=(), mps_pipes_b=(), mps_live_a=False, mps_live_b=False, tolerance_mode=False, control_pairs=(), field_tolerances=())`,
  and `compare_record_dirs(dir_a, dir_b, *, require_mps_differ=False, require_gpus=None, expect_jobs=None, tolerance_from=None) -> RecordComparison`:
  compares two distinct job-record directories (refusing the same resolved
  path) by key set, record completeness (`complete=True` and full-epoch finite
  `train_loss`), per-record `ResultRecord` payload, and `train_loss`, verifying
  against `expect_jobs` or `sentinel-manifest.json` when present. Default mode
  (`tolerance_from=None`) requires exact byte equality in a streaming per-key
  pass; with `tolerance_from` given a non-empty sequence of distinct no-MPS
  `(control_a, control_b)` pairs (requiring the 3-dir triangle `AB, AC, BC`
  containing `dir_a` under `require_mps_differ=True`; refusing duplicate or
  reversed pairs, non-sequence containers or bare pairs, any control resolving
  to `dir_b`, any control record with `mps=True` or a live MPS pipe, missing
  `gpu_uuid` on any side, any `dir_a` or control GPU UUID outside `dir_b`, or
  payload/schema disagreement with `dir_a`), computes two pooled float64
  absolute bounds — one for `predictions` (across all records and checkpoint
  items) and one for `train_loss` — scaled by `MPS_TOLERANCE_FACTOR` (`2`,
  checked via `diff <= MPS_TOLERANCE_FACTOR * raw_max`), requiring non-empty finite `float32`/`float64` evidence, rejecting float64
  subtraction overflow, and requiring exact shapes, dtypes, NaN/+Inf/-Inf
  positions, and byte-exact equality on every other payload field (`identity`,
  `cell`, `config_id`, `seed`, `folds`, `complete`, `labels`, `mask`). Ignores
  non-scientific metadata (`mps`, `gpu_index`, `gpu_uuid`, `worker_pid`,
  `mps_pipe`, `mps_pipe_live`, timestamps, `heartbeat.json`, outer
  `payload_sha256`) during value comparison while reporting per-side `mps`
  flags, MPS pipe status, GPU UUIDs, each control pair's maxima, and overall
  raw `control_max` plus factor-scaled `control_bound` with its source pair
  using round-trip `repr()` precision (printing `[PASS]` only when `report.ok`
  is true, and `unmeasured` / `missing control` with `[FAIL]` otherwise), and
  optionally enforcing `require_mps_differ` and `require_gpus`.
- `main(argv=None) -> int`: CLI entry point for
  `python -m abacus_core.tuning.job_records compare DIR_A DIR_B [--require-mps-differ] [--require-gpus N] [--expect-jobs MANIFEST] [--tolerance-from CONTROL_A CONTROL_B ...]`,
  printing per-side `mps` flags, MPS pipe status, GPU UUIDs, and (in tolerance
  mode) each control pair's maxima plus pooled `predictions` and `train_loss`
  raw control maxes and `MPS_TOLERANCE_FACTOR`-scaled bounds (with source pair,
  or `unmeasured` / `missing control` on failure) vs measured max abs diffs,
  exiting 0 only when all records are complete, pass the exact or
  control-tolerance check, and satisfy any requested gates (1 otherwise).

**Tests:** `tests/shared/test_tuning_job_records.py`, `tests/shared/test_mps_sentinel.py`.

### tuning/cli.py — Tasks 6a.1.1–6a.1.3, 6a.EXE-PREGATE2

The explicit command modes, and the only place a command's output is decided.
`run-v2-validation` fits the Arm 1 v2 search. The other commands do not fit a
model, acquire data or read a stored outcome. A command that cannot run
refuses rather than printing a stand-in result. Importing the module has no
side effects — nothing is read, printed or fitted until `main` is called — and
the registry and freeze modules are imported inside their commands so `plan`
keeps the lighter import surface. The v2 test period is not a command here.

- `build_parser() -> argparse.ArgumentParser`: `plan`, `registry`,
  `check-freeze PATH [--expect FILE] [--require-real]`,
  `run-validation --inputs PATH --device {cpu,cuda} --output PATH`,
  `write-freeze-inputs` (the three freeze-CLI input files; missing manifest
  digests are omitted, never invented), and
  `freeze --inputs PATH --selection PATH --expect PATH --mase-reference PATH
  --benchmark-status PATH --out PATH --freeze-id ID [--allow-cpu-selection]`,
  `run-v2-validation --inputs PATH --v1-freeze PATH --expect PATH
  --mase-reference PATH --selection PATH --freeze-out PATH --freeze-id ID
  --device {cpu,cuda} [--workers N] [--allow-unregistered-device]
  [--benchmark-root PATH] [--record-dir PATH]` (`--benchmark-root` defaults to
  `ABACUS_BENCH_ROOT` if set, else none; when set, verifies the recorded
  benchmark root with `load_recorded_benchmark_freeze`,
  `validation_target_digest(bundle)`, and the `--v1-freeze` benchmark rows
  before fitting, refusing any mismatch with no fallback, and passes the
  verified rows as `benchmarks=`), and
  `check-freeze` gains `--inputs PATH`, which runs `verify_freeze_graphs` against a
  bundle. `run-validation` compares the bundle's recorded `code_digest` with the
  running tree, records the pre-registration hash and start time in its selection,
  refuses to run when `docs/preregistration.md` is not `ExperimentRun.FROZEN_PREREG_HASH`
  (recording the hash is not pinning it: an edited pre-registration would otherwise
  produce a selection that looks registered and is not), and warns when `--device` is
  not the registered CUDA path (DU-008). It writes the selection file, then a receipt
  beside it: the SHA-256 of those bytes and the run's UTC start.
- `main(argv=None) -> int`: dispatch and exit status. `plan` prints the active
  record's name, digest, readiness, cells, rounds, cross block, inherited cells
  and the fit budget of all three approved records; `registry` prints the
  literal tables and `registry_digest()`; `check-freeze` loads a document,
  builds the approved context (plus `--expect`'s manifests, geometry and
  masks), prints the check and returns 1 on a contradiction or, with
  `--require-real`, on a refusal from `require_frozen`. `run-validation`
  verifies the canonical bundle, builds the provider from the verified inputs,
  runs `run_staged_search` with `ProviderStagedRunner` on the requested device
  and writes the per-cell selection with its trace as JSON, plus the receipt beside
  that file. It writes no freeze
  and runs no out-of-sample pass; `freeze` is the command that turns a selection
  into the record PR-3.12 needs, and it verifies the record with `check_freeze`
  before writing it.
- `expected_context(expect_path: str | None, *, variant=None,
  v1_freeze_path=None) -> ExpectedContext`: the approved
  context, plus the manifests, geometry and masks of the `--expect` file when
  one is named; unknown fields raise `FreezeViolation`. `variant` builds the
  v2 context (DU-020); `v1_freeze_path` supplies the inherited heads and floors
  when the caller is not passing `cell_settings`. `check-freeze` and
  `oos.load_authority` both read an expectation through it.

### tuning/oos.py — Task 6a.2.1

The only path from a freeze to out-of-sample fits (PR-3.12, spec 2.2). The
notebook's 6a.EXE test period calls all three functions; `model` never imports
this module.

- `load_authority(freeze_path, expect_path) -> tuple[FreezeRecord,
  ExpectedContext]`: `load_frozen` and `cli.expected_context`, returned only
  after `require_frozen` accepts them, so a caller fails before building inputs.
- `frozen_specs(record, fold_ids, *, cases, arms=("arm1",)) -> tuple[RunSpec, ...]`:
  one spec per requested arm at every recorded OOS seed for each horizon's folds
  and each case, sorted, with the lr, width, dropout, epochs, λ, AR head and df
  floor of that `(horizon, supervision)` cell. The default `arms` is Arm 1.
  Any other allowed arm inherits that same cell and changes only `RunSpec.arm`.
  A horizon or case with no cell, or an arm outside Arm 1 and `OOS_ARMS`, raises
  `FreezeViolation`.
- `run_frozen_matrix(specs, inputs_for, record, expected, *, on_result=None,
  workers=1) -> tuple[FitResult, ...]`: `require_frozen`, then refuses any spec
  whose cell is missing, whose seed is not an OOS seed, or whose
  `hyperparameters` differ from its cell's selected configuration (Arms 2-5
  inherit the Arm-1 cell), and only then calls `walkforward.run_matrix`.

### tuning/handoff.py — Tasks 6a.2.3, 6b.2.4

The one place that resolves *where* Arm 1's handoff lives. The recorded
locations are `verification/6a-freeze/freeze.json`,
`verification/6a-freeze/inputs/expect.json`, and the out-of-sample root
`verification/6a-arm1-oos/root` (fits, panels, and `benchmarks/freeze.json`).
The source-graph digest file is not in the repository; the offline preflight
writes it from that root. This build still adds no default path and no
capture, so every reader takes the location as an input and exactly one
function turns those inputs into paths. Resolution is partial by design: a
caller states which inputs it needs — the offline preflight the roots, the GPU
control run the digest file — and an input it does not ask for stays `None`
instead of being invented. There is no default path, no constant and no
fallback: an unset *required* input raises. Existence is not checked;
resolution answers only *where* the handoff is claimed to be, and the readers
that open the files report a missing path in their own terms.

- `ABACUS_6A_ARM1_ROOTS` — Arm 1's OOS root(s), `os.pathsep`-separated
  because Arm 1 may have been sharded across several roots; read by the
  offline source-graph preflight and by the read-only evaluation.
  `ABACUS_6A_ARM1_DIGEST` — the small source-graph digest file the preflight
  writes to an explicit output path and the operator uploads to the GPU box;
  read by the control run and its pre-fit hard stop. The freeze, `--expect`
  and control-root variables keep their existing names and are not resolved
  here.
- `class HandoffError(ValueError)`: a required Arm 1 handoff input is unset,
  empty or otherwise unusable.
- `Arm1Handoff(roots, digest)`: the resolved handoff. `roots` is a tuple of
  `Path`, one per shard in the order given; `digest` is a `Path`; either is
  `None` when the caller did not ask for it and the environment does not
  supply it. No path is checked for existence.
- `resolve_arm1_handoff(*, roots=None, digest=None, require_roots=False,
  require_digest=False) -> Arm1Handoff`: an explicit argument always wins
  over its environment variable and each input resolves independently, so the
  preflight passes `require_roots=True` and the control run
  `require_digest=True`. `roots` accepts a single path, an
  `os.pathsep`-separated string or a sequence; an empty entry is rejected
  rather than skipped, because a skipped shard would silently narrow the
  handoff. Calling it with nothing to resolve raises.

### tuning/controls.py — Tasks 6a.2.3, 6b.2.4

Arm 4's degree-preserving rewire, Arm 5's canonical empty graph, and the
offline Arm 1 preflight that writes the source-graph digest file the control
run's pre-fit hard stop reads. Arm 4 keeps Arm 1's architecture and replaces
only the graph's topology with one deterministic rewire; the unit of change is
a **directed two-edge switch** `(a,b),(c,d) → (a,d),(c,b)`, which leaves every
node's in-degree and out-degree, the edge count and the node order untouched.
A switch is legal only when `a ≠ c`, `b ≠ d`, it creates no self-loop or
duplicate, and both new pairs lie inside the supplied admissible ordered-pair
family (the D-033 family the notebook enumerates through `candidate_pairs`).
The module never reads a file on import, never fits and never writes derived
data.

- `REWIRE_NAMESPACE = "abacus-arm4-rewire-v1"`: the versioned seed namespace;
  changing the algorithm must bump it, so a re-run never silently reproduces
  a different draw under the same name.
- `POWER_REWIRE_NAMESPACE_RELATION_1 = "abacus-arm4-rewire-v1-relation1"`: Arm 4
  rewire of DU-015 relation-1 edges. Relation 0 keeps `REWIRE_NAMESPACE`.
- `combine_typed_edge_index(edges_by_relation, template, node_ids) -> EdgeIndex`:
  builds each relation with `build_edge_index`, concatenates, and re-sorts by
  `(source position, target position)`. A repeated `(source, target)` raises.
- `ATTEMPTS_PER_EDGE = 100`, `MIN_ATTEMPTS = 1_000` and
  `CHOSEN_ATTEMPT_BUDGET = (100, 1_000)`: the hard-coded mixing budget — this
  many attempts per source edge, with this floor — chosen by STOP-2b's
  plateau test and never adapted at run time. An *attempt* is one proposed
  switch, accepted or rejected.
- `class RewireKey(horizon, fold_id, floor)`: the source key the seed is
  derived from. `class RewireResult(key, node_ids, source_edges, edges, seed,
  attempt_budget, attempts, accepted, changed_edges, changed_fraction,
  degenerate, edge_set, edge_index)`: one key's rewire, its audit counts and
  the graph in both representations, with an `unchanged` property.
- `rewire_seed(key, namespace=REWIRE_NAMESPACE) -> int`: the stable seed, a
  SHA-256 over the namespace and the three key components with fixed
  separators — never Python's salted `hash()` and never the global training
  RNG, so one draw per key is shared by every model seed and both cases and is
  identical in every process regardless of `PYTHONHASHSEED`. The result is not
  claimed to be a uniform draw over the family.
- `default_attempt_budget(n_edges) -> int`: `max(MIN_ATTEMPTS,
  ATTEMPTS_PER_EDGE * n_edges)`.
- `rewire_edges(source, node_ids, admissible, *, floor, attempt_budget=None,
  namespace=REWIRE_NAMESPACE) -> RewireResult`: canonicalises the source edges
  into `node_ids` before any draw, so input edge order cannot change the
  result; refuses a source edge outside the family, a floor that is not
  approved and an `EdgeSet` without a horizon. `attempt_budget` stays an
  explicit parameter so the plateau test can re-check the constant; a budget
  of zero is legal. The final tensors come from `build_edge_index` (D-041
  sorted order, duplicate check, binary `edge_type` 0), and the graph is
  carried as an `EdgeSet` with `estimator="rewired"` and `arm="arm4"` — the
  contract fits because the source supplies the fold, lag order and estimation
  window and only `edges`, `estimator` and `arm` change. Old q-values are
  deliberately not carried over.
- **The exact degenerate test.** A key is degenerate when *no* legal switch
  exists over all edge pairs; that is decided by enumerating every pair, not by
  a failed random draw. A degenerate key returns the source graph unchanged
  with `degenerate=True` and zero attempts (the policy — Arm 1's graph,
  flagged, zero differential — belongs to the caller). If legal switches exist
  but the budget accepts none, the source graph is returned unchanged with
  `degenerate=False` and the attempt count reported; the caller decides what
  that means and it is never presented as a successful randomisation.
  Constraints are never relaxed, no edge is dropped and nothing is redrawn
  after seeing an outcome.
- `digest_of_graph(edge_index, edge_type, node_ids) -> str`: the canonical
  SHA-256 of one graph. Edges are sorted into `(source position, target
  position)` order before hashing, so the digest identifies the graph rather
  than the order a caller listed its edges in, while the node order is hashed
  as given (a different order changes every edge's tensor coordinates). The
  encoding is an explicit `GRAPH_DIGEST_SCHEMA` tag, NUL-separated node names
  and big-endian int64 triples — no pickle, nothing process-dependent.
- `class Arm1Digest(freeze_digest, device_class, graphs)`: the parsed digest
  file. `graphs` maps `(horizon, fold_id, df_floor)` to the canonical digest.
- `write_arm1_digest(roots, out, *, specs, folds, freeze_digest, admissible,
  expected_seeds=OOS_SEEDS, attempt_budget=None) -> PreflightReport`: the
  offline preflight. `specs` is the verified Arm 1 OOS matrix, so the expected
  fits — and the required five seeds per cell — are derived from it, never from
  whichever files a root happens to hold. It accepts a list of roots and
  refuses overlapping keys, inconsistent identity, node order or graph tensors
  across seed copies, a fit outside the matrix and a floor that disagrees with
  its spec; it also runs the rewire over every key to count degenerate and
  low-change keys. The file records one digest per `(horizon, fold_id,
  df_floor)` plus the freeze digest and the single device class every fit ran
  on, and it never contains forecasts, losses or outcomes.
- `read_arm1_digest(path) -> Arm1Digest`: parses and validates the file under
  `ARM1_DIGEST_SCHEMA`. A missing or unreadable file raises `OSError`,
  malformed content `ValueError`; either way the caller stops before any fit.
- `check_arm1_source_graphs(rebuilt, digest, *, freeze_digest=None,
  control_device_class=None) -> None`: the pre-fit hard stop. `rebuilt` holds
  the tensors and node order the control run is about to use, keyed
  `(horizon, fold_id, df_floor)`; a key the file requires but `rebuilt` lacks,
  a key `rebuilt` holds that the file does not mention, a digest mismatch, a
  different freeze or a different device class stops the run with the
  offending keys. The rebuilt keys and the file's keys must be the same set.
  A partial rebuild is refused.
- `empty_graph(node_ids, horizon, fold_id, floor) -> EdgeIndex`: Arm 5's
  canonical empty graph (`edge_index` `[2, 0]`, `edge_type` `[0]`, keyed to
  `ZERO_GRAPH_ARM`). The floor does not affect the graph but is validated
  here, so a spec wired to an unapproved floor is caught before a fit.
- `source_edgeset(record, *, fold, horizon, excluded_pairs=()) -> EdgeSet`:
  the actual Arm 1 `EdgeSet` behind a `GraphRecord`. It preserves the
  record's estimator and lag order, so a Spearman fallback stays
  `estimator="correlation"` and `lag_order=1`; the record's fallback flag is
  passed separately because it is not an `EdgeSet` field.
- `class ControlGraph(arm, edge_index, report)`: one Arm 4/5 graph and its
  per-key provenance report.
- `control_graph(arm, *, node_ids, horizon, fold_id, floor, source=None,
  source_edge_index=None, source_fallback=False, admissible=(),
  attempt_budget=None, relation_sources=None) -> ControlGraph`: Arm 4 rewires
  the supplied Arm 1 source; Arm 5 returns the canonical empty graph. The
  report records `source_estimator`, `source_fallback`, `source_lag_order`,
  `source_excluded_pairs`, `source_graph_digest`, `rewired_graph_digest`,
  `seed`, `attempt_budget`, `attempts`, `accepted`, `changed_edges`,
  `changed_fraction`, `degenerate`, `low_change` and `empty_graph`. Arm 1 is
  refused because it is not a control. `relation_sources` is the power-screen
  path: one `EdgeSet` per relation. When it is omitted or relation 1 is empty
  the original-screen path and report keys are unchanged. A power entry adds a
  per-relation `relations` block and reports `changed_fraction` and
  `low_change` over all edges.
- `write_rewire_report(path, entries, *, freeze_digest, period, arms,
  node_ids) -> Path`: writes `REWIRE_REPORT_SCHEMA`, the freeze digest, the
  period, the control arms, the node order and the sorted per-key reports
  beside the control fits.
- `worker_device_class(device) -> dict`: runs `device_class` in a spawned
  worker rather than the notebook parent, so the pre-fit class check reflects
  the process that will fit.
- `class PreflightKey(horizon, fold_id, floor, digest, source_edges,
  attempt_budget, attempts, accepted, changed_edges, changed_fraction,
  degenerate, low_change)` and `class PreflightReport(freeze_digest,
  device_class, digest_path, n_roots, n_fits, keys)`: one key's exact rewire
  outcome and the report's counts (`total`, `degenerate_count`,
  `low_change_count`). `LOW_CHANGE_THRESHOLD = 0.50` is the descriptive
  "low-change" label; no percentage gates anything.

### Tests

`tests/shared/test_tuning_protocol.py` (34 tests), `test_tuning_selection.py`
(18), `test_tuning_search.py` (30), `test_tuning_staged.py` (19),
`test_tuning_registry.py` (47), `test_tuning_graph.py` (32),
`test_tuning_providers.py` (20), `test_tuning_benchmarks.py` (48) and
`test_tuning_freeze.py` (81), `test_tuning_oos.py` (13),
`test_tuning_v2.py` (16),
`test_tuning_handoff.py` (33) and `test_tuning_controls.py` (75) — 450 tests.
The search suite runs the baseline and both de-escalation records through the
same `run_plan` and requires the fit counts the record implies rather than a
literal; the staged suite drives `run_staged_search` with a synthetic runner and
pins the DU-007 sequence — one shared head screen per horizon, A4 and N9
retained against a cheaper competitor, ten new cross-block fits per cell with
the two A4 / floor-30 fits reused, and a winner chosen from the union (an
initial profile can beat every cross-block candidate); the registry suite
verifies every approved vector and proves a one-field mutation moves the
digest; the freeze suite covers the round trip, a one-byte tamper, a rehashed
wrong policy rejected against an external expectation, wrong seed roles,
missing origins, wrong graph/floor/cell, the test-only artefact and post-freeze
retuning. None of them fits the real data: the data is the synthetic provider's
and says so.

`test_tuning_handoff.py` (33 cases) pins the resolver: an unset required
variable stops with a message naming it, an explicit argument overrides the
variable, `ABACUS_6A_ARM1_ROOTS` splits on `os.pathsep` into several roots, an
empty entry and a call with nothing to resolve raise, partial resolution
leaves the input the caller did not ask for `None`, there is no default
location, and a grep-style check confirms no handoff path is hard-coded
elsewhere in the new modules or notebook cells.
`test_tuning_controls.py` (75 cases) covers the rewire and the preflight: the
stable seed and its independence from `PYTHONHASHSEED`, the budget constant and
the STOP-2b plateau ladder (small synthetic 30-node graphs, the chosen point
within five percentage points of its 10x reference), a nontrivial seeded
rewire invariant to input edge order and shared across seeds and cases, exact
in/out degrees with no duplicate or self-loop and every new pair inside the
family, the exact degenerate test on star, reciprocal-pair, fallback and
narrow-family fixtures (returning Arm 1's graph, flagged), the `EdgeSet`
contract, the graph digest's order invariance and node-order sensitivity,
Arm 5's empty graph, the digest file's round trip and its refusals
(overlapping roots, inconsistent seed copies, a wrong floor, a malformed
schema), the pre-fit hard stop (a changed edge, a missing or unexpected key, a
wrong node order, a wrong freeze, a missing or unreadable file and a
mismatched device class each stop before any fit), and the all-keys preflight
counts.

---

# Notebook compatibility modules

The small `notebook/abacus_*.py` files are compatibility re-export shims, not
independent implementations, for seven of the ten names. Every one of
`abacus_alignment.py`, `abacus_diagnostics.py`, `abacus_provenance.py`,
`abacus_scaling.py`, `abacus_temporal.py`, `abacus_timing.py`, and
`abacus_transformations.py` imports its public names
directly from the corresponding `abacus_core` submodule and re-exports them,
often with `as`-aliasing. Their own module docstrings say so explicitly
("Compatibility imports for the canonical shared alignment rules",
"Compatibility imports for the shared timing contract", and so on).
`abacus_series.py` and `abacus_alfred.py` are slightly heavier: they still
import the real implementation from `abacus_core.series`/`abacus_core.alfred`
but wrap a couple of functions to restore a legacy call signature:
`abacus_series.py` adds a default `project_root` (the notebook's own parent
directory) when the caller omits one, and `abacus_alfred.py` adds a
notebook-specific FRED-API-key lookup (Colab `userdata` first, then
`os.environ`) that `abacus_core.alfred` itself does not perform.
`abacus_baselines.py` is the one outlier: it contains real, self-contained
logic (SARIMA/XGBoost fixed-parameter baseline fitting) with no
`abacus_core` import at all: it is not a compatibility shim, it's a
standalone notebook-bundle module referencing helpers (`canonical_hash`,
`forecast_ids`, `disclosed_history`) that are expected to already be in
scope from the other shim modules when the notebook is assembled.

## notebook/abacus_alfred.py

Compatibility layer over `abacus_core.alfred` for the notebook's historical
ALFRED-client call shapes. It re-exports the core client, models
(`AlfredClient`, `AcquisitionResult`, `ResponseReceipt`), and constants
(`FRED_BASE_URL`, `FRED_RETRIES`, etc.) unchanged, and re-exports temporal
validators from `abacus_core.temporal`. Beyond re-export it adds the
notebook-environment convention of resolving the FRED API key from Google
Colab's secrets store before falling back to `os.environ`, and preserves
several legacy function signatures (optional `project_root`,
notebook-scoped `key_provider` binding) that differ slightly from the
current `abacus_core` calling convention.

### Public API

- `_read_fred_key() -> str`: returns the FRED API key, first importing
  `google.colab.userdata` and calling its `get("FRED_API_KEY")` (any
  exception from that path is swallowed), then falling back to
  `os.environ.get("FRED_API_KEY")`; raises `RuntimeError` if neither yields a
  key.
- `acquire_csv_if_absent(store, expectations, *, client_factory,
  source_code_sha256, snapshot_id=None) -> Snapshot`: explicit "read, and
  only acquire if genuinely absent" flow under an exclusive `SnapshotWriter`
  lease; validates argument types and the SHA-256 shape before touching the
  store.
- `build_macro_frame(series_ids, start, end, as_of=None, *,
  declarations=None, transport=None, timeout=..., retries=..., page_limit=...)
  -> pd.DataFrame`: thin wrapper over `abacus_core.alfred.build_macro_frame`,
  injecting `_read_fred_key` as the `key_provider`.
- `load_series_config(project_root=None) -> tuple[SeriesRegistry,
  SeriesContract]`: delegates to `abacus_series.load_series_config`.
- `selected_series(registry, contract, purpose="model_v1") ->
  list[SeriesDeclaration]`: delegates to `abacus_series.selected_series`.
- `build_macro_frame_from_config(project_root, start, end,
  purpose="model_v1", **kwargs) -> pd.DataFrame`: loads config, selects the
  declared series, and calls `build_macro_frame`.

### Tests

`notebook/tests/test_alfred.py` (imports `abacus_alfred as alfred`) and
`notebook/tests/test_csv_source.py` (imports `AlfredClient` from
`abacus_alfred`, asserts `adapter.__file__` resolves to
`notebook/abacus_alfred.py`, and exercises `acquire_csv_if_absent` through
many scenario tests). Also `tests/shared/test_alfred.py`, whose
`test_notebook_key_convention_uses_only_injected_colab_and_environment`
imports `abacus_alfred` and drives `_read_fred_key` through both the Colab
and environment branches.

## notebook/abacus_alignment.py

Pure compatibility re-export of the shared monthly-alignment rules. It
exposes no logic of its own; every name comes straight from
`abacus_core.alignment`: `ALIGNMENT_COLUMNS`, `AlignmentError`,
`AlignmentPolicy`, `align_monthly`.

### Tests

`notebook/tests/test_alignment.py` (imports `abacus_alignment as
notebook_alignment` and compares it against `abacus_core.alignment as
shared_alignment`).

## notebook/abacus_baselines.py

The one module in this set that is not a shim: fixed, untuned development
baselines (SARIMA and XGBoost) for the monthly first-disclosed
year-over-year CPI fraction target, meant to be embedded in the portable
notebook bundle. The module docstring states its scope explicitly: "Monthly
first-disclosed YoY CPI fractions only. No tuning or test-score selection."
It fits a SARIMA(1,0,0)(1,0,0,12) model and a shallow XGBoost regressor
(`max_depth=2`, `n_estimators=50`) with parameters frozen in
`baseline_settings`, and only proceeds when the target spec matches an exact
supported shape (monthly, fraction units, lead 1, one of
`sim_cpi`/`macro_0`/`CPIAUCSL`). It relies on names (`canonical_hash`,
`forecast_ids`, `disclosed_history`) that are not imported in the file;
they are expected to already be available in the shared notebook namespace
(coming from `abacus_provenance.py` and `abacus_temporal.py`). It is not
wired into `notebook/Abacus_Unified_STGNN_FINAL.ipynb`.

### Public API

Unlike every other module in this reference, this file carries no type
annotations at all; the return shapes below are described, not declared.

- `baseline_design(dataset)`: flattens each dataset item's model window plus
  auxiliary features into one row per sample.
- `baseline_settings(seed)`: returns the frozen SARIMA and XGBoost
  hyperparameter dicts, with `random_state=seed` for XGBoost.
- `development_baselines(data, fold, spec, datasets, seed)`: fits both
  baselines against the common train/test split for one
  fold, returning `(predictions, status_output)` dictionaries keyed by
  baseline name; each status entry records fit hashes, convergence/
  dependency/short-sample failure reasons, and per-origin SARIMA rolling-
  forecast diagnostics. It raises `ValueError` if any training label's
  `known_at` exceeds the fold's common cutoff, and treats missing
  `xgboost`/`statsmodels` dependencies, non-finite inputs, non-convergence,
  and non-consecutive monthly history as explicit non-fatal statuses rather
  than exceptions.

### Tests

None anywhere in the repository. Outside this document, the module is named
only by the blocked-import sets in `tests/shared/test_alfred.py` and
`notebook/tests/test_alfred.py`, and by the corresponding note in
[docs/architecture.md](architecture.md).

## notebook/abacus_diagnostics.py

Pure compatibility re-export of `DiagnosticReport`, `StationarityStatus`,
`diagnose_monthly` from `abacus_core.diagnostics`. No notebook-specific
logic.

### Tests

None in `notebook/tests/`. Exercised by `tests/shared/test_diagnostics.py`
(`WrapperAndImportTests`), which imports `abacus_diagnostics` and asserts each
re-exported object is the same object as in `abacus_core.diagnostics`, plus a
subprocess import-guard test.

## notebook/abacus_provenance.py

Pure compatibility re-export of `canonical_hash`, `capture_panel`,
`capture_edges` from `abacus_core.provenance`.

### Tests

None in `notebook/tests/`. Exercised by `tests/shared/test_provenance.py`
(`ImportCompatibilityTests`), which loads `notebook/abacus_provenance.py` by
path and checks `__all__`, object identity, and parameter names for all three
re-exports.

## notebook/abacus_scaling.py

Pure compatibility re-export of `ChannelKind`, `ChannelPolicy`,
`FeatureArray`, `FittedScaler`, `ScaledArray`, `ScalerFitRecord`,
`ScalingError`, `ScalingTreatment`, `TrainingPositions`, `fit_channel_scaler`,
`fit_scaler`, `inverse_transform_features`, `transform_features` from
`abacus_core.scaling`, including that module's own `__all__`.

### Tests

None in `notebook/tests/`. Exercised by `tests/shared/test_scaling.py`
(`WrapperAndImportTests`), which imports `abacus_scaling` and asserts
`__all__` equality and per-name object identity against `abacus_core.scaling`.

## notebook/abacus_series.py

Compatibility layer over `abacus_core.series` for the ALFRED
series-declaration registry/contract validator. Re-exports the core types
and `selected_series` unchanged, but wraps `validate_series_config` and
`load_series_config` so that when a caller omits `project_root` (and, for
validation, omits `evidence_documents`), the module defaults to the
repository root inferred from its own file location, restoring the legacy
no-argument call shape the notebook code used before the shared validator
required an explicit root. Also runnable as a script (`__main__` block) to
print the registry candidate count, `model_v1` selection, cadence probes,
and the canonical config digest.

### Public API

- `validate_series_config(registry, contract, *, project_root=None,
  evidence_documents=None) -> None`: validates using the legacy local root
  when neither `project_root` nor `evidence_documents` is given, otherwise
  delegates straight to `abacus_core.series.validate_series_config`.
- `load_series_config(project_root=None, *, evidence_documents=None) ->
  tuple[SeriesRegistry, SeriesContract]`: same default-root fallback,
  delegates to `abacus_core.series.load_series_config`.
- `selected_series`, `SeriesConfigError`, `canonical_config_digest`:
  re-exported unchanged.

### Tests

`notebook/tests/test_series_config.py` (imports `SeriesConfigError,
canonical_config_digest, load_series_config` from `abacus_series`).
`notebook/tests/test_alfred.py` also imports `load_series_config` from
`abacus_series` for its own fixture setup. `tests/shared/test_series.py`'s
`test_legacy_wrapper_uses_canonical_functions_error_class_and_default_root`
loads this file by path and is the only test of the default-root fallback
described above.

## notebook/abacus_temporal.py

Pure compatibility re-export of the shared temporal-rules module
(`abacus_core.temporal`): the largest re-export surface in this set,
covering event validation, as-of reconstruction, revenue/CPI target
construction, and causal node-feature assembly: `TEMPORAL_SCHEMA,
EVENT_COLUMNS, LABEL_COLUMNS, validate_events, events_asof, first_disclosed,
history_asof, fiscal_revenue_events, revenue_targets, shift_target,
available_labels, typed_change, validate_temporal_cache, monthly_targets,
target_from_history, disclosed_history, target_aux, fit_positions,
forecast_ids, fit_mase_history, causal_node_features`. No logic of its own.

### Tests

`notebook/tests/test_temporal.py` loads this file directly by path via
`importlib.util` and calls the re-exported functions, so it verifies the
shim resolves, but the behavior it exercises is `abacus_core.temporal`'s, not
a separate copy. `notebook/tests/test_alfred.py` also imports several names
from `abacus_temporal` for its own fixtures.

## notebook/abacus_timing.py

Pure compatibility re-export of `DateLike, FoldWindow, RollingStatus,
RollingUnavailableError, TimingError, TimingMode, TimingPolicy,
VALIDATION_LABEL_BOUND, ValidationTrim, build_monthly_folds,
eligible_label_positions, scoreable_validation_origins` from
`abacus_core.timing`.

### Tests

None in `notebook/tests/`. Exercised by `tests/shared/test_timing.py`, which
loads this file by path twice (once plainly and once under an
import/network guard) and asserts `__all__` parity and per-name identity
against `abacus_core.timing`.

## notebook/abacus_transformations.py

Pure compatibility re-export of `CPIOutputs, DEFAULT_TRANSFORMATION_POLICY,
OutputDefinition, SelectionMode, TRANSFORMATION_COLUMNS,
TransformationError, TransformationPolicy, TransformationRecord,
cpi_outputs, transform_cpi, transform_monthly` from
`abacus_core.transformations`.

### Tests

None in `notebook/tests/`. Exercised by
`tests/shared/test_transformations.py` (`WrapperTests`), which imports
`abacus_transformations` and asserts object identity and `__all__` parity
against `abacus_core.transformations`.

## notebook/\_snapshot_evidence.py

An authoring-side helper for producing and verifying the "evidence excerpt"
resources (`resources/evidence/combined.excerpt.md`,
`resources/evidence/companion.excerpt.md`, `resources/evidence/snapshot.json`)
that back the series registry's evidence citations. Its docstring frames it
precisely: "Optional local authoring helper for the bounded, labeled
research excerpts... Only `abacus_core.series` decides declaration/evidence
validity. These spans prove consistency with a captured source, not
provider qualification or complete research context." It reads the two full
research documents plus the two config files, locates every locator string
cited by the registry/contract's `evidence` entries, extracts the minimal
set of lines needed to cover each cited locator (plus enclosing
headings/table rows/list continuations and named required context
sections), and writes out excerpt Markdown files annotated with
source-line/byte-offset provenance plus a JSON manifest recording SHA-256
commitments for every input and output file and the canonical config digest.
Every read re-verifies file identity (device/inode/size/mtime/ctime) between
open and close to catch concurrent modification, and every capture/publish
path re-validates the freshly-read bytes against
`abacus_core.series.validate_series_config` before anything is written, so
what it validates is that the excerpt text is a faithful, byte-traceable,
locator-complete subset of the live research documents and configs,
consistent with what the central series validator currently accepts, not
that the underlying research claims are true or that the provider data is
fit for use.

### Public API

- `SnapshotError(ValueError)`: raised for any drift, missing resource,
  malformed input, or verification failure.
- `Commitment`, `Span`, `Document` (`TypedDict`s): shapes for a file's
  hash/length commitment, one excerpted line's source/output byte offsets
  and hash, and one document's full excerpt record.
- `FileBytes` (frozen dataclass: `path`, `data`) with `.commitment() ->
  Commitment`.
- `EvidenceSnapshot` (frozen dataclass: `inputs: tuple[FileBytes,...],
  resources: tuple[FileBytes,...]`) with `.evidence_documents() ->
  dict[str,str]`, returning the decoded excerpt text keyed by document name
  for the central validator.
- `capture_snapshot(*, source_root) -> EvidenceSnapshot`: reads configs and
  source research documents, re-validates via
  `abacus_core.series.validate_series_config`, checks the registry's series
  count/ordering against the active contract schema (33 for a source-preview
  schema, `abacus-macro-data-contract-v3` or `-v4`, else 38), builds the two
  excerpts and the manifest, and re-checks input identity again before
  returning.
- `recheck_snapshot(*, source_root, resource_root) -> EvidenceSnapshot`:
  recaptures a fresh snapshot and asserts it matches what is already
  published on disk, rejecting stale or divergent published resources.
- `publish_snapshot(snapshot, *, source_root, resource_root) -> None`:
  writes the excerpt/manifest files only if none of them already exist; if a
  complete identical set already exists, it verifies and returns without
  writing; on any failure partway through, it removes only the files this
  call itself created, leaving concurrent edits or restarts untouched.
- `main() -> None`: CLI entry point (`python notebook/_snapshot_evidence.py
  {write|check} --source-root ... --resource-root ...`) for writing or
  checking the evidence snapshot by hand. No test, CI workflow, or script in
  this repository invokes it; `tests/shared/test_evidence_snapshot.py` calls
  `capture_snapshot`/`recheck_snapshot`/`publish_snapshot` directly. Note
  that `notebook/` has no `__init__.py`, so the `python -m
  notebook._snapshot_evidence` form works only when no installed package
  named `notebook` shadows the directory.

### Tests

`tests/shared/test_evidence_snapshot.py` is the only file in the repository
importing or exercising `_snapshot_evidence`. This matches the README's
characterization of it as "an independent evidence-validation helper
required by the shared tests" rather than part of the notebook's own
read-only test coverage.

## notebook/Abacus_Unified_STGNN_FINAL.py

The nbconvert Python export of the main deliverable notebook,
`notebook/Abacus_Unified_STGNN_FINAL.ipynb`. Counting cell boundaries in the
export gives 11 cells, matching the README's stated cell count.

Step by step:

1. Markdown cell: title "Project Abacus — Unified macroeconomic and
   fiscal-revenue forecasting" and a description stating the notebook reads
   the materialized source-preview CSV into `master_features_df` and
   previews head/tail, and does not materialize or revalidate the pipeline.
2. Code cell: defines `FEATURES_CSV` as the relative path to
   `data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv`,
   defines `find_project_root` (walks up from the notebook's directory
   looking for that file), and computes `PROJECT_ROOT`.
3. Code cell: reads the CSV with `pandas.read_csv(...,
   float_precision='round_trip')` into `master_features_df`: this is the
   only data-loading step, and it is a plain `pandas.read_csv` call with no
   network access, credentials, or manifest/hash validation.
4. Code cell: prints row/column counts, the number of `__level__value`
   source channels, and per-channel missing-row counts.
5. Code cell: `master_features_df.head()`.
6. Code cell: `master_features_df.tail()`.
7. Code cell: imports `adfuller, kpss` from `statsmodels.tsa.stattools` and
   lists CPI-related columns.
8. Code cell: drops NaNs from `CPIAUCNS__level__value`, runs the Augmented
   Dickey-Fuller test and the KPSS test on that series, and builds a
   `pd.Series` summarizing observation count, p-values, and 5%-level
   reject/no-reject flags.
9. Markdown cell: states the ADF/KPSS output is "descriptive diagnostics"
   and that the p-values "do not establish a stationarity conclusion or
   select a transformation."
10. Code cell: builds a `matplotlib` line plot of `CPIAUCNS__level__value`
    over `origin` and calls `plt.show()`.
11. Code cell: empty trailing cell.

Variables produced: `PROJECT_ROOT`, `FEATURES_CSV`, `features_path`,
`master_features_df`, `level_value_columns`, `level_missing_columns`,
`missing_rows_by_channel`, `series` (the cleaned CPI level series),
`adf_stat`/`adf_pvalue`/`kpss_stat`/`kpss_pvalue`, `results`, `plot_df`.

**On the "read-only" claim:** the notebook does more than a bare
`pandas.read_csv` plus head/tail (it also runs two statistical stationarity
tests, ADF and KPSS, and renders a matplotlib plot), but neither is model
training, parameter fitting, or forecast generation. There is no train/test
split, no model object instantiated or fit, no forecast output, and no
import of `abacus_baselines`, `xgboost`, `statsmodels.tsa.statespace`, or any
graph/ST-GNN code. The notebook's own markdown cell and
`notebook/tests/test_starter_notebook.py` (which asserts the exported script
matches a fresh `nbconvert` export of the `.ipynb`, the script's stdout,
shape `(432, 464)`, and that some code cell contains
`adfuller`+`kpss`+`CPIAUCNS__level__value` while another contains `plt.plot`
on that column) both treat the ADF/KPSS/plot cells as fixed, non-training
diagnostics. So `docs/data-pipeline.md`'s phrasing that the notebook "only
reads the feature CSV with pandas into `master_features_df` and displays its
head and tail" is an understatement of what it displays (it
also computes diagnostics and plots) but not of what it does
structurally: there is exactly one data-loading step and no acquisition,
materialization, training, or forecast code path.

### Tests

`notebook/tests/test_starter_notebook.py`.

## notebook/load_published_data.py

A separate, smaller example notebook export demonstrating how to load the
published `model_v1` ALFRED snapshot through the typed shared reader rather
than through the derived-v5 CSV. Its own markdown cell states it is "a small
read-only consumer example," that "the snapshot, configuration, resource
identities, and observation history are verified at load time," and that "no
transformation, alignment, fit, or inference occurs."

Step by step:

1. Markdown cell: description as above.
2. Code cell: defines `find_project_root` (searches upward for
   `config/alfred_series.json`, `data/alfred/model_v1/selection.csv`, and
   `src/abacus_core`), sets `PROJECT_ROOT`, `DATA_ROOT`, and inserts `src/`
   onto `sys.path`.
3. Code cell: imports `Snapshot, SnapshotAbsent, SnapshotExpectations,
   SnapshotStore` from `abacus_core.cache`; `AcquisitionRequestV1` from
   `abacus_core.contracts`; `FilePayload` from `abacus_core.delivery`;
   `load_series_config, selected_series` from `abacus_core.series`;
   `SOURCE_RESOURCE_PATHS, SourceResourceSet` from
   `abacus_core.source_resources`. Defines `load_published_model_v1(project_root,
   data_root) -> Snapshot`, which loads the series registry/contract, reads
   the two evidence documents from disk, builds an `AcquisitionRequestV1`
   from the contract's declared `source_request`, builds a
   `SourceResourceSet` from the fixed resource file paths, constructs
   `SnapshotExpectations`, and calls `SnapshotStore(data_root).read("model_v1",
   expectations=expectations)`; raises `FileNotFoundError` if the snapshot
   is absent, `TypeError` if the store returns something unexpected.
4. Code cell: calls `load_published_model_v1`, producing `SNAPSHOT`,
   `EVENTS = SNAPSHOT.events`, `EVENTS_WITH_STATE =
   SNAPSHOT.events_with_state()`; prints the snapshot ID and validated
   event-row count; displays `EVENTS.head()`; builds and displays
   `state_counts`: a per-series count of `finite`/`missing`/`withdrawn`
   event states.

This file reads the raw event-history snapshot (not the derived feature
CSV) through the typed `SnapshotStore`/`SnapshotExpectations` reader, which
does hash/identity verification at load time, a stronger guarantee than the
plain `pandas.read_csv` in `Abacus_Unified_STGNN_FINAL.py`. It performs no
transformation, alignment, fit, or forecasting, consistent with its own
markdown claim.

### Tests

None. Unlike `Abacus_Unified_STGNN_FINAL.py`, this export is not executed by
any test and is not covered by the CI notebook/export parity gate
(`.github/workflows/csv-quality.yml` checks only
`Abacus_Unified_STGNN_FINAL`), so drift between
`load_published_data.ipynb` and this export would go undetected.

# Report scripts

## scripts/report_figures.py

Draws Figures 4.1, 4.2 and 4.3 of the final report as 300 dpi PNGs in an
untracked `report_figures/` folder (`--out` changes it). It reads every input
with `git show <ref>:<path>` (`--ref`, default `origin/main`), never from the
working tree, so the figures are tied to a commit. The report's figures were
drawn at `a2f25b8`; `--ref a2f25b8` reads exactly that data, since the default
moves with each fetch. It imports nothing from
`abacus_core` and touches no model or evaluation code.

| Figure | Input | Drawn |
|---|---|---|
| 4.1 | `data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv` | Share of the 33 `__value` columns populated at each of the 432 monthly origins |
| 4.2 | `data/derived-v5/master_events.csv` | CPIAUCNS level and `100 * (ln P_t - ln P_{t-12})`, two panels; missing months stay gaps |
| 4.3 | `verification/6a-arm45-oos/attribution/attribution.json` | `adjusted_mase_delta_median` at h = 6 for arm4 ("Rewired graph") and arm5 ("No graph") in both cases |

### Invariants

- Each figure is saved only after its checks pass: the report's quoted
  aggregates (overall and yearly availability for 4.1; the minimum, maximum,
  their months, and October 2025 as the only missing month for 4.2; the four medians for
  4.3), compared at the precision the report quotes them. A failed check skips
  that figure, and the script exits 1.
- Figure 4.2 keeps the later `known_at` where a month has two vintages, and
  never interpolates a missing month.

### Tests

None. The checks inside the script are its only verification.
