"""Local authoring consumer checks; each case uses a fresh isolated interpreter.

Notebook discovery already binds a recovered adapter. Never evict or relabel it:
these children explicitly import the current local adapter/core and reuse the
independent reader fixtures. Full delivery parity belongs to later promotion.
"""
from __future__ import annotations

import builtins
import importlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import ExitStack, contextmanager
from datetime import datetime
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class AttemptGuard:
    """Record forbidden attempts before raising, including caught exceptions."""

    def __init__(self, *, acquisition=False, readonly=False):
        self.acquisition = acquisition
        self.readonly = readonly
        self.active = False
        self.attempts = []

    def deny(self, label):
        self.attempts.append(label)
        raise AssertionError("FORBIDDEN_ATTEMPT: " + label)

    def audit(self, event, args):
        if not self.active:
            return
        if event.startswith("socket.") or event in ("http.client.connect", "http.client.send"):
            self.deny("network")
        if event.startswith(("subprocess.", "os.exec", "os.posix_spawn")) or event == "os.system":
            self.deny("process")
        if event == "open":
            path, _mode, flags = args
            if isinstance(path, (str, bytes)):
                parts = os.fsdecode(path).replace("\\", "/").split("/")
                if any(p == ".env" or p.startswith(".env.") or p == ".netrc" for p in parts):
                    self.deny("credential_file")
            if self.readonly and isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                self.deny("write")
        if self.readonly and event in {"os.mkdir", "os.remove", "os.rename", "os.rmdir", "os.link", "os.symlink"}:
            self.deny("write")

    def profile(self, frame, event, arg):
        if event != "call":
            return
        module = frame.f_globals.get("__name__", "")
        name, qualified = frame.f_code.co_name, frame.f_code.co_qualname
        if module in {"abacus_alfred", "abacus_core.alfred"} and name == "_read_fred_key":
            self.deny("key_provider")
        if module == "abacus_core.transport" and qualified.startswith("RequestsTransport."):
            self.deny("provider_transport")
        if not self.acquisition:
            if module == "abacus_core.alfred" and (qualified.startswith("AlfredClient.") or name == "_fetch_json"):
                self.deny("client")
            if module == "abacus_core.cache_writer" and qualified == "SnapshotWriter.__init__":
                self.deny("writer")
        if module == "abacus_core.cache_writer" and name == "publish_new_selection":
            self.deny("new_selection")
        if name in {"fit", "fit_transform", "partial_fit"}:
            self.deny("fit")

    @contextmanager
    def watching(self):
        original_get = type(os.environ).__getitem__
        original_import, original_module = builtins.__import__, importlib.import_module
        previous_profile = sys.getprofile()

        def environment_get(environ, key):
            if re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|FRED", key, re.I):
                self.deny("credential")
            return original_get(environ, key)

        def check_import(name):
            if name == "google.colab" or name.startswith("google.colab."):
                self.deny("colab")
            if name.split(".")[0] in {"torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels"}:
                self.deny("model_import")

        def guarded_import(name, *args, **kwargs):
            check_import(name)
            return original_import(name, *args, **kwargs)

        def guarded_module(name, *args, **kwargs):
            check_import(name)
            return original_module(name, *args, **kwargs)

        sys.addaudithook(self.audit)
        with ExitStack() as stack:
            stack.enter_context(patch.object(type(os.environ), "__getitem__", environment_get))
            stack.enter_context(patch.object(builtins, "__import__", guarded_import))
            stack.enter_context(patch.object(importlib, "import_module", guarded_module))
            self.active = True
            sys.setprofile(self.profile)
            try:
                yield self
            finally:
                sys.setprofile(previous_profile)
                self.active = False
                if self.attempts:
                    raise AssertionError("FORBIDDEN_ATTEMPTS: " + ",".join(self.attempts)) from None


class FixtureTransport:
    """Actual HTTPTransport seam: check every parameter and return original bytes."""

    def __init__(self, fixture, calls):
        self.fixture, self.calls, self.index = fixture, calls, 0

    def get(self, url, *, params, timeout):
        from abacus_core.transport import ResponseData
        receipt = self.fixture.receipts[self.index]
        self.index += 1
        assert url == "https://api.stlouisfed.org/fred/" + receipt["endpoint"]
        assert dict(params) == receipt["request_json"] | {"api_key": "fixture-only"}
        assert timeout == self.fixture.request["options"]["timeout"]
        self.calls.append((receipt["series"], receipt["role"], receipt["page_index"]))
        return ResponseData(200, self.fixture.bodies[receipt["entity_sha256"]])


def fixture_client(fixture, calls):
    from abacus_alfred import AlfredClient
    transport = FixtureTransport(fixture, calls)
    times = iter(datetime.fromisoformat(r["retrieved_at_utc"]) for r in fixture.receipts)

    def key():
        calls.append("key")
        return "fixture-only"

    return AlfredClient(transport=transport, key_provider=key, clock=lambda: next(times))


def tree(root):
    """Include files, links and directories; never follow an unsafe fixture link."""
    result = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        content = os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file() else None
        result[str(path.relative_to(root))] = (info.st_ino, info.st_mode, info.st_mtime_ns, content)
    return result


PRELUDE = '''
import copy, hashlib, inspect, json, os, sys
from pathlib import Path
from unittest.mock import patch
from datetime import datetime
import pandas as pd
import abacus_alfred as adapter
from abacus_core import alfred as core
from abacus_core.cache import ReadLimits, Snapshot, SnapshotAbsent, SnapshotError, SnapshotExpectations, SnapshotStore
from abacus_core.cache_writer import SnapshotWriter, SnapshotWriteError, WriterLease
from abacus_core.contracts import AcquisitionRequestV1
from test_csv_snapshots import Fixture, GOLDENS, OBSERVATIONS, MANIFEST, SELECTION, wire, jc, sha, raw
from test_csv_source import AttemptGuard, FixtureTransport, fixture_client, tree
assert Path(adapter.__file__).resolve() == project / 'notebook/abacus_alfred.py'
for name, module in list(sys.modules.items()):
    if name == 'abacus_core' or name.startswith('abacus_core.'):
        assert Path(module.__file__).resolve().is_relative_to(project / 'src/abacus_core'), name
fixture = Fixture()
expected = fixture.expectations()
store = SnapshotStore(root)
attempts = []
def forbidden_factory():
    attempts.append('factory')
    raise AssertionError('factory must not run')
def consume(**kwargs):
    return adapter.acquire_csv_if_absent(store, expected, client_factory=forbidden_factory,
        source_code_sha256='b' * 64, **kwargs)
def reject(call, code, role=None):
    before = tree(root)
    with AttemptGuard(readonly=True).watching():
        try:
            call()
        except SnapshotError as error:
            assert error.code == code, (error.code, code)
            if role is not None:
                assert error.role == role, (error.role, role)
        else:
            raise AssertionError('invalid source accepted')
    assert attempts == []
    assert tree(root) == before
'''


class CsvSourceTests(unittest.TestCase):
    def run_case(self, code, *, prelude=True, failure=None):
        with tempfile.TemporaryDirectory(prefix="abacus-csv-consumer-") as tmp:
            root = Path(tmp).resolve()
            setup = ("import sys\nfrom pathlib import Path\n"
                     f"project = Path({str(ROOT)!r})\nroot = Path({str(root)!r})\n"
                     "sys.path[:0] = [str(project / name) for name in ('src', 'notebook', 'notebook/tests', 'tests/shared')]\n")
            result = subprocess.run([sys.executable, "-I", "-B", "-c", setup +
                (PRELUDE if prelude else "") + textwrap.dedent(code)],
                cwd=root, env={}, capture_output=True, text=True, timeout=45)
            if failure is None:
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(result.stderr, "")
            else:
                self.assertNotEqual(result.returncode, 0, "mutant escaped the attempt gate")
                self.assertIn(failure, result.stderr)
            return result.stdout

    def test_hit_returns_exact_reader_carrier_without_callbacks_or_writes(self):
        self.run_case('''
            fixture.write(root)
            original_read = store.read
            observed = []
            def read(*args, **kwargs):
                assert args == ('model_v1',)
                assert kwargs['expectations'] is expected
                value = original_read(*args, **kwargs)
                observed.append(value)
                return value
            before = tree(root)
            with patch.object(store, 'read', side_effect=read), AttemptGuard(readonly=True).watching():
                hit = consume()
                pinned = consume(snapshot_id=hit.snapshot_id)
            assert hit is observed[0] and pinned is observed[1]
            assert (hit.economic_content_sha256, hit.snapshot_id) == GOLDENS['model_v1']
            assert hit.manifest.source_code_sha256 == '7' * 64
            assert hit.events.value.tolist() == [100., 101., 102.5, 3.5]
            assert hit.events_asof('2020-03-10').value.tolist() == [100., 3.5]
            assert hit.events_asof('2020-03-11').value.tolist() == [101., 102.5, 3.5]
            assert [r['value'] for r in hit.raw_missing_observations] == ['.', None]
            assert all(r.local_body_availability == 'raw_bytes_not_distributed' for r in hit.receipts)
            assert tree(root) == before and attempts == []
            assert not (root / 'alfred/.writer').exists()
        ''')

    def test_returned_frames_raw_records_and_receipts_remain_detached(self):
        self.run_case('''
            fixture.write(root, body=True)
            with AttemptGuard(readonly=True).watching():
                hit = consume()
                frame = hit.events
                frame.loc[0, 'value'] = -999.
                frame.attrs['raw_observations'][0]['value'] = 'changed'
                hit.raw_observations[0]['value'] = 'changed'
                hit.raw_missing_observations[0]['value'] = 'changed'
                hit.receipts[0].payload['seriess'][0]['title'] = 'changed'
                manifest = hit.provenance
                manifest['source_code_sha256'] = 'c' * 64
                second = consume()
                pd.testing.assert_frame_equal(second.events, hit.events)
                assert second.raw_observations == hit.raw_observations
                assert hit.raw_observations[0]['value'] == '.'
                assert hit.receipts[0].payload['seriess'][0]['title'] != 'changed'
                assert hit.manifest.source_code_sha256 == '7' * 64
                assert all(r.local_body_availability == 'verified' for r in second.receipts)
            assert attempts == []
        ''')

    def test_absence_real_paginated_client_prepare_order_and_exact_publication(self):
        self.run_case('''
            expected_root = root / 'independent'
            fixture.write(expected_root, body=True)
            data_root = root / 'acquired'
            limits = ReadLimits(rows=100, file_bytes=100000, total_bytes=1000000)
            store = SnapshotStore(data_root, limits=limits)
            order, calls, published = [], [], []
            read_impl, prepare_impl = SnapshotStore.read, WriterLease.prepare
            init_impl, publish_impl = SnapshotWriter.__init__, WriterLease.publish
            acquire_impl = adapter.AlfredClient.acquire_request
            def read(self, purpose, *, expectations, snapshot_id=None):
                assert expectations is expected
                order.append('read')
                return read_impl(self, purpose, expectations=expectations, snapshot_id=snapshot_id)
            def writer_init(self, root_arg, *, limits):
                assert order == ['read']
                assert root_arg == data_root and limits is store.limits
                order.append('writer')
                init_impl(self, root_arg, limits=limits)
            def prepare(self, **kwargs):
                result = prepare_impl(self, **kwargs)
                assert isinstance(result, SnapshotAbsent)
                assert (data_root / 'alfred/.writer/model_v1.pending').is_dir()
                order.append('prepare')
                return result
            def acquire(self, request, *, declarations):
                assert request is expected.request and declarations == expected.declarations
                order.append('acquire')
                return acquire_impl(self, request, declarations=declarations)
            def publish(self, acquired, **kwargs):
                assert kwargs['expectations'] is expected
                assert kwargs['source_code_sha256'] == '7' * 64
                order.append('publish')
                result = publish_impl(self, acquired, **kwargs)
                published.append(result)
                return result
            def factory():
                assert order == ['read', 'writer', 'read', 'prepare']
                assert calls == []
                # Another independently opened descriptor cannot take this lease.
                with patch.object(SnapshotWriter, '__init__', init_impl):
                    try:
                        with SnapshotWriter(data_root).lease('model_v1', wait_seconds=0):
                            raise AssertionError('consumer did not hold an exclusive lease')
                    except SnapshotWriteError as error:
                        assert error.code == 'LEASE_BUSY'
                order.append('factory')
                return fixture_client(fixture, calls)
            with patch.object(SnapshotStore, 'read', read), patch.object(WriterLease, 'prepare', prepare), \
                 patch.object(SnapshotWriter, '__init__', writer_init), patch.object(WriterLease, 'publish', publish), \
                 patch.object(adapter.AlfredClient, 'acquire_request', acquire), AttemptGuard(acquisition=True).watching():
                result = adapter.acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256='7' * 64)
            assert result is published[0]
            assert order[:7] == ['read', 'writer', 'read', 'prepare', 'factory', 'acquire', 'publish']
            assert calls == ['key', ('CPIAUCSL', 'metadata', 0), ('CPIAUCSL', 'observations', 0),
                ('CPIAUCSL', 'observations', 1), ('CPIAUCSL', 'observations', 2),
                ('UNRATE', 'metadata', 0), ('UNRATE', 'observations', 0)]
            # Expected source bytes and digests come entirely from the independent fixture.
            for path in expected_root.rglob('*'):
                if path.is_file():
                    assert (data_root / path.relative_to(expected_root)).read_bytes() == path.read_bytes()
            assert (result.economic_content_sha256, result.snapshot_id) == GOLDENS['model_v1']
            replay = store.read('model_v1', expectations=expected)
            pd.testing.assert_frame_equal(result.events, replay.events)
            assert result.raw_observations == replay.raw_observations
            assert result.provenance == replay.provenance and result.receipts == replay.receipts
            before = tree(data_root)
            with AttemptGuard(readonly=True).watching():
                second = consume()
            assert second.snapshot_id == result.snapshot_id and tree(data_root) == before
            assert attempts == [] and len(calls) == 7
        ''')

    def test_literal_empty_purpose_and_cadence_purpose_acquire_without_defaults(self):
        self.run_case('''
            fixture = Fixture('cadence_probes')
            expected = fixture.expectations()
            (root / 'alfred/cadence_probes').mkdir(parents=True)
            calls = []
            with AttemptGuard(acquisition=True).watching():
                hit = adapter.acquire_csv_if_absent(store, expected,
                    client_factory=lambda: fixture_client(fixture, calls), source_code_sha256='a' * 64)
            assert hit.manifest.request.to_json() == expected.request.to_json()
            assert hit.events.series.tolist() == ['DCOILWTICO', 'GDPC1', 'ICSA']
            assert hit.manifest.source_code_sha256 == 'a' * 64 and calls.count('key') == 1
            assert not (root / 'alfred/model_v1').exists()
        ''')

    def test_competing_process_publishes_between_initial_read_and_prepare(self):
        competitor = '''from pathlib import Path
import sys
project, root = map(Path, sys.argv[1:])
sys.path[:0] = [str(project / p) for p in ('src', 'notebook', 'notebook/tests', 'tests/shared')]
from test_csv_snapshots import Fixture
from test_csv_source import AttemptGuard, fixture_client
from abacus_core.cache_writer import SnapshotWriter
from abacus_core.cache import SnapshotAbsent
f = Fixture()
with AttemptGuard(acquisition=True).watching():
    with SnapshotWriter(root).lease('model_v1') as lease:
        assert isinstance(lease.prepare(expectations=f.expectations()), SnapshotAbsent)
        acquired = fixture_client(f, []).acquire_request(f.expectations().request, declarations=f.declarations)
        hit = lease.publish(acquired, expectations=f.expectations(), source_code_sha256='7' * 64)
print(hit.snapshot_id)
'''
        self.run_case('''
            import subprocess
            competitor = COMPETITOR
            read_impl, prepare_impl = store.read, WriterLease.prepare
            raced, prepared = [], []
            def initial_read(*args, **kwargs):
                absent = read_impl(*args, **kwargs)
                assert isinstance(absent, SnapshotAbsent)
                run = subprocess.run([sys.executable, '-I', '-B', '-c', competitor, str(project), str(root)],
                    env={}, cwd=root, capture_output=True, text=True, timeout=30)
                assert run.returncode == 0, run.stderr
                assert run.stdout.strip() == GOLDENS['model_v1'][1]
                raced.append(tree(root))
                return absent
            def prepare(self, **kwargs):
                result = prepare_impl(self, **kwargs)
                prepared.append(result)
                return result
            # Child orchestration surrounds the guarded consumer boundaries, never a real provider.
            with patch.object(store, 'read', side_effect=initial_read), patch.object(WriterLease, 'prepare', prepare):
                with patch.object(adapter.AlfredClient, '__init__', side_effect=forbidden_factory):
                    hit = consume()
            assert len(raced) == len(prepared) == 1 and hit is prepared[0]
            assert hit.snapshot_id == GOLDENS['model_v1'][1]
            assert attempts == [] and tree(root) == raced[0]
        '''.replace('COMPETITOR', repr(competitor)))

    def test_competing_pending_attempt_never_constructs_this_client(self):
        self.run_case('''
            read_impl = store.read
            before_pending = []
            def initial_read(*args, **kwargs):
                absent = read_impl(*args, **kwargs)
                with SnapshotWriter(root).lease('model_v1') as lease:
                    assert isinstance(lease.prepare(expectations=expected), SnapshotAbsent)
                before_pending.append(tree(root))
                return absent
            with patch.object(store, 'read', side_effect=initial_read), AttemptGuard(acquisition=True).watching():
                try:
                    consume()
                except SnapshotError as error:
                    assert error.code == 'ORPHANED_STORE'
                else:
                    raise AssertionError('pending attempt became absence')
            assert attempts == [] and tree(root) == before_pending[0]
        ''')

    def test_malformed_csv_headers_dates_types_and_commitments_never_fetch(self):
        self.run_case('''
            cases = [('header', 'INVALID_CSV'), ('quote', 'INVALID_CSV'),
                     ('date', 'INVALID_CONTRACT'), ('type', 'INVALID_CONTRACT'),
                     ('duplicate', 'DUPLICATE_OBSERVATION'), ('hash', 'FILE_COMMITMENT_MISMATCH')]
            for label, code in cases:
                root = root / label
                store = SnapshotStore(root)
                f = Fixture()
                if label == 'date': f.observations[0][1] = '2020-02-30'
                if label == 'type': f.observations[0][4] = 'bool'
                if label == 'duplicate': f.observations[1] = f.observations[0][:]
                data = wire(OBSERVATIONS, f.observations)
                if label == 'header': data = data.replace(b'"series"', b'"wrong"', 1)
                if label == 'quote': data += b'"unterminated'
                path = f.write(root, observations_bytes=data)
                if label == 'hash': (path / 'observations.csv').write_bytes(b'changed')
                reject(consume, code, 'observations')
        ''')

    def test_partial_orphan_pending_missing_pins_and_unsafe_paths_preserved(self):
        self.run_case('''
            base = root
            for label in ('receipts', 'snapshot', 'staging', 'pending', 'orphan', 'pinned', 'symlink', 'directory'):
                root = base / label
                store = SnapshotStore(root)
                path = fixture.write(root)
                code, role = 'INCOMPLETE', 'snapshot'
                if label == 'receipts': (path / 'receipts.csv').unlink()
                if label == 'snapshot':
                    import shutil
                    shutil.rmtree(path)
                if label in ('staging', 'orphan'):
                    (root / ('alfred/model_v1/.staging' if label == 'staging' else 'alfred/model_v1/unexpected')).mkdir()
                    code, role = 'ORPHANED_STORE', 'purpose'
                if label == 'pending':
                    (root / 'alfred/.writer/model_v1.pending').mkdir(parents=True)
                    code, role = 'ORPHANED_STORE', 'purpose'
                if label == 'pinned':
                    reject(lambda: consume(snapshot_id='1' * 64), 'PINNED_SNAPSHOT_MISSING', 'snapshot')
                    continue
                if label in ('symlink', 'directory'):
                    source = path / 'observations.csv'
                    source.unlink()
                    if label == 'symlink': source.symlink_to(path / 'receipts.csv')
                    else: source.mkdir()
                    code, role = ('UNREADABLE' if label == 'symlink' else 'UNSAFE_PATH'), 'observations'
                reject(consume, code, role)
            root = base / 'wholly-absent'
            store = SnapshotStore(root)
            reject(lambda: consume(snapshot_id='1' * 64), 'PINNED_SNAPSHOT_MISSING', 'snapshot')
            assert not root.exists()
        ''')

    def test_unreadable_source_and_caller_limits_never_start_writer(self):
        self.run_case('''
            fixture.write(root)
            original_open = os.open
            def denied(path, *args, **kwargs):
                if path == 'observations.csv': raise PermissionError('fixture only')
                return original_open(path, *args, **kwargs)
            with patch('abacus_core.cache.os.open', side_effect=denied):
                reject(consume, 'UNREADABLE', 'observations')
            store = SnapshotStore(root, limits=ReadLimits(rows=1))
            reject(consume, 'LIMIT_EXCEEDED', 'observations')
        ''')

    def test_incompatible_bounds_options_order_panel_purpose_and_resources(self):
        self.run_case('''
            base = root
            for label in ('bounds', 'options', 'order', 'panel', 'purpose', 'resources', 'declarations'):
                root = base / label
                store = SnapshotStore(root)
                fixture = Fixture()
                fixture.write(root)
                request = copy.deepcopy(fixture.request)
                contract = copy.deepcopy(fixture.contract)
                registry = copy.deepcopy(fixture.registry)
                resources = fixture.resources
                if label == 'bounds': request['observation_start'] = '2020-02-01'
                if label == 'options': request['options']['timeout'] = 31.
                if label == 'order':
                    request['series_ids'].reverse()
                    contract['selection']['model_v1'].reverse()
                if label == 'panel':
                    request['series_ids'] = ['CPIAUCSL']
                    contract['selection']['model_v1'] = ['CPIAUCSL']
                    next(row for row in registry['series'] if row['id'] == 'UNRATE')['model_deferral_reason'] = 'fixture deferral'
                if label == 'resources': resources = 'a' * 64
                if label == 'declarations': registry['series'][0]['notes'] += ' fixture change'
                if label == 'purpose':
                    fixture.manifest['archive']['request']['purpose'] = 'cadence_probes'
                    fixture.write(root, rehash=False)
                expected = SnapshotExpectations(request=AcquisitionRequestV1(request), registry=registry,
                    contract=contract, evidence_documents=fixture.documents, resource_sha256=resources)
                code = 'INCOMPATIBLE_RESOURCES' if label in ('resources', 'declarations') else 'INCOMPATIBLE_SCOPE'
                reject(consume, code)
        ''')

    def test_supplied_historical_resources_and_pin_survive_new_current_selection(self):
        self.run_case('''
            historical = fixture.write(root)
            current = Fixture(options={'timeout': 31., 'retries': 2, 'page_limit': 2})
            current.documents['combined'] += '\\nCurrent fixture evidence context B'
            current.resources = sha(jc(current.documents).encode())
            current.manifest['resource_sha256'] = current.resources
            current.write(root)
            before = tree(root)
            with AttemptGuard(readonly=True).watching():
                hit = consume(snapshot_id=historical.name)
            assert hit.manifest.resource_sha256 == expected.resource_sha256 == fixture.resources
            assert hit.manifest.request.to_json() == expected.request.to_json()
            assert hit.manifest.source_code_sha256 == '7' * 64
            assert tree(root) == before and attempts == []
            reject(consume, 'INCOMPATIBLE_SCOPE')
            # Bind B resources to A's request: pinning must still reject this substitution.
            expected = SnapshotExpectations(request=expected.request, registry=current.registry, contract=current.contract,
                evidence_documents=current.documents, resource_sha256=current.resources)
            reject(lambda: consume(snapshot_id=historical.name), 'UNSUPPORTED_HISTORICAL_RESOURCES', 'resources')
            with AttemptGuard(readonly=True).watching():
                try:
                    SnapshotExpectations(request=expected.request, registry=current.registry, contract=current.contract,
                        evidence_documents={}, resource_sha256=current.resources)
                except SnapshotError as error:
                    assert error.code == 'INCOMPATIBLE_RESOURCES'
                else: raise AssertionError('missing historical evidence was accepted')
        ''')

    def test_zero_row_all_missing_and_missing_optional_bodies_are_complete_hits(self):
        self.run_case('''
            base = root
            for label, rows in (('zero', {'CPIAUCSL': [], 'UNRATE': []}),
                ('missing', {'CPIAUCSL': [raw('2020-01-01', '2020-02-10', None)],
                             'UNRATE': [raw('2020-01-01', '2020-02-07', '.')]})):
                root = base / label
                store = SnapshotStore(root)
                f = Fixture(source_rows=rows)
                f.write(root)
                before = tree(root)
                with AttemptGuard(readonly=True).watching():
                    hit = consume()
                assert isinstance(hit, Snapshot) and hit.events.empty
                assert len(hit.raw_observations) == len(hit.raw_missing_observations) == (0 if label == 'zero' else 2)
                assert all(r.local_body_availability == 'raw_bytes_not_distributed' for r in hit.receipts)
                assert tree(root) == before and attempts == []
        ''')

    def test_corrupt_present_and_valid_digest_different_typed_bodies_never_fetch(self):
        self.run_case('''
            base = root
            for label in ('corrupt', 'payload', 'boolean_number'):
                root = base / label
                store = SnapshotStore(root)
                f = Fixture()
                if label == 'corrupt':
                    f.write(root, body=True)
                    (root / '_raw/alfred' / (f.receipts[0]['entity_sha256'] + '.body')).write_bytes(b'{}')
                    code = 'BODY_DIGEST_MISMATCH'
                else:
                    receipt = f.receipts[0]
                    payload = copy.deepcopy(receipt['payload_json'])
                    if label == 'payload': payload['seriess'][0]['title'] = 'different'
                    else: payload['seriess'][0]['extra']['flag'] = 1
                    body = jc(payload).encode()
                    receipt['entity_sha256'] = sha(body)
                    f.bodies = {sha(body): body}
                    f.write(root, body=True)
                    code = 'PAYLOAD_MISMATCH'
                reject(consume, code, 'raw_body')
        ''')

    def test_fresh_read_after_hit_detects_corruption_and_missing_selection(self):
        self.run_case('''
            path = fixture.write(root)
            with AttemptGuard(readonly=True).watching():
                old = consume()
            (path / 'observations.csv').write_bytes(b'changed after earlier success')
            reject(consume, 'FILE_COMMITMENT_MISMATCH', 'observations')
            assert old.events.value.tolist() == [100., 101., 102.5, 3.5]
            fixture.write(root)
            (root / 'alfred/model_v1/selection.csv').unlink()
            reject(consume, 'ORPHANED_STORE', 'purpose')
            with AttemptGuard(readonly=True).watching():
                assert consume(snapshot_id=old.snapshot_id).snapshot_id == old.snapshot_id
            assert attempts == []
        ''')

    def test_failures_after_prepare_stay_pending_and_are_not_retried(self):
        self.run_case('''
            base = root
            for label in ('factory', 'key', 'all_missing', 'bad_page', 'publish'):
                root = base / label
                limits = ReadLimits(file_bytes=1000) if label == 'publish' else ReadLimits()
                store = SnapshotStore(root, limits=limits)
                calls = []
                f = Fixture(source_rows={'CPIAUCSL': [], 'UNRATE': []}) if label == 'all_missing' else Fixture()
                if label == 'bad_page': f.bodies[f.receipts[1]['entity_sha256']] = b'{"count":true,"observations":[]}'
                def factory():
                    calls.append('factory')
                    assert (root / 'alfred/.writer/model_v1.pending').is_dir()
                    if label == 'factory': raise RuntimeError('fixture factory failure')
                    if label == 'key':
                        def failed_key():
                            calls.append('key')
                            raise RuntimeError('fixture key failure')
                        return adapter.AlfredClient(transport=FixtureTransport(f, calls), key_provider=failed_key)
                    return fixture_client(f, calls)
                with AttemptGuard(acquisition=True).watching():
                    try:
                        adapter.acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256='7' * 64)
                    except (ValueError, RuntimeError) as error:
                        if label == 'publish':
                            assert isinstance(error, SnapshotError) and error.code == 'LIMIT_EXCEEDED'
                        if label == 'all_missing': assert str(error) == 'ALFRED release archive has no usable observations'
                    else: raise AssertionError('failure became a successful snapshot')
                assert calls.count('factory') == 1 and calls.count('key') <= 1
                assert (root / 'alfred/.writer/model_v1.pending').is_dir()
                assert not (root / 'alfred/model_v1/selection.csv').exists()
                reject(consume, 'ORPHANED_STORE', 'purpose')
        ''')

    def test_argument_validation_is_pure_and_full_digest_is_required_even_on_hits(self):
        self.run_case('''
            class PretendString(str): pass
            class NoCoercion:
                def __str__(self): raise AssertionError('argument coerced')
                def __repr__(self): raise AssertionError('argument rendered')
            for present in (False, True):
                if present: fixture.write(root)
                before = tree(root)
                defaults = dict(store=store, expectations=expected, client_factory=forbidden_factory,
                    source_code_sha256='a' * 64)
                invalid = [('source_code_sha256', value, ValueError) for value in
                    (None, 123, b'a' * 64, '', 'a' * 12, 'a' * 63, 'a' * 65, 'A' * 64,
                     'g' * 64, 'a' * 64 + '\\n', PretendString('a' * 64), NoCoercion())]
                invalid += [('store', root, TypeError), ('expectations', None, TypeError),
                            ('expectations', expected.request, TypeError), ('client_factory', None, TypeError)]
                with patch.object(store, 'read', side_effect=AssertionError('invalid arguments reached IO')) as read:
                    for name, value, kind in invalid:
                        with AttemptGuard(readonly=True).watching():
                            try: adapter.acquire_csv_if_absent(**(defaults | {name: value}))
                            except kind: pass
                            else: raise AssertionError('invalid argument accepted: ' + name)
                    read.assert_not_called()
                assert tree(root) == before and attempts == []
            for pin in (123, b'a' * 64, 'short', 'A' * 64):
                reject(lambda: consume(snapshot_id=pin), 'INVALID_CONTRACT', 'snapshot')
        ''')

    def test_caught_credential_and_colab_mutants_still_fail_consumer_gate(self):
        for action, label in (("os.environ.get('FRED_API_KEY')", 'credential'),
                              ("importlib.import_module('google.colab.userdata')", 'colab')):
            with self.subTest(attempt=label):
                output = self.run_case('''
                    import importlib
                    from types import ModuleType
                    fixture.write(root)
                    source = (project / 'notebook/abacus_alfred.py').read_text()
                    needle = '    purpose = expectations.request.purpose\\n'
                    assert source.count(needle) == 1
                    injection = "    try:\\n        " + ACTION + "\\n    except Exception:\\n        pass\\n"
                    mutant = ModuleType('consumer_eager_mutant')
                    exec(compile(source.replace(needle, injection + needle), 'consumer_eager_mutant.py', 'exec'), mutant.__dict__)
                    guard = AttemptGuard(readonly=True)
                    with guard.watching():
                        hit = mutant.acquire_csv_if_absent(store, expected, client_factory=forbidden_factory,
                            source_code_sha256='b' * 64)
                        assert hit.snapshot_id == GOLDENS['model_v1'][1] and attempts == []
                        print('MUTANT_RETURNED_VALID_HIT', flush=True)
                '''.replace('ACTION', repr(action)), failure='FORBIDDEN_ATTEMPTS: ' + label)
                self.assertIn('MUTANT_RETURNED_VALID_HIT', output)

    def test_import_remains_pure_without_optional_storage_provider_or_model_dependencies(self):
        self.run_case('''
            import importlib.abc
            from test_csv_source import AttemptGuard
            blocked = {'pydantic', 'requests', 'torch', 'google', 'abacus_core.cache', 'abacus_core.cache_writer'}
            class DenyOptional(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
                        raise AssertionError('OPTIONAL_IMPORT: ' + fullname)
            sys.meta_path.insert(0, DenyOptional())
            with AttemptGuard(readonly=True).watching():
                import abacus_alfred as adapter
                assert callable(adapter.acquire_csv_if_absent)
                assert Path(adapter.__file__).resolve() == project / 'notebook/abacus_alfred.py'
            assert not any(name in sys.modules for name in blocked)
        ''', prelude=False)

    def test_legacy_signatures_aliases_and_colab_then_environment_convention(self):
        self.run_case('''
            from types import SimpleNamespace
            aliases = ('AlfredClient', 'AcquisitionResult', 'ResponseReceipt', 'alfred_interval',
                'normalize_alfred_observations', 'fred_get_json', 'EVENT_COLUMNS', 'validate_events',
                'events_asof', 'first_disclosed')
            for name in aliases: assert getattr(adapter, name) is getattr(core, name), name
            assert str(inspect.signature(adapter.build_macro_frame)) == "(series_ids: 'Iterable[str]', start: 'str', end: 'str', as_of: 'object' = None, *, declarations: 'Iterable[Mapping[str, object]] | None' = None, transport: 'LegacyTransport | None' = None, timeout: 'float' = 30, retries: 'int' = 2, page_limit: 'int' = 100000) -> 'pd.DataFrame'"
            assert str(inspect.signature(adapter.build_macro_frame_from_config)) == "(project_root: 'ResourceRoot', start: 'str', end: 'str', purpose: 'SelectionPurpose' = 'model_v1', **kwargs: 'Unpack[LegacyFetchKwargs]') -> 'pd.DataFrame'"
            # Replace the environment object completely: no actual key value is inspected.
            with patch.object(adapter.os, 'environ', {'FRED_API_KEY': 'fixture-env'}), \
                 patch.object(adapter.importlib, 'import_module', return_value=SimpleNamespace(get=lambda key: 'fixture-colab')) as colab:
                assert adapter._read_fred_key() == 'fixture-colab'
                colab.assert_called_once_with('google.colab.userdata')
            with patch.object(adapter.os, 'environ', {'FRED_API_KEY': 'fixture-env'}), \
                 patch.object(adapter.importlib, 'import_module', side_effect=ImportError):
                assert adapter._read_fred_key() == 'fixture-env'
        ''')

    def test_strict_positive_and_exact_negative_signature_canaries(self):
        positive = '''from collections.abc import Callable
from typing import assert_type
from abacus_alfred import AlfredClient, acquire_csv_if_absent
from abacus_core.cache import Snapshot, SnapshotStore, SnapshotExpectations
def use(store: SnapshotStore, expected: SnapshotExpectations, factory: Callable[[], AlfredClient]) -> None:
    assert_type(acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256="a" * 64), Snapshot)
    assert_type(acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256="b" * 64, snapshot_id="c" * 64), Snapshot)
'''
        negative = '''from collections.abc import Callable
from abacus_alfred import AlfredClient, acquire_csv_if_absent
from abacus_core.cache import SnapshotStore, SnapshotExpectations
def bad(store: SnapshotStore, expected: SnapshotExpectations, factory: Callable[[], AlfredClient], client: AlfredClient) -> None:
    acquire_csv_if_absent("root", expected, client_factory=factory, source_code_sha256="a")
    acquire_csv_if_absent(store, None, client_factory=factory, source_code_sha256="a")
    acquire_csv_if_absent(store, expected, client_factory=client, source_code_sha256="a")
    acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256=123)
    acquire_csv_if_absent(store, expected, client_factory=factory, source_code_sha256="a", snapshot_id=123)
    acquire_csv_if_absent(store, expected, factory, "a")
    acquire_csv_if_absent(store, expected, client_factory=factory)
'''
        expected_errors = [
            (5, 'Argument 1 to "acquire_csv_if_absent" has incompatible type "str"; expected "SnapshotStore"', 'arg-type'),
            (6, 'Argument 2 to "acquire_csv_if_absent" has incompatible type "None"; expected "SnapshotExpectations"', 'arg-type'),
            (7, 'Argument "client_factory" to "acquire_csv_if_absent" has incompatible type "AlfredClient"; expected "Callable[[], AlfredClient]"', 'arg-type'),
            (8, 'Argument "source_code_sha256" to "acquire_csv_if_absent" has incompatible type "int"; expected "str"', 'arg-type'),
            (9, 'Argument "snapshot_id" to "acquire_csv_if_absent" has incompatible type "int"; expected "str | None"', 'arg-type'),
            (10, 'Too many positional arguments for "acquire_csv_if_absent"', 'call-arg'),
            (11, 'Missing named argument "source_code_sha256" for "acquire_csv_if_absent"', 'call-arg'),
        ]
        with tempfile.TemporaryDirectory(prefix="abacus-consumer-types-") as tmp:
            root = Path(tmp).resolve()
            for name, code in (("positive", positive), ("negative", negative)):
                path = root / (name + '.py')
                path.write_text(code)
                # This consumer does not exercise every project module override.
                result = subprocess.run([sys.executable, '-I', '-B', '-m', 'mypy', '--strict',
                    '--no-warn-unused-configs',
                    '--no-error-summary', '--no-pretty', '--config-file', str(ROOT / 'pyproject.toml'),
                    '--cache-dir', str(root / 'cache'), str(path)], cwd=root,
                    env={'MYPYPATH': os.pathsep.join(str(ROOT / p) for p in ('src', 'notebook'))},
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.stderr, '')
                if name == 'positive':
                    self.assertEqual((result.returncode, result.stdout), (0, ''))
                else:
                    self.assertEqual(result.returncode, 1, result.stdout)
                    wanted = ''.join(f'{path.name}:{line}: error: {message}  [{code}]\n' +
                        (f'{path.name}:{line}: note: "acquire_csv_if_absent" defined in "abacus_alfred"\n' if line in (10, 11) else '')
                        for line, message, code in expected_errors)
                    self.assertEqual(result.stdout, wanted)


if __name__ == '__main__':
    unittest.main()
