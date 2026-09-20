"""Bounded independent delivery vectors; no writer, notebook, provider or fits.

Fixtures declare the complete inventory and hash framing independently. Loaded
module tests temporarily isolate only Abacus's test namespace, then restore it;
the production loader never removes or replaces a preloaded module.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import abacus_core.delivery as d
from test_foundations import OfflineTestCase
from _mypy_cache import shared_mypy_cache_dir


CORE = ("__init__", "alignment", "alfred", "alfred_types", "cache", "cache_writer", "contracts",
        "delivery", "diagnostics", "provenance", "scaling", "series", "temporal", "transformations",
        "timing", "transport", "types")
WRAPPERS = ("alignment", "alfred", "diagnostics", "provenance", "scaling", "series", "temporal",
            "timing", "transformations")
SOURCES = tuple(sorted([f"src/abacus_core/{name}.py" for name in CORE]
                      + [f"notebook/abacus_{name}.py" for name in WRAPPERS]
                      + ["src/abacus_core/py.typed", "pyproject.toml", "requirements-ci.txt",
                         "requirements-typing.in", "requirements-typing.lock"]))
RESOURCES = ("config/alfred_series.json", "config/macro_data_contract.json",
             "resources/evidence/combined.excerpt.md", "resources/evidence/companion.excerpt.md",
             "resources/evidence/snapshot.json")
PATHS = tuple(sorted(SOURCES + RESOURCES))
ALIGNMENT_PATHS = ("notebook/abacus_alignment.py", "src/abacus_core/alignment.py")
D_SHARED_PATHS = tuple(sorted((
    "notebook/abacus_diagnostics.py", "notebook/abacus_scaling.py",
    "notebook/abacus_transformations.py", "src/abacus_core/diagnostics.py",
    "src/abacus_core/scaling.py", "src/abacus_core/transformations.py",
)))
TIMING_PATHS = ("notebook/abacus_timing.py", "src/abacus_core/timing.py")
CFG = 'class CFG:\n    NOTE = "π"\n    VERSION = "V5"  # default only\n    BUILD_ID = "__BUILD_ID__"\n    HORIZON = 1\n'
CODE = ('outside_version = "V5"\n', CFG, 'raise RuntimeError("MODEL_CANARY_MUST_NOT_EXECUTE")\n')
PROJECT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reference_hash(domain, chunks):
    preimage = b"abacus-delivery/" + domain.encode("ascii") + b"/v1\0"
    return sha(preimage + b"".join(len(chunk).to_bytes(8, "big") + chunk for chunk in chunks))


def fixture(changes=None, code=CODE, real_helper=False):
    table = {path: (f"# synthetic {path}\n".encode() if path in SOURCES else b'{"fixture":true}\n') for path in PATHS}
    for name in CORE:
        table[f"src/abacus_core/{name}.py"] = b'MARK = "A"\ndef value():\n    return MARK\n'
    table["src/abacus_core/__init__.py"] = b'"""Synthetic package."""\n'
    table["src/abacus_core/py.typed"] = b""
    for name in WRAPPERS:
        table[f"notebook/abacus_{name}.py"] = b"from abacus_core.types import value\n"
    if real_helper:
        table["src/abacus_core/delivery.py"] = (PROJECT / "src/abacus_core/delivery.py").read_bytes()
    table.update(changes or {})
    files = tuple(d.FilePayload(path, table[path]) for path in PATHS)
    source = reference_hash("source", [part for path in SOURCES for part in (path.encode(), table[path])])
    resource = reference_hash("resource", [part for path in RESOURCES for part in (path.encode(), table[path])])
    normalized = list(code)
    normalized[1] = normalized[1].replace('VERSION = "V5"', 'VERSION = "VX"').replace('"__BUILD_ID__"', '"<derived-build-id>"')
    execution = reference_hash("execution", [source.encode(), resource.encode()] + [cell.encode() for cell in normalized])
    manifest = d.DeliveryManifest("abacus-readable-delivery-v1", tuple(d.FileDigest(
        path, "source" if path in SOURCES else "resource", len(table[path]), sha(table[path]),
    ) for path in PATHS), source, resource, execution)
    filled = list(code)
    filled[1] = filled[1].replace("__BUILD_ID__", execution[:12])
    return d.Delivery(manifest, files, tuple(filled), 1)


def code_cell(source, cell_id, tags=()):
    return {"id": cell_id, "cell_type": "code", "metadata": {"tags": list(tags)},
            "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


def notebook(delivery=None):
    delivery = delivery or fixture()
    cells = [code_cell(d.render_manifest(delivery.manifest), d.MANIFEST_TAG, (d.MANIFEST_TAG,))]
    cells += [code_cell(d.render_file_cell(file), d.file_cell_id(file.path), (d.FILE_TAG, d.PATH_TAG + file.path))
              for file in delivery.files]
    cells += [code_cell(source, f"ordinary-{i}", (d.CFG_TAG,) if i == 1 else ())
              for i, source in enumerate(delivery.code)]
    cells.insert(1, {"id": "narrative", "cell_type": "markdown", "metadata": {"private-test-key": "retained"},
                     "source": ["# Unowned narrative π\n"], "attachments": {}})
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"arbitrary": [1, "z"]}, "cells": cells}


def wire(book):
    return (json.dumps(book, ensure_ascii=False, indent=1) + "\n").encode()


def find_cell(book, tag):
    return next(cell for cell in book["cells"] if tag in cell["metadata"].get("tags", []))


def edit_payload(book, path, content):
    find_cell(book, d.PATH_TAG + path)["source"] = d.render_file_cell(d.FilePayload(path, content))


def readonly_write(path, content):
    path.chmod(0o600)
    path.write_bytes(content)
    path.chmod(0o400)


@contextmanager
def isolated_modules():
    def owned(name):
        return name == "abacus_core" or name.startswith("abacus_core.") or name in {"abacus_" + name for name in WRAPPERS}
    previous = {name: value for name, value in sys.modules.copy().items() if owned(name)}
    try:
        for name in previous:
            del sys.modules[name]
        yield
    finally:
        for name in list(sys.modules):
            if owned(name):
                del sys.modules[name]
        sys.modules.update(previous)


class DeliveryTestCase(OfflineTestCase):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory(prefix="abacus-delivery-", dir="/tmp")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def error(self, code=None):
        return self.assertRaisesRegex(d.DeliveryError, "Abacus delivery: " + (code or "[A-Z_]+") + "$")


class LiteralIdentityTests(DeliveryTestCase):
    def test_safe_errors_have_no_rejected_payload_or_filesystem_exception_chain(self):
        existing = self.root / "existing"
        existing.mkdir()
        cases = (
            lambda: d.parse_notebook(b'{"SECRET_CANARY":'),
            lambda: d.parse_file_cell('SECRET_CANARY = [broken'),
            lambda: d.render_file_cell(d.FilePayload("x", b"SECRET_CANARY\xff")),
            lambda: d.materialize(fixture(), self.root / "SECRET_CANARY" / "missing"),
            lambda: d.materialize(fixture(), existing),
            lambda: d.bootstrap_module(fixture({d.HELPER_PATH: b'raise RuntimeError("SECRET_CANARY")\n'})),
        )
        for operation in cases:
            with self.assertRaises(d.DeliveryError) as caught:
                operation()
            self.assertNotIn("SECRET_CANARY", str(caught.exception))
            self.assertIsNone(caught.exception.__cause__)
            self.assertIsNone(caught.exception.__context__)

    def test_exact_readable_literal_and_literal_eval_roundtrip(self):
        file = d.FilePayload("src/abacus_core/types.py", b"first\nsecond\n")
        self.assertEqual(d.render_file_cell(file), '_ABACUS_FILES["src/abacus_core/types.py"] = """\\\nfirst\nsecond\n\\\n"""\n')
        for data in (b"", b"\n", b"end", b'"', b'""', b'"""', b'"""""""', b"'''", b"\\", b"\\n\\u1234",
                     b"line\r\nnext\r", bytes(range(32)), '日本語 π 😀\n"""triple"""\\\n'.encode()):
            with self.subTest(data=data):
                file = d.FilePayload("src/abacus_core/types.py", data)
                rendered = d.render_file_cell(file)
                self.assertEqual(ast.literal_eval(ast.parse(rendered).body[0].value).encode(), data)
                self.assertEqual(d.parse_file_cell(rendered), file)
        self.assertEqual(d.file_cell_id(file.path), "abacus-file-" + sha(file.path.encode())[:32])

    def test_single_helper_line_diff_is_readable(self):
        a = d.render_file_cell(d.FilePayload(d.HELPER_PATH, b"def value():\n    return 1\n"))
        b = d.render_file_cell(d.FilePayload(d.HELPER_PATH, b"def value():\n    return 2\n"))
        changes = [line for line in difflib.ndiff(a.splitlines(), b.splitlines()) if line.startswith(("- ", "+ "))]
        self.assertEqual(changes, ["-     return 1", "+     return 2"])

    def test_literal_parser_rejects_executable_noncanonical_and_unbounded_input(self):
        for source in ('x = "secret"', '_ABACUS_FILES["x"] = str("secret")',
                       '_ABACUS_FILES["x"] = "secret"', '_ABACUS_FILES["x"] = f"secret"',
                       '_ABACUS_FILES["x"] = b"secret"', 'a = b = "secret"',
                       'broken SECRET_CANARY = [', '_ABACUS_FILES[7] = "secret"',
                       'evil["x"] = "secret"', 'x = "a"\ny = "b"'):
            with self.subTest(source=source), self.error():
                d.parse_file_cell(source)
        with self.error("LIMIT_EXCEEDED"):
            d.parse_file_cell("x" * 600, limits=d.DeliveryLimits(file_bytes=1))
        for path in ("../escape", "/absolute", "a/../b", "a//b", "a/./b", "C:/escape", "a\\b", "", ".env", "bad\x00"):
            with self.subTest(path=path), self.error("INVALID_PATH"):
                d.render_file_cell(d.FilePayload(path if path != ".env" else "../.env", b"x"))
        with self.error("INVALID_DELIVERY"):
            d.render_file_cell(d.FilePayload("x", b"\xff"))
        with self.error("INVALID_DELIVERY"):
            d.parse_file_cell("\ud800")
        with self.error("LIMIT_EXCEEDED"):
            d.render_file_cell(d.FilePayload("x", b"ab"), limits=d.DeliveryLimits(file_bytes=1))

    def test_independent_all_file_manifest_and_projection_vectors(self):
        expected = fixture()
        self.assertEqual(d.INVENTORY, PATHS)
        actual = d.create_delivery(expected.files, CODE, cfg_index=1)
        self.assertEqual(actual, expected)
        self.assertEqual(d.parse_notebook(wire(notebook(expected))), expected)
        d.verify_delivery(actual)
        for file in expected.files:
            with self.subTest(path=file.path):
                changed = fixture({file.path: file.content + b"\n"})
                built = d.create_delivery(changed.files, CODE, cfg_index=1)
                self.assertEqual(built, changed)
                self.assertNotEqual(changed.manifest.execution_sha256, expected.manifest.execution_sha256)
                self.assertEqual(changed.manifest.resource_sha256 == expected.manifest.resource_sha256, file.path in SOURCES)
                self.assertEqual(changed.manifest.source_sha256 == expected.manifest.source_sha256, file.path in RESOURCES)

    def test_public_resource_projection_reuses_existing_v1_framing(self):
        expected = fixture()
        resources = tuple(file for file in expected.files if file.path in d.RESOURCE_PATHS)
        self.assertEqual(d.resource_sha256(resources), expected.manifest.resource_sha256)
        self.assertEqual(
            d.resource_sha256(resources),
            reference_hash("resource", [part for file in resources for part in (file.path.encode(), file.content)]),
        )

    def test_alignment_files_are_ordered_required_and_hash_bound(self):
        expected = fixture()
        self.assertEqual(tuple(path for path in d.SOURCE_PATHS if "alignment" in path), ALIGNMENT_PATHS)
        self.assertEqual(tuple(path for path in d.INVENTORY if "alignment" in path), ALIGNMENT_PATHS)
        self.assertEqual(tuple(file.path for file in expected.files if "alignment" in file.path), ALIGNMENT_PATHS)

        for path in ALIGNMENT_PATHS:
            with self.subTest(path=path):
                omitted = tuple(file for file in expected.files if file.path != path)
                with self.error("INVALID_DELIVERY"):
                    d.create_delivery(omitted, CODE, cfg_index=1)

                missing = notebook(expected)
                missing["cells"].remove(find_cell(missing, d.PATH_TAG + path))
                with self.error("INVALID_DELIVERY"):
                    d.parse_notebook(wire(missing))

                content = expected.file_table()[path] + b"mutated\n"
                changed = fixture({path: content})
                self.assertNotEqual(changed.manifest.source_sha256, expected.manifest.source_sha256)
                self.assertNotEqual(changed.manifest.execution_sha256, expected.manifest.execution_sha256)
                self.assertEqual(changed.manifest.resource_sha256, expected.manifest.resource_sha256)

                mutated = notebook(expected)
                edit_payload(mutated, path, content)
                with self.error("IDENTITY_MISMATCH"):
                    d.parse_notebook(wire(mutated))

    def test_d_shared_files_are_ordered_required_and_hash_bound(self):
        expected = fixture()
        self.assertEqual(tuple(path for path in d.SOURCE_PATHS if path in D_SHARED_PATHS), D_SHARED_PATHS)
        self.assertEqual(tuple(path for path in d.INVENTORY if path in D_SHARED_PATHS), D_SHARED_PATHS)
        self.assertEqual(tuple(file.path for file in expected.files if file.path in D_SHARED_PATHS), D_SHARED_PATHS)

        for path in D_SHARED_PATHS:
            with self.subTest(path=path):
                self.assertEqual(expected.file_table()[path], fixture().file_table()[path])
                omitted = tuple(file for file in expected.files if file.path != path)
                with self.error("INVALID_DELIVERY"):
                    d.create_delivery(omitted, CODE, cfg_index=1)

                missing = notebook(expected)
                missing["cells"].remove(find_cell(missing, d.PATH_TAG + path))
                with self.error("INVALID_DELIVERY"):
                    d.parse_notebook(wire(missing))

                content = expected.file_table()[path] + b"\nD3 mutation\n"
                changed = fixture({path: content})
                self.assertEqual(changed.file_table()[path], content)
                self.assertNotEqual(changed.manifest.source_sha256, expected.manifest.source_sha256)
                self.assertNotEqual(changed.manifest.execution_sha256, expected.manifest.execution_sha256)
                self.assertEqual(changed.manifest.resource_sha256, expected.manifest.resource_sha256)

                mutated = notebook(expected)
                edit_payload(mutated, path, content)
                with self.error("IDENTITY_MISMATCH"):
                    d.parse_notebook(wire(mutated))

    def test_timing_files_are_ordered_required_and_hash_bound(self):
        expected = fixture()
        self.assertEqual(tuple(path for path in d.SOURCE_PATHS if path in TIMING_PATHS), TIMING_PATHS)
        self.assertEqual(tuple(path for path in d.INVENTORY if path in TIMING_PATHS), TIMING_PATHS)
        self.assertEqual(tuple(file.path for file in expected.files if file.path in TIMING_PATHS), TIMING_PATHS)

        for path in TIMING_PATHS:
            with self.subTest(path=path):
                omitted = tuple(file for file in expected.files if file.path != path)
                with self.error("INVALID_DELIVERY"):
                    d.create_delivery(omitted, CODE, cfg_index=1)

                missing = notebook(expected)
                missing["cells"].remove(find_cell(missing, d.PATH_TAG + path))
                with self.error("INVALID_DELIVERY"):
                    d.parse_notebook(wire(missing))

                content = expected.file_table()[path] + b"\nE3 mutation\n"
                changed = fixture({path: content})
                self.assertEqual(changed.file_table()[path], content)
                self.assertNotEqual(changed.manifest.source_sha256, expected.manifest.source_sha256)
                self.assertNotEqual(changed.manifest.execution_sha256, expected.manifest.execution_sha256)
                self.assertEqual(changed.manifest.resource_sha256, expected.manifest.resource_sha256)

                mutated = notebook(expected)
                edit_payload(mutated, path, content)
                with self.error("IDENTITY_MISMATCH"):
                    d.parse_notebook(wire(mutated))

    def test_only_existing_cfg_version_and_derived_build_are_normalized(self):
        base = fixture()
        for version in ("V1", "V2", "V3", "V4", "V5"):
            code = list(CODE)
            code[1] = code[1].replace('VERSION = "V5"', f'VERSION = "{version}"')
            self.assertEqual(d.create_delivery(base.files, code, cfg_index=1).manifest, base.manifest)
        for index, text in ((0, 'outside_version = "V1"\n'), (1, CFG.replace("HORIZON = 1", "HORIZON = 2")),
                            (2, CODE[2] + "# ordinary comment is bound\n")):
            code = list(CODE)
            code[index] = text
            self.assertNotEqual(d.create_delivery(base.files, code, cfg_index=1).manifest.execution_sha256,
                                base.manifest.execution_sha256)
        reordered = [CODE[2], CODE[1], CODE[0]]
        self.assertNotEqual(d.create_delivery(base.files, reordered, cfg_index=1).manifest.execution_sha256,
                            base.manifest.execution_sha256)
        for cfg in (CFG.replace('"V5"', '"V6"'), CFG.replace("class CFG", "class Other"), CFG + CFG,
                    CFG.replace('VERSION = "V5"', 'VERSION = object()'), CFG.replace("VERSION =", "X = VERSION ="),
                    CFG + '    VERSION = "V5"\n', CFG.replace("    BUILD_ID", "    OTHER"),
                    CFG.replace('"__BUILD_ID__"', '"invalid"'), CFG.replace('"__BUILD_ID__"', "42")):
            with self.subTest(cfg=cfg), self.error("INVALID_NOTEBOOK"):
                d.create_delivery(base.files, [CODE[0], cfg], cfg_index=1)

    def test_copy_ownership_and_public_bounds(self):
        original = fixture()
        files, code = list(original.files), list(CODE)
        delivery = d.create_delivery(files, code, cfg_index=1)
        files.clear()
        code.clear()
        table = delivery.file_table()
        table[d.HELPER_PATH] = b"overwrite"
        self.assertEqual(delivery, original)
        with self.assertRaises(FrozenInstanceError):
            delivery.manifest.source_sha256 = "0" * 64
        for bad in (-1, 0, True, 513, "2"):
            with self.subTest(bad=bad), self.error("LIMIT_EXCEEDED"):
                d.DeliveryLimits(cells=bad)
        for corrupted in (replace(original, files=original.files[:-1]), replace(original, files=tuple(reversed(original.files))),
                          replace(original, files=original.files[:-1] + (original.files[0],)),
                          replace(original, files=(d.FilePayload("../x", b"x"),) + original.files[1:]),
                          replace(original, files=(d.FilePayload(PATHS[0], bytearray(b"x")),) + original.files[1:]),
                          replace(original, cfg_index=True), replace(original, cfg_index=999),
                          replace(original, code=(3,)), replace(original, files=list(original.files)),
                          replace(original, manifest=replace(original.manifest, format="v0"))):
            with self.subTest(corrupted=type(corrupted)), self.error():
                d.verify_delivery(corrupted)
        with self.error("LIMIT_EXCEEDED"):
            d.verify_delivery(original, limits=d.DeliveryLimits(total_file_bytes=1))
        with self.error("LIMIT_EXCEEDED"):
            d.verify_delivery(original, limits=d.DeliveryLimits(file_bytes=1))
        with self.error("LIMIT_EXCEEDED"):
            d.verify_delivery(original, limits=d.DeliveryLimits(notebook_bytes=1))
        with self.error("IDENTITY_MISMATCH"):
            d.verify_delivery(replace(original, code=CODE))


class NotebookValidationTests(DeliveryTestCase):
    def reject(self, book):
        destination = self.root / "must-not-write"
        with self.error():
            d.materialize(d.parse_notebook(wire(book)), destination)
        self.assertFalse(destination.exists())

    def test_outputs_counts_metadata_narrative_excluded_but_ordinary_code_bound(self):
        book = notebook()
        expected = d.parse_notebook(wire(book))
        book["metadata"]["new"] = {"nested": []}
        book["cells"][1]["source"] = "Different narrative\n"
        cell = book["cells"][-1]
        cell["execution_count"] = 17
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "not scientific source\n"}]
        self.assertEqual(d.parse_notebook(wire(book)), expected)
        cell["source"].append("# model change\n")
        self.reject(book)

    def test_inventory_missing_extra_duplicate_path_and_tag_mismatch_fail_before_writes(self):
        for action in ("missing", "extra", "duplicate", "path", "id", "tag", "kind", "traversal", "filehash", "sourcehash", "resourcehash", "executionhash"):
            with self.subTest(action=action):
                book = notebook()
                first = find_cell(book, d.FILE_TAG)
                manifest = find_cell(book, d.MANIFEST_TAG)
                if action == "missing":
                    book["cells"].remove(first)
                elif action == "extra":
                    book["cells"].append(code_cell(d.render_file_cell(d.FilePayload("app/private.py", b"x")), d.file_cell_id("app/private.py"), (d.FILE_TAG, d.PATH_TAG + "app/private.py")))
                elif action == "duplicate":
                    book["cells"].append(dict(first))
                elif action == "path":
                    first["source"] = d.render_file_cell(d.FilePayload("tests/private.py", b"x"))
                elif action == "id":
                    first["id"] = "unstable"
                elif action == "tag":
                    first["metadata"]["tags"].append("abacus-delivery-unknown")
                else:
                    value = json.loads("".join(manifest["source"]).split(" = ", 1)[1])
                    if action == "kind": value["files"][0]["kind"] = "source"
                    elif action == "traversal": value["files"][0]["path"] = "../secret"
                    elif action == "filehash": value["files"][0]["sha256"] = "1" * 64
                    else: value[action.replace("hash", "_sha256")] = "1" * 64
                    manifest["source"] = "_ABACUS_MANIFEST = " + json.dumps(value, sort_keys=True, indent=2) + "\n"
                self.reject(book)

    def test_strict_notebook_schema_and_safe_json_errors(self):
        mutations = [
            lambda b: b.update(nbformat=True), lambda b: b.update(nbformat=3), lambda b: b.update(nbformat_minor=4),
            lambda b: b.update(metadata=[]), lambda b: b.update(cells={}), lambda b: b.update(extra="SECRET_CANARY"),
            lambda b: b["cells"][0].update(id="bad/id"), lambda b: b["cells"][0].update(source=[9]),
            lambda b: b["cells"][0].update(cell_type="bad"), lambda b: b["cells"][0].update(execution_count=True),
            lambda b: b["cells"][0].update(execution_count=-1), lambda b: b["cells"][0].update(outputs=[{}]),
            lambda b: b["cells"][0].update(outputs=["x"]), lambda b: b["cells"][0]["metadata"].update(tags=[9]),
            lambda b: b["cells"][0]["metadata"].update(tags=[d.MANIFEST_TAG, d.MANIFEST_TAG]),
            lambda b: b["cells"][1]["metadata"].update(tags=[d.CFG_TAG]),
            lambda b: find_cell(b, d.CFG_TAG)["metadata"].update(tags=[]),
            lambda b: b["cells"][-1]["metadata"].update(tags=[d.CFG_TAG]),
            lambda b: b["cells"].remove(b["cells"][0]), lambda b: b["cells"][0].pop("outputs"),
            lambda b: b["cells"][0].update(metadata=None), lambda b: b["cells"].append(7),
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index):
                book = notebook()
                mutation(book)
                self.reject(book)
        for raw in (b"{SECRET_CANARY", b"[]", b'{"x":1,"x":2}', b'\xef\xbb\xbf{}', b"\xff", b'{"x":NaN}', b'{"x":Infinity}', b'{"x":"\\ud800"}'):
            with self.subTest(raw=raw), self.error():
                d.parse_notebook(raw)
        with self.error("LIMIT_EXCEEDED"):
            d.parse_notebook(wire(notebook()), limits=d.DeliveryLimits(notebook_bytes=1))
        with self.error("LIMIT_EXCEEDED"):
            d.parse_notebook(wire(notebook()), limits=d.DeliveryLimits(cells=1))
        with self.error("LIMIT_EXCEEDED"):
            d.parse_notebook(wire(notebook()), limits=d.DeliveryLimits(json_depth=2))

    def test_manifest_structural_edits_are_not_refresh_authority(self):
        for field, value in (("format", "v0"), ("source_sha256", "not-sha"), ("resource_sha256", None),
                             ("files", []), ("extra", "SECRET_CANARY")):
            book = notebook()
            cell = find_cell(book, d.MANIFEST_TAG)
            manifest = json.loads("".join(cell["source"]).split(" = ", 1)[1])
            manifest[field] = value
            cell["source"] = "_ABACUS_MANIFEST = " + json.dumps(manifest, sort_keys=True, indent=2) + "\n"
            path = self.root / "invalid.ipynb"
            data = wire(book)
            path.write_bytes(data)
            with self.subTest(field=field), self.error():
                d.refresh_notebook_identities(path, expected_sha256=sha(data))
            self.assertEqual(path.read_bytes(), data)
        for source in ('evil = {}', '_ABACUS_MANIFEST = {"format":1,"format":2}', '_ABACUS_MANIFEST = 4',
                       '_ABACUS_MANIFEST = {SECRET_CANARY', '_ABACUS_MANIFEST = []'):
            book = notebook()
            find_cell(book, d.MANIFEST_TAG)["source"] = source
            self.reject(book)


class RefreshTests(DeliveryTestCase):
    def test_failures_before_and_after_replace_report_actual_changed_state(self):
        for boundary in ("file_fsync", "replace", "directory_fsync"):
            with self.subTest(boundary=boundary):
                path = self.root / (boundary + ".ipynb")
                book = notebook()
                book["cells"][-1]["source"].append("# intentional ordinary edit\n")
                before = wire(book)
                path.write_bytes(before)
                fsync = os.fsync
                calls = 0
                def fail_fsync(fd):
                    nonlocal calls
                    calls += 1
                    if calls == (2 if boundary == "directory_fsync" else 1):
                        raise OSError("SECRET_CANARY")
                    fsync(fd)
                failure = patch.object(d.os, "replace", side_effect=OSError("SECRET_CANARY")) if boundary == "replace" else patch.object(d.os, "fsync", side_effect=fail_fsync)
                with failure, self.error("REFRESH_DURABILITY_UNCERTAIN" if boundary == "directory_fsync" else "IO_ERROR"):
                    d.refresh_notebook_identities(path, expected_sha256=sha(before))
                after = path.read_bytes()
                if boundary == "directory_fsync":
                    self.assertNotEqual(after, before)
                    updated = d.parse_notebook(after)
                    self.assertTrue(updated.code[-1].endswith("# intentional ordinary edit\n"))
                    with self.error("CONCURRENT_CHANGE"):
                        d.refresh_notebook_identities(path, expected_sha256=sha(before))
                else:
                    self.assertEqual(after, before)
                self.assertFalse(list(self.root.glob(".abacus-delivery-refresh-*")))

    def test_prior_helper_refreshes_edited_helper_and_model_as_data_preserving_unowned_bytes(self):
        for target in ("helper", "model"):
            with self.subTest(target=target):
                book = notebook()
                if target == "helper":
                    edit_payload(book, d.HELPER_PATH, b'raise RuntimeError("HELPER_CANARY_MUST_NOT_EXECUTE")\n')
                else:
                    book["cells"][-1]["source"].append('raise RuntimeError("SECOND_MODEL_CANARY")\n')
                book["cells"][-1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "keep π"}]
                book["cells"][-1]["execution_count"] = 11
                path = self.root / "edited.ipynb"
                before = wire(book)
                path.write_bytes(before)
                with self.error("IDENTITY_MISMATCH"):
                    d.parse_notebook(before)
                delivery = d.refresh_notebook_identities(path, expected_sha256=sha(before))
                after = path.read_bytes()
                self.assertEqual(d.parse_notebook(after), delivery)
                self.assertNotEqual(delivery.manifest.execution_sha256, fixture().manifest.execution_sha256)
                after_book = json.loads(after)
                for old, new in zip(book["cells"], after_book["cells"], strict=True):
                    if d.MANIFEST_TAG not in old["metadata"].get("tags", []) and d.CFG_TAG not in old["metadata"].get("tags", []):
                        self.assertEqual(old, new)
                        # Entire serialized unowned cell remains byte-for-byte.
                        needle = json.dumps(old, ensure_ascii=False, indent=1)
                        # Independent extraction of raw cell fragments also checks
                        # narrative/source/output whitespace outside the two values.
                        self.assertIn(needle.replace("\n", "\n  ")[1:-1].encode(), before)
                        self.assertIn(needle.replace("\n", "\n  ")[1:-1].encode(), after)
                old_cfg = "".join(find_cell(book, d.CFG_TAG)["source"])
                new_cfg = "".join(find_cell(after_book, d.CFG_TAG)["source"])
                self.assertEqual(old_cfg.replace(fixture().manifest.build_id, delivery.manifest.build_id), new_cfg)
                # An equal refresh changes no bytes and never needs an export/builder.
                d.refresh_notebook_identities(path, expected_sha256=sha(after))
                self.assertEqual(path.read_bytes(), after)

    def test_expected_digest_concurrent_rewrite_and_replaced_inode_reject_without_overwrite(self):
        for mutation in ("initial", "during_write", "replace_inode"):
            with self.subTest(mutation=mutation):
                path = self.root / "concurrent.ipynb"
                before = wire(notebook())
                path.write_bytes(before)
                concurrent = before + b" \n"
                if mutation == "initial":
                    path.write_bytes(concurrent)
                    with self.error("CONCURRENT_CHANGE"):
                        d.refresh_notebook_identities(path, expected_sha256=sha(before))
                else:
                    fsync = os.fsync
                    changed = False
                    def rewrite(fd):
                        nonlocal changed
                        fsync(fd)
                        if not changed:
                            changed = True
                            if mutation == "replace_inode":
                                new = self.root / "replacement"
                                new.write_bytes(before)
                                os.replace(new, path)
                            else:
                                path.write_bytes(concurrent)
                    with patch.object(d.os, "fsync", side_effect=rewrite), self.error("CONCURRENT_CHANGE"):
                        d.refresh_notebook_identities(path, expected_sha256=sha(before))
                self.assertEqual(path.read_bytes(), before if mutation == "replace_inode" else concurrent)
                self.assertFalse(list(self.root.glob(".abacus-delivery-refresh-*")))

    def test_string_source_raw_cells_and_non_source_json_preserved(self):
        book = notebook()
        for cell in book["cells"]:
            cell["source"] = "".join(cell["source"])
        book["cells"].append({"id": "raw", "cell_type": "raw", "metadata": {}, "source": "raw\n"})
        find_cell(book, d.CFG_TAG)["source"] += "# scientific CFG edit\n"
        path = self.root / "strings.ipynb"
        data = wire(book)
        path.write_bytes(data)
        d.refresh_notebook_identities(path, expected_sha256=sha(data))
        self.assertEqual(json.loads(path.read_bytes())["cells"][-1], book["cells"][-1])
        self.assertIsInstance(find_cell(json.loads(path.read_bytes()), d.CFG_TAG)["source"], str)

    def test_refresh_symlink_lock_error_invalid_hash_and_failed_replace_are_safe(self):
        target = self.root / "target.ipynb"
        before = wire(notebook())
        target.write_bytes(before)
        link = self.root / "link.ipynb"
        link.symlink_to(target)
        with self.error("IO_ERROR"):
            d.refresh_notebook_identities(link, expected_sha256=sha(before))
        with self.error("INVALID_DELIVERY"):
            d.refresh_notebook_identities(target, expected_sha256="short")
        for name in ("replace",):
            with patch.object(d.os, name, side_effect=OSError("SECRET_CANARY")), self.error("IO_ERROR"):
                d.refresh_notebook_identities(target, expected_sha256=sha(before))
        with patch.object(d.fcntl, "flock", side_effect=BlockingIOError("SECRET_CANARY")), self.error("IO_ERROR"):
            d.refresh_notebook_identities(target, expected_sha256=sha(before))
        self.assertEqual(target.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".abacus-delivery-refresh-*")))


class MaterializationTests(DeliveryTestCase):
    def test_exact_new_root_reuse_and_resource_explicit_no_ambient_fallback(self):
        delivery = fixture()
        root = self.root / "delivery"
        decoy = self.root / "config"
        decoy.mkdir()
        (decoy / "alfred_series.json").write_text("AMBIENT_CANARY")
        self.assertEqual(d.materialize(delivery, root), root)
        self.assertEqual(d.materialize(delivery, root), root)
        self.assertEqual({path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}, set(PATHS))
        for file in delivery.files:
            self.assertEqual((root / file.path).read_bytes(), file.content)
            self.assertEqual((root / file.path).stat().st_mode & 0o222, 0)
        d.verify_materialization(delivery, root)
        (root / "config").chmod(0o700)
        (root / RESOURCES[0]).unlink()
        (root / "config").chmod(0o500)
        with self.error("ROOT_CONFLICT"):
            d.materialize(delivery, root)
        self.assertEqual((decoy / "alfred_series.json").read_text(), "AMBIENT_CANARY")

    def test_developer_tree_and_conflicting_readonly_tree_never_overwritten(self):
        developer = self.root / "developer"
        developer.mkdir()
        (developer / "unrelated.py").write_bytes(b"USER_CANARY")
        with self.error("ROOT_CONFLICT"):
            d.materialize(fixture(), developer)
        self.assertEqual((developer / "unrelated.py").read_bytes(), b"USER_CANARY")
        root = d.materialize(fixture(), self.root / "delivery")
        changed = fixture({d.HELPER_PATH: b"different\n"})
        with self.error("ROOT_CONFLICT"):
            d.materialize(changed, root)
        self.assertEqual((root / d.HELPER_PATH).read_bytes(), fixture().file_table()[d.HELPER_PATH])

    def test_file_digest_mutation_missing_extra_symlink_hardlink_and_modes(self):
        for mutation in ("byte", "extra", "symlink", "directory_symlink", "hardlink", "writable", "fifo", "larger"):
            with self.subTest(mutation=mutation):
                root = d.materialize(fixture(), self.root / mutation)
                file = root / d.HELPER_PATH
                file.parent.chmod(0o700)
                if mutation == "byte": readonly_write(file, b"Z" * file.stat().st_size)
                elif mutation == "larger": readonly_write(file, b"Z" * (file.stat().st_size + 1))
                elif mutation == "extra": (file.parent / "unlisted.py").write_bytes(b"x")
                elif mutation == "writable": file.chmod(0o600)
                elif mutation == "directory_symlink":
                    config = root / "config"
                    root.chmod(0o700)
                    config.chmod(0o700)
                    config.rename(self.root / "moved-config")
                    config.symlink_to(self.root / "moved-config", target_is_directory=True)
                    root.chmod(0o500)
                else:
                    file.unlink()
                    if mutation == "symlink": file.symlink_to(root / "src/abacus_core/types.py")
                    elif mutation == "hardlink": os.link(root / "src/abacus_core/types.py", file)
                    else: os.mkfifo(file)
                file.parent.chmod(0o500)
                with self.error():
                    d.verify_materialization(fixture(), root)

    def test_bad_explicit_root_and_invalid_delivery_reject_before_writes(self):
        parent_link = self.root / "linked"
        parent_link.symlink_to(self.root, target_is_directory=True)
        for root in (Path("relative"), self.root / ".." / "escape", parent_link / "delivery", self.root / "absent" / "delivery"):
            with self.subTest(root=root), self.error():
                d.materialize(fixture(), root)
        root = self.root / "must-not-exist"
        with self.error("IDENTITY_MISMATCH"):
            d.materialize(replace(fixture(), manifest=replace(fixture().manifest, execution_sha256="0" * 64)), root)
        self.assertFalse(root.exists())

    def test_failed_new_write_leaves_explicit_conflict_and_safe_error(self):
        root = self.root / "partial"
        with patch.object(d.os, "fsync", side_effect=OSError("SECRET_CANARY")), self.error("IO_ERROR"):
            d.materialize(fixture(), root)
        self.assertTrue(root.exists())
        with self.error("ROOT_CONFLICT"):
            d.materialize(fixture(), root)


class LoadBindingTests(DeliveryTestCase):
    def test_unknown_preloaded_package_module_or_wrapper_requires_restart_without_swizzle(self):
        root = d.materialize(fixture(), self.root / "delivery")
        for name, module in (("abacus_core", ModuleType("abacus_core")), ("abacus_core.types", ModuleType("abacus_core.types")),
                             ("abacus_alfred", ModuleType("abacus_alfred")), ("abacus_core.types", None)):
            with self.subTest(name=name), isolated_modules():
                sys.modules[name] = module
                with self.error("RESTART_REQUIRED"):
                    d.DeliverySession().import_verified(fixture(), root)
                self.assertIs(sys.modules[name], module)

    def test_verified_same_object_and_record_reuse_and_checked_typed_result(self):
        root = d.materialize(fixture(), self.root / "delivery")
        with isolated_modules():
            session = d.DeliverySession()
            record = session.import_verified(fixture(), root, modules=("abacus_core.types", "abacus_alfred"))
            module = sys.modules["abacus_core.types"]
            self.assertIs(session.record, record)
            self.assertIs(session.import_verified(fixture(), root, modules=("abacus_core.types",)), record)
            self.assertIs(sys.modules["abacus_core.types"], module)
            self.assertIs(session.verify_current(fixture()), record)
            self.assertEqual(session.checked_call(fixture(), lambda: (3, "ok")), (3, "ok"))
            with self.error("RESTART_REQUIRED"):
                d.DeliverySession().import_verified(fixture(), root)
            with self.error("RESTART_REQUIRED"):
                session.import_verified(fixture(), root, modules=("abacus_core.cache",))
            with self.error("RESTART_REQUIRED"):
                session.import_verified(fixture(), self.root / "other", modules=("abacus_core.types",))
            self.assertFalse(list(root.rglob("__pycache__")))
            with self.assertRaises(FrozenInstanceError):
                record.source_sha256 = "0" * 64

    def test_loaded_a_disk_and_notebook_b_rejects_before_definitions_and_child_fit(self):
        for boundary in ("definitions", "child_fit"):
            with self.subTest(boundary=boundary), isolated_modules():
                a = fixture()
                root = d.materialize(a, self.root / boundary)
                session = d.DeliverySession()
                record = session.import_verified(a, root, modules=("abacus_core.types",))
                unrelated = sys.modules["json"]
                b = fixture({"src/abacus_core/types.py": b'MARK = "B"\ndef value():\n    return MARK\n'})
                readonly_write(root / "src/abacus_core/types.py", b.file_table()["src/abacus_core/types.py"])
                current = d.parse_notebook(wire(notebook(b)))
                d.verify_materialization(current, root)  # Both PRESENT byte sets really match B.
                calls = []
                with self.error("RESTART_REQUIRED"):
                    session.checked_call(current, lambda: calls.append(boundary))
                self.assertEqual(calls, [])
                self.assertIs(session.record, record)
                self.assertEqual(sys.modules["abacus_core.types"].value(), "A")
                self.assertIs(sys.modules["json"], unrelated)

    def test_loaded_binding_origin_callable_package_path_source_resources_and_unknown_import_changes(self):
        for mutation in ("module", "missing", "file", "spec", "callable", "callable_added", "package_attr", "package_path",
                         "unknown", "disk", "resource", "manifest", "missing_record"):
            with self.subTest(mutation=mutation), isolated_modules():
                root = d.materialize(fixture(), self.root / mutation)
                session = d.DeliverySession()
                session.import_verified(fixture(), root, modules=("abacus_core.types",))
                module = sys.modules["abacus_core.types"]
                current = fixture()
                if mutation == "module": sys.modules["abacus_core.types"] = ModuleType("other")
                elif mutation == "missing": del sys.modules["abacus_core.types"]
                elif mutation == "file": module.__file__ = "/changed.py"
                elif mutation == "spec": module.__spec__.origin = "/changed.py"
                elif mutation == "callable": module.value = lambda: "changed"
                elif mutation == "callable_added": module.new_callable = lambda: "added"
                elif mutation == "package_attr": sys.modules["abacus_core"].types = ModuleType("replacement")
                elif mutation == "package_path": sys.modules["abacus_core"].__path__.append("/decoy")
                elif mutation == "unknown": sys.modules["abacus_core.unknown"] = ModuleType("unknown")
                elif mutation == "disk": readonly_write(root / "src/abacus_core/types.py", b"altered\n")
                elif mutation == "resource": readonly_write(root / RESOURCES[0], b"altered\n")
                elif mutation == "manifest": current = fixture({RESOURCES[0]: b"altered\n"})
                else: session._record = None
                calls = []
                with self.error("RESTART_REQUIRED"):
                    session.checked_call(current, lambda: calls.append(1))
                self.assertEqual(calls, [])

    def test_invalid_requests_import_failure_and_import_time_source_drift_require_restart(self):
        root = d.materialize(fixture(), self.root / "delivery")
        for modules in ((), ("json",), ("abacus_core.types", "abacus_core.types")):
            with isolated_modules(), self.error("INVALID_DELIVERY"):
                d.DeliverySession().import_verified(fixture(), root, modules=modules)
        with isolated_modules(), patch.object(d.importlib, "import_module", side_effect=RuntimeError("SECRET_CANARY")), self.error("RESTART_REQUIRED"):
            d.DeliverySession().import_verified(fixture(), root)
        importer = d.importlib.import_module
        with isolated_modules():
            def changing(name):
                result = importer(name)
                readonly_write(root / RESOURCES[0], b"drift\n")
                return result
            session = d.DeliverySession()
            with patch.object(d.importlib, "import_module", side_effect=changing), self.error("RESTART_REQUIRED"):
                session.import_verified(fixture(), root)
            self.assertIsNone(session.record)
            with self.error("RESTART_REQUIRED"):
                session.import_verified(fixture(), root)

    def test_bootstrap_real_helper_isolated_then_ordinary_qualified_import(self):
        delivery = fixture(real_helper=True)
        before = set(sys.modules)
        bootstrap = d.bootstrap_module(delivery)
        self.assertEqual(bootstrap.__name__, "_abacus_delivery_bootstrap")
        self.assertEqual(set(sys.modules), before)
        parsed = bootstrap.parse_notebook(wire(notebook(delivery)))
        with isolated_modules():
            root = bootstrap.materialize(parsed, self.root / "delivery")
            session = bootstrap.DeliverySession()
            record = session.import_verified(parsed, root)
            self.assertEqual(sys.modules["abacus_core.delivery"].__file__, str(root / d.HELPER_PATH))
            self.assertIs(session.verify_current(parsed), record)
        with self.error("INVALID_DELIVERY"):
            d.bootstrap_module(fixture({d.HELPER_PATH: b'raise RuntimeError("SECRET_CANARY")\n'}))


class IsolationTypingTests(DeliveryTestCase):
    def test_module_bootstrap_imports_stdlib_only_without_site_or_network(self):
        code = '''
import sys, builtins, socket, os
from pathlib import Path
attempts = []
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'pandas', 'numpy', 'torch', 'pydantic', 'nbconvert', 'IPython', 'requests'}:
        attempts.append(name)
        raise AssertionError('optional dependency attempted')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
def forbidden(*args, **kwargs):
    attempts.append('side effect')
    raise AssertionError('side effect')
socket.create_connection = forbidden
os.system = forbidden
namespace = {'__name__': '_isolated_delivery_bootstrap'}
exec(compile(Path(sys.argv[1]).read_bytes(), '<bootstrap>', 'exec'), namespace)
assert namespace['DeliverySession']().record is None
assert not attempts
assert not any(name == 'abacus_core' or name.startswith('abacus_core.') for name in sys.modules)
print('stdlib bootstrap passed')
'''
        completed = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", code, str(PROJECT / d.HELPER_PATH)],
                                   cwd=self.root, env={}, capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "stdlib bootstrap passed\n")

    def test_exact_positive_and_negative_public_consumer_typing(self):
        common = '''from pathlib import Path
from typing import assert_type
from abacus_core.delivery import Delivery, DeliveryLimits, DeliverySession, FilePayload, LoadRecord, create_delivery, parse_notebook, refresh_notebook_identities
'''
        positive = common + '''def consumer(data: bytes, path: Path, expected: str) -> None:
    delivery = parse_notebook(data)
    assert_type(delivery, Delivery)
    assert_type(delivery.file_table(), dict[str, bytes])
    session = DeliverySession()
    assert_type(session.import_verified(delivery, path), LoadRecord)
    assert_type(session.checked_call(delivery, lambda: 7), int)
    assert_type(refresh_notebook_identities(path, expected_sha256=expected), Delivery)
    assert_type(create_delivery([FilePayload("x", b"x")], ["code"], cfg_index=0), Delivery)
'''
        negative = common + '''def bad(delivery: Delivery, session: DeliverySession) -> None:
    FilePayload("x", "not bytes")
    parse_notebook("not bytes")
    DeliveryLimits(cells="many")
    session.checked_call(delivery, 3)
    session.import_verified(delivery, "relative")
    refresh_notebook_identities(Path("x"), expected_sha256=7)
'''
        for name, text, expected_codes in (("positive", positive, []), ("negative", negative, ["arg-type"] * 6)):
            path = self.root / (name + ".py")
            path.write_text(text)
            result = subprocess.run([sys.executable, "-B", "-m", "mypy", "--config-file", str(PROJECT / "pyproject.toml"),
                                     "--cache-dir", str(shared_mypy_cache_dir()), "--no-error-summary", str(path)],
                                    cwd=self.root, env={"MYPYPATH": str(PROJECT / "src")}, capture_output=True, text=True, timeout=60)
            diagnostics = [line.rsplit("[", 1)[1].rstrip("]") for line in result.stdout.splitlines() if ": error:" in line]
            self.assertEqual(diagnostics, expected_codes, result.stdout + result.stderr)
            self.assertEqual(result.returncode, 1 if expected_codes else 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
