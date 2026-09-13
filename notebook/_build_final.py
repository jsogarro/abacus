#!/usr/bin/env python3
"""Render canonical notebook cells; explicitly synchronize selected authoring files.

The notebook owns every source and scientific cell. This optional local utility
never discovers or promotes ambient source changes. After promotion, regenerate
the sibling script with the pinned genuine nbconvert Python exporter.
"""
from __future__ import annotations

import argparse
import ast
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

import nbformat

CANONICAL = Path(__file__).with_name("Abacus_Unified_STGNN_FINAL.ipynb")


def _source(cell):
    value = cell["source"]
    return value if isinstance(value, str) else "".join(value)


def _recheck_snapshot(source_root, api, delivery):
    """Recheck live authoring inputs with the previously verified core in isolation."""
    helper = source_root / "notebook/_snapshot_evidence.py"
    if (helper.resolve() != helper or not helper.is_file()
            or hashlib.sha256(helper.read_bytes()).hexdigest() !=
            "1b3d5d997fecdb3a70c7c82281fca6ca51084cf5756e1edff70516b5163e0ec5"):
        raise ValueError("Accepted evidence authoring helper is required")
    with tempfile.TemporaryDirectory(prefix="abacus-canonical-promotion-check-", dir="/tmp") as temporary:
        root = Path(temporary).resolve() / "verified"
        api.materialize(delivery, root)
        program = '''
import importlib.util, json, sys
from pathlib import Path
root, source = map(Path, sys.argv[1:3])
sys.path.insert(0, str(root / "src"))
spec = importlib.util.spec_from_file_location("_checked_snapshot", source / "notebook/_snapshot_evidence.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
snapshot = module.recheck_snapshot(source_root=source, resource_root=source)
print(json.dumps({item.path: item.data.hex() for item in (*snapshot.inputs[:2], *snapshot.resources)}))
'''
        result = subprocess.run([sys.executable, "-I", "-B", "-c", program, str(root), str(source_root)],
                                cwd=Path(temporary), env={}, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise ValueError("Live evidence snapshot recheck failed")
        captured = json.loads(result.stdout)
    expected = {file.path: file.content.hex() for file in delivery.files if file.path in api.RESOURCE_PATHS}
    if captured != expected:
        raise ValueError("Live evidence/config resources differ from the notebook")


def _read(path, *, expected_sha256=None):
    """Bootstrap only the designated literal; all other payloads remain data."""
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Notebook exceeds delivery limit")
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Concurrent notebook change")
    document = json.loads(raw)
    helper_cells = [cell for cell in document["cells"]
                    if "abacus-delivery-path:src/abacus_core/delivery.py"
                    in cell["metadata"].get("tags", [])]
    manifest_cells = [cell for cell in document["cells"]
                      if cell["id"] == "abacus-delivery-manifest-v1"]
    if len(helper_cells) != 1 or len(manifest_cells) != 1:
        raise ValueError("Canonical readable delivery is not promoted")
    helper = ast.parse(_source(helper_cells[0])).body
    manifest = ast.parse(_source(manifest_cells[0])).body
    if (len(helper) != 1 or len(manifest) != 1
            or not isinstance(helper[0], ast.Assign)
            or not isinstance(manifest[0], ast.Assign)):
        raise ValueError("Invalid bootstrap literal")
    payload = ast.literal_eval(helper[0].value).encode("utf-8")
    declared = ast.literal_eval(manifest[0].value)
    entries = [item for item in declared["files"]
               if item["path"] == "src/abacus_core/delivery.py"]
    if len(entries) != 1 or hashlib.sha256(payload).hexdigest() != entries[0]["sha256"]:
        raise ValueError("Bootstrap identity mismatch")
    api = ModuleType("_abacus_synchronizer_delivery")
    exec(compile(payload, "<canonical delivery helper>", "exec", dont_inherit=True), api.__dict__)
    delivery = api.parse_notebook(raw)
    bootstrap = next(cell for cell in document["cells"] if cell["id"] == "abacus-bootstrap-v1")
    check = next(node for node in ast.parse(_source(bootstrap)).body
                 if isinstance(node, ast.FunctionDef) and node.name == "abacus_validate_order")
    namespace = {"_ABACUS_BOOTSTRAP": api, "_abacus_json": json}
    exec(compile(ast.Module(body=[check], type_ignores=[]), "<canonical ordering check>",
                 "exec", dont_inherit=True), namespace)
    namespace["abacus_validate_order"](raw)
    return raw, document, api, delivery


def render(version=None, *, notebook=CANONICAL):
    """Return an output-free canonical-cell copy; normalize only CFG.VERSION."""
    _, document, api, delivery = _read(Path(notebook))
    result = nbformat.from_dict(copy.deepcopy(document))
    for cell in result.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    if version is not None:
        version = version.upper()
        if version not in {"V1", "V2", "V3", "V4", "V5"}:
            raise ValueError("Version must be V1 through V5")
        cfg = next(cell for cell in result.cells
                   if api.CFG_TAG in cell.metadata.get("tags", []))
        text = _source(cfg)
        definition = next(node for node in ast.parse(text).body
                          if isinstance(node, ast.ClassDef) and node.name == "CFG")
        value = next(node.value for node in definition.body
                     if isinstance(node, ast.Assign) and len(node.targets) == 1
                     and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "VERSION")
        lines = text.encode("utf-8").splitlines(keepends=True)
        start = sum(map(len, lines[:value.lineno - 1])) + value.col_offset
        end = sum(map(len, lines[:value.end_lineno - 1])) + value.end_col_offset
        encoded = text.encode("utf-8")
        cfg.source = (encoded[:start] + json.dumps(version).encode() + encoded[end:]).decode("utf-8")
    nbformat.validate(result)
    verified = api.parse_notebook(nbformat.writes(result).encode("utf-8"))
    if verified.manifest != delivery.manifest:
        raise ValueError("Version rendering changed execution identity")
    return result


def _replace(path, updated, *, original, original_stat):
    """Cooperating-writer lock and byte/inode checks; no destructive restoration."""
    with path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = path.stat(follow_symlinks=False)
        if (path.is_symlink() or path.read_bytes() != original
                or (current.st_dev, current.st_ino) != (original_stat.st_dev, original_stat.st_ino)
                or os.fstat(lock.fileno()).st_ino != current.st_ino):
            raise ValueError("Concurrent notebook change")
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".abacus-sync-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
                os.chmod(temporary, original_stat.st_mode & 0o777)
                current = path.stat(follow_symlinks=False)
                if (path.read_bytes() != original
                        or (current.st_dev, current.st_ino) != (original_stat.st_dev, original_stat.st_ino)):
                    raise ValueError("Concurrent notebook change")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def build(version=None, *, notebook=CANONICAL, output=None, check=False):
    """Retain the default/version API; --check compares without writing."""
    notebook = Path(notebook)
    original_stat = notebook.stat(follow_symlinks=False)
    original = notebook.read_bytes()
    result = render(version, notebook=notebook)
    destination = Path(output) if output else notebook.with_name(
        f"Abacus_{version.upper()}.ipynb" if version else notebook.name)
    encoded = (nbformat.writes(result) + "\n").encode("utf-8")
    if check:
        if not destination.is_file() or destination.read_bytes() != encoded:
            raise ValueError("Notebook render differs")
    elif destination == notebook:
        if encoded != original:
            _replace(notebook, encoded, original=original, original_stat=original_stat)
    else:
        if destination.is_symlink():
            raise ValueError("Output cannot be a symlink")
        if destination.exists():
            prior_stat = destination.stat(follow_symlinks=False)
            prior = destination.read_bytes()
            _replace(destination, encoded, original=prior, original_stat=prior_stat)
        else:
            with destination.open("xb") as stream:
                stream.write(encoded)
    return result


def promote(paths, *, source_root, expected_notebook_sha256, expected_files, notebook=CANONICAL):
    """Promote reviewed paths against notebook and per-file base commitments.

    Stale notebook identities reject before reading local payloads. The prior
    verified helper hashes edited helper bytes as data, without executing them.
    Raw JSON formatting may change here; notebook-only refresh preserves it.
    """
    notebook, source_root = Path(notebook), Path(source_root)
    original_stat = notebook.stat(follow_symlinks=False)
    original, document, api, delivery = _read(notebook, expected_sha256=expected_notebook_sha256)
    selected = tuple(paths)
    if (not selected or len(set(selected)) != len(selected)
            or not set(selected) <= set(api.SOURCE_PATHS)
            or set(expected_files) != set(selected)):
        raise ValueError("Select exact allowed source paths and their base hashes")
    if not source_root.is_absolute() or source_root.resolve() != source_root:
        raise ValueError("Supply an explicit nonsymlink source root")
    _recheck_snapshot(source_root, api, delivery)
    files = delivery.file_table()
    local_bytes = {}
    for name in selected:
        if hashlib.sha256(files[name]).hexdigest() != expected_files[name]:
            raise ValueError("Conflicting notebook and local source edits")
        path = source_root / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("Invalid local source path")
        local_bytes[name] = path.read_bytes()
        files[name] = local_bytes[name]
    updated = api.create_delivery(
        tuple(api.FilePayload(name, files[name]) for name in api.INVENTORY),
        delivery.code, cfg_index=delivery.cfg_index)
    for cell in document["cells"]:
        tags = cell["metadata"].get("tags", [])
        if api.FILE_TAG in tags:
            file = api.parse_file_cell(_source(cell))
            if file.path in selected:
                cell["source"] = api.render_file_cell(api.FilePayload(file.path, files[file.path]))
        elif api.MANIFEST_TAG in tags:
            cell["source"] = api.render_manifest(updated.manifest)
        elif api.CFG_TAG in tags:
            cell["source"] = updated.code[updated.cfg_index]
    encoded = (nbformat.writes(nbformat.from_dict(document)) + "\n").encode("utf-8")
    api.parse_notebook(encoded)
    _recheck_snapshot(source_root, api, delivery)
    if any((source_root / name).resolve() != source_root / name
           or (source_root / name).read_bytes() != data for name, data in local_bytes.items()):
        raise ValueError("Concurrent local source change")
    _replace(notebook, encoded, original=original, original_stat=original_stat)
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=CANONICAL)
    parser.add_argument("--version", choices=[f"V{i}" for i in range(1, 6)])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--promote", action="append", default=[])
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--expected-notebook-sha256")
    parser.add_argument("--expected-file", action="append", default=[], metavar="PATH=SHA256")
    args = parser.parse_args(argv)
    if args.promote:
        if (args.all or args.version or args.output or args.check or args.source_root is None
                or not args.expected_notebook_sha256):
            parser.error("Promotion needs source root and expected digest, without rendering options")
        expected = dict(item.rsplit("=", 1) for item in args.expected_file)
        promote(args.promote, source_root=args.source_root, expected_files=expected,
                expected_notebook_sha256=args.expected_notebook_sha256, notebook=args.notebook)
    else:
        if args.all and (args.version or args.output):
            parser.error("--all cannot combine with --version or --output")
        for version in ([None, "V1", "V2", "V3", "V4", "V5"] if args.all else [args.version]):
            build(version, notebook=args.notebook, output=args.output, check=args.check)


if __name__ == "__main__":
    main()
