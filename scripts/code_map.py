"""Deterministic static maps of the Abacus code, for agents and reviewers.

``unused``  lists functions and classes in ``src/abacus_core`` and the
            ``notebook/abacus_*.py`` helpers that the notebook export never
            reaches, and says where (if anywhere) each one is still named.
``graph``   prints a Mermaid diagram of which modules import which, with the
            notebook as a node and changed modules highlighted.
``docs``    lists modules and public names that ``docs/module-reference.md``
            never mentions.

Everything is stdlib ``ast`` and name based: nothing is imported or executed.
Dynamic uses (``getattr`` with a string, names built at runtime) are invisible,
so an ``unused`` finding is a lead to confirm with ``git grep``, not a verdict.
Output is sorted, so the same tree always prints the same bytes.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
import re
from pathlib import Path
import subprocess
import sys

if sys.version_info < (3, 12):  # the source it parses uses 3.12 syntax (``type X = ...``)
    raise SystemExit("code_map.py needs Python 3.12 or newer, e.g. python3.12 scripts/code_map.py")

NOTEBOOK = "notebook/Abacus_Unified_STGNN_FINAL.py"
MODULE_REFERENCE = "docs/module-reference.md"
DEFINITION_GLOBS = ("src/abacus_core/**/*.py", "notebook/abacus_*.py")
CONSUMER_GLOBS = {
    "tests": ("tests/**/*.py", "notebook/tests/**/*.py"),
    "scripts": ("scripts/*.py",),
}


@dataclass(frozen=True)
class Definition:
    module: str
    name: str
    path: str
    line: int
    node: ast.AST


def module_name(path: str) -> str:
    """``src/abacus_core/model/tcn.py`` -> ``abacus_core.model.tcn``."""
    parts = Path(path).with_suffix("").parts
    if parts[0] == "src":
        parts = parts[1:]
    elif parts[0] == "notebook":
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def names_used(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            found.add(child.id)
        elif isinstance(child, ast.Attribute):
            found.add(child.attr)
        elif isinstance(child, ast.ImportFrom):
            found.update(alias.name for alias in child.names)
    return found


def imported_modules(node: ast.AST, module: str, is_package: bool) -> set[str]:
    """Absolute names of every module imported anywhere under ``node``."""
    found: set[str] = set()
    package = module.split(".") if is_package else module.split(".")[:-1]
    for child in ast.walk(node):
        if isinstance(child, ast.Import):
            found.update(alias.name for alias in child.names)
        elif isinstance(child, ast.ImportFrom):
            base = package[: len(package) - child.level + 1] if child.level else []
            target = ".".join(base + ([child.module] if child.module else []))
            found.add(target)
            # ``from pkg import submodule`` imports the submodule too.
            found.update(f"{target}.{alias.name}" for alias in child.names)
    return found


def files(root: Path, patterns: tuple[str, ...]) -> list[str]:
    return sorted({str(p.relative_to(root)) for pattern in patterns for p in root.glob(pattern)})


def parse(root: Path, path: str) -> ast.Module:
    return ast.parse((root / path).read_text(encoding="utf-8"), filename=path)


def definitions(root: Path) -> tuple[list[Definition], dict[str, ast.Module]]:
    trees = {path: parse(root, path) for path in files(root, DEFINITION_GLOBS)}
    found = [
        Definition(module_name(path), node.name, path, node.lineno, node)
        for path, tree in trees.items()
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and not (node.name.startswith("__") and node.name.endswith("__"))
    ]
    return found, trees


def unused_report(root: Path) -> dict[str, list[dict[str, object]]]:
    defs, trees = definitions(root)
    by_name: dict[str, list[Definition]] = {}
    for definition in defs:
        by_name.setdefault(definition.name, []).append(definition)
    module_trees = {module_name(path): (path, tree) for path, tree in trees.items()}

    # Walk outward from the notebook. A reached definition's module is imported,
    # so that module's top-level statements (decorators, registries, constants)
    # run and count as uses too.
    # ponytail: matches by bare name, so two same-named definitions are reached
    # together; resolve through imports if that ever hides real dead code.
    notebook = parse(root, NOTEBOOK)
    pending = set(names_used(notebook))
    pending_modules = {m for m in imported_modules(notebook, "notebook", False) if m in module_trees}
    seen_names: set[str] = set()
    seen_modules: set[str] = set()
    reached: set[Definition] = set()
    while pending or pending_modules:
        while pending_modules:
            module = pending_modules.pop()
            if module in seen_modules:
                continue
            seen_modules.add(module)
            path, tree = module_trees[module]
            top_level = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            for node in top_level:
                pending |= names_used(node)
                pending_modules |= {m for m in imported_modules(node, module, path.endswith("__init__.py")) if m in module_trees}
            parent = module.rpartition(".")[0]
            if parent in module_trees:
                pending_modules.add(parent)
        if pending:
            name = pending.pop()
            if name in seen_names:
                continue
            seen_names.add(name)
            for definition in by_name.get(name, []):
                reached.add(definition)
                pending |= names_used(definition.node)
                pending_modules.add(definition.module)

    # "Named elsewhere" is a whole-word text search, not an AST walk: tests here
    # often build code as strings and run it in a subprocess, which no AST sees.
    texts = {"src": {path: (root / path).read_text(encoding="utf-8") for path in trees}}
    texts |= {
        label: {path: (root / path).read_text(encoding="utf-8") for path in files(root, patterns)}
        for label, patterns in CONSUMER_GLOBS.items()
    }

    report: dict[str, list[dict[str, object]]] = {"dead": [], "not_reached_from_notebook": [], "coverage": []}
    for path in sorted(trees):
        mine = [d for d in defs if d.path == path]
        if mine:
            report["coverage"].append({"path": path, "reached": sum(d in reached for d in mine), "total": len(mine)})
    for definition in sorted(set(defs) - reached, key=lambda d: (d.path, d.line)):
        word = re.compile(rf"\b{re.escape(definition.name)}\b")
        own_lines = range(definition.line, (getattr(definition.node, "end_lineno", None) or definition.line) + 1)
        exported, all_lines = all_names(trees[definition.path], definition.name)
        used_in: list[str] = []
        for label, by_path in texts.items():
            hits = 0
            for path, text in by_path.items():
                for number, line in enumerate(text.splitlines(), start=1):
                    if path == definition.path and (number in own_lines or number in all_lines):
                        continue
                    if line.lstrip().startswith(("from ", "import ")):
                        continue  # a re-export (e.g. a notebook shim) is not a use
                    hits += len(word.findall(line))
            if hits:
                used_in.append(label)
        if exported:
            used_in.append("__all__")
        entry: dict[str, object] = {"location": f"{definition.path}:{definition.line}", "name": definition.name, "used_in": used_in}
        report["not_reached_from_notebook" if [u for u in used_in if u != "__all__"] else "dead"].append(entry)
    return report


def all_names(tree: ast.Module, name: str) -> tuple[bool, range]:
    """Whether ``name`` is listed in the module's ``__all__``, and that statement's lines."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            listed = isinstance(node.value, (ast.List, ast.Tuple)) and any(
                isinstance(e, ast.Constant) and e.value == name for e in node.value.elts
            )
            return listed, range(node.lineno, (node.end_lineno or node.lineno) + 1)
    return False, range(0)


def changed_paths(root: Path, ref: str) -> set[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{ref}...HEAD"], cwd=root, check=True, capture_output=True, text=True,
    ).stdout
    return set(out.split())


def graph(root: Path, only: str | None, changed: set[str]) -> str:
    _, trees = definitions(root)
    trees[NOTEBOOK] = parse(root, NOTEBOOK)
    known = {module_name(path) for path in trees if path != NOTEBOOK}
    names = {path: ("notebook" if path == NOTEBOOK else module_name(path)) for path in trees}
    edges: set[tuple[str, str]] = set()
    for path, tree in trees.items():
        source = names[path]
        for target in imported_modules(tree, source, path.endswith("__init__.py")):
            if target in known and target != source:
                edges.add((source, target))
    if only:
        keep = {m for m in known if m == only or m.startswith(only + ".")}
        edges = {(a, b) for a, b in edges if a in keep or b in keep}
    nodes = sorted({n for edge in edges for n in edge})
    changed_modules = {names[p] for p in changed if p in names}

    def node_id(name: str) -> str:
        return name.replace(".", "_")

    def label(name: str) -> str:
        return name.removeprefix("abacus_core.") if name != "abacus_core" else name

    lines = ["flowchart LR"]
    lines += [f'    {node_id(n)}["{label(n)}"]' for n in nodes]
    lines += [f"    {node_id(a)} --> {node_id(b)}" for a, b in sorted(edges)]
    if changed_modules & set(nodes):
        lines.append("    classDef changed fill:#ffd166,stroke:#b8860b,stroke-width:2px")
        lines += [f"    class {node_id(n)} changed" for n in sorted(changed_modules & set(nodes))]
    return "\n".join(lines) + "\n"


def docs_report(root: Path) -> dict[str, list[str]]:
    """Modules with no ``## <path>`` section, and public names missing from theirs.

    A module inside a package may share the package's section (``## src/abacus_core/model/``).
    Public means listed in ``__all__`` when the module has one, else no leading underscore.
    """
    sections: dict[str, str] = {}
    heading = None
    for line in (root / MODULE_REFERENCE).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip().replace("\\_", "_")
            sections[heading] = ""
        elif heading is not None:
            sections[heading] += line + "\n"
    defs, trees = definitions(root)
    report: dict[str, list[str]] = {"modules_without_section": [], "undocumented_names": []}
    for path, tree in sorted(trees.items()):
        text = sections.get(path, sections.get(str(Path(path).parent) + "/"))
        if text is None:
            report["modules_without_section"].append(path)
            continue
        listed = {
            e.value for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
            and isinstance(node.value, (ast.List, ast.Tuple))
            for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
        }
        for d in (d for d in defs if d.path == path):
            public = d.name in listed if listed else not d.name.startswith("_")
            if public and not re.search(rf"\b{re.escape(d.name)}\b", text):
                report["undocumented_names"].append(f"{d.path}:{d.line}  {d.name}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    commands = parser.add_subparsers(dest="command", required=True)
    unused = commands.add_parser("unused", help="definitions the notebook never reaches")
    unused.add_argument("--json", action="store_true")
    drawn = commands.add_parser("graph", help="Mermaid module import graph")
    drawn.add_argument("--only", help="keep edges touching this module or package, e.g. abacus_core.model")
    drawn.add_argument("--changed", metavar="REF", help="highlight modules changed since REF, e.g. origin/main")
    commands.add_parser("docs", help=f"modules and public names missing from {MODULE_REFERENCE}")
    args = parser.parse_args(argv)

    if args.command == "docs":
        for section, entries in docs_report(args.root).items():
            print(f"## {section}: {len(entries)}")
            print("\n".join(entries) + ("\n" if entries else ""))
        return 0

    if args.command == "graph":
        changed = changed_paths(args.root, args.changed) if args.changed else set()
        sys.stdout.write(graph(args.root, args.only, changed))
        return 0
    report = unused_report(args.root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print("## Notebook coverage by module (definitions reached / total)")
    for row in report["coverage"]:
        print(f"{row['reached']:>4} / {row['total']:<4} {row['path']}")
    print()
    for section, title in (("dead", "Named nowhere else (likely dead)"), ("not_reached_from_notebook", "Not reached from the notebook")):
        print(f"## {title}: {len(report[section])}")
        for entry in report[section]:
            where = f"  [{', '.join(map(str, entry['used_in']))}]" if entry["used_in"] else ""  # type: ignore[call-overload]
            print(f"{entry['location']}  {entry['name']}{where}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
