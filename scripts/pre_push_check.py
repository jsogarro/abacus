"""Pre-push gate: the deterministic part of AGENTS.md "Before you push".

Run by ``.githooks/pre-push`` (enabled by ``scripts/setup.sh``). It compares
``HEAD`` with ``origin/main`` and blocks the push, naming the skill that fixes
each problem, when:

- the branch conflicts with main                      -> resolving-merge-conflicts
- the notebook changed but its Python export did not  -> fixing-ci-failures
- a top-level ``src/abacus_core/*.py`` changed but no derived-v5 manifest did
                                                       -> fixing-ci-failures
- a function or class added on this branch is named nowhere else -> finding-dead-code
- a module or public name added on this branch is missing from
  ``docs/module-reference.md``                         -> documenting-code
- code changed and this exact tree was never marked reviewed -> reviewing-code

Only things this branch adds can block; existing gaps are left to their own PRs.
The review mark is an attestation, not proof: ``--mark-reviewed`` records that
the reviewing-code skill ran on this tree, and any later commit invalidates it.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_map  # noqa: E402

NOTEBOOK_PAIRS = (
    ("notebook/Abacus_Unified_STGNN_FINAL.ipynb", "notebook/Abacus_Unified_STGNN_FINAL.py"),
    ("notebook/load_published_data.ipynb", "notebook/load_published_data.py"),
)
REVIEWED_CODE = re.compile(r"\.(py|ipynb)$|^pyproject\.toml$|^requirements[^/]*$")


def evaluate(
    changed: set[str],
    conflicts: bool,
    new_definitions: set[str],
    new_modules: set[str],
    dead: set[str],
    undocumented: set[str],
    modules_without_section: set[str],
    reviewed: bool,
) -> list[str]:
    """Every reason to block, given facts about the branch. ``*definitions``
    and the report sets hold ``"path:name"``; module sets hold paths."""
    problems: list[str] = []
    if conflicts:
        problems.append("Conflicts with origin/main -> resolving-merge-conflicts")
    for notebook, export in NOTEBOOK_PAIRS:
        if notebook in changed and export not in changed:
            problems.append(f"{notebook} changed but {export} did not; regenerate it in Docker -> fixing-ci-failures")
    # The manifests' code digest covers top-level src/abacus_core/*.py only (materialize.py _source_digest).
    if any(re.fullmatch(r"src/abacus_core/[^/]+\.py", p) for p in changed) and not any(
        p.startswith("data/derived-v5/") and p.endswith(".manifest.json") for p in changed
    ):
        problems.append("src/abacus_core/*.py changed but no data/derived-v5 manifest did -> fixing-ci-failures (Stale manifests)")
    problems += [f"New {item} is named nowhere else -> finding-dead-code" for item in sorted(dead & new_definitions)]
    problems += [f"New {item} is not in docs/module-reference.md -> documenting-code" for item in sorted(undocumented & new_definitions)]
    problems += [f"New module {path} has no docs/module-reference.md section -> documenting-code" for path in sorted(modules_without_section & new_modules)]
    if not reviewed and any(REVIEWED_CODE.search(p) for p in changed):
        problems.append("This tree has not been reviewed -> reviewing-code (it ends with --mark-reviewed)")
    return problems


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True)


def review_mark(root: Path) -> Path:
    tree = git(root, "rev-parse", "HEAD^{tree}").stdout.strip()
    return root / git(root, "rev-parse", "--git-path", "abacus-reviewed").stdout.strip() / tree


def definitions_at(root: Path, ref: str, path: str) -> set[str] | None:
    shown = git(root, "show", f"{ref}:{path}", check=False)
    if shown.returncode:
        return None  # the file is new on this branch
    tree = ast.parse(shown.stdout)
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--no-fetch", action="store_true")
    parser.add_argument("--mark-reviewed", action="store_true", help="record that the reviewing-code skill ran on HEAD's tree")
    args = parser.parse_args(argv)
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip())

    if args.mark_reviewed:
        mark = review_mark(root)
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        print(f"Marked tree {mark.name} as reviewed.")
        return 0

    if not args.no_fetch and git(root, "fetch", "--quiet", "origin", "main", check=False).returncode:
        print("pre-push: could not fetch origin/main; comparing with the local copy.", file=sys.stderr)
    changed = set(git(root, "diff", "--name-only", f"{args.base}...HEAD").stdout.split())
    if not changed:
        return 0
    merge = git(root, "merge-tree", "--write-tree", "--quiet", args.base, "HEAD", check=False)
    if merge.returncode not in (0, 1):
        raise SystemExit(f"pre-push: git merge-tree failed: {merge.stderr.strip()}")

    defs, _ = code_map.definitions(root)
    new_definitions: set[str] = set()
    new_modules: set[str] = set()
    for path in sorted({d.path for d in defs} & changed):
        before = definitions_at(root, args.base, path)
        if before is None:
            new_modules.add(path)
        new_definitions |= {f"{d.path}:{d.name}" for d in defs if d.path == path and d.name not in (before or set())}

    unused = code_map.unused_report(root)
    docs = code_map.docs_report(root)
    problems = evaluate(
        changed,
        conflicts=merge.returncode == 1,
        new_definitions=new_definitions,
        new_modules=new_modules,
        dead={f"{e['location'].split(':')[0]}:{e['name']}" for e in unused["dead"]},  # type: ignore[union-attr]
        undocumented={re.sub(r":\d+\s+", ":", line) for line in docs["undocumented_names"]},
        modules_without_section=set(docs["modules_without_section"]),
        reviewed=review_mark(root).exists(),
    )
    if problems:
        print("Push blocked. Fix these, commit, and push again (skills in .claude/skills/):", file=sys.stderr)
        print("\n".join(f"  - {p}" for p in problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
