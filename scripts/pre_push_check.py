"""Pre-push gate: the deterministic part of AGENTS.md "Before you push".

Run by ``.githooks/pre-push`` (enabled by ``scripts/setup.sh``). For each
commit being pushed (or ``HEAD`` when run by hand) it compares that commit with
``origin/main``. A conflict with main only warns (-> resolving-merge-conflicts):
GitHub refuses to merge it anyway, and blocking would stop work-in-progress
pushes. It blocks the push, naming the skill that fixes each problem, when:

- the notebook changed but its Python export did not  -> fixing-ci-failures
- a top-level ``src/abacus_core/*.py`` changed but no derived-v5 manifest did
                                                       -> fixing-ci-failures
- a module added on this branch has no definition named anywhere else -> finding-dead-code
  (a single unused new function or class beside used code only warns)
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
from collections.abc import Callable
import io
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_map  # noqa: E402

BASE = "origin/main"
SNAPSHOT = ("src", "notebook", "tests", "scripts", "docs/module-reference.md")
NOTEBOOK_PAIRS = (
    ("notebook/Abacus_Unified_STGNN_FINAL.ipynb", "notebook/Abacus_Unified_STGNN_FINAL.py"),
    ("notebook/load_published_data.ipynb", "notebook/load_published_data.py"),
)
REVIEWED_CODE = re.compile(
    r"\.(py|ipynb|sh)$|^pyproject\.toml$|^requirements[^/]*$|^Dockerfile$|^\.github/|^\.githooks/|^ci/"
)


def evaluate(
    changed: set[str],
    conflicts: bool,
    new_definitions: set[str],
    new_modules: set[str],
    dead: set[str],
    undocumented: set[str],
    modules_without_section: set[str],
    reviewed: bool,
) -> tuple[list[str], list[str]]:
    """Reasons to block and reasons only to warn, given facts about the branch. ``*definitions``
    and the report sets hold ``"path:name"``; module sets hold paths."""
    problems: list[str] = []
    warnings = ["Conflicts with origin/main -> resolving-merge-conflicts"] if conflicts else []
    for notebook, export in NOTEBOOK_PAIRS:
        if notebook in changed and export not in changed:
            problems.append(f"{notebook} changed but {export} did not; regenerate it in Docker -> fixing-ci-failures")
    # The manifests' code digest covers top-level src/abacus_core/*.py only (materialize.py _source_digest).
    if any(re.fullmatch(r"src/abacus_core/[^/]+\.py", p) for p in changed) and not any(
        p.startswith("data/derived-v5/") and p.endswith(".manifest.json") for p in changed
    ):
        problems.append("src/abacus_core/*.py changed but no data/derived-v5 manifest did -> fixing-ci-failures (Stale manifests)")
    new_dead = dead & new_definitions
    dead_modules = {m for m in new_modules if (mine := {d for d in new_definitions if d.startswith(f"{m}:")}) and mine <= new_dead}
    problems += [f"New module {m}: nothing names any of its definitions -> finding-dead-code" for m in sorted(dead_modules)]
    warnings += [
        f"New {item} is named nowhere else -> finding-dead-code"
        for item in sorted(new_dead) if item.rpartition(":")[0] not in dead_modules
    ]
    problems += [f"New {item} is not in docs/module-reference.md -> documenting-code" for item in sorted(undocumented & new_definitions)]
    problems += [f"New module {path} has no docs/module-reference.md section -> documenting-code" for path in sorted(modules_without_section & new_modules)]
    if not reviewed and any(REVIEWED_CODE.search(p) for p in changed):
        problems.append("This tree has not been reviewed -> reviewing-code (it ends with --mark-reviewed)")
    return problems, warnings


def new_items(
    defs: list[code_map.Definition], changed: set[str], names_before: Callable[[str], set[str] | None],
) -> tuple[set[str], set[str]]:
    """``path:name`` definitions and module paths that are new relative to the base.

    ``names_before(path)`` gives the base's top-level names, or None if the file
    is new there. A renamed module counts as new: its docs heading must move too.
    """
    new_definitions: set[str] = set()
    new_modules: set[str] = set()
    for path in sorted({d.path for d in defs} & changed):
        before = names_before(path)
        if before is None:
            new_modules.add(path)
        new_definitions |= {f"{d.path}:{d.name}" for d in defs if d.path == path and d.name not in (before or set())}
    return new_definitions, new_modules


def pushed_commits(lines: list[str]) -> list[str]:
    """Commits a pre-push hook is asked to push; deletions (an all-zero sha) need no check."""
    shas = [line.split()[1] for line in lines if len(line.split()) == 4]
    return list(dict.fromkeys(sha for sha in shas if set(sha) != {"0"}))


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True)


def review_mark(root: Path, commit: str) -> Path:
    tree = git(root, "rev-parse", f"{commit}^{{tree}}").stdout.strip()
    return root / git(root, "rev-parse", "--git-path", "abacus-reviewed").stdout.strip() / tree


def check(root: Path, commit: str) -> tuple[list[str], list[str]]:
    """Problems and warnings for pushing ``commit``, judged from that commit, not the working tree."""
    changed = set(git(root, "diff", "--name-only", f"{BASE}...{commit}").stdout.split())
    if not changed:
        return [], []
    # No --quiet: older git rejects it for merge-tree (exit 129 on 2.48.1), and we support 2.38+.
    merge = git(root, "merge-tree", "--write-tree", BASE, commit, check=False)
    if merge.returncode not in (0, 1):
        raise SystemExit(f"pre-push: git merge-tree failed: {merge.stderr.strip()}")

    def names_before(path: str) -> set[str] | None:
        shown = git(root, "show", f"{BASE}:{path}", check=False)
        return None if shown.returncode else {n.name for n in code_map.top_level_defs(ast.parse(shown.stdout))}

    with tempfile.TemporaryDirectory(prefix="abacus-pre-push-") as tmp:
        present = git(root, "ls-tree", "--name-only", commit, "--", *SNAPSHOT).stdout.split()  # an old commit may lack some
        snapshot = subprocess.run(["git", "archive", commit, "--", *present], cwd=root, check=True, capture_output=True)
        with tarfile.open(fileobj=io.BytesIO(snapshot.stdout)) as tar:
            tar.extractall(tmp, filter="data")
        defs, _ = code_map.definitions(Path(tmp))
        unused = code_map.unused_report(Path(tmp))
        missing_modules, undocumented = code_map.docs_report(Path(tmp))
    new_definitions, new_modules = new_items(defs, changed, names_before)
    return evaluate(
        changed,
        conflicts=merge.returncode == 1,
        new_definitions=new_definitions,
        new_modules=new_modules,
        dead={f"{e['path']}:{e['name']}" for e in unused["dead"]},
        undocumented={f"{d.path}:{d.name}" for d in undocumented},
        modules_without_section=set(missing_modules),
        reviewed=review_mark(root, commit).exists(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mark-reviewed", action="store_true", help="record that the reviewing-code skill ran on HEAD's tree")
    args, _ = parser.parse_known_args(argv)  # as a hook, git also passes the remote name and URL
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip())

    if args.mark_reviewed:
        mark = review_mark(root, "HEAD")
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        print(f"Marked tree {mark.name} as reviewed.")
        return 0

    if git(root, "fetch", "--quiet", "origin", "main", check=False).returncode:
        print("pre-push: could not fetch origin/main; comparing with the local copy.", file=sys.stderr)
    if git(root, "rev-parse", "--verify", "--quiet", BASE, check=False).returncode:
        print(f"pre-push: cannot find {BASE}. Run `git fetch origin main` and push again.", file=sys.stderr)
        return 1
    # As a hook, git lists the refs being pushed on stdin; run by hand, check HEAD.
    lines = [] if sys.stdin.isatty() else sys.stdin.read().splitlines()
    commits = pushed_commits(lines) if lines else ["HEAD"]
    results = [check(root, commit) for commit in commits]
    problems = list(dict.fromkeys(p for found, _ in results for p in found))
    warnings = list(dict.fromkeys(w for _, found in results for w in found))
    if warnings:
        print("Warning (push not blocked):", file=sys.stderr)
        print("\n".join(f"  - {w}" for w in warnings), file=sys.stderr)
    if problems:
        print("Push blocked. Fix these, commit, and push again (skills in .claude/skills/):", file=sys.stderr)
        print("\n".join(f"  - {p}" for p in problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
