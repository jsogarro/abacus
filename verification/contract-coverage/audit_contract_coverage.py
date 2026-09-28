#!/usr/bin/env python3
"""Mutation-based coverage audit of contract rules — Task 2.2.3.

WHAT IT DOES
    Every ``raise`` in the named source files is neutralised in turn — the
    statement is replaced by ``pass`` and nothing else changes — and the
    relevant test suites are re-run. **A rule counts as covered only if
    disabling it turns a test red.** Nothing is inferred from reading a test
    name, which is the failure mode this audit exists to find: a rule can have
    a plausibly-named test beside it and still not be covered, and the only way
    to tell is to break the rule and see whether anything notices.

    The source file is restored after every mutation and the restore is
    asserted byte-identical before the script exits.

HOW TO RE-RUN
    From the repository root, in the pinned image:

        docker build -t abacus .
        docker run --rm -v "$PWD":/work -w /work abacus \\
            python verification/contract-coverage/audit_contract_coverage.py

    It prints a line per raise site and writes ``coverage.json`` next to
    itself. Takes a few minutes: one full suite run per raise site.

WHAT IT CANNOT TELL YOU
    **Mutating the raise inside a shared helper disables every call site at
    once.** In ``series.py``, ``_require`` has around 70 call sites, ``_object``
    17 and ``_text`` 15. So "covered" for those establishes that the *helper*
    is exercised, not that each call site's condition has its own test. A rule
    like "purge_months must be nonnegative" could have no test at all and still
    show as covered through ``_require``.

    Resolving that needs per-call-site mutation of the *conditions* rather than
    the raises, which is a materially larger job and is not attempted here.

STALENESS
    **The ``series.py`` half goes stale when #128 merges.** That PR adds
    contract schema v4 (``_CONTRACT_V4_FIELDS = _CONTRACT_V2_FIELDS |
    _CONTRACT_V3_FIELDS``) and changes the validator gate to
    ``if fields >= _CONTRACT_V2_FIELDS``. Two consequences:

    * Line numbers shift, so the recorded results no longer line up.
    * ``series:566`` and ``series:577`` — currently BLOCKED, because the v2
      validators cannot be reached from a v3 contract — become reachable and
      should get tests. Re-running should then show 46/49 rather than 44/49.

    Re-run it after #128 lands rather than trusting the numbers below.

RESULT AT THE TIME OF WRITING (2026-09-28, before #128)
    44 of 49 verified covered. Of the five not covered: ``series:566`` and
    ``series:577`` BLOCKED as above; ``series:620`` and ``series:754``
    defensive and unreachable by construction; ``experiment_contracts:451``
    dead code, since ``dict([])`` is ``{}`` so the guard it sits behind can
    never fire.
"""
from __future__ import annotations

import ast
import io
import json
import sys
import unittest
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TESTS = REPO / "tests" / "shared"

#: Source file -> the test-file patterns that could plausibly exercise it.
#: A pattern that does not exist in the checkout is skipped, so this runs on a
#: branch that does not carry the whole mock harness.
TARGETS: dict[str, tuple[str, list[str]]] = {
    "experiment_contracts": (
        "src/abacus_core/experiment_contracts.py",
        ["test_experiment_contracts.py", "test_mocks.py",
         "test_walkforward.py", "test_synthetic_validation.py"],
    ),
    "series": (
        "src/abacus_core/series.py",
        ["test_series.py", "test_csv_contracts.py", "test_materialize.py",
         "test_derived.py", "test_evidence_snapshot.py"],
    ),
}


@dataclass
class Site:
    """One raise statement, and what disabling it killed."""

    fn: str
    line: int
    end: int
    col: int
    msg: str
    killed_by: list[str] = field(default_factory=list)
    covered: bool = False


def raise_sites(path: Path) -> list[Site]:
    """Every ``raise`` with an exception, with its enclosing function and message."""
    tree = ast.parse(path.read_text())
    out: list[Site] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Raise) or node.exc is None:
                continue
            message = ""
            if isinstance(node.exc, ast.Call) and node.exc.args:
                first = node.exc.args[0]
                if isinstance(first, ast.Constant):
                    message = str(first.value)
                elif isinstance(first, ast.JoinedStr):
                    message = "".join(str(v.value) for v in first.values
                                      if isinstance(v, ast.Constant))
            out.append(Site(fn=fn.name, line=node.lineno,
                            end=node.end_lineno or node.lineno,
                            col=node.col_offset, msg=" ".join(message.split())[:88]))
    return sorted(out, key=lambda s: s.line)


def neutralise(source: str, site: Site) -> str:
    """Replace one raise statement with ``pass``, preserving indentation."""
    lines = source.splitlines(keepends=True)
    return "".join(lines[: site.line - 1]
                   + [" " * site.col + "pass  # MUTANT\n"]
                   + lines[site.end:])


def run_suites(patterns: list[str]) -> tuple[list[str], int]:
    """Run the named suites fresh; return the failing test names and the count."""
    for name in list(sys.modules):
        if (name.startswith("abacus_core") or name.startswith("test_")
                or name in ("_mocks", "_walkforward", "_synthetic_validation")):
            sys.modules.pop(name, None)
    failed: set[str] = set()
    total = 0
    for pattern in patterns:
        if not (TESTS / pattern).exists():
            continue
        suite = unittest.TestLoader().discover(
            str(TESTS), pattern=pattern, top_level_dir=str(TESTS))
        result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
        total += result.testsRun
        failed |= {t.id().split(".")[-1] for t, _ in result.failures + result.errors}
    return sorted(failed), total


def main() -> int:
    sys.path.insert(0, str(TESTS))
    results: dict[str, list[Site]] = {}
    covered_total = site_total = 0

    for label, (relpath, patterns) in TARGETS.items():
        path = REPO / relpath
        original = path.read_text()
        sites = raise_sites(path)
        baseline, base_count = run_suites(patterns)
        print(f"### {label}: {len(sites)} raise sites; "
              f"baseline {base_count} tests, failing {baseline}", flush=True)

        rows: list[Site] = []
        for index, site in enumerate(sites, start=1):
            path.write_text(neutralise(original, site))
            try:
                failed, _ = run_suites(patterns)
            except Exception as exc:                      # a mutant can break import
                failed = [f"collect-error:{type(exc).__name__}"]
            finally:
                path.write_text(original)
            site.killed_by = sorted(set(failed) - set(baseline))
            site.covered = bool(site.killed_by)
            rows.append(site)
            mark = f"{len(site.killed_by):>2} test(s)" if site.covered else "   NONE   "
            print(f"  [{index:>2}/{len(sites)}] L{site.line:<4} "
                  f"{site.fn[:34]:<34} {mark}", flush=True)

        path.write_text(original)
        assert path.read_text() == original, f"{relpath} was not restored"
        results[label] = rows
        covered = sum(1 for r in rows if r.covered)
        covered_total += covered
        site_total += len(rows)
        print(f"    {label}: {covered}/{len(rows)} verified covered\n", flush=True)

    (HERE / "coverage.json").write_text(json.dumps(
        {k: [asdict(s) for s in v] for k, v in results.items()}, indent=1) + "\n")
    print(f"TOTAL: {covered_total}/{site_total} verified covered")
    print(f"restored OK; wrote {(HERE / 'coverage.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
