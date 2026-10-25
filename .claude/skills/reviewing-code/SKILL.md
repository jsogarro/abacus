---
name: reviewing-code
description: Use when asked to review Abacus code, a pull request, a branch, or your own changes before pushing; when asked to check code quality, Python best practices, data-science or statistical correctness, forecasting leakage, or reproducibility.
---

# Reviewing code

## Overview

Run the deterministic checks first, then read the change against the
checklist below. Report only findings you verified (ran it, or cited the exact
line), ranked by severity.

## 1. Scope

```bash
git fetch origin
git diff --stat origin/main...HEAD            # your branch
gh pr diff <N> --name-only                    # or a PR
```

For a stacked PR (its base is not `main`; `gh pr view <N> --json baseRefName`),
review against its base, `git diff origin/<base>...HEAD`, so the parent PR's
files don't show up as this PR's.

Read every changed file in full, plus the callers of any changed function
(`git grep -n '<name>'`).

## 2. Deterministic checks

| Check | Command |
|---|---|
| Types | `python -m mypy` in the project image (clean = exit 0, `Success: no issues found`) |
| Tests | `python scripts/run_required_suite.py tests/shared notebook/tests tests/tooling` |
| Dead code | `python3.12 scripts/code_map.py unused` (see the `finding-dead-code` skill) |
| Docs gaps | `python3.12 scripts/code_map.py docs` |
| Stale artifacts | `python -m abacus_core.materialize --project-root /work --check` (in Docker; outside it, pass the checkout path) |
| Push gate | `python3.12 scripts/pre_push_check.py` (what the pre-push hook will block) |

Run mypy, tests and materialize in the project image with the Docker commands
in the `fixing-ci-failures` skill, step 3. Without Docker, a Python 3.12 venv
pinned to `requirements-ci.txt` and `requirements-typing.lock` works; say in the
report which you used.

A failing check is a finding; quote its output. If a test fails in a way that
looks environmental (`ModuleNotFoundError`, a missing file), run the same test
on `origin/main` in the same environment: only a failure that main doesn't
have counts against the change.

## 3. Checklist

**Forecasting and leakage** (highest stakes in this repo)
- Every feature, scaler, transform and estimator is fit on training positions only (`fold.train_positions`), never on the full panel
- Values are read as of their vintage (`known_at` / first-disclosed), not the latest revision
- Purge and embargo between train and test are respected; horizons are counted correctly
- A target never shares data with its own features after the forecast origin

**Statistics**
- The test and its assumptions fit the data (stationarity, autocorrelation, HAC errors, small samples)
- Multiple comparisons are corrected where the preregistration says so
- Every reported metric matches its definition in `docs/preregistration.md`; locked (`[LOCKED]`) choices are not changed silently
- Randomness goes through `abacus_core.seeding`; results are reproducible

**Data science and ML**
- Non-finite and missing values are rejected or handled explicitly, never silently filled
- Shapes, dtypes, alignment and index order are checked at boundaries
- Model and baseline comparisons use the same folds, vintages and target

**Python**
- Strict typing holds without blanket `Any` or `type: ignore`; a narrow ignore states its reason
- Errors are specific and raised, not swallowed
- No new dependency without updating the hash-locked requirements
- Functions small enough to test; no dead code or speculative options
- Tests cover the new behavior, including a failing case and, for data code, a leakage check
- Each new test can fail: break the code it guards (or picture doing so) and the test must go red. A test that mutates a variable it never reads again, or asserts something true by construction, is a finding
- The defaults production will run (for example a model's default order) are exercised by at least one test

**Repo rules** (AGENTS.md)
- Notebook export regenerated in Docker; manifests regenerated, never hand-patched
- `docs/preregistration.FROZEN.md` untouched; decisions logged in `docs/DECISIONS.md`
- New files have their `.gitignore` negation line

## 4. Report

One finding per item:
`SEVERITY  path:line  what is wrong  ->  evidence  ->  suggested fix`

Severity: **CRITICAL** (wrong results, leakage, data loss), **HIGH** (a
broken gate or contract), **MEDIUM** (maintainability, missing test), **LOW**
(style). Most severe first. If nothing survives verification, say so.

When reviewing your own branch before pushing: fix every CRITICAL and HIGH,
commit, re-run step 2, then record the review so the pre-push gate allows the
push:

```bash
python3.12 scripts/pre_push_check.py --mark-reviewed   # marks HEAD's tree only
python3.12 scripts/pre_push_check.py                   # what the hook will check
```

Never mark a tree you have not reviewed, or one with an open CRITICAL or HIGH.
Any new commit clears the mark, so review the new changes and mark again.
