---
name: fixing-ci-failures
description: Use when an Abacus pull request has a failing or red check, `abacus-shared-tests` or `abacus-csv-quality` reports failure, `gh pr checks` shows fail, or a CI run log shows AssertionError, DERIVED_INVALID, TEST_SETUP_FAILED, or a mypy error.
---

# Fixing CI failures

## Overview

Read the failing log, match it to a known cause, reproduce the one failing
command locally, fix the cause, then push once. Each push restarts about 45
minutes of CI, so a guess costs most of an hour.

## 1. Read the failure

```bash
gh pr checks <N>                                   # which job failed, run URL
gh run view <run-id> --log-failed | cut -f3- \
  | grep -nE 'FAIL:|Error|"code"|"exit"' | head -40
```

## 2. Match the cause

| Job / signature | Cause | Fix |
|---|---|---|
| shared-tests: `test_python_export_matches...` or `AssertionError: '#!/u[...` | `notebook/*.py` export is stale or was generated on the host | Regenerate with the Docker `nbconvert` command in AGENTS.md "Build & regenerate" |
| csv-quality: `{"exit":2,"code":"TEST_SETUP_FAILED"}` | The gate could not load the notebook/export. In past runs this came with a stale export, or the notebook imports a package missing from `ci/requirements-csv-quality.lock` | Fix the export first; if it persists, check new imports against the lock |
| csv-quality: `"code":"DERIVED_INVALID"` | `src/abacus_core` changed, so `data/derived-v5` manifests are stale | "Stale manifests" below |
| shared-tests: `Tuples differ: (0, "...note: ...") != (0, '')` | mypy printed a note (often an unused `[[tool.mypy.overrides]]` entry in `pyproject.toml`); the tooling test requires empty mypy output | Remove or correct the override so `python -m mypy` prints nothing |
| shared-tests: any other `FAIL:` / `ERROR:` | A real test failure | Fix the code, not the test |
| Runner, network, or `pip` download errors before any test runs | Infrastructure | `gh run rerun <run-id> --failed`, once |

## 3. Reproduce locally

Run only the failing piece in the project image (`abacus` from
`bash scripts/verify-local.sh`, or `abacus-v5-contract-check`):

```bash
IMG=abacus; MNT="type=bind,source=$PWD,target=/work,readonly"
docker run --rm --mount "$MNT" -w /work $IMG \
  python scripts/run_required_suite.py tests/shared notebook/tests tests/tooling
docker run --rm --mount "$MNT" -w /work $IMG python -m mypy
docker run --rm --mount "$MNT" -w /work $IMG \
  python -m abacus_core.materialize --project-root /work --check
```

For csv-quality, run the `ci/` commands from `scripts/verify-local.sh`.
Before pushing, run `bash scripts/verify-local.sh` in full when time allows.

## Stale manifests

Regenerate into a fresh directory, then promote only the manifests (about 7
minutes):

```bash
STAGE=$(mktemp -d)
docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" \
  --mount "type=bind,source=$STAGE,target=/stage" -w /work $IMG \
  python -m abacus_core.materialize --project-root /work --output-root /stage/derived-v5
for f in data/derived-v5/*.csv; do cmp "$f" "$STAGE/derived-v5/${f##*/}"; done
cp "$STAGE"/derived-v5/*.manifest.json data/derived-v5/
git diff data/derived-v5/
```

The CSVs must be byte-identical, and each manifest diff must touch only
`code_sha256` and `generated_at_utc`. Anything more means the data changed:
stop and ask.

## 4. Push once

Commit the fix and `git push` (no force). Then `gh pr checks <N> --watch`.

## Red flags: stop

- Editing `.github/workflows/`, renaming a job, or skipping/deleting a test to go green
- Loosening an assertion or adding `# type: ignore` without a stated reason
- Hand-editing a hash in a manifest or the `.py` export
- Rerunning a real test failure hoping it is flaky
- Pushing a guess without reproducing locally
