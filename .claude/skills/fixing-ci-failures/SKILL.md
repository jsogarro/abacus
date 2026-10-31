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
| csv-quality: `"code":"DERIVED_INVALID"` | A top-level `src/abacus_core/*.py` changed, so `data/derived-v5` manifests are stale (the digest skips subpackages such as `model/`; `materialize.py` `_source_digest`) | "Stale manifests" below |
| shared-tests: `Tuples differ: (0, "...unused section...") != (0, '')` | Typing canary tests (`grep -rn '"mypy"' tests notebook/tests`) run mypy with `pyproject.toml` on one throwaway file and require empty output. `warn_unused_configs = true`, so any `[[tool.mypy.overrides]]` for a module that file doesn't import prints "unused section" | Don't add per-module overrides to `pyproject.toml`. Handle the untyped import where it is imported (for example `# type: ignore[import-untyped]` on that line), then confirm both `python -m mypy` and the canary tests pass |
| shared-tests: any other `FAIL:` / `ERROR:` | A real test failure | Fix the code, not the test |
| Runner, network, or `pip` download errors before any test runs | Infrastructure | `gh run rerun <run-id> --failed`, once |

## 3. Reproduce locally

Run only the failing piece in the project image. `scripts/verify-local.sh`
builds it as `abacus`; older checkouts have `abacus-v5-contract-check`.
Use whichever `docker images` lists, and rebuild only if the PR changed the
`Dockerfile` or its lock files:

```bash
IMG=$(docker images -q abacus | grep -q . && echo abacus || echo abacus-v5-contract-check)
MNT="type=bind,source=$PWD,target=/work,readonly"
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
