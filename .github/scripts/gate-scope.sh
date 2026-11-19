#!/usr/bin/env bash
# Decide whether a gate needs to do real work for this event.
#
# Both required checks call this (abacus-csv-quality directly, abacus-shared-tests
# through the scope job of shared-tests.yml) and gate their expensive jobs on the answer. The job itself always runs and
# always reports, so each required check name produces exactly one check run.
#
# This replaces a paths-ignore/paths pair of workflows. Path filters cannot say
# "only when EVERY changed file is documentation": a pull request touching one
# doc and one source file matched both the real workflow's paths-ignore and the
# skip workflow's paths, so both fired and the required check name was reported
# twice -- once green in four seconds by a no-op while the real gate was still
# running.
#
# Draft pull requests also yield run=false (see the pull_request branch), and
# the scope job of shared-tests.yml yields run=false when every changed path is one it
# never reads (SHARED_UNREAD).
#
# Emits three lines on stdout in GITHUB_OUTPUT format:
#   run=true|false        whether the gate does any real work
#   inventory=true|false  whether the full CSV inventory gate must run
#   heavy=true|false      whether the shared job also runs tests/heavy
# Fails open: anything unexpected yields true for all three.
set -euo pipefail

# Paths no gate reads. Verified: nothing in tests/, ci/, src/ or notebook/
# references these. Deliberately NOT '*.md' -- resources/evidence/*.excerpt.md
# are inputs to test_evidence_snapshot.py and test_delivery.py.
DOC_ONLY='^(docs/|\.cursor/|\.vscode/|README\.md$|AGENTS\.md$|CLAUDE\.md$|\.github/CODEOWNERS$)'

# Everything the full CSV inventory verdict is a function of: the data, the
# shared reader that replays it, the resources and policy it is checked
# against, and the gate itself. The verdict cannot change while none of these
# change, and both checks are required on main, so the base was fully verified
# the last time one of them moved. The notebook and its export are NOT here:
# their parity check is cheap and runs on every event regardless.
INVENTORY_INPUTS='^(data/|src/abacus_core/|config/|resources/|ci/|\.github/workflows/csv-quality\.yml$|\.github/scripts/)'

# Paths the shared-tests workflow never reads. Verified 2026-10-11: no test under
# tests/ or notebook/tests, nor run_required_suite.py, mypy's file list or the
# Dockerfile's COPY, references them. The suites resolve only config/, data/,
# notebook/, research/, resources/, scripts/, src/, pyproject.toml and the
# requirements files from the project root. gate-scope.sh itself is not here:
# both jobs depend on it.
SHARED_UNREAD='^(ci/|verification/|\.github/workflows/csv-quality\.yml$|\.github/pull_request_template\.md$|\.gitignore$)'

# What tests/heavy depends on: the full notebook execution and the 1,000-seed
# Granger sweeps read the notebook, the shared package, the data and config the
# notebook loads, and the harness helpers. A pull request touching none of these
# cannot change their outcome. The heavy suite runs nightly on main (schedule),
# and on a manual dispatch; a pull request runs it only with
# the run-heavy label. It does not run on a push to main: that
# would repeat, at over an hour of runner time, the run the pull request just
# passed, and the nightly run covers what a squash onto a newer main combines.
HEAVY_INPUTS='^(notebook/[^/]+$|tests/heavy/|tests/shared/(_synthetic_validation|_mocks|test_phase3_granger_harness)\.py$|src/abacus_core/|data/|config/|resources/|scripts/run_required_suite\.py$|Dockerfile$|\.dockerignore$|requirements[^/]*$|pyproject\.toml$|\.github/workflows/shared-tests\.yml$|\.github/scripts/)'

emit() { printf 'run=%s\ninventory=%s\nheavy=%s\n' "$1" "$2" "${3:-$1}"; }

event="${GITHUB_EVENT_NAME:-}"
case "$event" in
  pull_request)
    # Draft PRs cannot merge, so the gate waits for ready_for_review, which
    # fires a fresh run on the same head SHA and replaces this check result.
    if [ "${PR_DRAFT:-}" = "true" ]; then
      emit false false; exit 0
    fi
    base="${PR_BASE_SHA:-}"; head="${PR_HEAD_SHA:-}"
    ;;
  push)
    base="${PUSH_BEFORE:-}"; head="${GITHUB_SHA:-}"
    # all-zero "before" means a new branch; no usable range
    [[ "$base" =~ ^0+$ ]] && base=""
    ;;
  *)
    # merge_group and anything else: no cheap range, do the real work
    emit true true; exit 0
    ;;
esac

if [ -z "$base" ] || [ -z "$head" ]; then
  emit true true; exit 0
fi

if ! changed=$(git diff --name-only "$base" "$head" 2>/dev/null); then
  emit true true; exit 0
fi

# An empty diff is not a licence to skip a required check.
if [ -z "$changed" ]; then
  emit true true; exit 0
fi

# GITHUB_JOB is the job's key in its workflow file. shared-tests.yml decides
# its scope in its "scope" job.
unread="$DOC_ONLY"
if [ "${GITHUB_JOB:-}" = "scope" ]; then
  unread="$DOC_ONLY|$SHARED_UNREAD"
fi

# A pull request runs the heavy tier only when it carries the run-heavy label
# (PR_LABELS, comma-separated) and touches a heavy input; otherwise the nightly
# run on main covers it. Labelling a PR re-runs this job (the labeled event).
heavy=false
if [ "$event" = "pull_request" ] && [[ ",${PR_LABELS:-}," == *,run-heavy,* ]] \
    && printf '%s\n' "$changed" | grep -qE "$HEAVY_INPUTS"; then
  heavy=true
fi

if ! printf '%s\n' "$changed" | grep -qvE "$unread"; then
  emit false false false
elif printf '%s\n' "$changed" | grep -qE "$INVENTORY_INPUTS"; then
  emit true true "$heavy"
else
  emit true false "$heavy"
fi
