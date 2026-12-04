#!/usr/bin/env bash
# Decide whether a gate needs to do real work for this event.
#
# Both required checks (abacus-csv-quality, abacus-shared-tests) call this and
# gate their expensive steps on the answer. The job itself always runs and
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
# the shared-tests job yields run=false when every changed path is one it
# never reads (SHARED_UNREAD).
#
# Emits three lines on stdout in GITHUB_OUTPUT format:
#   run=true|false        whether the gate does any real work
#   inventory=true|false  whether the full CSV inventory gate must run
#   heavy=true|false      whether the shared job also runs tests/heavy
# Fails open: anything unexpected yields true for all three.
set -euo pipefail

# Paths no gate reads, except for PREREGISTRATION_INPUTS below. Verified:
# nothing else in tests/, ci/, src/ or notebook/ references these. Deliberately
# NOT '*.md' -- resources/evidence/*.excerpt.md are inputs to
# test_evidence_snapshot.py and test_delivery.py.
DOC_ONLY='^(docs/|\.cursor/|\.vscode/|README\.md$|AGENTS\.md$|CLAUDE\.md$|\.github/CODEOWNERS$)'

# Frozen pre-registration files read and SHA-256-pinned by
# tests/shared/test_experiment_contracts.py. docs/preregistration.md is also
# hashed by prereg_digest() during full notebook execution (tests/heavy).
PREREGISTRATION_DOC_INPUT='^docs/preregistration\.md$'
PREREGISTRATION_LEDGER_INPUT='^docs/preregistration\.FROZEN\.md$'
PREREGISTRATION_INPUTS="$PREREGISTRATION_DOC_INPUT|$PREREGISTRATION_LEDGER_INPUT"

# Everything the full CSV inventory verdict is a function of: the data, the
# shared reader that replays it, the resources and policy it is checked
# against, and the gate itself. The verdict cannot change while none of these
# change, and both checks are required on main, so the base was fully verified
# the last time one of them moved. The notebook and its export are NOT here:
# their parity check is cheap and runs on every event regardless.
INVENTORY_INPUTS='^(data/|src/abacus_core/|config/|resources/|ci/|\.github/workflows/csv-quality\.yml$|\.github/scripts/)'

# Paths the shared-tests job never reads, except for SHARED_VERIFICATION_INPUTS
# below. Verified 2026-10-11 (updated for the committed Arm 1 benchmark and
# STGNN panels and tuning freeze): no other path under verification/, nor ci/,
# csv-quality.yml, pull_request_template.md or .gitignore is read by the suites,
# run_required_suite.py, mypy or the Dockerfile. gate-scope.sh itself is not
# here: both jobs depend on it.
SHARED_UNREAD='^(ci/|verification/|\.github/workflows/csv-quality\.yml$|\.github/pull_request_template\.md$|\.gitignore$)'

# Committed recorded benchmark inputs read by tests/shared, notebook/tests, and
# tests/heavy/test_notebook_full_run.py. Carved out of SHARED_UNREAD and
# included in HEAVY_INPUTS so a freeze/panel/manifest/MASE-only PR cannot skip
# shared or heavy checks.
RECORDED_BENCHMARK_INPUTS='^verification/6a-arm1-oos/root/(benchmarks/freeze\.json|panels/benchmarks-(validation|test)/(panel\.csv|panel_manifest\.json|mase_reference\.csv))$'

# Committed Arm 1 STGNN panel inputs read by notebook/tests in the shared tier
# (fast tier only; tests/heavy runs without ABACUS_6B_INFERENCE and uses a
# scratch ABACUS_6A_ROOT, so it never reads verification/6a-arm1-oos/root/panels/stgnn).
RECORDED_STGNN_PANEL_INPUTS='^verification/6a-arm1-oos/root/panels/stgnn/(panel\.csv|panel_manifest\.json|mase_reference\.csv)$'

# Committed tuning freeze read by tests/shared/test_recorded_benchmarks.py and
# notebook/tests/test_recorded_benchmark_cells.py (fast tier only; tests/heavy
# runs validation without ABACUS_6A_FULL/ABACUS_6A_FREEZE and never reads it).
RECORDED_TUNING_FREEZE_INPUT='^verification/6a-freeze/freeze\.json$'
SHARED_VERIFICATION_INPUTS="$RECORDED_BENCHMARK_INPUTS|$RECORDED_STGNN_PANEL_INPUTS|$RECORDED_TUNING_FREEZE_INPUT"

# Paths explicitly carved out of DOC_ONLY / SHARED_UNREAD because tests read them.
CARVED_OUT_INPUTS="$PREREGISTRATION_INPUTS|$SHARED_VERIFICATION_INPUTS"

# What tests/heavy depends on: the full notebook execution and the 1,000-seed
# Granger sweeps read the notebook, the runtime import guard in
# notebook/tests/test_starter_notebook.py, the shared package, the data and
# config the notebook loads, the frozen pre-registration document, the
# committed recorded benchmark inputs, and the harness helpers. A pull request
# touching none of these cannot change their outcome.
# The heavy suite runs nightly on main (schedule), and on a manual dispatch; a
# pull request runs it only with the run-heavy label. It does not run on a push
# to main: that would repeat, at over an hour of runner time, the run the pull
# request just passed, and the nightly run covers what a squash onto a newer
# main combines.
HEAVY_INPUTS='^(notebook/[^/]+$|notebook/tests/test_starter_notebook\.py$|tests/heavy/|tests/shared/(_synthetic_validation|_mocks|test_phase3_granger_harness)\.py$|src/abacus_core/|data/|config/|resources/|scripts/run_required_suite\.py$|Dockerfile$|\.dockerignore$|requirements[^/]*$|pyproject\.toml$|\.github/workflows/shared-tests\.yml$|\.github/scripts/)'
HEAVY_INPUTS="$HEAVY_INPUTS|$RECORDED_BENCHMARK_INPUTS|$PREREGISTRATION_DOC_INPUT"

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

# Disable rename detection so moving a required file to an unread or doc path
# still reports the deleted source path rather than only the destination.
if ! changed=$(git diff --no-renames --name-only "$base" "$head" 2>/dev/null); then
  emit true true; exit 0
fi

# An empty diff is not a licence to skip a required check.
if [ -z "$changed" ]; then
  emit true true; exit 0
fi

# GITHUB_JOB is the job's key in its workflow file: "scope" in shared-tests.yml
# (the older single job was "shared-tests").
unread="$DOC_ONLY"
if [ "${GITHUB_JOB:-}" = "scope" ] || [ "${GITHUB_JOB:-}" = "shared-tests" ]; then
  unread="$DOC_ONLY|$SHARED_UNREAD"
fi

# A pull request runs the heavy tier only when it carries the run-heavy label
# (PR_LABELS, comma-separated) and touches a heavy input; otherwise the nightly
# run on main covers it. Labelling a PR re-runs this job (the labeled event).
# Feed "$changed" via here-string rather than a pipe: under pipefail, grep -q
# closes stdin on its first match and sends SIGPIPE (141) to an upstream writer
# on large diffs, turning a real match into a false negative.
heavy=false
if [ "$event" = "pull_request" ] && [[ ",${PR_LABELS:-}," == *,run-heavy,* ]] \
    && grep -qE "$HEAVY_INPUTS" <<< "$changed"; then
  heavy=true
fi

if ! grep -qE "$CARVED_OUT_INPUTS" <<< "$changed" \
    && ! grep -qvE "$unread" <<< "$changed"; then
  emit false false false
elif grep -qE "$INVENTORY_INPUTS" <<< "$changed"; then
  emit true true "$heavy"
else
  emit true false "$heavy"
fi
