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
# Emits `run=true` or `run=false` on stdout in GITHUB_OUTPUT format.
# Fails open: anything unexpected yields run=true.
set -euo pipefail

# Paths no gate reads. Verified: nothing in tests/, ci/, src/ or notebook/
# references these. Deliberately NOT '*.md' -- resources/evidence/*.excerpt.md
# are inputs to test_evidence_snapshot.py and test_delivery.py.
DOC_ONLY='^(docs/|\.cursor/|\.vscode/|README\.md$|AGENTS\.md$|CLAUDE\.md$|\.github/CODEOWNERS$)'

event="${GITHUB_EVENT_NAME:-}"
case "$event" in
  pull_request)
    base="${PR_BASE_SHA:-}"; head="${PR_HEAD_SHA:-}"
    ;;
  push)
    base="${PUSH_BEFORE:-}"; head="${GITHUB_SHA:-}"
    # all-zero "before" means a new branch; no usable range
    [[ "$base" =~ ^0+$ ]] && base=""
    ;;
  *)
    # merge_group and anything else: no cheap range, do the real work
    echo "run=true"; exit 0
    ;;
esac

if [ -z "$base" ] || [ -z "$head" ]; then
  echo "run=true"; exit 0
fi

if ! changed=$(git diff --name-only "$base" "$head" 2>/dev/null); then
  echo "run=true"; exit 0
fi

# An empty diff is not a licence to skip a required check.
if [ -z "$changed" ]; then
  echo "run=true"; exit 0
fi

if printf '%s\n' "$changed" | grep -qvE "$DOC_ONLY"; then
  echo "run=true"
else
  echo "run=false"
fi
