#!/usr/bin/env bash
# Refuse a pull request while main's nightly run is broken.
#
# The nightly-alert job keeps one open issue titled NIGHTLY_ISSUE_TITLE while
# the nightly run on main is red. abacus-shared-tests is a required check, so
# failing here blocks every merge to main until that issue is closed. The pull
# request that fixes main carries the fixes-nightly label and is let through.
#
# Fails closed: if the issue lookup itself fails, the pull request is blocked
# and a re-run decides.
set -euo pipefail
: "${NIGHTLY_ISSUE_TITLE:?}" "${GITHUB_REPOSITORY:?}"

if [[ ",${PR_LABELS:-}," == *",fixes-nightly,"* ]]; then
  echo "fixes-nightly label: not blocked by a broken nightly run"
  exit 0
fi

open=$(gh issue list --repo "$GITHUB_REPOSITORY" --state open \
  --search "\"$NIGHTLY_ISSUE_TITLE\" in:title" --json number --jq '.[0].number // empty')
if [ -n "$open" ]; then
  echo "::error::The nightly run on main is broken (issue #$open). Merges to main wait until it is closed; the pull request that fixes it carries the fixes-nightly label."
  exit 1
fi
echo "No open nightly-failure issue."
