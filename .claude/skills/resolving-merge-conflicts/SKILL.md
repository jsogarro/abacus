---
name: resolving-merge-conflicts
description: Use when an Abacus pull request shows CONFLICTING, "This branch has conflicts that must be resolved", or BEHIND; when `git merge origin/main` stops with conflicts; or when asked to update a PR branch with main.
---

# Resolving merge conflicts

## Overview

Bring `main` into the PR branch with a **merge commit**, resolve each file by
its class (hand-merge source, regenerate anything generated), verify, then push
fast-forward. Never rebase and force-push: force pushes are blocked here, and
`main` is squash-only, so the merge commit disappears at merge time anyway.

## Steps

1. Check state:
   `gh pr view <N> --json headRefName,mergeable,mergeStateStatus`
   - `BEHIND` with no conflicts: `gh pr update-branch <N>` and stop.
   - `CONFLICTING`: continue.
2. Get the branch in its own worktree and merge:
   ```bash
   git fetch origin
   git worktree add ../abacus-pr<N> origin/<headRefName>
   cd ../abacus-pr<N> && git switch -c <headRefName> --track origin/<headRefName>
   git merge origin/main
   git diff --name-only --diff-filter=U
   ```
   In a merge into the PR branch, `--ours` is the PR and `--theirs` is `main`.
3. Resolve each file by class:

| File | Resolution |
|---|---|
| `src/`, `tests/`, `scripts/`, docs | Hand-merge. Keep both sides' intent; read both versions with `git show :2:<path>` and `git show :3:<path>`. |
| `notebook/*.ipynb` | Never edit markers in the JSON. `git checkout --theirs <nb>`, then re-apply the PR's cell edits (see `git diff origin/main...origin/<headRefName> -- <nb>`). Clear outputs and execution counts. |
| `notebook/*.py` export | Never hand-merge. Regenerate from the resolved notebook with the Docker `nbconvert` command in AGENTS.md "Build & regenerate". Never on the bare host. |
| `data/derived-v5/*` (CSVs, `*.manifest.json`) | Never hand-merge, never patch a hash. `git checkout --theirs` them. If any merged top-level `src/abacus_core/*.py` differs from `main`'s, follow "Stale manifests" in the `fixing-ci-failures` skill. |
| `docs/preregistration.FROZEN.md` | Append-only. `git checkout --theirs` it, then append the PR's new entry (from `git show :2:<path>`) after `main`'s bytes. Change no existing line. |

4. Verify before committing:
   ```bash
   git diff --check && ! git grep -nE '^(<<<<<<<|>>>>>>>)' -- . ':!*.csv'
   bash scripts/verify-local.sh
   ```
   `verify-local.sh` rebuilds the image and executes the notebook, so it is
   slow. If the user needs a fast push, run the step-3 commands of the
   `fixing-ci-failures` skill instead, and say in the PR what was not run.
   Being asked for speed does not justify skipping verification entirely.
5. Commit and push without force:
   ```bash
   git add <resolved paths>
   git commit --no-edit
   git push origin HEAD:<headRefName>
   gh pr view <N> --json mergeable    # expect MERGEABLE
   ```
   Both required checks rerun (about 45 minutes). Push once, after step 4.
   Do not run `gh pr merge` unless asked.

## Red flags: stop

- `git push --force` / `--force-with-lease`, or `git rebase` on a PR branch
- Editing conflict markers inside an `.ipynb` or a manifest
- Regenerating the notebook export or manifests outside the Docker image
- Editing existing lines of `docs/preregistration.FROZEN.md`
- Pushing before verification "because CI will catch it" (a failed run costs 45 minutes)
