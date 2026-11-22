# AGENTS.md

Canonical rules for any AI coding agent (or human) working in this
repository. This file is the single source of truth — `CLAUDE.md` and
`.cursor/rules/abacus.mdc` both point here rather than duplicating anything.
Read this before making changes.

## Build & regenerate

- **Edit `notebook/Abacus_Unified_STGNN_FINAL.ipynb` directly.** There is no
  builder script for it — the notebook owns its cells. Clear cell outputs and
  execution counts before committing, then regenerate its Python export
  inside the pinned Docker image:

  ```bash
  docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work \
      abacus-v5-contract-check python -m nbconvert --to python notebook/Abacus_Unified_STGNN_FINAL.ipynb
  docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" -w /work \
      abacus-v5-contract-check python notebook/Abacus_Unified_STGNN_FINAL.py
  ```

  Export bytes differ depending on whether IPython is importable in the
  environment doing the conversion, so regenerate inside the project image,
  never on the bare host. The CSV quality gate checks notebook/export parity
  and will catch a stale or host-regenerated export.

- **Notebooks call functions, they do not define them.** Any logic a notebook
  runs lives in a `.py` module under `notebook/` or `src/abacus_core/`, and
  the notebook imports and calls it. Every `.py` module built outside the
  notebook is called from the notebook in the same PR that adds it.

- **Editing any `src/abacus_core/*.py` file stales the `data/derived-v5/*`
  manifests.** Every manifest embeds a `code_digest` (a SHA-256 over
  `src/abacus_core`); `materialize --check` and the CI CSV gate recompute and
  compare it. Any source edit makes the recorded manifests mismatch, and
  `materialize` refuses to reuse a stale output ("Existing master artifacts
  are stale; choose a new output_root to regenerate"). Regenerate into a
  **fresh** output root — never hand-patch a manifest's recorded hash:

  ```bash
  docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work \
      abacus-v5-contract-check python -m abacus_core.materialize --project-root /work \
      --output-root /work/data/derived-v5
  ```

  Check an existing publication without mutating the checkout with `--check`
  added and a read-only mount.

- Never edit `docs/preregistration.FROZEN.md` — it is an append-only freeze
  ledger of exact byte snapshots; the whole point is that it never changes
  retroactively.

## Tests & CI

- Every PR to `main` requires two checks, and their names are pinned into
  main's branch ruleset — do not rename these CI jobs:
  - **`abacus-shared-tests`** first runs `tests/tooling_git` (the pre-push
    gate against real git repositories) on the runner host, because the image
    has no git. It then builds and runs inside the project's own
    Docker image (the same image developers use locally), then runs
    `python scripts/run_required_suite.py tests/shared notebook/tests tests/tooling`,
    followed by mypy for the shared package and required-suite runner even if
    a suite fails.
    The heavy tier, `tests/heavy` (one full notebook execution and the
    1,000-seed Granger sweeps, over two hours on CI), runs nightly on `main`,
    not on pull requests. Add the `run-heavy` label to a pull request that
    changes the notebook or anything it reads to run it there too; a failed
    nightly run opens an issue, and while it is open `abacus-shared-tests`
    fails on every pull request, so nothing merges to `main` until it is
    closed; the pull request that fixes `main` carries the `fixes-nightly`
    label. Before merging a pull request that changes the notebook or anything
    it reads, run the heavy tier once on its final commit, after approval:
    `gh workflow run shared-tests.yml --ref <branch>` (or Actions → Shared and
    notebook tests → Run workflow), and link the run in the PR's Testing
    section. Do not add a test that executes the whole
    notebook or sweeps many seeds to the three fast suites.
  - **`abacus-csv-quality`** deliberately runs *outside* the project image,
    in a minimal `python -I` environment provisioned from
    `ci/requirements-csv-quality.lock` with `--require-hashes
    --only-binary=:all:`. That isolation is the point — it proves the data
    checks hold without the project's full dependency surface. Don't fold
    it into the Dockerfile "for consistency"; that would silently discard
    what the check is for.
- Run the full local verification before opening a PR (needs Docker + network
  for the image build and hash-locked deps):

  ```bash
  bash scripts/verify-local.sh
  ```

  It rebuilds the `abacus` image, then inside a **read-only** mount runs
  `pip check`, an IPython/ipykernel/jupyterlab import sanity check,
  `python -m abacus_core.materialize --project-root /work --check`, all three
  required unittest suites and mypy, the notebook's Python export, a full notebook execution
  via `nbconvert --execute`, and finally the CSV fixtures + gate in an
  isolated hash-locked venv. Mypy runs even after a suite failure; either
  failure stops subsequent checks. Other checks stop at the first failure. This is a
  superset of CI: CI's `shared-tests.yml` skips the `materialize --check`
  step and the import probe, and runs no notebook/export step at all.
  The one exception is `tests/tooling_git`, which needs git on the host:
  run `python3.12 scripts/run_required_suite.py tests/tooling_git` yourself.
- To run just the CSV gate locally without the full script, install
  `ci/requirements-csv-quality.lock` into an isolated venv with
  `--require-hashes --only-binary=:all:` and run `ci/test_csv_quality.py`
  then `ci/check_csv_quality.py --data-root data --require-derived` under
  `python -I -B`, mirroring `csv-quality.yml` exactly.
- Tests run under stdlib `unittest discover`, not pytest — there is no
  `[tool.pytest]` section in `pyproject.toml`.

## Git & PR conventions

- Never push directly to `main`; every change lands by pull request from a
  branch.
- **Name the PR after the task it belongs to.** Every task in the Plan A
  schedule has an issue whose title starts with the bracketed task ID. A PR
  for that task carries the same ID in the `Task N.N.N:` prefix the team
  already uses:

  ```
  issue  #112   [2.2.4c] Synthetic Spearman-equivalent validation test case
  PR            Task 2.2.4c: Synthetic Spearman-equivalent validation test case
  ```

  Searching the task ID returns the issue and its PR together either way, and
  the prefix reads naturally in `git log`. Keep the issue's own wording and
  sentence case; if the PR covers only part of the task, keep the prefix and
  describe the part instead. Work with no task behind it (tooling, docs, repo
  chores) uses the scoped form below.
- **A PR covering several tasks lists them, comma-separated:**
  `Tasks 2.3.1, 2.3.2, 2.3.3: Required test gate and reproducibility bundle`.
  Name every issue it closes in the body too — the title states the scope, the
  closing keywords do the linking. Do not reach for a cycle label (`C3:`):
  cycles are a scheduling axis, not a work identifier, and no reader can map
  `C3` to a task without the plan spreadsheet.
- **Non-issue titles are `<type>(<Scope>): <Title Case Summary>`.** The type
  tag is lowercase, the scope sits in parentheses and is capitalized as the
  thing it names, and the summary is in title case with no trailing period.
  An all-lowercase title is not acceptable:

  ```
  good   chore(CI): Run the Gates Only When Their Inputs Change
  bad    ci: run the gates only when their inputs change
  ```

  Title case means every principal word is capitalized; short articles,
  conjunctions and prepositions stay lowercase unless they open or close the
  title (`the`, `of`, `to`, `and`, `in`, `for`). Scope is optional when there
  is no meaningful one — `docs: Describe the Plan A Board`.
- **Task titles stay sentence case** — they mirror the issue's wording, so
  title case does not apply to them. Only the scoped `<type>(<Scope>):` form
  above takes title case.
- Because `main` is squash-only, the PR title becomes the commit subject on
  `main`, and the squash subject is fixed at merge time — renaming the PR
  afterwards does not rewrite `git log`. Get the title right before merging.
- **Link the PR to its issue with a closing keyword in the body**, in the
  Context section: `Closes #112`. One keyword per issue when a branch covers
  several — `Closes #32, closes #35`. GitHub then shows the PR under
  Development on the issue and moves the board card to `Done` on merge.
- **The keyword has to be in the body before the merge.** Closing keywords
  resolve at merge time, so adding `Closes #N` to an already-merged PR does
  nothing — recovering the link then means attaching it by hand from the
  gear beside Development in the issue's sidebar. If no issue applies, say so
  in Context rather than leaving it blank.
  See the README's `Tracking work` section for the board, labels, and
  assignee conventions.
- Squash-merge only — main's ruleset sets `allowed_merge_methods: ["squash"]`
  — and each PR should be one commit (or squash-mergeable into one), so a
  revert is always a single step.
- **Merge a PR only when its base is `main`. If the base is anything else,
  stop, say so, and retarget first.** Stacking PRs for review is fine (a child
  PR based on its parent's branch keeps the diff readable); merging one while
  it is still stacked is not. Check before every merge:

  ```bash
  gh pr view <N> --json baseRefName --jq .baseRefName   # must print: main
  ```

  A stack lands bottom-up, one PR at a time, each into `main`:

  1. Merge the bottom PR (the one already based on `main`).
  2. Retarget the next one: `gh pr edit <N> --base main`.
  3. Merge `origin/main` into its branch and push. The squash gave the
     parent's work a new commit on `main`, so until `main` is merged in, the
     child's diff still shows the parent's changes. A merge commit is enough;
     no force-push.
  4. Wait for both required checks, then squash-merge. Repeat from step 2.

  Nothing else catches this. Main's ruleset and both required checks apply
  only to PRs whose base is `main`, so a PR into any other branch merges with
  no checks, by any merge method, and GitHub shows it as `MERGED` either way.
  If that base branch's own PR has already merged, the content lands on a
  dead branch and never reaches `main`. This happened on 1 Oct: #130 and #143
  merged into `harness/` branches that had already been merged away, both
  showed `MERGED`, and their files were missing from `main` until #155
  restored them six days later.
- **Keeping a branch current: merge `main` into your branch.** Do not rebase
  a PR branch and do not force-push. `main` is squash-only, so branch history
  is discarded at merge time and a rebase buys nothing while risking the
  branch. If `main` has moved and your branch conflicts, run
  `git merge origin/main` on the branch and resolve there.
- Main's ruleset sets `required_approving_review_count: 0`: an approval is
  **not** technically required to merge. The repo's stated convention is
  still to request at least one teammate review and merge only after
  approval — treat that as an honor-system norm: request review for large or
  risky changes, and it's fine to self-merge small, safe ones.
- `.github/CODEOWNERS` auto-requests the whole team on every PR
  automatically — nothing to do here. That file is the roster; don't copy the
  names anywhere else, or the copy will go stale when someone joins.
- Fill out all three sections of the PR template: **Context**, **Changes**,
  **Testing** (state explicitly if testing doesn't apply, and why).
- Force-push and branch deletion are blocked on `main` by the ruleset.
- Branch names follow an observed `<type>/<slug>` convention (`docs/`,
  `chore/`, `harness/`, `prereg/`, `contracts/`, `verify/`, `repro/`, …).
  It isn't CI-enforced, but match it.

## Agent skills

Shared, task-specific procedures live in `.claude/skills/<name>/SKILL.md`.
Claude Code loads them automatically; any other agent should read the
matching `SKILL.md` before doing that task. Current skills:

- `reviewing-code`: review a change for Python, data-science, statistical
  and repo-rule problems.
- `finding-dead-code`: find module code the notebook never reaches.
- `documenting-code`: keep `docs/` (especially `module-reference.md`) in
  step with the code.
- `explaining-code`: explain a change or part of the project, with diagrams.
- `resolving-merge-conflicts`: bring `main` into a conflicting PR branch.
- `fixing-ci-failures`: diagnose and fix a red `abacus-shared-tests` or
  `abacus-csv-quality` check.
- `running-on-vast`: rent, prepare, and run on a Vast GPU VM, fetch the
  outputs, and stop or destroy the box.

The deterministic checks these skills rely on live in `scripts/code_map.py`
(stdlib only, no Docker): `unused`, `docs` and `graph`.

### Before you push

A git pre-push hook enforces this. `scripts/setup.sh` enables it; in an
existing clone run once: `git config core.hooksPath .githooks`. The hook runs
`scripts/pre_push_check.py` (Python 3.12+), which compares each commit being
pushed with `origin/main` (judging the commit itself, not uncommitted files)
and blocks the push, naming the skill to use, when:

| Problem | Skill |
|---|---|
| The notebook changed but its `.py` export didn't, or a top-level `src/abacus_core/*.py` changed but no `data/derived-v5` manifest did (the two causes of most red CI runs) | `fixing-ci-failures` |
| A module this branch adds has no definition named anywhere else (one unused function or class beside used code only warns) | `finding-dead-code` |
| A module or public name this branch adds is missing from `docs/module-reference.md` | `documenting-code` |
| Code changed and this exact tree hasn't been reviewed | `reviewing-code` |

A conflict with `main` only warns (use `resolving-merge-conflicts`): GitHub
refuses to merge a conflicting PR anyway, and you can still push work in
progress. Only what the branch adds can block; older gaps are left to their own PRs.
The review check is an attestation: the `reviewing-code` skill ends with
`python3.12 scripts/pre_push_check.py --mark-reviewed` once no CRITICAL or HIGH
finding is left, and any later commit clears the mark. Run the gate yourself
any time with `python3.12 scripts/pre_push_check.py`. A person in a jam can
skip it for one push with `ABACUS_SKIP_PUSH_GATE=1 git push`, then fix what the
gate reports before review. Agents must not bypass the hook, including with
that variable. Claude Code blocks the usual ways (the skip-hooks flag, including
abbreviations, and pointing `core.hooksPath` elsewhere) through
`.claude/settings.json`; that is a speed bump, not a security boundary. A
renamed module counts as new, so move its docs heading with it.

The gate does not run the tests. Also run `bash scripts/verify-local.sh`, or
say in the PR what you could not run, and put the review summary and anything
left open in the PR's Testing section.

### After review

Read the feedback with `gh pr view <N> --comments` and
`gh api repos/jsogarro/abacus/pulls/<N>/comments` (inline comments). For each
comment, fix it, or reply with the reason you didn't. Then repeat "Before you
push" for the changed code. A red check means following the
`fixing-ci-failures` skill, not rerunning CI.

To add one, create `.claude/skills/<verb-ing-name>/SKILL.md` with `name` and
`description` frontmatter (the description says *when* to use it), list it
here, and open a PR like any other change. `.gitignore` already admits
everything under `.claude/skills/`.

## Things that silently break

- Committing a notebook edit without regenerating its Python export (or
  regenerating it on the host instead of in the pinned image) passes a
  visual diff but fails the CSV gate's notebook/export parity check.
- Editing `src/abacus_core/*.py` invalidates the `code_digest` baked into
  every `data/derived-v5/*.manifest.json`; `materialize --check` and the CSV
  gate then fail. The fix is a fresh `--output-root` materialization, never a
  hand-patched hash.
- Renaming either CI job (`abacus-csv-quality`, `abacus-shared-tests`) breaks
  `main`'s required-status-check rule silently — the PR will look green
  right up until merge is blocked because the expected check never reported.
- Merging a PR whose base is not `main` shows `MERGED` and can land nowhere.
  No check runs and no rule applies off `main`; if the base branch has
  already been merged, the content never reaches `main`. Retarget to `main`
  first — see the stacked-PR rule under Git & PR conventions.
- New files are invisible to git here: `.gitignore` is deny-all (`*` on line
  4) with everything tracked re-admitted by explicit `!/path` negations
  further down. A new file needs its own negation line (and each parent
  directory's, for a nested path) or it will never be staged.

## Accepted limitations

The team reviewed these on 2026-11-19 (validation triage, #224) and chose not
to fix them, or to fix them only if convenient. Don't raise them again in a
review unless the code around them changes.

- **Bundle re-seal** (`tuning/bundle.py:615`). A bundle that is edited and then
  consistently re-sealed is accepted, including by `check-freeze --inputs`.
  Getting there takes a deliberate edit; an honest run never does it.
- **Editable manifest provenance** (`tuning/bundle.py:113`, `:119`, `:165`).
  `load_bundle` doesn't check `code_commit` or `generated_at_utc`.
  `run-validation` checks `code_digest`, the field that matters there.
- **Selection re-seal** (`tuning/freeze_build.py:123`, `:532`;
  `tuning/freeze.py:1406`). A re-sealed selection with a rewritten receipt is
  accepted, and `selection_sha256` isn't checked. The SHA-256 recorded in
  `docs/DECISIONS.md` after the run is the record.
- **Freeze `test_only` flag** (`tuning/oos.py:28-33`; `tuning/freeze.py:1909-1922`).
  A freeze rewritten with `test_only: false` passes `load_authority` and
  `--require-real`. Making the repository tamper-proof is not a goal.
- **Prereg pin skip** (`tuning/cli.py:404-405`; `experiment_contracts.py:432`).
  The check is skipped when `FROZEN_PREREG_HASH` is `None`. The pin is set, so
  the check runs. A re-pin must leave it set.
- **S4 fallback label** (`benchmarks/sarima_baseline.py:325`). S1 is in S4's
  grid, so the label can't fire while a usable fit exists. The code is
  redundant but harmless.
- **Optional tests.** The E12 guard (notebook, the head-fitting fold filter)
  and `run_frozen_matrix`'s default device (`tuning/oos.py:85`) have no
  dedicated test. Both guards are in place and the device default is `cuda`.
  Add a test only if you are touching that code anyway.
