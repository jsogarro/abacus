# Abacus

Abacus originated as a Fall 2026 capstone project in the Harvard Extension School master's program in Data Science and Artificial Intelligence.

This repository contains the current point-in-time source-preview publication
and the `Project Abacus — Unified macroeconomic and fiscal-revenue forecasting`
notebook. The notebook reads a materialized CSV with pandas and previews it; it
does not acquire data, rebuild the pipeline, train a model, or run forecasts.

## Current data delivery

The active publication is the provisional source-level preview:

```text
data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv
data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.manifest.json
data/derived-v5/master_events.csv
data/derived-v5/master_events.manifest.json
```

Its policy ID is `source-preview-v5-monthly-native-level-v1`. The policy
requests ALFRED observations from 1990-01-01 through 2025-12-31 and places
available values on 432 month-end origins from 1990-01-31 through 2025-12-31.
Every selected source contributes its native level with source, units,
adjustment, period, vintage, age, missingness, and coverage fields.

The 33 source channels are a preview inventory, not a model-node count:

- 29 retained Part C channels;
- `CPIAUCNS` NSA CPI index-level history; and
- `CPILFENS`, `CPIUFDNS`, and `CPIENGNS` as the three Route A inputs.

TCU and PI are mechanically excluded under the supplied document's NSA rule.
The preview does not activate target transformations, forecast labels, training,
or inference. `training_approved` and `inference_approved` remain false, and
source qualification remains pending. A requested 1990–2025 window does not
guarantee complete vintage coverage; the feature manifest and notebook report
missing rows per channel.

The older two-series artifacts under `data/derived/` are retained unchanged for
historical compatibility and are not the active notebook input. Their old
configuration and evidence are retained under `resources/history/dm1-v1/`.

## Layout

```text
research/   Predictor literature review (Markdown)
notebook/   Read-only feature-loading notebook and tests
src/        Typed shared package (contracts, temporal rules, storage, provenance)
config/     Declared source registry, source contract, and preview policy
data/       Versioned snapshots, active derived-v5 artifacts, and data dictionary
ci/         Offline CSV quality gate and its tests
tests/      Shared package test suite
docs/       Pipeline documentation and editor setup
```

Start with [docs/data-pipeline.md](docs/data-pipeline.md) for the implemented
flow and [data/README.md](data/README.md) for the CSV and manifest schema.
See [docs/technical-specification.md](docs/technical-specification.md) for what
the project targets, grounded in the pre-registration and the locked proposal.

This repository is a curated subset of the working project. Development tooling, drafts, provider caches, environments and Word exports stay out of Git; Markdown is the repository deliverable for documents.

## Running the project

### One-command setup

From the repository root, run:

```bash
bash scripts/setup.sh
```

Prerequisites are Bash, Git, and a running Docker daemon.

The script checks Git and Docker, verifies the checkout belongs to `jsogarro/abacus`, builds the `abacus` image, and runs its default test command. Reruns are safe: it reuses the current checkout. Run from outside a checkout, it clones the repository into `./abacus` (or a path given as the first argument) before building; a conflicting non-Git path or another Git repository at that target fails with an actionable error. The script does not install software or start Docker. This repository is private, so fetching the script over a raw URL is not an option. Run it from your checkout.

Docker is the preferred way to run the project: everyone gets the same pinned Python 3.12 runtime regardless of laptop setup.

If you do not have Docker yet, install [Docker Desktop](https://www.docker.com/products/docker-desktop/) ([Mac](https://docs.docker.com/desktop/setup/install/mac-install/) | [Windows](https://docs.docker.com/desktop/setup/install/windows-install/) | [Linux](https://docs.docker.com/desktop/setup/install/linux/)) and start it; `docker version` in a terminal confirms it is running.

### Materialize or check the active publication

Acquisition and source-snapshot publication happen before offline
materialization. Materialization consumes the selected snapshot and writes a
coherent event/features pair. Use the pinned image and an explicit output root:

```bash
docker build -t abacus-v5-contract-check .
docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work \
    abacus-v5-contract-check \
    python -m abacus_core.materialize --project-root /work \
    --output-root /work/data/derived-v5
```

Check an existing publication without changing the checkout:

```bash
docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" -w /work \
    abacus-v5-contract-check \
    python -m abacus_core.materialize --project-root /work \
    --output-root /work/data/derived-v5 --check
```

The checker validates the sidecars, source/resource identities, and direct
offline reconstruction. It rejects stale, partial, or conflicting outputs;
the active output must not be repaired by hand. The old `data/derived/` pair is
checked independently as historical compatibility data.

### Verify the build locally

From the repository root, run:

```bash
bash scripts/verify-local.sh
```

Requires Bash, a running Docker daemon, and internet access for the image build
and hash-locked CSV dependencies. Allow roughly 5–15 minutes for a first build;
cached builds are faster. The script locates the checkout from its own path, so
it can also be invoked by absolute path from another directory.

The script rebuilds `abacus`, checks the materialized feature identity, runs the
shared, notebook, and tooling unittest suites through the required-suite runner, typechecks
the shared package and required-suite runner with mypy, runs the Python export, executes all notebook cells
in a fresh Jupyter kernel, and runs the CSV fixtures and production gate. Each
suite must discover and pass at least one test; skips and expected failures fail
the runner. It prints a machine-readable JSON summary. CSV checks use a separate
virtual environment with the same hash-locked dependencies as CI.
Mypy runs even if a required suite fails; either failure stops subsequent checks
and exits nonzero. Other checks stop on the first failure. Success ends with
`PASS: image, test suites, Python export, notebook execution, and CSV validation.`

The verification mount is read-only. Executed notebook output and temporary
environments stay inside the container and are removed when it exits; no outputs
are saved into the committed notebook. The active preview has 432 origin rows
and 464 columns: two identity columns plus 14 fields for each of the 33 native
level channels. These checks cover data loading, not model training or
forecasting.

### Open JupyterLab

After verification, launch the server from the repository root:

```bash
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus-v5-contract-check \
    python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/work
```

Open the tokenized localhost URL printed in the terminal. Open
`notebook/Abacus_Unified_STGNN_FINAL.ipynb`, confirm its heading is **Project
Abacus — Unified macroeconomic and fiscal-revenue forecasting** and it has 11
cells, then use **Restart Kernel and Run All Cells**. The head and tail cells
preview `master_features_df`; the later cells show the native NSA CPI diagnostic
and plot. This is the complete read-only feature-loading workflow.
Edits are saved through the `/work` mount. No `ABACUS_*` variables are required.
Stop the server with Ctrl+C and confirm shutdown if prompted.

If the container starts a command other than JupyterLab, rebuild the pinned image
and confirm the command being run. Mounting current source files does not update
an old image's installed packages or default command.

The nbconvert warning `IPython is needed to transform IPython syntax to pure
Python` is harmless here: the cells contain ordinary Python, without IPython
magics or shell commands. It can appear in the intentionally minimal CSV
environment. The main image must include IPython, ipykernel, and JupyterLab;
the verification script checks these imports and executes a real kernel. Do not
ignore this warning if you later add IPython-specific syntax.

The notebook reads only the committed feature CSV, without credentials, network
access, manifest validation, or source-history replay. Use the explicit checks
above when provenance validation is needed; displaying the CSV is not a validation result.

### Editing the notebook

Edit `notebook/Abacus_Unified_STGNN_FINAL.ipynb` directly; the notebook owns its cells. VS Code is the recommended editor, and [docs/vscode-setup.md](docs/vscode-setup.md) covers the extensions.

Keep the notebook limited to reading and displaying the active materialized
feature CSV. Clear cell outputs and execution counts before committing.

Regenerate its Python export after editing:

```bash
docker run --rm --mount "type=bind,source=$PWD,target=/work" -w /work \
    abacus-v5-contract-check python -m nbconvert --to python notebook/Abacus_Unified_STGNN_FINAL.ipynb
docker run --rm --mount "type=bind,source=$PWD,target=/work,readonly" -w /work \
    abacus-v5-contract-check python notebook/Abacus_Unified_STGNN_FINAL.py
```

### Run the notebook on a GPU

The team rents a Vast GPU VM through `scripts/vast/`. New to Vast? Read
[docs/vast.md](docs/vast.md) first. See
[docs/development.md](docs/development.md#vast-gpu-vm) for renting, setup,
costs, and teardown. The recommended workflow keeps VS Code on your own
computer and runs the cells on the VM:

1. On the VM, start Jupyter in the pinned GPU runtime:
   `python3 scripts/vast/serve_notebook.py --root "$HOME/abacus" --port 8888`
   and copy the `http://127.0.0.1:8888/lab?token=...` URL it prints.
2. On your computer, open the tunnel:
   `ssh -i ~/.ssh/abacus_vast_ed25519 -p <port> -N -L 127.0.0.1:8888:127.0.0.1:8888 <user>@<host>`.
3. In VS Code, open the notebook, choose **Select Kernel → Existing Jupyter
   Server**, and paste the URL.

The notebook file stays local and is committed as usual. The kernel imports
`src/abacus_core` and `notebook/*.py` from the VM's pinned commit, not your
local edits: to run a module change on the GPU, commit and push it, then
restage it on the VM. A headless timed run is
`serve_notebook.py --execute <run-name>`.

`notebook/_snapshot_evidence.py` is an independent evidence-validation helper
required by the shared tests; it does not run the forecasting application.

The CSV quality gate checks notebook/export parity without executing either
file. It imports the checked-in `src/abacus_core` reader to validate snapshots,
derived-master commitments, and evidence commitments. Notebook tests cover the
read-only feature loader; forecasting/bootstrap code is outside this delivery.

## Contributing

Changes arrive by pull request from a branch, never by direct pushes to `main`. Every pull request follows the template: the context behind the change, what changed, and how it was tested. Ask at least one teammate for a review and merge only after an approval.

Each pull request lands as a single commit. Either keep the branch to one commit, or choose "Squash and merge" so the branch collapses into one commit on `main`. That keeps the history one readable entry per change, which makes a revert a single step.

## Agent skills and the pre-push check

We keep a small set of written procedures for AI coding agents in
`.claude/skills/`, one folder per skill. Claude Code picks them up on its own
when a request matches a skill's description, and you can also call one by
name, for example `/reviewing-code`. Cursor also loads skills from
`.claude/skills/`. Codex and other agents don't, but [AGENTS.md](AGENTS.md)
lists every skill and tells agents to read the matching `SKILL.md`. A person
can follow a skill by hand too; each one is a short checklist with the exact
commands.

### Set up once

The skills load as soon as you pull, but their commands call tools that have
to be on your machine. Without them a skill still shows up in Claude Code; its
commands just fail when it runs them.

| Tool | Used for | Install (macOS / Windows / Linux) | Check |
|---|---|---|---|
| Python 3.12 or newer | The pre-push check and `scripts/code_map.py`. macOS's built-in `python3` is 3.9, which is too old | `brew install python@3.12` / `winget install Python.Python.3.12` / your package manager or [python.org](https://www.python.org/downloads/) | `python3.12 --version` |
| GitHub CLI (`gh`), logged in | Reading PRs, diffs, CI logs and review comments | `brew install gh` / `winget install GitHub.cli` / [cli.github.com](https://cli.github.com/), then `gh auth login` | `gh auth status` |
| git 2.38 or newer | The pre-push check's conflict test (`git merge-tree --write-tree`) | `brew install git` / [git-scm.com](https://git-scm.com/downloads) / your package manager | `git --version` |
| Docker | Already needed for this repo; the skills use it to regenerate the notebook export and manifests and to run the tests | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | `docker info` |

Then turn on the pre-push check in your clone. Git doesn't let a repository
switch on its own hooks, so everyone does this once (`scripts/setup.sh` does
it for new clones):

```bash
git config core.hooksPath .githooks
```

The hook is a bash script, so on Windows run git from Git Bash. It hasn't
been tested on Windows yet.

| Skill | Use it when | What it does |
|---|---|---|
| `reviewing-code` | Reviewing a pull request, or your own branch before pushing | Runs mypy, the test suites and the code map checks, then reads the change against a checklist for forecast leakage, vintages, statistics, Python and the repo's rules. Findings come back ranked CRITICAL to LOW with a file and line for each. |
| `finding-dead-code` | Asking whether module code is used by the notebook, or before deleting code | Lists every function and class the notebook never reaches, says where else each one is still named, and sorts them into delete, wire in, or keep. |
| `documenting-code` | Adding or changing a module or public function | Finds modules and public names missing from `docs/module-reference.md` and writes their sections in that file's format, with line citations. |
| `explaining-code` | Someone asks what a PR does or how part of the pipeline works | Writes a short summary, a Mermaid diagram generated from the imports, and a walkthrough where every claim points at a line of code. |
| `resolving-merge-conflicts` | A PR shows conflicts or is behind `main` | Merges `main` into the branch (no rebase, no force push) and resolves each file by type: source by hand, the notebook export and data manifests by regenerating them. |
| `fixing-ci-failures` | `abacus-shared-tests` or `abacus-csv-quality` goes red | Matches the log against the failures this repo has actually had, reproduces the failing step locally, and fixes the cause before pushing once. |

Several skills share one script, `scripts/code_map.py`. It only reads files,
needs nothing beyond Python 3.12, and prints the same output for the same
code:

```bash
python3.12 scripts/code_map.py unused                     # what the notebook never reaches
python3.12 scripts/code_map.py docs                       # what docs/module-reference.md is missing
python3.12 scripts/code_map.py graph --only abacus_core.model --changed origin/main   # Mermaid import graph
```

### The pre-push check

Skills only help if someone runs them, so a git hook checks the mechanical
parts before anything leaves your machine. It's off until you run the
`git config` command in "Set up once" above.

On every `git push`, the hook compares each commit you're pushing with
`origin/main` and stops the push if something is off. The message names the
skill that fixes it.

```mermaid
flowchart TD
    push["git push"] --> hook[".githooks/pre-push runs scripts/pre_push_check.py on each pushed commit"]
    hook --> c1["Conflicts with main? (warns, does not block)<br/>fix: resolving-merge-conflicts"]
    hook --> c2["Notebook export or data manifests stale?<br/>fix: fixing-ci-failures"]
    hook --> c3["New module that nothing uses?<br/>fix: finding-dead-code"]
    hook --> c4["New module or name missing from the docs?<br/>fix: documenting-code"]
    hook --> c5["Code changed but not marked reviewed?<br/>fix: reviewing-code"]
    c1 & c2 & c3 & c4 & c5 --> verdict{"Any problems?"}
    verdict -- yes --> stop["Push stopped. The message lists every problem and its skill"]
    verdict -- no --> ok["Push goes through, then CI runs"]
```

Every check runs on every push, so one message shows everything that needs
fixing.

Only problems your branch introduces can block you. A gap that was already on
`main` in a file you happen to touch is left for its own pull request. Dead
code blocks only when a whole new module is unused; a single unused function
or class beside used code is a warning.

In a jam, `ABACUS_SKIP_PUSH_GATE=1 git push` skips the check for that one push.
Run `python3.12 scripts/pre_push_check.py` and fix what it reports before
asking for review. Agents may not use it.

The review check works on trust. When the `reviewing-code` skill finishes with
nothing CRITICAL or HIGH left, it records the review with
`python3.12 scripts/pre_push_check.py --mark-reviewed`. The mark covers that
exact version of the code, so any new commit needs another look. You can run
the check yourself at any time with `python3.12 scripts/pre_push_check.py`.

The hook doesn't run the tests, so `bash scripts/verify-local.sh` is still on
you. It also lives on your machine, which means the required CI checks on
`main` remain the real gate. Claude Code is set up (`.claude/settings.json`) to
refuse the usual ways of skipping the hook; that slows a careless agent down
but won't stop a determined one.

A typical change goes like this:

```mermaid
flowchart LR
    write["Write the change"] --> review["reviewing-code, fix CRITICAL and HIGH"]
    review --> docs["documenting-code if you added modules or public names"]
    docs --> mark["--mark-reviewed"]
    mark --> push["git push, checked by the hook"]
    push --> ci["CI: abacus-shared-tests and abacus-csv-quality"]
    ci -- red --> fix["fixing-ci-failures"]
    fix --> review
    ci -- green --> feedback["Answer review comments, then merge"]
```

To add a skill, create `.claude/skills/<verb-ing-name>/SKILL.md` with a `name`
and a `description` that says when to use it, list it in AGENTS.md, and open a
pull request like any other change.

## Tracking work

Every task in the Plan A schedule has an issue in this repository, and all of
them sit on the [Project Abacus — Plan A (V1)][board] board. Issue titles begin
with the task ID from the plan, so searching `1.1.4` finds the issue for that
row. The body carries the phase, step, version gate, scope tier, owner,
reviewer, cycle, both due dates, what the task is blocked by, and the notes
recorded against it.

The board has five columns. `Planned` holds work not yet started, `In progress`
and `In review` track active work, `Done` is finished, and `Deferred` holds the
V2 to V5 rows the plan marks "Not in this plan" so they stay filed without
crowding the queue. Drag a card when the work moves.

Issues are assigned from the Owner column in the plan. Labels let you filter
without opening the board: `owner:bonnie` and the other `owner:` labels,
`phase:2` through `phase:7`, `gate:V1` for the version gate, and
`critical-path` for the 74 tasks on it.

### Linking a pull request to its issue

Add a closing keyword to the pull request description before the branch merges:

```text
Closes #38
```

One keyword per issue if a branch covers several, as in `Closes #32, closes
#35`. GitHub then shows the pull request under Development on the issue and
closes that issue when the branch merges, which moves the card to `Done`.

Closing keywords are resolved at merge time, so adding one to a pull request
that has already merged does nothing. To connect work after the fact, open the
issue, use the gear beside Development in the right sidebar, and link the pull
request by number.

[board]: https://github.com/users/jsogarro/projects/1

## Documentation

[docs/README.md](docs/README.md) indexes the full documentation set: system
architecture, a per-module code reference, the data contracts, and a
development how-to, alongside the existing pipeline and pre-registration
docs.
