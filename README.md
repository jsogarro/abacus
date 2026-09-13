# Abacus — capstone project

Published point-in-time data and a data-loading starter notebook for the Abacus capstone.

The starter notebook loads the published observation CSV. It does not transform data, train models, or run forecasts.

## Layout

```text
research/   Predictor literature review (Markdown)
notebook/   Data-loading starter notebook and tests
src/        Typed shared package (contracts, temporal rules, storage, provenance)
config/     Declared data-source registry and target-policy configuration
data/       Versioned CSV snapshots and the data dictionary
ci/         Offline CSV quality gate and its tests
tests/      Shared package test suite
docs/       Pipeline documentation and editor setup
```

Start with [docs/data-pipeline.md](docs/data-pipeline.md) for how data moves from the provider into the versioned CSV files, and which assumptions the design rests on.

This repository is a curated subset of the working project. Development tooling, drafts, provider caches, environments and Word exports stay out of Git; Markdown is the repository deliverable for documents.

## Running the project

Docker is the preferred way to run the project: everyone gets the same pinned Python 3.12 runtime regardless of laptop setup.

If you do not have Docker yet, install [Docker Desktop](https://www.docker.com/products/docker-desktop/) ([Mac](https://docs.docker.com/desktop/setup/install/mac-install/) | [Windows](https://docs.docker.com/desktop/setup/install/windows-install/) | [Linux](https://docs.docker.com/desktop/setup/install/linux/)) and start it; `docker version` in a terminal confirms it is running.

Build the environment image once from the repository root, then run commands with the repository mounted:

```bash
docker build -t abacus .                              # rebuild to install JupyterLab
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus
docker run --rm -v "$PWD":/work -w /work abacus python -m unittest discover -s tests/shared
docker run --rm -v "$PWD":/work -w /work -e ABACUS_REQUIRE_BASELINES=1 abacus \
    python -m unittest discover -s notebook/tests
```

The image holds the pinned dependencies, not the code. Your checkout is mounted at `/work` at run time, so edits take effect without rebuilding; rebuild only when the pins change. Open the tokenized localhost URL printed by JupyterLab, then open `notebook/Abacus_Unified_STGNN_FINAL.ipynb` and run its four cells. No `ABACUS_*` variables are required.

Continuous integration runs these same commands inside this same image, so a green run locally and a green run on a pull request mean the same thing.

The starter reads the committed local snapshot without credentials or network access.

### Editing the notebook

Edit `notebook/Abacus_Unified_STGNN_FINAL.ipynb` directly; the notebook owns its cells. VS Code is the recommended editor, and [docs/vscode-setup.md](docs/vscode-setup.md) covers the extensions.

Keep the notebook limited to loading and displaying the published CSV. Clear cell outputs before committing.

Without Docker, the same pins on a local Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ci.txt -r requirements-typing.lock
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s notebook/tests
```

Keep credentials and licensed/provider datasets out of Git even in a private repository.

## Contributing

Changes arrive by pull request from a branch, never by direct pushes to `main`. Every pull request follows the template: the context behind the change, what changed, and how it was tested. Ask at least one teammate for a review and merge only after an approval.

Each pull request lands as a single commit. Either keep the branch to one commit, or choose "Squash and merge" so the branch collapses into one commit on `main`. That keeps the history one readable entry per change, which makes a revert a single step.
