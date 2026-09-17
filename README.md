# Abacus — capstone project

Published point-in-time data and the `Project Abacus — Unified macroeconomic and fiscal-revenue forecasting` notebook for the Abacus capstone.

The notebook reads the already-materialized provisional feature CSV into `master_features_df` with pandas and displays its head and tail. It does not materialize data, reconstruct the pipeline, train models, or run forecasts.

## Layout

```text
research/   Predictor literature review (Markdown)
notebook/   Read-only feature-loading notebook and tests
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

### Materialize or check the provisional masters

The existing ALFRED snapshot is an offline input. It contains 2,899 raw
observation/vintage rows; materialization produces a separate 420-origin,
76-column feature frame. The derived files are provisional development data:
scientific qualification is pending and `training_approved` is always false.

From the repository root, use the shared materializer and its strict checker:

```bash
docker build -t abacus .
docker run --rm -v "$PWD":/work -w /work abacus \
    python -m abacus_core.materialize --project-root /work
docker run --rm -v "$PWD":/work -w /work abacus \
    python -m abacus_core.materialize --project-root /work --check
```

The default output is `data/derived/`. Complete current outputs are reused;
stale, partial, or conflicting outputs are rejected without overwrite. To
regenerate under a new identity, pass a new absolute `--output-root`. If Docker
is unavailable, run the same commands only in the pinned Python 3.12.8
environment after installing the repository's locked requirements.

Materialization and full pipeline validation are explicit operations, not notebook
startup work. `--check` reconstructs all 420 origins and can take several minutes;
the notebook only reads the existing CSV. The image supplies the runtime; building
it does not regenerate data. Run the materializer above manually when producing
data, and use `--check` or the verification script below before sharing.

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
shared and notebook test suites, runs the Python export, executes all notebook
cells in a fresh Jupyter kernel, and runs the CSV fixtures and production gate.
CSV checks use a separate virtual environment with the same hash-locked
dependencies as CI.
It stops on the first failure and exits nonzero. Success ends with
`PASS: image, test suites, Python export, notebook execution, and CSV validation.`

The verification mount is read-only. Executed notebook output and temporary
environments stay inside the container and are removed when it exits; no outputs
are saved into the committed notebook. The notebook preview should show
`Rows: 420` and `Columns: 76`; the source snapshot's 2,899 rows remain a raw
history, not a feature frame. These checks cover data loading, not model
training or forecasting.

### Open JupyterLab

After verification, launch the server from the repository root:

```bash
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus \
    python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/work
```

Open the tokenized localhost URL printed in the terminal. Open
`notebook/Abacus_Unified_STGNN_FINAL.ipynb`, confirm its heading is **Project
Abacus — Unified macroeconomic and fiscal-revenue forecasting** and it has six
cells (one markdown cell plus five short code cells), then use **Restart Kernel and
Run All Cells**. The last two cells display `master_features_df.head()` and
`master_features_df.tail()`. This is the complete read-only feature-loading workflow.
Edits are saved through the `/work` mount. No `ABACUS_*` variables are required.
Stop the server with Ctrl+C and confirm shutdown if prompted.

If `docker run ... abacus` starts tests instead of JupyterLab, the local image
likely predates the Dockerfile's server default. Rebuild with the verification
script. Mounting current source files does not update an old image's installed
packages or default command.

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

Keep the notebook limited to reading and displaying the materialized feature CSV.
Clear cell outputs before committing.

Regenerate its Python export after editing:

```bash
docker run --rm -v "$PWD":/work abacus python -m nbconvert --to python notebook/Abacus_Unified_STGNN_FINAL.ipynb
docker run --rm -v "$PWD":/work abacus python notebook/Abacus_Unified_STGNN_FINAL.py
```

`notebook/_snapshot_evidence.py` is an independent evidence-validation helper
required by the shared tests; it does not run the forecasting application.

The CSV quality gate checks notebook/export parity without executing either
file. It imports the checked-in `src/abacus_core` reader to validate snapshots,
derived-master commitments, and evidence commitments. Notebook tests cover the
read-only feature loader; retired forecasting/bootstrap tests are excluded from
the repository.

### Older notebook reports missing explicit roots

`ValueError: Set explicit notebook, code, data and output roots before starting`
comes from the retired forecasting notebook. The current notebook has six cells
and discovers the checkout from its working directory; it needs no `ABACUS_*`
variables. Restarting the kernel alone does not replace old notebook cells.

If you previously fetched PR #5 before its history was squashed, use a fresh
checkout to preserve your existing local work. Run these commands from the parent
directory where you want the new checkout (`abacus-pr5-review` must not exist):

```bash
git clone --branch pr/step-1-2-ingestion https://github.com/jsogarro/abacus.git abacus-pr5-review
cd abacus-pr5-review
docker build -t abacus .
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus
```

Stop the previous Jupyter container first if it occupies port 8888. Preserve any
unsaved work separately, close the old notebook tab, and open
`notebook/Abacus_Unified_STGNN_FINAL.ipynb` from the new server. Confirm that its
heading is **Project Abacus — Unified macroeconomic and fiscal-revenue forecasting**
and it has six cells, then restart
the kernel and run all cells. Seeing the old bootstrap error again means old
code is still being executed; check the checkout mounted at `/work`.

Check the notebook independently of the legacy delivery tests:

```bash
docker run --rm -v "$PWD":/work abacus python -m unittest discover -s notebook/tests -p test_starter_notebook.py
```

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
