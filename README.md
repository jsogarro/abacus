# Abacus — capstone project

Research on exogenous predictors for retailer revenue and inflation/CPI, and a release-aware forecasting notebook.

**Working research deliverables, not final empirical findings.** The notebook retains `FINAL` in its historical filename but is explicitly not the final validated notebook. Synthetic runs demonstrate software behavior only. Real provider inputs, qualified vintage/availability snapshots, completed real-data reruns and evaluation review remain prerequisites for reportable forecasting claims. See the notebook's opening disclaimer and run guide for the detailed data gaps.

## Layout

Directories arrive incrementally by pull request; this is the target shape.

```text
research/   Predictor literature review (Markdown)
notebook/   Notebook, generated Python export, builder and tests
src/        Typed shared package (contracts, temporal rules, storage, provenance)
config/     Declared data-source registry and target-policy configuration
data/       Versioned CSV data store and its data dictionary
ci/         Offline CSV quality gate and its tests
```

This repository is a curated subset of the working project. Development tooling, drafts, provider caches, environments and Word exports stay out of Git; Markdown is the repository deliverable for documents.

## Running the project

Docker is the preferred way to run the project: everyone gets the same pinned Python 3.12 runtime regardless of laptop setup. Colab compatibility is retained in the notebook as an optional convenience, not a requirement.

If you do not have Docker yet, install [Docker Desktop](https://www.docker.com/products/docker-desktop/) ([Mac](https://docs.docker.com/desktop/setup/install/mac-install/) | [Windows](https://docs.docker.com/desktop/setup/install/windows-install/) | [Linux](https://docs.docker.com/desktop/setup/install/linux/)) and start it; `docker version` in a terminal confirms it is running.

### One-command setup

From the repository root, run:

```bash
bash scripts/setup.sh
```

Prerequisites are Bash, Git, and a running Docker daemon.

The script checks Git and Docker, verifies the checkout belongs to `jsogarro/abacus`, builds the `abacus` image, and runs its default test command. Reruns are safe: it reuses the current checkout. Run from outside a checkout, it clones the repository into `./abacus` (or a path given as the first argument) before building; a conflicting non-Git path or another Git repository at that target fails with an actionable error. The script does not install software or start Docker. This repository is private, so fetching the script over a raw URL is not an option — run it from your checkout.

Build the environment image once from the repository root, then run commands with the repository mounted:

```bash
docker build -t abacus .                              # a few minutes, about 2.2 GB
docker run --rm -v "$PWD":/work abacus                # notebook test suite (default command)
docker run --rm -v "$PWD":/work abacus python notebook/Abacus_Unified_STGNN_FINAL.py
docker run --rm -it -p 127.0.0.1:8888:8888 -v "$PWD":/work abacus python -m jupyterlab --ip=0.0.0.0 --port=8888 --no-browser --ServerApp.root_dir=/work
```

The image holds the pinned dependencies, including JupyterLab, but not the code. Your checkout is mounted at `/work` at run time, so edits take effect without rebuilding; rebuild only when the pins change. The commands that use `notebook/` work once that directory lands in a later pull request. Until then the image is the environment alone. For JupyterLab, open the tokenized `http://127.0.0.1:8888/lab` URL printed in the terminal. The image covers the notebook and its Python script export, not the dashboard.

The script reads real provider data and expects `FRED_API_KEY` and `SEC_USER_AGENT` in the environment; pass them through with `-e FRED_API_KEY -e SEC_USER_AGENT`. The test suite needs no credentials and no network.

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
