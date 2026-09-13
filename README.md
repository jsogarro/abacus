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

Local pinned environments are the primary execution story; Colab compatibility is retained in the notebook as an optional convenience, not a requirement. A Docker image providing the exact pinned runtime for the notebook and the test suites is being finalized and will be documented here once its in-container checks pass.

Until then, from the repository root with Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-ci.txt
.venv/bin/python -m unittest discover -s notebook/tests
```

Keep credentials and licensed/provider datasets out of Git even in a private repository.
