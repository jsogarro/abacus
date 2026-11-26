# Documentation index

Start with [architecture.md](architecture.md) for how the repository fits
together, then go deeper on whichever part you're changing.

## Explanation and reference (this batch)

- **[architecture.md](architecture.md)**: system overview: the five layers
  of `src/abacus_core`, the notebook's relationship to it, config as the
  single source of declared scope, and a data-flow diagram from ALFRED
  acquisition through CSV publication to the notebook and the CI gate.
- **[module-reference.md](module-reference.md)**: per-module reference for
  all 22 Python modules in `src/abacus_core/` and all ten
  `notebook/abacus_*.py` modules: purpose, public API with signatures,
  invariants, and which test file actually covers it.
- **[data-contracts.md](data-contracts.md)**: the four `config/*.json`
  contracts, the manifest field reference, the 33-channel source inventory
  and its exclusion rules, what `ci/check_csv_quality.py` enforces, and what
  the `source-preview-v5-monthly-native-level-v1` policy ID means.
- **[development.md](development.md)**: how-to: environment setup with
  `scripts/setup.sh`, the Docker image, running tests with
  `scripts/verify-local.sh`, typing configuration, the two CI workflows, and
  contribution conventions.
- **[proposals.md](proposals.md)**: non-binding proposals for the team to
  discuss: options for raising the power of the Arm 1 Granger screen, and a
  plain-language explainer of the ST-GNN and how this study uses it. Changes
  nothing pre-registered.

- **[vast.md](vast.md)**: what Vast.ai is, how its billing works, why
  stopping a box gives its GPU away, and how the team rents and runs the
  GPU box.

## Existing documentation

- **[data-pipeline.md](data-pipeline.md)**: how a number gets from the
  provider into a versioned CSV: the vintage-aware acquisition-to-publication
  flow, the three canonical identity hashes, and the design assumptions
  behind them (why there is no fallback, what "known_at" means, why
  present isn't the same as qualified). Read this first if you want the
  economic reasoning rather than the code structure.
- **[preregistration.md](preregistration.md)**: the locked master blueprint
  for the forecasting study (target definition, model design, evaluation
  protocol) declared ahead of seeing the data.
- **[preregistration.FROZEN.md](preregistration.FROZEN.md)**: the
  append-only freeze ledger for `preregistration.md`: exact byte snapshots of
  each frozen version, kept verbatim forever so a result can be checked
  against what was declared before the data was seen. **Never edit this
  file.**
- **[vscode-setup.md](vscode-setup.md)**: VS Code installation and the
  recommended extensions for working with the notebook; also summarized in
  [development.md](development.md#editor-setup).

## Root-level references

- **[../README.md](../README.md)**: repository overview, current data
  delivery, and the one-command setup/verification walkthrough.
- **[../data/README.md](../data/README.md)**: the data dictionary: file
  layout under `data/`, CSV column contracts, and the offline CSV quality
  checks, at a level of detail below `data-contracts.md`'s summary.
