---
name: documenting-code
description: Use when adding or changing a Python module or public function in Abacus, when asked to document how the project or a module works, when docs/module-reference.md or docs/architecture.md is out of date, or before pushing a change that adds public names.
---

# Documenting code

## Overview

Project docs live in `docs/`. Update the existing file that owns the topic;
add a new file only when nothing owns it. Every statement must be checkable
against the source.

| Topic | File |
|---|---|
| One module: purpose, public API, invariants, tests | `docs/module-reference.md` |
| How modules fit together, data and model flow | `docs/architecture.md` |
| Data inputs, schemas, contracts | `docs/data-contracts.md`, `docs/data-pipeline.md` |
| Setup and workflow | `docs/development.md` |
| A decision and its reason | `docs/DECISIONS.md` |
| Index of the docs | `docs/README.md` |

Never edit `docs/preregistration.FROZEN.md`. Change `docs/preregistration.md`
only through the amendment process it describes.

## Steps

1. Find the gaps (stdlib only, no Docker; Python 3.12+):
   ```bash
   python3.12 scripts/code_map.py docs
   ```
   It lists modules with no `## <path>` section in `docs/module-reference.md`
   and public names (from `__all__`, or no leading underscore) that their
   section never mentions.
2. For each new or changed module, write or update its section in
   `docs/module-reference.md` in the file's existing format:
   - `## src/abacus_core/<module>.py` (escape underscores as `\_` in the heading, as the file does)
   - A short paragraph on what the module is for and what it deliberately doesn't do
   - **Public API**: signatures copied from the source, one line on each
   - **Invariants**: non-obvious guarantees, each with a `path:line` citation
   - **Tests**: the test files that import the module, found with `git grep -ln '<module>' tests notebook/tests`
   Keep the module count in the file's opening paragraph accurate.
3. If the change alters how modules connect, update `docs/architecture.md`.
   Generate the import diagram rather than drawing it:
   `python3.12 scripts/code_map.py graph --only <package>`
4. Docstrings: a new public function gets one describing what it returns and
   what it rejects, in the style of its neighbors.
5. Re-run `python3.12 scripts/code_map.py docs`; your modules must be gone from
   the output. Check that every `path:line` you cited points at the claimed code.
6. A new file in `docs/` needs a `!/docs/<file>` line in `.gitignore`, or git
   never sees it.

## Style

Plain, direct sentences. Explain why, not only what. No marketing words, no
restating the code line by line. Use a Mermaid diagram where a reader would
otherwise have to hold more than three steps in their head (see the
`explaining-code` skill).
