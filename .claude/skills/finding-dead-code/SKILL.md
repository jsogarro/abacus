---
name: finding-dead-code
description: Use when asked whether module code is actually used by the Abacus notebook, to find unused, dead, or orphaned functions and classes in src/abacus_core or notebook/abacus_*.py, before deleting code, or when a merged task's code never appears in the notebook.
---

# Finding dead code

## Overview

`scripts/code_map.py unused` walks outward from the notebook export and
reports every top-level function and class it never reaches. It is static and
name-based, so every finding is a **lead**: confirm it before acting.

## Steps

1. The analysis reads `notebook/Abacus_Unified_STGNN_FINAL.py`, so the export
   must match the notebook. If you edited the notebook, regenerate the export
   first (AGENTS.md "Build & regenerate").
2. Run it (stdlib only, no Docker; Python 3.12+):
   ```bash
   python3.12 scripts/code_map.py unused          # human-readable
   python3.12 scripts/code_map.py unused --json   # for further processing
   ```
   It prints three sections:
   - **Notebook coverage by module**: definitions reached / total.
   - **Named nowhere else (likely dead)**: no use in src, tests or scripts. `[__all__]` means only the module's export list names it.
   - **Not reached from the notebook**: used somewhere, but not on any path from the notebook. The brackets say where: `src`, `tests`, `scripts`.
3. Confirm each lead you report:
   `git grep -n '<name>'` (this also covers docs and the `.ipynb`). Check for
   dynamic use (`getattr`, string dispatch) near any hit.
4. Classify each confirmed item:

| Finding | Usually means | Action |
|---|---|---|
| Likely dead, private (`_name`) | Leftover | Propose deletion |
| Likely dead, in `__all__` | Public API nobody calls | Ask before deleting; it may be planned work |
| Not reached, used only by `tests` | Task code not yet wired into the notebook, or test-only helper | Check the task's issue: wire it in or note it |
| Not reached, used by `src` gates (`delivery`, `cache_writer`, `materialize`, `provenance`) | CI and data-gate infrastructure, not notebook code | Keep; say so |
| `notebook/abacus_*.py` not reached | Compatibility shim | Check docs/module-reference.md before removing |

## Reporting

Report in this order: the coverage lines for modules below 100%, then each
confirmed finding as `path:line name (classification, evidence)`. State the
exact command and commit you ran it on.

Deletions go in their own PR, never mixed into a feature PR. Do not delete a
public (`__all__`) name or a notebook shim without the user's go-ahead.

## Limits

- Matches by bare name: two definitions with the same name are reached together.
- Only top-level functions and classes; unused methods are not reported.
- Code reached only through `getattr` or string dispatch shows as unreached.
