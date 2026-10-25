---
name: explaining-code
description: Use when asked to explain an Abacus change, pull request, commit, branch, module, or part of the pipeline or model; when someone asks "how does X work", "what does this PR do", or "walk me through"; or when a diagram would help someone follow the code.
---

# Explaining code

## Overview

Explain from the code, not from memory: every claim cites `path:line`. Lead
with a short summary and a diagram, then go deeper only where asked. Diagrams
are Mermaid, which renders in GitHub PRs, issues and Markdown files.

## Steps

1. **Collect the subject.**
   - A PR: `gh pr view <N> --json title,body,files` and `gh pr diff <N>`
   - A branch or range: `git diff origin/main...HEAD` (or `<a>..<b>`)
   - A module or area: read it plus `docs/module-reference.md` and `docs/architecture.md`
2. **Generate the structure diagram.** Don't draw import relationships by hand:
   ```bash
   python3.12 scripts/code_map.py graph --only abacus_core.model --changed origin/main
   python3.12 scripts/code_map.py --root <other checkout> graph --only abacus_core.benchmarks.sarima_baseline
   ```
   `--only` takes a package or a single module and keeps the graph readable;
   without it the whole repo prints over 100 lines. `--root` (another checkout
   or worktree) goes before the subcommand. The graph shows only imports
   between Abacus modules and the notebook; add test or third-party edges by
   hand, drawn dashed, if they matter.
3. **Hand-draw only what the code map can't show**, and only after reading
   the code that proves it:
   - Data flow through a function or pipeline: `flowchart TD`, one node per real step, labeled with the function name
   - Call order across modules or the notebook: `sequenceDiagram`
   - Fold, vintage or horizon timing: `gantt` or a small table

   Keep each diagram under about 15 nodes. Split it rather than shrink the text.
4. **Write the explanation** in this order:
   1. **Summary**: 2–4 sentences on what it does or what changed, and why
   2. **Diagram**: from step 2 or 3
   3. **Walkthrough**: one short section per area, each with `path:line` citations
   4. **What changes for others**: behavior, artifacts (manifests, notebook export), tests, docs
   5. **Risks or open questions**: only ones you can point to in the code

   For a change, show before/after when behavior differs.
5. **Check before sending:** every cited line says what you claim, and every
   Mermaid block parses. Paste it into a GitHub comment preview or
   https://mermaid.live if unsure.

## Where it goes

Answer in chat unless asked otherwise. To post it on a PR:
`gh pr comment <N> --body-file <file>`; ask first, since it is visible to the
team. For lasting explanations, use the `documenting-code` skill instead.
