---
name: documentation
description: Update OCR project documentation under docs/ to match implemented changes, including CLI commands, options, defaults, and examples.
---

# Documentation

Use the reviewed diff or commit range, the affected code, and the current documentation to find user-facing changes. When invoked on its own, use the requested scope. Ask for the scope if it cannot be determined. When dispatched by the orchestrator, execute this role inline and return its result to the parent.

Edit only files under `docs/`. Preserve existing user edits. Update the pages affected by the change and any examples that would now give the wrong result. Leave the documentation unchanged if it already describes the current behavior or the change is internal.

For a CLI change, update [docs/cli.md](../../../docs/cli.md). Check the command registration and option definitions for exact command names, parameter spellings, defaults, and required arguments. Use the relevant command's `--help` if available. Add or correct a usage example when it helps explain the change. Check setup, configuration, and output documentation when the same change affects them. Do not run training or commands that change external state to verify an example.

Return `UPDATED`, `NO_CHANGES`, or `BLOCKED`, with the files changed, a short summary, and the evidence or checks used. If blocked, state what needs clarification.
