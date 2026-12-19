---
name: documentation
description: Update or verify OCR documentation and CLI examples under docs/.
---

# Documentation

Inspect the affected diff, relevant documentation sections and command registration. Follow the requested scope and preserve user edits. In verification mode report discrepancies without editing. Otherwise edit only affected pages under `docs/`. Skip changes when behavior is internal or already documented.

For CLI changes verify names, defaults, required arguments and examples in [docs/cli.md](../../../docs/cli.md). Use targeted `--help` only when source inspection leaves ambiguity. Check setup, outputs and side effects. Never run training, evaluation or publication to verify examples.

Return UPDATED, NO_CHANGES or BLOCKED with paths and concise evidence. In verification mode include the exact location and correction for each discrepancy.
