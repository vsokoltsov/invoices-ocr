---
name: validation
description: Run deterministic OCR checks and return compact validation evidence.
---

# Validate

From the repository root use `rtk python3 .agents/skills/orchestrator/scripts/validate.py --mode final --compact`. For active plans use `workflow.py validate --id ID` instead.

For plan debugging, use `workflow.py scoped --id ID` to select the plan's explicit tests. Use `--mode scoped --files PATH ... --tests TEST ...` for focused debugging. Explicit test paths take precedence over inferred names. Supply `--workflow-dir .workflow/ID --workflow-id ID` to retain logs. Use `--reuse` for identical inputs and environment. Force a fresh run after external dependency changes.

Read failure excerpts first. Report `NO_CHECKS` separately. Preserve exit codes and user files. Do not repeat a current passing gate.
