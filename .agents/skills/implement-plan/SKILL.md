---
name: implement-plan
description: Implement an approved OCR plan from a path, including tests, scripts, documentation, validation and risk-based review.
---

# Implement a plan

The parent owns delivery. Ask for a readable plan only when missing. Preserve user edits. Exclude protected paths by default. Keep operator experiments, training, calibration, benchmark runs and publication outside implementation.

From the repository root, use `rtk python3 .agents/skills/orchestrator/scripts/workflow.py` for each operation. Start with `start --plan PATH`. Use `--mode reviewed` for independent review or high risk and `--mode delegated` only for explicit orchestration. Otherwise accept the suggested mode. Pass `--thread ID` when the host exposes the parent thread ID.

Continue through every returned next action in this turn. Append `--id ID` after each operation. Read [recovery details](../orchestrator/references/actions.md) only for interruptions or failures.

1. Read the plan invariants and current phase. Use `.workflow/ID/manifest.json` for targets. In direct and reviewed modes, implement the phase yourself. In delegated mode use [orchestrator](../orchestrator/SKILL.md).
2. Inspect relevant symbols and tests. Update contracts when defaults change. Format edits. Use targeted checks for debugging. Verify each task, then run `complete-phase --phase N --evidence 'item IDs and file:line evidence'`. Use `--already-satisfied` only for verified existing behavior.
3. Run `validate`. For `run_review` use the independent [code review](../code-review/SKILL.md) with the plan, baseline, current validation and scope. Import its output with `review --report FILE`.
4. Run `finalize` when eligible. Report outcome, changes, checks, exclusions and cost briefly. Link artifacts. State missing evidence.

A worker exit requires immediate parent action. Never end after preflight or a delegation failure.
