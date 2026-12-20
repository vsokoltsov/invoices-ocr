---
name: implement-plan
description: Implement an approved OCR plan with persistent item progress, validation and risk-based review.
---

# Implement a plan

The parent owns delivery. Preserve user edits. Exclude protected paths by default. Keep operator experiments, training, calibration, benchmark runs and publication out of scope.

Use `rtk python3 .agents/skills/orchestrator/scripts/workflow.py` from the repository root. Run `start --plan PATH` with the continuation mode below. Pass `--thread ID` if CODEX_THREAD_ID is unavailable. Use reviewed mode for high risk or requested review. Use delegated mode only for explicit orchestration. Read [recovery](../orchestrator/references/actions.md) on interruptions.

- For an explicitly requested native Goal or matching active Goal, use `--continuation goal`. Reuse the matching objective or create the returned objective only when explicitly requested and supported. Never replace another Goal. Honor user pauses and budgets.
- Otherwise use `--continuation hook` with a trusted Codex Stop hook and parent thread ID. Use `--continuation manual` if unavailable. Never run two continuation mechanisms together.
- Add `--allow-routing` only for authorized isolated workers. See [routing](../orchestrator/references/hosts.md).

Continue through every next action. Append `--id ID` to operations.

1. Read invariants and the indicated task at plan_line. Inspect relevant symbols and tests. Implement directly. For explicit delegation use [orchestrator](../orchestrator/SKILL.md). Format and verify. Record `complete-item --item ID --evidence 'file:line and outcome'`. Use `--already-satisfied` only with verified existing behavior. Compact at phase boundaries when supported.
2. Run `validate`. For run_review obtain independent [code review](../code-review/SKILL.md) with the plan, baseline, current validation and scope. Import with `review --report FILE`.
3. Run `finalize` when eligible. Mark a matching Goal complete only after successful finalization. Report outcome, changes, checks, exclusions and cost briefly.

A worker exit requires direct parent takeover. Continue after inspection or preflight.
