---
name: implement-plan
description: Implement an approved OCR plan with persistent item progress, validation and risk-based review.
---

# Implement a plan

The parent owns delivery. Preserve user edits. Exclude protected paths by default. Keep operator experiments, training, calibration, benchmark runs and publication out of scope.

Use `rtk python3 .agents/skills/orchestrator/scripts/workflow.py` from the repository root. Run `start --plan PATH` with the continuation mode below. Pass `--thread ID` if CODEX_THREAD_ID is unavailable. Default mode is `delegated`, which dispatches native `worker` and `reviewer` subagents through [orchestrator](../orchestrator/SKILL.md). Pass `--mode reviewed` or `--mode direct` only when explicitly requesting single-agent implementation. Read [recovery](../orchestrator/references/actions.md) on interruptions.

- Treat `/goal` as an explicit Goal request. Use `--continuation goal` for a matching active Goal or when the host can create the requested Goal. Reuse a matching Goal. Otherwise create it with the returned objective. The workflow only prints the objective. Never replace another Goal. Honor pauses and budgets.
- If the host cannot establish a Goal and no Goal is active, use the fallback below. If Goal status is unknown, continue directly without arming a second mechanism.
- Otherwise use `--continuation hook` with a trusted Codex Stop hook and parent thread ID. Use `--continuation manual` if unavailable. Never run two continuation mechanisms together.
- Add `--allow-routing` only for authorized isolated workers. See [routing](../orchestrator/references/hosts.md).

`start` returns the next action. It does not launch a worker. Execute that action in this turn, even in manual mode. For `implement_item`, read the indicated plan lines, inspect the target and start the assigned work now. Resolve required skills from the session catalog, including user skill roots. Search for stale paths before reporting a missing dependency.

After each operation, follow the returned `next` action. Append `--id ID` to operations. Use `next --id ID` if the action is unclear. Do not end the turn after setup, inspection or a recoverable error. Stop only after finalization, a user pause, a budget limit or a verified blocker.

1. Read invariants and the indicated task at plan_line. Inspect relevant symbols and tests. For delegated work follow [orchestrator](../orchestrator/SKILL.md) and dispatch the indicated assignment now. Use its phase evidence rules for native workers. Implement directly for other modes or parent takeover. Format and verify. Record `complete-item --item ID --evidence 'file:line and outcome'`. Use `--already-satisfied` only with verified existing behavior. Compact at phase boundaries when supported.
2. Run `validate`. For run_review obtain independent [code review](../code-review/SKILL.md) with the plan, baseline, current validation and scope. Record the native reviewer ID with `next --id ID --role reviewer --thread THREAD` when available. Import with `review --report FILE`.
3. Run `finalize` when eligible. Mark a matching Goal complete only after successful finalization. Report outcome, changes, checks, exclusions and cost briefly.

A worker exit requires direct parent takeover. Continue after inspection or preflight.
