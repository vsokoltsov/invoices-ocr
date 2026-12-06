---
name: orchestrator
description: Run selected OCR workflow stages with visible, native subagents in Codex, Claude Code, or Antigravity.
---

# Orchestrator

Coordinate the selected stages in the active host session. Read [native orchestration](native.md) for dispatch, model selection, state, and resume. Each role skill also has a standalone entry point.

Use the host's calling tool for every worker, reviewer, and documentation agent, including fixes and repeat reviews. In Codex call the native spawn tool. In Claude Code call `Agent`. In Antigravity call `invoke_subagent`. Give each call a role and stage label. Wait for the host to report completion before handing off to the next stage.

Use a fast worker for routine implementation and fixes. Start with Antigravity `flash` or the host's fast profile model. Reserve stronger models for complex implementation and independent review. Use `inherit` for routine work only when the parent is already a fast model.

Run the [validation skill's checks](../validation/SKILL.md) directly in the worktree. Test outcomes come from the commands. Use the stronger reviewer to assess correctness and test coverage. If the native tool or requested model is unavailable, report the gap.

After implementation review approves the current changes and no required fixes remain, dispatch the [documentation skill](../documentation/SKILL.md) to update affected pages under `docs/`. Keep standalone read-only reviews read-only. Follow the [documentation handoff](native.md#documentation-handoff) before marking the run complete.

Preserve the selected stage order, fix scope and budget, and current validation and review evidence. Report the scope, native role calls, verdict, open findings, check results, and artifact paths.

After a successful run, the user can remove that run's artifact directory once they have read the results and no longer need its records. Preserve active, failed, or blocked runs while they may be resumed or diagnosed. See [cleanup](native.md#cleanup).
