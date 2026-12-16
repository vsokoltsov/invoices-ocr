---
name: implement-plan
description: Implement an approved plan file end to end through the orchestrator workflow when given only the plan path.
---

# Implement Plan

Use the [orchestrator](../orchestrator/SKILL.md) workflow to implement a supplied plan file end to end. Require a readable plan file path as input; if no path is supplied or the file does not exist, ask the user for the path before starting.

## Scope

- Implement the plan's code changes, tests, documentation, and run scripts.
- Do not run training, calibration experiments, benchmark evaluation, or publication.
- Preserve existing user changes.

## Execution

Follow [native orchestration](../orchestrator/native.md) and [orchestrator config](../orchestrator/config.json) for subagent dispatch, model selection, state persistence, and fix budgets:

1. Read the supplied plan file and inspect the worktree (`git status`) and any saved `.workflow/` state.
2. Assign a [worker](../worker/SKILL.md) to reproduce and fix existing test failures.
3. Compare every plan item with the current implementation. Record what is complete, incomplete, and excluded by the scope above.
4. Assign a worker to finish every incomplete in-scope item.
5. Run the required [validation](../validation/SKILL.md) checks directly in the parent session.
6. Dispatch an independent [reviewer](../review/SKILL.md). Fix blocking findings with a worker, then rerun the affected validation checks and review within the configured fix budget.
7. After code review approves, dispatch [documentation](../documentation/SKILL.md), validate its changes, and obtain independent documentation review approval.
8. Save the final workflow state and report the result.

## Autonomy and Recovery

- The parent owns the entire workflow. A child finishing is a handoff to the next stage, not a reason to end the turn. Continue automatically through all authorized stages and give concise progress updates while working.
- If an agent fails, inspect any partial changes and retry or recover when permitted.
- Stop only for a concrete blocker, an exhausted configured budget, or a decision that requires user input. State the exact blocker and preserve enough evidence to resume.

## Completion Criteria

Do not claim completion from a worker summary alone. Confirm every item against the actual files and validation results:

- Every in-scope plan item is implemented.
- Required checks pass, with any pre-existing failures identified precisely.
- Both code and documentation reviews are approved with no unresolved blocking findings.
- Final summary lists changed files, check results, scope exclusions, and artifact paths.
