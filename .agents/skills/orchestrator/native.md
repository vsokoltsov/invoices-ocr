# Native orchestration

The current host session owns orchestration. Select its native subagent tool from the tools it exposes. Use the same host for each child. The tool call and its returned agent ID are the source of truth for the host's subagent view.

| Host | Call | Role model |
|---|---|---|
| Codex | Use the native spawn tool, such as `spawn_agent`, and the host's wait or completion mechanism. Use a fresh context and a role description. | Read the role's `model` and `effort` from the selected profile in [config.json](config.json). Pass them through the supported native fields. |
| Claude Code | Call the native `Agent` tool. Use a general purpose or available project subagent with the tools needed for the role. | Use the supported alias override. Defaults for worker / reviewer are `haiku` / `sonnet` in economy, `sonnet` / `opus` in balanced, and `opus` / `opus` in quality. Pass effort only if the host offers that field. |
| Antigravity | Call `invoke_subagent` with the available general purpose or project role agent and the role prompt. Use the active tool schema for the agent selector and model field. | Read `options.agy.model` from the role's profile. Use the exposed `flash` or `pro` selector. For `inherit`, use the host's inheritance setting or omit the override if that is how the host inherits. Record the selector. Record an exact model ID only if the host exposes it. |

Use the configured default profile when the user gives none. If the host cannot honor an explicit model or required permission, stop that stage and report the constraint. If an effort override is unavailable, state that the host controls effort. The host controls how it displays active and completed agents. See the [Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents), [Claude Code](https://code.claude.com/docs/en/sub-agents), and [Antigravity](https://antigravity.google/docs/subagents/?tab=cli) subagent docs.

Use the economy or balanced worker for routine edits and fixes. Use a stronger worker for a hard bug, a design decision, or a task that needs deeper reasoning. Use the profile's stronger reviewer to assess the diff, edge cases, and test coverage. Run tests and large replay jobs as commands. Pass their summaries and log paths to the reviewer. A faster model can reduce time spent reasoning and writing, while replay and test runtimes depend on the workload.

## Run stages

1. Determine the approved plan or saved findings for a worker, the exact review scope, selected checks, and stage order. Default to worker, validation, review, then documentation. Respect a requested subset and starting stage. Review or validation alone can run without a plan. Resolve symbolic Git refs for review to commit IDs and record the result. Inspect the dirty worktree before dispatch.
2. Record the starting state and each attempt as described below. Keep one writer active per worktree. Give each child a clear label such as `OCR worker`, `OCR review`, or `OCR fix 1`. Supply the worktree, role skill path, approved scope, artifact paths, and [result contract](README.md#contracts-and-statuses). Tell it to execute its role inline and return its result to you. Only the parent writes the orchestration state.
3. Give the worker the approved plan or the specific findings to fix. Wait for it to finish. Run the [validation commands](../validation/SKILL.md) directly in the parent session. Save a new validation artifact and logs for each attempt.

4. Give a fresh native reviewer the plan if supplied, exact review scope, baseline, current diff or commit, matching validation artifact if available, and previous finding IDs for repeat review. Use read-only tools or role permissions where the host supports them. Always instruct the reviewer to leave files unchanged and return JSON in its response. Check the worktree after review. Do not pass worker reasoning or its summary as review evidence.
5. In the full cycle, required validation must pass before review. A failed check or blocking finding can return to the worker only within the approved implementation scope and shared fix budget. In review-first mode, run review first. Start a fix only when the user explicitly permits fixes and there is an open, blocking, fixable finding in scope. After any fix, run validation and then a fresh review. On exhaustion, retain open findings and report the limit. A standalone review can return a verdict without a validation result.

Read and validate each role result before starting the next stage. Treat missing or malformed results, cancellation, and host errors as stopped stages. Keep the configured retry and time limits. If the host gives no per-child timeout control, record that limit and stop dispatching stages after the total deadline. Use native cancellation when available.

## Documentation handoff

Run documentation after a fresh `APPROVED` verdict with no required fixes outstanding. Include it by default when the workflow implemented or fixed changes. For an explicit stage subset, run documentation only if selected. A standalone review gives no permission to edit files.

Start a native subagent labeled `OCR documentation` using the host's economy worker model. Give it the [documentation skill](../documentation/SKILL.md), reviewed diff or commit range, scope, and relevant plan items. Allow edits only under `docs/`. Confirm the actual changes match that scope.

If the agent returns `NO_CHANGES` and the approved state is unchanged, finish with the existing approval. If it returns `UPDATED`, run the checks that apply to the documentation changes and ask an independent native reviewer to review the resulting docs diff. Reuse earlier check results only when their inputs are unchanged. Link both reviews in the final result. Resolve any required documentation fixes through the documentation agent within the shared fix limit. The final docs review does not start a new documentation stage. Record a blocked or incomplete documentation stage in the final verdict.

## Save and resume

Create a private `.workflow/<id>/` directory or use the user's artifact directory. Keep a separate `native-state.json` with workflow ID, schema version, goal, scope and resolved refs, input paths and hashes, host, profile, ordered stages, fix permission and count, deadline, stage statuses, and artifact paths. Record each native agent ID, requested model, outcome, and timestamps. Write each worker, review, and documentation result to a new versioned artifact with the metadata from the [shared contract](README.md#state-and-artifacts). Link the actual validation JSON and logs.

Record worktree evidence before and after validation and review. Use `git rev-parse HEAD`, the staged and unstaged binary diffs, and the paths and content hashes of non-ignored untracked files in scope. Use `git ls-files --others --exclude-standard -z` to list those paths and `git hash-object --no-filters -- <path>` to hash them. Exclude run artifacts under `.workflow/`. Compare checksums and resolved review refs across stages and on resume. Reject approval when the evidence has changed or cannot be verified. Record read-only review as a role instruction when the host only offers inherited permissions.

On resume, load the native state and verify its artifact links and input hashes. Report the last completed stage, open findings, and next stage. Reuse completed stages only when their inputs match. If an interrupted worker may have changed files, inspect its changes before dispatching another worker. Recheck stale validation or review as selected. Use the saved plan and artifacts to continue in a different host if requested. Native agent IDs are local to the original host. For an older headless run, use its saved plan, scope, and findings as explicit inputs to a new native run.

## Cleanup

Report the artifact path in the final result. After a successful run, the user can delete its `.workflow/<id>/` directory, or its custom artifact directory, once they have read the results and no longer need the state, findings, or logs. Keep active, failed, or blocked runs while their records may be needed for resume or diagnosis. Clean up individual run directories only. Keep the shared `.workflow/` directory and other runs intact. Delete artifacts only when the user has authorized cleanup.
