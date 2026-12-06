# Native orchestration

The current host session owns orchestration. Select its native subagent tool from the tools it exposes. Use the same host for each child. The tool call and its returned agent ID are the source of truth for the host's subagent view.

| Host | Call | Role model |
|---|---|---|
| Codex | Use the native spawn tool, such as `spawn_agent`, and the host's wait or completion mechanism. Use a fresh context and a role description. | Read the role's `model` and `effort` from the selected profile in [config.json](config.json). Pass them through the supported native fields. |
| Claude Code | Call the native `Agent` tool. Use a general purpose or available project subagent with the tools needed for the role. | Use the supported alias override. Defaults for worker / reviewer are `haiku` / `sonnet` in economy, `sonnet` / `opus` in balanced, and `opus` / `opus` in quality. Pass effort only if the host offers that field. |
| Antigravity | Call `invoke_subagent` with the available general purpose or project role agent and the role prompt. Use the active tool schema for the agent selector and model field. | Read `options.agy.model` from the role's profile. Use the exposed `flash` or `pro` selector. For `inherit`, use the host's inheritance setting or omit the override if that is how the host inherits. Record the selector. Record an exact model ID only if the host exposes it. |

Use the configured default profile when the user gives none. If the host cannot honor an explicit model or required permission, stop that stage and report the constraint. If an effort override is unavailable, state that the host controls effort. The host controls how it displays active and completed agents. See the [Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents), [Claude Code](https://code.claude.com/docs/en/sub-agents), and [Antigravity](https://antigravity.google/docs/subagents/?tab=cli) subagent docs.

## Run stages

1. Determine the approved plan or saved findings for a worker, the exact review scope, selected checks, and stage order. Default to worker, validation, review. Respect a requested subset and starting stage. Review or validation alone can run without a plan. Resolve symbolic Git refs for review to commit IDs and record the result. Inspect the dirty worktree before dispatch.
2. Record the starting state and each attempt as described below. Keep one writer active per worktree. Give each child a clear label such as `OCR worker`, `OCR review`, or `OCR fix 1`. Supply the worktree, role skill path, approved scope, artifact paths, and [result contract](README.md#contracts-and-statuses). Tell it to execute its role inline and return its result to you. Only the parent writes the orchestration state.
3. Give the worker the approved plan or the specific findings to fix. Wait for it to finish. Run validation in the parent using the following command and read its resulting JSON. Use a fresh validation directory per attempt and pass the same profile and any requested config.

   ```bash
   rtk uv run python .agents/skills/orchestrator/scripts/workflow.py validation --worktree . --run-dir ".workflow/<id>/checks-1" --profile economy
   ```

4. Give a fresh native reviewer the plan if supplied, exact review scope, baseline, current diff or commit, matching validation artifact if available, and previous finding IDs for repeat review. Use read-only tools or role permissions where the host supports them. Always instruct the reviewer to leave files unchanged and return JSON in its response. Check the worktree after review. Do not pass worker reasoning or its summary as review evidence.
5. In the full cycle, required validation must pass before review. A failed check or blocking finding can return to the worker only within the approved implementation scope and shared fix budget. In review-first mode, run review first. Start a fix only when the user explicitly permits fixes and there is an open, blocking, fixable finding in scope. After any fix, run validation and then a fresh review. On exhaustion, retain open findings and report the limit. A standalone review can return a verdict without a validation result.

Read and validate each role result before starting the next stage. Treat missing or malformed results, cancellation, and host errors as stopped stages. Keep the configured retry and time limits. If the host gives no per-child timeout control, record that limit and stop dispatching stages after the total deadline. Use native cancellation when available.

## Save and resume

Create a private `.workflow/<id>/` directory or use the user's artifact directory. Keep a separate `native-state.json` with workflow ID, schema version, goal, scope and resolved refs, input paths and hashes, host, profile, ordered stages, fix permission and count, deadline, stage statuses, and artifact paths. Record each native agent ID, requested model, outcome, and timestamps. Write each worker and review result to a new versioned artifact with the metadata from the [shared contract](README.md#state-and-artifacts). Link the actual validation JSON and logs.

Bind validation and review to the same repository state with a deterministic fingerprint at stage boundaries. Include HEAD, index, tracked files, and non-ignored untracked paths, contents and modes. Exclude the workflow artifact directory. Check for changes during review and reject approval if the state no longer matches. Record read-only review as a role instruction when the host only offers inherited permissions.

On resume, load the native state and verify its artifact links and input hashes. Report the last completed stage, open findings, and next stage. Reuse completed stages only when their inputs match. If an interrupted worker may have changed files, inspect its changes before dispatching another worker. Recheck stale validation or review as selected. Use the saved plan and artifacts to continue in a different host if requested. Native agent IDs are local to the original host. Python runner state and native state have separate entry points. To move between modes, use the saved plan, scope, and findings as explicit inputs to a new run.
