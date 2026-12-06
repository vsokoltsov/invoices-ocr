---
name: validation
description: Run configured deterministic checks on the current OCR repository state and save exact results.
---

# Validation

Run checks directly from the repository root. This skill can run by itself or as a stage in the orchestrator workflow. Use these defaults, or run the requested subset:

~~~bash
rtk uv run ruff check .
rtk uv run ruff format --check .
rtk uv run ty check .
rtk uv run pytest -q
~~~

The default timeouts are 300 seconds for each Ruff and ty command and 900 seconds for pytest. Use the host tool's timeout controls. Save stdout and stderr separately, and record the actual command, exit code, and log paths.

For standalone validation, inspect the current worktree and select the configured checks unless the user names a narrower set. Run each command as written. Record command, required flag, start or duration when available, exit code, status (`PASS`, `FAIL`, `BLOCKED`, or optional `SKIPPED`), and full log paths. A missing required command or an interrupted check is `BLOCKED`. Never edit files during validation. Never use model judgment to change a command result.

When validating for the orchestrator, run the checks in the parent session. Compare worktree evidence before and after the checks as described in [native orchestration](../orchestrator/native.md#save-and-resume). Report stale input separately. A `PASS` applies only to the checks that ran and the recorded worktree state.

Save a versioned `.workflow/validation-N.json` artifact when the filesystem is available. Include schema version, workflow ID when supplied, timestamp, input references, scope, status, role, summary, commands and check outcomes, and related artifacts. Keep full output in separate logs. Do not overwrite earlier results. If the filesystem is unavailable, return the same structure in the response and state that it was not saved.

Report which checks ran, which did not, the exact status of each, and the next stage only when requested. A failed or blocked check does not authorize code changes.
