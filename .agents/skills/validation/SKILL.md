---
name: validation
description: Run configured deterministic checks on the current OCR repository state and save exact results.
---

# Validation

Run only checks that apply to the requested scope. This skill can run by itself or as a stage in the orchestrator workflow. Read the shared check list in [the workflow guide](../orchestrator/README.md) when using the project defaults.

For standalone validation, inspect the current worktree and select the configured checks unless the user names a narrower set. Run each command as written. Record command, required flag, start or duration when available, exit code, status (`PASS`, `FAIL`, `BLOCKED`, or optional `SKIPPED`), and full log paths. A missing required command or an interrupted check is `BLOCKED`. Never edit files during validation. Never use model judgment to change a command result.

If the orchestrator dispatched this validator, use its configured commands and artifacts inline; do not start a nested workflow. Record the input fingerprint and verify it after checks. Report stale input separately; do not mark it `PASS`.

Save a versioned `.workflow/validation-N.json` artifact when the filesystem is available. Include schema version, workflow ID when supplied, timestamp, input references, scope, status, role, summary, commands and check outcomes, and related artifacts. Keep full output in separate logs. Do not overwrite earlier results. If the filesystem is unavailable, return the same structure in the response and state that it was not saved.

Report which checks ran, which did not, the exact status of each, and the next stage only when requested. A failed or blocked check does not authorize code changes.
