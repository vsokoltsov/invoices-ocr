# OCR multi-agent workflow

Run `$orchestrator` in the active host session. The host starts the worker, reviewer, and documentation agent through native subagent calls. See [native orchestration](native.md) for role models, stage order, fix permission, and resume. The [worker](../worker/SKILL.md), [review](../review/SKILL.md), [validation](../validation/SKILL.md), and [documentation](../documentation/SKILL.md) skills also work on their own.

## Validation

Run the [validation skill's commands](../validation/SKILL.md) directly. Record each command, status, exit code, duration, and log paths. A subset verdict covers only the selected checks. Required checks must pass. A worktree change invalidates the run.

## State and artifacts

Keep native state in `native-state.json` and save versioned worker, validation, review, and documentation artifacts. Record the schema version, workflow ID, timestamp, role, input references, exact scope, status, summary, and related artifacts. Use a new log directory for each validation attempt.

Compare [worktree evidence](native.md#save-and-resume) to bind review to the validated source.

## Contracts and statuses

The worker returns `status`, `summary`, `changed_files`, `completed_items`, `fixed_findings`, `known_limitations`, and `blockers`. Worker verdicts are `IMPLEMENTED`, `BLOCKED`, and `FAILED`.

The reviewer returns `status`, `summary`, and `findings`. Each finding has a stable `id`, `severity` (`critical`, `high`, `medium`, `low`, `info`), `status` (`open`, `fixed`, `accepted`, `not_applicable`, `unverified`), `file`, `line` when known, `blocking`, `title`, `evidence`, and `suggested_action`. Reviewer verdicts are `APPROVED`, `CHANGES_REQUESTED`, and `BLOCKED`. A blocking open finding requires `CHANGES_REQUESTED` or `BLOCKED`.

Workflow statuses are `in_progress`, `completed`, `changes_requested`, `blocked`, and `failed`. Stage statuses are `pending`, `running`, `completed`, `failed`, `blocked`, and `skipped`. Save open findings and check results when a run stops.

The documentation agent returns `UPDATED`, `NO_CHANGES`, or `BLOCKED`, with changed paths under `docs/`, a summary, and evidence or checks.
