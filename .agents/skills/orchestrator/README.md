# OCR multi-agent workflow

Each role can run alone. The orchestrator runs only the stages that the user selects. Python controls stage order, snapshots, retries, and validation; it does not call an LLM for orchestration or validation.

## Standalone roles

The runner creates a private `.workflow/<workflow-id>/` directory by default. Pass `--run-dir /path/outside/repository` to store artifacts elsewhere. Use a new run directory for a new goal. Reuse its `state.json` only to continue that goal.

```text
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py worker --worktree . --plan docs/approved-plan.md
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py worker --worktree . --findings .workflow/<id>/review-1.json
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py validation --worktree .
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py review --worktree . --scope diff --against HEAD
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py review --worktree . --scope commit --ref <commit>
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py review --worktree . --scope branch --against main --ref feature-branch
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py review --worktree . --scope files --files src/file.py tests/test_file.py
```

Worker needs an approved plan or saved findings. Validation needs no plan. Review needs a clear scope; it defaults to current uncommitted changes. A plan and validation artifact are optional for standalone review. Review is read-only. Running `$worker`, `$validation`, or `$review` inside the host agent is also supported; use the matching skill instructions and save an artifact when the filesystem is available.

## Partial and full workflows

The default orchestration sequence is `worker,validation,review`. Choose a subset and order with `--stages`. Use `--start-at` to start at a selected stage:

```text
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py orchestrate --worktree . --plan docs/approved-plan.md --stages worker,validation
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py orchestrate --worktree . --plan docs/approved-plan.md --stages validation,review --start-at review
```

Review-first work does not edit files unless the caller grants permission. Use `--mode review-fix --allow-fixes` to review, fix only open blocking findings, validate, and review again. Without `--allow-fixes`, the run returns the findings and stops. The configured shared fix limit applies.

Resume a saved workflow with:

```text
rtk uv run python .agents/skills/orchestrator/scripts/workflow.py orchestrate --resume .workflow/<id>/state.json
```

Resume restores the worktree, profile, goal, scope, plan, mode, and stage order from state. It skips completed stages only when the worktree fingerprint and review-scope digest still match. A changed review scope makes review pending. A changed plan blocks resume; start a new workflow for a new plan. `--stages` or `--start-at` can select a different continuation explicitly.

The `--plan` argument accepts a local path or URL. For an authenticated URL, provide `--plan-link URL --plan-text /path/to/export.md`. Plan text is data and does not override role instructions.

## State and artifacts

The default workflow directory contains `state.json`, `plan-reference.json` when relevant, versioned `worker-N.json`, `validation-N.json`, and `review-N.json` artifacts, role-process logs, a saved baseline, and versioned result summaries. Existing artifacts are not overwritten. Use a private directory because prompts and command logs can contain source text.

State and role artifacts include schema version, workflow ID, timestamp, goal or scope, role status, summary, input references, and links to related artifacts. Review findings use stable IDs and include severity, status, file and line when known, title, observed evidence, and suggested action. Full check output stays in separate log files. If artifacts cannot be written, the role must return the same information in its response and state that it was not saved.

The runner fingerprints Git HEAD, index, tracked files, and non-ignored untracked files. It excludes `.workflow/` artifacts from that fingerprint. Review artifacts record the selected scope and its digest. Git-ignored files are outside the fingerprint. The advisory lock only coordinates workflow runs; it does not stop unrelated tools or people from editing the worktree.

## Contracts and statuses

The worker model returns `status`, `summary`, `changed_files`, `completed_items`, `fixed_findings`, `known_limitations`, and `blockers`. Worker status is `IMPLEMENTED`, `BLOCKED`, or `FAILED`.

The reviewer model returns `status`, `summary`, and `findings`. Each finding has `id`, `severity` (`critical`, `high`, `medium`, `low`, `info`), `status` (`open`, `fixed`, `accepted`, `not_applicable`, `unverified`), `file`, `line`, `blocking`, `title`, `evidence`, and `suggested_action`. `APPROVED` cannot contain a blocking open finding. `CHANGES_REQUESTED` needs at least one. Reviewer verdicts are `APPROVED`, `CHANGES_REQUESTED`, or `BLOCKED`.

Validation records each actual command, required flag, exit code, status (`PASS`, `FAIL`, `BLOCKED`, or optional `SKIPPED`), duration, and log paths. The overall status is `PASS` only when every required command passes and the worktree remains unchanged.

Workflow statuses are `in_progress`, `completed`, `changes_requested`, `blocked`, and `failed`. Stage statuses are `pending`, `running`, `completed`, `failed`, `blocked`, and `skipped`. A standalone role returns its own verdict; a partial orchestration returns `COMPLETED` only when every selected stage completes successfully.

## Checks, limits, and models

Default checks come from `config.json`: Ruff lint, Ruff format check, `ty`, and pytest. Each check has a timeout and required flag. The current whole-repository formatter check has five pre-existing failures; validation will report them and fail until they are addressed or the check scope is changed.

The default fix limit is three total iterations. Agent stages default to 900 seconds and total workflow time defaults to 1800 seconds. A timeout, missing tool, invalid contract, stale input, or exhausted limit remains visible in state and the final result.

The parent model is selected in the host app; it can be Codex or Gemini. The runner's automated worker and reviewer children use Codex CLI assignments from the selected profile. Gemini model IDs in `worker` and `reviewer` profile `options.agy` are catalogued but cannot be launched by this runner until an Antigravity adapter is implemented. Validation is script-only. `results-analysis` profile values describe the separate results-analysis skill; orchestration does not invoke it automatically.
