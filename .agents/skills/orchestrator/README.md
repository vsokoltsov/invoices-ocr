# OCR Multi-Agent Workflow

Run `$orchestrator` (or `/implement-plan <plan_path>`) in the active host session. The parent coordinates **one persistent worker**, **deterministic parent validation**, and **one persistent independent read-only reviewer**. See [native orchestration](native.md) and [config.json](config.json).

## Validation and Worktree Evidence

Run [scripts/validate.py](scripts/validate.py) directly from the repository root:
- `--mode preflight`: snapshot baseline commit, diff digests, and pre-existing user files in `< 1s`.
- `--mode scoped`: run `ruff check`, `ruff format --check`, `ty check`, `bash -n`, and mapped `pytest` files on changed paths only during fix iterations.
- `--mode final`: run `ruff check .`, `ruff format --check` on changed Python files, `ty check .`, `bash -n` on changed scripts, and one full `pytest -q` pass, verifying identical before/after worktree fingerprints.
- `--mode fingerprint`: verify worktree immutability after read-only review in one command.

## Contracts and Statuses

- **Worker (`.workflow/<id>/worker-N.json`)**: `status` (`IMPLEMENTED`, `BLOCKED`, or `FAILED`), `summary`, `changed_files`, `completed_items`, `fixed_findings`, `known_limitations`, and `blockers`.
- **Validation (`.workflow/<id>/validation-N.json`)**: written automatically by `validate.py` with `status` (`PASS`, `FAIL`, or `BLOCKED`), `fingerprint_before`, `fingerprint_after`, and per-command exit codes and log paths.
- **Reviewer (`.workflow/<id>/review-N.json`)**: `verdict` (`APPROVED`, `CHANGES_REQUESTED`, or `BLOCKED`), `summary`, `verified_plan_items` (confirming each in-scope plan item against actual files, including `docs/`), and `findings` (`id`, `severity`, `status`, `blocking`, `file`, `line`, `title`, `evidence`, `suggested_action`).
- **Workflow (`native-state.json`)**: `status` (`in_progress`, `completed`, `changes_requested`, `blocked`, or `failed`), active subagent IDs for reuse, `fixes_used`, and artifact paths.

## Token and Cost Accounting

Run [scripts/cost_report.py](scripts/cost_report.py) in a host terminal (outside the sandbox so `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`, and `~/.claude/projects` are readable) to compute exact token counts and API-equivalent USD costs across `.workflow/<id>` runs and nested subagents:

```bash
uv run python .agents/skills/orchestrator/scripts/cost_report.py
uv run python .agents/skills/orchestrator/scripts/cost_report.py --details
uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id itemsv2 --details
uv run python .agents/skills/orchestrator/scripts/cost_report.py --json-out .workflow/cost_report.json
```

