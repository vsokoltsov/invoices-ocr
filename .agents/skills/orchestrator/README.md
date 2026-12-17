# OCR Multi-Agent Workflow

Run `$orchestrator` (or `/implement-plan <plan_path>`) in the active host session. The parent coordinates **one persistent worker**, **deterministic parent validation**, and **one persistent independent read-only reviewer**. See [native orchestration](native.md) and [config.json](config.json).

## Validation and Worktree Evidence

Run [scripts/validate.py](scripts/validate.py) directly from the repository root with `rtk`:
- `--mode preflight --plan-path <plan_path>`: compute `plan_sha256`, isolate `workflow_id` (`plan-<sha8>` by default), reject stale `.workflow/` directories from older plan hashes, and snapshot baseline commit, diff digests, and pre-existing user files in `< 1s`.
- `--mode scoped`: run `ruff check`, `ruff format --check`, `ty check`, `bash -n`, and mapped `pytest` files on changed paths only during fix iterations.
- `--mode final`: run `ruff check .`, `ruff format --check` on changed Python files, `ty check .`, `bash -n` on changed scripts, and one full `pytest -q` pass, verifying identical before/after worktree fingerprints.
- `--mode fingerprint`: verify worktree immutability after read-only review in one command.

## Contracts and Statuses

- **Worker (`.workflow/<id>/worker-N.json`)**: `status` (`IMPLEMENTED`, `BLOCKED`, or `FAILED`), `summary`, `changed_files`, `completed_items`, `fixed_findings`, `known_limitations`, and `blockers`.
- **Validation (`.workflow/<id>/validation-N.json`)**: written automatically by `validate.py` with `status` (`PASS`, `FAIL`, or `BLOCKED`), `fingerprint_before`, `fingerprint_after`, and per-command exit codes and log paths.
- **Reviewer (`.workflow/<id>/review-N.json`)**: `verdict` (`APPROVED`, `CHANGES_REQUESTED`, or `BLOCKED`), `summary`, `verified_plan_items` (confirming each in-scope plan item against actual files, including `docs/`), and `findings` (`id`, `severity`, `status`, `blocking`, `file`, `line`, `title`, `evidence`, `suggested_action`).
- **Workflow (`native-state.json`)**: `status` (`in_progress`, `completed`, `completed_with_blockers`, `changes_requested`, `blocked`, or `failed`), `plan_sha256`, active subagent IDs for reuse, `fixes_used`, `cost_report`, and artifact paths.

## Token and Cost Accounting

Agents run [scripts/cost_report.py](scripts/cost_report.py) with `rtk` and `--compact` so `rtk` preserves the single-line summary (~30 tokens) while full thread breakdowns are saved to `.workflow/<id>/cost.json`. For interactive multi-run ASCII tables in a host terminal (where `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`, and `~/.claude/projects` are readable), use `rtk proxy` so multi-row tables are not collapsed:

```bash
rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id itemsv3 --compact --json-out .workflow/itemsv3/cost.json
rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py --details
rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id itemsv3 --details
rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --compact --json-out .workflow/cost_report.json
```

