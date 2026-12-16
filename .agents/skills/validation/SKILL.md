---
name: validation
description: Run configured deterministic checks on the current OCR repository state and save exact results.
---

# Validation

Run deterministic repository checks from the repository root without editing files.

## Orchestrator Execution (Single Command)

When running inside the [orchestrator](../orchestrator/SKILL.md) or [implement-plan](../implement-plan/SKILL.md) workflow, execute [validate.py](../orchestrator/scripts/validate.py) directly in the parent session instead of running multi-step shell loops or manual hashing commands:

```bash
# 1. Fast preflight snapshot (< 1s, 0 tests)
rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
  --mode preflight \
  --workflow-id <id> \
  --workflow-dir .workflow/<id>

# 2. Scoped checks during fix loops (changed .py/.sh + mapped tests only)
rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
  --mode scoped \
  --workflow-id <id> \
  --workflow-dir .workflow/<id> \
  --exclude <preexisting_unrelated_paths>

# 3. Final gate once before review/completion (scoped format + full lint, ty, and pytest)
rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
  --mode final \
  --workflow-id <id> \
  --workflow-dir .workflow/<id> \
  --exclude <preexisting_unrelated_paths>
```

`validate.py` verifies identical before/after worktree SHA-256 fingerprints (`BLOCKED` if files change mid-run), writes separate `.stdout`/`.stderr` logs under `.workflow/<id>/validation-N/`, persists `validation-N.json`, and prints a compact JSON summary.

## Standalone Manual Execution

For standalone checks outside `.workflow/`, either run `validate.py --mode scoped` / `--mode final` without `--workflow-dir`, or execute the underlying commands directly:

```bash
rtk uv run ruff check .
rtk uv run ruff format --check <changed_py_files>
rtk uv run ty check .
rtk uv run pytest -q
```

Never edit files during validation, and never alter command exit outcomes with model judgment.
