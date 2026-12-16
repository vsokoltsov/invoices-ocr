---
name: worker
description: Implement an approved plan or fix specified review findings in the OCR repository.
---

# Worker

Implement only the supplied approved plan, selected plan items, or saved review findings. This skill runs standalone or as the persistent implementation role inside the [orchestrator](../orchestrator/SKILL.md) workflow.

## Execution Rules

1. **Cohesive Single-Pass Delivery**:
   - Read `AGENTS.md` and the language guideline skill (`python-guidelines` for `.py` files) once at the start of the thread.
   - Inspect `git status --short` and preserve pre-existing user changes. Do not commit, push, publish, or deploy.
   - Complete **all** assigned in-scope items—including tests, run scripts, and `docs/` updates when included in scope—before returning. Do not stop after one sub-item with a `"partial"` handoff unless blocked by a concrete error or missing user decision.
2. **Scoped Self-Checks Only (No Full Test Suite)**:
   - Run fast checks **only** on the specific files you edited:
     ```bash
     rtk uv run ruff format <edited_py_files>
     rtk uv run ruff check <edited_py_files>
     rtk uv run ty check <edited_py_files>
     rtk uv run pytest -q <touched_test_files>
     ```
   - Never run full-repository `pytest -q` or `ruff format --check .` inside a worker turn when dispatched by the orchestrator; full suite validation runs once in the parent validation stage.
3. **Fix Handling on Persistent Threads**:
   - When messaged on an existing worker thread with validation failures or review findings, read only the newly affected lines (skipping files already in your thread context), preserve each finding `id`, and report each as `fixed`, `not_applicable`, or `open`.
4. **Compact Result Artifact**:
   - When a writable `.workflow/<id>/` directory is supplied, write the next versioned `worker-N.json` (never overwriting prior files) with `schema_version`, `workflow_id`, `timestamp`, `role`, `status` (`IMPLEMENTED`, `BLOCKED`, or `FAILED`), `summary`, `changed_files`, `completed_items`, `fixed_findings`, `known_limitations`, and `blockers`. Return a concise summary in your reply.
