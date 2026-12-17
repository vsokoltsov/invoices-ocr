---
name: implement-plan
description: Implement an approved plan file end to end through the orchestrator workflow when given only the plan path.
---

# Implement Plan

Implement a supplied plan file end to end through the [orchestrator](../orchestrator/SKILL.md) workflow with minimal token use. Require a readable plan file path as input; if no path is supplied or the file does not exist, ask the user for the path before starting.

## Scope

- Implement the plan's writable repository code changes, tests, documentation (`docs/`), and run scripts in a single cohesive pass.
- Exclude `.agents/` edits by default (host-protected skill/rule paths). Record any plan item targeting `.agents/` as an excluded host-protected item during preflight instead of attempting writes or blocking approval on it.
- Do not run model training, calibration experiments, benchmark evaluation, or ClearML publication.
- Preserve pre-existing user changes outside the plan targets.

## Execution

Follow [native orchestration](../orchestrator/native.md) and [config.json](../orchestrator/config.json):

1. **Fast Preflight and Plan Hash Isolation (No Blind Worker, No Code Pre-Reading)**:
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/validate.py --mode preflight --plan-path <plan_path>` first. This command computes `plan_sha256`, assigns an isolated `workflow_id` (`plan-<sha8>` by default) and `.workflow/<id>` directory, rejects stale directories whose `plan_sha256` differs, and snapshots `HEAD` plus pre-existing modified or untracked user files.
   - Read the supplied plan file. Resume an existing `.workflow/<id>/native-state.json` **only** when its recorded `plan_sha256` matches the current `plan_sha256`. Never reuse or read `.workflow/` directories from an earlier plan version, and never carry exclusions or costs from prior chat turns into the current plan.
   - Extract the list of in-scope items and excluded items strictly from the current plan text. Pass pre-existing unrelated user files via `--exclude` on later validation calls. Read repository source files in the parent session **only** when resuming a partially completed run of the matching `plan_sha256`.

2. **Single Persistent Worker Pass (Code + Tests + Scripts + `docs/`)**:
   - Dispatch **one** persistent [worker](../worker/SKILL.md) subagent (`OCR worker`) to implement **all** incomplete in-scope plan items—including CLI/documentation updates under `docs/` per [documentation](../documentation/SKILL.md) and any failing tests in touched modules—in a single pass.
   - Do not slice the plan into per-item cold-start workers. If the worker pauses early, message the **same** worker ID to finish remaining items (`max_worker_spawns: 2`).
   - Instruct the worker to run only targeted `pytest <touched_test_files> -q` checks, never the full repository test suite.

3. **Deterministic Validation (`validate.py`)**:
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/validate.py --mode final --plan-path <plan_path> --workflow-id <id> --workflow-dir .workflow/<id> --exclude <preexisting_unrelated_paths>` in the parent session.
   - If a check fails, message the **same** worker with the failing log path, iterate with `--mode scoped`, and run `--mode final` once green.

4. **Combined Independent Review (Code + `docs/` + Plan Matrix)**:
   - Dispatch **one** read-only [reviewer](../review/SKILL.md) subagent (`OCR review`) with the plan path, baseline commit, `validation-N.json`, and scoped diff.
   - Require the reviewer to audit code, tests, scripts, and `docs/` together without rerunning validation commands, and return `verdict`, `findings`, and `verified_plan_items` (verifying every in-scope plan item against actual files so the parent does not re-read every source file).
   - Confirm worktree immutability after review via `validate.py --mode fingerprint`.

5. **Delta Fix Loop (`<= 2` Iterations)**:
   - If blocking in-scope findings exist, message the **same** worker to fix them, validate (`--mode scoped`, then `--mode final`), and message the **same** reviewer thread at `delta_effort` (`low`) with only the delta diff, new `validation-N.json`, and open finding IDs.

6. **Save Final State, Run Compact Cost Summary, and Emit Mandatory Reply Schema**:
   - Confirm `git diff --name-only`, passing `validation-N.json`, and `APPROVED` review with all in-scope `verified_plan_items` marked `completed`.
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --compact --json-out .workflow/<id>/cost.json`. Reading `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`, and `~/.claude/projects` requires read access outside the workspace sandbox: request unsandboxed execution for this single read-only command when the host tool supports sandbox escalation.
   - Save `.workflow/<id>/native-state.json` including `"plan_sha256"` and `"cost_report"` (recording `"status"`, token counts, `"cost_usd"`, and `"artifact": ".workflow/<id>/cost.json"`).
   - Format the final response with these five required sections in order (never omit `Cost`):
     - `Status & Verdict`: `<id>`, `plan_sha256` (first 8 characters), run status, and review verdict.
     - `Changed Files`: repository files created or modified by this run.
     - `Validation`: final check status and `.workflow/<id>/validation-N.json` path.
     - `Exclusions`: items excluded from the current plan only (`none` if the current plan had no excluded paths).
     - `Cost`: `turns`, `uncached_in`, `cached_in`, `output` (`reasoning_out`), `total_tokens`, `api_est_usd` (`$X.XXXX`), and `.workflow/<id>/cost.json` (or `sandbox_blocked_logs` with `rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --details` if unsandboxed read access was denied).

## Autonomy and Recovery

- The parent owns the entire workflow; a child finishing is an immediate handoff to the next stage, not a reason to end the turn.
- If a plan item hits a host sandbox write lock (for example, a protected path outside writable roots), do not abort early while writable items remain. Complete, validate, and review all remaining writable in-scope items (including `docs/` and tests) first, then report `completed_with_blockers` listing only the sandbox-locked path.
- Stop only for a concrete blocker, an exhausted fix budget (`max_fix_iterations: 2`), or a design ambiguity that requires user input. State the exact blocker and save `native-state.json` for resume.
