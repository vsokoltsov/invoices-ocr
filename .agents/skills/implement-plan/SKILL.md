---
name: implement-plan
description: Implement an approved plan file end to end through the orchestrator workflow when given only the plan path.
---

# Implement Plan

Implement a supplied plan file end to end with minimal token overhead. Require a readable plan file path as input; if no path is supplied or the file does not exist, ask the user for the path before starting.

## Scope

- Implement all writable repository code changes, tests, documentation (`docs/`), and run scripts in one cohesive pass.
- Exclude `.agents/` edits by default (host-protected paths). Record any plan item targeting `.agents/` as excluded during preflight instead of attempting writes or blocking completion.
- Do not run model training, calibration experiments, benchmark evaluation, or ClearML publication.
- Preserve pre-existing user changes outside the plan targets.

## Mode Selection (Token Budget Control)

Choose the execution mode immediately after reading the plan file:

- **`fast` mode (default when the plan targets `<= 8` repository files and the user does not request independent review)**: Execute directly in the active session with **zero subagent spawns** (`~8–12` turns total). Do not read `orchestrator/native.md`, `worker/SKILL.md`, or `review/SKILL.md` in `fast` mode.
- **`orchestrated` mode (when the plan targets `> 8` files, or when the user explicitly requests `multi-agent`, `independent review`, or `$orchestrator`)**: Use one persistent visible worker (`OCR worker`) and one persistent read-only reviewer (`OCR review`) with minimal parent turns (`~8–10` parent turns total).

## Execution — `fast` Mode (Default for `<= 8` Files)

1. **Preflight (1 Command)**:
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/validate.py --mode preflight --plan-path <plan_path>` to get isolated `workflow_id` (`plan-<sha8>`), `plan_sha256`, `head_commit`, and pre-existing dirty files (`--exclude` unrelated user files on later checks).
   - Read the plan file. Resume `.workflow/<id>/native-state.json` only if its saved `plan_sha256` matches. Ignore prior chat turns from older plans.
2. **Implement All In-Scope Items in One Pass**:
   - Edit all target code, test, script, and `docs/` files in one cohesive pass. If default inference or selection behavior changes, also update the prediction contract version/description and its assertions.
   - Run targeted `rtk uv run pytest -q <touched_test_files>` only if debugging a failure.
3. **Final Validation Gate (1 Command)**:
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/validate.py --mode final --plan-path <plan_path> --workflow-id <id> --workflow-dir .workflow/<id> --exclude <preexisting_unrelated_paths>`.
   - If a check fails, fix it and re-run `--mode final` once green.
4. **Self-Check, Save State, Cost Report, and Mandatory Reply**:
   - Verify `rtk git diff --stat` covers every in-scope plan item and leaves pre-existing user edits intact.
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --compact --json-out .workflow/<id>/cost.json` (requesting unsandboxed read access for this single read-only command when supported by the host).
   - Save compact `.workflow/<id>/native-state.json` (`workflow_id`, `status`, `mode: "fast"`, `plan_sha256`, `artifacts`, `cost_report`) and emit the 5-section reply below.

## Execution — `orchestrated` Mode (`> 8` Files or Explicit Review)

1. **Preflight (1 Command)**: Run `validate.py --mode preflight --plan-path <plan_path>` and read only the plan file (do not pre-read target source files or extra skill docs in the parent).
2. **Single Persistent Worker (`OCR worker`, `low` effort)**: Spawn one visible worker to implement all writable in-scope items (code, tests, scripts, `docs/`), run only targeted `pytest`, and write `.workflow/<id>/worker-1.json`. Reuse the same worker ID for any fix (`max_worker_spawns: 2`).
3. **Final Validation Gate (1 Command)**: Run `validate.py --mode final --plan-path <plan_path> --workflow-id <id> --workflow-dir .workflow/<id> --exclude <preexisting_unrelated_paths>`.
4. **Single Persistent Read-Only Reviewer (`OCR review`, `low` effort)**: Spawn one visible read-only reviewer with the plan path, baseline commit, and `validation-1.json`. Do not export extra `pre-fix.diff`, `before-fix.json`, or `delta.diff` snapshot files in the parent—let the reviewer inspect `git diff` directly without rerunning validation commands. Do not run extra `validate.py --mode fingerprint` turns.
5. **Delta Fix Loop (`<= 2` Iterations)**: If blocking findings exist, message the same worker, run `validate.py --mode final` once (skip redundant `scoped` + `final` double runs), and message the same reviewer with the new `validation-N.json` and open finding IDs.
6. **Save State, Cost Report, and Mandatory Reply**:
   - Run `rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --compact --json-out .workflow/<id>/cost.json` (requesting unsandboxed read access when supported).
   - Save `.workflow/<id>/native-state.json` including `"plan_sha256"` and `"cost_report"`.

## Mandatory Final Reply Schema (Both Modes)

Every final reply (whether `completed`, `completed_with_blockers`, `blocked`, or `failed`) must include these five labeled sections in order—never omit `Cost`:

- `Status & Verdict`: `<id>`, `plan_sha256` (first 8 characters), mode (`fast` or `orchestrated`), run status, and review/self-check verdict.
- `Changed Files`: repository files created or modified by this run.
- `Validation`: final check status and `.workflow/<id>/validation-N.json` path.
- `Exclusions`: items excluded from the current plan only (`none` if the current plan had no excluded paths).
- `Cost`: `turns`, `uncached_in`, `cached_in`, `output` (`reasoning_out`), `total_tokens`, `api_est_usd` (`$X.XXXX`), and `.workflow/<id>/cost.json` (or `sandbox_blocked_logs` with `rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --details` if unsandboxed read access was denied).

## Autonomy and Recovery

- The parent owns the entire workflow; a child finishing is an immediate handoff to the next stage, not a reason to end the turn.
- If a plan item hits a host sandbox write lock, finish, validate, and review all remaining writable in-scope items first, then report `completed_with_blockers` listing only the locked path.
- Stop only for a concrete blocker, an exhausted fix budget (`max_fix_iterations: 2`), or a design ambiguity that requires user input. State the exact blocker and save `native-state.json` for resume.

### Worker Failure Recovery

When the worker exits, check the worktree. If it made no changes and reported no concrete technical blocker, retry once with the same worker. Give it a direct implementation assignment and state that the parent handles delegation.

If the retry leaves work unfinished, the parent must read the target files, preserve any partial changes, and complete all remaining writable items directly. Record the takeover in `.workflow/<id>/worker-1.json`. Stay in orchestrated mode. Run final validation and independent review. The parent must make any further fixes in step 5 and keep the same reviewer and fix limit.

Worker refusal, plan size, token estimates, and earlier failed attempts do not justify a `blocked` status. Never report `blocked` while an authorized implementation path remains available.
