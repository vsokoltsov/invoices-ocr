# Native Orchestration

The active host session owns orchestration. Use the host's native subagent and messaging primitives, and keep the parent context lean by avoiding duplicate full-file reads in the parent session.

| Host | Spawn & Reuse Primitive | Model & Effort Selection |
| --- | --- | --- |
| Codex | Spawn once per role (`spawn_agent`) and send follow-up assignments or fixes to the same agent ID (`send_input`) while its context remains healthy. | Read `model` and `effort` from [config.json](config.json). For `"inherit"`, omit the model override so the child inherits the active session model (or use `fallback_model` if an explicit ID is required) and pass `effort` (`low` / `medium`). Use `delta_effort` for fix re-reviews. |
| Claude Code | Call `Agent` and resume the returned agent ID for follow-up fixes or delta reviews when supported. | Read `options.claude.model` (`haiku`, `sonnet`, `opus`) from the active profile. Pass effort only if exposed by the tool schema. |
| Antigravity | Call `invoke_subagent` once per role (`self` for worker, `research` for read-only reviewer) and reuse the returned `conversationId` via `send_message`. | Read `options.agy.model` (`flash`, `pro`, `inherit`) from the active profile. |

Use `default_profile` (`economy`) when the user does not name a profile. If the host cannot apply an explicit model or effort override, continue with host inheritance and record the effective setting in `native-state.json`.

## Token-Efficient Stage Flow

1. **Preflight (Parent, 1 Command, 0 Subagents)**:
   - Run:
     ```bash
     rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
       --mode preflight \
       --workflow-id <id> \
       --workflow-dir .workflow/<id>
     ```
   - Record `head_commit` and pre-existing modified or untracked user files (`changed_files` in `preflight-1.json`). Pass pre-existing unrelated paths via `--exclude` on later validation calls so user edits stay untouched.
   - On a fresh plan run, parse the plan file only; do not pre-read target codebase files in the parent session before dispatching the worker. Inspect existing source files in the parent only when resuming an interrupted `.workflow/<id>/native-state.json`.

2. **Implementation + In-Scope Documentation (1 Persistent Worker)**:
   - Dispatch **one** `OCR worker` subagent with the plan path (or explicit task scope), pre-existing user files to preserve, `.workflow/<id>/worker-1.json` output path, and the [worker skill](../worker/SKILL.md).
   - Include `docs/` updates (following [documentation](../documentation/SKILL.md)) in the same worker assignment whenever `fold_docs_into_worker` is enabled and the plan changes CLI flags, scripts, or user-facing behavior.
   - Require the worker to finish all assigned in-scope items in one pass without partial micro-handoffs, and forbid running the full repository `pytest` suite inside the worker (allow only targeted `pytest <touched_test_files> -q`).
   - Exclude host-protected `.agents/` paths from default worker implementation scope unless explicitly authorized by the user on a host that allows writing them. If any item hits a sandbox write restriction, finish all remaining writable in-scope items (including `docs/` and tests) before reporting `completed_with_blockers` with only the locked path.
   - If the worker stops early with incomplete items, message the **same** worker ID to finish remaining items rather than spawning cold workers. Respect `max_worker_spawns` (`2`).

3. **Two-Tier Deterministic Validation (Parent, `validate.py`)**:
   - Run the final validation gate once in the parent session before review:
     ```bash
     rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
       --mode final \
       --workflow-id <id> \
       --workflow-dir .workflow/<id> \
       --exclude <preexisting_user_paths>
     ```
   - If a check fails, send the failing check log path to the **same** worker, re-verify quickly with `--mode scoped`, and run `--mode final` once all scoped checks pass.

4. **Independent Review of Code, Docs, and Plan Coverage (1 Persistent Read-Only Reviewer)**:
   - Dispatch **one** read-only `OCR review` subagent using the profile's `reviewer` settings, giving it the [review skill](../review/SKILL.md), plan path (if any), baseline commit, latest `validation-N.json` path, and scoped diff.
   - Do not pass worker reasoning as evidence. Instruct the reviewer not to rerun lint, type-check, or pytest commands already recorded in `validation-N.json`.
   - Require JSON output containing `verdict` (`APPROVED`, `CHANGES_REQUESTED`, or `BLOCKED`), `findings`, and `verified_plan_items` (mapping each in-scope plan item to `completed` or `incomplete` with file evidence). Verify after review with `--mode fingerprint` that the worktree digest did not change.

5. **Delta Fix Loop (`max_fix_iterations: 2`)**:
   - On `CHANGES_REQUESTED` with blocking in-scope findings, send the blocking findings to the **same** worker thread.
   - After the fix, run `validate.py --mode scoped` (followed by `--mode final` once green), then message the **same** reviewer thread (`delta_effort: "low"`) with **only** the delta diff since the prior review, the new `validation-N.json`, and open finding IDs. Do not spawn a cold full-repository review or a separate `docs-review` subagent unless the original reviewer thread is unavailable.

6. **Standalone Documentation Stage (Optional)**:
   - Dispatch a separate `OCR documentation` subagent only when the user requested a docs-only stage or when `docs/` was excluded from the worker pass. Allow edits only under `docs/`, validate with `validate.py --mode fingerprint`, and verify `git diff -- docs/` in the existing reviewer thread (or parent when no reviewer was requested).

7. **End-of-Run Token and Cost Report (Parent, 1 Command)**:
   - After saving `native-state.json` (for completed, blocked, or failed runs), run:
     ```bash
     rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py \
       --workflow-id <id> \
       --details
     ```
   - Include the reported uncached input, cached input, output/reasoning tokens, and API-equivalent USD cost in the final reply. If the host sandbox blocks access to `~/.codex/sessions` or `~/.gemini/antigravity-cli/brain`, report that limit and print the exact one-line terminal command for the user.

## State, Resume, and Cleanup

- Keep a compact `.workflow/<id>/native-state.json` containing `schema_version`, `workflow_id`, `status`, `host`, `profile`, `plan`, `baseline_commit`, `preexisting_user_files`, `agents` (role, agent ID, model, effort), `fixes_used`, `latest_fingerprint`, and `artifacts`.
- On resume, read `native-state.json` and run `validate.py --mode fingerprint`. Reuse completed stages whose input fingerprint still matches; continue from the first incomplete stage.
- Keep `.workflow/<id>/` for active, failed, or blocked runs. After completion, the user can delete finished `.workflow/<id>/` directories.
