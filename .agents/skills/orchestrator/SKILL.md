---
name: orchestrator
description: Run selected OCR workflow stages with visible, native subagents in Codex, Claude Code, or Antigravity.
---

# Orchestrator

Coordinate the selected OCR workflow stages in the active host session with minimal token overhead. Read [native orchestration](native.md) and [config.json](config.json) for subagent reuse, model selection, deterministic validation, and state persistence.

## Core Rules

1. **Always Use Visible Native Subagents (Two Persistent Threads by Default)**:
   - Never implement code or perform review inline in the parent session. Always dispatch native subagents (`spawn_agent` in Codex, `invoke_subagent` in Antigravity, `Agent` in Claude Code) with clear role labels (`OCR worker`, `OCR review`, `OCR documentation`) so every agent stream is visible in the host UI.
   - Use **one persistent worker** for implementation, documentation updates in scope, and review fixes.
   - Use **one persistent independent read-only reviewer** for combined code, documentation, and plan-coverage review, plus delta re-review after fixes.
   - Message existing subagents (`send_input` in Codex, `send_message` in Antigravity, or native resume in Claude Code) instead of spawning cold subagents for each sub-item or fix. Spawn a second worker (`max_worker_spawns: 2`) only after a crash or context limit.
2. **Model and Effort Discipline**:
   - Default to the `economy` profile in [config.json](config.json). When `"model": "inherit"` is set, keep the user's active session model at `low` effort rather than escalating child agents to `high` effort.
   - Use `delta_effort` (`low`) on repeat review turns that check fixes.
3. **Single-Command Deterministic Validation**:
   - Run [validate.py](scripts/validate.py) directly in the parent session (`--mode preflight` once, and `--mode final` once per implementation/fix pass; skip redundant `--mode scoped` + `--mode final` double runs and extra `--mode fingerprint` turns). Do not write throwaway diff, snapshot, or hashing files in `.workflow/`.
4. **Combined Documentation Handling**:
   - When an implementation plan includes CLI or user-facing changes, fold `docs/` updates into the worker's single implementation pass and verify them in the main independent review. Dispatch a separate [documentation](../documentation/SKILL.md) subagent only when documentation was excluded from worker scope or requested standalone.
5. **End-of-Run Token and Cost Summary**:
   - Before writing the final reply for any completed, blocked, or failed run, execute `rtk uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --compact --json-out .workflow/<id>/cost.json` in the parent session (requesting unsandboxed read access for this single read-only command when supported by the host so `~/.codex/sessions`, `brain/`, and `~/.claude/projects` are readable).
   - Record `"cost_report"` in `.workflow/<id>/native-state.json` and always include the `Cost` section (`turns`, token breakdown, `api_est_usd`, and `cost.json` path, or `rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py --workflow-id <id> --details` when sandbox-blocked) in the final reply.
6. **Cleanup**:
   - Preserve `.workflow/<id>/` while a run is active, failed, or blocked. After a successful run, the user can delete that run's `.workflow/<id>/` directory once they no longer need its logs.
