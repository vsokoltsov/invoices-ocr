---
name: orchestrator
description: Run selected OCR workflow stages with visible, native subagents in Codex, Claude Code, or Antigravity.
---

# Orchestrator

Coordinate the selected stages in the active host session. Read [native orchestration](native.md) for dispatch, model selection, state, and resume. Each role skill also has a standalone entry point.

Use the host's calling tool for every worker and reviewer, including fixes and repeat reviews. In Codex call the native spawn tool. In Claude Code call `Agent`. In Antigravity call `invoke_subagent`. Give each call a role and stage label. Wait for the host to report completion before handing off to the next stage.

Run validation through deterministic commands. Use the Python runner's `validation` command for this stage. In native mode, never call the runner's `orchestrate`, `worker`, or `review` commands, or launch another agent CLI in a shell. Those processes do not register subagents in the current host session.

If the native tool or requested model is unavailable, report the gap. A headless run is a separate mode the user can explicitly request. See the [headless guide](README.md).

Preserve the selected stage order, fix scope and budget, and current validation and review evidence. Report the scope, native role calls, verdict, open findings, check results, and artifact paths.
