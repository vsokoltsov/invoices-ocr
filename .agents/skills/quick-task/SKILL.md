---
name: quick-task
description: Answer a narrow repository question or make a small isolated edit directly.
---

# Quick task

Use a focused search or read in the current session. Make requested edits directly and follow project checks. Report the answer or change briefly.

Use `.agents/skills/quick-task/scripts/run ask 'question'` or `run edit 'task'` only for an explicitly requested separate worker or standalone terminal use. Pass a literal argument. The launcher reads the quick task profile from orchestrator configuration. Set `QUICK_TASK_HOST=pi` to run with the configured Pi `opencode-go` model instead of Codex. If it fails, inspect the worktree and finish directly when possible.
