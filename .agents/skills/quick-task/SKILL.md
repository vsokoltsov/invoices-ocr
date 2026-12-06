---
name: quick-task
description: Run a low-cost Codex worker for a self-contained repository question or small edit, such as finding a CLI command or changing one option. Use when the task needs little planning.
---

# Quick task

Pass the user's request and any necessary context directly to the launcher. Use `ask` for questions, including requests to show commands. Use `edit` for requested changes. The worker inspects the repository, does the work, and verifies its edits.

From the repository root, run the launcher once with the task as one literal argument. For example:

```sh
.agents/skills/quick-task/scripts/run ask 'Which command runs the project type checker?'
```

Wait for the worker and return its final answer. If it fails, report the error. Leave planning and repository inspection to the worker. A user can also run the launcher directly from a shell to skip the orchestrator.
