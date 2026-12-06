---
name: codex-worker
description: >-
  Delegate scoped code changes, refactorings, and test updates in this
  repository to the local Codex CLI (`codex exec`). Use this skill when the
  user asks to implement changes with Codex, run Codex from Antigravity, or use
  Antigravity for planning and review while Codex edits files.
---

# Codex Worker Delegation

Use `codex exec` as a non-interactive implementation worker while keeping
planning, architectural review, and verification in Antigravity.

## 1. Write the Task Brief (Sandboxed)

Create a self-contained task file at `/tmp/codex_brief.md` using `write_file`
(do not write temporary briefs inside the repository). Include:

1. **Objective**: Clear description of the behavior to add or change.
2. **Scope**: Exact files to modify and files that must remain unchanged.
3. **Project Rules**:
   - Follow `AGENTS.md` (class-based components, explicit boundaries,
     ASD-STE100 docstrings without historical notes, behavioral pytest tests).
   - Never read `reference_json`, gold boxes, or reference text inside
     inference or post-processing code.
   - Never tune thresholds on the `test` split.
4. **Verification**: Exact test and check commands Codex must pass before
   finishing (`uv run pytest <paths>`, `uv run ruff check .`, `uv run ty check .`).

## 2. Run `codex exec` (Prefix-Matchable Command)

Keep the command free of backticks, `$VAR` expansions, command substitutions,
pipes, redirections, and multiline strings so Antigravity's one-time
"Always allow" prefix approval stays valid across invocations.

Run with `BypassSandbox: true` (required for `~/.codex` credentials and OpenAI
API access), `WaitMsBeforeAsync: 5000`, and `NotificationTimeoutSeconds: 180`:

```bash
rtk proxy codex exec -C /Users/vadim.sokoltsov/learning/ocr -s workspace-write -a never -o /tmp/codex_last_message.md "Read /tmp/codex_brief.md and implement the task."
```

Optional flags when needed:
- Add `--worktree` only when running parallel tasks that touch overlapping files.
- Add `-m <model>` only when the user requests a specific Codex model.

Do not poll while `codex exec` runs in the background; wait for the completion
notification.

## 3. Verify Results in Antigravity (Sandboxed)

After `codex exec` finishes, run all checks with `BypassSandbox: false`:

1. Read `/tmp/codex_last_message.md` for Codex's summary.
2. Inspect the workspace diff:
   ```bash
   rtk git status
   rtk git diff
   ```
3. Run static analysis and tests:
   ```bash
   rtk uv run ruff check .
   rtk uv run ty check .
   rtk uv run pytest -q
   ```
4. Apply the `code-review` skill to audit domain invariants before
   reporting completion.
