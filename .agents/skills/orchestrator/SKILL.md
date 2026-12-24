---
name: orchestrator
description: Coordinate explicitly requested OCR delegation, independent review or selected workflow stages.
---

# Orchestrate OCR work

For an approved plan, follow [implement-plan](../implement-plan/SKILL.md). Start with `--mode delegated --host HOST --no-allow-routing`. Use `codex`, `agy`, `claude` or `pi` for the current host. Supply the parent thread ID when available. Only replace `--no-allow-routing` with `--allow-routing` when the user explicitly requests isolated Codex CLI or Pi CLI execution. Reuse an active attempt. For a single requested stage, dispatch only that role with its own scope and output contract. The parent owns delivery, state and validation. It may inspect files and implement directly at any time.

Use [config.json](config.json) for model preferences and fix limits. Read [host details](references/hosts.md) before dispatch. Give every new agent an isolated context when supported. Send paths, phase IDs, baseline, relevant constraints, protected user edits and output location. Keep prior chats and tool logs out of the assignment.

For explicit CLI routing, follow the isolated item instructions in the host details instead of assigning a phase worker. Keep the native reviewer.

When the workflow returns `native_agent`, use the host tool in the same turn. The script only records state. Check the returned thread on the host before reuse. Spawn a native agent if the thread is absent or unavailable. Record each returned ID immediately with `next --id ID --role worker --thread THREAD` or `next --id ID --role reviewer --thread THREAD`. The response shows the current assignment until the parent records completion. Do not start a second agent for it. If the host hides IDs, keep the host handle and omit registration.

1. Assign the current phase to one persistent [worker](../worker/SKILL.md). The parent handles delegation. Include user-facing documentation. Verify the actual worktree and record all verified items together with `complete-phase --id ID --phase PHASE --evidence TEXT`. Include evidence for each item. Continue through all phases.
2. On incomplete delivery or unavailable delegation, use `worker-exit` and immediately implement remaining tasks yourself. Preserve partial work. Follow [recovery](references/actions.md).
3. After successful final validation, dispatch one independent [reviewer](../code-review/SKILL.md). Reuse it for fixes. If independent review is unavailable, finish all other work and report that requirement accurately.
4. Run cost reporting through finalization. Keep routine progress short. Return only relevant findings and artifact paths.

Use a separate documentation assignment only for explicit standalone work.
