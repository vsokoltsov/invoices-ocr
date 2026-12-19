---
name: orchestrator
description: Coordinate explicitly requested OCR delegation, independent review or selected workflow stages.
---

# Orchestrate OCR work

For an approved plan, follow [implement-plan](../implement-plan/SKILL.md) in delegated mode. Reuse an active attempt. For a single requested stage, dispatch only that role with its own scope and output contract. The parent owns delivery, state and validation. It may inspect files and implement directly at any time.

Use [config.json](config.json) for model preferences and fix limits. Load [host details](references/hosts.md) only as needed. Give every new agent an isolated context when supported. Send paths, phase IDs, baseline, relevant constraints, protected user edits and output location. Keep prior chats and tool logs out of the assignment.

1. Assign the current phase to one persistent [worker](../worker/SKILL.md). The parent handles delegation. Include user-facing documentation. Verify the actual worktree and record phase evidence. Continue through all phases.
2. On incomplete delivery or unavailable delegation, use `worker-exit` and immediately implement remaining tasks yourself. Preserve partial work. Follow [recovery](references/actions.md).
3. After successful final validation, dispatch one independent [reviewer](../code-review/SKILL.md). Reuse it for fixes. If independent review is unavailable, finish all other work and report that requirement accurately.
4. Run cost reporting through finalization. Keep routine progress short. Return only relevant findings and artifact paths.

Use a separate documentation assignment only for explicit standalone work.
