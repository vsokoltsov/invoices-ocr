# Host adapters

Select the configured profile and role. Respect the host tool schema and available models. Use inheritance if overrides are unavailable. Record actual thread IDs when exposed.

- Codex. Use `spawn_agent` with `fork_turns="none"` and a self-contained assignment. Omit inherited model names. Use supported `reasoning_effort` only when permitted. Use `send_message` for active work and `followup_task` to restart idle agents. Reuse an existing role after checking its status.
- Claude Code. Use Agent with the configured Claude option. Resume the returned agent ID when supported.
- Antigravity. Use the available worker or research role and resume its conversation.
- Pi. Use the configured `pi` option (`opencode-go/...` model and `thinking` level) from `config.json`. Pi has no built-in subagent tool. Run with `--host pi` and either implement directly (`--mode direct` or `--mode reviewed`), delegate via an installed subagent extension, or pass `--allow-routing` for isolated `pi -p --no-session` execution.

Use a persistent agent only within the same plan and role. Never ask a worker to coordinate other agents. Use the reviewer effort for the first review and delta effort for later checks.

## Isolated item routing

Only for an explicit request to use a separate Codex CLI or Pi CLI process, start with `--allow-routing` and `--host codex` or `--host pi`. Run `workflow.py run-item --id ID --route item` for one fresh isolated CLI thread. Use `--route escalated` after a stalled retry. On Codex, the CLI passes the configured `model` and `effort`. On Pi, the CLI passes `--no-session`, `--model` (`opencode-go/...`) and `--thinking` from `continuation.routes.<route>.pi`. Verify the report and diff before recording the item. On failure inspect partial edits and continue directly. Do not retry the same route. Use `--no-allow-routing` on start to revoke routing.

For complex ML work in isolated CLI mode choose the escalated route. For independent review use the continuation review model and effort when permitted. Otherwise inherit the host model. Use isolated context and read only current task lines, invariants and relevant source. Keep tool output below the configured soft limit unless evidence requires more. Prefer a fresh thread for a long new plan. Reload next after compaction.
