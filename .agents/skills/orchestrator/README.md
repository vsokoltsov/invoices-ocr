# OCR workflows

Run commands from the repository root using Python 3.12 or later. The controller uses the standard library and launches project checks through uv. See [implementation](../implement-plan/SKILL.md), [host adapters](references/hosts.md) and [recovery](references/actions.md).

```bash
rtk python3 .agents/skills/orchestrator/scripts/workflow.py start --plan docs/plans/layoutlm-items-v6.md
rtk python3 .agents/skills/orchestrator/scripts/workflow.py status --id plan-613f13c1
```

The controller records evidence. The active agent executes the returned action. A CLI cannot force a stopped session to resume. Direct delivery uses self-checks. Reviewed delivery adds independent review. Explicit delegated delivery adds a worker. Risk terms and multiple phases select reviewed delivery automatically. Override with a stricter mode when needed.

Each .workflow/ID contains native-state.json, manifest.json, numbered validation logs, review evidence and cost.json. Start resumes matching state. A fresh attempt archives prior state. The manifest indexes phase items and source lines. Treat the approved Markdown as authoritative. Unnumbered plans without checkboxes use a single plan task.

Run validate.py with --compact and optional --reuse. Scoped validation accepts --tests. Final validation covers full lint, types and pytest plus changed Python formatting and individual shell checks. Reuse assumes unchanged external inputs. Omit --reuse when dependencies or external data change.

Run cost_report.py --workflow-id ID --compact or --details. Select --attempt N for archived attempts. Use --host all to inspect every provider. Thread IDs and attempt times narrow attribution. Stage costs are estimates from event boundaries. Without IDs, matching is approximate. Missing logs do not establish zero cost. Pricing is an estimate and can be overridden with --pricing-json.

Keep .workflow/ID until its evidence is no longer needed.

## Native agents

Use `$orchestrator docs/plans/layoutlm-items-v6.md` in the host session. The parent uses the native agent tools for the worker and reviewer. The host controls visibility. A shell invocation alone cannot create a native agent.

The workflow returns `native_agent.role` and `native_agent.thread` when the host must dispatch or resume work. The parent records each host ID with `next --id ID --role ROLE --thread THREAD`. Use `status --id ID` to see current threads. A different parent or host starts with fresh role bindings. Prior IDs remain available for cost attribution.

Use isolated CLI routing only on explicit request. It starts a separate Codex process. To return to native delegation, resume the delegated attempt with `--no-allow-routing`. A mode change requires a fresh attempt. Inspect the worktree first.

## Persistent implementation

For a multi-phase task, start a fresh Codex thread. Select medium effort if available. Request a native Goal explicitly, for example:

```text
/goal Use $implement-plan docs/plans/layoutlm-items-v6.md. Resume plan-613f13c1, complete all 13 items, validate, obtain independent review and finalize. Keep the operator runbook excluded.
```

For ordinary skill calls, review the project hooks with /hooks before opting into hook continuation. Use a trusted project at the repository root. The Stop handler only applies to a bound thread and attempt. UserPromptSubmit and Interrupt disarm it. It asks for one concrete edit, then an isolated retry and an escalated retry when authorized. Four stalled turns, eight continuations or 30 minutes pause the hook by default. These bounds limit retries, not the cost of an individual turn. A native Goal uses its own host budget.

Use `status --id ID` for progress. A new task has an item, plan_line, targets and remaining count. Existing phase checkpoints stay valid. Run `complete-item --id ID --item 1.1 --evidence 'file:line and outcome'` after each verified change. Use complete-phase only for an entire verified phase. Model routing is opt-in. The parent stays on the model selected in Codex.
