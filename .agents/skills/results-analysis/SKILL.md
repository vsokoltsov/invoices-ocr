---
name: results-analysis
description: Analyze OCR experiments, compare eligible checkpoints, diagnose fields, and produce reports or planning handoffs.
---

# Analyze experiment artifacts

Run `rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py RUN` from the repository root. Start with the requested output. Reuse an existing handoff when it already answers the question.

- `--mode summary` returns compact metrics and eligibility.
- `--mode diagnose --field NAME` limits examples and field counts.
- `--mode report --reports-dir docs/reports` appends a numbered section and writes plots and a planning handoff. Use `--model-name`, `--run-date` or `--run-label` when needed. Use `--handoff-json PATH` for a standalone handoff.

Pin the selected validation checkpoint with `--epoch N` and optional `--baseline-dir DIR --baseline-epoch N`. Confirm diagnostic split, selected checkpoint, accepted IDs, support and contract semantics. Use `--architectural-pair` only for verified consecutive architectural training runs. Preserve unknown or incomparable results. Disclose repeated test use. Never select changes on test.

Read only the relevant [body](references/invoice-body.md) or [item](references/line-items.md) checks. Verify inferred family and task. Use `--family` and `--task` when exports lack metadata. Explain any missing evidence before reading more raw data. Limit examples and avoid full CSV output.

For reports, inspect the generated section. Add evidence-backed root causes, limitations and prioritized actions for validation replay, control baselines, pipeline or training fixes, or track freeze. Link the handoff and preserve previous sections. Keep rare field support visible and avoid conclusions from fewer than 20 spans alone.
