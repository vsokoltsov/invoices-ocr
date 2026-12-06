---
name: orchestrator
description: Run selected OCR workflow stages from a plan or saved state, with bounded retries and durable artifacts.
---

# Orchestrator

Use this skill to coordinate a requested subset of worker, validation, and review stages. Each role skill is also a standalone entry point. Read the [workflow guide](README.md) for supported commands, scopes, state files, and limits.

Accept a plan path or URL when implementation is selected. Review and validation can start without a plan when their scope is clear. Resume from a saved `state.json` when supplied. If inputs are ambiguous, record the gap and ask; do not invent a goal or run unselected stages.

Use `--stages` to run a partial workflow and `--start-at` to select its starting stage. Review-first fixes require `--mode review-fix --allow-fixes`; without the explicit fix flag, return findings and stop. Keep retries within the configured shared limit. Resume only stages that are incomplete or stale, and report the last completed stage, open findings, and next stage.

The runner uses deterministic code for orchestration and validation. The parent model is selected by the host application; child model selection is limited to the configured, verified adapters. Do not claim a provider switch that the runner did not execute.

Stop on failed, blocked, stale, or invalid results. Report the exact scope, completed stages, verdict, open findings, check results, and artifact paths. Do not commit, push, publish, or deploy.
