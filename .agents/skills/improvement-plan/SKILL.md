---
name: improvement-plan
description: >-
  Create an actionable, implement-plan-ready improvement plan from a
  /results-analysis report and its analysis_handoff.json artifact. Use this
  skill whenever the user asks to write a plan for further model, decoder,
  post-processing, or benchmark improvements based on experiment analysis
  results.
---

# OCR Experiment Improvement Plan Generator

Convert a completed [results-analysis](../results-analysis/SKILL.md) report and
its structured `analysis_handoff.json` into a concrete, evidence-backed plan
file ready for single-command execution via
[implement-plan](../implement-plan/SKILL.md).

## 1. Read Compact Analysis Inputs First (Do Not Re-Scan Raw CSVs)

1. Locate the target run section (`## Run N: <label>`) in
   `docs/reports/<model_name>_<run_date>.md` and its paired
   `docs/reports/assets/<model_name>_<run_date>/run_<N>_<slug>/analysis_handoff.json`.
   - If the user supplies a raw run directory that has not been analyzed yet,
     generate `analysis_handoff.json` first:
     ```bash
     rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py \
       <run_dir> \
       --handoff-json <scratch_or_asset_dir>/analysis_handoff.json
     ```
2. Read [docs/definitions_of_done.md](../../../docs/definitions_of_done.md) for
   the active `(family, task)` track (`bert`, `layoutlm`, or `mt5` across
   `invoice_body` or `line_items`).
3. Read only the repository source modules, tests, and `infra/scripts/` shell
   scripts implicated by the report's root causes. Do not re-parse gigabyte
   `word_predictions.csv` or `document_predictions.jsonl` exports when the
   report and `analysis_handoff.json` already provide the error decomposition.

## 2. Apply Benchmark Hierarchy and Stopping Rules

Order every proposed improvement strictly by cost, risk, and benchmark validity:

1. **Tier 1 — Offline Validation Post-Processing & Decoder Fixes (Zero Retraining)**:
   - Target selection, calibration, span reconstruction, or 2D row-clustering
     defects where candidate spans already exist (`Selection Error` or
     `row_grouping_errors`).
   - Require every decoder change to pass an offline **validation** replay gate
     (positive 95% paired bootstrap interval or `>= +1.00 pp` target metric gain
     on `validation`, zero reference leakage in inference, and no `> 0.50 pp`
     regression on companion field recall/ANLS) before changing default
     inference behavior. Never tune thresholds or rules on `test`.
2. **Tier 2 — Missing Cross-Model Control Baselines & Speed/Pipeline Infrastructure**:
   - Check unclosed cross-model gates in `docs/definitions_of_done.md` (for
     example `BERT — Line Items` for `test_entity_f1 - bert_items_test_entity_f1 >= 0.05`,
     or ClearML `pipeline` execution and mixed-precision training speedups).
   - Ensure every training and evaluation script under `infra/scripts/` enables
     full CLI diagnostics (`--diagnostic-dir`, `--model-debug-dir`,
     `--max-visualizations`, `--captum-steps`, `--save-last-checkpoint`,
     `--save-epoch-checkpoints`, `--calibrate-validation`).
3. **Tier 3 — Controlled Model / Supervision Retraining vs. Track Freeze**:
   - Check `plateau_triggered_vs_baseline` in `analysis_handoff.json` and
     `max_tuning_iterations_after_plateau <= 1` in `docs/definitions_of_done.md`.
   - When two consecutive architectural runs change primary `test_entity_f1` by
     `< 0.010` (or the post-plateau budget is already spent), **do not** schedule
     speculative architecture or hyperparameter sweeps. Freeze the model
     weights, carry Frozen-OCR and extractive-ceiling failures into the
     generative `mT5` track comparison, and allow retraining only if a concrete
     data/pipeline bug invalidated supervision.
   - Never propose language-specific regex anchors to mask model extraction
     errors.

## 3. Enforce the `/implement-plan` Compatibility Contract

Every plan produced by this skill must be directly executable by
`$implement-plan <plan_path>` without hitting sandbox blocks or ambiguity:

- **Zero `.agents/` Target Paths**: Never list files under `.agents/` as plan
  implementation targets (host sandboxes mount `.agents/` read-only during
  worker execution). If a skill script needs updating, note it outside the
  worker task list.
- **Separate Code Implementation from GPU Execution**: Scope all checkboxes to
  deterministic code, script, test, and `docs/` changes that a worker can verify
  locally. Place GPU training, offline checkpoint evaluation, and ClearML
  publication commands in a final **Post-Implementation Operator Runbook**
  section explicitly marked out-of-scope for `/implement-plan` workers.
- **Required Plan Structure**:
  1. **Context & Analysis Handoff Summary**: link the `/results-analysis` report
     section and `analysis_handoff.json`, state open DoD deficits sorted by
     gap, and state the plateau/retraining decision.
  2. **Validation Gate & Invariants**: exact validation acceptance thresholds,
     cohort/split SHA or document counts, and zero-leakage rules.
  3. **Ordered Implementation Phases**: numbered phases naming exact repository
     paths (`app/...`, `commands/...`, `infra/scripts/...`, `tests/...`,
     `docs/...`), class/method contracts, CLI flags, and expected behavior.
  4. **Verification Matrix**: targeted `pytest` test files and deterministic
     `validate.py` checks (`ruff check`, `ruff format --check`, `ty check`,
     `bash -n`).
  5. **Operator GPU / Benchmark Runbook (Excluded from Worker Scope)**: exact
     `infra/scripts/...` commands to run after `/implement-plan` finishes.

## 4. Save Location

- Save the plan to `docs/plans/<track>-<slug>.md` (or to the explicit plan/artifact
  path requested by the user) and print the one-line `$implement-plan <plan_path>`
  command to execute it.
