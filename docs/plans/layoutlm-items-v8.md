# LayoutLMv3 Line Items v8 — Calibration Guardrails, Validation-Only Checkpoint Recovery, and Final Post-Plateau CRF Balance

## 1. Evidence

- **Analyzed run**: [layoutlm_items_v4_20261221_115859](../../data/interim/layoutlm_items_v4_20261221_115859/output/test_metrics.json) (epoch `8` selected by `document_hybrid`, post-training calibrated to `o_bias = [-0.4, -0.4, 0.0]`, `min_selection_confidence = 0.40`, published to ClearML `layoutlmv3-items-best` via task `a51babdfdba14df5956fbf30ace1e507`; uncalibrated epoch checkpoints preserved in `output/checkpoints/epoch_08.pt` and `output/checkpoints/epoch_10.pt`).
- **Analysis report and handoff**: [layoutlmv3-base_2026-12-21.md](../reports/layoutlmv3-base_2026-12-21.md#run-2-layoutlm_items_v4_20261221_115859) and [analysis_handoff.json](../reports/assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/analysis_handoff.json).
- **Open Definition of Done deficits** ([docs/definitions_of_done.md](../definitions_of_done.md#line-items-1), ordered by remaining gap on `layoutlm_items_v4_20261221_115859` `n = 433`):
  1. `bipartite_row_f1_2d`: `0.5002` (`0.5042` under `accounting_v2`; `0.5083` on `items-v6.KfUTPL`; `0.5160` on Dec 17 `v3`) vs. `>= 0.7300` (deficit **`0.2298`**).
  2. `item_description_mean_anls`: `0.7068` (`0.7476` / `0.7543` on uncalibrated `v4` validation epochs `8` / `10`) vs. `>= 0.8800` (deficit **`0.1732`**).
  3. `spatial_occurrence_f1`: `0.7268` (`0.7515` on uncalibrated `v4` validation epoch `8`) vs. `>= 0.8300` (deficit **`0.1032`**).
  4. `test_entity_f1`: `0.8096` (`0.8110` on Dec 18; `0.8174` on Dec 17 `v3`) vs. `>= 0.8300` (deficit **`0.0204`**).
  5. `numeric_columns_entity_f1`: `0.8330` (`0.8364` on Dec 18; `0.8391` on Dec 17 `v3`) vs. `>= 0.8500` (deficit **`0.0170`**).
  6. `item_description_f1`: `0.7639` (`0.7981` on uncalibrated `v4` validation epoch `8`; `0.7896` **PASS** on Dec 17 `v3`) vs. `>= 0.7800` (deficit **`0.0161`**).
- **Explicit `UNMEASURED` and verified invariant gates**:
  - `test_entity_f1 - bert_items_test_entity_f1 >= 0.05`: **`UNMEASURED`** (external `BERT — Line Items` track has no vendor-disjoint 4-entity export; excluded from this `LayoutLMv3`-only plan).
  - Verified from `v4` artifacts: `use_official_split = True`, `random_seed = 42`, `window_stride = 128`, `use_xy_cut = False` (`reading_order = "no-xy-cut"`), `invalid_bio_rate = 0.0000 <= 0.001`, `train_val_vendor_overlap = 0.00`, and `reference_leakage_in_inference = 0`.
- **Root-cause evidence**:
  - **Uncalibrated `v4` weights beat `v3`, then post-training `o_bias = [-0.4, -0.4, 0.0]` degraded recall**: On the `450` validation documents at `o_bias = [0, 0, 0]`, `v4` Epoch `8` (`79.32%` entity F1, `79.81%` description F1, `46.96%` row F1, `75.15%` spatial F1, `74.76%` ANLS, `1,183` complete rows) and Epoch `10` (`47.16%` row F1, `75.43%` ANLS, `1,193` complete rows) exceeded both Dec 17 (`46.66%` row F1, `71.83%` ANLS, `1,140` rows) and Dec 18 (`46.32%` row F1, `72.44%` ANLS, `1,169` rows).
  - **Pipeline Defect 1 — Double-bias marginal deflation**: `GroupedBIOCRF.decode` (`app/extraction/layoutlm/crf.py:353`) and `GroupedBIOCRF.marginals` (`app/extraction/layoutlm/crf.py:446`) both subtract `o_bias`. At `o_bias = [-0.4, -0.4, 0.0]`, `"O"` receives `+0.40` during Viterbi decoding and `+0.40` again during marginal probability computation, deflating surviving span confidences before `min_selection_confidence = 0.40` filters `cells` (`ITEM_AMOUNT_GROSS` recall dropped `-6.75 pp` from `84.49%` to `77.74%`, `items.total_price` cell misses jumped `+64` from `157` to `221`).
  - **Pipeline Defect 2 — Missing companion guards in `LayoutLMValidationCalibrator`**: `app/extraction/layoutlm/calibration.py:131` guarded only `entity_f1` (`<= 0.005` loss) and omitted `spatial_occurrence_f1`, `bipartite_row_f1_2d`, and `item_description_mean_anls`. Macro `1.00` scores on empty/net-only documents (`net_only` test row F1 gained `+12.01 pp` to `45.89%`; `net_gross_column_swaps` dropped `-50` from `262` to `212`) masked `-3.15 pp` row F1 and `-3.49 pp` spatial F1 recall losses on `gross_or_mixed` invoices (`330` docs).
  - **Training Defect 3 — Implicit `40%` `"O"` loss discount**: `LayoutLMTraining` (`app/pipelines/layoutlm/training.py:129,145`) defaults `head_background_weights` to `(0.60, 0.60, 0.60)` when `background_weight` is `None`, systematically teaching line-item CRF heads to under-predict `"O"` (`val P = 76.06%` vs. `R = 82.86%`).
- **Plateau and tuning budget decision**:
  - Verified architectural pair `v3 -> v4` (`items-v6.KfUTPL` -> `layoutlm_items_v4_20261221_115859`) yielded `delta = -0.0014 < +0.010` (`plateau.eligible = true`, **`plateau.triggered = true`**).
  - Under `max_tuning_iterations_after_plateau <= 1` ([docs/definitions_of_done.md](../definitions_of_done.md#shared-benchmark-invariants)), **zero-retraining validation replay and calibration recovery on saved `v4` (`epoch_08.pt`, `epoch_10.pt`) and `v3` (`Dec 17`) checkpoints execute first**, followed by **at most `1` final post-plateau architectural training run (`v5`, `1 / 1` budget)** with unweighted `"O"` CRF loss (`background_weight = 1.0`), after which **`LayoutLMv3 — Line Items` freezes**.

## 2. Invariants

- **Cohort and split identity**:
  - Accepted split membership remains locked to `4,890` documents (`train = 4,007`, `val = 450`, `test = 433`, `train_val_vendor_overlap == 0.00`) by default so `summarize_run.py` preserves `comparison.eligible == True`.
  - If `--recover-partial-train` is tested in an optional validation-only ablation, `val = 450` and `test = 433` remain `100%` identical (`train_val_vendor_overlap == 0.00`) and full-manifest comparison is marked `INCOMPARABLE`.
- **Checkpoints and active control**:
  - Prediction contract remains `version = 3` (`preserve_single_anchor_descriptions = True`, `omit_confirmed_net_amount = False`).
  - Recoverable saved candidates for validation-only selection (`n = 450`): `layoutlm_items_v4_20261221_115859/output/checkpoints/epoch_08.pt` (`o_bias = [0, 0, 0]`), `layoutlm_items_v4_20261221_115859/output/checkpoints/epoch_10.pt` (`o_bias = [0, 0, 0]`), `layoutlm_items_v3_20261217_193902/output/best.pt` (`Dec 17`), and `layoutlm_items_v3_20261218_120411/output/best.pt` (`Dec 18`). Checkpoints with `o_bias = [0, 0, 0]` evaluated without `--calibrate-validation` MUST remain bit-for-bit deterministic.
- **Validation acceptance and companion guards**:
  - Primary validation selection score: `0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d` on `val` (`n = 450`).
  - In `LayoutLMValidationCalibrator`, a non-zero line-item `o_bias` vector is accepted over `initial_o_bias` **only if** (a) validation `bipartite_row_f1_2d` improves by `>= +0.010` (`+1.00 pp`) with a paired 95% bootstrap confidence interval lower bound `> 0.0` (via `ValidationReplay` / per-document row-F1 deltas), and (b) no companion metric (`entity_f1`, `spatial_occurrence_f1`, `bipartite_row_f1_2d`, `item_description_mean_anls`) drops by `> 0.005` (`0.50 pp`) relative to `initial_o_bias` at its best confidence threshold. Otherwise `initial_o_bias` is retained.
  - Promoting the final `v5` (`1 / 1` post-plateau) checkpoint over the Stage-A validation winner requires higher validation hybrid score and `>= +0.010` validation gain on `entity_f1` or `bipartite_row_f1_2d` with no companion validation drop `> 0.005`.
- **Leakage, language, and workspace boundaries**:
  - `reference_leakage_in_inference == 0`; zero language-specific regex rules; zero edits under `.agents/`; zero `BERT` implementation tasks.
- **Rejection and freeze behavior**:
  - Validation-only comparisons (`--validation-only`) MUST NOT load or score held-out `test` or publish to ClearML. Held-out `test` is evaluated once for the Stage-A recovered checkpoint (to repair ClearML `layoutlmv3-items-best`) and at most once if `v5` passes the validation promotion gate, after which the `LayoutLMv3 — Line Items` track is **frozen**.

## 3. Implementation

### Phase 1 — Unbiased Span Marginals, Calibration Companion Guards, and Validation-Only Checkpoint Selection

- [ ] **1.1 Prevent negative `o_bias` marginal double-deflation and enforce paired + companion guards in `LayoutLMValidationCalibrator`.** In `LayoutLMEvaluation.update` (`app/extraction/layoutlm/evaluation.py`), when `crf is not None`, `any(path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY)`, and `crf.o_bias` contains any negative entry, pass `o_bias=tuple(max(0.0, value) for value in crf.o_bias)` to `crf.marginals(logits, batch["word_ids"], o_bias=...)` so negative `o_bias` prunes weak spans once during Viterbi `crf.decode` without deflating surviving span confidences a second time (leaving Invoice Body and `o_bias >= 0` checkpoints unchanged). In `LayoutLMValidationCalibrator` (`app/extraction/layoutlm/calibration.py`), for `line_items` (`self.model.layout.party_head_indices == ()`): narrow the per-head search grid to `(current[head], -0.24, -0.16, -0.08, 0.00, 0.08, 0.16, 0.24)`; evaluate `bias_trials` containing `initial_o_bias`, `current`, and half-step `tuple(round(v * 0.5, 4) for v in current)` across `confidence_values`; extend `_select_confidence` to return per-document row F1 scores along with `entity_f1`, `bipartite_row_f1_2d`, `spatial_occurrence_f1`, and `item_description_mean_anls`; and select a non-initial `(bias, conf)` over `(initial_o_bias, initial_conf)` only when validation hybrid score improves, mean per-document `bipartite_row_f1_2d` gain is `>= 0.010` with a deterministic 1,000-sample paired bootstrap (`seed = 42`) 95% lower bound `> 0.0`, and none of `entity_f1`, `bipartite_row_f1_2d`, `spatial_occurrence_f1`, or `item_description_mean_anls` drops by `> 0.005` relative to `(initial_o_bias, initial_conf)`.
- [ ] **1.2 Add `--validation-only` evaluation mode for zero-test-leakage checkpoint comparison.** Add `eval_validation(self, train_result: TrainingResult, dataloaders: dict[str, DataLoader], *, timings: StageTimings | None = None) -> EvaluationResult` to `EvaluateTraining` in `app/pipelines/layoutlm/evaluate.py`: run optional `calibrate_validation` on `dataloaders["val"]`, score `dataloaders["val"]` with `inspection_artifacts` pointing to `self.artifacts.diagnostics_dir / "validation"` (when `diagnostics_dir` is set), write `self.artifacts.output_dir / "validation_metrics.json"`, optionally run `LayoutLMModelDebugger` into `Path(self.model_debug_dir) / "validation"`, and never access `dataloaders["test"]`. Add `--validation-only` (`action="store_true"`) to `evaluate layoutlm` in `commands/cli.py`: reject `--validation-only` combined with `--publish-clearml` or `--items-v6-raw` (`ValueError`), build only the `"val"` DataLoader (`pipeline.loader_step.create_loader(prepared.records.val, training=False)`), call `pipeline.evaluation_step.eval_validation(...)`, and print `result.metrics_path`. Add `VALIDATION_ONLY="${VALIDATION_ONLY:-0}"` to `infra/scripts/layoutlm/evaluate_items.sh` (appending `--validation-only` when `1`).
- [ ] **1.3 Phase 1 tests.** Extend `tests/extraction/layoutlm/test_calibration.py`, `tests/extraction/layoutlm/test_evaluation.py`, `tests/commands/test_layoutlm_cli.py`, and `tests/commands/test_predict_items_script.py` to verify that (a) negative `o_bias` on line items decodes Viterbi with negative `o_bias` while computing `crf.marginals` with clamped `0.0` `o_bias`, (b) `LayoutLMValidationCalibrator` rejects a negative `o_bias` candidate that improves empty-doc row F1 or window F1 when `spatial_occurrence_f1` or `item_description_mean_anls` drops by `> 0.005` or paired row-F1 gain is `< 0.010`, (c) Invoice Body calibration keeps its exact `16` decode and `1` marginal call counts, and (d) `evaluate layoutlm --validation-only` writes `validation_metrics.json`, refuses `--publish-clearml`, and never builds or evaluates `test`.

### Phase 2 — Unweighted Line-Item CRF Background Loss (`1 / 1` Final Post-Plateau Budget) and Track Freeze Gate

- [ ] **2.1 Default line-item grouped training to unweighted `"O"` background loss (`1.0`) unless explicitly overridden.** Update `LayoutLMTraining.train` in `app/pipelines/layoutlm/training.py`: when `self.background_weight is None` and `self.head_background_weights is None`, check `line_items = any(path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY)`. Keep the existing `0.60` background weight and `(0.60,) * len(self.model.layout.groups)` `head_weights` for Invoice Body (`not line_items`), and use `1.0` (unweighted `criterion` with `weights = None` and `head_weights = None`) for `line_items` so grouped CRF negative log-likelihood does not discount `"O"` tokens by `40%` unless `--background-weight` is explicitly passed on the CLI.
- [ ] **2.2 Update `train_items.sh` for the single final `v5` post-plateau run and document the track freeze gate.** Update `infra/scripts/layoutlm/train_items.sh` to use `PREPROCESSED_PARQUET="${PREPROCESSED_PARQUET:-./data/interim/docile-layoutlm-items-v4.parquet}"` (reusing the compatible `21`-entity `v4` Parquet when present), `RUN_NAME="${RUN_NAME:-layoutlm_items_v5_$(date +%Y%m%d_%H%M%S)}"`, optional `BACKGROUND_WEIGHT` override (omitting `--background-weight` by default so `LayoutLMTraining` uses the new `1.0` line-item default, while passing `--background-weight "${BACKGROUND_WEIGHT}"` when set), and preserve all full diagnostic and checkpoint flags (`--diagnostic-dir`, `--model-debug-dir`, `--debug-max-samples 8`, `--max-visualizations 16`, `--captum-steps 16`, `--save-last-checkpoint`, `--save-epoch-checkpoints`, `--calibrate-validation`). Update `docs/cli.md` and `docs/models/layoutlm.md` to document `--validation-only`, `VALIDATION_ONLY`, the `1.0` line-item default background weight, the `v4` (`2026-12-21`) validation-vs-calibration findings, and the mandatory `max_tuning_iterations_after_plateau == 1` freeze gate after `v5`.
- [ ] **2.3 Phase 2 tests.** Add unit tests in `tests/extraction/layoutlm/test_training.py` and `tests/commands/test_predict_items_script.py` verifying that (a) `LayoutLMTraining` uses `1.0` unweighted background loss by default for `ITEM_FIELD_TO_ENTITY` schemas, (b) `LayoutLMTraining` preserves `(0.60, 0.60, 0.60)` default `head_background_weights` for Invoice Body schemas, (c) explicit `background_weight=0.75` overrides the line-item default, and (d) `evaluate_items.sh` passes `--validation-only` iff `VALIDATION_ONLY=1`.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/extraction/layoutlm/test_calibration.py tests/extraction/layoutlm/test_evaluation.py tests/extraction/layoutlm/test_training.py tests/commands/test_layoutlm_cli.py tests/commands/test_predict_items_script.py`
- `rtk bash -n infra/scripts/layoutlm/evaluate_items.sh infra/scripts/layoutlm/evaluate_body.sh infra/scripts/layoutlm/train_items.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

Model execution, real-data checkpoint comparison, and ClearML publication are excluded from `$implement-plan` implementation and executed manually on GPU afterward:

1. **Stage A — Zero-retraining validation-only selection across saved `v4` (`epoch_08.pt`, `epoch_10.pt`) and `v3` (`Dec 17`) checkpoints**:
   ```bash
   # Score saved uncalibrated v4 epoch 8 and epoch 10 on validation only (zero test exposure):
   for ep in 08 10; do
     CHECKPOINT_PATH=./data/interim/layoutlm_items_v4_20261221_115859/output/checkpoints/epoch_${ep}.pt \
     DATASET_PATH=./data/interim/docile-layoutlm-items-v4.parquet \
     OUTPUT_DIR=./data/interim/layoutlm_items_v4_20261221_115859/val_check_ep${ep}/output \
     VALIDATION_ONLY=1 CALIBRATE_VALIDATION=1 \
       bash infra/scripts/layoutlm/evaluate_items.sh
   done
   ```
   Select the single checkpoint with the highest `validation_metrics.json` hybrid score (`0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d`), then run held-out `test` evaluation and ClearML publication (`VALIDATION_ONLY=0 PUBLISH_CLEARML=1`) **once** to replace the over-pruned `[-0.4, -0.4, 0.0]` ClearML `layoutlmv3-items-best` model.

2. **Stage B — Final (`1 / 1` post-plateau budget) `LayoutLMv3` Line-Items `v5` run with unweighted `"O"` CRF loss, then mandatory track freeze**:
   ```bash
   # Train locally without automatic ClearML overwrite so validation gates promotion first:
   EXECUTION_MODE=direct RECOVER_PARTIAL_TRAIN=0 \
     bash infra/scripts/layoutlm/train_items.sh
   ```
   Promote and publish `v5` (`PUBLISH_CLEARML=1`) **only** if its `validation_metrics.json` beats the Stage-A control by `>= +1.00 pp` on `entity_f1` or `bipartite_row_f1_2d` with no companion validation loss `> 0.50 pp`. Regardless of outcome, **freeze `LayoutLMv3 — Line Items`** (`max_tuning_iterations_after_plateau == 1`) as the multimodal extractive table baseline and transition to **`mT5 — Line Items`**.
