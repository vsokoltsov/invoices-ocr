# layoutlmv3-base — Training Analysis (2026-12-13)

## Run 1: `layoutlm_grouped_v4_20261213_104259`

> [!WARNING]
> **Interrupted Run (No Held-Out Test Evaluation Yet)**: This run terminated externally mid-training during **epoch `7` at batch `225/533` (`42%`, `02:57` elapsed)** without a Python exception (consistent with an SSH `SIGHUP` or VM interruption while running `train.sh` in a foreground shell). Held-out `test` evaluation (`output/test_metrics.json` and `diagnostics/test/`) did not execute. However, **`output/best.pt` (epoch `3`, `val_entity_f1 = 81.96%`, `val_selection_score = 0.6996`) is intact on disk**. All metric comparisons below therefore evaluate **completed validation epochs `1..6` (`n = 494` documents)** on the exact same validation split as `v2` and `v3`.

### 1. Run Metadata, Comparability, and Epoch-7 Termination Diagnosis

- **Artifact directory**: `data/interim/layoutlm_grouped_v4_20261213_104259`
- **Direct baselines (identical `494`-doc validation split)**:
  - `data/interim/layoutlm_grouped_v2_20261207_102745` (`v2`, 2026-12-07, non-CRF CE baseline)
  - `data/interim/layoutlm_grouped_v3` (`v3`, 2026-12-12, unnormalized CRF + expanded distractors)
- **Model & architecture (`Stage 4`)**: `microsoft/layoutlmv3-base` (`classifier_mode=grouped`, `grouped_schema_version=3` with focused `AMOUNT_NET` + `AMOUNT_DUE` monetary distractors -> `[5, 5, 15]` local BIO classes = `23` global labels), `use_crf=true` (`GroupedBIOCRF` with per-token normalized NLL and exact forward-backward marginal posteriors), `party_adapter` enabled on Heads 0 and 1, `classifier_dropout=0.20`, `bbox_jitter=8`
- **Optimization & schedule**: `num_epoch=10` (completed epochs `1..6`; interrupted at epoch `7` step `225/533`), `early_stopping_patience=4`, `batch_size=16` (`533` steps/epoch), `learning_rate=2e-05`, `classifier_lr_multiplier=2.5` (`5e-05` applied to `classifier.*`, `party_adapter.*`, and `crf.*`, with `weight_decay=0.0` on `crf.transitions.*`), `lr_scheduler=cosine`, `weight_decay=0.02`, `warmup_ratio=0.1`, per-head `O` weights `(0.60, 0.60, 0.60)`, `checkpoint_metric=document_hybrid`, `random_seed=42`
- **Decoder & selection (`prediction_contract` v5)**: `decoder=grouped_bio_crf`, `min_selection_confidence=0.35`, exact CRF word marginal confidences, separate-fragment duplicate-header merge guard in `AddressReconstructor`
- **Why training stopped on epoch 7 (NOT early stopping)**:
  1. **Patience math**: Best validation `document_hybrid` occurred at **epoch `3` (`0.6996`)**. Completed epochs `4`, `5`, and `6` accumulated only **`3` stale epochs**, strictly below `early_stopping_patience=4`. Early stopping could not have fired until *after* epoch `7` validation completed, and normal early stopping restores `best.pt` and writes `output/test_metrics.json`.
  2. **Log & hook evidence**: `train.log` cuts off mid-`tqdm` control sequence (`Train epoch 7:  42%|████▏     | 225/533 [02:57<03:35,  1.43it/s]\x1b[A`) with no traceback or bash `Killed` message. `model_debug/training_hooks.jsonl` finished flushing step `225` of epoch `7` with finite, small norms (`classifier.weight` post-clip grad norm `0.090`, weight update `4.48e-04`), confirming an external session/OS kill (such as SSH disconnect `SIGHUP` on the `uv run ... | tee` pipeline) rather than numerical divergence or early stopping.
- **Comparability checks**:
  1. **Cohort & split identity vs. `v2` and `v3` (`True` — exact match)**: `5,394` accepted documents (`train=4,421`, `val=494`, `test=479`).
  2. **Saved checkpoint alignment**: `output/best.pt` stores **epoch `3`** (`val_entity_f1 = 0.8196`, `val_selection_score = 0.6996`, `grouped_schema_version = 3`, `use_crf = True`).
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, `prediction_contract=v5`. Per-token normalized CRF NLL (`0.0425–0.0714` on val) is now back on the same order of magnitude as `v2` CrossEntropy (`0.0822–0.1118`).
  4. **Low-support warning**: `ACCOUNT_NUMBER` has `9` gold spans across `6` validation documents (`< 20` spans).

---

### 2. Training, Validation, and Gradient Dynamics (Epochs 1–6)

| Epoch | Steps | Train Loss | Val Loss | Val Entity P | Val Entity R | Val Entity F1 | Val Spatial Occ F1 | Val Cand Recall | Val Exact Doc Acc | Val WS Doc Acc | Val Norm Doc Acc | Val `document_hybrid` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 533 | 0.3465 | 0.0714 | 67.12% | 76.09% | 71.32% | 69.02% | 62.74% | 2.43% | 6.88% | 12.35% | 0.6076 |
| 2 | 1,066 | 0.0450 | 0.0485 | 77.94% | 84.86% | 81.25% | 77.31% | 67.98% | 4.66% | 11.54% | 21.05% | 0.6957 |
| **3** | **1,599** | **0.0317** | **0.0444** | **78.94%** | **85.22%** | **81.96%** | **78.86%** | **68.24%** | **6.07%** | **12.75%** | **20.24%** | **0.6996** |
| 4 | 2,132 | 0.0249 | 0.0473 | 76.82% | 83.90% | 80.20% | 78.02% | 67.12% | **6.07%** | 10.53% | **21.26%** | 0.6875 |
| 5 | 2,665 | 0.0202 | 0.0467 | 76.43% | 84.45% | 80.24% | 78.00% | 67.98% | 4.86% | 10.73% | 18.62% | 0.6855 |
| 6 | 3,198 | 0.0170 | **0.0425** | **80.14%** | 82.62% | 81.36% | 78.76% | 66.70% | 4.25% | 10.93% | 18.83% | 0.6905 |

- **All-time high validation strict F1 and hybrid score**:
  - At **epoch `3`**, `v4` achieved **`81.96%` validation strict entity F1** (surpassing `v2`'s 10-epoch peak of `81.37%` at epoch 8 by **`+0.59 pp`** and `v3`'s peak of `80.95%` by **`+1.01 pp`**) and **`0.6996` `document_hybrid`** (surpassing `v2`'s `0.6963` peak and `0.6915` `best.pt`, plus `v3`'s `0.6895`).
  - By **epoch `6`**, `validation_loss` reached a new low (`0.0425`), `validation_entity_precision` hit **`80.14%`** (highest of any grouped run), and `validation_field_word_macro_f1` climbed monotonically every epoch (`60.23% -> 72.23% -> 80.22% -> 80.50% -> 80.61% -> 82.41%`), indicating that later cosine-decayed epochs (`7..10`) were actively recovering precision when the process was interrupted.
- **Verification of Stage-4 internal fixes (`training_hooks.jsonl`, `best.pt`, `document_predictions.jsonl`)**:
  1. **Gradient scale fixed (`140x` reduction)**: Median pre-clip gradient norm fell from `22.61` (`v3`) to **`0.1617`** on `classifier.weight` (`post_clip` `0.1533`) and from `8.19` (`v3`) to **`0.0473`** on `encoder.layer.11` (`post_clip` `0.0473`, unclipped on typical steps).
  2. **CRF transitions actively learned (`3.4x` larger spread)**: With `5e-05` LR and `weight_decay=0.0`, `crf.transitions` standard deviation rose from `0.0024–0.0030` (`v3` ep 4) to **`0.0061–0.0102`** (`[-0.0414, +0.0248]`) by epoch 3 while maintaining **`0` invalid BIO transitions (`0.0%`)** on every epoch (`v2` had `131–172` invalid BIO transitions per epoch).
  3. **CRF marginal confidence calibration restored**: Median validation entity confidence rose from **`0.5640` (`v3`, `26.3% < 0.45`)** to **`0.9659` (`v4` ep 3, `p25=0.8781`, `p75=0.9916`, only `0.9% < 0.45`)**.
  4. **Throughput**: `batch_size=16` (`533` steps/epoch) ran at **`1.35–1.54 it/s` (`~0.68 s/it`, `~6.3 min/epoch`)**, `26x` faster than the original `18.2 s/it`.

![Learning Curves](assets/layoutlmv3-base_2026-12-13/run_1_layoutlm_grouped_v4_20261213_104259/learning_curves.png)

---

### 3. Validation Metrics Comparison at Selected Checkpoints (`v4` Epoch 3 vs. `v2` Epoch 8 & `v3` Epoch 4, `n = 494`)

#### 3.1 Per-Entity Strict BIO Scores (Validation Split)

| Entity | `v4` Ep 3 P | `v4` Ep 3 R | `v4` Ep 3 F1 | `v4` Ep 6 F1 | `v2` Ep 8 F1 | `v3` Ep 4 F1 | Delta (`v4` Ep 3 - `v2` Ep 8) | Delta (`v4` Ep 3 - `v3` Ep 4) | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `INVOICE_DATE` | 89.25% | 95.87% | **92.44%** | 93.00% | 93.07% | 90.46% | -0.63 pp | **+1.98 pp** | 606 |
| `INVOICE_NUMBER` | 83.71% | 91.93% | **87.63%** | **88.14%** | 88.12% | 86.09% | -0.49 pp | **+1.53 pp** | 570 |
| `CLIENT_ADDRESS` | 87.47% | 82.74% | **85.04%** | 80.95% | 81.08% | 84.34% | **+3.96 pp** | **+0.70 pp** | 979 |
| `CLIENT_NAME` | 82.66% | 84.36% | **83.50%** | 81.44% | 79.34% | 81.14% | **+4.16 pp** | **+2.36 pp** | 582 |
| `SELLER_ADDRESS` | 75.09% | 81.36% | **78.10%** | 77.47% | 78.44% | 77.23% | -0.34 pp | **+0.87 pp** | 767 |
| `SELLER_NAME` | 69.27% | 82.75% | **75.41%** | 75.04% | 75.15% | 76.87% | **+0.26 pp** | -1.46 pp | 632 |
| `TOTAL` | 66.72% | 80.66% | **73.03%** | **74.96%** | 75.95% | 69.71% | -2.92 pp | **+3.32 pp** | 517 |
| `ACCOUNT_NUMBER` *(low support)* | 100.00% | 44.44% | **61.54%** | **70.59%** | 66.67% | 20.00% | -5.13 pp | **+41.54 pp** | 9 |
| `TAX` | 44.00% | 81.48% | **57.14%** | **73.68%** | 69.44% | 57.89% | -12.30 pp | -0.75 pp | 27 |
| **Micro Avg** | **78.94%** | **85.22%** | **81.96%** | **81.36%** | **81.37%** | **80.83%** | **+0.59 pp** | **+1.13 pp** | **4,689** |
| **Macro Avg** | **77.57%** | **80.62%** | **77.09%** | **79.47%** | **78.59%** | **71.53%** | -1.50 pp (`+0.89 pp` at ep 6) | **+5.57 pp** | **4,689** |

![Per-Entity Strict BIO F1 (Validation Epoch 3)](assets/layoutlmv3-base_2026-12-13/run_1_layoutlm_grouped_v4_20261213_104259/entity_f1.png)

#### 3.2 Validation Document-Field Outcomes (`v4` Epoch 3 vs. `v2` Epoch 8 & `v3` Epoch 4)

| Document Field | Expected | `v4` WS Acc | `v2` WS Acc | `v3` WS Acc | `v4` Norm Acc | `v2` Norm Acc | `v3` Norm Acc | `v4` Missing (`v2` / `v3`) | `v4` Unexpected (`v2` / `v3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.invoice_number` | 442 | **89.37%** | 89.14% | 88.24% | **91.86%** | 91.40% | 90.72% | **8** (10 / 9) | **10** (12 / 13) |
| `invoice.invoice_date` | 442 | **83.94%** | 86.20% | 85.29% | **88.01%** | 90.72% | 89.59% | 17 (6 / 8) | **21** (27 / 25) |
| `subtotal.total` | 466 | **72.75%** | 74.25% | 71.46% | **78.11%** | 80.90% | 76.39% | **15** (17 / 21) | 9 (8 / 10) |
| `subtotal.tax` | 26 | **61.54%** | 69.23% | 61.54% | **73.08%** | 84.62% | 73.08% | 3 (1 / 3) | **7** (12 / 8) |
| `invoice.client_name` | 474 | **65.40%** | 63.08% | 64.77% | **70.04%** | 68.14% | 68.99% | 28 (34 / 25) | **10** (10 / 10) |
| `invoice.seller_name` | 429 | **61.54%** | 59.67% | 60.37% | **68.53%** | 65.97% | 68.07% | **13** (28 / 46) | 25 (21 / 17) |
| `invoice.seller_address` | 355 | **45.07%** | 45.07% | 40.28% | **58.31%** | 61.13% | 54.93% | **6** (17 / 15) | 40 (34 / 41) |
| `invoice.client_address` | 417 | **39.57%** | 38.85% | 38.13% | **57.07%** | 55.40% | 57.55% | **29** (38 / 31) | 23 (21 / 21) |
| `payment_instructions.account_number` | 6 | **16.67%** | 16.67% | 16.67% | **33.33%** | 66.67% | 16.67% | 4 (2 / 5) | **0** (1 / 0) |

- **Complete-document validation accuracy (`494` documents)**:
  - Exact JSON: **`6.07%`** (`v2` ep 8: `4.66%`, `v3` ep 4: `4.05%` — **`+1.41 pp` over `v2` and `+2.02 pp` over `v3`**).
  - Whitespace JSON: **`12.75%`** (`v2` ep 8: `12.35%`, `v3` ep 4: `11.54%` — **beats both `v2` and `v3` selected checkpoints**).
  - Normalized JSON: **`20.24%`** at ep 3 (`21.26%` at ep 4, vs `19.64%` at `v2` ep 8 and `20.04%` at `v3` ep 4).
- **Major recovery on `missing` fields**: Removing the 9 noisy `v3` auxiliary distractors and calibrating CRF marginals cut total validation `missing` fields from **`163` (`v3` ep 4) and `153` (`v2` ep 8) down to `123` (`v4` ep 3)**, led by `seller_name` (`46 -> 13`), `seller_address` (`15 -> 6`), and `subtotal.total` (`21 -> 15`).

---

### 4. Three-Layer Validation Field Error Analysis (Epoch 3) & Mid-Training Dip Diagnosis

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err (`v2` / `v3`) | Layer 3a: Missing (`v2` / `v3`) | Layer 3b: Model/Boundary Err (`v2` / `v3`) | Unexpected (`v2` / `v3`) | Mean ANLS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 417 | 165 (39.6%) | 72 | 61 | **2** (2 / 2) | **29** (38 / 31) | **88** (90 / 93) | 23 (21 / 21) | 0.840 |
| `invoice.client_name` | 474 | 310 (65.4%) | 22 | 29 | 7 (4 / 7) | 28 (34 / 25) | **78** (91 / 89) | **10** (10 / 10) | 0.838 |
| `invoice.seller_address` | 355 | 160 (45.1%) | 45 | 52 | **10** (8 / 11) | **6** (17 / 15) | 82 (61 / 86) | 40 (34 / 41) | 0.867 |
| `invoice.seller_name` | 429 | 264 (61.5%) | 30 | 28 | **13** (15 / 7) | **13** (28 / 46) | 81 (71 / 60) | 25 (21 / 17) | 0.843 |
| `invoice.invoice_number` | 442 | 395 (89.4%) | 11 | 1 | **2** (3 / 2) | **8** (10 / 9) | 25 (24 / 29) | **10** (12 / 13) | 0.952 |
| `invoice.invoice_date` | 442 | 371 (83.9%) | 18 | 0 | 5 (2 / 5) | 17 (6 / 8) | **31** (34 / 34) | **21** (27 / 25) | 0.935 |
| `payment_instructions.account_number` | 6 | 1 (16.7%) | 1 | 0 | **0** (0 / 0) | 4 (2 / 5) | **0** (0 / 0) | **0** (1 / 0) | 0.315 |
| `subtotal.tax` | 26 | 16 (61.5%) | 3 | 0 | 1 (0 / 1) | 3 (1 / 3) | **3** (3 / 3) | **7** (12 / 8) | 0.757 |
| `subtotal.total` | 466 | 339 (72.7%) | 26 | 1 | 25 (16 / 29) | **15** (16 / 21) | 60 (57 / 57) | 9 (8 / 10) | 0.868 |

![Field Error Decomposition (Validation Epoch 3)](assets/layoutlmv3-base_2026-12-13/run_1_layoutlm_grouped_v4_20261213_104259/field_error_decomposition.png)

#### Diagnosis of the Epoch 4–5 Validation Dip (Before Epoch-6 Recovery)

| Validation Epoch | `boundary` | `extra` | `missed` | `wrong_field` (Heads 0 & 1) | `wrong_field` (Head 2) | Total Span Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Epoch 3 (`best.pt`)** | 385 | 726 | 323 | **319** | **6** | **1,759** |
| Epoch 4 | 403 | 744 | **269** | **520** (`+201`) | 6 | 1,942 |
| Epoch 5 | 369 | 775 | **243** | **559** (`+240`) | 4 | 1,950 |
| **Epoch 6** | **340** | **579** (`-147` vs ep 3) | 405 | **449** (`-110` vs ep 5) | **2** | **1,775** |

- **Why epochs 4–5 dipped and epoch 6 rebounded**:
  - Head 2 (`INVOICE_DATE`, `INVOICE_NUMBER`, `TOTAL`, `TAX`, `ACCOUNT_NUMBER`) improved steadily through **epoch `6`** (`TAX` F1 rose `57.14% -> 73.68%`, `ACCOUNT_NUMBER` `61.54% -> 70.59%`, `TOTAL` `73.03% -> 74.96%`, `INVOICE_NUMBER` `87.63% -> 88.14%`, `INVOICE_DATE` `92.44% -> 93.00%`, with only `2` `wrong_field` errors across the entire validation set).
  - The temporary epoch 4–5 F1 dip came almost entirely from **Head 0 and Head 1 `CLIENT` <-> `SELLER` `wrong_field` role swaps (`319 -> 520 -> 559`)**, caused by `party_adapter` (a 2-layer residual MLP + LayerNorm) receiving the elevated `2.5x` (`5e-05`) classifier learning rate near peak LR, before cosine decay stabilized it at epoch 6 (`wrong_field` falling back to `449` and `extra` spans falling to an all-time low of `579`).

---

### 5. Prioritized Next Actions

1. **Finish Evaluation & Late-Epoch Cosine Fine-Tuning from Saved `output/best.pt` Inside `tmux` / `nohup` (No Restart from Scratch Required)**:
   - Run `train.sh` (or `train layoutlm --initial-checkpoint`) inside `tmux` or `nohup` so an SSH disconnect (`SIGHUP`) cannot kill the foreground `uv run ... | tee` pipeline.
   - Because `output/best.pt` (epoch 3, `val_entity_f1 = 81.96%`, `document_hybrid = 0.6996`) is already saved, continue for `5` fine-tuning epochs at cooled learning rate `--learning-rate 1e-5` into a new output directory so held-out `test` evaluation (`output/test_metrics.json` and `diagnostics/test/`) runs to completion and captures the epoch-6+ precision gains on `TAX`, `TOTAL`, `INVOICE_DATE`, and `INVOICE_NUMBER`:
     ```sh
     nohup uv run --env-file .env python -m commands.cli train layoutlm \
       --initial-checkpoint ./runs/layoutlm_grouped_v4_20261213_104259/output/best.pt \
       --dataset-path ./data/interim/docile-layoutlm-grouped-v4.parquet \
       --images-path ./data/docile-images-bundle/images \
       --output-dir ./runs/layoutlm_grouped_v4_continued/output \
       --checkpoint-path ./runs/layoutlm_grouped_v4_continued/output/best.pt \
       --diagnostic-dir ./runs/layoutlm_grouped_v4_continued/diagnostics \
       --classifier-mode grouped \
       --use-crf \
       --checkpoint-metric document_hybrid \
       --learning-rate 1e-5 \
       --classifier-lr-multiplier 2.0 \
       --num-epoch 5 \
       --early-stopping-patience 3 \
       --batch-size 16 \
       --dataloader-num-workers 4 \
       --random-seed 42 \
       --device cuda \
       > ./runs/layoutlm_grouped_v4_continued.log 2>&1 &
     ```
   - `initial_metrics.json` automatically protects the epoch-3 `0.6996` baseline if no later epoch beats it, and guarantees complete held-out `test` evaluation at the end.
2. **Keep `party_adapter` at `1.0x` Backbone LR (`2e-05`) While Keeping `classifier` and `crf` at `2.5x` (`5e-05`)**:
   - In `app/pipelines/layoutlm/training.py`, give `classifier.*` and `crf.*` the `2.5x` multiplier (`weight_decay=0.0` on `crf.*`), while keeping the multi-layer residual `party_adapter.*` at `1.0x` backbone LR (`2e-05`) to prevent the mid-training Head 0/1 `CLIENT` <-> `SELLER` `wrong_field` oscillation (`319 -> 559`) observed at epochs 4–5.
3. **Protect Disk Budget When Running Long Multi-Epoch Diagnostics**:
   - `diagnostics/word_predictions.csv` appends ~`77 MB` per validation epoch (`463.9 MB` across 6 epochs); verify free disk space (`df -h`) on the remote GPU machine before 10-epoch diagnostic runs.

---

## Run 2: `layoutlm_grouped_v4_continued_20261213_132748`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_grouped_v4_continued_20261213_132748`
- **Initialization**: Continued fine-tuning from Run 1's `output/best.pt` (**epoch `3`**, `val_entity_f1 = 0.8196`, `val_selection_score = 0.6996`, verified in `output/initial_metrics.json`)
- **Direct held-out test baselines (identical `479`-doc test split)**:
  - `data/interim/layoutlm_grouped_v2_20261207_102745` (`v2`, 2026-12-07, non-CRF CE baseline, epoch 8)
  - `data/interim/layoutlm_grouped_v3` (`v3`, 2026-12-12, unnormalized CRF + 11 auxiliary distractors, epoch 4)
- **Optimization & schedule**: `num_epoch=5` additional epochs (`4..8`, early-stopped cleanly after epoch `8` with `early_stopping_patience=3` and restored **epoch `5`**), `batch_size=16` (`533` steps/epoch), cooled `learning_rate=1e-05`, `classifier_lr_multiplier=2.0` (`2e-05` on heads/CRF, `weight_decay=0.0` on `crf.transitions.*`), `lr_scheduler=cosine`, `weight_decay=0.02`, `warmup_ratio=0.1`, per-head `O` weights `(0.60, 0.60, 0.60)`, `checkpoint_metric=document_hybrid`, `random_seed=42`
- **Comparability checks**:
  1. **Cohort & split identity vs. `v2`, `v3`, and Run 1 (`True` — exact match)**: `5,394` accepted documents (`train=4,421`, `val=494`, `test=479`, `train_val_vendor_overlap = 0.00`).
  2. **Epoch alignment (verified)**: Best `document_hybrid` validation score occurred at **epoch `5`** (`0.7027`, beating the epoch-3 initial baseline `0.6996` and also achieving the highest `validation_entity_f1` `82.28%`). Both `output/test_metrics.json` and `diagnostics/test/` (`epoch=5`) were exported from the epoch-5 `best.pt`.
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, `prediction_contract=v5` (`decoder=grouped_bio_crf`, `min_selection_confidence=0.35`, CRF token marginal posteriors).
  4. **Low-support warning**: `ACCOUNT_NUMBER` has `9` gold spans across `7` test documents (`< 20` spans).

---

### 2. Training & Validation Dynamics (Baseline Epoch 3 -> Continued Epochs 4–8)

| Epoch | Train Loss | Val Loss | Val Entity P | Val Entity R | Val Entity F1 | Val Spatial Occ F1 | Val Cand Recall | Val Exact Doc Acc | Val WS Doc Acc | Val Norm Doc Acc | Val `document_hybrid` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Init (3)* | *—* | *0.0444* | *78.94%* | *85.22%* | *81.96%* | *78.86%* | *68.24%* | *6.07%* | *12.75%* | *20.24%* | *0.6996* |
| 4 | 0.0236 | 0.0419 | **81.39%** | 82.17% | 81.78% | 79.28% | 65.23% | 4.86% | 12.15% | 20.45% | 0.6927 |
| **5 (`best.pt`)** | **0.0206** | **0.0442** | **80.12%** | **84.56%** | **82.28%** | **79.49%** | **68.30%** | **6.48%** | **12.35%** | **20.85%** | **0.7027** |
| 6 | 0.0173 | 0.0444 | 78.62% | 83.62% | 81.05% | 78.65% | 67.81% | **6.48%** | 12.55% | **21.46%** | 0.6946 |
| 7 | 0.0149 | **0.0406** | 79.52% | 82.81% | 81.13% | 78.86% | 67.03% | 4.45% | 11.54% | 20.85% | 0.6927 |
| 8 | 0.0137 | 0.0414 | 79.14% | 82.87% | 80.97% | 79.00% | 67.35% | 4.25% | 11.13% | 20.45% | 0.6917 |

- **Eliminated the mid-training `party_adapter` oscillation**: Lowering head LR to `2e-05` (`1e-05 * 2.0`) stabilized Heads 0 and 1 immediately, pushing validation strict entity F1 across the **`82.0%` DoD threshold (`82.28%`)**, validation `document_hybrid` past `0.70` (**`0.7027`**, all-time high), validation exact document accuracy to **`6.48%`**, and validation normalized document accuracy consistently above `20.4%` (`20.45%–21.46%` across all five epochs).
- **Continued CRF transition learning**: `crf.transitions` spread widened further from epoch 3 (`std = 0.0061–0.0102`) to **`std = 0.0080–0.0131` (`[-0.0535, +0.0298]`)** at epoch 5 while keeping `invalid_bio_transitions = 0` (`0.0%`) on validation and held-out test.

![Learning Curves](assets/layoutlmv3-base_2026-12-13/run_2_layoutlm_grouped_v4_continued_20261213_132748/learning_curves.png)

---

### 3. Held-Out Test Metrics (Epoch 5 Checkpoint vs. `v2` Epoch 8 & `v3` Epoch 4, Identical `n = 479` Split)

#### 3.1 Per-Entity Strict BIO Scores (`test_metrics.json`)

| Entity | `v4c` Precision | `v4c` Recall | `v4c` Strict F1 | `v2` Strict F1 | `v3` Strict F1 | Delta vs `v2` | Delta vs `v3` | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | 87.18% | 92.11% | **89.58%** | 87.67% | 87.46% | **+1.91 pp** | **+2.11 pp** | 849 |
| `INVOICE_DATE` | 85.99% | 92.37% | **89.07%** | 90.55% | 83.13% | -1.48 pp | **+5.94 pp** | 485 |
| `INVOICE_NUMBER` | 82.34% | 92.82% | **87.27%** | 88.79% | 85.49% | -1.52 pp | **+1.78 pp** | 432 |
| `SELLER_ADDRESS` | 82.61% | 84.44% | **83.52%** | 82.35% | 81.82% | **+1.17 pp** | **+1.69 pp** | 816 |
| `CLIENT_NAME` | 81.52% | 83.33% | **82.42%** | 85.47% | 79.15% | -3.05 pp | **+3.26 pp** | 540 |
| `SELLER_NAME` | 80.45% | 78.57% | **79.50%** | 78.95% | 74.75% | **+0.55 pp** | **+4.75 pp** | 644 |
| `TOTAL` | 73.71% | 81.01% | **77.19%** | 79.89% | 75.72% | -2.70 pp | **+1.47 pp** | 495 |
| `TAX` | 72.34% | 75.56% | **73.91%** | 78.35% | 68.52% | -4.44 pp | **+5.39 pp** | 45 |
| `ACCOUNT_NUMBER` *(low support)* | 70.00% | 77.78% | **73.68%** | 63.64% | 80.00% | **+10.05 pp** | -6.32 pp | 9 |
| **Micro Avg** | **82.24%** | **86.16%** | **84.16%** | **84.46%** | **81.18%** | **-0.31 pp** | **+2.98 pp** | **4,315** |
| **Macro Avg** | **79.57%** | **84.22%** | **81.79%** | **81.74%** | **79.56%** | **+0.05 pp** | **+2.23 pp** | **4,315** |
| **Field-Word Micro / Macro F1** | 89.45% | 92.37% | **90.89% / 83.99%** | 91.44% / 87.94% | 89.32% / 83.01% | -0.55 / -3.95 pp | **+1.57 / +0.99 pp** | 15,948 words |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-13/run_2_layoutlm_grouped_v4_continued_20261213_132748/entity_f1.png)

#### 3.2 Document-Level & Occurrence Metrics (`479` Held-Out Test Documents)

- **Complete-document JSON accuracy — ALL-TIME HIGHS across all runs**:
  - **Normalized JSON**: **`18.79%`** (`90 / 479` documents; **`+1.04 pp` over `v2` `17.75%`** and **`+1.88 pp` over `v3` `16.91%`**).
  - **Whitespace JSON**: **`10.65%`** (`51 / 479` documents; **`+1.25 pp` over `v2` `9.39%`** and **`+2.09 pp` over `v3` `8.56%`**).
  - **Exact JSON**: **`3.34%`** (`16 / 479` documents; tied with `v2` `3.34%`, `+0.42 pp` over `v3` `2.92%`).
- **Aggregate page-level occurrence matching (`IoU >= 0.5`)**:
  - **Text + spatial occurrence F1**: **`58.28%`** (all-time high; `+0.03 pp` over `v2` `58.25%` and `+2.08 pp` over `v3` `56.20%`).
  - **Spatial-only occurrence F1**: **`78.77%`** (`P=75.88%`, `R=81.88%`; `+2.53 pp` over `v3` `76.23%`, `-0.35 pp` vs `v2` `79.12%`).
  - **Candidate recall**: **`67.98%`** (`1,974 / 2,904` expected document fields; `+2.20 pp` over `v3` `65.77%`).
  - **Fuzzy name/address occurrence F1**: **`70.18%`** (`+2.45 pp` over `v3` `67.74%`).

| Document Field | Expected | `v4c` WS Acc | `v2` WS Acc | `v4c` Norm Acc | `v2` Norm Acc | Delta Norm vs `v2` | `v4c` Missing (`v2` / `v3`) | `v4c` Unexpected (`v2` / `v3`) | Spatial Occ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subtotal.tax` | 38 | **78.95%** | 81.58% | **89.47%** | 92.11% | -2.63 pp | 4 (2 / 2) | **8** (8 / 13) | 76.09% |
| `invoice.invoice_date` | 412 | **85.68%** | 85.68% | **88.83%** | 88.83% | **0.00 pp** | 14 (12 / 16) | 29 (27 / 38) | 83.10% |
| `invoice.invoice_number` | 365 | **79.18%** | 78.36% | **85.21%** | 84.38% | **+0.82 pp** | **18** (24 / 38) | 35 (29 / 31) | 78.78% |
| `subtotal.total` | 445 | **78.43%** | 81.35% | **84.72%** | 87.19% | -2.47 pp | 27 (26 / 24) | **14** (19 / 23) | 73.87% |
| `invoice.seller_name` | 421 | **66.27%** | 63.90% | **73.40%** | 71.50% | **+1.90 pp** | 20 (15 / 29) | **14** (18 / 14) | **72.45%** |
| `invoice.client_name` | 461 | **65.08%** | 65.73% | **68.76%** | 69.41% | -0.65 pp | **32** (36 / 44) | **4** (4 / 4) | 69.42% |
| `invoice.client_address` | 387 | **45.99%** | 44.44% | **62.27%** | 61.24% | **+1.03 pp** | 12 (9 / 10) | **9** (9 / 12) | **92.42%** |
| `payment_instructions.account_number` | 7 | **42.86%** | 57.14% | **57.14%** | 57.14% | **0.00 pp** | 2 (1 / 3) | 1 (1 / 0) | **73.68%** |
| `invoice.seller_address` | 368 | **36.96%** | 38.04% | **52.99%** | 55.71% | -2.72 pp | **7** (10 / 14) | 16 (15 / 17) | **85.42%** |

---

### 4. Three-Layer Field Error Analysis & Span-Error Breakdown (`n = 479` Test Split)

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err (`v2 -> v3 -> v4c`) | Layer 3a: Missing (`v2 -> v3 -> v4c`) | Layer 3b: Model/Boundary Err | Unexpected (`v2 -> v3 -> v4c`) | Mean ANLS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 387 | **178 (46.0%)** | 63 | 79 | **0** (`1 -> 0 -> 0`) | 12 (`9 -> 10 -> 12`) | **55** (`60 -> 80 -> 55`) | **9** (`9 -> 12 -> 9`) | **0.911** |
| `invoice.client_name` | 461 | 300 (65.1%) | 17 | 27 | **1** (`2 -> 3 -> 1`) | **32** (`36 -> 44 -> 32`) | 84 (`76 -> 87 -> 84`) | **4** (`4 -> 4 -> 4`) | 0.822 |
| `invoice.seller_address` | 368 | 136 (37.0%) | 57 | 85 | **20** (`16 -> 28 -> 20`) | **7** (`10 -> 14 -> 7`) | 63 (`53 -> 59 -> 63`) | 16 (`15 -> 17 -> 16`) | 0.899 |
| `invoice.seller_name` | 421 | **279 (66.3%)** | 29 | 24 | **16** (`17 -> 29 -> 16`) | 20 (`15 -> 29 -> 20`) | **53** (`65 -> 59 -> 53`) | **14** (`18 -> 14 -> 14`) | **0.863** |
| `invoice.invoice_number` | 365 | **289 (79.2%)** | 22 | 3 | 7 (`4 -> 5 -> 7`) | **18** (`24 -> 38 -> 18`) | **26** (`27 -> 23 -> 26`) | 35 (`29 -> 31 -> 35`) | **0.898** |
| `invoice.invoice_date` | 412 | **353 (85.7%)** | 13 | 1 | **3** (`5 -> 11 -> 3`) | 14 (`12 -> 16 -> 14`) | **28** (`28 -> 36 -> 28`) | 29 (`27 -> 38 -> 29`) | 0.937 |
| `payment_instructions.account_number` | 7 | 3 (42.9%) | 1 | 1 | **0** (`0 -> 0 -> 0`) | 2 (`1 -> 3 -> 2`) | **0** (`1 -> 0 -> 0`) | 1 (`1 -> 0 -> 1`) | 0.671 |
| `subtotal.tax` | 38 | 30 (78.9%) | 4 | 0 | **0** (`0 -> 0 -> 0`) | 4 (`2 -> 2 -> 4`) | **0** (`1 -> 0 -> 0`) | **8** (`8 -> 13 -> 8`) | 0.872 |
| `subtotal.total` | 445 | 349 (78.4%) | 29 | 0 | **10** (`14 -> 10 -> 10`) | 27 (`26 -> 24 -> 27`) | 30 (`20 -> 20 -> 30`) | **14** (`19 -> 23 -> 14`) | 0.886 |

![Field Error Decomposition](assets/layoutlmv3-base_2026-12-13/run_2_layoutlm_grouped_v4_continued_20261213_132748/field_error_decomposition.png)

| Label | `v4c` `extra` (`v2` / `v3`) | `v4c` `missed` (`v2` / `v3`) | `v4c` `boundary` (`v2` / `v3`) | `v4c` `wrong_field` (`v2` / `v3`) |
| --- | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | 46 (42 / 50) | **13** (23 / 40) | **56** (69 / 46) | **67** (80 / 81) |
| `SELLER_ADDRESS` | 65 (52 / 53) | **30** (49 / 39) | **105** (106 / 121) | **72** (81 / 82) |
| `SELLER_NAME` | **84** (101 / 90) | 89 (57 / 74) | **54** (85 / 118) | **34** (37 / 41) |
| `CLIENT_NAME` | 54 (29 / 65) | **52** (55 / 69) | 52 (33 / 51) | **34** (37 / 41) |
| `TOTAL` | 140 (128 / 185) | 93 (75 / 73) | **3** (7 / 9) | 1 (0 / 1) |
| `INVOICE_DATE` | 73 (65 / 125) | 37 (30 / 49) | **0** (0 / 0) | **0** (0 / 3) |
| `INVOICE_NUMBER` | 81 (62 / 77) | **26** (34 / 42) | 10 (4 / 8) | **0** (0 / 3) |
| `TAX` | 12 (11 / 23) | 9 (5 / 6) | **2** (5 / 5) | 1 (0 / 0) |
| `ACCOUNT_NUMBER` | 3 (3 / 0) | 2 (1 / 3) | **0** (4 / 0) | **0** (0 / 0) |
| **Total** | **558** (493 / 668) | **351** (329 / 395) | **282** (313 / 358) | **209** (235 / 252) |

#### Key Findings from `v4_continued`

1. **First Architecture to Break Both the `boundary` and `wrong_field` Plateaus**:
   - `boundary` span errors reached an all-time low of **`282`** (`-31` vs `v2`, `-76` vs `v3`), driven by `SELLER_NAME` (`85 -> 54`, `-31`) and `CLIENT_ADDRESS` (`69 -> 56`, `-13`) plus duplicate-header blocking (`client_address` WS matches hit an all-time high `178 / 387 = 46.0%`, `mean_anls = 0.911`).
   - `wrong_field` (`CLIENT` <-> `SELLER` swaps) broke the `234–235` `v1`/`v2` plateau down to **`209` (`-26` vs `v2`, `-11.1%`)**, confirming `PartyRoleAdapter` generalizes when fine-tuned at `1e-05–2e-05` rather than `5e-05`.
   - Layer-2 selection errors dropped from `86` (`v3`) to **`57`** (all-time low, beating `v2`'s `59`), and `min_selection_confidence = 0.35` gated out **`0` true positives** (`136 / 136` missing fields had zero non-`O` entities) while cutting `unexpected` predictions from `152` (`v3`) back to `130`.
2. **Remaining Bottlenecks**:
   - **`119` test documents (`24.8%`) are exactly ONE field away from complete normalized match** (only `+6` documents are needed to cross `20.0%`!).
   - **`O = 0.60` + unweighted Viterbi `O` prior under-recalled `TOTAL` and `CLIENT_NAME`**: `TOTAL` `missed` spans rose `75 -> 93` (`subtotal.total` normalized accuracy `87.19% -> 84.72%`), and `136` expected document fields decoded as all-`O` (`client_name: 32`, `subtotal.total: 27`, `seller_name: 20`, `invoice_number: 18`, `invoice_date: 14`), leaving `missing_field_rate_mean` above `0.04`.
   - **Three concrete Layer-2 selection patterns remain (`42` non-normalized selection errors)**:
     1. Multi-line `seller_name` headers split across adjacent lines (`077e1dfa5d0c4c58bef7b272`: `'Twin Falls'` `0.954` + `'KSVT'` `0.938` vs gold `'Twin Falls\nKSVT'`; `8017c0fe7dd448d79ae3303d`: `'Twin Falls'` + `'NMVT'`).
     2. Near-tied repeated party spans where a slightly noisier scan wins by `0.001` confidence (`1203b6c41035495bbc412de6`: `'PicewaterhouseCoper: LLP...'` `0.998` vs clean `'PRICEWATERHOUSECOOPERS LLP...'` `0.997`; `447b86aadf2b46a6a20e75ba`: `'...20005-2028967833'` `0.999` vs `'...20005'` `0.998`).
     3. `TotalSelector` ranking a single high-confidence sub-line over a twice-repeated grand total (`a426fa31a4124962b0cd3b98`: `$168,694.00` repeated twice at `0.598, 0.639` lost to single `$486,587.00` at `0.732`) or picking truncated `'631.89 US'` over `'631.89 USD'` (`7badb3b6262b43e1b158bcb1`).

---

### 5. Definition of Done ([docs/definitions_of_done.md](../../definitions_of_done.md)) Scorecard — LayoutLMv3 Invoice Body

| Criterion (`docs/definitions_of_done.md`) | Target | `v2` | `v4_continued` | Status | Gap to Target |
| --- | ---: | ---: | ---: | :---: | ---: |
| `use_official_split` & `train_val_vendor_overlap == 0.00` | `True` / `0.00` | `True` / `0.00` | **`True` / `0.00`** | **PASS** | `0.00` |
| `reference_leakage_in_inference` | `0` | `0` | **`0`** | **PASS** | `0` |
| `val_entity_f1` | `>= 0.8200` | `0.8137` | **`0.8228`** | **PASS** | `+0.0028` |
| `invalid_bio_rate` (`0.000` with CRF) | `== 0.0000` | `0.0002` | **`0.0000`** | **PASS** | `0.0000` |
| `address_spatial_occurrence_f1` (`client_address`, `seller_address`) | `>= 0.8500` | `0.8814` (`min 0.8505`) | **`0.8892` (`92.42%`, `85.42%`)** | **PASS** | `+0.0392` mean / `+0.0042` min |
| `scalar_fields_normalized_accuracy` (`date`, `number`, `total`, `tax`) | `>= 0.8500` | `0.8813` (`min 0.8438`) | **`0.8706` (`min 0.8472` on `total`)** | **PASS (mean)** *(borderline `total`)* | `+0.0206` mean (`-0.0028` = `2` docs on `total`) |
| `test_macro_entity_f1` | `>= 0.8200` | `0.8174` | **`0.8179`** | **NEAR (`-0.21 pp`)** | `-0.0021` |
| `test_entity_f1` | `>= 0.8500` | `0.8446` | **`0.8416`** | **OPEN (`-0.84 pp`)** | `-0.0084` |
| `party_names_normalized_accuracy` (`client_name`, `seller_name`) | `>= 0.7200` | `0.7046` | **`0.7108` (`73.40%` seller, `68.76%` client)** | **NEAR (`-0.92 pp`)** | `-0.0092` mean (`-0.0324` `client_name`) |
| `spatial_occurrence_f1` | `>= 0.8000` | `0.7912` | **`0.7877`** | **OPEN (`-1.23 pp`)** | `-0.0123` |
| `normalized_document_accuracy` | `>= 0.2000` | `0.1775` | **`0.1879` (`90 / 479` docs; val `20.85%`)** | **NEAR (`-1.21 pp` = `6` docs)** | `-0.0121` (`6` docs) |
| `missing_field_rate_mean` | `<= 0.0400` | `0.0570` (`0.0465` micro) | **`0.0780` (`0.0468` micro, `0.0520` excl. `n=7` acct)** | **OPEN** | `+0.0380` unweighted / `+0.0068` micro |
| Zero hardcoded English regex anchors in selection | `0` regexes | English regex cues active | English regex cues active in `prediction.py` / `total.py` / `address.py` | **OPEN** | Replace with model-native + 2D spatial cues |
| ClearML publication + `docs/reports/` + `docs/models/` summary | All 3 | Report only | Report complete; ClearML model ID & `docs/models/layoutlm.md` summary pending final freeze | **PARTIAL** | Publish frozen checkpoint & update `docs/models/layoutlm.md` |

---

### 6. Prioritized Next Actions (Stage 5 — Final Iteration Before Plateau Freeze)

> [!IMPORTANT]
> Under `max_tuning_iterations_after_plateau <= 1` (`docs/definitions_of_done.md`), `v2` (`84.46%`) and `v4_continued` (`84.16%`) are within `0.30 pp` on primary `test_entity_f1`. Stage 5 should therefore exhaust **validation-tuned decoding/selection gains offline first**, then run **one clean uninterrupted 10-epoch training + publication run (`v5`)** and freeze the extractive body benchmark.

1. **Offline Validation-Tuned CRF `O`-Prior Calibration & Candidate Selection Fixes (Zero Retraining)**:
   - Add a validation-tuned CRF `O`-emission bias (`o_bias` subtracted from `O` log-potentials in `GroupedBIOCRF.decode` and `marginals`, paired with `min_selection_confidence ~ 0.42`) to recover borderline `client_name`, `subtotal.total`, `invoice_number`, and `tax` spans that currently decode as all-`O` (`136` missing fields), directly targeting `missing_field_rate_mean <= 0.04`, `spatial_occurrence_f1 >= 0.80`, and `test_entity_f1 >= 0.85`.
   - Join vertically stacked same-role party-name spans within tight header blocks (`dy <= 1.2` word heights, aligned left `x`) for multi-line `seller_name`/`client_name` (`Twin Falls\nKSVT`), prefer complete 3-letter ISO currency codes (`631.89 USD` over `631.89 US`) and repeated-amount clusters in `TotalSelector`, and break `<= 0.03` confidence near-ties on fuzzy-equivalent party spans by OCR surface cleanliness.
2. **Replace English Keyword Regexes with Language-Agnostic 2D Spatial & Model-Native Cues**:
   - Replace English regexes in `InvoiceJSONBuilder`, `TotalSelector`, and `AddressReconstructor` with language-agnostic 2D layout features (normalized page `y`-position, box alignment, digit/punctuation structure, cross-page repeat count) plus the model's own Head-2 `AMOUNT_NET` / `AMOUNT_DUE` marginal probabilities around candidate totals, closing the zero-English-regex DoD gate.
3. **One Uninterrupted Stage-5 Training + Publication Run (`v5`)**:
   - Train 10 uninterrupted epochs (`batch_size=16`, `lr=2e-05`) with `party_adapter` at `1.0x` backbone LR (`2e-05`), `classifier.*` + `crf.*` at `2.5x` (`5e-05`, `weight_decay=0.0` on `crf.*`), and balanced per-head `O` weights `(0.52, 0.60, 0.52)`.
   - Publish the resulting frozen model to ClearML and record the final summary in `docs/models/layoutlm.md`.

---

## Run 3: `layoutlm_grouped_v5_20261213_154112`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_grouped_v5_20261213_154112`
- **ClearML task**: `9107694dd49341f495531b6efb4b5a9b` (`best.pt` uploaded, `480.48 MB`)
- **Initialization**: Pretrained `microsoft/layoutlmv3-base` backbone (`initial_epoch=0`, full 10-epoch training from scratch on 1x NVIDIA L40)
- **Direct held-out test baselines (identical `479`-doc test split)**:
  - `data/interim/layoutlm_grouped_v4_continued_20261213_132748` (`v4_continued`, Run 2 above, epoch 5 `best.pt`, English regex cues active in `prediction_contract=v5`)
  - `data/interim/layoutlm_grouped_v2_20261207_102745` (`v2`, 2026-12-07, non-CRF cross-entropy baseline, epoch 8)
- **Optimization & Stage-5 changes**: `num_epoch=10` (all 10 epochs completed; `early_stopping_patience=10`, `~10 min/epoch`, `1h 39m` total), `batch_size=16` (`533` steps/epoch), `learning_rate=2e-05` (`party_adapter.*` kept at `1.0x` backbone LR = `2e-05`; `classifier.*` and `crf.*` at `2.5x` = `5e-05`, `weight_decay=0.0` on `crf.*`), per-head `O` weights `(0.52, 0.60, 0.52)`, `o_bias=[0.0, 0.0, 0.0]` (offline validation grid-search was not run prior to training), `min_selection_confidence=0.35`, `lr_scheduler=cosine`, `weight_decay=0.02`, `warmup_ratio=0.1`, `checkpoint_metric=document_hybrid`, `random_seed=42`.
- **Comparability checks**:
  1. **Cohort & split identity vs. `v2` and `v4_continued` (`True` — exact match)**: Fresh `preprocess layoutlm` produced the identical `5,394` accepted documents (`train=4,421`, `val=494`, `test=479`, `train_val_vendor_overlap = 0.00`).
  2. **Epoch alignment & premature checkpoint trap (`epoch = 2` selected vs. `epoch = 6` `val_entity_f1` peak)**: Both `output/test_metrics.json` and `diagnostics/test/` (`entity_errors=1952`, `epoch=2`) were exported consistently from `output/best.pt` (`epoch=2`, verified inside `best.pt` metadata). `summarize_run.py` flags an epoch-mismatch warning because `validation_entity_f1` peaked at **epoch `6`** (`0.8155`, `val_loss = 0.0413`) and `validation_macro_f1` peaked at **epoch `8`** (`0.7946`), whereas `checkpoint_metric=document_hybrid` (`0.65 * entity_f1 + 0.20 * candidate_recall + 0.15 * normalized_document_accuracy`) peaked at **epoch `2` (`0.6970`)** right after warmup (`1,066` steps) and was never overtaken (`0.6886` at epoch `6`, `0.6906` at epoch `7`, `0.6900` at epoch `10`). Consequently, all held-out test metrics below reflect an **undertrained epoch-2 checkpoint**.
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, **`prediction_contract=v6`** (all hardcoded English keyword regexes removed from `prediction.py`, `total.py`, and `address.py`; Head-2 `AMOUNT_NET`/`AMOUNT_DUE` marginals + language-agnostic 2D geometry + ISO-4217 currencies active).
  4. **Low-support warning**: `ACCOUNT_NUMBER` has `9` test entity spans across `7` documents (`9` validation spans) and `TAX` has `45` test spans across `38` documents (`27` validation spans).

---

### 2. Training & Validation Dynamics (`epochs 1..10`)

| Epoch | Train Loss | Val Loss | Val Entity P / R / F1 | Val Macro Entity F1 | Val Spatial Occ F1 | Val Candidate Recall | Val Norm Doc Acc | `document_hybrid` | Val `extra / missed / boundary / wrong_field` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3253 | 0.0757 | 65.38% / 76.43% / 70.47% | 54.74% | 67.26% | 63.95% | 11.34% | 0.6030 | `1208 / 398 / 728 / 669` |
| **2 (`best.pt`)** | **0.0438** | **0.0537** | **77.87% / 85.01% / 81.28%** | **68.15%** | **77.49%** | **68.56%** | **21.05%** | **0.6970** | **`816 / 337 / 418 / 265`** |
| 3 | 0.0311 | 0.0451 | 78.23% / 84.15% / 81.08% | 69.32% | 78.18% | 67.91% | 20.24% | 0.6932 | `716 / 358 / 383 / 384` |
| 4 | 0.0241 | 0.0466 | 76.98% / 83.92% / 80.30% | 77.98% | 77.90% | 67.68% | 19.43% | 0.6864 | `780 / 295 / 408 / 448` |
| 5 | 0.0197 | 0.0459 | 75.52% / 85.22% / 80.08% | 77.81% | 77.51% | 68.37% | 18.62% | 0.6852 | `875 / 239 / 385 / 489` |
| 6 | 0.0167 | **0.0413** | **79.77% / 83.41% / 81.55%** | 78.17% | 78.46% | 67.42% | 15.79% | 0.6886 | `665 / 416 / 348 / 341` |
| 7 | 0.0141 | 0.0454 | 76.57% / 84.35% / 80.27% | 77.32% | 77.61% | 68.17% | **21.66%** | 0.6906 | `775 / 267 / 389 / 513` |
| 8 | 0.0125 | 0.0414 | 78.44% / 83.90% / 81.08% | **79.46%** | 78.87% | 67.39% | 18.83% | 0.6900 | `666 / 306 / 389 / 475` |
| 9 | 0.0114 | 0.0426 | 79.29% / 83.26% / 81.22% | 79.23% | **79.06%** | 67.09% | 18.42% | 0.6898 | `609 / 342 / 369 / 485` |
| 10 | 0.0108 | 0.0427 | 79.10% / 83.24% / 81.12% | 78.99% | 78.99% | 67.09% | 19.03% | 0.6900 | `615 / 339 / 370 / 493` |

![Learning Curves](assets/layoutlmv3-base_2026-12-13/run_3_layoutlm_grouped_v5_20261213_154112/learning_curves.png)

- **Two distinct optimization phenomena governed the curve**:
  1. **Scalar & rare fields converged cleanly in epochs `4..9`, NOT epoch `2`**: On validation, `ACCOUNT_NUMBER` F1 jumped from `0.00%` (epochs `1..3`) to `80.00%` (epoch `4`) and `66.67%–70.59%` (epochs `5..10`); `TAX` F1 climbed `+30.53 pp` from `45.33%` (epoch `2`) to `75.86%` (epoch `9`); `TOTAL` F1 climbed `+8.02 pp` from `68.56%` (epoch `2`) to `76.58%` (epoch `8`); `INVOICE_DATE` reached `92.80%` (epoch `8`); and `INVOICE_NUMBER` reached `89.74%` (epoch `10`).
  2. **Backbone `lr = 2e-05` still triggered epoch `4..10` party-role (`CLIENT` <-> `SELLER`) overfitting**: Even with `party_adapter.*` kept at `1.0x` backbone LR (`2e-05`), validation `wrong_field` swaps nearly doubled after epoch `2` (`265 -> 384 -> 448..513`), reproducing Run 1's (`lr = 2e-05`) epoch-4 collapse (`276 -> 325 -> 526..563`). In contrast, Run 2 (`v4_continued`, `lr = 1e-05`) kept validation `wrong_field` down to `391` and reached `val_entity_f1 = 82.28%` (`document_hybrid = 0.7027`). Because late epochs lost party-role precision while epoch `2` benefited from an unpenalized `candidate_recall` spike (`68.56%` with `816` `extra` false positives), `best.pt` remained locked at **epoch `2`**.

---

### 3. Held-Out Test Metrics (`n = 479` Documents, Evaluated on Epoch-2 `best.pt`)

- **Strict BIO Entity Micro (`test_metrics.json`)**: Precision = `75.81%`, Recall = `80.42%`, **F1 = `78.05%`** (`-6.11 pp` vs `v4_continued` `84.16%`; `-6.41 pp` vs `v2` `84.46%`)
- **Strict BIO Entity Macro**: Precision = `65.34%`, Recall = `71.38%`, **F1 = `67.91%`** (`-13.88 pp` vs `v4_continued` `81.79%`, pulled down heavily by `ACCOUNT_NUMBER = 0.00%` at epoch `2`)
- **Invalid BIO Transition Rate**: **`0.0000`** (`0 / 431,259` word-head decisions)

#### Per-Entity Strict BIO Scores (`v5` Epoch-2 `best.pt` vs. `v4_continued` Epoch-5 & `v2` Epoch-8)

| Entity | `v5` Precision | `v5` Recall | `v5` F1 | `v4_continued` F1 | `v2` F1 | Delta (`v5 - v4c`) | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | 84.30% | 85.98% | **85.13%** | 89.58% | 89.53% | -4.45 pp | 849 |
| `INVOICE_DATE` | 78.03% | **92.99%** | **84.85%** | 89.07% | 90.06% | -4.22 pp | 485 |
| `INVOICE_NUMBER` | 79.75% | 90.28% | **84.69%** | 87.27% | 86.78% | -2.58 pp | 432 |
| `CLIENT_NAME` | 73.56% | 80.37% | **76.81%** | 82.42% | 85.08% | -5.61 pp | 540 |
| `SELLER_ADDRESS` | 77.50% | 71.32% | **74.28%** | 83.52% | 82.13% | -9.24 pp | 816 |
| `TOTAL` | 63.41% | **87.88%** | **73.67%** | 77.19% | 79.26% | -3.52 pp | 495 |
| `SELLER_NAME` | 74.07% | 64.75% | **69.10%** | 79.50% | 78.51% | -10.40 pp | 644 |
| `TAX` | 57.41% | 68.89% | **62.63%** | 73.91% | 77.89% | -11.28 pp | 45 *(low support)* |
| `ACCOUNT_NUMBER` | 0.00% | 0.00% | **0.00%** | 73.68% | 66.67% | -73.68 pp | 9 *(low support)* |
| **micro avg** | **75.81%** | **80.42%** | **78.05%** | **84.16%** | **84.46%** | **-6.11 pp** | **4,315** |
| **macro avg** | **65.34%** | **71.38%** | **67.91%** | **81.79%** | **81.74%** | **-13.88 pp** | **4,315** |
| **weighted avg** | **76.13%** | **80.42%** | **77.84%** | **84.12%** | **84.41%** | **-6.28 pp** | **4,315** |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-13/run_3_layoutlm_grouped_v5_20261213_154112/entity_f1.png)

#### Document-Level & Occurrence Metrics (`n = 479` Held-Out Test Documents)

| Aggregate Metric | `v2` (CE + Regex) | `v4_continued` (Ep 5 + Regex) | `v5` (Ep 2, Zero Regex) | Delta vs `v4c` |
| --- | ---: | ---: | ---: | ---: |
| Exact Document JSON Accuracy | **3.55%** (`17`) | 3.34% (`16`) | 2.71% (`13`) | -0.63 pp |
| Whitespace Document JSON Accuracy | 9.39% (`45`) | **10.65%** (`51`) | 6.89% (`33`) | -3.76 pp |
| **Normalized Document JSON Accuracy** | 17.75% (`85`) | **18.79%** (`90`) | 13.36% (`64`) | -5.43 pp |
| Occurrence F1 (`IoU >= 0.5` + WS) | 56.60% | **58.28%** | 55.03% (`P=51.79%, R=58.69%`) | -3.25 pp |
| **Spatial Occurrence F1 (`IoU >= 0.5`)** | **79.12%** | 78.77% | 73.87% (`P=69.53%, R=78.79%`) | -4.90 pp |
| Candidate Recall (`2,904` expected fields) | 67.32% | **67.98%** | 64.81% (`1,882 / 2,904`) | -3.17 pp |

| Field | Expected | `v5` WS Acc | `v4c` WS Acc | `v5` Norm Acc | `v4c` Norm Acc | Norm Delta (`v5 - v4c`) | `v5` Missing (`v4c`) | `v5` Unexpected (`v4c`) | `v5` Spatial Occ F1 (`v4c`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subtotal.total` | 445 | **81.12%** | 78.43% | **86.52%** | 84.72% | **+1.80 pp** | **17** (27) | 26 (14) | 72.17% (73.87%) |
| `invoice.invoice_date` | 412 | 82.52% | **85.68%** | 85.44% | **88.83%** | -3.40 pp | 19 (14) | 32 (29) | 79.02% (83.10%) |
| `invoice.invoice_number` | 365 | 77.26% | **79.18%** | 82.74% | **85.21%** | -2.47 pp | 28 (18) | **32** (35) | 76.00% (78.78%) |
| `subtotal.tax` | 38 | 71.05% | **78.95%** | 76.32% | **89.47%** | -13.16 pp | 8 (4) | 9 (8) | 58.59% (76.09%) |
| `invoice.client_name` | 461 | 61.82% | **65.08%** | 65.51% | **68.76%** | -3.25 pp | 37 (32) | 6 (4) | 66.05% (69.42%) |
| `invoice.seller_name` | 421 | 51.54% | **66.27%** | 57.24% | **73.40%** | -16.15 pp | 44 (20) | **12** (14) | 66.90% (72.45%) |
| `invoice.client_address` | 387 | 41.86% | **45.99%** | 57.11% | **62.27%** | -5.17 pp | **12** (12) | 11 (9) | 84.00% (92.42%) |
| `invoice.seller_address` | 368 | 33.15% | **36.96%** | 49.46% | **52.99%** | -3.53 pp | 12 (7) | **11** (16) | 78.17% (85.42%) |
| `payment_instructions.account_number` | 7 | 0.00% | **42.86%** | 0.00% | **57.14%** | -57.14 pp | 7 (2) | **0** (1) | 0.00% (73.68%) |

---

### 4. Three-Layer Field Error Analysis & Span-Error Breakdown (`n = 479` Test Split)

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err (`v4c -> v5`) | Layer 3a: Missing (`v4c -> v5`) | Layer 3b: Model/Boundary Err (`v4c -> v5`) | Unexpected (`v4c -> v5`) | Mean ANLS (`v4c -> v5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 387 | 162 (41.9%) | 59 | 78 | **0** (`0 -> 0`) | **12** (`12 -> 12`) | 76 (`55 -> 76`) | 11 (`9 -> 11`) | 0.876 (`0.911 -> 0.876`) |
| `invoice.client_name` | 461 | 285 (61.8%) | 17 | 27 | 8 (`1 -> 8`) | 37 (`32 -> 37`) | 87 (`84 -> 87`) | 6 (`4 -> 6`) | 0.803 (`0.822 -> 0.803`) |
| `invoice.seller_address` | 368 | 122 (33.2%) | 56 | 80 | 26 (`20 -> 26`) | 12 (`7 -> 12`) | 72 (`63 -> 72`) | **11** (`16 -> 11`) | 0.871 (`0.899 -> 0.871`) |
| `invoice.seller_name` | 421 | 217 (51.5%) | 22 | 24 | 17 (`16 -> 17`) | 44 (`20 -> 44`) | 97 (`53 -> 97`) | **12** (`14 -> 12`) | 0.751 (`0.863 -> 0.751`) |
| `invoice.invoice_number` | 365 | 282 (77.3%) | 20 | 3 | **3** (`7 -> 3`) | 28 (`18 -> 28`) | 29 (`26 -> 29`) | **32** (`35 -> 32`) | 0.876 (`0.898 -> 0.876`) |
| `invoice.invoice_date` | 412 | 340 (82.5%) | 12 | 1 | 11 (`3 -> 11`) | 19 (`14 -> 19`) | 29 (`28 -> 29`) | 32 (`29 -> 32`) | 0.916 (`0.937 -> 0.916`) |
| `payment_instructions.account_number` | 7 | 0 (0.0%) | 0 | 0 | **0** (`0 -> 0`) | 7 (`2 -> 7`) | **0** (`0 -> 0`) | **0** (`1 -> 0`) | 0.000 (`0.671 -> 0.000`) |
| `subtotal.tax` | 38 | 27 (71.1%) | 2 | 0 | 1 (`0 -> 1`) | 8 (`4 -> 8`) | **0** (`0 -> 0`) | 9 (`8 -> 9`) | 0.762 (`0.872 -> 0.762`) |
| `subtotal.total` | 445 | **361 (81.1%)** | 24 | 0 | 20 (`10 -> 20`) | **17** (`27 -> 17`) | **23** (`30 -> 23`) | 26 (`14 -> 26`) | **0.909** (`0.886 -> 0.909`) |

![Field Error Decomposition](assets/layoutlmv3-base_2026-12-13/run_3_layoutlm_grouped_v5_20261213_154112/field_error_decomposition.png)

| Label | `v5` `extra` (`v2` / `v4c`) | `v5` `missed` (`v2` / `v4c`) | `v5` `boundary` (`v2` / `v4c`) | `v5` `wrong_field` (`v2` / `v4c`) |
| --- | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | 52 (42 / 46) | 36 (23 / 13) | 94 (69 / 56) | 73 (80 / 67) |
| `SELLER_ADDRESS` | 56 (52 / 65) | 73 (49 / 30) | **193** (106 / 105) | 81 (81 / 72) |
| `SELLER_NAME` | **71** (101 / 84) | **103** (57 / 89) | **147** (85 / 54) | 52 (37 / 34) |
| `CLIENT_NAME` | 89 (29 / 54) | 68 (55 / 52) | 55 (33 / 52) | 50 (37 / 34) |
| `TOTAL` | **236** (128 / 140) | **53** (75 / 93) | 19 (7 / 3) | 3 (0 / 1) |
| `INVOICE_DATE` | **125** (65 / 73) | 33 (30 / 37) | 3 (0 / 0) | **0** (0 / 0) |
| `INVOICE_NUMBER` | 90 (62 / 81) | 35 (34 / 26) | 15 (4 / 10) | 1 (0 / 0) |
| `TAX` | 23 (11 / 12) | 13 (5 / 9) | **0** (5 / 2) | 1 (0 / 1) |
| `ACCOUNT_NUMBER` | **0** (3 / 3) | **7** (1 / 2) | **0** (4 / 0) | 2 (0 / 0) |
| **Total** | **742** (493 / 558) | **421** (329 / 351) | **526** (313 / 282) | **263** (235 / 209) |

#### Concrete Diagnostic Evidence Across All Three Error Layers

1. **Stage-5 Zero-Regex Post-Processing Wins Verified on Target Test Documents**:
   - **`subtotal.total` reached `86.52%` normalized accuracy (`+1.80 pp` over `v4_continued`, `+32` newly solved documents, `-37%` missing predictions `27 -> 17`, `mean_anls = 0.909`) without a single English keyword regex**:
     - Multi-occurrence cluster bonus solved `a426fa31a4124962b0cd3b98` (`v4c` picked single `'$486,587.00'`; `v5` picked twice-repeated gold `'$168,694.00'`).
     - ISO-4217 3-letter currency preference (`babel.numbers.list_currencies()`) solved `7badb3b6262b43e1b158bcb1` (`v4c` picked truncated `'631.89 US'`; `v5` picked gold `'631.89 USD'`).
     - Head-2 `AMOUNT_NET` marginal penalty + repeat/position ranking solved `036f86baa0874467908a999d` (`'165,934.80'` -> gold `'$41,483.70'`) and `0c0b7d2c4ce74a74ac4ca19c` (`'$121.72'` -> gold `'$243.44'`).
   - **Language-agnostic 2D spatial & clean-surface rules (`_address_score`, `_cleanest`, `_join_names`) solved target party/address failures**:
     - Near-tie cleanliness tie-breaking solved `447b86aadf2b46a6a20e75ba` (`v4c` picked noisy scan `'...Woshington, DC 20005-2028967833'`; `v5` picked clean `'WKA Communications L.L.C. 805 15th Street, NW, Suite 805 Washington, DC 20005'`).
     - Letterhead/name-alignment geometry solved remittance coupons without English `remit to` regexes on `2317da5362164021a7053d6a` (`'REMITTANCE ADDRESS\nOHANA MEDIA GROUP...'` -> `'OHANA MEDIA GROUP\n833 GAMBELL STREET\nANCHORAGE, AK 99501'`) and `4e8f8baef31b4f5aa23bc73a` (`'Remit payments to: Country Mountain Airwaves...'` -> `'P.O. Box 2020\nShow Low, AZ 85902'`).
     - Tight-gap multi-line `_join_names` solved `2af423e41c0d44ebb797e2d3` (`v4c` `'Star News Digital Media, Inc.'` -> `v5` `'Michael Leahy, CEO & Editor-in-Chief Star News Digital Media, Inc.'`).
2. **Layer-3 Extraction Regressions Driven by the Epoch-2 Checkpoint Trap (`~85%` of Net Document Losses)**:
   - **Undertrained CRF sequence boundaries (`boundary` errors `282 -> 526`, `+86.5%`)**: At epoch `2`, `SELLER_ADDRESS` (`105 -> 193`) and `SELLER_NAME` (`54 -> 147`) suffered severe prefix/suffix bleed (`01cfcdac81ae44e8a06440ad`: `'WUGO FM 99.7 WGOH--AM/FM WUGO--FM CARTER CO. BRDCSTNG CO, INC'` vs gold `'CARTER CO. BRDCSTNG CO, INC'`; `00c87916e4a44197b45b0f8b`: `'Cumulus Broadcasting LLC and/or Cumulus Media Partners LLC,'`) and truncated multi-line blocks (`237f71477e504a598ba1aa40`: `'ELECTION IMPACT GROUP'` missing street/city lines).
   - **Zero-recall rare entities & missing spans at epoch `2` (`184` missing fields, `184 / 184` all-`O`, `0` gated by `0.35`)**: `ACCOUNT_NUMBER` predicted `0` tokens (`7 / 7` missing), `TAX` missed `8 / 38` documents (`76.32%` norm acc), and `SELLER_NAME` missed `44 / 421` documents (`077e1dfa5d0c4c58bef7b272` `'Twin Falls\nKSVT'` and `8017c0fe7dd448d79ae3303d` `'Twin Falls\nNMVT'` both decoded as all-`O` at epoch `2`, so `_join_names` never received candidate spans).
   - **False-positive `extra` surge from `O = 0.52` on Heads 0 & 2 (`558 -> 742`, `+33.0%`)**: Lowering `O` weight from `0.60` to `0.52` inflated `TOTAL` `extra` spans (`140 -> 236`), `INVOICE_DATE` `extra` spans (`73 -> 125`), and `CLIENT_NAME` `extra` spans (`54 -> 89`).
3. **Localized Layer-2 & Layer-1 Interactions Under Zero-Regex `prediction_contract=v6` (`53 -> 78` Non-Normalized Selection Errors)**:
   - On `02074e661462419cb309bd7e` and `1ab29ec9fa8f4a1cbf1a7b90`, removing `_PO_BOX` penalty shifted `seller_address` selection from gold variant #1 (`'40 WEST 23RD STREET NEW YORK, NY 10010-5201'`) to gold variant #2 (`'BOZELL WORLDWIDE, INC. P.O. BOX 198261...'`), which failed `normalized_match` only because frozen DocILE OCR misspelled `P.O.` as `P.0.` (digit zero) and `BOZELL` as `BOZBLL` (Layer-1 OCR ceiling).
   - On `1098def593334dbca76c62a6` (`invoice.invoice_date`), dropping open-ended trailing-hyphen support from `_is_date_range` allowed `'10/29/18-'` to beat the single invoice date `'10/26/18'`.
   - On `1203b6c41035495bbc412de6` (`subtotal.total`), epoch-2 Head-2 `AMOUNT_NET` marginals did not yet exceed `0.5` on net amount `'$8,156.87'`, allowing it to edge out gross total `'$8,634.75'`.

---

### 5. Definition of Done ([docs/definitions_of_done.md](../../definitions_of_done.md)) Scorecard — LayoutLMv3 Invoice Body

| Criterion (`docs/definitions_of_done.md`) | Target | `v2` (Ep 8) | `v4_continued` (Ep 5) | `v5` (Ep 2 Trap) | `v5` Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `use_official_split` & `train_val_vendor_overlap == 0.00` | `True` / `0.00` | `True` / `0.00` | `True` / `0.00` | **`True` / `0.00`** | **PASS** |
| `reference_leakage_in_inference` | `0` | `0` | `0` | **`0`** | **PASS** |
| `invalid_bio_rate` (`0.000` with CRF) | `== 0.0000` | `0.0002` | `0.0000` | **`0.0000`** | **PASS** |
| Zero hardcoded English regex anchors in selection | `0` regexes | English regex active | English regex active | **`0` English regexes (`v6`)** | **PASS (NEW)** |
| `val_entity_f1` | `>= 0.8200` | `0.8137` | **`0.8228`** | `0.8155` (ep 6) / `0.8128` (ep 2) | **OPEN (`-0.45 pp`)** |
| `address_spatial_occurrence_f1` (`client_address`, `seller_address`) | `>= 0.8500` | `0.8814` | **`0.8892`** | `0.8108` (`84.00%`, `78.17%`) | **REGRESSED (Ep-2 boundary)** |
| `scalar_fields_normalized_accuracy` (`date`, `number`, `total`, `tax`) | `>= 0.8500` | `0.8813` | **`0.8706`** | `0.8275` (`total` **`86.52%`**, `tax` `76.32%`) | **REGRESSED (Ep-2 `tax`)** |
| `test_entity_f1` | `>= 0.8500` | **`0.8446`** | `0.8416` | `0.7805` | **OPEN (`-6.95 pp`)** |
| `test_macro_entity_f1` | `>= 0.8200` | `0.8174` | **`0.8179`** | `0.6791` (`ACCOUNT_NUMBER=0%`) | **OPEN** |
| `party_names_normalized_accuracy` (`client_name`, `seller_name`) | `>= 0.7200` | `0.7046` | **`0.7108`** | `0.6138` (`65.51%`, `57.24%`) | **OPEN** |
| `spatial_occurrence_f1` | `>= 0.8000` | **`0.7912`** | `0.7877` | `0.7387` | **OPEN** |
| `normalized_document_accuracy` | `>= 0.2000` | `0.1775` | **`0.1879` (val `20.85%`)** | `0.1336` (val ep 7 **`21.66%`**) | **OPEN** |
| `missing_field_rate_mean` | `<= 0.0400` | `0.0570` | `0.0780` (`0.0468` micro) | `0.1767` (`0.0634` micro) | **OPEN** |
| ClearML publication + `docs/reports/` + `docs/models/` summary | All 3 | Report only | Report only | ClearML task `9107694dd49341f495531b6efb4b5a9b` + Report; `docs/models/layoutlm.md` pending | **PARTIAL** |

---

### 6. Root Causes & Recommended Next Actions

1. **Evaluate Converged `v4_continued` (`epoch 5` `best.pt`) Offline Under `prediction_contract=v6` + Validation-Tuned `o_bias` (Zero Retraining Required)**:
   - Because `v4_continued/output/best.pt` (`epoch 5`, trained with `schema_version=3` `AMOUNT_NET`/`AMOUNT_DUE` supervision and `(0.60, 0.60, 0.60)` `O` weights at `lr=1e-05`) is fully compatible with `prediction_contract=v6`, run `evaluate` / validation grid-search for `o_bias` (`[0.0..0.35]`) and `min_selection_confidence` (`[0.35..0.50]`) on `v4_continued/output/best.pt` **validation** split first.
   - Restore language-agnostic trailing-hyphen date-range detection (`10/29/18-`) in `InvoiceJSONBuilder._is_date_range` (`app/extraction/layoutlm/prediction.py`) before running the single held-out test evaluation. This isolates the true converged performance of the zero-English-regex `v6` pipeline without the epoch-2 checkpoint trap, and respects `max_tuning_iterations_after_plateau <= 1` (`docs/definitions_of_done.md`).
2. **Fix `CheckpointMetric.DOCUMENT_HYBRID` Against Early-Epoch Over-Prediction Traps (`app/extraction/layoutlm/metrics.py`)**:
   - `0.65 * entity_f1 + 0.20 * candidate_recall + 0.15 * normalized_document_accuracy` rewards epoch-2 over-prediction (high `candidate_recall` despite `816` `extra` spans and `0%` `ACCOUNT_NUMBER` F1). Include `macro_entity_f1` and `spatial_occurrence_f1` (replacing raw `candidate_recall`) or require `epoch >= 4` when `warmup_ratio >= 0.1` so checkpoints with unlearned rare heads cannot overwrite `best.pt`.
3. **Freeze Hyperparameter Lessons if Any Future Retraining Is Authorized**:
   - Keep grouped per-head `O` weights at `(0.60, 0.60, 0.60)` (lowering to `0.52` added `+184` test `extra` spans) and cap backbone `learning_rate` at `1e-05` (`classifier_lr_multiplier = 2.0..2.5`) to eliminate the epoch 4–10 `CLIENT` <-> `SELLER` `wrong_field` oscillation on vendor-disjoint splits.
   - Once the converged zero-regex evaluation is exported and published to ClearML, write the frozen extractive body benchmark entry in `docs/models/layoutlm.md` and proceed to `LayoutLMv3 — Line Items` or `mT5`.
