# layoutlmv3-base — Line-Items Training Analysis (2026-12-17)

## Run 1: `layoutlm_items_v2_20261217_140140`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_items_v2_20261217_140140` (remote run directory `./runs/layoutlm_items_v2_20261217_140140`)
- **ClearML task**: `a9f99d4fa2eb4251852637bffc1570c5` (`https://app.clear.ml/projects/1f8f45dbc586486a9554211cf68f2df0/tasks/a9f99d4fa2eb4251852637bffc1570c5/output/log`)
- **Direct baseline**: `layoutlm_items_v1` ([layoutlmv3-base_2026-12-16.md](layoutlmv3-base_2026-12-16.md), ClearML task `41bef4cc3fa54225b107979826e327b6`, epoch-9 `best.pt`)
- **Task & preprocessing configuration (`output/config.json`)**:
  - `model_name=microsoft/layoutlmv3-base` (`initial_epoch=0`, pretrained backbone), `line_items_only=True`, `reading_order="no-xy-cut"`, `use_snapped_boxes=True`, `window_stride=128`, `max_length_tokens=512`, `min_word_coverage=0.5`, `bbox_jitter=8`.
- **Stage-2 (`v2`) architectural, supervision, and evaluation changes vs. `v1`**:
  1. **Expanded 22-entity / 47-state grouped BIO-CRF schema** (up from `14` entities / `31` states in `v1`):
     - **Head 0 (`7` BIO states)**: `ITEM_DESCRIPTION` plus new text/code distractors `ITEM_CODE`, `ITEM_UOM` (`v1` had `ITEM_DESCRIPTION` only, `3` BIO states).
     - **Head 1 (`15` BIO states)**: `ITEM_QUANTITY`, `ITEM_UNIT_PRICE_GROSS`, `ITEM_AMOUNT_GROSS`, `ITEM_UNIT_PRICE_NET`, `ITEM_AMOUNT_NET` plus new tax distractors `ITEM_TAX`, `ITEM_TAX_RATE` (`v1` had `11` BIO states).
     - **Head 2 (`25` BIO states)**: `10` `ITEM_HEADER_*` entities (adding `CODE`, `UOM`, `TAX`, `TAX_RATE` headers) plus `TABLE_FOOTER_TOTAL` and `TABLE_FOOTER_NET` (`v1` had `17` BIO states).
  2. **Optimization & checkpoint selection**: Cooled `learning_rate` from `1.5e-05` (`v1`) to `1.2e-05` (`classifier_lr_multiplier=2.5` -> `3.0e-05` on `classifier.*` and `crf.*`), `batch_size=16`, `weight_decay=0.02`, `warmup_ratio=0.1`, `lr_scheduler=cosine`, `num_epoch=10`, `early_stopping_patience=4`, `checkpoint_metric=document_hybrid` (`0.40 * entity_f1 + 0.20 * spatial_occurrence_f1 + 0.40 * bipartite_row_f1_2d`).
  3. **Updated evaluation contracts (`app/extraction/line_item_evaluation.py`, `app/extraction/layoutlm/document_inspection.py`)**:
     - `spatial_occurrence_f1` now snaps reference cell boxes to covered OCR-word unions (`overlap / word_area >= 0.50`) while recording `raw_grid_spatial_occurrence_f1` separately.
     - `LineItemRowEvaluator.evaluate` filters out empty-public-field reference rows (`1,900 -> 1,778` public test rows; `2,662 -> 2,645` public validation rows), scores zero-public-row documents as `1.0` when `0` rows are predicted, and computes `item_description_mean_anls` only on documents with reference descriptions.
     - `diagnostics/document_fields.csv` (`834.4 KB` val, `86.9 KB` test) is now populated.
  4. **Post-training validation calibration (`output/validation_calibration.json`)**: Selected `o_bias = [0.0, 0.0, 0.0]` and `min_selection_confidence = 0.35` (vs `0.50` in `v1`).
- **Stage wall-clock timings (`output/stage_timings.csv`)**: `load_source=3.47s`, `prepare_run=0.38s`, `split=0.73s`, `preprocess=6.35s`, `build_loaders=17.96s`, `train=3,230.13s` (`9` epochs at `~248.9s` train + `~57.3s` eval + `~52.7s` diagnostics per epoch), `calibration=196.52s`, `held_out_evaluation=73.66s`, `publish=45.01s` (total `3,574.2s` = `59.6 min`).
- **Comparability checks**:
  1. **Cohort & split identity vs. `v1` (`True` — exact match)**: `4,890` accepted documents (`train=4,007`, `validation=450` / `835` windows / `120,945` words, `test=433` / `4,563` public gold cell spans / `1,778` non-empty public reference rows).
  2. **Epoch alignment (verified)**: Early stopping triggered after **epoch `9`** (`patience=4`) because validation `document_hybrid` peaked at **epoch `5`** (`0.6119`). `output/best.pt`, `output/test_metrics.json`, and `diagnostics/test/` (`entity_errors=1968`, `epoch=5`) were all exported consistently from **epoch `5`**.
  3. **Contract difference note (`v2` vs `v1`)**: Strict token/span `metric_contract` (`ocr_word_field_window_strict_iob2_v1`) is identical to `v1` (`n = 4,563` spans). Document-level `spatial_occurrence_f1`, `bipartite_row_f1_2d`, and `item_description_mean_anls` use the corrected `v2` contract; Section 3 compares `v2` against **both** `v1` raw reported numbers and `v1` re-scored under the identical `v2` contract.
  4. **Support counts**: All 4 public entities have high test support (`ITEM_DESCRIPTION=1,498`, `ITEM_AMOUNT_GROSS=1,141`, `ITEM_QUANTITY=1,014`, `ITEM_UNIT_PRICE_GROSS=910`).

---

### 2. Training & Validation Dynamics (`epochs 1..9`, Early Stopped at Epoch 9)

| Epoch | Train Loss | Val Loss | Val Entity P / R / F1 | Val Numeric Cols F1 | Val `ITEM_DESCRIPTION` F1 | Val Row F1 (`2D`) | Val Spatial Occ F1 (Snapped) | Val Desc Mean ANLS | `document_hybrid` | Val `extra / missed / boundary / wrong_field` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8179 | 0.2459 | 48.23% / 68.98% / 56.77% | 64.16% | 39.01% | 21.18% | 53.89% | 44.65% | 0.4196 | `3423 / 630 / 1598 / 1024` |
| 2 | 0.1251 | 0.1792 | 60.51% / 80.93% / 69.24% | 70.19% | 68.37% | 30.03% | 64.09% | 55.09% | 0.5253 | `2698 / 530 / 584 / 756` |
| 3 | 0.0834 | **0.1369** | 72.56% / 78.38% / 75.36% | 77.02% | 72.34% | 34.54% | 69.36% | 55.43% | 0.5783 | `1453 / 918 / 434 / 452` |
| 4 | 0.0655 | 0.1404 | 70.91% / 82.56% / 76.29% | 78.19% | 73.11% | 35.81% | 70.90% | 58.36% | 0.5902 | `1847 / 807 / 284 / 322` |
| **5 (`best.pt`)** | **0.0545** | **0.1385** | **74.80% / 82.99% / 78.68%** | **80.99%** | **74.85%** | **37.68%** | **73.23%** | **57.04%** | **0.6119** | **`1464 / 764 / 322 / 307`** |
| 6 | 0.0467 | 0.1471 | 71.13% / **84.66%** / 77.31% | 79.09% | 74.33% | 36.54% | 72.76% | **60.83%** | 0.6009 | `1799 / 587 / 322 / 450` |
| 7 | 0.0405 | 0.1466 | 71.88% / 83.52% / 77.27% | 79.48% | 73.76% | 36.93% | 73.02% | 59.30% | 0.6028 | `1719 / 684 / 327 / 393` |
| 8 | 0.0360 | 0.1463 | 72.02% / 84.48% / 77.76% | 79.87% | 74.54% | 37.46% | 73.19% | 59.74% | 0.6073 | `1739 / 635 / 320 / 377` |
| 9 (`last.pt`) | 0.0329 | 0.1461 | 73.17% / 83.03% / 77.79% | 79.39% | **75.53%** | **38.08%** | 72.96% | 58.86% | 0.6094 | `1588 / 726 / 300 / 399` |

![Learning Curves](assets/layoutlmv3-base_2026-12-17/run_1_layoutlm_items_v2_20261217_140140/learning_curves.png)

- **Key trajectory findings**:
  1. **Slower Head-0 convergence & higher boundary noise than `v1`**: Adding `ITEM_CODE` and `ITEM_UOM` into **Head 0** dropped epoch-1 `ITEM_DESCRIPTION` validation F1 from `61.51%` (`v1`) to `39.01%` (`v2`, `1,598` `boundary` errors). Even at peak epoch `5`, validation `ITEM_DESCRIPTION` F1 reached only **`74.85%`** (`75.53%` at epoch `9`), compared to **`78.87%`** in `v1` (`-4.02 pp`), with validation `boundary` errors remaining `2.1x` higher than `v1` (`322` vs `153`).
  2. **Under-converged early stop at Epoch 5**: Increasing total BIO states by `+51.6%` (`31 -> 47`) while lowering `learning_rate` by `-20%` (`1.5e-05 -> 1.2e-05`) left epoch-5 `train_loss` at `0.0545` (`2.39x` `v1`'s `0.0228`). A precision dip on `ITEM_UNIT_PRICE_GROSS` at epoch `6` (`80.22% -> 71.56%`, `extra: 1,464 -> 1,799`) dropped `document_hybrid` from `0.6119` to `0.6009`; recovery across epochs `7..9` (`0.6028 -> 0.6073 -> 0.6094`) fell `0.0025` short of epoch `5` before `early_stopping_patience=4` terminated training after epoch `9`.
  3. **Zero invalid BIO transitions**: `GroupedBIOCRF` maintained `0 / 362,835` invalid transitions across all 9 epochs (`invalid_bio_rate = 0.0000`).

---

### 3. Held-Out Test Metrics (`n = 433` Documents, Epoch-5 `best.pt` vs. `v1` Epoch-9 `best.pt`)

- **Strict BIO Entity Micro (`output/test_metrics.json`, `n = 4,563` spans)**: Precision = `76.64%` (`-2.52 pp` vs `v1`), Recall = `81.81%` (`-1.10 pp` vs `v1`), **F1 = `79.14%`** (**`-1.85 pp` regression vs `v1` `80.99%`**; target `>= 83.00%`)
- **Strict BIO Entity Macro**: Precision = `77.38%`, Recall = `82.70%`, **F1 = `79.87%`** (`-1.85 pp` vs `v1` `81.72%`)
- **Numeric Columns Macro Entity F1**: **`81.83%`** (`-1.70 pp` vs `v1` `83.53%`; target `>= 85.00%`)
- **Field-Word Micro / Macro F1**: `82.55%` / `82.15%` (`-1.18 pp` / `-1.62 pp` vs `v1` `83.73%` / `83.77%`)
- **Invalid BIO Transition Rate**: **`0.0000`** (`0` invalid transitions — passes `<= 0.001`)

#### Per-Entity Strict BIO Scores (`v2` vs. `v1`, Identical `433`-Document Test Split)

| Entity | `v2` Precision | `v2` Recall | `v2` Entity F1 | `v1` Entity F1 | Delta (`v2 - v1`) | DoD Target | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ITEM_QUANTITY` | 86.74% | 88.36% | **87.54%** | **88.11%** | -0.57 pp | `>= 85.0%` (numeric avg) | 1,014 |
| `ITEM_UNIT_PRICE_GROSS` | 77.70% | 83.85% | **80.66%** | **84.04%** | **-3.38 pp** | `>= 85.0%` (numeric avg) | 910 |
| `ITEM_AMOUNT_GROSS` | 71.25% | **84.49%** | **77.31%** | **78.44%** | -1.13 pp | `>= 85.0%` (numeric avg) | 1,141 |
| `ITEM_DESCRIPTION` | 73.85% | 74.10% | **73.98%** | **76.28%** | **-2.30 pp** | `>= 78.0%` | 1,498 |
| **Numeric Columns Avg** | 78.56% | 85.57% | **81.83%** | **83.53%** | **-1.70 pp** | `>= 85.0%` | 3,065 |
| **micro avg** | **76.64%** | **81.81%** | **79.14%** | **80.99%** | **-1.85 pp** | `>= 83.0%` | **4,563** |
| **macro avg** | **77.38%** | **82.70%** | **79.87%** | **81.72%** | **-1.85 pp** | — | **4,563** |
| **weighted avg** | **76.83%** | **81.81%** | **79.16%** | **81.00%** | **-1.84 pp** | — | **4,563** |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-17/run_1_layoutlm_items_v2_20261217_140140/entity_f1.png)

#### Document-Level Row, Spatial, & Table-Region Metrics (`n = 433` Test Documents)

| Metric | `v1` Reported (Old Contract) | `v1` Re-Scored (Same `v2` Contract) | `v2` Reported (`test_metrics.json`) | Apples-to-Apples Delta (`v2 - v1`) | DoD Target |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bipartite_row_f1_2d` (document macro) | 40.18% | **49.50%** | **44.98%** | **-4.52 pp** (`+4.80 pp` vs raw `v1`) | `>= 73.00%` |
| Micro Row F1 (`correct / ref / pred`) | 44.86% (`853 / 1900 / 1903`) | **47.18%** (`853 / 1778 / 1903`) | **46.10%** (`839 / 1778 / 1862`) | -1.08 pp (`-14` exact rows) | — |
| `spatial_occurrence_f1` (snapped OCR words) | — | **75.38%** | **74.67%** | -0.71 pp | `>= 83.00%` |
| `raw_grid_spatial_occurrence_f1` (raw grid) | 42.69% | 42.69% | **42.73%** | +0.04 pp | Secondary diagnostic |
| `item_description_mean_anls` (doc macro) | 52.82% | ~70.4% *(doc macro)* / **78.65%** *(assigned rows)* | **59.35%** | **-11.0 pp** *(42 docs had all descriptions deleted by clusterer bug!)* | `>= 88.00%` |
| `table_region_iou` | 46.43% | 46.43% | **46.78%** | +0.35 pp | Diagnostic |
| `missed_cells` (snapped `IoU < 0.5`) | 3,099 *(raw grid)* | ~710 *(snapped)* | **`746`** | — | Diagnostic |
| `net_gross_column_swaps` | 79 *(raw grid, `conf=0.50`)* | — | **`285`** *(snapped, `conf=0.35`)* | Snapped boxes + `conf=0.35` expose net-column FPs | Close to `0` |
| `header_footer_bleed` | 5 | 5 | **`4`** (`0.08%`) | -1 | Close to `0` |
| `row_grouping_errors` | 40 | — | **`234`** | **`+194`** (`LineItemRowClusterer` `x0` bug) | Close to `0` |

---

### 4. Three-Layer Cell & 2D Row Error Analysis: Why `v2` Regressed Against `v1`

![Cell BIO and 2D Row Error Decomposition](assets/layoutlmv3-base_2026-12-17/run_1_layoutlm_items_v2_20261217_140140/field_error_decomposition.png)

#### Layer 1 — Critical Post-Processing Bug in `v2` `LineItemRowClusterer` (`182` Exact-Numeric Test Rows Stripped of Descriptions!)

- **Bug 1A — Left-margin check deletes every description to the right of `ITEM_QUANTITY` (`app/extraction/layoutlm/line_items.py:331-334` + `352-357`)**:
  - Lines 331–334 reject any description fragment where `span["bbox"][0] > anchor_left + 2 * word_height`, where `anchor_left = min(cell["bbox"][0] for cell in anchors[nearest])`.
  - On standard `[Quantity | Description | Unit Price | Total]` invoices, `anchor_left` is `Quantity.x0` (`x = 100..300`), while `Description.x0` lies to its right (`x = 180..405`, `> anchor_left + 2 * word_height`)! Every such description is pushed into `unattached`, and lines 352–357 (`if min(abs(center - value) for value in anchor_y) <= 2.2 * word_height: continue`) **permanently discard it**!
  - **Measured impact**:
    - On held-out `test` (`n = 433`), **`42` entire documents** had **100% of their predicted `ITEM_DESCRIPTION` spans deleted from the output rows**, causing **`182 / 1,778` (`10.24%`) non-empty gold rows** whose numeric cells were 100% exact to fail with `description = ""` (for example, `02a5c4103d8a487c847c415f` where `quantity` at `[300, 351, 320, 361]`, `description = ':30 WYQE SPOTS'` at `[397, 351, 555, 363]`, `unit_price` at `[652, 351, 708, 361]`, and `total_price` at `[817, 351, 884, 361]` were all predicted on `y = 351`, yet `':30 WYQE SPOTS'` was deleted; and `2680d38513584971aa49b18a` where `'Series Race No. 8 Grid Sheet'` at `x0 = 280` right of `quantity` `x0 = 167` was deleted).
    - **Offline validation replay proof (`n = 450` validation docs, zero test tuning)**: Even on `100%` ground-truth **oracle** cells, this bug dropped validation oracle row recall from `84.88%` (`v1`) down to **`78.37%` (`2,073 / 2,645`)**. Removing the broken `x0 > anchor_left` deletion and guarding sub-row merges immediately restores validation oracle recall to **`86.20%` (`2,280 / 2,645`, `+7.83 pp`)**, lifts validation `item_description_mean_anls` by **`+10.31 pp` (`57.04% -> 67.35%` on epoch 5; `58.86% -> 68.94%` on epoch 9)**, and raises validation `bipartite_row_f1_2d` from `37.68% -> 40.05%` (`38.08% -> 41.46%` on epoch 9).
- **Bug 1B — `_numeric_score` net-column penalty is never enforced on single-candidate cells (`line_items.py:171-192, 439-444`)**:
  - `_numeric_score` subtracts `0.3 * net_marginal + 0.3 * net_column`, **but** `max(selected, key=_numeric_score)` still selects a single false-positive gross cell (`len(selected) == 1`) even when `_numeric_score <= 0.0` inside an `ITEM_HEADER_AMOUNT_NET` / `ITEM_AMOUNT_NET` column!
  - On validation (`epoch 5`), **`205` of `330` `extra_unannotated_col_only` row failures** (plus `48` false rows on `17` net-only documents) occur when every annotated public column (`description` and/or `quantity`) matched 100%, yet an unthresholded net-column `total_price` / `unit_price` prediction polluted the row (`285` `net_gross_column_swaps` on test).
- **Bug 1C — Unguarded complementary sub-row merge (`line_items.py:261-274`)**:
  - Merging any two adjacent numeric bands within `1.8 * word_height` whenever `prior_labels.isdisjoint(labels)` merges two distinct rows when Row 1 predicted `{total_price}` and Row 2 predicted `{quantity}` or `{unit_price}`, even when both rows have separate `ITEM_DESCRIPTION` lines at their respective `y` centers.

#### Layer 2 — Complete `v2` Test Row Outcome Breakdown (`n = 1,778` Non-Empty Public Gold Rows)

| Row Outcome Category (`diagnostics/test/document_predictions.jsonl`) | `v2` Test Rows (`n = 1,778`) | Share | Root Cause Layer |
| --- | ---: | ---: | --- |
| **Exact 2D Row Match (`complete == True`)** | **839** | **47.19%** | Matched (`853` in `v1`) |
| **Description Deleted to Empty (`numerics 100% exact`)** | **182** | **10.24%** | **`LineItemRowClusterer` `x0 > anchor_left` + `continue` Bug** |
| **Multi-Cell or Cross-Row Misalignment** | **164** | **9.22%** | Unguarded sub-row merge + Cell BIO |
| **Wrapped Description Split or Boundary Drift (`0.25 < ANLS < 0.85`, numerics exact)** | **150** | **8.44%** | Head-0 `CODE/UOM` boundary fragmentation (`270` BIO boundary errors) |
| **Extra Unannotated Column Penalty (`all gold cells exact`)** | **126** | **7.09%** | Unthresholded `_numeric_score` on net-only columns |
| **Missing Numeric Cell in Row** | **100** | **5.62%** | Improved vs `v1` (`171 -> 100`) due to `conf = 0.35` vs `0.50` |
| **Unassigned Row Count Mismatch (Merged or Missed)** | **91** | **5.12%** | Sub-row merge + missed cells |
| **Wrong or Swapped Numeric Cell (`unit_price <-> total_price`)** | **69** | **3.88%** | Improved vs `v1` (`105 -> 69`) via column/arithmetic swap check |
| **Description Wrong Text (`ANLS <= 0.25`, numerics exact)** | **41** | **2.31%** | Cell BIO FN / extra description FP |
| **No Predicted Rows on Non-Empty Document** | **16** | **0.90%** | Improved vs `v1` (`68 -> 16`) due to `conf = 0.35` + unclipped regions |

#### Layer 3 — Cell BIO Span Error Comparison (`v2` Epoch 5 vs. `v1` Epoch 9, `n = 4,563` Test Spans)

| Entity | `v2` `extra` (`v1`) | `v2` `missed` (`v1`) | `v2` `boundary` (`v1`) | `v2` `wrong_field` (`v1`) | Primary Cause of `v2` Cell Regression |
| --- | ---: | ---: | ---: | ---: | --- |
| `ITEM_QUANTITY` | 124 (120) | 109 (105) | 18 (10) | **4** (8) | Stable (`-0.57 pp`) |
| `ITEM_UNIT_PRICE_GROSS` | 178 (156) | 120 (99) | **2** (3) | 66 (42) | Epoch-5 early stop + `15`-state Head-1 swaps (`-3.38 pp`) |
| `ITEM_AMOUNT_GROSS` | 354 (283) | **125** (147) | **25** (49) | 62 (42) | Recall rose (`83.09% -> 84.49%`), boundary fell `-49%`, but `extra` FPs rose `+71` (`-1.13 pp`) |
| `ITEM_DESCRIPTION` | 258 (244) | 253 (240) | 270 (228) | **0** (0) | Inconsistent vendor `ITEM_CODE`/`ITEM_UOM` annotations in Head 0 split description boundaries (`+42` `boundary`, `-2.30 pp`) |
| **Total** | **914** (803) | **607** (591) | **315** (290) | **132** (92) | Total test span errors `1,968` vs `1,776` (`+192`) |

---

### 5. Definition of Done Scorecard & Stopping-Rule Audit (`docs/definitions_of_done.md`)

| Gate (`docs/definitions_of_done.md:12-15, 126-135`) | Target | `v1` Result | `v2` Result | Status | Assessment |
| --- | ---: | ---: | ---: | :---: | --- |
| `use_xy_cut == False` (`window_stride == 128`) | `False` (`128`) | `False` (`128`) | `False` (`128`, `config.json` fixed) | **PASS** | Verified in `output/config.json:80` |
| `invalid_bio_rate` | `<= 0.001` | **`0.0000`** | **`0.0000`** | **PASS** | `0` invalid transitions across all splits |
| `test_entity_f1` | `>= 0.83` | **`0.8099`** | `0.7914` | **FAIL (`v1` `-2.01 pp`)** | `v1` remains best cell BIO checkpoint |
| `numeric_columns_entity_f1` | `>= 0.85` | **`0.8353`** | `0.8183` | **FAIL (`v1` `-1.47 pp`)** | `v1` within `1.47 pp` of target |
| `item_description_f1` | `>= 0.78` | **`0.7628`** | `0.7398` | **FAIL (`v1` `-1.72 pp`)** | Head-0 `CODE/UOM` competition hurt `v2` |
| `spatial_occurrence_f1` (snapped words) | `>= 0.83` | **`0.7538`** | `0.7467` | **FAIL (`-7.62 pp`)** | Contract bug fixed (`42.69% -> 74.67%`) |
| `item_description_mean_anls` | `>= 0.88` | **~0.704 / 0.787** | `0.5935` | **FAIL** | Crushed in `v2` by `x0 > anchor_left` deletion bug |
| `bipartite_row_f1_2d` | `>= 0.73` | **`0.4950`** *(v2 contract)* | `0.4498` | **FAIL** | Blocked by `182` dropped descriptions + `126` net-col FPs |
| `test_entity_f1 - bert_items_test_entity_f1` | `>= 0.05` | Pending | Pending | **PENDING** | `infra/scripts/bert/train_items.sh` ready to run |
| `max_tuning_iterations_after_plateau` | `<= 1` | Run 1 (`0.8099`) | Run 2 (`0.7914`, `delta = -0.0185 < 0.010`) | **PLATEAU TRIGGERED** | Prioritize offline row-clustering fixes + `BERT` baseline; at most 1 bug-fix `v3` run if re-training is authorized |

---

### 6. Root Causes & Prioritized Next Actions

1. **Immediate Priority (Zero Retraining, `~2 min` GPU Replay via `evaluate_items.sh`) — Fix the 3 Bugs in `LineItemRowClusterer` (`app/extraction/layoutlm/line_items.py`)**:
   - Delete the broken `span["bbox"][0] > anchor_left + 2 * word_height` rejection and `<= 2.2 * word_height: continue` drop (`lines 331-334, 352-357`) so descriptions to the right of `ITEM_QUANTITY` attach cleanly to their row's Voronoi `y` band (`+10.31 pp` validation ANLS immediately).
   - Enforce a minimum net-penalized score threshold in `_numeric_score` selection (`lines 171-192, 439-444`): suppress any `items.unit_price` or `items.total_price` cell whose net-adjusted score drops below `min_selection_confidence` (or where `net_marginal >= gross_confidence` / `net_column` is active without a matching gross column header), eliminating false gross cells on net-only rows (`285` test swaps, `205` validation extra-column row failures).
   - Guard complementary sub-row merging (`lines 261-274`) so two numeric bands never merge when both bands align with separate `ITEM_DESCRIPTION` fragments, and copy span dictionaries before swapping `unit["label"]` and `total["label"]` (`line 425`).
   - Run `infra/scripts/layoutlm/evaluate_items.sh` (`commands.cli evaluate layoutlm --line-items-only --calibrate-validation`) offline on **both** `v1` `best.pt` (ClearML `41bef4cc3fa54225b107979826e327b6`, `80.99%` cell BIO F1) and `v2` `best.pt` (`a9f99d4fa2eb4251852637bffc1570c5`), selecting the higher **validation** configuration.
2. **Run `BERT — Line Items` Control Baseline (`infra/scripts/bert/train_items.sh`)**:
   - Execute `infra/scripts/bert/train_items.sh` on the identical `4,890`-document split (`--line-items-only --no-xy-cut --use-official-split --random-seed 42`) to close the mandatory cross-model DoD gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05`.
3. **Optional Single Controlled `v3` Retraining vs. Track Freeze (`max_tuning_iterations_after_plateau <= 1`)**:
   - Because `v1 -> v2` changed `test_entity_f1` by `< +0.010` (`80.99% -> 79.14%`), **do not** add further complex head classes. If one clean `v3` retraining pass is run after verifying Phase 1 offline on `v1` `best.pt`, revert **Head 0** to pure `("ITEM_DESCRIPTION",)` (removing noisy `ITEM_CODE` and `ITEM_UOM`), restore `learning_rate = 1.5e-05` (`early_stopping_patience = 5`), and add `o_bias` calibration support for Head-1 net-vs-gross precision; otherwise freeze `v1` `best.pt` + fixed 2D clusterer as the `LayoutLMv3 — Line Items` benchmark and advance to `mT5 — Line Items`.

---

## Run 2: `layoutlm_items_v3_20261217_193902`

**Keep epoch 10 as the line-item baseline.** On the same 433 test documents, strict cell F1 rose by 2.60 percentage points (pp) to **81.74%**. Complete-row F1 rose by 6.07 pp to **51.04%**. The largest remaining gap is 21.96 pp to the row target. Correct descriptions now reach more rows, but gross amounts lose recall. Test the row decoder on saved validation predictions before any new training. See the [improvement plan](../plans/layoutlm-items-v3.md).

### 1. Run metadata and comparability

| Check | Evidence |
| --- | --- |
| Source | `data/interim/layoutlm_items_v3_20261217_193902`, [ClearML task](https://app.clear.ml/projects/1f8f45dbc586486a9554211cf68f2df0/tasks/4867183b64c0426fb3e88549e7591c3d/output/log). Run 1 above is the direct baseline, `layoutlm_items_v2_20261217_140140`. |
| Cohort | Both manifests are byte-identical. All 4,890 IDs have accepted status. Training has 4,007 documents, validation has 450 and test has 433. The saved validation and test references match across runs. All 282,426 test word and head records match on document, page, window, word index, head, text, box and public gold label. |
| Coverage | Preprocessing accepted 4,890 of 5,680 raw documents. It excluded 723 of 5,180 training documents and 67 of 500 official validation documents. Of the 790 exclusions, 769 involved an annotation with no assigned word. Rejection reasons can overlap. Scores cover the accepted set. |
| Split | Both runs use the official split and seed 42. A check against `data/raw/docile-clearml/raw.parquet` with the project converter and `DatasetsSplit._vendor_key` found **zero** common vendor keys between training and internal validation. The official test subset shares **109** keys with training. The fallback uses a document ID when the seller name is missing. Do not describe the test set as vendor-disjoint. |
| Selection | The maximum validation `document_hybrid` score matches the metadata in each `output/best.pt` (v2 epoch 5, 0.611927 and v3 epoch 10, 0.639180). The test JSON has no top-level epoch. Its scores and document rows match the test diagnostics, which identify epochs 5 and 10 respectively. The v3 test export has 683 windows and 94,142 words. |
| Contracts | Both use `ocr_word_field_window_strict_iob2_v1`. The line-item prediction contract changed from version 1 to 2. Public labels and scoring rules agree. Row assembly, auxiliary supervision, training and calibration changed together. The document deltas measure the whole pipeline. |

Both runs start from the pretrained `microsoft/layoutlmv3-base` backbone. They use grouped BIO heads with a CRF, batch size 16, cosine decay, warmup 0.10, weight decay 0.02, classifier dropout 0.20 and a classifier learning rate multiplier of 2.5. Both use `no-xy-cut`, 512 tokens, stride 128, word coverage 0.50 and box jitter 8.

V3 removes the item code and unit of measure from the description head. It keeps their headers and the net and tax labels. The schema has 20 entities, down from 22. The learning rate rose from 1.2e-5 to 1.5e-5 and patience rose from 4 to 5. All 10 epochs ran. The recorded stages took 165.1 minutes, including 155.0 minutes of training, compared with 59.6 minutes overall for v2. The separate raw preprocessing log records another 791.5 seconds for v3.

Both runs kept the three O biases at zero. V3 calibration selected 0.30 for `min_selection_confidence` and saved it in `best.pt`. V2 kept 0.35. The per-epoch validation exports use the initial 0.35. They cannot recover candidates below that threshold.

### 2. Training and validation dynamics

The selection score weights strict entity F1 by 40%, snapped spatial F1 by 20% and row F1 by 40%. Validation has 835 windows, 120,945 words and 6,354 public spans.

| Epoch | Train loss | Val loss | Entity F1 | Numeric F1 | Description F1 | Spatial F1 | Row F1 | Description ANLS | Selection score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6580 | 0.1870 | 64.52% | 66.26% | 60.31% | 60.91% | 30.30% | 58.22% | 0.5011 |
| 3 | 0.0680 | 0.1131 | 75.66% | 76.35% | 74.88% | 71.25% | 39.44% | 67.94% | 0.6029 |
| 4 | 0.0537 | **0.1101** | 75.52% | 74.09% | 77.54% | 70.81% | 35.60% | 67.12% | 0.5861 |
| 5 | 0.0441 | 0.1116 | **78.63%** | **79.69%** | 77.74% | 73.76% | 42.02% | 70.93% | 0.6301 |
| 8 | 0.0276 | 0.1226 | 77.73% | 78.19% | 78.04% | 74.10% | 43.35% | **71.16%** | 0.6325 |
| **10** | 0.0236 | 0.1217 | 78.47% | 78.85% | **78.79%** | **74.53%** | **44.05%** | 70.00% | **0.6392** |

![Training loss and validation scores. The F1 marker shows the entity peak at epoch 5.](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/learning_curves.png)

Loss diverged after epoch 4. Between epochs 5 and 10, entity precision rose from 73.53% to 75.44% while recall fell from 84.48% to 81.76%. Row F1 gained 2.03 pp. This explains the choice of epoch 10 despite the earlier entity peak. V3 validation entity F1 at selection was 0.21 pp below v2. The test gain in cell F1 did not repeat on validation.

#### Offline validation replay

I passed each export's saved `entities` and `auxiliary_spans` to `TableRegionDetector.detect` and `LineItemRowClusterer.cluster`. Only the evaluator used references. The current code reproduced every saved v3 validation row. This replay used 450 validation documents and no new model inference.

| Inputs and row code | Correct / predicted / reference rows | Mean row F1 | Description ANLS, 302 documents |
| --- | ---: | ---: | ---: |
| V2 epoch 5 as exported | 1,021 / 2,644 / 2,645 | 37.68% | 57.04% |
| Same v2 cells and anchors, current code | 1,091 / 2,646 / 2,645 | 39.95% | 67.35% |
| V3 epoch 10 as exported | 1,097 / 2,639 / 2,645 | 44.05% | 70.00% |

![Validation row F1 and description ANLS with both versions of the row code](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/validation_replay.png)

The code change alone recovered 70 more complete rows on v2 inputs and added 10.31 pp of description ANLS. The next 4.11 pp of mean row F1 came with only six more correct rows in aggregate. Each document has equal weight regardless of row count. The comparison does not isolate a training hyperparameter.

### 3. Held-out test metrics

These results use the existing exports. Deltas use unrounded scores. The [project targets](../definitions_of_done.md) apply to the four public line-item fields.

| Strict BIO entity | Support | V3 precision | V3 recall | V3 F1 | V2 F1 | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ITEM_DESCRIPTION` | 1,498 | 80.18% | 77.77% | **78.96%** | 73.98% | +4.98 |
| `ITEM_QUANTITY` | 1,014 | 87.86% | 87.77% | **87.81%** | 87.54% | +0.27 |
| `ITEM_UNIT_PRICE_GROSS` | 910 | 81.74% | 85.60% | **83.63%** | 80.66% | +2.97 |
| `ITEM_AMOUNT_GROSS` | 1,141 | 74.84% | 82.65% | **78.55%** | 77.31% | +1.25 |
| Micro | 4,563 | 80.72% | 82.77% | **81.74%** | 79.14% | +2.60 |
| Macro | 4,563 | 81.15% | 83.45% | **82.24%** | 79.87% | +2.37 |

![Strict test entity F1 and support](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/entity_f1.png)

V3 matched 3,777 of 4,563 spans from 4,679 predictions. V2 matched 3,733 from 4,871. Micro precision rose by 4.09 pp and recall by 0.96 pp. Field-word micro and macro F1 reached 84.39% and 83.95%. The auxiliary schema changed, so loss and head-level word accuracy are poor measures of progress across these runs.

| Metric | V2 | V3 | Change (pp) | Target and status |
| --- | ---: | ---: | ---: | --- |
| Strict micro F1 | 79.14% | 81.74% | +2.60 | 83%, short by 1.26 pp |
| Numeric macro F1, 3,065 spans | 81.83% | 83.33% | +1.50 | 85%, short by 1.67 pp |
| Description F1 | 73.98% | 78.96% | +4.98 | 78%, pass |
| Description mean ANLS, 298 documents | 59.35% | 75.92% | +16.57 | 88%, short by 12.08 pp |
| Snapped spatial occurrence F1 | 74.67% | 75.09% | +0.42 | 83%, short by 7.91 pp |
| Raw grid spatial F1 | 42.73% | 42.77% | +0.04 | Diagnostic |
| Table region IoU | 46.78% | 47.18% | +0.40 | Diagnostic |
| Complete-row F1, mean over 433 documents | 44.98% | 51.04% | +6.07 | 73%, short by 21.96 pp |
| Invalid BIO rate | 0 | 0 | 0 | At most 0.001, pass |

The reading order and stride pass. The required 5 pp gain over BERT remains open because there is no matched BERT result here. The [v1 report](layoutlmv3-base_2026-12-16.md) lists 80.99% strict F1. V3 exceeds that by about 0.75 pp. V1 used different document scoring rules.

Row matching uses one-to-one assignment, equal decimal values, description ANLS of at least 0.85 and no extra public field. The average document precision and recall were 51.10% and 51.64%. V3 matched **929 of 1,778** reference rows from 1,810 predictions, up from 839 of 1,778 from 1,862. Pooled row F1 was 51.78%. Of 54 documents without public rows, 40 had empty predictions and scored 1. On the other 379 documents, mean F1 was 47.76% versus 41.10% for v2.

Row F1 rose on 77 documents and fell on 33. A paired document bootstrap with 10,000 resamples and seed 42 gives a 95% interval of **+3.07 to +9.08 pp** for the row change. The spatial interval spans **−1.38 to +2.25 pp**. Treat the spatial change as uncertain. These intervals omit training variance and dependence across documents from the same vendor.

#### Additional value checks from saved predictions

The line-item export lacks invoice-body occurrence and JSON accuracy metrics. These checks use the four public values. They exclude invoice addresses, invoice totals and account numbers. The counts differ from BIO support because a row value can cover several spans.

| Derived check | V2 | V3 |
| --- | ---: | ---: |
| Value occurrence precision / recall / F1 | 75.01% / 74.39% / 74.70% | 77.59% / 77.99% / 77.79% |
| Candidate value recall | 3,419 / 4,249 (80.47%) | 3,460 / 4,249 (81.43%) |
| All rows exact | 118 / 433 (27.25%) | 131 / 433 (30.25%) |
| All rows equal after whitespace cleanup | 122 / 433 (28.18%) | 137 / 433 (31.64%) |
| All rows pass decimal and ANLS rules | 149 / 433 (34.41%) | 174 / 433 (40.18%) |

For occurrence scores, match values once per field and document with the row evaluator's decimal and ANLS rules. Ignore row identity and geometry. V3 matched 3,314 of 4,249 values from 4,271 final fields. Candidate recall uses the saved cells before grouping. For each all-row check, require equal row counts and a complete one-to-one match under that rule. Empty pairs pass.

### 4. Three-layer field error analysis

Of 4,249 expected values, **3,266** passed in their assigned rows. Of those, 3,045 were exact, 17 more matched after whitespace cleanup and 204 more passed decimal comparison or the description ANLS threshold. The other **983** failed in the assigned row. The table partitions those failures by the evidence available.

| Field | Expected | Passed in row | Match elsewhere | No match, OCR passes | No match, OCR fails |
| --- | ---: | ---: | ---: | ---: | ---: |
| Description | 1,377 | 892 | 150 | 237 | 98 |
| Quantity | 821 | 717 | 46 | 47 | 11 |
| Gross unit price | 910 | 772 | 30 | 92 | 16 |
| Gross amount | 1,141 | 885 | 40 | 148 | 68 |
| **Total** | **4,249** | **3,266** | **266** | **524** | **193** |

![Failed fields by availability of a matching value and OCR agreement](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/row_field_errors.png)

![Cell BIO span outcomes and 2D row failure decomposition](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/field_error_decomposition.png)

**Frozen OCR and references.** When no matching value occurs in a saved cell or final row, collect OCR words with at least half their area in each reference box. Use page word order, join distinct description fragments and take the first numeric fragment. Compare with the same decimal and ANLS rules. The 193 failures can include OCR errors, reading order, box coverage, parsing and annotation errors. This check uses gold geometry only for diagnosis. It cannot prove a hard extraction ceiling.

- In `0d0ecd36877b4b8cba6bc9d3`, the reference is `$29,212.99`. OCR and the predicted amount both read `$29,212,99`. The current parser produces different values.
- In `092d50e934b94b7181a00d32`, `$ 56,745.00` and `$56,745.00` compare equal. Both rows pass. Changing the model to reproduce the space would add no row credit.

**Selection and reconstruction.** Of the 266 failed fields with a match elsewhere, 264 have a matching cell of the same type in the document. Two descriptions match only after assembly in another row. Repeated values can satisfy several searches. This is a count of leads for inspection. The one-to-one counts in section 3 control for repeated values.

- In `02074e661462419cb309bd7e`, the correct candidate `HOST EVENTS AND EXPERIENCES` absorbed `SPONSORSHIP` from the next line. ANLS fell to 0.692. The gross amount was correct.
- In `016985e27277483dbc599e9b`, the decoder placed `$10.00` in a separate row below the description and quantity. Spatial F1 was 1 and row F1 was 0. The exported grouping counter was also 0.
- In `02a5c4103d8a487c847c415f`, v3 kept `:30 WYQE SPOTS` to the right of quantity 10. V2 lost that description. The count of documents with description candidates but no description in any output row fell from 42 to zero.

**Extraction and candidate filtering.** For 524 failed fields, the OCR text in the reference region passes, but the saved candidates and final fields lack a match. This includes errors before the confidence cutoff and fragmented spans. The export cannot separate all of them. In `036f86baa0874467908a999d`, `entity_errors.csv` lists four missed quarter descriptions. All four `41,483.70` words have gold `B-ITEM_AMOUNT_GROSS` and predicted public `O` in `word_predictions.csv` with confidence 0.9979–0.9992. The export has zero candidates and zero rows. A change to row assembly alone cannot recover them. Public O can include auxiliary classes. The file lacks the full O/B/I probability vector.

| Strict span error records | Extra | Missed | Boundary | Wrong field |
| --- | ---: | ---: | ---: | ---: |
| Description | 207 | 253 | 161 | 0 |
| Quantity | 116 | 119 | 10 | 2 |
| Gross unit price | 149 | 99 | 9 | 48 |
| Gross amount | 274 | 162 | 33 | 46 |
| **V3** | **746** | **633** | **213** | **96** |
| V2 | 914 | 607 | 315 | 132 |

Boundary and wrong-field records include both false positives and false negatives. Description boundary records fell from 270 to 161. Gross amount extras fell from 354 to 274, but misses rose from 125 to 162. Gross amount recall fell from 84.49% to 82.65%. Across all test windows, 166 gross amount starts became public O and 20 became unit price starts.

#### What prevented complete rows?

I repeated the evaluator's assignment on saved rows. It maximizes complete matches first, then correct fields. The counts below agree with every exported complete-row count. Assignment ties can affect the failure classes.

| One outcome per reference row | Validation, epoch 10 | Test, epoch 10 |
| --- | ---: | ---: |
| Complete | 1,097 | 929 |
| All required values pass, extra fields only | 332 | 107 |
| Description alone fails | 238 | 174 |
| Gross amount alone fails | 144 | 83 |
| Gross unit price alone fails | 38 | 47 |
| Quantity alone fails | 19 | 33 |
| Multiple failures or a failed value plus an extra field | 479 | 266 |
| No assigned prediction | 298 | 139 |
| **Total** | **2,645** | **1,778** |

The test export separately counts 739 missed cell boxes, 241 predicted cells overlapping net boxes, 4 header or footer overlaps and 240 estimated grouping errors. V2 had 746, 285, 4 and 234. These counts overlap and use different units. The grouping estimate compares an oracle reconstruction with actual row matches and caps the oracle at the number of spatially complete items. It can miss true splits. A net overlap alone does not establish a wrong gross price.

### 5. Root causes, validation-replay experiments, and next actions

Offline validation replay on all 450 epoch-10 validation documents (`10,000` paired bootstrap resamples, seed `42`, zero `test` tuning) separated working decoder changes from dead ends:

| Validation decoder experiment (`n = 450` docs, `2,645` gold rows) | Complete / pred / ref rows | Mean row F1 | Delta (`95%` bootstrap CI) | Docs `+ / -` | Description ANLS | All 5 guardrails |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Frozen epoch-10 baseline (`LineItemRowClusterer()`) | `1,097 / 2,639 / 2,645` | `44.05%` | `0.00 pp` | `0 / 0` | `70.00%` | Control |
| `--omit-net-unit-price` and/or `--omit-net-amount` | `1,097 / 2,639 / 2,645` | `44.05%` | `+0.00 pp` (`[0.00, 0.00]`) | `0 / 0` | `70.00%` | **FAIL** (`row_gain`) |
| `--description-geometry` (`1.5 * word_height` gap + header `x` overlap) | `1,065 / 2,830 / 2,645` | `41.90%` | `-2.16 pp` (`[-3.66, -0.80]`) | `11 / 34` | `64.41%` | **FAIL** (regresses) |
| Footer-net sum check (`sum(rows) == TABLE_FOOTER_NET < TABLE_FOOTER_TOTAL`) | `1,094 / 2,636 / 2,645` | `43.90%` | `-0.16 pp` | `1 / 2` | `70.00%` | **FAIL** |
| **Preserve single-anchor multi-line BIO descriptions** (`<= 1` overlapping numeric band) | **`1,140 / 2,635 / 2,645`** | **`46.66%`** | **`+2.61 pp` (`[+1.40, +3.99]`)** | **`20 / 0`** | **`71.83%`** | **PASS (`5 / 5`)** |

1. **Preserve single-anchor multi-line `B-/I-` `ITEM_DESCRIPTION` spans (`+2.61 pp` validation row F1, zero regressions).** `LineItemRowClusterer.cluster` unconditionally splits every multi-line `B-ITEM_DESCRIPTION..I-ITEM_DESCRIPTION` span into per-line fragments before symmetric Voronoi midpoint assignment (`(anchor_y[i] + anchor_y[i+1]) / 2`). On top-aligned multi-line rows, continuation lines cross the midpoint and attach to the next row, breaking both rows. Keeping a multi-line BIO span intact whenever `<= 1` numeric row anchor falls within `[y0 - 0.6 * word_height, y1 + 0.6 * word_height]` (anchoring on its first line's `y` center) recovers **43 complete validation rows** (`1,097 -> 1,140`) across **20 improved documents and 0 declined documents**.
2. **Why column-header net omission (`--omit-net-*`) fired zero times.** On net-only invoices (`73` validation docs, `59` test docs), surface column headers read `"Amount"`, `"Price"`, or `"Total"`, so Head 2 predicts `ITEM_HEADER_AMOUNT_GROSS` on `92.7%` of net-only columns (`0` net-header-only columns). Even an **oracle** net/gross column gate lifts test row F1 by at most `+2.18 pp` (`51.04% -> 53.22%`), whereas oracle cell inputs through the current 2D clusterer reach **`90.43%`** document row F1 (`1,614 / 1,778` rows). Thus the remaining gap above `~54%` comes from missed/fragmented cell BIO extraction (`739` missed cells) and Frozen-OCR / reference discrepancies (`193` values), not header-rule thresholds.
3. **Auxiliary export wiring and training runtime (`155.0 min` vs. `53.8 min`).** `FieldWindow` now exports all `AUXILIARY_ITEM_DISTRACTOR_FIELDS` (`ITEM_TAX`, `ITEM_TAX_RATE`, `ITEM_HEADER_CODE/UOM/TAX/TAX_RATE`). Both `v2` and `v3` executed `461` batches per epoch (`batch_size = 16`, `dataloader_num_workers = 4`), and `v3` used fewer CRF states (`43` vs. `47`), yet epoch-1 training time rose `3.1x` (`04m17s -> 13m25s`) due to slower GPU FP32 throughput without mixed-precision autocast (`bf16` / `fp16` with `float32` CRF reductions).
4. **Benchmark closure and stopping rule.** Run 1 treated `v2` as the plateau trigger and `v3` used the one post-plateau tuning iteration (`max_tuning_iterations_after_plateau <= 1`). Keep `v3` epoch-10 weights frozen, ship the validation-approved single-anchor BIO description preservation + full spatial invariance check in `ValidationReplay`, run `infra/scripts/bert/train_items.sh` on the identical `4,890`-document split to close `test_entity_f1 - bert_items_test_entity_f1 >= 0.05`, and carry extractive/OCR ceilings into `mT5 — Line Items`. See [layoutlm-items-v4.md](../plans/layoutlm-items-v4.md) (superseding [layoutlm-items-v3.md](../plans/layoutlm-items-v3.md) after validation replay).

### 6. Planning handoff (`improvement-plan` input)

- **Track**: `layoutlm` / `line_items`
- **Structured handoff artifact**: [analysis_handoff.json](assets/layoutlmv3-base_2026-12-17/run_2_layoutlm_items_v3_20261217_193902/analysis_handoff.json)
- **Delta vs. `v2` (`layoutlm_items_v2_20261217_140140`)**: `+2.60 pp` strict `test_entity_f1` (`79.14% -> 81.74%`); `+0.75 pp` vs. `v1` (`80.99% -> 81.74%`, post-plateau `LayoutLMv3` retraining budget exhausted: freeze weights)

| DoD Gate (`docs/definitions_of_done.md`) | Actual (`v3`) | Target | Deficit | Status | Action Tier |
| --- | ---: | ---: | ---: | :---: | --- |
| `bipartite_row_f1_2d` | `51.04%` | `>= 73.00%` | `21.96 pp` | **OPEN** | `validation_replay` (`+2.61 pp` BIO-span fix) + `mT5` benchmark |
| `item_description_mean_anls` | `75.92%` | `>= 88.00%` | `12.08 pp` | **OPEN** | `validation_replay` (`+1.83 pp` BIO-span fix) + `mT5` benchmark |
| `spatial_occurrence_f1` | `75.09%` | `>= 83.00%` | `7.91 pp` | **OPEN** | Frozen extractive ceiling (`track_freeze`) |
| `numeric_columns_entity_f1` | `83.33%` | `>= 85.00%` | `1.67 pp` | **OPEN** | `validation_replay` (`0.30` calibrated replay) |
| `test_entity_f1` | `81.74%` | `>= 83.00%` | `1.26 pp` | **OPEN** | Frozen extractive ceiling (`track_freeze`) |
| `test_entity_f1 - bert_items_test_entity_f1` | Pending | `>= +5.00 pp` | Pending | **OPEN** | `control_baseline` (`infra/scripts/bert/train_items.sh`) |
| `item_description_f1` | `78.96%` | `>= 78.00%` | `0.00 pp` | **PASS** | Completed (`+4.98 pp` vs `v2`) |
| `invalid_bio_rate` | `0.0000` | `<= 0.001` | `0.0000` | **PASS** | Completed (`GroupedBIOCRF`) |
| `use_xy_cut == False` (`window_stride == 128`) | `False` (`128`) | `False` (`128`) | `0` | **PASS** | Completed |
