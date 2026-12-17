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
