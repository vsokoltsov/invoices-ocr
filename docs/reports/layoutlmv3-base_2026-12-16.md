# layoutlmv3-base — Line-Items Training Analysis (2026-12-16)

## Run 1: `layoutlm_items_v1` (`layoutlm_items_v1_20261216_202450`)

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_items_v1` (remote run directory `./runs/layoutlm_items_v1_20261216_202450`)
- **ClearML task**: `41bef4cc3fa54225b107979826e327b6` (`https://app.clear.ml/projects/1f8f45dbc586486a9554211cf68f2df0/tasks/41bef4cc3fa54225b107979826e327b6/output/log`)
- **Task mode**: `line_items_only=True` (`microsoft/layoutlmv3-base`, pretrained backbone initialization, `initial_epoch=0`)
- **Preprocessing & input geometry (`infra/scripts/layoutlm/train_items.sh`)**:
  - `preprocess layoutlm --use-snapped-boxes --no-xy-cut --line-items-only --min-word-coverage 0.5 --classifier-mode grouped` (`window_stride=128`, `max_length_tokens=512`, `bbox_jitter=8`).
  - Note on metadata reporting: `output/config.json` still records the static string `"reading_order": "xy-cut-v2"` from training config serialization even when the input Parquet was built with `--no-xy-cut`.
- **Three-head grouped BIO-CRF layout (`classifier=grouped_bio_v1`, `use_crf=True`, `use_party_adapter=False`)**:
  - **Head 0 (text column)**: `ITEM_DESCRIPTION`
  - **Head 1 (numeric columns + net distractors)**: `ITEM_QUANTITY`, `ITEM_UNIT_PRICE_GROSS`, `ITEM_AMOUNT_GROSS`, plus auxiliary `ITEM_UNIT_PRICE_NET`, `ITEM_AMOUNT_NET`
  - **Head 2 (table start/end & column-header anchors)**: `ITEM_HEADER_DESCRIPTION`, `ITEM_HEADER_QUANTITY`, `ITEM_HEADER_UNIT_PRICE_GROSS`, `ITEM_HEADER_AMOUNT_GROSS`, `ITEM_HEADER_UNIT_PRICE_NET`, `ITEM_HEADER_AMOUNT_NET`, `TABLE_FOOTER_TOTAL`, `TABLE_FOOTER_NET`
- **Optimization & calibration**:
  - `num_epoch=10` (all 10 epochs completed; `early_stopping_patience=4`), `batch_size=16`, `learning_rate=1.5e-05`, `classifier_lr_multiplier=2.5` (`3.75e-05` on `classifier.*` and `crf.*`), `classifier_dropout=0.2`, `lr_scheduler=cosine`, `weight_decay=0.02`, `warmup_ratio=0.1`, `random_seed=42`.
  - **Checkpoint metric (`CheckpointMetric.DOCUMENT_HYBRID`, line-items formula)**: `0.45 * entity_f1 + 0.20 * spatial_occurrence_f1 + 0.35 * bipartite_row_f1_2d`.
  - **Post-training validation calibration (`--calibrate-validation`, `output/validation_calibration.json`)**: Tuned strictly on `validation` (`n = 450` documents, `835` windows, `49.90s`), selecting `o_bias = [0.0, 0.0, 0.0]` and raising `min_selection_confidence` from `0.35` to `0.50`.
- **Stage wall-clock timings (`output/stage_timings.csv`)**: `load_source=2.96s`, `split=0.54s`, `preprocess=7.70s`, `build_loaders=14.79s`, `train=5,178.29s` (`~444.1s` train + `~46.2s` eval + `~27s` diagnostics/hooks per epoch), `calibration=49.90s`, `held_out_evaluation=54.23s`, `publish=45.20s` (total `5,353.9s` = `89.2 min`).
- **Comparability checks**:
  1. **Cohort & split identity (`output/split_manifest.csv`)**: Official vendor-disjoint DocILE split (`use_official_split=True`) over **`4,890` accepted line-item documents** (`train=4,007` documents, `validation=450` documents / `835` windows / `120,945` words, `test=433` documents). Note that `39 / 450` (`8.67%`) validation documents and `54 / 433` (`12.47%`) test documents pass preprocessing via auxiliary net/header/footer annotations while containing zero public gross/description/quantity line-item cells.
  2. **Epoch alignment (verified)**: `output/best.pt`, `output/test_metrics.json`, and `diagnostics/test/` (`entity_errors=1776`, `epoch=9`) were all exported consistently from **epoch `9`**, which achieved the highest validation `document_hybrid` score (`0.5689`).
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`; `prediction_contract={"version": 1, "mode": "line_items", "table_geometry": "predicted header and footer anchors", "row_grouping": "page-local geometric bands"}`.
  4. **Support counts (high support on all public columns)**: Every public entity has `>= 910` held-out test spans (`ITEM_DESCRIPTION=1,498`, `ITEM_AMOUNT_GROSS=1,141`, `ITEM_QUANTITY=1,014`, `ITEM_UNIT_PRICE_GROSS=910`; total `4,563` gold public spans across `1,900` reference items).
  5. **Baseline status**: This run is the first completed `LayoutLMv3 — Line Items` benchmark (`v1`). No `BERT — Line Items` report exists in `docs/reports/` yet, so the cross-model gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05` remains pending the `BERT — Line Items` control run on the identical `4,890`-document split manifest.

---

### 2. Training & Validation Dynamics (`epochs 1..10`)

| Epoch | Train Loss | Val Loss | Val Entity P / R / F1 | Val Numeric Cols F1 | Val `ITEM_DESCRIPTION` F1 | Val Row F1 (`2D`) | Val Spatial Occ F1 (Raw Grid) | Val Table Region IoU | `document_hybrid` | Val `extra / missed / boundary / wrong_field` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5337 | 0.1492 | 63.02% / 75.81% / 68.82% | 71.86% | 61.51% | 26.61% | 29.00% | 40.25% | 0.4608 | `2181 / 875 / 623 / 685` |
| 2 | 0.0860 | 0.1372 | 66.41% / **85.41%** / 74.72% | 75.70% | 73.32% | 33.06% | 33.05% | 41.26% | 0.5181 | `2300 / 492 / 314 / 566` |
| 3 | 0.0616 | 0.1099 | 72.06% / 84.78% / 77.90% | 78.34% | 77.18% | 36.75% | 34.46% | 41.02% | 0.5481 | `1771 / 652 / 217 / 416` |
| 4 | 0.0492 | 0.1115 | 73.68% / 82.04% / 77.64% | 78.84% | 76.20% | 32.78% | 35.37% | **42.13%** | 0.5348 | `1589 / 864 / 245 / 305` |
| 5 | 0.0405 | **0.1085** | 75.53% / 81.95% / 78.61% | 79.59% | 77.27% | 37.11% | 36.40% | 40.85% | 0.5564 | `1372 / 821 / 260 / 381` |
| 6 | 0.0340 | 0.1120 | 74.59% / 84.37% / **79.18%** | **80.31%** | 77.84% | 38.88% | **36.45%** | 40.77% | 0.5653 | `1487 / 645 / 256 / 431` |
| 7 | 0.0288 | 0.1140 | **75.67%** / 82.75% / 79.05% | 79.76% | 78.57% | 39.96% | 36.25% | 40.45% | 0.5681 | `1399 / 799 / 171 / 418` |
| 8 | 0.0251 | 0.1178 | 75.46% / 83.10% / 79.10% | 79.65% | **79.00%** | 39.37% | 36.34% | 40.76% | 0.5664 | `1421 / 775 / 153 / 442` |
| **9 (`best.pt`)** | **0.0228** | **0.1206** | **74.89% / 83.84% / 79.11%** | **79.69%** | **78.87%** | **40.10%** | **36.27%** | **40.76%** | **0.5689** | **`1505 / 743 / 153 / 412`** |
| 10 | 0.0214 | 0.1214 | 74.85% / 83.81% / 79.08% | 79.60% | 78.98% | 39.46% | 36.45% | 41.12% | 0.5669 | `1497 / 731 / 166 / 424` |

![Learning Curves](assets/layoutlmv3-base_2026-12-16/run_1_layoutlm_items_v1/learning_curves.png)

- **Key trajectory findings**:
  1. **Zero invalid BIO transitions across all 10 epochs**: `GroupedBIOCRF` enforced `0 / 362,835` validation invalid transitions per epoch (`invalid_bio_rate = 0.0000`).
  2. **Rapid cell BIO convergence by epoch 6, followed by mild confidence over-sharpening**: Validation `loss` reached its minimum at **epoch `5`** (`0.1085`) and `validation_entity_f1` peaked at **epoch `6`** (`79.18%`, `numeric_columns_entity_f1 = 80.31%`), holding a flat `79.05%–79.18%` plateau across epochs `6..10` while `validation_loss` crept upward to `0.1206` (epoch `9`) as `train_loss` fell from `0.0340` to `0.0228`.
  3. **Description boundary tightening drove late `document_hybrid` gains**: Validation `boundary` errors dropped by `40%` between epoch `6` (`256`) and epoch `9` (`153`), lifting `ITEM_DESCRIPTION` validation F1 from `77.84%` to `78.87%` and `bipartite_row_f1_2d` from `38.88%` to `40.10%` (`document_hybrid = 0.5689`).
  4. **Precision-recall imbalance on `ITEM_AMOUNT_GROSS`**: On validation at epoch `9`, `ITEM_AMOUNT_GROSS` had `82.32%` recall but only `66.73%` precision (`extra` spans remained high at `1,505` across all public columns vs `743` `missed`), indicating that unsupervised table columns (codes, units of measure, tax columns, and net-only rows) still trigger false-positive public cell emissions.

---

### 3. Held-Out Test Metrics (`n = 433` Documents, Epoch-9 `best.pt` + Validation Calibration)

- **Strict BIO Entity Micro (`output/test_metrics.json`, `n = 4,563` spans)**: Precision = `79.16%`, Recall = `82.91%`, **F1 = `80.99%`** (`+1.88 pp` above validation `79.11%`; `-2.01 pp` from `0.83` DoD target)
- **Strict BIO Entity Macro**: Precision = `79.83%`, Recall = `83.77%`, **F1 = `81.72%`**
- **Numeric Columns Macro Entity F1 (`ITEM_QUANTITY`, `ITEM_UNIT_PRICE_GROSS`, `ITEM_AMOUNT_GROSS`)**: **`83.53%`** (`-1.47 pp` from `0.85` DoD target)
- **Field-Word Micro / Macro F1 (`word_metrics`)**: `83.73%` (`P = 82.34%, R = 85.17%`) / `83.77%` (`bio_word_accuracy = 99.08%`)
- **Invalid BIO Transition Rate**: **`0.0000`** (`0` invalid transitions — passes `<= 0.001` DoD target)

#### Per-Entity Strict BIO & Word-Level Scores (`output/test_metrics.json`)

| Entity | Strict Precision | Strict Recall | Strict Entity F1 | DoD Target | Entity Support | Word Precision | Word Recall | Word F1 | Word Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ITEM_QUANTITY` | **87.46%** | **88.76%** | **88.11%** | `>= 85.0%` (numeric avg) | 1,014 | 88.00% | 88.77% | 88.38% | 1,024 |
| `ITEM_UNIT_PRICE_GROSS` | **81.44%** | **86.81%** | **84.04%** | `>= 85.0%` (numeric avg) | 910 | 81.65% | 85.16% | 83.37% | 930 |
| `ITEM_AMOUNT_GROSS` | 74.29% | 83.09% | **78.44%** | `>= 85.0%` (numeric avg) | 1,141 | 74.87% | 84.62% | 79.45% | 1,151 |
| `ITEM_DESCRIPTION` | 76.13% | 76.44% | **76.28%** | `>= 78.0%` | 1,498 | **83.28%** | **84.53%** | **83.90%** | 4,791 |
| **Numeric Columns Avg** | 81.07% | 86.22% | **83.53%** | `>= 85.0%` (`-1.47 pp`) | 3,065 | 81.50% | 86.18% | 83.73% | 3,105 |
| **micro avg** | **79.16%** | **82.91%** | **80.99%** | `>= 83.0%` (`-2.01 pp`) | **4,563** | **82.34%** | **85.17%** | **83.73%** | **7,896** |
| **macro avg** | **79.83%** | **83.77%** | **81.72%** | — | **4,563** | — | — | **83.77%** | **7,896** |
| **weighted avg** | **79.25%** | **82.91%** | **81.00%** | — | **4,563** | — | — | — | **7,896** |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-16/run_1_layoutlm_items_v1/entity_f1.png)

#### Document-Level Row, Spatial, & Table-Region Metrics (`n = 433` Held-Out Test Documents)

| Metric | Reported Value (`test_metrics.json`) | Contract-Corrected Diagnostic Value | DoD Target | Key Finding |
| --- | ---: | ---: | ---: | --- |
| `bipartite_row_f1_2d` (document macro) | **40.18%** | **49.50%** *(excl. `122` empty-public items; `empty==empty -> 1.0`)* / **57.82%** *(+ no unannotated extra-col penalty)* | `>= 73.00%` | Micro row F1 = `44.86%` (`853` exact row matches / `1,900` ref items, `1,903` predicted rows). `54` test docs have `0` public gold cells and currently score `0.0` even when `0` rows are predicted. |
| `spatial_occurrence_f1` (`IoU >= 0.5`) | **42.69%** *(raw padded table-grid boxes)* | **75.38%** *(snapped OCR-word-union gold boxes)* / **78.33%** *(predicted-box containment `IoA >= 0.5`)* | `>= 83.00%` | Raw DocILE `line_item_extractions` store full-column-width grid cells, whereas `--use-snapped-boxes` supervises tightly snapped glyph boxes (`IoU < 0.5` on `93.0%` of exact `ITEM_QUANTITY` tokens!). |
| `item_description_mean_anls` | **52.82%** *(all doc/row pairs incl. empty)* | **78.65%** *(assigned rows with reference description, `n = 1,294`)* | `>= 88.00%` | `LineItemRowEvaluator.evaluate` pushes `0.0` (`best_anls("", [""])`) on numeric-only rows and `0`-row docs. |
| `table_region_iou` | **46.43%** | — | Diagnostic | `44` test docs have `0` detected regions; `TableRegionDetector` clipped `88 / 4,742` predicted cells (`14` above `header_y`, `74` below `footer_y`). |
| `net_gross_column_swaps` | **`79`** (`1.67%` of `4,742` cells) | — | Close to `0` | Auxiliary `ITEM_UNIT_PRICE_NET` / `ITEM_AMOUNT_NET` supervision prevented gross/net swaps on `98.3%` of predicted cells. |
| `header_footer_bleed` | **`5`** (`0.11%` of `4,742` cells) | — | Close to `0` | Auxiliary `Head 2` `ITEM_HEADER_*` / `TABLE_FOOTER_*` supervision almost completely eliminated header/subtotal bleed. |

---

### 4. Cell BIO vs. 2D Row-Grouping & Evaluation-Contract Error Decomposition

> [!IMPORTANT]
> `diagnostics/document_fields.csv` and `diagnostics/test/document_fields.csv` are currently empty (`6 bytes`) because `DocumentJSONInspector._inspect_items` (`app/extraction/layoutlm/document_inspection.py:512`) returns `pd.DataFrame()`. Furthermore, `.agents/skills/results-analysis/scripts/summarize_run.py:600` raises `KeyError: 'occurrences'` on `--line-items-only` runs. All cell and row decompositions below were computed directly from `diagnostics/test/entity_errors.csv`, `diagnostics/test/word_predictions.csv`, and `diagnostics/test/document_predictions.jsonl`.

![Cell BIO and 2D Row Error Decomposition](assets/layoutlmv3-base_2026-12-16/run_1_layoutlm_items_v1/field_error_decomposition.png)

#### Layer A — Cell BIO Span Error Breakdown (`diagnostics/test/entity_errors.csv`, `1,776` Total Errors)

| Entity | Gold Support | Exact Span Matches | `extra` (False Positives) | `missed` (False Negatives) | `boundary` (Token Drift) | `wrong_field` (Same-Head Swap) | Snapped-Word Spatial Recall (`IoU >= 0.5`) | Raw Grid-Box Spatial Recall (`IoU >= 0.5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ITEM_QUANTITY` | 1,014 | **900 (88.8%)** | 120 | 105 | 10 | 8 | **89.64%** (`900 / 1,004`) | 6.97% (`70 / 1,004`) |
| `ITEM_UNIT_PRICE_GROSS` | 910 | **790 (86.8%)** | 156 | 99 | 3 | 42 | **86.37%** (`786 / 910`) | 37.03% (`337 / 910`) |
| `ITEM_AMOUNT_GROSS` | 1,141 | **948 (83.1%)** | **283** | 147 | 49 | 42 | **83.00%** (`947 / 1,141`) | 32.16% (`367 / 1,141`) |
| `ITEM_DESCRIPTION` | 1,498 | **1,145 (76.4%)** | **244** | **240** | **228** | **0** | **77.27%** (`1,064 / 1,377`) | 40.60% (`559 / 1,377`) |
| **Total** | **4,563** | **3,783 (82.9%)** | **803** | **591** | **290** | **92** | — | — |

- **Three concrete cell BIO takeaways**:
  1. **`ITEM_DESCRIPTION` word F1 is `83.90%`, vs strict span F1 `76.28%` (`-7.62 pp` boundary gap)**: `228 / 290` (`78.6%`) of all `boundary` errors occur on `ITEM_DESCRIPTION`, where adjacent unsupervised `line_item_code` / `line_item_units_of_measure` tokens or line-wrap breaks shift `B/I-ITEM_DESCRIPTION` by 1–2 tokens (for example, `02074e661462419cb309bd7e` predicting `'HOST EVENTS AND EXPERIENCES SPONSORSHIP'` vs gold `'HOST EVENTS AND EXPERIENCES'`, and `01cfcdac81ae44e8a06440ad` predicting item code `'210'` as `ITEM_DESCRIPTION`).
  2. **`extra` false positives (`803`) outnumber `missed` spans (`591`) by `+35.9%`**: `ITEM_AMOUNT_GROSS` (`283` `extra`, precision `74.29%`) and `ITEM_UNIT_PRICE_GROSS` (`156` `extra`) over-fire on unsupervised tax/discount/net-only table columns and secondary summary blocks (for example, `01628ff7c56f4b1995c3048e` predicting extra `ITEM_DESCRIPTION` spans `'P.0. BOX 198261'` and `'ATLANTA, GA 30384-8261'` in a remittance block below the main table).
  3. **Same-head numeric column swaps are concentrated in `UNIT_PRICE_GROSS <-> AMOUNT_GROSS`**: Out of `92` `wrong_field` errors, `84` are symmetrical swaps between `ITEM_UNIT_PRICE_GROSS` (`42`) and `ITEM_AMOUNT_GROSS` (`42`) on single-price-column or quantity-1 tables (`$7.50`, `$12.50`, `8,563.24`, `278,502.50`), while only `8` involve `ITEM_QUANTITY`.

#### Layer B — Why `spatial_occurrence_f1` Reported `42.69%` Despite `80.99%` Strict BIO F1

- **Proof from pixel coordinates (`diagnostics/test/document_predictions.jsonl`)**:
  - Document `01628ff7c56f4b1995c3048e`: `total_price = '0.00'` has snapped OCR word box `[740, 300, 766, 306]` (`area = 156`), 100% contained inside the raw DocILE table-cell rectangle `[706.45, 296.06, 773.39, 307.05]` (`area = 736`), giving **`IoU = 0.212 < 0.50`** (`missed_cells += 1` despite exact text and location match). On the same page, `description = 'Agency Commission'` (`[108, 319, 226, 328]`) inside wide column cell `[106.45, 315.45, 291.94, 325.79]` yields **`IoU = 0.368 < 0.50`**.
  - Document `009bdcdec5c04cd3b2e31555`: exact `unit_price = '$9.20'` (`[672, 616, 713, 626]` vs `[657.26, 612.38, 712.90, 627.86]`) yields **`IoU = 0.474 < 0.50`**, and `'$11.50'` yields **`IoU = 0.492 < 0.50`**.
- Because an extractive token classifier over snapped OCR words (`ExtractOCRWords(use_snapped_boxes=True)`) can only emit the union of snapped word boxes, `LineItemRowEvaluator.spatial_f1` and `error_decomposition` (`app/extraction/line_item_evaluation.py:127-166, 204-271`) currently inflate `missed_cells` to `3,099` (`5.2x` the true `591` BIO `missed` spans!). Against snapped OCR-word-union reference boxes, `spatial_occurrence_f1` is **`75.38%`**.

#### Layer C — Complete Decomposition of All `1,900` Held-Out Test Reference Items (`2,662` Validation Reference Items)

| Row Outcome Category | Test Rows (`n = 1,900`) | Test Share | Val Epoch-9 Rows (`n = 2,662`) | Val Share | Primary Layer |
| --- | ---: | ---: | ---: | ---: | --- |
| **Exact 2D Row Match (`complete == True`)** | **853** | **44.89%** | **1,135** | **42.64%** | Matched |
| **Missing Numeric Cell in Row** *(incl. cells dropped at `0.35..0.49` by `conf=0.50`)* | **171** | **9.00%** | **356** | **13.37%** | Calibration (`0.50`) + Cell BIO FN |
| **Description Missing or Wrong (`ANLS <= 0.25`, numerics exact)** | **152** | **8.00%** | **224** | **8.41%** | Cell BIO FN / Row Split |
| **Wrapped Description Split or Boundary Drift (`0.25 < ANLS < 0.85`, numerics exact)** | **148** | **7.79%** | **160** | **6.01%** | 2D Row Clustering + BIO Boundary |
| **Extra Unannotated Column Penalty** *(all gold cells exact, extra column predicted)* | **130** | **6.84%** | **389** | **14.61%** | Extra FP (`NET/CODE`) + Strict Contract |
| **Empty Public-Field Reference Row** *(net/code-only gold row: `required == 0`)* | **122** | **6.42%** | **17** | **0.64%** | Evaluator Contract Bug (`0.0` ceiling) |
| **Wrong or Swapped Numeric Cell (`unit_price <-> total_price` / `net`)** | **105** | **5.53%** | **75** | **2.82%** | Head-1 Column Disambiguation |
| **Multi-Cell or Cross-Row Misalignment** | **88** | **4.63%** | **137** | **5.15%** | 2D Row Clustering + Cell BIO |
| **No Predicted Rows Above Confidence / Region Bounds** | **68** | **3.58%** | **17** | **0.64%** | Calibration (`0.50`) + Region Detector |
| **Unassigned Row Count Mismatch (Merged or Split Rows)** | **63** | **3.32%** | **152** | **5.71%** | 2D Row Clustering |

- **Oracle `LineItemRowClusterer` audit (`84.88%` on validation `2,245 / 2,645`; `84.76%` on test `1,507 / 1,778` non-empty public rows)**:
  - Even with `100%` ground-truth cell boxes and `source_values`, `LineItemRowClusterer` loses **`400` validation rows** (`15.1%` ceiling loss before any model error):
    1. **`264 / 400` (`66.0%`) merged fewer rows (`same-column vertical collision`)**: `LineItemRowClusterer.cluster` (`app/extraction/layoutlm/line_items.py:167-185, 214-219`) merges two tightly spaced rows whenever vertical overlap `>= 0.4` or `|center_y - band[0]_center_y| <= 0.75 * word_height` **without checking whether the band already has a cell of the same column label**, then overwrites duplicate columns via `max(selected, key=_numeric_score)` and concatenates two rows' descriptions (for example, `085507cff07e4c30948f382d` merging `'Agilent Technologies'` and `'Nexxlink Technologies'` into one row).
    2. **`116 / 400` (`29.0%`) split more rows (`page skew / 2-line sub-row numeric layout`)**: On tilted scans or staggered 2-line rows (`075686bfdbaf4acfb80ade1c` splitting `26` gold rows into `52` partial rows -> `0 / 26` matches; `03607f9078b649b7afea93a2` splitting `1` row into `3` single-cell rows `[{'unit_price': '44.00'}, {'quantity': '1'}, {'total_price': '$44.00'}]`), comparing every rightmost cell only against `band[0]` (`x`-distant leftmost anchor) splits complementary columns of one row into separate bands.
    3. **Wrapped description detachment (`> 2 * word_height`) & mid-loop `bands.append([span])`**: Document `00a5c8697856473393f3f9e2` splits `'WAREHOUSE\n116th STREET FESTIVAL'` into `'116th STREET FESTIVAL'` (`IoU = 0.305`) plus a separate description-only row; mutating `bands.append([span])` inside the description loop (`line_items.py:203`) allows subsequent wrapped lines to attach to detached orphan description bands instead of the numeric row anchor.
  - **`TableRegionDetector` multi-table clipping (`88` test cells clipped)**: On multi-table pages such as `2e3c61fb2b5a4191bf430e33`, selecting only one primary header cluster at `header_y = 663` discarded valid upper-table `items.unit_price` and `items.quantity` cells at `y = 395..423`.
  - **Calibration threshold over-pruning (`min_selection_confidence = 0.50`)**: Because `LayoutLMValidationCalibrator` (`app/extraction/layoutlm/calibration.py:123-126`) optimized `0.50 * spatial_occurrence_f1 + 0.50 * bipartite_row_f1_2d` using raw unsnapped grid-box `spatial_occurrence_f1`, higher thresholds (`0.50`) trimmed low-IoU cell predictions to shrink the F1 denominator, dropping valid `0.35–0.49` cells (`016985e27277483dbc599e9b` dropping `unit_price = '$10.00 USD'`) and zeroing entire row tuples.

---

### 5. Definition of Done Scorecard (`docs/definitions_of_done.md` — `LayoutLMv3 — Line Items`)

| Gate (`docs/definitions_of_done.md:126-135`) | Target | `layoutlm_items_v1` Test Result | Status | Primary Blocker |
| --- | ---: | ---: | :---: | --- |
| `use_xy_cut == False` (`window_stride == 128`) | `False` (`128`) | `False` (`128`) | **PASS** | *(Fix `config.json` `"reading_order"` serialization metadata)* |
| `invalid_bio_rate` | `<= 0.001` | **`0.0000`** | **PASS** | — |
| `numeric_columns_entity_f1` | `>= 0.85` | **`0.8353`** (`83.53%`) | **NEAR (`-1.47 pp`)** | `ITEM_AMOUNT_GROSS` precision `74.29%` (`283` `extra` FPs + `42` unit/amount swaps) |
| `item_description_f1` | `>= 0.78` | **`0.7628`** (`76.28%`, word F1 `83.90%`) | **NEAR (`-1.72 pp`)** | `228` `boundary` errors + `244` `extra` FPs on unsupervised `code`/`uom` tokens |
| `test_entity_f1` | `>= 0.83` | **`0.8099`** (`80.99%`, macro `81.72%`) | **NEAR (`-2.01 pp`)** | `extra = 803` false positives across `AMOUNT_GROSS` and `DESCRIPTION` |
| `spatial_occurrence_f1` | `>= 0.83` | `0.4269` *(raw grid)* / **`0.7538`** *(snapped words)* | **FAIL** | Unsnapped table-grid gold boxes vs snapped OCR word boxes (`-32.7 pp` contract gap) + `conf=0.50` |
| `item_description_mean_anls` | `>= 0.88` | `0.5282` *(all rows)* / **`0.7865`** *(rows w/ desc)* | **FAIL** | `best_anls("", [""]) == 0.0` on non-description docs (`-25.8 pp` bug) + wrapped-line splits |
| `bipartite_row_f1_2d` | `>= 0.73` | `0.4018` *(raw)* / **`0.4950`** *(non-empty contract)* | **FAIL** | Empty-public-row `0.0` bug (`-9.3 pp`), same-col merge/skew split in `LineItemRowClusterer`, `conf=0.50`, `extra` FPs |
| `test_entity_f1 - bert_items_test_entity_f1` | `>= 0.05` | Pending `BERT — Line Items` run | **PENDING** | Run `BERT — Line Items` (`--line-items-only --no-xy-cut`) on identical `4,890`-doc split |

---

### 6. Root Causes & Prioritized Next Actions

1. **Fix evaluation contracts and diagnostic exports first (zero retraining required)**:
   - Align `LineItemRowEvaluator.spatial_f1` and `error_decomposition` (`app/extraction/line_item_evaluation.py`) with **snapped OCR-word-union reference boxes** (preserving raw grid-box IoU as a secondary diagnostic), filter out empty-public-field reference items (`required == 0`) while scoring `predicted == [] and gold == []` as `1.0`, and compute `item_description_mean_anls` strictly over rows where a reference or predicted description is present.
   - Populate `document_fields.csv` (row/cell diagnostic table) in `DocumentJSONInspector._inspect_items` (`app/extraction/layoutlm/document_inspection.py`) and add `--line-items-only` report formatting to `.agents/skills/results-analysis/scripts/summarize_run.py`.
2. **Fix 2D row clustering, multi-table region bounds, and validation calibration offline on `layoutlm_items_v1/output/best.pt` (tune strictly on `validation`)**:
   - Enforce **column-uniqueness / non-stacking constraints** in `LineItemRowClusterer.cluster` so two vertically adjacent rows with the same numeric column never merge into one band (`264 / 400` validation oracle losses).
   - Use **nearest-in-`x` chain vertical overlap + complementary-column sub-row merging** to prevent tilted scans and staggered 2-line sub-rows (`075686bfdbaf4acfb80ade1c`, `03607f9078b649b7afea93a2`) from splitting into singleton numeric rows (`116 / 400` validation oracle losses).
   - Separate numeric-anchor band construction from wrapped-description attachment (never calling `bands.append` mid-loop while matching against numeric anchors) and break multi-row `I-ITEM_DESCRIPTION` runs across large vertical row gaps or numeric-anchor boundaries.
   - Support multi-table regions per page (or never clip high-confidence `>= 0.50` `ITEM_*` cells outside single-header bounds) in `TableRegionDetector.detect`, and recalibrate `o_bias` + `min_selection_confidence` (`0.25..0.45`) against the corrected validation row/spatial objective.
3. **Train `layoutlm_items_v2` (+ `BERT — Line Items` baseline) to close the remaining `+1.5..2.0 pp` cell BIO gap**:
   - Inject auxiliary DocILE line-item distractor labels (`items.code -> ITEM_CODE`, `items.units_of_measure -> ITEM_UOM`, `items.tax -> ITEM_TAX`, `items.tax_rate -> ITEM_TAX_RATE`, plus corresponding `line_item_headers.*`) so SKU codes, units of measure, and tax columns stop firing as `extra` `ITEM_DESCRIPTION` (`244`) and `ITEM_AMOUNT_GROSS` (`283`) false positives.
   - Use column-header `x`-alignment features / post-scoring between `ITEM_HEADER_UNIT_PRICE_GROSS` and `ITEM_HEADER_AMOUNT_GROSS` to eliminate the `84` symmetrical `UNIT_PRICE_GROSS <-> AMOUNT_GROSS` swaps, cool `learning_rate` from `1.5e-05` to `1.2e-05` (with slightly firmer `O` weights `(0.65, 0.65, 0.60)`) to prevent post-epoch-5 `val_loss` drift, and record actual Parquet `reading_order` (`no-xy-cut` vs `xy-cut-v2`) in `output/config.json`.
