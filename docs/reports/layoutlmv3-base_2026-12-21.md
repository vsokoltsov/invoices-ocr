# layoutlmv3-base — Training Analysis (2026-12-21)

## Run 1: `items-v6.KfUTPL`

- **Execution script**: `infra/scripts/layoutlm/verify_items_v6.sh` (`evaluate layoutlm --items-v6-raw`)
- **Published ClearML source model**: `layoutlmv3-items-best` (`model-id = 58385186c719468cadc5f5e13386e996`)
- **Downloaded checkpoint SHA-256 (`model/best.pt`)**: `cf86c7a222564fa5efbaeb0469714caff66be1666278d39fb9228cd459506d37` (byte-identical to `layoutlm_items_v3_20261218_120411/output/best.pt`, epoch `10`, `min_selection_confidence = 0.40`, `o_bias = [0.0, 0.0, 0.0]`)
- **Split manifest**: `test = 433`, `train = 4,007`, `val = 450` (`4,890` accepted documents; `790` rejected documents in `items_rejected.csv`: `723` `train`, `36` `val`, `31` `test`)
- **Vendor overlap**: `train_val_vendor_overlap = 0.00` (`0` shared vendor keys between `train` and internal `val`); official DocILE `val` used as held-out `test` shares `109` vendor keys with `train`
- **Identical split membership vs `layoutlm_items_v3_20261218_120411` and `layoutlm_items_v3_20261217_193902`**: `True`
- **Reading order & windowing**: `use_xy_cut = False` (`reading_order = "no-xy-cut"`), `max_length_tokens = 512`, `window_stride = 128`, `random_seed = 42`, `reference_leakage_in_inference = 0`
- **Test metric contract**: `ocr_word_field_window_strict_iob2_v1` (prediction contract `version = 3`)
- **Test strict entity**: P=`79.17%` R=`83.13%` F1=`81.10%` (`invalid_bio_rate = 0.0000`)
- **Delta vs `layoutlm_items_v3_20261218_120411`**: strict entity F1 `+0.00%` (`81.10%` -> `81.10%`, bit-for-bit identical across all `433` held-out test documents)
- **Delta vs declared control `layoutlm_items_v3_20261217_193902`**: strict entity F1 `-0.64 pp` (`81.74%` -> `81.10%`)
- **Repeated test exposure disclosure**: The `433`-document held-out `test` split has been evaluated across `v1`, `v2`, `v3` (Dec 17), the Dec 18 repeat, the Dec 19 evaluation, and `items-v6.KfUTPL` (where `evaluate layoutlm` still ran `test` after `trial.json` rejected `--omit-confirmed-net-amount` on validation). No decision in this report or the next plan selects parameters from `test`.

### Checkpoint Provenance and Resolution of the Dec 19 Confidence Drift

1. **ClearML registry mismatch against declared control**: Prior reports (`2026-12-18`, `2026-12-19`) and plans (`layoutlm-items-v5.md`, `layoutlm-items-v6.md`) designated the Dec 17 run (`layoutlm_items_v3_20261217_193902`, SHA-256 `f964f8dbcf9e...`, `test_entity_f1 = 81.74%`, `item_description_f1 = 78.96%`) as the frozen control and treated Dec 18 (`layoutlm_items_v3_20261218_120411`, SHA-256 `cf86c7a22256...`, `test_entity_f1 = 81.10%`, `item_description_f1 = 76.22%`) as a non-selected repeat. However, ClearML model `layoutlmv3-items-best` (`58385186c719468cadc5f5e13386e996`) still points to the Dec 18 repeat weights.
2. **Exact Dec 18 reproduction explains Dec 19 drift**: In `2026-12-19`, re-evaluating Dec 18 shifted `204,610` word confidence values and reduced complete test rows from `929` to `928`. That shift came from `infra/scripts/layoutlm/evaluate_items.sh` passing `--calibrate-validation` during evaluation. Because `verify_items_v6.sh` (`--items-v6-raw`) forbids `--calibrate-validation` and preserves the checkpoint's stored `min_selection_confidence = 0.40` and `o_bias = [0.0, 0.0, 0.0]`, `items-v6.KfUTPL` reproduced `layoutlm_items_v3_20261218_120411/output/test_metrics.json` to exact bit-for-bit equality.

### Fresh Validation Audit and Policy Comparison (`output/validation/`, `n = 450`, Epoch `10`)

- **OCR input parity (`validation-inputs.json`)**: `status = "match"` across `450 / 450` accepted validation documents and `120,945 / 120,945` Head-0 words and bounding boxes (`word_mismatches = []`, `document_mismatches = []`).
- **Fresh validation BIO and document scores at stored `cutoff = 0.40`**:
  - Strict entity F1: `79.02%` (`P = 75.11%`, `R = 83.36%`, `invalid_bio_transitions = 0`).
  - Per-group entity F1: `numeric_columns_entity_f1 = 79.61%`, `item_description_f1 = 78.68%`.
  - Window entity error counts: `extra = 1,481`, `missed = 777`, `wrong_field = 401`, `boundary = 153` (`1.91x` as many false-positive `extra` spans as `missed` spans).
  - Document line-item scores: `bipartite_row_f1_2d = 46.32%` (`0.463186`), `spatial_occurrence_f1 = 74.93%`, `item_description_mean_anls = 72.44%`.

| Validation Trial | Control -> Candidate (`cutoff = 0.40`) | Complete / Predicted / Reference Rows | Mean Row F1 Delta (`95% CI`) | Docs Improved / Declined | Gate Decision |
| --- | --- | ---: | ---: | ---: | :---: |
| `preserve.json` | `split` -> `preserve_single_anchor_descriptions` | `1,126 / 2,670 / 2,645` -> `1,169 / 2,664 / 2,645` (`+43`) | `+2.57 pp` (`[+1.39, +3.92] pp`) | `20 / 0` | **APPROVED** |
| `trial.json` | `preserve` -> `preserve + omit_confirmed_net_amount` | `1,169 / 2,664 / 2,645` -> `1,169 / 2,664 / 2,645` (`+0`) | `+0.00 pp` (`[+0.00, +0.00] pp`) | `0 / 0` | **REJECTED** (`row_gain`, `no_op`) |

**Why `--omit-confirmed-net-amount` was a strict `no_op` (`0 / 1,908` candidate amounts)**: `LineItemRowClusterer._select_numeric` requires `ITEM_HEADER_AMOUNT_NET` alignment above the cell, overlapping `ITEM_AMOUNT_NET >= 0.30`, **and** `"amount_gross" not in region["columns"]`. On net-only invoices, printed column headers use unmarked surface labels (`"Amount"`, `"Total"`), so Head 2 predicts `ITEM_HEADER_AMOUNT_GROSS` on `92.7%` of net-only amount cells. Requiring zero gross header predictions on the table reduced matches across all `1,908` validation `items.total_price` candidates (`228` in `extra_only` rows and `927` in `complete` rows) to `0`.

### Per-Entity Strict BIO Scores (`test_metrics.json`, `n = 433`)

| Entity | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ITEM_AMOUNT_GROSS | 74.79% | 84.49% | 79.34% | 1141 |
| ITEM_DESCRIPTION | 76.27% | 76.17% | 76.22% | 1498 |
| ITEM_QUANTITY | 87.69% | 89.25% | 88.47% | 1014 |
| ITEM_UNIT_PRICE_GROSS | 80.39% | 86.04% | 83.12% | 910 |
| micro avg | 79.17% | 83.13% | 81.10% | 4563 |
| macro avg | 79.79% | 83.99% | 81.79% | 4563 |
| weighted avg | 79.26% | 83.13% | 81.10% | 4563 |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-21/run_1_items-v6.kfutpl/entity_f1.png)

### Line-Item Summary (Held-Out Test, Epoch `10`, `n = 433`)

- Documents — `433`
- Mean document row F1 (`bipartite_row_f1_2d`) — `50.83%` (`174 / 433` documents achieved `100%` row F1)
- Spatial occurrence F1 (snapped OCR word union, `IoU >= 0.5`) — `74.25%`
- Description mean ANLS — `75.08%`
- Mean table region IoU — `47.71%`
- Matched / predicted / reference rows — `929 / 1,811 / 1,778`

| Error measure | Count |
| --- | ---: |
| Missed cells | 718 |
| Net gross column swaps | 262 |
| Header footer bleed | 4 |
| Row grouping errors | 242 |

Error counts can overlap.

![Line-item error counts](assets/layoutlmv3-base_2026-12-21/run_1_items-v6.kfutpl/line_item_errors.png)

### Cohort and Three-Layer Error Decomposition

#### 1. Document Cohorts (Validation `n = 450` and Held-Out Test `n = 433`)

| Cohort | Validation Docs | Val Mean Row F1 | Val Macro Row Deficit | Test Docs | Test Complete / Pred / Ref Rows | Test Mean Row F1 | Test Spatial F1 | Test Macro Row Deficit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0_public_rows` (no public gold row values) | 50 (`11.1%`) | 70.00% | `-3.33 pp` | 54 (`12.5%`) | `0 / 61 / 0` (`16` FP docs) | 70.37% | 68.52% | `-3.70 pp` |
| `net_only` (net item annotations, zero gross) | 71 (`15.8%`) | 20.89% | `-12.48 pp` | 51 (`11.8%`) | `48 / 226 / 220` | 32.55% | 57.68% | `-7.94 pp` |
| `gross_or_mixed` (gross item prices present) | 329 (`73.1%`) | 48.21% | `-37.87 pp` | 328 (`75.8%`) | `881 / 1,524 / 1,558` | 50.45% | 77.77% | `-37.53 pp` |
| **All documents** | **450 (`100%`)** | **46.32%** | **`-53.68 pp`** | **433 (`100%`)** | **`929 / 1,811 / 1,778`** | **50.83%** | **74.25%** | **`-49.17 pp`** |

- **Per-field snapped micro spatial F1 on held-out test**: `items.quantity = 88.90%`, `items.unit_price = 84.10%`, `items.total_price = 80.02%`, and `items.description = 73.17%` (`87` multi-word or wrapped description spans fail at `0.30 <= IoU < 0.50` due to BIO boundary truncation or merging).
- **Oracle cell ceiling through current `LineItemRowClusterer`**: Feeding gold public cells into the unmodified `v3` `TableRegionDetector` + `LineItemRowClusterer(preserve_single_anchor_descriptions=True)` reaches **`89.54%` document macro row F1 on validation** (`+16.54 pp` above the `73.00%` DoD threshold). Conversely, an **oracle** net/gross column filter on the saved predictions lifts test row F1 by only `+2.18 pp` (`51.04% -> 53.22%`). Therefore, `43.22 pp` of the validation row F1 deficit originates in **upstream cell BIO extraction**, not 2D `y`-band row clustering.

#### 2. Three-Layer Breakdown of Unmatched Test Row Field Values (`918` Unmatched Reference Values)

| Public Field | Layer 1: Cell Extraction Miss (Model BIO + Frozen OCR) | Layer 2: Row Clustering / Column Pairing | Layer 3: Decimal Parser / Unparseable Reference | Total Unmatched Values |
| --- | ---: | ---: | ---: | ---: |
| `items.description` | 337 (`70.9%`) | 138 (`29.1%`) | 0 (`0.0%`) | 475 |
| `items.quantity` | 44 (`50.6%`) | 43 (`49.4%`) | 0 (`0.0%`) | 87 |
| `items.unit_price` | 96 (`73.3%`) | 30 (`22.9%`) | 5 (`3.8%`) | 131 |
| `items.total_price` | 157 (`69.8%`) | 29 (`12.9%`) | 39 (`17.3%`) | 225 |
| **Total** | **634 (`69.1%`)** | **240 (`26.1%`)** | **44 (`4.8%`)** | **918** |

*(Within Layer 1, `148` values have frozen DocILE OCR characters that differ from `reference_json` beyond exact numeric/ANLS thresholds, leaving `486` recoverable model BIO misses. Within Layer 3, `21 / 44` unparseable numeric references are valid accounting trailing-minus values such as `"1,269.12-"` on invoice `516f2d61ea404b30a9192a72`.)*

![Unmatched Reference Row Values by Failure Layer](assets/layoutlmv3-base_2026-12-21/run_1_items-v6.kfutpl/field_error_decomposition.png)

### Root Causes and Critique of Prior Reports (`12-17..12-19`) and Plans (`v4..v6`)

1. **Premature weight freeze from a misapplied plateau rule**:
   - `docs/definitions_of_done.md` stops architectural tuning only when **two consecutive architectural runs** change `test_entity_f1` by `< 0.010`. Across architectural runs, `v1 -> v2` regressed (`80.99% -> 79.14%`, `-1.85 pp`) when noisy `ITEM_CODE` / `ITEM_UOM` were placed on Head 0, and `v2 -> v3` gained **`+2.60 pp`** (`79.14% -> 81.74%`, well above `+1.00 pp`). Reports `12-18` and `12-19` compared same-architecture `v3` repeats/replays against `v3` (`delta = -0.64 pp`, `-0.01 pp`) and misclassified a self-comparison as an architectural plateau.
   - Freezing BIO weights made 5 of 6 open DoD gates (`test_entity_f1 >= 83%`, `numeric_columns_entity_f1 >= 85%`, `item_description_f1 >= 78%` on Dec 18, `spatial_occurrence_f1 >= 83%`, and `bipartite_row_f1_2d >= 73%`) unreachable because `69.1%` of failed row values are never extracted as candidate cells.
2. **One-sided positive `o_bias` search grid in `LayoutLMValidationCalibrator` (`app/extraction/layoutlm/calibration.py:73-75`)**:
   - `GroupedBIOCRF.decode` (`app/extraction/layoutlm/crf.py:353`) computes `packed_emissions[..., 0] -= active_o_bias[head_index]`. Positive `o_bias` **lowers** `"O"` scores (raising recall and false positives), whereas line items suffer from severe **excess false positives** (`val P = 75.11%` vs `R = 83.36%`, `1,481 extra` vs `777 missed`; `ITEM_AMOUNT_GROSS test P = 74.79%` vs `R = 84.49%`). Because `calibration.py` only tests non-negative values `[0.00..0.40]`, every run defaulted to `o_bias = [0.0, 0.0, 0.0]` instead of testing precision-raising **negative** `o_bias` (`< 0.0`).
3. **Head-1 Gross vs. Net confusion without `subtotal.tax` (`TABLE_FOOTER_TAX`) or cross-page footer context**:
   - On validation, **`55.0%` (`44 / 80`)** of missed `B-ITEM_UNIT_PRICE_GROSS` words were predicted by Head 1 as `ITEM_UNIT_PRICE_NET >= 0.50`, and **`39.6%` (`89 / 225`)** of missed `B-ITEM_AMOUNT_GROSS` words were predicted as `ITEM_AMOUNT_NET >= 0.50`. Conversely, **`39.4%` (`191 / 485`)** of false-positive `B-ITEM_AMOUNT_GROSS` words lie inside gold `amount_net / unit_price_net / tax` boxes.
   - `AUXILIARY_TABLE_BOUNDARY_FIELDS` (`app/extraction/enums.py:75-84`) supervises `subtotal.total` (`TABLE_FOOTER_TOTAL`) and `other_fields.amount_total_net` (`TABLE_FOOTER_NET`) on Head 2, but omits **`subtotal.tax` (`TABLE_FOOTER_TAX`)** — the strongest invoice-level discriminator (`11.5x` enrichment) between net-only+tax tables and gross tables — and `DocumentJSONInspector.predict_item_rows` does not propagate final-page footer/tax indicators back to Page-1 rows on multi-page invoices.
4. **Severe training-set attrition (`723` rejected training invoices = `15.3%` of official `train`)**:
   - `ValidateMatches` (`app/extraction/layoutlm/preprocess.py:278-312`) discards an entire multi-row training invoice whenever a single narrow `ITEM_QUANTITY` (`2,367` mentions) or `ITEM_AMOUNT_GROSS` (`1,060` mentions) box has `< 0.50` word-area coverage or `1.0005` coordinate rounding overshoot, throwing away `15.3%` of training tables.
5. **Accounting-negative parser defect in `LineItemRowEvaluator` (`app/extraction/line_item_evaluation.py:14-34`)**:
   - `_decimal("1,269.12-")` returns `None` (`21 / 44` unparseable test numeric references, causing `8` verbatim-extracted rows on credit invoice `516f2d61ea404b30a9192a72` to score `0%`), and `re.sub(r"[^0-9,.-]", "", "(1,269.12)")` strips parentheses and flips negative accounting amounts to positive `+1269.12`.

### Planning Handoff (`improvement-plan` Input)

- **Track**: `layoutlm` / `line_items`
- **Plateau vs baseline (`< +0.010` test entity F1)**: `None` (`unverified_architectural_pair`; `items-v6.KfUTPL` re-evaluated Dec 18 weights without retraining, and the last true architectural step `v2 -> v3` gained `+0.0260 >= +0.010`)
- **Structured handoff artifact**: [analysis_handoff.json](assets/layoutlmv3-base_2026-12-21/run_1_items-v6.kfutpl/analysis_handoff.json)

| DoD Gate | Actual (`items-v6` / Dec 18) | Declared Control (Dec 17 `v3`) | Target | Remaining Deficit (vs Dec 18 / vs Dec 17) | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `bipartite_row_f1_2d` | `0.5083` | `0.5160` *(with `preserve=True`)* | `>= 0.7300` | `0.2217` / `0.2140` | **OPEN** |
| `item_description_mean_anls` | `0.7508` | `0.7750` *(with `preserve=True`)* | `>= 0.8800` | `0.1292` / `0.1050` | **OPEN** |
| `spatial_occurrence_f1` | `0.7425` | `0.7418` | `>= 0.8300` | `0.0875` / `0.0882` | **OPEN** |
| `test_entity_f1` | `0.8110` | `0.8174` | `>= 0.8300` | `0.0190` / `0.0126` | **OPEN** |
| `item_description_f1` | `0.7622` | **`0.7896`** | `>= 0.7800` | `0.0178` / **`0.0000 (PASS)`** | **OPEN on ClearML model** |
| `numeric_columns_entity_f1` | `0.8364` | `0.8391` | `>= 0.8500` | `0.0136` / `0.0109` | **OPEN** |
| `invalid_bio_rate` | **`0.0000`** *(verified in `test_metrics.json`)* | **`0.0000`** | `<= 0.0010` | `0.0000` | **PASS** *(unparsed in handoff)* |
| `use_official_split` | **`True`** (`random_seed = 42`) | **`True`** | `== True` | `0` | **PASS** *(verified in CLI/manifest)* |
| `train_val_vendor_overlap` | **`0.00`** (`0` shared keys; `109` train-test) | **`0.00`** | `== 0.00` | `0.00` | **PASS** *(verified on `raw.parquet`)* |
| `reference_leakage_in_inference` | **`0`** | **`0`** | `== 0` | `0` | **PASS** *(verified in code)* |
| `use_xy_cut` / `window_stride` | **`False` / `128`** | **`False` / `128`** | `False` / `128` | `0` | **PASS** *(verified in `items.parquet`)* |
| `max_tuning_iterations_after_plateau` | **`0` post-plateau runs** (`v2 -> v3` `+2.60 pp`) | **`0`** | `<= 1` | `1` architectural budget remaining | **PASS** |
| `test_entity_f1 - bert_items_test_entity_f1` | — | — | `>= 0.0500` | — | **UNMEASURED** *(external `BERT` track)* |

### Prioritized Actions

1. **Validation calibration fix & checkpoint governance (zero retraining)**: Expand `LayoutLMValidationCalibrator` to search bidirectional `o_bias` (`-0.40..+0.40`) with a validation document-hybrid guard (`0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d`), block automatic `test` runs when validation trials reject (`--skip-test-on-validation-reject`), decouple `evaluate_items.sh` from default `--calibrate-validation`, and evaluate Dec 17 (`f964f8dbcf9e`) vs. Dec 18 (`cf86c7a22256`) on validation so the superior checkpoint is promoted to ClearML.
2. **One targeted `LayoutLMv3` Line-Items `v4` architectural run**: Add `"subtotal.tax": "TABLE_FOOTER_TAX"` to `AUXILIARY_TABLE_BOUNDARY_FIELDS` (`Head 2`, keeping `4,007 / 450 / 433` split membership `100%` identical by default and cross-compatible in `ModelPreparation.load`), propagate document-level `TABLE_FOOTER_*` summary evidence across pages in `DocumentJSONInspector.predict_item_rows` / `LineItemRowClusterer`, and provide an opt-in `--recover-partial-train` flag to recover vendor-disjoint partial-supervision training documents while freezing `val = 450` and `test = 433`.
3. **Versioned accounting-negative diagnostic**: Keep primary `bipartite_row_f1_2d` frozen (`v1`) for historical comparability and emit `bipartite_row_f1_2d_accounting_v2` (supporting trailing minus `1,269.12-` and parenthesized negatives `(1,269.12)`) so the `44` parser-ceiling test values are cleanly separated before benchmarking `mT5 — Line Items`.

---

## Run 2: `layoutlm_items_v4_20261221_115859`

- **Execution mode & ClearML publication**: `EXECUTION_MODE=pipeline RECOVER_PARTIAL_TRAIN=0 bash infra/scripts/layoutlm/train_items.sh` (ClearML pipeline controller `b027d3db0ee44c60a879155f7dba7e02`, publication task `a51babdfdba14df5956fbf30ace1e507`)
- **Configuration**: `model_name=microsoft/layoutlmv3-base`, `classifier_mode=grouped` (`21` entities / `43` BIO labels with `subtotal.tax -> TABLE_FOOTER_TAX` on `Head 2`), `num_epoch=10`, `batch_size=16`, `learning_rate=1.5e-05`, `classifier_lr_multiplier=2.5`, `background_weight=None` (implicit `(0.60, 0.60, 0.60)` per head in `LayoutLMTraining`), `window_stride=128`, `reading_order=no-xy-cut` (`use_xy_cut=False`), `use_official_split=True`, `random_seed=42`
- **Split manifest**: `test=433`, `train=4007`, `val=450` (`4,890` accepted documents; `790` rejected in `preprocess.log` because `RECOVER_PARTIAL_TRAIN=0`; `train_val_vendor_overlap = 0.00`)
- **Identical split membership vs `items-v6.KfUTPL`, `layoutlm_items_v3_20261218_120411`, and `layoutlm_items_v3_20261217_193902`**: `True`
- **Selected checkpoint & post-training calibration**: Epoch `8` selected by `document_hybrid` (`0.40 * entity_f1 + 0.20 * spatial_occurrence_f1 + 0.40 * bipartite_row_f1_2d = 0.6554`); post-training `LayoutLMValidationCalibrator` overwrote `best.pt` inference settings from `o_bias = [0.0, 0.0, 0.0], min_selection_confidence = 0.35` to **`o_bias = [-0.4, -0.4, 0.0], min_selection_confidence = 0.40`** (`validation_calibration.json`), while uncalibrated weights remain preserved in `output/checkpoints/epoch_08.pt` and `output/checkpoints/epoch_10.pt` (`last.pt`)
- **History (uncalibrated `o_bias = [0, 0, 0]`, `cutoff = 0.35`)**: epochs `1..10` | best val entity F1 = `0.7932` (epoch `8`) | best val row F1 = `0.4716` (epoch `10`) | min val loss = `0.1097` (epoch `4`) | final train/val loss = `0.0239` / `0.1259`
- **Repeated test exposure disclosure**: Held-out `test` (`n = 433`) was evaluated once at the end of the ClearML training pipeline. All model and calibration comparisons below use the `450`-document validation split to prevent test-set selection.

### Training & Validation Curves

![Learning Curves](assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/learning_curves.png)

### Validation Progression: Uncalibrated `v4` Weights Beat Both `v3` Checkpoints Before `o_bias = [-0.4, -0.4, 0.0]` Over-Pruning

Before post-training `LayoutLMValidationCalibrator` mutated `o_bias` to `[-0.4, -0.4, 0.0]`, the trained `v4` checkpoints (`epoch_08.pt` and `epoch_10.pt`, with `TABLE_FOOTER_TAX` firing `>= 0.55` on `58` validation spans alongside `51` `TABLE_FOOTER_NET` spans) outperformed both `v3` checkpoints across every validation metric on the identical `450`-document validation split:

| Validation Checkpoint (`n = 450`, Contract `v3`) | `o_bias` & `cutoff` | Val Strict Entity F1 (`P / R`) | Val `ITEM_DESCRIPTION` F1 | Val Mean Row F1 | Val Spatial F1 | Val Description Mean ANLS | Complete / Pred / Ref Rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 17 `v3` Epoch `10` (`preserve=True`) | `[0, 0, 0]`, `0.35` | `78.59%` | `78.79%` | `46.66%` | `74.53%` | `71.83%` | `1,140 / 2,635 / 2,645` |
| Dec 18 `v3` Epoch `10` (`items-v6.KfUTPL`) | `[0, 0, 0]`, `0.40` | `79.02%` (`75.11% / 83.36%`) | `78.68%` | `46.32%` | `74.93%` | `72.44%` | `1,169 / 2,664 / 2,645` |
| **`v4` Epoch `8` (`checkpoints/epoch_08.pt`)** | **`[0, 0, 0]`, `0.35`** | **`79.32%`** (`76.06% / 82.86%`) | **`79.81%`** | **`46.96%`** *(0.40: `46.98%`)* | **`75.15%`** | **`74.76%`** | **`1,183 / 2,666 / 2,645`** |
| **`v4` Epoch `10` (`checkpoints/epoch_10.pt`)** | **`[0, 0, 0]`, `0.35`** | `79.05%` (`75.12% / 83.41%`) | `79.69%` | **`47.16%`** | `75.00%` | **`75.43%`** | **`1,193 / 2,698 / 2,645`** |

### Held-Out Test Results (`best.pt` Calibrated with `o_bias = [-0.4, -0.4, 0.0]`, `cutoff = 0.40`)

- **Test metric contract**: `ocr_word_field_window_strict_iob2_v1` (prediction contract `version = 3`, `invalid_bio_rate = 0.0000`)
- **Test strict entity**: P=`80.56%` (`+1.39 pp` vs `items-v6.KfUTPL`) R=`81.37%` (`-1.76 pp`) F1=`80.96%`
- **Delta vs `items-v6.KfUTPL` (`v3` Dec 18, verified architectural pair)**: strict entity F1 `-0.14 pp` (`81.10%` -> `80.96%`; `-0.78 pp` vs Dec 17 `81.74%`)

#### Per-Entity Strict BIO Scores (`test_metrics.json`, `n = 433`)

| Entity | Precision | Recall | F1 | Support | Delta F1 vs `items-v6.KfUTPL` |
| --- | ---: | ---: | ---: | ---: | ---: |
| ITEM_AMOUNT_GROSS | 78.91% (`+4.12 pp`) | 77.74% (`-6.75 pp`) | 78.32% | 1141 | `-1.02 pp` |
| ITEM_DESCRIPTION | 78.01% (`+1.74 pp`) | 74.83% (`-1.34 pp`) | 76.39% | 1498 | `+0.17 pp` |
| ITEM_QUANTITY | 88.37% (`+0.68 pp`) | 88.46% (`-0.79 pp`) | 88.42% | 1014 | `-0.05 pp` |
| ITEM_UNIT_PRICE_GROSS | 78.22% (`-2.17 pp`) | 88.79% (`+2.75 pp`) | 83.17% | 910 | `+0.05 pp` |
| micro avg | 80.56% (`+1.39 pp`) | 81.37% (`-1.76 pp`) | 80.96% | 4563 | `-0.14 pp` |
| macro avg | 80.88% (`+1.09 pp`) | 82.46% (`-1.53 pp`) | 81.57% | 4563 | `-0.22 pp` |
| weighted avg | 80.58% (`+1.32 pp`) | 81.37% (`-1.76 pp`) | 80.90% | 4563 | `-0.20 pp` |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/entity_f1.png)

#### Line-Item Summary (Held-Out Test, Epoch `8`, `n = 433`)

- Documents — `433`
- Mean document row F1 (`bipartite_row_f1_2d`) — `50.02%` (`-0.81 pp` vs `50.83%` in `items-v6.KfUTPL`)
- Companion accounting-negative row F1 (`bipartite_row_f1_2d_accounting_v2`) — **`50.42%`** (`+0.41 pp`, recovering **`+11` complete trailing-minus / parenthesized-negative rows**: `943 -> 954`)
- Spatial occurrence F1 — `72.68%` (`-1.57 pp` vs `74.25%`)
- Description mean ANLS — `70.68%` (`-4.40 pp` vs `75.08%`)
- Mean table region IoU — `46.66%`
- Matched / predicted / reference rows — **`943` (`954` `accounting_v2`) / `1,789` / `1,778`** (`+14` more complete matched rows and `-22` fewer predicted rows than `items-v6.KfUTPL`'s `929 / 1,811 / 1,778`)

| Error measure | `layoutlm_items_v4` | `items-v6.KfUTPL` (`v3` Dec 18) | Delta |
| --- | ---: | ---: | ---: |
| Missed cells | 803 | 718 | **`+85`** *(recall loss from `-0.40` double-bias)* |
| Net gross column swaps | 212 | 262 | **`-50` (`-19.1%`)** |
| Header footer bleed | 4 | 4 | `0` |
| Row grouping errors | 198 | 242 | **`-44` (`-18.2%`)** |

Error counts can overlap.

![Line-item error counts](assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/line_item_errors.png)

### Cohort Polarity Split and Three-Layer Error Decomposition

#### 1. Opposite Cohort Effects on Held-Out Test (`n = 433`)

| Test Cohort | Docs | `v4` Complete / Pred / Ref Rows | `v4` Mean Row F1 | `v3` (`items-v6`) Mean Row F1 | Row F1 Delta | `v4` Spatial F1 | `v3` Spatial F1 | Spatial F1 Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `net_only` | 49 | `62 / 205 / 211` | **45.89%** | 33.88% | **`+12.01 pp`** | **63.08%** | 57.52% | **`+5.56 pp`** |
| `0_public_rows` | 54 | `0 / 50 / 0` | **72.22%** | 70.37% | **`+1.85 pp`** | **72.22%** | 68.52% | **`+3.70 pp`** |
| `gross_or_mixed` | 330 | `881 / 1,534 / 1,567` | 47.00% | **50.14%** | **`-3.15 pp`** | 74.18% | **77.67%** | **`-3.49 pp`** |
| **All test docs** | **433** | **`943 / 1,789 / 1,778`** | **50.02%** | **50.83%** | `-0.81 pp` | **72.68%** | **74.25%** | `-1.57 pp` |

*(Note: `2` test documents with net-only rows and zero-value fields shift between `net_only` and `gross_or_mixed` depending on empty-string filtering; paired deltas above compute exact same-document cohort averages.)*

#### 2. Three-Layer Breakdown of Unmatched Test Row Field Values (`962` Unmatched Reference Values)

| Public Field | Layer 1: Cell Extraction Miss | Layer 2: Row Clustering / Column Pairing | Layer 3: Decimal Parser / Unparseable Ref (`v1`) | Total Unmatched (`v4` vs `v3`) |
| --- | ---: | ---: | ---: | ---: |
| `items.description` | 358 (`+21` vs `v3`) | 122 (`-16` vs `v3`) | 0 | 480 (`475` in `v3`) |
| `items.quantity` | 57 (`+13` vs `v3`) | 41 (`-2` vs `v3`) | 0 | 98 (`87` in `v3`) |
| `items.unit_price` | 81 (`-15` vs `v3`) | 18 (`-12` vs `v3`) | 5 | **104** (`131` in `v3`) |
| `items.total_price` | **221 (`+64` vs `v3`)** | 20 (`-9` vs `v3`) | 39 (`18` after `accounting_v2`) | 280 (`225` in `v3`) |
| **Total** | **717 (`+83` vs `v3`)** | **201 (`-39` vs `v3`)** | **44** | **962** (`918` in `v3`) |

![layoutlm_items_v4 Unmatched Reference Row Values by Failure Layer](assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/field_error_decomposition.png)

### Root Causes and Extractive Track Limitations

1. **Double-bias confidence deflation in `GroupedBIOCRF.marginals` (`app/extraction/layoutlm/crf.py:446`)**:
   - `LayoutLMValidationCalibrator` selected `o_bias = [-0.40, -0.40, 0.0]` (`validation_calibration.json`), the extreme lower boundary of the `[-0.40..+0.40]` grid.
   - During evaluation, `crf.decode` (`crf.py:353`) adds `+0.40` to `"O"` emissions to prune borderline Viterbi spans, **and then** `crf.marginals` (`crf.py:446`) adds `+0.40` to `"O"` emissions **a second time** when computing forward-backward token posteriors. That second shift depresses the marginal confidence of surviving spans before `DocumentJSONInspector` applies `min_selection_confidence = 0.40`, causing `+64` extra `items.total_price` cell misses (`157 -> 221`), `-6.75 pp` `ITEM_AMOUNT_GROSS` recall (`84.49% -> 77.74%`), `-1.57 pp` `spatial_occurrence_f1`, and `-4.40 pp` `item_description_mean_anls` (because unassigned gold rows receive `0.0` ANLS in `LineItemRowEvaluator.evaluate:170-174`).
2. **Missing companion loss guards in `LayoutLMValidationCalibrator` (`app/extraction/layoutlm/calibration.py:131`)**:
   - `calibration.py:131` checked only `best_score < initial_score or entity_f1 + 0.005 < initial_f1`, omitting companion guards on `spatial_occurrence_f1` and `item_description_mean_anls`. Because suppressing weak cells turned `0.00` row-F1 scores on `net_only` (`+12.01 pp`) and `0_public_rows` (`+1.85 pp`) documents into `1.00` macro document scores, `0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d` accepted `o_bias = [-0.4, -0.4, 0.0]` despite severe recall loss on `gross_or_mixed` invoices (`-3.15 pp` row F1, `-3.49 pp` spatial F1), and ClearML `layoutlmv3-items-best` was overwritten with that over-pruned checkpoint.
3. **Training-time `"O"` down-weighting (`background_weight = 0.60` implicit default in `app/pipelines/layoutlm/training.py:129,145`)**:
   - Even with `use_crf = True`, `LayoutLMTraining` defaults `head_background_weights` to `(0.60, 0.60, 0.60)` when `background_weight` is unset (`None`). Down-weighting `"O"` token NLL by `40%` was tuned for sparse `9`-field Invoice Body pages (`>97%` `"O"`), but on dense line-item tables it systematically trains Head 0 and Head 1 to over-emit entity spans (`val P = 76.06%` vs `R = 82.86%`), forcing post-hoc negative `o_bias` compensation.
4. **Structural `p^4` complete-row ceiling of extractive token BIO**:
   - Across four architectural iterations (`v1 = 50.9%`, `v3 = 50.8%–51.6%`, `v4 = 50.0%` calibrated / `~51.5%+` uncalibrated), 2D extractive BIO complete-row F1 remains near `~51%`. Because `LineItemRowEvaluator` requires **all four cells** (`description`, `quantity`, `unit_price`, `total_price`) in a row to match simultaneously with zero extra cells (`~0.81^4 = 43.0%` on 4-field rows) and `148` test values suffer from frozen DocILE OCR character errors, closing the `>= 73.0%` row F1 and `>= 88.0%` description ANLS benchmark gates requires end-to-end generative sequence decoding (`mT5 — Line Items`) after freezing the `LayoutLMv3` extractive baseline.

### Planning Handoff (`improvement-plan` Input)

- **Track**: `layoutlm` / `line_items`
- **Plateau vs baseline (`< +0.010` test entity F1 on verified architectural pair `v3 -> v4`)**: **`True`** (`delta = -0.0014`; `1` post-plateau tuning iteration remaining under `max_tuning_iterations_after_plateau <= 1`)
- **Structured handoff artifact**: [analysis_handoff.json](assets/layoutlmv3-base_2026-12-21/run_2_layoutlm_items_v4_20261221_115859/analysis_handoff.json)

| DoD Gate | Actual (`v4` Calibrated) | Best Historical (`v3` Dec 17 / `items-v6`) | Target | Deficit (`v4`) | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `bipartite_row_f1_2d` | `0.5002` *(v2 accounting: `0.5042`)* | `0.5160` / `0.5083` | `>= 0.7300` | `0.2298` | **OPEN** |
| `item_description_mean_anls` | `0.7068` *(uncal val: `0.7543`)* | `0.7750` / `0.7508` | `>= 0.8800` | `0.1732` | **OPEN** |
| `spatial_occurrence_f1` | `0.7268` *(uncal val: `0.7515`)* | `0.7418` / `0.7425` | `>= 0.8300` | `0.1032` | **OPEN** |
| `test_entity_f1` | `0.8096` | `0.8174` / `0.8110` | `>= 0.8300` | `0.0204` | **OPEN** |
| `numeric_columns_entity_f1` | `0.8330` | `0.8391` / `0.8364` | `>= 0.8500` | `0.0170` | **OPEN** |
| `item_description_f1` | `0.7639` *(uncal val: `0.7981`)* | **`0.7896 (PASS)`** / `0.7622` | `>= 0.7800` | `0.0161` | **OPEN** |
| `use_official_split` | `True` | `True` | `== 1.0` | `0` | **PASS** |
| `random_seed` | `42` | `42` | `== 42.0` | `0` | **PASS** |
| `window_stride` | `128` | `128` | `== 128.0` | `0` | **PASS** |
| `invalid_bio_rate` | **`0.0000`** *(verified in `test_metrics.json`)* | `0.0000` | `<= 0.0010` | `0.0000` | **PASS** *(unparsed in handoff)* |
| `train_val_vendor_overlap` | **`0.00`** *(verified on `split_manifest.csv`)* | `0.00` | `== 0.0` | `0.00` | **PASS** *(unparsed in handoff)* |
| `reference_leakage_in_inference` | **`0`** | `0` | `== 0.0` | `0` | **PASS** *(verified in code)* |
| `use_xy_cut` | **`False`** (`reading_order=no-xy-cut`) | `False` | `== 0.0` | `0` | **PASS** *(verified in `config.json`)* |
| `max_tuning_iterations_after_plateau` | **`0 / 1` post-plateau runs used** (`v3 -> v4` triggered plateau) | `0 / 1` | `<= 1.0` | `1` final iteration left | **PASS** |
| `test_entity_f1 - bert_items_test_entity_f1` | — | — | `>= 0.0500` | — | **UNMEASURED** *(external `BERT` track)* |
Comparison issues — none
Rejected IDs by split — {}

### Prioritized Actions

1. **Zero-retraining calibration fix & validation-only checkpoint recovery**: Decouple span selection marginals from negative `o_bias` double-penalization in `LayoutLMEvaluation`, enforce `<= 0.50 pp` companion loss guards on validation `spatial_occurrence_f1`, `bipartite_row_f1_2d`, and `item_description_mean_anls` in `LayoutLMValidationCalibrator`, add `--validation-only` to `evaluate layoutlm`, and compare saved uncalibrated `v4` (`checkpoints/epoch_08.pt`, `checkpoints/epoch_10.pt`) against `v3` (`Dec 17`, `Dec 18`) on validation (`n = 450`) to republish the uncorrupted winning checkpoint to ClearML `layoutlmv3-items-best`.
2. **Final (`1 / 1`) post-plateau training iteration & mandatory track freeze**: Default line-item CRF training to unweighted `"O"` background loss (`background_weight = 1.0` when `line_items_only` is active and `--background-weight` is not explicitly set) so training does not down-weight `"O"` by `40%`, execute at most **one** final `v5` validation-gated run, and then **freeze `LayoutLMv3 — Line Items`** per `max_tuning_iterations_after_plateau <= 1` to advance to `mT5 — Line Items`.
