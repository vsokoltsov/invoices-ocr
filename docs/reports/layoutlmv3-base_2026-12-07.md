# layoutlmv3-base — Training Analysis (2026-12-07)

## Run 1: `layoutlm_grouped_v2_20261207_102745`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_grouped_v2_20261207_102745`
- **Direct baseline (apples-to-apples)**: `data/interim/layoutlm_grouped_20261206_201354` (`v1`, 2026-12-06)
- **Model & regularization**: `microsoft/layoutlmv3-base` (`classifier_mode=grouped`, `classifier=grouped_bio_v1`), `classifier_dropout=0.20` (up from `0.10`), training-only `bbox_jitter=8` (`0..1000` grid; disabled in `eval()`)
- **Optimization & schedule**: `num_epoch=10`, `early_stopping_patience=3`, `batch_size=16`, `max_length_tokens=512`, `window_stride=128`, `learning_rate=2e-05` (down from `3e-05`), `classifier_lr_multiplier=2.5` (head peak LR `5e-05`, down from `1.5e-04`), `lr_scheduler=cosine` (changed from `linear`), `weight_decay=0.02` (up from `0.01`), `warmup_ratio=0.1`, `background_weight=0.60` (up from `0.35`), `random_seed=42`
- **Decoder & selection (`prediction_contract` v3)**: `min_selection_confidence=0.45`, street-over-remittance `invoice.seller_address` ranking (`-0.10` penalty with visual-line upper-context grouping), single-date preference over billing ranges in `invoice.invoice_date` (`-0.20` penalty), and `TotalSelector` value clustering
- **Comparability checks**:
  1. **Cohort & split identity vs. `v1` (`True` — exact match)**: Reused `./data/interim/docile-layoutlm-grouped.parquet` (`5,394` accepted documents) with identical split membership (`train=4,421`, `val=494` with `0.0%` train-to-val vendor overlap, `test=479` official DocILE `val`). Every metric delta below isolates the Stage 1 + Stage 2 changes cleanly.
  2. **Epoch alignment (verified)**: Best validation strict entity F1 occurred at **epoch `8`** (`0.8137`). Both `output/test_metrics.json` and `diagnostics/test/metrics.csv` (`epoch=8`) were exported from the epoch-8 checkpoint.
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, `prediction_contract` bumped from version `2` to version `3` (reflecting the new Stage 2 selection rules; note that `loss` scale slightly changed because `background_weight` rose from `0.35` to `0.60`).
  4. **Low-support warning**: `ACCOUNT_NUMBER` has `9` gold spans across `7` test documents (`< 20` spans).

---

### 2. Training & Validation Dynamics

| Epoch | Train Loss | Val Loss | Val Entity P | Val Entity R | Val Entity F1 | Val Occ F1 | Val Spatial Occ F1 | Val WS Doc Acc | Val Norm Doc Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8565 | 0.1118 | 59.79% | 72.55% | 65.56% | 51.35% | 67.70% | 6.07% | 8.91% |
| 2 | 0.1192 | **0.0822** | 76.11% | 82.19% | 79.03% | 59.25% | 75.74% | 7.89% | 16.40% |
| 3 | 0.0865 | 0.0845 | 73.83% | 82.85% | 78.08% | 58.86% | 75.51% | 10.73% | 19.23% |
| 4 | 0.0700 | 0.0826 | 77.24% | 83.60% | 80.29% | 60.24% | 77.08% | 12.15% | 21.26% |
| **5** | 0.0594 | 0.0933 | 76.89% | 83.22% | 79.93% | 60.35% | 77.39% | **15.38%** | **24.70%** |
| 6 | 0.0506 | 0.0859 | 78.43% | 83.92% | 81.08% | 60.92% | 78.33% | 13.77% | 20.85% |
| 7 | 0.0437 | 0.0925 | 77.62% | **84.54%** | 80.93% | 60.82% | 78.23% | 13.16% | 22.27% |
| **8** | **0.0385** | **0.0903** | **79.43%** | **83.41%** | **81.37%** | **61.38%** | **79.06%** | **12.35%** | **19.64%** |
| 9 | 0.0350 | 0.0964 | 78.41% | 83.41% | 80.83% | 61.10% | 78.61% | 10.93% | 18.02% |
| 10 | 0.0338 | 0.0958 | 78.91% | 83.30% | 81.05% | 61.16% | 78.75% | 10.53% | 17.81% |

- **Reduced late-epoch overfitting**: Terminal epoch-10 validation loss improved from `0.1051` (`v1`) to **`0.0958`** (`v2`), and post-peak validation F1 drift narrowed from `-1.83 pp` (`82.72% -> 80.89%` in `v1`) to **`-0.32 pp`** (`81.37% -> 81.05%` in `v2`). Because `val_entity_f1` improved every two epochs (`2 -> 4 -> 6 -> 8`), `early_stopping_patience=3` allowed all 10 epochs to finish and restored epoch 8.
- **Critical divergence between `validation_entity_f1` and document-level accuracy**:
  - At **epoch 5**, validation complete-document accuracy reached an **all-time high of `15.38%` whitespace (`+2.63 pp` over `v1` peak) and `24.70%` normalized (`+1.62 pp` over `v1` peak)**.
  - Between **epoch 5 and epoch 8**, `val_entity_f1` rose `+1.44 pp` (`79.93% -> 81.37%`) driven entirely by higher span precision (`76.89% -> 79.43%`), **while validation document accuracy fell `-3.03 pp` (`15.38% -> 12.35%` WS) and `-5.06 pp` (`24.70% -> 19.64%` normalized)**!
  - Selecting checkpoints purely on span-level `validation_entity_f1` favors conservative span pruning on multi-occurrence pages even when single-occurrence fields drop to `O` (`missing`), directly depressing full-document JSON accuracy.

![Learning Curves](assets/layoutlmv3-base_2026-12-07/run_1_layoutlm_grouped_v2_20261207_102745/learning_curves.png)

---

### 3. Held-Out Test Metrics (Epoch 8 Checkpoint vs. `v1` Epoch 6, Identical `n = 479` Split)

#### 3.1 Per-Entity Strict BIO Scores

| Entity | `v2` Precision | `v2` Recall | `v2` Strict F1 | `v1` Strict F1 | Delta F1 (`v2 - v1`) | Delta Precision | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `INVOICE_DATE` | 87.50% | 93.81% | **90.55%** | 89.57% | **+0.98 pp** | +1.81 pp | 485 |
| `INVOICE_NUMBER` | 86.09% | 91.67% | **88.79%** | 88.64% | **+0.15 pp** | +1.46 pp | 432 |
| `CLIENT_ADDRESS` | 85.79% | 89.63% | **87.67%** | 87.03% | **+0.64 pp** | +2.33 pp | 849 |
| `CLIENT_NAME` | 87.12% | 83.89% | **85.47%** | 83.65% | **+1.82 pp** | **+5.46 pp** | 540 |
| `SELLER_ADDRESS` | 82.35% | 82.35% | **82.35%** | 81.39% | **+0.96 pp** | -0.06 pp | 816 |
| `TOTAL` | 75.96% | 84.24% | **79.89%** | 77.85% | **+2.04 pp** | **+5.03 pp** | 495 |
| `SELLER_NAME` | 76.53% | 81.52% | **78.95%** | 78.51% | **+0.44 pp** | +2.36 pp | 644 |
| `TAX` | 73.08% | 84.44% | **78.35%** | 79.59% | -1.24 pp | -0.51 pp | 45 |
| `ACCOUNT_NUMBER` *(low support)* | 53.85% | 77.78% | **63.64%** | 63.64% | 0.00 pp | 0.00 pp | 9 |
| **Micro Avg** | **82.70%** | **86.30%** | **84.46%** | **83.50%** | **+0.96 pp** | **+2.50 pp** | **4,315** |
| **Macro Avg** | **78.70%** | **85.48%** | **81.74%** | **81.10%** | **+0.64 pp** | **+1.99 pp** | **4,315** |
| **Field-Word Micro / Macro F1** | 90.49% | 92.42% | **91.44% / 87.94%** | 90.81% / 87.35% | **+0.63 / +0.59 pp** | +1.79 pp | 15,948 words |

- **Broad BIO improvement**: `7` of `9` entities improved in strict F1 (and `1` tied), incorrect BIO words fell by **`-214`** (`2,662 -> 2,448`), and total span errors fell by **`-115`** (`1,485 -> 1,370`).

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-07/run_1_layoutlm_grouped_v2_20261207_102745/entity_f1.png)

#### 3.2 Document-Level & Occurrence Metrics

- **Aggregate page-level occurrence matching (`IoU >= 0.5`)**:
  - Text + spatial occurrence F1: **`58.25%`** (`+0.33 pp` vs. `v1` `57.92%`; precision `+1.36 pp` `54.40% -> 55.76%`).
  - **Spatial-only occurrence F1**: **`79.12%`** (`+0.53 pp` vs. `v1` `78.59%`; spatial precision `+1.91 pp` `73.82% -> 75.73%`).
  - Fuzzy name/address occurrence F1: **`70.52%`** (`+0.80 pp` vs. `v1` `69.72%`).
- **Complete-document JSON accuracy (`479` documents)**:
  - Exact JSON: `3.34%` (`v1`: `3.76%`), Whitespace JSON: `9.39%` (`v1`: `9.60%`), Normalized JSON: `17.75%` (`v1`: `18.37%`). Despite strong gains on `seller_address` (`+7.61 pp` normalized) and `invoice_date` (`+1.46 pp` normalized), complete-document accuracy dipped `-0.62 pp` because `missing` document predictions rose from `92` to `135` (`+43`, analyzed in Section 4).

| Document Field | Expected | `v2` WS Acc | `v1` WS Acc | `v2` Norm Acc | `v1` Norm Acc | Delta Norm Acc | `v2` Missing | `v1` Missing | Spatial Occ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subtotal.tax` | 38 | **81.58%** | 81.58% | **92.11%** | 92.11% | 0.00 pp | 2 | 2 | 78.35% |
| `invoice.invoice_date` | 412 | **85.68%** | 84.71% | **88.83%** | 87.38% | **+1.46 pp** | 12 | 11 | 83.56% |
| `subtotal.total` | 445 | **81.35%** | 81.80% | **87.19%** | 88.09% | -0.90 pp | **26** | 11 | **76.22%** |
| `invoice.invoice_number` | 365 | **78.36%** | 79.18% | **84.38%** | 85.48% | -1.10 pp | **24** | 17 | 79.19% |
| `invoice.seller_name` | 421 | **63.90%** | 65.80% | **71.50%** | 72.45% | -0.95 pp | 15 | 14 | **71.85%** |
| `invoice.client_name` | 461 | **65.73%** | 66.59% | **69.41%** | 70.28% | -0.87 pp | **36** | 17 | **71.23%** |
| `invoice.client_address` | 387 | **44.44%** | 45.22% | **61.24%** | 62.27% | -1.03 pp | 9 | 6 | **91.24%** |
| `payment_instructions.account_number` | 7 | **57.14%** | 57.14% | **57.14%** | 57.14% | 0.00 pp | 1 | 1 | 63.64% |
| `invoice.seller_address` | 368 | **38.04%** | 34.78% | **55.71%** | 48.10% | **+7.61 pp** | **10** | 13 | 85.05% |

---

### 4. Three-Layer Field Error Analysis & Root-Cause Diagnosis

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err (`v1 -> v2`) | Layer 3a: Missing (`v1 -> v2`) | Layer 3b: Model/Boundary Err | Unexpected (`v1 -> v2`) | Mean ANLS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 387 | 172 (44.4%) | 65 | 80 | **1** (`0 -> 1`) | **9** (`6 -> 9`) | 60 | **9** (`14 -> 9`) | 0.906 |
| `invoice.client_name` | 461 | 303 (65.7%) | 17 | 27 | **2** (`3 -> 2`) | **36** (`17 -> 36`) | 76 | **4** (`3 -> 4`) | 0.826 |
| `invoice.seller_address` | 368 | 140 (38.0%) | 63 | 86 | **16** (`27 -> 16`) | **10** (`13 -> 10`) | 53 | **15** (`12 -> 15`) | 0.900 |
| `invoice.seller_name` | 421 | 269 (63.9%) | 30 | 25 | **17** (`16 -> 17`) | **15** (`14 -> 15`) | 65 | **18** (`21 -> 18`) | 0.852 |
| `invoice.invoice_number` | 365 | 286 (78.4%) | 22 | 2 | **4** (`5 -> 4`) | **24** (`17 -> 24`) | 27 | **29** (`28 -> 29`) | 0.885 |
| `invoice.invoice_date` | 412 | 353 (85.7%) | 13 | 1 | **5** (`11 -> 5`) | **12** (`11 -> 12`) | 28 | **27** (`28 -> 27`) | 0.939 |
| `payment_instructions.account_number` | 7 | 4 (57.1%) | 0 | 1 | **0** (`0 -> 0`) | **1** (`1 -> 1`) | 1 | **1** (`1 -> 1`) | 0.737 |
| `subtotal.tax` | 38 | 31 (81.6%) | 4 | 0 | **0** (`1 -> 0`) | **2** (`2 -> 2`) | 1 | **8** (`8 -> 8`) | 0.907 |
| `subtotal.total` | 445 | 362 (81.3%) | 26 | 0 | **14** (`21 -> 14`) | **23–26** (`11 -> 26`) | 20 | **19** (`19 -> 19`) | 0.900 |

![Field Error Decomposition](assets/layoutlmv3-base_2026-12-07/run_1_layoutlm_grouped_v2_20261207_102745/field_error_decomposition.png)

#### What Stage 1 + Stage 2 Fixed
1. **Stage 2 Selection Rules Cut Layer-2 Selection Errors by `-29.8%` (`84 -> 59`)**:
   - **Remittance `P.O. Box` errors eliminated on `seller_address` (`27 -> 16`, `-40.7%`)**: All dual-address lockbox failures (`BOZELL WORLDWIDE P.O. BOX 198261`) were resolved, raising `seller_address` fuzzy match rate from `69.29%` to **`77.17%` (`+7.88 pp`)** and normalized accuracy from `48.10%` to **`55.71%` (`+7.61 pp`)**.
   - **Date-range selection errors halved on `invoice_date` (`11 -> 5`, `-54.5%`)**, lifting `invoice_date` normalized accuracy to **`88.83%`** with `0` strict BIO boundary errors.
   - **`subtotal.total` selection errors cut by a third (`21 -> 14`, `-33.3%`)**.
2. **Stage 1 Regularization Cut `extra` Span False Positives by `-23.0%` (`640 -> 493`, `-147` FPs)**:
   - `TOTAL` `extra` spans fell `172 -> 128` (`-44`), `SELLER_NAME` `extra` fell `139 -> 101` (`-38`), `CLIENT_ADDRESS` `extra` fell `65 -> 42` (`-23`), and `CLIENT_NAME` `extra` fell `51 -> 29` (`-22`).

#### Five Specific Issues Discovered in `v2`

1. **Issue 1 — Uniform `background_weight=0.60` + `min_selection_confidence=0.45` Increased `missing` Document Fields (`92 -> 135`, `+43`) While Barely Moving `unexpected` (`134 -> 130`, `-4`)**:
   - Inspecting `diagnostics/test/document_predictions.jsonl` reveals that `130` of the `135` missing document fields produced **zero non-`O` candidates** (`client_name`: `17 -> 36`, `subtotal.total`: `11 -> 22`, `invoice_number`: `17 -> 24`), while `min_selection_confidence=0.45` gated out **`4` real `subtotal.total` and `1` real `client_address` predictions** whose confidence fell below `0.45`.
   - Conversely, `unexpected` predictions on absent fields have **high uncalibrated softmax confidence** (`invoice_date` median=`0.988`, `seller_name` median=`0.898`, `subtotal.total` median=`0.889`, `invoice_number` median=`0.872`), so a raw probability floor at `0.45` cannot filter them out.
2. **Issue 2 — `48.3%` (`14 / 29`) of `unexpected` `invoice_number` Predictions Are Unsupervised `other_fields.order_id` Spans**:
   - Cross-referencing `unexpected` predictions against DocILE `reference_json["other_fields"]` shows that `14` of the `29` `unexpected` `invoice.invoice_number` predictions match `other_fields.order_id` (`186` test documents carry `order_id`, `35` carry `customer_order_id`, `137` carry `customer_id`). Because Head 2 only supervises `amount_total_net` and `amount_due` as auxiliary distractors—leaving `order_id` labeled `O`—the model tags purchase/broadcast order IDs as `INVOICE_NUMBER` whenever `invoice_number` is absent.
3. **Issue 3 — Checkpoint Selection Uses Span-Level `validation_entity_f1` Instead of Document-Level Extraction Quality**:
   - Epoch 5 achieved `15.38%` validation whitespace document accuracy and `24.70%` normalized document accuracy, whereas epoch 8 (`best.pt`) scored `12.35%` and `19.64%` (`-5.06 pp`) because `validation_entity_f1` weights repeated header/page occurrences equally and rewards dropping borderline single-occurrence spans.
4. **Issue 4 — `235` `CLIENT` <-> `SELLER` Role Swaps Are Unchanged (`234` in `v1` -> `235` in `v2`, `100%` of all `wrong_field` errors)**:
   - Head 2 again achieved **`0` `wrong_field` errors** across all 5 core/monetary entities, proving intra-head mutual exclusivity works.
   - All `235` `wrong_field` errors sit in Head 0 (`NAME`: `74`) and Head 1 (`ADDRESS`: `161`) on 3-party advertising/broadcast invoices (`107` test documents contain `other_fields.customer_other_name` and `24` contain `customer_other_address`, currently labeled `O`), and Head 0 / Head 1 decode independently without document-level party-block role consistency or `"Bill To"` / `"Advertiser"` / `"Agency"` anchor scoring.
5. **Issue 5 — Mean-Word-Confidence Selection Penalizes Complete Multi-Word Names & Addresses (`33` Remaining `seller_name` / `seller_address` Selection Errors)**:
   - With lockbox `P.O. Box` errors solved, the remaining `16` `seller_address` and `17` `seller_name` selection errors occur on multi-page invoices where a truncated span (`'The University of'`, `'Twin Falls'`, `'40 WEST 23RD STREET NEW YORK, NY'` missing ZIP) or noisy page-0 scan (`'PicewaterhouseCoper: LLP...'`) beats the complete clean span (`'THE UNIVERSITY OF CHICAGO'`, `'40 WEST 23RD STREET\nNEW YORK, NY 10010-5201'`) by unweighted mean word probability because one trailing word has lower probability (`0.88` vs. `0.98`).

| Label | `v2` `extra` (`v1`) | `v2` `missed` (`v1`) | `v2` `boundary` (`v1`) | `v2` `wrong_field` (`v1`) |
| --- | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | **42** (65) | **23** (25) | 69 (64) | 80 (76) |
| `SELLER_ADDRESS` | **52** (54) | 49 (46) | **106** (123) | 81 (77) |
| `SELLER_NAME` | **101** (139) | 57 (43) | 85 (72) | **37** (40) |
| `CLIENT_NAME` | **29** (51) | 55 (44) | **33** (45) | **37** (41) |
| `TOTAL` | **128** (172) | 75 (66) | 7 (5) | **0** (0) |
| `INVOICE_DATE` | **65** (75) | 30 (29) | **0** (2) | **0** (0) |
| `INVOICE_NUMBER` | **62** (69) | 34 (26) | **4** (8) | **0** (0) |
| `TAX` | **11** (12) | 5 (5) | 5 (3) | **0** (0) |
| `ACCOUNT_NUMBER` | 3 (3) | 1 (1) | 4 (4) | **0** (0) |
| **Total** | **493** (640) | **329** (285) | **313** (326) | **235** (234) |

---

### 5. Prioritized Next Actions

1. **Expand Auxiliary Distractor Supervision (`grouped_training_schema`)**:
   - Add `other_fields.order_id` (`ORDER_ID`), `other_fields.customer_order_id`, `other_fields.vendor_order_id`, `other_fields.customer_id` (`CUSTOMER_ID`), and `other_fields.amount_paid` (`AMOUNT_PAID`) to Head 2, plus `other_fields.customer_other_name` / `customer_delivery_name` (`OTHER_PARTY_NAME`) to Head 0 and `other_fields.customer_other_address` / `customer_delivery_address` (`OTHER_PARTY_ADDRESS`) to Head 1 (all masked out by `public_schema` at inference). This directly targets the `48.3%` `order_id -> invoice_number` hallucinations and 3-party agency role confusion without confidence-threshold side effects.
2. **Per-Head `O` Weighting & Remove Raw `0.45` Gate on Recall-Sensitive Fields**:
   - Replace uniform `background_weight=0.60` with head-specific `O` weights (`0.50` on Head 0 `Names` and Head 2 `Core/Monetary` to recover the `+19` missing `client_name` and `+15` missing `total` docs; `0.65` on Head 1 `Addresses`), and set `min_selection_confidence=0.0` (or apply only to single-token unanchored spans) so valid `subtotal.total` candidates below `0.45` are not discarded.
3. **Align Checkpoint Selection Metric with Document Extraction**:
   - Support a composite validation checkpoint score (for example `0.5 * validation_entity_f1 + 0.5 * validation_spatial_occurrence_f1` or breaking near-ties within `0.005` entity F1 using `validation_normalized_document_accuracy` / `validation_occurrence_f1`) so an epoch-5-like peak (`24.70%` normalized doc accuracy) is not overwritten by a late precision-only drift.
4. **Completeness-Aware Multi-Page Candidate Clustering & Joint `CLIENT`/`SELLER` Role Consistency**:
   - Cluster repeated `seller_name`, `client_name`, `seller_address`, and `client_address` candidates across pages by fuzzy similarity (`ANLS >= 0.85`), preferring complete super-spans (with `INC.` / ZIP code / clean alphanumeric tokens) over truncated prefixes (`'The University of'`) or OCR-garbled page-0 scans.
   - Add document-level `CLIENT` vs. `SELLER` role-anchor scoring (`"Bill To"`, `"Sold To"`, `"Client"`, `"Advertiser"` vs. `"Remit To"`, `"Pay To"`, top letterhead) and penalize cross-role box overlap (`client_address` overlapping `seller_name`).
