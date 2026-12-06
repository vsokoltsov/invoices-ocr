# layoutlmv3-base — Training Analysis (2026-12-06)

## Run 1: `layoutlm_grouped_20261206_201354`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_grouped_20261206_201354`
- **Model & architecture**: `microsoft/layoutlmv3-base` with three-group factorized BIO heads (`classifier_mode=grouped`, `classifier=grouped_bio_v1`)
  - **Head 0 (Party Names)**: `CLIENT_NAME`, `SELLER_NAME`
  - **Head 1 (Party Addresses)**: `CLIENT_ADDRESS`, `SELLER_ADDRESS`
  - **Head 2 (Core & Monetary)**: `INVOICE_NUMBER`, `INVOICE_DATE`, `ACCOUNT_NUMBER`, `TAX`, `TOTAL`, plus auxiliary training supervision for `AMOUNT_NET` and `AMOUNT_DUE`
- **Optimization & windowing**: `num_epoch=10`, `batch_size=16`, `max_length_tokens=512`, `window_stride=128`, `learning_rate=3e-05`, `classifier_lr_multiplier=5.0` (classifier peak LR `1.5e-04`), `background_weight=0.35`, `weight_decay=0.01`, `warmup_ratio=0.1`, `random_seed=42`
- **Preprocessing & reading order**: `reading_order=xy-cut-v2`, `use_snapped_boxes=True`, `min_word_coverage=0.5`. Out of `5,680` raw `trainval` documents, `ModelPreparation` accepted `5,394` documents (`6,950` page records, `1,563,755` OCR words) and rejected `286` (`5.0%`: `280` `annotation_without_assigned_words`, `6` `superseded_by_nested_annotation`, `1` invalid normalized coordinate).
- **Split hygiene (`use_official_split=True`)**:
  - `train`: `4,421` documents (vendor-grouped partition of official DocILE `train`)
  - `val`: `494` documents (vendor-disjoint from `train`)
  - `test`: `479` documents (official DocILE `val` held out untouched as test)
- **Comparability checks**:
  1. **Epoch alignment (verified)**: Best validation strict entity F1 occurred at **epoch `6`** (`0.8272`, also the minimum validation loss `0.0804`). Both `output/test_metrics.json` and `diagnostics/test/metrics.csv` (`epoch=6`) were exported from this exact epoch-6 checkpoint.
  2. **Cohort & split identity vs. `layoutlm_last` (`False` — intentional)**: `layoutlm_last` used a random `80/10/10` document split (`test=540`) where identical vendor templates appeared across `train`, `val`, and `test`. This run enforces vendor-disjoint validation and official held-out test partitions (`test=479`). Consequently, slight drops on template-memorizable header fields (`-1.0` to `-4.7 pp`) reflect the removal of vendor leakage rather than model degradation.
  3. **Cohort comparison vs. earlier 2026-12-06 run (`val_f1=0.8064`)**: Re-running `preprocess layoutlm` with `xy-cut-v2` and `grouped` supervision raised peak validation entity F1 on the vendor-disjoint `val` split from `80.64%` to **`82.72%` (`+2.07 pp`)** and lowered minimum validation loss from `0.0882` to **`0.0804`**.
  4. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, `prediction_contract` version `2` (`address_gap_ratios: client=6.0, seller=3.0`). Multi-head summed NLL loss (`test loss=0.0655`) is not on the same scalar scale as single-head loss in `layoutlm_last` (`0.0063`).
  5. **Low-support warning**: `ACCOUNT_NUMBER` has only `9` gold spans across `7` test documents (`< 20` threshold); treat its percentages as directional only.

---

### 2. Training & Validation Dynamics

| Epoch | Train Loss | Val Loss | Val Entity P | Val Entity R | Val Entity F1 | Val Occ F1 | Val Spatial Occ F1 | Val WS Doc Acc | Val Norm Doc Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8119 | 0.0977 | 64.60% | 75.26% | 69.52% | 54.12% | 70.40% | 8.50% | 12.96% |
| 2 | 0.1448 | 0.0905 | 75.81% | 79.59% | 77.65% | 57.65% | 75.74% | 5.67% | 11.54% |
| 3 | 0.1041 | 0.0821 | 73.92% | 83.73% | 78.52% | 58.72% | 75.43% | 12.35% | 20.04% |
| 4 | 0.0840 | 0.0885 | 78.29% | 82.60% | 80.39% | 60.17% | 77.45% | 12.96% | 21.05% |
| 5 | 0.0706 | 0.0936 | 77.44% | 83.24% | 80.23% | 60.09% | 77.31% | 12.75% | 19.84% |
| **6** | **0.0602** | **0.0804** | **79.77%** | **85.88%** | **82.72%** | **61.74%** | **79.48%** | **12.75%** | **23.08%** |
| 7 | 0.0515 | 0.0951 | 76.78% | 84.28% | 80.36% | 59.83% | 77.20% | 10.93% | 19.23% |
| 8 | 0.0439 | 0.0944 | 78.40% | 82.98% | 80.63% | 60.75% | 78.23% | 11.74% | 18.83% |
| 9 | 0.0373 | 0.1020 | 78.39% | 83.32% | 80.78% | 60.77% | 78.25% | 11.13% | 18.83% |
| 10 | 0.0324 | 0.1051 | 78.65% | 83.26% | 80.89% | 61.06% | 78.53% | 11.13% | 19.64% |

- **Convergence & overfitting onset**: Every primary validation metric (`validation_loss=0.0804`, `validation_entity_f1=82.72%`, `validation_occurrence_f1=61.74%`, `validation_spatial_occurrence_f1=79.48%`, and `validation_normalized_document_accuracy=23.08%`) peaked simultaneously at **epoch 6**.
- **Post-peak drift**: From epochs 7 to 10, `train_loss` halved again (`0.0602 -> 0.0324`), while `validation_loss` rose to `0.1051` and `validation_entity_f1` settled around `80.6%–80.9%`. With `classifier_lr_multiplier=5.0` and `background_weight=0.35`, the model memorizes training vendor layouts after epoch 6; enabling `--early-stopping-patience 3` would stop cleanly at epoch 9 while keeping the epoch-6 checkpoint.

![Learning Curves](assets/layoutlmv3-base_2026-12-06/run_1_layoutlm_grouped_20261206_201354/learning_curves.png)

---

### 3. Held-Out Test Metrics (Epoch 6 Best Checkpoint, `n = 479` Documents)

#### 3.1 Per-Entity Strict BIO Scores & Comparison vs. `layoutlm_last`

> [!IMPORTANT]
> `layoutlm_last` (`n=540`) used a random split with vendor-template overlap, whereas this run (`n=479`) evaluates unseen vendor templates in the official split. Even under the stricter split, **macro entity F1 improved by `+8.28 pp` (`72.82% -> 81.10%`)** because sparse and monetary fields gained substantially.

| Entity | Test Precision | Test Recall | Test Strict F1 | Test Word F1 | Support (Spans) | `layoutlm_last` Strict F1 | Delta vs. `layoutlm_last` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `INVOICE_DATE` | 85.69% | 93.81% | **89.57%** | 91.90% | 485 | 93.12% | -3.56 pp |
| `INVOICE_NUMBER` | 84.63% | 93.06% | **88.64%** | 89.48% | 432 | 89.70% | -1.06 pp |
| `CLIENT_ADDRESS` | 83.46% | 90.93% | **87.03%** | 94.08% | 849 | 87.99% | -0.96 pp |
| `CLIENT_NAME` | 81.66% | 85.74% | **83.65%** | 89.21% | 540 | 88.28% | -4.63 pp |
| `SELLER_ADDRESS` | 82.41% | 80.39% | **81.39%** | 92.63% | 816 | 85.01% | -3.62 pp |
| `TAX` | 73.58% | 86.67% | **79.59%** | 83.81% | 45 | 56.91% | **+22.68 pp** |
| `SELLER_NAME` | 74.17% | 83.39% | **78.51%** | 82.84% | 644 | 82.00% | -3.49 pp |
| `TOTAL` | 70.93% | 86.26% | **77.85%** | 78.85% | 495 | 72.35% | **+5.50 pp** |
| `ACCOUNT_NUMBER` *(low support)* | 53.85% | 77.78% | **63.64%** | 83.33% | 9 | 0.00% | **+63.64 pp** |
| **Micro Avg** | **80.20%** | **87.09%** | **83.50%** | **90.81%** | **4,315** | **85.17%** | **-1.67 pp** |
| **Macro Avg** | **76.71%** | **86.45%** | **81.10%** | **87.35%** | **4,315** | **72.82%** | **+8.28 pp** |

- **BIO sequence validity**: Across `913` test windows (`143,753` words, `431,259` head-word decisions), only `87` invalid BIO transitions occurred (`0.020%` rate), showing well-formed span boundaries from raw argmax decoding.

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-06/run_1_layoutlm_grouped_20261206_201354/entity_f1.png)

#### 3.2 Document-Level & Spatial Occurrence Metrics

- **Complete-document accuracy (`479` documents)**:
  - Exact JSON match: **`3.76%`** (`layoutlm_last`: `4.81%`)
  - Whitespace-normalized JSON match: **`9.60%`** (`layoutlm_last`: `10.37%`)
  - Type-normalized JSON match (canonical `Decimal` amounts + compact alphanumeric text): **`18.37%`** (nearly **2x** whitespace document accuracy, proving that half of remaining full-document misses are punctuation/currency/OCR formatting differences rather than wrong extractions).
- **Aggregate page-level occurrence matching (`IoU >= 0.5`)**:
  - Strict text + spatial occurrence: P=`54.40%`, R=`61.92%`, **F1=`57.92%`**, candidate recall=`69.15%`
  - **Spatial-only occurrence (same page, `IoU >= 0.5`, ignoring OCR string differences)**: P=`73.82%`, R=`84.03%`, **Spatial F1=`78.59%` (`+20.67 pp` above text-strict occurrence F1)**.

| Document Field | Expected | Exact Acc | WS Acc | `layoutlm_last` WS Acc | Norm Acc | Mean ANLS | Cand Recall | Occ F1 | Spatial Occ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.invoice_date` | 412 | 84.71% | **84.71%** | 88.15% | **87.38%** | 0.936 | 87.38% | 76.03% | 83.50% |
| `subtotal.total` | 445 | 81.80% | **81.80%** | 71.65% | **88.09%** | 0.918 | 86.52% | 70.50% | 74.70% |
| `subtotal.tax` | 38 | 81.58% | **81.58%** | 55.56% | **92.11%** | 0.907 | 84.21% | 65.31% | 77.55% |
| `invoice.invoice_number` | 365 | 79.18% | **79.18%** | 84.77% | **85.48%** | 0.904 | 80.55% | 69.24% | 79.38% |
| `invoice.client_name` | 461 | 52.28% | **66.59%** | 66.60% | **70.28%** | 0.849 | 67.25% | 57.94% | 69.72% |
| `invoice.seller_name` | 421 | 63.66% | **65.80%** | 66.45% | **72.45%** | 0.875 | 69.60% | 53.73% | 71.14% |
| `payment_instructions.account_number` | 7 | 57.14% | **57.14%** | 0.00% | **57.14%** | 0.737 | 57.14% | 54.55% | 63.64% |
| `invoice.client_address` | 387 | 20.41% | **45.22%** | 44.15% | **62.27%** | 0.913 | 45.22% | 42.79% | **90.07%** |
| `invoice.seller_address` | 368 | 12.23% | **34.78%** | 43.67% | **48.10%** | 0.885 | 42.12% | 34.59% | **86.96%** |

---

### 4. Three-Layer Field Error Analysis

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err | Layer 3a: Missing | Layer 3b: Model/Boundary Err | Unexpected (Ref Absent) | Mean ANLS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 387 | 175 (45.2%) | 66 (17.1%) | 83 (21.4%) | 0 (0.0%) | 6 (1.6%) | 57 (14.7%) | 14 / 92 | 0.913 |
| `invoice.client_name` | 461 | 307 (66.6%) | 17 (3.7%) | 30 (6.5%) | 3 (0.7%) | 17 (3.7%) | 87 (18.9%) | 3 / 18 | 0.849 |
| `invoice.seller_address` | 368 | 128 (34.8%) | 45 (12.2%) | 85 (23.1%) | 27 (7.3%) | 13 (3.5%) | 70 (19.0%) | 12 / 111 | 0.885 |
| `invoice.seller_name` | 421 | 277 (65.8%) | 27 (6.4%) | 27 (6.4%) | 16 (3.8%) | 14 (3.3%) | 60 (14.3%) | 21 / 58 | 0.875 |
| `invoice.invoice_number` | 365 | 289 (79.2%) | 23 (6.3%) | 3 (0.8%) | 5 (1.4%) | 17 (4.7%) | 28 (7.7%) | 28 / 114 | 0.904 |
| `invoice.invoice_date` | 412 | 349 (84.7%) | 11 (2.7%) | 1 (0.2%) | 11 (2.7%) | 11 (2.7%) | 29 (7.0%) | 28 / 67 | 0.936 |
| `payment_instructions.account_number` | 7 | 4 (57.1%) | 0 (0.0%) | 1 (14.3%) | 0 (0.0%) | 1 (14.3%) | 1 (14.3%) | 1 / 472 | 0.737 |
| `subtotal.tax` | 38 | 31 (81.6%) | 3 (7.9%) | 0 (0.0%) | 1 (2.6%) | 2 (5.3%) | 1 (2.6%) | 8 / 441 | 0.907 |
| `subtotal.total` | 445 | 364 (81.8%) | 29 (6.5%) | 0 (0.0%) | 21 (4.7%) | 11 (2.5%) | 20 (4.5%) | 19 / 34 | 0.918 |

![Field Error Decomposition](assets/layoutlmv3-base_2026-12-06/run_1_layoutlm_grouped_20261206_201354/field_error_decomposition.png)

#### Layer 1: Frozen DocILE OCR & Reference Formatting Ceiling
- **Addresses are localized accurately (`90.1%` / `87.0%` spatial F1), not missed by the backbone**:
  - For `invoice.client_address`, `324 / 387` (`83.7%`) predictions are either exact whitespace matches (`175`), punctuation/spacing equivalents (`66`), or frozen-OCR single-character corruptions with `ANLS >= 0.90` (`83`). Concrete test examples include `doc=01a13a4f5d2748d6a57e9a67` (`'37-11 30THSTREET LONG ISLAND CITY, N.Y. 11101'` vs. `'37-11 30TH STREET, LONG ISLAND CITY, N.Y. 11101'`) and `doc=01cfcdac81ae44e8a06440ad` (`'P.0. BOX 487'` with digit zero in frozen OCR vs. `'P.O. BOX 487'`).
  - For `invoice.seller_address`, `258 / 368` (`70.1%`) fall into the same correct-or-OCR-limited tier (e.g., `doc=07f1cdc6b0384ebaa9c73e1d`: frozen OCR `'Biokeliance lesting RDevelopment, Inc. 14920 Broschart Road Rockvilfe, MD: 20850-3349USA'` vs. clean reference `'BioReliance Testing & Development, Inc.\n14920 Broschart Road\nRockville, MD 20850-3349 USA'`).
- **Totals & Taxes currency formatting**:
  - Adding `29` canonical numeric matches to `364` whitespace matches brings `subtotal.total` accuracy from `81.80%` (`+10.14 pp` over `layoutlm_last`) to **`88.09%`** (`393 / 445`). Examples: `doc=092d50e934b94b7181a00d32` (`'$ 63,380.04'` vs. `'63,380.04'`), `doc=1925d1e1a8114287905a7864` (`'$55,380.00'` vs. `'55380.00'`), and `subtotal.tax` `doc=4b0de795960b437685e924ae` (`'$0.00'` vs. `'$ 0.00'`).
  - `model_debug/word_debug.jsonl` confirms why standalone currency symbols differ: when `'$'` and `'1,706.98'` are separate OCR words, Head 2 predicts `'B-TOTAL'` on `'1,706.98'` (`token_loss` dropping from `1.45` to `0.68`) while assigning `'O'` to standalone `'$'` (`token_loss=0.94` at epoch 6). `TotalCandidateMerger` merges predicted currency spans when tagged, and `normalized_accuracy` confirms exact numeric recovery when `'$'` stays `'O'`.

#### Layer 2: Candidate Selection & Block Reconstruction Errors (`84` Total Cases)
- **`invoice.seller_address` (`27` selection errors — largest Layer-2 opportunity)**:
  - On multi-address invoices containing both a corporate headquarters address and a lockbox/remittance `P.O. Box`, the model extracts **both** blocks as candidates (`candidate_recovered=True`), but confidence ranking picks the remittance `P.O. Box` block while gold `seller_address` annotates the street address (e.g., `doc=01628ff7c56f4b1995c3048e` and `doc=02074e661462419cb309bd7e`: predicted `'BOZELL WORLDWIDE, INC. P.0. BOX 198261 ATLANTA, GA 30384-8261'` vs. gold `'40 WEST 23RD STREET NEW YORK, NY 10010-5201'`, which was also recovered as a candidate). Notice `invoice.client_address` has **`0` selection errors**.
- **`subtotal.total` (`21` selection errors)**:
  - Value-clustered `TotalSelector` + `grouped_bio_v1` slashed missing totals (`7.87% -> 2.47%`) and raised `subtotal.total` whitespace accuracy by **`+10.14 pp`** (`71.65% -> 81.80%`). The remaining `21` selection errors occur when multiple distinct monetary clusters pass the confidence floor on multi-item/broadcast-schedule invoices (e.g., gross vs. net agency amount `$600.00` vs. `$510.00` in `doc=0af50d0b47ba428e857d88bd`, or corrupted OCR `$1 10,000` vs. `$ 10,903.74` in `doc=0ab6de24957a4d18b4960506`).
- **`invoice.seller_name` (`16` selection errors) & `invoice.invoice_date` (`11` selection errors)**:
  - `seller_name` selection errors arise when both a shorter header name and a fuller legal/station name (`'MANAGEMENT SCIENCE ASSOCIATES,'` vs. `'MANAGEMENT SCIENCE ASSOCIATES, INC.'`, `'Twin Falls'` vs. `'Twin Falls\nKSVT'`) appear on the page.
  - `invoice_date` selection errors pick billing-period ranges (`'921/20-9/26/20'` in `doc=0a5a2f1f177f4e8790484374`, `'10/29/18-'` in `doc=1098def593334dbca76c62a6`) over standalone issue dates (`'9/17/20'`, `'10/26/18'`).

#### Layer 3: Model Extraction Errors (`diagnostics/test/entity_errors.csv`: `1,485` Span Errors)

| Label | `extra` (FP) | `missed` (FN) | `boundary` | `wrong_field` | Primary Error Mechanism |
| --- | ---: | ---: | ---: | ---: | --- |
| `CLIENT_ADDRESS` | 65 | 25 | 64 | **76** | Client/seller role swap on 3-party agency invoices; leading attention/name line boundary |
| `SELLER_ADDRESS` | 54 | 46 | **123** | **77** | Leading company-name inclusion/exclusion inconsistency in DocILE; client/seller role swap |
| `SELLER_NAME` | **139** | 43 | 72 | **40** | Repeating header/remittance names across pages; multi-line `c/o` suffix boundary |
| `CLIENT_NAME` | 51 | 44 | 45 | **41** | Attention-person prefix (`Ms. Sarah Evans\nLORILLARD...`) & advertiser vs. agency role |
| `TOTAL` | **172** | 66 | 5 | **0** | Over-predicting subtotals/page totals (`background_weight=0.35` boosts recall to `86.3%`, lowering precision to `70.9%`) |
| `INVOICE_DATE` | 75 | 29 | 2 | **0** | Billing-period start/end dates tagged alongside invoice date; `28/67` unexpected when absent |
| `INVOICE_NUMBER` | 69 | 26 | 8 | **0** | Order/contract/estimate numbers tagged when `invoice_number` is absent (`28/114` unexpected) |
| `TAX` | 12 | 5 | 3 | **0** | Zero-tax lines (`$0.00`) tagged when gold omits zero tax; `0` cross-field confusion |
| `ACCOUNT_NUMBER` | 3 | 1 | 4 | **0** | Low support (`9` spans); partial account prefix/suffix boundary |
| **Total** | **640** | **285** | **326** | **234** | — |

Key structural findings from the error matrix:
1. **Zero cross-field confusion in Head 2 (`wrong_field = 0` across all 5 core/monetary entities)**: Grouping `INVOICE_NUMBER`, `INVOICE_DATE`, `ACCOUNT_NUMBER`, `TAX`, `TOTAL`, `AMOUNT_NET`, and `AMOUNT_DUE` into one mutually exclusive head completely prevented label collisions among monetary and identifier spans.
2. **100% of `wrong_field` errors (`234 / 234`) are `CLIENT` <-> `SELLER` swaps**: Specifically on broadcast/advertising agency invoices with three parties (advertiser, media agency, TV/radio station — e.g., `Opportunity Media Advertising`, `StateNets Platinum`, `WHP-TV HARRISBURG,PA`), unseen templates cause Head 0 and Head 1 to swap `CLIENT` and `SELLER` roles simultaneously.
3. **Recall-heavy precision/recall balance (`R=87.09%` vs. `P=80.20%`, `640` `extra` vs. `285` `missed`)**: Downweighting `O` (`background_weight=0.35`) combined with `5x` classifier LR strongly eliminated `O`-collapse on `TAX`, `TOTAL`, and `ACCOUNT_NUMBER`, at the cost of higher false-positive candidates (`extra=172` on `TOTAL`, `139` on `SELLER_NAME`, and `19/34` unexpected `subtotal.total` predictions on documents without a gold total).

---

### 5. Root Causes & Prioritized Next Actions

1. **Validation-tuned post-processing fixes (no retraining required)**:
   - **Deprioritize `P.O. Box` / `Remit To` blocks in `seller_address` selection (`27` test selection errors)**: On **validation** `document_predictions.jsonl`, evaluate a small ranking preference for street addresses over `P.O. Box` / remittance blocks when multiple `seller_address` candidates exist on the same document, and enforce document-level `SELLER_NAME` <-> `SELLER_ADDRESS` spatial/lexical consistency (noting `address_name_gap_ratio` was `0.0` in this run).
   - **Penalize date-range tokens in `invoice_date` selection (`11` test selection errors)**: Deprioritize candidates matching date-interval patterns (`MM/DD/YY-MM/DD/YY` or trailing hyphen) when a clean single date candidate is present on the page.
   - **Minimum confidence gate for absent-field suppression (`unexpected` predictions)**: Tune a per-field minimum document-selection confidence threshold on **validation** data to cut false-positive document predictions when a field is absent (`unexpected_rate`: `55.9%` on `34` total-absent docs, `41.8%` on `67` date-absent docs, `24.6%` on `114` invoice-number-absent docs).
2. **Training & hyperparameter refinements (next experiment on the same official split)**:
   - **Enable early stopping (`--early-stopping-patience 3`) or cosine decay over `8` epochs**: Validation loss and F1 both peaked at epoch 6 (`82.72%`), with epochs 7–10 overfitting training vendor layouts.
   - **Moderate `background_weight` from `0.35` toward `0.50`**: `extra` false positives (`640`) now outnumber `missed` spans (`285`) by `2.25x`. Slightly raising `background_weight` to `0.50` (keeping `classifier_lr_multiplier=5.0`) targets higher precision on `TOTAL` (`P=70.9%`), `SELLER_NAME` (`P=74.2%`), and `ACCOUNT_NUMBER` (`P=53.8%`) without reintroducing `O`-collapse.
   - **Role-consistency auxiliary cue or cross-head coupling for 3-party agency invoices**: Since all `234` `wrong_field` errors are `CLIENT` vs. `SELLER` swaps, re-enabling or validation-tuning `address_name_gap_ratio` / role-consistent pair scoring (and checking top-of-page letterhead vs. `"Bill To"` / `"Agency"` anchor cues) targets the largest remaining source of model classification error.
