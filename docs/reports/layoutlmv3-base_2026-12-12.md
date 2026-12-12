# layoutlmv3-base — Training Analysis (2026-12-12)

## Run 1: `layoutlm_grouped_v3`

### 1. Run Metadata & Experimental Comparability

- **Artifact directory**: `data/interim/layoutlm_grouped_v3`
- **Direct baseline (apples-to-apples split)**: `data/interim/layoutlm_grouped_v2_20261207_102745` (`v2`, 2026-12-07)
- **Model & architecture (`Stage 3`)**: `microsoft/layoutlmv3-base` (`classifier_mode=grouped`, `classifier=grouped_bio_v1`), `use_crf=true` (`GroupedBIOCRF` over 3 heads of `[9, 9, 25]` local BIO classes = `43` global labels with 11 auxiliary distractor fields), `party_adapter` enabled on Heads 0 and 1, `classifier_dropout=0.20`, training-only `bbox_jitter=8`
- **Optimization & schedule**: `num_epoch=10` (stopped early after epoch `7` with `early_stopping_patience=3`), **`batch_size=32`** (up from `16` in `v2`; `267` steps/epoch vs `533` in `v2`), `max_length_tokens=512`, `window_stride=128`, `learning_rate=2e-05`, `classifier_lr_multiplier=2.5`, `lr_scheduler=cosine`, `weight_decay=0.02`, `warmup_ratio=0.1`, per-head `O` weights `(0.45, 0.60, 0.45)` (down from uniform `0.60` on Heads 0 and 2), `checkpoint_metric=document_hybrid`, `random_seed=42`
- **Decoder & selection (`prediction_contract` v4)**: `decoder=grouped_bio_crf`, `min_selection_confidence=0.0` (down from `0.45` in `v2`), cross-page strict token-subsequence pruning (`-0.15` confidence tolerance), street-over-remittance `invoice.seller_address` penalty (`-0.10`), single-date preference on `invoice.invoice_date` (`-0.20`), and `TotalSelector` clustering
- **Comparability checks**:
  1. **Cohort & split identity vs. `v2` (`True` — exact match)**: `5,394` accepted documents with identical split membership (`train=4,421`, `val=494`, `test=479`).
  2. **Epoch alignment (verified under `document_hybrid`)**: Best `document_hybrid` validation score (`0.65 * entity_f1 + 0.20 * candidate_recall + 0.15 * normalized_document_accuracy`) occurred at **epoch `4`** (`0.6895`, beating epoch `6`'s `0.6889` despite epoch `6` having slightly higher `validation_entity_f1` `0.8095` vs `0.8083`, because epoch `4` had `+2.43 pp` higher `validation_normalized_document_accuracy` `20.04%` vs `17.61%`). Both `output/test_metrics.json` and `diagnostics/test/` (`epoch=4`) come from the selected epoch-4 `best.pt`.
  3. **Contracts**: `metric_contract=ocr_word_field_window_strict_iob2_v1`, document `metric_contract=document_field_occurrence_whitespace_page_iou_0.5_v1`, `prediction_contract=v4`. Loss scale changed from per-token CrossEntropy (`~0.08–0.11`) to sequence-summed CRF NLL (`~6.90–14.14`) and is not directly comparable across `v2` and `v3`.
  4. **Low-support warning**: `ACCOUNT_NUMBER` has `9` gold spans across `7` test documents (`< 20` spans).

---

### 2. Training, Validation, and Gradient Dynamics

| Epoch | Optimizer Steps | Train Loss | Val Loss | Val Entity P | Val Entity R | Val Entity F1 | Val Cand Recall | Val WS Doc Acc | Val Norm Doc Acc | Val `document_hybrid` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 267 | 97.1213 | 14.1366 | 56.81% | 67.69% | 61.78% | 56.95% | 3.24% | 5.87% | 0.5242 |
| 2 | 534 | 9.4201 | 8.8632 | 75.29% | 78.67% | 76.94% | 64.31% | 7.29% | 11.34% | 0.6458 |
| 3 | 801 | 6.1628 | 7.3591 | **80.59%** | 80.29% | 80.44% | 64.18% | 7.09% | 12.35% | 0.6697 |
| **4** | **1,068** | **4.8945** | **7.1891** | **78.21%** | **83.64%** | **80.83%** | **67.03%** | **11.54%** | **20.04%** | **0.6895** |
| 5 | 1,335 | 4.0972 | 7.0806 | 77.68% | 81.13% | 79.37% | 66.14% | 10.12% | 17.81% | 0.6749 |
| 6 | 1,602 | 3.5018 | 7.6932 | 77.55% | **84.67%** | **80.95%** | **68.14%** | 10.53% | 17.61% | 0.6889 |
| 7 | 1,869 | 3.0592 | **6.9042** | 78.24% | 82.75% | 80.43% | 67.48% | 9.72% | 17.21% | 0.6836 |

- **Zero invalid BIO transitions**: `GroupedBIOCRF` enforced `invalid_bio_transitions = 0` (`0.0%`) across every validation epoch and on held-out test (`431,259` word-field decisions).
- **Severe step-budget reduction (`4.0x` fewer updates at `best.pt`)**: Doubling `batch_size` (`16 -> 32`) without scaling `learning_rate` halved updates per epoch (`533 -> 267`), and early stopping restored epoch `4` (`1,068` updates) versus epoch `8` (`4,264` updates) in `v2`. At an equal step budget (`1,068` steps vs `1,066` steps at `v2` epoch 2), `v3` actually led `v2` (`80.83%` vs `79.03%` val entity F1; `20.04%` vs `16.40%` val normalized doc accuracy), showing the model stopped far short of convergence.
- **Gradient-clipping saturation & frozen CRF transitions (`model_debug/training_hooks.jsonl` & `best.pt`)**:
  - Sequence-summed CRF NLL produced raw pre-clip gradient norms of median **`22.61` (max `2,292.0`)** on `classifier.weight` and median **`8.19` (max `572.5`)** on `encoder.layer.11`, causing `clip_grad_norm_(max_norm=1.0)` to rescale gradients down by `25x–2,000x` on every step (`post_clip` median `0.267` and `0.100`).
  - In `app/pipelines/layoutlm/training.py`, `name.startswith("classifier.")` excluded both new randomly initialized modules — `crf.transitions.{0,1,2}` and `party_adapter.*` — from `classifier_lr_multiplier=2.5`, placing them at backbone LR (`2e-05`) and applying `weight_decay=0.02` to 2D `crf.transitions`. In `best.pt`, learned CRF transitions remained almost identically zero (`std = 0.0024–0.0030`, values within `[-0.0164, +0.0120]`).

![Learning Curves](assets/layoutlmv3-base_2026-12-12/run_1_layoutlm_grouped_v3/learning_curves.png)

---

### 3. Held-Out Test Metrics (Epoch 4 Checkpoint vs. `v2` Epoch 8, Identical `n = 479` Split)

#### 3.1 Per-Entity Strict BIO Scores

| Entity | `v3` Precision | `v3` Recall | `v3` Strict F1 | `v2` Strict F1 | Delta F1 (`v3 - v2`) | Delta Precision | Delta Recall | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` *(Head 1, `O=0.60`)* | 85.83% | 89.16% | **87.46%** | 87.67% | -0.21 pp | **+0.04 pp** | -0.47 pp | 849 |
| `INVOICE_NUMBER` *(Head 2, `O=0.45`)* | 82.54% | 88.66% | **85.49%** | 88.79% | -3.30 pp | -3.55 pp | -3.01 pp | 432 |
| `INVOICE_DATE` *(Head 2, `O=0.45`)* | 77.30% | 89.90% | **83.13%** | 90.55% | **-7.42 pp** | **-10.20 pp** | -3.91 pp | 485 |
| `SELLER_ADDRESS` *(Head 1, `O=0.60`)* | 82.28% | 81.37% | **81.82%** | 82.35% | -0.53 pp | **-0.07 pp** | -0.98 pp | 816 |
| `ACCOUNT_NUMBER` *(Head 2, low support)* | 100.00% | 66.67% | **80.00%** | 63.64% | **+16.36 pp** | +46.15 pp | -11.11 pp | 9 |
| `CLIENT_NAME` *(Head 0, `O=0.45`)* | 78.86% | 79.44% | **79.15%** | 85.47% | **-6.32 pp** | **-8.26 pp** | -4.45 pp | 540 |
| `TOTAL` *(Head 2, `O=0.45`)* | 68.64% | 84.44% | **75.72%** | 79.89% | **-4.17 pp** | **-7.32 pp** | +0.20 pp | 495 |
| `SELLER_NAME` *(Head 0, `O=0.45`)* | 75.28% | 74.22% | **74.75%** | 78.95% | -4.20 pp | -1.25 pp | **-7.30 pp** | 644 |
| `TAX` *(Head 2, `O=0.45`)* | 58.73% | 82.22% | **68.52%** | 78.35% | **-9.83 pp** | **-14.35 pp** | -2.22 pp | 45 |
| **Micro Avg** | **78.88%** | **83.62%** | **81.18%** | **84.46%** | **-3.28 pp** | **-3.82 pp** | **-2.68 pp** | **4,315** |
| **Macro Avg** | **78.83%** | **81.79%** | **79.56%** | **81.74%** | **-2.18 pp** | **+0.13 pp** | **-3.69 pp** | **4,315** |
| **Field-Word Micro / Macro F1** | 87.32% | 91.42% | **89.32% / 83.01%** | 91.44% / 87.94% | **-2.12 / -4.93 pp** | -3.17 pp | -1.00 pp | 15,948 words |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-12/run_1_layoutlm_grouped_v3/entity_f1.png)

#### 3.2 Document-Level & Occurrence Metrics

- **Aggregate page-level occurrence matching (`IoU >= 0.5`)**:
  - Text + spatial occurrence F1: **`56.20%`** (`-2.05 pp` vs `v2` `58.25%`; P=`53.63%`, R=`59.03%`).
  - Spatial-only occurrence F1: **`76.23%`** (`-2.89 pp` vs `v2` `79.12%`; P=`72.74%`, R=`80.07%`).
  - Candidate recall: **`65.77%`** (`1,910 / 2,904` expected document fields).
  - Fuzzy name/address occurrence F1: **`67.74%`** (`-2.78 pp` vs `v2` `70.52%`).
- **Complete-document JSON accuracy (`479` documents)**:
  - Exact JSON: **`2.92%`** (`v2`: `3.34%`, `-0.42 pp`), Whitespace JSON: **`8.56%`** (`v2`: `9.39%`, `-0.83 pp`), Normalized JSON: **`16.91%`** (`v2`: `17.75%`, `-0.84 pp`).

| Document Field | Expected | `v3` WS Acc | `v2` WS Acc | `v3` Norm Acc | `v2` Norm Acc | Delta Norm Acc | `v3` Missing (`v2`) | `v3` Unexpected (`v2`) | Spatial Occ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subtotal.tax` | 38 | **81.58%** | 81.58% | **94.74%** | 92.11% | **+2.63 pp** | 2 (2) | 13 (8) | 66.67% |
| `subtotal.total` | 445 | **81.12%** | 81.35% | **87.42%** | 87.19% | **+0.23 pp** | **24** (26) | 23 (19) | 73.02% |
| `invoice.invoice_date` | 412 | **81.55%** | 85.68% | **84.95%** | 88.83% | -3.88 pp | 16 (12) | **38** (27) | 77.79% |
| `invoice.invoice_number` | 365 | **75.34%** | 78.36% | **81.10%** | 84.38% | -3.28 pp | **38** (24) | 31 (29) | 77.68% |
| `invoice.seller_name` | 421 | **60.33%** | 63.90% | **68.41%** | 71.50% | -3.09 pp | **29** (15) | **14** (18) | 69.52% |
| `invoice.client_name` | 461 | **60.52%** | 65.73% | **64.21%** | 69.41% | -5.20 pp | **44** (36) | 4 (4) | 66.67% |
| `payment_instructions.account_number` | 7 | **57.14%** | 57.14% | **57.14%** | 57.14% | 0.00 pp | 3 (1) | **0** (1) | **80.00%** |
| `invoice.client_address` | 387 | **39.79%** | 44.44% | **55.81%** | 61.24% | -5.43 pp | 10 (9) | 12 (9) | 89.86% |
| `invoice.seller_address` | 368 | **35.33%** | 38.04% | **51.63%** | 55.71% | -4.08 pp | 14 (10) | 17 (15) | 84.19% |

---

### 4. Three-Layer Field Error Analysis & Root-Cause Diagnosis

| Field | Expected | Layer 0: WS Match | Layer 1a: +Format/Num Eq | Layer 1b: +ANLS>=0.90 | Layer 2: Selection Err (`v2 -> v3`) | Layer 3a: Missing (`v2 -> v3`) | Layer 3b: Model/Boundary Err | Unexpected (`v2 -> v3`) | Mean ANLS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `invoice.client_address` | 387 | 154 (39.8%) | 62 | 81 | **0** (`1 -> 0`) | **10** (`9 -> 10`) | **80** (`60 -> 80`) | **12** (`9 -> 12`) | 0.889 |
| `invoice.client_name` | 461 | 279 (60.5%) | 17 | 31 | **3** (`2 -> 3`) | **44** (`36 -> 44`) | **87** (`76 -> 87`) | **4** (`4 -> 4`) | 0.793 |
| `invoice.seller_address` | 368 | 130 (35.3%) | 54 | 83 | **28** (`16 -> 28`) | **14** (`10 -> 14`) | 59 (`53 -> 59`) | **17** (`15 -> 17`) | 0.883 |
| `invoice.seller_name` | 421 | 254 (60.3%) | 30 | 20 | **29** (`17 -> 29`) | **29** (`15 -> 29`) | 59 (`65 -> 59`) | **14** (`18 -> 14`) | 0.806 |
| `invoice.invoice_number` | 365 | 275 (75.3%) | 21 | 3 | **5** (`4 -> 5`) | **38** (`24 -> 38`) | 23 (`27 -> 23`) | **31** (`29 -> 31`) | 0.855 |
| `invoice.invoice_date` | 412 | 336 (81.6%) | 13 | 0 | **11** (`5 -> 11`) | **16** (`12 -> 16`) | 36 (`28 -> 36`) | **38** (`27 -> 38`) | 0.920 |
| `payment_instructions.account_number` | 7 | 4 (57.1%) | 0 | 0 | **0** (`0 -> 0`) | **3** (`1 -> 3`) | 0 (`1 -> 0`) | **0** (`1 -> 0`) | 0.571 |
| `subtotal.tax` | 38 | 31 (81.6%) | 5 | 0 | **0** (`0 -> 0`) | **2** (`2 -> 2`) | 0 (`1 -> 0`) | **13** (`8 -> 13`) | 0.922 |
| `subtotal.total` | 445 | 361 (81.1%) | 30 | 0 | **10** (`14 -> 10`) | **24** (`26 -> 24`) | 20 (`20 -> 20`) | **23** (`19 -> 23`) | 0.901 |

![Field Error Decomposition](assets/layoutlmv3-base_2026-12-12/run_1_layoutlm_grouped_v3/field_error_decomposition.png)

| Label | `v3` `extra` (`v2`) | `v3` `missed` (`v2`) | `v3` `boundary` (`v2`) | `v3` `wrong_field` (`v2`) |
| --- | ---: | ---: | ---: | ---: |
| `CLIENT_ADDRESS` | 50 (42) | 40 (23) | **46** (69) | 81 (80) |
| `SELLER_ADDRESS` | 53 (52) | **39** (49) | 121 (106) | 82 (81) |
| `SELLER_NAME` | **90** (101) | 74 (57) | 118 (85) | 41 (37) |
| `CLIENT_NAME` | 65 (29) | 69 (55) | 51 (33) | 41 (37) |
| `TOTAL` | 185 (128) | **73** (75) | 9 (7) | 1 (0) |
| `INVOICE_DATE` | 125 (65) | 49 (30) | **0** (0) | 3 (0) |
| `INVOICE_NUMBER` | 77 (62) | 42 (34) | 8 (4) | 3 (0) |
| `TAX` | 23 (11) | 6 (5) | 5 (5) | **0** (0) |
| `ACCOUNT_NUMBER` | **0** (3) | 3 (1) | **0** (4) | **0** (0) |
| **Total** | **668** (493) | **395** (329) | **358** (313) | **252** (235) |

#### Five Confirmed Causes Why `v3` Did Not Beat `v2`

1. **`4.0x` Fewer Gradient Steps (`1,068` vs `4,264`) + `100x` Summed CRF Gradient Clipping Undertrained the Backbone and Heads**:
   - Raising `batch_size` from `16` to `32` at `learning_rate=2e-05` cut steps/epoch from `533` to `267`, and early stopping selected epoch `4` (`1,068` updates vs `4,264` in `v2`).
   - Simultaneously, `GroupedBIOCRF.negative_log_likelihood` sums token losses across each ~250-word window rather than normalizing by supervised token count, magnifying raw gradients ~100x (`classifier.weight` median norm `22.61`, max `2,292.0`) and saturating `clip_grad_norm_(max_norm=1.0)` on every step.
2. **Optimizer Parameter-Group Bug Left `crf.transitions` Nearly Zero (`std = 0.0025`) and Undertrained `party_adapter`**:
   - `LayoutLMTraining.train` only gives `classifier_lr_multiplier=2.5` (`5e-05`) to parameters matching `name.startswith("classifier.")`. Both `crf.transitions.*` and `party_adapter.*` fell into the `2e-05` backbone group with `weight_decay=0.02` on 2D tensors, shrinking `crf.transitions` toward zero (`[-0.0164, +0.0120]`). The CRF eliminated all invalid `I-*` tags (`CLIENT_ADDRESS` boundary errors fell `69 -> 46`, `-23`), but learned almost no transition weights.
3. **Uncalibrated CRF Emission Softmax Broke Fixed Stage-2 Selection Penalties (`Selection Err` Jumped `59 -> 86`) and `min_selection_confidence=0.0` Admitted `54` Low-Confidence `unexpected` Predictions**:
   - `FieldWindow.from_batch` computes confidence via `logits.softmax(dim=-1)` on raw CRF emission potentials rather than CRF token marginals. Across test entities, median confidence collapsed from **`0.9915` in `v2` (`0.5% < 0.45`)** to **`0.5640` in `v3` (`26.3% < 0.45`)**.
   - Large emission-softmax variance (`±0.20–0.30`) overrode the fixed `-0.10` remittance and `-0.20` date-range penalties:
     - On `invoice.seller_address`, `candidate_recovered` actually *rose* `156 -> 158 (+2)`, yet `Selection Err` jumped **`16 -> 28 (+12)`** (e.g., `02074e661462419cb309bd7e`: street `'40 WEST 23RD STREET...'` scored `0.5105` vs lockbox `'BOZELL WORLDWIDE, INC. P.0. BOX 198261...'` at `0.7078 - 0.10 = 0.6078`).
     - On `invoice.invoice_date`, `Selection Err` doubled **`5 -> 11 (+6)`** (`0a5a2f1f177f4e8790484374`: `'921/20-9/26/20'` scored `0.9708 - 0.20 = 0.7708 > 0.6644` for `'9/17/20'`).
     - On `invoice.seller_name`, `Selection Err` jumped **`17 -> 29 (+12)`** (`0cfdc8b6d1d04849b34026ba`: `'WOGB-FM'` beat `'Cumulus-Green Bay'`; `1925d1e1a8114287905a7864`: software footer `'WideOrbit Inc.'` beat `'KGMB TV'`).
   - Setting `min_selection_confidence=0.0` admitted **`54` `unexpected` predictions with max entity confidence `< 0.45`** (`13` `seller_address`, `11` `client_address`, `10` `seller_name`, `9` `invoice_number`, `4` `tax`, `3` `invoice_date`), accounting for the entire `130 -> 152 (+22)` `unexpected` increase.
4. **Lowering `O` Weight (`0.60 -> 0.45`) on Heads 0 and 2 Caused `+175` `extra` False Positives While Head 1 (`O = 0.60`) Held Precision**:
   - Head 1 kept `O = 0.60` and held test precision flat (`CLIENT_ADDRESS` `85.79% -> 85.83%`, `SELLER_ADDRESS` `82.35% -> 82.28%`).
   - Heads 0 and 2 dropped `O` to `0.45` and suffered sharp precision drops: `INVOICE_DATE` `-10.20 pp` (`+60` `extra`), `TAX` `-14.35 pp` (`+12` `extra`), `CLIENT_NAME` `-8.26 pp` (`+36` `extra`), `TOTAL` `-7.32 pp` (`+57` `extra`), and `INVOICE_NUMBER` `-3.55 pp` (`+15` `extra`).
5. **Expanded Auxiliary Distractors Mapped Borderline Public Spans to `O` (`missing` Rose `135 -> 180`) & Duplicate Agency Headers Merged into `client_address`**:
   - All `31` `unexpected` `invoice.invoice_number` predictions on test (`29` in `v2`) come from **unannotated OCR tokens** (not DocILE `field_extractions` `order_id`), while expanding Head 2 (`15 -> 25` classes) and Heads 0/1 (`5 -> 9` classes) caused borderline public spans predicted as auxiliary tags to collapse to `O` via `map_public_labels`, increasing `missing` on `invoice_number` (`24 -> 38`, `+14`), `seller_name` (`15 -> 29`, `+14`), and `client_name` (`36 -> 44`, `+8`).
   - On `invoice.client_address` (`WS` `172 -> 154`), adjacent agency header lines on broadcast invoices were both tagged `CLIENT_ADDRESS` and merged by `address_gap_ratios=6.0` into duplicated prefixes (`'Katz Media Group\nKatz Media Group\n125 West 55th Street...'` on `00c87916e4a44197b45b0f8b`, `0cfdc8b6d1d04849b34026ba`, `226875479d0f40caa4b714da`).

---

### 5. Prioritized Next Actions

1. **Normalize CRF Loss by Supervised Token Count & Fix Optimizer Parameter Groups (`app/extraction/layoutlm/crf.py`, `app/pipelines/layoutlm/training.py`)**:
   - Divide each sequence's CRF token loss sum by its active word length (`token_losses.sum(dim=1) / lengths`) so CRF loss and gradients match per-token CrossEntropy scale (`~0.05–0.85`) and `clip_grad_norm_(1.0)` only clips true spikes.
   - Include `party_adapter.*` and `crf.*` in the `classifier_lr_multiplier` group (or give `crf.transitions` `5x–10x` LR with **`weight_decay=0.0`** so transition potentials actually train).
   - Restore the `~4,000–5,300` optimizer-step budget: either run `batch_size=16` (`num_epoch=10`), or with `batch_size=32` scale `learning_rate=3e-05` and `num_epoch=16` (`early_stopping_patience=4`).
2. **Compute True CRF Forward-Backward Token Marginals for `FieldWindow` Confidence & Deduplicate Identical Adjacent Address Lines**:
   - Replace `logits.softmax(dim=-1)` in `FieldWindow.from_batch` (when `crf is not None`) with exact linear-chain CRF marginal probabilities `P(y_t = c | x)` from forward + backward log-potentials so candidate confidences are calibrated `[0, 1]` posteriors and Stage-2 `-0.10` / `-0.20` selection rules work reliably (**can be validated offline on `v3` `best.pt` without retraining**).
   - Deduplicate consecutive identical lines when assembling multi-line `client_address` / `seller_address` blocks (fixes the `'Katz Media Group\nKatz Media Group...'` broadcast-invoice regressions offline) and restore a modest `min_selection_confidence` (`~0.35–0.45`) once marginals are calibrated.
3. **Restore `O` Weight to `0.60` on Heads 0 and 2 & Prune Low-Value Auxiliary Distractors**:
   - Restore uniform `0.60` `O` weight across all 3 heads (`(0.60, 0.60, 0.60)`) to eliminate the `+175` `extra` FP surge on `INVOICE_DATE`, `TOTAL`, `CLIENT_NAME`, and `TAX`.
   - Keep `amount_total_net` and `amount_due` (proven `0` `wrong_field` in `v2`), and ablate or drop `order_id` / `customer_id` / `customer_other_*` distractors that did not reduce unannotated `unexpected` `invoice_number` spans (`29 -> 31`) while absorbing `+36` real `invoice_number`, `seller_name`, and `client_name` spans into `O`.
