# layoutlmv3-base — Training Analysis (2026-12-18)

## Run 1: `layoutlm_items_v3_20261218_120411`

**Keep the Dec 17 weights frozen and retain single-anchor description preservation.** The Dec 18 run trained a new model from the same pretrained backbone. It matched **929 of 1,778** test rows, the same count as Dec 17. Mean document row F1 changed from 51.04% to **50.83%** (−0.22 percentage points, or pp). The paired 95% interval includes zero. Strict entity F1 fell from 81.74% to **81.10%**, mainly because description precision fell.

On the Dec 18 **validation** cells alone, preservation recovered **43 complete rows** and raised mean row F1 by **2.57 pp**. The test comparison also changes weights and the confidence cutoff. It cannot measure the effect of this rule alone. The [next plan](../plans/layoutlm-items-validation-replay.md) fixes the replay checks and makes the row failure audit use the same matching rule as the evaluator.

### 1. Run metadata and comparability

| Evidence | Dec 17 control | Dec 18 repeat |
| --- | --- | --- |
| Local run under `data/interim/` | [`layoutlm_items_v3_20261217_193902`](layoutlmv3-base_2026-12-17.md#run-2-layoutlm_items_v3_20261217_193902) | `layoutlm_items_v3_20261218_120411` |
| Start and selection | Pretrained backbone, epoch 10 of 10 | Pretrained backbone, epoch 10 of 10 |
| Best validation hybrid score | 0.639180 | 0.651180 |
| SHA-256 prefix of `output/best.pt` | `f964f8dbcf9e` | `cf86c7a22256` |
| Prediction contract for validation and test | v2, split description lines | v3, preserve a span with at most one numeric anchor |
| Epoch 10 cutoff → calibrated cutoff | 0.35 → 0.30 | 0.35 → 0.40 |
| CRF background bias after calibration | [0, 0, 0] | [0, 0, 0] |

Both `output/config.json` files agree except for paths. They specify `microsoft/layoutlmv3-base`, grouped BIO with three CRF heads, batch size 16, 512 tokens, stride 128, no XY-cut, seed 42, official split, 50% minimum word coverage, CUDA, cosine schedule, learning rate 1.5e−5, classifier multiplier 2.5, dropout 0.20, box jitter 8, weight decay 0.02, warmup 0.10 and patience 5. The initial checkpoint is empty. The repeat spent 5,815.8 s in training, 205.1 s in calibration and 91.1 s in held-out evaluation. The recorded stages took 103.1 min plus 409.3 s for the separate source preparation. The log records a completed publish stage for [ClearML task 43c490daf8a64532a9a0962954614b0a](https://app.clear.ml/projects/1f8f45dbc586486a9554211cf68f2df0/tasks/43c490daf8a64532a9a0962954614b0a/output/log). Remote artifact contents were not checked.

**Checkpoint and metric checks.** In each run the model tensors in `best.pt` match `checkpoints/epoch_10.pt` exactly. The two runs have different tensor hashes. All 433 test prediction records and document scores identify epoch 10. The scores in `diagnostics/test/metrics.csv` and the per-document records in `document_metrics.jsonl` agree with `output/test_metrics.json`. The latter has no top-level epoch. Both use `ocr_word_field_window_strict_iob2_v1`, 683 windows, 94,142 OCR words, 282,426 head decisions and the same 4,563 public spans. The row contract and cutoff affect selected cells and rows. They do not determine the strict BIO score.

**Cohort.** Both accepted manifests have SHA-256 `24302c9b58d7d87315e076ec8adbf39857a3956960264dfac7ea7f2738612d4c`. They contain identical document IDs and partitions. Source preparation kept 4,890 of 5,680 documents. It excluded 723 official training and 67 official validation documents. The largest rejection group was annotations without assigned words (769 documents). The accepted split has 4,007 train, 450 internal validation and 433 official validation documents used as test.

The raw Parquet, project annotation converter and `DatasetsSplit._vendor_key` give zero common keys between train and internal validation. **234 of 433 test documents share 109 keys with train.** Missing sellers use a document key (487 train, 70 validation, 56 test). The official test subset is not vendor-disjoint. Both runs already evaluated these test IDs. Use the saved results for comparison only.

### 2. Training and validation dynamics

The selection score is 40% strict entity F1, 20% spatial F1 and 40% mean row F1. Epoch 10 maximized it. The loss minimum came five epochs earlier.

| Epoch | Train loss | Validation loss | Entity F1 | Spatial F1 | Row F1 | Description ANLS | Hybrid |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6561 | 0.1899 | 64.44% | 60.01% | 26.82% | 59.83% | 0.4851 |
| 5 | 0.0446 | 0.1113 | 77.95% | 74.01% | 42.85% | 71.99% | 0.6312 |
| 7 | 0.0321 | 0.1196 | 78.44% | 74.12% | 46.19% | 70.69% | 0.6467 |
| 8 | 0.0281 | 0.1237 | 78.08% | 74.12% | 45.53% | 73.72% | 0.6427 |
| 9 | 0.0251 | 0.1229 | 78.90% | 74.41% | 45.85% | 72.00% | 0.6478 |
| 10 | 0.0241 | 0.1227 | 79.02% | 74.93% | 46.31% | 72.61% | 0.6512 |

After epoch 5, training loss fell while validation loss rose. Row F1 still gained 3.45 pp, but only 0.12 pp after epoch 7. Description ANLS peaked at epoch 8. The late loss divergence and small gains give little support for extra epochs.

![Learning Curves](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/learning_curves.png)

#### Offline validation replay

Each export contains the same 450 validation IDs, 2,645 public reference rows and 302 documents with descriptions at epoch 10. I verified the saved rows against their recorded policy in every document. I then compared the two policies in memory on the same cells and auxiliary spans per run. Dec 18 uses a reconstructed split control. Neither source export was changed. Predictions use only model cells and predicted anchors. Reference data enters scoring after prediction.

| Validation cells | Policy | Complete / predicted | Mean row F1 | Description ANLS | Gain vs split, 95% interval | Documents up / down |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dec 17 | Split, saved | 1,097 / 2,639 | 44.05% | 70.00% | — | — |
| Dec 17 | Preserve | 1,140 / 2,635 | 46.66% | 71.83% | +2.61 pp [+1.40, +3.99] | 20 / 0 |
| Dec 18 | Split | 1,127 / 2,684 | 43.73% | 70.89% | — | — |
| Dec 18 | Preserve, saved | 1,170 / 2,678 | 46.31% | 72.61% | +2.57 pp [+1.39, +3.92] | 20 / 0 |

Preservation changed row output on 37 Dec 18 documents. Four single-row and 16 multi-row documents gained F1. Nineteen of the 20 improvements occurred on the same documents as Dec 17. This is a repeat on one cohort. With preservation enabled for both, the Dec 18 change is **−0.36 pp** [−2.46, +1.76]. More complete rows can coexist with lower mean F1 because each document has equal weight.

The in-memory comparison passed all five guardrails on both exports. It verified unchanged cells and auxiliary spans, unique fragment use and equal spatial F1 on raw boxes. The replay has no page-word input for the snapped spatial metric. On Dec 18 the two policies both matched 968/1,167 parseable unit prices and 1,315/1,645 parseable amounts. The corresponding Dec 17 counts were 972 and 1,234 with the same denominators.

![Paired changes with validation controls and the separate test comparison](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/row_f1_comparisons.png)

Against the saved Dec 18 rows, enabling both net-column omissions changed no documents. Adding `--description-geometry` changed 72, improved 10 and hurt 37. Row F1 fell 2.20 pp [−3.70, −0.79] to 44.10% and description ANLS fell to 67.79%. Keep both options off. Separately, filtering saved validation cells at the already selected 0.40 removed 16 amounts and seven unit prices. It changed eight documents, with two gains and two declines. Row F1 was 46.32% (+0.01 pp) and complete matches fell to 1,169. This check can remove saved cells only. It cannot recover cells below 0.35 or reproduce the full calibration objective.

**The standalone replay command failed on the real exports.** The in-memory results above do not constitute a successful CLI run.

| Export | Observed error | Cause |
| --- | --- | --- |
| Dec 17 | `Baseline control differs: unit_price recall` | The command requires 1,175 unit prices and 1,651 amounts. The recall method excludes 8 and 6 values that fail decimal parsing. |
| Dec 18 | `Baseline rows differ: 02214b3dc57148efa42d1b85` | The command compares preserved source rows with a split reconstruction. Its fixed totals also describe Dec 17 only. |

Six quantity references also fail parsing. These 20 validation values affect 16 rows in 13 documents. Examples include `N/A`, `Rate` and `$50.000.00`. Report raw and parseable support separately. A second issue affects the audit. On validation document `7ca6e58e3cfb48879dfc1005`, `RowFailureAudit` counts six complete matches and the evaluator counts seven. The audit maximizes matching fields alone. The evaluator gives priority to complete rows. All row tables below use the evaluator's assignment.

### 3. Held-out test metrics

These are the existing calibrated exports. Deltas use unrounded scores. Paired 95% intervals throughout use 10,000 resamples of documents with replacement, seed 42. The intervals omit training variance and dependence between documents from the same vendor.

| Measure | Dec 17 | Dec 18 | Change (pp) |
| --- | ---: | ---: | ---: |
| Strict entity precision | 80.72% | 79.17% | −1.55 |
| Strict entity recall | 82.77% | 83.13% | +0.35 |
| Strict entity F1 | 81.74% | 81.10% | −0.64 |
| Macro entity F1 | 82.24% | 81.79% | −0.45 |
| Description F1 | 78.96% | 76.22% | −2.74 |
| Numeric macro F1 | 83.33% | 83.64% | +0.31 |
| Mean row F1 | 51.04% | 50.83% | −0.22 [−2.50, +1.99] |
| Spatial occurrence F1, OCR-snapped boxes | 75.09% | 74.25% | −0.85 [−2.43, +0.62] |
| Spatial F1, raw reference boxes | 42.77% | 41.33% | −1.44 |
| Description mean ANLS, 298 documents | 75.92% | 75.08% | −0.84 [−3.28, +1.46] |
| Table region IoU | 47.18% | 47.71% | +0.54 |
| Exact row count | 328/433 (75.75%) | 341/433 (78.75%) | +3.00 |

#### Strict BIO scores from `test_metrics.json`

| Entity | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ITEM_AMOUNT_GROSS | 74.79% | 84.49% | 79.34% | 1141 |
| ITEM_DESCRIPTION | 76.27% | 76.17% | 76.22% | 1498 |
| ITEM_QUANTITY | 87.69% | 89.25% | 88.47% | 1014 |
| ITEM_UNIT_PRICE_GROSS | 80.39% | 86.04% | 83.12% | 910 |
| micro avg | 79.17% | 83.13% | 81.10% | 4563 |
| macro avg | 79.79% | 83.99% | 81.79% | 4563 |
| weighted avg | 79.26% | 83.13% | 81.10% | 4563 |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/entity_f1.png)


Description precision dropped from 80.18% to 76.27% and recall from 77.77% to 76.17%. The description gate reopened. Gross amount recall rose from 82.65% to 84.49%. Field-word micro and macro F1 were 83.44% and 83.80%. No invalid BIO transitions occurred.

#### Row counts and table length

The evaluator matches public rows one to one. It maximizes complete rows first, then matching fields. A complete row requires exact decimal equality, description ANLS ≥ 0.85 when present, and no extra public field. An empty pair scores 1. Mean document row precision and recall were 50.88% and 51.54%. Pooled F1 was 51.77% (929 matches, 1,811 predictions, 1,778 references). The target uses the mean document F1.

| Public reference rows | Documents | Dec 17 mean F1 | Dec 18 mean F1 | Dec 18 matched / predicted / reference |
| --- | ---: | ---: | ---: | ---: |
| 0 | 54 | 74.07% | 70.37% | 0 / 61 / 0 |
| 1–10 | 341 | 46.82% | 47.35% | 516 / 1,073 / 1,035 |
| 11–30 | 35 | 56.20% | 54.23% | 342 / 560 / 629 |
| 31+ | 3 | 57.03% | 54.94% | 71 / 117 / 114 |
| All nonempty | 379 | 47.76% | 48.04% | 929 / 1,750 / 1,778 |
| 1–15, short tables | 357 | 47.13% | 47.55% | 622 / 1,278 / 1,244 |

The last two rows overlap the length groups. Three long documents cannot establish a trend. The 1–10 group gained 13 matches, while the two longer groups lost 11 and 2. In total 33 documents gained 46 matches and 27 lost 46. Mean row F1 improved on 35 and fell on 37. The small gain on nonempty documents was offset by two fewer correct empty predictions (40 → 38). Count accuracy alone hides many errors.

#### Value occurrence and whole-document checks

These derived checks cover the four line-item fields. The invoice-body measures for addresses, account numbers, tax and invoice totals do not apply. For occurrences, match values once per document and field without row or spatial constraints. Use the same decimal and description rules. For document accuracy, require equal row counts and a complete one-to-one match under the specified comparison. Empty pairs pass.

| Derived measure | Dec 17 | Dec 18 |
| --- | ---: | ---: |
| Value occurrence P / R / F1 | 77.59% / 77.99% / 77.79% | 77.94% / 79.41% / 78.67% |
| Correct final values / predicted / expected | 3,314 / 4,271 / 4,249 | 3,374 / 4,329 / 4,249 |
| Candidate recall before grouping | 3,460 / 4,249 (81.43%) | 3,493 / 4,249 (82.21%) |
| All rows exact | 131 / 433 (30.25%) | 128 / 433 (29.56%) |
| All rows equal after whitespace cleanup | 137 / 433 (31.64%) | 133 / 433 (30.72%) |
| All rows pass decimal and ANLS rules | 174 / 433 (40.18%) | 174 / 433 (40.18%) |

### 4. Three-layer field error analysis

Of 4,249 expected values, **3,331 passed in their assigned rows**. Of these, 3,076 matched exactly, 17 more matched after whitespace cleanup and 238 more passed decimal comparison or ANLS. The remaining 918 include unassigned references. Strict span support differs because a value can cover several BIO spans.

| Field | Expected | Passed in row | Match elsewhere | No match, OCR passes | No match, OCR fails |
| --- | ---: | ---: | ---: | ---: | ---: |
| Description | 1,377 | 902 | 140 | 238 | 97 |
| Quantity | 821 | 734 | 43 | 33 | 11 |
| Gross unit price | 910 | 779 | 30 | 85 | 16 |
| Gross amount | 1,141 | 916 | 29 | 128 | 68 |
| **Dec 18** | **4,249** | **3,331** | **242** | **484** | **192** |
| Dec 17 | 4,249 | 3,266 | 266 | 524 | 193 |

![Field failures by availability of a value and OCR agreement](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/field_error_decomposition.png)

**Frozen OCR, reference and parsing limits (192).** For a failed value with no matching cell or final field, I collected OCR words with at least half their area in each reference box. I used one copy per page and word index, joined distinct description fragments in source order and used the first numeric fragment. This diagnostic can include reading order, box coverage, annotation and parser errors. It cannot prove a hard OCR ceiling.

* In `0d0ecd36877b4b8cba6bc9d3`, OCR and prediction read `$29,212,99`. The reference reads `$29,212.99`. The amount fails even with zero missed boxes.
* **44 numeric references in 44 rows across 15 documents** fail decimal parsing (39 amounts, five unit prices). In 14 cases the same raw text appears in a predicted field of that type. In `516f2d61ea404b30a9192a72`, even an exact copy of `1,269.12-` cannot earn credit. Spatial F1 is 100%, but no row passes. Keep these cases separate from model errors. Do not change the benchmark on test evidence.
* In `00a5c8697856473393f3f9e2` the line break after `WAREHOUSE` becomes a space. The description passes after whitespace cleanup.

**Selection and reconstruction (242).** A matching cell of the same type exists for 240 failed fields. Two descriptions match only in another assembled row. This search can reuse repeated values, so it identifies inspection cases. The occurrence table limits reuse. In `02074e661462419cb309bd7e`, the correct candidate `HOST EVENTS AND EXPERIENCES` absorbed `SPONSORSHIP`. ANLS fell to 0.692 and the single row failed. In `0b47fcdc5caf4dd9a1c26ee5` spatial F1 was 100%, yet only three of eight rows passed from ten predictions. Overall 31 documents had perfect spatial F1 and imperfect row F1.

**Extraction and filtering (484).** The OCR region passes the value check, but no matching cell or assembled value exists. The export can hide low-confidence or fragmented spans. In `036f86baa0874467908a999d`, `entity_errors.csv` lists four missed quarter descriptions. In `word_predictions.csv` the four `41,483.70` words have gold `B-ITEM_AMOUNT_GROSS` and predicted public `O` with confidence 0.9972–0.9980. The export contains no cells and no rows. Row grouping cannot recover them. Public O can include auxiliary labels. The file lacks the full head probability vector.

| Strict BIO error records | Extra | Missed | Boundary | Wrong field |
| --- | ---: | ---: | ---: | ---: |
| Description | 260 | 263 | 189 | 0 |
| Quantity | 118 | 104 | 10 | 4 |
| Gross unit price | 164 | 100 | 13 | 41 |
| Gross amount | 285 | 135 | 45 | 37 |
| **Dec 18** | **827** | **602** | **257** | **82** |
| Dec 17 | 746 | 633 | 213 | 96 |

Boundary and wrong-field records can count both sides of an error. Description extras rose by 53 and boundary records by 28. The word confusion matrix shows 269 description starts mapped to public O, up from 258. Gross amount starts mapped to O fell from 166 to 139. These changes precede row grouping.

#### What prevented complete rows?

| One outcome per reference row | Dec 18 validation | Dec 17 test | Dec 18 test |
| --- | ---: | ---: | ---: |
| Complete | 1,170 | 929 | 929 |
| Extra fields only | 371 | 107 | 133 |
| Only description fails | 209 | 174 | 175 |
| Only gross amount fails | 111 | 83 | 78 |
| Only gross unit price fails | 52 | 47 | 46 |
| Only quantity fails | 14 | 33 | 38 |
| Multiple failures or failure plus extra field | 450 | 266 | 248 |
| No assigned prediction | 268 | 139 | 131 |
| **Total** | **2,645** | **1,778** | **1,778** |

The assignment reproduces every exported complete-row count. Ties can change individual failure classes. Of the 371 validation rows with only extra fields, 229 contain an extra amount, 108 a description, 96 a unit price and 37 a quantity. A row can have multiple extras. This is the first place to audit predicted evidence before considering any suppression rule.

| Exported counter | Dec 17 test | Dec 18 test | Dec 18 documents affected |
| --- | ---: | ---: | ---: |
| Missed public cell boxes | 739 | 718 | 157 |
| Predicted cells overlapping net boxes | 241 | 262 | 49 |
| Header or footer overlaps | 4 | 4 | 4 |
| Estimated grouping errors | 240 | 242 | 89 |

![Line-item error counts](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/line_item_errors.png)

These counts overlap. A net overlap alone does not establish a gross-price swap. The grouping counter uses a reconstruction from annotated cells, capped by the number of spatially complete items, less the actual matches with a floor of zero per document. Its 242 rows and the 242 failed values with a match elsewhere are different measures.

### 5. Root causes and next actions

1. **Keep the validated description rule.** It helped on both sets of saved cells. The repeat recovered more individual values, but extra fields, missing candidates and formatting errors still blocked whole rows. No further decoder change passed the validation gate.
2. **Make replay reproducible.** Verify each source policy, count parseable references separately and share the evaluator assignment with the failure audit. Report which model evidence supports extra prices. Never use gold geometry to suppress a field.
3. **Freeze LayoutLMv3.** The [Dec 17 assessment](layoutlmv3-base_2026-12-17.md#run-2-layoutlm_items_v3_20261217_193902) records v1 → v2 at 80.99% → 79.14%. The Dec 17 v3 score of 81.74% used the single allowed post-plateau training iteration. Dec 18 repeated v3 and did not reset the budget. The replay defects affect diagnostics. There is no evidence here of invalid training supervision. Retain the original checkpoint as the declared control. Do not select weights by comparing test scores or rerun this test for tuning.

### 6. Planning handoff (`improvement-plan` input)

[Structured handoff](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/analysis_handoff.json) · [Definition of Done](../definitions_of_done.md#layoutlmv3) · [Implementation plan](../plans/layoutlm-items-validation-replay.md)

The track is `layoutlm / line_items`. The same-architecture delta is −0.006366 in F1 units, below +0.010. Thus `plateau_triggered_vs_baseline = true`. Six LayoutLMv3 line-item targets remain open.

| DoD Gate | Actual | Target | Deficit | Status |
| --- | ---: | ---: | ---: | :---: |
| `bipartite_row_f1_2d` | 50.83% | >= 73.00% | 22.17 pp | **OPEN** |
| `item_description_mean_anls` | 75.08% | >= 88.00% | 12.92 pp | **OPEN** |
| `spatial_occurrence_f1` | 74.25% | >= 83.00% | 8.75 pp | **OPEN** |
| `test_entity_f1` | 81.10% | >= 83.00% | 1.90 pp | **OPEN** |
| `item_description_f1` | 76.22% | >= 78.00% | 1.78 pp | **OPEN** |
| `numeric_columns_entity_f1` | 83.64% | >= 85.00% | 1.36 pp | **OPEN** |
| `use_xy_cut` / `window_stride` | False / 128 | False / 128 | 0 | PASS |
| `invalid_bio_rate` | 0.0000 | ≤ 0.001 | 0 | PASS |

The official split, seed 42 and zero train-to-validation vendor overlap pass. The replay prediction interface uses only cells and auxiliary spans. Offline diagnostics use references for scoring. The test cohort has already been used by both runs. The publication log exists. Remote completeness and the Dec 18 model summary still need confirmation.

| Tier | Action and acceptance evidence |
| --- | --- |
| `validation_replay` | Reproduce both exports and the +43 rows per comparison. Reject a changed source, a scoring disagreement or a failed guardrail. Track extra-only rows by field. |
| `track_freeze` | Keep Dec 17 weights and record Dec 18 separately. Document the row failures and numeric parsing limits in the LayoutLMv3 model note. |
