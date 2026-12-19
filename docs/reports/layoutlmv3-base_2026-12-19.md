# LayoutLMv3 base line items — Evaluation analysis, 2026-12-19

## Run 1: `layoutlm-items-dec18-v5-20261219_213659`

**The Dec 19 evaluation reproduced the Dec 18 result to within 0.01 percentage points (pp) on both strict entity F1 and mean row F1.** Only 928 of 1,778 reference rows passed. The same 174 of 433 documents passed the full-row rules. The largest gap is row F1 at 50.82% against 73.00%.

**V5 passed its offline validation checks.** The standalone command now accepts both original exports. Keeping a single BIO description together recovered 43 complete rows on each export. Both held-out runs already use that policy. Their difference cannot measure the gain from switching it on.

**The supplied invoice exposes two separate problems.** The PDF text layer corrupts the prices before inference. With dataset OCR the model reads the unit price correctly but assigns strong net evidence to the gross amount. This document belongs to training. It has no effect on the 433 test scores.

### 1. Run metadata and comparability

| Check | Dec 18 training run | Dec 19 evaluation |
| --- | --- | --- |
| Local directory under `data/interim/` | `layoutlm_items_v3_20261218_120411` | `layoutlm-items-dec18-v5-20261219_213659` |
| Selected checkpoint | Epoch 10 of 10, hybrid score 0.651180 | Epoch 10, same score |
| `output/best.pt` SHA-256 prefix | `cf86c7a22256` | `ccc54270a4d1` |
| Classifier | `grouped_bio_v1`, three CRF heads | Same |
| Calibrated cutoff and O bias | 0.40 and [0, 0, 0] | 0.40 and [0, 0, 0] |
| Strict metric | `ocr_word_field_window_strict_iob2_v1` | Same |
| Prediction contract | Line items v3, predicted anchors, page-local bands, single-anchor BIO description preservation | Identical file |
| Accepted train / validation / test | 4,007 / 450 / 433 | Same IDs and assignment |

**Weights and epoch.** The serialized files have different hashes. All 223 model state entries compare equal with `torch.equal`. The [Dec 18 analysis](layoutlmv3-base_2026-12-18.md) verified the saved epoch-10 tensors against that run's best checkpoint. Both test diagnostic sets identify epoch 10. The top-level `test_metrics.json` has no epoch field. The diagnostic metrics and all 433 document records agree with their respective summaries. The reference payloads match across runs. Reconstructing rows from the saved cells and auxiliary spans reproduced all 433 outputs in each run.

**Inputs.** Both manifests have SHA-256 `24302c9b58d7d87315e076ec8adbf39857a3956960264dfac7ea7f2738612d4c`. Each test export has 683 windows, 94,142 OCR words, 282,426 head decisions and 4,563 strict spans. Matching by document, page, head and word index gives identical text, boxes, window indices and gold labels. The Dec 18 vendor audit found zero train and internal validation overlap. Train and official test share 109 vendor keys across 234 test documents. Keep the official partition and disclose this overlap. Test IDs were evaluated before Dec 19. Treat the supplied results as a reproducibility check only.

**Configuration.** The Dec 18 `output/config.json` specifies `microsoft/layoutlmv3-base`, official split, seed 42, batch 16, four loader workers, 512 tokens, stride 128, 50% minimum word coverage and CUDA. The training script uses snapped boxes and disables XY-cut. The cosine schedule starts at 1.5e−5 with classifier multiplier 2.5, warmup 0.10, weight decay 0.02, dropout 0.20, box jitter 8 and patience 5. The initial cutoff was 0.35.

The supplied evaluation directory has no independent training history, configuration or processor bundle. The evaluation script requests the same split and window settings plus validation calibration. It recorded 309.82 s in calibration and 140.33 s in held-out evaluation out of 521.87 s total. The loader can fall back to the backbone processor when the source processor is absent. The effective processor files, image bytes, device math and software versions cannot be verified from these exports.

#### Differences before row assembly

The median absolute confidence change over all decisions was 0.000000238. The 99th percentile was 0.003219 and the maximum was 0.622. In total 204,610 confidences changed across 426 documents. Only 25 public labels changed on 12 documents. Table regions changed on 11 documents. Row payloads changed on 18, including six with identical public labels. Seventeen documents changed their list of field values.

* On `1925d1e1a8114287905a7864`, word 118 (`7A`) moved from inside the description to public O. Complete rows fell from seven to six.
* On `9de564b658504802b124a32d`, description words 50–51 moved from O to B/I. The document gained its first complete match.
* On `d7f6bf34463b4ad3865d80b9`, the public labels stayed fixed. Quantity `2` led `24,000` by 0.998725 to 0.998690. The new scores were 0.998681 and 0.998688. The selected quantity flipped and complete matches fell from two to one.

The drift starts upstream of the row decoder. The files do not establish its cause. Compare identical validation inputs and record the runtime before changing any ranking rule.

### 2. Training and validation dynamics

Dec 19 performed evaluation only. The table and chart show the source training run. The hybrid checkpoint score weights strict F1, spatial F1 and row F1 by 40%, 20% and 40%.

| Epoch | Train loss | Validation loss | Strict F1 | Spatial F1 | Row F1 | Description ANLS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6561 | 0.1899 | 64.44% | 60.01% | 26.82% | 59.83% |
| 5 | 0.0446 | 0.1113 | 77.95% | 74.01% | 42.85% | 71.99% |
| 7 | 0.0321 | 0.1196 | 78.44% | 74.12% | 46.19% | 70.69% |
| 10 | 0.0241 | 0.1227 | 79.02% | 74.93% | 46.31% | 72.61% |

Validation loss reached its minimum at epoch 5. The subsequent divergence from training loss suggests overfitting. Row F1 gained only 0.12 pp after epoch 7. Epoch 10 had the best hybrid score.

![Training curves from the source run on Dec 18](assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/learning_curves.png)

#### V5 verification on saved validation predictions

I ran `python -m app.extraction.layoutlm.validation_replay` with `--control split --preserve-single-anchor-descriptions` against both original epoch-10 exports. Each has the same 450 validation IDs, 2,645 reference rows and 302 documents with descriptions. Each uses the saved validation cells at 0.35. The split policy is the saved Dec 17 policy and a reconstructed control on Dec 18. The command verified source rows, manifest and export hashes, fixed cells, auxiliary spans, fragment use and spatial equality on raw boxes. Both commands returned `selection_status=approved`.

| Source | Split → preserve, row F1 | Complete rows | Paired gain and 95% interval | Documents up / down |
| --- | ---: | ---: | ---: | ---: |
| Dec 17 | 44.05% → 46.66% | 1,097 → 1,140 | +2.61 pp [+1.40, +3.99] | 20 / 0 |
| Dec 18 | 43.73% → 46.31% | 1,127 → 1,170 | +2.57 pp [+1.39, +3.92] | 20 / 0 |

Both comparisons passed the complete-row, price recall and ANLS guards. On Dec 18 both policies matched 968/1,167 parseable unit prices and 1,315/1,645 parseable amounts. Eight unit prices and six amounts failed parsing. These two exports cover one cohort. The replay verifies the decoder and the corrected audit. It provides no new independent test estimate.

### 3. Held-out test metrics

The official row score averages document F1. Matching maximizes complete rows first and matching fields second. A complete row requires every nonempty public field, no extras, equal parsed decimals and description similarity (ANLS) of at least 0.85 when present. Empty pairs score 1. The spatial score matches cells of the same type and page by overlap, with IoU ≥ 0.5 after snapping reference boxes to words.

| Strict BIO entity | Precision | Recall | F1 | Support | F1 change vs Dec 18, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| ITEM_DESCRIPTION | 76.22% | 76.17% | 76.19% | 1,498 | −0.025 |
| ITEM_QUANTITY | 87.62% | 89.35% | 88.48% | 1,014 | +0.011 |
| ITEM_UNIT_PRICE_GROSS | 80.31% | 86.04% | 83.08% | 910 | −0.044 |
| ITEM_AMOUNT_GROSS | 74.75% | 84.57% | 79.36% | 1,141 | +0.017 |
| **Micro** | **79.11%** | **83.17%** | **81.09%** | **4,563** | **−0.009** |
| Macro | 79.72% | 84.03% | 81.78% | 4,563 | −0.010 |

![Strict F1 and span support by field](assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/entity_f1.png)

| Measure | Dec 18 | Dec 19 | Change, pp | Paired 95% interval, pp |
| --- | ---: | ---: | ---: | ---: |
| Strict entity F1 | 81.099% | 81.090% | −0.009 | — |
| Numeric entity F1 | 83.643% | 83.637% | −0.005 | — |
| Spatial occurrence F1 | 74.249% | 74.294% | +0.045 | [−0.121, +0.266] |
| Raw grid spatial F1 | 41.330% | 41.373% | +0.042 | — |
| Mean table region IoU | 47.713% | 47.728% | +0.015 | — |
| Mean document row precision | 50.882% | 50.853% | −0.030 | — |
| Mean document row recall | 51.543% | 51.555% | +0.012 | — |
| **Mean document row F1** | **50.826%** | **50.818%** | **−0.009** | **[−0.180, +0.199]** |
| Description mean ANLS | 75.080% | 75.766% | +0.686 | [+0.095, +1.439] |
| Complete / predicted / reference rows | 929 / 1,811 / 1,778 | 928 / 1,813 / 1,778 | — | — |

Deltas use unrounded scores. The intervals resample paired document differences with replacement 10,000 times using seed 42 and sorted IDs. They exclude training variation and vendor dependence. Row F1 rose on two documents, fell on six and stayed fixed on 425. Spatial F1 rose on six and fell on seven. The row interval includes zero.

ANLS excludes documents without a reference description. Of 298 eligible documents only four improved and two declined. The three largest gains came from `fa1966eee1d544e99e480fc8` (+0.660), `c482abca7d7a41138a14f3f7` (+0.558) and `f0ea313d14254c709e1467b7` (+0.545). All three had zero complete rows in both runs. The positive interval gives little evidence of a broad improvement.

| Reference rows | Documents | Mean row F1 | Complete / predicted / reference |
| --- | ---: | ---: | ---: |
| 0 | 54 | 70.37% | 0 / 61 / 0 |
| 1 | 148 | 45.50% | 68 / 168 / 148 |
| 2–10 | 193 | 48.76% | 447 / 906 / 887 |
| 11–30 | 35 | 54.14% | 342 / 561 / 629 |
| 31 or more | 3 | 54.94% | 71 / 117 / 114 |

Thirty-eight empty pairs pass. The other 16 empty documents produce 61 false rows. Mean row F1 is 48.03% on the 379 nonempty documents. Three long invoices are insufficient for a trend. Pooled row precision, recall and F1 are 51.19%, 52.19% and 51.68%.

#### Value occurrences and whole documents

These are derived checks on the four public item fields. For each document and field, maximize one-to-one value matches without a row or box constraint. Use the same decimal and description rules. Candidate recall uses the exported cells before grouping. Document checks compare unordered row sets with duplicate counts, including empty pairs. Whitespace cleanup collapses runs of whitespace. Invoice addresses, account numbers and tax are outside this task.

| Derived measure | Dec 18 | Dec 19 |
| --- | ---: | ---: |
| Correct final values / predicted / expected | 3,374 / 4,329 / 4,249 | 3,375 / 4,332 / 4,249 |
| Value occurrence precision / recall / F1 | 77.94% / 79.41% / 78.67% | 77.91% / 79.43% / 78.66% |
| Candidate recall | 3,493 / 4,249 (82.21%) | 3,495 / 4,249 (82.25%) |
| All rows exact | 128 / 433 (29.56%) | 128 / 433 (29.56%) |
| All rows equal after whitespace cleanup | 133 / 433 (30.72%) | 133 / 433 (30.72%) |
| All rows pass decimal and ANLS rules | 174 / 433 (40.18%) | 174 / 433 (40.18%) |

Grouping and selection leave 120 fewer matched value occurrences than the cell pool. Requiring the value in its assigned row leaves another 43 fewer. These are aggregate differences. They do not measure how many rows a new policy would recover.

### 4. Three-layer field error analysis

Of 4,249 expected values, 3,332 passed in their assigned rows. Of those, 3,077 matched exactly, 17 more matched after whitespace cleanup and 238 more passed the decimal or ANLS comparison. A value can span several strict BIO entities. For the other 917 values, first search cells and final fields of the same type within the document. When both searches fail, inspect OCR at the reference location.

| Field | Expected | Passed in row | Match elsewhere | No match, OCR agrees | No match, OCR differs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Description | 1,377 | 904 | 141 | 235 | 97 |
| Quantity | 821 | 734 | 44 | 32 | 11 |
| Gross unit price | 910 | 779 | 29 | 86 | 16 |
| Gross amount | 1,141 | 915 | 30 | 128 | 68 |
| **Dec 19** | **4,249** | **3,332** | **244** | **481** | **192** |
| Dec 18 | 4,249 | 3,331 | 242 | 484 | 192 |

![Field errors by candidate availability and OCR agreement](assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/field_error_decomposition.png)

**Frozen OCR, reference formatting and parsing (192).** Collect each word once per page and index when at least half the word area falls in the reference region. Join distinct description fragments in source order. Take the first numeric fragment. This diagnostic can include reading order, box coverage, reference errors and parsing limits.

* On `0d0ecd36877b4b8cba6bc9d3` the amount reads `$29,212,99` instead of `$29,212.99`. No cell box was missed. Description ANLS is 0.982 but the row fails.
* Across the test set 39 amounts and five unit prices fail decimal parsing. Fourteen have an identical string in the predicted field type. On `516f2d61ea404b30a9192a72` the copied value `1,269.12-` fails the parser. Spatial F1 is 100% and none of eight rows pass. Changing the metric after observing test errors would break comparability.
* On `00a5c8697856473393f3f9e2`, a space replaces the newline after `WAREHOUSE`. Whitespace cleanup resolves this case.

**Selection and reconstruction (244).** For 241 failures a matching candidate exists. Three other descriptions match only in assembled fields. This search can reuse a repeated value. The one-to-one occurrence counts above limit reuse. On `02074e661462419cb309bd7e` the correct `HOST EVENTS AND EXPERIENCES` candidate absorbs `SPONSORSHIP`. ANLS drops to 0.692 and the single row fails. In 32 documents perfect spatial F1 coexists with imperfect row F1.

**Extraction and filtering (481).** Here the OCR region passes the value check, but no matching exported cell or row value exists. The export can hide fragments and cells below the cutoff. On `036f86baa0874467908a999d`, `entity_errors.csv` lists four missed quarter descriptions and four missed amounts. In `word_predictions.csv`, words 122, 127, 132 and 137 each read `41,483.70`. All four gold gross amount starts became public O with confidence 0.9974–0.9981. There are no cells. `document_fields.csv` records zero predictions for four rows. Grouping cannot recover these amounts. Public O can also represent an auxiliary class. The export lacks the full O/B/I probability vector.

| Strict BIO error records | Extra | Missed | Boundary | Wrong field |
| --- | ---: | ---: | ---: | ---: |
| Description | 260 | 262 | 191 | 0 |
| Quantity | 119 | 103 | 10 | 4 |
| Gross unit price | 165 | 100 | 13 | 41 |
| Gross amount | 287 | 135 | 43 | 37 |
| **Total** | **831** | **600** | **257** | **82** |

The confusion matrix maps 268 description starts and 139 gross amount starts to public O. Boundary and wrong-field records can count both sides of an error. There are zero invalid BIO transitions.

#### Which rows failed?

`RowFailureAudit` uses the evaluator's assignment. It counts every reference once and reports unpaired predictions separately. Among 850 failed references, 134 have all required fields plus at least one extra. These rows include 75 extra amounts, 48 unit prices, 37 descriptions and 22 quantities. There are also 165 unpaired predicted rows.

| Outcome | Dec 18 validation | Dec 18 test | Dec 19 test |
| --- | ---: | ---: | ---: |
| Complete | 1,170 | 929 | 928 |
| Extra fields only | 371 | 133 | 134 |
| Description only | 209 | 175 | 174 |
| Gross amount only | 111 | 78 | 80 |
| Gross unit price only | 52 | 46 | 47 |
| Quantity only | 14 | 38 | 38 |
| Mixed | 450 | 248 | 247 |
| Unassigned | 268 | 131 | 130 |
| **Total** | **2,645** | **1,778** | **1,778** |

| Exported counter | Dec 18 | Dec 19 | Affected documents on Dec 19 |
| --- | ---: | ---: | ---: |
| Missed cell boxes | 718 | 717 | 156 |
| Public cells overlapping net boxes | 262 | 262 | 49 |
| Header or footer overlaps | 4 | 4 | 4 |
| Estimated grouping errors | 242 | 244 | 89 |

![Overlapping counters from the evaluation](assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/line_item_errors.png)

The counters overlap. The grouping estimate compares actual complete matches with the smaller of matches from reference cells and rows with full cell coverage. Its 244 counts rows. The equal count of 244 failed values with a match elsewhere is coincidental. The 262 net overlaps include 176 gross amounts on net amounts, 60 gross unit prices on net unit prices, 23 cross-column price overlaps and three quantities. The overlap count alone cannot identify 262 correctable swaps.

#### Validation evidence for extra prices

On the Dec 18 validation export the 371 rows with only extras include 229 extra amounts and 96 extra unit prices. I matched a selected price to a unique candidate of the same type and text within the row box on the same page. This is a proxy for the selected source. I counted a positive `_distractor_marginal` and, independently, a corresponding predicted net header above the cell spanning its horizontal center.

| Validation source and field | Unique extra / extra | Net or tax overlap | Net header | Unique in complete rows | Net or tax overlap | Net header |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 17 amount | 214 / 215 | 11 | 11 | 896 | 15 | 5 |
| Dec 17 unit price | 92 / 92 | 0 | 4 | 544 | 5 | 4 |
| Dec 18 amount | 228 / 229 | 20 | 10 | 927 | 23 | 4 |
| Dec 18 unit price | 96 / 96 | 0 | 7 | 556 | 11 | 1 |

A rule that drops every amount with net or tax evidence also hits correct rows. The [prior validation comparison](layoutlmv3-base_2026-12-18.md#offline-validation-replay) found no change from the existing net omissions and a 2.20 pp loss from the geometry option. Keep both off. Record the actual chosen source and rejected alternatives before proposing a narrower rule.

#### Supplied PDF and `items.json`

Document `00134dd365a24343b35b78c6` is in **train** in both manifests. ClearML API access timed out. I copied the PDF from the local cache for ClearML dataset `1b154ac732494dd580f0b3544b7ea5aa` to `data/interim/00134dd365a24343b35b78c6.pdf`. It has the same SHA-256 as the local raw dataset PDF. The rendered row shows product code `18-999` and unit `EA`. Those two fields are outside the four-field score.

| Field | Printed row | Embedded PDF words | Supplied `items.json` | Local run with DocILE OCR |
| --- | --- | --- | --- | --- |
| Description | ADVANCE BILLING | ADVANCE QILL ;NS | ADVANCE QILL ;NS | ADVANCE BILLING |
| Quantity | 01.000 | `01` and `.000` | `01` | `01.000` |
| Unit price | 21,000.00 | `81,000` and `.00` | `.00` | `21,000.00` |
| Gross amount | 21,000.00 | `211000,00` | `211000,00` | Missing |

The original DocILE annotation has `01 . 000` and the printed description and prices. The supplied quantity parses as one. The unit price parses as zero and the amount as 211,000.00. Description ANLS is 0.75. One row was produced and zero complete rows pass. Never use these output prices without checking the invoice.

`invoice_pages` found 215 PDF words, so it skipped the empty-page Tesseract fallback. It passed the damaged words to the classifier. Of six public candidates, three competed as quantities (`01`, `.000` and `81,000`). The highest score was 0.9983 for `01`. The unit price had only `.00` at 0.7363 and the amount only `211000,00` at 0.6713. Neither correct price existed in this input.

I ran the local Dec 18 best checkpoint and saved processor on CPU with the same rendered page and cutoff 0.40. The PDF path reproduced the supplied row and table region exactly. Some confidence values differed. The JSON names ClearML model `58385186c719468cadc5f5e13386e996`. The remote mapping to the checkpoint remains unverified.

For a second, diagnostic pass I supplied 175 ordered words from `ocr_data` with snapped boxes and dummy labels. No annotation entered prediction. Word 137 gave the correct unit price at 0.8427. The right-hand `21,000.00` at index 138 mapped to public O on the price head, with `ITEM_AMOUNT_NET` membership 0.7651. There was no gross amount cell to group. Three of four fields now pass. This case shows both input corruption and a separate extraction miss. Copying a unit price into an absent amount would be unsafe.

#### Input comparison on internal validation only

I reconstructed the dataset words from `raw.parquet` with `ExtractOCRWords(True)`, `OrderOCRWords` and integer truncation after scaling by 1,000. The text, order, pages and boxes matched all 120,945 epoch-10 head-0 words in all 450 Dec 18 validation documents. Of 557 pages, 388 had embedded words. All pages had text on 329 documents and 121 documents had none.

For 3,780 of 6,074 reference values across 297 documents all source pages had embedded words. I applied the reference-region check above to both input streams. This comparison uses gold regions **only for measurement**. It excludes the 2,294 other values and does not run Tesseract or measure model F1.

| Field | Both pass | Only DocILE passes | Only PDF passes | Neither passes |
| --- | ---: | ---: | ---: | ---: |
| Description | 945 | 121 | 22 | 16 |
| Quantity | 879 | 24 | 4 | 7 |
| Unit price | 730 | 38 | 14 | 11 |
| Gross amount | 892 | 52 | 9 | 16 |
| **Total** | **3,446** | **235** | **49** | **50** |

DocILE recovered 3,681/3,780 (97.38%) and the embedded text recovered 3,495/3,780 (92.46%). The 4.92 pp gap includes differences in word order and geometry. Eighty documents have at least one value that passes only with DocILE. Twenty-nine have at least one that passes only with embedded text. This supports an explicit dataset input option. The gain cannot be added to test row F1, which already uses dataset OCR.

### 5. Root causes and next actions

1. **Verify row decisions on validation.** Preserve the approved decoder. Trace how duplicate numbers, auxiliary labels and competing candidates affect each selected price. Compare complete rows with extra-only rows before considering any suppression. A blanket filter risks removing correct fields.
2. **Make single-invoice input reproducible.** Support dataset OCR by document ID with a pinned checkpoint and processor. Record the word source, page counts, input hashes and runtime. Keep arbitrary PDFs on the current PDF path. Measure raw PDF behavior separately.
3. **Isolate the 481 missing matches with usable OCR.** Trace full head probabilities and the cutoff on validation only. Distinguish auxiliary winners, public O, boundary errors and rejected spans. Preserve the 192 OCR or parsing cases for the mT5 comparison.
4. **Keep the benchmark fixed.** No new supervised defect was shown. Retain the Dec 17 epoch-10 control. A matched BERT line-item control is still needed to calculate the relative gate.

### 6. Planning handoff

The [machine-readable handoff](assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/analysis_handoff.json) covers `layoutlm / line_items`. The [Definition of Done](../definitions_of_done.md) uses fractions. The table shows deficits in percentage points. An unmeasured gap has no numeric rank.

| Gate | Actual | Target | Deficit | Status |
| --- | ---: | ---: | ---: | :---: |
| `bipartite_row_f1_2d` | 50.82% | ≥ 73.00% | 22.18 pp | OPEN |
| `item_description_mean_anls` | 75.77% | ≥ 88.00% | 12.23 pp | OPEN |
| `spatial_occurrence_f1` | 74.29% | ≥ 83.00% | 8.71 pp | OPEN |
| `test_entity_f1` | 81.09% | ≥ 83.00% | 1.91 pp | OPEN |
| `item_description_f1` | 76.19% | ≥ 78.00% | 1.81 pp | OPEN |
| `numeric_columns_entity_f1` | 83.64% | ≥ 85.00% | 1.36 pp | OPEN |
| `invalid_bio_rate` | 0% | ≤ 0.10% | 0 | PASS |
| `use_xy_cut` / `window_stride` | false / 128 | false / 128 | 0 | PASS |
| Official split / seed / train–validation overlap | true / 42 / 0 | true / 42 / 0 | 0 | PASS |
| Reference leakage in prediction | 0 in reviewed paths | 0 | 0 | PASS |
| Post-plateau tuning budget | 1 used | ≤ 1 | 0 left | PASS |
| Strict F1 lead over BERT items | No matched export | ≥ 5.00 pp | Unknown | OPEN |
| Single held-out use and vendor isolation | Repeated test, 109 shared keys | Once, disjoint | Unmet | OPEN |
| Eliminate net and gross confusion | 262 overlap flags | Resolved | Unresolved | OPEN |
| Geometric clustering and error audit | Validated and decomposed | Both present | 0 | PASS |
| Publication, report and model summary | Report present, publication unverified, Dec 19 summary pending | All three | Incomplete | OPEN |

`plateau_triggered_vs_baseline=true` for the numerical difference −0.000092515 < +0.010. Dec 19 introduced no architecture. The [Dec 17 review](layoutlmv3-base_2026-12-17.md#run-2-layoutlm_items_v3_20261217_193902) records the plateau at v2. The Dec 17 v3 run used the one allowed tuning iteration. Dec 18 repeated the architecture (−0.006366). Neither repeat resets the budget. Reopen training only after independent proof that a pipeline error invalidated the supervision.

| Tier | Decision |
| --- | --- |
| `validation_replay` | Keep single-anchor preservation. Add source-level traces for selected and rejected numeric candidates. Require validation gains and companion guards on both exports for any future default change. |
| `control_baseline` | Pin inference inputs. Verify dataset parity on validation. Admit a BERT result only with aligned inputs, task, epoch selection, metric and support. |
| `training_or_pipeline` | Add opt-in dataset OCR and diagnostic traces. Keep the scorer, calibration, weights and PDF default fixed. |
| `track_freeze` | Preserve the Dec 17 control and the Dec 18 repeat separately. Carry failure counts and input limitations to the mT5 comparison. |
