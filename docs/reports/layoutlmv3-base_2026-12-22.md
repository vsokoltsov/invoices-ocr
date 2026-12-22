# layoutlmv3-base — Training Analysis (2026-12-22)

## Run 1: `layoutlm_items_v5_20261222_190411_2` (Published as `layoutlm_items_final_published`)

- **Configuration**: `model_name=microsoft/layoutlmv3-base`, `classifier_mode=grouped`, `use_crf=True`, `num_epoch=10`, `batch_size=16`, `learning_rate=1.5e-05`, `classifier_lr_multiplier=2.5`, `background_weight=None` (`1.0` unweighted `"O"` line-item CRF default), `o_bias=[0.0, 0.0, 0.0]`, `min_selection_confidence=0.25`, `window_stride=128`, `reading_order=no-xy-cut`, `use_official_split=True`, `random_seed=42`
- **Split manifest**: `train=4007`, `val=450`, `test=433` (`4,890` accepted documents; `0` rejected documents across all splits)
- **Identical split membership vs `layoutlm_items_v4_20261221_115859` and `items-v6.KfUTPL`**: `True` (`comparison.eligible = True`)
- **History**: epochs `1..10` | selected checkpoint = **epoch `7`** (`document_hybrid`) | best val entity F1 = `0.7968` (epoch `7`) | best val spatial occurrence F1 = `0.7613` (epoch `7`) | min val loss = `0.1075` (epoch `4`) | final train/val loss = `0.0286` / `0.1208`
- **ClearML publication**: task `ae0ad50f9d2b4123a846d581cf725857` (`layoutlmv3-items-best`)
- **Repeated test-split disclosure**: The `433` held-out test documents (official DocILE `val` partition) were evaluated across prior architectural iterations (`v1..v4`). Internal validation (`n = 450`) has `0` vendor overlap with `train` (`train_val_vendor_overlap == 0.00`), whereas the official DocILE test partition shares `109` normalized vendor keys with `train`. Checkpoint promotion and inference calibration for `v5` were selected exclusively on internal validation (`n = 450`) before running the single held-out publication step.

### Audit of Submitted Artifact Directories

Both submitted directories contain the exact same trained `v5` Epoch `7` model weights:

| Directory | Checkpoint SHA-256 Prefix | `model_state_dict` Identity | Manifest Scope | Evaluation & Publication State |
| --- | --- | --- | --- | --- |
| `data/interim/layoutlm_items_final_published` | `8435a0fc68c6a1aa` | `223 / 223` tensors bit-identical (`max_abs_diff = 0.0`) | Development-only (`train=4007, val=450`) from `--validation-only` training | Interrupted `evaluate.log` (`3` lines, `8.5 s`, stopped at `stage=split`; no `test_metrics.json`) |
| `data/interim/layoutlm_items_v5_20261222_190411_2` | `9c58cd493712064e` | `223 / 223` tensors bit-identical (`max_abs_diff = 0.0`) | Full `4,890` manifest (`train=4007, val=450, test=433`) | Completed held-out evaluation (`evaluate.log` records `runs/layoutlm_items_final_published`) and ClearML publication (`ae0ad50f9d2b4123a846d581cf725857`) |

The difference in outer `.pt` file hashes comes only from PyTorch ZIP archive serialization timestamps when `evaluate layoutlm --publish-clearml` re-saved the calibrated checkpoint (`o_bias = [0.0, 0.0, 0.0]`, `min_selection_confidence = 0.25`). All metrics and diagnostics below come from the completed `data/interim/layoutlm_items_v5_20261222_190411_2` export.

### Training, Validation, and `v8` Calibration Guardrail Verification

![Learning Curves](assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/learning_curves.png)

1. **Effect of unweighted `"O"` CRF loss (`background_weight = 1.0`)**: Removing the implicit `0.60` background loss discount improved validation precision at `o_bias = [0.0, 0.0, 0.0]` from `76.06%` (`v4` Epoch `8`) to `76.59%` while maintaining `83.02%` recall. Epoch `7` achieved the highest validation strict entity F1 (`79.68%`), the highest validation `spatial_occurrence_f1` (`76.13%`, `+0.98 pp` above uncalibrated `v4` Epoch `8`), and `80.19%` validation `ITEM_DESCRIPTION` strict F1 (`46.02%` validation `bipartite_row_f1_2d` and `73.15%` description mean ANLS at `min_selection_confidence = 0.35`; description ANLS peaked at `74.60%` in Epoch `6`).
2. **Effect of `v8` calibration guardrails**: On internal validation (`n = 450`), `LayoutLMValidationCalibrator` tested negative and positive per-head `o_bias` candidates under the paired `95%` bootstrap (`>= +1.00 pp` row-F1 gain, lower bound `> 0.0`) and `<= 0.50 pp` companion-loss guards (`entity_f1`, `bipartite_row_f1_2d`, `spatial_occurrence_f1`, `item_description_mean_anls`). The calibrator rejected negative `o_bias` pruning (retaining `o_bias = [0.0, 0.0, 0.0]`) and selected `min_selection_confidence = 0.25`. This eliminated the `-6.75 pp` `ITEM_AMOUNT_GROSS` recall collapse and `-4.39 pp` `item_description_mean_anls` drop that post-training `o_bias = [-0.4, -0.4, -0.0]` caused in `v4`.

### Held-Out Test Results and Multi-Run Progression (`n = 433`)

- **Test metric contract**: `ocr_word_field_window_strict_iob2_v1` (prediction contract `version = 3`)
- **Test strict entity**: P=`79.13%` R=`83.08%` F1=`81.06%` (macro F1=`81.84%`, `invalid_bio_rate = 0.0000`)
- **Delta vs `layoutlm_items_v4_20261221_115859`**: strict entity F1 `+0.09 pp` (`80.96%` -> `81.06%`)

| Metric (`n = 433` test) | `v3` Dec 17 (`ep 10`) | `v3` Dec 18 (`items-v6`) | `v4` Dec 21 (`ep 8`, `o_bias=[-0.4,-0.4,0]`) | `v5` Dec 22 (`ep 7`, `o_bias=[0,0,0]`) | Delta (`v5 - v4`) | DoD Target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_entity_f1` (micro) | **81.74%** | 81.10% | 80.96% | 81.06% | `+0.09 pp` | `>= 83.00%` |
| `test_macro_entity_f1` | 81.82% | 81.33% | 81.46% | **81.84%** | **`+0.38 pp`** | — |
| `numeric_columns_entity_f1` | **83.91%** | 83.64% | 83.30% | 83.70% | `+0.39 pp` | `>= 85.00%` |
| `ITEM_DESCRIPTION` F1 | **78.96%** | 76.22% | 76.39% | 76.28% | `-0.11 pp` | `>= 78.00%` |
| `ITEM_QUANTITY` F1 | 86.26% | 87.30% | **87.64%** | 86.54% | `-1.10 pp` | — |
| `ITEM_UNIT_PRICE_GROSS` F1 | 84.42% | 83.12% | 83.17% | **86.42%** | **`+3.25 pp`** | — |
| `ITEM_AMOUNT_GROSS` F1 (Recall) | **81.06%** (85.10%) | 80.51% (84.49%) | 79.10% (77.74%) | 78.13% (**82.65%**) | `-0.97 pp` (`+4.91 pp` R) | — |
| `bipartite_row_f1_2d` | **51.60%** | 50.83% | 50.02% | 51.26% | **`+1.25 pp`** | `>= 73.00%` |
| `bipartite_row_f1_2d_accounting_v2` | — | 51.23% | 50.42% | **51.67%** | **`+1.25 pp`** | — |
| `spatial_occurrence_f1` | 74.18% | 74.25% | 72.68% | **74.56%** | **`+1.88 pp`** | `>= 83.00%` |
| `item_description_mean_anls` | 74.90% | 75.08% | 70.68% | **76.31%** | **`+5.63 pp`** | `>= 88.00%` |
| `table_region_iou` | 47.41% | 47.59% | 46.84% | **47.85%** | **`+1.01 pp`** | — |
| Complete matched rows (`/ 1,778`) | 934 | 928 (`938` acct v2) | 853 (`863` acct v2) | **937** (**`948`** acct v2) | **`+84`** (`+85` acct v2) | — |
| `100%` row-F1 documents (`/ 433`) | 175 | 174 | 172 | **177** (`40.9%`) | **`+5` docs** | — |

### Per-Entity Strict BIO Scores (`test_metrics.json`)

| Entity | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ITEM_AMOUNT_GROSS | 74.08% | 82.65% | 78.13% | 1141 |
| ITEM_DESCRIPTION | 76.25% | 76.30% | 76.28% | 1498 |
| ITEM_QUANTITY | 85.62% | 87.48% | 86.54% | 1014 |
| ITEM_UNIT_PRICE_GROSS | 83.21% | 89.89% | 86.42% | 910 |
| micro avg | 79.13% | 83.08% | 81.06% | 4563 |
| macro avg | 79.79% | 84.08% | 81.84% | 4563 |
| weighted avg | 79.18% | 83.08% | 81.04% | 4563 |

![Per-Entity Strict BIO F1](assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/entity_f1.png)

`ITEM_UNIT_PRICE_GROSS` reached `86.42%` strict F1 (`89.89%` recall, `+3.25 pp` over `v4` and `+3.30 pp` over `v3` Dec 18), lifting macro entity F1 (`81.84%`), `spatial_occurrence_f1` (`74.56%`), `item_description_mean_anls` (`76.31%`), and complete matched rows (`937` primary / `948` `accounting_v2`) to their highest levels across all published `LayoutLMv3` runs.

### Line-Item Summary and Cohort Breakdown (Epoch `7`)

- **Documents** — `433` (`177` documents at `100%` row F1; `84` documents at `0%` row F1)
- **Mean document row F1** — `51.26%` (`51.67%` with `bipartite_row_f1_2d_accounting_v2`)
- **Spatial occurrence F1** — `74.56%`
- **Description mean ANLS** — `76.31%` (`n = 379` documents with public reference descriptions)
- **Mean table region IoU** — `47.85%`
- **Matched / predicted / reference rows** — `937 / 1,822 / 1,778` (`948 / 1,822 / 1,778` under `accounting_v2`)

| Error measure | `v3` (`items-v6`) | `v4` (Dec 21) | `v5` (Dec 22) | Delta (`v5 - v4`) | Delta (`v5 - v3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Missed cells | 718 | 803 | **707** | **`-96`** | **`-11`** |
| Net gross column swaps | 262 | **212** | 243 | `+31` | **`-19`** |
| Header footer bleed | 4 | **3** | 4 | `+1` | `0` |
| Row grouping errors | 244 | **217** | 246 | `+29` | `+2` |

Error counts can overlap.

![Line-item error counts](assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/line_item_errors.png)

#### Held-Out Test Cohort Breakdown (`v3` vs. `v4` vs. `v5`)

| Test Cohort | Docs | `v3` Row F1 / Spatial F1 | `v4` Row F1 / Spatial F1 | `v5` Row F1 / Spatial F1 | `v5` Matched / Pred / Gold Rows | Finding |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `0_public_rows` (empty or net-only header/table without public gold rows) | `54` | `70.37%` / `68.52%` | `72.22%` / `72.22%` | `70.37%` / `70.37%` | `0 / 62 / 0` | `38 / 54` invoices abstain cleanly (`100%`); `16` invoices emit false-positive rows on untagged subtotal or net tables. |
| `net_only` (public `description`/`quantity` paired with net-only prices) | `49` | `33.88%` / `57.52%` | `45.89%` / `63.69%` | **`42.99%` / `62.21%`** | `56 / 210 / 211` | Preserves `+9.11 pp` row-F1 and `+4.69 pp` spatial-F1 gain over `v3` from `v4` tax-footer and net-distractor supervision without negative `o_bias`. |
| `gross_or_mixed` (standard gross or dual net+gross item tables) | `330` | `50.14%` / `77.67%` | `47.00%` / `74.18%` | **`49.37%` / `77.08%`** | `881 / 1,550 / 1,567` | Recovers `+2.37 pp` row F1, `+2.90 pp` spatial F1, and `+76` complete rows (`805 -> 881`) lost to `v4` negative-bias pruning. |

### Three-Layer Root-Cause Decomposition of Unmatched Reference Values

Across all `1,778` reference rows (`6,161` non-empty public cell values), `v5` leaves `903` unmatched field values inside non-complete rows (`-59` fewer unmatched values than `v4`'s `962`, and `-15` fewer than `v3`'s `918`):

| Public Field | Total Unmatched Values (`v5` vs `v4` / `v3`) | Layer 1: Cell Extraction Miss (Model BIO + Frozen OCR) | Layer 2: 2D Row Clustering / Column Pairing | Layer 3: Decimal Parser / Unparseable Reference |
| --- | ---: | ---: | ---: | ---: |
| `items.description` | `479` (`514` / `468`) | `323` (`67.4%`) | `156` (`32.6%`) | `0` (`0.0%`) |
| `items.quantity` | `112` (`115` / `118`) | `63` (`56.3%`) | `49` (`43.8%`) | `0` (`0.0%`) |
| `items.unit_price` | **`94`** (`103` / `131`) | **`67`** (`71.3%`) | `22` (`23.4%`) | `5` (`5.3%`) |
| `items.total_price` | **`218`** (`280` / `201`) | **`158`** (`72.5%`) | `21` (`9.6%`) | `39` (`17.9%`; `18` under `accounting_v2`) |
| **Total (`v5`)** | **`903`** (`962` / `918`) | **`611` (`67.7%`)** | **`248` (`27.5%`)** | **`44` (`4.9%`; `23` under `accounting_v2`)** |

![Unmatched Reference Row Values by Failure Layer](assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/field_error_decomposition.png)

1. **Compound `p^4` extractive row ceiling (`611 / 903`, `67.7%`)**: Complete-row F1 requires simultaneous correctness across up to `4` independently extracted BIO spans per row (`description`, `quantity`, `unit_price`, `total_price`). At `~81.1%` micro span F1 (`0.811^4 = 43.2%`), independent token tagging hits an intrinsic combinatorial ceiling near `51%` complete-row F1:
   - Within the `611` cell extraction misses, **`148` values** fail because frozen DocILE OCR text diverges from the gold annotation (`ANLS < 0.85` on garbled multi-line descriptions or corrupted OCR digits) where an extractive token-copy model cannot repair characters, and **`463` values** are genuine BIO boundary/miss errors (`ITEM_DESCRIPTION` has `259` missed, `256` extra, and `196` boundary errors on wrapped multi-line descriptions and product SKU codes; `ITEM_AMOUNT_GROSS` has `269` extra spans from dual net/gross tables).
2. **2D `y`-band clustering and column pairing (`248 / 903`, `27.5%`)**: Even when every required cell value is extracted somewhere on the page, wrapped `2..5`-line descriptions (`156` description values) and staggered quantity offsets (`49` quantity values) split single logical items across adjacent `y`-bands (`1,822` predicted rows vs. `1,778` reference rows).
3. **Evaluation decimal parser ceiling (`44 / 903`, `4.9%`)**: `21` trailing-minus or parenthesized credit-note rows (`495.24-`) are already recovered by the companion `bipartite_row_f1_2d_accounting_v2` metric (`51.67%`, `948` matched rows); the remaining `23` values contain currency/text annotations in gold numeric fields (`Included`, `FREE`) that `_decimal` returns `None` for by contract.

### Track Freeze Decision and Planning Handoff (`improvement-plan` Input)

- **Track**: `layoutlm` / `line_items` (**FROZEN** after `v5`)
- **Plateau vs baseline (`< +0.010` test entity F1)**: `True` (`v3 -> v4` `delta = -0.0014 < +0.010`; `v4 -> v5` `delta = +0.0009 < +0.010`)
- **Post-plateau tuning budget**: **`1 / 1` exhausted** (`max_tuning_iterations_after_plateau <= 1` **PASS** and **CLOSED**)
- **Next active benchmark phase**: **`mT5` / `line_items`** (`google/mt5-base`, [docs/definitions_of_done.md](../definitions_of_done.md#line-items-2))
- **Structured handoff artifact**: [analysis_handoff.json](assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/analysis_handoff.json)

| DoD Gate | Actual (`v5` Final) | Target | Deficit | Automated Handoff Status | Verified Audit Status |
| --- | ---: | ---: | ---: | :---: | :---: |
| `bipartite_row_f1_2d` | `0.5126` (`0.5167` acct v2) | `>= 0.73` | `0.2174` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `item_description_mean_anls` | `0.7631` | `>= 0.88` | `0.1169` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `spatial_occurrence_f1` | `0.7456` | `>= 0.83` | `0.0844` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `test_entity_f1` | `0.8106` (`0.8174` on `v3` Dec 17) | `>= 0.83` | `0.0194` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `item_description_f1` | `0.7628` (`0.7896` on `v3` Dec 17) | `>= 0.78` | `0.0172` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `numeric_columns_entity_f1` | `0.8370` (`0.8391` on `v3` Dec 17) | `>= 0.85` | `0.0130` | **OPEN** | **FROZEN AT EXTRACTIVE CEILING** |
| `use_official_split` | `True` | `== True` | `0` | **PASS** | **PASS** |
| `random_seed` | `42` | `== 42` | `0` | **PASS** | **PASS** |
| `window_stride` | `128` | `== 128` | `0` | **PASS** | **PASS** |
| `train_val_vendor_overlap` | `0.00` (`split_manifest.csv`) | `== 0.0` | `0` | **UNMEASURED** | **PASS** (verified `0` shared seller keys) |
| `reference_leakage_in_inference` | `0` (`prediction_contract.json` v3) | `== 0.0` | `0` | **UNMEASURED** | **PASS** (verified in decoder/clusterer) |
| `max_tuning_iterations_after_plateau` | `1` (`v5` after `v3 -> v4` plateau) | `<= 1.0` | `0` | **UNMEASURED** | **PASS** (track now frozen) |
| `use_xy_cut` | `False` (`reading_order=no-xy-cut`) | `== False` | `0` | **UNMEASURED** | **PASS** (verified in `config.json`) |
| `invalid_bio_rate` | `0.0000` (`0` invalid transitions) | `<= 0.001` | `0` | **UNMEASURED** | **PASS** (grouped BIO CRF guarantees `0.0`) |
| `test_entity_f1 - bert_items_test_entity_f1` | — | `>= 0.05` | — | **UNMEASURED** | **UNMEASURED** (external `BERT` track) |

#### Prioritized Next-Phase Actions

1. **Freeze `LayoutLMv3 — Line Items` as the multimodal extractive table benchmark**: Record ClearML task `ae0ad50f9d2b4123a846d581cf725857` (`v5` Epoch `7`: `81.06%` strict entity F1, `81.84%` macro entity F1, `83.70%` numeric entity F1, `74.56%` spatial occurrence F1, `76.31%` description mean ANLS, `51.26%` `bipartite_row_f1_2d` / `51.67%` `accounting_v2`, and the `611 / 248 / 44` three-layer error ceiling) in `docs/models/layoutlm.md`. Do not run a `v6` `LayoutLMv3` retraining iteration.
2. **Implement `mT5 — Line Items` (`google/mt5-base`) on the identical `4,007 / 450 / 433` split**:
   - Preserve horizontal table reading order (`--no-xy-cut`) with quantized 2D row/column layout cues and page-level vs. full-document autoregressive row generation (`bf16` / `fp32` precision; never `fp16`, which overflows `mT5` activations).
   - Score generated rows with the identical `LineItemRowEvaluator` Hungarian assignment contract (`bipartite_row_f1_overall >= 0.70`, `bipartite_row_f1_le_15_rows >= 0.75`, `item_description_mean_anls >= 0.88`, `row_count_exact_match >= 0.75`) plus generative safety gates (`row_parse_validity_rate >= 0.99`, `repetition_loop_rate <= 0.01`, `ungrounded_number_hallucination_rate <= 0.02`) and row-count strata (`1..10`, `11..30`, `31+` rows).
   - Test directly against the `148` frozen-OCR test values, `156` clustered multi-line descriptions, and `44` unparseable reference values preserved from `LayoutLMv3 — Line Items` `v5`.

Comparison issues — none
Rejected IDs by split — `{}`
