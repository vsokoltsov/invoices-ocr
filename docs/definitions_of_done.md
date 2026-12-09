# Definitions of Done

[Back to OCR](../README.md)

This document defines the acceptance criteria, metric thresholds, and stopping rules for all six model tracks in the invoice extraction benchmark: `BERT`, `LayoutLMv3`, and `mT5` across **Invoice Body** (`9` fields) and **Line Items** (`4` fields).

## Shared Benchmark Invariants

Every track must satisfy these cross-model rules before its results are accepted into the final comparison:

* `use_official_split` == `True` (`random_seed` == `42`, `train_val_vendor_overlap` == `0.00`, held-out official DocILE validation partition used once as `test`)
* `reference_leakage_in_inference` == `0` (decoders and selectors never read `reference_json`, `source_values`, `line_item_id`, or gold boxes)
* `max_tuning_iterations_after_plateau` <= `1` (stop tuning a track when two consecutive architectural runs change the primary test F1 by `< 0.010`)
* Published artifacts exist in ClearML, a full diagnostic report exists under `docs/reports/<model_name>_<run_date>.md`, and a summary entry exists under `docs/models/`

---

## BERT

`BERT` (`google-bert/bert-base-uncased`) serves as the **1D text-only extractive BIO control baseline**. Its purpose is to measure what linearized OCR text order and word-level probability pooling achieve without 2D bounding-box embeddings or page images.

### Invoice Body

#### Target Metrics (Official Vendor-Disjoint Test Split)

* `train_val_vendor_overlap` == `0.00`
* `test_entity_f1` >= `0.74`
* `test_macro_entity_f1` >= `0.68`
* `invoice_date_normalized_accuracy` >= `0.80`
* `invoice_number_normalized_accuracy` >= `0.75`
* `subtotal_total_normalized_accuracy` >= `0.70`
* `ocr_word_decoder_f1 - token_argmax_f1` >= `0.01`

#### Questions and Gates to Close

* Export held-out test metrics on the identical vendor-disjoint `split_manifest.csv` (`use_official_split=True`) with `whitespace_accuracy`, `normalized_accuracy`, and `mean_anls` recorded for all `9` public fields.
* Verify with `debug bert --split validation` that OCR-word probability pooling outperforms independent subtoken argmax.
* Record the 1D-to-2D gap on spatial role fields (`invoice.client_name`, `invoice.seller_name`, `invoice.client_address`, `invoice.seller_address`) as the control baseline for `LayoutLMv3` and `mT5`.

#### Visualisation

![BERT Invoice Body Definition of Done thresholds and error ceiling.](assets/dod-bert-body.png)

```mermaid
flowchart LR
    A["Official Split (0% Val Vendor Overlap)"] --> B["XY-Cut 1D Reading Order"]
    B --> C["test_entity_f1 >= 0.74 & Scalar Norm Acc >= 0.70-0.80"]
    C --> D["debug bert: ocr_word > token_argmax"]
    D --> E["Freeze 1D Body Control Baseline"]
```

### Line Items

#### Target Metrics (Official Vendor-Disjoint Test Split)

* `train_val_vendor_overlap` == `0.00`
* `use_xy_cut` == `False` (preserve horizontal table row reading order)
* `test_entity_f1` >= `0.75`
* `item_amount_gross_f1` >= `0.78`
* `item_quantity_f1` >= `0.78`
* `item_unit_price_gross_f1` >= `0.75`
* `item_description_f1` >= `0.70`
* `bipartite_row_f1_1d` >= `0.60`

#### Questions and Gates to Close

* Evaluate all four target item entities (`ITEM_DESCRIPTION`, `ITEM_QUANTITY`, `ITEM_UNIT_PRICE_GROSS`, `ITEM_AMOUNT_GROSS`) on the vendor-disjoint official split.
* Compute a deterministic 1D row-sequence baseline (`bipartite_row_f1_1d`, Hungarian matching against gold `line_item_id` rows using canonical `Decimal` amounts and `ANLS >= 0.85` on descriptions) without reading gold `line_item_id` during inference.
* Quantify two 1D table failure modes: `net` vs. `gross` price column confusion and multi-line `ITEM_DESCRIPTION` fragmentation.

#### Visualisation

![BERT Line Items Definition of Done thresholds and error ceiling.](assets/dod-bert-items.png)

```mermaid
flowchart LR
    A["Horizontal Row Order (--no-xy-cut)"] --> B["4-Entity BIO Extraction (test_entity_f1 >= 0.75)"]
    B --> C["1D Sequence Row Grouping (bipartite_row_f1_1d >= 0.60)"]
    C --> D["Log Gross/Net & Multi-Line Failure Rates"]
    D --> E["Freeze 1D Table Control Baseline"]
```

---

## LayoutLMv3

`LayoutLMv3` (`microsoft/layoutlmv3-base`) serves as the **2D multimodal extractive BIO benchmark**, combining subword text, `0..1000` normalized 2D word boxes, and `150 DPI` page images. Because an extractive tagger copies frozen DocILE OCR tokens verbatim, acceptance is gated on spatial localization (`IoU >= 0.5`) and type-normalized accuracy rather than raw OCR character equality.

### Invoice Body

#### Target Metrics (Official Vendor-Disjoint Test Split, `n = 479`)

* `val_entity_f1` >= `0.82`
* `test_entity_f1` >= `0.85`
* `test_macro_entity_f1` >= `0.82`
* `spatial_occurrence_f1` >= `0.80`
* `scalar_fields_normalized_accuracy` >= `0.85` (`invoice_date`, `invoice_number`, `subtotal.total`, `subtotal.tax`)
* `party_names_normalized_accuracy` >= `0.72` (`client_name`, `seller_name`)
* `address_spatial_occurrence_f1` >= `0.85` (`client_address`, `seller_address`)
* `normalized_document_accuracy` >= `0.20`
* `invalid_bio_rate` <= `0.001` (`0.000` when per-head CRF is enabled)
* `missing_field_rate_mean` <= `0.04`

#### Questions and Gates to Close

* Replace hardcoded English regex anchors with model-native supervision (auxiliary `ORDER_ID`, `CUSTOMER_ID`, `AMOUNT_NET`, `AMOUNT_DUE`, `AMOUNT_PAID`, and 3rd-party `CUSTOMER_OTHER_*` / `CUSTOMER_DELIVERY_*` distractors in `grouped_bio_v1`, plus shared party-role representation or per-head BIO CRF).
* Align checkpoint selection with document extraction quality (`document_hybrid` metric) so late span-precision drift does not discard higher document-accuracy checkpoints.
* Freeze the `split_manifest.csv` and three-layer error decomposition (`Frozen OCR Noise`, `Selection Error`, `Model Error`) as the extractive reference ceiling for `mT5`.

#### Visualisation

![LayoutLMv3 Invoice Body Definition of Done thresholds overlaid with v2 run progress.](assets/dod-layoutlm-body.png)

```mermaid
flowchart LR
    A["3-Head Grouped BIO + Auxiliary Distractors"] --> B["test_entity_f1 >= 0.85 & macro_f1 >= 0.82"]
    B --> C["spatial_occurrence_f1 >= 0.80 & Scalar Norm Acc >= 0.85"]
    C --> D["normalized_document_accuracy >= 0.20 (Zero English Regex)"]
    D --> E["Freeze Extractive Body Baseline"]
```

### Line Items

#### Target Metrics (Official Vendor-Disjoint Test Split)

* `use_xy_cut` == `False` (`window_stride` == `128` across multi-window tables)
* `test_entity_f1` >= `0.83`
* `test_entity_f1 - bert_items_test_entity_f1` >= `0.05`
* `spatial_occurrence_f1` >= `0.83`
* `numeric_columns_entity_f1` >= `0.85` (`ITEM_QUANTITY`, `ITEM_UNIT_PRICE_GROSS`, `ITEM_AMOUNT_GROSS`)
* `item_description_f1` >= `0.78`
* `item_description_mean_anls` >= `0.88`
* `bipartite_row_f1_2d` >= `0.73`
* `invalid_bio_rate` <= `0.001`

#### Questions and Gates to Close

* Verify that 2D column alignment + auxiliary `ITEM_UNIT_PRICE_NET` / `ITEM_AMOUNT_NET` supervision eliminates `net` vs. `gross` price column swaps without regex rules.
* Build language-agnostic 2D `y`-band row clustering (attaching wrapped multi-line `ITEM_DESCRIPTION` spans to their numeric row) without touching gold `line_item_id`.
* Decompose remaining line-item errors into **cell BIO extraction errors** versus **2D row-grouping errors** to benchmark against `mT5` end-to-end row generation.

#### Visualisation

![LayoutLMv3 Line Items Definition of Done thresholds and error ceiling.](assets/dod-layoutlm-items.png)

```mermaid
flowchart LR
    A["2D Boxes + Page Images (--no-xy-cut, stride=128)"] --> B["Cell BIO F1 >= 0.83 (+0.05 over BERT)"]
    B --> C["Numeric Columns F1 >= 0.85 & Spatial F1 >= 0.83"]
    C --> D["2D Y-Band Row Grouping: bipartite_row_f1_2d >= 0.73"]
    D --> E["Freeze Multimodal Table Baseline"]
```

---

## mT5

`mT5` (`google/mt5-base`) serves as the **multilingual generative sequence-to-sequence benchmark**. Unlike extractive BIO models, `mT5` generates structured field and row text directly without span-merging heuristics or frozen-token copy constraints, testing whether generative decoding repairs OCR formatting noise without introducing numeric hallucinations.

### Invoice Body

#### Target Metrics (Official Vendor-Disjoint Test Split, `n = 479`)

* `schema_validity_rate` >= `0.995` (valid structured output requiring zero regex repair)
* `whitespace_document_accuracy` >= `0.15` (exceeding `LayoutLMv3` `0.094` by normalizing frozen OCR spacing and punctuation)
* `normalized_document_accuracy` >= `0.20`
* `scalar_fields_normalized_accuracy` >= `0.83` (`invoice_date`, `invoice_number`, `subtotal.total`, `subtotal.tax`)
* `party_fields_mean_anls` >= `0.85` (`client_name`, `seller_name`, `client_address`, `seller_address`)
* `ungrounded_digit_hallucination_rate` <= `0.02` (emitted digits absent from source `ocr_data`)
* `missing_field_rate_mean` <= `0.05`

#### Questions and Gates to Close

* Solve multi-page encoder coverage (extended `1024`-token input or page-chunk aggregation) so last-page `subtotal.total` values are not lost to input truncation.
* Quantify the **OCR repair vs. hallucination trade-off**: count how many frozen-OCR discrepancies (`P.0. BOX -> P.O. BOX`, `$ 63,380.04 -> 63,380.04`) `mT5` corrects versus how often it invents ungrounded digits on unseen vendor IDs or amounts.
* Quantify the **2D spatial gap** against `LayoutLMv3` on `CLIENT` vs. `SELLER` party disambiguation (and test whether quantized 2D coordinate tokens in the encoder input close that gap).

#### Visualisation

![mT5 Invoice Body Definition of Done thresholds and hallucination ceilings.](assets/dod-mt5-body.png)

```mermaid
flowchart LR
    A["Multi-Page Linearized OCR Input"] --> B["schema_validity_rate >= 0.995"]
    B --> C["whitespace_document_acc >= 0.15 (Closes Frozen-OCR Gap)"]
    C --> D["ungrounded_digit_hallucination_rate <= 0.02"]
    D --> E["Freeze Generative Body Benchmark"]
```

### Line Items

#### Target Metrics (Official Vendor-Disjoint Test Split)

* `row_parse_validity_rate` >= `0.99`
* `repetition_loop_rate` <= `0.01`
* `ungrounded_number_hallucination_rate` <= `0.02`
* `bipartite_row_f1_le_15_rows` >= `0.75` (documents or pages with `1..15` line items)
* `bipartite_row_f1_overall` >= `0.70` (identical Hungarian row-matching contract as `BERT` and `LayoutLMv3`)
* `item_description_mean_anls` >= `0.88`
* `row_count_exact_match` >= `0.75` (`len(predicted_rows) == len(gold_rows)`)

#### Questions and Gates to Close

* Compare **page-level row generation** against **full-document generation** to prevent `max_new_tokens` output truncation and autoregressive degeneration on `30..100+` item invoices; report stratified `bipartite_row_f1` across `1..10`, `11..30`, and `31+` rows.
* Test whether native seq2seq row emission outperforms `LayoutLMv3 + 2D y-band clustering` on wrapped multi-line `ITEM_DESCRIPTION` rows.
* Publish the final `3 models x 2 tasks` synthesis table comparing `BERT`, `LayoutLMv3`, and `mT5` on accuracy, frozen-OCR resilience, long-table scaling, inference latency/VRAM, and multilingual zero-regex generality.

#### Visualisation

![mT5 Line Items Definition of Done thresholds and degeneration ceilings.](assets/dod-mt5-items.png)

```mermaid
flowchart LR
    A["Page-Level Autoregressive Row Generation"] --> B["row_parse_validity >= 0.99 & loop_rate <= 0.01"]
    B --> C["bipartite_row_f1 >= 0.75 (<=15 rows) & >= 0.70 (overall)"]
    C --> D["ungrounded_number_hallucination_rate <= 0.02"]
    D --> E["Complete 3x2 Architecture Synthesis"]
```
