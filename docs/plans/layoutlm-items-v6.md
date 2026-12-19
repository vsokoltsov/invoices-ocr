# LayoutLMv3 line items v6 — Reproduce invoice inputs and verify price selection

## 1. Context and analysis handoff summary

Use [Dec 19, run 1](../reports/layoutlmv3-base_2026-12-19.md#run-1-layoutlm-items-dec18-v5-20261219_213659), its [analysis handoff](../reports/assets/layoutlmv3-base_2026-12-19/run_1_layoutlm-items-dec18-v5-20261219_213659/analysis_handoff.json) and the [benchmark criteria](../definitions_of_done.md#layoutlmv3). The evaluation used the Dec 18 epoch-10 weights and prediction contract v3. It reproduced 928 complete rows out of 1,778. Of 433 invoices, 174 passed all row checks. All 223 state entries matched the source checkpoint. Confidence changes altered competing values even when public labels stayed fixed.

| Open gate | Actual | Target | Deficit |
| --- | ---: | ---: | ---: |
| Mean document row F1 | 50.82% | ≥ 73.00% | 22.18 pp |
| Description mean ANLS | 75.77% | ≥ 88.00% | 12.23 pp |
| Spatial occurrence F1 | 74.29% | ≥ 83.00% | 8.71 pp |
| Strict entity F1 | 81.09% | ≥ 83.00% | 1.91 pp |
| Description F1 | 76.19% | ≥ 78.00% | 1.81 pp |
| Numeric entity F1 | 83.64% | ≥ 85.00% | 1.36 pp |
| Strict F1 lead over BERT items | Unmeasured | ≥ 5.00 pp | Unknown |

Invalid BIO rate is 0. XY-cut is off and stride is 128. `plateau_triggered_vs_baseline=true` for −0.000092515 F1. Dec 19 was an evaluation. V2 reached the stopping rule and the Dec 17 v3 run used the one allowed tuning iteration. Keep `layoutlm_items_v3_20261217_193902` epoch 10 as the declared control. Keep `layoutlm_items_v3_20261218_120411` as a separate repeat. **No training, calibration, test selection or weight promotion.** Reopen training only if a separate investigation proves that a pipeline defect invalidated training supervision.

The work has two measurable goals.

1. Explain which numeric candidates survive grouping and test one conservative omission rule on validation. Of 917 failed test values, 244 have a match elsewhere, 481 have usable OCR with no matching prediction and 192 fail the OCR or parsing check. The 244 estimated grouping errors count rows and have a different definition.
2. Let an operator reproduce the dataset input for one invoice. On training invoice `00134dd365a24343b35b78c6` the PDF text corrupts both printed prices. DocILE OCR fixes the description and unit price. The right price still goes to public O with strong net evidence. On validation, 235 values passed only with DocILE OCR and 49 only with embedded text. This comparison covers 3,780 values with embedded text. It gives no estimate of a row F1 gain. The benchmark already uses DocILE OCR.

## 2. Validation gate and invariants

* Require the official manifest SHA-256 `24302c9b58d7d87315e076ec8adbf39857a3956960264dfac7ea7f2738612d4c`. Seed 42 gives 4,007 train, 450 validation and 433 test documents. Internal validation shares zero vendor keys with train. Official test shares 109 keys with train. Disclose the repeated use of test. Do not run `evaluate_items.sh` for this plan.
* Limit offline comparison to the two verified 450-document validation exports at epoch 10. Keep `ValidationReplayCommand` checks for source hash, contract, split, distinct IDs, saved rows, support and totals. Reject incomplete, mixed, duplicate or test input. Keep all source files read-only. Write reports to new paths.
* Keep all reference values, gold labels and boxes, `line_item_id`, assignments and scores out of prediction, word selection and ranking. Read only OCR data for the dataset input. Use synthetic zero labels for tensor shape. The scorer can join answers after prediction. Never learn a rule from this invoice ID, use language-specific patterns, copy a unit price into an amount or repair numbers by guessing.
* Freeze the complete-first assignment, exact decimal comparison, description ANLS ≥ 0.85, no extras, empty-pair score of 1, and parseable recall denominators. Keep 512 tokens, stride 128, the saved O bias and the checkpoint cutoff. The validation exports contain pre-calibration cells at 0.35. The Dec 18 best checkpoint uses 0.40. Keep these comparisons separate.
* For a future decoder default require **both** validation exports to gain ≥ 0.010 mean document row F1 against the preserved policy **and** have a positive paired 95% lower bound (10,000 resamples, seed 42). Require no decrease in complete matches, and no loss over 0.005 in quantity, unit-price or gross-amount recall or description ANLS. Require unchanged input cells and auxiliary spans, strict BIO, raw-box spatial score and unique fragment use. Reject the candidate if one guard fails. A valid rejection completes the experiment. Keep the current decoder as the default even if the candidate passes.
* Worker tasks cover deterministic code, synthetic tests and documentation only. Section 5 is operator work. No real files, network, GPU, ClearML tasks or model downloads in worker tests.

## 3. Ordered implementation phases

### Phase 1 — Trace numeric decisions and compare one validation candidate

- [ ] **1.1 Record the actual decision.** In `app/extraction/layoutlm/line_items.py` extend `LineItemRowClusterer.cluster` under the existing `include_provenance` option. Use the existing `_source_index` before label swaps. Record numeric candidates per band with page, source index, original and final label, box, confidence, `_numeric_score`, strongest overlapping net or tax evidence, applicable header intervals, disposition and winning index. Distinguish invalid candidates, omissions, competing values and winners. Keep a trace for a band that loses its last field without returning an empty public row. Use an optional caller-owned trace list for that case. Preserve stable tie order, input immutability and the ordinary row schema. Do not recompute the winner from text or from a rounded score.

- [ ] **1.2 Join traces to outcomes after scoring.** In `app/extraction/layoutlm/validation_replay.py` extend `ValidationReplay.compare`. Use the traced pass and verify that stripping diagnostic fields gives the exact ordinary rows. In `app/extraction/layoutlm/replay_audit.py` add `RowFailureAudit.numeric_decisions`. Join by emitted row index and `RowFailureAudit.compare` assignments. Count selections by field and outcome, including complete, extra-only, wrong, other and unassigned predictions. Distinguish competing cells, swapped labels and rejected values. Count overlapping net evidence, aligned net headers and their intersection separately. Keep the existing `price_audit` and description provenance. For each emitted numeric field require one winner. A band with no emitted row has no winner. Preserve all v5 checks and output fields.

- [ ] **1.3 Add one opt-in validation comparison.** The Dec 18 audit found net or tax overlap for 20 of 228 uniquely traced extra amounts and 23 of 927 amounts in complete rows. A net header alone covered 10 and four respectively. Both counts are proxies. Test their intersection once with actual source indices. Add `--omit-confirmed-net-amount` to `ValidationReplayCommand.run` and a disabled-by-default option to `LineItemRowClusterer`. For a gross amount candidate, require all of the following before excluding it from numeric selection.

  * A predicted `ITEM_HEADER_AMOUNT_NET` on the same page in the same detected table is above the cell and covers its horizontal center.
  * The table has no predicted gross amount header. A predicted `ITEM_AMOUNT_NET` word covers the candidate center horizontally and overlaps it vertically. Use existing auxiliary spans and their existing confidence filter. Tax or net unit price alone cannot qualify.
  * Record the joint reason. Apply the existing ranking to survivors. Preserve the region, cells, row bands, quantity, unit price and description logic. Never synthesize a replacement amount.

  Add `--control preserve` alongside `split` and `saved`. It must reconstruct the existing preservation policy on either source after verifying saved rows under the source policy. Require the new trial to use this control and `--preserve-single-anchor-descriptions`. Reject combinations with older omission or geometry switches. Check quantity recall in addition to the v5 guards for the new trial. Report gain, interval, support, complete matches gained and lost, changed documents and rejection reasons. Reject a no-op. Leave the v5 CLI defaults, production inference, published prediction contract and training untouched.

- [ ] **1.4 Test replay.** Extend `tests/extraction/layoutlm/test_line_items.py`, `tests/extraction/layoutlm/test_replay_audit.py` and `tests/extraction/layoutlm/test_validation_replay.py`. Cover repeated text with distinct source indices, a near tie, a label swap, an empty band after omission, an adjacent table, an auxiliary-only signal, a header-only signal, an explicit gross header, a true joint signal and reference mutation. Exercise both source policies, all controls, approval, a failed companion guard, a no-op and invalid combinations. Verify identical untraced output and unchanged source data.

### Phase 2 — Pin inputs and support dataset OCR for a single invoice

- [ ] **2.1 Build reference-free pages.** Add `DocileInvoicePages` in a new `app/extraction/layoutlm/invoice_pages.py` module. Use `DocileInvoicePages.load(pdf, raw_parquet, groups)`. Require the PDF to resolve to the bundle's `pdfs/<document_id>.pdf`. Read only `document_id` and `ocr_data` with an exact predicate on the stem. Require exactly one match. Never read `json_data`, saved PDF paths or training labels. Decode the OCR JSON and reuse `ExtractOCRWords(True)` from `app/datasets/docile/preprocess.py` and `OrderOCRWords` from `app/extraction/preprocess.py`. Use `BoxGeometry.validate_box` from `app/extraction/layoutlm/preprocess.py` and truncate normalized coordinates scaled by 1,000 as in `AssignWords.process`. Preserve zero-based pages and ordered words. Reject invalid page indices, duplicate page records, missing OCR, invalid boxes or a document with no usable words. Never switch sources on a dataset error.

- [ ] **2.2 Reuse the current inference path.** In `app/extraction/layoutlm/inference.py` give `predict` optional keyword-only `docile_raw` and `trace_output` paths. Keep the current `invoice_pages` PDF path with per-page Tesseract fallback for empty text layers. Send both inputs through the same `InvoiceDataset`, saved processor, model, CRF, `FieldWindow.from_batch` and `DocumentJSONInspector.predict_item_rows`. Preserve the default JSON schema. In `commands/cli.py` add `--docile-raw PATH` and `--trace-output PATH` to `predict layoutlm-items`. Keep `--pdf`, `--checkpoint`, `--processor`, `--model-id`, `--output` and `--device`. Reject conflicting paths before writing.

- [ ] **2.3 Explain missing candidates.** Write diagnostics only when requested. Use a new sidecar JSON file. Record page source (`pdf_text`, `tesseract` or `docile`), ordered word counts, canonical SHA-256 of ordered page, index, text and box tuples, PDF and checkpoint hashes, processor file hashes, supplied model ID, epoch, effective cutoff, O bias, stride, device, dtype and package versions. Include scored words with page, window, word index and head. Keep the original decoded label, mapped public label, selected probability and all valid O/B/I probabilities keyed by `FieldHeadLayout.label_ids_for_head`. Reuse CRF marginals or token softmax from the same forward pass. Distinguish the decoded sequence from the maximum marginal. Trace predicted spans before and after the confidence filter in `app/extraction/layoutlm/document_inspection.py` with the phase 1 numeric decisions. Include no reference data. Do not change the default export, duplicate the forward pass or retain probability tensors when tracing is off.

- [ ] **2.4 Save one prediction file per document.** In `infra/scripts/layoutlm/predict_items.sh`, resolve the PDF first. Use its filename without the final extension as the document ID, matching `pdf.stem` in inference. This applies to an explicit ID, a local PDF path and an invoice selected from the manifest. Default to `<document_id>_items.json` in the repository root. For example, `02a5c4103d8a487c847c415f` produces `02a5c4103d8a487c847c415f_items.json`. A nonempty `OUTPUT_PATH` overrides this default. Pass the chosen path to `--output` and print that same file to stdout only after successful inference. Leave `items.json` untouched by default.

  Keep downloads and display in Bash. Retain the two positional arguments and default ClearML download behavior. Add `OCR_SOURCE=pdf|docile` (default `pdf`), `MODEL_DIR` for an existing local `best.pt` and `processor/`, and optional `TRACE_OUTPUT`. Accept the existing `DOCILE_TEST_DATA_DIR`. Dataset mode must use a document ID or the existing manifest selection and the same bundle for PDF and OCR. Pass `--docile-raw` only in dataset mode. Reject a local model directory together with an explicit model name. Read `model-id` when present. Otherwise use the checkpoint path. Never remove a supplied model directory. Use a temporary directory only for downloads. Send logs to stderr. On failure exit nonzero without printing stale JSON.

- [ ] **2.5 Verify parity without running a model.** Add `app/extraction/layoutlm/validation_inputs.py` with `ValidationInputAudit.run` and a module CLI accepting `--manifest`, `--raw-parquet`, `--words`, `--epoch` and `--output`. Validate the official manifest fingerprint and accepted validation set before reading OCR. Select only epoch 10 and head 0 from the validation word export. Stream the CSV and read only document, epoch, head, page, index, text and box. Preserve literal strings such as `NA`, leading zeros and punctuation. Compare the exact ordered input tuples from the phase 2 loader. Reject duplicate keys, other splits at the selected epoch, missing or extra IDs, changed words or boxes. Report counts and the first mismatching key in a new file. Return nonzero on any discrepancy. This command checks input equality only.

- [ ] **2.6 Verify both entry points.** Add `tests/extraction/layoutlm/test_inference.py`, `tests/extraction/layoutlm/test_validation_inputs.py` and `tests/commands/test_predict_items_script.py`. Extend `tests/commands/test_layoutlm_cli.py`. Use a generated PDF, a small OCR Parquet file, fake model outputs and a stub `uv` executable for the shell. Cover corrupt embedded words, an empty text layer, multiple pages, truncated boxes, duplicate or absent IDs, a path outside the bundle, repeated values, missing processor, local and downloaded model ownership, quoted paths, failures with stale files and JSON stdout. Check the default filename for an explicit ID, a manifest selection and a local path such as `invoices/May 1.final.pdf` (`May 1.final_items.json`). Run two different IDs in sequence and verify that both files remain and an existing `items.json` stays unchanged. Check that `OUTPUT_PATH` overrides the default and stdout matches the saved file in every case. Verify that changing or removing `json_data` has no effect and that an auxiliary winner maps to public O with and without tracing.

### Phase 3 — Record the comparison and freeze decision

- [ ] **3.1 Document the workflows in `docs/cli.md`.** Show the existing PDF path and the explicit DocILE path. Document the script's `<document_id>_items.json` default in the repository root and the `OUTPUT_PATH` override. Keep the standalone Python CLI default unchanged. Describe bundle identity, model pinning, sidecar contents and the difference between validation input parity, offline replay and held-out evaluation. Include the two controls and the trial from section 5. Document an invalid source separately from a valid rejection. State that the default latest model name is insufficient to identify a prior run. Keep the existing download and display workflow in Bash.
- [ ] **3.2 Update `docs/models/layoutlm.md`.** Link the report and handoff. Record the six numeric gaps, the two validation results, input discrepancy, unresolved missing amount and repeated test use. Separate source checkpoint, reserialized evaluation checkpoint and unverified ClearML ID. Keep the BERT lead open until a validation-selected BERT item result covers identical held-out IDs, OCR, four public fields and equivalent strict span support and metric semantics. Record any mismatch instead of subtracting incompatible F1 scores. Preserve the 481, 244 and 192 failure groups and the 44 unparseable references for mT5 comparison. Do not claim a new accuracy result from the planned trial.
- [ ] **3.3 Check the existing script contracts.** In `tests/commands/test_predict_items_script.py` check that `infra/scripts/layoutlm/train_items.sh` and `infra/scripts/layoutlm/evaluate_items.sh` retain `--diagnostic-dir`, `--model-debug-dir`, `--max-visualizations`, `--captum-steps` and `--calibrate-validation`. The training command also retains `--save-last-checkpoint` and `--save-epoch-checkpoints`. Evaluation consumes saved weights. Both scripts already have the applicable options. Leave their behavior unchanged.

## 4. Verification matrix

| Check | Required result |
| --- | --- |
| Saved control and traced reconstruction | Both source contracts reproduce saved rows. Numeric winners match emitted values. Trace on and off return equal ordinary rows. |
| Candidate isolation | Only a verified joint signal affects the opt-in trial. References cannot change decisions. A zero gain or failed guard rejects the candidate. |
| Input audit | Every tuple agrees on valid synthetic input. Altered tokens, membership, geometry or duplicate keys fail. |
| Inference | Both sources use the same checkpoint and processor. The sidecar separates original and public labels. Missing gross amounts stay absent. |
| Bash and CLI | Downloads are optional for pinned local inputs. Paths with spaces work. Different document IDs produce separate `<document_id>_items.json` files. Stdout matches the selected file. Failures propagate. |
| Documentation | Examples use new output paths. Benchmark limitations, conditional findings and operator tasks are clear. |

Run these checks at the repository root. The parent uses the workflow ID and directory from preflight for the final gate.

```bash
rtk uv run pytest -q \
  tests/extraction/layoutlm/test_line_items.py \
  tests/extraction/layoutlm/test_replay_audit.py \
  tests/extraction/layoutlm/test_validation_replay.py \
  tests/extraction/test_line_item_evaluation.py \
  tests/extraction/layoutlm/test_inference.py \
  tests/extraction/layoutlm/test_validation_inputs.py \
  tests/extraction/layoutlm/test_field_window.py \
  tests/commands/test_layoutlm_cli.py \
  tests/commands/test_predict_items_script.py
rtk uv run ruff check .
rtk uv run ruff format --check \
  app/extraction/layoutlm/{line_items,replay_audit,validation_replay,inference,invoice_pages,document_inspection,validation_inputs}.py \
  commands/cli.py \
  tests/extraction/layoutlm/test_{line_items,replay_audit,validation_replay,inference,validation_inputs}.py \
  tests/commands/test_{layoutlm_cli,predict_items_script}.py
rtk uv run ty check .
for script in infra/scripts/layoutlm/{predict,evaluate,train}_items.sh
do
  rtk bash -n "$script"
done
rtk uv run python .agents/skills/orchestrator/scripts/validate.py \
  --mode final --plan-path docs/plans/layoutlm-items-v6.md \
  --workflow-id "${WORKFLOW_ID}" --workflow-dir ".workflow/${WORKFLOW_ID}"
```

## 5. Post-Implementation Operator Runbook — excluded from worker scope

Run these commands in Bash after implementation and review. Use the existing Dec 17 and Dec 18 directories, the original Dec 18 processor, the cached DocILE bundle and a new output directory. No training, held-out evaluation or ClearML publication is required. The commands in this section use the new options from phases 1 and 2.

### Verify both original controls and run the offline trial

```bash
set -euo pipefail
out="$(mktemp -d ./data/interim/items-v6.XXXXXX)"
frozen=./data/interim/layoutlm_items_v3_20261217_193902
repeat=./data/interim/layoutlm_items_v3_20261218_120411
bundle=./data/raw/docile-clearml
for source in "$frozen" "$repeat"
do
  replay=(uv run python -m app.extraction.layoutlm.validation_replay
    --manifest "$source/output/split_manifest.csv"
    --export "$source/diagnostics/document_predictions.jsonl"
    --prediction-contract "$source/diagnostics/prediction_contract.json"
    --preserve-single-anchor-descriptions)
  rtk proxy "${replay[@]}" --control split \
    --output "$out/${source##*/}-preserve.json"
  rtk proxy "${replay[@]}" --control preserve --omit-confirmed-net-amount \
    --output "$out/${source##*/}-trial.json"
done
```

| Control check | Dec 17 | Dec 18 |
| --- | ---: | ---: |
| Split → preserved matches | 1,097 → 1,140 | 1,127 → 1,170 |
| Preserved predicted / reference | 2,635 / 2,645 | 2,678 / 2,645 |
| Preserved mean row F1 | 46.66% | 46.31% |
| Improved / declined documents | 20 / 0 | 20 / 0 |
| Extra-only rows after preservation | 337 | 371 |

Require approved split-to-preserve controls. Check the trial against the preserved counts on each source. Record its guardrails, changed rows, valid rejections and the numbers of complete and extra-only rows exposed to the joint signal. If either trial fails the gate, keep the current policy and stop this experiment. Do not sweep settings. The input checks below are independent.

### Check the validation input and inspect the supplied training invoice

```bash
rtk uv run python -m app.extraction.layoutlm.validation_inputs \
  --manifest "$repeat/output/split_manifest.csv" \
  --raw-parquet "$bundle/raw.parquet" \
  --words "$repeat/diagnostics/word_predictions.csv" --epoch 10 \
  --output "$out/validation-inputs.json"

invoice=00134dd365a24343b35b78c6
for mode in pdf docile
do
  rtk mkdir -p "$out/$mode"
  result="$out/$mode/${invoice}_items.json"
  DOCILE_TEST_DATA_DIR="$bundle" MODEL_DIR="$repeat/output" \
    OCR_SOURCE="$mode" DEVICE="${DEVICE:-cpu}" \
    OUTPUT_PATH="$result" TRACE_OUTPUT="$out/$mode-trace.json" \
    ./infra/scripts/layoutlm/predict_items.sh "$invoice" > "$out/$mode-stdout.json"
  rtk proxy cmp "$result" "$out/$mode-stdout.json"
  rtk cat "$result"
done
```

Require 450 matching validation IDs and 120,945 identical words and boxes. For the training invoice expect 215 PDF words and 175 DocILE words. Verify that both passes use the Dec 18 source checkpoint SHA-256 `cf86c7a222564fa5efbaeb0469714caff66be1666278d39fb9228cd459506d37` and identical processor hashes. Inspect OCR indices 137 and 138 in the DocILE trace. Both must read `21,000.00`. Record the decoded and public labels separately. The observed CPU result lacked a gross amount. Treat any model discrepancy as a diagnostic finding. Do not force an expected output or count this invoice in benchmark scores.
