# mT5 Invoice Body Benchmark v3 — Per-Token Digit Grounding, Subword `head_tail` Tokenization, Column-Aware 2D Spatial Formatting, and Paired Validation Promotion

## 1. Evidence

- **Analyzed run and planning handoff**:
  - Diagnostic report: [mt5-base_2026-12-28.md](../reports/mt5-base_2026-12-28.md) (`Run 1: mt5_body_v2_none`, `data/interim/mt5_body_v2_none`, validation-only 1D control with `VALIDATION_ONLY=1` and `SPATIAL_MODE=none`, selected checkpoint Epoch `8` `best.pt`).
  - Structured handoff: [analysis_handoff.json](../reports/assets/mt5-base_2026-12-28/run_1_mt5_body_v2_none/analysis_handoff.json).
  - Cross-model cohort baseline: frozen `LayoutLMv3 — Invoice Body` (`v6`, [layoutlmv3-base_2026-12-15.md](../reports/layoutlmv3-base_2026-12-15.md), identical `5,394`-document cohort: `train = 4,421`, `val = 494`, `test = 479`).
  - Prior broken `mT5` run: `mt5_body_20261226_142137` ([mt5-base_2026-12-26.md](../reports/mt5-base_2026-12-26.md), **`INCOMPARABLE`** `4,804`-document `ClassifierMode.SINGLE` cohort with tied `lm_head` corruption).
- **Held-out test gate status and validation deficits (`docs/definitions_of_done.md#mt5`)**:
  - Held-out `test` (`n = 479`) was **not** accessed (`output/test_metrics.json` is absent). All seven track quality gates on held-out `test` remain **`UNMEASURED`**, while the four shared invariants (`use_official_split == True`, `random_seed == 42`, `train_val_vendor_overlap == 0.00`, `reference_leakage_in_inference == 0`) **PASS**.
  - On `validation` (`n = 494`, Epoch `8` `best.pt`, `mt5_body_hybrid = 0.5203`, wall time `67.5 min` = `4.48x` faster than `v1`), four of the seven track target thresholds are already exceeded (`schema_validity_rate = 1.0000` vs. `>= 0.9950`; `scalar_fields_normalized_accuracy = 0.8811` vs. `>= 0.8300`; `whitespace_document_accuracy = 0.1640` vs. `>= 0.1500`, beating `LayoutLMv3` `0.1023` by `+6.17 pp` by repairing `645 / 1,194 = 54.02%` of frozen-OCR mismatches; `normalized_document_accuracy = 0.2045` vs. `>= 0.2000`, with `121` additional documents failing on only `1` field).
  - The three remaining validation deficits ordered by gap to target are:
    1. `missing_field_rate_mean`: `0.1022` vs. `<= 0.0500` (`+5.22 pp` on the 9-field unweighted macro mean; micro missing rate across all `3,057` expected fields is already **`0.0491` = `150 / 3,057 <= 0.0500`**, and 8-field macro is `0.0524`, while rare `payment_instructions.account_number` with `3 / 6` missed spans adds `+5.56 pp` by itself, `client_address` misses `50 / 417 = 11.99%`, `seller_name` misses `39 / 429 = 9.09%`, and `subtotal.total` misses `12 / 466 = 2.58%`).
    2. `party_fields_mean_anls`: `0.8017` vs. `>= 0.8500` (`-4.83 pp`; returned-slot party ANLS is already `0.8874`, whereas `116` `missing` party slots subtract `-5.87 pp` and `99` `unexpected` party slots subtract `-5.01 pp`, driven by **`41 / 50` missing `client_address` values swapped into `seller_address`**, **`35 / 49` unexpected `seller_address` values copied from `client_address`**, and `38` `client <-> seller` name swaps under 1D `SPATIAL_MODE=none`).
    3. `ungrounded_digit_hallucination_rate`: `0.0519` (`159 / 3,064`) vs. `<= 0.0200` (`+3.19 pp` under the buggy contiguous-field concatenation scorer; **`0.0131` = `40 / 3,064` (`-0.69 pp` below the `<= 0.0200` ceiling)** once per-token grounding removes `119` multi-line concatenation false positives).
- **Proven root causes and tuning decision**:
  1. **Metric defect in `_ungrounded()` (`app/extraction/mt5/metrics.py`)**: Concatenating all digits across an entire multi-line prediction (`"6252500606113110"`) falsely marks `119` grounded multi-word predictions (`70` exact gold matches) as hallucinations whenever a second column inserts an invoice date or number between address lines in `page_words`. Checking digit grounding per whitespace-delimited token lowers `mt5_body_v2_none`'s validation rate from `5.19%` to **`1.31%`** with zero retraining (`27` of the `40` true ungrounded predictions occur on `subtotal.total`).
  2. **Subword `head_tail` truncation defect & corrupted multi-page training supervision (`app/extraction/mt5/formatting.py`, `app/extraction/mt5/dataset.py`, `app/extraction/mt5/inference.py`)**: `EncoderPageFormatter._truncate()` truncates by whitespace words (`<= 1,024` words = `1,600..2,400` SentencePiece subwords), after which `tokenizer(..., truncation=True, max_length=1024)` right-truncates at `1,024` subwords — chopping off `100%` of the tail on `64 / 494` (`13.0%`) validation documents (`73 / 494 = 14.8%` in `line_yx`), erasing `28` gold `subtotal.total` values (`7 / 12` missing totals + `19` wrong/hallucinated totals; `3+`-page total accuracy `46.43%` vs. `1`-page `80.06%`), and training `mT5` on `~575` truncated multi-page `train` examples to hallucinate `$1,700–$1,750` prior totals. Subword-level `head_tail` preserves `446 / 466` (`95.71%`) of validation `subtotal.total` values within `1,024` subwords.
  3. **Two-column horizontal merging in `EncoderPageFormatter._rows()` (`app/extraction/mt5/formatting.py`) + unrun 2D `SPATIAL_MODE=line_yx` ablation**: `_rows()` discards incoming `XYCut` block order by sorting all words across the full page width by vertical center, merging side-by-side columns (`gap > 0.18` page width on `427 / 494 = 86.4%` of validation documents) into one `<line>` and hiding right-column `<x:XX>` tokens in `SPATIAL_MODE=line_yx`.
  4. **`history.csv` warmup-cell crash in protected `summarize_run.py`**: `VAL_GENERATION_START_EPOCH=3` in `infra/scripts/mt5/train_body.sh` leaves empty `""` cells on epochs `1..2`, crashing `.agents/skills/results-analysis/scripts/summarize_run.py` (`ValueError: could not convert string to float: ''`).
  5. **Tuning budget**: `plateau.eligible = False` (`0` held-out `test` evaluations executed; `max_tuning_iterations_after_plateau <= 1` untouched). Following track priority order, execute **zero-retraining validation replay** on `mt5_body_v2_none/output/best.pt` first, followed by validation-only `v3` `SPATIAL_MODE=none` (clean multi-page supervision control) and `SPATIAL_MODE=line_yx` (column-aware 2D spatial candidate) gated strictly by paired bootstrap on `validation` (`n = 494`) before a single held-out `test` run.

## 2. Invariants

- **Cohort identity (`5,394` documents) and zero leakage**:
  - Exact `5,394`-document cohort (`train = 4,421`, `val = 494`, `test = 479`, `ClassifierMode.GROUPED`, `min_word_coverage = 0.5`, `use_snapped_boxes = True`, `reading_order = "xy-cut-v2"`, `use_official_split = True`, `random_seed = 42`, `train_val_vendor_overlap == 0.00`).
  - `reference_leakage_in_inference == 0`: formatters, tokenizers, decoders, `page_chunk` mergers, and `MT5InferenceService` never access `reference_json`, `source_values`, or gold boxes.
  - Zero language-specific rules or regular-expression post-repair in `MT5TargetCodec.parse` or `EncoderPageFormatter`.
- **Metric contract integrity (`metric_contract = "mt5_body_v2"`)**:
  - `missing_field_rate_mean` retains its exact unweighted 9-field DoD definition (`<= 0.05` target unchanged); `missing_field_rate_micro` is exported alongside it strictly as an additive diagnostic scalar.
  - `_ungrounded()` checks every whitespace-delimited token's digit sequence against `source_digits`, catching every ungrounded numeric, date, or ID token while eliminating cross-line multi-column concatenation false positives. Both baseline and candidate runs in `compare_mt5_validation_runs` must be scored under `metric_contract == "mt5_body_v2"`.
- **Validation selection, paired bootstrap promotion gate, and rejection behavior**:
  - Training selects `best.pt` on `validation` (`n = 494`) using strict improvement (`validation.score > best_score`) on `mt5_body_hybrid`.
  - Every validation replay (`--constrain-decoding`, `--num-beams 2`) and architectural validation candidate (`v3` `SPATIAL_MODE=none` vs. `v2` re-evaluated control; `v3` `SPATIAL_MODE=line_yx` vs. `v3` 1D control) is evaluated on the identical `494` accepted validation document IDs via `compare_mt5_validation_runs` (`10,000` paired document bootstrap resamples, `random_seed = 42`).
  - **Promotion threshold**: Approval requires (a) identical `494` validation document IDs, (b) paired `95%` bootstrap CI lower bound `> 0.0` and `mean_primary_gain >= +0.010` (`+1.0 pp`) on `mt5_body_hybrid`, (c) no companion loss `> 0.005` (`0.5 pp`) on `normalized_document_accuracy`, `whitespace_document_accuracy`, `scalar_fields_normalized_accuracy`, `party_fields_mean_anls`, or `schema_validity_rate`, and (d) `ungrounded_digit_hallucination_rate <= 0.020`.
  - **Rejection behavior**: Any replay or candidate with `selection_status == "rejected"` is discarded without opening held-out `test`. Held-out `test` (`n = 479`) remains closed until the promoted validation run passes `require_mt5_test_approval` (`schema_validity_rate >= 0.98`, `normalized_document_accuracy >= 0.15`, and verified comparison provenance).
- **Protected files**:
  - Zero edits under `.agents/`; `BERT` and `LayoutLMv3` code, checkpoints, and reports remain untouched.

## 3. Implementation

### Phase 1 — Per-Token Digit Grounding (`mt5_body_v2` Metric Contract) and Diagnostic Micro Missing Rate

- [ ] **1.1 Fix per-token digit grounding in `app/extraction/mt5/metrics.py` and require matching `metric_contract` in `app/extraction/mt5/comparison.py`.** In `app/extraction/mt5/metrics.py`, update `_ungrounded(prediction: str | None, source_digits: str) -> bool` to extract digit sequences per whitespace-delimited token (`tokens = [digits for token in (prediction or "").split() if (digits := _digits(token))]`) and return `bool(tokens) and any(digits not in source_digits for digits in tokens)` so multi-line addresses whose individual numbers appear verbatim in OCR are not concatenated across intervening columns, while single-token numeric inventions (`"$48,500.00"`, `"6,425.80"`, `"59709"`, `"12/23/99"`) remain flagged. Add `missing_field_rate_micro: float = 0.0` to `MT5EvaluationResult` (and `MT5EvaluationResult.scalars`), compute `total_missing / total_present` across all expected field occurrences in `compute_mt5_body_metrics` while keeping `missing_field_rate_mean` unchanged, and bump `MT5EvaluationResult.metric_contract` default from `"mt5_body_v1"` to `"mt5_body_v2"` (setting `missing_field_rate_micro=0.0` on loss-only `MT5EvaluationResult` in `app/extraction/mt5/evaluation.py`). In `app/extraction/mt5/comparison.py`, add guardrail `"matching_metric_contract"` to `COHORT_GUARDRAILS` verifying `candidate_metrics.get("metric_contract") == baseline_metrics.get("metric_contract") == "mt5_body_v2"` so `v1`-contract metrics cannot be mixed with `v2`-contract metrics.
- [ ] **1.2 Phase 1 tests.** Update `tests/extraction/mt5/test_metrics_evaluation.py`, `tests/extraction/mt5/test_model_training.py`, and `tests/extraction/mt5/test_validation_comparison.py` to verify: (a) a multi-line address `"BSMG Worldwide\n625 N. Michigan Ave., Ste. 2500\nChicago, IL 60611-3110"` is grounded (`ungrounded_digits is False`) when `"2-09-00"` sits between `"2500"` and `"60611-3110"` in `page_words`, whereas `"$48,500.00"` (`"48"`, `"500"`, `"00"` appearing only in separate unrelated tokens `"48"`, `"500"`, `"10.00"`) is still flagged (`ungrounded_digits is True`); (b) `missing_field_rate_micro` and `missing_field_rate_mean` are both exported accurately under `metric_contract == "mt5_body_v2"`; and (c) `compare_mt5_validation_runs` rejects mismatched `metric_contract` pairs with `guardrails["matching_metric_contract"] is False`.

### Phase 2 — Column-Aware Visual Line Segmentation and True Subword `head_tail` Tokenization Across Training, Evaluation, and PDF Inference

- [ ] **2.1 Preserve `XYCut` block contiguity, split wide horizontal column gaps, and implement subword-level `head_tail` tokenization in `app/extraction/mt5/formatting.py`.** In `app/extraction/mt5/formatting.py` (`EncoderPageFormatter`): (a) add field `column_gap: float = 0.12` (validating `0.0 < self.column_gap <= 1.0` in `__post_init__`); (b) update `_rows(cls, words: Sequence[str], boxes: Sequence[Sequence[float]], *, column_gap: float = 0.12) -> list[list[int]]` so consecutive words in incoming `XYCut` order stay on the same visual line segment only when `abs(center - segment_median_center) <= tolerance`, `box[0] >= prev_box[0]`, and `box[0] - prev_box[2] <= column_gap` (starting a new line segment whenever a column wraps vertically, wraps leftward, or crosses a horizontal gap `> column_gap`, so side-by-side columns are never interleaved and right-column segments receive their own `<x:XX><y:YY>` prefix in `MT5SpatialMode.LINE_YX`); (c) add `format_untruncated(self, pages: Sequence[Mapping]) -> list[str]` returning full page prompt(s) without whitespace-word truncation (keeping `format(pages)` intact for backward-compatible string inspection); and (d) add `encode_pages(self, pages: Sequence[Mapping], tokenizer: Any) -> list[dict[str, Any]]` that tokenizes `format_untruncated(pages)` with `add_special_tokens=True, truncation=False`: when `len(input_ids) <= self.max_source_length`, keep `input_ids` unchanged; when `len(input_ids) > self.max_source_length`, detach a trailing `tokenizer.eos_token_id` if present (`budget = self.max_source_length - len(suffix)`), keep `head = (budget + 1) // 2` leading subwords plus `tail = budget - head` trailing subwords plus `suffix`, and return `{"input_ids": ids, "attention_mask": [1] * len(ids), "prompt": prompt}` per chunk (`len(ids) == self.max_source_length`).
- [ ] **2.2 Wire `EncoderPageFormatter.encode_pages` into `app/extraction/mt5/dataset.py` and `app/extraction/mt5/inference.py`.** In `app/extraction/mt5/dataset.py` (`MT5InvoiceDataset.__init__`), replace the two-step `formatter.format(...)` + `tokenizer(..., truncation=True, max_length=max_source_length)` right-truncation call with `self.formatter.encode_pages(record.get("pages", []), tokenizer)` so `head_tail` preserves last-page subwords up to `max_source_length` identically during training and evaluation. In `app/extraction/mt5/inference.py` (`MT5InferenceService.predict_prepared`), encode `prepared.pages` via `loaded.formatter.encode_pages(prepared.pages, loaded.tokenizer)` and pad the resulting `input_ids` / `attention_mask` batch tensors with `loaded.tokenizer.pad_token_id` on `loaded.device` (recording the prompts in `trace_output`) so live PDF inference matches training/evaluation subword `head_tail` tokenization bit-for-bit.
- [ ] **2.3 Phase 2 tests.** Update `tests/extraction/mt5/test_codec_formatting.py`, `tests/extraction/mt5/test_preprocess_dataset.py`, and `tests/extraction/mt5/test_inference.py` to verify: (a) on a two-column header where `XYCut` orders Left Seller lines before Right Client lines (or where two columns share a y-band separated by `> 0.12` page width), `EncoderPageFormatter` keeps each column segment separate and emits distinct `<x:08><y:..>` and `<x:62><y:..>` coordinates in `line_yx` mode; (b) when `600` multi-subword tokens tokenize to `> max_source_length` subwords despite having `< max_source_length` whitespace words, `EncoderPageFormatter.encode_pages`, `MT5InvoiceDataset`, and `MT5InferenceService.predict_prepared` all retain both `<page:0>` head subwords, final-page `"TOTAL"` / `"100.00"` tail subwords, and trailing `eos_token_id` within `max_source_length`; and (c) documents with `<= max_source_length` subwords produce bit-identical `input_ids` to `tokenizer(prompt, add_special_tokens=True, truncation=False)`.

### Phase 3 — Full-Epoch `history.csv` Compatibility with `summarize_run.py` and Documentation Updates

- [ ] **3.1 Set `VAL_GENERATION_START_EPOCH` default to `1` in `infra/scripts/mt5/train_body.sh` and update `mT5` documentation.** In `infra/scripts/mt5/train_body.sh` (keeping every line `<= 80` characters), change `VAL_GENERATION_START_EPOCH="${VAL_GENERATION_START_EPOCH:-3}"` to `VAL_GENERATION_START_EPOCH="${VAL_GENERATION_START_EPOCH:-1}"` (matching `MT5TrainingParams` and `MT5Config` defaults) so standard training runs evaluate validation generation on every epoch `1..N` and never emit empty warmup cells in `history.csv` that break `.agents/skills/results-analysis/scripts/summarize_run.py`. Update `docs/models/mt5.md` and `docs/metrics.md` to document `metric_contract = "mt5_body_v2"` (per-whitespace-token digit grounding and `missing_field_rate_micro`), subword-level `head_tail` truncation, column-gap visual line segmentation (`column_gap = 0.12`), and default `VAL_GENERATION_START_EPOCH=1`.
- [ ] **3.2 Phase 3 tests.** Update `tests/commands/test_mt5_scripts.py` to assert that `train_body.sh` passes `--val-generation-start-epoch 1` when `VAL_GENERATION_START_EPOCH` is unset while still honoring explicit environment overrides, passes `bash -n`, and keeps all lines `<= 80` characters.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/extraction/mt5/test_metrics_evaluation.py tests/extraction/mt5/test_codec_formatting.py tests/extraction/mt5/test_preprocess_dataset.py tests/extraction/mt5/test_untied_embeddings.py tests/extraction/mt5/test_model_training.py tests/extraction/mt5/test_validation_comparison.py tests/extraction/mt5/test_inference.py tests/pipelines/test_mt5_pipeline.py tests/commands/test_mt5_cli.py tests/commands/test_mt5_scripts.py`
- `rtk bash -n infra/scripts/mt5/train_body.sh infra/scripts/mt5/evaluate_body.sh infra/scripts/mt5/predict.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

Model evaluation on real DocILE artifacts, GPU retraining, ClearML publication, and `results-analysis` report updates are excluded from `$implement-plan` and executed in strict validation-first order afterward:

1. **Priority 1 — Zero-retraining validation replay on existing `mt5_body_v2_none/output/best.pt` (`n = 494`, zero `test` access)**:
   Re-score the existing `v2` Epoch-8 checkpoint under `metric_contract = "mt5_body_v2"` and subword `head_tail` to establish the canonical `v2` 1D greedy control baseline, then test `--constrain-decoding` (`NUM_BEAMS=1` and `NUM_BEAMS=2`) via paired bootstrap comparison:
   ```bash
   VALIDATION_ONLY=1 \
     CHECKPOINT_PATH=./runs/mt5_body_v2_none/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_v2_none_reval/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_v2_none_reval/diagnostics \
     ./infra/scripts/mt5/evaluate_body.sh

   VALIDATION_ONLY=1 CONSTRAIN_DECODING=true NUM_BEAMS=1 \
     CHECKPOINT_PATH=./runs/mt5_body_v2_none/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_v2_none_constrained/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_v2_none_constrained/diagnostics \
     COMPARE_VALIDATION=./runs/mt5_body_v2_none_reval/output \
     ./infra/scripts/mt5/evaluate_body.sh

   VALIDATION_ONLY=1 CONSTRAIN_DECODING=true NUM_BEAMS=2 \
     CHECKPOINT_PATH=./runs/mt5_body_v2_none/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_v2_none_beam2/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_v2_none_beam2/diagnostics \
     COMPARE_VALIDATION=./runs/mt5_body_v2_none_reval/output \
     ./infra/scripts/mt5/evaluate_body.sh
   ```

2. **Priority 2 — Train `v3` 1D control (`SPATIAL_MODE=none`, clean subword `head_tail` multi-page supervision) and `v3` 2D spatial candidate (`SPATIAL_MODE=line_yx`, column-aware `<x:XX><y:YY>` tokens) on `validation` (`n = 494`, zero `test` access)**:
   ```bash
   VALIDATION_ONLY=1 SPATIAL_MODE=none \
     RUN_DIR=./runs/mt5_body_v3_none \
     ./infra/scripts/mt5/train_body.sh

   VALIDATION_ONLY=1 \
     CHECKPOINT_PATH=./runs/mt5_body_v3_none/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_v3_none_vs_v2/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_v3_none_vs_v2/diagnostics \
     COMPARE_VALIDATION=./runs/mt5_body_v2_none_reval/output \
     ./infra/scripts/mt5/evaluate_body.sh

   VALIDATION_ONLY=1 SPATIAL_MODE=line_yx \
     RUN_DIR=./runs/mt5_body_v3_line_yx \
     ./infra/scripts/mt5/train_body.sh

   VALIDATION_ONLY=1 \
     CHECKPOINT_PATH=./runs/mt5_body_v3_line_yx/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_v3_line_yx_eval/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_v3_line_yx_eval/diagnostics \
     COMPARE_VALIDATION=./runs/mt5_body_v3_none/output \
     ./infra/scripts/mt5/evaluate_body.sh
   ```

3. **Priority 3 — Promote the single approved validation winner (`selection_status == "approved"`, or highest approved 1D control) once to held-out `test` (`n = 479`), publish to ClearML, and generate the held-out report**:
   ```bash
   VALIDATION_ONLY=0 PUBLISH_CLEARML=1 \
     CHECKPOINT_PATH=./runs/mt5_body_v3_line_yx_eval/output/best.pt \
     OUTPUT_DIR=./runs/mt5_body_selected_test/output \
     DIAGNOSTIC_DIR=./runs/mt5_body_selected_test/diagnostics \
     ./infra/scripts/mt5/evaluate_body.sh

   uv run python .agents/skills/results-analysis/scripts/summarize_run.py \
     ./runs/mt5_body_selected_test/output \
     --family mt5 \
     --task invoice_body \
     --mode report \
     --reports-dir docs/reports \
     --model-name mt5-base
   ```
