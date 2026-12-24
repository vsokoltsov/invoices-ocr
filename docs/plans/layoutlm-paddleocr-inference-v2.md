# LayoutLMv3 Unified Inference Service v2 — Dual-Model Subtotal Isolation, Monetary and Currency Normalization, OCR Trace Diagnostics, and Per-Class Benchmarking

## 1. Evidence

- **Frozen benchmark runs and handoff**:
  - **Line Items (`v5`, frozen)**: [layoutlm_items_v5_20261222_190411_2](../../data/interim/layoutlm_items_v5_20261222_190411_2/output/test_metrics.json), [layoutlmv3-base_2026-12-22.md](../reports/layoutlmv3-base_2026-12-22.md#run-1-layoutlm_items_v5_20261222_190411_2-published-as-layoutlm_items_final_published), and [analysis_handoff.json](../reports/assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/analysis_handoff.json) (ClearML model `layoutlmv3-items-best`, ID `d61719eb688e478d85e0d57a5538484c`; `test_entity_f1 = 0.8106`, `macro_f1 = 0.8184`, `spatial_occurrence_f1 = 0.7456`).
  - **Invoice Body (`v6`, frozen)**: [layoutlm.md](../models/layoutlm.md#frozen-line-item-results) (ClearML model `layoutlmv3-body-best`, ID `0afb051abf774642aa58b2d5f2e9f208`).
- **Tuning budget and track status**:
  - Both `LayoutLMv3 — Invoice Body` and `LayoutLMv3 — Line Items` (`1 / 1` of `max_tuning_iterations_after_plateau <= 1` consumed) remain **frozen** for model training. External gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05` remains **`UNMEASURED`** (no `BERT` tasks are in scope). All changes in this plan are reference-free inference pipeline repairs and observability additions.
- **Empirical defects diagnosed on real-PDF dual-model inference (`data/interim/inference_results_json/`)**:
  1. **Dual-model `subtotal` overwrite defect (`subtotal.total == null` on `4 / 4` inspected invoices)**:
     - On `00e58b2b6e264f0e9c6e72d9`, `012199d317ca42acb42a9615`, `013bef0110c547a5ae729233`, and `01cfa3666a4b434eb246a939`, the body checkpoint (`0afb051abf774642aa58b2d5f2e9f208`) decodes `subtotal.total` with high confidence (`"491.30"` at `0.984`, `"500.00/"` at `0.982`, `"3,966.00"` at `0.941`, and `"$1,870.00"` at `0.885`).
     - However, the line-items checkpoint (`d61719eb688e478d85e0d57a5538484c`) includes `AUXILIARY_TABLE_BOUNDARY_FIELDS` (`"subtotal.total": "TABLE_FOOTER_TOTAL"`, `"subtotal.tax": "TABLE_FOOTER_TAX"`). In `app/extraction/layoutlm/inference_inspection.py`, `LayoutLMDocumentInspector.__init__` builds `self.body_fields` using `if field in schema.field_to_entity` instead of requiring the public entity (`schema.field_to_entity.get(field) == FIELD_TO_ENTITY[field]`). Consequently, the items inspector populates `self.body_fields = {"subtotal.tax": "TABLE_FOOTER_TAX", "subtotal.total": "TABLE_FOOTER_TOTAL"}`, maps `TABLE_FOOTER_*` to `"O"` via `public_label_lookup`, emits `"subtotal": {"tax": null, "total": null}` from `assemble()`, and overwrites the body model's `"subtotal"` dictionary inside `LayoutLMDocumentInspector.merge()`.
  2. **Unnormalized monetary amounts, embedded currency symbols, and missing OCR debug visibility**:
     - In DocILE `trainval` (`n = 5,680` documents), `21,363 / 43,058` (`49.6%`) of `line_item_unit_price_gross` and `line_item_amount_gross` spans include currency symbols or ISO-4217 codes inside the table cell (for example, `"$3.75"` on `00e58b2b6e264f0e9c6e72d9` and `"$125.00"` / `"$375.00"` on `01cfa3666a4b434eb246a939`), while raw OCR totals carry thousand separators or trailing punctuation (`"3,966.00"`, `"500.00/"`, `"200."`). Public inference JSON returns raw span strings without canonical decimal formatting or an explicit currency field.
     - In addition, `--trace-output` records decoded spans and word probabilities after reading-order projection, but omits the resolved `PdfPageCache` OCR artifact path and raw pre-`XYCut` `DetectedPage` words and OCR confidence scores needed to separate PaddleOCR errors from LayoutLMv3 errors.
  3. **Lack of warm per-invoice, per-class benchmarking and consumer-ready observer hooks**:
     - `commands.cli predict layoutlm` currently accepts a single `--pdf`, mixing Python startup and checkpoint loading with single-document execution, and records no stage or class durations.
     - Transitioning `LayoutLMInferenceService` into a production consumer requires an observer interface (`InferenceObserver`) that writes exact per-invoice, per-class JSONL latency records (`timings.jsonl`, with `torch.cuda.synchronize()` around GPU steps) during remote GPU CLI benchmarks while allowing a future consumer service to attach Prometheus histograms and counters to the identical execution hooks without high-cardinality `document_id` labels.

## 2. Invariants

- **Frozen checkpoints and untouched evaluation contracts**:
  - `layoutlmv3-body-best` and `layoutlmv3-items-best` weights, processors, `o_bias`, `min_selection_confidence`, `use_crf`, and `input_size` (`224 x 224`) remain unchanged.
  - Training and benchmark evaluation pipelines (`DocumentJSONInspector` in `app/extraction/layoutlm/document_inspection.py` and `evaluate layoutlm`) remain unmodified.
- **Strict public-versus-auxiliary schema isolation**:
  - `LayoutLMDocumentInspector` treats a field as a public body field if and only if `schema.field_to_entity.get(field) == FIELD_TO_ENTITY[field]`, and as a public line-item field if and only if `schema.field_to_entity.get(field) == ITEM_FIELD_TO_ENTITY[field]`. Auxiliary boundary labels (`TABLE_FOOTER_TOTAL`, `TABLE_FOOTER_TAX`, `TABLE_FOOTER_NET`) never trigger body-section assembly.
  - `LayoutLMDocumentInspector.merge()` rejects duplicate public section keys across models with `ValueError` so one model can never silently overwrite another model's public output.
- **Language-agnostic monetary normalization (`PREDICTION_CONTRACT = "layoutlm-inference-v2"`)**:
  - Monetary fields (`subtotal.tax`, `subtotal.total`, `items[*].fields.unit_price`, and `items[*].fields.total_price`) are normalized to canonical two-decimal numeric strings (for example, `"$3.75"` -> `"3.75"`, `"3,966.00"` -> `"3966.00"`, `"500.00/"` -> `"500.00"`, `"200."` -> `"200.00"`) using `FieldValueNormalizer.canonical_amount`, Unicode currency symbol detection (`unicodedata.category(ch) == "Sc"`), and `babel.numbers.list_currencies()` ISO-4217 codes — with **zero** English-word regular expressions. Unparseable non-empty predictions fall back to whitespace-trimmed text with leading/trailing currency tokens removed rather than silently becoming `None`.
  - Document currency is exposed deterministically as `subtotal.currency` (`str | None`, normalized to an uppercase ISO-4217 code such as `"USD"` or `"EUR"` when an ISO-4217 token is present on a predicted monetary span or its adjacent same-line OCR context, or to the detected currency symbol such as `"$"`, `"€"`, or `"£"` when only a symbol is present, or `None` when no currency marker exists). Raw pre-normalization span text remains preserved inside `--trace-output`.
- **CUDA-accurate per-class benchmarking and leakage boundaries**:
  - GPU steps synchronize `torch.cuda` only when an active benchmark observer measures a `"cuda"` device tensor operation; default inference with no observer (`NullInferenceObserver`) adds zero synchronization or file I/O overhead.
  - `reference_leakage_in_inference == 0`; zero edits under `.agents/`; zero `BERT` tasks; no live ClearML network calls or GPU runs during `$implement-plan`.

## 3. Implementation

### Phase 1 — Public Schema Isolation (`subtotal` Fix), Monetary Normalization, and OCR Trace Diagnostics

- [ ] **1.1 Isolate public body and item fields from auxiliary labels and harden `merge` in `app/extraction/layoutlm/inference_inspection.py`.** Update `LayoutLMDocumentInspector.__init__` in `app/extraction/layoutlm/inference_inspection.py` so `self.body_fields` retains only entries where `schema.field_to_entity.get(field) == entity` for `field, entity in FIELD_TO_ENTITY.items()`, and `self.item_fields` retains only entries where `schema.field_to_entity.get(field) == entity` for `field, entity in ITEM_FIELD_TO_ENTITY.items()`, preventing `AUXILIARY_TABLE_BOUNDARY_FIELDS` (`TABLE_FOOTER_TOTAL`, `TABLE_FOOTER_TAX`) on a line-item checkpoint from assembling an empty `"subtotal"` section. Update `LayoutLMDocumentInspector.merge` to raise `ValueError` if two model outputs ever emit the same public top-level section key (`"invoice"`, `"payment_instructions"`, `"subtotal"`, or `"items"`).
- [ ] **1.2 Implement language-agnostic `MonetaryNormalizer` in `app/extraction/layoutlm/monetary.py` and add raw OCR diagnostics to `--trace-output` in `app/extraction/layoutlm/inference.py` and `app/extraction/layoutlm/inference_inspection.py`.** Create `app/extraction/layoutlm/monetary.py` implementing `MonetaryNormalizer` using `unicodedata` (`category == "Sc"`), `babel.numbers.list_currencies()`, and `FieldValueNormalizer.canonical_amount` (`app/extraction/layoutlm/occurrence.py`): (a) parse leading or trailing currency markers (`US$`, `CA$`, `A$`, ISO-4217 codes, and Unicode `Sc` symbols) and trailing OCR punctuation (`/`, `:`) from monetary strings; (b) normalize `subtotal.tax`, `subtotal.total`, `items[*].fields.unit_price`, and `items[*].fields.total_price` to canonical `"0.00"` decimal strings (preserving negative signs and falling back to currency-stripped text only when decimal parsing fails); and (c) resolve `subtotal.currency` (`str | None`) from predicted monetary spans (`subtotal.total`, `subtotal.tax`, and `items[*].fields.{unit_price,total_price}`) and adjacent same-row `context_words` within `4` median word heights of `subtotal.total` or `subtotal.tax` (preferring explicit 3-letter ISO-4217 codes over ambiguous symbols such as `"$"`, and emitting `"subtotal": {"currency": None, "tax": None, "total": None}` on empty body outputs while keeping `"subtotal"` absent in items-only mode unless body fields are active). Bump `PREDICTION_CONTRACT` in `app/extraction/layoutlm/inference.py` to `"layoutlm-inference-v2"`, extend `PreparedInvoiceAttachment` with OCR provenance metadata (`ocr_source: str`, `ocr_cache_path: Path | None`, `ocr_cache_hit: bool`, and raw per-page word records `{page, width, height, dpi, words: [{text, bbox, confidence}]}`), and include an `"ocr"` diagnostic block in `--trace-output` without altering the public prediction payload.
- [ ] **1.3 Phase 1 tests.** Create `tests/extraction/layoutlm/test_monetary.py` and update `tests/extraction/layoutlm/test_inference_inspection.py` and `tests/extraction/layoutlm/test_inference.py` verifying: (a) dual-model (`body` + `items` with `grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))` containing `TABLE_FOOTER_TOTAL` and `TABLE_FOOTER_TAX`) preserves the body model's `subtotal.total` and `subtotal.tax` instead of overwriting them with `None`; (b) `LayoutLMDocumentInspector.merge` raises `ValueError` on duplicate public section keys; (c) `MonetaryNormalizer` formats `"$3.75"` -> `"3.75"`, `"$1,870.00"` -> `"1870.00"`, `"500.00/"` -> `"500.00"`, `"200."` -> `"200.00"`, and `"(12.50)"` -> `"-12.50"`, resolves `subtotal.currency` (`"USD"` from `"USD 100.00"` or adjacent `"USD"` token, `"$"` from `"$3.75"`, `None` when absent), and leaves `items[*].fields.quantity` and `description` untouched; and (d) `--trace-output` includes the `"ocr"` block (`source`, `cache_path`, `cache_hit`, and raw words) while leaving the returned prediction dictionary identical to an untraced call.

### Phase 2 — Pluggable `InferenceObserver` Protocol and Per-Class Granular Benchmarking

- [ ] **2.1 Create `app/extraction/layoutlm/benchmark.py` with `InferenceObserver`, CUDA-synchronized `DocumentTimingTracker`, and `JsonlBenchmarkObserver`.** Create `app/extraction/layoutlm/benchmark.py` defining: (a) frozen dataclasses `StepTiming(component: str, step: str, elapsed_ms: float, metadata: dict[str, int | float | str | bool])`, `StartupBenchmarkRecord(record_type: str, mode: str, device: str, model_ids: tuple[str, ...], steps_ms: dict[str, float], total_ms: float)`, `InvoiceBenchmarkRecord(record_type: str, document_id: str, pdf_path: str, mode: str, device: str, page_count: int, word_count: int, ocr_source: str, ocr_cache_hit: bool, window_counts: dict[str, int], steps_ms: dict[str, float], steps: tuple[StepTiming, ...], total_ms: float)`, and `BenchmarkSummaryRecord(record_type: str, invoice_count: int, total_pages: int, mean_invoice_ms: float, p50_invoice_ms: float, p95_invoice_ms: float, mean_steps_ms: dict[str, float])`; (b) `InferenceObserver` (`typing.Protocol`) with `on_startup(record: StartupBenchmarkRecord) -> None`, `on_step(document_id: str, timing: StepTiming) -> None`, and `on_invoice(record: InvoiceBenchmarkRecord) -> None` so a consumer service can attach Prometheus `Histogram` and `Counter` metrics directly without `document_id` label cardinality; (c) `NullInferenceObserver` (zero-overhead default) and `DocumentTimingTracker` (`@contextmanager def measure(component: str, step: str, *, device: torch.device | None = None, **metadata)` using `time.perf_counter()` and calling `torch.cuda.synchronize(device)` before and after the block only when an active observer is enabled and `device is not None and device.type == "cuda" and torch.cuda.is_available()`, accumulating repeated batch calls such as `LayoutLMFieldExtractor.forward` into deterministic millisecond totals); and (d) `JsonlBenchmarkObserver(output_path: Path)`, writing `record_type="startup"`, per-document `record_type="invoice"`, and `close()` / context-exit `record_type="summary"` JSON lines in UTF-8.
- [ ] **2.2 Instrument `PaddleOCRDetector`, `InvoiceAttachmentPreprocessor`, `LayoutLMDocumentInspector`, and `LayoutLMInferenceService` with per-class timing spans.** Update `app/detection/paddleocr/engine.py` to expose `detect_rendered_with_status` (or return cache-hit status alongside `DetectedPage` tuples while keeping `detect_rendered` backward-compatible) and report `PaddleOCRDetector.load_backend` initialization timing when lazily invoked. Update `app/extraction/layoutlm/inference.py` and `app/extraction/layoutlm/inference_inspection.py` to accept an optional `observer: InferenceObserver` on `LayoutLMInferenceService.from_settings` / `__init__` and measure granular class-level steps for every invoice: startup (`ClearMLModelCache.resolve.<role>`, `LoadedLayoutLMModel.load.<role>`, `PaddleOCRDetector.load_backend`), attachment preparation (`PdfPageCache.render`, `PaddleOCRDetector.detect_rendered` or `DocileInvoicePages.load`, `OCRReadingOrder.build`, `XYCut.reorder_words`, `LayoutLMv3ImageProcessor.preprocess`), per-model execution prefixed or tagged by role `body` / `items` (`InvoiceDataset.tokenize_windows`, `LayoutLMFieldExtractor.forward`, `GroupedBIOCRF.decode`, `GroupedBIOCRF.span_marginals`, `FieldWindow.from_batch`, `LayoutLMSpanDecoder.decode`, `InvoiceJSONBuilder.build`, `TableRegionDetector.detect`, `LineItemRowClusterer.cluster`, `MonetaryNormalizer.normalize`), and `LayoutLMDocumentInspector.merge`. Ensure `prepare_attachment` + `predict_prepared` pass the per-document timing tracker cleanly between steps so split consumer calls and `predict_pdf` emit complete `InvoiceBenchmarkRecord` timings.
- [ ] **2.3 Phase 2 tests.** Create `tests/extraction/layoutlm/test_benchmark.py` and extend `tests/extraction/layoutlm/test_inference.py` verifying: (a) every expected startup and per-class step key is recorded in `InvoiceBenchmarkRecord.steps_ms` across `body`, `line_items`, and `full` dual-model runs, including `ocr_cache_hit=False` on first PDF run and `ocr_cache_hit=True` on cached rerun; (b) `DocumentTimingTracker` invokes `torch.cuda.synchronize` only when an active observer measures a `"cuda"` device step and never synchronizes under `NullInferenceObserver`; (c) `JsonlBenchmarkObserver` writes valid `startup`, per-invoice `invoice`, and `summary` (`p50_invoice_ms`, `p95_invoice_ms`, `mean_steps_ms`) JSONL records; and (d) a custom `InferenceObserver` test double mimicking Prometheus `Histogram.observe(elapsed_ms / 1000)` and `Counter.inc()` receives every class step without requiring `document_id` labels.

### Phase 3 — Warm Multi-PDF CLI Benchmarking, Shell Wrapper Support, and Documentation

- [ ] **3.1 Extend `predict layoutlm` in `commands/cli.py` for warm multi-PDF batch runs and `--benchmark-output`.** Update `commands/cli.py` so `predict layoutlm` accepts repeatable `--pdf PATH` (`action="append"`) and/or `--pdf-dir PATH` (discovering sorted `*.pdf` files directly inside `--pdf-dir`, requiring at least one PDF input across `--pdf` and `--pdf-dir`), `--output-dir PATH` (required instead of `--output` and `--trace-output` when processing more than one PDF, writing `<output_dir>/<document_id>.json` atomically per invoice, and optional `--trace-dir PATH` writing `<trace_dir>/<document_id>.trace.json`), and `--benchmark-output PATH` (creating a new JSONL file via `JsonlBenchmarkObserver`, rejecting existing files or symlinks and validating path conflicts against all PDF inputs, `--pdf-dir`, `--checkpoint-dir`, `--cache-dir`, `--models-cache-dir`, `--docile-raw`, `--output`, `--output-dir`, `--trace-output`, and `--trace-dir`). Preserve single-PDF `--pdf PATH [--output FILE] [--trace-output FILE]` behavior identically so existing callers stay compatible while warm multi-PDF runs load `LayoutLMInferenceService` once and benchmark every invoice sequentially.
- [ ] **3.2 Update `infra/scripts/layoutlm/predict.sh`, `docs/cli.md`, and `docs/models/layoutlm.md` for batch benchmarking and `layoutlm-inference-v2`.** Update `infra/scripts/layoutlm/predict.sh` (keeping lines `<= 80` characters) to forward `BENCHMARK_OUTPUT` (`--benchmark-output`) and support either a single `<pdf_path_or_docile_id>` or a directory of PDFs (`--pdf-dir` with `OUTPUT_DIR`, defaulting to `./predictions` when a directory is passed). Update `docs/cli.md` and `docs/models/layoutlm.md` to document `layoutlm-inference-v2` (`subtotal.currency` and canonical decimal normalization for monetary fields), the `"ocr"` block inside `--trace-output`, warm multi-PDF benchmarking (`--pdf-dir`, `--output-dir`, `--trace-dir`, `--benchmark-output`), the JSONL `startup` / `invoice` / `summary` record schema, and how a Kafka/API consumer attaches a Prometheus `InferenceObserver` to `LayoutLMInferenceService`.
- [ ] **3.3 Phase 3 tests.** Update `tests/commands/test_predict_layoutlm_cli.py` and `tests/commands/test_predict_items_script.py` verifying: (a) single-PDF CLI backward compatibility (`--pdf` + stdout or `--output`); (b) warm multi-PDF execution via multiple `--pdf` flags and `--pdf-dir` + `--output-dir` + `--benchmark-output`, asserting `LayoutLMInferenceService.from_settings` is called once across `N` invoices while `predict_pdf` runs `N` times and produces `startup`, `N` `invoice`, and `summary` JSONL lines; (c) CLI validation errors when `--output` or `--trace-output` is combined with multiple PDFs, when `--pdf-dir` contains no PDFs, or when `--benchmark-output` conflicts with inputs/outputs or already exists; and (d) `bash -n` and argument-forwarding checks for `infra/scripts/layoutlm/predict.sh` with `BENCHMARK_OUTPUT` and directory mode.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/extraction/layoutlm/test_monetary.py tests/extraction/layoutlm/test_benchmark.py tests/extraction/layoutlm/test_inference_inspection.py tests/extraction/layoutlm/test_inference.py tests/commands/test_predict_layoutlm_cli.py tests/commands/test_predict_items_script.py`
- `rtk bash -n infra/scripts/layoutlm/predict.sh infra/scripts/layoutlm/predict_items.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

Real-PDF inference, remote GPU benchmarking, and Prometheus consumer integration are excluded from `$implement-plan` and executed by the operator afterward:

1. **Re-verify the 4 DocILE test invoices (`subtotal.total`, `subtotal.currency`, stripped `$` item prices, and PaddleOCR trace)**:
   ```bash
   for id in \
     00e58b2b6e264f0e9c6e72d9 \
     012199d317ca42acb42a9615 \
     013bef0110c547a5ae729233 \
     01cfa3666a4b434eb246a939; do
     OUTPUT_PATH="data/interim/inference_results_json/${id}.json" \
     TRACE_OUTPUT="data/interim/inference_results_json/${id}.trace.json" \
       ./infra/scripts/layoutlm/predict.sh "${id}.pdf"
   done
   ```

2. **Run a warm per-invoice, per-class GPU benchmark across a PDF folder on the remote GPU server**:
   ```bash
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/docile-clearml/171adfc338fc42b5bc89d03c5f2b1b1a/pdfs \
     --output-dir ./data/interim/benchmark_predictions \
     --benchmark-output ./data/interim/benchmark_timings.jsonl \
     --device cuda
   ```
   Copy `./data/interim/benchmark_timings.jsonl` from the remote server to inspect `record_type="startup"`, each document's per-class `steps_ms`, and `record_type="summary"` (`p50_invoice_ms`, `p95_invoice_ms`, `mean_steps_ms`).

3. **Attach Prometheus metrics in the production consumer service using the same `InferenceObserver` hooks**:
   ```python
   from prometheus_client import Counter, Histogram
   from app.config import get_settings
   from app.extraction.layoutlm.benchmark import (
       InvoiceBenchmarkRecord,
       StartupBenchmarkRecord,
       StepTiming,
   )
   from app.extraction.layoutlm.inference import LayoutLMInferenceService

   STEP_SECONDS = Histogram(
       "invoice_inference_step_seconds",
       "Latency of each inference component step.",
       labelnames=("component", "step"),
   )
   INVOICE_SECONDS = Histogram(
       "invoice_inference_total_seconds",
       "End-to-end latency per invoice.",
       labelnames=("mode", "ocr_cache_hit"),
   )
   INVOICES_TOTAL = Counter(
       "invoice_inference_documents_total",
       "Processed invoices.",
       labelnames=("mode",),
   )

   class PrometheusInferenceObserver:
       def on_startup(self, record: StartupBenchmarkRecord) -> None:
           return None

       def on_step(self, document_id: str, timing: StepTiming) -> None:
           STEP_SECONDS.labels(timing.component, timing.step).observe(
               timing.elapsed_ms / 1000.0
           )

       def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
           INVOICE_SECONDS.labels(
               record.mode, str(record.ocr_cache_hit).lower()
           ).observe(record.total_ms / 1000.0)
           INVOICES_TOTAL.labels(record.mode).inc()

   service = LayoutLMInferenceService.from_settings(
       get_settings(), observer=PrometheusInferenceObserver()
   )
   ```
