# Shared PDF & PaddleOCR Inference Pipeline v4 — Safe PyMuPDF Born-Digital Fast Path, Compiled Batched Mobile/HPI PaddleOCR, Punctuation Word-Box Regrouping, and Zero-Empty Monetary Normalization

## 1. Evidence

- **Evaluated `v3` benchmark report and timing artifacts (`n = 1,000` official DocILE test PDFs, `1,321` pages, `NVIDIA RTX A6000`)**:
  - Diagnostic report: [layoutlmv3-inference-benchmark_2026-12-26.md](../reports/layoutlmv3-inference-benchmark_2026-12-26.md).
  - Raw benchmark export and GPU telemetry: [timings.jsonl](../../data/interim/layoutlm-v3.N5tvRl/timings.jsonl) (`mean = 2,590.35 ms` warm, `p50 = 1,953.53 ms`, `p95 = 6,531.07 ms`, `0.385` invoices/s) and [gpu.csv](../../data/interim/layoutlm-v3.N5tvRl/gpu.csv) (`mean GPU utilization = 20.25%`).
- **Frozen model checkpoints and track handoffs**:
  - **LayoutLMv3 — Invoice Body (`v6`, frozen)**: [layoutlmv3-base_2026-12-15.md](../reports/layoutlmv3-base_2026-12-15.md) (`layoutlmv3-body-best`, ID `0afb051abf774642aa58b2d5f2e9f208`).
  - **LayoutLMv3 — Line Items (`v5`, frozen)**: [layoutlmv3-base_2026-12-22.md](../reports/layoutlmv3-base_2026-12-22.md) and [analysis_handoff.json](../reports/assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/analysis_handoff.json) (`layoutlmv3-items-best`, ID `d61719eb688e478d85e0d57a5538484c`).
  - **mT5 — Invoice Body (`v2` active development)**: [mt5-base_2026-12-26.md](../reports/mt5-base_2026-12-26.md) and [mt5-body-v2.md](mt5-body-v2.md) (shares `PdfPageCache`, `PaddleOCRDetector`, and `MonetaryNormalizer` during live PDF inference via `predict mt5`).
- **Track freeze status and unknown gates**:
  - Both `LayoutLMv3` tracks have consumed `1 / 1` of `max_tuning_iterations_after_plateau <= 1` and remain **frozen** for model training; cross-track gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05` and held-out `mT5 — Invoice Body` test gates remain **`UNMEASURED`**. This plan modifies zero model weights and requires zero model retraining.
- **Measured latency and tokenization deficits in `v3` (`83.26%` of total wall time is now `PaddleOCRDetector`)**:
  1. **Unnecessary GPU OCR and `300 DPI` rasterization on born-digital vector PDFs (`1,043.7 s` / `48.33%` of all `v3` `PaddleOCR` time on DocILE, and `70%–85%` of live B2B traffic)**:
     - After `v3` accelerated non-OCR work by `5.25x` (`2,275.54 ms -> 433.63 ms`), `PaddleOCRDetector.detect_rendered` consumes `2,156.72 ms` mean (`1,497.1 ms` on 1-page, `3,362.7 ms` on 2-page, `6,272.4 ms` on 3-page PDFs — **`83.26%`** of total invoice time).
     - A direct `pymupdf` audit across all `1,000` official DocILE PDFs (`1,321` pages) completes in `5,126.2 ms` total (**`5.13 ms/invoice`**, `3.88 ms/page`) and partitions the corpus into: (a) **`377` pure born-digital PDFs + `5` hybrid PDFs (`560 / 1,321 = 42.39%` of pages)** containing clean vector words (`>= 10` words, `0` `\ufffd` replacement characters) and logo-only raster images (`max_single_image_coverage < 0.25`, `total_image_coverage < 0.35`); (b) **`350` scanned pages (`26.50%`) with full-page raster images (`image_coverage >= 0.90–1.00`) and noisy legacy scanner OCR overlays** (such as `".BJQRELIANCF"` in `00134dd365a24343b35b78c6.pdf`); and (c) **`394` image-only scanned pages (`29.83%`)** plus `17` sparse vector pages (`1.29%`).
     - Extracting vector `[x0, y0, x1, y1, word]` tokens directly via `pymupdf` on eligible born-digital pages eliminates **`1,043.7 s` (`48.33%`)** of `v3` `PaddleOCR` runtime in `~2.2 s`, removes `100%` of page rasterization in `MT5InferenceService` (text-only encoder), and reduces `LayoutLMInferenceService` born-digital rasterization from `300 DPI` (`8.42M` pixels) to `150 DPI` (`2.10M` pixels, `4x` smaller, matching `dpi_150` training for `224 x 224` visual patches).
  2. **Uncompiled eager `PP-OCRv6_medium` execution with `rec_batch_num = 6` on the remaining scanned pages (`20.25%` mean `RTX A6000` GPU utilization)**:
     - On true raster scans, `PaddleOCRDetector` currently runs default `PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec` + `use_textline_orientation = True` (`3` networks) without forwarding recognition batch size (`text_recognition_batch_size` / `rec_batch_num`, leaving recognition at Paddle's default `6` crops/launch across `150..300` line crops/page), detection side limit (`text_det_limit_side_len` / `det_limit_side_len`), or `FP16` TensorRT/ONNXRuntime precision (`precision="fp16"` alongside `enable_hpi=True` and `PP-OCRv5_mobile_det` / `PP-OCRv5_mobile_rec`).
  3. **`PP-OCRv6` `return_word_box = True` punctuation splitting (`601 / 1,000` PDFs) and empty-string `""` monetary values (`200 / 1,000` PDFs)**:
     - `PaddleWordSplitter._result_detections` yields raw character-class sub-boxes from `text_word`, splitting thousands separators (`"3,966.00" -> ['3', ',', '966.00']`, `2,903` times across `60.1%` of PDFs) and currency symbols (`"$375.00" -> ['$', '375.00']`, `8,503` times across `76.0%` of PDFs).
     - When a split `"$"` span is scored as a monetary field, `MonetaryNormalizer.canonical_amount("$")` strips `"$"` and returns `""` instead of `None` (`1,326` empty-string fields across `20.0%` of PDFs).

## 2. Invariants

- **Frozen model weights, contracts, and zero reference leakage**:
  - `LayoutLMv3` and `mT5` checkpoints, prediction contracts (`layoutlm-inference-v2`, `mt5-inference-v1`), `reference_leakage_in_inference == 0`, and language-agnostic zero-regex normalization rules remain unchanged.
- **Scan-overlay and hybrid-PDF safety guard (`PdfDigitalTextExtractor`)**:
  - In `PdfTextMode.AUTO` (default), a PDF page is eligible for direct `pymupdf` word extraction **only** when all four conditions hold on that page:
    1. Non-whitespace word count `>= DIGITAL_MIN_WORDS` (default `10`).
    2. Maximum single clipped raster image area `/ page_area < DIGITAL_MAX_SINGLE_IMAGE_COVERAGE` (default `0.25`).
    3. Summed clipped raster image area `/ page_area < DIGITAL_MAX_TOTAL_IMAGE_COVERAGE` (default `0.35`).
    4. Garbled token rate (tokens containing Unicode replacement `"\ufffd"` or ASCII control characters `0x00..0x1F`) `<= 0.02`.
  - Any page failing any check (including all `350` scanned DocILE pages with hidden legacy OCR overlays and any mixed page with a large embedded raster table) is routed to `PaddleOCRDetector`. Multi-page hybrid PDFs route eligible pages to `pymupdf` and ineligible pages to `PaddleOCRDetector` in a single batched call while preserving zero-based `page` indices.
- **Rotated-page geometry alignment**:
  - `PdfDigitalTextExtractor` transforms every `page.get_text("words")` box through `pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix`, shifts by `(-page.rect.x0, -page.rect.y0)`, normalizes by `(page.rect.width, page.rect.height)`, and clips to `[0.0, 1.0]` so `0°`, `90°`, `180°`, and `270°` rotated PDFs align identically with upright `page.get_pixmap()` images.
- **Whitespace word-box parity and non-empty monetary invariant**:
  - `PaddleWordSplitter` regroups `return_word_box = True` sub-word pieces back to the exact whitespace-delimited tokens of `rec_texts` using the `[min_x0, min_y0, max_x1, max_y1]` union bounding box of constituent sub-word boxes whenever non-whitespace sub-word text matches `rec_texts` tokens, falling back cleanly to existing box emission otherwise.
  - `MonetaryNormalizer.canonical_amount` returns `None` (never `""`) whenever currency stripping leaves an empty string.
- **Validation accuracy guardrails for mobile/HPI OCR selection (`n = 494` validation PDFs, zero test tuning)**:
  - OCR runtime settings (`PP-OCRv6_medium` + HPI vs. `PP-OCRv5_mobile` + HPI, `200 DPI` vs. `300 DPI`) must be compared on the `n = 494` `validation` split PDFs (never selected on `test`). Adopting `PP-OCRv5_mobile` or `200 DPI` requires `>= 2.0x` scanned-page OCR speedup with `<= 0.5 pp` (`0.005`) companion loss on `normalized_document_accuracy` and `bipartite_row_f1_2d` relative to `300 DPI` `PP-OCRv6_medium` (with regrouped word boxes); any setting exceeding `0.5 pp` validation loss is rejected in favor of `PP-OCRv6_medium` with `--ocr-enable-hpi --ocr-rec-batch-size 32 --ocr-precision fp16`.
- **Backward compatibility and protected files**:
  - Default `InferenceConfig.RENDER_DPI` remains `300`, and monkeypatched `PdfPageCache.render` or `PaddleOCRDetector.detect_rendered` hooks in existing unit tests continue to run the legacy path unchanged. Zero edits under `.agents/`; zero `BERT` edits.

## 3. Implementation

### Phase 1 — `PdfDigitalTextExtractor`, Selective Multi-DPI Page Cache, Batched/Compiled `PaddleOCR` Options, Punctuation Box Regrouping, and Monetary Null Guard

- [ ] **1.1 Implement `PdfDigitalTextExtractor` and selective multi-DPI rendering in `app/detection/paddleocr/models.py`, `app/detection/paddleocr/digital.py`, `app/detection/paddleocr/cache.py`, and `app/detection/paddleocr/__init__.py`.** In `app/detection/paddleocr/models.py`, add `PdfTextMode(StrEnum)` (`AUTO = "auto"`, `OCR_ONLY = "ocr_only"`, `DIGITAL_ONLY = "digital_only"`) and optional trailing field `source: str = "paddleocr"` on `DetectedPage`. Create `app/detection/paddleocr/digital.py` defining `DigitalPageAttempt(page: int, width: int, height: int, dpi: int, eligible: bool, words: tuple[DetectedWord, ...], max_single_image_coverage: float, total_image_coverage: float, reason: str)` and `PdfDigitalTextExtractor` (`min_words: int = 10`, `max_single_image_coverage: float = 0.25`, `max_total_image_coverage: float = 0.35`, `max_garbled_rate: float = 0.02`): open PDF bytes once via `pymupdf.open(stream=data, filetype="pdf")`, compute upright `page.rect` dimensions at `virtual_dpi`, compute clipped raster coverage from `page.get_image_info()`, extract `page.get_text("words")` transformed by `page.rotation_matrix` into `[0.0, 1.0]` normalized boxes (`confidence = 1.0`), enforce the four eligibility guards in `PdfTextMode.AUTO` (bypassing image/min-word rejection only in `PdfTextMode.DIGITAL_ONLY`, and returning `eligible = False` for all pages in `PdfTextMode.OCR_ONLY`), and build `DetectedPage(..., source="pymupdf")` for eligible pages. Extend `PdfPageCache.render_pages` (`app/detection/paddleocr/cache.py`) with optional `page_indices: Sequence[int] | None = None` and `page_dpis: Mapping[int, int] | None = None` (returning `()` immediately without opening `pymupdf` when `page_indices is not None and len(page_indices) == 0`, and using `page_dpis.get(index, render_dpi)` per selected page so born-digital pages can render at `150 DPI` while scanned pages render at `render_dpi`) and preserve `DetectedPage.source` in `load_ocr` / `save_ocr`. Export `DigitalPageAttempt`, `PdfDigitalTextExtractor`, and `PdfTextMode` in `app/detection/paddleocr/__init__.py`.
- [ ] **1.2 Add recognition batching, detection side-length limit, and precision settings in `app/config.py`, `.env.sample`, and `app/detection/paddleocr/engine.py`, regroup punctuation word boxes in `app/detection/paddleocr/postprocess.py`, and fix symbol-only empty amounts in `app/extraction/layoutlm/monetary.py`.** In `app/config.py` and `.env.sample`, extend `PaddleOCRConfig` (`PADDLEOCR_*`) with `REC_BATCH_SIZE: int = Field(default=32, gt=0)`, `DET_LIMIT_SIDE_LEN: int = Field(default=960, ge=320, le=4096)`, and `PRECISION: Literal["fp16", "fp32"] = "fp16"`, and extend `InferenceConfig` (`INFERENCE_*`) with `PDF_TEXT_MODE: PdfTextMode = PdfTextMode.AUTO`, `DIGITAL_RENDER_DPI: int = Field(default=150, ge=72, le=600)`, `DIGITAL_MIN_WORDS: int = Field(default=10, ge=1)`, `DIGITAL_MAX_SINGLE_IMAGE_COVERAGE: float = Field(default=0.25, ge=0.0, le=1.0)`, and `DIGITAL_MAX_TOTAL_IMAGE_COVERAGE: float = Field(default=0.35, ge=0.0, le=2.0)`. In `app/detection/paddleocr/engine.py` (`PaddleOCRDetector._build_backend` and `detect_pages_with_status`), forward `REC_BATCH_SIZE` (`text_recognition_batch_size` in modern `3.x` / `rec_batch_num` in legacy `2.x`), `DET_LIMIT_SIDE_LEN` (`text_det_limit_side_len` and `text_det_limit_type="max"` in `3.x` / `det_limit_side_len` and `det_limit_type="max"` in `2.x`), and `precision=self.config.PRECISION` (when `use_cuda` is `True`) whenever accepted by `inspect.signature(backend)` or `**kwargs`, and include selected `[page.page for page in pages]` in the `detect_pages_with_status` cache key so partial page subsets on hybrid PDFs never collide with full-PDF cache files. In `app/detection/paddleocr/postprocess.py` (`PaddleWordSplitter._result_detections`), regroup non-whitespace `(token, box)` pairs from `(word_texts[index], word_boxes[index])` back to whitespace-delimited tokens of `rec_texts[index]` (`re.finditer(r"\S+", text)`), emitting the `[min_x0, min_y0, max_x1, max_y1]` union bounding box of the constituent sub-boxes for each whitespace token so `"$3,966.00"` and `"1,586.40"` stay intact (falling back cleanly when sub-word characters diverge from `rec_texts[index]`). In `app/extraction/layoutlm/monetary.py` (`MonetaryNormalizer.canonical_amount`), return `cleaned.strip() or None` so symbol-only predictions (`"$"`, `"EUR"`, `"US$"`) normalize to `None` instead of `""`.
- [ ] **1.3 Phase 1 tests.** Create `tests/detection/paddleocr/test_digital.py` and update `tests/detection/paddleocr/test_engine_cache.py`, `tests/detection/paddleocr/test_postprocess.py`, and `tests/extraction/layoutlm/test_monetary.py` verifying: (a) `PdfDigitalTextExtractor` extracts exact `[0, 1]` boxes on `0°`, `90°`, `180°`, and `270°` rotated born-digital PDFs (including small `< 25%` logo images), rejects scanned pages with full-page raster images (`>= 25%` single or `>= 35%` total coverage) even when noisy overlaid text is present, and rejects pages with `\ufffd` garbled glyphs or `< min_words` words; (b) `PdfPageCache.render_pages` renders only requested `page_indices` at per-page `page_dpis` and performs zero work when `page_indices == ()`; (c) `PaddleOCRDetector` forwards `REC_BATCH_SIZE`, `DET_LIMIT_SIDE_LEN`, and `PRECISION` to both `3.x` and `2.x` backend signatures and isolates partial-page cache files; (d) `PaddleWordSplitter` regroups `['Total', ':', '$', '3', ',', '966.00']` into `['Total:', '$3,966.00']` with exact union boxes while keeping `['Narrow', 'wide']` unchanged; and (e) `MonetaryNormalizer.canonical_amount` returns `None` for `"$"`, `"US$"`, and `"EUR"`.

### Phase 2 — Digital-First & Hybrid Per-Page Routing in `LayoutLM` and `mT5` Inference Services and Source-Stratified Benchmark Summary

- [ ] **2.1 Integrate per-page digital fast path and selective OCR fallback into `app/extraction/layoutlm/inference.py` and `app/extraction/mt5/inference.py`.** Update `InvoiceAttachmentPreprocessor` and `LayoutLMInferenceService` (`app/extraction/layoutlm/inference.py`) and `MT5InvoicePreprocessor` and `MT5InferenceService` (`app/extraction/mt5/inference.py`) to configure `PdfDigitalTextExtractor` from `settings.INFERENCE`: when `docile_raw is None` and neither `cache.render` nor `detector.detect_rendered` is monkeypatched (`not legacy`), (a) run `PdfDigitalTextExtractor.extract` inside `timing.measure("PdfDigitalTextExtractor", "extract")` whenever `pdf_text_mode != PdfTextMode.OCR_ONLY`; (b) identify `digital_detections` (`eligible == True`, `source = "pymupdf"`) and `ocr_indices` (`eligible == False`); (c) in `MT5InvoicePreprocessor`, call `cache.render_pages(..., page_indices=ocr_indices)` and `detector.detect_pages_with_status` **only** when `ocr_indices` is non-empty (performing **zero** `get_pixmap` rendering and **zero** `PaddleOCR` calls when all pages are born-digital); (d) in `InvoiceAttachmentPreprocessor`, render born-digital pages at `digital_render_dpi` (`150 DPI`) for `224 x 224` `LayoutLMv3ImageProcessor` inputs and `ocr_indices` pages at `render_dpi`, calling `detector.detect_pages_with_status` **only** on the `ocr_indices` subset; (e) set document `ocr_source` to `"pymupdf"` (all pages digital), `"paddleocr"` (all pages OCR), or `"hybrid"` (mixed pages), record per-page `"source"` in `ocr_pages` / `--trace-output`, and skip startup `PaddleOCRDetector.warmup()` when `pdf_text_mode == PdfTextMode.DIGITAL_ONLY`.
- [ ] **2.2 Add `ocr_source`-stratified counts and mean latencies to `BenchmarkSummaryRecord` in `app/extraction/layoutlm/benchmark.py`.** Extend `BenchmarkSummaryRecord` and `JsonlBenchmarkObserver._summary` (`app/extraction/layoutlm/benchmark.py`) with `source_counts: dict[str, int]` and `source_mean_invoice_ms: dict[str, float]` grouped by `InvoiceBenchmarkRecord.ocr_source` (defaulting to `{}` on empty runs) so `timings.jsonl` summaries report exact document counts and mean wall time separately for `"pymupdf"`, `"paddleocr"`, and `"hybrid"` invoices alongside overall `mean_invoice_ms`, `p50_invoice_ms`, and `p95_invoice_ms`.
- [ ] **2.3 Phase 2 tests.** Extend `tests/extraction/layoutlm/test_inference.py`, `tests/extraction/mt5/test_inference.py`, and `tests/extraction/layoutlm/test_benchmark.py` verifying: (a) a born-digital PDF (`>= 10` words, `< 25%` raster coverage) executes `PdfDigitalTextExtractor.extract`, makes **zero** calls to `PaddleOCRDetector`, renders at `150 DPI` in `LayoutLMInferenceService`, and performs **zero** `render_pages` calls in `MT5InferenceService` while reporting `ocr_source == "pymupdf"`; (b) a scanned PDF with a full-page raster image and overlaid noisy text routes to `PaddleOCRDetector` (`ocr_source == "paddleocr"`); (c) a 2-page hybrid PDF (Page 0 born-digital, Page 1 full-page scan) sends only Page 1 to `PaddleOCRDetector`, merges Page 0 (`"pymupdf"`) and Page 1 (`"paddleocr"`) in page order, and records `ocr_source == "hybrid"`; and (d) `JsonlBenchmarkObserver` emits exact `source_counts` and `source_mean_invoice_ms` in the `"summary"` JSONL record.

### Phase 3 — CLI Options, Shell Wrappers (`predict.sh`), and Documentation

- [ ] **3.1 Expose born-digital fast-path and batched/compiled `PaddleOCR` flags on `predict layoutlm` and `predict mt5` in `commands/cli.py`.** Update `build_parser`, `predict_layoutlm`, and `predict_mt5` in `commands/cli.py` so both subcommands accept `--pdf-text-mode` (`choices=list(PdfTextMode)`, default `settings.INFERENCE.PDF_TEXT_MODE`), `--digital-render-dpi` (`type=int`, default `settings.INFERENCE.DIGITAL_RENDER_DPI`), `--digital-min-words` (`type=int`, default `settings.INFERENCE.DIGITAL_MIN_WORDS`), `--ocr-rec-batch-size` (`type=int`, default `settings.PADDLEOCR.REC_BATCH_SIZE`), `--ocr-det-limit-side-len` (`type=int`, default `settings.PADDLEOCR.DET_LIMIT_SIDE_LEN`), and `--ocr-precision` (`choices=("fp16", "fp32")`, default `settings.PADDLEOCR.PRECISION`), forwarding all values into `InferenceConfig` and `PaddleOCRConfig`.
- [ ] **3.2 Update `infra/scripts/layoutlm/predict.sh`, `infra/scripts/mt5/predict.sh`, `docs/cli.md`, `docs/models/layoutlm.md`, and `docs/models/mt5.md`.** Update `infra/scripts/layoutlm/predict.sh` and `infra/scripts/mt5/predict.sh` (keeping every line `<= 80` characters) to forward `INFERENCE_PDF_TEXT_MODE`, `INFERENCE_DIGITAL_RENDER_DPI`, `INFERENCE_DIGITAL_MIN_WORDS`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION`, `PADDLEOCR_DET_MODEL_NAME`, `PADDLEOCR_REC_MODEL_NAME`, `PADDLEOCR_REC_BATCH_SIZE`, `PADDLEOCR_DET_LIMIT_SIDE_LEN`, `PADDLEOCR_PRECISION`, and `PADDLEOCR_ENABLE_HPI` when set, and skip the `paddle` / `paddleocr` import pre-check in `infra/scripts/layoutlm/predict.sh` when `INFERENCE_PDF_TEXT_MODE=digital_only`. Update `docs/cli.md`, `docs/models/layoutlm.md`, and `docs/models/mt5.md` to document the two-tier PDF text extraction pipeline (`pymupdf` born-digital fast path with scan-overlay raster guard + compiled/batched `PaddleOCR` fallback), sub-word punctuation box regrouping, and recommended Kubernetes pod environment settings.
- [ ] **3.3 Phase 3 tests.** Extend `tests/commands/test_predict_layoutlm_cli.py`, `tests/commands/test_predict_items_script.py`, `tests/commands/test_mt5_cli.py`, and `tests/commands/test_mt5_scripts.py` verifying: (a) all new `--pdf-text-mode`, `--digital-render-dpi`, `--digital-min-words`, `--ocr-rec-batch-size`, `--ocr-det-limit-side-len`, and `--ocr-precision` flags wire into `InferenceConfig` and `PaddleOCRConfig` for both `predict layoutlm` and `predict mt5`; and (b) both `LayoutLM` and `mT5` `predict.sh` wrapper scripts pass `bash -n`, keep lines `<= 80` characters, and forward all new environment variables.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/detection/paddleocr/test_digital.py tests/detection/paddleocr/test_engine_cache.py tests/detection/paddleocr/test_postprocess.py tests/extraction/layoutlm/test_monetary.py tests/extraction/layoutlm/test_benchmark.py tests/extraction/layoutlm/test_inference.py tests/extraction/mt5/test_inference.py tests/commands/test_predict_layoutlm_cli.py tests/commands/test_predict_items_script.py tests/commands/test_mt5_cli.py tests/commands/test_mt5_scripts.py`
- `rtk bash -n infra/scripts/layoutlm/predict.sh infra/scripts/layoutlm/predict_items.sh infra/scripts/mt5/predict.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

GPU runtime benchmarking, validation-split OCR model selection, and Kubernetes container updates are excluded from `$implement-plan` and executed by the operator afterward:

1. **Validate `PP-OCRv5_mobile` + `200 DPI` + `HPI` vs. `PP-OCRv6_medium` + `HPI` on the `validation` split PDFs (`<= 0.5 pp` companion-loss guard before touching the `1,000`-PDF test benchmark)**:
   ```bash
   # 1. Server OCR control with HPI + batched rec=32 + FP16 + digital fast path:
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/validation_pdfs \
     --output-dir ./data/interim/val_ocr_v6_hpi \
     --benchmark-output ./data/interim/val_ocr_v6_hpi.jsonl \
     --device cuda --warmup-ocr --no-cache-images --fp16 \
     --pdf-text-mode auto --digital-render-dpi 150 \
     --no-ocr-textline-orientation \
     --ocr-rec-batch-size 32 --ocr-precision fp16 --ocr-enable-hpi

   # 2. Mobile OCR + 200 DPI candidate on the identical validation PDFs:
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/validation_pdfs \
     --output-dir ./data/interim/val_ocr_v5_mobile \
     --benchmark-output ./data/interim/val_ocr_v5_mobile.jsonl \
     --device cuda --warmup-ocr --no-cache-images --fp16 \
     --pdf-text-mode auto --render-dpi 200 --digital-render-dpi 150 \
     --no-ocr-textline-orientation \
     --ocr-det-model-name PP-OCRv5_mobile_det \
     --ocr-rec-model-name PP-OCRv5_mobile_rec \
     --ocr-rec-batch-size 32 --ocr-precision fp16 --ocr-enable-hpi
   ```
   Select `PP-OCRv5_mobile` + `--render-dpi 200` if scanned-page `PaddleOCRDetector` latency improves `>= 2.0x` with `<= 0.5 pp` validation accuracy drop; otherwise retain `PP-OCRv6_medium` with `--ocr-enable-hpi --ocr-rec-batch-size 32 --ocr-precision fp16`.

2. **Run the `v4` `1,000`-PDF warm GPU benchmark (`LayoutLMv3` full invoice, comparing directly against `v3` `mean = 2,590.35 ms`, `p50 = 1,953.53 ms`, `PaddleOCR = 2,156.72 ms`)**:
   ```bash
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/docile-clearml/171adfc338fc42b5bc89d03c5f2b1b1a/pdfs \
     --output-dir ./data/interim/benchmark_predictions_v4 \
     --benchmark-output ./data/interim/benchmark_timings_v4.jsonl \
     --device cuda --warmup-ocr --no-cache-images --fp16 \
     --pdf-text-mode auto --render-dpi 200 --digital-render-dpi 150 \
     --no-ocr-textline-orientation \
     --ocr-det-model-name PP-OCRv5_mobile_det \
     --ocr-rec-model-name PP-OCRv5_mobile_rec \
     --ocr-rec-batch-size 32 --ocr-precision fp16 --ocr-enable-hpi
   ```
   Verify in `benchmark_timings_v4.jsonl` and `benchmark_predictions_v4/`:
   - `summary.source_counts` separates `"pymupdf"` (`~377` docs), `"hybrid"` (`~5` docs), and `"paddleocr"` (`~618` docs), with `"pymupdf"` mean total invoice latency `< 400 ms` on `LayoutLMv3` (`< 200 ms` on `predict mt5`);
   - `0` empty-string `""` monetary values across all `1,000` JSON outputs (down from `1,326` across `200` docs in `v3`);
   - `0` intra-token comma/currency splits on unbroken `rec_texts` amounts (down from `2,903` comma splits across `601` docs in `v3`).

3. **Production Kubernetes pod configuration**:
   ```dockerfile
   ENV PADDLE_PDX_CACHE_HOME=/opt/models/paddlex \
       PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
       INFERENCE_WARMUP_OCR=true \
       INFERENCE_CACHE_IMAGES=false \
       INFERENCE_USE_FP16=true \
       INFERENCE_DEVICE=cuda \
       INFERENCE_PDF_TEXT_MODE=auto \
       INFERENCE_RENDER_DPI=200 \
       INFERENCE_DIGITAL_RENDER_DPI=150 \
       PADDLEOCR_DEVICE=cuda \
       PADDLEOCR_USE_TEXTLINE_ORIENTATION=false \
       PADDLEOCR_DET_MODEL_NAME=PP-OCRv5_mobile_det \
       PADDLEOCR_REC_MODEL_NAME=PP-OCRv5_mobile_rec \
       PADDLEOCR_REC_BATCH_SIZE=32 \
       PADDLEOCR_PRECISION=fp16 \
       PADDLEOCR_ENABLE_HPI=true
   ```
