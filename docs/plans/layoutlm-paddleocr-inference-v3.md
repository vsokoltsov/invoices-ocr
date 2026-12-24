# LayoutLMv3 Unified Inference Service v3 — Parallel Associative-Scan CRF, In-Memory RGB Page Pipeline, Eager Pod Warmup, Batched GPU PaddleOCR, and CUDA FP16 Execution

## 1. Evidence

- **Benchmark report and raw timing export (`n = 1,000` official DocILE test PDFs, `1,321` pages, `cuda`)**:
  - [layoutlmv3-inference-benchmark_2026-12-24.md](../reports/layoutlmv3-inference-benchmark_2026-12-24.md) and [benchmark_timings.jsonl](../../data/interim/benchmark_timings.jsonl) (`StartupBenchmarkRecord = 8,414.30 ms`; steady-state `n = 999` warm invoices: `mean = 4,671.24 ms`, `p50 = 3,885.58 ms`, `p95 = 9,605.80 ms`, `max = 18,778.49 ms`, `0.214` invoices/s).
- **Frozen checkpoints and benchmark handoffs**:
  - **Line Items (`v5`, frozen)**: [layoutlmv3-base_2026-12-22.md](../reports/layoutlmv3-base_2026-12-22.md#run-1-layoutlm_items_v5_20261222_190411_2-published-as-layoutlm_items_final_published) and [analysis_handoff.json](../reports/assets/layoutlmv3-base_2026-12-22/run_1_layoutlm_items_v5_20261222_190411_2/analysis_handoff.json) (`layoutlmv3-items-best`, ID `d61719eb688e478d85e0d57a5538484c`).
  - **Invoice Body (`v6`, frozen)**: [layoutlm.md](../models/layoutlm.md#frozen-line-item-results) (`layoutlmv3-body-best`, ID `0afb051abf774642aa58b2d5f2e9f208`).
- **Tuning budget and track status**:
  - Both `LayoutLMv3 — Invoice Body` and `LayoutLMv3 — Line Items` (`1 / 1` of `max_tuning_iterations_after_plateau <= 1` consumed) are **frozen** for model training. External gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05` remains **`UNMEASURED`** (no `BERT` tasks are in scope). All items in this plan are accuracy-preserving latency, memory, and Kubernetes startup optimizations.
- **Latency and startup deficits measured in `data/interim/benchmark_timings.jsonl` (`91.5%` of wall time sits outside the `LayoutLMv3` Transformers)**:
  1. **`PaddleOCRDetector.detect_rendered` (`51.29%` of warm wall time, `2,395.70 ms` mean, `6,108.42 ms` p95) and `50,193.90 ms` lazy initialization on Invoice #1**:
     - `commands/cli.py` forwards `--device cuda` to `InferenceConfig.DEVICE` while leaving `PaddleOCRConfig.DEVICE` at `"auto"`. In `app/detection/paddleocr/engine.py`, `PaddleOCR` `2.x` checks `self.config.DEVICE == "cuda"` (`False` when `"auto"`, silently running OCR on CPU) and `PaddleOCR` `3.x` omits explicit `"gpu:0"` device binding when `"auto"` is unresolved.
     - `PaddleOCRDetector` loads its backend lazily during the first document (`50.19 s` inside Invoice #1, causing `60.79 s` first-request latency instead of warming during Kubernetes pod startup), runs `USE_TEXTLINE_ORIENTATION = True` across every detected line even on upright digital PDFs, lacks configuration hooks for lightweight mobile detection/recognition model names (`PP-OCRv5_mobile_det`, `PP-OCRv5_mobile_rec`) and high-performance inference (`enable_hpi`), and invokes `predict(str(path))` one page PNG file at a time instead of passing in-memory RGB arrays.
  2. **`GroupedBIOCRF` Python-to-CUDA kernel-launch storm (`31.01%` of warm wall time, `1,448.62 ms` mean — `15.1x` slower than both `LayoutLMv3` forward passes combined at `96.23 ms`)**:
     - In `app/extraction/layoutlm/crf.py`, `_batched_viterbi` (`173.30 + 174.55 = 347.85 ms`) and `_batched_marginals` (`551.51 + 549.27 = 1,100.78 ms`) execute `O(L)` sequential Python `for position in range(max_len)` loops over tiny `[B, C, C]` (`C <= 19`, `< 3 KB`) CUDA tensors across `6` grouped heads, launching `~25,000–35,000` tiny CUDA kernels per invoice and packing word emissions twice per model.
     - Replacing `O(L)` sequential token loops with `O(log L)` parallel associative prefix scans in the tropical max-plus semiring (Viterbi) and log-sum-exp semiring (stacked forward-backward marginals) reduces `~750` sequential kernel launches per head to `<= 18` batched tensor operations (`<= 9` strides for `L <= 512`) while preserving exact Viterbi paths and `float32` marginals (`max_abs_diff < 1e-4`).
  3. **`300 DPI` PNG `zlib` disk round-trips (`9.17%`, `428.38 ms` mean) and unmeasured `FieldWindow` / `DataFrame` overhead (`4.16%` / `194.52 ms` + `0.89%` / `41.60 ms`)**:
     - `PdfPageCache.render` (`app/detection/paddleocr/cache.py`) compresses every `300 DPI` page (`~26 MB` raw RGB) to lossless PNG on disk, after which `PaddleOCRDetector` and `InvoiceAttachmentPreprocessor` immediately read and decompress that PNG twice in the same call.
     - `FieldWindow.from_batch` (`app/extraction/layoutlm/field_window.py`) is a Python generator (`yield`), so `_measure(..., "FieldWindow", "from_batch")` records `0.01 ms` while `.cpu()` transfers and per-word dictionary construction execute unmeasured; afterward, `LayoutLMSpanDecoder.decode` (`app/extraction/layoutlm/prediction.py`) spends `41.60 ms/invoice` constructing and sorting a `pandas.DataFrame` over words already deduplicated in `decode_windows`.
  4. **Eager `float32` `LayoutLMFieldExtractor.forward` on CUDA (`96.23 ms` mean, `2.06%`)**:
     - Running backbone forward passes under `torch.autocast(device_type="cuda", dtype=torch.float16)` uses GPU Tensor Cores and halves activation VRAM while keeping CRF decoding and marginals in `float32`.

## 2. Invariants

- **Frozen checkpoints, prediction contract, and numerical equivalence**:
  - Checkpoint weights, processors, `o_bias`, `min_selection_confidence`, `use_crf`, `input_size` (`224 x 224`), and `PREDICTION_CONTRACT = "layoutlm-inference-v2"` remain unchanged; `DocumentJSONInspector` and training/evaluation scripts remain untouched except where `GroupedBIOCRF` speedups preserve exact mathematical behavior.
  - Parallel `O(log L)` max-plus Viterbi (`GroupedBIOCRF._batched_viterbi`) must return the **exact same** decoded tag sequences as sequential Viterbi across single-token, padded, multi-head, and `-inf`-masked BIO inputs; parallel `O(log L)` log-sum-exp forward-backward (`GroupedBIOCRF._batched_marginals`) must produce finite (`isnan == False`) posteriors matching sequential forward-backward within `atol <= 1e-4, rtol <= 1e-4`.
  - Direct list-based `LayoutLMSpanDecoder` decoding must produce identical span dictionaries (`document_id`, `page`, `start`, `end`, `label`, `bbox`, `text`, `confidence`, `source_words`) to `pd.DataFrame` decoding on single-head and multi-head inputs.
- **In-memory RGB zero-disk-roundtrip invariant and backward compatibility**:
  - Rendered `pymupdf` RGB page buffers (`np.ndarray` of shape `(height, width, 3)`, `dtype=np.uint8`) are passed directly in memory to both `PaddleOCRDetector` and `LayoutLMv3ImageProcessor` during live preparation; when `INFERENCE_CACHE_IMAGES=false` (`--no-cache-images`), zero PNG files are written to disk while OCR JSON caching remains functional when `CACHE_DIR` is enabled.
  - Existing `PdfPageCache.render(pdf_path, render_dpi) -> tuple[Path, ...]` and `PaddleOCRDetector.detect_rendered(paths, render_dpi, refresh=...)` signatures remain backward-compatible for callers and unit-test mocks.
- **Kubernetes pod startup warmup and observability**:
  - `INFERENCE_WARMUP_OCR` defaults to `False` in `InferenceConfig` (so environments and unit tests without `paddleocr` installed continue to construct `LayoutLMInferenceService` lazily unless opted in), and when enabled (`INFERENCE_WARMUP_OCR=true`, `--warmup-ocr`, or explicit `service.warmup()`), loads `PaddleOCRDetector` and executes one `64 x 64` dummy RGB pass during startup, recording `PaddleOCRDetector.warmup` inside `StartupBenchmarkRecord.steps_ms` so Invoice #1 incurs `0 ms` of backend initialization.
  - Measured `InvoiceBenchmarkRecord.steps_ms` timers (including materialized `FieldWindow.from_batch` and per-word projection) cover the full post-CRF decoding pipeline without generator leakage.
- **Leakage and workspace boundaries**:
  - `reference_leakage_in_inference == 0`; zero language-specific regex rules; zero edits under `.agents/`; zero `BERT` tasks; no live ClearML network calls or external model downloads during `$implement-plan`.

## 3. Implementation

### Phase 1 — `O(log L)` Parallel Associative-Scan `GroupedBIOCRF`, Zero-`DataFrame` Span Decoding, CUDA `FP16` Autocast, and Complete `FieldWindow` Timing

- [ ] **1.1 Replace sequential `O(L)` token loops in `GroupedBIOCRF` (`app/extraction/layoutlm/crf.py`) with `O(log L)` parallel associative prefix scans and single-pass word packing.** Keep `negative_log_likelihood` training semantics intact in `app/extraction/layoutlm/crf.py`, and rewrite `_batched_viterbi` and `_batched_marginals` to eliminate `O(max_len)` Python loops: (a) implement `_scan_max_plus(potentials: torch.Tensor) -> torch.Tensor` (`ceil(log2(M))` doubling strides over `[N, M, C, C]` transition-plus-emission potentials, using an identity matrix with `0.0` on the diagonal and `-torch.inf` off-diagonal on padded positions where `mask[:, 1:]` is `False`) to compute all prefix Viterbi state scores `all_scores` (`[N, L, C]`) in parallel, compute all `backpointers` (`[N, L - 1, C]`) in one vectorized `(all_scores[:, :-1].unsqueeze(3) + transitions.view(1, 1, C, C)).argmax(dim=2)` operation, and backtrack on CPU (`backpointers.cpu().tolist()`) to preserve exact Viterbi path equality; (b) implement `_scan_log_semiring(potentials: torch.Tensor) -> torch.Tensor` (`ceil(log2(M))` doubling strides with `torch.logsumexp(left.unsqueeze(-1) + right.unsqueeze(-3), dim=-2)`) and compute both forward `alpha` and reversed backward `beta` prefixes in a **single** stacked `_scan_log_semiring(torch.cat([fwd_pot, rev_pot], dim=0))` call in `float32`; and (c) add `decode_and_marginals(self, emissions: torch.Tensor, word_ids: torch.Tensor, *, decode_o_bias: Sequence[float] | None = None, marginal_o_bias: Sequence[float] | None = None) -> tuple[torch.Tensor, torch.Tensor]` (plus a helper in `span_marginals` / `inference_inspection.py`) that packs `first_subtoken` word emissions **once per head** instead of twice while keeping standalone `decode()` and `marginals()` working identically.
- [ ] **1.2 Remove `pandas.DataFrame` from `LayoutLMSpanDecoder` (`app/extraction/layoutlm/prediction.py`), close the `FieldWindow` generator timer gap (`app/extraction/layoutlm/inference_inspection.py`), and add CUDA `FP16` autocast (`app/config.py`, `.env.sample`, `app/extraction/layoutlm/inference.py`).** In `app/extraction/layoutlm/prediction.py`, add `LayoutLMSpanDecoder.decode_records(self, records: Sequence[dict]) -> list[dict]` (and route `decode(words: pd.DataFrame | Sequence[dict])` through pure-Python grouping, confidence-descending `(document_id, page, word_index)` deduplication, and `(document_id, page, word_index)` sorting without constructing or sorting a `pd.DataFrame`), and call `decode_records(list(words.values()))` directly from `LayoutLMDocumentInspector.decode_windows` (`app/extraction/layoutlm/inference_inspection.py`). In `app/extraction/layoutlm/inference_inspection.py`, pass `device=batch.logits.device` to `_measure` for `GroupedBIOCRF.decode` and `GroupedBIOCRF.span_marginals` (recording both timers cleanly even when sharing packed word emissions), materialize `list(FieldWindow.from_batch(...))` inside `_measure(timing, "FieldWindow", "from_batch", timing_role, device=batch.logits.device)`, and wrap the multi-window word/anchor deduplication loop in `_measure(timing, "LayoutLMDocumentInspector", "collect_words", timing_role)` so `FieldWindow` `.cpu()` transfers and Python word projection are `100%` accounted for in `steps_ms`. Add `USE_FP16: bool = True` to `InferenceConfig` (`app/config.py` and `.env.sample` as `INFERENCE_USE_FP16=true`), pass `use_fp16: bool = True` to `LayoutLMInferenceService`, and wrap `loaded.model(**inputs)` in `torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_fp16 and loaded.device.type == "cuda")` while casting returned `logits.float()` before CRF decoding.
- [ ] **1.3 Phase 1 tests.** Extend `tests/extraction/layoutlm/test_crf.py`, `tests/extraction/layoutlm/test_prediction.py`, `tests/extraction/layoutlm/test_inference_inspection.py`, and `tests/extraction/layoutlm/test_inference.py` verifying: (a) parallel `O(log L)` `GroupedBIOCRF.decode`, `marginals`, and `decode_and_marginals` match sequential reference Viterbi paths **exactly** and sequential forward-backward posteriors within `atol=1e-4` across `L in {1, 2, 17, 128, 260}`, ragged `word_ids` padding, multi-head `o_bias`, and `-torch.inf` forbidden BIO transitions with zero `NaN` values; (b) `LayoutLMSpanDecoder.decode_records` and `decode(pd.DataFrame(...))` return identical span lists across overlapping multi-head and multi-page inputs; (c) `FieldWindow.from_batch` and `LayoutLMDocumentInspector.collect_words` record non-zero materialized durations rather than lazy generator creation; and (d) `LayoutLMInferenceService` enables `torch.autocast("cuda", dtype=torch.float16)` only when `use_fp16=True` and `device.type == "cuda"`, casting logits back to `float32` for `GroupedBIOCRF`.

### Phase 2 — In-Memory RGB Page Pipeline, Eager Kubernetes Pod `warmup()`, Device Propagation, and Batched `PaddleOCRDetector`

- [ ] **2.1 Implement in-memory `RenderedPage` handoff in `app/detection/paddleocr/models.py`, `app/detection/paddleocr/cache.py`, `app/config.py`, `.env.sample`, and `app/extraction/layoutlm/inference.py`.** In `app/detection/paddleocr/models.py`, add frozen dataclass `RenderedPage(page: int, width: int, height: int, dpi: int, rgb: np.ndarray, path: Path | None = None)`. In `app/detection/paddleocr/cache.py`, add `PdfPageCache.cache_entry_dir(pdf_path: Path, render_dpi: int, *, data: bytes | None = None) -> Path` and `PdfPageCache.render_pages(pdf_path: Path, render_dpi: int = 300, *, persist_images: bool = True) -> tuple[RenderedPage, ...]`: when `persist_images=True` and cached PNGs already exist on disk, decode RGB arrays once from the cached PNGs; otherwise render `pixmap = document[index].get_pixmap(dpi=render_dpi, colorspace=pymupdf.csRGB, alpha=False)` directly into an in-memory contiguous `np.ndarray` (`np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3).copy()`), writing PNG files atomically only when `persist_images=True` and skipping all `zlib` PNG encoding and disk writes when `persist_images=False` (keeping `cache.render(...)` backward-compatible). Add `CACHE_IMAGES: bool = True` and `WARMUP_OCR: bool = False` to `InferenceConfig` in `app/config.py` and `.env.sample` (`INFERENCE_CACHE_IMAGES=true`, `INFERENCE_WARMUP_OCR=false`). Update `InvoiceAttachmentPreprocessor.prepare` (`app/extraction/layoutlm/inference.py`) to pass in-memory `RenderedPage.rgb` arrays directly to `LayoutLMv3ImageProcessor` and `PaddleOCRDetector` without reopening PNG files from disk (while gracefully falling back to `cache.render` + `detector.detect_rendered` if either legacy method is monkeypatched on the instance/class in existing tests).
- [ ] **2.2 Upgrade `PaddleOCRDetector` (`app/detection/paddleocr/engine.py`) with device resolution, batched in-memory RGB `predict`, mobile/HPI model options, and startup `warmup()`.** Update `PaddleOCRConfig` (`app/config.py` and `.env.sample`) to add `DET_MODEL_NAME: str = ""`, `REC_MODEL_NAME: str = ""`, and `ENABLE_HPI: bool = False` (`PADDLEOCR_DET_MODEL_NAME`, `PADDLEOCR_REC_MODEL_NAME`, `PADDLEOCR_ENABLE_HPI`). In `app/detection/paddleocr/engine.py`: (a) resolve `self.config.DEVICE` through `DeviceSelector(self.config.DEVICE).resolve()` so `DEVICE == LayoutLMDevice.AUTO` automatically selects `"gpu:0"` (in `3.x`) or `use_gpu=True` (in `2.x`) whenever CUDA is available, and selects `"cpu"` / `use_gpu=False` when CUDA is unavailable; (b) forward `text_detection_model_name=self.config.DET_MODEL_NAME`, `text_recognition_model_name=self.config.REC_MODEL_NAME`, and `enable_hpi=self.config.ENABLE_HPI` to `paddleocr.PaddleOCR` when non-empty/enabled and accepted by `inspect.signature(backend)`; (c) add `detect_pages_with_status(self, pages: Sequence[RenderedPage], *, cache_dir: Path | None = None, refresh: bool = False) -> tuple[tuple[DetectedPage, ...], Path | None, bool]`, passing `[page.rgb for page in pages]` as a single batched list to `self._backend.predict(...)` on multi-page PDFs when `predict` is available (or `page.rgb` per page on `2.x` `ocr(page.rgb, ...)` without reading PNG files from disk, while keeping `detect_rendered` and `detect_rendered_with_status` backward-compatible); and (d) add thread-safe `warmup(self) -> float` that initializes `self._backend` once and runs one `np.zeros((64, 64, 3), dtype=np.uint8)` dummy inference pass to compile runtime kernels, returning elapsed milliseconds, plus `LayoutLMInferenceService.warmup()` invoked automatically during `LayoutLMInferenceService.from_settings` when `docile_raw is None and (warmup_ocr or cfg.WARMUP_OCR)` and recorded as `StartupBenchmarkRecord.steps_ms["PaddleOCRDetector.warmup"]`.
- [ ] **2.3 Phase 2 tests.** Extend `tests/detection/paddleocr/test_engine_cache.py`, `tests/extraction/layoutlm/test_benchmark.py`, and `tests/extraction/layoutlm/test_inference.py` verifying: (a) `PdfPageCache.render_pages(..., persist_images=False)` produces exact `(height, width, 3)` RGB `np.ndarray` pages matching `persist_images=True` pixels while writing zero `.png` files to disk; (b) `PaddleOCRDetector` resolves `DEVICE="auto"` to `"gpu:0"` / `use_gpu=True` when `DeviceSelector` resolves CUDA and `"cpu"` / `use_gpu=False` on CPU, forwards `DET_MODEL_NAME`, `REC_MODEL_NAME`, and `ENABLE_HPI` when supported by the backend signature, and batches multi-page in-memory RGB `np.ndarray` inputs into a single `predict([rgb0, rgb1])` call without opening PNG paths; and (c) `LayoutLMInferenceService.from_settings(..., warmup_ocr=True)` (or `INFERENCE_WARMUP_OCR=true`) executes `PaddleOCRDetector.warmup` once during startup, records `PaddleOCRDetector.warmup` in `StartupBenchmarkRecord.steps_ms`, and incurs zero `PaddleOCRDetector.load_backend` time on Invoice #1.

### Phase 3 — CLI Options, Device Inheritance, Shell Wrapper Updates, and Documentation

- [ ] **3.1 Propagate `--device` to `PaddleOCRConfig` and expose warmup, in-memory image cache, FP16, and OCR model options on `predict layoutlm` in `commands/cli.py`.** Update `build_parser` and `predict_layoutlm` in `commands/cli.py` so `predict layoutlm`: (a) propagates `args.device` to `PaddleOCRConfig.DEVICE` whenever `settings.PADDLEOCR.DEVICE == LayoutLMDevice.AUTO` and `--ocr-device` is not explicitly passed (adding optional `--ocr-device` defaulting to `None` so callers can still pin OCR to CPU or CUDA independently); and (b) exposes `--cache-images` / `--no-cache-images` (default `settings.INFERENCE.CACHE_IMAGES`), `--warmup-ocr` / `--no-warmup-ocr` (default `settings.INFERENCE.WARMUP_OCR`), `--fp16` / `--no-fp16` (default `settings.INFERENCE.USE_FP16`), `--ocr-textline-orientation` / `--no-ocr-textline-orientation` (default `settings.PADDLEOCR.USE_TEXTLINE_ORIENTATION`), `--ocr-det-model-name` (`settings.PADDLEOCR.DET_MODEL_NAME`), `--ocr-rec-model-name` (`settings.PADDLEOCR.REC_MODEL_NAME`), and `--ocr-enable-hpi` / `--no-ocr-enable-hpi` (`settings.PADDLEOCR.ENABLE_HPI`).
- [ ] **3.2 Update `infra/scripts/layoutlm/predict.sh`, `docs/cli.md`, and `docs/models/layoutlm.md` for high-throughput GPU benchmarking and Kubernetes pod deployment.** Update `infra/scripts/layoutlm/predict.sh` (keeping lines `<= 80` characters) to forward `INFERENCE_CACHE_IMAGES` (`--cache-images` / `--no-cache-images`), `INFERENCE_WARMUP_OCR` (`--warmup-ocr` / `--no-warmup-ocr`), and `INFERENCE_USE_FP16` (`--fp16` / `--no-fp16`) when set. Update `docs/cli.md` and `docs/models/layoutlm.md` to document all new CLI flags and `INFERENCE_*` / `PADDLEOCR_*` settings, the `O(log L)` associative-scan CRF and in-memory RGB pipeline, Kubernetes pod startup readiness (`INFERENCE_WARMUP_OCR=true`, `INFERENCE_CACHE_IMAGES=false`, `INFERENCE_USE_FP16=true`, and baking PaddleOCR weights offline into the container image with `PADDLE_PDX_CACHE_HOME` and `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`), and mobile/HPI OCR tuning options.
- [ ] **3.3 Phase 3 tests.** Update `tests/commands/test_predict_layoutlm_cli.py` and `tests/commands/test_predict_items_script.py` verifying: (a) `--device cuda` propagates `LayoutLMDevice.CUDA` to both `settings.INFERENCE.DEVICE` and `settings.PADDLEOCR.DEVICE` when `PADDLEOCR_DEVICE` is `"auto"`, while explicit `--ocr-device cpu` or `PADDLEOCR_DEVICE=cpu` overrides OCR independently; (b) `--no-cache-images`, `--warmup-ocr`, `--no-fp16`, `--no-ocr-textline-orientation`, `--ocr-det-model-name`, `--ocr-rec-model-name`, and `--ocr-enable-hpi` wire cleanly into `InferenceConfig` and `PaddleOCRConfig`; and (c) `bash -n` and argument-forwarding tests pass for `infra/scripts/layoutlm/predict.sh`.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/extraction/layoutlm/test_crf.py tests/extraction/layoutlm/test_prediction.py tests/detection/paddleocr/test_engine_cache.py tests/extraction/layoutlm/test_benchmark.py tests/extraction/layoutlm/test_inference_inspection.py tests/extraction/layoutlm/test_inference.py tests/commands/test_predict_layoutlm_cli.py tests/commands/test_predict_items_script.py`
- `rtk bash -n infra/scripts/layoutlm/predict.sh infra/scripts/layoutlm/predict_items.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

Remote GPU benchmark replay and Docker/Kubernetes pod image baking are excluded from `$implement-plan` and executed by the operator afterward:

1. **Re-run the `1,000`-invoice warm GPU benchmark (`v3` vs. `v2` baseline `mean = 4,671.24 ms`, `p50 = 3,885.58 ms`, `p95 = 9,605.80 ms`)**:
   ```bash
   # 1. Control with default server OCR models + upright orientation off + in-memory RGB + parallel CRF + FP16:
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/docile-clearml/171adfc338fc42b5bc89d03c5f2b1b1a/pdfs \
     --output-dir ./data/interim/benchmark_predictions_v3 \
     --benchmark-output ./data/interim/benchmark_timings_v3.jsonl \
     --device cuda \
     --warmup-ocr \
     --no-cache-images \
     --fp16 \
     --no-ocr-textline-orientation

   # 2. Optional high-throughput mobile OCR + HPI comparison on the same cohort:
   uv run --env-file .env python -m commands.cli predict layoutlm \
     --full-invoice \
     --pdf-dir ./data/interim/docile-clearml/171adfc338fc42b5bc89d03c5f2b1b1a/pdfs \
     --output-dir ./data/interim/benchmark_predictions_v3_mobile \
     --benchmark-output ./data/interim/benchmark_timings_v3_mobile.jsonl \
     --device cuda \
     --warmup-ocr \
     --no-cache-images \
     --fp16 \
     --no-ocr-textline-orientation \
     --ocr-det-model-name PP-OCRv5_mobile_det \
     --ocr-rec-model-name PP-OCRv5_mobile_rec \
     --ocr-enable-hpi
   ```
   Verify in `benchmark_timings_v3.jsonl` that:
   - `StartupBenchmarkRecord.steps_ms["PaddleOCRDetector.warmup"]` captures all OCR initialization before Invoice #1 (`PaddleOCRDetector.load_backend` absent from `invoice` records);
   - `body.GroupedBIOCRF.*` + `items.GroupedBIOCRF.*` drops from `1,448.6 ms` to `< 30 ms`;
   - `PdfPageCache.render` drops from `428.4 ms` to `< 80 ms` (in-memory MuPDF rasterization without `zlib` PNG encoding);
   - `PaddleOCRDetector.detect_rendered` drops from `2,395.7 ms` into the sub-second GPU range.

2. **Kubernetes pod container build and startup configuration**:
   ```dockerfile
   ENV PADDLE_PDX_CACHE_HOME=/opt/models/paddlex \
       PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
       INFERENCE_WARMUP_OCR=true \
       INFERENCE_CACHE_IMAGES=false \
       INFERENCE_USE_FP16=true \
       INFERENCE_DEVICE=cuda \
       PADDLEOCR_DEVICE=cuda \
       PADDLEOCR_USE_TEXTLINE_ORIENTATION=false
   ```
   Pre-populate `/opt/models/paddlex` and `INFERENCE_MODELS_CACHE_DIR` during `docker build`, and mark the Kubernetes `startupProbe` / `readinessProbe` healthy only after `LayoutLMInferenceService.from_settings(get_settings())` returns.
