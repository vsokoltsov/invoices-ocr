# LayoutLMv3 + PaddleOCR Full-Invoice Inference Benchmark Report (2026-12-24)

## 1. Benchmark Scope and Artifact Summary

- **Benchmark artifact**: [benchmark_timings.jsonl](../../data/interim/benchmark_timings.jsonl) (`1,002` JSONL lines: `1` `startup` record, `1,000` `invoice` records, and `1` `summary` record)
- **Cohort**: Official DocILE `test` PDFs (`data/interim/docile-clearml/171adfc338fc42b5bc89d03c5f2b1b1a/pdfs`, `1,000` documents, `1,321` total pages: `741` 1-page, `198` 2-page, and `61` 3-page documents; `0` blank documents)
- **Execution configuration**:
  - `mode = "full"` (dual-model inference with one shared `300 DPI` attachment preparation per PDF)
  - `device = "cuda"`
  - `model_ids = ["0afb051abf774642aa58b2d5f2e9f208", "d61719eb688e478d85e0d57a5538484c"]` (`layoutlmv3-body-best` and `layoutlmv3-items-best`, both `grouped_bio_v1` with `use_crf = True` and `input_size = 224`)
  - `ocr_source = "paddleocr"`, `ocr_cache_hit = False` on `1,000 / 1,000` invoices (cold cache benchmark measuring real end-to-end OCR + extraction cost)

### Cold Startup vs. Warm Steady-State Separation

1. **Eager service startup (`StartupBenchmarkRecord`)**: `8,414.30 ms` total (`LoadedLayoutLMModel.load.body = 4,615.67 ms`, `LoadedLayoutLMModel.load.items = 3,481.37 ms`, `ClearMLModelCache.resolve.body = 0.34 ms`, `ClearMLModelCache.resolve.items = 0.32 ms`).
2. **First-invoice lazy PaddleOCR initialization (`000d024899444866ae1ba8ab`)**: Because `PaddleOCRDetector` initializes its backend lazily on the first cache miss (`app/detection/paddleocr/engine.py`), `PaddleOCRDetector.load_backend` ran during Invoice #1 and took **`50,193.90 ms` (`50.19 s`)**. Because `load_backend` executes inside `PaddleOCRDetector.detect_rendered` (`56,789.43 ms`), Invoice #1 recorded `total_ms = 60,788.17 ms` (net 2-page OCR detection time on Invoice #1 was `6,595.52 ms`).
3. **Steady-state warm throughput (`n = 999` warm invoices, excluding Invoice #1 lazy initialization)**:
   - Total warm wall time: **`4,666.57 s` (`77.78 min`)** -> **`0.214` invoices/s (`12.8` invoices/min)** on one GPU worker.

| Cohort | Docs | Pages | Mean (ms) | Std (ms) | Min (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All invoices (incl. lazy OCR init) | `1,000` | `1,321` | `4,727.36` | `3,230.18` | `1,609.44` | `3,887.52` | `7,856.10` | `9,641.15` | `17,667.79` | `60,788.17` |
| **Warm steady-state (`invoices[1:]`)** | **`999`** | **`1,319`** | **`4,671.24`** | **`2,701.00`** | **`1,609.44`** | **`3,885.58`** | **`7,853.58`** | **`9,605.80`** | **`17,418.87`** | **`18,778.49`** |
| Warm — `1` page (`246.1` mean words) | `740` | `740` | `3,602.80` | — | — | `3,441.00` | — | `5,541.10` | — | — |
| Warm — `2` pages (`631.2` mean words) | `198` | `396` | `6,558.60` | — | — | `6,158.30` | — | `10,656.00` | — | — |
| Warm — `3` pages (`1,474.4` mean words) | `61` | `183` | `11,506.30` | — | — | `10,533.20` | — | `18,130.30` | — | — |

---

## 2. Per-Class and Functional Latency Breakdown (`n = 999` Warm Invoices)

![Steady-state per-invoice latency by category](assets/layoutlmv3-inference-benchmark_2026-12-24/step_latency_breakdown.png)

```mermaid
flowchart LR
    A["PdfPageCache.render\n428.4 ms (9.2%)"] --> B["PaddleOCRDetector.detect_rendered\n2,395.7 ms (51.3%)"]
    B --> C["Order + XYCut + ImageProcessor + Tokenize\n62.5 ms (1.3%)"]
    C --> D["2x LayoutLMv3 Forward (CUDA)\n96.2 ms (2.1%)"]
    D --> E["2x GroupedBIOCRF (decode + marginals)\n1,448.6 ms (31.0%)"]
    E --> F["Unmeasured PNG Read + FieldWindow Loop\n194.5 ms (4.2%)"]
    F --> G["SpanDecode + Builders + MonetaryNormalizer\n45.3 ms (1.0%)"]
```

### Functional Rollup (Warm Steady-State)

| Rank | Functional Category | Share of Wall Time | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **PaddleOCR word detection & recognition** (`PaddleOCRDetector.detect_rendered`) | **`51.29%`** | **`2,395.70`** | `1,822.73` | `6,108.42` | `12,151.61` |
| 2 | **Grouped BIO CRF decoding & marginals** (`body` + `items` `GroupedBIOCRF`) | **`31.01%`** | **`1,448.62`** | `1,354.91` | `2,447.28` | `5,676.60` |
| 3 | **300 DPI PDF rendering & PNG cache write** (`PdfPageCache.render`) | **`9.17%`** | **`428.38`** | `362.94` | `863.75` | `3,261.43` |
| 4 | **Unmeasured glue** (PNG disk re-read + `FieldWindow.from_batch` generator consumption) | **`4.16%`** | **`194.52`** | — | — | — |
| 5 | **LayoutLMv3 Transformer forward passes** (`body` + `items` on CUDA) | **`2.06%`** | **`96.23`** | `77.58` | `197.52` | `475.42` |
| 6 | **Image processor & fast Rust tokenization** (`LayoutLMv3ImageProcessor` + `InvoiceDataset`) | **`1.18%`** | **`55.32`** | `44.33` | `113.31` | `602.86` |
| 7 | **Pure-Python reading order, span decode, row clustering & normalization** | **`1.12%`** | **`52.47`** | `42.09` | `102.73` | `511.78` |

### Granular Per-Class Step Table (`n = 999` Warm Invoices)

| Share | Component Step | Mean (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `51.29%` | `PaddleOCRDetector.detect_rendered` | `2,395.70` | `1,822.73` | `4,506.91` | `6,108.42` | `9,842.48` | `12,151.61` |
| `11.81%` | `body.GroupedBIOCRF.span_marginals` | `551.51` | `512.49` | `849.65` | `943.75` | `1,760.41` | `2,327.46` |
| `11.76%` | `items.GroupedBIOCRF.span_marginals` | `549.27` | `517.39` | `822.23` | `940.83` | `1,920.12` | `2,231.93` |
| `9.17%` | `PdfPageCache.render` | `428.38` | `362.94` | `695.72` | `863.75` | `1,227.42` | `3,261.43` |
| `3.74%` | `items.GroupedBIOCRF.decode` | `174.55` | `161.04` | `269.69` | `309.14` | `585.13` | `703.29` |
| `3.71%` | `body.GroupedBIOCRF.decode` | `173.30` | `163.39` | `263.44` | `295.26` | `526.97` | `790.05` |
| `1.04%` | `body.LayoutLMFieldExtractor.forward` | `48.64` | `40.23` | `70.21` | `98.82` | `200.38` | `238.24` |
| `1.02%` | `items.LayoutLMFieldExtractor.forward` | `47.59` | `38.17` | `68.39` | `98.20` | `200.92` | `237.18` |
| `0.88%` | `LayoutLMv3ImageProcessor.preprocess` | `41.00` | `34.56` | `68.89` | `80.95` | `105.80` | `209.40` |
| `0.45%` | `items.LayoutLMSpanDecoder.decode` | `21.12` | `17.42` | `29.89` | `37.68` | `73.01` | `424.76` |
| `0.44%` | `body.LayoutLMSpanDecoder.decode` | `20.48` | `17.41` | `29.28` | `35.31` | `69.16` | `96.73` |
| `0.16%` | `body.InvoiceDataset.tokenize_windows` | `7.50` | `4.99` | `12.46` | `16.93` | `38.77` | `461.75` |
| `0.15%` | `items.InvoiceDataset.tokenize_windows` | `6.82` | `4.81` | `11.89` | `16.48` | `38.33` | `61.25` |
| `0.08%` | `XYCut.reorder_words` | `3.81` | `2.47` | `7.40` | `10.75` | `24.70` | `49.11` |
| `0.07%` | `OCRReadingOrder.build` | `3.38` | `1.82` | `6.21` | `8.84` | `21.40` | `416.71` |
| `0.04%` | `MonetaryNormalizer.normalize` | `1.66` | `1.18` | `3.49` | `4.65` | `7.15` | `13.96` |
| `0.02%` | `body.InvoiceJSONBuilder.build` | `1.10` | `0.54` | `2.69` | `3.89` | `7.44` | `13.90` |
| `0.02%` | `items.LineItemRowClusterer.cluster` | `0.77` | `0.29` | `1.56` | `2.79` | `7.78` | `32.97` |
| `<0.01%` | `items.TableRegionDetector.detect` | `0.12` | `0.10` | `0.22` | `0.29` | `0.44` | `0.94` |
| `<0.01%` | `LayoutLMDocumentInspector.merge` | `0.02` | `0.01` | `0.02` | `0.02` | `0.04` | `0.08` |
| `<0.01%` | `FieldWindow.from_batch` (`body` + `items` generator creation only) | `0.01` | `0.01` | `0.02` | `0.02` | `0.03` | `0.12` |

---

## 3. Root-Cause Diagnosis of the Three Dominant Bottlenecks (`91.5%` of Wall Time)

![Latency scaling by page count and CRF batch boundary](assets/layoutlmv3-inference-benchmark_2026-12-24/latency_scaling.png)

### Bottleneck 1: `PaddleOCRDetector.detect_rendered` (`51.29%`, `2,395.70 ms` mean, `~1,816 ms/page`)

1. **CLI `--device cuda` does not propagate to `PaddleOCRConfig.DEVICE` (`commands/cli.py:717-723` and `app/detection/paddleocr/engine.py:128-136`)**:
   - `predict_layoutlm` sets `inference.DEVICE = args.device` (`cuda`), while `ocr` keeps `settings.PADDLEOCR.DEVICE` (`"auto"` unless `PADDLEOCR_DEVICE=cuda` is set in `.env`).
   - On PaddleOCR `2.x` (`engine.py:136`), `options["use_gpu"] = self.config.DEVICE == "cuda"` evaluates to **`False`** when `DEVICE == "auto"`, forcing CPU OCR even when `--device cuda` is supplied. On PaddleOCR `3.x` (`engine.py:128`), `"auto"` omits `options["device"] = "gpu:0"`, relying on implicit Paddle runtime defaults.
2. **Heavy default models, per-line orientation classification, and unbatched page file I/O**:
   - In PaddleOCR `3.x`, `PaddleOCR(lang="en")` defaults to heavy **Server** detection and recognition networks (`PP-OCRv5_server_det` + `PP-OCRv5_server_rec`) rather than lightweight **Mobile** networks (`PP-OCRv5_mobile_det` / `PP-OCRv5_mobile_rec`), without TensorRT or ONNXRuntime high-performance inference (`enable_hpi`).
   - `USE_TEXTLINE_ORIENTATION = True` runs an extra orientation classifier across every detected text line (`250–3,300` tokens per invoice) even on upright digital PDFs.
   - `detect_rendered` loops sequentially over PNG file paths (`self._detect_page(path, ...)`), opening each `300 DPI` PNG twice (`PIL.Image.open` for dimensions plus Paddle's internal image reader) instead of passing a batch of in-memory RGB arrays.

### Bottleneck 2: `GroupedBIOCRF` (`31.01%`, `1,448.62 ms` mean — `15.1x` slower than both `LayoutLMv3` Transformers!)

Both 12-layer multimodal `LayoutLMv3` backbones combined take **`96.23 ms`**, yet `GroupedBIOCRF` takes **`1,448.62 ms`** (`1,100.78 ms` in `span_marginals` + `347.85 ms` in `decode`):

1. **Python-to-CUDA kernel-launch storm in `app/extraction/layoutlm/crf.py` (`_batched_viterbi` lines `383-390` and `_batched_marginals` lines `515-538`)**:
   - Across `2` models x `3` grouped heads = `6` heads, `decode` and `marginals` run `3` sequential Python `for position in range(max_len)` loops (`viterbi`, forward `alpha`, backward `beta`) over `~250–350` first-subtoken words on tiny `[B, C, C]` (`B <= 8`, `C <= 19`, `< 3 KB`) CUDA tensors.
   - Each invoice dispatches **`~25,000–35,000` individual tiny CUDA kernels** from Python (`~45–50 µs` launch overhead per operation), plus host-device synchronization calls (`int(lengths.max())` in `_pack_word_emissions` twice per model, `.tolist()`, and `backpointers.cpu().tolist()`).
   - **Empirical proof from the benchmark scaling curve**: From `1` to `7` windows per model (`total_windows = 2..14`, which all fit inside `1` batch at `batch_size = 8`), `GroupedBIOCRF` stays between `1,144 ms` and `2,183 ms`, then **jumps abruptly to `4,246–4,898 ms`** at `9–10` windows per model (`total_windows = 18..20`, `2` batches) because a second batch doubles the Python `for position` kernel-launch count.
   - **Local CPU control measurement**: Running the exact same unmodified Python `GroupedBIOCRF` (`2` models x `3` heads, `B = 2`, `250` words) on **CPU** takes **`112.77 ms` median** — **`12.8x` faster than CUDA** simply by eliminating CUDA kernel-launch latency.

### Bottleneck 3: `PdfPageCache.render` + Disk PNG Round-Trips (`9.17%` / `428.38 ms` + `4.16%` / `194.52 ms` unmeasured glue)

1. **Redundant `300 DPI` PNG `zlib` compression and 2x decompression**:
   - `PdfPageCache.render` (`app/detection/paddleocr/cache.py:44-47`) renders an `~2480 x 3508` (`~26 MB` raw RGB) bitmap via `pymupdf` and encodes it to lossless PNG (`pixmap.tobytes("png")`) on CPU (`~324 ms/page`), writing it to disk.
   - Immediately afterward in the same call, `PaddleOCRDetector._detect_page` reads and decodes that PNG from disk, and `InvoiceAttachmentPreprocessor.prepare` (`inference.py:438`) opens and decodes that PNG from disk a second time (`Image.open(path).convert("RGB")`).
2. **Generator instrumentation gap (`FieldWindow.from_batch`)**:
   - `FieldWindow.from_batch` (`app/extraction/layoutlm/field_window.py:41-123`) uses `yield`, so `with _measure(timing, "FieldWindow", "from_batch")` in `inference_inspection.py:155` only measures generator construction (`0.01 ms`), leaving `.cpu()` tensor copies, per-word Python dictionary assembly (`inference_inspection.py:164-233`), and `Image.open` PNG decoding inside the `194.52 ms` (`4.16%`) unmeasured gap.

---

## 4. Could Moving Pre- and Post-Processing to C++ or Rust Help?

### Short Answer

- **For general pre- and post-processing (`OCRReadingOrder`, `XYCut`, `LayoutLMSpanDecoder`, `InvoiceJSONBuilder`, `TableRegionDetector`, `LineItemRowClusterer`, `MonetaryNormalizer`, tokenization, and PDF rendering): No — negligible end-to-end impact (`< 1.5%` to `4.5%` ceiling).**
- **For one specific post-processing component — `GroupedBIOCRF` (`decode` + `span_marginals`, `1,448.62 ms`, `31.01%` of total time): Yes — a compiled C++ or Rust kernel (or GPU parallel prefix-scan) reduces `1,448.62 ms` to `< 3–5 ms` (`~300x` speedup on CRF).**

### Component-by-Component C++/Rust ROI Breakdown

| Stage | Current Mean (ms) | Share | Existing Native Stack | Projected Time in C++/Rust | Max Wall-Time Gain | Verdict |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `PdfPageCache.render` | `428.38` | `9.17%` | Already **C** (`MuPDF` + `zlib` / `libpng`) | `~45 ms` by skipping PNG `zlib` disk write in Python | `~380 ms` (`8.1%`) without new C++/Rust | **Fix I/O in Python** (keep RGB `ndarray` in memory) |
| `LayoutLMv3ImageProcessor` + `tokenize_windows` | `55.32` | `1.18%` | Tokenizer is already **Rust** (`tokenizers`); resize is **C** (`Pillow` SIMD) | `~25 ms` | `~30 ms` (`0.6%`) | **Do not rewrite** |
| `OCRReadingOrder` + `XYCut` | `7.19` | `0.15%` | Pure Python | `< 0.5 ms` | `~6.7 ms` (`0.14%`) | **Do not rewrite** |
| `InvoiceJSONBuilder` + `TableRegionDetector` + `LineItemRowClusterer` + `MonetaryNormalizer` + `merge` | `3.67` | `0.08%` | Pure Python | `< 0.3 ms` | `~3.4 ms` (`0.07%`) | **Do not rewrite** |
| `LayoutLMSpanDecoder.decode` (`body` + `items`) | `41.60` | `0.89%` | Python + `pandas.DataFrame` overhead | `~2 ms` in pure Python without `DataFrame` (`< 0.5 ms` in Rust) | `~39 ms` (`0.8%`) in pure Python | **Drop `pd.DataFrame` in Python** |
| **`GroupedBIOCRF` (`decode` + `span_marginals`)** | **`1,448.62`** | **`31.01%`** | Python `for` loop launching `~30k` tiny CUDA kernels (`112.8 ms` if run on CPU in Python) | **`1–4 ms`** in compiled C++/Rust CPU SIMD (or CUDA/Triton associative scan) | **`~1,445 ms` (`30.9%`)** (`~1,336 ms` from CPU move + `~110 ms` from C++/Rust) | **High ROI** (Step 1: move CRF to CPU; Step 2: C++/Rust or parallel scan once OCR is `< 400 ms`) |

---

## 5. Prioritized Optimization Roadmap (Projected `4,671 ms` -> `~350–500 ms` / Invoice)

| Priority | Action | Code Targets | Expected Latency Impact |
| --- | --- | --- | --- |
| **P0** | **Eliminate `GroupedBIOCRF` CUDA kernel-launch storm**: Transfer packed `[B, H, L, C]` (`< 50 KB`) emissions to CPU once before Viterbi + Forward-Backward, fuse `_pack_word_emissions` across `decode` and `marginals`, and optionally compile the `O(L * C^2)` dynamic program via C++/Rust/Cython or `torch.compile` / GPU parallel associative scan. | `app/extraction/layoutlm/crf.py`, `app/extraction/layoutlm/inference_inspection.py` | `1,448.6 ms` -> `~100 ms` (Python CPU) or `< 5 ms` (compiled C++/Rust/scan), saving **`1.35–1.44 s/invoice`** |
| **P1** | **Accelerate `PaddleOCRDetector` and warm at startup**: Propagate `--device cuda` to `PaddleOCRConfig.DEVICE` when `PADDLEOCR_DEVICE="auto"`; call `_load_backend()` eagerly in `from_settings()` (removing the `50.2 s` Invoice #1 spike); pass batched in-memory RGB arrays to `predict(...)`; disable `USE_TEXTLINE_ORIENTATION` by default for upright digital PDFs; and benchmark `PP-OCRv5_mobile` + ONNXRuntime/TensorRT (`enable_hpi`) and `200–220 DPI` render resolution on validation. | `app/detection/paddleocr/engine.py`, `commands/cli.py`, `app/config.py` | `2,395.7 ms` -> **`~200–400 ms/invoice`**, saving **`~2.0 s/invoice`** |
| **P2** | **Bypass synchronous `300 DPI` PNG `zlib` disk round-trips in consumer mode**: Convert `pymupdf.Pixmap.samples` directly into an in-memory RGB `numpy.ndarray` shared by `PaddleOCRDetector` and `LayoutLMv3ImageProcessor` without writing/re-reading compressed PNGs when persistent page caching is disabled. | `app/detection/paddleocr/cache.py`, `app/extraction/layoutlm/inference.py` | `428.4 ms` + `~100 ms` PNG read -> **`~45 ms/invoice`**, saving **`~480 ms/invoice`** |
| **P3** | **Remove `pandas.DataFrame` from `LayoutLMSpanDecoder` and close `FieldWindow` timer gap**: Replace per-invoice `pd.DataFrame` sorting/deduplication (`prediction.py:71-75`, already deduplicated in `decode_windows`) with plain list iteration, and materialize `FieldWindow.from_batch` inside `_measure` with `device=batch.logits.device`. | `app/extraction/layoutlm/prediction.py`, `app/extraction/layoutlm/inference_inspection.py` | `~236 ms` -> **`~20 ms/invoice`**, saving **`~215 ms/invoice`** and bringing measured coverage to `> 99%` |
