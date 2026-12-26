# LayoutLMv3 + PaddleOCR Full-Invoice Inference Benchmark Report — `v3` Optimization Audit (2026-12-26)

## 1. Benchmark Scope, Hardware, and Artifact Summary

- **Evaluated `v3` artifact directory**: [layoutlm-v3.N5tvRl](../../data/interim/layoutlm-v3.N5tvRl)
  - Timing export: [timings.jsonl](../../data/interim/layoutlm-v3.N5tvRl/timings.jsonl) (`1,002` JSONL records: `1` `startup`, `1,000` `invoice`, `1` `summary`)
  - GPU telemetry: [gpu.csv](../../data/interim/layoutlm-v3.N5tvRl/gpu.csv) (`2,638` one-second `nvidia-smi` samples on **`NVIDIA RTX A6000`**)
  - Runtime log: [inference.log](../../data/interim/layoutlm-v3.N5tvRl/inference.log) (`PaddleOCR` `PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`)
  - Predictions & OCR cache: `1,000` prediction JSON files (`predictions/*.json`) and `1,000` OCR cache entries (`cache/*/dpi_300/ocr_dpi300_*.json`, **`0` PNG files written to disk**)
- **Baseline (`v2`) comparison artifact**: [benchmark_timings.jsonl](../../data/interim/benchmark_timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-24.md](layoutlmv3-inference-benchmark_2026-12-24.md)
- **Plan evaluated**: [layoutlm-paddleocr-inference-v3.md](../plans/layoutlm-paddleocr-inference-v3.md)
- **Cohort**: Identical `1,000` official DocILE `test` PDFs (`1,321` total pages: `740` 1-page, `199` 2-page, and `61` 3-page documents; `ocr_cache_hit = False` on `1,000 / 1,000` documents in both runs; `mode = "full"` with `layoutlmv3-body-best` `0afb051abf774642aa58b2d5f2e9f208` and `layoutlmv3-items-best` `d61719eb688e478d85e0d57a5538484c`).

---

## 2. Executive Comparison: `v3` vs. `v2` End-to-End Performance

`v3` achieved a **`1.82x` reduction in total batch wall time** (`78.79 min -> 43.25 min`, saving `35.54 min`), a **`1.99x` speedup in median (`p50`) invoice latency** (`3,887.52 ms -> 1,953.53 ms`), an **`8.63x` reduction in first-request latency** (`60,788.17 ms -> 7,041.97 ms`), and a **`5.25x` speedup across all non-PaddleOCR pipeline components combined** (`2,275.54 ms -> 433.63 ms` per warm invoice).

| Metric | `v2` Baseline (2026-12-24) | `v3` Optimized (`layoutlm-v3.N5tvRl`) | Speedup / Delta |
| --- | ---: | ---: | --- |
| **Total batch wall time (`n = 1,000`)** | `4,727.36 s` (`78.79 min`) | **`2,594.80 s` (`43.25 min`)** | **`1.82x` faster (`-2,132.56 s`)** |
| **Sustained throughput (`n = 1,000`)** | `0.212` invoices/s (`12.7` / min) | **`0.385` invoices/s (`23.1` / min)** | **`+82.1%` throughput** |
| **Startup duration (`StartupBenchmarkRecord`)** | `8,414.30 ms` *(OCR excluded)* | **`38,764.74 ms`** *(includes `30,761.91 ms` `PaddleOCRDetector.warmup`)* | **Eager pod readiness verified** |
| **Invoice #0 latency (`000d024899444866ae1ba8ab`, 2 pages)** | `60,788.17 ms` *(lazy `50.19 s` OCR init)* | **`7,041.97 ms`** (`0 ms` `load_backend`) | **`8.63x` faster first request** |
| **Mean latency (`n = 1,000` all / `n = 999` warm)** | `4,727.36 ms` / `4,671.24 ms` | **`2,594.80 ms` / `2,590.35 ms`** | **`1.82x` / `1.80x` faster** |
| **Median (`p50`) latency (`n = 1,000`)** | `3,887.52 ms` | **`1,953.53 ms`** | **`1.99x` faster (`-1,933.99 ms`)** |
| **`p90` latency (`n = 1,000`)** | `7,856.10 ms` | **`4,661.28 ms`** | **`1.69x` faster (`-3,194.82 ms`)** |
| **`p95` latency (`n = 1,000`)** | `9,641.15 ms` | **`6,531.07 ms`** | **`1.48x` faster (`-3,110.08 ms`)** |
| **`p99` latency (`n = 1,000`)** | `17,667.79 ms` | **`11,141.12 ms`** | **`1.59x` faster (`-6,526.67 ms`)** |
| **Max latency (`n = 1,000`)** | `60,788.17 ms` (`18,778.49 ms` warm) | **`12,671.88 ms`** | **`4.80x` (`1.48x` warm)** |
| **All non-PaddleOCR work (warm mean)** | `2,275.54 ms` (`48.71%`) | **`433.63 ms` (`16.74%`)** | **`5.25x` faster (`-1,841.91 ms`)** |
| **Measured timer coverage (warm)** | `95.84%` (`194.52 ms` unmeasured) | **`99.27%`** (`18.98 ms` unmeasured) | **`+3.43 pp` coverage** |
| **Cached PNG files written (`cache/`)** | `1,321` PNGs | **`0` PNGs** (`--no-cache-images`) | **`100%` PNG disk I/O removed** |

---

## 3. Granular Component-by-Component Audit (`n = 999` Warm Invoices)

![LayoutLMv3 Dual-Model Inference Latency: v2 vs. v3](assets/layoutlmv3-inference-benchmark_2026-12-26/v2_vs_v3_latency_comparison.png)

```mermaid
flowchart LR
    A["PdfPageCache.render\n428.4 -> 107.8 ms (4.0x)"] --> B["PaddleOCRDetector.detect_rendered\n2,395.7 -> 2,156.7 ms (83.3% of v3)"]
    B --> C["Order + XYCut + ImageProcessor + Tokenize\n62.5 -> 65.1 ms (2.5%)"]
    C --> D["2x LayoutLMv3 Forward\n96.2 -> 98.2 ms (3.8%)"]
    D --> E["2x GroupedBIOCRF (O(log L) Scan)\n1,448.6 -> 72.9 ms (19.9x!)"]
    E --> F["FieldWindow + collect_words\n63.0 ms (2.4%, newly timed)"]
    F --> G["SpanDecoder + Builders + Currency\n45.3 -> 7.7 ms (5.9x)"]
```

### Functional Category Comparison (`v2` vs. `v3`, Warm `n = 999`)

| Functional Category | `v2` Mean (ms) | `v3` Mean (ms) | `v3` Share | Speedup | Saved per Invoice |
| --- | ---: | ---: | ---: | ---: | ---: |
| `PaddleOCRDetector.detect_rendered` (`PP-OCRv6_medium`) | `2,395.70` | `2,156.72` | **`83.26%`** | `1.11x` | `-238.98 ms` |
| **`GroupedBIOCRF` (`decode` + `span_marginals`, body + items)** | **`1,448.62`** | **`72.88`** | **`2.81%`** | **`19.88x`** | **`-1,375.74 ms`** |
| **`PdfPageCache.render` (`300 DPI` in-memory RGB)** | **`428.38`** | **`107.81`** | **`4.16%`** | **`3.97x`** | **`-320.57 ms`** |
| `LayoutLMFieldExtractor.forward` (body + items) | `96.23` | `98.17` | `3.79%` | `0.98x` | `+1.94 ms` |
| `LayoutLMv3ImageProcessor` + `InvoiceDataset.tokenize_windows` | `55.32` | `58.08` | `2.24%` | `0.95x` | `+2.76 ms` |
| `FieldWindow.from_batch` + `collect_words` *(unmeasured in `v2`)* | *(in `194.5 ms` glue)* | `63.00` | `2.43%` | — | *(moved out of unmeasured glue)* |
| **`LayoutLMSpanDecoder.decode` (zero-`DataFrame`, body + items)** | **`41.60`** | **`3.97`** | **`0.15%`** | **`10.49x`** | **`-37.63 ms`** |
| `OCRReadingOrder` + `XYCut` + `InvoiceJSONBuilder` + `LineItemRowClusterer` + `MonetaryNormalizer` | `10.85` | `10.75` | `0.42%` | `1.01x` | `-0.10 ms` |
| Unmeasured glue (`total_ms - sum(steps_ms)`) | `194.52` | **`18.98`** | **`0.73%`** | **`10.25x`** | **`-175.54 ms`** |

### Detailed Per-Class Step Table (`v3` vs. `v2`, Warm `n = 999`)

| `v3` Share | Component Step | `v2` Mean (ms) | `v3` Mean (ms) | `v3` p50 (ms) | `v3` p95 (ms) | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `83.26%` | `PaddleOCRDetector.detect_rendered` | `2,395.70` | `2,156.72` | `1,608.70` | `5,626.50` | `1.11x` |
| `4.16%` | `PdfPageCache.render` | `428.38` | `107.81` | `86.56` | `254.27` | **`3.97x`** |
| `1.94%` | `body.LayoutLMFieldExtractor.forward` | `48.64` | `50.14` | `46.21` | `83.01` | `0.97x` |
| `1.85%` | `items.LayoutLMFieldExtractor.forward` | `47.59` | `48.03` | `43.53` | `73.09` | `0.99x` |
| `1.69%` | `LayoutLMv3ImageProcessor.preprocess` | `41.00` | `43.86` | `34.12` | `90.22` | `0.93x` |
| `1.10%` | `items.LayoutLMDocumentInspector.collect_words` | *(unmeasured)* | `28.47` | `16.41` | `83.81` | *new timer* |
| `0.97%` | `body.LayoutLMDocumentInspector.collect_words` | *(unmeasured)* | `25.03` | `14.29` | `73.77` | *new timer* |
| `0.77%` | `items.GroupedBIOCRF.span_marginals` | `549.27` | `20.05` | `17.03` | `38.09` | **`27.40x`** |
| `0.71%` | `items.GroupedBIOCRF.decode` | `174.55` | `18.37` | `15.99` | `30.44` | **`9.50x`** |
| `0.69%` | `body.GroupedBIOCRF.decode` | `173.30` | `17.84` | `16.15` | `29.22` | **`9.71x`** |
| `0.64%` | `body.GroupedBIOCRF.span_marginals` | `551.51` | `16.63` | `15.65` | `26.52` | **`33.16x`** |
| `0.29%` | `items.FieldWindow.from_batch` | `0.01` *(lazy)* | `7.59` | `6.55` | `13.79` | *materialized* |
| `0.28%` | `body.InvoiceDataset.tokenize_windows` | `7.50` | `7.28` | `4.99` | `19.04` | `1.03x` |
| `0.27%` | `items.InvoiceDataset.tokenize_windows` | `6.82` | `6.94` | `4.85` | `18.22` | `0.98x` |
| `0.15%` | `XYCut.reorder_words` | `3.81` | `3.90` | `2.42` | `11.34` | `0.98x` |
| `0.12%` | `OCRReadingOrder.build` | `3.38` | `3.08` | `1.84` | `9.80` | `1.10x` |
| `0.08%` | `body.LayoutLMSpanDecoder.decode` | `20.48` | `2.00` | `1.20` | `5.84` | **`10.24x`** |
| `0.08%` | `items.LayoutLMSpanDecoder.decode` | `21.12` | `1.96` | `1.14` | `5.91` | **`10.75x`** |
| `0.07%` | `body.FieldWindow.from_batch` | `0.01` *(lazy)* | `1.91` | `1.57` | `3.44` | *materialized* |
| `0.07%` | `MonetaryNormalizer.normalize` | `1.66` | `1.70` | `1.25` | `4.59` | `0.98x` |
| `0.04%` | `body.InvoiceJSONBuilder.build` | `1.10` | `1.15` | `0.56` | `4.16` | `0.96x` |
| `0.03%` | `items.LineItemRowClusterer.cluster` | `0.77` | `0.78` | `0.30` | `2.68` | `0.99x` |
| `<0.01%` | `items.TableRegionDetector.detect` | `0.12` | `0.13` | `0.10` | `0.30` | `0.95x` |
| `<0.01%` | `LayoutLMDocumentInspector.merge` | `0.02` | `0.02` | `0.01` | `0.02` | `1.00x` |

### Page-Count Scaling (`v3`, `n = 1,000`)

| Page Count | Docs | Total Mean (ms) | Total p50 (ms) | Total p95 (ms) | PaddleOCR Mean (ms) | **All Non-OCR Mean (ms)** | Render (ms) | 2x Forward (ms) | 2x CRF (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` page | `740` | `1,855.2` | `1,746.4` | `2,817.2` | `1,497.1` (`80.7%`) | **`358.1` (`19.3%`)** | `98.5` | `87.8` | `65.5` |
| `2` pages | `199` | `3,912.6` | `3,369.6` | `6,924.5` | `3,362.7` (`85.9%`) | **`549.9` (`14.1%`)** | `115.9` | `115.2` | `82.3` |
| `3` pages | `61` | `7,267.3` | `6,939.1` | `12,041.0` | `6,272.4` (`86.3%`) | **`994.9` (`13.7%`)** | `192.7` | `186.3` | `136.1` |

---

## 4. `NVIDIA RTX A6000` GPU Telemetry Diagnosis (`gpu.csv`)

![RTX A6000 GPU Utilization & Page-Count Scaling](assets/layoutlmv3-inference-benchmark_2026-12-26/v3_gpu_telemetry_and_page_scaling.png)

Across `2,638` one-second `nvidia-smi` samples on the **`NVIDIA RTX A6000`**:

- **GPU compute utilization (`utilization.gpu [%]`)**: mean = **`20.25%`**, `p50 = 21.0%`, `p90 = 28.0%`, `p95 = 29.0%`, `max = 36.0%` (`2.0%` of samples at `0%` during startup downloads).
- **GPU memory allocated (`memory.used [MiB]`)**: steady-state `p50 = 17,140 MiB` (`16.74 GiB`), `max = 17,312 MiB` (`16.91 GiB`).
- **Why GPU utilization averages `20.3%`**:
  1. The `LayoutLMv3` + `O(log L)` associative-scan `GroupedBIOCRF` pipeline now finishes in **`358 ms`** on 1-page documents (`87.8 ms` forward + `65.5 ms` CRF), leaving the RTX A6000 waiting on `PaddleOCR` for **`83.26%`** of wall time.
  2. As shown in `inference.log`, `PaddleOCR` ran default **`PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`** in uncompiled Paddle eager execution (without TensorRT / ONNXRuntime `--ocr-enable-hpi`, mobile models, or cross-document micro-batching), which executes sequential per-box recognition crops with substantial CPU preprocessing between small GPU launches and reserves ~`15+ GiB` in Paddle's default CUDA caching allocator.

---

## 5. Corpus-Wide Output & `PP-OCRv6` Word-Box Tokenization Audit (`predictions/` + `cache/`)

Inspecting all `1,000` JSON outputs in `data/interim/layoutlm-v3.N5tvRl/predictions/` and their `1,000` cached `PP-OCRv6` files in `cache/` confirmed the `v2` dual-model fix while exposing a critical **`PP-OCRv6` punctuation-splitting domain shift**:

1. **Dual-model `subtotal` and currency extraction verified**:
   - `subtotal.total` is populated (non-null, non-empty) on **`857 / 1,000` (`85.7%`)** test invoices (up from `0 / 4` in `v1` before fixing the `AUXILIARY_TABLE_BOUNDARY_FIELDS` overwrite).
   - `subtotal.tax` is populated on **`105 / 1,000` (`10.5%`)** test invoices.
   - `subtotal.currency` is resolved on **`686 / 1,000` (`68.6%`)** test invoices (`"$"`: `677`, `"USD"`: `8`, `"CHF"`: `1`).
2. **Newly discovered `PP-OCRv6` `return_word_box=True` punctuation-splitting defect**:
   - Frozen DocILE training OCR tokenizes words strictly on whitespace, keeping `"3,966.00"`, `"$1,870.00"`, `"$375.00"`, and `"8/3/2020"` as single tokens.
   - By contrast, `PP-OCRv6_medium` with `return_word_box=True` splits intra-token punctuation into separate word boxes:
     - **Split thousands separators (`['3', ',', '966.00']`)**: occurs **`2,903` times across `601 / 1,000` (`60.1%`) documents** (for example, `013bef0110c547a5ae729233` split `"3,966.00"` into `['3', ',', '966.00']` and `"1,586.40"` into `['1', ',', '586.40']`, causing `B-TOTAL` on `'3'` to normalize to `"3.00"` and `total_price` on `'1'` to normalize to `"1.00"`).
     - **Split adjacent currency symbols (`['$', '375.00']`)**: occurs **`8,503` times across `760 / 1,000` (`76.0%`) documents**.
     - **Empty-string `""` monetary values (`MonetaryNormalizer.canonical_amount("$") -> ""`)**: when a standalone `"$"` box is selected as a monetary cell span and `MonetaryNormalizer.canonical_amount` (`app/extraction/layoutlm/monetary.py:35`) strips `"$"`, `cleaned.strip()` returns `""` instead of `None`, producing **`1,326` empty-string `""` monetary fields across `200 / 1,000` (`20.0%`) documents** (such as `01cfa3666a4b434eb246a939`).
   - **Targeted downstream repair (for live PDF inference consumer)**:
     1. In `PaddleWordSplitter._result_detections` (`app/detection/paddleocr/postprocess.py`), regroup sub-word boxes back to whitespace-delimited `rec_texts` tokens (`re.finditer(r"\S+", text)`) by taking the union bounding box of constituent character/punctuation boxes so `"$1,870.00"` and `"3,966.00"` remain single tokens matching DocILE training tokenization.
     2. In `MonetaryNormalizer.canonical_amount` (`app/extraction/layoutlm/monetary.py:35`), return `cleaned.strip() or None` so stripped symbol-only spans never emit `""`.

---

## 6. Strategic Decision: Further `LayoutLMv3` Tuning vs. Proceeding to `mT5`

**Recommendation: Freeze `LayoutLMv3` performance tuning here and proceed immediately to `mT5 — Invoice Body` ([mt5-body-v1.md](../plans/mt5-body-v1.md)).**

1. **`LayoutLMv3` extraction and post-processing are already sub-450 ms (`358 ms` on 1-page PDFs)**:
   - `O(log L)` `GroupedBIOCRF` (`72.9 ms`), `2x LayoutLMv3` forward (`98.2 ms`), in-memory MuPDF rendering (`107.8 ms`), and zero-`DataFrame` post-processing (`77.7 ms`) leave no meaningful bottleneck inside `LayoutLMv3` code (`16.74%` of total wall time combined).
2. **The remaining `83.26%` (`2,156.7 ms`) is `PaddleOCR`, which is model-agnostic**:
   - `PaddleOCR` is a shared upstream PDF-to-words stage used identically by both `LayoutLMv3` and `mT5` during live PDF inference, and is **not invoked at all** during `mT5` benchmark training and evaluation on `docile-mt5-body.parquet` (`5,394` documents use frozen DocILE `ocr_data`).
3. **Complete the `3 models x 2 tasks` architectural benchmark first**:
   - Evaluating `mT5` (`Invoice Body` via [mt5-body-v1.md](../plans/mt5-body-v1.md), followed by `Line Items`) answers whether seq2seq generation overcomes frozen-OCR noise (`whitespace_document_accuracy >= 0.15`) and the `51.7%` `LayoutLMv3` complete-row F1 ceiling before investing in shared production OCR runtime upgrades (`PP-OCRv5_mobile` + `--ocr-enable-hpi`, born-digital `pymupdf` fast path, and `PaddleWordSplitter` whitespace box regrouping) once for the winning consumer architecture.
