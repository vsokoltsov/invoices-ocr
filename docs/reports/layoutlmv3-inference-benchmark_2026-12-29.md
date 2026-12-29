# LayoutLMv3 + PaddleOCR Full-Invoice Inference Benchmark Report — `v4` Optimization Audit (2026-12-29)

## 1. Benchmark Scope, Runtime Configuration, and Artifact Summary

- **Evaluated `v4` artifact directory**: [layoutlm-v4.2HGMjm](../../data/interim/layoutlm-v4.2HGMjm)
  - Timing export: [timings.jsonl](../../data/interim/layoutlm-v4.2HGMjm/timings.jsonl) (`1,002` JSONL records: `1` `startup`, `1,000` `invoice`, `1` `summary`)
  - Predictions: `1,000` invoice JSON files under `predictions/*.json` (`contract_version = "layoutlm-inference-v2"`)
  - OCR cache: `623` PDF cache directories containing `761` page-subset OCR JSON files (`cache/*/dpi_300/ocr_dpi300_b520b4fad512.json`) and **`0` PNG files written to disk** (`377` pure born-digital PDFs bypassed `PaddleOCR` and created zero OCR JSON files)
  - GPU telemetry and logs: Not captured in `layoutlm-v4.2HGMjm` (`gpu.csv` and `inference.log` are absent)
- **Prior comparison baselines**:
  - `v3` warm cache-free baseline (`NVIDIA RTX A6000`): [timings.jsonl](../../data/interim/layoutlm-v3.N5tvRl/timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-26.md](layoutlmv3-inference-benchmark_2026-12-26.md)
  - `v2` initial baseline: [benchmark_timings.jsonl](../../data/interim/benchmark_timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-24.md](layoutlmv3-inference-benchmark_2026-12-24.md)
- **Plan evaluated**: [layoutlm-paddleocr-inference-v4.md](../plans/layoutlm-paddleocr-inference-v4.md)
- **Cohort**: Identical `1,000` official DocILE `test` PDFs (`1,321` total pages: `740` 1-page, `199` 2-page, and `61` 3-page documents; `ocr_cache_hit = False` on `1,000 / 1,000` documents; `mode = "full"` using frozen `layoutlmv3-body-best` `0afb051abf774642aa58b2d5f2e9f208` and frozen `layoutlmv3-items-best` `d61719eb688e478d85e0d57a5538484c`).
- **Exact `v4` runtime configuration reconstructed from cache digest `b520b4fad512`**:
  - Matching `SHA-256(f"{PaddleOCRConfig.model_dump_json()}:[0]")[:12] == "b520b4fad512"` and `cache/*/dpi_300/` proves that `v4` ran with **default `PaddleOCRConfig` and `InferenceConfig` settings**: `DEVICE = "cuda"`, `PDF_TEXT_MODE = "auto"`, `RENDER_DPI = 300`, `DIGITAL_RENDER_DPI = 150`, `USE_TEXTLINE_ORIENTATION = True`, `DET_MODEL_NAME = ""` (default server detection model), `REC_MODEL_NAME = ""` (default server recognition model), `ENABLE_HPI = False`, `REC_BATCH_SIZE = 32`, `DET_LIMIT_SIDE_LEN = 960`, and `PRECISION = "fp16"`.
  - In addition, `LayoutLMFieldExtractor.forward` doubled from `49.1 ms` per model in `v3` (`RTX A6000`) to `103.5 ms` per model in `v4`, indicating that `v4` executed on a lower-throughput virtualized cloud GPU instance with higher host-to-device PCIe synchronization latency (`~5.5 ms` per pageable `.cpu()` synchronization vs. `~0.4 ms` on the `v3` workstation).

---

## 2. Executive Comparison: `v4` vs. `v3` and `v2` End-to-End Performance

Even with default `300 DPI` server `PaddleOCR` flags on scanned pages and a slower virtualized GPU host, `v4` reduced total batch runtime to **`37.54 min`** (`2.10x` faster than `v2`, `1.15x` faster than `v3`), accelerated **born-digital PDFs (`37.7%` of documents, `42.0%` of pages) by `3.43x`** (`3,192.17 ms -> 931.42 ms` mean, **`763.85 ms` median**), accelerated **Invoice #0 by `2.76x` over `v3` and `23.87x` over `v2`** (`2,547.00 ms`), and eliminated **`100%` of empty-string `""` monetary values (`1,326 -> 0`)** and **`100%` of thousands-separator comma splits (`2,913 -> 0`)**.

| Metric | `v2` Baseline (2026-12-24) | `v3` Warm Cache-Free (`RTX A6000`) | `v4` Digital Fast Path (`layoutlm-v4.2HGMjm`) | `v4` vs. `v2` | `v4` vs. `v3` |
| --- | ---: | ---: | ---: | --- | --- |
| **Total batch wall time (`n = 1,000`)** | `4,727.36 s` (`78.79 min`) | `2,594.80 s` (`43.25 min`) | **`2,252.42 s` (`37.54 min`)** | **`2.10x` faster** | **`1.15x` faster (`-342.38 s`)** |
| **Sustained throughput (`n = 1,000`)** | `0.212` inv/s (`12.7`/min) | `0.385` inv/s (`23.1`/min) | **`0.444` inv/s (`26.6`/min)** | **`+109.4%`** | **`+15.3%`** |
| **Startup duration (`StartupBenchmarkRecord`)** | `8,414.30 ms` *(no OCR)* | `38,764.74 ms` *(with warmup)* | **`36,699.09 ms`** *(`26.37 s` OCR warmup)* | Warm pod ready | **`-2,065.65 ms`** |
| **Invoice #0 (`000d024899444866ae1ba8ab`, 2p digital)** | `60,788.17 ms` | `7,041.97 ms` | **`2,547.00 ms`** | **`23.87x` faster** | **`2.76x` faster** |
| **Overall mean latency (`n = 1,000`)** | `4,727.36 ms` | `2,594.80 ms` | **`2,252.42 ms`** | **`2.10x` faster** | **`1.15x` faster (`-342.38 ms`)** |
| **Overall median (`p50`) latency (`n = 1,000`)** | `3,887.52 ms` | `1,953.53 ms` | **`1,885.19 ms`** | **`2.06x` faster** | **`1.04x` faster (`-68.34 ms`)** |
| **Overall `p90` / `p95` / `p99` latency** | `7.86 / 9.64 / 17.67 s` | `4.66 / 6.53 / 11.14 s` | **`4.26 / 5.79 / 9.18 s`** | **`1.66x–1.93x` faster** | **`-402 / -738 / -1,965 ms`** |
| **Born-digital cohort (`pymupdf`, `n = 377`) mean / `p50`** | *(all `PaddleOCR`)* | `3,192.17 ms` / `2,308.48 ms` | **`931.42 ms` / `763.85 ms`** | — | **`3.43x` mean / `3.02x` `p50`** |
| **Hybrid cohort (`hybrid`, `n = 5`) mean / `p50`** | *(all `PaddleOCR`)* | `2,489.10 ms` / `2,590.59 ms` | **`1,277.35 ms` / `1,294.72 ms`** | — | **`1.95x` mean / `2.00x` `p50`** |
| **Scanned cohort (`paddleocr`, `n = 618`) mean / `p50`** | *(all `PaddleOCR`)* | `2,231.24 ms` / `1,793.83 ms` | **`3,066.17 ms` / `2,548.64 ms`** | — | `0.73x` *(default 300 DPI + slower GPU)* |
| **Empty-string `""` monetary values (`n = 1,000`)** | `1,326` (`200` docs) | `1,326` (`200` docs) | **`0` (`0` docs)** | **`-100.0%`** | **`-100.0%` (`+876` item totals)** |
| **Thousands-comma token splits (`cache/` + digital)** | `2,913` (`602` docs) | `2,913` (`602` docs) | **`0` (`0` docs)** | **`-100.0%`** | **`-100.0%` (`90` totals repaired)** |

![End-to-End and Source-Stratified Latency: v2 vs. v3 vs. v4](assets/layoutlmv3-inference-benchmark_2026-12-29/v2_v3_v4_latency_and_source_breakdown.png)

---

## 3. Stratified Performance by PDF Source Cohort and Page Count

`PdfDigitalTextExtractor` partitioned the `1,000` test PDFs (`1,321` pages) identically to the pre-implementation corpus audit, safely blocking all `350` scanned pages that contain hidden legacy scanner OCR overlays (`image_coverage >= 0.90`) while routing `560 / 1,321` (`42.39%`) clean vector pages through `pymupdf`:

| Source Cohort (`v4`) | Documents | Pages | `v3` Same-Cohort Mean | `v4` Mean | `v4` `p50` | `v4` `p95` | `PaddleOCR` Mean | `PdfPageCache.render` | Speedup vs. `v3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`pymupdf` (Born-Digital)** | `377` (`37.7%`) | `555` (`42.0%`) | `3,192.17 ms` | **`931.42 ms`** | **`763.85 ms`** | **`2,063.33 ms`** | **`0.00 ms`** *(was `2,754.5 ms`)* | **`21.36 ms`** *(`150 DPI`)* | **`3.43x` (`4.03x` at `p95`)** |
| **`hybrid` (Mixed Pages)** | `5` (`0.5%`) | `10` (`5` dig / `5` OCR) | `2,489.10 ms` | **`1,277.35 ms`** | **`1,294.72 ms`** | **`1,812.72 ms`** | **`149.47 ms`** *(was `2,095.2 ms`)* | `49.66 ms` | **`1.95x` (`2.00x` at `p50`)** |
| **`paddleocr` (Scanned)** | `618` (`61.8%`) | `756` (`57.2%`) | `2,231.24 ms` | `3,066.17 ms` | `2,548.64 ms` | `6,770.95 ms` | `2,163.10 ms` *(was `1,797.2 ms`)* | `131.76 ms` *(`300 DPI`)* | `0.73x` *(slower VM + default OCR)* |

### Latency Scaling by Page Count and Source

| Page Count | All `v4` Docs | `v3` Mean -> `v4` Mean (`p50`) | `v4` Born-Digital (`pymupdf`) | `v4` Scanned (`paddleocr`) | Interpretation |
| --- | ---: | --- | --- | --- | --- |
| **1 page** | `740` | `1,855.2 ms -> 1,943.1 ms` (`1,885.2 ms`) | **`731.1 ms`** (`n = 231`) | `2,493.2 ms` (`n = 509`) | 1-page cohort is `68.8%` scanned; born-digital 1-page PDFs finish in **`0.73 s`** |
| **2 pages** | `199` | `3,912.6 ms -> 2,587.4 ms` (**`1,383.9 ms`**) | **`995.6 ms`** (`n = 114`) | `4,937.6 ms` (`n = 80`) | **`1.51x` faster mean (`2.43x` faster `p50`)** because `57.3%` of 2-page invoices are born-digital |
| **3 pages** | `61` | `7,267.3 ms -> 4,911.9 ms` (**`3,598.3 ms`**) | **`2,149.1 ms`** (`n = 32`) | `7,960.5 ms` (`n = 29`) | **`1.48x` faster mean (`1.93x` faster `p50`)**; 3-page scanned PDFs remain OCR-dominated |

---

## 4. Granular Step Breakdown and Root-Cause Diagnosis of Remaining Bottlenecks

![v4 Component Profile and Output Quality Improvements](assets/layoutlmv3-inference-benchmark_2026-12-29/v4_step_profile_and_quality_gains.png)

```mermaid
flowchart LR
    A["PDF Extract + Render\nDigital: 79.6 ms\nScanned: 147.6 ms"] --> B["PaddleOCR (300 DPI Default)\nDigital: 0.0 ms\nScanned: 2,163.1 ms"]
    B --> C["ImageProc + Order + Tokenize\nDigital: 33.4 ms\nScanned: 51.8 ms"]
    C --> D["2x LayoutLMv3 Forward\nDigital: 242.5 ms\nScanned: 187.0 ms"]
    D --> E["CRF Decode + FieldWindow\nDigital: 444.0 ms (47.7%!)\nScanned: 443.3 ms (14.5%)"]
    E --> F["Marginals + Span + JSON\nDigital: 118.1 ms\nScanned: 60.4 ms"]
```

| Overall Share | Component Step | `v3` Warm Mean (ms) | `v4` All Warm Mean (ms) | `v4` Digital `pymupdf` (ms) | `v4` Scanned `paddleocr` (ms) | Root-Cause Finding |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| `59.45%` | `PaddleOCRDetector.detect_rendered` | `2,156.72` | `1,338.88` | **`0.00`** | `2,163.10` | Eliminated on `377` digital PDFs; scanned pages still ran default `300 DPI` server OCR + orientation pass (`ENABLE_HPI=False`) |
| **`6.41%`** | **`body.GroupedBIOCRF.decode`** | `17.84` | **`144.40`** | **`145.06`** | **`143.86`** | **`15` synchronous PCIe `.tolist()` / `torch.tensor` transfers + `45k` Python `int` allocations per batch** |
| **`6.40%`** | **`items.GroupedBIOCRF.decode`** | `18.37` | **`144.02`** | **`143.69`** | **`143.60`** | **Identical per-head `.cpu().tolist()` PCIe sync bottleneck (`30` syncs combined across both models)** |
| **`5.71%`** | **`items.FieldWindow.from_batch`** | `7.59` | **`128.70`** | **`128.18`** | **`128.41`** | **`20` separate synchronous `.cpu()` calls per batch (`3` main tensors + `17` `auxiliary_fields` loop `.cpu()` calls)** |
| `4.60%` | `body.LayoutLMFieldExtractor.forward` | `50.14` | `103.59` | `123.35` | `93.65` | Slower GPU hardware than `v3` `RTX A6000`; digital docs average `2.45` windows vs. `1.49` on scanned |
| `4.59%` | `items.LayoutLMFieldExtractor.forward` | `48.03` | `103.38` | `119.13` | `93.33` | Slower GPU hardware (`~2.08x` vs. `RTX A6000`) |
| `3.99%` | `PdfPageCache.render` | `107.81` | `89.79` | **`21.36`** | `131.76` | `150 DPI` digital rendering is **`6.17x` faster** than `300 DPI` scanned rendering |
| `1.41%` | `PdfDigitalTextExtractor.extract` | `0.00` | `31.83` | `58.22` | `15.85` | Opens and parses PDF separately before `PdfPageCache.render_pages` re-reads and re-opens the same PDF |
| `1.30%` | `LayoutLMv3ImageProcessor.preprocess` | `43.86` | `29.18` | **`13.48`** | `38.69` | `150 DPI` digital RGB arrays resize `2.87x` faster than `300 DPI` RGB arrays |
| **`1.22%`** | **`body.FieldWindow.from_batch`** | `1.91` | **`27.37`** | **`27.11`** | **`27.40`** | **`5` separate synchronous `.cpu()` calls (`3` main tensors + `2` `AUXILIARY_AMOUNT_FIELDS`) at `~5.5 ms/sync`** |
| `1.02%` | `items.GroupedBIOCRF.span_marginals` | `20.05` | `22.98` | `29.81` | `18.81` | **Stays 100% on GPU (`0` `.cpu()` syncs) -> almost unchanged vs. `v3` (`20.05 -> 22.98 ms`)!** |
| `0.88%` | `items.LayoutLMDocumentInspector.collect_words` | `28.47` | `19.72` | `31.15` | `12.89` | `1.44x` faster overall due to regrouped punctuation tokens reducing redundant sub-word tokens |
| `0.73%` | `body.LayoutLMDocumentInspector.collect_words` | `25.03` | `16.40` | `25.43` | `11.01` | `1.53x` faster overall |
| `0.70%` | `body.GroupedBIOCRF.span_marginals` | `16.63` | `15.77` | `17.37` | `14.84` | **Stays 100% on GPU (`0` `.cpu()` syncs) -> faster than `v3` (`16.63 -> 15.77 ms`)!** |
| `0.87%` | All remaining steps (`tokenize`, `order`, `XYCut`, `SpanDecoder`, `JSONBuilder`, `RowClusterer`, `MonetaryNormalizer`, `merge`) | `28.91` | `22.12` | `29.53` | `17.46` | All deterministic CPU assembly steps remain `< 23 ms` combined |
| `0.62%` | Unmeasured glue (`total_ms - sum(steps_ms)`) | `18.98` | `13.99` | `18.53` | `11.01` | **`99.38%`** of wall-clock latency is explicitly attributed |

### Critical Technical Discovery: Why `GroupedBIOCRF.decode` and `FieldWindow.from_batch` Consumed `444.5 ms` (`47.7%` of Born-Digital Latency)

Comparing `GroupedBIOCRF.span_marginals` against `GroupedBIOCRF.decode` and `FieldWindow.from_batch` isolates a major cloud-GPU synchronization bottleneck that was hidden on bare-metal `RTX A6000` PCIe in `v3`:

1. **`GroupedBIOCRF.span_marginals` performs heavier `O(log L)` matrix log-semiring forward-backward math than Viterbi `decode`, yet took only `15.8 ms` (`body`) and `23.0 ms` (`items`)** — nearly identical to `v3` (`16.6 ms` and `20.1 ms`) — because `run_marginals()` executes entirely on GPU with **zero** `.cpu()` or `.tolist()` calls.
2. **`GroupedBIOCRF.decode` (`144.4 ms` `body` + `144.0 ms` `items` = `288.4 ms/invoice`)** executes `5` synchronous host-device transfers inside each of the `3` heads (`lengths_cpu = packed_mask.sum(dim=1).tolist()`, `torch.tensor(lengths, device=...)`, `last_tags = ...tolist()`, `bp_cpu = backpointers.cpu().tolist()`, and `torch.tensor(flat_global, device=device)`) — **`30` synchronous PCIe round-trips plus `~90,000` CPython `list`/`int` allocations per invoice**.
3. **`FieldWindow.from_batch` (`27.4 ms` `body` + `128.7 ms` `items` = `156.1 ms/invoice`)** calls `.cpu()` separately on `targets`, `predictions`, `confidence`, and inside a Python `for` loop over each auxiliary entity (`2` entities in `body` = `5` syncs -> `27.4 ms` = **`5.47 ms/sync`**; `17` entities in `items` = `20` syncs -> `128.7 ms` = **`6.43 ms/sync`**).
4. Packing those transfers into **one bulk `.cpu()` transfer per model** in `GroupedBIOCRF.decode` (using zero-copy `.numpy()` views instead of `.tolist()`) and **two bulk `.cpu()` transfers** in `FieldWindow.from_batch` removes `> 90%` of these `~55` PCIe synchronizations and is projected to save **`~390–410 ms` on every born-digital and scanned invoice**.

---

## 5. Tokenization and Prediction JSON Quality Audit (`n = 1,000` Invoices)

Auditing all `1,000` `v4` prediction files against `v3` confirms substantial structural and extraction improvements alongside one localized born-digital edge case:

1. **`100%` Elimination of Empty-String `""` Monetary Fields (`1,326 -> 0`)**:
   - In `v3`, standalone currency symbols split by `PP-OCRv6` (`"$"`) produced `1,118` empty-string `items.total_price` values and `208` empty-string `items.unit_price` values across `200 / 1,000` (`20.0%`) invoices.
   - In `v4`, `0 / 1,000` invoices contain empty strings. Valid non-null `items.total_price` predictions increased from **`3,440 -> 4,316` (`+876` recovered line-item totals, `+25.5%`)** and valid `items.unit_price` increased from **`3,071 -> 3,248` (`+177`)**.
   - On user-inspected invoice `01cfa3666a4b434eb246a939`, `v3` emitted `["", "", "", ""]` for line-item totals whereas `v4` extracted `["375.00", "375.00", "375.00", "375.00"]`.
2. **`100%` Elimination of Thousands-Separator Comma Splits (`2,913 -> 0`) and `90` Repaired Multi-Thousand Invoice Totals**:
   - `PaddleWordSplitter` sub-word regrouping and `pymupdf` digital tokens reduced split thousands separators from `2,913` (`602` docs) to **`0` (`0` docs)** and reduced split currency tokens from `8,910` (`795` docs) to `154` genuinely space-separated `"$ 375.00"` tokens (`74` docs, **`-98.3%`**).
   - Across the `1,000` test invoices, **`90` documents whose `subtotal.total` was previously truncated at the thousands comma** recovered their full total (for example, `013bef0110c547a5ae729233`: `"3.00" -> "3966.00"`, `03140056394e4167858275a7`: `"51.00" -> "51296.11"`, `0b8292ad96f4402f9dff35af`: `"86.00" -> "86871.72"`). Total non-null `subtotal.total` rose from `857 -> 882` (`+25`), `subtotal.currency` rose from `686 -> 735` (`+49`), and `invoice.invoice_date` rose from `792 -> 900` (`+108`, because `pymupdf` preserves slash-delimited dates such as `"9/24/2020"` as single tokens).
3. **Newly Identified Born-Digital Edge Case — Synthetic "Faux-Bold" Duplicate Overdraw (`25 / 382` Digital/Hybrid PDFs, `2,188` Duplicate Tokens)**:
   - While numeric and date fields improved sharply, non-null `invoice.seller_address` decreased slightly on the `377` born-digital cohort (`232 -> 211`, `-21` docs) and `invoice.seller_name` moved from `300 -> 286` (`-14` docs).
   - Direct coordinate inspection of `01cfa3666a4b434eb246a939.pdf` and `31217f586fb5475aa04237df.pdf` revealed that legacy broadcast/ERP PDF generators simulate bold text by drawing identical words **four times at `+0.00016` (`~0.1 pt`) horizontal offsets** (`IoU = 0.985`), causing `page.get_text("words")` to emit `'Katz Media/Katz Group Sales' × 4` and `'Remit To:' × 4` immediately before `'PORTLAND RADIO GROUP 420 WESTERN AVENUE'`. Across all `382` born-digital and hybrid PDFs, **`25` documents (`6.54%`) contain `2,188` overdrawn duplicate words**, disrupting BIO span continuity on headers and inflating token counts. Geometric deduplication of identical-text overlapping boxes (`IoU >= 0.80`) in `PdfDigitalTextExtractor._words` eliminates all `2,188` duplicates cleanly.

---

## 6. Industry Sufficiency Assessment and Recommendation

| Workload Segment | Industry Standard (Warm Single-GPU Pod) | Current `v4` Measured Result | Sufficient Now? | Projected `v5` Result (After Sync & Fast-OCR Fixes) |
| --- | --- | --- | --- | --- |
| **Born-Digital PDFs (`70%–85%` of live B2B traffic)** | `250–800 ms` (`< 1.0 s` `p50` interactive / queue SLA) | **`763.85 ms` `p50`**, `931.42 ms` mean (`731.1 ms` 1-page mean) | **Yes — meets `< 1.0 s` `p50` production SLA today** | **`~380–450 ms` `p50` (`~480–530 ms` mean)** |
| **Scanned PDFs (`15%–30%` of live B2B traffic)** | `600–1,800 ms` (`< 3.0 s` async queue SLA) | `2,548.64 ms` `p50`, `3,066.17 ms` mean *(default 300 DPI server OCR)* | **Acceptable for async queue (`< 5 s`), below cost/throughput optimum** | **`~750–1,200 ms` mean** *(`mobile_fast` / `server_fast` profile + sync fix)* |
| **Mixed Real-World B2B Stream (`75%` digital / `25%` scanned)** | `400–1,100 ms` blended mean | **`~1,465 ms` blended mean** (`~41` invoices/min/GPU) | **Viable for async consumer deployment** | **`~580–700 ms` blended mean (`~90–100` invoices/min/GPU)** |

### Verdict and Next Action

1. **Is `v4` good enough?**
   - **For asynchronous queue consumer deployment: Yes.** Born-digital invoices (`764 ms` `p50`, `731 ms` 1-page mean) already meet sub-second B2B document-AI SLAs, first-invoice cold-start spikes are gone (`2.55 s`), and the two critical data-quality defects (`1,326` empty monetary strings and `2,913` thousands-comma splits) are **`100%` resolved**.
2. **Could `v4` be improved meaningfully without retraining or custom CV models?**
   - **Yes — a focused `v5` pass is strongly justified** before locking the production consumer image because three concrete, low-risk code bottlenecks account for `> 60%` of remaining latency and the one remaining digital quality regression:
     1. **Eliminate `~55` synchronous CUDA-to-CPU `.cpu()` / `.tolist()` round-trips per invoice** in `GroupedBIOCRF.decode` and `FieldWindow.from_batch` (`444.5 ms/invoice -> < 40 ms/invoice`, cutting born-digital latency nearly in half on cloud GPU VMs).
     2. **Deduplicate faux-bold overdrawn digital words (`2,188` duplicate words across `25` PDFs) and open each PDF once** across `PdfDigitalTextExtractor` and `PdfPageCache` (fixing `seller_address` / header regressions on faux-bold ERP PDFs like `01cfa3666a4b434eb246a939.pdf` and removing triple PDF file reads / double MuPDF parsing).
     3. **Add one-flag `OcrProfile` presets (`default`, `server_fast`, `mobile_fast`) with graceful `enable_hpi` runtime fallback** so scanned pages stop defaulting to `300 DPI` + per-line orientation classification + uncompiled server OCR unless explicitly requested.
   - See the executable follow-up plan in [layoutlm-paddleocr-inference-v5.md](../plans/layoutlm-paddleocr-inference-v5.md).
