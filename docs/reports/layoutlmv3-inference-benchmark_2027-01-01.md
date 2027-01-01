# LayoutLMv3 + PaddleOCR Full-Invoice Inference Benchmark Report — `v5` Optimization Audit (2027-01-01)

## 1. Benchmark Scope, Reconstructed Runtime Configuration, and Artifact Summary

- **Evaluated `v5` artifact directory**: [layoutlm-v5.KE2rKE](../../data/interim/layoutlm-v5.KE2rKE)
  - Timing export: [timings.jsonl](../../data/interim/layoutlm-v5.KE2rKE/timings.jsonl) (`1,002` JSONL records: `1` `startup`, `1,000` `invoice`, `1` `summary`, completed `2026-12-31T20:00:17Z`)
  - Structured planning handoff: [analysis_handoff.json](assets/layoutlmv3-inference-benchmark_2027-01-01/analysis_handoff.json)
  - Predictions: `1,000` invoice JSON files under `predictions/*.json` (`prediction_contract = "layoutlm-inference-v2"`)
  - OCR cache: **`623` PDF cache directories** (`618` `paddleocr` + `5` `hybrid`) containing `623` OCR JSON files (`cache/*/dpi_300/ocr_dpi300_*.json`), **`0` PNG files written to disk**, and **`0` cache directories created for the `377` pure born-digital (`pymupdf`) PDFs** (confirming single-open PDF reuse and lazy cache-directory creation from Phase 2.2)
- **Prior comparison baselines**:
  - `v4` digital fast-path baseline: [timings.jsonl](../../data/interim/layoutlm-v4.2HGMjm/timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-29.md](layoutlmv3-inference-benchmark_2026-12-29.md)
  - `v3` warm cache-free baseline (`NVIDIA RTX A6000`): [timings.jsonl](../../data/interim/layoutlm-v3.N5tvRl/timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-26.md](layoutlmv3-inference-benchmark_2026-12-26.md)
  - `v2` initial baseline: [benchmark_timings.jsonl](../../data/interim/benchmark_timings.jsonl) and [layoutlmv3-inference-benchmark_2026-12-24.md](layoutlmv3-inference-benchmark_2026-12-24.md)
- **Plan evaluated**: [layoutlm-paddleocr-inference-v5.md](../plans/layoutlm-paddleocr-inference-v5.md)
- **Cohort**: Identical `1,000` official DocILE `test` PDFs (`1,321` total pages: `740` 1-page, `199` 2-page, and `61` 3-page documents; `ocr_cache_hit = False` on `1,000 / 1,000` documents; `mode = "full"` using frozen `layoutlmv3-body-best` `0afb051abf774642aa58b2d5f2e9f208` and frozen `layoutlmv3-items-best` `d61719eb688e478d85e0d57a5538484c`; `reference_leakage_in_inference == 0`).
- **Exact `v5` runtime configuration reconstructed from cache digests (`837a04c3e0d5`, `3f5378ca8844`, `db5d66878a31`, `cf1f64bd9545`)**:
  - Matching `SHA-256(f"{PaddleOCRConfig.model_dump_json()}:[0]")[:12] == "837a04c3e0d5"` (`509` 1-page scanned PDFs; plus `:[0, 1] -> 3f5378ca8844` on `80` 2-page scanned PDFs, `:[0, 1, 2] -> db5d66878a31` on `29` 3-page scanned PDFs, and `:[1] -> cf1f64bd9545` on `5` hybrid PDFs) and `"render_dpi": 300` in `predictions/*.json` proves the exact active runtime JSON:
    `{"PROFILE":"mobile_fast","LANG":"en","MIN_CONFIDENCE":0.3,"USE_TEXTLINE_ORIENTATION":true,"DEVICE":"cuda","DET_MODEL_DIR":"","REC_MODEL_DIR":"","DET_MODEL_NAME":"","REC_MODEL_NAME":"","ENABLE_HPI":false,"REC_BATCH_SIZE":32,"DET_LIMIT_SIDE_LEN":960,"PRECISION":"fp16"}`.
  - **Key configuration discovery**: The operator passed `PADDLEOCR_PROFILE=mobile_fast`, **but `.env` values copied from `.env.sample` (`INFERENCE_RENDER_DPI=300`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION=true`, `PADDLEOCR_DET_MODEL_NAME=`, `PADDLEOCR_REC_MODEL_NAME=`, `PADDLEOCR_ENABLE_HPI=false`) were loaded via `uv run --env-file .env` and `Settings(env_file=".env")`, entering `model_fields_set` and silently overriding all five `mobile_fast` profile fields back to `300 DPI` default server `PaddleOCR`**.
  - **Hardware comparability note**: Per-model `LayoutLMFieldExtractor.forward` averaged `30.56 ms` (`body`) and `30.52 ms` (`items`) in `v5` versus `50.14 ms` / `48.03 ms` on `v3` (`RTX A6000`) and `103.59 ms` / `103.38 ms` on `v4` (a slower virtualized cloud GPU). Step-level speedups below therefore separate algorithmic gains (`27.64x` PCIe sync collapse vs. `2.36x–3.40x` raw GPU compute gain) from hardware differences.

---

### 2. Executive Comparison: `v5` vs. `v4`, `v3`, and `v2` End-to-End Performance

Even with `300 DPI` server `PaddleOCR` active on scanned pages, **`v5` met or exceeded every latency, startup, and extraction-quality target in [layoutlm-paddleocr-inference-v5.md](../plans/layoutlm-paddleocr-inference-v5.md)**: total `1,000`-PDF wall time dropped to **`12.12 min` (`727.10 s`)** (**`6.50x` faster than `v2`**, **`3.57x` faster than `v3`**, **`3.10x` faster than `v4`**), born-digital PDFs (`n = 377`) reached **`240.56 ms` mean and `165.64 ms` `p50`** (**`3.87x` faster than `v4` and `13.27x` faster than `v3`**), and the `GroupedBIOCRF.decode + FieldWindow.from_batch` synchronization bottleneck collapsed **`27.64x` from `444.49 ms` to `16.08 ms` per invoice**.

| Metric | `v2` Baseline (Dec 24) | `v3` Warm (`RTX A6000`) | `v4` Digital Fast Path | **`v5` Bulk Decode + Single-Open (`layoutlm-v5.KE2rKE`)** | `v5` vs. `v2` | `v5` vs. `v4` (`v5` Target) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **Total batch wall time (`n = 1,000`)** | `4,727.36 s` (`78.79 min`) | `2,594.80 s` (`43.25 min`) | `2,252.42 s` (`37.54 min`) | **`727.10 s` (`12.12 min`)** | **`6.50x` faster** | **`3.10x` faster (`-1,525.32 s`)** |
| **Sustained throughput (`n = 1,000`)** | `0.212` inv/s (`12.7`/min) | `0.385` inv/s (`23.1`/min) | `0.444` inv/s (`26.6`/min) | **`1.375` inv/s (`82.5`/min)** | **`+549.6%`** | **`+209.7%`** |
| **Startup duration (`StartupBenchmarkRecord`)** | `8,414.30 ms` *(no OCR)* | `38,764.74 ms` *(warmup)* | `36,699.09 ms` *(`26.37 s` OCR)* | **`13,986.22 ms`** *(`9.65 s` OCR warmup)* | Pre-cached weights | **`2.62x` faster (`-22.71 s`)** |
| **Invoice #0 (`000d024899444866ae1ba8ab`, 2p digital)** | `60,788.17 ms` | `7,041.97 ms` | `2,547.00 ms` | **`1,327.74 ms`** | **`45.78x` faster** | **`1.92x` faster** |
| **Overall mean latency (`n = 1,000`)** | `4,727.36 ms` | `2,594.80 ms` | `2,252.42 ms` | **`727.10 ms`** | **`6.50x` faster** | **`3.10x` faster** |
| **Overall median (`p50`) latency (`n = 1,000`)** | `3,887.52 ms` | `1,953.53 ms` | `1,885.19 ms` | **`600.86 ms`** | **`6.47x` faster** | **`3.14x` faster** |
| **Overall `p90` / `p95` / `p99` latency** | `7.86 / 9.64 / 17.67 s` | `4.66 / 6.53 / 11.14 s` | `4.26 / 5.79 / 9.18 s` | **`1.37 / 1.80 / 3.45 s`** | **`5.12x–5.74x` faster** | **`3.12x / 3.22x / 2.66x` faster** |
| **Born-digital (`pymupdf`, `n = 377`) mean / `p50`** | *(all `PaddleOCR`)* | `3,192.17 / 2,308.48 ms` | `931.42 / 763.85 ms` | **`240.56 ms` / `165.64 ms`** | — | **`3.87x` / `4.61x` (`< 450 ms` PASS)** |
| **Hybrid (`hybrid`, `n = 5`) mean / `p50`** | *(all `PaddleOCR`)* | `2,489.10 / 2,590.59 ms` | `1,277.35 / 1,294.72 ms` | **`279.61 ms` / `276.70 ms`** | — | **`4.57x` / `4.68x`** |
| **Scanned (`paddleocr`, `n = 618`) mean / `p50`** | *(all `PaddleOCR`)* | `2,231.24 / 1,793.83 ms` | `3,066.17 / 2,548.64 ms` | **`1,027.53 ms` / `811.34 ms`** | — | **`2.98x` / `3.14x` (`< 1,200 ms` PASS)** |
| **`CRF.decode + FieldWindow.from_batch` (`4` steps)** | — | `45.71 ms` | `444.49 ms` | **`16.08 ms`** | — | **`27.64x` faster (`< 45 ms` PASS)** |
| **Faux-bold overdrawn digital words (`25` PDFs)** | — | — | `2,188` duplicates | **`10` (`-2,178` removed, `-99.5%`)** | — | **`+4` `seller_address` / `+4` `seller_name` recovered** |
| **Empty-string `""` monetary values (`n = 1,000`)** | `1,326` (`200` docs) | `1,326` (`200` docs) | **`0`** (`0` docs) | **`0` (`0` docs)** | **`-100.0%`** | **Preserved (`4,319` item totals)** |

![End-to-End and Source-Stratified Latency: v2 vs. v3 vs. v4 vs. v5](assets/layoutlmv3-inference-benchmark_2027-01-01/v2_v3_v4_v5_latency_and_source_breakdown.png)

---

### 3. Stratified Performance by PDF Source Cohort and Page Count

`PdfDigitalTextExtractor` maintained identical source routing across all `1,000` PDFs (`377` `pymupdf`, `5` `hybrid`, `618` `paddleocr`), preserving all raster-coverage guards against legacy scanner OCR overlays:

| Source Cohort (`v5`) | Documents | Pages | `v3` Mean | `v4` Mean (`p50`) | **`v5` Mean** | **`v5` `p50`** | **`v5` `p90` / `p95` / `p99`** | `PaddleOCR` Mean | `PdfPageCache.render` | `DigitalExtractor` | Speedup (`v5` vs. `v4` / `v3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`pymupdf` (Born-Digital)** | `377` (`37.7%`) | `555` (`42.0%`) | `3,192.17 ms` | `931.42 ms` (`763.85 ms`) | **`240.56 ms`** | **`165.64 ms`** | `399.8 / 806.8 / 1,086.2 ms` | **`0.00 ms`** | **`10.49 ms`** | **`37.79 ms`** | **`3.87x` / `13.27x`** |
| **`hybrid` (Mixed Pages)** | `5` (`0.5%`) | `10` (`5` dig / `5` OCR) | `2,489.10 ms` | `1,277.35 ms` (`1,294.72 ms`) | **`279.61 ms`** | **`276.70 ms`** | `302.2 / 302.6 / 302.9 ms` | **`64.33 ms`** | `27.74 ms` | `17.35 ms` | **`4.57x` / `8.90x`** |
| **`paddleocr` (Scanned)** | `618` (`61.8%`) | `756` (`57.2%`) | `2,231.24 ms` | `3,066.17 ms` (`2,548.64 ms`) | **`1,027.53 ms`** | **`811.34 ms`** | `1,671.4 / 2,525.3 / 4,339.5 ms` | `775.63 ms` | `85.66 ms` | `9.23 ms` | **`2.98x` / `2.17x`** |

### Latency Scaling by Page Count and Source

| Page Count | All `v5` Docs (`v4 -> v5` Mean / `v5` `p50`) | `v5` Born-Digital `pymupdf` (`v4 -> v5` Mean / `v5` `p50`) | `v5` Scanned `paddleocr` (`v4 -> v5` Mean / `v5` `p50`) | Key Takeaway |
| --- | --- | --- | --- | --- |
| **1 page (`n = 740`)** | `1,943.1 ->` **`609.5 ms`** (`598.1 ms`) | `731.1 ->` **`159.2 ms`** (**`147.5 ms`**, `n = 231`) | `2,493.2 ->` **`813.9 ms`** (`730.7 ms`, `n = 509`) | 1-page born-digital invoices finish in **`0.15 s`** (`4.59x` faster than `v4`); 1-page scans finish in **`0.73 s` `p50`** |
| **2 pages (`n = 199`)** | `2,587.4 ->` **`867.6 ms`** (`370.3 ms`) | `995.6 ->` **`284.2 ms`** (**`234.5 ms`**, `n = 114`) | `4,937.6 ->` **`1,735.7 ms`** (`1,321.8 ms`, `n = 80`) | 2-page born-digital invoices remain sub-`300 ms` (`3.50x` faster than `v4`) |
| **3 pages (`n = 61`)** | `4,911.9 ->` **`1,694.8 ms`** (`1,236.4 ms`) | `2,149.1 ->` **`672.1 ms`** (`797.3 ms`, `n = 32`) | `7,960.5 ->` **`2,823.3 ms`** (`2,642.7 ms`, `n = 29`) | Even 3-page born-digital invoices stay well under `1.0 s` (`672 ms` mean) |

---

### 4. Granular Component Breakdown and Verification of `v5` Architectural Fixes

![PCIe Synchronization Collapse and v5 Component Breakdown](assets/layoutlmv3-inference-benchmark_2027-01-01/v5_pcie_sync_collapse_and_step_profile.png)

| Overall Share | Component Step | `v3` Mean (ms) | `v4` Mean (ms) | **`v5` All Mean (ms)** | **`v5` Digital (ms)** | **`v5` Scanned (ms)** | `v4 -> v5` Speedup & Diagnosis |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`65.97%`** | `PaddleOCRDetector.detect_rendered` | `2,159.63` | `1,337.55` | **`479.66`** | **`0.00`** | `775.63` | `0 ms` on digital; scanned ran `300 DPI` default server OCR (`75.49%` of scanned time) due to `.env` profile shadowing |
| `7.84%` | `PdfPageCache.render` | `107.74` | `89.73` | **`57.03`** | **`10.49`** | `85.66` | Single-open `pymupdf.Document` reuse cut digital `150 DPI` render `21.36 -> 10.49 ms` (**`2.04x`**) |
| `4.20%` | `body.LayoutLMFieldExtractor.forward` | `51.24` | `105.15` | **`30.56`** | `39.88` | `24.92` | Faster GPU than `v4` (`3.44x`) and `v3` (`1.68x`); digital docs average more windows |
| `4.20%` | `items.LayoutLMFieldExtractor.forward` | `48.04` | `103.36` | **`30.52`** | `36.01` | `27.19` | Faster GPU than `v4` (`3.39x`) and `v3` (`1.57x`) |
| `3.52%` | `LayoutLMv3ImageProcessor.preprocess` | `43.91` | `29.17` | **`25.60`** | `13.75` | `32.63` | `150 DPI` digital arrays resize `2.37x` faster than `300 DPI` scanned arrays |
| `2.76%` | `PdfDigitalTextExtractor.extract` | `0.00` | `31.88` | **`20.04`** | `37.79` | `9.23` | Single PDF byte read + single `pymupdf.open` + faux-bold deduplication (`1.59x` faster than `v4`) |
| `1.52%` | `items.LayoutLMDocumentInspector.collect_words` | `28.52` | `19.76` | **`11.06`** | `17.34` | `7.27` | Fewer duplicate faux-bold tokens + faster CPU |
| `1.34%` | `items.GroupedBIOCRF.span_marginals` | `20.07` | `22.99` | **`9.76`** | `12.44` | `8.14` | Pure on-GPU tensor reference (`2.36x` faster GPU than `v4`) |
| `1.31%` | `body.LayoutLMDocumentInspector.collect_words` | `25.08` | `16.44` | **`9.52`** | `14.03` | `6.80` | `1.73x` faster than `v4` |
| `1.06%` | `body.GroupedBIOCRF.span_marginals` | `16.65` | `15.80` | **`7.71`** | `8.27` | `7.37` | Pure on-GPU tensor reference (`2.05x` faster GPU than `v4`) |
| **`0.93%`** | **`body.GroupedBIOCRF.decode`** | `18.08` | `144.58` | **`6.79`** | **`7.69`** | **`6.24`** | **`21.29x` faster than `v4` (`2.66x` faster than `v3` `RTX A6000`) via bulk D2H + NumPy Viterbi** |
| **`0.92%`** | **`items.GroupedBIOCRF.decode`** | `18.37` | `143.91` | **`6.68`** | **`7.50`** | **`6.19`** | **`21.54x` faster than `v4` (`2.75x` faster than `v3` `RTX A6000`)** |
| `0.94%` | `body` + `items` `InvoiceDataset.tokenize_windows` | `14.25` | `11.45` | **`6.89`** | `8.79` | `5.74` | Fast Rust tokenizer (`< 7 ms` combined) |
| **`0.20%`** | **`items.FieldWindow.from_batch`** | `7.59` | `128.58` | **`1.42`** | **`1.46`** | **`1.40`** | **`90.30x` faster than `v4` (`5.33x` faster than `v3` `RTX A6000`) via stacked auxiliary D2H** |
| **`0.16%`** | **`body.FieldWindow.from_batch`** | `1.91` | `27.34` | **`1.19`** | **`1.24`** | **`1.16`** | **`23.05x` faster than `v4` (`1.61x` faster than `v3` `RTX A6000`)** |
| `0.88%` | All remaining deterministic CPU steps (`XYCut`, `OCRReadingOrder`, `SpanDecoder`, `MonetaryNormalizer`, `JSONBuilder`, `RowClusterer`, `TableRegion`, `merge`) | `14.76` | `10.71` | **`6.49`** | `8.94` | `5.02` | `< 6.5 ms` combined |
| `2.23%` | Unmeasured glue (`total_ms - sum(steps_ms)`) | `18.98` | `13.99` | **`16.18`** | `14.93` | `16.95` | Includes single-open `pdf_path.read_bytes()` + `pymupdf.open()` context (`97.77%` attributed) |

- **Proof that the `27.64x` synchronization speedup is algorithmic, not just faster GPU silicon**:
  - Pure on-GPU `GroupedBIOCRF.span_marginals` sped up by **`2.05x–2.36x`** (`38.79 ms -> 17.47 ms`) between the `v4` GPU and `v5` GPU, and `LayoutLMFieldExtractor.forward` sped up by **`3.41x`** (`208.51 ms -> 61.08 ms`).
  - By contrast, `GroupedBIOCRF.decode` sped up by **`21.41x`** (`288.49 ms -> 13.47 ms`) and `items.FieldWindow.from_batch` sped up by **`90.30x`** (`128.58 ms -> 1.42 ms`) — **`9x–38x` beyond the hardware compute ratio** — and beat bare-metal `v3` `RTX A6000` (`45.95 ms -> 16.08 ms`, **`2.86x` faster**).
- **Tail-latency outlier profile**: All `8` slowest invoices in `v5` (`3.96 s` to `5.24 s`, led by 3-page scanned `c69f742d79724962b0287dfb` at `5,239.4 ms` with `2,115` words and `9` windows) are multi-page scanned PDFs where `300 DPI` default `PaddleOCRDetector.detect_rendered` accounted for `79%–89%` (`3.13 s` to `4.64 s`) of total time.

---

### 5. End-to-End Parity and Prediction Quality Audit (`n = 1,000` Invoices)

1. **Mathematical Parity Proof of Bulk Viterbi and `FieldWindow` Transfers on Real Production Data (`351 / 352 = 99.72%` Digital, `5 / 5 = 100.0%` Hybrid)**:
   - Across all `352` non-faux-bold born-digital (`pymupdf`) PDFs and all `5` `hybrid` PDFs (`357` documents), **`356 / 357` (`99.72%`) produced 100% identical discrete predictions** (every body field string, line-item count, line-item `[x0, y0, x1, y1]` bounding box, and line-item `description` / `quantity` / `unit_price` / `total_price` value matched `v4` exactly). On the single differing non-faux-bold document (`4a0644409e62470482b4e30c`, identical across all `9` body fields and all `19` item rows/boxes), one borderline `'0.00'` cell on `item[6]` crossed `min_selection_confidence = 0.25` due to cross-GPU FP16 TensorCore rounding.
2. **Faux-Bold Digital Word Deduplication (`25` Born-Digital PDFs, `2,178` Overdrawn Words Removed)**:
   - `PdfDigitalTextExtractor._deduplicate_words` collapsed **`2,178` duplicate overdrawn tokens** across all `25` affected born-digital PDFs, recovering header party spans and totals that `v4` missed:
     - `01cfa3666a4b434eb246a939` (`548 -> 383` words): recovered `seller_name = "PORTLAND RADIO GROUP"` (was `null`), `seller_address = "PORTLAND RADIO GROUP 420 WESTERN AVENUE SOUTH PORTLAND, ME 04106"` (was `null`), and exact gross `subtotal.total = "2200.00"` matching the sum of all `7` extracted line items (`4 × 375.00 + 90.00 + 110.00 + 500.00 = 2,200.00`, vs. net `"1870.00"` in `v4`); `client_address` shortened from 4 lines to `"KATZ MEDIA GROUP"` (same on sibling broadcast template `ca59a8b1ab014470b3ffcae0`).
     - `31217f586fb5475aa04237df` (`435 -> 261` words): recovered `seller_name = "EAGLE RADIO - HAYS"` and 4-line `seller_address = "EAGLE RADIO - HAYS\n2300 HALL STREET\n785.301.2211\nHAYS, KS 67601"` (both `null` in `v4`).
     - `66dbb2eaae7e40fa8539cf1a` (`289 -> 205` words) and `823526622896429783c24fe0` (`277 -> 197` words): repaired stuttered `'Porcaro Porcaro Communications Communications'` to `'Porcaro Communications'` and recovered previously `null` `invoice_date` values (`"2020-07-15"` and `"2020-09-09"`).
     - `6e2540600f7c4339b65ba046` (`518 -> 350` words): recovered `seller_name = "NRG Media, LLC"` (was `null`).
3. **Corpus-Wide Extraction Counts (`v3 -> v4 -> v5`, `n = 1,000`)**:
   - **Zero empty monetary strings (`0` across all `1,000` documents)** and **`0` `PaddleWordSplitter` thousands-comma splits** (`3` space-printed OCR line pairs across `623` cached PDFs, `-99.90%` vs. `2,913` in `v3`).
   - Non-null body and item field counts across all `1,000` invoices (`v4 -> v5`): `invoice.invoice_date` `900 -> 902`, `subtotal.total` `882 -> 881`, `invoice.client_name` `889 -> 889`, `invoice.seller_name` `818 -> 822` (**`+4`**), `invoice.client_address` `776 -> 776`, `invoice.seller_address` `771 -> 775` (**`+4`**), `invoice.invoice_number` `734 -> 734`, `subtotal.currency` `735 -> 734`, `subtotal.tax` `93 -> 93`, `payment_instructions.account_number` `11 -> 11`; line-item rows `6,087 -> 6,087` (`items.total_price` `4,316 -> 4,319`, `items.description` `4,218 -> 4,218`, `items.unit_price` `3,248 -> 3,251`, `items.quantity` `3,155 -> 3,154`).
   - On the `618` scanned (`paddleocr`) documents, normalized field agreement with `v4` was `99.51%–100.00%` (`mean_anls = 0.9969–1.0000`, `0` documents with `> 50%` word-count drop) because both runs executed `300 DPI` default server `PaddleOCR`.

---

### 6. Root Cause of the `.env` `OcrProfile` Shadowing Defect and Sufficiency Assessment

#### Why `PADDLEOCR_PROFILE=mobile_fast` Resolved to `300 DPI` Default Server OCR

1. `.env.sample` (`lines 84–103`) defines uncommented default entries for all five profile-managed settings: `PADDLEOCR_USE_TEXTLINE_ORIENTATION=true`, `PADDLEOCR_DET_MODEL_NAME=`, `PADDLEOCR_REC_MODEL_NAME=`, `PADDLEOCR_ENABLE_HPI=false`, and `INFERENCE_RENDER_DPI=300`.
2. When an operator copies `.env.sample` to `.env` (for ClearML credentials) and runs `PADDLEOCR_PROFILE=mobile_fast ./infra/scripts/layoutlm/predict.sh --docile-test`, `predict.sh` passes `--ocr-profile mobile_fast` under `uv run --env-file .env`, which injects `.env` into `os.environ` alongside `Settings(env_file=".env")`.
3. In `commands/cli.py` (`lines 857–893`), `_resolve_paddleocr_config` preserves every key in `settings.PADDLEOCR.model_fields_set` over `profile`, and `_resolve_render_dpi` only returns `200` when `"RENDER_DPI" not in settings.INFERENCE.model_fields_set`. Because `.env` populated `model_fields_set` for all five keys while `--ocr-profile` used `default=settings.PADDLEOCR.PROFILE` instead of a `None` CLI sentinel, **`.env` silently overrode `--ocr-profile mobile_fast` (and `server_fast`) in `predict layoutlm`, `predict mt5`, and `models download-paddleocr`**.

#### Is a Further Improvement Plan Required?

- **For model weights and GPU/CPU tensor pipeline performance: No.** Both `LayoutLMv3` tracks remain frozen (`1 / 1` tuning budget used), and `v5` already surpasses every latency SLA (`240.6 ms` digital mean / `165.6 ms` `p50`; `1,027.5 ms` scanned mean / `811.3 ms` `p50`; `~437.3 ms` blended `75%` digital / `25%` scanned mean = **`~137` invoices/min/GPU**).
- **For fixing the shipped `--ocr-profile` / `PADDLEOCR_PROFILE` feature and closing the unmeasured `--docile-val` fast-OCR gate: Yes — a compact, 1-phase bug-fix plan is required.** `PaddleOCRDetector.detect_rendered` still represents **`65.97%` of total `v5` runtime (`75.49%` of scanned runtime; up to `4.64 s` on multi-page scans)** because `server_fast` (`USE_TEXTLINE_ORIENTATION=false`, `ENABLE_HPI=true`) and `mobile_fast` (`200 DPI` + `PP-OCRv5_mobile` + HPI) are currently unreachable whenever `.env` exists. See the surgical 1-phase fix plan in [layoutlm-paddleocr-inference-v6.md](../plans/layoutlm-paddleocr-inference-v6.md).
