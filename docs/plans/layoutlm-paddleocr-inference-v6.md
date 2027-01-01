# Shared PaddleOCR Profile Precedence Fix v6 — Eliminate `.env` Shadowing of `--ocr-profile` / `PADDLEOCR_PROFILE` and Close the `--docile-val` Scanned-OCR Gate

## 1. Evidence

- **Evaluated `v5` benchmark report, handoff, and raw artifacts (`n = 1,000` official DocILE `test` PDFs, `1,321` pages)**:
  - Diagnostic report: [layoutlmv3-inference-benchmark_2027-01-01.md](../reports/layoutlmv3-inference-benchmark_2027-01-01.md).
  - Structured handoff: [analysis_handoff.json](../reports/assets/layoutlmv3-inference-benchmark_2027-01-01/analysis_handoff.json).
  - Raw timing export: [timings.jsonl](../../data/interim/layoutlm-v5.KE2rKE/timings.jsonl) (`727.10 s = 12.12 min` total wall time, `3.10x` faster than `v4` `37.54 min` and `6.50x` faster than `v2` `78.79 min`; `mean = 727.10 ms`, `p50 = 600.86 ms`, `p95 = 1,800.80 ms`; `pymupdf` `n = 377` at **`240.56 ms` mean / `165.64 ms` `p50`**; `hybrid` `n = 5` at **`279.61 ms` mean**; `paddleocr` `n = 618` at **`1,027.53 ms` mean / `811.34 ms` `p50`**; `GroupedBIOCRF.decode + FieldWindow.from_batch` reduced **`27.64x` from `444.49 ms` to `16.08 ms`**; `2,178` faux-bold duplicate words removed across `25` digital PDFs; `0` empty monetary strings).
- **Track freeze status and unknown gates**:
  - Frozen checkpoints: `LayoutLMv3 — Invoice Body` (`v6`, [layoutlmv3-base_2026-12-15.md](../reports/layoutlmv3-base_2026-12-15.md), `0afb051abf774642aa58b2d5f2e9f208`) and `LayoutLMv3 — Line Items` (`v5`, [layoutlmv3-base_2026-12-22.md](../reports/layoutlmv3-base_2026-12-22.md), `d61719eb688e478d85e0d57a5538484c`). Both `LayoutLMv3` tracks have used `1 / 1` of `max_tuning_iterations_after_plateau <= 1` and remain **frozen** for model training (`0` weight updates).
  - Cross-track gate `test_entity_f1 - bert_items_test_entity_f1 >= 0.05` and the `--docile-val` `server_fast` vs. `mobile_fast` scanned-OCR comparison gate (`<= 0.5 pp` companion loss) remain **`UNMEASURED`**.
- **Proven configuration defect requiring this 1-phase fix**:
  1. **`.env` silently neutralizes `--ocr-profile` / `PADDLEOCR_PROFILE` across `predict layoutlm`, `predict mt5`, and `models download-paddleocr`**:
     - Cryptographic cache hash `837a04c3e0d5` in `data/interim/layoutlm-v5.KE2rKE/cache/*/dpi_300/ocr_dpi300_837a04c3e0d5.json` (`509` 1-page scanned PDFs) and `"render_dpi": 300` in `predictions/*.json` match `{"PROFILE":"mobile_fast","USE_TEXTLINE_ORIENTATION":true,"DET_MODEL_NAME":"","REC_MODEL_NAME":"","ENABLE_HPI":false}` at `RENDER_DPI = 300`.
     - Root cause: `.env.sample` (`lines 84–103`) contains uncommented `PADDLEOCR_USE_TEXTLINE_ORIENTATION=true`, `PADDLEOCR_DET_MODEL_NAME=`, `PADDLEOCR_REC_MODEL_NAME=`, `PADDLEOCR_ENABLE_HPI=false`, and `INFERENCE_RENDER_DPI=300`. When `.env` exists, `infra/scripts/layoutlm/predict.sh` and `infra/scripts/mt5/predict.sh` invoke `uv run --env-file .env`, which exports all `.env` keys into `os.environ` in addition to `Settings(env_file=".env")`. In `commands/cli.py` (`lines 857–893`), `_resolve_paddleocr_config` and `_resolve_render_dpi` treat every key in `settings.PADDLEOCR.model_fields_set` and `settings.INFERENCE.model_fields_set` as higher-priority than `--ocr-profile`, silently discarding all five `mobile_fast` / `server_fast` settings.
     - Consequently, `PaddleOCRDetector.detect_rendered` in `v5` still ran `300 DPI` server OCR with per-line orientation enabled and HPI disabled, accounting for **`65.97%` (`479.66 ms` overall; `775.63 ms` scanned mean; up to `4.64 s` on multi-page scanned PDFs)** of all remaining `v5` runtime.

## 2. Invariants

- **Deterministic configuration precedence (`explicit CLI flag / caller shell env` > `explicit --ocr-profile / PADDLEOCR_PROFILE` > `.env` defaults > built-in `OcrProfile.DEFAULT`)**:
  - When `--ocr-profile` is omitted and `PADDLEOCR_PROFILE` is unset or `"default"`, `OcrProfile.DEFAULT` (`RENDER_DPI = 300`, `USE_TEXTLINE_ORIENTATION = True`, `DET_MODEL_NAME = ""`, `REC_MODEL_NAME = ""`, `ENABLE_HPI = False`) and any `.env` settings apply unchanged.
  - When `--ocr-profile` is explicitly passed on the CLI (including via `PADDLEOCR_PROFILE` in `predict.sh`), the selected profile sets all five profile-managed fields (`RENDER_DPI`, `USE_TEXTLINE_ORIENTATION`, `DET_MODEL_NAME`, `REC_MODEL_NAME`, `ENABLE_HPI`) regardless of values in `.env`, while explicit per-field CLI flags (`--render-dpi`, `--ocr-textline-orientation` / `--no-ocr-textline-orientation`, `--ocr-det-model-name`, `--ocr-rec-model-name`, `--ocr-enable-hpi` / `--no-ocr-enable-hpi`) always override the profile.
  - When `--ocr-profile` is not passed on the CLI (`args.ocr_profile is None`) and `PADDLEOCR_PROFILE` is set in `os.environ` or `.env` to `server_fast` or `mobile_fast`, `.env` file entries for the five profile-managed fields do not override the profile unless explicitly exported in the caller's process `os.environ` (before `--env-file .env`).
- **Frozen models, contracts, and validation guardrails**:
  - Zero edits to `LayoutLMv3` or `mT5` weights, `GroupedBIOCRF`, `FieldWindow`, `PdfDigitalTextExtractor`, `PdfPageCache`, or prediction contracts (`layoutlm-inference-v2`, `mt5-inference-v2`); `reference_leakage_in_inference == 0`.
  - Promoting `mobile_fast` (`200 DPI` + `PP-OCRv5_mobile` + HPI) over `server_fast` (`300 DPI` server models without textline orientation + HPI) for scanned production traffic remains gated on `--docile-val` (`DatasetsSplit.val`, `n = 518` internal validation PDFs, zero `DatasetsSplit.test` leakage), requiring scanned `PaddleOCRDetector` latency improvement `>= 1.5x` over `v5`'s `775.6 ms` `300 DPI` baseline (or `>= 2.0x` over `v4`) and `<= 0.5 pp` companion loss on `LayoutLM` validation extraction quality (`server_fast` is deployed if `mobile_fast` exceeds `0.5 pp` loss).
- **Protected files**:
  - Zero edits under `.agents/`; zero `BERT` edits.

## 3. Implementation

### Phase 1 — Fix `OcrProfile` vs. `.env` Precedence Across CLI, Shell Wrappers, and `.env.sample`

- [ ] **1.1 Fix profile resolution precedence in `commands/cli.py`, prevent `uv run --env-file .env` from shadowing unset caller profile variables in `infra/scripts/layoutlm/predict.sh` and `infra/scripts/mt5/predict.sh`, and comment out profile-managed overrides in `.env.sample`.** In `commands/cli.py`: (a) change `--ocr-profile` `default` on `predict layoutlm`, `predict mt5`, and `models download-paddleocr` from `settings.PADDLEOCR.PROFILE` to `None`, resolving `explicit_profile = args.ocr_profile is not None` and `profile = args.ocr_profile or settings.PADDLEOCR.PROFILE`; (b) update `_resolve_render_dpi(settings: Settings, profile: OcrProfile, render_dpi: int | None, *, explicit_profile: bool = False) -> int` so `render_dpi` wins when not `None`, else when `profile == OcrProfile.MOBILE_FAST` and (`explicit_profile` or `"RENDER_DPI" not in InferenceConfig(_env_file=None).model_fields_set`), return `200`, else `settings.INFERENCE.RENDER_DPI`; and (c) update `_resolve_paddleocr_config(settings: Settings, *, profile: OcrProfile, overrides: dict[str, object], device: LayoutLMDevice | None, ocr_device: LayoutLMDevice | None, explicit_profile: bool = False) -> PaddleOCRConfig` so keys in `_OCR_PROFILE_FIELDS` are retained from `settings.PADDLEOCR` **only** when `profile == OcrProfile.DEFAULT` (and not `explicit_profile`) or when `not explicit_profile` and the key is present in `PaddleOCRConfig(_env_file=None).model_fields_set` (real process `os.environ`), after which `PaddleOCRConfig(_env_file=None, **values)` applies `profile` defaults and explicit non-`None` CLI `overrides`. In `infra/scripts/layoutlm/predict.sh` and `infra/scripts/mt5/predict.sh` (keeping all lines `<= 80` characters), if `PADDLEOCR_PROFILE` is unset in the caller's shell before `uv run --env-file .env` and `.env` sets a non-default `PADDLEOCR_PROFILE` while leaving individual `PADDLEOCR_*` / `INFERENCE_RENDER_DPI` unset in the caller's shell, ensure `--env-file .env` does not falsely elevate `.env` `default`-profile lines over `--ocr-profile` (and when `PADDLEOCR_PROFILE` is set in the caller's shell, `--ocr-profile "${PADDLEOCR_PROFILE}"` already sets `explicit_profile=True`). In `.env.sample`, keep `PADDLEOCR_PROFILE=default` and comment out `# PADDLEOCR_USE_TEXTLINE_ORIENTATION=true`, `# PADDLEOCR_DET_MODEL_NAME=`, `# PADDLEOCR_REC_MODEL_NAME=`, `# PADDLEOCR_ENABLE_HPI=false`, and `# INFERENCE_RENDER_DPI=300` with a one-line note that uncommenting overrides `PADDLEOCR_PROFILE`.
- [ ] **1.2 Phase 1 tests.** Extend `tests/commands/test_predict_layoutlm_cli.py`, `tests/commands/test_predict_items_script.py`, `tests/commands/test_mt5_cli.py`, and `tests/commands/test_mt5_scripts.py` verifying: (a) when a `.env` file copied directly from the legacy uncommented `.env.sample` (`INFERENCE_RENDER_DPI=300`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION=true`, `PADDLEOCR_DET_MODEL_NAME=`, `PADDLEOCR_REC_MODEL_NAME=`, `PADDLEOCR_ENABLE_HPI=false`) is loaded into `Settings(_env_file=env_path)` **and** even when those `.env` values are present in `os.environ` alongside `--ocr-profile mobile_fast` (simulating `uv run --env-file .env` in `predict.sh`), `predict layoutlm`, `predict mt5`, and `models download-paddleocr` resolve `RENDER_DPI == 200`, `PROFILE == OcrProfile.MOBILE_FAST`, `USE_TEXTLINE_ORIENTATION is False`, `ENABLE_HPI is True`, `DET_MODEL_NAME == "PP-OCRv5_mobile_det"`, and `REC_MODEL_NAME == "PP-OCRv5_mobile_rec"` (and `RENDER_DPI == 300`, `USE_TEXTLINE_ORIENTATION is False`, `ENABLE_HPI is True`, `DET_MODEL_NAME == ""`, `REC_MODEL_NAME == ""` for `--ocr-profile server_fast`); (b) explicit CLI flags (`--render-dpi 320`, `--no-ocr-enable-hpi`, `--ocr-textline-orientation`, `--ocr-det-model-name`, `--ocr-rec-model-name`) and caller shell variables (`INFERENCE_RENDER_DPI=320 PADDLEOCR_ENABLE_HPI=false ./infra/scripts/layoutlm/predict.sh ...`) still override `--ocr-profile mobile_fast`; and (c) `.env.sample` parses cleanly into `Settings(_env_file=".env.sample")` and all shell scripts pass `bash -n` with every line `<= 80` characters.

## 4. Verification

Run these deterministic checks in the repository workspace:

- `rtk uv run pytest tests/commands/test_predict_layoutlm_cli.py tests/commands/test_predict_items_script.py tests/commands/test_mt5_cli.py tests/commands/test_mt5_scripts.py tests/detection/paddleocr/test_engine_cache.py`
- `rtk bash -n infra/scripts/layoutlm/predict.sh infra/scripts/layoutlm/predict_items.sh infra/scripts/mt5/predict.sh infra/scripts/mt5/evaluate_body.sh`
- `rtk uv run ruff check app commands tests`
- `rtk uv run ruff format --check app commands tests`
- `rtk uv run ty check`
- `rtk uv run pytest`

## 5. Operator runbook

GPU runtime validation and benchmark execution are excluded from `$implement-plan` and run afterward only if further scanned-OCR latency reduction below `v5`'s `1,027.5 ms` scanned mean (`775.6 ms` OCR) is desired:

1. **Run the `--docile-val` validation comparison between `PADDLEOCR_PROFILE=server_fast` and `PADDLEOCR_PROFILE=mobile_fast` (`n = 518` internal validation PDFs, zero `test` leakage)**:
   ```bash
   val_srv=$(mktemp -d data/interim/layoutlm-val-srv.XXXXXX)
   PADDLEOCR_PROFILE=server_fast DEVICE=cuda \
     INFERENCE_WARMUP_OCR=true INFERENCE_CACHE_IMAGES=false \
     INFERENCE_CACHE_DIR="$val_srv/cache" \
     OUTPUT_DIR="$val_srv/predictions" \
     BENCHMARK_OUTPUT="$val_srv/timings.jsonl" \
     ./infra/scripts/layoutlm/predict.sh --docile-val

   val_mob=$(mktemp -d data/interim/layoutlm-val-mob.XXXXXX)
   PADDLEOCR_PROFILE=mobile_fast DEVICE=cuda \
     INFERENCE_WARMUP_OCR=true INFERENCE_CACHE_IMAGES=false \
     INFERENCE_CACHE_DIR="$val_mob/cache" \
     OUTPUT_DIR="$val_mob/predictions" \
     BENCHMARK_OUTPUT="$val_mob/timings.jsonl" \
     ./infra/scripts/layoutlm/predict.sh --docile-val
   ```
   Verify that `"$val_mob/cache"` creates `dpi_200/ocr_dpi200_*.json` (not `dpi_300`), and select `mobile_fast` only if validation companion loss vs. `server_fast` stays `<= 0.5 pp`.

2. **Optional `1,000`-PDF `--docile-test` confirmation benchmark with the winning validated profile**:
   ```bash
   run=$(mktemp -d data/interim/layoutlm-v6.XXXXXX)
   PADDLEOCR_PROFILE=mobile_fast DEVICE=cuda \
     INFERENCE_WARMUP_OCR=true INFERENCE_CACHE_IMAGES=false \
     INFERENCE_CACHE_DIR="$run/cache" \
     OUTPUT_DIR="$run/predictions" \
     BENCHMARK_OUTPUT="$run/timings.jsonl" \
     ./infra/scripts/layoutlm/predict.sh --docile-test
   ```
