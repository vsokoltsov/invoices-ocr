#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

TARGET="${1:-${PDF:-}}"
if [[ -z "${TARGET}" ]]; then
    echo "Usage: predict.sh <pdf-or-directory>" >&2
    exit 2
fi

CLI=(uv run --env-file .env python -m commands.cli predict mt5)
if [[ -d "${TARGET}" ]]; then
    CLI+=(--pdf-dir "${TARGET}")
else
    CLI+=(--pdf "${TARGET}")
fi
if [[ -n "${MODEL_NAME:-}" ]]; then
    CLI+=(--model-name "${MODEL_NAME}")
fi
if [[ -n "${MODEL_DIR:-}" ]]; then
    CLI+=(--checkpoint-dir "${MODEL_DIR}")
fi
if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
    CLI+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [[ -n "${OUTPUT:-}" ]]; then
    CLI+=(--output "${OUTPUT}")
fi
if [[ -n "${OUTPUT_DIR:-}" ]]; then
    CLI+=(--output-dir "${OUTPUT_DIR}")
fi
if [[ -n "${TRACE_OUTPUT:-}" ]]; then
    CLI+=(--trace-output "${TRACE_OUTPUT}")
fi
if [[ -n "${TRACE_DIR:-}" ]]; then
    CLI+=(--trace-dir "${TRACE_DIR}")
fi
if [[ -n "${BENCHMARK_OUTPUT:-}" ]]; then
    CLI+=(--benchmark-output "${BENCHMARK_OUTPUT}")
fi
if [[ -n "${DOCILE_RAW:-}" ]]; then
    CLI+=(--docile-raw "${DOCILE_RAW}")
fi
if [[ -n "${NUM_BEAMS:-}" ]]; then
    CLI+=(--num-beams "${NUM_BEAMS}")
fi
if [[ -n "${DEVICE:-}" ]]; then
    CLI+=(--device "${DEVICE}")
fi
if [[ -n "${INFERENCE_PDF_TEXT_MODE:-}" ]]; then
    CLI+=(--pdf-text-mode "${INFERENCE_PDF_TEXT_MODE}")
fi
if [[ -n "${INFERENCE_DIGITAL_RENDER_DPI:-}" ]]; then
    CLI+=(--digital-render-dpi "${INFERENCE_DIGITAL_RENDER_DPI}")
fi
if [[ -n "${INFERENCE_DIGITAL_MIN_WORDS:-}" ]]; then
    CLI+=(--digital-min-words "${INFERENCE_DIGITAL_MIN_WORDS}")
fi
if [[ -n "${PADDLEOCR_USE_TEXTLINE_ORIENTATION:-}" ]]; then
    case "${PADDLEOCR_USE_TEXTLINE_ORIENTATION}" in
        true|TRUE|True|1|yes|YES)
            CLI+=(--ocr-textline-orientation) ;;
        false|FALSE|False|0|no|NO)
            CLI+=(--no-ocr-textline-orientation) ;;
    esac
fi
if [[ -n "${PADDLEOCR_DET_MODEL_NAME:-}" ]]; then
    CLI+=(--ocr-det-model-name "${PADDLEOCR_DET_MODEL_NAME}")
fi
if [[ -n "${PADDLEOCR_REC_MODEL_NAME:-}" ]]; then
    CLI+=(--ocr-rec-model-name "${PADDLEOCR_REC_MODEL_NAME}")
fi
if [[ -n "${PADDLEOCR_REC_BATCH_SIZE:-}" ]]; then
    CLI+=(--ocr-rec-batch-size "${PADDLEOCR_REC_BATCH_SIZE}")
fi
if [[ -n "${PADDLEOCR_DET_LIMIT_SIDE_LEN:-}" ]]; then
    CLI+=(--ocr-det-limit-side-len "${PADDLEOCR_DET_LIMIT_SIDE_LEN}")
fi
if [[ -n "${PADDLEOCR_PRECISION:-}" ]]; then
    CLI+=(--ocr-precision "${PADDLEOCR_PRECISION}")
fi
if [[ -n "${PADDLEOCR_ENABLE_HPI:-}" ]]; then
    case "${PADDLEOCR_ENABLE_HPI}" in
        true|TRUE|True|1|yes|YES) CLI+=(--ocr-enable-hpi) ;;
        false|FALSE|False|0|no|NO) CLI+=(--no-ocr-enable-hpi) ;;
    esac
fi
if [[ -n "${CACHE_IMAGES:-}" ]]; then
    case "${CACHE_IMAGES}" in
        true|1|yes) CLI+=(--cache-images) ;;
        *) CLI+=(--no-cache-images) ;;
    esac
fi
if [[ -n "${WARMUP_OCR:-}" ]]; then
    case "${WARMUP_OCR}" in
        true|1|yes) CLI+=(--warmup-ocr) ;;
        *) CLI+=(--no-warmup-ocr) ;;
    esac
fi
if [[ -n "${CONSTRAIN_DECODING:-}" ]]; then
    case "${CONSTRAIN_DECODING}" in
        true|1|yes) CLI+=(--constrain-decoding) ;;
        *) CLI+=(--no-constrain-decoding) ;;
    esac
fi
if [[ "${REFRESH_MODEL:-0}" == "1" ]]; then
    CLI+=(--refresh-model)
fi
if [[ "${REFRESH_OCR:-0}" == "1" ]]; then
    CLI+=(--refresh-ocr)
fi

"${CLI[@]}"
