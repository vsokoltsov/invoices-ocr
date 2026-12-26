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
