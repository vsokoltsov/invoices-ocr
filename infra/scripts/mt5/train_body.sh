#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

DEFAULT_RAW_ID="1b154ac732494dd580f0b3544b7ea5aa"
CLEARML_DATASET_ID="${CLEARML_DATASET_ID:-${DEFAULT_RAW_ID}}"
RAW_DIR="${RAW_DIR:-./data/raw/docile-clearml}"
RAW_PARQUET="${RAW_PARQUET:-${RAW_DIR}/raw.parquet}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-mt5-body.parquet}"
RUN_DIR="${RUN_DIR:-./runs/mt5_body_$(date +%Y%m%d_%H%M%S)}"
VALIDATION_ONLY="${VALIDATION_ONLY:-1}"
EXECUTION_MODE="${EXECUTION_MODE:-direct}"
SPATIAL_MODE="${SPATIAL_MODE:-none}"
MULTI_PAGE_MODE="${MULTI_PAGE_MODE:-head_tail}"
PRECISION="${PRECISION:-auto}"
DEVICE="${DEVICE:-auto}"
MIN_WORD_COVERAGE="${MIN_WORD_COVERAGE:-0.5}"
MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-1024}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-256}"
NUM_BEAMS="${NUM_BEAMS:-1}"
CONSTRAIN_DECODING="${CONSTRAIN_DECODING:-false}"
mkdir -p "${RUN_DIR}" ./data/raw ./data/interim

if [[ ! -f "${DATASET_PATH}" ]]; then
    if [[ ! -f "${RAW_PARQUET}" &&
          "${RAW_PARQUET}" == "${RAW_DIR}/raw.parquet" ]]; then
        uv run --env-file .env python -m commands.cli \
            datasets download clearml --dataset-id "${CLEARML_DATASET_ID}" \
            --destination-path "${RAW_DIR}"
    fi
    if [[ ! -f "${RAW_PARQUET}" ]]; then
        printf 'Raw DocILE Parquet not found: %s\n' "${RAW_PARQUET}" >&2
        echo 'Set RAW_PARQUET to a local file or set RAW_DIR for download.' >&2
        exit 1
    fi
    uv run --env-file .env python -m commands.cli preprocess mt5 \
        --source-path "${RAW_PARQUET}" \
        --output-path "${DATASET_PATH}" \
        --use-snapped-boxes \
        --xy-cut \
        --min-word-coverage "${MIN_WORD_COVERAGE}"
fi

if [[ "${EXECUTION_MODE}" == "pipeline" ]]; then
    COMMAND=(
        pipeline mt5
        --project "${CLEARML_PROJECT:-ocr}"
        --execution "${CLEARML_EXECUTION:-local}"
        --queue "${CLEARML_QUEUE:-default}"
    )
else
    COMMAND=(train mt5)
    if [[ "${VALIDATION_ONLY}" == "1" ]]; then
        COMMAND+=(--validation-only)
    fi
fi

case "${CONSTRAIN_DECODING}" in
    true|1|yes) CONSTRAIN_ARGS=(--constrain-decoding) ;;
    *) CONSTRAIN_ARGS=(--no-constrain-decoding) ;;
esac

uv run --env-file .env python -m commands.cli "${COMMAND[@]}" \
    --dataset-path "${DATASET_PATH}" \
    --model-name "${MODEL_NAME:-google/mt5-base}" \
    --output-dir "${RUN_DIR}/output" \
    --checkpoint-path "${RUN_DIR}/output/best.pt" \
    --diagnostic-dir "${RUN_DIR}/diagnostics" \
    --spatial-mode "${SPATIAL_MODE}" \
    --multi-page-mode "${MULTI_PAGE_MODE}" \
    --precision "${PRECISION}" \
    --device "${DEVICE}" \
    --num-beams "${NUM_BEAMS}" \
    "${CONSTRAIN_ARGS[@]}" \
    --max-source-length "${MAX_SOURCE_LENGTH}" \
    --max-target-length "${MAX_TARGET_LENGTH}" \
    --min-word-coverage "${MIN_WORD_COVERAGE}" \
    --random-seed 42 \
    2>&1 | tee "${RUN_DIR}/train.log"
