#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-./runs/mt5_body_selected}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-mt5-body.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/output}"
DIAGNOSTIC_DIR="${DIAGNOSTIC_DIR:-${RUN_DIR}/diagnostics}"
VALIDATION_ONLY="${VALIDATION_ONLY:-0}"
PUBLISH_CLEARML="${PUBLISH_CLEARML:-0}"
DEVICE="${DEVICE:-auto}"
PRECISION="${PRECISION:-auto}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
COMPARE_VALIDATION="${COMPARE_VALIDATION:-}"
COMPARISON_OUTPUT="${COMPARISON_OUTPUT:-}"
NUM_BEAMS="${NUM_BEAMS:-}"
CONSTRAIN_DECODING="${CONSTRAIN_DECODING:-}"
MODEL_NAME="${MODEL_NAME:-}"
CLEARML_DATASET_ID="${CLEARML_DATASET_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
RAW_DIR="${RAW_DIR:-./data/raw/docile-clearml}"
RAW_PARQUET="${RAW_PARQUET:-${RAW_DIR}/raw.parquet}"
MIN_WORD_COVERAGE="${MIN_WORD_COVERAGE:-0.5}"

cli=(uv run)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    if [[ -z "${MODEL_NAME}" ]]; then
        printf 'mT5 checkpoint not found: %s\n' "${CHECKPOINT_PATH}" >&2
        echo 'Set CHECKPOINT_PATH or MODEL_NAME for download.' >&2
        exit 1
    fi
    "${cli[@]}" python -m commands.cli models download \
        --name "${MODEL_NAME}" \
        --destination-path "$(dirname "${CHECKPOINT_PATH}")" >&2
fi

if [[ ! -f "${DATASET_PATH}" ]]; then
    if [[ ! -f "${RAW_PARQUET}" ]]; then
        "${cli[@]}" python -m commands.cli datasets download clearml \
            --dataset-id "${CLEARML_DATASET_ID}" \
            --destination-path "${RAW_DIR}" >&2
    fi
    if [[ ! -f "${RAW_PARQUET}" ]]; then
        printf 'Raw DocILE Parquet not found: %s\n' "${RAW_PARQUET}" >&2
        exit 1
    fi
    "${cli[@]}" python -m commands.cli preprocess mt5 \
        --source-path "${RAW_PARQUET}" \
        --output-path "${DATASET_PATH}" \
        --use-snapped-boxes \
        --xy-cut \
        --min-word-coverage "${MIN_WORD_COVERAGE}" >&2
fi

mkdir -p "${OUTPUT_DIR}"

ARGS=()
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
    ARGS+=(--validation-only)
fi
if [[ "${PUBLISH_CLEARML}" == "1" ]]; then
    ARGS+=(--publish-clearml)
fi
if [[ -n "${COMPARE_VALIDATION}" ]]; then
    ARGS+=(--compare-validation "${COMPARE_VALIDATION}")
fi
if [[ -n "${COMPARISON_OUTPUT}" ]]; then
    ARGS+=(--comparison-output "${COMPARISON_OUTPUT}")
fi
if [[ -n "${NUM_BEAMS}" ]]; then
    ARGS+=(--num-beams "${NUM_BEAMS}")
fi
case "${CONSTRAIN_DECODING}" in
    true|1|yes) ARGS+=(--constrain-decoding) ;;
    "") ;;
    *) ARGS+=(--no-constrain-decoding) ;;
esac

"${cli[@]}" python -m commands.cli evaluate mt5 \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${DIAGNOSTIC_DIR}" \
    --device "${DEVICE}" \
    --precision "${PRECISION}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    "${ARGS[@]}" \
    2>&1 | tee "${OUTPUT_DIR}/../evaluate.log"
