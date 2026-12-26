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
NUM_BEAMS="${NUM_BEAMS:-1}"
CONSTRAIN_DECODING="${CONSTRAIN_DECODING:-false}"
mkdir -p "${OUTPUT_DIR}" "$(dirname "${CHECKPOINT_PATH}")"

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    uv run --env-file .env python -m commands.cli models download \
        --name "${MODEL_NAME:-mt5-body-best}" \
        --destination-path "$(dirname "${CHECKPOINT_PATH}")"
fi

ARGS=()
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
    ARGS+=(--validation-only)
fi
if [[ "${PUBLISH_CLEARML}" == "1" ]]; then
    ARGS+=(--publish-clearml)
fi
case "${CONSTRAIN_DECODING}" in
    true|1|yes) ARGS+=(--constrain-decoding) ;;
    *) ARGS+=(--no-constrain-decoding) ;;
esac

uv run --env-file .env python -m commands.cli evaluate mt5 \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${DIAGNOSTIC_DIR}" \
    --device "${DEVICE}" \
    --num-beams "${NUM_BEAMS}" \
    "${ARGS[@]}" \
    2>&1 | tee "${OUTPUT_DIR}/../evaluate.log"
