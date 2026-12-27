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
if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    printf 'mT5 checkpoint not found: %s\n' "${CHECKPOINT_PATH}" >&2
    echo 'Set CHECKPOINT_PATH to the local validation checkpoint.' >&2
    exit 1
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

uv run --env-file .env python -m commands.cli evaluate mt5 \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${DIAGNOSTIC_DIR}" \
    --device "${DEVICE}" \
    --precision "${PRECISION}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    "${ARGS[@]}" \
    2>&1 | tee "${OUTPUT_DIR}/../evaluate.log"
