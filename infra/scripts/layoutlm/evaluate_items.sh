#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RUN_NAME="${RUN_NAME:-layoutlm_items_v1}"
RUN_DIR="${RUN_DIR:-./data/interim/${RUN_NAME}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-layoutlm-items-v1.parquet}"
IMAGES_PATH="${IMAGES_PATH:-./data/docile-images-bundle/images}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/replay/output}"
DEVICE="${DEVICE:-cuda}"
PUBLISH_ARGS=()
if [[ "${PUBLISH_CLEARML:-0}" == "1" ]]; then
    PUBLISH_ARGS=(--publish-clearml)
fi

uv run --env-file .env python -m commands.cli evaluate layoutlm \
    --line-items-only \
    --use-official-split \
    --window-stride 128 \
    --max-length-tokens 512 \
    --min-word-coverage 0.5 \
    --random-seed 42 \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --images-path "${IMAGES_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${OUTPUT_DIR}/../diagnostics" \
    --max-visualizations 16 \
    --model-debug-dir "${OUTPUT_DIR}/../model_debug" \
    --debug-max-samples 8 \
    --captum-steps 16 \
    --calibrate-validation \
    --batch-size 16 \
    --dataloader-num-workers 4 \
    --device "${DEVICE}" \
    "${PUBLISH_ARGS[@]}"
