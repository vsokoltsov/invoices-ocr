#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-./data/interim/layoutlm_items_v1}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-layoutlm-items-v1.parquet}"
IMAGES_PATH="${IMAGES_PATH:-./data/docile-images-bundle/images}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/items-v2-replay/output}"
DEVICE="${DEVICE:-cuda}"

uv run --env-file .env python -m commands.cli evaluate layoutlm \
    --line-items-only \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --images-path "${IMAGES_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${OUTPUT_DIR}/../diagnostics" \
    --max-visualizations 16 \
    --calibrate-validation \
    --batch-size 16 \
    --dataloader-num-workers 4 \
    --device "${DEVICE}"
