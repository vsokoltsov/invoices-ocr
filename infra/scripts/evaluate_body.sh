#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-./data/interim/layoutlm_grouped_v6_20261215_105556}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-layoutlm-grouped-v4.parquet}"
IMAGES_PATH="${IMAGES_PATH:-./data/docile-images-bundle/images}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/body-polish/output}"
DEVICE="${DEVICE:-cuda}"

uv run --env-file .env python -m commands.cli evaluate layoutlm \
    --checkpoint-path "${CHECKPOINT_PATH}" \
    --dataset-path "${DATASET_PATH}" \
    --images-path "${IMAGES_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --diagnostic-dir "${OUTPUT_DIR}/../diagnostics" \
    --calibrate-validation \
    --publish-clearml \
    --batch-size 16 \
    --dataloader-num-workers 4 \
    --device "${DEVICE}"
