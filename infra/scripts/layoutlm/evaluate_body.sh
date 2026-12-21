#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RAW_ID="${RAW_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
IMAGES_ID="${IMAGES_ID:-9e252f10407e4959a4f6c5c3124f10e7}"
MODEL_NAME="${MODEL_NAME:-layoutlmv3-body-best}"

RAW_DIR="${RAW_DIR:-./data/raw/docile-clearml}"
RAW_PARQUET="${RAW_PARQUET:-${RAW_DIR}/raw.parquet}"
IMAGES_BUNDLE_DIR="${IMAGES_BUNDLE_DIR:-./data/docile-images-bundle}"
RUN_DIR="${RUN_DIR:-./data/interim/layoutlm_grouped_v6_20261215_105556}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-layoutlm-grouped-v4.parquet}"
IMAGES_PATH="${IMAGES_PATH:-${IMAGES_BUNDLE_DIR}/images}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/body-polish/output}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "${OUTPUT_DIR}/.." ./data/raw ./data/interim

# 1. Download the published model checkpoint and processor from ClearML when absent.
if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
    uv run --env-file .env python -m commands.cli models download \
        --name "${MODEL_NAME}" \
        --destination-path "$(dirname "${CHECKPOINT_PATH}")" \
        2>&1 | tee "${OUTPUT_DIR}/../download_model.log"
fi

# 2. Download raw DocILE data from ClearML and preprocess when the dataset is absent.
if [[ ! -f "${DATASET_PATH}" ]]; then
    if [[ ! -f "${RAW_PARQUET}" ]]; then
        uv run --env-file .env python -m commands.cli datasets download clearml \
            --dataset-id "${RAW_ID}" \
            --destination-path "${RAW_DIR}" \
            2>&1 | tee "${OUTPUT_DIR}/../download_raw.log"
    fi
    uv run --env-file .env python -m commands.cli preprocess layoutlm \
        --source-path "${RAW_PARQUET}" \
        --output-path "${DATASET_PATH}" \
        --use-snapped-boxes \
        --xy-cut \
        --min-word-coverage 0.5 \
        --classifier-mode grouped \
        2>&1 | tee "${OUTPUT_DIR}/../preprocess.log"
fi

# 3. Download cached page images from ClearML when absent.
if [[ ! -d "${IMAGES_PATH}/dpi_150" ]]; then
    uv run --env-file .env python -m commands.cli datasets download clearml \
        --dataset-id "${IMAGES_ID}" \
        --destination-path "${IMAGES_BUNDLE_DIR}" \
        2>&1 | tee "${OUTPUT_DIR}/../download_images.log"
fi

# 4. Evaluate the saved invoice-body checkpoint.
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
    --device "${DEVICE}" \
    2>&1 | tee "${OUTPUT_DIR}/../evaluate.log"
