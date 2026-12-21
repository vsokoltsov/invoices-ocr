#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RAW_ID="${RAW_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
IMAGES_ID="${IMAGES_ID:-9e252f10407e4959a4f6c5c3124f10e7}"
MODEL_NAME="${MODEL_NAME:-layoutlmv3-items-best}"

RAW_DIR="${RAW_DIR:-./data/raw/docile-clearml}"
RAW_PARQUET="${RAW_PARQUET:-${RAW_DIR}/raw.parquet}"
IMAGES_BUNDLE_DIR="${IMAGES_BUNDLE_DIR:-./data/docile-images-bundle}"
RUN_NAME="${RUN_NAME:-layoutlm_items_v3_20261217_193902}"
RUN_DIR="${RUN_DIR:-./data/interim/${RUN_NAME}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/output/best.pt}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-layoutlm-items-v3.parquet}"
IMAGES_PATH="${IMAGES_PATH:-${IMAGES_BUNDLE_DIR}/images}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/replay/output}"
DEVICE="${DEVICE:-cuda}"
CALIBRATE_VALIDATION="${CALIBRATE_VALIDATION:-0}"
CALIBRATION_ARGS=()
if [[ "${CALIBRATE_VALIDATION}" == "1" ]]; then
    CALIBRATION_ARGS=(--calibrate-validation)
fi
VALIDATION_ONLY="${VALIDATION_ONLY:-0}"
PUBLISH_CLEARML="${PUBLISH_CLEARML:-0}"
VALIDATION_ARGS=()
if [[ "${VALIDATION_ONLY}" == "1" ]]; then
    if [[ "${PUBLISH_CLEARML}" == "1" ]]; then
        echo "VALIDATION_ONLY=1 cannot be combined with PUBLISH_CLEARML=1." >&2
        exit 1
    fi
    if [[ ! -f "${DATASET_PATH}" ]]; then
        echo "VALIDATION_ONLY=1 requires an existing prepared Parquet: ${DATASET_PATH}" >&2
        exit 1
    fi
    if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
        echo "VALIDATION_ONLY=1 requires a saved checkpoint: ${CHECKPOINT_PATH}" >&2
        exit 1
    fi
    VALIDATION_ARGS=(--validation-only)
fi
PUBLISH_ARGS=()
if [[ "${PUBLISH_CLEARML}" == "1" ]]; then
    PUBLISH_ARGS=(--publish-clearml)
fi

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
        --no-xy-cut \
        --line-items-only \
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

# 4. Evaluate the saved line-item checkpoint.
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
    --max-visualizations "${MAX_VISUALIZATIONS:-16}" \
    --model-debug-dir "${OUTPUT_DIR}/../model_debug" \
    --debug-max-samples "${DEBUG_MAX_SAMPLES:-8}" \
    --captum-steps "${CAPTUM_STEPS:-16}" \
    ${CALIBRATION_ARGS[@]+"${CALIBRATION_ARGS[@]}"} \
    ${VALIDATION_ARGS[@]+"${VALIDATION_ARGS[@]}"} \
    --batch-size 16 \
    --dataloader-num-workers 4 \
    --device "${DEVICE}" \
    ${PUBLISH_ARGS[@]+"${PUBLISH_ARGS[@]}"} 2>&1 | tee "${OUTPUT_DIR}/../evaluate.log"
