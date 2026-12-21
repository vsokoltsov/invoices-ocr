#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

EXECUTION_MODE="${EXECUTION_MODE:-direct}"
if [[ "${EXECUTION_MODE}" != "direct" ]]; then
    echo "The final line-item run requires EXECUTION_MODE=direct for validation-only training." >&2
    exit 1
fi

RAW_ID="${RAW_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
IMAGES_ID="${IMAGES_ID:-9e252f10407e4959a4f6c5c3124f10e7}"
DEVICE="${DEVICE:-cuda}"
read -r -a O_BIASES <<< "${O_BIAS:-0 0 0}"
MIN_SELECTION_CONFIDENCE="${MIN_SELECTION_CONFIDENCE:-0.35}"

RAW_DIR="./data/raw/docile-clearml"
RAW_PARQUET="${RAW_DIR}/raw.parquet"
IMAGES_BUNDLE_DIR="./data/docile-images-bundle"
IMAGES_DIR="${IMAGES_BUNDLE_DIR}/images"
PREPROCESSED_PARQUET="${PREPROCESSED_PARQUET:-./data/interim/docile-layoutlm-items-v4.parquet}"
BACKGROUND_ARGS=()
if [[ -n "${BACKGROUND_WEIGHT:-}" ]]; then
    BACKGROUND_ARGS=(--background-weight "${BACKGROUND_WEIGHT}")
fi

RECOVER_PARTIAL_TRAIN="${RECOVER_PARTIAL_TRAIN:-0}"
RECOVERY_ARGS=()
if [[ "${RECOVER_PARTIAL_TRAIN}" == "1" ]]; then
    PREPROCESSED_PARQUET="${PREPROCESSED_PARQUET%.parquet}-partial.parquet"
    RECOVERY_ARGS=(--recover-partial-train)
fi

RUN_NAME="${RUN_NAME:-layoutlm_items_v5_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="./runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" ./data/raw ./data/interim

# 1. Download raw DocILE Parquet and PDFs from ClearML.
if [[ ! -f "${PREPROCESSED_PARQUET}" && ! -f "${RAW_PARQUET}" ]]; then
    uv run --env-file .env python -m commands.cli datasets download clearml \
        --dataset-id "${RAW_ID}" \
        --destination-path "${RAW_DIR}" \
        2>&1 | tee "${RUN_DIR}/download_raw.log"
fi

# 2. Download cached page images from ClearML.
if [[ ! -d "${IMAGES_DIR}/dpi_150" ]]; then
    uv run --env-file .env python -m commands.cli datasets download clearml \
        --dataset-id "${IMAGES_ID}" \
        --destination-path "${IMAGES_BUNDLE_DIR}" \
        2>&1 | tee "${RUN_DIR}/download_images.log"
fi

# 3. Preprocess raw Parquet for grouped line-item labels.
if [[ ! -f "${PREPROCESSED_PARQUET}" ]]; then
    uv run --env-file .env python -m commands.cli preprocess layoutlm \
        --source-path "${RAW_PARQUET}" \
        --output-path "${PREPROCESSED_PARQUET}" \
        ${RECOVERY_ARGS[@]+"${RECOVERY_ARGS[@]}"} \
        --use-snapped-boxes \
        --no-xy-cut \
        --line-items-only \
        --min-word-coverage 0.5 \
        --classifier-mode grouped \
        2>&1 | tee "${RUN_DIR}/preprocess.log"
fi

# 4. Train LayoutLMv3 with grouped BIO CRF and validation calibration.
uv run --env-file .env python -m commands.cli train layoutlm \
    --validation-only \
    --dataset-path "${PREPROCESSED_PARQUET}" \
    --images-path "${IMAGES_DIR}" \
    --model-name microsoft/layoutlmv3-base \
    --output-dir "${RUN_DIR}/output" \
    --checkpoint-path "${RUN_DIR}/output/best.pt" \
    --diagnostic-dir "${RUN_DIR}/diagnostics" \
    --model-debug-dir "${RUN_DIR}/model_debug" \
    --debug-max-samples 8 \
    --max-visualizations 16 \
    --save-last-checkpoint \
    --save-epoch-checkpoints \
    --captum-steps 16 \
    --classifier-mode grouped \
    --use-crf \
    --o-bias "${O_BIASES[@]}" \
    --min-selection-confidence "${MIN_SELECTION_CONFIDENCE}" \
    --checkpoint-metric document_hybrid \
    --line-items-only \
    --classifier-dropout 0.2 \
    --bbox-jitter 8 \
    --lr-scheduler cosine \
    --learning-rate 1.5e-5 \
    --classifier-lr-multiplier 2.5 \
    ${BACKGROUND_ARGS[@]+"${BACKGROUND_ARGS[@]}"} \
    --weight-decay 0.02 \
    --warmup-ratio 0.1 \
    --window-stride 128 \
    --use-official-split \
    --num-epoch 10 \
    --early-stopping-patience 5 \
    --calibrate-validation \
    --batch-size 16 \
    --max-length-tokens 512 \
    --min-word-coverage 0.5 \
    --dataloader-num-workers 4 \
    --random-seed 42 \
    --device "${DEVICE}" \
    2>&1 | tee "${RUN_DIR}/train.log"
