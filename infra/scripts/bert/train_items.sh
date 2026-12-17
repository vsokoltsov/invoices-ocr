#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

RAW_PARQUET="${RAW_PARQUET:-./data/raw/docile-clearml/raw.parquet}"
PREPROCESSED_PARQUET="${PREPROCESSED_PARQUET:-./data/interim/docile-bert-items-v1.parquet}"
RUN_DIR="${RUN_DIR:-./runs/bert_items_$(date +%Y%m%d_%H%M%S)}"
EXECUTION_MODE="${EXECUTION_MODE:-direct}"
mkdir -p "${RUN_DIR}" ./data/interim

if [[ ! -f "${PREPROCESSED_PARQUET}" ]]; then
    uv run --env-file .env python -m commands.cli preprocess bert \
        --source-path "${RAW_PARQUET}" \
        --output-path "${PREPROCESSED_PARQUET}" \
        --line-items-only \
        --no-xy-cut \
        2>&1 | tee "${RUN_DIR}/preprocess.log"
fi

if [[ "${EXECUTION_MODE}" == "pipeline" ]]; then
    COMMAND=(pipeline bert --mode line-items \
        --project "${CLEARML_PROJECT:-ocr}" \
        --execution "${CLEARML_EXECUTION:-local}" \
        --queue "${CLEARML_QUEUE:-default}")
else
    COMMAND=(train bert --line-items-only)
fi

uv run --env-file .env python -m commands.cli "${COMMAND[@]}" \
    --dataset-path "${PREPROCESSED_PARQUET}" \
    --checkpoint-dir "${RUN_DIR}/checkpoint" \
    --diagnostic-dir "${RUN_DIR}/diagnostics" \
    --result-filename "${RUN_DIR}/results.csv" \
    --random-seed 42 \
    2>&1 | tee "${RUN_DIR}/train.log"
