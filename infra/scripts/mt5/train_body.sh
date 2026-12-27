#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

DEFAULT_RAW_ID="1b154ac732494dd580f0b3544b7ea5aa"
CLEARML_DATASET_ID="${CLEARML_DATASET_ID:-${DEFAULT_RAW_ID}}"
RAW_DIR="${RAW_DIR:-./data/raw/docile-clearml}"
RAW_PARQUET="${RAW_PARQUET:-${RAW_DIR}/raw.parquet}"
DATASET_PATH="${DATASET_PATH:-./data/interim/docile-mt5-body.parquet}"
RUN_DIR="${RUN_DIR:-./runs/mt5_body_$(date +%Y%m%d_%H%M%S)}"
VALIDATION_ONLY="${VALIDATION_ONLY:-1}"
EXECUTION_MODE="${EXECUTION_MODE:-direct}"
SPATIAL_MODE="${SPATIAL_MODE:-none}"
MULTI_PAGE_MODE="${MULTI_PAGE_MODE:-head_tail}"
PRECISION="${PRECISION:-auto}"
DEVICE="${DEVICE:-auto}"
MIN_WORD_COVERAGE="${MIN_WORD_COVERAGE:-0.5}"
MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-1024}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-192}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
VAL_GENERATION_START_EPOCH="${VAL_GENERATION_START_EPOCH:-3}"
VAL_GENERATION_INTERVAL="${VAL_GENERATION_INTERVAL:-1}"
FORCE_PREPROCESS="${FORCE_PREPROCESS:-0}"
NUM_BEAMS="${NUM_BEAMS:-1}"
CONSTRAIN_DECODING="${CONSTRAIN_DECODING:-false}"
if [[ "${EXECUTION_MODE}" == "pipeline" && "${VALIDATION_ONLY}" == "1" ]]; then
    echo 'Use EXECUTION_MODE=direct for VALIDATION_ONLY=1.' >&2
    exit 1
fi
mkdir -p "${RUN_DIR}" ./data/raw ./data/interim

current_dataset() {
    [[ -f "${DATASET_PATH}" ]] || return 1
    uv run --env-file .env python - "${DATASET_PATH}" <<'PY'
import json
import sys

import pyarrow.parquet as pq

try:
    parquet = pq.ParquetFile(sys.argv[1])
    batches = parquet.iter_batches(batch_size=1, columns=["prepared_records"])
    batch = next(batches)
    payload = json.loads(batch.column("prepared_records")[0].as_py())
    config = payload["configuration"]
    current = (
        config["model"] == "mt5"
        and config["version"] == 2
        and config["word_assignment"] == "grouped"
    )
except (
    OSError, ValueError, KeyError, TypeError, IndexError, StopIteration
) as error:
    print(f"Cannot read mT5 preparation header: {error}", file=sys.stderr)
    current = False
sys.exit(0 if current else 1)
PY
}

if [[ "${FORCE_PREPROCESS}" == "1" ]] || ! current_dataset; then
    if [[ ! -f "${RAW_PARQUET}" &&
          "${RAW_PARQUET}" == "${RAW_DIR}/raw.parquet" ]]; then
        uv run --env-file .env python -m commands.cli \
            datasets download clearml --dataset-id "${CLEARML_DATASET_ID}" \
            --destination-path "${RAW_DIR}"
    fi
    if [[ ! -f "${RAW_PARQUET}" ]]; then
        printf 'Raw DocILE Parquet not found: %s\n' "${RAW_PARQUET}" >&2
        echo 'Set RAW_PARQUET to a local file or set RAW_DIR for download.' >&2
        exit 1
    fi
    uv run --env-file .env python -m commands.cli preprocess mt5 \
        --source-path "${RAW_PARQUET}" \
        --output-path "${DATASET_PATH}" \
        --use-snapped-boxes \
        --xy-cut \
        --min-word-coverage "${MIN_WORD_COVERAGE}"
fi

if [[ "${EXECUTION_MODE}" == "pipeline" ]]; then
    COMMAND=(
        pipeline mt5
        --project "${CLEARML_PROJECT:-ocr}"
        --execution "${CLEARML_EXECUTION:-local}"
        --queue "${CLEARML_QUEUE:-default}"
    )
else
    COMMAND=(train mt5)
    if [[ "${VALIDATION_ONLY}" == "1" ]]; then
        COMMAND+=(--validation-only)
    fi
fi

case "${CONSTRAIN_DECODING}" in
    true|1|yes) CONSTRAIN_ARGS=(--constrain-decoding) ;;
    *) CONSTRAIN_ARGS=(--no-constrain-decoding) ;;
esac

uv run --env-file .env python -m commands.cli "${COMMAND[@]}" \
    --dataset-path "${DATASET_PATH}" \
    --model-name "${MODEL_NAME:-google/mt5-base}" \
    --output-dir "${RUN_DIR}/output" \
    --checkpoint-path "${RUN_DIR}/output/best.pt" \
    --diagnostic-dir "${RUN_DIR}/diagnostics" \
    --spatial-mode "${SPATIAL_MODE}" \
    --multi-page-mode "${MULTI_PAGE_MODE}" \
    --precision "${PRECISION}" \
    --device "${DEVICE}" \
    --num-beams "${NUM_BEAMS}" \
    "${CONSTRAIN_ARGS[@]}" \
    --max-source-length "${MAX_SOURCE_LENGTH}" \
    --max-target-length "${MAX_TARGET_LENGTH}" \
    --learning-rate "${LEARNING_RATE}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" \
    --val-generation-start-epoch "${VAL_GENERATION_START_EPOCH}" \
    --val-generation-interval "${VAL_GENERATION_INTERVAL}" \
    --min-word-coverage "${MIN_WORD_COVERAGE}" \
    --random-seed 42 \
    2>&1 | tee "${RUN_DIR}/train.log"
