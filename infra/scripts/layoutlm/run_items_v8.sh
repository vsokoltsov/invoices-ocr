#!/usr/bin/env bash
set -euo pipefail

if ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null)"; then
    cd "${ROOT_DIR}"
fi
export PYTHONUNBUFFERED=1

RAW_ID="${RAW_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
IMAGES_ID="${IMAGES_ID:-9e252f10407e4959a4f6c5c3124f10e7}"
MODEL_NAME="${MODEL_NAME:-layoutlmv3-items-best}"
DEVICE="${DEVICE:-cuda}"

RAW_DIR="./data/raw/docile-clearml"
RAW_PARQUET="${RAW_DIR}/raw.parquet"
IMAGES_BUNDLE_DIR="./data/docile-images-bundle"
IMAGES_DIR="${IMAGES_BUNDLE_DIR}/images"
DATASET_PATH="./data/interim/docile-layoutlm-items-v4.parquet"

V4_DIR="${V4_DIR:-./runs/layoutlm_items_v4_20261221_115859}"
FINAL_DIR="./runs/layoutlm_items_final_published"

CLI=(uv run)
if [[ -f .env ]]; then
    CLI+=(--env-file .env)
fi
CLI+=(python -m commands.cli)

mkdir -p ./data/raw ./data/interim ./runs

# 1. Download raw DocILE dataset from ClearML if missing.
if [[ ! -f "${RAW_PARQUET}" ]]; then
    "${CLI[@]}" datasets download clearml \
        --dataset-id "${RAW_ID}" \
        --destination-path "${RAW_DIR}"
fi

# 2. Download cached 150 DPI page images from ClearML if missing.
if [[ ! -d "${IMAGES_DIR}/dpi_150" ]]; then
    "${CLI[@]}" datasets download clearml \
        --dataset-id "${IMAGES_ID}" \
        --destination-path "${IMAGES_BUNDLE_DIR}"
fi

# 3. Preprocess grouped v4 line-item Parquet if missing.
if [[ ! -f "${DATASET_PATH}" ]]; then
    "${CLI[@]}" preprocess layoutlm \
        --source-path "${RAW_PARQUET}" \
        --output-path "${DATASET_PATH}" \
        --use-snapped-boxes \
        --no-xy-cut \
        --line-items-only \
        --min-word-coverage 0.5 \
        --classifier-mode grouped
fi

# 4. Download ClearML v4 model if local v4 weights are absent.
V4_EP08="${V4_DIR}/output/checkpoints/epoch_08.pt"
V4_BEST="${V4_DIR}/output/best.pt"
if [[ ! -f "${V4_EP08}" ]] && [[ ! -f "${V4_BEST}" ]]; then
    "${CLI[@]}" models download \
        --name "${MODEL_NAME}" \
        --destination-path "${V4_DIR}/output"
fi

# 5. Reuse finished v5 run if present; else train v5 once.
EXISTING_V5=""
for d in ./runs/layoutlm_items_v5_*; do
    if [[ -f "${d}/output/validation_metrics.json" ]] && \
       [[ -f "${d}/output/best.pt" ]]; then
        EXISTING_V5="${d}"
    fi
done

if [[ -n "${EXISTING_V5}" ]]; then
    V5_DIR="${EXISTING_V5}"
    printf 'Reusing finished v5 run: %s\n' "${V5_DIR}"
else
    V5_RUN_NAME="layoutlm_items_v5_$(date +%Y%m%d_%H%M%S)"
    V5_DIR="./runs/${V5_RUN_NAME}"
    EXECUTION_MODE=direct \
    RECOVER_PARTIAL_TRAIN=0 \
    RUN_NAME="${V5_RUN_NAME}" \
    PREPROCESSED_PARQUET="${DATASET_PATH}" \
    DEVICE="${DEVICE}" \
        bash infra/scripts/layoutlm/train_items.sh
fi

# 6. Reuse or run validation-only checks on v4.
V5_VAL="${V5_DIR}/output/validation_metrics.json"
CANDIDATES=("${V5_DIR}/output/best.pt|${V5_VAL}")

if [[ -f "${V4_EP08}" ]]; then
    for ep in 08 10; do
        ckpt="${V4_DIR}/output/checkpoints/epoch_${ep}.pt"
        if [[ ! -f "${ckpt}" ]]; then
            continue
        fi
        out="${V4_DIR}/val_check_ep${ep}/output"
        if [[ ! -f "${out}/validation_metrics.json" ]]; then
            CHECKPOINT_PATH="${ckpt}" \
            DATASET_PATH="${DATASET_PATH}" \
            IMAGES_PATH="${IMAGES_DIR}" \
            OUTPUT_DIR="${out}" \
            DEVICE="${DEVICE}" \
            VALIDATION_ONLY=1 \
            CALIBRATE_VALIDATION=1 \
                bash infra/scripts/layoutlm/evaluate_items.sh
        fi
        CANDIDATES+=("${ckpt}|${out}/validation_metrics.json")
    done
else
    out="${V4_DIR}/val_check_clearml/output"
    if [[ ! -f "${out}/validation_metrics.json" ]]; then
        mkdir -p "${out}/.."
        "${CLI[@]}" evaluate layoutlm \
            --line-items-only \
            --use-official-split \
            --window-stride 128 \
            --max-length-tokens 512 \
            --min-word-coverage 0.5 \
            --random-seed 42 \
            --o-bias 0 0 0 \
            --min-selection-confidence 0.35 \
            --calibrate-validation \
            --validation-only \
            --checkpoint-path "${V4_BEST}" \
            --dataset-path "${DATASET_PATH}" \
            --images-path "${IMAGES_DIR}" \
            --output-dir "${out}" \
            --diagnostic-dir "${out}/../diagnostics" \
            --max-visualizations 16 \
            --batch-size 16 \
            --dataloader-num-workers 4 \
            --device "${DEVICE}" \
            2>&1 | tee "${out}/../evaluate.log"
    fi
    CANDIDATES+=("${V4_BEST}|${out}/validation_metrics.json")
fi

# 7. Pick winner by validation hybrid score (no heredoc).
PY_CODE='import json, sys; '
PY_CODE+='pairs = [a.split("|", 1) for a in sys.argv[1:]]; '
PY_CODE+='data = [(c, json.load(open(p))) for c, p in pairs]; '
PY_CODE+='dm = lambda m: m["document_metrics"]; '
PY_CODE+='sc = lambda m: 0.35 * dm(m)["spatial_occurrence_f1"]'
PY_CODE+=' + 0.65 * dm(m)["bipartite_row_f1_2d"]; '
PY_CODE+='[print("VAL", c, round(sc(m), 4),'
PY_CODE+=' round(m["entity_f1"], 4), file=sys.stderr)'
PY_CODE+=' for c, m in data]; '
PY_CODE+='print(max(data, key=lambda x: sc(x[1]))[0])'

WINNER_CKPT="$(uv run python -c "${PY_CODE}" "${CANDIDATES[@]}")"
printf 'Selected validation winner: %s\n' "${WINNER_CKPT}"

# 8. Evaluate winner once on test and publish when eligible.
WINNER_DIR="$(dirname "${WINNER_CKPT}")"
if [[ "$(basename "${WINNER_DIR}")" == "checkpoints" ]]; then
    WINNER_DIR="$(dirname "${WINNER_DIR}")"
fi

PUBLISH=0
if [[ -f "${WINNER_DIR}/history.csv" ]] && \
   [[ -f "${WINNER_DIR}/config.json" ]]; then
    PUBLISH=1
else
    echo "No history.csv/config.json; skipping publish." >&2
fi

CHECKPOINT_PATH="${WINNER_CKPT}" \
DATASET_PATH="${DATASET_PATH}" \
IMAGES_PATH="${IMAGES_DIR}" \
OUTPUT_DIR="${FINAL_DIR}/output" \
DEVICE="${DEVICE}" \
VALIDATION_ONLY=0 \
CALIBRATE_VALIDATION=1 \
PUBLISH_CLEARML="${PUBLISH}" \
    bash infra/scripts/layoutlm/evaluate_items.sh
