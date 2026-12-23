#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

if (( $# != 1 )); then
    printf 'Usage: %s <pdf_path_or_docile_test_id>\n' "$0" >&2
    exit 2
fi

pdf="$1"
dataset_id="${DOCILE_TEST_DATASET_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
default_dir="data/interim/docile-clearml/${dataset_id}"
dataset_dir="${DOCILE_TEST_DATA_DIR:-${default_dir}}"
ocr_source="${OCR_SOURCE:-pdf}"
cli=(uv run)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi

if [[ "${ocr_source}" != pdf && "${ocr_source}" != docile ]]; then
    printf 'OCR_SOURCE must be pdf or docile.\n' >&2
    exit 2
fi

options=()
if [[ -n "${MODEL_DIR:-}" ]]; then
    if [[ ! -f "${MODEL_DIR}/best.pt" || ! -d "${MODEL_DIR}/processor" ]]; then
        printf 'MODEL_DIR requires best.pt and processor/: %s\n' \
            "${MODEL_DIR}" >&2
        exit 1
    fi
    options+=(--checkpoint-dir "${MODEL_DIR}")
elif [[ "${LAYOUTLM_ITEMS_ONLY:-0}" != 1 ]]; then
    options+=(--full-invoice)
fi
if [[ -n "${INFERENCE_MODEL_NAME:-}" ]]; then
    options+=(--model-name "${INFERENCE_MODEL_NAME}")
fi
if [[ -n "${INFERENCE_BODY_MODEL_NAME:-}" ]]; then
    options+=(--body-model-name "${INFERENCE_BODY_MODEL_NAME}")
fi
if [[ -n "${INFERENCE_ITEMS_MODEL_NAME:-}" ]]; then
    options+=(--items-model-name "${INFERENCE_ITEMS_MODEL_NAME}")
fi
if [[ -n "${INFERENCE_RENDER_DPI:-}" ]]; then
    options+=(--render-dpi "${INFERENCE_RENDER_DPI}")
fi
if [[ -n "${INFERENCE_MODELS_CACHE_DIR:-}" ]]; then
    options+=(--models-cache-dir "${INFERENCE_MODELS_CACHE_DIR}")
fi
if [[ -n "${INFERENCE_CACHE_DIR:-}" ]]; then
    options+=(--cache-dir "${INFERENCE_CACHE_DIR}")
fi
if [[ -n "${DEVICE:-}" ]]; then
    options+=(--device "${DEVICE}")
fi
if [[ -n "${TRACE_OUTPUT:-}" ]]; then
    options+=(--trace-output "${TRACE_OUTPUT}")
fi

if [[ ! -f "${pdf}" && "${pdf}" =~ ^[[:alnum:]_-]+$ ]]; then
    pdf="${dataset_dir}/pdfs/${pdf}.pdf"
    if [[ ! -d "${dataset_dir}/pdfs" ||
          ! -f "${dataset_dir}/raw.parquet" ]]; then
        "${cli[@]}" python -m commands.cli datasets download clearml \
            --dataset-id "${dataset_id}" \
            --destination-path "${dataset_dir}" >&2
    fi
elif [[ "${ocr_source}" == docile ]]; then
    printf 'DocILE OCR requires a DocILE document ID.\n' >&2
    exit 2
fi
if [[ ! -f "${pdf}" ]]; then
    printf 'Invoice PDF not found: %s\n' "${pdf}" >&2
    exit 1
fi

if [[ "${ocr_source}" == docile ]]; then
    options+=(--docile-raw "${dataset_dir}/raw.parquet")
else
    check='import importlib.util as u
missing = any(u.find_spec(n) is None for n in ("paddle", "paddleocr"))
raise SystemExit(missing)'
    if ! "${cli[@]}" python -c "${check}"; then
        printf '%s\n' \
            'Install PaddleOCR and the CPU or CUDA PaddlePaddle package.' >&2
        exit 1
    fi
fi

if [[ -z "${MODEL_DIR:-}" && "${LAYOUTLM_ITEMS_ONLY:-0}" != 1 ]]; then
    "${cli[@]}" python -m commands.cli models download-layoutlm body >&2
    "${cli[@]}" python -m commands.cli models download-layoutlm items >&2
fi

filename="${pdf##*/}"
document_id="${filename}"
if [[ "${filename}" == ?*.?* ]]; then
    document_id="${filename%.*}"
fi
suffix="${LAYOUTLM_OUTPUT_SUFFIX:-}"
output="${OUTPUT_PATH:-${document_id}${suffix}.json}"
"${cli[@]}" python -m commands.cli predict layoutlm --pdf "${pdf}" \
    --output "${output}" ${options[@]+"${options[@]}"} >&2
cat -- "${output}"
