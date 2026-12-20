#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

if (( $# > 2 )); then
    printf 'Usage: %s [PDF_PATH_OR_TEST_ID] [MODEL_NAME]\n' "$0" >&2
    exit 2
fi

dataset_id="${DOCILE_TEST_DATASET_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
dataset_dir="${DOCILE_TEST_DATA_DIR:-data/interim/docile-clearml/${dataset_id}}"
ocr_source="${OCR_SOURCE:-pdf}"
pdf="${1:-}"
model_dir="${MODEL_DIR:-}"
model_name="${2:-${MODEL_NAME:-}}"
bundle_input=false
cli=(uv run)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi
cli+=(python -m commands.cli)

if [[ "${ocr_source}" != pdf && "${ocr_source}" != docile ]]; then
    printf 'OCR_SOURCE must be pdf or docile.\n' >&2
    exit 2
fi
if [[ -z "${pdf}" ||
    ( "${pdf}" =~ ^[[:alnum:]_-]+$ && ( "${ocr_source}" == docile || ! -f "${pdf}" ) ) ]]; then
    bundle_input=true
fi
if [[ "${ocr_source}" == docile && "${bundle_input}" == false ]]; then
    printf 'DocILE OCR requires a document ID or manifest selection.\n' >&2
    exit 2
fi

if [[ -n "${model_dir}" ]]; then
    if [[ -n "${model_name}" ]]; then
        printf 'Use MODEL_DIR or an explicit model name.\n' >&2
        exit 2
    fi
else
    model_dir="$(mktemp -d)"
    trap 'rm -rf -- "${model_dir}"' EXIT
    "${cli[@]}" models download --name "${model_name:-layoutlmv3-items-best}" \
        --destination-path "${model_dir}" >&2
fi
if [[ ! -f "${model_dir}/best.pt" || ! -d "${model_dir}/processor" ]]; then
    printf 'Model directory requires best.pt and processor/: %s\n' "${model_dir}" >&2
    exit 1
fi

if [[ "${bundle_input}" == true && ( ! -f "${dataset_dir}/raw.parquet" || ! -d "${dataset_dir}/pdfs" ) ]]; then
    "${cli[@]}" datasets download clearml \
        --dataset-id "${dataset_id}" --destination-path "${dataset_dir}" >&2
fi
if [[ -z "${pdf}" ]]; then
    test_id="$(awk -F, '$2 == "test" && tolower($3) ~ /^true\r?$/ {print $1; exit}' "${model_dir}/split_manifest.csv")"
    if [[ -z "${test_id}" ]]; then
        printf 'The model manifest has no accepted test invoices. Pass a PDF path.\n' >&2
        exit 1
    fi
    pdf="${dataset_dir}/pdfs/${test_id}.pdf"
elif [[ "${bundle_input}" == true ]]; then
    pdf="${dataset_dir}/pdfs/${pdf}.pdf"
fi

if [[ ! -f "${pdf}" ]]; then
    printf 'Invoice PDF not found: %s\n' "${pdf}" >&2
    exit 1
fi

filename="${pdf##*/}"
document_id="${filename}"
if [[ "${filename}" == ?*.?* ]]; then
    document_id="${filename%.*}"
fi
output="${OUTPUT_PATH:-${document_id}_items.json}"
options=(--processor "${model_dir}/processor")
if [[ -f "${model_dir}/model-id" ]]; then
    options+=(--model-id "$(<"${model_dir}/model-id")")
fi
if [[ -n "${DEVICE:-}" ]]; then
    options+=(--device "${DEVICE}")
fi
if [[ "${ocr_source}" == docile ]]; then
    options+=(--docile-raw "${dataset_dir}/raw.parquet")
fi
if [[ -n "${TRACE_OUTPUT:-}" ]]; then
    options+=(--trace-output "${TRACE_OUTPUT}")
fi
"${cli[@]}" predict layoutlm-items --pdf "${pdf}" \
    --checkpoint "${model_dir}/best.pt" --output "${output}" "${options[@]}" >&2
cat -- "${output}"
