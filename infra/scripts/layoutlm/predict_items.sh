#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

if (( $# > 2 )); then
    printf 'Usage: %s [PDF_PATH_OR_TEST_ID] [MODEL_NAME]\n' "$0" >&2
    exit 2
fi

dataset_id="${DOCILE_TEST_DATASET_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
dataset_dir="${DOCILE_TEST_DATA_DIR:-data/interim/docile-clearml/${dataset_id}}"
model_name="${2:-${MODEL_NAME:-layoutlmv3-items-best}}"
cli=(uv run --env-file .env python -m commands.cli)

if [[ ! -f "${dataset_dir}/raw.parquet" || ! -d "${dataset_dir}/pdfs" ]]; then
    "${cli[@]}" datasets download clearml \
        --dataset-id "${dataset_id}" --destination-path "${dataset_dir}" >&2
fi

model_dir="$(mktemp -d)"
trap 'rm -rf -- "${model_dir}"' EXIT
"${cli[@]}" models download --name "${model_name}" \
    --destination-path "${model_dir}" >&2

pdf="${1:-}"
if [[ -z "${pdf}" ]]; then
    test_id="$(awk -F, '$2 == "test" && tolower($3) ~ /^true\r?$/ {print $1; exit}' "${model_dir}/split_manifest.csv")"
    if [[ -z "${test_id}" ]]; then
        printf 'The model manifest has no accepted test invoices. Pass a PDF path.\n' >&2
        exit 1
    fi
    pdf="${dataset_dir}/pdfs/${test_id}.pdf"
elif [[ "${pdf}" =~ ^[[:alnum:]_-]+$ && ! -f "${pdf}" ]]; then
    pdf="${dataset_dir}/pdfs/${pdf}.pdf"
fi

if [[ ! -f "${pdf}" ]]; then
    printf 'Invoice PDF not found: %s\n' "${pdf}" >&2
    exit 1
fi

device_args=()
if [[ -n "${DEVICE:-}" ]]; then
    device_args=(--device "${DEVICE}")
fi
"${cli[@]}" predict layoutlm-items --pdf "${pdf}" \
    --checkpoint "${model_dir}/best.pt" --model-id "$(<"${model_dir}/model-id")" \
    --output items.json ${device_args[@]+"${device_args[@]}"} >&2
cat items.json
