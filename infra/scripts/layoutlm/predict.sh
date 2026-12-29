#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

if (( $# != 1 )); then
    printf 'Usage: %s <pdf|docile_id[.pdf]|pdf_dir|--docile-test>\n' "$0" >&2
    printf 'Set INSTALL_LINUX_PACKAGES=1 to install system libraries.\n' >&2
    exit 2
fi

input="$1"
pdf="${input}"
dataset_id="${DOCILE_TEST_DATASET_ID:-171adfc338fc42b5bc89d03c5f2b1b1a}"
default_dir="data/interim/docile-clearml/${dataset_id}"
dataset_dir="${DOCILE_TEST_DATA_DIR:-${default_dir}}"
bundle_pdfs="${dataset_dir%/}/pdfs"

input_path="${input%/}"
bundle_path="${bundle_pdfs}"
if [[ "${input_path}" != /* ]]; then
    input_path="${PWD}/${input_path#./}"
fi
if [[ "${bundle_path}" != /* ]]; then
    bundle_path="${PWD}/${bundle_path#./}"
fi
is_directory=0
use_docile_bundle=0
if [[ "${input}" == --docile-test ]] ||
   [[ "${input_path}" == "${bundle_path}" ]]; then
    use_docile_bundle=1
    is_directory=1
    pdf="${bundle_pdfs}"
elif [[ -d "${input}" ]]; then
    is_directory=1
fi
ocr_source="${OCR_SOURCE:-pdf}"
cli=(uv run)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi

if [[ "${ocr_source}" != pdf && "${ocr_source}" != docile ]]; then
    printf 'OCR_SOURCE must be pdf or docile.\n' >&2
    exit 2
fi

if [[ "${is_directory}" == 0 ]] &&
   [[ "${ocr_source}" == docile || ! -f "${pdf}" ]]; then
    if [[ "${pdf}" =~ ^([[:alnum:]_-]+)(\.pdf)?$ ]]; then
        use_docile_bundle=1
        pdf="${bundle_pdfs}/${BASH_REMATCH[1]}.pdf"
    elif [[ "${ocr_source}" == docile ]]; then
        printf 'DocILE OCR requires a DocILE document ID or PDF name.\n' >&2
        exit 2
    fi
fi

if [[ "${INSTALL_LINUX_PACKAGES:-0}" == 1 ]]; then
    if [[ "$(uname -s)" != Linux ]] || ! command -v apt-get >/dev/null; then
        printf 'System package setup requires Debian or Ubuntu with APT.\n' >&2
        exit 1
    fi
    apt=(env DEBIAN_FRONTEND=noninteractive apt-get)
    if (( EUID != 0 )); then
        if ! command -v sudo >/dev/null; then
            printf 'System package setup requires root or sudo.\n' >&2
            exit 1
        fi
        apt=(sudo "${apt[@]}")
    fi
    "${apt[@]}" update >&2
    glib=libglib2.0-0
    if apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then
        glib=libglib2.0-0t64
    fi
    "${apt[@]}" install -y --no-install-recommends libgl1 libgomp1 "$glib" >&2
fi

raw="${dataset_dir}/raw.parquet"
if [[ "${use_docile_bundle}" == 1 ]] &&
   [[ ! -d "${bundle_pdfs}" || ! -f "${raw}" ]]; then
    "${cli[@]}" python -m commands.cli datasets download clearml \
        --dataset-id "${dataset_id}" --destination-path "${dataset_dir}" >&2
fi
if [[ -z "${MODEL_DIR:-}" && "${LAYOUTLM_ITEMS_ONLY:-0}" != 1 ]]; then
    "${cli[@]}" python -m commands.cli models download-layoutlm body >&2
    "${cli[@]}" python -m commands.cli models download-layoutlm items >&2
fi

if [[ "${use_docile_bundle}" == 1 ]] &&
   [[ ! -d "${bundle_pdfs}" || ! -f "${raw}" ||
      ! -r "${raw}" || ! -s "${raw}" ]]; then
    printf 'Invalid DocILE bundle; need pdfs/ and readable raw.parquet: %s\n' \
        "${dataset_dir}" >&2
    exit 1
fi
if [[ "${is_directory}" == 1 ]]; then
    if ! compgen -G "${pdf}/*.pdf" >/dev/null; then
        printf 'No PDF files found in directory: %s\n' "${pdf}" >&2
        exit 1
    fi
elif [[ ! -f "${pdf}" ]]; then
    printf 'Invoice PDF not found: %s\n' "${pdf}" >&2
    exit 1
elif [[ ! -r "${pdf}" || ! -s "${pdf}" ]]; then
    printf 'Invoice PDF is empty or not readable: %s\n' "${pdf}" >&2
    exit 1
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
if [[ -n "${INFERENCE_PDF_TEXT_MODE:-}" ]]; then
    options+=(--pdf-text-mode "${INFERENCE_PDF_TEXT_MODE}")
fi
if [[ -n "${INFERENCE_DIGITAL_RENDER_DPI:-}" ]]; then
    options+=(--digital-render-dpi "${INFERENCE_DIGITAL_RENDER_DPI}")
fi
if [[ -n "${INFERENCE_DIGITAL_MIN_WORDS:-}" ]]; then
    options+=(--digital-min-words "${INFERENCE_DIGITAL_MIN_WORDS}")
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
if [[ -n "${INFERENCE_CACHE_IMAGES:-}" ]]; then
    case "${INFERENCE_CACHE_IMAGES}" in
        true|TRUE|True|1|yes|YES) options+=(--cache-images) ;;
        false|FALSE|False|0|no|NO) options+=(--no-cache-images) ;;
    esac
fi
if [[ -n "${INFERENCE_WARMUP_OCR:-}" ]]; then
    case "${INFERENCE_WARMUP_OCR}" in
        true|TRUE|True|1|yes|YES) options+=(--warmup-ocr) ;;
        false|FALSE|False|0|no|NO) options+=(--no-warmup-ocr) ;;
    esac
fi
if [[ -n "${INFERENCE_USE_FP16:-}" ]]; then
    case "${INFERENCE_USE_FP16}" in
        true|TRUE|True|1|yes|YES) options+=(--fp16) ;;
        false|FALSE|False|0|no|NO) options+=(--no-fp16) ;;
    esac
fi
if [[ -n "${PADDLEOCR_USE_TEXTLINE_ORIENTATION:-}" ]]; then
    case "${PADDLEOCR_USE_TEXTLINE_ORIENTATION}" in
        true|TRUE|True|1|yes|YES)
            options+=(--ocr-textline-orientation) ;;
        false|FALSE|False|0|no|NO)
            options+=(--no-ocr-textline-orientation) ;;
    esac
fi
if [[ -n "${PADDLEOCR_DET_MODEL_NAME:-}" ]]; then
    options+=(--ocr-det-model-name "${PADDLEOCR_DET_MODEL_NAME}")
fi
if [[ -n "${PADDLEOCR_REC_MODEL_NAME:-}" ]]; then
    options+=(--ocr-rec-model-name "${PADDLEOCR_REC_MODEL_NAME}")
fi
if [[ -n "${PADDLEOCR_REC_BATCH_SIZE:-}" ]]; then
    options+=(--ocr-rec-batch-size "${PADDLEOCR_REC_BATCH_SIZE}")
fi
if [[ -n "${PADDLEOCR_DET_LIMIT_SIDE_LEN:-}" ]]; then
    options+=(--ocr-det-limit-side-len "${PADDLEOCR_DET_LIMIT_SIDE_LEN}")
fi
if [[ -n "${PADDLEOCR_PRECISION:-}" ]]; then
    options+=(--ocr-precision "${PADDLEOCR_PRECISION}")
fi
if [[ -n "${PADDLEOCR_ENABLE_HPI:-}" ]]; then
    case "${PADDLEOCR_ENABLE_HPI}" in
        true|TRUE|True|1|yes|YES) options+=(--ocr-enable-hpi) ;;
        false|FALSE|False|0|no|NO)
            options+=(--no-ocr-enable-hpi) ;;
    esac
fi
if [[ -n "${TRACE_OUTPUT:-}" && "${is_directory}" == 0 ]]; then
    options+=(--trace-output "${TRACE_OUTPUT}")
fi
if [[ -n "${BENCHMARK_OUTPUT:-}" ]]; then
    options+=(--benchmark-output "${BENCHMARK_OUTPUT}")
fi

if [[ "${ocr_source}" == docile ]]; then
    options+=(--docile-raw "${raw}")
elif [[ "${INFERENCE_PDF_TEXT_MODE:-}" != digital_only ]]; then
    check='import importlib.util as u
missing = any(u.find_spec(n) is None for n in ("paddle", "paddleocr"))
raise SystemExit(missing)'
    if ! "${cli[@]}" python -c "${check}" >&2; then
        printf '%s\n' \
            'Install PaddleOCR and the CPU or CUDA PaddlePaddle package.' >&2
        exit 1
    fi
fi

if [[ "${is_directory}" == 1 ]]; then
    predictions="${OUTPUT_DIR:-./predictions}"
    "${cli[@]}" python -m commands.cli predict layoutlm \
        --pdf-dir "${pdf}" --output-dir "${predictions}" \
        ${options[@]+"${options[@]}"} >&2
    exit $?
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
