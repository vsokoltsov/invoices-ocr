#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

if (( $# != 1 )); then
    printf 'Usage: %s <pdf|docile_id[.pdf]|pdf_dir|--docile-test' "$0" >&2
    printf '|--docile-val>\n' >&2
    printf 'Set INSTALL_LINUX_PACKAGES=1 to install system libraries.\n' >&2
    exit 2
fi

abs_path() {
    local path="$1"
    if [[ "${path}" != /* ]]; then
        path="${PWD}/${path#./}"
    fi
    printf '%s' "${path}"
}

install_linux_packages() {
    local mode="${INSTALL_LINUX_PACKAGES:-auto}"
    local glib=libglib2.0-0
    case "${mode}" in
        auto|1|0) ;;
        *)
            printf 'INSTALL_LINUX_PACKAGES must be auto, 1, or 0.\n' >&2
            exit 2
            ;;
    esac
    if command -v apt-cache >/dev/null 2>&1 &&
       apt-cache show libglib2.0-0t64 >/dev/null 2>&1; then
        glib=libglib2.0-0t64
    fi
    if [[ "${mode}" == 0 ]]; then
        return 0
    fi
    if [[ "${mode}" == auto ]]; then
        [[ "$(uname -s)" == Linux ]] || return 0
        command -v apt-get >/dev/null 2>&1 || return 0
        command -v dpkg >/dev/null 2>&1 || return 0
        if dpkg -s libgl1 libgomp1 "${glib}" >/dev/null 2>&1; then
            return 0
        fi
    fi
    if [[ "$(uname -s)" != Linux ]] ||
       ! command -v apt-get >/dev/null 2>&1; then
        printf 'System package setup requires Debian or Ubuntu with APT.\n' >&2
        exit 1
    fi
    local apt=(env DEBIAN_FRONTEND=noninteractive apt-get)
    if (( EUID != 0 )); then
        if ! command -v sudo >/dev/null 2>&1; then
            printf 'System package setup requires root or sudo.\n' >&2
            exit 1
        fi
        apt=(sudo "${apt[@]}")
    fi
    "${apt[@]}" update >&2
    "${apt[@]}" install -y --no-install-recommends \
        libgl1 libgomp1 "${glib}" >&2
}

resolve_ocr_device() {
    local device="${PADDLEOCR_DEVICE:-}"
    if [[ -z "${device}" || "${device}" == auto ]]; then
        device="${DEVICE:-}"
    fi
    if [[ -z "${device}" || "${device}" == auto ]]; then
        if command -v nvidia-smi >/dev/null 2>&1 &&
           nvidia-smi >/dev/null 2>&1; then
            device=cuda
        else
            device=cpu
        fi
    fi
    case "${device}" in
        cuda|CUDA|gpu|GPU) printf '%s' cuda ;;
        *) printf '%s' cpu ;;
    esac
}

dotenv_value() {
    local key="$1"
    local line value
    [[ -f .env ]] || return 0
    line="$(grep -E "^[[:space:]]*(export[[:space:]]+)?${key}=" .env |
        tail -n 1 || true)"
    value="${line#*=}"
    value="${value#"${value%%[![:space:]]*}"}"
    case "${value}" in
        \"*\"*)
            value="${value#\"}"
            value="${value%%\"*}"
            ;;
        \'*\'*)
            value="${value#\'}"
            value="${value%%\'*}"
            ;;
        *)
            value="${value%%[[:space:]]#*}"
            value="${value%"${value##*[![:space:]]}"}"
            ;;
    esac
    printf '%s' "${value}"
}

ocr_profile() {
    local value="${PADDLEOCR_PROFILE:-}"
    if [[ -n "${value}" ]]; then
        printf '%s' "${value}"
        return 0
    fi
    value="$(dotenv_value PADDLEOCR_PROFILE)"
    case "${value}" in
        ""|default|DEFAULT|Default) return 0 ;;
    esac
    printf '%s' "${value}"
}

hpi_enabled() {
    local value="${PADDLEOCR_ENABLE_HPI:-}"
    if [[ -n "${value}" ]]; then
        case "${value}" in
            true|TRUE|True|1|yes|YES) return 0 ;;
            *) return 1 ;;
        esac
    fi
    local profile
    profile="$(ocr_profile)"
    case "${profile}" in
        server_fast|SERVER_FAST|mobile_fast|MOBILE_FAST) return 0 ;;
        "") value="$(dotenv_value PADDLEOCR_ENABLE_HPI)" ;;
        *) return 1 ;;
    esac
    if [[ -n "${value}" ]]; then
        case "${value}" in
            true|TRUE|True|1|yes|YES) return 0 ;;
            *) return 1 ;;
        esac
    fi
    return 1
}

install_linux_packages

uname_s="$(uname -s)"
uname_m="$(uname -m)"
is_linux_x86=0
if [[ "${uname_s}" == Linux ]]; then
    case "${uname_m}" in
        x86_64|amd64|Linux) is_linux_x86=1 ;;
    esac
fi

cli=(uv run)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi
if [[ -d .venv ]]; then
    export UV_NO_SYNC=1
fi

profile="$(ocr_profile)"
input="$1"
ocr_source="${OCR_SOURCE:-pdf}"
if [[ "${ocr_source}" != pdf && "${ocr_source}" != docile ]]; then
    printf 'OCR_SOURCE must be pdf or docile.\n' >&2
    exit 2
fi

test_dataset_id="${DOCILE_TEST_DATASET_ID:-171adfc338fc42b5bc89d03c5f2b1b1a}"
test_default_dir="data/interim/docile-clearml/${test_dataset_id}"
test_dir="${DOCILE_TEST_DATA_DIR:-${test_default_dir}}"
test_bundle="${test_dir%/}/pdfs"

val_dataset_id="${DOCILE_VAL_DATASET_ID:-1b154ac732494dd580f0b3544b7ea5aa}"
val_default_dir="data/interim/docile-val-clearml/${val_dataset_id}"
val_dir="${DOCILE_VAL_DATA_DIR:-${val_default_dir}}"
val_bundle="${val_dir%/}/pdfs"
val_pdfs="${val_dir%/}/val_pdfs"

pdf="${input}"
dataset_id="${test_dataset_id}"
dataset_dir="${test_dir}"
bundle_pdfs="${test_bundle}"
is_directory=0
use_docile_bundle=0
need_stage_val=0

input_path="$(abs_path "${input%/}")"
test_bundle_path="$(abs_path "${test_bundle%/}")"
val_pdfs_path="$(abs_path "${val_pdfs%/}")"

if [[ "${input}" == --docile-test ]] ||
   [[ "${input_path}" == "${test_bundle_path}" ]]; then
    use_docile_bundle=1
    is_directory=1
    pdf="${test_bundle}"
elif [[ "${input}" == --docile-val ]] ||
     [[ "${input_path}" == "${val_pdfs_path}" ]]; then
    use_docile_bundle=1
    is_directory=1
    need_stage_val=1
    dataset_id="${val_dataset_id}"
    dataset_dir="${val_dir}"
    bundle_pdfs="${val_bundle}"
    pdf="${val_pdfs}"
elif [[ -d "${input}" ]]; then
    is_directory=1
fi

if [[ "${is_directory}" == 0 ]] &&
   [[ "${ocr_source}" == docile || ! -f "${pdf}" ]]; then
    if [[ "${pdf}" =~ ^([[:alnum:]_-]+)(\.pdf)?$ ]]; then
        use_docile_bundle=1
        pdf="${test_bundle}/${BASH_REMATCH[1]}.pdf"
    elif [[ "${ocr_source}" == docile ]]; then
        printf 'DocILE OCR requires a DocILE document ID or PDF name.\n' >&2
        exit 2
    fi
fi

raw="${dataset_dir}/raw.parquet"
if [[ "${use_docile_bundle}" == 1 ]] &&
   [[ ! -d "${bundle_pdfs}" || ! -f "${raw}" ]]; then
    "${cli[@]}" python -m commands.cli datasets download clearml \
        --dataset-id "${dataset_id}" --destination-path "${dataset_dir}" >&2
fi

if [[ -z "${MODEL_DIR:-}" ]]; then
    if [[ "${LAYOUTLM_ITEMS_ONLY:-0}" == 1 ]]; then
        "${cli[@]}" python -m commands.cli models download-layoutlm items \
            --model-name \
            "${INFERENCE_MODEL_NAME:-layoutlmv3-items-best}" >&2
    else
        "${cli[@]}" python -m commands.cli models download-layoutlm body >&2
        "${cli[@]}" python -m commands.cli models download-layoutlm items \
            --model-name \
            "${INFERENCE_ITEMS_MODEL_NAME:-layoutlmv3-items-best}" >&2
    fi
fi

if [[ "${use_docile_bundle}" == 1 ]] &&
   [[ ! -d "${bundle_pdfs}" || ! -f "${raw}" ||
      ! -r "${raw}" || ! -s "${raw}" ]]; then
    printf 'Invalid DocILE bundle; need pdfs/ and readable raw.parquet: %s\n' \
        "${dataset_dir}" >&2
    exit 1
fi
if [[ "${need_stage_val}" == 1 ]]; then
    "${cli[@]}" python -m commands.cli datasets stage-pdfs \
        --bundle-dir "${dataset_dir}" --split val \
        --output-dir "${val_pdfs}" >&2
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
if [[ -n "${profile}" ]]; then
    options+=(--ocr-profile "${profile}")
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
elif [[ -n "${DOCILE_RAW:-}" ]]; then
    options+=(--docile-raw "${DOCILE_RAW}")
fi

ocr_active=1
if [[ "${ocr_source}" == docile || -n "${DOCILE_RAW:-}" ||
      "${INFERENCE_PDF_TEXT_MODE:-}" == digital_only ]]; then
    ocr_active=0
fi
if [[ "${ocr_active}" == 1 ]]; then
    install_ocr="${INSTALL_OCR_PACKAGES:-auto}"
    case "${install_ocr}" in
        auto|1|0) ;;
        *)
            printf 'INSTALL_OCR_PACKAGES must be auto, 1, or 0.\n' >&2
            exit 2
            ;;
    esac
    check='import importlib.util as u
missing = any(u.find_spec(n) is None for n in ("paddle", "paddleocr"))
raise SystemExit(missing)'
    packages_present=0
    if "${cli[@]}" python -c "${check}" >&2; then
        packages_present=1
    fi
    if [[ "${packages_present}" == 0 && "${install_ocr}" == 0 ]]; then
        msg='Install PaddleOCR and the CPU or CUDA PaddlePaddle package.'
        printf '%s\n' "${msg}" >&2
        exit 1
    fi
    if [[ "${install_ocr}" == 1 ||
          ( "${install_ocr}" == auto && "${packages_present}" == 0 ) ]]; then
        ocr_device="$(resolve_ocr_device)"
        if [[ "${is_linux_x86}" == 1 && "${ocr_device}" == cuda ]]; then
            uv sync --extra ocr-gpu >&2
        else
            uv sync >&2
            uv pip install "paddlepaddle>=3.0.0" "paddleocr>=2.9.1" >&2
        fi
        export UV_NO_SYNC=1
    else
        export UV_NO_SYNC=1
    fi
    if [[ "${is_linux_x86}" == 1 ]] && hpi_enabled; then
        hpi_check='import importlib.util as u
missing = u.find_spec("ultra_infer") is None and \
u.find_spec("onnxruntime") is None
raise SystemExit(missing)'
        if ! "${cli[@]}" python -c "${hpi_check}" >/dev/null 2>&1; then
            hpi_device=gpu
            if [[ "$(resolve_ocr_device)" != cuda ]]; then
                hpi_device=cpu
            fi
            if ! uv pip install "pip>=24.0" >&2; then
                printf 'Warning: could not install pip for HPI.\n' >&2
            elif ! uv run --no-sync paddleocr install_hpi_deps \
                "${hpi_device}" >&2; then
                printf 'Warning: PaddleX HPI dependencies are unavailable.\n' \
                    >&2
            fi
        fi
    fi
    if [[ "${DOWNLOAD_OCR_MODELS:-1}" != 0 ]]; then
        download_options=()
        if [[ -n "${profile}" ]]; then
            download_options+=(--ocr-profile "${profile}")
        fi
        if [[ -n "${PADDLEOCR_LANG:-}" ]]; then
            download_options+=(--ocr-lang "${PADDLEOCR_LANG}")
        fi
        if [[ -n "${PADDLEOCR_DET_MODEL_NAME:-}" ]]; then
            download_options+=(--ocr-det-model-name \
                "${PADDLEOCR_DET_MODEL_NAME}")
        fi
        if [[ -n "${PADDLEOCR_REC_MODEL_NAME:-}" ]]; then
            download_options+=(--ocr-rec-model-name \
                "${PADDLEOCR_REC_MODEL_NAME}")
        fi
        if [[ -n "${PADDLEOCR_USE_TEXTLINE_ORIENTATION:-}" ]]; then
            case "${PADDLEOCR_USE_TEXTLINE_ORIENTATION}" in
                true|TRUE|True|1|yes|YES)
                    download_options+=(--ocr-textline-orientation) ;;
                false|FALSE|False|0|no|NO)
                    download_options+=(--no-ocr-textline-orientation) ;;
            esac
        fi
        if [[ -n "${PADDLEOCR_ENABLE_HPI:-}" ]]; then
            case "${PADDLEOCR_ENABLE_HPI}" in
                true|TRUE|True|1|yes|YES)
                    download_options+=(--ocr-enable-hpi) ;;
                false|FALSE|False|0|no|NO)
                    download_options+=(--no-ocr-enable-hpi) ;;
            esac
        fi
        if [[ -n "${DEVICE:-}" ]]; then
            download_options+=(--device "${DEVICE}")
        fi
        if [[ -n "${PADDLEOCR_DEVICE:-}" ]]; then
            download_options+=(--ocr-device "${PADDLEOCR_DEVICE}")
        fi
        "${cli[@]}" python -m commands.cli models download-paddleocr \
            ${download_options[@]+"${download_options[@]}"} >&2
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
