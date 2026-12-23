#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    printf 'Usage: %s <pdf_path_or_docile_test_id> [model_name]\n' "$0" >&2
    exit 2
fi

default_model="${INFERENCE_MODEL_NAME:-layoutlmv3-items-best}"
export INFERENCE_MODEL_NAME="${2:-${default_model}}"
export INFERENCE_BODY_MODEL_NAME=
export INFERENCE_ITEMS_MODEL_NAME=
export LAYOUTLM_OUTPUT_SUFFIX=_items
export LAYOUTLM_ITEMS_ONLY=1
exec bash "$(dirname "$0")/predict.sh" "$1"
