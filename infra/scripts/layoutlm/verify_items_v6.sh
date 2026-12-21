#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
export PYTHONUNBUFFERED=1
mkdir -p data/interim
run="$(mktemp -d "$PWD/data/interim/items-v6.XXXXXX")"
printf 'Run directory: %s\n' "$run"
cli=(uv run --locked)
if [[ -f .env ]]; then
    cli+=(--env-file .env)
fi
cli+=(python -m commands.cli)

# Download the published checkpoint, processor and split manifest.
"${cli[@]}" models download \
    --name "${VERIFY_MODEL_NAME:-layoutlmv3-items-best}" \
    --destination-path "$run/model" 2>&1 | tee "$run/model-download.log"
if [[ ! -s "$run/model/split_manifest.csv" ]]; then
    echo "The published model has no split manifest." >&2
    exit 1
fi

# The raw bundle includes the official split, OCR, annotations and PDFs.
"${cli[@]}" datasets download clearml \
    --dataset-id "${RAW_ID:-1b154ac732494dd580f0b3544b7ea5aa}" \
    --destination-path "$run/docile" 2>&1 | tee "$run/dataset-download.log"

"${cli[@]}" preprocess layoutlm \
    --source-path "$run/docile/raw.parquet" \
    --output-path "$run/items.parquet" \
    --use-snapped-boxes --no-xy-cut --line-items-only \
    --min-word-coverage 0.5 --classifier-mode grouped \
    2>&1 | tee "$run/preprocess.log"

# Compare both policies on validation. Score the saved policy on test.
"${cli[@]}" evaluate layoutlm \
    --skip-test-on-validation-reject \
    --items-v6-raw "$run/docile/raw.parquet" \
    --checkpoint-path "$run/model/best.pt" \
    --dataset-path "$run/items.parquet" \
    --images-path "$run/images" \
    --output-dir "$run/output" \
    --diagnostic-dir "$run/diagnostics" \
    --line-items-only --use-official-split --random-seed 42 \
    --max-length-tokens 512 --window-stride 128 --min-word-coverage 0.5 \
    --batch-size "${BATCH_SIZE:-16}" --dataloader-num-workers "${WORKERS:-4}" \
    --max-visualizations 0 --device "${DEVICE:-cuda}" \
    2>&1 | tee "$run/evaluate.log"

printf 'Validation reports: %s\n' "$run/output/validation"
if [[ -f "$run/output/test_metrics.json" ]]; then
    printf 'Test metrics: %s\n' "$run/output/test_metrics.json"
else
    echo "Test metrics: skipped (validation trial rejected)"
fi

# Run the original two-export comparison when the frozen reports are available.
if [[ -n "${FROZEN_RUNS_DIR:-}" ]]; then
    frozen="$FROZEN_RUNS_DIR/layoutlm_items_v3_20261217_193902"
    repeat="$FROZEN_RUNS_DIR/layoutlm_items_v3_20261218_120411"
    mkdir "$run/frozen"
    "${cli[@]}" evaluate validation-inputs \
        --manifest "$repeat/output/split_manifest.csv" \
        --raw-parquet "$run/docile/raw.parquet" \
        --words "$repeat/diagnostics/word_predictions.csv" \
        --epoch 10 --output "$run/frozen/validation-inputs.json"
    for source_dir in "$frozen" "$repeat"; do
        replay=(
            "${cli[@]}" evaluate validation-replay
            --manifest "$source_dir/output/split_manifest.csv"
            --export "$source_dir/diagnostics/document_predictions.jsonl"
            --prediction-contract "$source_dir/diagnostics/prediction_contract.json"
            --preserve-single-anchor-descriptions
        )
        "${replay[@]}" --control split \
            --output "$run/frozen/${source_dir##*/}-preserve.json"
        "${replay[@]}" --control preserve --omit-confirmed-net-amount \
            --output "$run/frozen/${source_dir##*/}-trial.json"
    done
    printf 'Frozen replay reports: %s\n' "$run/frozen"
fi
