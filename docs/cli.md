# CLI reference

[Back to OCR](../README.md)

Run commands from the project root with `uv run python -m commands.cli`.
Use `.env.sample` as a reference for environment settings.
Paths in the examples are relative to the project root.

See the [metrics guide](metrics.md) for score definitions, worked examples,
and guidance on how to compare model results.

Each example below includes every compatible command-specific option with a
representative value; mutually exclusive alternatives are listed separately.
Options are optional and override their environment or configuration
defaults. Boolean options take no value: use `--option` to enable a setting and
`--no-option` to disable it. `--help` (or `-h`) shows help without running the
command:

```sh
uv run python -m commands.cli --help
uv run python -m commands.cli datasets download docile --help
```

## Download DocILE archives

The download command saves and validates source ZIP archives. It does not extract
files, convert annotations, order OCR words, or write a training DataFrame. Existing
valid archives are reused. Defaults use the `DOCILE_` environment prefix.
Obtain a DocILE access token first; set `DOCILE_TOKEN` in `.env` or use `--token`.

```sh
uv run --env-file .env python -m commands.cli datasets download docile \
  --destination-path ./data/raw/docile \
  --split trainval \
  --minimum-archive-bytes 100000000
```

| Option | Meaning |
| --- | --- |
| `--token` | Access token; defaults to `DOCILE_TOKEN`. |
| `--destination-path` | Directory for downloaded ZIP archives. |
| `--split` | `train`, `val`, or `trainval` downloads `annotated-trainval.zip`; `test` downloads `test.zip`. |
| `--minimum-archive-bytes` | Minimum accepted archive size in bytes; must be nonnegative. |

The command prints the absolute archive directory. It keeps the ZIP files.

## Load raw DocILE Parquet

After downloading, load the selected split into a raw Parquet file:

```sh
uv run --env-file .env python -m commands.cli datasets load docile \
  --source-path ./data/raw/docile \
  --output-path ./data/raw/docile.parquet \
  --split trainval
```

| Option | Meaning |
| --- | --- |
| `--source-path` | Local ZIP or extracted-file directory; defaults to `DOCILE_DESTINATION_PATH`. |
| `--output-path` | Raw `.parquet` file; defaults to `DOCILE_OUTPUT_PATH`. |
| `--split` | `train`, `val`, `trainval` (default), or `test`. |

The loader extracts local archives when needed. It stores one row per document:
`document_id`, `ocr_data`, `json_data`, `pdf_path`, and available official `split`
metadata. OCR and annotations are stored as JSON strings with their original
values and structure. This step does not apply corrections, select geometry,
order words, or convert field names. PDFs remain separate files.
The command prints the absolute raw file path and does not download data.

## Preprocess documents for a model

Use `preprocess bert` or `preprocess layoutlm` with the raw Parquet file.
PipeFunc applies optional corrections, flattens OCR words, converts annotations,
orders words by visual row and optional XY-cut, rebuilds text offsets, runs the selected
model rules, and saves accepted documents with prepared records.
The command does not access the original JSON files or initialize a model.

```sh
uv run --env-file .env python -m commands.cli preprocess bert \
  --source-path ./data/raw/docile.parquet \
  --output-path ./data/interim/docile-bert.parquet \
  --use-snapped-boxes \
  --corrections-path ""
```

| Option | Meaning |
| --- | --- |
| `--source-path` | Raw local Parquet or `clearml://<id>/raw.parquet`; defaults to `DOCILE_SOURCE_PATH`, falling back to `DOCILE_OUTPUT_PATH` when empty. |
| `--output-path` | Export `.parquet` or `.csv`; defaults to `BERTPYTORCH_DATASET_PATH` or `LAYOUTLM_DATASET_PATH`. |
| `--use-snapped-boxes` / `--no-use-snapped-boxes` | Select snapped geometry when available (default), or original geometry. |
| `--corrections-path` | Reviewed annotation correction manifest; `""` preserves original labels. |
| `--line-items-only` | LayoutLM: select item cells, column headers, and table footers. Default: invoice body. |
| `--line-items-only` / `--no-line-items-only` | BERT: select item or body annotations; defaults to `BERTPYTORCH_LINE_ITEMS_ONLY`. |
| `--min-word-coverage` | LayoutLM: required word-area coverage; defaults to `LAYOUTLM_MIN_WORD_COVERAGE`. |
| `--xy-cut` / `--no-xy-cut` | Enable or disable block reading order. Default: enabled for invoice body; disabled for line items. |

BERT invoice-body preprocessing applies XY-cut before it creates character spans.
It keeps the OCR text and word offsets aligned. BERT line-item preprocessing
keeps horizontal row order so item descriptions and amounts stay together.
Use `--no-xy-cut` for a body-ordering comparison. LayoutLM item preprocessing
keeps horizontal row order. The item model uses predicted headers and footers
to find table regions.

For LayoutLM, use `preprocess layoutlm`. Use a separate output file for each
model and for BERT items. The exports contain model-specific records and settings.
Training reuses those records and checks that the settings match.

```sh
uv run --env-file .env python -m commands.cli preprocess layoutlm \
  --source-path ./data/raw/docile.parquet \
  --output-path ./data/interim/docile-layoutlm.parquet \
  --min-word-coverage 0.5
```

For an item model, set a separate output path and add
`--line-items-only --no-xy-cut --classifier-mode grouped`. The output is
for an item run and contains item cells, column headers, and table footer
labels.

The command prints progress, elapsed times, accepted and rejected document counts,
the rejection percentage, and at most three rejection categories. It saves full
rejection details beside the export as `<output-stem>_rejected.csv`. Only accepted
documents enter the export. If every document fails, the command saves the report
and exits with an error. Messages are flushed to stdout for terminal and `tee`
logs. The last stdout line is the absolute export path.

The raw file stays unchanged. Matching input and output paths are rejected.
Set each model's dataset path to its corresponding export. Older common-only
exports can still be used; training then runs model preparation itself.
See [preprocessing](preprocessing.md).

## Cache DocILE page images

After loading raw DocILE Parquet, render its PDF pages into the image
cache used by LayoutLM training:

```sh
uv run python -m commands.cli datasets cache-images docile \
  --dataset-path ./data/raw/docile.parquet \
  --images-path ./data/interim/docile_images
```

| Option | Meaning |
| --- | --- |
| `--dataset-path` | Raw or processed `.parquet`, or processed `.csv`, containing `document_id` and `pdf_path`; defaults to `DOCILE_SOURCE_PATH`, falling back to `DOCILE_OUTPUT_PATH` when empty. |
| `--images-path` | Cache directory; defaults to `LAYOUTLM_IMAGES_PATH`. |

The command renders every page, including pages without selected field labels,
at 150 DPI. Images use the existing converter's
`dpi_150/<document_id>/page_0000.png` naming scheme and are reused by training.
Existing images are loaded without rendering them again, so interrupted runs can
be restarted. The source PDFs must be available at their stored paths. A failed
document stops the command with its ID and PDF path; completed cache entries remain.
The command prints the absolute cache directory when it finishes. It does not
download data, run OCR, or load a model.

## Upload and download ClearML datasets

See [ClearML datasets](clearml_datasets.md) for the full parent and child workflow
and portable PDF paths.

```sh
uv run --env-file .env python -m commands.cli datasets upload docile \
  --dataset-path ./data/raw/docile.parquet \
  --project ocr --name docile-trainval-raw --output-uri ""

uv run --env-file .env python -m commands.cli datasets upload docile-preprocessed \
  --dataset-path ./data/interim/docile-bert.parquet \
  --parent-id "$RAW_ID" --project ocr --name docile-trainval-preprocessed

uv run --env-file .env python -m commands.cli datasets upload docile-images \
  --parent-id "$PREPROCESSED_ID" --images-path ./data/interim/docile_images \
  --project ocr --name docile-trainval-images --output-uri ""

uv run --env-file .env python -m commands.cli datasets download clearml \
  --dataset-id "$IMAGES_ID" --destination-path ./data/docile-bundle

uv run --env-file .env python -m commands.cli datasets download clearml \
  --dataset-id "$RAW_ID" --destination-path ./data/raw/docile-clearml
```

| Command or option | Meaning |
| --- | --- |
| `upload docile --dataset-path` | Raw Parquet and its referenced PDFs; default: `DOCILE_OUTPUT_PATH`. |
| `upload docile-preprocessed --dataset-path` | Existing processed Parquet; default: `BERTPYTORCH_DATASET_PATH`. |
| `upload docile-preprocessed --parent-id` | Required finalized parent with raw data and PDFs. |
| `upload docile-images --parent-id` | Required finalized parent with raw data and PDFs; can include processed data. |
| `upload docile-images --images-path` | Complete cache with `dpi_150/`; default: `LAYOUTLM_IMAGES_PATH`. |
| `--project` | Dataset project; default: `CLEARML_DATASET_PROJECT`, or `ocr`. |
| `--name` | Required name for the new dataset. |
| `--output-uri` | Upload storage; default: `CLEARML_DATASET_OUTPUT_URI`. Empty uses ClearML default storage. |
| `download clearml --dataset-id` | Required exact finalized dataset ID. |
| `download clearml --destination-path` | Required new or empty directory. |

Uploads print finalized IDs. Set `RAW_ID`, `PREPROCESSED_ID`, and `IMAGES_ID`
to the corresponding IDs. Downloads print the destination directory; SDK progress
logs can also appear. Upload commands store existing files without running
preprocessing. Preprocessing continues to read and write local Parquet files.
The download command gets the finalized dataset by ID and uses ClearML's writable
local-copy method. See [ClearML dataset access](https://clear.ml/docs/latest/docs/clearml_data/clearml_data_sdk/#accessing-datasets).

A child download includes inherited files: `raw.parquet`, `pdfs/`, optionally
`preprocessed.parquet`, and `images/`. Uploaded Parquet copies store relative PDF
paths. Download converts these to absolute paths in the local copies so existing
preprocessing, caching, and training commands can use them directly.

## Load inputs from ClearML datasets

Existing input options accept a local path or an explicit dataset reference:

```sh
uv run --env-file .env python -m commands.cli preprocess bert \
  --source-path "clearml://$RAW_ID/raw.parquet" \
  --output-path ./data/interim/docile-bert.parquet

uv run --env-file .env python -m commands.cli train bert \
  --dataset-path "clearml://$BERT_ID/preprocessed.parquet"

uv run --env-file .env python -m commands.cli pipeline layoutlm \
  --dataset-path "clearml://$LAYOUTLM_ID/preprocessed.parquet" \
  --images-path "clearml://$IMAGES_ID/images"
```

The Parquet and image IDs can refer to sibling datasets. Both must use matching
documents and dataset versions. `preprocess layoutlm`, `train layoutlm`,
`pipeline bert`, and the BERT debug dataset input support the same source format.
`datasets cache-images docile --dataset-path` accepts raw or processed references;
its `--images-path` is still a local output directory.

Set `DOCILE_SOURCE_PATH=clearml://<raw-dataset-id>/raw.parquet` in `.env`
to reuse the same raw input for preprocessing and image caching. Their explicit
`--source-path` and `--dataset-path` options override this default. Empty
`DOCILE_SOURCE_PATH` falls back to `DOCILE_OUTPUT_PATH`. Keep the latter local:
it is the destination used by `datasets load docile`. That command's
`--source-path` still means the local archive directory.

Preprocessing output and newly rendered image-cache output must be local paths.
If model input settings point to ClearML, supply a local `--output-path` for
preprocessing and a local `--images-path` for image rendering.

The source loader resolves finalized datasets through the ClearML SDK cache.
It updates PDF paths in memory and leaves cached files unchanged. Preprocessing
still receives a DataFrame and writes a local export. See
[direct ClearML loading](clearml_datasets.md#load-directly-from-clearml) for
configuration, cache behavior, and worker requirements.

## Train BERT with plain PyTorch

Train one model from prepared DocILE Parquet through the PipeFunc pipeline
in `app/pipelines/bert/pipeline.py`. The pipeline splits documents randomly into
80/10/10 partitions, prepares records, trains, reloads the best checkpoint,
evaluates the test partition, and publishes to ClearML. It saves training history,
checkpoint files, test metrics, split membership, and optional validation diagnostics.
Load ClearML credentials with `uv run --env-file .env` when using a `.env` file.
Defaults use the `BERTPYTORCH_` environment prefix, except `--random-seed` uses
`RANDOM_SEED`.

```sh
uv run python -m commands.cli train bert \
  --dataset-path ./data/interim/docile-bert.parquet \
  --result-filename ./data/interim/docile-bert \
  --diagnostic-dir ./data/interim/bert_diagnostics \
  --checkpoint-dir ./data/interim/bert_pytorch_checkpoint \
  --model-name google-bert/bert-base-uncased \
  --batch-size 16 \
  --num-epoch 5 \
  --max-length-tokens 512 \
  --learning-rate 2e-5 \
  --weight-decay 0.01 \
  --random-seed 42 \
  --no-line-items-only
```

| Option | Meaning |
| --- | --- |
| `--dataset-path` | Existing prepared dataset file. |
| `--result-filename` | Training-history path; its extension is replaced with `.csv`. |
| `--diagnostic-dir` | Per-epoch diagnostic output directory; `""` disables diagnostics. |
| `--checkpoint-dir` | Directory for best weights, tokenizer, label schema, and saved evaluation inputs. |
| `--model-name` | Hugging Face checkpoint used to initialize the model. |
| `--batch-size` | Token windows per training or evaluation batch. |
| `--num-epoch` | Number of training epochs. |
| `--max-length-tokens` | Maximum tokens per document window. |
| `--learning-rate` | Optimizer learning rate. |
| `--weight-decay` | Optimizer weight-decay coefficient. |
| `--random-seed` | Seed for reproducible data splits and training. |
| `--line-items-only` / `--no-line-items-only` | Train only DocILE item descriptions, quantities, gross unit prices, and gross amounts, or train invoice fields (default). |

Use `--line-items-only` with an export created by `preprocess bert
--line-items-only` to train an item model in a separate run. Give the item export
its own file path. The default trains invoice fields.

## Train LayoutLMv3

The command runs `LayoutLMTrainingPipeline(params).run()` from
`app/pipelines/layoutlm/pipeline.py`. It splits documents, prepares page labels,
builds image/text windows, trains, restores the checkpoint selected by the
configured validation score, and evaluates the held-out test split.
Evaluation reloads the checkpoint from disk. After evaluation succeeds, the
publication step uploads the model and run artifacts to ClearML and the pipeline
returns the ClearML model ID. Configure ClearML credentials before running it.
It saves `history.csv`, `test_metrics.json`, `config.json`, `split_manifest.csv`,
per-split rejection CSVs, and tokenizer/image-processor settings under
`--output-dir`. The checkpoint and image cache use their own configured paths.

The default uses the official DocILE partitions when they are available and
groups validation documents by vendor. Use the same saved document membership
when comparing experiments. To list options:

```sh
uv run python -m commands.cli train layoutlm --help
```

All defaults use the `LAYOUTLM_` environment prefix and can be set in `.env`.
Each setting is also exposed as a CLI option:

```sh
uv run python -m commands.cli train layoutlm \
  --dataset-path ./data/interim/docile-layoutlm.parquet \
  --model-name microsoft/layoutlmv3-base \
  --output-dir ./data/interim/layoutlm_experiment \
  --checkpoint-path ./data/interim/layoutlm_experiment/best.pt \
  --images-path ./data/interim/docile_images \
  --num-epoch 20 \
  --batch-size 16 \
  --max-length-tokens 512 \
  --learning-rate 2e-5 \
  --weight-decay 0.02 \
  --warmup-ratio 0.1 \
  --min-word-coverage 0.5 \
  --dataloader-num-workers 0 \
  --random-seed 42 \
  --device auto
```

| Option | Meaning |
| --- | --- |
| `--dataset-path` | Prepared DocILE data with OCR words, boxes, annotations, and PDF paths. |
| `--document-ids` | Space-separated document IDs. Select whole documents and retain all their pages and windows. |
| `--overfit` / `--no-overfit` | Reuse selected documents for training and validation. Default: disabled. Requires `--document-ids`. |
| `--model-name` | Initial Hugging Face LayoutLMv3 checkpoint. |
| `--output-dir` | Directory for history and reports. |
| `--diagnostic-dir` | Optional per-epoch validation diagnostics. Empty disables inspection (default). |
| `--checkpoint-path` | Best-validation checkpoint file; independent of `--output-dir`. |
| `--initial-checkpoint` | Existing LayoutLM `best.pt` weights. Empty starts from the pretrained backbone. The optimizer and learning-rate schedule start fresh. |
| `--early-stopping-patience` | Stop after this many epochs without a higher validation selection score. Zero disables early stopping. Tied scores count as no improvement. |
| `--images-path` | Directory for cached PDF page images. |
| `--num-epoch` | Maximum epochs for this run. With `--initial-checkpoint`, these are additional epochs. |
| `--batch-size` | Token windows per training or evaluation batch. |
| `--max-length-tokens` | Window length including special tokens, between 4 and 512. |
| `--learning-rate` | Positive peak AdamW learning rate. |
| `--weight-decay` | Nonnegative weight decay for the optimizer's decay parameter groups. |
| `--warmup-ratio` | Fraction of optimizer steps for warmup, from 0 inclusive to 1 exclusive. |
| `--min-word-coverage` | Minimum annotation coverage of an OCR word, greater than 0 and at most 1. |
| `--dataloader-num-workers` | Nonnegative number of data loader worker processes. |
| `--random-seed` | Seed for data splitting and training. |
| `--device` | `auto`, `cpu`, `cuda`, or `mps`. |
| `--classifier-mode` | BIO head layout: `single`, `independent`, or `grouped` (default). |
| `--line-items-only` | Train the grouped item cell and table boundary schema. Default: invoice body. Use an item export from `preprocess layoutlm --line-items-only`. |
| `--classifier-lr-multiplier` | Classifier learning rate relative to the backbone rate (default: `2.5`). |
| `--background-weight` | Override the `O` loss weight for every head. Defaults to `1.0` for line items and `0.60` for Invoice Body (`(0.60, 0.60, 0.60)` across grouped heads). |
| `--checkpoint-metric` | Checkpoint score: `entity_f1` or `document_hybrid` (default: `document_hybrid`). |
| `--use-crf` / `--no-use-crf` | Enable or disable the grouped BIO CRF loss and decoder. New grouped runs enable it by default. Continued runs use the saved mode unless an explicit flag overrides it. |
| `--o-bias HEAD0 HEAD1 HEAD2` | Subtract one bias from the `O` emission of each grouped CRF head. The default uses the checkpoint setting when one exists. |
| `--min-selection-confidence` | Minimum candidate confidence for document field selection (default: `0.35` for a new run). |
| `--calibrate-validation` | Tune grouped CRF `O` biases and document selection confidence on the validation split before final scoring. Disabled by default. |
| `--validation-only` | Train on the training split, score the selected checkpoint on validation, and end with `validation_metrics.json` before held-out scoring or publication. |
| `--save-last-checkpoint` | Write `--output-dir/last.pt` after each completed epoch. Disabled by default. |
| `--save-epoch-checkpoints` | Write `--output-dir/checkpoints/epoch_XX.pt` after each completed epoch. Disabled by default. |
| `--max-visualizations` | Maximum diagnostic page overlays per inspection (default: `16`). |
| `--window-stride` | Maximum token pieces shared by adjacent windows (default: `128`). |
| `--use-official-split` / `--no-use-official-split` | Use official DocILE partitions and vendor-grouped validation when available (default: enabled). |
| `--classifier-dropout` | Dropout probability before the classifier head (default: `0.2`). |
| `--bbox-jitter` | Training-only uniform `0..1000` box jitter in grid units; `0` disables jitter (default: `8`). |
| `--lr-scheduler` | Learning-rate decay schedule after warmup: `cosine` (default) or `linear`. |

The hybrid checkpoint score is `0.50 * entity_f1 + 0.15 * macro_entity_f1 +
0.20 * spatial_occurrence_f1 + 0.15 * normalized_document_accuracy`. It uses
entity F1 when document metrics are unavailable. Early stopping uses the
selected score.

For item runs, `document_hybrid` uses `0.45 * entity_f1 + 0.20 *
spatial_occurrence_f1 + 0.35 * bipartite_row_f1_2d`. Item reports include
`numeric_columns_entity_f1`, `item_description_f1`,
`item_description_mean_anls`, `bipartite_row_f1_2d`, table region IoU,
and row error counts. The saved checkpoint records `line_items_only`.

With `--calibrate-validation`, the command reads validation windows once to
select one `O` bias per grouped CRF head. It then selects a document confidence
threshold from validation predictions. It saves the selected settings in
`best.pt` and `--output-dir/validation_calibration.json` before the held-out
test evaluation. The calibration step requires a grouped CRF checkpoint.
With a diagnostic directory, validation reports are saved there and held-out
test reports are saved in its `test/` subdirectory. Page overlays use the
cached page images. With a model debug directory, test attribution output is
saved in its `test/` subdirectory.

New grouped runs and grouped preprocessing use label schema v3. This schema
adds only `other_fields.amount_total_net` and `other_fields.amount_due` as
auxiliary labels. When the input Parquet has an older grouped schema with
matching public fields and preprocessing settings, training preparation rebuilds
the labels from the stored annotations.

### Evaluate a saved LayoutLM checkpoint

Use `evaluate layoutlm` to load a saved `best.pt`, prepare the official split,
and score the held-out test documents. The command copies the source checkpoint
to `--output-dir/best.pt`, so calibration does not change the source file. It
prints the path to the test metrics. It does not train a model.

```sh
uv run --env-file .env python -m commands.cli evaluate layoutlm \
  --checkpoint-path ./data/interim/layoutlm_grouped_v4_continued_20261213_132748/output/best.pt \
  --dataset-path ./data/interim/docile-layoutlm-grouped-v4.parquet \
  --images-path ./data/docile-images-bundle/images \
  --output-dir ./runs/layoutlm-v4c-stage6/output \
  --diagnostic-dir ./runs/layoutlm-v4c-stage6/diagnostics \
  --calibrate-validation \
  --batch-size 16 \
  --dataloader-num-workers 4 \
  --device cuda
```

`--checkpoint-path`, `--dataset-path`, `--images-path`, and `--output-dir`
select the input checkpoint, prepared data, page image cache, and output
directory. Set `--diagnostic-dir` to save document predictions and the
`prediction_contract.json` file. `--calibrate-validation` reads validation
labels only. It saves `validation_calibration.json` and updates the copied
checkpoint before the held-out test pass. You can set `--o-bias` to three
values and `--min-selection-confidence` to one value. If you omit them, the
command loads saved checkpoint values. An explicit value overrides the saved
value before calibration. `--max-length-tokens`, if set, must match the
checkpoint. `--batch-size` (default: `16`), `--dataloader-num-workers`
(default: `0`), and `--device` (default: `auto`) control evaluation resources.

Set `--line-items-only` to require an item checkpoint. The command also
detects item mode from a saved item checkpoint. Set `--publish-clearml` to
publish the copied checkpoint and evaluation artifacts. This requires the
source run's `history.csv`, `config.json`, `split_manifest.csv`, and
`processor/`. When calibration runs, publication includes
`validation_calibration.json`.

Run `./infra/scripts/layoutlm/evaluate_body.sh` to calibrate, evaluate, and publish the existing
`layoutlm_grouped_v6_20261215_105556` checkpoint. Set `RUN_DIR`,
`CHECKPOINT_PATH`, `DATASET_PATH`, `IMAGES_PATH`, `OUTPUT_DIR`, or
`DEVICE` to change its inputs and output.

### Download a ClearML model

Use the model ID from the ClearML model registry to pin a checkpoint.
Choose a new local directory for the bundle.

```sh
uv run python -m commands.cli models download \
  --model-id "$MODEL_ID" --destination-path ./models/invoice
```

The command saves `best.pt`, `processor/`, `model-id`, and the split
manifest when available. Pass `--checkpoint-dir ./models/invoice` to
`predict layoutlm` to use the bundle. To look up a published model by
name, use `--name layoutlmv3-items-best --project ocr` in place of
`--model-id`.

### Predict with LayoutLM

Run `predict layoutlm` to extract body fields, line items, or both from a PDF.

```sh
uv run python -m commands.cli predict layoutlm --pdf invoice.pdf
uv run python -m commands.cli predict layoutlm --pdf invoice.pdf \
  --checkpoint-dir ./model --output ./predictions/invoice.json \
  --trace-output ./predictions/invoice-trace.json

./infra/scripts/layoutlm/predict.sh invoice.pdf
./infra/scripts/layoutlm/predict.sh 00e58b2b6e264f0e9c6e72d9.pdf

./infra/scripts/layoutlm/predict_items.sh invoice.pdf
```

The prediction wrappers are self-bootstrapping. On Debian or Ubuntu they
install missing `libgl1`, `libgomp1`, and GLib runtime packages with APT when
`INSTALL_LINUX_PACKAGES=auto` (default). Set `INSTALL_LINUX_PACKAGES=1` to
force the APT installation or `0` to disable it. Missing PaddlePaddle,
PaddleOCR, PaddleX HPI plugins, ClearML checkpoints, ClearML datasets, and
PaddleOCR model weights are downloaded or installed before inference. Set
`INSTALL_OCR_PACKAGES=auto|1|0` and `DOWNLOAD_OCR_MODELS=0|1` to control that
bootstrap. The scripts set `UV_NO_SYNC=1` after preparing the environment so
`uv run` preserves the OCR packages. They require root or `sudo` for APT, and
they need ClearML credentials before the first published-model download.

```sh
DEVICE=cuda ./infra/scripts/layoutlm/predict.sh invoice.pdf
PADDLEOCR_PROFILE=mobile_fast ./infra/scripts/layoutlm/predict.sh invoice.pdf
```

Use `PADDLEOCR_PROFILE=default|server_fast|mobile_fast` to select OCR
defaults. `mobile_fast` uses `200` DPI and `PP-OCRv5_mobile_det` with
`PP-OCRv5_mobile_rec`; `server_fast` keeps `300` DPI and server models.
Explicit `--ocr-*` flags always override profile defaults. The shell wrappers
forward caller environment fields as explicit flags, so those fields also
override the selected profile. `.env` entries for profile-managed fields do
not override a non-default `PADDLEOCR_PROFILE`. Run `models download-paddleocr`
to pre-download the configured PaddleOCR weights without running inference:

```sh
uv run --env-file .env python -m commands.cli models download-paddleocr \
  --ocr-profile mobile_fast --device cuda
```

`--ocr-profile` on `predict layoutlm` and `predict mt5` accepts the same
values. Explicit `--render-dpi`, `--ocr-textline-orientation`,
`--ocr-det-model-name`, `--ocr-rec-model-name`, and `--ocr-enable-hpi` flags
always win over the selected profile.

The Python command prints JSON to stdout by default. Use `--output` to
write a file atomically. Result metadata includes the model IDs, render DPI,
and the `layoutlm-inference-v2` prediction contract. Monetary amounts in
`subtotal.tax`, `subtotal.total`, `items[*].fields.unit_price`, and
`items[*].fields.total_price` use canonical two-decimal strings without
currency markers. `subtotal.currency` contains an uppercase ISO-4217 code
when an explicit code is present, the detected symbol (for example `$` or
`€`) when only a symbol is present, or `null` when no currency marker exists.
Use `--trace-output` to save a new diagnostics file with word predictions,
spans before and after the confidence filter, auxiliary spans, table regions,
and an `ocr` block with the OCR source, cache path, cache-hit status, and raw
per-page words with confidence scores.

Runtime options control latency and OCR execution. `--device` sets the
LayoutLM device and also sets `PaddleOCRConfig.DEVICE` when the OCR device is
`auto` and `--ocr-device` is not passed. Use `--ocr-device` to pin OCR to
`cpu` or `cuda` independently. `--cache-images` / `--no-cache-images` select
persistent page PNG caching or in-memory RGB pages. `--warmup-ocr` /
`--no-warmup-ocr` select startup OCR warmup. `--fp16` / `--no-fp16` select
CUDA FP16 autocast. OCR options include `--ocr-textline-orientation` /
`--no-ocr-textline-orientation`, `--ocr-det-model-name`,
`--ocr-rec-model-name`, and `--ocr-enable-hpi` / `--no-ocr-enable-hpi`.

PDF text extraction has two tiers. In the default `auto` mode,
`PdfDigitalTextExtractor` reads vector words directly with PyMuPDF when a page
is eligible. A page is eligible when it has at least 10 words, its largest
clipped raster image covers less than 25% of the page, its summed clipped
raster images cover less than 35% of the page, and at most 2% of its tokens
contain U+FFFD or ASCII control characters. These guards reject scanned pages
with legacy OCR overlays. Eligible pages report `source="pymupdf"`.
Ineligible pages use `PaddleOCRDetector` and report `source="paddleocr"`.
Hybrid PDFs merge both sources in page order and report
`ocr_source="hybrid"`; all-digital and all-OCR documents report `"pymupdf"`
and `"paddleocr"`. Rotated pages use upright normalized boxes that align with
rendered images. `--pdf-text-mode` selects `auto` (default), `ocr_only`
(disable the fast path), or `digital_only` (bypass the word-count and raster
guards but keep the garbled-token guard and skip startup OCR warmup).
`--digital-render-dpi` (default `150`) sets the LayoutLM render resolution for
digital pages, and `--digital-min-words` (default `10`) sets the minimum
vector word count. The coverage limits use
`INFERENCE_DIGITAL_MAX_SINGLE_IMAGE_COVERAGE` (`0.25`) and
`INFERENCE_DIGITAL_MAX_TOTAL_IMAGE_COVERAGE` (`0.35`).

PaddleOCR batching and fallback settings include `--ocr-rec-batch-size`
(default `32`), `--ocr-det-limit-side-len` (default `960`), and
`--ocr-precision` (`fp16` default or `fp32`). `PADDLEOCR_PRECISION` applies
only on CUDA. `PaddleWordSplitter` regroups sub-word `return_word_box` pieces
into whitespace-delimited `rec_texts` tokens with union bounding boxes, so
amounts such as `$3,966.00` and `1,586.40` stay intact. Missing or divergent
sub-word characters fall back to the existing box behavior.

For warm multi-PDF runs, pass repeated `--pdf` options or `--pdf-dir DIR` and
write one result per invoice with `--output-dir DIR`. Use `--trace-dir DIR`
for matching trace files. The service loads its models once for the whole
batch. Add `--benchmark-output timings.jsonl` to create a new JSONL file with
`record_type="startup"`, one `record_type="invoice"` record per PDF, and a
final `record_type="summary"` record when the batch closes. Invoice records
include `steps_ms` and per-step `steps` with component names, roles, and
elapsed milliseconds. The summary includes `mean_invoice_ms`,
`p50_invoice_ms`, `p95_invoice_ms`, `mean_steps_ms`, `source_counts`, and
`source_mean_invoice_ms`. The source fields group document counts and mean
latency by `ocr_source` (`pymupdf`, `paddleocr`, and `hybrid`) and default
to `{}` on an empty run.

To send the same timing hooks to Prometheus in a consumer service, pass an
`InferenceObserver` to `LayoutLMInferenceService.from_settings`.
`on_step` receives each `StepTiming`; `on_invoice` receives each
`InvoiceBenchmarkRecord`. Keep metric labels on `component`, `step`, `mode`,
and cache-hit status instead of on `document_id` to limit cardinality.

A local checkpoint directory must
contain `best.pt` and `processor/`. It takes precedence over published model
names. Use `--refresh-model` to fetch a current published model and
`--refresh-ocr` to run OCR again on cached pages.

The scripts accept a local PDF path, a DocILE test document ID, or that ID
with `.pdf` appended. An existing PDF path takes precedence unless you set
`OCR_SOURCE=docile`. For a DocILE input, the scripts download the test bundle
if necessary. `predict.sh` downloads missing body and line-item bundles
from ClearML before it checks the input files. Later runs reuse the caches.
The defaults are `layoutlmv3-body-best` and `layoutlmv3-items-best`.
If the default body model is not published in `ocr`, inference also checks
`ocr/.pipelines/layoutlm-body-training`. Set `INFERENCE_BODY_MODEL_NAME`
or `INFERENCE_ITEMS_MODEL_NAME` to use different models.
`predict_items.sh` defaults to `layoutlmv3-items-best` and accepts a model
name as its second argument. Set `MODEL_DIR` to use a local checkpoint
directory. `predict.sh` also forwards `INFERENCE_CACHE_IMAGES`,
`INFERENCE_WARMUP_OCR`, `INFERENCE_USE_FP16`,
`INFERENCE_PDF_TEXT_MODE`, `INFERENCE_DIGITAL_RENDER_DPI`,
`INFERENCE_DIGITAL_MIN_WORDS`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION`,
`PADDLEOCR_DET_MODEL_NAME`, `PADDLEOCR_REC_MODEL_NAME`,
`PADDLEOCR_REC_BATCH_SIZE`, `PADDLEOCR_DET_LIMIT_SIDE_LEN`,
`PADDLEOCR_PRECISION`, and `PADDLEOCR_ENABLE_HPI` as the matching CLI flags
when they are set. When `INFERENCE_PDF_TEXT_MODE=digital_only`, `predict.sh`
skips the PaddleOCR import pre-check. Pages that fail the garbled-token guard
can still require PaddleOCR. The scripts save JSON as
`<document_id>.json` or
`<document_id>_items.json`, then print the saved file. Set `OUTPUT_PATH`
to change the output path and `TRACE_OUTPUT` to save diagnostics. Set
`BENCHMARK_OUTPUT` to write a new JSONL benchmark file. When the first
argument is a directory, `predict.sh` runs a warm batch with `--pdf-dir`
and writes under `OUTPUT_DIR` (default `./predictions`).

To benchmark the full DocILE test bundle, pass `--docile-test`. To evaluate
the leakage-free internal validation split, pass `--docile-val`. The wrappers
download the bundle from ClearML on the first run, stage the internal
validation PDFs under `${DOCILE_VAL_DATA_DIR:-data/interim/docile-val-clearml/${val_dataset_id}}/val_pdfs`,
and reuse the bundle on later runs. Stage validation PDFs directly with:

```sh
uv run python -m commands.cli datasets stage-pdfs \
  --bundle-dir ./data/interim/docile-val-clearml/$DOCILE_VAL_ID \
  --split val --output-dir ./val_pdfs
```

`datasets stage-pdfs` partitions `raw.parquet` through
`DatasetsSplit.from_source` so `--split val` selects only the internal
validation documents and never the held-out test documents. `--docile-test`
also accepts the configured bundle's `pdfs/` path before it exists. Use a new
benchmark output file and an empty cache for each comparison:

```sh
mkdir -p data/interim
run=$(mktemp -d data/interim/layoutlm-v4.XXXXXX)
UV_NO_SYNC=1 DEVICE=cuda INFERENCE_WARMUP_OCR=true \
  INFERENCE_CACHE_IMAGES=false INFERENCE_CACHE_DIR="$run/cache" \
  OUTPUT_DIR="$run/predictions" BENCHMARK_OUTPUT="$run/timings.jsonl" \
  ./infra/scripts/layoutlm/predict.sh --docile-test
```

The default dataset is `ocr/docile-test-raw`, with ID
`171adfc338fc42b5bc89d03c5f2b1b1a`. `DOCILE_TEST_DATASET_ID` selects a
different version. `DOCILE_TEST_DATA_DIR` selects the local bundle directory.
If a download leaves an incomplete bundle, select a new or empty directory
with `DOCILE_TEST_DATA_DIR` and rerun. The downloader does not overwrite files.
Set `OCR_SOURCE=docile` with a DocILE ID or its PDF name, or pass
`--docile-raw` to the Python command, to use dataset OCR for a parity check.

`INFERENCE_RENDER_DPI=300` controls the shared OCR render by default.
Born-digital pages use `INFERENCE_DIGITAL_RENDER_DPI=150` in LayoutLM.
Install PaddleOCR and the CPU or CUDA PaddlePaddle package when OCR runs.
The saved checkpoint controls the model image size, `224 x 224` for the
frozen checkpoints.

| Setting | Default | Purpose |
| --- | --- | --- |
| `INFERENCE_MODEL_NAME` | `layoutlmv3-body-best` | Select one published model. |
| `INFERENCE_BODY_MODEL_NAME` | Empty | Select the body model for dual inference. |
| `INFERENCE_ITEMS_MODEL_NAME` | Empty | Select the line-item model for dual inference. |
| `INFERENCE_RENDER_DPI` | `300` | Set PDF render resolution from 150 to 600 DPI. |
| `INFERENCE_PDF_TEXT_MODE` | `auto` | Select `auto`, `ocr_only`, or `digital_only` PDF text extraction. |
| `INFERENCE_DIGITAL_RENDER_DPI` | `150` | Set LayoutLM render resolution for born-digital pages from 72 to 600 DPI. |
| `INFERENCE_DIGITAL_MIN_WORDS` | `10` | Set the minimum vector word count for digital pages. |
| `INFERENCE_DIGITAL_MAX_SINGLE_IMAGE_COVERAGE` | `0.25` | Reject pages when the largest clipped raster image reaches this coverage. |
| `INFERENCE_DIGITAL_MAX_TOTAL_IMAGE_COVERAGE` | `0.35` | Reject pages when summed clipped raster coverage reaches this value. |
| `INFERENCE_PROJECT` | `ocr` | Select the ClearML project. |
| `INFERENCE_MODELS_CACHE_DIR` | `./data/interim/models_cache` | Store published checkpoints and processors. |
| `INFERENCE_CACHE_DIR` | `./data/interim/inference_cache` | Store rendered pages and OCR results. |
| `INFERENCE_BATCH_SIZE` | `8` | Set the number of windows per model batch. |
| `INFERENCE_DEVICE` | `auto` | Select the LayoutLM device. |
| `INFERENCE_CACHE_IMAGES` | `true` | Write cached page PNGs. `false` keeps rendered RGB pages in memory. |
| `INFERENCE_WARMUP_OCR` | `false` | Load PaddleOCR and run one dummy pass during startup. |
| `INFERENCE_USE_FP16` | `true` | Use CUDA FP16 autocast for model forward passes. |
| `PADDLEOCR_LANG` | `en` | Select the PaddleOCR language. |
| `PADDLEOCR_MIN_CONFIDENCE` | `0.30` | Set the minimum OCR score. |
| `PADDLEOCR_USE_TEXTLINE_ORIENTATION` | `true` | Classify text-line orientation. |
| `PADDLEOCR_DEVICE` | `auto` | Select the PaddleOCR device. |
| `PADDLEOCR_DET_MODEL_DIR` | Empty | Use a local detection model. |
| `PADDLEOCR_REC_MODEL_DIR` | Empty | Use a local recognition model. |
| `PADDLEOCR_DET_MODEL_NAME` | Empty | Select a PaddleOCR detection model name. |
| `PADDLEOCR_REC_MODEL_NAME` | Empty | Select a PaddleOCR recognition model name. |
| `PADDLEOCR_ENABLE_HPI` | `false` | Enable PaddleOCR high-performance inference. |
| `PADDLEOCR_REC_BATCH_SIZE` | `32` | Set the PaddleOCR recognition batch size. |
| `PADDLEOCR_DET_LIMIT_SIDE_LEN` | `960` | Set the PaddleOCR detection side length from 320 to 4096. |
| `PADDLEOCR_PRECISION` | `fp16` | Set CUDA PaddleOCR precision to `fp16` or `fp32`. |

Set both model names for dual inference. The service uses one attachment
preparation for both models. The PDF text and PaddleOCR settings apply to
both `predict layoutlm` and `predict mt5`. See the
[Python service example](models/layoutlm.md#invoice-inference).

Recommended Kubernetes pod environment settings:

```text
PADDLE_PDX_CACHE_HOME=/opt/models/paddlex
PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
INFERENCE_WARMUP_OCR=true
INFERENCE_CACHE_IMAGES=false
INFERENCE_USE_FP16=true
INFERENCE_DEVICE=cuda
INFERENCE_PDF_TEXT_MODE=auto
INFERENCE_RENDER_DPI=200
INFERENCE_DIGITAL_RENDER_DPI=150
PADDLEOCR_DEVICE=cuda
PADDLEOCR_USE_TEXTLINE_ORIENTATION=false
PADDLEOCR_DET_MODEL_NAME=PP-OCRv5_mobile_det
PADDLEOCR_REC_MODEL_NAME=PP-OCRv5_mobile_rec
PADDLEOCR_REC_BATCH_SIZE=32
PADDLEOCR_PRECISION=fp16
PADDLEOCR_ENABLE_HPI=true
```

Keep `INFERENCE_RENDER_DPI=300` as the default unless validation accepts
`200` with the mobile OCR profile.

### Evaluate line items

Run `./infra/scripts/layoutlm/evaluate_items.sh` to replay frozen `v3`
checkpoint `layoutlm_items_v3_20261217_193902` with
`./data/interim/docile-layoutlm-items-v3.parquet`. Set `RUN_NAME`, `RUN_DIR`,
`CHECKPOINT_PATH`, `DATASET_PATH`, `IMAGES_PATH`, `OUTPUT_DIR`, or `DEVICE` to
change the defaults. Output goes to `${OUTPUT_DIR}/../evaluate.log`. The
script uses the official split, matching window geometry, and full
diagnostics. Set `CALIBRATE_VALIDATION=1` for calibration, `VALIDATION_ONLY=1`
for validation-only selection, or `PUBLISH_CLEARML=1` for held-out scoring
and publication. It writes `prediction_contract.json` with contract version 3 and
`document_fields.csv` with document-level field results. Contract version 3
identifies single-anchor BIO description preservation in the row grouping policy.

#### Replay frozen validation exports

Use the evaluation CLI to replay saved line-item validation exports. The
export needs its sibling `prediction_contract.json`; pass `--prediction-contract`
to use another path. The validator accepts contract v2 (split row grouping)
and v3 (single-anchor description preservation). Use `--control split` to
compare the split policy with preservation on either source. Use
`--control preserve` to compare the preserved policy with the confirmed-net
omission trial. The trial requires `--preserve-single-anchor-descriptions`
and `--omit-confirmed-net-amount`. It accepts neither older omission flags
nor `--description-geometry`. Use `--control saved` to compare with the
declared source policy. Preservation stays disabled by default in the CLI.

```bash
set -euo pipefail
out="$(mktemp -d ./data/interim/items-v6.XXXXXX)"
for run in layoutlm_items_v3_20261217_193902 layoutlm_items_v3_20261218_120411
do
  source="./data/interim/$run"
  replay=(uv run python -m commands.cli evaluate validation-replay
    --manifest "$source/output/split_manifest.csv"
    --export "$source/diagnostics/document_predictions.jsonl"
    --prediction-contract "$source/diagnostics/prediction_contract.json"
    --preserve-single-anchor-descriptions)
  "${replay[@]}" --control split --output "$out/$run-preserve.json"
  "${replay[@]}" --control preserve --omit-confirmed-net-amount \
    --output "$out/$run-trial.json"
done
```

Recall `support` counts parseable, nonempty reference values. `nonempty_support`
also includes references that do not parse; `unparseable_count` reports that
difference. Source contract checks verify that saved rows match the declared
policy before candidate selection. An invalid source fails before selection.
A valid source with a candidate that misses a guardrail produces a report
with the reasons for rejection. The control and candidate numeric summaries
each count rows with a confirmed-net signal in `joint_exposure_by_row_outcome`.

Check both reports against the counts and guardrails in the
[v6 operator runbook](plans/layoutlm-items-v6.md#5-post-implementation-operator-runbook--excluded-from-worker-scope).
Offline replay scores a decoder on saved validation predictions. Input
parity checks exact OCR words and boxes on the same validation cohort and
reports the first discrepancy. Held-out evaluation measures model
predictions on test data.

```sh
uv run python -m commands.cli evaluate validation-inputs \
  --manifest ./data/interim/layoutlm_items_v3_20261218_120411/output/split_manifest.csv \
  --raw-parquet ./data/raw/docile-clearml/raw.parquet \
  --words ./data/interim/layoutlm_items_v3_20261218_120411/diagnostics/word_predictions.csv \
  --epoch 10 --output ./diagnostics/validation-inputs.json
```

After the checkpoint recovery below, run `./infra/scripts/layoutlm/train_items.sh`
once for the final v5 post-plateau run. It reuses
`./data/interim/docile-layoutlm-items-v4.parquet` and creates the export
when needed. It uses `--no-xy-cut`, learning rate `1.5e-5`, ten epochs,
patience `5`, and validation calibration. It writes `best.pt`,
`last.pt`, per-epoch checkpoints, `validation_metrics.json`, and full
diagnostics under `./runs/layoutlm_items_v5_<timestamp>`. Set
`PREPROCESSED_PARQUET` or `RUN_NAME` to change those paths. Set
`BACKGROUND_WEIGHT` to override the line-item default of `1.0`.
The script requires `EXECUTION_MODE=direct` so held-out scoring and
publication wait for the [v5 promotion gate](models/layoutlm.md#line-item-validation-and-reporting).

Run `./infra/scripts/bert/train_items.sh` to train the BERT line-item control
on the same official split and random seed. Its pipeline mode uses the exact
`BertRunMode.LINE_ITEMS` value, `line-items`. It uses
`docile-bert-items-v1.parquet` and writes its checkpoint, diagnostics, and
training history under the run directory. Each command writes
`stage_timings.csv` in its output directory.

Run `./evaluate_v4c.sh` to use the documented `v4_continued` checkpoint with
validation calibration. Set `RUN_DIR`, `CHECKPOINT_PATH`, `DATASET_PATH`,
`IMAGES_PATH`, `OUTPUT_DIR`, or `DEVICE` to change its paths or device. The
default prepared Parquet file must exist. `./infra/scripts/layoutlm/train.sh` prepares the grouped
data and starts a new `layoutlm_grouped_v6_*` run. It uses learning rate
`1.2e-5`, early stopping patience `4`, and validation calibration.

### Continue LayoutLM training

Use the same prepared data, row order, seed, and window length to keep the
document split and validation task fixed. Set a new output directory and
checkpoint path. The source checkpoint remains unchanged.

```sh
uv run --env-file .env python -m commands.cli pipeline layoutlm \
  --initial-checkpoint ./data/interim/previous-run/best.pt \
  --dataset-path ./data/interim/previous-run/preprocessed.parquet \
  --output-dir ./data/interim/continued-run \
  --checkpoint-path ./data/interim/continued-run/best.pt \
  --diagnostic-dir ./data/interim/continued-run/diagnostics \
  --num-epoch 10 \
  --early-stopping-patience 3 \
  --learning-rate 1e-5 \
  --random-seed 42
```

The saved classifier, label schema, field order, and backbone weights are restored.
Training preparation reuses cached labels when the prepared settings match the
restored schema, including an older grouped schema. The saved
processor is used when it is next to the checkpoint; otherwise the saved
backbone name supplies the processor. The configured window length must match
the checkpoint. The optimizer and schedule are new because `best.pt` contains
no optimizer or scheduler state. This continues fine-tuning from saved weights.

An initial validation pass measures the loaded weights on the current split.
Its scores are saved in `initial_metrics.json` and form the checkpoint baseline.
If no later epoch is better, the output `best.pt` keeps these initial weights.
History contains only the additional epochs. For an epoch-10 checkpoint,
`--num-epoch 10` trains epochs 11 through 20, unless early stopping ends the run.
Early stopping saves the last completed history and diagnostics, restores the
best weights, and allows test evaluation and ClearML publication to finish.

### Select LayoutLM documents and test memorization

Both `train layoutlm` and `pipeline layoutlm` accept `--document-ids`.
The loader selects document rows from the prepared Parquet before splitting or
creating page/window datasets. Missing IDs cause an error before model loading.
Selection does not rewrite the Parquet. It retains all pages and windows of each
selected document. With no IDs, the pipeline uses all documents as before.

Without `--overfit`, the selected documents still use the normal disjoint
80/10/10 split. At least six selected documents are required for that split.

For a small-dataset memorization check, add `--overfit`. It supports one or more
explicitly selected documents. The trainer prepares them once and uses the same
pages for training and validation. There is no held-out test set. It saves the
checkpoint, history, configuration, rejection reports, and enabled diagnostics.
The split manifest marks these records with `evaluation_mode=memorization`.
If any selected document is rejected during preparation, the run stops after
saving the rejection report; it does not silently reduce the selected subset.

Replace the example IDs with IDs in your Parquet, preferably from the original
training partition. Use a separate output directory:

```sh
uv run --env-file .env python -m commands.cli pipeline layoutlm \
  --execution local \
  --dataset-path ./data/interim/docile-layoutlm.parquet \
  --document-ids DOCUMENT_ID_1 DOCUMENT_ID_2 DOCUMENT_ID_3 \
  --overfit \
  --num-epoch 100 \
  --batch-size 4 \
  --learning-rate 1e-5 \
  --weight-decay 0 \
  --output-dir ./runs/layoutlm-overfit \
  --checkpoint-path ./runs/layoutlm-overfit/best.pt \
  --diagnostic-dir ./runs/layoutlm-overfit/diagnostics
```

ClearML uses a `layoutlm-overfit` controller with only prepare and train tasks.
The local PipeFunc path also stops after training. Neither path runs held-out
test evaluation or publishes a model for an overfit run. Scores measure
memorization, not performance on new invoices. Normal runs keep all four stages.

The flag changes data reuse and stage execution only. Dropout, warmup, and
learning-rate decay keep their existing behavior. `--weight-decay 0` above is
an explicit optimizer setting. Epoch count still controls the decay schedule.

Environment defaults use a JSON array and a boolean:

```dotenv
LAYOUTLM_DOCUMENT_IDS=["DOCUMENT_ID_1", "DOCUMENT_ID_2"]
LAYOUTLM_OVERFIT=true
```

An empty array uses all documents for normal training. Set `LAYOUTLM_OVERFIT=false`
when restoring the normal split; `--no-overfit` can also override the environment.

### LayoutLM validation investigator

Enable the investigator with `LAYOUTLM_DIAGNOSTIC_DIR` or `--diagnostic-dir`.
The option works with both `train layoutlm` and `pipeline layoutlm`:

```sh
uv run --env-file .env python -m commands.cli pipeline layoutlm \
  --execution local \
  --dataset-path ./data/interim/docile-layoutlm.parquet \
  --output-dir ./runs/layoutlm \
  --checkpoint-path ./runs/layoutlm/best.pt \
  --diagnostic-dir ./runs/layoutlm/diagnostics
```

Pass `--diagnostic-dir ""` to disable inspection. It is disabled by default.
When disabled, the pipeline does not create an inspector or run an extra pass.
The diagnostic path is independent of `--output-dir`; a CLI option overrides
the environment value. ClearML workers receive the absolute diagnostic path.

After each completed validation epoch, the callback appends structured results
directly under `<diagnostic-dir>`. Every CSV row and JSON Lines record has an
`epoch` field. Images use `visualizations/epoch_001/`, `epoch_002/`, and so on.
The callback inspects validation
windows only. It uses the same first-subtoken mask, raw argmax predictions,
and strict IOB2 span rules as validation. It does not repair predicted labels.
History and improved checkpoints are saved before inspection starts.
Inspection adds one validation inference pass per epoch and restores the
model's previous training mode and the CPU random state used for loader seeds.

| Output | Contents |
| --- | --- |
| `per_entity.csv` | Strict entity precision, recall, F1, and entity support. |
| `per_field.csv` | Field-word precision, recall, F1, and word support. B/I labels are merged. |
| `entity_errors.csv` | False-positive and false-negative spans with field, text, box, context, and overlapping reference spans. |
| `false_positive.csv`, `false_negative.csv` | Separate views of the entity error report. |
| `word_predictions.csv` | Every supervised word, its gold/predicted BIO labels, prediction confidence, box, and invalid-BIO flag. |
| `confusion.csv` | BIO label counts; rows are gold labels and columns are predicted labels. |
| `metrics.csv` | One row per epoch: aggregate validation scores, window/word counts, invalid-BIO counts and rate, and error-type counts stored as JSON text. |
| `document_predictions.jsonl` | One record per epoch and document: predicted JSON, source `json_data`, reference values, decoded candidates, and document match flags. |
| `document_fields.csv` | Predicted and reference values per document and field, exact and whitespace match flags, and missing or unexpected fields. |
| `document_metrics.jsonl` | One record per epoch with per-field value accuracy, missing and unexpected counts and rates, and complete-document accuracy. |
| `prediction_contract.json` | Shared field selection, coordinate, and comparison rules. |
| `overlays.csv` | Image paths, source documents, pages, and epochs for generated overlays. |
| `visualizations/epoch_NNN/overlays/` | Up to ten failed pages with the most incorrect BIO word labels. Gold labels are on the left and predicted labels on the right. |

Reports use zero-based page, word, and window indices. Entity `start` and `end`
refer to page word indices, with `end` excluded. Boxes use the integer 0..1000
page scale. Confidence is the softmax probability of the predicted BIO label.
The window index follows validation loader order and spans the complete loader.
`overlays.csv` maps image paths to source document IDs, page numbers, and epochs.
Image paths are relative to the diagnostic directory.
Only words with incorrect BIO labels are drawn. Original images stay unchanged.
No overlay directory is created when strict entity scoring finds no errors.

Use a fresh output directory for each run. Reports append records and do not
replace repeated epoch numbers. CSV headers are written once. Empty error epochs
add no error rows; `metrics.csv` still records the completed epoch. Test inspection
uses `<diagnostic-dir>/test/`, so it does not mix with validation records.

Read consolidated records in a notebook:

```python
import pandas as pd

words = pd.read_csv("diagnostics/word_predictions.csv")
documents = pd.read_json("diagnostics/document_predictions.jsonl", lines=True)
epoch_words = words.loc[words["epoch"] == 10]
```

Document JSON decoding is separate from strict span scoring. It combines words
from all evaluated pages and windows of each document. Repeated predictions for
the same page word use the highest confidence. An orphan I-tag starts a span.
An I-tag can continue across adjacent windows on the same page. A B-tag always
starts another span, including at a window boundary. Spans never cross pages.
Scalar fields use the candidate with the highest mean word confidence at or above
`min_selection_confidence` (default `0.35` in `prediction_contract` v7). When CRF
decoding is active, word confidence is the exact CRF token marginal posterior;
otherwise it is the token softmax probability. For
party names and addresses on different pages, selection removes a shorter span
when its tokens are a strict ordered subsequence of a fuller span and the fuller
span's confidence is at least the shorter span's confidence minus `0.15`.
`subtotal.total` uses `TotalSelector` value clustering and nearby cue scoring.
`invoice.seller_address` deprioritizes remittance/lockbox `P.O. Box` candidates
when a physical street address exists, and `invoice.invoice_date` deprioritizes
date-range strings when a single date exists. Address fragments group by page and
field using `address_gap_ratios`. All candidates remain in the JSON file so you
can inspect that decision. Gold labels never select predicted values.

The prediction contract records the decoder as `grouped_bio_crf` or
`token_argmax`. It records `null` when the decoder is unknown, such as a manual
inspection without model metadata.

`reference_json` is the source document's `json_data`, including annotations and
unmodeled fields. `reference_values` contains the configured fields' canonical
`value` entries. It is not reconstructed from OCR labels or annotation boxes.
The reference uses the canonical value, not alternative `source_values` entries.
Existing prepared Parquet files work without another preprocessing command:
training preparation attaches source JSON to page records before inspection.

Value comparisons report exact equality and a separate whitespace comparison.
The latter collapses spaces and line breaks. It keeps case, punctuation, date
format, amount format, currency symbols, and leading zeros unchanged. It does
not perform fuzzy matching or date and decimal conversion. Per-field accuracy
uses only documents where that reference field is present. If none are present,
accuracy is null. Unexpected predictions are counted separately. A complete
document match requires every configured field to match, including absent fields.
The missing rate uses documents with the reference field. The unexpected rate
uses documents without that reference field. A rate is null when its denominator
is zero.

When inspection is enabled, held-out evaluation also saves these reports under
`<diagnostic-dir>/test/`, using the best checkpoint. It adds one test inference
pass. Its `epoch` is the saved checkpoint epoch. Memorization runs skip this
test output. Existing strict metrics and checkpoint selection stay unchanged.

Error types are `boundary` (overlap with the same field), `wrong_field` (overlap
only with other fields), `missed` (a gold span with no predicted overlap), and
`extra` (a predicted span with no gold overlap). They describe span comparisons,
not confirmed root causes. One boundary or field mistake can produce both a
false-positive and a false-negative row. Invalid I-tags can also produce missing
spans under strict IOB2 rules; inspect their word rows to see the raw prediction.

Reports are saved locally on the training worker after every epoch. They are
not added to the ClearML publication artifacts by this option.


## mT5 commands

All mT5 commands use the `MT5_` environment prefix. Use `MT5_PRECISION=bf16`
or `MT5_PRECISION=fp32`; `fp16` is invalid. `INFERENCE_MT5_MODEL_NAME`
selects the published model for inference and download.

### Preprocess mT5 records

```sh
uv run --env-file .env python -m commands.cli preprocess mt5 \
  --source-path ./data/raw/docile.parquet \
  --output-path ./data/interim/docile-mt5-body.parquet \
  --use-snapped-boxes \
  --xy-cut \
  --min-word-coverage 0.5
```

`preprocess mt5` uses the nine body fields, the grouped box-coverage rules
of LayoutLMv3 body preprocessing, and `--xy-cut` enabled by default. The
version 2 export contains one document record per accepted document. Rebuild
version 1 exports before training or evaluation.

### Train mT5

```sh
uv run --env-file .env python -m commands.cli train mt5 \
  --dataset-path ./data/interim/docile-mt5-body.parquet \
  --output-dir ./runs/mt5_body/output \
  --checkpoint-path ./runs/mt5_body/output/best.pt \
  --diagnostic-dir ./runs/mt5_body/diagnostics \
  --max-source-length 1024 \
  --max-target-length 192 \
  --multi-page-mode head_tail \
  --spatial-mode none \
  --precision auto \
  --num-epoch 15 \
  --batch-size 8 \
  --eval-batch-size 32 \
  --val-generation-start-epoch 3 \
  --val-generation-interval 1 \
  --validation-only
```

Use `--validation-only` for validation tuning without reading held-out test
payloads. Use `--save-last-checkpoint` and `--save-epoch-checkpoints` for
extra snapshots. Use `--document-ids` with `--overfit` for memorization tests.
The CLI and `train_body.sh` default to generation every epoch, starting at
epoch `1`. The example sets a later start with `--val-generation-start-epoch 3`.
Set `VAL_GENERATION_START_EPOCH` to change the start in `train_body.sh`.
Validation calculates loss on every epoch.

### Evaluate mT5

```sh
uv run --env-file .env python -m commands.cli evaluate mt5 \
  --checkpoint-path ./runs/mt5_body/output/best.pt \
  --dataset-path ./data/interim/docile-mt5-body.parquet \
  --output-dir ./runs/mt5_body_constrained/output \
  --diagnostic-dir ./runs/mt5_body_constrained/diagnostics \
  --precision auto \
  --eval-batch-size 32 \
  --constrain-decoding \
  --validation-only \
  --compare-validation ./runs/mt5_body
```

`--validation-only` requires a separate output directory and cannot be
combined with `--publish-clearml` or `--overfit`. `--compare-validation`
accepts a baseline run or output directory and requires `--validation-only`.
The report defaults to `<output-dir>/validation_comparison.json`; use
`--comparison-output PATH` to change it. A rejected comparison does not
open held-out test.

For held-out evaluation, pass the selected validation output's `best.pt`
and omit `--validation-only` and the comparison options. The command uses
its saved validation decoding policy unless you give explicit options, and
requires approval for that policy. Add `--publish-clearml` to publish after
test evaluation.

### Run the mT5 ClearML pipeline

```sh
uv run --env-file .env python -m commands.cli pipeline mt5 \
  --project ocr --execution local --queue default \
  --dataset-path ./data/interim/docile-mt5-body.parquet \
  --output-dir ./runs/mt5_body/output \
  --checkpoint-path ./runs/mt5_body/output/best.pt
```

The pipeline prepares and trains on development data. Its evaluation stage
opens the test data only after the selected checkpoint passes validation.
Overfit mode creates only the prepare and train stages. For validation-only
runs, use `train mt5 --validation-only`, not `pipeline mt5`. The training
script requires `EXECUTION_MODE=direct` when `VALIDATION_ONLY=1`.

### Download the published mT5 model

```sh
uv run --env-file .env python -m commands.cli models download-mt5 \
  --model-name mt5-body-best
```

The command uses `INFERENCE_MT5_MODEL_NAME` when `--model-name` is absent and
stores the bundle in `INFERENCE_MODELS_CACHE_DIR`. For line-item checkpoints,
`models download-layoutlm items --model-name NAME` selects an exact published
model; without `--model-name` it uses `INFERENCE_ITEMS_MODEL_NAME` and then
falls back to `INFERENCE_MODEL_NAME`.

### Predict with mT5

```sh
uv run --env-file .env python -m commands.cli predict mt5 \
  --pdf ./invoice.pdf \
  --output ./invoice.json \
  --trace-output ./invoice.trace.json \
  --num-beams 1 \
  --no-constrain-decoding \
  --device cpu
```

Use `--pdf-dir` with `--output-dir` (and optional `--trace-dir`) for a warm
multi-PDF batch. `--benchmark-output` writes startup, invoice, and summary JSONL
latency records. `--docile-raw` uses a local DocILE bundle for OCR parity.
Blank PDFs return null body fields without generation.

`predict mt5` uses the same two-tier PDF text extraction settings and CLI
options as `predict layoutlm`: `--ocr-profile`, `--pdf-text-mode`,
`--digital-render-dpi`, `--digital-min-words`, `--ocr-rec-batch-size`,
`--ocr-det-limit-side-len`, and `--ocr-precision`. Because mT5 consumes text
only, born-digital pages skip page rendering and PaddleOCR calls, and hybrid
PDFs render and run OCR only for ineligible pages. Trace `ocr.source` reports
`pymupdf`, `paddleocr`, or `hybrid`, and each trace page includes its
`source`. The same `PaddleWordSplitter` sub-word regrouping and PaddleOCR
batching, HPI, and precision settings apply. `./infra/scripts/mt5/predict.sh`
and `./infra/scripts/mt5/evaluate_body.sh` also bootstrap missing packages,
checkpoints, datasets, and weights, accept `--docile-test` and `--docile-val`,
and keep `.env` optional. See [Predict with LayoutLM](#predict-with-layoutlm)
for the pipeline, guard defaults, and Kubernetes pod environment settings.

## ClearML training pipelines

The `pipeline` commands create a ClearML pipeline controller with four distinct
worker tasks per model: **prepare → train → evaluate → publish**. They reuse the
same preparation, trainers, best-checkpoint selection, and scoring as the local
PipeFunc commands. Preparation saves its records beside the run outputs in `<output directory>-prepared/`,
so intermediate datasets are excluded from BERT checkpoint ZIP packages.
Workers exchange that directory and checkpoint/metric paths; live models and
PyTorch dataloaders are never passed between tasks.

The controller runs on the machine where you launch the command. By default,
ClearML runs each stage in a separate local subprocess using the current Python
environment. There is no agent requirement for this mode. Load the existing
`CLEARML_API_HOST`, `CLEARML_WEB_HOST`, `CLEARML_FILES_HOST`,
`CLEARML_API_ACCESS_KEY`, and `CLEARML_API_SECRET_KEY` environment variables with
`uv run --env-file .env`. A `clearml-init` call is unnecessary when these are set.

### BERT model selection

`--mode model` trains invoice fields, `--mode line-items` trains item fields,
and `--mode both` trains **two separate models**. Both branches use the same
source data, row order, and split seed. Their preparation can reject different
documents for their respective labels. The second branch waits for publication
of the first, so both do not compete for a single GPU.

```sh
uv run --env-file .env python -m commands.cli pipeline bert \
  --mode model \
  --project ocr \
  --execution local \
  --queue default \
  --dataset-path ./data/interim/docile-bert.parquet \
  --result-filename ./data/interim/bert/history \
  --diagnostic-dir ./data/interim/bert/diagnostics \
  --checkpoint-dir ./data/interim/bert/checkpoints \
  --model-name google-bert/bert-base-uncased \
  --batch-size 16 \
  --num-epoch 5 \
  --max-length-tokens 512 \
  --learning-rate 2e-5 \
  --weight-decay 0.01 \
  --random-seed 42
```

A full model export supports its matching mode: `model` for body spans or
`items` for item spans. Run these modes separately with their corresponding
export files. The legacy `both` mode requires an older common-only export
without saved model records, because it prepares two different label schemas.

In `both` mode, `model/` and `items/` are added below the checkpoint and diagnostic
directories. History files go into sibling `model/` and `items/` directories.
For example, `--result-filename ./runs/history` produces
`./runs/model/history.csv` and `./runs/items/history.csv`. Single-model modes use
the specified paths directly. `--diagnostic-dir ""` disables diagnostics in either
mode. The `--line-items-only` switch belongs to the local `train` command; the
ClearML command uses `--mode` instead.

### LayoutLM

Cache the DocILE images first. Run the body pipeline with grouped labels:

```sh
uv run --env-file .env python -m commands.cli pipeline layoutlm \
  --project ocr \
  --execution local \
  --queue default \
  --dataset-path ./data/interim/docile-layoutlm-grouped-v4.parquet \
  --model-name microsoft/layoutlmv3-base \
  --output-dir ./runs/layoutlm-body/output \
  --checkpoint-path ./runs/layoutlm-body/output/best.pt \
  --images-path ./data/docile-images-bundle/images \
  --classifier-mode grouped \
  --use-crf \
  --checkpoint-metric document_hybrid \
  --calibrate-validation \
  --num-epoch 10 \
  --batch-size 16 \
  --max-length-tokens 512 \
  --learning-rate 1.2e-5 \
  --classifier-lr-multiplier 2.5 \
  --early-stopping-patience 4 \
  --weight-decay 0.02 \
  --warmup-ratio 0.1 \
  --min-word-coverage 0.5 \
  --dataloader-num-workers 4 \
  --random-seed 42 \
  --device auto
```

Add `--line-items-only` and use an item export from `preprocess layoutlm
--line-items-only --no-xy-cut` for the item pipeline. The body branch uses
`layoutlm-body-training` and tasks named `layoutlm-body-prepare`,
`layoutlm-body-train`, `layoutlm-body-evaluate`, and `layoutlm-body-publish`.
The item branch uses `layoutlm-items-training` and corresponding
`layoutlm-items-*` task names. `--calibrate-validation` sends the validation
loader to the evaluation task to tune the saved grouped CRF checkpoint before
test scoring.

Run `./infra/scripts/layoutlm/train.sh` for body training. Set
`EXECUTION_MODE=pipeline` in that script to start the four ClearML tasks.
Pipeline defaults are project `ocr`, execution `local`, and queue
`default`. Set `CLEARML_PROJECT`, `CLEARML_EXECUTION`, and
`CLEARML_QUEUE` to change them. The final item script uses validation-only
direct training for the v5 promotion gate.
`./infra/scripts/layoutlm/evaluate_body.sh` evaluates the saved body checkpoint
with validation calibration and `--publish-clearml`.

The publish task registers distinct `layoutlmv3-body-best` and
`layoutlmv3-items-best` models with Published status. Available
`validation_calibration.json` and `stage_timings.csv` files are attached to
the ClearML task with available diagnostic summaries and `last.pt`.

### Orchestration settings

| Option | Environment variable | Meaning |
| --- | --- | --- |
| `--project` | `CLEARML_PIPELINE_PROJECT` | ClearML project; default `ocr`. |
| `--execution` | `CLEARML_PIPELINE_EXECUTION` | `local` subprocesses (default), or `agent` queue execution. |
| `--queue` | `CLEARML_PIPELINE_QUEUE` | Agent execution queue; default `default`. |
| `--mode` (BERT) | `CLEARML_PIPELINE_BERT_MODE` | `model` (default), `line-items`, or `both`. |

All model hyperparameters retain their existing `BERTPYTORCH_` or `LAYOUTLM_`
environment defaults and CLI overrides. BERT's split seed uses `RANDOM_SEED`.
Each command prints its ClearML pipeline task ID after successful completion.
A failed stage stops the pipeline and causes the command to fail. Steps are not
cached across runs, so an existing checkpoint cannot silently replace new training.
Completed best checkpoints remain available if a later stage fails.

To use agents, pass `--execution agent --queue YOUR_QUEUE`. Start a ClearML agent
consuming that queue separately. Agents must run the committed project code with
its dependencies installed. **All workers must see the same absolute paths** for
prepared data, source PDFs, image caches, and output directories; use one machine
or shared storage mounted at identical paths. This implementation exchanges paths,
so it does not transfer the dataset and checkpoints between unrelated worker disks.
The controller resolves the configured input and output locations to absolute paths.
Stage environments must also have access to model downloads or a pretrained cache.

The pipeline appears in ClearML's Pipelines view. Open each publish task to find
its registered model, training history, test metrics, and configuration artifacts.
The publisher uses that task directly and leaves task completion to ClearML.
For SDK execution details, see the
[ClearML PipelineController documentation](https://clear.ml/docs/latest/docs/pipelines/pipelines_sdk_tasks/).

## Inspect a saved PyTorch checkpoint

Compare token-argmax and OCR-word decoding with fixed model weights. This command
does not train. It requires a DocILE checkpoint with OCR words in its saved
evaluation records and writes `decoder_comparison.csv` plus per-decoder reports.
Defaults use the `BERT_PYTORCH_DEBUG_` environment prefix.

```sh
uv run python -m commands.cli debug bert \
  --checkpoint-dir ./data/interim/bert_pytorch_checkpoint \
  --output-dir ./data/interim/bert_decoder_debug \
  --device auto \
  --split validation \
  --dataset-path "" \
  --random-seed 42
```

| Option | Meaning |
| --- | --- |
| `--checkpoint-dir` | Saved model, tokenizer, label schema, and evaluation inputs. |
| `--output-dir` | Report directory; must be outside the checkpoint directory. |
| `--device` | `auto`, `cpu`, `cuda`, or `mps`. |
| `--split` | `validation` (default) or `test`. |
| `--dataset-path` | Original prepared DocILE dataset, needed to rebuild test inputs if the checkpoint has no saved test records; otherwise leave empty. |
| `--random-seed` | Original training split seed when rebuilding test inputs. |

## PyTorch training outputs and diagnostics

The PyTorch pipeline reads prepared DocILE documents, builds validated span
records, restores the best validation-entity-F1 checkpoint, and evaluates the test
partition. It uses the same seeded 80/10/10 document split as LayoutLM. Training
does not download or extract datasets.

Training history uses `--result-filename`, with `.csv` enforced by the pipeline.
The example writes `./data/interim/docile-bert.csv`. Supplying a different
extension replaces it with `.csv`. Missing output directories are created.

Validation diagnostics are enabled by default in `./data/interim/bert_diagnostics`.
Use `--diagnostic-dir ./data/interim/my-run` or `BERTPYTORCH_DIAGNOSTIC_DIR` to
choose another location. Pass `--diagnostic-dir ""` to disable diagnostics and
skip inspector creation. Each `epoch_001`, `epoch_002`, etc. directory contains
per-entity metrics and false-positive/false-negative CSV files. Inspection adds
one validation inference pass per epoch.

Focused token-debug exports search validation records first, then training
records. The `record_split` column identifies the source. Training debug tokens
do not contribute to validation metrics or false-positive/false-negative tables.
The final evaluation split is not searched for development diagnostics.

## DocILE exports

`datasets load docile` writes original OCR and annotations to raw Parquet.
`preprocess bert` and `preprocess layoutlm` read that snapshot and write a
separate processed file. Select the split when loading the raw snapshot.

The processed export uses JSON strings for annotations in both formats.
Parquet preserves nested OCR words; CSV stores those words as JSON strings too.

## DocILE labels and splits

BERT training requires `document_id`, `ocr_text`, `text_with_boxes`, and
`json_data` columns. It assigns word labels using annotation boxes, resolves
names inside addresses, and rejects documents with missing spans, unresolved
overlaps, or invalid offsets. Invoice-field training uses the shared
`FIELD_TO_ENTITY` mapping. Item training uses a separate item-field mapping.

Documents are split randomly into approximately 80/10/10 partitions before
record preparation. The source dataset's `split` column does not affect these
partitions. `split_manifest.json` records document membership for reproducibility.
Use the same prepared data, row order, and seed when comparing runs with LayoutLM.

## Annotation corrections

For a custom dataset with verified annotation corrections, pass a manifest when
preparing the data:

```sh
uv run python -m commands.cli preprocess bert \
  --source-path ./data/raw/docile.parquet \
  --output-path ./data/interim/docile-corrected.parquet \
  --corrections-path ./config/docile_corrections.json
```

`DOCILE_CORRECTIONS_PATH` sets the default manifest; it is empty by default to
preserve original labels. The included manifest reclassifies two reviewed
remittance-address annotations in document `26f0e3a78e26450b9b47dd81` as
`vendor_address`. It does not change the truncated logo annotation.

Rules select an annotation by document ID, zero-based page, original type, exact
text, and optionally its exact normalized box. Each applicable rule must match
exactly one original annotation. Missing, ambiguous, or conflicting rules fail.
Only the field type is changed; the raw Parquet and original annotation files stay unchanged.
Rules for documents outside the selected split remain unused.

Corrections are applied before field conversion. Re-running preparation rebuilds
the output from the raw snapshot even when an output file already exists. Corrected
exports include an `annotation_corrections` column containing JSON audit entries
with selectors, replacement types, and review reasons. Existing prepared files
are not patched automatically. Train using the newly prepared path; preserve
uncorrected data for official benchmark evaluation.


## Offline validation row replay

Run `python -m app.extraction.layoutlm.validation_replay --export PATH --manifest PATH --output NEW_PATH` to check the frozen epoch 10 validation export. The command requires the recorded split SHA-256 and exactly 450 accepted validation documents. It rejects changed baseline rows. Output must be a new file.

The independent `--omit-net-unit-price` and `--omit-net-amount` flags default to false. These experiments have no validation approval. The report includes settings, input hashes, document changes and the paired 95% bootstrap interval (10,000 resamples, seed 42). Remaining guardrails must pass before a configuration can be selected. Do not use the test export or lower a cutoff to reconstruct filtered cells.

`--description-geometry` is disabled by default. It requires description-column overlap when a header exists and limits the gap to the nearest numeric band to 1.5 word heights. The report includes occurrence-based gross value recall, raw references, normalized values, row-count strata and preliminary gain, complete-row and description guards. The report sets `selection_status` to `approved` only when all five guardrails and both invariance checks pass; otherwise it is `rejected`.

Each replay document now includes `price_audit`: candidate box, gross confidence, overlapping net or tax score, header group, column evidence, numeric score and rejection reason. This audit describes candidates, not final row selection.

Replay reports include description text-match traces and optional `full_head_evidence` classifications. Each evidence record uses `target_label`, a `probabilities` mapping, optional `split_span`, `threshold`, `ocr_text` and `reference_text`. Missing probabilities remain unknown. Text matches do not prove fragment provenance. `ReplayAudit.cohort` compares accepted document IDs and split membership through the Python API; field definitions and support still need verification before any BERT gap claim.

Replay also records exact source indices and fragment indices for descriptions and rejects reused fragments. OCR evidence includes character edit ranges, whitespace comparison, decimal comparison and source-word availability. Cohort audits accept optional field-definition mappings and per-document `support` counts; eligibility requires equal definitions, equal common-cohort support and no split conflicts. Eligibility does not establish a measured model gap.

The frozen-control command checks aggregate correct/predicted/reference row counts and mean row F1 before writing output. Fixed-cell guards reject decoder mutation. Strict BIO invariance is verified through exact cell equality (`verified_unchanged_cells`). Spatial F1 is computed before and after prediction and must be equal (`verified_equal`). Row failure audits use a separately labeled maximum-field-match assignment and report extra, missing and wrong fields, unpaired rows and possible split references. Vendor groups use supplied metadata; absent groups stay `unknown`.

The frozen-control command also checks description ANLS/support and both gross-field recall counts. Grouped summaries report document counts, mean changes and improvements/declines by row-count stratum and supplied vendor group. The frozen control disables single-anchor description preservation to retain the saved epoch-10 rows.

The prediction JSONL is an append-only epoch history. `EpochReports.jsonl` adds the epoch to each record. Replay selects epoch 10 before checking the 450-document cohort; records without epoch metadata are rejected.

Use `--preserve-single-anchor-descriptions` to preserve multi-line BIO descriptions with at most one numeric anchor. The audit CLI defaults to false; `--no-preserve-single-anchor-descriptions` disables it explicitly. Normal inference enables this rule by default and uses the first text line to attach the description to its row.

### LayoutLM line-item evaluation and preparation

Use `evaluate layoutlm --items-v6-raw RAW_PARQUET --skip-test-on-validation-reject`
to stop after writing `validation/preserve.json` and `validation/trial.json`
when the validation trial is rejected. Test scoring and ClearML publication
require an approved trial when this guard is set.

Use `preprocess layoutlm --line-items-only --classifier-mode grouped --recover-partial-train`
to recover eligible rejected training documents. The flag keeps the strict
validation and test cohorts and excludes their document IDs and validation
vendors from recovery.

The `evaluate_items.sh` script uses the saved confidence threshold and CRF
bias by default. Set `CALIBRATE_VALIDATION=1` to fit them on validation.

Use `evaluate layoutlm --validation-only` or set `VALIDATION_ONLY=1` in
`evaluate_items.sh` to compare saved checkpoints on validation. The script
requires an existing prepared Parquet at `DATASET_PATH` and a saved checkpoint
at `CHECKPOINT_PATH`. Give each candidate a
separate `OUTPUT_DIR` so it keeps its own copy of `best.pt` and
`validation_metrics.json`. Score checkpoints with the same 450 validation
documents and the prepared Parquet compatible with each checkpoint. The
command writes diagnostics and model debug reports in their configured
`validation/` subdirectories. It rejects `--publish-clearml` and
`--items-v6-raw` in this mode.

For Stage A, compare the v4 epoch 8 and 10 checkpoints and the December 17
and 18 v3 best checkpoints. Select the highest `validation_hybrid_score`,
computed as `0.35 * spatial_occurrence_f1 + 0.65 * bipartite_row_f1_2d`.
Copy the winning source run's `history.csv`, `config.json`,
`split_manifest.csv`, and `processor/` into the winner's validation
output directory. Then run one held-out evaluation with `CHECKPOINT_PATH`
pointing to the validation output's `best.pt` and a new `OUTPUT_DIR`.
Set `VALIDATION_ONLY=0 CALIBRATE_VALIDATION=0 PUBLISH_CLEARML=1` to publish
the selected settings.

For Stage B, validation-only training records train and validation in its
split manifest. Compare the v5 validation report with the Stage A winner.
If v5 passes the promotion gate, apply the same evaluation settings to v5's
`best.pt` once. That evaluation writes the full split manifest. Freeze the LayoutLMv3 line-item
track after the single post-plateau run in either case.
