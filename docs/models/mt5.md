# mT5

* Official paper - [mT5: A massively multilingual pre-trained text-to-text transformer](https://arxiv.org/pdf/2010.11934)
* [🤗HuggingFace](https://huggingface.co/docs/transformers/model_doc/mt5)

`mT5` (`google/mt5-base`) is the multilingual generative sequence-to-sequence
invoice-body benchmark. It reads ordered OCR text and generates the nine
canonical `FIELD_TO_ENTITY` body fields as structured target text.

## Architecture

The implementation lives in `app/extraction/mt5/`:

| Module | Responsibility |
| --- | --- |
| `codec.py` | `MT5TargetCodec` atomic slot encoding and zero-regex parsing. |
| `formatting.py` | `EncoderPageFormatter` page budgets and spatial coordinate tokens. |
| `preprocess.py` | LayoutLM-equivalent annotation validation and mT5 records. |
| `dataset.py` | `MT5InvoiceDataset`, length-bucketed batches, and `MT5DataCollator` target padding. |
| `model.py` | `load_mt5_tokenizer` and `MT5FieldGenerator`. |
| `checkpoint.py` | `MT5CheckpointLoader` offline save and restore. |
| `metrics.py` | DoD document metrics, page-chunk merge, and diagnostics. |
| `evaluation.py` | `MT5BodyEvaluator` generation and metric export. |
| `comparison.py` | Paired validation comparison and held-out test approval. |
| `training.py` | `MT5Trainer` accumulation, schedules, and NaN detection. |
| `artifacts.py` | `MT5Artifacts` run and publication files. |
| `publisher.py` | `ClearMLPublisher` for mT5 artifacts and weights. |
| `inference.py` | Warm `MT5InferenceService` for PDF extraction and benchmarks. |

Training uses `AdamW`, linear warmup, and a cosine or linear learning-rate
schedule. It accumulates micro-batches, clips the gradient norm, and raises
`FloatingPointError` when a loss is not finite. The trainer restores the best
validation weights at the end of the run. Only a strictly better generation
score resets early stopping. The trainer batches similar encoder lengths to
reduce padding. Evaluation uses descending encoder lengths and preserves
alignment by document ID. Set `--eval-batch-size` independently of training.
By default, the CLI and `train_body.sh` run validation generation on every epoch
from epoch `1`. For the script, `VAL_GENERATION_START_EPOCH=1` and
`VAL_GENERATION_INTERVAL=1` keep the generation metrics populated in
`history.csv` on every epoch. Use `--val-generation-start-epoch` and
`--val-generation-interval` to set a different schedule in the CLI. Unscheduled
validation epochs calculate loss only. The final scheduled training epoch
always runs generation.

## Output projection and numeric precision

`google/mt5-base` uses gated-GeGLU feed-forward layers. IEEE float16 overflows
into `NaN` activations and losses. Use `bfloat16` on supported CUDA hardware or
`float32`. Precision `"auto"` selects `bfloat16` when CUDA supports it and
`float32` otherwise. Precision `"fp16"` raises `ValueError` in configuration,
model creation, and CLI parsing. The output projection `lm_head.weight` is
separate from `shared.weight`. Token embedding resize and checkpoint reload
keep the projection untied so they do not overwrite its pretrained weights.

## Atomic slot codec

`MT5TargetCodec` uses registered special tokens for every field tag, `<null>`,
`<nl>`, `</record>`, page tags, line breaks, and quantized coordinates. The
encoder target contains all nine canonical field tags in fixed order. Missing
fields use `<null>` and newlines use `<nl>`. Parsing removes spaces that
SentencePiece adds at line boundaries. Constrained decoding permits up to 64
value tokens per field and reserves tokens to finish the record.

`MT5TargetCodec.parse` splits exact token delimiters without regular-expression
repair. A missing tag, duplicate tag, out-of-order tag, or missing `</record>`
sets `schema_valid = False`. Malformed output cannot silently increase
`schema_validity_rate`.

## Multi-page coverage

`mT5` supports `MT5_MAX_SOURCE_LENGTH` up to `4096` and has two page modes:

* `head_tail`: tokenize the full document prompt into subwords. If the prompt
  exceeds the source length limit, keep subwords from the beginning and the end
  and reserve a place for a trailing end-of-sequence token, if present. This
  keeps the final page tail within the source length limit.
* `page_chunk`: emit one encoder example per page and apply the same subword
  limit to each page. The merge selects the highest-confidence non-null field
  value across chunks and never reads reference annotations.

Training, evaluation, and PDF inference use the same subword budget. Inputs
at or below the source length limit are unchanged.

## Spatial encodings

`MT5_SPATIAL_MODE` selects the coordinate representation:

* `none`: linearized text with `<page:i>` and `<line>` breaks.
* `line_yx`: quantized `<x:XX><y:YY>` tokens at the start of each visual line
  segment.
* `word_bbox`: quantized `<x:X0><y:Y0><x:X1><y:Y1>` tokens before each word.

The formatter preserves XYCut order. It starts a new visual line segment if a
word wraps to the left, its vertical center is outside the segment tolerance,
or the horizontal gap exceeds `column_gap = 0.12` of the page width. In
`line_yx` mode, separate columns on the same row get their own coordinates.
Coordinates use the integer `0..99` grid. Use validation runs to compare the
spatial encodings before you evaluate on held-out test.

## Evaluation workflow

Grouped OCR word assignment (`ClassifierMode.GROUPED`) matches the frozen
LayoutLMv3 body cohort of 5,394 documents: 4,421 training, 494 validation, and
479 held-out test. `MT5BodyEvaluator` scores the seven invoice-body DoD gates
on the official vendor-disjoint test split (`random_seed = 42`,
`train_val_vendor_overlap == 0.00`): `schema_validity_rate`,
`whitespace_document_accuracy`, `normalized_document_accuracy`,
`scalar_fields_normalized_accuracy`, `party_fields_mean_anls`,
`ungrounded_digit_hallucination_rate`, and `missing_field_rate_mean`. With
`metric_contract = "mt5_body_v2"`, the evaluator checks digit grounding per
whitespace-delimited token and reports `missing_field_rate_micro` as a
diagnostic across all expected field occurrences. The unweighted nine-field
`missing_field_rate_mean` gate is unchanged. The evaluator also computes the
`mt5_body_hybrid` selection score, field-slot entity reports,
`ocr_repair_vs_hallucination`, and `spatial_party_disambiguation`.

The default workflow keeps held-out test closed:

1. Install `sentencepiece` in the runtime:
   `uv pip install "sentencepiece>=0.2.0"`.
2. Run `preprocess mt5` to create the body cohort.
3. Run `VALIDATION_ONLY=1 ./infra/scripts/mt5/train_body.sh` with `SPATIAL_MODE=none`
   for the control. Train `SPATIAL_MODE=line_yx` separately, or replay decoding
   on the control checkpoint with `CONSTRAIN_DECODING=true`.
4. Score each candidate with `VALIDATION_ONLY=1` and `COMPARE_VALIDATION` set
   to the control run. Discard rejected candidates. See the
   [paired validation gate](../metrics.md#14-mt5-invoice-body-metrics).
5. Set `CHECKPOINT_PATH` to the winning validation output's `best.pt` and
   evaluate it once on test with `PUBLISH_CLEARML=1`. For the run names in
   the v2 plan, choose the actual local checkpoint from the table below.
6. Generate the report with `.agents/skills/results-analysis/scripts/summarize_run.py`.

| Winner | `CHECKPOINT_PATH` |
| --- | --- |
| 1D control | `./runs/mt5_body_v2_none/output/best.pt` |
| Constrained replay | `./runs/mt5_body_v2_none_constrained/output/best.pt` |
| 2D replay | `./runs/mt5_body_v2_line_yx_eval/output/best.pt` |

Use a separate test output directory, such as `./runs/mt5_body_selected/output`.
The evaluation script stops if the selected local checkpoint is missing. It
does not substitute a published model.

Run diagnostics are written to `diagnostics/<split>/` with
`document_fields.csv`, `document_metrics.jsonl`, `per_entity.csv`,
`entity_errors.csv`, and `prediction_contract.json`. Validation metrics
include `schema_failure_counts`; field rows include `schema_failure_reason`.

## Inference

`predict mt5` uses the same two-tier PDF text extraction pipeline as LayoutLM.
In `INFERENCE_PDF_TEXT_MODE=auto` (default), `PdfDigitalTextExtractor` reads
eligible born-digital pages with PyMuPDF and reports `source="pymupdf"`.
Pages that fail the word-count, raster coverage, or garbled-token guards use
`PaddleOCRDetector` and report `source="paddleocr"`. A hybrid PDF merges both
sources in page order and reports `ocr_source="hybrid"`. The other values are
`"pymupdf"` for an all-digital document and `"paddleocr"` for an all-OCR
document.

The default `auto` guards require at least `INFERENCE_DIGITAL_MIN_WORDS` (`10`)
words, largest clipped raster coverage below
`INFERENCE_DIGITAL_MAX_SINGLE_IMAGE_COVERAGE` (`0.25`), total clipped raster
coverage below `INFERENCE_DIGITAL_MAX_TOTAL_IMAGE_COVERAGE` (`0.35`), and at
most `0.02` of tokens with U+FFFD or ASCII control characters. These raster
guards reject scanned pages with overlaid legacy OCR text. Set
`INFERENCE_PDF_TEXT_MODE=ocr_only` to disable the fast path. Set
`INFERENCE_PDF_TEXT_MODE=digital_only` to bypass the word-count and raster
guards, keep the garbled-token guard, and skip startup OCR warmup.

Because mT5 consumes text only, born-digital pages perform zero page renders
and zero PaddleOCR calls. A hybrid PDF renders and runs OCR only for
ineligible pages. Rotated pages use upright normalized boxes that align with
rendered images. Per-page trace records include `"source"`.

PaddleOCR uses `PADDLEOCR_REC_BATCH_SIZE=32`,
`PADDLEOCR_DET_LIMIT_SIDE_LEN=960`, and CUDA `PADDLEOCR_PRECISION=fp16` by
default. `PaddleWordSplitter` regroups sub-word word boxes into
whitespace-delimited `rec_texts` tokens with union bounding boxes, so values
such as `$3,966.00` and `1,586.40` stay intact. The prediction flags are
`--pdf-text-mode`, `--digital-render-dpi`, `--digital-min-words`,
`--ocr-rec-batch-size`, `--ocr-det-limit-side-len`, and `--ocr-precision`.
`PADDLEOCR_PROFILE=default|server_fast|mobile_fast` selects named OCR
defaults. `mobile_fast` sets `200` DPI and the mobile OCR models. See
[the CLI reference](../cli.md#predict-with-layoutlm) for how flags,
shell variables, and `.env` settings interact.
`./infra/scripts/mt5/predict.sh` automatically installs missing Linux system
libraries (`INSTALL_LINUX_PACKAGES=auto|1|0`), PaddleOCR and HPI packages
(`INSTALL_OCR_PACKAGES=auto|1|0`), and PaddleOCR weights
(`DOWNLOAD_OCR_MODELS=0|1`), and it downloads missing ClearML checkpoints and
bundles. It accepts `--docile-test`, `--docile-val`, and a single DocILE
document ID. `evaluate_body.sh` downloads a published checkpoint when
`MODEL_NAME` is set and downloads and preprocesses the default ClearML
dataset when `DATASET_PATH` is absent. Pre-download OCR weights with
`python -m commands.cli models download-paddleocr`; stage validation PDFs with
`python -m commands.cli datasets stage-pdfs --split val`.

Use `PADDLEOCR_ENABLE_HPI=true`, `PADDLEOCR_USE_TEXTLINE_ORIENTATION=false`,
and mobile `PADDLEOCR_DET_MODEL_NAME` and `PADDLEOCR_REC_MODEL_NAME` for
high-performance inference.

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
`200` with the mobile OCR profile. See
[CLI predict with mT5](../cli.md#predict-with-mt5) and
[LayoutLM invoice inference](layoutlm.md#invoice-inference) for details.
