"""Extract line items from an invoice using a local LayoutLM checkpoint."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pandas as pd
import pymupdf
import torch
from transformers import AutoTokenizer, LayoutLMv3ImageProcessor
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.crf import span_marginals
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.invoice_pages import DocileInvoicePages
from app.extraction.layoutlm.supervision import public_label_lookup

WINDOW_STRIDE = 128


def invoice_pages(
    pdf: Path,
    groups: tuple[tuple[str, ...], ...],
    *,
    sources: dict[int, str] | None = None,
) -> list[dict]:
    """Use PDF words, or Tesseract OCR when a page has no text layer."""
    pages = []
    with pymupdf.open(str(pdf)) as document:
        for index, page in enumerate(document):
            words = page.get_text("words", sort=True)
            source = "pdf_text"
            if not words:
                source = "tesseract"
                text_page = page.get_textpage_ocr(dpi=150, full=True)
                words = page.get_text("words", textpage=text_page, sort=True)
            if sources is not None:
                sources[index] = source
            if not words:
                continue
            bounds = page.rect
            boxes = []
            for word in words:
                rect = pymupdf.Rect(word[:4]) * page.rotation_matrix
                boxes.append(
                    [
                        max(0, min(1000, round(1000 * v / size)))
                        for v, size in zip(
                            rect, (bounds.width, bounds.height) * 2, strict=True
                        )
                    ]
                )
            pages.append(
                {
                    "document_id": pdf.stem,
                    "pdf_path": str(pdf),
                    "page": index,
                    "words": [word[4] for word in words],
                    "boxes": boxes,
                    "head_groups": groups,
                    # The window builder requires a target shape for each classifier head.
                    "labels": [[0] * len(words) for _ in groups],
                }
            )
    return pages


def _validate_trace_output(output: Path, inputs: list[Path], processor: Path) -> None:
    """Reserve input files and the processor directory against trace output."""
    resolved = output.resolve()
    if resolved.is_relative_to(processor.resolve()) or any(
        resolved == source.resolve() for source in inputs
    ):
        raise ValueError(f"Trace output conflicts with an input: {output}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Trace output already exists: {output}")


def _file_sha256(path: Path) -> str:
    """Hash a local artifact without storing its bytes in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _input_trace(pages: list[dict], sources: dict[int, str]) -> dict:
    """Hash the ordered page, word index, text, and box tuples sent to LayoutLM."""
    counts = {page["page"]: len(page["words"]) for page in pages}
    words = [
        (page["page"], index, word, box)
        for page in pages
        for index, (word, box) in enumerate(
            zip(page["words"], page["boxes"], strict=True)
        )
    ]
    canonical = json.dumps(words, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        "pages": [
            {"page": page, "source": source, "word_count": counts.get(page, 0)}
            for page, source in sources.items()
        ],
        "ordered_words_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _trace_words(
    window: FieldWindow,
    window_index: int,
    mask: torch.Tensor,
    records: list[dict],
    layout: FieldHeadLayout,
) -> list[dict]:
    """Describe the decoded path and the posterior maximum for each scored word."""
    if window.head_index is None or window.probabilities is None:
        raise ValueError("Expected grouped label probabilities in the inference trace")
    labels = [
        layout.schema.id2label[label]
        for label in layout.label_ids_for_head(window.head_index)
    ]
    traced = []
    for record, decoded, scores in zip(
        records,
        window.predictions[mask].tolist(),
        window.probabilities[mask].tolist(),
        strict=True,
    ):
        probabilities = dict(zip(labels, scores, strict=True))
        traced.append(
            {
                "page": record["page"],
                "window": window_index,
                "head": window.head_index,
                "word_index": record["word_index"],
                "text": record["text"],
                "bbox": record["bbox"],
                "decoded_label": layout.schema.id2label[decoded],
                "public_label": record["predicted_label"],
                "selected_probability": record["confidence"],
                "max_probability_label": max(
                    probabilities, key=probabilities.__getitem__
                ),
                "probabilities": probabilities,
            }
        )
    return traced


@torch.inference_mode()
def predict(
    pdf: Path,
    checkpoint: Path,
    processor: Path,
    device: torch.device,
    cache: Path,
    *,
    docile_raw: Path | None = None,
    trace_output: Path | None = None,
    model_id: str | None = None,
) -> dict:
    """Decode OCR windows and assemble rows using the saved confidence cutoff."""
    if not processor.is_dir():
        raise FileNotFoundError(f"Processor directory does not exist: {processor}")
    if trace_output is not None:
        sources = (
            [pdf, checkpoint] if docile_raw is None else [pdf, checkpoint, docile_raw]
        )
        _validate_trace_output(trace_output, sources, processor)
    artifacts = LayoutLMArtifacts(cache, checkpoint_path=checkpoint.resolve())
    loader = LayoutLMCheckpointLoader(artifacts, device)
    weights = loader.read()
    if (
        not weights.get("line_items_only")
        or weights["classifier"] != ClassifierMode.GROUPED.classifier_id
    ):
        raise ValueError("Expected a grouped LayoutLM line-item checkpoint")
    model, schema, _ = loader.load(weights)
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    visible, lookup = public_label_lookup(schema, grouped=True)
    page_sources: dict[int, str] | None = {} if trace_output is not None else None
    if docile_raw is None:
        pages = invoice_pages(pdf, layout.groups, sources=page_sources)
    else:
        pages = DocileInvoicePages.load(pdf, docile_raw, layout.groups)
        if page_sources is not None:
            with pymupdf.open(pdf) as document:
                page_sources.update(dict.fromkeys(range(len(document)), "docile"))
    trace: dict = {}
    if page_sources is not None:
        trace = {
            **_input_trace(pages, page_sources),
            "pdf_sha256": _file_sha256(pdf),
            "checkpoint_sha256": _file_sha256(checkpoint),
            "processor_sha256": {
                path.relative_to(processor).as_posix(): _file_sha256(path)
                for path in sorted(processor.rglob("*"))
                if path.is_file()
            },
            "model_id": model_id or str(checkpoint),
            "epoch": weights.get("epoch"),
            "min_selection_confidence": model.min_selection_confidence,
            "o_bias": model.o_bias,
            "max_length": weights["max_length"],
            "stride": WINDOW_STRIDE,
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
            "probability_source": "crf_marginals" if model.crf else "token_softmax",
            "versions": {
                "python": platform.python_version(),
                **{
                    name: version(name)
                    for name in (
                        "torch",
                        "transformers",
                        "tokenizers",
                        "pymupdf",
                        "pandas",
                        "pyarrow",
                        "pillow",
                    )
                },
            },
        }
    dataset = InvoiceDataset(
        pages,
        cast(
            TokenizersBackend, AutoTokenizer.from_pretrained(processor, use_fast=True)
        ),
        LayoutLMv3ImageProcessor.from_pretrained(processor, apply_ocr=False),
        AttachmentToImageConverter(artifacts),
        max_length=weights["max_length"],
        window_stride=WINDOW_STRIDE,
        id2label=schema.id2label,
    )
    records: list[dict] = []
    word_trace: list[dict] | None = [] if trace_output is not None else None
    for window_index in range(len(dataset)):
        sample = dataset[window_index]
        inputs = {
            key: sample[key].unsqueeze(0).to(device)
            for key in ("input_ids", "attention_mask", "bbox", "pixel_values")
        }
        logits = model(**inputs)
        ids = sample["word_ids"].unsqueeze(0).to(device)
        crf = model.crf
        windows = FieldWindow.from_batch(
            logits,
            sample["labels"].unsqueeze(0),
            predictions=crf.decode(logits, ids) if crf else None,
            probabilities=span_marginals(crf, logits, ids, line_items=True),
            layout=layout,
            include_probabilities=word_trace is not None,
        )
        page = dataset.pages[int(sample["page_index"])]
        mask = sample["word_ids"] >= 0
        for window in windows:
            window_start = len(records)
            for index, label, score, aux in zip(
                sample["word_ids"][mask].tolist(),
                lookup[window.predictions[mask]].tolist(),
                window.confidence[mask].tolist(),
                window.word_scores(mask),
                strict=True,
            ):
                records.append(
                    {
                        "document_id": pdf.stem,
                        "page": page["page"],
                        "word_index": index,
                        "text": page["words"][index],
                        "bbox": page["boxes"][index],
                        "predicted_label": visible.id2label[label],
                        "confidence": score,
                        **layout.report_columns(window.head_index),
                        **aux,
                    }
                )
            if word_trace is not None:
                word_trace.extend(
                    _trace_words(
                        window, window_index, mask, records[window_start:], layout
                    )
                )
    inspector = DocumentJSONInspector(
        schema, min_selection_confidence=model.min_selection_confidence
    )
    document_trace: list[dict] | None = [] if trace_output is not None else None
    (result,) = inspector.predict_item_rows(
        pd.DataFrame(records), [pdf.stem], trace=document_trace
    )
    if trace_output is not None and document_trace is not None:
        (document,) = document_trace
        payload = json.dumps(
            {**trace, **document, "words": word_trace}, indent=2, ensure_ascii=False
        )
        trace_output.parent.mkdir(parents=True, exist_ok=True)
        with trace_output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    return result
