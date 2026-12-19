"""Extract line items from an invoice using a local LayoutLM checkpoint."""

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
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import public_label_lookup


def invoice_pages(pdf: Path, groups: tuple[tuple[str, ...], ...]) -> list[dict]:
    """Use PDF words, or Tesseract OCR when a page has no text layer."""
    pages = []
    with pymupdf.open(str(pdf)) as document:
        for index, page in enumerate(document):
            words = page.get_text("words", sort=True)
            if not words:
                text_page = page.get_textpage_ocr(dpi=150, full=True)
                words = page.get_text("words", textpage=text_page, sort=True)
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


@torch.inference_mode()
def predict(
    pdf: Path, checkpoint: Path, processor: Path, device: torch.device, cache: Path
) -> dict:
    """Decode OCR windows and assemble rows using the saved confidence cutoff."""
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
    dataset = InvoiceDataset(
        invoice_pages(pdf, layout.groups),
        cast(
            TokenizersBackend, AutoTokenizer.from_pretrained(processor, use_fast=True)
        ),
        LayoutLMv3ImageProcessor.from_pretrained(processor, apply_ocr=False),
        AttachmentToImageConverter(artifacts),
        max_length=weights["max_length"],
        window_stride=128,
        id2label=schema.id2label,
    )
    records = []
    for sample in dataset:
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
            probabilities=crf.marginals(logits, ids) if crf else None,
            layout=layout,
        )
        page = dataset.pages[int(sample["page_index"])]
        mask = sample["word_ids"] >= 0
        for window in windows:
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
    inspector = DocumentJSONInspector(
        schema, min_selection_confidence=model.min_selection_confidence
    )
    (result,) = inspector.predict_item_rows(pd.DataFrame(records), [pdf.stem])
    return result
