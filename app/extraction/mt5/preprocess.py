"""Validate invoice annotations and prepare mT5 document records."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.preprocess import (
    AssignWords,
    BoxGeometry,
    CollectAnnotations,
    ValidateMatches,
)
from app.pipelines.preprocess import DataFramePipeline, DecodeDocuments, DocumentStep


@dataclass
class CreateMT5Records(DocumentStep):
    """Build document-level mT5 records with ordered words and OCR span text."""

    fields: Mapping[str, str]
    min_coverage: float
    output_column = "mt5_records"

    def process(self, row: pd.Series) -> list[dict]:
        """Create one record with page words, boxes, and per-field OCR spans."""
        matched_pages = row.matched_pages
        pages = []
        for page, words in sorted(matched_pages.items()):
            pages.append(
                {
                    "page": int(page),
                    "words": [word["text"] for word in words],
                    "boxes": [word["box"] for word in words],
                }
            )
        if not pages:
            raise ValueError("Document has no OCR words")
        # Use the original box precision for OCR span coverage.
        words_by_page: dict[int, list[dict]] = defaultdict(list)
        page_count = int(row.json_data["metadata"]["page_count"])
        for word in sorted(row.text_with_boxes, key=lambda item: item["start"]):
            if not word["text"].strip():
                continue
            page = int(word["page"])
            if 0 <= page < page_count:
                words_by_page[page].append(
                    {
                        "text": word["text"],
                        "box": BoxGeometry.validate_box(word["bbox"]),
                    }
                )
        annotations_by_field: dict[str, list[dict]] = defaultdict(list)
        for annotation in row.annotations:
            annotations_by_field[annotation["field"]].append(annotation)
        span_text: dict[str, str] = {}
        for field, entity in self.fields.items():
            pieces = []
            for annotation in annotations_by_field.get(entity, []):
                text = [
                    word["text"]
                    for word in words_by_page.get(annotation["page"], [])
                    if BoxGeometry.word_coverage(word["box"], annotation["box"])
                    >= self.min_coverage
                ]
                if text:
                    pieces.append(" ".join(text))
            span_text[field] = "\n".join(pieces)
        return [
            {
                "document_id": row.document_id,
                "pdf_path": str(row.pdf_path),
                "pages": pages,
                "reference_json": row.json_data,
                "ocr_span_text": span_text,
            }
        ]


class InvoicePreprocessor(BoxGeometry):
    """Apply LayoutLM-equivalent annotation validation for mT5 records."""

    def __init__(
        self,
        fields: Mapping[str, str] | None = None,
        min_coverage: float = 0.5,
    ) -> None:
        """Configure the body fields and minimum OCR word coverage."""
        if not 0 < min_coverage <= 1:
            raise ValueError("min_coverage must be greater than zero and at most one")
        self.field_to_entity = dict(fields or FIELD_TO_ENTITY)
        self.min_coverage = min_coverage

    def pipeline(self) -> DataFramePipeline:
        """Compose annotation validation and mT5 record creation steps."""
        return DataFramePipeline(
            (
                DecodeDocuments(),
                CollectAnnotations(self.field_to_entity),
                AssignWords(self.min_coverage, classifier_mode=ClassifierMode.GROUPED),
                ValidateMatches(),
                CreateMT5Records(self.field_to_entity, self.min_coverage),
            )
        )

    def run(self, frame: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
        """Preprocess documents into mT5 records and rejection rows."""
        prepared = self.pipeline().run(frame)
        records = [
            record
            for document_records in prepared.loc[prepared.reason.eq(""), "mt5_records"]
            for record in document_records
        ]
        rejected = prepared.loc[
            prepared.reason.ne(""), ["document_id", "reason"]
        ].reset_index(drop=True)
        return records, rejected

    def prepare_document(self, row) -> list[dict]:
        """Preprocess one document and propagate its validation error."""
        values = row.to_dict() if isinstance(row, pd.Series) else vars(row)
        prepared = self.pipeline().run(pd.DataFrame([values])).iloc[0]
        if prepared.reason:
            raise ValueError(prepared.reason)
        return prepared.mt5_records
