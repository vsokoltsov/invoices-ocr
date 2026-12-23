"""Build LayoutLM pages from the OCR in a local DocILE bundle."""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pymupdf

from app.datasets.docile.preprocess import ExtractOCRWords
from app.extraction.layoutlm.preprocess import BoxGeometry
from app.extraction.preprocess import OrderOCRWords


class DocileInvoicePages:
    """Reproduce dataset OCR inputs without reading reference annotations."""

    @staticmethod
    def load(
        pdf: Path,
        raw_parquet: Path,
        groups: tuple[tuple[str, ...], ...],
        *,
        normalized: bool = False,
    ) -> list[dict]:
        """Return ordered pages for the matching PDF in the same DocILE bundle.

        Use normalized coordinates for inference reading order and blank pages.
        """
        document_id = pdf.stem
        raw_parquet = raw_parquet.resolve()
        if pdf.resolve() != raw_parquet.parent / "pdfs" / f"{document_id}.pdf":
            raise ValueError("PDF must be the matching file in the DocILE bundle")
        frame = pd.read_parquet(
            raw_parquet,
            engine="pyarrow",
            columns=["document_id", "ocr_data"],
            filters=[("document_id", "==", document_id)],
        )
        if len(frame) != 1:
            raise ValueError(
                f"Expected exactly one DocILE OCR record for {document_id}"
            )
        payload = frame["ocr_data"].iloc[0]
        if not isinstance(payload, str):
            raise ValueError(f"Missing DocILE OCR for {document_id}")
        ocr = json.loads(payload)
        if not isinstance(ocr, dict) or not isinstance(ocr.get("pages"), list):
            raise ValueError(f"Missing DocILE OCR pages for {document_id}")
        try:
            with pymupdf.open(str(pdf)) as document:
                page_count = len(document)
        except (pymupdf.FileDataError, pymupdf.FileNotFoundError) as error:
            raise ValueError(f"Cannot read the DocILE PDF for {document_id}") from error
        seen: set[int] = set()
        for position, page in enumerate(ocr["pages"]):
            index = page.get("page_idx", position) if isinstance(page, dict) else None
            if type(index) is not int or not 0 <= index < page_count:
                raise ValueError(f"Invalid DocILE OCR page index: {index!r}")
            if index in seen:
                raise ValueError(f"Duplicate DocILE OCR page: {index}")
            seen.add(index)
        if missing := sorted(set(range(page_count)) - seen):
            raise ValueError(f"Missing DocILE OCR page records: {missing}")
        frame["ocr_data"] = [ocr]
        try:
            extracted = ExtractOCRWords(True)(frame)
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid DocILE OCR data for {document_id}") from error
        ordered = OrderOCRWords()(extracted)["text_with_boxes"].iloc[0]
        if not ordered and not normalized:
            raise ValueError(f"No usable DocILE OCR words for {document_id}")
        words_by_page: dict[int, list[str]] = defaultdict(list)
        boxes_by_page: dict[int, list[list[int] | list[float]]] = defaultdict(list)
        for word in ordered:
            page = word["page"]
            box = BoxGeometry.validate_box(word["bbox"])
            words_by_page[page].append(word["text"])
            boxes_by_page[page].append(
                list(box) if normalized else [int(value * 1000) for value in box]
            )
        return [
            {
                "document_id": document_id,
                "pdf_path": str(pdf),
                "page": page,
                "words": words,
                "boxes": boxes_by_page[page],
                "head_groups": groups,
                "labels": [[0] * len(words) for _ in groups],
            }
            for page, words in words_by_page.items()
        ]
