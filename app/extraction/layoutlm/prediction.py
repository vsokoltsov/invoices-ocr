"""Decode LayoutLM word predictions into document fields."""

import json
from dataclasses import dataclass

import pandas as pd

from app.extraction.schema import InvoiceLabelSchema


@dataclass
class LayoutLMSpanDecoder:
    """Decode first-subtoken predictions without reading reference labels.

    Attributes:
        schema: Mapping from BIO entity names to invoice field paths.
    """

    schema: InvoiceLabelSchema

    def decode(self, words: pd.DataFrame) -> list[dict]:
        """Return spans in document, page, and OCR reading order.

        Repeated word predictions use the highest-confidence occurrence. An
        orphan I-tag starts a span. An I-tag can continue across adjacent windows
        on the same page. B-tags, missing words, O-tags, and page changes end a
        span. Confidence is the mean of the selected word probabilities.

        Args:
            words: Word report with document_id, page, word_index, text, bbox,
                predicted_label, and confidence. Gold labels are not required.

        Returns:
            Field spans with page word offsets, boxes, text, and confidence.
        """
        if words.empty:
            return []
        ordered = (
            words.sort_values("confidence", ascending=False, kind="stable")
            .drop_duplicates(["document_id", "page", "word_index"])
            .sort_values(["document_id", "page", "word_index"], kind="stable")
        )
        spans: list[dict] = []
        active: dict | None = None
        for word in ordered.to_dict("records"):
            tag = word["predicted_label"]
            if tag == "O":
                active = None
                continue
            prefix, entity = tag.split("-", 1)
            field = self.schema.entity_to_field[entity]
            box = word["bbox"]
            box = json.loads(box) if isinstance(box, str) else list(box)
            continues = (
                prefix == "I"
                and active is not None
                and active["document_id"] == word["document_id"]
                and active["page"] == word["page"]
                and active["label"] == field
                and active["end"] == word["word_index"]
            )
            if not continues:
                active = {
                    "document_id": word["document_id"],
                    "page": word["page"],
                    "start": word["word_index"],
                    "end": word["word_index"],
                    "label": field,
                    "bbox": box,
                    "words": [],
                    "scores": [],
                }
                spans.append(active)
            active["end"] = word["word_index"] + 1
            active["words"].append(word["text"])
            active["scores"].append(word["confidence"])
            previous = active["bbox"]
            active["bbox"] = [
                min(previous[0], box[0]),
                min(previous[1], box[1]),
                max(previous[2], box[2]),
                max(previous[3], box[3]),
            ]
        for span in spans:
            span["text"] = " ".join(span.pop("words"))
            scores = span.pop("scores")
            span["confidence"] = sum(scores) / len(scores)
        return spans


@dataclass
class InvoiceJSONBuilder:
    """Select final values using the same policy for each document.

    Attributes:
        schema: Invoice field paths included in the output, including absent fields.
    """

    schema: InvoiceLabelSchema

    def build(self, entities: list[dict]) -> dict:
        """Join unique address fragments and select the most confident scalars.

        Args:
            entities: Spans for one document, with canonical field-path labels.

        Returns:
            Nested invoice JSON. Fields without candidates contain None. Tied
            scalar candidates use the first occurrence in page reading order.
        """
        result = {}
        ordered = sorted(entities, key=lambda span: (span["page"], span["start"]))
        for field in self.schema.field_to_entity:
            group, key = field.split(".", 1)
            candidates = [span for span in ordered if span["label"] == field]
            value = None
            if candidates and field.endswith("_address"):
                fragments = dict.fromkeys(span["text"] for span in candidates)
                value = "\n".join(fragments)
            elif candidates:
                value = max(candidates, key=lambda span: span["confidence"])["text"]
            result.setdefault(group, {})[key] = value
        return result

    def reference_values(self, source: dict) -> dict:
        """Read canonical values from source JSON, without using OCR labels.

        Args:
            source: DocILE json_data with value, bbox, and pages per field.

        Returns:
            The configured fields with source values or None when absent.
        """
        result = {}
        for field in self.schema.field_to_entity:
            group, key = field.split(".", 1)
            annotation = source.get(group, {}).get(key)
            value = (
                annotation.get("value") if isinstance(annotation, dict) else annotation
            )
            result.setdefault(group, {})[key] = value
        return result
