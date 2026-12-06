"""Decode LayoutLM word predictions into document fields."""

import json
from dataclasses import dataclass

import pandas as pd

from app.extraction.layoutlm.address import AddressNameAssociator, AddressReconstructor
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
        if "field" in words:
            return [
                span
                for _, group in words.groupby("field", sort=False)
                for span in self._decode(group)
            ]
        return self._decode(words)

    def _decode(self, words: pd.DataFrame) -> list[dict]:
        """Decode one head without removing predictions from another head."""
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
                    "source_words": [],
                }
                spans.append(active)
            active["end"] = word["word_index"] + 1
            active["words"].append(word["text"])
            active["scores"].append(word["confidence"])
            active["source_words"].append(
                {
                    "word_index": word["word_index"],
                    "text": word["text"],
                    "bbox": box,
                    "confidence": word["confidence"],
                }
            )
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
        join_address_fragments: Join addresses only to reproduce older experiments.
        address_gap_ratio: Shared gap override in OCR word heights. None uses
            client six and seller two. Zero disables grouping.
        address_name_gap_ratio: Maximum name-to-address gap in OCR word heights;
            zero disables name association.
    """

    schema: InvoiceLabelSchema
    join_address_fragments: bool = False
    address_gap_ratio: float | None = None
    address_name_gap_ratio: float = 2.0

    def __post_init__(self) -> None:
        """Check the address gap before building any document output."""
        AddressReconstructor(self.address_gap_ratio)
        AddressNameAssociator(self.address_name_gap_ratio)

    def _candidates(self, entities: list[dict]) -> list[dict]:
        """Use the same address blocks for selected values and occurrence scores."""
        grouped = (
            entities
            if self.join_address_fragments
            else AddressReconstructor(self.address_gap_ratio).reconstruct(entities)
        )
        associated = (
            grouped
            if self.join_address_fragments
            else AddressNameAssociator(self.address_name_gap_ratio).associate(grouped)
        )
        return sorted(associated, key=lambda span: (span["page"], span["start"]))

    def build(self, entities: list[dict]) -> dict:
        """Select totals on their last candidate page and other fields by confidence.

        Args:
            entities: Spans for one document, with canonical field-path labels.

        Returns:
            Nested invoice JSON. Fields without candidates contain None. Tied
            candidates use the first occurrence in page reading order. Nearby
            aligned address fragments form one candidate on the same page.
            subtotal.total uses the most confident candidate on the last page
            with a total prediction, even when an earlier page is more confident.
        """
        result = {}
        ordered = self._candidates(entities)
        for field in self.schema.field_to_entity:
            group, key = field.split(".", 1)
            candidates = [span for span in ordered if span["label"] == field]
            if candidates and field == "subtotal.total":
                last_page = max(span["page"] for span in candidates)
                candidates = [span for span in candidates if span["page"] == last_page]
            value = None
            if (
                candidates
                and self.join_address_fragments
                and field.endswith("_address")
            ):
                value = "\n".join(dict.fromkeys(span["text"] for span in candidates))
            elif candidates:
                value = max(candidates, key=lambda span: span["confidence"])["text"]
            result.setdefault(group, {})[key] = value
        return result

    def matches(self, entities: list[dict]) -> dict[str, list[dict]]:
        """Return every predicted occurrence, including repeated values.

        Args:
            entities: Decoded spans for one document with boxes on a 0–1000 scale.

        Returns:
            Candidates by field path. Pages start at zero. Boxes use normalized
            [left, top, right, bottom] coordinates from zero to one. Confidence
            is the mean word probability, not a calibrated field probability.
            These are predictions, not confirmed reference matches.
        """
        ordered = self._candidates(entities)
        return {
            field: [
                {
                    "value": span["text"],
                    "confidence": span["confidence"],
                    "page": span["page"],
                    "bbox": [coordinate / 1000 for coordinate in span["bbox"]],
                    **(
                        {
                            "associated_name": {
                                "value": span["associated_name"]["text"],
                                "confidence": span["associated_name"]["confidence"],
                                "page": span["associated_name"]["page"],
                                "bbox": [
                                    coordinate / 1000
                                    for coordinate in span["associated_name"]["bbox"]
                                ],
                            }
                        }
                        if "associated_name" in span
                        else {}
                    ),
                }
                for span in ordered
                if span["label"] == field
            ]
            for field in self.schema.field_to_entity
        }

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
