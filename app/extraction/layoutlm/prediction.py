"""Decode LayoutLM word predictions into document fields."""

import json
import math
import re
from dataclasses import dataclass

import pandas as pd

from app.extraction.layoutlm.address import AddressNameAssociator, AddressReconstructor
from app.extraction.layoutlm.supervision import public_schema
from app.extraction.layoutlm.total import TotalCandidateMerger, TotalSelector
from app.extraction.schema import InvoiceLabelSchema


@dataclass
class LayoutLMSpanDecoder:
    """Decode first-subtoken predictions without reading reference labels.

    Attributes:
        schema: Mapping from BIO entity names to invoice field paths.
    """

    schema: InvoiceLabelSchema

    _TOTAL_CONTEXT = re.compile(
        r"\b(gross|grand|total|net|subtotal|remittance|balance|due|aged|amount)\b",
        re.IGNORECASE,
    )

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
        head_column = "head" if "head" in words else "field"
        inference_columns = [
            "document_id",
            "page",
            "word_index",
            "text",
            "bbox",
            "predicted_label",
            "confidence",
        ]
        if head_column in words:
            inference_columns.append(head_column)
        words = words.loc[:, inference_columns]
        cue_words = {}
        if not words.empty:
            cue_columns = [
                "document_id",
                "page",
                "word_index",
                "text",
                "bbox",
                "confidence",
            ]
            cues = words.loc[:, cue_columns]
            cues = cues.sort_values("confidence", ascending=False, kind="stable")
            cues = cues.drop_duplicates(["document_id", "page", "word_index"])
            for record in cues.to_dict("records"):
                if self._TOTAL_CONTEXT.search(str(record["text"])):
                    key = (record["document_id"], record["page"])
                    cue_words.setdefault(key, []).append(record)
        if head_column in words:
            return [
                span
                for _, group in words.groupby(head_column, sort=False)
                for span in self._decode(group, cue_words)
            ]
        return self._decode(words, cue_words)

    def _decode(self, words: pd.DataFrame, cue_words: dict) -> list[dict]:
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
            if span["label"] == "subtotal.total":
                self._add_total_context(span, cue_words)
        return spans

    @classmethod
    def _add_total_context(cls, span: dict, cue_words: dict) -> None:
        """Score nearby OCR cues, with net and balance clues lowering the score."""
        box = span["bbox"]
        height = max(1, box[3] - box[1])
        source_indexes = {word["word_index"] for word in span["source_words"]}
        nearby = []
        page_words = cue_words.get((span["document_id"], span["page"]), ())
        for word in page_words:
            if word["word_index"] in source_indexes:
                continue
            other = (
                json.loads(word["bbox"])
                if isinstance(word["bbox"], str)
                else word["bbox"]
            )
            overlap = min(box[3], other[3]) - max(box[1], other[1])
            horizontal_gap = max(0, box[0] - other[2], other[0] - box[2])
            vertical_gap = max(0, box[1] - other[3], other[1] - box[3])
            left = other[2] <= box[0] and overlap >= -height * 0.5
            above = other[3] <= box[1] and horizontal_gap <= height * 2
            if left and horizontal_gap <= height * 4:
                nearby.append((horizontal_gap / height, word))
            elif above and vertical_gap <= height * 3:
                nearby.append((1 + vertical_gap / height, word))
        nearest = sorted(nearby, key=lambda item: (item[0], item[1]["word_index"]))[:4]
        texts = [str(word["text"]) for _, word in nearest]
        words_text = " ".join(texts).lower()
        if re.search(r"\b(net|subtotal|remittance|aged)\b", words_text) or (
            "balance" in words_text and "due" in words_text
        ):
            score = -1.0
        elif re.search(r"\b(gross|grand)\b", words_text) or re.search(
            r"\btotal\b", words_text
        ):
            score = 1.0
        else:
            score = 0.0
        span["total_context"] = texts
        span["context_score"] = score / (1 + nearest[0][0]) if nearest else 0.0


@dataclass
class InvoiceJSONBuilder:
    """Select final values using the same policy for each document.

    Attributes:
        schema: Invoice field paths included in the output, including absent fields.
        join_address_fragments: Join addresses only to reproduce older experiments.
        address_gap_ratio: Shared gap override in OCR word heights. None uses
            client six and seller three. Zero disables grouping.
        address_name_gap_ratio: Maximum name-to-address gap in OCR word heights;
            zero disables name association.
    """

    schema: InvoiceLabelSchema
    join_address_fragments: bool = False
    address_gap_ratio: float | None = None
    address_name_gap_ratio: float = 2.0
    grouped: bool = False

    def __post_init__(self) -> None:
        """Check the address gap before building any document output."""
        AddressReconstructor(self.address_gap_ratio)
        AddressNameAssociator(self.address_name_gap_ratio)

    def _candidates(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> list[dict]:
        """Use the same reconstructed spans for selection and occurrence scores."""
        grouped = (
            entities
            if self.join_address_fragments
            else AddressReconstructor(self.address_gap_ratio).reconstruct(
                entities, context_words
            )
        )
        associated = (
            grouped
            if self.join_address_fragments
            else AddressNameAssociator(self.address_name_gap_ratio).associate(grouped)
        )
        merged = TotalCandidateMerger().merge(associated)
        return sorted(merged, key=lambda span: (span["page"], span["start"]))

    def _public_fields(self) -> dict[str, str]:
        """Hide auxiliary fields only for grouped training heads."""
        return public_schema(self.schema, grouped=self.grouped).field_to_entity

    @staticmethod
    def _address_score(address: dict, names: list[dict]) -> float:
        """Give a small selection bonus to addresses aligned with their role name."""
        associator = AddressNameAssociator(gap_ratio=2.5)
        box = address["bbox"]
        for name in names:
            if (
                name["confidence"] < 0.8
                or name.get("document_id") != address.get("document_id")
                or name["page"] != address["page"]
            ):
                continue
            other = name["bbox"]
            intersects = min(box[2], other[2]) > max(box[0], other[0]) and min(
                box[3], other[3]
            ) > max(box[1], other[1])
            if intersects or math.isfinite(associator._distance(name, address)):
                return address["confidence"] + 0.05
        return address["confidence"]

    def build(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> dict:
        """Select invoice values from predictions for one document.

        Args:
            entities: Spans for one document, with canonical field-path labels.
            context_words: OCR words used to stop address joins at contact lines.

        Returns:
            Nested invoice JSON. Fields without candidates contain None. Tied
            candidates use the first occurrence in page reading order. Totals
            use amount clusters. Addresses can use nearby names of the same role.
        """
        result = {}
        ordered = self._candidates(entities, context_words)
        for field in self._public_fields():
            group, key = field.split(".", 1)
            candidates = [span for span in ordered if span["label"] == field]
            value = None
            if field == "subtotal.total":
                value = TotalSelector().select(candidates)
            elif (
                candidates
                and self.join_address_fragments
                and field.endswith("_address")
            ):
                value = "\n".join(dict.fromkeys(span["text"] for span in candidates))
            elif len(candidates) > 1 and field in {
                "invoice.client_address",
                "invoice.seller_address",
            }:
                role = field.replace("_address", "_name")
                names = [span for span in ordered if span["label"] == role]
                value = max(
                    candidates, key=lambda span: self._address_score(span, names)
                )["text"]
            elif candidates:
                value = max(candidates, key=lambda span: span["confidence"])["text"]
            result.setdefault(group, {})[key] = value
        return result

    def matches(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> dict[str, list[dict]]:
        """Return every predicted occurrence, including repeated values.

        Args:
            entities: Decoded spans for one document with boxes on a 0–1000 scale.
            context_words: OCR words used to stop address joins at contact lines.

        Returns:
            Candidates by field path. Pages start at zero. Boxes use normalized
            [left, top, right, bottom] coordinates from zero to one. Confidence
            is the mean word probability, not a calibrated field probability.
            These are predictions, not confirmed reference matches.
        """
        ordered = self._candidates(entities, context_words)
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
            for field in self._public_fields()
        }
