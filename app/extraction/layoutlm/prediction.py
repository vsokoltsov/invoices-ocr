"""Decode LayoutLM word predictions into document fields."""

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from app.extraction.layoutlm.address import AddressNameAssociator, AddressReconstructor
from app.extraction.layoutlm.occurrence import FieldValueNormalizer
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

    def decode(self, words: pd.DataFrame | Sequence[dict]) -> list[dict]:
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
        if isinstance(words, pd.DataFrame):
            if words.empty:
                return []
            return self.decode_records(words.to_dict("records"))
        return self.decode_records(words)

    def decode_records(self, records: Sequence[dict]) -> list[dict]:
        """Decode word records without building a DataFrame.

        Args:
            records: Word dictionaries with the same fields as ``decode``.

        Returns:
            Field spans ordered by document, page, and word index.
        """
        if not records:
            return []
        if any("head" in record for record in records):
            group_column = "head"
        elif any("field" in record for record in records):
            group_column = "field"
        else:
            group_column = None
        if group_column is None:
            return self._decode_records(records)
        groups: dict[object, list[dict]] = {}
        for record in records:
            groups.setdefault(record[group_column], []).append(record)
        return [
            span for group in groups.values() for span in self._decode_records(group)
        ]

    def _decode_records(self, records: Sequence[dict]) -> list[dict]:
        """Decode one head without removing predictions from another head."""
        if not records:
            return []
        by_confidence = sorted(records, key=lambda record: -record["confidence"])
        unique: dict[tuple, dict] = {}
        for record in by_confidence:
            key = (record["document_id"], record["page"], record["word_index"])
            if key not in unique:
                unique[key] = record
        ordered = sorted(
            unique.values(),
            key=lambda record: (
                record["document_id"],
                record["page"],
                record["word_index"],
            ),
        )
        spans: list[dict] = []
        active: dict | None = None
        for word in ordered:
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
            client six and seller three. Zero disables grouping.
        address_name_gap_ratio: Maximum name-to-address gap in OCR word heights;
            zero disables name association.
        grouped: Hide auxiliary amount fields used by grouped classifier heads.
        min_selection_confidence: Minimum candidate confidence required for
            field selection. Zero disables confidence filtering.
    """

    schema: InvoiceLabelSchema
    join_address_fragments: bool = False
    address_gap_ratio: float | None = None
    address_name_gap_ratio: float = 2.0
    grouped: bool = False
    min_selection_confidence: float = 0.35

    _DATE_PART = r"(?:\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?)"
    _DATE_RANGE = re.compile(
        rf"(?<!\d)(?:{_DATE_PART}\s*[-–—/]\s*{_DATE_PART}|"
        rf"{_DATE_PART}\s*[-–—]|[-–—]\s*{_DATE_PART})(?!\d)"
    )

    def __post_init__(self) -> None:
        """Check the address gaps and selection floor before building output."""
        AddressReconstructor(self.address_gap_ratio)
        AddressNameAssociator(self.address_name_gap_ratio)
        TotalSelector(self.min_selection_confidence)

    def _candidates(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> list[dict]:
        """Use the same reconstructed spans for selection and occurrence scores."""
        entities = self._join_names(entities, context_words or [])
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
        """Prefer a name-aligned address and an upper-page seller header."""
        score = address["confidence"]
        if address["label"] == "invoice.seller_address":
            y = address["bbox"][1] / 1000
            score += 0.05 if y < 0.35 else -0.10 if y >= 2 / 3 else 0.0
        names = [name for name in names if name["confidence"] >= 0.8]
        if names:
            primary = max(names, key=lambda span: span["confidence"])
            if (
                primary.get("document_id") == address.get("document_id")
                and primary["page"] == address["page"]
                and (
                    AddressReconstructor._same_line(primary, address)
                    and min(primary["bbox"][2], address["bbox"][2])
                    > max(primary["bbox"][0], address["bbox"][0])
                    or address.get("associated_name") == primary
                    or math.isfinite(
                        AddressNameAssociator(2.5)._distance(primary, address)
                    )
                )
            ):
                score += 0.05
        return score

    @staticmethod
    def _join_names(entities: list[dict], context_words: list[dict]) -> list[dict]:
        """Join consecutive name lines of the same role across a tight clear gap."""
        result = []
        last = {}
        for span in sorted(entities, key=lambda item: (item["page"], item["start"])):
            if span["label"] in {"invoice.seller_name", "invoice.client_name"}:
                key = (span.get("document_id"), span["page"], span["label"])
                if key in last:
                    prior = result[last[key]]
                    height = AddressReconstructor._height([prior, span])
                    a, b = prior["bbox"], span["bbox"]
                    if (
                        height > 0
                        and not AddressReconstructor._same_line(prior, span)
                        and abs(a[0] - b[0]) <= 1.5 * height
                        and 0 <= b[1] - a[3] <= 1.2 * height
                        and not AddressReconstructor._blocks_vertical_merge(
                            [prior], span, False, context_words
                        )
                        and len(
                            AddressReconstructor.group_lines(
                                [
                                    word
                                    for member in (prior, span)
                                    for word in member.get("source_words", [member])
                                ]
                            )
                        )
                        <= 2
                        and not any(
                            word.get("document_id", span.get("document_id"))
                            == span.get("document_id")
                            and word.get("page", span["page"]) == span["page"]
                            and min(a[0], b[0]) <= word["bbox"][0]
                            and word["bbox"][2] <= max(a[2], b[2])
                            and (
                                AddressReconstructor._same_line(word, prior)
                                or AddressReconstructor._same_line(word, span)
                            )
                            and word.get("word_index")
                            not in {
                                word_index
                                for member in (prior, span)
                                for word_index in (
                                    [
                                        source["word_index"]
                                        for source in member["source_words"]
                                    ]
                                    if member.get("source_words")
                                    else range(member["start"], member["end"])
                                )
                            }
                            for word in context_words
                        )
                    ):
                        result[last[key]] = AddressReconstructor._assemble(
                            [prior, span]
                        )
                        continue
                last[key] = len(result)
            result.append(span)
        return result

    @staticmethod
    def _cleanest(
        winner: dict[str, Any],
        candidates: list[dict[str, Any]],
        score_fn: Callable[[dict[str, Any]], float] | None = None,
    ) -> dict[str, Any]:
        """Break close score ties between similar party values."""
        scorer = score_fn or (lambda span: float(span["confidence"]))
        winner_score = scorer(winner)

        def quality(span: dict[str, Any]) -> tuple[bool, float, bool]:
            """Prefer a complete postal code and fewer stray marks."""
            text = span["text"]
            postal = span["label"].endswith("_address") and bool(
                re.search(r"(?<![\d-])\d{5}(?:-\d{4})?(?![\d-])", text)
            )
            compact = "".join(text.split())
            return (
                postal,
                sum(c.isalnum() for c in compact) / max(1, len(compact)),
                span is winner,
            )

        return max(
            (
                span
                for span in candidates
                if span is winner
                or (
                    abs(scorer(span) - winner_score) <= 0.0300000001
                    and FieldValueNormalizer.fuzzy_similarity(
                        span["text"], winner["text"]
                    )
                    >= 0.75
                )
            ),
            key=quality,
        )

    @classmethod
    def _is_date_range(cls, text: str) -> bool:
        """Identify billing-period date ranges."""
        return bool(cls._DATE_RANGE.search(text.strip()))

    @classmethod
    def _date_score(cls, span: dict) -> float:
        """Penalize date-range strings relative to standalone invoice dates."""
        return span["confidence"] - (0.20 if cls._is_date_range(span["text"]) else 0.0)

    @staticmethod
    def _prefer_fuller_party_spans(candidates: list[dict]) -> list[dict]:
        """Drop cross-page spans that are token subsequences of fuller spans."""
        tokens = [re.findall(r"\w+", span["text"].casefold()) for span in candidates]
        keep = [True] * len(candidates)
        for short_index, short_tokens in enumerate(tokens):
            if not short_tokens:
                continue
            for full_index, full_tokens in enumerate(tokens):
                if (
                    short_index == full_index
                    or candidates[short_index]["page"] == candidates[full_index]["page"]
                    or len(short_tokens) >= len(full_tokens)
                ):
                    continue
                short_position = 0
                for token in full_tokens:
                    if token == short_tokens[short_position]:
                        short_position += 1
                        if short_position == len(short_tokens):
                            break
                contained = short_position == len(short_tokens)
                if (
                    contained
                    and candidates[full_index]["confidence"]
                    >= candidates[short_index]["confidence"] - 0.15
                ):
                    keep[short_index] = False
                    break
        return [span for index, span in enumerate(candidates) if keep[index]]

    def build(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> dict:
        """Select invoice values from predictions for one document.

        Args:
            entities: Spans for one document, with canonical field-path labels.
            context_words: OCR words used to stop joins across intervening lines.

        Returns:
            Nested invoice JSON. Fields without candidates above
            min_selection_confidence contain None. Tied candidates use the first
            occurrence in page reading order. Totals use amount clusters.
            Addresses use nearby names of the same role and the seller header position. Invoice dates prefer single
            dates over billing ranges.
        """
        result = {}
        ordered = self._candidates(entities, context_words)
        for field in self._public_fields():
            group, key = field.split(".", 1)
            candidates = [span for span in ordered if span["label"] == field]
            value = None
            if field == "subtotal.total":
                value = TotalSelector(self.min_selection_confidence).select(candidates)
            else:
                if self.min_selection_confidence > 0:
                    candidates = [
                        span
                        for span in candidates
                        if span["confidence"] >= self.min_selection_confidence
                    ]
                if field in {
                    "invoice.client_name",
                    "invoice.client_address",
                    "invoice.seller_name",
                    "invoice.seller_address",
                }:
                    candidates = self._prefer_fuller_party_spans(candidates)
                if (
                    candidates
                    and self.join_address_fragments
                    and field.endswith("_address")
                ):
                    value = "\n".join(
                        dict.fromkeys(span["text"] for span in candidates)
                    )
                elif len(candidates) > 1 and field in {
                    "invoice.client_address",
                    "invoice.seller_address",
                }:
                    role = field.replace("_address", "_name")
                    names = [span for span in ordered if span["label"] == role]
                    winner = max(
                        candidates, key=lambda span: self._address_score(span, names)
                    )
                    value = self._cleanest(
                        winner,
                        candidates,
                        score_fn=lambda span: self._address_score(span, names),
                    )["text"]
                elif (
                    len(candidates) > 1
                    and field == "invoice.invoice_date"
                    and any(
                        not self._is_date_range(span["text"]) for span in candidates
                    )
                ):
                    value = max(candidates, key=self._date_score)["text"]
                elif candidates:
                    winner = max(candidates, key=lambda span: span["confidence"])
                    if field in {"invoice.seller_name", "invoice.client_name"}:
                        winner = self._cleanest(winner, candidates)
                    value = winner["text"]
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
                            "auxiliary_spans": [
                                {
                                    **signal,
                                    "bbox": [value / 1000 for value in signal["bbox"]],
                                }
                                for signal in span["auxiliary_spans"]
                            ]
                        }
                        if span.get("auxiliary_spans")
                        else {}
                    ),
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
