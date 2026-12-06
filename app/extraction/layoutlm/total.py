"""Merge and select predicted invoice totals."""

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from statistics import median

from app.extraction.layoutlm.occurrence import (
    FieldOccurrenceEvaluator,
    FieldValueNormalizer,
)

_CURRENCY_MARKERS = {"$", "us$", "usd", "eur", "gbp", "€", "£"}
_DECIMAL_FORM = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)\.(\d{0,2})")


class TotalCandidateMerger:
    """Pair standalone currency markers with nearby numbers on the same line."""

    @staticmethod
    def is_currency(text: str) -> bool:
        """Check whether the text contains only a currency marker."""
        return "".join(text.lower().split()).replace(".", "").replace(":", "") in (
            _CURRENCY_MARKERS
        )

    @staticmethod
    def has_digits(text: str) -> bool:
        """Check whether the text can contain an amount."""
        return any(char.isdigit() for char in text)

    @staticmethod
    def _gap(left: dict, right: dict) -> float | None:
        """Return the horizontal gap for spans close enough to pair."""
        a, b = left["bbox"], right["bbox"]
        heights = (a[3] - a[1], b[3] - b[1])
        overlap = min(a[3], b[3]) - max(a[1], b[1])
        if min(heights) <= 0 or overlap < 0.5 * min(heights):
            return None
        gap = max(0, a[0] - b[2], b[0] - a[2])
        return gap if gap <= 4 * median(heights) else None

    @staticmethod
    def _combine(left: dict, right: dict) -> dict:
        """Combine a pair in geometric reading order."""
        amount = right if TotalCandidateMerger.is_currency(left["text"]) else left
        if left["bbox"][0] > right["bbox"][0]:
            left, right = right, left
        a, b = left["bbox"], right["bbox"]
        span = {
            **amount,
            "text": f"{left['text']} {right['text']}",
            "bbox": [
                min(a[0], b[0]),
                min(a[1], b[1]),
                max(a[2], b[2]),
                max(a[3], b[3]),
            ],
            "start": min(left["start"], right["start"]),
            "end": max(left["end"], right["end"]),
            "confidence": (left["confidence"] + right["confidence"]) / 2,
        }
        if "source_words" in left or "source_words" in right:
            words = {}
            for member in (left, right):
                for word in member.get("source_words", []):
                    key = (word.get("word_index", word["text"]), tuple(word["bbox"]))
                    words.setdefault(key, word)
            span["source_words"] = list(words.values())
        contextual = max(
            (member for member in (left, right) if "context_score" in member),
            key=lambda member: abs(member["context_score"]),
            default=None,
        )
        if contextual is not None:
            span["context_score"] = contextual["context_score"]
            span["total_context"] = contextual.get("total_context", [])
        return span

    def merge(self, entities: list[dict]) -> list[dict]:
        """Replace mutually nearest pairs and preserve all other spans."""
        pages: dict[tuple, list[int]] = {}
        for index, span in enumerate(entities):
            if span["label"] == "subtotal.total":
                key = (span.get("document_id"), span["page"])
                pages.setdefault(key, []).append(index)

        replacements = {}
        removed = set()
        for indices in pages.values():
            markers = [i for i in indices if self.is_currency(entities[i]["text"])]
            numbers = [i for i in indices if self.has_digits(entities[i]["text"])]
            edges = []
            for marker in markers:
                for number in numbers:
                    gap = self._gap(entities[marker], entities[number])
                    if gap is not None:
                        edges.append((gap, marker, number))
            nearest_number = {}
            nearest_marker = {}
            for _, marker, number in sorted(edges):
                nearest_number.setdefault(marker, number)
                nearest_marker.setdefault(number, marker)
            for marker, number in nearest_number.items():
                if nearest_marker[number] == marker:
                    replacements[min(marker, number)] = self._combine(
                        entities[marker], entities[number]
                    )
                    removed.add(max(marker, number))
        return [
            replacements.get(index, span)
            for index, span in enumerate(entities)
            if index not in removed
        ]


@dataclass(frozen=True)
class _Candidate:
    """Carry one amount span and its parsed format for selection."""

    span: dict
    amount: Decimal | None
    well_formed: bool
    truncated_prefix: str | None
    rank: int

    @classmethod
    def parse(cls, span: dict, rank: int) -> "_Candidate":
        """Record whether the text is complete or can match an amount prefix."""
        text = span["text"]
        amount = FieldValueNormalizer.canonical_amount(text)
        match = _DECIMAL_FORM.fullmatch(FieldValueNormalizer.strip_currency(text))
        well_formed = match is not None and len(match[1]) == 2
        prefix = None
        if amount is not None and match is not None and not well_formed:
            digits = len(match[1])
            prefix = f"{amount:.2f}"[: -(2 - digits)]
        return cls(span, amount, well_formed, prefix, rank)


@dataclass(frozen=True)
class TotalSelector:
    """Select a complete amount from candidates for one document.

    Attributes:
        min_selection_confidence: Minimum maximum-candidate confidence required
            for a cluster to be selected. Zero disables confidence filtering.
    """

    min_selection_confidence: float = 0.0

    def __post_init__(self) -> None:
        """Reject nonfinite or out-of-range selection thresholds."""
        if (
            not math.isfinite(self.min_selection_confidence)
            or not 0 <= self.min_selection_confidence <= 1
        ):
            raise ValueError(
                "min_selection_confidence must be finite and between zero and one"
            )

    @staticmethod
    def _clusters(candidates: list[_Candidate]) -> list[list[_Candidate]]:
        """Group equal amounts and attach truncated groups to complete amounts."""
        clusters: dict[tuple, list[_Candidate]] = {}
        for candidate in candidates:
            value = candidate.amount
            if value is None:
                value = (
                    "raw",
                    FieldOccurrenceEvaluator.normalize(candidate.span["text"]),
                )
            key = (candidate.span.get("document_id"), value)
            clusters.setdefault(key, []).append(candidate)

        complete = {
            key: max(member.span["confidence"] for member in members)
            for key, members in clusters.items()
            if isinstance(key[1], Decimal)
            and any(member.well_formed for member in members)
        }
        for key, members in list(clusters.items()):
            prefixes = [member.truncated_prefix for member in members]
            if any(prefix is None for prefix in prefixes):
                continue
            longest = max(
                (prefix for prefix in prefixes if prefix is not None), key=len
            )
            targets = [
                target
                for target in complete
                if target[0] == key[0] and f"{target[1]:.2f}".startswith(longest)
            ]
            if targets:
                clusters[max(targets, key=complete.__getitem__)].extend(
                    clusters.pop(key)
                )
        return list(clusters.values())

    def select(self, candidates: list[dict]) -> str | None:
        """Rank amount clusters by confidence, agreement, context, and location."""
        amounts = [
            span for span in candidates if TotalCandidateMerger.has_digits(span["text"])
        ]
        if not amounts:
            return None

        ordered = sorted(amounts, key=lambda span: (span["page"], span["start"]))
        clusters = self._clusters(
            [_Candidate.parse(span, rank) for rank, span in enumerate(ordered)]
        )
        if self.min_selection_confidence > 0:
            clusters = [
                cluster
                for cluster in clusters
                if max(member.span["confidence"] for member in cluster)
                >= self.min_selection_confidence
            ]
            if not clusters:
                return None
        threshold = max(0.55, max(span["confidence"] for span in amounts) - 0.20)
        eligible = []
        for cluster in clusters:
            pages: dict[int, list[dict]] = {}
            for member in cluster:
                pages.setdefault(member.span["page"], []).append(member.span)
            for page, spans in pages.items():
                confidence = max(span["confidence"] for span in spans)
                if confidence >= threshold or len(pages) >= 2:
                    eligible.append(cluster)
                    break
        cluster = max(eligible or clusters, key=self._cluster_score)
        winner = max(
            cluster,
            key=lambda member: (
                member.well_formed,
                member.span["confidence"],
                -member.rank,
            ),
        )
        return winner.span["text"]

    @staticmethod
    def _cluster_score(cluster: list[_Candidate]) -> tuple[float, int, int, float]:
        """Give agreement, nearby total wording, and lower-page position soft weight."""
        members = [candidate.span for candidate in cluster]
        confidence = sum(span["confidence"] for span in members) / len(members)
        consensus = min(0.12, 0.04 * (len(members) - 1))
        context = sum(span.get("context_score", 0.0) for span in members) / len(members)
        last_page = max(span["page"] for span in members)
        page_count = max(1, last_page + 1)
        lower_position = max(
            min(1.0, max(0.0, span["bbox"][1] / 1000)) for span in members
        )
        return (
            confidence
            + consensus
            + 0.12 * context
            + 0.03 * (last_page / page_count)
            + 0.02 * lower_position,
            len({span["page"] for span in members}),
            last_page,
            -float(min(span["start"] for span in members)),
        )
