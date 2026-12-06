"""Compare predicted field occurrences with original DocILE annotation boxes."""

import re
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from rapidfuzz.distance import Levenshtein


class FieldValueNormalizer:
    """Compare selected field values across supported text formats."""

    _CURRENCY = r"(?:US\$|USD|EUR|GBP|\$|€|£|CR)"
    FUZZY_FIELDS = frozenset(
        {
            "invoice.client_name",
            "invoice.seller_name",
            "invoice.client_address",
            "invoice.seller_address",
        }
    )
    FUZZY_THRESHOLD = 0.85

    @classmethod
    def strip_currency(cls, value: str) -> str:
        """Remove currency prefixes, suffixes, and whitespace."""
        compact = "".join(value.split())
        return re.sub(
            rf"^(?:{cls._CURRENCY})+|(?:{cls._CURRENCY})+$",
            "",
            compact,
            flags=re.IGNORECASE,
        )

    @classmethod
    def canonical_amount(cls, value: str | None) -> Decimal | None:
        """Parse an amount with common separators and round it to cents."""
        if not value:
            return None
        compact = "".join(value.split()).rstrip(".:")
        negative = False
        if compact.startswith("(") and compact.endswith(")"):
            negative = True
            compact = compact[1:-1]
        elif compact.startswith(("+", "-")):
            negative = compact[0] == "-"
            compact = compact[1:]
        cleaned = cls.strip_currency(compact).rstrip(".:")
        if cleaned.startswith(("+", "-")):
            negative = negative or cleaned[0] == "-"
            cleaned = cleaned[1:]
        if not any(char.isdigit() for char in cleaned):
            return None

        if "," in cleaned and "." in cleaned:
            separator = max(cleaned.rfind(","), cleaned.rfind("."))
            whole, fraction = cleaned[:separator], cleaned[separator + 1 :]
            if fraction.isdecimal() and len(fraction) in (1, 2):
                cleaned = whole.replace(",", "").replace(".", "") + "." + fraction
            else:
                cleaned = cleaned.replace(",", "")
        elif cleaned.count(".") > 1:
            parts = cleaned.split(".")
            if len(parts[-1]) == 2 and all(len(part) == 3 for part in parts[1:-1]):
                cleaned = "".join(parts[:-1]) + "." + parts[-1]
        elif "," in cleaned:
            whole, fraction = cleaned.rsplit(",", 1)
            separator = "." if len(fraction) == 2 and fraction.isdecimal() else ""
            cleaned = whole.replace(",", "") + separator + fraction

        try:
            parsed = Decimal(cleaned).quantize(Decimal("0.01"))
            return -parsed if negative and parsed != 0 else parsed
        except InvalidOperation:
            return None

    @staticmethod
    def compact_alnum(value: str | None) -> str:
        """Keep only lowercase letters and digits."""
        return "".join(char for char in (value or "").lower() if char.isalnum())

    @staticmethod
    def best_anls(prediction: str | None, accepted: list[str]) -> float:
        """Return the largest normalized Levenshtein similarity."""
        if not accepted or not prediction:
            return float(not accepted and not prediction)
        actual = " ".join(prediction.lower().split())
        return max(
            1.0
            - Levenshtein.normalized_distance(actual, " ".join(value.lower().split()))
            for value in accepted
        )

    @staticmethod
    def digit_runs(value: str | None) -> tuple[str, ...]:
        """Return digit runs in reading order for address safeguards."""
        return tuple(re.findall(r"\d+", value or ""))

    @classmethod
    def fuzzy_similarity(cls, prediction: str | None, reference: str | None) -> float:
        """Return normalized Levenshtein similarity after case and space cleanup."""
        return cls.best_anls(prediction, [reference] if reference else [])

    @classmethod
    def is_fuzzy_match(
        cls, field: str, prediction: str | None, reference: str | None
    ) -> bool:
        """Check the fuzzy diagnostic threshold and address digit safeguard."""
        if field not in cls.FUZZY_FIELDS:
            return False
        if not prediction or not reference:
            return False
        if field.endswith("_address") and cls.digit_runs(prediction) != cls.digit_runs(
            reference
        ):
            return False
        return cls.fuzzy_similarity(prediction, reference) >= cls.FUZZY_THRESHOLD

    @classmethod
    def is_normalized_match(
        cls,
        field: str,
        actual: str | None,
        accepted: list[str],
        *,
        present: bool,
        returned: bool,
    ) -> bool:
        """Compare amounts by value and other fields by letters and digits."""
        if not present or not returned:
            return not present and not returned
        text = FieldOccurrenceEvaluator.normalize(actual)
        if any(text == FieldOccurrenceEvaluator.normalize(value) for value in accepted):
            return True
        if field in {"subtotal.total", "subtotal.tax"}:
            amount = cls.canonical_amount(actual)
            return amount is not None and any(
                amount == cls.canonical_amount(value) for value in accepted
            )
        compact = cls.compact_alnum(actual)
        return bool(compact) and any(
            compact == cls.compact_alnum(value) for value in accepted
        )


@dataclass
class FieldOccurrenceEvaluator:
    """Match complete values once per annotation and prediction.

    Attributes:
        min_iou: Required box intersection over union on the same page.
    """

    min_iou: float = 0.5

    _FUZZY_FIELDS = FieldValueNormalizer.FUZZY_FIELDS

    def __post_init__(self) -> None:
        """Require a positive overlap threshold of at most one."""
        if not 0 < self.min_iou <= 1:
            raise ValueError("min_iou must be greater than zero and at most one")

    @staticmethod
    def normalize(value):
        """Collapse whitespace; preserve spelling, case, and numeric format."""
        return " ".join(value.split()) if isinstance(value, str) else value

    @staticmethod
    def accepted_values(annotation, fallback=None) -> list:
        """Return all annotated values, or the stored value for older records.

        Args:
            annotation: Source field with an optional source_values list.
            fallback: Stored single value when source_values is unavailable.

        Returns:
            Unique nonempty values. An explicitly empty source_values list has
            no accepted values; it does not fall back to the stored value.
        """
        values = (
            annotation["source_values"]
            if isinstance(annotation, dict) and "source_values" in annotation
            else [fallback]
        )
        return list(dict.fromkeys(value for value in values if value not in (None, "")))

    @staticmethod
    def iou(left: list, right: list) -> float:
        """Calculate overlap for two normalized axis-aligned boxes."""
        intersection = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
            0, min(left[3], right[3]) - max(left[1], right[1])
        )
        left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
        right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
        union = left_area + right_area - intersection
        return intersection / union if union else 0.0

    @staticmethod
    def references(annotation) -> list[dict] | None:
        """Read aligned occurrence text, page, and box lists.

        Returns:
            An empty list for an absent field. None means occurrence metadata is
            unavailable. Canonical values cannot replace occurrence text.

        Raises:
            ValueError: Supplied occurrence lists have different lengths.
        """
        if annotation is None:
            return []
        keys = ("source_values", "pages", "bbox")
        if not isinstance(annotation, dict) or not all(
            key in annotation for key in keys
        ):
            return None
        values, pages, boxes = (annotation[key] for key in keys)
        if len({len(values), len(pages), len(boxes)}) != 1:
            raise ValueError(
                "Occurrence text, pages, and boxes must have equal lengths"
            )
        return [
            {"value": value, "page": page, "bbox": box}
            for value, page, box in zip(values, pages, boxes, strict=True)
        ]

    @staticmethod
    def _assign(edges: list[list[int]]) -> dict[int, int]:
        """Find a maximum one-to-one assignment with augmenting paths."""
        owners: dict[int, int] = {}
        for root in range(len(edges)):
            queue = deque([root])
            visited = {root}
            parents: dict[int, int] = {}
            free = None
            while queue and free is None:
                prediction = queue.popleft()
                for reference in edges[prediction]:
                    if reference in parents:
                        continue
                    parents[reference] = prediction
                    if reference not in owners:
                        free = reference
                        break
                    owner = owners[reference]
                    if owner not in visited:
                        visited.add(owner)
                        queue.append(owner)
            if free is None:
                continue
            reverse = {
                prediction: reference for reference, prediction in owners.items()
            }
            while True:
                prediction = parents[free]
                previous = reverse.get(prediction)
                owners[free] = prediction
                if previous is None:
                    break
                free = previous
        return {prediction: reference for reference, prediction in owners.items()}

    def _pairs(
        self,
        assignment: dict[int, int],
        predictions: list[dict],
        references: list[dict],
    ) -> list[dict]:
        """Report assigned indices and overlap in prediction order."""
        return [
            {
                "prediction_index": prediction,
                "reference_index": reference,
                "iou": self.iou(
                    predictions[prediction]["bbox"], references[reference]["bbox"]
                ),
            }
            for prediction, reference in sorted(assignment.items())
        ]

    def evaluate(
        self, predictions: list[dict], annotation, expected, *, field: str | None = None
    ) -> dict:
        """Score candidates without changing the model's selected value.

        Args:
            predictions: One field's candidates with normalized boxes.
            annotation: Original field annotation with aligned occurrence lists.
            expected: Stored value used when annotation source_values is absent.

        Returns:
            Matched index pairs, unmatched indices, counts, and candidate recovery.
            Counts are None when occurrence metadata is unavailable.
        """
        references = self.references(annotation)
        accepted = self.accepted_values(annotation, expected)
        recovered = (
            any(
                self.normalize(candidate["value"]) == self.normalize(value)
                for candidate in predictions
                for value in accepted
            )
            if accepted
            else None
        )
        result = {
            "accepted_values": accepted,
            "candidate_recovered": recovered,
            "occurrences_available": references is not None,
            "references": references,
            "pairs": [],
            "unmatched_predictions": None,
            "unmatched_references": None,
            "true_positives": None,
            "false_positives": None,
            "false_negatives": None,
            "spatial_pairs": None,
            "spatial_true_positives": None,
            "spatial_false_positives": None,
            "spatial_false_negatives": None,
            "fuzzy_occurrences_available": (
                references is not None and field in self._FUZZY_FIELDS
            ),
            "fuzzy_pairs": None,
            "fuzzy_unmatched_predictions": None,
            "fuzzy_unmatched_references": None,
            "fuzzy_true_positives": None,
            "fuzzy_false_positives": None,
            "fuzzy_false_negatives": None,
        }
        if references is None:
            return result
        spatial_edges = [
            [
                index
                for index, reference in enumerate(references)
                if prediction["page"] == reference["page"]
                and self.iou(prediction["bbox"], reference["bbox"]) >= self.min_iou
            ]
            for prediction in predictions
        ]
        edges = [
            [
                index
                for index in indices
                if self.normalize(prediction["value"])
                == self.normalize(references[index]["value"])
            ]
            for prediction, indices in zip(predictions, spatial_edges, strict=True)
        ]
        assignment = self._assign(edges)
        spatial_assignment = self._assign(spatial_edges)
        fuzzy_available = field in self._FUZZY_FIELDS
        fuzzy_assignment = {}
        similarities = {}
        if fuzzy_available:
            fuzzy_edges = []
            for prediction_index, prediction in enumerate(predictions):
                edges_for_prediction = []
                for reference_index in spatial_edges[prediction_index]:
                    reference = references[reference_index]
                    predicted_text = prediction["value"]
                    reference_text = reference["value"]
                    if not FieldValueNormalizer.is_fuzzy_match(
                        field, predicted_text, reference_text
                    ):
                        continue
                    edges_for_prediction.append(reference_index)
                    similarities[(prediction_index, reference_index)] = (
                        FieldValueNormalizer.fuzzy_similarity(
                            predicted_text, reference_text
                        )
                    )
                fuzzy_edges.append(edges_for_prediction)
            fuzzy_assignment = self._assign(fuzzy_edges)
        result.update(
            pairs=self._pairs(assignment, predictions, references),
            unmatched_predictions=[
                index for index in range(len(predictions)) if index not in assignment
            ],
            unmatched_references=[
                index
                for index in range(len(references))
                if index not in assignment.values()
            ],
            true_positives=len(assignment),
            false_positives=len(predictions) - len(assignment),
            false_negatives=len(references) - len(assignment),
            spatial_pairs=self._pairs(spatial_assignment, predictions, references),
            spatial_true_positives=len(spatial_assignment),
            spatial_false_positives=len(predictions) - len(spatial_assignment),
            spatial_false_negatives=len(references) - len(spatial_assignment),
            fuzzy_pairs=[
                {
                    **pair,
                    "similarity": similarities[
                        (pair["prediction_index"], pair["reference_index"])
                    ],
                }
                for pair in self._pairs(fuzzy_assignment, predictions, references)
            ]
            if fuzzy_available
            else None,
            fuzzy_unmatched_predictions=[
                index
                for index in range(len(predictions))
                if index not in fuzzy_assignment
            ]
            if fuzzy_available
            else None,
            fuzzy_unmatched_references=[
                index
                for index in range(len(references))
                if index not in fuzzy_assignment.values()
            ]
            if fuzzy_available
            else None,
            fuzzy_true_positives=len(fuzzy_assignment) if fuzzy_available else None,
            fuzzy_false_positives=(
                len(predictions) - len(fuzzy_assignment) if fuzzy_available else None
            ),
            fuzzy_false_negatives=(
                len(references) - len(fuzzy_assignment) if fuzzy_available else None
            ),
        )
        return result

    @staticmethod
    def _micro_scores(available: list[dict], prefix: str = "") -> dict:
        """Sum occurrence counts and compute micro scores."""
        tp = sum(row[f"{prefix}true_positives"] for row in available)
        fp = sum(row[f"{prefix}false_positives"] for row in available)
        fn = sum(row[f"{prefix}false_negatives"] for row in available)
        return {
            f"{prefix}true_positives": tp,
            f"{prefix}false_positives": fp,
            f"{prefix}false_negatives": fn,
            f"{prefix}precision": tp / (tp + fp) if tp + fp else 0.0,
            f"{prefix}recall": tp / (tp + fn) if tp + fn else 0.0,
            f"{prefix}f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }

    @staticmethod
    def summarize(results: list[dict]) -> dict:
        """Compute micro occurrence scores and any-reference candidate recall."""
        available = [row for row in results if row["occurrences_available"]]
        candidates = [
            row["candidate_recovered"]
            for row in results
            if row["candidate_recovered"] is not None
        ]
        fuzzy = [
            row for row in available if row.get("fuzzy_occurrences_available", False)
        ]
        return {
            "evaluated_document_fields": len(available),
            "unavailable_document_fields": len(results) - len(available),
            **FieldOccurrenceEvaluator._micro_scores(available),
            **FieldOccurrenceEvaluator._micro_scores(
                [
                    row
                    for row in available
                    if row.get("spatial_true_positives") is not None
                ],
                "spatial_",
            ),
            "candidate_expected": len(candidates),
            "candidate_recovered": sum(candidates),
            "candidate_recall": sum(candidates) / len(candidates)
            if candidates
            else None,
            "fuzzy_evaluated_document_fields": len(fuzzy),
            **FieldOccurrenceEvaluator._micro_scores(fuzzy, "fuzzy_"),
        }
