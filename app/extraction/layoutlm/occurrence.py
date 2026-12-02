"""Compare predicted field occurrences with original DocILE annotation boxes."""

from collections import deque
from dataclasses import dataclass


@dataclass
class FieldOccurrenceEvaluator:
    """Match complete values once per annotation and prediction.

    Attributes:
        min_iou: Required box intersection over union on the same page.
    """

    min_iou: float = 0.5

    def __post_init__(self) -> None:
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

    def evaluate(self, predictions: list[dict], annotation, expected) -> dict:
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
        }
        if references is None:
            return result
        edges = [
            [
                index
                for index, reference in enumerate(references)
                if prediction["page"] == reference["page"]
                and self.normalize(prediction["value"])
                == self.normalize(reference["value"])
                and self.iou(prediction["bbox"], reference["bbox"]) >= self.min_iou
            ]
            for prediction in predictions
        ]
        assignment = self._assign(edges)
        result.update(
            pairs=[
                {
                    "prediction_index": prediction,
                    "reference_index": reference,
                    "iou": self.iou(
                        predictions[prediction]["bbox"], references[reference]["bbox"]
                    ),
                }
                for prediction, reference in sorted(assignment.items())
            ],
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
        )
        return result

    @staticmethod
    def summarize(results: list[dict]) -> dict:
        """Compute micro occurrence scores and any-reference candidate recall."""
        available = [row for row in results if row["occurrences_available"]]
        tp = sum(row["true_positives"] for row in available)
        fp = sum(row["false_positives"] for row in available)
        fn = sum(row["false_negatives"] for row in available)
        candidates = [
            row["candidate_recovered"]
            for row in results
            if row["candidate_recovered"] is not None
        ]
        return {
            "evaluated_document_fields": len(available),
            "unavailable_document_fields": len(results) - len(available),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "candidate_expected": len(candidates),
            "candidate_recovered": sum(candidates),
            "candidate_recall": sum(candidates) / len(candidates)
            if candidates
            else None,
        }
