"""Shared word metrics used by LayoutLM training and evaluation."""

from dataclasses import dataclass, replace
from typing import cast

from app.extraction.word_metrics import (
    EpochMetricsResult,
    WordMetrics,
)
from app.extraction.word_metrics import (
    ValidationMetricsResult as WindowValidationMetricsResult,
)

EpochMetrics = WordMetrics


@dataclass(frozen=True, slots=True)
class ValidationMetricsResult(WindowValidationMetricsResult):
    """Add document scores to strict BIO evaluation.

    Attributes:
        document_metrics: Aggregate and per-field occurrence and selected-value
            scores. None is used when loading reports without document scores.
    """

    document_metrics: dict | None = None

    @classmethod
    def from_dict(cls, values: dict) -> "ValidationMetricsResult":
        """Restore current reports and reports saved before document scoring."""
        result = cast(
            ValidationMetricsResult,
            super(ValidationMetricsResult, cls).from_dict(values),
        )
        return replace(result, document_metrics=values.get("document_metrics"))

    @property
    def scalars(self) -> dict[str, float]:
        """Expose document scores to history and ClearML without nested reports."""
        result = dict(super(ValidationMetricsResult, self).scalars)
        if self.document_metrics is None:
            return result
        occurrences = self.document_metrics["occurrences"]
        for key in (
            "precision",
            "recall",
            "f1",
            "true_positives",
            "false_positives",
            "false_negatives",
            "evaluated_document_fields",
            "unavailable_document_fields",
        ):
            result[f"occurrence_{key}"] = float(occurrences[key])
        if occurrences["candidate_recall"] is not None:
            result["candidate_recall"] = float(occurrences["candidate_recall"])
        for key in ("exact_document_accuracy", "whitespace_document_accuracy"):
            result[key] = float(self.document_metrics[key])
        return result


__all__ = ["EpochMetrics", "EpochMetricsResult", "ValidationMetricsResult"]
