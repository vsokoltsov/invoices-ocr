"""Shared word metrics used by LayoutLM training and evaluation."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import cast

from app.extraction.layoutlm.supervision import map_public_labels, public_label_lookup
from app.extraction.schema import InvoiceLabelSchema
from app.extraction.word_metrics import (
    EpochMetricsResult,
    WordMetrics,
)
from app.extraction.word_metrics import (
    ValidationMetricsResult as WindowValidationMetricsResult,
)


class CheckpointMetric(StrEnum):
    """Select the validation score used for checkpoint selection."""

    ENTITY_F1 = "entity_f1"
    DOCUMENT_HYBRID = "document_hybrid"


EpochMetrics = WordMetrics


class PublicEpochMetrics(WordMetrics):
    """Score auxiliary gold and predictions as public O labels."""

    def __init__(
        self,
        schema: InvoiceLabelSchema,
        ignore_index: int = -100,
        *,
        grouped: bool = False,
    ):
        """Create word metrics with only public invoice fields."""
        self.grouped = grouped
        visible, self.label_lookup = public_label_lookup(schema, grouped=grouped)
        self._device_lookup = self.label_lookup
        self.ignore_index = ignore_index
        super().__init__(
            visible.labels, list(visible.field_to_entity.values()), ignore_index
        )

    def update(self, logits, labels, loss) -> None:
        """Map auxiliary gold and predicted IDs to O before accumulation."""
        if self._device_lookup.device != logits.device:
            self._device_lookup = self.label_lookup.to(logits.device)
        predictions = logits.argmax(dim=-1)
        mapped_predictions = map_public_labels(
            predictions, self._device_lookup, self.ignore_index
        )
        mapped_labels = map_public_labels(
            labels, self._device_lookup, self.ignore_index
        )
        self.update_predictions(mapped_predictions, mapped_labels, loss)


@dataclass(frozen=True, slots=True)
class ValidationMetricsResult(WindowValidationMetricsResult):
    """Add document scores to strict BIO evaluation.

    Attributes:
        document_metrics: Aggregate and per-field occurrence and selected-value
            scores. None is used when loading reports without document scores.
    """

    document_metrics: dict | None = None
    checkpoint_metric: CheckpointMetric = CheckpointMetric.ENTITY_F1
    line_items_only: bool = False

    @property
    def line_item_validation_score(self) -> float:
        """Return the document hybrid score for validation-only item selection."""
        assert self.line_items_only and self.document_metrics is not None
        return (
            0.35 * self.document_metrics["spatial_occurrence_f1"]
            + 0.65 * self.document_metrics["bipartite_row_f1_2d"]
        )

    @property
    def score(self) -> float:
        """Return the configured checkpoint score, or entity F1 if unavailable."""
        if (
            self.checkpoint_metric == CheckpointMetric.DOCUMENT_HYBRID
            and self.document_metrics is not None
        ):
            if self.line_items_only:
                return (
                    0.40 * self.entity_f1
                    + 0.20 * self.document_metrics.get("spatial_occurrence_f1", 0.0)
                    + 0.40 * self.document_metrics["bipartite_row_f1_2d"]
                )
            spatial_f1 = self.document_metrics["occurrences"].get("spatial_f1")
            accuracy = self.document_metrics.get("normalized_document_accuracy")
            if spatial_f1 is not None and accuracy is not None:
                macro_f1 = self.entity_report["macro avg"]["f1-score"]
                return (
                    0.50 * self.entity_f1
                    + 0.15 * macro_f1
                    + 0.20 * spatial_f1
                    + 0.15 * accuracy
                )
        return self.entity_f1

    @classmethod
    def from_dict(cls, values: dict) -> "ValidationMetricsResult":
        """Restore current reports and reports saved before document scoring."""
        result = cast(
            ValidationMetricsResult,
            super(ValidationMetricsResult, cls).from_dict(values),
        )
        return replace(
            result,
            document_metrics=values.get("document_metrics"),
            checkpoint_metric=CheckpointMetric(
                values.get("checkpoint_metric", CheckpointMetric.ENTITY_F1)
            ),
            line_items_only=values.get("line_items_only", False),
        )

    @property
    def scalars(self) -> dict[str, float]:
        """Expose document scores to history and ClearML without nested reports."""
        result = dict(super(ValidationMetricsResult, self).scalars)
        if self.document_metrics is None:
            return result
        if self.line_items_only:
            result["bipartite_row_f1_2d"] = float(
                self.document_metrics["bipartite_row_f1_2d"]
            )
            result["spatial_occurrence_f1"] = float(
                self.document_metrics["spatial_occurrence_f1"]
            )
            result["table_region_iou"] = float(
                self.document_metrics["table_region_iou"]
            )
            result["numeric_columns_entity_f1"] = (
                sum(
                    self.entity_report.get(entity, {}).get("f1-score", 0.0)
                    for entity in (
                        "ITEM_QUANTITY",
                        "ITEM_UNIT_PRICE_GROSS",
                        "ITEM_AMOUNT_GROSS",
                    )
                )
                / 3
            )
            result["item_description_f1"] = self.entity_report.get(
                "ITEM_DESCRIPTION", {}
            ).get("f1-score", 0.0)
            result["item_description_mean_anls"] = float(
                self.document_metrics.get("item_description_mean_anls", 0.0)
            )
            result["invalid_bio_rate"] = float(
                self.document_metrics.get("invalid_bio_rate", 0.0)
            )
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
        if "spatial_f1" in occurrences:
            result["spatial_occurrence_f1"] = float(occurrences["spatial_f1"])
        for key in ("exact_document_accuracy", "whitespace_document_accuracy"):
            result[key] = float(self.document_metrics[key])
        if "normalized_document_accuracy" in self.document_metrics:
            result["normalized_document_accuracy"] = float(
                self.document_metrics["normalized_document_accuracy"]
            )
        return result


__all__ = ["EpochMetrics", "EpochMetricsResult", "ValidationMetricsResult"]
