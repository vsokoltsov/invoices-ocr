from dataclasses import asdict, dataclass, field, replace
from typing import cast

import pandas as pd
import torch
from torch.utils.data import DataLoader

from app.extraction.batches import TensorBatchAdapter
from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.evaluation import TokenClassificationEvaluation
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.crf import span_marginals
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.metrics import CheckpointMetric, ValidationMetricsResult
from app.extraction.layoutlm.supervision import map_public_labels, public_label_lookup
from app.extraction.metrics import WindowMetrics
from app.extraction.schema import InvoiceLabelSchema


@dataclass
class LayoutLMEvaluation(TokenClassificationEvaluation[ValidationMetricsResult]):
    """Score BIO windows and document occurrences in the same inference pass.

    Attributes:
        metrics: Strict window-level metric collector.
        schema: Field paths and label IDs used by the model.
        inspection_artifacts: Optional output storage for a separate inspection pass.
    """

    metrics: WindowMetrics
    schema: InvoiceLabelSchema
    inspection_artifacts: LayoutLMArtifacts | None = None
    checkpoint_metric: CheckpointMetric = CheckpointMetric.ENTITY_F1
    collect_diagnostics: bool = False
    max_visualizations: int = 16
    _words: list[dict] = field(default_factory=list, init=False, repr=False)
    _diagnostic_words: list[dict] = field(default_factory=list, init=False, repr=False)
    _diagnostic_errors: list[dict] = field(default_factory=list, init=False, repr=False)
    _window_index: int = field(default=0, init=False, repr=False)
    _pages: list[dict] = field(default_factory=list, init=False, repr=False)
    _grouped: bool = field(default=False, init=False, repr=False)
    _label_lookup: torch.Tensor | None = field(default=None, init=False, repr=False)
    _label_lookup_cpu: list[int] = field(default_factory=list, init=False, repr=False)
    _metric_schema: InvoiceLabelSchema | None = field(
        default=None, init=False, repr=False
    )

    batch_adapter = TensorBatchAdapter(
        ("input_ids", "attention_mask", "bbox", "pixel_values")
    )

    @property
    def ignore_index(self) -> int:
        return self.metrics.ignore_index

    def reset(self) -> None:
        public_schema, lookup = public_label_lookup(self.schema, grouped=self._grouped)
        self._metric_schema = public_schema
        self._label_lookup = lookup.to(self.device)
        self._label_lookup_cpu = lookup.tolist()
        if self.metrics.id2label != public_schema.id2label:
            self.metrics = WindowMetrics(
                public_schema.id2label, self.metrics.ignore_index
            )
        self.metrics.reset()
        self._words.clear()
        self._diagnostic_words.clear()
        self._diagnostic_errors.clear()
        self._window_index = 0

    def update(
        self,
        batch: dict,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss: torch.Tensor,
    ) -> None:
        """Add window metrics and decoded words for one batch."""
        if self._pages:
            self._grouped = (
                ClassifierMode.from_page(self._pages[0]) == ClassifierMode.GROUPED
            )
        if self._label_lookup is None:
            metric_schema, lookup = public_label_lookup(
                self.schema, grouped=self._grouped
            )
            self._metric_schema = metric_schema
            self._label_lookup = lookup.to(labels.device)
            self._label_lookup_cpu = lookup.tolist()
        metric_schema = self._metric_schema
        assert metric_schema is not None
        assert self._label_lookup is not None
        if self.metrics.id2label != metric_schema.id2label:
            self.metrics = WindowMetrics(
                metric_schema.id2label, self.metrics.ignore_index
            )
        crf = getattr(self.model, "crf", None)
        predictions = (
            crf.decode(logits, batch["word_ids"])
            if crf is not None
            else logits.argmax(dim=-1)
        )
        probabilities = span_marginals(
            crf,
            logits,
            batch["word_ids"],
            line_items=any(
                path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY
            ),
        )
        mapped_predictions = map_public_labels(
            predictions, self._label_lookup, self.ignore_index
        )
        mapped_targets = map_public_labels(
            labels, self._label_lookup, self.ignore_index
        )
        self.metrics.update(
            logits, mapped_targets, loss, predictions=mapped_predictions
        )
        layout = FieldHeadLayout.from_schema(
            self.schema, ClassifierMode.from_page(self._pages[0] if self._pages else {})
        )
        batch_word_ids = batch["word_ids"].cpu()
        label_lookup_cpu = self._label_lookup_cpu
        collect_diag = self.collect_diagnostics or self.inspection_artifacts is not None
        mapped_targets_cpu = mapped_targets.cpu() if collect_diag else None
        mapped_predictions_cpu = mapped_predictions.cpu() if collect_diag else None
        for window in FieldWindow.from_batch(
            logits,
            labels,
            predictions=predictions,
            probabilities=probabilities,
            layout=layout,
        ):
            page = self._pages[int(batch["page_index"][window.batch_index])]
            valid = batch_word_ids[window.batch_index] >= 0
            word_ids = batch_word_ids[window.batch_index][valid].tolist()
            guesses = window.predictions[valid].tolist()
            scores = window.confidence[valid].tolist()
            report_columns = layout.report_columns(window.head_index)
            predicted_names = [
                metric_schema.id2label.get(label_lookup_cpu[guess], "O")
                for guess in guesses
            ]
            auxiliary = window.word_scores(valid)
            self._words.extend(
                {
                    "document_id": page["document_id"],
                    "page": page["page"],
                    "word_index": word_id,
                    "text": page["words"][word_id],
                    "bbox": page["boxes"][word_id],
                    "predicted_label": predicted_name,
                    "confidence": score,
                    **report_columns,
                    **amount_scores,
                }
                for word_id, predicted_name, score, amount_scores in zip(
                    word_ids, predicted_names, scores, auxiliary, strict=True
                )
            )
            if collect_diag and word_ids:
                assert mapped_targets_cpu is not None
                assert mapped_predictions_cpu is not None
                target_labels = mapped_targets_cpu[window.batch_index]
                predicted_labels = mapped_predictions_cpu[window.batch_index]
                if window.head_index is not None:
                    target_labels = target_labels[window.head_index]
                    predicted_labels = predicted_labels[window.head_index]
                actual = [
                    metric_schema.id2label.get(value, "O")
                    for value in target_labels[valid].tolist()
                ]
                predicted = [
                    metric_schema.id2label.get(value, "O")
                    for value in predicted_labels[valid].tolist()
                ]
                metadata = {
                    "document_id": page["document_id"],
                    "page": page["page"],
                    "window_index": self._window_index + window.batch_index,
                    **report_columns,
                }
                self._diagnostic_words.extend(
                    {**metadata, **row, **amount_scores}
                    for row, amount_scores in zip(
                        EntityErrorInspector._word_rows(
                            page, word_ids, actual, predicted, scores
                        ),
                        auxiliary,
                        strict=True,
                    )
                )
                self._diagnostic_errors.extend(
                    {**metadata, **row}
                    for row in EntityErrorInspector._entity_errors(
                        actual, predicted, word_ids, page
                    )
                )
        self._window_index += len(labels)

    def compute(self, loader: DataLoader) -> ValidationMetricsResult:
        """Combine window metrics with document metrics from decoded words."""
        result = ValidationMetricsResult.from_dict(asdict(self.metrics.compute()))
        metric_schema = (
            self._metric_schema
            or public_label_lookup(self.schema, grouped=self._grouped)[0]
        )
        decoder = (
            "grouped_bio_crf" if getattr(self.model, "crf", None) else "token_argmax"
        )
        _, _, documents = DocumentJSONInspector(
            self.schema
            if any(path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY)
            else metric_schema,
            decoder=decoder,
            o_bias=getattr(getattr(self.model, "crf", None), "o_bias", None),
            min_selection_confidence=getattr(
                self.model, "min_selection_confidence", 0.35
            ),
        ).inspect(pd.DataFrame(self._words), self._pages, epoch=0)
        documents.pop("epoch")
        items = any(
            path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY
        )
        if items:
            invalid = 0
            total = 0
            for sequence in self.metrics.predicted_sequences:
                previous = "O"
                for label in sequence:
                    total += 1
                    if label.startswith("I-") and previous not in {
                        f"B-{label[2:]}",
                        label,
                    }:
                        invalid += 1
                    previous = label
            documents["invalid_bio_rate"] = invalid / total if total else 0.0
        return replace(
            result,
            document_metrics=documents,
            checkpoint_metric=self.checkpoint_metric,
            line_items_only=items,
        )

    @property
    def has_diagnostics(self) -> bool:
        """Return whether diagnostic word and error rows were collected."""
        return bool(self._diagnostic_words)

    @property
    def collected_diagnostics(
        self,
    ) -> tuple[WindowMetrics, list[dict], list[dict], list[dict]]:
        """Return metrics, word rows, error rows, and pages from this pass."""
        return (
            self.metrics,
            self._diagnostic_words,
            self._diagnostic_errors,
            self._pages,
        )

    def evaluate(self, loader: DataLoader, epoch: int) -> ValidationMetricsResult:
        """Score windows and documents; optionally export detailed inspection.

        Args:
            loader: Evaluation windows with source page metadata.
            epoch: Saved checkpoint epoch used in inspection records.

        Returns:
            Strict BIO scores and document scores. Detailed inspection reuses
            the single evaluation pass without running the model twice.
        """
        self._pages = cast(InvoiceDataset, loader.dataset).pages
        self._grouped = (
            ClassifierMode.from_page(self._pages[0] if self._pages else {})
            == ClassifierMode.GROUPED
        )
        result = super().evaluate(loader, epoch)
        if self.inspection_artifacts is not None:
            EntityErrorInspector(
                self.model,
                self.schema,
                self.device,
                converter=cast(InvoiceDataset, loader.dataset).converter,
                max_visualizations=self.max_visualizations,
            ).save_collected(
                self.metrics,
                self._diagnostic_words,
                self._diagnostic_errors,
                self._pages,
                self.inspection_artifacts,
                epoch=epoch,
            )
        return result
