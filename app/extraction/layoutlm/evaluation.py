from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from app.extraction.batches import TensorBatchAdapter
from app.extraction.evaluation import TokenClassificationEvaluation
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.metrics import WindowMetrics
from app.extraction.schema import InvoiceLabelSchema
from app.extraction.word_metrics import ValidationMetricsResult


@dataclass
class LayoutLMEvaluation(TokenClassificationEvaluation[ValidationMetricsResult]):
    """Score first-subtoken words and optionally inspect document values.

    Attributes:
        metrics: Strict window-level metric collector.
        schema: Field paths and label IDs used by the model.
        inspection_artifacts: Optional output storage for a separate inspection pass.
    """

    metrics: WindowMetrics
    schema: InvoiceLabelSchema
    inspection_artifacts: LayoutLMArtifacts | None = None

    batch_adapter = TensorBatchAdapter(
        ("input_ids", "attention_mask", "bbox", "pixel_values")
    )

    @property
    def ignore_index(self) -> int:
        return self.metrics.ignore_index

    def reset(self) -> None:
        self.metrics.reset()

    def update(
        self,
        batch: dict,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss: torch.Tensor,
    ) -> None:
        self.metrics.update(logits, labels, loss)

    def compute(self, loader: DataLoader) -> ValidationMetricsResult:
        return self.metrics.compute()

    def evaluate(self, loader: DataLoader, epoch: int) -> ValidationMetricsResult:
        """Score test windows and optionally export document inspection data.

        Args:
            loader: Evaluation windows with source page metadata.
            epoch: Saved checkpoint epoch used in inspection records.

        Returns:
            Unchanged strict window metrics. JSON decoding runs separately.
        """
        result = super().evaluate(loader, epoch)
        if self.inspection_artifacts is not None:
            EntityErrorInspector(self.model, self.schema, self.device).run(
                loader, self.inspection_artifacts, epoch=epoch
            )
        return result
