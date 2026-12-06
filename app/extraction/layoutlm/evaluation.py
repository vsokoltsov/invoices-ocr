from dataclasses import asdict, dataclass, field, replace
from typing import cast

import pandas as pd
import torch
from torch.utils.data import DataLoader

from app.extraction.batches import TensorBatchAdapter
from app.extraction.evaluation import TokenClassificationEvaluation
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.metrics import ValidationMetricsResult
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
    _words: list[dict] = field(default_factory=list, init=False, repr=False)
    _pages: list[dict] = field(default_factory=list, init=False, repr=False)

    batch_adapter = TensorBatchAdapter(
        ("input_ids", "attention_mask", "bbox", "pixel_values")
    )

    @property
    def ignore_index(self) -> int:
        return self.metrics.ignore_index

    def reset(self) -> None:
        self.metrics.reset()
        self._words.clear()

    def update(
        self,
        batch: dict,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss: torch.Tensor,
    ) -> None:
        self.metrics.update(logits, labels, loss)
        layout = FieldHeadLayout.from_schema(
            self.schema, ClassifierMode.from_page(self._pages[0] if self._pages else {})
        )
        for window in FieldWindow.from_batch(logits, labels):
            page = self._pages[int(batch["page_index"][window.batch_index])]
            valid = window.targets != self.ignore_index
            word_ids = batch["word_ids"][window.batch_index].cpu()[valid].tolist()
            guesses = window.predictions[valid].tolist()
            scores = window.confidence[valid].tolist()
            self._words.extend(
                {
                    "document_id": page["document_id"],
                    "page": page["page"],
                    "word_index": word_id,
                    "text": page["words"][word_id],
                    "bbox": page["boxes"][word_id],
                    "predicted_label": self.schema.id2label[guess],
                    "confidence": score,
                    **layout.report_columns(window.head_index),
                }
                for word_id, guess, score in zip(word_ids, guesses, scores, strict=True)
            )

    def compute(self, loader: DataLoader) -> ValidationMetricsResult:
        result = ValidationMetricsResult.from_dict(asdict(self.metrics.compute()))
        _, _, documents = DocumentJSONInspector(self.schema).inspect(
            pd.DataFrame(self._words), self._pages, epoch=0
        )
        documents.pop("epoch")
        return replace(result, document_metrics=documents)

    def evaluate(self, loader: DataLoader, epoch: int) -> ValidationMetricsResult:
        """Score windows and documents; optionally export detailed inspection.

        Args:
            loader: Evaluation windows with source page metadata.
            epoch: Saved checkpoint epoch used in inspection records.

        Returns:
            Strict BIO scores and document scores. Detailed inspection remains
            optional and uses a separate inference pass.
        """
        self._pages = cast(InvoiceDataset, loader.dataset).pages
        result = super().evaluate(loader, epoch)
        if self.inspection_artifacts is not None:
            EntityErrorInspector(self.model, self.schema, self.device).run(
                loader, self.inspection_artifacts, epoch=epoch
            )
        return result
