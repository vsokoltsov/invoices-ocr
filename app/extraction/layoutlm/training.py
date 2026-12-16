from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

import pandas as pd
import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import PreTrainedModel

from app.extraction.batches import TensorBatchAdapter
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpoint
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.evaluation import LayoutLMEvaluation
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.metrics import (
    CheckpointMetric,
    EpochMetrics,
    EpochMetricsResult,
    ValidationMetricsResult,
)
from app.extraction.layoutlm.supervision import public_label_lookup
from app.extraction.metrics import WindowMetrics
from app.extraction.protocols import ValidationResult
from app.extraction.schema import InvoiceLabelSchema
from app.extraction.training import (
    HistoryWriter,
    TokenClassificationTraining,
    TrainingCallback,
)


@dataclass
class LayoutLMCheckpointWriter(TrainingCallback):
    """Save the selected score and entity F1 with the selected weights."""

    checkpoint: LayoutLMCheckpoint

    def on_selected(
        self, epoch: int, validation: ValidationResult, state: dict[str, torch.Tensor]
    ) -> None:
        """Write both validation scores for the selected epoch."""
        self.checkpoint.save(
            state,
            epoch=epoch,
            score=validation.score,
            entity_f1=validation.scalars["entity_f1"],
        )


@dataclass
class EpochCheckpointWriter(TrainingCallback):
    """Save completed epoch weights for later inspection."""

    checkpoint: LayoutLMCheckpoint
    model: nn.Module
    artifacts: LayoutLMArtifacts
    save_last: bool = False
    save_epochs: bool = False

    def on_epoch(
        self, epoch: int, validation: ValidationResult, history: pd.DataFrame
    ) -> None:
        """Save the completed epoch after its validation pass."""
        state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.model.state_dict().items()
        }
        targets = []
        if self.save_last:
            targets.append(self.artifacts.output_dir / "last.pt")
        if self.save_epochs:
            targets.append(
                self.artifacts.output_dir / "checkpoints" / f"epoch_{epoch:02d}.pt"
            )
        for path in targets:
            self.checkpoint.save(
                state,
                epoch=epoch,
                score=validation.score,
                entity_f1=validation.scalars["entity_f1"],
                path=path,
            )


@dataclass
class DiagnosticsWriter(TrainingCallback):
    """Inspect validation windows after history and checkpoint persistence.

    Attributes:
        inspector: Investigator using the current model and label schema.
        artifacts: Storage used to select a separate directory for each epoch.
        loader: Validation windows; training and test windows are not inspected.
    """

    inspector: EntityErrorInspector
    artifacts: LayoutLMArtifacts
    loader: DataLoader
    evaluator_provider: Callable[[], LayoutLMEvaluation | None] | None = None

    def on_epoch(self, epoch: int, validation: ValidationResult, history: pd.DataFrame):
        """Save reports for the completed epoch.

        Args:
            epoch: One-based epoch included in output directory names.
            validation: Completed evaluation; unused by this callback.
            history: Saved training history; unused by this callback.
        """
        evaluator = (
            self.evaluator_provider() if self.evaluator_provider is not None else None
        )
        if (
            isinstance(self.inspector, EntityErrorInspector)
            and evaluator is not None
            and evaluator.has_diagnostics
        ):
            metrics, words, errors, pages = evaluator.collected_diagnostics
            self.inspector.save_collected(
                metrics,
                words,
                errors,
                pages,
                self.artifacts.diagnostics(),
                epoch=epoch,
            )
            return
        self.inspector.run(
            self.loader, artifacts=self.artifacts.diagnostics(), epoch=epoch
        )


@dataclass
class ModelDebugWriter(TrainingCallback):
    """Save selected word probabilities and Captum results after validation."""

    debugger: LayoutLMModelDebugger
    loader: DataLoader

    def on_epoch(self, epoch: int, validation: ValidationResult, history: pd.DataFrame):
        self.debugger.inspect(self.loader, epoch)


@dataclass
class InitialMetricsWriter(TrainingCallback):
    """Save the validation baseline used to protect the initial checkpoint."""

    artifacts: LayoutLMArtifacts

    def on_initial(self, epoch: int, validation: ValidationResult) -> None:
        """Write initial scores separately from the additional-epoch history."""
        self.artifacts.write_json(
            self.artifacts.output_dir / "initial_metrics.json",
            {"epoch": epoch, **validation.scalars},
        )


@dataclass
class OCRInvoiceTraining(
    TokenClassificationTraining[EpochMetricsResult, ValidationMetricsResult]
):
    """Configure shared training for image, text, and layout inputs.

    Model, loaders, optimizer, criterion, device, and epoch count come from the
    shared trainer. Evaluation uses strict IOB2 scoring per window.

    Attributes:
        metrics: Word-level accumulator with the same labels as the schema.
        scheduler: Learning-rate schedule advanced after each optimizer update.
        schema: Field mapping and deterministic BIO IDs.
        artifacts: Storage used for epoch history and best.pt.
        inspector: Optional investigator for validation error reports.
        debugger: Optional training hooks and selected word attribution.
    """

    metrics: EpochMetrics
    scheduler: LRScheduler
    schema: InvoiceLabelSchema
    artifacts: LayoutLMArtifacts
    inspector: EntityErrorInspector | None = None
    debugger: LayoutLMModelDebugger | None = None
    checkpoint_metric: CheckpointMetric = CheckpointMetric.DOCUMENT_HYBRID
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False
    _last_evaluator: LayoutLMEvaluation | None = field(
        default=None, init=False, repr=False
    )

    batch_adapter = TensorBatchAdapter(
        ("input_ids", "attention_mask", "bbox", "pixel_values")
    )

    def __post_init__(self) -> None:
        """Validate epoch count and metric label alignment.

        Raises:
            ValueError: Epochs are invalid or metric labels differ from the schema.
        """
        super().__post_init__()
        grouped = (
            getattr(self.model, "classifier_mode", ClassifierMode.SINGLE)
            == ClassifierMode.GROUPED
        )
        public, _ = public_label_lookup(self.schema, grouped=grouped)
        if tuple(self.metrics.labels) != public.labels:
            raise ValueError("Metric labels must match the training schema")

    @property
    def training_metrics(self) -> EpochMetrics:
        """Return the word-level training accumulator.

        Returns:
            Configured LayoutLM epoch metrics.
        """
        return self.metrics

    @property
    def schedule(self) -> LRScheduler:
        """Return the configured optimizer-step schedule.

        Returns:
            Learning-rate scheduler supplied by the pipeline.
        """
        return self.scheduler

    def make_evaluator(self) -> LayoutLMEvaluation:
        """Build strict window-level evaluation for the current model.

        Returns:
            Evaluator sharing this model, schema, and unweighted token loss.
        """
        evaluator = LayoutLMEvaluation(
            model=self.model,
            metrics=WindowMetrics(self.schema.id2label, self.metrics.ignore_index),
            schema=self.schema,
            device=self.device,
            criterion=nn.CrossEntropyLoss(ignore_index=self.metrics.ignore_index),
            checkpoint_metric=self.checkpoint_metric,
            collect_diagnostics=(
                self.inspector is not None
                and self.artifacts.diagnostics_dir is not None
            ),
        )
        self._last_evaluator = evaluator
        return evaluator

    def train_one_epoch(self, epoch: int) -> EpochMetricsResult:
        """Run the shared optimizer loop with optional temporary PyTorch hooks."""
        if self.debugger is None:
            return super().train_one_epoch(epoch)
        with self.debugger.hooks(self.optimizer, epoch):
            return super().train_one_epoch(epoch)

    def callbacks(self) -> tuple[TrainingCallback, ...]:
        """Configure epoch history and improved-checkpoint persistence.

        Reads token length from the first training sample; the training dataset
        must contain at least one sample.

        Returns:
            History and checkpoint writers, then optional validation diagnostics.
        """
        checkpoint = LayoutLMCheckpoint(
            artifacts=self.artifacts,
            config=cast(PreTrainedModel, self.model.backbone).config,
            schema=self.schema,
            fields=list(self.metrics.fields),
            max_length=len(self.train_loader.dataset[0]["input_ids"]),
            independent_fields=getattr(self.model, "independent_fields", False),
            checkpoint_metric=self.checkpoint_metric,
            line_items_only=any(
                path.startswith("items.") for path in self.schema.field_to_entity
            ),
            o_bias=getattr(self.model, "o_bias", None),
            min_selection_confidence=getattr(
                self.model, "min_selection_confidence", 0.35
            ),
        )
        callbacks = (
            InitialMetricsWriter(self.artifacts),
            HistoryWriter(self.artifacts),
            LayoutLMCheckpointWriter(checkpoint),
            EpochCheckpointWriter(
                checkpoint,
                self.model,
                self.artifacts,
                self.save_last_checkpoint,
                self.save_epoch_checkpoints,
            ),
        )
        if self.debugger is not None:
            callbacks = (*callbacks, ModelDebugWriter(self.debugger, self.val_loader))
        if self.inspector is not None and self.artifacts.diagnostics_dir is not None:
            return (
                *callbacks,
                DiagnosticsWriter(
                    self.inspector,
                    self.artifacts,
                    self.val_loader,
                    evaluator_provider=lambda: self._last_evaluator,
                ),
            )
        return callbacks
