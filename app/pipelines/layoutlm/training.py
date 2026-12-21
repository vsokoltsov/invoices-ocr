from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from app.aggregates.layoutlm.params import LayoutLMScheduler
from app.extraction.enums import IGNORE_INDEX, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.metrics import CheckpointMetric, PublicEpochMetrics
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.training import OCRInvoiceTraining
from app.extraction.results import TrainingResult
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.training import TrainingRun


@dataclass
class LayoutLMTraining:
    """Configure LayoutLM optimization, scheduling, and run storage.

    Attributes:
        model: LayoutLM token classifier.
        schema: Shared invoice label schema.
        device: Execution device.
        epochs: Number of training epochs.
        learning_rate: AdamW learning rate.
        weight_decay: Decay applied to trainable parameters with two or more dimensions.
        warmup_ratio: Fraction of planned optimizer steps used for linear warmup.
        artifacts: Storage for history and best.pt.
        inspector: Optional investigator for validation error reports.
        debugger: Optional training hooks and word attribution.
        start_epoch: Initial completed epoch for continued training.
        evaluate_initial: Evaluate the initial weights before epoch start_epoch + 1.
        early_stopping_patience: Epochs without a higher validation selection score
            before stopping. Zero disables early stopping.
        classifier_lr_multiplier: Multiplier applied to classifier parameter
            learning rates relative to backbone parameters.
        background_weight: Optional loss weight for the background O label.
        lr_scheduler: Learning rate decay schedule after linear warmup.
    """

    model: LayoutLMFieldExtractor
    schema: InvoiceLabelSchema
    device: torch.device
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    artifacts: LayoutLMArtifacts
    inspector: EntityErrorInspector | None = None
    debugger: LayoutLMModelDebugger | None = None
    start_epoch: int = 0
    evaluate_initial: bool = False
    early_stopping_patience: int = 3
    classifier_lr_multiplier: float = 2.5
    background_weight: float | None = None
    head_background_weights: tuple[float, ...] | None = None
    explicit_background_weight: bool = False
    checkpoint_metric: CheckpointMetric = CheckpointMetric.DOCUMENT_HYBRID
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False
    lr_scheduler: LayoutLMScheduler = LayoutLMScheduler.COSINE

    def __post_init__(self) -> None:
        """Validate classifier learning rate and background loss weight."""
        self.lr_scheduler = LayoutLMScheduler(self.lr_scheduler)
        if not self.classifier_lr_multiplier > 0:
            raise ValueError("classifier_lr_multiplier must be positive")
        if self.background_weight is not None and not 0 < self.background_weight <= 1:
            raise ValueError(
                "background_weight must be greater than zero and at most one"
            )

    def train(self, dataloaders: dict[str, DataLoader]) -> TrainingResult:
        """Train LayoutLM with AdamW and warmup followed by decay.

        Separates parameters by dimensionality to exclude biases and normalization
        weights from decay. The trainer saves improved weights through its callback.
        The model moves to the CPU on success or failure.

        Args:
            dataloaders: Training and validation loaders.

        Returns:
            Best-checkpoint and per-epoch history paths.
        """
        groups = defaultdict(list)
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                is_head = name.startswith(("classifier.", "crf."))
                use_decay = parameter.ndim >= 2 and not name.startswith("crf.")
                groups[is_head, use_decay].append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": parameters,
                    "lr": self.learning_rate * self.classifier_lr_multiplier
                    if classifier
                    else self.learning_rate,
                    "weight_decay": self.weight_decay if decay else 0.0,
                }
                for (classifier, decay), parameters in groups.items()
            ],
            lr=self.learning_rate,
        )
        total_steps = self.epochs * len(dataloaders["train"])
        warmup_steps = int(self.warmup_ratio * total_steps)
        schedule = (
            get_cosine_schedule_with_warmup
            if self.lr_scheduler == LayoutLMScheduler.COSINE
            else get_linear_schedule_with_warmup
        )
        scheduler = schedule(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        line_items_default = (
            self.background_weight is None
            and self.head_background_weights is None
            and any(
                path in self.schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY
            )
        )
        background_weight = self.background_weight
        if background_weight is None:
            background_weight = 1.0 if line_items_default else 0.60
        weights = None
        if background_weight != 1.0:
            weights = torch.tensor(
                [background_weight] + [1.0] * (self.schema.num_labels - 1),
                dtype=torch.float32,
                device=self.device,
            )
        criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX)

        head_weights = self.head_background_weights
        if (
            head_weights is None
            and self.background_weight is None
            and not line_items_default
            and self.model.classifier_mode == ClassifierMode.GROUPED
        ):
            head_weights = (0.60,) * len(self.model.layout.groups)
        if head_weights is not None:
            head_count = len(self.model.layout.groups)
            if len(head_weights) != head_count or any(
                not 0 < weight <= 1 for weight in head_weights
            ):
                raise ValueError(
                    "head_background_weights must have one valid weight per head"
                )
            criteria = [
                nn.CrossEntropyLoss(
                    weight=torch.tensor(
                        [weight] + [1.0] * (self.schema.num_labels - 1),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    ignore_index=IGNORE_INDEX,
                )
                for weight in head_weights
            ]
            criterion = (
                criteria[0]
                if self.model.classifier_mode == ClassifierMode.SINGLE
                else nn.ModuleList(criteria)
            )

        trainer = OCRInvoiceTraining(
            save_last_checkpoint=self.save_last_checkpoint,
            save_epoch_checkpoints=self.save_epoch_checkpoints,
            model=self.model,
            metrics=PublicEpochMetrics(
                self.schema,
                IGNORE_INDEX,
                grouped=self.model.classifier_mode == ClassifierMode.GROUPED,
            ),
            optimizer=optimizer,
            criterion=criterion,
            train_loader=dataloaders["train"],
            val_loader=dataloaders["val"],
            device=self.device,
            scheduler=scheduler,
            schema=self.schema,
            epochs=self.epochs,
            artifacts=self.artifacts,
            inspector=self.inspector,
            debugger=self.debugger,
            start_epoch=self.start_epoch,
            evaluate_initial=self.evaluate_initial,
            early_stopping_patience=self.early_stopping_patience,
            checkpoint_metric=self.checkpoint_metric,
        )
        return TrainingRun(trainer, self.model, self.artifacts).run()
