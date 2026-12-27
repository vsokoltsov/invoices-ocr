"""Configure mT5 optimization and validation for one run."""

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.data import DataLoader

from app.aggregates.layoutlm.params import LayoutLMScheduler
from app.aggregates.mt5.params import (
    MT5CheckpointMetric,
    MT5MultiPageMode,
    MT5SpatialMode,
)
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.mt5.metrics import MT5EvaluationResult
from app.extraction.mt5.model import MT5FieldGenerator
from app.extraction.mt5.training import MT5Trainer
from app.extraction.results import TrainingResult


@dataclass
class MT5Training:
    """Build and run the mT5 trainer for configured loaders."""

    model: MT5FieldGenerator
    tokenizer: Any
    artifacts: MT5Artifacts
    device: torch.device
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    lr_scheduler: LayoutLMScheduler = LayoutLMScheduler.COSINE
    early_stopping_patience: int = 0
    checkpoint_metric: MT5CheckpointMetric = MT5CheckpointMetric.MT5_BODY_HYBRID
    max_source_length: int = 1024
    max_target_length: int = 256
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE
    num_beams: int = 1
    constrain_decoding: bool = False
    field_to_entity: dict[str, str] | None = None
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False
    evaluator: MT5BodyEvaluator | None = None
    val_generation_start_epoch: int = 1
    val_generation_interval: int = 1
    best_validation_epoch: int | None = field(init=False, default=None)
    best_validation_result: MT5EvaluationResult | None = field(init=False, default=None)

    def train(self, dataloaders: dict[str, DataLoader]) -> TrainingResult:
        """Train with AdamW and scheduled updates using configured loaders."""
        trainer = MT5Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
            artifacts=self.artifacts,
            train_loader=dataloaders["train"],
            val_loader=dataloaders["val"],
            device=self.device,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            warmup_ratio=self.warmup_ratio,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            max_grad_norm=self.max_grad_norm,
            lr_scheduler=self.lr_scheduler,
            early_stopping_patience=self.early_stopping_patience,
            checkpoint_metric=self.checkpoint_metric,
            max_source_length=self.max_source_length,
            max_target_length=self.max_target_length,
            multi_page_mode=self.multi_page_mode,
            spatial_mode=self.spatial_mode,
            num_beams=self.num_beams,
            constrain_decoding=self.constrain_decoding,
            field_to_entity=self.field_to_entity,
            save_last_checkpoint=self.save_last_checkpoint,
            save_epoch_checkpoints=self.save_epoch_checkpoints,
            evaluator=self.evaluator,
            val_generation_start_epoch=self.val_generation_start_epoch,
            val_generation_interval=self.val_generation_interval,
        )
        try:
            result = trainer.train()
            self.best_validation_epoch = trainer.best_validation_epoch
            self.best_validation_result = trainer.best_validation_result
            return result
        finally:
            self.model.to("cpu")
