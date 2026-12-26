"""Safe BF16/FP32 training loop for mT5 invoice body extraction."""

import math
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from app.aggregates.layoutlm.params import LayoutLMScheduler
from app.aggregates.mt5.params import (
    MT5CheckpointMetric,
    MT5MultiPageMode,
    MT5SpatialMode,
)
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.mt5.model import MT5FieldGenerator


@dataclass
class MT5Trainer:
    """Train mT5 with accumulation, BF16/FP32 safety, and generation validation."""

    model: MT5FieldGenerator
    tokenizer: object
    artifacts: MT5Artifacts
    train_loader: DataLoader
    val_loader: DataLoader
    device: torch.device
    epochs: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    lr_scheduler: LayoutLMScheduler | str = LayoutLMScheduler.COSINE
    early_stopping_patience: int = 0
    checkpoint_metric: MT5CheckpointMetric | str = MT5CheckpointMetric.MT5_BODY_HYBRID
    max_source_length: int = 1024
    max_target_length: int = 256
    multi_page_mode: MT5MultiPageMode | str = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode | str = MT5SpatialMode.NONE
    num_beams: int = 1
    constrain_decoding: bool = False
    field_to_entity: dict[str, str] | None = None
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False
    evaluator: MT5BodyEvaluator | None = None

    def train(self):
        """Run training, persist history/checkpoints, and restore best weights."""
        self.artifacts.prepare()
        self.artifacts.save_processor(self.tokenizer)
        if self.evaluator is None:
            self.evaluator = MT5BodyEvaluator(
                self.model,
                self.tokenizer,
                self.device,
                artifacts=self.artifacts,
                checkpoint_metric=self.checkpoint_metric,
                max_target_length=self.max_target_length,
                num_beams=self.num_beams,
                constrain_decoding=self.constrain_decoding,
            )
        self.model.to(self.device)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [
                        parameter
                        for parameter in self.model.parameters()
                        if parameter.requires_grad and parameter.ndim >= 2
                    ],
                    "weight_decay": self.weight_decay,
                },
                {
                    "params": [
                        parameter
                        for parameter in self.model.parameters()
                        if parameter.requires_grad and parameter.ndim < 2
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=self.learning_rate,
        )
        batches_per_epoch = math.ceil(
            len(self.train_loader) / self.gradient_accumulation_steps
        )
        total_steps = max(1, batches_per_epoch * self.epochs)
        warmup_steps = int(self.warmup_ratio * total_steps)
        scheduler_factory = (
            get_cosine_schedule_with_warmup
            if LayoutLMScheduler(self.lr_scheduler) == LayoutLMScheduler.COSINE
            else get_linear_schedule_with_warmup
        )
        scheduler = scheduler_factory(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        loader = MT5CheckpointLoader(self.artifacts)
        best_score = -math.inf
        best_loss = math.inf
        best_state = None
        stale_epochs = 0
        history_rows: list[dict] = []
        import pandas as pd

        for epoch in range(1, self.epochs + 1):
            started = perf_counter()
            train_loss = self._train_epoch(optimizer, scheduler, epoch)
            train_seconds = perf_counter() - started
            started = perf_counter()
            validation = self.evaluator.evaluate(
                self.val_loader, epoch, split="validation"
            )
            eval_seconds = perf_counter() - started
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                "validation_loss": validation.loss,
                **{
                    f"validation_{key}": value
                    for key, value in validation.scalars.items()
                },
            }
            history_rows.append(row)
            self.artifacts.save_history(pd.DataFrame(history_rows))
            self.artifacts.save_validation_metrics(
                {
                    **validation.__dict__,
                    "epoch": epoch,
                    "split": "validation",
                }
            )
            improved = validation.score > best_score or (
                validation.score == best_score and validation.loss < best_loss
            )
            if improved:
                best_score = float(validation.score)
                best_loss = float(validation.loss)
                best_state = self._snapshot()
                loader.save(
                    self.model,
                    epoch=epoch,
                    score=best_score,
                    max_source_length=self.max_source_length,
                    max_target_length=self.max_target_length,
                    multi_page_mode=self.multi_page_mode,
                    spatial_mode=self.spatial_mode,
                    num_beams=self.num_beams,
                    constrain_decoding=self.constrain_decoding,
                    field_to_entity=self.field_to_entity or self.model.field_to_entity,
                )
                stale_epochs = 0
            else:
                stale_epochs += 1
            if self.save_last_checkpoint:
                loader.save(
                    self.model,
                    epoch=epoch,
                    score=float(validation.score),
                    max_source_length=self.max_source_length,
                    max_target_length=self.max_target_length,
                    multi_page_mode=self.multi_page_mode,
                    spatial_mode=self.spatial_mode,
                    num_beams=self.num_beams,
                    constrain_decoding=self.constrain_decoding,
                    field_to_entity=self.field_to_entity or self.model.field_to_entity,
                    path=self.artifacts.output_dir / "last.pt",
                )
            if self.save_epoch_checkpoints:
                loader.save(
                    self.model,
                    epoch=epoch,
                    score=float(validation.score),
                    max_source_length=self.max_source_length,
                    max_target_length=self.max_target_length,
                    multi_page_mode=self.multi_page_mode,
                    spatial_mode=self.spatial_mode,
                    num_beams=self.num_beams,
                    constrain_decoding=self.constrain_decoding,
                    field_to_entity=self.field_to_entity or self.model.field_to_entity,
                    path=self.artifacts.output_dir
                    / "checkpoints"
                    / f"epoch_{epoch:02d}.pt",
                )
            if (
                self.early_stopping_patience
                and stale_epochs >= self.early_stopping_patience
            ):
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        from app.extraction.results import TrainingResult

        return TrainingResult(
            self.artifacts.checkpoint_location, self.artifacts.history_path
        )

    def _snapshot(self) -> dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }

    def _train_epoch(self, optimizer, scheduler, epoch: int) -> float:
        """Run one epoch with gradient accumulation and finite-loss checks."""
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        accumulated = 0
        for batch in self.train_loader:
            labels = batch.get("labels")
            if labels is not None and not (labels != -100).any():
                continue
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            if labels is not None:
                labels = labels.to(self.device)
            with self.model.autocast(self.device):
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite mT5 training loss in epoch {epoch}"
                )
            (loss / self.gradient_accumulation_steps).backward()
            total_loss += float(loss.item())
            steps += 1
            accumulated += 1
            if accumulated >= self.gradient_accumulation_steps or steps == len(
                self.train_loader
            ):
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated = 0
        return total_loss / steps if steps else 0.0
