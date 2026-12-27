"""Safe BF16/FP32 training loop for mT5 invoice body extraction."""

import math
from dataclasses import dataclass, field
from time import perf_counter

import pandas as pd
import structlog
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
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
from app.extraction.mt5.metrics import MT5EvaluationResult
from app.extraction.mt5.model import MT5FieldGenerator
from app.extraction.progress import timed_batches
from app.extraction.results import TrainingResult

logger = structlog.get_logger()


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
    val_generation_start_epoch: int = 1
    val_generation_interval: int = 1
    best_validation_epoch: int | None = field(init=False, default=None)
    best_validation_result: MT5EvaluationResult | None = field(init=False, default=None)
    last_generation_epoch: int | None = field(init=False, default=None)

    def train(self) -> TrainingResult:
        """Run training, persist history/checkpoints, and restore best weights."""
        if self.val_generation_start_epoch < 1 or self.val_generation_interval < 1:
            raise ValueError(
                "Validation generation start epoch and interval must be positive"
            )
        self.best_validation_epoch = None
        self.best_validation_result = None
        self.last_generation_epoch = None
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
                multi_page_mode=self.multi_page_mode,
            )
        self.model.to(self.device, non_blocking=self.device.type == "cuda")
        optimizer = self._optimizer()
        train_batches = len(self.train_loader)
        steps_per_epoch = math.ceil(train_batches / self.gradient_accumulation_steps)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = int(self.warmup_ratio * total_steps)
        logger.info(
            "mT5 training plan",
            epochs=self.epochs,
            train_batches_per_epoch=train_batches,
            validation_batches_per_epoch=len(self.val_loader),
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            optimizer_steps_per_epoch=steps_per_epoch,
            total_optimizer_steps=total_steps,
            warmup_steps=warmup_steps,
        )
        scheduler_factory = (
            get_cosine_schedule_with_warmup
            if LayoutLMScheduler(self.lr_scheduler) == LayoutLMScheduler.COSINE
            else get_linear_schedule_with_warmup
        )
        scheduler = scheduler_factory(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(1, total_steps),
        )
        loader = MT5CheckpointLoader(self.artifacts)
        best_score = -math.inf
        stale_epochs = 0
        last_epoch = 0
        history_rows: list[dict] = []
        set_epoch = getattr(self.train_loader.batch_sampler, "set_epoch", None)

        progress = tqdm(range(1, self.epochs + 1), unit="epoch", position=0)
        for epoch in progress:
            last_epoch = epoch
            if callable(set_epoch):
                set_epoch(epoch)
            progress.set_description(f"Train mT5 {epoch}/{self.epochs}")
            started = perf_counter()
            train_loss = self._train_epoch(optimizer, scheduler, epoch)
            train_seconds = perf_counter() - started
            started = perf_counter()
            run_generation = epoch == self.epochs or (
                epoch >= self.val_generation_start_epoch
                and (epoch - self.val_generation_start_epoch)
                % self.val_generation_interval
                == 0
            )
            validation = self.evaluator.evaluate(
                self.val_loader,
                epoch,
                split="validation",
                run_generation=run_generation,
            )
            eval_seconds = perf_counter() - started
            progress.set_postfix_str(
                f"train={train_seconds:.2f}s, eval={eval_seconds:.2f}s", refresh=False
            )
            logger.info(
                "mT5 training results",
                epoch=f"{epoch}/{self.epochs}",
                optimizer_steps=scheduler.last_epoch,
                train_loss=train_loss,
                train_seconds=round(train_seconds, 2),
                eval_seconds=round(eval_seconds, 2),
                val_loss=validation.loss,
                val_generation_evaluated=validation.generation_evaluated,
                val_f1=validation.entity_f1
                if validation.generation_evaluated
                else None,
                val_selection_score=validation.score
                if validation.generation_evaluated
                else None,
            )
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                "validation_loss": validation.loss,
                "validation_generation_evaluated": validation.generation_evaluated,
            }
            if validation.generation_evaluated:
                row.update(
                    {
                        f"validation_{key}": value
                        for key, value in validation.scalars.items()
                    }
                )
                self.last_generation_epoch = epoch
                if self.best_validation_epoch is None or validation.score > best_score:
                    best_score = float(validation.score)
                    identity = loader.save(
                        self.model,
                        epoch=epoch,
                        score=best_score,
                        max_source_length=self.max_source_length,
                        max_target_length=self.max_target_length,
                        multi_page_mode=self.multi_page_mode,
                        spatial_mode=self.spatial_mode,
                        num_beams=self.num_beams,
                        constrain_decoding=self.constrain_decoding,
                        field_to_entity=self.field_to_entity
                        or self.model.field_to_entity,
                    )
                    self.best_validation_epoch = epoch
                    self.best_validation_result = validation
                    self._save_best_validation_metrics(validation, epoch, identity)
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            history_rows.append(row)
            self.artifacts.save_history(pd.DataFrame(history_rows))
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
        if (
            self.best_validation_epoch is not None
            and last_epoch != self.best_validation_epoch
        ):
            self.model.load_state_dict(loader.read()["model_state_dict"])
        return TrainingResult(
            self.artifacts.checkpoint_location, self.artifacts.history_path
        )

    def _save_best_validation_metrics(
        self, validation: MT5EvaluationResult, epoch: int, identity: dict[str, str]
    ) -> None:
        """Save validation evidence for the selected checkpoint."""
        evaluator = self.evaluator
        assert evaluator is not None
        payload = {
            **validation.__dict__,
            **identity,
            **evaluator.validation_provenance,
            "epoch": epoch,
            "selected_epoch": epoch,
            "split": "validation",
            "spatial_mode": MT5SpatialMode(self.spatial_mode).value,
        }
        evaluator_artifacts = evaluator.artifacts
        if (
            evaluator_artifacts is not None
            and evaluator_artifacts.diagnostics_dir is not None
        ):
            payload["diagnostics_dir"] = str(evaluator_artifacts.diagnostics_dir)
        self.artifacts.save_validation_metrics(payload)

    def _optimizer(self) -> torch.optim.AdamW:
        """Build AdamW and fall back if CUDA AdamW does not accept fusion."""
        groups = [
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
        ]
        if self.device.type == "cuda":
            try:
                return torch.optim.AdamW(
                    [group.copy() for group in groups],
                    lr=self.learning_rate,
                    fused=True,
                )
            except (TypeError, RuntimeError) as error:
                logger.warning("Fused mT5 AdamW is unavailable", error=str(error))
        return torch.optim.AdamW(groups, lr=self.learning_rate)

    def _train_epoch(
        self,
        optimizer: torch.optim.AdamW,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        epoch: int,
    ) -> float:
        """Run one epoch with gradient accumulation and finite-loss checks."""
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps = 0
        accumulated = 0
        non_blocking = self.device.type == "cuda"
        for batch in timed_batches(self.train_loader, f"Train epoch {epoch}"):
            labels = batch.get("labels")
            if labels is not None and not (labels != -100).any():
                continue
            input_ids = batch["input_ids"].to(self.device, non_blocking=non_blocking)
            attention_mask = batch["attention_mask"].to(
                self.device, non_blocking=non_blocking
            )
            if labels is not None:
                labels = labels.to(self.device, non_blocking=non_blocking)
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
