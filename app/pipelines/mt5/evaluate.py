"""Evaluate saved mT5 checkpoints on validation or held-out test splits."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

from app.aggregates.mt5.params import (
    MT5CheckpointMetric,
    MT5MultiPageMode,
    MT5Precision,
)
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader, checkpoint_identity
from app.extraction.mt5.comparison import require_mt5_test_approval
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.evaluate import EvaluateCheckpoint
from app.pipelines.timing import StageTimings


@dataclass
class MT5EvaluateTraining(EvaluateCheckpoint):
    """Reload a checkpoint and score validation or held-out test records."""

    artifacts: MT5Artifacts
    device: torch.device
    checkpoint_metric: MT5CheckpointMetric = MT5CheckpointMetric.MT5_BODY_HYBRID
    num_beams: int | None = None
    constrain_decoding: bool | None = None
    train_val_vendor_overlap: float = 0.0
    precision: MT5Precision = MT5Precision.AUTO
    multi_page_mode: MT5MultiPageMode | None = None
    use_official_split: bool = True
    split_random_seed: int = 42

    def load_evaluator(
        self, *, split: str = "test", checkpoint: dict[str, Any] | None = None
    ):
        """Restore the checkpoint model and configure its evaluator."""
        model, checkpoint = MT5CheckpointLoader(self.artifacts).load(
            checkpoint=checkpoint, device=self.device, precision=self.precision
        )
        num_beams, constrain_decoding = self._decoding_policy(checkpoint)
        evaluator = MT5BodyEvaluator(
            model,
            _tokenizer_from_artifacts(self.artifacts),
            self.device,
            artifacts=self.artifacts,
            checkpoint_metric=self.checkpoint_metric,
            max_target_length=int(checkpoint["max_target_length"]),
            num_beams=num_beams,
            constrain_decoding=constrain_decoding,
            train_val_vendor_overlap=self.train_val_vendor_overlap,
            split=split,
            use_official_split=self.use_official_split,
            split_random_seed=self.split_random_seed,
            multi_page_mode=self.multi_page_mode
            or MT5MultiPageMode(checkpoint["multi_page_mode"]),
        )
        return model, evaluator, int(checkpoint["epoch"])

    def _decoding_policy(self, checkpoint: dict[str, Any]) -> tuple[int, bool]:
        """Apply explicit decoding options over checkpoint defaults."""
        num_beams = (
            checkpoint["num_beams"] if self.num_beams is None else self.num_beams
        )
        constrained = (
            checkpoint["constrain_decoding"]
            if self.constrain_decoding is None
            else self.constrain_decoding
        )
        return int(num_beams), bool(constrained)

    def check_test_approval(self, train_result: TrainingResult) -> dict[str, Any]:
        """Check promotion evidence before loading held-out data or model weights."""
        self.artifacts.validate_checkpoint_reference(train_result.checkpoint_path)
        checkpoint = MT5CheckpointLoader(self.artifacts).read()
        num_beams, constrain_decoding = self._decoding_policy(checkpoint)
        require_mt5_test_approval(
            self.artifacts,
            checkpoint,
            num_beams=num_beams,
            constrain_decoding=constrain_decoding,
            multi_page_mode=self.multi_page_mode,
            use_official_split=self.use_official_split,
            split_random_seed=self.split_random_seed,
        )
        return checkpoint

    def eval(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Score held-out test data and save epoch identity with metrics."""
        with timings.measure("held_out_evaluation") if timings else nullcontext():
            checkpoint = self.check_test_approval(train_result)
            model, evaluator, epoch = self.load_evaluator(checkpoint=checkpoint)
            try:
                metrics = asdict(evaluator.evaluate(dataloaders["test"], epoch=epoch))
            finally:
                model.to("cpu")
            metrics.update({"epoch": epoch, "selected_epoch": epoch, "split": "test"})
            metrics_path = self.artifacts.save_metrics(metrics)
            config = self.artifacts.load_config()
            config["selected_epoch"] = epoch
            self.artifacts.save_config(config)
        return EvaluationResult(train_result.checkpoint_path, metrics_path)

    def eval_validation(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Score validation data for checkpoint promotion decisions."""
        with timings.measure("validation_evaluation") if timings else nullcontext():
            self.artifacts.validate_checkpoint_reference(train_result.checkpoint_path)
            checkpoint = MT5CheckpointLoader(self.artifacts).read()
            model, evaluator, epoch = self.load_evaluator(
                split="validation", checkpoint=checkpoint
            )
            try:
                metrics = evaluator.evaluate(dataloaders["val"], epoch=epoch)
            finally:
                model.to("cpu")
            payload = {
                **asdict(metrics),
                **checkpoint_identity(checkpoint),
                **evaluator.validation_provenance,
                "epoch": epoch,
                "selected_epoch": epoch,
                "split": "validation",
                "spatial_mode": checkpoint["spatial_mode"],
            }
            if self.artifacts.diagnostics_dir is not None:
                payload["diagnostics_dir"] = str(self.artifacts.diagnostics_dir)
            metrics_path = self.artifacts.save_validation_metrics(payload)
        return EvaluationResult(train_result.checkpoint_path, metrics_path)


def _tokenizer_from_artifacts(artifacts: MT5Artifacts):
    """Load the tokenizer saved beside a run checkpoint."""
    from app.extraction.mt5.model import load_mt5_tokenizer

    return load_mt5_tokenizer(artifacts.processor_dir)
