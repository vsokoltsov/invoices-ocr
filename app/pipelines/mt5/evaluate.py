"""Evaluate saved mT5 checkpoints on validation or held-out test splits."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from torch.utils.data import DataLoader

from app.aggregates.mt5.params import MT5CheckpointMetric
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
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

    def load_evaluator(self, *, split: str = "test"):
        """Restore the checkpoint model and configure its evaluator."""
        model, checkpoint = MT5CheckpointLoader(self.artifacts).load(device=self.device)
        evaluator = MT5BodyEvaluator(
            model,
            _tokenizer_from_artifacts(self.artifacts),
            self.device,
            artifacts=self.artifacts,
            checkpoint_metric=self.checkpoint_metric,
            max_target_length=int(checkpoint["max_target_length"]),
            num_beams=int(
                checkpoint["num_beams"] if self.num_beams is None else self.num_beams
            ),
            constrain_decoding=bool(
                checkpoint["constrain_decoding"]
                if self.constrain_decoding is None
                else self.constrain_decoding
            ),
            train_val_vendor_overlap=self.train_val_vendor_overlap,
            split=split,
        )
        return model, evaluator, int(checkpoint["epoch"])

    def eval(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Score held-out test data and save epoch identity with metrics."""
        result = super().eval(train_result, dataloaders, timings=timings)
        metrics = self.artifacts.load_metrics()
        checkpoint = MT5CheckpointLoader(self.artifacts).read(
            train_result.checkpoint_path
        )
        epoch = int(checkpoint["epoch"])
        metrics.update({"epoch": epoch, "selected_epoch": epoch, "split": "test"})
        self.artifacts.save_metrics(metrics)
        config = self.artifacts.load_config()
        config["selected_epoch"] = epoch
        self.artifacts.save_config(config)
        return result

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
            model, evaluator, epoch = self.load_evaluator(split="validation")
            try:
                metrics = evaluator.evaluate(dataloaders["val"], epoch=epoch)
            finally:
                model.to("cpu")
            payload = asdict(metrics)
            payload.update(
                {"epoch": epoch, "selected_epoch": epoch, "split": "validation"}
            )
            metrics_path = self.artifacts.save_validation_metrics(payload)
        return EvaluationResult(train_result.checkpoint_path, metrics_path)


def _tokenizer_from_artifacts(artifacts: MT5Artifacts):
    """Load the tokenizer saved beside a run checkpoint."""
    from app.extraction.mt5.model import load_mt5_tokenizer

    return load_mt5_tokenizer(artifacts.processor_dir)
