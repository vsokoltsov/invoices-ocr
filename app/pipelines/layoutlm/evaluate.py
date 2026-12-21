from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from app.extraction.enums import IGNORE_INDEX
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.calibration import LayoutLMValidationCalibrator
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.evaluation import LayoutLMEvaluation
from app.extraction.layoutlm.metrics import CheckpointMetric
from app.extraction.metrics import WindowMetrics
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.evaluate import EvaluateCheckpoint
from app.pipelines.timing import StageTimings


@dataclass
class EvaluateTraining(EvaluateCheckpoint):
    """Reload a saved model and evaluate a selected split.

    Attributes:
        artifacts: Run storage used to load the checkpoint and save metrics.
        device: Device used for inference.
    """

    artifacts: LayoutLMArtifacts
    device: torch.device
    calibrate_validation: bool = False
    max_visualizations: int = 16
    checkpoint_metric: CheckpointMetric = CheckpointMetric.DOCUMENT_HYBRID
    model_debug_dir: str = ""
    debug_max_samples: int = 4
    captum_steps: int = 0

    def eval(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Calibrate the saved model on validation before held-out scoring."""
        if self.calibrate_validation:
            self._calibrate(train_result, dataloaders["val"], timings)
        result = super().eval(train_result, dataloaders, timings=timings)
        if self.model_debug_dir:
            self._debug(dataloaders["test"], split="test")
        return result

    def eval_validation(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Calibrate and score validation data for saved-checkpoint selection."""
        loader = dataloaders["val"]
        if self.calibrate_validation:
            self._calibrate(train_result, loader, timings)
        with timings.measure("validation_evaluation") if timings else nullcontext():
            self.artifacts.validate_checkpoint_reference(train_result.checkpoint_path)
            model, evaluator, epoch = self.load_evaluator(split="validation")
            try:
                metrics = evaluator.evaluate(loader, epoch=epoch)
            finally:
                model.to("cpu")
            payload = asdict(metrics)
            if metrics.line_items_only:
                payload["validation_hybrid_score"] = metrics.line_item_validation_score
            metrics_path = self.artifacts.write_json(
                self.artifacts.output_dir / "validation_metrics.json", payload
            )
        if self.model_debug_dir:
            self._debug(loader, split="validation")
        return EvaluationResult(train_result.checkpoint_path, metrics_path)

    def _calibrate(
        self,
        train_result: TrainingResult,
        loader: DataLoader,
        timings: StageTimings | None,
    ) -> None:
        """Persist validation calibration with the copied evaluation checkpoint."""
        with timings.measure("calibration") if timings else nullcontext():
            self.artifacts.validate_checkpoint_reference(train_result.checkpoint_path)
            model, schema, checkpoint = LayoutLMCheckpointLoader(
                self.artifacts, self.device
            ).load()
            try:
                settings = LayoutLMValidationCalibrator(
                    model, schema, self.device
                ).calibrate(loader)
                checkpoint.update(settings)
                if "model_config" in checkpoint:
                    checkpoint["model_config"].update(settings)
                self.artifacts.save_calibration(checkpoint, settings)
            finally:
                model.to("cpu")

    def _debug(self, loader: DataLoader, *, split: str) -> None:
        """Save sample-level model diagnostics under the scored split."""
        model, schema, checkpoint = LayoutLMCheckpointLoader(
            self.artifacts, self.device
        ).load()
        try:
            LayoutLMModelDebugger(
                model,
                schema,
                self.device,
                Path(self.model_debug_dir) / split,
                max_samples=self.debug_max_samples,
                captum_steps=self.captum_steps,
            ).inspect(loader, checkpoint["epoch"])
        finally:
            model.to("cpu")

    def load_evaluator(self, *, split: str = "test"):
        """Restore the checkpoint and configure scoring for the selected split.

        Returns:
            Restored model, evaluator, and checkpoint epoch.
        """
        model, schema, checkpoint = LayoutLMCheckpointLoader(
            self.artifacts, self.device
        ).load()
        evaluator = LayoutLMEvaluation(
            model=model,
            metrics=WindowMetrics(schema.id2label),
            schema=schema,
            device=self.device,
            criterion=nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX),
            checkpoint_metric=self.checkpoint_metric,
            max_visualizations=self.max_visualizations,
            inspection_artifacts=LayoutLMArtifacts(
                self.artifacts.diagnostics_dir / split
            )
            if self.artifacts.diagnostics_dir is not None
            else None,
        )
        return model, evaluator, checkpoint["epoch"]
