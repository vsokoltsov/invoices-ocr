from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from app.extraction.enums import IGNORE_INDEX
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.calibration import LayoutLMValidationCalibrator
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.evaluation import LayoutLMEvaluation
from app.extraction.metrics import WindowMetrics
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.evaluate import EvaluateCheckpoint
from app.pipelines.timing import StageTimings


@dataclass
class EvaluateTraining(EvaluateCheckpoint):
    """Reload a saved model and evaluate the held-out test split.

    Attributes:
        artifacts: Run storage used to load the checkpoint and save metrics.
        device: Device used for test inference.
    """

    artifacts: LayoutLMArtifacts
    device: torch.device
    calibrate_validation: bool = False

    def eval(
        self,
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Calibrate the saved model on validation before held-out scoring."""
        if self.calibrate_validation:
            with timings.measure("calibration") if timings else nullcontext():
                self.artifacts.validate_checkpoint_reference(
                    train_result.checkpoint_path
                )
                loader = LayoutLMCheckpointLoader(self.artifacts, self.device)
                model, schema, checkpoint = loader.load()
                try:
                    settings = LayoutLMValidationCalibrator(
                        model, schema, self.device
                    ).calibrate(dataloaders["val"])
                    checkpoint.update(settings)
                    if "model_config" in checkpoint:
                        checkpoint["model_config"].update(settings)
                    self.artifacts.save_calibration(checkpoint, settings)
                finally:
                    model.to("cpu")
        return super().eval(train_result, dataloaders, timings=timings)

    def load_evaluator(self):
        """Restore the checkpoint and configure model-specific test scoring.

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
            inspection_artifacts=LayoutLMArtifacts(
                self.artifacts.diagnostics_dir / "test"
            )
            if self.artifacts.diagnostics_dir is not None
            else None,
        )
        return model, evaluator, checkpoint["epoch"]
