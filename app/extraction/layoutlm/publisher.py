from dataclasses import dataclass
from pathlib import Path

from clearml import OutputModel

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.metrics import ValidationMetricsResult
from app.extraction.publisher import ClearMLPublisher as BaseClearMLPublisher


@dataclass
class ClearMLPublisher(BaseClearMLPublisher):
    """Adapt shared ClearML publication to LayoutLM artifacts.

    Attributes:
        artifacts: LayoutLM checkpoint and run output storage.
        task_name: Default task name and registered model name prefix.
    """

    artifacts: LayoutLMArtifacts
    task_name: str = "layoutlmv3"

    def artifact_payloads(self, files: dict, config: dict, metrics: dict) -> dict:
        """Include configured model-debug reports in completed-run publication."""
        payloads = super().artifact_payloads(files, config, metrics)
        if config.get("model_debug_dir"):
            path = Path(config["model_debug_dir"]).expanduser().resolve()
            self.artifacts.require_directory(path)
            payloads["layoutlm_model_debug"] = path
        return payloads

    def upload_weights(self, model: OutputModel) -> None:
        """Upload the LayoutLM best.pt checkpoint.

        Waits for upload completion and keeps local files.

        Args:
            model: ClearML output model receiving the weights.
        """
        model.update_weights(
            weights_filename=str(self.artifacts.checkpoint_path),
            auto_delete_file=False,
            async_enable=False,
        )

    def test_scalars(self, metrics: dict) -> dict[str, float]:
        """Select the saved test metrics for ClearML scalar reporting.

        Args:
            metrics: Saved test metric dictionary.

        Returns:
            Word, BIO entity, and document scores as Python floats.
        """
        return ValidationMetricsResult.from_dict(metrics).scalars
