"""ClearML publication adapter for mT5 run artifacts."""

from dataclasses import dataclass

from clearml import OutputModel

from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.publisher import ClearMLPublisher as BaseClearMLPublisher


@dataclass
class ClearMLPublisher(BaseClearMLPublisher):
    """Publish mT5 artifacts, weights, and held-out scalar metrics."""

    artifacts: MT5Artifacts
    task_name: str = "mt5-body"

    def upload_weights(self, model: OutputModel) -> None:
        """Upload the best checkpoint synchronously without deleting it."""
        model.update_weights(
            weights_filename=str(self.artifacts.checkpoint_path),
            auto_delete_file=False,
            async_enable=False,
        )

    def test_scalars(self, metrics: dict) -> dict[str, float]:
        """Select numeric mT5 body metrics for ClearML scalar reporting."""
        keys = (
            "schema_validity_rate",
            "whitespace_document_accuracy",
            "normalized_document_accuracy",
            "scalar_fields_normalized_accuracy",
            "party_fields_mean_anls",
            "ungrounded_digit_hallucination_rate",
            "missing_field_rate_mean",
            "mt5_body_hybrid",
            "entity_precision",
            "entity_recall",
            "entity_f1",
            "loss",
        )
        return {
            key: float(metrics[key])
            for key in keys
            if isinstance(metrics.get(key), (int, float))
        }
