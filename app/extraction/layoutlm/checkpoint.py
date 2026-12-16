from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, PretrainedConfig

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.metrics import CheckpointMetric
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.schema import InvoiceLabelSchema


@dataclass
class LayoutLMCheckpoint:
    """Write LayoutLM inference weights using fixed reconstruction metadata.

    Attributes:
        artifacts: Storage component that owns checkpoint and processor paths.
        config: Backbone configuration used for offline reconstruction.
        schema: BIO labels and field mappings associated with the weights.
        fields: Field order used by the word metrics.
        max_length: Token window length used during training.

    The checkpoint excludes optimizer and scheduler state. Tokenizer and image
    processor settings are stored in the run's processor directory by the pipeline.
    """

    artifacts: LayoutLMArtifacts
    config: PretrainedConfig
    schema: InvoiceLabelSchema
    fields: list[str]
    max_length: int
    independent_fields: bool = False
    classifier_mode: ClassifierMode | None = None
    checkpoint_metric: CheckpointMetric = CheckpointMetric.ENTITY_F1
    o_bias: tuple[float, ...] | None = None
    min_selection_confidence: float | None = None
    line_items_only: bool = False

    def save(
        self,
        state: dict[str, torch.Tensor],
        *,
        epoch: int,
        score: float,
        entity_f1: float | None = None,
        path: Path | None = None,
    ) -> None:
        """Write a selected snapshot using the configured reconstruction metadata.

        Args:
            state: Detached CPU weights supplied by the shared training loop.
            epoch: One-based epoch associated with these weights.
            score: Validation score used for checkpoint selection.
            entity_f1: Entity F1 for the selected weights. Required for hybrid scores.
        """
        if entity_f1 is None:
            if self.checkpoint_metric != CheckpointMetric.ENTITY_F1:
                raise ValueError("entity_f1 is required for a hybrid checkpoint")
            entity_f1 = score
        mode = self.classifier_mode
        classifier_id = getattr(self.config, "layoutlm_classifier_id", None)
        if mode is None and classifier_id is not None:
            mode = ClassifierMode.from_classifier_id(classifier_id)
        layout = FieldHeadLayout.from_schema(
            self.schema, ClassifierMode.resolve(mode, self.independent_fields)
        )
        resolved_o_bias = (
            self.o_bias
            if self.o_bias is not None
            else getattr(self.config, "o_bias", None)
        )
        resolved_min_conf = (
            self.min_selection_confidence
            if self.min_selection_confidence is not None
            else getattr(self.config, "min_selection_confidence", 0.35)
        )
        payload = {
            "model_state_dict": state,
            "model_name": self.config._name_or_path,
            "model_config": self.config.to_dict(),
            "max_length": self.max_length,
            "labels": list(self.schema.labels),
            "fields": list(self.fields),
            "field_to_entity": dict(self.schema.field_to_entity),
            "epoch": int(epoch),
            "val_selection_score": float(score),
            "val_entity_f1": float(entity_f1),
            "checkpoint_metric": self.checkpoint_metric.value,
            "use_crf": bool(getattr(self.config, "use_crf", False)),
            "o_bias": (
                [float(value) for value in resolved_o_bias]
                if resolved_o_bias is not None
                else None
            ),
            "min_selection_confidence": (
                0.35 if resolved_min_conf is None else float(resolved_min_conf)
            ),
            "grouped_schema_version": self.schema.grouped_schema_version,
            "line_items_only": self.line_items_only,
            "injected_auxiliary_fields": (
                sorted(self.schema.injected_auxiliary_fields)
                if self.schema.injected_auxiliary_fields is not None
                else None
            ),
            "classifier": layout.classifier_id,
            **(
                {"head_groups": [list(group) for group in layout.groups]}
                if layout.mode == ClassifierMode.GROUPED
                else {}
            ),
            "field_order": list(self.schema.field_to_entity),
        }
        if path is None:
            self.artifacts.save_checkpoint(payload)
        else:
            self.artifacts.save_checkpoint(payload, path=path)


@dataclass
class LayoutLMCheckpointLoader:
    """Restore LayoutLM weights without requiring training configuration.

    Attributes:
        artifacts: Storage containing the checkpoint file.
        device: Device receiving the restored model.
    """

    artifacts: LayoutLMArtifacts
    device: torch.device

    @staticmethod
    def schema(checkpoint: dict) -> InvoiceLabelSchema:
        """Validate classifier metadata without constructing a model."""
        schema = InvoiceLabelSchema(
            checkpoint["field_to_entity"],
            checkpoint.get("grouped_schema_version", 1),
            (
                frozenset(checkpoint["injected_auxiliary_fields"])
                if checkpoint.get("injected_auxiliary_fields") is not None
                else None
            ),
        )
        if tuple(checkpoint["labels"]) != schema.labels:
            raise ValueError("Checkpoint labels do not match its field schema")
        mode = ClassifierMode.from_classifier_id(
            checkpoint.get("classifier", ClassifierMode.SINGLE.classifier_id)
        )
        if mode == ClassifierMode.GROUPED:
            layout = FieldHeadLayout.from_schema(schema, mode)
            if checkpoint.get("head_groups") != [
                list(group) for group in layout.groups
            ]:
                raise ValueError("Checkpoint head groups do not match its schema")
        if "field_order" in checkpoint and checkpoint["field_order"] != list(
            schema.field_to_entity
        ):
            raise ValueError("Checkpoint field head order does not match its schema")
        return schema

    def read(self) -> dict:
        """Read and validate a checkpoint without constructing its backbone."""
        checkpoint = self.artifacts.load_checkpoint()
        self.schema(checkpoint)
        return checkpoint

    def load(
        self, checkpoint: dict | None = None
    ) -> tuple[LayoutLMFieldExtractor, InvoiceLabelSchema, dict]:
        """Restore the saved classifier and verify its label schema.

        Args:
            checkpoint: Already-read weights and metadata; None reads the file.

        Returns:
            Model in evaluation mode, restored schema, and checkpoint metadata.

        Raises:
            FileNotFoundError: The checkpoint file is missing.
            ValueError: Saved labels differ from the saved field mapping.

        New checkpoints contain the backbone configuration and load offline.
        Older checkpoints without it use the saved pretrained model name, which
        can require a local Hugging Face cache or network access.
        """
        checkpoint = self.read() if checkpoint is None else checkpoint
        schema = self.schema(checkpoint)
        mode = ClassifierMode.from_classifier_id(
            checkpoint.get("classifier", ClassifierMode.SINGLE.classifier_id)
        )
        encoder = None
        # Keep existing best.pt files readable while new runs restore offline.
        if "model_config" in checkpoint:
            config_values = dict(checkpoint["model_config"])
            model_type = config_values.pop("model_type")
            config = AutoConfig.for_model(model_type, **config_values)
            encoder = AutoModel.from_config(config)
        raw_o_bias = checkpoint.get("o_bias")
        if raw_o_bias is None and encoder is not None:
            raw_o_bias = getattr(encoder.config, "o_bias", None)
        raw_min_conf = checkpoint.get("min_selection_confidence")
        if raw_min_conf is None and encoder is not None:
            raw_min_conf = getattr(encoder.config, "min_selection_confidence", None)
        model = LayoutLMFieldExtractor(
            model_name=checkpoint["model_name"],
            num_labels=schema.num_labels,
            id2label=schema.id2label,
            label2id=schema.label2id,
            encoder=encoder,
            classifier_mode=mode,
            grouped_schema_version=schema.grouped_schema_version,
            use_party_adapter=bool(
                getattr(encoder.config, "use_party_adapter", False)
                if encoder is not None
                else False
            ),
            # Older grouped checkpoints use independent argmax decoding.
            use_crf=bool(
                checkpoint.get(
                    "use_crf",
                    getattr(encoder.config, "use_crf", False)
                    if encoder is not None
                    else False,
                )
            ),
            o_bias=(
                tuple(float(value) for value in raw_o_bias)
                if raw_o_bias is not None
                else None
            ),
            min_selection_confidence=(
                0.35 if raw_min_conf is None else float(raw_min_conf)
            ),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device).eval()
        return model, schema, checkpoint
