"""Save and restore mT5 weights with offline reconstruction metadata."""

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import MT5Config as HFMT5Config
from transformers import MT5ForConditionalGeneration

from app.aggregates.mt5.params import MT5MultiPageMode, MT5Precision, MT5SpatialMode
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.model import MT5FieldGenerator, load_mt5_tokenizer


@dataclass
class MT5CheckpointLoader:
    """Persist and restore mT5 inference weights without network access."""

    artifacts: MT5Artifacts

    def save(
        self,
        model: MT5FieldGenerator,
        *,
        epoch: int,
        score: float,
        max_source_length: int,
        max_target_length: int,
        multi_page_mode: MT5MultiPageMode | str,
        spatial_mode: MT5SpatialMode | str,
        num_beams: int,
        constrain_decoding: bool,
        field_to_entity: dict[str, str],
        path: Path | None = None,
    ) -> None:
        """Write weights and fixed reconstruction metadata atomically."""
        payload = {
            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
            "model_config": model.backbone.config.to_dict(),
            "model_name": model.model_name,
            "epoch": int(epoch),
            "selection_score": float(score),
            "max_source_length": int(max_source_length),
            "max_target_length": int(max_target_length),
            "multi_page_mode": MT5MultiPageMode(multi_page_mode).value,
            "spatial_mode": MT5SpatialMode(spatial_mode).value,
            "num_beams": int(num_beams),
            "constrain_decoding": bool(constrain_decoding),
            "field_to_entity": dict(field_to_entity),
        }
        self.artifacts.save_checkpoint(payload, path=path)

    def read(self, path: Path | None = None) -> dict:
        """Read and validate a checkpoint payload without loading a model."""
        checkpoint = self.artifacts.load_checkpoint(path)
        required = {
            "model_state_dict",
            "model_config",
            "epoch",
            "selection_score",
            "max_source_length",
            "max_target_length",
            "multi_page_mode",
            "spatial_mode",
            "num_beams",
            "constrain_decoding",
            "field_to_entity",
        }
        missing = required - set(checkpoint)
        if missing:
            raise ValueError(f"mT5 checkpoint is missing keys: {sorted(missing)}")
        return checkpoint

    def load(
        self,
        checkpoint: dict | None = None,
        *,
        tokenizer=None,
        device: torch.device | None = None,
        precision: MT5Precision = MT5Precision.FP32,
        path: Path | None = None,
    ) -> tuple[MT5FieldGenerator, dict]:
        """Rebuild the model offline from saved configuration and weights."""
        checkpoint = self.read(path) if checkpoint is None else checkpoint
        if tokenizer is None:
            tokenizer = load_mt5_tokenizer(self.artifacts.processor_dir)
        values = dict(checkpoint["model_config"])
        values.pop("model_type", None)
        config = HFMT5Config(**values)
        backbone = MT5ForConditionalGeneration(config)
        model = MT5FieldGenerator(
            model_name=checkpoint.get(
                "model_name", config._name_or_path or "google/mt5-base"
            ),
            tokenizer=tokenizer,
            precision=precision,
            backbone=backbone,
            field_to_entity=checkpoint["field_to_entity"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        if device is not None:
            model.to(device)
        model.eval()
        return model, checkpoint
