"""Configuration enums and validated parameters for mT5 invoice extraction."""

import math
from dataclasses import dataclass, field
from enum import StrEnum

from app.aggregates.layoutlm.params import LayoutLMDevice, LayoutLMScheduler


class MT5MultiPageMode(StrEnum):
    """Select how a multi-page invoice fits the encoder token budget."""

    HEAD_TAIL = "head_tail"
    PAGE_CHUNK = "page_chunk"


class MT5SpatialMode(StrEnum):
    """Select the encoder coordinate representation."""

    NONE = "none"
    LINE_YX = "line_yx"
    WORD_BBOX = "word_bbox"


class MT5Precision(StrEnum):
    """Select the numeric precision used for mT5 execution."""

    AUTO = "auto"
    BF16 = "bf16"
    FP32 = "fp32"


class MT5CheckpointMetric(StrEnum):
    """Select the validation score used for checkpoint selection."""

    MT5_BODY_HYBRID = "mt5_body_hybrid"
    NORMALIZED_DOCUMENT_ACCURACY = "normalized_document_accuracy"
    WHITESPACE_DOCUMENT_ACCURACY = "whitespace_document_accuracy"


@dataclass(frozen=True, slots=True)
class MT5TrainingParams:
    """Resolved inputs for mT5 preprocessing, training, and evaluation."""

    dataset_path: str
    model_name: str
    output_dir: str
    checkpoint_path: str
    max_source_length: int = 1024
    max_target_length: int = 192
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE
    precision: MT5Precision = MT5Precision.AUTO
    num_beams: int = 1
    constrain_decoding: bool = False
    num_epoch: int = 15
    batch_size: int = 8
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    lr_scheduler: LayoutLMScheduler = LayoutLMScheduler.COSINE
    early_stopping_patience: int = 4
    val_generation_start_epoch: int = 1
    val_generation_interval: int = 1
    checkpoint_metric: MT5CheckpointMetric = MT5CheckpointMetric.MT5_BODY_HYBRID
    min_word_coverage: float = 0.5
    dataloader_num_workers: int = 0
    random_seed: int = 42
    device: LayoutLMDevice = LayoutLMDevice.AUTO
    use_official_split: bool = True
    diagnostic_dir: str = ""
    initial_checkpoint: str = ""
    document_ids: list[str] = field(default_factory=list)
    overfit: bool = False
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False

    def __post_init__(self) -> None:
        """Normalize selections and validate ranges and overfit rules.

        Raises:
            ValueError: A setting is outside its valid range, precision is
                fp16, or overfit has no selected documents.
        """
        if not 64 <= self.max_source_length <= 4096:
            raise ValueError("max_source_length must be between 64 and 4096")
        if not 32 <= self.max_target_length <= 1024:
            raise ValueError("max_target_length must be between 32 and 1024")
        if not 1 <= self.num_beams <= 8:
            raise ValueError("num_beams must be between 1 and 8")
        if self.num_epoch < 1:
            raise ValueError("num_epoch must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        for name, value in (
            ("eval_batch_size", self.eval_batch_size),
            ("val_generation_start_epoch", self.val_generation_start_epoch),
            ("val_generation_interval", self.val_generation_interval),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be at least zero and less than one")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be at least zero")
        if self.dataloader_num_workers < 0:
            raise ValueError("dataloader_num_workers must be at least zero")
        if not 0 < self.min_word_coverage <= 1:
            raise ValueError(
                "min_word_coverage must be greater than zero and at most one"
            )
        if not 0 <= self.random_seed <= 2**32 - 1:
            raise ValueError("random_seed must be between zero and 2**32 - 1")
        selected = list(dict.fromkeys(value.strip() for value in self.document_ids))
        if any(not value for value in selected):
            raise ValueError("Document IDs must not be empty")
        if self.overfit and not selected:
            raise ValueError("Overfit mode requires --document-ids")
        for field_name, raw, enum in (
            ("precision", self.precision, MT5Precision),
            ("multi_page_mode", self.multi_page_mode, MT5MultiPageMode),
            ("spatial_mode", self.spatial_mode, MT5SpatialMode),
            ("lr_scheduler", self.lr_scheduler, LayoutLMScheduler),
            ("device", self.device, LayoutLMDevice),
            ("checkpoint_metric", self.checkpoint_metric, MT5CheckpointMetric),
        ):
            if isinstance(raw, str) and raw.lower() == "fp16":
                raise ValueError(
                    "fp16 precision is not supported for mT5; use bf16 or fp32"
                )
            try:
                value = enum(raw)
            except ValueError as error:
                raise ValueError(f"Unsupported {enum.__name__}: {raw}") from error
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "document_ids", selected)
