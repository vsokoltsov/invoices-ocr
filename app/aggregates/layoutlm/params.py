import math
from dataclasses import dataclass, field
from enum import StrEnum

from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.metrics import CheckpointMetric


class LayoutLMDevice(StrEnum):
    """Select the training device."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class LayoutLMScheduler(StrEnum):
    """Select the learning rate decay schedule."""

    COSINE = "cosine"
    LINEAR = "linear"


@dataclass(frozen=True, slots=True)
class LayoutLMTrainingParams:
    """Resolved inputs for constructing datasets, model, optimizer, and trainer."""

    dataset_path: str
    model_name: str
    output_dir: str
    checkpoint_path: str
    images_path: str
    num_epoch: int
    batch_size: int
    max_length_tokens: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    min_word_coverage: float
    dataloader_num_workers: int
    random_seed: int
    device: LayoutLMDevice
    diagnostic_dir: str = ""
    document_ids: list[str] = field(default_factory=list)
    overfit: bool = False
    model_debug_dir: str = ""
    debug_words: list[str] = field(default_factory=list)
    debug_max_samples: int = 4
    max_visualizations: int = 16
    captum_steps: int = 0
    initial_checkpoint: str = ""
    early_stopping_patience: int = 3
    classifier_mode: ClassifierMode = ClassifierMode.GROUPED
    classifier_lr_multiplier: float = 2.5
    background_weight: float | None = None
    head_background_weights: tuple[float, ...] | None = None
    explicit_background_weight: bool = False
    checkpoint_metric: CheckpointMetric = CheckpointMetric.DOCUMENT_HYBRID
    classifier_dropout: float = 0.20
    bbox_jitter: int = 8
    use_crf: bool = True
    explicit_use_crf: bool = False
    o_bias: tuple[float, float, float] | None = None
    min_selection_confidence: float = 0.35
    calibrate_validation: bool = False
    line_items_only: bool = False
    save_last_checkpoint: bool = False
    save_epoch_checkpoints: bool = False
    lr_scheduler: LayoutLMScheduler = LayoutLMScheduler.COSINE
    window_stride: int = 128
    use_official_split: bool = True

    def __post_init__(self) -> None:
        """Normalize selected IDs and require an explicit subset for memorization.

        Raises:
            ValueError: A selected ID is empty or overfit has no selected documents.
        """
        selected = list(dict.fromkeys(value.strip() for value in self.document_ids))
        if any(not value for value in selected):
            raise ValueError("Document IDs must not be empty")
        if self.overfit and not selected:
            raise ValueError("Overfit mode requires --document-ids")
        if self.debug_max_samples < 1:
            raise ValueError("debug_max_samples must be positive")
        if self.captum_steps < 0 or self.captum_steps == 1:
            raise ValueError("captum_steps must be zero or at least two")
        if self.captum_steps and not self.model_debug_dir:
            raise ValueError("Captum requires --model-debug-dir")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be at least zero")
        if not self.classifier_lr_multiplier > 0:
            raise ValueError("classifier_lr_multiplier must be positive")
        if self.background_weight is not None and not 0 < self.background_weight <= 1:
            raise ValueError(
                "background_weight must be greater than zero and at most one"
            )
        if self.head_background_weights is not None and any(
            not 0 < weight <= 1 for weight in self.head_background_weights
        ):
            raise ValueError(
                "head_background_weights must be greater than zero and at most one"
            )
        object.__setattr__(
            self, "checkpoint_metric", CheckpointMetric(self.checkpoint_metric)
        )
        if self.window_stride < 0:
            raise ValueError("window_stride must be at least zero")
        if not 0 <= self.classifier_dropout < 1:
            raise ValueError(
                "classifier_dropout must be at least zero and less than one"
            )
        if self.bbox_jitter < 0:
            raise ValueError("bbox_jitter must be at least zero")
        if self.o_bias is not None:
            normalized_o_bias = tuple(float(value) for value in self.o_bias)
            if len(normalized_o_bias) != 3 or not all(
                math.isfinite(value) for value in normalized_o_bias
            ):
                raise ValueError("o_bias must contain three finite floats")
            object.__setattr__(self, "o_bias", normalized_o_bias)
        if (
            not math.isfinite(self.min_selection_confidence)
            or not 0.0 <= self.min_selection_confidence <= 1.0
        ):
            raise ValueError(
                "min_selection_confidence must be finite and between zero and one"
            )
        object.__setattr__(self, "lr_scheduler", LayoutLMScheduler(self.lr_scheduler))
        object.__setattr__(self, "document_ids", selected)
        object.__setattr__(
            self, "classifier_mode", ClassifierMode(self.classifier_mode)
        )
