import math
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.aggregates.layoutlm.params import LayoutLMDevice, LayoutLMScheduler
from app.aggregates.mt5.params import (
    MT5CheckpointMetric,
    MT5MultiPageMode,
    MT5Precision,
    MT5SpatialMode,
)
from app.aggregates.pipeline import BertRunMode, PipelineExecution
from app.datasets.docile.enums import DocileSplit
from app.detection.paddleocr.models import OcrProfile, PdfTextMode
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.metrics import CheckpointMetric


class DocileInvoicesConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCILE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    TOKEN: str = Field(
        default="",
        repr=False,
        description="Token for retrieving docile archive",
    )
    DESTINATION_PATH: str = Field(
        default="./data/raw/docile",
        description="Directory for downloaded archives and extracted source files.",
    )
    OUTPUT_PATH: str = Field(
        default="./data/raw/docile.parquet",
        description="Raw DocILE Parquet output written by datasets load docile.",
    )
    SOURCE_PATH: str = Field(
        default="",
        description="Raw input Parquet path or clearml://<dataset-id>/raw.parquet; empty uses DOCILE_OUTPUT_PATH.",
    )
    SPLIT: DocileSplit = Field(
        default=DocileSplit.TRAINVAL,
        description="Source split to download or load: train, val, trainval, or test.",
    )
    USE_SNAPPED_BOXES: bool = Field(
        default=True,
        description="Use OCR boxes snapped to the text when available.",
    )
    CORRECTIONS_PATH: str = Field(
        default="",
        description="Optional JSON annotation-correction file; empty preserves original labels.",
    )
    MINIMUM_ARCHIVE_BYTES: int = Field(
        default=100_000_000,
        ge=0,
        description="Minimum accepted archive size in bytes.",
    )

    @property
    def raw_source_path(self) -> str:
        """Return the explicit raw input or the local loader output path."""
        return self.SOURCE_PATH or self.OUTPUT_PATH


class BertPytorchConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BERTPYTORCH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATASET_PATH: str = Field(
        default="./data/interim/docile-bert.parquet",
        description="Prepared local Parquet or clearml://<dataset-id>/preprocessed.parquet.",
    )
    RESULT_FILENAME: str = Field(
        default="bert_training_pipeline",
        description="Training-history filename or path; the extension is always .csv.",
    )
    DIAGNOSTIC_DIR: str = Field(
        default="./data/interim/bert_diagnostics",
        description="Directory for per-epoch validation diagnostics; an empty value disables inspection.",
    )
    CHECKPOINT_DIR: str = Field(
        default="./data/interim/bert_pytorch_checkpoint",
        description="Directory for best weights, tokenizer, schema, and validation inputs.",
    )
    LINE_ITEMS_ONLY: bool = Field(
        default=False,
        description="Train only DocILE item descriptions, quantities, gross unit prices, and gross amounts.",
    )
    MODEL_NAME: str = Field(
        default="google-bert/bert-base-uncased",
        description="Hugging Face checkpoint used to initialize the token-classification model.",
    )
    BATCH_SIZE: int = Field(
        default=16,
        description="Token windows per training or evaluation batch.",
    )
    NUM_EPOCH: int = Field(
        default=5,
        description="Number of complete passes over the training dataset.",
    )
    MAX_LENGTH_TOKENS: int = Field(
        default=512,
        description="Maximum tokenized input length for each document window.",
    )
    LEARNING_RATE: float = Field(
        default=2e-5,
        description="Optimizer learning rate used during fine-tuning.",
    )
    WEIGHT_DECAY: float = Field(
        default=0.01,
        description="Optimizer weight-decay coefficient for regularization.",
    )


class LayoutLMConfig(BaseSettings):
    """Define settings for LayoutLM training and evaluation."""

    model_config = SettingsConfigDict(
        env_prefix="LAYOUTLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATASET_PATH: str = Field(
        default="./data/interim/docile-layoutlm.parquet",
        description="Prepared local Parquet or clearml://<dataset-id>/preprocessed.parquet.",
    )
    DOCUMENT_IDS: list[str] = Field(
        default_factory=list,
        description="Only use these document IDs, retaining all their pages; empty uses all documents.",
    )
    OVERFIT: bool = Field(
        default=False,
        description="Train and validate on the selected documents; skip held-out evaluation and model publication.",
    )
    MODEL_NAME: str = Field(
        default="microsoft/layoutlmv3-base",
        description="Hugging Face checkpoint used to initialize LayoutLMv3.",
    )
    OUTPUT_DIR: str = Field(
        default="./data/interim/layoutlm_experiment",
        description="Directory for history.csv and training reports.",
    )
    DIAGNOSTIC_DIR: str = Field(
        default="",
        description="Directory for per-epoch validation diagnostics; empty disables inspection.",
    )
    MODEL_DEBUG_DIR: str = Field(
        default="",
        description="Directory for optional training hooks and word debug reports; empty disables them.",
    )
    DEBUG_WORDS: list[str] = Field(
        default_factory=list,
        description="Exact OCR words to debug; empty selects gold total words.",
    )
    DEBUG_MAX_SAMPLES: int = Field(
        default=4, gt=0, description="Maximum debug word occurrences per epoch."
    )
    MAX_VISUALIZATIONS: int = Field(
        default=16, ge=0, description="Maximum diagnostic page images per epoch."
    )
    CAPTUM_STEPS: int = Field(
        default=0,
        ge=0,
        description="Text attribution integration steps; zero disables Captum; use at least two.",
    )
    CHECKPOINT_PATH: str = Field(
        default="./data/interim/layoutlm_experiment/best.pt",
        description="File path for the checkpoint with the best validation selection score.",
    )
    INITIAL_CHECKPOINT: str = Field(
        default="",
        description="Existing best.pt weights for continued fine-tuning; empty starts from the pretrained backbone. Optimizer and schedule start fresh.",
    )
    EARLY_STOPPING_PATIENCE: int = Field(
        default=3,
        ge=0,
        description="Stop after this many epochs without a higher validation selection score; zero disables early stopping.",
    )
    IMAGES_PATH: str = Field(
        default="./data/interim/docile_images",
        description="Local page cache or clearml://<dataset-id>/images.",
    )
    NUM_EPOCH: int = Field(
        default=20,
        gt=0,
        description="Maximum training epochs for this run; additional epochs when initial-checkpoint is set.",
    )
    BATCH_SIZE: int = Field(
        default=16, gt=0, description="Token windows per training or evaluation batch."
    )
    MAX_LENGTH_TOKENS: int = Field(
        default=512,
        ge=4,
        le=512,
        description="Maximum tokenized window length, including special tokens.",
    )
    LEARNING_RATE: float = Field(
        default=2e-5, gt=0, description="Peak AdamW learning rate."
    )
    WEIGHT_DECAY: float = Field(
        default=0.02, ge=0, description="AdamW weight decay for decay parameter groups."
    )
    WARMUP_RATIO: float = Field(
        default=0.1,
        ge=0,
        lt=1,
        description="Fraction of optimizer steps used for linear warmup before decay.",
    )
    MIN_WORD_COVERAGE: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Minimum fraction of an OCR word box covered by an annotation.",
    )
    DATALOADER_NUM_WORKERS: int = Field(
        default=0, ge=0, description="Data loader worker processes."
    )
    RANDOM_SEED: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
        description="Seed for data splitting and training.",
    )
    DEVICE: LayoutLMDevice = Field(
        default=LayoutLMDevice.AUTO,
        description="Training device: auto, cpu, cuda, or mps.",
    )
    CLASSIFIER_MODE: ClassifierMode = Field(
        default=ClassifierMode.GROUPED, description="Scope of each BIO classifier head."
    )
    CLASSIFIER_LR_MULTIPLIER: float = Field(
        default=2.5,
        gt=0,
        description="Classifier learning rate relative to the backbone rate.",
    )
    BACKGROUND_WEIGHT: float = Field(
        default=0.60, gt=0, le=1, description="Loss weight for the background label."
    )
    CHECKPOINT_METRIC: CheckpointMetric = Field(
        default=CheckpointMetric.DOCUMENT_HYBRID,
        description="Validation score used for checkpoint selection.",
    )
    CLASSIFIER_DROPOUT: float = Field(
        default=0.20, ge=0, lt=1, description="Classifier dropout probability."
    )
    BBOX_JITTER: int = Field(
        default=8,
        ge=0,
        description="Maximum training box offset on the 0 to 1000 grid.",
    )
    USE_CRF: bool = Field(
        default=True,
        description="Use the grouped BIO CRF decoder and loss when grouped heads are active.",
    )
    O_BIAS: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional per-head O emission bias subtracted during grouped CRF decoding.",
    )
    MIN_SELECTION_CONFIDENCE: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum candidate confidence required for document field selection; zero disables confidence filtering.",
    )
    LR_SCHEDULER: LayoutLMScheduler = Field(
        default=LayoutLMScheduler.COSINE, description="Learning rate decay schedule."
    )
    WINDOW_STRIDE: int = Field(
        default=128,
        ge=0,
        description="Maximum number of token pieces shared by adjacent windows.",
    )
    USE_OFFICIAL_SPLIT: bool = Field(
        default=True, description="Use official DocILE partitions when available."
    )

    @field_validator("O_BIAS")
    @classmethod
    def _validate_o_bias(
        cls, value: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        """Reject nonfinite O bias values."""
        if value is not None and not all(math.isfinite(item) for item in value):
            raise ValueError("O_BIAS values must be finite")
        return value


class MT5Config(BaseSettings):
    """Define settings for mT5 invoice body training and evaluation."""

    model_config = SettingsConfigDict(
        env_prefix="MT5_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATASET_PATH: str = Field(
        default="./data/interim/docile-mt5-body.parquet",
        description="Prepared local Parquet or clearml://<dataset-id>/preprocessed.parquet.",
    )
    MODEL_NAME: str = Field(
        default="google/mt5-base",
        description="Hugging Face checkpoint used to initialize the mT5 model.",
    )
    OUTPUT_DIR: str = Field(
        default="./data/interim/mt5_body_experiment",
        description="Directory for history.csv, metrics, and training reports.",
    )
    CHECKPOINT_PATH: str = Field(
        default="./data/interim/mt5_body_experiment/best.pt",
        description="Path for the checkpoint with the best validation selection score.",
    )
    DIAGNOSTIC_DIR: str = Field(
        default="",
        description="Directory for evaluation diagnostics; empty disables report export.",
    )
    INITIAL_CHECKPOINT: str = Field(
        default="",
        description="Existing best.pt weights for continued fine-tuning; empty starts from the pretrained backbone.",
    )
    DOCUMENT_IDS: list[str] = Field(
        default_factory=list,
        description="Only use these document IDs; empty uses all documents.",
    )
    OVERFIT: bool = Field(
        default=False,
        description="Train and validate on selected documents; skip held-out evaluation and publication.",
    )
    MAX_SOURCE_LENGTH: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Maximum encoder token length.",
    )
    MAX_TARGET_LENGTH: int = Field(
        default=192,
        ge=32,
        le=1024,
        description="Maximum decoder target token length.",
    )
    MULTI_PAGE_MODE: MT5MultiPageMode = Field(
        default=MT5MultiPageMode.HEAD_TAIL,
        description="Multi-page input strategy: head_tail or page_chunk.",
    )
    SPATIAL_MODE: MT5SpatialMode = Field(
        default=MT5SpatialMode.NONE,
        description="Spatial encoding mode: none, line_yx, or word_bbox.",
    )
    PRECISION: MT5Precision = Field(
        default=MT5Precision.AUTO,
        description="Numeric precision: auto, bf16, or fp32; fp16 is rejected.",
    )
    NUM_BEAMS: int = Field(
        default=1, ge=1, le=8, description="Number of beams used for generation."
    )
    CONSTRAIN_DECODING: bool = Field(
        default=False,
        description="Restrict decoding to valid field-tag state transitions.",
    )
    NUM_EPOCH: int = Field(
        default=15, gt=0, description="Maximum number of training epochs."
    )
    BATCH_SIZE: int = Field(default=8, gt=0, description="Examples per training batch.")
    EVAL_BATCH_SIZE: int = Field(
        default=32, ge=1, description="Examples per evaluation batch."
    )
    GRADIENT_ACCUMULATION_STEPS: int = Field(
        default=2, ge=1, description="Micro-batches accumulated per optimizer update."
    )
    LEARNING_RATE: float = Field(
        default=3e-4, gt=0, description="Peak AdamW learning rate."
    )
    WEIGHT_DECAY: float = Field(default=0.01, ge=0, description="AdamW weight decay.")
    WARMUP_RATIO: float = Field(
        default=0.1,
        ge=0,
        lt=1,
        description="Fraction of optimizer steps used for linear warmup.",
    )
    MAX_GRAD_NORM: float = Field(
        default=1.0, gt=0, description="Maximum gradient norm for clipping."
    )
    LR_SCHEDULER: LayoutLMScheduler = Field(
        default=LayoutLMScheduler.COSINE, description="Learning rate decay schedule."
    )
    EARLY_STOPPING_PATIENCE: int = Field(
        default=4,
        ge=0,
        description="Stop after this many generation evaluations without improvement; zero disables early stopping.",
    )
    VAL_GENERATION_START_EPOCH: int = Field(
        default=1, ge=1, description="First scheduled validation generation epoch."
    )
    VAL_GENERATION_INTERVAL: int = Field(
        default=1,
        ge=1,
        description="Epochs between scheduled validation generation passes.",
    )
    CHECKPOINT_METRIC: MT5CheckpointMetric = Field(
        default=MT5CheckpointMetric.MT5_BODY_HYBRID,
        description="Validation score used for checkpoint selection.",
    )
    MIN_WORD_COVERAGE: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Minimum fraction of an OCR word box covered by an annotation.",
    )
    DATALOADER_NUM_WORKERS: int = Field(
        default=0, ge=0, description="Data loader worker processes."
    )
    RANDOM_SEED: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
        description="Seed for data splitting and training.",
    )
    DEVICE: LayoutLMDevice = Field(
        default=LayoutLMDevice.AUTO,
        description="Training device: auto, cpu, cuda, or mps.",
    )
    USE_OFFICIAL_SPLIT: bool = Field(
        default=True, description="Use official DocILE partitions when available."
    )


class BertPytorchDebugConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BERT_PYTORCH_DEBUG_", env_file=".env", extra="ignore"
    )

    CHECKPOINT_DIR: str = Field(
        default="./data/interim/bert_pytorch_checkpoint",
        description="Saved PyTorch training checkpoint and validation inputs.",
    )
    OUTPUT_DIR: str = Field(
        default="./data/interim/bert_decoder_debug",
        description="Output directory for decoder metrics and entity errors.",
    )
    DEVICE: str = Field(
        default="auto", description="Inference device: auto, cpu, cuda, or mps."
    )
    SPLIT: str = Field(
        default="validation", description="Evaluation split: validation or test."
    )
    DATASET_PATH: str = Field(
        default="",
        description="Original prepared DocILE dataset for checkpoints without saved test records.",
    )
    RANDOM_SEED: int = Field(
        default=42,
        description="Original training split seed for rebuilding test records.",
    )


class ClearMLPipelineConfig(BaseSettings):
    """Configure pipeline orchestration separately from model hyperparameters."""

    model_config = SettingsConfigDict(
        env_prefix="CLEARML_PIPELINE_", env_file=".env", extra="ignore"
    )

    PROJECT: str = Field(
        default="ocr", description="ClearML project for pipeline runs."
    )
    EXECUTION: PipelineExecution = Field(
        default=PipelineExecution.LOCAL,
        description="Run stages as local subprocesses or through a ClearML agent queue.",
    )
    QUEUE: str = Field(default="default", description="ClearML agent execution queue.")
    BERT_MODE: BertRunMode = Field(
        default=BertRunMode.MODEL,
        description="BERT models to train: model, line-items, or both.",
    )


class ClearMLDatasetConfig(BaseSettings):
    """Configure storage for versioned invoice datasets."""

    model_config = SettingsConfigDict(
        env_prefix="CLEARML_DATASET_", env_file=".env", extra="ignore"
    )
    PROJECT: str = Field(default="ocr", description="ClearML project for datasets.")
    OUTPUT_URI: str = Field(
        default="",
        description="Upload storage URI; empty uses ClearML default storage.",
    )


class PaddleOCRConfig(BaseSettings):
    """Set the runtime options for PaddleOCR."""

    model_config = SettingsConfigDict(
        env_prefix="PADDLEOCR_", env_file=".env", extra="ignore"
    )

    PROFILE: OcrProfile = OcrProfile.DEFAULT
    LANG: str = "en"
    MIN_CONFIDENCE: float = Field(default=0.30, ge=0.0, le=1.0)
    USE_TEXTLINE_ORIENTATION: bool = True
    DEVICE: LayoutLMDevice = LayoutLMDevice.AUTO
    DET_MODEL_DIR: str = ""
    REC_MODEL_DIR: str = ""
    DET_MODEL_NAME: str = ""
    REC_MODEL_NAME: str = ""
    ENABLE_HPI: bool = False
    REC_BATCH_SIZE: int = Field(default=32, gt=0)
    DET_LIMIT_SIDE_LEN: int = Field(default=960, ge=320, le=4096)
    PRECISION: Literal["fp16", "fp32"] = "fp16"

    @model_validator(mode="after")
    def _apply_profile_defaults(self) -> "PaddleOCRConfig":
        """Populate omitted fields from the selected OCR profile."""
        if self.PROFILE == OcrProfile.DEFAULT:
            return self
        explicit = self.model_fields_set
        if self.PROFILE in {OcrProfile.SERVER_FAST, OcrProfile.MOBILE_FAST}:
            if "USE_TEXTLINE_ORIENTATION" not in explicit:
                object.__setattr__(self, "USE_TEXTLINE_ORIENTATION", False)
            if "ENABLE_HPI" not in explicit:
                object.__setattr__(self, "ENABLE_HPI", True)
        if self.PROFILE == OcrProfile.MOBILE_FAST:
            if "DET_MODEL_NAME" not in explicit:
                object.__setattr__(self, "DET_MODEL_NAME", "PP-OCRv5_mobile_det")
            if "REC_MODEL_NAME" not in explicit:
                object.__setattr__(self, "REC_MODEL_NAME", "PP-OCRv5_mobile_rec")
        return self


class InferenceConfig(BaseSettings):
    """Set the published models and runtime options for inference."""

    model_config = SettingsConfigDict(
        env_prefix="INFERENCE_", env_file=".env", extra="ignore"
    )

    MODEL_NAME: str = "layoutlmv3-body-best"
    MT5_MODEL_NAME: str = "mt5-body-best"
    BODY_MODEL_NAME: str = ""
    ITEMS_MODEL_NAME: str = ""
    RENDER_DPI: int = Field(default=300, ge=150, le=600)
    PROJECT: str = "ocr"
    MODELS_CACHE_DIR: str = "./data/interim/models_cache"
    CACHE_DIR: str = "./data/interim/inference_cache"
    BATCH_SIZE: int = Field(default=8, gt=0)
    DEVICE: LayoutLMDevice = LayoutLMDevice.AUTO
    CACHE_IMAGES: bool = True
    WARMUP_OCR: bool = False
    USE_FP16: bool = True
    PDF_TEXT_MODE: PdfTextMode = PdfTextMode.AUTO
    DIGITAL_RENDER_DPI: int = Field(default=150, ge=72, le=600)
    DIGITAL_MIN_WORDS: int = Field(default=10, ge=1)
    DIGITAL_MAX_SINGLE_IMAGE_COVERAGE: float = Field(default=0.25, ge=0.0, le=1.0)
    DIGITAL_MAX_TOTAL_IMAGE_COVERAGE: float = Field(default=0.35, ge=0.0, le=2.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    BERT_PYTORCH: BertPytorchConfig = Field(default_factory=BertPytorchConfig)
    LAYOUTLM: LayoutLMConfig = Field(default_factory=LayoutLMConfig)
    MT5: MT5Config = Field(default_factory=MT5Config)
    BERT_PYTORCH_DEBUG: BertPytorchDebugConfig = Field(
        default_factory=BertPytorchDebugConfig
    )
    DOCILE: DocileInvoicesConfig = Field(default_factory=DocileInvoicesConfig)
    CLEARML_PIPELINE: ClearMLPipelineConfig = Field(
        default_factory=ClearMLPipelineConfig
    )
    CLEARML_DATASET: ClearMLDatasetConfig = Field(default_factory=ClearMLDatasetConfig)
    PADDLEOCR: PaddleOCRConfig = Field(default_factory=PaddleOCRConfig)
    INFERENCE: InferenceConfig = Field(default_factory=InferenceConfig)
    RANDOM_SEED: int = 42
    DOCILE_TOKEN: str = Field(default="", repr=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()
