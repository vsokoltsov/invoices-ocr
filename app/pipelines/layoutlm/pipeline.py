from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import cast

import pandas as pd
from transformers import AutoTokenizer, LayoutLMv3ImageProcessor, set_seed
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from app.aggregates.layoutlm.params import LayoutLMTrainingParams
from app.datasets.split import DatasetsSplit
from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.address import AddressReconstructor
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.layoutlm.publisher import ClearMLPublisher
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.results import EvaluationResult
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.components import ModelPipeline
from app.pipelines.device import DeviceSelector
from app.pipelines.layoutlm.dataloader import InvoiceDataLoaders
from app.pipelines.layoutlm.evaluate import EvaluateTraining
from app.pipelines.layoutlm.preprocess import LayoutLMPreprocess
from app.pipelines.layoutlm.training import LayoutLMTraining
from app.pipelines.loading import DocileDataset
from app.pipelines.publish import PublishModel
from app.pipelines.timing import StageTimings


@dataclass
class LayoutLMTrainingPipeline(ModelPipeline):
    """Configure reusable LayoutLM components for local and ClearML execution.

    Attributes:
        params: Fixed dataset, model, image-cache, and optimization settings.
    """

    params: LayoutLMTrainingParams

    @property
    def random_seed(self):
        """Return the document split and training seed."""
        return self.params.random_seed

    def load_source(self) -> pd.DataFrame:
        """Load validated DocILE documents with OCR boxes and PDF paths.

        Returns:
            Prepared source DataFrame.
        """
        return self.source.load()

    def load_validation_source(self) -> pd.DataFrame:
        """Load validation documents without reading held-out document payloads."""
        return self.source.load_validation(
            self.random_seed,
            use_official_split=self.params.use_official_split,
        )

    def run_validation(self) -> EvaluationResult:
        """Train and score validation before the held-out promotion gate."""
        if self.is_overfit:
            raise ValueError("--validation-only requires a disjoint validation split")
        timings = StageTimings(self.artifacts.output_dir / "stage_timings.csv")
        set_seed(self.random_seed)
        with timings.measure("load_source"):
            split = self.source.load_development(
                self.random_seed, use_official_split=self.params.use_official_split
            )
            _ = self.device
        with timings.measure("prepare_run"):
            self.prepare_run()
        with timings.measure("preprocess"):
            prepared = self.preprocess_step.run_development(split)
        with timings.measure("build_loaders"):
            loaders = {
                "train": self.loader_step.create_loader(
                    prepared.records.train, training=True
                ),
                "val": self.loader_step.create_loader(
                    prepared.records.val, training=False
                ),
            }
        with timings.measure("train"):
            trained = self.train_prepared(loaders, prepared, split)
        return self.evaluation_step.eval_validation(trained, loaders, timings=timings)

    @property
    def source(self) -> DocileDataset:
        """Use the same source schema and document selection for every split."""
        return DocileDataset(
            self.params.dataset_path,
            frozenset(
                {
                    "document_id",
                    "json_data",
                    "text_with_boxes",
                    "pdf_path",
                }
            ),
            document_ids=self.params.document_ids,
            minimum_documents=1 if self.params.overfit else 6,
        )

    @property
    def is_overfit(self) -> bool:
        """Return whether the selected documents are used for memorization."""
        return self.params.overfit

    def split_documents(self, df, random_seed):
        """Reuse selected documents for validation only in explicit overfit mode.

        Args:
            df: Selected document rows, retaining all source pages.
            random_seed: Seed for the normal disjoint split.

        Returns:
            Normal partitions, or matching train/validation and an empty test set.
        """
        if not self.params.overfit:
            return DatasetsSplit.from_source(
                df, random_seed, use_official_split=self.params.use_official_split
            )
        print(
            "[overfit] Training and validation use the same selected documents; "
            "scores measure memorization. Held-out testing and publication are disabled.",
            flush=True,
        )
        return DatasetsSplit(df.copy(), df.copy(), df.iloc[:0].copy())

    @cached_property
    def device(self):
        """Resolve and validate the configured execution device."""
        return DeviceSelector(self.params.device).resolve()

    @cached_property
    def artifacts(self):
        """Return storage for the model, reports, processor, and image cache."""
        return LayoutLMArtifacts.from_params(self.params)

    @cached_property
    def initial_loader(self) -> LayoutLMCheckpointLoader | None:
        """Select an optional local checkpoint without changing its source files."""
        if not self.params.initial_checkpoint:
            return None
        return LayoutLMCheckpointLoader(
            LayoutLMArtifacts.for_checkpoint(Path(self.params.initial_checkpoint)),
            self.device,
        )

    @cached_property
    def initial_checkpoint(self) -> dict | None:
        """Read initial architecture metadata before page preparation."""
        if self.initial_loader is None:
            return None
        checkpoint = self.initial_loader.read()
        if checkpoint["max_length"] != self.params.max_length_tokens:
            raise ValueError("--max-length-tokens must match the initial checkpoint")
        if checkpoint["epoch"] < 0:
            raise ValueError("Initial checkpoint epoch must be at least zero")
        return checkpoint

    @property
    def classifier_mode(self) -> ClassifierMode:
        """Use the initial checkpoint architecture when continuing training."""
        if self.initial_checkpoint is None:
            return self.params.classifier_mode
        return ClassifierMode.from_classifier_id(
            self.initial_checkpoint.get(
                "classifier", ClassifierMode.SINGLE.classifier_id
            )
        )

    @property
    def effective_use_crf(self) -> bool:
        """Resolve explicit CLI choice or preserve the source checkpoint mode."""
        if self.initial_checkpoint is None or self.params.explicit_use_crf:
            return bool(
                self.params.use_crf and self.classifier_mode == ClassifierMode.GROUPED
            )
        config = self.initial_checkpoint.get("model_config", {})
        saved = self.initial_checkpoint.get("use_crf", config.get("use_crf", False))
        return bool(saved and self.classifier_mode == ClassifierMode.GROUPED)

    @property
    def independent_fields(self) -> bool:
        """Return whether the classifier has a head dimension."""
        return self.classifier_mode != ClassifierMode.SINGLE

    @property
    def processor_source(self) -> str:
        """Prefer the saved processor; use the checkpoint backbone as fallback."""
        if self.initial_loader is None:
            return self.params.model_name
        checkpoint = self.initial_checkpoint
        assert checkpoint is not None
        processor = self.initial_loader.artifacts.output_dir / "processor"
        return str(processor) if processor.is_dir() else checkpoint["model_name"]

    @cached_property
    def schema(self):
        """Return the configured invoice BIO label mapping."""
        if self.initial_checkpoint is not None:
            return LayoutLMCheckpointLoader.schema(self.initial_checkpoint)
        schema = (
            InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY)
            if self.params.line_items_only
            else InvoiceLabelSchema()
        )
        return (
            grouped_training_schema(schema)
            if self.classifier_mode == ClassifierMode.GROUPED
            else schema
        )

    @cached_property
    def tokenizer(self):
        """Load a fast tokenizer with OCR-word alignment support.

        Raises:
            ValueError: The checkpoint does not provide a fast tokenizer.
        """
        tokenizer = AutoTokenizer.from_pretrained(self.processor_source, use_fast=True)
        if tokenizer is None or not tokenizer.is_fast:
            raise ValueError(
                "LayoutLM training requires a fast tokenizer with word IDs"
            )
        return cast(TokenizersBackend, tokenizer)

    @cached_property
    def image_processor(self):
        """Load image preprocessing with built-in OCR disabled."""
        return LayoutLMv3ImageProcessor.from_pretrained(
            self.processor_source, apply_ocr=False
        )

    def prepare_run(self):
        """Create output directories and save model and processor configuration."""
        if self.initial_loader is not None:
            source = self.initial_loader.artifacts
            if (
                source.checkpoint_path == self.artifacts.checkpoint_path
                or source.output_dir == self.artifacts.output_dir
            ):
                raise ValueError(
                    "Use a new --output-dir and --checkpoint-path for continued training"
                )
        self.artifacts.prepare()
        self.artifacts.save_processor(self.tokenizer, self.image_processor)
        self.artifacts.save_config(
            {
                **asdict(self.params),
                "model_name": self.initial_checkpoint["model_name"]
                if self.initial_checkpoint
                else self.params.model_name,
                "field_to_entity": self.schema.field_to_entity,
                "classifier_mode": self.classifier_mode,
                "classifier": self.classifier_mode.classifier_id,
                "use_crf": self.effective_use_crf,
                "address_gap_ratio": None,
                "address_gap_ratios": AddressReconstructor().gap_ratios,
                "reading_order": "no-xy-cut"
                if self.params.line_items_only
                else "xy-cut-v2",
                "address_name_gap_ratio": 0.0 if self.independent_fields else 2.0,
                "initial_epoch": self.initial_checkpoint["epoch"]
                if self.initial_checkpoint
                else 0,
                "initialization": "saved weights; fresh optimizer and schedule"
                if self.initial_checkpoint
                else "pretrained backbone",
            }
        )

    @cached_property
    def model(self):
        """Initialize training weights only when the training task needs them."""
        if self.initial_loader is not None:
            model = self.initial_loader.load(self.initial_checkpoint)[0]
            model.configure_crf(
                self.effective_use_crf,
                o_bias=self.params.o_bias if self.params.o_bias is not None else None,
            )
            model.dropout.p = self.params.classifier_dropout
            model.bbox_jitter = self.params.bbox_jitter
            model.min_selection_confidence = self.params.min_selection_confidence
            model.backbone.config.min_selection_confidence = (
                self.params.min_selection_confidence
            )
            return model
        return LayoutLMFieldExtractor(
            model_name=self.params.model_name,
            num_labels=self.schema.num_labels,
            id2label=self.schema.id2label,
            label2id=self.schema.label2id,
            classifier_mode=self.classifier_mode,
            classifier_dropout=self.params.classifier_dropout,
            bbox_jitter=self.params.bbox_jitter,
            use_crf=self.effective_use_crf,
            o_bias=self.params.o_bias,
            min_selection_confidence=self.params.min_selection_confidence,
        ).to(self.device)

    @cached_property
    def preprocess_step(self):
        """Configure page preparation without initializing training weights."""
        return LayoutLMPreprocess(
            InvoicePreprocessor(
                fields=self.schema.field_to_entity,
                label2id=self.schema.label2id,
                min_coverage=self.params.min_word_coverage,
                classifier_mode=self.classifier_mode,
                grouped_schema_version=self.schema.grouped_schema_version,
                injected_auxiliary_fields=self.schema.injected_auxiliary_fields,
            ),
            self.artifacts,
            overfit=self.params.overfit,
            reading_order="no-xy-cut" if self.params.line_items_only else "xy-cut-v2",
        )

    @cached_property
    def loader_step(self):
        """Configure image, text, and coordinate dataset construction."""
        return InvoiceDataLoaders(
            tokenizer=self.tokenizer,
            image_processor=self.image_processor,
            converter=AttachmentToImageConverter(self.artifacts),
            device=self.device,
            batch_size=self.params.batch_size,
            max_length_tokens=self.params.max_length_tokens,
            num_workers=self.params.dataloader_num_workers,
            window_stride=min(
                self.params.window_stride, (self.params.max_length_tokens - 2) // 2
            ),
        )

    @cached_property
    def training_step(self):
        """Configure LayoutLM optimizer, schedule, metrics, and checkpoints."""
        inspector = (
            EntityErrorInspector(
                model=self.model,
                label_schema=self.schema,
                device=self.device,
                converter=self.loader_step.converter,
                max_visualizations=self.params.max_visualizations,
            )
            if self.params.diagnostic_dir
            else None
        )
        return LayoutLMTraining(
            model=self.model,
            schema=self.schema,
            device=self.device,
            epochs=self.params.num_epoch,
            learning_rate=self.params.learning_rate,
            weight_decay=self.params.weight_decay,
            warmup_ratio=self.params.warmup_ratio,
            artifacts=self.artifacts,
            start_epoch=self.initial_checkpoint["epoch"]
            if self.initial_checkpoint
            else 0,
            evaluate_initial=self.initial_checkpoint is not None,
            early_stopping_patience=self.params.early_stopping_patience,
            classifier_lr_multiplier=self.params.classifier_lr_multiplier,
            background_weight=self.params.background_weight,
            head_background_weights=self.params.head_background_weights,
            explicit_background_weight=self.params.explicit_background_weight,
            checkpoint_metric=self.params.checkpoint_metric,
            save_last_checkpoint=self.params.save_last_checkpoint,
            save_epoch_checkpoints=self.params.save_epoch_checkpoints,
            lr_scheduler=self.params.lr_scheduler,
            inspector=inspector,
            debugger=LayoutLMModelDebugger(
                self.model,
                self.schema,
                self.device,
                Path(self.params.model_debug_dir),
                words=tuple(self.params.debug_words),
                max_samples=self.params.debug_max_samples,
                captum_steps=self.params.captum_steps,
            )
            if self.params.model_debug_dir
            else None,
        )

    @cached_property
    def evaluation_step(self):
        """Configure saved-checkpoint test evaluation."""
        return EvaluateTraining(
            self.artifacts,
            self.device,
            calibrate_validation=self.params.calibrate_validation,
            max_visualizations=self.params.max_visualizations,
            checkpoint_metric=self.params.checkpoint_metric,
            model_debug_dir=self.params.model_debug_dir,
            debug_max_samples=self.params.debug_max_samples,
            captum_steps=self.params.captum_steps,
        )

    @cached_property
    def publisher_step(self):
        """Configure LayoutLM artifact publication."""
        task_name = (
            "layoutlmv3-items" if self.params.line_items_only else "layoutlmv3-body"
        )
        return PublishModel(ClearMLPublisher(self.artifacts, task_name=task_name))

    def train_prepared(self, dataloaders, preprocess_result, split):
        """Train LayoutLM from persisted prepared page records.

        Args:
            dataloaders: Constructed split loaders.
            preprocess_result: Preparation outputs; already represented in the loaders.
            split: Source partitions; page training uses the prepared records.

        Returns:
            Saved best-checkpoint and history locations.
        """
        return self.training_step.train(dataloaders)
