"""Local and ClearML orchestration for mT5 invoice body fine-tuning."""

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader
from transformers import set_seed

from app.aggregates.mt5.params import MT5TrainingParams
from app.datasets.split import DatasetsSplit
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.mt5.model import MT5FieldGenerator, load_mt5_tokenizer
from app.extraction.mt5.preprocess import InvoicePreprocessor
from app.extraction.mt5.publisher import ClearMLPublisher
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.components import ModelPipeline
from app.pipelines.device import DeviceSelector
from app.pipelines.loading import DocileDataset
from app.pipelines.mt5.dataloader import MT5DataLoaders
from app.pipelines.mt5.evaluate import MT5EvaluateTraining
from app.pipelines.mt5.preprocess import MT5Preprocess
from app.pipelines.mt5.training import MT5Training
from app.pipelines.preprocess import PreprocessResult
from app.pipelines.publish import PublishModel
from app.pipelines.timing import StageTimings


@dataclass
class MT5TrainingPipeline(ModelPipeline):
    """Configure reusable mT5 components for local and ClearML runs."""

    params: MT5TrainingParams
    vendor_overlap: float = 0.0
    processor_dir: Path | None = None

    @property
    def random_seed(self) -> int:
        """Return the document split and training seed."""
        return self.params.random_seed

    def load_source(self) -> pd.DataFrame:
        """Load source documents with annotations and OCR words."""
        return self.source.load()

    def load_validation_source(self) -> pd.DataFrame:
        """Load validation documents without reading held-out payloads."""
        return self.source.load_validation(
            self.random_seed,
            use_official_split=self.params.use_official_split,
        )

    def load_development_split(self) -> DatasetsSplit:
        """Load training and validation payloads without opening the test split."""
        split = self.source.load_development(
            self.random_seed, use_official_split=self.params.use_official_split
        )
        self._verify_overlap(split.train, split.val)
        return split

    @property
    def source(self) -> DocileDataset:
        """Create the source loader with required mT5 columns."""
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
        """Return whether selected documents are reused for memorization."""
        return self.params.overfit

    @staticmethod
    def _vendor_overlap(train: pd.DataFrame, validation: pd.DataFrame) -> float:
        """Calculate the fraction of validation documents sharing a train vendor."""
        if validation.empty:
            return 0.0
        train_vendors = {
            DatasetsSplit._vendor_key(row) for row in train.to_dict("records")
        }
        overlap = sum(
            DatasetsSplit._vendor_key(row) in train_vendors
            for row in validation.to_dict("records")
        )
        return overlap / len(validation)

    def _verify_overlap(self, train: pd.DataFrame, validation: pd.DataFrame) -> None:
        overlap = self._vendor_overlap(train, validation)
        self.vendor_overlap = overlap
        if self.params.use_official_split and overlap != 0.0:
            raise ValueError(
                f"Train and validation share vendors: train_val_vendor_overlap={overlap:.4f}"
            )

    def split_documents(self, df: pd.DataFrame, random_seed: int) -> DatasetsSplit:
        """Split documents and verify training/validation vendor disjointness."""
        if not self.params.overfit:
            split = DatasetsSplit.from_source(
                df, random_seed, use_official_split=self.params.use_official_split
            )
            self._verify_overlap(split.train, split.val)
            return split
        print(
            "[overfit] Training and validation use the same selected documents; "
            "scores measure memorization. Held-out testing and publication are disabled.",
            flush=True,
        )
        self.vendor_overlap = 0.0
        return DatasetsSplit(df.copy(), df.copy(), df.iloc[:0].copy())

    @cached_property
    def device(self):
        """Resolve and validate the execution device."""
        return DeviceSelector(self.params.device).resolve()

    @cached_property
    def artifacts(self) -> MT5Artifacts:
        """Return storage for checkpoint, metrics, processor, and diagnostics."""
        return MT5Artifacts.from_params(self.params)

    @cached_property
    def tokenizer(self):
        """Load the fast tokenizer with atomic slot special tokens."""
        if self.processor_dir is not None:
            return load_mt5_tokenizer(self.processor_dir)
        if self.params.initial_checkpoint:
            source = MT5Artifacts(
                output_dir=Path(self.params.initial_checkpoint)
                .expanduser()
                .resolve()
                .parent,
                checkpoint_path=Path(self.params.initial_checkpoint)
                .expanduser()
                .resolve(),
            )
            if source.processor_dir.is_dir():
                return load_mt5_tokenizer(source.processor_dir)
        return load_mt5_tokenizer(self.params.model_name)

    @cached_property
    def model(self) -> MT5FieldGenerator:
        """Create or restore the mT5 model before training."""
        if self.params.initial_checkpoint:
            path = Path(self.params.initial_checkpoint).expanduser().resolve()
            source = MT5Artifacts(output_dir=path.parent, checkpoint_path=path)
            model, _ = MT5CheckpointLoader(source).load(
                tokenizer=self.tokenizer,
                device=self.device,
                precision=self.params.precision,
            )
            return model
        return MT5FieldGenerator(
            model_name=self.params.model_name,
            tokenizer=self.tokenizer,
            precision=self.params.precision,
            field_to_entity=FIELD_TO_ENTITY,
        ).to(self.device)

    def prepare_run(self) -> None:
        """Create run directories and persist processor and configuration."""
        if self.params.initial_checkpoint:
            source = MT5Artifacts(
                output_dir=Path(self.params.initial_checkpoint)
                .expanduser()
                .resolve()
                .parent,
                checkpoint_path=Path(self.params.initial_checkpoint)
                .expanduser()
                .resolve(),
            )
            if (
                source.output_dir == self.artifacts.output_dir
                or source.checkpoint_path == self.artifacts.checkpoint_path
            ):
                raise ValueError(
                    "Use a new --output-dir and --checkpoint-path for continued training"
                )
        self.artifacts.prepare()
        self.artifacts.save_processor(self.tokenizer)
        self.artifacts.save_config(
            {
                **asdict(self.params),
                "model_name": self.params.model_name,
                "field_to_entity": FIELD_TO_ENTITY,
                "reading_order": "xy-cut-v2",
                "reference_leakage_in_inference": 0,
                "train_val_vendor_overlap": self.vendor_overlap,
            }
        )

    @cached_property
    def preprocess_step(self) -> MT5Preprocess:
        """Prepare validated mT5 records without initializing the model."""
        return MT5Preprocess(
            InvoicePreprocessor(
                fields=FIELD_TO_ENTITY,
                min_coverage=self.params.min_word_coverage,
            ),
            self.artifacts,
            overfit=self.params.overfit,
        )

    @cached_property
    def loader_step(self) -> MT5DataLoaders:
        """Create tokenizing datasets and loaders for all splits."""
        return MT5DataLoaders(
            device=self.device,
            batch_size=self.params.batch_size,
            eval_batch_size=self.params.eval_batch_size,
            random_seed=self.random_seed,
            max_length_tokens=self.params.max_source_length,
            num_workers=self.params.dataloader_num_workers,
            tokenizer=self.tokenizer,
            multi_page_mode=self.params.multi_page_mode,
            spatial_mode=self.params.spatial_mode,
            max_target_length=self.params.max_target_length,
        )

    @cached_property
    def training_step(self) -> MT5Training:
        """Configure optimization, validation generation, and checkpoints."""
        evaluator = MT5BodyEvaluator(
            self.model,
            self.tokenizer,
            self.device,
            artifacts=self.artifacts,
            checkpoint_metric=self.params.checkpoint_metric,
            max_target_length=self.params.max_target_length,
            num_beams=self.params.num_beams,
            constrain_decoding=self.params.constrain_decoding,
            train_val_vendor_overlap=self.vendor_overlap,
            multi_page_mode=self.params.multi_page_mode,
            use_official_split=self.params.use_official_split,
            split_random_seed=self.random_seed,
        )
        return MT5Training(
            model=self.model,
            tokenizer=self.tokenizer,
            artifacts=self.artifacts,
            device=self.device,
            epochs=self.params.num_epoch,
            learning_rate=self.params.learning_rate,
            weight_decay=self.params.weight_decay,
            warmup_ratio=self.params.warmup_ratio,
            gradient_accumulation_steps=self.params.gradient_accumulation_steps,
            max_grad_norm=self.params.max_grad_norm,
            lr_scheduler=self.params.lr_scheduler,
            early_stopping_patience=self.params.early_stopping_patience,
            checkpoint_metric=self.params.checkpoint_metric,
            max_source_length=self.params.max_source_length,
            max_target_length=self.params.max_target_length,
            multi_page_mode=self.params.multi_page_mode,
            spatial_mode=self.params.spatial_mode,
            num_beams=self.params.num_beams,
            constrain_decoding=self.params.constrain_decoding,
            field_to_entity=FIELD_TO_ENTITY,
            save_last_checkpoint=self.params.save_last_checkpoint,
            save_epoch_checkpoints=self.params.save_epoch_checkpoints,
            val_generation_start_epoch=self.params.val_generation_start_epoch,
            val_generation_interval=self.params.val_generation_interval,
            evaluator=evaluator,
        )

    @cached_property
    def evaluation_step(self) -> MT5EvaluateTraining:
        """Configure saved-checkpoint validation or held-out evaluation."""
        return MT5EvaluateTraining(
            self.artifacts,
            self.device,
            checkpoint_metric=self.params.checkpoint_metric,
            num_beams=self.params.num_beams,
            constrain_decoding=self.params.constrain_decoding,
            train_val_vendor_overlap=self.vendor_overlap,
            precision=self.params.precision,
            use_official_split=self.params.use_official_split,
            split_random_seed=self.random_seed,
        )

    @cached_property
    def publisher_step(self) -> PublishModel:
        """Configure ClearML artifact and model publication."""
        return PublishModel(ClearMLPublisher(self.artifacts, task_name="mt5-body"))

    def train_prepared(self, dataloaders, preprocess_result, split):
        """Train using prepared records and split loaders."""
        return self.training_step.train(dataloaders)

    def run(self) -> str:
        """Train on development data and open the test split only after approval."""
        if self.is_overfit:
            return super().run()
        timings = StageTimings(self.artifacts.output_dir / "stage_timings.csv")
        selected = self.run_validation(timings=timings)
        trained = TrainingResult(selected.checkpoint_path, self.artifacts.history_path)
        result = self.evaluate_held_out(trained, timings=timings)
        with timings.measure("publish"):
            return self.publisher_step.publish(result)

    def evaluate_held_out(
        self, trained: TrainingResult, *, timings: StageTimings | None = None
    ) -> EvaluationResult:
        """Open and score the test split only after the selected checkpoint is approved."""
        if not self.params.use_official_split or self.random_seed != 42:
            raise ValueError(
                "Held-out mT5 test requires the official split and random seed 42"
            )
        self.evaluation_step.check_test_approval(trained)
        timings = timings or StageTimings(
            self.artifacts.output_dir / "held_out_timings.csv"
        )
        with timings.measure("held_out_load_source"):
            metrics = self.artifacts.read_json(self.artifacts.validation_metrics_path)
            split = self.source.load_approved_split(
                self.random_seed, validation_ids=metrics["validation_document_ids"]
            )
            self._verify_overlap(split.train, split.val)
        with timings.measure("held_out_preprocess"):
            prepared = self.preprocess_step.run(split)
        with timings.measure("held_out_build_loader"):
            loader = self.loader_step.create_loader(
                prepared.records.test, training=False
            )
        return self.evaluation_step.eval(trained, {"test": loader}, timings=timings)

    def run_validation(
        self, *, timings: StageTimings | None = None
    ) -> EvaluationResult:
        """Train and score validation without touching held-out test payloads."""
        if self.is_overfit:
            raise ValueError("--validation-only requires a disjoint validation split")
        timings = timings or StageTimings(
            self.artifacts.output_dir / "stage_timings.csv"
        )
        set_seed(self.random_seed)
        with timings.measure("load_source"):
            split = self.load_development_split()
            _ = self.device
        with timings.measure("prepare_run"):
            self.prepare_run()
        with timings.measure("preprocess"):
            prepared = self.preprocess_step.run_development(split)
        with timings.measure("build_loaders"):
            loaders = self.build_development_loaders(prepared)
        with timings.measure("train"):
            trained = self.train_prepared(loaders, prepared, split)
        return self.complete_validation(trained, loaders, timings=timings)

    def build_development_loaders(
        self, prepared: PreprocessResult
    ) -> dict[str, DataLoader]:
        """Build loaders for development partitions only."""
        return {
            name: self.loader_step.create_loader(
                getattr(prepared.records, name), training=name == "train"
            )
            for name in ("train", "val")
        }

    def complete_validation(
        self,
        trained: TrainingResult,
        loaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Finalize validation evidence for the selected checkpoint."""
        saved = self._saved_validation(trained)
        if saved is not None:
            return saved
        return self.evaluation_step.eval_validation(trained, loaders, timings=timings)

    def _saved_validation(self, trained: TrainingResult) -> EvaluationResult | None:
        """Reuse validation artifacts only when they describe the best checkpoint."""
        epoch = self.training_step.best_validation_epoch
        metrics_path = self.artifacts.validation_metrics_path
        if epoch is None or not metrics_path.is_file():
            return None
        self.artifacts.validate_checkpoint_reference(trained.checkpoint_path)
        metrics = self.artifacts.read_json(metrics_path)
        if (
            metrics.get("selected_epoch") != epoch
            or metrics.get("split") != "validation"
        ):
            return None
        if self.artifacts.diagnostics_dir is not None:
            directory = self.artifacts.diagnostics_dir / "validation"
            if not all(
                (directory / name).is_file()
                for name in (
                    "document_fields.csv",
                    "document_metrics.jsonl",
                    "entity_errors.csv",
                    "per_entity.csv",
                    "prediction_contract.json",
                )
            ):
                return None
            with (directory / "document_metrics.jsonl").open(
                encoding="utf-8"
            ) as stream:
                diagnostic = json.loads(stream.readline())
            if (
                diagnostic.get("epoch") != epoch
                or diagnostic.get("split") != "validation"
            ):
                return None
        return EvaluationResult(trained.checkpoint_path, metrics_path)
