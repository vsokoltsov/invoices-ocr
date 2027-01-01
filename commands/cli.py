import argparse
import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

from app.aggregates.bert.params import (
    BertPytorchDebugParams,
    BertPytorchParams,
)
from app.aggregates.layoutlm.params import LayoutLMDevice, LayoutLMTrainingParams
from app.aggregates.mt5.params import MT5TrainingParams
from app.config import (
    BertPytorchConfig,
    BertPytorchDebugConfig,
    ClearMLPipelineConfig,
    DocileInvoicesConfig,
    InferenceConfig,
    LayoutLMConfig,
    MT5Config,
    PaddleOCRConfig,
    Settings,
    get_settings,
)
from app.datasets.docile.downloader import DocileDataset, DocileDatasetDownloader
from app.datasets.docile.enums import DocileSplit
from app.datasets.docile.loader import DocileDatasetLoader
from app.datasets.docile.preprocess import DocileSource
from app.detection.paddleocr import OcrProfile, PdfTextMode
from app.extraction.bert.debug import BertPytorchDebugPipeline
from app.extraction.bert.item_preprocess import ItemPreprocessor
from app.extraction.bert.preprocess import InvoicePreprocessor as BertPreprocessor
from app.extraction.enums import FIELD_TO_ENTITY, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.preprocess import (
    InvoicePreprocessor as LayoutLMPreprocessor,
)
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.prepared import ModelPreparation
from app.extraction.preprocess import InvoicePreprocess
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.bert.pipeline import BertTrainingPipeline
from app.pipelines.timing import StageTimings


def option_name(field_name: str) -> str:
    return "--" + field_name.lower().replace("_", "-")


class BackgroundWeightAction(argparse.Action):
    """Record an explicit background weight for all classifier heads."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        """Save the selected weight and its explicit origin."""
        setattr(namespace, self.dest, values)
        setattr(namespace, "explicit_background_weight", True)


class ExplicitValueAction(argparse.Action):
    """Record an explicit value so saved inference defaults can be restored."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        """Save the value and its command-line origin."""
        setattr(namespace, self.dest, values)
        setattr(namespace, f"explicit_{self.dest.lower()}", True)


class ExplicitBooleanOptionalAction(argparse.BooleanOptionalAction):
    """Record when a caller selects either side of a boolean option."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        """Save the selected value and mark its command-line origin."""
        super().__call__(parser, namespace, values, option_string)
        setattr(namespace, "explicit_use_crf", True)


def add_config_options(
    parser: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup,
    config: BertPytorchConfig
    | BertPytorchDebugConfig
    | LayoutLMConfig
    | MT5Config
    | DocileInvoicesConfig
    | ClearMLPipelineConfig,
    *,
    exclude: tuple[str, ...] = (),
) -> None:
    """Add options for config fields that are not excluded.

    Args:
        exclude: Field names that must not become command-line options.
    """
    if isinstance(config, LayoutLMConfig) and "BACKGROUND_WEIGHT" not in exclude:
        parser.set_defaults(
            explicit_background_weight="BACKGROUND_WEIGHT" in config.model_fields_set
        )
    if isinstance(config, LayoutLMConfig):
        parser.set_defaults(explicit_use_crf=False)
    for name, field in type(config).model_fields.items():
        if name in exclude:
            continue
        default = getattr(config, name)
        if isinstance(default, bool):
            parser.add_argument(
                option_name(name),
                dest=name,
                action=(
                    ExplicitBooleanOptionalAction
                    if name == "USE_CRF" and isinstance(config, LayoutLMConfig)
                    else argparse.BooleanOptionalAction
                ),
                help=field.description,
                default=default,
            )
        elif isinstance(default, list):
            parser.add_argument(
                option_name(name),
                dest=name,
                nargs="+",
                type=str,
                default=default,
                help=field.description,
            )
        elif name == "O_BIAS":
            parser.add_argument(
                option_name(name),
                dest=name,
                nargs=3,
                type=float,
                default=default,
                help=field.description,
                metavar=("HEAD0", "HEAD1", "HEAD2"),
            )
        else:
            parser.add_argument(
                option_name(name),
                dest=name,
                action=BackgroundWeightAction
                if name == "BACKGROUND_WEIGHT"
                else ExplicitValueAction
                if name in {"MIN_SELECTION_CONFIDENCE", "MAX_LENGTH_TOKENS"}
                else "store",
                type=type(default),
                choices=list(type(default)) if isinstance(default, StrEnum) else None,
                help=field.description,
                default=default,
                metavar=option_name(name).removeprefix("--"),
            )


def bert_params(args: argparse.Namespace) -> BertPytorchParams:
    """Resolve fixed BERT settings from training or pipeline CLI arguments.

    Args:
        args: Parsed CLI options with model settings.

    Returns:
        Validated CLI selections as BERT parameters.
    """
    return BertPytorchParams(
        dataset_path=args.DATASET_PATH,
        result_filename=args.RESULT_FILENAME,
        random_seed=args.random_seed,
        model_name=args.MODEL_NAME,
        max_length_tokens=args.MAX_LENGTH_TOKENS,
        batch_size=args.BATCH_SIZE,
        num_epoch=args.NUM_EPOCH,
        learning_rate=args.LEARNING_RATE,
        weight_decay=args.WEIGHT_DECAY,
        diagnostic_dir=args.DIAGNOSTIC_DIR,
        checkpoint_dir=args.CHECKPOINT_DIR,
        line_items_only=args.LINE_ITEMS_ONLY,
    )


def train_bert(args: argparse.Namespace, settings: Settings) -> None:
    BertTrainingPipeline(params=bert_params(args)).run()


def layoutlm_params(args: argparse.Namespace) -> LayoutLMTrainingParams:
    """Resolve validated LayoutLM settings for either execution backend.

    Args:
        args: Parsed model settings.

    Returns:
        LayoutLM training parameters.
    """
    config = LayoutLMConfig(
        _env_file=None,
        **{name: getattr(args, name) for name in LayoutLMConfig.model_fields},
    )
    values = {
        name.lower(): getattr(config, name) for name in LayoutLMConfig.model_fields
    }
    values["explicit_background_weight"] = getattr(
        args, "explicit_background_weight", False
    )
    values["explicit_use_crf"] = getattr(args, "explicit_use_crf", False)
    if not values["explicit_background_weight"]:
        values["background_weight"] = None
    values["calibrate_validation"] = getattr(args, "calibrate_validation", False)
    values["line_items_only"] = getattr(args, "LINE_ITEMS_ONLY", False)
    values["save_last_checkpoint"] = getattr(args, "save_last_checkpoint", False)
    values["save_epoch_checkpoints"] = getattr(args, "save_epoch_checkpoints", False)
    return LayoutLMTrainingParams(**values)


def train_layoutlm(args: argparse.Namespace, settings: Settings) -> None:
    """Train LayoutLM and optionally stop after validation for promotion."""
    from app.pipelines.layoutlm.pipeline import LayoutLMTrainingPipeline

    pipeline = LayoutLMTrainingPipeline(params=layoutlm_params(args))
    if args.validation_only:
        print(pipeline.run_validation().metrics_path)
    else:
        pipeline.run()


def mt5_params(args: argparse.Namespace) -> MT5TrainingParams:
    """Resolve validated mT5 settings for training and evaluation."""
    config = MT5Config(
        _env_file=None,
        **{name: getattr(args, name) for name in MT5Config.model_fields},
    )
    values = {name.lower(): getattr(config, name) for name in MT5Config.model_fields}
    values["save_last_checkpoint"] = getattr(args, "save_last_checkpoint", False)
    values["save_epoch_checkpoints"] = getattr(args, "save_epoch_checkpoints", False)
    return MT5TrainingParams(**values)


def train_mt5(args: argparse.Namespace, settings: Settings) -> None:
    """Train mT5 and optionally stop after validation for promotion."""
    from app.pipelines.mt5.pipeline import MT5TrainingPipeline

    pipeline = MT5TrainingPipeline(params=mt5_params(args))
    if args.validation_only:
        print(pipeline.run_validation().metrics_path)
    else:
        pipeline.run()


def evaluate_mt5(args: argparse.Namespace, settings: Settings) -> None:
    """Score a saved mT5 model on validation or held-out test data."""
    from app.extraction.mt5.artifacts import MT5Artifacts
    from app.extraction.mt5.checkpoint import MT5CheckpointLoader
    from app.extraction.mt5.comparison import (
        compare_mt5_validation_runs,
        require_mt5_test_approval,
        validation_files,
        validation_output_dir,
    )
    from app.extraction.results import TrainingResult
    from app.pipelines.mt5.pipeline import MT5TrainingPipeline

    if args.validation_only and (args.publish_clearml or args.OVERFIT):
        raise ValueError(
            "--validation-only cannot be combined with --publish-clearml or --overfit"
        )
    if args.compare_validation is not None and not args.validation_only:
        raise ValueError("--compare-validation requires --validation-only")
    if args.comparison_output is not None and args.compare_validation is None:
        raise ValueError("--comparison-output requires --compare-validation")
    source_checkpoint = Path(args.CHECKPOINT_PATH).expanduser().resolve()
    source = MT5Artifacts(
        output_dir=source_checkpoint.parent,
        checkpoint_path=source_checkpoint,
    )
    checkpoint = MT5CheckpointLoader(source).read()
    selected = (
        source.read_json(source.validation_metrics_path)
        if source.validation_metrics_path.is_file()
        else {}
    )
    if args.NUM_BEAMS is None:
        args.NUM_BEAMS = selected.get(
            "num_beams", checkpoint.get("num_beams", settings.MT5.NUM_BEAMS)
        )
    if args.CONSTRAIN_DECODING is None:
        args.CONSTRAIN_DECODING = selected.get(
            "constrain_decoding",
            checkpoint.get("constrain_decoding", settings.MT5.CONSTRAIN_DECODING),
        )
    requested = mt5_params(args)
    if not args.validation_only:
        require_mt5_test_approval(
            source,
            checkpoint,
            num_beams=requested.num_beams,
            constrain_decoding=requested.constrain_decoding,
            use_official_split=requested.use_official_split,
            split_random_seed=requested.random_seed,
        )
    output_dir = Path(args.OUTPUT_DIR).expanduser().resolve()
    destination = MT5Artifacts(
        output_dir=output_dir,
        checkpoint_path=output_dir / "best.pt",
        diagnostics_dir=Path(args.DIAGNOSTIC_DIR).expanduser().resolve()
        if args.DIAGNOSTIC_DIR
        else output_dir / "diagnostics"
        if args.compare_validation is not None
        else None,
    )
    if args.validation_only and (
        destination.output_dir == source.output_dir
        or destination.checkpoint_path == source.checkpoint_path
    ):
        raise ValueError("--validation-only requires a separate output directory")
    comparison_path = None
    if args.compare_validation is not None:
        baseline_dir = validation_output_dir(args.compare_validation)
        if output_dir == baseline_dir:
            raise ValueError(
                "The candidate and baseline output directories must differ"
            )
        _, baseline_fields = validation_files(baseline_dir)
        diagnostics = destination.diagnostics_dir
        if diagnostics is None:
            raise ValueError("Validation comparison requires a diagnostics directory")
        candidate_diagnostics = diagnostics / "validation"
        if candidate_diagnostics.resolve() == baseline_fields.parent.resolve():
            raise ValueError(
                "The candidate and baseline diagnostics directories must differ"
            )
        comparison_path = destination.resolve(
            Path(args.comparison_output).expanduser().resolve()
            if args.comparison_output is not None
            else destination.validation_comparison_path
        )
        if any(
            path.is_relative_to(baseline_dir)
            or path.is_relative_to(baseline_fields.parent.resolve())
            or path.is_relative_to(candidate_diagnostics.resolve())
            or path
            in {
                destination.checkpoint_path,
                destination.validation_metrics_path,
                destination.test_metrics_path,
                destination.config_path,
                destination.history_path,
                destination.manifest_path,
                source.checkpoint_path,
                source.validation_metrics_path,
                source.validation_comparison_path,
            }
            for path in (comparison_path, destination.validation_comparison_path)
        ):
            raise ValueError("--comparison-output must not overwrite run artifacts")
    destination.prepare()
    if destination.checkpoint_path != source.checkpoint_path:
        if destination.output_dir != source.output_dir:
            for name in ("history.csv", "split_manifest.csv"):
                source_path = source.output_dir / name
                if source_path.is_file():
                    shutil.copyfile(source_path, destination.output_dir / name)
        policy = {
            "num_beams": requested.num_beams,
            "constrain_decoding": requested.constrain_decoding,
        }
        destination.save_checkpoint({**checkpoint, **policy})
        config = source.load_config() if source.config_path.is_file() else {}
        destination.save_config({**config, **policy})
    if not args.validation_only and (
        destination.checkpoint_path != source.checkpoint_path
        or selected.get("comparison_path")
    ):
        if selected.get("comparison_path"):
            report = source.read_json(source.resolve(Path(selected["comparison_path"])))
            destination.save_validation_comparison(report)
            selected["comparison_path"] = destination.validation_comparison_path.name
        destination.save_validation_metrics(selected)
    if (
        source.processor_dir.is_dir()
        and destination.processor_dir.resolve() != source.processor_dir.resolve()
    ):
        shutil.copytree(
            source.processor_dir, destination.processor_dir, dirs_exist_ok=True
        )
    params = replace(
        requested,
        max_source_length=int(
            checkpoint.get("max_source_length", requested.max_source_length)
        ),
        max_target_length=int(
            checkpoint.get("max_target_length", requested.max_target_length)
        ),
        multi_page_mode=checkpoint.get("multi_page_mode", requested.multi_page_mode),
        spatial_mode=checkpoint.get("spatial_mode", requested.spatial_mode),
        output_dir=str(destination.output_dir),
        checkpoint_path=str(destination.checkpoint_path),
        diagnostic_dir=str(destination.diagnostics_dir)
        if destination.diagnostics_dir is not None
        else "",
    )
    pipeline = MT5TrainingPipeline(params, processor_dir=destination.processor_dir)
    timings = StageTimings(destination.output_dir / "stage_timings.csv")
    if args.validation_only:
        with timings.measure("load_validation_source"):
            validation = pipeline.load_validation_source()
        with timings.measure("preprocess"):
            records, rejected = pipeline.preprocess_step.prepare_partition(validation)
            pipeline.artifacts.save_rejections("val", rejected)
            if records.empty:
                raise ValueError("No accepted records in val")
        with timings.measure("build_loaders"):
            loader = pipeline.loader_step.create_loader(records, training=False)
        result = pipeline.evaluation_step.eval_validation(
            TrainingResult(destination.checkpoint_path, destination.history_path),
            {"val": loader},
            timings=timings,
        )
        print(result.metrics_path)
        if comparison_path is not None:
            report = compare_mt5_validation_runs(
                destination.output_dir, args.compare_validation
            )
            destination.save_validation_comparison(report)
            if comparison_path != destination.validation_comparison_path:
                destination.save_validation_comparison(report, path=comparison_path)
            metrics = destination.read_json(result.metrics_path)
            metrics["comparison_path"] = destination.validation_comparison_path.name
            destination.save_validation_metrics(metrics)
            print(comparison_path)
        return
    result = pipeline.evaluate_held_out(
        TrainingResult(destination.checkpoint_path, destination.history_path),
        timings=timings,
    )
    if args.publish_clearml:
        pipeline.publisher_step.publish(result)
    print(result.metrics_path)


def evaluate_layoutlm(args: argparse.Namespace, settings: Settings) -> None:
    """Score a saved LayoutLM model on validation or held-out test data."""
    from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
    from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
    from app.extraction.results import TrainingResult
    from app.pipelines.layoutlm.pipeline import LayoutLMTrainingPipeline

    if args.validation_only and (args.publish_clearml or args.items_v6_raw):
        raise ValueError(
            "--validation-only cannot be combined with --publish-clearml or --items-v6-raw"
        )
    if args.validation_only and args.OVERFIT:
        raise ValueError("--validation-only requires a disjoint validation split")

    source = LayoutLMArtifacts.for_checkpoint(Path(args.CHECKPOINT_PATH))
    output_dir = Path(args.OUTPUT_DIR).expanduser().resolve()
    if args.validation_only and (
        output_dir == source.output_dir
        or (output_dir / "best.pt").resolve() == source.checkpoint_path
    ):
        raise ValueError("--validation-only requires a separate output directory")
    checkpoint = source.load_checkpoint()
    LayoutLMCheckpointLoader.schema(checkpoint)
    if args.items_v6_raw:
        if not checkpoint.get("line_items_only") or not args.USE_OFFICIAL_SPLIT:
            raise ValueError(
                "Items v6 requires an item checkpoint and --use-official-split"
            )
        if (
            args.calibrate_validation
            or args.OVERFIT
            or (args.publish_clearml and not args.skip_test_on_validation_reject)
        ):
            raise ValueError(
                "Items v6 requires a saved model without calibration or overfit. Publication requires the validation guard."
            )
        source.require_file(source.manifest_path)
        source.require_directory(source.processor_dir)
        if Path(args.OUTPUT_DIR).resolve() == source.output_dir:
            raise ValueError("Items v6 requires a separate output directory")
    if args.LINE_ITEMS_ONLY and not checkpoint.get("line_items_only", False):
        raise ValueError("--line-items-only requires a line-item checkpoint")
    if (
        getattr(args, "explicit_max_length_tokens", False)
        and args.MAX_LENGTH_TOKENS != checkpoint["max_length"]
    ):
        raise ValueError("--max-length-tokens must match the checkpoint")
    config = checkpoint.get("model_config", {})
    confidence = (
        args.MIN_SELECTION_CONFIDENCE
        if getattr(args, "explicit_min_selection_confidence", False)
        else checkpoint.get(
            "min_selection_confidence",
            config.get(
                "min_selection_confidence", settings.LAYOUTLM.MIN_SELECTION_CONFIDENCE
            ),
        )
    )
    bias = (
        args.O_BIAS
        if args.O_BIAS is not None
        else checkpoint.get("o_bias", config.get("o_bias"))
    )
    params = replace(
        layoutlm_params(args),
        initial_checkpoint=str(source.checkpoint_path),
        checkpoint_path=str(Path(args.OUTPUT_DIR) / "best.pt"),
        max_length_tokens=checkpoint["max_length"],
        line_items_only=checkpoint.get("line_items_only", args.LINE_ITEMS_ONLY),
        o_bias=tuple(bias) if bias is not None else None,
        min_selection_confidence=confidence,
    )
    pipeline = LayoutLMTrainingPipeline(params)
    if args.publish_clearml:
        source_history = source.history_path
        source.require_file(source_history)
    settings_override = {
        "o_bias": list(bias) if bias is not None else None,
        "min_selection_confidence": confidence,
    }
    checkpoint.update(settings_override)
    if "model_config" in checkpoint:
        checkpoint["model_config"].update(settings_override)
    timings = StageTimings(Path(args.OUTPUT_DIR).expanduser() / "stage_timings.csv")
    with timings.measure("prepare_checkpoint"):
        pipeline.artifacts.save_checkpoint(checkpoint)
        if args.publish_clearml:
            shutil.copyfile(source_history, pipeline.artifacts.history_path)
            for name in ("config.json", "split_manifest.csv"):
                shutil.copyfile(
                    source.output_dir / name, pipeline.artifacts.output_dir / name
                )
            shutil.copytree(
                source.processor_dir,
                pipeline.artifacts.processor_dir,
                dirs_exist_ok=True,
            )
    if args.validation_only:
        with timings.measure("load_validation_source"):
            validation = pipeline.load_validation_source()
        with timings.measure("preprocess"):
            records, rejected = pipeline.preprocess_step.prepare_partition(validation)
            pipeline.artifacts.save_rejections("val", rejected)
            if records.empty:
                raise ValueError("No accepted pages in val")
        with timings.measure("build_loaders"):
            loader = pipeline.loader_step.create_loader(records, training=False)
        result = pipeline.evaluation_step.eval_validation(
            TrainingResult(
                pipeline.artifacts.checkpoint_path, pipeline.artifacts.history_path
            ),
            {"val": loader},
            timings=timings,
        )
        print(result.metrics_path)
        return
    with timings.measure("load_source"):
        frame = pipeline.load_source()
    with timings.measure("split"):
        split = pipeline.split_documents(frame, params.random_seed)
    with timings.measure("preprocess"):
        prepared = pipeline.preprocess_step.run(split)
    with timings.measure("build_loaders"):
        if args.items_v6_raw:
            loaders = {
                name: pipeline.loader_step.create_loader(
                    getattr(prepared.records, name), training=False
                )
                for name in ("val", "test")
            }
        else:
            loaders = pipeline.loader_step.build(prepared)
    if args.items_v6_raw:
        from app.pipelines.layoutlm.items_v6 import ItemsV6Validation

        with timings.measure("items_v6_validation"):
            reports = ItemsV6Validation(
                args.items_v6_raw,
                source.manifest_path,
                pipeline.artifacts.output_dir / "validation",
            ).run(pipeline.evaluation_step, loaders["val"])
        if (
            args.skip_test_on_validation_reject
            and reports["trial"]["selection_status"] != "approved"
        ):
            print(pipeline.artifacts.output_dir / "validation" / "trial.json")
            return
    result = pipeline.evaluation_step.eval(
        TrainingResult(
            pipeline.artifacts.checkpoint_path, pipeline.artifacts.history_path
        ),
        loaders,
        timings=timings,
    )
    if args.publish_clearml:
        pipeline.publisher_step.publish(result)
    print(result.metrics_path)


def evaluate_validation_inputs(args: argparse.Namespace, settings: Settings) -> None:
    """Check a frozen validation word export against the dataset OCR."""
    from app.extraction.layoutlm.validation_inputs import ValidationInputAudit

    if not ValidationInputAudit().run(
        manifest=args.manifest,
        raw_parquet=args.raw_parquet,
        words=args.words,
        epoch=args.epoch,
        output=args.output,
    ):
        raise SystemExit(f"Validation inputs differ. See {args.output}")


def evaluate_validation_replay(args: argparse.Namespace, settings: Settings) -> None:
    """Replay the selected policy on a frozen validation export."""
    from app.extraction.layoutlm.validation_replay import ValidationReplayCommand

    ValidationReplayCommand().execute(args, args.replay_parser)


def run_clearml_pipeline(args: argparse.Namespace, settings: Settings) -> None:
    """Run the selected ClearML pipeline with serialized model settings.

    Args:
        args: Model and orchestration CLI options.
        settings: Loaded application settings; model values are already resolved.
    """
    from app.aggregates.pipeline import ClearMLPipelineParams
    from app.pipelines.clearml.pipeline import (
        BertClearMLPipeline,
        LayoutLMClearMLPipeline,
        MT5ClearMLPipeline,
    )

    execution = ClearMLPipelineParams(
        project=args.PROJECT, execution=args.EXECUTION, queue=args.QUEUE
    )
    factories = {
        "bert": lambda: BertClearMLPipeline(
            bert_params(args), execution, mode=args.mode
        ),
        "layoutlm": lambda: LayoutLMClearMLPipeline(layoutlm_params(args), execution),
        "mt5": lambda: MT5ClearMLPipeline(mt5_params(args), execution),
    }
    controller = factories[args.model]().run()
    print(controller.id)


def debug_bert(args: argparse.Namespace, settings: Settings) -> None:
    path = BertPytorchDebugPipeline().run(
        BertPytorchDebugParams(
            checkpoint_dir=args.CHECKPOINT_DIR,
            output_dir=args.OUTPUT_DIR,
            device=args.DEVICE,
            split=args.SPLIT,
            dataset_path=args.DATASET_PATH,
            random_seed=args.RANDOM_SEED,
        )
    )
    print(path)


def download_docile(args: argparse.Namespace, settings: Settings) -> None:
    """Download source archives without extracting or preprocessing invoices.

    Args:
        args: Download token, destination, split, and validation settings.
        settings: Application settings used as a token fallback.
    """
    downloader = DocileDatasetDownloader(
        token=args.TOKEN or settings.DOCILE.TOKEN or settings.DOCILE_TOKEN,
        dataset=DocileDataset.TEST
        if args.SPLIT == DocileSplit.TEST
        else DocileDataset.ANNOTATED_TRAINVAL,
        target_dir=args.DESTINATION_PATH,
        minimum_archive_bytes=args.MINIMUM_ARCHIVE_BYTES,
    )
    print(downloader.download().resolve())


def load_docile(args: argparse.Namespace, settings: Settings) -> None:
    """Store original DocILE records in raw Parquet without preprocessing.

    Args:
        args: Local archive directory, raw output path, and source split.
        settings: Application settings; CLI defaults have already been resolved.
    """
    path = DocileDatasetLoader(args.source_path).save(args.OUTPUT_PATH, args.SPLIT)
    print(path)


def preprocess_model(args: argparse.Namespace, settings: Settings) -> None:
    """Preprocess a raw DocILE Parquet snapshot without accessing source JSON files.

    Args:
        args: Raw Parquet path, processed output path, and preprocessing settings.
        settings: Application settings; CLI defaults have already been resolved.
    """
    if str(args.OUTPUT_PATH).startswith("clearml:"):
        raise ValueError(
            "Preprocessing output must be local; set --output-path to a local Parquet or CSV file"
        )
    if args.model == "bert":
        preprocessor = (
            ItemPreprocessor() if args.LINE_ITEMS_ONLY else BertPreprocessor()
        )
    elif args.model == "mt5":
        from app.extraction.mt5.preprocess import (
            InvoicePreprocessor as MT5Preprocessor,
        )

        preprocessor = MT5Preprocessor(
            fields=FIELD_TO_ENTITY, min_coverage=args.MIN_WORD_COVERAGE
        )
    else:
        schema = InvoiceLabelSchema(
            ITEM_FIELD_TO_ENTITY if args.LINE_ITEMS_ONLY else FIELD_TO_ENTITY
        )
        if args.CLASSIFIER_MODE == ClassifierMode.GROUPED:
            schema = grouped_training_schema(schema)
        preprocessor = LayoutLMPreprocessor(
            fields=schema.field_to_entity,
            min_coverage=args.MIN_WORD_COVERAGE,
            classifier_mode=args.CLASSIFIER_MODE,
            grouped_schema_version=schema.grouped_schema_version,
            injected_auxiliary_fields=schema.injected_auxiliary_fields,
        )
    output = Path(args.OUTPUT_PATH).expanduser().resolve()
    pipeline = InvoicePreprocess(
        source=DocileSource(
            dataset_path=args.source_path,
            use_snapped_boxes=args.USE_SNAPPED_BOXES,
            corrections_path=args.CORRECTIONS_PATH or None,
        ),
        output_path=Path(args.OUTPUT_PATH),
        model_step=ModelPreparation(
            args.model,
            preprocessor,
            output.with_name(f"{output.stem}_rejected.csv"),
            recover_partial_train=getattr(args, "recover_partial_train", False),
            reading_order="xy-cut-v2"
            if (
                args.use_xy_cut
                if args.use_xy_cut is not None
                else (True if args.model == "mt5" else not args.LINE_ITEMS_ONLY)
            )
            else "no-xy-cut",
        ),
        use_xy_cut=args.use_xy_cut
        if args.use_xy_cut is not None
        else (True if args.model == "mt5" else not args.LINE_ITEMS_ONLY),
    )
    timings = StageTimings(output.with_name(f"{output.stem}_stage_timings.csv"))
    with timings.measure("preprocess"):
        path = pipeline.run()
    print(path)


def upload_clearml_dataset(args: argparse.Namespace, settings: Settings) -> None:
    """Upload existing raw data, processed data, or cached images.

    Args:
        args: Dataset kind, local paths, parent ID, and ClearML storage settings.
        settings: Application settings; CLI defaults have already been resolved.
    """
    from app.datasets.clearml import (
        DocileImagesDatasetUpload,
        PreprocessedDocileDatasetUpload,
        RawDocileDatasetUpload,
    )

    options = {
        "project": args.project,
        "name": args.name,
        "output_uri": args.output_uri,
    }
    if args.dataset == "docile":
        upload = RawDocileDatasetUpload(dataset_path=Path(args.dataset_path), **options)
    elif args.dataset == "docile-preprocessed":
        upload = PreprocessedDocileDatasetUpload(
            dataset_path=Path(args.dataset_path), parent_id=args.parent_id, **options
        )
    else:
        upload = DocileImagesDatasetUpload(
            parent_id=args.parent_id, images_path=Path(args.images_path), **options
        )
    print(upload.run())


def download_clearml_dataset(args: argparse.Namespace, settings: Settings) -> None:
    """Download a dataset version and its parents into a local directory.

    Args:
        args: Exact dataset ID and local destination directory.
        settings: Application settings; CLI defaults have already been resolved.
    """
    from app.datasets.clearml import ClearMLDatasetDownload

    print(ClearMLDatasetDownload(args.dataset_id, Path(args.destination_path)).run())


LAYOUTLM_BODY_MODEL = "layoutlmv3-body-best"
LAYOUTLM_ITEMS_MODEL = "layoutlmv3-items-best"


def download_layoutlm_bundle(args: argparse.Namespace, settings: Settings) -> None:
    """Download a missing published bundle into the inference model cache.

    Args:
        args: Model role, either body or items, and optional model name.
        settings: Inference model names, ClearML project, and local cache root.
    """
    from app.extraction.layoutlm.inference import ClearMLModelCache

    config = settings.INFERENCE
    if args.model_name:
        name = args.model_name
    elif args.role == "body":
        name = config.BODY_MODEL_NAME or LAYOUTLM_BODY_MODEL
    else:
        name = config.ITEMS_MODEL_NAME or config.MODEL_NAME
    cache = ClearMLModelCache(
        Path(config.MODELS_CACHE_DIR).expanduser(), config.PROJECT
    )
    with cache.resolve(name) as bundle:
        print(bundle)


def download_mt5_model(args: argparse.Namespace, settings: Settings) -> None:
    """Download the published mT5 model into the inference cache.

    Args:
        args: Optional model name override.
        settings: Inference model cache and ClearML project settings.
    """
    from app.extraction.layoutlm.inference import ClearMLModelCache

    config = settings.INFERENCE
    name = getattr(args, "model_name", None) or config.MT5_MODEL_NAME or "mt5-body-best"
    cache = ClearMLModelCache(
        Path(config.MODELS_CACHE_DIR).expanduser(), config.PROJECT
    )
    with cache.resolve(name) as bundle:
        print(bundle)


_OCR_PROFILE_FIELDS = frozenset(
    {
        "USE_TEXTLINE_ORIENTATION",
        "ENABLE_HPI",
        "DET_MODEL_NAME",
        "REC_MODEL_NAME",
    }
)

_OCR_PROFILE_DPI = {
    OcrProfile.DEFAULT: 300,
    OcrProfile.SERVER_FAST: 300,
    OcrProfile.MOBILE_FAST: 200,
}

_OCR_PROFILE_VALUES: dict[OcrProfile, dict[str, object]] = {
    OcrProfile.DEFAULT: {
        "USE_TEXTLINE_ORIENTATION": True,
        "ENABLE_HPI": False,
        "DET_MODEL_NAME": "",
        "REC_MODEL_NAME": "",
    },
    OcrProfile.SERVER_FAST: {
        "USE_TEXTLINE_ORIENTATION": False,
        "ENABLE_HPI": True,
        "DET_MODEL_NAME": "",
        "REC_MODEL_NAME": "",
    },
    OcrProfile.MOBILE_FAST: {
        "USE_TEXTLINE_ORIENTATION": False,
        "ENABLE_HPI": True,
        "DET_MODEL_NAME": "PP-OCRv5_mobile_det",
        "REC_MODEL_NAME": "PP-OCRv5_mobile_rec",
    },
}


def _resolve_paddleocr_config(
    settings: Settings,
    *,
    profile: OcrProfile,
    overrides: dict[str, object],
    device: LayoutLMDevice | None,
    ocr_device: LayoutLMDevice | None,
    explicit_profile: bool = False,
) -> PaddleOCRConfig:
    """Resolve OCR settings from profile defaults and explicit overrides."""
    process_fields = PaddleOCRConfig(_env_file=None).model_fields_set
    values = {
        key: value
        for key, value in settings.PADDLEOCR.model_dump().items()
        if key not in _OCR_PROFILE_FIELDS
    }
    for key in _OCR_PROFILE_FIELDS:
        keep_settings = not explicit_profile and (
            profile == OcrProfile.DEFAULT or key in process_fields
        )
        values[key] = (
            getattr(settings.PADDLEOCR, key)
            if keep_settings
            else _OCR_PROFILE_VALUES[profile][key]
        )
    values["PROFILE"] = profile
    values.update({key: value for key, value in overrides.items() if value is not None})
    if ocr_device is not None:
        values["DEVICE"] = ocr_device
    elif settings.PADDLEOCR.DEVICE == LayoutLMDevice.AUTO and device is not None:
        values["DEVICE"] = device
    return PaddleOCRConfig(_env_file=None, **values)


def _resolve_render_dpi(
    settings: Settings,
    profile: OcrProfile,
    render_dpi: int | None,
    *,
    explicit_profile: bool = False,
) -> int:
    """Choose an explicit render DPI, a profile default, or settings."""
    if render_dpi is not None:
        return render_dpi
    if explicit_profile:
        return _OCR_PROFILE_DPI[profile]
    if profile != OcrProfile.DEFAULT:
        process_fields = InferenceConfig(_env_file=None).model_fields_set
        if "RENDER_DPI" not in process_fields:
            return _OCR_PROFILE_DPI[profile]
    return settings.INFERENCE.RENDER_DPI


def download_paddleocr_models(args: argparse.Namespace, settings: Settings) -> None:
    """Download the configured PaddleOCR and PaddleX model weights."""
    from app.detection.paddleocr import PaddleOCRDetector, PdfPageCache

    explicit_profile = args.ocr_profile is not None
    profile = args.ocr_profile or settings.PADDLEOCR.PROFILE
    ocr = _resolve_paddleocr_config(
        settings,
        profile=profile,
        overrides={
            "LANG": args.ocr_lang,
            "DET_MODEL_NAME": args.ocr_det_model_name,
            "REC_MODEL_NAME": args.ocr_rec_model_name,
            "USE_TEXTLINE_ORIENTATION": args.ocr_textline_orientation,
            "ENABLE_HPI": args.ocr_enable_hpi,
        },
        device=args.device,
        ocr_device=args.ocr_device,
        explicit_profile=explicit_profile,
    )
    cache = PdfPageCache(Path(settings.INFERENCE.CACHE_DIR).expanduser())
    PaddleOCRDetector(ocr, cache).download_models()


def stage_pdfs(args: argparse.Namespace, settings: Settings) -> None:
    """Stage PDFs for one split from a local DocILE bundle."""
    from app.datasets.docile.staging import stage_docile_split_pdfs

    staged = stage_docile_split_pdfs(
        args.bundle_dir.expanduser(),
        args.split,
        args.output_dir.expanduser(),
        random_seed=args.random_seed,
        use_official_split=args.use_official_split,
    )
    print(staged)


def download_clearml_model(args: argparse.Namespace, settings: Settings) -> None:
    """Save a published model and its companion artifacts in a local directory."""
    from clearml import Model, Task

    if args.model_id:
        model = Model(model_id=args.model_id)
    else:
        models = Model.query_models(
            project_name=args.project,
            model_name=args.name,
            only_published=True,
            max_results=1,
        )
        if not models:
            raise ValueError(
                f"No published model named {args.name!r} in {args.project!r}"
            )
        model = models[0]
    task = Task.get_task(task_id=model.task)
    destination = args.destination_path
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(model.get_local_copy(raise_on_error=True))
    processor = Path(task.artifacts["processor"].get_local_copy(raise_on_error=True))
    shutil.copyfile(checkpoint, destination / "best.pt")
    shutil.copytree(processor, destination / "processor")
    manifest = task.artifacts.get("split_manifest.csv")
    if manifest is not None:
        shutil.copyfile(
            manifest.get_local_copy(raise_on_error=True),
            destination / "split_manifest.csv",
        )
    (destination / "model-id").write_text(f"{model.id}\n")


def predict_layoutlm(args: argparse.Namespace, settings: Settings) -> None:
    """Extract invoice fields, with optional warm multi-PDF benchmarking."""
    import sys
    from contextlib import redirect_stdout

    from app.config import InferenceConfig
    from app.extraction.layoutlm.benchmark import JsonlBenchmarkObserver
    from app.extraction.layoutlm.inference import LayoutLMInferenceService

    pdf_dir = args.pdf_dir.expanduser() if args.pdf_dir else None
    pdfs = [path.expanduser() for path in (args.pdf or [])]
    if pdf_dir is not None:
        if not pdf_dir.is_dir():
            raise ValueError(f"PDF directory not found: {pdf_dir}")
        discovered = sorted(pdf_dir.glob("*.pdf"))
        if not discovered:
            raise ValueError(f"No PDF files found in directory: {pdf_dir}")
        pdfs.extend(discovered)
    if not pdfs:
        raise ValueError("Provide at least one PDF with --pdf or --pdf-dir")
    batch = pdf_dir is not None or len(pdfs) > 1
    checkpoint_dir = args.checkpoint_dir.expanduser() if args.checkpoint_dir else None
    raw = args.docile_raw.expanduser() if args.docile_raw else None
    trace = args.trace_output.expanduser() if args.trace_output else None
    output = args.output.expanduser() if args.output else None
    output_dir = args.output_dir.expanduser() if args.output_dir else None
    trace_dir = args.trace_dir.expanduser() if args.trace_dir else None
    benchmark = args.benchmark_output.expanduser() if args.benchmark_output else None
    cache = args.cache_dir.expanduser()
    models_cache = args.models_cache_dir.expanduser()
    if batch:
        if output_dir is None:
            raise ValueError("--output-dir is required when predicting multiple PDFs")
        if output is not None or trace is not None:
            raise ValueError(
                "--output and --trace-output cannot be used with multiple PDFs"
            )
    elif output_dir is not None or trace_dir is not None:
        raise ValueError("--output-dir and --trace-dir require multiple PDFs")
    inputs = [*pdfs, cache, models_cache]
    if pdf_dir is not None:
        inputs.append(pdf_dir)
    inputs.extend(path for path in (checkpoint_dir, raw) if path is not None)
    outputs = [
        path
        for path in (output, trace, output_dir, trace_dir, benchmark)
        if path is not None
    ]
    for index, first in enumerate(outputs):
        for second in outputs[index + 1 :]:
            if _prediction_paths_conflict(first, second):
                raise ValueError(
                    "Prediction output, trace, and benchmark paths must be different files"
                )
    for path in (output, trace, output_dir, trace_dir, benchmark):
        if path is None:
            continue
        if any(_prediction_paths_conflict(path, source) for source in inputs):
            raise ValueError(
                f"Prediction output conflicts with an input or cache: {path}"
            )
    for path in (output, trace, benchmark):
        if path is not None and path.is_dir():
            raise IsADirectoryError(path)
    if trace is not None and (trace.exists() or trace.is_symlink()):
        raise FileExistsError(f"Trace output already exists: {trace}")
    if benchmark is not None and (benchmark.exists() or benchmark.is_symlink()):
        raise FileExistsError(f"Benchmark output already exists: {benchmark}")

    explicit_profile = args.ocr_profile is not None
    profile = args.ocr_profile or settings.PADDLEOCR.PROFILE
    render_dpi = _resolve_render_dpi(
        settings,
        profile,
        args.render_dpi,
        explicit_profile=explicit_profile,
    )
    inference = InferenceConfig.model_validate(
        {
            **settings.INFERENCE.model_dump(),
            "MODEL_NAME": args.model_name,
            "BODY_MODEL_NAME": args.body_model_name
            or (LAYOUTLM_BODY_MODEL if args.full_invoice else ""),
            "ITEMS_MODEL_NAME": args.items_model_name
            or (LAYOUTLM_ITEMS_MODEL if args.full_invoice else ""),
            "PROJECT": args.project,
            "MODELS_CACHE_DIR": str(models_cache),
            "CACHE_DIR": str(cache),
            "RENDER_DPI": render_dpi,
            "PDF_TEXT_MODE": args.pdf_text_mode,
            "DIGITAL_RENDER_DPI": args.digital_render_dpi,
            "DIGITAL_MIN_WORDS": args.digital_min_words,
            "BATCH_SIZE": args.batch_size,
            "DEVICE": args.device,
            "CACHE_IMAGES": args.cache_images,
            "WARMUP_OCR": args.warmup_ocr,
            "USE_FP16": args.fp16,
        }
    )
    ocr = _resolve_paddleocr_config(
        settings,
        profile=profile,
        overrides={
            "LANG": args.ocr_lang,
            "MIN_CONFIDENCE": args.ocr_min_confidence,
            "USE_TEXTLINE_ORIENTATION": args.ocr_textline_orientation,
            "DET_MODEL_NAME": args.ocr_det_model_name,
            "REC_MODEL_NAME": args.ocr_rec_model_name,
            "ENABLE_HPI": args.ocr_enable_hpi,
            "REC_BATCH_SIZE": args.ocr_rec_batch_size,
            "DET_LIMIT_SIDE_LEN": args.ocr_det_limit_side_len,
            "PRECISION": args.ocr_precision,
        },
        device=args.device,
        ocr_device=args.ocr_device,
        explicit_profile=explicit_profile,
    )
    observer = JsonlBenchmarkObserver(benchmark) if benchmark is not None else None
    try:
        active_settings = settings.model_copy(
            update={"INFERENCE": inference, "PADDLEOCR": ocr}
        )
        with redirect_stdout(sys.stderr):
            if observer is not None:
                service = LayoutLMInferenceService.from_settings(
                    active_settings,
                    checkpoint_dir=checkpoint_dir,
                    docile_raw=raw,
                    refresh_model=args.refresh_model,
                    refresh_ocr=args.refresh_ocr,
                    observer=observer,
                )
            else:
                service = LayoutLMInferenceService.from_settings(
                    active_settings,
                    checkpoint_dir=checkpoint_dir,
                    docile_raw=raw,
                    refresh_model=args.refresh_model,
                    refresh_ocr=args.refresh_ocr,
                )
            if batch:
                assert output_dir is not None
                for pdf in pdfs:
                    document_id = pdf.stem
                    trace_path = (
                        trace_dir / f"{document_id}.trace.json"
                        if trace_dir is not None
                        else None
                    )
                    result = service.predict_pdf(pdf, trace_output=trace_path)
                    _write_prediction(
                        output_dir / f"{document_id}.json",
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    )
            else:
                result = service.predict_pdf(pdfs[0], trace_output=trace)
    finally:
        if observer is not None:
            observer.close()
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        if not batch:
            print(report, end="")
        return
    _write_prediction(output, report)


def predict_mt5(args: argparse.Namespace, settings: Settings) -> None:
    """Extract mT5 invoice body fields, with optional warm multi-PDF benchmarking."""
    import sys
    from contextlib import redirect_stdout

    from app.config import InferenceConfig
    from app.extraction.layoutlm.benchmark import JsonlBenchmarkObserver
    from app.extraction.mt5.inference import MT5InferenceService

    pdf_dir = args.pdf_dir.expanduser() if args.pdf_dir else None
    pdfs = [path.expanduser() for path in (args.pdf or [])]
    if pdf_dir is not None:
        if not pdf_dir.is_dir():
            raise ValueError(f"PDF directory not found: {pdf_dir}")
        discovered = sorted(pdf_dir.glob("*.pdf"))
        if not discovered:
            raise ValueError(f"No PDF files found in directory: {pdf_dir}")
        pdfs.extend(discovered)
    if not pdfs:
        raise ValueError("Provide at least one PDF with --pdf or --pdf-dir")
    batch = pdf_dir is not None or len(pdfs) > 1
    checkpoint_dir = args.checkpoint_dir.expanduser() if args.checkpoint_dir else None
    raw = args.docile_raw.expanduser() if args.docile_raw else None
    trace = args.trace_output.expanduser() if args.trace_output else None
    output = args.output.expanduser() if args.output else None
    output_dir = args.output_dir.expanduser() if args.output_dir else None
    trace_dir = args.trace_dir.expanduser() if args.trace_dir else None
    benchmark = args.benchmark_output.expanduser() if args.benchmark_output else None
    cache = args.cache_dir.expanduser()
    models_cache = args.models_cache_dir.expanduser()
    if batch:
        if output_dir is None:
            raise ValueError("--output-dir is required when predicting multiple PDFs")
        if output is not None or trace is not None:
            raise ValueError(
                "--output and --trace-output cannot be used with multiple PDFs"
            )
    elif output_dir is not None or trace_dir is not None:
        raise ValueError("--output-dir and --trace-dir require multiple PDFs")
    inputs = [*pdfs, cache, models_cache]
    if pdf_dir is not None:
        inputs.append(pdf_dir)
    inputs.extend(path for path in (checkpoint_dir, raw) if path is not None)
    outputs = [
        path
        for path in (output, trace, output_dir, trace_dir, benchmark)
        if path is not None
    ]
    for index, first in enumerate(outputs):
        for second in outputs[index + 1 :]:
            if _prediction_paths_conflict(first, second):
                raise ValueError(
                    "Prediction output, trace, and benchmark paths must be different files"
                )
    for path in (output, trace, output_dir, trace_dir, benchmark):
        if path is None:
            continue
        if any(_prediction_paths_conflict(path, source) for source in inputs):
            raise ValueError(
                f"Prediction output conflicts with an input or cache: {path}"
            )
    for path in (output, trace, benchmark):
        if path is not None and path.is_dir():
            raise IsADirectoryError(path)
    if trace is not None and (trace.exists() or trace.is_symlink()):
        raise FileExistsError(f"Trace output already exists: {trace}")
    if benchmark is not None and (benchmark.exists() or benchmark.is_symlink()):
        raise FileExistsError(f"Benchmark output already exists: {benchmark}")

    explicit_profile = args.ocr_profile is not None
    profile = args.ocr_profile or settings.PADDLEOCR.PROFILE
    render_dpi = _resolve_render_dpi(
        settings,
        profile,
        args.render_dpi,
        explicit_profile=explicit_profile,
    )
    inference = InferenceConfig.model_validate(
        {
            **settings.INFERENCE.model_dump(),
            "MT5_MODEL_NAME": args.model_name,
            "PROJECT": args.project,
            "MODELS_CACHE_DIR": str(models_cache),
            "CACHE_DIR": str(cache),
            "RENDER_DPI": render_dpi,
            "PDF_TEXT_MODE": args.pdf_text_mode,
            "DIGITAL_RENDER_DPI": args.digital_render_dpi,
            "DIGITAL_MIN_WORDS": args.digital_min_words,
            "BATCH_SIZE": args.batch_size,
            "DEVICE": args.device,
            "CACHE_IMAGES": args.cache_images,
            "WARMUP_OCR": args.warmup_ocr,
        }
    )
    ocr = _resolve_paddleocr_config(
        settings,
        profile=profile,
        overrides={
            "LANG": args.ocr_lang,
            "MIN_CONFIDENCE": args.ocr_min_confidence,
            "USE_TEXTLINE_ORIENTATION": args.ocr_textline_orientation,
            "DET_MODEL_NAME": args.ocr_det_model_name,
            "REC_MODEL_NAME": args.ocr_rec_model_name,
            "ENABLE_HPI": args.ocr_enable_hpi,
            "REC_BATCH_SIZE": args.ocr_rec_batch_size,
            "DET_LIMIT_SIDE_LEN": args.ocr_det_limit_side_len,
            "PRECISION": args.ocr_precision,
        },
        device=args.device,
        ocr_device=args.ocr_device,
        explicit_profile=explicit_profile,
    )
    observer = JsonlBenchmarkObserver(benchmark) if benchmark is not None else None
    try:
        active_settings = settings.model_copy(
            update={"INFERENCE": inference, "PADDLEOCR": ocr}
        )
        with redirect_stdout(sys.stderr):
            if observer is not None:
                service = MT5InferenceService.from_settings(
                    active_settings,
                    checkpoint_dir=checkpoint_dir,
                    docile_raw=raw,
                    refresh_model=args.refresh_model,
                    refresh_ocr=args.refresh_ocr,
                    num_beams=args.num_beams,
                    constrain_decoding=args.constrain_decoding,
                    observer=observer,
                )
            else:
                service = MT5InferenceService.from_settings(
                    active_settings,
                    checkpoint_dir=checkpoint_dir,
                    docile_raw=raw,
                    refresh_model=args.refresh_model,
                    refresh_ocr=args.refresh_ocr,
                    num_beams=args.num_beams,
                    constrain_decoding=args.constrain_decoding,
                )
            if batch:
                assert output_dir is not None
                for pdf in pdfs:
                    document_id = pdf.stem
                    trace_path = (
                        trace_dir / f"{document_id}.trace.json"
                        if trace_dir is not None
                        else None
                    )
                    result = service.predict_pdf(pdf, trace_output=trace_path)
                    _write_prediction(
                        output_dir / f"{document_id}.json",
                        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    )
            else:
                result = service.predict_pdf(pdfs[0], trace_output=trace)
    finally:
        if observer is not None:
            observer.close()
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        if not batch:
            print(report, end="")
        return
    _write_prediction(output, report)


def _write_prediction(path: Path, report: str) -> None:
    """Write complete JSON text atomically to one destination."""
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(report)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _prediction_paths_conflict(path: Path, other: Path) -> bool:
    """Detect aliases and paths that need the same file to be a directory."""
    resolved_path, resolved_other = path.resolve(), other.resolve()
    return (
        resolved_path.is_relative_to(resolved_other)
        or resolved_other.is_relative_to(resolved_path)
        or (path.exists() and other.exists() and path.samefile(other))
    )


def cache_docile_images(args: argparse.Namespace, settings: Settings) -> None:
    from app.datasets.docile.images import DocileImageCache

    if str(args.images_path).startswith("clearml:"):
        raise ValueError(
            "Image cache output must be local; set --images-path to a local directory"
        )
    path = DocileImageCache(
        dataset_path=args.dataset_path,
        images_path=Path(args.images_path),
    ).run()
    print(path)


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """Build the CLI with defaults from the active settings."""
    parser = argparse.ArgumentParser(prog="python -m commands.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Run model prediction")
    predict_models = predict.add_subparsers(dest="model", required=True)
    layoutlm = predict_models.add_parser(
        "layoutlm", help="Extract invoice fields and line items from a PDF"
    )
    inference = settings.INFERENCE
    layoutlm.add_argument("--pdf", type=Path, action="append")
    layoutlm.add_argument("--pdf-dir", type=Path)
    layoutlm.add_argument("--model-name", default=inference.MODEL_NAME)
    layoutlm.add_argument(
        "--full-invoice",
        action="store_true",
        help="Load both published models before prediction",
    )
    layoutlm.add_argument("--body-model-name", default=inference.BODY_MODEL_NAME)
    layoutlm.add_argument("--items-model-name", default=inference.ITEMS_MODEL_NAME)
    layoutlm.add_argument("--checkpoint-dir", type=Path)
    layoutlm.add_argument("--project", default=inference.PROJECT)
    layoutlm.add_argument(
        "--models-cache-dir", type=Path, default=inference.MODELS_CACHE_DIR
    )
    layoutlm.add_argument("--cache-dir", type=Path, default=inference.CACHE_DIR)
    layoutlm.add_argument("--refresh-model", action="store_true")
    layoutlm.add_argument("--refresh-ocr", action="store_true")
    layoutlm.add_argument(
        "--ocr-profile",
        type=OcrProfile,
        choices=list(OcrProfile),
        default=None,
    )
    layoutlm.add_argument("--render-dpi", type=int, default=None)
    layoutlm.add_argument(
        "--pdf-text-mode",
        type=PdfTextMode,
        choices=list(PdfTextMode),
        default=inference.PDF_TEXT_MODE,
    )
    layoutlm.add_argument(
        "--digital-render-dpi",
        type=int,
        default=inference.DIGITAL_RENDER_DPI,
    )
    layoutlm.add_argument(
        "--digital-min-words",
        type=int,
        default=inference.DIGITAL_MIN_WORDS,
    )
    layoutlm.add_argument(
        "--cache-images",
        action=argparse.BooleanOptionalAction,
        default=inference.CACHE_IMAGES,
    )
    layoutlm.add_argument(
        "--warmup-ocr",
        action=argparse.BooleanOptionalAction,
        default=inference.WARMUP_OCR,
    )
    layoutlm.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=inference.USE_FP16,
    )
    layoutlm.add_argument("--ocr-lang", default=settings.PADDLEOCR.LANG)
    layoutlm.add_argument(
        "--ocr-min-confidence", type=float, default=settings.PADDLEOCR.MIN_CONFIDENCE
    )
    layoutlm.add_argument(
        "--ocr-device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=None,
    )
    layoutlm.add_argument(
        "--ocr-textline-orientation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    layoutlm.add_argument("--ocr-det-model-name", default=None)
    layoutlm.add_argument("--ocr-rec-model-name", default=None)
    layoutlm.add_argument(
        "--ocr-enable-hpi",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    layoutlm.add_argument(
        "--ocr-rec-batch-size",
        type=int,
        default=settings.PADDLEOCR.REC_BATCH_SIZE,
    )
    layoutlm.add_argument(
        "--ocr-det-limit-side-len",
        type=int,
        default=settings.PADDLEOCR.DET_LIMIT_SIDE_LEN,
    )
    layoutlm.add_argument(
        "--ocr-precision",
        choices=("fp16", "fp32"),
        default=settings.PADDLEOCR.PRECISION,
    )
    layoutlm.add_argument(
        "--docile-raw", type=Path, help="Use OCR from a local DocILE bundle"
    )
    layoutlm.add_argument("--batch-size", type=int, default=inference.BATCH_SIZE)
    layoutlm.add_argument(
        "--device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=inference.DEVICE,
    )
    layoutlm.add_argument(
        "--output", type=Path, help="Save JSON instead of printing it"
    )
    layoutlm.add_argument(
        "--output-dir", type=Path, help="Write one JSON file per batch invoice"
    )
    layoutlm.add_argument(
        "--trace-output", type=Path, help="Save diagnostics to a new JSON file"
    )
    layoutlm.add_argument(
        "--trace-dir", type=Path, help="Write one trace file per batch invoice"
    )
    layoutlm.add_argument(
        "--benchmark-output",
        type=Path,
        help="Write startup, invoice, and summary JSONL benchmark records",
    )
    layoutlm.set_defaults(handler=predict_layoutlm)
    mt5_predict = predict_models.add_parser(
        "mt5", help="Extract invoice body fields with mT5 from a PDF"
    )
    mt5_predict.add_argument("--pdf", type=Path, action="append")
    mt5_predict.add_argument("--pdf-dir", type=Path)
    mt5_predict.add_argument("--model-name", default=inference.MT5_MODEL_NAME)
    mt5_predict.add_argument("--checkpoint-dir", type=Path)
    mt5_predict.add_argument("--project", default=inference.PROJECT)
    mt5_predict.add_argument(
        "--models-cache-dir", type=Path, default=inference.MODELS_CACHE_DIR
    )
    mt5_predict.add_argument("--cache-dir", type=Path, default=inference.CACHE_DIR)
    mt5_predict.add_argument("--refresh-model", action="store_true")
    mt5_predict.add_argument("--refresh-ocr", action="store_true")
    mt5_predict.add_argument(
        "--ocr-profile",
        type=OcrProfile,
        choices=list(OcrProfile),
        default=None,
    )
    mt5_predict.add_argument("--render-dpi", type=int, default=None)
    mt5_predict.add_argument(
        "--pdf-text-mode",
        type=PdfTextMode,
        choices=list(PdfTextMode),
        default=inference.PDF_TEXT_MODE,
    )
    mt5_predict.add_argument(
        "--digital-render-dpi",
        type=int,
        default=inference.DIGITAL_RENDER_DPI,
    )
    mt5_predict.add_argument(
        "--digital-min-words",
        type=int,
        default=inference.DIGITAL_MIN_WORDS,
    )
    mt5_predict.add_argument(
        "--cache-images",
        action=argparse.BooleanOptionalAction,
        default=inference.CACHE_IMAGES,
    )
    mt5_predict.add_argument(
        "--warmup-ocr",
        action=argparse.BooleanOptionalAction,
        default=inference.WARMUP_OCR,
    )
    mt5_predict.add_argument("--num-beams", type=int, default=settings.MT5.NUM_BEAMS)
    mt5_predict.add_argument(
        "--constrain-decoding",
        action=argparse.BooleanOptionalAction,
        default=settings.MT5.CONSTRAIN_DECODING,
    )
    mt5_predict.add_argument("--ocr-lang", default=settings.PADDLEOCR.LANG)
    mt5_predict.add_argument(
        "--ocr-min-confidence", type=float, default=settings.PADDLEOCR.MIN_CONFIDENCE
    )
    mt5_predict.add_argument(
        "--ocr-device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=None,
    )
    mt5_predict.add_argument(
        "--ocr-textline-orientation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    mt5_predict.add_argument("--ocr-det-model-name", default=None)
    mt5_predict.add_argument("--ocr-rec-model-name", default=None)
    mt5_predict.add_argument(
        "--ocr-enable-hpi",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    mt5_predict.add_argument(
        "--ocr-rec-batch-size",
        type=int,
        default=settings.PADDLEOCR.REC_BATCH_SIZE,
    )
    mt5_predict.add_argument(
        "--ocr-det-limit-side-len",
        type=int,
        default=settings.PADDLEOCR.DET_LIMIT_SIDE_LEN,
    )
    mt5_predict.add_argument(
        "--ocr-precision",
        choices=("fp16", "fp32"),
        default=settings.PADDLEOCR.PRECISION,
    )
    mt5_predict.add_argument(
        "--docile-raw", type=Path, help="Use OCR from a local DocILE bundle"
    )
    mt5_predict.add_argument("--batch-size", type=int, default=inference.BATCH_SIZE)
    mt5_predict.add_argument(
        "--device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=inference.DEVICE,
    )
    mt5_predict.add_argument(
        "--output", type=Path, help="Save JSON instead of printing it"
    )
    mt5_predict.add_argument(
        "--output-dir", type=Path, help="Write one JSON file per batch invoice"
    )
    mt5_predict.add_argument(
        "--trace-output", type=Path, help="Save diagnostics to a new JSON file"
    )
    mt5_predict.add_argument(
        "--trace-dir", type=Path, help="Write one trace file per batch invoice"
    )
    mt5_predict.add_argument(
        "--benchmark-output",
        type=Path,
        help="Write startup, invoice, and summary JSONL benchmark records",
    )
    mt5_predict.set_defaults(handler=predict_mt5)
    registry = commands.add_parser("models", help="Retrieve published models")
    registry_commands = registry.add_subparsers(dest="registry_command", required=True)
    bundle = registry_commands.add_parser(
        "download-layoutlm",
        help="Download a missing body or line-item model into the inference cache",
    )
    bundle.add_argument("role", choices=("body", "items"))
    bundle.add_argument("--model-name", default=None)
    bundle.set_defaults(handler=download_layoutlm_bundle)
    mt5_bundle = registry_commands.add_parser(
        "download-mt5",
        help="Download the published mT5 body model into the inference cache",
    )
    mt5_bundle.add_argument("--model-name", default=settings.INFERENCE.MT5_MODEL_NAME)
    mt5_bundle.set_defaults(handler=download_mt5_model)
    paddle_bundle = registry_commands.add_parser(
        "download-paddleocr",
        help="Download PaddleOCR and PaddleX model weights into the cache",
    )
    paddle_bundle.add_argument(
        "--ocr-profile",
        type=OcrProfile,
        choices=list(OcrProfile),
        default=None,
    )
    paddle_bundle.add_argument("--ocr-lang", default=settings.PADDLEOCR.LANG)
    paddle_bundle.add_argument("--ocr-det-model-name", default=None)
    paddle_bundle.add_argument("--ocr-rec-model-name", default=None)
    paddle_bundle.add_argument(
        "--ocr-textline-orientation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    paddle_bundle.add_argument(
        "--ocr-enable-hpi",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    paddle_bundle.add_argument(
        "--device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=settings.INFERENCE.DEVICE,
    )
    paddle_bundle.add_argument(
        "--ocr-device",
        type=LayoutLMDevice,
        choices=list(LayoutLMDevice),
        default=None,
    )
    paddle_bundle.set_defaults(handler=download_paddleocr_models)
    model_download = registry_commands.add_parser(
        "download", help="Download a ClearML checkpoint and processor"
    )
    selector = model_download.add_mutually_exclusive_group(required=True)
    selector.add_argument("--name", help="Name of the published model")
    selector.add_argument("--model-id", help="ClearML model ID for an exact checkpoint")
    model_download.add_argument("--project", default=settings.CLEARML_PIPELINE.PROJECT)
    model_download.add_argument("--destination-path", type=Path, required=True)
    model_download.set_defaults(handler=download_clearml_model)
    train = commands.add_parser("train", help="Train a model")
    models = train.add_subparsers(dest="model", required=True)
    bert = models.add_parser(
        "bert",
        help="Train BERT with a plain PyTorch training loop",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    bert.add_argument("--random-seed", type=int, default=settings.RANDOM_SEED)
    add_config_options(bert, settings.BERT_PYTORCH)
    bert.set_defaults(handler=train_bert)

    layoutlm = models.add_parser(
        "layoutlm",
        help="Train LayoutLMv3 with page images and OCR word boxes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_options(layoutlm, settings.LAYOUTLM)
    layoutlm.add_argument("--validation-only", action="store_true")
    layoutlm.add_argument("--calibrate-validation", action="store_true")
    layoutlm.add_argument("--save-last-checkpoint", action="store_true")
    layoutlm.add_argument("--save-epoch-checkpoints", action="store_true")
    layoutlm.add_argument(
        "--line-items-only", dest="LINE_ITEMS_ONLY", action="store_true"
    )
    layoutlm.set_defaults(handler=train_layoutlm)
    mt5_train = models.add_parser(
        "mt5",
        help="Train mT5 with BF16/FP32-safe seq2seq fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_options(mt5_train, settings.MT5)
    mt5_train.add_argument("--validation-only", action="store_true")
    mt5_train.add_argument("--save-last-checkpoint", action="store_true")
    mt5_train.add_argument("--save-epoch-checkpoints", action="store_true")
    mt5_train.set_defaults(handler=train_mt5)

    evaluate = commands.add_parser("evaluate", help="Score a saved model")
    evaluate_models = evaluate.add_subparsers(dest="model", required=True)
    from app.extraction.layoutlm import validation_inputs, validation_replay

    inputs = evaluate_models.add_parser(
        "validation-inputs", help="Check frozen validation OCR"
    )
    validation_inputs.add_arguments(inputs)
    inputs.set_defaults(handler=evaluate_validation_inputs)
    replay = evaluate_models.add_parser(
        "validation-replay", help="Compare frozen validation rows"
    )
    validation_replay.ValidationReplayCommand.add_arguments(replay)
    replay.set_defaults(handler=evaluate_validation_replay, replay_parser=replay)
    layoutlm_evaluate = evaluate_models.add_parser("layoutlm")
    add_config_options(layoutlm_evaluate, settings.LAYOUTLM)
    layoutlm_evaluate.add_argument("--calibrate-validation", action="store_true")
    layoutlm_evaluate.add_argument("--validation-only", action="store_true")
    layoutlm_evaluate.add_argument(
        "--line-items-only", dest="LINE_ITEMS_ONLY", action="store_true"
    )
    layoutlm_evaluate.add_argument("--publish-clearml", action="store_true")
    layoutlm_evaluate.add_argument(
        "--items-v6-raw",
        type=Path,
        metavar="RAW_PARQUET",
        help="Audit fresh validation OCR and compare both item policies before test scoring",
    )
    layoutlm_evaluate.add_argument(
        "--skip-test-on-validation-reject", action="store_true"
    )
    layoutlm_evaluate.set_defaults(handler=evaluate_layoutlm)
    mt5_evaluate = evaluate_models.add_parser("mt5")
    add_config_options(mt5_evaluate, settings.MT5)
    mt5_evaluate.add_argument("--validation-only", action="store_true")
    mt5_evaluate.add_argument("--publish-clearml", action="store_true")
    mt5_evaluate.add_argument(
        "--compare-validation",
        type=Path,
        help="Baseline validation run or output directory",
    )
    mt5_evaluate.add_argument(
        "--comparison-output",
        type=Path,
        help="Destination for the validation comparison JSON",
    )
    mt5_evaluate.set_defaults(
        handler=evaluate_mt5, NUM_BEAMS=None, CONSTRAIN_DECODING=None
    )

    from app.aggregates.pipeline import BertRunMode

    pipeline = commands.add_parser(
        "pipeline", help="Run training as separate ClearML stage tasks"
    )
    pipeline_models = pipeline.add_subparsers(dest="model", required=True)
    bert_pipeline = pipeline_models.add_parser(
        "bert", help="Train invoice fields, line items, or both"
    )
    bert_pipeline.add_argument("--random-seed", type=int, default=settings.RANDOM_SEED)
    add_config_options(
        bert_pipeline, settings.BERT_PYTORCH, exclude=("LINE_ITEMS_ONLY",)
    )
    bert_pipeline.set_defaults(LINE_ITEMS_ONLY=False)
    bert_pipeline.add_argument(
        "--mode",
        type=BertRunMode,
        choices=list(BertRunMode),
        default=settings.CLEARML_PIPELINE.BERT_MODE,
    )
    layout_pipeline = pipeline_models.add_parser(
        "layoutlm", help="Train LayoutLM through ClearML stage tasks"
    )
    add_config_options(layout_pipeline, settings.LAYOUTLM)
    layout_pipeline.add_argument("--calibrate-validation", action="store_true")
    layout_pipeline.add_argument("--save-last-checkpoint", action="store_true")
    layout_pipeline.add_argument("--save-epoch-checkpoints", action="store_true")
    layout_pipeline.add_argument(
        "--line-items-only", dest="LINE_ITEMS_ONLY", action="store_true"
    )
    mt5_pipeline = pipeline_models.add_parser(
        "mt5", help="Train mT5 through ClearML stage tasks"
    )
    add_config_options(mt5_pipeline, settings.MT5)
    mt5_pipeline.add_argument("--save-last-checkpoint", action="store_true")
    mt5_pipeline.add_argument("--save-epoch-checkpoints", action="store_true")
    for model_parser in (bert_pipeline, layout_pipeline, mt5_pipeline):
        add_config_options(
            model_parser, settings.CLEARML_PIPELINE, exclude=("BERT_MODE",)
        )
        model_parser.set_defaults(handler=run_clearml_pipeline)

    debug = commands.add_parser("debug", help="Inspect saved model predictions")
    debug_models = debug.add_subparsers(dest="model", required=True)
    debug_bert_parser = debug_models.add_parser(
        "bert",
        help="Compare token and OCR-word decoders without training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_options(debug_bert_parser, settings.BERT_PYTORCH_DEBUG)
    debug_bert_parser.set_defaults(handler=debug_bert)

    preprocess = commands.add_parser(
        "preprocess", help="Preprocess source documents for a model"
    )
    preprocess_models = preprocess.add_subparsers(dest="model", required=True)
    for model_name, model_config in (
        ("bert", settings.BERT_PYTORCH),
        ("layoutlm", settings.LAYOUTLM),
        ("mt5", settings.MT5),
    ):
        model_preprocess = preprocess_models.add_parser(
            model_name,
            help=f"Preprocess local DocILE documents for {model_name}",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        add_config_options(
            model_preprocess,
            settings.DOCILE,
            exclude=(
                "TOKEN",
                "DESTINATION_PATH",
                "MINIMUM_ARCHIVE_BYTES",
                "OUTPUT_PATH",
                "SOURCE_PATH",
                "SPLIT",
            ),
        )
        model_preprocess.add_argument(
            "--source-path",
            default=settings.DOCILE.raw_source_path,
            help="Raw local Parquet or clearml://<dataset-id>/raw.parquet; defaults to DOCILE_SOURCE_PATH or DOCILE_OUTPUT_PATH.",
        )
        model_preprocess.add_argument(
            "--output-path",
            dest="OUTPUT_PATH",
            default=model_config.DATASET_PATH,
            help="Exported invoice Parquet or CSV; defaults to the model dataset path.",
        )
        selected = {
            "bert": {"LINE_ITEMS_ONLY"},
            "layoutlm": {"MIN_WORD_COVERAGE", "CLASSIFIER_MODE", "LINE_ITEMS_ONLY"},
            "mt5": {"MIN_WORD_COVERAGE"},
        }[model_name]
        if model_name == "layoutlm":
            model_preprocess.add_argument(
                "--recover-partial-train", action="store_true"
            )
            model_preprocess.add_argument(
                "--line-items-only", dest="LINE_ITEMS_ONLY", action="store_true"
            )
        add_config_options(
            model_preprocess,
            model_config,
            exclude=tuple(
                name for name in type(model_config).model_fields if name not in selected
            ),
        )
        model_preprocess.add_argument(
            "--xy-cut",
            dest="use_xy_cut",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Use block reading order; defaults to enabled for invoice body and LayoutLM, disabled for BERT line items.",
        )
        model_preprocess.set_defaults(handler=preprocess_model)

    datasets = commands.add_parser(
        "datasets", help="Download archives, load raw Parquet, and cache page images"
    )
    dataset_commands = datasets.add_subparsers(dest="dataset_command", required=True)
    download = dataset_commands.add_parser(
        "download", help="Download source archives without preprocessing"
    )
    dataset_names = download.add_subparsers(dest="dataset", required=True)
    docile = dataset_names.add_parser(
        "docile",
        help="Download DocILE source archives",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_options(
        docile,
        settings.DOCILE,
        exclude=(
            "TOKEN",
            "OUTPUT_PATH",
            "SOURCE_PATH",
            "USE_SNAPPED_BOXES",
            "CORRECTIONS_PATH",
        ),
    )
    docile.add_argument(
        "--token",
        dest="TOKEN",
        default=None,
        help="Download token; defaults to the DOCILE_TOKEN environment setting.",
    )
    docile.set_defaults(handler=download_docile)

    clearml_download = dataset_names.add_parser(
        "clearml", help="Download a ClearML dataset and its inherited files"
    )
    clearml_download.add_argument(
        "--dataset-id", required=True, help="Finalized ClearML dataset ID."
    )
    clearml_download.add_argument(
        "--destination-path", required=True, help="New or empty local directory."
    )
    clearml_download.set_defaults(handler=download_clearml_dataset)

    stage_pdfs_parser = dataset_commands.add_parser(
        "stage-pdfs", help="Stage the PDFs for one DocILE split"
    )
    stage_pdfs_parser.add_argument("--bundle-dir", type=Path, required=True)
    stage_pdfs_parser.add_argument(
        "--split", choices=("train", "val", "test"), required=True
    )
    stage_pdfs_parser.add_argument("--output-dir", type=Path, required=True)
    stage_pdfs_parser.add_argument(
        "--random-seed", type=int, default=settings.RANDOM_SEED
    )
    stage_pdfs_parser.add_argument(
        "--use-official-split",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    stage_pdfs_parser.set_defaults(handler=stage_pdfs)

    upload = dataset_commands.add_parser(
        "upload", help="Upload versioned datasets to ClearML"
    )
    upload_names = upload.add_subparsers(dest="dataset", required=True)
    for kind in ("docile", "docile-preprocessed", "docile-images"):
        target = upload_names.add_parser(
            kind,
            help=f"Upload existing {kind} files",
        )
        target.add_argument(
            "--project",
            default=settings.CLEARML_DATASET.PROJECT,
            help="ClearML dataset project.",
        )
        target.add_argument("--name", required=True, help="ClearML dataset name.")
        target.add_argument(
            "--output-uri",
            default=settings.CLEARML_DATASET.OUTPUT_URI,
            help="Upload storage URI; empty uses ClearML default storage.",
        )
        if kind in {"docile", "docile-preprocessed"}:
            target.add_argument(
                "--dataset-path",
                default=settings.DOCILE.OUTPUT_PATH
                if kind == "docile"
                else settings.BERT_PYTORCH.DATASET_PATH,
                help="Existing raw or preprocessed Parquet file.",
            )
        if kind != "docile":
            target.add_argument(
                "--parent-id",
                required=True,
                help="Finalized ClearML dataset containing raw data and PDFs.",
            )
        if kind == "docile-images":
            target.add_argument(
                "--images-path",
                default=settings.LAYOUTLM.IMAGES_PATH,
                help="Cache directory containing dpi_150.",
            )
        target.set_defaults(handler=upload_clearml_dataset)

    load = dataset_commands.add_parser(
        "load", help="Load local source data into raw Parquet"
    )
    load_datasets = load.add_subparsers(dest="dataset", required=True)
    docile_load = load_datasets.add_parser(
        "docile",
        help="Extract local DocILE files and save unchanged OCR and annotations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_options(
        docile_load,
        settings.DOCILE,
        exclude=(
            "TOKEN",
            "DESTINATION_PATH",
            "SOURCE_PATH",
            "MINIMUM_ARCHIVE_BYTES",
            "USE_SNAPPED_BOXES",
            "CORRECTIONS_PATH",
        ),
    )
    docile_load.add_argument(
        "--source-path",
        default=settings.DOCILE.DESTINATION_PATH,
        help="Directory containing downloaded ZIP archives or extracted original DocILE files.",
    )
    docile_load.set_defaults(handler=load_docile)

    cache_images = dataset_commands.add_parser(
        "cache-images", help="Cache PDF page images for a downloaded dataset"
    )
    cache_datasets = cache_images.add_subparsers(dest="dataset", required=True)
    docile_images = cache_datasets.add_parser(
        "docile",
        help="Cache DocILE page images at the LayoutLM training resolution",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    docile_images.add_argument(
        "--dataset-path",
        default=settings.DOCILE.raw_source_path,
        help="Local DocILE file or ClearML Parquet reference; defaults to DOCILE_SOURCE_PATH or DOCILE_OUTPUT_PATH.",
    )
    docile_images.add_argument(
        "--images-path",
        default=settings.LAYOUTLM.IMAGES_PATH,
        help="LayoutLM image cache directory; defaults to LAYOUTLM_IMAGES_PATH.",
    )
    docile_images.set_defaults(handler=cache_docile_images)
    return parser


def main(argv: Sequence[str] | None = None):
    settings = get_settings()
    args = build_parser(settings).parse_args(argv)
    args.handler(args, settings)


if __name__ == "__main__":
    main()
