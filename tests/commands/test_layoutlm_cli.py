import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from transformers import LayoutLMv3Config

from app.aggregates.layoutlm.params import (
    LayoutLMDevice,
    LayoutLMScheduler,
    LayoutLMTrainingParams,
)
from app.config import LayoutLMConfig, Settings
from app.extraction.layoutlm import inference
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpoint
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    AUXILIARY_GROUPED_FIELDS,
    grouped_training_schema,
)
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.layoutlm import pipeline as layoutlm_pipeline
from commands import cli


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        LAYOUTLM=LayoutLMConfig(_env_file=None),
    )


@pytest.mark.parametrize("docile", [False, True])
def test_predict_layoutlm_cli_uses_local_inputs(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    docile: bool,
) -> None:
    checkpoint = tmp_path / "model/best.pt"
    pdf = tmp_path / "docile bundle/pdfs/May 1.final.pdf"
    raw = tmp_path / "docile bundle/raw.parquet"
    trace = tmp_path / "trace.json"
    output = tmp_path / ("docile.json" if docile else "items.json")
    result = {"document_id": pdf.stem, "rows": []}
    predict = Mock(return_value=result)
    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.chdir(tmp_path)
    options = [
        "predict",
        "layoutlm-items",
        "--pdf",
        str(pdf),
        "--checkpoint",
        str(checkpoint),
        "--device",
        "cpu",
    ]
    if docile:
        options += [
            "--docile-raw",
            str(raw),
            "--trace-output",
            str(trace),
            "--model-id",
            "pinned-model",
            "--output",
            str(output),
        ]
    cli.main(options)
    assert predict.call_args.args[:3] == (
        pdf,
        checkpoint,
        checkpoint.parent / "processor",
    )
    assert str(predict.call_args.args[3]) == "cpu"
    assert predict.call_args.kwargs == {
        "docile_raw": raw if docile else None,
        "trace_output": trace if docile else None,
        "model_id": "pinned-model" if docile else None,
    }
    assert json.loads(output.read_text()) == {
        "model": "pinned-model" if docile else str(checkpoint),
        **result,
    }


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("pdf", "conflicts with a model input"),
        ("checkpoint_link", "conflicts with a model input"),
        ("processor", "conflicts with a model input"),
        ("raw", "conflicts with a model input"),
        ("same_output", "must be different files"),
        ("nested_output", "must be different files"),
    ],
)
def test_predict_layoutlm_cli_rejects_output_aliases(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    error: str,
) -> None:
    pdf = tmp_path / "invoice.pdf"
    checkpoint = tmp_path / "best.pt"
    raw = tmp_path / "raw.parquet"
    weights_link = tmp_path / "hardlink.json"
    checkpoint.write_text("weights")
    weights_link.hardlink_to(checkpoint)
    output = {
        "pdf": pdf,
        "checkpoint_link": weights_link,
        "processor": tmp_path / "processor/tokenizer.json",
        "raw": raw,
        "same_output": tmp_path / "trace.json",
        "nested_output": tmp_path / "trace.json/nested.json",
    }[source]
    predict = Mock()
    monkeypatch.setattr(inference, "predict", predict)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    with pytest.raises(ValueError, match=error):
        cli.main(
            [
                "predict",
                "layoutlm-items",
                "--pdf",
                str(pdf),
                "--checkpoint",
                str(checkpoint),
                "--docile-raw",
                str(raw),
                "--output",
                str(output),
                "--trace-output",
                str(tmp_path / "trace.json"),
            ]
        )
    predict.assert_not_called()
    assert checkpoint.read_text() == "weights"
    assert not (tmp_path / "trace.json").exists()


def test_layoutlm_command_passes_every_option_to_pipeline(settings, monkeypatch):
    pipeline = Mock()
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(layoutlm_pipeline, "LayoutLMTrainingPipeline", factory)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    cli.main(
        [
            "train",
            "layoutlm",
            "--dataset-path",
            "prepared.parquet",
            "--model-name",
            "local-layoutlm",
            "--output-dir",
            "reports",
            "--diagnostic-dir",
            "diagnostics",
            "--checkpoint-path",
            "weights/best.pt",
            "--initial-checkpoint",
            "previous/best.pt",
            "--early-stopping-patience",
            "3",
            "--images-path",
            "images",
            "--num-epoch",
            "3",
            "--batch-size",
            "2",
            "--max-length-tokens",
            "64",
            "--learning-rate",
            "0.001",
            "--weight-decay",
            "0.02",
            "--warmup-ratio",
            "0.2",
            "--min-word-coverage",
            "0.75",
            "--dataloader-num-workers",
            "1",
            "--random-seed",
            "7",
            "--device",
            "cpu",
            "--classifier-mode",
            "independent",
            "--classifier-lr-multiplier",
            "3",
            "--background-weight",
            "0.5",
            "--classifier-dropout",
            "0.1",
            "--bbox-jitter",
            "4",
            "--lr-scheduler",
            "linear",
            "--no-use-crf",
            "--o-bias",
            "0.2",
            "-0.1",
            "0.4",
            "--min-selection-confidence",
            "0.45",
            "--window-stride",
            "24",
            "--no-use-official-split",
        ]
    )
    factory.assert_called_once_with(
        params=LayoutLMTrainingParams(
            dataset_path="prepared.parquet",
            model_name="local-layoutlm",
            output_dir="reports",
            diagnostic_dir="diagnostics",
            checkpoint_path="weights/best.pt",
            initial_checkpoint="previous/best.pt",
            early_stopping_patience=3,
            images_path="images",
            num_epoch=3,
            batch_size=2,
            max_length_tokens=64,
            learning_rate=0.001,
            weight_decay=0.02,
            warmup_ratio=0.2,
            min_word_coverage=0.75,
            dataloader_num_workers=1,
            random_seed=7,
            device=LayoutLMDevice.CPU,
            classifier_mode=ClassifierMode.INDEPENDENT,
            classifier_lr_multiplier=3,
            background_weight=0.5,
            explicit_background_weight=True,
            classifier_dropout=0.1,
            bbox_jitter=4,
            lr_scheduler=LayoutLMScheduler.LINEAR,
            use_crf=False,
            o_bias=(0.2, -0.1, 0.4),
            min_selection_confidence=0.45,
            window_stride=24,
            use_official_split=False,
            explicit_use_crf=True,
        )
    )
    pipeline.run.assert_called_once_with()


def test_config_uses_dotenv_then_environment_then_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LAYOUTLM_BATCH_SIZE", raising=False)
    (tmp_path / ".env").write_text(
        "LAYOUTLM_BATCH_SIZE=7\nLAYOUTLM_WARMUP_RATIO=0.15\n",
        encoding="utf-8",
    )
    assert LayoutLMConfig().BATCH_SIZE == 7
    monkeypatch.setenv("LAYOUTLM_BATCH_SIZE", "4")
    monkeypatch.setenv("LAYOUTLM_DEVICE", "cpu")
    settings = Settings()
    assert settings.LAYOUTLM.BATCH_SIZE == 4
    assert settings.LAYOUTLM.WARMUP_RATIO == 0.15
    assert settings.LAYOUTLM.DEVICE is LayoutLMDevice.CPU
    parser = cli.build_parser(settings)
    assert parser.parse_args(["train", "layoutlm"]).BATCH_SIZE == 4
    assert parser.parse_args(["train", "layoutlm", "--batch-size", "2"]).BATCH_SIZE == 2
    assert parser.parse_args(["train", "layoutlm"]).USE_CRF is True
    assert parser.parse_args(["train", "layoutlm"]).explicit_use_crf is False
    explicit = parser.parse_args(["train", "layoutlm", "--no-use-crf"])
    assert explicit.USE_CRF is False
    assert explicit.explicit_use_crf is True


def test_layoutlm_help_does_not_run_pipeline(settings, monkeypatch, capsys):
    factory = Mock()
    monkeypatch.setattr(layoutlm_pipeline, "LayoutLMTrainingPipeline", factory)
    with pytest.raises(SystemExit) as result:
        cli.build_parser(settings).parse_args(["train", "layoutlm", "--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "--warmup-ratio" in output
    assert "--checkpoint-path" in output
    assert "--initial-checkpoint" in output
    assert "--early-stopping-patience" in output
    assert "--device" in output
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--num-epoch", "0"),
        ("--batch-size", "0"),
        ("--max-length-tokens", "513"),
        ("--learning-rate", "0"),
        ("--weight-decay", "-0.1"),
        ("--warmup-ratio", "1"),
        ("--min-word-coverage", "0"),
        ("--dataloader-num-workers", "-1"),
        ("--random-seed", "-1"),
        ("--early-stopping-patience", "-1"),
        ("--classifier-lr-multiplier", "0"),
        ("--background-weight", "1.1"),
        ("--classifier-dropout", "-0.1"),
        ("--classifier-dropout", "1"),
        ("--bbox-jitter", "-1"),
        ("--window-stride", "-1"),
        ("--min-selection-confidence", "-0.1"),
        ("--min-selection-confidence", "1.1"),
        ("--min-selection-confidence", "nan"),
    ],
)
def test_invalid_training_values_fail_before_pipeline(
    settings, monkeypatch, option, value
):
    factory = Mock()
    monkeypatch.setattr(layoutlm_pipeline, "LayoutLMTrainingPipeline", factory)
    args = cli.build_parser(settings).parse_args(["train", "layoutlm", option, value])
    with pytest.raises(ValidationError):
        args.handler(args, settings)
    factory.assert_not_called()


@pytest.mark.parametrize("option", ["--device", "--lr-scheduler"])
def test_choice_options_are_checked_by_parser(settings, option):
    with pytest.raises(SystemExit):
        cli.build_parser(settings).parse_args(["train", "layoutlm", option, "invalid"])


@pytest.mark.parametrize("command", ["train", "pipeline"])
def test_document_selection_options_work_for_both_backends(settings, command):
    parser = cli.build_parser(settings)
    args = parser.parse_args(
        [
            command,
            "layoutlm",
            "--document-ids",
            "doc-b",
            "doc-a",
            "doc-b",
            "--overfit",
            "--initial-checkpoint",
            "previous/best.pt",
            "--early-stopping-patience",
            "3",
        ]
    )
    params = cli.layoutlm_params(args)
    assert params.document_ids == ["doc-b", "doc-a"]
    assert params.overfit is True
    assert params.initial_checkpoint == "previous/best.pt"
    assert params.early_stopping_patience == 3
    with pytest.raises(ValueError, match="requires --document-ids"):
        cli.layoutlm_params(parser.parse_args([command, "layoutlm", "--overfit"]))
    with pytest.raises(ValueError, match="must not be empty"):
        cli.layoutlm_params(
            parser.parse_args([command, "layoutlm", "--document-ids", " "])
        )


def test_document_selection_reads_json_environment_defaults(monkeypatch):
    monkeypatch.setenv("LAYOUTLM_DOCUMENT_IDS", '["doc-a", "doc-b"]')
    monkeypatch.setenv("LAYOUTLM_OVERFIT", "true")
    config = LayoutLMConfig(_env_file=None)
    settings = Settings(_env_file=None, LAYOUTLM=config)
    parser = cli.build_parser(settings)
    params = cli.layoutlm_params(parser.parse_args(["train", "layoutlm"]))
    assert params.document_ids == ["doc-a", "doc-b"]
    assert params.overfit is True
    params = cli.layoutlm_params(
        parser.parse_args(
            ["train", "layoutlm", "--document-ids", "doc-c", "--no-overfit"]
        )
    )
    assert params.document_ids == ["doc-c"]
    assert params.overfit is False


def test_grouped_classifier_defaults_apply_to_training_and_preprocess(settings):
    parser = cli.build_parser(settings)
    params = cli.layoutlm_params(parser.parse_args(["train", "layoutlm"]))
    assert params.classifier_mode == ClassifierMode.GROUPED
    assert params.classifier_lr_multiplier == 2.5
    assert params.background_weight is None
    assert params.classifier_dropout == 0.20
    assert params.bbox_jitter == 8
    assert params.lr_scheduler == "cosine"
    assert params.early_stopping_patience == 3
    assert params.window_stride == 128
    assert params.use_official_split is True
    assert params.o_bias is None
    assert params.min_selection_confidence == pytest.approx(0.35)
    args = parser.parse_args(["preprocess", "layoutlm"])
    assert args.CLASSIFIER_MODE == ClassifierMode.GROUPED
    args = parser.parse_args(["preprocess", "layoutlm", "--classifier-mode", "single"])
    assert args.CLASSIFIER_MODE == ClassifierMode.SINGLE


def test_explicit_default_background_weight_applies_to_every_head(settings):
    parser = cli.build_parser(settings)
    params = cli.layoutlm_params(
        parser.parse_args(["train", "layoutlm", "--background-weight", "0.45"])
    )
    assert params.explicit_background_weight
    assert params.head_background_weights is None


def test_environment_background_weight_marks_explicit_override(monkeypatch):
    monkeypatch.setenv("LAYOUTLM_BACKGROUND_WEIGHT", "0.45")
    settings = Settings(_env_file=None)
    parser = cli.build_parser(settings)
    params = cli.layoutlm_params(parser.parse_args(["train", "layoutlm"]))
    assert params.background_weight == 0.45
    assert params.explicit_background_weight


def test_preprocess_layoutlm_uses_only_amount_auxiliary_fields(
    settings, monkeypatch, tmp_path
):
    runner = Mock()
    runner.return_value.run.return_value = tmp_path / "prepared.parquet"
    monkeypatch.setattr(cli, "InvoicePreprocess", runner)
    args = cli.build_parser(settings).parse_args(["preprocess", "layoutlm"])
    args.handler(args, settings)
    configuration = runner.call_args.kwargs["model_step"].configuration
    assert configuration["grouped_schema_version"] == 3
    assert set(configuration["injected_auxiliary_fields"]) == set(
        AUXILIARY_AMOUNT_FIELDS
    )
    assert set(AUXILIARY_GROUPED_FIELDS) - set(AUXILIARY_AMOUNT_FIELDS) == set(
        AUXILIARY_GROUPED_FIELDS
    ) - set(configuration["fields"])


def test_train_layoutlm_uses_grouped_v2_schema_from_initial_checkpoint(
    settings, monkeypatch, tmp_path
):
    legacy = grouped_training_schema(InvoiceLabelSchema(grouped_schema_version=2))
    artifacts = LayoutLMArtifacts(tmp_path)
    LayoutLMCheckpoint(
        artifacts,
        LayoutLMv3Config(),
        legacy,
        list(legacy.field_to_entity),
        settings.LAYOUTLM.MAX_LENGTH_TOKENS,
        classifier_mode=ClassifierMode.GROUPED,
    ).save({}, epoch=1, score=0.5)
    prepared = []

    def capture_preprocessor(pipeline):
        """Inspect the page preprocessor without running training."""
        prepared.append(pipeline.preprocess_step.preprocessor)

    monkeypatch.setattr(
        layoutlm_pipeline.LayoutLMTrainingPipeline, "run", capture_preprocessor
    )
    args = cli.build_parser(settings).parse_args(
        [
            "train",
            "layoutlm",
            "--initial-checkpoint",
            str(artifacts.checkpoint_path),
            "--device",
            "cpu",
        ]
    )
    args.handler(args, settings)
    assert len(prepared) == 1
    assert prepared[0].grouped_schema_version == 2
    assert prepared[0].field_to_entity == legacy.field_to_entity
    assert legacy.injected_auxiliary_fields == frozenset(AUXILIARY_GROUPED_FIELDS)


def test_train_layoutlm_parses_o_bias_and_min_selection_confidence(settings):
    parser = cli.build_parser(settings)
    args = parser.parse_args(
        [
            "train",
            "layoutlm",
            "--o-bias",
            "0",
            "0",
            "0",
            "--min-selection-confidence",
            "0.35",
        ]
    )
    params = cli.layoutlm_params(args)
    assert params.o_bias == (0.0, 0.0, 0.0)
    assert params.min_selection_confidence == pytest.approx(0.35)

    with pytest.raises(SystemExit):
        parser.parse_args(["train", "layoutlm", "--o-bias", "0", "0"])

    bad_args = parser.parse_args(["train", "layoutlm", "--o-bias", "nan", "0", "0"])
    with pytest.raises(ValidationError):
        cli.layoutlm_params(bad_args)


def test_line_item_options_reach_train_evaluate_and_preprocess(settings):
    """Use the line-item flag with all three LayoutLM commands."""
    parser = cli.build_parser(settings)
    train = parser.parse_args(["train", "layoutlm", "--line-items-only"])
    evaluate = parser.parse_args(
        ["evaluate", "layoutlm", "--line-items-only", "--publish-clearml"]
    )
    preprocess = parser.parse_args(
        ["preprocess", "layoutlm", "--line-items-only", "--no-xy-cut"]
    )
    assert cli.layoutlm_params(train).line_items_only is True
    assert cli.layoutlm_params(evaluate).line_items_only is True
    assert evaluate.publish_clearml is True
    assert preprocess.LINE_ITEMS_ONLY is True
    assert preprocess.use_xy_cut is False


@pytest.mark.parametrize(
    "conflict", [["--publish-clearml"], ["--items-v6-raw", "raw.parquet"]]
)
def test_evaluate_validation_only_rejects_conflicting_options(
    settings: Settings, conflict: list[str]
) -> None:
    args = cli.build_parser(settings).parse_args(
        ["evaluate", "layoutlm", "--validation-only", *conflict]
    )
    with pytest.raises(ValueError, match="--validation-only cannot be combined"):
        cli.evaluate_layoutlm(args, settings)


def test_train_validation_only_runs_validation_training(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    pipeline = Mock()
    pipeline.run_validation.return_value.metrics_path = Path(
        "output/validation_metrics.json"
    )
    monkeypatch.setattr(
        layoutlm_pipeline, "LayoutLMTrainingPipeline", Mock(return_value=pipeline)
    )
    args = cli.build_parser(settings).parse_args(
        ["train", "layoutlm", "--validation-only"]
    )

    cli.train_layoutlm(args, settings)

    pipeline.run_validation.assert_called_once_with()
    pipeline.run.assert_not_called()
    assert capsys.readouterr().out.strip() == "output/validation_metrics.json"


@pytest.mark.parametrize("filename", ["best.pt", "checkpoints/epoch_08.pt"])
def test_evaluate_validation_only_rejects_source_as_output(
    settings: Settings, tmp_path: Path, filename: str
) -> None:
    args = cli.build_parser(settings).parse_args(
        [
            "evaluate",
            "layoutlm",
            "--validation-only",
            "--checkpoint-path",
            str(tmp_path / filename),
            "--output-dir",
            str(tmp_path),
        ]
    )
    with pytest.raises(ValueError, match="requires a separate output directory"):
        cli.evaluate_layoutlm(args, settings)


def test_evaluate_validation_only_prepares_and_scores_only_validation(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from dataclasses import asdict

    import pandas as pd
    import torch

    from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
    from app.extraction.layoutlm.metrics import ValidationMetricsResult
    from app.extraction.metrics import WindowMetrics
    from app.pipelines.layoutlm.evaluate import EvaluateTraining

    source = LayoutLMArtifacts(tmp_path / "source")
    source.save_checkpoint({"line_items_only": True, "max_length": 512})
    monkeypatch.setattr(LayoutLMCheckpointLoader, "schema", Mock())
    output = tmp_path / "output"
    diagnostics = tmp_path / "diagnostics"
    artifacts = LayoutLMArtifacts(output, diagnostics_dir=diagnostics)
    step = EvaluateTraining(artifacts, torch.device("cpu"))
    loader = Mock()
    model, evaluator = Mock(), Mock()
    windows = WindowMetrics({0: "O", 1: "B-ITEM_DESCRIPTION", 2: "I-ITEM_DESCRIPTION"})
    windows.update(
        torch.tensor([[[0.0, 1.0, 0.0]]]), torch.tensor([[1]]), torch.tensor(0.0)
    )
    metrics = ValidationMetricsResult.from_dict(
        {
            **asdict(windows.compute()),
            "line_items_only": True,
            "document_metrics": {
                "spatial_occurrence_f1": 0.6,
                "bipartite_row_f1_2d": 0.4,
            },
        }
    )
    evaluator.evaluate.return_value = metrics
    restore = Mock(return_value=(model, evaluator, 3))
    monkeypatch.setattr(step, "load_evaluator", restore)
    pipeline = Mock(artifacts=artifacts, evaluation_step=step)
    val_source = object()
    pipeline.load_validation_source.return_value = val_source
    pages = pd.DataFrame([{"document_id": "val"}])
    pipeline.preprocess_step.prepare_partition.return_value = (pages, pd.DataFrame())
    pipeline.loader_step.create_loader.return_value = loader
    monkeypatch.setattr(
        layoutlm_pipeline, "LayoutLMTrainingPipeline", Mock(return_value=pipeline)
    )
    args = cli.build_parser(settings).parse_args(
        [
            "evaluate",
            "layoutlm",
            "--validation-only",
            "--checkpoint-path",
            str(source.checkpoint_path),
            "--output-dir",
            str(output),
        ]
    )

    cli.evaluate_layoutlm(args, settings)

    pipeline.preprocess_step.prepare_partition.assert_called_once_with(val_source)
    pipeline.load_source.assert_not_called()
    pipeline.split_documents.assert_not_called()
    pipeline.preprocess_step.run.assert_not_called()
    pipeline.loader_step.create_loader.assert_called_once_with(pages, training=False)
    pipeline.loader_step.build.assert_not_called()
    restore.assert_called_once_with(split="validation")
    evaluator.evaluate.assert_called_once_with(loader, epoch=3)
    pipeline.publisher_step.publish.assert_not_called()
    metrics_path = output / "validation_metrics.json"
    assert str(metrics_path) in capsys.readouterr().out
    assert json.loads(metrics_path.read_text())[
        "validation_hybrid_score"
    ] == pytest.approx(0.47)
    assert not (output / "test_metrics.json").exists()


def test_items_v6_script_uses_evaluation_cli(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parse each shell invocation without downloading data or running a model."""
    import os
    import shutil
    import subprocess
    import sys

    relative = Path("infra/scripts/layoutlm/verify_items_v6.sh")
    script = tmp_path / relative
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / relative, script)
    stub = tmp_path / "uv"
    stub.write_text(
        f"#!{sys.executable}\n"
        """import json
import sys
from pathlib import Path

args = sys.argv[sys.argv.index("commands.cli") + 1:]
with Path("calls.jsonl").open("a") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["models", "download"]:
    model = Path(args[args.index("--destination-path") + 1])
    model.mkdir()
    (model / "split_manifest.csv").write_text("manifest")
"""
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    parser = cli.build_parser(settings)
    for frozen in (False, True):
        calls = tmp_path / "calls.jsonl"
        calls.write_text("")
        monkeypatch.setenv(
            "FROZEN_RUNS_DIR", str(tmp_path / "saved runs") if frozen else ""
        )
        subprocess.run(["bash", str(script)], check=True)
        args = [
            parser.parse_args(json.loads(line))
            for line in calls.read_text().splitlines()
        ]
        model, dataset, preprocess, evaluation, *extra = args
        assert model.handler == cli.download_clearml_model
        assert dataset.handler == cli.download_clearml_dataset
        assert preprocess.handler == cli.preprocess_model
        assert evaluation.handler == cli.evaluate_layoutlm
        assert evaluation.items_v6_raw == Path(dataset.destination_path) / "raw.parquet"
        assert Path(evaluation.CHECKPOINT_PATH) == model.destination_path / "best.pt"
        assert evaluation.DATASET_PATH == preprocess.OUTPUT_PATH
        assert not evaluation.calibrate_validation
        if frozen:
            assert extra[0].handler == cli.evaluate_validation_inputs
            assert [
                (item.control, item.omit_confirmed_net_amount) for item in extra[1:]
            ] == [("split", False), ("preserve", True)] * 2
        else:
            assert not extra


def test_rejected_items_trial_writes_reports_and_skips_test(
    settings, tmp_path: Path, monkeypatch
) -> None:
    from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
    from app.pipelines.layoutlm.items_v6 import (
        ValidationInputAudit,
        ValidationReplay,
        ValidationReplayCommand,
    )

    source = tmp_path / "source"
    source.mkdir()
    manifest = source / "split_manifest.csv"
    manifest.write_text("test manifest")
    (source / "processor").mkdir()
    output = tmp_path / "output"
    pipeline = Mock()
    pipeline.artifacts = LayoutLMArtifacts(output)
    monkeypatch.setattr(LayoutLMArtifacts, "save_checkpoint", Mock())
    pipeline.artifacts.manifest_path.parent.mkdir(parents=True)
    pipeline.artifacts.manifest_path.write_bytes(manifest.read_bytes())
    model, evaluator = Mock(), Mock()
    evaluator.model.min_selection_confidence = 0.35
    pipeline.evaluation_step.load_evaluator.return_value = (model, evaluator, 10)
    pipeline.evaluation_step.artifacts = pipeline.artifacts

    def evaluate_validation(loader, *, epoch: int) -> None:
        """Write predictions for one validation document."""
        (output / "validation" / "document_predictions.jsonl").write_text(
            json.dumps({"document_id": "val", "epoch": epoch}) + "\n"
        )

    evaluator.evaluate.side_effect = evaluate_validation
    monkeypatch.setattr(
        LayoutLMArtifacts,
        "load_checkpoint",
        lambda self: {
            "line_items_only": True,
            "max_length": 512,
        },
    )
    monkeypatch.setattr(LayoutLMCheckpointLoader, "schema", Mock())
    monkeypatch.setattr(
        layoutlm_pipeline, "LayoutLMTrainingPipeline", Mock(return_value=pipeline)
    )
    monkeypatch.setattr(
        ValidationReplayCommand, "accepted_validation_ids", Mock(return_value={"val"})
    )
    monkeypatch.setattr(ValidationInputAudit, "run", Mock(return_value=True))
    monkeypatch.setattr(
        ValidationReplay,
        "compare",
        Mock(
            side_effect=[
                dict(
                    selection_status=status,
                    mean_delta=0.0,
                    bootstrap_95=[0.0, 0.0],
                    rejection_reasons=[],
                )
                for status in ("approved", "rejected")
            ]
        ),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    cli.main(
        [
            "evaluate",
            "layoutlm",
            "--use-official-split",
            "--items-v6-raw",
            str(tmp_path / "raw.parquet"),
            "--skip-test-on-validation-reject",
            "--checkpoint-path",
            str(source / "best.pt"),
            "--output-dir",
            str(output),
        ]
    )
    for name in ("preserve", "trial"):
        assert (output / "validation" / f"{name}.json").is_file()
    pipeline.evaluation_step.eval.assert_not_called()
    pipeline.publisher_step.publish.assert_not_called()
