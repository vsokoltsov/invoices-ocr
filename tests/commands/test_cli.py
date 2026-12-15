from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from app.config import (
    BertPytorchConfig,
    BertPytorchDebugConfig,
    DocileInvoicesConfig,
    Settings,
)
from app.datasets.docile.enums import DocileSplit
from commands import cli


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        DOCILE_TOKEN="unused",
        RANDOM_SEED=123,
        BERT_PYTORCH=BertPytorchConfig(),
    )


def test_pytorch_cli_maps_all_config_fields_to_pipeline(settings, monkeypatch):
    pipeline = Mock()
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(cli, "BertTrainingPipeline", factory)
    args = cli.build_parser(settings).parse_args(
        [
            "train",
            "bert",
            "--dataset-path",
            "prepared.parquet",
            "--result-filename",
            "experiment",
            "--model-name",
            "offline-model",
            "--batch-size",
            "2",
            "--num-epoch",
            "3",
            "--max-length-tokens",
            "64",
            "--learning-rate",
            "0.001",
            "--weight-decay",
            "0.02",
            "--random-seed",
            "7",
        ]
    )
    args.handler(args, settings)
    params = factory.call_args.kwargs["params"]
    assert params.random_seed == 7
    for name in BertPytorchConfig.model_fields:
        assert getattr(params, name.lower()) == getattr(args, name)


def test_cli_uses_pytorch_configuration_defaults(settings):
    args = cli.build_parser(settings).parse_args(["train", "bert"])
    for name in BertPytorchConfig.model_fields:
        assert getattr(args, name) == getattr(settings.BERT_PYTORCH, name)


def test_line_items_flag_uses_environment_and_cli_override(settings, monkeypatch):
    monkeypatch.setenv("BERTPYTORCH_LINE_ITEMS_ONLY", "true")
    settings.BERT_PYTORCH = BertPytorchConfig(_env_file=None)
    parser = cli.build_parser(settings)
    assert parser.parse_args(["train", "bert"]).LINE_ITEMS_ONLY is True
    assert (
        parser.parse_args(["train", "bert", "--no-line-items-only"]).LINE_ITEMS_ONLY
        is False
    )
    pipeline = Mock()
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(cli, "BertTrainingPipeline", factory)
    args = parser.parse_args(["train", "bert", "--line-items-only"])
    args.handler(args, settings)
    assert factory.call_args.kwargs["params"].line_items_only is True


def test_debug_cli_maps_config_and_environment(settings, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BERT_PYTORCH_DEBUG_OUTPUT_DIR", str(tmp_path / "debug"))
    settings.BERT_PYTORCH_DEBUG = BertPytorchDebugConfig(_env_file=None)
    pipeline = Mock()
    pipeline.run.return_value = tmp_path / "comparison.csv"
    monkeypatch.setattr(cli, "BertPytorchDebugPipeline", lambda: pipeline)
    args = cli.build_parser(settings).parse_args(
        ["debug", "bert", "--checkpoint-dir", "saved-model", "--device", "cpu"]
    )
    args.handler(args, settings)
    params = pipeline.run.call_args.args[0]
    assert params.checkpoint_dir == "saved-model"
    assert params.output_dir == str(tmp_path / "debug")
    assert params.device == "cpu"
    assert capsys.readouterr().out.strip() == str(pipeline.run.return_value)


def test_pytorch_environment_defaults_are_exposed(monkeypatch, settings):
    monkeypatch.setenv("BERTPYTORCH_BATCH_SIZE", "3")
    settings.BERT_PYTORCH = BertPytorchConfig()
    args = cli.build_parser(settings).parse_args(["train", "bert"])
    assert args.BATCH_SIZE == 3


def test_pytorch_config_reads_dotenv_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BERTPYTORCH_BATCH_SIZE", raising=False)
    (tmp_path / ".env").write_text("BERTPYTORCH_BATCH_SIZE=7\n", encoding="utf-8")
    assert BertPytorchConfig().BATCH_SIZE == 7


def test_main_dispatches_and_invalid_commands_fail(settings, monkeypatch):
    pipeline = Mock()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(cli, "BertTrainingPipeline", factory)
    cli.main(["train", "bert"])
    pipeline.run.assert_called_once()
    with pytest.raises(SystemExit):
        cli.build_parser(settings).parse_args(["train", "bert-pytorch"])


def test_training_rejects_removed_download_options(settings):
    with pytest.raises(SystemExit):
        cli.build_parser(settings).parse_args(
            [
                "train",
                "bert",
                "--destination-path",
                "downloaded",
            ]
        )


def test_dataset_command_uses_docile_config_defaults(settings):
    args = cli.build_parser(settings).parse_args(["datasets", "download", "docile"])
    assert args.DESTINATION_PATH == settings.DOCILE.DESTINATION_PATH
    assert not hasattr(args, "OUTPUT_PATH")
    prepared = cli.build_parser(settings).parse_args(["preprocess", "bert"])
    assert prepared.OUTPUT_PATH == settings.BERT_PYTORCH.DATASET_PATH
    assert prepared.source_path == settings.DOCILE.raw_source_path
    assert args.SPLIT is settings.DOCILE.SPLIT
    raw = cli.build_parser(settings).parse_args(["datasets", "load", "docile"])
    assert raw.source_path == settings.DOCILE.DESTINATION_PATH
    assert raw.OUTPUT_PATH == settings.DOCILE.OUTPUT_PATH
    assert raw.SPLIT is settings.DOCILE.SPLIT
    assert not hasattr(raw, "USE_SNAPPED_BOXES")
    assert not hasattr(prepared, "SPLIT")


def test_docile_split_cli_uses_enum_and_rejects_invalid_values(settings):
    parser = cli.build_parser(settings)
    args = parser.parse_args(["datasets", "download", "docile", "--split", "test"])
    assert args.SPLIT is DocileSplit.TEST
    with pytest.raises(SystemExit):
        parser.parse_args(["datasets", "download", "docile", "--split", "unknown"])


def test_docile_corrections_path_uses_environment_and_cli_override(
    settings, monkeypatch
):
    monkeypatch.setenv("DOCILE_CORRECTIONS_PATH", "reviewed.json")
    settings.DOCILE = DocileInvoicesConfig(_env_file=None)
    parser = cli.build_parser(settings)
    assert parser.parse_args(["preprocess", "bert"]).CORRECTIONS_PATH == "reviewed.json"
    assert (
        parser.parse_args(
            ["preprocess", "bert", "--corrections-path", ""]
        ).CORRECTIONS_PATH
        == ""
    )


@pytest.mark.parametrize("model", ["bert", "layoutlm"])
def test_model_preprocess_uses_model_dataset_path_and_shared_source_options(
    settings, monkeypatch, tmp_path, capsys, model
):
    settings.BERT_PYTORCH.DATASET_PATH = str(tmp_path / "bert.parquet")
    settings.LAYOUTLM.DATASET_PATH = str(tmp_path / "layoutlm.parquet")
    config = settings.BERT_PYTORCH if model == "bert" else settings.LAYOUTLM
    pipeline = Mock()
    pipeline.run.return_value = Path(config.DATASET_PATH)
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(cli, "InvoicePreprocess", factory)
    args = cli.build_parser(settings).parse_args(
        [
            "preprocess",
            model,
            "--source-path",
            str(tmp_path / "raw.parquet"),
            "--no-use-snapped-boxes",
            "--corrections-path",
            "reviewed.json",
        ]
    )
    args.handler(args, settings)
    factory.assert_called_once_with(
        source=cli.DocileSource(
            dataset_path=str(tmp_path / "raw.parquet"),
            use_snapped_boxes=False,
            corrections_path="reviewed.json",
        ),
        output_path=Path(config.DATASET_PATH),
        model_step=factory.call_args.kwargs["model_step"],
        use_xy_cut=True,
    )
    step = factory.call_args.kwargs["model_step"]
    assert step.model == model
    assert step.rejection_path == Path(config.DATASET_PATH).with_name(
        f"{model}_rejected.csv"
    )
    if model == "bert":
        assert isinstance(step.preprocessor, cli.BertPreprocessor)
    else:
        assert step.preprocessor.min_coverage == settings.LAYOUTLM.MIN_WORD_COVERAGE
    pipeline.run.assert_called_once_with()
    captured = capsys.readouterr()
    assert captured.out.strip() == config.DATASET_PATH
    assert "stage=preprocess" in captured.err
    timings = pd.read_csv(tmp_path / f"{model}_stage_timings.csv")
    assert timings["stage"].tolist() == ["preprocess"]
    assert timings["elapsed_seconds"].ge(0).all()


@pytest.mark.parametrize(
    "arguments",
    [
        ["datasets", "preprocess", "docile"],
        ["train", "bert-pytorch"],
        ["debug", "bert-pytorch"],
    ],
)
def test_removed_cli_names_are_rejected(settings, arguments):
    with pytest.raises(SystemExit):
        cli.build_parser(settings).parse_args(arguments)


def test_missing_parquet_fails_before_tokenizer_initialization(
    settings, monkeypatch, tmp_path
):
    from app.pipelines.bert import pipeline

    tokenizer_factory = Mock()
    monkeypatch.setattr(pipeline.AutoTokenizer, "from_pretrained", tokenizer_factory)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    missing = tmp_path / "missing.parquet"
    with pytest.raises(FileNotFoundError):
        cli.main(["train", "bert", "--dataset-path", str(missing)])
    tokenizer_factory.assert_not_called()


def test_invalid_dataset_fails_before_model_loading(settings, monkeypatch, tmp_path):
    from app.pipelines.bert import pipeline

    tokenizer_factory = Mock()
    monkeypatch.setattr(pipeline.AutoTokenizer, "from_pretrained", tokenizer_factory)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    dataset = tmp_path / "dataset.parquet"
    pd.DataFrame({"wrong_column": ["value"]}).to_parquet(dataset, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        cli.main(["train", "bert", "--dataset-path", str(dataset)])
    tokenizer_factory.assert_not_called()


def test_docile_token_privacy(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOCILE_TOKEN", "private-token")
    settings = Settings(_env_file=None)
    cli.build_parser(settings).parse_args(["train", "bert"])
    assert settings.DOCILE.TOKEN == "private-token"
    with pytest.raises(SystemExit) as result:
        cli.build_parser(settings).parse_args(
            ["datasets", "download", "docile", "--help"]
        )
    assert result.value.code == 0
    assert "private-token" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.build_parser(settings).parse_args(
            ["train", "bert", "--dataset-name", "unknown"]
        )
    monkeypatch.delenv("DOCILE_TOKEN")
    assert Settings(_env_file=None).DOCILE.TOKEN == ""


@pytest.mark.parametrize("model", ["bert", "layoutlm"])
def test_raw_source_setting_is_used_by_preprocess_and_image_cache(
    settings, monkeypatch, model
):
    reference = "clearml://raw-dataset-id/raw.parquet"
    monkeypatch.setenv("DOCILE_SOURCE_PATH", reference)
    settings.DOCILE = DocileInvoicesConfig(
        _env_file=None, OUTPUT_PATH="local-output.parquet"
    )
    parser = cli.build_parser(settings)
    assert settings.DOCILE.SOURCE_PATH == reference
    assert parser.parse_args(["preprocess", model]).source_path == reference
    assert (
        parser.parse_args(["datasets", "cache-images", "docile"]).dataset_path
        == reference
    )
    assert (
        parser.parse_args(
            ["preprocess", model, "--source-path", "override.parquet"]
        ).source_path
        == "override.parquet"
    )
    assert (
        parser.parse_args(
            ["datasets", "cache-images", "docile", "--dataset-path", "override.parquet"]
        ).dataset_path
        == "override.parquet"
    )
    loaded = parser.parse_args(["datasets", "load", "docile"])
    assert loaded.source_path == settings.DOCILE.DESTINATION_PATH
    assert loaded.OUTPUT_PATH == "local-output.parquet"
    assert not hasattr(loaded, "SOURCE_PATH")
    downloaded = parser.parse_args(["datasets", "download", "docile"])
    assert not hasattr(downloaded, "SOURCE_PATH")


def test_empty_raw_source_uses_loader_output(settings, monkeypatch):
    monkeypatch.setenv("DOCILE_SOURCE_PATH", "")
    settings.DOCILE = DocileInvoicesConfig(
        _env_file=None, OUTPUT_PATH="custom-raw.parquet"
    )
    parser = cli.build_parser(settings)
    assert parser.parse_args(["preprocess", "bert"]).source_path == "custom-raw.parquet"
    assert (
        parser.parse_args(["datasets", "cache-images", "docile"]).dataset_path
        == "custom-raw.parquet"
    )


def test_preprocess_rejects_remote_output_before_loading(settings, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(cli, "InvoicePreprocess", factory)
    args = cli.build_parser(settings).parse_args(
        [
            "preprocess",
            "bert",
            "--output-path",
            "clearml://id/preprocessed.parquet",
        ]
    )
    with pytest.raises(ValueError, match="output must be local"):
        args.handler(args, settings)
    factory.assert_not_called()


def test_image_cache_rejects_remote_output_before_loading(settings, monkeypatch):
    from app.datasets.docile import images

    factory = Mock()
    monkeypatch.setattr(images, "DocileImageCache", factory)
    args = cli.build_parser(settings).parse_args(
        [
            "datasets",
            "cache-images",
            "docile",
            "--images-path",
            "clearml://id/images",
        ]
    )
    with pytest.raises(ValueError, match="output must be local"):
        args.handler(args, settings)
    factory.assert_not_called()


@pytest.mark.parametrize("override,expected", [(False, 0.45), (True, 0.35)])
def test_evaluate_layoutlm_restores_saved_metadata_and_explicit_confidence(
    settings, monkeypatch, tmp_path, override, expected
):
    import torch

    from app.datasets.split import DatasetsSplit
    from app.extraction.schema import InvoiceLabelSchema
    from app.pipelines.layoutlm import pipeline as pipeline_module

    schema = InvoiceLabelSchema()
    source = tmp_path / "source.pt"
    torch.save(
        {
            "max_length": 64,
            "epoch": 5,
            "labels": list(schema.labels),
            "field_to_entity": schema.field_to_entity,
            "min_selection_confidence": 0.45,
            "o_bias": [0.08, 0.16, 0.24],
        },
        source,
    )
    before = source.read_bytes()
    pipeline = Mock()
    frame = pd.DataFrame({"document_id": ["doc"]})
    pipeline.split_documents.return_value = DatasetsSplit(frame, frame, frame)
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(pipeline_module, "LayoutLMTrainingPipeline", factory)
    options = [
        "evaluate",
        "layoutlm",
        "--checkpoint-path",
        str(source),
        "--output-dir",
        str(tmp_path / "evaluated"),
    ]
    if override:
        options += ["--min-selection-confidence", "0.35"]
    args = cli.build_parser(settings).parse_args(options)
    args.handler(args, settings)
    params = factory.call_args.args[0]
    assert params.max_length_tokens == 64
    assert params.min_selection_confidence == expected
    assert params.o_bias == (0.08, 0.16, 0.24)
    assert Path(params.checkpoint_path) == tmp_path / "evaluated" / "best.pt"
    assert source.read_bytes() == before
