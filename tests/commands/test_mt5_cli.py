import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pandas as pd
import pytest
from pydantic import ValidationError

from app.aggregates.layoutlm.params import LayoutLMDevice
from app.aggregates.mt5.params import (
    MT5MultiPageMode,
    MT5Precision,
    MT5SpatialMode,
)
from app.aggregates.pipeline import ClearMLPipelineParams, PipelineExecution
from app.config import (
    ClearMLPipelineConfig,
    InferenceConfig,
    PaddleOCRConfig,
    Settings,
)
from app.datasets.docile.preprocess import DocileSource
from app.detection.paddleocr import OcrProfile, PdfTextMode
from app.extraction.mt5 import artifacts as artifacts_module
from app.extraction.mt5 import checkpoint as checkpoint_module
from app.extraction.mt5 import comparison as comparison_module
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import checkpoint_identity
from app.extraction.mt5.preprocess import InvoicePreprocessor
from app.extraction.prepared import ModelPreparation
from app.extraction.results import EvaluationResult
from app.pipelines.clearml import pipeline as clearml_pipeline_module
from app.pipelines.mt5 import pipeline as mt5_pipeline_module
from commands import cli


@pytest.fixture
def settings():
    return Settings(_env_file=None)


def test_mt5_env_and_dotenv_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "MT5_BATCH_SIZE",
        "MT5_PRECISION",
        "MT5_SPATIAL_MODE",
        "INFERENCE_MT5_MODEL_NAME",
    ):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "MT5_BATCH_SIZE=5\n"
        "MT5_PRECISION=fp32\n"
        "MT5_SPATIAL_MODE=line_yx\n"
        "INFERENCE_MT5_MODEL_NAME=mt5-custom\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.MT5.BATCH_SIZE == 5
    assert settings.MT5.PRECISION == MT5Precision.FP32
    assert settings.MT5.SPATIAL_MODE == MT5SpatialMode.LINE_YX
    assert settings.INFERENCE.MT5_MODEL_NAME == "mt5-custom"
    parser = cli.build_parser(settings)
    args = parser.parse_args(["train", "mt5"])
    assert args.BATCH_SIZE == 5
    assert args.PRECISION == MT5Precision.FP32
    monkeypatch.setenv("MT5_BATCH_SIZE", "3")
    parser = cli.build_parser(Settings())
    assert parser.parse_args(["train", "mt5"]).BATCH_SIZE == 3
    assert parser.parse_args(["train", "mt5", "--batch-size", "2"]).BATCH_SIZE == 2


def test_preprocess_mt5_dispatch_uses_mt5_defaults(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    capture = {}
    instance = Mock()
    instance.run.return_value = tmp_path / "out.parquet"

    def factory(**kwargs):
        capture.update(kwargs)
        return instance

    monkeypatch.setattr(cli, "InvoicePreprocess", factory)
    output = tmp_path / "out.parquet"
    raw = tmp_path / "raw.parquet"
    cli.main(
        [
            "preprocess",
            "mt5",
            "--source-path",
            str(raw),
            "--output-path",
            str(output),
            "--min-word-coverage",
            "0.75",
        ]
    )
    source = capture["source"]
    assert isinstance(source, DocileSource)
    assert source.dataset_path == str(raw)
    assert source.use_snapped_boxes is True
    assert capture["use_xy_cut"] is True
    preparation = capture["model_step"]
    assert isinstance(preparation, ModelPreparation)
    assert preparation.model == "mt5"
    assert isinstance(preparation.preprocessor, InvoicePreprocessor)
    assert preparation.preprocessor.min_coverage == 0.75
    assert preparation.reading_order == "xy-cut-v2"


@pytest.mark.parametrize("validation_only", [False, True])
def test_train_mt5_dispatch_and_validation_only(settings, monkeypatch, validation_only):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    pipeline = Mock()
    pipeline.run_validation.return_value = SimpleNamespace(
        metrics_path=Path("validation_metrics.json")
    )
    factory = Mock(return_value=pipeline)
    monkeypatch.setattr(mt5_pipeline_module, "MT5TrainingPipeline", factory)
    argv = [
        "train",
        "mt5",
        "--dataset-path",
        "data.parquet",
        "--output-dir",
        "out",
        "--checkpoint-path",
        "out/best.pt",
        "--max-source-length",
        "2048",
        "--max-target-length",
        "128",
        "--multi-page-mode",
        "page_chunk",
        "--spatial-mode",
        "line_yx",
        "--precision",
        "fp32",
        "--num-epoch",
        "2",
        "--batch-size",
        "4",
        "--gradient-accumulation-steps",
        "3",
        "--device",
        "cpu",
        "--save-last-checkpoint",
        "--no-constrain-decoding",
    ]
    if validation_only:
        argv.append("--validation-only")
    cli.main(argv)
    params = factory.call_args.kwargs["params"]
    assert params.dataset_path == "data.parquet"
    assert params.max_source_length == 2048
    assert params.max_target_length == 128
    assert params.multi_page_mode == MT5MultiPageMode.PAGE_CHUNK
    assert params.spatial_mode == MT5SpatialMode.LINE_YX
    assert params.precision == MT5Precision.FP32
    assert params.num_epoch == 2
    assert params.batch_size == 4
    assert params.gradient_accumulation_steps == 3
    assert params.device == LayoutLMDevice.CPU
    assert params.save_last_checkpoint is True
    assert params.constrain_decoding is False
    if validation_only:
        pipeline.run_validation.assert_called_once_with()
        pipeline.run.assert_not_called()
    else:
        pipeline.run.assert_called_once_with()


def test_train_mt5_validates_values_before_pipeline(settings, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(mt5_pipeline_module, "MT5TrainingPipeline", factory)
    args = cli.build_parser(settings).parse_args(["train", "mt5", "--num-epoch", "0"])
    with pytest.raises(ValidationError):
        args.handler(args, settings)
    factory.assert_not_called()


@pytest.mark.parametrize("custom_comparison_path", [False, True])
def test_evaluate_mt5_guards_and_validation_dispatch(
    settings, tmp_path, monkeypatch, custom_comparison_path
):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    checkpoint = source_dir / "best.pt"
    checkpoint.touch()
    (source_dir / "processor").mkdir()
    for argv in (
        ["--validation-only", "--publish-clearml"],
        ["--validation-only", "--overfit"],
        ["--compare-validation", "baseline"],
    ):
        with pytest.raises(ValueError, match="validation-only"):
            cli.main(
                [
                    "evaluate",
                    "mt5",
                    "--checkpoint-path",
                    str(checkpoint),
                    "--output-dir",
                    str(tmp_path / "out"),
                    *argv,
                ]
            )
    monkeypatch.setattr(
        checkpoint_module.MT5CheckpointLoader, "read", lambda self, path=None: {}
    )
    monkeypatch.setattr(
        artifacts_module.MT5Artifacts,
        "load_checkpoint",
        lambda self, path=None: {},
    )
    evaluation = Mock()

    def evaluate(*args, **kwargs):
        metrics_path = tmp_path / "out" / "validation_metrics.json"
        metrics_path.write_text('{"split": "validation"}', encoding="utf-8")
        return EvaluationResult(tmp_path / "out" / "best.pt", metrics_path)

    evaluation.eval_validation.side_effect = evaluate

    class FakePipeline:
        def __init__(self, params, processor_dir):
            self.params = params
            self.processor_dir = processor_dir
            self.artifacts = MT5Artifacts.from_params(params)
            self.preprocess_step = Mock()
            self.preprocess_step.prepare_partition.return_value = (
                pd.DataFrame({"document_id": ["doc"]}),
                pd.DataFrame(columns=cast(Any, ["document_id", "reason"])),
            )
            self.loader_step = Mock()
            self.loader_step.create_loader.return_value = "val_loader"
            self.evaluation_step = evaluation

        def load_validation_source(self):
            return pd.DataFrame({"document_id": ["doc"]})

    factory = Mock(side_effect=FakePipeline)
    monkeypatch.setattr(mt5_pipeline_module, "MT5TrainingPipeline", factory)
    report = {"selection_status": "approved", "paired_ci_95": [0.01, 0.02]}
    compare = Mock(return_value=report)
    monkeypatch.setattr(comparison_module, "compare_mt5_validation_runs", compare)
    baseline = tmp_path / "baseline"
    fields = baseline / "diagnostics" / "validation" / "document_fields.csv"
    fields.parent.mkdir(parents=True)
    fields.touch()
    (baseline / "validation_metrics.json").write_text('{"split": "validation"}')
    output = tmp_path / "out"
    report_path = (
        tmp_path / "reports" / "validation.json"
        if custom_comparison_path
        else output / "validation_comparison.json"
    )
    cli.main(
        [
            "evaluate",
            "mt5",
            "--checkpoint-path",
            str(checkpoint),
            "--dataset-path",
            str(tmp_path / "data.parquet"),
            "--output-dir",
            str(tmp_path / "out"),
            "--diagnostic-dir",
            str(tmp_path / "diag"),
            "--validation-only",
            "--num-beams",
            "2",
            "--constrain-decoding",
            "--compare-validation",
            str(baseline),
            *(
                ["--comparison-output", str(report_path)]
                if custom_comparison_path
                else []
            ),
        ]
    )
    evaluation.eval_validation.assert_called_once()
    assert factory.call_args.kwargs["processor_dir"] == (output / "processor").resolve()
    compare.assert_called_once_with(output.resolve(), baseline)
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    metrics = json.loads(
        (output / "validation_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["comparison_path"] == "validation_comparison.json"
    bundled_report = output / metrics["comparison_path"]
    assert json.loads(bundled_report.read_text(encoding="utf-8")) == report
    assert (tmp_path / "out" / "best.pt").is_file()
    assert (tmp_path / "out" / "processor").is_dir()


@pytest.mark.parametrize(
    "options", [["--no-use-official-split"], ["--random-seed", "7"]]
)
def test_evaluate_mt5_rejects_split_overrides_before_loading_held_out_data(
    settings, tmp_path, monkeypatch, options
):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    source = MT5Artifacts(tmp_path / "source")
    checkpoint = {
        "epoch": 2,
        "spatial_mode": "none",
        "multi_page_mode": "head_tail",
        "max_target_length": 192,
        "model_state_dict": {},
    }
    source.save_validation_metrics(
        {
            **checkpoint_identity(checkpoint),
            "split": "validation",
            "generation_evaluated": True,
            "selected_epoch": checkpoint["epoch"],
            "spatial_mode": checkpoint["spatial_mode"],
            "multi_page_mode": checkpoint["multi_page_mode"],
            "max_target_length": checkpoint["max_target_length"],
            "num_beams": 1,
            "constrain_decoding": False,
            "use_official_split": True,
            "split_random_seed": 42,
            "validation_document_ids": [f"{index:04}" for index in range(494)],
            "schema_validity_rate": 1.0,
            "normalized_document_accuracy": 0.2,
        }
    )
    monkeypatch.setattr(
        checkpoint_module.MT5CheckpointLoader, "read", Mock(return_value=checkpoint)
    )
    pipeline = Mock()
    monkeypatch.setattr(mt5_pipeline_module, "MT5TrainingPipeline", pipeline)

    with pytest.raises(ValueError, match="official 494-document validation cohort"):
        cli.main(
            [
                "evaluate",
                "mt5",
                "--checkpoint-path",
                str(source.checkpoint_path),
                *options,
            ]
        )

    pipeline.assert_not_called()


def test_pipeline_mt5_dispatch(settings, monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: Settings(
            _env_file=None, CLEARML_PIPELINE=ClearMLPipelineConfig(_env_file=None)
        ),
    )
    factory = Mock()
    factory.return_value.run.return_value.id = "mt5-pipeline-id"
    monkeypatch.setattr(clearml_pipeline_module, "MT5ClearMLPipeline", factory)
    cli.main(
        [
            "pipeline",
            "mt5",
            "--project",
            "test-project",
            "--execution",
            "agent",
            "--queue",
            "gpu",
            "--dataset-path",
            "data.parquet",
            "--output-dir",
            "out",
            "--checkpoint-path",
            "out/best.pt",
            "--num-epoch",
            "2",
            "--spatial-mode",
            "line_yx",
            "--device",
            "cpu",
        ]
    )
    params, execution = factory.call_args.args
    assert params.num_epoch == 2
    assert params.spatial_mode == MT5SpatialMode.LINE_YX
    assert params.device == LayoutLMDevice.CPU
    assert execution == ClearMLPipelineParams(
        "test-project", PipelineExecution.AGENT, "gpu"
    )
    assert capsys.readouterr().out.strip() == "mt5-pipeline-id"


def test_download_mt5_uses_inference_model_name(tmp_path, monkeypatch, capsys):
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MT5_MODEL_NAME="mt5-custom",
            MODELS_CACHE_DIR=str(tmp_path / "models"),
        ),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    resolved = tmp_path / "models" / "ocr" / "mt5-custom"
    seen = {}

    class FakeCache:
        def __init__(self, root, project):
            seen["root"] = root
            seen["project"] = project

        def resolve(self, name):
            seen["name"] = name

            class Context:
                def __enter__(self):
                    return resolved

                def __exit__(self, *args):
                    return None

            return Context()

    from app.extraction.layoutlm import inference as layoutlm_inference

    monkeypatch.setattr(layoutlm_inference, "ClearMLModelCache", FakeCache)
    cli.main(["models", "download-mt5"])
    assert seen == {
        "root": tmp_path / "models",
        "project": "ocr",
        "name": "mt5-custom",
    }
    assert capsys.readouterr().out.strip() == str(resolved)


def test_predict_mt5_single_and_path_guards(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MT5_MODEL_NAME="mt5-custom",
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE=LayoutLMDevice.AUTO),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    from app.extraction.mt5 import inference as mt5_inference

    factory = Mock()
    service = Mock()
    service.predict_pdf.return_value = {"invoice": {"seller_name": "Acme"}}
    factory.return_value = service
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    output = tmp_path / "result.json"
    trace = tmp_path / "trace.json"
    benchmark = tmp_path / "timings.jsonl"
    raw = tmp_path / "raw.parquet"
    raw.write_text("raw")
    checkpoint = tmp_path / "bundle"
    cli.main(
        [
            "predict",
            "mt5",
            "--pdf",
            str(pdf),
            "--output",
            str(output),
            "--trace-output",
            str(trace),
            "--benchmark-output",
            str(benchmark),
            "--checkpoint-dir",
            str(checkpoint),
            "--docile-raw",
            str(raw),
            "--num-beams",
            "2",
            "--constrain-decoding",
            "--warmup-ocr",
            "--no-cache-images",
            "--device",
            "cpu",
            "--refresh-model",
            "--refresh-ocr",
        ]
    )
    active = factory.call_args.args[0]
    assert active.INFERENCE.MT5_MODEL_NAME == "mt5-custom"
    assert active.INFERENCE.CACHE_IMAGES is False
    assert active.PADDLEOCR.DEVICE == LayoutLMDevice.CPU
    kwargs = factory.call_args.kwargs
    assert kwargs["checkpoint_dir"] == checkpoint
    assert kwargs["docile_raw"] == raw
    assert kwargs["num_beams"] == 2
    assert kwargs["constrain_decoding"] is True
    assert kwargs["refresh_model"] is True
    assert kwargs["refresh_ocr"] is True
    assert "observer" in kwargs
    service.predict_pdf.assert_called_once_with(pdf, trace_output=trace)
    assert json.loads(output.read_text()) == {"invoice": {"seller_name": "Acme"}}
    lines = [json.loads(line) for line in benchmark.read_text().splitlines()]
    assert lines[-1]["record_type"] == "summary"

    factory.reset_mock()
    service.predict_pdf.reset_mock()
    with pytest.raises(ValueError, match="conflicts with an input or cache"):
        cli.main(
            [
                "predict",
                "mt5",
                "--pdf",
                str(pdf),
                "--output",
                str(pdf),
            ]
        )
    factory.assert_not_called()
    existing_trace = tmp_path / "existing.json"
    existing_trace.write_text("existing")
    with pytest.raises(FileExistsError, match="Trace output already exists"):
        cli.main(
            [
                "predict",
                "mt5",
                "--pdf",
                str(pdf),
                "--trace-output",
                str(existing_trace),
            ]
        )
    factory.assert_not_called()


def test_predict_mt5_pdf_text_and_ocr_flags_wire_into_config(tmp_path, monkeypatch):
    for option in (
        "INFERENCE_PDF_TEXT_MODE",
        "INFERENCE_DIGITAL_RENDER_DPI",
        "INFERENCE_DIGITAL_MIN_WORDS",
        "PADDLEOCR_REC_BATCH_SIZE",
        "PADDLEOCR_DET_LIMIT_SIDE_LEN",
        "PADDLEOCR_PRECISION",
    ):
        monkeypatch.delenv(option, raising=False)
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MT5_MODEL_NAME="mt5-custom",
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE=LayoutLMDevice.AUTO),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    from app.extraction.mt5 import inference as mt5_inference

    factory = Mock()
    factory.return_value.predict_pdf.return_value = {"invoice": {"seller_name": "Acme"}}
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    cli.main(
        [
            "predict",
            "mt5",
            "--pdf",
            str(pdf),
            "--pdf-text-mode",
            "ocr_only",
            "--digital-render-dpi",
            "200",
            "--digital-min-words",
            "15",
            "--ocr-rec-batch-size",
            "48",
            "--ocr-det-limit-side-len",
            "1280",
            "--ocr-precision",
            "fp32",
        ]
    )
    active = factory.call_args.args[0]
    assert active.INFERENCE.PDF_TEXT_MODE == PdfTextMode.OCR_ONLY
    assert active.INFERENCE.DIGITAL_RENDER_DPI == 200
    assert active.INFERENCE.DIGITAL_MIN_WORDS == 15
    assert active.PADDLEOCR.REC_BATCH_SIZE == 48
    assert active.PADDLEOCR.DET_LIMIT_SIDE_LEN == 1280
    assert active.PADDLEOCR.PRECISION == "fp32"


def test_predict_mt5_batch_writes_outputs_and_benchmark(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
        ),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    from app.extraction.mt5 import inference as mt5_inference

    factory = Mock()
    service = Mock()
    service.predict_pdf.side_effect = [
        {"document_id": "first"},
        {"document_id": "second"},
    ]
    factory.return_value = service
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    for name in ("first", "second"):
        (pdfs / f"{name}.pdf").write_bytes(b"PDF")
    output_dir = tmp_path / "out"
    trace_dir = tmp_path / "traces"
    benchmark = tmp_path / "timings.jsonl"
    cli.main(
        [
            "predict",
            "mt5",
            "--pdf-dir",
            str(pdfs),
            "--output-dir",
            str(output_dir),
            "--trace-dir",
            str(trace_dir),
            "--benchmark-output",
            str(benchmark),
            "--num-beams",
            "1",
        ]
    )
    assert factory.call_count == 1
    assert service.predict_pdf.call_count == 2
    assert sorted(path.name for path in output_dir.glob("*.json")) == [
        "first.json",
        "second.json",
    ]
    assert service.predict_pdf.call_args_list[0].kwargs["trace_output"] == (
        trace_dir / "first.trace.json"
    )
    lines = [json.loads(line) for line in benchmark.read_text().splitlines()]
    assert lines[-1]["record_type"] == "summary"


@pytest.mark.parametrize(
    "profile,expected_dpi,expected_orientation,expected_det",
    [
        ("server_fast", 300, False, ""),
        ("mobile_fast", 200, False, "PP-OCRv5_mobile_det"),
    ],
)
def test_predict_mt5_ocr_profile_and_explicit_overrides(
    tmp_path, monkeypatch, profile, expected_dpi, expected_orientation, expected_det
):
    for option in (
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_ENABLE_HPI",
        "INFERENCE_RENDER_DPI",
    ):
        monkeypatch.delenv(option, raising=False)
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MT5_MODEL_NAME="mt5-custom",
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE=LayoutLMDevice.AUTO),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    from app.extraction.mt5 import inference as mt5_inference

    factory = Mock()
    service = Mock()
    service.predict_pdf.return_value = {"invoice": {"seller_name": "Acme"}}
    factory.return_value = service
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")

    cli.main(["predict", "mt5", "--pdf", str(pdf), "--ocr-profile", profile])
    active = factory.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == expected_dpi
    assert active.PADDLEOCR.PROFILE == OcrProfile(profile)
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is expected_orientation
    assert active.PADDLEOCR.ENABLE_HPI is True
    assert active.PADDLEOCR.DET_MODEL_NAME == expected_det
    assert active.PADDLEOCR.REC_MODEL_NAME == (
        "PP-OCRv5_mobile_rec" if profile == "mobile_fast" else ""
    )

    factory.reset_mock()
    cli.main(
        [
            "predict",
            "mt5",
            "--pdf",
            str(pdf),
            "--ocr-profile",
            profile,
            "--render-dpi",
            "350",
            "--ocr-textline-orientation",
            "--no-ocr-enable-hpi",
            "--ocr-det-model-name",
            "custom-det",
            "--ocr-rec-model-name",
            "custom-rec",
        ]
    )
    overridden = factory.call_args.args[0]
    assert overridden.INFERENCE.RENDER_DPI == 350
    assert overridden.PADDLEOCR.USE_TEXTLINE_ORIENTATION is True
    assert overridden.PADDLEOCR.ENABLE_HPI is False
    assert overridden.PADDLEOCR.DET_MODEL_NAME == "custom-det"
    assert overridden.PADDLEOCR.REC_MODEL_NAME == "custom-rec"


_LEGACY_DOTENV = {
    "PADDLEOCR_PROFILE": "default",
    "PADDLEOCR_USE_TEXTLINE_ORIENTATION": "true",
    "PADDLEOCR_DET_MODEL_NAME": "",
    "PADDLEOCR_REC_MODEL_NAME": "",
    "PADDLEOCR_ENABLE_HPI": "false",
    "INFERENCE_RENDER_DPI": "300",
}


def _write_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    values: dict[str, str],
    *,
    promote: bool = False,
) -> None:
    """Write a test dotenv file and optionally export it like uv."""
    for key in values:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    if promote:
        for key, value in values.items():
            monkeypatch.setenv(key, value)


@pytest.mark.parametrize(
    ("profile", "expected_dpi", "expected_det", "expected_rec"),
    [
        ("mobile_fast", 200, "PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"),
        ("server_fast", 300, "", ""),
    ],
)
@pytest.mark.parametrize("promote", [False, True], ids=["dotenv", "promoted"])
def test_predict_mt5_profile_beats_legacy_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    expected_dpi: int,
    expected_det: str,
    expected_rec: str,
    promote: bool,
) -> None:
    from app.extraction.mt5 import inference as mt5_inference

    _write_dotenv(tmp_path, monkeypatch, _LEGACY_DOTENV, promote=promote)
    settings = Settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    factory = Mock()
    factory.return_value.predict_pdf.return_value = {}
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    cli.main(["predict", "mt5", "--pdf", str(pdf), "--ocr-profile", profile])
    active = factory.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == expected_dpi
    assert active.PADDLEOCR.PROFILE == OcrProfile(profile)
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is False
    assert active.PADDLEOCR.ENABLE_HPI is True
    assert active.PADDLEOCR.DET_MODEL_NAME == expected_det
    assert active.PADDLEOCR.REC_MODEL_NAME == expected_rec


def test_predict_mt5_caller_env_overrides_implicit_fast_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.extraction.mt5 import inference as mt5_inference

    values = {
        **_LEGACY_DOTENV,
        "PADDLEOCR_PROFILE": "mobile_fast",
        "INFERENCE_RENDER_DPI": "340",
    }
    _write_dotenv(tmp_path, monkeypatch, values)
    monkeypatch.setenv("INFERENCE_RENDER_DPI", "320")
    monkeypatch.setenv("PADDLEOCR_ENABLE_HPI", "false")
    monkeypatch.setenv("PADDLEOCR_DET_MODEL_NAME", "custom-det")
    monkeypatch.setenv("PADDLEOCR_REC_MODEL_NAME", "custom-rec")
    monkeypatch.setenv("PADDLEOCR_USE_TEXTLINE_ORIENTATION", "true")
    settings = Settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    factory = Mock()
    factory.return_value.predict_pdf.return_value = {}
    monkeypatch.setattr(mt5_inference.MT5InferenceService, "from_settings", factory)
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"PDF")
    cli.main(["predict", "mt5", "--pdf", str(pdf)])
    active = factory.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == 320
    assert active.PADDLEOCR.PROFILE == OcrProfile.MOBILE_FAST
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is True
    assert active.PADDLEOCR.ENABLE_HPI is False
    assert active.PADDLEOCR.DET_MODEL_NAME == "custom-det"
    assert active.PADDLEOCR.REC_MODEL_NAME == "custom-rec"
