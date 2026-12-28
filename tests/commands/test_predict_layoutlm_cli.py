"""Verify inference options and output paths at the CLI entry point."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.config import InferenceConfig, PaddleOCRConfig, Settings
from app.detection.paddleocr import PdfTextMode
from app.extraction.layoutlm import inference
from commands import cli


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Capture service options without loading OCR or model weights."""

    def predict(pdf: Path, *, trace_output: Path | None) -> dict:
        """Simulate a runtime that also logs to stdout."""
        print("runtime diagnostic")
        return {"items": [], "name": "Café"}

    factory = Mock()
    factory.return_value.predict_pdf.side_effect = predict
    monkeypatch.setattr(inference.LayoutLMInferenceService, "from_settings", factory)
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            INFERENCE=InferenceConfig(_env_file=None),
            PADDLEOCR=PaddleOCRConfig(_env_file=None),
        ),
    )
    return factory


@pytest.mark.parametrize(
    ("env_dpi", "override", "expected_dpi"),
    [(None, False, 300), ("350", False, 350), ("350", True, 450)],
)
def test_prediction_settings_and_output(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    env_dpi: str | None,
    override: bool,
    expected_dpi: int,
) -> None:
    monkeypatch.setenv("INFERENCE_MODEL_NAME", "single")
    monkeypatch.setenv("INFERENCE_BODY_MODEL_NAME", "body")
    monkeypatch.setenv("INFERENCE_ITEMS_MODEL_NAME", "items")
    for option in (
        "INFERENCE_RENDER_DPI",
        "INFERENCE_CACHE_DIR",
        "INFERENCE_MODELS_CACHE_DIR",
    ):
        monkeypatch.delenv(option, raising=False)
    pdf = tmp_path / "invoice.pdf"
    output = tmp_path / "result.json"
    checkpoint = tmp_path / "checkpoint"
    trace = tmp_path / "trace.json"
    options = ["predict", "layoutlm", "--pdf", str(pdf)]
    if env_dpi is not None:
        monkeypatch.setenv("INFERENCE_RENDER_DPI", env_dpi)
    if override:
        options.extend(
            [
                "--render-dpi",
                "450",
                "--checkpoint-dir",
                str(checkpoint),
                "--output",
                str(output),
                "--trace-output",
                str(trace),
                "--refresh-model",
                "--refresh-ocr",
            ]
        )
    cli.main(options)
    settings = service.call_args.args[0]
    assert settings.INFERENCE.MODEL_NAME == "single"
    assert settings.INFERENCE.BODY_MODEL_NAME == "body"
    assert settings.INFERENCE.ITEMS_MODEL_NAME == "items"
    assert settings.INFERENCE.RENDER_DPI == expected_dpi
    assert service.call_args.kwargs == {
        "checkpoint_dir": checkpoint if override else None,
        "docile_raw": None,
        "refresh_model": override,
        "refresh_ocr": override,
    }
    service.return_value.predict_pdf.assert_called_once_with(
        pdf, trace_output=trace if override else None
    )
    stdout, stderr = capsys.readouterr()
    assert stderr == "runtime diagnostic\n"
    assert json.loads(output.read_text(encoding="utf-8") if override else stdout) == {
        "items": [],
        "name": "Café",
    }
    if override:
        assert stdout == ""


@pytest.mark.parametrize(
    ("alias", "error"),
    [
        ("pdf", "conflicts with an input or cache"),
        ("checkpoint", "conflicts with an input or cache"),
        ("cache", "conflicts with an input or cache"),
        ("raw", "conflicts with an input or cache"),
        ("trace", "must be different files"),
        ("trace_alias", "must be different files"),
    ],
)
def test_prediction_output_conflicts(
    service: Mock, tmp_path: Path, alias: str, error: str
) -> None:
    pdf = tmp_path / "invoice.pdf"
    raw = tmp_path / "raw.parquet"
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "checkpoint"
    trace = tmp_path / "trace.json"
    pdf.write_text("input")
    raw.write_text("OCR")
    output = {
        "pdf": tmp_path / "pdf-hardlink",
        "checkpoint": checkpoint / "best.pt",
        "cache": cache / "result.json",
        "raw": raw,
        "trace": trace,
        "trace_alias": trace / "nested.json",
    }[alias]
    if alias == "pdf":
        output.hardlink_to(pdf)
    with pytest.raises(ValueError, match=error):
        cli.main(
            [
                "predict",
                "layoutlm",
                "--pdf",
                str(pdf),
                "--checkpoint-dir",
                str(checkpoint),
                "--cache-dir",
                str(cache),
                "--docile-raw",
                str(raw),
                "--output",
                str(output),
                "--trace-output",
                str(trace),
            ]
        )
    service.assert_not_called()
    assert pdf.read_text() == "input"


def test_full_invoice_loads_both_default_bundles(
    service: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("INFERENCE_BODY_MODEL_NAME", "")
    monkeypatch.setenv("INFERENCE_ITEMS_MODEL_NAME", "")
    cli.main(
        [
            "predict",
            "layoutlm",
            "--full-invoice",
            "--pdf",
            str(tmp_path / "invoice.pdf"),
        ]
    )
    config = service.call_args.args[0].INFERENCE
    assert config.BODY_MODEL_NAME == "layoutlmv3-body-best"
    assert config.ITEMS_MODEL_NAME == "layoutlmv3-items-best"


def test_warm_batch_uses_one_service_and_writes_benchmark(
    service: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for option in (
        "INFERENCE_MODEL_NAME",
        "INFERENCE_BODY_MODEL_NAME",
        "INFERENCE_ITEMS_MODEL_NAME",
    ):
        monkeypatch.delenv(option, raising=False)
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
            "layoutlm",
            "--pdf-dir",
            str(pdfs),
            "--output-dir",
            str(output_dir),
            "--trace-dir",
            str(trace_dir),
            "--benchmark-output",
            str(benchmark),
        ]
    )
    assert service.call_count == 1
    assert service.return_value.predict_pdf.call_count == 2
    assert sorted(path.name for path in output_dir.glob("*.json")) == [
        "first.json",
        "second.json",
    ]
    lines = [json.loads(line) for line in benchmark.read_text().splitlines()]
    assert lines[-1]["record_type"] == "summary"


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (["--output", "out.json"], "multiple PDFs"),
        (["--trace-output", "trace.json"], "multiple PDFs"),
    ],
)
def test_batch_rejects_single_output_options(
    service: Mock, tmp_path: Path, extra: list[str], error: str
) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    with pytest.raises(ValueError, match=error):
        cli.main(
            [
                "predict",
                "layoutlm",
                "--pdf",
                str(first),
                "--pdf",
                str(second),
                "--output-dir",
                str(tmp_path / "out"),
                *extra,
            ]
        )
    service.assert_not_called()


def test_benchmark_output_conflicts_with_existing_file(
    service: Mock, tmp_path: Path
) -> None:
    pdf = tmp_path / "invoice.pdf"
    benchmark = tmp_path / "timings.jsonl"
    benchmark.write_text("existing")
    with pytest.raises(FileExistsError, match="already exists"):
        cli.main(
            [
                "predict",
                "layoutlm",
                "--pdf",
                str(pdf),
                "--benchmark-output",
                str(benchmark),
            ]
        )
    service.assert_not_called()


@pytest.mark.parametrize(
    ("ocr_env", "ocr_cli", "expected_ocr"),
    [
        (None, None, "cuda"),
        ("cpu", None, "cpu"),
        (None, "cpu", "cpu"),
    ],
)
def test_device_propagates_to_auto_ocr_and_explicit_overrides_win(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ocr_env: str | None,
    ocr_cli: str | None,
    expected_ocr: str,
) -> None:
    monkeypatch.delenv("PADDLEOCR_DEVICE", raising=False)
    monkeypatch.delenv("INFERENCE_DEVICE", raising=False)
    if ocr_env is not None:
        monkeypatch.setenv("PADDLEOCR_DEVICE", ocr_env)
    options = [
        "predict",
        "layoutlm",
        "--pdf",
        str(tmp_path / "invoice.pdf"),
        "--device",
        "cuda",
    ]
    if ocr_cli is not None:
        options.extend(["--ocr-device", ocr_cli])

    cli.main(options)

    config = service.call_args.args[0]
    assert config.INFERENCE.DEVICE == "cuda"
    assert config.PADDLEOCR.DEVICE == expected_ocr


def test_runtime_and_ocr_flags_wire_into_config(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for option in (
        "INFERENCE_CACHE_IMAGES",
        "INFERENCE_WARMUP_OCR",
        "INFERENCE_USE_FP16",
        "INFERENCE_PDF_TEXT_MODE",
        "INFERENCE_DIGITAL_RENDER_DPI",
        "INFERENCE_DIGITAL_MIN_WORDS",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_ENABLE_HPI",
        "PADDLEOCR_REC_BATCH_SIZE",
        "PADDLEOCR_DET_LIMIT_SIDE_LEN",
        "PADDLEOCR_PRECISION",
    ):
        monkeypatch.delenv(option, raising=False)
    cli.main(
        [
            "predict",
            "layoutlm",
            "--pdf",
            str(tmp_path / "invoice.pdf"),
            "--no-cache-images",
            "--warmup-ocr",
            "--no-fp16",
            "--no-ocr-textline-orientation",
            "--ocr-det-model-name",
            "PP-OCRv5_mobile_det",
            "--ocr-rec-model-name",
            "PP-OCRv5_mobile_rec",
            "--ocr-enable-hpi",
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

    config = service.call_args.args[0]
    assert config.INFERENCE.CACHE_IMAGES is False
    assert config.INFERENCE.WARMUP_OCR is True
    assert config.INFERENCE.USE_FP16 is False
    assert config.INFERENCE.PDF_TEXT_MODE == PdfTextMode.OCR_ONLY
    assert config.INFERENCE.DIGITAL_RENDER_DPI == 200
    assert config.INFERENCE.DIGITAL_MIN_WORDS == 15
    assert config.PADDLEOCR.USE_TEXTLINE_ORIENTATION is False
    assert config.PADDLEOCR.DET_MODEL_NAME == "PP-OCRv5_mobile_det"
    assert config.PADDLEOCR.REC_MODEL_NAME == "PP-OCRv5_mobile_rec"
    assert config.PADDLEOCR.ENABLE_HPI is True
    assert config.PADDLEOCR.REC_BATCH_SIZE == 48
    assert config.PADDLEOCR.DET_LIMIT_SIDE_LEN == 1280
    assert config.PADDLEOCR.PRECISION == "fp32"
