"""Verify inference options and output paths at the CLI entry point."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.config import InferenceConfig, PaddleOCRConfig, Settings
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
