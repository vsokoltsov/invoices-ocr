"""Verify inference options and output paths at the CLI entry point."""

import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from app.aggregates.layoutlm.params import LayoutLMDevice
from app.config import InferenceConfig, PaddleOCRConfig, Settings
from app.detection.paddleocr import OcrProfile, PdfTextMode
from app.extraction.layoutlm import inference
from commands import cli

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


def _write_staging_bundle(tmp_path: Path) -> tuple[Path, list[str]]:
    """Create a DocILE bundle with train vendors and held-out validation rows."""
    bundle = tmp_path / "bundle"
    (bundle / "pdfs").mkdir(parents=True)
    rows = []
    document_ids = [f"train_{index:02d}" for index in range(12)]
    document_ids += [f"heldout_{index:02d}" for index in range(2)]
    for index, document_id in enumerate(document_ids):
        if document_id.startswith("train"):
            split = "train"
            seller = "Alpha" if index % 2 == 0 else "Beta"
        else:
            split = "val"
            seller = "HeldOut"
        rows.append(
            {
                "document_id": document_id,
                "split": split,
                "json_data": json.dumps(
                    {"invoice": {"seller_name": {"value": seller}}}
                ),
            }
        )
        (bundle / "pdfs" / f"{document_id}.pdf").write_bytes(b"%PDF")
    pd.DataFrame(rows).to_parquet(bundle / "raw.parquet", index=False)
    return bundle, document_ids


def test_datasets_stage_pdfs_stages_only_internal_validation_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.datasets.split import DatasetsSplit

    bundle, _ = _write_staging_bundle(tmp_path)
    frame = pd.read_parquet(
        bundle / "raw.parquet", columns=["document_id", "split", "json_data"]
    )
    partitions = DatasetsSplit.from_source(
        frame, random_seed=42, use_official_split=True
    )
    expected = {f"{value}.pdf" for value in partitions.val["document_id"]}
    held_out = {f"{value}.pdf" for value in partitions.test["document_id"]}
    assert expected and held_out and expected.isdisjoint(held_out)

    output = tmp_path / "val_pdfs"
    output.mkdir()
    (output / "stale.pdf").write_bytes(b"stale")
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    cli.main(
        [
            "datasets",
            "stage-pdfs",
            "--bundle-dir",
            str(bundle),
            "--split",
            "val",
            "--output-dir",
            str(output),
        ]
    )

    assert Path(capsys.readouterr().out.strip()) == output
    staged = {path.name for path in output.glob("*.pdf")}
    assert staged == expected
    assert "stale.pdf" not in staged
    assert staged.isdisjoint(held_out)
    for name in staged:
        path = output / name
        assert path.is_symlink()
        assert path.resolve() == (bundle / "pdfs" / name).resolve()


def test_stage_docile_split_pdfs_accepts_bundle_without_split_column(
    tmp_path: Path,
) -> None:
    from app.datasets.docile.staging import stage_docile_split_pdfs

    bundle, document_ids = _write_staging_bundle(tmp_path)
    frame = pd.read_parquet(bundle / "raw.parquet").drop(columns=["split"])
    frame.to_parquet(bundle / "raw.parquet", index=False)
    output = stage_docile_split_pdfs(bundle, "val", tmp_path / "val_no_split")
    staged = {path.name for path in output.glob("*.pdf")}
    assert staged
    assert staged <= {f"{document_id}.pdf" for document_id in document_ids}


@pytest.mark.parametrize(
    (
        "profile",
        "expected_dpi",
        "expected_orientation",
        "expected_hpi",
        "expected_det",
        "expected_rec",
    ),
    [
        pytest.param(
            "default",
            300,
            True,
            False,
            "",
            "",
            id="default",
        ),
        pytest.param(
            "server_fast",
            300,
            False,
            True,
            "",
            "",
            id="server-fast",
        ),
        pytest.param(
            "mobile_fast",
            200,
            False,
            True,
            "PP-OCRv5_mobile_det",
            "PP-OCRv5_mobile_rec",
            id="mobile-fast",
        ),
    ],
)
def test_predict_layoutlm_ocr_profile_resolves_defaults_and_cli_overrides(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: str,
    expected_dpi: int,
    expected_orientation: bool,
    expected_hpi: bool,
    expected_det: str,
    expected_rec: str,
) -> None:
    for option in (
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_ENABLE_HPI",
        "INFERENCE_RENDER_DPI",
    ):
        monkeypatch.delenv(option, raising=False)
    pdf = tmp_path / "invoice.pdf"

    cli.main(
        [
            "predict",
            "layoutlm",
            "--pdf",
            str(pdf),
            "--ocr-profile",
            profile,
        ]
    )
    config = service.call_args.args[0]
    assert config.INFERENCE.RENDER_DPI == expected_dpi
    assert config.PADDLEOCR.PROFILE == OcrProfile(profile)
    assert config.PADDLEOCR.USE_TEXTLINE_ORIENTATION is expected_orientation
    assert config.PADDLEOCR.ENABLE_HPI is expected_hpi
    assert config.PADDLEOCR.DET_MODEL_NAME == expected_det
    assert config.PADDLEOCR.REC_MODEL_NAME == expected_rec

    service.reset_mock()
    cli.main(
        [
            "predict",
            "layoutlm",
            "--pdf",
            str(pdf),
            "--ocr-profile",
            profile,
            "--render-dpi",
            "320",
            "--ocr-textline-orientation",
            "--no-ocr-enable-hpi",
            "--ocr-det-model-name",
            "custom-det",
            "--ocr-rec-model-name",
            "custom-rec",
        ]
    )
    overridden = service.call_args.args[0]
    assert overridden.INFERENCE.RENDER_DPI == 320
    assert overridden.PADDLEOCR.USE_TEXTLINE_ORIENTATION is True
    assert overridden.PADDLEOCR.ENABLE_HPI is False
    assert overridden.PADDLEOCR.DET_MODEL_NAME == "custom-det"
    assert overridden.PADDLEOCR.REC_MODEL_NAME == "custom-rec"


@pytest.mark.parametrize(
    ("role", "settings_kwargs", "arguments", "expected"),
    [
        pytest.param(
            "items",
            {},
            ["--model-name", "explicit-items"],
            "explicit-items",
            id="explicit-model-name",
        ),
        pytest.param(
            "items",
            {"ITEMS_MODEL_NAME": "configured-items"},
            [],
            "configured-items",
            id="configured-items-name",
        ),
        pytest.param(
            "items",
            {"MODEL_NAME": "fallback-items", "ITEMS_MODEL_NAME": ""},
            [],
            "fallback-items",
            id="model-name-fallback",
        ),
        pytest.param(
            "body",
            {"BODY_MODEL_NAME": ""},
            [],
            "layoutlmv3-body-best",
            id="body-default",
        ),
    ],
)
def test_download_layoutlm_bundle_resolves_model_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    role: str,
    settings_kwargs: dict[str, str],
    arguments: list[str],
    expected: str,
) -> None:
    from app.extraction.layoutlm import inference as layoutlm_inference

    inference_config = InferenceConfig(
        _env_file=None,
        MODELS_CACHE_DIR=str(tmp_path / "models"),
        MODEL_NAME=settings_kwargs.get("MODEL_NAME", "layoutlmv3-body-best"),
        BODY_MODEL_NAME=settings_kwargs.get("BODY_MODEL_NAME", ""),
        ITEMS_MODEL_NAME=settings_kwargs.get("ITEMS_MODEL_NAME", ""),
    )
    settings = Settings(_env_file=None, INFERENCE=inference_config)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    seen: dict[str, str] = {}
    resolved = tmp_path / "models" / "bundle"

    class FakeCache:
        def __init__(self, root, project):
            seen["root"] = str(root)
            seen["project"] = project

        def resolve(self, name):
            seen["name"] = name

            class Context:
                def __enter__(self):
                    return resolved

                def __exit__(self, *args):
                    return None

            return Context()

    monkeypatch.setattr(layoutlm_inference, "ClearMLModelCache", FakeCache)
    cli.main(["models", "download-layoutlm", role, *arguments])
    assert seen["name"] == expected
    assert capsys.readouterr().out.strip() == str(resolved)


@pytest.mark.parametrize(
    ("profile", "expected_dpi", "expected_det", "expected_rec"),
    [
        ("mobile_fast", 200, "PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"),
        ("server_fast", 300, "", ""),
    ],
)
@pytest.mark.parametrize("promote", [False, True], ids=["dotenv", "promoted"])
def test_predict_layoutlm_profile_beats_legacy_dotenv(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: str,
    expected_dpi: int,
    expected_det: str,
    expected_rec: str,
    promote: bool,
) -> None:
    _write_dotenv(tmp_path, monkeypatch, _LEGACY_DOTENV, promote=promote)
    settings = Settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    cli.main(
        [
            "predict",
            "layoutlm",
            "--pdf",
            str(tmp_path / "invoice.pdf"),
            "--ocr-profile",
            profile,
        ]
    )
    active = service.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == expected_dpi
    assert active.PADDLEOCR.PROFILE == OcrProfile(profile)
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is False
    assert active.PADDLEOCR.ENABLE_HPI is True
    assert active.PADDLEOCR.DET_MODEL_NAME == expected_det
    assert active.PADDLEOCR.REC_MODEL_NAME == expected_rec


@pytest.mark.parametrize(
    (
        "dotenv_profile",
        "cli_profile",
        "expected_dpi",
        "expected_profile",
        "expected_orientation",
        "expected_hpi",
    ),
    [
        pytest.param(
            "mobile_fast",
            None,
            200,
            OcrProfile.MOBILE_FAST,
            False,
            True,
            id="implicit-mobile",
        ),
        pytest.param(
            "server_fast",
            None,
            300,
            OcrProfile.SERVER_FAST,
            False,
            True,
            id="implicit-server",
        ),
        pytest.param(
            "default", None, 340, OcrProfile.DEFAULT, True, False, id="implicit-default"
        ),
        pytest.param(
            "mobile_fast",
            "default",
            300,
            OcrProfile.DEFAULT,
            True,
            False,
            id="explicit-default",
        ),
        pytest.param(
            "mobile_fast",
            "server_fast",
            300,
            OcrProfile.SERVER_FAST,
            False,
            True,
            id="explicit-server",
        ),
        pytest.param(
            "mobile_fast",
            "mobile_fast",
            200,
            OcrProfile.MOBILE_FAST,
            False,
            True,
            id="explicit-mobile",
        ),
    ],
)
def test_predict_layoutlm_profile_and_dotenv_dpi_precedence(
    service: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dotenv_profile: str,
    cli_profile: str | None,
    expected_dpi: int,
    expected_profile: OcrProfile,
    expected_orientation: bool,
    expected_hpi: bool,
) -> None:
    values = {
        **_LEGACY_DOTENV,
        "PADDLEOCR_PROFILE": dotenv_profile,
        "INFERENCE_RENDER_DPI": "340",
    }
    _write_dotenv(tmp_path, monkeypatch, values)
    settings = Settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    options = ["predict", "layoutlm", "--pdf", str(tmp_path / "invoice.pdf")]
    if cli_profile is not None:
        options.extend(["--ocr-profile", cli_profile])
    cli.main(options)
    active = service.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == expected_dpi
    assert active.PADDLEOCR.PROFILE == expected_profile
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is expected_orientation
    assert active.PADDLEOCR.ENABLE_HPI is expected_hpi


def test_predict_layoutlm_caller_env_overrides_implicit_fast_profile(
    service: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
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
    cli.main(["predict", "layoutlm", "--pdf", str(tmp_path / "invoice.pdf")])
    active = service.call_args.args[0]
    assert active.INFERENCE.RENDER_DPI == 320
    assert active.PADDLEOCR.PROFILE == OcrProfile.MOBILE_FAST
    assert active.PADDLEOCR.USE_TEXTLINE_ORIENTATION is True
    assert active.PADDLEOCR.ENABLE_HPI is False
    assert active.PADDLEOCR.DET_MODEL_NAME == "custom-det"
    assert active.PADDLEOCR.REC_MODEL_NAME == "custom-rec"


@pytest.mark.parametrize(
    ("profile", "expected_det", "expected_rec"),
    [
        ("mobile_fast", "PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"),
        ("server_fast", "", ""),
    ],
)
@pytest.mark.parametrize("promote", [False, True], ids=["dotenv", "promoted"])
def test_download_paddleocr_profile_beats_legacy_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    expected_det: str,
    expected_rec: str,
    promote: bool,
) -> None:
    from app.detection.paddleocr import PaddleOCRDetector

    _write_dotenv(tmp_path, monkeypatch, _LEGACY_DOTENV, promote=promote)
    settings = Settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    configs: list[PaddleOCRConfig] = []
    monkeypatch.setattr(
        PaddleOCRDetector,
        "download_models",
        lambda self: configs.append(self.config),
    )
    cli.main(
        [
            "models",
            "download-paddleocr",
            "--ocr-profile",
            profile,
            "--device",
            "cpu",
        ]
    )
    active = configs[-1]
    assert active.PROFILE == OcrProfile(profile)
    assert active.USE_TEXTLINE_ORIENTATION is False
    assert active.ENABLE_HPI is True
    assert active.DET_MODEL_NAME == expected_det
    assert active.REC_MODEL_NAME == expected_rec


def test_env_sample_parses_and_comments_profile_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_path = Path(__file__).resolve().parents[2] / ".env.sample"
    text = sample_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for line in (
        "PADDLEOCR_PROFILE=default",
        "# PADDLEOCR_USE_TEXTLINE_ORIENTATION=true",
        "# PADDLEOCR_DET_MODEL_NAME=",
        "# PADDLEOCR_REC_MODEL_NAME=",
        "# PADDLEOCR_ENABLE_HPI=false",
        "# INFERENCE_RENDER_DPI=300",
    ):
        assert line in lines
    assert "Uncommenting any profile-managed field overrides PADDLEOCR_PROFILE." in text
    for key in _LEGACY_DOTENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(text, encoding="utf-8")
    settings = Settings()
    assert settings.PADDLEOCR.PROFILE == OcrProfile.DEFAULT
    assert settings.PADDLEOCR.USE_TEXTLINE_ORIENTATION is True
    assert settings.PADDLEOCR.ENABLE_HPI is False
    assert settings.PADDLEOCR.DET_MODEL_NAME == ""
    assert settings.PADDLEOCR.REC_MODEL_NAME == ""
    assert settings.INFERENCE.RENDER_DPI == 300


def test_models_download_paddleocr_resolves_profile_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.detection.paddleocr import PaddleOCRDetector

    for option in (
        "PADDLEOCR_PROFILE",
        "PADDLEOCR_USE_TEXTLINE_ORIENTATION",
        "PADDLEOCR_DET_MODEL_NAME",
        "PADDLEOCR_REC_MODEL_NAME",
        "PADDLEOCR_ENABLE_HPI",
        "PADDLEOCR_DEVICE",
    ):
        monkeypatch.delenv(option, raising=False)
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE=LayoutLMDevice.AUTO,
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE=LayoutLMDevice.AUTO),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    configs: list[PaddleOCRConfig] = []
    monkeypatch.setattr(
        PaddleOCRDetector,
        "download_models",
        lambda self: configs.append(self.config),
    )

    cli.main(
        [
            "models",
            "download-paddleocr",
            "--ocr-profile",
            "mobile_fast",
            "--device",
            "cpu",
        ]
    )
    mobile = configs[-1]
    assert mobile.PROFILE == OcrProfile.MOBILE_FAST
    assert mobile.DET_MODEL_NAME == "PP-OCRv5_mobile_det"
    assert mobile.REC_MODEL_NAME == "PP-OCRv5_mobile_rec"
    assert mobile.USE_TEXTLINE_ORIENTATION is False
    assert mobile.ENABLE_HPI is True
    assert mobile.DEVICE == LayoutLMDevice.CPU

    cli.main(
        [
            "models",
            "download-paddleocr",
            "--ocr-profile",
            "mobile_fast",
            "--ocr-det-model-name",
            "custom-det",
            "--ocr-rec-model-name",
            "custom-rec",
            "--ocr-textline-orientation",
            "--no-ocr-enable-hpi",
            "--ocr-device",
            "cpu",
        ]
    )
    overridden = configs[-1]
    assert overridden.DET_MODEL_NAME == "custom-det"
    assert overridden.REC_MODEL_NAME == "custom-rec"
    assert overridden.USE_TEXTLINE_ORIENTATION is True
    assert overridden.ENABLE_HPI is False
    assert overridden.DEVICE == LayoutLMDevice.CPU
