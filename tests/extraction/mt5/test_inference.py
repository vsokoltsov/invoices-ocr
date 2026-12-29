import json
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pymupdf
import pytest
import torch
from PIL import Image
from transformers import PreTrainedTokenizerFast

from app.aggregates.mt5.params import MT5MultiPageMode
from app.config import InferenceConfig, PaddleOCRConfig, Settings
from app.detection.paddleocr import (
    DetectedPage,
    DetectedWord,
    OcrProfile,
    PdfPageCache,
)
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.benchmark import (
    DocumentTimingTracker,
    JsonlBenchmarkObserver,
)
from app.extraction.mt5 import inference as inference_module
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.dataset import MT5DataCollator, MT5InvoiceDataset
from app.extraction.mt5.model import GeneratedMT5Output


def _pdf(path: Path, pages: int = 1) -> None:
    with pymupdf.open() as document:
        for index in range(pages):
            page = document.new_page(width=144, height=144)
            page.insert_text((20, 40), f"Invoice page {index + 1}")
        document.save(path)


def _build_bundle(
    tmp_path: Path,
    mt5_tokenizer: PreTrainedTokenizerFast,
    *,
    max_source_length: int = 64,
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL,
) -> Path:
    from transformers import MT5Config, MT5ForConditionalGeneration

    from app.extraction.mt5 import model as mt5_model

    config = MT5Config(
        vocab_size=len(mt5_tokenizer),
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=mt5_tokenizer.pad_token_id,
        eos_token_id=mt5_tokenizer.eos_token_id,
        decoder_start_token_id=mt5_tokenizer.pad_token_id,
    )
    generator = mt5_model.MT5FieldGenerator(
        model_name="local-tiny",
        tokenizer=mt5_tokenizer,
        precision="fp32",
        backbone=MT5ForConditionalGeneration(config),
        field_to_entity=FIELD_TO_ENTITY,
    )
    artifacts = MT5Artifacts(
        output_dir=tmp_path / "bundle",
        checkpoint_path=tmp_path / "bundle" / "best.pt",
    )
    artifacts.prepare()
    artifacts.save_processor(mt5_tokenizer)
    MT5CheckpointLoader(artifacts).save(
        generator,
        epoch=1,
        score=0.5,
        max_source_length=max_source_length,
        max_target_length=128,
        multi_page_mode=multi_page_mode,
        spatial_mode="none",
        num_beams=1,
        constrain_decoding=False,
        field_to_entity=FIELD_TO_ENTITY,
    )
    return artifacts.output_dir


def _prediction_text():
    return MT5TargetCodec.encode(
        {
            "invoice": {
                "client_address": {"value": "1 Main St"},
                "client_name": {"value": "Buyer Inc"},
                "seller_address": {"value": "2 Side Rd"},
                "seller_name": {"value": "Acme"},
                "invoice_number": {"value": "INV-1"},
                "invoice_date": {"value": "2024-01-02"},
            },
            "payment_instructions": {"account_number": {"value": "GB12"}},
            "subtotal": {"tax": {"value": "10.00"}, "total": {"value": "$ 100.00"}},
        }
    )


def test_inference_service_extracts_fields_blank_and_benchmarks(
    mt5_tokenizer, tmp_path, monkeypatch
):
    bundle = _build_bundle(tmp_path, mt5_tokenizer)
    normal_pdf = tmp_path / "invoice.pdf"
    blank_pdf = tmp_path / "blank.pdf"
    _pdf(normal_pdf)
    _pdf(blank_pdf)

    page = DetectedPage(
        0,
        144,
        144,
        300,
        (
            DetectedWord("Acme", (0.1, 0.1, 0.3, 0.2), 0, 0.95),
            DetectedWord("100.00", (0.5, 0.5, 0.8, 0.6), 0, 0.95),
        ),
    )
    blank = DetectedPage(0, 144, 144, 300, ())
    detect = Mock(side_effect=[(page,), (blank,)])
    monkeypatch.setattr(inference_module.PaddleOCRDetector, "detect_rendered", detect)
    target = _prediction_text()

    def fake_generate(
        tokenizer: PreTrainedTokenizerFast,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> GeneratedMT5Output:
        batch = input_ids.shape[0]
        field_scores = {field: 0.9 for field in FIELD_TO_ENTITY}
        return GeneratedMT5Output(
            texts=[target] * batch,
            token_ids=[[1]] * batch,
            sequence_scores=[0.9] * batch,
            field_scores=[dict(field_scores) for _ in range(batch)],
        )

    generate = Mock(side_effect=fake_generate)
    monkeypatch.setattr(inference_module.MT5FieldGenerator, "generate", generate)
    benchmark = tmp_path / "timings.jsonl"
    observer = JsonlBenchmarkObserver(benchmark)
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MT5_MODEL_NAME="mt5-body-best",
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            RENDER_DPI=300,
            DEVICE="cpu",
            CACHE_IMAGES=False,
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE="cpu"),
    )
    service = inference_module.MT5InferenceService.from_settings(
        settings,
        checkpoint_dir=bundle,
        observer=observer,
    )
    trace = tmp_path / "trace.json"
    result = service.predict_pdf(normal_pdf, trace_output=trace)
    assert result["invoice"]["seller_name"] == "Acme"
    assert result["invoice"]["invoice_number"] == "INV-1"
    assert result["payment_instructions"]["account_number"] == "GB12"
    assert result["subtotal"]["total"] == "100.00"
    assert result["subtotal"]["currency"] == "$"
    assert result["metadata"]["prediction_contract"] == "mt5-inference-v2"
    assert result["metadata"]["schema_valid"] is True
    trace_payload = json.loads(trace.read_text())
    assert trace_payload["prediction_contract"] == "mt5-inference-v2"
    assert trace_payload["ocr"]["source"] == "paddleocr"
    assert trace_payload["prompts"]
    assert trace_payload["raw_generated"][0]["text"]
    assert trace_payload["schema_valid"] is True
    assert "confidence" in trace_payload

    blank_trace = tmp_path / "blank-trace.json"
    blank_result = service.predict_pdf(blank_pdf, trace_output=blank_trace)
    assert blank_result["invoice"] == {
        "client_address": None,
        "client_name": None,
        "seller_address": None,
        "seller_name": None,
        "invoice_number": None,
        "invoice_date": None,
    }
    assert blank_result["payment_instructions"] == {"account_number": None}
    assert blank_result["subtotal"]["tax"] is None
    assert blank_result["subtotal"]["total"] is None
    assert blank_result["subtotal"]["currency"] is None
    assert blank_result["metadata"]["prediction_contract"] == "mt5-inference-v2"
    assert blank_result["metadata"]["schema_valid"] is True
    assert blank_result["metadata"]["confidence"] == 0.0
    blank_payload = json.loads(blank_trace.read_text())
    assert blank_payload["prediction_contract"] == "mt5-inference-v2"
    assert blank_payload["prompts"] == ["<page:0>"]
    assert blank_payload["raw_generated"] == []
    generate.assert_called_once()
    observer.close()
    records = [json.loads(line) for line in benchmark.read_text().splitlines()]
    assert records[0]["record_type"] == "startup"
    assert records[-1]["record_type"] == "summary"
    invoice_records = [row for row in records if row["record_type"] == "invoice"]
    assert len(invoice_records) == 2
    assert invoice_records[-1]["word_count"] == 0
    assert invoice_records[-1]["window_counts"] == {"chunks": 1}
    blank_steps = set(invoice_records[-1]["steps_ms"])
    assert "EncoderPageFormatter.format" in blank_steps
    assert not blank_steps & {
        "EncoderPageFormatter.encode_pages",
        "MT5InferenceService.pad_encoder_batch",
        "MT5FieldGenerator.generate",
    }
    required_steps = {
        "PdfPageCache.render",
        "PaddleOCRDetector.detect_rendered",
        "OCRReadingOrder.build",
        "XYCut.reorder_words",
        "EncoderPageFormatter.encode_pages",
        "MT5InferenceService.pad_encoder_batch",
        "MT5FieldGenerator.generate",
        "MT5TargetCodec.parse",
        "MonetaryNormalizer.normalize",
    }
    normal_steps = set(invoice_records[0]["steps_ms"])
    assert required_steps <= normal_steps
    assert not normal_steps & {"EncoderPageFormatter.format", "MT5Tokenizer.encode"}


@pytest.mark.parametrize("mode", list(MT5MultiPageMode))
def test_predict_prepared_matches_dataset_subwords_and_masks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mt5_subword_tokenizer: PreTrainedTokenizerFast,
    mt5_long_pages: list[dict[str, Any]],
    mode: MT5MultiPageMode,
) -> None:
    tokenizer = mt5_subword_tokenizer
    bundle = _build_bundle(
        tmp_path, tokenizer, max_source_length=1024, multi_page_mode=mode
    )
    device = torch.device("cpu")
    loaded = inference_module.LoadedMT5Model.load(bundle, device)
    service = inference_module.MT5InferenceService(
        (loaded,), _mt5_service(tmp_path).preprocessor
    )
    pages = mt5_long_pages[::-1]
    prepared = inference_module.PreparedMT5Invoice(
        pdf_path=tmp_path / "invoice.pdf",
        pages=pages,
        ocr_pages=[],
        ocr_source="pymupdf",
        ocr_cache_path=None,
        ocr_cache_hit=False,
        timing_tracker=DocumentTimingTracker(),
    )
    dataset = MT5InvoiceDataset(
        [{"document_id": "invoice", "pages": pages}], tokenizer, multi_page_mode=mode
    )
    samples = [dataset[index] for index in range(len(dataset))]
    expected = MT5DataCollator(pad_token_id=tokenizer.pad_token_id)(samples)
    generate = Mock(
        return_value=GeneratedMT5Output(
            texts=[_prediction_text()] * len(samples),
            token_ids=[[] for _ in samples],
            sequence_scores=[0.9] * len(samples),
        )
    )
    monkeypatch.setattr(loaded.model, "generate", generate)
    trace = tmp_path / "trace.json"

    result = service.predict_prepared(prepared, trace_output=trace)

    generate.assert_called_once()
    _, ids, mask = generate.call_args.args
    assert ids.device == mask.device == device
    assert torch.equal(ids, expected["input_ids"])
    assert torch.equal(mask, expected["attention_mask"])
    assert ids[0, 0].item() == tokenizer.convert_tokens_to_ids("<page:0>")
    tail = tokenizer("TOTAL 100.00").input_ids
    assert tail[-1] == tokenizer.eos_token_id
    assert ids[-1, mask[-1].bool()].tolist()[-3:] == tail
    if mode == MT5MultiPageMode.PAGE_CHUNK:
        short_length = len(samples[1]["input_ids"])
        assert 0 < short_length < ids.shape[1] == 1024
        assert mask[0].tolist() == [1] * 1024
        assert mask[1].tolist() == [1] * short_length + [0] * (1024 - short_length)
        assert (ids[1, short_length:] == tokenizer.pad_token_id).all()
    else:
        assert ids.shape == (1, 1024)
        assert mask[0].tolist() == [1] * 1024
    payload = json.loads(trace.read_text())
    assert payload["prompts"] == [sample["prompt"] for sample in samples]
    assert len(payload["raw_generated"]) == len(samples)
    assert result["subtotal"]["total"] == "100.00"


def test_inference_rejects_existing_trace_path(mt5_tokenizer, tmp_path, monkeypatch):
    bundle = _build_bundle(tmp_path, mt5_tokenizer)
    pdf = tmp_path / "invoice.pdf"
    _pdf(pdf)
    trace = tmp_path / "trace.json"
    trace.write_text("existing")
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE="cpu",
        ),
    )
    service = inference_module.MT5InferenceService.from_settings(
        settings, checkpoint_dir=bundle
    )
    with pytest.raises(FileExistsError, match="Trace output already exists"):
        service.predict_pdf(pdf, trace_output=trace)
    assert trace.read_text() == "existing"


def _fixture_pdf_bytes() -> bytes:
    """Return a small raster image used by scanned page fixtures."""
    buffer = BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _write_fixture_pdf(path: Path, *kinds: str) -> Path:
    """Save a PDF with digital and scanned pages in the requested order."""
    with pymupdf.open() as document:
        for kind in kinds:
            if kind == "digital":
                page = document.new_page(width=288, height=144)
            else:
                page = document.new_page(width=200, height=200)
                page.insert_image(
                    pymupdf.Rect(0, 0, 200, 200), stream=_fixture_pdf_bytes()
                )
            page.insert_text((10, 30), "a b c d e f g h i j k l", fontsize=8)
        document.save(path)
    return path


def _mt5_service(tmp_path: Path) -> inference_module.MT5InferenceService:
    cache = PdfPageCache(tmp_path / "cache")
    detector = inference_module.PaddleOCRDetector(PaddleOCRConfig(DEVICE="cpu"), cache)
    return inference_module.MT5InferenceService(
        (Mock(),),
        inference_module.MT5InvoicePreprocessor(cache, detector),
    )


def _spy_digital_extract(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Path, Any, int]]:
    calls: list[tuple[Path, Any, int]] = []
    original = inference_module.PdfDigitalTextExtractor.extract

    def extract(
        extractor: inference_module.PdfDigitalTextExtractor,
        pdf_path: Path,
        mode: Any = inference_module.PdfTextMode.AUTO,
        virtual_dpi: int = 300,
        *,
        data: bytes | None = None,
        document: Any = None,
    ) -> Any:
        calls.append((pdf_path, mode, virtual_dpi))
        return original(
            extractor,
            pdf_path,
            mode,
            virtual_dpi,
            data=data,
            document=document,
        )

    monkeypatch.setattr(inference_module.PdfDigitalTextExtractor, "extract", extract)
    return calls


def _spy_render_pages(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = inference_module.PdfPageCache.render_pages

    def render_pages(
        cache: inference_module.PdfPageCache,
        pdf_path: Path,
        render_dpi: int = 300,
        *,
        persist_images: bool = True,
        page_indices: Any = None,
        page_dpis: Any = None,
        data: bytes | None = None,
        document: Any = None,
    ) -> Any:
        calls.append({"page_indices": page_indices, "page_dpis": page_dpis})
        return original(
            cache,
            pdf_path,
            render_dpi,
            persist_images=persist_images,
            page_indices=page_indices,
            page_dpis=page_dpis,
            data=data,
            document=document,
        )

    monkeypatch.setattr(inference_module.PdfPageCache, "render_pages", render_pages)
    return calls


def _install_fake_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[int]]:
    calls: list[list[int]] = []

    def detect_pages(
        detector: inference_module.PaddleOCRDetector,
        pages: Any,
        *,
        cache_dir: Path | None = None,
        refresh: bool = False,
    ) -> tuple[tuple[DetectedPage, ...], Path | None, bool]:
        calls.append([page.page for page in pages])
        detections = tuple(
            DetectedPage(
                page.page,
                page.width,
                page.height,
                page.dpi,
                (
                    DetectedWord(
                        f"OCR{page.page}",
                        (0.1, 0.1, 0.2, 0.2),
                        page.page,
                        0.9,
                    ),
                ),
            )
            for page in pages
        )
        return detections, None, False

    monkeypatch.setattr(
        inference_module.PaddleOCRDetector,
        "detect_pages_with_status",
        detect_pages,
    )
    return calls


def test_service_digital_fast_path_skips_render_and_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "digital.pdf", "digital")
    extract_calls = _spy_digital_extract(monkeypatch)
    render_calls = _spy_render_pages(monkeypatch)
    detector_calls = _install_fake_detector(monkeypatch)
    service = _mt5_service(tmp_path)

    prepared = service.prepare_pdf(pdf)

    assert prepared.ocr_source == "pymupdf"
    assert extract_calls == [(pdf, inference_module.PdfTextMode.AUTO, 150)]
    assert detector_calls == []
    assert render_calls == []
    assert prepared.ocr_pages[0]["source"] == "pymupdf"
    assert prepared.pages[0]["words"] == list("abcdefghijkl")
    assert prepared.ocr_cache_path is None


def test_service_scanned_pdf_routes_to_paddleocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "scan.pdf", "scanned")
    detector_calls = _install_fake_detector(monkeypatch)
    service = _mt5_service(tmp_path)

    prepared = service.prepare_pdf(pdf)

    assert detector_calls == [[0]]
    assert prepared.ocr_source == "paddleocr"
    assert prepared.ocr_pages[0]["source"] == "paddleocr"
    assert prepared.pages[0]["words"] == ["OCR0"]


def test_service_hybrid_pdf_routes_only_scanned_page_and_merges_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "hybrid.pdf", "digital", "scanned")
    render_calls = _spy_render_pages(monkeypatch)
    detector_calls = _install_fake_detector(monkeypatch)
    service = _mt5_service(tmp_path)

    prepared = service.prepare_pdf(pdf)

    assert prepared.ocr_source == "hybrid"
    assert detector_calls == [[1]]
    assert len(render_calls) == 1
    assert list(render_calls[0]["page_indices"]) == [1]
    assert [page["page"] for page in prepared.ocr_pages] == [0, 1]
    assert [page["source"] for page in prepared.ocr_pages] == [
        "pymupdf",
        "paddleocr",
    ]
    assert [page["page"] for page in prepared.pages] == [0, 1]
    assert len(prepared.pages[0]["words"]) >= 10
    assert prepared.pages[1]["words"] == ["OCR1"]


def test_service_born_digital_preparation_opens_pdf_once_without_cache_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "digital.pdf", "digital")
    cache = PdfPageCache(tmp_path / "cache")
    detector = inference_module.PaddleOCRDetector(PaddleOCRConfig(DEVICE="cpu"), cache)
    service = inference_module.MT5InferenceService(
        (Mock(),),
        inference_module.MT5InvoicePreprocessor(cache, detector, persist_images=False),
    )
    open_calls: list[tuple[object, object]] = []
    original_open = pymupdf.open

    def counting_open(*args: Any, **kwargs: Any) -> Any:
        open_calls.append((args, kwargs))
        return original_open(*args, **kwargs)

    monkeypatch.setattr(pymupdf, "open", counting_open)

    prepared = service.prepare_pdf(pdf)

    assert len(open_calls) == 1
    assert prepared.ocr_source == "pymupdf"
    assert prepared.pages[0]["words"] == list("abcdefghijkl")
    assert not cache.cache_dir.exists()


def test_from_settings_mobile_fast_profile_uses_200_render_dpi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    bundle = tmp_path / "model"
    (bundle / "processor").mkdir(parents=True)
    (bundle / "best.pt").write_text("weights", encoding="utf-8")
    loaded = SimpleNamespace(model_id="mt5-test")
    monkeypatch.setattr(
        inference_module.LoadedMT5Model, "load", lambda *args, **kwargs: loaded
    )
    mobile_settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE="cpu",
        ),
        PADDLEOCR=PaddleOCRConfig(
            _env_file=None, PROFILE=OcrProfile.MOBILE_FAST, DEVICE="cpu"
        ),
    )
    explicit_settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE="cpu",
            RENDER_DPI=300,
        ),
        PADDLEOCR=PaddleOCRConfig(
            _env_file=None, PROFILE=OcrProfile.MOBILE_FAST, DEVICE="cpu"
        ),
    )

    mobile = inference_module.MT5InferenceService.from_settings(
        mobile_settings, checkpoint_dir=bundle
    )
    explicit = inference_module.MT5InferenceService.from_settings(
        explicit_settings, checkpoint_dir=bundle
    )

    assert mobile.preprocessor.render_dpi == 200
    assert explicit.preprocessor.render_dpi == 300
