import json
from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest

from app.config import InferenceConfig, PaddleOCRConfig, Settings
from app.detection.paddleocr import DetectedPage, DetectedWord
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.benchmark import JsonlBenchmarkObserver
from app.extraction.mt5 import inference as inference_module
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.model import GeneratedMT5Output


def _pdf(path: Path, pages: int = 1) -> None:
    with pymupdf.open() as document:
        for index in range(pages):
            page = document.new_page(width=144, height=144)
            page.insert_text((20, 40), f"Invoice page {index + 1}")
        document.save(path)


def _build_bundle(tmp_path, mt5_tokenizer):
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
        max_source_length=64,
        max_target_length=128,
        multi_page_mode="head_tail",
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

    def fake_generate(self, tokenizer, input_ids, attention_mask, **kwargs):
        batch = input_ids.shape[0]
        field_scores = {field: 0.9 for field in FIELD_TO_ENTITY}
        return GeneratedMT5Output(
            texts=[target] * batch,
            token_ids=[[1]] * batch,
            sequence_scores=[0.9] * batch,
            field_scores=[dict(field_scores) for _ in range(batch)],
        )

    monkeypatch.setattr(inference_module.MT5FieldGenerator, "generate", fake_generate)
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
    assert (
        json.loads(blank_trace.read_text())["prediction_contract"] == "mt5-inference-v2"
    )
    observer.close()
    records = [json.loads(line) for line in benchmark.read_text().splitlines()]
    assert records[0]["record_type"] == "startup"
    assert records[-1]["record_type"] == "summary"
    invoice_records = [row for row in records if row["record_type"] == "invoice"]
    assert len(invoice_records) == 2
    assert invoice_records[-1]["word_count"] == 0
    required_steps = {
        "PdfPageCache.render",
        "PaddleOCRDetector.detect_rendered",
        "OCRReadingOrder.build",
        "XYCut.reorder_words",
        "EncoderPageFormatter.format",
        "MT5Tokenizer.encode",
        "MT5FieldGenerator.generate",
        "MT5TargetCodec.parse",
        "MonetaryNormalizer.normalize",
    }
    assert required_steps <= set(invoice_records[0]["steps_ms"])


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
