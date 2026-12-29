"""Exercise the warm inference service with local PDFs and synthetic logits."""

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from typing import Any, cast
from unittest.mock import Mock

import pandas as pd
import pymupdf
import pytest
import torch
from PIL import Image
from transformers import LayoutLMv3ImageProcessor, LayoutLMv3Tokenizer

from app.aggregates.layoutlm.params import LayoutLMDevice
from app.config import InferenceConfig, PaddleOCRConfig, Settings
from app.detection.paddleocr import (
    DetectedPage,
    DetectedWord,
    OcrProfile,
    PdfPageCache,
)
from app.extraction.enums import FIELD_TO_ENTITY, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm import inference
from app.extraction.layoutlm.benchmark import (
    InvoiceBenchmarkRecord,
    StartupBenchmarkRecord,
    StepTiming,
)
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.schema import InvoiceLabelSchema


class FakeModel(torch.nn.Module):
    """Emit deterministic field labels from word coordinates."""

    def __init__(self, schema: InvoiceLabelSchema, is_items: bool) -> None:
        """Set frozen checkpoint options and the field positions to emit."""
        super().__init__()
        self.layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
        self.fields = (
            {
                100: "ITEM_DESCRIPTION",
                600: "ITEM_QUANTITY",
                700: "ITEM_UNIT_PRICE_GROSS",
                800: "ITEM_AMOUNT_GROSS",
            }
            if is_items
            else {100: "SELLER_NAME"}
        )
        self.crf = None
        self.o_bias = None
        self.min_selection_confidence = 0.35
        self.batch_sizes: list[int] = []

    def forward(self, *, bbox: torch.Tensor, **inputs: torch.Tensor) -> torch.Tensor:
        """Give each test field a high score when its first row is present."""
        batch, tokens = bbox.shape[:2]
        self.batch_sizes.append(batch)
        logits = torch.full(
            (batch, self.layout.num_heads, tokens, self.layout.schema.num_labels),
            -10.0,
        )
        logits[..., 0] = 0.0
        for left, entity in self.fields.items():
            mask = bbox[..., 0].eq(left) & bbox[..., 1].eq(100)
            head = self.layout.head_for_entity(entity)
            label = self.layout.schema.label2id[f"B-{entity}"]
            logits[:, head, :, label][mask] = 10.0
        return logits


@pytest.mark.parametrize(
    ("checkpoint_size", "processor_size", "valid"),
    [(None, 224, True), (224, 384, False), (384, 384, True)],
)
def test_checkpoint_processor_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout_tokenizer: LayoutLMv3Tokenizer,
    checkpoint_size: int | None,
    processor_size: int,
    valid: bool,
) -> None:
    bundle = tmp_path / "model"
    (bundle / "processor").mkdir(parents=True)
    (bundle / "best.pt").touch()
    schema = grouped_training_schema(InvoiceLabelSchema(FIELD_TO_ENTITY))
    model = FakeModel(schema, is_items=False)
    weights = {
        "classifier": model.layout.classifier_id,
        "max_length": 512,
        "line_items_only": False,
        "model_config": {}
        if checkpoint_size is None
        else {"input_size": checkpoint_size},
    }
    reader = Mock(return_value=weights)
    loader = Mock(return_value=(model.eval(), schema, weights))
    monkeypatch.setattr(inference.LayoutLMCheckpointLoader, "read", reader)
    monkeypatch.setattr(inference.LayoutLMCheckpointLoader, "load", loader)
    monkeypatch.setattr(
        inference.AutoTokenizer, "from_pretrained", Mock(return_value=layout_tokenizer)
    )
    monkeypatch.setattr(
        inference.LayoutLMv3ImageProcessor,
        "from_pretrained",
        Mock(
            return_value=LayoutLMv3ImageProcessor(
                size={"height": processor_size, "width": processor_size},
                apply_ocr=False,
            )
        ),
    )
    if valid:
        loaded = inference.LoadedLayoutLMModel.load(bundle, torch.device("cpu"))
        assert loaded.input_size == processor_size
        assert loaded.model is model
        assert not model.training
    else:
        with pytest.raises(ValueError, match="224"):
            inference.LoadedLayoutLMModel.load(bundle, torch.device("cpu"))


class RecordingObserver:
    """Collect startup, step, and invoice records without file output."""

    def __init__(self) -> None:
        """Create empty collections."""
        self.startups: list[StartupBenchmarkRecord] = []
        self.steps: list[StepTiming] = []
        self.invoices: list[InvoiceBenchmarkRecord] = []

    def on_startup(self, record: StartupBenchmarkRecord) -> None:
        """Store the startup record."""
        self.startups.append(record)

    def on_step(self, document_id: str, timing: StepTiming) -> None:
        """Store one measured step."""
        self.steps.append(timing)

    def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
        """Store one invoice record."""
        self.invoices.append(record)


@pytest.mark.parametrize("names", [("body",), ("items",), ("body", "items")])
def test_service_shares_preparation_and_reuses_loaded_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout_tokenizer: LayoutLMv3Tokenizer,
    names: tuple[str, ...],
) -> None:
    model_cache = tmp_path / "models"
    models = {}
    weights_by_file = {}
    for name in names:
        bundle = model_cache / "ocr" / name
        (bundle / "processor").mkdir(parents=True)
        checkpoint = bundle / "best.pt"
        checkpoint.touch()
        fields = ITEM_FIELD_TO_ENTITY if name == "items" else FIELD_TO_ENTITY
        schema = grouped_training_schema(InvoiceLabelSchema(fields))
        model = FakeModel(schema, is_items=name == "items")
        models[name] = model
        weights_by_file[checkpoint] = {
            "classifier": model.layout.classifier_id,
            "max_length": 512,
            "line_items_only": name == "items",
            "model_config": {"input_size": 16},
        }

    def read_weights(loader: inference.LayoutLMCheckpointLoader) -> dict:
        """Select checkpoint metadata by its resolved bundle path."""
        return weights_by_file[loader.artifacts.checkpoint_path]

    def load_weights(
        loader: inference.LayoutLMCheckpointLoader, weights: dict
    ) -> tuple[FakeModel, InvoiceLabelSchema, dict]:
        """Restore the fake model from the cached bundle without a network call."""
        model = models[loader.artifacts.checkpoint_path.parent.name]
        return model.eval(), model.layout.schema, weights

    processor = LayoutLMv3ImageProcessor(
        apply_ocr=False, size={"height": 16, "width": 16}
    )
    encode = Mock(wraps=processor.preprocess)
    monkeypatch.setattr(processor, "preprocess", encode)
    tokenizer = Mock(return_value=layout_tokenizer)
    monkeypatch.setattr(inference.LayoutLMCheckpointLoader, "read", read_weights)
    monkeypatch.setattr(inference.LayoutLMCheckpointLoader, "load", load_weights)
    monkeypatch.setattr(inference.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(
        inference.LayoutLMv3ImageProcessor,
        "from_pretrained",
        Mock(return_value=processor),
    )

    words = tuple(
        DetectedWord(text, (x, y, x + 0.04, y + 0.03), 0, 0.95)
        for text, x, y in (
            ("A", 0.1, 0.1),
            ("2", 0.6, 0.1),
            ("3", 0.7, 0.1),
            ("6", 0.8, 0.1),
            ("B", 0.1, 0.15),
            ("C", 0.6, 0.15),
        )
    )
    detect = Mock(
        side_effect=[
            (DetectedPage(0, 300, 600, 300, words),),
            (DetectedPage(0, 300, 600, 300, ()),),
        ]
    )
    monkeypatch.setattr(inference.PaddleOCRDetector, "detect_rendered", detect)
    render = Mock(wraps=inference.PdfPageCache.render)
    monkeypatch.setattr(
        inference.PdfPageCache, "render", lambda self, *args: render(self, *args)
    )
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODEL_NAME=names[0],
            BODY_MODEL_NAME="body" if len(names) == 2 else "",
            ITEMS_MODEL_NAME="items" if len(names) == 2 else "",
            MODELS_CACHE_DIR=str(model_cache),
            CACHE_DIR=str(tmp_path / "pages"),
            PROJECT="ocr",
            RENDER_DPI=300,
            DEVICE=LayoutLMDevice.CPU,
        ),
    )
    observer = RecordingObserver()
    service = inference.LayoutLMInferenceService.from_settings(
        settings, observer=observer
    )
    pdf = tmp_path / "invoice.pdf"
    blank = tmp_path / "empty.pdf"
    for path, width in ((pdf, 72), (blank, 144)):
        with pymupdf.open() as document:
            document.new_page(width=width, height=144)
            document.save(path)
    prepared = service.prepare_attachment(pdf)
    (image_path,) = prepared.image_paths
    with Image.open(image_path) as image:
        assert image.mode == "RGB"
        assert image.size == (300, 600)
    assert prepared.row_pages[0]["words"] == ["A", "2", "3", "6", "B", "C"]
    assert prepared.block_pages[0]["words"] == ["A", "B", "2", "3", "6", "C"]
    assert prepared.row_pages[0]["boxes"][0] == [100, 100, 140, 130]
    assert set(prepared.pixel_values) == {16}
    detect.assert_called_once()
    render.assert_called_once()
    assert encode.call_count == 1

    report = service.predict_prepared(prepared)
    trace_path = tmp_path / "trace.json"
    assert service.predict_prepared(prepared, trace_output=trace_path) == report
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["mode"] == report["metadata"]["mode"]
    assert report["metadata"]["prediction_contract"] == "layoutlm-inference-v2"
    assert trace["prediction_contract"] == "layoutlm-inference-v2"
    assert trace["ocr"]["source"] == "paddleocr"
    assert trace["ocr"]["cache_hit"] is False
    assert trace["ocr"]["pages"][0]["words"][0]["text"] == "A"
    assert trace["ocr"]["pages"][0]["words"][0]["confidence"] == 0.95
    assert len(trace["models"]) == len(names)
    assert all(model_trace["words"] for model_trace in trace["models"])
    assert encode.call_count == 1
    empty = service.predict_pdf(blank)
    assert tokenizer.call_count == len(names)
    assert detect.call_count == render.call_count == 2
    for model in models.values():
        assert model.batch_sizes == [1, 1]
    assert len(observer.startups) == 1
    assert observer.startups[0].record_type == "startup"
    assert len(observer.invoices) >= 2
    first_invoice = observer.invoices[0]
    assert first_invoice.record_type == "invoice"
    assert first_invoice.ocr_source == "paddleocr"
    assert first_invoice.ocr_cache_hit is False
    assert first_invoice.window_counts == {
        ("items" if name == "items" else "body"): 1 for name in names
    }
    assert any(
        key.endswith("InvoiceDataset.tokenize_windows")
        for key in first_invoice.steps_ms
    )
    assert any(
        key.endswith("LayoutLMFieldExtractor.forward") for key in first_invoice.steps_ms
    )

    if "body" in names:
        for path in FIELD_TO_ENTITY:
            section, field = path.split(".")
            assert field in report[section]
            assert empty[section][field] is None
        assert report["invoice"]["seller_name"] is not None
    if "items" in names:
        (item,) = report["items"]
        assert set(item["fields"]) == {
            path.split(".")[1] for path in ITEM_FIELD_TO_ENTITY
        }
        assert empty["items"] == []


def test_published_model_cache_reuses_and_refreshes_complete_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check ClearML adapter calls without using a live registry."""
    from clearml import Model, Task

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"first")
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "tokenizer.json").write_text("{}")
    published = Mock(id="published", task="task-id")
    published.get_local_copy.return_value = str(checkpoint)
    processor_artifact = Mock()
    processor_artifact.get_local_copy.return_value = str(processor)
    query = Mock(return_value=[published])
    get_task = Mock(return_value=Mock(artifacts={"processor": processor_artifact}))
    monkeypatch.setattr(Model, "query_models", query)
    monkeypatch.setattr(Task, "get_task", get_task)
    registry = inference.ClearMLModelCache(tmp_path / "cache", "ocr")
    with registry.resolve("layoutlm") as bundle:
        assert bundle == tmp_path / "cache/ocr/layoutlm"
        assert (bundle / "best.pt").read_bytes() == b"first"
        assert (bundle / "processor/tokenizer.json").read_text() == "{}"
        assert (bundle / "model-id").read_text().strip() == "published"
    with registry.resolve("layoutlm") as cached:
        assert cached == bundle
    query.assert_called_once_with(
        project_name="ocr", model_name="layoutlm", only_published=True, max_results=1
    )
    get_task.assert_called_once_with(task_id="task-id")

    checkpoint.write_bytes(b"second")
    with registry.resolve("layoutlm", refresh=True) as refreshed:
        assert refreshed == bundle
        assert (refreshed / "best.pt").read_bytes() == b"second"

    processor_artifact.get_local_copy.side_effect = OSError("download failed")
    with (
        pytest.raises(OSError, match="download failed"),
        registry.resolve("layoutlm", refresh=True),
    ):
        pytest.fail("A failed download must not produce a bundle")
    assert (bundle / "best.pt").read_bytes() == b"second"
    with registry.resolve("ignored", checkpoint_dir=bundle, refresh=True) as local:
        assert local == bundle
    assert query.call_count == 3


def test_default_body_download_uses_published_model_in_hidden_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from clearml import Task
    from clearml.backend_api.session import client

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"body weights")
    processor = tmp_path / "processor"
    processor.mkdir()
    model = Mock(id="body-model-id", task="body-task-id")
    model.get_local_copy.return_value = str(checkpoint)
    task = Mock(artifacts={"processor": Mock()})
    task.artifacts["processor"].get_local_copy.return_value = str(processor)
    api = Mock()
    api.projects.get_all.return_value = [Mock(id="body-project-id")]
    api.models.get_all.return_value = [Mock(id=model.id)]
    lookup = Mock(return_value=model)
    lookup.query_models.return_value = []
    monkeypatch.setattr("clearml.Model", lookup)
    monkeypatch.setattr(Task, "get_task", Mock(return_value=task))
    monkeypatch.setattr(client, "APIClient", Mock(return_value=api))

    registry = inference.ClearMLModelCache(tmp_path / "cache", "ocr")
    with registry.resolve("layoutlmv3-body-best") as bundle:
        assert (bundle / "best.pt").read_bytes() == b"body weights"
        assert (bundle / "processor").is_dir()
        assert (bundle / "model-id").read_text().strip() == "body-model-id"
    api.projects.get_all.assert_called_once_with(
        name=r"^ocr/\.pipelines/layoutlm\-body\-training$",
        search_hidden=True,
        only_fields=["id"],
    )
    filters = api.models.get_all.call_args.kwargs
    assert filters["project"] == ["body-project-id"]
    assert filters["name"] == r"^layoutlmv3\-body\-best$"
    assert filters["ready"] is True
    lookup.assert_called_once_with(model_id="body-model-id")


@pytest.mark.parametrize("blank", [False, True])
def test_docile_ocr_override_uses_normalized_boxes_without_reference(
    tmp_path: Path, blank: bool
) -> None:
    pdf = tmp_path / "pdfs/invoice.pdf"
    pdf.parent.mkdir()
    with pymupdf.open() as document:
        document.new_page(width=72, height=72)
        document.save(pdf)
    raw = tmp_path / "raw.parquet"
    box = [[0.251, 0.1], [0.3, 0.2]]
    words = (
        [] if blank else [{"value": "DocILE", "geometry": box, "snapped_geometry": box}]
    )
    blocks = [{"lines": [{"words": words}]}]
    pd.DataFrame(
        [
            {
                "document_id": "invoice",
                "ocr_data": json.dumps({"pages": [{"page_idx": 0, "blocks": blocks}]}),
                "json_data": "invalid-reference-json",
            }
        ]
    ).to_parquet(raw, index=False)
    detector = Mock()
    preprocessor = inference.InvoiceAttachmentPreprocessor(
        PdfPageCache(tmp_path / "cache"),
        detector,
        {
            16: LayoutLMv3ImageProcessor(
                size={"height": 16, "width": 16}, apply_ocr=False
            )
        },
        docile_raw=raw,
    )
    prepared = preprocessor.prepare(pdf)
    detector.detect_rendered.assert_not_called()
    for pages in (prepared.row_pages, prepared.block_pages):
        assert pages[0]["words"] == ([] if blank else ["DocILE"])
        assert pages[0]["boxes"] == ([] if blank else [[251, 100, 300, 200]])


@pytest.mark.parametrize("refresh", [False, True])
def test_model_cache_serializes_worker_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refresh: bool
) -> None:
    cache = inference.ClearMLModelCache(tmp_path / "cache", "ocr")
    staged = Event()
    publish = Event()
    loading = Event()
    release = Event()
    waiting = Event()
    loads: list[bytes] = []

    def download(name: str, directory: Path) -> None:
        """Pause the first download before publishing its files."""
        contents = b"first" if not loads else b"second"
        loads.append(contents)
        (directory / "best.pt").write_bytes(contents)
        (directory / "processor").mkdir()
        if contents == b"first":
            staged.set()
            assert publish.wait(5)

    def start_worker(*, first: bool) -> bytes:
        """Hold the resolved bundle while a second worker tries to load it."""
        if not first:
            waiting.set()
        with cache.resolve("layoutlm", refresh=refresh and not first) as bundle:
            if first:
                loading.set()
                assert release.wait(5)
            return (bundle / "best.pt").read_bytes()

    monkeypatch.setattr(cache, "_download", download)
    with ThreadPoolExecutor(max_workers=2) as workers:
        reader = workers.submit(start_worker, first=True)
        try:
            assert staged.wait(5)
            contender = workers.submit(start_worker, first=False)
            assert waiting.wait(5)
            with pytest.raises(TimeoutError):
                contender.result(timeout=0.1)
            publish.set()
            assert loading.wait(5)
            with pytest.raises(TimeoutError):
                contender.result(timeout=0.1)
            assert loads == [b"first"]
        finally:
            publish.set()
            release.set()
        assert reader.result(timeout=5) == b"first"
        expected = b"second" if refresh else b"first"
        assert contender.result(timeout=5) == expected
        assert loads == ([b"first", b"second"] if refresh else [b"first"])


def test_service_autocast_requires_fp16_and_cuda_device() -> None:
    model = Mock(line_items_only=False)
    service = inference.LayoutLMInferenceService(
        (model,), Mock(), batch_size=1, use_fp16=True
    )
    assert service._autocast_enabled(torch.device("cuda"))
    assert not service._autocast_enabled(torch.device("cpu"))
    service_without_fp16 = inference.LayoutLMInferenceService(
        (model,), Mock(), batch_size=1, use_fp16=False
    )
    assert not service_without_fp16._autocast_enabled(torch.device("cuda"))


def test_window_batches_cast_logits_to_float32_and_disable_cpu_autocast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout_tokenizer: LayoutLMv3Tokenizer,
    image_processor: LayoutLMv3ImageProcessor,
) -> None:
    from types import SimpleNamespace

    class HalfModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_devices: list[str] = []

        def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
            self.seen_devices.extend(str(tensor.device) for tensor in inputs.values())
            return torch.zeros(1, 1, 2, 5, dtype=torch.float16)

    class FakeDataset:
        def __init__(self, *args, **kwargs) -> None:
            self.samples = [
                {
                    "page_index": 0,
                    "input_ids": torch.tensor([0, 1]),
                    "attention_mask": torch.tensor([1, 1]),
                    "bbox": torch.zeros((2, 4), dtype=torch.long),
                    "labels": torch.zeros((1, 2), dtype=torch.long),
                    "word_ids": torch.tensor([0, 1]),
                }
            ]

        def __len__(self) -> int:
            return len(self.samples)

    monkeypatch.setattr(inference, "InvoiceDataset", FakeDataset)
    autocast_calls: list[tuple[str, torch.dtype, bool]] = []
    real_autocast = torch.autocast

    def recording_autocast(device_type, dtype, enabled):
        autocast_calls.append((device_type, dtype, enabled))
        return real_autocast(device_type=device_type, dtype=dtype, enabled=enabled)

    monkeypatch.setattr(torch, "autocast", recording_autocast)
    model = HalfModel()
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    loaded = cast(
        inference.LoadedLayoutLMModel,
        SimpleNamespace(
            tokenizer=layout_tokenizer,
            image_processor=image_processor,
            max_length=512,
            schema=schema,
            input_size=16,
            model=model,
            device=torch.device("cpu"),
        ),
    )
    cache = SimpleNamespace(cache_dir=tmp_path)
    service = inference.LayoutLMInferenceService(
        cast(
            tuple[inference.LoadedLayoutLMModel, ...],
            (SimpleNamespace(line_items_only=False),),
        ),
        cast(
            inference.InvoiceAttachmentPreprocessor,
            SimpleNamespace(cache=cache),
        ),
        batch_size=8,
        use_fp16=True,
    )
    prepared = cast(
        inference.PreparedInvoiceAttachment,
        SimpleNamespace(pixel_values={16: (torch.zeros(1, 3, 16, 16),)}),
    )
    batches = list(
        service._window_batches(
            loaded, prepared, [{"page": 0}], timing=None, role="body"
        )
    )
    assert len(batches) == 1
    assert batches[0].logits.dtype == torch.float32
    assert autocast_calls == [("cuda", torch.float16, False)]
    assert model.seen_devices == ["cpu", "cpu", "cpu", "cpu"]


def test_from_settings_warmup_records_startup_and_skips_first_invoice_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    setups: list[str] = []
    predictions: list[object] = []

    class FakeBackend:
        def __init__(
            self,
            *,
            lang: str,
            use_doc_unwarping: bool,
            use_doc_orientation_classify: bool,
            use_textline_orientation: bool,
            device: str,
        ) -> None:
            setups.append(device)

        def predict(self, images, *, return_word_box: bool) -> list:
            predictions.append(images)
            results = [
                {
                    "rec_texts": ["A"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[1, 1], [40, 1], [40, 10], [1, 10]]],
                }
            ]
            if isinstance(images, list):
                return [results for _ in images]
            return results

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=FakeBackend),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    bundle = tmp_path / "model"
    (bundle / "processor").mkdir(parents=True)
    (bundle / "best.pt").write_text("weights", encoding="utf-8")
    processor = LayoutLMv3ImageProcessor(
        apply_ocr=False, size={"height": 16, "width": 16}
    )
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    loaded = SimpleNamespace(
        model=Mock(),
        schema=schema,
        layout=Mock(),
        tokenizer=Mock(),
        image_processor=processor,
        input_size=16,
        line_items_only=False,
        model_id="test-model",
        inspector=Mock(),
        max_length=512,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(
        inference.LoadedLayoutLMModel, "load", lambda *args, **kwargs: loaded
    )
    settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE=LayoutLMDevice.CPU,
            CACHE_IMAGES=False,
        ),
        PADDLEOCR=PaddleOCRConfig(_env_file=None, DEVICE="auto"),
    )
    observer = RecordingObserver()
    service = inference.LayoutLMInferenceService.from_settings(
        settings,
        checkpoint_dir=bundle,
        observer=observer,
        warmup_ocr=True,
    )

    assert len(setups) == 1
    assert observer.startups[0].steps_ms["PaddleOCRDetector.warmup"] > 0.0
    pdf = tmp_path / "invoice.pdf"
    with pymupdf.open() as document:
        document.new_page(width=72, height=72)
        document.save(pdf)
    prepared = service.prepare_attachment(pdf)
    tracker = prepared.timing_tracker
    assert tracker is not None
    assert "PaddleOCRDetector.load_backend" not in tracker.steps_ms
    assert "PaddleOCRDetector.detect_rendered" in tracker.steps_ms
    assert len(setups) == 1
    assert len(predictions) == 2
    assert not list((tmp_path / "cache").rglob("*.png"))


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


def _attachment_service(tmp_path: Path) -> inference.LayoutLMInferenceService:
    """Build a service whose preparation uses real page rendering and cache."""
    cache = PdfPageCache(tmp_path / "cache")
    detector = inference.PaddleOCRDetector(PaddleOCRConfig(DEVICE="cpu"), cache)
    processor = LayoutLMv3ImageProcessor(
        apply_ocr=False, size={"height": 16, "width": 16}
    )
    preprocessor = inference.InvoiceAttachmentPreprocessor(
        cache, detector, {16: processor}
    )
    return inference.LayoutLMInferenceService(
        (Mock(line_items_only=False),), preprocessor, batch_size=1
    )


def _spy_digital_extract(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Path, Any, int]]:
    calls: list[tuple[Path, Any, int]] = []
    original = inference.PdfDigitalTextExtractor.extract

    def extract(
        extractor: inference.PdfDigitalTextExtractor,
        pdf_path: Path,
        mode: Any = inference.PdfTextMode.AUTO,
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

    monkeypatch.setattr(inference.PdfDigitalTextExtractor, "extract", extract)
    return calls


def _spy_render_pages(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    original = inference.PdfPageCache.render_pages

    def render_pages(
        cache: inference.PdfPageCache,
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

    monkeypatch.setattr(inference.PdfPageCache, "render_pages", render_pages)
    return calls


def _install_fake_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[int]]:
    calls: list[list[int]] = []

    def detect_pages(
        detector: inference.PaddleOCRDetector,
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
        inference.PaddleOCRDetector, "detect_pages_with_status", detect_pages
    )
    return calls


def test_service_digital_pdf_renders_at_digital_dpi_without_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "digital.pdf", "digital")
    extract_calls = _spy_digital_extract(monkeypatch)
    render_calls = _spy_render_pages(monkeypatch)
    detector_calls = _install_fake_detector(monkeypatch)
    service = _attachment_service(tmp_path)

    prepared = service.prepare_attachment(pdf)

    assert prepared.ocr_source == "pymupdf"
    assert extract_calls == [(pdf, inference.PdfTextMode.AUTO, 150)]
    assert detector_calls == []
    assert len(render_calls) == 1
    assert render_calls[0]["page_dpis"] == {0: 150}
    assert prepared.ocr_pages[0]["source"] == "pymupdf"
    assert prepared.ocr_pages[0]["dpi"] == 150
    assert prepared.row_pages[0]["words"] == list("abcdefghijkl")
    (image_path,) = prepared.image_paths
    assert image_path.parent.name == "dpi_150"
    with Image.open(image_path) as image:
        assert image.size == (600, 300)


def test_service_scanned_pdf_routes_to_paddleocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "scan.pdf", "scanned")
    detector_calls = _install_fake_detector(monkeypatch)
    service = _attachment_service(tmp_path)

    prepared = service.prepare_attachment(pdf)

    assert detector_calls == [[0]]
    assert prepared.ocr_source == "paddleocr"
    assert prepared.ocr_pages[0]["source"] == "paddleocr"
    assert prepared.row_pages[0]["words"] == ["OCR0"]


def test_service_hybrid_pdf_routes_only_scanned_page_and_merges_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "hybrid.pdf", "digital", "scanned")
    render_calls = _spy_render_pages(monkeypatch)
    detector_calls = _install_fake_detector(monkeypatch)
    service = _attachment_service(tmp_path)

    prepared = service.prepare_attachment(pdf)

    assert prepared.ocr_source == "hybrid"
    assert detector_calls == [[1]]
    assert render_calls[0]["page_dpis"] == {0: 150}
    assert [page["page"] for page in prepared.ocr_pages] == [0, 1]
    assert [page["source"] for page in prepared.ocr_pages] == [
        "pymupdf",
        "paddleocr",
    ]
    assert [page["page"] for page in prepared.row_pages] == [0, 1]
    assert len(prepared.row_pages[0]["words"]) >= 10
    assert prepared.row_pages[1]["words"] == ["OCR1"]
    assert [path.parent.name for path in prepared.image_paths] == [
        "dpi_150",
        "dpi_300",
    ]


def test_service_born_digital_preparation_opens_pdf_once_without_cache_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _write_fixture_pdf(tmp_path / "digital.pdf", "digital")
    cache = PdfPageCache(tmp_path / "cache")
    detector = inference.PaddleOCRDetector(PaddleOCRConfig(DEVICE="cpu"), cache)
    processor = LayoutLMv3ImageProcessor(
        apply_ocr=False, size={"height": 16, "width": 16}
    )
    preprocessor = inference.InvoiceAttachmentPreprocessor(
        cache, detector, {16: processor}, persist_images=False
    )
    service = inference.LayoutLMInferenceService(
        (Mock(line_items_only=False),), preprocessor, batch_size=1
    )
    open_calls: list[tuple[object, object]] = []
    original_open = pymupdf.open

    def counting_open(*args: Any, **kwargs: Any) -> Any:
        open_calls.append((args, kwargs))
        return original_open(*args, **kwargs)

    monkeypatch.setattr(pymupdf, "open", counting_open)

    prepared = service.prepare_attachment(pdf)

    assert len(open_calls) == 1
    assert prepared.ocr_source == "pymupdf"
    assert prepared.row_pages[0]["words"] == list("abcdefghijkl")
    assert not cache.cache_dir.exists()


def test_from_settings_mobile_fast_profile_uses_200_render_dpi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    bundle = tmp_path / "model"
    (bundle / "processor").mkdir(parents=True)
    (bundle / "best.pt").write_text("weights", encoding="utf-8")
    processor = LayoutLMv3ImageProcessor(
        apply_ocr=False, size={"height": 16, "width": 16}
    )
    loaded = SimpleNamespace(
        model=Mock(),
        schema=InvoiceLabelSchema({"subtotal.total": "TOTAL"}),
        layout=Mock(),
        tokenizer=Mock(),
        image_processor=processor,
        input_size=16,
        line_items_only=False,
        model_id="test-model",
        inspector=Mock(),
        max_length=512,
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(
        inference.LoadedLayoutLMModel, "load", lambda *args, **kwargs: loaded
    )
    mobile_settings = Settings(
        _env_file=None,
        INFERENCE=InferenceConfig(
            _env_file=None,
            MODELS_CACHE_DIR=str(tmp_path / "models"),
            CACHE_DIR=str(tmp_path / "cache"),
            DEVICE=LayoutLMDevice.CPU,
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
            DEVICE=LayoutLMDevice.CPU,
            RENDER_DPI=300,
        ),
        PADDLEOCR=PaddleOCRConfig(
            _env_file=None, PROFILE=OcrProfile.MOBILE_FAST, DEVICE="cpu"
        ),
    )

    mobile = inference.LayoutLMInferenceService.from_settings(
        mobile_settings, checkpoint_dir=bundle
    )
    explicit = inference.LayoutLMInferenceService.from_settings(
        explicit_settings, checkpoint_dir=bundle
    )

    assert mobile.preprocessor.render_dpi == 200
    assert explicit.preprocessor.render_dpi == 300
