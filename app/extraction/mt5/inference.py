"""Warm, benchmark-instrumented mT5 invoice body inference for PDFs."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import torch

from app.aggregates.mt5.params import MT5MultiPageMode, MT5Precision, MT5SpatialMode
from app.config import Settings
from app.datasets.docile.models import OCRWord
from app.detection.paddleocr import PaddleOCRDetector, PdfPageCache
from app.extraction.layoutlm.benchmark import (
    DocumentTimingTracker,
    InferenceObserver,
    InvoiceBenchmarkRecord,
    NullInferenceObserver,
    StartupBenchmarkRecord,
)
from app.extraction.layoutlm.inference import (
    ClearMLModelCache,
    _is_original_method,
)
from app.extraction.layoutlm.invoice_pages import DocileInvoicePages
from app.extraction.layoutlm.monetary import MonetaryNormalizer
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.formatting import EncoderPageFormatter
from app.extraction.mt5.metrics import merge_page_chunk_predictions
from app.extraction.mt5.model import MT5FieldGenerator, load_mt5_tokenizer
from app.extraction.order import OCRReadingOrder
from app.extraction.xy_cut import XYCut
from app.pipelines.device import DeviceSelector

PREDICTION_CONTRACT = "mt5-inference-v1"

_ORIGINAL_CACHE_RENDER = PdfPageCache.render
_ORIGINAL_DETECT_RENDERED = PaddleOCRDetector.detect_rendered


@dataclass(frozen=True)
class LoadedMT5Model:
    """Hold a frozen mT5 checkpoint, tokenizer, and formatting settings."""

    model: MT5FieldGenerator
    tokenizer: Any
    codec: MT5TargetCodec
    formatter: EncoderPageFormatter
    field_to_entity: dict[str, str]
    max_source_length: int
    max_target_length: int
    multi_page_mode: MT5MultiPageMode
    spatial_mode: MT5SpatialMode
    num_beams: int
    constrain_decoding: bool
    model_id: str
    device: torch.device

    @classmethod
    def load(
        cls,
        directory: Path,
        device: torch.device,
        *,
        model_id: str | None = None,
    ) -> "LoadedMT5Model":
        """Load the saved processor and checkpoint without network access."""
        ClearMLModelCache.validate(directory)
        artifacts = MT5Artifacts(
            output_dir=directory,
            checkpoint_path=directory / "best.pt",
        )
        tokenizer = load_mt5_tokenizer(directory / "processor")
        model, checkpoint = MT5CheckpointLoader(artifacts).load(
            tokenizer=tokenizer,
            device=device,
            precision=MT5Precision.AUTO,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            codec=MT5TargetCodec(),
            formatter=EncoderPageFormatter(
                max_source_length=int(checkpoint["max_source_length"]),
                multi_page_mode=MT5MultiPageMode(checkpoint["multi_page_mode"]),
                spatial_mode=MT5SpatialMode(checkpoint["spatial_mode"]),
            ),
            field_to_entity=dict(checkpoint["field_to_entity"]),
            max_source_length=int(checkpoint["max_source_length"]),
            max_target_length=int(checkpoint["max_target_length"]),
            multi_page_mode=MT5MultiPageMode(checkpoint["multi_page_mode"]),
            spatial_mode=MT5SpatialMode(checkpoint["spatial_mode"]),
            num_beams=int(checkpoint["num_beams"]),
            constrain_decoding=bool(checkpoint["constrain_decoding"]),
            model_id=model_id or str(directory.resolve()),
            device=device,
        )


@dataclass
class PreparedMT5Invoice:
    """Store OCR pages and encoder inputs prepared for one PDF."""

    pdf_path: Path
    pages: list[dict[str, Any]]
    ocr_pages: list[dict[str, Any]]
    ocr_source: str
    ocr_cache_path: Path | None
    ocr_cache_hit: bool
    timing_tracker: DocumentTimingTracker


class MT5InvoicePreprocessor:
    """Render or load OCR pages and build mT5 page records with timings."""

    def __init__(
        self,
        cache: PdfPageCache,
        detector: PaddleOCRDetector,
        *,
        render_dpi: int = 300,
        docile_raw: Path | None = None,
        refresh_ocr: bool = False,
        persist_images: bool = True,
    ) -> None:
        self.cache = cache
        self.detector = detector
        self.render_dpi = render_dpi
        self.docile_raw = docile_raw
        self.refresh_ocr = refresh_ocr
        self.persist_images = persist_images
        self._reading_order = OCRReadingOrder(row_tolerance=0.5)
        self._xy_cut = XYCut(min_gap_x=0.04, min_gap_y=0.03)

    def prepare(
        self, pdf_path: Path, *, timing: DocumentTimingTracker
    ) -> PreparedMT5Invoice:
        """Prepare page word lists in reading order with OCR and XY-cut timings."""
        entry_dir: Path | None = None
        cache_path: Path | None = None
        cache_hit = False
        if self.docile_raw is not None:
            ocr_source = "docile"
            with timing.measure("DocileInvoicePages", "load"):
                docile_pages = DocileInvoicePages.load(
                    pdf_path, self.docile_raw, (), normalized=True
                )
            source_words = {
                int(page["page"]): [
                    OCRWord(
                        text,
                        tuple(box),
                        int(page["page"]),
                        0,
                        0,
                        None,
                        0,
                        0,
                        index,
                    )
                    for index, (text, box) in enumerate(
                        zip(page["words"], page["boxes"], strict=True)
                    )
                ]
                for page in docile_pages
            }
            page_count = len(docile_pages)
            detections_by_page = {
                int(page["page"]): {
                    "page": int(page["page"]),
                    "width": None,
                    "height": None,
                    "dpi": self.render_dpi,
                    "words": [
                        {"text": text, "bbox": list(box), "confidence": None}
                        for text, box in zip(page["words"], page["boxes"], strict=True)
                    ],
                }
                for page in docile_pages
            }
        else:
            ocr_source = "paddleocr"
            legacy = not _is_original_method(
                self.cache.render, _ORIGINAL_CACHE_RENDER
            ) or not _is_original_method(
                self.detector.detect_rendered, _ORIGINAL_DETECT_RENDERED
            )
            rendered_pages = None
            image_paths: tuple[Path, ...] = ()
            with timing.measure("PdfPageCache", "render"):
                if legacy:
                    image_paths = self.cache.render(pdf_path, self.render_dpi)
                else:
                    entry_dir = self.cache.cache_entry_dir(pdf_path, self.render_dpi)
                    rendered_pages = self.cache.render_pages(
                        pdf_path,
                        self.render_dpi,
                        persist_images=self.persist_images,
                    )
                    image_paths = tuple(
                        page.path for page in rendered_pages if page.path is not None
                    )
            self.detector.timing_tracker = timing
            with timing.measure("PaddleOCRDetector", "detect_rendered"):
                if legacy:
                    detections, cache_path, cache_hit = (
                        self.detector.detect_rendered_with_status(
                            image_paths, self.render_dpi, refresh=self.refresh_ocr
                        )
                    )
                else:
                    assert rendered_pages is not None
                    detections, cache_path, cache_hit = (
                        self.detector.detect_pages_with_status(
                            rendered_pages,
                            cache_dir=entry_dir,
                            refresh=self.refresh_ocr,
                        )
                    )
            page_count = len(detections)
            source_words = {
                page.page: [
                    OCRWord(
                        word.text,
                        word.bbox,
                        page.page,
                        0,
                        0,
                        word.confidence,
                        0,
                        0,
                        index,
                    )
                    for index, word in enumerate(page.words)
                ]
                for page in detections
            }
            detections_by_page = {
                page.page: {
                    "page": page.page,
                    "width": page.width,
                    "height": page.height,
                    "dpi": page.dpi,
                    "words": [
                        {
                            "text": word.text,
                            "bbox": list(word.bbox),
                            "confidence": word.confidence,
                        }
                        for word in page.words
                    ],
                }
                for page in detections
            }
        pages: list[dict[str, Any]] = []
        for page in range(page_count):
            with timing.measure("OCRReadingOrder", "build"):
                _, row_words = self._reading_order.build(source_words.get(page, []))
            word_records = [
                {
                    "text": word.text,
                    "bbox": word.bbox,
                    "page": word.page,
                    "start": word.start,
                    "end": word.end,
                }
                for word in row_words
            ]
            with timing.measure("XYCut", "reorder_words"):
                block_words = self._xy_cut.reorder_words(
                    {"text_with_boxes": word_records}
                )
            pages.append(
                {
                    "page": page,
                    "words": [word["text"] for word in block_words],
                    "boxes": [list(word["bbox"]) for word in block_words],
                }
            )
        return PreparedMT5Invoice(
            pdf_path=pdf_path,
            pages=pages,
            ocr_pages=[
                detections_by_page[index] for index in sorted(detections_by_page)
            ],
            ocr_source=ocr_source,
            ocr_cache_path=cache_path,
            ocr_cache_hit=cache_hit,
            timing_tracker=timing,
        )


class MT5InferenceService:
    """Reuse a warm mT5 model and prepared OCR settings across PDF requests."""

    def __init__(
        self,
        models: tuple[LoadedMT5Model, ...],
        preprocessor: MT5InvoicePreprocessor,
        *,
        observer: InferenceObserver | None = None,
    ) -> None:
        if len(models) != 1:
            raise ValueError("mT5 inference requires exactly one body model")
        self.models = models
        self.preprocessor = preprocessor
        self.observer: InferenceObserver = observer or NullInferenceObserver()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        checkpoint_dir: Path | None = None,
        docile_raw: Path | None = None,
        refresh_model: bool = False,
        refresh_ocr: bool = False,
        observer: InferenceObserver | None = None,
        warmup_ocr: bool = False,
        num_beams: int | None = None,
        constrain_decoding: bool | None = None,
    ) -> "MT5InferenceService":
        """Load the mT5 body model once and configure OCR and caches."""
        cfg = settings.INFERENCE
        active_observer = observer or NullInferenceObserver()
        startup_started = perf_counter()
        device = DeviceSelector(cfg.DEVICE).resolve()
        model_cache = ClearMLModelCache(
            Path(cfg.MODELS_CACHE_DIR).expanduser(), cfg.PROJECT
        )
        name = (
            ""
            if checkpoint_dir is not None
            else (cfg.MT5_MODEL_NAME or "mt5-body-best")
        )
        startup_steps: list[tuple[str, float]] = []
        resolve_started = perf_counter()
        with model_cache.resolve(
            name, checkpoint_dir=checkpoint_dir, refresh=refresh_model
        ) as bundle:
            startup_steps.append(
                (
                    "ClearMLModelCache.resolve.body",
                    (perf_counter() - resolve_started) * 1000.0,
                )
            )
            identity = bundle / "model-id"
            model_id = (
                identity.read_text(encoding="utf-8").strip()
                if identity.is_file()
                else name or str(bundle.resolve())
            )
            load_started = perf_counter()
            loaded = LoadedMT5Model.load(bundle, device, model_id=model_id)
            if num_beams is not None or constrain_decoding is not None:
                loaded = replace(
                    loaded,
                    num_beams=loaded.num_beams if num_beams is None else int(num_beams),
                    constrain_decoding=(
                        loaded.constrain_decoding
                        if constrain_decoding is None
                        else bool(constrain_decoding)
                    ),
                )
            startup_steps.append(
                (
                    "LoadedMT5Model.load.body",
                    (perf_counter() - load_started) * 1000.0,
                )
            )
        cache = PdfPageCache(Path(cfg.CACHE_DIR).expanduser())
        detector = PaddleOCRDetector(settings.PADDLEOCR, cache)
        service = cls(
            (loaded,),
            MT5InvoicePreprocessor(
                cache,
                detector,
                render_dpi=cfg.RENDER_DPI,
                docile_raw=docile_raw,
                refresh_ocr=refresh_ocr,
                persist_images=cfg.CACHE_IMAGES,
            ),
            observer=active_observer,
        )
        if docile_raw is None and (warmup_ocr or cfg.WARMUP_OCR):
            warmup_started = perf_counter()
            service.warmup()
            startup_steps.append(
                (
                    "PaddleOCRDetector.warmup",
                    (perf_counter() - warmup_started) * 1000.0,
                )
            )
        startup_steps_ms: dict[str, float] = {}
        for key, elapsed in startup_steps:
            startup_steps_ms[key] = startup_steps_ms.get(key, 0.0) + elapsed
        active_observer.on_startup(
            StartupBenchmarkRecord(
                record_type="startup",
                mode="body",
                device=str(device),
                model_ids=(loaded.model_id,),
                steps_ms=startup_steps_ms,
                total_ms=(perf_counter() - startup_started) * 1000.0,
            )
        )
        return service

    def warmup(self) -> float:
        """Warm the OCR backend before the first invoice."""
        return self.preprocessor.detector.warmup()

    def prepare_pdf(self, pdf_path: Path) -> PreparedMT5Invoice:
        """Prepare OCR pages and timings for one PDF."""
        tracker = DocumentTimingTracker(self.observer, document_id=pdf_path.stem)
        return self.preprocessor.prepare(pdf_path, timing=tracker)

    @torch.inference_mode()
    def predict_prepared(
        self,
        prepared: PreparedMT5Invoice,
        *,
        trace_output: Path | None = None,
    ) -> dict:
        """Extract body fields from prepared pages and emit trace/timings."""
        if trace_output is not None:
            self._validate_trace_output(trace_output, prepared.pdf_path)
        loaded = self.models[0]
        tracker = prepared.timing_tracker
        tracker.document_id = prepared.pdf_path.stem
        if tracker.finished:
            tracker = DocumentTimingTracker(
                self.observer, document_id=prepared.pdf_path.stem
            )
        word_count = sum(len(page["words"]) for page in prepared.pages)
        if word_count == 0:
            return self._predict_blank(prepared, loaded, tracker, trace_output)
        with tracker.measure("EncoderPageFormatter", "format"):
            prompts = loaded.formatter.format(prepared.pages)
        with tracker.measure("MT5Tokenizer", "encode", device=loaded.device):
            encoded = loaded.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=loaded.max_source_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(loaded.device)
            attention_mask = encoded["attention_mask"].to(loaded.device)
        with tracker.measure("MT5FieldGenerator", "generate", device=loaded.device):
            generated = loaded.model.generate(
                loaded.tokenizer,
                input_ids,
                attention_mask,
                num_beams=loaded.num_beams,
                max_new_tokens=loaded.max_target_length,
                constrain_decoding=loaded.constrain_decoding,
            )
        with tracker.measure("MT5TargetCodec", "parse"):
            chunks = []
            raw_outputs = []
            for index, text in enumerate(generated.texts):
                parsed = loaded.codec.parse(text)
                score = (
                    generated.sequence_scores[index]
                    if index < len(generated.sequence_scores)
                    else 0.0
                )
                field_scores = (
                    generated.field_scores[index]
                    if index < len(generated.field_scores)
                    else {}
                )
                chunks.append(
                    {
                        "schema_valid": parsed.schema_valid,
                        "values": parsed.values,
                        "field_scores": field_scores,
                    }
                )
                raw_outputs.append(
                    {
                        "text": text,
                        "schema_valid": parsed.schema_valid,
                        "confidence": score,
                        "field_scores": field_scores,
                        "failure_reason": parsed.failure_reason,
                    }
                )
        merged = merge_page_chunk_predictions({prepared.pdf_path.stem: chunks})[
            prepared.pdf_path.stem
        ]
        with tracker.measure("MonetaryNormalizer", "normalize"):
            result = self._assemble_result(
                prepared,
                loaded,
                merged,
                confidence=(
                    sum(generated.sequence_scores) / len(generated.sequence_scores)
                    if generated.sequence_scores
                    else 0.0
                ),
            )
        if trace_output is not None:
            self._write_trace(
                trace_output,
                {
                    "document_id": prepared.pdf_path.stem,
                    "prediction_contract": PREDICTION_CONTRACT,
                    "ocr": {
                        "source": prepared.ocr_source,
                        "cache_path": str(prepared.ocr_cache_path)
                        if prepared.ocr_cache_path is not None
                        else None,
                        "cache_hit": prepared.ocr_cache_hit,
                        "pages": prepared.ocr_pages,
                    },
                    "prompts": prompts,
                    "raw_generated": raw_outputs,
                    "schema_valid": merged["schema_valid"],
                    "confidence": result["metadata"]["confidence"],
                },
            )
        self._finish_invoice(prepared, loaded, tracker, word_count, len(prompts))
        return result

    def _predict_blank(
        self,
        prepared: PreparedMT5Invoice,
        loaded: LoadedMT5Model,
        tracker: DocumentTimingTracker,
        trace_output: Path | None,
    ) -> dict:
        """Return explicit nulls for a blank PDF without model generation."""
        with tracker.measure("EncoderPageFormatter", "format"):
            prompts = loaded.formatter.format(prepared.pages)
        with tracker.measure("MT5Tokenizer", "encode", device=loaded.device):
            loaded.tokenizer(prompts, padding=True, return_tensors="pt")
        with tracker.measure("MT5FieldGenerator", "generate", device=loaded.device):
            pass
        with tracker.measure("MT5TargetCodec", "parse"):
            parsed = loaded.codec.parse(loaded.codec.encode({}))
        merged = {
            "schema_valid": parsed.schema_valid,
            "values": parsed.values,
            "field_scores": {},
        }
        with tracker.measure("MonetaryNormalizer", "normalize"):
            result = self._assemble_result(prepared, loaded, merged, confidence=0.0)
        if trace_output is not None:
            self._write_trace(
                trace_output,
                {
                    "document_id": prepared.pdf_path.stem,
                    "prediction_contract": PREDICTION_CONTRACT,
                    "ocr": {
                        "source": prepared.ocr_source,
                        "cache_path": str(prepared.ocr_cache_path)
                        if prepared.ocr_cache_path is not None
                        else None,
                        "cache_hit": prepared.ocr_cache_hit,
                        "pages": prepared.ocr_pages,
                    },
                    "prompts": prompts,
                    "raw_generated": [],
                    "schema_valid": merged["schema_valid"],
                    "confidence": 0.0,
                },
            )
        self._finish_invoice(prepared, loaded, tracker, 0, len(prompts))
        return result

    def _assemble_result(
        self,
        prepared: PreparedMT5Invoice,
        loaded: LoadedMT5Model,
        merged: dict[str, Any],
        *,
        confidence: float,
    ) -> dict:
        values = merged["values"]
        body = {
            "invoice": {
                "client_address": values.get("invoice.client_address"),
                "client_name": values.get("invoice.client_name"),
                "seller_address": values.get("invoice.seller_address"),
                "seller_name": values.get("invoice.seller_name"),
                "invoice_number": values.get("invoice.invoice_number"),
                "invoice_date": values.get("invoice.invoice_date"),
            },
            "payment_instructions": {
                "account_number": values.get("payment_instructions.account_number")
            },
            "subtotal": {
                "tax": values.get("subtotal.tax"),
                "total": values.get("subtotal.total"),
            },
        }
        normalized = MonetaryNormalizer.normalize(body, spans=(), context_words=())
        metadata = {
            "document_id": prepared.pdf_path.stem,
            "mode": "body",
            "prediction_contract": PREDICTION_CONTRACT,
            "model_ids": [loaded.model_id],
            "render_dpi": self.preprocessor.render_dpi,
            "schema_valid": bool(merged["schema_valid"]),
            "confidence": float(confidence),
            "page_count": len(prepared.pages),
            "word_count": sum(len(page["words"]) for page in prepared.pages),
        }
        return {**normalized, "metadata": metadata}

    def _finish_invoice(
        self,
        prepared: PreparedMT5Invoice,
        loaded: LoadedMT5Model,
        tracker: DocumentTimingTracker,
        word_count: int,
        chunks: int,
    ) -> None:
        if tracker.active:
            self.observer.on_invoice(
                InvoiceBenchmarkRecord(
                    record_type="invoice",
                    document_id=prepared.pdf_path.stem,
                    pdf_path=str(prepared.pdf_path),
                    mode="body",
                    device=str(loaded.device),
                    page_count=len(prepared.pages),
                    word_count=word_count,
                    ocr_source=prepared.ocr_source,
                    ocr_cache_hit=prepared.ocr_cache_hit,
                    window_counts={"chunks": chunks},
                    steps_ms=dict(tracker.steps_ms),
                    steps=tuple(tracker.steps),
                    total_ms=tracker.total_ms,
                )
            )
        tracker.close_invoice()

    def predict_pdf(self, pdf_path: Path, *, trace_output: Path | None = None) -> dict:
        """Prepare one PDF and extract its body fields."""
        if trace_output is not None:
            self._validate_trace_output(trace_output, pdf_path)
        return self.predict_prepared(
            self.prepare_pdf(pdf_path), trace_output=trace_output
        )

    def _validate_trace_output(self, target: Path, pdf_path: Path) -> None:
        path = target.resolve()
        raw = self.preprocessor.docile_raw
        if (
            path == pdf_path.resolve()
            or (raw is not None and path == raw.resolve())
            or path.is_relative_to(self.preprocessor.cache.cache_dir.resolve())
        ):
            raise ValueError(f"Trace output conflicts with an input or cache: {target}")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Trace output already exists: {target}")

    @staticmethod
    def _write_trace(target: Path, payload: dict) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(payload, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.close()
                target.hardlink_to(temporary)
            finally:
                temporary.unlink(missing_ok=True)
