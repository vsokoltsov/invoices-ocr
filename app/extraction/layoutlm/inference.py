"""Extract invoice fields with warm LayoutLM models and shared OCR."""

import fcntl
import json
import re
import shutil
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import cast

import pymupdf
import torch
from PIL import Image
from transformers import AutoTokenizer, LayoutLMv3ImageProcessor
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from app.config import Settings
from app.datasets.docile.models import OCRWord
from app.detection.paddleocr import (
    DetectedPage,
    OcrProfile,
    PaddleOCRDetector,
    PdfDigitalTextExtractor,
    PdfPageCache,
    PdfTextMode,
)
from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.benchmark import (
    DocumentTimingTracker,
    InferenceObserver,
    InvoiceBenchmarkRecord,
    NullInferenceObserver,
    StartupBenchmarkRecord,
)
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.inference_inspection import (
    InferenceWindowBatch,
    LayoutLMDocumentInspector,
)
from app.extraction.layoutlm.invoice_pages import DocileInvoicePages
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.monetary import MonetaryNormalizer
from app.extraction.order import OCRReadingOrder
from app.extraction.schema import InvoiceLabelSchema
from app.extraction.xy_cut import XYCut
from app.pipelines.device import DeviceSelector

PREDICTION_CONTRACT = "layoutlm-inference-v2"
WINDOW_STRIDE = 128
MODEL_INPUTS = ("input_ids", "attention_mask", "bbox")
_ORIGINAL_CACHE_RENDER = PdfPageCache.render
_ORIGINAL_DETECT_RENDERED = PaddleOCRDetector.detect_rendered


def _is_original_method(method: object, original: object) -> bool:
    """Report whether a bound method still uses the class implementation."""
    bound = getattr(method, "__func__", None)
    return (bound if bound is not None else method) is original


def _source_words(
    detections: Sequence[DetectedPage],
) -> dict[int, list[OCRWord]]:
    """Convert detected pages into OCR words for reading order."""
    return {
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


def _detection_records(
    detections: Sequence[DetectedPage],
) -> dict[int, dict]:
    """Build trace page records with the OCR source of each page."""
    return {
        page.page: {
            "page": page.page,
            "width": page.width,
            "height": page.height,
            "dpi": page.dpi,
            "source": page.source,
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


class ClearMLModelCache:
    """Resolve local bundles and keep copies of published ClearML models."""

    def __init__(self, models_cache_dir: Path, project: str) -> None:
        """Set the local cache root and ClearML project."""
        self.models_cache_dir = models_cache_dir
        self.project = project

    @contextmanager
    def resolve(
        self,
        model_name: str,
        *,
        checkpoint_dir: Path | None = None,
        refresh: bool = False,
    ) -> Generator[Path]:
        """Keep a model bundle stable while the caller loads its files.

        Args:
            model_name: Published model name within the configured project.
            checkpoint_dir: Local bundle to use in place of a registry lookup.
            refresh: Download the published bundle even if a cached copy exists.

        Yields:
            Directory containing best.pt and processor/. Read both inside the
            context so another worker cannot replace the bundle between reads.
        """
        if checkpoint_dir is not None:
            directory = checkpoint_dir.expanduser().resolve()
            self.validate(directory)
            yield directory
            return

        project = Path(self.project)
        name = Path(model_name)
        if (
            project.is_absolute()
            or ".." in project.parts
            or len(name.parts) != 1
            or name.is_absolute()
            or name.name == ".."
        ):
            raise ValueError("Invalid ClearML project or model name for the cache")
        directory = self.models_cache_dir / project / name
        directory.parent.mkdir(parents=True, exist_ok=True)
        lock_path = directory.parent / f".{directory.name}.lock"
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if refresh or not self._complete(directory):
                self._refresh(model_name, directory)
            yield directory

    def _refresh(self, model_name: str, directory: Path) -> None:
        """Stage a complete download before replacing an existing bundle."""
        with TemporaryDirectory(dir=directory.parent, prefix=".layoutlm-") as work:
            staging = Path(work) / "bundle"
            staging.mkdir()
            self._download(model_name, staging)
            self.validate(staging)
            previous = Path(work) / "previous"
            try:
                if directory.exists():
                    directory.rename(previous)
                staging.rename(directory)
            finally:
                if previous.exists() and not directory.exists():
                    previous.rename(directory)

    @staticmethod
    def _complete(directory: Path) -> bool:
        """Check that the bundle has its checkpoint and processor directory."""
        return (directory / "best.pt").is_file() and (directory / "processor").is_dir()

    @classmethod
    def validate(cls, directory: Path) -> None:
        """Reject a missing checkpoint or processor before constructing models."""
        if not cls._complete(directory):
            raise FileNotFoundError(f"Expected best.pt and processor/ in {directory}")

    def _download(self, model_name: str, directory: Path) -> None:
        """Download the published checkpoint and its associated processor."""
        from clearml import Model, Task

        models = Model.query_models(
            project_name=self.project,
            model_name=model_name,
            only_published=True,
            max_results=1,
        )
        projects = [self.project]
        if not models and (self.project, model_name) == ("ocr", "layoutlmv3-body-best"):
            pipeline = "ocr/.pipelines/layoutlm-body-training"
            projects.append(pipeline)
            model_id = self._hidden_model_id(pipeline, model_name)
            if model_id is not None:
                models = [Model(model_id=model_id)]
        if not models:
            locations = " or ".join(map(repr, projects))
            raise ValueError(f"No published model named {model_name!r} in {locations}")
        model = models[0]
        task = Task.get_task(task_id=model.task)
        checkpoint = model.get_local_copy(raise_on_error=True)
        processor = task.artifacts["processor"].get_local_copy(raise_on_error=True)
        shutil.copyfile(checkpoint, directory / "best.pt")
        shutil.copytree(processor, directory / "processor")
        (directory / "model-id").write_text(f"{model.id}\n", encoding="utf-8")

    @staticmethod
    def _hidden_model_id(project_name: str, model_name: str) -> str | None:
        """Find the newest published model in the exact hidden project."""
        from clearml.backend_api.session.client import APIClient

        api = APIClient()
        projects = api.projects.get_all(
            name=f"^{re.escape(project_name)}$", search_hidden=True, only_fields=["id"]
        )
        project_ids = [project.id for project in projects]
        if not project_ids:
            return None
        models = api.models.get_all(
            project=project_ids,
            name=f"^{re.escape(model_name)}$",
            ready=True,
            system_tags=["-archived"],
            order_by=["-created"],
            only_fields=["id"],
            page=0,
            page_size=1,
        )
        return next((model.id for model in models), None)


@dataclass(frozen=True)
class LoadedLayoutLMModel:
    """Hold the frozen checkpoint and processors for repeated requests."""

    model: LayoutLMFieldExtractor
    schema: InvoiceLabelSchema
    layout: FieldHeadLayout
    tokenizer: TokenizersBackend
    image_processor: LayoutLMv3ImageProcessor
    input_size: int
    line_items_only: bool
    model_id: str
    inspector: LayoutLMDocumentInspector
    max_length: int
    device: torch.device

    @classmethod
    def load(
        cls, directory: Path, device: torch.device, *, model_id: str | None = None
    ) -> "LoadedLayoutLMModel":
        """Restore the saved processors and validate the visual token dimensions."""
        ClearMLModelCache.validate(directory)
        processor = directory / "processor"
        loader = LayoutLMCheckpointLoader(
            LayoutLMArtifacts.for_checkpoint(directory / "best.pt"), device
        )
        weights = loader.read()
        input_size = int(weights.get("model_config", {}).get("input_size", 224))
        image_processor = LayoutLMv3ImageProcessor.from_pretrained(
            processor, apply_ocr=False, local_files_only=True
        )
        cls.validate_image_size(image_processor, input_size)
        tokenizer = cast(
            TokenizersBackend,
            AutoTokenizer.from_pretrained(
                processor, use_fast=True, local_files_only=True
            ),
        )
        model, schema, _ = loader.load(weights)
        mode = ClassifierMode.from_classifier_id(
            weights.get("classifier", ClassifierMode.SINGLE.classifier_id)
        )
        return cls(
            model=model,
            schema=schema,
            layout=FieldHeadLayout.from_schema(schema, mode),
            tokenizer=tokenizer,
            image_processor=image_processor,
            input_size=input_size,
            line_items_only=bool(
                weights.get(
                    "line_items_only",
                    ITEM_FIELD_TO_ENTITY.keys() & schema.field_to_entity.keys(),
                )
            ),
            model_id=model_id or str(directory.resolve()),
            inspector=LayoutLMDocumentInspector(
                schema,
                min_selection_confidence=model.min_selection_confidence,
                crf=model.crf,
            ),
            max_length=int(weights["max_length"]),
            device=device,
        )

    @staticmethod
    def validate_image_size(
        image_processor: LayoutLMv3ImageProcessor, input_size: int
    ) -> None:
        """Reject a processor size that cannot match the saved position embeddings."""
        size = image_processor.size
        if (
            not image_processor.do_resize
            or size.get("height") != input_size
            or size.get("width") != input_size
        ):
            msg = f"Image processor size {size} must match checkpoint input_size {input_size}"
            raise ValueError(msg)


@dataclass(frozen=True)
class PreparedInvoiceAttachment:
    """Hold the inputs shared by all models for one PDF.

    Attributes:
        pdf_path: Source PDF.
        image_paths: Rendered RGB files in PDF page order.
        row_pages: Words and boxes in row order for line-item extraction.
        block_pages: Words and boxes in XY-cut order for body extraction.
        pixel_values: Page tensors indexed first by checkpoint input size,
            then by zero-based PDF page number.
    """

    pdf_path: Path
    image_paths: tuple[Path, ...]
    row_pages: list[dict]
    block_pages: list[dict]
    pixel_values: dict[int, tuple[torch.Tensor, ...]]
    ocr_source: str = "unknown"
    ocr_cache_path: Path | None = None
    ocr_cache_hit: bool = False
    ocr_pages: tuple[dict, ...] = ()
    timing_tracker: DocumentTimingTracker | None = None


class InvoiceAttachmentPreprocessor:
    """Prepare one PDF for all loaded LayoutLM models."""

    def __init__(
        self,
        cache: PdfPageCache,
        detector: PaddleOCRDetector,
        image_processors: dict[int, LayoutLMv3ImageProcessor],
        *,
        render_dpi: int = 300,
        digital_render_dpi: int = 150,
        pdf_text_mode: PdfTextMode = PdfTextMode.AUTO,
        digital_min_words: int = 10,
        digital_max_single_image_coverage: float = 0.25,
        digital_max_total_image_coverage: float = 0.35,
        docile_raw: Path | None = None,
        refresh_ocr: bool = False,
        persist_images: bool = True,
    ) -> None:
        """Use one processor per checkpoint input size."""
        self.cache = cache
        self.detector = detector
        self.image_processors = image_processors
        self.render_dpi = render_dpi
        self.digital_render_dpi = digital_render_dpi
        self.pdf_text_mode = pdf_text_mode
        self.digital_extractor = PdfDigitalTextExtractor(
            min_words=digital_min_words,
            max_single_image_coverage=digital_max_single_image_coverage,
            max_total_image_coverage=digital_max_total_image_coverage,
        )
        self.docile_raw = docile_raw
        self.refresh_ocr = refresh_ocr
        self.persist_images = persist_images
        self._reading_order = OCRReadingOrder(row_tolerance=0.5)
        self._xy_cut = XYCut(min_gap_x=0.04, min_gap_y=0.03)

    def prepare(
        self,
        pdf_path: Path,
        *,
        timing: DocumentTimingTracker | None = None,
    ) -> PreparedInvoiceAttachment:
        """Render once, obtain OCR once, and encode each required image size."""
        render_context = (
            timing.measure("PdfPageCache", "render")
            if timing is not None
            else nullcontext()
        )
        legacy = not _is_original_method(
            self.cache.render, _ORIGINAL_CACHE_RENDER
        ) or not _is_original_method(
            self.detector.detect_rendered, _ORIGINAL_DETECT_RENDERED
        )
        entry_dir: Path | None = None
        rendered_pages = None
        cache_path: Path | None = None
        cache_hit = False
        detections_by_page: dict[int, dict] = {}
        if self.docile_raw is None:
            if legacy:
                with render_context:
                    image_paths = self.cache.render(pdf_path, self.render_dpi)
                detect_context = (
                    timing.measure("PaddleOCRDetector", "detect_rendered")
                    if timing is not None
                    else nullcontext()
                )
                self.detector.timing_tracker = timing
                with detect_context:
                    detections, cache_path, cache_hit = (
                        self.detector.detect_rendered_with_status(
                            image_paths, self.render_dpi, refresh=self.refresh_ocr
                        )
                    )
                ocr_source = "paddleocr"
                source_words = _source_words(detections)
                detections_by_page = _detection_records(detections)
            else:
                pdf_bytes = pdf_path.read_bytes()
                digital_attempts = ()
                with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
                    if self.pdf_text_mode != PdfTextMode.OCR_ONLY:
                        extract_context = (
                            timing.measure("PdfDigitalTextExtractor", "extract")
                            if timing is not None
                            else nullcontext()
                        )
                        with extract_context:
                            digital_attempts = self.digital_extractor.extract(
                                pdf_path,
                                mode=self.pdf_text_mode,
                                virtual_dpi=self.digital_render_dpi,
                                data=pdf_bytes,
                                document=document,
                            )
                    digital_detections = tuple(
                        detected
                        for attempt in digital_attempts
                        if attempt.eligible
                        and (detected := attempt.to_detected_page()) is not None
                    )
                    ocr_indices = tuple(
                        attempt.page
                        for attempt in digital_attempts
                        if not attempt.eligible
                    )
                    page_dpis = {
                        page.page: self.digital_render_dpi
                        for page in digital_detections
                    }
                    with render_context:
                        rendered_pages = self.cache.render_pages(
                            pdf_path,
                            self.render_dpi,
                            persist_images=self.persist_images,
                            page_dpis=page_dpis or None,
                            data=pdf_bytes,
                            document=document,
                        )
                image_paths = tuple(
                    page.path for page in rendered_pages if page.path is not None
                )
                if self.pdf_text_mode == PdfTextMode.OCR_ONLY:
                    ocr_pages = rendered_pages
                else:
                    ocr_index_set = set(ocr_indices)
                    ocr_pages = tuple(
                        page for page in rendered_pages if page.page in ocr_index_set
                    )
                ocr_detections: tuple[DetectedPage, ...] = ()
                if ocr_pages:
                    entry_dir = self.cache.cache_entry_dir(
                        pdf_path, self.render_dpi, data=pdf_bytes
                    )
                    detect_context = (
                        timing.measure("PaddleOCRDetector", "detect_rendered")
                        if timing is not None
                        else nullcontext()
                    )
                    self.detector.timing_tracker = timing
                    with detect_context:
                        ocr_detections, cache_path, cache_hit = (
                            self.detector.detect_pages_with_status(
                                ocr_pages,
                                cache_dir=entry_dir,
                                refresh=self.refresh_ocr,
                            )
                        )
                detections = tuple(
                    sorted(
                        (*digital_detections, *ocr_detections),
                        key=lambda page: page.page,
                    )
                )
                if digital_detections and ocr_detections:
                    ocr_source = "hybrid"
                elif digital_detections:
                    ocr_source = "pymupdf"
                else:
                    ocr_source = "paddleocr"
                source_words = _source_words(detections)
                detections_by_page = _detection_records(detections)
        else:
            if legacy:
                with render_context:
                    image_paths = self.cache.render(pdf_path, self.render_dpi)
            else:
                with render_context:
                    entry_dir = self.cache.cache_entry_dir(pdf_path, self.render_dpi)
                    rendered_pages = self.cache.render_pages(
                        pdf_path,
                        self.render_dpi,
                        persist_images=self.persist_images,
                    )
                image_paths = tuple(
                    page.path for page in rendered_pages if page.path is not None
                )
            ocr_source = "docile"
            docile_context = (
                timing.measure("DocileInvoicePages", "load")
                if timing is not None
                else nullcontext()
            )
            with docile_context:
                docile_pages = DocileInvoicePages.load(
                    pdf_path, self.docile_raw, (), normalized=True
                )
            source_words = {
                page["page"]: [
                    OCRWord(
                        text,
                        tuple(box),
                        page["page"],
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

        row_pages, block_pages = [], []
        pixels: dict[int, list[torch.Tensor]] = {
            size: [] for size in self.image_processors
        }
        page_count = len(image_paths) if legacy else len(rendered_pages or ())
        for page in range(page_count):
            reading_context = (
                timing.measure("OCRReadingOrder", "build")
                if timing is not None
                else nullcontext()
            )
            with reading_context:
                _, row_words = self._reading_order.build(source_words.get(page, []))
            words = [
                {
                    "text": word.text,
                    "bbox": word.bbox,
                    "page": word.page,
                    "start": word.start,
                    "box": self._quantize(word.bbox),
                }
                for word in row_words
            ]
            xy_context = (
                timing.measure("XYCut", "reorder_words")
                if timing is not None
                else nullcontext()
            )
            with xy_context:
                block_words = self._xy_cut.reorder_words({"text_with_boxes": words})
            row_pages.append(self._page_record(pdf_path, page, words))
            block_pages.append(self._page_record(pdf_path, page, block_words))
            if rendered_pages is not None:
                rendered = rendered_pages[page]
                image = rendered.rgb
                width, height = rendered.width, rendered.height
            else:
                with Image.open(image_paths[page]) as source:
                    width, height = source.size
                    image = source.convert("RGB")
            if self.docile_raw is not None:
                detections_by_page[page] = {
                    "page": page,
                    "width": width,
                    "height": height,
                    "dpi": self.render_dpi,
                    "source": "docile",
                    "words": [
                        {
                            "text": word.text,
                            "bbox": list(word.bbox),
                            "confidence": word.confidence,
                        }
                        for word in source_words.get(page, [])
                    ],
                }
            for size, processor in self.image_processors.items():
                preprocess_context = (
                    timing.measure("LayoutLMv3ImageProcessor", "preprocess")
                    if timing is not None
                    else nullcontext()
                )
                with preprocess_context:
                    pixels[size].append(
                        processor(images=image, return_tensors="pt")["pixel_values"][0]
                    )
        return PreparedInvoiceAttachment(
            pdf_path,
            image_paths,
            row_pages,
            block_pages,
            {size: tuple(values) for size, values in pixels.items()},
            ocr_source=ocr_source,
            ocr_cache_path=cache_path,
            ocr_cache_hit=cache_hit,
            ocr_pages=tuple(
                detections_by_page[index] for index in sorted(detections_by_page)
            ),
            timing_tracker=timing,
        )

    @staticmethod
    def _quantize(box: tuple[float, float, float, float]) -> list[int]:
        """Clamp normalized coordinates to a nonempty integer word box."""
        x0, y0, x1, y1 = (int(value * 1000) for value in box)
        x0, y0 = max(0, min(999, x0)), max(0, min(999, y0))
        return [x0, y0, max(x0 + 1, min(1000, x1)), max(y0 + 1, min(1000, y1))]

    @staticmethod
    def _page_record(pdf_path: Path, page: int, words: list[dict]) -> dict:
        """Store reading order with the shared quantized word boxes."""
        return {
            "document_id": pdf_path.stem,
            "pdf_path": str(pdf_path),
            "page": page,
            "words": [word["text"] for word in words],
            "boxes": [word["box"] for word in words],
        }


class LayoutLMInferenceService:
    """Reuse warm invoice extractors across attachment requests."""

    def __init__(
        self,
        models: tuple[LoadedLayoutLMModel, ...],
        preprocessor: InvoiceAttachmentPreprocessor,
        *,
        batch_size: int = 8,
        observer: InferenceObserver | None = None,
        use_fp16: bool = True,
    ) -> None:
        """Set the warm models, observer, window batch size, and autocast mode."""
        if not models or len({model.line_items_only for model in models}) != len(
            models
        ):
            raise ValueError("Expected one body model, one item model, or one of each")
        if batch_size <= 0:
            raise ValueError("Inference batch size must be positive")
        self.models = models
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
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
    ) -> "LayoutLMInferenceService":
        """Load the models once for repeated invoice predictions.

        Args:
            settings: Inference and OCR settings for this service.
            checkpoint_dir: Local bundle that takes precedence over model names.
            docile_raw: Optional raw.parquet with OCR for the matching DocILE PDFs.
            refresh_model: Replace cached published bundles at startup.
            refresh_ocr: Run OCR again when preparing an attachment with cached words.
            warmup_ocr: Load OCR and run one dummy pass before the first invoice.

        Raises:
            ValueError: A model pair is incomplete or its processor settings
                are incompatible.
        """
        cfg = settings.INFERENCE
        active_observer = observer or NullInferenceObserver()
        startup_started = perf_counter()
        device = DeviceSelector(cfg.DEVICE).resolve()
        model_cache = ClearMLModelCache(
            Path(cfg.MODELS_CACHE_DIR).expanduser(), cfg.PROJECT
        )
        if checkpoint_dir is not None:
            names = ("",)
        elif cfg.BODY_MODEL_NAME or cfg.ITEMS_MODEL_NAME:
            if not (cfg.BODY_MODEL_NAME and cfg.ITEMS_MODEL_NAME):
                raise ValueError(
                    "Set both inference body and items model names for dual inference"
                )
            names = (cfg.BODY_MODEL_NAME, cfg.ITEMS_MODEL_NAME)
        else:
            names = (cfg.MODEL_NAME,)

        models = []
        startup_steps: list[tuple[str, float]] = []
        for index, name in enumerate(names):
            role = (
                "body"
                if len(names) == 2 and index == 0
                else ("items" if len(names) == 2 else "body")
            )
            resolve_started = perf_counter()
            with model_cache.resolve(
                name, checkpoint_dir=checkpoint_dir, refresh=refresh_model
            ) as bundle:
                startup_steps.append(
                    (
                        f"ClearMLModelCache.resolve.{role}",
                        (perf_counter() - resolve_started) * 1000.0,
                    )
                )
                identity = bundle / "model-id"
                model_id = (
                    identity.read_text(encoding="utf-8").strip()
                    if identity.is_file()
                    else name or None
                )
                load_started = perf_counter()
                loaded_model = LoadedLayoutLMModel.load(
                    bundle, device, model_id=model_id
                )
                load_role = "items" if loaded_model.line_items_only else "body"
                startup_steps.append(
                    (
                        f"LoadedLayoutLMModel.load.{load_role}",
                        (perf_counter() - load_started) * 1000.0,
                    )
                )
                models.append(loaded_model)
        if len(models) == 2 and (
            models[0].line_items_only or not models[1].line_items_only
        ):
            raise ValueError(
                "Dual inference requires matching body and items checkpoints"
            )
        if len(models) == 1 and models[0].line_items_only:
            startup_steps = [
                (key.replace(".body", ".items"), elapsed)
                for key, elapsed in startup_steps
            ]

        processors = {}
        for model in models:
            previous = processors.setdefault(model.input_size, model.image_processor)
            if previous is not model.image_processor and cls._image_options(
                previous
            ) != cls._image_options(model.image_processor):
                msg = f"Models with input_size {model.input_size} must use the same image preprocessing options"
                raise ValueError(msg)
        cache = PdfPageCache(Path(cfg.CACHE_DIR).expanduser())
        detector = PaddleOCRDetector(settings.PADDLEOCR, cache)
        render_dpi = (
            200
            if settings.PADDLEOCR.PROFILE == OcrProfile.MOBILE_FAST
            and "RENDER_DPI" not in cfg.model_fields_set
            else cfg.RENDER_DPI
        )
        mode = (
            "full"
            if len(models) == 2
            else ("line_items" if models[0].line_items_only else "body")
        )
        service = cls(
            tuple(models),
            InvoiceAttachmentPreprocessor(
                cache,
                detector,
                processors,
                render_dpi=render_dpi,
                digital_render_dpi=cfg.DIGITAL_RENDER_DPI,
                pdf_text_mode=cfg.PDF_TEXT_MODE,
                digital_min_words=cfg.DIGITAL_MIN_WORDS,
                digital_max_single_image_coverage=cfg.DIGITAL_MAX_SINGLE_IMAGE_COVERAGE,
                digital_max_total_image_coverage=cfg.DIGITAL_MAX_TOTAL_IMAGE_COVERAGE,
                docile_raw=docile_raw,
                refresh_ocr=refresh_ocr,
                persist_images=cfg.CACHE_IMAGES,
            ),
            batch_size=cfg.BATCH_SIZE,
            observer=active_observer,
            use_fp16=cfg.USE_FP16,
        )
        if (
            docile_raw is None
            and cfg.PDF_TEXT_MODE != PdfTextMode.DIGITAL_ONLY
            and (warmup_ocr or cfg.WARMUP_OCR)
        ):
            warmup_started = perf_counter()
            service.warmup()
            startup_steps.append(
                (
                    "PaddleOCRDetector.warmup",
                    (perf_counter() - warmup_started) * 1000.0,
                )
            )
        startup_steps_ms = {}
        for key, elapsed in startup_steps:
            startup_steps_ms[key] = startup_steps_ms.get(key, 0.0) + elapsed
        active_observer.on_startup(
            StartupBenchmarkRecord(
                record_type="startup",
                mode=mode,
                device=str(device),
                model_ids=tuple(model.model_id for model in models),
                steps_ms=startup_steps_ms,
                total_ms=(perf_counter() - startup_started) * 1000.0,
            )
        )
        return service

    @staticmethod
    def _image_options(processor: LayoutLMv3ImageProcessor) -> tuple:
        """Read the options that affect the shared image tensor."""
        return tuple(
            getattr(processor, name, None)
            for name in (
                "do_resize",
                "size",
                "resample",
                "do_rescale",
                "rescale_factor",
                "do_normalize",
                "image_mean",
                "image_std",
            )
        )

    def warmup(self) -> float:
        """Load OCR and run one dummy pass during pod startup."""
        return self.preprocessor.detector.warmup()

    def prepare_attachment(self, pdf_path: Path) -> PreparedInvoiceAttachment:
        """Prepare the PDF once for all warm models."""
        tracker = DocumentTimingTracker(self.observer, document_id=pdf_path.stem)
        return self.preprocessor.prepare(pdf_path, timing=tracker)

    @torch.inference_mode()
    def predict_prepared(
        self, prepared: PreparedInvoiceAttachment, *, trace_output: Path | None = None
    ) -> dict:
        """Extract public fields from the prepared attachment.

        Args:
            prepared: Pages prepared for the input sizes of the loaded models.
            trace_output: Path for a new JSON file with per-model diagnostics.

        Returns:
            Invoice fields, items, or both, with model and document metadata.
            Enabling the trace leaves this payload unchanged.

        Raises:
            FileExistsError: The trace path already exists.
        """
        if trace_output is not None:
            self._validate_trace_output(trace_output, prepared.pdf_path)
        tracker = prepared.timing_tracker
        if tracker is None or tracker.finished:
            tracker = DocumentTimingTracker(
                self.observer, document_id=prepared.pdf_path.stem
            )
        window_counts: dict[str, int] = {
            ("items" if loaded.line_items_only else "body"): 0 for loaded in self.models
        }
        outputs = []
        decoded_outputs = []
        for loaded in self.models:
            role = "items" if loaded.line_items_only else "body"
            source = (
                prepared.row_pages if loaded.line_items_only else prepared.block_pages
            )
            pages = self._window_pages(source, loaded.layout)
            decoded = loaded.inspector.decode_windows(
                self._window_batches(
                    loaded,
                    prepared,
                    pages,
                    timing=tracker,
                    role=role,
                    window_counts=window_counts,
                ),
                pages,
                loaded.layout,
                use_crf=loaded.model.crf is not None,
                o_bias=loaded.model.o_bias,
                collect_word_trace=trace_output is not None,
                timing=tracker,
                timing_role=role,
            )
            decoded_outputs.append(decoded)
            outputs.append(
                loaded.inspector.assemble(decoded, timing=tracker, role=role)
            )
        mode = (
            "full"
            if len(self.models) == 2
            else ("line_items" if self.models[0].line_items_only else "body")
        )
        merge_context = tracker.measure("LayoutLMDocumentInspector", "merge")
        with merge_context:
            result = LayoutLMDocumentInspector.merge(
                outputs,
                {
                    "document_id": prepared.pdf_path.stem,
                    "mode": mode,
                    "prediction_contract": PREDICTION_CONTRACT,
                    "model_ids": [model.model_id for model in self.models],
                    "render_dpi": self.preprocessor.render_dpi,
                },
            )
        normalize_context = tracker.measure("MonetaryNormalizer", "normalize")
        with normalize_context:
            result = MonetaryNormalizer.normalize(
                result,
                spans=[
                    span
                    for decoded in decoded_outputs
                    for span in decoded.spans_after_cutoff
                ],
                context_words=[
                    word
                    for decoded in decoded_outputs
                    for word in decoded.context_words
                ],
            )
        if trace_output is not None:
            self._write_trace(
                trace_output,
                {
                    **result["metadata"],
                    "ocr": {
                        "source": prepared.ocr_source,
                        "cache_path": str(prepared.ocr_cache_path)
                        if prepared.ocr_cache_path is not None
                        else None,
                        "cache_hit": prepared.ocr_cache_hit,
                        "pages": list(prepared.ocr_pages),
                    },
                    "models": result.pop("trace"),
                },
            )
        if tracker.active:
            self.observer.on_invoice(
                InvoiceBenchmarkRecord(
                    record_type="invoice",
                    document_id=prepared.pdf_path.stem,
                    pdf_path=str(prepared.pdf_path),
                    mode=mode,
                    device=str(self.models[0].device),
                    page_count=len(prepared.row_pages),
                    word_count=sum(len(page["words"]) for page in prepared.row_pages),
                    ocr_source=prepared.ocr_source,
                    ocr_cache_hit=prepared.ocr_cache_hit,
                    window_counts=dict(window_counts),
                    steps_ms=dict(tracker.steps_ms),
                    steps=tuple(tracker.steps),
                    total_ms=tracker.total_ms,
                )
            )
        tracker.close_invoice()
        return result

    def predict_pdf(self, pdf_path: Path, *, trace_output: Path | None = None) -> dict:
        """Prepare a PDF and run all configured models."""
        if trace_output is not None:
            self._validate_trace_output(trace_output, pdf_path)
        return self.predict_prepared(
            self.prepare_attachment(pdf_path), trace_output=trace_output
        )

    @staticmethod
    def _window_pages(source: list[dict], layout: FieldHeadLayout) -> list[dict]:
        """Supply the dataset with the classifier's unused target shape."""
        pages = []
        for page in source:
            words = page["words"]
            if not words:
                continue
            labels = [0] * len(words)
            record = {**page, "labels": labels}
            if layout.mode == ClassifierMode.GROUPED:
                record.update(
                    head_groups=layout.groups, labels=[labels] * layout.num_heads
                )
            elif layout.mode == ClassifierMode.INDEPENDENT:
                record.update(
                    field_order=tuple(layout.schema.field_to_entity),
                    labels=[labels] * layout.num_heads,
                )
            pages.append(record)
        return pages

    def _window_batches(
        self,
        loaded: LoadedLayoutLMModel,
        prepared: PreparedInvoiceAttachment,
        pages: list[dict],
        *,
        timing: DocumentTimingTracker | None = None,
        role: str = "",
        window_counts: dict[str, int] | None = None,
    ) -> Iterator[InferenceWindowBatch]:
        """Encode and batch windows using pixels from attachment preparation."""
        if not pages:
            return
        tokenize_context = (
            timing.measure("InvoiceDataset", "tokenize_windows", role=role)
            if timing is not None
            else nullcontext()
        )
        with tokenize_context:
            dataset = InvoiceDataset(
                pages,
                loaded.tokenizer,
                loaded.image_processor,
                AttachmentToImageConverter(
                    LayoutLMArtifacts(self.preprocessor.cache.cache_dir)
                ),
                max_length=loaded.max_length,
                window_stride=WINDOW_STRIDE,
                id2label=loaded.schema.id2label,
                score_overlap=True,
            )
        pixels = prepared.pixel_values[loaded.input_size]
        for offset in range(0, len(dataset), self.batch_size):
            samples = dataset.samples[offset : offset + self.batch_size]
            page_indices = tuple(int(sample["page_index"]) for sample in samples)
            inputs = {
                name: torch.stack([sample[name] for sample in samples]).to(
                    loaded.device
                )
                for name in MODEL_INPUTS
            }
            inputs["pixel_values"] = torch.stack(
                [pixels[pages[index]["page"]] for index in page_indices]
            ).to(loaded.device)
            forward_context = (
                timing.measure(
                    "LayoutLMFieldExtractor",
                    "forward",
                    device=loaded.device,
                    role=role,
                )
                if timing is not None
                else nullcontext()
            )
            with forward_context:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=self._autocast_enabled(loaded.device),
                ):
                    logits = loaded.model(**inputs)
                logits = logits.float()
            if window_counts is not None:
                window_counts[role] = window_counts.get(role, 0) + len(samples)
            yield InferenceWindowBatch(
                logits,
                torch.stack([sample["labels"] for sample in samples]),
                torch.stack([sample["word_ids"] for sample in samples]),
                page_indices,
            )

    def _autocast_enabled(self, device: torch.device) -> bool:
        """Enable half-precision CUDA autocast only when requested."""
        return self.use_fp16 and device.type == "cuda"

    def _validate_trace_output(self, target: Path, pdf_path: Path) -> None:
        """Protect source files and shared cache paths from trace writes."""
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
        """Make a complete trace visible without replacing an existing file."""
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
