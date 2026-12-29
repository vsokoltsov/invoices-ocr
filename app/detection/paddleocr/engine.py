"""Run word detection with either supported PaddleOCR API."""

import importlib
import inspect
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from app.detection.paddleocr.cache import PdfPageCache
from app.detection.paddleocr.models import DetectedPage, RenderedPage
from app.detection.paddleocr.postprocess import PaddleWordSplitter
from app.pipelines.device import DeviceSelector

if TYPE_CHECKING:
    from app.config import PaddleOCRConfig
    from app.extraction.layoutlm.benchmark import DocumentTimingTracker

_LOGGER = logging.getLogger(__name__)


class PaddleOCRDetector:
    """Keep the OCR backend warm and cache results for rendered PDFs."""

    def __init__(self, config: "PaddleOCRConfig", cache: PdfPageCache) -> None:
        """Set the OCR and cache options without importing the backend."""
        self.config = config.model_copy()
        self.cache = cache
        self._backend: Any = None
        self._lock = Lock()
        self._splitter = PaddleWordSplitter(self.config.MIN_CONFIDENCE)
        self.timing_tracker: DocumentTimingTracker | None = None

    def detect_pdf(
        self, pdf_path: Path, render_dpi: int = 300, *, refresh: bool = False
    ) -> tuple[DetectedPage, ...]:
        """Render the PDF if needed and detect words on its page images."""
        return self.detect_rendered(
            self.cache.render(pdf_path, render_dpi), render_dpi, refresh=refresh
        )

    def detect_rendered(
        self, paths: tuple[Path, ...], render_dpi: int, *, refresh: bool = False
    ) -> tuple[DetectedPage, ...]:
        """Detect words on the rendered images for one PDF.

        Args:
            paths: Cached PNGs in PDF page order, all from the same PDF.
            render_dpi: Resolution used to render every image in pixels per inch.
            refresh: Run the backend even when cached OCR matches these settings.

        Returns:
            One detection record per page, including pages with no detected words.
        """
        if not paths:
            return ()
        cache_path = self.cache.ocr_path(
            paths[0], render_dpi, self.config.model_dump_json()
        )
        with self._lock:
            if not refresh and cache_path.is_file():
                return self.cache.load_ocr(cache_path)
            if self._backend is None:
                self._backend = self._load_backend()
            pages = tuple(
                self._detect_page(path, page, render_dpi)
                for page, path in enumerate(paths)
            )
            self.cache.save_ocr(cache_path, pages)
        return pages

    def detect_rendered_with_status(
        self, paths: tuple[Path, ...], render_dpi: int, *, refresh: bool = False
    ) -> tuple[tuple[DetectedPage, ...], Path | None, bool]:
        """Detect words and report the OCR cache path and hit status."""
        if not paths:
            return (), None, False
        cache_path = self.cache.ocr_path(
            paths[0], render_dpi, self.config.model_dump_json()
        )
        cache_hit = not refresh and cache_path.is_file()
        return (
            self.detect_rendered(paths, render_dpi, refresh=refresh),
            cache_path,
            cache_hit,
        )

    def detect_pages_with_status(
        self,
        pages: Sequence[RenderedPage],
        *,
        cache_dir: Path | None = None,
        refresh: bool = False,
    ) -> tuple[tuple[DetectedPage, ...], Path | None, bool]:
        """Detect words on in-memory RGB pages and report cache status.

        Args:
            pages: Rendered RGB pages in PDF page order.
            cache_dir: Directory for the OCR JSON cache. None uses the directory
                of the first page path.
            refresh: Run the backend even when cached OCR matches these settings.

        Returns:
            Detection records, the OCR cache path, and whether the cache was read.

        Raises:
            ValueError: The pages are empty or no cache directory is available.
        """
        if not pages:
            return (), None, False
        if cache_dir is None:
            first_path = pages[0].path
            if first_path is None:
                raise ValueError("cache_dir is required for in-memory pages")
            cache_dir = first_path.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        render_dpi = pages[0].dpi
        selected_pages = [page.page for page in pages]
        cache_path = self.cache.ocr_path(
            cache_dir / "page_0000.png",
            render_dpi,
            f"{self.config.model_dump_json()}:{selected_pages}",
        )
        with self._lock:
            if not refresh and cache_path.is_file():
                return self.cache.load_ocr(cache_path), cache_path, True
            if self._backend is None:
                self._backend = self._load_backend()
            detections = self._detect_pages(pages)
            self.cache.save_ocr(cache_path, detections)
        return detections, cache_path, False

    def download_models(self) -> None:
        """Initialize the backend so PaddleX downloads and caches model weights."""
        with self._lock:
            if self._backend is None:
                self._backend = self._load_backend()

    def warmup(self) -> float:
        """Load the backend and run one dummy RGB inference pass."""
        started = perf_counter()
        dummy = RenderedPage(
            page=0,
            width=64,
            height=64,
            dpi=300,
            rgb=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        with self._lock:
            if self._backend is None:
                self._backend = self._load_backend()
            self._detect_pages((dummy,))
        return (perf_counter() - started) * 1000.0

    def _load_backend(self) -> Any:
        """Load the installed PaddleOCR API and report its initialization."""
        context = (
            self.timing_tracker.measure("PaddleOCRDetector", "load_backend")
            if self.timing_tracker is not None
            else nullcontext()
        )
        with context:
            return self._build_backend()

    def _build_backend(self) -> Any:
        """Match constructor options to the installed PaddleOCR API."""
        try:
            paddleocr = importlib.import_module("paddleocr")
        except ImportError as error:
            message = (
                "PaddleOCR runtime unavailable. CPU: "
                'uv pip install "paddlepaddle>=3.0.0" "paddleocr>=2.9.1". '
                "CUDA 12.6: uv pip install paddlepaddle-gpu "
                "-i https://www.paddlepaddle.org.cn/packages/stable/cu126/ "
                'and uv pip install "paddleocr>=2.9.1".'
            )
            raise RuntimeError(message) from error

        requested = str(self.config.DEVICE)
        if requested == "mps":
            msg = "PaddleOCR does not support MPS. Set PADDLEOCR_DEVICE=cpu."
            raise ValueError(msg)
        resolved_device = DeviceSelector(requested).resolve()
        use_cuda = resolved_device.type == "cuda"
        backend = paddleocr.PaddleOCR
        parameters = inspect.signature(backend).parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        modern = hasattr(backend, "predict") or "use_doc_unwarping" in parameters
        options: dict[str, Any] = {"lang": self.config.LANG}
        if modern:
            options.update(
                use_doc_unwarping=False,
                use_doc_orientation_classify=False,
                use_textline_orientation=self.config.USE_TEXTLINE_ORIENTATION,
                device="gpu:0" if use_cuda else "cpu",
                text_recognition_batch_size=self.config.REC_BATCH_SIZE,
                text_det_limit_side_len=self.config.DET_LIMIT_SIDE_LEN,
                text_det_limit_type="max",
            )
            if self.config.DET_MODEL_DIR:
                options["text_detection_model_dir"] = self.config.DET_MODEL_DIR
            if self.config.REC_MODEL_DIR:
                options["text_recognition_model_dir"] = self.config.REC_MODEL_DIR
        else:
            options["use_angle_cls"] = self.config.USE_TEXTLINE_ORIENTATION
            options["use_gpu"] = use_cuda
            options.update(
                rec_batch_num=self.config.REC_BATCH_SIZE,
                det_limit_side_len=self.config.DET_LIMIT_SIDE_LEN,
                det_limit_type="max",
            )
            if self.config.DET_MODEL_DIR:
                options["det_model_dir"] = self.config.DET_MODEL_DIR
            if self.config.REC_MODEL_DIR:
                options["rec_model_dir"] = self.config.REC_MODEL_DIR
        if use_cuda:
            options["precision"] = self.config.PRECISION
        if self.config.DET_MODEL_NAME:
            options["text_detection_model_name"] = self.config.DET_MODEL_NAME
        if self.config.REC_MODEL_NAME:
            options["text_recognition_model_name"] = self.config.REC_MODEL_NAME
        if self.config.ENABLE_HPI:
            options["enable_hpi"] = True
        if "return_word_box" in parameters:
            options["return_word_box"] = True
        filtered_options = {
            key: value
            for key, value in options.items()
            if accepts_kwargs or key in parameters
        }
        if filtered_options.get("enable_hpi") is True:
            try:
                return backend(**filtered_options)
            except (
                RuntimeError,
                ImportError,
                ModuleNotFoundError,
                ValueError,
                OSError,
            ) as error:
                _LOGGER.warning(
                    "PaddleOCR HPI enable_hpi initialization failed; retrying without it: %s",
                    error,
                )
                return backend(
                    **{
                        key: value
                        for key, value in filtered_options.items()
                        if key != "enable_hpi"
                    }
                )
        return backend(**filtered_options)

    @staticmethod
    def _predict_options(predict: Any) -> dict[str, bool]:
        """Select supported keyword options for the batch predict method."""
        parameters = inspect.signature(predict).parameters
        options: dict[str, bool] = {}
        if "return_word_box" in parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            options["return_word_box"] = True
        return options

    def _detect_page(self, path: Path, page: int, dpi: int) -> DetectedPage:
        """Detect words in the same source PNG used by the image processor."""
        with Image.open(path) as image:
            width, height = image.size
        if hasattr(self._backend, "predict"):
            predict = self._backend.predict
            raw = predict(str(path), **self._predict_options(predict))
        else:
            raw = self._backend.ocr(str(path), cls=self.config.USE_TEXTLINE_ORIENTATION)
        return DetectedPage(
            page,
            width,
            height,
            dpi,
            self._splitter.split(raw, width=width, height=height, page=page),
        )

    def _detect_pages(self, pages: Sequence[RenderedPage]) -> tuple[DetectedPage, ...]:
        """Detect words on in-memory RGB pages without opening PNG files."""
        images = [page.rgb for page in pages]
        if hasattr(self._backend, "predict"):
            predict = self._backend.predict
            options = self._predict_options(predict)
            if len(images) == 1:
                raws = [predict(images[0], **options)]
            else:
                raws = list(predict(images, **options))
        else:
            raws = [
                self._backend.ocr(image, cls=self.config.USE_TEXTLINE_ORIENTATION)
                for image in images
            ]
        return tuple(
            DetectedPage(
                page.page,
                page.width,
                page.height,
                page.dpi,
                self._splitter.split(
                    raw, width=page.width, height=page.height, page=page.page
                ),
            )
            for page, raw in zip(pages, raws, strict=True)
        )
