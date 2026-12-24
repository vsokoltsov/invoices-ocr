"""Run word detection with either supported PaddleOCR API."""

import importlib
import inspect
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from PIL import Image

from app.config import PaddleOCRConfig
from app.detection.paddleocr.cache import PdfPageCache
from app.detection.paddleocr.models import DetectedPage
from app.detection.paddleocr.postprocess import PaddleWordSplitter

if TYPE_CHECKING:
    from app.extraction.layoutlm.benchmark import DocumentTimingTracker


class PaddleOCRDetector:
    """Keep the OCR backend warm and cache results for rendered PDFs."""

    def __init__(self, config: PaddleOCRConfig, cache: PdfPageCache) -> None:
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

        if self.config.DEVICE == "mps":
            msg = "PaddleOCR does not support MPS. Set PADDLEOCR_DEVICE=cpu."
            raise ValueError(msg)
        backend = paddleocr.PaddleOCR
        parameters = inspect.signature(backend).parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        modern = hasattr(backend, "predict") or "use_doc_unwarping" in parameters
        options = {"lang": self.config.LANG}
        if modern:
            options.update(
                use_doc_unwarping=False,
                use_doc_orientation_classify=False,
                use_textline_orientation=self.config.USE_TEXTLINE_ORIENTATION,
            )
            if self.config.DEVICE != "auto":
                options["device"] = "gpu:0" if self.config.DEVICE == "cuda" else "cpu"
            if self.config.DET_MODEL_DIR:
                options["text_detection_model_dir"] = self.config.DET_MODEL_DIR
            if self.config.REC_MODEL_DIR:
                options["text_recognition_model_dir"] = self.config.REC_MODEL_DIR
        else:
            options["use_angle_cls"] = self.config.USE_TEXTLINE_ORIENTATION
            options["use_gpu"] = self.config.DEVICE == "cuda"
            if self.config.DET_MODEL_DIR:
                options["det_model_dir"] = self.config.DET_MODEL_DIR
            if self.config.REC_MODEL_DIR:
                options["rec_model_dir"] = self.config.REC_MODEL_DIR
        if "return_word_box" in parameters:
            options["return_word_box"] = True
        return backend(
            **{
                key: value
                for key, value in options.items()
                if accepts_kwargs or key in parameters
            }
        )

    def _detect_page(self, path: Path, page: int, dpi: int) -> DetectedPage:
        """Detect words in the same source PNG used by the image processor."""
        with Image.open(path) as image:
            width, height = image.size
        if hasattr(self._backend, "predict"):
            predict = self._backend.predict
            parameters = inspect.signature(predict).parameters
            options = {}
            if "return_word_box" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            ):
                options["return_word_box"] = True
            raw = predict(str(path), **options)
        else:
            raw = self._backend.ocr(str(path), cls=self.config.USE_TEXTLINE_ORIENTATION)
        return DetectedPage(
            page,
            width,
            height,
            dpi,
            self._splitter.split(raw, width=width, height=height, page=page),
        )
