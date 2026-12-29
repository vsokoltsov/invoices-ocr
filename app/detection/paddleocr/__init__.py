"""Expose the PaddleOCR runtime adapter and shared page cache."""

from app.detection.paddleocr.cache import PdfPageCache
from app.detection.paddleocr.digital import (
    DigitalPageAttempt,
    PdfDigitalTextExtractor,
)
from app.detection.paddleocr.engine import PaddleOCRDetector
from app.detection.paddleocr.models import (
    DetectedPage,
    DetectedWord,
    OcrProfile,
    PdfTextMode,
    RenderedPage,
)
from app.detection.paddleocr.postprocess import PaddleWordSplitter

__all__ = [
    "DetectedPage",
    "DetectedWord",
    "DigitalPageAttempt",
    "OcrProfile",
    "PaddleOCRDetector",
    "PaddleWordSplitter",
    "PdfDigitalTextExtractor",
    "PdfPageCache",
    "PdfTextMode",
    "RenderedPage",
]
