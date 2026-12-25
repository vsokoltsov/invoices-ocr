"""Expose the PaddleOCR runtime adapter and shared page cache."""

from app.detection.paddleocr.cache import PdfPageCache
from app.detection.paddleocr.engine import PaddleOCRDetector
from app.detection.paddleocr.models import DetectedPage, DetectedWord, RenderedPage
from app.detection.paddleocr.postprocess import PaddleWordSplitter

__all__ = [
    "DetectedPage",
    "DetectedWord",
    "PaddleOCRDetector",
    "PaddleWordSplitter",
    "PdfPageCache",
    "RenderedPage",
]
