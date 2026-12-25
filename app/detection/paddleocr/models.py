"""Store the words and source image geometry for each page."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

type WordBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectedWord:
    """Store a word with an axis-aligned box normalized to the source image."""

    text: str
    bbox: WordBox
    page: int
    confidence: float


@dataclass(frozen=True)
class RenderedPage:
    """Store an in-memory RGB page image and its optional cache path."""

    page: int
    width: int
    height: int
    dpi: int
    rgb: np.ndarray
    path: Path | None = None


@dataclass(frozen=True)
class DetectedPage:
    """Store the dimensions and OCR words of a rendered page."""

    page: int
    width: int
    height: int
    dpi: int
    words: tuple[DetectedWord, ...]
