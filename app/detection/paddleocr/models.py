"""Store the words and source image geometry for each page."""

from dataclasses import dataclass

type WordBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectedWord:
    """Store a word with an axis-aligned box normalized to the source image."""

    text: str
    bbox: WordBox
    page: int
    confidence: float


@dataclass(frozen=True)
class DetectedPage:
    """Store the dimensions and OCR words of a rendered page."""

    page: int
    width: int
    height: int
    dpi: int
    words: tuple[DetectedWord, ...]
