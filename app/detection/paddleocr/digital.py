"""Extract normalized word boxes from born-digital PDF pages."""

import math
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.detection.paddleocr.models import (
    DetectedPage,
    DetectedWord,
    PdfTextMode,
    WordBox,
)


@dataclass(frozen=True)
class DigitalPageAttempt:
    """Store the eligibility decision and diagnostics for one PDF page."""

    page: int
    width: int
    height: int
    dpi: int
    eligible: bool
    words: tuple[DetectedWord, ...]
    max_single_image_coverage: float
    total_image_coverage: float
    reason: str

    def to_detected_page(self) -> DetectedPage | None:
        """Return the detection record for an eligible page."""
        if not self.eligible:
            return None
        return DetectedPage(
            page=self.page,
            width=self.width,
            height=self.height,
            dpi=self.dpi,
            words=self.words,
            source="pymupdf",
        )


@dataclass(frozen=True)
class PdfDigitalTextExtractor:
    """Decide page eligibility and extract born-digital word boxes."""

    min_words: int = 10
    max_single_image_coverage: float = 0.25
    max_total_image_coverage: float = 0.35
    max_garbled_rate: float = 0.02

    def extract(
        self,
        pdf_path: Path,
        mode: PdfTextMode = PdfTextMode.AUTO,
        virtual_dpi: int = 300,
    ) -> tuple[DigitalPageAttempt, ...]:
        """Evaluate every page and return its vector text attempt."""
        data = Path(pdf_path).read_bytes()
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return tuple(
                self._extract_page(page, index, virtual_dpi, mode)
                for index, page in enumerate(document)
            )

    def _extract_page(
        self,
        page: pymupdf.Page,
        index: int,
        virtual_dpi: int,
        mode: PdfTextMode,
    ) -> DigitalPageAttempt:
        """Extract one page attempt with upright dimensions and coverage."""
        width = math.ceil(page.rect.width * virtual_dpi / 72)
        height = math.ceil(page.rect.height * virtual_dpi / 72)
        max_single_coverage, total_coverage = self._image_coverage(page)
        words = self._words(page, index)
        garbled_rate = self._garbled_rate(words)
        eligible, reason = self._eligibility(
            mode, len(words), max_single_coverage, total_coverage, garbled_rate
        )
        return DigitalPageAttempt(
            page=index,
            width=width,
            height=height,
            dpi=virtual_dpi,
            eligible=eligible,
            words=words,
            max_single_image_coverage=max_single_coverage,
            total_image_coverage=total_coverage,
            reason=reason,
        )

    def _eligibility(
        self,
        mode: PdfTextMode,
        word_count: int,
        max_single_coverage: float,
        total_coverage: float,
        garbled_rate: float,
    ) -> tuple[bool, str]:
        """Apply the page guards for the selected PDF text mode."""
        if mode == PdfTextMode.OCR_ONLY:
            return False, "ocr_only"
        if mode != PdfTextMode.DIGITAL_ONLY:
            if word_count < self.min_words:
                return False, "too_few_words"
            if max_single_coverage >= self.max_single_image_coverage:
                return False, "max_single_image_coverage"
            if total_coverage >= self.max_total_image_coverage:
                return False, "max_total_image_coverage"
        if garbled_rate > self.max_garbled_rate:
            return False, "garbled_text_rate"
        return True, "eligible"

    @staticmethod
    def _words(page: pymupdf.Page, index: int) -> tuple[DetectedWord, ...]:
        """Read page words and rotate their boxes into upright coordinates."""
        words: list[DetectedWord] = []
        for raw in page.get_text("words"):
            x0, y0, x1, y1, text = raw[:5]
            token = str(text)
            if not token.strip():
                continue
            rect = pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix
            box = PdfDigitalTextExtractor._normalize_box(page, rect)
            if box is None:
                continue
            words.append(DetectedWord(token, box, index, 1.0))
        return tuple(words)

    @staticmethod
    def _normalize_box(page: pymupdf.Page, rect: pymupdf.Rect) -> WordBox | None:
        """Shift, scale, and clip a page rectangle into the unit square."""
        left = (rect.x0 - page.rect.x0) / page.rect.width
        top = (rect.y0 - page.rect.y0) / page.rect.height
        right = (rect.x1 - page.rect.x0) / page.rect.width
        bottom = (rect.y1 - page.rect.y0) / page.rect.height
        box = tuple(min(1.0, max(0.0, value)) for value in (left, top, right, bottom))
        if box[0] < box[2] and box[1] < box[3]:
            return box[0], box[1], box[2], box[3]
        return None

    @staticmethod
    def _image_coverage(page: pymupdf.Page) -> tuple[float, float]:
        """Return the largest and summed clipped raster image coverage."""
        page_area = page.rect.width * page.rect.height
        if page_area <= 0:
            return 0.0, 0.0
        max_area = 0.0
        total_area = 0.0
        for info in page.get_image_info():
            bbox = info.get("bbox")
            if not bbox:
                continue
            rect = pymupdf.Rect(bbox) * page.rotation_matrix
            clipped = rect & page.rect
            area = max(0.0, clipped.width) * max(0.0, clipped.height)
            max_area = max(max_area, area)
            total_area += area
        return max_area / page_area, total_area / page_area

    @staticmethod
    def _garbled_rate(words: tuple[DetectedWord, ...]) -> float:
        """Return the share of tokens that contain replacement or control chars."""
        if not words:
            return 0.0
        garbled = sum(
            any(
                character == "\ufffd" or ord(character) < 0x20
                for character in word.text
            )
            for word in words
        )
        return garbled / len(words)
