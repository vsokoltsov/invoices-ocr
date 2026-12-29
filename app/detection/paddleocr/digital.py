"""Extract normalized word boxes from born-digital PDF pages."""

import math
from collections.abc import Sequence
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
        *,
        data: bytes | None = None,
        document: pymupdf.Document | None = None,
    ) -> tuple[DigitalPageAttempt, ...]:
        """Evaluate every page and return its vector text attempt."""
        if document is not None:
            return self._extract_document(document, virtual_dpi, mode)
        if data is None:
            data = Path(pdf_path).read_bytes()
        with pymupdf.open(stream=data, filetype="pdf") as opened:
            return self._extract_document(opened, virtual_dpi, mode)

    def _extract_document(
        self,
        document: pymupdf.Document,
        virtual_dpi: int,
        mode: PdfTextMode,
    ) -> tuple[DigitalPageAttempt, ...]:
        """Extract all pages from an open PDF document."""
        return tuple(
            self._extract_page(document[index], index, virtual_dpi, mode)
            for index in range(len(document))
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
        words = self._deduplicate_words(self._words(page, index))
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
    def _words(page: pymupdf.Page, index: int) -> list[DetectedWord]:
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
        return words

    @staticmethod
    def _deduplicate_words(
        words: Sequence[DetectedWord],
    ) -> tuple[DetectedWord, ...]:
        """Collapse same-page duplicate same-text boxes into union boxes."""
        accepted: list[DetectedWord] = []
        indices_by_text: dict[str, list[int]] = {}
        for word in words:
            duplicate = False
            for index in indices_by_text.get(word.text, []):
                existing = accepted[index]
                if (
                    existing.page != word.page
                    or not PdfDigitalTextExtractor._is_overdrawn_box(
                        existing.bbox, word.bbox
                    )
                ):
                    continue
                union_box = (
                    min(existing.bbox[0], word.bbox[0]),
                    min(existing.bbox[1], word.bbox[1]),
                    max(existing.bbox[2], word.bbox[2]),
                    max(existing.bbox[3], word.bbox[3]),
                )
                accepted[index] = DetectedWord(
                    existing.text, union_box, existing.page, existing.confidence
                )
                duplicate = True
                break
            if not duplicate:
                indices_by_text.setdefault(word.text, []).append(len(accepted))
                accepted.append(word)
        return tuple(accepted)

    @staticmethod
    def _is_overdrawn_box(first: WordBox, second: WordBox) -> bool:
        """Report whether two normalized boxes represent one overdrawn word."""
        intersection_width = max(
            0.0, min(first[2], second[2]) - max(first[0], second[0])
        )
        intersection_height = max(
            0.0, min(first[3], second[3]) - max(first[1], second[1])
        )
        intersection = intersection_width * intersection_height
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        if union > 0 and intersection / union >= 0.75:
            return True
        min_height = min(first[3] - first[1], second[3] - second[1])
        vertical_overlap = intersection_height / min_height if min_height > 0 else 0.0
        edge_offset = max(abs(first[i] - second[i]) for i in range(4))
        return vertical_overlap >= 0.85 and edge_offset <= 0.0025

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
