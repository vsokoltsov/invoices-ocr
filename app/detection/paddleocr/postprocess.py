"""Convert PaddleOCR results into normalized word boxes."""

import math
import re
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from app.detection.paddleocr.models import DetectedWord, WordBox


class PaddleWordSplitter:
    """Use native word boxes when present and split line boxes otherwise."""

    def __init__(self, min_confidence: float = 0.30) -> None:
        """Set the minimum confidence for accepted OCR text."""
        self.min_confidence = min_confidence

    def split(
        self, raw: Any, *, width: int, height: int, page: int
    ) -> tuple[DetectedWord, ...]:
        """Convert one page of PaddleOCR results into word boxes.

        Args:
            raw: PaddleOCR 2.x line records or a 3.x page result.
            width: Source image width in pixels.
            height: Source image height in pixels.
            page: Zero-based PDF page number.

        Returns:
            Words with boxes normalized to the source image. If the result has
            only a line box, each word gets a share based on its character span.
        """
        words = []
        for text, score, polygon in self._detections(raw):
            confidence = float(score)
            if not math.isfinite(confidence) or confidence < self.min_confidence:
                continue
            tokens = list(re.finditer(r"\S+", text))
            if not tokens:
                continue
            box = self._normalize(polygon, width, height)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            start, end = tokens[0].start(), tokens[-1].end()
            step = (x1 - x0) / (end - start)
            for token in tokens:
                left = (
                    x0
                    if token.start() == start
                    else x0 + step * (token.start() - start)
                )
                right = x1 if token.end() == end else x0 + step * (token.end() - start)
                if left < right:
                    words.append(
                        DetectedWord(
                            token.group(), (left, y0, right, y1), page, confidence
                        )
                    )
        return tuple(words)

    @classmethod
    def _detections(cls, raw: Any) -> Iterator[tuple[str, float, Any]]:
        """Read page results or the line records returned by PaddleOCR 2.x."""
        if raw is None:
            return
        result = raw if isinstance(raw, Mapping) else getattr(raw, "json", None)
        if isinstance(result, Mapping):
            yield from cls._result_detections(result.get("res", result))
        elif (
            isinstance(raw, (tuple, list))
            and len(raw) == 2
            and isinstance(raw[1], (tuple, list))
            and len(raw[1]) == 2
            and isinstance(raw[1][0], str)
        ):
            yield raw[1][0], raw[1][1], raw[0]
        else:
            for entry in raw:
                yield from cls._detections(entry)

    @staticmethod
    def _result_detections(
        result: Mapping[str, Any],
    ) -> Iterator[tuple[str, float, Any]]:
        """Read native word boxes or recognition-aligned line polygons."""
        texts = result.get("rec_texts", ())
        scores = result.get("rec_scores", ())
        polygons = result.get("rec_polys")
        if polygons is None or len(polygons) == 0:
            polygons = result.get("dt_polys", ())
        word_boxes = result.get("text_word_boxes")
        if word_boxes is None:
            word_boxes = result.get("text_word_region")
        if word_boxes is None:
            word_boxes = result.get("rec_word_boxes", ())
        word_texts = result.get("text_word", ())
        for index, (text, score) in enumerate(zip(texts, scores, strict=True)):
            if index < len(word_boxes) and len(word_boxes[index]):
                tokens = word_texts[index] if index < len(word_texts) else text.split()
                if len(tokens) == len(word_boxes[index]):
                    for token, box in zip(tokens, word_boxes[index], strict=True):
                        yield token, score, box
                    continue
            if index < len(polygons):
                yield text, score, polygons[index]

    @staticmethod
    def _normalize(polygon: Any, width: int, height: int) -> WordBox | None:
        """Clip a polygon or a native rectangle to the image bounds."""
        points = np.asarray(polygon, dtype=float).reshape(-1, 2)
        if not len(points) or not np.isfinite(points).all():
            return None
        x0, y0 = points.min(axis=0) / (width, height)
        x1, y1 = points.max(axis=0) / (width, height)
        x0, y0, x1, y1 = (float(value) for value in np.clip((x0, y0, x1, y1), 0, 1))
        if x0 < x1 and y0 < y1:
            return x0, y0, x1, y1
        return None
