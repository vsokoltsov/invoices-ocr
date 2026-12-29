"""Format OCR pages into mT5 encoder inputs with spatial and page budgets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from app.aggregates.mt5.params import MT5MultiPageMode, MT5SpatialMode
from app.extraction.mt5.codec import MT5TargetCodec


@dataclass(frozen=True)
class EncoderPageFormatter:
    """Build deterministic encoder prompts for mT5 from OCR page records."""

    max_source_length: int = 1024
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE
    column_gap: float = 0.12

    def __post_init__(self) -> None:
        """Validate the length and column gap, and normalize enum settings."""
        if self.max_source_length < 16:
            raise ValueError("max_source_length must be at least 16")
        if not 0.0 < self.column_gap <= 1.0:
            raise ValueError("column_gap must be greater than 0 and at most 1")
        object.__setattr__(
            self, "multi_page_mode", MT5MultiPageMode(self.multi_page_mode)
        )
        object.__setattr__(self, "spatial_mode", MT5SpatialMode(self.spatial_mode))

    @staticmethod
    def quantize(value: float) -> int:
        """Quantize a normalized or 0..1000 coordinate to the 0..99 grid."""
        normalized = float(value) / 1000.0 if float(value) > 1.0 else float(value)
        return max(0, min(99, int(round(normalized * 99))))

    @classmethod
    def _normalized_box(cls, box: Sequence[float]) -> tuple[float, float, float, float]:
        """Return a normalized box from either 0..1 or 0..1000 coordinates."""
        values = [float(value) for value in box]
        if any(value > 1.0 for value in values):
            values = [value / 1000.0 for value in values]
        x0, y0, x1, y1 = values
        return x0, y0, x1, y1

    @classmethod
    def _rows(
        cls,
        words: Sequence[str],
        boxes: Sequence[Sequence[float]],
        *,
        column_gap: float = 0.12,
    ) -> list[list[int]]:
        """Group consecutive words into visual line segments in XYCut order."""
        if not words:
            return []
        normalized = [cls._normalized_box(box) for box in boxes]
        heights = [max(0.0, box[3] - box[1]) for box in normalized]
        positive = [height for height in heights if height > 0]
        tolerance = (sorted(positive)[len(positive) // 2] if positive else 0.02) * 0.5
        rows: list[list[int]] = []
        centers: list[float] = []
        for index, (x0, y0, _, y1) in enumerate(normalized):
            center = (y0 + y1) / 2
            if (
                index == 0
                or x0 < normalized[index - 1][0]
                or x0 - normalized[index - 1][2] > column_gap
                or abs(center - median(centers)) > tolerance
            ):
                rows.append([])
                centers = []
            rows[-1].append(index)
            centers.append(center)
        return rows

    def format_page(self, page: Mapping) -> str:
        """Format one page record into encoder tokens."""
        page_index = int(page.get("page", 0))
        words = list(page.get("words", []))
        boxes = list(page.get("boxes", []))
        if len(words) != len(boxes):
            raise ValueError("Each word must have one box")
        tokens = [f"<page:{page_index}>"]
        rows = self._rows(words, boxes, column_gap=self.column_gap)
        for row in rows:
            if self.spatial_mode == MT5SpatialMode.LINE_YX:
                row_boxes = [self._normalized_box(boxes[index]) for index in row]
                x = min(box[0] for box in row_boxes)
                centers = [(box[1] + box[3]) / 2 for box in row_boxes]
                y = sorted(centers)[len(centers) // 2]
                tokens.append(f"<x:{self.quantize(x):02d}><y:{self.quantize(y):02d}>")
            else:
                tokens.append(MT5TargetCodec.LINE_TOKEN)
            for index in row:
                if self.spatial_mode == MT5SpatialMode.WORD_BBOX:
                    x0, y0, x1, y1 = self._normalized_box(boxes[index])
                    tokens.append(
                        f"<x:{self.quantize(x0):02d}><y:{self.quantize(y0):02d}>"
                        f"<x:{self.quantize(x1):02d}><y:{self.quantize(y1):02d}>"
                    )
                tokens.append(str(words[index]))
        return " ".join(tokens)

    def _truncate_words(self, tokens: list[str]) -> list[str]:
        """Keep the first and last whitespace words within the budget."""
        if len(tokens) <= self.max_source_length:
            return tokens
        head = (self.max_source_length + 1) // 2
        tail = self.max_source_length - head
        return tokens[:head] + tokens[-tail:]

    def format(self, pages: Sequence[Mapping]) -> list[str]:
        """Return prompts with a whitespace-word budget for string inspection."""
        return [
            " ".join(self._truncate_words(prompt.split()))
            for prompt in self.format_untruncated(pages)
        ]

    def format_untruncated(self, pages: Sequence[Mapping]) -> list[str]:
        """Return one full document prompt or one full prompt per page."""
        ordered = sorted(pages, key=lambda page: int(page.get("page", 0)))
        prompts = [self.format_page(page) for page in ordered]
        if self.multi_page_mode == MT5MultiPageMode.PAGE_CHUNK:
            return prompts
        return [" ".join(prompts)]

    def encode_pages(
        self, pages: Sequence[Mapping], tokenizer: Any
    ) -> list[dict[str, Any]]:
        """Encode prompts with a subword budget that reserves a trailing EOS.

        Args:
            pages: Document page records with words and boxes.
            tokenizer: Tokenizer with ``eos_token_id`` and ``pad_token_id``.

        Returns:
            One token and attention-mask mapping per page or document prompt.
        """
        encoded = []
        for prompt in self.format_untruncated(pages):
            source = tokenizer(prompt, add_special_tokens=True, truncation=False)
            ids = list(source["input_ids"])
            if len(ids) > self.max_source_length:
                suffix = []
                if ids[-1] == tokenizer.eos_token_id:
                    suffix = [ids.pop()]
                budget = self.max_source_length - len(suffix)
                head = (budget + 1) // 2
                tail = budget - head
                ids = ids[:head] + ids[-tail:] + suffix
            encoded.append(
                {"input_ids": ids, "attention_mask": [1] * len(ids), "prompt": prompt}
            )
        return encoded
