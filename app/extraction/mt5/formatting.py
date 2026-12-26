"""Format OCR pages into mT5 encoder inputs with spatial and page budgets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.aggregates.mt5.params import MT5MultiPageMode, MT5SpatialMode
from app.extraction.mt5.codec import MT5TargetCodec


@dataclass(frozen=True)
class EncoderPageFormatter:
    """Build deterministic encoder prompts for mT5 from OCR page records."""

    max_source_length: int = 1024
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE

    def __post_init__(self) -> None:
        """Validate the length budget and normalize enum settings."""
        if self.max_source_length < 16:
            raise ValueError("max_source_length must be at least 16")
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
        cls, words: Sequence[str], boxes: Sequence[Sequence[float]]
    ) -> list[list[int]]:
        """Group word indices into visual rows using vertical center tolerance."""
        if not words:
            return []
        boxes = [cls._normalized_box(box) for box in boxes]
        heights = [max(0.0, box[3] - box[1]) for box in boxes]
        positive = [height for height in heights if height > 0]
        tolerance = (sorted(positive)[len(positive) // 2] if positive else 0.02) * 0.5
        indices = sorted(
            range(len(words)),
            key=lambda index: (
                (boxes[index][1] + boxes[index][3]) / 2,
                boxes[index][0],
            ),
        )
        rows: list[list[int]] = []
        centers: list[list[float]] = []
        for index in indices:
            center = (boxes[index][1] + boxes[index][3]) / 2
            if not rows:
                rows.append([index])
                centers.append([center])
                continue
            row_center = sorted(centers[-1])[len(centers[-1]) // 2]
            if center - row_center > tolerance:
                rows.append([index])
                centers.append([center])
            else:
                rows[-1].append(index)
                centers[-1].append(center)
        return [sorted(row, key=lambda index: boxes[index][0]) for row in rows]

    def format_page(self, page: Mapping) -> str:
        """Format one page record into encoder tokens."""
        page_index = int(page.get("page", 0))
        words = list(page.get("words", []))
        boxes = list(page.get("boxes", []))
        if len(words) != len(boxes):
            raise ValueError("Each word must have one box")
        tokens = [f"<page:{page_index}>"]
        rows = self._rows(words, boxes)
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

    def _truncate(self, tokens: list[str]) -> list[str]:
        """Apply the head+tail token budget so final-page totals survive."""
        if len(tokens) <= self.max_source_length:
            return tokens
        head = (self.max_source_length + 1) // 2
        tail = self.max_source_length - head
        return tokens[:head] + tokens[-tail:]

    def format(self, pages: Sequence[Mapping]) -> list[str]:
        """Return one encoder prompt per model example.

        Args:
            pages: Document page records with words and boxes.

        Returns:
            One prompt for head_tail mode, or one prompt per page for page_chunk.
        """
        ordered = sorted(pages, key=lambda page: int(page.get("page", 0)))
        if self.multi_page_mode == MT5MultiPageMode.PAGE_CHUNK:
            return [
                " ".join(self._truncate(self.format_page(page).split()))
                for page in ordered
            ]
        tokens = " ".join(self.format_page(page) for page in ordered).split()
        return [" ".join(self._truncate(tokens))]
