"""Check which PaddleOCR text and source boxes reach inference."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.detection.paddleocr import PaddleWordSplitter

QUAD = [[-3, 10], [100, 8], [102, 30], [0, 27]]
TEXT = "Widget A 2 10.00 20.00"


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            [[[QUAD, (TEXT, 0.9)], [QUAD, ("reject", 0.29)], [QUAD, (" ", 0.8)]]],
            id="paddle-2",
        ),
        pytest.param(
            [
                {
                    "rec_texts": [TEXT, "reject", " "],
                    "rec_scores": np.array([0.9, 0.29, 0.8]),
                    "dt_polys": np.array([QUAD] * 3),
                }
            ],
            id="paddle-3",
        ),
    ],
)
def test_split_clips_and_divides_line_boxes_by_character_width(raw: Any) -> None:
    words = PaddleWordSplitter().split(raw, width=100, height=50, page=2)

    assert [word.text for word in words] == TEXT.split()
    assert all(word.page == 2 and word.confidence == 0.9 for word in words)
    assert all(
        0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        for x0, y0, x1, y1 in (word.bbox for word in words)
    )
    assert all(left.bbox[2] <= right.bbox[0] for left, right in zip(words, words[1:]))
    assert words[0].bbox == pytest.approx((0, 0.16, len("Widget") / len(TEXT), 0.6))
    assert words[-1].bbox[2] == 1


@pytest.mark.parametrize(
    ("key", "boxes"),
    [
        ("text_word_boxes", [[20, 10, 30, 25], [35, 10, 85, 25]]),
        (
            "text_word_region",
            [
                [[20, 10], [30, 10], [30, 25], [20, 25]],
                [[35, 10], [85, 10], [85, 25], [35, 25]],
            ],
        ),
    ],
)
def test_native_word_boxes_override_proportional_boxes(key: str, boxes: list) -> None:
    raw = SimpleNamespace(
        json={
            "res": {
                "rec_texts": ["Narrow wide"],
                "rec_scores": [0.8],
                "rec_polys": [QUAD],
                "text_word": [["Narrow", "wide"]],
                key: [boxes],
            }
        }
    )

    words = PaddleWordSplitter().split([raw], width=100, height=50, page=0)

    assert [word.bbox for word in words] == [
        (0.2, 0.2, 0.3, 0.5),
        (0.35, 0.2, 0.85, 0.5),
    ]


def test_native_word_boxes_regroup_punctuation_into_whitespace_tokens() -> None:
    raw = SimpleNamespace(
        json={
            "res": {
                "rec_texts": ["Total: $3,966.00"],
                "rec_scores": [0.9],
                "rec_polys": [QUAD],
                "text_word": [["Total", ":", "$", "3", ",", "966.00"]],
                "text_word_boxes": [
                    [
                        [10, 10, 35, 25],
                        [35, 10, 40, 25],
                        [45, 10, 55, 25],
                        [55, 10, 60, 25],
                        [60, 10, 65, 25],
                        [65, 10, 95, 25],
                    ]
                ],
            }
        }
    )

    words = PaddleWordSplitter().split([raw], width=100, height=50, page=0)

    assert [word.text for word in words] == ["Total:", "$3,966.00"]
    assert [word.bbox for word in words] == [
        (0.10, 0.20, 0.40, 0.50),
        (0.45, 0.20, 0.95, 0.50),
    ]
