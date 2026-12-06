"""Check active XY-cut reading order and rebuilt offsets."""

import pandas as pd

from app.extraction.xy_cut import XYCut


def test_xy_cut_keeps_short_address_rows_and_rebuilds_offsets() -> None:
    words = [
        ("State:", 0.10, 0.10, 0.16, 0.12),
        ("NY", 0.17, 0.10, 0.20, 0.12),
        ("Zip:", 0.27, 0.10, 0.33, 0.12),
        ("10019", 0.34, 0.10, 0.41, 0.12),
        ("New", 0.10, 0.16, 0.15, 0.18),
        ("York", 0.16, 0.16, 0.21, 0.18),
    ]
    source_words = [
        {
            "text": text,
            "bbox": [left, top, right, bottom],
            "start": index * 6,
            "end": index * 6 + len(text),
            "page": 0,
        }
        for index, (text, left, top, right, bottom) in enumerate(words)
    ]
    frame = pd.DataFrame(
        [
            {
                "document_id": "address",
                "text_with_boxes": source_words,
                "ocr_text": "old order",
            }
        ]
    )

    result = XYCut()(frame).iloc[0]
    ordered = result.text_with_boxes

    assert result.ocr_text == "State: NY Zip: 10019 New York"
    assert [word["text"] for word in ordered] == [word[0] for word in words]
    assert ordered[0]["start"] == 0
    assert all(
        left["end"] + 1 == right["start"] for left, right in zip(ordered, ordered[1:])
    )
    assert ordered[-1]["end"] == len(result.ocr_text)


def test_xy_cut_keeps_wide_columns_in_reading_order() -> None:
    words = [
        ("Left", 0.10, 0.10, 0.18, 0.12),
        ("row", 0.19, 0.10, 0.25, 0.12),
        ("Left", 0.10, 0.16, 0.18, 0.18),
        ("next", 0.19, 0.16, 0.26, 0.18),
        ("Right", 0.70, 0.10, 0.79, 0.12),
        ("row", 0.80, 0.10, 0.86, 0.12),
        ("Right", 0.70, 0.16, 0.79, 0.18),
        ("next", 0.80, 0.16, 0.87, 0.18),
    ]
    source_words = [
        {
            "text": text,
            "bbox": [left, top, right, bottom],
            "start": index * 6,
            "end": index * 6 + len(text),
            "page": 0,
        }
        for index, (text, left, top, right, bottom) in enumerate(words)
    ]

    result = XYCut()(
        pd.DataFrame([{"document_id": "columns", "text_with_boxes": source_words}])
    ).iloc[0]

    assert result.ocr_text == "Left row Left next Right row Right next"
