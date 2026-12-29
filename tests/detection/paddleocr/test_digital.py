"""Check born-digital PDF eligibility and normalized vector word boxes."""

import math
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from PIL import Image

from app.detection.paddleocr import PdfDigitalTextExtractor, PdfTextMode

WIDTH = 400
HEIGHT = 200
VIRTUAL_DPI = 150
TEXT = "word " * 12
OVERLAY_TEXT = "a b c d e f g h i j k l"


def _png_bytes() -> bytes:
    """Return a square PNG image for raster coverage tests."""
    buffer = BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _make_pdf(
    path: Path,
    *,
    rotation: int = 0,
    text: str = TEXT,
    images: tuple[tuple[float, float, float, float], ...] = (),
    width: int = WIDTH,
    height: int = HEIGHT,
    fontsize: float = 11,
) -> Path:
    """Save one PDF page with optional raster images and rotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        page = document.new_page(width=width, height=height)
        image = _png_bytes()
        for rect in images:
            page.insert_image(pymupdf.Rect(*rect), stream=image)
        if text:
            page.insert_text((10, 30), text, fontsize=fontsize)
        page.set_rotation(rotation)
        document.save(path)
    return path


def _expected_box(
    raw_box: tuple[float, float, float, float],
    rotation: int,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Compute an upright normalized box with an explicit rotation formula."""
    x0, y0, x1, y1 = raw_box
    if rotation == 0:
        upright = (x0, y0, x1, y1)
    elif rotation == 90:
        upright = (height - y1, x0, height - y0, x1)
    elif rotation == 180:
        upright = (width - x1, height - y1, width - x0, height - y0)
    else:
        upright = (y0, width - x1, y1, width - x0)
    if rotation in (90, 270):
        width, height = height, width
    return (
        upright[0] / width,
        upright[1] / height,
        upright[2] / width,
        upright[3] / height,
    )


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_extract_normalizes_rotated_words_and_ignores_small_logo(
    tmp_path: Path, rotation: int
) -> None:
    logo = (20.0, 100.0, 50.0, 130.0)
    pdf = _make_pdf(
        tmp_path / f"rotated_{rotation}.pdf", rotation=rotation, images=(logo,)
    )
    with pymupdf.open(pdf) as document:
        page = document[0]
        raw_words = [word for word in page.get_text("words") if word[4].strip()]
        expected_dimensions = (
            math.ceil(page.rect.width * VIRTUAL_DPI / 72),
            math.ceil(page.rect.height * VIRTUAL_DPI / 72),
        )
        expected_boxes = [
            _expected_box(tuple(word[:4]), rotation, WIDTH, HEIGHT)
            for word in raw_words
        ]

    (attempt,) = PdfDigitalTextExtractor().extract(pdf, virtual_dpi=VIRTUAL_DPI)

    assert attempt.eligible
    assert attempt.reason == "eligible"
    assert attempt.dpi == VIRTUAL_DPI
    assert (attempt.width, attempt.height) == expected_dimensions
    logo_coverage = (logo[2] - logo[0]) * (logo[3] - logo[1]) / (WIDTH * HEIGHT)
    assert attempt.max_single_image_coverage == pytest.approx(logo_coverage)
    assert attempt.total_image_coverage == pytest.approx(logo_coverage)
    assert attempt.max_single_image_coverage < 0.25
    assert [word.text for word in attempt.words] == [word[4] for word in raw_words]
    for word, expected in zip(attempt.words, expected_boxes, strict=True):
        assert word.page == 0
        assert word.confidence == 1.0
        assert word.bbox == pytest.approx(expected)
    detected = attempt.to_detected_page()
    assert detected is not None
    assert detected.source == "pymupdf"
    assert detected.words == attempt.words


def test_auto_rejects_full_page_raster_with_noisy_overlay(tmp_path: Path) -> None:
    pdf = _make_pdf(
        tmp_path / "scan.pdf",
        width=200,
        height=200,
        text=OVERLAY_TEXT,
        images=((0.0, 0.0, 200.0, 200.0),),
    )

    (attempt,) = PdfDigitalTextExtractor().extract(pdf)

    assert len(attempt.words) >= 10
    assert not attempt.eligible
    assert attempt.reason == "max_single_image_coverage"
    assert attempt.max_single_image_coverage == pytest.approx(1.0)
    assert attempt.to_detected_page() is None


def test_auto_rejects_total_raster_coverage_above_limit(tmp_path: Path) -> None:
    pdf = _make_pdf(
        tmp_path / "total.pdf",
        width=200,
        height=200,
        text=OVERLAY_TEXT,
        images=((0.0, 0.0, 90.0, 90.0), (110.0, 0.0, 200.0, 90.0)),
    )

    (attempt,) = PdfDigitalTextExtractor().extract(pdf)

    assert len(attempt.words) >= 10
    assert not attempt.eligible
    assert attempt.reason == "max_total_image_coverage"
    assert attempt.max_single_image_coverage == pytest.approx(90 * 90 / 40000)
    assert attempt.total_image_coverage == pytest.approx(2 * 90 * 90 / 40000)
    assert attempt.max_single_image_coverage < 0.25
    assert attempt.total_image_coverage >= 0.35


@pytest.mark.parametrize(
    "garbled",
    [
        pytest.param("bad\ufffdword", id="replacement-char"),
        pytest.param("bad\x01word", id="control-char"),
    ],
)
def test_auto_rejects_garbled_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    garbled: str,
) -> None:
    pdf = _make_pdf(tmp_path / "garbled.pdf")
    original_get_text = pymupdf.Page.get_text

    def get_text(
        page: pymupdf.Page,
        option: str = "text",
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        words = original_get_text(page, option, *args, **kwargs)
        if option != "words":
            return words
        x0, y0, x1, y1, *_ = words[0]
        return [(x0, y0, x1, y1, garbled, 0, 0, 0), *words[1:]]

    monkeypatch.setattr(pymupdf.Page, "get_text", get_text)

    (attempt,) = PdfDigitalTextExtractor().extract(pdf)
    (digital_only,) = PdfDigitalTextExtractor().extract(
        pdf, mode=PdfTextMode.DIGITAL_ONLY
    )

    assert len(attempt.words) == 12
    assert not attempt.eligible
    assert attempt.reason == "garbled_text_rate"
    assert not digital_only.eligible
    assert digital_only.reason == "garbled_text_rate"


def test_auto_rejects_pages_below_min_words(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "sparse.pdf", text="one two three four five")

    (attempt,) = PdfDigitalTextExtractor().extract(pdf)
    (digital_only,) = PdfDigitalTextExtractor().extract(
        pdf, mode=PdfTextMode.DIGITAL_ONLY
    )

    assert len(attempt.words) == 5
    assert not attempt.eligible
    assert attempt.reason == "too_few_words"
    assert digital_only.eligible


def test_text_modes_control_eligibility(tmp_path: Path) -> None:
    extractor = PdfDigitalTextExtractor()
    scanned = _make_pdf(
        tmp_path / "scanned.pdf",
        width=200,
        height=200,
        text=OVERLAY_TEXT,
        images=((0.0, 0.0, 200.0, 200.0),),
    )
    born_digital = _make_pdf(tmp_path / "digital.pdf")

    (auto,) = extractor.extract(scanned)
    (digital_only,) = extractor.extract(scanned, mode=PdfTextMode.DIGITAL_ONLY)
    (ocr_only,) = extractor.extract(born_digital, mode=PdfTextMode.OCR_ONLY)

    assert not auto.eligible
    assert digital_only.eligible
    assert digital_only.to_detected_page() is not None
    assert not ocr_only.eligible
    assert ocr_only.reason == "ocr_only"
    assert ocr_only.to_detected_page() is None


def test_extract_collapses_faux_bold_duplicates_and_keeps_table_cells(
    tmp_path: Path,
) -> None:
    width, height = 600, 300
    pdf = tmp_path / "faux_bold.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=width, height=height)
        for offset in range(4):
            page.insert_text((50 + offset * 0.1, 60), "Remit To:", fontsize=10)
        for offset in range(4):
            page.insert_text((50 + offset * 0.1, 90), "Bank Name", fontsize=10)
        for x, y in ((50, 160), (50, 210), (320, 160)):
            page.insert_text((x, y), "Total", fontsize=10)
        document.save(pdf)
    with pymupdf.open(pdf) as document:
        raw_words = [word for word in document[0].get_text("words") if word[4].strip()]
    raw_boxes: dict[str, list[tuple[float, float, float, float]]] = {}
    for word in raw_words:
        if word[4] in {"Remit", "To:", "Bank", "Name"}:
            raw_boxes.setdefault(word[4], []).append(
                _expected_box(tuple(word[:4]), 0, width, height)
            )

    (attempt,) = PdfDigitalTextExtractor().extract(pdf, mode=PdfTextMode.DIGITAL_ONLY)

    texts = [word.text for word in attempt.words]
    assert texts.count("Remit") == texts.count("To:") == 1
    assert texts.count("Bank") == texts.count("Name") == 1
    assert texts.count("Total") == 3
    for text, boxes in raw_boxes.items():
        assert len(boxes) == 4
        merged = next(word for word in attempt.words if word.text == text)
        expected_union = (
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        )
        assert merged.bbox == pytest.approx(expected_union)
    total_boxes = {word.bbox for word in attempt.words if word.text == "Total"}
    assert len(total_boxes) == 3


def test_extract_reuses_supplied_bytes_and_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = _make_pdf(tmp_path / "invoice.pdf")
    expected = PdfDigitalTextExtractor().extract(pdf)
    data = pdf.read_bytes()

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("extract must reuse supplied PDF bytes and document")

    with pymupdf.open(stream=data, filetype="pdf") as document:
        monkeypatch.setattr(Path, "read_bytes", fail)
        monkeypatch.setattr(pymupdf, "open", fail)
        actual = PdfDigitalTextExtractor().extract(pdf, data=data, document=document)

    assert actual == expected
