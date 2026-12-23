"""Check that the adapter and page cache work without a Paddle runtime."""

from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image

from app.config import PaddleOCRConfig
from app.detection.paddleocr import PaddleOCRDetector, PdfPageCache


class FakePaddleOCR:
    """Track setup and OCR calls for a PaddleOCR 3.x backend."""

    setups: list[tuple[str, bool, bool]]
    predictions: list[tuple[str, bool]]

    def __init__(
        self,
        *,
        lang: str,
        use_doc_unwarping: bool,
        use_doc_orientation_classify: bool,
    ) -> None:
        """Record the options used for source geometry."""
        self.setups.append((lang, use_doc_unwarping, use_doc_orientation_classify))

    def predict(self, path: str, *, return_word_box: bool) -> list[dict]:
        """Return one recognized line for the source PNG."""
        self.predictions.append((path, return_word_box))
        return [
            {
                "rec_texts": ["Widget"],
                "rec_scores": [0.9],
                "rec_polys": [[[1, 1], [41, 1], [41, 10], [1, 10]]],
            }
        ]


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> type[FakePaddleOCR]:
    """Route PaddleOCR imports to a fresh fake backend."""

    class Backend(FakePaddleOCR):
        """Keep call records for one test."""

        setups = []
        predictions = []

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    return Backend


def _make_pdf(path: Path, text: str) -> Path:
    """Save a small PDF with distinct contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        page = document.new_page(width=144, height=72)
        page.insert_text((10, 25), text)
        page.set_rotation(90)
        document.save(path)
    return path


def test_render_caches_rgb_pngs_by_content_and_dpi(tmp_path: Path) -> None:
    first = _make_pdf(tmp_path / "first/invoice.pdf", "First")
    second = _make_pdf(tmp_path / "second/invoice.pdf", "Second")
    cache = PdfPageCache(tmp_path / "cache")

    (first_page,) = cache.render(first)
    (second_page,) = cache.render(second)
    (half_page,) = cache.render(first, 150)

    assert first_page.parent.parent != second_page.parent.parent
    assert first_page.name == "page_0000.png"
    assert first_page.parent.name == "dpi_300"
    assert first_page.read_bytes() != second_page.read_bytes()
    with Image.open(first_page) as full, Image.open(half_page) as half:
        assert full.mode == "RGB"
        assert full.size == (300, 600)
        assert full.size == (2 * half.width, 2 * half.height)
    original_mtime = first_page.stat().st_mtime_ns
    assert cache.render(first) == (first_page,)
    assert first_page.stat().st_mtime_ns == original_mtime


def test_detector_reuses_backend_and_caches_results_by_settings_and_dpi(
    tmp_path: Path, fake_backend: type[FakePaddleOCR]
) -> None:
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    cache = PdfPageCache(tmp_path / "cache")
    config = PaddleOCRConfig(LANG="latin", MIN_CONFIDENCE=0.3)
    detector = PaddleOCRDetector(config, cache)

    full = detector.detect_pdf(pdf)
    assert full[0].words[0].text == "Widget"
    assert detector.detect_pdf(pdf) == full
    assert PaddleOCRDetector(config, cache).detect_pdf(pdf) == full
    assert len(fake_backend.predictions) == 1
    assert fake_backend.setups == [("latin", False, False)]

    assert detector.detect_pdf(pdf, 150)[0].dpi == 150
    assert detector.detect_pdf(pdf, refresh=True) == full
    assert len(fake_backend.setups) == 1
    stricter = config.model_copy(update={"MIN_CONFIDENCE": 0.95})
    assert PaddleOCRDetector(stricter, cache).detect_pdf(pdf)[0].words == ()
    assert len(fake_backend.predictions) == 4
    assert all(return_word_box for _, return_word_box in fake_backend.predictions)
    assert len(list(cache.cache_dir.rglob("ocr_dpi300_*.json"))) == 2


def test_missing_paddleocr_has_cpu_and_cuda_install_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_module(name: str) -> None:
        """Simulate a runtime without PaddleOCR."""
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module", missing_module
    )
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    detector = PaddleOCRDetector(PaddleOCRConfig(), PdfPageCache(tmp_path / "cache"))

    with pytest.raises(
        RuntimeError,
        match=r"CPU: uv pip install .*CUDA 12.6: uv pip install paddlepaddle-gpu",
    ):
        detector.detect_pdf(pdf)


def test_legacy_backend_uses_legacy_model_and_orientation_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Backend:
        """Simulate the PaddleOCR 2.x constructor and OCR call."""

        def __init__(
            self,
            *,
            lang: str,
            det_model_dir: str,
            rec_model_dir: str,
            use_angle_cls: bool,
            use_gpu: bool,
        ) -> None:
            """Check that the adapter uses the legacy option names."""
            assert lang == "en"
            assert det_model_dir == "det"
            assert rec_model_dir == "rec"
            assert not use_angle_cls
            assert not use_gpu

        def ocr(self, path: str, *, cls: bool) -> list:
            """Return the nested line records used in PaddleOCR 2.x."""
            assert Path(path).suffix == ".png"
            assert not cls
            return [[[[[0, 0], [20, 0], [20, 10], [0, 10]], ("Widget", 0.9)]]]

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    config = PaddleOCRConfig(
        LANG="en",
        DET_MODEL_DIR="det",
        REC_MODEL_DIR="rec",
        USE_TEXTLINE_ORIENTATION=False,
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))

    assert detector.detect_pdf(pdf)[0].words[0].text == "Widget"
