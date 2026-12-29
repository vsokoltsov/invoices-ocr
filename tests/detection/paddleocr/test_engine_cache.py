"""Check that the adapter and page cache work without a Paddle runtime."""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
import torch
from PIL import Image

from app.config import PaddleOCRConfig
from app.detection.paddleocr import (
    OcrProfile,
    PaddleOCRDetector,
    PdfPageCache,
    RenderedPage,
)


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


def _make_multipage_pdf(path: Path, page_count: int = 3) -> Path:
    """Save a small PDF with several pages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        for index in range(page_count):
            page = document.new_page(width=144, height=72)
            page.insert_text((10, 25), f"Page {index}")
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


def test_render_pages_matches_persisted_pixels_without_png_writes(
    tmp_path: Path,
) -> None:
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    persisted = PdfPageCache(tmp_path / "persisted")
    memory = PdfPageCache(tmp_path / "memory")

    with_paths = persisted.render_pages(pdf, persist_images=True)
    without_paths = memory.render_pages(pdf, persist_images=False)
    cached = persisted.render_pages(pdf, persist_images=True)

    assert len(with_paths) == len(without_paths) == len(cached) == 1
    persisted_page, memory_page, cached_page = (
        with_paths[0],
        without_paths[0],
        cached[0],
    )
    assert persisted_page.path is not None and persisted_page.path.is_file()
    assert cached_page.path == persisted_page.path
    assert memory_page.path is None
    assert memory_page.rgb.dtype == np.uint8
    assert memory_page.rgb.flags["C_CONTIGUOUS"]
    assert (memory_page.height, memory_page.width) == (
        memory_page.rgb.shape[0],
        memory_page.rgb.shape[1],
    )
    np.testing.assert_array_equal(memory_page.rgb, persisted_page.rgb)
    np.testing.assert_array_equal(cached_page.rgb, persisted_page.rgb)
    assert list(persisted.cache_dir.rglob("*.png"))
    assert not list(memory.cache_dir.rglob("*.png"))


def test_render_pages_selects_indices_and_applies_per_page_dpi(
    tmp_path: Path,
) -> None:
    pdf = _make_multipage_pdf(tmp_path / "invoice.pdf")
    cache = PdfPageCache(tmp_path / "cache")

    pages = cache.render_pages(pdf, 300, page_indices=(0, 2), page_dpis={0: 150})

    assert [(page.page, page.dpi) for page in pages] == [(0, 150), (2, 300)]
    assert [(page.width, page.height) for page in pages] == [(300, 150), (600, 300)]
    assert [
        (page.path.parent.name, page.path.name)
        for page in pages
        if page.path is not None
    ] == [("dpi_150", "page_0000.png"), ("dpi_300", "page_0002.png")]
    assert not list(cache.cache_dir.rglob("page_0001.png"))


def test_render_pages_empty_indices_returns_without_opening_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "missing.pdf"
    cache = PdfPageCache(tmp_path / "cache")

    def fail_open(*args: object, **kwargs: object) -> object:
        raise AssertionError("render_pages must not open the PDF")

    monkeypatch.setattr(pymupdf, "open", fail_open)

    assert cache.render_pages(pdf, 300, page_indices=()) == ()
    assert not cache.cache_dir.exists()


def _install_modern_backend(monkeypatch: pytest.MonkeyPatch):
    setups: list[dict] = []
    predictions: list[tuple[object, bool]] = []

    class Backend:
        def __init__(
            self,
            *,
            lang: str,
            use_doc_unwarping: bool,
            use_doc_orientation_classify: bool,
            use_textline_orientation: bool,
            device: str,
            text_detection_model_name: str,
            text_recognition_model_name: str,
            enable_hpi: bool,
        ) -> None:
            setups.append(
                {
                    "lang": lang,
                    "device": device,
                    "text_detection_model_name": text_detection_model_name,
                    "text_recognition_model_name": text_recognition_model_name,
                    "enable_hpi": enable_hpi,
                }
            )

        def predict(self, images, *, return_word_box: bool) -> list:
            predictions.append((images, return_word_box))
            if isinstance(images, list):
                return [
                    [
                        {
                            "rec_texts": [f"Page{index}"],
                            "rec_scores": [0.9],
                            "rec_polys": [[[1, 1], [41, 1], [41, 10], [1, 10]]],
                        }
                    ]
                    for index in range(len(images))
                ]
            return [
                {
                    "rec_texts": ["Widget"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[1, 1], [41, 1], [41, 10], [1, 10]]],
                }
            ]

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    return setups, predictions


@pytest.mark.parametrize(
    ("cuda_available", "expected_device"),
    [(True, "gpu:0"), (False, "cpu")],
)
def test_detector_resolves_auto_device_and_batches_in_memory_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    expected_device: str,
) -> None:
    setups, predictions = _install_modern_backend(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    config = PaddleOCRConfig(
        DEVICE="auto",
        DET_MODEL_NAME="det-mobile",
        REC_MODEL_NAME="rec-mobile",
        ENABLE_HPI=True,
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))
    pages = (
        RenderedPage(0, 144, 72, 300, np.zeros((72, 144, 3), dtype=np.uint8)),
        RenderedPage(1, 144, 72, 300, np.ones((72, 144, 3), dtype=np.uint8)),
    )

    detections, cache_path, cache_hit = detector.detect_pages_with_status(
        pages, cache_dir=tmp_path / "ocr"
    )

    assert setups[0]["device"] == expected_device
    assert setups[0]["text_detection_model_name"] == "det-mobile"
    assert setups[0]["text_recognition_model_name"] == "rec-mobile"
    assert setups[0]["enable_hpi"] is True
    assert len(predictions) == 1
    images, return_word_box = predictions[0]
    assert return_word_box is True
    assert isinstance(images, list) and len(images) == 2
    np.testing.assert_array_equal(images[0], pages[0].rgb)
    np.testing.assert_array_equal(images[1], pages[1].rgb)
    assert [page.words[0].text for page in detections] == ["Page0", "Page1"]
    assert [page.page for page in detections] == [0, 1]
    assert cache_path is not None and cache_path.is_file()
    assert cache_hit is False

    cached, cached_path, cached_hit = detector.detect_pages_with_status(
        pages, cache_dir=tmp_path / "ocr"
    )
    assert cached == detections
    assert cached_path == cache_path
    assert cached_hit is True
    assert len(predictions) == 1
    assert len(setups) == 1


def test_legacy_backend_auto_cuda_enables_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setups: list[bool] = []

    class Backend:
        def __init__(
            self,
            *,
            lang: str,
            det_model_dir: str = "",
            rec_model_dir: str = "",
            use_angle_cls: bool,
            use_gpu: bool,
        ) -> None:
            setups.append(use_gpu)

        def ocr(self, path, *, cls: bool) -> list:
            return [[[[[0, 0], [20, 0], [20, 10], [0, 10]], ("Widget", 0.9)]]]

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    detector = PaddleOCRDetector(
        PaddleOCRConfig(DEVICE="auto"), PdfPageCache(tmp_path / "cache")
    )

    assert detector.detect_pdf(pdf)[0].words[0].text == "Widget"
    assert setups == [True]


def test_modern_backend_receives_batch_limit_and_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setups: list[dict[str, object]] = []

    class Backend:
        def __init__(
            self,
            *,
            lang: str,
            use_doc_unwarping: bool,
            use_doc_orientation_classify: bool,
            use_textline_orientation: bool,
            device: str,
            text_recognition_batch_size: int,
            text_det_limit_side_len: int,
            text_det_limit_type: str,
            precision: str,
        ) -> None:
            setups.append(
                {
                    "lang": lang,
                    "text_recognition_batch_size": text_recognition_batch_size,
                    "text_det_limit_side_len": text_det_limit_side_len,
                    "text_det_limit_type": text_det_limit_type,
                    "precision": precision,
                }
            )

        def predict(self, path: str, *, return_word_box: bool) -> list[dict]:
            return [
                {
                    "rec_texts": ["Widget"],
                    "rec_scores": [0.9],
                    "rec_polys": [[[1, 1], [41, 1], [41, 10], [1, 10]]],
                }
            ]

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    config = PaddleOCRConfig(
        REC_BATCH_SIZE=48,
        DET_LIMIT_SIDE_LEN=1280,
        PRECISION="fp32",
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))

    assert detector.detect_pdf(pdf)[0].words[0].text == "Widget"
    assert setups == [
        {
            "lang": "en",
            "text_recognition_batch_size": 48,
            "text_det_limit_side_len": 1280,
            "text_det_limit_type": "max",
            "precision": "fp32",
        }
    ]


def test_legacy_backend_receives_batch_limit_and_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setups: list[dict[str, object]] = []

    class Backend:
        def __init__(
            self,
            *,
            lang: str,
            use_angle_cls: bool,
            use_gpu: bool,
            rec_batch_num: int,
            det_limit_side_len: int,
            det_limit_type: str,
            precision: str,
        ) -> None:
            setups.append(
                {
                    "lang": lang,
                    "use_gpu": use_gpu,
                    "rec_batch_num": rec_batch_num,
                    "det_limit_side_len": det_limit_side_len,
                    "det_limit_type": det_limit_type,
                    "precision": precision,
                }
            )

        def ocr(self, path: str, *, cls: bool) -> list:
            return [[[[[0, 0], [20, 0], [20, 10], [0, 10]], ("Widget", 0.9)]]]

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    config = PaddleOCRConfig(
        REC_BATCH_SIZE=48,
        DET_LIMIT_SIDE_LEN=1280,
        PRECISION="fp32",
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))

    assert detector.detect_pdf(pdf)[0].words[0].text == "Widget"
    assert setups == [
        {
            "lang": "en",
            "use_gpu": True,
            "rec_batch_num": 48,
            "det_limit_side_len": 1280,
            "det_limit_type": "max",
            "precision": "fp32",
        }
    ]


def test_detect_pages_with_status_isolates_partial_page_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, predictions = _install_modern_backend(monkeypatch)
    config = PaddleOCRConfig(
        DET_MODEL_NAME="det",
        REC_MODEL_NAME="rec",
        ENABLE_HPI=True,
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))
    pages = (
        RenderedPage(0, 144, 72, 300, np.zeros((72, 144, 3), dtype=np.uint8)),
        RenderedPage(1, 144, 72, 300, np.ones((72, 144, 3), dtype=np.uint8)),
        RenderedPage(2, 144, 72, 300, np.zeros((72, 144, 3), dtype=np.uint8)),
    )
    cache_dir = tmp_path / "ocr"

    full, full_path, full_hit = detector.detect_pages_with_status(
        pages, cache_dir=cache_dir
    )
    partial, partial_path, partial_hit = detector.detect_pages_with_status(
        pages[1:], cache_dir=cache_dir
    )

    assert [page.page for page in full] == [0, 1, 2]
    assert [page.page for page in partial] == [1, 2]
    assert full_path is not None and partial_path is not None
    assert full_path != partial_path
    assert full_path.is_file() and partial_path.is_file()
    assert not full_hit and not partial_hit
    assert len(predictions) == 2

    cached_partial, cached_partial_path, cached_partial_hit = (
        detector.detect_pages_with_status(pages[1:], cache_dir=cache_dir)
    )
    assert cached_partial == partial
    assert cached_partial_path == partial_path
    assert cached_partial_hit is True

    cached_full, cached_full_path, cached_full_hit = detector.detect_pages_with_status(
        pages, cache_dir=cache_dir
    )
    assert cached_full == full
    assert cached_full_path == full_path
    assert cached_full_hit is True
    assert len(predictions) == 2


def test_ocr_profiles_apply_defaults_and_preserve_explicit_overrides() -> None:
    default = PaddleOCRConfig(_env_file=None)
    assert default.PROFILE == OcrProfile.DEFAULT
    assert default.USE_TEXTLINE_ORIENTATION is True
    assert default.ENABLE_HPI is False
    assert default.DET_MODEL_NAME == ""
    assert default.REC_MODEL_NAME == ""

    server = PaddleOCRConfig(_env_file=None, PROFILE=OcrProfile.SERVER_FAST)
    assert server.USE_TEXTLINE_ORIENTATION is False
    assert server.ENABLE_HPI is True
    assert server.DET_MODEL_NAME == ""
    assert server.REC_MODEL_NAME == ""

    mobile = PaddleOCRConfig(_env_file=None, PROFILE=OcrProfile.MOBILE_FAST)
    assert mobile.USE_TEXTLINE_ORIENTATION is False
    assert mobile.ENABLE_HPI is True
    assert mobile.DET_MODEL_NAME == "PP-OCRv5_mobile_det"
    assert mobile.REC_MODEL_NAME == "PP-OCRv5_mobile_rec"

    overridden = PaddleOCRConfig(
        _env_file=None,
        PROFILE=OcrProfile.MOBILE_FAST,
        USE_TEXTLINE_ORIENTATION=True,
        ENABLE_HPI=False,
        DET_MODEL_NAME="det",
        REC_MODEL_NAME="rec",
    )
    assert overridden.USE_TEXTLINE_ORIENTATION is True
    assert overridden.ENABLE_HPI is False
    assert overridden.DET_MODEL_NAME == "det"
    assert overridden.REC_MODEL_NAME == "rec"


def test_ocr_profiles_produce_distinct_cache_hashes() -> None:
    page_path = Path("pages/page_0000.png")
    paths = {
        PdfPageCache.ocr_path(
            page_path,
            300,
            PaddleOCRConfig(_env_file=None, PROFILE=profile).model_dump_json(),
        )
        for profile in OcrProfile
    }
    assert len(paths) == len(list(OcrProfile))


def test_download_models_loads_backend_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setups, predictions = _install_modern_backend(monkeypatch)
    config = PaddleOCRConfig(
        _env_file=None, PROFILE=OcrProfile.MOBILE_FAST, DEVICE="cpu"
    )
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))

    detector.download_models()
    detector.download_models()

    assert len(setups) == 1
    assert predictions == []


def test_build_backend_retries_without_hpi_and_logs_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    setups: list[bool] = []

    class Backend:
        def __init__(self, *, lang: str = "en", enable_hpi: bool = False) -> None:
            setups.append(enable_hpi)
            if enable_hpi:
                raise ValueError("HPI plugin unavailable")

        def predict(self, path: str, *, return_word_box: bool = False) -> list:
            return []

    monkeypatch.setattr(
        "app.detection.paddleocr.engine.importlib.import_module",
        lambda name: SimpleNamespace(PaddleOCR=Backend),
    )
    config = PaddleOCRConfig(_env_file=None, ENABLE_HPI=True, DEVICE="cpu")
    detector = PaddleOCRDetector(config, PdfPageCache(tmp_path / "cache"))

    with caplog.at_level("WARNING", logger="app.detection.paddleocr.engine"):
        detector.download_models()

    assert setups == [True, False]
    assert any(
        record.levelno == logging.WARNING and "enable_hpi" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("persist_images", [False, True])
def test_render_pages_reuses_supplied_document_without_file_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persist_images: bool
) -> None:
    pdf = _make_pdf(tmp_path / "invoice.pdf", "Invoice")
    data = pdf.read_bytes()
    cache = PdfPageCache(tmp_path / "cache")

    def fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("render_pages must not read or open the PDF file")

    with pymupdf.open(stream=data, filetype="pdf") as document:
        monkeypatch.setattr(Path, "read_bytes", fail)
        monkeypatch.setattr(pymupdf, "open", fail)
        pages = cache.render_pages(
            pdf,
            300,
            persist_images=persist_images,
            data=data,
            document=document,
        )

    assert len(pages) == 1
    page = pages[0]
    assert page.rgb.shape == (page.height, page.width, 3)
    if persist_images:
        assert page.path is not None and page.path.is_file()
    else:
        assert page.path is None
        assert not cache.cache_dir.exists()
