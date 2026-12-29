"""Cache source page images and OCR results by PDF content."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pymupdf
from PIL import Image

from app.detection.paddleocr.models import DetectedPage, DetectedWord, RenderedPage


class PdfPageCache:
    """Share rendered RGB pages and OCR results between inference calls."""

    def __init__(self, cache_dir: Path | str) -> None:
        """Set the root directory for cached attachments."""
        self.cache_dir = Path(cache_dir)

    def cache_entry_dir(
        self,
        pdf_path: Path,
        render_dpi: int,
        *,
        data: bytes | None = None,
    ) -> Path:
        """Create and return the cache directory for one PDF and DPI."""
        if data is None:
            data = pdf_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()[:16]
        stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", pdf_path.stem).strip("._")[:80]
        directory = self.cache_dir / f"{stem or 'pdf'}_{digest}" / f"dpi_{render_dpi}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def render(self, pdf_path: Path, render_dpi: int = 300) -> tuple[Path, ...]:
        """Render and cache upright RGB pages for a PDF.

        Args:
            pdf_path: Source PDF. Its content and render resolution identify
                the cache entry even when two invoices share a filename.
            render_dpi: Resolution in pixels per inch.

        Returns:
            Cached PNG paths in PDF page order.
        """
        data = pdf_path.read_bytes()
        directory = self.cache_entry_dir(pdf_path, render_dpi, data=data)
        with pymupdf.open(stream=data, filetype="pdf") as document:
            paths = tuple(
                directory / f"page_{page:04d}.png" for page in range(len(document))
            )
            for index, path in enumerate(paths):
                if not path.is_file():
                    pixmap = document[index].get_pixmap(
                        dpi=render_dpi, colorspace=pymupdf.csRGB, alpha=False
                    )
                    self._write(path, pixmap.tobytes("png"))
        return paths

    def render_pages(
        self,
        pdf_path: Path,
        render_dpi: int = 300,
        *,
        persist_images: bool = True,
        page_indices: Sequence[int] | None = None,
        page_dpis: Mapping[int, int] | None = None,
        data: bytes | None = None,
        document: pymupdf.Document | None = None,
    ) -> tuple[RenderedPage, ...]:
        """Render selected RGB pages in memory, optionally writing cached PNGs."""
        if page_indices is not None:
            indices: tuple[int, ...] | None = tuple(page_indices)
            if not indices:
                return ()
        else:
            indices = None
        if document is not None:
            if persist_images and data is None:
                data = document.tobytes()
            return self._render_pages(
                pdf_path,
                document,
                render_dpi,
                persist_images=persist_images,
                indices=indices,
                page_dpis=page_dpis,
                data=data,
            )
        if data is None:
            data = pdf_path.read_bytes()
        with pymupdf.open(stream=data, filetype="pdf") as opened:
            return self._render_pages(
                pdf_path,
                opened,
                render_dpi,
                persist_images=persist_images,
                indices=indices,
                page_dpis=page_dpis,
                data=data,
            )

    def _render_pages(
        self,
        pdf_path: Path,
        document: pymupdf.Document,
        render_dpi: int,
        *,
        persist_images: bool,
        indices: tuple[int, ...] | None,
        page_dpis: Mapping[int, int] | None,
        data: bytes | None,
    ) -> tuple[RenderedPage, ...]:
        """Render selected pages from an open document into memory."""
        selected = range(len(document)) if indices is None else indices
        directories: dict[int, Path] = {}
        pages: list[RenderedPage] = []
        for index in selected:
            page_dpi = (
                render_dpi if page_dpis is None else page_dpis.get(index, render_dpi)
            )
            path: Path | None = None
            if persist_images:
                if page_dpi not in directories:
                    directories[page_dpi] = self.cache_entry_dir(
                        pdf_path, page_dpi, data=data
                    )
                path = directories[page_dpi] / f"page_{index:04d}.png"
                if path.is_file():
                    with Image.open(path) as image:
                        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                    pages.append(
                        RenderedPage(
                            index,
                            int(rgb.shape[1]),
                            int(rgb.shape[0]),
                            page_dpi,
                            rgb,
                            path,
                        )
                    )
                    continue
            pixmap = document[index].get_pixmap(
                dpi=page_dpi, colorspace=pymupdf.csRGB, alpha=False
            )
            rgb = (
                np.frombuffer(pixmap.samples, dtype=np.uint8)
                .reshape(pixmap.height, pixmap.width, 3)
                .copy()
            )
            if persist_images and path is not None:
                self._write(path, pixmap.tobytes("png"))
            pages.append(
                RenderedPage(
                    index,
                    int(pixmap.width),
                    int(pixmap.height),
                    page_dpi,
                    rgb,
                    path,
                )
            )
        return tuple(pages)

    @staticmethod
    def ocr_path(page_path: Path, render_dpi: int, settings_json: str) -> Path:
        """Get the OCR result path for these page images and settings."""
        digest = hashlib.sha256(settings_json.encode()).hexdigest()[:12]
        return page_path.parent / f"ocr_dpi{render_dpi}_{digest}.json"

    @staticmethod
    def load_ocr(path: Path) -> tuple[DetectedPage, ...]:
        """Read typed pages from cached JSON."""
        records = json.loads(path.read_text(encoding="utf-8"))
        return tuple(
            DetectedPage(
                page=record["page"],
                width=record["width"],
                height=record["height"],
                dpi=record["dpi"],
                words=tuple(
                    DetectedWord(
                        word["text"],
                        tuple(word["bbox"]),
                        word["page"],
                        word["confidence"],
                    )
                    for word in record["words"]
                ),
                source=record.get("source", "paddleocr"),
            )
            for record in records
        )

    def save_ocr(self, path: Path, pages: tuple[DetectedPage, ...]) -> None:
        """Save the complete OCR result before making it visible to readers."""
        data = json.dumps([asdict(page) for page in pages], ensure_ascii=False)
        self._write(path, data.encode("utf-8"))

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        """Replace a cache file only after the new data is complete."""
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                file.write(data)
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
