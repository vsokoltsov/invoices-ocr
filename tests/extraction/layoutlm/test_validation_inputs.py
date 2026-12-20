"""Verify exact validation input parity with generated files."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
import pytest

from app.extraction.layoutlm import validation_inputs
from app.extraction.layoutlm.invoice_pages import DocileInvoicePages
from app.extraction.layoutlm.validation_inputs import ValidationInputAudit
from app.extraction.layoutlm.validation_replay import ValidationReplayCommand

COLUMNS = ("document_id", "epoch", "head", "page", "word_index", "text", "bbox")


@pytest.fixture
def bundle(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Create PDF and OCR with different text and more than one page."""
    pdf = tmp_path / "pdfs" / "invoice.pdf"
    pdf.parent.mkdir()
    with pymupdf.open() as document:
        document.new_page().insert_text((10, 30), "broken embedded text")
        document.new_page()
        document.save(pdf)
    ocr = {
        "pages": [
            {
                "page_idx": page,
                "blocks": [
                    {
                        "lines": [
                            {
                                "words": [
                                    {
                                        "value": text,
                                        "geometry": [[0.1, 0.1], [0.2, 0.2]],
                                        "snapped_geometry": [
                                            [left, 0.1009],
                                            [left + 0.1, 0.2009],
                                        ],
                                    }
                                    for left, text in entries
                                ]
                            }
                        ]
                    }
                ],
            }
            for page, entries in (
                (1, [(0.1009, "001.00")]),
                (0, [(0.5009, "001.00"), (0.1009, "NA"), (0.3009, "?!")]),
            )
        ]
    }
    return pdf, tmp_path / "raw.parquet", ocr


def _raw(path: Path, ocr: dict, **columns: Any) -> None:
    """Write one projected OCR record plus optional irrelevant columns."""
    pd.DataFrame(
        [{"document_id": "invoice", "ocr_data": json.dumps(ocr), **columns}]
    ).to_parquet(path, index=False)


def test_loader_uses_ocr_without_reference(bundle: tuple[Path, Path, dict]) -> None:
    pdf, raw, ocr = bundle
    _raw(raw, ocr, json_data="deliberately invalid", pdf_path="/wrong")
    pages = DocileInvoicePages.load(pdf, raw, (("ITEM_DESCRIPTION",),))
    assert [page["page"] for page in pages] == [0, 1]
    assert [page["words"] for page in pages] == [["NA", "?!", "001.00"], ["001.00"]]
    assert pages[0]["boxes"][0] == [100, 100, 200, 200]
    assert pages[0]["labels"] == [[0, 0, 0]]
    _raw(raw, ocr)
    assert DocileInvoicePages.load(pdf, raw, (("ITEM_DESCRIPTION",),)) == pages
    ocr["pages"][0]["blocks"] = []
    _raw(raw, ocr)
    assert DocileInvoicePages.load(pdf, raw, (("ITEM_DESCRIPTION",),)) == pages[:1]


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("invalid_index", "Invalid DocILE OCR page index"),
        ("duplicate_page", "Duplicate DocILE OCR page"),
        ("missing_page", "Missing DocILE OCR page records"),
        ("invalid_box", "Invalid normalized coordinates"),
        ("no_words", "No usable DocILE OCR words"),
        ("duplicate_id", "exactly one"),
        ("missing_id", "exactly one"),
        ("missing_ocr", "Missing DocILE OCR"),
        ("bad_pdf", "Cannot read the DocILE PDF"),
        ("outside", "matching file in the DocILE bundle"),
    ],
)
def test_loader_rejects_bad_bundle_records(
    bundle: tuple[Path, Path, dict], issue: str, error: str
) -> None:
    pdf, raw, ocr = bundle
    match issue:
        case "invalid_index":
            ocr["pages"][0]["page_idx"] = 2
        case "duplicate_page":
            ocr["pages"][0]["page_idx"] = 0
        case "missing_page":
            ocr["pages"].pop()
        case "invalid_box":
            word = ocr["pages"][0]["blocks"][0]["lines"][0]["words"][0]
            word["snapped_geometry"][1][0] = 2
        case "no_words":
            for page in ocr["pages"]:
                page["blocks"] = []
        case "bad_pdf":
            pdf.write_text("invalid PDF")
        case "outside":
            pdf = raw.parent / pdf.name
    _raw(raw, ocr)
    if issue in {"duplicate_id", "missing_id", "missing_ocr"}:
        frame = pd.read_parquet(raw)
        if issue == "duplicate_id":
            frame = pd.concat([frame, frame])
        elif issue == "missing_id":
            frame["document_id"] = "elsewhere"
        else:
            frame["ocr_data"] = None
        frame.to_parquet(raw, index=False)
    with pytest.raises(ValueError, match=error):
        DocileInvoicePages.load(pdf, raw, ())


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("none", ""),
        ("word", "Ordered word key, text, or box differs"),
        ("box", "Ordered word key, text, or box differs"),
        ("duplicate", "duplicate key"),
        ("mixed", "non-validation ID"),
        ("missing_word", "missing a word"),
        ("missing_id", "missing a validation ID"),
        ("manifest", "manifest SHA-256 differs"),
        ("epoch", "requires epoch 10"),
    ],
)
def test_validation_inputs(
    bundle: tuple[Path, Path, dict],
    monkeypatch: pytest.MonkeyPatch,
    issue: str,
    error: str,
) -> None:
    _, raw, ocr = bundle
    _raw(raw, ocr)
    manifest = raw.parent / "manifest.csv"
    manifest.write_text(
        "document_id,split,accepted\ninvoice,validation,true\nheld,test,true\n"
    )
    command = ValidationReplayCommand(
        split_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), cohort_size=1
    )
    monkeypatch.setattr(validation_inputs, "ValidationReplayCommand", lambda: command)
    words = raw.parent / "words.csv"
    output = raw.parent / "audit.json"
    source = [
        ["invoice", 10, 0, 0, 0, "NA", "[100,100,200,200]"],
        ["invoice", 10, 0, 0, 1, "?!", "[300,100,400,200]"],
        ["invoice", 10, 0, 0, 2, "001.00", "[500,100,600,200]"],
        ["invoice", 10, 0, 1, 0, "001.00", "[100,100,200,200]"],
    ]
    match issue:
        case "word":
            source[0][5] = ""
        case "box":
            source[0][6] = "[101,100,200,200]"
        case "duplicate":
            source.insert(1, source[0])
        case "mixed":
            source.append(["held", 10, 1, 0, 0, "", ""])
        case "missing_word":
            source.pop()
        case "missing_id":
            source.clear()
        case "manifest":
            manifest.write_text("changed")
            raw.unlink()
    with words.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerow(["held", 9, 0, 0, 0, "ignored", "ignored"])
        writer.writerow(["invoice", 10, 1, 0, 0, "ignored", "ignored"])
        writer.writerows(source)
    args = {
        "manifest": manifest,
        "raw_parquet": raw,
        "words": words,
        "epoch": 9 if issue == "epoch" else 10,
        "output": output,
    }
    passed = ValidationInputAudit().run(**args)
    report = json.loads(output.read_text())
    if issue == "none":
        assert passed
        assert report["matched_documents"] == 1
        assert report["matched_words"] == 4
        assert report["first_mismatch"] is None
    else:
        assert not passed
        assert error in report["error"]
        if issue in {"word", "box", "duplicate"}:
            assert report["first_mismatch"]["word_index"] == 0
    with pytest.raises(FileExistsError, match="already exists"):
        ValidationInputAudit().run(**args)
