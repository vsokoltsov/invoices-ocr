"""Verify inference sources and sidecar fields with synthetic model outputs."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf
import pytest
import torch

from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm import inference
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.schema import InvoiceLabelSchema
from tests.extraction.layoutlm.conftest import image_processor as image_processor
from tests.extraction.layoutlm.conftest import layout_tokenizer as layout_tokenizer


class FakeCRF:
    """Supply a path whose selected net label differs from the marginal maximum."""

    def __init__(self, schema: InvoiceLabelSchema, o_bias: tuple[float, ...]) -> None:
        """Store the net-label ID to adjust its marginal in the trace."""
        self.net_id = schema.label2id["B-ITEM_AMOUNT_NET"]
        self.o_bias = o_bias
        self.decode_calls = 0
        self.marginal_calls = 0

    def decode(self, logits: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
        """Return the deterministic path for valid word positions."""
        self.decode_calls += 1
        return logits.argmax(dim=-1).masked_fill(word_ids[:, None] < 0, 0)

    def marginals(
        self,
        logits: torch.Tensor,
        word_ids: torch.Tensor,
        *,
        o_bias: tuple[float, ...] | None = None,
    ) -> torch.Tensor:
        """Prefer O marginally where the selected path emits a net label."""
        self.marginal_calls += 1
        assert self.o_bias == (-0.08, 0.15, 0.0)
        assert o_bias == (0.0, 0.15, 0.0)
        scores = logits.softmax(dim=-1)
        net = (scores[..., self.net_id] > 0) & (word_ids[:, None] >= 0)
        scores[..., self.net_id][net] = 0.4
        scores[..., 0][net] = 0.6
        return scores


class FakeModel(torch.nn.Module):
    """Emit known labels from the printed column positions."""

    def __init__(self, layout: FieldHeadLayout, use_crf: bool) -> None:
        """Set a saved cutoff above the quantity's selected probability."""
        super().__init__()
        self.layout = layout
        self.min_selection_confidence = 0.45
        self.o_bias = (-0.08, 0.15, 0.0) if use_crf else None
        self.crf = FakeCRF(layout.schema, self.o_bias) if self.o_bias else None
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, *, bbox: torch.Tensor, **inputs: torch.Tensor) -> torch.Tensor:
        """Set the public description and unit price plus auxiliary net evidence."""
        self.calls += 1
        batch, tokens = bbox.shape[:2]
        scores = torch.zeros(
            batch, self.layout.num_heads, tokens, self.layout.schema.num_labels
        )
        scores[..., 0] = 1.0
        for left, entity, confidence in (
            (100, "ITEM_DESCRIPTION", 0.9),
            (400, "ITEM_AMOUNT_NET", 0.9),
            (600, "ITEM_UNIT_PRICE_GROSS", 0.9),
            (800, "ITEM_QUANTITY", 0.42),
        ):
            head = self.layout.head_for_entity(entity)
            mask = bbox[..., 0].eq(left)
            label = self.layout.schema.label2id[f"B-{entity}"]
            scores[:, head, :, label][mask] = confidence
            scores[:, head, :, 0][mask] = 1 - confidence
            if entity == "ITEM_QUANTITY":
                scores[:, head, :, 0][mask] = 0.35
                scores[:, head, :, label + 1][mask] = 0.23
        return scores.log()


def _write_ocr(raw: Path, *, include_reference: bool) -> None:
    """Create ordered DocILE inputs with words and boxes distinct from the PDF."""
    payload = {
        "pages": [
            {
                "page_idx": page,
                "blocks": [
                    {
                        "lines": [
                            {
                                "words": [
                                    {
                                        "value": word,
                                        "geometry": [[0.1, 0.1], [0.2, 0.2]],
                                        "snapped_geometry": [
                                            [x + 0.0009, 0.1009],
                                            [x + 0.0409, 0.1259],
                                        ],
                                    }
                                    for x, word in reversed(words)
                                ]
                            }
                        ]
                    }
                ],
            }
            for page, words in enumerate(
                [
                    [(0.1, "Exact"), (0.4, "001.00"), (0.6, "001.00"), (0.8, "2")],
                    [(0.6, "001.00")],
                ]
            )
        ]
    }
    record = {"document_id": "May 1.final", "ocr_data": json.dumps(payload)}
    if include_reference:
        record["json_data"] = "unused-reference-data"
    pd.DataFrame([record]).to_parquet(raw, index=False)


@pytest.mark.parametrize(("source", "use_crf"), [("pdf", False), ("docile", True)])
def test_predict_uses_same_windows_with_and_without_tracing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout_tokenizer: Any,
    image_processor: Any,
    source: str,
    use_crf: bool,
) -> None:
    pdf = tmp_path / "pdfs" / "May 1.final.pdf"
    pdf.parent.mkdir()
    with pymupdf.open() as document:
        page = document.new_page(width=500, height=500)
        for x, word in [(50, "Corrupt"), (200, "OO1.OO"), (300, "OO1.OO"), (400, "2")]:
            page.insert_text((x, 50), word)
        document.new_page(width=500, height=500)
        document.save(pdf)
    raw = tmp_path / "raw.parquet"
    _write_ocr(raw, include_reference=True)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "tokenizer.json").write_bytes(b"synthetic-processor")
    trace_path = tmp_path / "trace.json"
    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    model = FakeModel(layout, use_crf)
    settings = {
        "line_items_only": True,
        "classifier": layout.classifier_id,
        "epoch": 10,
        "max_length": 512,
    }
    monkeypatch.setattr(
        inference.LayoutLMCheckpointLoader, "read", lambda self: settings
    )
    monkeypatch.setattr(
        inference.LayoutLMCheckpointLoader,
        "load",
        lambda self, _: (model, schema, settings),
    )
    monkeypatch.setattr(
        inference.AutoTokenizer, "from_pretrained", lambda *_, **kw: layout_tokenizer
    )
    monkeypatch.setattr(
        inference.LayoutLMv3ImageProcessor,
        "from_pretrained",
        lambda *_, **kw: image_processor,
    )

    fallback: list[int] = []
    real_get_text = pymupdf.Page.get_text
    text_page = object()

    def fake_ocr(page: pymupdf.Page, *, dpi: int, full: bool) -> object:
        """Supply a synthetic result only for the empty embedded page."""
        assert dpi == 150 and full and page.number is not None
        fallback.append(page.number)
        return text_page

    def get_text(page: pymupdf.Page, option: str, **kwargs: Any) -> Any:
        """Return OCR words for the synthetic text page."""
        if kwargs.get("textpage") is text_page:
            return [(300, 50, 320, 62, "OCR", 0, 0, 0)]
        return real_get_text(page, option, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", fake_ocr)
    monkeypatch.setattr(pymupdf.Page, "get_text", get_text)
    docile_raw = raw if source == "docile" else None
    args = (pdf, checkpoint, processor, torch.device("cpu"), tmp_path / "cache")
    plain = inference.predict(*args, docile_raw=docile_raw)
    assert model.calls == 2
    assert not trace_path.exists()
    _write_ocr(raw, include_reference=False)
    traced = inference.predict(
        *args, docile_raw=docile_raw, trace_output=trace_path, model_id="model-10"
    )
    assert model.calls == 4
    if model.crf is not None:
        assert model.crf.decode_calls == model.crf.marginal_calls == 4
    assert traced == plain
    assert fallback == ([1, 1] if source == "pdf" else [])
    assert [row["fields"] for row in traced["rows"]] == (
        [{"description": "Corrupt", "unit_price": "OO1.OO"}, {"unit_price": "OCR"}]
        if source == "pdf"
        else [
            {"description": "Exact", "unit_price": "001.00"},
            {"unit_price": "001.00"},
        ]
    )
    sidecar = json.loads(trace_path.read_text())
    assert sidecar["pages"] == [
        {"page": page, "word_count": count, "source": ocr_source}
        for page, count, ocr_source in zip(
            (0, 1),
            (4, 1),
            ("docile", "docile") if source == "docile" else ("pdf_text", "tesseract"),
            strict=True,
        )
    ]
    assert sidecar["model_id"] == "model-10"
    assert sidecar["epoch"] == 10
    assert sidecar["stride"] == 128
    assert sidecar["min_selection_confidence"] == 0.45
    assert sidecar["dtype"] == "torch.float32"
    assert (
        sidecar["checkpoint_sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert sidecar["processor_sha256"] == {
        "tokenizer.json": hashlib.sha256(b"synthetic-processor").hexdigest()
    }
    assert sidecar["pdf_sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert sidecar["probability_source"] == (
        "crf_marginals" if use_crf else "token_softmax"
    )
    assert sidecar["o_bias"] == ([-0.08, 0.15, 0.0] if use_crf else None)
    if source == "docile":
        canonical = json.dumps(
            [
                (0, 0, "Exact", [100, 100, 140, 125]),
                (0, 1, "001.00", [400, 100, 440, 125]),
                (0, 2, "001.00", [600, 100, 640, 125]),
                (0, 3, "2", [800, 100, 840, 125]),
                (1, 0, "001.00", [600, 100, 640, 125]),
            ],
            separators=(",", ":"),
        ).encode()
        assert sidecar["ordered_words_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert {span["label"] for span in sidecar["spans_before_cutoff"]} == {
        "items.description",
        "items.quantity",
        "items.unit_price",
    }
    assert sidecar["spans_after_cutoff"] == traced["entities"]
    assert [
        band["candidates"][0]["disposition"] for band in sidecar["numeric_decisions"]
    ] == [
        "winner",
        "winner",
    ]
    (net,) = [
        word
        for word in sidecar["words"]
        if word["decoded_label"] == "B-ITEM_AMOUNT_NET"
    ]
    assert (net["page"], net["window"], net["word_index"], net["head"]) == (0, 0, 1, 1)
    assert net["public_label"] == "O"
    assert net["max_probability_label"] == ("O" if use_crf else "B-ITEM_AMOUNT_NET")
    assert net["selected_probability"] == pytest.approx(0.4 if use_crf else 0.9)
    assert set(net["probabilities"]) == {
        schema.id2label[label] for label in layout.label_ids_for_head(1)
    }
    assert sum(net["probabilities"].values()) == pytest.approx(1.0)
    assert "unused-reference-data" not in trace_path.read_text()


@pytest.mark.parametrize(
    "target",
    ["pdf", "checkpoint", "docile", "processor", "existing", "missing_processor"],
)
def test_predict_rejects_bad_paths_before_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    pdf = tmp_path / "invoice.pdf"
    checkpoint = tmp_path / "best.pt"
    raw = tmp_path / "raw.parquet"
    processor = tmp_path / "processor"
    if target != "missing_processor":
        processor.mkdir()
    trace_path = {
        "pdf": pdf,
        "checkpoint": checkpoint,
        "docile": raw,
        "processor": processor / "trace.json",
        "existing": tmp_path / "existing.json",
        "missing_processor": tmp_path / "trace.json",
    }[target]
    if target == "existing":
        trace_path.write_text("existing")
    callback = pytest.fail
    monkeypatch.setattr(
        inference.LayoutLMCheckpointLoader,
        "read",
        lambda _: callback("Model loaded before path check"),
    )
    error = (
        FileNotFoundError
        if target == "missing_processor"
        else (FileExistsError if target == "existing" else ValueError)
    )
    with pytest.raises(error):
        inference.predict(
            pdf,
            checkpoint,
            processor,
            torch.device("cpu"),
            tmp_path,
            docile_raw=raw,
            trace_output=trace_path,
        )
    if target == "existing":
        assert trace_path.read_text() == "existing"
    else:
        assert not trace_path.exists()
