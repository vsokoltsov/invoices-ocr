import json

import pandas as pd
import pytest

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.schema import InvoiceLabelSchema


def test_document_decoder_merges_windows_and_keeps_pages_and_documents_separate():
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.seller_address": "SELLER_ADDRESS",
            "invoice.invoice_number": "INVOICE_NUMBER",
            "subtotal.total": "TOTAL",
        }
    )
    records = [
        ("a", 0, 0, "Acme", "B-SELLER_NAME", 0.8),
        ("a", 0, 1, "Ltd", "I-SELLER_NAME", 0.9),
        # A lower-confidence duplicate from an overlapping window is discarded.
        ("a", 0, 1, "Ltd", "O", 0.2),
        ("a", 0, 2, "10", "B-SELLER_ADDRESS", 0.9),
        ("a", 0, 3, "Main", "I-SELLER_ADDRESS", 0.9),
        ("a", 0, 4, "Suite", "B-SELLER_ADDRESS", 0.8),
        ("a", 0, 5, "2", "I-SELLER_ADDRESS", 0.8),
        ("a", 0, 6, "99.00", "B-TOTAL", 0.5),
        # A new page starts a separate span, including an orphan I-tag.
        ("a", 1, 0, "Other", "I-SELLER_NAME", 0.6),
        ("a", 1, 1, "10", "B-SELLER_ADDRESS", 0.7),
        ("a", 1, 2, "Main", "I-SELLER_ADDRESS", 0.7),
        ("a", 1, 3, "581.00", "I-TOTAL", 0.95),
        ("b", 0, 0, "Ignored", "O", 0.9),
    ]
    words = pd.DataFrame(
        records,
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
            ]
        ),
    )
    words["bbox"] = [json.dumps([i, 0, i + 1, 10]) for i in range(len(words))]
    words["window_index"] = range(len(words))
    # Input order and window order must not change document reading order.
    spans = LayoutLMSpanDecoder(schema).decode(words.iloc[::-1])
    assert spans[0]["text"] == "Acme Ltd"
    assert spans[0]["confidence"] == pytest.approx(0.85)
    assert (spans[0]["start"], spans[0]["end"]) == (0, 2)
    assert spans[0]["bbox"] == [0, 0, 2, 10]
    result = InvoiceJSONBuilder(schema).build(spans)
    assert result == {
        "invoice": {
            "seller_name": "Acme Ltd",
            "seller_address": "10 Main\nSuite 2",
            "invoice_number": None,
        },
        "subtotal": {"total": "581.00"},
    }
    assert LayoutLMSpanDecoder(schema).decode(pd.DataFrame()) == []


def test_document_comparison_uses_source_values_and_keeps_missing_and_extra_fields(
    tmp_path,
):
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.invoice_number": "INVOICE_NUMBER",
            "subtotal.total": "TOTAL",
            "subtotal.tax": "TAX",
        }
    )
    source = {
        "invoice": {
            "seller_name": {"value": "Acme\nLtd", "bbox": [[0, 0, 1, 1]]},
            "invoice_number": {"value": "00123"},
        },
        "subtotal": {"total": {"value": "$581.00"}},
        "other_fields": {"keep": {"value": "unchanged"}},
    }
    pages = [
        {"document_id": "a", "page": 0, "reference_json": json.dumps(source)},
        {"document_id": "a", "page": 1, "reference_json": source},
        {"document_id": "b", "page": 0, "reference_json": {}},
    ]
    words = pd.DataFrame(
        [
            {
                "document_id": "a",
                "page": 0,
                "word_index": 0,
                "text": "Acme",
                "predicted_label": "B-SELLER_NAME",
                "confidence": 0.9,
            },
            {
                "document_id": "a",
                "page": 0,
                "word_index": 1,
                "text": "Ltd",
                "predicted_label": "I-SELLER_NAME",
                "confidence": 0.9,
            },
            {
                "document_id": "a",
                "page": 0,
                "word_index": 2,
                "text": "581.00",
                "predicted_label": "B-TOTAL",
                "confidence": 0.9,
            },
            {
                "document_id": "b",
                "page": 0,
                "word_index": 0,
                "text": "8",
                "predicted_label": "B-TOTAL",
                "confidence": 0.9,
            },
        ]
    )
    words["bbox"] = [[0, 0, 10, 10]] * len(words)
    # Deliberately different gold labels must not affect predicted JSON.
    words["gold_label"] = "O"
    artifacts = LayoutLMArtifacts(tmp_path)
    DocumentJSONInspector(schema).save(words, pages, artifacts, epoch=3)
    documents = json.loads((tmp_path / "document_predictions.json").read_text())[
        "documents"
    ]
    assert len(documents) == 2
    assert documents[0]["reference_json"] == source
    assert documents[0]["reference_values"]["invoice"]["invoice_number"] == "00123"
    assert documents[0]["predicted_json"]["invoice"]["seller_name"] == "Acme Ltd"
    fields = pd.read_csv(tmp_path / "document_fields.csv").set_index(
        ["document_id", "field"]
    )
    assert fields.loc[("a", "invoice.seller_name"), "whitespace_match"]
    assert not fields.loc[("a", "invoice.seller_name"), "exact_match"]
    assert fields.loc[("a", "invoice.invoice_number"), "status"] == "missing"
    assert fields.loc[("a", "subtotal.total"), "status"] == "incorrect"
    assert fields.loc[("b", "subtotal.total"), "status"] == "unexpected"
    metrics = json.loads((tmp_path / "document_metrics.json").read_text())
    assert metrics["exact_document_accuracy"] == 0
    by_field = {row["field"]: row for row in metrics["fields"]}
    assert by_field["invoice.seller_name"]["whitespace_accuracy"] == 1
    assert by_field["invoice.invoice_number"]["expected"] == 1
    assert by_field["invoice.invoice_number"]["missing"] == 1
    assert by_field["invoice.invoice_number"]["missing_rate"] == 1
    assert by_field["subtotal.tax"]["value_accuracy"] is None
    assert by_field["subtotal.total"]["unexpected"] == 1
    assert by_field["subtotal.total"]["unexpected_rate"] == 1


@pytest.mark.parametrize("failure", ["missing", "conflicting"])
def test_document_inspection_exposes_unavailable_source_references(tmp_path, failure):
    pages = [{"document_id": "a", "reference_json": {}}]
    if failure == "missing":
        pages[0].pop("reference_json")
    else:
        pages.append({"document_id": "a", "reference_json": {"invoice": {}}})
    with pytest.raises(ValueError, match="source JSON"):
        DocumentJSONInspector(InvoiceLabelSchema()).save(
            pd.DataFrame(), pages, LayoutLMArtifacts(tmp_path), epoch=1
        )
    assert not (tmp_path / "document_predictions.json").exists()
