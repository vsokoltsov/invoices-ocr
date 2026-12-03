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
    result = InvoiceJSONBuilder(schema, address_gap_ratio=0).build(spans)
    assert result == {
        "invoice": {
            "seller_name": "Acme Ltd",
            "seller_address": "10 Main",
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
    documents = [
        json.loads(line)
        for line in (tmp_path / "document_predictions.jsonl").read_text().splitlines()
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
    metrics = json.loads(
        (tmp_path / "document_metrics.jsonl").read_text().splitlines()[0]
    )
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
    assert not (tmp_path / "document_predictions.jsonl").exists()


def test_all_fields_keep_candidates_and_score_selection_separately(tmp_path):
    schema = InvoiceLabelSchema()
    source, words = {}, []
    for index, (field, entity) in enumerate(schema.field_to_entity.items()):
        group, key = field.split(".")
        source.setdefault(group, {})[key] = {
            "value": f"target {index}",
            "source_values": [f"target {index}", f"alternate {index}"],
            "pages": [1, 2],
            "bbox": [[0.1, 0.2, 0.3, 0.4]] * 2,
        }
        for occurrence, (text, page, confidence) in enumerate(
            [
                (f"wrong {index}", 1, 0.99),
                (f"target {index}", 1, 0.9),
                (f"target {index}", 1, 0.8),
            ]
        ):
            words.append(
                {
                    "document_id": "a",
                    "page": page,
                    "word_index": index * 3 + occurrence,
                    "text": text,
                    "bbox": [100, 200, 300, 400],
                    "predicted_label": f"B-{entity}",
                    "confidence": confidence,
                }
            )
    DocumentJSONInspector(schema, address_gap_ratio=0).save(
        pd.DataFrame(words),
        [{"document_id": "a", "reference_json": source}],
        LayoutLMArtifacts(tmp_path),
        epoch=1,
    )
    document = json.loads(
        (tmp_path / "document_predictions.jsonl").read_text().splitlines()[0]
    )
    for index, field in enumerate(schema.field_to_entity):
        group, key = field.split(".")
        assert document["predicted_json"][group][key] == f"wrong {index}"
        assert document["matches"][field][1] == {
            "value": f"target {index}",
            "confidence": 0.9,
            "page": 1,
            "bbox": [0.1, 0.2, 0.3, 0.4],
        }
        evaluation = document["field_evaluation"][field]
        assert evaluation["candidate_recovered"]
        assert evaluation["true_positives"] == 1
        assert evaluation["false_positives"] == 2
        assert evaluation["false_negatives"] == 1
        assert evaluation["pairs"][0]["prediction_index"] == 1
    metrics = json.loads(
        (tmp_path / "document_metrics.jsonl").read_text().splitlines()[0]
    )
    assert metrics["occurrences"]["candidate_recall"] == 1
    assert metrics["occurrences"]["precision"] == pytest.approx(1 / 3)
    assert metrics["occurrences"]["recall"] == 0.5
    assert all(field["value_accuracy"] == 0 for field in metrics["fields"])


def test_occurrence_matching_reassigns_pairs_and_requires_page_text_and_location():
    from app.extraction.layoutlm.occurrence import FieldOccurrenceEvaluator

    evaluator = FieldOccurrenceEvaluator()
    annotation = {
        "source_values": ["A\nB", "A B"],
        "pages": [0, 0],
        "bbox": [[0, 0, 0.6, 1], [0.4, 0, 1, 1]],
    }
    predictions = [
        {"value": "A B", "page": 0, "bbox": [0, 0, 1, 1]},
        {"value": "A B", "page": 0, "bbox": [0, 0, 0.6, 1]},
        {"value": "A B", "page": 1, "bbox": [0, 0, 1, 1]},
        {"value": "A B", "page": 0, "bbox": [0, 2, 1, 3]},
        {"value": "A", "page": 0, "bbox": [0, 0, 1, 1]},
    ]
    result = evaluator.evaluate(predictions, annotation, "A B")
    assert result["true_positives"] == 2
    assert result["false_positives"] == 3
    assert result["false_negatives"] == 0
    assert [
        (pair["prediction_index"], pair["reference_index"]) for pair in result["pairs"]
    ] == [(0, 1), (1, 0)]
    assert evaluator.evaluate(predictions, None, None)["false_positives"] == 5
    unavailable = evaluator.evaluate(predictions, {"value": "A B"}, "A B")
    assert unavailable["true_positives"] is None
    assert not unavailable["occurrences_available"]
    with pytest.raises(ValueError, match="equal lengths"):
        evaluator.evaluate([], {**annotation, "pages": [0]}, "A B")


@pytest.mark.parametrize(
    "field,entity", list(InvoiceLabelSchema().field_to_entity.items())
)
@pytest.mark.parametrize(
    "prediction,exact,normalized",
    [
        ("Second\nvalue", True, True),
        ("Second value", False, True),
        ("Second", False, False),
        ("First value Second value", False, False),
    ],
)
def test_selected_values_accept_complete_alternatives_for_every_field(
    field, entity, prediction, exact, normalized
):
    group, key = field.split(".")
    annotation = {
        "value": "First value",
        "source_values": ["First value", "Second\nvalue"],
        "pages": [0, 1],
        "bbox": [[0.1, 0.2, 0.3, 0.4]] * 2,
    }
    source = {group: {key: annotation}}
    words = pd.DataFrame(
        [
            {
                "document_id": "doc",
                "page": 1,
                "word_index": 0,
                "text": prediction,
                "bbox": [100, 200, 300, 400],
                "predicted_label": f"B-{entity}",
                "confidence": 0.9,
            }
        ]
    )
    documents, fields, metrics = DocumentJSONInspector(
        InvoiceLabelSchema({field: entity})
    ).inspect(words, [{"document_id": "doc", "reference_json": source}], epoch=1)
    assert bool(fields.iloc[0].exact_match) is exact
    assert bool(fields.iloc[0].whitespace_match) is normalized
    assert metrics["fields"][0]["value_accuracy"] == int(exact)
    assert metrics["fields"][0]["whitespace_accuracy"] == int(normalized)
    assert metrics["occurrences"]["candidate_recall"] == int(normalized)
    evaluation = documents["documents"][0]["field_evaluation"][field]
    assert evaluation["accepted_values"] == ["First value", "Second\nvalue"]
    assert evaluation["true_positives"] == int(normalized)
    assert evaluation["false_negatives"] == 2 - int(normalized)
    assert annotation["value"] == "First value"
    assert documents["documents"][0]["predicted_json"][group][key] == prediction


def test_reference_value_fallback_is_used_only_when_source_values_are_missing():
    from app.extraction.layoutlm.occurrence import FieldOccurrenceEvaluator

    evaluator = FieldOccurrenceEvaluator()
    assert evaluator.accepted_values({"value": "old"}, "old") == ["old"]
    assert evaluator.accepted_values({"source_values": []}, "old") == []
    assert evaluator.accepted_values(
        {"source_values": [None, "", "other", "other"]}, "old"
    ) == ["other"]


def test_total_selection_uses_last_candidate_page_and_keeps_all_candidates():
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL", "subtotal.tax": "TAX"})
    entities = [
        {
            "label": field,
            "text": value,
            "page": page,
            "confidence": confidence,
            "start": start,
            "bbox": [100, 200, 300, 400],
        }
        for field, value, page, confidence, start in [
            ("subtotal.total", "99.00", 0, 0.999, 0),
            ("subtotal.total", "201.00", 2, 0.9, 0),
            ("subtotal.total", "202.00", 2, 0.9, 1),
            ("subtotal.tax", "17.00", 0, 0.99, 1),
            ("subtotal.tax", "18.00", 4, 0.5, 0),
        ]
    ]
    builder = InvoiceJSONBuilder(schema)
    assert builder.build(entities[::-1]) == {
        "subtotal": {"total": "201.00", "tax": "17.00"}
    }
    assert len(builder.matches(entities)["subtotal.total"]) == 3
    assert builder.build([]) == {"subtotal": {"total": None, "tax": None}}
