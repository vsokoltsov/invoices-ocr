"""Check guarded fuzzy diagnostics for client and seller fields."""

import pandas as pd

from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.occurrence import FieldOccurrenceEvaluator
from app.extraction.schema import InvoiceLabelSchema


def test_fuzzy_address_occurrences_keep_exact_ordered_digits() -> None:
    evaluator = FieldOccurrenceEvaluator()
    annotation = {
        "source_values": ["12 Main Street, 10001"],
        "pages": [0],
        "bbox": [[0.1, 0.1, 0.3, 0.2]],
    }
    predictions = [
        {"value": "12 Main Stret, 10001", "page": 0, "bbox": [0.1, 0.1, 0.3, 0.2]},
        {"value": "13 Main Stret, 10001", "page": 0, "bbox": [0.1, 0.1, 0.3, 0.2]},
    ]

    result = evaluator.evaluate(
        predictions,
        annotation,
        annotation["source_values"][0],
        field="invoice.client_address",
    )

    assert result["true_positives"] == 0
    assert result["fuzzy_true_positives"] == 1
    assert result["fuzzy_false_positives"] == 1
    assert result["fuzzy_false_negatives"] == 0
    assert result["fuzzy_pairs"][0]["similarity"] >= 0.85
    blank_reference = {
        "source_values": [""],
        "pages": [0],
        "bbox": [[0.1, 0.1, 0.3, 0.2]],
    }
    blank_result = evaluator.evaluate(
        [{"value": "", "page": 0, "bbox": [0.1, 0.1, 0.3, 0.2]}],
        blank_reference,
        "",
        field="invoice.client_address",
    )
    assert blank_result["fuzzy_true_positives"] == 0


def test_inspection_reports_selected_name_fuzzy_match_without_changing_value() -> None:
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    source = {
        "invoice": {
            "seller_name": {
                "value": "Acme Ltd",
                "source_values": ["Acme Ltd"],
                "pages": [0],
                "bbox": [[0.1, 0.1, 0.3, 0.2]],
            }
        }
    }
    words = pd.DataFrame(
        [
            {
                "document_id": "doc",
                "page": 0,
                "word_index": 0,
                "text": "Acme Ltt",
                "bbox": [100, 100, 300, 200],
                "predicted_label": "B-SELLER_NAME",
                "confidence": 0.9,
            }
        ]
    )

    payload, fields, metrics = DocumentJSONInspector(schema).inspect(
        words,
        [
            {"document_id": "doc", "reference_json": source},
            {
                "document_id": "absent",
                "reference_json": {"invoice": {"seller_name": None}},
            },
        ],
        epoch=1,
    )

    evaluation = payload["documents"][0]["field_evaluation"]["invoice.seller_name"]
    assert (
        payload["documents"][0]["predicted_json"]["invoice"]["seller_name"]
        == "Acme Ltt"
    )
    assert evaluation["true_positives"] == 0
    assert evaluation["selected_fuzzy_match"] is True
    assert bool(fields.iloc[0].fuzzy_match) is True
    assert metrics["fields"][0]["fuzzy_match_rate"] == 1.0
    assert metrics["fields"][0]["fuzzy_match_expected"] == 1
    assert pd.isna(fields.iloc[1].fuzzy_match)
    assert (
        "diagnostic only"
        in payload["prediction_contract"]["fuzzy_occurrence_matching"].lower()
    )
