import copy
import json
import math
from decimal import Decimal

import pandas as pd
import pytest

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.metrics import EpochMetricsResult, ValidationMetricsResult
from app.extraction.layoutlm.occurrence import (
    FieldOccurrenceEvaluator,
    FieldValueNormalizer,
)
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.layoutlm.total import TotalCandidateMerger, TotalSelector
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


def test_total_selection_ignores_nearby_ocr_keywords():
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    words = pd.DataFrame(
        [
            ("doc", 0, 0, "TOTAL", "O", 0.9, [40, 100, 90, 110]),
            ("doc", 0, 1, "55.00", "B-TOTAL", 0.78, [100, 100, 150, 110]),
            ("doc", 0, 2, "99.00", "B-TOTAL", 0.8, [300, 100, 350, 110]),
        ],
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
                "bbox",
            ]
        ),
    )

    spans = LayoutLMSpanDecoder(schema).decode(words)
    result = InvoiceJSONBuilder(schema).build(spans)

    assert result["subtotal"]["total"] == "99.00"


def test_document_inspection_hides_auxiliary_amounts_from_public_metrics():
    schema = InvoiceLabelSchema(
        {
            "subtotal.total": "TOTAL",
            "other_fields.amount_total_net": "AMOUNT_NET",
            "other_fields.amount_due": "AMOUNT_DUE",
        }
    )
    words = pd.DataFrame(
        [
            ("doc", 0, 0, "75.00", "B-TOTAL", 0.9, [0, 0, 50, 10], 0),
            ("doc", 0, 1, "20.00", "B-AMOUNT_NET", 0.9, [60, 0, 110, 10], 0),
            ("doc", 0, 2, "15.00", "B-AMOUNT_DUE", 0.9, [120, 0, 170, 10], 0),
        ],
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
                "bbox",
                "head",
            ]
        ),
    )
    source = {
        "subtotal": {
            "total": {
                "value": "75.00",
                "source_values": ["75.00"],
                "pages": [0],
                "bbox": [[0, 0, 50, 10]],
            }
        }
    }
    pages = [{"document_id": "doc", "page": 0, "reference_json": source}]

    predictions, fields, metrics = DocumentJSONInspector(schema).inspect(
        words, pages, epoch=1
    )

    assert predictions["documents"][0]["predicted_json"] == {
        "subtotal": {"total": "75.00"}
    }
    assert fields.field.tolist() == ["subtotal.total"]
    assert metrics["occurrences"]["evaluated_document_fields"] == 1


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


@pytest.mark.parametrize("failure", ["missing", "invalid", "conflicting", "empty"])
def test_document_inspection_exposes_unavailable_source_references(tmp_path, failure):
    pages: list[dict] = [{"document_id": "a", "reference_json": {}}]
    message = "source JSON"
    if failure == "missing":
        pages[0].pop("reference_json")
    elif failure == "invalid":
        pages[0]["reference_json"] = "[]"
    elif failure == "empty":
        pages.clear()
        message = "No document pages"
    else:
        pages.append({"document_id": "a", "reference_json": {"invoice": {}}})
    with pytest.raises(ValueError, match=message):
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
    for key in ("pairs", "true_positives", "false_positives", "false_negatives"):
        assert unavailable[f"spatial_{key}"] is None
    assert not unavailable["occurrences_available"]
    with pytest.raises(ValueError, match="equal lengths"):
        evaluator.evaluate([], {**annotation, "pages": [0]}, "A B")


@pytest.mark.parametrize(
    "field,entity",
    [
        (field, entity)
        for field, entity in InvoiceLabelSchema().field_to_entity.items()
        if field != "subtotal.total"
    ],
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
    evaluator = FieldOccurrenceEvaluator()
    assert evaluator.accepted_values({"value": "old"}, "old") == ["old"]
    assert evaluator.accepted_values({"source_values": []}, "old") == []
    assert evaluator.accepted_values(
        {"source_values": [None, "", "other", "other"]}, "old"
    ) == ["other"]


def test_total_selection_uses_soft_page_preference_and_keeps_all_candidates():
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
        "subtotal": {"total": "99.00", "tax": "17.00"}
    }
    assert len(builder.matches(entities)["subtotal.total"]) == 3
    assert builder.build([]) == {"subtotal": {"total": None, "tax": None}}


def test_occurrence_matching_rejects_invalid_overlap_threshold() -> None:
    with pytest.raises(ValueError, match="min_iou"):
        FieldOccurrenceEvaluator(min_iou=0)


@pytest.mark.parametrize(
    "field,entity,prediction,reference,normalized,anls",
    [
        ("subtotal.total", "TOTAL", "$401.50", "401.50", True, 6 / 7),
        ("subtotal.total", "TOTAL", "$2.250.00", "$2,250.00", True, 8 / 9),
        (
            "invoice.seller_address",
            "SELLER_ADDRESS",
            "NEWYORKNY",
            "NEW YORK NY",
            True,
            9 / 11,
        ),
        ("invoice.seller_name", "SELLER_NAME", "ACNE", "ACME", False, 0.75),
    ],
)
def test_inspection_reports_spatial_and_normalized_scores(
    field: str,
    entity: str,
    prediction: str,
    reference: str,
    normalized: bool,
    anls: float,
) -> None:
    group, key = field.split(".")
    annotation = {
        "value": reference,
        "source_values": [reference],
        "pages": [0],
        "bbox": [[0.1, 0.1, 0.2, 0.2]],
    }
    words = pd.DataFrame(
        [
            {
                "document_id": "doc",
                "page": 0,
                "word_index": 0,
                "text": prediction,
                "bbox": [100, 100, 200, 200],
                "predicted_label": f"B-{entity}",
                "confidence": 0.9,
            }
        ]
    )
    payload, fields, metrics = DocumentJSONInspector(
        InvoiceLabelSchema({field: entity})
    ).inspect(
        words,
        [{"document_id": "doc", "reference_json": {group: {key: annotation}}}],
        epoch=1,
    )
    document = payload["documents"][0]
    evaluation = document["field_evaluation"][field]
    assert evaluation["true_positives"] == 0
    assert evaluation["spatial_true_positives"] == 1
    assert evaluation["spatial_pairs"] == [
        {"prediction_index": 0, "reference_index": 0, "iou": 1.0}
    ]
    assert evaluation["selected_normalized_match"] is normalized
    assert document["normalized_match"] is normalized
    assert bool(fields.iloc[0].normalized_match) is normalized
    assert fields.iloc[0].anls == pytest.approx(anls)
    assert metrics["fields"][0]["normalized_accuracy"] == int(normalized)
    assert metrics["fields"][0]["mean_anls"] == pytest.approx(anls)
    assert metrics["occurrences"]["spatial_f1"] == 1.0
    assert metrics["occurrences"]["f1"] == 0.0
    scores = ValidationMetricsResult(
        EpochMetricsResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}),
        0.0,
        0.0,
        0.0,
        {},
        document_metrics=metrics,
    ).scalars
    assert scores["spatial_occurrence_f1"] == 1.0
    assert scores["normalized_document_accuracy"] == int(normalized)


@pytest.mark.parametrize(
    "text,expected",
    [
        (" US$ 1,234.50 CR: ", "1234.50"),
        ("€ 1.234,50", "1234.50"),
        ("10.382.62", "10382.62"),
        ("2,793,00", "2793.00"),
        ("12,50", "12.50"),
        ("£12,345", "12345.00"),
        ("$1,234.567", "1234.57"),
        ("GBP 372.", "372.00"),
        ("EUR", None),
        ("12x.50", None),
        (None, None),
    ],
)
def test_canonical_amount_handles_currency_and_separators(
    text: str | None, expected: str | None
) -> None:
    assert FieldValueNormalizer.canonical_amount(text) == (
        Decimal(expected) if expected is not None else None
    )


@pytest.mark.parametrize(
    "prediction,accepted,expected",
    [
        (None, [], 1.0),
        ("", [], 1.0),
        (None, ["abc"], 0.0),
        ("abc", [], 0.0),
        ("  A\n B ", ["a c", "a b"], 1.0),
    ],
)
def test_best_anls_handles_empty_and_alternate_values(
    prediction: str | None, accepted: list[str], expected: float
) -> None:
    assert FieldValueNormalizer.best_anls(prediction, accepted) == expected


def test_total_merge_pairs_nearest_currency_and_amount_in_the_same_line() -> None:
    entities: list[dict] = []
    for index, (text, box, confidence) in enumerate(
        [
            ("94.95", [140, 101, 180, 110], 0.9),
            ("USD", [110, 100, 130, 110], 0.7),
            ("€", [90, 100, 100, 110], 0.6),
            ("123.45", [140, 112, 180, 122], 0.5),
        ]
    ):
        entities.append(
            {
                "document_id": "doc",
                "label": "subtotal.total",
                "page": 0,
                "start": index,
                "end": index + 1,
                "text": text,
                "bbox": box,
                "confidence": confidence,
                "source_words": [{"word_index": index, "text": text, "bbox": box}],
            }
        )
    entities[1]["source_words"] += entities[0]["source_words"]
    original = copy.deepcopy(entities)
    merged, *unmatched = TotalCandidateMerger().merge(entities)
    assert merged["text"] == "USD 94.95"
    assert merged["bbox"] == [110, 100, 180, 110]
    assert (merged["start"], merged["end"]) == (0, 2)
    assert merged["confidence"] == pytest.approx(0.8)
    assert [word["word_index"] for word in merged["source_words"]] == [1, 0]
    assert unmatched == entities[2:]
    assert entities == original
    builder = InvoiceJSONBuilder(InvoiceLabelSchema({"subtotal.total": "TOTAL"}))
    assert builder.build(entities)["subtotal"]["total"] == "USD 94.95"
    assert builder.matches(entities)["subtotal.total"][0]["value"] == "USD 94.95"


@pytest.mark.parametrize(
    "change",
    [
        {"page": 1},
        {"document_id": "other"},
        {"label": "subtotal.tax"},
        {"bbox": [80, 0, 90, 10]},
        {"bbox": [15, 5, 25, 5]},
    ],
)
def test_total_merge_leaves_ineligible_pairs_alone(change: dict) -> None:
    common = {
        "document_id": "doc",
        "page": 0,
        "label": "subtotal.total",
        "confidence": 0.9,
    }
    currency = dict(common, text="USD", bbox=[0, 0, 10, 10], start=0, end=1)
    amount = dict(common, text="94.95", bbox=[15, 0, 25, 10], start=1, end=2)
    amount.update(change)
    assert TotalCandidateMerger().merge([currency, amount]) == [currency, amount]


def test_total_merge_keeps_currency_suffix_after_amount() -> None:
    common = {"page": 0, "label": "subtotal.total", "confidence": 0.9}
    amount = dict(common, text="94.95", bbox=[0, 0, 10, 10], start=0, end=1)
    currency = dict(common, text="USD", bbox=[15, 0, 25, 10], start=1, end=2)
    (merged,) = TotalCandidateMerger().merge([currency, amount])
    assert merged["text"] == "94.95 USD"
    assert "source_words" not in merged


@pytest.mark.parametrize(
    "candidates,expected",
    [
        ([("USD", 0, 0.99)], None),
        ([("631.89 US", 0, 0.99), ("631.89 USD", 1, 0.75)], "631.89 USD"),
        ([("11.00", 0, 0.90), ("12.00", 1, 0.83), ("12.00", 2, 0.81)], "12.00"),
        ([("USD", 0, 0.99), ("Other", 0, 0.8)], None),
        ([("$372.", 0, 0.99), ("$372.00", 0, 0.6)], "$372.00"),
        ([("$2.250.00", 0, 0.99), ("$2,250.00", 0, 0.6)], "$2,250.00"),
        ([("10.382.62", 0, 0.99), ("10,382.62", 0, 0.6)], "10,382.62"),
        ([("25,957.1", 0, 0.99), ("25,957.10", 0, 0.6)], "25,957.10"),
        (
            [("25,957.1", 2, 0.99), ("25,957.12", 1, 0.65), ("25,957.17", 0, 0.7)],
            "25,957.17",
        ),
        ([("$372.", 0, 0.99), ("$372.84", 1, 0.35)], "$372.84"),
        ([("94.95", 0, 0.95), ("95.00", 2, 0.35)], "94.95"),
        ([("94.95", 0, 0.95), ("95.00", 1, 0.35), ("$95.00", 2, 0.35)], "94.95"),
        ([("94.95", 0, 0.50), ("95.00", 2, 0.35)], "94.95"),
        ([("95?", 0, 0.90), ("95?", 2, 0.35)], "95?"),
    ],
)
def test_total_selection_prefers_complete_values_and_eligible_pages(
    candidates: list[tuple[str, int, float]], expected: str | None
) -> None:
    entities = [
        {
            "label": "subtotal.total",
            "text": text,
            "page": page,
            "confidence": confidence,
            "start": index,
            "end": index + 1,
            "bbox": [100, 100 + 50 * index, 200, 110 + 50 * index],
        }
        for index, (text, page, confidence) in enumerate(candidates)
    ]
    builder = InvoiceJSONBuilder(InvoiceLabelSchema({"subtotal.total": "TOTAL"}))
    assert builder.build(entities)["subtotal"]["total"] == expected


@pytest.mark.parametrize("detached", ["P.O. Box 4088", "中央区一丁目", "100 Bank Ave"])
def test_seller_address_prefers_letterhead_over_detached_lower_block(
    detached: str,
) -> None:
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.seller_address": "SELLER_ADDRESS",
        }
    )
    street = "40 West 23rd Street\nNew York, NY 10010"
    entities = [
        {
            "document_id": "doc",
            "page": 0,
            "start": 0,
            "end": 2,
            "label": "invoice.seller_name",
            "text": "Acme Corp",
            "bbox": [100, 80, 220, 90],
            "confidence": 0.99,
        },
        {
            "document_id": "doc",
            "page": 0,
            "start": 2,
            "end": 4,
            "label": "invoice.seller_address",
            "text": street,
            "bbox": [100, 100, 260, 125],
            "confidence": 0.95,
        },
        {
            "document_id": "doc",
            "page": 0,
            "start": 10,
            "end": 12,
            "label": "invoice.seller_name",
            "text": "Acme Corp",
            "bbox": [100, 380, 220, 390],
            "confidence": 0.99,
        },
        {
            "document_id": "doc",
            "page": 0,
            "start": 12,
            "end": 14,
            "label": "invoice.seller_address",
            "text": detached,
            "bbox": [100, 800, 260, 825],
            "confidence": 0.99,
        },
    ]
    builder = InvoiceJSONBuilder(schema, address_gap_ratio=0, address_name_gap_ratio=0)
    assert builder.build(entities)["invoice"]["seller_address"] == street


@pytest.mark.parametrize(
    ("field", "first_text", "first_conf", "second_text", "second_conf", "expected"),
    [
        (
            "invoice.seller_address",
            "10322 Auburn Road\nP.O. Box 530\nRockford, IL 61103",
            0.99,
            "500 Oak St\nChicago, IL 60601",
            0.95,
            "10322 Auburn Road\nP.O. Box 530\nRockford, IL 61103",
        ),
        (
            "invoice.seller_address",
            "P.O. Box 83198\nChicago, IL 60691",
            0.99,
            "P.O. Br 83198\nChicago, IL 60691",
            0.96,
            "P.O. Box 83198\nChicago, IL 60691",
        ),
        (
            "invoice.client_address",
            "P.O. Box 123\nBoston, MA 02211",
            0.99,
            "10 Main St\nNew York, NY 10001",
            0.95,
            "P.O. Box 123\nBoston, MA 02211",
        ),
        (
            "invoice.seller_address",
            "100 Main St.\nSt. Louis, MO 63101",
            0.99,
            "500 Oak Ave\nChicago, IL 60601",
            0.95,
            "100 Main St.\nSt. Louis, MO 63101",
        ),
        (
            "invoice.seller_address",
            "100 Oak Ct.\nHartford, CT 06101",
            0.99,
            "500 Oak Ave\nChicago, IL 60601",
            0.95,
            "100 Oak Ct.\nHartford, CT 06101",
        ),
    ],
)
def test_address_text_alone_does_not_override_confidence(
    field: str,
    first_text: str,
    first_conf: float,
    second_text: str,
    second_conf: float,
    expected: str,
) -> None:
    entity = field.split(".", 1)[1].upper()
    schema = InvoiceLabelSchema({field: entity})
    entities = [
        {
            "document_id": "doc",
            "page": 0,
            "start": index,
            "end": index + 1,
            "label": field,
            "text": text,
            "bbox": [100, 100 + index * 100, 260, 125 + index * 100],
            "confidence": confidence,
        }
        for index, (text, confidence) in enumerate(
            [(first_text, first_conf), (second_text, second_conf)]
        )
    ]
    builder = InvoiceJSONBuilder(schema, address_gap_ratio=0)
    assert builder.build(entities)["invoice"][field.split(".", 1)[1]] == expected


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([("9/21/20-9/26/20", 0.99), ("9/17/20", 0.85)], "9/17/20"),
        ([("921/20-9/26/20", 0.99), ("9/17/20", 0.85)], "9/17/20"),
        ([("10/29/18-", 0.99), ("10/26/18", 0.85)], "10/26/18"),
        ([("- 11/29/18", 0.99), ("10/26/18", 0.85)], "10/26/18"),
        ([("09/01/2020 / 09/30/2020", 0.99), ("10/01/2020", 0.85)], "10/01/2020"),
        ([("09/01/2020 – 09/30/2020", 0.99), ("10/01/2020", 0.85)], "10/01/2020"),
        ([("2020-09-01 - 2020-09-30", 0.99), ("2020-10-01", 0.85)], "2020-10-01"),
        (
            [("Sep 1, 2020 - Sep 30, 2020", 0.99), ("Oct 1, 2020", 0.85)],
            "Sep 1, 2020 - Sep 30, 2020",
        ),
        ([("11-27-2000", 0.99), ("11/20/2000", 0.90)], "11-27-2000"),
        ([("19-Mar-98", 0.99), ("20-Mar-98", 0.90)], "19-Mar-98"),
        ([("9/21/20-9/26/20", 0.99), ("9/28/20-10/02/20", 0.85)], "9/21/20-9/26/20"),
    ],
)
def test_invoice_date_prefers_single_dates_over_billing_ranges(
    candidates: list[tuple[str, float]], expected: str
) -> None:
    schema = InvoiceLabelSchema({"invoice.invoice_date": "INVOICE_DATE"})
    entities = [
        {
            "document_id": "doc",
            "page": 0,
            "start": index,
            "end": index + 1,
            "label": "invoice.invoice_date",
            "text": text,
            "bbox": [100, 100 + index * 30, 200, 115 + index * 30],
            "confidence": confidence,
        }
        for index, (text, confidence) in enumerate(candidates)
    ]
    builder = InvoiceJSONBuilder(schema)
    assert builder.build(entities)["invoice"]["invoice_date"] == expected


def test_date_score_penalizes_only_range_candidates() -> None:
    single = {"text": "11-27-2000", "confidence": 0.95}
    billing_range = {"text": "9/21/20-9/26/20", "confidence": 0.95}
    assert InvoiceJSONBuilder._date_score(single) == pytest.approx(0.95)
    assert InvoiceJSONBuilder._date_score(billing_range) == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("threshold", "expected_name", "expected_total"),
    [
        (0.0, "Low Name", "10.00"),
        (0.45, None, None),
        (0.40, "Low Name", None),
    ],
)
def test_min_selection_confidence_filters_low_confidence_fields_and_keeps_matches(
    threshold: float, expected_name: str | None, expected_total: str | None
) -> None:
    schema = InvoiceLabelSchema(
        {"invoice.seller_name": "SELLER_NAME", "subtotal.total": "TOTAL"}
    )
    entities = [
        {
            "document_id": "doc",
            "page": 0,
            "start": 0,
            "end": 1,
            "label": "invoice.seller_name",
            "text": "Low Name",
            "bbox": [100, 100, 200, 110],
            "confidence": 0.42,
        },
        {
            "document_id": "doc",
            "page": 0,
            "start": 1,
            "end": 2,
            "label": "subtotal.total",
            "text": "10.00",
            "bbox": [100, 200, 160, 210],
            "confidence": 0.39,
        },
    ]
    builder = InvoiceJSONBuilder(schema, min_selection_confidence=threshold)
    assert builder.build(entities) == {
        "invoice": {"seller_name": expected_name},
        "subtotal": {"total": expected_total},
    }
    matches = builder.matches(entities)
    assert len(matches["invoice.seller_name"]) == 1
    assert len(matches["subtotal.total"]) == 1


def test_total_selector_confidence_floor_keeps_clusters_with_high_confidence_prefix() -> (
    None
):
    candidates = [
        {
            "label": "subtotal.total",
            "text": "$372.",
            "page": 0,
            "start": 0,
            "end": 1,
            "bbox": [100, 100, 140, 110],
            "confidence": 0.99,
        },
        {
            "label": "subtotal.total",
            "text": "$372.84",
            "page": 1,
            "start": 0,
            "end": 1,
            "bbox": [100, 100, 150, 110],
            "confidence": 0.35,
        },
    ]
    assert TotalSelector(min_selection_confidence=0.45).select(candidates) == "$372.84"
    assert TotalSelector(min_selection_confidence=0.45).select([candidates[1]]) is None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.nan, math.inf])
def test_min_selection_confidence_rejects_invalid_thresholds(threshold: float) -> None:
    with pytest.raises(ValueError, match="min_selection_confidence"):
        TotalSelector(threshold)
    with pytest.raises(ValueError, match="min_selection_confidence"):
        InvoiceJSONBuilder(InvoiceLabelSchema({}), min_selection_confidence=threshold)
    with pytest.raises(ValueError, match="min_selection_confidence"):
        DocumentJSONInspector(
            InvoiceLabelSchema({}), min_selection_confidence=threshold
        )


def test_prediction_contract_v6_documents_selection_rules_and_confidence_floor() -> (
    None
):
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_address": "SELLER_ADDRESS",
            "invoice.invoice_date": "INVOICE_DATE",
            "subtotal.total": "TOTAL",
        }
    )
    words = pd.DataFrame(
        [
            ("doc", 0, 0, "400.00", "B-TOTAL", 0.40, [100, 100, 150, 110]),
        ],
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
                "bbox",
            ]
        ),
    )
    pages = [{"document_id": "doc", "page": 0, "reference_json": {}}]
    payload, fields, metrics = DocumentJSONInspector(schema).inspect(
        words, pages, epoch=1
    )
    contract = payload["prediction_contract"]
    assert contract["version"] == 8
    assert "strict ordered subsequence" in contract["selection"]
    assert "different page" in contract["selection"]
    assert "at least the shorter confidence minus 0.15" in contract["selection"]
    assert contract["decoder"] is None
    assert contract["min_selection_confidence"] == pytest.approx(0.35)
    assert "letterhead" in contract["seller_address_selection"].lower()
    assert "single date" in contract["invoice_date_selection"].lower()
    assert "min_selection_confidence" in contract["total_selection"]
    assert payload["documents"][0]["predicted_json"]["subtotal"]["total"] == "400.00"
    assert (
        fields.loc[fields.field.eq("subtotal.total"), "status"].iloc[0] == "unexpected"
    )
    assert metrics["exact_document_accuracy"] == 0.0

    unfiltered, unfiltered_fields, _ = DocumentJSONInspector(
        schema, min_selection_confidence=0.0
    ).inspect(words, pages, epoch=1)
    assert unfiltered["documents"][0]["predicted_json"]["subtotal"]["total"] == "400.00"
    assert (
        unfiltered_fields.loc[
            unfiltered_fields.field.eq("subtotal.total"), "status"
        ].iloc[0]
        == "unexpected"
    )


@pytest.mark.parametrize("decoder", ["grouped_bio_crf", "token_argmax"])
def test_prediction_contract_records_decoder_when_known(decoder: str) -> None:
    """Record each decoder mode in the prediction contract."""
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    words = pd.DataFrame(
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "bbox",
                "predicted_label",
                "confidence",
            ]
        )
    )
    pages = [{"document_id": "doc", "page": 0, "reference_json": {}}]

    payload, _, _ = DocumentJSONInspector(schema, decoder=decoder).inspect(
        words, pages, epoch=1
    )

    assert payload["prediction_contract"]["decoder"] == decoder


@pytest.mark.parametrize(
    "pages,expected",
    [
        ((0, 1), "Rua Brasil Bloco A 10"),
        ((0, 0), "Rua Brasil 10"),
    ],
    ids=["cross-page-subsequence", "same-page-candidates-stay-distinct"],
)
def test_party_subset_selection_is_cross_page_and_uses_subsequence(
    pages: tuple[int, int], expected: str
) -> None:
    schema = InvoiceLabelSchema({"invoice.client_name": "CLIENT_NAME"})
    candidates = [
        {
            "document_id": "doc",
            "page": pages[0],
            "start": 0,
            "end": 3,
            "label": "invoice.client_name",
            "text": "Rua Brasil 10",
            "confidence": 0.90,
            "bbox": [0, 0, 30, 10],
        },
        {
            "document_id": "doc",
            "page": pages[1],
            "start": 0,
            "end": 5,
            "label": "invoice.client_name",
            "text": "Rua Brasil Bloco A 10",
            "confidence": 0.80,
            "bbox": [0, 0, 50, 10],
        },
    ]

    result = InvoiceJSONBuilder(schema, join_address_fragments=True).build(candidates)

    assert result["invoice"]["client_name"] == expected


@pytest.mark.parametrize(
    "change,context,joined",
    [
        ({}, [], True),
        (
            {"start": 4, "end": 5},
            [{"page": 0, "word_index": 2, "bbox": [400, 100, 450, 110]}],
            True,
        ),
        (
            {"start": 4, "end": 5},
            [{"page": 0, "word_index": 2, "bbox": [155, 100, 165, 110]}],
            False,
        ),
        ({"page": 1}, [], False),
        ({"bbox": [116, 121, 165, 131]}, [], False),
        ({"bbox": [100, 123, 165, 133]}, [], False),
        ({}, [{"page": 0, "text": "中", "bbox": [125, 111, 130, 120]}], False),
    ],
)
def test_party_name_joins_only_aligned_adjacent_lines(
    change: dict, context: list[dict], joined: bool
) -> None:
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    first = {
        "page": 0,
        "start": 0,
        "end": 1,
        "label": "invoice.seller_name",
        "bbox": [100, 100, 160, 110],
        "confidence": 0.9,
        "text": "Twin Falls",
    }
    second = {
        **first,
        "start": 1,
        "end": 2,
        "text": "KSVT",
        "bbox": [100, 121, 165, 131],
        **change,
    }
    value = InvoiceJSONBuilder(schema).build([first, second], context)
    assert value["invoice"]["seller_name"] == (
        "Twin Falls\nKSVT" if joined else "Twin Falls"
    )


@pytest.mark.parametrize(
    "field,garbled,clean",
    [
        ("seller_name", "Open! Accounting LLC", "Open Accounting LLC"),
        ("client_address", "10 A St 20005-2028967833", "10 A St 20005-2028"),
    ],
)
def test_close_party_candidates_prefer_clean_text(
    field: str, garbled: str, clean: str
) -> None:
    schema = InvoiceLabelSchema({f"invoice.{field}": field.upper()})
    entities = [
        {
            "page": 0,
            "start": i,
            "end": i + 1,
            "label": f"invoice.{field}",
            "bbox": [0, 100, 300, 120],
            "confidence": confidence,
            "text": value,
        }
        for i, (value, confidence) in enumerate([(garbled, 0.94), (clean, 0.92)])
    ]
    assert (
        InvoiceJSONBuilder(schema, address_gap_ratio=0).build(entities)["invoice"][
            field
        ]
        == clean
    )


def test_total_selector_gives_agreement_bonus_well_above_best_single() -> None:
    """Keep the agreement bonus for clusters far above best_single."""
    candidates = [
        {
            "label": "subtotal.total",
            "text": "100.00",
            "page": 0,
            "start": 0,
            "end": 1,
            "bbox": [100, 100, 150, 110],
            "confidence": 0.90,
        },
        {
            "label": "subtotal.total",
            "text": "100.00",
            "page": 1,
            "start": 0,
            "end": 1,
            "bbox": [100, 100, 150, 110],
            "confidence": 0.85,
        },
        {
            "label": "subtotal.total",
            "text": "200.00",
            "page": 0,
            "start": 2,
            "end": 3,
            "bbox": [100, 150, 150, 160],
            "confidence": 0.85,
        },
        {
            "label": "subtotal.total",
            "text": "200.00",
            "page": 1,
            "start": 2,
            "end": 3,
            "bbox": [100, 150, 150, 160],
            "confidence": 0.80,
        },
        {
            "label": "subtotal.total",
            "text": "50.00",
            "page": 0,
            "start": 4,
            "end": 5,
            "bbox": [100, 200, 150, 210],
            "confidence": 0.70,
        },
    ]

    assert TotalSelector(min_selection_confidence=0.35).select(candidates) == "100.00"


def test_cleanest_address_compares_address_score_not_raw_confidence() -> None:
    """Do not let a bottom-page address with higher raw confidence win a tie."""
    schema = InvoiceLabelSchema({"invoice.seller_address": "SELLER_ADDRESS"})
    entities = [
        {
            "page": 0,
            "start": 0,
            "end": 1,
            "label": "invoice.seller_address",
            "bbox": [100, 100, 300, 130],
            "confidence": 0.90,
            "text": "10 A St, City 12345",
        },
        {
            "page": 0,
            "start": 10,
            "end": 11,
            "label": "invoice.seller_address",
            "bbox": [100, 800, 300, 830],
            "confidence": 0.91,
            "text": "10 A St City 12345",
        },
    ]

    assert (
        InvoiceJSONBuilder(schema, address_gap_ratio=0).build(entities)["invoice"][
            "seller_address"
        ]
        == "10 A St, City 12345"
    )


@pytest.mark.parametrize(
    "context_box,expected",
    [
        ([400, 100, 450, 110], "Twin Falls\nKSVT"),
        ([155, 100, 165, 110], "Twin Falls"),
    ],
)
def test_document_inspection_joins_name_lines_with_selected_word_indices(
    context_box: list[int], expected: str
) -> None:
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    words = pd.DataFrame(
        [
            ("doc", 0, 0, "Twin Falls", "B-SELLER_NAME", 0.9, [100, 100, 160, 110]),
            ("doc", 0, 1, "Header", "O", 0.9, context_box),
            ("doc", 0, 2, "KSVT", "B-SELLER_NAME", 0.9, [100, 121, 165, 131]),
        ],
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
                "bbox",
            ]
        ),
    )
    pages = [{"document_id": "doc", "page": 0, "reference_json": {}}]
    payload, _, _ = DocumentJSONInspector(schema).inspect(words, pages, epoch=1)
    assert (
        payload["documents"][0]["predicted_json"]["invoice"]["seller_name"] == expected
    )


@pytest.mark.parametrize("group_column", ["head", "field"])
def test_decode_records_matches_dataframe_for_overlapping_multipage_inputs(
    group_column: str,
) -> None:
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "subtotal.total": "TOTAL",
        }
    )
    records = [
        {
            "document_id": "b",
            "page": 1,
            "word_index": 0,
            "text": "99",
            "bbox": json.dumps([10, 20, 30, 40]),
            "predicted_label": "B-TOTAL",
            "confidence": 0.8,
            group_column: "second",
        },
        {
            "document_id": "a",
            "page": 0,
            "word_index": 1,
            "text": "Ltd",
            "bbox": [5, 0, 15, 10],
            "predicted_label": "I-SELLER_NAME",
            "confidence": 0.9,
            group_column: "first",
        },
        {
            "document_id": "a",
            "page": 0,
            "word_index": 1,
            "text": "Ltd",
            "bbox": [5, 0, 15, 10],
            "predicted_label": "O",
            "confidence": 0.2,
            group_column: "first",
        },
        {
            "document_id": "a",
            "page": 0,
            "word_index": 0,
            "text": "Acme",
            "bbox": [0, 0, 4, 10],
            "predicted_label": "B-SELLER_NAME",
            "confidence": 0.8,
            group_column: "first",
        },
        {
            "document_id": "a",
            "page": 0,
            "word_index": 2,
            "text": "10",
            "bbox": [20, 0, 30, 10],
            "predicted_label": "B-TOTAL",
            "confidence": 0.95,
            group_column: "second",
        },
        {
            "document_id": "a",
            "page": 1,
            "word_index": 0,
            "text": "Other",
            "bbox": [0, 0, 8, 10],
            "predicted_label": "B-TOTAL",
            "confidence": 0.7,
            group_column: "first",
        },
    ]
    decoder = LayoutLMSpanDecoder(schema)
    expected = decoder.decode(pd.DataFrame(records))
    assert decoder.decode_records(records) == expected
    assert decoder.decode(records) == expected
