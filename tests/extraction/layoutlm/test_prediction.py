import copy
import json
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
from app.extraction.layoutlm.total import TotalCandidateMerger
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


def test_total_context_uses_nearby_ocr_words_without_gold_labels():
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

    assert spans[0]["total_context"] == ["TOTAL"]
    assert spans[0]["context_score"] > 0
    assert result["subtotal"]["total"] == "55.00"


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
