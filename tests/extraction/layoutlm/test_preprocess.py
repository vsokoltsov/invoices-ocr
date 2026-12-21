import json
from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.preprocess import AssignWords, InvoicePreprocessor
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    AUXILIARY_GROUPED_FIELDS,
    grouped_training_schema,
    public_label_ids,
    public_schema,
)
from app.extraction.schema import InvoiceLabelSchema


def test_legacy_public_schema_keeps_custom_expanded_field():
    schema = InvoiceLabelSchema(
        {"other_fields.order_id": "ORDER_ID", **AUXILIARY_AMOUNT_FIELDS},
        grouped_schema_version=1,
    )
    visible = public_schema(schema, grouped=True)
    assert visible.grouped_schema_version == 1
    assert public_schema(visible, grouped=True).field_to_entity == {
        "other_fields.order_id": "ORDER_ID"
    }
    assert public_label_ids(schema, grouped=True)[schema.label2id["B-ORDER_ID"]] == 1


@pytest.mark.parametrize("version", [1, 2, 3])
def test_grouped_schema_adds_auxiliary_fields_for_version(version):
    public = InvoiceLabelSchema({"subtotal.total": "TOTAL"}, version)
    auxiliary = AUXILIARY_GROUPED_FIELDS if version == 2 else AUXILIARY_AMOUNT_FIELDS

    expanded = grouped_training_schema(public)

    assert expanded.grouped_schema_version == version
    assert expanded.field_to_entity == {**public.field_to_entity, **auxiliary}
    assert expanded.injected_auxiliary_fields == frozenset(auxiliary)
    assert (
        public_schema(expanded, grouped=True).field_to_entity == public.field_to_entity
    )


def test_grouped_schema_keeps_custom_auxiliary_path():
    schema = InvoiceLabelSchema({"other_fields.order_id": "PUBLIC_CUSTOM_ID"})

    expanded = grouped_training_schema(schema)
    visible = public_schema(expanded, grouped=True)

    assert expanded.field_to_entity["other_fields.order_id"] == "PUBLIC_CUSTOM_ID"
    assert visible.field_to_entity == schema.field_to_entity
    assert (
        public_label_ids(expanded, grouped=True)[
            expanded.label2id["B-PUBLIC_CUSTOM_ID"]
        ]
        == visible.label2id["B-PUBLIC_CUSTOM_ID"]
    )


def test_grouped_schema_keeps_custom_entity_name():
    schema = InvoiceLabelSchema({"custom.order_id": "ORDER_ID"})

    expanded = grouped_training_schema(schema)

    assert "other_fields.order_id" not in expanded.field_to_entity
    assert (
        public_schema(expanded, grouped=True).field_to_entity == schema.field_to_entity
    )


def test_grouped_explicit_auxiliary_field_is_public_and_required(document_row):
    schema = grouped_training_schema(
        InvoiceLabelSchema({"other_fields.order_id": "ORDER_ID"})
    )
    data = json.loads(document_row.json_data)
    data["other_fields"] = {"order_id": {"pages": [0], "bbox": [[0.8, 0.8, 0.9, 0.9]]}}
    document_row.json_data = json.dumps(data)
    processor = InvoicePreprocessor(
        schema.field_to_entity,
        classifier_mode=ClassifierMode.GROUPED,
        injected_auxiliary_fields=schema.injected_auxiliary_fields,
    )

    records, rejected = processor.run(pd.DataFrame([vars(document_row)]))

    assert public_schema(schema, grouped=True).field_to_entity == {
        "other_fields.order_id": "ORDER_ID"
    }
    assert public_label_ids(schema, grouped=True)[schema.label2id["B-ORDER_ID"]] == 1
    assert not records
    assert "annotation_without_assigned_words" in rejected.reason.iloc[0]


@pytest.mark.parametrize("field", ["amount_due", "amount_total_net"])
@pytest.mark.parametrize("version", [1, 2])
def test_grouped_custom_amount_optional_by_version(field, version, document_row):
    data = json.loads(document_row.json_data)
    data["other_fields"] = {field: {"pages": [0], "bbox": [[0.8, 0.8, 0.9, 0.9]]}}
    document_row.json_data = json.dumps(data)
    processor = InvoicePreprocessor(
        {f"other_fields.{field}": "CUSTOM_AMOUNT"},
        classifier_mode=ClassifierMode.GROUPED,
        grouped_schema_version=version,
    )

    records, rejected = processor.run(pd.DataFrame([vars(document_row)]))

    assert bool(records) == (version == 1)
    assert rejected.empty == (version == 1)


@pytest.mark.parametrize("mode", list(ClassifierMode))
@pytest.mark.parametrize("version", [1, 2])
def test_optional_annotations_follow_mode_and_schema(mode, version, document_row):
    data = json.loads(document_row.json_data)
    data["other_fields"] = {
        name: {"pages": [0], "bbox": [[0.8, 0.8, 0.9, 0.9]]}
        for name in ("amount_due", "amount_total_net", "order_id")
    }
    document_row.json_data = json.dumps(data)
    schema = InvoiceLabelSchema(
        {**AUXILIARY_AMOUNT_FIELDS, "other_fields.order_id": "ORDER_ID"}, version
    )
    processor = InvoicePreprocessor(
        schema.field_to_entity, classifier_mode=mode, grouped_schema_version=version
    )
    records, rejected = processor.run(pd.DataFrame([vars(document_row)]))
    assert bool(records) == (mode == ClassifierMode.GROUPED and version == 2)
    assert rejected.empty == bool(records)


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_amount_annotations_are_optional_in_all_modes(mode, document_row):
    data = json.loads(document_row.json_data)
    data["other_fields"] = {
        name: {"pages": [0], "bbox": [[0.8, 0.8, 0.9, 0.9]]}
        for name in ("amount_due", "amount_total_net")
    }
    document_row.json_data = json.dumps(data)
    processor = InvoicePreprocessor(AUXILIARY_AMOUNT_FIELDS, classifier_mode=mode)
    records, rejected = processor.run(pd.DataFrame([vars(document_row)]))
    assert records
    assert rejected.empty


def test_grouped_custom_entity_on_auxiliary_path_is_required(document_row):
    data = json.loads(document_row.json_data)
    data["other_fields"] = {"order_id": {"pages": [0], "bbox": [[0.8, 0.8, 0.9, 0.9]]}}
    document_row.json_data = json.dumps(data)
    processor = InvoicePreprocessor(
        {"other_fields.order_id": "PUBLIC_CUSTOM_ID"},
        classifier_mode=ClassifierMode.GROUPED,
    )

    records, rejected = processor.run(pd.DataFrame([vars(document_row)]))

    assert not records
    assert len(rejected) == 1
    assert "annotation_without_assigned_words" in rejected.reason.iloc[0]


def test_preparation_orders_words_normalizes_boxes_and_keeps_pages(document_row):
    records = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)
    assert records[0]["words"] == ["A", "BB", "C"]
    assert records[0]["boxes"] == [
        [100, 100, 200, 200],
        [300, 100, 500, 200],
        [100, 400, 200, 500],
    ]
    assert [record["page"] for record in records] == [0, 1]
    assert records[1]["words"] == ["Other"]


def test_schema_paths_and_entity_names_are_used(document_row):
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    records = InvoicePreprocessor(
        schema.field_to_entity, schema.label2id
    ).prepare_document(document_row)
    assert [schema.id2label[index] for index in records[0]["labels"]] == [
        "B-SELLER_NAME",
        "I-SELLER_NAME",
        "O",
    ]
    assert records[0]["pdf_path"] == document_row.pdf_path
    assert records[1]["labels"] == [schema.label2id["O"]]


def test_auxiliary_docile_amounts_supervise_the_grouped_total_head(document_row):
    data = json.loads(document_row.json_data)
    data["subtotal"] = {
        "total": {
            "source_values": ["75.00"],
            "pages": [0, 0],
            "bbox": [[0.1, 0.1, 0.2, 0.2], [0.7, 0.1, 0.8, 0.2]],
        }
    }
    data["other_fields"] = {
        "amount_total_net": {
            "source_values": ["20.00", "20.00"],
            "pages": [0, 0],
            "bbox": [[0.3, 0.1, 0.4, 0.2], [0.7, 0.1, 0.8, 0.2]],
        },
        "amount_due": {
            "source_values": ["15.00"],
            "pages": [0],
            "bbox": [[0.5, 0.1, 0.6, 0.2]],
        },
    }
    document_row.json_data = json.dumps(data)
    document_row.text_with_boxes = [
        {"text": "75.00", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.2, 0.2]},
        {"text": "20.00", "start": 10, "page": 0, "bbox": [0.3, 0.1, 0.4, 0.2]},
        {"text": "15.00", "start": 20, "page": 0, "bbox": [0.5, 0.1, 0.6, 0.2]},
        {"text": "75.00", "start": 30, "page": 0, "bbox": [0.7, 0.1, 0.8, 0.2]},
    ]
    schema = grouped_training_schema(InvoiceLabelSchema({"subtotal.total": "TOTAL"}))
    preprocessor = InvoicePreprocessor(
        schema.field_to_entity,
        schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
    )

    records, rejected = preprocessor.run(pd.DataFrame([vars(document_row)]))

    assert rejected.empty
    total_head = preprocessor.layout.head_for_field("subtotal.total")
    targets = records[0]["labels"][total_head]
    assert targets == [
        schema.label2id["B-TOTAL"],
        schema.label2id["B-AMOUNT_NET"],
        schema.label2id["B-AMOUNT_DUE"],
        schema.label2id["B-TOTAL"],
    ]


def test_main_total_annotation_owns_words_shared_with_auxiliary_amounts():
    row = pd.Series(
        {
            "json_data": {"metadata": {"page_count": 1}},
            "text_with_boxes": [
                {"text": "75.00", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.2, 0.2]}
            ],
            "annotations": [
                {
                    "field": "TOTAL",
                    "priority": 1,
                    "page": 0,
                    "box": [0.1, 0.1, 0.2, 0.2],
                },
                {
                    "field": "TOTAL",
                    "priority": 0,
                    "page": 0,
                    "box": [0.1, 0.1, 0.2, 0.2],
                },
            ],
        }
    )
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    layout = InvoicePreprocessor(
        schema.field_to_entity, classifier_mode=ClassifierMode.GROUPED
    ).layout

    pages, matched = AssignWords(
        0.5, classifier_mode=ClassifierMode.GROUPED, layout=layout
    ).process(row)

    assert pages[0][0]["owners_by_head"][0] == 1
    assert matched == {1}


def test_public_field_owns_word_shared_with_auxiliary_field_in_another_head():
    schema = grouped_training_schema(
        InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    )
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    row = pd.Series(
        {
            "json_data": {"metadata": {"page_count": 1}},
            "text_with_boxes": [
                {"text": "Seller", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.2, 0.2]}
            ],
            "annotations": [
                {
                    "field": "ORDER_ID",
                    "optional": True,
                    "page": 0,
                    "box": [0.1, 0.1, 0.2, 0.2],
                },
                {
                    "field": "SELLER_NAME",
                    "optional": False,
                    "page": 0,
                    "box": [0.1, 0.1, 0.16, 0.2],
                },
            ],
        }
    )

    pages, matched = AssignWords(
        0.5, classifier_mode=ClassifierMode.GROUPED, layout=layout
    ).process(row)

    assert pages[0][0]["owners_by_head"] == {layout.head_for_entity("SELLER_NAME"): 1}
    assert matched == {1}


def test_independent_custom_auxiliary_path_keeps_shared_word(document_row):
    data = json.loads(document_row.json_data)
    annotation = {
        "source_values": ["Seller"],
        "pages": [0],
        "bbox": [[0.1, 0.1, 0.2, 0.2]],
    }
    data["invoice"] = {"seller_name": annotation}
    data["other_fields"] = {"customer_other_name": annotation}
    document_row.json_data = json.dumps(data)
    document_row.text_with_boxes = [
        {"text": "Seller", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.2, 0.2]}
    ]
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "other_fields.customer_other_name": "CUSTOMER_OTHER_NAME",
        }
    )
    pages = InvoicePreprocessor(
        schema.field_to_entity, classifier_mode=ClassifierMode.INDEPENDENT
    ).prepare_document(document_row)
    assert pages[0]["labels"] == [
        [schema.label2id["B-SELLER_NAME"]],
        [schema.label2id["B-CUSTOMER_OTHER_NAME"]],
    ]


def test_custom_mapping_defines_selected_fields_and_labels(document_row):
    preprocessor = InvoicePreprocessor({"invoice.seller_name": "VENDOR"})
    records = preprocessor.prepare_document(document_row)
    assert preprocessor.label2id == {"O": 0, "B-VENDOR": 1, "I-VENDOR": 2}
    assert records[0]["labels"] == [1, 2, 0]
    assert records[1]["labels"] == [0]


@pytest.mark.parametrize("min_coverage", [0, -0.1, 1.1])
def test_invalid_coverage_threshold_is_rejected(min_coverage):
    with pytest.raises(ValueError, match="min_coverage"):
        InvoicePreprocessor(FIELD_TO_ENTITY, min_coverage=min_coverage)


def test_explicit_label_ids_must_include_all_selected_entities():
    with pytest.raises(ValueError, match="label2id must include"):
        InvoicePreprocessor({"invoice.seller_name": "VENDOR"}, label2id={"O": 0})


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("missing", "annotation_without_assigned_words"),
        ("overlap", "superseded_by_nested_annotation"),
        ("annotation_page", "Invalid annotation page"),
        ("word_page", "Invalid OCR page"),
        ("lengths", "Annotation lengths differ"),
        ("box", "Invalid normalized coordinates"),
        ("nonfinite_box", "Invalid box"),
        ("empty", "no OCR words"),
    ],
)
def test_bad_documents_are_rejected_as_a_whole(document_row, failure, reason):
    bad = deepcopy(document_row)
    bad.document_id = "bad"
    data = json.loads(bad.json_data)
    annotation = data["invoice"]["seller_name"]
    if failure == "missing":
        annotation["bbox"] = [[0.7, 0.7, 0.9, 0.9]]
    elif failure == "overlap":
        data["invoice"]["client_name"] = deepcopy(annotation)
    elif failure == "annotation_page":
        annotation["pages"] = [2]
    elif failure == "word_page":
        bad.text_with_boxes[0]["page"] = 2
    elif failure == "lengths":
        annotation["pages"] = []
    elif failure == "box":
        bad.text_with_boxes[0]["bbox"] = [-1, 0, 0.5, 0.5]
    elif failure == "nonfinite_box":
        bad.text_with_boxes[0]["bbox"] = [0, 0, float("nan"), 0.5]
    else:
        data["invoice"] = {}
        bad.text_with_boxes = []
    bad.json_data = json.dumps(data)
    records, rejected = InvoicePreprocessor(FIELD_TO_ENTITY).run(
        pd.DataFrame([vars(document_row), vars(bad)])
    )
    assert {record["document_id"] for record in records} == {document_row.document_id}
    assert rejected["document_id"].tolist() == ["bad"]
    assert reason in rejected.iloc[0]["reason"]


def test_bio_restarts_after_background_and_page_boundary(document_row):
    row = SimpleNamespace(**vars(document_row))
    data = json.loads(row.json_data)
    data["invoice"]["seller_name"] = {
        "pages": [0, 1],
        "bbox": [[0.1, 0.1, 0.6, 0.2]] * 2,
    }
    row.json_data = json.dumps(data)
    row.text_with_boxes = [
        {"text": "A", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.2, 0.2]},
        {"text": "gap", "start": 2, "page": 0, "bbox": [0.7, 0.1, 0.9, 0.2]},
        {"text": "BB", "start": 6, "page": 0, "bbox": [0.3, 0.1, 0.5, 0.2]},
        {"text": "C", "start": 9, "page": 1, "bbox": [0.1, 0.1, 0.2, 0.2]},
    ]
    schema = InvoiceLabelSchema()
    records = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(row)
    assert [schema.id2label[index] for index in records[0]["labels"]] == [
        "B-SELLER_NAME",
        "O",
        "B-SELLER_NAME",
    ]
    assert schema.id2label[records[1]["labels"][0]] == "B-SELLER_NAME"


def test_nested_boxes_assign_name_and_address_without_rejecting(document_row):
    data = json.loads(document_row.json_data)
    data["invoice"]["seller_name"]["bbox"] = [[0.1, 0.1, 0.2, 0.2]]
    data["invoice"]["seller_address"] = {
        "pages": [0],
        "bbox": [[0.1, 0.1, 0.6, 0.2]],
    }
    document_row.json_data = json.dumps(data)
    original = deepcopy(vars(document_row))
    preprocessor = InvoicePreprocessor(FIELD_TO_ENTITY)
    records, rejected = preprocessor.run(pd.DataFrame([vars(document_row)]))
    assert rejected.empty
    labels = [
        preprocessor.label2id[label]
        for label in ("B-SELLER_NAME", "B-SELLER_ADDRESS", "O")
    ]
    assert records[0]["labels"] == labels
    assert vars(document_row) == original


@pytest.mark.parametrize(
    ("wide_coverage", "small_coverage", "expected_owner"),
    [(1.0, 1.0, 0), (0.83, 0.81, 1), (0.89, 0.81, 0)],
)
def test_assignment_ranks_coverage_then_area_then_annotation_id(
    wide_coverage, small_coverage, expected_owner
):
    row = pd.Series(
        {
            "json_data": {"metadata": {"page_count": 1}},
            "text_with_boxes": [
                {"text": "word", "start": 0, "page": 0, "bbox": [0, 0.1, 1, 0.2]},
            ],
            "annotations": [
                {"page": 0, "box": [0, 0.1, wide_coverage, 0.2]},
                {"page": 0, "box": [0, 0.1, small_coverage, 0.2]},
            ],
        }
    )
    pages, matched = AssignWords(0.5).process(row)
    assert pages[0][0]["owner"] == expected_owner
    assert matched == {expected_owner}


def test_unassigned_nested_annotation_is_reported_as_rejected(document_row):
    data = json.loads(document_row.json_data)
    data["invoice"]["seller_address"] = {
        "pages": [0],
        "bbox": [[0, 0, 0.7, 0.3]],
    }
    document_row.json_data = json.dumps(data)
    records, rejected = InvoicePreprocessor(FIELD_TO_ENTITY).run(
        pd.DataFrame([vars(document_row)])
    )
    assert records == []
    assert rejected.document_id.tolist() == [document_row.document_id]
    assert "superseded_by_nested_annotation: SELLER_ADDRESS" in rejected.iloc[0].reason


@pytest.mark.parametrize(
    "version,field,head",
    [
        (
            version,
            field,
            0 if field.endswith("_name") else 1 if field.endswith("_address") else 2,
        )
        for version, fields in (
            (2, AUXILIARY_GROUPED_FIELDS),
            (3, AUXILIARY_AMOUNT_FIELDS),
        )
        for field in fields
    ],
)
def test_grouped_auxiliary_fields_use_their_head_and_map_to_public_o(
    version, field, head
):
    schema = grouped_training_schema(InvoiceLabelSchema(FIELD_TO_ENTITY, version))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    entity = AUXILIARY_GROUPED_FIELDS[field]
    assert layout.head_for_field(field) == head
    assert field not in public_schema(schema, grouped=True).field_to_entity
    assert public_label_ids(schema, grouped=True)[schema.label2id[f"B-{entity}"]] == 0
    assert public_label_ids(schema, grouped=True)[schema.label2id[f"I-{entity}"]] == 0


def test_tax_footer_is_optional_and_on_boundary_head() -> None:
    from app.extraction.enums import ITEM_FIELD_TO_ENTITY
    from app.extraction.layoutlm.preprocess import CollectAnnotations

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    annotations = CollectAnnotations(
        schema.field_to_entity, schema.injected_auxiliary_fields or frozenset()
    ).process(
        pd.Series(
            {
                "json_data": {
                    "metadata": {"page_count": 1},
                    "subtotal": {"tax": {"pages": [0], "bbox": [[0, 0, 1, 1]]}},
                }
            }
        )
    )
    assert annotations[0]["optional"]
    assert annotations[0]["field"] == "TABLE_FOOTER_TAX"
    assert (
        "TABLE_FOOTER_TAX"
        in FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED).groups[2]
    )
    assert "subtotal.tax" not in public_schema(schema, grouped=True).field_to_entity
