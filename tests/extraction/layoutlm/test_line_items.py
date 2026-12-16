"""Check table geometry and row grouping from predicted cells."""

from app.extraction.layoutlm.line_items import LineItemRowClusterer, TableRegionDetector


def test_table_region_and_rows_use_predicted_header_footer() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.description",
            "text": "Widget",
            "bbox": [100, 160, 300, 180],
            "confidence": 0.9,
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 160, 520, 180],
            "confidence": 0.9,
        },
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10.00",
            "bbox": [700, 160, 760, 180],
            "confidence": 0.9,
        },
        {
            "page": 0,
            "label": "items.description",
            "text": "Stray",
            "bbox": [100, 400, 200, 420],
            "confidence": 0.1,
        },
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_DESCRIPTION", "bbox": [100, 110, 280, 130]},
        {"page": 0, "entity": "TABLE_FOOTER_TOTAL", "bbox": [700, 260, 760, 280]},
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    rows = LineItemRowClusterer().cluster(cells, regions, anchors)
    assert len(regions) == 1
    assert regions[0]["bbox"] == [100, 110, 760, 260]
    assert [row["fields"] for row in rows] == [
        {"description": "Widget", "quantity": "2", "total_price": "10.00"}
    ]


def test_item_inspection_exports_rows_and_region_without_row_ids() -> None:
    """Use predicted words for rows and keep row IDs in reference metadata only."""
    import pandas as pd

    from app.extraction.enums import ITEM_FIELD_TO_ENTITY
    from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
    from app.extraction.layoutlm.supervision import grouped_training_schema
    from app.extraction.schema import InvoiceLabelSchema

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    fields = [
        ("ITEM_DESCRIPTION", "Widget", [100, 160, 300, 180]),
        ("ITEM_QUANTITY", "2", [500, 160, 520, 180]),
        ("ITEM_UNIT_PRICE_GROSS", "4.00", [600, 160, 650, 180]),
        ("ITEM_AMOUNT_GROSS", "8.00", [700, 160, 760, 180]),
    ]
    words = pd.DataFrame(
        [
            {
                "document_id": "doc",
                "page": 0,
                "word_index": index,
                "text": text,
                "bbox": box,
                "predicted_label": f"B-{entity}",
                "confidence": 0.9,
                "head": 0 if index == 0 else 1,
                "item_header_description": 0.8 if index == 0 else 0.0,
            }
            for index, (entity, text, box) in enumerate(fields)
        ]
    )
    reference = {
        "items": [
            {
                "line_item_id": "private-id",
                "fields": {
                    key: {
                        "value": text,
                        "pages": [0],
                        "bbox": [[value / 1000 for value in box]],
                    }
                    for key, text, box in (
                        ("description", "Widget", [100, 160, 300, 180]),
                        ("quantity", "2", [500, 160, 520, 180]),
                        ("unit_price", "4.00", [600, 160, 650, 180]),
                        ("total_price", "8.00", [700, 160, 760, 180]),
                    )
                },
            }
        ],
        "line_item_headers": {},
    }
    prediction, _, metrics = DocumentJSONInspector(schema).inspect(
        words, [{"document_id": "doc", "reference_json": reference}], epoch=1
    )
    assert metrics["bipartite_row_f1_2d"] == 1.0
    assert metrics["spatial_occurrence_f1"] == 1.0
    assert prediction["documents"][0]["rows"][0]["fields"]["description"] == "Widget"
    assert "line_item_id" not in str(prediction["documents"][0]["rows"])
    _, _, filtered = DocumentJSONInspector(
        schema, min_selection_confidence=0.95
    ).inspect(words, [{"document_id": "doc", "reference_json": reference}], epoch=1)
    assert filtered["bipartite_row_f1_2d"] == 0.0


def test_item_grouped_heads_keep_boundary_labels_separate() -> None:
    """Keep table anchors on a separate head from public item cells."""
    from app.extraction.enums import ITEM_FIELD_TO_ENTITY
    from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
    from app.extraction.layoutlm.supervision import grouped_training_schema
    from app.extraction.schema import InvoiceLabelSchema

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    assert len(layout.groups) == 3
    assert layout.groups[0] == ("ITEM_DESCRIPTION",)
    assert "ITEM_AMOUNT_NET" in layout.groups[1]
    assert "ITEM_HEADER_DESCRIPTION" in layout.groups[2]
    assert "TABLE_FOOTER_TOTAL" in layout.groups[2]
    assert layout.party_head_indices == ()


def test_header_only_page_has_region_without_rows() -> None:
    """Keep a table header page when its cells continue on another page."""
    anchors = [
        {
            "page": 0,
            "entity": "ITEM_HEADER_DESCRIPTION",
            "bbox": [100, 100, 300, 120],
        }
    ]
    regions = TableRegionDetector().detect([], anchors)
    assert regions[0]["bbox"] == [100, 100, 300, 120]
    assert LineItemRowClusterer().cluster([], regions) == []
