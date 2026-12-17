"""Check table geometry and row grouping from predicted cells."""

from app.extraction.layoutlm.line_items import LineItemRowClusterer, TableRegionDetector


def test_page_column_consistency_repairs_swapped_gross_labels() -> None:
    """Use other rows to identify reversed gross column labels."""
    cells = []
    for row, swapped in enumerate((False, False, True)):
        top = 100 + row * 50
        cells.extend(
            [
                {
                    "page": 0,
                    "label": "items.total_price" if swapped else "items.unit_price",
                    "text": "5",
                    "bbox": [400, top, 430, top + 20],
                    "confidence": 0.9,
                },
                {
                    "page": 0,
                    "label": "items.unit_price" if swapped else "items.total_price",
                    "text": "10",
                    "bbox": [700, top, 740, top + 20],
                    "confidence": 0.9,
                },
            ]
        )
    region = {"page": 0, "header_y": 0, "footer_y": 300, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert len(rows) == 3
    assert rows[-1]["fields"]["unit_price"] == "5"
    assert rows[-1]["fields"]["total_price"] == "10"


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
    prediction, document_fields, metrics = DocumentJSONInspector(schema).inspect(
        words, [{"document_id": "doc", "reference_json": reference}], epoch=1
    )
    assert metrics["bipartite_row_f1_2d"] == 1.0
    assert metrics["spatial_occurrence_f1"] == 1.0
    assert prediction["documents"][0]["rows"][0]["fields"]["description"] == "Widget"
    assert "line_item_id" not in str(prediction["documents"][0]["rows"])
    assert document_fields.loc[0, "document_id"] == "doc"
    assert document_fields.loc[0, "reference_rows"] == 1
    assert document_fields.loc[0, "predicted_rows"] == 1
    assert document_fields.loc[0, "correct_rows"] == 1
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
    assert layout.groups[0] == ("ITEM_DESCRIPTION", "ITEM_CODE", "ITEM_UOM")
    assert {"ITEM_TAX", "ITEM_TAX_RATE"}.issubset(layout.groups[1])
    assert "ITEM_AMOUNT_NET" in layout.groups[1]
    assert "ITEM_HEADER_DESCRIPTION" in layout.groups[2]
    assert "ITEM_HEADER_TAX" in layout.groups[2]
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


def test_second_header_keeps_both_tables() -> None:
    """Keep cells above a second table header on the same page."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "1",
            "bbox": [500, 140, 520, 160],
            "confidence": 0.9,
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 340, 520, 360],
            "confidence": 0.9,
        },
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_QUANTITY", "bbox": [500, 100, 550, 120]},
        {"page": 0, "entity": "ITEM_HEADER_QUANTITY", "bbox": [500, 300, 550, 320]},
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    assert len(regions) == 2
    assert [
        row["fields"]["quantity"]
        for row in LineItemRowClusterer().cluster(cells, regions)
    ] == ["1", "2"]


def test_complementary_numeric_subrow_merges() -> None:
    """Attach a nearby price line to the quantity and total row."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 100, 520, 120],
        },
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 100, 740, 120],
        },
        {
            "page": 0,
            "label": "items.unit_price",
            "text": "5",
            "bbox": [600, 145, 640, 165],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert len(rows) == 1
    assert rows[0]["fields"] == {
        "quantity": "2",
        "unit_price": "5",
        "total_price": "10",
    }


def test_stacked_identical_numeric_columns_form_separate_rows() -> None:
    """Keep adjacent items separate when both have the same numeric fields."""
    cells = [
        {
            "page": 0,
            "label": label,
            "text": str(row),
            "bbox": [left, top, left + 20, top + 20],
        }
        for row, top in enumerate((100, 130), start=1)
        for label, left in (
            ("items.quantity", 500),
            ("items.total_price", 700),
        )
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert [row["fields"]["quantity"] for row in rows] == ["1", "2"]


def test_skewed_numeric_chain_uses_nearest_column() -> None:
    """Keep one row when scan skew shifts cells across the page."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [200, 100, 220, 120],
        },
        {
            "page": 0,
            "label": "items.unit_price",
            "text": "5",
            "bbox": [500, 115, 530, 135],
        },
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [800, 130, 840, 150],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert len(rows) == 1
    assert rows[0]["fields"] == {
        "quantity": "2",
        "unit_price": "5",
        "total_price": "10",
    }


def test_three_description_lines_attach_to_frozen_row_anchors() -> None:
    """Split a decoded description across two numeric rows."""
    words = [
        {"text": "First", "bbox": [100, 100, 150, 120]},
        {"text": "wrapped", "bbox": [100, 125, 180, 145]},
        {"text": "Second", "bbox": [100, 170, 170, 190]},
    ]
    cells = [
        {
            "page": 0,
            "label": "items.description",
            "text": "First wrapped Second",
            "bbox": [100, 100, 180, 190],
            "source_words": words,
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "1",
            "bbox": [500, 100, 520, 120],
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 170, 520, 190],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 220, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert [row["fields"].get("description") for row in rows] == [
        "First wrapped",
        "Second",
    ]


def test_high_confidence_cell_survives_partial_footer() -> None:
    """Retain a strong cell below a footer estimate in the same table."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "1",
            "bbox": [500, 140, 520, 160],
            "confidence": 0.9,
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 270, 520, 290],
            "confidence": 0.9,
        },
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_QUANTITY", "bbox": [500, 100, 550, 120]},
        {
            "page": 0,
            "entity": "TABLE_FOOTER_TOTAL",
            "bbox": [700, 240, 760, 260],
            "confidence": 0.8,
        },
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    rows = LineItemRowClusterer().cluster(cells, regions)
    assert regions[0]["footer_y"] >= 290
    assert [row["fields"]["quantity"] for row in rows] == ["1", "2"]


def test_low_confidence_footer_does_not_cut_off_cells() -> None:
    """Keep cells below an uncertain footer prediction."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 180, 520, 200],
            "confidence": 0.9,
        }
    ]
    anchors = [
        {
            "page": 0,
            "entity": "TABLE_FOOTER_TOTAL",
            "bbox": [700, 150, 760, 170],
            "confidence": 0.4,
        }
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    assert (
        LineItemRowClusterer().cluster(cells, regions)[0]["fields"]["quantity"] == "2"
    )
