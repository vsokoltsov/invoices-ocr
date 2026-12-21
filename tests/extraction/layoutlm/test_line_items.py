"""Check table geometry and row grouping from predicted cells."""

from copy import deepcopy
from dataclasses import replace

import pytest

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
    traced = LineItemRowClusterer(include_provenance=True).cluster(cells, [region])
    winners = traced[-1]["numeric_provenance"]
    assert [
        (cell["source_index"], cell["original_label"], cell["final_label"])
        for cell in winners
    ] == [
        (4, "items.total_price", "items.unit_price"),
        (5, "items.unit_price", "items.total_price"),
    ]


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


def test_description_right_of_quantity_attaches_to_row() -> None:
    """Retain descriptions when quantity is the leftmost numeric cell."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [100, 100, 120, 120],
        },
        {
            "page": 0,
            "label": "items.description",
            "text": "Widget",
            "bbox": [250, 100, 350, 120],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    assert (
        LineItemRowClusterer().cluster(cells, [region])[0]["fields"]["description"]
        == "Widget"
    )


def test_net_and_tax_evidence_suppresses_single_gross_candidate() -> None:
    """Drop a lone gross prediction when net or tax evidence explains it."""
    region = {
        "page": 0,
        "header_y": 0,
        "footer_y": 200,
        "columns": {"amount_net": [650, 760]},
    }
    cell = {
        "page": 0,
        "label": "items.total_price",
        "text": "12.00",
        "bbox": [700, 100, 740, 120],
        "confidence": 0.4,
    }
    anchor = {
        "page": 0,
        "entity": "ITEM_AMOUNT_NET",
        "bbox": [700, 100, 740, 120],
        "confidence": 0.9,
    }
    assert LineItemRowClusterer().cluster([cell], [region], [anchor]) == []
    tax_anchor = {
        "page": 0,
        "entity": "ITEM_TAX",
        "bbox": [700, 100, 740, 120],
        "confidence": 0.9,
    }
    assert LineItemRowClusterer().cluster([cell], [region], [tax_anchor]) == []
    tax_region = {
        "page": 0,
        "header_y": 0,
        "footer_y": 200,
        "columns": {"tax": [650, 760]},
    }
    assert LineItemRowClusterer().cluster([cell], [tax_region]) == []


def test_descriptions_keep_complementary_numeric_rows_separate() -> None:
    """Do not merge nearby numeric bands with distinct descriptions."""
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "1",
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
            "bbox": [600, 130, 640, 150],
        },
        {
            "page": 0,
            "label": "items.description",
            "text": "First",
            "bbox": [100, 100, 180, 120],
        },
        {
            "page": 0,
            "label": "items.description",
            "text": "Second",
            "bbox": [100, 130, 190, 150],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    rows = LineItemRowClusterer().cluster(cells, [region])
    assert [row["fields"]["description"] for row in rows] == ["First", "Second"]


def test_price_label_swaps_do_not_mutate_input_cells() -> None:
    """Keep decoded cell labels stable for later diagnostic scoring."""
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "5",
            "bbox": [400, 100, 430, 120],
        },
        {
            "page": 0,
            "label": "items.unit_price",
            "text": "10",
            "bbox": [700, 100, 740, 120],
        },
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [500, 100, 520, 120],
        },
    ]
    before = [dict(cell) for cell in cells]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    LineItemRowClusterer().cluster(cells, [region])
    assert cells == before


@pytest.mark.parametrize("o_bias", [(0.0, 0.0, 0.0), (-0.08, 0.24, -0.16)])
def test_item_inspection_exports_rows_and_region_without_row_ids(
    o_bias: tuple[float, ...],
) -> None:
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
    prediction, document_fields, metrics = DocumentJSONInspector(
        schema, decoder="grouped_bio_crf", o_bias=o_bias
    ).inspect(words, [{"document_id": "doc", "reference_json": reference}], epoch=1)
    assert prediction["prediction_contract"]["version"] == 3
    assert prediction["prediction_contract"].get("span_marginal_o_bias") == (
        (0.0, 0.24, 0.0) if o_bias[0] < 0 else None
    )
    assert prediction["prediction_contract"]["row_grouping"] == (
        "page-local geometric bands with single-anchor BIO description preservation"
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
    assert layout.groups[0] == ("ITEM_DESCRIPTION",)
    assert len(schema.entity_to_field) == 21
    assert {"ITEM_TAX", "ITEM_TAX_RATE"}.issubset(layout.groups[1])
    assert "ITEM_AMOUNT_NET" in layout.groups[1]
    assert "ITEM_HEADER_DESCRIPTION" in layout.groups[2]
    assert "ITEM_HEADER_TAX" in layout.groups[2]
    assert "TABLE_FOOTER_TOTAL" in layout.groups[2]
    assert "TABLE_FOOTER_TAX" in layout.groups[2]
    assert layout.party_head_indices == ()


def test_item_schema_versions_preserve_checkpoint_entity_orders() -> None:
    """Keep v1 and v2 entity counts while building the v4 schema."""
    from app.extraction.enums import (
        AUXILIARY_ITEM_DISTRACTOR_FIELDS,
        AUXILIARY_ITEM_NET_FIELDS,
        AUXILIARY_TABLE_BOUNDARY_FIELDS,
        ITEM_FIELD_TO_ENTITY,
        LEGACY_AUXILIARY_ITEM_TEXT_FIELDS,
    )
    from app.extraction.layoutlm.supervision import (
        grouped_training_schema,
        public_schema,
    )
    from app.extraction.schema import InvoiceLabelSchema

    v1 = InvoiceLabelSchema(
        ITEM_FIELD_TO_ENTITY
        | AUXILIARY_ITEM_NET_FIELDS
        | {
            key: value
            for key, value in AUXILIARY_TABLE_BOUNDARY_FIELDS.items()
            if key != "subtotal.tax"
        }
    )
    v2 = InvoiceLabelSchema(
        v1.field_to_entity
        | AUXILIARY_ITEM_DISTRACTOR_FIELDS
        | LEGACY_AUXILIARY_ITEM_TEXT_FIELDS
    )
    v4 = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    assert len(v1.entity_to_field) == 14
    assert len(v2.entity_to_field) == 22
    assert len(v4.entity_to_field) == 21
    assert "ITEM_CODE" in v2.entity_to_field
    assert "ITEM_UOM" in v2.entity_to_field
    assert v4.entity_to_field["ITEM_DESCRIPTION"] == "items.description"
    assert public_schema(v4, grouped=True).field_to_entity == ITEM_FIELD_TO_ENTITY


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
            "bbox": [600, 144, 640, 164],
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


def test_net_column_omission_is_opt_in_and_keeps_gross_header() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, top, 740, top + 20],
            "confidence": 0.99,
        }
        for top in (100, 150)
    ]
    region = {
        "page": 0,
        "header_y": 0,
        "footer_y": 300,
        "columns": {"amount_net": [690, 750]},
    }
    assert len(LineItemRowClusterer().cluster(cells, [region])) == 2
    rule = LineItemRowClusterer(omit_net_amount=True)
    assert rule.cluster(cells, [region]) == []
    assert len(rule.cluster(cells[:1], [region])) == 1
    region["columns"]["amount_gross"] = [800, 850]
    assert len(rule.cluster(cells, [region])) == 2


def test_description_geometry_keeps_distant_fragment_as_separate_row() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [100, 100, 120, 110],
        },
        {
            "page": 0,
            "label": "items.description",
            "text": "Right side",
            "bbox": [200, 140, 300, 150],
        },
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    assert len(LineItemRowClusterer().cluster(cells, [region])) == 1
    rows = LineItemRowClusterer(use_description_geometry=True).cluster(cells, [region])
    assert len(rows) == 2
    assert sum(row["fields"].get("description") == "Right side" for row in rows) == 1


def test_description_provenance_keeps_source_index_without_changing_fields() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.description",
            "text": "Widget",
            "bbox": [100, 100, 200, 120],
        }
    ]
    region = {"page": 0, "header_y": 0, "footer_y": 200, "columns": {}}
    baseline = LineItemRowClusterer().cluster(cells, [region])
    traced = LineItemRowClusterer(include_provenance=True).cluster(cells, [region])
    assert traced[0]["fields"] == baseline[0]["fields"]
    assert traced[0]["description_provenance"][0]["source_index"] == 0
    assert "description_provenance" not in baseline[0]


def test_net_omission_keeps_equal_values_when_gross_header_exists() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.unit_price",
            "text": "10",
            "bbox": [700, top, 740, top + 20],
            "confidence": 0.99,
        }
        for top in (100, 150)
    ]
    region = {
        "page": 0,
        "header_y": 0,
        "footer_y": 200,
        "columns": {"unit_price_net": [690, 750], "unit_price_gross": [400, 450]},
    }
    assert (
        len(LineItemRowClusterer(omit_net_unit_price=True).cluster(cells, [region]))
        == 2
    )
    region["columns"] = {}
    assert (
        len(LineItemRowClusterer(omit_net_unit_price=True).cluster(cells, [region]))
        == 2
    )


@pytest.mark.parametrize(
    ("last_top", "preserve", "expected"),
    [
        (150, True, ["First wrapped Last", None]),
        (170, True, ["First wrapped", "Last"]),
        (150, False, ["First wrapped", "Last"]),
    ],
)
def test_single_anchor_description_stays_on_top_row(
    last_top: int, preserve: bool, expected: list[str | None]
) -> None:
    words = [
        {"text": text, "bbox": [100, top, 180, top + 20]}
        for text, top in [("First", 100), ("wrapped", 125), ("Last", last_top)]
    ]
    cells = [
        {
            "page": 0,
            "label": "items.description",
            "text": "First wrapped Last",
            "bbox": [100, 100, 180, last_top + 20],
            "source_words": words,
        }
    ]
    cells.extend(
        {
            "page": 0,
            "label": "items.quantity",
            "text": str(index),
            "bbox": [500, top, 520, top + 20],
        }
        for index, top in enumerate((100, 190), 1)
    )
    region = {"page": 0, "header_y": 0, "footer_y": 240, "columns": {}}
    rows = LineItemRowClusterer(
        preserve_single_anchor_descriptions=preserve, include_provenance=True
    ).cluster(cells, [region])
    assert [row["fields"].get("description") for row in rows] == expected
    provenance = [
        fragment for row in rows for fragment in row["description_provenance"]
    ]
    assert len(
        {
            (fragment["source_index"], fragment["fragment_index"])
            for fragment in provenance
        }
    ) == len(provenance)


@pytest.mark.parametrize("difference", [0.0, 0.000000001])
def test_numeric_trace_uses_exact_score_and_stable_source_index(
    difference: float,
) -> None:
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": box,
            "confidence": confidence,
        }
        for box, confidence in (
            ([700, 100, 745, 120], 0.9),
            ([750, 100, 795, 120], 0.9 + difference),
            ([800, 100, 845, 120], 0.1),
        )
    ]
    original = deepcopy(cells)
    regions = TableRegionDetector().detect(cells, [])
    decoder = LineItemRowClusterer()
    ordinary = decoder.cluster(cells, regions)
    trace: list[dict] = []
    traced = replace(decoder, include_provenance=True).cluster(
        cells, regions, numeric_trace=trace
    )
    decisions = traced[0].pop("numeric_provenance")
    traced[0].pop("description_provenance")
    assert traced == ordinary
    assert trace[0]["candidates"] == decisions
    winner = int(bool(difference))
    assert [cell["source_index"] for cell in decisions] == [0, 1, 2]
    assert [cell["winning_index"] for cell in decisions] == [winner] * 3
    assert [cell["disposition"] for cell in decisions] == (
        ["competing", "winner", "invalid"]
        if difference
        else ["winner", "competing", "invalid"]
    )
    assert decisions[1]["score"] == 0.9 + difference
    assert cells == original


@pytest.mark.parametrize(
    ("header", "gross", "auxiliary_entity", "confidence", "omitted"),
    [
        (True, False, "ITEM_AMOUNT_NET", 0.5, True),
        (False, False, "ITEM_AMOUNT_NET", 0.5, False),
        (True, False, "", 0.5, False),
        (True, True, "ITEM_AMOUNT_NET", 0.5, False),
        (True, False, "ITEM_TAX", 0.5, False),
        (True, False, "ITEM_UNIT_PRICE_NET", 0.5, False),
        (True, False, "ITEM_AMOUNT_NET", 0.29, False),
    ],
)
def test_confirmed_net_amount_omits_only_the_joint_signal(
    header: bool, gross: bool, auxiliary_entity: str, confidence: float, omitted: bool
) -> None:
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 100, 750, 120],
            "confidence": 0.99,
        }
    ]
    anchors = []
    if header:
        anchors.append(
            {"page": 0, "entity": "ITEM_HEADER_AMOUNT_NET", "bbox": [700, 60, 750, 80]}
        )
    if gross:
        anchors.append(
            {
                "page": 0,
                "entity": "ITEM_HEADER_AMOUNT_GROSS",
                "bbox": [800, 60, 850, 80],
            }
        )
    if auxiliary_entity:
        anchors.append(
            {
                "page": 0,
                "entity": auxiliary_entity,
                "bbox": [700, 100, 750, 120],
                "confidence": confidence,
            }
        )
    original = deepcopy((cells, anchors))
    regions = TableRegionDetector().detect(cells, anchors)
    assert LineItemRowClusterer().cluster(cells, regions, anchors)[0]["fields"] == {
        "total_price": "10"
    }
    trace: list[dict] = []
    decoded = LineItemRowClusterer(
        include_provenance=True, omit_confirmed_net_amount=True
    )
    rows = decoded.cluster(cells, regions, anchors, numeric_trace=trace)
    assert trace[0]["row_index"] == (None if omitted else 0)
    decision = trace[0]["candidates"][0]
    assert decision["reason"] == ("confirmed_net_amount" if omitted else None)
    assert decision["winning_index"] == (None if omitted else 0)
    assert bool(rows) == (not omitted)
    assert (cells, anchors) == original


def test_confirmed_net_amount_limits_header_to_its_table() -> None:
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, y, 750, y + 20],
            "confidence": 0.99,
        }
        for y in (100, 250)
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_AMOUNT_NET", "bbox": [700, 60, 750, 80]},
        {"page": 0, "entity": "ITEM_HEADER_DESCRIPTION", "bbox": [100, 200, 200, 220]},
        *[
            {
                "page": 0,
                "entity": "ITEM_AMOUNT_NET",
                "bbox": cell["bbox"],
                "confidence": 0.5,
            }
            for cell in cells
        ],
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    rows = LineItemRowClusterer(omit_confirmed_net_amount=True).cluster(
        cells, regions, anchors
    )
    assert len(regions) == 2
    assert [(row["bbox"], row["fields"]) for row in rows] == [
        (cells[1]["bbox"], {"total_price": "10"})
    ]


@pytest.mark.parametrize(("second_header_y", "omitted"), [(65, True), (100, False)])
def test_confirmed_net_amount_uses_all_and_only_detected_header_words(
    second_header_y: int, omitted: bool
) -> None:
    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 150, 750, 170],
            "confidence": 0.99,
        }
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_DESCRIPTION", "bbox": [100, 60, 200, 80]},
        {
            "page": 0,
            "entity": "ITEM_HEADER_AMOUNT_NET",
            "bbox": [700, second_header_y, 750, second_header_y + 20],
        },
        {"page": 0, "entity": "ITEM_HEADER_AMOUNT_NET", "bbox": [600, 65, 650, 85]},
        {
            "page": 0,
            "entity": "ITEM_AMOUNT_NET",
            "bbox": [700, 150, 750, 170],
            "confidence": 0.5,
        },
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    assert len(regions) == 1
    assert regions[0]["columns"]["amount_net"] == [600, 650]
    rows = LineItemRowClusterer(omit_confirmed_net_amount=True).cluster(
        cells, regions, anchors
    )
    assert bool(rows) == (not omitted)


def test_confirmed_net_amount_ignores_lower_table_cell_inside_overlapping_bounds() -> (
    None
):
    cells = [
        {
            "page": 0,
            "label": "items.description",
            "text": "Crossing text",
            "bbox": [100, 90, 300, 260],
            "confidence": 0.99,
        },
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 210, 750, 230],
            "confidence": 0.99,
        },
    ]
    anchors = [
        {"page": 0, "entity": "ITEM_HEADER_AMOUNT_NET", "bbox": [700, 50, 750, 70]},
        {"page": 0, "entity": "ITEM_HEADER_DESCRIPTION", "bbox": [100, 180, 200, 200]},
        {
            "page": 0,
            "entity": "ITEM_AMOUNT_NET",
            "bbox": cells[1]["bbox"],
            "confidence": 0.5,
        },
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    assert len(regions) == 2
    assert regions[0]["footer_y"] == 260
    assert regions[1]["header_y"] == 180
    ordinary = LineItemRowClusterer().cluster(cells, regions, anchors)
    assert [row["fields"]["total_price"] for row in ordinary] == ["10", "10"]

    trial = LineItemRowClusterer(omit_confirmed_net_amount=True)
    assert trial.cluster(cells, regions, anchors) == ordinary

    for decoder in (LineItemRowClusterer(), trial):
        trace: list[dict] = []
        replace(decoder, include_provenance=True).cluster(
            cells, regions, anchors, numeric_trace=trace
        )
        for band in trace:
            (amount,) = band["candidates"]
            assert amount["source_index"] == 1
            assert amount["overlapping_net_or_tax"]["entity"] == "ITEM_AMOUNT_NET"
            assert not amount["aligned_net_header"]
            assert not amount["confirmed_net_amount"]
            assert amount["disposition"] == "winner"


@pytest.mark.parametrize("edge_overlap", [False, True])
@pytest.mark.parametrize(
    ("tax_confidence", "gross_confidence", "has_price"),
    [(0.0, 0.0, True), (0.55, 0.0, False), (0.55, 0.70, True)],
)
def test_cross_page_tax_and_net_footers_penalize_net_overlapping_price(
    tax_confidence: float, gross_confidence: float, has_price: bool, edge_overlap: bool
) -> None:
    from app.extraction.layoutlm.validation_replay import ValidationReplay

    cells = [
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 150, 750, 170],
            "confidence": 0.4 if edge_overlap else 0.55,
        },
    ]
    anchors = [
        {
            "page": 0,
            "entity": "ITEM_AMOUNT_NET",
            "bbox": [690, 150, 710, 170] if edge_overlap else cells[0]["bbox"],
            "confidence": 0.35,
        },
        {
            "page": 0,
            "entity": "ITEM_HEADER_AMOUNT_GROSS",
            "bbox": [700, 100, 750, 120],
            "confidence": gross_confidence,
        },
    ]
    footers = [
        {"page": 1, "entity": entity, "confidence": confidence}
        for entity, confidence in (
            ("TABLE_FOOTER_NET", 0.8),
            ("TABLE_FOOTER_TAX", tax_confidence),
        )
    ]
    regions = TableRegionDetector().detect(cells, anchors)
    rows = LineItemRowClusterer().cluster(
        cells, regions, anchors, document_footers=footers
    )
    assert any("total_price" in row["fields"] for row in rows) == has_price
    audit = ValidationReplay.price_audit(
        cells, anchors + footers, LineItemRowClusterer()
    )
    assert (audit[0]["reason"] != "low_score") == has_price
