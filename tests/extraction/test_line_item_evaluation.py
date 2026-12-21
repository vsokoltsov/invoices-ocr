"""Check one-to-one item matching without annotated row IDs in predictions."""

import pytest

from app.extraction.layoutlm.replay_audit import RowFailureAudit
from app.extraction.line_item_evaluation import LineItemRowEvaluator


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, 1.0),
        ({"amount_net": {"value": "4.00"}}, 1.0),
        ({"code": {"value": "SKU-1"}}, 1.0),
        ({"quantity": {"value": "2"}}, 0.0),
    ],
)
def test_empty_public_items_do_not_lower_row_score(fields, expected) -> None:
    reference = [{"fields": fields}]
    score = LineItemRowEvaluator().evaluate([], reference)
    assert score["bipartite_row_f1_2d"] == expected


def test_bipartite_rows_ignore_order_and_require_all_cells() -> None:
    predicted = [
        {
            "fields": {
                "description": "Beta",
                "quantity": "2",
                "unit_price": "4.00",
                "total_price": "8.00",
            }
        },
        {
            "fields": {
                "description": "Alpha",
                "quantity": "1",
                "unit_price": "3.00",
                "total_price": "3.00",
            }
        },
    ]
    reference = [
        {
            "line_item_id": "first",
            "fields": {
                key: {"value": value} for key, value in predicted[1]["fields"].items()
            },
        },
        {
            "line_item_id": "second",
            "fields": {
                key: {"value": value} for key, value in predicted[0]["fields"].items()
            },
        },
    ]
    score = LineItemRowEvaluator().evaluate(predicted, reference)
    assert score["bipartite_row_f1_2d"] == 1.0
    predicted[0]["fields"]["quantity"] = "4"
    assert (
        LineItemRowEvaluator().evaluate(predicted, reference)["bipartite_row_f1_2d"]
        == 0.5
    )


def test_spatial_cells_match_page_and_box() -> None:
    """Count only cells with matching field, page, and geometry."""
    cells = [
        {"label": "items.quantity", "page": 0, "bbox": [100, 100, 200, 200]},
        {"label": "items.quantity", "page": 1, "bbox": [100, 100, 200, 200]},
    ]
    reference = [
        {
            "fields": {
                "quantity": {
                    "value": "2",
                    "pages": [0],
                    "bbox": [[0.1, 0.1, 0.2, 0.2]],
                }
            }
        }
    ]
    assert LineItemRowEvaluator().spatial_f1(cells, reference) == 2 / 3


def test_spatial_cells_use_snapped_word_union() -> None:
    """Match OCR word geometry when an annotation box has wide padding."""
    cells = [{"label": "items.quantity", "page": 0, "bbox": [120, 120, 180, 180]}]
    reference = [
        {
            "fields": {
                "quantity": {"value": "2", "pages": [0], "bbox": [[0.1, 0.1, 0.2, 0.2]]}
            }
        }
    ]
    evaluator = LineItemRowEvaluator()
    assert evaluator.spatial_f1(cells, reference) == 0.0
    assert evaluator.spatial_f1(cells, reference, {0: [[120, 120, 180, 180]]}) == 1.0


def test_description_anls_uses_only_gold_description_rows() -> None:
    """Exclude numeric-only rows from the description mean."""
    predicted = [{"fields": {"description": "Widget"}}, {"fields": {"quantity": "2"}}]
    reference = [
        {"fields": {"description": {"value": "Widget"}}},
        {"fields": {"quantity": {"value": "2"}}},
    ]
    assert (
        LineItemRowEvaluator().evaluate(predicted, reference)[
            "item_description_mean_anls"
        ]
        == 1.0
    )
    assert (
        LineItemRowEvaluator().evaluate([], [{"fields": {"quantity": {"value": "2"}}}])[
            "item_description_mean_anls"
        ]
        is None
    )


def test_oracle_cells_use_each_source_value() -> None:
    """Keep distinct source text for each description box."""
    reference = {
        "items": [
            {
                "fields": {
                    "description": {
                        "value": "First\nSecond",
                        "source_values": ["First", "Second"],
                        "pages": [0, 0],
                        "bbox": [[0.1, 0.1, 0.2, 0.2], [0.1, 0.3, 0.2, 0.4]],
                    }
                }
            }
        ]
    }
    from app.extraction.layoutlm import line_items

    original = line_items.LineItemRowClusterer.cluster
    seen = []

    def capture(self, cells, *args, **kwargs):
        seen.extend(cell["text"] for cell in cells)
        return original(self, cells, *args, **kwargs)

    from pytest import MonkeyPatch

    with MonkeyPatch.context() as patch:
        patch.setattr(line_items.LineItemRowClusterer, "cluster", capture)
        LineItemRowEvaluator().error_decomposition([], [], reference)
    assert seen == ["First", "Second"]


def test_table_region_iou_and_cell_error_counts() -> None:
    """Keep box and row errors separate in the report."""
    reference = {
        "line_item_headers": {},
        "items": [
            {
                "line_item_id": "gold-only",
                "fields": {
                    "quantity": {
                        "value": "2",
                        "pages": [0],
                        "bbox": [[0.1, 0.1, 0.2, 0.2]],
                    }
                },
            }
        ],
    }
    evaluator = LineItemRowEvaluator()
    regions = [{"page": 0, "bbox": [100, 100, 200, 200]}]
    assert evaluator.region_iou(regions, reference) == 1.0
    errors = evaluator.error_decomposition([], [], reference)
    assert errors["missed_cells"] == 1
    assert errors["row_grouping_errors"] == 0


def test_row_grouping_error_requires_complete_cell_extraction() -> None:
    """Count a split row only when all gold cells are present."""
    reference = {
        "items": [
            {
                "fields": {
                    "description": {
                        "value": "Widget",
                        "pages": [0],
                        "bbox": [[0.1, 0.1, 0.2, 0.2]],
                    },
                    "quantity": {
                        "value": "2",
                        "pages": [0],
                        "bbox": [[0.5, 0.1, 0.6, 0.2]],
                    },
                }
            }
        ]
    }
    cells = [
        {"label": "items.description", "page": 0, "bbox": [100, 100, 200, 200]},
        {"label": "items.quantity", "page": 0, "bbox": [500, 100, 600, 200]},
    ]
    rows = [
        {"fields": {"description": "Widget"}},
        {"fields": {"quantity": "2"}},
    ]
    errors = LineItemRowEvaluator().error_decomposition(cells, rows, reference)
    assert errors["missed_cells"] == 0
    assert errors["row_grouping_errors"] == 1


def test_assignment_prefers_complete_row_over_crossed_partial_matches() -> None:
    """Keep an exact row when partial cross matches have the same cell total."""
    predicted = [
        {
            "fields": {
                "description": "Alpha",
                "quantity": "1",
                "unit_price": "10",
                "total_price": "10",
            }
        },
        {
            "fields": {
                "description": "Alpha",
                "quantity": "2",
                "unit_price": "10",
                "total_price": "10",
            }
        },
    ]
    reference = [
        {
            "fields": {
                "description": "Alpha",
                "quantity": "1",
                "unit_price": "20",
                "total_price": "20",
            }
        },
        {
            "fields": {
                "description": "Alpha",
                "quantity": "1",
                "unit_price": "10",
                "total_price": "10",
            }
        },
    ]
    assert LineItemRowEvaluator().evaluate(predicted, reference)["correct_rows"] == 1
    evaluator = LineItemRowEvaluator()
    audit = evaluator.assign(predicted, reference)
    pairs = RowFailureAudit.compare(predicted, reference)["pairs"]
    assert [
        (p["predicted_index"], p["reference_index"], p["complete"]) for p in pairs
    ] == [(0, 1, True), (1, 0, False)]
    assert all(
        all(pair[key] == scored[key] for key in scored)
        for pair, scored in zip(pairs, audit["pairs"], strict=True)
    )


def test_null_gold_field_rejects_extra_predicted_value() -> None:
    """Treat a prediction for a null gold cell as an extra cell."""
    predicted = [{"fields": {"description": "Alpha", "quantity": "2"}}]
    reference = [{"fields": {"description": "Alpha", "quantity": None}}]
    assert LineItemRowEvaluator().evaluate(predicted, reference)["correct_rows"] == 0


@pytest.mark.parametrize(
    ("actual", "target", "primary", "accounting"),
    [
        ("1,269.12-", "-1269.12", 0, 1),
        ("(1,269.12)", "+1,269.12", 1, 0),
        ("2.50", "2.5", 1, 1),
        ("15.550.25", "15.550.25", 0, 0),
    ],
)
def test_accounting_diagnostic_preserves_primary_score(
    actual: str, target: str, primary: int, accounting: int
) -> None:
    result = LineItemRowEvaluator().evaluate(
        [{"fields": {"total_price": actual}}],
        [{"fields": {"total_price": {"value": target}}}],
    )
    assert result["bipartite_row_f1_2d"] == result["correct_rows"] == primary
    assert (
        result["bipartite_row_f1_2d_accounting_v2"]
        == result["correct_rows_accounting_v2"]
        == accounting
    )
