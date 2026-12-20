"""Check audit evidence limits and frozen cohort comparisons."""

import pytest

from app.extraction.layoutlm.replay_audit import ReplayAudit, RowFailureAudit


def test_cohort_reports_split_conflicts_without_claiming_gap() -> None:
    result = ReplayAudit.cohort(
        [{"document_id": "one", "accepted": True, "split": "val"}],
        [{"document_id": "one", "accepted": True, "split": "test"}],
    )
    assert result["split_conflicts"] == ["one"]
    assert not result["eligible_for_gap_claim"]


def test_extraction_does_not_infer_missing_probabilities() -> None:
    result = ReplayAudit.extraction(
        [
            {"target_label": "gross"},
            {"target_label": "gross", "probabilities": {"O": 0.8, "gross": 0.2}},
        ]
    )
    assert [row["classification"] for row in result] == [
        "full_head_probabilities_unavailable",
        "public_O",
    ]


def test_cohort_checks_fields_and_common_support() -> None:
    records = [
        {
            "document_id": "one",
            "accepted": True,
            "split": "val",
            "support": {"amount": 2},
        }
    ]
    assert ReplayAudit.cohort(
        records, records, {"amount": "gross"}, {"amount": "gross"}
    )["eligible_for_gap_claim"]
    assert not ReplayAudit.cohort(
        records, records, {"amount": "net"}, {"amount": "gross"}
    )["eligible_for_gap_claim"]


def test_ocr_audit_keeps_character_and_decimal_differences_separate() -> None:
    result = ReplayAudit.extraction([{"ocr_text": "10,00", "reference_text": "10.00"}])[
        0
    ]
    assert result["ocr_detail"]["decimal_equal"]
    assert result["ocr_detail"]["character_edits"]
    assert not result["ocr_detail"]["reading_order_available"]


def test_row_audit_reports_extra_missing_and_unpaired_fields() -> None:
    rows = [{"fields": {"description": "Widget", "unit_price": "10"}}]
    reference = [
        {"fields": {"description": "Widget", "total_price": "10"}},
        {"fields": {"description": "Other"}},
    ]
    result = RowFailureAudit.compare(rows, reference)
    assert result["pairs"][0]["extra_fields"] == ["unit_price"]
    assert result["pairs"][0]["missing_fields"] == ["total_price"]
    assert result["unpaired_references"] == [1]

    assert RowFailureAudit.summary([result]) == {
        "outcomes": {"mixed": 1, "unassigned": 1},
        "extra_fields": {},
    }


def test_numeric_decisions_join_each_winner_to_its_assignment() -> None:
    rows = [
        {"fields": {"description": name, "total_price": "10"}}
        for name in ("Widget", "Pulley", "Bracket", "Washer", "Spacer")
    ]
    reference = [
        {"fields": {"description": "Widget", "total_price": "10"}},
        {"fields": {"description": "Pulley"}},
        {"fields": {"description": "Bracket", "total_price": "20"}},
        {"fields": {"description": "Washer", "total_price": "10", "quantity": "3"}},
    ]
    audit = RowFailureAudit.compare(rows, reference)
    bands: list[dict] = [
        {
            "row_index": index,
            "candidates": [
                {
                    "source_index": index,
                    "winning_index": index,
                    "original_label": "items.total_price"
                    if index
                    else "items.unit_price",
                    "final_label": "items.total_price",
                    "text": "10",
                    "disposition": "winner",
                    "overlapping_net_or_tax": {"confidence": 0.5}
                    if index < 2
                    else None,
                    "aligned_net_header": index != 1,
                    "confirmed_net_amount": False,
                }
            ],
        }
        for index in range(len(rows))
    ]
    result = RowFailureAudit.numeric_decisions(rows, bands, audit)
    outcomes = result["selections"]["total_price"]
    assert {outcome: counts["selected"] for outcome, counts in outcomes.items()} == {
        "complete": 1,
        "extra_only": 1,
        "wrong": 1,
        "other": 1,
        "unassigned": 1,
    }
    assert outcomes["complete"]["intersection"] == 1
    assert outcomes["extra_only"]["overlapping_net_or_tax"] == 1
    assert outcomes["extra_only"]["intersection"] == 0
    assert outcomes["wrong"]["aligned_net_header"] == 1
    assert outcomes["wrong"]["intersection"] == 0
    assert result["decisions"]["total_price"] == {"winner": 5, "swapped": 1}

    with pytest.raises(ValueError, match="missing emitted rows or winners"):
        RowFailureAudit.numeric_decisions(rows, bands[:-1], audit)
    bands[0]["row_index"] = None
    with pytest.raises(ValueError, match="Unexpected numeric winner"):
        RowFailureAudit.numeric_decisions(rows, bands, audit)
