import json

import pandas as pd
import pytest

from overlapping_gold_experiment import (
    IndependentFieldTargets,
    OverlappingGoldExperiment,
)


@pytest.fixture
def overlap_inputs():
    annotation = {
        "metadata": {"page_count": 2},
        "invoice": {
            "seller_name": {
                "value": "Acme",
                "pages": [0, 1],
                "bbox": [[0.1, 0.1, 0.3, 0.2], [0.1, 0.1, 0.3, 0.2]],
            },
            "seller_address": {
                "value": "Acme\nRoad\nCity",
                "pages": [0],
                "bbox": [[0.1, 0.1, 0.5, 0.6]],
            },
        },
    }
    records = [
        (0, 0, "Acme", [0.1, 0.1, 0.3, 0.2], "B-SELLER_NAME", 0),
        (0, 1, "Road", [0.1, 0.3, 0.4, 0.4], "B-SELLER_ADDRESS", 0),
        (0, 2, "City", [0.1, 0.5, 0.4, 0.6], "B-SELLER_ADDRESS", 1),
        (1, 0, "Acme", [0.1, 0.1, 0.3, 0.2], "B-SELLER_NAME", 2),
    ]
    source_words, report = [], []
    for index, (page, word_index, text, box, gold, window) in enumerate(records):
        source_words.append(
            {"text": text, "bbox": box, "page": page, "start": index * 10}
        )
        report.append(
            {
                "document_id": "doc",
                "page": page,
                "word_index": word_index,
                "window_index": window,
                "text": text,
                "bbox": [int(value * 1000) for value in box],
                "gold_label": gold,
                "predicted_label": "O",
                "confidence": 0.8,
                "epoch": 18,
            }
        )
    return pd.Series(
        {"document_id": "doc", "json_data": annotation, "text_with_boxes": source_words}
    ), pd.DataFrame(report)


def test_independent_targets_retain_nested_fields_and_original_page_window_boundaries(
    overlap_inputs,
):
    row, report = overlap_inputs
    targets, candidates = IndependentFieldTargets().assign(row, report)
    assert [
        word["regenerated_gold_label"] for word in targets
    ] == report.gold_label.tolist()
    assert [word["SELLER_ADDRESS"] for word in targets] == [
        "B-SELLER_ADDRESS",
        "I-SELLER_ADDRESS",
        "B-SELLER_ADDRESS",
        "O",
    ]
    assert [word["SELLER_NAME"] for word in targets] == [
        "B-SELLER_NAME",
        "O",
        "O",
        "B-SELLER_NAME",
    ]
    assert targets[0]["field_count"] == 2
    assert len(json.loads(targets[0]["annotation_memberships"])) == 2
    address = next(
        item for item in candidates if item["field"] == "invoice.seller_address"
    )
    assert address["text"] == "Acme Road City"


def test_membership_uses_original_float_boxes_before_report_rounding(overlap_inputs):
    row, report = overlap_inputs
    row.text_with_boxes[0]["bbox"] = [0.1001, 0.1, 0.2001, 0.2]
    report.at[0, "bbox"] = [100, 100, 200, 200]
    # Float coverage is 0.499. Using the rounded report box would give 0.5.
    row.json_data["invoice"]["seller_address"]["bbox"] = [[0.1, 0.1, 0.15, 0.6]]
    targets, _ = IndependentFieldTargets().assign(row, report)
    assert targets[0]["SELLER_NAME"] == "B-SELLER_NAME"
    assert targets[0]["SELLER_ADDRESS"] == "O"


def test_same_field_overlaps_keep_annotation_memberships_without_duplicate_field_targets(
    overlap_inputs,
):
    row, report = overlap_inputs
    address = row.json_data["invoice"]["seller_address"]
    address["pages"].append(0)
    address["bbox"].append(address["bbox"][0].copy())
    targets, _ = IndependentFieldTargets().assign(row, report)
    assert targets[0]["same_field_overlap"]
    assert len(json.loads(targets[0]["annotation_memberships"])) == 3
    assert targets[0]["field_count"] == 2


def test_experiment_writes_paired_metrics_and_preserves_input_files(
    overlap_inputs, tmp_path
):
    row, report = overlap_inputs
    source = tmp_path / "source.parquet"
    predictions = tmp_path / "word_predictions.csv"
    pd.DataFrame(
        [
            {
                "document_id": "doc",
                "json_data": json.dumps(row.json_data),
                "text_with_boxes": json.dumps(row.text_with_boxes),
            }
        ]
    ).to_parquet(source, index=False)
    report.assign(bbox=report.bbox.map(json.dumps)).to_csv(predictions, index=False)
    before_source, before_predictions = source.read_bytes(), predictions.read_bytes()
    output = tmp_path / "results"
    summary = OverlappingGoldExperiment(predictions, source, output).run()
    address = next(
        field
        for field in summary["fields"]
        if field["field"] == "invoice.seller_address"
    )
    assert summary["baseline_labels_reproduced"]
    assert summary["additional_field_memberships"] == 1
    assert address["baseline_whitespace_accuracy"] == 0
    assert address["overlapping_whitespace_accuracy"] == 1
    assert address["improved"] == 1
    assert address["regressed"] == 0
    result = json.loads((output / "overlapping/document_predictions.json").read_text())
    assert (
        result["documents"][0]["predicted_json"]["invoice"]["seller_address"]
        == "Acme Road\nCity"
    )
    assert result["documents"][0]["reference_json"] == row.json_data
    assert source.read_bytes() == before_source
    assert predictions.read_bytes() == before_predictions
    assert (output / "word_targets.csv").is_file()
    assert pd.read_csv(output / "regressions.csv").empty

    # Invalid saved gold targets must stop the experiment, not change its baseline.
    corrupted = report.copy()
    corrupted.loc[0, "gold_label"] = "O"
    corrupted.assign(bbox=corrupted.bbox.map(json.dumps)).to_csv(
        predictions, index=False
    )
    with pytest.raises(ValueError, match="exclusive labels differ"):
        OverlappingGoldExperiment(predictions, source, tmp_path / "invalid").run()
    assert not (tmp_path / "invalid/summary.json").exists()
