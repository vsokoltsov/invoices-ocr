"""Check that replay rejects changed baseline rows."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from app.extraction.layoutlm.line_items import LineItemRowClusterer
from app.extraction.layoutlm.reports import EpochReports
from app.extraction.layoutlm.validation_replay import (
    ValidationReplay,
    ValidationReplayCommand,
)


def test_replay_checks_baseline_and_ignores_references_in_prediction() -> None:
    replay = ValidationReplay()
    document = {
        "document_id": "one",
        "entities": [],
        "auxiliary_spans": [],
        "rows": [],
        "reference_json": {"items": []},
    }
    result = replay.compare([document], LineItemRowClusterer())
    assert result["bootstrap_95"] == [0.0, 0.0]
    assert result["selection_status"] == "rejected"
    assert result["documents"][0]["strict_bio_status"] == "verified_unchanged_cells"
    assert result["documents"][0]["spatial_status"] == "verified_equal"
    document["rows"] = [{"fields": {"description": "wrong"}}]
    with pytest.raises(ValueError, match="Source rows differ"):
        replay.compare([document], LineItemRowClusterer())


def test_manifest_hash_is_required_before_loading_export(tmp_path: Path) -> None:
    manifest = tmp_path / "split.csv"
    manifest.write_text("document_id,split,accepted\n")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        ValidationReplayCommand().load(tmp_path / "missing.jsonl", manifest)


def test_value_recall_limits_duplicate_credit() -> None:
    rows = [{"fields": {"total_price": "10.00"}}]
    reference = [{"fields": {"total_price": {"value": "10,00"}}}] * 2
    result = ValidationReplay.value_recall(rows, reference, "total_price")
    assert result["correct"] == 1
    assert result["support"] == 2
    assert result["nonempty_support"] == 2
    assert result["unparseable_count"] == 0


def test_value_recall_reports_empty_and_unparseable_references() -> None:
    result = ValidationReplay.value_recall(
        [],
        [
            {"fields": {"total_price": "bad"}},
            {"fields": {"total_price": ""}},
            {"fields": {"total_price": "2.00"}},
        ],
        "total_price",
    )
    assert result["support"] == 1
    assert result["nonempty_support"] == 2
    assert result["unparseable_count"] == 1


@pytest.mark.parametrize("epochs", [(1, 10), (1, 9)])
def test_loader_uses_epoch_added_by_exporter(
    tmp_path: Path, epochs: tuple[int, int]
) -> None:
    manifest = tmp_path / "split.csv"
    manifest.write_text(
        "document_id,split,accepted\n"
        + "".join(f"{index},val,True\n" for index in range(450))
    )
    command = ValidationReplayCommand(
        split_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    documents = [
        {
            "document_id": str(index),
            "table_regions": [],
            "rows": [],
            "entities": [],
            "auxiliary_spans": [],
            "reference_json": {"items": []},
            "row_metrics": {},
        }
        for index in range(450)
    ]
    for epoch in epochs:
        EpochReports(tmp_path, epoch).jsonl("document_predictions.jsonl", documents)
    export = tmp_path / "document_predictions.jsonl"
    if 10 in epochs:
        loaded = command.load(export, manifest)
        assert len(loaded) == 450
        assert all(record["epoch"] == 10 for record in loaded)
    else:
        with pytest.raises(ValueError, match="450 accepted validation IDs"):
            command.load(export, manifest)


@pytest.fixture
def wrapped_document() -> dict:
    """Build cells whose saved split and preserved rows differ."""
    replay = ValidationReplay()
    cells: list[dict] = [
        {
            "page": 0,
            "label": "items.description",
            "text": "First wrapped Last",
            "bbox": [100, 100, 180, 170],
            "source_words": [
                {"text": text, "bbox": [100, top, 180, top + 20]}
                for text, top in [("First", 100), ("wrapped", 125), ("Last", 150)]
            ],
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
    candidate = replay.predict(cells, [], LineItemRowClusterer())
    reference = [
        {
            "fields": {
                key: {
                    "value": value,
                    "pages": [0],
                    "bbox": [
                        [
                            n / 1000
                            for n in next(
                                cell["bbox"]
                                for cell in cells
                                if cell["label"] == f"items.{key}"
                                and cell["text"] == value
                            )
                        ]
                    ],
                }
                for key, value in row["fields"].items()
            }
        }
        for row in candidate
    ]
    document = {
        "document_id": "one",
        "entities": cells,
        "auxiliary_spans": [],
        "rows": replay.predict(
            cells, [], LineItemRowClusterer(preserve_single_anchor_descriptions=False)
        ),
        "reference_json": {"items": reference},
    }
    return document


def test_replay_approves_preserved_description(wrapped_document: dict) -> None:
    document = wrapped_document
    replay = ValidationReplay()
    result = replay.compare([document], LineItemRowClusterer())
    assert all(result["guardrails"].values())
    assert result["selection_status"] == "approved"
    assert result["documents"][0]["strict_bio_status"] == "verified_unchanged_cells"
    assert result["documents"][0]["spatial_status"] == "verified_equal"

    document["reference_json"]["items"] = []
    assert (
        replay.compare([document], LineItemRowClusterer())["documents"][0]["rows"]
        == result["documents"][0]["rows"]
    )


@pytest.mark.parametrize(
    ("version", "control", "status"),
    [(2, "split", "approved"), (3, "split", "approved"), (3, "saved", "rejected")],
)
def test_command_verifies_source_before_comparing_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapped_document: dict,
    version: int,
    control: str,
    status: str,
) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("document_id,split,accepted\none,val,True\n")
    export = tmp_path / "records.jsonl"
    output = tmp_path / "result.json"
    contract = tmp_path / "prediction_contract.json"
    grouping = "page-local geometric bands"
    if version == 3:
        grouping += " with single-anchor BIO description preservation"
        wrapped_document["rows"] = ValidationReplay().predict(
            wrapped_document["entities"], [], LineItemRowClusterer()
        )
    contract.write_text(
        json.dumps({"mode": "line_items", "version": version, "row_grouping": grouping})
    )
    wrapped_document["epoch"] = 10
    export.write_text(json.dumps(wrapped_document))
    command = ValidationReplayCommand(
        split_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        cohort_size=1,
        description_documents=1,
    )
    reference = wrapped_document["reference_json"]["items"]
    from app.extraction.line_item_evaluation import LineItemRowEvaluator

    metrics = LineItemRowEvaluator().evaluate(wrapped_document["rows"], reference)
    monkeypatch.setitem(
        command.expected_by_version,
        version,
        {
            **metrics,
            "mean_f1": metrics["bipartite_row_f1_2d"],
            "description": metrics["item_description_mean_anls"],
            "unit_price": (0, 0),
            "total_price": (0, 0),
        },
    )
    monkeypatch.setitem(
        command.export_hashes, version, hashlib.sha256(export.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        command,
        "reference_counts",
        {"quantity": (2, 0), "unit_price": (0, 0), "total_price": (0, 0)},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--manifest",
            str(manifest),
            "--export",
            str(export),
            "--output",
            str(output),
            "--control",
            control,
            "--preserve-single-anchor-descriptions",
        ],
    )
    command.run()
    assert json.loads(output.read_text())["selection_status"] == status
    with pytest.raises(FileExistsError):
        command.run()
    wrapped_document["document_id"] = "test"
    export.write_text(json.dumps(wrapped_document))
    with pytest.raises(ValueError, match="accepted validation IDs"):
        command.run()


def test_price_recall_can_reject_a_row_gain(wrapped_document: dict) -> None:
    cells = [
        {
            "page": 0,
            "label": "items.unit_price",
            "text": "10",
            "bbox": [100, 100, 150, 120],
            "confidence": 0.6,
        }
    ]
    replay = ValidationReplay()
    rows = replay.predict(cells, [], LineItemRowClusterer())
    price = {
        "document_id": "price",
        "entities": cells,
        "auxiliary_spans": [],
        "rows": rows,
        "reference_json": {"items": [{"fields": {"unit_price": "10"}}]},
    }
    documents = [dict(wrapped_document, document_id=str(index)) for index in range(20)]
    result = replay.compare(
        [*documents, price], LineItemRowClusterer(min_numeric_score=0.99)
    )
    assert result["guardrails"]["row_gain"]
    assert not result["guardrails"]["unit_price"]
    assert result["selection_status"] == "rejected"
