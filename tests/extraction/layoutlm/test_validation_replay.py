"""Check that replay rejects changed baseline rows."""

import hashlib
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
    document["rows"] = [{"fields": {"description": "wrong"}}]
    with pytest.raises(ValueError, match="Baseline rows differ"):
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
