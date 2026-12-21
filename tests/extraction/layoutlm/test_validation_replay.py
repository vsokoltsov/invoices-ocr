"""Check that replay rejects changed baseline rows."""

import hashlib
import json
import sys
from copy import deepcopy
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
    ("version", "control", "trial", "status"),
    [
        (2, "split", False, "approved"),
        (3, "split", False, "approved"),
        (2, "saved", False, "approved"),
        (3, "saved", False, "rejected"),
        (2, "preserve", False, "rejected"),
        (3, "preserve", False, "rejected"),
        (2, "preserve", True, "rejected"),
        (3, "preserve", True, "rejected"),
    ],
)
def test_command_verifies_source_before_comparing_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrapped_document: dict,
    version: int,
    control: str,
    trial: bool,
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
            *(["--omit-confirmed-net-amount"] if trial else []),
        ],
    )
    command.run()
    result = json.loads(output.read_text())
    assert result["selection_status"] == status
    assert result["control"] == control
    assert result["source_policy"]["preserve_single_anchor_descriptions"] == (
        version == 3
    )
    assert result["control_policy"]["preserve_single_anchor_descriptions"] == (
        control == "preserve" or (control == "saved" and version == 3)
    )
    if trial:
        assert result["guardrails"]["quantity"]
        assert "no_op" in result["rejection_reasons"]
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


@pytest.mark.parametrize(
    ("control", "preserve", "conflict", "error"),
    [
        ("saved", True, "", "requires --control preserve"),
        ("split", True, "", "requires --control preserve"),
        ("preserve", False, "", "requires --control preserve"),
        ("preserve", True, "--omit-net-amount", "cannot be combined"),
        ("preserve", True, "--omit-net-unit-price", "cannot be combined"),
        ("preserve", True, "--description-geometry", "cannot be combined"),
    ],
)
def test_confirmed_net_trial_rejects_conflicting_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    control: str,
    preserve: bool,
    conflict: str,
    error: str,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--manifest",
            "manifest",
            "--export",
            "export",
            "--output",
            "report",
            "--omit-confirmed-net-amount",
            "--control",
            control,
            *(["--preserve-single-anchor-descriptions"] if preserve else []),
            *([conflict] if conflict else []),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        ValidationReplayCommand().run()
    assert exc_info.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("price_guard_fails", [False, True])
def test_confirmed_net_trial_checks_gain_and_companion_guards(
    price_guard_fails: bool,
) -> None:
    replay = ValidationReplay()
    preserved = LineItemRowClusterer()
    candidate = LineItemRowClusterer(omit_confirmed_net_amount=True)
    cells = [
        {
            "page": 0,
            "label": "items.quantity",
            "text": "2",
            "bbox": [460, 100, 500, 120],
        },
        {
            "page": 0,
            "label": "items.total_price",
            "text": "10",
            "bbox": [700, 100, 750, 120],
            "confidence": 0.99,
        },
    ]
    anchors = [
        {
            "page": 0,
            "entity": "ITEM_HEADER_AMOUNT_NET",
            "bbox": [700, 60, 750, 80],
            "confidence": 0.5,
        },
        {
            "page": 0,
            "entity": "ITEM_AMOUNT_NET",
            "bbox": [700, 100, 750, 120],
            "confidence": 0.5,
        },
    ]
    documents: list[dict] = [
        {
            "document_id": str(index),
            "entities": cells,
            "auxiliary_spans": anchors,
            "rows": replay.predict(cells, anchors, preserved),
            "reference_json": {"items": [{"fields": {"quantity": "2"}}]},
        }
        for index in range(20)
    ]
    if price_guard_fails:
        documents[-1]["reference_json"]["items"][0]["fields"]["total_price"] = "10"
    original = deepcopy(documents)
    result = replay.compare(
        documents, candidate, source_policy=preserved, control_policy=preserved
    )
    assert result["selection_status"] == (
        "rejected" if price_guard_fails else "approved"
    )
    assert result["guardrails"]["row_gain"]
    assert result["guardrails"]["quantity"]
    assert result["guardrails"]["total_price"] == (not price_guard_fails)
    assert result["changed_documents"] == [doc["document_id"] for doc in documents]
    assert result["complete_matches_gained"] == 20 - int(price_guard_fails)
    assert result["complete_matches_lost"] == int(price_guard_fails)
    assert result["control_numeric_decision_summary"]["selections"]["total_price"][
        "extra_only"
    ]["intersection"] == 20 - int(price_guard_fails)
    assert result["numeric_decision_summary"]["decisions"]["total_price"] == {
        "omitted": 20
    }
    assert documents == original

    documents[0]["reference_json"]["items"] = []
    after_reference_change = replay.compare(
        documents[:1], candidate, source_policy=preserved, control_policy=preserved
    )["documents"][0]
    assert after_reference_change["rows"] == result["documents"][0]["rows"]
    assert (
        after_reference_change["numeric_decisions"]["bands"]
        == result["documents"][0]["numeric_decisions"]["bands"]
    )


def test_joint_exposure_includes_matched_amount_on_extra_only_row() -> None:
    replay = ValidationReplay()
    preserved = LineItemRowClusterer()
    candidate = LineItemRowClusterer(omit_confirmed_net_amount=True)
    cells = [
        {
            "page": 0,
            "label": f"items.{field}",
            "text": value,
            "bbox": [left, 100, left + 50, 120],
            "confidence": 0.99,
        }
        for field, value, left in (
            ("description", "Widget", 100),
            ("quantity", "2", 460),
            ("total_price", "10", 700),
        )
    ]
    anchors = [
        {
            "page": 0,
            "entity": "ITEM_HEADER_AMOUNT_NET",
            "bbox": [700, 60, 750, 80],
            "confidence": 0.5,
        },
        {
            "page": 0,
            "entity": "ITEM_AMOUNT_NET",
            "bbox": cells[-1]["bbox"],
            "confidence": 0.5,
        },
    ]
    document = {
        "document_id": "extra-quantity",
        "entities": cells,
        "auxiliary_spans": anchors,
        "rows": replay.predict(cells, anchors, preserved),
        "reference_json": {
            "items": [{"fields": {"description": "Widget", "total_price": "10"}}]
        },
    }

    result = replay.compare(
        [document], candidate, source_policy=preserved, control_policy=preserved
    )
    control = result["control_numeric_decision_summary"]
    trial = result["numeric_decision_summary"]
    assert control["selections"]["total_price"]["other"]["confirmed_net_amount"] == 1
    assert control["selections"]["quantity"]["extra_only"]["selected"] == 1
    assert control["joint_exposure_by_row_outcome"] == {"extra_only": 1}
    assert trial["joint_exposure_by_row_outcome"] == {"mixed": 1}
    assert trial["decisions"]["total_price"] == {"omitted": 1}
    record = result["documents"][0]
    assert record["control_numeric_decisions"]["joint_exposure_by_row_outcome"] == {
        "extra_only": 1
    }
    assert record["numeric_decisions"]["joint_exposure_by_row_outcome"] == {"mixed": 1}


def test_fresh_validation_replays_only_the_downloaded_cohort(
    tmp_path: Path, wrapped_document: dict
) -> None:
    from app.pipelines.layoutlm.items_v6 import ItemsV6Validation

    validation = ItemsV6Validation(
        tmp_path / "raw.parquet", tmp_path / "manifest.csv", tmp_path
    )
    wrapped_document["epoch"] = 8
    wrapped_document["rows"] = ValidationReplay().predict(
        wrapped_document["entities"], [], LineItemRowClusterer()
    )
    export = tmp_path / "document_predictions.jsonl"
    export.write_text(json.dumps(wrapped_document))
    with pytest.raises(ValueError, match="validation cohort or epoch"):
        validation.compare({"other"}, 8, 0.4)
    validation.compare({"one"}, 8, 0.4)
    control = json.loads((tmp_path / "preserve.json").read_text())
    trial = json.loads((tmp_path / "trial.json").read_text())
    assert control["selection_status"] == "approved"
    assert control["candidate_summary"] == trial["control_summary"]
    assert trial["source"] == "fresh_validation"
    assert trial["min_selection_confidence"] == 0.4
    assert "no_op" in trial["rejection_reasons"]
