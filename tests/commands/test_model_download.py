"""Check exact-model downloads through the CLI without a live ClearML server."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from commands import cli


def test_download_by_model_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"selected weights")
    processor = tmp_path / "processor"
    processor.mkdir()
    (processor / "config.json").write_text("{}")
    model = Mock(id="selected", task="training-task")
    model.get_local_copy.return_value = str(checkpoint)
    registry = Mock(return_value=model)
    artifact = Mock()
    artifact.get_local_copy.return_value = str(processor)
    task = Mock(return_value=Mock(artifacts={"processor": artifact}))
    monkeypatch.setattr("clearml.Model", registry)
    monkeypatch.setattr("clearml.Task.get_task", task)
    destination = tmp_path / "bundle"

    cli.main(
        [
            "models",
            "download",
            "--model-id",
            "selected",
            "--destination-path",
            str(destination),
        ]
    )

    registry.assert_called_once_with(model_id="selected")
    registry.query_models.assert_not_called()
    task.assert_called_once_with(task_id="training-task")
    assert (destination / "best.pt").read_bytes() == checkpoint.read_bytes()
    assert (destination / "processor/config.json").read_text() == "{}"
    assert (destination / "model-id").read_text().strip() == "selected"
