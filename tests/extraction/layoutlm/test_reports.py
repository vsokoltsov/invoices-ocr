import json

import pandas as pd
import pytest

from app.extraction.layoutlm.reports import EpochReports


def test_epoch_reports_append_multiline_records_with_one_csv_header(tmp_path):
    for epoch in (1, 2):
        reports = EpochReports(tmp_path, epoch)
        frame = pd.DataFrame([{"text": 'A, "name"\naddress', "count": epoch}])
        reports.csv("words.csv", frame)
        reports.csv("fields.csv", frame.rename_axis("field"), index_label="field")
        reports.jsonl("words.jsonl", [{"text": "A\naddress", "values": [epoch]}])
    words = pd.read_csv(tmp_path / "words.csv")
    assert words.epoch.tolist() == [1, 2]
    assert words.text.tolist() == ['A, "name"\naddress'] * 2
    assert pd.read_csv(tmp_path / "fields.csv").field.tolist() == [0, 0]
    assert [
        json.loads(line)["epoch"]
        for line in (tmp_path / "words.jsonl").read_text().splitlines()
    ] == [1, 2]
    before = (tmp_path / "words.csv").read_bytes()
    with pytest.raises(ValueError, match="Report columns differ"):
        EpochReports(tmp_path, 3).csv("words.csv", pd.DataFrame([{"other": 1}]))
    assert (tmp_path / "words.csv").read_bytes() == before
