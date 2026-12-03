"""Append epoch records without loading the complete report history."""

import csv
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class EpochReports:
    """Append CSV and JSON Lines records for one epoch to a report directory.

    Use a separate directory for each run and evaluation split. Each call appends
    records; it does not replace records from an earlier call with the same epoch.
    """

    output_dir: Path
    epoch: int

    def csv(
        self, name: str, frame: pd.DataFrame, *, index_label: str | None = None
    ) -> Path:
        """Append a table with one header and a required epoch column.

        Raises:
            ValueError: Existing CSV columns differ from the supplied columns.
        """
        path = self.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        records = (
            frame.reset_index(names=index_label)
            if index_label is not None
            else frame.copy()
        )
        records["epoch"] = self.epoch
        exists = path.is_file() and path.stat().st_size > 0
        if exists:
            with path.open(newline="", encoding="utf-8") as source:
                columns = next(csv.reader(source))
            if columns != records.columns.tolist():
                raise ValueError(f"Report columns differ: {path}")
        records.to_csv(path, mode="a", header=not exists, index=False)
        return path

    def jsonl(self, name: str, records: Iterable[dict[str, Any]]) -> Path:
        """Append one complete JSON object per line, with its epoch number."""
        path = self.output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as destination:
            for record in records:
                destination.write(
                    json.dumps(
                        {**record, "epoch": self.epoch},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
        return path

    @property
    def visualizations(self) -> Path:
        """Return the epoch path for image and HTML outputs only."""
        return self.output_dir / "visualizations" / f"epoch_{self.epoch:03d}"
