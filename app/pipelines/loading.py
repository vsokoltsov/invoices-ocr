from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.datasets.source import DatasetSource


@dataclass(frozen=True)
class DocileDataset:
    """Load prepared DocILE documents before model initialization.

    Attributes:
        path: Prepared Parquet path or clearml:// dataset reference.
        required_columns: Columns needed by the selected model.
        document_ids: Optional document selection. All source pages are retained.
        minimum_documents: Minimum selected count; memorization can use one document.
    """

    path: str | Path
    required_columns: frozenset[str]
    document_ids: Sequence[str] = ()
    minimum_documents: int = 6

    def load(self) -> pd.DataFrame:
        """Read documents and validate inputs needed by document splitting.

        Returns:
            Source documents without changing JSON or OCR representations.

        Raises:
            ValueError: Columns or requested document IDs are missing, source IDs
                are invalid, or too few documents remain for the configured split.
        """
        frame = DatasetSource(self.path).resolve("preprocessed.parquet").read_parquet()
        if missing := self.required_columns - set(frame.columns):
            raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
        if frame["document_id"].isna().any() or frame["document_id"].duplicated().any():
            raise ValueError("Document IDs must be present and unique before splitting")
        if self.document_ids:
            if missing := set(self.document_ids) - set(frame.document_id):
                raise ValueError(
                    f"Requested document IDs are missing: {sorted(missing)}"
                )
            total = len(frame)
            frame = frame.loc[frame.document_id.isin(self.document_ids)].copy()
            print(
                f"[dataset] Selected {len(frame)} of {total} documents; all pages retained",
                flush=True,
            )
        if len(frame) < self.minimum_documents:
            if self.minimum_documents == 1:
                raise ValueError("At least one document is required for memorization")
            raise ValueError(
                "At least six documents are required for an 80/10/10 split"
            )
        return frame
