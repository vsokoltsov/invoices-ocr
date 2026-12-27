from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from app.datasets.source import DatasetSource, ResolvedDataset
from app.datasets.split import DatasetsSplit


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
        self._require_columns(frame.columns)
        return self._select_documents(frame)

    def load_validation(
        self, random_seed: int, *, use_official_split: bool
    ) -> pd.DataFrame:
        """Find validation IDs before reading document payloads."""
        source, split = self._metadata_split(random_seed, use_official_split)
        validation = split.val
        if self.document_ids:
            if outside := set(self.document_ids) - set(validation.document_id):
                raise ValueError(f"Document IDs outside validation: {sorted(outside)}")
            validation = validation.loc[validation.document_id.isin(self.document_ids)]
        return self._read_documents(source, validation.document_id.tolist())

    def load_development(
        self, random_seed: int, *, use_official_split: bool
    ) -> DatasetsSplit:
        """Load training and validation payloads while holding out test records."""
        source, split = self._metadata_split(random_seed, use_official_split)
        train_ids = split.train.document_id.tolist()
        val_ids = split.val.document_id.tolist()
        if self.document_ids:
            selected = set(self.document_ids)
            if outside := selected - set(train_ids) - set(val_ids):
                raise ValueError(
                    f"Document IDs outside train and validation: {sorted(outside)}"
                )
            train_ids = [doc_id for doc_id in train_ids if doc_id in selected]
            val_ids = [doc_id for doc_id in val_ids if doc_id in selected]
        frame = self._read_documents(source, [*train_ids, *val_ids])
        return DatasetsSplit(
            frame.iloc[: len(train_ids)], frame.iloc[len(train_ids) :], frame.iloc[:0]
        )

    def load_approved_split(
        self, random_seed: int, *, validation_ids: Sequence[str]
    ) -> DatasetsSplit:
        """Verify official membership before reading the approved split payloads."""
        if self.document_ids:
            raise ValueError("An approved split cannot use a document ID filter")
        source, split = self._metadata_split(
            random_seed, use_official_split=True, require_official=True
        )
        approved = set(validation_ids)
        if set(split.val.document_id) != approved or approved.intersection(
            split.test.document_id
        ):
            raise ValueError(
                "The official split does not match the approved validation IDs"
            )
        train_ids = split.train.document_id.tolist()
        val_ids = split.val.document_id.tolist()
        test_ids = split.test.document_id.tolist()
        frame = self._read_documents(source, [*train_ids, *val_ids, *test_ids])
        self._require_columns(frame.columns)
        validation_end = len(train_ids) + len(val_ids)
        return DatasetsSplit(
            frame.iloc[: len(train_ids)],
            frame.iloc[len(train_ids) : validation_end],
            frame.iloc[validation_end:],
        )

    def _metadata_split(
        self,
        random_seed: int,
        use_official_split: bool,
        *,
        require_official: bool = False,
    ) -> tuple[ResolvedDataset, DatasetsSplit]:
        """Use split metadata and training vendor names to fix membership."""
        source = DatasetSource(self.path).resolve("preprocessed.parquet")
        columns = pq.read_schema(source.path).names
        self._require_columns(columns)
        metadata_columns = ["document_id"]
        if use_official_split and "split" in columns:
            metadata_columns.append("split")
        metadata = self._select_documents(
            source.read_parquet(columns=metadata_columns), use_selection=False
        )
        labels = (
            metadata["split"].astype(str).str.strip().str.lower()
            if "split" in metadata and metadata["split"].notna().all()
            else None
        )
        if require_official and (
            labels is None
            or set(labels) not in ({"train", "val"}, {"train", "val", "test"})
        ):
            raise ValueError("The dataset does not have valid official split labels")
        if labels is not None:
            if {"train", "val"} <= set(labels) and not labels.eq("test").any():
                # The assigned training partition supplies vendor names.
                training_ids = metadata.loc[labels.eq("train"), "document_id"].tolist()
                vendors = source.read_parquet(
                    columns=["document_id", "json_data"],
                    filters=[("document_id", "in", training_ids)],
                )
                metadata = metadata.merge(vendors, on="document_id", how="left")
        return source, DatasetsSplit.from_source(
            metadata, random_seed, use_official_split=use_official_split
        )

    @staticmethod
    def _read_documents(
        source: ResolvedDataset, document_ids: list[str]
    ) -> pd.DataFrame:
        """Read selected payloads in split order."""
        frame = source.read_parquet(filters=[("document_id", "in", document_ids)])
        return (
            frame.set_index("document_id", drop=False)
            .loc[document_ids]
            .reset_index(drop=True)
        )

    def _require_columns(self, columns: Sequence[str] | pd.Index) -> None:
        """Check the input schema before preparing records."""
        if missing := self.required_columns - set(columns):
            raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    def _select_documents(
        self, frame: pd.DataFrame, *, use_selection: bool = True
    ) -> pd.DataFrame:
        """Validate document IDs and apply the optional document selection."""
        if frame["document_id"].isna().any() or frame["document_id"].duplicated().any():
            raise ValueError("Document IDs must be present and unique before splitting")
        if use_selection and self.document_ids:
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
