"""Prepare mT5 document records and preserve rejection metadata."""

from dataclasses import dataclass

import pandas as pd

from app.datasets.split import DatasetsSplit
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.preprocess import InvoicePreprocessor
from app.extraction.prepared import ModelPreparation
from app.pipelines.preprocess import PreprocessPartitions, PreprocessResult


@dataclass
class MT5Preprocess(PreprocessPartitions):
    """Convert source documents into validated mT5 document records."""

    record_name = "records"
    preprocessor: InvoicePreprocessor
    artifacts: MT5Artifacts
    overfit: bool = False

    def prepare_partition(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare records and rejection rows for one document partition."""
        preparation = ModelPreparation(
            "mt5", self.preprocessor, reading_order="xy-cut-v2"
        )
        records = preparation.load(frame)
        rejected = preparation.rejection_frame([])
        if records is None:
            records, rejected = self.preprocessor.run(frame)
        return pd.DataFrame(records), rejected

    def save_manifest(self, split: DatasetsSplit, rejected: DatasetsSplit) -> None:
        """Write document membership and acceptance for each split."""
        manifest = []
        for name in ("train", "val", "test"):
            rejected_ids = set(getattr(rejected, name)["document_id"])
            manifest.extend(
                {
                    "document_id": document_id,
                    "split": name,
                    "accepted": document_id not in rejected_ids,
                    **({"evaluation_mode": "memorization"} if self.overfit else {}),
                }
                for document_id in getattr(split, name)["document_id"]
            )
        self.artifacts.save_manifest(pd.DataFrame(manifest))

    def run(self, split: DatasetsSplit) -> PreprocessResult:
        """Prepare partitions, reusing selected documents once in overfit mode."""
        if not self.overfit:
            return super().run(split)
        records, failures = self.prepare_partition(split.train)
        rejected = DatasetsSplit(failures, failures.copy(), failures.iloc[:0].copy())
        for name in ("train", "val", "test"):
            self.artifacts.save_rejections(name, getattr(rejected, name))
        self.print_statistics(
            "memorization",
            {
                "documents": len(split.train),
                "accepted": records.document_id.nunique() if not records.empty else 0,
                "rejected": failures.document_id.nunique(),
                "records": len(records),
            },
        )
        self.print_rejection_reasons(failures)
        if records.empty or set(records.document_id) != set(split.train.document_id):
            raise ValueError(
                "Every selected document must be accepted for memorization; inspect train_rejected.csv"
            )
        self.save_manifest(split, rejected)
        return PreprocessResult(
            DatasetsSplit(records, records.copy(), records.iloc[:0].copy()), rejected
        )
