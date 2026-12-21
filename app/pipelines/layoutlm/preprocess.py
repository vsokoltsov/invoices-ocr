import json
from dataclasses import dataclass

import pandas as pd

from app.datasets.split import DatasetsSplit
from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.prepared import ModelPreparation
from app.pipelines.preprocess import PreprocessPartitions, PreprocessResult


@dataclass
class LayoutLMPreprocess(PreprocessPartitions):
    """Prepare LayoutLM pages and preserve CSV document acceptance metadata.

    Attributes:
        preprocessor: Page preprocessor that assigns labels from OCR and annotation boxes.
        artifacts: Storage for rejection reports and document acceptance metadata.
        overfit: Prepare selected documents once and reuse pages for validation.
        reading_order: Expected reading-order tag in prepared caches, or None to
            infer from line-item fields.
    """

    record_name = "pages"
    preprocessor: InvoicePreprocessor
    artifacts: LayoutLMArtifacts
    overfit: bool = False
    reading_order: str | None = None

    def run(self, split: DatasetsSplit) -> PreprocessResult:
        """Prepare selected documents once for a memorization run.

        Args:
            split: Normal partitions or matching training/validation documents.

        Returns:
            Prepared pages with no held-out test pages in overfit mode.

        Raises:
            ValueError: A selected document cannot produce accepted pages.
        """
        if not self.overfit:
            return super().run(split)
        pages, failures = self.prepare_partition(split.train)
        rejected = DatasetsSplit(failures, failures.copy(), failures.iloc[:0].copy())
        for name in ("train", "val", "test"):
            self.artifacts.save_rejections(name, getattr(rejected, name))
        self.print_statistics(
            "memorization",
            {
                "documents": len(split.train),
                "accepted": pages.document_id.nunique() if not pages.empty else 0,
                "rejected": failures.document_id.nunique(),
                "records": len(pages),
            },
        )
        self.print_rejection_reasons(failures)
        if pages.empty or set(pages.document_id) != set(split.train.document_id):
            raise ValueError(
                "Every selected document must have accepted pages for memorization; inspect train_rejected.csv"
            )
        self.save_manifest(split, rejected)
        return PreprocessResult(
            DatasetsSplit(pages, pages.copy(), pages.iloc[:0].copy()), rejected
        )

    def prepare_partition(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare labeled page records and document rejection reports.

        Args:
            frame: Source documents in one fixed partition.

        Returns:
            Prepared pages with source JSON for document inspection, and the
            preprocessor's rejection DataFrame. Saved OCR labels are unchanged.
        """
        fields = (
            self.preprocessor.field_to_entity
            if isinstance(self.preprocessor, InvoicePreprocessor)
            else {}
        )
        resolved_order = self.reading_order or (
            "no-xy-cut"
            if any(field in fields for field in ITEM_FIELD_TO_ENTITY)
            else "xy-cut-v2"
        )
        preparation = ModelPreparation(
            "layoutlm",
            self.preprocessor,
            reading_order=resolved_order,
        )
        pages = preparation.load(frame)
        rejected = preparation.rejection_frame([])
        if pages is None:
            preprocessor = self.preprocessor
            if (
                "prepared_records" in frame
                and not frame.empty
                and "split" in frame
                and frame["split"].eq("train").all()
                and json.loads(frame["prepared_records"].iloc[0])["configuration"].get(
                    "recover_partial_train"
                )
                is True
            ):
                preprocessor = preparation.partial_preprocessor(preprocessor)
            pages, rejected = preprocessor.run(frame)
        if "json_data" in frame:
            references = {
                document_id: source
                if isinstance(source, str)
                else json.dumps(source, ensure_ascii=False)
                for document_id, source in zip(
                    frame.document_id, frame.json_data, strict=True
                )
            }
            pages = [
                {**page, "reference_json": references[page["document_id"]]}
                for page in pages
            ]
        return pd.DataFrame(pages), rejected

    def save_manifest(self, split: DatasetsSplit, rejected: DatasetsSplit) -> None:
        """Write source membership and acceptance using the LayoutLM CSV format.

        Args:
            split: Original document partitions.
            rejected: Reports identifying rejected documents in each partition.
        """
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
