"""Store model preparation results with portable document records."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.datasets.split import DatasetsSplit
from app.extraction.bert.preprocess import InvoicePreprocessor as BertPreprocessor
from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    ITEM_FIELD_TO_ENTITY,
    LEGACY_AUXILIARY_ITEM_TEXT_FIELDS,
)
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.preprocess import (
    InvoicePreprocessor as LayoutLMPreprocessor,
)
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    AUXILIARY_GROUPED_FIELDS,
)
from app.extraction.mt5.preprocess import InvoicePreprocessor as MT5Preprocessor
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.preprocess import DecodeDocuments, PreprocessStatistics


@dataclass
class ModelPreparation(PreprocessStatistics):
    """Run model rules once and retain their results in a document export.

    Attributes:
        model: Model family, either bert or layoutlm.
        preprocessor: Model rules used to create spans or labeled pages.
        rejection_path: CSV destination required when exporting documents.
    """

    model: str
    preprocessor: BertPreprocessor | LayoutLMPreprocessor | MT5Preprocessor
    rejection_path: Path | None = None
    reading_order: str = "xy-cut-v2"
    recover_partial_train: bool = False
    record_name = "records"

    @property
    def configuration(self) -> dict:
        """Return the settings that must match when training reuses records."""
        if isinstance(self.preprocessor, BertPreprocessor):
            schema = self.preprocessor.label_schema
            return {
                "version": 1,
                "model": self.model,
                "reading_order": self.reading_order,
                "fields": schema.field_to_entity,
                "labels": schema.label2id,
            }
        if isinstance(self.preprocessor, MT5Preprocessor):
            return {
                "version": 2,
                "model": self.model,
                "reading_order": self.reading_order,
                "fields": self.preprocessor.field_to_entity,
                "min_coverage": self.preprocessor.min_coverage,
                "word_assignment": ClassifierMode.GROUPED.value,
            }
        layout = self.preprocessor.layout
        version = {
            ClassifierMode.SINGLE: 1,
            ClassifierMode.INDEPENDENT: 2,
            ClassifierMode.GROUPED: 5
            if layout.schema.grouped_schema_version == 2
            and all(
                self.preprocessor.field_to_entity.get(field) == entity
                for field, entity in AUXILIARY_GROUPED_FIELDS.items()
            )
            else 4
            if all(
                self.preprocessor.field_to_entity.get(field) == entity
                for field, entity in AUXILIARY_AMOUNT_FIELDS.items()
            )
            else 3,
        }[layout.mode]
        return {
            "version": version,
            "model": self.model,
            "reading_order": self.reading_order,
            "fields": self.preprocessor.field_to_entity,
            "labels": self.preprocessor.label2id,
            **({"recover_partial_train": True} if self.recover_partial_train else {}),
            "min_coverage": self.preprocessor.min_coverage,
            "classifier": layout.classifier_id,
            **(
                {
                    "head_groups": [list(group) for group in layout.groups],
                    "grouped_schema_version": layout.schema.grouped_schema_version,
                    **(
                        {
                            "injected_auxiliary_fields": sorted(
                                layout.schema.injected_auxiliary_fields
                            )
                        }
                        if layout.schema.injected_auxiliary_fields is not None
                        else {}
                    ),
                }
                if layout.mode == ClassifierMode.GROUPED
                else {}
            ),
        }

    def rejection_frame(self, failures) -> pd.DataFrame:
        """Keep report columns present when no documents are rejected.

        Args:
            failures: Model rejection records, as a list or DataFrame.

        Returns:
            A report with the model's fixed rejection columns.
        """
        columns = (
            ["row_index", "document_id", "issues"]
            if self.model == "bert"
            else ["document_id", "reason"]
        )
        return pd.DataFrame(failures, columns=pd.Index(columns))

    @staticmethod
    def _matches_public_schema_cache(stored: dict, expected: dict) -> bool:
        """Check whether a cache differs only by added auxiliary labels."""
        if "grouped_schema_version" not in expected:
            return False
        item_fields = (
            ITEM_FIELD_TO_ENTITY
            | AUXILIARY_ITEM_DISTRACTOR_FIELDS
            | AUXILIARY_ITEM_NET_FIELDS
            | AUXILIARY_TABLE_BOUNDARY_FIELDS
            | LEGACY_AUXILIARY_ITEM_TEXT_FIELDS
        )
        if all(
            expected["fields"].get(key) == value
            for key, value in ITEM_FIELD_TO_ENTITY.items()
        ):
            schema_keys = {
                "fields",
                "labels",
                "head_groups",
                "injected_auxiliary_fields",
            }
            if stored == expected:
                return False
            for config in (stored, expected):
                fields = config.get("fields", {})
                if (
                    any(
                        fields.get(key) != value
                        for key, value in ITEM_FIELD_TO_ENTITY.items()
                    )
                    or any(
                        item_fields.get(key) != value for key, value in fields.items()
                    )
                    or config.get("labels") != InvoiceLabelSchema(fields).label2id
                ):
                    return False
            return {k: v for k, v in stored.items() if k not in schema_keys} == {
                k: v for k, v in expected.items() if k not in schema_keys
            }
        auxiliary = (
            AUXILIARY_GROUPED_FIELDS
            if expected["grouped_schema_version"] == 2
            else AUXILIARY_AMOUNT_FIELDS
        )
        stored_fields = stored.get("fields", {})
        if any(
            expected["fields"].get(field) != entity
            for field, entity in stored_fields.items()
        ):
            return False
        missing_fields = set(expected["fields"]) - set(stored_fields)
        injected = expected.get("injected_auxiliary_fields")
        if injected is None:
            injected = {
                field
                for field, entity in auxiliary.items()
                if field in missing_fields and expected["fields"][field] == entity
            }
        if any(
            field not in auxiliary or expected["fields"].get(field) != auxiliary[field]
            for field in injected
        ):
            return False
        if not missing_fields or not missing_fields <= set(injected):
            return False
        stored_schema = InvoiceLabelSchema(stored_fields)
        if stored.get("labels") != stored_schema.label2id:
            return False
        ignored = {
            "classifier",
            "version",
            "head_groups",
            "fields",
            "labels",
            "reading_order",
            "grouped_schema_version",
            "injected_auxiliary_fields",
        }
        return {key: value for key, value in stored.items() if key not in ignored} == {
            key: value for key, value in expected.items() if key not in ignored
        }

    @staticmethod
    def _matches_legacy_grouped_cache(stored: dict, expected: dict) -> bool:
        """Check whether older grouped labels can be rebuilt from the same fields."""
        grouped = ClassifierMode.GROUPED.classifier_id
        version = stored.get("grouped_schema_version", 1)
        if (
            stored.get("classifier") != grouped
            or expected.get("classifier") != grouped
            or type(version) is not int
            or version not in (1, 2)
            or expected.get("grouped_schema_version") != 3
        ):
            return False

        def public_fields(config: dict, auxiliary: dict[str, str]) -> dict | None:
            """Exclude auxiliary fields only when their metadata matches the schema."""
            fields = config.get("fields")
            if not isinstance(fields, dict):
                return None
            if config.get("labels") != InvoiceLabelSchema(fields).label2id:
                return None
            injected = config.get("injected_auxiliary_fields")
            if injected is None:
                injected = [
                    key
                    for key, entity in auxiliary.items()
                    if fields.get(key) == entity
                ]
            if not isinstance(injected, list) or any(
                not isinstance(key, str)
                or key not in auxiliary
                or fields.get(key) != auxiliary[key]
                for key in injected
            ):
                return None
            return {key: value for key, value in fields.items() if key not in injected}

        auxiliary = (
            AUXILIARY_GROUPED_FIELDS if version == 2 else AUXILIARY_AMOUNT_FIELDS
        )
        legacy_fields = public_fields(stored, auxiliary)
        if legacy_fields is None or legacy_fields != public_fields(
            expected, AUXILIARY_AMOUNT_FIELDS
        ):
            return False
        schema_keys = {
            "version",
            "fields",
            "labels",
            "head_groups",
            "grouped_schema_version",
            "injected_auxiliary_fields",
        }
        return {
            key: value for key, value in stored.items() if key not in schema_keys
        } == {key: value for key, value in expected.items() if key not in schema_keys}

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Prepare documents, report rejections, and return accepted documents.

        Args:
            frame: Common invoice records after reading-order steps.

        Returns:
            Accepted documents with JSON model records in prepared_records.

        Raises:
            ValueError: No report path is set or no documents pass model rules.
        """
        if self.rejection_path is None:
            raise ValueError("Model export requires a rejection report path")
        records, failures = self.preprocessor.run(frame)
        if self.recover_partial_train:
            frame, recovered, failures = self._recover(
                frame, records, self.rejection_frame(failures)
            )
            records.extend(recovered)
        rejected = self.rejection_frame(failures)
        report = rejected.copy()
        if "issues" in report:
            report["issues"] = report["issues"].map(json.dumps)
        self.rejection_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(self.rejection_path, index=False)
        grouped = defaultdict(list)
        for record in records:
            # Resolve PDF paths from the document on each machine that trains.
            values = {key: value for key, value in record.items() if key != "pdf_path"}
            grouped[record["document_id"]].append(DecodeDocuments.python_value(values))
        self.print_statistics(
            "total",
            {
                "documents": len(frame),
                "accepted": len(grouped),
                "rejected": rejected["document_id"].nunique(),
                "records": len(records),
            },
        )
        self.print_rejection_reasons(rejected)
        print(f"[preprocess] Rejection report: {self.rejection_path}", flush=True)
        if not records:
            raise ValueError(f"No accepted documents for {self.model}")
        result = frame.loc[frame["document_id"].isin(grouped)].copy()
        result["prepared_records"] = [
            json.dumps(
                {"configuration": self.configuration, "records": grouped[doc_id]},
                ensure_ascii=False,
            )
            for doc_id in result["document_id"]
        ]
        return result

    def _recover(
        self,
        frame: pd.DataFrame,
        records: list[dict],
        failures: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
        """Recover rejected training documents while fixing the strict split."""
        strict = self.preprocessor
        if not isinstance(strict, LayoutLMPreprocessor):
            raise ValueError("Partial training recovery requires LayoutLM")
        if "split" not in frame or frame["split"].isna().any():
            raise ValueError("Partial training recovery requires official split labels")
        strict_ids = {record["document_id"] for record in records}
        split = DatasetsSplit.from_source(
            frame.loc[frame.document_id.isin(strict_ids)], 42, use_official_split=True
        )
        val_vendors = {
            DatasetsSplit._vendor_key(row) for row in split.val.to_dict("records")
        }
        if any(
            DatasetsSplit._vendor_key(row) in val_vendors
            for row in split.train.to_dict("records")
        ):
            raise ValueError("Strict training and validation share vendors")
        candidates = frame.loc[
            frame["split"].astype(str).str.strip().str.lower().eq("train")
            & ~frame.document_id.isin(strict_ids)
        ]
        candidates = candidates.loc[
            [
                DatasetsSplit._vendor_key(row) not in val_vendors
                for row in candidates.to_dict("records")
            ]
        ]
        partial = self.partial_preprocessor(strict)
        recovered, _ = partial.run(candidates) if not candidates.empty else ([], None)
        recovered_ids = {record["document_id"] for record in recovered}
        result = frame.copy()
        for name in ("train", "val", "test"):
            ids = set(getattr(split, name).document_id)
            if name == "train":
                ids.update(recovered_ids)
            result.loc[result.document_id.isin(ids), "split"] = name
        return (
            result,
            recovered,
            failures.loc[~failures.document_id.isin(recovered_ids)],
        )

    @staticmethod
    def partial_preprocessor(strict: LayoutLMPreprocessor) -> LayoutLMPreprocessor:
        """Use the same labels and coverage for partial training recovery."""
        return LayoutLMPreprocessor(
            strict.field_to_entity,
            label2id=strict.label2id,
            min_coverage=strict.min_coverage,
            classifier_mode=strict.classifier_mode,
            grouped_schema_version=strict.grouped_schema_version,
            injected_auxiliary_fields=strict.layout.schema.injected_auxiliary_fields,
            allow_unmatched_annotations=True,
            clamp_box_epsilon=1e-3,
        )

    def load(self, frame: pd.DataFrame) -> list[dict] | None:
        """Read saved records and check that their model settings match.

        Args:
            frame: A document partition read from a processed export.

        Returns:
            Prepared records, or None when labels must be built from source
            annotations. LayoutLM records must match the requested classifier mode.

        Raises:
            ValueError: Saved model settings or record membership differ.
        """
        if "prepared_records" not in frame:
            return None
        records = []
        for _, row in frame.iterrows():
            payload = json.loads(row.prepared_records)
            stored_config = payload["configuration"]
            expected = self.configuration
            if stored_config.get("recover_partial_train") is True:
                expected["recover_partial_train"] = True
            old_reading_order = {
                key: value
                for key, value in stored_config.items()
                if key != "reading_order"
            }
            expected_without_reading_order = {
                key: value for key, value in expected.items() if key != "reading_order"
            }
            if (
                "reading_order" not in stored_config
                and old_reading_order == expected_without_reading_order
            ):
                print(
                    "[preprocess] Rebuilding records for the current reading order.",
                    flush=True,
                )
                return None
            if isinstance(self.preprocessor, LayoutLMPreprocessor):
                stored_config = {
                    "classifier": ClassifierMode.SINGLE.classifier_id,
                    **stored_config,
                }
                mode = ClassifierMode.from_classifier_id(stored_config["classifier"])
                if (
                    mode == ClassifierMode.GROUPED
                    and "grouped_schema_version" not in stored_config
                ):
                    expected_without_schema_version = {
                        key: value
                        for key, value in expected.items()
                        if key != "grouped_schema_version"
                        and (key != "reading_order" or key in stored_config)
                    }
                    if stored_config == expected_without_schema_version:
                        return None
                architecture_keys = {
                    "classifier",
                    "version",
                    "head_groups",
                    "reading_order",
                    "grouped_schema_version",
                }
                if self._matches_public_schema_cache(
                    stored_config, expected
                ) or self._matches_legacy_grouped_cache(stored_config, expected):
                    print(
                        f"[preprocess] Rebuilding {self.preprocessor.classifier_mode} "
                        "labels from annotations.",
                        flush=True,
                    )
                    return None
                elif mode != self.preprocessor.classifier_mode and {
                    key: value
                    for key, value in stored_config.items()
                    if key not in architecture_keys
                } == {
                    key: value
                    for key, value in expected.items()
                    if key not in architecture_keys
                }:
                    print(
                        f"[preprocess] Rebuilding {self.preprocessor.classifier_mode} "
                        "labels from annotations.",
                        flush=True,
                    )
                    return None
            if stored_config != expected:
                if isinstance(self.preprocessor, MT5Preprocessor):
                    raise ValueError(
                        "Prepared mT5 model settings differ; run preprocess mt5 again with the training settings"
                    )
                raise ValueError(
                    "Prepared model settings differ; run preprocess again with the training settings"
                )
            if not payload["records"]:
                raise ValueError("Prepared document has no model records")
            for stored in payload["records"]:
                record = dict(stored)
                if record["document_id"] != row.document_id:
                    raise ValueError("Prepared record belongs to another document")
                if self.model == "layoutlm":
                    record["pdf_path"] = row.pdf_path
                    if (
                        isinstance(self.preprocessor, LayoutLMPreprocessor)
                        and self.preprocessor.classifier_mode
                        == ClassifierMode.INDEPENDENT
                        and record.get("field_order")
                        != list(self.preprocessor.field_to_entity.values())
                    ):
                        raise ValueError(
                            "Prepared field head order differs from the training schema"
                        )
                    if (
                        isinstance(self.preprocessor, LayoutLMPreprocessor)
                        and self.preprocessor.classifier_mode == ClassifierMode.GROUPED
                    ):
                        if record.get("head_groups") != expected["head_groups"]:
                            raise ValueError(
                                "Prepared head groups differ from the training schema"
                            )
                        record["label2id"] = self.preprocessor.label2id
                records.append(record)
        return records
