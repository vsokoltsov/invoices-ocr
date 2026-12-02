"""Compare decoded document values with their source DocILE values."""

import json
from dataclasses import dataclass

import pandas as pd

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.schema import InvoiceLabelSchema


@dataclass
class DocumentJSONInspector:
    """Export predictions, source annotations, and document-level comparisons.

    Attributes:
        schema: Fields decoded and compared in this run.
    """

    schema: InvoiceLabelSchema

    @staticmethod
    def _whitespace(value):
        """Collapse whitespace only; keep case, punctuation, and numeric format."""
        return " ".join(value.split()) if isinstance(value, str) else value

    def save(
        self,
        words: pd.DataFrame,
        pages: list[dict],
        artifacts: LayoutLMArtifacts,
        *,
        epoch: int,
    ) -> None:
        """Save one JSON comparison record per evaluated document.

        Args:
            words: Raw predicted word labels and confidence scores.
            pages: Evaluated page records with reference_json from source json_data.
            artifacts: Inspection output directory.
            epoch: Model epoch used for inference.

        Raises:
            ValueError: No pages are supplied, or a reference is missing or differs
                between pages.
        """
        if not pages:
            raise ValueError("No document pages for JSON inspection")
        references = {}
        for page in pages:
            document_id = page["document_id"]
            if "reference_json" not in page:
                raise ValueError(f"Missing source JSON for document {document_id}")
            source = page["reference_json"]
            source = json.loads(source) if isinstance(source, str) else source
            if not isinstance(source, dict):
                raise ValueError(f"Invalid source JSON for document {document_id}")
            if document_id in references and references[document_id] != source:
                raise ValueError(f"Conflicting source JSON for document {document_id}")
            references[document_id] = source
        builder = InvoiceJSONBuilder(self.schema)
        candidates = LayoutLMSpanDecoder(self.schema).decode(words)
        documents, comparisons = [], []
        for document_id, source in references.items():
            entities = [
                span for span in candidates if span["document_id"] == document_id
            ]
            predicted = builder.build(entities)
            reference = builder.reference_values(source)
            fields = []
            for field in self.schema.field_to_entity:
                group, key = field.split(".", 1)
                expected, actual = reference[group][key], predicted[group][key]
                present = expected is not None and expected != ""
                returned = actual is not None and actual != ""
                exact = actual == expected or (not present and not returned)
                normalized = self._whitespace(actual) == self._whitespace(expected) or (
                    not present and not returned
                )
                status = "absent"
                if present:
                    status = (
                        "correct" if exact else "incorrect" if returned else "missing"
                    )
                elif returned:
                    status = "unexpected"
                fields.append(
                    {
                        "document_id": document_id,
                        "field": field,
                        "reference_value": expected,
                        "predicted_value": actual,
                        "expected": present,
                        "returned": returned,
                        "exact_match": exact,
                        "whitespace_match": normalized,
                        "status": status,
                        "epoch": epoch,
                    }
                )
            comparisons.extend(fields)
            documents.append(
                {
                    "document_id": document_id,
                    "predicted_json": predicted,
                    "reference_values": reference,
                    "reference_json": source,
                    "entities": entities,
                    "exact_match": all(field["exact_match"] for field in fields),
                    "whitespace_match": all(
                        field["whitespace_match"] for field in fields
                    ),
                }
            )
        artifacts.write_json(
            artifacts.output_dir / "document_predictions.json",
            {
                "epoch": epoch,
                "documents": documents,
            },
        )
        frame = pd.DataFrame(comparisons)
        artifacts.write_csv(artifacts.output_dir / "document_fields.csv", frame)
        metrics = []
        for field, records in frame.groupby("field", sort=False):
            expected = records.loc[records.expected]
            count = len(expected)
            absent = len(records) - count
            missing = int(records.status.eq("missing").sum())
            unexpected = int(records.status.eq("unexpected").sum())
            metrics.append(
                {
                    "field": field,
                    "expected": count,
                    "correct": int(expected.exact_match.sum()),
                    "value_accuracy": float(expected.exact_match.mean())
                    if count
                    else None,
                    "whitespace_accuracy": float(expected.whitespace_match.mean())
                    if count
                    else None,
                    "missing": missing,
                    "missing_rate": missing / count if count else None,
                    "reference_absent": absent,
                    "unexpected": unexpected,
                    "unexpected_rate": unexpected / absent if absent else None,
                }
            )
        artifacts.write_json(
            artifacts.output_dir / "document_metrics.json",
            {
                "epoch": epoch,
                "documents": len(documents),
                "exact_document_accuracy": sum(doc["exact_match"] for doc in documents)
                / len(documents),
                "whitespace_document_accuracy": sum(
                    doc["whitespace_match"] for doc in documents
                )
                / len(documents),
                "fields": metrics,
            },
        )
