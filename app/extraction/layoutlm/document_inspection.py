"""Compare decoded document values with their source DocILE values."""

import json
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.address import AddressReconstructor
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.crf import line_item_span_bias
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.line_items import (
    AUXILIARY_CONFIDENCE_CUTOFF,
    LineItemRowClusterer,
    TableRegionDetector,
)
from app.extraction.layoutlm.occurrence import (
    FieldOccurrenceEvaluator,
    FieldValueNormalizer,
)
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.layoutlm.reports import EpochReports
from app.extraction.layoutlm.supervision import AUXILIARY_AMOUNT_FIELDS, public_schema
from app.extraction.layoutlm.total import TotalSelector
from app.extraction.line_item_evaluation import LineItemRowEvaluator
from app.extraction.schema import InvoiceLabelSchema


@dataclass
class DocumentJSONInspector:
    """Export predictions, source annotations, and document-level comparisons.

    Attributes:
        schema: Fields decoded and compared in this run.
        join_address_fragments: Reproduce address assembly in older experiments.
        address_gap_ratio: Shared gap override in OCR word heights. None uses
            client six and seller three. Zero disables grouping.
        address_name_gap_ratio: Maximum name-to-address gap in OCR word heights;
            zero disables name association.
        min_selection_confidence: Minimum candidate confidence required for
            document field selection. Zero disables confidence filtering.
        decoder: Prediction decoder used by the model, or None when unknown.
        o_bias: Per-head O emission bias subtracted during grouped CRF decoding,
            or None when unset.
    """

    schema: InvoiceLabelSchema
    join_address_fragments: bool = False
    address_gap_ratio: float | None = None
    address_name_gap_ratio: float = 2.0
    min_selection_confidence: float = 0.35
    decoder: str | None = None
    o_bias: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the configured selection confidence threshold."""
        TotalSelector(self.min_selection_confidence)

    @staticmethod
    def _whitespace(value):
        """Collapse whitespace only; keep case, punctuation, and numeric format."""
        return " ".join(value.split()) if isinstance(value, str) else value

    def _reference_values(self, source: dict, schema: InvoiceLabelSchema) -> dict:
        """Read the canonical reference value for each configured field."""
        result = {}
        for field in schema.field_to_entity:
            group, key = field.split(".", 1)
            annotation = source.get(group, {}).get(key)
            value = (
                annotation.get("value") if isinstance(annotation, dict) else annotation
            )
            result.setdefault(group, {})[key] = value
        return result

    @staticmethod
    def _auxiliary_spans(words: pd.DataFrame) -> dict[tuple, list[dict]]:
        """Index high-confidence monetary word predictions by document and page."""
        spans = defaultdict(list)
        for entity in AUXILIARY_AMOUNT_FIELDS.values():
            column = entity.lower()
            if column not in words:
                continue
            keys = ["document_id", "page", "word_index"]
            selected = (
                words.loc[words[column].ge(0.25), [*keys, "bbox", column]]
                .sort_values(column, ascending=False, kind="stable")
                .drop_duplicates(keys)
                .sort_values(keys)
            )
            for word in selected.to_dict("records"):
                box = word["bbox"]
                spans[word["document_id"], word["page"]].append(
                    {
                        "entity": entity,
                        "confidence": word[column],
                        "page": word["page"],
                        "bbox": json.loads(box) if isinstance(box, str) else list(box),
                    }
                )
        return spans

    def inspect(
        self,
        words: pd.DataFrame,
        pages: list[dict],
        *,
        epoch: int,
    ) -> tuple[dict, pd.DataFrame, dict]:
        """Build document predictions and metrics without writing files.

        Args:
            words: Raw predicted word labels and confidence scores.
            pages: Evaluated page records with reference_json from source json_data.
            epoch: Model epoch used for inference.

        Returns:
            Prediction payload, field comparison table, and metric payload.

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
        if any(field in self.schema.field_to_entity for field in ITEM_FIELD_TO_ENTITY):
            return self._inspect_items(words, references, epoch=epoch)
        classifier = ClassifierMode.SINGLE
        if "head" in words:
            classifier = ClassifierMode.GROUPED
        elif "field" in words:
            classifier = ClassifierMode.INDEPENDENT
        multi_head = classifier != ClassifierMode.SINGLE
        grouped = classifier == ClassifierMode.GROUPED
        name_gap = 0.0 if multi_head else self.address_name_gap_ratio
        output_schema = public_schema(self.schema, grouped=grouped)
        builder = InvoiceJSONBuilder(
            output_schema,
            self.join_address_fragments,
            self.address_gap_ratio,
            name_gap,
            grouped=grouped,
            min_selection_confidence=self.min_selection_confidence,
        )
        evaluator = FieldOccurrenceEvaluator()
        candidates = [
            span
            for span in LayoutLMSpanDecoder(self.schema).decode(words)
            if span["label"] in output_schema.field_to_entity
        ]
        auxiliary = self._auxiliary_spans(words)
        for span in candidates:
            if span["label"] == "subtotal.total":
                span["auxiliary_spans"] = auxiliary.get(
                    (span["document_id"], span["page"]), []
                )
        documents, comparisons, occurrence_results = [], [], []
        for document_id, source in references.items():
            context_words = [
                {
                    "page": word["page"],
                    "word_index": word["word_index"],
                    "text": word["text"],
                    "bbox": json.loads(word["bbox"])
                    if isinstance(word["bbox"], str)
                    else word["bbox"],
                }
                for word in words.loc[words.document_id == document_id].to_dict(
                    "records"
                )
            ]
            entities = [
                span for span in candidates if span["document_id"] == document_id
            ]
            predicted = builder.build(entities, context_words)
            matches = builder.matches(entities, context_words)
            reference = self._reference_values(source, output_schema)
            fields, evaluations = [], {}
            for field in output_schema.field_to_entity:
                group, key = field.split(".", 1)
                expected, actual = reference[group][key], predicted[group][key]
                evaluation = evaluator.evaluate(
                    matches[field],
                    source.get(group, {}).get(key),
                    expected,
                    field=field,
                )
                accepted = evaluation["accepted_values"]
                evaluations[field] = evaluation
                occurrence_results.append(
                    {"document_id": document_id, "field": field, **evaluation}
                )
                present = bool(accepted)
                returned = actual is not None and actual != ""
                exact = actual in accepted or (not present and not returned)
                whitespace = any(
                    self._whitespace(actual) == self._whitespace(value)
                    for value in accepted
                ) or (not present and not returned)
                accepted_text = [str(value) for value in accepted]
                normalized = FieldValueNormalizer.is_normalized_match(
                    field, actual, accepted_text, present=present, returned=returned
                )
                fuzzy_match = None
                if field in FieldValueNormalizer.FUZZY_FIELDS:
                    fuzzy_match = (
                        returned
                        and any(
                            FieldValueNormalizer.is_fuzzy_match(
                                field, actual, str(value)
                            )
                            for value in accepted
                        )
                        if present
                        else None
                    )
                    evaluation["selected_fuzzy_match"] = fuzzy_match
                anls = FieldValueNormalizer.best_anls(actual, accepted_text)
                evaluation["selected_exact_match"] = exact
                evaluation["selected_whitespace_match"] = whitespace
                evaluation["selected_normalized_match"] = normalized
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
                        "accepted_reference_values": json.dumps(
                            accepted, ensure_ascii=False
                        ),
                        "predicted_value": actual,
                        "expected": present,
                        "returned": returned,
                        "exact_match": exact,
                        "whitespace_match": whitespace,
                        "normalized_match": normalized,
                        "fuzzy_match": fuzzy_match,
                        "anls": anls,
                        "status": status,
                        "epoch": epoch,
                        "candidate_count": len(matches[field]),
                        "candidate_recovered": evaluation["candidate_recovered"],
                        "occurrences_available": evaluation["occurrences_available"],
                        "true_positives": evaluation["true_positives"],
                        "false_positives": evaluation["false_positives"],
                        "false_negatives": evaluation["false_negatives"],
                    }
                )
            comparisons.extend(fields)
            documents.append(
                {
                    "document_id": document_id,
                    "predicted_json": predicted,
                    "matches": matches,
                    "field_evaluation": evaluations,
                    "reference_values": reference,
                    "reference_json": source,
                    "entities": entities,
                    "exact_match": all(field["exact_match"] for field in fields),
                    "whitespace_match": all(
                        field["whitespace_match"] for field in fields
                    ),
                    "normalized_match": all(
                        field["normalized_match"] for field in fields
                    ),
                }
            )
        prediction_payload = {
            "epoch": epoch,
            "prediction_contract": {
                "version": 8,
                "decoder": self.decoder,
                "o_bias": self.o_bias,
                "reading_order": "no-xy-cut"
                if any(
                    path.startswith("items.") for path in self.schema.field_to_entity
                )
                else "xy-cut-v2",
                "min_selection_confidence": self.min_selection_confidence,
                "selection": (
                    "Apply min_selection_confidence. Join adjacent party-name lines "
                    "when the role and left edges agree and the gap is clear. "
                    "Prefer clean text among near-tied, similar party spans. "
                    "Remove a shorter party span when its tokens are a strict ordered subsequence "
                    "of a fuller span on a different page and the fuller confidence is "
                    "at least the shorter confidence minus 0.15."
                ),
                "seller_address_selection": (
                    "Prefer blocks aligned with the seller name or in the upper letterhead "
                    "zone over detached blocks in the bottom third of the page."
                ),
                "invoice_date_selection": (
                    "Prefer a single date over a numeric date range."
                ),
                "total_selection": (
                    "Group equal amounts and apply min_selection_confidence. Penalize "
                    "candidates on a row with high AMOUNT_NET probability. Rank clusters "
                    "using repeated occurrences, confidence, and page position. "
                    "Prefer complete amounts and three-letter currency codes."
                ),
                "auxiliary_spans": (
                    "Monetary head OCR words with AMOUNT_NET or AMOUNT_DUE probability "
                    "at least 0.25. Probability is the sum of B and I marginals. "
                    "Candidate entities and their auxiliary words use OCR coordinates "
                    "from 0 to 1000."
                ),
                "join_address_fragments": self.join_address_fragments,
                "classifier": classifier.classifier_id,
                "address_gap_ratio": self.address_gap_ratio,
                "address_gap_ratios": AddressReconstructor(
                    self.address_gap_ratio
                ).gap_ratios,
                "address_grouping": "same document, page, and address field; aligned gaps in median OCR word heights; maximum block height 12 word heights; stop at intervening OCR lines and duplicate first lines",
                "address_name_gap_ratio": name_gap,
                "address_name_association": "disabled; membership predicted by separate classifier heads"
                if multi_head
                else "same document, page, and role; name above or to the left; mutually nearest pair with distance advantage greater than 0.5 OCR word heights; maximum block height 12 word heights",
                "confidence": (
                    "mean CRF word marginal probability when CRF is active; "
                    "else mean word softmax probability"
                ),
                "page_base": 0,
                "bbox": "normalized [left, top, right, bottom], range 0 to 1",
                "text_normalization": "collapse whitespace only",
                "selected_value_matching": "any complete annotated value; source_values first, stored value only if unavailable",
                "candidate_recall": "any complete annotated value after whitespace normalization",
                "occurrence_matching": "maximum one-to-one; same field and page; IoU >= 0.5",
                "fuzzy_occurrence_matching": (
                    "Diagnostic only for invoice.client_name, invoice.seller_name, "
                    "invoice.client_address, and invoice.seller_address; normalized "
                    "Levenshtein similarity >= 0.85; same page; IoU >= configured "
                    "minimum; one-to-one assignment. Addresses also require exact "
                    "ordered digit runs. Strict occurrence matches and predictions "
                    "do not change."
                ),
            },
            "documents": documents,
        }
        frame = pd.DataFrame(comparisons)
        metrics = []
        for field, records in frame.groupby("field", sort=False):
            expected = records.loc[records.expected]
            count = len(expected)
            absent = len(records) - count
            missing = int(records.status.eq("missing").sum())
            unexpected = int(records.status.eq("unexpected").sum())
            fuzzy_expected = records.expected & records.fuzzy_match.notna()
            fuzzy_count = int(fuzzy_expected.sum())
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
                    "normalized_accuracy": float(expected.normalized_match.mean())
                    if count
                    else None,
                    "mean_anls": float(expected.anls.mean()) if count else None,
                    "fuzzy_match_count": int(
                        records.loc[fuzzy_expected, "fuzzy_match"].sum()
                    ),
                    "fuzzy_match_expected": fuzzy_count,
                    "fuzzy_match_rate": (
                        float(records.loc[fuzzy_expected, "fuzzy_match"].mean())
                        if fuzzy_count
                        else None
                    ),
                    "missing": missing,
                    "missing_rate": missing / count if count else None,
                    "reference_absent": absent,
                    "unexpected": unexpected,
                    "unexpected_rate": unexpected / absent if absent else None,
                    "occurrences": evaluator.summarize(
                        [row for row in occurrence_results if row["field"] == field]
                    ),
                }
            )
        metric_payload = {
            "epoch": epoch,
            "metric_contract": "document_field_occurrence_whitespace_page_iou_0.5_v1",
            "selected_value_contract": "any_annotated_value_v1",
            "documents": len(documents),
            "occurrences": evaluator.summarize(occurrence_results),
            "exact_document_accuracy": sum(doc["exact_match"] for doc in documents)
            / len(documents),
            "whitespace_document_accuracy": sum(
                doc["whitespace_match"] for doc in documents
            )
            / len(documents),
            "normalized_document_accuracy": sum(
                doc["normalized_match"] for doc in documents
            )
            / len(documents),
            "fields": metrics,
        }
        return prediction_payload, frame, metric_payload

    def predict_item_rows(
        self,
        words: pd.DataFrame,
        document_ids: list[str],
        *,
        trace: list[dict] | None = None,
    ) -> list[dict]:
        """Build public rows and optionally record the span and row decisions."""
        spans = LayoutLMSpanDecoder(self.schema).decode(words)
        auxiliary: list[dict] = []
        for entity in self.schema.entity_to_field:
            if not (
                entity.startswith("ITEM_HEADER_")
                or entity.startswith("TABLE_FOOTER_")
                or entity
                in {
                    "ITEM_UNIT_PRICE_NET",
                    "ITEM_AMOUNT_NET",
                    "ITEM_TAX",
                    "ITEM_TAX_RATE",
                }
            ):
                continue
            column = entity.lower()
            if column not in words:
                continue
            for word in words.loc[
                words[column].ge(AUXILIARY_CONFIDENCE_CUTOFF)
            ].to_dict("records"):
                box = word["bbox"]
                auxiliary.append(
                    {
                        "document_id": word["document_id"],
                        "page": word["page"],
                        "entity": entity,
                        "bbox": json.loads(box) if isinstance(box, str) else list(box),
                        "confidence": word[column],
                    }
                )
        documents = []
        for document_id in document_ids:
            predicted = [
                span
                for span in spans
                if span["document_id"] == document_id
                and span["label"] in ITEM_FIELD_TO_ENTITY
            ]
            cells = [
                span
                for span in predicted
                if span["confidence"] >= self.min_selection_confidence
            ]
            anchors = [span for span in auxiliary if span["document_id"] == document_id]
            regions = TableRegionDetector().detect(cells, anchors)
            numeric_trace: list[dict] | None = [] if trace is not None else None
            rows = LineItemRowClusterer(include_provenance=trace is not None).cluster(
                cells,
                regions,
                anchors,
                numeric_trace=numeric_trace,
                document_footers=[
                    span
                    for span in anchors
                    if span["entity"].startswith("TABLE_FOOTER_")
                    and span["confidence"] >= 0.55
                ],
            )
            if trace is not None:
                trace.append(
                    {
                        "document_id": document_id,
                        "spans_before_cutoff": predicted,
                        "spans_after_cutoff": cells,
                        "auxiliary_spans": anchors,
                        "numeric_decisions": numeric_trace,
                        "description_provenance": [
                            row.pop("description_provenance") for row in rows
                        ],
                    }
                )
                for row in rows:
                    row.pop("numeric_provenance")
            documents.append(
                {
                    "document_id": document_id,
                    "table_regions": regions,
                    "rows": rows,
                    "entities": cells,
                    "auxiliary_spans": anchors,
                }
            )
        return documents

    def _inspect_items(
        self, words: pd.DataFrame, references: dict[str, dict], *, epoch: int
    ) -> tuple[dict, pd.DataFrame, dict]:
        """Build item rows from predicted cells and boundary marginals."""
        documents = self.predict_item_rows(words, list(references))
        scores = []
        for document in documents:
            document_id = document["document_id"]
            source = references[document_id]
            cells, regions, rows = (
                document["entities"],
                document["table_regions"],
                document["rows"],
            )
            score = LineItemRowEvaluator().evaluate(rows, source.get("items", []))
            page_words = {
                page: [
                    json.loads(box) if isinstance(box, str) else list(box)
                    for box in group["bbox"]
                ]
                for page, group in words.loc[
                    words["document_id"].eq(document_id)
                ].groupby("page")
            }
            evaluator = LineItemRowEvaluator()
            score["spatial_occurrence_f1"] = evaluator.spatial_f1(
                cells, source.get("items", []), page_words=page_words
            )
            score["raw_grid_spatial_occurrence_f1"] = evaluator.spatial_f1(
                cells, source.get("items", [])
            )
            score["table_region_iou"] = LineItemRowEvaluator().region_iou(
                regions, source
            )
            score["error_decomposition"] = evaluator.error_decomposition(
                cells, rows, source, page_words=page_words
            )
            scores.append(score)
            document.update(reference_json=source, row_metrics=score)
        row_f1 = sum(score["bipartite_row_f1_2d"] for score in scores) / len(scores)
        contract: dict[str, int | str | tuple[float, ...] | None] = {
            "version": 3,
            "mode": "line_items",
            "table_geometry": "predicted header and footer anchors",
            "row_grouping": "page-local geometric bands with single-anchor BIO description preservation",
        }
        if (
            self.decoder == "grouped_bio_crf"
            and (marginal_bias := line_item_span_bias(self.o_bias)) is not None
        ):
            contract.update(o_bias=self.o_bias, span_marginal_o_bias=marginal_bias)
        predictions = {
            "epoch": epoch,
            "prediction_contract": contract,
            "documents": documents,
        }
        metrics = {
            "epoch": epoch,
            "documents": len(documents),
            "bipartite_row_f1_2d": row_f1,
            "bipartite_row_f1_2d_accounting_v2": sum(
                score["bipartite_row_f1_2d_accounting_v2"] for score in scores
            )
            / len(scores),
            "spatial_occurrence_f1": sum(
                score["spatial_occurrence_f1"] for score in scores
            )
            / len(scores),
            "table_region_iou": sum(score["table_region_iou"] for score in scores)
            / len(scores),
            "error_decomposition": {
                key: sum(score["error_decomposition"][key] for score in scores)
                for key in (
                    "missed_cells",
                    "net_gross_column_swaps",
                    "header_footer_bleed",
                    "row_grouping_errors",
                )
            },
            "item_description_mean_anls": (
                sum(
                    score["item_description_mean_anls"]
                    for score in scores
                    if score["item_description_mean_anls"] is not None
                )
                / sum(
                    score["item_description_mean_anls"] is not None for score in scores
                )
                if any(
                    score["item_description_mean_anls"] is not None for score in scores
                )
                else None
            ),
            "rows": scores,
        }
        fields = pd.DataFrame(
            [
                {
                    "document_id": document["document_id"],
                    "epoch": epoch,
                    **score,
                    **score["error_decomposition"],
                }
                for document, score in zip(documents, scores, strict=True)
            ]
        )
        return predictions, fields, metrics

    def save(
        self,
        words: pd.DataFrame,
        pages: list[dict],
        artifacts: LayoutLMArtifacts,
        *,
        epoch: int,
    ) -> dict:
        """Save the same document results used by normal evaluation.

        Args:
            words: Predicted word labels and confidence scores.
            pages: Evaluated page records with source reference_json.
            artifacts: Inspection output directory.
            epoch: Model epoch used for inference.

        Returns:
            Aggregate and per-field document scores.
        """
        predictions, fields, metrics = self.inspect(words, pages, epoch=epoch)
        reports = EpochReports(artifacts.output_dir, epoch)
        artifacts.write_json(
            artifacts.output_dir / "prediction_contract.json",
            predictions["prediction_contract"],
        )
        reports.jsonl("document_predictions.jsonl", predictions["documents"])
        reports.csv("document_fields.csv", fields)
        reports.jsonl("document_metrics.jsonl", [metrics])
        return metrics
