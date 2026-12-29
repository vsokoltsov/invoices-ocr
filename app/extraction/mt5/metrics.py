"""Reference-free prediction merging and mT5 invoice body DoD metrics."""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from app.aggregates.mt5.params import MT5CheckpointMetric
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.occurrence import FieldValueNormalizer

SCALAR_FIELDS = (
    "invoice.invoice_date",
    "invoice.invoice_number",
    "subtotal.total",
    "subtotal.tax",
)
PARTY_FIELDS = (
    "invoice.client_name",
    "invoice.seller_name",
    "invoice.client_address",
    "invoice.seller_address",
)
BODY_FIELDS = tuple(FIELD_TO_ENTITY)
MT5_BODY_METRIC_CONTRACT = "mt5_body_v2"


def whitespace(value: str | None) -> str:
    """Collapse whitespace runs without changing case or punctuation."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def merge_page_chunk_predictions(
    chunks_by_document: Mapping[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Select the highest-confidence non-null field prediction across chunks.

    This merge reads only parsed chunk predictions and confidence scores. It
    does not inspect reference annotations.

    Args:
        chunks_by_document: Document ID mapped to parsed chunk prediction records.
            Each record contains schema_valid, values, and field_scores.

    Returns:
        Document ID mapped to merged schema_valid, values, and field_scores.
    """
    merged: dict[str, dict[str, Any]] = {}
    for document_id, chunks in chunks_by_document.items():
        schema_valid = bool(chunks) and all(
            bool(chunk.get("schema_valid")) for chunk in chunks
        )
        values: dict[str, str | None] = {field: None for field in BODY_FIELDS}
        scores: dict[str, float] = {}
        for field in BODY_FIELDS:
            best_score = float("-inf")
            best_value = None
            for chunk in chunks:
                if not chunk.get("schema_valid"):
                    continue
                value = chunk.get("values", {}).get(field)
                if value is None:
                    continue
                score = float(chunk.get("field_scores", {}).get(field, 0.0))
                if score > best_score:
                    best_score = score
                    best_value = value
            values[field] = best_value
            if best_value is not None:
                scores[field] = best_score
        failure_reason = min(
            (
                chunk["schema_failure_reason"]
                for chunk in chunks
                if not chunk.get("schema_valid") and chunk.get("schema_failure_reason")
            ),
            default=None,
        )
        merged[document_id] = {
            "schema_valid": schema_valid,
            "schema_failure_reason": failure_reason,
            "values": values,
            "field_scores": scores,
        }
    return merged


@dataclass(frozen=True)
class MT5EvaluationResult:
    """Store mT5 invoice body DoD metrics and validation history values."""

    loss: float
    score: float
    schema_validity_rate: float
    whitespace_document_accuracy: float
    normalized_document_accuracy: float
    scalar_fields_normalized_accuracy: float
    party_fields_mean_anls: float
    ungrounded_digit_hallucination_rate: float
    missing_field_rate_mean: float
    mt5_body_hybrid: float
    entity_precision: float
    entity_recall: float
    entity_f1: float
    entity_report: dict[str, dict[str, float | int]]
    train_val_vendor_overlap: float = 0.0
    reference_leakage_in_inference: int = 0
    ocr_repair_vs_hallucination: dict[str, int] = dataclass_field(default_factory=dict)
    spatial_party_disambiguation: dict[str, float | int] = dataclass_field(
        default_factory=dict
    )
    per_field: dict[str, dict[str, float | int]] = dataclass_field(default_factory=dict)
    metric_contract: str = MT5_BODY_METRIC_CONTRACT
    generation_evaluated: bool = True
    schema_failure_counts: dict[str, int] = dataclass_field(default_factory=dict)
    missing_field_rate_micro: float = 0.0

    @property
    def scalars(self) -> dict[str, float]:
        """Return flat numeric values for training history."""
        return {
            "entity_precision": self.entity_precision,
            "entity_recall": self.entity_recall,
            "entity_f1": self.entity_f1,
            "schema_validity_rate": self.schema_validity_rate,
            "whitespace_document_accuracy": self.whitespace_document_accuracy,
            "normalized_document_accuracy": self.normalized_document_accuracy,
            "scalar_fields_normalized_accuracy": (
                self.scalar_fields_normalized_accuracy
            ),
            "party_fields_mean_anls": self.party_fields_mean_anls,
            "ungrounded_digit_hallucination_rate": (
                self.ungrounded_digit_hallucination_rate
            ),
            "missing_field_rate_mean": self.missing_field_rate_mean,
            "missing_field_rate_micro": self.missing_field_rate_micro,
            "mt5_body_hybrid": self.mt5_body_hybrid,
        }


def _reference_json(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Decode a record's reference JSON mapping when present."""
    if not record:
        return {}
    source = record.get("reference_json")
    if isinstance(source, str):
        source = json.loads(source)
    return source if isinstance(source, dict) else {}


def _annotation(reference: Mapping[str, Any], field: str) -> Any:
    current: Any = reference
    for part in field.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _truth(
    reference: Mapping[str, Any], field: str
) -> tuple[bool, str | None, list[str]]:
    annotation = _annotation(reference, field)
    if not isinstance(annotation, Mapping):
        return False, None, []
    value = annotation.get("value")
    if value is None or str(value) == "":
        return False, None, []
    accepted = annotation.get("source_values")
    values = (
        [str(item) for item in accepted if item not in (None, "")]
        if isinstance(accepted, list)
        else []
    )
    if not values:
        values = [str(value)]
    return True, str(value), list(dict.fromkeys(values))


def _digits(value: str | None) -> str:
    return "".join(char for char in (value or "") if char.isdigit())


def _ocr_data_words(ocr_data: Any) -> list[str]:
    """Extract word text from a DocILE-shaped OCR JSON mapping."""
    if isinstance(ocr_data, str):
        try:
            ocr_data = json.loads(ocr_data)
        except json.JSONDecodeError:
            return []
    if not isinstance(ocr_data, dict):
        return []
    pages = ocr_data.get("pages")
    if not isinstance(pages, list):
        return []
    words: list[str] = []
    for page in pages:
        if not isinstance(page, Mapping):
            continue
        for block in page.get("blocks", []) or []:
            if not isinstance(block, Mapping):
                continue
            for line in block.get("lines", []) or []:
                if not isinstance(line, Mapping):
                    continue
                for word in line.get("words", []) or []:
                    if not isinstance(word, Mapping):
                        continue
                    text = word.get("value", word.get("text"))
                    if isinstance(text, str) and text.strip():
                        words.append(text)
    return words


def _ungrounded(prediction: str | None, source_digits: str) -> bool:
    """Check if a prediction token has a digit sequence absent from the OCR."""
    tokens = [
        digits for token in (prediction or "").split() if (digits := _digits(token))
    ]
    return bool(tokens) and any(digits not in source_digits for digits in tokens)


def _is_whitespace_match(
    prediction: str | None, accepted: list[str], present: bool, returned: bool
) -> bool:
    if not present and not returned:
        return True
    if not present or not returned:
        return False
    return any(whitespace(prediction) == whitespace(value) for value in accepted)


def compute_mt5_body_metrics(
    merged: Mapping[str, Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    *,
    epoch: int,
    split: str,
    checkpoint_metric: MT5CheckpointMetric | str = MT5CheckpointMetric.MT5_BODY_HYBRID,
) -> tuple[MT5EvaluationResult, dict[str, Any]]:
    """Compute DoD metrics and diagnostic rows for merged document predictions."""
    metric = MT5CheckpointMetric(checkpoint_metric)
    documents = sorted(merged)
    field_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    per_entity_counts = {
        FIELD_TO_ENTITY[field]: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        for field in BODY_FIELDS
    }
    missing_counts = {field: 0 for field in BODY_FIELDS}
    present_counts = {field: 0 for field in BODY_FIELDS}
    scalar_accuracy: dict[str, list[bool]] = {field: [] for field in SCALAR_FIELDS}
    party_anls: dict[str, list[float]] = {field: [] for field in PARTY_FIELDS}
    anchored_prediction_fields = 0
    hallucinated_fields = 0
    repaired = 0
    copied_verbatim = 0
    frozen_mismatches = 0
    client_as_seller = 0
    seller_as_client = 0
    schema_valid_count = 0
    schema_failure_counts: Counter[str] = Counter()
    document_whitespace_count = 0
    document_normalized_count = 0

    for document_id in documents:
        prediction = merged[document_id]
        record = records_by_id.get(document_id, {})
        reference = _reference_json(record)
        values = prediction.get("values", {})
        schema_valid = bool(prediction.get("schema_valid"))
        schema_failure_reason = prediction.get("schema_failure_reason")
        if schema_valid:
            schema_valid_count += 1
        elif isinstance(schema_failure_reason, str):
            schema_failure_counts[schema_failure_reason] += 1
        page_words = [
            word for page in record.get("pages", []) for word in page.get("words", [])
        ]
        if not page_words:
            page_words = [
                word
                for word in record.get("text_with_boxes", [])
                if isinstance(word, dict)
            ]
            source_text = " ".join(str(word.get("text", "")) for word in page_words)
        else:
            source_text = " ".join(str(word) for word in page_words)
        ocr_words = _ocr_data_words(record.get("ocr_data"))
        if ocr_words:
            source_text = " ".join(ocr_words)
        source_digits = _digits(source_text)
        ocr_spans = record.get("ocr_span_text", {})
        doc_whitespace = True
        doc_normalized = True
        for field in BODY_FIELDS:
            entity = FIELD_TO_ENTITY[field]
            present, expected, accepted = _truth(reference, field)
            raw_prediction = values.get(field)
            returned = raw_prediction is not None and raw_prediction != ""
            actual = str(raw_prediction) if returned else None
            if present:
                present_counts[field] += 1
            if present and not returned:
                missing_counts[field] += 1
            ws_match = _is_whitespace_match(actual, accepted, present, returned)
            exact_match = (
                actual in accepted
                if present and returned
                else (not present and not returned)
            )
            normalized_match = FieldValueNormalizer.is_normalized_match(
                field,
                actual,
                accepted,
                present=present,
                returned=returned,
            )
            anls = FieldValueNormalizer.best_anls(actual, accepted)
            if not present and not returned:
                anls = 1.0
            if not present and returned:
                anls = 0.0
            status = "absent"
            if present:
                status = (
                    "correct"
                    if exact_match
                    else ("incorrect" if returned else "missing")
                )
            elif returned:
                status = "unexpected"
            doc_whitespace = doc_whitespace and ws_match
            doc_normalized = doc_normalized and normalized_match
            if field in scalar_accuracy:
                scalar_accuracy[field].append(normalized_match)
            if field in party_anls:
                party_anls[field].append(anls)

            counts = per_entity_counts[entity]
            if returned:
                anchored_prediction_fields += 1
                if present:
                    counts["support"] += 1
            elif present:
                counts["support"] += 1
            if present and returned:
                if normalized_match:
                    counts["tp"] += 1
                else:
                    counts["fp"] += 1
                    counts["fn"] += 1
            elif returned and not present:
                counts["fp"] += 1
            elif present and not returned:
                counts["fn"] += 1
            ungrounded_digits = returned and _ungrounded(actual, source_digits)
            if ungrounded_digits:
                hallucinated_fields += 1

            ocr_span = ocr_spans.get(field)
            if present and isinstance(ocr_span, str) and ocr_span.strip():
                if whitespace(ocr_span) != whitespace(expected):
                    frozen_mismatches += 1
                    if ws_match:
                        repaired += 1
                    elif actual is not None and whitespace(actual) == whitespace(
                        ocr_span
                    ):
                        copied_verbatim += 1
            if present and returned and status != "absent":
                if (
                    field == "invoice.seller_name"
                    and actual is not None
                    and whitespace(actual).casefold()
                    == whitespace(
                        _truth(reference, "invoice.client_name")[1]
                    ).casefold()
                    and _truth(reference, "invoice.client_name")[1] != expected
                ):
                    client_as_seller += 1
                if (
                    field == "invoice.client_name"
                    and actual is not None
                    and whitespace(actual).casefold()
                    == whitespace(
                        _truth(reference, "invoice.seller_name")[1]
                    ).casefold()
                    and _truth(reference, "invoice.seller_name")[1] != expected
                ):
                    seller_as_client += 1

            row = {
                "document_id": document_id,
                "split": split,
                "epoch": epoch,
                "field": field,
                "label": entity,
                "reference_value": expected,
                "accepted_reference_values": json.dumps(accepted, ensure_ascii=False),
                "predicted_value": actual,
                "expected": present,
                "returned": returned,
                "exact_match": exact_match,
                "whitespace_match": ws_match,
                "normalized_match": normalized_match,
                "schema_valid": schema_valid,
                "schema_failure_reason": schema_failure_reason,
                "ungrounded_digits": ungrounded_digits,
                "fuzzy_match": None,
                "anls": anls,
                "status": status,
                "candidate_count": 0,
                "candidate_recovered": False,
                "occurrences_available": False,
                "true_positives": int(present and returned and normalized_match),
                "false_positives": int(returned and not (present and normalized_match)),
                "false_negatives": int(present and not (returned and normalized_match)),
            }
            field_rows.append(row)
            if status in {"missing", "incorrect", "unexpected"} or ungrounded_digits:
                if ungrounded_digits:
                    error_type = "hallucinated_ungrounded_digits"
                elif status == "missing":
                    error_type = "missing_prediction"
                elif (
                    isinstance(ocr_span, str)
                    and ocr_span.strip()
                    and whitespace(ocr_span) != whitespace(expected)
                ):
                    error_type = "frozen_ocr_not_repaired"
                else:
                    error_type = "model_or_boundary_error"
                error_rows.append(
                    {
                        "document_id": document_id,
                        "split": split,
                        "epoch": epoch,
                        "field": field,
                        "label": entity,
                        "error_type": error_type,
                        "status": status,
                        "predicted_value": actual,
                        "reference_value": expected,
                    }
                )
        document_whitespace_count += doc_whitespace
        document_normalized_count += doc_normalized

    def safe_mean(values: list[float]) -> float:
        """Return zero when the cohort has no scores for a field."""
        return sum(values) / len(values) if values else 0.0

    n_docs = len(documents)
    whitespace_doc_accuracy = document_whitespace_count / n_docs if n_docs else 0.0
    normalized_doc_accuracy = document_normalized_count / n_docs if n_docs else 0.0
    schema_validity_rate = schema_valid_count / n_docs if n_docs else 0.0
    scalar_acc = safe_mean(
        [safe_mean(list(map(float, scalar_accuracy[field]))) for field in SCALAR_FIELDS]
    )
    party_anls_mean = safe_mean(
        [safe_mean(party_anls[field]) for field in PARTY_FIELDS]
    )
    missing_rate = safe_mean(
        [
            missing_counts[field] / present_counts[field]
            if present_counts[field]
            else 0.0
            for field in BODY_FIELDS
        ]
    )
    total_present = sum(present_counts.values())
    missing_rate_micro = (
        sum(missing_counts.values()) / total_present if total_present else 0.0
    )
    hallucination_rate = (
        hallucinated_fields / anchored_prediction_fields
        if anchored_prediction_fields
        else 0.0
    )
    hybrid = (
        0.30 * normalized_doc_accuracy
        + 0.20 * whitespace_doc_accuracy
        + 0.20 * scalar_acc
        + 0.20 * party_anls_mean
        + 0.10 * schema_validity_rate
        - 0.20 * hallucination_rate
    )

    entity_report: dict[str, dict[str, float | int]] = {}
    for entity, counts in per_entity_counts.items():
        precision = (
            counts["tp"] / (counts["tp"] + counts["fp"])
            if (counts["tp"] + counts["fp"])
            else 0.0
        )
        recall = (
            counts["tp"] / (counts["tp"] + counts["fn"])
            if (counts["tp"] + counts["fn"])
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        entity_report[entity] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": count_support(counts),
        }
    total_tp = sum(item["tp"] for item in per_entity_counts.values())
    total_fp = sum(item["fp"] for item in per_entity_counts.values())
    total_fn = sum(item["fn"] for item in per_entity_counts.values())
    total_support = sum(count["support"] for count in per_entity_counts.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    )
    entity_report["micro avg"] = {
        "precision": micro_p,
        "recall": micro_r,
        "f1-score": micro_f1,
        "support": total_support,
    }
    entity_report["macro avg"] = {
        "precision": safe_mean(
            [entity_report[FIELD_TO_ENTITY[f]]["precision"] for f in BODY_FIELDS]
        ),
        "recall": safe_mean(
            [entity_report[FIELD_TO_ENTITY[f]]["recall"] for f in BODY_FIELDS]
        ),
        "f1-score": safe_mean(
            [entity_report[FIELD_TO_ENTITY[f]]["f1-score"] for f in BODY_FIELDS]
        ),
        "support": total_support,
    }
    weights = [entity_report[FIELD_TO_ENTITY[f]]["support"] for f in BODY_FIELDS]
    weight_total = sum(weights) or 1
    entity_report["weighted avg"] = {
        "precision": sum(
            entity_report[FIELD_TO_ENTITY[f]]["precision"] * weight
            for f, weight in zip(BODY_FIELDS, weights, strict=True)
        )
        / weight_total,
        "recall": sum(
            entity_report[FIELD_TO_ENTITY[f]]["recall"] * weight
            for f, weight in zip(BODY_FIELDS, weights, strict=True)
        )
        / weight_total,
        "f1-score": sum(
            entity_report[FIELD_TO_ENTITY[f]]["f1-score"] * weight
            for f, weight in zip(BODY_FIELDS, weights, strict=True)
        )
        / weight_total,
        "support": total_support,
    }

    per_field: dict[str, dict[str, float | int]] = {}
    for field in BODY_FIELDS:
        rows = [row for row in field_rows if row["field"] == field]
        field_entity = FIELD_TO_ENTITY[field]
        counts = per_entity_counts[field_entity]
        per_field[field] = {
            "expected": present_counts[field],
            "missing": missing_counts[field],
            "missing_rate": missing_counts[field] / present_counts[field]
            if present_counts[field]
            else 0.0,
            "whitespace_accuracy": safe_mean(
                [1.0 if row["whitespace_match"] else 0.0 for row in rows]
            ),
            "normalized_accuracy": safe_mean(
                [1.0 if row["normalized_match"] else 0.0 for row in rows]
            ),
            "anls": safe_mean([float(row["anls"]) for row in rows]),
            "precision": entity_report[field_entity]["precision"],
            "recall": entity_report[field_entity]["recall"],
            "f1-score": entity_report[field_entity]["f1-score"],
            "support": count_support(counts),
        }

    score = {
        MT5CheckpointMetric.MT5_BODY_HYBRID: hybrid,
        MT5CheckpointMetric.NORMALIZED_DOCUMENT_ACCURACY: normalized_doc_accuracy,
        MT5CheckpointMetric.WHITESPACE_DOCUMENT_ACCURACY: whitespace_doc_accuracy,
    }[metric]
    result = MT5EvaluationResult(
        loss=0.0,
        score=score,
        schema_validity_rate=schema_validity_rate,
        whitespace_document_accuracy=whitespace_doc_accuracy,
        normalized_document_accuracy=normalized_doc_accuracy,
        scalar_fields_normalized_accuracy=scalar_acc,
        party_fields_mean_anls=party_anls_mean,
        ungrounded_digit_hallucination_rate=hallucination_rate,
        missing_field_rate_mean=missing_rate,
        missing_field_rate_micro=missing_rate_micro,
        mt5_body_hybrid=hybrid,
        entity_precision=micro_p,
        entity_recall=micro_r,
        entity_f1=micro_f1,
        entity_report=entity_report,
        ocr_repair_vs_hallucination={
            "frozen_ocr_mismatch_fields": frozen_mismatches,
            "repaired_to_exact_gold": repaired,
            "copied_verbatim_from_ocr": copied_verbatim,
            "hallucinated_ungrounded_digits": hallucinated_fields,
        },
        spatial_party_disambiguation={
            "client_as_seller_swaps": client_as_seller,
            "seller_as_client_swaps": seller_as_client,
            "client_name_anls": safe_mean(party_anls["invoice.client_name"]),
            "seller_name_anls": safe_mean(party_anls["invoice.seller_name"]),
            "client_name_normalized_accuracy": safe_mean(
                [
                    1.0 if row["normalized_match"] else 0.0
                    for row in field_rows
                    if row["field"] == "invoice.client_name"
                ]
            ),
            "seller_name_normalized_accuracy": safe_mean(
                [
                    1.0 if row["normalized_match"] else 0.0
                    for row in field_rows
                    if row["field"] == "invoice.seller_name"
                ]
            ),
        },
        per_field=per_field,
        schema_failure_counts=dict(schema_failure_counts),
    )
    return result, {
        "document_fields": field_rows,
        "entity_errors": error_rows,
        "per_entity": entity_report,
        "documents": n_docs,
        "split": split,
        "epoch": epoch,
    }


def count_support(counts: Mapping[str, int]) -> int:
    """Return gold field occurrences for an entity."""
    return int(counts["tp"] + counts["fn"])
