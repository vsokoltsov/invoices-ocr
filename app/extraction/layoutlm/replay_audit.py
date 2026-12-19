"""Audit frozen evidence without changing decoder scores or cohort membership."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from app.extraction.line_item_evaluation import LineItemRowEvaluator, _decimal


@dataclass
class ReplayAudit:
    """Produce explicit evidence states for offline error inspection."""

    @staticmethod
    def cohort(
        first: list[dict],
        second: list[dict],
        first_fields: dict | None = None,
        second_fields: dict | None = None,
    ) -> dict:
        """Report common accepted IDs and incompatible split assignments."""

        def accepted(records: list[dict]) -> dict:
            """Reject duplicate IDs before building an accepted cohort."""
            result = {}
            for record in records:
                identifier = record["document_id"]
                if identifier in result:
                    raise ValueError(f"Duplicate cohort ID: {identifier}")
                result[identifier] = record
            return {
                key: value
                for key, value in result.items()
                if str(value.get("accepted", False)).lower() == "true"
            }

        left, right = accepted(first), accepted(second)
        common = set(left) & set(right)
        conflicts = sorted(
            key for key in common if left[key]["split"] != right[key]["split"]
        )
        fields_verified = bool(first_fields) and first_fields == second_fields
        support = {}
        for name, records in (("left", left), ("right", right)):
            counts = Counter()
            for key in common:
                for field, count in records[key].get("support", {}).items():
                    counts[field] += count
            support[name] = dict(counts)
        support_verified = all(
            "support" in records[key] for records in (left, right) for key in common
        ) and bool(common)
        return {
            "field_definitions": {"left": first_fields, "right": second_fields},
            "support": support,
            "support_verified": support_verified,
            "common_ids": sorted(common),
            "left_only": sorted(set(left) - set(right)),
            "right_only": sorted(set(right) - set(left)),
            "split_conflicts": conflicts,
            "field_definitions_verified": fields_verified,
            "eligible_for_gap_claim": fields_verified
            and support_verified
            and not conflicts
            and support["left"] == support["right"],
        }

    @staticmethod
    def extraction(evidence: list[dict]) -> list[dict]:
        """Classify supplied full-head evidence and retain raw OCR comparisons."""
        records = []
        for item in evidence:
            probabilities = item.get("probabilities")
            target = item.get("target_label")
            if not probabilities or target not in probabilities:
                reason = "full_head_probabilities_unavailable"
            elif item.get("split_span"):
                reason = "split_span"
            else:
                winner = max(probabilities, key=probabilities.get)
                reason = (
                    "public_O"
                    if winner == "O"
                    else "competing_field"
                    if winner != target
                    else "low_confidence"
                    if probabilities[target] < item.get("threshold", 0.35)
                    else "candidate_present"
                )
            ocr, reference = item.get("ocr_text"), item.get("reference_text")
            detail = None
            if ocr is not None and reference is not None:
                detail = {
                    "character_edits": [
                        list(operation)
                        for operation in SequenceMatcher(
                            None, str(ocr), str(reference)
                        ).get_opcodes()
                        if operation[0] != "equal"
                    ],
                    "whitespace_equal": " ".join(str(ocr).split())
                    == " ".join(str(reference).split()),
                    "decimal_equal": _decimal(ocr) is not None
                    and _decimal(ocr) == _decimal(reference),
                    "source_words": item.get("source_words"),
                    "reading_order_available": "source_words" in item,
                }
            records.append(
                {
                    **item,
                    "ocr_detail": detail,
                    "classification": reason,
                    "scoring_version": "unchanged",
                    "ocr_exact": item.get("ocr_text") == item.get("reference_text")
                    if "ocr_text" in item and "reference_text" in item
                    else None,
                }
            )
        return records

    @staticmethod
    def fragments(cells: list[dict], rows: list[dict]) -> list[dict]:
        """Trace description spans to page-local numeric bands by geometry."""
        records = []
        for index, cell in enumerate(cells):
            if cell["label"] != "items.description":
                continue
            center = (cell["bbox"][1] + cell["bbox"][3]) / 2
            bands = [
                (number, row)
                for number, row in enumerate(rows)
                if row["page"] == cell["page"]
                and any(key != "description" for key in row["fields"])
            ]
            nearest = min(
                bands,
                key=lambda pair: abs(
                    center - (pair[1]["bbox"][1] + pair[1]["bbox"][3]) / 2
                ),
                default=None,
            )
            matches = [
                number
                for number, row in enumerate(rows)
                if row["page"] == cell["page"]
                and cell["text"] in row["fields"].get("description", "")
            ]
            records.append(
                {
                    "cell_index": index,
                    "page": cell["page"],
                    "bbox": cell["bbox"],
                    "text": cell["text"],
                    "nearest_numeric_band": nearest[0] if nearest else None,
                    "text_matching_rows": matches,
                    "status": "unassigned"
                    if not matches
                    else "ambiguous_text_match"
                    if len(matches) > 1
                    else "assigned_text_match",
                }
            )
        return records


@dataclass
class RowFailureAudit:
    """Classify one-to-one value assignments independently of prediction."""

    @staticmethod
    def compare(rows: list[dict], reference: list[dict]) -> dict:
        """Retain extra and missing fields plus unmatched row indices."""
        fields = ("description", "quantity", "unit_price", "total_price")
        assignment = LineItemRowEvaluator().assign(rows, reference)
        gold = assignment["gold"]
        records = []
        for pair in assignment["pairs"]:
            i, j = pair["predicted_index"], pair["reference_index"]
            actual, expected = rows[i]["fields"], gold[j]
            records.append(
                {
                    "predicted_index": i,
                    "reference_index": j,
                    "matching_fields": pair["matching_fields"],
                    "complete": pair["complete"],
                    "extra_fields": [
                        key
                        for key in fields
                        if actual.get(key) not in (None, "")
                        and expected.get(key) in (None, "")
                    ],
                    "missing_fields": [
                        key
                        for key in fields
                        if expected.get(key) not in (None, "")
                        and actual.get(key) in (None, "")
                    ],
                    "wrong_fields": [
                        key
                        for key in fields
                        if expected.get(key) not in (None, "")
                        and actual.get(key) not in (None, "")
                        and key not in pair["matching_fields"]
                    ],
                }
            )
        return {
            "assignment": "complete_rows_then_matching_field_count",
            "pairs": records,
            "unpaired_predictions": assignment["unpaired_predictions"],
            "unpaired_references": assignment["unpaired_references"],
            "split_reference_candidates": assignment["split_reference_candidates"],
        }

    @staticmethod
    def summary(audits: list[dict]) -> dict:
        """Count each reference once and count extra fields in extra-only rows."""
        outcomes = Counter()
        extras = Counter()
        for audit in audits:
            outcomes["unassigned"] += len(audit["unpaired_references"])
            for pair in audit["pairs"]:
                failed = pair["missing_fields"] + pair["wrong_fields"]
                if pair["complete"]:
                    outcome = "complete"
                elif pair["extra_fields"] and not failed:
                    outcome = "extra_only"
                    extras.update(pair["extra_fields"])
                elif len(failed) == 1 and not pair["extra_fields"]:
                    outcome = failed[0]
                else:
                    outcome = "mixed"
                outcomes[outcome] += 1
        return {"outcomes": dict(outcomes), "extra_fields": dict(extras)}
