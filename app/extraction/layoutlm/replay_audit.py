"""Audit frozen evidence without changing decoder scores or cohort membership."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from scipy.optimize import linear_sum_assignment

from app.extraction.layoutlm.occurrence import FieldValueNormalizer
from app.extraction.line_item_evaluation import _decimal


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
        gold = [
            {
                key: value.get("value") if isinstance(value, dict) else value
                for key, value in row.get("fields", {}).items()
                if key in fields
            }
            for row in reference
        ]
        gold = [
            row
            for row in gold
            if any(value not in (None, "") for value in row.values())
        ]

        def matches(actual: dict, expected: dict, key: str) -> bool:
            """Use the unchanged evaluator value comparison."""
            left, right = actual.get(key), expected.get(key)
            if left in (None, "") or right in (None, ""):
                return False
            if key == "description":
                return FieldValueNormalizer.best_anls(str(left), [str(right)]) >= 0.85
            return _decimal(left) is not None and _decimal(left) == _decimal(right)

        scores = [
            [
                sum(matches(row["fields"], expected, key) for key in fields)
                for expected in gold
            ]
            for row in rows
        ]
        assigned = []
        if rows and gold:
            left, right = linear_sum_assignment(
                [[-score for score in row] for row in scores]
            )
            assigned = [(int(i), int(j)) for i, j in zip(left, right, strict=True)]
        records = []
        for i, j in assigned:
            actual, expected = rows[i]["fields"], gold[j]
            records.append(
                {
                    "predicted_index": i,
                    "reference_index": j,
                    "matching_fields": [
                        key for key in fields if matches(actual, expected, key)
                    ],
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
                        and not matches(actual, expected, key)
                    ],
                }
            )
        return {
            "assignment": "maximum_matching_field_count",
            "pairs": records,
            "unpaired_predictions": sorted(
                set(range(len(rows))) - {i for i, _ in assigned}
            ),
            "unpaired_references": sorted(
                set(range(len(gold))) - {j for _, j in assigned}
            ),
            "split_reference_candidates": [
                j
                for j in range(len(gold))
                if sum(scores[i][j] > 0 for i in range(len(rows))) > 1
            ],
        }
