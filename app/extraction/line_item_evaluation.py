"""Match predicted line-item rows to annotated rows without source order hints."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from scipy.optimize import linear_sum_assignment

from app.extraction.enums import AUXILIARY_ITEM_NET_FIELDS
from app.extraction.layoutlm.line_items import LineItemRowClusterer, TableRegionDetector
from app.extraction.layoutlm.occurrence import FieldValueNormalizer


def _decimal(value: object) -> Decimal | None:
    """Normalize common numeric separators before exact decimal comparison."""
    if value is None:
        return None
    text = re.sub(r"[^0-9,.-]", "", str(value))
    if "," in text and "." in text:
        text = (
            text.replace(",", "")
            if text.rfind(".") > text.rfind(",")
            else text.replace(".", "").replace(",", ".")
        )
    elif "," in text:
        text = (
            text.replace(",", "")
            if len(text.rsplit(",", 1)[-1]) == 3
            else text.replace(",", ".")
        )
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _decimal_accounting_v2(value: object) -> Decimal | None:
    """Parse accounting negatives with the existing separator rules."""
    if value is None:
        return None
    text = str(value).strip()
    if text.endswith("-"):
        text = "-" + text[:-1]
    elif text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return _decimal(text)


@dataclass
class LineItemRowEvaluator:
    """Compute one-to-one row scores from public cell values."""

    @staticmethod
    def _snap_box(box: list[float], words: list[list[float]]) -> list[float]:
        """Use the union of OCR words mostly contained in a reference box."""
        selected = []
        for word in words:
            area = max(0.0, word[2] - word[0]) * max(0.0, word[3] - word[1])
            overlap = max(0.0, min(box[2], word[2]) - max(box[0], word[0])) * max(
                0.0, min(box[3], word[3]) - max(box[1], word[1])
            )
            if area > 0 and overlap / area >= 0.5:
                selected.append(word)
        if not selected:
            return box
        return [
            min(word[0] for word in selected),
            min(word[1] for word in selected),
            max(word[2] for word in selected),
            max(word[3] for word in selected),
        ]

    def assign(
        self,
        predicted: list[dict],
        reference: list[dict],
        decimal_parser: Callable[[object], Decimal | None] = _decimal,
    ) -> dict:
        """Assign rows by complete matches first, then correct field count."""
        gold = [
            {
                key: field.get("value") if isinstance(field, dict) else field
                for key, field in item.get("fields", {}).items()
                if key in {"description", "quantity", "unit_price", "total_price"}
            }
            for item in reference
        ]
        gold = [
            row
            for row in gold
            if any(value not in (None, "") for value in row.values())
        ]
        matching_fields = []
        scores = []
        complete = []
        for row in predicted:
            fields = row["fields"]
            field_lists = []
            matches = []
            full_matches = []
            for expected in gold:
                keys = []
                required = sum(
                    value is not None and value != "" for value in expected.values()
                )
                for key in ("quantity", "unit_price", "total_price"):
                    actual = decimal_parser(fields.get(key))
                    target = decimal_parser(expected.get(key))
                    if actual is not None and actual == target:
                        keys.append(key)
                description = fields.get("description")
                target_description = expected.get("description")
                if (
                    description
                    and target_description
                    and FieldValueNormalizer.best_anls(
                        str(description), [str(target_description)]
                    )
                    >= 0.85
                ):
                    keys.insert(0, "description")
                field_lists.append(keys)
                count = len(keys)
                matches.append(count)
                extras = any(
                    expected.get(key) in (None, "")
                    and fields.get(key) not in (None, "")
                    for key in ("description", "quantity", "unit_price", "total_price")
                )
                full_matches.append(required > 0 and count == required and not extras)
            matching_fields.append(field_lists)
            scores.append(matches)
            complete.append(full_matches)
        assigned = []
        if predicted and gold:
            exact_bonus = 4 * min(len(predicted), len(gold)) + 1
            left, right = linear_sum_assignment(
                [
                    [
                        -(score + exact_bonus * int(complete[i][j]))
                        for j, score in enumerate(row)
                    ]
                    for i, row in enumerate(scores)
                ]
            )
            assigned = [(int(i), int(j)) for i, j in zip(left, right, strict=True)]
        return {
            "gold": gold,
            "split_reference_candidates": [
                j for j in range(len(gold)) if sum(row[j] > 0 for row in scores) > 1
            ],
            "pairs": [
                {
                    "predicted_index": i,
                    "reference_index": j,
                    "matching_fields": matching_fields[i][j],
                    "complete": bool(complete[i][j]),
                }
                for i, j in assigned
            ],
            "unpaired_predictions": sorted(
                set(range(len(predicted))) - {i for i, _ in assigned}
            ),
            "unpaired_references": sorted(
                set(range(len(gold))) - {j for _, j in assigned}
            ),
        }

    def evaluate(
        self,
        predicted: list[dict],
        reference: list[dict],
        decimal_parser: Callable[[object], Decimal | None] = _decimal,
    ) -> dict:
        """Match rows by maximum correct cell count and report F1."""
        assignment = self.assign(predicted, reference, decimal_parser)
        gold = assignment["gold"]
        assigned = [
            (pair["predicted_index"], pair["reference_index"])
            for pair in assignment["pairs"]
        ]
        correct = sum(pair["complete"] for pair in assignment["pairs"])
        description_scores = [
            FieldValueNormalizer.best_anls(
                str(predicted[i]["fields"].get("description", "")),
                [str(gold[j].get("description", ""))],
            )
            for i, j in assigned
            if gold[j].get("description") not in (None, "")
        ]
        assigned_gold = {j for _, j in assigned}
        description_scores.extend(
            0.0
            for j, row in enumerate(gold)
            if row.get("description") not in (None, "") and j not in assigned_gold
        )
        accounting = self.assign(predicted, reference, _decimal_accounting_v2)
        accounting_correct = sum(pair["complete"] for pair in accounting["pairs"])
        empty = not predicted and not gold
        precision = correct / len(predicted) if predicted else float(empty)
        recall = correct / len(gold) if gold else float(empty)
        return {
            "bipartite_row_f1_2d": 2 * precision * recall / (precision + recall)
            if precision + recall
            else float(empty),
            "row_precision": precision,
            "row_recall": recall,
            "correct_rows": correct,
            "correct_rows_accounting_v2": accounting_correct,
            "bipartite_row_f1_2d_accounting_v2": (
                2 * accounting_correct / (len(predicted) + len(gold))
                if not empty
                else 1.0
            ),
            "predicted_rows": len(predicted),
            "reference_rows": len(gold),
            "item_description_mean_anls": (
                sum(description_scores) / len(description_scores)
                if description_scores
                else None
            ),
        }

    def spatial_f1(
        self,
        cells: list[dict],
        reference: list[dict],
        page_words: dict[int, list[list[float]]] | None = None,
    ) -> float:
        """Match public cell boxes on the same page with IoU at least 0.5."""
        expected = []
        for item in reference:
            for key, field in item.get("fields", {}).items():
                if key not in {"description", "quantity", "unit_price", "total_price"}:
                    continue
                if not isinstance(field, dict):
                    continue
                for page, box in zip(field.get("pages", []), field.get("bbox", [])):
                    scaled = [value * 1000 for value in box]
                    expected.append(
                        (
                            f"items.{key}",
                            page,
                            self._snap_box(scaled, page_words.get(page, []))
                            if page_words is not None
                            else scaled,
                        )
                    )
        matches = []
        for cell in cells:
            row = []
            for label, page, box in expected:
                if cell["label"] != label or cell["page"] != page:
                    row.append(0.0)
                    continue
                predicted = cell["bbox"]
                width = max(0.0, min(predicted[2], box[2]) - max(predicted[0], box[0]))
                height = max(0.0, min(predicted[3], box[3]) - max(predicted[1], box[1]))
                intersection = width * height
                area_predicted = (predicted[2] - predicted[0]) * (
                    predicted[3] - predicted[1]
                )
                area_expected = (box[2] - box[0]) * (box[3] - box[1])
                union = area_predicted + area_expected - intersection
                row.append(intersection / union if union else 0.0)
            matches.append(row)
        correct = 0
        if cells and expected:
            left, right = linear_sum_assignment(
                [[-score for score in row] for row in matches]
            )
            correct = sum(
                matches[i][j] >= 0.5 for i, j in zip(left, right, strict=True)
            )
        return 2 * correct / (len(cells) + len(expected)) if cells or expected else 1.0

    def region_iou(self, regions: list[dict], source: dict) -> float:
        """Compare page regions with unions of annotated table boxes."""
        expected: dict[int, list[list[float]]] = {}
        annotations = list(source.get("line_item_headers", {}).values())
        for item in source.get("items", []):
            annotations.extend(item.get("fields", {}).values())
        for field in annotations:
            if not isinstance(field, dict):
                continue
            for page, box in zip(field.get("pages", []), field.get("bbox", [])):
                expected.setdefault(int(page), []).append(
                    [float(value) * 1000 for value in box]
                )
        predicted = {region["page"]: region["bbox"] for region in regions}
        scores = []
        for page in expected.keys() | predicted.keys():
            boxes = expected.get(page, [])
            if not boxes or page not in predicted:
                scores.append(0.0)
                continue
            gold = [
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ]
            guess = predicted[page]
            width = max(0.0, min(gold[2], guess[2]) - max(gold[0], guess[0]))
            height = max(0.0, min(gold[3], guess[3]) - max(gold[1], guess[1]))
            intersection = width * height
            area_gold = (gold[2] - gold[0]) * (gold[3] - gold[1])
            area_guess = (guess[2] - guess[0]) * (guess[3] - guess[1])
            union = area_gold + area_guess - intersection
            scores.append(intersection / union if union else 0.0)
        return sum(scores) / len(scores) if scores else 1.0

    def error_decomposition(
        self,
        cells: list[dict],
        rows: list[dict],
        source: dict,
        page_words: dict[int, list[list[float]]] | None = None,
    ) -> dict[str, int]:
        """Count missed cells, net swaps, boundary bleed, and split rows."""

        def overlaps(cell: dict, page: int, box: list[float]) -> bool:
            """Test page identity and half-overlapping boxes."""
            if cell["page"] != page:
                return False
            guess = cell["bbox"]
            width = max(0.0, min(guess[2], box[2]) - max(guess[0], box[0]))
            height = max(0.0, min(guess[3], box[3]) - max(guess[1], box[1]))
            intersection = width * height
            union = (
                (guess[2] - guess[0]) * (guess[3] - guess[1])
                + (box[2] - box[0]) * (box[3] - box[1])
                - intersection
            )
            return bool(union and intersection / union >= 0.5)

        public = {"description", "quantity", "unit_price", "total_price"}
        gold_cells = []
        net_cells = []
        oracle_cells = []
        for item_index, item in enumerate(source.get("items", [])):
            for key, field in item.get("fields", {}).items():
                if not isinstance(field, dict):
                    continue
                values = field.get("source_values") or [field.get("value", "")]
                for index, (page, box) in enumerate(
                    zip(field.get("pages", []), field.get("bbox", []))
                ):
                    scaled = [value * 1000 for value in box]
                    record = (
                        item_index,
                        int(page),
                        self._snap_box(scaled, page_words.get(int(page), []))
                        if page_words is not None
                        else scaled,
                    )
                    if key in public:
                        gold_cells.append((f"items.{key}", *record))
                        oracle_cells.append(
                            {
                                "page": int(page),
                                "label": f"items.{key}",
                                "bbox": record[2],
                                "text": str(
                                    values[index]
                                    if index < len(values)
                                    else field.get("value", "")
                                ),
                                "confidence": 1.0,
                            }
                        )
                    elif f"items.{key}" in AUXILIARY_ITEM_NET_FIELDS:
                        net_cells.append(record)
        boundary_cells = []
        annotations = list(source.get("line_item_headers", {}).values())
        annotations.extend(source.get("subtotal", {}).values())
        for field in annotations:
            if not isinstance(field, dict):
                continue
            for page, box in zip(field.get("pages", []), field.get("bbox", [])):
                boundary_cells.append((int(page), [value * 1000 for value in box]))
        gold_item_indices = {item_index for _, item_index, _, _ in gold_cells}
        incomplete_items = set()
        missed = 0
        for label, item_index, page, box in gold_cells:
            if not any(
                cell["label"] == label and overlaps(cell, page, box) for cell in cells
            ):
                missed += 1
                incomplete_items.add(item_index)
        swaps = sum(
            any(overlaps(cell, page, box) for _, page, box in net_cells)
            for cell in cells
        )
        bleed = sum(
            any(overlaps(cell, page, box) for page, box in boundary_cells)
            for cell in cells
        )
        oracle_regions = TableRegionDetector().detect(oracle_cells, [])
        oracle_rows = LineItemRowClusterer().cluster(oracle_cells, oracle_regions)
        oracle_matches = self.evaluate(oracle_rows, source.get("items", []))[
            "correct_rows"
        ]
        row_matches = self.evaluate(rows, source.get("items", []))["correct_rows"]
        return {
            "missed_cells": missed,
            "net_gross_column_swaps": swaps,
            "header_footer_bleed": bleed,
            "row_grouping_errors": max(
                0,
                min(oracle_matches, len(gold_item_indices - incomplete_items))
                - row_matches,
            ),
        }
