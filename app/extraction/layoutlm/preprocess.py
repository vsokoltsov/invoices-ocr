from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    AUXILIARY_GROUPED_FIELDS,
)
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.preprocess import DataFramePipeline, DecodeDocuments, DocumentStep


class BoxGeometry:
    """Validate normalized boxes and measure OCR word coverage."""

    @staticmethod
    def validate_box(value, epsilon: float = 0.0):
        """Validate one normalized box.

        Args:
            value: Four coordinates in x0, y0, x1, y1 order.

        Returns:
            A finite NumPy box with positive width and height.

        Raises:
            ValueError: Coordinates are invalid or outside the page.
        """
        box = np.asarray(value, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"Invalid box: {value}")
        if epsilon > 0 and np.all((-epsilon <= box) & (box <= 1 + epsilon)):
            box = np.clip(box, 0, 1)
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"Invalid normalized coordinates: {value}")
        return box

    @staticmethod
    def box_area(box):
        """Calculate the area of a validated normalized box.

        Args:
            box: Valid coordinates in x0, y0, x1, y1 order.

        Returns:
            Box width multiplied by box height.
        """
        return float((box[2] - box[0]) * (box[3] - box[1]))

    @staticmethod
    def word_coverage(word_box, annotation_box):
        """Calculate the fraction of a word box covered by an annotation.

        Args:
            word_box: Valid OCR word box.
            annotation_box: Valid reference annotation box.

        Returns:
            Intersection area divided by word area.
        """
        top_left = np.maximum(word_box[:2], annotation_box[:2])
        bottom_right = np.minimum(word_box[2:], annotation_box[2:])
        intersection = np.maximum(bottom_right - top_left, 0).prod()
        return float(intersection / np.prod(word_box[2:] - word_box[:2]))


@dataclass
class CollectAnnotations(DocumentStep):
    """Select and validate annotation occurrences for the configured fields.

    Attributes:
        fields: Mapping from invoice field paths to entity names.
    """

    fields: Mapping[str, str]
    auxiliary_fields: frozenset[str] = frozenset()
    allow_unmatched_annotations: bool = False
    clamp_box_epsilon: float = 0.0
    output_column = "annotations"

    def process(self, row: pd.Series) -> list[dict]:
        """Read annotation boxes without changing their contents.

        Args:
            row: A document with decoded annotations and page metadata.

        Returns:
            Selected field occurrences with validated boxes and page indices.

        Raises:
            ValueError: An annotation page, box, or occurrence count is invalid.
        """
        page_count = int(row.json_data["metadata"]["page_count"])
        annotations = []
        for field, entity in self.fields.items():
            if field.startswith("items."):
                candidates = [
                    item.get("fields", {}).get(field.removeprefix("items."))
                    for item in row.json_data.get("items", [])
                ]
            else:
                annotation = row.json_data
                for key in field.split("."):
                    annotation = annotation.get(key)
                    if annotation is None:
                        break
                candidates = [annotation]
            for annotation in candidates:
                if annotation is None:
                    continue
                if len(annotation["pages"]) != len(annotation["bbox"]):
                    raise ValueError(f"Annotation lengths differ: {field}")
                for page, box in zip(
                    annotation["pages"], annotation["bbox"], strict=True
                ):
                    page = int(page)
                    if not 0 <= page < page_count:
                        raise ValueError(f"Invalid annotation page: {page}")
                    annotations.append(
                        {
                            "field": entity,
                            "optional": field in self.auxiliary_fields,
                            "priority": int(field in self.auxiliary_fields),
                            "page": page,
                            "box": BoxGeometry.validate_box(
                                box, self.clamp_box_epsilon
                            ),
                        }
                    )
        return annotations


@dataclass
class AssignWords(DocumentStep):
    """Assign words by rounded coverage, then prefer smaller annotation boxes.

    Attributes:
        min_coverage: Minimum fraction of a word covered by an annotation.
        independent_fields: Select an owner for each field instead of one overall.
    """

    min_coverage: float
    independent_fields: bool = False
    classifier_mode: ClassifierMode | None = None
    layout: FieldHeadLayout | None = None
    allow_unmatched_annotations: bool = False
    clamp_box_epsilon: float = 0.0
    output_column = "assignment"

    def process(self, row: pd.Series) -> tuple[dict, set]:
        """Select one annotation per word, or one per field in independent mode.

        Args:
            row: Document with selected annotations and OCR words.

        Returns:
            Words grouped by page and IDs of annotations matched by OCR.

        Raises:
            ValueError: A word has invalid coordinates or an invalid page.
        """
        mode = ClassifierMode.resolve(self.classifier_mode, self.independent_fields)
        layout = self.layout
        if mode == ClassifierMode.GROUPED and layout is None:
            schema = InvoiceLabelSchema(
                {
                    annotation["field"]: annotation["field"]
                    for annotation in row.annotations
                }
            )
            layout = FieldHeadLayout.from_schema(schema, mode)
        words_by_page = defaultdict(list)
        matched = set()
        page_count = int(row.json_data["metadata"]["page_count"])
        for word in sorted(row.text_with_boxes, key=lambda word: word["start"]):
            if not word["text"].strip():
                continue
            page = int(word["page"])
            if not 0 <= page < page_count:
                raise ValueError(f"Invalid OCR page: {page}")
            box = BoxGeometry.validate_box(word["bbox"], self.clamp_box_epsilon)
            matches = []
            for annotation_id, annotation in enumerate(row["annotations"]):
                if annotation["page"] != page:
                    continue

                coverage = BoxGeometry.word_coverage(box, annotation["box"])
                if coverage >= self.min_coverage:
                    matches.append(
                        {
                            "annotation_id": annotation_id,
                            "coverage": coverage,
                            "area": BoxGeometry.box_area(annotation["box"]),
                        }
                    )

            owner: int | None = None
            owners: dict[str, int] = {}
            owners_by_head: dict[int, int] = {}
            if matches:
                primary_matches = [
                    match
                    for match in matches
                    if not row.annotations[match["annotation_id"]].get(
                        "optional", False
                    )
                ]
                if primary_matches:
                    matches = primary_matches
                ranked = sorted(
                    matches,
                    key=lambda match: (
                        row.annotations[match["annotation_id"]].get("priority", 0),
                        -round(match["coverage"], 1),
                        match["area"],
                        match["annotation_id"],
                    ),
                )
                if mode == ClassifierMode.INDEPENDENT:
                    for match in ranked:
                        annotation_id = match["annotation_id"]
                        field = row.annotations[annotation_id]["field"]
                        owners.setdefault(field, annotation_id)
                elif layout is not None and mode == ClassifierMode.GROUPED:
                    for match in ranked:
                        annotation_id = match["annotation_id"]
                        entity = row.annotations[annotation_id]["field"]
                        owners_by_head.setdefault(
                            layout.head_for_entity(entity), annotation_id
                        )
                owner = ranked[0]["annotation_id"]
                if mode == ClassifierMode.SINGLE:
                    selected = {owner}
                else:
                    selected = set(owners.values()) | set(owners_by_head.values())
                matched.update(selected)

            words_by_page[page].append(
                {
                    "text": word["text"],
                    "box": (box * 1000).astype(np.int64).tolist(),
                    "owner": owner,
                    **(
                        {"owners": owners} if mode == ClassifierMode.INDEPENDENT else {}
                    ),
                    **(
                        {"owners_by_head": owners_by_head}
                        if mode == ClassifierMode.GROUPED
                        else {}
                    ),
                }
            )
        return dict(words_by_page), matched


@dataclass
class ValidateMatches(DocumentStep):
    """Reject unmatched annotations and documents without OCR words."""

    allow_unmatched_annotations: bool = False
    clamp_box_epsilon: float = 0.0
    output_column = "matched_pages"

    def process(self, row: pd.Series) -> dict:
        """Reject annotations that received no words after owner selection.

        An unmatched box that contains a selected box is reported as superseded.
        It still rejects the document.

        Args:
            row: Document with selected annotations and word assignments.

        Returns:
            Validated words grouped by page.

        Raises:
            ValueError: An annotation has no OCR match, or no words exist.
        """
        words_by_page, matched = row.assignment
        if not words_by_page:
            raise ValueError("Document has no OCR words")

        if self.allow_unmatched_annotations:
            return words_by_page

        issues = []
        for annotation_id, annotation in enumerate(row["annotations"]):
            if annotation_id in matched:
                continue
            if annotation.get("optional", False):
                continue

            is_superseded = False

            for matched_id in matched:
                selected = row["annotations"][matched_id]

                if selected["page"] != annotation["page"]:
                    continue

                # Measure how much of the selected box lies in this box.
                containment = BoxGeometry.word_coverage(
                    selected["box"],
                    annotation["box"],
                )

                if containment > 0.8:
                    is_superseded = True
                    break

            reason = (
                "superseded_by_nested_annotation"
                if is_superseded
                else "annotation_without_assigned_words"
            )
            issues.append(
                f"{reason}: {annotation['field']} (annotation_id={annotation_id})"
            )

        if issues:
            raise ValueError("; ".join(issues))

        return words_by_page


@dataclass
class CreatePages(DocumentStep):
    """Convert validated word assignments into LayoutLM page records.

    Attributes:
        label2id: Mapping from BIO label names to integer targets.
        independent_fields: Export one label sequence per field.
        fields: Entity names in classifier head order.
    """

    label2id: dict[str, int]
    independent_fields: bool = False
    fields: tuple[str, ...] = ()
    classifier_mode: ClassifierMode | None = None
    layout: FieldHeadLayout | None = None
    output_column = "pages"

    def process(self, row: pd.Series) -> list[dict]:
        """Create page records with OCR words, integer boxes, and BIO labels.

        Args:
            row: Document with validated page words and source annotations.

        Returns:
            One training record per page with OCR words. Independent labels have
            shape [fields, words]; field_order stores the ordered entity names.
        """
        mode = ClassifierMode.resolve(self.classifier_mode, self.independent_fields)
        layout = self.layout
        if mode == ClassifierMode.GROUPED and layout is None:
            entities = self.fields or tuple(
                label[2:]
                for label in sorted(self.label2id, key=self.label2id.__getitem__)
                if label.startswith("B-")
            )
            schema = InvoiceLabelSchema({entity: entity for entity in entities})
            layout = FieldHeadLayout.from_schema(schema, mode)

        records = []
        for page, words in sorted(row.matched_pages.items()):
            record = {
                "document_id": row.document_id,
                "pdf_path": str(row.pdf_path),
                "page": page,
                "words": [word["text"] for word in words],
                "boxes": [word["box"] for word in words],
                "reference_json": row.json_data,
            }
            if mode == ClassifierMode.INDEPENDENT:
                record["field_order"] = list(self.fields)
                record["labels"] = [
                    self._targets(
                        [word["owners"].get(entity) for word in words], row.annotations
                    )
                    for entity in self.fields
                ]
            elif layout is not None and mode == ClassifierMode.GROUPED:
                record["head_groups"] = [list(group) for group in layout.groups]
                record["label2id"] = self.label2id
                record["labels"] = [
                    self._targets(
                        [word["owners_by_head"].get(head) for word in words],
                        row.annotations,
                    )
                    for head in range(layout.num_heads)
                ]
            else:
                record["labels"] = self._targets(
                    [word["owner"] for word in words], row.annotations
                )
            records.append(record)
        return records

    def _targets(self, owners: list[int | None], annotations: list[dict]) -> list[int]:
        """Start a new BIO span whenever the annotation owner changes."""
        targets = []
        previous_owner = None
        for owner in owners:
            label = "O"
            if owner is not None:
                prefix = "I" if owner == previous_owner else "B"
                label = f"{prefix}-{annotations[owner]['field']}"
            targets.append(self.label2id[label])
            previous_owner = owner
        return targets


class InvoicePreprocessor(BoxGeometry):
    """Run annotation matching and validation steps to create page labels."""

    def __init__(
        self,
        fields: Mapping[str, str],
        label2id: dict[str, int] | None = None,
        min_coverage: float = 0.5,
        independent_fields: bool = False,
        classifier_mode: ClassifierMode | None = None,
        grouped_schema_version: int = 3,
        injected_auxiliary_fields: frozenset[str] | None = None,
        allow_unmatched_annotations: bool = False,
        clamp_box_epsilon: float = 0.0,
    ) -> None:
        """Configure field selection and word matching.

        Args:
            fields: Mapping from invoice field paths to entity names.
            label2id: Optional BIO label IDs; None uses the field schema.
            min_coverage: Required annotation coverage of each OCR word.
            independent_fields: Keep overlapping membership across field heads.
            classifier_mode: Head layout. When set, it overrides independent_fields.
                None selects the layout from independent_fields.
            grouped_schema_version: Version that determines grouped head membership
                and the auxiliary field paths inferred from the schema.
            injected_auxiliary_fields: Auxiliary field paths used in grouped
                supervision. None infers them from the schema. An empty set
                marks no fields as auxiliary.

        Raises:
            ValueError: Coverage or label mappings are invalid.
        """
        if not 0 < min_coverage <= 1:
            raise ValueError("min_coverage must be greater than zero and at most one")
        schema = InvoiceLabelSchema(
            dict(fields), grouped_schema_version, injected_auxiliary_fields
        )
        self.field_to_entity = schema.field_to_entity
        self.label2id = dict(schema.label2id if label2id is None else label2id)
        if set(schema.labels) - self.label2id.keys():
            raise ValueError("label2id must include O and B/I labels for every field")
        self.classifier_mode = ClassifierMode.resolve(
            classifier_mode, independent_fields
        )
        self.layout = FieldHeadLayout.from_schema(schema, self.classifier_mode)
        self.grouped_schema_version = grouped_schema_version
        self.independent_fields = self.layout.is_multi_head
        if self.independent_fields and self.label2id != schema.label2id:
            raise ValueError("Field heads require canonical BIO label IDs")
        self.min_coverage = min_coverage
        self.allow_unmatched_annotations = allow_unmatched_annotations
        self.clamp_box_epsilon = clamp_box_epsilon

    def pipeline(self) -> DataFramePipeline:
        """Compose independent annotation, assignment, validation, and page steps.

        Returns:
            An ordered preprocessing pipeline executed by PipeFunc.
        """
        return DataFramePipeline(
            (
                DecodeDocuments(),
                CollectAnnotations(
                    self.field_to_entity,
                    self.layout.schema.injected_auxiliary_fields
                    if self.classifier_mode == ClassifierMode.GROUPED
                    and self.layout.schema.injected_auxiliary_fields is not None
                    else frozenset(
                        field
                        for field, entity in AUXILIARY_GROUPED_FIELDS.items()
                        if self.field_to_entity.get(field) == entity
                    )
                    if self.classifier_mode == ClassifierMode.GROUPED
                    and self.grouped_schema_version == 2
                    else frozenset(AUXILIARY_AMOUNT_FIELDS),
                    clamp_box_epsilon=self.clamp_box_epsilon,
                ),
                AssignWords(
                    self.min_coverage,
                    classifier_mode=self.classifier_mode,
                    layout=self.layout,
                    clamp_box_epsilon=self.clamp_box_epsilon,
                ),
                ValidateMatches(
                    allow_unmatched_annotations=self.allow_unmatched_annotations
                ),
                CreatePages(
                    self.label2id,
                    fields=tuple(self.field_to_entity.values()),
                    classifier_mode=self.classifier_mode,
                    layout=self.layout,
                ),
            )
        )

    def prepare_document(self, row) -> list[dict]:
        """Preprocess one document and raise its validation error directly.

        Args:
            row: A Series or namespace containing one source document.

        Returns:
            LayoutLM page records for the document.

        Raises:
            ValueError: The document fails preprocessing validation.
        """
        values = row.to_dict() if isinstance(row, pd.Series) else vars(row)
        prepared = self.pipeline().run(pd.DataFrame([values])).iloc[0]
        if prepared.reason:
            raise ValueError(prepared.reason)
        return prepared.pages

    def run(self, frame: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
        """Preprocess a partition and separate page records from rejections.

        Args:
            frame: Documents with annotations, OCR words, and PDF paths.

        Returns:
            Accepted page records and per-document rejection reasons.
        """
        prepared = self.pipeline().run(frame)
        records = [
            page
            for pages in prepared.loc[prepared.reason.eq(""), "pages"]
            for page in pages
        ]
        rejected = prepared.loc[
            prepared.reason.ne(""), ["document_id", "reason"]
        ].reset_index(drop=True)
        return records, rejected
