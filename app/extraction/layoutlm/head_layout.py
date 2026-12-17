"""Map invoice BIO labels to classifier heads."""

from dataclasses import dataclass
from enum import StrEnum

from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.schema import InvoiceLabelSchema


class ClassifierMode(StrEnum):
    """Select the scope of each classifier head."""

    SINGLE = "single"
    INDEPENDENT = "independent"
    GROUPED = "grouped"

    @property
    def classifier_id(self) -> str:
        """Return the classifier ID stored with trained weights."""
        return f"{self.value}_bio_v1"

    @classmethod
    def from_classifier_id(cls, classifier_id: str) -> "ClassifierMode":
        """Read a classifier ID from saved metadata."""
        for mode in cls:
            if mode.classifier_id == classifier_id:
                return mode
        raise ValueError(f"Unknown checkpoint classifier: {classifier_id}")

    @classmethod
    def resolve(
        cls, mode: "ClassifierMode | None", independent_fields: bool
    ) -> "ClassifierMode":
        """Apply the independent-fields shorthand when no mode is set."""
        if mode is not None:
            return cls(mode)
        return cls.INDEPENDENT if independent_fields else cls.SINGLE

    @classmethod
    def from_page(cls, page: dict) -> "ClassifierMode":
        """Read the head format from page metadata."""
        if "head_groups" in page:
            return cls.GROUPED
        return cls.INDEPENDENT if "field_order" in page else cls.SINGLE


@dataclass(frozen=True)
class FieldHeadLayout:
    """Define the order and active labels of all classifier heads."""

    schema: InvoiceLabelSchema
    mode: ClassifierMode
    groups: tuple[tuple[str, ...], ...]

    @classmethod
    def from_schema(
        cls, schema: InvoiceLabelSchema, mode: ClassifierMode
    ) -> "FieldHeadLayout":
        """Group entities in schema order within each head."""
        entities = tuple(schema.field_to_entity.values())
        if mode == ClassifierMode.SINGLE:
            groups = (entities,)
        elif mode == ClassifierMode.INDEPENDENT:
            groups = tuple((entity,) for entity in entities)
        elif set(ITEM_FIELD_TO_ENTITY.values()).intersection(entities):
            groups = (
                tuple(
                    entity
                    for entity in entities
                    if entity in {"ITEM_DESCRIPTION", "ITEM_CODE", "ITEM_UOM"}
                ),
                tuple(
                    entity
                    for entity in entities
                    if entity.startswith("ITEM_")
                    and not entity.startswith("ITEM_HEADER_")
                    and entity != "ITEM_DESCRIPTION"
                    and entity not in {"ITEM_CODE", "ITEM_UOM"}
                ),
                tuple(
                    entity
                    for entity in entities
                    if entity.startswith("ITEM_HEADER_")
                    or entity.startswith("TABLE_FOOTER_")
                ),
            )
        else:
            names = {
                "CLIENT_NAME",
                "SELLER_NAME",
                "CUSTOMER_OTHER_NAME",
                "CUSTOMER_DELIVERY_NAME",
            }
            addresses = {
                "CLIENT_ADDRESS",
                "SELLER_ADDRESS",
                "CUSTOMER_OTHER_ADDRESS",
                "CUSTOMER_DELIVERY_ADDRESS",
            }
            if schema.grouped_schema_version != 2:
                names = {"CLIENT_NAME", "SELLER_NAME"}
                addresses = {"CLIENT_ADDRESS", "SELLER_ADDRESS"}
            groups = tuple(
                group
                for group in (
                    tuple(entity for entity in entities if entity in names),
                    tuple(entity for entity in entities if entity in addresses),
                    tuple(
                        entity for entity in entities if entity not in names | addresses
                    ),
                )
                if group
            )
        return cls(schema, mode, groups)

    @property
    def classifier_id(self) -> str:
        """Return the classifier ID stored with this layout."""
        return self.mode.classifier_id

    @property
    def is_multi_head(self) -> bool:
        """Return whether targets and predictions have a head dimension."""
        return self.mode != ClassifierMode.SINGLE

    @property
    def num_heads(self) -> int:
        """Return the number of active heads."""
        return len(self.groups)

    @property
    def party_head_indices(self) -> tuple[int, ...]:
        """Return heads that contain party labels for this schema version."""
        party_entities = {
            "CLIENT_NAME",
            "SELLER_NAME",
            "CLIENT_ADDRESS",
            "SELLER_ADDRESS",
        }
        if self.schema.grouped_schema_version == 2:
            party_entities.update(
                {
                    "CUSTOMER_OTHER_NAME",
                    "CUSTOMER_DELIVERY_NAME",
                    "CUSTOMER_OTHER_ADDRESS",
                    "CUSTOMER_DELIVERY_ADDRESS",
                }
            )
        return tuple(
            index
            for index, group in enumerate(self.groups)
            if party_entities.intersection(group)
        )

    @property
    def head_names(self) -> tuple[str, ...]:
        """Return report names based on the fields assigned to each head."""
        return tuple(
            "|".join(self.schema.entity_to_field[entity] for entity in group)
            for group in self.groups
        )

    def label_ids_for_head(self, head_index: int) -> tuple[int, ...]:
        """Return the global BIO IDs in local classifier order."""
        return (
            0,
            *(
                self.schema.label2id[f"{prefix}-{entity}"]
                for entity in self.groups[head_index]
                for prefix in ("B", "I")
            ),
        )

    def head_for_entity(self, entity: str) -> int:
        """Find the head assigned to the entity."""
        for index, group in enumerate(self.groups):
            if entity in group:
                return index
        raise KeyError(entity)

    def head_for_field(self, field_path: str) -> int:
        """Find the head assigned to the field path."""
        return self.head_for_entity(self.schema.field_to_entity[field_path])

    @property
    def total_output_dim(self) -> int:
        """Return the number of classifier rows across all heads."""
        return sum(len(group) * 2 + 1 for group in self.groups)

    def report_columns(self, head_index: int | None) -> dict[str, int | str]:
        """Identify the head in word reports and preserve field-only reports."""
        if head_index is None:
            return {}
        columns: dict[str, int | str] = {"field": self.head_names[head_index]}
        if self.mode == ClassifierMode.GROUPED:
            columns["head"] = head_index
        return columns
