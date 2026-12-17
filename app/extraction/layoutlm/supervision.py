"""Define auxiliary labels for grouped LayoutLM training."""

import torch

from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    ITEM_FIELD_TO_ENTITY,
    LEGACY_AUXILIARY_ITEM_TEXT_FIELDS,
)
from app.extraction.schema import InvoiceLabelSchema

AUXILIARY_AMOUNT_FIELDS = {
    "other_fields.amount_total_net": "AMOUNT_NET",
    "other_fields.amount_due": "AMOUNT_DUE",
}

AUXILIARY_GROUPED_FIELDS = {
    **AUXILIARY_AMOUNT_FIELDS,
    "other_fields.customer_other_name": "CUSTOMER_OTHER_NAME",
    "other_fields.customer_delivery_name": "CUSTOMER_DELIVERY_NAME",
    "other_fields.customer_other_address": "CUSTOMER_OTHER_ADDRESS",
    "other_fields.customer_delivery_address": "CUSTOMER_DELIVERY_ADDRESS",
    "other_fields.amount_paid": "AMOUNT_PAID",
    "other_fields.order_id": "ORDER_ID",
    "other_fields.customer_order_id": "CUSTOMER_ORDER_ID",
    "other_fields.vendor_order_id": "VENDOR_ORDER_ID",
    "other_fields.customer_id": "CUSTOMER_ID",
}


def grouped_training_schema(schema: InvoiceLabelSchema) -> InvoiceLabelSchema:
    """Append distinct DocILE auxiliary labels to a grouped training schema."""
    fields = dict(schema.field_to_entity)
    injected = set(schema.injected_auxiliary_fields or ())
    auxiliary = (
        {
            **AUXILIARY_ITEM_NET_FIELDS,
            **AUXILIARY_ITEM_DISTRACTOR_FIELDS,
            **AUXILIARY_TABLE_BOUNDARY_FIELDS,
        }
        if any(path in schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY)
        else (
            AUXILIARY_GROUPED_FIELDS
            if schema.grouped_schema_version == 2
            else AUXILIARY_AMOUNT_FIELDS
        )
    )
    for path, entity in auxiliary.items():
        if path not in fields and entity not in fields.values():
            fields[path] = entity
            injected.add(path)
    return InvoiceLabelSchema(
        fields, schema.grouped_schema_version, frozenset(injected)
    )


def public_schema(
    schema: InvoiceLabelSchema, *, grouped: bool = False
) -> InvoiceLabelSchema:
    """Return the invoice schema without auxiliary classes."""
    if not grouped:
        return schema
    auxiliary = (
        {
            **AUXILIARY_ITEM_NET_FIELDS,
            **AUXILIARY_ITEM_DISTRACTOR_FIELDS,
            **LEGACY_AUXILIARY_ITEM_TEXT_FIELDS,
            **AUXILIARY_TABLE_BOUNDARY_FIELDS,
        }
        if any(path in schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY)
        else (
            AUXILIARY_GROUPED_FIELDS
            if schema.grouped_schema_version == 2
            else AUXILIARY_AMOUNT_FIELDS
        )
    )
    injected = schema.injected_auxiliary_fields
    fields = (
        {
            path: entity
            for path, entity in schema.field_to_entity.items()
            if path not in injected
        }
        if injected is not None
        else {
            path: entity
            for path, entity in schema.field_to_entity.items()
            if auxiliary.get(path) != entity
        }
    )
    return InvoiceLabelSchema(
        fields,
        grouped_schema_version=schema.grouped_schema_version,
        injected_auxiliary_fields=frozenset(),
    )


def public_label_ids(
    schema: InvoiceLabelSchema, *, grouped: bool = False
) -> dict[int, int]:
    """Map training label IDs to public IDs for the classifier mode."""
    visible = public_schema(schema, grouped=grouped)
    return {
        schema.label2id[label]: visible.label2id.get(label, 0)
        for label in schema.labels
    }


def public_label_lookup(
    schema: InvoiceLabelSchema, *, grouped: bool = False
) -> tuple[InvoiceLabelSchema, torch.Tensor]:
    """Build a tensor lookup for training IDs and the public schema."""
    visible = public_schema(schema, grouped=grouped)
    ids = public_label_ids(schema, grouped=grouped)
    lookup = torch.arange(schema.num_labels, dtype=torch.long)
    for source_id, target_id in ids.items():
        lookup[source_id] = target_id
    return visible, lookup


def map_public_labels(
    values: torch.Tensor, lookup: torch.Tensor, ignore_index: int
) -> torch.Tensor:
    """Map label IDs in one tensor while preserving ignored positions."""
    mapped = values.clone()
    valid = (values != ignore_index) & (values >= 0) & (values < len(lookup))
    mapped[valid] = lookup[values[valid]]
    return mapped
