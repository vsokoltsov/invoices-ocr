"""Define auxiliary amount labels for grouped LayoutLM training."""

import torch

from app.extraction.schema import InvoiceLabelSchema

AUXILIARY_AMOUNT_FIELDS = {
    "other_fields.amount_total_net": "AMOUNT_NET",
    "other_fields.amount_due": "AMOUNT_DUE",
}


def grouped_training_schema(schema: InvoiceLabelSchema) -> InvoiceLabelSchema:
    """Append distinct DocILE amount labels to a grouped training schema."""
    fields = dict(schema.field_to_entity)
    fields.update(AUXILIARY_AMOUNT_FIELDS)
    return InvoiceLabelSchema(fields)


def public_schema(
    schema: InvoiceLabelSchema, *, grouped: bool = False
) -> InvoiceLabelSchema:
    """Return the invoice schema without auxiliary amount classes."""
    if not grouped:
        return schema
    fields = {
        path: entity
        for path, entity in schema.field_to_entity.items()
        if AUXILIARY_AMOUNT_FIELDS.get(path) != entity
    }
    return InvoiceLabelSchema(fields)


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
