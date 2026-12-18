"""Check auxiliary membership scores from grouped checkpoints."""

import pytest
import torch

from app.extraction.enums import AUXILIARY_ITEM_DISTRACTOR_FIELDS, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.schema import InvoiceLabelSchema


@pytest.mark.parametrize("legacy", [False, True])
def test_auxiliary_scores_sum_bio_marginals_and_allow_legacy_schema(legacy):
    fields = dict(ITEM_FIELD_TO_ENTITY)
    if not legacy:
        fields.update(AUXILIARY_ITEM_DISTRACTOR_FIELDS)
    schema = InvoiceLabelSchema(fields)
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    probabilities = torch.zeros(1, layout.num_heads, 2, schema.num_labels)
    probabilities[..., 0] = 1.0
    for entity in AUXILIARY_ITEM_DISTRACTOR_FIELDS.values():
        if legacy:
            continue
        head = layout.head_for_entity(entity)
        probabilities[:, head, :, schema.label2id[f"B-{entity}"]] = 0.2
        probabilities[:, head, :, schema.label2id[f"I-{entity}"]] = 0.3
    targets = torch.zeros(1, layout.num_heads, 2, dtype=torch.long)
    windows = list(
        FieldWindow.from_batch(
            probabilities, targets, probabilities=probabilities, layout=layout
        )
    )
    scores = {
        key: value for window in windows for key, value in window.auxiliary.items()
    }
    if legacy:
        assert scores == {}
    else:
        assert set(scores) == {
            entity.lower() for entity in AUXILIARY_ITEM_DISTRACTOR_FIELDS.values()
        }
        for values in scores.values():
            torch.testing.assert_close(values, torch.full((2,), 0.5))
