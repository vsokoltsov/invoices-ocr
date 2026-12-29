"""Check auxiliary membership scores from grouped checkpoints."""

import pytest
import torch

from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    FIELD_TO_ENTITY,
    ITEM_FIELD_TO_ENTITY,
)
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    grouped_training_schema,
)
from app.extraction.schema import InvoiceLabelSchema

ITEM_AUXILIARY_ENTITIES = tuple(
    {
        **AUXILIARY_ITEM_NET_FIELDS,
        **AUXILIARY_ITEM_DISTRACTOR_FIELDS,
        **AUXILIARY_TABLE_BOUNDARY_FIELDS,
    }.values()
)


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


@pytest.mark.parametrize(
    "layout_kind,entity_names",
    [
        pytest.param("body", tuple(AUXILIARY_AMOUNT_FIELDS.values()), id="body"),
        pytest.param("line_items", ITEM_AUXILIARY_ENTITIES, id="line-items"),
    ],
)
@pytest.mark.parametrize("include_probabilities", [False, True])
def test_field_window_from_batch_matches_reference_auxiliary_scores(
    layout_kind, entity_names, include_probabilities, monkeypatch
):
    torch.manual_seed(31)
    source_schema = InvoiceLabelSchema(
        ITEM_FIELD_TO_ENTITY if layout_kind == "line_items" else FIELD_TO_ENTITY
    )
    schema = grouped_training_schema(source_schema)
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    assert len(entity_names) == (17 if layout_kind == "line_items" else 2)
    assert all(entity in schema.entity_to_field for entity in entity_names)
    batch_size, tokens = 2, 5
    logits = torch.randn(batch_size, layout.num_heads, tokens, schema.num_labels)
    probabilities = (logits + 0.3).softmax(dim=-1)
    targets = torch.randint(
        0, schema.num_labels, (batch_size, layout.num_heads, tokens)
    )
    predictions = torch.randint(
        0, schema.num_labels, (batch_size, layout.num_heads, tokens)
    )
    mask = torch.tensor([True, False, True, True, False])
    probs = probabilities.detach()
    expected_confidence = probs.gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
    expected_auxiliary: dict[tuple[int, str], torch.Tensor] = {}
    for entity in entity_names:
        head = layout.head_for_entity(entity)
        begin = schema.label2id[f"B-{entity}"]
        inside = schema.label2id[f"I-{entity}"]
        expected_auxiliary[(head, entity.lower())] = (
            probs[:, head, :, begin] + probs[:, head, :, inside]
        )

    cpu_calls: list[torch.device] = []
    original_cpu = torch.Tensor.cpu

    def counting_cpu(tensor, *args, **kwargs):
        cpu_calls.append(tensor.device)
        return original_cpu(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", counting_cpu)
        windows = list(
            FieldWindow.from_batch(
                logits,
                targets,
                predictions=predictions,
                probabilities=probabilities,
                layout=layout,
                include_probabilities=include_probabilities,
            )
        )
    assert len(cpu_calls) <= (3 if include_probabilities else 2)
    expected_windows = {
        (batch_index, head)
        for batch_index in range(batch_size)
        for head in range(layout.num_heads)
    }
    assert {(window.batch_index, window.head_index) for window in windows} == (
        expected_windows
    )
    assert len(windows) == len(expected_windows)
    for window in windows:
        batch_index = window.batch_index
        head = window.head_index
        assert head is not None
        index = (batch_index, head)
        assert torch.equal(window.targets, targets[index].cpu())
        assert torch.equal(window.predictions, predictions[index].cpu())
        assert torch.equal(window.confidence, expected_confidence[index].cpu())
        expected_names = [
            entity.lower()
            for entity in entity_names
            if layout.head_for_entity(entity) == head
        ]
        assert list(window.auxiliary) == expected_names
        for name in expected_names:
            assert torch.equal(
                window.auxiliary[name],
                expected_auxiliary[(head, name)][batch_index],
            )
        expected_word_scores = [
            {
                name: expected_auxiliary[(head, name)][batch_index, token].item()
                for name in expected_names
            }
            for token in range(tokens)
            if mask[token]
        ]
        assert window.word_scores(mask) == expected_word_scores
        if include_probabilities:
            expected_probabilities = probs[batch_index, head][
                :, list(layout.label_ids_for_head(head))
            ]
            assert window.probabilities is not None
            assert torch.equal(window.probabilities, expected_probabilities)
        else:
            assert window.probabilities is None
