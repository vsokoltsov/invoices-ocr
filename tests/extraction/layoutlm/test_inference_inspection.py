"""Check reference-free decoding and invoice assembly."""

import pytest
import torch

from app.extraction.enums import FIELD_TO_ENTITY, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.crf import GroupedBIOCRF
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.inference_inspection import (
    InferenceWindowBatch,
    LayoutLMDocumentInspector,
)
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.schema import InvoiceLabelSchema


def test_auxiliary_boundary_labels_do_not_create_public_fields() -> None:
    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    inspector = LayoutLMDocumentInspector(schema)
    assert inspector.body_fields == {}
    assert inspector.item_fields == set(ITEM_FIELD_TO_ENTITY)


def test_merge_rejects_duplicate_public_sections() -> None:
    with pytest.raises(ValueError, match="subtotal"):
        LayoutLMDocumentInspector.merge(
            [{"subtotal": {"total": "1.00"}}, {"subtotal": {"total": "1.00"}}],
            {},
        )


def _window_logits(layout: FieldHeadLayout, word_ids: torch.Tensor) -> torch.Tensor:
    """Start each word distribution with an O label and mask invalid labels."""
    logits = torch.full(
        (len(word_ids), layout.num_heads, word_ids.shape[1], layout.schema.num_labels),
        -torch.inf,
    )
    for head in range(layout.num_heads):
        logits[:, head, :, list(layout.label_ids_for_head(head))] = -12
    logits[..., 0] = 0
    return logits


def test_overlapping_windows_keep_best_public_and_auxiliary_scores() -> None:
    schema = grouped_training_schema(InvoiceLabelSchema(FIELD_TO_ENTITY))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    inspector = LayoutLMDocumentInspector(schema, min_selection_confidence=0.8)
    word_ids = torch.tensor([[0, -1], [0, 1]])
    logits = _window_logits(layout, word_ids)
    head = layout.head_for_entity("TOTAL")
    assert head == layout.head_for_entity("AMOUNT_NET")
    total = schema.label2id["B-TOTAL"]
    net = schema.label2id["B-AMOUNT_NET"]
    logits[0, head, 0, total] = 4
    logits[0, head, 0, net] = 3
    logits[1, head, 0, total] = 4
    logits[1, head, 0, net] = 1
    logits[1, head, 1, total] = 0.1
    pages = [
        {
            "document_id": "invoice",
            "page": 0,
            "words": ["100.00", "200.00"],
            "boxes": [[100, 100, 200, 120], [100, 150, 200, 170]],
        }
    ]
    batch = InferenceWindowBatch(
        logits, torch.zeros(logits.shape[:-1]), word_ids, (0, 0)
    )

    plain = inspector.decode_windows([batch], pages, layout, use_crf=False, o_bias=None)
    traced = inspector.decode_windows(
        [batch], pages, layout, use_crf=False, o_bias=None, collect_word_trace=True
    )

    assert [span["text"] for span in plain.spans_before_cutoff] == ["100.00", "200.00"]
    assert [span["text"] for span in plain.spans_after_cutoff] == ["100.00"]
    assert plain.spans_after_cutoff[0]["confidence"] == pytest.approx(
        logits[1, head, 0].softmax(dim=-1)[total].item()
    )
    assert len(plain.auxiliary_spans) == 1
    assert plain.auxiliary_spans[0]["entity"] == "AMOUNT_NET"
    assert plain.auxiliary_spans[0]["confidence"] == pytest.approx(
        logits[0, head, 0].softmax(dim=-1)[net].item(), abs=1e-5
    )
    traced_output = inspector.assemble(traced)
    trace = traced_output.pop("trace")
    assert trace["words"]
    assert traced_output == inspector.assemble(plain)
    assert traced_output["subtotal"]["total"] == "100.00"


def test_items_assemble_four_public_fields_with_row_confidence() -> None:
    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    inspector = LayoutLMDocumentInspector(schema)
    word_ids = torch.tensor([[0, 1, 2, 3]])
    logits = _window_logits(layout, word_ids)
    for index, entity in enumerate(ITEM_FIELD_TO_ENTITY.values()):
        logits[
            0, layout.head_for_entity(entity), index, schema.label2id[f"B-{entity}"]
        ] = 8
    pages = [
        {
            "document_id": "invoice",
            "page": 0,
            "words": ["Widget", "2", "7.00", "14.00"],
            "boxes": [[left, 100, left + 50, 120] for left in (100, 410, 560, 720)],
        }
    ]
    batch = InferenceWindowBatch(logits, torch.zeros(logits.shape[:-1]), word_ids, (0,))

    decoded = inspector.decode_windows(
        [batch], pages, layout, use_crf=False, o_bias=None
    )

    (row,) = inspector.assemble(decoded)["items"]
    assert row["page"] == 0
    assert row["bbox"] == [100, 100, 770, 120]
    assert 0.99 < row["confidence"] <= 1
    assert row["fields"] == {
        "description": "Widget",
        "quantity": "2",
        "unit_price": "7.00",
        "total_price": "14.00",
    }


@pytest.mark.parametrize(
    ("field", "entity", "expected_bias"),
    [
        ("invoice.invoice_number", "INVOICE_NUMBER", (-1.0,)),
        ("items.description", "ITEM_DESCRIPTION", (0.0,)),
    ],
)
def test_crf_applies_task_bias_to_confidence(
    field: str, entity: str, expected_bias: tuple[float, ...]
) -> None:
    schema = InvoiceLabelSchema({field: entity})
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    crf = GroupedBIOCRF([list(layout.label_ids_for_head(0))], schema.id2label, (-1.0,))
    inspector = LayoutLMDocumentInspector(schema, crf=crf)
    word_ids = torch.tensor([[0]])
    logits = _window_logits(layout, word_ids)
    label = schema.label2id[f"B-{entity}"]
    logits[0, 0, 0, label] = 2
    batch = InferenceWindowBatch(logits, torch.zeros(logits.shape[:-1]), word_ids, (0,))
    pages = [
        {
            "document_id": "invoice",
            "page": 0,
            "words": ["100"],
            "boxes": [[100, 100, 200, 120]],
        }
    ]

    result = inspector.decode_windows(
        [batch], pages, layout, use_crf=True, o_bias=(-1.0,)
    )

    (span,) = result.spans_after_cutoff
    assert span["label"] == field
    assert span["confidence"] == pytest.approx(
        crf.marginals(logits, word_ids, o_bias=expected_bias)[0, 0, 0, label].item()
    )


class _StepObserver:
    """Collect timing steps during window decoding."""

    def __init__(self) -> None:
        self.steps = []

    def on_startup(self, record) -> None:
        return None

    def on_step(self, document_id, timing) -> None:
        self.steps.append(timing)

    def on_invoice(self, record) -> None:
        return None


def test_inference_timers_materialize_field_windows_and_collect_words() -> None:
    from app.extraction.layoutlm.benchmark import DocumentTimingTracker

    schema = grouped_training_schema(InvoiceLabelSchema(FIELD_TO_ENTITY))
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    crf = GroupedBIOCRF(
        [list(layout.label_ids_for_head(head)) for head in range(layout.num_heads)],
        schema.id2label,
    )
    inspector = LayoutLMDocumentInspector(schema, crf=crf)
    word_ids = torch.tensor([[0, 1]])
    logits = _window_logits(layout, word_ids)
    pages = [
        {
            "document_id": "invoice",
            "page": 0,
            "words": ["100.00", "200.00"],
            "boxes": [[100, 100, 200, 120], [100, 150, 200, 170]],
        }
    ]
    batch = InferenceWindowBatch(logits, torch.zeros(logits.shape[:-1]), word_ids, (0,))
    observer = _StepObserver()
    tracker = DocumentTimingTracker(observer, document_id="invoice")
    inspector.decode_windows(
        [batch],
        pages,
        layout,
        use_crf=True,
        o_bias=None,
        timing=tracker,
        timing_role="body",
    )
    for key in (
        "body.GroupedBIOCRF.decode",
        "body.GroupedBIOCRF.span_marginals",
        "body.FieldWindow.from_batch",
        "body.LayoutLMDocumentInspector.collect_words",
        "body.LayoutLMSpanDecoder.decode",
    ):
        assert key in tracker.steps_ms
        assert tracker.steps_ms[key] > 0.0
