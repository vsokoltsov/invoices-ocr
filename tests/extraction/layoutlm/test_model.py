import pytest
import torch

from app.extraction.layoutlm.model import LayoutLMFieldExtractor


@pytest.mark.parametrize("training,jitter", [(True, 8), (False, 8), (True, 0)])
def test_box_jitter_only_changes_training_boxes(layout_backbone, training, jitter):
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=3,
        id2label={0: "O", 1: "B-NAME", 2: "I-NAME"},
        label2id={"O": 0, "B-NAME": 1, "I-NAME": 2},
        bbox_jitter=jitter,
    )
    model.train(training)
    boxes = torch.tensor([[[0, 0, 0, 0], [1, 1, 2, 2], [1000, 1000, 1000, 1000]]])
    original = boxes.clone()
    captured = []
    hook = model.backbone.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs["bbox"].clone()),
        with_kwargs=True,
    )
    torch.manual_seed(0)
    model(
        input_ids=torch.tensor([[0, 5, 2]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        bbox=boxes,
        pixel_values=torch.randn(1, 3, 16, 16),
    )
    hook.remove()
    actual = captured[0]
    assert torch.equal(boxes, original)
    assert torch.equal(actual[:, (0, 2)], original[:, (0, 2)])
    assert torch.all(actual[..., :2][:, 1] < actual[..., 2:][:, 1])
    assert torch.all((actual >= 0) & (actual <= 1000))
    if not training or not jitter:
        assert torch.equal(actual, original)
    else:
        assert not torch.equal(actual[:, 1], original[:, 1])


@pytest.mark.parametrize("dropout", [None, 0.25])
def test_classifier_dropout_and_negative_bbox_jitter(layout_backbone, dropout):
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=3,
        id2label={0: "O", 1: "B-NAME", 2: "I-NAME"},
        label2id={"O": 0, "B-NAME": 1, "I-NAME": 2},
        classifier_dropout=dropout,
    )
    expected = (
        layout_backbone.config.hidden_dropout_prob if dropout is None else dropout
    )
    assert model.dropout.p == expected
    with pytest.raises(ValueError, match="bbox_jitter"):
        LayoutLMFieldExtractor(
            model_name="local-tiny",
            num_labels=3,
            id2label={0: "O", 1: "B-NAME", 2: "I-NAME"},
            label2id={"O": 0, "B-NAME": 1, "I-NAME": 2},
            bbox_jitter=-1,
        )


def test_real_tiny_backbone_excludes_visual_tokens_and_receives_gradients(
    layout_backbone,
):
    backbone = layout_backbone
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=3,
        id2label={0: "O", 1: "B-NAME", 2: "I-NAME"},
        label2id={"O": 0, "B-NAME": 1, "I-NAME": 2},
    )
    model.eval()
    inputs = {
        "input_ids": torch.tensor([[0, 5, 6, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "bbox": torch.tensor(
            [
                [
                    [0, 0, 0, 0],
                    [10, 10, 20, 20],
                    [20, 10, 30, 20],
                    [1000, 1000, 1000, 1000],
                ]
            ]
        ),
        "pixel_values": torch.randn(1, 3, 16, 16),
    }
    logits = model(**inputs)
    assert logits.shape == (1, 4, 3)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), torch.tensor([-100, 1, 2, -100])
    )
    loss.backward()
    assert model.classifier.weight.grad is not None
    assert backbone.patch_embed.proj.weight.grad is not None
    assert backbone.patch_embed.proj.weight.grad.abs().sum() > 0


def test_grouped_model_shares_party_adapter_between_name_and_address_heads(
    layout_backbone,
):
    from app.extraction.layoutlm.head_layout import ClassifierMode
    from app.extraction.schema import InvoiceLabelSchema

    schema = InvoiceLabelSchema(
        {
            "invoice.client_name": "CLIENT_NAME",
            "invoice.seller_name": "SELLER_NAME",
            "invoice.client_address": "CLIENT_ADDRESS",
            "invoice.seller_address": "SELLER_ADDRESS",
            "invoice.invoice_number": "INVOICE_NUMBER",
        }
    )
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
        encoder=layout_backbone,
        classifier_mode=ClassifierMode.GROUPED,
    )

    assert model.party_adapter is not None
    assert model.backbone.config.use_party_adapter
    adapter_calls = []
    hook = model.party_adapter.register_forward_hook(
        lambda module, inputs, output: adapter_calls.append(output)
    )
    logits = model(
        input_ids=torch.tensor([[0, 5, 6, 2]]),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        bbox=torch.tensor(
            [[[0, 0, 0, 0], [1, 1, 2, 2], [2, 1, 3, 2], [1000, 1000, 1000, 1000]]]
        ),
        pixel_values=torch.randn(1, 3, 16, 16),
    )
    hook.remove()
    logits.sum().backward()

    assert logits.shape[1] == len(model.layout.groups)
    assert len(adapter_calls) == 1
    assert model.party_adapter.projection[0].weight.grad is not None


def test_grouped_model_routes_adapter_by_party_role(layout_backbone):
    from app.extraction.layoutlm.head_layout import ClassifierMode
    from app.extraction.schema import InvoiceLabelSchema

    schema = InvoiceLabelSchema(
        {
            "invoice.client_name": "CLIENT_NAME",
            "invoice.invoice_number": "INVOICE_NUMBER",
        }
    )
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        encoder=layout_backbone,
        classifier_mode=ClassifierMode.GROUPED,
    ).eval()
    hidden_states = []
    handle = model.backbone.register_forward_hook(
        lambda module, inputs, output: hidden_states.append(
            output.last_hidden_state[:, :4]
        )
    )
    inputs = {
        "input_ids": torch.tensor([[0, 5, 6, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "bbox": torch.tensor(
            [[[0, 0, 0, 0], [1, 1, 2, 2], [2, 1, 3, 2], [1000, 1000, 1000, 1000]]]
        ),
        "pixel_values": torch.randn(1, 3, 16, 16),
    }
    logits = model(**inputs)
    handle.remove()
    core_head = model.layout.groups.index(("INVOICE_NUMBER",))
    core_ids = list(model.layout.label_ids_for_head(core_head))
    start = sum(len(group) * 2 + 1 for group in model.layout.groups[:core_head])
    expected = torch.nn.functional.linear(
        hidden_states[0],
        model.classifier.weight[start : start + len(core_ids)],
        model.classifier.bias[start : start + len(core_ids)],
    )

    assert model.party_head_indices == (0,)
    torch.testing.assert_close(
        logits[0, core_head].index_select(-1, torch.tensor(core_ids)), expected[0]
    )


def test_v1_layout_routes_newer_customer_labels_to_unadapted_core(layout_backbone):
    from app.extraction.layoutlm.head_layout import ClassifierMode
    from app.extraction.schema import InvoiceLabelSchema

    schema = InvoiceLabelSchema(
        {
            "invoice.client_name": "CLIENT_NAME",
            "other_fields.customer_other_name": "CUSTOMER_OTHER_NAME",
            "invoice.invoice_number": "INVOICE_NUMBER",
        },
        grouped_schema_version=1,
    )
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        encoder=layout_backbone,
        classifier_mode=ClassifierMode.GROUPED,
        grouped_schema_version=1,
        use_party_adapter=True,
    ).eval()
    hidden_states = []
    handle = model.backbone.register_forward_hook(
        lambda module, inputs, output: hidden_states.append(
            output.last_hidden_state[:, :4]
        )
    )
    inputs = {
        "input_ids": torch.tensor([[0, 5, 6, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "bbox": torch.tensor(
            [[[0, 0, 0, 0], [1, 1, 2, 2], [2, 1, 3, 2], [1000, 1000, 1000, 1000]]]
        ),
        "pixel_values": torch.randn(1, 3, 16, 16),
    }
    logits = model(**inputs)
    handle.remove()
    core_head = model.layout.groups.index(("CUSTOMER_OTHER_NAME", "INVOICE_NUMBER"))
    core_ids = list(model.layout.label_ids_for_head(core_head))
    start = sum(len(group) * 2 + 1 for group in model.layout.groups[:core_head])
    expected = torch.nn.functional.linear(
        hidden_states[0],
        model.classifier.weight[start : start + len(core_ids)],
        model.classifier.bias[start : start + len(core_ids)],
    )

    assert model.party_head_indices == (0,)
    torch.testing.assert_close(
        logits[0, core_head].index_select(-1, torch.tensor(core_ids)), expected[0]
    )
