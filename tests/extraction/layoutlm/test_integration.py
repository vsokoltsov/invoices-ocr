import math
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoModel

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import (
    LayoutLMCheckpoint,
    LayoutLMCheckpointLoader,
)
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.metrics import EpochMetrics
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.layoutlm.supervision import grouped_training_schema, public_schema
from app.extraction.layoutlm.training import OCRInvoiceTraining
from app.extraction.schema import InvoiceLabelSchema


def test_pdf_annotations_to_training_and_reload(
    document_row,
    layout_tokenizer,
    image_processor,
    layout_backbone,
    tmp_path,
    monkeypatch,
):
    torch.manual_seed(42)
    schema = InvoiceLabelSchema()
    pages, rejected = InvoicePreprocessor(schema.field_to_entity, schema.label2id).run(
        pd.DataFrame([vars(document_row)])
    )
    assert rejected.empty
    dataset = InvoiceDataset(
        pages,
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(
            LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path / "cache")
        ),
        max_length=8,
    )
    model = LayoutLMFieldExtractor(
        "local-tiny", schema.num_labels, schema.id2label, schema.label2id
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(dataset, batch_size=2)
    trainer = OCRInvoiceTraining(
        model=model,
        metrics=EpochMetrics(schema.labels, list(schema.field_to_entity)),
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(ignore_index=-100),
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        scheduler=LambdaLR(optimizer, lr_lambda=lambda _: 1.0),
        schema=schema,
        epochs=1,
        artifacts=LayoutLMArtifacts(tmp_path / "results"),
    )
    before = model.classifier.weight.detach().clone()
    history = trainer.train()
    assert math.isfinite(history.iloc[0]["validation_loss"])
    assert not torch.equal(before, model.classifier.weight)
    checkpoint = torch.load(trainer.artifacts.checkpoint_path, weights_only=True)
    assert checkpoint["max_length"] == 8
    assert checkpoint["model_name"] == "local-tiny"
    fetch = Mock(side_effect=AssertionError("Restoration must not download weights"))
    monkeypatch.setattr(AutoModel, "from_pretrained", fetch)
    restored, restored_schema, payload = LayoutLMCheckpointLoader(
        trainer.artifacts, torch.device("cpu")
    ).load()
    assert restored_schema.labels == schema.labels
    assert payload["epoch"] == 1
    fetch.assert_not_called()
    model.eval()
    restored.eval()
    batch = next(iter(loader))
    inputs = {
        key: batch[key]
        for key in ("input_ids", "attention_mask", "bbox", "pixel_values")
    }
    with torch.inference_mode():
        torch.testing.assert_close(model(**inputs), restored(**inputs))


def test_grouped_checkpoint_restores_auxiliary_schema(tmp_path, layout_backbone):
    schema = grouped_training_schema(
        InvoiceLabelSchema(
            {"subtotal.total": "TOTAL", "other_fields.order_id": "ORDER_ID"}
        )
    )
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        encoder=layout_backbone,
        classifier_mode=ClassifierMode.GROUPED,
        o_bias=(0.1,),
        min_selection_confidence=0.45,
    )
    assert model.crf is not None
    assert model.crf.o_bias == (0.1,)
    assert model.min_selection_confidence == pytest.approx(0.45)
    with torch.no_grad():
        model.crf.transitions[0].fill_(0.25)
    artifacts = LayoutLMArtifacts(tmp_path / "grouped")
    artifacts.prepare()
    LayoutLMCheckpoint(
        artifacts,
        layout_backbone.config,
        schema,
        list(schema.field_to_entity),
        8,
        classifier_mode=ClassifierMode.GROUPED,
    ).save(model.state_dict(), epoch=1, score=0.5)

    restored, restored_schema, checkpoint = LayoutLMCheckpointLoader(
        artifacts, torch.device("cpu")
    ).load()

    assert restored_schema.labels == schema.labels
    assert restored_schema.injected_auxiliary_fields == schema.injected_auxiliary_fields
    assert public_schema(restored_schema, grouped=True).field_to_entity == {
        "subtotal.total": "TOTAL",
        "other_fields.order_id": "ORDER_ID",
    }
    assert checkpoint["head_groups"] == [list(group) for group in model.layout.groups]
    assert restored.layout.groups == model.layout.groups
    assert restored.crf is not None
    assert restored.o_bias == (0.1,)
    assert restored.crf.o_bias == (0.1,)
    assert restored.min_selection_confidence == pytest.approx(0.45)
    torch.testing.assert_close(restored.crf.transitions[0], model.crf.transitions[0])


def test_legacy_grouped_checkpoint_preserves_custom_public_field(
    tmp_path, layout_backbone
):
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "other_fields.customer_other_name": "CUSTOMER_OTHER_NAME",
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
        use_crf=False,
        use_party_adapter=False,
    )
    artifacts = LayoutLMArtifacts(tmp_path)
    LayoutLMCheckpoint(
        artifacts,
        layout_backbone.config,
        schema,
        list(schema.field_to_entity),
        8,
        classifier_mode=ClassifierMode.GROUPED,
    ).save(model.state_dict(), epoch=1, score=0.5)
    checkpoint = artifacts.load_checkpoint()
    del checkpoint["grouped_schema_version"]
    checkpoint["model_config"].pop("use_crf")
    checkpoint["model_config"].pop("use_party_adapter")
    assert checkpoint["head_groups"] == [["SELLER_NAME"], ["CUSTOMER_OTHER_NAME"]]
    restored, restored_schema, _ = LayoutLMCheckpointLoader(
        artifacts, torch.device("cpu")
    ).load(checkpoint)
    assert restored.layout.groups == model.layout.groups
    assert restored.crf is None
    assert restored.party_adapter is None
    assert (
        public_schema(restored_schema, grouped=True).field_to_entity
        == schema.field_to_entity
    )
