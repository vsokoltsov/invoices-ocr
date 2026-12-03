"""Check overlapping targets through training, decoding, and checkpoint reload."""

import json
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
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpointLoader
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.inspector import EntityErrorInspector
from app.extraction.layoutlm.metrics import EpochMetrics
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.layoutlm.training import OCRInvoiceTraining
from app.extraction.metrics import WindowMetrics
from app.extraction.prepared import ModelPreparation
from app.extraction.schema import InvoiceLabelSchema


@pytest.fixture
def overlapping_pages(document_row):
    """Use a seller name inside an address and a total on a second page."""
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.seller_address": "SELLER_ADDRESS",
            "subtotal.total": "TOTAL",
        }
    )
    source = json.loads(document_row.json_data)
    source["invoice"]["seller_name"].update(value="A BB", source_values=["A BB"])
    source["invoice"]["seller_address"] = {
        "value": "A BB C",
        "source_values": ["A BB C"],
        "pages": [0],
        "bbox": [[0.05, 0.05, 0.7, 0.55]],
    }
    source["subtotal"] = {
        "total": {
            "value": "Other",
            "source_values": ["Other"],
            "pages": [1],
            "bbox": [[0.1, 0.1, 0.4, 0.2]],
        }
    }
    document_row.json_data = source
    processor = InvoicePreprocessor(schema.field_to_entity, independent_fields=True)
    frame = pd.DataFrame([vars(document_row)])
    pages, rejected = processor.run(frame)
    assert rejected.empty
    return schema, processor, frame, pages


def test_overlapping_membership_survives_preparation_and_json(overlapping_pages):
    schema, _, _, pages = overlapping_pages
    assert pages[0]["field_order"] == ["SELLER_NAME", "SELLER_ADDRESS", "TOTAL"]
    assert pages[0]["labels"] == [[1, 2, 0], [3, 4, 4], [0, 0, 0]]
    assert pages[1]["labels"] == [[0], [0], [5]]
    rows = [
        {
            "document_id": page["document_id"],
            "page": page["page"],
            "word_index": index,
            "text": text,
            "bbox": box,
            "predicted_label": schema.id2label[target],
            "confidence": 1.0,
            "field": field,
        }
        for page in pages
        for field, targets in zip(schema.field_to_entity, page["labels"], strict=True)
        for index, (text, box, target) in enumerate(
            zip(page["words"], page["boxes"], targets, strict=True)
        )
    ]
    payload, fields, metrics = DocumentJSONInspector(schema).inspect(
        pd.DataFrame(rows), pages, epoch=1
    )
    doc = payload["documents"][0]
    assert doc["predicted_json"]["invoice"] == {
        "seller_name": "A BB",
        "seller_address": "A BB C",
    }
    assert payload["prediction_contract"]["address_name_gap_ratio"] == 0
    assert all(fields.whitespace_match)
    assert metrics["whitespace_document_accuracy"] == 1
    assert "associated_name" not in doc["matches"]["invoice.seller_address"][0]


def test_prepared_cache_requires_overlapping_targets(overlapping_pages, tmp_path):
    schema, processor, frame, _ = overlapping_pages
    step = ModelPreparation("layoutlm", processor, tmp_path / "rejected.csv")
    prepared = step(frame)
    loaded = step.load(prepared)
    assert loaded is not None and loaded[0]["labels"] == [
        [1, 2, 0],
        [3, 4, 4],
        [0, 0, 0],
    ]
    legacy = ModelPreparation(
        "layoutlm", InvoicePreprocessor(schema.field_to_entity), tmp_path / "legacy.csv"
    )
    assert step.load(legacy(frame)) is None
    payload = json.loads(prepared.iloc[0].prepared_records)
    payload["configuration"]["min_coverage"] = 0.9
    prepared.loc[:, "prepared_records"] = json.dumps(payload)
    with pytest.raises(ValueError, match="Prepared model settings differ"):
        step.load(prepared)


def test_independent_heads_train_inspect_debug_and_reload(
    overlapping_pages,
    layout_tokenizer,
    image_processor,
    layout_backbone,
    tmp_path,
    monkeypatch,
):
    schema, _, _, pages = overlapping_pages
    artifacts = LayoutLMArtifacts(
        tmp_path / "run", diagnostics_dir=tmp_path / "diagnostics"
    )
    dataset = InvoiceDataset(
        pages,
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(artifacts),
        max_length=8,
    )
    for sample in dataset:
        assert sample["labels"].shape == (3, 8)
        assert torch.equal(
            sample["labels"].eq(-100), sample["word_ids"].eq(-1).expand(3, -1)
        )
        valid = sample["word_ids"].ge(0)
        assert not sample["labels"][:, valid][:, 0].eq(torch.tensor([2, 4, 6])).any()
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        independent_fields=True,
    )
    loader = DataLoader(dataset, batch_size=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inspector = EntityErrorInspector(model, schema, torch.device("cpu"))
    debugger = LayoutLMModelDebugger(
        model,
        schema,
        torch.device("cpu"),
        tmp_path / "debug",
        words=("Other",),
        captum_steps=2,
    )
    trainer = OCRInvoiceTraining(
        model=model,
        metrics=EpochMetrics(schema.labels, list(schema.field_to_entity)),
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(ignore_index=-100),
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        scheduler=LambdaLR(optimizer, lr_lambda=lambda _: 1),
        schema=schema,
        epochs=1,
        artifacts=artifacts,
        inspector=inspector,
        debugger=debugger,
    )
    before = model.classifier.weight.detach().clone()
    history = trainer.train()
    assert math.isfinite(history.iloc[0].validation_loss)
    assert all(
        (before - model.classifier.weight).reshape(3, 3, -1).abs().sum(dim=(1, 2)) > 0
    )
    audit = pd.read_csv(tmp_path / "diagnostics/word_predictions.csv")
    assert set(audit.field) == set(schema.field_to_entity)
    assert audit.groupby(["document_id", "page", "word_index"]).size().eq(3).all()
    assert (
        json.loads((tmp_path / "diagnostics/prediction_contract.json").read_text())[
            "address_name_gap_ratio"
        ]
        == 0
    )
    debug = json.loads(
        (tmp_path / "debug/word_debug.jsonl").read_text().splitlines()[0]
    )
    assert debug["field"] == "subtotal.total"
    assert set(debug["probabilities"]) == {"O", "B-TOTAL", "I-TOTAL"}
    assert math.isfinite(debug["captum"]["convergence_delta"])
    fetch = Mock(side_effect=AssertionError("Checkpoint reload must work offline"))
    monkeypatch.setattr(AutoModel, "from_pretrained", fetch)
    restored, restored_schema, checkpoint = LayoutLMCheckpointLoader(
        artifacts, torch.device("cpu")
    ).load()
    assert restored.independent_fields
    assert checkpoint["classifier"] == "independent_bio_v1"
    assert restored_schema.labels == schema.labels
    inputs = {
        key: value
        for key, value in next(iter(loader)).items()
        if key in {"input_ids", "attention_mask", "bbox", "pixel_values"}
    }
    with torch.inference_mode():
        model.eval()
        logits = model(**inputs)
        torch.testing.assert_close(logits, restored(**inputs))
    assert logits.shape[1:] == (3, 8, 7)
    probabilities = logits.softmax(-1)
    torch.testing.assert_close(
        probabilities.sum(-1), torch.ones_like(probabilities[..., 0])
    )
    assert probabilities[:, 0, :, 3:].eq(0).all()
    assert probabilities[:, 1, :, 1:3].eq(0).all()
    fetch.assert_not_called()


def test_field_metrics_count_overlapping_entities_once_per_head():
    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.seller_address": "SELLER_ADDRESS",
        }
    )
    targets = torch.tensor([[[1, 2, -100], [3, 4, -100]]])
    logits = torch.zeros(1, 2, 3, 5).scatter(-1, targets.clamp_min(0).unsqueeze(-1), 10)
    metrics = WindowMetrics(schema.id2label)
    metrics.update(logits, targets, torch.tensor(0.1))
    result = metrics.compute()
    assert result.entity_f1 == 1
    assert result.entity_report["SELLER_NAME"]["support"] == 1
    assert result.entity_report["SELLER_ADDRESS"]["support"] == 1
    assert result.metric_contract == "ocr_word_field_window_strict_iob2_v1"
    assert result.word_metrics.bio_word_accuracy == 1
