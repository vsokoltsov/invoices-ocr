import pandas as pd
import pytest
import torch
from structlog.testing import capture_logs
from transformers import MT5Config, MT5ForConditionalGeneration

from app.aggregates.mt5.params import (
    MT5MultiPageMode,
    MT5Precision,
    MT5SpatialMode,
)
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.dataset import MT5DataCollator, MT5InvoiceDataset
from app.extraction.mt5.model import MT5FieldGenerator
from app.extraction.mt5.preprocess import InvoicePreprocessor
from app.extraction.mt5.training import MT5Trainer


def _tiny_generator(tokenizer):
    config = MT5Config(
        vocab_size=len(tokenizer),
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    backbone = MT5ForConditionalGeneration(config)
    return MT5FieldGenerator(
        model_name="local-tiny",
        tokenizer=tokenizer,
        precision=MT5Precision.FP32,
        backbone=backbone,
        field_to_entity=FIELD_TO_ENTITY,
    )


def _document(document_id="doc-1"):
    return {
        "document_id": document_id,
        "pdf_path": "/tmp/doc.pdf",
        "json_data": {
            "metadata": {"page_count": 1},
            "invoice": {
                "seller_name": {
                    "value": "Acme",
                    "pages": [0],
                    "bbox": [[0.1, 0.1, 0.6, 0.2]],
                },
                "invoice_number": {
                    "value": "100.00",
                    "pages": [0],
                    "bbox": [[0.1, 0.4, 0.6, 0.5]],
                },
            },
        },
        "text_with_boxes": [
            {"text": "Acme", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.6, 0.2]},
            {"text": "100.00", "start": 5, "page": 0, "bbox": [0.1, 0.4, 0.6, 0.5]},
        ],
    }


def test_build_tiny_generator_rejects_fp16_and_bf16_without_hardware():
    with pytest.raises(ValueError, match="fp16"):
        MT5FieldGenerator(precision="fp16")
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        with pytest.raises(ValueError, match="BF16"):
            MT5FieldGenerator(precision=MT5Precision.BF16)


def test_trainer_persists_artifacts_and_checkpoint_reloads_identically(
    mt5_tokenizer, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        "app.extraction.mt5.model.MT5ForConditionalGeneration.from_pretrained",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network")),
    )
    torch.manual_seed(0)
    records, rejected = InvoicePreprocessor().run(
        pd.DataFrame([_document(f"doc-{index}") for index in range(3)])
    )
    assert not rejected.size
    dataset = MT5InvoiceDataset(
        records,
        mt5_tokenizer,
        max_source_length=64,
        max_target_length=64,
        multi_page_mode=MT5MultiPageMode.HEAD_TAIL,
        spatial_mode=MT5SpatialMode.NONE,
    )
    collator = MT5DataCollator(pad_token_id=mt5_tokenizer.pad_token_id)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, collate_fn=collator
    )
    model = _tiny_generator(mt5_tokenizer)
    artifacts = MT5Artifacts(
        output_dir=tmp_path / "output",
        checkpoint_path=tmp_path / "output" / "best.pt",
        diagnostics_dir=tmp_path / "diagnostics",
    )
    trainer = MT5Trainer(
        model=model,
        tokenizer=mt5_tokenizer,
        artifacts=artifacts,
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        epochs=2,
        learning_rate=1e-3,
        gradient_accumulation_steps=2,
        warmup_ratio=0.25,
        lr_scheduler="cosine",
        early_stopping_patience=0,
        max_source_length=64,
        max_target_length=64,
        field_to_entity=FIELD_TO_ENTITY,
    )
    with capture_logs() as logs:
        result = trainer.train()
    plan, first_epoch, second_epoch = [
        entry for entry in logs if entry["event"].startswith("mT5 training ")
    ]
    assert plan["train_batches_per_epoch"] == 3
    assert plan["validation_batches_per_epoch"] == 3
    assert plan["optimizer_steps_per_epoch"] == 2
    assert plan["total_optimizer_steps"] == 4
    assert plan["warmup_steps"] == 1
    assert [first_epoch["optimizer_steps"], second_epoch["optimizer_steps"]] == [2, 4]
    progress = capsys.readouterr().err
    assert "Train mT5 2/2" in progress
    assert "Train epoch 1:" in progress
    assert "Validation epoch 1:" in progress
    assert result.checkpoint_path.is_file()
    assert artifacts.history_path.is_file()
    assert artifacts.processor_dir.is_dir()
    assert artifacts.validation_metrics_path.is_file()
    history = pd.read_csv(artifacts.history_path)
    assert history["epoch"].tolist() == [1, 2]
    assert {"train_loss", "validation_loss", "validation_entity_f1"} <= set(
        history.columns
    )
    assert artifacts.diagnostics_dir is not None
    assert (artifacts.diagnostics_dir / "validation" / "document_fields.csv").is_file()
    assert (
        artifacts.diagnostics_dir / "validation" / "document_metrics.jsonl"
    ).is_file()

    loader_checkpoint = MT5CheckpointLoader(artifacts)
    saved = loader_checkpoint.read()
    assert saved["max_source_length"] == 64
    assert saved["max_target_length"] == 64
    assert saved["multi_page_mode"] == "head_tail"
    assert saved["spatial_mode"] == "none"
    assert saved["field_to_entity"] == FIELD_TO_ENTITY
    restored, _ = loader_checkpoint.load(
        tokenizer=mt5_tokenizer, device=torch.device("cpu")
    )
    batch = next(iter(loader))
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    with torch.inference_mode():
        before = model.generate(
            mt5_tokenizer,
            input_ids,
            attention_mask,
            num_beams=1,
            max_new_tokens=16,
        )
        after = restored.generate(
            mt5_tokenizer,
            input_ids,
            attention_mask,
            num_beams=1,
            max_new_tokens=16,
        )
    assert before.token_ids == after.token_ids
    assert before.texts == after.texts


def test_constrained_decoding_emits_schema_valid_text(mt5_tokenizer):
    torch.manual_seed(1)
    model = _tiny_generator(mt5_tokenizer)
    dataset = MT5InvoiceDataset(
        InvoicePreprocessor().run(pd.DataFrame([_document()]))[0],
        mt5_tokenizer,
        max_source_length=64,
        max_target_length=64,
    )
    batch = MT5DataCollator(mt5_tokenizer.pad_token_id)([dataset[0]])
    with torch.inference_mode():
        generated = model.generate(
            mt5_tokenizer,
            batch["input_ids"],
            batch["attention_mask"],
            num_beams=1,
            max_new_tokens=256,
            constrain_decoding=True,
        )
    from app.extraction.mt5.codec import MT5TargetCodec

    parsed = MT5TargetCodec.parse(generated.texts[0])
    assert parsed.schema_valid is True
