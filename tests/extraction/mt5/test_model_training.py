import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from structlog.testing import capture_logs
from transformers import MT5Config, MT5ForConditionalGeneration, PreTrainedTokenizerFast

from app.aggregates.mt5.params import (
    MT5MultiPageMode,
    MT5Precision,
    MT5SpatialMode,
    MT5TrainingParams,
)
from app.config import MT5Config as MT5Settings
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.dataset import (
    LengthBucketBatchSampler,
    MT5DataCollator,
    MT5InvoiceDataset,
)
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.mt5.model import GeneratedMT5Output, MT5FieldGenerator
from app.extraction.mt5.preprocess import InvoicePreprocessor
from app.extraction.mt5.training import MT5Trainer
from app.pipelines.mt5.dataloader import MT5DataLoaders


def test_mt5_speed_defaults_match_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MAX_TARGET_LENGTH",
        "LEARNING_RATE",
        "EVAL_BATCH_SIZE",
        "VAL_GENERATION_START_EPOCH",
        "VAL_GENERATION_INTERVAL",
    ):
        monkeypatch.delenv(f"MT5_{name}", raising=False)
    settings = MT5Settings(_env_file=None)
    params = MT5TrainingParams("dataset", "model", "output", "output/best.pt")
    assert settings.MAX_TARGET_LENGTH == params.max_target_length == 192
    assert settings.LEARNING_RATE == params.learning_rate == 3e-4
    assert settings.EVAL_BATCH_SIZE == params.eval_batch_size == 32
    assert settings.VAL_GENERATION_START_EPOCH == params.val_generation_start_epoch == 1
    assert settings.VAL_GENERATION_INTERVAL == params.val_generation_interval == 1


@pytest.mark.parametrize(
    "field",
    ("eval_batch_size", "val_generation_start_epoch", "val_generation_interval"),
)
@pytest.mark.parametrize("value", (0, 1.5))
def test_mt5_speed_params_require_positive_integers(
    field: str, value: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = MT5TrainingParams("dataset", "model", "output", "output/best.pt")
    with pytest.raises(ValueError, match=field):
        replace(params, **{field: value})
    monkeypatch.setenv(f"MT5_{field.upper()}", str(value))
    with pytest.raises(ValueError, match=field.upper()):
        MT5Settings(_env_file=None)


def test_length_bucket_sampler_reduces_padding_and_shuffles_by_epoch() -> None:
    lengths = [value for index in range(12) for value in (index + 2, index + 70)] + [60]
    batch_size = 3
    sampler = LengthBucketBatchSampler(
        lengths, batch_size, training=True, bucket_multiplier=3
    )

    def padded_tokens(batches: list[list[int]]) -> int:
        return sum(
            len(batch) * max(lengths[index] for index in batch) for batch in batches
        )

    sequential = [
        list(range(start, min(start + batch_size, len(lengths))))
        for start in range(0, len(lengths), batch_size)
    ]
    sampler.set_epoch(1)
    first = list(sampler)
    assert first == list(sampler)
    sampler.set_epoch(2)
    second = list(sampler)
    assert first != second
    for batches in (first, second):
        assert len(batches) == len(sampler) == len(sequential)
        assert sorted(index for batch in batches for index in batch) == list(
            range(len(lengths))
        )
        assert padded_tokens(batches) < padded_tokens(sequential)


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


@pytest.mark.parametrize(
    ("epochs", "start", "interval", "patience", "generation_epochs"),
    [
        pytest.param(5, 3, 3, 0, [3, 5], id="final-epoch-off-schedule"),
        pytest.param(8, 2, 2, 2, [2, 4, 6], id="ties-exhaust-patience"),
    ],
)
def test_trainer_selects_only_strict_generation_improvements(
    mt5_tokenizer: PreTrainedTokenizerFast,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    epochs: int,
    start: int,
    interval: int,
    patience: int,
    generation_epochs: list[int],
) -> None:
    device = torch.device("cpu")
    records, _ = InvoicePreprocessor().run(pd.DataFrame([_document()]))
    frame = pd.DataFrame(records)
    loaders = MT5DataLoaders(tokenizer=mt5_tokenizer, device=device, batch_size=1)
    train_loader = loaders.create_loader(frame, training=True)
    val_loader = loaders.create_loader(frame, training=False)
    sampler = train_loader.batch_sampler
    assert isinstance(sampler, LengthBucketBatchSampler)
    model = _tiny_generator(mt5_tokenizer)
    artifacts = MT5Artifacts(
        output_dir=tmp_path / "output", diagnostics_dir=tmp_path / "diagnostics"
    )
    evaluator = MT5BodyEvaluator(
        model,
        mt5_tokenizer,
        device,
        artifacts=artifacts,
        num_beams=2,
        constrain_decoding=True,
    )
    trainer = MT5Trainer(
        model,
        mt5_tokenizer,
        artifacts,
        train_loader,
        val_loader,
        device,
        epochs=epochs,
        early_stopping_patience=patience,
        val_generation_start_epoch=start,
        val_generation_interval=interval,
        evaluator=evaluator,
    )
    parameter = next(model.parameters())
    reached_epochs = []
    generated_epochs = []
    saved_epochs = []
    original_save = MT5CheckpointLoader.save

    def train_epoch(_optimizer: object, _scheduler: object, epoch: int) -> float:
        assert sampler.epoch == epoch
        reached_epochs.append(epoch)
        with torch.no_grad():
            parameter.fill_(epoch)
        return 1.0

    def forward(*_args: object) -> SimpleNamespace:
        return SimpleNamespace(loss=torch.tensor(1.0 / reached_epochs[-1]))

    def generate(*_args: object, **_kwargs: object) -> GeneratedMT5Output:
        generated_epochs.append(reached_epochs[-1])
        return GeneratedMT5Output(["incomplete"], [[]], [1.0])

    def save_checkpoint(
        loader: MT5CheckpointLoader, model: MT5FieldGenerator, **kwargs
    ) -> dict[str, str]:
        saved_epochs.append(kwargs["epoch"])
        return original_save(loader, model, **kwargs)

    monkeypatch.setattr(trainer, "_train_epoch", train_epoch)
    monkeypatch.setattr(model, "forward", forward)
    monkeypatch.setattr(model, "generate", generate)
    monkeypatch.setattr(MT5CheckpointLoader, "save", save_checkpoint)

    trainer.train()

    first = generation_epochs[0]
    last = generation_epochs[-1]
    assert reached_epochs == list(range(1, last + 1))
    assert generated_epochs == generation_epochs
    assert saved_epochs == [first]
    assert trainer.best_validation_epoch == first
    assert trainer.last_generation_epoch == last
    assert trainer.best_validation_result is not None
    assert trainer.best_validation_result.loss == pytest.approx(1.0 / first)
    assert torch.all(parameter == first)
    history = pd.read_csv(artifacts.history_path)
    assert all(map(math.isfinite, history["validation_loss"]))
    assert (
        history.loc[history["validation_generation_evaluated"], "epoch"].tolist()
        == generation_epochs
    )
    assert (
        history.loc[~history["validation_generation_evaluated"], "validation_entity_f1"]
        .isna()
        .all()
    )
    metrics = artifacts.read_json(artifacts.validation_metrics_path)
    assert metrics["selected_epoch"] == metrics["epoch"] == first
    assert metrics["checkpoint_id"] == artifacts.load_checkpoint()["checkpoint_id"]
    assert len(metrics["checkpoint_weights_sha256"]) == 64
    assert metrics["schema_failure_counts"] == {"missing_record_end": 1}
    assert metrics["metric_contract"] == "mt5_body_v2"
    for key, expected in {
        "missing_field_rate_mean": 2 / 9,
        "missing_field_rate_micro": 1.0,
    }.items():
        assert metrics[key] == pytest.approx(expected)
        rates = history[f"validation_{key}"].dropna().tolist()
        assert rates == pytest.approx([expected] * len(generation_epochs))
    assert metrics["spatial_mode"] == "none"
    assert metrics["num_beams"] == 2
    assert metrics["constrain_decoding"] is True
    assert metrics["diagnostics_dir"] == str(artifacts.diagnostics_dir)
    diagnostics = pd.read_csv(tmp_path / "diagnostics/validation/document_fields.csv")
    assert set(diagnostics["schema_failure_reason"]) == {"missing_record_end"}
    assert set(diagnostics["epoch"]) == {last}
    contract = artifacts.read_json(
        tmp_path / "diagnostics/validation/prediction_contract.json"
    )
    assert contract["version"] == "mt5-body-v2"


@pytest.mark.parametrize(
    ("max_new_tokens", "value_lengths"),
    [
        pytest.param(
            MT5TrainingParams(
                "dataset", "model", "output", "output/best.pt"
            ).max_target_length,
            [64, 64, 47, 1, 1, 1, 1, 1, 1],
            id="production-budget",
        ),
        pytest.param(20, [1] * 9, id="minimum-budget"),
    ],
)
def test_constrained_decoding_reserves_tokens_to_complete_record(
    mt5_tokenizer: PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
    max_new_tokens: int,
    value_lengths: list[int],
) -> None:
    model = _tiny_generator(mt5_tokenizer)
    value_id = mt5_tokenizer.convert_tokens_to_ids("Acme")
    eos_id = mt5_tokenizer.eos_token_id
    inputs = torch.tensor([[value_id]])

    def generate(
        *,
        max_new_tokens: int,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], list[int]],
        **_kwargs: object,
    ) -> SimpleNamespace:
        tokens = [mt5_tokenizer.pad_token_id]
        for _ in range(max_new_tokens):
            allowed = prefix_allowed_tokens_fn(0, torch.tensor(tokens))
            token = value_id if value_id in allowed else allowed[0]
            tokens.append(token)
            if token == eos_id:
                break
        return SimpleNamespace(sequences=torch.tensor([tokens]))

    monkeypatch.setattr(model.backbone, "generate", generate)
    generated = model.generate(
        mt5_tokenizer,
        inputs,
        torch.ones_like(inputs),
        max_new_tokens=max_new_tokens,
        constrain_decoding=True,
        return_scores=False,
    )

    parsed = MT5TargetCodec.parse(generated.texts[0])
    assert parsed.schema_valid, parsed.failure_reason
    assert parsed.values == {
        field: " ".join(["Acme"] * length)
        for field, length in zip(MT5TargetCodec.FIELDS, value_lengths, strict=True)
    }
    assert len(generated.token_ids[0]) == max_new_tokens
    assert generated.token_ids[0][-1] == eos_id


def test_constrained_decoding_rejects_budget_below_minimum_record_length(
    mt5_tokenizer: PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_generator(mt5_tokenizer)
    inputs = torch.tensor([[mt5_tokenizer.convert_tokens_to_ids("Acme")]])

    def generate(**_kwargs: object) -> None:
        pytest.fail("Generation must not start when the record cannot fit")

    monkeypatch.setattr(model.backbone, "generate", generate)
    with pytest.raises(ValueError, match="requires at least 20 new tokens"):
        model.generate(
            mt5_tokenizer,
            inputs,
            torch.ones_like(inputs),
            max_new_tokens=19,
            constrain_decoding=True,
        )
