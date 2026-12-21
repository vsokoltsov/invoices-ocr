import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import LayoutLMv3Config

from app.aggregates.layoutlm.params import LayoutLMScheduler
from app.extraction.batches import token_loss
from app.extraction.enums import FIELD_TO_ENTITY, ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.metrics import CheckpointMetric, EpochMetrics
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.layoutlm.training import OCRInvoiceTraining
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.layoutlm import training as training_module
from app.pipelines.layoutlm.training import LayoutLMTraining


class TinyPageDataset(Dataset):
    def __init__(self):
        self.pages = [
            {
                "document_id": "doc",
                "page": 0,
                "words": ["Acme", "Ltd", "Other"],
                "labels": [1, 2, 0],
                "boxes": [
                    [100, 200, 200, 400],
                    [200, 200, 300, 400],
                    [400, 200, 500, 400],
                ],
                "reference_json": {
                    "invoice": {
                        "seller_name": {
                            "value": "Acme Ltd",
                            "source_values": ["Acme Ltd"],
                            "pages": [0],
                            "bbox": [[0.1, 0.2, 0.3, 0.4]],
                        }
                    }
                },
            }
        ]
        self.samples = [
            {
                "input_ids": torch.tensor(tokens),
                "attention_mask": torch.ones(3, dtype=torch.long),
                "bbox": torch.zeros(3, 4, dtype=torch.long),
                "pixel_values": torch.full((3, 2, 2), 0.25),
                "labels": torch.tensor(labels),
                "word_ids": torch.tensor(words),
                "page_index": torch.tensor(0),
            }
            for tokens, labels, words in (
                ([1, 0, 0], [1, -100, -100], [0, -1, -1]),
                ([1, 0, 0], [1, 0, -100], [1, 2, -1]),
            )
        ]

    def __getitem__(self, index):
        return self.samples[index]

    def __len__(self):
        return len(self.samples)


class TinyLayoutTagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(3, 3)
        config = LayoutLMv3Config()
        config._name_or_path = "tiny-layout-model"
        self.backbone = SimpleNamespace(config=config)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.eye(3) * 5)

    def forward(self, input_ids, attention_mask, bbox, pixel_values):
        assert pixel_values.dtype == torch.float32
        assert bbox.dtype == torch.long
        return self.embedding(input_ids)


def make_trainer(tmp_path, epochs=1):
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    model = TinyLayoutTagger()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return OCRInvoiceTraining(
        model=model,
        metrics=EpochMetrics(schema.labels, list(schema.field_to_entity)),
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(ignore_index=-100),
        train_loader=DataLoader(TinyPageDataset(), batch_size=1),
        val_loader=DataLoader(TinyPageDataset(), batch_size=1),
        device=torch.device("cpu"),
        scheduler=LambdaLR(optimizer, lr_lambda=lambda _: 1.0),
        schema=schema,
        epochs=epochs,
        checkpoint_metric=CheckpointMetric.ENTITY_F1,
        artifacts=LayoutLMArtifacts(
            tmp_path / "reports", checkpoint_path=tmp_path / "weights" / "best.pt"
        ),
    )


def test_training_and_evaluation_reset_metrics_and_score_separate_windows(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.metrics.confusion.fill_(100)
    trainer.metrics.loss_sum = 1000
    trainer.metrics.word_count = 1000
    before = trainer.model.embedding.weight.detach().clone()
    previous_step = trainer.scheduler.last_epoch

    training = trainer.train_one_epoch(1)
    assert training.field_word_micro_f1 == 1.0
    assert not torch.equal(before, trainer.model.embedding.weight)
    assert trainer.scheduler.last_epoch == previous_step + len(trainer.train_loader)

    result = trainer.eval_one_epoch(1)
    # Each token window contains a separate entity span.
    assert result.entity_f1 == result.entity_precision == result.entity_recall == 1.0
    assert result.entity_report["SELLER_NAME"]["support"] == 2
    assert result.word_metrics.per_field["SELLER_NAME"].support == 2
    assert trainer.metrics.word_count == 3
    assert not trainer.model.training
    assert trainer.eval_one_epoch(2) == result


def test_validation_uses_strict_bio_boundaries(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.val_loader.dataset.samples[0]["input_ids"][0] = 2
    result = trainer.eval_one_epoch(1)
    assert result.word_metrics.field_word_micro_f1 == 1.0
    assert result.entity_f1 == pytest.approx(2 / 3)


def test_masked_training_batch_does_not_advance_scheduler_or_metrics(tmp_path):
    trainer = make_trainer(tmp_path)
    masked = deepcopy(trainer.train_loader.dataset.samples[0])
    masked["labels"].fill_(-100)
    trainer.train_loader.dataset.samples.insert(0, masked)
    previous_step = trainer.scheduler.last_epoch
    result = trainer.train_one_epoch(1)
    assert trainer.scheduler.last_epoch == previous_step + 2
    assert trainer.metrics.word_count == 3
    assert result.field_word_micro_f1 == 1


def test_train_saves_scalar_history_and_restores_best_checkpoint(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path, epochs=2)
    validation = trainer.eval_one_epoch(1)
    training = validation.word_metrics

    def train_epoch(epoch):
        with torch.no_grad():
            trainer.model.embedding.weight.fill_(epoch)
        return training

    monkeypatch.setattr(trainer, "train_one_epoch", train_epoch)
    monkeypatch.setattr(
        trainer,
        "eval_one_epoch",
        lambda epoch: replace(validation, entity_f1=1.0 / epoch),
    )
    history = trainer.train()
    saved_history = pd.read_csv(trainer.artifacts.output_dir / "history.csv")
    pd.testing.assert_frame_equal(history, saved_history)
    assert history["validation_entity_f1"].tolist() == [1.0, 0.5]
    assert "validation_occurrence_f1" in history
    assert "validation_candidate_recall" in history
    assert all(dtype.kind in "if" for dtype in history.dtypes)
    checkpoint = torch.load(trainer.artifacts.checkpoint_path, weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["val_entity_f1"] == 1.0
    assert checkpoint["labels"] == list(trainer.schema.labels)
    assert checkpoint["model_name"] == "tiny-layout-model"
    assert checkpoint["max_length"] == 3
    assert checkpoint["field_to_entity"] == trainer.schema.field_to_entity
    for key, value in trainer.model.state_dict().items():
        assert torch.all(value == 1)
        assert torch.equal(value, checkpoint["model_state_dict"][key])


@pytest.mark.parametrize("method", ["train_one_epoch", "eval_one_epoch"])
def test_nonfinite_loss_fails_before_saving(tmp_path, method):
    trainer = make_trainer(tmp_path)
    with torch.no_grad():
        trainer.model.embedding.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="loss is not finite"):
        getattr(trainer, method)(1)
    assert not trainer.artifacts.checkpoint_path.exists()


@pytest.mark.parametrize("interrupted", [False, True])
def test_checkpoint_is_saved_only_on_improvement_and_survives_failure(
    tmp_path, monkeypatch, interrupted
):
    trainer = make_trainer(tmp_path, epochs=4)
    validation = trainer.eval_one_epoch(1)
    save = Mock(wraps=LayoutLMArtifacts.save_checkpoint)

    def save_checkpoint(artifacts, payload):
        save(artifacts, payload)

    monkeypatch.setattr(LayoutLMArtifacts, "save_checkpoint", save_checkpoint)

    def train_epoch(epoch):
        if epoch > 1:
            assert trainer.artifacts.load_checkpoint()["epoch"] == (
                3 if epoch == 4 else 1
            )
        if interrupted and epoch == 4:
            raise RuntimeError("training interrupted")
        with torch.no_grad():
            trainer.model.embedding.weight.fill_(epoch)
        return validation.word_metrics

    monkeypatch.setattr(trainer, "train_one_epoch", train_epoch)
    scores = [0.5, 0.5, 0.8, 0.6]
    monkeypatch.setattr(
        trainer,
        "eval_one_epoch",
        lambda epoch: replace(validation, entity_f1=scores[epoch - 1]),
    )
    if interrupted:
        with pytest.raises(RuntimeError, match="training interrupted"):
            trainer.train()
    else:
        trainer.train()
    assert save.call_count == 2
    payload = trainer.artifacts.load_checkpoint()
    assert payload["epoch"] == 3
    assert payload["val_entity_f1"] == 0.8
    assert torch.all(payload["model_state_dict"]["embedding.weight"] == 3)


def test_window_evaluation_does_not_reconstruct_page_word_ids(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.val_loader.dataset.samples[1]["word_ids"][0] = 0
    assert trainer.eval_one_epoch(1).entity_report["SELLER_NAME"]["support"] == 2


def test_epoch_count_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="epochs must be positive"):
        make_trainer(tmp_path, epochs=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_optional_inspection_runs_after_history_is_saved_for_each_epoch(
    tmp_path, enabled
):
    trainer = make_trainer(tmp_path, epochs=2)
    inspector = Mock()
    trainer.inspector = inspector if enabled else None
    trainer.artifacts = replace(
        trainer.artifacts, diagnostics_dir=tmp_path / "diagnostics" if enabled else None
    )

    def inspect(loader, artifacts, *, epoch):
        assert loader is trainer.val_loader
        assert artifacts.output_dir == tmp_path / "diagnostics"
        assert len(pd.read_csv(trainer.artifacts.history_path)) == epoch
        assert trainer.artifacts.checkpoint_path.is_file()

    inspector.run.side_effect = inspect
    trainer.train()
    assert inspector.run.call_count == (2 if enabled else 0)
    if not enabled:
        assert not (tmp_path / "diagnostics").exists()


@pytest.mark.parametrize(
    "scores,patience,expected_epochs,best_epoch",
    [
        ([0.5, 0.5, 0.5, 0.9], 2, 3, 1),
        ([0.5, 0.5, 0.6, 0.6, 0.6, 0.9], 2, 5, 3),
        ([0.5, 0.5, 0.5, 0.9], 0, 4, 4),
    ],
)
def test_early_stopping_counts_ties_resets_on_improvement_and_saves_best(
    tmp_path,
    monkeypatch,
    scores,
    patience,
    expected_epochs,
    best_epoch,
):
    trainer = make_trainer(tmp_path, epochs=len(scores))
    trainer.early_stopping_patience = patience
    validation = trainer.eval_one_epoch(1)

    def train_epoch(epoch):
        with torch.no_grad():
            trainer.model.embedding.weight.fill_(epoch)
        return validation.word_metrics

    monkeypatch.setattr(trainer, "train_one_epoch", train_epoch)
    monkeypatch.setattr(
        trainer,
        "eval_one_epoch",
        lambda epoch: replace(validation, entity_f1=scores[epoch - 1]),
    )
    trainer.inspector = Mock()
    trainer.artifacts = replace(
        trainer.artifacts, diagnostics_dir=tmp_path / "diagnostics"
    )
    history = trainer.train()
    assert history.epoch.tolist() == list(range(1, expected_epochs + 1))
    assert len(pd.read_csv(trainer.artifacts.history_path)) == expected_epochs
    assert trainer.inspector.run.call_count == expected_epochs
    assert trainer.artifacts.load_checkpoint()["epoch"] == best_epoch
    assert torch.all(trainer.model.embedding.weight == best_epoch)


@pytest.mark.parametrize("improves", [False, True])
def test_continued_training_selects_best_weights_against_initial_baseline(
    tmp_path,
    monkeypatch,
    improves,
):
    trainer = make_trainer(tmp_path, epochs=10)
    trainer.start_epoch = 10
    trainer.evaluate_initial = True
    trainer.early_stopping_patience = 2
    initial = trainer.snapshot()
    validation = trainer.eval_one_epoch(10)
    monkeypatch.setattr(
        trainer,
        "eval_one_epoch",
        lambda epoch: replace(
            validation,
            entity_f1=(0.8 if epoch == 10 else 0.9)
            if improves
            else (0.8 if epoch in {10, 12} else 0.7),
        ),
    )

    def train_epoch(epoch):
        with torch.no_grad():
            trainer.model.embedding.weight.fill_(epoch)
        return validation.word_metrics

    monkeypatch.setattr(trainer, "train_one_epoch", train_epoch)
    history = trainer.train()
    assert history.epoch.tolist() == ([11, 12, 13] if improves else [11, 12])
    checkpoint = trainer.artifacts.load_checkpoint()
    assert checkpoint["epoch"] == (11 if improves else 10)
    assert checkpoint["val_entity_f1"] == (0.9 if improves else 0.8)
    for key, value in initial.items():
        expected = torch.full_like(value, 11) if improves else value
        torch.testing.assert_close(trainer.model.state_dict()[key], expected)
        torch.testing.assert_close(checkpoint["model_state_dict"][key], expected)

    baseline = json.loads(
        (trainer.artifacts.output_dir / "initial_metrics.json").read_text()
    )
    assert baseline["epoch"] == 10 and baseline["entity_f1"] == 0.8


@pytest.mark.parametrize("attribute", ["start_epoch", "early_stopping_patience"])
def test_negative_continuation_settings_are_rejected(tmp_path, attribute):
    trainer = make_trainer(tmp_path)
    with pytest.raises(ValueError, match=attribute):
        replace(trainer, **{attribute: -1})


@pytest.mark.parametrize("evaluate_initial", [False, True])
def test_checkpoint_uses_loss_to_break_f1_ties_while_protecting_initial_baseline(
    tmp_path, monkeypatch, evaluate_initial
):
    trainer = make_trainer(tmp_path, epochs=4)
    trainer.evaluate_initial = evaluate_initial
    trainer.early_stopping_patience = 3
    validation = trainer.eval_one_epoch(1)
    scores = [0.5, 0.8, 0.8, 0.8, 0.8]
    losses = [2.0, 3.0, 1.0, 1.0, 1.5]

    def train_epoch(epoch: int):
        """Mark the weights with the epoch that produced them."""
        with torch.no_grad():
            trainer.model.embedding.weight.fill_(epoch)
        return validation.word_metrics

    monkeypatch.setattr(trainer, "train_one_epoch", train_epoch)
    monkeypatch.setattr(
        trainer,
        "eval_one_epoch",
        lambda epoch: replace(
            validation,
            entity_f1=scores[epoch] if evaluate_initial else 0.8,
            word_metrics=replace(validation.word_metrics, loss=losses[epoch]),
        ),
    )
    save = Mock(wraps=LayoutLMArtifacts.save_checkpoint)
    monkeypatch.setattr(
        LayoutLMArtifacts,
        "save_checkpoint",
        lambda store, payload: save(store, payload),
    )

    history = trainer.train()
    assert history.epoch.tolist() == [1, 2, 3, 4]
    expected_saves = [0, 1, 2] if evaluate_initial else [1, 2]
    assert [call.args[1]["epoch"] for call in save.call_args_list] == expected_saves
    assert trainer.artifacts.load_checkpoint()["epoch"] == 2
    assert torch.all(trainer.model.embedding.weight == 2)


def test_token_loss_sums_head_means_without_diluting_gradients():
    weights = nn.Parameter(
        torch.tensor([[0.2, 0.1, -0.5], [0.1, 0.7, -0.4], [0.0, 0.8, 0.1]])
    )
    logits = weights[None, :, None, :] * torch.tensor([1.0, 2.0])[None, None, :, None]
    targets = torch.tensor([[[0, -7], [1, 2], [-7, -7]]])
    criterion = nn.CrossEntropyLoss(ignore_index=-7)

    first = token_loss(logits[:, :1], targets[:, :1], criterion, "Training")
    full = token_loss(logits, targets, criterion, "Training")
    torch.testing.assert_close(
        full,
        first + criterion(logits[0, 1], targets[0, 1]),
    )
    first_grad = torch.autograd.grad(first, weights, retain_graph=True)[0]
    full_grad = torch.autograd.grad(full, weights)[0]
    torch.testing.assert_close(first_grad[0], full_grad[0])
    assert torch.count_nonzero(full_grad[1]) > 0
    assert torch.count_nonzero(full_grad[2]) == 0


@pytest.mark.parametrize(
    "lr_scheduler", [LayoutLMScheduler.COSINE, LayoutLMScheduler.LINEAR]
)
@pytest.mark.parametrize("background_weight", [0.6, 1.0])
def test_layoutlm_training_configures_scheduler_and_loss_weights(
    tmp_path,
    monkeypatch,
    layout_backbone,
    lr_scheduler,
    background_weight,
):
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
    )
    artifacts = LayoutLMArtifacts(
        tmp_path / "reports", checkpoint_path=tmp_path / "weights" / "best.pt"
    )
    dataset = TinyPageDataset()
    loader = DataLoader(dataset, batch_size=1)
    captured = []
    real_trainer = training_module.OCRInvoiceTraining

    def capture_trainer(*args, **kwargs):
        instance = real_trainer(*args, **kwargs)
        captured.append(instance)
        return instance

    monkeypatch.setattr(training_module, "OCRInvoiceTraining", capture_trainer)
    monkeypatch.setattr(training_module.TrainingRun, "run", lambda self: "run-result")

    result = LayoutLMTraining(
        model=model,
        schema=schema,
        device=torch.device("cpu"),
        epochs=2,
        learning_rate=1e-4,
        weight_decay=0.02,
        warmup_ratio=0.25,
        artifacts=artifacts,
        classifier_lr_multiplier=2.5,
        background_weight=background_weight,
        lr_scheduler=lr_scheduler,
    ).train({"train": loader, "val": loader})

    assert result == "run-result"
    trainer = captured[0]
    assert trainer.early_stopping_patience == 3
    if background_weight == 1.0:
        assert trainer.criterion.weight is None
    else:
        torch.testing.assert_close(
            trainer.criterion.weight, torch.tensor([background_weight, 1.0, 1.0])
        )
    expected_midpoint = 0.75 if lr_scheduler == LayoutLMScheduler.COSINE else 2 / 3
    assert trainer.scheduler.lr_lambdas[0](2) == pytest.approx(expected_midpoint)
    lrs = {group["initial_lr"] for group in trainer.optimizer.param_groups}
    assert lrs == {1e-4, 2.5e-4}


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"classifier_lr_multiplier": 0.0}, "classifier_lr_multiplier"),
        ({"background_weight": 0.0}, "background_weight"),
        ({"background_weight": 1.1}, "background_weight"),
    ],
)
def test_layoutlm_training_rejects_invalid_optimization_weights(
    tmp_path, layout_backbone, kwargs, match
):
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
    )
    artifacts = LayoutLMArtifacts(
        tmp_path / "reports", checkpoint_path=tmp_path / "weights" / "best.pt"
    )
    with pytest.raises(ValueError, match=match):
        LayoutLMTraining(
            model=model,
            schema=schema,
            device=torch.device("cpu"),
            epochs=1,
            learning_rate=1e-4,
            weight_decay=0.02,
            warmup_ratio=0.1,
            artifacts=artifacts,
            **kwargs,
        )


def test_document_hybrid_checkpoint_score_and_fallback(tmp_path):
    trainer = make_trainer(tmp_path)
    result = trainer.make_evaluator().evaluate(trainer.val_loader, epoch=1)
    documents = {
        "occurrences": {"spatial_f1": 0.7},
        "normalized_document_accuracy": 0.2,
    }
    result = replace(
        result,
        entity_f1=0.8,
        document_metrics=documents,
        checkpoint_metric=CheckpointMetric.DOCUMENT_HYBRID,
    )
    assert result.score == pytest.approx(
        0.50 * 0.8
        + 0.15 * result.entity_report["macro avg"]["f1-score"]
        + 0.2 * 0.7
        + 0.15 * 0.2
    )
    assert replace(result, document_metrics=None).score == 0.8
    assert replace(result, checkpoint_metric=CheckpointMetric.ENTITY_F1).score == 0.8


def test_hybrid_checkpoint_saves_entity_f1_and_selection_score(tmp_path, monkeypatch):
    trainer = make_trainer(tmp_path, epochs=2)
    trainer.early_stopping_patience = 1
    trainer.checkpoint_metric = CheckpointMetric.DOCUMENT_HYBRID
    validation = trainer.eval_one_epoch(1)
    documents = deepcopy(validation.document_metrics)
    documents["occurrences"]["candidate_recall"] = 0.7
    documents["normalized_document_accuracy"] = 0.2
    result = replace(
        validation,
        entity_f1=0.8,
        document_metrics=documents,
        checkpoint_metric=CheckpointMetric.DOCUMENT_HYBRID,
    )
    monkeypatch.setattr(trainer, "eval_one_epoch", lambda epoch: result)
    monkeypatch.setattr(trainer, "train_one_epoch", lambda epoch: result.word_metrics)
    logger = Mock()
    monkeypatch.setattr("app.extraction.training.logger", logger)
    trainer.train()

    checkpoint = torch.load(trainer.artifacts.checkpoint_path, weights_only=True)
    assert checkpoint["val_entity_f1"] == 0.8
    assert checkpoint["val_selection_score"] == pytest.approx(result.score)
    calls = [call.kwargs for call in logger.info.call_args_list]
    assert any(
        call.get("val_f1") == 0.8 and call.get("val_selection_score") == result.score
        for call in calls
    )
    assert any(
        call.get("best_val_f1") == 0.8
        and call.get("best_val_selection_score") == result.score
        for call in calls
    )


def test_per_head_background_weights_change_only_the_matching_head():
    logits = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]]])
    labels = torch.tensor([[[0, 1], [0, 1]]])
    criteria = nn.ModuleList(
        [
            nn.CrossEntropyLoss(weight=torch.tensor([weight, 1.0]))
            for weight in (0.45, 0.6)
        ]
    )
    loss = token_loss(logits, labels, criteria, "Training")
    expected = sum(
        criterion(logits[0, index], labels[0, index])
        for index, criterion in enumerate(criteria)
    )
    assert loss == pytest.approx(expected.item())


def test_single_classifier_with_one_head_weight_uses_scalar_loss(
    tmp_path, monkeypatch, layout_backbone
):
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
        classifier_mode=ClassifierMode.SINGLE,
    )
    captured = []
    real_trainer = training_module.OCRInvoiceTraining

    def capture_trainer(*args, **kwargs):
        trainer = real_trainer(*args, **kwargs)
        captured.append(trainer)
        return trainer

    monkeypatch.setattr(training_module, "OCRInvoiceTraining", capture_trainer)
    monkeypatch.setattr(training_module.TrainingRun, "run", lambda self: None)
    loader = DataLoader(TinyPageDataset(), batch_size=1)
    LayoutLMTraining(
        model=model,
        schema=schema,
        device=torch.device("cpu"),
        epochs=1,
        learning_rate=1e-4,
        weight_decay=0.0,
        warmup_ratio=0.0,
        artifacts=LayoutLMArtifacts(tmp_path),
        head_background_weights=(0.6,),
    ).train({"train": loader, "val": loader})
    criterion = captured[0].criterion
    assert isinstance(criterion, nn.CrossEntropyLoss)
    logits = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    labels = torch.tensor([[0, 1]])
    assert token_loss(logits, labels, criterion, "Training") == criterion(
        logits.reshape(-1, 3), labels.reshape(-1)
    )


@pytest.mark.parametrize(
    "line_items,background_weight,head_weights,explicit,expected",
    [
        (False, None, None, False, [0.60, 0.60, 0.60]),
        (False, 0.45, None, False, [0.45, 0.45, 0.45]),
        (False, 0.45, None, True, [0.45, 0.45, 0.45]),
        (False, 0.45, (0.45, 0.45, 0.45), False, [0.45, 0.45, 0.45]),
        (False, 0.6, None, False, [0.6, 0.6, 0.6]),
        pytest.param(True, None, None, False, None, id="items-default-unweighted"),
        pytest.param(True, 0.75, None, True, [0.75, 0.75, 0.75], id="items-override"),
    ],
)
def test_grouped_training_configures_head_background_weights(
    tmp_path,
    monkeypatch,
    layout_backbone,
    line_items: bool,
    background_weight: float | None,
    head_weights: tuple[float, ...] | None,
    explicit: bool,
    expected: list[float] | None,
) -> None:
    schema = grouped_training_schema(
        InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY if line_items else FIELD_TO_ENTITY)
    )
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
    )
    captured = []
    real_trainer = training_module.OCRInvoiceTraining

    def capture_trainer(*args, **kwargs):
        trainer = real_trainer(*args, **kwargs)
        captured.append(trainer)
        return trainer

    monkeypatch.setattr(training_module, "OCRInvoiceTraining", capture_trainer)
    monkeypatch.setattr(training_module.TrainingRun, "run", lambda self: None)
    loader = DataLoader(TinyPageDataset(), batch_size=1)
    LayoutLMTraining(
        model=model,
        schema=schema,
        device=torch.device("cpu"),
        epochs=1,
        learning_rate=1e-4,
        weight_decay=0.02,
        warmup_ratio=0.0,
        artifacts=LayoutLMArtifacts(tmp_path),
        background_weight=background_weight,
        head_background_weights=head_weights,
        explicit_background_weight=explicit,
    ).train({"train": loader, "val": loader})
    criterion = captured[0].criterion
    if expected is None:
        assert isinstance(criterion, nn.CrossEntropyLoss)
        assert criterion.weight is None
        return
    actual = (
        [item.weight[0].item() for item in criterion]
        if isinstance(criterion, nn.ModuleList)
        else [criterion.weight[0].item()] * 3
    )
    assert actual == pytest.approx(expected)

    if background_weight is None and head_weights is None:
        groups_by_parameter = {
            id(parameter): group
            for group in captured[0].optimizer.param_groups
            for parameter in group["params"]
        }
        checked = set()
        for name, parameter in model.named_parameters():
            if name.startswith("crf.transitions."):
                decay, multiplier = 0.0, 2.5
                checked.add("crf")
            elif name.startswith("party_adapter.projection.") and name.endswith(
                ".weight"
            ):
                decay, multiplier = 0.02, 1.0
                checked.add("adapter")
            else:
                continue
            group = groups_by_parameter[id(parameter)]
            assert group["initial_lr"] == pytest.approx(1e-4 * multiplier)
            assert group["weight_decay"] == pytest.approx(decay)
        assert checked == {"crf", "adapter"}


@pytest.mark.parametrize(
    "mode", [ClassifierMode.SINGLE, ClassifierMode.INDEPENDENT, ClassifierMode.GROUPED]
)
def test_legacy_checkpoint_uses_weights_for_its_present_heads(
    tmp_path, monkeypatch, layout_backbone, mode
):
    from app.extraction.layoutlm.checkpoint import (
        LayoutLMCheckpoint,
        LayoutLMCheckpointLoader,
    )

    schema = InvoiceLabelSchema(
        {"custom.address": "CUSTOMER_OTHER_ADDRESS"}, grouped_schema_version=1
    )
    model = LayoutLMFieldExtractor(
        model_name="local-tiny",
        grouped_schema_version=1,
        num_labels=schema.num_labels,
        id2label=schema.id2label,
        label2id=schema.label2id,
        classifier_mode=mode,
    )
    artifacts = LayoutLMArtifacts(tmp_path)
    LayoutLMCheckpoint(
        artifacts,
        model.backbone.config,
        schema,
        list(schema.field_to_entity),
        3,
        classifier_mode=mode,
    ).save(model.state_dict(), epoch=1, score=0.5)
    model, _, _ = LayoutLMCheckpointLoader(artifacts, torch.device("cpu")).load(
        artifacts.load_checkpoint()
    )
    captured = []
    real_trainer = training_module.OCRInvoiceTraining

    def capture_trainer(*args, **kwargs):
        trainer = real_trainer(*args, **kwargs)
        captured.append(trainer)
        return trainer

    monkeypatch.setattr(training_module, "OCRInvoiceTraining", capture_trainer)
    monkeypatch.setattr(training_module.TrainingRun, "run", lambda self: None)
    loader = DataLoader(TinyPageDataset(), batch_size=1)
    LayoutLMTraining(
        model=model,
        schema=schema,
        device=torch.device("cpu"),
        epochs=1,
        learning_rate=1e-4,
        weight_decay=0.0,
        warmup_ratio=0.0,
        artifacts=artifacts,
    ).train({"train": loader, "val": loader})
    criterion = captured[0].criterion
    if isinstance(criterion, nn.ModuleList):
        assert len(criterion) == 1
        criterion = criterion[0]
    assert criterion.weight[0].item() == pytest.approx(0.6)
