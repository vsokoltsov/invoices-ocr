import json
import math
from dataclasses import asdict
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.evaluation import LayoutLMEvaluation
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.layoutlm.metrics import ValidationMetricsResult
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.layoutlm.publisher import ClearMLPublisher
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.metrics import WindowMetrics
from app.extraction.results import TrainingResult
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.layoutlm.evaluate import EvaluateTraining


def test_auxiliary_predictions_map_to_o_in_public_word_and_entity_metrics() -> None:
    schema = grouped_training_schema(InvoiceLabelSchema({"subtotal.total": "TOTAL"}))
    evaluator = LayoutLMEvaluation(
        model=torch.nn.Identity(),
        metrics=WindowMetrics(schema.id2label),
        schema=schema,
        collect_diagnostics=True,
        device=torch.device("cpu"),
        criterion=torch.nn.CrossEntropyLoss(),
    )
    evaluator._pages = [
        {
            "document_id": "doc",
            "page": 0,
            "reference_json": {},
            "head_groups": [["TOTAL", "AMOUNT_NET", "AMOUNT_DUE"]],
            "words": ["20.00", "75.00"],
            "boxes": [[0, 0, 100, 100], [100, 0, 200, 100]],
        }
    ]
    labels = torch.tensor(
        [[[schema.label2id["B-AMOUNT_NET"], schema.label2id["B-TOTAL"]]]]
    )
    logits = torch.full((1, 1, 2, schema.num_labels), -5.0)
    logits[0, 0, 0, schema.label2id["B-AMOUNT_NET"]] = 5.0
    logits[0, 0, 1, schema.label2id["B-TOTAL"]] = 5.0
    evaluator.update(
        {"page_index": torch.tensor([0]), "word_ids": torch.tensor([[0, 1]])},
        logits,
        labels,
        torch.tensor(1.0),
    )

    result = evaluator.metrics.compute()

    assert result.word_metrics.bio_word_accuracy == 1.0
    assert result.entity_f1 == 1.0
    assert evaluator._words[0]["predicted_label"] == "O"
    expected_net = (
        logits[0, 0, 0]
        .softmax(-1)[[schema.label2id["B-AMOUNT_NET"], schema.label2id["I-AMOUNT_NET"]]]
        .sum()
        .item()
    )
    assert expected_net > 0.99
    inspector = DocumentJSONInspector(schema)
    for rows in (evaluator._words, evaluator._diagnostic_words):
        assert rows[0]["amount_net"] == pytest.approx(expected_net)
        assert rows[0]["amount_due"] < 0.01
        payload, _, _ = inspector.inspect(pd.DataFrame(rows), evaluator._pages, epoch=1)
        document = payload["documents"][0]
        assert document["predicted_json"] == {"subtotal": {"total": "75.00"}}
        assert document["entities"][0]["auxiliary_spans"] == [
            {
                "entity": "AMOUNT_NET",
                "confidence": pytest.approx(expected_net),
                "page": 0,
                "bbox": [0, 0, 100, 100],
            }
        ]


@pytest.mark.parametrize("split", ["test", "val"])
def test_evaluation_loads_saved_weights_without_live_trainer(
    document_row,
    layout_tokenizer,
    image_processor,
    layout_backbone,
    tmp_path,
    split: str,
) -> None:
    schema = InvoiceLabelSchema()
    pages = InvoicePreprocessor(schema.field_to_entity).prepare_document(document_row)
    dataset = InvoiceDataset(
        pages,
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(
            LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path / "images")
        ),
        max_length=8,
    )
    model = LayoutLMFieldExtractor(
        "local-tiny", schema.num_labels, schema.id2label, schema.label2id
    )
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "local-tiny",
            "field_to_entity": schema.field_to_entity,
            "labels": list(schema.labels),
            "fields": list(schema.field_to_entity),
            "epoch": 3,
        },
        checkpoint_path,
    )
    # The in-memory classifier cannot be used to produce valid metrics now.
    with torch.no_grad():
        model.classifier.weight.fill_(float("nan"))
    step = EvaluateTraining(
        LayoutLMArtifacts(tmp_path / "reports", checkpoint_path=checkpoint_path),
        torch.device("cpu"),
    )
    evaluate = step.eval_validation if split == "val" else step.eval
    result = evaluate(
        TrainingResult(checkpoint_path, tmp_path / "history.csv"),
        {split: DataLoader(dataset, batch_size=2)},
    )
    assert result.checkpoint_path == checkpoint_path
    assert result.metrics_path.name == (
        "validation_metrics.json" if split == "val" else "test_metrics.json"
    )
    metrics = json.loads(result.metrics_path.read_text())
    assert math.isfinite(metrics["word_metrics"]["loss"])
    assert metrics["entity_report"]["SELLER_NAME"]["support"] == 1
    assert "occurrences" in metrics["document_metrics"]


@pytest.mark.parametrize(
    ("items", "bias", "expected"),
    [
        (True, (-0.08, 0.24, -0.16), {"o_bias": (0.0, 0.24, 0.0)}),
        (True, (0.0, 0.24, 0.0), {}),
        (False, (-0.08, 0.24, -0.16), {}),
    ],
)
def test_item_negative_bias_changes_decode_but_not_marginal_o_scores(
    layout_backbone,
    monkeypatch: pytest.MonkeyPatch,
    items: bool,
    bias: tuple[float, ...],
    expected: dict,
) -> None:
    schema = grouped_training_schema(
        InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY) if items else InvoiceLabelSchema()
    )
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
        use_crf=True,
        o_bias=bias,
    )
    assert model.crf is not None
    decode = Mock(wraps=model.crf.decode)
    marginals = Mock(wraps=model.crf.marginals)
    monkeypatch.setattr(model.crf, "decode", decode)
    monkeypatch.setattr(model.crf, "marginals", marginals)
    evaluator = LayoutLMEvaluation(
        model=model,
        metrics=WindowMetrics(schema.id2label),
        schema=schema,
        device=torch.device("cpu"),
        criterion=torch.nn.CrossEntropyLoss(),
    )
    evaluator._pages = [
        {
            "document_id": "doc",
            "page": 0,
            "head_groups": [list(group) for group in model.layout.groups],
            "words": ["Alpha"],
            "boxes": [[0, 0, 100, 100]],
        }
    ]
    words = torch.tensor([[0]])
    labels = torch.zeros((1, model.layout.num_heads, 1), dtype=torch.long)
    logits = torch.zeros((*labels.shape, schema.num_labels))
    for head, group in enumerate(model.layout.groups):
        logits[0, head, 0, schema.label2id[f"B-{group[0]}"]] = 0.04

    evaluator.update(
        {"page_index": torch.tensor([0]), "word_ids": words},
        logits,
        labels,
        torch.tensor(0.0),
    )

    decode.assert_called_once_with(logits, words)
    marginals.assert_called_once_with(logits, words, **expected)
    if bias[0] < 0:
        assert evaluator._words[0]["predicted_label"] == "O"


class OccurrenceDataset(Dataset):
    def __init__(self):
        reference = {
            "invoice": {
                "seller_name": {
                    "value": "A B",
                    "source_values": ["A B", "C"],
                    "pages": [0, 1],
                    "bbox": [[0.1, 0.1, 0.3, 0.2], [0.1, 0.1, 0.2, 0.2]],
                }
            }
        }
        self.pages = [
            {
                "document_id": "doc",
                "page": page,
                "reference_json": reference,
                "words": words,
                "boxes": boxes,
            }
            for page, words, boxes in (
                (0, ["A", "B"], [[100, 100, 200, 200], [200, 100, 300, 200]]),
                (1, ["C", "Extra"], [[100, 100, 200, 200], [400, 100, 500, 200]]),
            )
        ]
        # Reverse sample order to exercise page reconstruction across batches.
        self.samples = [
            {
                "input_ids": torch.tensor([0, token, 0]),
                "attention_mask": torch.ones(3, dtype=torch.long),
                "bbox": torch.zeros(3, 4, dtype=torch.long),
                "pixel_values": torch.zeros(3, 2, 2),
                "labels": torch.tensor([-100, gold, -100]),
                "word_ids": torch.tensor([-1, word, -1]),
                "page_index": torch.tensor(page),
            }
            for token, gold, word, page in [
                (4, 0, 1, 1),
                (3, 1, 0, 1),
                (2, 1, 1, 0),
                (1, 1, 0, 0),
            ]
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class OccurrenceTagger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        predictions = torch.tensor([0, 1, 2, 1, 1])[input_ids]
        strengths = torch.tensor([1.0, 8.0, 8.0, 10.0, 12.0])[input_ids]
        return torch.nn.functional.one_hot(
            predictions, 3
        ).float() * strengths.unsqueeze(-1)


def test_normal_evaluation_returns_occurrence_scores_without_inspection(tmp_path):
    schema = InvoiceLabelSchema({"invoice.seller_name": "SELLER_NAME"})
    dataset, model = OccurrenceDataset(), OccurrenceTagger()
    evaluator = LayoutLMEvaluation(
        model=model,
        device=torch.device("cpu"),
        criterion=torch.nn.CrossEntropyLoss(ignore_index=-100),
        metrics=WindowMetrics(schema.id2label),
        schema=schema,
    )
    result = evaluator.evaluate(DataLoader(dataset, batch_size=2), epoch=1)
    assert model.calls == 2
    assert result.document_metrics is not None
    assert result.document_metrics["occurrences"]["true_positives"] == 2
    assert result.scalars["occurrence_precision"] == pytest.approx(2 / 3)
    assert result.scalars["occurrence_recall"] == 1
    assert result.scalars["occurrence_f1"] == pytest.approx(0.8)
    assert result.scalars["candidate_recall"] == 1
    assert result.document_metrics["fields"][0]["value_accuracy"] == 0
    assert result.score == result.entity_f1
    assert not list(tmp_path.iterdir())
    saved = json.loads(json.dumps(asdict(result)))
    assert ValidationMetricsResult.from_dict(saved) == result
    publisher = ClearMLPublisher(LayoutLMArtifacts(tmp_path))
    assert publisher.test_scalars(saved) == result.scalars
    saved.pop("document_metrics")
    assert "occurrence_f1" not in publisher.test_scalars(saved)
    assert publisher.test_scalars(saved)["entity_f1"] == result.entity_f1
    # A repeated evaluation must not retain candidates from the first pass.
    repeated = evaluator.evaluate(DataLoader(dataset, batch_size=1), epoch=2)
    assert repeated.document_metrics == result.document_metrics
    assert repeated.scalars == pytest.approx(result.scalars)
    # Remove the extra prediction: the selected C is an annotated alternative
    # to the stored first value A B.
    dataset.samples[0]["input_ids"][1] = 0
    alternative = evaluator.evaluate(DataLoader(dataset, batch_size=2), epoch=3)
    assert alternative.document_metrics is not None
    assert alternative.document_metrics["fields"][0]["value_accuracy"] == 1
    assert alternative.scalars["exact_document_accuracy"] == 1
    assert alternative.scalars["occurrence_f1"] == 1
