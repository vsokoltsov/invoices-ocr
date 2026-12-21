"""Check calibration with cached synthetic validation windows."""

from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from app.extraction.layoutlm.calibration import LayoutLMValidationCalibrator
from app.extraction.layoutlm.crf import GroupedBIOCRF
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.schema import InvoiceLabelSchema


class CalibrationDataset(Dataset):
    """Supply one validation page without image or tokenizer downloads."""

    def __init__(self, schema: InvoiceLabelSchema, layout: FieldHeadLayout) -> None:
        """Create supervised words for each head."""
        self.pages = [
            {
                "document_id": "validation-only",
                "page": 0,
                "reference_json": {},
                "words": ["Alpha", "2026", "20.00"],
                "boxes": [[0, 0, 100, 20], [0, 30, 100, 50], [0, 60, 100, 80]],
                "head_groups": [list(group) for group in layout.groups],
            }
        ]
        self.labels = torch.zeros((layout.num_heads, 3), dtype=torch.long)
        for head, group in enumerate(layout.groups):
            self.labels[head, head] = schema.label2id[f"B-{group[0]}"]

    def __len__(self) -> int:
        """Return the number of validation windows."""
        return 2

    def __getitem__(self, index: int) -> dict:
        """Return a fixed supervised window."""
        return {
            "input_ids": torch.zeros(3, dtype=torch.long),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "bbox": torch.zeros(3, 4, dtype=torch.long),
            "pixel_values": torch.zeros(3, 2, 2),
            "word_ids": torch.arange(3),
            "page_index": torch.tensor(0),
            "labels": self.labels,
        }


@pytest.mark.parametrize("false_positive", [False, True])
def test_calibration_runs_one_forward_per_batch_and_one_final_marginal_pass(
    layout_backbone, monkeypatch, false_positive: bool
) -> None:
    schema = grouped_training_schema(InvoiceLabelSchema())
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
        use_crf=True,
    )
    dataset = CalibrationDataset(schema, model.layout)
    logits = torch.nn.functional.one_hot(dataset.labels, schema.num_labels).float() * 4
    # Bias can recover this gold span, but must not cross the precision floor.
    label = int(dataset.labels[0, 0])
    logits[0, 0, label] = 4.0
    logits[0, 0, 0] = 4.10
    dataset.labels[0, 2] = label
    logits[0, 2, :] = 0.0
    logits[0, 2, label] = 4.0
    if false_positive:
        logits[0, 1, label] = 3.95
    forward = Mock(return_value=logits.unsqueeze(0))
    monkeypatch.setattr(model, "forward", forward)
    assert model.crf is not None
    marginals = Mock(wraps=model.crf.marginals)
    decode = Mock(wraps=model.crf.decode)
    monkeypatch.setattr(model.crf, "marginals", marginals)
    monkeypatch.setattr(model.crf, "decode", decode)
    result = LayoutLMValidationCalibrator(model, schema, torch.device("cpu")).calibrate(
        DataLoader(dataset, batch_size=1)
    )
    assert forward.call_count == 2
    assert marginals.call_count == 1
    assert decode.call_count == 16
    assert [call.kwargs["head_index"] for call in decode.call_args_list[:-1]] == [
        head for head in range(3) for _ in range(5)
    ]
    assert result["o_bias"] == [0.0 if false_positive else 0.16, 0.0, 0.0]
    assert model.min_selection_confidence == result["min_selection_confidence"]


@pytest.mark.parametrize("head", [0, 1])
def test_single_head_decode_matches_full_decode(head: int) -> None:
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {
            0: "O",
            1: "B-A",
            2: "I-A",
            3: "B-B",
            4: "I-B",
        },
    )
    emissions = torch.randn(2, 2, 4, 5)
    words = torch.tensor([[-1, 0, 1, -1], [0, 0, 1, 2]])
    assert torch.equal(
        crf.decode(emissions, words, head_index=head)[:, head],
        crf.decode(emissions, words)[:, head],
    )


def test_failed_checkpoint_write_preserves_saved_weights(tmp_path, monkeypatch) -> None:
    from app.extraction.layoutlm.artifacts import LayoutLMArtifacts

    artifacts = LayoutLMArtifacts(tmp_path)
    artifacts.save_checkpoint({"epoch": 5})
    original = artifacts.checkpoint_path.read_bytes()

    def fail_write(self: LayoutLMArtifacts, path, payload: dict) -> None:
        """Simulate a partial write on a full disk."""
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(LayoutLMArtifacts, "save_weights", fail_write)
    with pytest.raises(OSError, match="disk full"):
        artifacts.save_calibration({"epoch": 6}, {"o_bias": [0.0, 0.0, 0.0]})
    assert artifacts.checkpoint_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [artifacts.checkpoint_path]


@pytest.mark.parametrize(
    ("row_scores", "spatial", "anls", "selected"),
    [
        pytest.param((0.52, 0.52), 0.60, 0.70, -0.12, id="half-step-gain"),
        pytest.param((0.60, 0.60), 0.59, 0.70, 0.0, id="spatial-drop"),
        pytest.param((0.60, 0.60), 0.60, 0.69, 0.0, id="anls-drop"),
        pytest.param((0.509, 0.509), 0.65, 0.70, 0.0, id="small-gain"),
        pytest.param((0.90, 0.49), 0.60, 0.70, 0.0, id="uncertain-gain"),
    ],
)
def test_item_calibration_checks_negative_bias_against_document_score(
    layout_backbone,
    monkeypatch: pytest.MonkeyPatch,
    row_scores: tuple[float, float],
    spatial: float,
    anls: float,
    selected: float,
) -> None:
    from app.extraction.enums import ITEM_FIELD_TO_ENTITY
    from app.extraction.layoutlm.evaluation import LayoutLMEvaluation

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    model = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
        use_crf=True,
    )
    dataset = CalibrationDataset(schema, model.layout)
    emissions = (
        torch.nn.functional.one_hot(dataset.labels, schema.num_labels).float() * 4
    )
    emissions[0, 2, int(dataset.labels[0, 0])] = 4.04
    monkeypatch.setattr(model, "forward", Mock(return_value=emissions.unsqueeze(0)))

    def compute(evaluator: LayoutLMEvaluation, loader: DataLoader) -> Mock:
        """Make the validation document score depend on the tested bias."""
        crf = evaluator.model.crf
        assert isinstance(crf, GroupedBIOCRF)
        assert crf.o_bias is not None
        negative = crf.o_bias[0] < 0
        scores = row_scores if negative else (0.50, 0.50)
        if crf.o_bias[0] == -0.24:
            scores = tuple(value - 0.001 for value in scores)
        row_f1 = sum(scores) / len(scores)
        spatial_f1 = spatial if negative else 0.60
        return Mock(
            line_items_only=True,
            line_item_validation_score=0.35 * spatial_f1 + 0.65 * row_f1,
            document_metrics={
                "spatial_occurrence_f1": spatial_f1,
                "bipartite_row_f1_2d": row_f1,
                "item_description_mean_anls": anls if negative else 0.70,
                "rows": [{"bipartite_row_f1_2d": value} for value in scores],
            },
        )

    monkeypatch.setattr(LayoutLMEvaluation, "compute", compute)
    result = LayoutLMValidationCalibrator(model, schema, torch.device("cpu")).calibrate(
        DataLoader(dataset, batch_size=1)
    )
    assert result["o_bias"][0] == selected
    assert model.crf is not None
    assert model.crf.o_bias == tuple(result["o_bias"])
