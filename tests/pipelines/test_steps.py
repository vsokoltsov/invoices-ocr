from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from app.aggregates.layoutlm.params import LayoutLMTrainingParams
from app.datasets.source import ResolvedDataset
from app.datasets.split import DatasetsSplit
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.metrics import TrainResult
from app.extraction.results import EvaluationResult, TrainingResult
from app.pipelines.dataloader import DataLoaders
from app.pipelines.evaluate import EvaluateCheckpoint
from app.pipelines.layoutlm.pipeline import LayoutLMTrainingPipeline
from app.pipelines.layoutlm.preprocess import LayoutLMPreprocess
from app.pipelines.loading import DocileDataset
from app.pipelines.preprocess import PreprocessResult
from app.pipelines.timing import StageTimings
from app.pipelines.training import TrainingRun


class FrameLoaders(DataLoaders):
    def create_dataset(self, frame, *, training):
        return TensorDataset(torch.tensor(frame["value"].tolist()))


def collate_values(samples):
    return torch.stack([sample[0] for sample in samples]) + 100


def test_loaders_repeat_training_shuffle_keep_evaluation_order_and_use_collator():
    frame = pd.DataFrame({"value": range(20)})
    split = DatasetsSplit(frame, frame.iloc[:3], frame.iloc[3:6])
    step = FrameLoaders(
        device=torch.device("cpu"),
        batch_size=4,
        random_seed=17,
        collate_fn=collate_values,
    )
    result = PreprocessResult(split, split)
    first, second = step.build(result), step.build(result)
    order = torch.cat(list(first["train"]))
    assert torch.equal(order, torch.cat(list(second["train"])))
    assert sorted(order.tolist()) == list(range(100, 120))
    assert order.tolist() != list(range(100, 120))
    assert torch.cat(list(first["val"])).tolist() == [100, 101, 102]
    assert torch.cat(list(first["test"])).tolist() == [103, 104, 105]
    assert not first["train"].pin_memory


@pytest.mark.parametrize("split_mode", ["official", "vendors", "random"])
def test_load_validation_reads_payloads_by_validation_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split_mode: str
) -> None:
    frame = pd.DataFrame(
        {
            "document_id": list("abcdefgh"),
            "split": ["train"] * 6
            + ["val", "test" if split_mode == "official" else "val"],
            "json_data": ["{}"] * 8,
            "text_with_boxes": ["ocr"] * 8,
        }
    )
    official = split_mode != "random"
    expected = DatasetsSplit.from_source(frame, 42, use_official_split=official)
    path = tmp_path / "source.parquet"
    frame.to_parquet(path, index=False)
    read_parquet = ResolvedDataset.read_parquet
    reads = []

    def record_read(source: ResolvedDataset, **kwargs) -> pd.DataFrame:
        """Record all projections and filters before loading the test data."""
        reads.append(kwargs)
        return read_parquet(source, **kwargs)

    monkeypatch.setattr(ResolvedDataset, "read_parquet", record_read)
    actual = DocileDataset(path, frozenset(frame.columns)).load_validation(
        42, use_official_split=official
    )
    assert actual.to_dict("records") == expected.val.to_dict("records")
    assert reads == [
        {"columns": ["document_id", "split"] if official else ["document_id"]},
        *(
            [
                {
                    "columns": ["document_id", "json_data"],
                    "filters": [("document_id", "in", list("abcdef"))],
                }
            ]
            if split_mode == "vendors"
            else []
        ),
        {"filters": [("document_id", "in", expected.val.document_id.tolist())]},
    ]

    before_rejected = len(reads)
    test_id = expected.test.document_id.iloc[0]
    with pytest.raises(ValueError, match="Document IDs outside validation"):
        DocileDataset(path, frozenset(frame.columns), [test_id]).load_validation(
            42, use_official_split=official
        )
    assert reads[before_rejected:] == reads[: before_rejected - 1]

    reads.clear()
    development = DocileDataset(path, frozenset(frame.columns)).load_development(
        42, use_official_split=official
    )
    assert development.train.to_dict("records") == expected.train.to_dict("records")
    assert development.val.to_dict("records") == expected.val.to_dict("records")
    assert development.test.empty
    assert reads[-1] == {
        "filters": [
            (
                "document_id",
                "in",
                [*expected.train.document_id, *expected.val.document_id],
            )
        ]
    }


def test_training_validation_gate_skips_test_preparation_and_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "document_id": list("abcdefgh"),
            "split": ["train"] * 6 + ["val", "test"],
            "json_data": ["{}"] * 8,
            "text_with_boxes": ["ocr"] * 8,
            "pdf_path": ["unused.pdf"] * 8,
            "value": range(8),
        }
    ).to_parquet(path, index=False)
    artifacts = LayoutLMArtifacts(tmp_path / "output")
    train_result = TrainingResult(artifacts.checkpoint_path, artifacts.history_path)
    metrics_path = artifacts.output_dir / "validation_metrics.json"
    preprocessed = []

    def prepare_partition(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Record all document IDs that reach page preparation."""
        preprocessed.extend(frame.document_id)
        return frame, frame.iloc[:0]

    def finish_validation(
        train_result: TrainingResult,
        dataloaders: dict[str, DataLoader],
        *,
        timings: StageTimings | None = None,
    ) -> EvaluationResult:
        """Check the loaders that cross the promotion gate."""
        assert set(dataloaders) == {"train", "val"}
        assert timings is not None
        return EvaluationResult(train_result.checkpoint_path, metrics_path)

    def unexpected_publication(self: LayoutLMTrainingPipeline) -> None:
        """Fail if the validation run opens the publisher."""
        pytest.fail("Validation training must not open the publisher")

    pipeline = LayoutLMTrainingPipeline(
        Mock(
            spec=LayoutLMTrainingParams,
            dataset_path=str(path),
            document_ids=[],
            random_seed=42,
            overfit=False,
            use_official_split=True,
        )
    )
    preprocess = LayoutLMPreprocess(Mock(), artifacts)
    monkeypatch.setattr(preprocess, "prepare_partition", prepare_partition)
    monkeypatch.setattr(pipeline, "prepare_run", lambda: None)
    pipeline.__dict__.update(
        preprocess_step=preprocess,
        artifacts=artifacts,
        device=torch.device("cpu"),
        loader_step=FrameLoaders(device=torch.device("cpu"), batch_size=1),
        evaluation_step=SimpleNamespace(eval_validation=finish_validation),
    )
    monkeypatch.setattr(
        pipeline,
        "train_prepared",
        lambda dataloaders, preprocess_result, split: train_result,
    )
    monkeypatch.setattr(
        type(pipeline), "publisher_step", property(unexpected_publication)
    )
    assert pipeline.run_validation().metrics_path == metrics_path
    assert preprocessed == list("abcdefg")
    assert pd.read_csv(artifacts.manifest_path).document_id.tolist() == preprocessed
    assert not (artifacts.output_dir / "test_rejected.csv").exists()


@pytest.mark.parametrize("failed", [False, True])
def test_training_run_releases_model_on_success_or_failure(tmp_path, failed):
    trainer, model = Mock(), Mock()
    artifacts = SimpleNamespace(
        checkpoint_location=tmp_path / "best.pt", history_path=tmp_path / "history.csv"
    )
    run = TrainingRun(trainer, model, artifacts)
    if failed:
        trainer.train.side_effect = RuntimeError("training failed")
        with pytest.raises(RuntimeError, match="training failed"):
            run.run()
    else:
        assert run.run() == TrainingResult(
            artifacts.checkpoint_location, artifacts.history_path
        )
    trainer.train.assert_called_once_with()
    model.to.assert_called_once_with("cpu")


@pytest.mark.parametrize("failed", [False, True])
def test_evaluation_releases_model_and_writes_metrics_only_on_success(tmp_path, failed):
    model, evaluator = Mock(), Mock()
    evaluator.evaluate.return_value = TrainResult(0.25)
    if failed:
        evaluator.evaluate.side_effect = RuntimeError("evaluation failed")

    class EvaluationStep(EvaluateCheckpoint):
        def load_evaluator(self):
            return model, evaluator, 3

    artifacts = LayoutLMArtifacts(tmp_path)
    step = EvaluationStep(artifacts=artifacts, device=torch.device("cpu"))
    train_result = TrainingResult(artifacts.checkpoint_path, artifacts.history_path)
    loader = Mock()
    if failed:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            step.eval(train_result, {"test": loader})
        assert not artifacts.test_metrics_path.exists()
    else:
        result = step.eval(train_result, {"test": loader})
        assert result.checkpoint_path == artifacts.checkpoint_path
        assert artifacts.read_json(result.metrics_path) == {"loss": 0.25}
    evaluator.evaluate.assert_called_once_with(loader, epoch=3)
    model.to.assert_called_once_with("cpu")
