import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MT5Config, MT5ForConditionalGeneration, PreTrainedTokenizerFast

from app.aggregates.mt5.params import MT5MultiPageMode, MT5Precision, MT5TrainingParams
from app.aggregates.pipeline import ClearMLPipelineParams
from app.datasets.split import DatasetsSplit
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5 import model as mt5_model
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.publisher import ClearMLPublisher
from app.pipelines.clearml import pipeline as pipeline_module
from app.pipelines.clearml.pipeline import MT5ClearMLPipeline
from app.pipelines.clearml.stages import ModelStages
from app.pipelines.loading import DocileDataset
from app.pipelines.mt5 import evaluate as mt5_evaluate_module
from app.pipelines.mt5 import pipeline as mt5_pipeline_module
from app.pipelines.mt5.evaluate import MT5EvaluateTraining
from app.pipelines.mt5.pipeline import MT5TrainingPipeline


def _tokenizer():
    tokens = ["<pad>", "<unk>", "</s>", "<s>", "Acme", "100.00"]
    backend = Tokenizer(
        WordLevel(
            {token: index for index, token in enumerate(tokens)}, unk_token="<unk>"
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tokenizer.add_tokens(MT5TargetCodec.special_tokens(), special_tokens=True)
    return tokenizer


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
    return mt5_model.MT5FieldGenerator(
        model_name="local-tiny",
        tokenizer=tokenizer,
        precision="fp32",
        backbone=MT5ForConditionalGeneration(config),
        field_to_entity=FIELD_TO_ENTITY,
    )


def _source_frame(directory):
    rows = []
    for index in range(12):
        if index < 8:
            split = "train"
        elif index < 10:
            split = "val"
        else:
            split = "test"
        seller = f"Seller{index}"
        rows.append(
            {
                "document_id": f"doc-{index}",
                "split": split,
                "pdf_path": str(directory / f"doc-{index}.pdf"),
                "json_data": {
                    "metadata": {"page_count": 1},
                    "invoice": {
                        "seller_name": {
                            "value": seller,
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
                    {
                        "text": seller,
                        "start": 0,
                        "page": 0,
                        "bbox": [0.1, 0.1, 0.6, 0.2],
                    },
                    {
                        "text": "100.00",
                        "start": len(seller) + 1,
                        "page": 0,
                        "bbox": [0.1, 0.4, 0.6, 0.5],
                    },
                ],
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def offline_mt5(monkeypatch, tmp_path):
    tokenizer = _tokenizer()
    monkeypatch.setattr(mt5_pipeline_module, "load_mt5_tokenizer", lambda _: tokenizer)
    monkeypatch.setattr(
        mt5_pipeline_module,
        "MT5FieldGenerator",
        lambda **kwargs: _tiny_generator(kwargs["tokenizer"]),
    )
    monkeypatch.setattr(ClearMLPublisher, "run", lambda self: "clearml-model-id")
    return tokenizer


def _params(tmp_path, **overrides):
    values: dict[str, Any] = dict(
        dataset_path=str(tmp_path / "source.parquet"),
        model_name="local-tiny",
        output_dir=str(tmp_path / "output"),
        checkpoint_path=str(tmp_path / "output" / "best.pt"),
        diagnostic_dir=str(tmp_path / "diagnostics"),
        max_source_length=64,
        max_target_length=64,
        num_epoch=1,
        batch_size=2,
        gradient_accumulation_steps=1,
        dataloader_num_workers=0,
        random_seed=42,
        use_official_split=True,
        device="cpu",
    )
    values.update(overrides)
    return MT5TrainingParams(**values)


def test_mt5_pipeline_runs_validation_only_and_full_run_offline(
    offline_mt5, tmp_path, monkeypatch
):
    source = tmp_path / "source.parquet"
    _source_frame(tmp_path).to_parquet(source, index=False)

    validation_params = _params(tmp_path, output_dir=str(tmp_path / "val_out"))
    validation_pipeline = MT5TrainingPipeline(validation_params)
    replay = Mock(wraps=validation_pipeline.evaluation_step.eval_validation)
    monkeypatch.setattr(validation_pipeline.evaluation_step, "eval_validation", replay)
    validation_result = validation_pipeline.run_validation()
    replay.assert_not_called()
    assert validation_result.metrics_path.is_file()
    assert (tmp_path / "val_out" / "validation_metrics.json").is_file()
    assert (tmp_path / "val_out" / "history.csv").is_file()
    assert (tmp_path / "val_out" / "stage_timings.csv").is_file()
    assert (tmp_path / "val_out" / "split_manifest.csv").is_file()
    assert not (tmp_path / "val_out" / "test_metrics.json").exists()

    full_params = _params(tmp_path, output_dir=str(tmp_path / "run_out"))
    pipeline = MT5TrainingPipeline(full_params)
    approval = Mock()
    monkeypatch.setattr(mt5_evaluate_module, "require_mt5_test_approval", approval)
    result = pipeline.run()
    assert approval.called
    assert result == "clearml-model-id"
    for name in (
        "split_manifest.csv",
        "config.json",
        "history.csv",
        "stage_timings.csv",
        "test_metrics.json",
        "validation_metrics.json",
    ):
        assert (tmp_path / "run_out" / name).is_file(), name
    assert (tmp_path / "run_out" / "processor" / "tokenizer.json").is_file()
    test_diagnostics = tmp_path / "diagnostics" / "test"
    for name in (
        "document_fields.csv",
        "document_metrics.jsonl",
        "per_entity.csv",
        "entity_errors.csv",
        "prediction_contract.json",
    ):
        assert (test_diagnostics / name).is_file(), name
    metrics = json.loads((tmp_path / "run_out" / "test_metrics.json").read_text())
    assert metrics["split"] == "test"
    assert "schema_validity_rate" in metrics
    assert metrics["reference_leakage_in_inference"] == 0
    config = json.loads((tmp_path / "run_out" / "config.json").read_text())
    assert config["model_name"] == "local-tiny"
    assert config["selected_epoch"] == 1
    assert config["train_val_vendor_overlap"] == 0.0 or pipeline.vendor_overlap == 0.0
    stages = pd.read_csv(tmp_path / "run_out" / "stage_timings.csv")
    assert "publish" in stages["stage"].tolist()


@pytest.mark.parametrize("labels", ["missing", "changed"])
def test_mt5_rejects_unverified_membership_before_opening_test_payloads(
    tmp_path, monkeypatch, labels
):
    frame = _source_frame(tmp_path)
    if labels == "missing":
        frame = frame.drop(columns="split")
        error = "does not have valid official split labels"
    else:
        frame["split"] = frame["split"].replace({"val": "test", "test": "val"})
        error = "split does not match the approved validation IDs"
    frame.to_parquet(tmp_path / "source.parquet", index=False)
    payload_reader = Mock()
    monkeypatch.setattr(DocileDataset, "_read_documents", payload_reader)
    pipeline = MT5TrainingPipeline(_params(tmp_path))

    with pytest.raises(ValueError, match=error):
        pipeline.source.load_approved_split(42, validation_ids=["doc-8", "doc-9"])

    payload_reader.assert_not_called()


def test_mt5_resolves_official_docile_vendor_split_before_test_loading(tmp_path):
    frame = _source_frame(tmp_path)
    frame["split"] = frame["split"].replace({"val": "train", "test": "val"})
    frame.to_parquet(tmp_path / "source.parquet", index=False)
    expected = DatasetsSplit.from_source(frame, random_seed=42, use_official_split=True)
    pipeline = MT5TrainingPipeline(_params(tmp_path))

    actual = pipeline.source.load_approved_split(
        42, validation_ids=expected.val.document_id.tolist()
    )

    assert actual.val.document_id.tolist() == expected.val.document_id.tolist()
    assert actual.test.document_id.tolist() == ["doc-10", "doc-11"]


def test_mt5_pipeline_blocks_test_loading_before_approval(tmp_path, monkeypatch):
    pipeline = MT5TrainingPipeline(_params(tmp_path))
    run_validation = Mock(
        return_value=SimpleNamespace(checkpoint_path=pipeline.artifacts.checkpoint_path)
    )
    check = Mock(side_effect=ValueError("Held-out mT5 test requires validation"))
    load_source = Mock()
    monkeypatch.setattr(pipeline, "run_validation", run_validation)
    monkeypatch.setattr(pipeline.evaluation_step, "check_test_approval", check)
    monkeypatch.setattr(pipeline, "load_source", load_source)

    with pytest.raises(ValueError, match="Held-out mT5 test requires validation"):
        pipeline.run()

    check.assert_called_once()
    load_source.assert_not_called()


def test_mt5_pipeline_replays_best_checkpoint_when_later_diagnostics_exist(
    offline_mt5, tmp_path, monkeypatch
):
    _source_frame(tmp_path).to_parquet(tmp_path / "source.parquet", index=False)
    pipeline = MT5TrainingPipeline(_params(tmp_path, num_epoch=2))
    evaluator = pipeline.training_step.evaluator
    assert evaluator is not None
    evaluate = evaluator.evaluate

    def tied_evaluation(*args, **kwargs):
        return replace(evaluate(*args, **kwargs), score=0.0)

    monkeypatch.setattr(evaluator, "evaluate", tied_evaluation)
    replay = Mock(wraps=pipeline.evaluation_step.eval_validation)
    monkeypatch.setattr(pipeline.evaluation_step, "eval_validation", replay)

    result = pipeline.run_validation()

    replay.assert_called_once()
    assert (
        json.loads(result.metrics_path.read_text(encoding="utf-8"))["selected_epoch"]
        == 1
    )
    diagnostic = tmp_path / "diagnostics" / "validation" / "document_metrics.jsonl"
    assert json.loads(diagnostic.read_text(encoding="utf-8"))["epoch"] == 1


@pytest.mark.parametrize("precision", list(MT5Precision))
def test_mt5_evaluator_restores_checkpoint_with_requested_precision(
    tmp_path, monkeypatch, precision
):
    pipeline = MT5TrainingPipeline(_params(tmp_path, precision=precision))
    load = Mock(
        return_value=(
            Mock(),
            {
                "max_target_length": 192,
                "num_beams": 1,
                "constrain_decoding": False,
                "multi_page_mode": "page_chunk",
                "epoch": 4,
            },
        )
    )
    monkeypatch.setattr(mt5_evaluate_module.MT5CheckpointLoader, "load", load)
    monkeypatch.setattr(mt5_evaluate_module, "_tokenizer_from_artifacts", Mock())
    step = MT5EvaluateTraining(pipeline.artifacts, pipeline.device, precision=precision)

    _, evaluator, epoch = step.load_evaluator(split="validation")

    load.assert_called_once_with(
        checkpoint=None, device=pipeline.device, precision=precision
    )
    assert evaluator.multi_page_mode == MT5MultiPageMode.PAGE_CHUNK
    assert epoch == 4


def test_mt5_clearml_stages_keep_test_payloads_closed(
    offline_mt5, tmp_path, monkeypatch
):
    _source_frame(tmp_path).to_parquet(tmp_path / "source.parquet", index=False)
    pipeline = MT5TrainingPipeline(_params(tmp_path))
    stages = ModelStages(pipeline)
    load_source = Mock(side_effect=AssertionError("Test payloads must stay closed"))
    monkeypatch.setattr(pipeline, "load_source", load_source)
    prepared = stages.prepare()
    assert pd.read_parquet(Path(prepared) / "test.parquet").empty
    assert pd.read_parquet(Path(prepared) / "test_source.parquet").empty

    trained = stages.train(prepared)
    assert pipeline.artifacts.validation_metrics_path.is_file()
    load_prepared = Mock(side_effect=AssertionError("Test must not load a handoff"))
    monkeypatch.setattr(stages, "load_prepared", load_prepared)
    check = Mock(side_effect=ValueError("Held-out mT5 test requires validation"))
    monkeypatch.setattr(pipeline.evaluation_step, "check_test_approval", check)

    with pytest.raises(ValueError, match="Held-out mT5 test requires validation"):
        stages.evaluate(prepared, trained)

    check.assert_called_once()
    load_source.assert_not_called()
    load_prepared.assert_not_called()


def test_mt5_loader_uses_saved_processor_token_ids(tmp_path, monkeypatch):
    saved = _tokenizer()
    processor_dir = tmp_path / "processor"
    saved.save_pretrained(processor_dir)
    alternate = Tokenizer(
        WordLevel({"<pad>": 0, "Acme": 1, "<unk>": 2}, unk_token="<unk>")
    )
    alternate_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=alternate, unk_token="<unk>", pad_token="<pad>"
    )
    load = mt5_pipeline_module.load_mt5_tokenizer
    monkeypatch.setattr(
        mt5_pipeline_module,
        "load_mt5_tokenizer",
        lambda source: load(source) if source == processor_dir else alternate_tokenizer,
    )
    pipeline = MT5TrainingPipeline(_params(tmp_path), processor_dir=processor_dir)

    assert pipeline.loader_step.tokenizer.encode("Acme") == saved.encode("Acme")
    assert pipeline.loader_step.tokenizer.encode("Acme") != alternate_tokenizer.encode(
        "Acme"
    )


@pytest.mark.parametrize("overfit", [False, True])
def test_mt5_clearml_pipeline_and_stage_factory(tmp_path, monkeypatch, overfit):
    params = _params(
        tmp_path,
        output_dir=str(tmp_path / "run"),
        checkpoint_path=str(tmp_path / "run" / "best.pt"),
        diagnostic_dir=str(tmp_path / "diag"),
        document_ids=["doc-1", "doc-2"] if overfit else [],
        overfit=overfit,
    )
    values = asdict(params)
    stages = ModelStages.create("mt5", values)
    assert isinstance(stages.components, MT5TrainingPipeline)
    assert stages.components.params.document_ids == params.document_ids
    controller = Mock()
    monkeypatch.setattr(
        pipeline_module, "PipelineController", Mock(return_value=controller)
    )
    pipeline = MT5ClearMLPipeline(params, ClearMLPipelineParams()).build()
    assert pipeline.name == ("mt5-overfit" if overfit else "mt5-body-training")
    assert pipeline.runs[0].model == "mt5"
    assert pipeline.runs[0].params["checkpoint_path"] == str(
        (tmp_path / "run" / "best.pt").resolve()
    )
    pipeline.create()
    names = [
        call.kwargs["name"] for call in controller.add_function_step.call_args_list
    ]
    assert names == (
        ["mt5-body-prepare", "mt5-body-train"]
        if overfit
        else [
            "mt5-body-prepare",
            "mt5-body-train",
            "mt5-body-evaluate",
            "mt5-body-publish",
        ]
    )
