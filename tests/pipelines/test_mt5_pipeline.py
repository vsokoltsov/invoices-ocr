import json
from dataclasses import asdict
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MT5Config, MT5ForConditionalGeneration, PreTrainedTokenizerFast

from app.aggregates.mt5.params import MT5TrainingParams
from app.aggregates.pipeline import ClearMLPipelineParams
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5 import model as mt5_model
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.publisher import ClearMLPublisher
from app.pipelines.clearml import pipeline as pipeline_module
from app.pipelines.clearml.pipeline import MT5ClearMLPipeline
from app.pipelines.clearml.stages import ModelStages
from app.pipelines.mt5 import pipeline as mt5_pipeline_module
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
    validation_result = validation_pipeline.run_validation()
    assert validation_result.metrics_path.is_file()
    assert (tmp_path / "val_out" / "validation_metrics.json").is_file()
    assert (tmp_path / "val_out" / "history.csv").is_file()
    assert (tmp_path / "val_out" / "stage_timings.csv").is_file()
    assert (tmp_path / "val_out" / "split_manifest.csv").is_file()
    assert not (tmp_path / "val_out" / "test_metrics.json").exists()

    full_params = _params(tmp_path, output_dir=str(tmp_path / "run_out"))
    pipeline = MT5TrainingPipeline(full_params)
    result = pipeline.run()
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
