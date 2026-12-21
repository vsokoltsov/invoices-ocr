import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import torch

from app.aggregates.layoutlm.params import LayoutLMDevice, LayoutLMTrainingParams
from app.config import LayoutLMConfig, Settings
from app.datasets.split import DatasetsSplit
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import LayoutLMCheckpoint
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.publisher import ClearMLPublisher
from app.extraction.layoutlm.supervision import AUXILIARY_AMOUNT_FIELDS
from app.extraction.layoutlm.training import OCRInvoiceTraining
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.layoutlm import pipeline as pipeline_module
from app.pipelines.layoutlm.pipeline import LayoutLMTrainingPipeline
from commands import cli


@pytest.fixture
def pipeline_params(tmp_path):
    config = LayoutLMConfig(
        _env_file=None,
        DATASET_PATH=str(tmp_path / "data.parquet"),
        MODEL_NAME="local-tiny",
        OUTPUT_DIR=str(tmp_path / "results"),
        CHECKPOINT_PATH=str(tmp_path / "weights" / "best.pt"),
        IMAGES_PATH=str(tmp_path / "images"),
        NUM_EPOCH=1,
        BATCH_SIZE=4,
        MAX_LENGTH_TOKENS=8,
        DEVICE=LayoutLMDevice.CPU,
        LEARNING_RATE=0.001,
        WARMUP_RATIO=0.25,
        WEIGHT_DECAY=0.03,
        MIN_WORD_COVERAGE=0.75,
        DATALOADER_NUM_WORKERS=0,
    )
    return LayoutLMTrainingParams(
        **{name.lower(): getattr(config, name) for name in LayoutLMConfig.model_fields}
    )


def test_crf_override_uses_source_mode_only_when_not_explicit(pipeline_params):
    saved = {
        "classifier": pipeline_params.classifier_mode.classifier_id,
        "model_config": {"use_crf": True},
    }
    preserve = LayoutLMTrainingPipeline(pipeline_params)
    preserve.initial_checkpoint = saved
    override_off = LayoutLMTrainingPipeline(
        replace(pipeline_params, use_crf=False, explicit_use_crf=True)
    )
    override_off.initial_checkpoint = saved
    override_on = LayoutLMTrainingPipeline(
        replace(pipeline_params, use_crf=True, explicit_use_crf=True)
    )
    override_on.initial_checkpoint = {**saved, "model_config": {"use_crf": False}}

    assert preserve.effective_use_crf is True
    assert override_off.effective_use_crf is False
    assert override_on.effective_use_crf is True


@pytest.mark.parametrize(
    "backend,diagnostics,overfit,debug",
    [
        ("pipefunc", False, False, False),
        ("pipefunc", True, False, False),
        ("clearml", True, False, False),
        ("pipefunc", True, True, False),
        ("clearml", True, True, False),
        ("pipefunc", False, True, True),
        ("clearml", False, True, True),
    ],
)
def test_cli_runs_actual_pipefunc_graph_and_writes_reloadable_artifacts(
    pipeline_params,
    document_row,
    layout_tokenizer,
    image_processor,
    layout_backbone,
    tmp_path,
    monkeypatch,
    backend,
    diagnostics,
    overfit,
    debug,
):
    pipeline_params = replace(
        pipeline_params,
        diagnostic_dir=str(tmp_path / "diagnostics") if diagnostics else "",
        document_ids=["doc-3"] if overfit else [],
        overfit=overfit,
        model_debug_dir=str(tmp_path / "model_debug") if debug else "",
        debug_words=["A"] if debug else [],
        debug_max_samples=1,
        captum_steps=2 if debug else 0,
    )
    frame = pd.DataFrame(
        [{**vars(document_row), "document_id": f"doc-{index}"} for index in range(10)]
    )
    frame.to_parquet(pipeline_params.dataset_path, index=False)
    monkeypatch.setattr(
        pipeline_module.AutoTokenizer,
        "from_pretrained",
        Mock(return_value=layout_tokenizer),
    )
    monkeypatch.setattr(
        pipeline_module.LayoutLMv3ImageProcessor,
        "from_pretrained",
        Mock(return_value=image_processor),
    )
    models = []
    initial_weights = []

    def create_model(**kwargs):
        model = LayoutLMFieldExtractor(**kwargs)
        models.append(model)
        initial_weights.append(model.classifier.weight.detach().clone())
        return model

    monkeypatch.setattr(pipeline_module, "LayoutLMFieldExtractor", create_model)
    settings = Settings(
        _env_file=None,
        LAYOUTLM=LayoutLMConfig(
            _env_file=None,
            **{
                name: getattr(pipeline_params, name.lower())
                for name in LayoutLMConfig.model_fields
            },
        ),
    )

    def publish():
        checkpoint_path = Path(pipeline_params.checkpoint_path)
        output_dir = Path(pipeline_params.output_dir)
        assert checkpoint_path.is_file()
        assert (output_dir / "test_metrics.json").is_file()
        assert (output_dir / "history.csv").is_file()
        return "clearml-model-id"

    upload = Mock(side_effect=publish)
    monkeypatch.setattr(ClearMLPublisher, "run", upload)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    inspector_factory = Mock(wraps=pipeline_module.EntityErrorInspector)
    monkeypatch.setattr(pipeline_module, "EntityErrorInspector", inspector_factory)
    datasets = []
    create_dataset = pipeline_module.InvoiceDataLoaders.create_dataset

    def capture_dataset(self, frame, *, training):
        dataset = create_dataset(self, frame, training=training)
        datasets.append(dataset)
        return dataset

    monkeypatch.setattr(
        pipeline_module.InvoiceDataLoaders, "create_dataset", capture_dataset
    )
    if backend == "pipefunc":
        cli.main(["train", "layoutlm"])
    else:
        from app.pipelines.clearml import stages

        task = Mock()
        monkeypatch.setattr(stages.Task, "current_task", lambda: task)
        monkeypatch.setattr(ClearMLPublisher, "publish_to", lambda self, task: upload())
        values = asdict(pipeline_params)
        prepared = stages.prepare_model("layoutlm", values)
        trained = stages.train_model("layoutlm", values, prepared)
        if overfit:
            with pytest.raises(ValueError, match="no held-out"):
                stages.evaluate_model("layoutlm", values, prepared, trained)
            with pytest.raises(ValueError, match="do not publish"):
                stages.publish_model("layoutlm", values, {})
        else:
            evaluated = stages.evaluate_model("layoutlm", values, prepared, trained)
            assert (
                stages.publish_model("layoutlm", values, evaluated)
                == "clearml-model-id"
            )
    if overfit:
        upload.assert_not_called()
        assert [len(dataset.pages) for dataset in datasets] == [2, 2, 0]
        assert datasets[0].pages == datasets[1].pages
        assert {page["document_id"] for page in datasets[0].pages} == {"doc-3"}
        assert {page["page"] for page in datasets[0].pages} == {0, 1}
    else:
        upload.assert_called_once()

    output = tmp_path / "results"
    if backend == "pipefunc":
        timings = pd.read_csv(output / "stage_timings.csv")
        expected_stages = [
            "load_source",
            "prepare_run",
            "split",
            "preprocess",
            "build_loaders",
            "train",
        ]
        if not overfit:
            expected_stages += ["held_out_evaluation", "publish"]
        assert timings["stage"].tolist() == expected_stages
        assert timings["elapsed_seconds"].ge(0).all()
    history = pd.read_csv(output / "history.csv")
    assert history["epoch"].tolist() == [1]
    assert not torch.equal(initial_weights[0], models[0].classifier.weight)
    saved = torch.load(pipeline_params.checkpoint_path, weights_only=True)
    models[0].load_state_dict(saved["model_state_dict"])
    assert saved["max_length"] == 8
    if overfit:
        assert not (output / "test_metrics.json").exists()
    else:
        metrics = json.loads((output / "test_metrics.json").read_text())
        assert 0 <= metrics["entity_f1"] <= 1
        assert metrics["entity_report"]["SELLER_NAME"]["support"] == 1
    config = json.loads((output / "config.json").read_text())
    assert config["warmup_ratio"] == 0.25
    assert config["min_word_coverage"] == 0.75
    assert config["device"] == "cpu"
    assert config["diagnostic_dir"] == pipeline_params.diagnostic_dir
    assert config["overfit"] is overfit
    assert config["document_ids"] == pipeline_params.document_ids
    assert inspector_factory.call_count == (1 if diagnostics else 0)
    if debug:
        debug_dir = tmp_path / "model_debug"
        assert (debug_dir / "training_hooks.jsonl").is_file()
        assert (debug_dir / "parameter_audit.json").is_file()
        assert (debug_dir / "visualizations/epoch_001/word_attributions.html").is_file()
        records = [
            json.loads(line)
            for line in (debug_dir / "word_debug.jsonl").read_text().splitlines()
        ]
        assert len(records) == 1 and "captum" in records[0]
        if backend == "clearml":
            stages.Task.current_task().upload_artifact.assert_called_once_with(
                name="layoutlm_model_debug",
                artifact_object=tmp_path / "model_debug",
                wait_on_upload=True,
            )
    if diagnostics:
        directory = Path(pipeline_params.diagnostic_dir)
        summary = pd.read_csv(directory / "metrics.csv").iloc[0].to_dict()
        for key in history.columns:
            if key.startswith("validation_"):
                assert summary[key.removeprefix("validation_")] == pytest.approx(
                    history[key].iloc[0]
                )
        assert (directory / "word_predictions.csv").is_file()
        assert (directory / "per_entity.csv").is_file()
        documents = [
            json.loads(line)
            for line in (directory / "document_predictions.jsonl")
            .read_text()
            .splitlines()
        ]
        assert len(documents) == 1
        assert documents[0]["reference_json"] == json.loads(document_row.json_data)
        assert len({span["page"] for span in datasets[1].pages}) == 2
        test_output = Path(pipeline_params.diagnostic_dir) / "test"
        assert test_output.exists() is not overfit
        if not overfit:
            test_documents = [
                json.loads(line)
                for line in (test_output / "document_predictions.jsonl")
                .read_text()
                .splitlines()
            ]
            assert len(test_documents) == 1
            assert test_documents[0]["document_id"] != documents[0]["document_id"]
    else:
        assert not (tmp_path / "diagnostics").exists()
    assert (output / "processor" / "tokenizer.json").is_file()
    assert (output / "processor" / "preprocessor_config.json").is_file()
    manifest = pd.read_csv(output / "split_manifest.csv")
    if overfit:
        assert manifest.groupby("split").size().to_dict() == {"train": 1, "val": 1}
        assert manifest.document_id.tolist() == ["doc-3", "doc-3"]
        assert manifest.evaluation_mode.eq("memorization").all()
    else:
        assert manifest["document_id"].is_unique
        assert manifest.groupby("split").size().to_dict() == {
            "train": 8,
            "val": 1,
            "test": 1,
        }
    assert manifest["accepted"].all()
    for name in ("train", "val", "test"):
        assert pd.read_csv(output / f"{name}_rejected.csv").empty


@pytest.mark.parametrize("failure", ["missing_columns", "duplicate_ids", "too_small"])
def test_bad_dataset_fails_before_model_download(pipeline_params, monkeypatch, failure):
    frame = pd.DataFrame(
        {
            "document_id": [f"doc-{index}" for index in range(6)],
            "json_data": ["{}"] * 6,
            "text_with_boxes": [[]] * 6,
            "pdf_path": ["missing.pdf"] * 6,
        }
    )
    if failure == "missing_columns":
        frame = frame.drop(columns="json_data")
    elif failure == "duplicate_ids":
        frame.loc[1, "document_id"] = frame.loc[0, "document_id"]
    else:
        frame = frame.iloc[:5]
    frame.to_parquet(pipeline_params.dataset_path, index=False)
    factory = Mock()
    monkeypatch.setattr(pipeline_module.AutoTokenizer, "from_pretrained", factory)
    with pytest.raises(ValueError):
        LayoutLMTrainingPipeline(pipeline_params).run()
    factory.assert_not_called()


def test_split_is_repeatable_and_keeps_documents_disjoint():
    frame = pd.DataFrame({"document_id": range(20)})
    first = DatasetsSplit.create(frame, random_seed=7)
    second = DatasetsSplit.create(frame, random_seed=7)
    train, val, test = [
        set(getattr(first, name)["document_id"]) for name in ("train", "val", "test")
    ]
    assert (len(train), len(val), len(test)) == (16, 2, 2)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(range(20))
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(getattr(first, name), getattr(second, name))


def test_document_selection_filters_before_splitting_and_rejects_missing_ids(
    pipeline_params, document_row, monkeypatch
):
    frame = pd.DataFrame(
        [{**vars(document_row), "document_id": f"doc-{i}"} for i in range(10)]
    )
    frame.to_parquet(pipeline_params.dataset_path, index=False)
    selected = [f"doc-{i}" for i in range(2, 8)]
    pipeline = LayoutLMTrainingPipeline(replace(pipeline_params, document_ids=selected))
    source = pipeline.load_source()
    assert source.document_id.tolist() == selected
    partitions = pipeline.split_documents(source, pipeline.random_seed)
    sets = [
        set(getattr(partitions, name).document_id) for name in ("train", "val", "test")
    ]
    assert set.union(*sets) == set(selected)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    factory = Mock()
    monkeypatch.setattr(pipeline_module.AutoTokenizer, "from_pretrained", factory)
    with pytest.raises(
        ValueError, match="Requested document IDs are missing.*missing-doc"
    ):
        LayoutLMTrainingPipeline(
            replace(pipeline_params, document_ids=["missing-doc"], overfit=True)
        ).run()
    with pytest.raises(ValueError, match="At least six documents"):
        LayoutLMTrainingPipeline(replace(pipeline_params, document_ids=["doc-2"])).run()
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("independent", "checkpoint_name"),
    [(False, "best.pt"), (True, "checkpoints/epoch_10.pt")],
)
def test_pipeline_continues_saved_weights_offline_and_keeps_source_checkpoint(
    pipeline_params,
    document_row,
    layout_tokenizer,
    image_processor,
    layout_backbone,
    tmp_path,
    monkeypatch,
    independent,
    checkpoint_name,
):
    from transformers import AutoModel

    schema = InvoiceLabelSchema(
        {
            "invoice.seller_name": "SELLER_NAME",
            "invoice.seller_address": "SELLER_ADDRESS",
        }
    )
    source = LayoutLMArtifacts(
        tmp_path / "source", checkpoint_path=Path(checkpoint_name)
    )
    source.prepare()
    source.save_processor(layout_tokenizer, image_processor)
    initial = LayoutLMFieldExtractor(
        "local-tiny",
        schema.num_labels,
        schema.id2label,
        schema.label2id,
        independent_fields=independent,
    )
    LayoutLMCheckpoint(
        source,
        layout_backbone.config,
        schema,
        list(schema.field_to_entity),
        8,
        independent,
    ).save(initial.state_dict(), epoch=10, score=0.99)
    original = source.checkpoint_path.read_bytes()
    frame = pd.DataFrame(
        [{**vars(document_row), "document_id": f"doc-{i}"} for i in range(10)]
    )
    frame.to_parquet(pipeline_params.dataset_path, index=False)
    params = replace(
        pipeline_params,
        initial_checkpoint=str(source.checkpoint_path),
        explicit_background_weight=cli.layoutlm_params(
            cli.build_parser(Settings(_env_file=None)).parse_args(
                [
                    "train",
                    "layoutlm",
                    "--initial-checkpoint",
                    str(source.checkpoint_path),
                    "--background-weight",
                    "0.45",
                ]
            )
        ).explicit_background_weight,
        num_epoch=5,
        early_stopping_patience=1,
        classifier_dropout=0.35,
        bbox_jitter=12,
    )
    pipeline = LayoutLMTrainingPipeline(params)
    fetch = Mock(
        side_effect=AssertionError("Continuation must load saved backbone weights")
    )
    monkeypatch.setattr(AutoModel, "from_pretrained", fetch)
    monkeypatch.setattr(ClearMLPublisher, "run", lambda self: "continued-model")
    evaluate = OCRInvoiceTraining.eval_one_epoch

    def fixed_score(self, epoch, external_loader=None):
        return replace(evaluate(self, epoch, external_loader), entity_f1=0.5)

    monkeypatch.setattr(OCRInvoiceTraining, "eval_one_epoch", fixed_score)
    assert pipeline.model.independent_fields is independent
    assert pipeline.model.dropout.p == 0.35
    assert pipeline.model.bbox_jitter == 12
    for key, value in initial.state_dict().items():
        torch.testing.assert_close(pipeline.model.state_dict()[key], value)
    assert pipeline.schema.field_to_entity == schema.field_to_entity
    assert pipeline.processor_source == str(source.processor_dir)
    pipeline.run()
    assert source.checkpoint_path.read_bytes() == original
    history = pd.read_csv(pipeline.artifacts.history_path)
    assert history.epoch.tolist() == [11]
    saved = pipeline.artifacts.load_checkpoint()
    assert saved["epoch"] == 10 and saved["val_entity_f1"] == 0.5
    assert saved["classifier"] == (
        "independent_bio_v1" if independent else "single_bio_v1"
    )
    for key, value in initial.state_dict().items():
        torch.testing.assert_close(saved["model_state_dict"][key], value)
    assert "initial_metrics.json" in pipeline.artifacts.publication_files()
    fetch.assert_not_called()
    with pytest.raises(ValueError, match="new --output-dir"):
        LayoutLMTrainingPipeline(
            replace(
                params,
                output_dir=str(source.output_dir),
                checkpoint_path=str(source.checkpoint_path),
            )
        ).prepare_run()
    with pytest.raises(ValueError, match="max-length-tokens"):
        _ = LayoutLMTrainingPipeline(replace(params, max_length_tokens=16)).schema


def test_fresh_grouped_schema_adds_only_auxiliary_amount_classes(pipeline_params):
    pipeline = LayoutLMTrainingPipeline(pipeline_params)

    assert {
        field: pipeline.schema.field_to_entity[field]
        for field in AUXILIARY_AMOUNT_FIELDS
    } == AUXILIARY_AMOUNT_FIELDS
    assert (
        pipeline.schema.label2id["B-AMOUNT_NET"] != pipeline.schema.label2id["B-TOTAL"]
    )
    assert (
        pipeline.schema.label2id["B-AMOUNT_DUE"] != pipeline.schema.label2id["B-TOTAL"]
    )
