import json
from unittest.mock import Mock

import pandas as pd
import pytest
from transformers import LayoutLMv3Config

from app.config import Settings
from app.datasets.docile.loader import DocileDatasetLoader
from app.extraction.bert.preprocess import InvoicePreprocessor as BertPreprocessor
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.checkpoint import (
    LayoutLMCheckpoint,
    LayoutLMCheckpointLoader,
)
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.preprocess import (
    InvoicePreprocessor as LayoutLMPreprocessor,
)
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    grouped_training_schema,
)
from app.extraction.prepared import ModelPreparation
from app.extraction.schema import InvoiceLabelSchema
from app.pipelines.bert.preprocess import BertPreprocess
from app.pipelines.layoutlm.preprocess import LayoutLMPreprocess
from commands import cli


@pytest.mark.parametrize("model", ["bert", "layoutlm"])
def test_cli_exports_model_records_and_rejections_then_training_reuses_them(
    model, docile_archive, tmp_path, monkeypatch, capsys
):
    raw = DocileDatasetLoader(docile_archive.parent).save(
        tmp_path / "raw.parquet", "trainval"
    )
    frame = pd.read_parquet(raw)
    annotation = json.loads(frame.at[0, "json_data"])
    annotation["field_extractions"][0]["bbox"] = [0.7, 0.7, 0.9, 0.9]
    frame.at[0, "json_data"] = json.dumps(annotation)
    frame.to_parquet(raw, index=False)
    original = raw.read_bytes()
    settings = Settings(_env_file=None)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    output = tmp_path / f"{model}.parquet"
    cli.main(
        ["preprocess", model, "--source-path", str(raw), "--output-path", str(output)]
    )
    messages = capsys.readouterr().out
    assert "12 documents; accepted 11; rejected 1 (8.3%)" in messages
    assert "Model rejection checks are not run here" not in messages
    assert raw.read_bytes() == original
    report = pd.read_csv(tmp_path / f"{model}_rejected.csv")
    assert report.document_id.tolist() == ["doc-0"]
    if model == "bert":
        assert json.loads(report.issues.iloc[0])
        preprocessor = BertPreprocessor()
        step = BertPreprocess(preprocessor, Mock())
    else:
        assert "annotation_without_assigned_words" in report.reason.iloc[0]
        schema = grouped_training_schema(InvoiceLabelSchema())
        preprocessor = LayoutLMPreprocessor(
            schema.field_to_entity,
            classifier_mode=settings.LAYOUTLM.CLASSIFIER_MODE,
            grouped_schema_version=schema.grouped_schema_version,
            injected_auxiliary_fields=schema.injected_auxiliary_fields,
        )
        step = LayoutLMPreprocess(preprocessor, Mock())
    exported = pd.read_parquet(output)
    assert len(exported) == 11
    if model == "layoutlm":
        configuration = json.loads(exported.prepared_records.iloc[0])["configuration"]
        assert "other_fields.amount_total_net" in configuration["fields"]
        assert "other_fields.amount_due" in configuration["fields"]
        assert configuration["fields"] == schema.field_to_entity
        assert configuration["grouped_schema_version"] == schema.grouped_schema_version
        assert schema.injected_auxiliary_fields is not None
        assert configuration["injected_auxiliary_fields"] == sorted(
            schema.injected_auxiliary_fields
        )
    assert "doc-0" not in set(exported.document_id)
    expected, rejected = preprocessor.run(exported)
    assert len(rejected) == 0
    # A different machine must supply its own resolved PDF paths.
    exported["pdf_path"] = "/new-cache/invoice.pdf"
    monkeypatch.setattr(
        preprocessor,
        "run",
        Mock(side_effect=AssertionError("must reuse saved records")),
    )
    records, rejected = step.prepare_partition(exported)
    assert rejected.empty
    if model == "bert":
        assert records.entities.tolist() == [record["entities"] for record in expected]
        assert records.text_with_boxes.map(len).eq(2).all()
    else:
        assert records.labels.tolist() == [record["labels"] for record in expected]
        assert records.pdf_path.eq("/new-cache/invoice.pdf").all()
        assert (
            "pdf_path"
            not in json.loads(exported.prepared_records.iloc[0])["records"][0]
        )
    # A prepared file cannot be reused with a different model or label schema.
    other = LayoutLMPreprocessor(InvoiceLabelSchema().field_to_entity, min_coverage=0.8)
    with pytest.raises(ValueError, match="settings differ"):
        ModelPreparation("layoutlm", other).load(exported)


def test_all_rejected_writes_report_and_stops_before_export(tmp_path, capsys):
    frame = pd.DataFrame(
        {
            "document_id": ["bad"],
            "json_data": [{"metadata": {"page_count": 1}}],
            "text_with_boxes": [[]],
        }
    )
    path = tmp_path / "rejected.csv"
    step = ModelPreparation(
        "layoutlm", LayoutLMPreprocessor(InvoiceLabelSchema().field_to_entity), path
    )
    with pytest.raises(ValueError, match="No accepted documents"):
        step(frame)
    assert pd.read_csv(path).document_id.tolist() == ["bad"]
    assert "rejected 1 (100.0%)" in capsys.readouterr().out


@pytest.mark.parametrize("old_mode", list(ClassifierMode))
def test_grouped_training_rebuilds_public_only_cache(old_mode):
    public = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    expanded = grouped_training_schema(public)
    old_layout = FieldHeadLayout.from_schema(public, old_mode)
    old_configuration = {
        "version": {
            ClassifierMode.SINGLE: 1,
            ClassifierMode.INDEPENDENT: 2,
            ClassifierMode.GROUPED: 3,
        }[old_mode],
        "model": "layoutlm",
        "fields": public.field_to_entity,
        "labels": public.label2id,
        "min_coverage": 0.5,
        "classifier": old_mode.classifier_id,
    }
    if old_mode == ClassifierMode.GROUPED:
        old_configuration["head_groups"] = [list(group) for group in old_layout.groups]
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "pdf_path": ["invoice.pdf"],
            "prepared_records": [
                json.dumps({"configuration": old_configuration, "records": []})
            ],
        }
    )
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            expanded.field_to_entity,
            min_coverage=0.5,
            classifier_mode=ClassifierMode.GROUPED,
        ),
    )

    assert current.load(frame) is None


@pytest.mark.parametrize("metadata", [True, False])
def test_grouped_training_rebuilds_public_cache_with_auxiliary_entity_alias(metadata):
    public = InvoiceLabelSchema({"invoice.purchase_order": "ORDER_ID"})
    expanded = grouped_training_schema(public)
    assert "other_fields.order_id" not in expanded.field_to_entity
    old = ModelPreparation(
        "layoutlm", LayoutLMPreprocessor(public.field_to_entity)
    ).configuration
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [json.dumps({"configuration": old, "records": []})],
        }
    )
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            expanded.field_to_entity,
            classifier_mode=ClassifierMode.GROUPED,
            grouped_schema_version=expanded.grouped_schema_version,
            injected_auxiliary_fields=expanded.injected_auxiliary_fields
            if metadata
            else None,
        ),
    )

    assert current.load(frame) is None


@pytest.mark.parametrize("version", [1, 2])
def test_grouped_training_rebuilds_legacy_cache_for_one_auxiliary_field(version):
    public = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    old = ModelPreparation(
        "layoutlm", LayoutLMPreprocessor(public.field_to_entity)
    ).configuration
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [json.dumps({"configuration": old, "records": []})],
        }
    )
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            {**public.field_to_entity, "other_fields.amount_due": "AMOUNT_DUE"},
            classifier_mode=ClassifierMode.GROUPED,
            grouped_schema_version=version,
        ),
    )

    assert current.load(frame) is None


def test_grouped_v3_cache_reuses_matching_schema():
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    layout = FieldHeadLayout.from_schema(schema, ClassifierMode.GROUPED)
    processor = LayoutLMPreprocessor(
        schema.field_to_entity, classifier_mode=ClassifierMode.GROUPED
    )
    step = ModelPreparation("layoutlm", processor)
    configuration = step.configuration
    assert configuration["version"] == 3
    assert configuration["reading_order"] == "xy-cut-v2"
    page = {
        "document_id": "doc",
        "labels": [[0]],
        "head_groups": [list(group) for group in layout.groups],
    }
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "pdf_path": ["invoice.pdf"],
            "prepared_records": [
                json.dumps({"configuration": configuration, "records": [page]})
            ],
        }
    )

    loaded = step.load(frame)

    assert loaded is not None
    assert loaded[0]["label2id"] == schema.label2id


def test_legacy_grouped_rebuilds_public_only_cache():
    public = InvoiceLabelSchema({"subtotal.total": "TOTAL"}, 1)
    old = ModelPreparation(
        "layoutlm", LayoutLMPreprocessor(public.field_to_entity)
    ).configuration
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [json.dumps({"configuration": old, "records": []})],
        }
    )
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            {**public.field_to_entity, **AUXILIARY_AMOUNT_FIELDS},
            classifier_mode=ClassifierMode.GROUPED,
            grouped_schema_version=1,
        ),
    )
    assert current.configuration["version"] == 4
    assert current.load(frame) is None


def test_grouped_partial_cache_rejects_other_supervision_version():
    fields = {"subtotal.total": "TOTAL", "other_fields.order_id": "ORDER_ID"}
    legacy = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            fields, classifier_mode=ClassifierMode.GROUPED, grouped_schema_version=1
        ),
    )
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            fields, classifier_mode=ClassifierMode.GROUPED, grouped_schema_version=2
        ),
    )
    assert legacy.configuration["head_groups"] == current.configuration["head_groups"]
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [
                json.dumps(
                    {
                        "configuration": legacy.configuration,
                        "records": [{"document_id": "doc"}],
                    }
                )
            ],
        }
    )
    with pytest.raises(ValueError, match="Prepared model settings differ"):
        current.load(frame)


def test_grouped_v4_cache_reuses_matching_legacy_checkpoint(tmp_path):
    schema = InvoiceLabelSchema(
        {"subtotal.total": "TOTAL", **AUXILIARY_AMOUNT_FIELDS}, grouped_schema_version=1
    )
    artifacts = LayoutLMArtifacts(tmp_path)
    LayoutLMCheckpoint(
        artifacts,
        LayoutLMv3Config(),
        schema,
        list(schema.field_to_entity),
        8,
        classifier_mode=ClassifierMode.GROUPED,
    ).save({}, epoch=1, score=0.5)
    restored_schema = LayoutLMCheckpointLoader.schema(artifacts.load_checkpoint())
    step = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            restored_schema.field_to_entity,
            classifier_mode=ClassifierMode.GROUPED,
            grouped_schema_version=restored_schema.grouped_schema_version,
        ),
    )
    configuration = step.configuration
    assert configuration["version"] == 4
    page = {
        "document_id": "doc",
        "labels": [[0]],
        "head_groups": configuration["head_groups"],
    }
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "pdf_path": ["invoice.pdf"],
            "prepared_records": [
                json.dumps({"configuration": configuration, "records": [page]})
            ],
        }
    )

    loaded = step.load(frame)
    assert loaded is not None
    assert loaded[0]["label2id"] == schema.label2id
    expanded_schema = grouped_training_schema(
        InvoiceLabelSchema({"subtotal.total": "TOTAL"}, grouped_schema_version=2)
    )
    expanded = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            expanded_schema.field_to_entity,
            classifier_mode=ClassifierMode.GROUPED,
            grouped_schema_version=expanded_schema.grouped_schema_version,
        ),
    )
    assert expanded.configuration["version"] == 5


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "metadata,collision", [(True, False), (False, False), (True, True), (False, True)]
)
def test_v3_rebuilds_older_grouped_cache_only_when_public_fields_match(
    version, metadata, collision
):
    fields = {"subtotal.total": "TOTAL"}
    if collision:
        fields["other_fields.customer_id"] = "CUSTOMER_ID"
    legacy = grouped_training_schema(InvoiceLabelSchema(fields, version))
    current = grouped_training_schema(InvoiceLabelSchema(fields))
    steps = [
        ModelPreparation(
            "layoutlm",
            LayoutLMPreprocessor(
                schema.field_to_entity,
                classifier_mode=ClassifierMode.GROUPED,
                grouped_schema_version=schema.grouped_schema_version,
                injected_auxiliary_fields=schema.injected_auxiliary_fields,
            ),
        )
        for schema in (legacy, current)
    ]
    old, new = steps
    configuration = old.configuration
    # Without metadata the legacy reader uses exact built-in auxiliary mappings.
    if not metadata:
        configuration.pop("injected_auxiliary_fields")

    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [
                json.dumps({"configuration": configuration, "records": []})
            ],
        }
    )
    if version == 2 and collision and not metadata:
        with pytest.raises(ValueError, match="settings differ"):
            new.load(frame)
    else:
        assert new.load(frame) is None

    configuration["min_coverage"] = 0.7
    frame.at[0, "prepared_records"] = json.dumps(
        {"configuration": configuration, "records": []}
    )
    with pytest.raises(ValueError, match="settings differ"):
        new.load(frame)


def test_prepared_cache_rebuilds_when_reading_order_contract_is_missing():
    schema = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    step = ModelPreparation("layoutlm", LayoutLMPreprocessor(schema.field_to_entity))
    old_configuration = dict(step.configuration)
    del old_configuration["reading_order"]
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "pdf_path": ["invoice.pdf"],
            "prepared_records": [
                json.dumps(
                    {
                        "configuration": old_configuration,
                        "records": [{"document_id": "doc"}],
                    }
                )
            ],
        }
    )

    assert step.load(frame) is None


def test_legacy_grouped_v4_cache_rebuilds_without_both_contracts():
    fields = {"subtotal.total": "TOTAL", **AUXILIARY_AMOUNT_FIELDS}
    step = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            fields, classifier_mode=ClassifierMode.GROUPED, grouped_schema_version=1
        ),
    )
    old_configuration = dict(step.configuration)
    assert old_configuration["version"] == 4
    del old_configuration["reading_order"]
    del old_configuration["grouped_schema_version"]
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [
                json.dumps({"configuration": old_configuration, "records": []})
            ],
        }
    )

    assert step.load(frame) is None


def test_grouped_public_cache_setting_mismatch_still_fails():
    public = InvoiceLabelSchema({"subtotal.total": "TOTAL"})
    old_configuration = {
        "version": 3,
        "model": "layoutlm",
        "fields": public.field_to_entity,
        "labels": public.label2id,
        "min_coverage": 0.5,
        "classifier": ClassifierMode.GROUPED.classifier_id,
        "head_groups": [
            list(group)
            for group in FieldHeadLayout.from_schema(
                public, ClassifierMode.GROUPED
            ).groups
        ],
    }
    frame = pd.DataFrame(
        {
            "document_id": ["doc"],
            "prepared_records": [
                json.dumps({"configuration": old_configuration, "records": []})
            ],
        }
    )
    expanded = grouped_training_schema(public)
    current = ModelPreparation(
        "layoutlm",
        LayoutLMPreprocessor(
            expanded.field_to_entity,
            min_coverage=0.8,
            classifier_mode=ClassifierMode.GROUPED,
        ),
    )

    with pytest.raises(ValueError, match="Prepared model settings differ"):
        current.load(frame)


@pytest.mark.parametrize(
    "model,options,expected_text,uses_xy_cut",
    [
        ("bert", ["--no-line-items-only"], "Alpha Beta 10 20", True),
        ("bert", ["--line-items-only"], "Alpha 10 Beta 20", False),
        ("bert", ["--no-line-items-only", "--no-xy-cut"], "Alpha 10 Beta 20", False),
        ("layoutlm", [], "Alpha Beta 10 20", True),
    ],
)
def test_preprocess_selects_reading_order_before_creating_model_records(
    tmp_path, monkeypatch, capsys, model, options, expected_text, uses_xy_cut
):
    words = [
        {"value": text, "geometry": [[x, y], [x + 0.1, y + 0.02]]}
        for text, x, y in (
            ("Alpha", 0.1, 0.1),
            ("10", 0.7, 0.1),
            ("Beta", 0.1, 0.15),
            ("20", 0.7, 0.15),
        )
    ]
    annotations = {
        "metadata": {"page_count": 1},
        "field_extractions": [
            {
                "fieldtype": "vendor_name",
                "page": 0,
                "bbox": [0.09, 0.09, 0.21, 0.18],
                "text": "Alpha Beta",
            }
        ],
        "line_item_extractions": [
            {
                "fieldtype": "line_item_description",
                "line_item_id": index,
                "page": 0,
                "bbox": [0.09, y - 0.01, 0.81, y + 0.03],
                "text": text,
            }
            for index, y, text in [(1, 0.1, "Alpha 10"), (2, 0.15, "Beta 20")]
        ],
    }
    raw = tmp_path / "raw.parquet"
    pd.DataFrame(
        [
            {
                "document_id": "two-columns",
                "pdf_path": "unused.pdf",
                "ocr_data": json.dumps(
                    {
                        "pages": [
                            {"page_idx": 0, "blocks": [{"lines": [{"words": words}]}]}
                        ]
                    }
                ),
                "json_data": json.dumps(annotations),
            }
        ]
    ).to_parquet(raw, index=False)
    original = raw.read_bytes()
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    output = tmp_path / "prepared.parquet"
    cli.main(
        [
            "preprocess",
            model,
            "--source-path",
            str(raw),
            "--output-path",
            str(output),
            *options,
        ]
    )
    messages = capsys.readouterr().out
    assert ("Running XYCut..." in messages) == uses_xy_cut
    row = pd.read_parquet(output).iloc[0]
    assert row.ocr_text == expected_text
    assert [word["text"] for word in row.text_with_boxes] == expected_text.split()
    for word in row.text_with_boxes:
        assert row.ocr_text[word["start"] : word["end"]] == word["text"]
    records = json.loads(row.prepared_records)["records"]
    if model == "bert":
        assert records[0]["text"] == expected_text
        for entity in records[0]["entities"]:
            assert expected_text[entity["start"] : entity["end"]] == entity["text"]
        if "--line-items-only" in options:
            assert [entity["text"] for entity in records[0]["entities"]] == [
                "Alpha 10",
                "Beta 20",
            ]
            assert [entity["line_item_id"] for entity in records[0]["entities"]] == [
                1,
                2,
            ]
        elif uses_xy_cut:
            assert [entity["text"] for entity in records[0]["entities"]] == [
                "Alpha Beta"
            ]
    else:
        assert records[0]["words"] == expected_text.split()
    assert raw.read_bytes() == original


def test_layoutlm_preprocess_loads_no_xy_cut_line_items_cache(tmp_path):
    from app.extraction.enums import ITEM_FIELD_TO_ENTITY
    from app.pipelines.layoutlm.preprocess import LayoutLMPreprocess

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    preprocessor = LayoutLMPreprocessor(
        schema.field_to_entity,
        label2id=schema.label2id,
        classifier_mode=ClassifierMode.GROUPED,
        grouped_schema_version=schema.grouped_schema_version,
        injected_auxiliary_fields=schema.injected_auxiliary_fields,
    )
    stored = ModelPreparation("layoutlm", preprocessor, reading_order="no-xy-cut")
    configuration = stored.configuration
    page = {
        "document_id": "doc-items",
        "words": ["Widget", "10.00"],
        "boxes": [[10, 10, 100, 30], [200, 10, 260, 30]],
        "labels": [[1, 0], [0, 0], [0, 0]],
        "head_groups": configuration["head_groups"],
    }
    frame = pd.DataFrame(
        {
            "document_id": ["doc-items"],
            "pdf_path": ["invoice.pdf"],
            "prepared_records": [
                json.dumps({"configuration": configuration, "records": [page]})
            ],
        }
    )

    step = LayoutLMPreprocess(preprocessor, LayoutLMArtifacts(tmp_path))
    pages, rejected = step.prepare_partition(frame)
    assert rejected.empty
    assert len(pages) == 1
    assert pages.iloc[0]["document_id"] == "doc-items"


@pytest.mark.parametrize("old_to_new", [True, False])
def test_item_cache_rebuilds_after_tax_footer_schema_change(old_to_new: bool) -> None:
    from app.extraction.enums import ITEM_FIELD_TO_ENTITY

    schema = grouped_training_schema(InvoiceLabelSchema(ITEM_FIELD_TO_ENTITY))
    fields = dict(schema.field_to_entity)
    del fields["subtotal.tax"]
    versions = [
        ModelPreparation(
            "layoutlm",
            LayoutLMPreprocessor(
                mapping,
                classifier_mode=ClassifierMode.GROUPED,
                injected_auxiliary_fields=frozenset(
                    mapping.keys() - ITEM_FIELD_TO_ENTITY.keys()
                ),
            ),
            reading_order="no-xy-cut",
        )
        for mapping in (fields, schema.field_to_entity)
    ]
    source, target = versions if old_to_new else versions[::-1]
    frame = pd.DataFrame(
        [{"prepared_records": json.dumps({"configuration": source.configuration})}]
    )
    assert target.load(frame) is None


def test_partial_recovery_keeps_strict_validation_and_test(tmp_path) -> None:
    from app.datasets.split import DatasetsSplit

    documents = []
    for index in range(24):
        rejected = index >= 20
        source = {
            "metadata": {"page_count": 1},
            "invoice": {"seller_name": {"value": f"Vendor {index}"}},
            "items": [
                {
                    "fields": {
                        "description": {
                            "pages": [0],
                            "bbox": [[0.8, 0.1, 1.0005, 0.2]],
                        },
                        "quantity": {"pages": [0], "bbox": [[0.1, 0.2, 0.2, 0.3]]},
                    }
                }
            ]
            if rejected
            else [],
        }
        documents.append(
            dict(
                document_id=str(index),
                pdf_path="invoice.pdf",
                json_data=source,
                split="val" if index == 19 else "train",
                text_with_boxes=[
                    dict(text="Part", start=0, page=0, bbox=[0.8, 0.1, 1, 0.2])
                ],
            )
        )
    frame = pd.DataFrame(documents)
    preprocessor = LayoutLMPreprocessor(
        {"items.description": "ITEM_DESCRIPTION", "items.quantity": "ITEM_QUANTITY"}
    )
    prepare = ModelPreparation("layoutlm", preprocessor, tmp_path / "reject.csv")
    strict = DatasetsSplit.from_source(prepare(frame), 42)
    vendor = strict.val.iloc[0].json_data["invoice"]["seller_name"]["value"]
    frame.at[23, "json_data"]["invoice"]["seller_name"]["value"] = vendor
    prepare.recover_partial_train = True
    recovered = DatasetsSplit.from_source(prepare(frame), 42)
    assert set(recovered.train.document_id) - set(strict.train.document_id) == {
        "20",
        "21",
        "22",
    }
    assert recovered.val.document_id.tolist() == strict.val.document_id.tolist()
    assert recovered.test.document_id.tolist() == strict.test.document_id.tolist()
    train_vendors = {
        DatasetsSplit._vendor_key(row) for row in recovered.train.to_dict("records")
    }
    val_vendors = {
        DatasetsSplit._vendor_key(row) for row in recovered.val.to_dict("records")
    }
    assert train_vendors.isdisjoint(val_vendors)
