import json

import pandas as pd
import pytest

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.preprocess import (
    InvoicePreprocessor as LayoutLMPreprocessor,
)
from app.extraction.mt5.dataset import MT5DataCollator, MT5InvoiceDataset
from app.extraction.mt5.preprocess import InvoicePreprocessor as MT5Preprocessor
from app.extraction.prepared import ModelPreparation


def _document(document_id="doc-1"):
    reference = {
        "metadata": {"page_count": 1},
        "invoice": {
            "seller_name": {
                "value": "Acme",
                "pages": [0],
                "bbox": [[0.1, 0.1, 0.6, 0.2]],
            },
            "client_name": {
                "value": "Buyer",
                "pages": [0],
                "bbox": [[0.1, 0.4, 0.5, 0.5]],
            },
        },
    }
    return {
        "document_id": document_id,
        "pdf_path": "/tmp/doc.pdf",
        "json_data": reference,
        "text_with_boxes": [
            {"text": "Acme", "start": 0, "page": 0, "bbox": [0.1, 0.1, 0.25, 0.2]},
            {"text": "Corp", "start": 5, "page": 0, "bbox": [0.3, 0.1, 0.6, 0.2]},
            {"text": "Buyer", "start": 10, "page": 0, "bbox": [0.1, 0.4, 0.5, 0.5]},
        ],
    }


def test_preprocessor_accepts_and_rejects_like_layoutlm():
    frame = pd.DataFrame([_document("ok"), _document("bad")])
    broken = frame.iloc[1].to_dict()
    broken["json_data"] = json.loads(json.dumps(broken["json_data"]))
    broken["json_data"]["invoice"]["seller_name"]["bbox"] = [[0.8, 0.8, 0.9, 0.9]]
    frame = pd.DataFrame([frame.iloc[0].to_dict(), broken])
    mt5_records, mt5_rejected = MT5Preprocessor().run(frame)
    layout_records, layout_rejected = LayoutLMPreprocessor(FIELD_TO_ENTITY).run(frame)
    assert {record["document_id"] for record in mt5_records} == {
        record["document_id"] for record in layout_records
    }
    assert mt5_rejected.to_dict("records") == layout_rejected.to_dict("records")
    record = mt5_records[0]
    assert record["ocr_span_text"]["invoice.seller_name"] == "Acme Corp"
    assert record["ocr_span_text"]["invoice.client_name"] == "Buyer"
    assert record["pages"][0]["words"] == ["Acme", "Corp", "Buyer"]
    assert record["pages"][0]["boxes"][0] == [100, 100, 250, 200]


def test_preparation_serializes_mt5_configuration_and_reloads():
    records, rejected = MT5Preprocessor().run(pd.DataFrame([_document()]))
    assert not rejected.size
    preparation = ModelPreparation("mt5", MT5Preprocessor(), rejection_path=None)
    exported = pd.DataFrame(
        {
            "document_id": ["doc-1"],
            "pdf_path": ["/tmp/doc.pdf"],
            "prepared_records": [
                json.dumps(
                    {"configuration": preparation.configuration, "records": records},
                    ensure_ascii=False,
                )
            ],
        }
    )
    loaded = preparation.load(exported)
    assert loaded is not None
    assert loaded[0]["document_id"] == "doc-1"
    assert preparation.configuration == {
        "version": 1,
        "model": "mt5",
        "reading_order": "xy-cut-v2",
        "fields": FIELD_TO_ENTITY,
        "min_coverage": 0.5,
    }
    other = ModelPreparation("mt5", MT5Preprocessor(min_coverage=0.9))
    with pytest.raises(ValueError, match="settings differ"):
        other.load(exported)


def test_dataset_and_collator_mask_target_padding(mt5_tokenizer):
    records, _ = MT5Preprocessor().run(pd.DataFrame([_document(), _document("doc-2")]))
    for record in records:
        record["reference_json"] = json.loads(json.dumps(record["reference_json"]))
        # Add an extra field with a shorter target for the second record.
    records[1]["reference_json"] = {"metadata": {"page_count": 1}}
    dataset = MT5InvoiceDataset(
        records, mt5_tokenizer, max_source_length=64, max_target_length=128
    )
    assert len(dataset) == 2
    collator = MT5DataCollator(pad_token_id=mt5_tokenizer.pad_token_id)
    batch = collator([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["labels"].shape[0] == 2
    shortest = dataset[1]
    assert (batch["labels"][1, len(shortest["labels"]) :] == -100).all()
    assert batch["document_id"] == ["doc-1", "doc-2"]
