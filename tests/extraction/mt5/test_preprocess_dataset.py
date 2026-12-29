import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from transformers import PreTrainedTokenizerFast

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.head_layout import ClassifierMode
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


def test_preprocessor_matches_grouped_layoutlm_for_coextensive_party_boxes() -> None:
    broken = _document("bad")
    broken["json_data"]["invoice"]["seller_name"]["bbox"] = [[0.8, 0.8, 0.9, 0.9]]
    coextensive = _document("coextensive")
    invoice = coextensive["json_data"]["invoice"]
    invoice["client_address"] = {**invoice["client_name"], "value": "Buyer"}
    frame = pd.DataFrame([_document("ok"), broken, coextensive])
    mt5_records, mt5_rejected = MT5Preprocessor().run(frame)
    layout_records, layout_rejected = LayoutLMPreprocessor(
        FIELD_TO_ENTITY, classifier_mode=ClassifierMode.GROUPED
    ).run(frame)

    records = {record["document_id"]: record for record in mt5_records}
    assert (
        set(records)
        == {record["document_id"] for record in layout_records}
        == {
            "ok",
            "coextensive",
        }
    )
    assert mt5_rejected.to_dict("records") == layout_rejected.to_dict("records")
    spans = records["coextensive"]["ocr_span_text"]
    assert spans["invoice.client_address"] == spans["invoice.client_name"] == "Buyer"
    record = records["ok"]
    assert record["ocr_span_text"]["invoice.seller_name"] == "Acme Corp"
    assert record["ocr_span_text"]["invoice.client_name"] == "Buyer"
    assert record["pages"][0]["words"] == ["Acme", "Corp", "Buyer"]
    assert record["pages"][0]["boxes"][0] == [100, 100, 250, 200]


def test_preprocessor_keeps_page_spans_in_word_and_annotation_order() -> None:
    document = _document()
    reference = document["json_data"]
    reference["metadata"]["page_count"] = 2
    seller = reference["invoice"]["seller_name"]
    seller["pages"] = [1, 0]
    seller["bbox"] *= 2
    words = document["text_with_boxes"]
    words.append({"text": "HQ", "start": 15, "page": 1, "bbox": words[0]["bbox"]})
    words.reverse()

    records, rejected = MT5Preprocessor().run(pd.DataFrame([document]))

    assert rejected.empty
    assert records[0]["ocr_span_text"]["invoice.seller_name"] == "HQ\nAcme Corp"
    assert [page["words"] for page in records[0]["pages"]] == [
        ["Acme", "Corp", "Buyer"],
        ["HQ"],
    ]


def test_preparation_serializes_mt5_v2_and_rejects_stale_v1(tmp_path: Path) -> None:
    preparation = ModelPreparation("mt5", MT5Preprocessor(), tmp_path / "rejected.csv")
    exported = preparation(pd.DataFrame([_document()]))
    payload = json.loads(exported.iloc[0].prepared_records)
    assert payload["configuration"] == {
        "version": 2,
        "model": "mt5",
        "reading_order": "xy-cut-v2",
        "fields": FIELD_TO_ENTITY,
        "min_coverage": 0.5,
        "word_assignment": "grouped",
    }
    loaded = preparation.load(exported)
    assert loaded is not None
    assert loaded[0]["document_id"] == "doc-1"
    other = ModelPreparation("mt5", MT5Preprocessor(min_coverage=0.9))
    with pytest.raises(ValueError, match="settings differ"):
        other.load(exported)

    payload["configuration"]["version"] = 1
    del payload["configuration"]["word_assignment"]
    stale = exported.assign(prepared_records=[json.dumps(payload)])
    with pytest.raises(ValueError, match="run preprocess mt5 again"):
        preparation.load(stale)


def test_mt5_invoice_dataset_preserves_last_page_subwords(
    mt5_subword_tokenizer: PreTrainedTokenizerFast, mt5_long_pages: list[dict[str, Any]]
) -> None:
    tokenizer = mt5_subword_tokenizer
    dataset = MT5InvoiceDataset(
        [{"document_id": "long", "pages": mt5_long_pages}], tokenizer
    )
    sample = dataset[0]

    assert len(dataset) == 1
    assert len(sample["prompt"].split()) < 1024
    assert sample["input_ids"][0] == tokenizer.convert_tokens_to_ids("<page:0>")
    assert sample["input_ids"][-3:] == tokenizer("TOTAL 100.00").input_ids
    assert sample["input_ids"][-1] == tokenizer.eos_token_id
    assert dataset.source_lengths == [1024]
    assert sample["attention_mask"] == [1] * 1024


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
