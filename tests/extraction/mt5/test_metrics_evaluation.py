from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from transformers import PreTrainedTokenizerFast

from app.aggregates.mt5.params import MT5CheckpointMetric, MT5MultiPageMode
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.evaluation import MT5BodyEvaluator
from app.extraction.mt5.metrics import (
    compute_mt5_body_metrics,
    merge_page_chunk_predictions,
)
from app.extraction.mt5.model import GeneratedMT5Output, MT5FieldGenerator
from app.pipelines.mt5.dataloader import MT5DataLoaders


@pytest.mark.parametrize("mode", list(MT5MultiPageMode))
def test_sorted_evaluation_aligns_document_ids_and_keeps_page_tie_order(
    mt5_tokenizer: PreTrainedTokenizerFast, tmp_path: Path, mode: MT5MultiPageMode
) -> None:
    def page(index: int, word: str, length: int) -> dict:
        return {
            "page": index,
            "words": [word] * length,
            "boxes": [[0.1, 0.1, 0.2, 0.2]] * length,
        }

    field = "invoice.seller_name"
    expected = {"short": "Acme", "long": "Corp", "medium": "2024"}
    records = []
    for (document_id, word), length in zip(expected.items(), (2, 16, 8), strict=True):
        pages = [page(0, word, length)]
        if document_id == "short" and mode == MT5MultiPageMode.PAGE_CHUNK:
            pages.append(page(1, "100.00", 20))
        records.append(
            {
                "document_id": document_id,
                "pages": pages,
                "reference_json": _reference(**{field: word}),
            }
        )
    device = torch.device("cpu")
    loaders = MT5DataLoaders(
        tokenizer=mt5_tokenizer,
        device=device,
        batch_size=1,
        eval_batch_size=2,
        multi_page_mode=mode,
        max_length_tokens=64,
    )
    loader = loaders.create_loader(pd.DataFrame(records), training=False)
    batches = list(loader)
    assert [len(batch["document_id"]) for batch in batches] == (
        [2, 2] if mode == MT5MultiPageMode.PAGE_CHUNK else [2, 1]
    )
    lengths = [
        int(length)
        for batch in batches
        for length in batch["attention_mask"].sum(dim=1)
    ]
    assert lengths == sorted(lengths, reverse=True)
    assert batches[0]["document_id"] == (
        ["short", "long"] if mode == MT5MultiPageMode.PAGE_CHUNK else ["long", "medium"]
    )
    active = False

    @contextmanager
    def autocast(_device: torch.device) -> Generator[None]:
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def forward(*_args: object) -> SimpleNamespace:
        assert active
        return SimpleNamespace(loss=torch.tensor(0.5))

    def generate(
        _tokenizer: object,
        input_ids: torch.Tensor,
        _attention_mask: torch.Tensor,
        *,
        return_scores: bool,
        **_kwargs: object,
    ) -> GeneratedMT5Output:
        assert return_scores == (mode == MT5MultiPageMode.PAGE_CHUNK)
        texts = [
            MT5TargetCodec.encode(
                _reference(**{field: mt5_tokenizer.decode([row[2].item()])})
            )
            for row in input_ids
        ]
        return GeneratedMT5Output(
            texts,
            [[] for _ in texts],
            [1.0] * len(texts),
            [{field: 1.0} for _ in texts],
        )

    model = Mock(spec=MT5FieldGenerator, side_effect=forward)
    model.autocast.side_effect = autocast
    model.generate.side_effect = generate
    artifacts = MT5Artifacts(
        tmp_path / "output", diagnostics_dir=tmp_path / "diagnostics"
    )
    evaluator = MT5BodyEvaluator(
        model, mt5_tokenizer, device, artifacts=artifacts, multi_page_mode=mode
    )

    result = evaluator.evaluate(loader, epoch=1)

    assert result.generation_evaluated
    assert result.normalized_document_accuracy == 1.0
    path = tmp_path / "diagnostics/validation/document_fields.csv"
    fields = pd.read_csv(path, dtype={"predicted_value": str})
    seller_names = fields.loc[fields["field"] == field].set_index("document_id")
    assert seller_names["predicted_value"].to_dict() == expected

    before = path.read_bytes()
    model.generate.reset_mock()
    loss_only = evaluator.evaluate(loader, epoch=2, run_generation=False)

    assert not loss_only.generation_evaluated
    assert loss_only.loss == pytest.approx(0.5)
    assert loss_only.metric_contract == "mt5_body_v2"
    assert loss_only.scalars["missing_field_rate_micro"] == 0.0
    model.generate.assert_not_called()
    assert path.read_bytes() == before


def _fields(values):
    return {
        "schema_valid": True,
        "values": {field: values.get(field) for field in FIELD_TO_ENTITY},
        "field_scores": {
            field: 0.9 for field, value in values.items() if value is not None
        },
    }


def _reference(**values):
    reference = {"invoice": {}, "payment_instructions": {}, "subtotal": {}}
    for field in FIELD_TO_ENTITY:
        group, key = field.split(".", 1)
        reference[group][key] = {"value": values.get(field)}
    return reference


def test_mt5_body_metrics_exact_dod_and_diagnostics():
    truthful = {
        "invoice.client_address": "Client Addr",
        "invoice.client_name": "Buyer Inc",
        "invoice.seller_address": "Seller Addr",
        "invoice.seller_name": "P.O. BOX",
        "invoice.invoice_number": "INV-42",
        "invoice.invoice_date": "2024-01-02",
        "payment_instructions.account_number": "GB12",
        "subtotal.tax": "10.00",
        "subtotal.total": "63,380.04",
    }
    records = {
        "doc-1": {
            "document_id": "doc-1",
            "reference_json": _reference(**truthful),
            "pages": [
                {
                    "page": 0,
                    "words": [
                        "INV-42",
                        "2024-01-02",
                        "GB12",
                        "10.00",
                        "63,380.04",
                        "P.0. BOX",
                    ],
                    "boxes": [],
                }
            ],
            "ocr_span_text": {
                "invoice.seller_name": "P.0. BOX",
                "subtotal.total": "$ 63,380.04",
            },
        },
        "doc-2": {
            "document_id": "doc-2",
            "reference_json": _reference(
                **{
                    **truthful,
                    "invoice.client_name": "Other Buyer",
                    "invoice.seller_name": "Other Seller",
                    "invoice.invoice_number": "INV-99",
                    "subtotal.total": "500.00",
                }
            ),
            "pages": [
                {
                    "page": 0,
                    "words": [
                        "Other",
                        "Buyer",
                        "Other",
                        "Seller",
                        "2024-01-02",
                        "GB12",
                        "10.00",
                        "500.00",
                    ],
                    "boxes": [],
                }
            ],
            "ocr_span_text": {},
        },
    }
    doc2_values = {
        **truthful,
        "invoice.client_name": "Other Seller",
        "invoice.seller_name": "Other Buyer",
        "invoice.invoice_number": None,
        "payment_instructions.account_number": None,
        "subtotal.total": "99999.99",
        "invoice.client_address": "Other Addr",
        "invoice.seller_address": "Other Side",
    }
    truthful2 = {
        **truthful,
        "invoice.client_address": "Other Addr",
        "invoice.seller_address": "Other Side",
        "payment_instructions.account_number": None,
    }
    records["doc-2"]["reference_json"] = _reference(
        **{
            **truthful2,
            "invoice.client_name": "Other Buyer",
            "invoice.seller_name": "Other Seller",
            "invoice.invoice_number": "INV-99",
            "subtotal.total": "500.00",
        }
    )
    merged = {
        "doc-1": _fields(truthful),
        "doc-2": _fields(doc2_values),
    }
    merged["doc-2"]["schema_valid"] = False
    result, diagnostics = compute_mt5_body_metrics(
        merged,
        records,
        epoch=1,
        split="test",
        checkpoint_metric=MT5CheckpointMetric.MT5_BODY_HYBRID,
    )
    assert result.schema_validity_rate == pytest.approx(0.5)
    assert result.whitespace_document_accuracy == pytest.approx(0.5)
    assert result.normalized_document_accuracy == pytest.approx(0.5)
    assert result.scalar_fields_normalized_accuracy == pytest.approx(0.75)
    assert 0.0 < result.party_fields_mean_anls < 1.0
    assert result.ungrounded_digit_hallucination_rate == pytest.approx(1 / 16)
    assert result.metric_contract == "mt5_body_v2"
    assert result.missing_field_rate_mean == pytest.approx(1 / 18)
    assert result.missing_field_rate_micro == pytest.approx(1 / 17)
    assert result.scalars["missing_field_rate_mean"] == pytest.approx(1 / 18)
    assert result.scalars["missing_field_rate_micro"] == pytest.approx(1 / 17)
    assert result.ocr_repair_vs_hallucination == {
        "frozen_ocr_mismatch_fields": 2,
        "repaired_to_exact_gold": 2,
        "copied_verbatim_from_ocr": 0,
        "hallucinated_ungrounded_digits": 1,
    }
    assert result.spatial_party_disambiguation["client_as_seller_swaps"] == 1
    assert result.spatial_party_disambiguation["seller_as_client_swaps"] == 1
    assert result.mt5_body_hybrid == pytest.approx(
        0.30 * result.normalized_document_accuracy
        + 0.20 * result.whitespace_document_accuracy
        + 0.20 * result.scalar_fields_normalized_accuracy
        + 0.20 * result.party_fields_mean_anls
        + 0.10 * result.schema_validity_rate
        - 0.20 * result.ungrounded_digit_hallucination_rate
    )
    assert result.reference_leakage_in_inference == 0
    assert result.entity_f1 >= 0.0
    for key in ("micro avg", "macro avg", "weighted avg"):
        assert key in result.entity_report
    assert any(row["status"] != "correct" for row in diagnostics["document_fields"])


@pytest.mark.parametrize(
    ("field", "prediction", "page_words", "ungrounded"),
    [
        pytest.param(
            "invoice.seller_address",
            "BSMG Worldwide\n625 N. Michigan Ave., Ste. 2500\nChicago, IL 60611-3110",
            "BSMG Worldwide 625 N. Michigan Ave., Ste. 2500 "
            "2-09-00 Chicago, IL 60611-3110",
            False,
            id="address-with-interleaved-date",
        ),
        pytest.param(
            "subtotal.total",
            "$48,500.00",
            "48 500 10.00",
            True,
            id="amount-with-unrelated-digits",
        ),
        pytest.param(
            "invoice.invoice_number",
            "625 59709",
            "625 597 109",
            True,
            id="ungrounded-id-with-grounded-token",
        ),
    ],
)
def test_compute_mt5_body_metrics_grounds_digits_per_prediction_token(
    field: str, prediction: str, page_words: str, ungrounded: bool
) -> None:
    result, diagnostics = compute_mt5_body_metrics(
        {"doc": _fields({field: prediction})},
        {"doc": {"pages": [{"words": page_words.split()}]}},
        epoch=1,
        split="validation",
    )

    row = next(row for row in diagnostics["document_fields"] if row["field"] == field)
    assert row["ungrounded_digits"] is ungrounded
    assert result.ungrounded_digit_hallucination_rate == float(ungrounded)
    assert result.missing_field_rate_micro == 0.0


def test_page_chunk_merge_recovers_last_page_total_without_reference():
    chunks = {
        "doc-1": [
            {
                "schema_valid": True,
                "values": {
                    **{field: None for field in FIELD_TO_ENTITY},
                    "invoice.invoice_number": "INV-1",
                    "subtotal.total": None,
                },
                "field_scores": {"invoice.invoice_number": 0.9},
            },
            {
                "schema_valid": True,
                "values": {
                    **{field: None for field in FIELD_TO_ENTITY},
                    "invoice.invoice_number": "WRONG",
                    "subtotal.total": "100.00",
                },
                "field_scores": {
                    "invoice.invoice_number": 0.5,
                    "subtotal.total": 0.6,
                },
            },
        ]
    }
    merged = merge_page_chunk_predictions(chunks)
    assert merged["doc-1"]["values"]["invoice.invoice_number"] == "INV-1"
    assert merged["doc-1"]["values"]["subtotal.total"] == "100.00"
    assert merged["doc-1"]["schema_valid"] is True


def test_ocr_repair_counts_copied_verbatim_ocr_text():
    expected = "P.O. BOX"
    records = {
        "doc": {
            "document_id": "doc",
            "reference_json": _reference(
                **{
                    **{field: "x" for field in FIELD_TO_ENTITY},
                    "invoice.seller_name": expected,
                }
            ),
            "pages": [{"page": 0, "words": ["P.0.", "BOX"], "boxes": []}],
            "ocr_span_text": {"invoice.seller_name": "P.0. BOX"},
        }
    }
    values = {field: "x" for field in FIELD_TO_ENTITY}
    values["invoice.seller_name"] = "P.0. BOX"
    result, _ = compute_mt5_body_metrics(
        {"doc": _fields(values)}, records, epoch=1, split="test"
    )
    assert result.ocr_repair_vs_hallucination["frozen_ocr_mismatch_fields"] == 1
    assert result.ocr_repair_vs_hallucination["copied_verbatim_from_ocr"] == 1
    assert result.ocr_repair_vs_hallucination["repaired_to_exact_gold"] == 0
