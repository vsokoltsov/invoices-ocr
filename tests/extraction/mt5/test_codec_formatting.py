from typing import Any, cast

import pytest
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from app.aggregates.mt5.params import (
    MT5MultiPageMode,
    MT5SpatialMode,
    MT5TrainingParams,
)
from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.formatting import EncoderPageFormatter


def _reference():
    return {
        "invoice": {
            "client_address": {"value": "1 Main St\nSuite 2"},
            "client_name": {"value": "Buyer Inc"},
            "seller_address": None,
            "seller_name": {"value": "Acme"},
            "invoice_number": {"value": "INV-1"},
            "invoice_date": {"value": "2024-01-02"},
        },
        "payment_instructions": {"account_number": {"value": "GB12"}},
        "subtotal": {"tax": {"value": "10.00"}, "total": {"value": "100.00"}},
    }


def test_codec_round_trips_all_body_fields_and_nulls():
    codec = MT5TargetCodec()
    reference = _reference()
    encoded = codec.encode(reference)
    parsed = codec.parse(encoded)
    assert parsed.schema_valid is True
    assert parsed.failure_reason is None
    assert tuple(parsed.values) == tuple(FIELD_TO_ENTITY)
    assert parsed.values["invoice.client_address"] == "1 Main St\nSuite 2"
    assert parsed.values["invoice.seller_address"] is None
    assert parsed.nested["subtotal"]["total"] == "100.00"
    for field in FIELD_TO_ENTITY:
        assert codec.field_token(field) in encoded


@pytest.mark.parametrize(
    "decoded_address",
    [
        "920 Visa Ct.<nl> Grand  Ave.<nl> Floor 2",
        "920 Visa Ct. <nl>Grand  Ave. <nl>Floor 2",
    ],
)
def test_codec_strips_sentencepiece_spaces_at_line_boundaries(
    decoded_address: str,
) -> None:
    reference = _reference()
    reference["invoice"]["client_address"]["value"] = (
        "920 Visa Ct.\nGrand  Ave.\nFloor 2"
    )
    encoded = MT5TargetCodec.encode(reference)
    decoded = encoded.replace("920 Visa Ct.<nl>Grand  Ave.<nl>Floor 2", decoded_address)

    parsed = MT5TargetCodec.parse(decoded)

    assert parsed.schema_valid
    assert (
        parsed.values["invoice.client_address"] == "920 Visa Ct.\nGrand  Ave.\nFloor 2"
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda text: text.replace(
            MT5TargetCodec.field_token("invoice.client_name"), ""
        ),
        lambda text: text.replace(
            MT5TargetCodec.field_token("invoice.client_name"),
            "</record><f:invoice.client_name>",
        ),
        lambda text: text.replace(
            MT5TargetCodec.field_token("invoice.client_name"),
            MT5TargetCodec.field_token("invoice.seller_name"),
            1,
        ),
        lambda text: text.removesuffix(MT5TargetCodec.RECORD_END_TOKEN),
    ],
)
def test_codec_marks_malformed_output_invalid_without_repair(mutate):
    codec = MT5TargetCodec()
    encoded = mutate(codec.encode(_reference()))
    parsed = codec.parse(encoded)
    assert parsed.schema_valid is False
    assert parsed.failure_reason


def test_duplicate_field_tag_is_invalid():
    codec = MT5TargetCodec()
    encoded = codec.encode(_reference())
    tag = codec.field_token("invoice.client_name")
    parsed = codec.parse(encoded.replace(tag, tag + tag, 1))
    assert parsed.schema_valid is False


def _pages():
    pages = []
    for page in range(3):
        pages.append(
            {
                "page": page,
                "words": [f"p{page}w{i}" for i in range(20)]
                + (["TOTAL", "100.00"] if page == 2 else []),
                "boxes": [
                    [
                        100 + (i % 5) * 150,
                        100 + (i // 5) * 100,
                        200 + (i % 5) * 150,
                        160 + (i // 5) * 100,
                    ]
                    for i in range(20)
                ]
                + ([[600, 800, 750, 850], [800, 800, 950, 850]] if page == 2 else []),
            }
        )
    return pages


def test_head_tail_preserves_last_page_total_tokens():
    formatter = EncoderPageFormatter(
        max_source_length=40,
        multi_page_mode=MT5MultiPageMode.HEAD_TAIL,
    )
    prompts = formatter.format(_pages())
    assert len(prompts) == 1
    tokens = prompts[0].split()
    assert len(tokens) <= 40
    assert tokens[-1] == "100.00"
    assert "TOTAL" in tokens
    assert tokens[0].startswith("<page:0>")


@pytest.mark.parametrize("has_eos", [True, False])
def test_encode_pages_keeps_head_and_tail_within_subword_budget(
    mt5_subword_tokenizer: PreTrainedTokenizerFast,
    mt5_long_pages: list[dict[str, Any]],
    has_eos: bool,
) -> None:
    tokenizer = mt5_subword_tokenizer
    if not has_eos:
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(single="$A")
    formatter = EncoderPageFormatter(max_source_length=1025)
    (prompt,) = formatter.format_untruncated(mt5_long_pages)
    original_ids = tokenizer(
        prompt, add_special_tokens=True, truncation=False
    ).input_ids
    assert len(prompt.split()) < 1025 < len(original_ids)
    assert tokenizer.tokenize("invoiceline") == ["invoice", "##line"]

    (chunk,) = formatter.encode_pages(mt5_long_pages, tokenizer)

    head = 512 if has_eos else 513
    assert chunk["input_ids"] == original_ids[:head] + original_ids[-(1025 - head) :]
    assert chunk["input_ids"][0] == tokenizer.convert_tokens_to_ids("<page:0>")
    assert (
        chunk["input_ids"][-(3 if has_eos else 2) :]
        == tokenizer(
            "TOTAL 100.00", add_special_tokens=True, truncation=False
        ).input_ids
    )
    assert chunk["attention_mask"] == [1] * 1025
    assert chunk["prompt"] == prompt


@pytest.mark.parametrize("word_count", [1, 13])
def test_encode_pages_keeps_tokenizer_ids_at_or_below_budget(
    mt5_subword_tokenizer: PreTrainedTokenizerFast, word_count: int
) -> None:
    pages = [
        {
            "words": ["Acme"] * word_count,
            "boxes": [[0.08, 0.10, 0.14, 0.14]] * word_count,
        }
    ]
    formatter = EncoderPageFormatter(max_source_length=16)
    (chunk,) = formatter.encode_pages(pages, mt5_subword_tokenizer)
    original_ids = mt5_subword_tokenizer(
        chunk["prompt"], add_special_tokens=True, truncation=False
    ).input_ids

    assert len(original_ids) == word_count + 3 <= 16
    assert chunk["input_ids"] == original_ids
    assert chunk["attention_mask"] == [1] * len(original_ids)


def test_page_chunk_emits_one_prompt_per_page():
    formatter = EncoderPageFormatter(
        max_source_length=512,
        multi_page_mode=MT5MultiPageMode.PAGE_CHUNK,
    )
    prompts = formatter.format(_pages())
    assert len(prompts) == 3
    for page, prompt in enumerate(prompts):
        assert f"<page:{page}>" in prompt
        assert "<line>" in prompt


def test_spatial_modes_encode_quantized_coordinates():
    page = {
        "page": 0,
        "words": ["A", "B"],
        "boxes": [[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]],
    }
    line = EncoderPageFormatter(spatial_mode=MT5SpatialMode.LINE_YX).format([page])[0]
    assert "<x:00><y:25>" in line
    bbox = EncoderPageFormatter(spatial_mode=MT5SpatialMode.WORD_BBOX).format([page])[0]
    assert "<x:00><y:00><x:50><y:50>" in bbox
    assert "<x:50><y:00><x:99><y:50>" in bbox


def test_line_yx_preserves_xy_cut_column_order() -> None:
    page = {
        "page": 0,
        "words": ["Left", "Seller", "Address", "Right", "Client", "Address"],
        "boxes": [
            [0.08, 0.10, 0.14, 0.14],
            [0.16, 0.10, 0.22, 0.14],
            [0.08, 0.20, 0.55, 0.24],
            [0.63, 0.10, 0.69, 0.14],
            [0.71, 0.10, 0.77, 0.14],
            [0.63, 0.20, 0.80, 0.24],
        ],
    }
    formatter = EncoderPageFormatter(spatial_mode=MT5SpatialMode.LINE_YX)

    assert formatter.format_untruncated([page]) == [
        "<page:0> <x:08><y:12> Left Seller <x:08><y:22> Address "
        "<x:62><y:12> Right Client <x:62><y:22> Address"
    ]


@pytest.mark.parametrize(
    ("column_gap", "expected"),
    [
        (0.12, "<page:0> <x:08><y:12> Seller <x:62><y:12> Client"),
        (0.50, "<page:0> <x:08><y:12> Seller Client"),
    ],
)
def test_line_yx_splits_same_y_band_at_column_gap(
    column_gap: float, expected: str
) -> None:
    page = {
        "words": ["Seller", "Client"],
        "boxes": [[80, 100, 160, 140], [630, 100, 720, 140]],
    }
    formatter = EncoderPageFormatter(
        spatial_mode=MT5SpatialMode.LINE_YX, column_gap=column_gap
    )

    assert formatter.format_untruncated([page]) == [expected]


@pytest.mark.parametrize("column_gap", [-0.01, 0.0, 1.01])
def test_encoder_page_formatter_rejects_invalid_column_gap(column_gap: float) -> None:
    with pytest.raises(
        ValueError, match="column_gap must be greater than 0 and at most 1"
    ):
        EncoderPageFormatter(column_gap=column_gap)


def test_training_params_reject_fp16_precision():
    for value in ("fp16", "FP16"):
        with pytest.raises(ValueError, match="fp16"):
            MT5TrainingParams(
                dataset_path="d.parquet",
                model_name="google/mt5-base",
                output_dir="out",
                checkpoint_path="out/best.pt",
                precision=cast(Any, value),
            )
