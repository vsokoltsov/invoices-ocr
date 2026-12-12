"""Check address reconstruction at the document output boundary."""

import copy
import math

import pandas as pd
import pytest

from app.extraction.layoutlm.address import AddressNameAssociator, AddressReconstructor
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder
from app.extraction.schema import InvoiceLabelSchema


@pytest.mark.parametrize(
    "left,right",
    [("Zip:", "10019"), ("Reston,", "Virginia 20194")],
)
def test_seller_address_groups_same_line_across_a_wide_gap(
    left: str, right: str
) -> None:
    spans = [
        {
            "page": 0,
            "label": "invoice.seller_address",
            "text": text,
            "bbox": box,
            "start": index,
            "end": index + 1,
            "confidence": 0.9,
        }
        for index, (text, box) in enumerate(
            [(left, [100, 100, 130, 110]), (right, [165, 100, 250, 110])]
        )
    ]
    assert [span["text"] for span in AddressReconstructor(2.0).reconstruct(spans)] == [
        f"{left} {right}"
    ]


@pytest.mark.parametrize(
    "second,third,expected",
    [
        ("NY 10019", "Remit To:", ["10 Main St\nNY 10019", "Remit To:"]),
        ("NY 10019", "Phone #:", ["10 Main St\nNY 10019", "Phone #:"]),
        ("NY 10019-1234", "P.O. Box 3", ["10 Main St\nNY 10019-1234", "P.O. Box 3"]),
        ("PO Box 1", "P.O. Box 3", ["10 Main St\nPO Box 1", "P.O. Box 3"]),
        ("New York", "P.O. Box 3", ["10 Main St\nNew York\nP.O. Box 3"]),
    ],
)
def test_address_stops_at_vertical_block_boundaries(
    second: str, third: str, expected: list[str]
) -> None:
    spans = [
        {
            "page": 0,
            "label": "invoice.seller_address",
            "text": text,
            "bbox": [100, 100 + 20 * index, 200, 110 + 20 * index],
            "start": index,
            "end": index + 1,
            "confidence": 0.9,
        }
        for index, text in enumerate(["10 Main St", second, third])
    ]
    assert [
        span["text"] for span in AddressReconstructor().reconstruct(spans)
    ] == expected


def test_address_grouping_stops_at_an_intervening_ocr_line() -> None:
    spans = [
        {
            "page": 0,
            "label": "invoice.seller_address",
            "text": text,
            "bbox": [100, 100 + 30 * index, 200, 110 + 30 * index],
            "start": index,
            "end": index + 1,
            "confidence": 0.9,
        }
        for index, text in enumerate(["10 Main St", "Richmond VA"])
    ]
    context_words = [
        {"page": 0, "text": "Phone", "bbox": [100, 115, 150, 125]},
        {"page": 0, "text": "555-0100", "bbox": [160, 115, 220, 125]},
    ]

    assert [
        span["text"]
        for span in AddressReconstructor().reconstruct(spans, context_words)
    ] == ["10 Main St", "Richmond VA"]


@pytest.mark.parametrize(
    "name_change,expected",
    [
        ({}, "Aligned"),
        ({"bbox": [100, 170, 140, 180]}, "Aligned"),
        ({"label": "invoice.client_name"}, "Higher confidence"),
        ({"page": 1}, "Higher confidence"),
        ({"document_id": "other"}, "Higher confidence"),
    ],
)
def test_role_alignment_changes_address_selection_without_changing_confidence(
    name_change: dict,
    expected: str,
) -> None:
    spans = [
        {
            "document_id": "doc",
            "page": 0,
            "label": field,
            "text": text,
            "bbox": box,
            "start": index,
            "end": index + 1,
            "confidence": confidence,
        }
        for index, (field, text, box, confidence) in enumerate(
            [
                ("invoice.seller_name", "Name", [105, 200, 150, 210], 0.9),
                ("invoice.seller_address", "Aligned", [100, 200, 200, 210], 0.8),
                (
                    "invoice.seller_address",
                    "Higher confidence",
                    [100, 500, 200, 510],
                    0.83,
                ),
            ]
        )
    ]
    spans[0].update(name_change)
    builder = InvoiceJSONBuilder(
        InvoiceLabelSchema({"invoice.seller_address": "SELLER_ADDRESS"}),
        address_name_gap_ratio=0,
    )
    assert builder.build(spans)["invoice"]["seller_address"] == expected
    assert [
        match["confidence"]
        for match in builder.matches(spans)["invoice.seller_address"]
    ] == [0.8, 0.83]


def test_low_confidence_name_does_not_change_address_ranking() -> None:
    spans = [
        {
            "document_id": "doc",
            "page": 0,
            "label": field,
            "text": text,
            "bbox": box,
            "start": index,
            "end": index + 1,
            "confidence": confidence,
        }
        for index, (field, text, box, confidence) in enumerate(
            [
                ("invoice.seller_name", "Name", [105, 200, 150, 210], 0.79),
                ("invoice.seller_address", "Aligned", [100, 200, 200, 210], 0.8),
                (
                    "invoice.seller_address",
                    "Higher confidence",
                    [100, 500, 200, 510],
                    0.83,
                ),
            ]
        )
    ]
    builder = InvoiceJSONBuilder(
        InvoiceLabelSchema({"invoice.seller_address": "SELLER_ADDRESS"}),
        address_name_gap_ratio=0,
    )

    assert builder.build(spans)["invoice"]["seller_address"] == "Higher confidence"
    assert [
        match["confidence"]
        for match in builder.matches(spans)["invoice.seller_address"]
    ] == [0.8, 0.83]


@pytest.mark.parametrize("gap, counts", [(None, [1, 2]), (2, [2, 2]), (0, [2, 2])])
def test_default_gaps_depend_on_address_role_and_allow_shared_override(gap, counts):
    schema = InvoiceLabelSchema(
        {
            "invoice.client_address": "CLIENT_ADDRESS",
            "invoice.seller_address": "SELLER_ADDRESS",
        }
    )
    spans = [
        {
            "page": 0,
            "label": field,
            "text": text,
            "bbox": box,
            "start": index,
            "end": index + 1,
            "confidence": 0.9,
        }
        for field in schema.field_to_entity
        for index, (text, box) in enumerate(
            [("10 Main St", [100, 100, 200, 110]), ("Richmond", [100, 160, 200, 170])]
        )
    ]
    builder = InvoiceJSONBuilder(schema, address_gap_ratio=gap)
    matches = builder.matches(spans)
    assert [len(matches[field]) for field in schema.field_to_entity] == counts
    assert builder.build(spans)["invoice"]["client_address"] == (
        "10 Main St\nRichmond" if gap is None else "10 Main St"
    )
    joined = InvoiceJSONBuilder(schema, join_address_fragments=True).build(spans)
    assert joined["invoice"]["seller_address"] == "10 Main St\nRichmond"


@pytest.mark.parametrize("gap, expected", [(0, 3), (0.5, 3), (1, 2), (1.5, 2)])
def test_grouping_uses_word_height_and_keeps_distant_occurrences(gap, expected):
    spans = [
        {
            "document_id": "a",
            "page": 0,
            "label": "invoice.client_address",
            "text": text,
            "bbox": box,
            "start": i,
            "end": i + 1,
            "confidence": confidence,
        }
        for i, (text, box, confidence) in enumerate(
            [
                ("10 Main St", [100, 100, 180, 110], 0.8),
                ("Richmond VA", [100, 120, 190, 130], 0.6),
                ("Other address", [100, 600, 200, 610], 0.5),
            ]
        )
    ]
    original = copy.deepcopy(spans)
    schema = InvoiceLabelSchema({"invoice.client_address": "CLIENT_ADDRESS"})
    builder = InvoiceJSONBuilder(schema, address_gap_ratio=gap)
    candidates = builder.matches(spans)["invoice.client_address"]
    assert len(candidates) == expected
    assert builder.build(spans)["invoice"]["client_address"] == (
        "10 Main St\nRichmond VA" if gap >= 1 else "10 Main St"
    )
    if gap >= 1:
        assert candidates[0]["confidence"] == pytest.approx(0.7)
        assert candidates[0]["bbox"] == [0.1, 0.1, 0.19, 0.13]
    assert spans == original


def test_grouping_keeps_documents_pages_roles_and_columns_separate():
    spans = [
        {
            "document_id": doc,
            "page": page,
            "label": field,
            "text": str(i),
            "bbox": box,
            "start": i,
            "end": i + 1,
            "confidence": 0.9,
        }
        for i, (doc, page, field, box) in enumerate(
            [
                ("a", 0, "invoice.client_address", [100, 100, 200, 110]),
                ("a", 0, "invoice.client_address", [500, 120, 600, 130]),
                ("a", 1, "invoice.client_address", [100, 120, 200, 130]),
                ("b", 0, "invoice.client_address", [100, 120, 200, 130]),
                ("a", 0, "invoice.seller_address", [100, 120, 200, 130]),
                ("a", 0, "invoice.client_name", [100, 90, 200, 100]),
            ]
        )
    ]
    assert len(AddressReconstructor().reconstruct(spans[::-1])) == len(spans)
    assert AddressReconstructor().reconstruct([]) == []


def test_grouping_limits_chains_and_handles_boxes_without_height():
    spans = [
        {
            "page": 0,
            "label": "invoice.client_address",
            "text": str(i),
            "bbox": [0, i * 20, 100, i * 20 + 10],
            "start": i,
            "end": i + 1,
            "confidence": 0.9,
        }
        for i in range(10)
    ]
    assert len(AddressReconstructor(max_height_ratio=3).reconstruct(spans)) == 5
    spans[0]["bbox"] = [0, 0, 0, 0]
    assert AddressReconstructor().reconstruct(spans[:1]) == spans[:1]


@pytest.mark.parametrize("gap", [-1, math.inf, math.nan])
def test_grouping_rejects_invalid_gap(gap):
    with pytest.raises(ValueError, match="gap_ratio"):
        InvoiceJSONBuilder(InvoiceLabelSchema({}), address_gap_ratio=gap)


def test_grouping_rejects_nonpositive_block_height() -> None:
    with pytest.raises(ValueError, match="max_height_ratio"):
        AddressReconstructor(max_height_ratio=0)


def test_inspection_groups_source_words_without_reference_or_gold_leakage():
    schema = InvoiceLabelSchema({"invoice.client_address": "CLIENT_ADDRESS"})
    words = pd.DataFrame(
        [
            {
                "document_id": "a",
                "page": 0,
                "word_index": i,
                "text": text,
                "bbox": box,
                "predicted_label": "B-CLIENT_ADDRESS",
                "gold_label": "O",
                "confidence": confidence,
            }
            for i, (text, box, confidence) in enumerate(
                [
                    ("Richmond", [100, 120, 150, 130], 0.6),
                    ("2601", [100, 100, 120, 110], 0.9),
                    ("Northwind", [125, 100, 180, 110], 0.9),
                ]
            )
        ]
    )
    source = {
        "invoice": {
            "client_address": {
                "value": "2601 Northwind\nRichmond",
                "source_values": ["2601 Northwind\nRichmond"],
                "pages": [0],
                "bbox": [[0.1, 0.1, 0.18, 0.13]],
            }
        }
    }
    pages = [{"document_id": "a", "reference_json": source}]
    payload, fields, metrics = DocumentJSONInspector(schema).inspect(
        words, pages, epoch=1
    )
    candidate = payload["documents"][0]["matches"]["invoice.client_address"][0]
    assert candidate["value"] == "2601 Northwind\nRichmond"
    assert candidate["confidence"] == pytest.approx(0.8)
    assert fields.iloc[0].whitespace_match
    assert metrics["occurrences"]["f1"] == 1
    pages[0]["reference_json"] = {}
    without_reference, _, _ = DocumentJSONInspector(schema).inspect(
        words, pages, epoch=1
    )
    assert (
        without_reference["documents"][0]["matches"]
        == payload["documents"][0]["matches"]
    )


def test_grouping_deduplicates_source_words_and_preserves_same_line_order():
    word = {
        "word_index": 0,
        "text": "Main",
        "bbox": [10, 10, 20, 20],
        "confidence": 0.8,
    }
    spans = [
        {
            "label": "invoice.client_address",
            "page": 0,
            "text": "Main",
            "start": 0,
            "end": 1,
            "bbox": word["bbox"],
            "confidence": 0.8,
            "source_words": [word],
        },
        {
            "label": "invoice.client_address",
            "page": 0,
            "text": "Main St",
            "start": 0,
            "end": 2,
            "bbox": [10, 10, 30, 20],
            "confidence": 0.8,
            "source_words": [
                word,
                {**word, "word_index": 1, "text": "St", "bbox": [22, 10, 30, 20]},
            ],
        },
    ]
    result = AddressReconstructor().reconstruct(spans)
    assert result[0]["text"] == "Main St"
    assert len(result[0]["source_words"]) == 2


@pytest.mark.parametrize(
    "gap, expected", [(0, "10 Main St"), (0.5, "10 Main St"), (1, "Acme\n10 Main St")]
)
def test_name_association_uses_gap_and_preserves_name_prediction(gap, expected):
    schema = InvoiceLabelSchema(
        {
            "invoice.client_name": "CLIENT_NAME",
            "invoice.client_address": "CLIENT_ADDRESS",
        }
    )
    spans = [
        {
            "document_id": "a",
            "page": 0,
            "label": field,
            "text": text,
            "bbox": box,
            "start": i,
            "end": i + 1,
            "confidence": confidence,
        }
        for i, (field, text, box, confidence) in enumerate(
            [
                ("invoice.client_name", "Acme", [100, 100, 150, 110], 0.9),
                ("invoice.client_address", "10 Main St", [100, 120, 200, 130], 0.8),
            ]
        )
    ]
    original = copy.deepcopy(spans)
    builder = InvoiceJSONBuilder(schema, address_name_gap_ratio=gap)
    result = builder.build(spans)
    assert result["invoice"] == {"client_name": "Acme", "client_address": expected}
    candidate = builder.matches(spans)["invoice.client_address"][0]
    if gap >= 1:
        assert candidate["associated_name"]["value"] == "Acme"
        assert candidate["associated_name"]["bbox"] == [0.1, 0.1, 0.15, 0.11]
        assert candidate["confidence"] == pytest.approx(0.85)
    else:
        assert "associated_name" not in candidate
    assert spans == original


@pytest.mark.parametrize(
    "change",
    [
        {"document_id": "b"},
        {"page": 1},
        {"label": "invoice.seller_name"},
        {"bbox": [100, 160, 150, 170]},
        {"bbox": [500, 100, 550, 110]},
        {"bbox": [100, 100, 100, 110]},
    ],
)
def test_name_association_rejects_wrong_role_page_document_and_position(change):
    address = {
        "document_id": "a",
        "page": 0,
        "label": "invoice.client_address",
        "text": "10 Main St",
        "bbox": [100, 120, 200, 130],
        "start": 1,
        "end": 2,
        "confidence": 0.8,
    }
    name = {
        **address,
        "label": "invoice.client_name",
        "text": "Acme",
        "bbox": [100, 100, 150, 110],
        "start": 0,
        "end": 1,
        **change,
    }
    assert AddressNameAssociator().associate([address, name]) == [address, name]


def test_name_association_requires_positive_source_word_heights() -> None:
    common = {"page": 0, "source_words": [{"bbox": [100, 100, 150, 100]}]}
    name = dict(common, label="invoice.client_name", bbox=[100, 100, 150, 110])
    address = dict(common, label="invoice.client_address", bbox=[100, 120, 200, 130])
    assert AddressNameAssociator().associate([name, address]) == [name, address]


def test_name_association_rejects_ambiguous_pairs_and_uses_nearest_block_once():
    name = {
        "document_id": "a",
        "page": 0,
        "label": "invoice.seller_name",
        "text": "Acme",
        "bbox": [100, 100, 200, 110],
        "start": 0,
        "end": 1,
        "confidence": 0.9,
    }
    address = {
        **name,
        "label": "invoice.seller_address",
        "text": "Main St",
        "bbox": [100, 120, 200, 130],
        "start": 1,
        "end": 2,
    }
    competing_address = {**address, "start": 2, "end": 3}
    competing_name = {**name, "start": 3, "end": 4}
    associator = AddressNameAssociator(gap_ratio=3)
    assert associator.associate([name, address, competing_address]) == [
        name,
        address,
        competing_address,
    ]
    assert associator.associate([name, address, competing_name]) == [
        name,
        address,
        competing_name,
    ]
    competing_address["bbox"] = [100, 140, 200, 150]
    result = associator.associate([name, address, competing_address])
    assert result[1]["text"] == "Acme\nMain St"
    assert result[2] == competing_address


def test_inspection_associates_names_without_gold_or_reference_leakage():
    schema = InvoiceLabelSchema(
        {
            "invoice.client_name": "CLIENT_NAME",
            "invoice.client_address": "CLIENT_ADDRESS",
        }
    )
    words = pd.DataFrame(
        [
            {
                "document_id": "a",
                "page": 0,
                "word_index": i,
                "text": text,
                "bbox": box,
                "predicted_label": label,
                "gold_label": "O",
                "confidence": 0.9,
            }
            for i, (text, label, box) in enumerate(
                [
                    ("Acme", "B-CLIENT_NAME", [100, 100, 150, 110]),
                    ("Main St", "B-CLIENT_ADDRESS", [100, 120, 200, 130]),
                ]
            )
        ]
    )
    source = {
        "invoice": {
            "client_address": {
                "value": "Acme\nMain St",
                "source_values": ["Acme\nMain St"],
                "pages": [0],
                "bbox": [[0.1, 0.1, 0.2, 0.13]],
            }
        }
    }
    inspector = DocumentJSONInspector(schema)
    payload, fields, metrics = inspector.inspect(
        words, [{"document_id": "a", "reference_json": source}], epoch=1
    )
    empty, _, _ = inspector.inspect(
        words, [{"document_id": "a", "reference_json": {}}], epoch=1
    )
    assert payload["documents"][0]["matches"] == empty["documents"][0]["matches"]
    address = fields[fields.field.eq("invoice.client_address")].iloc[0]
    assert address.whitespace_match
    assert address.true_positives == 1
    assert metrics["fields"][1]["occurrences"]["recall"] == 1


@pytest.mark.parametrize("gap", [-1, math.inf, math.nan])
def test_name_association_rejects_invalid_gap(gap):
    with pytest.raises(ValueError, match="gap_ratio"):
        InvoiceJSONBuilder(InvoiceLabelSchema({}), address_name_gap_ratio=gap)


def test_name_association_supports_same_line_without_duplicate_source_words():
    word = {
        "word_index": 0,
        "text": "Acme",
        "bbox": [100, 100, 150, 110],
        "confidence": 0.9,
    }
    name = {
        "page": 0,
        "label": "invoice.client_name",
        "text": "Acme",
        "bbox": word["bbox"],
        "start": 0,
        "end": 1,
        "confidence": 0.9,
        "source_words": [word],
    }
    street = {**word, "word_index": 1, "text": "Main St", "bbox": [155, 100, 200, 110]}
    address = {
        **name,
        "label": "invoice.client_address",
        "bbox": street["bbox"],
        "text": "Main St",
        "start": 1,
        "end": 2,
        "source_words": [word, street],
    }
    result = AddressNameAssociator().associate([name, address])
    assert result[1]["text"] == "Acme Main St"
    assert len(result[1]["source_words"]) == 2


def test_reconstruct_blocks_duplicate_header_fragment_merge_but_keeps_single_span():
    upper_header = {
        "document_id": "doc",
        "page": 0,
        "label": "invoice.client_address",
        "text": "Katz Media Group",
        "bbox": [100, 100, 220, 110],
        "start": 0,
        "end": 1,
        "confidence": 0.7,
        "source_words": [
            {
                "word_index": 0,
                "text": "Katz Media Group",
                "bbox": [100, 100, 220, 110],
                "confidence": 0.7,
            }
        ],
    }
    lower_block = {
        "document_id": "doc",
        "page": 0,
        "label": "invoice.client_address",
        "text": "Katz Media Group\n125 West 55th Street",
        "bbox": [100, 125, 250, 150],
        "start": 2,
        "end": 4,
        "confidence": 0.9,
        "source_words": [
            {
                "word_index": 2,
                "text": "Katz Media Group",
                "bbox": [100, 125, 220, 135],
                "confidence": 0.9,
            },
            {
                "word_index": 3,
                "text": "125 West 55th Street",
                "bbox": [100, 140, 250, 150],
                "confidence": 0.9,
            },
        ],
    }
    reconstructed = AddressReconstructor().reconstruct([upper_header, lower_block])
    assert [span["text"] for span in reconstructed] == [
        "Katz Media Group",
        "Katz Media Group\n125 West 55th Street",
    ]

    # Single contiguous multi-line span with repeated lines remains intact.
    single_span = {
        "document_id": "doc2",
        "page": 0,
        "label": "invoice.client_address",
        "text": "PHILIP MORRIS\nPHILIP MORRIS\n120 PARK AVE",
        "bbox": [100, 100, 240, 145],
        "start": 0,
        "end": 3,
        "confidence": 0.95,
    }
    assert AddressReconstructor().reconstruct([single_span])[0]["text"] == (
        "PHILIP MORRIS\nPHILIP MORRIS\n120 PARK AVE"
    )
