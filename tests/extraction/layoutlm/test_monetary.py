"""Check language-agnostic monetary normalization and currency resolution."""

import pytest

from app.extraction.layoutlm.monetary import MonetaryNormalizer


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("$3.75", "3.75"),
        ("$1,870.00", "1870.00"),
        ("500.00/", "500.00"),
        ("200.", "200.00"),
        ("(12.50)", "-12.50"),
        ("EUR 5,00", "5.00"),
        ("US$ 4.50", "4.50"),
        ("$", None),
        ("US$", None),
        ("EUR", None),
        ("bad text", "bad text"),
        (None, None),
    ],
)
def test_canonical_amount(value: str | None, expected: str | None) -> None:
    assert MonetaryNormalizer.canonical_amount(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("USD 100.00", "USD"),
        ("100.00 USD", "USD"),
        ("$3.75", "$"),
        ("€1,234.56", "€"),
        ("-$3.75", "$"),
        ("100.00", None),
    ],
)
def test_currency_marker(value: str, expected: str | None) -> None:
    marker = MonetaryNormalizer.currency_marker(value)
    assert (marker[1] if marker is not None else None) == expected


def test_normalize_body_items_and_context_currency() -> None:
    invoice = {
        "subtotal": {"tax": "$1.00", "total": "100.00"},
        "items": [
            {
                "fields": {
                    "description": "Widget",
                    "quantity": "2",
                    "unit_price": "$3.75",
                    "total_price": "$7.50",
                }
            }
        ],
    }
    spans = [
        {
            "document_id": "invoice",
            "page": 0,
            "label": "subtotal.total",
            "bbox": [500, 100, 620, 130],
        }
    ]
    context = [
        {
            "document_id": "invoice",
            "page": 0,
            "text": "USD",
            "bbox": [440, 100, 490, 130],
        }
    ]

    result = MonetaryNormalizer.normalize(invoice, spans=spans, context_words=context)
    assert result["subtotal"] == {
        "tax": "1.00",
        "total": "100.00",
        "currency": "USD",
    }
    fields = result["items"][0]["fields"]
    assert fields == {
        "description": "Widget",
        "quantity": "2",
        "unit_price": "3.75",
        "total_price": "7.50",
    }
    assert invoice["subtotal"]["tax"] == "$1.00"


def test_items_only_output_keeps_subtotal_absent() -> None:
    result = MonetaryNormalizer.normalize(
        {"items": [{"fields": {"unit_price": "$2.00", "total_price": "$4.00"}}]}
    )
    assert "subtotal" not in result
    assert result["items"][0]["fields"]["unit_price"] == "2.00"
