"""Check total context across overlapping grouped predictions."""

import pandas as pd

from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.layoutlm.supervision import grouped_training_schema
from app.extraction.schema import InvoiceLabelSchema


def test_total_selector_uses_net_marginal_after_currency_merge() -> None:
    schema = grouped_training_schema(InvoiceLabelSchema({"subtotal.total": "TOTAL"}))
    rows = [
        (0, "Gross", "O", 0.9, [0, 100, 25, 110]),
        (1, "Total", "O", 0.9, [28, 100, 55, 110]),
        (2, "USD", "B-TOTAL", 0.8, [60, 100, 80, 110]),
        (3, "55.00", "B-TOTAL", 0.8, [85, 100, 125, 110]),
        (4, "Net", "O", 0.9, [0, 200, 20, 210]),
        (5, "Total", "O", 0.9, [23, 200, 50, 210]),
        (6, "USD", "B-TOTAL", 0.8, [55, 200, 75, 210]),
        (7, "99.00", "B-TOTAL", 0.8, [80, 200, 120, 210]),
    ]
    words = pd.DataFrame(
        [
            (
                "doc",
                0,
                index,
                text,
                label,
                confidence,
                box,
                head_name,
                window,
                "gold",
            )
            for head in range(6)
            for index, text, label, confidence, box in rows
            for head_name in (f"head-{head}",)
            for window in range(2)
        ],
        columns=pd.Index(
            [
                "document_id",
                "page",
                "word_index",
                "text",
                "predicted_label",
                "confidence",
                "bbox",
                "head",
                "window_index",
                "gold_label",
            ]
        ),
    )

    spans = LayoutLMSpanDecoder(schema).decode(words)
    for span in spans:
        span["auxiliary_spans"] = [
            {
                "entity": "AMOUNT_NET",
                "confidence": 0.9,
                "page": 0,
                "bbox": [5, 200, 15, 210],
            }
        ]
    builder = InvoiceJSONBuilder(schema, grouped=True)
    candidates = builder._candidates(spans)
    result = builder.build(spans)

    net_amount = next(span for span in candidates if span["text"] == "USD 99.00")
    assert net_amount["auxiliary_spans"][0]["entity"] == "AMOUNT_NET"
    assert result["subtotal"]["total"] == "USD 55.00"
    assert "other_fields" not in result
    assert "other_fields.amount_due" not in builder.matches(spans)

    custom = InvoiceJSONBuilder(InvoiceLabelSchema({"other_fields.amount_due": "DUE"}))
    assert custom.build([]) == {"other_fields": {"amount_due": None}}
