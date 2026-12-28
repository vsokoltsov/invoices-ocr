"""Normalize monetary predictions without language-specific rules."""

from collections.abc import Iterable, Sequence
from copy import deepcopy
from decimal import Decimal
from statistics import median
from unicodedata import category

from babel.numbers import list_currencies

from app.extraction.layoutlm.occurrence import FieldValueNormalizer

ISO_CURRENCIES = frozenset(list_currencies())
CURRENCY_ALIASES = {"US$": "$", "CA$": "$", "A$": "$"}
MONETARY_FIELDS = ("subtotal.tax", "subtotal.total")
ITEM_MONETARY_FIELDS = ("unit_price", "total_price")
CONTEXT_HEIGHT_MULTIPLIER = 4.0


class MonetaryNormalizer:
    """Format monetary predictions and resolve the document currency."""

    @classmethod
    def canonical_amount(cls, value: str | None) -> str | None:
        """Normalize a monetary prediction to a two-decimal string."""
        if value is None:
            return None
        text = value.strip()
        if not text:
            return None
        cleaned, _ = cls._strip_markers(text.rstrip("/:"))
        amount = FieldValueNormalizer.canonical_amount(cleaned)
        if amount is not None:
            return cls._format_decimal(amount)
        return cleaned.strip() or None

    @staticmethod
    def _format_decimal(amount: Decimal) -> str:
        """Format a quantized decimal amount with two fractional digits."""
        return f"{amount:.2f}"

    @classmethod
    def _strip_markers(cls, value: str) -> tuple[str, list[tuple[int, str]]]:
        """Remove edge currency markers and return them with ISO precedence."""
        text = value.strip()
        markers: list[tuple[int, str]] = []
        changed = True
        while changed:
            changed = False
            text = text.strip()
            for alias in sorted(CURRENCY_ALIASES, key=len, reverse=True):
                if text.startswith(alias):
                    markers.append((1, CURRENCY_ALIASES[alias]))
                    text = text[len(alias) :]
                    changed = True
                    break
                if text.endswith(alias):
                    markers.append((1, CURRENCY_ALIASES[alias]))
                    text = text[: -len(alias)]
                    changed = True
                    break
            if changed or not text:
                continue
            code = cls._edge_iso_code(text)
            if code is not None:
                code, start, end = code
                markers.append((2, code))
                text = f"{text[:start]}{text[end:]}"
                changed = True
                continue
            symbol = cls._edge_symbol(text)
            if symbol is not None:
                markers.append((1, symbol))
                index = text.find(symbol)
                text = f"{text[:index]}{text[index + len(symbol) :]}"
                changed = True
        return text.strip(), markers

    @staticmethod
    def _edge_iso_code(value: str) -> tuple[str, int, int] | None:
        """Find an ISO-4217 code token at either edge of the value."""
        leading = value.lstrip(" .,:;/()")
        prefix = leading[:3]
        if len(prefix) == 3 and prefix.isupper() and prefix in ISO_CURRENCIES:
            start = len(value) - len(leading)
            return prefix, start, start + 3
        trailing = value.rstrip(" .,:;/()")
        suffix = trailing[-3:]
        if len(suffix) == 3 and suffix.isupper() and suffix in ISO_CURRENCIES:
            start = len(trailing) - 3
            return suffix, start, start + 3
        return None

    @staticmethod
    def _edge_symbol(value: str) -> str | None:
        """Find a Unicode currency symbol at either edge of the value."""
        text = value.strip()
        if not text:
            return None
        for char in (text[0], text[-1]):
            if category(char) == "Sc":
                return char
        return None

    @classmethod
    def currency_marker(cls, value: str | None) -> tuple[int, str] | None:
        """Read the strongest currency marker from one predicted value."""
        if not value:
            return None
        _, markers = cls._strip_markers(value)
        if not markers:
            for alias in CURRENCY_ALIASES:
                if alias in value:
                    markers.append((1, CURRENCY_ALIASES[alias]))
            for char in value:
                if category(char) == "Sc":
                    markers.append((1, char))
            for token in value.replace("(", " ").replace(")", " ").split():
                stripped = token.strip(".,:;/+-()")
                if stripped.isupper() and stripped in ISO_CURRENCIES:
                    markers.append((2, stripped))
        if not markers:
            return None
        return max(markers, key=lambda marker: marker[0])

    @classmethod
    def normalize(
        cls,
        invoice: dict,
        *,
        spans: Sequence[dict] = (),
        context_words: Sequence[dict] = (),
    ) -> dict:
        """Normalize monetary fields and add the resolved subtotal currency."""
        result = deepcopy(invoice)
        markers = cls._prediction_markers(result)
        subtotal = result.get("subtotal")
        if isinstance(subtotal, dict):
            values = {
                "currency": cls._strongest(
                    [
                        *markers,
                        *cls._context_markers(spans, context_words),
                    ]
                ),
                "tax": cls.canonical_amount(subtotal.get("tax")),
                "total": cls.canonical_amount(subtotal.get("total")),
            }
            values.update(
                {key: value for key, value in subtotal.items() if key not in values}
            )
            result["subtotal"] = values
        items = result.get("items")
        if isinstance(items, list):
            for item in items:
                fields = item.get("fields") if isinstance(item, dict) else None
                if not isinstance(fields, dict):
                    continue
                for field in ITEM_MONETARY_FIELDS:
                    fields[field] = cls.canonical_amount(fields.get(field))
        return result

    @classmethod
    def _prediction_markers(cls, invoice: dict) -> list[tuple[int, str]]:
        """Collect markers from predicted body and item monetary fields."""
        values: list[str | None] = []
        subtotal = invoice.get("subtotal")
        if isinstance(subtotal, dict):
            values.extend(subtotal.get(field) for field in ("tax", "total"))
        items = invoice.get("items")
        if isinstance(items, list):
            for item in items:
                fields = item.get("fields") if isinstance(item, dict) else None
                if isinstance(fields, dict):
                    values.extend(fields.get(field) for field in ITEM_MONETARY_FIELDS)
        markers = [
            marker
            for value in values
            if value is not None
            for marker in (cls.currency_marker(value),)
            if marker is not None
        ]
        return markers

    @staticmethod
    def _strongest(markers: Iterable[tuple[int, str]]) -> str | None:
        """Prefer explicit ISO codes over ambiguous currency symbols."""
        items = list(markers)
        if not items:
            return None
        return max(items, key=lambda marker: marker[0])[1]

    @classmethod
    def _context_markers(
        cls,
        spans: Sequence[dict],
        context_words: Sequence[dict],
    ) -> list[tuple[int, str]]:
        """Read currency markers near subtotal spans on the same OCR row."""
        anchors = [
            span
            for span in spans
            if span.get("label") in MONETARY_FIELDS and span.get("bbox")
        ]
        if not anchors or not context_words:
            return []
        heights = [
            word["bbox"][3] - word["bbox"][1]
            for word in context_words
            if word.get("bbox") and word["bbox"][3] > word["bbox"][1]
        ]
        height = median(heights) if heights else 0.0
        if height <= 0:
            return []
        markers: list[tuple[int, str]] = []
        for anchor in anchors:
            box = anchor["bbox"]
            for word in context_words:
                if (
                    word.get("document_id") != anchor.get("document_id")
                    or word.get("page") != anchor.get("page")
                    or not word.get("bbox")
                ):
                    continue
                word_box = word["bbox"]
                if not cls._same_row(box, word_box, height):
                    continue
                gap = max(
                    box[0] - word_box[2],
                    word_box[0] - box[2],
                    0.0,
                )
                if gap > CONTEXT_HEIGHT_MULTIPLIER * height:
                    continue
                marker = cls.currency_marker(word.get("text"))
                if marker is not None:
                    markers.append(marker)
        return markers

    @staticmethod
    def _same_row(
        first: Sequence[float], second: Sequence[float], height: float
    ) -> bool:
        """Check that two normalized boxes share a text line."""
        first_center = (first[1] + first[3]) / 2
        second_center = (second[1] + second[3]) / 2
        return abs(first_center - second_center) <= 0.75 * height or min(
            first[3], second[3]
        ) > max(first[1], second[1])
