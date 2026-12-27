"""Atomic slot serialization and zero-regex parsing for mT5 invoice targets."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.extraction.enums import FIELD_TO_ENTITY


@dataclass(frozen=True, slots=True)
class ParsedMT5Prediction:
    """Store parsed field values and structural validation outcome."""

    schema_valid: bool
    values: dict[str, str | None]
    nested: dict[str, dict[str, str | None]]
    failure_reason: str | None = None


class MT5TargetCodec:
    """Serialize and parse the nine invoice body fields with atomic slot tags."""

    FIELDS: tuple[str, ...] = tuple(FIELD_TO_ENTITY)
    NULL_TOKEN = "<null>"
    NEWLINE_TOKEN = "<nl>"
    RECORD_END_TOKEN = "</record>"
    LINE_TOKEN = "<line>"

    @classmethod
    def field_token(cls, field: str) -> str:
        """Return the atomic target tag for one field path."""
        return f"<f:{field}>"

    @classmethod
    def special_tokens(cls) -> list[str]:
        """Return all special encoder and decoder tokens registered by mT5."""
        tokens = [
            *(cls.field_token(field) for field in cls.FIELDS),
            cls.NULL_TOKEN,
            cls.NEWLINE_TOKEN,
            cls.RECORD_END_TOKEN,
            cls.LINE_TOKEN,
            *(f"<page:{index}>" for index in range(16)),
            *(f"<x:{index:02d}>" for index in range(100)),
            *(f"<y:{index:02d}>" for index in range(100)),
        ]
        return tokens

    @staticmethod
    def _annotation_value(reference_json: Mapping[str, Any], field: str) -> Any:
        """Read a field annotation from the nested invoice JSON."""
        current: Any = reference_json
        for part in field.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return current

    @classmethod
    def encode(cls, reference_json: Mapping[str, Any] | str) -> str:
        """Encode a reference invoice into the canonical atomic slot string.

        Args:
            reference_json: Reference invoice mapping or JSON string.

        Returns:
            One deterministic target string with all nine field tags.
        """
        if isinstance(reference_json, str):
            import json

            reference_json = json.loads(reference_json)
        parts: list[str] = []
        for field in cls.FIELDS:
            annotation = cls._annotation_value(reference_json, field)
            value = annotation.get("value") if isinstance(annotation, Mapping) else None
            parts.append(cls.field_token(field))
            if value is None:
                parts.append(cls.NULL_TOKEN)
            else:
                parts.append(str(value).replace("\n", cls.NEWLINE_TOKEN))
        parts.append(cls.RECORD_END_TOKEN)
        return "".join(parts)

    @classmethod
    def parse(cls, text: str) -> ParsedMT5Prediction:
        """Parse generated text without regular-expression repair.

        Args:
            text: Generated target text.

        Returns:
            Parsed prediction with honest schema validity and failure reason.
        """
        cleaned = text.strip()
        if not cleaned.endswith(cls.RECORD_END_TOKEN):
            return cls._invalid("missing_record_end")
        body = cleaned[: -len(cls.RECORD_END_TOKEN)]
        if cls.RECORD_END_TOKEN in body:
            return cls._invalid("extra_content_after_record_end")
        values: dict[str, str | None] = {}
        position = 0
        for index, field in enumerate(cls.FIELDS):
            tag = cls.field_token(field)
            if not body.startswith(tag, position):
                # Distinguish a duplicate or out-of-order tag for clear diagnostics.
                if body.find(tag, position) >= 0:
                    return cls._invalid(f"out_of_order_field_tag:{field}")
                return cls._invalid(f"missing_field_tag:{field}")
            position += len(tag)
            next_tag = (
                cls.field_token(cls.FIELDS[index + 1])
                if index + 1 < len(cls.FIELDS)
                else None
            )
            if next_tag is None:
                end = len(body)
            else:
                end = body.find(next_tag, position)
                if end < 0:
                    # The current value may contain an earlier field tag.
                    return cls._invalid(f"missing_field_tag:{cls.FIELDS[index + 1]}")
            raw = body[position:end]
            if "<f:" in raw:
                return cls._invalid(f"duplicate_or_out_of_order_field_tag:{field}")
            raw = raw.strip()
            if raw == cls.NULL_TOKEN:
                values[field] = None
            elif raw == "":
                return cls._invalid(f"missing_field_value:{field}")
            else:
                values[field] = "\n".join(
                    part.strip() for part in raw.split(cls.NEWLINE_TOKEN)
                )
            position = end
        nested: dict[str, dict[str, str | None]] = {}
        for field, value in values.items():
            group, key = field.split(".", 1)
            nested.setdefault(group, {})[key] = value
        return ParsedMT5Prediction(True, values, nested, None)

    @classmethod
    def _invalid(cls, reason: str) -> ParsedMT5Prediction:
        """Return an invalid prediction with empty values."""
        return ParsedMT5Prediction(False, {}, {}, reason)
