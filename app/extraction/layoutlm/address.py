"""Join nearby address spans without using reference annotations."""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

_STOP_CONTEXT_WORD = re.compile(
    r"^(?:bill|ship|sold|remit|mail|pay|send|phone|tel|telephone|fax|"
    r"email|e-mail|www\.|http|invoice|purchase|order|agency|advertiser|client|customer)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AddressReconstructor:
    """Group aligned address fragments on one document page.

    Attributes:
        gap_ratio: Shared gap override in median OCR word heights. None uses
            6 for client addresses and 3 for seller addresses. 0 disables
            grouping for both fields.
        max_height_ratio: Maximum block height in median OCR word heights.
    """

    gap_ratio: float | None = None
    max_height_ratio: float = 12.0

    def __post_init__(self) -> None:
        """Reject nonfinite or negative distance limits."""
        if self.gap_ratio is not None and (
            not math.isfinite(self.gap_ratio) or self.gap_ratio < 0
        ):
            raise ValueError("gap_ratio must be finite and at least zero")
        if not math.isfinite(self.max_height_ratio) or self.max_height_ratio <= 0:
            raise ValueError("max_height_ratio must be finite and greater than zero")

    @property
    def gap_ratios(self) -> dict[str, float]:
        """Return the active gap limit for each address field."""
        return {
            "invoice.client_address": 6.0 if self.gap_ratio is None else self.gap_ratio,
            "invoice.seller_address": 3.0 if self.gap_ratio is None else self.gap_ratio,
        }

    @staticmethod
    def _box(fragments: list[dict]) -> list[float]:
        """Return the enclosing box without changing the source boxes."""
        boxes = [fragment["bbox"] for fragment in fragments]
        return [
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        ]

    @staticmethod
    def _height(fragments: list[dict]) -> float:
        """Use word heights so multiline spans do not enlarge the gap limit."""
        boxes = [
            word["bbox"]
            for span in fragments
            for word in span.get("source_words", [span])
        ]
        heights = [box[3] - box[1] for box in boxes if box[3] > box[1]]
        return median(heights) if heights else 0.0

    def _distance(
        self, left: dict, right: dict, height: float, gap_ratio: float
    ) -> float:
        """Accept nearby fragments on the same line or in aligned lines."""
        a, b = left["bbox"], right["bbox"]
        dx = max(0, a[0] - b[2], b[0] - a[2])
        dy = max(0, a[1] - b[3], b[1] - a[3])
        same_line = self._same_line(left, right)
        overlap_x = min(a[2], b[2]) - max(a[0], b[0])
        aligned = overlap_x >= 0.5 * min(a[2] - a[0], b[2] - b[0])
        aligned = aligned or abs(a[0] - b[0]) <= 2 * height
        if not (same_line or aligned):
            return math.inf
        if same_line and dy == 0 and gap_ratio > 0:
            gap_ratio = max(gap_ratio, 4.0)
        distance = math.hypot(dx, dy) / height
        return distance if distance <= gap_ratio else math.inf

    @staticmethod
    def _same_line(left: dict, right: dict) -> bool:
        """Check whether the two boxes share a visual line."""
        a, b = left["bbox"], right["bbox"]
        overlap = min(a[3], b[3]) - max(a[1], b[1])
        return overlap >= 0.5 * min(a[3] - a[1], b[3] - b[1])

    @staticmethod
    def _blocks_vertical_merge(
        group: list[dict],
        span: dict,
        same_line: bool,
        context_words: list[dict],
    ) -> bool:
        """Keep new address blocks and contact details on separate lines."""
        if same_line:
            return False
        group_box = AddressReconstructor._box(group)
        span_box = span["bbox"]
        if span_box[1] >= group_box[3]:
            upper, lower = group_box[3], span_box[1]
        elif group_box[1] >= span_box[3]:
            upper, lower = span_box[3], group_box[1]
        else:
            upper = lower = 0
        left = min(group_box[0], span_box[0])
        right = max(group_box[2], span_box[2])
        height = AddressReconstructor._height([*group, span])
        if any(
            word.get("page", span["page"]) == span["page"]
            and upper < (word["bbox"][1] + word["bbox"][3]) / 2 < lower
            and min(right, word["bbox"][2]) >= max(left, word["bbox"][0])
            and abs(word["bbox"][0] - left) <= 2 * height
            and _STOP_CONTEXT_WORD.search(str(word.get("text", "")).strip())
            for word in context_words
            if upper < lower
        ):
            return True
        text = span["text"].strip().lower()
        if text.startswith(
            (
                "remit to",
                "bill to",
                "ship to",
                "sold to",
                "mail to",
                "pay to",
                "send payment to",
                "phone",
                "tel:",
                "tel ",
                "telephone",
                "fax",
                "email",
                "e-mail",
                "www.",
                "http",
            )
        ):
            return True
        group_words = [
            word for member in group for word in member.get("source_words", [member])
        ]
        span_words = list(span.get("source_words", [span]))
        group_lines = {
            " ".join(
                " ".join(str(word["text"]).split())
                for word in line
                if str(word.get("text", "")).strip()
            ).lower()
            for line in AddressReconstructor.group_lines(group_words)
            if any(str(word.get("text", "")).strip() for word in line)
        }
        span_lines = [
            " ".join(
                " ".join(str(word["text"]).split())
                for word in line
                if str(word.get("text", "")).strip()
            ).lower()
            for line in AddressReconstructor.group_lines(span_words)
            if any(str(word.get("text", "")).strip() for word in line)
        ]
        if span_lines and span_lines[0] in group_lines:
            return True
        if not re.match(r"^p\.?\s*o\.?\s*box\b", text):
            return False
        block = "\n".join(member["text"] for member in group)
        return bool(
            re.search(
                r"\b(?:\d{5}(?:-\d{4})?|p\.?\s*o\.?\s*box)\b", block, re.IGNORECASE
            )
        )

    @staticmethod
    def group_lines(words: Iterable[dict]) -> list[list[dict]]:
        """Group words into visual lines and sort each line left to right."""
        lines: list[list[dict]] = []
        for word in sorted(words, key=lambda w: (w["bbox"][1], w["bbox"][0])):
            if lines and AddressReconstructor._same_line(lines[-1][0], word):
                lines[-1].append(word)
            else:
                lines.append([word])
        return [sorted(line, key=lambda w: w["bbox"][0]) for line in lines]

    @staticmethod
    def _assemble(fragments: list[dict]) -> dict:
        """Build text in geometric reading order and retain unique source words."""
        if len(fragments) == 1:
            return fragments[0]
        words: dict[tuple, dict] = {}
        for span in fragments:
            for word in span.get("source_words", [span]):
                identity = word.get(
                    "word_index", word["start"] if "start" in word else None
                )
                key = (identity, tuple(word["bbox"]))
                words.setdefault(key, word)
        lines = AddressReconstructor.group_lines(words.values())
        text = "\n".join(" ".join(w["text"] for w in line) for line in lines)
        ordered_words = [word for line in lines for word in line]
        weights = [
            max(1, word.get("end", 1) - word.get("start", 0)) for word in ordered_words
        ]
        confidence = sum(
            w["confidence"] * weight
            for w, weight in zip(ordered_words, weights, strict=True)
        ) / sum(weights)
        return {
            **fragments[0],
            "text": text,
            "confidence": confidence,
            "bbox": AddressReconstructor._box(fragments),
            "start": min(span["start"] for span in fragments),
            "end": max(span["end"] for span in fragments),
            "source_words": ordered_words,
        }

    def reconstruct(
        self, entities: list[dict], context_words: list[dict] | None = None
    ) -> list[dict]:
        """Group only address spans; keep pages, roles, and documents separate.

        Input boxes must share one coordinate scale. Source word boxes provide
        the gap unit. Span heights are used when source words are unavailable.
        The height limit prevents long chains from joining distant page blocks.
        OCR context stops joins across contact lines and fresh headers. Names and
        other fields are not added to addresses.
        """
        if self.gap_ratio == 0:
            return list(entities)
        context_words = context_words or []
        partitions: dict[tuple, list[dict]] = {}
        result = []
        for span in entities:
            if span["label"] not in {
                "invoice.client_address",
                "invoice.seller_address",
            }:
                result.append(span)
                continue
            key = (span.get("document_id"), span["page"], span["label"])
            partitions.setdefault(key, []).append(span)
        for fragments in partitions.values():
            gap_ratio = self.gap_ratios[fragments[0]["label"]]
            groups: list[list[dict]] = []
            for span in sorted(
                fragments, key=lambda s: (s["bbox"][1], s["bbox"][0], s["start"])
            ):
                choices = []
                for index, group in enumerate(groups):
                    height = self._height([*group, span])
                    box = self._box([*group, span])
                    if height <= 0 or box[3] - box[1] > self.max_height_ratio * height:
                        continue
                    distance = min(
                        (
                            self._distance(member, span, height, gap_ratio)
                            for member in group
                            if not self._blocks_vertical_merge(
                                group,
                                span,
                                self._same_line(member, span),
                                context_words,
                            )
                        ),
                        default=math.inf,
                    )
                    if math.isfinite(distance):
                        choices.append((distance, index))
                if choices:
                    groups[min(choices)[1]].append(span)
                else:
                    groups.append([span])
            result.extend(self._assemble(group) for group in groups)
        return sorted(
            result, key=lambda s: (s.get("document_id", ""), s["page"], s["start"])
        )


@dataclass(frozen=True)
class AddressNameAssociator:
    """Add a nearby name to one address block of the same role and page.

    Attributes:
        gap_ratio: Maximum gap in OCR word heights. Zero disables association.
        ambiguity_margin: Required distance advantage over another candidate,
            in OCR word heights. Ambiguous pairs remain unchanged.
    """

    gap_ratio: float = 2.0
    ambiguity_margin: float = 0.5

    def __post_init__(self) -> None:
        """Reject nonfinite or negative distance limits."""
        for field in ("gap_ratio", "ambiguity_margin"):
            value = getattr(self, field)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and at least zero")

    def _distance(self, name: dict, address: dict) -> float:
        """Accept names directly above or to the left of an aligned address."""
        a, b = name["bbox"], address["bbox"]
        if any(box[2] <= box[0] or box[3] <= box[1] for box in (a, b)):
            return math.inf
        height = AddressReconstructor._height([name, address])
        if height <= 0:
            return math.inf
        overlap_x = min(a[2], b[2]) - max(a[0], b[0])
        aligned = abs(a[0] - b[0]) <= 2 * height
        aligned = aligned or overlap_x >= 0.5 * min(a[2] - a[0], b[2] - b[0])
        above = a[3] <= b[1] + 0.5 * height and aligned
        overlap_y = min(a[3], b[3]) - max(a[1], b[1])
        same_line = overlap_y >= 0.5 * min(a[3] - a[1], b[3] - b[1])
        before = same_line and a[0] < b[0] and a[2] <= b[0] + 0.5 * height
        if not (above or before):
            return math.inf
        box = AddressReconstructor._box([name, address])
        if box[3] - box[1] > 12 * height:
            return math.inf
        dx = max(0, a[0] - b[2], b[0] - a[2])
        dy = max(0, a[1] - b[3], b[1] - a[3])
        distance = math.hypot(dx, dy) / height
        return distance if distance <= self.gap_ratio else math.inf

    def _unambiguous(self, distances: list[float]) -> bool:
        """Require a clear nearest candidate instead of resolving close ties."""
        ordered = sorted(distances)
        return len(ordered) == 1 or ordered[1] - ordered[0] > self.ambiguity_margin

    def associate(self, entities: list[dict]) -> list[dict]:
        """Keep name predictions and extend only mutually nearest address blocks.

        Each name can extend one address, and each address can receive one name.
        Only predictions are read. Original entities are not changed. Added text
        uses geometric reading order, with duplicate source words removed.
        """
        result = list(entities)
        if self.gap_ratio == 0:
            return result
        pairs = []
        for name_index, name in enumerate(entities):
            if name["label"] not in {"invoice.client_name", "invoice.seller_name"}:
                continue
            for address_index, address in enumerate(entities):
                if (
                    address["label"] != name["label"].replace("_name", "_address")
                    or address.get("document_id") != name.get("document_id")
                    or address["page"] != name["page"]
                ):
                    continue
                distance = self._distance(name, address)
                if math.isfinite(distance):
                    pairs.append((distance, name_index, address_index))
        for distance, name_index, address_index in sorted(pairs):
            name_pairs = [pair for pair in pairs if pair[1] == name_index]
            address_pairs = [pair for pair in pairs if pair[2] == address_index]
            if (
                distance != min(pair[0] for pair in name_pairs)
                or distance != min(pair[0] for pair in address_pairs)
                or not self._unambiguous([pair[0] for pair in name_pairs])
                or not self._unambiguous([pair[0] for pair in address_pairs])
            ):
                continue
            name, address = entities[name_index], entities[address_index]
            combined = AddressReconstructor._assemble([address, name])
            combined["associated_name"] = name
            result[address_index] = combined
        return result
