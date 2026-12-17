"""Locate line-item tables and group predicted cells by page geometry."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from statistics import median

PUBLIC_CELLS = {
    "items.description": "description",
    "items.quantity": "quantity",
    "items.unit_price": "unit_price",
    "items.total_price": "total_price",
}
NUMERIC_CELLS = frozenset(PUBLIC_CELLS) - {"items.description"}


def _overlap(first: list[float], second: list[float]) -> float:
    """Return vertical overlap in the coordinate system of the input boxes."""
    return max(0.0, min(first[3], second[3]) - max(first[1], second[1]))


@dataclass
class TableRegionDetector:
    """Find table bounds from predicted header, footer, and cell spans."""

    min_confidence: float = 0.30

    def detect(self, cells: list[dict], auxiliary: list[dict]) -> list[dict]:
        """Return one bounded table region for each page with predicted cells."""
        regions = []
        pages = sorted(
            {span["page"] for span in cells}
            | {
                span["page"]
                for span in auxiliary
                if span["entity"].startswith("ITEM_HEADER_")
            }
        )
        for page in pages:
            page_cells = [
                span
                for span in cells
                if span["page"] == page
                and span.get("confidence", 1.0) >= self.min_confidence
            ]
            headers = [
                span
                for span in auxiliary
                if span["page"] == page and span["entity"].startswith("ITEM_HEADER_")
            ]
            if not page_cells and not headers:
                continue
            if headers:
                header_height = median(
                    max(1.0, span["bbox"][3] - span["bbox"][1]) for span in headers
                )
                primary = max(
                    headers,
                    key=lambda anchor: sum(
                        abs(
                            (span["bbox"][1] + span["bbox"][3]) / 2
                            - (anchor["bbox"][1] + anchor["bbox"][3]) / 2
                        )
                        <= header_height
                        for span in headers
                    ),
                )
                center = (primary["bbox"][1] + primary["bbox"][3]) / 2
                bands = []
                for anchor in sorted(headers, key=lambda span: span["bbox"][1]):
                    matching = next(
                        (
                            band
                            for band in bands
                            if abs(anchor["bbox"][1] - band[0]["bbox"][1])
                            <= header_height
                        ),
                        None,
                    )
                    if matching is None:
                        bands.append([anchor])
                    else:
                        matching.append(anchor)
                active_bands = (
                    bands
                    if len(bands) > 1
                    and any(
                        bands[0][0]["bbox"][1]
                        < cell["bbox"][1]
                        < bands[1][0]["bbox"][1]
                        for cell in page_cells
                    )
                    else []
                )
                if not active_bands:
                    active_bands = [
                        [
                            span
                            for span in headers
                            if abs((span["bbox"][1] + span["bbox"][3]) / 2 - center)
                            <= header_height
                        ]
                    ]
            else:
                active_bands = [[]]
            footers = [
                span
                for span in auxiliary
                if span["page"] == page
                and span["entity"].startswith("TABLE_FOOTER_")
                and span.get("confidence", 1.0) >= 0.55
            ]
            for index, band in enumerate(active_bands):
                header_y = (
                    min(span["bbox"][1] for span in band)
                    if band
                    else min(span["bbox"][1] for span in page_cells)
                )
                next_y = (
                    min(span["bbox"][1] for span in active_bands[index + 1])
                    if index + 1 < len(active_bands)
                    else float("inf")
                )
                local_cells = [
                    span for span in page_cells if header_y <= span["bbox"][1] < next_y
                ]
                first_cell = min(
                    (span["bbox"][1] for span in local_cells),
                    default=max((span["bbox"][3] for span in band), default=header_y),
                )
                footer_y = min(
                    (
                        span["bbox"][1]
                        for span in footers
                        if first_cell < span["bbox"][1] < next_y
                    ),
                    default=max(span["bbox"][3] for span in local_cells + band),
                )
                retained = [
                    span for span in local_cells if span.get("confidence", 1.0) >= 0.50
                ]
                if retained:
                    footer_y = max(footer_y, max(span["bbox"][3] for span in retained))
                columns = {
                    span["entity"].removeprefix("ITEM_HEADER_").lower(): span["bbox"][
                        ::2
                    ]
                    for span in band
                }
                regions.append(
                    {
                        "page": page,
                        "bbox": [
                            min(span["bbox"][0] for span in local_cells + band),
                            header_y,
                            max(span["bbox"][2] for span in local_cells + band),
                            footer_y,
                        ],
                        "header_y": header_y,
                        "footer_y": footer_y,
                        "columns": columns,
                    }
                )
        return regions


@dataclass
class LineItemRowClusterer:
    """Attach predicted numeric and description cells to horizontal row bands."""

    @staticmethod
    def _numeric_score(span: dict, region: dict, auxiliary: list[dict]) -> float:
        """Lower a gross cell score when net evidence covers its column."""
        box = span["bbox"]
        center = (box[0] + box[2]) / 2
        columns = region["columns"]
        net_column = any(
            interval[0] <= center <= interval[1]
            for name, interval in columns.items()
            if name.endswith("_net")
        )
        net_marginal = max(
            (
                anchor.get("confidence", 0.0)
                for anchor in auxiliary
                if anchor["page"] == span["page"]
                and anchor["entity"] in {"ITEM_UNIT_PRICE_NET", "ITEM_AMOUNT_NET"}
                and anchor["bbox"][0] <= center <= anchor["bbox"][2]
                and _overlap(box, anchor["bbox"]) > 0
            ),
            default=0.0,
        )
        return span.get("confidence", 0.0) - 0.3 * net_marginal - 0.3 * net_column

    def cluster(
        self,
        cells: list[dict],
        regions: list[dict],
        auxiliary: list[dict] | None = None,
    ) -> list[dict]:
        """Return page rows assembled from cells inside predicted table bounds."""
        rows = []
        auxiliary = auxiliary or []
        for region in regions:
            page = region["page"]
            candidates = [
                span
                for span in cells
                if span["page"] == page
                and span["label"] in PUBLIC_CELLS
                and region["header_y"] <= span["bbox"][1]
                and span["bbox"][3] <= region["footer_y"]
            ]
            heights = [
                max(1.0, span["bbox"][3] - span["bbox"][1])
                for span in candidates
                if span["label"] in NUMERIC_CELLS
            ]
            if not heights:
                heights = [
                    max(1.0, word["bbox"][3] - word["bbox"][1])
                    for span in candidates
                    for word in span.get("source_words", [])
                ]
            word_height = median(heights) if heights else 1.0
            numeric = sorted(
                (span for span in candidates if span["label"] in NUMERIC_CELLS),
                key=lambda span: (span["bbox"][1], span["bbox"][0]),
            )
            bands: list[list[dict]] = []
            for span in numeric:
                center = (span["bbox"][1] + span["bbox"][3]) / 2
                matching = None
                for band in bands:
                    nearest = min(
                        band,
                        key=lambda cell: abs(
                            (cell["bbox"][0] + cell["bbox"][2])
                            - (span["bbox"][0] + span["bbox"][2])
                        ),
                    )
                    overlap = _overlap(span["bbox"], nearest["bbox"])
                    min_height = min(
                        span["bbox"][3] - span["bbox"][1],
                        nearest["bbox"][3] - nearest["bbox"][1],
                    )
                    if any(cell["label"] == span["label"] for cell in band):
                        if overlap < 0.60 * min_height:
                            continue
                    if (
                        overlap >= 0.35 * min_height
                        or abs(center - (nearest["bbox"][1] + nearest["bbox"][3]) / 2)
                        <= 0.85 * word_height
                    ):
                        matching = band
                        break
                if matching is None:
                    bands.append([span])
                else:
                    matching.append(span)
            bands.sort(key=lambda band: min(cell["bbox"][1] for cell in band))
            merged: list[list[dict]] = []
            for band in bands:
                if merged:
                    previous = merged[-1]
                    prior_labels = {cell["label"] for cell in previous}
                    labels = {cell["label"] for cell in band}
                    gap = min(cell["bbox"][1] for cell in band) - max(
                        cell["bbox"][3] for cell in previous
                    )
                    if prior_labels.isdisjoint(labels) and gap <= 1.8 * word_height:
                        previous.extend(band)
                        continue
                merged.append(band)
            bands = merged
            descriptions = sorted(
                (span for span in candidates if span["label"] == "items.description"),
                key=lambda span: (span["bbox"][1], span["bbox"][0]),
            )
            anchors = tuple(bands)
            anchor_y = [
                median((cell["bbox"][1] + cell["bbox"][3]) / 2 for cell in band)
                for band in anchors
            ]
            fragments: list[dict] = []
            for span in descriptions:
                words = sorted(
                    span.get("source_words", []),
                    key=lambda word: (word["bbox"][1], word["bbox"][0]),
                )
                if len(words) < 2:
                    fragments.append(span)
                    continue
                lines: list[list[dict]] = []
                for word in words:
                    if (
                        not lines
                        or _overlap(lines[-1][-1]["bbox"], word["bbox"])
                        < 0.4 * word_height
                    ):
                        lines.append([word])
                    else:
                        lines[-1].append(word)
                if len(lines) == 1:
                    fragments.append(span)
                    continue
                for line in lines:
                    fragments.append(
                        {
                            **span,
                            "text": " ".join(word["text"] for word in line),
                            "bbox": [
                                min(word["bbox"][0] for word in line),
                                min(word["bbox"][1] for word in line),
                                max(word["bbox"][2] for word in line),
                                max(word["bbox"][3] for word in line),
                            ],
                            "source_words": line,
                        }
                    )
            unattached = []
            for span in fragments:
                center = (span["bbox"][1] + span["bbox"][3]) / 2
                nearest = min(
                    range(len(anchors)),
                    key=lambda index: abs(center - anchor_y[index]),
                    default=None,
                )
                if nearest is None or abs(center - anchor_y[nearest]) > 5 * word_height:
                    unattached.append(span)
                    continue
                anchor_left = min(cell["bbox"][0] for cell in anchors[nearest])
                if span["bbox"][0] > anchor_left + 2 * word_height:
                    unattached.append(span)
                    continue
                lower = (
                    (anchor_y[nearest - 1] + anchor_y[nearest]) / 2
                    if nearest
                    else float("-inf")
                )
                upper = (
                    (anchor_y[nearest] + anchor_y[nearest + 1]) / 2
                    if nearest + 1 < len(anchors)
                    else float("inf")
                )
                if lower <= center < upper:
                    bands[nearest].append(span)
                else:
                    unattached.append(span)
            description_bands: list[list[dict]] = []
            for span in sorted(unattached, key=lambda item: item["bbox"][1]):
                center = (span["bbox"][1] + span["bbox"][3]) / 2
                if (
                    anchor_y
                    and min(abs(center - value) for value in anchor_y)
                    <= 2.2 * word_height
                ):
                    continue
                if (
                    description_bands
                    and span["bbox"][1]
                    - max(item["bbox"][3] for item in description_bands[-1])
                    <= 1.5 * word_height
                ):
                    description_bands[-1].append(span)
                else:
                    description_bands.append([span])
            bands.extend(description_bands)
            page_columns = {
                label: median(
                    (span["bbox"][0] + span["bbox"][2]) / 2
                    for span in candidates
                    if span["label"] == label
                )
                for label in ("items.unit_price", "items.total_price")
                if sum(span["label"] == label for span in candidates) >= 2
            }
            for band in bands:
                prices = {
                    span["label"]: span
                    for span in band
                    if span["label"] in {"items.unit_price", "items.total_price"}
                }
                if len(prices) == 2:
                    unit = prices["items.unit_price"]
                    total = prices["items.total_price"]
                    columns = region["columns"]
                    unit_column = columns.get("unit_price_gross")
                    total_column = columns.get("amount_gross")
                    unit_x = (unit["bbox"][0] + unit["bbox"][2]) / 2
                    total_x = (total["bbox"][0] + total["bbox"][2]) / 2
                    swapped = bool(
                        unit_column
                        and total_column
                        and total_column[0] <= unit_x <= total_column[1]
                        and unit_column[0] <= total_x <= unit_column[1]
                    )
                    if len(page_columns) == 2:
                        unit_center = page_columns["items.unit_price"]
                        total_center = page_columns["items.total_price"]
                        current_distance = abs(unit_x - unit_center) + abs(
                            total_x - total_center
                        )
                        swapped_distance = abs(unit_x - total_center) + abs(
                            total_x - unit_center
                        )
                        if swapped_distance < current_distance:
                            swapped = True
                    quantity = next(
                        (span for span in band if span["label"] == "items.quantity"),
                        None,
                    )
                    if quantity is not None:
                        try:
                            count = Decimal(quantity["text"])
                            unit_value = Decimal(unit["text"])
                            total_value = Decimal(total["text"])
                            if (
                                count * total_value == unit_value
                                and count * unit_value != total_value
                            ):
                                swapped = True
                        except InvalidOperation:
                            pass
                    if swapped:
                        unit["label"], total["label"] = total["label"], unit["label"]
                fields = {}
                for label, key in PUBLIC_CELLS.items():
                    selected = [span for span in band if span["label"] == label]
                    if selected:
                        if key == "description":
                            fields[key] = " ".join(
                                span["text"]
                                for span in sorted(
                                    selected,
                                    key=lambda part: (part["bbox"][1], part["bbox"][0]),
                                )
                            )
                        else:
                            fields[key] = max(
                                selected,
                                key=lambda span: self._numeric_score(
                                    span, region, auxiliary
                                ),
                            )["text"]
                rows.append(
                    {
                        "page": page,
                        "bbox": [
                            min(cell["bbox"][0] for cell in band),
                            min(cell["bbox"][1] for cell in band),
                            max(cell["bbox"][2] for cell in band),
                            max(cell["bbox"][3] for cell in band),
                        ],
                        "fields": fields,
                    }
                )
        return rows
