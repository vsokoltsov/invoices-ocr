"""Locate line-item tables and group predicted cells by page geometry."""

from dataclasses import dataclass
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
                headers = [
                    span
                    for span in headers
                    if abs((span["bbox"][1] + span["bbox"][3]) / 2 - center)
                    <= header_height
                ]
            footers = [
                span
                for span in auxiliary
                if span["page"] == page and span["entity"].startswith("TABLE_FOOTER_")
            ]
            first_cell = (
                min(span["bbox"][1] for span in page_cells)
                if page_cells
                else max(span["bbox"][3] for span in headers)
            )
            header_y = min((span["bbox"][1] for span in headers), default=first_cell)
            footer_y = min(
                (span["bbox"][1] for span in footers if span["bbox"][1] > first_cell),
                default=max(span["bbox"][3] for span in page_cells + headers),
            )
            columns = {
                span["entity"].removeprefix("ITEM_HEADER_").lower(): span["bbox"][::2]
                for span in headers
            }
            regions.append(
                {
                    "page": page,
                    "bbox": [
                        min(span["bbox"][0] for span in page_cells + headers),
                        header_y,
                        max(span["bbox"][2] for span in page_cells + headers),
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
                max(1.0, span["bbox"][3] - span["bbox"][1]) for span in candidates
            ]
            word_height = median(heights) if heights else 1.0
            numeric = sorted(
                (span for span in candidates if span["label"] in NUMERIC_CELLS),
                key=lambda span: (span["bbox"][1], span["bbox"][0]),
            )
            bands: list[list[dict]] = []
            for span in numeric:
                center = (span["bbox"][1] + span["bbox"][3]) / 2
                matching = next(
                    (
                        band
                        for band in bands
                        if _overlap(span["bbox"], band[0]["bbox"])
                        >= 0.4
                        * min(
                            span["bbox"][3] - span["bbox"][1],
                            band[0]["bbox"][3] - band[0]["bbox"][1],
                        )
                        or abs(center - (band[0]["bbox"][1] + band[0]["bbox"][3]) / 2)
                        <= 0.75 * word_height
                    ),
                    None,
                )
                if matching is None:
                    bands.append([span])
                else:
                    matching.append(span)
            descriptions = sorted(
                (span for span in candidates if span["label"] == "items.description"),
                key=lambda span: (span["bbox"][1], span["bbox"][0]),
            )
            for span in descriptions:
                matching = min(
                    bands,
                    key=lambda band: abs(
                        span["bbox"][1] - min(cell["bbox"][1] for cell in band)
                    ),
                    default=None,
                )
                if (
                    matching is None
                    or abs(span["bbox"][1] - min(cell["bbox"][1] for cell in matching))
                    > 2 * word_height
                ):
                    bands.append([span])
                else:
                    matching.append(span)
            for band in bands:
                fields = {}
                for label, key in PUBLIC_CELLS.items():
                    selected = [span for span in band if span["label"] == label]
                    if selected:
                        if key == "description":
                            fields[key] = " ".join(span["text"] for span in selected)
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
