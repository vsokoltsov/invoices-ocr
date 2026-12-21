"""Locate line-item tables and group predicted cells by page geometry."""

from copy import deepcopy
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
DISTRACTOR_ENTITIES = frozenset(
    {"ITEM_UNIT_PRICE_NET", "ITEM_AMOUNT_NET", "ITEM_TAX", "ITEM_TAX_RATE"}
)
AUXILIARY_CONFIDENCE_CUTOFF = 0.30


def _overlap(first: list[float], second: list[float]) -> float:
    """Return vertical overlap in the coordinate system of the input boxes."""
    return max(0.0, min(first[3], second[3]) - max(first[1], second[1]))


@dataclass(frozen=True)
class _TableMembership:
    """Keep the original cell identities and header band of a detected table."""

    cell_ids: frozenset[int]
    headers: list[dict]


@dataclass
class TableRegionDetector:
    """Find table bounds from predicted header, footer, and cell spans."""

    min_confidence: float = 0.30

    def detect(
        self,
        cells: list[dict],
        auxiliary: list[dict],
        *,
        membership_by_region: dict[tuple[int, float], _TableMembership] | None = None,
    ) -> list[dict]:
        """Return table regions and optionally retain their exact membership."""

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
                if membership_by_region is not None:
                    membership_by_region[page, header_y] = _TableMembership(
                        frozenset(id(cell) for cell in local_cells), band
                    )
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

    min_numeric_score: float = 0.25
    omit_net_unit_price: bool = False
    omit_net_amount: bool = False
    use_description_geometry: bool = False
    include_provenance: bool = False
    preserve_single_anchor_descriptions: bool = True
    single_anchor_margin: float = 0.6
    omit_confirmed_net_amount: bool = False

    def _consistent_net_column(
        self, span: dict, region: dict, candidates: list[dict]
    ) -> bool:
        """Permit omission only with a net header and two distinct aligned rows."""
        label = span["label"]
        enabled = {
            "items.unit_price": self.omit_net_unit_price,
            "items.total_price": self.omit_net_amount,
        }
        if not enabled.get(label, False):
            return False
        name = "unit_price" if label == "items.unit_price" else "amount"
        columns = region["columns"]
        interval = columns.get(f"{name}_net")
        if interval is None or f"{name}_gross" in columns:
            return False
        center = (span["bbox"][0] + span["bbox"][2]) / 2
        if not interval[0] <= center <= interval[1]:
            return False
        aligned = [
            cell
            for cell in candidates
            if cell["label"] == label
            and interval[0] <= (cell["bbox"][0] + cell["bbox"][2]) / 2 <= interval[1]
        ]
        return any(
            _overlap(first["bbox"], second["bbox"]) == 0
            for first in aligned
            for second in aligned
            if first is not second
        )

    @staticmethod
    def _overlapping_evidence(
        span: dict,
        auxiliary: list[dict],
        entities: frozenset[str],
        min_confidence: float | None = None,
    ) -> dict | None:
        """Return the strongest word over the cell center and on the same line."""
        box = span["bbox"]
        center = (box[0] + box[2]) / 2
        return (
            max(
                (
                    anchor
                    for anchor in auxiliary
                    if anchor["entity"] in entities
                    and anchor["page"] == span["page"]
                    and (
                        min_confidence is None
                        or anchor.get("confidence", 0.0) >= min_confidence
                    )
                    and anchor["bbox"][0] <= center <= anchor["bbox"][2]
                    and _overlap(box, anchor["bbox"]) > 0
                ),
                key=lambda anchor: anchor.get("confidence", 0.0),
                default={},
            )
            or None
        )

    @staticmethod
    def _distractor_marginal(span: dict, auxiliary: list[dict]) -> float:
        """Return the strongest overlapping net or tax word confidence."""
        evidence = LineItemRowClusterer._overlapping_evidence(
            span, auxiliary, DISTRACTOR_ENTITIES
        )
        return evidence.get("confidence", 0.0) if evidence else 0.0

    @staticmethod
    def _aligned_net_header(span: dict, headers: list[dict]) -> dict | None:
        """Find a net header interval above the cell in this table's header band."""
        name = "amount" if span["label"] == "items.total_price" else "unit_price"
        center = (span["bbox"][0] + span["bbox"][2]) / 2
        return next(
            (
                anchor
                for anchor in headers
                if anchor["entity"] == f"ITEM_HEADER_{name.upper()}_NET"
                and anchor.get("confidence", 1.0) >= AUXILIARY_CONFIDENCE_CUTOFF
                and anchor["bbox"][0] <= center <= anchor["bbox"][2]
                and anchor["bbox"][3] <= span["bbox"][1]
            ),
            None,
        )

    @staticmethod
    def _has_net_footer_pair(document_footers: list[dict]) -> bool:
        """Check for net and tax footer evidence anywhere in a document."""
        return {"TABLE_FOOTER_NET", "TABLE_FOOTER_TAX"} <= {
            span["entity"]
            for span in document_footers
            if span.get("confidence", 0.0) >= 0.55
        }

    @staticmethod
    def _has_gross_header(membership: _TableMembership | None) -> bool:
        """Check whether the table header band identifies a gross price column."""
        return any(
            header["entity"]
            in {"ITEM_HEADER_AMOUNT_GROSS", "ITEM_HEADER_UNIT_PRICE_GROSS"}
            and header.get("confidence", 0.0) >= 0.70
            for header in (membership.headers if membership is not None else ())
        )

    @staticmethod
    def _numeric_score(
        span: dict,
        region: dict,
        auxiliary: list[dict],
        net_footer_context: bool = False,
    ) -> float:
        """Lower a gross cell score when net or tax evidence covers its column."""
        if span["label"] not in {"items.unit_price", "items.total_price"}:
            return span.get("confidence", 1.0)
        box = span["bbox"]
        center = (box[0] + box[2]) / 2
        columns = region["columns"]
        net_or_tax_column = any(
            interval[0] <= center <= interval[1]
            and (name.endswith("_net") or name.startswith("tax"))
            and not any(
                gross_interval[0] <= center <= gross_interval[1]
                for gross_name, gross_interval in columns.items()
                if gross_name.endswith("_gross")
            )
            for name, interval in columns.items()
        )
        net_overlap = net_footer_context and any(
            anchor["entity"] in {"ITEM_AMOUNT_NET", "ITEM_UNIT_PRICE_NET"}
            and anchor["page"] == span["page"]
            and anchor.get("confidence", 0.0) >= 0.35
            and min(box[2], anchor["bbox"][2]) > max(box[0], anchor["bbox"][0])
            and _overlap(box, anchor["bbox"]) > 0
            for anchor in auxiliary
        )
        return (
            span.get("confidence", 1.0)
            - 0.20 * net_overlap
            - 0.45 * LineItemRowClusterer._distractor_marginal(span, auxiliary)
            - 0.35 * net_or_tax_column
        )

    def _select_numeric(
        self,
        selected: list[dict],
        region: dict,
        membership: _TableMembership | None,
        candidates: list[dict],
        auxiliary: list[dict],
        cells: list[dict],
        decisions: list[dict],
        net_footer_context: bool,
    ) -> dict | None:
        """Apply numeric filters and record the stable maximum's source index."""
        best = None
        best_score = float("-inf")
        records = []
        for span in selected:
            score = self._numeric_score(span, region, auxiliary, net_footer_context)
            confidence = span.get("confidence", 1.0)
            price = span["label"] in {"items.unit_price", "items.total_price"}
            evidence = (
                self._overlapping_evidence(span, auxiliary, DISTRACTOR_ENTITIES)
                if price or self.include_provenance
                else None
            )
            joint_trial = (
                self.omit_confirmed_net_amount and span["label"] == "items.total_price"
            )
            source_index = span["_source_index"]
            aligned_net_header = (
                self._aligned_net_header(span, membership.headers)
                if price
                and (self.include_provenance or joint_trial)
                and membership is not None
                and id(cells[source_index]) in membership.cell_ids
                else None
            )
            net_amount_evidence = (
                self._overlapping_evidence(
                    span,
                    auxiliary,
                    frozenset({"ITEM_AMOUNT_NET"}),
                    AUXILIARY_CONFIDENCE_CUTOFF,
                )
                if aligned_net_header and span["label"] == "items.total_price"
                else None
            )
            reason = None
            disposition = "competing"
            confirmed_net_amount = (
                net_amount_evidence is not None
                and "amount_gross" not in region["columns"]
            )
            if joint_trial and confirmed_net_amount:
                reason, disposition = "confirmed_net_amount", "omitted"
            elif price and self._consistent_net_column(span, region, candidates):
                reason, disposition = "consistent_net_column", "omitted"
            elif price:
                if not score >= self.min_numeric_score:
                    reason, disposition = "low_score", "invalid"
                elif (
                    not (evidence.get("confidence", 0.0) if evidence else 0.0)
                    < confidence
                ):
                    reason, disposition = "net_or_tax_overlap", "invalid"
            if reason is None and (best is None or score > best_score):
                best, best_score = span, score
            if self.include_provenance:
                records.append(
                    {
                        "page": span["page"],
                        "source_index": source_index,
                        "original_label": cells[source_index]["label"],
                        "final_label": span["label"],
                        "bbox": list(span["bbox"]),
                        "text": span["text"],
                        "confidence": confidence,
                        "score": score,
                        "overlapping_net_or_tax": deepcopy(evidence),
                        "aligned_net_header": aligned_net_header is not None,
                        "net_header": deepcopy(aligned_net_header),
                        "overlapping_net_amount": deepcopy(net_amount_evidence),
                        "confirmed_net_amount": confirmed_net_amount,
                        "header_intervals": deepcopy(region["columns"]),
                        "disposition": disposition,
                        "reason": reason,
                    }
                )
        winner = best["_source_index"] if best is not None else None
        for record in records:
            record["winning_index"] = winner
            if record["source_index"] == winner:
                record["disposition"] = "winner"
        decisions.extend(records)
        return best

    def cluster(
        self,
        cells: list[dict],
        regions: list[dict],
        auxiliary: list[dict] | None = None,
        *,
        numeric_trace: list[dict] | None = None,
        document_footers: list[dict] | None = None,
    ) -> list[dict]:
        """Return page rows assembled from cells inside predicted table bounds.

        With provenance enabled, append every band to numeric_trace if supplied.
        A band without an emitted row has a null row index.
        """
        rows = []
        auxiliary = auxiliary or []
        footer_pair = self._has_net_footer_pair(document_footers or [])
        membership_by_region: dict[tuple[int, float], _TableMembership] = {}
        if self.include_provenance or self.omit_confirmed_net_amount or footer_pair:
            TableRegionDetector().detect(
                cells, auxiliary, membership_by_region=membership_by_region
            )
        for region in regions:
            page = region["page"]
            membership = membership_by_region.get((page, region["header_y"]))
            net_footer_context = footer_pair and not self._has_gross_header(membership)
            candidates: list[dict] = [
                {**span, "_source_index": source_index}
                for source_index, span in enumerate(cells)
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
                center = span.get(
                    "_anchor_center_y", (span["bbox"][1] + span["bbox"][3]) / 2
                )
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
            prelim_anchor_y = [
                median((cell["bbox"][1] + cell["bbox"][3]) / 2 for cell in band)
                for band in bands
            ]
            descriptions = sorted(
                (span for span in candidates if span["label"] == "items.description"),
                key=lambda span: (span["bbox"][1], span["bbox"][0]),
            )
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
                overlapping_anchors = sum(
                    span["bbox"][1] - self.single_anchor_margin * word_height
                    <= center
                    <= span["bbox"][3] + self.single_anchor_margin * word_height
                    for center in prelim_anchor_y
                )
                if (
                    self.preserve_single_anchor_descriptions
                    and overlapping_anchors <= 1
                ):
                    fragments.append(
                        {
                            **span,
                            "_anchor_center_y": (
                                min(word["bbox"][1] for word in lines[0])
                                + max(word["bbox"][3] for word in lines[0])
                            )
                            / 2,
                            "_fragment_index": len(fragments),
                        }
                    )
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
                            "_fragment_index": len(fragments),
                        }
                    )
            merged: list[list[dict]] = []
            for band in bands:
                if merged:
                    previous = merged[-1]
                    prior_labels = {cell["label"] for cell in previous}
                    labels = {cell["label"] for cell in band}
                    gap = min(cell["bbox"][1] for cell in band) - max(
                        cell["bbox"][3] for cell in previous
                    )
                    centers = [
                        median(
                            (cell["bbox"][1] + cell["bbox"][3]) / 2 for cell in group
                        )
                        for group in (previous, band)
                    ]
                    aligned = [
                        [
                            fragment
                            for fragment in fragments
                            if abs(
                                fragment.get(
                                    "_anchor_center_y",
                                    (fragment["bbox"][1] + fragment["bbox"][3]) / 2,
                                )
                                - center
                            )
                            <= 0.9 * word_height
                        ]
                        for center in centers
                    ]
                    distinct_descriptions = any(
                        first is not second
                        for first in aligned[0]
                        for second in aligned[1]
                    )
                    if (
                        prior_labels.isdisjoint(labels)
                        and gap <= 1.2 * word_height
                        and not distinct_descriptions
                    ):
                        previous.extend(band)
                        continue
                merged.append(band)
            bands = merged
            anchors = tuple(bands)
            anchor_y = [
                median((cell["bbox"][1] + cell["bbox"][3]) / 2 for cell in band)
                for band in anchors
            ]
            unattached = []
            for span in fragments:
                center = span.get(
                    "_anchor_center_y", (span["bbox"][1] + span["bbox"][3]) / 2
                )
                nearest = min(
                    range(len(anchors)),
                    key=lambda index: abs(center - anchor_y[index]),
                    default=None,
                )
                if nearest is None or abs(center - anchor_y[nearest]) > 5 * word_height:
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
                column = region["columns"].get("description")
                in_column = column is None or min(span["bbox"][2], column[1]) > max(
                    span["bbox"][0], column[0]
                )
                anchor_box = [
                    min(cell["bbox"][0] for cell in anchors[nearest]),
                    min(cell["bbox"][1] for cell in anchors[nearest]),
                    max(cell["bbox"][2] for cell in anchors[nearest]),
                    max(cell["bbox"][3] for cell in anchors[nearest]),
                ]
                gap = max(
                    0.0,
                    span["bbox"][1] - anchor_box[3],
                    anchor_box[1] - span["bbox"][3],
                )
                geometry_ok = not self.use_description_geometry or (
                    in_column and gap <= 1.5 * word_height
                )
                if lower <= center < upper and geometry_ok:
                    bands[nearest].append(span)
                else:
                    unattached.append(span)
            description_bands: list[list[dict]] = []
            for span in sorted(unattached, key=lambda item: item["bbox"][1]):
                center = span.get(
                    "_anchor_center_y", (span["bbox"][1] + span["bbox"][3]) / 2
                )
                if (
                    description_bands
                    and span["bbox"][1]
                    - max(item["bbox"][3] for item in description_bands[-1])
                    <= 1.5 * word_height
                    and abs(
                        span["bbox"][0]
                        - min(item["bbox"][0] for item in description_bands[-1])
                    )
                    <= 3.0 * word_height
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
                    headers_confirm_assignment = bool(
                        unit_column
                        and total_column
                        and unit_column[0] <= unit_x <= unit_column[1]
                        and total_column[0] <= total_x <= total_column[1]
                    )
                    if len(page_columns) == 2 and (
                        unit_x > total_x or not headers_confirm_assignment
                    ):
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
                decisions: list[dict] = []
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
                            best = self._select_numeric(
                                selected,
                                region,
                                membership,
                                candidates,
                                auxiliary,
                                cells,
                                decisions,
                                net_footer_context,
                            )
                            if best is not None:
                                fields[key] = best["text"]
                if not fields and (
                    not self.include_provenance or numeric_trace is None
                ):
                    continue
                box = [
                    min(cell["bbox"][0] for cell in band),
                    min(cell["bbox"][1] for cell in band),
                    max(cell["bbox"][2] for cell in band),
                    max(cell["bbox"][3] for cell in band),
                ]
                if self.include_provenance and numeric_trace is not None:
                    numeric_trace.append(
                        {
                            "page": page,
                            "bbox": box,
                            "table_bbox": region.get("bbox"),
                            "row_index": len(rows) if fields else None,
                            "candidates": decisions,
                        }
                    )
                if not fields:
                    continue
                rows.append(
                    {
                        "page": page,
                        "bbox": box,
                        "fields": fields,
                        **(
                            {
                                "numeric_provenance": decisions,
                                "description_provenance": [
                                    {
                                        "source_index": cell["_source_index"],
                                        "fragment_index": cell.get("_fragment_index"),
                                        "bbox": cell["bbox"],
                                        "text": cell["text"],
                                        "source_words": cell.get("source_words", []),
                                    }
                                    for cell in band
                                    if cell["label"] == "items.description"
                                ],
                            }
                            if self.include_provenance
                            else {}
                        ),
                    }
                )
        return rows
