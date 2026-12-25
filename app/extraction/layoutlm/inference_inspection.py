"""Decode LayoutLM windows and assemble invoice predictions."""

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from statistics import mean

import torch

from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    FIELD_TO_ENTITY,
    ITEM_FIELD_TO_ENTITY,
)
from app.extraction.layoutlm.benchmark import DocumentTimingTracker
from app.extraction.layoutlm.crf import GroupedBIOCRF, span_marginal_bias
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.line_items import (
    AUXILIARY_CONFIDENCE_CUTOFF,
    LineItemRowClusterer,
    TableRegionDetector,
)
from app.extraction.layoutlm.prediction import InvoiceJSONBuilder, LayoutLMSpanDecoder
from app.extraction.layoutlm.supervision import (
    AUXILIARY_AMOUNT_FIELDS,
    public_label_lookup,
)
from app.extraction.schema import InvoiceLabelSchema

_AUXILIARY_CUTOFFS = {
    **dict.fromkeys(
        {
            **AUXILIARY_ITEM_NET_FIELDS,
            **AUXILIARY_ITEM_DISTRACTOR_FIELDS,
            **AUXILIARY_TABLE_BOUNDARY_FIELDS,
        }.values(),
        AUXILIARY_CONFIDENCE_CUTOFF,
    ),
    **dict.fromkeys(AUXILIARY_AMOUNT_FIELDS.values(), 0.25),
}


def _measure(
    timing: DocumentTimingTracker | None,
    component: str,
    step: str,
    role: str | None = None,
    *,
    device: torch.device | None = None,
    **metadata: int | float | str | bool,
):
    """Create a timing context when an observer tracker is active."""
    if timing is None:
        return nullcontext()
    if role:
        metadata["role"] = role
    return timing.measure(component, step, device=device, **metadata)


@dataclass(frozen=True)
class InferenceWindowBatch:
    """Store the logits and source indices for one forward pass."""

    logits: torch.Tensor
    labels: torch.Tensor
    word_ids: torch.Tensor
    page_indices: tuple[int, ...]


@dataclass(frozen=True)
class DecodedModelOutput:
    """Store public spans and independent auxiliary evidence for one model."""

    spans_before_cutoff: list[dict]
    spans_after_cutoff: list[dict]
    auxiliary_spans: list[dict]
    context_words: list[dict]
    word_trace: list[dict] | None = None


class LayoutLMDocumentInspector:
    """Project saved model labels to the public invoice fields."""

    def __init__(
        self,
        schema: InvoiceLabelSchema,
        *,
        min_selection_confidence: float = 0.35,
        crf: GroupedBIOCRF | None = None,
    ) -> None:
        """Set the checkpoint schema and span selection cutoff."""
        self.schema = schema
        self.min_selection_confidence = min_selection_confidence
        self.crf = crf
        self.body_fields = {
            field: entity
            for field, entity in FIELD_TO_ENTITY.items()
            if schema.field_to_entity.get(field) == entity
        }
        self.item_fields = {
            field
            for field, entity in ITEM_FIELD_TO_ENTITY.items()
            if schema.field_to_entity.get(field) == entity
        }

    def decode_windows(
        self,
        windows_data: Iterable[InferenceWindowBatch],
        pages: Sequence[dict],
        layout: FieldHeadLayout,
        *,
        use_crf: bool,
        o_bias: Sequence[float] | None,
        collect_word_trace: bool = False,
        timing: DocumentTimingTracker | None = None,
        timing_role: str | None = None,
    ) -> DecodedModelOutput:
        """Decode overlapping windows into public spans and auxiliary evidence.

        Args:
            windows_data: Model outputs with word and page indices for each batch.
            pages: Source pages in the reading order used to build the windows.
            layout: Mapping from classifier heads to checkpoint labels.
            use_crf: Decode with the checkpoint CRF when enabled.
            o_bias: Per-head background bias for CRF decoding.
            collect_word_trace: Retain per-window probabilities for diagnostics.

        Returns:
            Public spans before and after the selection cutoff, auxiliary
            evidence, and the OCR context used to assemble invoice fields.
        """
        grouped = layout.mode == ClassifierMode.GROUPED
        visible, lookup = public_label_lookup(self.schema, grouped=grouped)
        crf = self.crf if use_crf else None
        if use_crf and crf is None:
            raise ValueError("CRF decoding requires the saved checkpoint CRF")

        words: dict[tuple, dict] = {}
        anchors: dict[tuple, dict] = {}
        context: dict[tuple, dict] = {}
        trace = [] if collect_word_trace else None
        window_offset = 0
        for batch in windows_data:
            device_ids = batch.word_ids.to(batch.logits.device)
            if crf is not None:
                marginal_bias = span_marginal_bias(
                    crf, line_items=bool(self.item_fields)
                )

                def phase_context(
                    step: str,
                    *,
                    _batch: InferenceWindowBatch = batch,
                ):
                    return _measure(
                        timing,
                        "GroupedBIOCRF",
                        step,
                        timing_role,
                        device=_batch.logits.device,
                    )

                decoded, marginals = crf.decode_and_marginals(
                    batch.logits,
                    device_ids,
                    decode_o_bias=o_bias,
                    marginal_o_bias=marginal_bias,
                    phase_context=phase_context,
                )
            else:
                decoded = None
                marginals = None
            with _measure(
                timing,
                "FieldWindow",
                "from_batch",
                timing_role,
                device=batch.logits.device,
            ):
                windows = list(
                    FieldWindow.from_batch(
                        batch.logits,
                        batch.labels,
                        predictions=decoded,
                        probabilities=marginals,
                        layout=layout,
                        include_probabilities=collect_word_trace,
                    )
                )
            with _measure(
                timing, "LayoutLMDocumentInspector", "collect_words", timing_role
            ):
                for window in windows:
                    page = pages[batch.page_indices[window.batch_index]]
                    indices = batch.word_ids[window.batch_index].cpu()
                    mask = indices >= 0
                    predictions = window.predictions[mask]
                    probabilities = (
                        window.probabilities[mask].tolist()
                        if window.probabilities is not None
                        else [None] * int(mask.sum())
                    )
                    probability_labels = (
                        [
                            self.schema.id2label[label]
                            for label in (
                                layout.label_ids_for_head(window.head_index)
                                if window.head_index is not None
                                else range(self.schema.num_labels)
                            )
                        ]
                        if trace is not None
                        else []
                    )
                    for index, prediction, score, auxiliary, probs in zip(
                        indices[mask].tolist(),
                        predictions.tolist(),
                        window.confidence[mask].tolist(),
                        window.word_scores(mask),
                        probabilities,
                        strict=True,
                    ):
                        key = (page["document_id"], page["page"], index)
                        record = {
                            "document_id": key[0],
                            "page": key[1],
                            "word_index": index,
                            "text": page["words"][index],
                            "bbox": page["boxes"][index],
                        }
                        context[key] = record
                        head_key = (*key, window.head_index)
                        if (
                            head_key not in words
                            or score > words[head_key]["confidence"]
                        ):
                            words[head_key] = {
                                **record,
                                **layout.report_columns(window.head_index),
                                "predicted_label": visible.id2label[
                                    int(lookup[prediction])
                                ],
                                "confidence": score,
                            }
                        # A different window can supply the strongest auxiliary score.
                        self._retain_anchors(anchors, head_key, record, auxiliary)
                        if trace is not None:
                            trace.append(
                                {
                                    **record,
                                    **layout.report_columns(window.head_index),
                                    "window": window_offset + window.batch_index,
                                    "decoded_label": self.schema.id2label[prediction],
                                    "public_label": visible.id2label[
                                        int(lookup[prediction])
                                    ],
                                    "selected_probability": score,
                                    "probabilities": dict(
                                        zip(probability_labels, probs, strict=True)
                                    )
                                    if probs is not None
                                    else {},
                                }
                            )
            window_offset += len(batch.page_indices)

        public_fields = self.body_fields.keys() | self.item_fields
        with _measure(timing, "LayoutLMSpanDecoder", "decode", timing_role):
            before = [
                span
                for span in LayoutLMSpanDecoder(self.schema).decode_records(
                    list(words.values())
                )
                if span["label"] in public_fields
            ]
        after = [
            span
            for span in before
            if span["confidence"] >= self.min_selection_confidence
        ]
        return DecodedModelOutput(
            before, after, list(anchors.values()), list(context.values()), trace
        )

    @staticmethod
    def _retain_anchors(
        anchors: dict[tuple, dict],
        key: tuple,
        record: dict,
        scores: dict[str, float],
    ) -> None:
        """Keep auxiliary scores independently of the selected public label."""
        for entity, cutoff in _AUXILIARY_CUTOFFS.items():
            score = scores.get(entity.lower(), 0.0)
            anchor_key = (*key, entity)
            if score >= cutoff and (
                anchor_key not in anchors or score > anchors[anchor_key]["confidence"]
            ):
                anchors[anchor_key] = {**record, "entity": entity, "confidence": score}

    def assemble(
        self,
        decoded: DecodedModelOutput,
        *,
        timing: DocumentTimingTracker | None = None,
        role: str | None = None,
    ) -> dict:
        """Assemble body values and rows from the same decoded evidence."""
        result = {}
        regions = []
        if self.body_fields:
            builder = InvoiceJSONBuilder(
                InvoiceLabelSchema(self.body_fields),
                address_name_gap_ratio=0.0,
                min_selection_confidence=self.min_selection_confidence,
            )
            body = []
            for span in decoded.spans_after_cutoff:
                if span["label"] not in self.body_fields:
                    continue
                if span["label"] == "subtotal.total":
                    span = {
                        **span,
                        "auxiliary_spans": [
                            anchor
                            for anchor in decoded.auxiliary_spans
                            if anchor["entity"] in AUXILIARY_AMOUNT_FIELDS.values()
                            and anchor["page"] == span["page"]
                            and anchor["document_id"] == span["document_id"]
                        ],
                    }
                body.append(span)
            with _measure(timing, "InvoiceJSONBuilder", "build", role):
                result.update(builder.build(body, decoded.context_words))
        if self.item_fields:
            cells = [
                span
                for span in decoded.spans_after_cutoff
                if span["label"] in self.item_fields
            ]
            anchors = [
                anchor
                for anchor in decoded.auxiliary_spans
                if anchor["entity"] not in AUXILIARY_AMOUNT_FIELDS.values()
            ]
            with _measure(timing, "TableRegionDetector", "detect", role):
                regions = TableRegionDetector().detect(cells, anchors)
            with _measure(timing, "LineItemRowClusterer", "cluster", role):
                rows = LineItemRowClusterer().cluster(
                    cells,
                    regions,
                    anchors,
                    document_footers=[
                        anchor
                        for anchor in anchors
                        if anchor["entity"].startswith("TABLE_FOOTER_")
                        and anchor["confidence"] >= 0.55
                    ],
                )
            result["items"] = [
                {**row, "confidence": self._row_confidence(row, cells)} for row in rows
            ]
        if decoded.word_trace is not None:
            result["trace"] = {
                "spans_before_cutoff": decoded.spans_before_cutoff,
                "spans_after_cutoff": decoded.spans_after_cutoff,
                "auxiliary_spans": decoded.auxiliary_spans,
                "table_regions": regions,
                "words": decoded.word_trace,
            }
        return result

    @staticmethod
    def _row_confidence(row: dict, cells: list[dict]) -> float:
        """Average the nearby cell scores for the fields present in a row."""
        scores = [
            cell["confidence"]
            for cell in cells
            if cell["page"] == row["page"]
            and cell["label"].split(".", 1)[1] in row["fields"]
            and cell["bbox"][1] < row["bbox"][3]
            and row["bbox"][1] < cell["bbox"][3]
        ]
        return mean(scores) if scores else 0.0

    @staticmethod
    def merge(outputs: Sequence[dict], metadata: dict) -> dict:
        """Combine body and item predictions and reject duplicate public sections."""
        result = {"metadata": metadata}
        traces = []
        for output in outputs:
            for name, value in output.items():
                if name == "trace":
                    traces.append(value)
                elif name in result:
                    raise ValueError(f"Duplicate public output section: {name}")
                else:
                    result[name] = value
        if traces:
            result["trace"] = traces
        return result
