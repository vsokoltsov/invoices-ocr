"""Read independent field predictions without collapsing their membership."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch

from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    ITEM_FIELD_TO_ENTITY,
)
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.supervision import AUXILIARY_AMOUNT_FIELDS


@dataclass(frozen=True)
class FieldWindow:
    """Store one field's predictions for one token window."""

    batch_index: int
    head_index: int | None
    targets: torch.Tensor
    predictions: torch.Tensor
    confidence: torch.Tensor
    auxiliary: dict[str, torch.Tensor]
    probabilities: torch.Tensor | None = None

    def word_scores(self, mask: torch.Tensor) -> list[dict[str, float]]:
        """Return the amount membership probability for each scored OCR word."""
        if not self.auxiliary:
            return [{}] * int(mask.sum())
        columns = {key: values[mask].tolist() for key, values in self.auxiliary.items()}
        return [
            dict(zip(columns, row, strict=True))
            for row in zip(*columns.values(), strict=True)
        ]

    @classmethod
    def from_batch(
        cls,
        logits: torch.Tensor,
        targets: torch.Tensor,
        predictions: torch.Tensor | None = None,
        probabilities: torch.Tensor | None = None,
        layout: FieldHeadLayout | None = None,
        *,
        include_probabilities: bool = False,
    ) -> Iterator["FieldWindow"]:
        """Yield CPU sequences for independent heads or a single-head checkpoint.

        Args:
            predictions: Optional decoded global label IDs. None uses argmax.
                Confidence is the probability of the selected label.
            probabilities: Optional precomputed token posteriors (such as CRF
                marginals). None uses token softmax over logits.
            layout: Group assignments used to read auxiliary monetary labels.
            include_probabilities: Keep valid label probabilities for tracing.
        """
        probs = (
            logits.detach().softmax(dim=-1)
            if probabilities is None
            else probabilities.detach().to(logits.device)
        )
        if predictions is None:
            confidence, predictions = probs.max(dim=-1)
        else:
            predictions = predictions.to(logits.device)
            confidence = probs.gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
        targets, predictions, confidence = (
            targets.detach().cpu(),
            predictions.cpu(),
            confidence.cpu(),
        )
        auxiliary: dict[int, dict[str, torch.Tensor]] = {}
        if layout is not None and layout.mode == ClassifierMode.GROUPED:
            auxiliary_fields = (
                {
                    **AUXILIARY_ITEM_NET_FIELDS,
                    **AUXILIARY_ITEM_DISTRACTOR_FIELDS,
                    **AUXILIARY_TABLE_BOUNDARY_FIELDS,
                }
                if any(
                    path in layout.schema.field_to_entity
                    for path in ITEM_FIELD_TO_ENTITY
                )
                else AUXILIARY_AMOUNT_FIELDS
            )
            for entity in auxiliary_fields.values():
                if entity not in layout.schema.entity_to_field:
                    continue
                head = layout.head_for_entity(entity)
                begin = layout.schema.label2id[f"B-{entity}"]
                inside = layout.schema.label2id[f"I-{entity}"]
                score = probs[:, head, :, begin] + probs[:, head, :, inside]
                auxiliary.setdefault(head, {})[entity.lower()] = score.cpu()
        for batch_index in range(len(targets)):
            heads = range(targets.shape[1]) if targets.ndim == 3 else [None]
            for head in heads:
                index = (batch_index, head) if head is not None else (batch_index,)
                trace_probs = None
                if include_probabilities:
                    trace_probs = probs[index]
                    if layout is not None and head is not None:
                        trace_probs = trace_probs[
                            :, list(layout.label_ids_for_head(head))
                        ]
                    trace_probs = trace_probs.cpu()
                yield cls(
                    batch_index,
                    head,
                    targets[index],
                    predictions[index],
                    confidence[index],
                    {
                        name: scores[batch_index]
                        for name, scores in auxiliary.get(head, {}).items()
                    }
                    if head is not None
                    else {},
                    trace_probs,
                )
