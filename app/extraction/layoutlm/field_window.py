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

        auxiliary_entries: list[tuple[int, str, int, int]] = []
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
                auxiliary_entries.append((head, entity.lower(), begin, inside))
        auxiliary_by_head: dict[int, list[tuple[str, int]]] = {}
        for position, (head, name, _, _) in enumerate(auxiliary_entries):
            auxiliary_by_head.setdefault(head, []).append((name, position))

        detach_targets = targets.detach()
        detach_predictions = predictions.detach()
        # Label tensors need one common dtype for the bulk transfer.
        target_dtype = detach_targets.dtype
        if target_dtype != detach_predictions.dtype:
            detach_targets = detach_targets.to(detach_predictions.dtype)
        if detach_targets.device == detach_predictions.device:
            integer_cpu = torch.stack((detach_targets, detach_predictions), dim=0).cpu()
        elif detach_targets.device.type == "cpu":
            integer_cpu = torch.stack((detach_targets, detach_predictions.cpu()), dim=0)
        elif detach_predictions.device.type == "cpu":
            integer_cpu = torch.stack((detach_targets.cpu(), detach_predictions), dim=0)
        else:
            integer_cpu = torch.stack(
                (detach_targets.cpu(), detach_predictions.cpu()), dim=0
            )
        targets_cpu = integer_cpu[0]
        if targets_cpu.dtype != target_dtype:
            targets_cpu = targets_cpu.to(target_dtype)
        predictions_cpu = integer_cpu[1]

        aux_cpu: torch.Tensor | None = None
        if auxiliary_entries:
            head_indices = torch.tensor(
                [entry[0] for entry in auxiliary_entries],
                dtype=torch.long,
                device=probs.device,
            )
            begin_ids = torch.tensor(
                [entry[2] for entry in auxiliary_entries],
                dtype=torch.long,
                device=probs.device,
            )
            inside_ids = torch.tensor(
                [entry[3] for entry in auxiliary_entries],
                dtype=torch.long,
                device=probs.device,
            )
            # Separated advanced indices place the auxiliary entry axis first.
            aux_scores = (
                probs[:, head_indices, :, begin_ids]
                + probs[:, head_indices, :, inside_ids]
            ).transpose(0, 1)
            if confidence.ndim == 3:
                confidence_count = confidence.shape[1]
                combined = torch.cat((confidence, aux_scores), dim=1)
                combined_cpu = combined.cpu()
                confidence_cpu = combined_cpu[:, :confidence_count]
                aux_cpu = combined_cpu[:, confidence_count:]
            else:
                combined = torch.cat((confidence.unsqueeze(1), aux_scores), dim=1)
                combined_cpu = combined.cpu()
                confidence_cpu = combined_cpu[:, 0]
                aux_cpu = combined_cpu[:, 1:]
        else:
            confidence_cpu = confidence.cpu()

        probs_cpu = probs.detach().cpu() if include_probabilities else None
        for batch_index in range(len(targets_cpu)):
            heads = range(targets_cpu.shape[1]) if targets_cpu.ndim == 3 else [None]
            for head in heads:
                index = (batch_index, head) if head is not None else (batch_index,)
                trace_probs = None
                if probs_cpu is not None:
                    trace_probs = (
                        probs_cpu[batch_index, head]
                        if head is not None
                        else probs_cpu[batch_index]
                    )
                    if layout is not None and head is not None:
                        trace_probs = trace_probs[
                            :, list(layout.label_ids_for_head(head))
                        ]
                auxiliary: dict[str, torch.Tensor] = {}
                if head is not None and aux_cpu is not None:
                    auxiliary = {
                        name: aux_cpu[batch_index, position]
                        for name, position in auxiliary_by_head.get(head, [])
                    }
                yield cls(
                    batch_index,
                    head,
                    targets_cpu[index],
                    predictions_cpu[index],
                    confidence_cpu[index],
                    auxiliary,
                    trace_probs,
                )
