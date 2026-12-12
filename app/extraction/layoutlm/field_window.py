"""Read independent field predictions without collapsing their membership."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FieldWindow:
    """Store one field's predictions for one token window."""

    batch_index: int
    head_index: int | None
    targets: torch.Tensor
    predictions: torch.Tensor
    confidence: torch.Tensor

    @classmethod
    def from_batch(
        cls,
        logits: torch.Tensor,
        targets: torch.Tensor,
        predictions: torch.Tensor | None = None,
    ) -> Iterator["FieldWindow"]:
        """Yield CPU sequences for independent heads or a single-head checkpoint.

        Args:
            predictions: Optional decoded global label IDs. None uses argmax.
                Confidence is the softmax probability of the selected label.
        """
        probabilities = logits.detach().softmax(dim=-1)
        if predictions is None:
            confidence, predictions = probabilities.max(dim=-1)
        else:
            predictions = predictions.to(logits.device)
            confidence = probabilities.gather(-1, predictions.unsqueeze(-1)).squeeze(-1)
        targets, predictions, confidence = (
            targets.detach().cpu(),
            predictions.cpu(),
            confidence.cpu(),
        )
        for batch_index in range(len(targets)):
            heads = range(targets.shape[1]) if targets.ndim == 3 else [None]
            for head in heads:
                index = (batch_index, head) if head is not None else (batch_index,)
                yield cls(
                    batch_index,
                    head,
                    targets[index],
                    predictions[index],
                    confidence[index],
                )
