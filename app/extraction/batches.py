from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch
from torch import nn

from app.extraction.layoutlm.crf import GroupedBIOCRF


def autocast_context(device: torch.device) -> AbstractContextManager[None]:
    """Return bf16 autocast on supported CUDA devices, or a no-op context."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@dataclass(frozen=True)
class TensorBatchAdapter:
    """Select model input tensors and move them to the execution device.

    Attributes:
        keys: Batch keys accepted by the model. Metadata stays on its original device.
    """

    keys: tuple[str, ...]

    def __call__(self, batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
        """Build model keyword arguments from a batch.

        Args:
            batch: Input tensors and optional decoding metadata.
            device: Device used for model execution.

        Returns:
            Selected tensors transferred with nonblocking copies when supported.

        Raises:
            KeyError: A configured model input is absent.
        """
        # Page IDs and OCR offsets belong to decoders, not model.forward().
        return {key: batch[key].to(device, non_blocking=True) for key in self.keys}


def token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    phase: str,
    crf: GroupedBIOCRF | None = None,
) -> torch.Tensor:
    """Compute a finite scalar loss and sum the mean losses of active heads.

    Args:
        logits: Raw scores with shape [batch, tokens, labels], or
            [batch, heads, tokens, labels] for multi-head modes.
        labels: Target IDs matching all logit dimensions except the last.
        criterion: Scalar loss function that handles the configured ignore index.
        phase: Training or evaluation name included in failure messages.
        crf: Grouped BIO CRF used for sequence loss when present.

    Returns:
        Scalar loss tensor that retains its gradient graph.

    Raises:
        FloatingPointError: The computed loss is NaN or infinite.
    """
    if logits.dtype != torch.float32:
        logits = logits.float()
    if crf is not None:
        criteria = (
            list(criterion)
            if isinstance(criterion, nn.ModuleList)
            else [criterion] * logits.shape[1]
        )
        loss = crf.negative_log_likelihood(
            logits,
            labels,
            getattr(criteria[0], "ignore_index", -100),
            [getattr(head_criterion, "weight", None) for head_criterion in criteria],
        )
    elif logits.ndim == 4:
        criteria = (
            list(criterion)
            if isinstance(criterion, nn.ModuleList)
            else [criterion] * logits.shape[1]
        )
        losses = [
            head_criterion(scores.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            for scores, targets, head_criterion in zip(
                logits.unbind(dim=1), labels.unbind(dim=1), criteria, strict=True
            )
            if (targets != getattr(head_criterion, "ignore_index", -100)).any()
        ]
        # An empty slice gives a differentiable zero without summing masked logits.
        loss = torch.stack(losses).sum() if losses else logits.reshape(-1)[:0].sum()
    else:
        loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{phase} loss is not finite")
    return loss


class ArgmaxDecoder:
    """Select token labels independently from raw model scores."""

    def decode(self, logits: torch.Tensor, batch: dict) -> torch.Tensor:
        """Select the highest-scoring label for each token.

        Args:
            logits: Scores with shape [batch, tokens, labels].
            batch: Batch metadata; unused by this decoder.

        Returns:
            Label IDs with shape [batch, tokens] on the logits device.
        """
        return logits.argmax(dim=-1)
