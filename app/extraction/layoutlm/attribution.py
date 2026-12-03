"""Explain one token's field-versus-background score with Captum."""

from dataclasses import dataclass
from typing import cast

import torch
from captum.attr import LayerIntegratedGradients
from torch import nn
from transformers import PreTrainedModel


class TokenFieldScore(nn.Module):
    """Return the target field logit minus the O logit at a fixed token."""

    def __init__(
        self, model: nn.Module, token: int, label: int, head_index: int | None = None
    ):
        """Select one field head when the classifier has independent outputs."""
        super().__init__()
        self.model = model
        self.token = token
        self.label = label
        self.head_index = head_index

    def forward(self, input_ids, attention_mask, bbox, pixel_values, position_ids):
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
            position_ids=position_ids,
        )
        if self.head_index is not None:
            logits = logits[:, self.head_index]
        return logits[:, self.token, self.label] - logits[:, self.token, 0]


@dataclass
class TextAttribution:
    """Attribute a field-versus-O score to text embeddings within one window.

    Images, boxes, attention masks, and position IDs stay fixed. Text embeddings
    vary from padding-token embeddings to observed embeddings. This does not
    measure image influence or establish a causal explanation.

    Attributes:
        model: LayoutLM classifier in evaluation mode.
        steps: Number of integration steps; at least two.
    """

    model: nn.Module
    steps: int = 16

    def explain(
        self,
        inputs: dict,
        sample: dict,
        page: dict,
        token: int,
        label: int,
        head_index: int | None = None,
    ) -> dict:
        """Return signed word contributions and numerical convergence checks.

        Args:
            inputs: One window's model tensors, each with a batch dimension.
            sample: Original window with word_ids.
            page: Source OCR words and boxes.
            token: Token position whose prediction is explained.
            label: BIO field label ID compared with background label zero.
            head_index: Field head to explain; None selects a single-head model.

        Returns:
            Attribution records, baseline scores, and Captum convergence delta.
        """
        if self.steps < 2:
            raise ValueError("Captum needs at least two integration steps")
        if self.model.training:
            raise ValueError("Captum requires evaluation mode")
        backbone = cast(PreTrainedModel, self.model.get_submodule("backbone"))
        pad_id = backbone.config.pad_token_id
        if not isinstance(pad_id, int):
            raise ValueError("Captum requires a configured padding token ID")
        ids = inputs["input_ids"]
        baseline = ids.clone()
        length = int(inputs["attention_mask"][0].sum())
        baseline[:, 1 : length - 1] = pad_id
        # Match LayoutLMv3's padding-aware position IDs for the observed input.
        mask = ids.ne(pad_id).long()
        positions = mask.cumsum(dim=1) * mask + pad_id
        score = TokenFieldScore(self.model, token, label, head_index)
        additional = (
            inputs["attention_mask"],
            inputs["bbox"],
            inputs["pixel_values"],
            positions,
        )
        attribution = LayerIntegratedGradients(
            score, self.model.get_submodule("backbone.embeddings.word_embeddings")
        )
        with torch.enable_grad():
            values, delta = attribution.attribute(
                inputs=ids,
                baselines=baseline,
                additional_forward_args=additional,
                n_steps=self.steps,
                internal_batch_size=1,
                return_convergence_delta=True,
            )
        with torch.no_grad():
            input_score = float(score(ids, *additional)[0])
            baseline_score = float(score(baseline, *additional)[0])
        contributions = values.detach().sum(dim=-1)[0].cpu().tolist()
        words = {}
        current = None
        for position in range(1, length - 1):
            word_id = int(sample["word_ids"][position])
            if word_id >= 0:
                current = word_id
            if current is None:
                continue
            record = words.setdefault(
                current,
                {
                    "word_index": current,
                    "text": page["words"][current],
                    "bbox": [
                        coordinate / 1000 for coordinate in page["boxes"][current]
                    ],
                    "attribution": 0.0,
                },
            )
            record["attribution"] += contributions[position]
        return {
            "method": "LayerIntegratedGradients on word embeddings",
            "score": "target BIO field logit minus O logit",
            "baseline": "padding text embeddings; original special tokens, image, boxes, mask, and positions",
            "steps": self.steps,
            "input_score": input_score,
            "baseline_score": baseline_score,
            "attribution_sum": float(values.detach().sum()),
            "convergence_delta": float(delta.detach()[0]),
            "token_attributions": contributions,
            "words": list(words.values()),
        }
