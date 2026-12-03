import torch
from torch import nn
from transformers import AutoModel, PreTrainedModel


class LayoutLMFieldExtractor(nn.Module):
    """Predict BIO labels using text, boxes, and page images.

    Independent mode assigns a separate O/B/I head to each field. Each head
    uses three separate classifier rows and its own softmax. Global BIO IDs
    remain available for reports and checkpoint reconstruction.
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        id2label: dict[int, str],
        label2id: dict[str, int],
        encoder: PreTrainedModel | None = None,
        independent_fields: bool = False,
    ) -> None:
        """Create a token classifier from pretrained or supplied backbone weights.

        Args:
            model_name: Pretrained backbone name or path when encoder is absent.
            num_labels: Number of BIO output labels.
            id2label: Output ID to BIO label mapping.
            label2id: BIO label to output ID mapping.
            encoder: Optional backbone reconstructed from checkpoint configuration.
                Supplying it avoids fetching pretrained weights during restoration.
            independent_fields: Predict O/B/I independently for every field.
        """
        super().__init__()
        self.independent_fields = independent_fields
        self.num_labels = num_labels
        self.num_fields = (num_labels - 1) // 2
        if independent_fields and (num_labels < 3 or num_labels % 2 != 1):
            raise ValueError("Independent heads require O and a B/I pair per field")

        self.backbone = (
            encoder
            if encoder is not None
            else AutoModel.from_pretrained(
                model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
            )
        )
        self.dropout = nn.Dropout(self.backbone.config.hidden_dropout_prob)
        self.classifier = nn.Linear(
            self.backbone.config.hidden_size,
            3 * self.num_fields if independent_fields else num_labels,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [batch, fields, tokens, labels] in independent mode.

        Each head has trainable logits for O and its own B/I labels. Other
        labels are masked. Cross-entropy and reports use global BIO IDs.
        Single-head checkpoints return [batch, tokens, labels].
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            bbox=bbox,
            pixel_values=pixel_values,
            position_ids=position_ids,
            return_dict=True,
        )

        # Visual tokens follow text tokens in the backbone output.
        text_hidden = outputs.last_hidden_state[:, : input_ids.shape[1]]

        scores = self.classifier(self.dropout(text_hidden))
        if not self.independent_fields:
            return scores
        local = scores.reshape(*input_ids.shape, self.num_fields, 3).permute(0, 2, 1, 3)
        fields = torch.arange(self.num_fields, device=scores.device)
        indices = torch.stack(
            (torch.zeros_like(fields), fields * 2 + 1, fields * 2 + 2), dim=-1
        )
        indices = indices[None, :, None, :].expand_as(local)
        logits = local.new_full(
            (*local.shape[:-1], self.num_labels), torch.finfo(local.dtype).min
        )
        return logits.scatter(-1, indices, local)
