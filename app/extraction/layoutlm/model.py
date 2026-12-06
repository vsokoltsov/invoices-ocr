import torch
from torch import nn
from transformers import AutoModel, PreTrainedModel

from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.schema import InvoiceLabelSchema


class LayoutLMFieldExtractor(nn.Module):
    """Predict BIO labels using text, boxes, and page images."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        id2label: dict[int, str],
        label2id: dict[str, int],
        encoder: PreTrainedModel | None = None,
        independent_fields: bool = False,
        classifier_mode: ClassifierMode | None = None,
    ) -> None:
        """Create a token classifier from pretrained or supplied backbone weights.

        Args:
            model_name: Pretrained backbone name or path when encoder is absent.
            num_labels: Number of BIO output labels.
            id2label: Output ID to BIO label mapping.
            label2id: BIO label to output ID mapping.
            encoder: Optional backbone reconstructed from checkpoint configuration.
                Supplying it avoids fetching pretrained weights during restoration.
            independent_fields: Select one head per field when mode is absent.
            classifier_mode: Select how heads share entity labels.
        """
        super().__init__()
        self.classifier_mode = ClassifierMode.resolve(
            classifier_mode, independent_fields
        )
        self.independent_fields = self.classifier_mode != ClassifierMode.SINGLE
        self.num_labels = num_labels
        self.num_fields = (num_labels - 1) // 2
        default_fields = InvoiceLabelSchema().entity_to_field
        entities = [
            id2label[index][2:]
            for index in sorted(id2label)
            if id2label[index].startswith("B-")
        ]
        schema = InvoiceLabelSchema(
            {default_fields.get(entity, entity): entity for entity in entities}
        )
        self.layout = FieldHeadLayout.from_schema(schema, self.classifier_mode)
        if self.independent_fields and (
            not entities
            or schema.id2label != id2label
            or schema.label2id != label2id
            or schema.num_labels != num_labels
        ):
            raise ValueError("Field heads require O and a canonical B/I pair per field")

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
        # Checkpoint callbacks use backbone configuration to identify the head format.
        self.backbone.config.layoutlm_classifier_id = self.layout.classifier_id
        self.dropout = nn.Dropout(self.backbone.config.hidden_dropout_prob)
        self.classifier = nn.Linear(
            self.backbone.config.hidden_size,
            self.layout.total_output_dim if self.independent_fields else num_labels,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        bbox: torch.Tensor,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return global BIO logits with a head dimension for multi-head modes."""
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
        label_ids = [
            self.layout.label_ids_for_head(head)
            for head in range(self.layout.num_heads)
        ]
        local_scores = scores.split([len(ids) for ids in label_ids], dim=-1)
        heads = []
        for local, ids in zip(local_scores, label_ids, strict=True):
            indices = torch.tensor(ids, device=scores.device).expand_as(local)
            logits = local.new_full(
                (*local.shape[:-1], self.num_labels), torch.finfo(local.dtype).min
            )
            heads.append(logits.scatter(-1, indices, local))
        return torch.stack(heads, dim=1)
