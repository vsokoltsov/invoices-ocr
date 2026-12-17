from collections.abc import Sequence

import torch
from torch import nn
from transformers import AutoModel, PreTrainedModel

from app.extraction.enums import (
    AUXILIARY_ITEM_DISTRACTOR_FIELDS,
    AUXILIARY_ITEM_NET_FIELDS,
    AUXILIARY_ITEM_TAX_FIELDS,
    AUXILIARY_TABLE_BOUNDARY_FIELDS,
    ITEM_FIELD_TO_ENTITY,
    LEGACY_AUXILIARY_ITEM_TEXT_FIELDS,
)
from app.extraction.layoutlm.crf import GroupedBIOCRF
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.total import TotalSelector
from app.extraction.schema import InvoiceLabelSchema


class PartyRoleAdapter(nn.Module):
    """Share party identity features across name and address heads."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        """Create a residual projection for party-role features."""
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size),
        )
        self.normalization = nn.LayerNorm(hidden_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return normalized hidden states with shared party features."""
        return self.normalization(hidden + self.projection(hidden))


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
        classifier_dropout: float | None = None,
        bbox_jitter: int = 0,
        grouped_schema_version: int = 3,
        use_party_adapter: bool | None = None,
        use_crf: bool | None = None,
        o_bias: Sequence[float] | None = None,
        min_selection_confidence: float = 0.35,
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
            classifier_dropout: Dropout probability before the linear head. None
                uses the backbone hidden dropout probability.
            bbox_jitter: Maximum training box coordinate offset on the 0 to 1000
                grid. Zero disables box jitter.
            grouped_schema_version: Version that determines grouped head membership.
            use_party_adapter: Enable the shared party projection. None enables it
                for new grouped models.
            use_crf: Enable grouped BIO likelihood and Viterbi decoding. None
                enables it for new grouped models.
            o_bias: Optional per-head O emission bias subtracted during CRF
                decoding and marginal calculation.
            min_selection_confidence: Minimum candidate confidence required for
                document field selection.

        Raises:
            ValueError: bbox_jitter is negative, min_selection_confidence or
                o_bias is invalid, or a multi-head layout lacks canonical O and
                B/I label pairs.
        """
        super().__init__()
        if bbox_jitter < 0:
            raise ValueError("bbox_jitter must be at least zero")
        TotalSelector(min_selection_confidence)
        self.min_selection_confidence = float(min_selection_confidence)
        self.bbox_jitter = bbox_jitter
        self.classifier_mode = ClassifierMode.resolve(
            classifier_mode, independent_fields
        )
        self.independent_fields = self.classifier_mode != ClassifierMode.SINGLE
        self.num_labels = num_labels
        self.num_fields = (num_labels - 1) // 2
        default_fields = {
            **InvoiceLabelSchema().entity_to_field,
            **{
                entity: path
                for path, entity in (
                    ITEM_FIELD_TO_ENTITY
                    | AUXILIARY_ITEM_NET_FIELDS
                    | AUXILIARY_ITEM_TAX_FIELDS
                    | AUXILIARY_ITEM_DISTRACTOR_FIELDS
                    | LEGACY_AUXILIARY_ITEM_TEXT_FIELDS
                    | AUXILIARY_TABLE_BOUNDARY_FIELDS
                ).items()
            },
        }
        entities = [
            id2label[index][2:]
            for index in sorted(id2label)
            if id2label[index].startswith("B-")
        ]
        schema = InvoiceLabelSchema(
            {default_fields.get(entity, entity): entity for entity in entities},
            grouped_schema_version,
        )
        self.layout = FieldHeadLayout.from_schema(schema, self.classifier_mode)
        self.party_head_indices = self.layout.party_head_indices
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
        if use_party_adapter is None:
            use_party_adapter = bool(self.party_head_indices)
        self.use_party_adapter = bool(
            use_party_adapter and self.layout.mode == ClassifierMode.GROUPED
        )
        self.backbone.config.use_party_adapter = self.use_party_adapter
        if use_crf is None:
            use_crf = self.layout.mode == ClassifierMode.GROUPED
        self.use_crf = bool(use_crf and self.layout.mode == ClassifierMode.GROUPED)
        self.backbone.config.use_crf = self.use_crf
        self.o_bias = GroupedBIOCRF._validate_o_bias(o_bias, self.layout.num_heads)
        self.backbone.config.o_bias = (
            list(self.o_bias) if self.o_bias is not None else None
        )
        self.backbone.config.min_selection_confidence = self.min_selection_confidence
        self.dropout = nn.Dropout(
            self.backbone.config.hidden_dropout_prob
            if classifier_dropout is None
            else classifier_dropout
        )
        self.classifier = nn.Linear(
            self.backbone.config.hidden_size,
            self.layout.total_output_dim if self.independent_fields else num_labels,
        )
        self.party_adapter = (
            PartyRoleAdapter(self.backbone.config.hidden_size, self.dropout.p)
            if self.use_party_adapter
            else None
        )
        self._head_splits: tuple[int, ...] = ()
        self._head_slices: tuple[tuple[int, int], ...] = ()
        if self.independent_fields:
            offset = 0
            splits: list[int] = []
            slices: list[tuple[int, int]] = []
            for head in range(self.layout.num_heads):
                ids = self.layout.label_ids_for_head(head)
                self.register_buffer(
                    f"_head_label_ids_{head}",
                    torch.tensor(ids, dtype=torch.long),
                    persistent=False,
                )
                splits.append(len(ids))
                slices.append((offset, offset + len(ids)))
                offset += len(ids)
            self._head_splits = tuple(splits)
            self._head_slices = tuple(slices)
        self.crf = (
            GroupedBIOCRF(
                [
                    list(self.layout.label_ids_for_head(head))
                    for head in range(self.layout.num_heads)
                ],
                schema.id2label,
                o_bias=self.o_bias,
            )
            if self.use_crf
            else None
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
        if self.training and self.bbox_jitter:
            bbox = self._jitter_boxes(bbox)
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
        local_scores = scores.split(self._head_splits, dim=-1)
        party_hidden = (
            self.dropout(self.party_adapter(text_hidden))
            if self.party_adapter is not None
            else None
        )
        heads = []
        for head_index, local in enumerate(local_scores):
            if party_hidden is not None and head_index in self.party_head_indices:
                start, end = self._head_slices[head_index]
                local = nn.functional.linear(
                    party_hidden,
                    self.classifier.weight[start:end],
                    self.classifier.bias[start:end],
                )
            indices = self.get_buffer(f"_head_label_ids_{head_index}").expand_as(local)
            logits = local.new_full(
                (*local.shape[:-1], self.num_labels), torch.finfo(local.dtype).min
            )
            heads.append(logits.scatter(-1, indices, local))
        return torch.stack(heads, dim=1)

    def _jitter_boxes(self, bbox: torch.Tensor) -> torch.Tensor:
        """Perturb ordinary boxes while preserving special boxes and input values."""
        special = (bbox == 0).all(dim=-1) | (bbox == 1000).all(dim=-1)
        offsets = torch.randint(
            -self.bbox_jitter, self.bbox_jitter + 1, bbox.shape, device=bbox.device
        )
        shifted = (bbox + offsets).clamp(0, 1000)
        lower = shifted[..., :2].clamp(max=999)
        upper = torch.maximum(shifted[..., 2:], lower + 1)
        return torch.where(
            special.unsqueeze(-1), bbox, torch.cat((lower, upper), dim=-1)
        )

    def decode(self, logits: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
        """Decode grouped logits with CRF when enabled, else use argmax."""
        if self.crf is None:
            return logits.argmax(dim=-1)
        return self.crf.decode(logits, word_ids)

    def configure_crf(
        self, enabled: bool, o_bias: Sequence[float] | None = None
    ) -> None:
        """Enable or disable grouped CRF weights before optimizer creation."""
        if o_bias is not None:
            resolved_o_bias = GroupedBIOCRF._validate_o_bias(
                o_bias, self.layout.num_heads
            )
            self.o_bias = resolved_o_bias
            self.backbone.config.o_bias = (
                list(resolved_o_bias) if resolved_o_bias is not None else None
            )
        should_enable = bool(enabled and self.layout.mode == ClassifierMode.GROUPED)
        if should_enable and self.crf is None:
            self.crf = GroupedBIOCRF(
                [
                    list(self.layout.label_ids_for_head(head))
                    for head in range(self.layout.num_heads)
                ],
                self.layout.schema.id2label,
                o_bias=self.o_bias,
            ).to(self.classifier.weight.device)
        elif should_enable and self.crf is not None and o_bias is not None:
            self.crf.o_bias = self.o_bias
        elif not should_enable:
            self.crf = None
        self.use_crf = should_enable
        self.backbone.config.use_crf = should_enable
