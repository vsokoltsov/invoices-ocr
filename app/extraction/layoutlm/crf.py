"""Linear-chain BIO CRF for grouped LayoutLM heads."""

import math
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch
from torch import nn


class _PackedHead(NamedTuple):
    """Hold packed scores and the indices needed to recover source positions."""

    emissions: torch.Tensor
    mask: torch.Tensor
    source_rows: torch.Tensor
    source_columns: torch.Tensor
    packed_rows: torch.Tensor
    packed_columns: torch.Tensor


class GroupedBIOCRF(nn.Module):
    """Learn one constrained linear-chain CRF for each grouped output head."""

    def __init__(
        self,
        head_label_ids: list[list[int]],
        id2label: dict[int, str],
        o_bias: Sequence[float] | None = None,
    ) -> None:
        """Create transition scores and masks for each head's local BIO labels.

        Args:
            head_label_ids: Global label IDs in local head order.
            id2label: Global label ID to BIO tag mapping.
            o_bias: Optional per-head O emission bias subtracted during
                decoding and marginal computation.

        Raises:
            ValueError: A head has no labels, no heads are supplied, or
                o_bias does not match the head count or contains non-finite values.
        """
        super().__init__()
        if not head_label_ids or any(not ids for ids in head_label_ids):
            raise ValueError("Every CRF head must contain labels")
        self.head_label_ids = tuple(tuple(ids) for ids in head_label_ids)
        self.o_bias: tuple[float, ...] | None = self._validate_o_bias(
            o_bias, len(self.head_label_ids)
        )
        self.transitions = nn.ParameterList()
        num_global_labels = max(id2label) + 1
        for head_index, ids in enumerate(self.head_label_ids):
            tags = [id2label[index] for index in ids]
            allowed = self._allowed_transitions(tags)
            self.register_buffer(f"allowed_{head_index}", allowed)
            self.register_buffer(
                f"allowed_start_{head_index}",
                torch.tensor(
                    [tag == "O" or tag.startswith("B-") for tag in tags],
                    dtype=torch.bool,
                ),
            )
            global_ids_tensor = torch.tensor(ids, dtype=torch.long)
            self.register_buffer(
                f"global_ids_{head_index}", global_ids_tensor, persistent=False
            )
            global_to_local = torch.full((num_global_labels,), -1, dtype=torch.long)
            global_to_local[global_ids_tensor] = torch.arange(
                len(ids), dtype=torch.long
            )
            self.register_buffer(
                f"global_to_local_{head_index}", global_to_local, persistent=False
            )
            self.transitions.append(nn.Parameter(torch.zeros(len(ids), len(ids))))

    @staticmethod
    def _validate_o_bias(
        o_bias: Sequence[float] | None, num_heads: int
    ) -> tuple[float, ...] | None:
        """Validate optional per-head O emission bias values."""
        if o_bias is None:
            return None
        values = tuple(float(value) for value in o_bias)
        if len(values) != num_heads:
            raise ValueError(
                f"o_bias length ({len(values)}) must match num_heads ({num_heads})"
            )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("o_bias values must be finite")
        return values

    @staticmethod
    def _allowed_transitions(tags: list[str]) -> torch.Tensor:
        """Return a mask that blocks BIO transitions into an invalid I tag."""
        allowed = torch.ones(len(tags), len(tags), dtype=torch.bool)
        for previous_index, previous in enumerate(tags):
            for next_index, next_tag in enumerate(tags):
                if not next_tag.startswith("I-"):
                    continue
                entity = next_tag[2:]
                if previous not in {f"B-{entity}", f"I-{entity}"}:
                    allowed[previous_index, next_index] = False
        return allowed

    def _scores(self, head_index: int) -> torch.Tensor:
        """Return finite learned scores and negative infinity for invalid edges."""
        allowed = self.get_buffer(f"allowed_{head_index}")
        return self.transitions[head_index].masked_fill(~allowed, -torch.inf)

    def _allowed_starts(self, head_index: int) -> torch.Tensor:
        """Return valid start tags for one head."""
        return self.get_buffer(f"allowed_start_{head_index}")

    def _global_to_local(
        self, head_index: int, num_global: int, device: torch.device
    ) -> torch.Tensor:
        """Return a global-to-local label lookup table sized for emissions."""
        lookup = self.get_buffer(f"global_to_local_{head_index}")
        if lookup.shape[0] >= num_global:
            return lookup
        global_ids = self.get_buffer(f"global_ids_{head_index}")
        expanded = torch.full((num_global,), -1, dtype=torch.long, device=device)
        expanded[global_ids] = torch.arange(
            global_ids.shape[0], dtype=torch.long, device=device
        )
        return expanded

    def negative_log_likelihood(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        class_weights: Sequence[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """Sum mean sequence NLL across heads with supervised first subtokens.

        Args:
            emissions: Global label scores with shape [batch, heads, tokens, labels].
            labels: Global target IDs with shape [batch, heads, tokens].
            ignore_index: Target ID excluded from each sequence.
            class_weights: Optional global label weights for each head. Each weight
                applies to the conditional loss of its target label.

        Returns:
            Sum of the mean sequence losses for active heads. An empty batch
            returns a differentiable zero.

        Raises:
            ValueError: Shapes, head labels, or BIO transitions are invalid.
        """
        if emissions.ndim != 4 or labels.ndim != 3:
            raise ValueError(
                "Grouped CRF expects emissions [B,H,T,C] and labels [B,H,T]"
            )
        if emissions.shape[:3] != labels.shape or emissions.shape[1] != len(
            self.head_label_ids
        ):
            raise ValueError("CRF emissions and labels do not match the head layout")
        if class_weights is not None and len(class_weights) != len(self.head_label_ids):
            raise ValueError("CRF class weights must match the head layout")

        device = emissions.device
        head_losses: list[torch.Tensor] = []
        for head_index in range(len(self.head_label_ids)):
            head_labels = labels[:, head_index]
            active_mask = head_labels != ignore_index
            lengths = active_mask.sum(dim=1)
            non_empty = lengths > 0
            if not non_empty.any():
                continue

            active_mask = active_mask[non_empty]
            active_labels = head_labels[non_empty]
            lengths = lengths[non_empty]
            max_len = int(lengths.max())
            n_seq = int(lengths.shape[0])

            global_ids = self.get_buffer(f"global_ids_{head_index}")
            num_labels = int(global_ids.shape[0])
            active_emissions = emissions[non_empty, head_index].index_select(
                -1, global_ids
            )

            # Pack ragged supervised positions into dense [N, max_len] tensors.
            row_idx, col_idx = active_mask.nonzero(as_tuple=True)
            dst_col = active_mask.long().cumsum(dim=1)[row_idx, col_idx] - 1
            packed_emissions = active_emissions.new_zeros((n_seq, max_len, num_labels))
            packed_emissions[row_idx, dst_col] = active_emissions[row_idx, col_idx]
            packed_global = active_labels.new_zeros((n_seq, max_len))
            packed_global[row_idx, dst_col] = active_labels[row_idx, col_idx]
            packed_mask = torch.arange(max_len, device=device).unsqueeze(
                0
            ) < lengths.unsqueeze(1)

            global_to_local = self._global_to_local(
                head_index, emissions.shape[-1], device
            )
            packed_tags = global_to_local[packed_global]
            if (packed_tags[packed_mask] < 0).any():
                raise ValueError("A CRF target does not belong to its head")

            token_losses = self._batched_sequence_token_nll(
                packed_emissions,
                packed_tags,
                packed_mask,
                self._scores(head_index),
                self._allowed_starts(head_index),
            )
            weight = class_weights[head_index] if class_weights is not None else None
            if weight is not None:
                token_losses = token_losses * weight[packed_global]
            sequence_losses = token_losses.sum(dim=1) / lengths.to(token_losses.dtype)
            head_losses.append(sequence_losses.mean())

        if not head_losses:
            return emissions.reshape(-1)[:0].sum()
        return torch.stack(head_losses).sum()

    @staticmethod
    def _batched_sequence_token_nll(
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> torch.Tensor:
        """Factor exact sequence NLL into per-token conditional losses for a batch.

        Args:
            emissions: Packed local emissions with shape [N, L, C].
            tags: Packed local target IDs with shape [N, L] (zero on padding).
            mask: Active token mask with shape [N, L].
            transitions: Transition matrix with shape [C, C].
            allowed_start: Valid start tag mask with shape [C].

        Returns:
            Token conditional losses with shape [N, L] and zero on padded steps.

        Raises:
            ValueError: Any active sequence has an invalid BIO start or transition.
        """
        if not allowed_start[tags[:, 0]].all():
            raise ValueError("A CRF sequence must start with O or B")
        n_seq, max_len, num_labels = emissions.shape
        if max_len > 1:
            valid_edges = mask[:, 1:]
            if (
                valid_edges.any()
                and not torch.isfinite(
                    transitions[tags[:, :-1], tags[:, 1:]][valid_edges]
                ).all()
            ):
                raise ValueError("A CRF sequence contains an invalid BIO transition")

        zeros = emissions.new_zeros((n_seq, num_labels))
        suffix_list: list[torch.Tensor] = [zeros] * max_len
        for position in range(max_len - 2, -1, -1):
            step = torch.logsumexp(
                transitions.unsqueeze(0)
                + emissions[:, position + 1].unsqueeze(1)
                + suffix_list[position + 1].unsqueeze(1),
                dim=2,
            )
            step_mask = mask[:, position + 1].unsqueeze(1)
            suffix_list[position] = torch.where(step_mask, step, zeros)
        suffix_after = torch.stack(suffix_list, dim=1)

        scores = emissions + suffix_after
        scores_start = scores[:, :1].masked_fill(
            ~allowed_start.view(1, 1, -1), -torch.inf
        )
        if max_len > 1:
            scores = torch.cat(
                (scores_start, scores[:, 1:] + transitions[tags[:, :-1]]), dim=1
            )
        else:
            scores = scores_start

        gold_scores = scores.gather(-1, tags.unsqueeze(-1)).squeeze(-1)
        token_losses = torch.logsumexp(scores, dim=-1) - gold_scores
        return torch.where(mask, token_losses, torch.zeros_like(token_losses))

    @classmethod
    def _sequence_token_nll(
        cls,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> torch.Tensor:
        """Factor exact sequence NLL into gold-label conditional losses.

        Returns:
            One loss for each target tag. Their sum is the sequence NLL.

        Raises:
            ValueError: The target sequence has an invalid BIO start or transition.
        """
        mask = torch.ones((1, tags.shape[0]), dtype=torch.bool, device=tags.device)
        return cls._batched_sequence_token_nll(
            emissions.unsqueeze(0),
            tags.unsqueeze(0),
            mask,
            transitions,
            allowed_start,
        )[0]

    @torch.no_grad()
    def decode(
        self,
        emissions: torch.Tensor,
        word_ids: torch.Tensor,
        o_bias: Sequence[float] | None = None,
        head_index: int | None = None,
    ) -> torch.Tensor:
        """Decode first subtokens with Viterbi and return global label IDs.

        Args:
            emissions: Global label scores with shape [batch, heads, tokens, labels].
            word_ids: OCR word IDs with shape [batch, tokens]. Negative IDs
                identify tokens that have no OCR word.
            head_index: Optional head to decode without processing other heads.
            o_bias: Optional per-head O emission bias override subtracted from
                local O (index 0) emissions.

        Returns:
            Global label IDs with shape [batch, heads, tokens]. Positions that
            are not first subtokens contain O (zero).

        Raises:
            ValueError: Emission and word ID shapes do not align, or o_bias is invalid.
        """
        if emissions.ndim != 4 or word_ids.ndim != 2:
            raise ValueError("Grouped CRF decoding expects [B,H,T,C] and [B,T]")
        if (
            emissions.shape[0] != word_ids.shape[0]
            or emissions.shape[2] != word_ids.shape[1]
        ):
            raise ValueError("CRF emissions and word IDs do not align")

        active_o_bias = (
            self._validate_o_bias(o_bias, len(self.head_label_ids))
            if o_bias is not None
            else self.o_bias
        )
        device = emissions.device
        predictions = torch.zeros(emissions.shape[:3], dtype=torch.long, device=device)
        for head_index, packed in self._pack_word_emissions(
            emissions, word_ids, head_index
        ):
            packed_emissions, packed_mask, rows, columns, _, _ = packed
            if active_o_bias is not None and active_o_bias[head_index] != 0.0:
                packed_emissions[..., 0] -= active_o_bias[head_index]
            lengths_cpu = packed_mask.sum(dim=1).tolist()
            global_ids_tuple = self.head_label_ids[head_index]
            paths = self._batched_viterbi(
                packed_emissions,
                packed_mask,
                lengths_cpu,
                self._scores(head_index),
                self._allowed_starts(head_index),
            )
            flat_global = [global_ids_tuple[tag] for path in paths for tag in path]
            predictions[rows, head_index, columns] = torch.tensor(
                flat_global, dtype=torch.long, device=device
            )
        return predictions

    @staticmethod
    def _batched_viterbi(
        emissions: torch.Tensor,
        mask: torch.Tensor,
        lengths: list[int],
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> list[list[int]]:
        """Return the best local label sequence for each packed batch item."""
        n_seq, max_len, num_labels = emissions.shape
        scores = emissions[:, 0].masked_fill(~allowed_start.unsqueeze(0), -torch.inf)
        backpointers = torch.empty(
            (n_seq, max_len, num_labels), dtype=torch.long, device=emissions.device
        )
        for position in range(1, max_len):
            candidates = scores.unsqueeze(2) + transitions.unsqueeze(0)
            best_scores, best_previous = candidates.max(dim=1)
            next_scores = best_scores + emissions[:, position]
            step_mask = mask[:, position].unsqueeze(1)
            scores = torch.where(step_mask, next_scores, scores)
            backpointers[:, position] = best_previous

        last_tags = scores.argmax(dim=1).tolist()
        bp_cpu = backpointers.cpu().tolist()
        paths: list[list[int]] = []
        for batch_index, seq_len in enumerate(lengths):
            tag = last_tags[batch_index]
            path = [tag]
            seq_bp = bp_cpu[batch_index]
            for position in range(seq_len - 1, 0, -1):
                tag = seq_bp[position][tag]
                path.append(tag)
            path.reverse()
            paths.append(path)
        return paths

    @torch.no_grad()
    def marginals(
        self,
        emissions: torch.Tensor,
        word_ids: torch.Tensor,
        o_bias: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Compute exact token marginal posteriors P(y_t = c | x) on first subtokens.

        Args:
            emissions: Global label scores with shape [batch, heads, tokens, labels].
            word_ids: OCR word IDs with shape [batch, tokens]. Negative IDs
                identify tokens that have no OCR word.
            o_bias: Optional per-head O emission bias override subtracted from
                local O (index 0) emissions.

        Returns:
            Global label probabilities in [0, 1] with shape [batch, heads, tokens, labels].
            Positions that are not first subtokens contain zeros.

        Raises:
            ValueError: Emission and word ID shapes do not align, or o_bias is invalid.
        """
        if emissions.ndim != 4 or word_ids.ndim != 2:
            raise ValueError("Grouped CRF marginals expect [B,H,T,C] and [B,T]")
        if (
            emissions.shape[0] != word_ids.shape[0]
            or emissions.shape[2] != word_ids.shape[1]
        ):
            raise ValueError("CRF emissions and word IDs do not align")

        active_o_bias = (
            self._validate_o_bias(o_bias, len(self.head_label_ids))
            if o_bias is not None
            else self.o_bias
        )
        emissions_fp32 = emissions.float()
        probabilities = torch.zeros_like(emissions_fp32)
        for head_index, packed in self._pack_word_emissions(emissions_fp32, word_ids):
            packed_emissions, packed_mask, rows, columns, row_idx, dst_col = packed
            if active_o_bias is not None and active_o_bias[head_index] != 0.0:
                packed_emissions[..., 0] -= active_o_bias[head_index]
            global_ids = self.get_buffer(f"global_ids_{head_index}")
            local_probs = self._batched_marginals(
                packed_emissions,
                packed_mask,
                self._scores(head_index).float(),
                self._allowed_starts(head_index),
            )
            probabilities[
                rows.unsqueeze(1),
                head_index,
                columns.unsqueeze(1),
                global_ids.unsqueeze(0),
            ] = local_probs[row_idx, dst_col]
        return probabilities

    def _pack_word_emissions(
        self,
        emissions: torch.Tensor,
        word_ids: torch.Tensor,
        selected_head: int | None = None,
    ) -> Iterator[tuple[int, _PackedHead]]:
        """Yield one head at a time with indices for scattering to source tokens."""
        if word_ids.shape[1] == 0:
            return
        word_ids = word_ids.to(emissions.device)
        first_subtoken = word_ids.ge(0)
        first_subtoken[:, 1:] &= word_ids[:, 1:] != word_ids[:, :-1]
        lengths = first_subtoken.sum(dim=1)
        active_rows = lengths.nonzero(as_tuple=True)[0]
        if active_rows.numel() == 0:
            return
        active_mask = first_subtoken[active_rows]
        lengths = lengths[active_rows]
        max_len = int(lengths.max())
        row_idx, columns = active_mask.nonzero(as_tuple=True)
        dst_col = active_mask.long().cumsum(dim=1)[row_idx, columns] - 1
        packed_mask = torch.arange(max_len, device=emissions.device) < lengths[:, None]
        rows = active_rows[row_idx]
        heads = (
            range(len(self.head_label_ids))
            if selected_head is None
            else [selected_head]
        )
        for head_index in heads:
            global_ids = self.get_buffer(f"global_ids_{head_index}")
            values = emissions[rows, head_index, columns].index_select(-1, global_ids)
            packed = values.new_zeros((lengths.shape[0], max_len, global_ids.numel()))
            packed[row_idx, dst_col] = values
            yield (
                head_index,
                _PackedHead(packed, packed_mask, rows, columns, row_idx, dst_col),
            )

    @staticmethod
    def _batched_marginals(
        emissions: torch.Tensor,
        mask: torch.Tensor,
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> torch.Tensor:
        """Compute forward-backward marginal posteriors for packed sequences."""
        n_seq, max_len, num_labels = emissions.shape
        zeros = emissions.new_zeros((n_seq, num_labels))

        alpha_list: list[torch.Tensor] = [zeros] * max_len
        alpha_list[0] = emissions[:, 0].masked_fill(
            ~allowed_start.unsqueeze(0), -torch.inf
        )
        for position in range(1, max_len):
            step = (
                torch.logsumexp(
                    alpha_list[position - 1].unsqueeze(2) + transitions.unsqueeze(0),
                    dim=1,
                )
                + emissions[:, position]
            )
            step_mask = mask[:, position].unsqueeze(1)
            alpha_list[position] = torch.where(
                step_mask, step, alpha_list[position - 1]
            )

        beta_list: list[torch.Tensor] = [zeros] * max_len
        for position in range(max_len - 2, -1, -1):
            step = torch.logsumexp(
                transitions.unsqueeze(0)
                + emissions[:, position + 1].unsqueeze(1)
                + beta_list[position + 1].unsqueeze(1),
                dim=2,
            )
            step_mask = mask[:, position + 1].unsqueeze(1)
            beta_list[position] = torch.where(step_mask, step, zeros)

        log_unnormalized = torch.stack(alpha_list, dim=1) + torch.stack(
            beta_list, dim=1
        )
        posteriors = log_unnormalized.softmax(dim=-1)
        return torch.where(mask.unsqueeze(-1), posteriors, torch.zeros_like(posteriors))


def line_item_span_bias(bias: tuple[float, ...] | None) -> tuple[float, ...] | None:
    """Return a marginal override only when a line-item bias is negative."""
    if bias is None or all(value >= 0.0 for value in bias):
        return None
    return tuple(max(0.0, value) for value in bias)


def span_marginals(
    crf: GroupedBIOCRF | None,
    logits: torch.Tensor,
    word_ids: torch.Tensor,
    *,
    line_items: bool,
) -> torch.Tensor | None:
    """Keep the negative line-item bias in decoding only."""
    if crf is None:
        return None
    if line_items and (bias := line_item_span_bias(crf.o_bias)) is not None:
        return crf.marginals(logits, word_ids, o_bias=bias)
    return crf.marginals(logits, word_ids)
