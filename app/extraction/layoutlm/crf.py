"""Linear-chain BIO CRF for grouped LayoutLM heads."""

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from typing import NamedTuple

import torch
from torch import nn


class _PackedHead(NamedTuple):
    """Hold packed scores and the indices needed to recover source positions."""

    emissions: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor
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
        packed_heads = list(self._pack_word_emissions(emissions, word_ids, head_index))
        return self._decode_packed_heads(
            packed_heads,
            active_o_bias,
            shape=emissions.shape[:3],
            device=emissions.device,
        )

    def _decode_packed_heads(
        self,
        packed_heads: Sequence[tuple[int, _PackedHead]],
        o_bias: Sequence[float] | None,
        *,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Decode all packed heads with one bulk device transfer."""
        if not packed_heads:
            return torch.zeros(shape, dtype=torch.long, device=device)
        max_len = max(packed.emissions.shape[1] for _, packed in packed_heads)
        max_labels = max(packed.emissions.shape[-1] for _, packed in packed_heads)
        last_tags_list: list[torch.Tensor] = []
        backpointers_list: list[torch.Tensor] = []
        for head_index, packed in packed_heads:
            packed_emissions = packed.emissions
            if o_bias is not None and o_bias[head_index] != 0.0:
                packed_emissions = packed_emissions.clone()
                packed_emissions[..., 0] -= o_bias[head_index]
            last_tags, backpointers = self._viterbi_tables(
                packed_emissions,
                packed.mask,
                packed.lengths,
                self._scores(head_index),
                self._allowed_starts(head_index),
            )
            if (
                backpointers.shape[1] != max_len - 1
                or backpointers.shape[-1] != max_labels
            ):
                padded = backpointers.new_zeros(
                    (backpointers.shape[0], max_len - 1, max_labels)
                )
                padded[:, : backpointers.shape[1], : backpointers.shape[-1]] = (
                    backpointers
                )
                backpointers = padded
            last_tags_list.append(last_tags)
            backpointers_list.append(backpointers)

        lengths = packed_heads[0][1].lengths
        rows = packed_heads[0][1].source_rows
        columns = packed_heads[0][1].source_columns
        num_heads = len(packed_heads)
        n_seq = lengths.numel()
        stacked_last_tags = torch.stack(last_tags_list, dim=0)
        stacked_backpointers = torch.stack(backpointers_list, dim=0)
        n_last_tags = stacked_last_tags.numel()
        transferred = torch.cat(
            (
                lengths.reshape(-1),
                stacked_last_tags.reshape(-1),
                stacked_backpointers.reshape(-1),
                rows.reshape(-1),
                columns.reshape(-1),
            )
        ).cpu()
        lengths_cpu = transferred[:n_seq]
        tags_end = n_seq + n_last_tags
        last_tags_cpu = transferred[n_seq:tags_end].view(num_heads, n_seq)
        backpointers_end = tags_end + stacked_backpointers.numel()
        backpointers_cpu = transferred[tags_end:backpointers_end].view(
            num_heads, n_seq, max_len - 1, max_labels
        )
        rows_cpu = transferred[backpointers_end : backpointers_end + rows.numel()]
        columns_cpu = transferred[backpointers_end + rows.numel() :]

        predictions = torch.zeros(shape, dtype=torch.long)
        for head_position, (head_index, _) in enumerate(packed_heads):
            paths = self._batched_viterbi(
                backpointers_cpu[head_position],
                last_tags_cpu[head_position],
                lengths_cpu,
            )
            global_ids = self.head_label_ids[head_index]
            flat_global = [global_ids[tag] for path in paths for tag in path]
            predictions[rows_cpu, head_index, columns_cpu] = torch.tensor(
                flat_global, dtype=torch.long
            )
        return predictions.to(device)

    @staticmethod
    def _scan_max_plus(potentials: torch.Tensor) -> torch.Tensor:
        """Compute inclusive max-plus prefix products of square matrices."""
        _, steps, _, _ = potentials.shape
        prefixes = potentials
        offset = 1
        while offset < steps:
            combined = (
                (
                    prefixes[:, :-offset].unsqueeze(-1)
                    + prefixes[:, offset:].unsqueeze(-3)
                )
                .max(dim=-2)
                .values
            )
            prefixes = torch.cat((prefixes[:, :offset], combined), dim=1)
            offset *= 2
        return prefixes

    @staticmethod
    def _scan_log_semiring(potentials: torch.Tensor) -> torch.Tensor:
        """Compute inclusive log-semiring prefix products of square matrices."""
        _, steps, _, _ = potentials.shape
        prefixes = potentials
        offset = 1
        while offset < steps:
            combined = torch.logsumexp(
                prefixes[:, :-offset].unsqueeze(-1)
                + prefixes[:, offset:].unsqueeze(-3),
                dim=-2,
            )
            prefixes = torch.cat((prefixes[:, :offset], combined), dim=1)
            offset *= 2
        return prefixes

    @staticmethod
    def _scan_potentials(
        emissions: torch.Tensor,
        mask: torch.Tensor,
        transitions: torch.Tensor,
        identity: torch.Tensor,
    ) -> torch.Tensor:
        """Build transition-plus-emission matrices with identity padding."""
        potentials = transitions.unsqueeze(0).unsqueeze(0) + emissions[:, 1:].unsqueeze(
            2
        )
        return torch.where(mask[:, 1:, None, None], potentials, identity)

    @staticmethod
    def _max_plus_identity(num_labels: int, reference: torch.Tensor) -> torch.Tensor:
        """Return the max-plus identity matrix on the reference device."""
        identity = torch.zeros(
            (num_labels, num_labels), dtype=reference.dtype, device=reference.device
        )
        return identity.masked_fill(
            ~torch.eye(num_labels, dtype=torch.bool, device=reference.device),
            -torch.inf,
        )

    @staticmethod
    def _log_semiring_identity(
        num_labels: int, reference: torch.Tensor
    ) -> torch.Tensor:
        """Return the log-semiring identity matrix on the reference device."""
        identity = torch.zeros(
            (num_labels, num_labels), dtype=reference.dtype, device=reference.device
        )
        return identity.masked_fill(
            ~torch.eye(num_labels, dtype=torch.bool, device=reference.device),
            -torch.inf,
        )

    @staticmethod
    def _viterbi_tables(
        emissions: torch.Tensor,
        mask: torch.Tensor,
        lengths: torch.Tensor,
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute last tags and backpointers for packed sequences on device."""
        n_seq, max_len, num_labels = emissions.shape
        start = emissions[:, 0].masked_fill(~allowed_start.unsqueeze(0), -torch.inf)
        if max_len == 1:
            all_scores = start.unsqueeze(1)
            backpointers = torch.empty(
                (n_seq, 0, num_labels), dtype=torch.long, device=emissions.device
            )
        else:
            identity = GroupedBIOCRF._max_plus_identity(num_labels, emissions)
            potentials = GroupedBIOCRF._scan_potentials(
                emissions, mask, transitions, identity
            )
            prefixes = GroupedBIOCRF._scan_max_plus(potentials)
            prefix_scores = (start[:, None, :, None] + prefixes).max(dim=2).values
            all_scores = torch.cat((start.unsqueeze(1), prefix_scores), dim=1)
            backpointers = (
                all_scores[:, :-1].unsqueeze(3)
                + transitions.view(1, 1, num_labels, num_labels)
            ).argmax(dim=2)

        rows = torch.arange(n_seq, device=emissions.device)
        last_tags = all_scores[rows, lengths - 1].argmax(dim=1)
        return last_tags, backpointers

    @staticmethod
    def _batched_viterbi(
        backpointers: torch.Tensor,
        last_tags: torch.Tensor,
        lengths: torch.Tensor,
    ) -> list[list[int]]:
        """Backtrack local tag paths over zero-copy views of CPU tensors."""
        lengths_np = lengths.detach().numpy()
        last_tags_np = last_tags.detach().numpy()
        backpointers_np = backpointers.detach().numpy()
        paths: list[list[int]] = []
        for batch_index in range(last_tags_np.shape[0]):
            seq_len = int(lengths_np[batch_index])
            tag = int(last_tags_np[batch_index])
            path = [tag]
            for position in range(seq_len - 1, 0, -1):
                tag = int(backpointers_np[batch_index, position - 1, tag])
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
            packed_emissions, packed_mask, _, rows, columns, row_idx, dst_col = packed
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

    @torch.no_grad()
    def decode_and_marginals(
        self,
        emissions: torch.Tensor,
        word_ids: torch.Tensor,
        *,
        decode_o_bias: Sequence[float] | None = None,
        marginal_o_bias: Sequence[float] | None = None,
        phase_context: Callable[[str], AbstractContextManager[None]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode paths and marginals while packing each head's words once.

        Args:
            emissions: Global label scores with shape [batch, heads, tokens, labels].
            word_ids: OCR word IDs with shape [batch, tokens].
            decode_o_bias: Optional per-head O emission bias for decoding.
            marginal_o_bias: Optional per-head O emission bias for marginals.
            phase_context: Optional factory for timing decode and marginal phases.

        Returns:
            Decoded global label IDs and global marginal probabilities.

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

        decode_bias = (
            self._validate_o_bias(decode_o_bias, len(self.head_label_ids))
            if decode_o_bias is not None
            else self.o_bias
        )
        marginal_bias = (
            self._validate_o_bias(marginal_o_bias, len(self.head_label_ids))
            if marginal_o_bias is not None
            else self.o_bias
        )
        emissions_fp32 = emissions.float()
        device = emissions.device
        predictions = torch.zeros(emissions.shape[:3], dtype=torch.long, device=device)
        probabilities = torch.zeros_like(emissions_fp32)
        packed_heads: list[tuple[int, _PackedHead]] = []

        def run_decode() -> None:
            nonlocal predictions
            packed_heads.extend(self._pack_word_emissions(emissions_fp32, word_ids))
            predictions = self._decode_packed_heads(
                packed_heads,
                decode_bias,
                shape=emissions.shape[:3],
                device=device,
            )

        def run_marginals() -> None:
            for head_index, packed in packed_heads:
                packed_mask = packed.mask
                packed_emissions = packed.emissions
                if marginal_bias is not None and marginal_bias[head_index] != 0.0:
                    packed_emissions = packed_emissions.clone()
                    packed_emissions[..., 0] -= marginal_bias[head_index]
                global_ids = self.get_buffer(f"global_ids_{head_index}")
                local_probs = self._batched_marginals(
                    packed_emissions,
                    packed_mask,
                    self._scores(head_index).float(),
                    self._allowed_starts(head_index),
                )
                probabilities[
                    packed.source_rows.unsqueeze(1),
                    head_index,
                    packed.source_columns.unsqueeze(1),
                    global_ids.unsqueeze(0),
                ] = local_probs[packed.packed_rows, packed.packed_columns]

        if phase_context is None:
            run_decode()
            run_marginals()
        else:
            with phase_context("decode"):
                run_decode()
            with phase_context("span_marginals"):
                run_marginals()
        return predictions, probabilities

    def _pack_word_emissions(
        self,
        emissions: torch.Tensor,
        word_ids: torch.Tensor,
        selected_head: int | None = None,
    ) -> Iterator[tuple[int, _PackedHead]]:
        """Yield one head at a time with indices for scattering to source tokens."""
        if word_ids.shape[1] == 0:
            return
        if word_ids.device != emissions.device:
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
                _PackedHead(
                    packed,
                    packed_mask,
                    lengths,
                    rows,
                    columns,
                    row_idx,
                    dst_col,
                ),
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
        start = emissions[:, 0].masked_fill(~allowed_start.unsqueeze(0), -torch.inf)
        if max_len == 1:
            posteriors = start.softmax(dim=-1).unsqueeze(1)
            return torch.where(
                mask.unsqueeze(-1), posteriors, torch.zeros_like(posteriors)
            )

        identity = GroupedBIOCRF._log_semiring_identity(num_labels, emissions)
        potentials = GroupedBIOCRF._scan_potentials(
            emissions, mask, transitions, identity
        )
        reverse_potentials = potentials.flip(1).transpose(-1, -2)
        scanned = GroupedBIOCRF._scan_log_semiring(
            torch.cat((potentials, reverse_potentials), dim=0)
        )
        forward_prefixes = scanned[:n_seq]
        reverse_prefixes = scanned[n_seq:]

        alpha_rest = (start[:, None, :, None] + forward_prefixes).logsumexp(dim=2)
        alpha = torch.cat((start.unsqueeze(1), alpha_rest), dim=1)

        suffixes = reverse_prefixes.transpose(-1, -2).flip(1)
        beta = torch.cat((suffixes.logsumexp(dim=-1), zeros.unsqueeze(1)), dim=1)

        log_unnormalized = alpha + beta
        posteriors = log_unnormalized.softmax(dim=-1)
        return torch.where(mask.unsqueeze(-1), posteriors, torch.zeros_like(posteriors))


def line_item_span_bias(bias: tuple[float, ...] | None) -> tuple[float, ...] | None:
    """Return a marginal override only when a line-item bias is negative."""
    if bias is None or all(value >= 0.0 for value in bias):
        return None
    return tuple(max(0.0, value) for value in bias)


def span_marginal_bias(
    crf: GroupedBIOCRF | None, *, line_items: bool
) -> tuple[float, ...] | None:
    """Return a marginal override only when a line-item bias is negative."""
    if crf is None:
        return None
    if line_items:
        return line_item_span_bias(crf.o_bias)
    return None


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
    bias = span_marginal_bias(crf, line_items=line_items)
    if bias is None:
        return crf.marginals(logits, word_ids)
    return crf.marginals(logits, word_ids, o_bias=bias)
