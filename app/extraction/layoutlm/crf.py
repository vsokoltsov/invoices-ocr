"""Linear-chain BIO CRF for grouped LayoutLM heads."""

import torch
from torch import nn


class GroupedBIOCRF(nn.Module):
    """Learn one constrained linear-chain CRF for each grouped output head."""

    def __init__(
        self, head_label_ids: list[list[int]], id2label: dict[int, str]
    ) -> None:
        """Create transition scores and masks for each head's local BIO labels.

        Args:
            head_label_ids: Global label IDs in local head order.
            id2label: Global label ID to BIO tag mapping.

        Raises:
            ValueError: A head has no labels, or no heads are supplied.
        """
        super().__init__()
        if not head_label_ids or any(not ids for ids in head_label_ids):
            raise ValueError("Every CRF head must contain labels")
        self.head_label_ids = tuple(tuple(ids) for ids in head_label_ids)
        self.transitions = nn.ParameterList()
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
            self.transitions.append(nn.Parameter(torch.zeros(len(ids), len(ids))))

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

    def negative_log_likelihood(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        class_weights: list[torch.Tensor | None] | None = None,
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
        head_losses: list[torch.Tensor] = []
        for head_index, global_ids in enumerate(self.head_label_ids):
            local_emissions = emissions[:, head_index].index_select(
                -1, torch.tensor(global_ids, device=emissions.device)
            )
            global_to_local = torch.full(
                (emissions.shape[-1],), -1, dtype=torch.long, device=emissions.device
            )
            global_to_local[torch.tensor(global_ids, device=emissions.device)] = (
                torch.arange(len(global_ids), device=emissions.device)
            )
            sequences: list[torch.Tensor] = []
            for batch_index in range(labels.shape[0]):
                active = labels[batch_index, head_index] != ignore_index
                if not active.any():
                    continue
                target = labels[batch_index, head_index, active]
                local_target = global_to_local[target]
                if (local_target < 0).any():
                    raise ValueError("A CRF target does not belong to its head")
                token_losses = self._sequence_token_nll(
                    local_emissions[batch_index, active],
                    local_target,
                    self._scores(head_index),
                    self._allowed_starts(head_index),
                )
                weight = (
                    class_weights[head_index] if class_weights is not None else None
                )
                if weight is not None:
                    token_losses = token_losses * weight[target]
                sequences.append(token_losses.sum())
            if sequences:
                head_losses.append(torch.stack(sequences).mean())
        if not head_losses:
            return emissions.reshape(-1)[:0].sum()
        return torch.stack(head_losses).sum()

    @staticmethod
    def _sequence_token_nll(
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
        if not allowed_start[tags[0]]:
            raise ValueError("A CRF sequence must start with O or B")
        if len(tags) > 1 and not torch.isfinite(transitions[tags[:-1], tags[1:]]).all():
            raise ValueError("A CRF sequence contains an invalid BIO transition")

        suffix_after = [torch.zeros_like(emissions[0]) for _ in tags]
        for position in range(len(tags) - 2, -1, -1):
            suffix_after[position] = torch.logsumexp(
                transitions
                + emissions[position + 1][None, :]
                + suffix_after[position + 1][None, :],
                dim=1,
            )

        token_losses = []
        for position, tag in enumerate(tags):
            scores = emissions[position] + suffix_after[position]
            if position == 0:
                scores = scores.masked_fill(~allowed_start, -torch.inf)
            else:
                scores = scores + transitions[tags[position - 1]]
            token_losses.append(torch.logsumexp(scores, dim=0) - scores[tag])
        return torch.stack(token_losses)

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
        """Decode first subtokens with Viterbi and return global label IDs.

        Args:
            emissions: Global label scores with shape [batch, heads, tokens, labels].
            word_ids: OCR word IDs with shape [batch, tokens]. Negative IDs
                identify tokens that have no OCR word.

        Returns:
            Global label IDs with shape [batch, heads, tokens]. Positions that
            are not first subtokens contain O (zero).

        Raises:
            ValueError: Emission and word ID shapes do not align.
        """
        if emissions.ndim != 4 or word_ids.ndim != 2:
            raise ValueError("Grouped CRF decoding expects [B,H,T,C] and [B,T]")
        if (
            emissions.shape[0] != word_ids.shape[0]
            or emissions.shape[2] != word_ids.shape[1]
        ):
            raise ValueError("CRF emissions and word IDs do not align")
        word_ids = word_ids.to(emissions.device)
        predictions = torch.zeros(
            emissions.shape[:3], dtype=torch.long, device=emissions.device
        )
        for batch_index, row in enumerate(word_ids):
            first_subtoken = row.ge(0) & torch.cat(
                (
                    torch.ones(1, dtype=torch.bool, device=row.device),
                    row[1:] != row[:-1],
                )
            )
            positions = first_subtoken.nonzero(as_tuple=False).flatten()
            if not len(positions):
                continue
            for head_index, global_ids in enumerate(self.head_label_ids):
                local_emissions = emissions[batch_index, head_index].index_select(
                    -1, torch.tensor(global_ids, device=emissions.device)
                )[positions]
                path = self._viterbi(
                    local_emissions,
                    self._scores(head_index),
                    self._allowed_starts(head_index),
                )
                predictions[batch_index, head_index, positions] = torch.tensor(
                    [global_ids[index] for index in path], device=emissions.device
                )
        return predictions

    @staticmethod
    def _viterbi(
        emissions: torch.Tensor,
        transitions: torch.Tensor,
        allowed_start: torch.Tensor,
    ) -> list[int]:
        """Return the best local label sequence under transition scores."""
        scores = emissions[0].masked_fill(~allowed_start, -torch.inf)
        backpointers: list[torch.Tensor] = []
        for position in range(1, len(emissions)):
            candidates = scores[:, None] + transitions
            best_scores, best_previous = candidates.max(dim=0)
            scores = best_scores + emissions[position]
            backpointers.append(best_previous)
        tag = int(scores.argmax())
        path = [tag]
        for backpointer in reversed(backpointers):
            tag = int(backpointer[tag])
            path.append(tag)
        path.reverse()
        return path
