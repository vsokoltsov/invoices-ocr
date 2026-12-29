import copy
from itertools import product

import pytest
import torch

from app.extraction.layoutlm.crf import GroupedBIOCRF


def test_grouped_crf_nll_matches_enumerated_valid_sequences():
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {
            0: "O",
            1: "B-NAME",
            2: "I-NAME",
            3: "B-ADDRESS",
            4: "I-ADDRESS",
        },
    )
    emissions = torch.tensor(
        [
            [
                [
                    [0.1, 0.3, 0.7, -9.0, -9.0],
                    [0.2, 0.6, 0.4, -9.0, -9.0],
                    [0.1, 0.2, 0.8, -9.0, -9.0],
                ],
                [
                    [-9.0, -9.0, -9.0, -1.0, -2.0],
                    [-9.0, -9.0, -9.0, -1.0, -2.0],
                    [-9.0, -9.0, -9.0, -1.0, -2.0],
                ],
            ]
        ],
        requires_grad=True,
    )
    labels = torch.tensor([[[0, 1, 2], [-100, -100, -100]]])
    actual = crf.negative_log_likelihood(emissions, labels)

    local = emissions[0, 0, :, [0, 1, 2]]
    valid_paths = [
        path
        for path in product(range(3), repeat=3)
        if path[0] != 2
        and all(
            not (next_tag == 2 and previous == 0)
            for previous, next_tag in zip(path, path[1:])
        )
    ]
    path_scores = torch.stack(
        [local[range(3), list(path)].sum() for path in valid_paths]
    )
    expected = (
        torch.logsumexp(path_scores, dim=0) - local[range(3), [0, 1, 2]].sum()
    ) / 3.0

    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert emissions.grad is not None
    assert torch.isfinite(emissions.grad).all()


def test_grouped_crf_empty_batch_returns_differentiable_zero():
    crf = GroupedBIOCRF([[0, 1, 2]], {0: "O", 1: "B-NAME", 2: "I-NAME"})
    emissions = torch.randn(2, 1, 3, 3, requires_grad=True)
    labels = torch.full((2, 1, 3), -100)

    loss = crf.negative_log_likelihood(emissions, labels)
    loss.backward()

    assert loss.item() == 0
    assert emissions.grad is not None


def test_grouped_crf_weights_each_gold_token_conditional_loss():
    crf = GroupedBIOCRF([[0, 1, 2]], {0: "O", 1: "B-NAME", 2: "I-NAME"})
    emissions = torch.tensor([[[[0.1, 0.7, 0.2], [0.2, 0.6, 0.1]]]])
    labels = torch.tensor([[[0, 1]]])
    token_losses = crf._sequence_token_nll(
        emissions[0, 0],
        labels[0, 0],
        crf._scores(0),
        crf._allowed_starts(0),
    )

    unweighted = crf.negative_log_likelihood(emissions, labels)
    all_one = crf.negative_log_likelihood(
        emissions, labels, class_weights=[torch.ones(3)]
    )
    weighted = crf.negative_log_likelihood(
        emissions, labels, class_weights=[torch.tensor([0.5, 1.0, 1.0])]
    )

    torch.testing.assert_close(all_one, unweighted)
    torch.testing.assert_close(
        weighted, (token_losses[0] * 0.5 + token_losses[1]) / 2.0
    )
    assert float(weighted.detach()) != pytest.approx(float(unweighted.detach()) * 0.75)


def test_grouped_crf_viterbi_blocks_invalid_bio_transitions():
    crf = GroupedBIOCRF(
        [[0, 1, 2, 3, 4]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )
    emissions = torch.full((1, 1, 4, 5), -5.0)
    emissions[0, 0, :, 2] = 9.0
    emissions[0, 0, 1, 0] = 8.0
    emissions[0, 0, 2, 4] = 10.0
    word_ids = torch.tensor([[-1, 0, 1, 2]])

    decoded = crf.decode(emissions, word_ids)[0, 0, 1:].tolist()
    labels = ["O", "B-NAME", "I-NAME", "B-ADDRESS", "I-ADDRESS"]
    decoded_tags = [labels[index] for index in decoded]
    assert decoded_tags[0] != "I-NAME"
    for previous, current in zip(decoded_tags, decoded_tags[1:]):
        if current.startswith("I-"):
            assert previous in {"B-" + current[2:], "I-" + current[2:]}


@pytest.mark.parametrize(
    "word_ids,expected",
    [
        (torch.tensor([[-1, 0, 0, 1, -1]]), 2),
        (torch.tensor([[-1, -1, -1, -1, -1]]), 0),
    ],
)
def test_grouped_crf_decodes_only_first_subtokens(word_ids, expected):
    crf = GroupedBIOCRF([[0, 1, 2]], {0: "O", 1: "B-NAME", 2: "I-NAME"})
    emissions = torch.randn(1, 1, word_ids.shape[1], 3)
    decoded = crf.decode(emissions, word_ids)[0, 0]
    positions = word_ids[0].ge(0) & torch.cat(
        (torch.ones(1, dtype=torch.bool), word_ids[0, 1:] != word_ids[0, :-1])
    )
    assert decoded[positions].numel() == expected


def test_field_window_scores_the_label_selected_by_crf():
    from app.extraction.layoutlm.field_window import FieldWindow

    logits = torch.tensor([[[[0.0, 1.0, 4.0]]]])
    targets = torch.tensor([[[1]]])
    decoded = torch.tensor([[[1]]])

    window = next(FieldWindow.from_batch(logits, targets, predictions=decoded))

    assert window.predictions.tolist() == [1]
    assert window.confidence.item() == pytest.approx(
        torch.softmax(logits, -1)[0, 0, 0, 1].item()
    )
    assert window.confidence.item() < torch.softmax(logits, -1).max().item()


def test_grouped_crf_batched_ragged_nll_grads_and_decode_match_single_sample():
    torch.manual_seed(7)
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )
    with torch.no_grad():
        for param in crf.transitions:
            param.normal_(0.0, 0.3)

    emissions = torch.randn(4, 2, 6, 5, requires_grad=True)
    # Mix full-ignore, length-1, and ragged multi-token rows with non-contiguous -100.
    labels = torch.tensor(
        [
            [[-100, -100, -100, -100, -100, -100], [-100, 0, -100, 3, 4, -100]],
            [[0, -100, -100, -100, -100, -100], [-100, -100, -100, -100, -100, -100]],
            [[-100, 1, -100, 2, 0, -100], [3, 4, -100, 0, -100, 3]],
            [[0, 1, 2, 1, -100, 0], [-100, 0, -100, -100, -100, -100]],
        ]
    )
    weights = [
        torch.tensor([0.45, 1.0, 1.0, 1.0, 1.0]),
        torch.tensor([0.60, 1.0, 1.0, 1.0, 1.0]),
    ]

    batched_loss = crf.negative_log_likelihood(emissions, labels, class_weights=weights)
    batched_loss.backward()
    assert emissions.grad is not None
    batched_em_grad = emissions.grad.clone()
    batched_tr_grads = [
        param.grad.clone() for param in crf.transitions if param.grad is not None
    ]
    assert len(batched_tr_grads) == len(crf.transitions)

    # Reference: average single-sample losses per head.
    emissions_ref = emissions.detach().clone().requires_grad_(True)
    crf.zero_grad()
    ref_head_losses = []
    for head_index in range(2):
        sample_losses = []
        for batch_index in range(4):
            row_labels = labels[
                batch_index : batch_index + 1, head_index : head_index + 1
            ]
            if (row_labels == -100).all():
                continue
            full_labels = torch.full((1, 2, 6), -100, dtype=torch.long)
            full_labels[:, head_index] = row_labels[:, 0]
            sample_losses.append(
                crf.negative_log_likelihood(
                    emissions_ref[batch_index : batch_index + 1],
                    full_labels,
                    class_weights=weights,
                )
            )
        ref_head_losses.append(torch.stack(sample_losses).mean())
    ref_loss = torch.stack(ref_head_losses).sum()
    ref_loss.backward()

    torch.testing.assert_close(batched_loss, ref_loss)
    torch.testing.assert_close(batched_em_grad, emissions_ref.grad)
    for actual_grad, param in zip(batched_tr_grads, crf.transitions):
        torch.testing.assert_close(actual_grad, param.grad)

    # Batched Viterbi decode matches single-sample decode across ragged word_ids.
    word_ids = torch.tensor(
        [
            [-1, -1, -1, -1, -1, -1],
            [-1, 0, 0, -1, -1, -1],
            [0, 0, 1, 2, 2, -1],
            [-1, 0, 1, 2, 3, 4],
        ]
    )
    batched_decoded = crf.decode(emissions.detach(), word_ids)
    single_decoded = torch.cat(
        [
            crf.decode(emissions.detach()[i : i + 1], word_ids[i : i + 1])
            for i in range(4)
        ],
        dim=0,
    )
    assert torch.equal(batched_decoded, single_decoded)


@pytest.mark.parametrize(
    "bad_labels,message",
    [
        (torch.tensor([[[2, 0, -100]]]), "start with O or B"),
        (torch.tensor([[[0, 2, -100]]]), "invalid BIO transition"),
        (torch.tensor([[[0, 3, -100]]]), "does not belong to its head"),
    ],
)
def test_grouped_crf_rejects_invalid_sequences(bad_labels, message):
    crf = GroupedBIOCRF(
        [[0, 1, 2]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-OTHER"},
    )
    emissions = torch.zeros(1, 1, 3, 4)
    with pytest.raises(ValueError, match=message):
        crf.negative_log_likelihood(emissions, bad_labels)


def test_grouped_crf_marginals_match_enumerated_valid_sequences():
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )
    with torch.no_grad():
        crf.transitions[0].copy_(
            torch.tensor([[0.2, 0.1, -0.5], [-0.1, 0.0, 0.4], [0.3, -0.2, 0.5]])
        )
    emissions = torch.randn(1, 2, 5, 5)
    # Positions 1, 3, 4 are first subtokens (position 2 is a continuation subtoken).
    word_ids = torch.tensor([[-1, 0, 0, 1, 2]])
    marginals = crf.marginals(emissions, word_ids)

    # Non-first-subtoken positions contain zeros.
    assert torch.all(marginals[0, :, [0, 2], :] == 0)

    local_em = emissions[0, 0, [1, 3, 4]][:, [0, 1, 2]]
    trans = crf._scores(0)
    valid_paths = [
        path
        for path in product(range(3), repeat=3)
        if path[0] != 2
        and all(
            not (next_tag == 2 and previous == 0)
            for previous, next_tag in zip(path, path[1:])
        )
    ]
    path_scores = torch.stack(
        [
            local_em[range(3), list(path)].sum()
            + trans[path[0], path[1]]
            + trans[path[1], path[2]]
            for path in valid_paths
        ]
    )
    path_probs = path_scores.softmax(dim=0)
    expected = torch.zeros((3, 3))
    for path, prob in zip(valid_paths, path_probs):
        for pos, tag in enumerate(path):
            expected[pos, tag] += prob

    actual = marginals[0, 0, [1, 3, 4]][:, [0, 1, 2]]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(dim=-1), torch.ones(3))


def test_grouped_crf_o_bias_shifts_decode_and_marginals_away_from_o():
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
        o_bias=(1.5, 0.0),
    )
    emissions = torch.tensor(
        [
            [
                [[1.0, 0.2, -5.0, -9.0, -9.0], [1.0, 0.1, 0.3, -9.0, -9.0]],
                [[1.0, -9.0, -9.0, 0.2, -5.0], [1.0, -9.0, -9.0, 0.1, 0.3]],
            ]
        ]
    )
    word_ids = torch.tensor([[0, 1]])

    unbiased_decode = crf.decode(emissions, word_ids, o_bias=(0.0, 0.0))
    biased_decode = crf.decode(emissions, word_ids)
    assert unbiased_decode[0, 0].tolist() == [0, 0]
    assert biased_decode[0, 0].tolist() == [1, 2]
    assert biased_decode[0, 1].tolist() == [0, 0]

    unbiased_marginals = crf.marginals(emissions, word_ids, o_bias=(0.0, 0.0))
    biased_marginals = crf.marginals(emissions, word_ids)
    adjusted = emissions.clone()
    adjusted[:, 0, :, 0] -= 1.5
    torch.testing.assert_close(
        biased_marginals,
        crf.marginals(adjusted, word_ids, o_bias=(0.0, 0.0)),
    )
    assert biased_marginals[0, 0, 0, 0] < unbiased_marginals[0, 0, 0, 0]
    assert biased_marginals[0, 0, 0, 1] > unbiased_marginals[0, 0, 0, 1]
    torch.testing.assert_close(biased_marginals[0, 1], unbiased_marginals[0, 1])

    override_decode = crf.decode(emissions, word_ids, o_bias=(0.0, 1.5))
    assert override_decode[0, 0].tolist() == [0, 0]
    assert override_decode[0, 1].tolist() == [3, 4]


@pytest.mark.parametrize("bad_o_bias", [(0.1,), (0.1, float("nan"))])
def test_grouped_crf_rejects_invalid_o_bias(bad_o_bias):
    with pytest.raises(ValueError, match="o_bias"):
        GroupedBIOCRF(
            [[0, 1, 2], [0, 3, 4]],
            {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
            o_bias=bad_o_bias,
        )


def _sequential_decode(crf, emissions, word_ids, o_bias):
    """Reference Viterbi implementation with sequential token loops."""
    active_bias = (
        crf._validate_o_bias(o_bias, len(crf.head_label_ids))
        if o_bias is not None
        else crf.o_bias
    )
    predictions = torch.zeros(emissions.shape[:3], dtype=torch.long)
    for head_index, packed in crf._pack_word_emissions(emissions, word_ids):
        packed_emissions, mask, _, rows, columns, _, _ = packed
        if active_bias is not None and active_bias[head_index] != 0.0:
            packed_emissions = packed_emissions.clone()
            packed_emissions[..., 0] -= active_bias[head_index]
        transitions = crf._scores(head_index)
        allowed_start = crf._allowed_starts(head_index)
        n_seq, max_len, num_labels = packed_emissions.shape
        scores = packed_emissions[:, 0].masked_fill(
            ~allowed_start.unsqueeze(0), -torch.inf
        )
        backpointers = torch.empty((n_seq, max_len, num_labels), dtype=torch.long)
        for position in range(1, max_len):
            best_scores, best_previous = (
                scores.unsqueeze(2) + transitions.unsqueeze(0)
            ).max(dim=1)
            next_scores = best_scores + packed_emissions[:, position]
            scores = torch.where(mask[:, position].unsqueeze(1), next_scores, scores)
            backpointers[:, position] = best_previous
        last_tags = scores.argmax(dim=1).tolist()
        bp_cpu = backpointers.cpu().tolist()
        paths = []
        for batch_index in range(n_seq):
            seq_len = int(mask[batch_index].sum())
            tag = last_tags[batch_index]
            path = [tag]
            for position in range(seq_len - 1, 0, -1):
                tag = bp_cpu[batch_index][position][tag]
                path.append(tag)
            path.reverse()
            paths.append(path)
        flat_global = [
            crf.head_label_ids[head_index][tag] for path in paths for tag in path
        ]
        predictions[rows, head_index, columns] = torch.tensor(
            flat_global, dtype=torch.long
        )
    return predictions


def _sequential_marginals(crf, emissions, word_ids, o_bias):
    """Reference forward-backward implementation with sequential loops."""
    active_bias = (
        crf._validate_o_bias(o_bias, len(crf.head_label_ids))
        if o_bias is not None
        else crf.o_bias
    )
    emissions_fp32 = emissions.float()
    probabilities = torch.zeros_like(emissions_fp32)
    for head_index, packed in crf._pack_word_emissions(emissions_fp32, word_ids):
        packed_emissions, mask, _, rows, columns, row_idx, dst_col = packed
        if active_bias is not None and active_bias[head_index] != 0.0:
            packed_emissions = packed_emissions.clone()
            packed_emissions[..., 0] -= active_bias[head_index]
        transitions = crf._scores(head_index).float()
        allowed_start = crf._allowed_starts(head_index)
        n_seq, max_len, num_labels = packed_emissions.shape
        zeros = packed_emissions.new_zeros((n_seq, num_labels))
        alpha = [zeros] * max_len
        alpha[0] = packed_emissions[:, 0].masked_fill(
            ~allowed_start.unsqueeze(0), -torch.inf
        )
        for position in range(1, max_len):
            step = (
                torch.logsumexp(
                    alpha[position - 1].unsqueeze(2) + transitions.unsqueeze(0),
                    dim=1,
                )
                + packed_emissions[:, position]
            )
            alpha[position] = torch.where(
                mask[:, position].unsqueeze(1), step, alpha[position - 1]
            )
        beta = [zeros] * max_len
        for position in range(max_len - 2, -1, -1):
            step = torch.logsumexp(
                transitions.unsqueeze(0)
                + packed_emissions[:, position + 1].unsqueeze(1)
                + beta[position + 1].unsqueeze(1),
                dim=2,
            )
            beta[position] = torch.where(
                mask[:, position + 1].unsqueeze(1), step, zeros
            )
        posteriors = (torch.stack(alpha, dim=1) + torch.stack(beta, dim=1)).softmax(
            dim=-1
        )
        posteriors = torch.where(
            mask.unsqueeze(-1), posteriors, torch.zeros_like(posteriors)
        )
        global_ids = crf.get_buffer(f"global_ids_{head_index}")
        probabilities[
            rows.unsqueeze(1),
            head_index,
            columns.unsqueeze(1),
            global_ids.unsqueeze(0),
        ] = posteriors[row_idx, dst_col]
    return probabilities


@pytest.mark.parametrize("length", [1, 2, 17, 128, 260])
def test_parallel_crf_matches_sequential_reference(length):
    torch.manual_seed(length)
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {0: "O", 1: "B-NAME", 2: "I-NAME", 3: "B-ADDRESS", 4: "I-ADDRESS"},
        o_bias=(0.7, -0.4),
    )
    with torch.no_grad():
        for parameter in crf.transitions:
            parameter.normal_(0.0, 0.3)
    emissions = torch.randn(2, 2, length, 5)
    emissions[:, :, ::7, 1] = -torch.inf
    word_ids = torch.full((2, length), -1, dtype=torch.long)
    word_ids[0] = torch.arange(length)
    half = max(1, length // 2)
    for index in range(half):
        word_ids[1, index] = index // 2

    reference_decode = _sequential_decode(crf, emissions, word_ids, None)
    assert torch.equal(crf.decode(emissions, word_ids), reference_decode)
    reference_marginals = _sequential_marginals(crf, emissions, word_ids, None)
    actual_marginals = crf.marginals(emissions, word_ids)
    assert not torch.isnan(actual_marginals).any()
    torch.testing.assert_close(
        actual_marginals, reference_marginals, atol=1e-4, rtol=1e-4
    )

    decode_bias = (-1.0, 0.5)
    marginal_bias = (0.0, 0.0)
    decoded, marginals = crf.decode_and_marginals(
        emissions,
        word_ids,
        decode_o_bias=decode_bias,
        marginal_o_bias=marginal_bias,
    )
    assert torch.equal(
        decoded, _sequential_decode(crf, emissions, word_ids, decode_bias)
    )
    assert not torch.isnan(marginals).any()
    torch.testing.assert_close(
        marginals,
        _sequential_marginals(crf, emissions, word_ids, marginal_bias),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "word_ids",
    [
        pytest.param(
            torch.tensor(
                [
                    [-1, -1, -1, -1, -1, -1],
                    [-1, 0, 0, -1, -1, -1],
                    [0, 0, 1, 2, 2, -1],
                    [-1, 0, 1, 2, 3, 4],
                ]
            ),
            id="mixed-window-lengths",
        ),
        pytest.param(torch.full((2, 5), -1, dtype=torch.long), id="all-padding"),
        pytest.param(torch.tensor([[0], [-1], [5]]), id="single-token"),
        pytest.param(torch.empty((2, 0), dtype=torch.long), id="empty-tokens"),
    ],
)
def test_grouped_crf_decode_matches_single_head_reference(word_ids):
    torch.manual_seed(19)
    id2label = {
        0: "O",
        1: "B-NAME",
        2: "I-NAME",
        3: "B-ADDRESS",
        4: "I-ADDRESS",
    }
    bias = (0.7, -0.4)
    crf = GroupedBIOCRF([[0, 1, 2], [0, 3, 4]], id2label, o_bias=bias)
    with torch.no_grad():
        for parameter in crf.transitions:
            parameter.normal_(0.0, 0.3)
    emissions = torch.randn(word_ids.shape[0], 2, word_ids.shape[1], 5)
    if word_ids.shape[1] > 0:
        emissions[:, :, ::5, 1] = -torch.inf

    decoded = crf.decode(emissions, word_ids)
    assert torch.equal(decoded, _sequential_decode(crf, emissions, word_ids, None))
    for head_index, ids in enumerate(crf.head_label_ids):
        single = GroupedBIOCRF([list(ids)], id2label, o_bias=(bias[head_index],))
        with torch.no_grad():
            single.transitions[0].copy_(crf.transitions[head_index])
        single_decoded = single.decode(
            emissions[:, head_index : head_index + 1], word_ids
        )
        assert torch.equal(decoded[:, head_index], single_decoded[:, 0])

    override = (0.0, 0.9)
    decoded_combined, marginals = crf.decode_and_marginals(
        emissions,
        word_ids,
        decode_o_bias=override,
        marginal_o_bias=None,
    )
    assert torch.equal(
        decoded_combined, _sequential_decode(crf, emissions, word_ids, override)
    )
    assert torch.equal(
        decoded_combined, crf.decode(emissions, word_ids, o_bias=override)
    )
    assert not torch.isnan(marginals).any()
    torch.testing.assert_close(
        marginals,
        _sequential_marginals(crf, emissions, word_ids, None),
        atol=1e-4,
        rtol=1e-4,
    )


def test_grouped_crf_decode_does_not_call_tensor_tolist_on_backpointers(monkeypatch):
    torch.manual_seed(23)
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {
            0: "O",
            1: "B-NAME",
            2: "I-NAME",
            3: "B-ADDRESS",
            4: "I-ADDRESS",
        },
        o_bias=(0.4, -0.2),
    )
    with torch.no_grad():
        for parameter in crf.transitions:
            parameter.normal_(0.0, 0.3)
    emissions = torch.randn(4, 2, 9, 5)
    word_ids = torch.tensor(
        [
            [0, 0, 1, 2, 2, -1, -1, 3, 4],
            [-1, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, 0, 0, 1, 1, 2, 2, 3, 3],
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
        ]
    )
    expected_decode = _sequential_decode(crf, emissions, word_ids, None)
    expected_decoded, expected_marginals = crf.decode_and_marginals(emissions, word_ids)

    def banned_tolist(_tensor, *_args, **_kwargs):
        raise AssertionError("CRF decoding must not call Tensor.tolist")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", banned_tolist)
        decoded = crf.decode(emissions, word_ids)
        decoded_combined, marginals = crf.decode_and_marginals(emissions, word_ids)

    assert torch.equal(decoded, expected_decode)
    assert torch.equal(decoded_combined, expected_decoded)
    assert torch.equal(marginals, expected_marginals)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_grouped_crf_decode_matches_cpu_on_cuda():
    torch.manual_seed(29)
    crf = GroupedBIOCRF(
        [[0, 1, 2], [0, 3, 4]],
        {
            0: "O",
            1: "B-NAME",
            2: "I-NAME",
            3: "B-ADDRESS",
            4: "I-ADDRESS",
        },
        o_bias=(0.4, -0.2),
    )
    with torch.no_grad():
        for parameter in crf.transitions:
            parameter.normal_(0.0, 0.3)
    emissions = torch.randn(3, 2, 7, 5)
    word_ids = torch.tensor(
        [[0, 0, 1, 2, -1, 3, 3], [-1, -1, -1, -1, -1, -1, -1], [0, 1, 2, 3, 4, 5, 6]]
    )
    expected_decode = crf.decode(emissions, word_ids)
    expected_decoded, expected_marginals = crf.decode_and_marginals(emissions, word_ids)
    cuda_crf = copy.deepcopy(crf).cuda()
    decoded = cuda_crf.decode(emissions.cuda(), word_ids)
    decoded_combined, marginals = cuda_crf.decode_and_marginals(
        emissions.cuda(), word_ids
    )
    assert torch.equal(decoded.cpu(), expected_decode)
    assert torch.equal(decoded_combined.cpu(), expected_decoded)
    torch.testing.assert_close(
        marginals.cpu(), expected_marginals, atol=1e-5, rtol=1e-5
    )
