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
    expected = torch.logsumexp(path_scores, dim=0) - local[range(3), [0, 1, 2]].sum()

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
    torch.testing.assert_close(weighted, token_losses[0] * 0.5 + token_losses[1])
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
