from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import MT5Config, MT5ForConditionalGeneration, PreTrainedTokenizerFast

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.model import MT5FieldGenerator


def _tiny_config(tokenizer: PreTrainedTokenizerFast, vocab_size: int) -> MT5Config:
    """Use a local model with enough rows to measure both weight scales."""
    return MT5Config(
        vocab_size=vocab_size,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=1,
        num_heads=4,
        dropout_rate=0.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize("from_pretrained", [False, True])
@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_untied_projection_survives_resize_and_checkpoint_load(
    mt5_tokenizer: PreTrainedTokenizerFast,
    tmp_path: Path,
    from_pretrained: bool,
    legacy_checkpoint: bool,
) -> None:
    vocab_size = len(mt5_tokenizer) - 4
    backbone = MT5ForConditionalGeneration(_tiny_config(mt5_tokenizer, vocab_size))
    rng = torch.Generator().manual_seed(42)
    shared = torch.randn(backbone.shared.weight.shape, generator=rng) * 12.0
    projection = torch.randn(backbone.lm_head.weight.shape, generator=rng) * 0.04
    with torch.no_grad():
        backbone.shared.weight.copy_(shared)
    backbone.lm_head.weight = torch.nn.Parameter(projection.clone())
    assert backbone.config.tie_word_embeddings

    if from_pretrained:
        pretrained_path = tmp_path / "pretrained"
        backbone.save_pretrained(pretrained_path)
        model = MT5FieldGenerator(
            model_name=str(pretrained_path), tokenizer=mt5_tokenizer
        )
    else:
        model = MT5FieldGenerator(backbone=backbone, tokenizer=mt5_tokenizer)

    resized = model.backbone
    assert resized.config.tie_word_embeddings is False
    assert resized.config.get_text_config().tie_word_embeddings is False
    assert (
        resized.shared.weight.shape
        == resized.lm_head.weight.shape
        == (
            len(mt5_tokenizer),
            16,
        )
    )
    assert resized.shared.weight.data_ptr() != resized.lm_head.weight.data_ptr()
    assert resized.encoder.embed_tokens.weight is resized.shared.weight
    assert resized.decoder.embed_tokens.weight is resized.shared.weight
    torch.testing.assert_close(
        resized.shared.weight[:vocab_size], shared, rtol=0, atol=0
    )
    torch.testing.assert_close(
        resized.lm_head.weight[:vocab_size], projection, rtol=0, atol=0
    )
    assert resized.shared.weight.std().item() == pytest.approx(12.0, rel=0.1)
    assert resized.lm_head.weight.std().item() == pytest.approx(0.04, rel=0.1)

    artifacts = MT5Artifacts(output_dir=tmp_path, checkpoint_path=tmp_path / "best.pt")
    loader = MT5CheckpointLoader(artifacts)
    loader.save(
        model,
        epoch=1,
        score=0.5,
        max_source_length=64,
        max_target_length=128,
        multi_page_mode="head_tail",
        spatial_mode="none",
        num_beams=1,
        constrain_decoding=False,
        field_to_entity=FIELD_TO_ENTITY,
    )
    saved = loader.read()
    assert saved["model_config"]["tie_word_embeddings"] is False
    if legacy_checkpoint:
        saved["model_config"]["tie_word_embeddings"] = True
        del saved["model_state_dict"]["backbone.lm_head.weight"]
    restored, _ = loader.load(saved, tokenizer=mt5_tokenizer)
    assert restored.backbone.config.tie_word_embeddings is False
    assert (
        restored.backbone.shared.weight.data_ptr()
        != restored.backbone.lm_head.weight.data_ptr()
    )
    expected_projection = (
        resized.shared.weight if legacy_checkpoint else resized.lm_head.weight
    )
    torch.testing.assert_close(
        restored.backbone.lm_head.weight, expected_projection, rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored.backbone.shared.weight, resized.shared.weight, rtol=0, atol=0
    )
    if legacy_checkpoint:
        assert "backbone.lm_head.weight" not in saved["model_state_dict"]


def test_config_construction_shares_input_embeddings_but_not_projection(
    mt5_tokenizer: PreTrainedTokenizerFast,
) -> None:
    model = MT5FieldGenerator(config=_tiny_config(mt5_tokenizer, len(mt5_tokenizer)))
    backbone = model.backbone
    assert backbone.config.tie_word_embeddings is False
    assert backbone.encoder.embed_tokens.weight is backbone.shared.weight
    assert backbone.decoder.embed_tokens.weight is backbone.shared.weight
    assert backbone.lm_head.weight.data_ptr() != backbone.shared.weight.data_ptr()


def test_tied_backbone_is_untied_when_vocabulary_size_is_unchanged(
    mt5_tokenizer: PreTrainedTokenizerFast,
) -> None:
    backbone = MT5ForConditionalGeneration(
        _tiny_config(mt5_tokenizer, len(mt5_tokenizer))
    )
    assert backbone.lm_head.weight is backbone.shared.weight

    model = MT5FieldGenerator(backbone=backbone, tokenizer=mt5_tokenizer)

    assert (
        model.backbone.lm_head.weight.data_ptr()
        != model.backbone.shared.weight.data_ptr()
    )
    torch.testing.assert_close(
        model.backbone.lm_head.weight, model.backbone.shared.weight
    )


@pytest.mark.parametrize(("budget", "expected"), [(None, 64), (35, 35)])
def test_generate_without_scores_preserves_long_constrained_values(
    mt5_tokenizer: PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
    budget: int | None,
    expected: int,
) -> None:
    model = MT5FieldGenerator(config=_tiny_config(mt5_tokenizer, len(mt5_tokenizer)))
    codec = MT5TargetCodec()
    address_field = "invoice.client_address"
    next_tag = mt5_tokenizer.convert_tokens_to_ids(codec.field_token(codec.FIELDS[1]))
    null_id = mt5_tokenizer.convert_tokens_to_ids(codec.NULL_TOKEN)
    value_id = mt5_tokenizer.convert_tokens_to_ids("Acme")
    inputs = torch.tensor([[value_id], [value_id]])

    def generate(
        *,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], list[int]],
        **_kwargs: object,
    ) -> SimpleNamespace:
        """Prefer another address token until the constraint requires the next slot."""
        tokens = [mt5_tokenizer.pad_token_id]
        for _ in range(max_new_tokens):
            allowed = prefix_allowed_tokens_fn(0, torch.tensor(tokens))
            preferred = null_id if next_tag in tokens else value_id
            token = preferred if preferred in allowed else allowed[0]
            tokens.append(token)
            if token == mt5_tokenizer.eos_token_id:
                break
        return SimpleNamespace(sequences=torch.tensor([tokens] * len(input_ids)))

    generate_mock = Mock(side_effect=generate)
    score_mock = Mock(side_effect=AssertionError("Generation did not request scores"))
    monkeypatch.setattr(model.backbone, "generate", generate_mock)
    monkeypatch.setattr(model.backbone, "compute_transition_scores", score_mock)
    options = {} if budget is None else {"max_value_tokens": budget}
    output = model.generate(
        mt5_tokenizer,
        inputs,
        torch.ones_like(inputs),
        constrain_decoding=True,
        return_scores=False,
        **options,
    )

    assert generate_mock.call_args.kwargs["output_scores"] is False
    score_mock.assert_not_called()
    assert output.sequence_scores == [1.0, 1.0]
    assert output.field_scores == [{}, {}]
    for text in output.texts:
        parsed = codec.parse(text)
        assert parsed.schema_valid
        assert parsed.values[address_field] == " ".join(["Acme"] * expected)


@pytest.mark.parametrize("beam_search", [False, True])
def test_generate_averages_normalized_transition_probabilities_without_padding(
    mt5_tokenizer: PreTrainedTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
    beam_search: bool,
) -> None:
    model = MT5FieldGenerator(config=_tiny_config(mt5_tokenizer, len(mt5_tokenizer)))
    pad = mt5_tokenizer.pad_token_id
    eos = mt5_tokenizer.eos_token_id
    value_id = mt5_tokenizer.convert_tokens_to_ids("Acme")
    inputs = torch.tensor([[value_id]])
    sequences = torch.tensor([[pad, value_id, eos, pad]])
    scores = tuple(
        torch.zeros(2 if beam_search else 1, len(mt5_tokenizer)) for _ in range(3)
    )
    beam_args = {"beam_indices": torch.tensor([[1, 0, -1]])} if beam_search else {}
    result = SimpleNamespace(sequences=sequences, scores=scores, **beam_args)
    generate_mock = Mock(return_value=result)
    transition_mock = Mock(return_value=torch.tensor([[0.25, 1.0, 1.0]]).log())
    monkeypatch.setattr(model.backbone, "generate", generate_mock)
    monkeypatch.setattr(model.backbone, "compute_transition_scores", transition_mock)

    output = model.generate(
        mt5_tokenizer,
        inputs,
        torch.ones_like(inputs),
        num_beams=2 if beam_search else 1,
    )

    assert generate_mock.call_args.kwargs["output_scores"] is True
    transition_mock.assert_called_once_with(
        sequences, scores, normalize_logits=True, **beam_args
    )
    assert output.sequence_scores == pytest.approx([0.625])
