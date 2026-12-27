"""Tokenizer loading and a BF16/FP32 mT5 sequence generator."""

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoTokenizer, MT5ForConditionalGeneration
from transformers import MT5Config as HFMT5Config

from app.aggregates.mt5.params import MT5Precision
from app.extraction.mt5.codec import MT5TargetCodec

SENTENCEPIECE_HINT = 'uv pip install "sentencepiece>=0.2.0"'


def load_mt5_tokenizer(source: str | Path):
    """Load a fast mT5 tokenizer and register atomic slot special tokens.

    Args:
        source: Local processor directory, cached checkpoint path, or model name.

    Returns:
        Fast tokenizer with every codec special token registered once.

    Raises:
        RuntimeError: An uncached SentencePiece model needs sentencepiece.
    """
    path = Path(source)
    tokenizer = None
    if path.is_dir() and (path / "tokenizer.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(
            str(path), use_fast=True, local_files_only=True
        )
    else:
        sentencepiece_available = importlib.util.find_spec("sentencepiece") is not None
        if not sentencepiece_available and (
            not path.is_dir() or (path / "spiece.model").is_file()
        ):
            raise RuntimeError(
                "mT5 tokenizer loading requires sentencepiece; install it with "
                f"{SENTENCEPIECE_HINT}"
            )
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(source),
                use_fast=True,
                local_files_only=path.is_dir(),
            )
        except (ImportError, ModuleNotFoundError) as error:
            raise RuntimeError(
                "mT5 tokenizer loading requires sentencepiece; install it with "
                f"{SENTENCEPIECE_HINT}"
            ) from error
    if tokenizer is None:
        raise RuntimeError(f"Unable to load mT5 tokenizer from {source}")
    existing = set(tokenizer.get_vocab())
    missing = [
        token for token in MT5TargetCodec.special_tokens() if token not in existing
    ]
    if missing:
        tokenizer.add_tokens(missing, special_tokens=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def disable_mt5_embedding_tying(config: HFMT5Config) -> None:
    """Keep the mT5 output projection independent of the shared embeddings."""
    config.tie_word_embeddings = False
    if hasattr(config, "get_text_config"):
        config.get_text_config().tie_word_embeddings = False


@dataclass
class GeneratedMT5Output:
    """Store decoded texts, token ids, and confidence for one batch."""

    texts: list[str]
    token_ids: list[list[int]]
    sequence_scores: list[float]
    field_scores: list[dict[str, float]] = field(default_factory=list)


class MT5FieldGenerator(nn.Module):
    """Wrap MT5ForConditionalGeneration with safe numeric precision and decoding."""

    backbone: MT5ForConditionalGeneration
    generation_config: Any

    def __init__(
        self,
        *,
        model_name: str = "google/mt5-base",
        tokenizer=None,
        precision: MT5Precision | str = MT5Precision.AUTO,
        backbone: MT5ForConditionalGeneration | None = None,
        config: HFMT5Config | None = None,
        field_to_entity: dict[str, str] | None = None,
    ) -> None:
        """Create the model and resolve its autocast precision."""
        super().__init__()
        self.precision = self._resolve_precision(precision)
        self.autocast_dtype = self._resolve_dtype(self.precision)
        self.model_name = model_name
        self.field_to_entity = dict(field_to_entity or {})
        if backbone is None:
            if config is not None:
                disable_mt5_embedding_tying(config)
                backbone = MT5ForConditionalGeneration(config)
                backbone.set_input_embeddings(backbone.get_input_embeddings())
            else:
                # Pretrained loading shares missing input embeddings and preserves a distinct head.
                backbone = MT5ForConditionalGeneration.from_pretrained(model_name)
        self.backbone = backbone
        disable_mt5_embedding_tying(self.backbone.config)
        shared = getattr(backbone, "shared", None)
        lm_head = getattr(backbone, "lm_head", None)
        if (
            shared is not None
            and lm_head is not None
            and lm_head.weight is shared.weight
        ):
            lm_head.weight = nn.Parameter(
                shared.weight.detach().clone(),
                requires_grad=shared.weight.requires_grad,
            )
        if tokenizer is not None:
            self.backbone.resize_token_embeddings(len(tokenizer))
        self.generation_config = self.backbone.generation_config
        if tokenizer is not None:
            self.generation_config.pad_token_id = tokenizer.pad_token_id
            self.generation_config.decoder_start_token_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else self.generation_config.decoder_start_token_id
            )

    @staticmethod
    def _resolve_precision(precision: MT5Precision | str) -> MT5Precision:
        """Reject fp16 and normalize precision selections."""
        if isinstance(precision, str) and precision.lower() == "fp16":
            raise ValueError(
                "fp16 precision is not supported for mT5; use bf16 or fp32"
            )
        value = MT5Precision(precision)
        if value == MT5Precision.BF16 and not (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ):
            raise ValueError("BF16 precision requires CUDA bf16 hardware support")
        return value

    @classmethod
    def _resolve_dtype(cls, precision: MT5Precision) -> torch.dtype:
        """Resolve the runtime autocast dtype."""
        if precision == MT5Precision.BF16:
            return torch.bfloat16
        if precision == MT5Precision.AUTO and (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ):
            return torch.bfloat16
        return torch.float32

    def autocast(self, device: torch.device):
        """Return a bf16 CUDA autocast context when enabled, else no-op."""
        if self.autocast_dtype == torch.bfloat16 and device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return _NullContext()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        """Run the wrapped seq2seq model."""
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def build_prefix_allowed_tokens_fn(
        self,
        tokenizer: Any,
        max_value_tokens: int = 64,
        *,
        max_new_tokens: int | None = None,
    ) -> Callable[[int, torch.Tensor], list[int]]:
        """Build a slot constraint that leaves space to finish the record.

        Args:
            max_new_tokens: The token budget after the decoder start, including EOS.
                If not set, only the per-field limit applies.

        Raises:
            ValueError: The token budget cannot fit the shortest record.
        """
        codec = MT5TargetCodec()
        tag_ids = [
            tokenizer.convert_tokens_to_ids(codec.field_token(field))
            for field in codec.FIELDS
        ]
        end_id = tokenizer.convert_tokens_to_ids(codec.RECORD_END_TOKEN)
        null_id = tokenizer.convert_tokens_to_ids(codec.NULL_TOKEN)
        eos_id = tokenizer.eos_token_id
        closing_tokens = 1 + int(eos_id is not None)
        minimum_tokens = 2 * len(tag_ids) + closing_tokens
        if max_new_tokens is not None and max_new_tokens < minimum_tokens:
            raise ValueError(
                f"Constrained decoding requires at least {minimum_tokens} new tokens"
            )
        special_excluded = set(tag_ids) | {end_id}
        if eos_id is not None:
            special_excluded.add(eos_id)
        if tokenizer.pad_token_id is not None:
            special_excluded.add(tokenizer.pad_token_id)
        value_ids = [
            token_id
            for token_id in range(len(tokenizer))
            if token_id not in special_excluded and token_id != null_id
        ]

        def allowed(_batch_id: int, input_ids: torch.Tensor) -> list[int]:
            """Return the allowed next tokens for the current slot state."""
            produced = input_ids.tolist()
            start_token = self.generation_config.decoder_start_token_id
            if produced and produced[0] == start_token:
                produced = produced[1:]
            position = 0
            for field_index, tag_id in enumerate(tag_ids):
                if position >= len(produced):
                    return [tag_id]
                if produced[position] != tag_id:
                    return [tag_id]
                position += 1
                next_tag = (
                    tag_ids[field_index + 1]
                    if field_index + 1 < len(tag_ids)
                    else end_id
                )
                first_value_position = position
                while position < len(produced) and produced[position] != next_tag:
                    position += 1
                if position >= len(produced):
                    value_length = position - first_value_position
                    if value_length == 0:
                        return [null_id, *value_ids]
                    # Each later field needs its tag and at least one value token.
                    fields_left = len(tag_ids) - field_index - 1
                    required_tokens = 2 * fields_left + closing_tokens
                    if (
                        produced[first_value_position] == null_id
                        or value_length >= max_value_tokens
                        or (
                            max_new_tokens is not None
                            and max_new_tokens - len(produced) <= required_tokens
                        )
                    ):
                        return [next_tag]
                    return [next_tag, *value_ids]
                # Leave the boundary tag for the next iteration to consume.
            if eos_id is not None:
                return [eos_id]
            return value_ids

        return allowed

    @torch.inference_mode()
    def generate(
        self,
        tokenizer,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        num_beams: int = 1,
        max_new_tokens: int = 256,
        constrain_decoding: bool = False,
        return_scores: bool = True,
        max_value_tokens: int = 64,
    ) -> GeneratedMT5Output:
        """Generate target texts with optional token-based confidence."""
        prefix_fn = (
            self.build_prefix_allowed_tokens_fn(
                tokenizer, max_value_tokens, max_new_tokens=max_new_tokens
            )
            if constrain_decoding
            else None
        )
        backbone: Any = self.backbone
        with self.autocast(input_ids.device):
            result: Any = backbone.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=return_scores,
                prefix_allowed_tokens_fn=prefix_fn,
            )
        sequences = result.sequences
        ignored_ids = {
            tokenizer.pad_token_id,
            tokenizer.eos_token_id,
        }
        texts = []
        for sequence in sequences:
            kept = [int(token) for token in sequence if int(token) not in ignored_ids]
            texts.append(tokenizer.decode(kept, skip_special_tokens=False).strip())
        token_ids = [
            [
                int(token)
                for token in sequence.tolist()
                if int(token) != tokenizer.pad_token_id
            ]
            for sequence in sequences
        ]
        if not return_scores:
            return GeneratedMT5Output(
                texts, token_ids, [1.0] * len(sequences), [{} for _ in sequences]
            )
        scores = self._sequence_confidences(result)
        codec = MT5TargetCodec()
        field_scores = []
        for text, confidence in zip(texts, scores, strict=True):
            parsed = codec.parse(text)
            field_scores.append(
                {
                    field: confidence
                    for field, value in parsed.values.items()
                    if value is not None
                }
                if parsed.schema_valid
                else {}
            )
        return GeneratedMT5Output(texts, token_ids, scores, field_scores)

    def _sequence_confidences(self, result) -> list[float]:
        """Estimate a bounded mean token probability for each generated sequence."""
        scores = getattr(result, "scores", None)
        sequences = result.sequences
        compute_transition_scores = getattr(
            self.backbone, "compute_transition_scores", None
        )
        if scores and callable(compute_transition_scores):
            beam_indices = getattr(result, "beam_indices", None)
            beam_args = {} if beam_indices is None else {"beam_indices": beam_indices}
            log_probs = compute_transition_scores(
                sequences, scores, normalize_logits=True, **beam_args
            )
            length = log_probs.shape[1]
            if beam_indices is None:
                tokens = sequences[:, sequences.shape[1] - length :]
                pad_token_id = self.generation_config.pad_token_id
                valid = (
                    torch.ones_like(tokens, dtype=torch.bool)
                    if pad_token_id is None
                    else tokens.ne(pad_token_id)
                )
            else:
                valid = beam_indices[:, :length].ge(0)
            probabilities = log_probs.float().exp().clamp(max=1).masked_fill(~valid, 0)
            mean = probabilities.sum(dim=1) / valid.sum(dim=1).clamp(min=1)
            return mean.tolist()
        sequence_scores = getattr(result, "sequences_scores", None)
        if sequence_scores is not None:
            return [
                max(0.0, min(1.0, math.exp(float(score))))
                for score in sequence_scores.tolist()
            ]
        if not scores:
            return [1.0] * len(sequences)
        batch = sequences.shape[0]
        total = torch.zeros(batch, device=sequences.device)
        counts = torch.zeros(batch, device=sequences.device)
        for step, logits in enumerate(scores):
            if logits.shape[0] != batch:
                continue
            if step + 1 >= sequences.shape[1]:
                break
            chosen = sequences[:, step + 1]
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            picked = log_probs.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
            total += picked
            counts += 1
        mean = total / counts.clamp(min=1)
        return [max(0.0, min(1.0, math.exp(float(value)))) for value in mean.tolist()]


class _NullContext:
    """Provide a no-op replacement for torch.autocast."""

    def __enter__(self):
        return None

    def __exit__(self, *args: Any) -> None:
        return None
