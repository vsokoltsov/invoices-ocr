from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel, WordPiece
from tokenizers.pre_tokenizers import Whitespace, WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from app.extraction.mt5.codec import MT5TargetCodec


@pytest.fixture
def mt5_tokenizer() -> PreTrainedTokenizerFast:
    """Provide an offline fast tokenizer with registered codec special tokens."""

    tokens = ["<pad>", "<unk>", "</s>", "<s>", "Acme", "Corp", "2024", "100.00"]
    backend = Tokenizer(
        WordLevel(
            {token: index for index, token in enumerate(tokens)}, unk_token="<unk>"
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tokenizer.add_tokens(MT5TargetCodec.special_tokens(), special_tokens=True)
    return tokenizer


@pytest.fixture
def mt5_subword_tokenizer() -> PreTrainedTokenizerFast:
    """Provide an offline tokenizer with continuation subwords and a trailing EOS."""
    tokens = ["<unk>", "</s>", "<pad>", "invoice", "##line", "TOTAL", "100.00", "Acme"]
    vocab = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(WordPiece(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", vocab["</s>"])]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tokenizer.add_tokens(MT5TargetCodec.special_tokens(), special_tokens=True)
    return tokenizer


@pytest.fixture
def mt5_long_pages() -> list[dict[str, Any]]:
    """Provide a long first page and a short last page with the total."""
    boxes = [
        [x / 20, y / 30, (x + 1) / 20, (y + 0.6) / 30]
        for y in range(30)
        for x in range(20)
    ]
    return [
        {"page": 0, "words": ["invoiceline"] * len(boxes), "boxes": boxes},
        {"page": 1, "words": ["TOTAL", "100.00"], "boxes": boxes[:2]},
    ]
