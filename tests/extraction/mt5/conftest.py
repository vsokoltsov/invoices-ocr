import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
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
