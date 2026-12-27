"""mT5 invoice datasets and padding collator."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

import torch
from torch.utils.data import Dataset, Sampler

from app.aggregates.mt5.params import MT5MultiPageMode, MT5SpatialMode
from app.extraction.enums import IGNORE_INDEX
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.formatting import EncoderPageFormatter


class MT5InvoiceDataset(Dataset):
    """Tokenize formatted document pages and atomic-slot target sequences."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        *,
        max_source_length: int = 1024,
        max_target_length: int = 256,
        multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL,
        spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        """Create encoder/decoder examples for one split."""
        self.records = records
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.ignore_index = ignore_index
        self.formatter = EncoderPageFormatter(
            max_source_length=max_source_length,
            multi_page_mode=multi_page_mode,
            spatial_mode=spatial_mode,
        )
        self.codec = MT5TargetCodec()
        self.samples: list[dict[str, Any]] = []
        for record in records:
            prompts = self.formatter.format(record.get("pages", []))
            reference = record.get("reference_json")
            target = self.codec.encode(reference) if reference is not None else None
            for chunk_index, prompt in enumerate(prompts):
                source = tokenizer(
                    prompt,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=max_source_length,
                    padding=False,
                    return_attention_mask=True,
                )
                sample: dict[str, Any] = {
                    "input_ids": list(source["input_ids"]),
                    "attention_mask": list(source["attention_mask"]),
                    "document_id": record.get("document_id", ""),
                    "chunk_index": chunk_index,
                    "page_count": len(record.get("pages", [])),
                    "prompt": prompt,
                }
                if target is not None:
                    encoded = tokenizer(
                        target,
                        add_special_tokens=True,
                        truncation=True,
                        max_length=max_target_length,
                        padding=False,
                        return_attention_mask=False,
                    )
                    sample["labels"] = list(encoded["input_ids"])
                self.samples.append(sample)
        self.source_lengths: list[int] = [
            len(sample["input_ids"]) for sample in self.samples
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.samples[index])


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Group similar source lengths to limit padding within each batch."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        training: bool = False,
        random_seed: int = 42,
        bucket_multiplier: int = 16,
    ) -> None:
        """Set the batch size and the number of batches per training pool."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if bucket_multiplier < 1:
            raise ValueError("bucket_multiplier must be positive")
        self.lengths = lengths
        self.batch_size = batch_size
        self.training = training
        self.random_seed = random_seed
        self.bucket_multiplier = bucket_multiplier
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Select a reproducible training shuffle for this epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        """Count all batches, including one partial batch if necessary."""
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        """Sort evaluation globally and training within shuffled pools."""
        indices = list(range(len(self.lengths)))
        if not self.training:
            indices.sort(key=self.lengths.__getitem__, reverse=True)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start : start + self.batch_size]
            return

        rng = Random(self.random_seed + self.epoch)
        rng.shuffle(indices)
        pool_size = self.batch_size * self.bucket_multiplier
        batches = []
        for start in range(0, len(indices), pool_size):
            pool = indices[start : start + pool_size]
            pool.sort(key=self.lengths.__getitem__, reverse=True)
            batches.extend(
                pool[offset : offset + self.batch_size]
                for offset in range(0, len(pool), self.batch_size)
            )
        rng.shuffle(batches)
        yield from batches


@dataclass
class MT5DataCollator:
    """Pad source and target batches while masking target padding to -100."""

    pad_token_id: int
    ignore_index: int = IGNORE_INDEX

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate variable-length tokenized examples into tensors."""
        batch_size = len(features)
        max_source = max(len(item["input_ids"]) for item in features)
        has_labels = all("labels" in item for item in features)
        max_target = max(len(item["labels"]) for item in features) if has_labels else 0
        input_ids = torch.full(
            (batch_size, max_source), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_source), dtype=torch.long)
        labels = (
            torch.full((batch_size, max_target), self.ignore_index, dtype=torch.long)
            if has_labels
            else None
        )
        for row, item in enumerate(features):
            source_len = len(item["input_ids"])
            input_ids[row, :source_len] = torch.tensor(
                item["input_ids"], dtype=torch.long
            )
            attention_mask[row, :source_len] = torch.tensor(
                item["attention_mask"], dtype=torch.long
            )
            if labels is not None:
                target_len = len(item["labels"])
                labels[row, :target_len] = torch.tensor(
                    item["labels"], dtype=torch.long
                )
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "document_id": [item["document_id"] for item in features],
            "chunk_index": [item["chunk_index"] for item in features],
        }
        if labels is not None:
            batch["labels"] = labels
        return batch
