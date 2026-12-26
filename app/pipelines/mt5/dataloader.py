"""Data loaders for mT5 invoice document records."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from torch.utils.data import Dataset

from app.aggregates.mt5.params import MT5MultiPageMode, MT5SpatialMode
from app.extraction.mt5.dataset import MT5DataCollator, MT5InvoiceDataset
from app.pipelines.dataloader import DataLoaders


@dataclass
class MT5DataLoaders(DataLoaders):
    """Create mT5 datasets and collate token batches for each split."""

    tokenizer: Any = None
    multi_page_mode: MT5MultiPageMode = MT5MultiPageMode.HEAD_TAIL
    spatial_mode: MT5SpatialMode = MT5SpatialMode.NONE
    max_target_length: int = 256

    def __post_init__(self) -> None:
        """Install the target-padding collator."""
        tokenizer = self.tokenizer
        if tokenizer is None:
            raise ValueError("MT5DataLoaders requires a tokenizer")
        self.collate_fn = MT5DataCollator(tokenizer.pad_token_id)

    def create_dataset(self, frame: pd.DataFrame, *, training: bool) -> Dataset:
        """Create a tokenized mT5 dataset for one partition."""
        records = frame.to_dict(orient="records")
        return MT5InvoiceDataset(
            records,
            self.tokenizer,
            max_source_length=self.max_length_tokens,
            max_target_length=self.max_target_length,
            multi_page_mode=self.multi_page_mode,
            spatial_mode=self.spatial_mode,
        )
