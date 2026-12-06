import json
import random
import re
from collections import Counter
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetsSplit:
    """Carry document partitions through preparation and training.

    Attributes:
        train: Training documents or their prepared records.
        val: Validation documents or their prepared records.
        test: Held-out documents or their prepared records.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @classmethod
    def create(cls, df: pd.DataFrame, random_seed: int) -> "DatasetsSplit":
        """Split documents randomly into approximately 80/10/10 partitions.

        Args:
            df: Source documents with unique document_id values.
            random_seed: Seed used for both random split operations.

        Returns:
            Disjoint document partitions with source columns preserved.

        Raises:
            ValueError: Document IDs are duplicated or too few documents are
                available for the requested split sizes.
        """

        if df["document_id"].duplicated().any():
            raise ValueError("Document IDs must be unique before splitting")

        train_df, remaining_df = train_test_split(
            df,
            test_size=0.2,
            shuffle=True,
            random_state=random_seed,
        )

        val_df, test_df = train_test_split(
            remaining_df,
            test_size=0.5,
            shuffle=True,
            random_state=random_seed,
        )
        return cls(train=train_df, val=val_df, test=test_df)

    @classmethod
    def from_source(
        cls, df: pd.DataFrame, random_seed: int, *, use_official_split: bool = True
    ) -> "DatasetsSplit":
        """Use official partitions when available and hold out DocILE validation."""
        if df["document_id"].duplicated().any():
            raise ValueError("Document IDs must be unique before splitting")
        if not use_official_split or "split" not in df or df["split"].isna().any():
            return cls.create(df, random_seed)

        labels = df["split"].astype(str).str.strip().str.lower()
        train = df.loc[labels.eq("train")].copy()
        val = df.loc[labels.eq("val")].copy()
        test = df.loc[labels.eq("test")].copy()
        if train.empty or val.empty:
            return cls.create(df, random_seed)
        if not test.empty:
            return cls(train=train, val=val, test=test)
        train, internal_val = cls._split_vendors(train, random_seed)
        return cls(train=train, val=internal_val, test=val)

    @staticmethod
    def _vendor_key(row: dict) -> tuple[str, str]:
        """Use a normalized seller name or a key unique to the document."""
        source = row.get("json_data")
        if isinstance(source, str):
            source = json.loads(source) if source.strip() else None
        invoice = source.get("invoice") if isinstance(source, dict) else None
        seller = invoice.get("seller_name") if isinstance(invoice, dict) else None
        name = seller.get("value") if isinstance(seller, dict) else None
        key = re.sub(r"[^a-z0-9]", "", name.lower()) if isinstance(name, str) else ""
        return ("seller", key) if key else ("document", row["document_id"])

    @classmethod
    def _split_vendors(
        cls, train: pd.DataFrame, random_seed: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Assign whole vendor groups to validation when at least two exist."""
        if len(train) < 2:
            return train, train.iloc[:0].copy()
        keys = [cls._vendor_key(row) for row in train.to_dict("records")]
        counts = Counter(keys)
        vendors = list(counts)
        if len(vendors) == 1:
            train_rows, val_rows = train_test_split(
                train, test_size=0.1, shuffle=True, random_state=random_seed
            )
            return train_rows, val_rows

        random.Random(random_seed).shuffle(vendors)
        selected = set()
        size = 0
        for vendor in vendors[:-1]:
            selected.add(vendor)
            size += counts[vendor]
            if size >= 0.1 * len(train):
                break
        in_val = pd.Series([key in selected for key in keys], index=train.index)
        return train.loc[~in_val].copy(), train.loc[in_val].copy()
