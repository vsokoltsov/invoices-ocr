"""Check official and random document partitions."""

import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.datasets.split import DatasetsSplit


def test_from_source_preserves_three_official_partitions() -> None:
    source = pd.DataFrame(
        {
            "document_id": list("abcde"),
            "split": [" TRAIN", "Test", "val", "train", "VAL "],
        }
    )
    split = DatasetsSplit.from_source(source, 42)
    assert_frame_equal(split.train, source.iloc[[0, 3]])
    assert_frame_equal(split.val, source.iloc[[2, 4]])
    assert_frame_equal(split.test, source.iloc[[1]])
    split.train.loc[0, "document_id"] = "changed"
    assert source.loc[0, "document_id"] == "a"


def test_from_source_holds_out_docile_val_and_keeps_vendors_together() -> None:
    sellers = [
        {"invoice": {"seller_name": {"value": name}}}
        for name in (
            "ACME, Inc.",
            "acme inc",
            "Other Vendor",
            "Other-Vendor",
            "Acme Inc",
        )
    ]
    source = pd.DataFrame(
        {
            "document_id": list("abcdef"),
            "split": ["train"] * 5 + ["val"],
            "json_data": [sellers[0], json.dumps(sellers[1]), *sellers[2:], None],
        },
        index=pd.Index([1, 1, 2, 2, 3, 3]),
    )
    split = DatasetsSplit.from_source(source, 42)
    assert_frame_equal(split.test, source.iloc[[5]])
    assert_frame_equal(split.val, DatasetsSplit.from_source(source, 42).val)
    assert {frozenset(split.train.document_id), frozenset(split.val.document_id)} == {
        frozenset("abe"),
        frozenset("cd"),
    }


@pytest.mark.parametrize("reason", ["disabled", "absent", "null", "incomplete"])
def test_from_source_falls_back_to_random_split(reason: str) -> None:
    source = pd.DataFrame({"document_id": range(20)})
    if reason != "absent":
        source["split"] = ["train"] * 10 + ["val"] * 5 + ["test"] * 5
    if reason == "null":
        source.loc[0, "split"] = None
    if reason == "incomplete":
        source["split"] = "train"
    actual = DatasetsSplit.from_source(
        source, 42, use_official_split=reason != "disabled"
    )
    expected = DatasetsSplit.create(source, 42)
    for partition in ("train", "val", "test"):
        assert_frame_equal(getattr(actual, partition), getattr(expected, partition))


@pytest.mark.parametrize("seller", [None, " ", "Same Vendor"])
def test_from_source_splits_two_train_documents_with_or_without_vendor(
    seller: str | None,
) -> None:
    source = pd.DataFrame(
        {
            "document_id": list("abc"),
            "split": ["train", "train", "val"],
            "json_data": [{"invoice": {"seller_name": {"value": seller}}}] * 3,
        }
    )
    split = DatasetsSplit.from_source(source, 42)
    assert len(split.train) == len(split.val) == 1
    assert set(split.train.document_id) | set(split.val.document_id) == {"a", "b"}
    assert_frame_equal(split.test, source.iloc[[2]])


def test_from_source_keeps_a_single_official_train_document_in_train() -> None:
    source = pd.DataFrame({"document_id": ["a", "b"], "split": ["train", "val"]})
    split = DatasetsSplit.from_source(source, 42)
    assert_frame_equal(split.train, source.iloc[[0]])
    assert split.val.empty
    assert_frame_equal(split.test, source.iloc[[1]])


def test_from_source_rejects_duplicate_document_ids() -> None:
    source = pd.DataFrame({"document_id": ["a", "a"], "split": ["train", "val"]})
    for split in (DatasetsSplit.create, DatasetsSplit.from_source):
        with pytest.raises(
            ValueError, match="Document IDs must be unique before splitting"
        ):
            split(source, 42)
