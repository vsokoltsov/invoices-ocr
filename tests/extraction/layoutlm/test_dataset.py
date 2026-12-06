from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader

from app.extraction.enums import FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.preprocess import InvoicePreprocessor


def test_encoding_preserves_word_alignment_and_loads_float_images_lazily(
    document_row,
    layout_tokenizer,
    image_processor,
    tmp_path,
):
    pages = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)
    converter = AttachmentToImageConverter(
        LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path / "images")
    )
    processor = Mock(wraps=image_processor)
    dataset = InvoiceDataset(
        pages, layout_tokenizer, processor, converter, max_length=8
    )
    assert len(dataset) == 3
    assert processor.call_count == 0
    assert "pixel_values" not in dataset.samples[0]
    assert layout_tokenizer.convert_ids_to_tokens(dataset[0]["input_ids"].tolist()) == [
        "<s>",
        "Ġ",
        "A",
        "Ġ",
        "B",
        "B",
        "</s>",
        "<pad>",
    ]
    assert dataset[0]["word_ids"].tolist() == [-1, 0, -1, 1, -1, -1, -1, -1]
    assert dataset[0]["attention_mask"].tolist() == [1, 1, 1, 1, 1, 1, 1, 0]
    seen = []
    for index in range(len(dataset)):
        sample = dataset[index]
        valid = sample["word_ids"] >= 0
        page = pages[int(sample["page_index"])]
        assert sample["labels"][valid].tolist() == [
            page["labels"][word] for word in sample["word_ids"][valid].tolist()
        ]
        assert sample["bbox"][valid].tolist() == [
            page["boxes"][word] for word in sample["word_ids"][valid].tolist()
        ]
        assert sample["pixel_values"].dtype == torch.float32
        assert sample["bbox"].shape == (8, 4)
        assert sample["input_ids"].dtype == torch.long
        valid = sample["labels"] != -100
        assert torch.equal(valid, sample["word_ids"] >= 0)
        seen.extend(
            (sample["page_index"].item(), word)
            for word in sample["word_ids"][valid].tolist()
        )
    assert seen == [(0, 0), (0, 1), (0, 2), (1, 0)]
    first_page = [sample for sample in dataset if sample["page_index"] == 0]
    assert len(first_page) > 1
    assert torch.equal(first_page[0]["pixel_values"], first_page[1]["pixel_values"])
    assert processor.call_count > 0
    assert "pixel_values" not in dataset.samples[0]
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch["pixel_values"].shape == (2, 3, 16, 16)


@pytest.mark.parametrize("max_length", [3, 513])
def test_invalid_window_length_is_rejected(
    max_length, layout_tokenizer, image_processor, tmp_path
):
    with pytest.raises(ValueError, match="max_length"):
        InvoiceDataset(
            [],
            layout_tokenizer,
            image_processor,
            AttachmentToImageConverter(
                LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path)
            ),
            max_length=max_length,
        )


@pytest.mark.parametrize("failure", ["empty", "mismatched", "overlong"])
def test_invalid_words_fail_before_training(
    document_row, layout_tokenizer, image_processor, tmp_path, failure
):
    page = deepcopy(
        InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)[0]
    )
    if failure == "empty":
        page.update(words=[], boxes=[], labels=[])
    elif failure == "mismatched":
        page["labels"].pop()
    else:
        page["words"][0] = "A" * 20
    with pytest.raises(ValueError):
        InvoiceDataset(
            [page],
            layout_tokenizer,
            image_processor,
            AttachmentToImageConverter(
                LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path)
            ),
            max_length=8,
        )


def test_custom_ignore_index_masks_special_padding_and_continuation_tokens(
    document_row, layout_tokenizer, image_processor, tmp_path
):
    pages = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)
    dataset = InvoiceDataset(
        pages,
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(
            LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path)
        ),
        ignore_index=-7,
        max_length=8,
    )
    for sample in dataset:
        assert torch.equal(sample["labels"] == -7, sample["word_ids"] == -1)


def test_entity_continuations_start_with_b_at_window_boundaries(
    document_row, layout_tokenizer, image_processor, tmp_path
):
    pages = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)
    page = deepcopy(pages[0])
    page.update(words=["A", "A", "A"], boxes=[[0, 0, 100, 100]] * 3, labels=[1, 2, 2])
    dataset = InvoiceDataset(
        [page],
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(
            LayoutLMArtifacts(output_dir=tmp_path, images_path=tmp_path)
        ),
        max_length=4,
    )
    assert len(dataset) == 3
    assert [
        sample["labels"][sample["labels"] != -100].tolist() for sample in dataset
    ] == [[1], [1], [1]]


@pytest.mark.parametrize(
    ("max_length", "stride", "windows", "active_counts"),
    [
        (12, 4, [[0, 1, 2, 3]], [11]),
        (8, 3, [[0, 1], [2], [3]], [7, 7, 6]),
        (8, 2, [[0, 1], [2, 3]], [7, 6]),
        (4, 10, [[0], [1], [2], [3]], [4, 4, 4, 4]),
    ],
)
def test_window_stride_keeps_left_context_without_duplicate_supervision(
    document_row,
    layout_tokenizer,
    image_processor,
    tmp_path,
    max_length,
    stride,
    windows,
    active_counts,
):
    page = InvoicePreprocessor(FIELD_TO_ENTITY).prepare_document(document_row)[0]
    page.update(
        words=["A", "A" if max_length == 4 else "BB", "C", "A"],
        boxes=[[0, 0, 100, 100]] * 4,
        labels=[1, 2, 2, 2],
    )
    dataset = InvoiceDataset(
        [page],
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(LayoutLMArtifacts(output_dir=tmp_path)),
        max_length=max_length,
        window_stride=stride,
    )
    assert [
        sample["word_ids"][sample["word_ids"] >= 0].tolist() for sample in dataset
    ] == windows
    assert [int(sample["attention_mask"].sum()) for sample in dataset] == active_counts
    for sample in dataset:
        assert sample["labels"][sample["word_ids"] >= 0][0] == 1
