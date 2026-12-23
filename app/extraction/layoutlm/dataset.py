from collections import OrderedDict

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers.image_processing_utils import BaseImageProcessor
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from app.extraction.enums import IGNORE_INDEX
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.head_layout import ClassifierMode
from app.extraction.schema import InvoiceLabelSchema


class InvoiceDataset(Dataset):
    """
    Turns each invoice page into one or more samples for LayoutLM model.
    Cache complete-word windows and retain page coordinates for evaluation.
    """

    def __init__(
        self,
        pages: list[dict],
        tokenizer: TokenizersBackend,
        image_processor: BaseImageProcessor,
        converter: AttachmentToImageConverter,
        ignore_index: int = IGNORE_INDEX,
        max_length: int = 512,
        window_stride: int = 0,
        id2label: dict[int, str] | None = None,
        *,
        score_overlap: bool = False,
    ) -> None:
        """
        Accept the inputs and calcul;ate how much text fits

        Args:
            pages: Contains the text already read by OCR, the word boxes, and the correct labels.
                Each page also has details such as its document ID and PDF path.
            tokenizer: Converts OCR words into numeric IDs. One OCR word can produce several IDs.
            image_processor: Prepares the page image for the model
            converter: Supplies the image
            ignore_index: Controls the value written into positions without a training target.
            max_length: Total number of text positions in each sample.
            window_stride: Maximum number of word pieces shared by adjacent windows.
            id2label: Global label IDs for grouped pages without a stored mapping.
            score_overlap: Include overlapping words in the scored word IDs for inference.
        Raises:
            ValueError: max_length is out of borders
        """
        if not 4 <= max_length <= 512:
            raise ValueError("max_length must be between 4 and 512")

        if window_stride < 0:
            raise ValueError("window_stride must be at least zero")

        self.pages = pages
        self.samples = []
        self.max_length = max_length
        self.image_processor = image_processor
        self.converter = converter
        self._pixel_cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._pixel_cache_size = 64
        first_page = pages[0] if pages else {}
        mode = ClassifierMode.from_page(first_page)
        field_order = first_page.get("field_order")
        head_groups = first_page.get("head_groups")
        stored_labels = first_page.get("label2id")
        multi_head = mode != ClassifierMode.SINGLE
        allowed = self._allowed_labels(
            field_order, head_groups, stored_labels, id2label
        )

        # Reserve space for the start and end tokens.
        # pair=False asks how many special tokens a single text sequence needs.
        # This code later adds one start token and one end token,
        # so a length of 512 leaves room for 510 pieces of OCR text.
        capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)

        # 1. Check and tokenize each page
        for page_index, page in enumerate(tqdm(pages, desc="Tokenize pages")):
            if (
                ClassifierMode.from_page(page) != mode
                or page.get("field_order") != field_order
                or page.get("head_groups") != head_groups
                or page.get("label2id") != stored_labels
            ):
                raise ValueError(
                    "All pages must use the same field head order and labels"
                )
            targets = page["labels"] if multi_head else [page["labels"]]
            if multi_head and (not allowed or len(targets) != len(allowed)):
                raise ValueError("Each field head must have one target sequence")
            if len(page["words"]) != len(page["boxes"]) or any(
                len(labels) != len(page["words"]) for labels in targets
            ):
                raise ValueError("Each word must have one box and one label")
            for labels, head_ids in zip(targets, allowed):
                if any(label not in head_ids for label in labels):
                    raise ValueError("Field targets do not match field head order")
            # Rejects pages without OCR words.
            if not page["words"]:
                raise ValueError("Page has no OCR words")

            # The tokenizer gets the words and their boxes
            # Keep all token pieces so the windows can end between OCR words.
            encoded = tokenizer(
                page["words"],
                boxes=page["boxes"],
                add_special_tokens=False,  # leaves the start and end tokens for the window-building code
                truncation=False,  # keeps all the text so the dataset can put later words into another window.
                return_attention_mask=False,  # leaves the mask for the padding step
                return_token_type_ids=False,  # skips a tokenizer output this model wrapper does not use.
            )

            # 2. Group the token pieces by their original word

            # Group pieces by OCR word so each word stays in one window.
            pieces = [[] for _ in page["words"]]

            # encoded["input_ids"] gives the token IDs in order
            # encoded.word_ids() tells you which OCR word each token came from.
            for token_id, word_id in zip(
                encoded["input_ids"],
                encoded.word_ids(),
            ):
                pieces[word_id].append(token_id)

            # Rejects any word that produces zero pieces or more pieces than can fit in an entire window
            # Without the second check, a word that is too long could leave the window loop stuck at the same start.
            if any(not tokens or len(tokens) > capacity for tokens in pieces):
                raise ValueError(
                    f"Empty or overlong word: "
                    f"{page['document_id']}, page={page['page']}"
                )

            # word index
            start = 0
            scored_start = 0

            # 4. Find the end of the next window

            # Runs once per window. Each window starts with zero tokens and end at start.
            while scored_start < len(pieces):
                # word index
                end = start
                # counts token pieces
                token_count = 0

                # asks whether all the pieces of the next word fit
                while end < len(pieces) and token_count + len(pieces[end]) <= capacity:
                    # Adds their count and moves end forward.
                    token_count += len(pieces[end])
                    # When the inner loop stops
                    # `end` points to the first word outside the window.
                    end += 1

                # 5. Add the window's start token
                input_ids = [
                    tokenizer.cls_token_id
                ]  # stores the start token’s numeric ID
                boxes = [[0, 0, 0, 0]]  # gives it the fixed box [0, 0, 0, 0]
                labels = [[ignore_index] for _ in targets]
                word_ids = [
                    -1
                ]  # uses `-1` to say this position does not point to an OCR word for reporting.

                # 6. Add the words, boxes, and target labels

                # For each OCR word in this window...
                for word_id in range(start, end):
                    tokens = pieces[word_id]  # list of pieces of the current word
                    continuation_count = (
                        len(tokens) - 1
                    )  # counts its pieces after the first one

                    #  includes every piece in the model input.
                    input_ids.extend(tokens)
                    # Gives every piece the same box because they all came from one OCR word
                    boxes.extend([page["boxes"][word_id]] * len(tokens))

                    # Leading overlap words supply left attention context without duplicate targets.
                    if word_id < scored_start:
                        for sequence in labels:
                            sequence.extend([ignore_index] * len(tokens))
                        word_ids.extend([-1] * len(tokens))
                        continue

                    # A continued entity starts a new span at the first scored word of a window.
                    for head, sequence in enumerate(targets):
                        label = sequence[word_id]
                        if word_id == scored_start and label > 0 and label % 2 == 0:
                            label -= 1
                        labels[head].extend(
                            [label] + [ignore_index] * continuation_count
                        )
                    # Records the source word index on the first piece
                    word_ids.extend([word_id] + [-1] * continuation_count)

                # 7. Add the end token and calculate padding
                input_ids.append(tokenizer.sep_token_id)
                boxes.append([1000, 1000, 1000, 1000])
                for sequence in labels:
                    sequence.append(ignore_index)
                word_ids.append(-1)

                attention_mask = [1] * len(input_ids)  # Gives all current positions a 1
                padding = max_length - len(input_ids)

                # 8. Assemble and save the sample
                sample = {
                    "input_ids": (
                        input_ids + [tokenizer.pad_token_id] * padding
                    ),  # The tokens LayoutLM reads, with pad tokens added at the end.
                    "attention_mask": attention_mask
                    + [0]
                    * padding,  # 1 for the positions in the window and 0 for padding.
                    "bbox": boxes
                    + [[0, 0, 0, 0]]
                    * padding,  # One box per token position. Padding gets a zero box.
                    "labels": [
                        sequence + [ignore_index] * padding for sequence in labels
                    ],
                    "word_ids": word_ids
                    + [-1]
                    * padding,  # The original word indexes used in diagnostics. Padding gets -1.
                    "page_index": page_index,  # The position of the original page in self.pages.
                }
                if not multi_head:
                    sample["labels"] = sample["labels"][0]
                # Converts each of those values to a PyTorch integer tensor.
                sample = {
                    key: torch.tensor(value, dtype=torch.long)
                    for key, value in sample.items()
                }

                self.samples.append(sample)

                if end == len(pieces):
                    break
                rewind = end
                overlap = min(window_stride, capacity // 2, capacity - len(pieces[end]))
                while rewind > start + 1 and len(pieces[rewind - 1]) <= overlap:
                    rewind -= 1
                    overlap -= len(pieces[rewind])
                # Training scores each word once. Inference compares scores
                # from both windows before selecting a label for the word.
                scored_start = rewind if score_overlap else end
                start = rewind

    @staticmethod
    def _allowed_labels(
        field_order: list[str] | None,
        head_groups: list[list[str]] | None,
        stored_labels: dict[str, int] | None,
        id2label: dict[int, str] | None,
    ) -> list[set[int]]:
        """Resolve the global targets allowed in each page head."""
        if field_order is not None and head_groups is not None:
            raise ValueError("Page cannot contain both field order and head groups")
        if field_order is not None:
            return [{0, 2 * head + 1, 2 * head + 2} for head in range(len(field_order))]
        if head_groups is None:
            return []
        mapping = (
            stored_labels
            if stored_labels is not None
            else InvoiceLabelSchema().label2id
        )
        if id2label is not None:
            mapping = {label: index for index, label in id2label.items()}
            if stored_labels is not None and mapping != stored_labels:
                raise ValueError("Page label IDs do not match the dataset schema")
        entities = [entity for group in head_groups for entity in group]
        if (
            any(not group for group in head_groups)
            or len(entities) != len(set(entities))
            or set(entities)
            != {label[2:] for label in mapping if label.startswith("B-")}
        ):
            raise ValueError("Head groups must contain every entity exactly once")
        return [
            {
                0,
                *(
                    mapping[f"{prefix}-{entity}"]
                    for entity in group
                    for prefix in ("B", "I")
                ),
            }
            for group in head_groups
        ]

    def __len__(self) -> int:
        """Return the number of token windows."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one token window with its page image loaded on demand."""
        sample = self.samples[index]
        page_index = int(sample["page_index"])
        pixel_values = self._pixel_cache.get(page_index)
        if pixel_values is not None:
            self._pixel_cache.move_to_end(page_index)
        else:
            page = self.pages[page_index]
            image = self.converter.load_page_image(page).convert("RGB")
            pixel_values = self.image_processor(
                images=image,
                return_tensors="pt",
            )["pixel_values"][0]
            self._pixel_cache[page_index] = pixel_values
            if len(self._pixel_cache) > self._pixel_cache_size:
                self._pixel_cache.popitem(last=False)
        return {**sample, "pixel_values": pixel_values}
