"""Check validation word inputs against the local DocILE OCR bundle."""

import argparse
import csv
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

from app.extraction.layoutlm.invoice_pages import DocileInvoicePages
from app.extraction.layoutlm.validation_replay import ValidationReplayCommand


@dataclass(frozen=True)
class WordKey:
    """Identify an OCR word by its page and its index on that page."""

    page: int
    word_index: int


@dataclass(frozen=True)
class ValidationInputAudit:
    """Compare frozen epoch 10 inputs or a fresh verified validation cohort."""

    verified_ids: set[str] | None = None

    columns: ClassVar[set[str]] = {
        "document_id",
        "epoch",
        "head",
        "page",
        "word_index",
        "text",
        "bbox",
    }

    @staticmethod
    def _words(
        raw_parquet: Path, document_id: str
    ) -> Iterator[tuple[WordKey, str, list[int]]]:
        """Yield page-local keys and inputs in dataset reading order."""
        pdf = raw_parquet.parent / "pdfs" / f"{document_id}.pdf"
        for page in DocileInvoicePages.load(pdf, raw_parquet, ()):
            for index, (text, box) in enumerate(
                zip(page["words"], page["boxes"], strict=True)
            ):
                yield WordKey(page["page"], index), text, box

    def _compare(
        self, expected: set[str], raw_parquet: Path, words: Path, report: dict
    ) -> None:
        """Stream selected CSV rows and record the location of any mismatch."""
        inputs: dict[str, Iterator[tuple[WordKey, str, list[int]]]] = {}
        seen: dict[str, set[WordKey]] = {}
        with words.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            if any(header.count(name) != 1 for name in self.columns):
                raise ValueError("Word export has missing or repeated input columns")
            columns = {name: header.index(name) for name in self.columns}
            last_input = max(columns.values())
            for values in reader:
                mismatch: dict[str, object] = {"csv_line": reader.line_num}
                report["first_mismatch"] = mismatch
                if len(values) <= last_input:
                    raise ValueError("Word export has an incomplete input row")
                row = {name: values[index] for name, index in columns.items()}
                if int(row["epoch"]) != report["epoch"]:
                    continue
                document_id = row["document_id"]
                mismatch["document_id"] = document_id
                if document_id not in expected:
                    raise ValueError("Word export includes a non-validation ID")
                if int(row["head"]) != 0:
                    continue
                report["export_words"] += 1
                key = WordKey(int(row["page"]), int(row["word_index"]))
                mismatch.update(asdict(key))
                if document_id not in inputs:
                    inputs[document_id] = self._words(raw_parquet, document_id)
                    seen[document_id] = set()
                    report["export_documents"] += 1
                if key in seen[document_id]:
                    raise ValueError("Word export contains a duplicate key")
                seen[document_id].add(key)
                expected_word = next(inputs[document_id], None)
                if expected_word is None:
                    raise ValueError("Word export contains an extra word")
                box = json.loads(row["bbox"])
                if (
                    not isinstance(box, list)
                    or any(type(value) is not int for value in box)
                    or expected_word != (key, row["text"], box)
                ):
                    mismatch["expected_key"] = asdict(expected_word[0])
                    raise ValueError("Ordered word key, text, or box differs")
                report["matched_words"] += 1

        report["first_mismatch"] = None
        for document_id in sorted(expected):
            report["first_mismatch"] = {"document_id": document_id}
            if document_id not in inputs:
                raise ValueError("Word export is missing a validation ID")
            if missing := next(inputs[document_id], None):
                report["first_mismatch"].update(asdict(missing[0]))
                raise ValueError("Word export is missing a word")
            report["matched_documents"] += 1
        report["first_mismatch"] = None

    def run(
        self,
        *,
        manifest: Path,
        raw_parquet: Path,
        words: Path,
        epoch: int,
        output: Path,
    ) -> bool:
        """Write a new report and return whether all selected inputs agree."""
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        report = {
            "epoch": epoch,
            "head": 0,
            "expected_documents": 0,
            "export_documents": 0,
            "export_words": 0,
            "matched_documents": 0,
            "matched_words": 0,
            "first_mismatch": None,
        }
        try:
            if self.verified_ids is None and epoch != 10:
                raise ValueError("Input audit requires epoch 10")
            expected = (
                self.verified_ids
                if self.verified_ids is not None
                else ValidationReplayCommand().validation_ids(manifest)
            )
            report["expected_documents"] = len(expected)
            self._compare(expected, raw_parquet.resolve(), words, report)
        except (csv.Error, KeyError, OSError, TypeError, ValueError) as error:
            report.update(status="mismatch", error=str(error))
        else:
            report.update(status="match")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return report["status"] == "match"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the validation input paths for both CLI entry points."""
    for argument in ("manifest", "raw-parquet", "words", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)


def main() -> None:
    """Run the input audit and exit with an error on any discrepancy."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    if not ValidationInputAudit().run(**vars(args)):
        parser.exit(1, f"Validation inputs differ. See {args.output}\n")


if __name__ == "__main__":
    main()
