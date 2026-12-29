"""Stage DocILE split PDFs without changing the source bundle."""

import filecmp
import os
import shutil
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq

from app.datasets.split import DatasetsSplit


def stage_docile_split_pdfs(
    bundle_dir: Path,
    split: Literal["train", "val", "test"],
    output_dir: Path,
    *,
    random_seed: int = 42,
    use_official_split: bool = True,
) -> Path:
    """Stage the PDFs for one DocILE split in an output directory.

    Args:
        bundle_dir: Bundle directory with raw.parquet and pdfs/.
        split: Partition to stage from ``DatasetsSplit.from_source``.
        output_dir: Directory for direct PDF links or copies.
        random_seed: Seed used when documents are partitioned randomly.
        use_official_split: Use official source split partitions when present.

    Returns:
        The staged output directory.

    Raises:
        ValueError: The split name is unsupported or a source PDF is empty.
        FileNotFoundError: A selected source PDF is missing.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    bundle_dir = Path(bundle_dir)
    output_dir = Path(output_dir)
    raw_path = bundle_dir / "raw.parquet"
    available = set(pq.read_schema(raw_path).names)
    columns = ["document_id", "json_data"]
    if "split" in available:
        columns.append("split")
    frame = pd.read_parquet(raw_path, columns=columns)
    partitions = DatasetsSplit.from_source(
        frame,
        random_seed=random_seed,
        use_official_split=use_official_split,
    )
    partition = getattr(partitions, split)
    document_ids = [str(value) for value in partition["document_id"]]
    sources: list[tuple[str, Path]] = []
    for document_id in document_ids:
        source = bundle_dir / "pdfs" / f"{document_id}.pdf"
        if not source.is_file():
            raise FileNotFoundError(f"Missing PDF for {document_id}: {source}")
        if source.stat().st_size <= 0:
            raise ValueError(f"Empty PDF for {document_id}: {source}")
        sources.append((document_id, source))

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {f"{document_id}.pdf" for document_id in document_ids}
    for entry in output_dir.glob("*.pdf"):
        if entry.name not in expected_names and (entry.is_file() or entry.is_symlink()):
            entry.unlink()
    for document_id, source in sources:
        _link_pdf(source, output_dir / f"{document_id}.pdf")
    return output_dir


def _link_pdf(source: Path, target: Path) -> None:
    """Create or keep one staged PDF link without rewriting identical files."""
    if target.is_symlink():
        try:
            if target.resolve() == source.resolve():
                return
        except OSError:
            pass
        target.unlink()
    elif target.exists():
        try:
            if os.path.samefile(source, target):
                return
        except OSError:
            pass
        if target.is_file() and filecmp.cmp(source, target, shallow=False):
            return
        target.unlink()
    try:
        target.symlink_to(source.resolve())
        return
    except OSError:
        pass
    try:
        target.hardlink_to(source)
        return
    except OSError:
        pass
    shutil.copyfile(source, target)
