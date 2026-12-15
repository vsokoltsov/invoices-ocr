"""Report elapsed wall time for batches from a loader."""

from collections.abc import Iterator
from time import perf_counter
from typing import TypeVar

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

BatchT = TypeVar("BatchT")


def timed_batches(loader: DataLoader[BatchT], description: str) -> Iterator[BatchT]:
    """Show the last batch duration, including loading and caller work."""
    with tqdm(
        total=len(loader), desc=description, unit="batch", position=1, leave=False
    ) as progress:
        started = perf_counter()
        for batch in loader:
            yield batch
            progress.set_postfix_str(
                f"last_batch={perf_counter() - started:.2f}s", refresh=False
            )
            progress.update()
            started = perf_counter()
