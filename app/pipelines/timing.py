"""Persist wall time for completed pipeline stages."""

import csv
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from time import perf_counter

import structlog


@dataclass
class StageTimings:
    """Write a fresh CSV for each invocation and save each row as it completes."""

    path: Path
    _started: bool = field(default=False, init=False)

    @contextmanager
    def measure(self, stage: str) -> Generator[None]:
        """Log and save the elapsed seconds when the stage succeeds."""
        started = perf_counter()
        yield
        seconds = round(perf_counter() - started, 6)
        structlog.wrap_logger(structlog.PrintLogger(file=sys.stderr)).info(
            "Stage completed", stage=stage, elapsed_seconds=seconds
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open(
            "a" if self._started else "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            if not self._started:
                writer.writerow(("stage", "elapsed_seconds"))
            writer.writerow((stage, seconds))
        self._started = True

    def wrap[**P, R](self, stage: str, step: Callable[P, R]) -> Callable[P, R]:
        """Time a graph step while preserving its dependency signature."""

        @wraps(step)
        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            """Run the graph step with its original arguments."""
            with self.measure(stage):
                return step(*args, **kwargs)

        return run
