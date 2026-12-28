"""Observe per-class inference latencies without coupling to a metrics backend."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from json import dumps
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any, Protocol

import torch


@dataclass(frozen=True)
class StepTiming:
    """One measured component step within an invoice."""

    component: str
    step: str
    elapsed_ms: float
    metadata: dict[str, int | float | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class StartupBenchmarkRecord:
    """Measure service startup before the first invoice."""

    record_type: str
    mode: str
    device: str
    model_ids: tuple[str, ...]
    steps_ms: dict[str, float]
    total_ms: float


@dataclass(frozen=True)
class InvoiceBenchmarkRecord:
    """Measure one complete invoice across all preparation and model steps."""

    record_type: str
    document_id: str
    pdf_path: str
    mode: str
    device: str
    page_count: int
    word_count: int
    ocr_source: str
    ocr_cache_hit: bool
    window_counts: dict[str, int]
    steps_ms: dict[str, float]
    steps: tuple[StepTiming, ...]
    total_ms: float


@dataclass(frozen=True)
class BenchmarkSummaryRecord:
    """Summarize invoice latency when the observer closes."""

    record_type: str
    invoice_count: int
    total_pages: int
    mean_invoice_ms: float
    p50_invoice_ms: float
    p95_invoice_ms: float
    mean_steps_ms: dict[str, float]
    source_counts: dict[str, int] = field(default_factory=dict)
    source_mean_invoice_ms: dict[str, float] = field(default_factory=dict)


class InferenceObserver(Protocol):
    """Receive latency records from a warm inference service."""

    def on_startup(self, record: StartupBenchmarkRecord) -> None:
        """Accept startup timings before invoice execution."""

    def on_step(self, document_id: str, timing: StepTiming) -> None:
        """Accept one component step timing."""

    def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
        """Accept the complete timing for one invoice."""


class NullInferenceObserver:
    """Implement the observer contract without timing or I/O work."""

    def on_startup(self, record: StartupBenchmarkRecord) -> None:
        """Ignore startup timings."""
        return None

    def on_step(self, document_id: str, timing: StepTiming) -> None:
        """Ignore component timings."""
        return None

    def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
        """Ignore invoice timings."""
        return None


class DocumentTimingTracker:
    """Time component blocks and forward step results to an observer."""

    def __init__(
        self,
        observer: InferenceObserver | None = None,
        *,
        document_id: str = "",
    ) -> None:
        """Set the observer and begin the current document clock."""
        self.observer: InferenceObserver = observer or NullInferenceObserver()
        self.document_id = document_id
        self.steps: list[StepTiming] = []
        self.steps_ms: dict[str, float] = {}
        self.finished = False
        self._active = not isinstance(self.observer, NullInferenceObserver)
        self._started = perf_counter()

    @property
    def active(self) -> bool:
        """Report whether an observer needs measurements."""
        return self._active

    @property
    def total_ms(self) -> float:
        """Return elapsed milliseconds since the tracker started."""
        return (perf_counter() - self._started) * 1000.0

    @staticmethod
    def _step_key(
        component: str,
        step: str,
        metadata: dict[str, Any],
    ) -> str:
        """Build an aggregate key with an optional model role prefix."""
        key = f"{component}.{step}"
        role = metadata.get("role")
        return f"{role}.{key}" if isinstance(role, str) and role else key

    @contextmanager
    def measure(
        self,
        component: str,
        step: str,
        *,
        device: torch.device | None = None,
        **metadata: int | float | str | bool,
    ) -> Generator[None]:
        """Time one block and synchronize CUDA only for active observers."""
        if not self._active:
            yield
            return
        synchronize = (
            device is not None and device.type == "cuda" and torch.cuda.is_available()
        )
        if synchronize:
            torch.cuda.synchronize(device)
        started = perf_counter()
        try:
            yield
        finally:
            if synchronize:
                torch.cuda.synchronize(device)
            elapsed_ms = (perf_counter() - started) * 1000.0
            timing = StepTiming(component, step, elapsed_ms, dict(metadata))
            self.steps.append(timing)
            key = self._step_key(component, step, metadata)
            self.steps_ms[key] = self.steps_ms.get(key, 0.0) + elapsed_ms
            self.observer.on_step(self.document_id, timing)

    def close_invoice(self) -> None:
        """Mark the tracker consumed after its invoice record is emitted."""
        self.finished = True


class JsonlBenchmarkObserver:
    """Write startup, invoice, and summary records to a new JSONL file."""

    def __init__(self, output_path: Path) -> None:
        """Open the destination and reject existing files or symlinks."""
        self.output_path = output_path
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"Benchmark output already exists: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = output_path.open("x", encoding="utf-8")
        self._invoices: list[InvoiceBenchmarkRecord] = []
        self._closed = False

    def __enter__(self) -> "JsonlBenchmarkObserver":
        """Return this observer for context-managed benchmarking."""
        return self

    def __exit__(self, *args: object) -> None:
        """Write the summary record and close the JSONL file."""
        self.close()

    def _write(self, payload: dict[str, Any]) -> None:
        """Append one complete JSON object as a UTF-8 line."""
        self._stream.write(dumps(payload, ensure_ascii=False) + "\n")
        self._stream.flush()

    def on_startup(self, record: StartupBenchmarkRecord) -> None:
        """Write the startup record."""
        self._write({"record_type": record.record_type, **asdict(record)})

    def on_step(self, document_id: str, timing: StepTiming) -> None:
        """Keep step metrics inside the invoice record instead of extra lines."""
        return None

    def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
        """Write and retain one invoice record for the final summary."""
        self._invoices.append(record)
        self._write({"record_type": record.record_type, **asdict(record)})

    def close(self) -> None:
        """Write the summary once and close the destination."""
        if self._closed:
            return
        self._write(
            {
                "record_type": "summary",
                **asdict(self._summary()),
            }
        )
        self._stream.close()
        self._closed = True

    def _summary(self) -> BenchmarkSummaryRecord:
        """Calculate invoice and aggregate step latency statistics."""
        durations = [record.total_ms for record in self._invoices]
        keys = sorted({key for record in self._invoices for key in record.steps_ms})
        mean_steps = {
            key: mean(record.steps_ms.get(key, 0.0) for record in self._invoices)
            for key in keys
        }
        if not durations:
            return BenchmarkSummaryRecord("summary", 0, 0, 0.0, 0.0, 0.0, {})
        by_source: dict[str, list[float]] = {}
        for record in self._invoices:
            by_source.setdefault(record.ocr_source, []).append(record.total_ms)
        source_counts = {source: len(by_source[source]) for source in sorted(by_source)}
        source_mean_invoice_ms = {
            source: mean(by_source[source]) for source in sorted(by_source)
        }
        ordered = sorted(durations)
        position = min(
            len(ordered) - 1, max(0, int(0.95 * len(ordered) + 0.999999) - 1)
        )
        return BenchmarkSummaryRecord(
            "summary",
            len(self._invoices),
            sum(record.page_count for record in self._invoices),
            mean(durations),
            median(durations),
            ordered[position],
            mean_steps,
            source_counts,
            source_mean_invoice_ms,
        )
