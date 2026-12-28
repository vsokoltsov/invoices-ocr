"""Check timing hooks and JSONL latency records."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from app.extraction.layoutlm.benchmark import (
    DocumentTimingTracker,
    InvoiceBenchmarkRecord,
    JsonlBenchmarkObserver,
    NullInferenceObserver,
    StartupBenchmarkRecord,
    StepTiming,
)


class RecordingObserver:
    """Collect step and invoice records for assertions."""

    def __init__(self) -> None:
        """Create empty record collections."""
        self.steps: list[StepTiming] = []
        self.invoices: list[InvoiceBenchmarkRecord] = []

    def on_startup(self, record: StartupBenchmarkRecord) -> None:
        """Ignore startup records."""
        return None

    def on_step(self, document_id: str, timing: StepTiming) -> None:
        """Store the measured step."""
        self.steps.append(timing)

    def on_invoice(self, record: InvoiceBenchmarkRecord) -> None:
        """Store the invoice record."""
        self.invoices.append(record)


def test_tracker_synchronizes_cuda_only_for_active_observer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=True))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    device = torch.device("cuda")

    with DocumentTimingTracker(NullInferenceObserver()).measure(
        "Model", "forward", device=device
    ):
        pass
    synchronize.assert_not_called()

    observer = RecordingObserver()
    tracker = DocumentTimingTracker(observer, document_id="doc")
    with tracker.measure("Model", "forward", device=device, role="body"):
        pass
    assert synchronize.call_count == 2
    assert tracker.steps_ms.keys() == {"body.Model.forward"}
    assert observer.steps[0].metadata == {"role": "body"}


def test_jsonl_observer_writes_startup_invoice_and_summary(tmp_path: Path) -> None:
    output = tmp_path / "timings.jsonl"
    with JsonlBenchmarkObserver(output) as observer:
        observer.on_startup(
            StartupBenchmarkRecord(
                record_type="startup",
                mode="full",
                device="cpu",
                model_ids=("body", "items"),
                steps_ms={"LoadedLayoutLMModel.load.body": 2.0},
                total_ms=3.0,
            )
        )
        for document_id in ("first", "second"):
            observer.on_invoice(
                InvoiceBenchmarkRecord(
                    record_type="invoice",
                    document_id=document_id,
                    pdf_path=f"{document_id}.pdf",
                    mode="full",
                    device="cpu",
                    page_count=1,
                    word_count=10,
                    ocr_source="paddleocr",
                    ocr_cache_hit=False,
                    window_counts={"body": 1, "items": 1},
                    steps_ms={"body.Model.forward": 10.0},
                    steps=(StepTiming("Model", "forward", 10.0, {"role": "body"}),),
                    total_ms=20.0,
                )
            )
    lines = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert [line["record_type"] for line in lines] == [
        "startup",
        "invoice",
        "invoice",
        "summary",
    ]
    assert lines[-1]["invoice_count"] == 2
    assert lines[-1]["p50_invoice_ms"] == 20.0
    assert lines[-1]["p95_invoice_ms"] == 20.0
    assert lines[-1]["mean_steps_ms"] == {"body.Model.forward": 10.0}
    with pytest.raises(FileExistsError):
        JsonlBenchmarkObserver(output)


def _invoice_record(source: str, total_ms: float) -> InvoiceBenchmarkRecord:
    return InvoiceBenchmarkRecord(
        record_type="invoice",
        document_id=source,
        pdf_path=f"{source}.pdf",
        mode="body",
        device="cpu",
        page_count=1,
        word_count=10,
        ocr_source=source,
        ocr_cache_hit=False,
        window_counts={"chunks": 1},
        steps_ms={"Model.forward": 1.0},
        steps=(),
        total_ms=total_ms,
    )


def test_jsonl_observer_summarizes_invoice_latencies_by_ocr_source(
    tmp_path: Path,
) -> None:
    output = tmp_path / "timings.jsonl"
    with JsonlBenchmarkObserver(output) as observer:
        observer.on_invoice(_invoice_record("pymupdf", 10.0))
        observer.on_invoice(_invoice_record("pymupdf", 30.0))
        observer.on_invoice(_invoice_record("paddleocr", 50.0))
        observer.on_invoice(_invoice_record("hybrid", 90.0))

    summary = json.loads(output.read_text(encoding="utf-8").splitlines()[-1])
    assert summary["record_type"] == "summary"
    assert summary["source_counts"] == {"hybrid": 1, "paddleocr": 1, "pymupdf": 2}
    assert summary["source_mean_invoice_ms"] == {
        "hybrid": 90.0,
        "paddleocr": 50.0,
        "pymupdf": 20.0,
    }
    assert summary["mean_invoice_ms"] == 45.0

    empty = tmp_path / "empty.jsonl"
    with JsonlBenchmarkObserver(empty):
        pass
    empty_summary = json.loads(empty.read_text(encoding="utf-8").splitlines()[-1])
    assert empty_summary["source_counts"] == {}
    assert empty_summary["source_mean_invoice_ms"] == {}
