"""Evaluate the v6 row policies on fresh validation predictions."""

import json
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import DataLoader

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.line_items import LineItemRowClusterer
from app.extraction.layoutlm.validation_inputs import ValidationInputAudit
from app.extraction.layoutlm.validation_replay import (
    ValidationReplay,
    ValidationReplayCommand,
)
from app.pipelines.layoutlm.evaluate import EvaluateTraining


@dataclass(frozen=True)
class ItemsV6Validation:
    """Keep the omission trial on the validation partition of one saved model."""

    raw_parquet: Path
    source_manifest: Path
    output: Path

    def run(self, step: EvaluateTraining, loader: DataLoader) -> dict[str, dict]:
        """Check split membership and produce validation diagnostics at the saved cutoff."""
        manifest = step.artifacts.manifest_path
        if self.source_manifest.read_bytes() != manifest.read_bytes():
            raise ValueError(
                "Prepared split differs from the downloaded model manifest"
            )
        expected = ValidationReplayCommand().accepted_validation_ids(manifest)
        self.output.mkdir(parents=True, exist_ok=False)
        model, evaluator, epoch = step.load_evaluator()
        try:
            evaluator.inspection_artifacts = LayoutLMArtifacts(self.output)
            evaluator.evaluate(loader, epoch=epoch)
            cutoff = evaluator.model.min_selection_confidence
        finally:
            model.to("cpu")
        audit = self.output / "validation-inputs.json"
        if not ValidationInputAudit(verified_ids=expected).run(
            manifest=manifest,
            raw_parquet=self.raw_parquet,
            words=self.output / "word_predictions.csv",
            epoch=epoch,
            output=audit,
        ):
            raise ValueError(f"Validation inputs differ. See {audit}")
        return self.compare(expected, epoch, cutoff)

    def compare(self, expected: set[str], epoch: int, cutoff: float) -> dict[str, dict]:
        """Compare split and preserved controls on the same fresh validation cells."""
        with (self.output / "document_predictions.jsonl").open() as stream:
            documents = [json.loads(line) for line in stream]
        if (
            len(documents) != len(expected)
            or {doc["document_id"] for doc in documents} != expected
            or any(doc["epoch"] != epoch for doc in documents)
        ):
            raise ValueError(
                "Fresh predictions differ from the validation cohort or epoch"
            )
        preserved = LineItemRowClusterer(preserve_single_anchor_descriptions=True)
        reports = {}
        for name, trial in (("preserve", False), ("trial", True)):
            report = ValidationReplay().compare(
                documents,
                LineItemRowClusterer(
                    preserve_single_anchor_descriptions=True,
                    omit_confirmed_net_amount=trial,
                ),
                source_policy=preserved,
                control_policy=LineItemRowClusterer(
                    preserve_single_anchor_descriptions=trial
                ),
            )
            report.update(
                source="fresh_validation",
                epoch=epoch,
                min_selection_confidence=cutoff,
                control="preserve" if trial else "split",
            )
            with (self.output / f"{name}.json").open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            reports[name] = report
            print(
                f"Validation {name}: {report['selection_status']}, "
                f"mean row F1 change {report['mean_delta']:+.4f}, "
                f"95% interval {report['bootstrap_95']}, "
                f"rejection reasons {report['rejection_reasons']}"
            )
        return reports
