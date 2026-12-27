"""Storage paths and publication inputs for one mT5 run."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from app.aggregates.mt5.params import MT5TrainingParams
from app.extraction.artifacts import RunArtifacts


@dataclass(frozen=True)
class MT5Artifacts(RunArtifacts):
    """Own checkpoint, processor, metrics, and diagnostic paths for mT5."""

    checkpoint_path: Path = Path("best.pt")
    diagnostics_dir: Path | None = None

    @classmethod
    def from_params(cls, params: MT5TrainingParams) -> "MT5Artifacts":
        """Create artifacts from validated training parameters."""
        return cls(
            output_dir=Path(params.output_dir),
            checkpoint_path=Path(params.checkpoint_path).expanduser().resolve(),
            diagnostics_dir=Path(params.diagnostic_dir).expanduser().resolve()
            if params.diagnostic_dir
            else None,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "checkpoint_path", self.resolve(Path(self.checkpoint_path))
        )
        if self.diagnostics_dir is not None:
            object.__setattr__(
                self, "diagnostics_dir", self.resolve(Path(self.diagnostics_dir))
            )

    def prepare(self) -> None:
        """Create output, checkpoint, and optional diagnostic directories."""
        super().prepare()
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if self.diagnostics_dir is not None:
            self.diagnostics_dir.mkdir(parents=True, exist_ok=True)

    @property
    def checkpoint_location(self) -> Path:
        return self.checkpoint_path

    @property
    def history_path(self) -> Path:
        return self.output_dir / "history.csv"

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "split_manifest.csv"

    @property
    def processor_dir(self) -> Path:
        return self.output_dir / "processor"

    @property
    def validation_metrics_path(self) -> Path:
        return self.output_dir / "validation_metrics.json"

    @property
    def validation_comparison_path(self) -> Path:
        """Return the bundled path for paired validation evidence."""
        return self.output_dir / "validation_comparison.json"

    def save_history(self, history: pd.DataFrame) -> None:
        """Write the complete epoch history."""
        self.write_csv(self.history_path, history)

    def save_manifest(self, manifest: pd.DataFrame) -> None:
        """Write document partition membership and acceptance."""
        self.write_csv(self.manifest_path, manifest)

    def save_processor(self, tokenizer) -> None:
        """Save the fast tokenizer with all registered atomic slot tokens."""
        self.save_pretrained(self.processor_dir, tokenizer)

    def save_checkpoint(self, payload: dict, path: Path | None = None) -> None:
        """Atomically replace a checkpoint after writing its complete payload."""
        destination = path or self.checkpoint_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=destination.parent, suffix=".pt", delete=False
        ) as staged:
            staged_path = Path(staged.name)
        try:
            self.save_weights(staged_path, payload)
            staged_path.replace(destination)
        finally:
            staged_path.unlink(missing_ok=True)

    def load_checkpoint(self, path: Path | None = None) -> dict:
        """Read a saved checkpoint payload on CPU."""
        return self.load_weights(path or self.checkpoint_path)

    def save_validation_metrics(self, metrics: dict) -> Path:
        """Write validation metrics separately from held-out test metrics."""
        return self.write_json(self.validation_metrics_path, metrics)

    def save_validation_comparison(
        self, report: dict, *, path: Path | None = None
    ) -> Path:
        """Publish the comparison report atomically at the requested path."""
        destination = path or self.validation_comparison_path
        encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(encoded)
                stream.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        return destination

    def publication_files(self) -> dict[str, Path]:
        """Validate and return the complete publication bundle."""
        files = {
            "test_metrics.json": self.test_metrics_path,
            "history.csv": self.history_path,
            "config.json": self.config_path,
            "split_manifest.csv": self.manifest_path,
        }
        for path in (self.checkpoint_path, *files.values()):
            self.require_file(path)
        self.require_directory(self.processor_dir)
        for name in ("validation_metrics.json", "stage_timings.csv", "last.pt"):
            path = self.output_dir / name
            if path.is_file():
                files[name] = path
        if self.validation_metrics_path.is_file():
            comparison = self.read_json(self.validation_metrics_path).get(
                "comparison_path"
            )
            if comparison:
                path = self.resolve(Path(comparison))
                self.require_file(path)
                files[path.relative_to(self.output_dir).as_posix()] = path
        if self.diagnostics_dir is not None:
            for name in (
                "test/document_fields.csv",
                "test/document_metrics.jsonl",
                "test/per_entity.csv",
                "test/entity_errors.csv",
                "test/prediction_contract.json",
            ):
                path = self.diagnostics_dir / name
                if path.is_file():
                    files[f"diagnostics/{name}"] = path
        return {**files, "processor": self.processor_dir}
