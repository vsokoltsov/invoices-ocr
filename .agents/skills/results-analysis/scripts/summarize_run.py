"""Summarize training curves, generate diagnostic plots, and write run reports."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import matplotlib
from rapidfuzz.distance import Levenshtein

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOD_TARGETS: dict[tuple[str, str], dict[str, tuple[float, str]]] = {
    ("bert", "invoice_body"): {
        "test_entity_f1": (0.74, ">="),
        "test_macro_entity_f1": (0.68, ">="),
    },
    ("bert", "line_items"): {
        "test_entity_f1": (0.75, ">="),
        "item_amount_gross_f1": (0.78, ">="),
        "item_quantity_f1": (0.78, ">="),
        "item_unit_price_gross_f1": (0.75, ">="),
        "item_description_f1": (0.70, ">="),
        "bipartite_row_f1": (0.60, ">="),
    },
    ("layoutlm", "invoice_body"): {
        "test_entity_f1": (0.85, ">="),
        "test_macro_entity_f1": (0.82, ">="),
        "spatial_occurrence_f1": (0.80, ">="),
        "normalized_document_accuracy": (0.20, ">="),
    },
    ("layoutlm", "line_items"): {
        "test_entity_f1": (0.83, ">="),
        "numeric_columns_entity_f1": (0.85, ">="),
        "item_description_f1": (0.78, ">="),
        "spatial_occurrence_f1": (0.83, ">="),
        "item_description_mean_anls": (0.88, ">="),
        "bipartite_row_f1_2d": (0.73, ">="),
    },
}


@dataclass(frozen=True)
class FieldDiagnosticSummary:
    """Aggregated error decomposition for one document field."""

    field: str
    expected: int
    whitespace_correct: int
    numeric_or_format_equivalent: int
    high_anls_ocr_noise: int
    selection_error: int
    missing_prediction: int
    model_or_boundary_error: int
    unexpected_when_absent: int
    anls_mean: float


class TextEquivalence:
    """Diagnostic comparisons for separating OCR formatting from extraction errors."""

    @staticmethod
    def whitespace(value: str | None) -> str:
        """Collapse whitespace runs without altering case or punctuation."""
        return " ".join(value.split()) if isinstance(value, str) else ""

    @staticmethod
    def compact_alnum(value: str | None) -> str:
        """Lowercase and retain ASCII letters and digits only."""
        if not isinstance(value, str):
            return ""
        return re.sub(r"[^a-z0-9]+", "", value.lower())

    @staticmethod
    def canonical_amount(value: str | None) -> Decimal | None:
        """Parse an invoice amount string into a canonical Decimal when unambiguous."""
        if not isinstance(value, str):
            return None
        cleaned = re.sub(r"(?i)(us\$|usd|eur|gbp|\$|€|£|cr|\s)", "", value).strip()
        cleaned = cleaned.rstrip(".:")
        if not cleaned or not any(ch.isdigit() for ch in cleaned):
            return None
        if "," in cleaned and "." in cleaned:
            if cleaned.rfind(",") > cleaned.rfind("."):
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                cleaned = cleaned.replace(",", "")
        elif cleaned.count(",") == 1 and len(cleaned.split(",")[-1]) == 2:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
        try:
            return Decimal(cleaned).quantize(Decimal("0.01"))
        except InvalidOperation:
            return None

    @classmethod
    def best_anls(cls, prediction: str | None, references: list[str]) -> float:
        """Compute best Normalized Levenshtein Similarity against accepted values."""
        pred = cls.whitespace(prediction).lower()
        if not pred or not references:
            return 0.0
        scores = [
            1.0 - Levenshtein.normalized_distance(pred, cls.whitespace(ref).lower())
            for ref in references
            if ref
        ]
        return max(scores, default=0.0)


class RunPlotter:
    """Generate PNG charts from training history, entity metrics, and field errors."""

    def __init__(self, output_dir: Path) -> None:
        """Store the destination directory for generated plot files."""
        self.output_dir = output_dir

    def plot_learning_curves(
        self,
        history_rows: list[dict[str, str]],
        history_summary: dict[str, Any],
    ) -> Path | None:
        """Plot train/validation loss and validation F1 curves across epochs."""
        if not history_rows:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        epochs = [int(row["epoch"]) for row in history_rows]
        train_loss = [float(row["train_loss"]) for row in history_rows]
        val_loss = [float(row["validation_loss"]) for row in history_rows]
        val_f1 = [float(row["validation_entity_f1"]) for row in history_rows]

        fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax_loss.plot(epochs, train_loss, marker="o", label="Train loss")
        ax_loss.plot(epochs, val_loss, marker="s", label="Validation loss")
        ax_loss.axvline(
            history_summary["min_val_loss_epoch"],
            linestyle="--",
            alpha=0.6,
            label=f"Min val loss (ep {history_summary['min_val_loss_epoch']})",
        )
        ax_loss.set_title("Loss Curves")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend()

        ax_score.plot(epochs, val_f1, marker="o", label="Val entity F1")
        for col, label in (
            ("validation_spatial_occurrence_f1", "Val spatial occ F1"),
            ("validation_normalized_document_accuracy", "Val norm doc acc"),
            ("spatial_occurrence_f1", "Spatial occ F1"),
            ("normalized_document_accuracy", "Norm doc acc"),
        ):
            if all(row.get(col) not in (None, "") for row in history_rows):
                ax_score.plot(
                    epochs,
                    [float(row[col]) for row in history_rows],
                    marker="^",
                    linestyle="-.",
                    label=label,
                )
        ax_score.axvline(
            history_summary["best_val_f1_epoch"],
            linestyle="--",
            alpha=0.6,
            label=f"Best val F1 (ep {history_summary['best_val_f1_epoch']})",
        )
        ax_score.set_title("Validation Metrics")
        ax_score.set_xlabel("Epoch")
        ax_score.set_ylabel("Score")
        ax_score.set_ylim(0.0, 1.05)
        ax_score.grid(True, alpha=0.3)
        ax_score.legend()

        fig.tight_layout()
        path = self.output_dir / "learning_curves.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_entity_scores(self, entity_report: dict[str, Any]) -> Path | None:
        """Plot per-entity strict BIO F1 scores with support annotations."""
        if not entity_report:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        items = sorted(
            (
                (k, v)
                for k, v in entity_report.items()
                if k not in {"micro avg", "macro avg", "weighted avg"}
            ),
            key=lambda pair: float(pair[1].get("f1-score", 0.0)),
        )
        labels = [
            f"{name} (n={int(metrics.get('support', 0))})" for name, metrics in items
        ]
        f1_scores = [float(metrics.get("f1-score", 0.0)) for _, metrics in items]

        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.45 * len(labels) + 1.2)))
        bars = ax.barh(labels, f1_scores)
        ax.set_xlim(0.0, 1.08)
        ax.set_xlabel("Strict Entity F1")
        ax.set_title("Per-Entity Strict BIO F1 (Held-Out Test)")
        ax.grid(True, axis="x", alpha=0.3)
        for bar, score in zip(bars, f1_scores, strict=True):
            ax.text(
                min(score + 0.015, 1.01),
                bar.get_y() + bar.get_height() / 2.0,
                f"{score:.1%}",
                va="center",
                fontsize=9,
            )
        fig.tight_layout()
        path = self.output_dir / "entity_f1.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_field_decomposition(
        self, summaries: list[FieldDiagnosticSummary]
    ) -> Path | None:
        """Plot stacked percentage bars for the three-layer field error breakdown."""
        active = [item for item in summaries if item.expected > 0]
        if not active:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        labels = [f"{item.field} (n={item.expected})" for item in active]
        buckets = [
            (
                "WS Match",
                [item.whitespace_correct / item.expected for item in active],
                "#2e7d32",
            ),
            (
                "Format/Num Eq",
                [item.numeric_or_format_equivalent / item.expected for item in active],
                "#66bb6a",
            ),
            (
                "ANLS >= 0.90",
                [item.high_anls_ocr_noise / item.expected for item in active],
                "#aed581",
            ),
            (
                "Selection Err",
                [item.selection_error / item.expected for item in active],
                "#ffb300",
            ),
            (
                "Missing",
                [item.missing_prediction / item.expected for item in active],
                "#ef5350",
            ),
            (
                "Model/Boundary Err",
                [item.model_or_boundary_error / item.expected for item in active],
                "#b71c1c",
            ),
        ]

        fig, ax = plt.subplots(figsize=(10.5, max(3.8, 0.5 * len(labels) + 1.5)))
        left = [0.0] * len(active)
        for name, values, color in buckets:
            ax.barh(labels, values, left=left, label=name, color=color)
            left = [prev + val for prev, val in zip(left, values, strict=True)]
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Fraction of Expected Document Fields")
        ax.set_title("Document-Field Error Decomposition")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        fig.tight_layout()
        path = self.output_dir / "field_error_decomposition.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_row_errors(self, errors: dict[str, int]) -> Path | None:
        """Plot line-item error counts with one bar for each exported measure."""
        if not errors:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        bars = ax.barh(
            [key.replace("_", " ").capitalize() for key in errors],
            list(errors.values()),
            color="#146379",
        )
        ax.invert_yaxis()
        ax.bar_label(bars, padding=4)
        ax.margins(x=0.15)
        ax.set_title("Line-item error counts")
        ax.set_xlabel("Count")
        fig.tight_layout()
        path = self.output_dir / "line_item_errors.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path


class RunAnalyzer:
    """Inspect an OCR experiment directory, generate plots, and write reports."""

    def __init__(self, run_dir: Path, baseline_dir: Path | None = None) -> None:
        self.run_name = run_dir.name
        self.run_dir = self._metrics_dir(run_dir)
        self.baseline_name = baseline_dir.name if baseline_dir is not None else None
        self.baseline_dir = (
            self._metrics_dir(baseline_dir) if baseline_dir is not None else None
        )

    @staticmethod
    def _metrics_dir(directory: Path) -> Path:
        """Find metrics in a flat export or a training run's output directory."""
        root = directory.expanduser().resolve()
        filenames = ("config.json", "history.csv", "test_metrics.json")
        if not any((root / name).is_file() for name in filenames) and any(
            (root / "output" / name).is_file() for name in filenames
        ):
            return root / "output"
        return root

    def _document_metrics(self) -> dict[str, Any]:
        """Read the latest document metrics from the preferred diagnostic split."""
        path = self._locate_diagnostic_file("document_metrics.jsonl")
        return (self._read_last_jsonl(path) or {}) if path is not None else {}

    def _is_line_items(self, metrics: dict[str, Any]) -> bool:
        """Identify line-item exports, including exports without a contract file."""
        path = self._locate_diagnostic_file("prediction_contract.json")
        contract = (self._read_json(path) or {}) if path is not None else {}
        return contract.get("mode") == "line_items" or "bipartite_row_f1_2d" in metrics

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def _read_last_jsonl(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        last: str | None = None
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        return json.loads(last) if last is not None else None

    def _read_csv_rows(self, path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def _slug(value: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
        return cleaned.lower() or "model"

    def infer_model_name(self, override: str | None = None) -> str:
        """Determine a filesystem-safe model name from config or directory name."""
        if override:
            return self._slug(override)
        config = self._read_json(self.run_dir / "config.json") or {}
        raw_name = config.get("model_name") or config.get("MODEL_NAME")
        if isinstance(raw_name, str) and raw_name.strip():
            return self._slug(raw_name.split("/")[-1])
        return self._slug(self.run_name)

    def infer_run_date(self, override: str | None = None) -> str:
        """Determine the YYYY-MM-DD run date from override, artifacts, or today."""
        if override:
            return override
        for filename in ("test_metrics.json", "history.csv", "config.json"):
            candidate = self.run_dir / filename
            if candidate.is_file():
                timestamp = dt.datetime.fromtimestamp(
                    candidate.stat().st_mtime, tz=dt.timezone.utc
                )
                return timestamp.strftime("%Y-%m-%d")
        return dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%d")

    def split_counts(self, directory: Path) -> dict[str, set[str]]:
        """Read document IDs per split when split_manifest.csv is available."""
        groups: dict[str, set[str]] = {}
        for row in self._read_csv_rows(directory / "split_manifest.csv"):
            split = row.get("split", "unknown")
            doc_id = row.get("document_id", "")
            if doc_id:
                groups.setdefault(split, set()).add(doc_id)
        return groups

    def read_history_rows(self) -> list[dict[str, str]]:
        """Read raw per-epoch training history rows."""
        return self._read_csv_rows(self.run_dir / "history.csv")

    def summarize_history(self) -> dict[str, Any] | None:
        """Find best validation F1 and lowest validation loss epochs."""
        rows = self.read_history_rows()
        if not rows:
            return None
        best_f1_row = max(
            rows, key=lambda r: float(r.get("validation_entity_f1", "-inf"))
        )
        min_loss_row = min(rows, key=lambda r: float(r.get("validation_loss", "inf")))
        last_row = rows[-1]
        return {
            "epochs_logged": len(rows),
            "first_epoch": int(rows[0]["epoch"]),
            "last_epoch": int(last_row["epoch"]),
            "best_val_f1_epoch": int(best_f1_row["epoch"]),
            "best_val_entity_f1": float(best_f1_row["validation_entity_f1"]),
            "min_val_loss_epoch": int(min_loss_row["epoch"]),
            "min_val_loss": float(min_loss_row["validation_loss"]),
            "final_train_loss": float(last_row["train_loss"]),
            "final_val_loss": float(last_row["validation_loss"]),
        }

    def _locate_diagnostic_file(self, filename: str) -> Path | None:
        candidates = [
            self.run_dir / "diagnostics" / "test" / filename,
            self.run_dir / "diagnostics" / filename,
            self.run_dir.parent / "diagnostics" / "test" / filename,
            self.run_dir.parent / "diagnostics" / filename,
            self.run_dir / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _infer_track(
        self, config: dict[str, Any] | None, line_items: bool
    ) -> tuple[str, str]:
        """Classify the active benchmark track into (family, task)."""
        raw_model = str((config or {}).get("model_name") or self.run_name).lower()
        if "bert" in raw_model and "layoutlm" not in raw_model:
            family = "bert"
        elif "mt5" in raw_model or "t5" in raw_model:
            family = "mt5"
        else:
            family = "layoutlm"
        task = "line_items" if line_items else "invoice_body"
        return family, task

    def _summarize_entity_errors(self) -> dict[str, dict[str, int]]:
        """Aggregate entity_errors.csv counts by entity label and error_type."""
        path = self._locate_diagnostic_file("entity_errors.csv")
        if path is None:
            return {}
        rows = self._read_csv_rows(path)
        if not rows:
            return {}
        latest_epoch = max(int(row.get("epoch", "0") or 0) for row in rows)
        summary: dict[str, dict[str, int]] = {}
        for row in rows:
            if int(row.get("epoch", "0") or 0) != latest_epoch:
                continue
            label = row.get("label") or row.get("field") or "UNKNOWN"
            err_type = row.get("error_type") or "unknown"
            bucket = summary.setdefault(label, {})
            bucket[err_type] = bucket.get(err_type, 0) + 1
        return summary

    def build_planning_handoff(
        self,
        *,
        report_path: Path | None = None,
        run_label: str | None = None,
    ) -> dict[str, Any]:
        """Build a structured machine-readable summary for the improvement-plan skill."""
        config = self._read_json(self.run_dir / "config.json") or {}
        test_metrics = self._read_json(self.run_dir / "test_metrics.json") or {}
        doc_metrics = self._document_metrics()
        history = self.summarize_history()
        line_items = self._is_line_items(doc_metrics)
        family, task = self._infer_track(config, line_items)

        entity_report = test_metrics.get("entity_report", {})
        numeric_entities = (
            "ITEM_QUANTITY",
            "ITEM_UNIT_PRICE_GROSS",
            "ITEM_AMOUNT_GROSS",
        )
        numeric_scores = [
            float(entity_report[name]["f1-score"])
            for name in numeric_entities
            if name in entity_report
        ]
        observed: dict[str, float] = {}
        if "entity_f1" in test_metrics:
            observed["test_entity_f1"] = float(test_metrics["entity_f1"])
        if "macro avg" in entity_report:
            observed["test_macro_entity_f1"] = float(
                entity_report["macro avg"]["f1-score"]
            )
        if numeric_scores and len(numeric_scores) == len(numeric_entities):
            observed["numeric_columns_entity_f1"] = sum(numeric_scores) / len(
                numeric_scores
            )
        for ent_key, metric_key in (
            ("ITEM_DESCRIPTION", "item_description_f1"),
            ("ITEM_QUANTITY", "item_quantity_f1"),
            ("ITEM_UNIT_PRICE_GROSS", "item_unit_price_gross_f1"),
            ("ITEM_AMOUNT_GROSS", "item_amount_gross_f1"),
        ):
            if ent_key in entity_report:
                observed[metric_key] = float(entity_report[ent_key]["f1-score"])
        if line_items:
            for key in (
                "bipartite_row_f1_2d",
                "spatial_occurrence_f1",
                "item_description_mean_anls",
                "table_region_iou",
            ):
                if doc_metrics.get(key) is not None:
                    observed[key] = float(doc_metrics[key])
            if "bipartite_row_f1_2d" in observed and family == "bert":
                observed["bipartite_row_f1"] = observed["bipartite_row_f1_2d"]
        elif doc_metrics:
            occ = doc_metrics.get("occurrences", {})
            if occ.get("spatial_f1") is not None:
                observed["spatial_occurrence_f1"] = float(occ["spatial_f1"])
            if doc_metrics.get("normalized_document_accuracy") is not None:
                observed["normalized_document_accuracy"] = float(
                    doc_metrics["normalized_document_accuracy"]
                )

        targets = DOD_TARGETS.get((family, task), {})
        dod_gates: list[dict[str, Any]] = []
        for metric_name, (threshold, comparator) in targets.items():
            actual = observed.get(metric_name)
            if actual is None:
                continue
            passed = actual >= threshold if comparator == ">=" else actual <= threshold
            deficit = (
                max(0.0, threshold - actual)
                if comparator == ">="
                else max(0.0, actual - threshold)
            )
            dod_gates.append(
                {
                    "metric": metric_name,
                    "actual": round(actual, 6),
                    "target": threshold,
                    "comparator": comparator,
                    "passed": passed,
                    "deficit": round(deficit, 6),
                }
            )
        dod_gates.sort(key=lambda item: float(item["deficit"]), reverse=True)

        baseline_delta: float | None = None
        plateau_triggered = False
        if self.baseline_dir is not None and "test_entity_f1" in observed:
            base_test = self._read_json(self.baseline_dir / "test_metrics.json") or {}
            if "entity_f1" in base_test:
                baseline_delta = round(
                    observed["test_entity_f1"] - float(base_test["entity_f1"]), 6
                )
                plateau_triggered = baseline_delta < 0.010

        splits = {k: len(v) for k, v in sorted(self.split_counts(self.run_dir).items())}
        field_summaries = (
            []
            if line_items
            else [
                {
                    "field": item.field,
                    "expected": item.expected,
                    "whitespace_correct": item.whitespace_correct,
                    "format_or_ocr_equivalent": item.numeric_or_format_equivalent
                    + item.high_anls_ocr_noise,
                    "selection_error": item.selection_error,
                    "missing_prediction": item.missing_prediction,
                    "model_or_boundary_error": item.model_or_boundary_error,
                    "anls_mean": round(item.anls_mean, 4),
                }
                for item in self.decompose_fields()
            ]
        )

        return {
            "schema_version": 1,
            "run_name": run_label or self.run_name,
            "run_dir": str(self.run_dir),
            "baseline_name": self.baseline_name,
            "report_path": str(report_path) if report_path is not None else None,
            "track": {"family": family, "task": task},
            "splits": splits,
            "history": history,
            "observed_metrics": {k: round(v, 6) for k, v in observed.items()},
            "baseline_test_entity_f1_delta": baseline_delta,
            "plateau_triggered_vs_baseline": plateau_triggered,
            "dod_gates": dod_gates,
            "open_dod_deficits": [gate for gate in dod_gates if not gate["passed"]],
            "entity_error_counts": self._summarize_entity_errors(),
            "line_item_error_decomposition": (
                doc_metrics.get("error_decomposition", {}) if line_items else {}
            ),
            "body_field_decomposition": field_summaries,
            "planning_constraints": {
                "exclude_agents_dir": True,
                "require_validation_replay_before_retraining": True,
                "zero_reference_leakage_in_inference": True,
                "max_tuning_iterations_after_plateau": 1,
            },
        }

    def decompose_fields(self) -> list[FieldDiagnosticSummary]:
        """Classify document field outcomes into OCR/format, selection, and model buckets."""
        path = self._locate_diagnostic_file("document_fields.csv")
        if path is None:
            return []
        rows = self._read_csv_rows(path)
        if not rows or "bipartite_row_f1_2d" in rows[0]:
            return []
        latest_epoch = max(int(row.get("epoch", "0")) for row in rows)
        active = [row for row in rows if int(row.get("epoch", "0")) == latest_epoch]

        by_field: dict[str, list[dict[str, str]]] = {}
        for row in active:
            by_field.setdefault(row["field"], []).append(row)

        summaries: list[FieldDiagnosticSummary] = []
        for field, items in by_field.items():
            is_amount = field in {"subtotal.total", "subtotal.tax"}
            expected = 0
            ws_ok = 0
            fmt_eq = 0
            high_anls = 0
            sel_err = 0
            missing = 0
            model_err = 0
            unexpected = 0
            anls_scores: list[float] = []

            for item in items:
                is_expected = item.get("expected") == "True"
                pred = item.get("predicted_value") or None
                status = item.get("status", "")
                if not is_expected:
                    if status == "unexpected":
                        unexpected += 1
                    continue

                expected += 1
                accepted_raw = item.get("accepted_reference_values", "[]")
                accepted: list[str] = json.loads(accepted_raw) if accepted_raw else []
                if not accepted and item.get("reference_value"):
                    accepted = [item["reference_value"]]

                anls = TextEquivalence.best_anls(pred, accepted)
                anls_scores.append(anls)

                if item.get("whitespace_match") == "True":
                    ws_ok += 1
                    continue
                if item.get("candidate_recovered") == "True":
                    sel_err += 1
                    continue
                if status == "missing" or not pred:
                    missing += 1
                    continue

                pred_alnum = TextEquivalence.compact_alnum(pred)
                alnum_match = bool(pred_alnum) and any(
                    pred_alnum == TextEquivalence.compact_alnum(ref) for ref in accepted
                )
                amount_match = False
                if is_amount:
                    pred_dec = TextEquivalence.canonical_amount(pred)
                    amount_match = pred_dec is not None and any(
                        pred_dec == TextEquivalence.canonical_amount(ref)
                        for ref in accepted
                    )

                if alnum_match or amount_match:
                    fmt_eq += 1
                elif anls >= 0.90:
                    high_anls += 1
                else:
                    model_err += 1

            summaries.append(
                FieldDiagnosticSummary(
                    field=field,
                    expected=expected,
                    whitespace_correct=ws_ok,
                    numeric_or_format_equivalent=fmt_eq,
                    high_anls_ocr_noise=high_anls,
                    selection_error=sel_err,
                    missing_prediction=missing,
                    model_or_boundary_error=model_err,
                    unexpected_when_absent=unexpected,
                    anls_mean=sum(anls_scores) / len(anls_scores)
                    if anls_scores
                    else 0.0,
                )
            )
        return summaries

    def generate_plots(self, plot_dir: Path) -> dict[str, Path]:
        """Generate all available diagnostic charts into plot_dir."""
        plotter = RunPlotter(plot_dir)
        generated: dict[str, Path] = {}
        history_rows = self.read_history_rows()
        history_summary = self.summarize_history()
        if history_rows and history_summary is not None:
            path = plotter.plot_learning_curves(history_rows, history_summary)
            if path is not None:
                generated["learning_curves"] = path

        test_metrics = self._read_json(self.run_dir / "test_metrics.json")
        if test_metrics is not None:
            path = plotter.plot_entity_scores(test_metrics.get("entity_report", {}))
            if path is not None:
                generated["entity_f1"] = path

        metrics = self._document_metrics()
        if self._is_line_items(metrics):
            path = plotter.plot_row_errors(metrics.get("error_decomposition", {}))
            if path is not None:
                generated["line_item_errors"] = path
        else:
            path = plotter.plot_field_decomposition(self.decompose_fields())
            if path is not None:
                generated["field_error_decomposition"] = path

        return generated

    def format_report(
        self,
        *,
        heading_level: int = 1,
        title: str | None = None,
        plot_links: dict[str, str] | None = None,
    ) -> str:
        """Build a detailed markdown analysis section for one training run."""
        h1 = "#" * heading_level
        h2 = "#" * (heading_level + 1)
        plot_links = plot_links or {}
        lines = [f"{h1} {title or f'Run Summary: `{self.run_name}`'}", ""]

        config = self._read_json(self.run_dir / "config.json")
        if config is not None:
            key_fields = [
                "model_name",
                "classifier_mode",
                "num_epoch",
                "batch_size",
                "learning_rate",
                "classifier_lr_multiplier",
                "background_weight",
                "window_stride",
                "use_official_split",
                "random_seed",
            ]
            rendered = [f"`{key}={config[key]}`" for key in key_fields if key in config]
            if rendered:
                lines.append(f"- **Configuration**: {', '.join(rendered)}")

        splits = self.split_counts(self.run_dir)
        if splits:
            counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(splits.items()))
            lines.append(f"- **Split manifest**: {counts}")
            if self.baseline_dir is not None:
                base_splits = self.split_counts(self.baseline_dir)
                if base_splits:
                    same = splits == base_splits
                    lines.append(
                        f"- **Identical split membership vs `{self.baseline_name}`**: `{same}`"
                    )

        history = self.summarize_history()
        if history is not None:
            lines.append(
                f"- **History**: epochs {history['first_epoch']}..{history['last_epoch']} "
                f"| best val entity F1 = `{history['best_val_entity_f1']:.4f}` (epoch {history['best_val_f1_epoch']}) "
                f"| min val loss = `{history['min_val_loss']:.4f}` (epoch {history['min_val_loss_epoch']}) "
                f"| final train/val loss = `{history['final_train_loss']:.4f}` / `{history['final_val_loss']:.4f}`"
            )

        test_metrics = self._read_json(self.run_dir / "test_metrics.json")
        doc_metrics = self._document_metrics()
        line_items = self._is_line_items(doc_metrics)

        if doc_metrics and history is not None and not line_items:
            eval_epoch = doc_metrics.get("epoch")
            if eval_epoch and eval_epoch != history["best_val_f1_epoch"]:
                lines.append(
                    f"- **WARNING (Epoch mismatch)**: `document_metrics.jsonl` is from epoch `{eval_epoch}`, "
                    f"whereas best validation F1 was at epoch `{history['best_val_f1_epoch']}`."
                )

        if "learning_curves" in plot_links:
            lines.extend(
                [
                    "",
                    f"{h2} Training & Validation Curves",
                    "",
                    f"![Learning Curves]({plot_links['learning_curves']})",
                    "",
                ]
            )

        if test_metrics is not None:
            lines.extend(
                [
                    f"- **Test metric contract**: `{test_metrics.get('metric_contract')}`",
                    f"- **Test strict entity**: P=`{test_metrics['entity_precision']:.2%}` "
                    f"R=`{test_metrics['entity_recall']:.2%}` F1=`{test_metrics['entity_f1']:.2%}`",
                ]
            )
            if self.baseline_dir is not None:
                base_test = self._read_json(self.baseline_dir / "test_metrics.json")
                if base_test is not None and "entity_f1" in base_test:
                    delta = test_metrics["entity_f1"] - base_test["entity_f1"]
                    lines.append(
                        f"- **Delta vs `{self.baseline_name}`**: "
                        f"strict entity F1 `{delta:+.2%}` "
                        f"(`{base_test['entity_f1']:.2%}` -> `{test_metrics['entity_f1']:.2%}`)"
                    )
            lines.extend(
                [
                    "",
                    f"{h2} Per-Entity Strict BIO Scores (`test_metrics.json`)",
                    "",
                    "| Entity | Precision | Recall | F1 | Support |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for entity, row in test_metrics.get("entity_report", {}).items():
                lines.append(
                    f"| {entity} | {row['precision']:.2%} | {row['recall']:.2%} | "
                    f"{row['f1-score']:.2%} | {int(row['support'])} |"
                )
            lines.append("")
            if "entity_f1" in plot_links:
                lines.extend(
                    [f"![Per-Entity Strict BIO F1]({plot_links['entity_f1']})", ""]
                )

        if line_items and doc_metrics:
            lines.extend(self._format_line_items(doc_metrics, h2, plot_links))
        elif doc_metrics:
            occ = doc_metrics["occurrences"]
            doc_summary = (
                f"- **Documents**: `{doc_metrics['documents']}` | "
                f"Exact JSON: `{doc_metrics['exact_document_accuracy']:.2%}` | "
                f"Whitespace JSON: `{doc_metrics['whitespace_document_accuracy']:.2%}`"
            )
            if "normalized_document_accuracy" in doc_metrics:
                doc_summary += (
                    f" | Normalized JSON: "
                    f"`{doc_metrics['normalized_document_accuracy']:.2%}`"
                )
            occ_summary = (
                f"- **Occurrences**: P=`{occ['precision']:.2%}` R=`{occ['recall']:.2%}` "
                f"F1=`{occ['f1']:.2%}` | Candidate recall=`{occ['candidate_recall']:.2%}`"
            )
            if "spatial_f1" in occ:
                occ_summary += (
                    f" | Spatial F1=`{occ['spatial_f1']:.2%}` "
                    f"(P=`{occ['spatial_precision']:.2%}`, R=`{occ['spatial_recall']:.2%}`)"
                )
            lines.extend(
                [
                    f"{h2} Document & Occurrence Summary (epoch `{doc_metrics.get('epoch')}`)",
                    "",
                    doc_summary,
                    occ_summary,
                    "",
                ]
            )

        decomposed = [] if line_items else self.decompose_fields()
        if decomposed:
            lines.extend(
                [
                    f"{h2} Decomposed Document-Field Outcomes (`document_fields.csv`)",
                    "",
                    "| Field | Expected | WS Match | +Format/Num Eq | +ANLS>=0.90 | Selection Err | Missing | Model/Boundary Err | Unexpected | Mean ANLS |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for item in decomposed:
                ws_pct = (
                    f"{item.whitespace_correct / item.expected:.1%}"
                    if item.expected
                    else "—"
                )
                lines.append(
                    f"| `{item.field}` | {item.expected} | {item.whitespace_correct} ({ws_pct}) | "
                    f"{item.numeric_or_format_equivalent} | {item.high_anls_ocr_noise} | "
                    f"{item.selection_error} | {item.missing_prediction} | "
                    f"{item.model_or_boundary_error} | {item.unexpected_when_absent} | "
                    f"{item.anls_mean:.3f} |"
                )
            lines.append("")
            if "field_error_decomposition" in plot_links:
                lines.extend(
                    [
                        f"![Field Error Decomposition]({plot_links['field_error_decomposition']})",
                        "",
                    ]
                )

        handoff = self.build_planning_handoff()
        lines.extend(self._format_planning_handoff(handoff, h2, plot_links))

        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def _format_planning_handoff(
        handoff: dict[str, Any], heading: str, plot_links: dict[str, str]
    ) -> list[str]:
        """Render a structured DoD gap and planning handoff section for improvement-plan."""
        track = handoff["track"]
        lines = [
            f"{heading} Planning Handoff (`improvement-plan` Input)",
            "",
            f"- **Track**: `{track['family']}` / `{track['task']}`",
            f"- **Plateau vs baseline (`< +0.010` test entity F1)**: `{handoff['plateau_triggered_vs_baseline']}`"
            + (
                f" (`delta = {handoff['baseline_test_entity_f1_delta']:+.4f}`)"
                if handoff["baseline_test_entity_f1_delta"] is not None
                else ""
            ),
        ]
        if "analysis_handoff" in plot_links:
            lines.append(
                f"- **Structured handoff artifact**: [{Path(plot_links['analysis_handoff']).name}]({plot_links['analysis_handoff']})"
            )
        gates = handoff.get("dod_gates", [])
        if gates:
            lines.extend(
                [
                    "",
                    "| DoD Gate | Actual | Target | Deficit | Status |",
                    "| --- | ---: | ---: | ---: | :---: |",
                ]
            )
            for gate in gates:
                status = "PASS" if gate["passed"] else "OPEN"
                lines.append(
                    f"| `{gate['metric']}` | {gate['actual']:.2%} | "
                    f"{gate['comparator']} {gate['target']:.2%} | "
                    f"{gate['deficit']:.2%} | **{status}** |"
                )
        lines.append("")
        return lines

    @staticmethod
    def _format_line_items(
        metrics: dict[str, Any], heading: str, plot_links: dict[str, str]
    ) -> list[str]:
        """Render row metrics and error counts from a line-item diagnostic export."""
        lines = [
            f"{heading} Line-Item Summary (epoch `{metrics.get('epoch')}`)",
            "",
            f"- Documents — {metrics['documents']:,}",
        ]
        for key, label in (
            ("bipartite_row_f1_2d", "Mean document row F1"),
            ("spatial_occurrence_f1", "Spatial occurrence F1"),
            ("item_description_mean_anls", "Description mean ANLS"),
            ("table_region_iou", "Mean table region IoU"),
        ):
            if metrics.get(key) is not None:
                lines.append(f"- {label} — {metrics[key]:.2%}")
        rows = metrics.get("rows", [])
        if rows:
            counts = (
                sum(row[key] for row in rows)
                for key in ("correct_rows", "predicted_rows", "reference_rows")
            )
            correct, predicted, reference = counts
            lines.append(
                f"- Matched / predicted / reference rows — "
                f"{correct:,} / {predicted:,} / {reference:,}"
            )
        errors = metrics.get("error_decomposition", {})
        if errors:
            lines.extend(["", "| Error measure | Count |", "| --- | ---: |"])
            for key, count in errors.items():
                lines.append(f"| {key.replace('_', ' ').capitalize()} | {count:,} |")
            lines.extend(["", "Error counts can overlap.", ""])
        if "line_item_errors" in plot_links:
            lines.extend(
                [f"![Line-item error counts]({plot_links['line_item_errors']})", ""]
            )
        return lines

    def write_report(
        self,
        reports_dir: Path,
        *,
        model_name: str | None = None,
        run_date: str | None = None,
        run_label: str | None = None,
    ) -> tuple[Path, dict[str, Path]]:
        """Write or append a run analysis section and plots under docs/reports/."""
        reports_dir = reports_dir.expanduser().resolve()
        reports_dir.mkdir(parents=True, exist_ok=True)
        resolved_model = self.infer_model_name(model_name)
        resolved_date = self.infer_run_date(run_date)
        report_path = reports_dir / f"{resolved_model}_{resolved_date}.md"

        existing = (
            report_path.read_text(encoding="utf-8") if report_path.is_file() else ""
        )
        run_index = len(re.findall(r"(?m)^## Run \d+:", existing)) + 1
        label = run_label or self.run_name
        plot_subdir = (
            reports_dir
            / "assets"
            / f"{resolved_model}_{resolved_date}"
            / f"run_{run_index}_{self._slug(label)}"
        )
        plots = self.generate_plots(plot_subdir)
        handoff_path = plot_subdir / "analysis_handoff.json"
        plot_subdir.mkdir(parents=True, exist_ok=True)
        handoff = self.build_planning_handoff(report_path=report_path, run_label=label)
        handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
        plots["analysis_handoff"] = handoff_path
        relative_links = {
            key: path.relative_to(reports_dir).as_posix() for key, path in plots.items()
        }
        section = self.format_report(
            heading_level=2,
            title=f"Run {run_index}: `{label}`",
            plot_links=relative_links,
        )

        if existing.strip():
            updated = existing.rstrip() + "\n\n---\n\n" + section
        else:
            header = f"# {resolved_model} — Training Analysis ({resolved_date})\n\n"
            updated = header + section
        report_path.write_text(updated, encoding="utf-8")
        return report_path, plots


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for experiment inspection and report generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment artifact directory.")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional baseline experiment directory for split and metric comparison.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Write or append the markdown report and PNG plots under this directory (e.g. docs/reports).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override model name used in <model_name>_<run_date>.md.",
    )
    parser.add_argument(
        "--run-date",
        type=str,
        default=None,
        help="Override run date (YYYY-MM-DD) used in <model_name>_<run_date>.md.",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default=None,
        help="Optional label for this run section when multiple runs share one date.",
    )
    parser.add_argument(
        "--handoff-json",
        type=Path,
        default=None,
        help="Optional standalone output path for the structured planning handoff JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_args()
    analyzer = RunAnalyzer(args.run_dir, args.baseline_dir)
    if args.handoff_json is not None:
        args.handoff_json.parent.mkdir(parents=True, exist_ok=True)
        payload = analyzer.build_planning_handoff(run_label=args.run_label)
        args.handoff_json.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Handoff JSON written: {args.handoff_json}")
    if args.reports_dir is not None:
        report_path, plots = analyzer.write_report(
            args.reports_dir,
            model_name=args.model_name,
            run_date=args.run_date,
            run_label=args.run_label,
        )
        print(f"Report written: {report_path}")
        for name, path in sorted(plots.items()):
            print(f"Plot ({name}): {path}")
    elif args.handoff_json is None:
        print(analyzer.format_report())


if __name__ == "__main__":
    main()
