"""Summarize training curves, comparability checks, and decomposed field errors."""

import argparse
import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein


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


class RunAnalyzer:
    """Inspect an OCR experiment directory and print a structured diagnostic report."""

    def __init__(self, run_dir: Path, baseline_dir: Path | None = None) -> None:
        self.run_dir = run_dir.expanduser().resolve()
        self.baseline_dir = (
            baseline_dir.expanduser().resolve() if baseline_dir is not None else None
        )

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

    def split_counts(self, directory: Path) -> dict[str, set[str]]:
        """Read document IDs per split when split_manifest.csv is available."""
        groups: dict[str, set[str]] = {}
        for row in self._read_csv_rows(directory / "split_manifest.csv"):
            split = row.get("split", "unknown")
            doc_id = row.get("document_id", "")
            if doc_id:
                groups.setdefault(split, set()).add(doc_id)
        return groups

    def summarize_history(self) -> dict[str, Any] | None:
        """Find best validation F1 and lowest validation loss epochs."""
        rows = self._read_csv_rows(self.run_dir / "history.csv")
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
            self.run_dir / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def decompose_fields(self) -> list[FieldDiagnosticSummary]:
        """Classify document field outcomes into OCR/format, selection, and model buckets."""
        path = self._locate_diagnostic_file("document_fields.csv")
        if path is None:
            return []
        rows = self._read_csv_rows(path)
        if not rows:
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

    def format_report(self) -> str:
        """Build a concise human-readable markdown report for terminal inspection."""
        lines = [f"# Run Summary: `{self.run_dir.name}`", ""]

        splits = self.split_counts(self.run_dir)
        if splits:
            counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(splits.items()))
            lines.append(f"- **Split manifest**: {counts}")
            if self.baseline_dir is not None:
                base_splits = self.split_counts(self.baseline_dir)
                if base_splits:
                    same = splits == base_splits
                    lines.append(
                        f"- **Identical split membership vs `{self.baseline_dir.name}`**: `{same}`"
                    )

        history = self.summarize_history()
        if history is not None:
            lines.append(
                f"- **History**: epochs {history['first_epoch']}..{history['last_epoch']} "
                f"| best val entity F1 = `{history['best_val_entity_f1']:.4f}` (epoch {history['best_val_f1_epoch']}) "
                f"| min val loss = `{history['min_val_loss']:.4f}` (epoch {history['min_val_loss_epoch']})"
            )

        test_metrics = self._read_json(self.run_dir / "test_metrics.json")
        doc_jsonl_path = self._locate_diagnostic_file("document_metrics.jsonl")
        doc_metrics = (
            self._read_last_jsonl(doc_jsonl_path)
            if doc_jsonl_path is not None
            else None
        )

        if doc_metrics is not None and history is not None:
            eval_epoch = doc_metrics.get("epoch")
            if eval_epoch and eval_epoch != history["best_val_f1_epoch"]:
                lines.append(
                    f"- **WARNING (Epoch mismatch)**: `document_metrics.jsonl` is from epoch `{eval_epoch}`, "
                    f"whereas best validation F1 was at epoch `{history['best_val_f1_epoch']}`."
                )

        if test_metrics is not None:
            lines.extend(
                [
                    f"- **Test metric contract**: `{test_metrics.get('metric_contract')}`",
                    f"- **Test strict entity**: P=`{test_metrics['entity_precision']:.2%}` "
                    f"R=`{test_metrics['entity_recall']:.2%}` F1=`{test_metrics['entity_f1']:.2%}`",
                    "",
                    "## Per-Entity Strict BIO Scores (`test_metrics.json`)",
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

        if doc_metrics is not None:
            occ = doc_metrics["occurrences"]
            lines.extend(
                [
                    f"## Document & Occurrence Summary (epoch `{doc_metrics.get('epoch')}`)",
                    "",
                    f"- **Documents**: `{doc_metrics['documents']}` | "
                    f"Exact JSON: `{doc_metrics['exact_document_accuracy']:.2%}` | "
                    f"Whitespace JSON: `{doc_metrics['whitespace_document_accuracy']:.2%}`",
                    f"- **Occurrences**: P=`{occ['precision']:.2%}` R=`{occ['recall']:.2%}` "
                    f"F1=`{occ['f1']:.2%}` | Candidate recall=`{occ['candidate_recall']:.2%}`",
                    "",
                ]
            )

        decomposed = self.decompose_fields()
        if decomposed:
            lines.extend(
                [
                    "## Decomposed Document-Field Outcomes (`document_fields.csv`)",
                    "",
                    "| Field | Expected | WS Match | +Format/Num Eq | +ANLS>=0.90 | Selection Err | Missing | Model/Boundary Err | Mean ANLS |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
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
                    f"{item.model_or_boundary_error} | {item.anls_mean:.3f} |"
                )

        return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for experiment inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment artifact directory.")
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=None,
        help="Optional baseline experiment directory for split comparison.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_args()
    analyzer = RunAnalyzer(args.run_dir, args.baseline_dir)
    print(analyzer.format_report())


if __name__ == "__main__":
    main()
