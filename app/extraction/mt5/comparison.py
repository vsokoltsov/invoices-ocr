"""Compare mT5 validation runs with a paired document bootstrap."""

import csv
import json
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from app.aggregates.mt5.params import MT5MultiPageMode, MT5SpatialMode
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import checkpoint_identity
from app.extraction.mt5.metrics import (
    BODY_FIELDS,
    MT5_BODY_METRIC_CONTRACT,
    PARTY_FIELDS,
    SCALAR_FIELDS,
)

VALIDATION_DOCUMENTS = 494
BOOTSTRAP_RESAMPLES = 10_000
VALIDATION_RANDOM_SEED = 42
MIN_PRIMARY_GAIN = 0.01
MAX_COMPANION_LOSS = 0.005
MAX_HALLUCINATION_RATE = 0.02
COMPANIONS = (
    "normalized_document_accuracy",
    "whitespace_document_accuracy",
    "scalar_fields_normalized_accuracy",
    "party_fields_mean_anls",
    "schema_validity_rate",
)
PRIMARY = "mt5_body_hybrid"
HALLUCINATION = "ungrounded_digit_hallucination_rate"
WEIGHTS = np.array([0.30, 0.20, 0.20, 0.20, 0.10])
SCORE_NAMES = {*COMPANIONS, PRIMARY, HALLUCINATION}
PROVENANCE_FIELDS = (
    "metric_contract",
    "checkpoint_id",
    "checkpoint_weights_sha256",
    "selected_epoch",
    "spatial_mode",
    "num_beams",
    "constrain_decoding",
    "max_target_length",
    "multi_page_mode",
    "use_official_split",
    "split_random_seed",
    "validation_document_ids",
)
COHORT_GUARDRAILS = (
    "matching_metric_contract",
    "baseline_is_1d_control",
    "official_validation_split",
    "identical_validation_document_ids",
    "validation_document_count",
)
QUALITY_GUARDRAILS = (
    "positive_ci_lower_bound",
    "minimum_primary_gain",
    "maximum_companion_loss",
    "maximum_hallucination_rate",
)


def require_mt5_test_approval(
    artifacts: MT5Artifacts,
    checkpoint: dict[str, Any],
    *,
    num_beams: int,
    constrain_decoding: bool,
    multi_page_mode: MT5MultiPageMode | None = None,
    use_official_split: bool = True,
    split_random_seed: int = VALIDATION_RANDOM_SEED,
) -> None:
    """Keep test closed until the checkpoint and decoding policy pass validation."""
    path = artifacts.validation_metrics_path
    if not path.is_file():
        raise ValueError(
            f"Held-out mT5 test requires selected validation metrics: {path}"
        )
    metrics = artifacts.read_json(path)
    if (
        metrics.get("split") != "validation"
        or metrics.get("generation_evaluated") is not True
        or metrics.get("selected_epoch") != checkpoint["epoch"]
        or metrics.get("spatial_mode") != checkpoint["spatial_mode"]
        or metrics.get("num_beams") != num_beams
        or metrics.get("constrain_decoding") is not constrain_decoding
        or metrics.get("max_target_length") != checkpoint["max_target_length"]
        or metrics.get("multi_page_mode")
        != (multi_page_mode or checkpoint["multi_page_mode"])
    ):
        raise ValueError(
            "Held-out mT5 test requires validation of the selected epoch and decoding policy"
        )
    if any(
        metrics.get(key) != value
        for key, value in checkpoint_identity(checkpoint).items()
    ):
        raise ValueError(
            "Held-out mT5 test requires validation of the selected checkpoint weights"
        )
    if (
        not use_official_split
        or split_random_seed != VALIDATION_RANDOM_SEED
        or not _is_official_split(metrics)
        or not _is_complete_cohort(metrics.get("validation_document_ids"))
    ):
        raise ValueError(
            "Held-out mT5 test requires the ordered official 494-document validation cohort"
        )
    if not (
        0.98 <= metrics["schema_validity_rate"] <= 1.0
        and 0.15 <= metrics["normalized_document_accuracy"] <= 1.0
    ):
        raise ValueError(
            "Held-out mT5 test requires validation schema validity >= 0.98 "
            "and normalized document accuracy >= 0.15"
        )
    report_path = metrics.get("comparison_path")
    if report_path:
        report = artifacts.read_json(artifacts.resolve(Path(report_path)))
        if not _approves_selection(report, metrics):
            raise ValueError(
                "Held-out mT5 test requires an approved comparison for the selected validation run"
            )
    elif not _is_control(metrics):
        raise ValueError(
            "Held-out mT5 test for a validation candidate requires --compare-validation approval"
        )


def _is_official_split(provenance: dict[str, Any]) -> bool:
    """Check the official split and the seed used to select validation vendors."""
    return (
        provenance.get("use_official_split") is True
        and provenance.get("split_random_seed") == VALIDATION_RANDOM_SEED
    )


def _is_complete_cohort(document_ids: object) -> bool:
    """Require the complete cohort as a sorted list without duplicate IDs."""
    return (
        isinstance(document_ids, list)
        and len(document_ids) == VALIDATION_DOCUMENTS
        and all(isinstance(value, str) and value for value in document_ids)
        and document_ids == sorted(set(document_ids))
    )


def _is_control(provenance: dict[str, Any]) -> bool:
    """Identify the unconstrained 1D greedy control."""
    return (
        provenance.get("spatial_mode") == MT5SpatialMode.NONE
        and provenance.get("constrain_decoding") is False
        and provenance.get("num_beams") == 1
    )


def _validation_provenance(metrics: dict[str, Any]) -> dict[str, Any]:
    """Select the metric contract, checkpoint, policy, and cohort evidence."""
    return {name: metrics.get(name) for name in PROVENANCE_FIELDS}


def _has_checkpoint_identity(provenance: dict[str, Any]) -> bool:
    """Check that validation records include a checkpoint identity and weight digest."""
    identifier = provenance.get("checkpoint_id")
    digest = provenance.get("checkpoint_weights_sha256")
    return (
        isinstance(identifier, str)
        and bool(identifier)
        and isinstance(digest, str)
        and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest)
    )


def _thresholds(
    min_primary_gain: float = MIN_PRIMARY_GAIN,
    max_companion_loss: float = MAX_COMPANION_LOSS,
    max_hallucination_rate: float = MAX_HALLUCINATION_RATE,
) -> dict[str, float]:
    """Record all thresholds needed to interpret an approval."""
    return {
        "required_document_count": VALIDATION_DOCUMENTS,
        "min_primary_gain": min_primary_gain,
        "max_companion_loss": max_companion_loss,
        "max_hallucination_rate": max_hallucination_rate,
    }


def _approves_selection(report: dict[str, Any], metrics: dict[str, Any]) -> bool:
    """Check complete, canonical evidence for the selected validation result."""
    candidate = _validation_provenance(metrics)
    baseline = report.get("baseline_provenance")
    guardrails = report.get("guardrails")
    if (
        report.get("split") != "validation"
        or report.get("selection_status") != "approved"
        or report.get("primary_metric") != PRIMARY
        or report.get("resamples") != BOOTSTRAP_RESAMPLES
        or report.get("random_seed") != VALIDATION_RANDOM_SEED
        or report.get("thresholds") != _thresholds()
        or not isinstance(guardrails, dict)
        or guardrails.keys() != {*COHORT_GUARDRAILS, *QUALITY_GUARDRAILS}
        or any(passed is not True for passed in guardrails.values())
        or report.get("candidate_epoch") != candidate["selected_epoch"]
        or report.get("candidate_documents") != VALIDATION_DOCUMENTS
        or report.get("baseline_documents") != VALIDATION_DOCUMENTS
        or report.get("candidate_only_document_ids") != []
        or report.get("baseline_only_document_ids") != []
        or report.get("candidate_provenance") != candidate
        or not isinstance(baseline, dict)
        or baseline.keys() != candidate.keys()
        or baseline["metric_contract"] != candidate["metric_contract"]
        or candidate["metric_contract"] != MT5_BODY_METRIC_CONTRACT
        or baseline["selected_epoch"] != report.get("baseline_epoch")
        or baseline["validation_document_ids"] != candidate["validation_document_ids"]
        or not _has_checkpoint_identity(baseline)
        or not _is_control(baseline)
        or not _is_official_split(baseline)
    ):
        return False
    trial = report.get("candidate_metrics")
    control = report.get("baseline_metrics")
    interval = report.get("paired_ci_95")
    if (
        not isinstance(trial, dict)
        or not isinstance(control, dict)
        or not all(
            scores.keys() == SCORE_NAMES
            and all(
                type(value) in (int, float)
                and isfinite(value)
                and (-0.2 if name == PRIMARY else 0.0) <= value <= 1.0
                for name, value in scores.items()
            )
            for scores in (trial, control)
        )
        or any(metrics.get(key) != value for key, value in trial.items())
        or not isinstance(interval, list)
        or len(interval) != 2
        or not all(
            isinstance(value, (int, float)) and isfinite(value) for value in interval
        )
        or not 0 < interval[0] <= interval[1]
    ):
        return False
    gain = trial[PRIMARY] - control[PRIMARY]
    companions = {name: trial[name] - control[name] for name in COMPANIONS}
    return (
        report.get("mean_primary_gain") == gain
        and report.get("companion_gains") == companions
        and (gain >= MIN_PRIMARY_GAIN or isclose(gain, MIN_PRIMARY_GAIN, abs_tol=1e-12))
        and all(
            value >= -MAX_COMPANION_LOSS
            or isclose(value, -MAX_COMPANION_LOSS, abs_tol=1e-12)
            for value in companions.values()
        )
        and 0 <= trial[HALLUCINATION] <= MAX_HALLUCINATION_RATE
    )


def validation_output_dir(directory: Path) -> Path:
    """Resolve a run root or an output directory to its metrics directory."""
    directory = directory.expanduser().resolve()
    if (directory / "validation_metrics.json").is_file():
        return directory
    if (directory / "output" / "validation_metrics.json").is_file():
        return directory / "output"
    return directory


def validation_files(directory: Path) -> tuple[dict[str, Any], Path]:
    """Find the metrics and their diagnostic rows in a run or output directory."""
    output = validation_output_dir(directory)
    metrics_path = output / "validation_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("split") != "validation":
        raise ValueError(f"Expected validation metrics: {metrics_path}")
    roots = (
        [output / metrics["diagnostics_dir"]]
        if metrics.get("diagnostics_dir")
        else [output / "diagnostics", output.parent / "diagnostics"]
    )
    for root in roots:
        path = root / "validation" / "document_fields.csv"
        if path.is_file():
            return metrics, path
    raise FileNotFoundError(f"No validation document fields found for {metrics_path}")


def _flag(row: dict[str, str], column: str) -> bool:
    """Read an explicit Boolean value from a diagnostic row."""
    value = row.get(column, "").lower()
    if value not in {"true", "false"}:
        raise ValueError(f"Invalid {column} for document {row['document_id']!r}")
    return value == "true"


def _read_documents(path: Path, epoch: int) -> dict[str, list[float]]:
    """Read each document's metric components and hallucination counts."""
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("split") != "validation" or row.get("epoch") != str(epoch):
                raise ValueError(
                    f"Diagnostics do not match validation epoch {epoch}: {path}"
                )
            document_id = row["document_id"]
            field = row["field"]
            fields = grouped.setdefault(document_id, {})
            if not document_id or field in fields:
                raise ValueError(f"Missing document ID or duplicate field in {path}")
            fields[field] = row

    documents: dict[str, list[float]] = {}
    for document_id, fields in grouped.items():
        if fields.keys() != set(BODY_FIELDS):
            raise ValueError(f"Incomplete body fields for {document_id!r} in {path}")
        schema = {_flag(row, "schema_valid") for row in fields.values()}
        if len(schema) != 1:
            raise ValueError(
                f"Inconsistent schema validity for {document_id!r} in {path}"
            )
        anls = [float(fields[field]["anls"]) for field in PARTY_FIELDS]
        if not all(0 <= score <= 1 for score in anls):
            raise ValueError(f"Invalid ANLS for {document_id!r} in {path}")
        returned = [_flag(row, "returned") for row in fields.values()]
        ungrounded = [_flag(row, "ungrounded_digits") for row in fields.values()]
        if any(
            bad and not present
            for bad, present in zip(ungrounded, returned, strict=True)
        ):
            raise ValueError(
                f"Invalid hallucination counts for {document_id!r} in {path}"
            )
        documents[document_id] = [
            float(all(_flag(row, "normalized_match") for row in fields.values())),
            float(all(_flag(row, "whitespace_match") for row in fields.values())),
            sum(_flag(fields[field], "normalized_match") for field in SCALAR_FIELDS)
            / len(SCALAR_FIELDS),
            sum(anls) / len(anls),
            float(schema.pop()),
            sum(ungrounded),
            sum(returned),
        ]
    return documents


def _scores(components: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Calculate the hybrid, including the ratio of summed hallucination counts."""
    bad = components[..., 5]
    returned = components[..., 6]
    hallucination = np.divide(bad, returned, out=np.zeros_like(bad), where=returned > 0)
    return components[..., :5] @ WEIGHTS - 0.20 * hallucination


def _check_metrics(
    documents: npt.NDArray[np.float64], metrics: dict[str, Any]
) -> dict[str, float]:
    """Check that saved metrics describe the same predictions as the diagnostics."""
    mean = documents.mean(axis=0)
    hallucination = float(mean[5] / mean[6]) if mean[6] else 0.0
    expected = dict(zip(COMPANIONS, map(float, mean[:5]), strict=True))
    expected.update({PRIMARY: float(_scores(mean)), HALLUCINATION: hallucination})
    values = {name: float(metrics[name]) for name in expected}
    for name, value in values.items():
        if not isclose(value, expected[name], abs_tol=1e-12):
            raise ValueError(
                f"Saved validation metric {name} does not match diagnostics"
            )
    return values


def _paired_interval(
    candidate: npt.NDArray[np.float64],
    baseline: npt.NDArray[np.float64],
    resamples: int,
    seed: int,
) -> list[float]:
    """Apply each draw to both runs, in batches to limit memory use."""
    rng = np.random.default_rng(seed)
    deltas = np.empty(resamples)
    for start in range(0, resamples, 256):
        end = min(start + 256, resamples)
        indices = rng.integers(len(candidate), size=(end - start, len(candidate)))
        deltas[start:end] = _scores(candidate[indices].mean(axis=1)) - _scores(
            baseline[indices].mean(axis=1)
        )
    return np.percentile(deltas, [2.5, 97.5]).tolist()


def compare_mt5_validation_runs(
    candidate_dir: Path,
    baseline_dir: Path,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    random_seed: int = VALIDATION_RANDOM_SEED,
    min_primary_gain: float = MIN_PRIMARY_GAIN,
    max_companion_loss: float = MAX_COMPANION_LOSS,
    max_hallucination_rate: float = MAX_HALLUCINATION_RATE,
) -> dict[str, Any]:
    """Apply the cohort, paired gain, companion, and hallucination guardrails."""
    if resamples < 1:
        raise ValueError("resamples must be positive")
    thresholds = (min_primary_gain, max_companion_loss, max_hallucination_rate)
    if not all(isfinite(value) and 0 <= value <= 1 for value in thresholds):
        raise ValueError("Validation thresholds must be between zero and one")
    candidate_metrics, candidate_path = validation_files(candidate_dir)
    baseline_metrics, baseline_path = validation_files(baseline_dir)
    if any(
        metrics.get("generation_evaluated") is not True
        for metrics in (candidate_metrics, baseline_metrics)
    ):
        raise ValueError(
            "Comparison requires generated validation results for both runs"
        )
    candidate = _read_documents(candidate_path, candidate_metrics["selected_epoch"])
    baseline = _read_documents(baseline_path, baseline_metrics["selected_epoch"])
    candidate_provenance = _validation_provenance(candidate_metrics)
    baseline_provenance = _validation_provenance(baseline_metrics)
    for provenance, documents in (
        (candidate_provenance, candidate),
        (baseline_provenance, baseline),
    ):
        if not _has_checkpoint_identity(provenance):
            raise ValueError(
                "Validation metrics do not identify their checkpoint weights"
            )
        if provenance["validation_document_ids"] != sorted(documents):
            raise ValueError(
                "Validation metrics cohort does not match the diagnostic rows"
            )
    guardrails: dict[str, bool | None] = {
        "matching_metric_contract": candidate_metrics.get("metric_contract")
        == baseline_metrics.get("metric_contract")
        == MT5_BODY_METRIC_CONTRACT,
        "baseline_is_1d_control": _is_control(baseline_provenance),
        "official_validation_split": _is_official_split(candidate_provenance)
        and _is_official_split(baseline_provenance),
        "identical_validation_document_ids": candidate.keys() == baseline.keys(),
        "validation_document_count": len(candidate)
        == len(baseline)
        == VALIDATION_DOCUMENTS,
        **dict.fromkeys(QUALITY_GUARDRAILS),
    }
    report: dict[str, Any] = {
        "split": "validation",
        "candidate_dir": str(candidate_dir.expanduser().resolve()),
        "baseline_dir": str(baseline_dir.expanduser().resolve()),
        "candidate_epoch": candidate_metrics["selected_epoch"],
        "baseline_epoch": baseline_metrics["selected_epoch"],
        "candidate_provenance": candidate_provenance,
        "baseline_provenance": baseline_provenance,
        "candidate_documents": len(candidate),
        "baseline_documents": len(baseline),
        "candidate_only_document_ids": sorted(candidate.keys() - baseline.keys()),
        "baseline_only_document_ids": sorted(baseline.keys() - candidate.keys()),
        "primary_metric": PRIMARY,
        "resamples": resamples,
        "random_seed": random_seed,
        "thresholds": _thresholds(
            min_primary_gain, max_companion_loss, max_hallucination_rate
        ),
        "guardrails": guardrails,
        "selection_status": "rejected",
    }
    if not all(guardrails[name] for name in COHORT_GUARDRAILS):
        return report

    document_ids = sorted(candidate)
    candidate_values = np.array([candidate[key] for key in document_ids])
    baseline_values = np.array([baseline[key] for key in document_ids])
    trial = _check_metrics(candidate_values, candidate_metrics)
    control = _check_metrics(baseline_values, baseline_metrics)
    interval = _paired_interval(
        candidate_values, baseline_values, resamples, random_seed
    )
    gain = trial[PRIMARY] - control[PRIMARY]
    companion_gains = {name: trial[name] - control[name] for name in COMPANIONS}
    guardrails.update(
        positive_ci_lower_bound=interval[0] > 0.0,
        minimum_primary_gain=gain >= min_primary_gain
        or isclose(gain, min_primary_gain, abs_tol=1e-12),
        maximum_companion_loss=all(
            value >= -max_companion_loss
            or isclose(value, -max_companion_loss, abs_tol=1e-12)
            for value in companion_gains.values()
        ),
        maximum_hallucination_rate=trial[HALLUCINATION] <= max_hallucination_rate,
    )
    report.update(
        candidate_metrics=trial,
        baseline_metrics=control,
        mean_primary_gain=gain,
        paired_ci_95=interval,
        companion_gains=companion_gains,
        selection_status="approved" if all(guardrails.values()) else "rejected",
    )
    return report
