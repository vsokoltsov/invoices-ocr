import json
import shutil
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
import torch

from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.checkpoint import MT5CheckpointLoader, checkpoint_identity
from app.extraction.mt5.comparison import (
    compare_mt5_validation_runs,
    require_mt5_test_approval,
)
from app.extraction.mt5.evaluation import save_mt5_diagnostics
from app.extraction.mt5.metrics import compute_mt5_body_metrics


def _validation_run(run: Path, case: str, *, constrained: bool = False) -> Path:
    artifacts = MT5Artifacts(run / "output")
    artifacts.prepare()
    checkpoint = {
        "epoch": 2,
        "spatial_mode": "none",
        "max_target_length": 192,
        "multi_page_mode": "head_tail",
        "checkpoint_id": str(uuid4()),
        "model_state_dict": {"weight": torch.tensor([1.0, 2.0])},
    }
    artifacts.save_checkpoint(checkpoint)
    merged = {}
    records = {}
    for index in range(494):
        document_id = f"{index + int(case == 'cohort'):04}"
        records[document_id] = {
            "reference_json": {
                "invoice": {
                    "invoice_number": {"value": "11"},
                    "seller_name": {"value": "Acme"},
                }
            },
            "pages": [{"words": ["Acme", "11", "42"]}],
        }
        invoice = "42"
        if case in {"gain", "companion", "hallucination"} and index < 96:
            invoice = "11"
        elif case == "hallucination" and 96 <= index < 120:
            invoice = "99"
        merged[document_id] = {
            "schema_valid": True,
            "values": {
                "invoice.invoice_number": invoice,
                "invoice.seller_name": "Wrong"
                if case == "companion" and 96 <= index < 112
                else "Acme",
            },
        }
    result, diagnostics = compute_mt5_body_metrics(
        merged, records, epoch=2, split="validation"
    )
    save_mt5_diagnostics(
        run / "diagnostics",
        split="validation",
        epoch=2,
        result=result,
        diagnostics=diagnostics,
    )
    artifacts.save_validation_metrics(
        {
            **asdict(result),
            **checkpoint_identity(checkpoint),
            "selected_epoch": 2,
            "split": "validation",
            "spatial_mode": "none",
            "constrain_decoding": constrained,
            "num_beams": 1,
            "max_target_length": 192,
            "multi_page_mode": "head_tail",
            "use_official_split": True,
            "split_random_seed": 42,
            "validation_document_ids": sorted(merged),
        }
    )
    return artifacts.output_dir


@pytest.mark.parametrize(
    ("case", "status", "failed_guardrail"),
    [
        ("gain", "approved", None),
        ("baseline", "rejected", "minimum_primary_gain"),
        ("cohort", "rejected", "identical_validation_document_ids"),
        ("companion", "rejected", "maximum_companion_loss"),
        ("hallucination", "rejected", "maximum_hallucination_rate"),
    ],
)
def test_validation_comparison_enforces_guardrails(
    tmp_path, case, status, failed_guardrail
):
    baseline = _validation_run(tmp_path / "baseline", "baseline")
    candidate = _validation_run(tmp_path / "candidate", case)

    report = compare_mt5_validation_runs(candidate, baseline.parent, resamples=300)

    assert report["selection_status"] == status
    assert report["candidate_documents"] == report["baseline_documents"] == 494
    if failed_guardrail:
        assert report["guardrails"][failed_guardrail] is False
    else:
        assert all(report["guardrails"].values())
        assert report["mean_primary_gain"] >= 0.01
        assert report["paired_ci_95"][0] > 0.0
    if case == "cohort":
        assert report["candidate_only_document_ids"] == ["0494"]
        assert report["baseline_only_document_ids"] == ["0000"]
        assert report["guardrails"]["positive_ci_lower_bound"] is None
    if case == "baseline":
        assert report["paired_ci_95"] == [0.0, 0.0]


@pytest.mark.parametrize(
    ("candidate_contract", "baseline_contract"),
    [
        ("mt5_body_v1", "mt5_body_v2"),
        ("mt5_body_v2", "mt5_body_v1"),
        ("mt5_body_v1", "mt5_body_v1"),
        pytest.param(None, None, id="no-contract"),
    ],
)
def test_compare_mt5_validation_runs_requires_both_metric_contracts_v2(
    tmp_path: Path, candidate_contract: str | None, baseline_contract: str | None
) -> None:
    candidate = _validation_run(tmp_path / "candidate", "gain")
    baseline = _validation_run(tmp_path / "baseline", "baseline")
    for output, contract in (
        (candidate, candidate_contract),
        (baseline, baseline_contract),
    ):
        artifacts = MT5Artifacts(output)
        metrics = artifacts.read_json(artifacts.validation_metrics_path)
        if contract is None:
            del metrics["metric_contract"]
        else:
            metrics["metric_contract"] = contract
        artifacts.save_validation_metrics(metrics)

    report = compare_mt5_validation_runs(candidate, baseline, resamples=10)

    assert report["selection_status"] == "rejected"
    assert report["guardrails"]["matching_metric_contract"] is False
    assert report["guardrails"]["positive_ci_lower_bound"] is None


def test_validation_comparison_rejects_stale_diagnostics(tmp_path):
    baseline = _validation_run(tmp_path / "baseline", "baseline")
    candidate = _validation_run(tmp_path / "candidate", "gain")
    path = candidate / "validation_metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["selected_epoch"] = 3
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Diagnostics do not match validation epoch 3"):
        compare_mt5_validation_runs(candidate, baseline, resamples=10)


@pytest.fixture(scope="module")
def comparison_evidence(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MT5Artifacts, dict]:
    root = tmp_path_factory.mktemp("comparison")
    baseline = _validation_run(root / "baseline", "baseline")
    candidate = _validation_run(root / "candidate", "gain", constrained=True)
    return MT5Artifacts(candidate), compare_mt5_validation_runs(candidate, baseline)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("control", None),
        ("poor_accuracy", "normalized document accuracy"),
        ("wrong_epoch", "selected epoch and decoding policy"),
        ("wrong_policy", "selected epoch and decoding policy"),
        ("short_cohort", "ordered official 494-document validation cohort"),
        ("unordered_cohort", "ordered official 494-document validation cohort"),
        ("unofficial_split", "ordered official 494-document validation cohort"),
        ("requested_seed", "ordered official 494-document validation cohort"),
        ("different_checkpoint", "selected checkpoint weights"),
        ("swapped_weights", "selected checkpoint weights"),
        ("candidate", "requires --compare-validation approval"),
        ("swapped_report_policy", "requires an approved comparison"),
        ("partial_report", "requires an approved comparison"),
        ("noncanonical_report", "requires an approved comparison"),
        ("weakened_threshold", "requires an approved comparison"),
        ("false_guardrail", "requires an approved comparison"),
        ("missing_metric_contract_guardrail", "requires an approved comparison"),
        ("swapped_candidate_metric_contract", "requires an approved comparison"),
        ("swapped_baseline_metric_contract", "requires an approved comparison"),
        ("approved", None),
    ],
)
def test_held_out_gate_requires_approval_of_selected_checkpoint(
    tmp_path, comparison_evidence, case, error
):
    source, original_report = comparison_evidence
    artifacts = MT5Artifacts(tmp_path)
    checkpoint = source.load_checkpoint()
    metrics = source.read_json(source.validation_metrics_path)
    report = deepcopy(original_report)
    constrained = case in {
        "candidate",
        "swapped_report_policy",
        "partial_report",
        "noncanonical_report",
        "weakened_threshold",
        "false_guardrail",
        "missing_metric_contract_guardrail",
        "swapped_candidate_metric_contract",
        "swapped_baseline_metric_contract",
        "approved",
    }
    metrics["constrain_decoding"] = constrained
    requested_seed = 42
    if case == "poor_accuracy":
        metrics["normalized_document_accuracy"] = 0.14
    elif case == "wrong_epoch":
        metrics["selected_epoch"] = 1
    elif case == "wrong_policy":
        metrics["num_beams"] = 2
    elif case == "short_cohort":
        metrics["validation_document_ids"].pop()
    elif case == "unordered_cohort":
        metrics["validation_document_ids"].reverse()
    elif case == "unofficial_split":
        metrics["use_official_split"] = False
    elif case == "requested_seed":
        requested_seed = 7
    elif case == "different_checkpoint":
        checkpoint["checkpoint_id"] = str(uuid4())
    elif case == "swapped_weights":
        checkpoint["model_state_dict"]["weight"][0] = 3.0
    elif case == "swapped_report_policy":
        report["candidate_provenance"]["constrain_decoding"] = False
    elif case == "partial_report":
        del report["candidate_metrics"]["schema_validity_rate"]
    elif case == "noncanonical_report":
        report["resamples"] = 300
    elif case == "weakened_threshold":
        report["thresholds"]["min_primary_gain"] = 0.0
    elif case == "false_guardrail":
        report["guardrails"]["maximum_hallucination_rate"] = False
    elif case == "missing_metric_contract_guardrail":
        del report["guardrails"]["matching_metric_contract"]
    elif case == "swapped_candidate_metric_contract":
        metrics["metric_contract"] = "mt5_body_v1"
    elif case == "swapped_baseline_metric_contract":
        report["baseline_provenance"]["metric_contract"] = "mt5_body_v1"
    if constrained and case != "candidate":
        metrics["comparison_path"] = artifacts.save_validation_comparison(report).name
    artifacts.save_validation_metrics(metrics)

    def check_approval() -> None:
        require_mt5_test_approval(
            artifacts,
            checkpoint,
            num_beams=1,
            constrain_decoding=constrained,
            split_random_seed=requested_seed,
        )

    if error is None:
        check_approval()
    else:
        with pytest.raises(ValueError, match=error):
            check_approval()


def test_published_comparison_evidence_resolves_after_bundle_moves(
    tmp_path, comparison_evidence
):
    source, report = comparison_evidence
    artifacts = MT5Artifacts(tmp_path / "bundle")
    artifacts.save_checkpoint(source.load_checkpoint())
    artifacts.processor_dir.mkdir()
    for path in (
        artifacts.test_metrics_path,
        artifacts.history_path,
        artifacts.config_path,
        artifacts.manifest_path,
    ):
        path.touch()
    metrics = source.read_json(source.validation_metrics_path)
    metrics["comparison_path"] = artifacts.save_validation_comparison(report).name
    artifacts.save_validation_metrics(metrics)
    files = artifacts.publication_files()
    assert files["validation_comparison.json"] == artifacts.validation_comparison_path

    moved = MT5Artifacts(tmp_path / "moved")
    shutil.move(artifacts.output_dir, moved.output_dir)
    require_mt5_test_approval(
        moved, moved.load_checkpoint(), num_beams=1, constrain_decoding=True
    )


def test_checkpoint_save_assigns_a_fresh_identity_to_each_save(tmp_path: Path) -> None:
    artifacts = MT5Artifacts(tmp_path)
    model = Mock()
    model.state_dict.return_value = {"weight": torch.tensor([1.0, 2.0])}
    model.backbone.config.to_dict.return_value = {}
    model.model_name = "tiny"
    loader = MT5CheckpointLoader(artifacts)
    first, second = [
        loader.save(
            model,
            epoch=2,
            score=1.0,
            max_source_length=64,
            max_target_length=192,
            multi_page_mode="head_tail",
            spatial_mode="none",
            num_beams=1,
            constrain_decoding=False,
            field_to_entity={},
        )
        for _ in range(2)
    ]

    assert (
        UUID(first["checkpoint_id"]).version
        == UUID(second["checkpoint_id"]).version
        == 4
    )
    assert first["checkpoint_id"] != second["checkpoint_id"]
    assert first["checkpoint_weights_sha256"] == second["checkpoint_weights_sha256"]
    assert checkpoint_identity(loader.read()) == second
