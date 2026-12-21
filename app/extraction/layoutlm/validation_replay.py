"""Replay saved validation cells without exposing references to row assembly."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from app.extraction.layoutlm.line_items import LineItemRowClusterer, TableRegionDetector
from app.extraction.layoutlm.replay_audit import ReplayAudit, RowFailureAudit
from app.extraction.line_item_evaluation import LineItemRowEvaluator, _decimal


@dataclass
class ValidationReplay:
    """Compare opt-in decoders against exact saved baseline rows."""

    @staticmethod
    def paired_bootstrap_95(deltas: np.ndarray, *, resamples: int) -> list[float]:
        """Return the seeded 95% bootstrap interval for paired document changes."""
        random = np.random.default_rng(42)
        samples = [
            float(random.choice(deltas, size=len(deltas), replace=True).mean())
            for _ in range(resamples)
        ]
        return np.quantile(samples, [0.025, 0.975]).tolist()

    def predict(
        self,
        entities: list[dict],
        auxiliary: list[dict],
        decoder: LineItemRowClusterer,
        *,
        numeric_trace: list[dict] | None = None,
    ) -> list[dict]:
        """Keep reference data outside the prediction interface."""
        regions = TableRegionDetector().detect(entities, auxiliary)
        return decoder.cluster(
            entities,
            regions,
            auxiliary,
            numeric_trace=numeric_trace,
            document_footers=[
                span for span in auxiliary if span["entity"].startswith("TABLE_FOOTER_")
            ],
        )

    @staticmethod
    def price_audit(
        cells: list[dict], auxiliary: list[dict], decoder: LineItemRowClusterer
    ) -> list[dict]:
        """Record predicted column evidence without consulting references."""
        records = []
        membership_by_region = {}
        regions = TableRegionDetector().detect(
            cells, auxiliary, membership_by_region=membership_by_region
        )
        footer_pair = decoder._has_net_footer_pair(auxiliary)
        for region in regions:
            membership = membership_by_region.get((region["page"], region["header_y"]))
            net_footer_context = footer_pair and not decoder._has_gross_header(
                membership
            )
            candidates = [
                cell
                for cell in cells
                if cell["page"] == region["page"]
                and region["header_y"] <= cell["bbox"][1]
                and cell["bbox"][3] <= region["footer_y"]
            ]
            for cell in candidates:
                if cell["label"] not in {"items.unit_price", "items.total_price"}:
                    continue
                name = "unit_price" if cell["label"] == "items.unit_price" else "amount"
                columns = region["columns"]
                net, gross = columns.get(f"{name}_net"), columns.get(f"{name}_gross")
                conflicting = bool(
                    net and gross and min(net[1], gross[1]) > max(net[0], gross[0])
                )
                group = (
                    "conflicting"
                    if conflicting
                    else "both"
                    if net and gross
                    else "net"
                    if net
                    else "gross"
                    if gross
                    else "none"
                )
                omitted = decoder._consistent_net_column(cell, region, candidates)
                score = decoder._numeric_score(
                    cell, region, auxiliary, net_footer_context
                )
                overlap = decoder._distractor_marginal(cell, auxiliary)
                reason = (
                    "consistent_net_column"
                    if omitted
                    else "low_score"
                    if score < decoder.min_numeric_score
                    else "net_or_tax_overlap"
                    if overlap >= cell.get("confidence", 1.0)
                    else "retained_candidate"
                )
                records.append(
                    {
                        "page": cell["page"],
                        "label": cell["label"],
                        "bbox": cell["bbox"],
                        "text": cell["text"],
                        "gross_confidence": cell.get("confidence", 1.0),
                        "overlapping_net_or_tax_score": overlap,
                        "columns": columns,
                        "header_group": group,
                        "score": score,
                        "reason": reason,
                    }
                )
        return records

    @staticmethod
    def value_recall(rows: list[dict], reference: list[dict], field: str) -> dict:
        """Count each normalized value at most once per occurrence."""
        actual = [_decimal(row["fields"].get(field)) for row in rows]
        expected = []
        nonempty_support = 0
        for row in reference:
            value = row.get("fields", {}).get(field)
            if isinstance(value, dict):
                value = value.get("value")
            nonempty_support += value not in (None, "")
            expected.append(_decimal(value))
        predicted_counts = Counter(value for value in actual if value is not None)
        reference_counts = Counter(value for value in expected if value is not None)
        return {
            "correct": sum((predicted_counts & reference_counts).values()),
            "support": sum(reference_counts.values()),
            "nonempty_support": nonempty_support,
            "unparseable_count": nonempty_support - sum(reference_counts.values()),
            "predicted_normalized": [
                str(value) if value is not None else None for value in actual
            ],
            "reference_normalized": [
                str(value) if value is not None else None for value in expected
            ],
        }

    @staticmethod
    def summary(metrics: list[dict]) -> dict:
        """Aggregate document scores and numeric value counts."""
        descriptions = [
            row["item_description_mean_anls"]
            for row in metrics
            if row["item_description_mean_anls"] is not None
        ]
        return {
            **{
                key: sum(row[key] for row in metrics)
                for key in ("correct_rows", "predicted_rows", "reference_rows")
            },
            "mean_row_f1": sum(row["bipartite_row_f1_2d"] for row in metrics)
            / len(metrics),
            "mean_description_anls": sum(descriptions) / len(descriptions)
            if descriptions
            else None,
            "description_documents": len(descriptions),
            **{
                field: {
                    key: sum(row[field][key] for row in metrics)
                    for key in (
                        "correct",
                        "support",
                        "nonempty_support",
                        "unparseable_count",
                    )
                }
                for field in ("quantity", "unit_price", "total_price")
            },
        }

    def _trace(
        self,
        cells: list[dict],
        auxiliary: list[dict],
        decoder: LineItemRowClusterer,
        ordinary: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        """Verify that diagnostic rows are equivalent to ordinary rows."""
        bands: list[dict] = []
        traced = self.predict(
            cells,
            auxiliary,
            replace(decoder, include_provenance=True),
            numeric_trace=bands,
        )
        stripped = [
            {
                key: value
                for key, value in row.items()
                if key not in {"description_provenance", "numeric_provenance"}
            }
            for row in traced
        ]
        if stripped != ordinary:
            raise ValueError("Traced rows differ from ordinary rows")
        return traced, bands

    def compare(
        self,
        documents: list[dict],
        decoder: LineItemRowClusterer,
        *,
        source_policy: LineItemRowClusterer | None = None,
        control_policy: LineItemRowClusterer | None = None,
    ) -> dict:
        """Return paired document changes with a seeded bootstrap interval."""
        if not documents:
            raise ValueError("Validation documents are required")
        ids = [document["document_id"] for document in documents]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate validation document IDs")
        records: list[dict] = []
        evaluator = LineItemRowEvaluator()
        source_policy = source_policy or LineItemRowClusterer(
            preserve_single_anchor_descriptions=False
        )
        control_policy = control_policy or LineItemRowClusterer(
            preserve_single_anchor_descriptions=decoder.omit_confirmed_net_amount
        )
        for document in documents:
            cells, auxiliary = document["entities"], document["auxiliary_spans"]
            frozen_cells = deepcopy(cells)
            frozen_auxiliary = deepcopy(auxiliary)
            source_rows = self.predict(
                cells, auxiliary, replace(source_policy, include_provenance=False)
            )
            if source_rows != document["rows"]:
                raise ValueError(f"Source rows differ: {document['document_id']}")
            baseline = self.predict(
                cells, auxiliary, replace(control_policy, include_provenance=False)
            )
            _, control_bands = self._trace(cells, auxiliary, control_policy, baseline)
            reference = document["reference_json"]["items"]
            spatial_before = evaluator.spatial_f1(cells, reference)
            predicted = self.predict(
                cells, auxiliary, replace(decoder, include_provenance=False)
            )
            spatial_equal = spatial_before == evaluator.spatial_f1(cells, reference)
            traced, bands = self._trace(cells, auxiliary, decoder, predicted)
            provenance = [
                fragment for row in traced for fragment in row["description_provenance"]
            ]
            keys = [
                (fragment["source_index"], fragment["fragment_index"])
                for fragment in provenance
            ]
            if len(keys) != len(set(keys)):
                raise ValueError(
                    f"Description fragment reused: {document['document_id']}"
                )
            if cells != frozen_cells or auxiliary != frozen_auxiliary:
                raise ValueError("Decoder changed fixed cells or auxiliary spans")
            reference = document["reference_json"]["items"]
            before = evaluator.evaluate(baseline, reference)
            after = evaluator.evaluate(predicted, reference)
            for metrics, rows in ((before, baseline), (after, predicted)):
                for field in ("quantity", "unit_price", "total_price"):
                    metrics[field] = self.value_recall(rows, reference, field)
            baseline_failures = RowFailureAudit.compare(baseline, reference)
            failures = RowFailureAudit.compare(predicted, reference)
            control_complete, candidate_complete = (
                {pair["reference_index"] for pair in audit["pairs"] if pair["complete"]}
                for audit in (baseline_failures, failures)
            )
            records.append(
                {
                    "document_id": document["document_id"],
                    "baseline": before,
                    "candidate": after,
                    "rows": predicted,
                    "reference_raw": reference,
                    "row_failures": failures,
                    "numeric_decisions": RowFailureAudit.numeric_decisions(
                        predicted, bands, failures
                    ),
                    "control_numeric_decisions": RowFailureAudit.numeric_decisions(
                        baseline, control_bands, baseline_failures
                    ),
                    "complete_matches_gained": len(
                        candidate_complete - control_complete
                    ),
                    "complete_matches_lost": len(control_complete - candidate_complete),
                    "changed": predicted != baseline,
                    "stratum": "none"
                    if before["reference_rows"] == 0
                    else "one"
                    if before["reference_rows"] == 1
                    else "multiple",
                    "fixed_cells": True,
                    "strict_bio_status": "verified_unchanged_cells",
                    "raw_box_spatial_f1": spatial_before,
                    "exported_ocr_snapped_spatial_f1": document.get(
                        "row_metrics", {}
                    ).get("spatial_occurrence_f1"),
                    "spatial_status": "verified_equal"
                    if spatial_equal
                    else "different",
                    "vendor_group": document.get("vendor_group", "unknown"),
                    "fragment_audit": ReplayAudit.fragments(cells, predicted),
                    "description_provenance": [
                        row["description_provenance"] for row in traced
                    ],
                    "extraction_audit": ReplayAudit.extraction(
                        document.get("full_head_evidence", [])
                    ),
                    "full_head_evidence_available": "full_head_evidence" in document,
                    "price_audit": self.price_audit(cells, auxiliary, decoder),
                    "delta": after["bipartite_row_f1_2d"]
                    - before["bipartite_row_f1_2d"],
                }
            )
        deltas = np.array([record["delta"] for record in records])
        interval = self.paired_bootstrap_95(deltas, resamples=10000)
        guardrails = {}
        fields = ("unit_price", "total_price")
        if decoder.omit_confirmed_net_amount:
            fields += ("quantity",)
        for field in fields:
            support = sum(record["baseline"][field]["support"] for record in records)
            difference = sum(
                record["candidate"][field]["correct"]
                - record["baseline"][field]["correct"]
                for record in records
            )
            guardrails[field] = difference / support >= -0.005 if support else True
        description = [
            record
            for record in records
            if record["baseline"]["item_description_mean_anls"] is not None
        ]
        guardrails["description"] = (
            not description
            or sum(
                record["candidate"]["item_description_mean_anls"]
                - record["baseline"]["item_description_mean_anls"]
                for record in description
            )
            / len(description)
            >= -0.005
        )
        guardrails["complete_rows"] = (
            sum(
                record["candidate"]["correct_rows"] - record["baseline"]["correct_rows"]
                for record in records
            )
            >= 0
        )
        guardrails["row_gain"] = float(deltas.mean()) >= 0.01 and interval[0] > 0
        groups = {}
        for category in ("stratum", "vendor_group"):
            grouped = {}
            for record in records:
                group = grouped.setdefault(
                    str(record[category]),
                    {"documents": 0, "sum_delta": 0.0, "improved": 0, "declined": 0},
                )
                group["documents"] += 1
                group["sum_delta"] += record["delta"]
                group["improved"] += int(record["delta"] > 0)
                group["declined"] += int(record["delta"] < 0)
            groups[category] = {
                key: {**value, "mean_delta": value["sum_delta"] / value["documents"]}
                for key, value in grouped.items()
            }
        changed = [record["document_id"] for record in records if record["changed"]]
        rejection_reasons = [key for key, passed in guardrails.items() if not passed]
        if decoder.omit_confirmed_net_amount and not changed:
            rejection_reasons.append("no_op")
        if any(record["spatial_status"] != "verified_equal" for record in records):
            rejection_reasons.append("raw_box_spatial_f1")
        if any(
            record["strict_bio_status"] != "verified_unchanged_cells"
            for record in records
        ):
            rejection_reasons.append("strict_bio")
        return {
            "groups": groups,
            "numeric_decision_summary": RowFailureAudit.numeric_summary(
                [record["numeric_decisions"] for record in records]
            ),
            "control_numeric_decision_summary": RowFailureAudit.numeric_summary(
                [record["control_numeric_decisions"] for record in records]
            ),
            "complete_matches_gained": sum(
                record["complete_matches_gained"] for record in records
            ),
            "complete_matches_lost": sum(
                record["complete_matches_lost"] for record in records
            ),
            "changed_documents": changed,
            "rejection_reasons": rejection_reasons,
            "row_failure_summary": RowFailureAudit.summary(
                [record["row_failures"] for record in records]
            ),
            "control_summary": self.summary([record["baseline"] for record in records]),
            "candidate_summary": self.summary(
                [record["candidate"] for record in records]
            ),
            "guardrails": guardrails,
            "documents": records,
            "mean_delta": float(deltas.mean()),
            "bootstrap_95": interval,
            "improved": int((deltas > 0).sum()),
            "declined": int((deltas < 0).sum()),
            "seed": 42,
            "resamples": 10000,
            "selection_status": "rejected" if rejection_reasons else "approved",
            "source_policy": asdict(source_policy),
            "control_policy": asdict(control_policy),
            "candidate_policy": asdict(decoder),
        }


@dataclass
class ValidationReplayCommand:
    """Require the frozen validation cohort before replaying exported cells."""

    split_sha256: str = (
        "24302c9b58d7d87315e076ec8adbf39857a3956960264dfac7ea7f2738612d4c"
    )

    expected_by_version: ClassVar[dict] = {
        2: {
            "correct_rows": 1097,
            "predicted_rows": 2639,
            "reference_rows": 2645,
            "mean_f1": 0.440543576,
            "description": 0.699998100,
            "unit_price": (972, 1167),
            "total_price": (1234, 1645),
        },
        3: {
            "correct_rows": 1170,
            "predicted_rows": 2678,
            "reference_rows": 2645,
            "mean_f1": 0.463075417,
            "description": 0.726145992,
            "unit_price": (968, 1167),
            "total_price": (1315, 1645),
        },
    }
    export_hashes: ClassVar[dict] = {
        2: "742960ddbae6f6eacb5fdc8b14c75469b2b52db9a7dcd42f4102b3ff6d4adc65",
        3: "85b14599d24dddc0b943478262c841c96f8c87cd57293f4e69631a59ad24f037",
    }
    reference_counts: ClassVar[dict] = {
        "quantity": (1319, 6),
        "unit_price": (1175, 8),
        "total_price": (1651, 6),
    }
    cohort_size: int = 450
    description_documents: int = 302

    def validation_ids(self, manifest: Path) -> set[str]:
        """Read the exact accepted validation cohort from the pinned manifest."""
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != self.split_sha256:
            raise ValueError("Split manifest SHA-256 differs")
        return self.accepted_validation_ids(manifest)

    def accepted_validation_ids(self, manifest: Path) -> set[str]:
        """Select accepted validation documents from a verified split."""
        with manifest.open(newline="") as stream:
            accepted = [
                row
                for row in csv.DictReader(stream)
                if row["accepted"].lower() == "true"
            ]
        expected = [
            row["document_id"]
            for row in accepted
            if row["split"] in {"validation", "val"}
        ]
        ids = set(expected)
        if (
            len(ids) != self.cohort_size
            or len(expected) != len(ids)
            or any(
                row["document_id"] in ids and row["split"] not in {"validation", "val"}
                for row in accepted
            )
        ):
            raise ValueError("Expected exactly the 450 accepted validation IDs")
        return ids

    def load(self, export: Path, manifest: Path) -> list[dict]:
        """Reject test documents, changed manifests, and incomplete exports."""
        expected = self.validation_ids(manifest)
        with export.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if any("epoch" not in record for record in records):
            raise ValueError("Export record is missing epoch metadata")
        documents = [record for record in records if record["epoch"] == 10]
        if (
            len(documents) != self.cohort_size
            or {doc["document_id"] for doc in documents} != expected
        ):
            raise ValueError("Expected exactly the 450 accepted validation IDs")
        return documents

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        """Register the frozen replay options for both CLI entry points."""
        parser.add_argument("--export", type=Path, required=True)
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--prediction-contract", type=Path)
        parser.add_argument(
            "--control", choices=("split", "saved", "preserve"), default="split"
        )
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--omit-net-unit-price", action="store_true")
        parser.add_argument("--omit-net-amount", action="store_true")
        parser.add_argument("--omit-confirmed-net-amount", action="store_true")
        parser.add_argument("--description-geometry", action="store_true")
        parser.add_argument(
            "--preserve-single-anchor-descriptions",
            action=argparse.BooleanOptionalAction,
            default=False,
        )

    def run(self) -> None:
        """Run the standalone replay command."""
        parser = argparse.ArgumentParser(description=__doc__)
        self.add_arguments(parser)
        self.execute(parser.parse_args(), parser)

    def execute(
        self, args: argparse.Namespace, parser: argparse.ArgumentParser
    ) -> None:
        """Write a separate report without changing source exports."""
        if args.omit_confirmed_net_amount:
            if (
                args.control != "preserve"
                or not args.preserve_single_anchor_descriptions
            ):
                parser.error(
                    "--omit-confirmed-net-amount requires --control preserve "
                    "and --preserve-single-anchor-descriptions"
                )
            if (
                args.omit_net_unit_price
                or args.omit_net_amount
                or args.description_geometry
            ):
                parser.error(
                    "--omit-confirmed-net-amount cannot be combined with older omission "
                    "or description geometry options"
                )

        contract_path = args.prediction_contract or args.export.with_name(
            "prediction_contract.json"
        )
        try:
            contract = json.loads(contract_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("Prediction contract is missing or invalid") from error
        version = contract.get("version")
        policy_by_version = {
            2: ("page-local geometric bands", False),
            3: (
                "page-local geometric bands with single-anchor BIO description preservation",
                True,
            ),
        }
        if (
            contract.get("mode") != "line_items"
            or version not in policy_by_version
            or contract.get("row_grouping") != policy_by_version[version][0]
        ):
            raise ValueError("Prediction contract metadata is inconsistent")
        documents = self.load(args.export, args.manifest)
        decoder = LineItemRowClusterer(
            omit_net_unit_price=args.omit_net_unit_price,
            omit_net_amount=args.omit_net_amount,
            omit_confirmed_net_amount=args.omit_confirmed_net_amount,
            use_description_geometry=args.description_geometry,
            preserve_single_anchor_descriptions=args.preserve_single_anchor_descriptions,
        )
        source_policy = LineItemRowClusterer(
            preserve_single_anchor_descriptions=policy_by_version[version][1]
        )
        control_policy = (
            source_policy
            if args.control == "saved"
            else LineItemRowClusterer(
                preserve_single_anchor_descriptions=args.control == "preserve"
            )
        )
        replay = ValidationReplay()
        export_hash = hashlib.sha256(args.export.read_bytes()).hexdigest()
        if export_hash != self.export_hashes[version]:
            raise ValueError("Source export SHA-256 differs")
        baseline = []
        for doc in documents:
            rows = replay.predict(
                doc["entities"], doc["auxiliary_spans"], source_policy
            )
            if rows != doc["rows"]:
                raise ValueError(f"Source rows differ: {doc['document_id']}")
            reference = doc["reference_json"]["items"]
            metrics = LineItemRowEvaluator().evaluate(rows, reference)
            for field in ("quantity", "unit_price", "total_price"):
                metrics[field] = replay.value_recall(rows, reference, field)
            baseline.append(metrics)
        expected_source = self.expected_by_version[version]
        expected_counts = {
            key: expected_source[key]
            for key in ("correct_rows", "predicted_rows", "reference_rows")
        }
        for field, expected in expected_counts.items():
            if sum(metrics[field] for metrics in baseline) != expected:
                raise ValueError(f"Baseline control differs: {field}")
        mean_f1 = sum(metrics["bipartite_row_f1_2d"] for metrics in baseline) / len(
            baseline
        )
        if abs(mean_f1 - expected_source["mean_f1"]) > 0.0000005:
            raise ValueError("Baseline control differs: mean row F1")
        descriptions = [
            metrics["item_description_mean_anls"]
            for metrics in baseline
            if metrics["item_description_mean_anls"] is not None
        ]
        if (
            len(descriptions) != self.description_documents
            or abs(
                (sum(descriptions) / len(descriptions) if descriptions else 0)
                - expected_source["description"]
            )
            > 0.0000005
        ):
            raise ValueError("Baseline control differs: description ANLS")
        for field, counts in (
            ("unit_price", expected_source["unit_price"]),
            ("total_price", expected_source["total_price"]),
        ):
            actual = tuple(
                sum(metrics[field][key] for metrics in baseline)
                for key in ("correct", "support")
            )
            if actual != counts:
                raise ValueError(f"Baseline control differs: {field} recall")
        for field, counts in self.reference_counts.items():
            actual_counts = tuple(
                sum(row[field][key] for row in baseline)
                for key in ("nonempty_support", "unparseable_count")
            )
            if actual_counts != counts:
                raise ValueError(f"Source reference counts differ: {field}")
        result = ValidationReplay().compare(
            documents,
            decoder,
            source_policy=source_policy,
            control_policy=control_policy,
        )
        result["source_summary"] = replay.summary(baseline)
        result["fixed_cell_guards"] = {
            "strict_bio": "verified_unchanged_cells",
            "spatial": "verified_equal"
            if all(
                record["spatial_status"] == "verified_equal"
                for record in result["documents"]
            )
            else "different",
        }
        result.update(
            split_sha256=self.split_sha256,
            settings=asdict(decoder),
            source_contract=contract,
            source_contract_path=str(contract_path),
            export_sha256=export_hash,
            control=args.control,
            epoch=10,
        )
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    ValidationReplayCommand().run()
