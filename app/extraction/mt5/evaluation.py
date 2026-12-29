"""mT5 body evaluation, generation decoding, and diagnostic export."""

import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from app.aggregates.mt5.params import MT5CheckpointMetric, MT5MultiPageMode
from app.extraction.mt5.artifacts import MT5Artifacts
from app.extraction.mt5.codec import MT5TargetCodec
from app.extraction.mt5.metrics import (
    MT5EvaluationResult,
    compute_mt5_body_metrics,
    merge_page_chunk_predictions,
)
from app.extraction.mt5.model import MT5FieldGenerator
from app.extraction.progress import timed_batches


class MT5BodyEvaluator:
    """Generate canonical target strings and score mT5 body predictions."""

    def __init__(
        self,
        model: MT5FieldGenerator,
        tokenizer,
        device: torch.device,
        *,
        artifacts: MT5Artifacts | None = None,
        checkpoint_metric: MT5CheckpointMetric
        | str = MT5CheckpointMetric.MT5_BODY_HYBRID,
        max_target_length: int = 256,
        num_beams: int = 1,
        constrain_decoding: bool = False,
        multi_page_mode: MT5MultiPageMode | str = MT5MultiPageMode.HEAD_TAIL,
        use_official_split: bool = True,
        split_random_seed: int = 42,
        train_val_vendor_overlap: float = 0.0,
        split: str = "validation",
    ) -> None:
        """Configure evaluation settings and optional diagnostics storage."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.artifacts = artifacts
        self.checkpoint_metric = MT5CheckpointMetric(checkpoint_metric)
        self.max_target_length = max_target_length
        self.num_beams = num_beams
        self.constrain_decoding = constrain_decoding
        self.multi_page_mode = MT5MultiPageMode(multi_page_mode)
        self.use_official_split = use_official_split
        self.split_random_seed = split_random_seed
        self.validation_document_ids: list[str] = []
        self.train_val_vendor_overlap = train_val_vendor_overlap
        self.split = split
        self.codec = MT5TargetCodec()

    @property
    def validation_provenance(self) -> dict[str, Any]:
        """Record the validation cohort and the effective decoder settings."""
        return {
            "validation_document_ids": self.validation_document_ids,
            "use_official_split": self.use_official_split,
            "split_random_seed": self.split_random_seed,
            "num_beams": self.num_beams,
            "constrain_decoding": self.constrain_decoding,
            "max_target_length": self.max_target_length,
            "multi_page_mode": self.multi_page_mode.value,
        }

    def evaluate(
        self,
        loader: DataLoader,
        epoch: int,
        *,
        split: str | None = None,
        run_generation: bool = True,
    ) -> MT5EvaluationResult:
        """Compute validation loss and optionally score and export predictions."""
        split = split or self.split
        self.model.eval()
        chunks_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        total_loss = 0.0
        total_batches = 0
        non_blocking = self.device.type == "cuda"
        with torch.inference_mode():
            for batch in timed_batches(loader, f"{split.title()} epoch {epoch}"):
                input_ids = batch["input_ids"].to(
                    self.device, non_blocking=non_blocking
                )
                attention_mask = batch["attention_mask"].to(
                    self.device, non_blocking=non_blocking
                )
                labels = batch.get("labels")
                if labels is not None:
                    labels = labels.to(self.device, non_blocking=non_blocking)
                    with self.model.autocast(self.device):
                        loss = getattr(
                            self.model(input_ids, attention_mask, labels), "loss", None
                        )
                    if loss is not None and torch.isfinite(loss):
                        total_loss += float(loss.item())
                        total_batches += 1
                if not run_generation:
                    continue
                generated = self.model.generate(
                    self.tokenizer,
                    input_ids,
                    attention_mask,
                    num_beams=self.num_beams,
                    max_new_tokens=self.max_target_length,
                    constrain_decoding=self.constrain_decoding,
                    return_scores=self.multi_page_mode == MT5MultiPageMode.PAGE_CHUNK,
                )
                for index, (document_id, chunk_index, text) in enumerate(
                    zip(
                        batch["document_id"],
                        batch["chunk_index"],
                        generated.texts,
                        strict=True,
                    )
                ):
                    parsed = self.codec.parse(text)
                    chunks_by_document[document_id].append(
                        {
                            "chunk_index": chunk_index,
                            "schema_valid": parsed.schema_valid,
                            "schema_failure_reason": parsed.failure_reason,
                            "values": parsed.values,
                            "field_scores": generated.field_scores[index]
                            if index < len(generated.field_scores)
                            else {},
                        }
                    )
        loss = total_loss / total_batches if total_batches else 0.0
        if not run_generation:
            return MT5EvaluationResult(
                loss=loss,
                score=0.0,
                schema_validity_rate=0.0,
                whitespace_document_accuracy=0.0,
                normalized_document_accuracy=0.0,
                scalar_fields_normalized_accuracy=0.0,
                party_fields_mean_anls=0.0,
                ungrounded_digit_hallucination_rate=0.0,
                missing_field_rate_mean=0.0,
                missing_field_rate_micro=0.0,
                mt5_body_hybrid=0.0,
                entity_precision=0.0,
                entity_recall=0.0,
                entity_f1=0.0,
                entity_report={},
                train_val_vendor_overlap=self.train_val_vendor_overlap,
                generation_evaluated=False,
            )
        # Equal-confidence predictions must retain their original page order.
        merged = merge_page_chunk_predictions(
            {
                document_id: sorted(chunks, key=lambda chunk: chunk["chunk_index"])
                for document_id, chunks in chunks_by_document.items()
            }
        )
        if split == "validation":
            self.validation_document_ids = sorted(merged)
        records_by_id = {
            record["document_id"]: record
            for record in getattr(loader.dataset, "records", [])
        }
        result, diagnostics = compute_mt5_body_metrics(
            merged,
            records_by_id,
            epoch=epoch,
            split=split,
            checkpoint_metric=self.checkpoint_metric,
        )
        result = replace(
            result, loss=loss, train_val_vendor_overlap=self.train_val_vendor_overlap
        )
        if self.artifacts is not None and self.artifacts.diagnostics_dir is not None:
            save_mt5_diagnostics(
                self.artifacts.diagnostics_dir,
                split=split,
                epoch=epoch,
                result=result,
                diagnostics=diagnostics,
            )
        return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write CSV rows with stable union columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    else:
        columns = ["document_id"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_mt5_diagnostics(
    diagnostics_dir: Path,
    *,
    split: str,
    epoch: int,
    result: MT5EvaluationResult,
    diagnostics: dict[str, Any],
) -> None:
    """Write the results-analysis compatible diagnostics bundle for one split."""
    directory = Path(diagnostics_dir) / split
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(directory / "document_fields.csv", diagnostics["document_fields"])
    _write_csv(directory / "entity_errors.csv", diagnostics["entity_errors"])
    per_entity_rows = [
        {
            "entity": entity,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1-score": values["f1-score"],
            "support": values["support"],
            "epoch": epoch,
            "split": split,
        }
        for entity, values in result.entity_report.items()
    ]
    _write_csv(directory / "per_entity.csv", per_entity_rows)
    payload = {
        **result.__dict__,
        "documents": diagnostics["documents"],
        "split": split,
        "epoch": epoch,
    }
    (directory / "document_metrics.jsonl").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    contract = {
        "version": "mt5-body-v2",
        "mode": "body",
        "decoder": "mt5_greedy_or_beam_with_atomic_slot_codec",
        "schema": "zero_regex_atomic_slots",
        "reference_leakage_in_inference": result.reference_leakage_in_inference,
    }
    (directory / "prediction_contract.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
