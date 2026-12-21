"""Tune grouped CRF decoding on validation data without another model pass."""

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.extraction.batches import autocast_context
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.evaluation import LayoutLMEvaluation
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.supervision import map_public_labels, public_label_lookup
from app.extraction.layoutlm.validation_replay import ValidationReplay
from app.extraction.metrics import WindowMetrics
from app.extraction.progress import timed_batches
from app.extraction.schema import InvoiceLabelSchema


@dataclass(frozen=True)
class ConfidenceTrial:
    """Keep the validation scores for one bias and confidence threshold."""

    score: float
    confidence: float
    entity_f1: float
    bipartite_row_f1_2d: float = 0.0
    spatial_occurrence_f1: float = 0.0
    item_description_mean_anls: float | None = None
    row_f1_by_document: tuple[float, ...] = ()

    def improves_on(self, initial: "ConfidenceTrial") -> bool:
        """Check line-item gains against the initial bias at its best threshold."""
        if self.score <= initial.score:
            return False
        for value, baseline in (
            (self.entity_f1, initial.entity_f1),
            (self.bipartite_row_f1_2d, initial.bipartite_row_f1_2d),
            (self.spatial_occurrence_f1, initial.spatial_occurrence_f1),
            (self.item_description_mean_anls, initial.item_description_mean_anls),
        ):
            if baseline is not None and (value is None or value + 0.005 < baseline):
                return False
        deltas = np.asarray(
            [
                candidate - baseline
                for candidate, baseline in zip(
                    self.row_f1_by_document, initial.row_f1_by_document, strict=True
                )
            ]
        )
        return (
            deltas.size > 0
            and deltas.mean() >= 0.010
            and ValidationReplay.paired_bootstrap_95(deltas, resamples=1000)[0] > 0.0
        )


@dataclass
class LayoutLMValidationCalibrator:
    """Select inference settings from cached validation emissions."""

    model: LayoutLMFieldExtractor
    schema: InvoiceLabelSchema
    device: torch.device

    @torch.inference_mode()
    def calibrate(self, loader: DataLoader) -> dict:
        """Tune O bias and selection confidence using only validation windows."""
        if self.model.crf is None:
            raise ValueError("Validation calibration requires a grouped CRF")
        self.model.eval()
        evaluator = LayoutLMEvaluation(
            model=self.model,
            metrics=WindowMetrics(self.schema.id2label),
            schema=self.schema,
            device=self.device,
            criterion=nn.CrossEntropyLoss(ignore_index=-100),
        )
        cache = []
        for batch in timed_batches(loader, "Calibration emissions"):
            labels = batch["labels"].to(self.device)
            if not (labels != -100).any():
                continue
            inputs = evaluator.batch_adapter(batch, self.device)
            with autocast_context(self.device):
                logits = self.model(**inputs).float()
            # Retain only metadata needed to reconstruct validation words.
            metadata = {
                key: batch[key].cpu() for key in ("labels", "word_ids", "page_index")
            }
            cache.append((metadata, logits.cpu()))
        if not cache:
            raise ValueError("Validation loader contains no supervised tokens")
        emissions = torch.cat([item[1] for item in cache]).to(self.device)
        word_ids = torch.cat([item[0]["word_ids"] for item in cache])
        labels = torch.cat([item[0]["labels"] for item in cache]).to(self.device)
        public_schema, lookup = public_label_lookup(self.schema, grouped=True)
        lookup = lookup.to(self.device)
        targets = map_public_labels(labels, lookup, -100)
        current = list(self.model.crf.o_bias or (0.0,) * self.model.layout.num_heads)
        initial_o_bias = tuple(current)
        line_items = self.model.layout.party_head_indices == ()
        for head in range(len(current)):
            head_entities = tuple(
                entity
                for entity in self.model.layout.groups[head]
                if entity in public_schema.entity_to_field
            )
            if not head_entities:
                current[head] = 0.0
                continue
            trials = {}
            values = (current[head], 0.00, 0.08, 0.16, 0.24, 0.32)
            if line_items:
                values = (current[head], -0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24)
            for value in dict.fromkeys(values):
                bias = current.copy()
                bias[head] = value
                predictions = self.model.crf.decode(
                    emissions, word_ids, o_bias=bias, head_index=head
                )
                metrics = WindowMetrics(public_schema.id2label)
                metrics.update(
                    emissions[:, head],
                    targets[:, head],
                    torch.tensor(0.0),
                    predictions=map_public_labels(predictions[:, head], lookup, -100),
                )
                trials[value] = metrics.compute()
            floor = trials[current[head]].entity_precision - 0.015
            best_bias = current[head]
            best_score = float("-inf")
            for value, result in trials.items():
                if result.entity_precision < floor:
                    continue
                macro_f1 = sum(
                    result.entity_report.get(entity, {}).get("f1-score", 0.0)
                    for entity in head_entities
                ) / len(head_entities)
                candidate = 0.70 * result.entity_f1 + 0.30 * macro_f1
                if candidate > best_score:
                    best_score, best_bias = candidate, value
            current[head] = best_bias
        metadata = {
            "word_ids": word_ids,
            "page_index": torch.cat([item[0]["page_index"] for item in cache]),
        }
        evaluator._pages = cast(InvoiceDataset, loader.dataset).pages
        evaluator._grouped = True
        confidence_values = (0.30, 0.35, 0.40, 0.45, 0.50)
        if line_items:
            confidence_values = (0.25, *confidence_values)
        bias_trials = (tuple(current),)
        if line_items:
            bias_trials = (
                initial_o_bias,
                tuple(current),
                tuple(round(value * 0.5, 4) for value in current),
            )
        results = {}
        for bias in dict.fromkeys(bias_trials):
            self.model.configure_crf(True, o_bias=bias)
            evaluator.reset()
            evaluator.update(
                metadata, emissions, labels, torch.tensor(0.0, device=self.device)
            )
            results[bias] = self._select_confidence(
                evaluator, loader, confidence_values
            )
        best_bias = bias_trials[0]
        initial = results[best_bias]
        for bias, trial in results.items():
            if trial.score > results[best_bias].score and trial.improves_on(initial):
                best_bias = bias
        if best_bias != next(reversed(results)):
            self.model.configure_crf(True, o_bias=best_bias)
        best_conf = results[best_bias].confidence
        self.model.min_selection_confidence = best_conf
        self.model.backbone.config.min_selection_confidence = best_conf
        return {"o_bias": list(best_bias), "min_selection_confidence": best_conf}

    def _select_confidence(
        self,
        evaluator: LayoutLMEvaluation,
        loader: DataLoader,
        confidence_values: tuple[float, ...],
    ) -> ConfidenceTrial:
        """Score confidence thresholds on the same decoded validation words."""
        entity_f1 = evaluator.metrics.compute().entity_f1
        best = ConfidenceTrial(
            float("-inf"), self.model.min_selection_confidence, entity_f1
        )
        for confidence in confidence_values:
            self.model.min_selection_confidence = confidence
            result = evaluator.compute(loader)
            document = result.document_metrics
            assert document is not None
            if result.line_items_only:
                candidate = result.line_item_validation_score
                if candidate > best.score:
                    best = ConfidenceTrial(
                        candidate,
                        confidence,
                        entity_f1,
                        document["bipartite_row_f1_2d"],
                        document["spatial_occurrence_f1"],
                        document["item_description_mean_anls"],
                        # The inspector scores the same ordered pages for each trial.
                        tuple(row["bipartite_row_f1_2d"] for row in document["rows"]),
                    )
                continue
            missing = [
                field["missing_rate"]
                for field in document["fields"]
                if field["missing_rate"] is not None
            ]
            candidate = (
                0.50 * document["occurrences"]["spatial_f1"]
                + 0.35 * document["normalized_document_accuracy"]
                - 0.15 * (sum(missing) / len(missing) if missing else 0.0)
            )
            if candidate > best.score:
                best = ConfidenceTrial(candidate, confidence, entity_f1)
        return best
