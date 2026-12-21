"""Inspect LayoutLM validation errors using the training window contract."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import ClassVar, cast

import pandas as pd
import structlog
import torch
from seqeval.scheme import IOB2, Entities
from torch.utils.data import DataLoader

from app.extraction.batches import TensorBatchAdapter, autocast_context, token_loss
from app.extraction.enums import ITEM_FIELD_TO_ENTITY
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.crf import span_marginals
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.document_inspection import DocumentJSONInspector
from app.extraction.layoutlm.field_window import FieldWindow
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.metrics import ValidationMetricsResult
from app.extraction.layoutlm.reports import EpochReports
from app.extraction.layoutlm.supervision import map_public_labels, public_label_lookup
from app.extraction.layoutlm.visualization import ErrorPageRenderer
from app.extraction.metrics import WindowMetrics
from app.extraction.schema import InvoiceLabelSchema

logger = structlog.get_logger()


@dataclass
class EntityErrorInspector:
    """Export validation predictions, scores, and strict entity errors.

    Attributes:
        model: Current token classifier on the configured device.
        label_schema: Field names and BIO label IDs used in training.
        device: Device used for the additional validation inference pass.
        converter: Optional page loader used to draw error examples.
        max_visualizations: Maximum number of error pages saved per epoch.
    """

    model: torch.nn.Module
    label_schema: InvoiceLabelSchema
    device: torch.device
    converter: AttachmentToImageConverter | None = None
    max_visualizations: int = 10

    batch_adapter: ClassVar[TensorBatchAdapter] = TensorBatchAdapter(
        ("input_ids", "attention_mask", "bbox", "pixel_values")
    )
    error_columns: ClassVar[list[str]] = [
        "document_id",
        "page",
        "window_index",
        "field",
        "status",
        "error_type",
        "label",
        "start",
        "end",
        "text",
        "bbox",
        "overlapping_entities",
        "context",
        "epoch",
    ]

    @staticmethod
    def _entities(labels: list[str], word_ids: list[int], page: dict) -> dict:
        """Map strict window spans to page word indices and integer boxes."""
        result = {}
        for entity in Entities([labels], IOB2).entities[0]:
            indices = word_ids[entity.start : entity.end]
            boxes = [page["boxes"][index] for index in indices]
            result[(entity.tag, entity.start, entity.end)] = {
                "label": entity.tag,
                "start": indices[0],
                "end": indices[-1] + 1,
                "text": " ".join(page["words"][index] for index in indices),
                "bbox": [
                    min(box[0] for box in boxes),
                    min(box[1] for box in boxes),
                    max(box[2] for box in boxes),
                    max(box[3] for box in boxes),
                ],
            }
        return result

    @staticmethod
    def _invalid_transition(label: str, previous: str) -> bool:
        """Identify I-tags without a preceding B/I-tag of the same field."""
        return label.startswith("I-") and previous not in {
            f"B-{label[2:]}",
            f"I-{label[2:]}",
        }

    @classmethod
    def _word_rows(cls, page, word_ids, actual, predicted, confidence) -> list[dict]:
        """Keep one row per supervised OCR word with raw prediction labels."""
        rows = []
        previous = "O"
        for word_id, gold, guess, probability in zip(
            word_ids, actual, predicted, confidence, strict=True
        ):
            rows.append(
                {
                    "word_index": word_id,
                    "text": page["words"][word_id],
                    "bbox": json.dumps(page["boxes"][word_id]),
                    "gold_label": gold,
                    "predicted_label": guess,
                    "confidence": probability,
                    "correct": gold == guess,
                    "invalid_bio": cls._invalid_transition(guess, previous),
                }
            )
            previous = guess
        return rows

    @classmethod
    def _entity_errors(cls, actual, predicted, word_ids, page) -> list[dict]:
        """Separate strict span errors into boundary, field, and missing/extra cases."""
        gold = cls._entities(actual, word_ids, page)
        guessed = cls._entities(predicted, word_ids, page)
        errors = []
        for status, source, reference in (
            ("false_positive", guessed, gold),
            ("false_negative", gold, guessed),
        ):
            for key in sorted(source.keys() - reference.keys()):
                entity = source[key]
                overlapping = [
                    value
                    for value in reference.values()
                    if entity["start"] < value["end"] and entity["end"] > value["start"]
                ]
                error_type = "extra" if status == "false_positive" else "missed"
                if overlapping:
                    error_type = (
                        "boundary"
                        if any(
                            value["label"] == entity["label"] for value in overlapping
                        )
                        else "wrong_field"
                    )
                errors.append(
                    {
                        "status": status,
                        "error_type": error_type,
                        **entity,
                        "bbox": json.dumps(entity["bbox"]),
                        "overlapping_entities": json.dumps(
                            overlapping, ensure_ascii=False
                        ),
                        "context": " ".join(
                            page["words"][
                                max(0, entity["start"] - 5) : entity["end"] + 5
                            ]
                        ),
                    }
                )
        return errors

    def _collect(self, loader: DataLoader) -> tuple[WindowMetrics, list, list]:
        """Run the existing validation windows with the same supervision mask."""
        dataset = cast(InvoiceDataset, loader.dataset)
        grouped = (
            ClassifierMode.from_page(dataset.pages[0] if dataset.pages else {})
            == ClassifierMode.GROUPED
        )
        metrics_schema, lookup = public_label_lookup(self.label_schema, grouped=grouped)
        lookup = lookup.to(self.device)
        metrics = WindowMetrics(metrics_schema.id2label)
        criterion = torch.nn.CrossEntropyLoss(ignore_index=metrics.ignore_index)
        predictions, errors = [], []
        layout = FieldHeadLayout.from_schema(
            self.label_schema,
            ClassifierMode.from_page(dataset.pages[0] if dataset.pages else {}),
        )
        window_index = 0
        line_items = any(
            path in self.label_schema.field_to_entity for path in ITEM_FIELD_TO_ENTITY
        )
        for batch in loader:
            labels = batch["labels"].to(self.device)
            if not (labels != metrics.ignore_index).any():
                window_index += len(labels)
                continue
            with autocast_context(self.device):
                logits = self.model(**self.batch_adapter(batch, self.device))
            if logits.dtype != torch.float32:
                logits = logits.float()
            loss = token_loss(
                logits,
                labels,
                criterion,
                "Inspection",
                crf=getattr(self.model, "crf", None),
            )
            crf = getattr(self.model, "crf", None)
            guesses = (
                crf.decode(logits, batch["word_ids"])
                if crf is not None
                else logits.argmax(dim=-1)
            )
            probabilities = span_marginals(
                crf, logits, batch["word_ids"], line_items=line_items
            )
            mapped_guesses = map_public_labels(guesses, lookup, metrics.ignore_index)
            mapped_labels = map_public_labels(labels, lookup, metrics.ignore_index)
            metrics.update(logits, mapped_labels, loss, predictions=mapped_guesses)
            mapped_labels_cpu = mapped_labels.cpu()
            mapped_guesses_cpu = mapped_guesses.cpu()
            batch_word_ids = batch["word_ids"].cpu()
            for window in FieldWindow.from_batch(
                logits,
                labels,
                predictions=guesses,
                probabilities=probabilities,
                layout=layout,
            ):
                index = window.batch_index
                valid = batch_word_ids[index] >= 0
                if not valid.any():
                    continue
                page = dataset.pages[int(batch["page_index"][index])]
                word_ids = batch_word_ids[index][valid].tolist()
                target_labels = mapped_labels_cpu[index]
                predicted_labels = mapped_guesses_cpu[index]
                if window.head_index is not None:
                    target_labels = target_labels[window.head_index]
                    predicted_labels = predicted_labels[window.head_index]
                actual = [
                    metrics_schema.id2label.get(value, "O")
                    for value in target_labels[valid].tolist()
                ]
                predicted = [
                    metrics_schema.id2label.get(value, "O")
                    for value in predicted_labels[valid].tolist()
                ]
                confidence = window.confidence[valid].tolist()
                metadata = {
                    "document_id": page["document_id"],
                    "page": page["page"],
                    "window_index": window_index + index,
                    **layout.report_columns(window.head_index),
                }
                predictions.extend(
                    {**metadata, **row, **amount_scores}
                    for row, amount_scores in zip(
                        self._word_rows(page, word_ids, actual, predicted, confidence),
                        window.word_scores(valid),
                        strict=True,
                    )
                )
                errors.extend(
                    {**metadata, **row}
                    for row in self._entity_errors(actual, predicted, word_ids, page)
                )
            window_index += len(labels)
        return metrics, predictions, errors

    @torch.inference_mode()
    def run(
        self, loader: DataLoader, artifacts: LayoutLMArtifacts, *, epoch: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Save diagnostics after one complete validation epoch.

        Args:
            loader: Validation loader with page_index and source word_ids metadata.
            artifacts: Shared output storage for evaluated epochs.
            epoch: One-based epoch included in report rows.

        Returns:
            Per-entity scores and false-positive/false-negative records.

        Notes:
            Performs an extra inference pass. Uses strict IOB2 per window and
            ignores padding, special tokens, and continuation subtokens. Restores
            the model's original training mode, including when inspection fails.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            # A second loader pass must not change the next training shuffle.
            with torch.random.fork_rng(devices=[]):
                metrics, words, errors = self._collect(loader)
        finally:
            self.model.train(was_training)
        dataset = cast(InvoiceDataset, loader.dataset)
        return self.save_collected(
            metrics, words, errors, dataset.pages, artifacts, epoch=epoch
        )

    def save_collected(
        self,
        metrics: WindowMetrics,
        words: list[dict],
        errors: list[dict],
        pages: list[dict],
        artifacts: LayoutLMArtifacts,
        *,
        epoch: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Save diagnostics from already-collected metrics, words, and errors."""
        result = metrics.compute()
        report = pd.DataFrame(result.entity_report).T.assign(epoch=epoch)
        error_frame = (
            pd.DataFrame(errors)
            .reindex(
                columns=[*self.error_columns, "head"]
                if words and "head" in words[0]
                else self.error_columns
            )
            .assign(epoch=epoch)
        )
        word_frame = pd.DataFrame(words).assign(epoch=epoch)
        grouped = (
            ClassifierMode.from_page(pages[0] if pages else {})
            == ClassifierMode.GROUPED
        )
        metrics_schema, _ = public_label_lookup(self.label_schema, grouped=grouped)
        decoder = (
            "grouped_bio_crf" if getattr(self.model, "crf", None) else "token_argmax"
        )
        document_metrics = DocumentJSONInspector(
            self.label_schema,
            decoder=decoder,
            o_bias=getattr(getattr(self.model, "crf", None), "o_bias", None),
            min_selection_confidence=getattr(
                self.model, "min_selection_confidence", 0.35
            ),
        ).save(
            word_frame,
            pages,
            artifacts,
            epoch=epoch,
        )
        result = ValidationMetricsResult.from_dict(
            {
                **asdict(result),
                "document_metrics": document_metrics,
                "line_items_only": any(
                    path.startswith("items.")
                    for path in self.label_schema.field_to_entity
                ),
            }
        )
        reports = EpochReports(artifacts.output_dir, epoch)
        artifacts.save_diagnostics(report, error_frame, epoch=epoch)
        fields = pd.DataFrame(
            {
                name: asdict(value)
                for name, value in result.word_metrics.per_field.items()
            }
        ).T
        fields["support"] = fields["support"].astype(int)
        reports.csv(
            "per_field.csv",
            fields.assign(epoch=epoch),
            index_label="field",
        )
        reports.csv("word_predictions.csv", word_frame)
        confusion = pd.DataFrame(
            metrics.words.confusion.numpy(),
            index=pd.Index(metrics_schema.labels),
            columns=pd.Index(metrics_schema.labels),
        )
        reports.csv("confusion.csv", confusion, index_label="gold_label")
        invalid_count = int(word_frame.invalid_bio.sum())
        summary = {
            "epoch": epoch,
            "metric_contract": result.metric_contract,
            **result.scalars,
            "windows": word_frame.window_index.nunique(),
            "words": len(word_frame.drop_duplicates(["window_index", "word_index"])),
            "word_field_decisions": len(words),
            "field_sequences": len(metrics.actual_sequences),
            "incorrect_bio_words": int((~word_frame.correct).sum()),
            "invalid_bio_transitions": invalid_count,
            "invalid_bio_rate": invalid_count / len(words),
            "entity_errors": json.dumps(dict(Counter(error_frame.error_type))),
        }
        reports.csv("metrics.csv", pd.DataFrame([summary]))
        if self.converter is not None:
            images = ErrorPageRenderer(self.converter, self.max_visualizations).save(
                pages,
                word_frame,
                error_frame,
                reports.visualizations,
            )
            images["image"] = [
                str(reports.visualizations.relative_to(artifacts.output_dir) / name)
                for name in images["image"]
            ]
            reports.csv("overlays.csv", images)
        logger.info(
            "Validation diagnostics saved",
            epoch=epoch,
            output_dir=str(artifacts.output_dir),
            entity_errors=len(error_frame),
            invalid_bio_transitions=invalid_count,
        )
        return report, error_frame
