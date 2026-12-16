"""Coordinate optional training hooks and per-word LayoutLM diagnostics."""

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import cast

import pandas as pd
import structlog
import torch
from torch.utils.data import DataLoader

from app.extraction.batches import TensorBatchAdapter
from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.debug_hooks import TrainingHookDebugger
from app.extraction.layoutlm.head_layout import ClassifierMode, FieldHeadLayout
from app.extraction.layoutlm.reports import EpochReports
from app.extraction.schema import InvoiceLabelSchema

logger = structlog.get_logger()


@dataclass
class LayoutLMModelDebugger:
    """Save bounded word diagnostics independently of the error inspector.

    Attributes:
        model: Classifier used for training and evaluation.
        schema: Output BIO labels.
        device: Model device.
        output_dir: Debug report root.
        words: Exact OCR words to inspect; empty selects gold TOTAL words.
        max_samples: Maximum word occurrences inspected per epoch.
        captum_steps: Integration steps; zero disables attribution.
    """

    model: torch.nn.Module
    schema: InvoiceLabelSchema
    device: torch.device
    output_dir: Path
    words: tuple[str, ...] = ()
    max_samples: int = 4
    captum_steps: int = 0

    def __post_init__(self) -> None:
        """Reject debug limits that cannot produce valid reports."""
        if self.max_samples < 1:
            raise ValueError("max_samples must be positive")
        if self.captum_steps < 0 or self.captum_steps == 1:
            raise ValueError("captum_steps must be zero or at least two")

    @staticmethod
    def render_attributions(reports: list[dict]) -> str:
        """Return a standalone signed-attribution report with escaped OCR text."""
        sections = [
            '<!doctype html><html lang="en"><meta charset="utf-8"><title>LayoutLM text attribution</title>',
            "<style>body{font:16px sans-serif;max-width:1100px;margin:32px auto;line-height:2}span{padding:4px;margin:2px;display:inline-block}section{border-top:1px solid #aaa;margin-top:24px}</style>",
            "<h1>LayoutLM text attribution</h1><p>Blue: supports the target field over O. Red: opposes it. "
            "Image and layout stay fixed. Attribution is not proof of causation. Pages start at zero.</p>",
        ]
        for report in reports:
            attribution = report.get("captum")
            if attribution is None:
                continue
            words = attribution["words"]
            scale = max((abs(word["attribution"]) for word in words), default=0) or 1
            sections.append(
                f"<section><h2>{escape(report['document_id'])} — page {report['page']}: {escape(report['text'])}</h2>"
            )
            sections.append(
                f"<p>Target: {escape(report['attribution_target'])} versus O. Predicted: {escape(report['predicted_label'])}. "
                f"Convergence delta: {attribution['convergence_delta']:.6g}</p>"
            )
            for word in words:
                value = word["attribution"]
                color = "40,110,220" if value >= 0 else "220,60,60"
                sections.append(
                    f'<span title="word {word["word_index"]}; contribution {value:.6g}" style="background:rgba({color},{abs(value) / scale:.3f})">{escape(word["text"])}</span>'
                )
            sections.append("</section>")
        return "\n".join([*sections, "</html>"])

    def artifacts(self) -> LayoutLMArtifacts:
        """Return shared storage for structured debug records."""
        return LayoutLMArtifacts(Path(self.output_dir))

    def hooks(
        self, optimizer: torch.optim.Optimizer, epoch: int
    ) -> TrainingHookDebugger:
        """Return an epoch context that removes hooks even when training fails."""
        return TrainingHookDebugger(self.model, optimizer, self.artifacts(), epoch)

    def inspect(self, loader: DataLoader, epoch: int) -> None:
        """Save word masks, losses, probabilities, and optional text attribution.

        Accesses dataset windows directly to keep loader random state unchanged.
        Restores model mode and leaves existing parameter gradients unchanged.
        Multi-head models inspect the total head, or the first head when no
        total field exists. Each report identifies the inspected field.
        """
        dataset = cast(InvoiceDataset, loader.dataset)
        layout = FieldHeadLayout.from_schema(
            self.schema,
            ClassifierMode.from_page(dataset.pages[0] if dataset.pages else {}),
        )
        item_mode = "items.total_price" in self.schema.field_to_entity
        total_field = "items.total_price" if item_mode else "subtotal.total"
        head = None
        if layout.is_multi_head:
            head = (
                layout.head_for_field(total_field)
                if total_field in self.schema.field_to_entity
                else 0
            )
        active_ids = (
            tuple(self.schema.id2label)
            if head is None
            else layout.label_ids_for_head(head)
        )
        total_id = self.schema.label2id.get(
            "B-ITEM_AMOUNT_GROSS" if item_mode else "B-TOTAL"
        )
        fallback_target = (
            total_id
            if total_id in active_ids
            else active_ids[min(1, len(active_ids) - 1)]
        )
        adapter = TensorBatchAdapter(
            ("input_ids", "attention_mask", "bbox", "pixel_values")
        )
        reports = []
        was_training = self.model.training
        self.model.eval()
        try:
            for window_index in range(len(dataset)):
                # Inspect cached token metadata before loading page images from disk.
                raw_sample = dataset.samples[window_index]
                page = dataset.pages[int(raw_sample["page_index"])]
                targets = (
                    raw_sample["labels"] if head is None else raw_sample["labels"][head]
                )
                selected = []
                for position, word_id in enumerate(raw_sample["word_ids"].tolist()):
                    if word_id < 0:
                        continue
                    text = page["words"][word_id]
                    gold = int(targets[position])
                    gold_name = self.schema.id2label.get(gold)
                    matches = (
                        text in self.words
                        if self.words
                        else gold_name
                        in (
                            {"B-ITEM_AMOUNT_GROSS", "I-ITEM_AMOUNT_GROSS"}
                            if item_mode
                            else {"B-TOTAL", "I-TOTAL"}
                        )
                    )
                    if matches:
                        selected.append((position, word_id))
                if not selected:
                    continue
                sample = dataset[window_index]
                inputs = adapter(
                    {key: value.unsqueeze(0) for key, value in sample.items()},
                    self.device,
                )
                with torch.no_grad():
                    logits = self.model(**inputs)[0]
                    if head is not None:
                        logits = logits[head]
                    probabilities = logits.softmax(dim=-1)
                for position, word_id in selected:
                    gold = int(targets[position])
                    target = gold if gold > 0 else fallback_target
                    report = {
                        "document_id": page["document_id"],
                        "page": page["page"],
                        "window_index": window_index,
                        "word_index": word_id,
                        "token_position": position,
                        **layout.report_columns(head),
                        "text": page["words"][word_id],
                        "bbox": [
                            coordinate / 1000 for coordinate in page["boxes"][word_id]
                        ],
                        "gold_label": self.schema.id2label.get(gold, "IGNORED"),
                        "supervised": gold != -100,
                        "attention_mask": int(sample["attention_mask"][position]),
                        "predicted_label": self.schema.id2label[
                            int(logits[position].argmax())
                        ],
                        "probabilities": {
                            self.schema.id2label[index]: float(
                                probabilities[position, index]
                            )
                            for index in active_ids
                        },
                        "token_loss": float(
                            torch.nn.functional.cross_entropy(
                                logits[position : position + 1],
                                torch.tensor([gold], device=self.device),
                            )
                        )
                        if gold != -100
                        else None,
                        "attribution_target": self.schema.id2label[target],
                        "window": {
                            key: sample[key].tolist()
                            for key in (
                                "input_ids",
                                "word_ids",
                                "labels",
                                "attention_mask",
                            )
                        },
                        "window_words": [
                            page["words"][int(word_id)]
                            for word_id in sample["word_ids"]
                            if int(word_id) >= 0
                        ],
                    }
                    if self.captum_steps:
                        from app.extraction.layoutlm.attribution import TextAttribution

                        report["captum"] = TextAttribution(
                            self.model, self.captum_steps
                        ).explain(
                            inputs, sample, page, position, target, head_index=head
                        )
                    reports.append(report)
                    if len(reports) >= self.max_samples:
                        break
                if len(reports) >= self.max_samples:
                    break
        finally:
            self.model.train(was_training)
        artifacts = self.artifacts()
        output = EpochReports(artifacts.output_dir, epoch)
        artifacts.write_json(
            artifacts.output_dir / "debug_config.json",
            {
                "requested_words": list(self.words),
                "max_samples": self.max_samples,
                "captum_steps": self.captum_steps,
                "note": "Text attribution is conditional on the fixed image and layout. It is not proof of causation.",
            },
        )
        output.jsonl("word_debug.jsonl", reports)
        output.csv(
            "debug_epochs.csv",
            pd.DataFrame(
                [{"records": len(reports), "captum_steps": self.captum_steps}]
            ),
        )
        if self.captum_steps:
            path = output.visualizations / "word_attributions.html"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self.render_attributions(reports), encoding="utf-8")
        logger.info(
            "Model debug records saved",
            epoch=epoch,
            words=len(reports),
            captum_steps=self.captum_steps,
            output_dir=str(artifacts.output_dir),
        )
