import json
from copy import deepcopy

import pytest
import torch
from torch.utils.data import DataLoader

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts
from app.extraction.layoutlm.converter import AttachmentToImageConverter
from app.extraction.layoutlm.dataset import InvoiceDataset
from app.extraction.layoutlm.debug import LayoutLMModelDebugger
from app.extraction.layoutlm.debug_hooks import TrainingHookDebugger
from app.extraction.layoutlm.model import LayoutLMFieldExtractor
from app.extraction.layoutlm.preprocess import InvoicePreprocessor
from app.extraction.schema import InvoiceLabelSchema


@pytest.mark.parametrize("fail", [False, True])
def test_training_hooks_record_updates_and_are_removed_after_failure(tmp_path, fail):
    model = torch.nn.Module()
    model.classifier = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    reference = deepcopy(model.classifier)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    reference(torch.ones(1, 2)).sum().backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1)
    reference_optimizer.step()
    original = model.classifier.weight.detach().clone()
    debugger = TrainingHookDebugger(
        model, optimizer, LayoutLMArtifacts(tmp_path), epoch=1
    )
    try:
        with debugger:
            output = model.classifier(torch.ones(1, 2))
            output.sum().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            if fail:
                raise RuntimeError("test failure")
    except RuntimeError as error:
        assert fail and str(error) == "test failure"
    assert not torch.equal(original, model.classifier.weight)
    assert torch.equal(reference.weight, model.classifier.weight)
    assert torch.equal(reference.bias, model.classifier.bias)
    assert not debugger.handles
    assert not model.classifier._forward_hooks
    assert not optimizer._optimizer_step_pre_hooks
    assert not optimizer._optimizer_step_post_hooks
    events = [
        json.loads(line)
        for line in (tmp_path / "training_hooks.jsonl").read_text().splitlines()
    ]
    assert {row["event"] for row in events} >= {
        "activation",
        "gradient_before_clipping",
        "gradient_after_clipping",
        "weight_update",
    }
    assert any(row["event"] == "weight_update" and row["norm"] > 0 for row in events)
    audit = json.loads((tmp_path / "parameter_audit.json").read_text())
    assert all(row["in_optimizer"] for row in audit["parameters"])
    audit_before = (tmp_path / "parameter_audit.json").read_bytes()
    events_before = (tmp_path / "training_hooks.jsonl").read_bytes()
    with TrainingHookDebugger(model, optimizer, LayoutLMArtifacts(tmp_path), epoch=2):
        model.classifier(torch.ones(1, 2)).sum().backward()
        optimizer.step()
    combined = [
        json.loads(line)
        for line in (tmp_path / "training_hooks.jsonl").read_text().splitlines()
    ]
    assert {row["epoch"] for row in combined} == {1, 2}
    assert (tmp_path / "training_hooks.jsonl").read_bytes().startswith(events_before)
    assert (tmp_path / "parameter_audit.json").read_bytes() == audit_before


def test_captum_runs_on_layoutlm_and_preserves_mode_gradients_and_rng(
    document_row, layout_tokenizer, image_processor, layout_backbone, tmp_path
):
    schema = InvoiceLabelSchema()
    pages = InvoicePreprocessor(schema.field_to_entity).prepare_document(document_row)
    dataset = InvoiceDataset(
        pages,
        layout_tokenizer,
        image_processor,
        AttachmentToImageConverter(LayoutLMArtifacts(tmp_path)),
        max_length=8,
    )
    model = LayoutLMFieldExtractor(
        "local-tiny", schema.num_labels, schema.id2label, schema.label2id
    )
    model.train()
    model.classifier.weight.grad = torch.ones_like(model.classifier.weight)
    gradient = model.classifier.weight.grad.clone()
    state = torch.random.get_rng_state().clone()
    debugger = LayoutLMModelDebugger(
        model,
        schema,
        torch.device("cpu"),
        tmp_path / "debug",
        words=("A", "Other"),
        max_samples=2,
        captum_steps=4,
    )
    debugger.inspect(DataLoader(dataset, batch_size=2), epoch=1)
    assert model.training
    assert torch.equal(gradient, model.classifier.weight.grad)
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if name != "classifier.weight"
    )
    assert torch.equal(state, torch.random.get_rng_state())
    assert not model.get_submodule("backbone.embeddings.word_embeddings")._forward_hooks
    result = [
        json.loads(line)
        for line in (tmp_path / "debug/word_debug.jsonl").read_text().splitlines()
    ]
    assert [row["text"] for row in result] == ["A", "Other"]
    assert all(row["epoch"] == 1 for row in result)
    for row in result:
        assert row["supervised"] and row["attention_mask"] == 1
        assert set(row["probabilities"]) == set(schema.labels)
        assert row["token_loss"] >= 0
        attribution = row["captum"]
        assert attribution["input_score"] == pytest.approx(
            torch.tensor(row["probabilities"][row["attribution_target"]]).log().item()
            - torch.tensor(row["probabilities"]["O"]).log().item(),
            abs=1e-5,
        )
        assert torch.isfinite(torch.tensor(attribution["convergence_delta"]))
        assert attribution["attribution_sum"] == pytest.approx(
            attribution["input_score"]
            - attribution["baseline_score"]
            + attribution["convergence_delta"],
            abs=1e-5,
        )
        assert any(abs(word["attribution"]) > 0 for word in attribution["words"])
    debugger.captum_steps = 0
    debugger.inspect(DataLoader(dataset), epoch=2)
    combined = [
        json.loads(line)
        for line in (tmp_path / "debug/word_debug.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in combined] == [1, 1, 2, 2]
    assert all("captum" not in row for row in combined if row["epoch"] == 2)
    assert (tmp_path / "debug/visualizations/epoch_001/word_attributions.html").exists()
    assert not (
        tmp_path / "debug/visualizations/epoch_002/word_attributions.html"
    ).exists()
    assert not (tmp_path / "debug/epoch_001").exists()
