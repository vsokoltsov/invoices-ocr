import json

import pandas as pd
import pytest

from address_matching_experiment import AddressMatchingExperiment


@pytest.fixture
def experiment_inputs(tmp_path):
    words, documents = [], []
    for document_id, pages, reference in (
        ("improve", [0], "Acme\n10 Main"),
        ("repeat", [0, 1], "Acme\n10 Main"),
        ("ambiguous", [0, 1], "East\nWest"),
    ):
        documents.append(
            {
                "document_id": document_id,
                "json_data": json.dumps(
                    {
                        "invoice": {
                            "seller_address": {"value": reference},
                            "seller_name": {"value": "Acme"}
                            if document_id != "ambiguous"
                            else None,
                        }
                    }
                ),
            }
        )
        for page in pages:
            records = [
                ("Acme", "B-SELLER_NAME", [100, 100, 150, 110]),
                ("10", "B-SELLER_ADDRESS", [100, 120, 120, 130]),
                ("Main", "I-SELLER_ADDRESS", [125, 120, 160, 130]),
            ]
            if document_id == "ambiguous":
                records = [
                    (
                        "East" if page == 0 else "West",
                        "B-SELLER_ADDRESS",
                        [100, 120, 150, 130],
                    )
                ]
            for index, (text, label, box) in enumerate(records):
                words.append(
                    {
                        "document_id": document_id,
                        "page": page,
                        "word_index": index,
                        "text": text,
                        "bbox": json.dumps(box),
                        "gold_label": label,
                        "predicted_label": label,
                        "confidence": 0.9,
                        "epoch": 18,
                    }
                )
    predictions = tmp_path / "word_predictions.csv"
    source = tmp_path / "source.parquet"
    pd.DataFrame(words).to_csv(predictions, index=False)
    pd.DataFrame(documents).to_parquet(source, index=False)
    pd.DataFrame(
        [
            {
                "document_id": "improve",
                "field": "invoice.seller_address",
                "whitespace_match": False,
            },
            {
                "document_id": "repeat",
                "field": "invoice.seller_address",
                "whitespace_match": True,
            },
        ]
    ).to_csv(tmp_path / "document_fields.csv", index=False)
    return predictions, source


def test_experiment_compares_both_variants_and_reports_improvements_and_regressions(
    experiment_inputs,
    tmp_path,
):
    predictions, source = experiment_inputs
    original_words, original_source = predictions.read_bytes(), source.read_bytes()
    output = tmp_path / "results"
    AddressMatchingExperiment(predictions, source, output).run()
    for mode in ("predicted", "gold"):
        summary = json.loads((output / mode / "summary.json").read_text())
        seller = next(
            field
            for field in summary["fields"]
            if field["field"] == "invoice.seller_address"
        )
        assert summary["documents"] == 3
        assert seller["baseline_whitespace_accuracy"] == pytest.approx(1 / 3)
        assert seller["reconstructed_whitespace_accuracy"] == pytest.approx(2 / 3)
        assert seller["expected_improved"] == 2
        assert seller["expected_regressed"] == 1
        data = json.loads(
            (output / mode / "reconstructed_predictions.json").read_text()
        )
        docs = {doc["document_id"]: doc for doc in data["documents"]}
        assert (
            docs["improve"]["predicted_json"]["invoice"]["seller_address"]
            == "Acme\n10 Main"
        )
        repeated = docs["repeat"]["address_decisions"]["invoice.seller_address"]
        assert repeated["status"] == "selected"
        assert {candidate["page"] for candidate in repeated["candidates"]} == {0, 1}
        ambiguous = docs["ambiguous"]["address_decisions"]["invoice.seller_address"]
        assert ambiguous["status"] == "ambiguous"
        assert ambiguous["value"] is None
        assert docs["improve"]["predicted_json"]["subtotal"] == {
            "tax": None,
            "total": None,
        }
    assert predictions.read_bytes() == original_words
    assert source.read_bytes() == original_source


def test_experiment_subsets_keep_pages_and_fail_unknown_ids(
    experiment_inputs, tmp_path
):
    predictions, source = experiment_inputs
    subset = AddressMatchingExperiment(
        predictions, source, tmp_path / "subset", ("repeat",)
    )
    words, pages, epoch = subset.load()
    assert set(words.page) == {0, 1}
    assert len(pages) == 2
    assert epoch == 18
    failures = AddressMatchingExperiment(
        predictions,
        source,
        tmp_path / "failures",
        only_problematic=True,
    )
    selected, _, _ = failures.load()
    assert selected.document_id.unique().tolist() == ["improve"]
    with pytest.raises(ValueError, match="missing from predictions"):
        AddressMatchingExperiment(
            predictions, source, tmp_path / "bad", ("absent",)
        ).load()
    with pytest.raises(ValueError, match="No documents selected"):
        AddressMatchingExperiment(
            predictions,
            source,
            tmp_path / "empty",
            ("repeat",),
            only_problematic=True,
        ).load()
