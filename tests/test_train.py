import json
import sys

import pytest

from src.mlops import train as train_module


def test_pipeline_contains_preprocessing_and_classifier():
    pipeline = train_module.build_pipeline(seed=17)
    assert list(pipeline.named_steps) == ["preprocess", "classifier"]


def test_training_writes_model_governance_and_prediction_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "ARTIFACTS", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    result = train_module.train(rows=700, seed=19)

    assert result["tracking_mode"] == "local"
    assert result["train_rows"] > 0
    assert result["validation_rows"] > 0
    assert result["test_rows"] > 0
    assert result["governance"]["approved"] in {True, False}

    for filename in (
        "model.joblib",
        "governance_decision.json",
        "model_metadata.json",
        "test_predictions.csv",
        "run_summary.json",
    ):
        assert (tmp_path / filename).is_file()

    metadata = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["features"]
    assert set(metadata["validation_metrics"]) == {"roc_auc", "pr_auc", "brier_score"}


def test_cli_parses_arguments_and_prints_json(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--rows", "900", "--seed", "23"])
    monkeypatch.setattr(train_module, "train", lambda rows, seed: {"rows": rows, "seed": seed})

    train_module.main()

    assert json.loads(capsys.readouterr().out) == {"rows": 900, "seed": 23}


def test_training_rejects_tracking_when_optional_mlflow_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(train_module, "mlflow", None)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking.example.invalid")

    with pytest.raises(RuntimeError, match="mlflow is not installed"):
        train_module.train(rows=700, seed=29)
