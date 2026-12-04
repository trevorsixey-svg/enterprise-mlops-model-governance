import json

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
