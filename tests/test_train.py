import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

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



def test_training_logs_and_registers_an_approved_candidate_with_mlflow(
    tmp_path, monkeypatch
):
    calls = {}

    class FakeRun:
        info = SimpleNamespace(run_id="run-123")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeSklearn:
        @staticmethod
        def log_model(**kwargs):
            calls["model"] = kwargs
            return SimpleNamespace(model_uri="runs:/run-123/model")

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda value: calls.setdefault("tracking_uri", value),
        set_experiment=lambda value: calls.setdefault("experiment", value),
        start_run=FakeRun,
        log_params=lambda values: calls.setdefault("params", values),
        log_metrics=lambda values: calls.setdefault("metrics", []).append(values),
        log_metric=lambda name, value: calls.setdefault("single_metrics", []).append(
            (name, value)
        ),
        log_artifact=lambda path: calls.setdefault("artifacts", []).append(path),
        sklearn=FakeSklearn,
    )
    monkeypatch.setattr(train_module, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(train_module, "mlflow", fake_mlflow)
    monkeypatch.setattr(train_module, "evaluate_candidate", lambda metrics: {"approved": True})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking.example.invalid")
    monkeypatch.setenv("MODEL_NAME", "retention-risk-test")

    result = train_module.train(rows=700, seed=37)

    assert result["tracking_mode"] == "mlflow"
    assert result["mlflow_run_id"] == "run-123"
    assert result["mlflow_model_uri"] == "runs:/run-123/model"
    assert result["registry_name"] == "retention-risk-test"
    assert calls["model"]["registered_model_name"] == "retention-risk-test"
    assert calls["model"]["serialization_format"] == "cloudpickle"


def test_mlops_training_entrypoint_invokes_cli_main(monkeypatch):
    called = []
    monkeypatch.setattr(train_module, "main", lambda: called.append(True))
    entrypoint = Path(__file__).resolve().parents[1] / "mlops" / "train.py"

    runpy.run_path(str(entrypoint), run_name="__main__")

    assert called == [True]


def test_training_logs_but_does_not_register_a_rejected_candidate(tmp_path, monkeypatch):
    calls = {}

    class FakeRun:
        info = SimpleNamespace(run_id="run-rejected")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class FakeSklearn:
        @staticmethod
        def log_model(**kwargs):
            calls["model"] = kwargs
            return SimpleNamespace(model_uri="runs:/run-rejected/model")

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda value: calls.setdefault("tracking_uri", value),
        set_experiment=lambda value: calls.setdefault("experiment", value),
        start_run=FakeRun,
        log_params=lambda values: calls.setdefault("params", values),
        log_metrics=lambda values: calls.setdefault("metrics", []).append(values),
        log_metric=lambda name, value: calls.setdefault("single_metrics", []).append(
            (name, value)
        ),
        log_artifact=lambda path: calls.setdefault("artifacts", []).append(path),
        sklearn=FakeSklearn,
    )
    monkeypatch.setattr(train_module, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(train_module, "mlflow", fake_mlflow)
    monkeypatch.setattr(train_module, "evaluate_candidate", lambda metrics: {"approved": False})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking.example.invalid")
    monkeypatch.setenv("MODEL_NAME", "retention-risk-rejected")

    result = train_module.train(rows=700, seed=41)

    assert result["tracking_mode"] == "mlflow"
    assert "registry_name" not in result
    assert "registry_status" not in result
    assert calls["model"]["registered_model_name"] is None
    assert calls["model"]["serialization_format"] == "cloudpickle"
