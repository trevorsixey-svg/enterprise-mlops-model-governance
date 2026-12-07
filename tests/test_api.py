import json

import numpy as np
from fastapi.testclient import TestClient

import mlops.api as api_module
from mlops.api import app

client = TestClient(app)
VALID_SNAPSHOT = {
    "tenure_months": 18,
    "monthly_charges": 80.0,
    "support_tickets_90d": 1,
    "payment_failures_90d": 0,
    "usage_change_pct": -5.0,
    "contract_type": "monthly",
    "payment_method": "card",
    "region": "north",
}


def test_health_endpoint():
    assert client.get("/health").json() == {"status": "ok"}


def test_readiness_reports_missing_model_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "MODEL_PATH", tmp_path / "missing-model.joblib")
    monkeypatch.setattr(api_module, "_model", None)

    response = client.get("/ready")

    assert response.status_code == 503
    assert "Model artefact missing" in response.json()["detail"]


def test_readiness_succeeds_when_model_is_loaded(monkeypatch):
    monkeypatch.setattr(api_module, "load_model", lambda: object())

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"ready": True, "model_version": "1.0.0"}


def test_prediction_validates_customer_snapshot_before_model_loading():
    invalid = {**VALID_SNAPSHOT, "tenure_months": 0}
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_prediction_returns_review_only_risk_output(monkeypatch):
    class StubModel:
        def predict_proba(self, frame):
            assert len(frame) == 1
            assert set(frame.columns) == set(api_module.FEATURES)
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(api_module, "load_model", lambda: StubModel())

    response = client.post("/predict", json=VALID_SNAPSHOT)

    assert response.status_code == 200
    assert response.json()["risk_probability"] == 0.8
    assert response.json()["decision"] == "human_review_required"
    assert "Synthetic demo output" in response.json()["notice"]


def test_prediction_returns_service_unavailable_when_model_cannot_load(monkeypatch):
    def fail_load():
        raise FileNotFoundError("model is unavailable")

    monkeypatch.setattr(api_module, "load_model", fail_load)

    response = client.post("/predict", json=VALID_SNAPSHOT)

    assert response.status_code == 503
    assert response.json()["detail"] == "model is unavailable"


def test_model_loader_reads_model_and_metadata(tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    model_path.touch()
    metadata_path.write_text(json.dumps({"version": "test"}), encoding="utf-8")
    sentinel = object()

    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(api_module, "META_PATH", metadata_path)
    monkeypatch.setattr(api_module, "_model", None)
    monkeypatch.setattr(api_module, "_metadata", {})
    monkeypatch.setattr(api_module.joblib, "load", lambda _: sentinel)

    assert api_module.load_model() is sentinel
    assert api_module._metadata == {"version": "test"}
