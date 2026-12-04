from fastapi.testclient import TestClient

import mlops.api as api_module
from mlops.api import app

client = TestClient(app)


def test_health_endpoint():
    assert client.get("/health").json() == {"status": "ok"}


def test_readiness_reports_missing_model_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "MODEL_PATH", tmp_path / "missing-model.joblib")
    monkeypatch.setattr(api_module, "_model", None)

    response = client.get("/ready")

    assert response.status_code == 503
    assert "Model artefact missing" in response.json()["detail"]


def test_prediction_validates_customer_snapshot_before_model_loading():
    response = client.post(
        "/predict",
        json={
            "tenure_months": 0,
            "monthly_charges": 80.0,
            "support_tickets_90d": 1,
            "payment_failures_90d": 0,
            "usage_change_pct": -5.0,
            "contract_type": "monthly",
            "payment_method": "card",
            "region": "north",
        },
    )

    assert response.status_code == 422
