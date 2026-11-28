from fastapi.testclient import TestClient
from mlops.api import app

def test_health_endpoint():
    client=TestClient(app)
    assert client.get("/health").json()=={"status":"ok"}
