import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert "status" in payload and payload["status"] == "ok"


def test_predict_endpoint_handles_missing_model() -> None:
    health = client.get("/health").json()
    if not health.get("model_loaded"):
        pytest.skip("Model artifacts missing; train the model first.")

    payload = {"city": "Delhi", "days_of_history": 90, "parameter": "pm25"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_aqi" in data
    assert isinstance(data["predicted_aqi"], (float, int))


