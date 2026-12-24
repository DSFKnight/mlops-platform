from fastapi.testclient import TestClient

from services.inference.main import app as inference_app
from services.trainer.main import app as trainer_app


def _sample_payload() -> dict[str, float | int]:
    return {
        "cpu_usage": 82.5,
        "memory_usage": 78.0,
        "request_latency_ms": 340.0,
        "error_rate": 0.06,
        "active_connections": 280,
        "queue_depth": 45,
    }


def test_predict_fails_when_no_model_trained(db_session):
    inf_client = TestClient(inference_app)
    resp = inf_client.post("/predict", json=_sample_payload())
    assert resp.status_code == 503


def test_predict_single_batch_and_metrics(db_session):
    trainer_client = TestClient(trainer_app)
    inf_client = TestClient(inference_app)

    train_resp = trainer_client.post("/train", json={"n_samples": 500, "seed": 42})
    assert train_resp.status_code == 200
    version = train_resp.json()["version"]

    pred_resp = inf_client.post("/predict", json=_sample_payload())
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["model_version"] == version
    assert pred_data["predicted_class"] in (0, 1)
    assert 0.0 <= pred_data["incident_probability"] <= 1.0
    assert pred_data["risk_level"] in ("low", "medium", "high")

    batch_resp = inf_client.post("/predict/batch", json={"items": [_sample_payload()] * 5})
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 5

    info_resp = inf_client.get("/model-info")
    assert info_resp.status_code == 200
    assert info_resp.json()["version"] == version

    metrics_resp = inf_client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["total_logged_predictions"] == 6