import numpy as np
from fastapi.testclient import TestClient

from services.inference.main import app as inference_app
from services.monitor import main as monitor_main
from services.monitor.main import app as monitor_app
from services.monitor.main import calculate_psi
from services.trainer.main import app as trainer_app
from shared.data_generator import FEATURE_NAMES, generate_telemetry_dataset


def test_calculate_psi_detects_shift():
    rng = np.random.default_rng(42)
    ref = rng.normal(50.0, 10.0, 500)
    same = rng.normal(50.0, 10.0, 300)
    shifted = rng.normal(75.0, 10.0, 300)

    assert calculate_psi(ref, same) < 0.15
    assert calculate_psi(ref, shifted) > 0.5


def test_monitor_requires_minimum_logs(db_session):
    trainer_client = TestClient(trainer_app)
    mon_client = TestClient(monitor_app)

    trainer_client.post("/train", json={"n_samples": 400, "seed": 42})
    resp = mon_client.post("/check-drift", json={"window_size": 50, "auto_retrain": False})
    assert resp.status_code == 400


def test_monitor_normal_then_drift_triggers_retrain(db_session, monkeypatch):
    trainer_client = TestClient(trainer_app)
    inf_client = TestClient(inference_app)
    mon_client = TestClient(monitor_app)

    # Mock HTTP calls between microservices inside unit tests
    def fake_post(url: str, json: dict | None = None, timeout: float = 30.0):
        if url.endswith("/reload"):
            return inf_client.post("/reload")
        return trainer_client.post("/train", json=json)

    monkeypatch.setattr(monitor_main.httpx, "post", fake_post)

    # 1. Train baseline model on normal data
    r_train = trainer_client.post("/train", json={"n_samples": 800, "drift": False, "seed": 42})
    v1 = r_train.json()["version"]

    # 2. Send 150 normal samples -> no drift expected
    normal_df = generate_telemetry_dataset(n_samples=150, drift=False, seed=77)
    normal_items = normal_df[FEATURE_NAMES].to_dict(orient="records")
    assert inf_client.post("/predict/batch", json={"items": normal_items}).status_code == 200

    normal_check = mon_client.post(
        "/check-drift", json={"window_size": 150, "auto_retrain": True}
    )
    assert normal_check.status_code == 200
    assert normal_check.json()["drift_detected"] is False
    assert normal_check.json()["retraining_triggered"] is False

    # 3. Send 150 drifted samples -> drift & auto-retraining expected
    drifted_df = generate_telemetry_dataset(n_samples=150, drift=True, seed=88)
    drifted_items = drifted_df[FEATURE_NAMES].to_dict(orient="records")
    assert inf_client.post("/predict/batch", json={"items": drifted_items}).status_code == 200

    drift_check = mon_client.post(
        "/check-drift", json={"window_size": 150, "auto_retrain": True}
    )
    assert drift_check.status_code == 200
    drift_data = drift_check.json()
    assert drift_data["drift_detected"] is True
    assert drift_data["max_psi"] >= 0.2
    assert drift_data["retraining_triggered"] is True
    assert drift_data["new_model_version"] is not None
    assert drift_data["new_model_version"] != v1

    reports_resp = mon_client.get("/reports")
    assert reports_resp.status_code == 200
    assert len(reports_resp.json()) == 2