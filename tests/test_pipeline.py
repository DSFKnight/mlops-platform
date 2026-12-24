from pathlib import Path

from fastapi.testclient import TestClient

from services.trainer.main import app as trainer_app
from shared import config
from shared.data_generator import FEATURE_NAMES, TARGET_NAME, generate_telemetry_dataset


def test_data_generator_normal_and_drift():
    normal_df = generate_telemetry_dataset(n_samples=300, drift=False, seed=42)
    drifted_df = generate_telemetry_dataset(n_samples=300, drift=True, seed=42)

    assert len(normal_df) == 300
    assert list(normal_df.columns) == [*FEATURE_NAMES, TARGET_NAME]
    assert drifted_df["cpu_usage"].mean() > normal_df["cpu_usage"].mean() + 15.0
    assert drifted_df["request_latency_ms"].mean() > normal_df["request_latency_ms"].mean() + 80.0


def test_trainer_trains_three_models_and_registers_winner(db_session):
    client = TestClient(trainer_app)

    resp = client.post("/train", json={"n_samples": 600, "drift": False, "seed": 42})
    assert resp.status_code == 200
    data = resp.json()

    assert data["promoted"] is True
    assert len(data["candidates"]) == 3
    assert data["roc_auc"] >= 0.70

    artifacts = list(Path(config.settings.artifacts_dir).glob("*.joblib"))
    assert len(artifacts) == 1

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    models_list = models_resp.json()
    assert len(models_list) == 1
    assert models_list[0]["is_production"] is True


def test_champion_challenger_keeps_single_production_model(db_session):
    client = TestClient(trainer_app)

    r1 = client.post("/train", json={"n_samples": 500, "seed": 1, "force_promote": True})
    r2 = client.post("/train", json={"n_samples": 500, "seed": 2, "force_promote": True})
    assert r1.status_code == 200
    assert r2.status_code == 200

    models = client.get("/models").json()
    assert len(models) == 2
    prod_models = [m for m in models if m["is_production"]]
    assert len(prod_models) == 1
    assert prod_models[0]["version"] == r2.json()["version"]