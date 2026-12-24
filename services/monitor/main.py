import json
from contextlib import asynccontextmanager

import httpx
import numpy as np
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy import stats
from sqlalchemy.orm import Session

from shared import config
from shared.data_generator import FEATURE_NAMES
from shared.database import get_db, init_db
from shared.db_models import DriftReport, ModelVersion, PredictionLog


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between reference and actual arrays."""
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 3:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    eps = 1e-4
    expected_pct = np.clip(expected_counts / max(len(expected), 1), eps, None)
    actual_pct = np.clip(actual_counts / max(len(actual), 1), eps, None)

    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return round(float(psi_value), 4)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="MLOps Drift Monitor Service", version="1.0.0", lifespan=lifespan)


class DriftCheckRequest(BaseModel):
    window_size: int = Field(default=200, ge=20, le=5000)
    auto_retrain: bool = True


class FeatureDriftDetail(BaseModel):
    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    drifted: bool


class DriftCheckResponse(BaseModel):
    model_version: str
    sample_size: int
    drift_detected: bool
    max_psi: float
    min_p_value: float
    retraining_triggered: bool
    new_model_version: str | None = None
    features: list[FeatureDriftDetail]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "monitor"}


@app.post("/check-drift", response_model=DriftCheckResponse)
def check_drift(
    payload: DriftCheckRequest, db: Session = Depends(get_db)
) -> DriftCheckResponse:
    prod_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.is_production.is_(True))
        .order_by(ModelVersion.id.desc())
        .first()
    )
    if prod_model is None:
        raise HTTPException(status_code=404, detail="No production model found in registry.")

    logs = (
        db.query(PredictionLog)
        .filter(PredictionLog.model_version == prod_model.version)
        .order_by(PredictionLog.id.desc())
        .limit(payload.window_size)
        .all()
    )
    if len(logs) < 20:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough prediction logs ({len(logs)}/20 minimum) for drift check.",
        )

    baseline_dict = json.loads(prod_model.baseline_data_json)
    feature_details: list[FeatureDriftDetail] = []
    ks_drifted_count = 0

    for feat in FEATURE_NAMES:
        expected = np.array(baseline_dict[feat], dtype=float)
        actual = np.array([getattr(log, feat) for log in logs], dtype=float)

        psi = calculate_psi(expected, actual)
        ks_stat, p_val = stats.ks_2samp(expected, actual)
        p_val_f = float(p_val)

        if p_val_f < config.settings.ks_alpha:
            ks_drifted_count += 1

        is_feat_drifted = (
            psi >= config.settings.psi_threshold or p_val_f < config.settings.ks_alpha
        )
        feature_details.append(
            FeatureDriftDetail(
                feature=feat,
                psi=psi,
                ks_statistic=round(float(ks_stat), 4),
                ks_p_value=round(p_val_f, 6),
                drifted=is_feat_drifted,
            )
        )

    max_psi = max(f.psi for f in feature_details)
    min_p_value = min(f.ks_p_value for f in feature_details)
    drift_detected = bool(
        max_psi >= config.settings.psi_threshold or ks_drifted_count >= 2
    )

    retraining_triggered = False
    new_model_version = None

    if drift_detected and payload.auto_retrain:
        try:
            resp = httpx.post(
                f"{config.settings.trainer_url}/train",
                json={"n_samples": 1500, "drift": True, "seed": 101, "force_promote": True},
                timeout=30.0,
            )
            if resp.status_code == 200:
                retraining_triggered = True
                new_model_version = resp.json().get("version")
        except httpx.HTTPError:
            retraining_triggered = False

    report = DriftReport(
        model_version=prod_model.version,
        sample_size=len(logs),
        drift_detected=drift_detected,
        max_psi=max_psi,
        min_p_value=min_p_value,
        details_json=json.dumps([f.model_dump() for f in feature_details]),
        retraining_triggered=retraining_triggered,
    )
    db.add(report)
    db.commit()

    return DriftCheckResponse(
        model_version=prod_model.version,
        sample_size=len(logs),
        drift_detected=drift_detected,
        max_psi=max_psi,
        min_p_value=min_p_value,
        retraining_triggered=retraining_triggered,
        new_model_version=new_model_version,
        features=feature_details,
    )


@app.get("/reports")
def list_reports(db: Session = Depends(get_db)) -> list[dict[str, object]]:
    reports = db.query(DriftReport).order_by(DriftReport.id.desc()).all()
    return [
        {
            "id": r.id,
            "model_version": r.model_version,
            "sample_size": r.sample_size,
            "drift_detected": r.drift_detected,
            "max_psi": r.max_psi,
            "min_p_value": r.min_p_value,
            "retraining_triggered": r.retraining_triggered,
            "created_at": r.created_at.isoformat(),
        }
        for r in reports
    ]