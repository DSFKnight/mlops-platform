import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from shared.data_generator import FEATURE_NAMES
from shared.database import get_db, init_db
from shared.db_models import ModelVersion, PredictionLog


class ModelCache:
    def __init__(self) -> None:
        self.model = None
        self.version: str | None = None
        self.algorithm: str | None = None
        self.total_requests: int = 0
        self.total_incidents: int = 0
        self.total_latency_ms: float = 0.0

    def reset(self) -> None:
        self.model = None
        self.version = None
        self.algorithm = None


cache = ModelCache()


def _ensure_latest_model(db: Session, force_reload: bool = False) -> ModelVersion:
    prod_record = (
        db.query(ModelVersion)
        .filter(ModelVersion.is_production.is_(True))
        .order_by(ModelVersion.id.desc())
        .first()
    )
    if prod_record is None:
        raise HTTPException(
            status_code=503,
            detail="No production model available. Trigger POST /train on trainer service first.",
        )

    if force_reload or cache.model is None or cache.version != prod_record.version:
        artifact = Path(prod_record.artifact_path)
        if not artifact.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Model artifact not found at {artifact}",
            )
        cache.model = joblib.load(artifact)
        cache.version = prod_record.version
        cache.algorithm = prod_record.algorithm

    return prod_record


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="MLOps Inference Service", version="1.0.0", lifespan=lifespan)


class TelemetryInput(BaseModel):
    cpu_usage: float = Field(..., ge=0.0, le=100.0)
    memory_usage: float = Field(..., ge=0.0, le=100.0)
    request_latency_ms: float = Field(..., ge=0.0, le=60000.0)
    error_rate: float = Field(..., ge=0.0, le=1.0)
    active_connections: int = Field(..., ge=0, le=100000)
    queue_depth: int = Field(..., ge=0, le=50000)


class PredictionResponse(BaseModel):
    model_version: str
    predicted_class: int
    incident_probability: float
    risk_level: str
    inference_time_ms: float


class BatchPredictionRequest(BaseModel):
    items: list[TelemetryInput] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    model_version: str
    count: int
    incidents_detected: int
    avg_inference_time_ms: float
    predictions: list[PredictionResponse]


def _classify_risk(prob: float) -> str:
    if prob >= 0.7:
        return "high"
    if prob >= 0.4:
        return "medium"
    return "low"


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "inference",
        "model_loaded": cache.model is not None,
        "model_version": cache.version,
    }


@app.post("/reload")
def reload_model(db: Session = Depends(get_db)) -> dict[str, str]:
    record = _ensure_latest_model(db, force_reload=True)
    return {
        "status": "reloaded",
        "version": record.version,
        "algorithm": record.algorithm,
    }


@app.get("/model-info")
def model_info(db: Session = Depends(get_db)) -> dict[str, object]:
    record = _ensure_latest_model(db)
    return {
        "version": record.version,
        "algorithm": record.algorithm,
        "accuracy": record.accuracy,
        "f1_score": record.f1_score,
        "roc_auc": record.roc_auc,
        "created_at": record.created_at.isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TelemetryInput, db: Session = Depends(get_db)) -> PredictionResponse:
    prod_record = _ensure_latest_model(db)

    features_df = pd.DataFrame([payload.model_dump()], columns=FEATURE_NAMES)
    start = time.perf_counter()
    prob = float(cache.model.predict_proba(features_df)[0][1])
    pred_class = int(prob >= 0.5)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 4)

    log_entry = PredictionLog(
        model_version=prod_record.version,
        cpu_usage=payload.cpu_usage,
        memory_usage=payload.memory_usage,
        request_latency_ms=payload.request_latency_ms,
        error_rate=payload.error_rate,
        active_connections=payload.active_connections,
        queue_depth=payload.queue_depth,
        predicted_class=pred_class,
        predicted_prob=round(prob, 4),
        inference_time_ms=elapsed_ms,
    )
    db.add(log_entry)
    db.commit()

    cache.total_requests += 1
    cache.total_incidents += pred_class
    cache.total_latency_ms += elapsed_ms

    return PredictionResponse(
        model_version=prod_record.version,
        predicted_class=pred_class,
        incident_probability=round(prob, 4),
        risk_level=_classify_risk(prob),
        inference_time_ms=elapsed_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest, db: Session = Depends(get_db)
) -> BatchPredictionResponse:
    prod_record = _ensure_latest_model(db)

    rows = [item.model_dump() for item in payload.items]
    features_df = pd.DataFrame(rows, columns=FEATURE_NAMES)

    start = time.perf_counter()
    probs = cache.model.predict_proba(features_df)[:, 1]
    total_ms = (time.perf_counter() - start) * 1000.0
    per_item_ms = round(total_ms / len(rows), 4)

    responses: list[PredictionResponse] = []
    logs: list[PredictionLog] = []
    incidents = 0

    for item, prob in zip(payload.items, probs):
        prob_f = float(prob)
        pred_class = int(prob_f >= 0.5)
        incidents += pred_class

        logs.append(
            PredictionLog(
                model_version=prod_record.version,
                cpu_usage=item.cpu_usage,
                memory_usage=item.memory_usage,
                request_latency_ms=item.request_latency_ms,
                error_rate=item.error_rate,
                active_connections=item.active_connections,
                queue_depth=item.queue_depth,
                predicted_class=pred_class,
                predicted_prob=round(prob_f, 4),
                inference_time_ms=per_item_ms,
            )
        )
        responses.append(
            PredictionResponse(
                model_version=prod_record.version,
                predicted_class=pred_class,
                incident_probability=round(prob_f, 4),
                risk_level=_classify_risk(prob_f),
                inference_time_ms=per_item_ms,
            )
        )

    db.add_all(logs)
    db.commit()

    cache.total_requests += len(rows)
    cache.total_incidents += incidents
    cache.total_latency_ms += total_ms

    return BatchPredictionResponse(
        model_version=prod_record.version,
        count=len(rows),
        incidents_detected=incidents,
        avg_inference_time_ms=per_item_ms,
        predictions=responses,
    )


@app.get("/metrics")
def metrics(db: Session = Depends(get_db)) -> dict[str, object]:
    db_logs_count = db.query(PredictionLog).count()
    avg_latency = (
        round(cache.total_latency_ms / cache.total_requests, 4)
        if cache.total_requests > 0
        else 0.0
    )
    incident_rate = (
        round(cache.total_incidents / cache.total_requests, 4)
        if cache.total_requests > 0
        else 0.0
    )
    return {
        "active_model_version": cache.version,
        "active_algorithm": cache.algorithm,
        "session_requests": cache.total_requests,
        "session_incident_rate": incident_rate,
        "avg_inference_time_ms": avg_latency,
        "total_logged_predictions": db_logs_count,
    }