from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from services.trainer.pipeline import train_and_register_models
from shared import config
from shared.database import get_db, init_db
from shared.db_models import ModelVersion


@asynccontextmanager
async def lifespan(_: FastAPI):
    Path(config.settings.artifacts_dir).mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(title="MLOps Trainer Service", version="1.0.0", lifespan=lifespan)


class TrainRequest(BaseModel):
    n_samples: int = Field(default=1500, ge=200, le=20000)
    drift: bool = False
    seed: int = 42
    force_promote: bool = False


class CandidateSchema(BaseModel):
    algorithm: str
    accuracy: float
    f1_score: float
    roc_auc: float


class TrainResponse(BaseModel):
    version: str
    winner_algorithm: str
    accuracy: float
    f1_score: float
    roc_auc: float
    promoted: bool
    candidates: list[CandidateSchema]


class ModelInfoSchema(BaseModel):
    version: str
    algorithm: str
    accuracy: float
    f1_score: float
    roc_auc: float
    is_production: bool
    created_at: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "trainer"}


@app.post("/train", response_model=TrainResponse)
def train_model(payload: TrainRequest, db: Session = Depends(get_db)) -> TrainResponse:
    outcome = train_and_register_models(
        db=db,
        n_samples=payload.n_samples,
        drift=payload.drift,
        seed=payload.seed,
        force_promote=payload.force_promote,
    )

    if outcome.promoted:
        try:
            httpx.post(f"{config.settings.inference_url}/reload", timeout=3.0)
        except httpx.HTTPError:
            pass

    return TrainResponse(
        version=outcome.version,
        winner_algorithm=outcome.winner_algorithm,
        accuracy=outcome.accuracy,
        f1_score=outcome.f1_score,
        roc_auc=outcome.roc_auc,
        promoted=outcome.promoted,
        candidates=[
            CandidateSchema(
                algorithm=c.algorithm,
                accuracy=c.accuracy,
                f1_score=c.f1_score,
                roc_auc=c.roc_auc,
            )
            for c in outcome.candidates
        ],
    )


@app.get("/models", response_model=list[ModelInfoSchema])
def list_models(db: Session = Depends(get_db)) -> list[ModelInfoSchema]:
    records = db.query(ModelVersion).order_by(ModelVersion.id.desc()).all()
    return [
        ModelInfoSchema(
            version=r.version,
            algorithm=r.algorithm,
            accuracy=r.accuracy,
            f1_score=r.f1_score,
            roc_auc=r.roc_auc,
            is_production=r.is_production,
            created_at=r.created_at.isoformat(),
        )
        for r in records
    ]