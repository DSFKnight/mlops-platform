import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from shared import config
from shared.data_generator import FEATURE_NAMES, TARGET_NAME, generate_telemetry_dataset
from shared.db_models import ModelVersion


@dataclass
class CandidateMetric:
    algorithm: str
    accuracy: float
    f1_score: float
    roc_auc: float


@dataclass
class TrainingOutcome:
    version: str
    winner_algorithm: str
    accuracy: float
    f1_score: float
    roc_auc: float
    promoted: bool
    candidates: list[CandidateMetric]


def train_and_register_models(
    db: Session,
    n_samples: int = 1500,
    drift: bool = False,
    seed: int = 42,
    force_promote: bool = False,
    artifacts_dir: Path | None = None,
) -> TrainingOutcome:
    """Train competing ML models, compare metrics, and register the winner."""
    df = generate_telemetry_dataset(n_samples=n_samples, drift=drift, seed=seed)
    x = df[FEATURE_NAMES]
    y = df[TARGET_NAME]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )

    candidates_models = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120, max_depth=8, random_state=seed
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed
        ),
    }

    candidate_metrics: list[CandidateMetric] = []
    trained_estimators = {}

    for name, estimator in candidates_models.items():
        estimator.fit(x_train, y_train)
        y_pred = estimator.predict(x_test)
        y_prob = estimator.predict_proba(x_test)[:, 1]

        metric = CandidateMetric(
            algorithm=name,
            accuracy=round(float(accuracy_score(y_test, y_pred)), 4),
            f1_score=round(float(f1_score(y_test, y_pred)), 4),
            roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
        )
        candidate_metrics.append(metric)
        trained_estimators[name] = estimator

    # Select Champion model by ROC-AUC
    winner_metric = max(candidate_metrics, key=lambda m: m.roc_auc)
    winner_model = trained_estimators[winner_metric.algorithm]

    target_dir = artifacts_dir or Path(config.settings.artifacts_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version = f"v{timestamp}_{uuid.uuid4().hex[:6]}"
    artifact_path = target_dir / f"model_{version}.joblib"
    joblib.dump(winner_model, artifact_path)

    current_prod = (
        db.query(ModelVersion)
        .filter(ModelVersion.is_production.is_(True))
        .order_by(ModelVersion.id.desc())
        .first()
    )

    should_promote = (
        current_prod is None
        or force_promote
        or winner_metric.roc_auc >= current_prod.roc_auc
    )

    if should_promote and current_prod is not None:
        db.query(ModelVersion).filter(ModelVersion.is_production.is_(True)).update(
            {"is_production": False}
        )

    baseline_sample = x_train.head(500).to_dict(orient="list")
    model_record = ModelVersion(
        version=version,
        algorithm=winner_metric.algorithm,
        artifact_path=str(artifact_path),
        accuracy=winner_metric.accuracy,
        f1_score=winner_metric.f1_score,
        roc_auc=winner_metric.roc_auc,
        is_production=should_promote,
        baseline_data_json=json.dumps(baseline_sample),
    )
    db.add(model_record)
    db.commit()

    return TrainingOutcome(
        version=version,
        winner_algorithm=winner_metric.algorithm,
        accuracy=winner_metric.accuracy,
        f1_score=winner_metric.f1_score,
        roc_auc=winner_metric.roc_auc,
        promoted=should_promote,
        candidates=candidate_metrics,
    )