from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from services.inference import main as inference_main
from services.monitor import main as monitor_main
from services.trainer import main as trainer_main
from shared import config
from shared.config import Settings
from shared.database import Base, get_db


@pytest.fixture()
def db_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{tmp_path / 'test_mlops.db'}"

    test_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(
        config,
        "settings",
        Settings(
            database_url=db_url,
            artifacts_dir=str(artifacts_dir),
            trainer_url="http://test-trainer",
            inference_url="http://test-inference",
            psi_threshold=0.2,
            ks_alpha=0.01,
        ),
    )

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    for app in (trainer_main.app, inference_main.app, monitor_main.app):
        app.dependency_overrides[get_db] = override_get_db

    inference_main.cache.reset()
    inference_main.cache.total_requests = 0
    inference_main.cache.total_incidents = 0
    inference_main.cache.total_latency_ms = 0.0

    session = testing_session_local()
    try:
        yield session
    finally:
        session.close()
        for app in (trainer_main.app, inference_main.app, monitor_main.app):
            app.dependency_overrides.clear()
        test_engine.dispose()