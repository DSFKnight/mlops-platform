import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./local_mlops.db")
    artifacts_dir: str = os.getenv("ARTIFACTS_DIR", "./artifacts")
    trainer_url: str = os.getenv("TRAINER_URL", "http://localhost:8001")
    inference_url: str = os.getenv("INFERENCE_URL", "http://localhost:8002")
    psi_threshold: float = float(os.getenv("PSI_THRESHOLD", "0.2"))
    ks_alpha: float = float(os.getenv("KS_ALPHA", "0.01"))


settings = Settings()