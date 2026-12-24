import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "cpu_usage",
    "memory_usage",
    "request_latency_ms",
    "error_rate",
    "active_connections",
    "queue_depth",
]
TARGET_NAME = "is_incident"


def generate_telemetry_dataset(
    n_samples: int = 1200,
    drift: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic IT-service telemetry with optional distribution drift."""
    rng = np.random.default_rng(seed)

    if not drift:
        cpu = np.clip(rng.normal(45.0, 15.0, n_samples), 2.0, 100.0)
        mem = np.clip(rng.normal(55.0, 12.0, n_samples), 5.0, 100.0)
        latency = np.clip(rng.normal(120.0, 45.0, n_samples), 10.0, 2000.0)
        error_rate = np.clip(rng.normal(0.015, 0.01, n_samples), 0.0, 1.0)
        connections = np.clip(rng.normal(150.0, 40.0, n_samples), 1, 2000).astype(int)
        queue = np.clip(rng.normal(12.0, 6.0, n_samples), 0, 500).astype(int)
    else:
        # Simulating traffic surge + memory leak shifting feature distributions
        cpu = np.clip(rng.normal(72.0, 14.0, n_samples), 5.0, 100.0)
        mem = np.clip(rng.normal(76.0, 10.0, n_samples), 10.0, 100.0)
        latency = np.clip(rng.normal(280.0, 80.0, n_samples), 20.0, 3000.0)
        error_rate = np.clip(rng.normal(0.055, 0.025, n_samples), 0.0, 1.0)
        connections = np.clip(rng.normal(290.0, 60.0, n_samples), 5, 3000).astype(int)
        queue = np.clip(rng.normal(40.0, 15.0, n_samples), 0, 800).astype(int)

    # Non-linear risk score so tree/boosting ensembles outperform linear baseline
    interaction = np.maximum(0.0, cpu - 60.0) * np.maximum(0.0, mem - 60.0) / 15.0
    risk_score = (
        0.045 * (cpu - 50.0)
        + 0.035 * (mem - 58.0)
        + 0.012 * (latency - 130.0)
        + 38.0 * (error_rate - 0.02)
        + 0.04 * (queue - 15.0)
        + 0.12 * interaction
        - 0.7
    )
    probs = 1.0 / (1.0 + np.exp(-risk_score))
    labels = (rng.random(n_samples) < probs).astype(int)

    return pd.DataFrame(
        {
            "cpu_usage": np.round(cpu, 2),
            "memory_usage": np.round(mem, 2),
            "request_latency_ms": np.round(latency, 2),
            "error_rate": np.round(error_rate, 4),
            "active_connections": connections,
            "queue_depth": queue,
            TARGET_NAME: labels,
        }
    )