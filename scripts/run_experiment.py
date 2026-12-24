import json
import time
from pathlib import Path

import httpx
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from shared.data_generator import FEATURE_NAMES, generate_telemetry_dataset  # noqa: E402

TRAINER_URL = "http://localhost:8001"
INFERENCE_URL = "http://localhost:8002"
MONITOR_URL = "http://localhost:8003"
REPORTS_DIR = Path("reports")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=30.0) as client:
        # 0. Health check
        for name, url in [
            ("Trainer", TRAINER_URL),
            ("Inference", INFERENCE_URL),
            ("Monitor", MONITOR_URL),
        ]:
            r = client.get(f"{url}/health")
            r.raise_for_status()
            print(f"[OK] {name}: {r.json()}")

        # 1. Initial training on normal telemetry
        print("\n--- Шаг 1: Первичное обучение моделей (нормальный режим) ---")
        train_res = client.post(
            f"{TRAINER_URL}/train",
            json={"n_samples": 2000, "drift": False, "seed": 42, "force_promote": True},
        )
        train_res.raise_for_status()
        train_data = train_res.json()
        print(f"Победитель: {train_data['winner_algorithm']} ({train_data['version']})")
        for c in train_data["candidates"]:
            print(
                f"  - {c['algorithm']}: Accuracy={c['accuracy']}, "
                f"F1={c['f1_score']}, ROC-AUC={c['roc_auc']}"
            )

        # 2. Load test: 200 sequential HTTP requests to /predict
        print("\n--- Шаг 2: Нагрузочный тест (200 запросов нормальной телеметрии) ---")
        normal_df = generate_telemetry_dataset(n_samples=200, drift=False, seed=2025)
        normal_items = normal_df[FEATURE_NAMES].to_dict(orient="records")

        http_latencies_ms = []
        model_latencies_ms = []
        t0 = time.perf_counter()
        for item in normal_items:
            req_start = time.perf_counter()
            resp = client.post(f"{INFERENCE_URL}/predict", json=item)
            resp.raise_for_status()
            http_latencies_ms.append((time.perf_counter() - req_start) * 1000.0)
            model_latencies_ms.append(resp.json()["inference_time_ms"])
        total_sec = time.perf_counter() - t0

        p50 = float(np.percentile(http_latencies_ms, 50))
        p95 = float(np.percentile(http_latencies_ms, 95))
        p99 = float(np.percentile(http_latencies_ms, 99))
        rps = round(len(normal_items) / total_sec, 2)
        print(
            f"HTTP Latency: p50={p50:.2f} ms, p95={p95:.2f} ms, p99={p99:.2f} ms | RPS={rps}"
        )

        # 3. Drift check on normal traffic
        print("\n--- Шаг 3: Проверка дрейфа на нормальном трафике ---")
        normal_drift_res = client.post(
            f"{MONITOR_URL}/check-drift",
            json={"window_size": 200, "auto_retrain": False},
        )
        normal_drift_res.raise_for_status()
        normal_drift = normal_drift_res.json()
        print(
            f"Drift detected={normal_drift['drift_detected']}, "
            f"max_PSI={normal_drift['max_psi']}, min_p={normal_drift['min_p_value']}"
        )

        # 4. Simulate traffic degradation / data drift
        print("\n--- Шаг 4: Подача дрейфующих данных и автопереобучение ---")
        drifted_df = generate_telemetry_dataset(n_samples=200, drift=True, seed=2026)
        drifted_items = drifted_df[FEATURE_NAMES].to_dict(orient="records")
        batch_res = client.post(f"{INFERENCE_URL}/predict/batch", json={"items": drifted_items})
        batch_res.raise_for_status()

        drift_res = client.post(
            f"{MONITOR_URL}/check-drift",
            json={"window_size": 200, "auto_retrain": True},
        )
        drift_res.raise_for_status()
        drift_data = drift_res.json()
        print(
            f"Drift detected={drift_data['drift_detected']}, "
            f"max_PSI={drift_data['max_psi']}, "
            f"retraining_triggered={drift_data['retraining_triggered']}, "
            f"new_model={drift_data['new_model_version']}"
        )

        # 5. Verify hot-reload & stability after retraining
        print("\n--- Шаг 5: Проверка стабилизации после переобучения ---")
        info_res = client.get(f"{INFERENCE_URL}/model-info")
        info_res.raise_for_status()
        active_info = info_res.json()
        print(f"Активная модель в Inference: {active_info['version']} ({active_info['algorithm']})")

        post_df = generate_telemetry_dataset(n_samples=200, drift=True, seed=2027)
        post_items = post_df[FEATURE_NAMES].to_dict(orient="records")
        client.post(f"{INFERENCE_URL}/predict/batch", json={"items": post_items}).raise_for_status()

        post_check = client.post(
            f"{MONITOR_URL}/check-drift",
            json={"window_size": 200, "auto_retrain": False},
        )
        post_check.raise_for_status()
        post_data = post_check.json()
        print(
            f"После переобучения: Drift detected={post_data['drift_detected']}, "
            f"max_PSI={post_data['max_psi']}"
        )

    # Save summary JSON
    summary = {
        "initial_training": train_data,
        "latency_benchmark": {
            "requests": len(normal_items),
            "rps": rps,
            "http_p50_ms": round(p50, 2),
            "http_p95_ms": round(p95, 2),
            "http_p99_ms": round(p99, 2),
            "model_avg_ms": round(float(np.mean(model_latencies_ms)), 3),
        },
        "normal_drift_check": normal_drift,
        "drifted_check_with_retrain": drift_data,
        "post_retrain_check": post_data,
    }
    (REPORTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plot 1: Model comparison
    algos = [c["algorithm"] for c in train_data["candidates"]]
    acc = [c["accuracy"] for c in train_data["candidates"]]
    f1 = [c["f1_score"] for c in train_data["candidates"]]
    auc = [c["roc_auc"] for c in train_data["candidates"]]

    x = np.arange(len(algos))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, acc, width, label="Accuracy", color="#4C72B0")
    ax.bar(x, f1, width, label="F1-score", color="#55A868")
    ax.bar(x + width, auc, width, label="ROC-AUC", color="#C44E52")
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение моделей-кандидатов (Champion / Challenger)")
    ax.set_xticks(x)
    ax.set_xticklabels(algos)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "1_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Feature PSI comparison (Normal vs Drift)
    feats = [f["feature"] for f in normal_drift["features"]]
    psi_norm = [f["psi"] for f in normal_drift["features"]]
    psi_drift = [f["psi"] for f in drift_data["features"]]

    x2 = np.arange(len(feats))
    width2 = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x2 - width2 / 2, psi_norm, width2, label="Нормальный трафик", color="#4C72B0")
    ax.bar(x2 + width2 / 2, psi_drift, width2, label="Дрейф данных", color="#DD8452")
    ax.axhline(0.2, color="red", linestyle="--", linewidth=1.5, label="Порог дрейфа (PSI = 0.2)")
    ax.set_ylabel("Индекс стабильности популяции (PSI)")
    ax.set_title("Детекция дрейфа данных по признакам телеметрии")
    ax.set_xticks(x2)
    ax.set_xticklabels(feats, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "2_feature_drift_psi.png", dpi=150)
    plt.close(fig)

    # Plot 3: HTTP Latency histogram
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(http_latencies_ms, bins=25, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(p50, color="green", linestyle="--", linewidth=1.8, label=f"p50 = {p50:.2f} ms")
    ax.axvline(p95, color="red", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.2f} ms")
    ax.set_xlabel("Время ответа HTTP /predict (мс)")
    ax.set_ylabel("Количество запросов")
    ax.set_title("Распределение задержки инференса (200 запросов)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "3_inference_latency.png", dpi=150)
    plt.close(fig)

    print("\nГотово! Все результаты и 3 графика сохранены в папку reports/.")


if __name__ == "__main__":
    main()