# MLOps Microservice Platform (Telemetry Incident Prediction)

[![MLOps Platform CI](https://github.com/DSFKnight/mlops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/DSFKnight/mlops-platform/actions/workflows/ci.yml)

Прототип распределённой MLOps-платформы на базе микросервисной архитектуры для автоматизации жизненного цикла моделей машинного обучения (обучение, выбор победителя, онлайн-инференс, мониторинг дрейфа данных и замкнутое переобучение).

## Архитектура
- **`trainer` (FastAPI, :8001)** — обучение конкурирующих моделей (`LogisticRegression`, `RandomForest`, `GradientBoosting`), выбор лучшей по ROC-AUC (*Champion/Challenger*), сохранение артефактов `.joblib` и регистрация в PostgreSQL.
- **`inference` (FastAPI, :8002)** — REST API для одиночных и пакетных предсказаний риска сбоя ИТ-сервиса с логированием запросов в БД и сбором метрик производительности.
- **`monitor` (FastAPI, :8003)** — оценка дрейфа входных данных (PSI + критерий Колмогорова–Смирнова) и автоматический запуск переобучения при деградации распределений.
- **`db` (PostgreSQL 16)** — реестр версий моделей, журнал предсказаний и отчёты мониторинга.

## Быстрый старт (Docker Compose)
```bash
docker compose up --build -d
Swagger-документация сервисов:
Trainer: http://localhost:8001/docs
Inference: http://localhost:8002/docs
Monitor: http://localhost:8003/docs
```
## Запуск тестов и эксперимента
```bash
ruff check .
pytest -v
python scripts/run_experiment.py
```