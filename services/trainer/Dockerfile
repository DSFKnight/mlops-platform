FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shared/ ./shared/
COPY services/trainer/ ./services/trainer/

EXPOSE 8001

CMD ["uvicorn", "services.trainer.main:app", "--host", "0.0.0.0", "--port", "8001"]