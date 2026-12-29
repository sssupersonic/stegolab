FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY cloud_backend/requirements.txt /app/cloud_backend/requirements.txt
RUN pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple \
    && pip config set global.trusted-host mirrors.cloud.tencent.com \
    && pip install --upgrade pip \
    && pip install -r /app/cloud_backend/requirements.txt

COPY src /app/src
COPY cloud_backend /app/cloud_backend
COPY webapp /app/webapp
COPY outputs/models /app/outputs/models
COPY pyproject.toml README.md /app/

EXPOSE 8080

CMD ["uvicorn", "cloud_backend.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
