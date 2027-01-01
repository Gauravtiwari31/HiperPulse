# HiperPulse: FastAPI backend + static frontend in one container.
# No OpenCV/MediaPipe on the server (face tracking runs in the browser),
# so the image avoids the libGL.so.1 problem entirely.
FROM python:3.11-slim

# Build revision recorded in evidence receipts: docker build --build-arg GIT_SHA=$(git rev-parse HEAD) .
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRONTEND_DIR=/app/frontend \
    PORT=8080

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend/app backend/app
COPY frontend frontend

RUN useradd --create-home --uid 10001 hiperpulse
USER hiperpulse

WORKDIR /app/backend
EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
