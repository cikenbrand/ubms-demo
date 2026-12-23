FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim-bookworm
ARG TORCH_CHANNEL=cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ubms-yolo YOLO_OFFLINE=true YOLO_AUTOINSTALL=false \
    MPLCONFIGDIR=/tmp/ubms-mpl HOME=/tmp
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/${TORCH_CHANNEL} torch==2.8.0 torchvision==0.23.0 \
    && python -m pip install -r requirements.txt && python -m pip check
COPY backend/*.py ./backend/
COPY models/*.pt ./models/
COPY --from=web /web/dist ./frontend/dist
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/api/health',timeout=4).read()"
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8080","--workers","1","--no-access-log"]
