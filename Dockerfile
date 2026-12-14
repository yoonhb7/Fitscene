# Stage 1: Build React 19 + TypeScript + Three.js production SPA
FROM node:22-slim AS web-builder
WORKDIR /build
COPY package.json package-lock.json tsconfig.json index.html ./
COPY src ./src
COPY public ./public
RUN npm ci && npm run build

# Stage 2: Lightweight Python FastAPI + YOLO ONNX Runtime (< 200MB RAM for Render Free 512MB)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    FITSCENE_DATA_DIR=/tmp/fitscene_data

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --upgrade pip && \
    pip install \
      "fastapi>=0.115,<1" \
      "uvicorn[standard]>=0.30,<1" \
      "websockets>=13,<16" \
      "Pillow>=10,<13" \
      "numpy>=1.26,<3" \
      "onnxruntime>=1.20,<2" \
      "requests>=2.31"

COPY server ./server
COPY models ./models
COPY --from=web-builder /build/dist ./dist

RUN mkdir -p /tmp/fitscene_data

EXPOSE 10000

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips '*'"]
