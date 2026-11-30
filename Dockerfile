FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/models \
    MALLOC_ARENA_MAX=2 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

# No PyTorch: models run on ONNX Runtime (fastembed), so the app fits in ~512 MB RAM.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding + reranker models into the image so startup is offline and fast.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('${EMBED_MODEL}', cache_dir='/models'); TextCrossEncoder('${RERANK_MODEL}', cache_dir='/models')"

COPY app ./app
COPY cli.py .

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}/api/health')" || exit 1

CMD ["python", "-m", "app.main"]
