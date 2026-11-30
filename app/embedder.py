"""Embedding model: turns text into normalized vectors for semantic search.

Runs BAAI/bge-small-en-v1.5 with fastembed (ONNX Runtime) instead of PyTorch,
so the whole app fits in ~512 MB RAM (e.g. Render free tier).
"""
import numpy as np
from fastembed import TextEmbedding

from app.config import EMBED_MODEL, MODEL_CACHE_DIR

# BGE models retrieve better when queries (not documents) get this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 4  # small batches keep peak memory low (~90 MB less than 16)


def _normalize(vectors) -> list[list[float]]:
    arr = np.asarray(list(vectors), dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
    return arr.tolist()


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self.model = TextEmbedding(model_name, cache_dir=str(MODEL_CACHE_DIR))
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return _normalize(self.model.embed(texts, batch_size=BATCH_SIZE))

    def embed_query(self, query: str) -> list[float]:
        return _normalize(self.model.embed([self.query_prefix + query]))[0]
