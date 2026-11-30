"""Optional reranker: a cross-encoder rescores (question, chunk) pairs.

Vector search is fast but approximate. A cross-encoder reads the question and
the chunk together, so it ranks relevance more accurately. It only runs on the
small candidate set the vector DB returns. Runs with fastembed (ONNX Runtime).
Turn it off with USE_RERANKER=false to save memory (~100 MB).
"""
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import MODEL_CACHE_DIR, RERANK_MODEL


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        # Older configs used the sentence-transformers name; fastembed has the same model under Xenova/.
        model_name = model_name.replace("cross-encoder/", "Xenova/")
        self.model = TextCrossEncoder(model_name, cache_dir=str(MODEL_CACHE_DIR))

    def rerank(self, query: str, hits: list[dict], top_n: int) -> list[dict]:
        if not hits:
            return []
        scores = self.model.rerank(query, [h["text"] for h in hits])
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)
        return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]
