"""Optional reranker: a cross-encoder rescores (question, chunk) pairs.

Vector search is fast but approximate. A cross-encoder reads the question and
the chunk together, so it ranks relevance more accurately. It only runs on the
small candidate set the vector DB returns.
"""
from sentence_transformers import CrossEncoder

from app.config import RERANK_MODEL


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, hits: list[dict], top_n: int) -> list[dict]:
        if not hits:
            return []
        scores = self.model.predict([(query, h["text"]) for h in hits], show_progress_bar=False)
        for hit, score in zip(hits, scores):
            hit["rerank_score"] = float(score)
        return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_n]
