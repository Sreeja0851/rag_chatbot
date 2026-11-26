"""Embedding model: turns text into normalized vectors for semantic search."""
from sentence_transformers import SentenceTransformer

from app.config import EMBED_MODEL

# BGE models retrieve better when queries (not documents) get this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self.model.encode(self.query_prefix + query, normalize_embeddings=True, show_progress_bar=False)
        return vector.tolist()
