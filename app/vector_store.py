"""Vector database: persistent ChromaDB, one collection per chat, cosine similarity."""
from collections import Counter

import chromadb
from chromadb.config import Settings

from app.config import CHROMA_DIR

BATCH_SIZE = 1000  # Chroma limits how many items one call can add

_client = None


def get_client():
    """One shared Chroma client per process."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    return _client


class VectorStore:
    def __init__(self, collection_name: str):
        self.client = get_client()
        self.collection_name = collection_name
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(self.collection_name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=embeddings[start : start + BATCH_SIZE],
                metadatas=[
                    {"source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"]} for c in batch
                ],
            )

    def search(self, query_embedding: list[float], k: int) -> list[dict]:
        count = self.collection.count()
        if count == 0:
            return []
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(
                {
                    "text": text,
                    "source": meta["source"],
                    "page": meta["page"],
                    "chunk_index": meta["chunk_index"],
                    "score": 1.0 - dist,  # cosine similarity
                }
            )
        return hits

    def get_source_chunks(self, source: str) -> list[dict]:
        """All chunks of one document, in their original order."""
        res = self.collection.get(where={"source": source}, include=["documents", "metadatas"])
        chunks = [
            {"text": t, "source": m["source"], "page": m["page"], "chunk_index": m["chunk_index"], "score": None}
            for t, m in zip(res["documents"], res["metadatas"])
        ]
        return sorted(chunks, key=lambda c: c["chunk_index"])

    def list_sources(self) -> dict[str, int]:
        """Return {source filename: number of chunks}."""
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return dict(sorted(Counter(m["source"] for m in metas).items()))

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def count(self) -> int:
        return self.collection.count()

    def drop(self) -> None:
        """Delete the whole collection (used when a chat is deleted)."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
