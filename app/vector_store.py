"""Vector database, cosine similarity. Every chat's chunks are kept apart.

  - QDRANT_URL set -> Qdrant (e.g. free Qdrant Cloud cluster). One shared collection;
                      each chunk is tagged with its chat, and every query filters on it.
                      Use this on hosts with a temporary disk (Render free tier).
  - otherwise      -> local persistent ChromaDB in data/chroma, one collection per chat.

Both classes have the same methods; use open_store(name) to get the configured one.
"""
import threading
import uuid
from collections import Counter

from app import config

BATCH_SIZE = 1000  # Chroma limits how many items one call can add

_client = None


def get_client():
    """One shared Chroma client per process."""
    global _client
    if _client is None:
        import chromadb
        from chromadb.config import Settings

        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    return _client


class ChromaStore:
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


# ---------------------------------------------------------------- Qdrant
_qdrant = None
_qdrant_lock = threading.Lock()
_qdrant_ready = False  # collection + payload indexes exist


def get_qdrant():
    """One shared Qdrant client per process."""
    global _qdrant
    if _qdrant is None:
        from qdrant_client import QdrantClient

        _qdrant = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=30)
    return _qdrant


class QdrantStore:
    """One chat's chunks inside the shared Qdrant collection (tenant = the chat)."""

    SCROLL_PAGE = 256

    def __init__(self, collection_name: str):
        self.client = get_qdrant()
        self.tenant = collection_name  # e.g. "chat_<id>"
        self.collection = config.QDRANT_COLLECTION

    # ----- helpers
    def _filter(self, source: str | None = None):
        from qdrant_client import models

        must = [models.FieldCondition(key="tenant", match=models.MatchValue(value=self.tenant))]
        if source is not None:
            must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
        return models.Filter(must=must)

    def _exists(self) -> bool:
        return _qdrant_ready or self.client.collection_exists(self.collection)

    def _ensure_collection(self, dim: int) -> None:
        """Create the shared collection and the payload indexes the filters need (once)."""
        global _qdrant_ready
        if _qdrant_ready:
            return
        from qdrant_client import models

        with _qdrant_lock:
            if _qdrant_ready:
                return
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                )
            for field in ("tenant", "source"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)
            _qdrant_ready = True

    def _point_id(self, chunk_id: str) -> str:
        # Qdrant ids must be UUIDs/ints; the same chunk in two chats must not collide.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.tenant}/{chunk_id}"))

    def _scroll(self, source: str | None = None, with_text: bool = True):
        if not self._exists():
            return
        fields = ["text", "source", "page", "chunk_index"] if with_text else ["source"]
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, scroll_filter=self._filter(source), limit=self.SCROLL_PAGE,
                offset=offset, with_payload=fields, with_vectors=False,
            )
            yield from points
            if offset is None:
                break

    # ----- same methods as ChromaStore
    def add(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        from qdrant_client import models

        self._ensure_collection(len(embeddings[0]))
        points = [
            models.PointStruct(
                id=self._point_id(c["id"]),
                vector=list(map(float, e)),
                payload={"tenant": self.tenant, "text": c["text"], "source": c["source"],
                         "page": c["page"], "chunk_index": c["chunk_index"]},
            )
            for c, e in zip(chunks, embeddings)
        ]
        for start in range(0, len(points), BATCH_SIZE // 4):
            self.client.upsert(self.collection, points=points[start : start + BATCH_SIZE // 4], wait=True)

    def search(self, query_embedding: list[float], k: int) -> list[dict]:
        if not self._exists():
            return []
        res = self.client.query_points(
            self.collection, query=list(map(float, query_embedding)), query_filter=self._filter(),
            limit=k, with_payload=True,
        )
        return [
            {"text": p.payload["text"], "source": p.payload["source"], "page": p.payload["page"],
             "chunk_index": p.payload["chunk_index"], "score": p.score}
            for p in res.points
        ]

    def get_source_chunks(self, source: str) -> list[dict]:
        chunks = [
            {"text": p.payload["text"], "source": p.payload["source"], "page": p.payload["page"],
             "chunk_index": p.payload["chunk_index"], "score": None}
            for p in self._scroll(source)
        ]
        return sorted(chunks, key=lambda c: c["chunk_index"])

    def list_sources(self) -> dict[str, int]:
        return dict(sorted(Counter(p.payload["source"] for p in self._scroll(with_text=False)).items()))

    def _delete(self, source: str | None = None) -> None:
        if not self._exists():
            return
        from qdrant_client import models

        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._filter(source)), wait=True)

    def delete_source(self, source: str) -> None:
        self._delete(source)

    def count(self) -> int:
        if not self._exists():
            return 0
        return self.client.count(self.collection, count_filter=self._filter(), exact=True).count

    def drop(self) -> None:
        """Delete all of this chat's chunks (used when a chat is deleted)."""
        self._delete()


VectorStore = ChromaStore | QdrantStore


def open_store(name: str) -> VectorStore:
    """The vector store chosen by the settings: Qdrant if QDRANT_URL is set, else local Chroma."""
    return QdrantStore(name) if config.QDRANT_URL else ChromaStore(name)
