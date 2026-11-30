"""RAG pipeline: wires loader -> chunker -> embedder -> vector DB -> reranker -> LLM.

Everything is scoped to a chat: each chat has its own vector collection, so a
question only ever searches the files uploaded to that chat.
"""
import re
import shutil
import threading
import time
from pathlib import Path

from app import chat_store, config
from app.chunker import chunk_documents
from app.citations import CITE_RE, cited_numbers, fix_citations
from app.document_loader import load_document
from app.embedder import Embedder
from app.llm import NOT_FOUND, get_llm
from app.reranker import Reranker
from app.vector_store import VectorStore, open_store

HISTORY_TURNS = 3  # previous question/answer pairs sent to the LLM for follow-up questions
NO_FILES = "This chat has no files yet. Upload a file to start asking questions."

# Questions about the files as a whole (or comparing them) need the full text, not just the 5 best chunks.
BROAD_RE = re.compile(
    r"\b(summar\w*|overview|overall|review\w*|evaluat\w*|assess\w*|feedback|strength\w*|weakness\w*|pros|cons|"
    r"rate|rating|opinion|good|bad|quality|whole|entire|tl;?dr|key points|main points|"
    r"compar\w*|differen\w*|similar\w*|both|between|versus|vs|"
    r"which (?:one|file|document|candidate|person|of)|who (?:has|is|knows) (?:more|better|the most))\b"
    r"|\bhow (?:can|could|should|do|to|would)\b.*\bimprov\w*",
    re.IGNORECASE,
)
# Words that usually mean "continuing the previous question".
FOLLOWUP_RE = re.compile(
    r"\b(he|she|they|him|her|his|hers|them|their|it|its|this|that|these|those|there|same|above|more|else)\b",
    re.IGNORECASE,
)


def timing(upload_seconds: float | None, index_seconds: float | None, processing_seconds: float | None = None) -> dict:
    """All times for one file, in seconds (None = unknown).

    upload:     browser -> server (measured in the web UI)
    index:      reading, chunking, embedding and storing the file
    processing: all server work for the file (indexing + saving + refreshing the page); web UI only
    total:      upload + processing (or + index when processing is unknown)
    """
    server = processing_seconds if processing_seconds is not None else index_seconds
    known = [t for t in (upload_seconds, server) if t is not None]
    return {
        "upload_seconds": upload_seconds,
        "index_seconds": index_seconds,
        "processing_seconds": processing_seconds,
        "total_seconds": round(sum(known), 2) if known else None,
    }


class ChatNotFound(KeyError):
    pass


def is_broad_question(question: str) -> bool:
    return bool(BROAD_RE.search(question))


class RAGPipeline:
    def __init__(self):
        # Models load on first use (first upload / question), so opening the page stays fast.
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None
        self.llm = get_llm()
        self._stores: dict[str, VectorStore] = {}
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            with self._model_lock:
                if self._embedder is None:
                    self._embedder = Embedder()
        return self._embedder

    @property
    def reranker(self) -> Reranker | None:
        if not config.USE_RERANKER:
            return None
        if self._reranker is None:
            with self._model_lock:
                if self._reranker is None:
                    self._reranker = Reranker()
        return self._reranker

    # ---------- per-chat resources ----------
    def store_for(self, chat_id: str) -> VectorStore:
        if not chat_id or chat_store.get_chat(chat_id) is None:
            raise ChatNotFound(chat_id)
        with self._lock:
            if chat_id not in self._stores:
                self._stores[chat_id] = open_store(f"chat_{chat_id}")
            return self._stores[chat_id]

    @staticmethod
    def upload_dir(chat_id: str) -> Path:
        path = config.UPLOAD_DIR / chat_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ---------- files ----------
    def ingest(self, chat_id: str, file_path: str | Path, upload_seconds: float | None = None) -> dict:
        """Index one file into a chat. A file with the same name in that chat is replaced.

        upload_seconds: how long the browser took to send the file (measured in the web UI), if known.
        """
        store = self.store_for(chat_id)
        file_path = Path(file_path)
        started = time.perf_counter()
        pages = load_document(file_path)
        chunks = chunk_documents(pages)
        if not chunks:
            raise ValueError(f"No extractable text found in '{file_path.name}' (is it a scanned PDF?).")
        embeddings = self.embedder.embed_documents([c["text"] for c in chunks])
        replaced = file_path.name in store.list_sources()
        store.delete_source(file_path.name)
        store.add(chunks, embeddings)
        index_seconds = round(time.perf_counter() - started, 2)
        upload_seconds = round(upload_seconds, 2) if upload_seconds is not None else None
        chat_store.set_file_times(chat_id, file_path.name, index_seconds, upload_seconds)
        chat_store.touch(chat_id)
        # Name an untitled chat after its first file.
        chat = chat_store.get_chat(chat_id)
        if chat and chat["title"] == chat_store.DEFAULT_TITLE:
            chat_store.rename_chat(chat_id, file_path.name)
        return {"source": file_path.name, "pages": len(pages), "chunks": len(chunks), "replaced": replaced,
                **timing(upload_seconds, index_seconds)}

    def documents(self, chat_id: str) -> dict[str, int]:
        return self.store_for(chat_id).list_sources()

    def document_details(self, chat_id: str) -> list[dict]:
        """[{name, chunks, upload_seconds, index_seconds, processing_seconds, total_seconds}] for this chat's files.
        Times are None when unknown (files indexed before timing existed; upload time for API uploads)."""
        times = chat_store.get_file_times(chat_id)
        details = []
        for name, chunks in self.documents(chat_id).items():
            t = times.get(name, {})
            details.append({"name": name, "chunks": chunks, **timing(t.get("upload"), t.get("index"), t.get("processing"))})
        return details

    def delete_document(self, chat_id: str, name: str) -> bool:
        store = self.store_for(chat_id)
        if name not in store.list_sources():
            return False
        store.delete_source(name)
        chat_store.delete_file_times(chat_id, name)
        (self.upload_dir(chat_id) / Path(name).name).unlink(missing_ok=True)
        # If the chat was named after this file, rename it after a remaining file.
        chat = chat_store.get_chat(chat_id)
        if chat and chat["title"] == name:
            remaining = list(store.list_sources())
            chat_store.rename_chat(chat_id, remaining[0] if remaining else chat_store.DEFAULT_TITLE)
        return True

    def delete_chat(self, chat_id: str) -> None:
        store = self.store_for(chat_id)
        store.drop()
        with self._lock:
            self._stores.pop(chat_id, None)
        shutil.rmtree(config.UPLOAD_DIR / chat_id, ignore_errors=True)
        chat_store.delete_chat(chat_id)

    # ---------- retrieval ----------
    @staticmethod
    def _whole_documents(store: VectorStore, sources: list[str]) -> list[dict]:
        """Full text of every file, in order, sharing the MAX_CONTEXT_CHARS budget evenly."""
        budget = config.MAX_CONTEXT_CHARS // max(len(sources), 1)
        passages = []
        for source in sources:
            total = 0
            for c in store.get_source_chunks(source):
                if total and total + len(c["text"]) > budget:
                    break
                passages.append(c)
                total += len(c["text"])
        return passages

    def retrieve(self, store: VectorStore, question: str, search_query: str) -> tuple[list[dict], str]:
        """Return (passages, mode). mode is "full_document" for broad/compare questions, else "top_k"."""
        sources = list(store.list_sources())
        if not sources:
            return [], "top_k"
        if is_broad_question(question):
            return self._whole_documents(store, sources), "full_document"
        hits = store.search(self.embedder.embed_query(search_query), config.RETRIEVE_K)
        hits = self.reranker.rerank(search_query, hits, config.TOP_K) if self.reranker else hits[: config.TOP_K]
        # Group passages by file (best file first) so the LLM sees each file's facts together.
        file_order = {}
        for h in hits:
            file_order.setdefault(h["source"], len(file_order))
        return sorted(hits, key=lambda h: file_order[h["source"]]), "top_k"

    # ---------- asking ----------
    def ask(self, chat_id: str, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        store = self.store_for(chat_id)
        past = chat_store.get_messages(chat_id)

        # For follow-ups ("what did he build there?") also search with the previous question.
        prev_questions = [m["content"] for m in past if m["role"] == "user"]
        search_query = question
        if prev_questions and FOLLOWUP_RE.search(question):
            search_query = f"{prev_questions[-1]}\n{question}"

        hits, mode = self.retrieve(store, question, search_query)
        if not hits:
            return {"answer": NO_FILES, "citations": [], "mode": mode}

        # Old answers' [n] numbers refer to old passages, so strip them from the history.
        history = [
            {"role": m["role"], "content": CITE_RE.sub("", m["content"])} for m in past[-2 * HISTORY_TURNS :]
        ]
        answer = self.llm.generate(question, hits, analysis=(mode == "full_document"), history=history)

        citations = []
        if NOT_FOUND in answer:
            answer = NOT_FOUND
        else:
            answer = fix_citations(answer, hits, self.embedder)
            for n in cited_numbers(answer):
                if 1 <= n <= len(hits):
                    h = hits[n - 1]
                    citations.append(
                        {"n": n, "source": h["source"], "page": h["page"] or None, "snippet": h["text"][:400]}
                    )

        chat_store.add_message(chat_id, "user", question)
        chat_store.add_message(chat_id, "assistant", answer, citations, mode)
        chat = chat_store.get_chat(chat_id)
        if chat and chat["title"] == chat_store.DEFAULT_TITLE:
            chat_store.rename_chat(chat_id, question[:40] + ("…" if len(question) > 40 else ""))
        return {"answer": answer, "citations": citations, "mode": mode}


_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    """Lazily build one shared pipeline per process (models load once)."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = RAGPipeline()
    return _pipeline
