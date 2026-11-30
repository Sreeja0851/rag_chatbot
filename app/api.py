"""REST API (FastAPI). Interactive docs at /docs.

Everything is organised by chat: create a chat, upload files into it, ask questions in it.
A question only searches the files of its own chat.
"""
import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import chat_store, config
from app.llm import LLMError, get_llm
from app.rag_pipeline import ChatNotFound, get_pipeline

router = APIRouter(prefix="/api", tags=["Document QA"])


class NewChat(BaseModel):
    title: str = chat_store.DEFAULT_TITLE


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What are the key findings?"])


class Citation(BaseModel):
    n: int
    source: str
    page: int | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]  # only the passages actually cited in the answer
    mode: str  # "top_k" (best-matching chunks) or "full_document" (summary / review / compare questions)


def save_upload(filename: str, fileobj, dest_dir: Path) -> Path:
    """Save an uploaded file into a chat's upload folder under its (sanitized) original name."""
    name = Path(filename or "").name
    if not name:
        raise ValueError("Missing filename.")
    if Path(name).suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {name}")
    dest = dest_dir / name
    with open(dest, "wb") as out:
        shutil.copyfileobj(fileobj, out)
    return dest


def _require_chat(chat_id: str) -> dict:
    chat = chat_store.get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail=f"Chat '{chat_id}' not found.")
    return chat


# Plain `def` endpoints run in FastAPI's threadpool, so slow model calls don't block the server.
@router.post("/chats")
def create_chat(body: NewChat | None = None):
    """Start a new chat. Returns its id."""
    return chat_store.create_chat((body or NewChat()).title)


@router.get("/chats")
def list_chats():
    """All chats, most recently used first."""
    return {"chats": chat_store.list_chats()}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str):
    """A chat with its files and full message history."""
    chat = _require_chat(chat_id)
    return {**chat, "documents": get_pipeline().documents(chat_id), "messages": chat_store.get_messages(chat_id)}


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: str):
    """Delete a chat, its history and its files."""
    _require_chat(chat_id)
    get_pipeline().delete_chat(chat_id)
    return {"deleted": chat_id}


@router.post("/chats/{chat_id}/upload")
def upload(chat_id: str, files: list[UploadFile] = File(...)):
    """Upload and index one or more files (PDF, DOCX, TXT, MD) into this chat."""
    _require_chat(chat_id)
    pipeline = get_pipeline()
    results, errors = [], []
    for f in files:
        try:
            path = save_upload(f.filename, f.file, pipeline.upload_dir(chat_id))
            results.append(pipeline.ingest(chat_id, path))
        except Exception as e:
            errors.append({"file": f.filename, "error": str(e)})
    if not results and errors:
        raise HTTPException(status_code=400, detail=errors)
    return {"indexed": results, "errors": errors}


@router.get("/chats/{chat_id}/documents")
def list_documents(chat_id: str):
    """Files in this chat: chunk counts, plus details with how long each took to index."""
    _require_chat(chat_id)
    return {"documents": get_pipeline().documents(chat_id), "details": get_pipeline().document_details(chat_id)}


@router.delete("/chats/{chat_id}/documents/{name}")
def delete_document(chat_id: str, name: str):
    """Remove one file from this chat."""
    _require_chat(chat_id)
    if not get_pipeline().delete_document(chat_id, name):
        raise HTTPException(status_code=404, detail=f"'{name}' is not in this chat.")
    return {"deleted": name}


@router.post("/chats/{chat_id}/ask", response_model=AskResponse)
def ask(chat_id: str, req: AskRequest):
    """Ask a question about this chat's files. Follow-up questions use the chat history."""
    _require_chat(chat_id)
    try:
        return get_pipeline().ask(chat_id, req.question)
    except ChatNotFound:
        raise HTTPException(status_code=404, detail=f"Chat '{chat_id}' not found.")
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/health")
def health():
    """Liveness check plus LLM status (Ollama or Groq). Does not load the ML models."""
    return {"status": "ok", "llm": get_llm().health()}
