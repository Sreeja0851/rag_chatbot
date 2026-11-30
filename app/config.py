"""Central settings, all overridable with environment variables (or a .env file)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# Server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7860"))

# Storage
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
CHATS_DB = DATA_DIR / "chats.db"  # chat list + message history


# Chats + messages: Postgres if set (e.g. free Neon / Supabase), else the SQLite file above.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

# Document vectors: Qdrant if set (e.g. free Qdrant Cloud cluster), else local Chroma in CHROMA_DIR.
QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "docqa_chunks")

# Key for the encrypted chat list saved in each browser. Optional: if unset, one is
# generated once and kept in the database, so it survives restarts.
BROWSER_SECRET = os.getenv("BROWSER_SECRET", "").strip()

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# Where the ONNX model files are downloaded (once).
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", str(DATA_DIR / "models")))
USE_RERANKER = _bool("USE_RERANKER", True)

# Retrieval
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "20"))  # candidates pulled from the vector DB
TOP_K = int(os.getenv("TOP_K", "5"))  # chunks sent to the LLM (after reranking)
# For broad questions (summary / review / "is it good?") the whole document is sent, up to this many characters.
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "12000"))

# LLM: "ollama" (local, default) or "groq" (hosted API, free tier; needs GROQ_API_KEY)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))  # longest answer the model may write

# Groq (OpenAI-compatible API)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "60"))

# Ollama
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
