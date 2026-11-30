# 📄 Document QA Bot (RAG)

Ask questions about your PDFs, Word docs and text files. Answers are grounded in your documents and cite their sources (file + page).

## Chats (like Claude / Gemini)
- Every **chat has its own files**. A question only searches the files in *that* chat, so unrelated documents never mix.
- To ask about several files together (e.g. compare two resumes), add them all to the **same chat**.
- For something unrelated, click **➕ New chat**.
- Chats, files and message history are saved (`data/chats.db`, `data/chroma`, `data/uploads/<chat_id>/`) and survive restarts.
- Follow-up questions work ("Where did he intern?" → "What did he build there?").
- Each browser only lists its own chats, so visitors of a public URL don't see each other's chats (this is not real login security).

## How it works

```
upload ──► document_loader ──► chunker ──► embedder ──► vector_store (Chroma)
                                                              │
question ──► embedder ──► vector_store.search (top 20) ──► reranker (top 5) ──► llm (Ollama or Groq) ──► citations check ──► answer + [n]
```

**Two kinds of question:**
- *Specific* ("what's the phone number?"): only the 5 best-matching chunks are sent, and the bot answers strictly from them or says it couldn't find the answer.
- *Broad / compare* ("summarize", "is this resume good?", "strengths", "compare both", "which candidate…"): the **full text of every file in the chat** is sent (sharing `MAX_CONTEXT_CHARS`), grouped per file, and the bot gives an assessment with citations. The Sources label shows "read the full file(s)" when this happens.

| File | Role |
|---|---|
| `app/document_loader.py` | Extracts text from PDF (`pypdf`), DOCX (`python-docx`), TXT/MD |
| `app/chunker.py` | Recursive splitter (~800 chars, 150 overlap), keeps page numbers |
| `app/embedder.py` | `BAAI/bge-small-en-v1.5` sentence embeddings, run with fastembed (ONNX, no PyTorch) |
| `app/vector_store.py` | Vectors: local ChromaDB in `data/chroma` (one collection per chat), or Qdrant Cloud if `QDRANT_URL` is set |
| `app/reranker.py` | Cross-encoder `ms-marco-MiniLM-L-6-v2` via fastembed (optional, `USE_RERANKER`) |
| `app/llm.py` | LLM with a strict "answer only from context + cite" prompt: local Ollama or hosted Groq (`LLM_PROVIDER`) |
| `app/citations.py` | Checks every `[n]` in the answer against the passages and fixes wrong source numbers |
| `app/chat_store.py` | Chats + message history: SQLite in `data/chats.db`, or Postgres if `DATABASE_URL` is set |
| `app/rag_pipeline.py` | Wires everything together, per chat (`ingest`, `ask`, `delete_chat`) |
| `app/api.py` | REST API |
| `app/ui.py` | Gradio web UI |
| `app/main.py` | FastAPI app with the UI mounted, so everything runs on **one port** |
| `cli.py` | Command-line interface |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b          # or any model; set OLLAMA_MODEL to match
python -m app.main              # http://localhost:7860
```

- UI: http://localhost:7860
- API docs (Swagger): http://localhost:7860/docs

Change the port with `PORT=9000 python -m app.main`. All settings are in `.env.example`.

## Choosing the LLM: Ollama (local) or Groq (cloud)

Set `LLM_PROVIDER` in `.env`:

| | `LLM_PROVIDER=ollama` (default) | `LLM_PROVIDER=groq` |
|---|---|---|
| Runs | on your machine | on Groq's servers (free tier) |
| Needs | Ollama + a pulled model (~2 GB, ~4 GB RAM) | a free API key, internet |
| Speed / quality | slow on CPU, 3B model | fast, 27B model |
| Privacy | documents never leave the machine | question + relevant document text are sent to Groq |
| Good for | local use, private files | deploying to a small cloud server |

**Using Groq:**
1. Sign up at https://console.groq.com and create a key under **API Keys** (no credit card).
2. Copy `.env.example` to `.env` and set:
   ```
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_...
   GROQ_MODEL=qwen/qwen3.8-27b
   ```
3. Restart the app and open http://localhost:7860/api/health. `"model_available": true` means it's working; if the model isn't available, the response lists the models your key can use.

The free tier is rate-limited (roughly tens of requests per minute and about a thousand per day, per model). The app waits and retries briefly when the limit is hit, then shows "rate limit reached". Never commit `.env`; it's in `.gitignore`.

## Run with Docker

```bash
docker compose --profile ollama up --build                      # local Ollama
LLM_PROVIDER=groq GROQ_API_KEY=gsk_... docker compose up --build    # Groq: no Ollama containers
```

(You can put `COMPOSE_PROFILES`, `LLM_PROVIDER` and `GROQ_API_KEY` in `.env` instead.) With the `ollama` profile, Compose starts Ollama, pulls the model once (`OLLAMA_MODEL`, default `qwen2.5:3b`) and serves the app at http://localhost:7860. Uploaded files and the index persist in `./data`.
For an NVIDIA GPU, uncomment the `deploy:` block in `docker-compose.yml`. A bigger model works too: `OLLAMA_MODEL=llama3.1:8b docker compose --profile ollama up`.

## Deploying to a host with a temporary disk (e.g. Render free tier)

By default chats, messages and indexed documents are saved in `data/`. Many free hosts wipe the disk whenever the app restarts or sleeps, which deletes every chat. To keep them, store them in free hosted databases instead. Set these environment variables on the host:

| Variable | What it stores | Free option |
|---|---|---|
| `DATABASE_URL` | chats + messages | [Neon](https://neon.tech) Postgres: copy the connection string (`postgresql://...?sslmode=require`) |
| `QDRANT_URL`, `QDRANT_API_KEY` | document chunks + vectors | [Qdrant Cloud](https://cloud.qdrant.io) free cluster: copy the cluster URL and an API key |

**Memory (512 MB free tiers):** the models run on ONNX Runtime, not PyTorch. Measured peak RAM is about 425 MB with the reranker off and about 565 MB with it on, so on a 512 MB instance also set:

```
USE_RERANKER=false
MALLOC_ARENA_MAX=2
```

Optional, on Render without Docker: use `pip install -r requirements.txt && python -c "from app.embedder import Embedder; Embedder()"` as the build command, so the embedding model (~70 MB) is downloaded at build time instead of on the first upload after every restart.

Tables and the Qdrant collection are created automatically on first use. Leave the variables empty locally to keep using SQLite + Chroma in `data/`. Existing local chats are not copied to the cloud databases.

## Public URL

Because the UI and API share a single port, any of these expose the whole app:

- **Cloudflare tunnel** (no account needed): `cloudflared tunnel --url http://localhost:7860`
- **ngrok**: `ngrok http 7860`
- **Cloud host / VPS**: run the Docker image and put it behind a reverse proxy (nginx/Caddy) with HTTPS
- **Gradio share link** (UI only, 72h): `python -m app.main --share`

⚠️ There is no authentication. Anyone with the URL can upload and query documents.

## API

All endpoints are per chat. Interactive docs: http://localhost:7860/docs

```bash
# Create a chat -> {"id": "b7ffe7c8a43b", ...}
curl -X POST http://localhost:7860/api/chats -H "Content-Type: application/json" -d '{"title": "Resume review"}'

# Add files to it
curl -F "files=@resume.pdf" -F "files=@other.docx" http://localhost:7860/api/chats/<chat_id>/upload

# Ask (searches only this chat's files)
curl -X POST http://localhost:7860/api/chats/<chat_id>/ask -H "Content-Type: application/json" \
     -d '{"question": "Is this resume good?"}'

curl http://localhost:7860/api/chats                                  # list chats
curl http://localhost:7860/api/chats/<chat_id>                        # files + history
curl -X DELETE http://localhost:7860/api/chats/<chat_id>/documents/resume.pdf
curl -X DELETE http://localhost:7860/api/chats/<chat_id>              # delete chat
curl http://localhost:7860/api/health
```

`/ask` response:
```json
{
  "answer": "The candidate interned at Flipkart [2].",
  "citations": [{"n": 2, "source": "resume.pdf", "page": 1, "snippet": "..."}],
  "mode": "top_k"
}
```

## CLI

```bash
python cli.py new "Resume review"          # prints chat id
python cli.py ingest <chat_id> resume.pdf
python cli.py ask <chat_id> "Is this resume good?"
python cli.py chats
python cli.py delete <chat_id>
```

## Notes
- Scanned PDFs (images only) have no extractable text and need OCR first.
- Re-uploading a file with the same name into the same chat replaces it.
- If you change `EMBED_MODEL`, delete the `data/` folder and re-upload.
- Files indexed before chats existed (old global index) are not shown; upload them into a chat again.
