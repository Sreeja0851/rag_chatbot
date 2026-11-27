"""LLM: generates an answer grounded in the retrieved chunks.

Two interchangeable backends, picked with LLM_PROVIDER:
  - "ollama": local model via Ollama (default, no internet needed)
  - "groq":   hosted model via Groq's OpenAI-compatible API (free tier, needs GROQ_API_KEY)
"""
import re
import time

import requests

from app import config

NOT_FOUND = "I couldn't find the answer in the provided documents."

SYSTEM_PROMPT = f"""You are a helpful, precise assistant that answers questions about the user's documents.
You are given numbered passages from the documents.

How to answer:
- Factual questions (who, what, when, how much, contact details...): answer only with facts from the
  passages. The wording may differ from the question; that still counts.
- Analysis questions (summarize, is it good, strengths, weaknesses, feedback, how to improve...):
  give a thoughtful, honest assessment of the document's content. You may use your general
  expertise to judge it, but every statement about what the document contains must come from the passages.
- Put the passage number in square brackets at the end of each sentence that uses it, e.g. "<fact> [2]."
- Do not talk about the passages themselves (never write things like "[1] and [3] provide..."). Just answer naturally.
- Never invent facts. If the passages contain nothing relevant to the question, reply exactly: "{NOT_FOUND}"
- Passages are grouped under a "=== File: name ===" header. Facts in one file are about that file only:
  never move a fact from one file to another. When several files are involved, name the file for each point.
- Use short paragraphs or bullet points where it helps readability."""


# Used for broad questions (summary, review, "is it good?"). The full document is provided,
# and the model is expected to analyse it rather than look up a single fact, so there is no "not found" option.
ANALYSIS_PROMPT = """You are an expert reviewer helping the user understand and evaluate their document.
You are given the full text of the user's file(s) as numbered passages.

How to answer:
- Answer the user's question directly with an honest, specific, useful assessment.
- For evaluations (e.g. "is this resume good?"): give an overall verdict, then strengths, then weaknesses
  or concrete improvements. Use your general expertise to judge quality.
- Base every statement about what the document contains on the passages, and put the passage number
  in square brackets at the end of that sentence, e.g. "<fact> [3]."
- Do not invent details that are not in the document. Do not talk about the passages themselves.
- Passages are grouped under a "=== File: name ===" header. Facts in one file are about that file only:
  never move a fact from one file to another. When several files are involved, name the file for each point.
- Be concise (under about 300 words unless the user asks for more). Use short paragraphs or bullet points."""


class LLMError(RuntimeError):
    pass


def format_context(contexts: list[dict]) -> str:
    """Numbered passages, grouped under a header per file so the model never mixes files up."""
    blocks, current = [], None
    for i, c in enumerate(contexts, start=1):
        if c["source"] != current:
            current = c["source"]
            blocks.append(f"=== File: {current} ===")
        page = f" (page {c['page']})" if c["page"] else ""
        blocks.append(f"[{i}]{page} {c['text']}")
    return "\n\n".join(blocks)


def build_messages(
    question: str, contexts: list[dict], analysis: bool = False, history: list[dict] | None = None
) -> list[dict]:
    """Chat messages: system prompt, earlier turns of this chat (for follow-ups), then context + question."""
    user_msg = f"Context:\n{format_context(contexts)}\n\nQuestion: {question}\n\nAnswer (with citations):"
    return [
        {"role": "system", "content": ANALYSIS_PROMPT if analysis else SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": user_msg},
    ]


class OllamaLLM:
    """Local model through Ollama's /api/chat."""

    provider = "ollama"

    def __init__(self, base_url: str = config.OLLAMA_URL, model: str = config.OLLAMA_MODEL, timeout: int = config.OLLAMA_TIMEOUT):
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    def generate(
        self, question: str, contexts: list[dict], analysis: bool = False, history: list[dict] | None = None
    ) -> str:
        """history: earlier [{"role", "content"}] messages of this chat, for follow-up questions."""
        payload = {
            "model": self.model,
            "messages": build_messages(question, contexts, analysis, history),
            "stream": False,
            "options": {"temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX},
        }
        try:
            resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"Could not reach Ollama at {self.base_url}: {e}") from e
        if resp.status_code != 200:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        return resp.json()["message"]["content"].strip()

    def health(self) -> dict:
        """Check that Ollama is reachable and the model has been pulled."""
        info = {"provider": self.provider, "model": self.model}
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            names = {m["name"] for m in resp.json().get("models", [])}
            model_ok = self.model in names or f"{self.model}:latest" in names
            return {**info, "reachable": True, "model_available": model_ok}
        except requests.RequestException as e:
            return {**info, "reachable": False, "model_available": False, "error": str(e)}


class GroqLLM:
    """Hosted model through Groq's OpenAI-compatible /chat/completions."""

    provider = "groq"
    MAX_RETRIES = 2  # extra attempts when the free-tier rate limit is hit

    def __init__(self, api_key: str = config.GROQ_API_KEY, model: str = config.GROQ_MODEL,
                 base_url: str = config.GROQ_URL, timeout: int = config.GROQ_TIMEOUT):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    def _headers(self) -> dict:
        if not self.api_key:
            raise LLMError("GROQ_API_KEY is not set. Create a key at https://console.groq.com/keys and put it in .env.")
        return {"Authorization": f"Bearer {self.api_key}"}

    def generate(
        self, question: str, contexts: list[dict], analysis: bool = False, history: list[dict] | None = None
    ) -> str:
        payload = {
            "model": self.model,
            "messages": build_messages(question, contexts, analysis, history),
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": config.LLM_MAX_TOKENS,
        }
        headers = self._headers()
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                raise LLMError(f"Could not reach Groq: {e}") from e
            if resp.status_code == 429 and attempt < self.MAX_RETRIES:
                # Free-tier rate limit: wait as long as Groq asks (capped), then retry.
                wait = min(float(resp.headers.get("retry-after", 5) or 5), 20)
                time.sleep(wait)
                continue
            break
        if resp.status_code == 429:
            raise LLMError("Groq free-tier rate limit reached. Wait a minute and try again.")
        if resp.status_code in (401, 403):
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env.")
        if resp.status_code == 404 or "model_not_found" in resp.text:
            raise LLMError(f"Groq model '{self.model}' is not available. See /api/health for the models your key can use.")
        if resp.status_code != 200:
            raise LLMError(f"Groq error {resp.status_code}: {resp.text[:300]}")
        content = resp.json()["choices"][0]["message"]["content"] or ""
        # Reasoning models may include their thinking; keep only the final answer.
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    def health(self) -> dict:
        """Check the API key works and the chosen model exists."""
        info = {"provider": self.provider, "model": self.model}
        if not self.api_key:
            return {**info, "reachable": False, "model_available": False, "error": "GROQ_API_KEY is not set"}
        try:
            resp = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=10)
            resp.raise_for_status()
            names = sorted(m["id"] for m in resp.json().get("data", []))
            ok = self.model in names
            return {**info, "reachable": True, "model_available": ok, **({} if ok else {"available_models": names})}
        except requests.RequestException as e:
            return {**info, "reachable": False, "model_available": False, "error": str(e)}


def get_llm():
    """The LLM backend chosen by LLM_PROVIDER."""
    if config.LLM_PROVIDER == "groq":
        return GroqLLM()
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM()
    raise ValueError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' (use 'ollama' or 'groq').")
