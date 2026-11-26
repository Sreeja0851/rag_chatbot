"""LLM: generates an answer grounded in the retrieved chunks, using Ollama."""
import requests

from app.config import LLM_NUM_CTX, LLM_TEMPERATURE, OLLAMA_MODEL, OLLAMA_TIMEOUT, OLLAMA_URL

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


class OllamaLLM:
    def __init__(self, base_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, timeout: int = OLLAMA_TIMEOUT):
        self.base_url = base_url
        self.model = model
        self.timeout = timeout

    def generate(
        self, question: str, contexts: list[dict], analysis: bool = False, history: list[dict] | None = None
    ) -> str:
        """history: earlier [{"role", "content"}] messages of this chat, for follow-up questions."""
        user_msg = f"Context:\n{format_context(contexts)}\n\nQuestion: {question}\n\nAnswer (with citations):"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ANALYSIS_PROMPT if analysis else SYSTEM_PROMPT},
                *(history or []),
                {"role": "user", "content": user_msg},
            ],
            "stream": False,
            "options": {"temperature": LLM_TEMPERATURE, "num_ctx": LLM_NUM_CTX},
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
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            names = {m["name"] for m in resp.json().get("models", [])}
            model_ok = self.model in names or f"{self.model}:latest" in names
            return {"reachable": True, "model": self.model, "model_available": model_ok}
        except requests.RequestException as e:
            return {"reachable": False, "model": self.model, "model_available": False, "error": str(e)}
