"""Text chunking: recursive character splitter with overlap.

Splits on paragraph, then line, then sentence, then word boundaries, so chunks
break at natural places where possible. Page numbers are kept for citations.
"""
import hashlib
import re

from app.config import CHUNK_OVERLAP, CHUNK_SIZE

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_units(text: str, size: int, seps: list[str]) -> list[str]:
    """Break text into pieces no longer than `size`, keeping separators attached."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep in text:
            parts = text.split(sep)
            units = []
            for j, part in enumerate(parts):
                piece = part + (sep if j < len(parts) - 1 else "")
                if len(piece) > size:
                    units.extend(_split_units(piece, size, seps[i + 1 :]))
                elif piece:
                    units.append(piece)
            return units
    # No separator left: hard cut.
    return [text[i : i + size] for i in range(0, len(text), size)]


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Merge small units into chunks of about `size` chars with `overlap` chars of overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    units = _split_units(text, size, SEPARATORS)

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for unit in units:
        if current and cur_len + len(unit) > size:
            chunks.append("".join(current).strip())
            # Keep a tail of the previous chunk as overlap.
            while current and (cur_len > overlap or cur_len + len(unit) > size):
                cur_len -= len(current.pop(0))
        current.append(unit)
        cur_len += len(unit)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_documents(pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Turn loaded pages into chunks: {"id", "text", "source", "page", "chunk_index"}."""
    chunks = []
    for page in pages:
        for text in split_text(page["text"], size, overlap):
            idx = len(chunks)
            uid = hashlib.md5(f"{page['source']}|{idx}".encode()).hexdigest()
            chunks.append(
                {"id": uid, "text": text, "source": page["source"], "page": page["page"], "chunk_index": idx}
            )
    return chunks
