"""Document loader / parser: extract text from PDF, DOCX, TXT and MD files.

Each loader returns a list of "pages": {"text": str, "source": str, "page": int}.
`page` is the 1-based page number for PDFs, and 0 for formats without pages.
"""
from pathlib import Path

from app.config import SUPPORTED_EXTENSIONS


def _load_pdf(path: Path) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [
        {"text": page.extract_text() or "", "source": path.name, "page": i}
        for i, page in enumerate(reader.pages, start=1)
    ]


def _load_docx(path: Path) -> list[dict]:
    import docx

    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # Tables are not part of doc.paragraphs, so pull them in row by row.
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return [{"text": "\n\n".join(parts), "source": path.name, "page": 0}]


def _load_text(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": text, "source": path.name, "page": 0}]


def load_document(path: str | Path) -> list[dict]:
    """Load a file and return its non-empty pages."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        pages = _load_pdf(path)
    elif ext == ".docx":
        pages = _load_docx(path)
    else:
        pages = _load_text(path)

    return [p for p in pages if p["text"].strip()]
