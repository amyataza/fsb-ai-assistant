"""PDF parsing, page by page, so every chunk can carry a page number for citations."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .config import settings


@dataclass(frozen=True)
class Page:
    number: int  # 1-based physical page of the PDF (matches the viewer's page counter)
    text: str


def load_pages(pdf_path: Path | None = None) -> list[Page]:
    path = pdf_path or settings.pdf_path
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python scripts/fetch_pdf.py`")
    reader = PdfReader(str(path))
    return [Page(number=i, text=(p.extract_text() or "").strip()) for i, p in enumerate(reader.pages, start=1)]


if __name__ == "__main__":
    pages = load_pages()
    print(f"{len(pages)} pages, {sum(len(p.text) for p in pages)} characters")
    for p in pages[:2]:
        print(f"--- page {p.number} ---\n{p.text[:400]}\n")
