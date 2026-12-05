"""YOUR CODE: chunking rules.

Each chunk must carry the page it came from and, ideally, the section heading,
so answers can cite them. Decide: size, overlap, whether to split on headings
(the report has 12 sound practices), and how to handle tables and footnotes.
Record the choices in the README, since they affect every metric.
"""
from dataclasses import dataclass

from .ingest import Page


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    page: int
    section: str = ""


def chunk(pages: list[Page]) -> list[Chunk]:
    # Placeholder so the pipeline runs end to end: one chunk per page.
    # Replace with your own rules and measure the difference.
    return [Chunk(id=i, text=p.text, page=p.number) for i, p in enumerate(pages) if p.text]
