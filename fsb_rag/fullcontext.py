"""Baseline for experiment 4: no retrieval, send the whole report to the same model."""
import re

from .answer import REFUSAL_HINT, REFUSAL_TOKEN, Answer, Source
from .ingest import load_pages
from .llm import complete

SYSTEM = f"""You answer questions about the FSB report below. Use only the report; never use outside knowledge.
Cite each claim with the PDF page in square brackets, like [p. 64], using the "=== PAGE N ===" markers.
Answer in one to four complete sentences, at most about 120 words.
If the report does not state the answer, reply with exactly "{REFUSAL_TOKEN}:" followed by one short sentence."""


def answer_full(question: str) -> Answer:
    pages = load_pages()
    report = "\n\n".join(f"=== PAGE {p.number} ===\n{p.text}" for p in pages)
    res = complete(
        [
            {"role": "system", "content": f"{SYSTEM}\n\nREPORT:\n{report}"},
            {"role": "user", "content": question},
        ]
    )
    text = res.text.strip()
    common = dict(model=res.model, input_tokens=res.input_tokens, latency_s=res.latency_s)
    if text.upper().startswith(REFUSAL_TOKEN):
        return Answer(text=text[len(REFUSAL_TOKEN) :].lstrip(": ").strip(), refused=True, **common)
    cited = sorted({int(n) for g in re.findall(r"\[p\.?\s*([\d,\s;p.]+)\]", text, re.I) for n in re.findall(r"\d+", g)})
    by_no = {p.number: p for p in pages}
    sources = [Source(page=n, label="", section="", text=by_no[n].text[:300]) for n in cited if n in by_no]
    if not sources and REFUSAL_HINT.search(text):
        return Answer(text=text, refused=True, **common)
    return Answer(text=text, sources=sources, uncited=not sources, **common)
