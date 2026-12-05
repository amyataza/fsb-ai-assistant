"""Baseline for experiment 4: no retrieval, send the whole report to the same model."""
from .answer import Answer
from .ingest import load_pages
from .llm import complete

SYSTEM = (
    "Answer only from the report below. Cite page numbers as [p. N]. "
    "If the report does not contain the answer, say so."
)


def answer_full(question: str) -> Answer:
    report = "\n\n".join(f"[Page {p.number}]\n{p.text}" for p in load_pages())
    res = complete(
        [
            {"role": "system", "content": f"{SYSTEM}\n\n{report}"},
            {"role": "user", "content": question},
        ]
    )
    return Answer(text=res.text, model=res.model, input_tokens=res.input_tokens, latency_s=res.latency_s)
