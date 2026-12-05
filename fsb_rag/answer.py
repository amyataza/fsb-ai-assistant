"""YOUR CODE: prompt, citations and refusal rule.

Contract used by the API and the eval runner: `answer(question)` returns an
Answer. `sources` must list the chunks actually shown to the model, each with
the page, so the UI can cite them. Out-of-scope questions must be declined
(for example "What fine applies for ignoring a sound practice?" -> the report
sets none), not invented.
"""
from dataclasses import dataclass, field

from .llm import LLMResult, complete  # noqa: F401  (use these)
from .retrieval import Hit, search  # noqa: F401  (use these)


@dataclass
class Source:
    page: int
    section: str
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    latency_s: float = 0.0
    refused: bool = False


def answer(question: str, mode: str = "dense", k: int = 5) -> Answer:
    raise NotImplementedError("write the prompt, citation format and refusal rule here")
