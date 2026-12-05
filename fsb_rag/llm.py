"""OpenRouter chat client with a fallback model. Records which model answered."""
import time
from dataclasses import dataclass

import httpx

from .config import settings


class QuotaExceeded(Exception):
    """Provider rate limit or daily cap hit."""


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float


def _call(model: str, messages: list[dict], max_tokens: int, temperature: float) -> LLMResult:
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    t0 = time.perf_counter()
    r = httpx.post(
        settings.openrouter_url,
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
        timeout=120,
    )
    if r.status_code == 429:
        raise QuotaExceeded(r.text[:200])
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage") or {}
    return LLMResult(
        text=data["choices"][0]["message"]["content"] or "",
        model=data.get("model", model),
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        latency_s=time.perf_counter() - t0,
    )


def complete(messages: list[dict], max_tokens: int = 800, temperature: float = 0.0) -> LLMResult:
    """Try the answer model, then the fallback. Failed attempts also count against the free daily cap."""
    try:
        return _call(settings.answer_model, messages, max_tokens, temperature)
    except (QuotaExceeded, httpx.HTTPError):
        if not settings.fallback_model:
            raise
        return _call(settings.fallback_model, messages, max_tokens, temperature)
