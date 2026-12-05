"""OpenRouter chat client with a fallback model. Records which model answered."""
import time
from dataclasses import dataclass

import httpx

from .config import settings


class QuotaExceeded(Exception):
    """Provider rate limit or daily cap hit."""


class EmptyResponse(Exception):
    """The model returned no text (for example, it spent every token on hidden reasoning)."""


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float


def _post(model: str, messages: list[dict], max_tokens: int, temperature: float, reasoning: dict | None) -> httpx.Response:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if reasoning is not None:
        body["reasoning"] = reasoning
    return httpx.post(
        settings.openrouter_url,
        headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
        json=body,
        timeout=120,
    )


def _call(model: str, messages: list[dict], max_tokens: int, temperature: float) -> LLMResult:
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    t0 = time.perf_counter()
    # Answers are short and grounded in the passages, so hidden "thinking" only burns the token budget
    # (the free NVIDIA models spent all of max_tokens on it and returned nothing). Turn it off.
    r = _post(model, messages, max_tokens, temperature, {"enabled": False})
    if r.status_code == 400:  # a model that cannot disable reasoning: allow room to think, then answer
        r = _post(model, messages, max_tokens * 4, temperature, None)
    if r.status_code == 429:
        raise QuotaExceeded(r.text[:200])
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage") or {}
    text = (data["choices"][0]["message"].get("content") or "").strip()
    if not text:
        raise EmptyResponse(f"{model} returned no text")
    return LLMResult(
        text=text,
        model=data.get("model", model),
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        latency_s=time.perf_counter() - t0,
    )


def complete(messages: list[dict], max_tokens: int = 800, temperature: float = 0.0) -> LLMResult:
    """Try the answer model, then the fallback. Failed attempts also count against the free daily cap."""
    try:
        return _call(settings.answer_model, messages, max_tokens, temperature)
    except (QuotaExceeded, EmptyResponse, httpx.HTTPError):
        if not settings.fallback_model:
            raise
        return _call(settings.fallback_model, messages, max_tokens, temperature)
