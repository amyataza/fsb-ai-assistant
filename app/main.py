import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fsb_rag.config import SOURCE_URL, settings
from fsb_rag.quota import Quota

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "cache" / "samples.json"

quota = Quota(settings.daily_cap, settings.per_visitor_cap)


def load_samples() -> list[dict]:
    return json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the index so the first visitor does not pay for it. Skipped if the PDF is absent (tests).
    if settings.pdf_path.exists():
        from fsb_rag.retrieval import get_index

        get_index()
    yield


app = FastAPI(title="Unofficial FSB AI Sound Practices Assistant", lifespan=lifespan)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "remaining_today": quota.remaining_today()}


# TEMPORARY: retrieval-only probe to measure memory on Render. Remove after the check.
@app.get("/debug/search")
def debug_search(q: str, k: int = 5):
    import resource

    from fsb_rag.retrieval import search

    hits = search(q[:300], k=min(k, 10))
    return {
        "pages": [h.chunk.page for h in hits],
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),  # Linux: KB
    }


@app.get("/samples")
def samples():
    return load_samples()


@app.post("/ask")
def ask(body: AskIn, request: Request):
    q = body.question.strip()
    cached = next((s for s in load_samples() if s["question"].strip().lower() == q.lower()), None)
    if cached:  # sample questions never spend quota
        return {**cached, "cached": True}

    visitor = request.client.host if request.client else "unknown"
    blocked = quota.try_consume(visitor)
    if blocked == "daily":
        raise HTTPException(429, "Today's free model quota is used up. Try the sample questions, or come back tomorrow.")
    if blocked == "visitor":
        raise HTTPException(429, "You have reached the per-visitor question limit. The sample questions still work.")

    from fsb_rag.answer import answer

    try:
        a = answer(q)
    except NotImplementedError as e:
        raise HTTPException(501, f"Answering is not implemented yet: {e}")
    return {
        "question": q,
        "answer": a.text,
        "refused": a.refused,
        "model": a.model,
        "sources": [{"page": s.page, "section": s.section, "text": s.text, "url": f"{SOURCE_URL}#page={s.page}"} for s in a.sources],
        "cached": False,
    }


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")
