from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from eval.metrics import hit_at_k, reciprocal_rank
from fsb_rag.config import settings
from fsb_rag.ingest import load_pages
from fsb_rag.quota import Quota


def test_metrics():
    assert hit_at_k([3, 7, 9], [9], k=5)
    assert not hit_at_k([3, 7, 9], [9], k=2)
    assert reciprocal_rank([3, 7, 9], [7]) == 0.5
    assert reciprocal_rank([3, 7, 9], [42]) == 0.0


def test_quota_caps_and_daily_reset():
    day = [date(2026, 1, 1)]
    q = Quota(daily_cap=3, per_visitor_cap=2, today=lambda: day[0])
    assert q.try_consume("a") is None
    assert q.try_consume("a") is None
    assert q.try_consume("a") == "visitor"
    assert q.try_consume("b") is None
    assert q.try_consume("c") == "daily"
    day[0] += timedelta(days=1)
    assert q.try_consume("c") is None


@pytest.mark.skipif(not settings.pdf_path.exists(), reason="run scripts/fetch_pdf.py first")
def test_ingest_pages_numbered():
    pages = load_pages()
    assert len(pages) > 10
    assert [p.number for p in pages] == list(range(1, len(pages) + 1))
    assert sum(len(p.text) for p in pages) > 10_000


def test_health_and_ask_validation():
    from app.main import app

    c = TestClient(app)  # no lifespan: does not build the index
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/samples").status_code == 200
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    r = c.post("/ask", json={"question": "Which practice covers third-party risk?"})
    assert r.status_code in (503, 502, 200)  # no key in tests -> 503; never a crash


@pytest.mark.skipif(not settings.pdf_path.exists(), reason="run scripts/fetch_pdf.py first")
def test_chunking_structure():
    from fsb_rag.chunking import chunk

    cs = chunk(load_pages())
    assert 200 < len(cs) < 600
    assert all(c.text.strip() and c.page >= 3 for c in cs)
    assert max(len(c.text) for c in cs if c.kind == "body") < 2500
    sp12 = [c for c in cs if "Sound Practice 12" in c.section and c.kind == "body"]
    assert sp12 and min(c.page for c in sp12) == 64 and max(c.page for c in sp12) <= 68
    assert len([c for c in cs if c.kind == "summary"]) == 12  # annex: one chunk per practice
    assert {c.label for c in cs if c.page == 24} == {"20"}  # printed page label kept


def test_answer_prompt_and_refusal(monkeypatch):
    from fsb_rag import answer as ans
    from fsb_rag.chunking import Chunk
    from fsb_rag.llm import LLMResult
    from fsb_rag.retrieval import Hit

    hits = [Hit(Chunk(1, "Alpha text.", 10, "Sec A", "6"), 1.0), Hit(Chunk(2, "Beta text.", 11, "Sec B", "7"), 0.9)]
    monkeypatch.setattr(ans, "search", lambda *a, **k: hits)
    monkeypatch.setattr(ans, "complete", lambda m: LLMResult("Yes [S2].", "m", 10, 5, 0.1))
    a = ans.answer("q?")
    assert not a.refused and a.sources[0].page == 11 and "[1]" in a.text and "[S" not in a.text
    monkeypatch.setattr(ans, "complete", lambda m: LLMResult("NOT_IN_REPORT: It sets no fines.", "m", 10, 5, 0.1))
    r = ans.answer("fine?")
    assert r.refused and r.sources == [] and "sets no fines" in r.text


def test_citation_formats(monkeypatch):
    from fsb_rag import answer as ans
    from fsb_rag.chunking import Chunk
    from fsb_rag.llm import LLMResult
    from fsb_rag.retrieval import Hit

    hits = [Hit(Chunk(i, f"T{i}.", 10 + i, "S", str(i)), 1.0) for i in range(1, 4)]
    monkeypatch.setattr(ans, "search", lambda *a, **k: hits)
    for raw in ("Yes [S1, S3].", "Yes [S1][S3].", "Yes [S1; S3]."):
        monkeypatch.setattr(ans, "complete", lambda m, raw=raw: LLMResult(raw, "m", 1, 1, 0.1))
        a = ans.answer("q")
        assert [s.page for s in a.sources] == [11, 13] and a.text.startswith("Yes [1][2]") and not a.refused
    monkeypatch.setattr(ans, "complete", lambda m: LLMResult("The report does not specify a capital requirement.", "m", 1, 1, 0.1))
    assert ans.answer("q").refused  # no citation and says the report lacks it -> refusal
    monkeypatch.setattr(ans, "complete", lambda m: LLMResult("The report sets out 12 practices.", "m", 1, 1, 0.1))
    r = ans.answer("q")
    assert not r.refused and r.uncited and len(r.sources) == 2  # uncited answer is flagged, not hidden
