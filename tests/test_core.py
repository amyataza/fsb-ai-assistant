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
    assert r.status_code == 501
