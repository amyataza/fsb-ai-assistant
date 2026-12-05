"""Experiment runner.

  python eval/run.py --retrieval --mode dense|bm25|hybrid   # no model requests
  python eval/run.py --answers --mode hybrid --limit 10  # uses model requests (free cap: 50/day)
  python eval/run.py --answers --full                   # baseline: whole report, no retrieval

Every answer response is saved under eval/results/ so a run is never paid for twice.
Skips questions whose gold_pages are empty (out of scope) for retrieval metrics.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import hit_at_k, mean, reciprocal_rank  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def run_retrieval(mode: str, k: int) -> dict:
    from fsb_rag.retrieval import search

    qs = [q for q in load_questions() if q["gold_pages"]]
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        pages = []
        for h in search(q["question"], k=k, mode=mode):  # dedupe pages, keep rank order
            if h.chunk.page not in pages:
                pages.append(h.chunk.page)
        rows.append((q["type"], float(hit_at_k(pages, q["gold_pages"], k)), reciprocal_rank(pages, q["gold_pages"]), time.perf_counter() - t0))
    out = {"mode": mode, "n": len(rows), "hit": mean([r[1] for r in rows]), "mrr": mean([r[2] for r in rows])}
    print(f"mode={mode:7s} n={len(rows)} hit@{k}={out['hit']:.3f} MRR={out['mrr']:.3f} avg_search_s={mean([r[3] for r in rows]):.3f}")
    for t in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == t]
        print(f"    {t:14s} n={len(sub):2d} hit@{k}={mean([r[1] for r in sub]):.3f} MRR={mean([r[2] for r in sub]):.3f}")
    return out


def run_answers(mode: str, full: bool, limit: int | None) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = "full" if full else mode
    out = RESULTS / f"answers_{tag}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [q for q in load_questions() if q["id"] not in done][:limit]
    if full:
        from fsb_rag.fullcontext import answer_full as fn
    else:
        from fsb_rag.answer import answer

        def fn(question):
            return answer(question, mode=mode)

    with out.open("a") as f:
        for q in todo:
            try:
                a = fn(q["question"])
            except Exception as e:  # quota or provider error: keep what is saved, resume tomorrow
                print(f"stopped at {q['id']}: {type(e).__name__}: {str(e)[:120]}")
                break
            row = {
                "id": q["id"],
                "question": q["question"],
                "answer": a.text,
                "pages": [s.page for s in a.sources],
                "retrieved_pages": getattr(a, "retrieved_pages", []),
                "refused": a.refused,
                "model": a.model,
                "input_tokens": a.input_tokens,
                "latency_s": round(a.latency_s, 2),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"saved {q['id']} ({a.model}, {a.input_tokens} in-tokens)")
            time.sleep(3.1)  # stay under 20 requests a minute
    print(f"rows saved in {out}; rerun to resume")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.retrieval:
        run_retrieval(a.mode, a.k)
    if a.answers:
        run_answers(a.mode, a.full, a.limit)
    if not (a.retrieval or a.answers):
        ap.print_help()
