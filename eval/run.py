"""Experiment runner.

  python eval/run.py --retrieval --mode dense           # no model requests
  python eval/run.py --answers --mode dense --limit 10  # uses model requests (free cap: 50/day)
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


def run_retrieval(mode: str, k: int) -> None:
    from fsb_rag.retrieval import search

    qs = [q for q in load_questions() if q["gold_pages"]]
    hits, rrs, times = [], [], []
    for q in qs:
        t0 = time.perf_counter()
        pages = [h.chunk.page for h in search(q["question"], k=k, mode=mode)]
        times.append(time.perf_counter() - t0)
        hits.append(float(hit_at_k(pages, q["gold_pages"], k)))
        rrs.append(reciprocal_rank(pages, q["gold_pages"]))
    print(f"mode={mode} n={len(qs)} hit@{k}={mean(hits):.3f} MRR={mean(rrs):.3f} avg_search_s={mean(times):.3f}")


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
            a = fn(q["question"])
            row = {
                "id": q["id"],
                "question": q["question"],
                "answer": a.text,
                "pages": [s.page for s in a.sources],
                "refused": a.refused,
                "model": a.model,
                "input_tokens": a.input_tokens,
                "latency_s": round(a.latency_s, 2),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"saved {q['id']} ({a.model}, {a.input_tokens} in-tokens)")
            time.sleep(3.1)  # stay under 20 requests a minute
    print(f"{len(todo)} new rows in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--mode", default="dense", choices=["dense", "hybrid", "rerank"])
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
