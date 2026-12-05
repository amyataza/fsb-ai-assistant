"""Summarise saved answers: python eval/summarize.py [hybrid|dense|bm25|full]
No model requests. Measures citation-page hit, refusal behaviour, tokens and latency."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.metrics import mean  # noqa: E402


def main(tag: str) -> None:
    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()}
    path = ROOT / "eval" / "results" / f"answers_{tag}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    ins = [r for r in rows if qs[r["id"]]["in_scope"]]
    outs = [r for r in rows if not qs[r["id"]]["in_scope"]]
    cite_hit = [float(bool(set(r["pages"]) & set(qs[r["id"]]["gold_pages"]))) for r in ins if not r["refused"]]
    print(f"{tag}: {len(rows)} answered ({len(ins)} in scope, {len(outs)} out of scope)")
    if ins:
        print(f"  wrongly refused (in scope): {sum(r['refused'] for r in ins)}/{len(ins)}")
        if cite_hit:
            print(f"  cited a gold page: {mean(cite_hit):.3f} of {len(cite_hit)} answered in-scope questions")
    print(f"  gave a page citation (any): {sum(bool(r['pages']) for r in rows)}/{len(rows)} answers")
    if outs:
        print(f"  correctly declined (out of scope): {sum(r['refused'] for r in outs)}/{len(outs)}")
    print(f"  avg input tokens {mean([r['input_tokens'] for r in rows]):.0f}, avg latency {mean([r['latency_s'] for r in rows]):.1f}s, models {sorted({r['model'] for r in rows})}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hybrid")
