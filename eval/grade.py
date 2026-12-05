"""Model-graded answer correctness: python eval/grade.py hybrid|full  (one model request per answer).

The grader sees the question, the reference answer written from the report, and the candidate answer.
Out-of-scope questions are graded without a model: correct only if the system declined.
Grades are saved to eval/results/grades_<tag>.jsonl. Spot-check them yourself (see README)."""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsb_rag.llm import complete  # noqa: E402

PROMPT = """You are grading an answer to a question about a report. Compare the CANDIDATE with the REFERENCE.
- correct: the candidate gives the same key facts as the reference (extra correct detail is fine).
- partial: the candidate is partly right or misses a key part of the reference.
- incorrect: the candidate contradicts the reference, answers a different question, or lacks the key fact.
Reply with one word only: correct, partial or incorrect.

QUESTION: {q}
REFERENCE: {ref}
CANDIDATE: {cand}"""


def main(tag: str) -> None:
    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()}
    rows = [json.loads(l) for l in (ROOT / "eval" / "results" / f"answers_{tag}.jsonl").read_text().splitlines() if l.strip()]
    out = ROOT / "eval" / "results" / f"grades_{tag}.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a") as f:
        for r in rows:
            if r["id"] in done:
                continue
            q = qs[r["id"]]
            if not q["in_scope"]:
                grade, by = ("correct" if r["refused"] else "incorrect"), "rule"
            else:
                try:
                    res = complete([{"role": "user", "content": PROMPT.format(q=q["question"], ref=q["answer"], cand=r["answer"])}], max_tokens=20)
                except Exception as e:
                    print(f"stopped at {r['id']}: {type(e).__name__}"); break
                m = re.search(r"correct|partial|incorrect", res.text.lower())
                grade, by = (m.group(0) if m else "ungraded"), res.model
                if res.text.lower().strip().startswith("incorrect"): grade = "incorrect"
                time.sleep(3.1)
            f.write(json.dumps({"id": r["id"], "grade": grade, "graded_by": by}) + "\n"); f.flush()
    g = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    ins = [x for x in g if qs[x["id"]]["in_scope"]]
    pts = {"correct": 1, "partial": 0.5, "incorrect": 0, "ungraded": 0}
    print(f"{tag}: in-scope correct {sum(x['grade']=='correct' for x in ins)}/{len(ins)}, partial {sum(x['grade']=='partial' for x in ins)}, incorrect {sum(x['grade']=='incorrect' for x in ins)}; score {sum(pts[x['grade']] for x in ins)/max(len(ins),1):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
