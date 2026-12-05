"""Check the test set against the report: every evidence phrase must appear verbatim on a gold page,
and every must_be_absent term must appear nowhere in the report. Run: python eval/verify_questions.py"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsb_rag.ingest import load_pages  # noqa: E402


def norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("‑", "-")
    return re.sub(r"\s+", " ", s).lower()


def main() -> int:
    pages = {p.number: norm(p.text) for p in load_pages()}
    whole = " ".join(pages.values())
    problems = 0
    qs = [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()]
    for q in qs:
        for phrase in q.get("evidence", []):
            if not any(norm(phrase) in pages.get(n, "") for n in q["gold_pages"]):
                print(f"{q['id']}: evidence not on gold pages {q['gold_pages']}: {phrase!r}")
                problems += 1
        for term in q.get("must_be_absent", []):
            if norm(term) in whole:
                print(f"{q['id']}: term should be absent but is in the report: {term!r}")
                problems += 1
    print(f"{len(qs)} questions checked, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
