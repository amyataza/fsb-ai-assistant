"""Generate saved answers for the sample questions (served without spending model quota).
Run once after changing chunking or the prompt: python scripts/make_samples.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsb_rag.answer import answer  # noqa: E402
from fsb_rag.config import SOURCE_URL  # noqa: E402

QUESTIONS = [
    "Which sound practice covers third-party AI risk?",
    "What does a kill switch do?",
    "Why might employees get worse at their jobs after relying heavily on automated tools?",
    "What is the difference between inherent risk and residual risk of an AI use case?",
    "How can a customer push back on a computer-made loan refusal?",
    "What fine applies for ignoring a sound practice?",
]

out = []
for q in QUESTIONS:
    a = answer(q)
    out.append({
        "question": q, "answer": a.text, "refused": a.refused, "uncited": a.uncited, "model": a.model,
        "sources": [{"page": s.page, "label": s.label, "section": s.section, "text": s.text, "url": f"{SOURCE_URL}#page={s.page}"} for s in a.sources],
    })
    print(("declined: " if a.refused else "answered: ") + q)
(ROOT / "app" / "cache" / "samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
