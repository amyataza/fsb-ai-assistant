# Unofficial FSB AI Sound Practices Assistant

A chatbot that answers questions about the Financial Stability Board's report *Sound Practices for Responsible Adoption of Artificial Intelligence* (final report, 15 October 2026), cites the page for every answer, declines questions the report does not answer, and ships with a measured evaluation.

> **Unofficial and non-commercial.** Not affiliated with or endorsed by the FSB. The report is fetched from fsb.org at build time and is not stored in this repository. Passages are shown unaltered with their page and a link to the source. The free model provider (NVIDIA, via OpenRouter) logs usage: do not enter personal or confidential data.

Live demo: https://fsb-ai-assistant.onrender.com (free server: the first load after idle can take about a minute)

## What it does

Ask "Which sound practice covers third-party AI risk?" and you get a short answer, numbered citations, and the exact passages with report page, PDF page and a link that opens the PDF at that page. Ask "What fine applies for ignoring a sound practice?" and it says the report sets none, with no invented citation.

## Architecture

```
fsb.org PDF ──► pypdf (page by page) ──► structure-aware chunking (305 chunks)
                                              │  section + page + printed page on every chunk
                       build time ────────────┤
                                              ▼
                      FastEmbed: dense vectors (bge-small) + BM25 sparse vectors  ──► data/index/
                                              │
   run time: question ──► embed on the server ──► Qdrant (in memory): dense + BM25, fused with RRF
                                              │
                          top 5 passages ──► free OpenRouter model (1 request) ──► cited answer
                                              │
                      no citation + "report lacks it", or NOT_IN_REPORT ──► refusal, no sources
```

- **Parsing and chunking** (`fsb_rag/chunking.py`): pages are parsed one by one so every chunk keeps its page; the printed page label is stripped off the first line and kept; footnotes (bottom of each page) become their own chunks so they never interrupt body text; sections come from the numbered headings, and each section is mapped to its Sound Practice; text is packed by sentence to at most 1,100 characters with a one-sentence overlap and never crosses a page; the Annex becomes one chunk per practice. Each chunk is embedded with its section label in front, which gives short passages their context.
- **Retrieval** (`fsb_rag/retrieval.py`): dense, BM25 and hybrid (reciprocal rank fusion of the top 20 from each). Questions are embedded on the server, so an answer costs exactly one model request.
- **Answering** (`fsb_rag/answer.py`): the model sees five numbered passages; it must answer only from them, cite as `[S2]`, and reply `NOT_IN_REPORT:` when the passages do not say. Citations are remapped to `[1]`, `[2]` in the order cited and only cited passages are shown. An answer without any citation is flagged, and if it says the report lacks the answer it is treated as a refusal.
- **Serving** (`app/`): FastAPI and one chat page. Saved answers for the sample questions are served without spending model quota; a global daily cap and a per-visitor cap protect the free tier.

## Results

All numbers come from `eval/`. The test set is 50 questions: 20 single-passage facts, 10 spanning sections, 10 reworded with none of the report's terms, 10 not in the report. Every answerable question has a verbatim evidence phrase that `python eval/verify_questions.py` checks against the gold page.

### Retrieval (40 answerable questions, top 5, no model requests)

| # | Setup | Right page in top 5 | Mean reciprocal rank | Reworded questions (top 5) |
| --- | --- | --- | --- | --- |
| 1 | Vector search only | 95.0% | 0.798 | 90% |
| 2 | BM25 only | 87.5% | 0.715 | 60% |
| 2 | **Hybrid (vector + BM25, RRF)** | **100%** | **0.853** | **100%** |
| 3 | Reranker | not built | | |

Before four gold pages were corrected (see Honest limits), the same runs gave 92.5% / 0.754 (vector), 85.0% / 0.679 (BM25) and 95.0% / 0.784 (hybrid). The ranking of the methods did not change.

BM25 alone is poor on reworded questions because they share no words with the report; the vector side rescues them. Hybrid fixes the misses of each side.

### Answers (50 questions, same free model: `nvidia/nemotron-3.5-lightning:free`)

| Setup | Correct (model-graded, 40 in-scope) | Declined when out of scope | Gave a page citation | Cited a gold page | Avg input tokens | Avg latency |
| --- | --- | --- | --- | --- | --- | --- |
| **4a. Hybrid retrieval, top 5** | 37 of 40 correct, 2 partial, 1 incorrect; score 0.950 | 10/10 | 40/50 | 90% | **1,366** | 1.2 s |
| 4b. Full report, no retrieval | 39 of 40 correct, 1 partial; score 0.988 | 9/10 | 17/50 | 12.5% | 46,161 | 1.9 s |

What this says:

- **On accuracy, the full report is as good or slightly better** on this 46,000-token document. My own reading of flagged cases agreed: for "Which humans must stay in charge when a system can act largely on its own?" the full-report answer found "human-in-command"; the retrieval answer described a related practice instead.
- **Retrieval wins on what a user can check.** It cited a page on 40 of 50 answers and 90% of in-scope answers cited a gold page; the full-report run cited a page on only 17 of 50, and some of those were a page off.
- **Retrieval used 34 times fewer input tokens** (1,366 vs 46,161). On free models both cost nothing; at paid prices that ratio is the cost ratio. It also scales to documents that do not fit in a context window.
- The honest conclusion: for a single report this size, RAG is justified by **verifiable citations, cost at scale and growth to more documents**, not by accuracy.

## Honest limits

- **The grader is lenient.** Correctness is graded by the same free model against my reference answers. Where I checked by hand it was generous: it marked the retrieval answers to "What is virtual patching?" and "Which humans must stay in charge…" correct although both are only partial. Treat 0.950 and 0.988 as upper bounds and compare them with each other, not with 1.0. **To do:** hand-grade 20 answers in `eval/results/answers_hybrid.jsonl` and `answers_full.jsonl`.
- **The test set was written and checked by Claude, not an independent expert.** The evidence-phrase check proves each reference fact is on its gold page; it does not prove the questions are well chosen.
- **Four gold pages were corrected after the first answer run** because the answers legitimately cited other passages: q03 and q32 (the Glossary on PDF page 71 also defines shadow AI), q36 (opt-out options, PDF page 47) and q29 (compensating controls also appear in practices 9–11). Each correction is marked in `eval/questions.jsonl` (`gold_note`) and verified against the text. Editing a test set after seeing results can flatter it, which is why the pre-correction numbers are shown above.
- **Prompt iterations are kept** in `eval/results/archive/`. The first prompt wrongly refused 6 correct answers because of citation formatting and uncited short answers; fixing the citation parser and prompt was a bug fix, not a tuning of the questions.
- **No reranker.** Hybrid search already finds the right page in the top 5 for all 40 questions, so a reranker (which would add a model request per question) has nothing left to fix on this set. The set is small (40), so this does not prove it would not help on harder questions.
- **Free-tier fragility.** The free model, its limits (50 requests a day for `:free` models unless credit is bought) and its availability can change; the model behind every result is recorded in the result files. Reasoning is switched off for the answer call: with it on, the model spent its whole token budget thinking and returned nothing.
- Metrics are single runs at temperature 0, with no confidence intervals.

## Free-tier design

| Constraint | Response |
| --- | --- |
| Render free: 512 MB RAM, sleeps after 15 idle minutes | Vectors are computed at build time and baked into the image; runtime only embeds the question. Peak memory about 390 MB locally with hybrid search (353 MB measured on Render before hybrid was added). |
| OpenRouter free models: 50 requests a day | One request per answer; sample questions are served from a saved file; global daily cap and per-visitor cap; the page says when the quota is gone. |
| Key safety | The key is read from the environment on the server; `.env` is git-ignored; never in the repo. |

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
python scripts/fetch_pdf.py              # downloads the report into data/ (not committed)
python scripts/build_index.py            # embeds the chunks once
cp .env.example .env                     # add OPENROUTER_API_KEY
uvicorn app.main:app --port 8000         # open http://localhost:8000
pytest                                   # 7 tests
```

Reproduce the evaluation:

```bash
python eval/verify_questions.py          # evidence check of the 50 questions
python eval/run.py --retrieval --mode dense|bm25|hybrid     # no model requests
python eval/run.py --answers --mode hybrid                  # 50 requests, resumes if the quota runs out
python eval/run.py --answers --full                         # full-report baseline
python eval/grade.py hybrid && python eval/summarize.py hybrid
python scripts/make_samples.py           # regenerate the saved sample answers
```

## Deploy

`render.yaml` defines a free Docker web service. Add `OPENROUTER_API_KEY` in the Render dashboard (it is not in the repo). The Dockerfile downloads the report, caches the embedding models and builds the index at image build time.
