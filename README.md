# Ask a 75-page regulatory report anything. Get the answer, the page, or an honest "not in the report."

An unofficial assistant for the Financial Stability Board's *Sound Practices for Responsible Adoption of Artificial Intelligence* (final report, 15 October 2026). Every answer cites the page it came from. Questions the report cannot answer are declined, not invented. Quality is measured on 50 questions, and the limits of that measurement are written down below.

**[Try it now: fsb-ai-assistant.onrender.com](https://fsb-ai-assistant.onrender.com)** (no sign-up; free server, so the first load after idle can take about a minute)

Three questions worth asking:

1. *What does a kill switch do?* A direct fact. You get the answer and the passage, with a link that opens the PDF at that page.
2. *Why might employees get worse at their jobs after relying heavily on automated tools?* The report never uses those words. It finds the right passage anyway.
3. *What fine applies for ignoring a sound practice?* The report sets none. The assistant says so and cites nothing.

> **Unofficial and non-commercial.** Not affiliated with or endorsed by the FSB. The report is fetched from fsb.org at build time and is not stored in this repository. Passages are shown unaltered with their page and a link to the source. The free model provider (NVIDIA, via OpenRouter) logs usage: do not enter personal or confidential data.

## For hiring managers: the 60-second version

You are deciding whether I can take an AI idea from a sentence to something your people use, and tell you honestly whether it paid off. Here is where to check each part.

| Your question | What I did | Where to see it |
| --- | --- | --- |
| **Can they ship?** | A public, working chat app on a free 512 MB server, with daily and per-visitor caps so the free quota cannot be drained. | [Live demo](https://fsb-ai-assistant.onrender.com), [`render.yaml`](render.yaml), [`Dockerfile`](Dockerfile) |
| **Do they measure?** | A 50-question test set, each answer checked against a verbatim phrase on its page. Three retrieval methods and a no-retrieval baseline compared on the same questions. | [Results](#results), [`eval/questions.jsonl`](eval/questions.jsonl), [`eval/results/`](eval/results) |
| **Do they know the limits?** | A section of what is weak: a lenient grader, a test set I wrote with Claude, four gold pages I corrected after seeing answers (with the numbers from before). | [Honest limits](#honest-limits) |
| **Do they think about money?** | A reproducible ROI calculator, a worked example with its inputs labelled, and the break-even volume below which this should not be built. | [ROI](#roi-what-a-real-deployment-would-be-worth), [`scripts/roi.py`](scripts/roi.py) |

## The problem it solves

In a bank, insurer or regulator, people spend real time finding what a long document says, and the cost of a confident wrong answer is high. A chatbot that answers fluently and cites nothing makes this worse, because the reader cannot tell the good answers from the bad.

So the design target is not "sounds helpful". It is: **a short answer a person can verify in one click, and a refusal when the source is silent.** The page citation and the refusal are controls, in the way an audit trail is a control.

## The result, in one sentence

We will know this worked if the right page appears in the assistant's top five passages for **40 of 40** answerable questions (a vector-only search finds **38 of 40**), if it declines **10 of 10** questions the report does not answer, and if **40 of 50** answers name a page a reader can open. All three held on the 50-question test set. Single run, model-graded, and the test set is small; see the limits.

## Why RAG, and when not to use it

"Why not paste the whole document into the model?" is the first question a sensible engineer asks, so I tested it. Same model, same 50 questions, no retrieval (experiment 4b below):

| | RAG (top 5 passages) | Whole report in the prompt |
| --- | --- | --- |
| Correct, 40 in-scope questions (model-graded) | 37, plus 2 partial | 39, plus 1 partial |
| Declined when the report was silent | 10 of 10 | 9 of 10 |
| Answers that named a page | 40 of 50 | 17 of 50 |
| Cited a page that holds the evidence | 90% | 12.5% |
| Average input tokens per question | 1,366 | 46,161 (33.8 times more) |

On accuracy the whole report is as good or slightly better on a document this small. I report that because it is what the data says. RAG earns its place on three other grounds:

- **Checkability.** A reader can open the cited page. This is what makes an answer usable in a regulated setting.
- **Cost at volume.** About 28 times cheaper per question at list prices (see ROI), and the gap holds as questions grow.
- **Growth.** A 46,000-token report fits in one prompt. A policy library of 300 documents does not, and retrieval is the only part of this design that scales to it.

**When I would not build RAG:** one short document, a few dozen questions a month, answers that nobody needs to verify. Paste the document in and move on. The calculator below shows where that line falls.

## ROI: what a real deployment would be worth

A RAG assistant pays back through four levers. Only the first is easy to count; the others decide whether the first one lasts.

1. **Time saved per lookup.** Minutes to find and confirm an answer by hand, against minutes with the assistant, including the time to open the cited page and the fallback search when the answer is not usable.
2. **Errors avoided.** A wrong answer that is acted on can cost far more than the time saved. Citations let people catch it; refusals stop the model inventing it. This lever is the reason the evaluation exists.
3. **Model cost at volume.** Small at this size, but it is the part that grows with usage and the part that differs 28 times between a retrieval design and a paste-everything design.
4. **Adoption.** An assistant people do not trust or cannot verify gets abandoned, and a saving that is never used is not a saving. Cited answers and honest refusals are an adoption feature.

The costs: a one-off build and evaluation effort, hosting, and, easily forgotten, **monthly upkeep** (refresh the documents, re-run the evaluation, read the questions people actually ask).

```
net per month  =  questions x (minutes saved x cost per minute  -  expected cost of an unnoticed wrong answer  -  model cost per question)
                  -  hosting  -  upkeep hours x hourly cost

payback        =  build cost / net per month
break-even     =  (hosting + upkeep) / (saving per question - model cost per question)     [questions per month]
```

`python scripts/roi.py` computes all of this, with every input a flag. Minutes saved per question allow for the fraction of answers that were not usable and had to be searched by hand.

### Worked example (hypothetical inputs, measured token counts)

A team asks **400 questions a month** about a policy library. Hypothetical inputs: 15 minutes per manual lookup, 4 minutes per assisted lookup, $50 loaded cost per hour, 80 hours to build, 6 hours a month of upkeep, $25 a month hosting. Measured in this project: 1,366 vs 46,161 input tokens per question and a 92.5% usable-answer share (an upper bound, because the grader is lenient). Prices are Claude Haiku 5.5 list prices checked on 5 December 2026.

| Output of `python scripts/roi.py` | Value |
| --- | --- |
| Minutes saved per question (after the 7.5% fallback) | 9.88 |
| Labour saved per month | $3,291.67 |
| Running cost per month (model + hosting + upkeep) | $325.07 |
| **Net benefit per month** | **$2,966.60** |
| One-off build cost | $4,000.00 |
| **Payback** | **1.3 months** |
| Break-even volume | 39 questions a month |
| Model cost per 1,000 questions: RAG / whole report / whole report with a cached prompt | $0.17 / $4.65 / $0.49 |

Four things this example shows, none of which depend on the exact figures:

- **Model spend is not the lever.** At 400 questions it is about seven cents a month. The money is in minutes saved, and in upkeep, which costs more than the model by a wide margin.
- **Volume decides the case.** At 100 questions a month the same project takes 8 months to pay back; at 50 it takes about 46. Below roughly 40 questions a month it never pays. A business case that skips this step is guessing.
- **An unnoticed wrong answer can erase the whole saving.** Set `--wrong-cost 5000 --wrong-prob 0.01` (one answer in a hundred is wrong, unnoticed, and costs $5,000) and the monthly result turns to -$17,033. That is why this project spends its effort on citations, refusals and measurement rather than on a nicer chat window.
- **The labour numbers are the weakest part.** They are hypothetical. In a real engagement I would not use them.

### How I would replace the hypothetical numbers

Before building anything: time 20 real lookups by the people who will use it, and sample 50 real past questions. That gives minutes per lookup, the question mix and the volume. Then write the sentence, in the form this project uses: *we will know this worked if the time to a verified answer moves from X to Y, and the share of answers that need escalation stays below Z, on N real questions.* Measure the same things after launch, and track adoption (weekly active users), because it is the first number to go wrong.

## The four questions, applied to this project

The way I approach an AI idea is four questions asked in order: is there an opportunity, does the business case hold, is it governed, will people adopt it. Here is what each looked like here.

| Question | What it meant in this project |
| --- | --- |
| **Opportunity:** is this worth doing? | One long, dense report where verifying an answer is slow and a wrong answer is costly. A clear, checkable task with a single source of truth. |
| **Business case:** does it pay? | The ROI section: time saved, break-even volume, model cost with and without retrieval, measured instead of assumed. |
| **Governance:** can it be trusted and controlled? | Answers cite the source or say the source is silent. A global daily cap and a per-visitor cap. The key stays on the server. A notice that the free provider logs prompts. FSB content is shown unaltered, attributed and linked. |
| **Adoption:** will people use it? | Sample questions that work without typing, a link from each citation to the PDF page, an honest message when the daily quota is used up, and a short answer instead of an essay. |

## What this shows about how I work

- **I measure before I tune.** The test set and its evidence check came before the prompt work. When a prompt wrongly refused 6 correct answers, I read the failures, fixed the citation parser, and kept the failed run in [`eval/results/archive/`](eval/results/archive).
- **I report results that do not flatter the design.** The full-report baseline matched RAG on accuracy, and the README says so.
- **I engineer to the constraint.** The app fits in 512 MB of memory by computing vectors at build time and embedding only the question at run time.
- **I disclose my own corrections.** Four gold pages were changed after I saw answers. Each is marked in the data and the earlier numbers are printed.
- **I write for the reader who will act on it.** The assumptions are labelled, so a decision-maker can replace them with their own.

## How it works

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
pytest                                   # 10 tests
python scripts/roi.py                    # the ROI calculator (see above)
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

## Have a document problem or an AI idea you are weighing?

Bring it to a 30-minute coffee chat. We will write the sentence that says what should change and by how much, and I will tell you honestly whether RAG, a simpler tool or nothing at all is the right answer.

- Book a chat: https://calendly.com/alimyataza/coffee-chat
- More of my work and how I approach AI strategy: https://amyataza.github.io
