# RAG Project Plan - FSB AI Sound Practices Assistant

Dec 5, 2026 · @Ali Myataza

## Goal and assumptions

Build a public chatbot that answers questions about the FSB's AI sound practices, cites the page, and shows measured quality. It is a portfolio piece for AI engineer applications.

The project uses free services only. The split of coding work is still an assumption to confirm.

| Choice | Plan |
| --- | --- |
| End result | Live demo on Render plus a public GitHub repo |
| Build | Your own Python pipeline, calling free models on OpenRouter |
| Who codes (assumed) | Claude scaffolds; you write retrieval and evaluation |

## Source document

The source is the FSB's [Sound Practices for Responsible Adoption of Artificial Intelligence](https://www.fsb.org/uploads/P151026-1.pdf), a final report dated 15 October 2026 with 12 sound practices. At roughly 55,000 tokens (estimated from its text length), it fits whole into many current models.

The [FSB terms](https://www.fsb.org/terms_conditions/) allow reproduction for non-commercial purposes if it is accurate and cites the FSB. Modifying material needs permission. They do not mention AI or software use. This is a plain reading, not legal advice, so the project will:

- stay non-commercial, and ask the FSB before building anything paid on it
- quote passages unaltered, with page number and link
- fetch the PDF from fsb.org instead of committing it to the repo
- state that it is unofficial, and use no FSB logo

## Architecture

&#91;embedded content: RAG pipeline: indexing once, then retrieval and answering per question\]

The baseline for comparison skips retrieval and sends the whole report to the same model.

## Stack and free limits

The project can run at no cost, but a small server and a daily request cap shape the design.

| Layer | Choice | Reason |
| --- | --- | --- |
| PDF parsing | pypdf, page by page | page numbers for citations |
| Embeddings and keyword search | [FastEmbed](https://qdrant.tech/documentation/embeddings/fastembed/), on the server | uses no model requests |
| Vector store | Qdrant, in memory | no database server to run |
| Reranker | OpenRouter's free reranker, only if tests support it | probably costs a second request per question |
| Answer model | free OpenRouter model, with a fallback | no charge per token |
| API and interface | FastAPI and a single chat page | your core stack |
| Hosting | Render free web service | no charge |

- Render's free server has [0.1 CPU and 512 MB of memory](https://render.com/docs/compute-plans). It [sleeps after 15 idle minutes](https://render.com/docs/free) and takes about a minute to wake.
- OpenRouter models ending in `:free` allow [20 requests a minute and 50 a day](https://openrouter.ai/docs/api_reference/limits). [Failed attempts count](https://openrouter.ai/pricing). A one-time $10 credit purchase raises the daily cap to 1,000, but the plan does not rely on it.
- Answer model candidates, to be chosen by testing: `nvidia/nemotron-3.5-lightning:free` and `nvidia/nemotron-3-ultra-550b-a55b:free`, both [listed with 1M context](https://openrouter.ai/collections/free-models). Free line-ups change, so record the model behind every result.
- NVIDIA's free endpoint [logs usage and asks for no personal or confidential data](https://openrouter.ai/nvidia/nemotron-3.5-lightning:free). The chat page must tell visitors this.

Design rules that follow from these limits:

- Embed each question on the server, so an answer needs one model request
- Save answers to the sample questions, so they work after the daily cap is used up
- Limit each visitor to a few questions, and say when the day's quota is gone
- Prepare the index and embedding model during deployment, not at wake-up
- Keep the API key on the server, never in the repo

The main risk is memory, so deploy a bare app with the embedding model loaded on day one. If it does not fit, use OpenRouter's free embedding model, which would probably count against the daily cap.

## Evaluation

Quality is measured on 50 questions that you write and check before any tuning.

| Question type | Count | What it tests |
| --- | --- | --- |
| Single-passage facts | 20 | finding the right page |
| Answers spanning sections | 10 | combining evidence |
| Reworded, none of the report's terms | 10 | search by meaning |
| Not in the report | 10 | declining instead of inventing |

Sample questions: "Which sound practice covers third-party AI risk?" and "What fine applies for ignoring a sound practice?" The second should get an answer saying the report sets none; check that against the text.

Metrics:

- Retrieval: right page in the top 5, and how high it ranks (mean reciprocal rank)
- Answers: correct and supported by the cited passage, graded by a model, with 20 checked by you
- Refusals: share of out-of-scope questions declined
- Input tokens and response time per question

Each experiment becomes a row in the README results table:

1. Vector search only
2. Add keyword (BM25) search
3. Add the reranker
4. Send the full report, with no retrieval

Experiments 1 and 2 use no model requests; testing the free reranker uses one per question. Answering all 50 questions with the best setup and with the full report takes 100 requests, and model grading another 100. That is at least four days at 50 a day, so save every response.

## Build plan

The test questions come before retrieval work, so every change can be measured.

| Step | Claude scaffolds | You write | Done when |
| --- | --- | --- | --- |
| 1. Ingestion | repo, config, parser, bare Render deploy | chunking rules | chunks carry section and page; embedding model fits on Render |
| 2. Test set | file format, runner | 50 questions and answers | answers verified against the report |
| 3. Retrieval | index setup | hybrid search, reranking | hit rate recorded |
| 4. Answering | model interface | prompt, citations, refusal rule | refusals tested |
| 5. Evaluation | metric code | experiments and conclusions | results table filled |
| 6. Ship | API, chat page, Dockerfile | deployment and README | public link works |

## What recruiters see

- A live demo with sample questions and visible page citations
- A README with the problem, architecture, results table, trade-offs and limits
- A CV line written only once there are measured results to quote
- A short screen recording in the README, for visitors who will not wait for the server to wake

The interview question to prepare for is why use RAG on a 55,000-token report. On free models both approaches cost nothing. At paid [list prices](https://platform.claude.com/docs/en/about-claude/pricing?m=1), taking Claude Haiku 5.5 as a reference, 1,000 questions would cost an estimated $0.55 with RAG, $5.95 with the full report uncached and $0.81 with it cached. The stronger case is citation quality, speed and growth to more documents, so measure the first two and report what you find.

## Next steps

- [ ] Confirm who writes which code
- [ ] Attach the FSB PDF, so the code can be built and tested against it
- [ ] Create an empty GitHub repo for the project
- [ ] Create free Render and OpenRouter accounts, and keep the API key out of chat and the repo
